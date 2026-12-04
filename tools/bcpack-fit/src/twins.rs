//! Oracle O1 of the clean BCPack tables plan: a BCPack chunk whose blocks
//! are also kept plain (stored or zlib) somewhere in the stores. Such a
//! "twin" gives the true value of every block that starts from a table
//! entry, so its entries can be fitted exactly.
//!
//! Each BCPack chunk gets one anchor: a run of blocks at the start of one of
//! its 4 KiB pages whose known values are varied enough to be specific. For
//! BC1, BC3, BC4 and BC5 those are the endpoints of table-free blocks; for
//! BC7, whose fields need the control table, only which blocks share a
//! control code (a code is an unknown name for a control). Every 4 KiB page
//! of plain data is read the same way under each mode, and an equal key is
//! a candidate. A candidate is confirmed on the whole chunk: every
//! table-free block's endpoints equal the twin's, or for BC7 the codes map
//! one to one onto the twin's controls.
//!
//! Pages line up because chunk and texture starts are 4 KiB aligned in a
//! store's virtual space and texture levels are whole tiles.

use crate::census::{endpoint_fields, endpoint_states, for_each_root, Endpoints, MODES};
use crate::store::{Store, PAGE};
use anaconda_bcpack::bc7::{self, Control};
use anaconda_bcpack::bcn;
use anaconda_bcpack::format::{Half, Mode, DICTIONARY};
use anaconda_bcpack::rans::LaneOutput;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

/// Blocks in an anchor run of endpoints, and of BC7 control codes.
const ENDPOINT_RUN: usize = 16;
const PATTERN_RUN: usize = 64;
/// Distinct values an anchor run needs, so that a flat run (one colour, one
/// control) is not taken for a twin.
const MIN_DISTINCT: usize = 4;
/// Candidates kept per BCPack chunk; more are counted as dropped.
const MAX_CANDIDATES: usize = 8;

/// What the twin search found for one mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeTwins {
    /// BCPack chunks with an anchor (the rest are too flat or too short).
    pub anchored: u64,
    /// Plain pages whose key equals an anchor's, kept and dropped.
    pub candidates: u64,
    pub dropped: u64,
    /// Candidates whose twin range is not all plain data.
    pub unreadable: u64,
    /// Chunks with a confirmed twin.
    pub twins: u64,
    /// Blocks of those chunks that start from a table entry, per half: each
    /// is an exact observation of its entry.
    pub endpoint_truths: u64,
    pub index_truths: u64,
    /// Entries with at least one exact observation, per half.
    pub endpoint_entries: Vec<bool>,
    pub index_entries: Vec<bool>,
}

impl ModeTwins {
    fn new() -> ModeTwins {
        ModeTwins {
            anchored: 0,
            candidates: 0,
            dropped: 0,
            unreadable: 0,
            twins: 0,
            endpoint_truths: 0,
            index_truths: 0,
            // BC1's window has one slot more than a dictionary.
            endpoint_entries: vec![false; DICTIONARY + 1],
            index_entries: vec![false; DICTIONARY],
        }
    }
}

/// A BCPack chunk's anchor and the plain pages that match it.
struct Anchor {
    store: usize,
    chunk: usize,
    mode: Mode,
    block: usize,
    /// (store, virtual position of the matching page).
    candidates: Vec<(usize, u64)>,
}

/// The twin search over every store.
#[derive(Default)]
pub struct Twins {
    anchors: Vec<Anchor>,
    by_key: HashMap<u64, Vec<usize>>,
    pub modes: BTreeMap<Mode, ModeTwins>,
}

fn run_blocks(mode: Mode) -> usize {
    if mode == Mode::Bc7 {
        PATTERN_RUN
    } else {
        ENDPOINT_RUN
    }
}

/// A run's key: the hash of its mode and its values (endpoint modes) or of
/// which of its blocks share a value (BC7). None with fewer than
/// [`MIN_DISTINCT`] values.
fn key<T: Hash + Eq>(mode: Mode, run: impl Iterator<Item = T>) -> Option<u64> {
    let mut rank: HashMap<T, usize> = HashMap::new();
    let mut h = DefaultHasher::new();
    mode.hash(&mut h);
    for v in run {
        if mode != Mode::Bc7 {
            v.hash(&mut h);
        }
        let next = rank.len();
        let r = *rank.entry(v).or_insert(next);
        if mode == Mode::Bc7 {
            r.hash(&mut h);
        }
    }
    (rank.len() >= MIN_DISTINCT).then(|| h.finish())
}

/// The endpoint fields of one plain block, in [`endpoint_fields`] order.
fn plain_endpoints(mode: Mode, block: &[u8]) -> Endpoints {
    let mut ep = [0u8; 8];
    if mode == Mode::Bc1 {
        let c0 = u16::from_le_bytes([block[0], block[1]]);
        let c1 = u16::from_le_bytes([block[2], block[3]]);
        for (k, c) in [c0, c1].into_iter().enumerate() {
            ep[3 * k..3 * k + 3].copy_from_slice(&[
                (c >> 11) as u8,
                (c >> 5 & 63) as u8,
                (c & 31) as u8,
            ]);
        }
    } else {
        let layout = bcn::Layout::of(mode).expect("BC3, BC4 or BC5");
        ep = bcn::unpack(layout, block).ep;
    }
    ep
}

/// The control of one plain BC7 block (None for the reserved mode).
fn plain_control(block: &[u8]) -> Option<Control> {
    bc7::unpack(block).map(|(c, _)| c)
}

/// The key of the plain run starting at `bytes`, read as `mode`.
fn plain_key(mode: Mode, bytes: &[u8]) -> Option<u64> {
    let blocks = bytes.chunks_exact(mode.block_bytes());
    if mode == Mode::Bc7 {
        key(mode, blocks.map(plain_control))
    } else {
        key(mode, blocks.map(|b| plain_endpoints(mode, b)))
    }
}

/// BC7 block `i`'s control code.
fn code(lanes: &LaneOutput, i: usize) -> usize {
    let l15 = lanes.lane(15);
    bc7::control_code(l15[2 * i], l15[2 * i + 1])
}

impl Twins {
    /// Gives a decoded BCPack chunk its anchor, if it has one.
    pub fn add_packed(&mut self, store: usize, chunk: usize, mode: Mode, lanes: &LaneOutput) {
        let blocks = lanes.target / mode.symbols_per_block();
        let page = PAGE as usize / mode.block_bytes();
        let run = run_blocks(mode);
        let states = if mode == Mode::Bc7 {
            vec![]
        } else {
            endpoint_states(mode, lanes)
        };
        let anchor = (0..blocks)
            .step_by(page)
            .take_while(|&a| a + run <= blocks)
            .find_map(|a| {
                let k = if mode == Mode::Bc7 {
                    key(mode, (a..a + run).map(|i| code(lanes, i)))
                } else {
                    let run: Option<Vec<Endpoints>> = states[a..a + run].iter().copied().collect();
                    key(mode, run?.into_iter())
                };
                k.map(|k| (a, k))
            });
        let Some((block, k)) = anchor else {
            return;
        };
        self.modes
            .entry(mode)
            .or_insert_with(ModeTwins::new)
            .anchored += 1;
        self.by_key.entry(k).or_default().push(self.anchors.len());
        self.anchors.push(Anchor {
            store,
            chunk,
            mode,
            block,
            candidates: vec![],
        });
    }

    /// Reads every 4 KiB page of one plain chunk's data, at virtual `vstart`.
    pub fn scan_plain(&mut self, store: usize, vstart: u64, data: &[u8]) {
        for at in (0..data.len()).step_by(PAGE as usize) {
            for mode in MODES {
                let Some(bytes) = data.get(at..at + run_blocks(mode) * mode.block_bytes()) else {
                    continue;
                };
                let Some(list) = plain_key(mode, bytes).and_then(|k| self.by_key.get(&k)) else {
                    continue;
                };
                for &a in list {
                    let anchor = &mut self.anchors[a];
                    let t = self.modes.get_mut(&anchor.mode).expect("anchored mode");
                    if anchor.candidates.len() < MAX_CANDIDATES {
                        anchor.candidates.push((store, vstart + at as u64));
                        t.candidates += 1;
                    } else {
                        t.dropped += 1;
                    }
                }
            }
        }
    }

    /// Confirms candidates on their whole chunk. `decode` gives a chunk's
    /// lanes again (they are not kept between the passes).
    pub fn verify(
        &mut self,
        stores: &[Store],
        mut decode: impl FnMut(usize, usize) -> Result<Option<LaneOutput>, String>,
    ) -> Result<(), String> {
        for anchor in &self.anchors {
            if anchor.candidates.is_empty() {
                continue;
            }
            let Some(lanes) = decode(anchor.store, anchor.chunk)? else {
                continue;
            };
            let mode = anchor.mode;
            let bb = mode.block_bytes() as u64;
            let len = (lanes.target / mode.symbols_per_block()) as u64 * bb;
            let before = anchor.block as u64 * bb;
            let t = self.modes.get_mut(&mode).expect("anchored mode");
            for &(store, at) in &anchor.candidates {
                let Some(start) = at.checked_sub(before) else {
                    continue;
                };
                let Some(twin) = stores[store].read_virtual(start, len)? else {
                    t.unreadable += 1;
                    continue;
                };
                if !confirms(mode, &lanes, &twin) {
                    continue;
                }
                t.twins += 1;
                for_each_root(mode, &lanes, |root| match root.half {
                    Half::Endpoints => {
                        t.endpoint_truths += 1;
                        t.endpoint_entries[root.entry] = true;
                    }
                    Half::Indices => {
                        t.index_truths += 1;
                        t.index_entries[root.entry] = true;
                    }
                });
                break;
            }
        }
        Ok(())
    }
}

/// Whether `twin` holds the chunk's blocks: equal endpoints on every
/// table-free block, or for BC7 a one-to-one map of codes onto controls.
fn confirms(mode: Mode, lanes: &LaneOutput, twin: &[u8]) -> bool {
    let bb = mode.block_bytes();
    let blocks = twin.chunks_exact(bb);
    if mode == Mode::Bc7 {
        let (mut forward, mut back) = (HashMap::new(), HashMap::new());
        return blocks.enumerate().all(|(i, b)| {
            let (c, control) = (code(lanes, i), plain_control(b));
            *forward.entry(c).or_insert(control) == control
                && *back.entry(control).or_insert(c) == c
        });
    }
    let fields = endpoint_fields(mode).len();
    endpoint_states(mode, lanes)
        .iter()
        .zip(blocks)
        .all(|(state, b)| match state {
            Some(s) => s[..fields] == plain_endpoints(mode, b)[..fields],
            None => true,
        })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};
    use crate::store::tests::{build, scratch};
    use crate::store::Store;

    /// A BC4 chunk's lanes: block i has endpoints (i % 7, 3 * i % 11) from
    /// zero, except block 1, which starts from dictionary entry 0.
    pub fn bc4_chunk(blocks: usize) -> LaneOutput {
        let mut l = hand_lanes(Mode::Bc4, blocks);
        for i in 0..blocks {
            set(
                &mut l,
                2,
                i,
                anaconda_bcpack::format::zigzag((i % 7) as i32),
            );
            set(
                &mut l,
                3,
                i,
                anaconda_bcpack::format::zigzag((3 * i % 11) as i32),
            );
        }
        set_refs(&mut l, Mode::Bc4, 1, 2, 0);
        l
    }

    /// The plain BC4 blocks of [`bc4_chunk`], block 1 given `entry_e0` as
    /// its true first endpoint.
    pub fn bc4_plain(blocks: usize, entry_e0: u8) -> Vec<u8> {
        let mut out = vec![0u8; blocks * 8];
        for i in 0..blocks {
            let (mut e0, e1) = ((i % 7) as u8, (3 * i % 11) as u8);
            if i == 1 {
                e0 = e0.wrapping_add(entry_e0);
            }
            bcn::pack_alpha(e0, e1, &[0; 16], &mut out[i * 8..i * 8 + 8]);
        }
        out
    }

    #[test]
    fn twins_confirm_from_a_later_page() {
        let blocks = 2048;
        let mut lanes = bc4_chunk(blocks);
        // Blocks 0 and 1 start from the table, so page 0 has no anchor.
        set_refs(&mut lanes, Mode::Bc4, 0, 1, 0);
        let mut plain = bc4_plain(blocks, 42);
        bcn::pack_alpha(9, 0, &[0; 16], &mut plain[..8]);
        let dir = scratch("twins-late");
        let path = dir.join("s.bin");
        let mut data: Vec<u8> = (0..PAGE as usize).map(|i| (i * 31 % 251) as u8).collect();
        data.extend_from_slice(&plain);
        let zlib = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        std::fs::write(&path, build(&[(0x20, zlib, 0, data.len() as u64)])).unwrap();
        let stores = [Store::open(&path).unwrap()];
        let mut twins = Twins::default();
        twins.add_packed(0, 0, Mode::Bc4, &lanes);
        assert_eq!(twins.anchors[0].block, PAGE as usize / 8);
        twins.scan_plain(
            0,
            stores[0].chunks[0].vstart,
            &stores[0].plain(0).unwrap().unwrap(),
        );
        assert_eq!(twins.modes[&Mode::Bc4].candidates, 1);
        twins
            .verify(&stores, |_, _| Ok(Some(lanes.clone())))
            .unwrap();
        let t = &twins.modes[&Mode::Bc4];
        assert_eq!(t.twins, 1);
        assert_eq!(t.endpoint_truths, 2, "blocks 0 and 1 start from the table");
        assert!(t.endpoint_entries[0]);
        // A twin that differs on a table-free block is refused.
        let mut wrong = plain.clone();
        bcn::pack_alpha(99, 0, &[0; 16], &mut wrong[(blocks - 1) * 8..]);
        assert!(!confirms(Mode::Bc4, &lanes, &wrong));
        assert!(confirms(Mode::Bc4, &lanes, &plain));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn bc7_codes_must_map_one_to_one() {
        let blocks = 4;
        let mut l = hand_lanes(Mode::Bc7, blocks);
        let codes = [3usize, 3, 7, 9];
        for (i, &c) in codes.iter().enumerate() {
            set(&mut l, 15, 2 * i, (c & 31) as u16);
            set(&mut l, 15, 2 * i + 1, (c >> 5) as u16);
        }
        let block = |mode: u8| {
            let mut b = [0u8; 16];
            b[0] = 1 << mode;
            b
        };
        let twin: Vec<u8> = [6, 6, 5, 4].iter().flat_map(|&m| block(m)).collect();
        assert!(confirms(Mode::Bc7, &l, &twin));
        let two_names: Vec<u8> = [6, 5, 5, 4].iter().flat_map(|&m| block(m)).collect();
        assert!(!confirms(Mode::Bc7, &l, &two_names));
        let one_name: Vec<u8> = [6, 6, 4, 4].iter().flat_map(|&m| block(m)).collect();
        assert!(!confirms(Mode::Bc7, &l, &one_name));
    }

    #[test]
    fn flat_runs_have_no_key() {
        assert_eq!(key(Mode::Bc4, [1u8, 1, 2, 2].into_iter()), None);
        let a = key(Mode::Bc4, [1u8, 2, 3, 4].into_iter());
        assert!(a.is_some());
        assert_ne!(a, key(Mode::Bc4, [1u8, 2, 4, 3].into_iter()));
        // BC7 compares only which blocks share a value.
        assert_eq!(
            key(Mode::Bc7, [5u8, 6, 7, 8, 5].into_iter()),
            key(Mode::Bc7, [1u8, 2, 3, 4, 1].into_iter())
        );
    }
}
