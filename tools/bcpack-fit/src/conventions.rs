//! Oracle O5: the encoder's block conventions, counted on table-free blocks.
//!
//! Each BCPack residual is as wide as its endpoint field, so the residuals
//! say nothing about a table value on their own. A convention the encoder
//! keeps on every block does, once it is shown with no exception: the
//! order of a block's two endpoints against the index codes it uses, or a
//! fixed endpoint pair on blocks whose pixels do not depend on their
//! endpoints. Endpoints wrap modulo the field width, so an order rule seen
//! through a table entry's tree of blocks can pin the entry.
//!
//! This counts, per channel of each mode, on blocks whose endpoints and
//! indices are known from the chunk alone:
//! * the order of the stored endpoints per set of index codes used;
//! * on blocks that use one code only, how the endpoint they leave unused
//!   relates to the one they use;
//! * the endpoint pairs of blocks whose pixels do not depend on them.
//!
//! The index tables it reads are the clean ones: BC1's quad codebook and
//! the measured BC3/4/5 pair ranks. BC3's colour indices need its quadrant
//! ranks, which are not measured yet, so BC3's colour channel counts the
//! order alone. No dictionary or window value is read.

use crate::census::endpoint_states;
use anaconda_bcpack::bc1::{self, QuadTable, Window};
use anaconda_bcpack::bcn;
use anaconda_bcpack::format::{self, Mode};
use anaconda_bcpack::rans::LaneOutput;
use std::collections::BTreeMap;

const QUADS: &str = include_str!("../../../crates/bcpack/data/bc1_quad_table.json");
const BC3: &str = include_str!("../../../crates/bcpack/data/measured/bc3.json");
const BC4: &str = include_str!("../../../crates/bcpack/data/measured/bc4.json");
const BC5: &str = include_str!("../../../crates/bcpack/data/measured/bc5.json");

/// Distinct endpoint pairs kept for blocks whose pixels ignore them; the
/// rest are counted together.
pub const FREE_PAIRS: usize = 32;
/// The largest stored endpoint of an alpha channel and of a colour one.
const ALPHA_MAX: u32 = 255;
const COLOUR_MAX: u32 = 0xFFFF;

/// One channel's counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Channel {
    pub name: &'static str,
    /// Per set of index codes used (bit `c` = code `c`; one entry when the
    /// indices are unknown): blocks whose stored endpoints compare
    /// `e0 > e1`, `e0 == e1`, `e0 < e1`, unsigned.
    pub order: Vec<[u64; 3]>,
    /// The same, comparing the endpoints as signed bytes (BC4 SNORM).
    /// Empty for colour channels.
    pub order_signed: Vec<[u64; 3]>,
    /// Blocks that use code 0 only, then code 1 only: the endpoint they
    /// leave unused equals the used one, is 0, is the field's maximum, or
    /// is something else.
    pub unused: [[u64; 4]; 2],
    /// Blocks whose pixels do not depend on their endpoints (BC1: three
    /// colours with code 3 only; BC4: six values with codes 6 and 7 only):
    /// their pair `e0 << 16 | e1`, the first [`FREE_PAIRS`] distinct ones.
    pub free: BTreeMap<u32, u64>,
    pub free_other: u64,
    /// The same with BC4's six values read as SNORM (`e0 <= e1` as signed
    /// bytes). Empty for colour channels.
    pub free_signed: BTreeMap<u32, u64>,
    pub free_signed_other: u64,
}

/// Counts `pair` in `map` while it holds fewer than [`FREE_PAIRS`] pairs,
/// else in `other`.
fn keep(map: &mut BTreeMap<u32, u64>, other: &mut u64, pair: u32) {
    if map.contains_key(&pair) || map.len() < FREE_PAIRS {
        *map.entry(pair).or_default() += 1;
    } else {
        *other += 1;
    }
}

/// A stored BC4 endpoint as an offset value whose unsigned order is the
/// signed order of the byte.
fn signed(v: u32) -> u32 {
    v ^ 0x80
}

/// `a` against `b`: 0 when greater, 1 when equal, 2 when less (the order
/// columns).
pub(crate) fn order<T: Ord>(a: T, b: T) -> usize {
    match a.cmp(&b) {
        std::cmp::Ordering::Greater => 0,
        std::cmp::Ordering::Equal => 1,
        std::cmp::Ordering::Less => 2,
    }
}

impl Channel {
    fn new(name: &'static str, masks: usize, signed: bool) -> Channel {
        Channel {
            name,
            order: vec![[0; 3]; masks],
            order_signed: if signed {
                vec![[0; 3]; masks]
            } else {
                Vec::new()
            },
            unused: [[0; 4]; 2],
            free: BTreeMap::new(),
            free_other: 0,
            free_signed: BTreeMap::new(),
            free_signed_other: 0,
        }
    }

    /// Counts one block: its stored endpoints, the codes it uses, its
    /// field maximum, and whether its pixels ignore its endpoints, read
    /// unsigned and (alpha channels) signed.
    fn add(&mut self, e: [u32; 2], codes: Option<u32>, max: u32, free: [bool; 2]) {
        let mask = codes.unwrap_or(0) as usize;
        self.order[mask][order(e[0], e[1])] += 1;
        if !self.order_signed.is_empty() {
            self.order_signed[mask][order(signed(e[0]), signed(e[1]))] += 1;
        }
        if let Some(c @ (1 | 2)) = codes {
            let (used, unused) = if c == 1 { (e[0], e[1]) } else { (e[1], e[0]) };
            let class = if unused == used {
                0
            } else if unused == 0 {
                1
            } else if unused == max {
                2
            } else {
                3
            };
            self.unused[c as usize - 1][class] += 1;
        }
        let pair = e[0] << 16 | e[1];
        if free[0] {
            keep(&mut self.free, &mut self.free_other, pair);
        }
        if free[1] {
            keep(&mut self.free_signed, &mut self.free_signed_other, pair);
        }
    }
}

/// O5 for one mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conventions {
    /// Blocks counted: endpoints and indices known from the chunk alone.
    pub tested: u64,
    pub channels: Vec<Channel>,
}

/// The index codes a BC4 half-block uses, and its stored endpoints.
fn alpha(b: &[u8]) -> ([u32; 2], u32) {
    let v = u64::from_le_bytes(b[..8].try_into().unwrap());
    let codes = (0..16).fold(0, |m, p| m | 1 << (v >> (16 + 3 * p) & 7));
    ([b[0] as u32, b[1] as u32], codes)
}

/// The index codes a BC1 colour block uses, and its stored endpoints.
pub(crate) fn colour(b: &[u8]) -> ([u32; 2], u32) {
    let c0 = u16::from_le_bytes([b[0], b[1]]) as u32;
    let c1 = u16::from_le_bytes([b[2], b[3]]) as u32;
    let w = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let codes = (0..16).fold(0, |m, p| m | 1 << (w >> (2 * p) & 3));
    ([c0, c1], codes)
}

/// Six-value BC4 blocks using only codes 6 and 7 (the literal ends of the
/// range), read unsigned (UNORM) and signed (SNORM).
fn alpha_free(e: [u32; 2], codes: u32) -> [bool; 2] {
    let only_literals = codes & !0xC0 == 0;
    [
        only_literals && e[0] <= e[1],
        only_literals && signed(e[0]) <= signed(e[1]),
    ]
}

/// Three-colour BC1 blocks using only code 3 (transparent black).
fn colour_free(e: [u32; 2], codes: u32) -> bool {
    e[0] <= e[1] && codes == 1 << 3
}

impl Conventions {
    pub fn new(mode: Mode) -> Option<Conventions> {
        let channels = match mode {
            Mode::Bc1 => vec![Channel::new("colour", 16, false)],
            Mode::Bc3 => vec![
                Channel::new("alpha", 256, true),
                Channel::new("colour", 1, false),
            ],
            Mode::Bc4 => vec![Channel::new("red", 256, true)],
            Mode::Bc5 => vec![
                Channel::new("red", 256, true),
                Channel::new("green", 256, true),
            ],
            _ => return None,
        };
        Some(Conventions {
            tested: 0,
            channels,
        })
    }

    /// Counts one chunk's table-free blocks.
    pub fn add(&mut self, mode: Mode, lanes: &LaneOutput) {
        let blocks = rebuilt(mode, lanes);
        let bb = mode.block_bytes();
        let states = endpoint_states(mode, lanes);
        for (i, state) in states.iter().enumerate() {
            // Index references reach a table only through lane 1.
            let (_, x) = format::block_references(mode, lanes, i);
            if state.is_none() || x != 0 {
                continue;
            }
            self.tested += 1;
            let b = &blocks[i * bb..(i + 1) * bb];
            match mode {
                Mode::Bc1 => {
                    let (e, codes) = colour(b);
                    let free = [colour_free(e, codes), false];
                    self.channels[0].add(e, Some(codes), COLOUR_MAX, free);
                }
                Mode::Bc3 => {
                    // BC3 alpha is unsigned only.
                    let (e, codes) = alpha(b);
                    let free = [alpha_free(e, codes)[0], false];
                    self.channels[0].add(e, Some(codes), ALPHA_MAX, free);
                    let (e, _) = colour(&b[8..]);
                    self.channels[1].add(e, None, COLOUR_MAX, [false; 2]);
                }
                _ => {
                    for (k, ch) in self.channels.iter_mut().enumerate() {
                        let (e, codes) = alpha(&b[8 * k..]);
                        ch.add(e, Some(codes), ALPHA_MAX, alpha_free(e, codes));
                    }
                }
            }
        }
    }
}

/// The chunk's blocks with clean index tables and no endpoint table: right
/// wherever no table entry is on the block's reference chain.
pub(crate) fn rebuilt(mode: Mode, lanes: &LaneOutput) -> Vec<u8> {
    if mode == Mode::Bc1 {
        let window = Window {
            slots: [[0; 6]; 256],
            fitted: [false; 256],
        };
        return bc1::assemble(lanes, &window, quads()).blocks;
    }
    bcn::assemble(lanes, pair_tables(mode)).blocks
}

pub(crate) fn quads() -> &'static QuadTable {
    static Q: std::sync::OnceLock<QuadTable> = std::sync::OnceLock::new();
    Q.get_or_init(|| QuadTable::from_json(QUADS).expect("clean quad codebook"))
}

fn pair_tables(mode: Mode) -> &'static bcn::Tables {
    static T: std::sync::OnceLock<[bcn::Tables; 3]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        let load = |l, text| bcn::Tables::from_json(l, text).expect("measured pair ranks");
        [
            load(&bcn::BC3, BC3),
            load(&bcn::BC4, BC4),
            load(&bcn::BC5, BC5),
        ]
    });
    match mode {
        Mode::Bc3 => &t[0],
        Mode::Bc4 => &t[1],
        _ => &t[2],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};

    /// The per-order totals of a channel over every set of codes.
    fn orders(ch: &Channel) -> [u64; 3] {
        ch.order
            .iter()
            .fold([0; 3], |a, o| [a[0] + o[0], a[1] + o[1], a[2] + o[2]])
    }

    #[test]
    fn bc4_blocks_are_counted_by_order_and_codes() {
        // Block 0: zero reference, residuals e0 = +3, e1 = -2 (state 3, 254;
        // stored 0x83, 0x7E), all indices at the first pair rank.
        // Block 1: copies block 0 with e1 + 10 (state 8, stored 0x88).
        // Block 2: starts from a dictionary entry: not counted.
        // Block 3: zero endpoint reference, but its indices start from a
        // dictionary entry: not counted.
        let mut l = hand_lanes(Mode::Bc4, 4);
        set(&mut l, 2, 0, format::zigzag(3));
        set(&mut l, 3, 0, format::zigzag(-2));
        set_refs(&mut l, Mode::Bc4, 1, 1, 0);
        set(&mut l, 3, 1, format::zigzag(10));
        set_refs(&mut l, Mode::Bc4, 2, 3, 0);
        set_refs(&mut l, Mode::Bc4, 3, 0, 5);
        let mut c = Conventions::new(Mode::Bc4).unwrap();
        c.add(Mode::Bc4, &l);
        assert_eq!(c.tested, 2);
        let t = pair_tables(Mode::Bc4);
        let first = t.pairs.pairs[0];
        let codes =
            1 << bcn::ALPHA_CODE[first[0] as usize] | 1 << bcn::ALPHA_CODE[first[1] as usize];
        let ch = &c.channels[0];
        assert_eq!(ch.order[codes], [1, 0, 1]);
        // As signed bytes 0x83 is -125, 0x88 is -120 and 0x7E is 126.
        assert_eq!(ch.order_signed[codes], [0, 0, 2]);
        assert_eq!(orders(ch), [1, 0, 1]);
    }

    #[test]
    fn bc5_and_bc3_channels_read_their_own_half() {
        // BC5 block 0: red e0 = +3, green e1 = +3. Block 1 copies block 0's
        // endpoints and indices: its indices are known, but through lane 1.
        let mut l = hand_lanes(Mode::Bc5, 2);
        set(&mut l, 2, 0, format::zigzag(3));
        set(&mut l, 3, 1, format::zigzag(3));
        set_refs(&mut l, Mode::Bc5, 1, 1, 1);
        let mut c = Conventions::new(Mode::Bc5).unwrap();
        c.add(Mode::Bc5, &l);
        assert_eq!(c.tested, 1);
        assert_eq!(orders(&c.channels[0]), [1, 0, 0]);
        assert_eq!(orders(&c.channels[1]), [0, 0, 1]);

        // BC3: R0 = +1 puts the colour block's c0 above c1.
        let mut l = hand_lanes(Mode::Bc3, 1);
        set(&mut l, 7, 0, format::zigzag(1));
        let mut c = Conventions::new(Mode::Bc3).unwrap();
        c.add(Mode::Bc3, &l);
        assert_eq!(c.channels[1].order, [[1, 0, 0]]);
        assert_eq!(orders(&c.channels[0]), [0, 1, 0], "alpha state 0, 0");
    }

    #[test]
    fn bc1_blocks_are_counted() {
        // Block 0: zero reference, zero residuals: c0 == c1. Block 1 has an
        // index reference before the chunk: not counted.
        let mut l = hand_lanes(Mode::Bc1, 2);
        set_refs(&mut l, Mode::Bc1, 1, 0, 5);
        let mut c = Conventions::new(Mode::Bc1).unwrap();
        c.add(Mode::Bc1, &l);
        assert_eq!(c.tested, 1);
        assert_eq!(orders(&c.channels[0]), [0, 1, 0]);
    }

    #[test]
    fn unused_endpoints_and_free_pairs() {
        let mut ch = Channel::new("red", 256, true);
        ch.add([9, 9], Some(1), ALPHA_MAX, [false; 2]);
        ch.add([9, 0], Some(1), ALPHA_MAX, [false; 2]);
        ch.add([255, 7], Some(2), ALPHA_MAX, [false; 2]);
        ch.add([4, 7], Some(4), ALPHA_MAX, [false; 2]);
        assert_eq!(ch.unused, [[1, 1, 0, 0], [0, 0, 1, 0]]);
        let mut colour = Channel::new("colour", 16, false);
        colour.add([0, COLOUR_MAX], Some(1), COLOUR_MAX, [false; 2]);
        assert_eq!(colour.unused[0], [0, 0, 1, 0]);
        assert_eq!(alpha_free([0, 255], 0xC0), [true, false]);
        assert_eq!(alpha_free([5, 5], 0x40), [true, true]);
        assert_eq!(alpha_free([0x90, 0x10], 0xC0), [false, true]);
        assert_eq!(alpha_free([0x10, 0x90], 0xC1), [false, false]);
        assert!(colour_free([1, 2], 8) && !colour_free([2, 1], 8) && !colour_free([1, 2], 9));
        for k in 0..FREE_PAIRS as u32 + 2 {
            ch.add([0, k], Some(0x80), ALPHA_MAX, [true, false]);
        }
        ch.add([0, 0], Some(0x80), ALPHA_MAX, [true, false]);
        assert_eq!(ch.free.len(), FREE_PAIRS);
        assert_eq!(ch.free[&0], 2);
        assert_eq!(ch.free_other, 2);
        ch.add([0x90, 0x10], Some(0xC0), ALPHA_MAX, [false, true]);
        assert_eq!(ch.free_signed.get(&(0x90 << 16 | 0x10)), Some(&1));
        assert!(!ch.free.contains_key(&(0x90 << 16 | 0x10)));
    }

    #[test]
    fn colour_and_alpha_blocks_parse() {
        let mut b = [0u8; 8];
        b[0..2].copy_from_slice(&0x1234u16.to_le_bytes());
        b[2..4].copy_from_slice(&0x0042u16.to_le_bytes());
        b[4..8].copy_from_slice(&(3u32 << 30 | 2).to_le_bytes());
        assert_eq!(colour(&b), ([0x1234, 0x42], 0b1101));
        let v: u64 = 0x10 | 0x20 << 8 | 5 << 16 | 7 << (16 + 45);
        assert_eq!(alpha(&v.to_le_bytes()), ([0x10, 0x20], 1 << 5 | 1 << 7 | 1));
    }
}
