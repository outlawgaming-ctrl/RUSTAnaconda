//! Oracle O2 on the BC7 control codes. A BC7 block stores each anchor
//! pixel's index without its top bit, so in every real block that bit is
//! 0. The rank rule gives each used control code its mode, and gives the
//! codes of modes 1, 3, 4, 5, 6 and 7 their whole control
//! ([`bc7::ranked_codes`]). A mode does not change how a block's state is
//! rebuilt from its references, but a partition does change where its
//! anchors are.
//!
//! So the rebuild runs once with the ruled controls and a placeholder
//! partition for the open codes (modes 0 and 2). Then:
//! * each ruled code's blocks are checked against its anchors (the rule
//!   is wrong for a code if any of them fails);
//! * each open code's blocks are checked against the anchors of every
//!   partition of its mode. The right partition has no violations.
//!
//! Only blocks whose index state is wholly known are tested: no table entry
//! on its reference chain. No table value is read.

use anaconda_bcpack::bc7::{self, Control, PARTITION_BITS};
use anaconda_bcpack::rans::LaneOutput;

/// The top bit of an index state value (4 bits, aligned to the top).
const TOP: u8 = 8;

/// One open control code: a mode from the rank rule, partition unknown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenCode {
    pub code: usize,
    pub mode: u8,
    /// Blocks with this code and a wholly known index state.
    pub tested: u64,
    /// Per partition of the mode: blocks whose anchors under it have a top
    /// bit set.
    pub violations: Vec<u64>,
}

/// O2 over the chunks read so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Anchors {
    /// Blocks with a ruled code and a wholly known index state.
    pub ruled_tested: u64,
    /// Of those, blocks whose anchors under the ruled control have a top bit set.
    pub ruled_violations: u64,
    /// The open codes in rank order.
    pub open: Vec<OpenCode>,
}

/// The ruled controls, a placeholder partition 0 for the open codes, and
/// for each control code its index among the open codes.
pub(crate) fn tables() -> &'static (bc7::Tables, Vec<Option<usize>>) {
    static T: std::sync::OnceLock<(bc7::Tables, Vec<Option<usize>>)> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut tables = bc7::Tables::empty();
        let mut open_at = vec![None; tables.control.len()];
        let mut open = 0;
        for (code, mode, control) in bc7::ranked_codes() {
            let placeholder = Control {
                mode,
                partition: 0,
                rotation: 0,
                index_selection: 0,
            };
            tables.control[code] = Some(control.unwrap_or(placeholder));
            if control.is_none() {
                open_at[code] = Some(open);
                open += 1;
            }
        }
        (tables, open_at)
    })
}

/// Whether `st`'s index sets break the anchor rule under `c`.
pub(crate) fn breaks(c: Control, st: &bc7::State) -> bool {
    let set0 = (0..16).any(|p| c.anchors() >> p & 1 != 0 && st.ix[0][p] & TOP != 0);
    // A second index set (modes 4 and 5) has one subset: its anchor is pixel 0.
    let set1 = c.index_bits()[1] != 0 && st.ix[1][0] & TOP != 0;
    set0 || set1
}

impl Anchors {
    pub fn new() -> Anchors {
        let open = bc7::ranked_codes()
            .into_iter()
            .filter(|r| r.2.is_none())
            .map(|(code, mode, _)| OpenCode {
                code,
                mode,
                tested: 0,
                violations: vec![0; 1 << PARTITION_BITS[mode as usize]],
            })
            .collect();
        Anchors {
            ruled_tested: 0,
            ruled_violations: 0,
            open,
        }
    }

    /// Tests one BC7 chunk's blocks.
    pub fn add(&mut self, lanes: &LaneOutput) {
        let (tables, open_at) = tables();
        let open = &mut self.open;
        let (ruled_tested, ruled_violations) = (&mut self.ruled_tested, &mut self.ruled_violations);
        bc7::rebuild_with(
            lanes,
            tables,
            |_| {},
            |_, code, c, st, unk| {
                let Some(c) = c else {
                    return;
                };
                if unk.ix != [0, 0] {
                    return;
                }
                match open_at[code] {
                    Some(k) => {
                        let o = &mut open[k];
                        o.tested += 1;
                        for (partition, v) in o.violations.iter_mut().enumerate() {
                            let c = Control {
                                partition: partition as u8,
                                ..c
                            };
                            *v += breaks(c, st) as u64;
                        }
                    }
                    None => {
                        *ruled_tested += 1;
                        *ruled_violations += breaks(c, st) as u64;
                    }
                }
            },
        );
    }

    /// Violations of the descending assignment: inside a mode's runs, its
    /// open codes take its partitions from the highest down, as the ruled
    /// modes 1, 3 and 7 do.
    pub fn descending_violations(&self) -> u64 {
        let mut seen = [0usize; 8];
        self.open
            .iter()
            .map(|o| {
                let k = seen[o.mode as usize];
                seen[o.mode as usize] += 1;
                o.violations[o.violations.len() - 1 - k]
            })
            .sum()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set};
    use anaconda_bcpack::format::{self, Mode};

    /// Sets block `i`'s control code.
    pub(crate) fn set_code(l: &mut LaneOutput, i: usize, code: usize) {
        set(l, 15, 2 * i, (code & 31) as u16);
        set(l, 15, 2 * i + 1, (code >> 5) as u16);
    }

    /// Sets the residual of pixel `p` of index set 0 of block `i`
    /// (references zero, so it is the pixel's value modulo 2^bits).
    pub(crate) fn set_index(l: &mut LaneOutput, i: usize, p: usize, v: i32) {
        let (row, col) = (p / 4, p % 4);
        let lane = bc7::INDEX_LANES[0][row];
        let at = 2 * i + col / 2;
        let (mut left, mut right) = bc7::index_pair(l.lane(lane)[at], row);
        let code = format::zigzag(v);
        if col % 2 == 0 {
            left = code;
        } else {
            right = code;
        }
        set(l, lane, at, bc7::index_symbol(left, right, row));
    }

    #[test]
    fn anchors_pick_the_partition() {
        let a = Anchors::new();
        let mode2: Vec<&OpenCode> = a.open.iter().filter(|o| o.mode == 2).collect();
        assert_eq!(a.open.len(), 80);
        assert_eq!(mode2.len(), 64);
        let code = mode2[0].code;
        // Two blocks of the first mode-2 code; pixel 15 (an anchor of
        // subset 2 in many three-subset partitions) has its top bit set,
        // so every partition that anchors pixel 15 is ruled out.
        let mut l = hand_lanes(Mode::Bc7, 2);
        for i in 0..2 {
            set_code(&mut l, i, code);
            set_index(&mut l, i, 15, -2); // 2-bit value 2: top bit set
        }
        let mut a = Anchors::new();
        a.add(&l);
        let o = a.open.iter().find(|o| o.code == code).unwrap();
        assert_eq!(o.tested, 2);
        for (p, &v) in o.violations.iter().enumerate() {
            let c = Control {
                mode: 2,
                partition: p as u8,
                rotation: 0,
                index_selection: 0,
            };
            let expected = if c.anchors() >> 15 & 1 != 0 { 2 } else { 0 };
            assert_eq!(v, expected, "partition {p}");
        }
        assert!(o.violations.contains(&0) && o.violations.contains(&2));
        assert_eq!(a.ruled_tested, 0);
    }

    #[test]
    fn ruled_codes_are_checked_and_unknown_codes_skipped() {
        let ruled = bc7::ranked_codes()
            .into_iter()
            .find(|r| r.1 == 6)
            .map(|r| r.0)
            .unwrap();
        let mut l = hand_lanes(Mode::Bc7, 3);
        set_code(&mut l, 0, ruled);
        set_code(&mut l, 1, ruled);
        set_index(&mut l, 1, 0, -8); // mode 6: 4-bit value 8, top bit set
        set_code(&mut l, 2, 511); // not a used code
        let mut a = Anchors::new();
        a.add(&l);
        assert_eq!((a.ruled_tested, a.ruled_violations), (2, 1));
        assert!(a.open.iter().all(|o| o.tested == 0));
    }

    #[test]
    fn descending_assignment_sums_its_partitions() {
        let mut a = Anchors::new();
        // The first open code of mode 0 descends from partition 15.
        let first0 = a.open.iter().position(|o| o.mode == 0).unwrap();
        a.open[first0].violations[15] = 3;
        a.open[first0].violations[14] = 100;
        assert_eq!(a.descending_violations(), 3);
    }
}
