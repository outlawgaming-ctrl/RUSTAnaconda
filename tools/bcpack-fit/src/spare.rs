//! The spare range of BC7's residual codes. A BC7 residual is applied
//! modulo its field's width (`p` bits of an endpoint, `b` of an index),
//! but most BC7 lanes hold wider codes than that: 8-bit codes for 5-bit
//! endpoints, 4-bit codes for 2-bit indices. An encoder that writes the
//! nearest residual modulo `2^p` never uses the spare codes, and its
//! residuals tell nothing about the value they apply to. One that writes
//! the plain difference `target - reference` never wraps, and then every
//! residual bounds its reference: `reference + d` is in `[0, 2^p)`, which
//! can pin a table entry through the blocks that start from it.
//!
//! On every BC7 block this counts each residual code per field width, and
//! on fields whose reference value is known from the chunk alone, how
//! many of the codes would wrap. No table value is read: the controls are
//! the rank rule's ([`crate::anchors::tables`]); a mode-0 or mode-2 code's
//! partition, which is open, does not change the state.

use anaconda_bcpack::bc7::{self, State, Unknown};
use anaconda_bcpack::format::{self, Mode, Source};
use anaconda_bcpack::rans::LaneOutput;

/// Residual codes of one field width.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Range {
    /// Codes seen, by value.
    pub codes: Vec<u64>,
    /// Codes on fields whose reference value is known.
    pub tested: u64,
    /// Of those, the codes whose plain difference leaves `[0, 2^bits)`.
    pub wraps: u64,
}

impl Range {
    fn new(codes: usize) -> Range {
        Range {
            codes: vec![0; codes],
            tested: 0,
            wraps: 0,
        }
    }

    /// Counts one code of a `bits`-wide field, with its reference value
    /// when known.
    fn add(&mut self, code: u16, bits: u32, reference: Option<u8>) {
        self.codes[code as usize] += 1;
        if let Some(r) = reference {
            self.tested += 1;
            let to = r as i32 + format::unzigzag(code);
            self.wraps += !(0..1 << bits).contains(&to) as u64;
        }
    }

    /// Codes at or past `2^bits`: the ones the nearest residual never uses.
    pub fn beyond(&self, bits: u32) -> u64 {
        self.codes.iter().skip(1 << bits).sum()
    }
}

/// The spare-range counts of the BC7 chunks read so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spare {
    /// Endpoint residuals, by field precision (index 0 unused).
    pub endpoints: Vec<Range>,
    /// Index residuals, by index bits (index 0 and 1 unused).
    pub indices: Vec<Range>,
}

/// Endpoint lanes hold codes of up to 8 bits, index nibbles 4.
const ENDPOINT_CODES: usize = 256;
const INDEX_CODES: usize = 16;

impl Spare {
    pub fn new() -> Spare {
        Spare {
            endpoints: vec![Range::new(ENDPOINT_CODES); 9],
            indices: vec![Range::new(INDEX_CODES); 5],
        }
    }

    /// Counts one BC7 chunk.
    pub fn add(&mut self, lanes: &LaneOutput) {
        let (tables, _) = crate::anchors::tables();
        let all = Unknown {
            ep: [0xFF; 3],
            ix: [0xFFFF; 2],
        };
        let zero = (State::default(), Unknown::default());
        let entry = (State::default(), all);
        // The states the rebuild has visited, as a ring like the rebuild's.
        let mut hist = vec![(State::default(), all); 256];
        bc7::rebuild_with(
            lanes,
            tables,
            |_| {},
            |i, _, c, st, unk| {
                if let Some(c) = c {
                    let (er, xr) = format::block_references(Mode::Bc7, lanes, i);
                    let pick = |r: usize| match format::source(i, r) {
                        Source::Zero => &zero,
                        Source::Block(j) => &hist[j & 255],
                        Source::Dictionary(_) => &entry,
                    };
                    let (e, x) = (pick(er), pick(xr));
                    self.endpoints(lanes, i, c, e);
                    self.indices(lanes, i, c, x);
                }
                hist[i & 255] = (*st, *unk);
            },
        );
    }

    /// Block `i`'s endpoint codes against its reference `e`, as
    /// `bc7::apply` reads them.
    fn endpoints(&mut self, lanes: &LaneOutput, i: usize, c: bc7::Control, e: &(State, Unknown)) {
        let subsets = c.subsets();
        let common = subsets.min(e.0.subsets as usize);
        for (ch, &p) in c.precision().iter().enumerate() {
            if p == 0 {
                continue;
            }
            for row in 0..subsets {
                let Some(lane) = bc7::endpoint_lane(subsets, row, ch) else {
                    continue;
                };
                let from = if row < common { row } else { 0 };
                for k in 0..2 {
                    let col = 2 * ch + k;
                    let code = lanes.lane(lane)[2 * i + k];
                    let known = e.1.ep[from] >> col & 1 == 0;
                    let reference = known.then(|| e.0.ep[from][col] >> (8 - p));
                    self.endpoints[p as usize].add(code, p as u32, reference);
                }
            }
        }
    }

    /// Block `i`'s index codes against its reference `x`.
    fn indices(&mut self, lanes: &LaneOutput, i: usize, c: bc7::Control, x: &(State, Unknown)) {
        for (set, &b) in c.index_bits().iter().enumerate() {
            if b == 0 {
                continue;
            }
            for (p, code) in bc7::index_codes(lanes, i, set).into_iter().enumerate() {
                let known = x.1.ix[set] >> p & 1 == 0;
                let reference = known.then(|| x.0.ix[set][p] >> (4 - b));
                self.indices[b as usize].add(code, b as u32, reference);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anchors::tests::{set_code, set_index};
    use crate::census::tests::{hand_lanes, set, set_refs};

    /// The first ruled code of `mode`.
    fn code_of(mode: u8) -> usize {
        bc7::ranked_codes()
            .into_iter()
            .find(|r| r.1 == mode && r.2.is_some())
            .unwrap()
            .0
    }

    #[test]
    fn plain_differences_and_wraps_are_counted() {
        // Mode 6: one subset, R at 8 bits (7 + p-bit), index set 0 at 4 bits.
        let code = code_of(6);
        let mut l = hand_lanes(Mode::Bc7, 3);
        for i in 0..3 {
            set_code(&mut l, i, code);
        }
        // Block 0 (zero reference): R0 residual +5, no wrap. Block 1 copies
        // block 0 with R0 residual -7: 5 - 7 wraps below 0. Block 2 starts
        // from a dictionary entry: its codes are seen, not tested.
        set(&mut l, 2, 0, format::zigzag(5));
        // G0 is 7 bits: block 1's 100 - 3 stays in range, where a zero
        // reference (0 - 3) or an unshifted one (200 - 3) would wrap.
        set(&mut l, 3, 0, format::zigzag(100));
        // Block 1's indices start from zero, not block 0: 0 - 3 wraps
        // where 7 - 3 would not.
        set_index(&mut l, 0, 1, 7);
        set_refs(&mut l, Mode::Bc7, 1, 1, 0);
        set(&mut l, 2, 2, format::zigzag(-7));
        set(&mut l, 3, 2, format::zigzag(-3));
        set_index(&mut l, 1, 1, -3);
        set_refs(&mut l, Mode::Bc7, 2, 3, 3);
        let mut s = Spare::new();
        s.add(&l);
        let r8 = &s.endpoints[8];
        assert_eq!(r8.codes[format::zigzag(5) as usize], 1);
        assert_eq!(r8.codes[format::zigzag(-7) as usize], 1);
        // Mode 6 has 8 R codes per block (R0, R1 on lanes 2) plus G, B, A:
        // count per block = 2 * 4 channels, and 3 blocks.
        let all: u64 = s
            .endpoints
            .iter()
            .map(|r| r.codes.iter().sum::<u64>())
            .sum();
        assert_eq!(all, 3 * 8);
        let tested: u64 = s.endpoints.iter().map(|r| r.tested).sum();
        assert_eq!(tested, 2 * 8, "block 2's reference is a table entry");
        let wraps: u64 = s.endpoints.iter().map(|r| r.wraps).sum();
        assert_eq!(wraps, 1);
        // Index set 0: 16 codes per block at 4 bits, the first two blocks tested.
        assert_eq!(s.indices[4].codes.iter().sum::<u64>(), 3 * 16);
        assert_eq!((s.indices[4].tested, s.indices[4].wraps), (2 * 16, 1));
    }

    #[test]
    fn beyond_counts_the_spare_codes() {
        let mut r = Range::new(ENDPOINT_CODES);
        r.add(31, 5, None);
        r.add(32, 5, None);
        r.add(200, 5, Some(3));
        assert_eq!(r.beyond(5), 2);
        // 200 is +100: 3 + 100 leaves [0, 32).
        assert_eq!((r.tested, r.wraps), (1, 1));
    }
}
