//! The BC1 window from exact colour matches (clean BCPack tables plan, step
//! 4). Index codes 0 and 1 show a block's endpoints themselves, in both
//! colour modes, so a block that uses code 0 has pixels of exactly colour
//! c0. Next to a block of known colours (table-free, or starting from a slot
//! whose seed no block rules out), a slot block's used endpoint often has
//! exactly a colour the neighbour uses. Each such pairing votes for the
//! whole R, G, B of the slot's field 0 or field 1 at once: the true value
//! gathers every exact match, while the other pairings spread over the
//! 65536 colours. Unlike [`crate::smooth`], all three channels must agree.

use crate::census::WINDOW_SLOTS;
use crate::window::{all_blocks, Block, WIDTHS};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};
use std::cmp::Reverse;

/// Colours of one endpoint: R, G, B packed.
const COLOURS: usize = WIDTHS[0] * WIDTHS[1] * WIDTHS[2];

/// Neighbours compared: the blocks up to two before and after in the chunk.
const NEAR: [isize; 4] = [-2, -1, 1, 2];

/// Values kept per field in the report.
const TOP: usize = 8;

fn pack(c: [usize; 3]) -> usize {
    (c[0] * WIDTHS[1] + c[1]) * WIDTHS[2] + c[2]
}

fn unpack(k: usize) -> [usize; 3] {
    [
        k / (WIDTHS[1] * WIDTHS[2]),
        k / WIDTHS[2] % WIDTHS[1],
        k % WIDTHS[2],
    ]
}

/// Endpoint `e` (0 or 1) of fields `f`.
fn endpoint(f: &[usize; 6], e: usize) -> [usize; 3] {
    [f[3 * e], f[3 * e + 1], f[3 * e + 2]]
}

/// Per slot, half and field (0: R0 G0 B0, 1: R1 G1 B1): votes for each
/// colour.
pub struct Exact {
    /// Absolute values of the slots whose blocks count as known neighbours.
    known: Vec<Option<[usize; 6]>>,
    votes: Vec<[[Vec<u32>; 2]; 2]>,
}

impl Exact {
    /// `known`: per slot, its value where it may serve as a neighbour.
    pub fn new(known: Vec<Option<[usize; 6]>>) -> Exact {
        assert_eq!(known.len(), WINDOW_SLOTS);
        Exact {
            known,
            votes: (0..WINDOW_SLOTS).map(|_| Default::default()).collect(),
        }
    }

    /// A known block's absolute fields, seen from a block of slot `s`.
    fn absolute(&self, n: &Block, s: usize) -> Option<[usize; 6]> {
        match n.slot {
            None => Some(n.f),
            Some(t) if t != s => {
                let v = self.known[t]?;
                Some(std::array::from_fn(|k| (v[k] + n.f[k]) % WIDTHS[k % 3]))
            }
            Some(_) => None,
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        let all = all_blocks(lanes);
        for (i, (b, known)) in all.iter().enumerate() {
            let (Some(s), true) = (b.slot, *known) else {
                continue;
            };
            for d in NEAR {
                let Some((n, true)) = i.checked_add_signed(d).and_then(|j| all.get(j)) else {
                    continue;
                };
                let Some(abs) = self.absolute(n, s) else {
                    continue;
                };
                for x in (0..2).filter(|&x| b.codes & 1 << x != 0) {
                    let sums = endpoint(&b.f, x);
                    for y in (0..2).filter(|&y| n.codes & 1 << y != 0) {
                        let colour = endpoint(&abs, y);
                        let v: [usize; 3] =
                            std::array::from_fn(|c| (colour[c] + WIDTHS[c] - sums[c]) % WIDTHS[c]);
                        let t = &mut self.votes[s][half][x];
                        if t.is_empty() {
                            t.resize(COLOURS, 0);
                        }
                        t[pack(v)] += 1;
                    }
                }
            }
        }
    }

    /// Field `x` of slot `s` over `halves`: the most voted colours with
    /// their votes, most first (the lowest colour among equals), and all
    /// votes.
    fn ranked(&self, s: usize, x: usize, halves: &[usize]) -> (Vec<([usize; 3], u64)>, u64) {
        let mut all = vec![0u64; COLOURS];
        for &h in halves {
            for (a, &n) in all.iter_mut().zip(&self.votes[s][h][x]) {
                *a += u64::from(n);
            }
        }
        let total = all.iter().sum();
        let mut v: Vec<(usize, u64)> = all.into_iter().enumerate().filter(|x| x.1 != 0).collect();
        v.sort_by_key(|&(k, n)| (Reverse(n), k));
        v.truncate(TOP);
        (v.into_iter().map(|(k, n)| (unpack(k), n)).collect(), total)
    }

    /// Slot `s`'s most voted value over `halves`, or None where a field has
    /// no vote.
    pub fn best(&self, s: usize, halves: &[usize]) -> Option<[usize; 6]> {
        let mut v = [0; 6];
        for x in 0..2 {
            let c = self.ranked(s, x, halves).0.first()?.0;
            v[3 * x..3 * x + 3].copy_from_slice(&c);
        }
        Some(v)
    }

    /// A row per slot with votes: per field the most voted colours and all
    /// votes; each half's best value.
    pub fn report(&self) -> Value {
        let rows: Vec<Value> = (0..WINDOW_SLOTS)
            .filter(|&s| self.votes[s].iter().flatten().any(|t| !t.is_empty()))
            .map(|s| {
                let fields: Vec<Value> = (0..2)
                    .map(|x| {
                        let (top, total) = self.ranked(s, x, &[0, 1]);
                        let top: Vec<Value> = top
                            .iter()
                            .map(|(c, n)| json!([c[0], c[1], c[2], n]))
                            .collect();
                        json!({"top": top, "total": total})
                    })
                    .collect();
                json!({
                    "slot": s,
                    "known": self.known[s].is_some(),
                    "fields": fields,
                    "halves": [self.best(s, &[0]), self.best(s, &[1])],
                })
            })
            .collect();
        Value::Array(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};
    use crate::conventions::quads;
    use anaconda_bcpack::format::{self, Mode};

    /// The quad symbol whose four pixels all use code `c`.
    fn only(c: u8) -> u16 {
        quads().codes.iter().position(|q| *q == [c; 4]).unwrap() as u16
    }

    /// Gives block `i` endpoint residuals `r` (modulo each width) and every
    /// pixel code `c`.
    fn block(l: &mut LaneOutput, i: usize, r: [usize; 6], c: u8) {
        for (k, &v) in r.iter().enumerate() {
            let w = WIDTHS[k % 3] as i32;
            let v = v as i32 % w;
            let signed = if v >= w / 2 { v - w } else { v };
            set(l, 2 + k, i, format::zigzag(signed));
        }
        for lane in 8..12 {
            set(l, lane, i, only(c));
        }
    }

    fn plus(a: [usize; 6], b: [usize; 6]) -> [usize; 6] {
        std::array::from_fn(|k| (a[k] + b[k]) % WIDTHS[k % 3])
    }

    #[test]
    fn used_endpoints_that_match_vote_for_the_slot() {
        // Slot 200 holds v; slot 100 is known to hold u. Block 0 starts
        // from slot 200 and shows only its c0, A; table-free block 1 is
        // flat at A. Block 2 starts from slot 200 and shows only its c1, B;
        // block 3 (from slot 100) and table-free block 4 are flat at B.
        let v = [20, 40, 10, 5, 63, 31];
        let u = [1, 2, 3, 4, 5, 6];
        let (r0, r2) = ([1, 2, 3, 4, 5, 6], [7, 7, 7, 9, 9, 9]);
        let (a, b) = (plus(v, r0), plus(v, r2));
        let flat = |c: [usize; 6], e: usize| [c[3 * e], c[3 * e + 1], c[3 * e + 2], 0, 0, 0];
        let mut l = hand_lanes(Mode::Bc1, 5);
        set_refs(&mut l, Mode::Bc1, 0, 56, 0);
        block(&mut l, 0, r0, 0);
        block(&mut l, 1, flat(a, 0), 0);
        set_refs(&mut l, Mode::Bc1, 2, 58, 0);
        block(&mut l, 2, r2, 1);
        // 3 - 159 = -156, slot 100.
        set_refs(&mut l, Mode::Bc1, 3, 159, 0);
        block(&mut l, 3, plus(flat(b, 1), minus(u)), 0);
        block(&mut l, 4, flat(b, 1), 0);
        let mut known = vec![None; WINDOW_SLOTS];
        known[100] = Some(u);
        let mut e = Exact::new(known);
        e.add(&l, 0);
        assert_eq!(e.best(200, &[0]), Some(v));
        assert_eq!(e.best(200, &[1]), None);
        let rows = e.report();
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 2);
        // Slot 100's block 3 votes too, against blocks 1 and 4 (block 2's
        // slot is not known); it shows only c0, so field 1 has no vote.
        assert_eq!(rows[0]["slot"], 100);
        assert_eq!(rows[0]["known"], true);
        assert_eq!(rows[0]["fields"][0]["total"], 2);
        assert!(rows[0]["fields"][0]["top"]
            .as_array()
            .unwrap()
            .contains(&json!([u[0], u[1], u[2], 1])));
        assert_eq!(rows[0]["fields"][1]["total"], 0);
        assert_eq!(rows[1]["slot"], 200);
        assert_eq!(rows[1]["known"], false);
        // Field 0: block 0 against block 1 (block 2 is the same slot).
        assert_eq!(rows[1]["fields"][0]["top"], json!([[20, 40, 10, 1]]));
        assert_eq!(rows[1]["fields"][0]["total"], 1);
        // Field 1: block 2 against blocks 3 and 4 (B), and block 1 (A).
        assert_eq!(rows[1]["fields"][1]["top"][0], json!([5, 63, 31, 2]));
        assert_eq!(rows[1]["fields"][1]["total"], 3);
        assert_eq!(rows[1]["halves"], json!([v, null]));
    }

    /// Field-wise `0 - a` modulo the widths.
    fn minus(a: [usize; 6]) -> [usize; 6] {
        std::array::from_fn(|k| (WIDTHS[k % 3] - a[k]) % WIDTHS[k % 3])
    }
}
