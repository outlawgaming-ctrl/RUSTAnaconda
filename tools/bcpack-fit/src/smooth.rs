//! The BC1 window from colour smoothness (clean BCPack tables plan, step 4).
//! Neighbouring blocks mostly have close or equal endpoints, so a block that
//! starts from a window slot votes, for each of the slot's six fields, for
//! the value that gives it the same field as a table-free neighbour (the
//! blocks just before and after it in the chunk). The order rule
//! ([`crate::window`]) pins a slot's levels only where fields wrap, and its
//! differences through the encoder's habits; this pins every field directly,
//! as a check on that fit.

use crate::census::{tree_roots, WINDOW_SLOTS};
use crate::conventions::rebuilt;
use crate::window::WIDTHS;
use anaconda_bcpack::bcn::unpack_colour;
use anaconda_bcpack::format::Mode;
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};
use std::cmp::Reverse;

/// Values of field `k` (R0 G0 B0 R1 G1 B1).
fn width(k: usize) -> usize {
    WIDTHS[k % 3]
}

/// Per slot, half and field: the votes for each value.
pub struct Smooth {
    votes: Vec<[[Vec<u64>; 6]; 2]>,
}

impl Smooth {
    pub fn new() -> Smooth {
        let field = || std::array::from_fn(|k| vec![0; width(k)]);
        Smooth {
            votes: (0..WINDOW_SLOTS).map(|_| [field(), field()]).collect(),
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        let out = rebuilt(Mode::Bc1, lanes);
        let roots = tree_roots(Mode::Bc1, lanes);
        // Window at zero: a slot's block has its chain sums, a table-free
        // block its endpoints.
        let fields = |i: usize| unpack_colour(&out[8 * i..8 * i + 8]).map(usize::from);
        for (i, root) in roots.iter().enumerate() {
            let Some(s) = root[0] else {
                continue;
            };
            let sums = fields(i);
            for j in [i.wrapping_sub(1), i + 1] {
                if roots.get(j).map_or(true, |r| r[0].is_some()) {
                    continue;
                }
                let next = fields(j);
                for (k, v) in self.votes[s][half].iter_mut().enumerate() {
                    let w = width(k);
                    v[(next[k] + w - sums[k]) % w] += 1;
                }
            }
        }
    }

    /// Field `k` of slot `s` over `halves`: every value with its votes,
    /// most voted first (the lowest value among equals).
    fn ranked(&self, s: usize, k: usize, halves: &[usize]) -> Vec<(usize, u64)> {
        let mut v: Vec<(usize, u64)> = (0..width(k))
            .map(|x| (x, halves.iter().map(|&h| self.votes[s][h][k][x]).sum()))
            .collect();
        v.sort_by_key(|&(x, n)| (Reverse(n), x));
        v
    }

    /// Slot `s`'s most voted value of each field over `halves`; None where
    /// no neighbour votes.
    pub fn best(&self, s: usize, halves: &[usize]) -> Option<[usize; 6]> {
        let mut v = [0; 6];
        for (k, x) in v.iter_mut().enumerate() {
            let (at, n) = self.ranked(s, k, halves)[0];
            if n == 0 {
                return None;
            }
            *x = at;
        }
        Some(v)
    }

    /// A row per slot with votes: per field the three most voted values
    /// with their votes, then all votes; each half's best.
    pub fn report(&self) -> Value {
        let rows: Vec<Value> = (0..WINDOW_SLOTS)
            .filter_map(|s| {
                self.best(s, &[0, 1])?;
                let fields: Vec<Value> = (0..6)
                    .map(|k| {
                        let r = self.ranked(s, k, &[0, 1]);
                        let total: u64 = r.iter().map(|x| x.1).sum();
                        json!([r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1, total])
                    })
                    .collect();
                Some(json!({
                    "slot": s,
                    "fields": fields,
                    "halves": [self.best(s, &[0]), self.best(s, &[1])],
                }))
            })
            .collect();
        Value::Array(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};
    use anaconda_bcpack::format;

    /// Gives block `i` endpoint residuals `r` (modulo each width).
    fn block(l: &mut LaneOutput, i: usize, r: [usize; 6]) {
        for (k, &v) in r.iter().enumerate() {
            let w = width(k) as i32;
            let v = v as i32 % w;
            let signed = if v >= w / 2 { v - w } else { v };
            set(l, 2 + k, i, format::zigzag(signed));
        }
    }

    #[test]
    fn table_free_neighbours_vote_for_the_slot() {
        // Slot 200 holds v. Block 0 starts from it, block 2 from block 0;
        // table-free blocks 1 and 3 equal blocks 0 and 2, so block 2
        // differs from block 1.
        let v = [20, 40, 10, 5, 63, 31];
        let r0 = [1, 2, 3, 4, 5, 6];
        let r2 = [3, 3, 3, 3, 3, 3];
        let plus = |a: [usize; 6], b: [usize; 6]| std::array::from_fn(|k| (a[k] + b[k]) % width(k));
        let mut l = hand_lanes(Mode::Bc1, 4);
        set_refs(&mut l, Mode::Bc1, 0, 56, 0);
        block(&mut l, 0, r0);
        block(&mut l, 1, plus(v, r0));
        set_refs(&mut l, Mode::Bc1, 2, 2, 0);
        block(&mut l, 2, r2);
        block(&mut l, 3, plus(v, plus(r0, r2)));
        let mut sm = Smooth::new();
        sm.add(&l, 1);
        // Pairs (0, 1) and (2, 3) vote for v, pair (2, 1) for v - r2.
        assert_eq!(sm.best(200, &[1]), Some(v));
        assert_eq!(sm.best(200, &[0]), None);
        assert_eq!(sm.ranked(200, 1, &[0, 1])[..2], [(40, 2), (37, 1)]);
        let rows = sm.report();
        assert_eq!(rows.as_array().unwrap().len(), 1);
        assert_eq!(rows[0]["slot"], 200);
        assert_eq!(rows[0]["fields"][0], json!([20, 2, 17, 1, 0, 0, 3]));
        assert_eq!(rows[0]["halves"], json!([null, v]));
    }
}
