//! The BC1 window judged whole (clean BCPack tables plan, step 4). Passes 1
//! and 2 ([`crate::window`]) split the order rule: equal blocks vote for
//! each slot's differences, then each channel's level is fitted with the
//! differences held. Here a slot value is rated as one: every block of the
//! slot, rebuilt with it, compares c0 with c1 (greater, equal or less, the
//! first unequal channel deciding) and scores ln P(that order | its set of
//! codes), measured on table-free blocks. With the other channels held at
//! a base value, one pass rates every pair of one channel's levels (field
//! 0, field 1): a block that an earlier channel decides adds the same to
//! every pair; any other block's channel sums fix which order each pair
//! gives it, and where the channel ties, the later channels' order under
//! the base stands. Rounds move the base to each channel's best pair until
//! it stays.

use crate::census::WINDOW_SLOTS;
use crate::conventions::order;
use crate::window::{best, blocks, Block, Pass1, WIDTHS};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};
use std::cmp::Ordering;

/// The order column of c0 == c1 (as [`order`]: greater, equal, less).
const EQ: usize = 1;

/// Scores this close count as a tie.
const TIE: f64 = 1e-6;

/// Next-best pairs listed per channel.
const NEXT: usize = 3;

/// One slot's blocks in one half, for one channel.
#[derive(Clone, Debug, Default)]
struct Tally {
    /// Summed ln P of the blocks an earlier channel decides.
    fixed: f64,
    /// Blocks counted.
    blocks: u64,
    /// By the channel's sums (field 0 times the width plus field 1): the
    /// summed ln P of c0 > c1, of c0 < c1, and of the later channels'
    /// order under the base (empty until a block counts).
    cells: Vec<[f64; 3]>,
}

/// A whole value and its ln P per half.
type Rated = ([usize; 6], [f64; 2]);

/// One round: every slot's blocks against its base value.
pub struct Joint {
    /// Per set of codes: ln P(c0 > c1), ln P(c0 == c1), ln P(c0 < c1).
    lp: [[f64; 3]; 16],
    /// Per slot: the value the other channels are held at; None: unjudged.
    base: Vec<Option<[usize; 6]>>,
    /// Per slot, half and channel.
    tally: Vec<[[Tally; 3]; 2]>,
    /// Per slot: whole values rated as they are, with their ln P per half.
    rated: Vec<Vec<Option<Rated>>>,
}

impl Joint {
    /// A round around `base`; `rated` lists per slot whole values to score
    /// as they are (the seed, the passes' fit).
    pub fn new(p1: &Pass1, base: &[Option<[usize; 6]>], rated: &[&[Option<[usize; 6]>]]) -> Joint {
        let lp = p1.order.map(|n| {
            let total = n.iter().sum::<u64>() as f64 + 1.5;
            n.map(|k| ((k as f64 + 0.5) / total).ln())
        });
        Joint {
            lp,
            base: base.to_vec(),
            tally: vec![Default::default(); WINDOW_SLOTS],
            rated: (0..WINDOW_SLOTS)
                .map(|s| rated.iter().map(|r| r[s].map(|v| (v, [0.0; 2]))).collect())
                .collect(),
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        for b in blocks(lanes) {
            self.add_block(&b, half);
        }
    }

    fn add_block(&mut self, b: &Block, half: usize) {
        let Some(s) = b.slot else {
            return;
        };
        let lp = self.lp[b.codes];
        for (v, ll) in self.rated[s].iter_mut().flatten() {
            ll[half] += lp[whole(v, &b.f)];
        }
        let Some(v) = self.base[s] else {
            return;
        };
        let e = ends(&v, &b.f);
        let o: [usize; 3] = std::array::from_fn(|c| order(e[c], e[c + 3]));
        for (c, t) in self.tally[s][half].iter_mut().enumerate() {
            t.blocks += 1;
            if let Some(&x) = o[..c].iter().find(|&&x| x != EQ) {
                t.fixed += lp[x];
                continue;
            }
            let rest = o[c + 1..].iter().copied().find(|&x| x != EQ).unwrap_or(EQ);
            let w = WIDTHS[c];
            if t.cells.is_empty() {
                t.cells.resize(w * w, [0.0; 3]);
            }
            let cell = &mut t.cells[b.f[c] * w + b.f[c + 3]];
            cell[0] += lp[0];
            cell[1] += lp[2];
            cell[2] += lp[rest];
        }
    }

    /// Slot `s`'s ln P for every pair of channel `c`'s levels (index
    /// field 0 times the width plus field 1), the other channels at the
    /// base, over `halves`; None where those halves count no block.
    fn surface(&self, s: usize, c: usize, halves: &[usize]) -> Option<Vec<f64>> {
        let w = WIDTHS[c];
        let tallies: Vec<&Tally> = halves.iter().map(|&h| &self.tally[s][h][c]).collect();
        if tallies.iter().all(|t| t.blocks == 0) {
            return None;
        }
        let mut ll = vec![tallies.iter().map(|t| t.fixed).sum::<f64>(); w * w];
        for t in tallies {
            for (at, cell) in t.cells.iter().enumerate() {
                if *cell == [0.0; 3] {
                    continue;
                }
                let (f0, f1) = (at / w, at % w);
                for a0 in 0..w {
                    let e0 = (a0 + f0) % w;
                    let row = &mut ll[a0 * w..a0 * w + w];
                    for (a1, l) in row.iter_mut().enumerate() {
                        *l += match e0.cmp(&((a1 + f1) % w)) {
                            Ordering::Greater => cell[0],
                            Ordering::Less => cell[1],
                            Ordering::Equal => cell[2],
                        };
                    }
                }
            }
        }
        Some(ll)
    }

    /// Per slot: the base with one channel moved to its best pair, the
    /// channel that gains most (moving several at once can let one channel
    /// make up for another's error); the base where no channel gains.
    pub fn moved(&self) -> Vec<Option<[usize; 6]>> {
        (0..WINDOW_SLOTS)
            .map(|s| {
                let mut v = self.base[s]?;
                let mut gain = TIE;
                let mut step = None;
                for c in 0..3 {
                    if let Some(ll) = self.surface(s, c, &[0, 1]) {
                        let w = WIDTHS[c];
                        let (a0, a1) = pick(&ll, c, (v[c], v[c + 3]));
                        let g = ll[a0 * w + a1] - ll[v[c] * w + v[c + 3]];
                        if g > gain {
                            (gain, step) = (g, Some((c, a0, a1)));
                        }
                    }
                }
                if let Some((c, a0, a1)) = step {
                    (v[c], v[c + 3]) = (a0, a1);
                }
                Some(v)
            })
            .collect()
    }

    /// A row per judged slot. `base`: the value this round held; `ll`: the
    /// base's ln P minus each rated value's (null where unrated); per
    /// channel `c`: [field 0, field 1, lead over the next pair, pairs that
    /// tie, then up to three next pairs as field 0, field 1, deficit];
    /// `halves`: each half's best pairs, the base's where they tie, null
    /// where the half counts no block.
    pub fn report(&self, rounds: usize) -> Value {
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        let mut rows = Vec::new();
        for s in 0..WINDOW_SLOTS {
            let Some(v) = self.base[s] else {
                continue;
            };
            let mut top = 0.0;
            let channels: Vec<Value> = (0..3)
                .map(|c| {
                    let Some(ll) = self.surface(s, c, &[0, 1]) else {
                        return Value::Null;
                    };
                    let w = WIDTHS[c];
                    let at = v[c] * w + v[c + 3];
                    top = ll[at];
                    let (_, margin, ties) = best(&ll);
                    let lead = if ll[at] >= ll[best(&ll).0] - TIE {
                        margin
                    } else {
                        ll[at] - ll[best(&ll).0]
                    };
                    let mut order: Vec<usize> = (0..w * w).filter(|&x| x != at).collect();
                    order.sort_by(|&a, &b| ll[b].total_cmp(&ll[a]).then(a.cmp(&b)));
                    let mut row = vec![json!(v[c]), json!(v[c + 3]), json!(r1(lead)), json!(ties)];
                    for &x in order.iter().take(NEXT) {
                        row.extend([json!(x / w), json!(x % w), json!(r1(ll[at] - ll[x]))]);
                    }
                    Value::Array(row)
                })
                .collect();
            let ll: Vec<Value> = self.rated[s]
                .iter()
                .map(|r| r.map_or(Value::Null, |(_, l)| json!(r1(top - l[0] - l[1]))))
                .collect();
            let halves: Vec<Value> = (0..2)
                .map(|h| {
                    let mut hv = v;
                    let mut any = false;
                    for c in 0..3 {
                        if let Some(ll) = self.surface(s, c, &[h]) {
                            any = true;
                            (hv[c], hv[c + 3]) = pick(&ll, c, (v[c], v[c + 3]));
                        }
                    }
                    if any {
                        json!(hv)
                    } else {
                        Value::Null
                    }
                })
                .collect();
            rows.push(json!({"slot": s, "base": v, "ll": ll, "c": channels, "halves": halves}));
        }
        json!({"rounds": rounds, "slots": rows})
    }
}

/// The endpoint fields of a block with sums `f` from slot value `v`.
fn ends(v: &[usize; 6], f: &[usize; 6]) -> [usize; 6] {
    std::array::from_fn(|k| (v[k] + f[k]) % WIDTHS[k % 3])
}

/// c0 against c1 of a block with sums `f` from slot value `v`.
fn whole(v: &[usize; 6], f: &[usize; 6]) -> usize {
    let e = ends(v, f);
    order(&e[..3], &e[3..])
}

/// The best pair of a channel's surface; among pairs that tie, the one
/// nearest `near` (cyclic distance, field 0 plus field 1), then the first.
fn pick(ll: &[f64], c: usize, near: (usize, usize)) -> (usize, usize) {
    let w = WIDTHS[c];
    let top = ll[best(ll).0];
    let gap = |a: usize, b: usize| {
        let d = (a + w - b) % w;
        d.min(w - d)
    };
    let at = (0..w * w)
        .filter(|&x| ll[x] >= top - TIE)
        .min_by_key(|&x| (gap(x / w, near.0) + gap(x % w, near.1), x))
        .unwrap();
    (at / w, at % w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator for test blocks.
    fn lcg(x: &mut u64) -> usize {
        *x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*x >> 33) as usize
    }

    #[test]
    fn surfaces_match_rating_each_value_whole() {
        let mut p1 = Pass1::new();
        // Table-free orders: code 3 with others mostly c0 > c1, only code 0
        // mostly equal; the other sets even.
        p1.order = [[5, 5, 5]; 16];
        p1.order[0b1001] = [980, 10, 10];
        p1.order[0b0001] = [80, 900, 20];
        let v = [10, 20, 5, 9, 18, 4];
        let mut base = vec![None; WINDOW_SLOTS];
        base[7] = Some(v);
        let mut j = Joint::new(&p1, &base, &[&base]);
        let mut x = 1;
        let mut kept = Vec::new();
        for i in 0..400 {
            // Sums near the base's negation, so channels often tie.
            let f: [usize; 6] = std::array::from_fn(|k| {
                let w = WIDTHS[k % 3];
                (w - v[k] + lcg(&mut x) % 3) % w
            });
            let codes = [0b1001, 0b0001, 0b0111][lcg(&mut x) % 3];
            let b = Block {
                slot: Some(7),
                f,
                codes,
            };
            j.add_block(&b, i % 2);
            kept.push((b, i % 2));
        }
        // A table-free block and one of another slot change nothing here.
        j.add_block(
            &Block {
                slot: None,
                f: [0; 6],
                codes: 1,
            },
            0,
        );
        j.add_block(
            &Block {
                slot: Some(8),
                f: [0; 6],
                codes: 1,
            },
            0,
        );
        for c in 0..3 {
            let w = WIDTHS[c];
            let ll = j.surface(7, c, &[0, 1]).unwrap();
            for a0 in (0..w).step_by(3) {
                for a1 in (0..w).step_by(5) {
                    let mut u = v;
                    (u[c], u[c + 3]) = (a0, a1);
                    let whole_ll: f64 = kept
                        .iter()
                        .map(|(b, _)| j.lp[b.codes][whole(&u, &b.f)])
                        .sum();
                    assert!(
                        (ll[a0 * w + a1] - whole_ll).abs() < 1e-6,
                        "c {c} pair {a0} {a1}"
                    );
                }
            }
        }
        assert!(j.surface(8, 0, &[0]).is_none());
        // The rated base scores what its own pair scores on any surface.
        let r = j.report(1);
        let row = &r["slots"][0];
        assert_eq!(row["slot"], 7);
        assert_eq!(row["base"], json!(v));
        assert_eq!(row["ll"], json!([0.0]));
        assert_eq!(row["c"][1].as_array().unwrap().len(), 4 + 3 * NEXT);
    }

    #[test]
    fn rounds_move_a_channel_to_its_best_pair() {
        let mut p1 = Pass1::new();
        p1.order = [[5, 5, 5]; 16];
        p1.order[0b1001] = [980, 10, 10];
        p1.order[0b0001] = [50, 900, 50];
        // The truth t; the base has green field 1 one high.
        let t = [10, 20, 5, 9, 18, 4];
        let mut v = t;
        v[4] += 1;
        let mut base = vec![None; WINDOW_SLOTS];
        base[3] = Some(v);
        let mut j = Joint::new(&p1, &base, &[]);
        let mut kept = Vec::new();
        // Flat blocks of only code 0 (equal under t), and gradients of
        // codes 0 and 3 whose green alone falls by one (c0 > c1 under t)
        // at the top and the bottom of green's range, where they wrap.
        let sums = |e: [usize; 6]| -> [usize; 6] {
            std::array::from_fn(|k| (e[k] + WIDTHS[k % 3] - t[k]) % WIDTHS[k % 3])
        };
        for i in 0..40 {
            let x = 20 + i % 4;
            let flat = Block {
                slot: Some(3),
                f: sums([x; 6]),
                codes: 0b0001,
            };
            kept.push((flat, i % 2));
            for (g0, g1) in [(63, 62), (1, 0)] {
                let f = sums([x, g0, x, x, g1, x]);
                kept.push((
                    Block {
                        slot: Some(3),
                        f,
                        codes: 0b1001,
                    },
                    i % 2,
                ));
            }
        }
        for &(b, h) in &kept {
            j.add_block(&b, h);
        }
        // Red could make up for green's error by deciding the gradients,
        // but green gains more, so green moves alone.
        let moved = j.moved();
        assert_eq!(moved[3], Some(t));
        assert_eq!(moved[4], None);
        // Around the truth nothing moves.
        let mut j = Joint::new(&p1, &moved, &[]);
        for (b, h) in kept {
            j.add_block(&b, h);
        }
        assert_eq!(j.moved()[3], Some(t));
    }
}
