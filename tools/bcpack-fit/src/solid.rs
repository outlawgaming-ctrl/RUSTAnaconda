//! The BC1 window from the encoder's solid blocks (clean BCPack tables plan,
//! step 4). A block whose pixels all use one code shows one colour, and an
//! encoder picks such a block's endpoints from that colour alone, channel
//! by channel (a single-colour table). So on table-free solid blocks each
//! channel's level (field 0) comes with only some differences (field 1
//! minus field 0). A slot's solid block keeps the habit once the slot's
//! levels are added to its sums: per channel, each pair of slot levels
//! (field 0, field 1) scores the summed ln P(difference | level) of the
//! slot's solid blocks, measured on the table-free ones of the same code.
//! The order rule ([`crate::window`]) pins green and blue levels only where
//! they decide a block and wrap; this rates every channel and needs neither
//! the order nor the differences pass 1 votes for.

use crate::census::WINDOW_SLOTS;
use crate::window::{all_blocks, best, WIDTHS};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};

/// The sets of codes of a solid block: only code 0, 1, 2 or 3.
const KINDS: [usize; 4] = [1, 2, 4, 8];

/// Channel `c` of fields `f` as a cell: level times width plus difference.
fn cell(f: &[usize; 6], c: usize) -> usize {
    let w = WIDTHS[c];
    f[c] * w + (f[c + 3] + w - f[c]) % w
}

/// Per kind and channel: ln P(difference | level), by cell.
type Chances = [[Vec<f64>; 3]; 4];

/// Solid blocks by kind and channel: table-free ones by their cell, a
/// slot's by the cell of their chain sums.
pub struct Solid {
    free: [[Vec<u64>; 3]; 4],
    /// Per slot, half, kind and channel (empty until one counts).
    slots: Vec<[[[Vec<u32>; 3]; 4]; 2]>,
}

impl Solid {
    pub fn new() -> Solid {
        Solid {
            free: [0; 4].map(|_| WIDTHS.map(|w| vec![0; w * w])),
            slots: (0..WINDOW_SLOTS).map(|_| Default::default()).collect(),
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        for (b, known) in all_blocks(lanes) {
            let Some(k) = KINDS.iter().position(|&m| known && m == b.codes) else {
                continue;
            };
            for c in 0..3 {
                let at = cell(&b.f, c);
                match b.slot {
                    None => self.free[k][c][at] += 1,
                    Some(s) => {
                        let t = &mut self.slots[s][half][k][c];
                        if t.is_empty() {
                            t.resize(WIDTHS[c] * WIDTHS[c], 0);
                        }
                        t[at] += 1;
                    }
                }
            }
        }
    }

    /// ln P(difference | level) of the table-free solid blocks (half-count
    /// smoothing: a level no block has gives every difference 1 / width).
    fn chances(&self) -> Chances {
        self.free.each_ref().map(|k| {
            std::array::from_fn(|c| {
                let w = WIDTHS[c];
                let mut lp = vec![0.0; w * w];
                for (row, n) in lp.chunks_mut(w).zip(k[c].chunks(w)) {
                    let total = n.iter().sum::<u64>() as f64 + 0.5 * w as f64;
                    for (l, &x) in row.iter_mut().zip(n) {
                        *l = ((x as f64 + 0.5) / total).ln();
                    }
                }
                lp
            })
        })
    }

    /// Channel `c`'s log-likelihood of each pair of levels of slot `s`
    /// (field 0 times width plus field 1) over `halves`; None where those
    /// halves have no solid block.
    fn profile(&self, lp: &Chances, s: usize, c: usize, halves: &[usize]) -> Option<Vec<f64>> {
        let w = WIDTHS[c];
        let mut ll = vec![0.0; w * w];
        let mut any = false;
        for &h in halves {
            for (t, lp) in self.slots[s][h].iter().zip(lp) {
                for (at, &n) in t[c].iter().enumerate().filter(|x| *x.1 != 0) {
                    any = true;
                    // Level a0 puts the block at level a0 + s0, with
                    // difference a1 - a0 + k.
                    let (s0, k) = (at / w, at % w);
                    for a0 in 0..w {
                        let row = &lp[c][(a0 + s0) % w * w..][..w];
                        for a1 in 0..w {
                            ll[a0 * w + a1] += f64::from(n) * row[(a1 + w - a0 + k) % w];
                        }
                    }
                }
            }
        }
        any.then_some(ll)
    }

    /// The report: per kind and channel the table-free blocks, the cells
    /// they use and the fewest cells holding 99% of them; then a row per
    /// slot with solid blocks: its blocks per kind, the best levels with
    /// each channel's lead (nats) and ties, each half's best, and how far
    /// below the best each of `rated` (per slot, a value or None) scores.
    pub fn report(&self, rated: &[Vec<Option<[usize; 6]>>]) -> Value {
        let lp = self.chances();
        let free: Vec<Value> = self
            .free
            .iter()
            .map(|k| {
                let v: Vec<Value> = k
                    .iter()
                    .map(|n| {
                        let total: u64 = n.iter().sum();
                        let mut used: Vec<u64> = n.iter().copied().filter(|&x| x != 0).collect();
                        used.sort_unstable_by(|a, b| b.cmp(a));
                        let (mut held, mut cells) = (0, 0);
                        while held * 100 < total * 99 {
                            held += used[cells];
                            cells += 1;
                        }
                        json!([total, used.len(), cells])
                    })
                    .collect();
                Value::Array(v)
            })
            .collect();
        let mut rows = Vec::new();
        for s in 0..WINDOW_SLOTS {
            let profiles: Vec<Option<Vec<f64>>> =
                (0..3).map(|c| self.profile(&lp, s, c, &[0, 1])).collect();
            if profiles.iter().all(Option::is_none) {
                continue;
            }
            let blocks: Vec<u64> = (0..4)
                .map(|k| {
                    let n = |h: usize| self.slots[s][h][k][0].iter().map(|&x| u64::from(x));
                    n(0).chain(n(1)).sum()
                })
                .collect();
            let (mut value, mut margin, mut ties) = ([0; 6], [0.0; 3], [0; 3]);
            for (c, ll) in profiles.iter().enumerate() {
                let (at, m, t) = best(ll.as_ref().expect("every channel counts a block"));
                let w = WIDTHS[c];
                (value[c], value[c + 3], margin[c], ties[c]) = (at / w, at % w, m, t);
            }
            let half = |h: usize| -> Option<[usize; 6]> {
                let mut v = [0; 6];
                for c in 0..3 {
                    let at = best(&self.profile(&lp, s, c, &[h])?).0;
                    (v[c], v[c + 3]) = (at / WIDTHS[c], at % WIDTHS[c]);
                }
                Some(v)
            };
            let below: Vec<Value> = rated
                .iter()
                .map(|r| match r[s] {
                    None => Value::Null,
                    Some(v) => {
                        let d: Vec<f64> = profiles
                            .iter()
                            .enumerate()
                            .map(|(c, ll)| {
                                let ll = ll.as_ref().expect("every channel counts a block");
                                let at = |a: usize, b: usize| ll[a * WIDTHS[c] + b];
                                let top = ll.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                ((top - at(v[c], v[c + 3])) * 10.0).round() / 10.0
                            })
                            .collect();
                        json!(d)
                    }
                })
                .collect();
            rows.push(json!({
                "slot": s,
                "blocks": blocks,
                "value": value,
                "margin": margin.map(|m| (m * 10.0).round() / 10.0),
                "ties": ties,
                "halves": [half(0), half(1)],
                "below": below,
            }));
        }
        json!({"free": free, "slots": rows})
    }

    /// Short lists to judge: per slot with a fit, per channel, the level
    /// pairs on the fit's differences that the order rule rates within
    /// `NEAR_ORDER` nats of its best (at most `NEAR_LEVELS`, best first),
    /// then the four pairs one off the fit in a single field. Each comes as
    /// [field 0, field 1, the order rule's deficit (null off the fit's
    /// differences), this tally's deficit (null without solid blocks)], in
    /// whole nats below each profile's best. `order(s, c)` is the order
    /// rule's profile of channel `c` along the fit's differences.
    pub fn candidates(
        &self,
        fits: &[Option<[usize; 6]>],
        order: impl Fn(usize, usize) -> Vec<f64>,
    ) -> Value {
        const NEAR_ORDER: f64 = 300.0;
        const NEAR_LEVELS: usize = 12;
        let lp = self.chances();
        let deficit = |top: f64, x: f64| json!((top - x).round() as i64);
        let mut rows = Vec::new();
        for (s, fit) in fits.iter().enumerate() {
            let Some(v) = fit else {
                continue;
            };
            let channels: Vec<Value> = (0..3)
                .map(|c| {
                    let w = WIDTHS[c];
                    let (f0, f1) = (v[c], v[c + 3]);
                    let d = (f1 + w - f0) % w;
                    let ol = order(s, c);
                    let otop = ol.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut line: Vec<usize> =
                        (0..w).filter(|&a| otop - ol[a] <= NEAR_ORDER).collect();
                    line.sort_by(|&a, &b| ol[b].total_cmp(&ol[a]).then(a.cmp(&b)));
                    line.truncate(NEAR_LEVELS);
                    let mut pairs: Vec<(usize, usize, Value)> = line
                        .into_iter()
                        .map(|a| (a, (a + d) % w, deficit(otop, ol[a])))
                        .collect();
                    for (a0, a1) in [
                        ((f0 + w - 1) % w, f1),
                        ((f0 + 1) % w, f1),
                        (f0, (f1 + w - 1) % w),
                        (f0, (f1 + 1) % w),
                    ] {
                        pairs.push((a0, a1, Value::Null));
                    }
                    let solid = self.profile(&lp, s, c, &[0, 1]);
                    let stop = solid
                        .as_ref()
                        .map(|ll| ll.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                    let list: Vec<Value> = pairs
                        .into_iter()
                        .map(|(a0, a1, od)| {
                            let sd = match (&solid, stop) {
                                (Some(ll), Some(top)) => deficit(top, ll[a0 * w + a1]),
                                _ => Value::Null,
                            };
                            json!([a0, a1, od, sd])
                        })
                        .collect();
                    Value::Array(list)
                })
                .collect();
            rows.push(json!({"slot": s, "c": channels}));
        }
        Value::Array(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};
    use crate::conventions::quads;
    use anaconda_bcpack::format::{self, Mode};

    /// Gives block `i` endpoint residuals `r` (modulo each width) and every
    /// pixel code `c`.
    fn block(l: &mut LaneOutput, i: usize, r: [usize; 6], c: u8) {
        for (k, &v) in r.iter().enumerate() {
            let w = WIDTHS[k % 3] as i32;
            let v = v as i32 % w;
            let signed = if v >= w / 2 { v - w } else { v };
            set(l, 2 + k, i, format::zigzag(signed));
        }
        let q = quads().codes.iter().position(|q| *q == [c; 4]).unwrap() as u16;
        for lane in 8..12 {
            set(l, lane, i, q);
        }
    }

    #[test]
    fn solid_blocks_rate_the_slot_levels() {
        // Table-free blocks of only code 2: three at a (level, difference)
        // per channel, one at (3, 0) (6, 0) (2, 0). Block 0 starts from
        // slot 200, which holds v; its sums put it on the first cells.
        let a = [10, 20, 5, 9, 18, 4];
        let v = [20, 40, 10, 5, 63, 31];
        let r: [usize; 6] = std::array::from_fn(|k| (a[k] + WIDTHS[k % 3] - v[k]) % WIDTHS[k % 3]);
        let mut l = hand_lanes(Mode::Bc1, 5);
        set_refs(&mut l, Mode::Bc1, 0, 56, 0);
        block(&mut l, 0, r, 2);
        for i in 1..4 {
            block(&mut l, i, a, 2);
        }
        block(&mut l, 4, [3, 6, 2, 3, 6, 2], 2);
        let mut sd = Solid::new();
        sd.add(&l, 0);
        let mut seed = vec![None; WINDOW_SLOTS];
        seed[200] = Some(v);
        let r = sd.report(&[seed]);
        // Only code 2, red: four blocks on two cells.
        assert_eq!(r["free"][2][0], json!([4, 2, 2]));
        assert_eq!(r["free"][0][0], json!([0, 0, 0]));
        let rows = r["slots"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["slot"], 200);
        assert_eq!(rows[0]["blocks"], json!([0, 0, 1, 0]));
        assert_eq!(rows[0]["value"], json!(v));
        assert_eq!(rows[0]["ties"], json!([1, 1, 1]));
        assert!(rows[0]["margin"][1].as_f64().unwrap() > 0.0);
        assert_eq!(rows[0]["halves"], json!([v, null]));
        assert_eq!(rows[0]["below"], json!([[0.0, 0.0, 0.0]]));
        // Judged around v: the order rule falls 100 nats a level away from
        // v, so levels within 3 of it are near, best first, then the four
        // pairs one off v in a single field.
        let mut fits = vec![None; WINDOW_SLOTS];
        fits[200] = Some(v);
        let order = |_, c: usize| {
            (0..WIDTHS[c])
                .map(|a| -100.0 * (a as f64 - v[c] as f64).abs())
                .collect()
        };
        let c = sd.candidates(&fits, order);
        assert_eq!(c.as_array().unwrap().len(), 1);
        let red = c[0]["c"][0].as_array().unwrap();
        assert_eq!(red.len(), 7 + 4);
        // Red's difference is 17: level 19 pairs with 4.
        assert_eq!(red[0], json!([20, 5, 0, 0]));
        let head = |x: &Value| x.as_array().unwrap()[..3].to_vec();
        assert_eq!(head(&red[1]), [json!(19), json!(4), json!(100)]);
        assert_eq!(head(&red[7]), [json!(19), json!(5), Value::Null]);
        assert!(red[1..].iter().all(|x| x[3].as_i64().unwrap() > 0));
    }
}
