//! The BC1 preset window, refit from the encoder's endpoint order (oracle
//! O5; clean BCPack tables plan, step 4). Besides the clean quad codebook,
//! the only table read is the clean seed window: its differences stand in
//! for slots no block votes on, and the report compares the fit with it.
//!
//! A block whose endpoint chain starts before its chunk starts from a window
//! slot: each of its six fields (R0 G0 B0 R1 G1 B1) is the slot's field plus
//! the residuals summed along the chain, modulo the field's width. With the
//! window left at zero, the crate's rebuild gives those sums directly. The
//! encoder's order habits, counted on the table-free blocks of the same
//! chunks, then rate every slot value:
//!
//! * a block that uses only code 0 mostly has c0 == c1. In such a block,
//!   field 0 minus field 1 of each channel is the slot's field 1 minus
//!   field 0, so these blocks vote for the slot's differences (pass 1).
//!   Near-flat blocks are often written c0 = c1 + 1 instead, so some votes
//!   land one off; but a block that uses code 3 with another code almost
//!   never has c0 == c1, and the near-flat ones (gradients) that land on
//!   the same differences rule them out. So pass 1 takes the differences
//!   whose equal blocks are most likely: each block of only code 0 adds
//!   ln P(c0 == c1) - ln P(c0 != c1), each block of code 3 with another
//!   code the same for its kind, both chances measured on table-free
//!   blocks;
//! * c0 > c1 holds with a measured chance for each set of codes used (a
//!   block that uses code 3 almost always has c0 > c1), and the first
//!   unequal channel decides the comparison. With the differences fixed,
//!   whether a channel is equal no longer depends on the slot, and the order
//!   on the deciding channel depends only on that channel's level (field 0).
//!   So each channel's level is a separate maximum-likelihood search
//!   (pass 2). A level is pinned only where some block's fields wrap around,
//!   that is, blocks near the top or bottom of the channel's range;
//! * a block of only code 3 with c0 == c1 is all transparent, and on
//!   table-free blocks its endpoints are (0, 0): it votes for the levels
//!   directly, and its votes settle levels that tie in pass 2.
//!
//! The order chances and the differences are pooled over both split halves
//! (even and odd stores); the report gives each half's own difference votes
//! and best levels beside them, as the split-half check.

use crate::census::{tree_roots, WINDOW_SLOTS};
use crate::conventions::{colour, order, rebuilt};
use anaconda_bcpack::bc1::{Window, ENDPOINT_WIDTHS};
use anaconda_bcpack::bcn::unpack_colour;
use anaconda_bcpack::format::{self, Mode};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};
use std::cmp::Reverse;

/// Values of the R, G and B fields.
pub const WIDTHS: [usize; 3] = [
    1 << ENDPOINT_WIDTHS[0],
    1 << ENDPOINT_WIDTHS[1],
    1 << ENDPOINT_WIDTHS[2],
];
/// The clean seed window (bcpack-rs `10bb2c3`): its differences stand in
/// for slots no block votes on, and the report compares the fit with it.
pub const SEED: &str = include_str!("../../../crates/bcpack/data/measured/bc1_window_seed.json");

/// Log-likelihoods this close count as a tie.
const TIE: f64 = 1e-9;

/// Sets of index codes a block uses (bit `c`: code `c`).
const ONLY_CODE_0: usize = 1;
const CODE_3: usize = 1 << 3;
const ONLY_CODE_3: usize = CODE_3;

/// Channel differences of a slot, packed into one number.
const CELLS: usize = WIDTHS[0] * WIDTHS[1] * WIDTHS[2];

fn pack(d: [usize; 3]) -> usize {
    (d[0] * WIDTHS[1] + d[1]) * WIDTHS[2] + d[2]
}

fn unpack(k: usize) -> [usize; 3] {
    [
        k / (WIDTHS[1] * WIDTHS[2]),
        k / WIDTHS[2] % WIDTHS[1],
        k % WIDTHS[2],
    ]
}

/// The difference tally a set of codes counts in: 0 only code 0, 1 code 3
/// with another code; None for the rest.
fn kind(codes: usize) -> Option<usize> {
    match codes {
        ONLY_CODE_0 => Some(0),
        m if m & CODE_3 != 0 && m != ONLY_CODE_3 => Some(1),
        _ => None,
    }
}

/// The order columns of c0 > c1 and c0 < c1 (c0 == c1 is 1).
const GT: usize = 0;
const LT: usize = 2;

/// A block whose index codes are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// The window slot its endpoints start from; None: table-free.
    pub slot: Option<usize>,
    /// R0 G0 B0 R1 G1 B1: the endpoint fields, or for a slot's block the
    /// residuals summed along its chain.
    pub f: [usize; 6],
    /// The codes its pixels use, one bit per code.
    pub codes: usize,
}

impl Block {
    /// Per channel, field 0 minus field 1, modulo the width.
    fn diff(&self) -> [usize; 3] {
        let mut d = [0; 3];
        for (c, w) in WIDTHS.iter().enumerate() {
            d[c] = (self.f[c] + w - self.f[c + 3]) % w;
        }
        d
    }

    /// c0 against c1, as the 16-bit colours compare.
    fn order(&self) -> usize {
        order(&self.f[..3], &self.f[3..])
    }
}

/// Every block of the chunk, rebuilt with the window at zero, and whether
/// its index codes are known (no index chain from before the chunk; where
/// they are not, `codes` means nothing).
pub fn all_blocks(lanes: &LaneOutput) -> Vec<(Block, bool)> {
    let out = rebuilt(Mode::Bc1, lanes);
    let roots = tree_roots(Mode::Bc1, lanes);
    let mut v: Vec<(Block, bool)> = Vec::with_capacity(roots.len());
    for (i, root) in roots.iter().enumerate() {
        let (_, x) = format::block_references(Mode::Bc1, lanes, i);
        let known = x == 0 || (x <= i && v[i - x].1);
        let b = &out[8 * i..8 * i + 8];
        let block = Block {
            slot: root[0],
            f: unpack_colour(b).map(usize::from),
            codes: colour(b).1 as usize,
        };
        v.push((block, known));
    }
    v
}

/// The chunk's blocks whose index codes are known, rebuilt with the window
/// at zero.
pub fn blocks(lanes: &LaneOutput) -> Vec<Block> {
    all_blocks(lanes)
        .into_iter()
        .filter_map(|(b, known)| known.then_some(b))
        .collect()
}

/// The seed's value of each slot whose differences no block rules out (no
/// block of code 3 with another code has them), over both halves; None for
/// the rest.
pub fn trusted(p1: &Pass1, seed: &Window) -> Vec<Option<[usize; 6]>> {
    (0..WINDOW_SLOTS)
        .map(|s| {
            let ruled_out = p1.counts(s, &[0, 1], pack(seed_delta(&seed.slots[s])))[1] != 0;
            (seed.fitted[s] && !ruled_out).then(|| seed.slots[s].map(usize::from))
        })
        .collect()
}

/// Pass 1: the order of table-free blocks, and the slots' difference votes.
pub struct Pass1 {
    /// Per set of codes: table-free blocks with c0 > c1, c0 == c1, c0 < c1.
    pub order: [[u64; 3]; 16],
    /// Per slot and half: the blocks starting from it.
    pub blocks: Vec<[u64; 2]>,
    /// Per slot and half, by packed channel differences: the blocks of
    /// only code 0 and of code 3 with another code that have them (empty
    /// until a block counts).
    pub votes: Vec<[Vec<[u32; 2]>; 2]>,
}

/// A slot's most likely differences, the blocks of only code 0 and of code
/// 3 with another code that have them, and their lead in log-likelihood
/// (nats) over the next differences.
pub type Vote = ([usize; 3], [u64; 2], f64);

impl Pass1 {
    pub fn new() -> Pass1 {
        Pass1 {
            order: [[0; 3]; 16],
            blocks: vec![[0; 2]; WINDOW_SLOTS],
            votes: vec![[vec![], vec![]]; WINDOW_SLOTS],
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        for b in blocks(lanes) {
            match b.slot {
                None => self.order[b.codes][b.order()] += 1,
                Some(s) => {
                    self.blocks[s][half] += 1;
                    if let Some(k) = kind(b.codes) {
                        let t = &mut self.votes[s][half];
                        if t.is_empty() {
                            t.resize(CELLS, [0; 2]);
                        }
                        t[pack(b.diff())][k] += 1;
                    }
                }
            }
        }
    }

    /// Slot `s`'s most likely differences over `halves`: of those some
    /// block of only code 0 votes for, the ones whose equal blocks score
    /// best. None where no differences score above zero (the score of
    /// differences no block has).
    pub fn vote(&self, s: usize, halves: &[usize]) -> Option<Vote> {
        let v = self.ranked(s, halves);
        let &(d, n, score) = v.first()?;
        let next = v.get(1).map_or(0.0, |x| x.2.max(0.0));
        (score > 0.0).then_some((d, n, score - next))
    }

    /// Every difference some block of only code 0 votes for in slot `s`
    /// over `halves`, best first: its blocks and its score.
    pub fn ranked(&self, s: usize, halves: &[usize]) -> Vec<Vote> {
        let w = self.equal_weights();
        let mut v: Vec<Vote> = (0..CELLS)
            .map(|k| (unpack(k), self.counts(s, halves, k)))
            .filter(|(_, n)| n[0] > 0)
            .map(|(d, n)| (d, n, n[0] as f64 * w[0] + n[1] as f64 * w[1]))
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
        v
    }

    /// The blocks of only code 0 and of code 3 with another code that have
    /// the packed differences `k` in slot `s` over `halves`.
    pub(crate) fn counts(&self, s: usize, halves: &[usize], k: usize) -> [u64; 2] {
        let mut n = [0u64; 2];
        for &h in halves {
            if let Some(t) = self.votes[s][h].get(k) {
                n[0] += u64::from(t[0]);
                n[1] += u64::from(t[1]);
            }
        }
        n
    }

    /// ln P(c0 == c1) - ln P(c0 != c1) of a table-free block of only code
    /// 0, and of one of code 3 with another code (half-count smoothing).
    pub fn equal_weights(&self) -> [f64; 2] {
        let mut n = [[0u64; 2]; 2];
        for (m, o) in self.order.iter().enumerate() {
            if let Some(k) = kind(m) {
                n[k][0] += o[1];
                n[k][1] += o[GT] + o[LT];
            }
        }
        n.map(|[e, u]| ((e as f64 + 0.5) / (u as f64 + 0.5)).ln())
    }

    /// Per set of codes: ln P(c0 > c1) and ln P(c0 < c1) of a block with an
    /// unequal channel, from the table-free counts (half-count smoothing).
    pub fn weights(&self) -> [[f64; 2]; 16] {
        let mut w = [[0.0; 2]; 16];
        for (m, o) in self.order.iter().enumerate() {
            let p = (o[GT] as f64 + 0.5) / ((o[GT] + o[LT]) as f64 + 1.0);
            w[m] = [p.ln(), (1.0 - p).ln()];
        }
        w
    }
}

/// The blocks one channel decides (their first unequal channel) in one slot
/// and half, by `d0 * w + k`: `d0` is the block's field-0 sum and `k` the
/// slot's difference minus the block's, modulo the width `w`. With level
/// `a`, field 0 is `u = (a + d0) mod w` and field 1 is `(u + k) mod w`, so
/// c0 > c1 exactly when `u + k` wraps.
#[derive(Clone, Debug)]
struct Stage {
    /// Summed ln P(c0 > c1) and ln P(c0 < c1) of the blocks.
    gt: Vec<f64>,
    lt: Vec<f64>,
    /// Blocks, and blocks that use code 3.
    n: Vec<u64>,
    code3: Vec<u64>,
}

impl Stage {
    fn new(w: usize) -> Stage {
        Stage {
            gt: vec![0.0; w * w],
            lt: vec![0.0; w * w],
            n: vec![0; w * w],
            code3: vec![0; w * w],
        }
    }
}

/// Whether level `a` gives c0 > c1 at cell `at` of a width-`w` stage.
fn wraps(a: usize, at: usize, w: usize) -> bool {
    (a + at / w) % w + at % w >= w
}

/// Pass 2: per slot, the evidence on each channel's level.
pub struct Pass2 {
    /// Per slot: the differences used, and where they came from.
    pub delta: Vec<([usize; 3], &'static str)>,
    weights: [[f64; 2]; 16],
    stages: Vec<[[Stage; 3]; 2]>,
    /// Per slot and half: blocks with every channel equal, per set of codes.
    pub equal: Vec<[[u64; 16]; 2]>,
    /// Per slot, half and channel: level votes of all-transparent blocks.
    pub zero: Vec<[[Vec<u64>; 3]; 2]>,
}

/// A slot's field-1 minus field-0 differences in the seed.
fn seed_delta(v: &[u8; 6]) -> [usize; 3] {
    let mut d = [0; 3];
    for (c, w) in WIDTHS.iter().enumerate() {
        d[c] = (v[c + 3] as usize + w - v[c] as usize) % w;
    }
    d
}

impl Pass2 {
    /// Fixes each slot's differences: the most voted, else the seed's.
    pub fn new(p1: &Pass1, seed: &Window) -> Pass2 {
        let delta = (0..WINDOW_SLOTS)
            .map(|s| match p1.vote(s, &[0, 1]) {
                Some((d, _, _)) => (d, "votes"),
                None if seed.fitted[s] => (seed_delta(&seed.slots[s]), "seed"),
                None => ([0; 3], "none"),
            })
            .collect();
        let stage = || WIDTHS.map(Stage::new);
        Pass2 {
            delta,
            weights: p1.weights(),
            stages: (0..WINDOW_SLOTS).map(|_| [stage(), stage()]).collect(),
            equal: vec![[[0; 16]; 2]; WINDOW_SLOTS],
            zero: (0..WINDOW_SLOTS)
                .map(|_| [0, 1].map(|_| WIDTHS.map(|w| vec![0; w])))
                .collect(),
        }
    }

    /// Counts one BC1 chunk; `half` (0 or 1) is its store's split half.
    pub fn add(&mut self, lanes: &LaneOutput, half: usize) {
        for b in blocks(lanes) {
            let Some(s) = b.slot else {
                continue;
            };
            let (delta, d) = (self.delta[s].0, b.diff());
            match (0..3).find(|&c| d[c] != delta[c]) {
                Some(c) => {
                    let w = WIDTHS[c];
                    let at = b.f[c] * w + (delta[c] + w - d[c]) % w;
                    let st = &mut self.stages[s][half][c];
                    st.gt[at] += self.weights[b.codes][0];
                    st.lt[at] += self.weights[b.codes][1];
                    st.n[at] += 1;
                    st.code3[at] += (b.codes & CODE_3 != 0) as u64;
                }
                None => {
                    self.equal[s][half][b.codes] += 1;
                    if b.codes == ONLY_CODE_3 {
                        for (c, &w) in WIDTHS.iter().enumerate() {
                            self.zero[s][half][c][(w - b.f[c]) % w] += 1;
                        }
                    }
                }
            }
        }
    }

    /// Channel `c`'s log-likelihood of each level of slot `s`, over `halves`.
    pub fn profile(&self, s: usize, c: usize, halves: &[usize]) -> Vec<f64> {
        let w = WIDTHS[c];
        let mut ll = vec![0.0; w];
        for &h in halves {
            let st = &self.stages[s][h][c];
            for at in (0..w * w).filter(|&at| st.n[at] != 0) {
                for (a, l) in ll.iter_mut().enumerate() {
                    *l += if wraps(a, at, w) {
                        st.gt[at]
                    } else {
                        st.lt[at]
                    };
                }
            }
        }
        ll
    }

    /// Blocks of slot `s` that channel `c` decides, over `halves`.
    pub fn decided(&self, s: usize, c: usize, halves: &[usize]) -> u64 {
        halves
            .iter()
            .map(|&h| self.stages[s][h][c].n.iter().sum::<u64>())
            .sum()
    }

    /// Blocks of slot `s` that use code 3 but have c0 < c1 at level `a` of
    /// channel `c`.
    pub fn violations(&self, s: usize, c: usize, a: usize) -> u64 {
        let w = WIDTHS[c];
        (0..2)
            .map(|h| {
                let st = &self.stages[s][h][c];
                (0..w * w)
                    .filter(|&at| !wraps(a, at, w))
                    .map(|at| st.code3[at])
                    .sum::<u64>()
            })
            .sum()
    }

    /// Channel `c`'s transparent votes for each level of slot `s`, both
    /// halves.
    fn zero_votes(&self, s: usize, c: usize) -> Vec<u64> {
        let [a, b] = &self.zero[s];
        a[c].iter().zip(&b[c]).map(|(x, y)| x + y).collect()
    }
}

/// The best level of a profile, its lead over the next best, and how many
/// levels tie with it.
pub fn best(ll: &[f64]) -> (usize, f64, usize) {
    let mut at = 0;
    for (a, &l) in ll.iter().enumerate() {
        if l > ll[at] {
            at = a;
        }
    }
    let next = ll
        .iter()
        .enumerate()
        .filter(|&(a, _)| a != at)
        .map(|(_, &l)| l)
        .fold(f64::NEG_INFINITY, f64::max);
    let ties = ll.iter().filter(|&&l| l >= ll[at] - TIE).count();
    (at, ll[at] - next, ties)
}

/// The level with the most votes, the lowest among equals.
fn most(votes: &[u64], levels: impl Iterator<Item = usize>) -> usize {
    levels.max_by_key(|&a| (votes[a], Reverse(a))).unwrap()
}

/// One slot's fit.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub delta: [usize; 3],
    pub level: [usize; 3],
    /// Per channel: the best level's lead in log-likelihood (nats).
    pub margin: [f64; 3],
    /// Per channel: levels that tie with the best.
    pub ties: [usize; 3],
    /// Per half: the fit's level where it is among the half's best, else
    /// the half's own best; None where the half decides no block.
    pub halves: [[Option<usize>; 3]; 2],
}

impl Fit {
    /// R0 G0 B0 R1 G1 B1.
    pub fn value(&self) -> [usize; 6] {
        let mut v = [0; 6];
        for (c, w) in WIDTHS.iter().enumerate() {
            v[c] = self.level[c];
            v[c + 3] = (self.level[c] + self.delta[c]) % w;
        }
        v
    }
}

/// Slot `s`'s fit from both passes: per channel the most likely level, and
/// among levels that tie, the one most transparent blocks vote for.
pub fn fit(p2: &Pass2, s: usize) -> Fit {
    let mut f = Fit {
        delta: p2.delta[s].0,
        level: [0; 3],
        margin: [0.0; 3],
        ties: [0; 3],
        halves: [[None; 3]; 2],
    };
    for c in 0..3 {
        let ll = p2.profile(s, c, &[0, 1]);
        let (at, margin, ties) = best(&ll);
        let tied = (0..ll.len()).filter(|&a| ll[a] >= ll[at] - TIE);
        let level = most(&p2.zero_votes(s, c), tied);
        (f.level[c], f.margin[c], f.ties[c]) = (level, margin, ties);
        for (h, half) in f.halves.iter_mut().enumerate() {
            if p2.decided(s, c, &[h]) != 0 {
                let ll = p2.profile(s, c, &[h]);
                let at = best(&ll).0;
                half[c] = Some(if ll[level] >= ll[at] - TIE { level } else { at });
            }
        }
    }
    f
}

fn round(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// The window report: the table-free orders, then a row per slot that
/// blocks start from.
pub fn report(p1: &Pass1, p2: &Pass2, seed: &Window) -> Value {
    let mut rows = Vec::new();
    for s in (0..WINDOW_SLOTS).filter(|&s| p1.blocks[s] != [0, 0]) {
        let f = fit(p2, s);
        let value = f.value();
        let halves_agree = (0..3).all(|c| {
            f.halves
                .iter()
                .all(|h| h[c].map_or(true, |a| a == f.level[c]))
        });
        let vote = |halves: &[usize]| {
            p1.vote(s, halves)
                .map(|(d, n, lead)| json!([d, n, round(lead)]))
        };
        // Per channel: the most voted level, its votes, the runner-up's
        // votes and all votes.
        let zero: Vec<Value> = (0..3)
            .map(|c| {
                let votes = p2.zero_votes(s, c);
                let total: u64 = votes.iter().sum();
                if total == 0 {
                    return Value::Null;
                }
                let at = most(&votes, 0..votes.len());
                let second = most(&votes, (0..votes.len()).filter(|&a| a != at));
                json!([at, votes[at], votes[second], total])
            })
            .collect();
        let equal: u64 = p2.equal[s].iter().flatten().sum();
        let equal_code3: u64 = p2.equal[s]
            .iter()
            .flat_map(|e| {
                (0..16)
                    .filter(|&m| m & CODE_3 != 0 && m != ONLY_CODE_3)
                    .map(|m| e[m])
            })
            .sum();
        let decided = [0, 1, 2].map(|c| p2.decided(s, c, &[0, 1]));
        let violations = [0, 1, 2].map(|c| p2.violations(s, c, f.level[c]));
        // The three best differences: blocks and score.
        let candidates: Vec<Value> = p1
            .ranked(s, &[0, 1])
            .iter()
            .take(3)
            .map(|&(d, n, score)| json!([d, n, round(score)]))
            .collect();
        let mut row = json!({
            "slot": s,
            "blocks": p1.blocks[s],
            "delta": f.delta,
            "delta_source": p2.delta[s].1,
            "votes": vote(&[0, 1]),
            "votes_halves": [vote(&[0]), vote(&[1])],
            "candidates": candidates,
            "value": value,
            "margin": f.margin.map(round),
            "ties": f.ties,
            "levels_halves": f.halves,
            "halves_agree": halves_agree,
            "decided": decided,
            "equal": equal,
            "equal_code3": equal_code3,
            "violations": violations,
            "zero": zero,
        });
        if seed.fitted[s] {
            let v = seed.slots[s].map(usize::from);
            let delta = seed_delta(&seed.slots[s]);
            let mut deficit = [Value::Null, Value::Null, Value::Null];
            let mut violations = [Value::Null, Value::Null, Value::Null];
            // Channel c's evidence rates the seed's level only where the
            // seed has the fit's differences on channels 0 to c: elsewhere
            // its blocks would be decided by other channels.
            let same = (0..3).take_while(|&c| delta[..=c] == f.delta[..=c]);
            let mut fits = true;
            for c in same {
                let ll = p2.profile(s, c, &[0, 1]);
                let d = ll[f.level[c]] - ll[v[c]];
                fits &= d <= TIE;
                deficit[c] = json!(round(d));
                violations[c] = json!(p2.violations(s, c, v[c]));
            }
            row["seed"] = json!(v);
            row["seed_equal"] = json!(value == v);
            // The seed differences' blocks of only code 0 and of code 3
            // with another code.
            row["seed_counts"] = json!(p1.counts(s, &[0, 1], pack(delta)));
            // The seed has the fit's differences and ties with it on every
            // level.
            row["seed_fits"] = json!(fits && delta == f.delta);
            row["seed_deficit"] = json!(deficit);
            row["seed_violations"] = json!(violations);
        }
        rows.push(row);
    }
    json!({
        "order": p1.order,
        "slots": rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};

    /// Quad symbols of the clean codebook: every pixel code 0, every pixel
    /// code 3, and codes 0 to 3 in each quadrant.
    const ONLY_0: u16 = 2;
    const ONLY_3: u16 = 1;
    const ALL: u16 = 178;

    /// Gives block `i` endpoint residuals `r` (modulo each width) and the
    /// quad symbol `q` in all four quadrants.
    fn block(l: &mut LaneOutput, i: usize, r: [usize; 6], q: u16) {
        for (k, &v) in r.iter().enumerate() {
            let w = WIDTHS[k % 3] as i32;
            let v = v as i32 % w;
            let signed = if v >= w / 2 { v - w } else { v };
            set(l, 2 + k, i, format::zigzag(signed));
        }
        for lane in 8..12 {
            set(l, lane, i, q);
        }
    }

    /// Field-wise `a - b` modulo the widths.
    fn minus(a: [usize; 6], b: [usize; 6]) -> [usize; 6] {
        let mut d = [0; 6];
        for k in 0..6 {
            let w = WIDTHS[k % 3];
            d[k] = (a[k] + w - b[k]) % w;
        }
        d
    }

    /// A window with only `slot` fitted, to `v`.
    fn window(slot: usize, v: [usize; 6]) -> Window {
        let mut w = Window {
            slots: [[0; 6]; WINDOW_SLOTS],
            fitted: [false; WINDOW_SLOTS],
        };
        w.slots[slot] = v.map(|x| x as u8);
        w.fitted[slot] = true;
        w
    }

    #[test]
    fn blocks_carry_their_slot_and_chain_sums() {
        // Block 0 starts from slot 200, block 1 from block 0, block 2 from
        // zero; block 3 has an index reference before the chunk, block 4
        // copies block 3's indices, block 5 block 1's.
        let mut l = hand_lanes(Mode::Bc1, 6);
        set_refs(&mut l, Mode::Bc1, 0, 56, 0);
        block(&mut l, 0, [1, 2, 3, 4, 5, 6], ALL);
        set_refs(&mut l, Mode::Bc1, 1, 1, 0);
        block(&mut l, 1, [31, 63, 31, 1, 1, 1], ONLY_0);
        block(&mut l, 2, [9, 8, 7, 9, 8, 7], ONLY_3);
        set_refs(&mut l, Mode::Bc1, 3, 0, 9);
        set_refs(&mut l, Mode::Bc1, 4, 0, 1);
        set_refs(&mut l, Mode::Bc1, 5, 0, 4);
        let b = blocks(&l);
        assert_eq!(b.len(), 4);
        assert_eq!(
            b[0],
            Block {
                slot: Some(200),
                f: [1, 2, 3, 4, 5, 6],
                codes: 15
            }
        );
        assert_eq!(
            b[1],
            Block {
                slot: Some(200),
                f: [0, 1, 2, 5, 6, 7],
                codes: 1
            }
        );
        assert_eq!(
            b[2],
            Block {
                slot: None,
                f: [9, 8, 7, 9, 8, 7],
                codes: 8
            }
        );
        assert_eq!(b[3].slot, None);
        assert_eq!((b[0].diff(), b[0].order()), ([29, 61, 29], LT));
        assert_eq!(b[2].order(), 1);
    }

    /// True endpoints of slot-200 blocks: c0 > c1 with code 3 used, deciding
    /// on each channel in turn and reaching both ends of each range, plus
    /// equal pairs of only code 0.
    fn truths() -> Vec<([usize; 6], u16)> {
        let mut t = vec![];
        for (r0, r1) in [(31, 0), (31, 30), (1, 0), (20, 4), (16, 15)] {
            t.push(([r0, 9, 9, r1, 9, 9], ALL));
        }
        for (g0, g1) in [(63, 0), (63, 62), (1, 0), (40, 2)] {
            t.push(([7, g0, 9, 7, g1, 9], ALL));
        }
        for (b0, b1) in [(31, 0), (31, 30), (1, 0), (12, 11)] {
            t.push(([7, 9, b0, 7, 9, b1], ALL));
        }
        for c in [3, 17, 29] {
            t.push(([c, 2 * c, c, c, 2 * c, c], ONLY_0));
        }
        t
    }

    #[test]
    fn the_order_rule_recovers_a_slot() {
        let slot = 200;
        let truth = [20, 40, 10, 5, 50, 3];
        let t = truths();
        let mut l = hand_lanes(Mode::Bc1, 2 * t.len());
        for (i, &(e, q)) in t.iter().enumerate() {
            // Blocks 0.. start from the slot; the same endpoints follow
            // table-free, to teach the order chances.
            set_refs(&mut l, Mode::Bc1, i, i + WINDOW_SLOTS - slot, 0);
            block(&mut l, i, minus(e, truth), q);
            block(&mut l, t.len() + i, e, q);
        }
        let mut p1 = Pass1::new();
        p1.add(&l, 0);
        assert_eq!(p1.blocks[slot], [t.len() as u64, 0]);
        assert_eq!(p1.order[15], [13, 0, 0]);
        assert_eq!(p1.order[1], [0, 3, 0]);
        // Three equal pairs vote for the slot's differences, field 1 minus
        // field 0: 5 - 20, 50 - 40 and 3 - 10, modulo the widths.
        let delta = [17, 10, 25];
        assert_eq!(seed_delta(&truth.map(|x| x as u8)), delta);
        let (d, n, lead) = p1.vote(slot, &[0, 1]).unwrap();
        assert_eq!((d, n), (delta, [3, 0]));
        assert!(lead > 0.0, "{lead}");
        let seed = Window::from_json(SEED).unwrap();
        let mut p2 = Pass2::new(&p1, &seed);
        p2.add(&l, 1);
        let f = fit(&p2, slot);
        assert_eq!(f.value(), truth);
        assert!(f.margin.iter().all(|&m| m > 0.0), "{:?}", f.margin);
        assert_eq!(f.ties, [1, 1, 1]);
        assert_eq!(f.halves, [[None; 3], [Some(20), Some(40), Some(10)]]);
        for (c, w) in WIDTHS.iter().enumerate() {
            assert_eq!(p2.violations(slot, c, f.level[c]), 0);
            assert!(p2.violations(slot, c, (f.level[c] + 1) % w) > 0);
        }
        assert_eq!(p2.equal[slot][1][1], 3);
        let r = report(&p1, &p2, &window(slot, truth));
        let row = &r["slots"][0];
        assert_eq!(row["slot"], slot);
        assert_eq!(row["value"], json!(truth));
        assert_eq!(row["decided"], json!([5, 4, 4]));
        assert_eq!(row["violations"], json!([0, 0, 0]));
        assert_eq!(row["halves_agree"], true);
        assert_eq!(row["seed_equal"], true);
        assert_eq!(row["seed_fits"], true);
        assert_eq!(row["seed_deficit"], json!([0.0, 0.0, 0.0]));
        assert_eq!(row["seed_violations"], json!([0, 0, 0]));
        assert_eq!(row["seed_counts"], json!([3, 0]));
        assert_eq!(row["candidates"].as_array().unwrap().len(), 1);
        assert_eq!(row["candidates"][0][1], json!([3, 0]));
        // A seed with other green differences is rated on red only.
        let other = [20, 41, 10, 5, 50, 3];
        let r = report(&p1, &p2, &window(slot, other));
        let row = &r["slots"][0];
        assert_eq!(row["seed_equal"], false);
        assert_eq!(row["seed_fits"], false);
        assert_eq!(row["seed_deficit"], json!([0.0, null, null]));
        assert_eq!(row["seed_violations"], json!([0, null, null]));
        // Its differences make one block of code 3 equal: evidence against.
        assert_eq!(row["seed_counts"], json!([0, 1]));
    }

    #[test]
    fn transparent_blocks_vote_for_the_levels() {
        // Two equal blocks start from slot 7: one all transparent, one of
        // codes 0 and 3; a transparent table-free block follows.
        let slot = 7;
        let truth = [3, 4, 5, 3, 4, 5];
        let mut l = hand_lanes(Mode::Bc1, 3);
        for i in 0..2 {
            set_refs(&mut l, Mode::Bc1, i, i + WINDOW_SLOTS - slot, 0);
            block(&mut l, i, minus([0; 6], truth), ONLY_3);
        }
        set(&mut l, 8, 1, ONLY_0);
        block(&mut l, 2, [0; 6], ONLY_3);
        let mut p1 = Pass1::new();
        p1.add(&l, 0);
        let seed = Window::from_json(SEED).unwrap();
        let mut p2 = Pass2::new(&p1, &seed);
        // No block of only code 0: the differences come from the seed.
        assert_eq!(p2.delta[slot].1, "seed");
        p2.delta[slot] = ([0; 3], "votes");
        p2.add(&l, 0);
        for (c, &t) in truth[..3].iter().enumerate() {
            assert_eq!(p2.zero[slot][0][c][t], 1);
        }
        assert_eq!(p2.equal[slot][0][ONLY_CODE_3], 1);
        assert_eq!(p2.equal[slot][0][ONLY_CODE_0 | CODE_3], 1);
        // No block decides a channel, so every level ties and the
        // transparent block picks.
        let f = fit(&p2, slot);
        assert_eq!(f.ties, [32, 64, 32]);
        assert_eq!(f.value(), truth);
        let r = report(&p1, &p2, &seed);
        let row = &r["slots"][0];
        assert_eq!(row["equal"], 2);
        assert_eq!(row["equal_code3"], 1);
        assert_eq!(
            row["zero"],
            json!([[3, 1, 0, 1], [4, 1, 0, 1], [5, 1, 0, 1]])
        );
    }

    #[test]
    fn code_3_blocks_rule_out_one_off_differences() {
        // Near-flat blocks with c0 = c1 + 1 in blue land one off the slot's
        // differences: their three blocks of only code 0 outvote the two
        // equal ones, but their two gradient blocks that use code 3 rule
        // them out.
        let mut p1 = Pass1::new();
        p1.order[ONLY_CODE_0] = [10, 89, 1];
        p1.order[15] = [1000, 0, 0];
        let (d, off) = ([17, 10, 25], [17, 10, 26]);
        for (h, at, n) in [(0, d, [2, 0]), (1, off, [3, 2])] {
            p1.votes[9][h] = vec![[0; 2]; CELLS];
            p1.votes[9][h][pack(at)] = n;
        }
        assert_eq!(unpack(pack(off)), off);
        let (best, n, lead) = p1.vote(9, &[0, 1]).unwrap();
        assert_eq!((best, n), (d, [2, 0]));
        assert!(lead > 0.0, "{lead}");
        // Without them the one-off differences win; with only code 3
        // blocks, no differences score.
        p1.votes[9][1][pack(off)] = [3, 0];
        assert_eq!(p1.vote(9, &[0, 1]).unwrap().0, off);
        assert_eq!(p1.vote(9, &[0]).unwrap().0, d);
        p1.votes[9][0][pack(d)] = [0, 5];
        assert_eq!(p1.vote(9, &[0]), None);
    }

    #[test]
    fn best_finds_the_lead_and_ties() {
        assert_eq!(best(&[-3.0, -1.0, -2.0]), (1, 1.0, 1));
        assert_eq!(best(&[0.0, 0.0]).2, 2);
        assert_eq!(most(&[1, 3, 3], 0..3), 1);
        // c0 > c1 when (a + d0) mod w + k wraps: w 4, d0 1, k 2.
        assert!(!wraps(0, 6, 4) && wraps(1, 6, 4) && wraps(2, 6, 4) && !wraps(3, 6, 4));
    }
}
