//! Copy-rule exclusions for the BC1 window (clean BCPack tables plan,
//! step 4).
//!
//! The encoder takes the nearest exact endpoint copy, the zero reference
//! first: the census found no exception among the table-free blocks. The
//! window sits before block 0 like 256 more blocks: from block `i`,
//! reference `a > i` names slot `256 + i - a`, so slots are the farthest
//! references, slot 255 the nearest of them. If the rule holds for slots
//! too, block `i`'s endpoints differ from those of every reference it
//! passed over: the references before its own when it copies (all its
//! residuals zero), and all 256 when it does not. Where one side of such
//! a pair is a slot's value plus a known sum and the other side is known,
//! the pair rules out one value of that slot.
//!
//! A side is known when its chain ends at the zero reference (table-free)
//! or starts from a trusted slot: a seed slot whose differences no block
//! of code 3 with another code rules out (pass 1). Each slot's exclusions
//! are counted in a box of -2..=2 per field around a centre: the seed for
//! a trusted slot, else a value the caller picks. Counts are split by what
//! made the known side known: table-free (clean) or a trusted slot (which
//! a wrong seed can spoil). On trusted slots the check is that the seed is
//! never excluded; elsewhere the box values left are the slot's
//! candidates.
//!
//! Each excluded value is mostly some nearby block's endpoints taken back
//! to the slot, so exclusions crowd around the slot's true value: a pass
//! can also count, per channel, every excluded pair (field 0, field 1),
//! and the most excluded pair locates a slot whose fit is far off.

use crate::census::{endpoint_fields, tree_roots, WINDOW_SLOTS};
use crate::window::WIDTHS;
use anaconda_bcpack::format::{self, Mode, Source};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The farthest reference.
const MAX_REFERENCE: usize = 255;
/// Packed values: field `k` (R0 G0 B0 R1 G1 B1) in byte `k`, masked to
/// its width.
const MASK: u64 = mask();
const HIGH: u64 = 0x8080_8080_8080;
const ONES: u64 = 0x0101_0101_0101;
/// No value.
const NONE: u64 = u64::MAX;
/// The root of a table-free block.
const FREE: usize = WINDOW_SLOTS;
/// Offsets -2..=2 per field; a box index has one base-5 digit per field,
/// R0 most significant, digit = offset + 2.
const SIDE: usize = 5;
const BOX: usize = SIDE.pow(6);
/// What made the known side known: the zero reference, a table-free block,
/// a block from a trusted slot, a trusted slot itself.
const KINDS: usize = 4;
/// Per channel, where its pairs (field 0, field 1) start among a slot's
/// pairs, and its width: R, G, B one after another.
const CHANNELS: [(usize, usize); 3] = [
    (0, WIDTHS[0]),
    (WIDTHS[0] * WIDTHS[0], WIDTHS[1]),
    (WIDTHS[0] * WIDTHS[0] + WIDTHS[1] * WIDTHS[1], WIDTHS[2]),
];
const PAIRS: usize = CHANNELS[2].0 + WIDTHS[2] * WIDTHS[2];
/// Offsets within distance 2 (sum of absolute offsets) in the box.
const NEAR: usize = 85;
/// Most excluded pairs reported per channel.
const PEAKS: usize = 3;

const fn mask() -> u64 {
    let (mut m, mut k) = (0, 0);
    while k < 6 {
        m |= (WIDTHS[k % 3] as u64 - 1) << (8 * k);
        k += 1;
    }
    m
}

fn pack(v: [usize; 6]) -> u64 {
    v.iter()
        .enumerate()
        .fold(0, |p, (k, &x)| p | (x as u64) << (8 * k))
}

fn unpack(p: u64) -> [usize; 6] {
    std::array::from_fn(|k| (p >> (8 * k) & 0xFF) as usize)
}

fn add(a: u64, b: u64) -> u64 {
    (a + b) & MASK
}

fn sub(a: u64, b: u64) -> u64 {
    ((a | HIGH) - b) & MASK
}

/// The box index of the packed offset `d`, if every field is within 2.
fn boxed(d: u64) -> Option<usize> {
    let y = add(d, 2 * ONES);
    // A field of SIDE or more carries into its high bit.
    if (y + (0x80 - SIDE as u64) * ONES) & HIGH != 0 {
        return None;
    }
    Some((0..6).fold(0, |b, k| b * SIDE + (y >> (8 * k) & 0xFF) as usize))
}

/// The offsets of box index `b`.
fn offset(b: usize) -> [i64; 6] {
    std::array::from_fn(|k| (b / SIDE.pow(5 - k as u32) % SIDE) as i64 - 2)
}

/// The slots as the pass sees them.
pub struct Frame {
    /// Per slot: the seed's differences ruled out by this many blocks of
    /// code 3 with another code; None without a seed. Trusted: Some(0).
    ruled: Vec<Option<u64>>,
    seed: Vec<Option<[usize; 6]>>,
    fit: Vec<Option<[usize; 6]>>,
    /// Per slot, packed: the box centre (the seed where trusted), and the
    /// value where trusted.
    centre: Vec<u64>,
    known: Vec<u64>,
    /// Per slot: the box index of the seed and of the fit, if inside.
    at: Vec<[Option<usize>; 2]>,
}

impl Frame {
    /// `centre`: the box centres of the untrusted slots.
    pub fn new(
        ruled: Vec<Option<u64>>,
        seed: Vec<Option<[usize; 6]>>,
        fit: Vec<Option<[usize; 6]>>,
        centre: &[Option<[usize; 6]>],
    ) -> Frame {
        let trusted = |s: usize| ruled[s] == Some(0);
        let centre: Vec<u64> = (0..WINDOW_SLOTS)
            .map(|s| (if trusted(s) { seed[s] } else { centre[s] }).map_or(NONE, pack))
            .collect();
        let known = (0..WINDOW_SLOTS)
            .map(|s| if trusted(s) { centre[s] } else { NONE })
            .collect();
        let at = (0..WINDOW_SLOTS)
            .map(|s| {
                [seed[s], fit[s]].map(|v| {
                    v.filter(|_| centre[s] != NONE)
                        .and_then(|v| boxed(sub(pack(v), centre[s])))
                })
            })
            .collect();
        Frame {
            ruled,
            seed,
            fit,
            centre,
            known,
            at,
        }
    }

    fn trusted(&self, s: usize) -> bool {
        self.ruled[s] == Some(0)
    }
}

/// The exclusions counted on one share of the chunks.
pub struct Tally {
    /// Per slot: pairs that rule out a value, and those inside the box.
    events: Vec<[u64; 2]>,
    /// Per slot and box index: pairs that rule the value out whose known
    /// side is table-free or the zero reference, and the rest (empty when
    /// the pairs are counted instead).
    count: Vec<[u32; 2]>,
    /// Per slot, for the seed and the fit: pairs that rule it out, by kind.
    at: Vec<[[u64; KINDS]; 2]>,
    /// Per trusted slot and slot: pairs through that slot's seed that rule
    /// out the trusted slot's seed.
    spoilt: BTreeMap<(usize, usize), u64>,
    /// Per slot and channel pair: pairs that rule out a value with it, in
    /// the whole space (empty when not counted).
    pairs: Vec<u32>,
    /// Blocks: all, from a slot, copies.
    blocks: [u64; 3],
}

impl Tally {
    /// `pairs`: count the excluded channel pairs instead of the box.
    pub fn new(pairs: bool) -> Tally {
        Tally {
            events: vec![[0; 2]; WINDOW_SLOTS],
            count: vec![[0; 2]; if pairs { 0 } else { WINDOW_SLOTS * BOX }],
            at: vec![[[0; KINDS]; 2]; WINDOW_SLOTS],
            spoilt: BTreeMap::new(),
            pairs: vec![0; if pairs { WINDOW_SLOTS * PAIRS } else { 0 }],
            blocks: [0; 3],
        }
    }

    /// Adds `other`'s counts.
    pub fn merge(&mut self, other: Tally) {
        let events = self.events.iter_mut().flatten();
        let at = self.at.iter_mut().flatten().flatten();
        let theirs = other.events.iter().flatten();
        let their_at = other.at.iter().flatten().flatten();
        for (a, b) in events
            .chain(at)
            .chain(&mut self.blocks)
            .zip(theirs.chain(their_at).chain(&other.blocks))
        {
            *a += b;
        }
        let count = self.count.iter_mut().flatten();
        for (a, b) in count
            .chain(&mut self.pairs)
            .zip(other.count.iter().flatten().chain(&other.pairs))
        {
            *a += b;
        }
        for (k, n) in other.spoilt {
            *self.spoilt.entry(k).or_default() += n;
        }
    }

    /// Slot `s` cannot have the value `d` above its centre; `kind` and
    /// `via` (a slot, or [`FREE`]) say what made the known side known.
    fn hit(&mut self, frame: &Frame, s: usize, d: u64, kind: usize, via: usize) {
        self.events[s][0] += 1;
        if !self.pairs.is_empty() {
            let x = unpack(add(d, frame.centre[s]));
            for (c, (start, w)) in CHANNELS.iter().enumerate() {
                self.pairs[s * PAIRS + start + x[c] * w + x[c + 3]] += 1;
            }
            return;
        }
        if let Some(b) = boxed(d) {
            self.events[s][1] += 1;
            self.count[s * BOX + b][usize::from(kind >= 2)] += 1;
            for (at, n) in frame.at[s].iter().zip(&mut self.at[s]) {
                if *at == Some(b) {
                    n[kind] += 1;
                }
            }
            if kind >= 2 && frame.trusted(s) && frame.at[s][0] == Some(b) {
                *self.spoilt.entry((s, via)).or_default() += 1;
            }
        }
    }

    /// Per channel of slot `s`, the most excluded pairs (field 0, field 1)
    /// and their counts, most first; empty where none is counted.
    fn peaks(&self, s: usize) -> [Vec<[usize; 3]>; 3] {
        CHANNELS.map(|(start, w)| {
            if self.pairs.is_empty() {
                return vec![];
            }
            let counts = &self.pairs[s * PAIRS + start..][..w * w];
            let mut v: Vec<[usize; 3]> = (0..w * w)
                .filter(|&k| counts[k] > 0)
                .map(|k| [k / w, k % w, counts[k] as usize])
                .collect();
            v.sort_by_key(|p| (std::cmp::Reverse(p[2]), p[0], p[1]));
            v.truncate(PEAKS);
            v
        })
    }

    /// Per slot: the value whose every channel pair is the most excluded
    /// one, where the pairs were counted; else `fallback`.
    pub fn centres(&self, fallback: &[Option<[usize; 6]>]) -> Vec<Option<[usize; 6]>> {
        (0..WINDOW_SLOTS)
            .map(|s| match self.peaks(s) {
                [r, g, b] if !r.is_empty() && !g.is_empty() && !b.is_empty() => {
                    Some([r[0][0], g[0][0], b[0][0], r[0][1], g[0][1], b[0][1]])
                }
                _ => fallback[s],
            })
            .collect()
    }

    /// Counts one BC1 chunk.
    pub fn add(&mut self, frame: &Frame, lanes: &LaneOutput) {
        let n = lanes.target / Mode::Bc1.symbols_per_block();
        let fields = endpoint_fields(Mode::Bc1);
        // Per block: its root, its fields with the window at zero, its
        // value if known, and its value were its root at its centre.
        let roots = tree_roots(Mode::Bc1, lanes);
        let (mut root, mut f) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut kv, mut g) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, r) in roots.iter().enumerate() {
            let (e, _) = format::block_references(Mode::Bc1, lanes, i);
            let ri = r[0].unwrap_or(FREE);
            let pred = match format::source(i, e) {
                Source::Block(j) => f[j],
                _ => 0,
            };
            let residual = fields.iter().enumerate().fold(0, |p, (k, fl)| {
                p | u64::from(format::residual(lanes.lane(fl.lane)[i], fl.bits)) << (8 * k)
            });
            let fi = add(pred, residual);
            let (ki, gi) = match ri {
                FREE => (fi, NONE),
                s => {
                    let on = |v: u64| if v == NONE { NONE } else { add(v, fi) };
                    (on(frame.known[s]), on(frame.centre[s]))
                }
            };
            root.push(ri);
            f.push(fi);
            kv.push(ki);
            g.push(gi);
            let copy = residual == 0;
            self.blocks[0] += 1;
            self.blocks[1] += u64::from(ri != FREE);
            self.blocks[2] += u64::from(copy);
            // The references the encoder passed over.
            let passed = if copy { e } else { MAX_REFERENCE + 1 };
            for a in 0..passed {
                let (ro, ko, go, kind) = if a == 0 {
                    (FREE, 0, NONE, 0)
                } else if a <= i {
                    let j = i - a;
                    (root[j], kv[j], g[j], if root[j] == FREE { 1 } else { 2 })
                } else {
                    let t = i + WINDOW_SLOTS - a;
                    (t, frame.known[t], frame.centre[t], 3)
                };
                if ro == ri {
                    continue;
                }
                if gi != NONE && ko != NONE {
                    self.hit(frame, ri, sub(ko, gi), kind, ro);
                }
                if ki != NONE && go != NONE {
                    self.hit(frame, ro, sub(ki, go), if ri == FREE { 1 } else { 2 }, ri);
                }
            }
        }
    }

    /// Pairs that rule out offset `o` of slot `s`'s centre: clean, rest.
    #[cfg(test)]
    fn against(&self, s: usize, o: [i64; 6]) -> [u32; 2] {
        let b = o.iter().fold(0, |b, &x| b * SIDE + (x + 2) as usize);
        self.count[s * BOX + b]
    }

    /// One row per slot with a centre. `left`: box values no pair rules
    /// out, and those no clean pair does; `near`: the offsets within
    /// distance 2 of the centre that no clean pair rules out, as
    /// [index in box order among the 85, other pairs against it];
    /// `spoilt` (trusted slots): [slot, pairs] through other slots' seeds
    /// that rule this seed out; `peaks`: per channel, the most excluded
    /// pairs [field 0, field 1, pairs] that `counted` holds.
    pub fn report(&self, frame: &Frame, counted: &Tally) -> Value {
        let ball: Vec<usize> = (0..BOX)
            .filter(|&b| offset(b).iter().map(|x| x.abs()).sum::<i64>() <= 2)
            .collect();
        assert_eq!(ball.len(), NEAR);
        let mut rows = Vec::new();
        for s in (0..WINDOW_SLOTS).filter(|&s| frame.centre[s] != NONE) {
            let counts = &self.count[s * BOX..(s + 1) * BOX];
            let left = [
                counts.iter().filter(|c| **c == [0, 0]).count(),
                counts.iter().filter(|c| c[0] == 0).count(),
            ];
            let near: Vec<[u32; 2]> = (0..NEAR)
                .filter(|&k| counts[ball[k]][0] == 0)
                .map(|k| [k as u32, counts[ball[k]][1]])
                .collect();
            let spoilt: Vec<[u64; 2]> = self
                .spoilt
                .range((s, 0)..=(s, FREE))
                .map(|(&(_, via), &n)| [via as u64, n])
                .collect();
            let at = |v: usize| frame.at[s][v].map(|_| self.at[s][v]);
            rows.push(json!({
                "slot": s,
                "trusted": frame.trusted(s),
                "ruled": frame.ruled[s],
                "centre": unpack(frame.centre[s]),
                "seed": frame.seed[s],
                "fit": frame.fit[s],
                "events": self.events[s],
                "at": [at(0), at(1)],
                "left": left,
                "near": near,
                "spoilt": spoilt,
                "peaks": counted.peaks(s),
            }));
        }
        json!({
            "box": "index = digits base 5, R0 first, digit = offset + 2 (-2..=2)",
            "near": "index among the 85 box offsets with sum of absolute offsets <= 2, in box order",
            "kinds": ["zero", "table-free block", "block from a trusted slot", "trusted slot"],
            "blocks": self.blocks,
            "slots": rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::tests::{hand_lanes, set, set_refs};

    #[test]
    fn boxes_wrap_each_field() {
        let c = pack([0, 63, 31, 5, 0, 30]);
        let o = [-1, 1, 2, -2, 0, 1];
        let v = [31, 0, 1, 3, 0, 31];
        let b = boxed(sub(pack(v), c)).unwrap();
        assert_eq!(offset(b), o);
        assert_eq!(add(c, sub(pack(v), c)), pack(v));
        assert_eq!(boxed(0), Some(BOX / 2));
        assert_eq!(boxed(pack([3, 0, 0, 0, 0, 0])), None);
        assert_eq!(boxed(pack([0, 0, 0, 0, 61, 0])), None);
        assert_eq!(unpack(pack(v)), v);
    }

    #[test]
    fn passed_over_references_rule_values_out() {
        // Slot 100 is trusted, slot 200 is not. Block 0 starts from slot
        // 200 with R0 + 1 (not a copy); block 1 is table-free, G0 = 2.
        let sd = [31, 0, 0, 0, 63, 0];
        let c = [30, 0, 0, 0, 0, 0];
        let mut ruled = vec![None; WINDOW_SLOTS];
        let mut seed = vec![None; WINDOW_SLOTS];
        let mut fit = vec![None; WINDOW_SLOTS];
        (ruled[100], seed[100]) = (Some(0), Some(sd));
        (ruled[200], fit[200]) = (Some(3), Some(c));
        let frame = Frame::new(ruled, seed, fit.clone(), &fit);
        let mut lanes = hand_lanes(Mode::Bc1, 2);
        set_refs(&mut lanes, Mode::Bc1, 0, 56, 0);
        set(&mut lanes, 2, 0, format::zigzag(1));
        set(&mut lanes, 3, 1, format::zigzag(2));
        let mut t = Tally::new(false);
        t.add(&frame, &lanes);
        assert_eq!(t.blocks, [2, 1, 0]);
        // Block 0 is not zero (slot 200 = 31 would make it so), nor slot
        // 100 (through its seed); block 1 is not block 0, nor slot 200.
        assert_eq!(t.against(200, [1, 0, 0, 0, 0, 0]), [1, 0]);
        assert_eq!(t.against(200, [0, 0, 0, 0, -1, 0]), [0, 1]);
        assert_eq!(t.against(200, [1, 2, 0, 0, 0, 0]), [1, 0]);
        assert_eq!(t.against(200, [2, 2, 0, 0, 0, 0]), [1, 0]);
        assert_eq!(t.events[200], [4, 4]);
        assert_eq!(t.at[200], [[0; KINDS]; 2]);
        // Block 1 is not slot 100 either; its seed stands.
        assert_eq!(t.against(100, [1, 2, 0, 0, 1, 0]), [1, 0]);
        assert_eq!(t.events[100], [1, 1]);
        assert_eq!(t.at[100][0], [0; KINDS]);
        // The excluded values of slot 200: (31 0 0 0 0 0), (30 0 0 0 63 0),
        // (31 2 0 0 0 0), (0 2 0 0 0 0).
        let mut counted = Tally::new(true);
        counted.add(&frame, &lanes);
        assert_eq!(counted.events[200], [4, 0]);
        let t = (t, counted);
        assert_eq!(
            t.1.peaks(200),
            [
                vec![[31, 0, 2], [0, 0, 1], [30, 0, 1]],
                vec![[2, 0, 2], [0, 0, 1], [0, 63, 1]],
                vec![[0, 0, 4]],
            ]
        );
        let centres = t.1.centres(&fit);
        assert_eq!(centres[200], Some([31, 2, 0, 0, 0, 0]));
        assert_eq!(centres[7], None);
        let r = t.0.report(&frame, &t.1);
        assert_eq!(r["slots"].as_array().unwrap().len(), 2);
        assert_eq!(r["slots"][1]["left"], json!([BOX - 4, BOX - 3]));
        // In distance 2 only (1 0 0 0 0 0) is ruled out by a clean pair;
        // (0 0 0 0 -1 0), index 38, only through slot 100's seed.
        let near = r["slots"][1]["near"].as_array().unwrap();
        assert_eq!(near.len(), NEAR - 1);
        assert!(near.contains(&json!([38, 1])));
        assert_eq!(r["slots"][1]["peaks"][2], json!([[0, 0, 4]]));
        // A copy passes over only the references before its own.
        let mut copy = hand_lanes(Mode::Bc1, 1);
        set_refs(&mut copy, Mode::Bc1, 0, 56, 0);
        let mut t = Tally::new(false);
        t.add(&frame, &copy);
        assert_eq!(t.events[200], [1, 1]);
        assert_eq!(t.against(200, [2, 0, 0, 0, 0, 0]), [1, 0]);
        assert!(t.peaks(200).iter().all(Vec::is_empty));
    }

    #[test]
    fn a_seed_ruled_out_through_another_seed_is_spoilt() {
        // Block 0 starts from trusted slot 100 with R0 + 1 and passes over
        // trusted slot 150, whose seed is the same value.
        let mut ruled = vec![None; WINDOW_SLOTS];
        let mut seed = vec![None; WINDOW_SLOTS];
        (ruled[100], seed[100]) = (Some(0), Some([3, 0, 0, 0, 0, 0]));
        (ruled[150], seed[150]) = (Some(0), Some([4, 0, 0, 0, 0, 0]));
        let none = vec![None; WINDOW_SLOTS];
        let frame = Frame::new(ruled, seed, none.clone(), &none);
        let mut lanes = hand_lanes(Mode::Bc1, 1);
        set_refs(&mut lanes, Mode::Bc1, 0, 156, 0);
        set(&mut lanes, 2, 0, format::zigzag(1));
        let mut t = Tally::new(false);
        t.add(&frame, &lanes);
        assert_eq!(t.at[100][0], [0, 0, 0, 1]);
        assert_eq!(t.at[150][0], [0, 0, 1, 0]);
        // Zero and slot 150 for slot 100; block 0 for slot 150. Slot 100
        // itself tells nothing about slot 100.
        assert_eq!(t.events[100], [2, 1]);
        assert_eq!(t.events[150], [1, 1]);
        let r = t.report(&frame, &t);
        assert_eq!(r["slots"][0]["spoilt"], json!([[150, 1]]));
        assert_eq!(r["slots"][1]["spoilt"], json!([[100, 1]]));
        // Shares add up.
        let mut other = Tally::new(false);
        other.add(&frame, &lanes);
        t.merge(other);
        assert_eq!(t.events[100], [4, 2]);
        assert_eq!(t.at[150][0], [0, 0, 2, 0]);
        assert_eq!(t.against(100, [0; 6]), [0, 2]);
        assert_eq!(t.spoilt[&(100, 150)], 2);
        let (mut pairs, mut more) = (Tally::new(true), Tally::new(true));
        pairs.add(&frame, &lanes);
        more.add(&frame, &lanes);
        pairs.merge(more);
        assert_eq!(pairs.peaks(150)[0], vec![[4, 0, 2]]);
    }

    #[test]
    fn a_chain_carries_its_sum_and_a_copy_passes_over_less() {
        // Block 0 starts from untrusted slot 200 with R0 + 1; block 1
        // copies block 0, so it passes over only the zero reference.
        let mut ruled = vec![None; WINDOW_SLOTS];
        let mut fit = vec![None; WINDOW_SLOTS];
        (ruled[200], fit[200]) = (Some(3), Some([30, 0, 0, 0, 0, 0]));
        let frame = Frame::new(ruled, vec![None; WINDOW_SLOTS], fit.clone(), &fit);
        let mut lanes = hand_lanes(Mode::Bc1, 2);
        set_refs(&mut lanes, Mode::Bc1, 0, 56, 0);
        set(&mut lanes, 2, 0, format::zigzag(1));
        set_refs(&mut lanes, Mode::Bc1, 1, 1, 0);
        let mut t = Tally::new(false);
        t.add(&frame, &lanes);
        assert_eq!(t.blocks, [2, 2, 1]);
        assert_eq!(t.events[200], [2, 2]);
        assert_eq!(t.against(200, [1, 0, 0, 0, 0, 0]), [2, 0]);
    }
}
