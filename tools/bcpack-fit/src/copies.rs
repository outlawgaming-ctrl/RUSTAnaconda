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
//! a trusted slot, the fit for the rest. On trusted slots the check is
//! that the seed is never excluded; elsewhere the box values left are the
//! slot's candidates.

use crate::census::{endpoint_fields, WINDOW_SLOTS};
use anaconda_bcpack::format::{self, Mode, Source};
use anaconda_bcpack::rans::LaneOutput;
use serde_json::{json, Value};

/// The farthest reference.
const MAX_REFERENCE: usize = 255;
/// Packed values: field `k` (R0 G0 B0 R1 G1 B1) in byte `k`, masked to
/// its width.
const MASK: u64 = 0x1F3F_1F1F_3F1F;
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
/// Survivor lists longer than this are left out of the report.
const SURVIVORS: usize = 64;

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
    // A field of 5 or more carries into its high bit.
    if (y + 0x7B * ONES) & HIGH != 0 {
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
    /// Per slot, packed: the box centre, and the value where trusted.
    centre: Vec<u64>,
    known: Vec<u64>,
    /// Per slot: the box index of the seed and of the fit, if inside.
    at: Vec<[Option<usize>; 2]>,
}

impl Frame {
    pub fn new(
        ruled: Vec<Option<u64>>,
        seed: Vec<Option<[usize; 6]>>,
        fit: Vec<Option<[usize; 6]>>,
    ) -> Frame {
        let trusted = |s: usize| ruled[s] == Some(0);
        let centre: Vec<u64> = (0..WINDOW_SLOTS)
            .map(|s| (if trusted(s) { seed[s] } else { fit[s] }).map_or(NONE, pack))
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
}

/// The exclusions counted on one share of the chunks.
pub struct Tally {
    /// Per slot: pairs that rule out a value, and those inside the box.
    events: Vec<[u64; 2]>,
    /// Per slot and box index: pairs that rule the value out.
    count: Vec<u32>,
    /// Per slot, for the seed and the fit: pairs that rule it out, by kind.
    at: Vec<[[u64; KINDS]; 2]>,
    /// Blocks: all, from a slot, copies.
    blocks: [u64; 3],
}

impl Tally {
    pub fn new() -> Tally {
        Tally {
            events: vec![[0; 2]; WINDOW_SLOTS],
            count: vec![0; WINDOW_SLOTS * BOX],
            at: vec![[[0; KINDS]; 2]; WINDOW_SLOTS],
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
        for (a, b) in self.count.iter_mut().zip(&other.count) {
            *a += b;
        }
    }

    /// Slot `s` cannot have the value `d` above its centre.
    fn hit(&mut self, frame: &Frame, s: usize, d: u64, kind: usize) {
        self.events[s][0] += 1;
        if let Some(b) = boxed(d) {
            self.events[s][1] += 1;
            self.count[s * BOX + b] += 1;
            for (at, n) in frame.at[s].iter().zip(&mut self.at[s]) {
                if *at == Some(b) {
                    n[kind] += 1;
                }
            }
        }
    }

    /// Counts one BC1 chunk.
    pub fn add(&mut self, frame: &Frame, lanes: &LaneOutput) {
        let n = lanes.target / Mode::Bc1.symbols_per_block();
        let fields = endpoint_fields(Mode::Bc1);
        // Per block: its root, its fields with the window at zero, its
        // value if known and its value minus its root's centre.
        let (mut root, mut f) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut kv, mut g) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let (e, _) = format::block_references(Mode::Bc1, lanes, i);
            let (ri, pred) = match format::source(i, e) {
                Source::Zero => (FREE, 0),
                Source::Block(j) => (root[j], f[j]),
                Source::Dictionary(_) => ((i + WINDOW_SLOTS - e) % WINDOW_SLOTS, 0),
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
                    self.hit(frame, ri, sub(ko, gi), kind);
                }
                if ki != NONE && go != NONE {
                    self.hit(frame, ro, sub(ki, go), if ri == FREE { 1 } else { 2 });
                }
            }
        }
    }

    /// Pairs that rule out offset `o` of slot `s`'s centre.
    #[cfg(test)]
    fn against(&self, s: usize, o: [i64; 6]) -> u32 {
        let b = o.iter().fold(0, |b, &x| b * SIDE + (x + 2) as usize);
        self.count[s * BOX + b]
    }

    /// One row per slot with a centre. `excluded`: box values ruled out by
    /// at least 1, 2, 4 and 16 pairs; `survivors`: the box indices no pair
    /// rules out, when at most [`SURVIVORS`]; `near` (untrusted slots): the
    /// pairs against each offset within distance 2 (sum of absolute
    /// offsets), in box order.
    pub fn report(&self, frame: &Frame) -> Value {
        let mut rows = Vec::new();
        for s in (0..WINDOW_SLOTS).filter(|&s| frame.centre[s] != NONE) {
            let counts = &self.count[s * BOX..(s + 1) * BOX];
            let trusted = frame.ruled[s] == Some(0);
            let excluded = [1, 2, 4, 16].map(|t| counts.iter().filter(|&&c| c >= t).count());
            let survivors: Vec<usize> = (0..BOX).filter(|&b| counts[b] == 0).collect();
            let at = |v: usize| frame.at[s][v].map(|_| self.at[s][v]);
            let mut row = json!({
                "slot": s,
                "trusted": trusted,
                "ruled": frame.ruled[s],
                "centre": unpack(frame.centre[s]),
                "seed": frame.seed[s],
                "fit": frame.fit[s],
                "events": self.events[s],
                "excluded": excluded,
                "at": [at(0), at(1)],
                "survivors": (survivors.len() <= SURVIVORS).then_some(&survivors),
                "left": survivors.len(),
            });
            if !trusted {
                let near: Vec<u32> = (0..BOX)
                    .filter(|&b| offset(b).iter().map(|x| x.abs()).sum::<i64>() <= 2)
                    .map(|b| counts[b])
                    .collect();
                row["near"] = json!(near);
            }
            rows.push(row);
        }
        json!({
            "box": "index = digits base 5, R0 first, digit = offset + 2 (-2..=2)",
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
        let frame = Frame::new(ruled, seed, fit);
        let mut lanes = hand_lanes(Mode::Bc1, 2);
        set_refs(&mut lanes, Mode::Bc1, 0, 56, 0);
        set(&mut lanes, 2, 0, format::zigzag(1));
        set(&mut lanes, 3, 1, format::zigzag(2));
        let mut t = Tally::new();
        t.add(&frame, &lanes);
        assert_eq!(t.blocks, [2, 1, 0]);
        // Block 0 is not zero (slot 200 = 31 would make it so), nor slot
        // 100; block 1 is not block 0, nor slot 200.
        assert_eq!(t.against(200, [1, 0, 0, 0, 0, 0]), 1);
        assert_eq!(t.against(200, [0, 0, 0, 0, -1, 0]), 1);
        assert_eq!(t.against(200, [1, 2, 0, 0, 0, 0]), 1);
        assert_eq!(t.against(200, [2, 2, 0, 0, 0, 0]), 1);
        assert_eq!(t.events[200], [4, 4]);
        assert_eq!(t.at[200], [[0; KINDS]; 2]);
        // Block 1 is not slot 100 either; its seed stands.
        assert_eq!(t.against(100, [1, 2, 0, 0, 1, 0]), 1);
        assert_eq!(t.events[100], [1, 1]);
        assert_eq!(t.at[100][0], [0; KINDS]);
        let r = t.report(&frame);
        assert_eq!(r["slots"].as_array().unwrap().len(), 2);
        assert_eq!(r["slots"][1]["left"], BOX - 4);
        assert_eq!(r["slots"][1]["near"].as_array().unwrap().len(), 85);
        // A copy passes over only the references before its own.
        let mut copy = hand_lanes(Mode::Bc1, 1);
        set_refs(&mut copy, Mode::Bc1, 0, 56, 0);
        let mut t = Tally::new();
        t.add(&frame, &copy);
        assert_eq!(t.events[200], [1, 1]);
        assert_eq!(t.against(200, [2, 0, 0, 0, 0, 0]), 1);
    }
}
