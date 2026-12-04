//! The census of the clean BCPack tables plan (step 2): what the player's
//! chunks offer a clean-room fit of the format's tables, before any value is
//! fitted.
//!
//! It reads each chunk's lanes and references. No dictionary or window
//! value is handed to the crate; the only filled tables are the clean index
//! tables of the block conventions ([`crate::conventions`]: BC1's quad
//! codebook and the measured pair ranks). Nothing it counts depends on the
//! tables that are to be replaced.
//!
//! Per mode it counts:
//!
//! * the blocks whose index reference (lane 1) is not zero, and those that
//!   reach before the chunk: the index half of a dictionary is only needed
//!   if some do;
//! * the blocks that start from each table entry (a BC1 window slot or a
//!   dictionary entry), per half: the observations a fit of that entry has;
//! * the blocks that descend from each table entry: its whole tree;
//! * BC7: the blocks per control code, and the anchor rule (oracle O2) on
//!   the control codes ([`crate::anchors`]);
//! * BC7: the spare range of the residual codes ([`crate::spare`]), and
//!   the flat rule on the indices (oracle O6, [`crate::flat`]);
//! * the other modes: the encoder's block conventions on table-free blocks
//!   (oracle O5, [`crate::conventions`]);
//! * the reference rules (oracle O3 and its variants) on table-free
//!   endpoint halves: for each rule in [`RULES`], whether some other
//!   reference the encoder could have used, known from the chunk alone,
//!   ranks better than the one it chose, over all references and within
//!   each search window of [`WINDOWS`]; and the distances it chose.

use crate::anchors::Anchors;
use crate::conventions::Conventions;
use crate::flat::Flat;
use crate::spare::Spare;
use anaconda_bcpack::bc1::{self, QuadTable, Window, ENDPOINT_WIDTHS};
use anaconda_bcpack::format::{self, Half, Mode, Source, DICTIONARY};
use anaconda_bcpack::rans::{self, LaneOutput};
use anaconda_bcpack::{bc7, bcn};
use std::collections::BTreeMap;

/// Slots of BC1's preset endpoint window.
pub const WINDOW_SLOTS: usize = 256;
/// Control codes of BC7 (lane 15's E and O: 5 + 4 bits).
pub const CONTROL_CODES: usize = 512;
/// The farthest a reference reaches back (one byte).
const MAX_REFERENCE: usize = 255;
/// Bits of the rANS probability scale: a symbol of frequency `f` costs
/// `PROBABILITY_BITS - log2(f)` bits.
const PROBABILITY_BITS: f64 = 16.0;
/// Two costs closer than this are equal (they are sums of a few logarithms).
const SAME_COST: f64 = 1e-9;
/// Endpoint fields of a block state, at most (BC3: two alpha, six colour).
const MAX_FIELDS: usize = 8;
/// Symbols of the largest alphabet (9 bits).
const MAX_SYMBOLS: usize = 512;

/// The modes the census reads (BC6H has no BCPack block rebuild).
pub const MODES: [Mode; 5] = [Mode::Bc1, Mode::Bc3, Mode::Bc4, Mode::Bc5, Mode::Bc7];

/// Ways an encoder might rank a block's endpoint references; lower ranks
/// better under each. `bits` is O3 proper: the bits under the fragment
/// models the chunk was coded with.
pub const RULES: [&str; 8] = [
    "bits",
    "symbol_sum",
    "residual_zigzag_sum",
    "residual_abs_sum",
    "nonzero_residuals",
    "max_abs_residual",
    // The distance of a reference that leaves every residual zero: the
    // encoder takes the nearest exact copy when there is one, trying the
    // zero reference (0) first.
    "nearest_exact_copy",
    // The same, but the zero reference is tried after every block.
    "nearest_block_copy",
];
const RULE_COUNT: usize = RULES.len();
const NONZERO: usize = 4;
/// Search windows: a block whose chosen reference is at most `W` against
/// the references at most `W`.
pub const WINDOWS: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// One rule tested on table-free endpoint halves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cheapest {
    /// Blocks whose chosen reference and every other known reference were ranked.
    pub tested: u64,
    /// Blocks where another known reference ranks better than the chosen one.
    pub violations: u64,
    /// Blocks where none ranks better but another ranks the same.
    pub ties: u64,
}

impl Cheapest {
    /// Counts one block; true when another reference ranks better.
    fn add(&mut self, chosen: f64, best: f64, tie: bool) -> bool {
        let better = best < chosen - SAME_COST;
        self.tested += 1;
        self.violations += better as u64;
        self.ties += (tie && !better) as u64;
        better
    }
}

/// One rule over all references and per window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleTest {
    pub all: Cheapest,
    /// Ties where no equally ranked reference is nearer than the chosen
    /// one, the zero reference counting as nearest.
    pub nearest_ties: u64,
    /// The same with the zero reference counting as farthest.
    pub nearest_block_ties: u64,
    /// Per window of [`WINDOWS`].
    pub windows: [Cheapest; WINDOWS.len()],
    /// On violations: blocks per distance of the nearest best reference
    /// (0 = the zero reference, which wins a tie for best).
    pub better_at: Vec<u64>,
}

/// The reference rules on one mode's table-free blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct References {
    /// Blocks per chosen endpoint reference.
    pub chosen: Vec<u64>,
    /// Blocks whose chosen reference leaves every endpoint residual zero.
    pub exact: u64,
    /// One per rule of [`RULES`].
    pub rules: Vec<RuleTest>,
}

impl References {
    fn new() -> References {
        let rule = RuleTest {
            all: Cheapest::default(),
            nearest_ties: 0,
            nearest_block_ties: 0,
            windows: [Cheapest::default(); WINDOWS.len()],
            better_at: vec![0; MAX_REFERENCE + 1],
        };
        References {
            chosen: vec![0; MAX_REFERENCE + 1],
            exact: 0,
            rules: vec![rule; RULE_COUNT],
        }
    }
}

/// What the census counts for one mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeCensus {
    pub chunks: u64,
    /// Chunks whose entropy layer did not decode (counted, not read further).
    pub failed_chunks: u64,
    pub blocks: u64,
    /// Blocks whose index reference is not zero.
    pub index_refs: u64,
    /// Of those, the blocks whose index reference reaches before the chunk.
    pub index_refs_before: u64,
    /// Blocks per table entry their endpoints start from: BC1 window slot,
    /// else dictionary entry.
    pub endpoint_roots: Vec<u64>,
    /// Blocks per dictionary entry their indices start from (BC1 has no
    /// index table: its early index references are in `index_refs_before`).
    pub index_roots: Vec<u64>,
    /// Blocks per table entry whose endpoints descend from it: the entry's
    /// whole tree, its roots and every block that copies one of them, which
    /// is what a rule seen through the tree can say about the entry.
    pub endpoint_trees: Vec<u64>,
    /// The same for the indices.
    pub index_trees: Vec<u64>,
    /// BC7: blocks per control code; empty for the other modes.
    pub controls: Vec<u64>,
    /// Blocks whose endpoints follow from the chunk alone: no table entry on
    /// their reference chain.
    pub table_free: u64,
    /// The reference rules on those blocks (not BC7, whose field widths
    /// need its controls).
    pub references: References,
    /// BC7: the anchor rule on the control codes.
    pub anchors: Option<Anchors>,
    /// BC1, BC3, BC4, BC5: the encoder's block conventions (oracle O5).
    pub conventions: Option<Conventions>,
    /// BC7: the spare range of the residual codes.
    pub spare: Option<Spare>,
    /// BC7: the flat rule (oracle O6).
    pub flat: Option<Flat>,
}

impl ModeCensus {
    fn new(mode: Mode) -> ModeCensus {
        let entries = if mode == Mode::Bc1 {
            WINDOW_SLOTS
        } else {
            DICTIONARY
        };
        ModeCensus {
            chunks: 0,
            failed_chunks: 0,
            blocks: 0,
            index_refs: 0,
            index_refs_before: 0,
            endpoint_roots: vec![0; entries],
            index_roots: vec![0; if mode == Mode::Bc1 { 0 } else { DICTIONARY }],
            endpoint_trees: vec![0; entries],
            index_trees: vec![0; if mode == Mode::Bc1 { 0 } else { DICTIONARY }],
            controls: vec![0; if mode == Mode::Bc7 { CONTROL_CODES } else { 0 }],
            table_free: 0,
            references: References::new(),
            anchors: (mode == Mode::Bc7).then(Anchors::new),
            conventions: Conventions::new(mode),
            spare: (mode == Mode::Bc7).then(Spare::new),
            flat: (mode == Mode::Bc7).then(Flat::new),
        }
    }
}

/// The census of every chunk read so far, per mode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub modes: BTreeMap<Mode, ModeCensus>,
}

impl Census {
    fn mode(&mut self, mode: Mode) -> &mut ModeCensus {
        self.modes
            .entry(mode)
            .or_insert_with(|| ModeCensus::new(mode))
    }

    /// Counts a chunk whose entropy layer did not decode.
    pub fn add_failure(&mut self, mode: Mode) {
        self.mode(mode).failed_chunks += 1;
    }

    /// Counts one chunk's decoded lanes. `mode` must be one of [`MODES`];
    /// `half` (0 or 1) is the split half of the chunk's store.
    pub fn add(&mut self, mode: Mode, lanes: &LaneOutput, half: usize) {
        let c = self.mode(mode);
        let blocks = lanes.target / mode.symbols_per_block();
        c.chunks += 1;
        c.blocks += blocks as u64;
        for i in 0..blocks {
            let (_, x) = format::block_references(mode, lanes, i);
            c.index_refs += (x != 0) as u64;
            c.index_refs_before += (x > i) as u64;
        }
        for_each_root(mode, lanes, |root| match root.half {
            Half::Endpoints => c.endpoint_roots[root.entry] += 1,
            Half::Indices => c.index_roots[root.entry] += 1,
        });
        for [e, x] in tree_roots(mode, lanes) {
            if let Some(k) = e {
                c.endpoint_trees[k] += 1;
            }
            if let (Some(k), false) = (x, c.index_trees.is_empty()) {
                c.index_trees[k] += 1;
            }
        }
        if mode == Mode::Bc7 {
            let l15 = lanes.lane(15);
            for i in 0..blocks {
                c.controls[bc7::control_code(l15[2 * i], l15[2 * i + 1])] += 1;
            }
        }
        c.table_free += reference_rules(mode, lanes, &mut c.references);
        if let Some(a) = &mut c.anchors {
            a.add(lanes);
        }
        if let Some(o) = &mut c.conventions {
            o.add(mode, lanes);
        }
        if let Some(s) = &mut c.spare {
            s.add(lanes);
        }
        if let Some(f) = &mut c.flat {
            f.add(lanes, half);
        }
    }
}

/// Calls `root` for each block that starts from a table entry, through the
/// crate's own rebuild with empty tables (no table value is read).
pub(crate) fn for_each_root(mode: Mode, lanes: &LaneOutput, root: impl FnMut(format::Root)) {
    match mode {
        Mode::Bc1 => {
            let window = Window {
                slots: [[0; 6]; WINDOW_SLOTS],
                fitted: [false; WINDOW_SLOTS],
            };
            let quads = QuadTable::from_codes([[0; 4]; 256]);
            bc1::assemble_with(lanes, &window, &quads, root);
        }
        Mode::Bc7 => {
            bc7::assemble_with(lanes, &bc7::Tables::empty(), root);
        }
        _ => {
            let layout = bcn::Layout::of(mode).expect("BC3, BC4 or BC5");
            bcn::assemble_with(lanes, &bcn::Tables::empty(layout), root);
        }
    }
}

/// Per block, the table entry its endpoints, then its indices, descend
/// from: a BC1 window slot or a dictionary entry; None when the chain ends
/// at the zero reference. BC1's index references before the chunk name no
/// entry (BC1 has no index table) and give None.
pub fn tree_roots(mode: Mode, lanes: &LaneOutput) -> Vec<[Option<usize>; 2]> {
    let blocks = lanes.target / mode.symbols_per_block();
    let mut roots: Vec<[Option<usize>; 2]> = Vec::with_capacity(blocks);
    for i in 0..blocks {
        let (e, x) = format::block_references(mode, lanes, i);
        let root = |r: usize, half: usize| match format::source(i, r) {
            Source::Zero => None,
            Source::Block(j) => roots[j][half],
            Source::Dictionary(_) if mode == Mode::Bc1 && half == 1 => None,
            Source::Dictionary(_) if mode == Mode::Bc1 => {
                Some((i as isize - r as isize).rem_euclid(WINDOW_SLOTS as isize) as usize)
            }
            Source::Dictionary(k) => Some(k),
        };
        let pair = [root(e, 0), root(x, 1)];
        roots.push(pair);
    }
    roots
}

/// Where one endpoint field's residual is: its lane, which of the block's
/// symbols in that lane (0 = the only one or E, 1 = O), and its width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    pub lane: usize,
    pub symbol: usize,
    pub bits: u32,
}

const fn field(lane: usize, symbol: usize, bits: u32) -> Field {
    Field { lane, symbol, bits }
}

const BC1_FIELDS: [Field; 6] = [
    field(2, 0, ENDPOINT_WIDTHS[0]),
    field(3, 0, ENDPOINT_WIDTHS[1]),
    field(4, 0, ENDPOINT_WIDTHS[2]),
    field(5, 0, ENDPOINT_WIDTHS[3]),
    field(6, 0, ENDPOINT_WIDTHS[4]),
    field(7, 0, ENDPOINT_WIDTHS[5]),
];
/// Field `k` of a BCn layout: its lane and symbol here, its width from the
/// crate's layout.
const fn bcn_field(layout: bcn::Layout, k: usize, lane: usize, symbol: usize) -> Field {
    field(lane, symbol, layout.ep_bits[k] as u32)
}

const BC4_FIELDS: [Field; 2] = [bcn_field(bcn::BC4, 0, 2, 0), bcn_field(bcn::BC4, 1, 3, 0)];
const BC5_FIELDS: [Field; 4] = [
    bcn_field(bcn::BC5, 0, 2, 0),
    bcn_field(bcn::BC5, 1, 2, 1),
    bcn_field(bcn::BC5, 2, 3, 0),
    bcn_field(bcn::BC5, 3, 3, 1),
];
/// Alpha e0 e1, then R0 G0 B0 (E of lanes 7-9) and R1 G1 B1 (their O).
const BC3_FIELDS: [Field; 8] = [
    bcn_field(bcn::BC3, 0, 2, 0),
    bcn_field(bcn::BC3, 1, 2, 1),
    bcn_field(bcn::BC3, 2, 7, 0),
    bcn_field(bcn::BC3, 3, 8, 0),
    bcn_field(bcn::BC3, 4, 9, 0),
    bcn_field(bcn::BC3, 5, 7, 1),
    bcn_field(bcn::BC3, 6, 8, 1),
    bcn_field(bcn::BC3, 7, 9, 1),
];

/// The endpoint fields of a block state, in the crate's state order
/// (`bcn::State::ep`, BC1's R0 G0 B0 R1 G1 B1). Empty for BC7, whose
/// widths depend on the block's control.
pub fn endpoint_fields(mode: Mode) -> &'static [Field] {
    match mode {
        Mode::Bc1 => &BC1_FIELDS,
        Mode::Bc3 => &BC3_FIELDS,
        Mode::Bc4 => &BC4_FIELDS,
        Mode::Bc5 => &BC5_FIELDS,
        Mode::Bc6h | Mode::Bc7 => &[],
    }
}

/// Bits a symbol costs under each rANS model, indexed by model then symbol.
struct Prices {
    bits: Vec<[f64; MAX_SYMBOLS]>,
}

impl Prices {
    fn new() -> Prices {
        let bits = (0..9u8)
            .flat_map(|eab| (0..16u8).map(move |q| (eab, q)))
            .map(|(eab, q)| {
                let m = rans::model(eab, q);
                let mut row = [f64::INFINITY; MAX_SYMBOLS];
                for (sym, cost) in row.iter_mut().enumerate().take(1 << (eab + 1)) {
                    let (freq, _) = m.forward(sym as u16);
                    if freq != 0 {
                        *cost = PROBABILITY_BITS - (freq as f64).log2();
                    }
                }
                row
            })
            .collect();
        Prices { bits }
    }

    /// The row of the model that coded symbol `at` of `lane`, if recorded.
    fn row(&self, lanes: &LaneOutput, lane: usize, at: usize) -> Option<&[f64; MAX_SYMBOLS]> {
        let m = lanes.model_of(lane, at)?;
        Some(&self.bits[m.eab as usize * 16 + m.q as usize])
    }
}

/// The models one block's reference and endpoint symbols were coded with.
struct BlockPrices<'a> {
    reference: [&'a [f64; MAX_SYMBOLS]; 2],
    fields: [&'a [f64; MAX_SYMBOLS]; MAX_FIELDS],
}

impl BlockPrices<'_> {
    /// How each of [`RULES`] ranks coding block `i`'s endpoints from `pred`
    /// through endpoint reference `e`.
    fn costs(
        &self,
        mode: Mode,
        e: usize,
        x: usize,
        pred: &[u8],
        state: &[u8],
    ) -> [f64; RULE_COUNT] {
        let (d, _) = format::reference_codes(e, x);
        let (mut bits, mut symbols) = if mode.symbols_per_block() == 1 {
            (self.reference[0][d as usize], d as u32)
        } else {
            let (even, odd) = format::deinterleave(d);
            let bits = self.reference[0][even as usize] + self.reference[1][odd as usize];
            (bits, (even + odd) as u32)
        };
        let (mut zigzags, mut abs, mut nonzero, mut max) = (0u32, 0u32, 0u32, 0u32);
        for (k, f) in endpoint_fields(mode).iter().enumerate() {
            let code = format::residual_code(pred[k], state[k], f.bits);
            bits += self.fields[k][code as usize];
            symbols += code as u32;
            zigzags += code as u32;
            let r = format::unzigzag(code).unsigned_abs();
            abs += r;
            nonzero += (r != 0) as u32;
            max = max.max(r);
        }
        let (copy, block_copy) = match (nonzero, e) {
            (0, 0) => (0.0, (MAX_REFERENCE + 1) as f64),
            (0, _) => (e as f64, e as f64),
            _ => (f64::INFINITY, f64::INFINITY),
        };
        [
            bits,
            symbols as f64,
            zigzags as f64,
            abs as f64,
            nonzero as f64,
            max as f64,
            copy,
            block_copy,
        ]
    }
}

/// Counts the blocks whose endpoints follow from the chunk alone and tests
/// the reference rules on them: their chosen endpoint reference against
/// every other reference that is zero or a block with known endpoints.
fn reference_rules(mode: Mode, lanes: &LaneOutput, out: &mut References) -> u64 {
    thread_local! {
        static PRICES: Prices = Prices::new();
    }
    PRICES.with(|prices| reference_rules_with(mode, lanes, prices, out))
}

fn reference_rules_with(
    mode: Mode,
    lanes: &LaneOutput,
    prices: &Prices,
    out: &mut References,
) -> u64 {
    let states = endpoint_states(mode, lanes);
    let free = states.iter().flatten().count() as u64;
    if endpoint_fields(mode).is_empty() {
        return free;
    }
    for (i, state) in states.iter().enumerate() {
        let Some(state) = state else {
            continue;
        };
        let Some(block) = block_prices(mode, lanes, prices, i) else {
            continue;
        };
        let (e, x) = format::block_references(mode, lanes, i);
        let pred = known(i, e, &states).expect("a known state has a known reference");
        let chosen = block.costs(mode, e, x, &pred, state);
        out.chosen[e] += 1;
        out.exact += (chosen[NONZERO] == 0.0) as u64;
        let mut best = [f64::INFINITY; RULE_COUNT];
        let mut best_at = [0usize; RULE_COUNT];
        let mut tie = [false; RULE_COUNT];
        // A tie nearer than the chosen reference: zero first, or zero last.
        let (mut nearer, mut nearer_block) = ([false; RULE_COUNT], [false; RULE_COUNT]);
        let last = i.min(MAX_REFERENCE);
        let mut w = 0;
        for a in 0..=last {
            if let Some(alt) = known(i, a, &states).filter(|_| a != e) {
                let costs = block.costs(mode, a, x, &alt, state);
                for r in 0..RULE_COUNT {
                    if costs[r] < best[r] - SAME_COST {
                        (best[r], best_at[r]) = (costs[r], a);
                    }
                    // `==` also ties two references a rule cannot rank (both infinite).
                    if costs[r] == chosen[r] || (costs[r] - chosen[r]).abs() <= SAME_COST {
                        tie[r] = true;
                        nearer[r] |= a < e;
                        nearer_block[r] |= a != 0 && (e == 0 || a < e);
                    }
                }
            }
            // Close the windows that end here; past the last reference,
            // every wider window holds the same references.
            while w < WINDOWS.len() && (WINDOWS[w] == a || (a == last && WINDOWS[w] > a)) {
                if e <= WINDOWS[w] {
                    for (r, rule) in out.rules.iter_mut().enumerate() {
                        rule.windows[w].add(chosen[r], best[r], tie[r]);
                    }
                }
                w += 1;
            }
        }
        for (r, rule) in out.rules.iter_mut().enumerate() {
            if rule.all.add(chosen[r], best[r], tie[r]) {
                rule.better_at[best_at[r]] += 1;
            } else if tie[r] {
                rule.nearest_ties += !nearer[r] as u64;
                rule.nearest_block_ties += !nearer_block[r] as u64;
            }
        }
    }
    free
}

/// A block's endpoint fields, in [`endpoint_fields`] order.
pub type Endpoints = [u8; MAX_FIELDS];

/// Each block's endpoints, None when a table entry is on its reference
/// chain. BC7's are all zero: its fields need its control.
pub fn endpoint_states(mode: Mode, lanes: &LaneOutput) -> Vec<Option<Endpoints>> {
    let per = mode.symbols_per_block();
    let blocks = lanes.target / per;
    let fields = endpoint_fields(mode);
    let mut states = Vec::with_capacity(blocks);
    for i in 0..blocks {
        let (e, _) = format::block_references(mode, lanes, i);
        let state = known(i, e, &states).map(|pred| {
            let mut s = [0u8; MAX_FIELDS];
            for (k, f) in fields.iter().enumerate() {
                let sym = lanes.lane(f.lane)[per * i + f.symbol];
                let mask = ((1u16 << f.bits) - 1) as u8;
                s[k] = pred[k].wrapping_add(format::residual(sym, f.bits)) & mask;
            }
            s
        });
        states.push(state);
    }
    states
}

/// The endpoints block `i`'s reference `r` names, if known: zero, or an
/// earlier block's entry in `states`.
fn known(i: usize, r: usize, states: &[Option<Endpoints>]) -> Option<Endpoints> {
    match format::source(i, r) {
        Source::Zero => Some([0; MAX_FIELDS]),
        Source::Block(j) => states[j],
        Source::Dictionary(_) => None,
    }
}

/// The price rows of block `i`'s lane-0 symbols and endpoint fields, or
/// None when the decode recorded no models.
fn block_prices<'a>(
    mode: Mode,
    lanes: &LaneOutput,
    prices: &'a Prices,
    i: usize,
) -> Option<BlockPrices<'a>> {
    let per = mode.symbols_per_block();
    let first = prices.row(lanes, 0, per * i)?;
    let reference = [first, prices.row(lanes, 0, per * i + per - 1)?];
    let mut fields = [first; MAX_FIELDS];
    for (k, f) in endpoint_fields(mode).iter().enumerate() {
        fields[k] = prices.row(lanes, f.lane, per * i + f.symbol)?;
    }
    Some(BlockPrices { reference, fields })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use anaconda_bcpack::encode::{self, Fragment, Rng};

    /// Lanes built by hand: no decode, so no recorded models.
    pub fn hand_lanes(mode: Mode, blocks: usize) -> LaneOutput {
        let lanes = mode.alphabet_bits().len();
        let target = blocks * mode.symbols_per_block();
        LaneOutput {
            lanes,
            target,
            symbols: vec![0; lanes * target],
            consumed: 0,
            cycles: 0,
            stats: vec![],
        }
    }

    pub fn set(l: &mut LaneOutput, lane: usize, at: usize, sym: u16) {
        let t = l.target;
        l.symbols[lane * t + at] = sym;
    }

    /// Sets block `i`'s references, as one symbol or as E and O.
    pub fn set_refs(l: &mut LaneOutput, mode: Mode, i: usize, e: usize, x: usize) {
        let (d, x) = format::reference_codes(e, x);
        for (lane, byte) in [(0, d), (1, x)] {
            if mode.symbols_per_block() == 1 {
                set(l, lane, i, byte as u16);
            } else {
                let (even, odd) = format::deinterleave(byte);
                set(l, lane, 2 * i, even);
                set(l, lane, 2 * i + 1, odd);
            }
        }
    }

    /// Hand-built lanes as a real stream: one fragment per lane, model 0.
    pub fn stream(mode: Mode, hand: &LaneOutput) -> Vec<u8> {
        let frags: Vec<Vec<Fragment>> = (0..hand.lanes)
            .map(|lane| {
                vec![Fragment {
                    symbols: hand.lane(lane).to_vec(),
                    q: 0,
                    z: 0,
                }]
            })
            .collect();
        encode::encode_lanes(mode.alphabet_bits(), &frags).unwrap()
    }

    /// Hand-built lanes encoded and decoded, so they carry their models.
    fn encoded(mode: Mode, hand: &LaneOutput) -> LaneOutput {
        let stream = stream(mode, hand);
        let blocks = hand.target / mode.symbols_per_block();
        let out = mode.decode_symbols(&stream, blocks).unwrap();
        assert_eq!(out.symbols, hand.symbols);
        out
    }

    #[test]
    fn endpoint_fields_match_the_crate_rebuild() {
        let mut rng = Rng(5);
        for mode in [Mode::Bc3, Mode::Bc4, Mode::Bc5] {
            let layout = bcn::Layout::of(mode).unwrap();
            let fields = endpoint_fields(mode);
            assert_eq!(fields.len(), layout.endpoints());
            let mut l = hand_lanes(mode, 4);
            for (lane, &ab) in mode.alphabet_bits().iter().enumerate().skip(2) {
                for at in 0..l.target {
                    set(&mut l, lane, at, rng.below(1 << (ab + 1)) as u16);
                }
            }
            let empty = bcn::Tables::empty(layout);
            for i in 0..4 {
                let mut unk = bcn::Unknown::default();
                let (_, _, st) = bcn::record(layout, &l, i, &empty, &mut unk);
                for (k, f) in fields.iter().enumerate() {
                    assert_eq!(f.bits, layout.ep_bits[k] as u32);
                    let sym = l.lane(f.lane)[mode.symbols_per_block() * i + f.symbol];
                    assert_eq!(
                        st.ep[k],
                        format::residual(sym, f.bits),
                        "{mode:?} field {k}"
                    );
                }
            }
        }
        // BC1: with every reference zero, a block's endpoints are its residuals.
        let mut l = hand_lanes(Mode::Bc1, 4);
        for (lane, &ab) in Mode::Bc1.alphabet_bits().iter().enumerate().skip(2) {
            for at in 0..4 {
                set(&mut l, lane, at, rng.below(1 << (ab + 1)) as u16);
            }
        }
        let window = Window {
            slots: [[0; 6]; WINDOW_SLOTS],
            fitted: [false; WINDOW_SLOTS],
        };
        let out = bc1::assemble(&l, &window, &QuadTable::from_codes([[0; 4]; 256]));
        for i in 0..4 {
            let ep = bcn::unpack_colour(&out.blocks[8 * i..]);
            for (k, f) in BC1_FIELDS.iter().enumerate() {
                assert_eq!(ep[k], format::residual(l.lane(f.lane)[i], f.bits));
            }
        }
    }

    #[test]
    fn roots_and_index_references_are_counted() {
        let mut census = Census::default();
        // BC5 block 1: endpoints from entry 0, indices from entry 3.
        let mut l = hand_lanes(Mode::Bc5, 3);
        set_refs(&mut l, Mode::Bc5, 1, 2, 5);
        // Block 2: indices from block 0, inside the chunk.
        set_refs(&mut l, Mode::Bc5, 2, 0, 2);
        census.add(Mode::Bc5, &l, 0);
        let c = &census.modes[&Mode::Bc5];
        assert_eq!((c.chunks, c.blocks), (1, 3));
        assert_eq!((c.index_refs, c.index_refs_before), (2, 1));
        assert_eq!(c.endpoint_roots.iter().sum::<u64>(), 1);
        assert_eq!(c.endpoint_roots[0], 1);
        assert_eq!(c.index_roots.iter().sum::<u64>(), 1);
        assert_eq!(c.index_roots[3], 1);
        assert!(c.controls.is_empty());
        assert_eq!(c.table_free, 2, "block 1's endpoints start from the table");

        // BC1 block 2: d = 255 reaches past block 0, to window slot 3.
        let mut l = hand_lanes(Mode::Bc1, 3);
        set(&mut l, 0, 2, 1);
        census.add(Mode::Bc1, &l, 0);
        let c = &census.modes[&Mode::Bc1];
        assert_eq!(c.endpoint_roots.len(), WINDOW_SLOTS);
        assert_eq!(c.endpoint_roots[3], 1);
        assert!(c.index_roots.is_empty());

        // BC7: roots and control codes need no control table.
        let mut l = hand_lanes(Mode::Bc7, 2);
        set_refs(&mut l, Mode::Bc7, 1, 2, 0);
        set(&mut l, 15, 2, 9);
        set(&mut l, 15, 3, 4);
        census.add(Mode::Bc7, &l, 0);
        let c = &census.modes[&Mode::Bc7];
        assert_eq!(c.endpoint_roots[0], 1);
        assert_eq!(c.controls[0], 1);
        assert_eq!(c.controls[bc7::control_code(9, 4)], 1);
        assert_eq!(c.references, References::new(), "BC7 is not ranked");
        census.add_failure(Mode::Bc7);
        assert_eq!(census.modes[&Mode::Bc7].failed_chunks, 1);
    }

    #[test]
    fn trees_follow_copies_to_their_entry() {
        // BC5 block 1 starts from entry 0 (endpoints) and entry 3 (indices);
        // block 2 copies both halves of block 1, block 3 its endpoints only.
        let mut l = hand_lanes(Mode::Bc5, 4);
        set_refs(&mut l, Mode::Bc5, 1, 2, 5);
        set_refs(&mut l, Mode::Bc5, 2, 1, 1);
        set_refs(&mut l, Mode::Bc5, 3, 1, 0);
        let expected = [
            [None, None],
            [Some(0), Some(3)],
            [Some(0), Some(3)],
            [Some(0), None],
        ];
        assert_eq!(tree_roots(Mode::Bc5, &l), expected);
        let mut census = Census::default();
        census.add(Mode::Bc5, &l, 0);
        let c = &census.modes[&Mode::Bc5];
        assert_eq!((c.endpoint_trees[0], c.index_trees[3]), (3, 2));
        assert_eq!(c.endpoint_trees.iter().sum::<u64>(), 3);
        assert_eq!(c.index_trees.iter().sum::<u64>(), 2);

        // BC1 block 2: d = 255 reaches window slot 3, and its index
        // reference 5, before the chunk, names no table (BC1 has none).
        let mut l = hand_lanes(Mode::Bc1, 3);
        set_refs(&mut l, Mode::Bc1, 2, 255, 5);
        assert_eq!(tree_roots(Mode::Bc1, &l)[2], [Some(3), None]);
    }

    #[test]
    fn a_cheaper_known_reference_is_a_violation() {
        let mode = Mode::Bc4;
        let mut l = hand_lanes(mode, 3);
        let ends = |l: &mut LaneOutput, i: usize, a: i32, b: i32| {
            set(l, 2, i, format::zigzag(a));
            set(l, 3, i, format::zigzag(b));
        };
        // Block 0: endpoints 10, 20 from zero.
        ends(&mut l, 0, 10, 20);
        // Block 1: the same endpoints, from zero again, though block 0 was free.
        ends(&mut l, 1, 10, 20);
        // Block 2: the same endpoints again, from block 1 with zero residual.
        set_refs(&mut l, mode, 2, 1, 0);
        let l = encoded(mode, &l);
        let mut census = Census::default();
        census.add(mode, &l, 0);
        let c = &census.modes[&mode];
        assert_eq!(c.table_free, 3);
        let refs = &c.references;
        assert_eq!(refs.chosen[..2], [2, 1]);
        assert_eq!(refs.exact, 1);
        // Under the test stream's model the zero reference is the cheaper
        // one for block 2, so `bits` finds its violation there.
        let bits = &refs.rules[0];
        assert_eq!(
            bits.all,
            Cheapest {
                tested: 3,
                violations: 1,
                ties: 0
            }
        );
        assert_eq!(bits.better_at[0], 1);
        for (r, rule) in refs.rules.iter().enumerate().skip(1) {
            // Block 2's residuals tie with block 0's (2 back): rules that
            // see only residuals cannot tell them apart.
            let tie = (2..=5).contains(&r) as u64;
            let all = Cheapest {
                tested: 3,
                violations: 1,
                ties: tie,
            };
            assert_eq!(rule.all, all, "{}", RULES[r]);
            assert_eq!(rule.nearest_ties, tie, "{}", RULES[r]);
            assert_eq!(rule.nearest_block_ties, tie, "{}", RULES[r]);
            assert_eq!(rule.better_at[1], 1, "{}: block 1 had block 0", RULES[r]);
            assert_eq!(rule.windows[0], Cheapest { ties: 0, ..all }, "{}", RULES[r]);
            assert!(rule.windows[1..].iter().all(|w| *w == all), "{}", RULES[r]);
        }
    }

    #[test]
    fn blocks_on_a_table_chain_are_not_priced() {
        let mode = Mode::Bc4;
        let mut l = hand_lanes(mode, 3);
        // Block 1 starts from dictionary entry 0; block 2 from block 1.
        set_refs(&mut l, mode, 1, 2, 0);
        set_refs(&mut l, mode, 2, 1, 0);
        let l = encoded(mode, &l);
        let mut census = Census::default();
        census.add(mode, &l, 0);
        let c = &census.modes[&mode];
        assert_eq!(c.table_free, 1);
        assert_eq!(c.references.rules[0].all.tested, 1);
        assert_eq!(c.endpoint_roots[0], 1);
    }

    /// Runs the rules on a BC4 chunk whose blocks have these endpoints and
    /// endpoint references.
    fn rules_of(blocks: &[([i32; 2], usize)]) -> References {
        let mode = Mode::Bc4;
        let mut l = hand_lanes(mode, blocks.len());
        let mut states: Vec<[i32; 2]> = Vec::new();
        for (i, &(ep, e)) in blocks.iter().enumerate() {
            let pred = if e == 0 { [0, 0] } else { states[i - e] };
            set_refs(&mut l, mode, i, e, 0);
            set(&mut l, 2, i, format::zigzag(ep[0] - pred[0]));
            set(&mut l, 3, i, format::zigzag(ep[1] - pred[1]));
            states.push(ep);
        }
        let mut census = Census::default();
        census.add(mode, &encoded(mode, &l), 0);
        census.modes[&mode].references.clone()
    }

    fn rule<'a>(refs: &'a References, name: &str) -> &'a RuleTest {
        &refs.rules[RULES.iter().position(|r| *r == name).unwrap()]
    }

    #[test]
    fn the_zero_reference_ranks_first_or_last() {
        // Three zero blocks, each a copy: of zero, of block 0, of block 0
        // again (2 back) although block 1 is nearer.
        let refs = rules_of(&[([0, 0], 0), ([0, 0], 1), ([0, 0], 2)]);
        let zero_first = rule(&refs, "nearest_exact_copy");
        assert_eq!(
            zero_first.all,
            Cheapest {
                tested: 3,
                violations: 2,
                ties: 0
            }
        );
        assert_eq!(zero_first.better_at[0], 2);
        let zero_last = rule(&refs, "nearest_block_copy");
        assert_eq!(
            zero_last.all,
            Cheapest {
                tested: 3,
                violations: 1,
                ties: 0
            }
        );
        assert_eq!(zero_last.better_at[1], 1);
        // The 1-block window leaves out block 2, whose reference is 2 back.
        assert_eq!(
            zero_last.windows[0],
            Cheapest {
                tested: 2,
                violations: 0,
                ties: 0
            }
        );
        assert_eq!(zero_last.windows[1], zero_last.all);
        // Residual rules tie everything: block 1 is the nearest of its ties
        // only when zero counts as farthest; block 2 never is.
        let abs = rule(&refs, "residual_abs_sum");
        assert_eq!(
            abs.all,
            Cheapest {
                tested: 3,
                violations: 0,
                ties: 2
            }
        );
        assert_eq!((abs.nearest_ties, abs.nearest_block_ties), (0, 1));
    }

    #[test]
    fn references_no_rule_can_rank_tie() {
        // Block 1 is not a copy of zero or of block 0.
        let refs = rules_of(&[([10, 20], 0), ([11, 20], 0)]);
        let copy = rule(&refs, "nearest_exact_copy");
        assert_eq!(
            copy.all,
            Cheapest {
                tested: 2,
                violations: 0,
                ties: 1
            }
        );
        assert_eq!(copy.nearest_ties, 1);
    }

    #[test]
    fn costs_follow_the_rules() {
        let p = Prices::new();
        let row = &p.bits[8 * 16];
        let block = BlockPrices {
            reference: [row; 2],
            fields: [row; MAX_FIELDS],
        };
        // BC4, reference 2 (one lane-0 symbol, zigzag 4); residuals +3, -5.
        let c = block.costs(Mode::Bc4, 2, 0, &[10, 20], &[13, 15]);
        assert_eq!(
            c[1..],
            [
                4.0 + 15.0,
                15.0,
                8.0,
                2.0,
                5.0,
                f64::INFINITY,
                f64::INFINITY
            ]
        );
        // BC5 splits the reference symbol into E and O: 4 is E 2, O 0.
        let c = block.costs(Mode::Bc5, 2, 0, &[1, 2, 3, 4], &[1, 2, 3, 4]);
        assert_eq!(c[1..], [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0]);
        let c = block.costs(Mode::Bc5, 0, 0, &[0; 4], &[0; 4]);
        assert_eq!(c[6..], [0.0, 256.0]);
    }

    #[test]
    fn prices_follow_the_models() {
        let p = Prices::new();
        let m = rans::model(3, 7);
        let row = &p.bits[3 * 16 + 7];
        let (f, _) = m.forward(5);
        assert_eq!(row[5], PROBABILITY_BITS - (f as f64).log2());
        assert!(row[16].is_infinite(), "past a 4-bit alphabet");
    }
}
