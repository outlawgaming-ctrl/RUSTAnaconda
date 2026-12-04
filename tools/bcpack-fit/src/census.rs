//! The census of the clean BCPack tables plan (step 2): what the player's
//! chunks offer a clean-room fit of the format's tables, before any value is
//! fitted.
//!
//! It reads each chunk's lanes and references only. Every table it hands to
//! the crate is empty, so nothing it counts depends on the tables that are
//! to be replaced.
//!
//! Per mode it counts:
//!
//! * the blocks whose index reference (lane 1) is not zero, and those that
//!   reach before the chunk: the index half of a dictionary is only needed
//!   if some do;
//! * the blocks that start from each table entry (a BC1 window slot or a
//!   dictionary entry), per half: the observations a fit of that entry has;
//! * BC7: the blocks per control code;
//! * the "cheapest reference" test (oracle O3) on table-free endpoint halves:
//!   whether some other reference the encoder could have used, known from
//!   the chunk alone, would have cost fewer bits than the one it chose.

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

/// The "cheapest reference" test (oracle O3) on table-free endpoint halves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cheapest {
    /// Blocks whose chosen reference and every other known reference were priced.
    pub tested: u64,
    /// Blocks where another known reference costs fewer bits than the chosen one.
    pub violations: u64,
    /// Blocks where no known reference is cheaper but another costs the same.
    pub ties: u64,
}

impl std::ops::AddAssign for Cheapest {
    fn add_assign(&mut self, o: Cheapest) {
        self.tested += o.tested;
        self.violations += o.violations;
        self.ties += o.ties;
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
    /// BC7: blocks per control code; empty for the other modes.
    pub controls: Vec<u64>,
    /// Blocks whose endpoints follow from the chunk alone: no table entry on
    /// their reference chain.
    pub table_free: u64,
    /// O3 on those blocks (not BC7, whose field widths need its controls).
    pub cheapest: Cheapest,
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
            controls: vec![0; if mode == Mode::Bc7 { CONTROL_CODES } else { 0 }],
            table_free: 0,
            cheapest: Cheapest::default(),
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

    /// Counts one chunk's decoded lanes. `mode` must be one of [`MODES`].
    pub fn add(&mut self, mode: Mode, lanes: &LaneOutput) {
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
        if mode == Mode::Bc7 {
            let l15 = lanes.lane(15);
            for i in 0..blocks {
                c.controls[bc7::control_code(l15[2 * i], l15[2 * i + 1])] += 1;
            }
        }
        let (free, cheapest) = cheapest_references(mode, lanes);
        c.table_free += free;
        c.cheapest += cheapest;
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
    /// Bits of block `i`'s reference symbols and endpoint residuals if its
    /// endpoints came from `pred` through endpoint reference `e`.
    fn cost(&self, mode: Mode, e: usize, x: usize, pred: &[u8], state: &[u8]) -> f64 {
        let (d, _) = format::reference_codes(e, x);
        let mut bits = if mode.symbols_per_block() == 1 {
            self.reference[0][d as usize]
        } else {
            let (even, odd) = format::deinterleave(d);
            self.reference[0][even as usize] + self.reference[1][odd as usize]
        };
        for (k, f) in endpoint_fields(mode).iter().enumerate() {
            bits += self.fields[k][format::residual_code(pred[k], state[k], f.bits) as usize];
        }
        bits
    }
}

/// Counts the blocks whose endpoints follow from the chunk alone and runs
/// O3 on them: their chosen endpoint reference against every other
/// reference that is zero or a block with known endpoints.
fn cheapest_references(mode: Mode, lanes: &LaneOutput) -> (u64, Cheapest) {
    thread_local! {
        static PRICES: Prices = Prices::new();
    }
    PRICES.with(|prices| cheapest_with(mode, lanes, prices))
}

fn cheapest_with(mode: Mode, lanes: &LaneOutput, prices: &Prices) -> (u64, Cheapest) {
    let states = endpoint_states(mode, lanes);
    let free = states.iter().flatten().count() as u64;
    let mut out = Cheapest::default();
    if endpoint_fields(mode).is_empty() {
        return (free, out);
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
        let chosen = block.cost(mode, e, x, &pred, state);
        let (mut cheaper, mut tie) = (false, false);
        for alt in (0..=i.min(MAX_REFERENCE)).filter(|&a| a != e) {
            let Some(alt_pred) = known(i, alt, &states) else {
                continue;
            };
            let cost = block.cost(mode, alt, x, &alt_pred, state);
            if cost < chosen - SAME_COST {
                cheaper = true;
                break;
            }
            tie |= (cost - chosen).abs() <= SAME_COST;
        }
        out.tested += 1;
        out.violations += cheaper as u64;
        out.ties += (tie && !cheaper) as u64;
    }
    (free, out)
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
        census.add(Mode::Bc5, &l);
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
        census.add(Mode::Bc1, &l);
        let c = &census.modes[&Mode::Bc1];
        assert_eq!(c.endpoint_roots.len(), WINDOW_SLOTS);
        assert_eq!(c.endpoint_roots[3], 1);
        assert!(c.index_roots.is_empty());

        // BC7: roots and control codes need no control table.
        let mut l = hand_lanes(Mode::Bc7, 2);
        set_refs(&mut l, Mode::Bc7, 1, 2, 0);
        set(&mut l, 15, 2, 9);
        set(&mut l, 15, 3, 4);
        census.add(Mode::Bc7, &l);
        let c = &census.modes[&Mode::Bc7];
        assert_eq!(c.endpoint_roots[0], 1);
        assert_eq!(c.controls[0], 1);
        assert_eq!(c.controls[bc7::control_code(9, 4)], 1);
        assert_eq!(c.cheapest, Cheapest::default(), "BC7 is not priced");
        census.add_failure(Mode::Bc7);
        assert_eq!(census.modes[&Mode::Bc7].failed_chunks, 1);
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
        census.add(mode, &l);
        let c = &census.modes[&mode];
        assert_eq!(c.table_free, 3);
        assert_eq!(
            c.cheapest,
            Cheapest {
                tested: 3,
                violations: 1,
                ties: 0
            }
        );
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
        census.add(mode, &l);
        let c = &census.modes[&mode];
        assert_eq!(c.table_free, 1);
        assert_eq!(c.cheapest.tested, 1);
        assert_eq!(c.endpoint_roots[0], 1);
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
