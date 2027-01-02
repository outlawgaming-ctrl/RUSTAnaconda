//! One instruction as HLSL.
//!
//! Each kind of instruction is lowered the way `anaconda-wave` runs it,
//! through the rules that crate shares: what an operand names
//! ([`Source`], [`Register`], [`LaneSource`]), the opcode tables, and the
//! lane an operation reads. The code first computes from the state before
//! the instruction, then writes, so no lane sees another lane's result of
//! the same instruction.
//!
//! What the interpreter refuses whatever a wave holds is asked of it
//! ([`Wave64::refusal`]) rather than decided again here; the refusals
//! that depend on a wave's values are tested by the shader. A float
//! opcode's are the list the interpreter gives ([`float::Op::stops`]),
//! which the prelude's function of the opcode's name reports by number.
//!
//! A lowering for a wave launched with only some lanes (the draw form,
//! docs/shader-draw-form.md) is the same lowering with shorter lane loops,
//! and with that wave's two refusals as `anaconda-wave` gives them, before
//! any other. A pixel's wave of one lane ([`Emitter::pixel_quads`]) may
//! widen EXEC to its lane's quad: its lane bodies read the launched lanes
//! only (`lane_exec()`), and what a helper lane would hand on stops by
//! name after those two (docs/shader-draw-form.md §11.2). A pixel's wave of
//! its whole quad (§11.7) holds the helpers as lanes of its own: nothing
//! but an image or a buffer write stops for them, a move inside the quad runs
//! (`anaconda_wave::launch::stays_in_quad`), and an image sample's footprint
//! is the difference of the quad's own coordinates. Each of the quad's
//! pixels runs the whole wave, so each writes its own lane's texels and
//! dwords alone (`QUAD_STORES`).
//!
//! A vertex program lowered with a fetch ([`Emitter::fetching`], design
//! vertex-fetch.md F5, vertex fetch 6b) has its `s_swappc_b64` at dword 0
//! lowered as the interpreter runs it with a `Fetch`: a generated
//! `fetch()` reads each lane's inputs from the launch block's vertex
//! buffers and writes them, then the call's link goes to its pair, and the
//! wave goes on to dword 1. Every other call still stops with
//! [`NO_CALLEE`].

use crate::compute::{memory_merge, region_branches};
use crate::container::VERTEX_INDEX;
use crate::sample::{image_name, integers_name, narrowed_text, ImageFacts, DESCRIPTOR_NOT_TRACED};
use crate::state::{
    done_bit, launch_buffer, ExportFlags, ExportSlot, Layout, Slot, Status, Stop, ALLOC,
    ALLOC_SENT, BUFFER_STRIDE, BUFFER_VERTICES, EXEC, EXPORTS_DONE, M0, PRIM_MASK, SCC, VCC,
};
use crate::{Cost, COMPUTE_REGIONS_FIRST, FLOAT_SOURCES};
use anaconda_rdna::table::{Field, LiteralClass};
use anaconda_rdna::{decode_wave, Encoding, Instruction, Modifiers, Operand, Value, Wave};
use anaconda_wave::access::{vgpr, vgpr_pair, LanePair, LaneSource, Register, Source, DWORD_BITS};
use anaconda_wave::double;
use anaconda_wave::export::{Plan, REPEATED};
use anaconda_wave::fetch::{self, unorm8_table, Format, FETCH_RANGE, UNORM8_VALUES};
use anaconda_wave::float::{self, Basis};
use anaconda_wave::image::{
    ImageAccess, ImageGather, ImageOp, ImageSize, Shape, Texels, BASE_LEVEL, CHANNELS,
    CUBE_COORDINATE, DEPTH_COMPARE_FUNC, DEPTH_COMPARE_NEVER, DERIVATIVES, FORMAT as IMAGE_FORMAT,
    FORMAT_32_UINT, GATHER_NOT_GIVEN, GATHER_TEXELS, HEIGHT, IMG_2D, LAST_LEVEL, LEVEL_MOVED,
    MOST_BIAS, MOST_COORDINATES, MOST_LEVEL, NOT_GIVEN as IMAGE_NOT_GIVEN, OFFSET, SAMPLER_FORM,
    TEXTURE_FORM, TYPE, WIDTH_HI, WIDTH_LO,
};
use anaconda_wave::input::{
    interpolates, interpolation_op, Interpolated, Param, Read, NOT_THE_PRIM_MASK,
};
use anaconda_wave::jump::{
    link, link_destination, place, CALLS, CALL_PLACE, CALL_REGISTER, CODE_NOT_GIVEN, JUMP_REGISTER,
    READ_PLACE,
};
use anaconda_wave::lanes::{
    dpp16_source, one_destination, permute_refusal, swizzle_pattern, swizzle_source,
    DPP8_INACTIVE_SOURCE, PERMLANE_BOUND_CTRL, PERMLANE_FI, PERMLANE_WITH_FI, ROW_LANES,
};
use anaconda_wave::launch::{
    refusal_unlaunched, refusal_with_helpers, runs_lanes, HELPER_FIRST, HELPER_STORE,
    LANE_NOT_LAUNCHED, LOD_FROM_QUAD,
};
use anaconda_wave::lds::{self, Access, Word, BOTH_WORDS, PLACE_REFUSALS, WORD_BYTES};
use anaconda_wave::memory::{
    registers, GlobalLoad, LaneLoad, Number, ScalarBase, ScalarLoad, Typed, TypedFrom, ADD_TID,
    D16_VALUES, DESCRIPTOR, DWORD_BYTES, ELEMENT_STRADDLES, FORMAT, HALF_NAN, LOAD_POINTER,
    NOT_GIVEN, OOB_MODE, SCALAR_PAST_BOUND, SCALAR_UNALIGNED, SELECT, SELECTS_ONE, SELECT_BITS,
    SELECT_X, SOFFSET_RANGE, STORE_VALUE, STRADDLES, SWIZZLED, TYPED_FORMATS, UNALIGNED,
};
use anaconda_wave::mesh::SECOND_ALLOC;
use anaconda_wave::mix::{self, Part};
use anaconda_wave::scalar::{
    self, compare_constant, compared_constant, destination, immediate, is_64, set_mode, Condition,
    Control, Saved, ADD_CONSTANT, CLEAR_BIT, CLEAR_BIT_64, CONDITIONAL_MOVE, CONDITIONAL_MOVE_64,
    COUNTER_WAITS, EXTRACT_FIELD, EXTRACT_SIGNED_FIELD, FIELD_WIDTH, MOVE_CONSTANT,
    MULTIPLY_CONSTANT, PURE, SET_BIT, SET_BIT_64, SET_REGISTER, SIGNED_FIELD_END,
};
use anaconda_wave::sdwa::{self, SubDword, Unused};
use anaconda_wave::store::{
    Atomic, LaneWrite, WriteOp, ATOMIC_RETURN, SHARED_BARRIER, STORE_CHANNELS, STORE_SELECT,
};
use anaconda_wave::vector::{
    dpp16_ctrl, lanewise, rests_on_half_mode, split, Lanewise, INDEXED_DESTINATION, INDEXED_SOURCE,
    MASK_BIT_OF_DISABLED_LANE, MASK_SOURCE, PAST_THE_VGPRS, SWAP, WIDE_SHIFTS,
};
use anaconda_wave::{
    base_name, branch_target, Error, Refusal, Wave64, HALF_LANES, QUAD_LANES, VGPRS,
};
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::ops::Range;

/// EXEC, all of it.
const WHOLE_EXEC: &str = "pair(EXEC)";
/// The barrier a group's waves wait at (§12.4 step 35).
const BARRIER: &str = "s_barrier";
/// EXEC as a lane instruction of a pixel's wave sees it: its launched
/// lanes (prelude.hlsl).
const HELD_EXEC: &str = "lane_exec()";
/// Whether the lowest active lane is not a launched one: after
/// `outside_launched()`, a helper.
const FIRST_LANE_HELPER: &str = "nonzero(pair(EXEC)) && first_lane(pair(EXEC)) >= HELD";
/// A 64-bit zero, the value of a source an opcode does not have.
const ZERO: &str = "uint2(0u, 0u)";
/// Whether the wave rounds half floats and doubles toward zero.
const TOWARD_ZERO: &str = "ld(HALF_TOWARD_ZERO) != 0u";
/// What a lane pattern holds where a lane has no source.
pub(crate) const NO_LANE: u32 = u32::MAX;

/// Where `mem_place` (regions.hlsl) and `lane_place` (prelude_rest.hlsl)
/// put a written dword, as their y: no region gives it, the first region,
/// the second, out of range and not written, out of range and straddling
/// `num_records` bytes, or the third region (a compute program's only).
/// lib.rs defines each as the `PLACE_` constant of its name, and each
/// region's after the third from [`later_places`].
pub(crate) const PLACES: [(&str, usize); 6] = [
    ("PLACE_NOT_GIVEN", 0),
    ("PLACE_FIRST", 1),
    ("PLACE_SECOND", 2),
    ("PLACE_DROPPED", 3),
    ("PLACE_STRADDLES", 4),
    ("PLACE_THIRD", 5),
];

/// The places of [`PLACES`] that name a region, in region order.
const REGION_PLACES: [&str; 3] = ["PLACE_FIRST", "PLACE_SECOND", "PLACE_THIRD"];

/// The `PLACE_` constant a write to region `n` is given (`mem_place`,
/// regions.hlsl): [`REGION_PLACES`]' for the first three, then
/// `PLACE_REGIONn` ([`later_places`]).
pub(crate) fn region_place(n: usize) -> String {
    REGION_PLACES
        .get(n)
        .map_or_else(|| format!("PLACE_REGION{n}"), |place| place.to_string())
}

/// The buffer of region `n`: `memory`, then `memory1`, `memory2` and so on.
pub(crate) fn region_buffer(n: usize) -> String {
    match n {
        0 => "memory".to_string(),
        n => format!("memory{n}"),
    }
}

/// Each region's place after the third of the first `regions` a compute
/// program's waves are given, and its value, numbered on from [`PLACES`]:
/// none for a default entry (`crate::COMPUTE_REGIONS_FIRST`).
pub(crate) fn later_places(regions: usize) -> impl Iterator<Item = (String, usize)> {
    (REGION_PLACES.len()..regions)
        .map(|n| (region_place(n), PLACES.len() + n - REGION_PLACES.len()))
}

/// Each memory region a write may name, by its place and its buffer, in the
/// order `mem_place` (regions.hlsl) gives them: the first `regions` of a
/// compute program's (`compute::written_memory`), and of a draw's entry that
/// `stores` the one it may write (`mesh::stored_memory`).
pub(crate) fn written_regions(regions: usize, stores: bool) -> Vec<(String, String)> {
    match stores {
        true => vec![(region_place(0), "stores_to".to_string())],
        false => (0..regions)
            .map(|n| (region_place(n), region_buffer(n)))
            .collect(),
    }
}

/// The refusals an indexed lane load's descriptor brings, numbered from 1
/// in this order: `indexed_refusal` (prelude.hlsl) returns these numbers
/// as the `REFUSED_` constants lib.rs defines from this list.
pub(crate) const INDEXED_REFUSALS: [Refusal; 4] = [DESCRIPTOR, SWIZZLED, ADD_TID, OOB_MODE];

/// The refusals of one lane of a typed load or store, numbered from 1 in
/// this order: `typed_lane` (typed.hlsl) and `typed_store` (store.hlsl)
/// return these numbers as the named constants [`typed_constants`]
/// defines. A load gives the first [`TYPED_LOAD_REFUSALS`]; a store all
/// but the half-float NaN and the select of 1, and lists all seven so
/// that the numbers match.
const TYPED_LANE_REFUSALS: [(Refusal, &str); 7] = [
    (UNALIGNED, "TYPED_UNALIGNED"),
    (NOT_GIVEN, "TYPED_NOT_GIVEN"),
    (HALF_NAN, "TYPED_HALF_NAN"),
    (SELECTS_ONE, "TYPED_SELECTS_ONE"),
    (ELEMENT_STRADDLES, "TYPED_STRADDLES"),
    (SOFFSET_RANGE, "TYPED_SOFFSET"),
    (STORE_VALUE, "TYPED_VALUE"),
];
/// How many of [`TYPED_LANE_REFUSALS`] a typed load gives.
const TYPED_LOAD_REFUSALS: usize = 5;
/// The helpers of every typed load and store, added to a program's tables
/// once, after the constants they read ([`typed_constants`]).
const TYPED: &str = include_str!("typed.hlsl");
/// A typed store's helpers, added once to the tables of a compute program with
/// writable memory or of a pixel that stores.
const TYPED_STORE: &str = include_str!("store.hlsl");
/// The helpers of the typed `d16` forms, added to a program's tables once.
const D16: &str = include_str!("d16.hlsl");
/// The arithmetic of doubles, added to a program's tables once.
const DOUBLE: &str = include_str!("double.hlsl");
/// A typed format's number formats, numbered from 1 in this order in its
/// facts ([`typed_facts`]).
const TYPED_NUMBERS: [(Number, &str); 7] = [
    (Number::Unorm, "TYPED_UNORM"),
    (Number::Snorm, "TYPED_SNORM"),
    (Number::Uint, "TYPED_UINT"),
    (Number::Sint, "TYPED_SINT"),
    (Number::Float, "TYPED_FLOAT"),
    (Number::Uscaled, "TYPED_USCALED"),
    (Number::Sscaled, "TYPED_SSCALED"),
];
/// A typed format's facts' fields: the log2 of its channel bytes in the
/// low bits (of a packed one's 4), then its channels, then its number, then
/// the bits of each channel, 32 at the most.
const TYPED_SIZE_LOG: u32 = 3;
const TYPED_CHANNELS_SHIFT: u32 = 2;
const TYPED_NUMBER_SHIFT: u32 = 5;
const TYPED_BITS_SHIFT: u32 = 8;
const TYPED_BITS_WIDTH: u32 = 6;
/// Entries of the facts table: every value of the 7-bit format field.
const TYPED_FACTS_ENTRIES: u32 = 1 << 7;

/// The facts typed.hlsl reads of typed format `typed`: never 0.
pub(crate) fn typed_facts(typed: Typed) -> u32 {
    let number = (1..)
        .zip(TYPED_NUMBERS)
        .find(|(_, (n, _))| *n == typed.number)
        .map_or(0, |(i, _)| i);
    let bits = typed
        .bits
        .iter()
        .rev()
        .fold(0, |all, bits| all << TYPED_BITS_WIDTH | u32::from(*bits));
    u32::from(typed.bytes).trailing_zeros()
        | u32::from(typed.channels) << TYPED_CHANNELS_SHIFT
        | number << TYPED_NUMBER_SHIFT
        | bits << TYPED_BITS_SHIFT
}

/// The constants typed.hlsl reads: the facts' fields, the
/// number formats, the lane codes, and `TYPED_FACTS`, each format
/// number's facts (0 for one not read).
pub(crate) fn typed_constants() -> String {
    let mut text = String::new();
    let fields = [
        ("TYPED_SIZE_LOG", TYPED_SIZE_LOG),
        ("TYPED_CHANNELS_SHIFT", TYPED_CHANNELS_SHIFT),
        ("TYPED_NUMBER_SHIFT", TYPED_NUMBER_SHIFT),
        ("TYPED_BITS_SHIFT", TYPED_BITS_SHIFT),
        ("TYPED_BITS_WIDTH", TYPED_BITS_WIDTH),
    ];
    let facts = |format| {
        let typed = TYPED_FORMATS.iter().find(|(n, _)| *n == format);
        typed.map_or(0, |(_, typed)| typed_facts(*typed))
    };
    let numbers = (1..).zip(TYPED_NUMBERS.map(|(_, name)| name));
    let codes = (1..).zip(TYPED_LANE_REFUSALS.map(|(_, name)| name));
    for (name, value) in fields
        .into_iter()
        .chain(numbers.chain(codes).map(|(n, name)| (name, n)))
    {
        text += &format!("static const uint {name} = {value}u;\n");
    }
    let facts: Vec<String> = (0..TYPED_FACTS_ENTRIES)
        .map(|format| format!("{}u", facts(format)))
        .collect();
    text += &format!(
        "static const uint TYPED_FACTS[{TYPED_FACTS_ENTRIES}] = {{ {} }};\n",
        facts.join(", ")
    );
    text
}

/// One instruction's HLSL in two parts: what it computes from the state
/// before it, then what it writes.
#[derive(Default)]
struct Body {
    compute: String,
    commit: String,
    /// The refusals the wave's values can bring, in the order the
    /// interpreter checks them. `compute` then has `refused`, sets it to
    /// the number of the first that applies (from 1), and nothing is
    /// written.
    refusals: Vec<Refusal>,
}

/// The HLSL a typed load or store builds a lane's place from
/// (`Emitter::typed_place`).
struct TypedPlace {
    /// The lane's index, or `0u` with no index VGPR.
    index: String,
    /// Whether the lane reads a record (`idxen`, or a descriptor of no
    /// raw shape), as an HLSL `bool`.
    indexed: String,
    /// The descriptor's refusal, from 1, or 0.
    descriptor: String,
    /// The refusals `descriptor` numbers.
    refusals: Vec<Refusal>,
    /// The format's facts, a `uint` given `word3`.
    facts: String,
    /// The lane's offset, or `0u` with no offset VGPR.
    offset: String,
}

/// The record a lane access names through the descriptor at SGPR `first`
/// (`anaconda_wave::memory::lane_buffer`): with `idxen` each lane's;
/// without it a raw shape's bytes, or record 0 of any other descriptor.
struct Record {
    /// The descriptor's first SGPR.
    first: usize,
    /// The lane's index, or `0u` with no index VGPR.
    index: String,
    /// Whether the instruction has `idxen`.
    indexed: bool,
}

impl Record {
    /// The HLSL of the descriptor's line, `base`: with `idxen` none (z 0),
    /// without it a raw shape's (`descriptor_base`) or none; and of its
    /// refusal (from 1, or 0).
    fn descriptor(&self) -> (String, String) {
        let first = self.first;
        let why = format!("indexed_refusal({first}u)");
        if self.indexed {
            return ("uint4 base = uint4(0u, 0u, 0u, 0u);\n".to_string(), why);
        }
        (
            format!("uint4 base = descriptor_base({first}u);\n"),
            format!("(base.z != 0u ? 0u : {why})"),
        )
    }

    /// The HLSL of one of prelude_rest.hlsl's `lane_` helpers, `helper`, of
    /// the dword at `at`: of `base` where that is a buffer, else of the
    /// record.
    fn of(&self, helper: &str, at: &str) -> String {
        format!("{helper}(base, {}u, {}, {at})", self.first, self.index)
    }
}

/// How a lane gets its source 0.
struct Fetch {
    /// Lines, run for each active lane, that declare `a`.
    lines: String,
    /// The lines also declare `have`: false where DPP disables the lane.
    guarded: bool,
    /// The refusal the lines can raise by setting `refused`.
    refusal: Option<Refusal>,
}

/// The calls, to a register's address and to a place in the program. No
/// callee is linked for either: the code after one is reached only on the
/// assumption that the callee returns there. A survey walks into the place
/// an `s_call_b64` names too, behind the call's refusal: the callee's
/// registers are the caller's, not unknown.
const UNLINKED_CALLS: [&str; 2] = CALLS;
/// What a call stops with: the interpreter follows calls between code runs
/// (`anaconda_wave::jump`), but the lowering links no callee until the
/// shader resources plan's PR 10b is scoped.
pub(crate) const NO_CALLEE: Refusal = Refusal::Unestablished("a call with no callee code linked");

/// What the lowering refuses jump or call `name` with, beyond what the
/// interpreter refuses whatever a wave holds. With no callee linked and
/// every call refused, a lowered wave knows no code entry, so a jump to a
/// register's address stops as the interpreter's does with none.
fn unlinked(name: &str) -> Option<Refusal> {
    match name {
        CALL_REGISTER | CALL_PLACE => Some(NO_CALLEE),
        JUMP_REGISTER => Some(CODE_NOT_GIVEN),
        _ => None,
    }
}
/// The instructions no wave goes on from to the dword after them: a jump
/// to a register's address, a return from a handler, the ends of a program
/// other than `s_endpgm`, and the marker past a program's code. What
/// follows one may be data, so a survey ends its path there.
const NO_FALL_THROUGH: [&str; 5] = [
    JUMP_REGISTER,
    "s_rfe_b64",
    "s_endpgm_saved",
    "s_endpgm_ordered_ps_done",
    "s_code_end",
];

/// What a path to a case has gone past that no wave runs past. The least
/// of a case's paths is the case's: lowering goes past nothing, so every
/// case it reaches is [`Behind::Nothing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Behind {
    /// Nothing: a wave can get here.
    Nothing,
    /// An instruction that stops every wave (a survey went on past it).
    Refusal,
    /// A call with no callee linked: reached on an assumed return, with
    /// every register unknown.
    Call,
}

/// One instruction of a program as its case of the lowered shader.
pub(crate) struct Case {
    /// The case's statements.
    pub(crate) text: String,
    /// The instruction, when its dwords decode.
    pub(crate) inst: Option<Instruction>,
    /// Its stops' places in [`Emitter::reasons`].
    pub(crate) stops: Range<usize>,
    /// Whether it stops every wave that reaches it, whatever the wave
    /// holds: refused or not lowered. Its first stop is then that reason.
    pub(crate) always: bool,
}

impl Case {
    /// What a path through this case is behind that a path to it is not.
    pub(crate) fn adds(&self) -> Behind {
        let named = |inst: &Instruction| UNLINKED_CALLS.contains(&base_name(inst.info.name));
        match &self.inst {
            Some(inst) if self.always && named(inst) => Behind::Call,
            _ if self.always => Behind::Refusal,
            _ => Behind::Nothing,
        }
    }
}

/// A case the worklist reached.
pub(crate) struct Reached {
    pub(crate) case: Case,
    /// The least any path to it is behind.
    pub(crate) behind: Behind,
    /// The dwords the program may go to next.
    pub(crate) successors: Vec<usize>,
    /// In a survey, the place an `s_call_b64` names, when it is in the
    /// program: a successor that is behind the call's refusal, not an
    /// assumed return.
    pub(crate) called: Option<usize>,
}

/// Every case of `emitter`'s program that its first dword leads to, by
/// dword: the one worklist of lowering and of the survey.
pub(crate) fn reach(emitter: &mut Emitter) -> BTreeMap<usize, Reached> {
    let mut cases = BTreeMap::new();
    let mut reached = vec![(0, Behind::Nothing)];
    while let Some((at, behind)) = reached.pop() {
        let found = match cases.entry(at) {
            Entry::Vacant(new) => {
                let mut successors = Vec::new();
                let case = emitter.case(at, &mut successors);
                new.insert(Reached {
                    case,
                    behind,
                    successors,
                    called: emitter.called.take(),
                })
            }
            // Reached before by a path behind no more: nothing changes.
            Entry::Occupied(found) if found.get().behind <= behind => continue,
            Entry::Occupied(found) => {
                let found = found.into_mut();
                found.behind = behind;
                found
            }
        };
        let beyond = behind.max(found.case.adds());
        reached.extend(found.successors.iter().map(|&to| (to, beyond)));
        let callee = behind.max(Behind::Refusal);
        reached.extend(found.called.map(|to| (to, callee)));
    }
    cases
}

/// Lowers a program's instructions one by one, collecting what the whole
/// shader needs: its VGPRs, lane patterns and stop reasons.
pub(crate) struct Emitter<'a> {
    pub(crate) program: &'a [u32],
    /// The size of the waves the program is compiled for, by which it is
    /// decoded: what an instruction's operands are follows from it.
    pub(crate) wave: Wave,
    /// Whether this is a survey (`crate::survey`): the dword after an
    /// instruction that stops every wave is then a successor too.
    survey: bool,
    /// Whether the case being made stops every wave that reaches it.
    always: bool,
    /// In a survey, the place the case being made calls (`s_call_b64`).
    called: Option<usize>,
    pub(crate) layout: Layout,
    /// Why the shader stops, by status number less one.
    pub(crate) reasons: Vec<Stop>,
    pub(crate) cost: Cost,
    /// The lane patterns of DPP and swizzle instructions, as constant
    /// arrays declared before the entry point.
    pub(crate) tables: String,
    /// The instructions lowered whose results are not established
    /// (`Basis`), by mnemonic.
    pub(crate) approximate: Vec<&'static str>,
    /// The vertex fetch that runs in place of the call at dword 0, if the
    /// program is lowered with one.
    fetching: Option<&'a fetch::Fetch>,
    /// Whether the fetch was lowered in place of the call.
    pub(crate) fetches: bool,
    /// The float opcodes the float unit runs, numbered from 1 by place
    /// ([`float_unit`]).
    pub(crate) float_ops: Vec<&'static str>,
    /// The float opcode, by number, the case being made asks the float
    /// unit for, and how many values a lane.
    float_pass: Option<(usize, usize)>,
    /// The most values a lane any case asks it for.
    pub(crate) float_words: usize,
    /// Whether the waves are a pixel's (`Wave64::pixel_quads`): the lanes of
    /// the launched lanes' quads that are not launched are helper lanes, none
    /// where whole quads are.
    pub(crate) pixel_quads: bool,
    /// What is known of the image accesses, once a first lowering found
    /// them (`crate::sample::facts`); `None` in that first
    /// lowering, which only notes that there is one ([`Emitter::samples`]).
    pub(crate) images: Option<ImageFacts>,
    /// Whether an image access was met with no facts to lower it by.
    pub(crate) samples: bool,
    /// The VGPRs the program is given (`Wave64::vgpr_count`).
    pub(crate) vgprs: usize,
    /// Whether a move through an index in M0 was met
    /// ([`Emitter::move_indexed`]).
    pub(crate) indexes: bool,
    /// Whether the program reads its own address, and so may read its own
    /// data ([`Emitter::read_place`]).
    pub(crate) reads_place: bool,
    /// The VGPR a pixel's wave is launched with I in, J in the next, if
    /// any (`crate::LaneLaunch::barycentrics`).
    pub(crate) barycentrics: Option<u8>,
    /// Whether the waves are given writable memory (`Wave64::writable`, a
    /// compute program's): stores and atomics are lowered, not stopped.
    pub(crate) writable: bool,
    /// Whether the waves are a vertex's or a pixel's that may write one of the
    /// regions they read (`Wave64::stores`, `crate::LaneLaunch::stores`): of a
    /// vertex's the stores of whole dwords are lowered, of a pixel's each
    /// write but an atomic that returns.
    pub(crate) stores: bool,
    /// Whether the waves, if given more regions than
    /// [`COMPUTE_REGIONS_FIRST`], read commits that earlier stops named after
    /// them, and report what they were not given (`crate::Lowered::learns`):
    /// a compute program's, and a draw's whose launch names the view heap
    /// (`crate::LaneLaunch::learns`).
    pub(crate) learns: bool,
    /// The memory regions writable waves are given
    /// (`crate::COMPUTE_REGIONS_FIRST`, or `crate::COMPUTE_REGIONS` for a
    /// wide entry, §12.4 step 46); the stores and atomics reach each. Of
    /// the others only the wide ones have more than the two every entry
    /// reads ([`Emitter::wide`]).
    pub(crate) regions: usize,
    /// The value every texel an image gather reads is assumed to hold, if
    /// the waves are given one (`Wave64::gather_assumed`).
    pub(crate) gather_assumed: Option<u32>,
    /// Whether a gather was lowered with that value.
    pub(crate) gathers: bool,
    /// Whether cases alike in all but their literals share a function
    /// whatever the program's size (`crate::LANE_SHARE_LEAST_BYTES`,
    /// `crate::COMPUTE_SHARE_LEAST_BYTES`).
    pub(crate) share_always: bool,
    /// Whether shape tables past `crate::STATIC_SHAPE_BYTES` are read from
    /// buffers (a compute program's entry, §12.4 step 36); every other
    /// entry keeps them as constant arrays.
    pub(crate) table_buffers: bool,
    /// Whether a scalar load through a descriptor was lowered, whose
    /// dwords wholly past the bound read 0 (§12.4 step 32).
    pub(crate) past_bound_zero: bool,
    /// The dwords of the LDS, if the waves are a compute group's
    /// (`anaconda_wave::group`, §12.4 step 35): its LDS instructions are
    /// lowered and `s_barrier` pauses the wave ([`Status::AT_BARRIER`]).
    pub(crate) lds_dwords: Option<u32>,
    /// Whether an LDS instruction was lowered.
    pub(crate) lds: bool,
    /// Each `s_barrier` lowered as a pause: the dword the wave goes on at,
    /// where its state's place is left, and the refusal a wave run alone
    /// meets there (`Lowered::outcome`).
    pub(crate) barriers: Vec<(usize, Stop)>,
}

impl<'a> Emitter<'a> {
    /// An emitter for `program` in waves of 64 lanes launched with
    /// `launched` of them.
    pub(crate) fn new(program: &'a [u32], launched: usize) -> Self {
        Emitter {
            program,
            wave: Wave::Wave64,
            survey: false,
            always: false,
            called: None,
            layout: Layout::holding(launched),
            reasons: Vec::new(),
            cost: Cost::default(),
            tables: String::new(),
            approximate: Vec::new(),
            fetching: None,
            fetches: false,
            float_ops: Vec::new(),
            float_pass: None,
            float_words: 1,
            pixel_quads: false,
            images: None,
            samples: false,
            vgprs: VGPRS,
            indexes: false,
            reads_place: false,
            barycentrics: None,
            writable: false,
            stores: false,
            learns: false,
            regions: COMPUTE_REGIONS_FIRST,
            gather_assumed: None,
            gathers: false,
            share_always: false,
            table_buffers: false,
            past_bound_zero: false,
            lds_dwords: None,
            lds: false,
            barriers: Vec::new(),
        }
    }

    /// An emitter for `program` in whole waves of size `wave`, each of
    /// which holds its own lanes alone.
    pub(crate) fn whole(program: &'a [u32], wave: Wave) -> Self {
        Emitter {
            wave,
            ..Emitter::new(program, wave.lanes())
        }
    }

    /// A new emitter for the same program and launch, to lower it again
    /// knowing what this one found: an index in M0 names a VGPR by its
    /// place, so a program with one has state for each it is given, in
    /// order.
    pub(crate) fn again(&self) -> Self {
        let mut layout = Layout::holding(self.layout.lanes());
        for reg in (0..self.vgprs).filter(|_| self.indexes) {
            layout.vgpr(reg as u8);
        }
        Emitter {
            layout,
            vgprs: self.vgprs,
            wave: self.wave,
            survey: self.survey,
            fetching: self.fetching,
            pixel_quads: self.pixel_quads,
            barycentrics: self.barycentrics,
            writable: self.writable,
            stores: self.stores,
            learns: self.learns,
            regions: self.regions,
            gather_assumed: self.gather_assumed,
            share_always: self.share_always,
            lds_dwords: self.lds_dwords,
            table_buffers: self.table_buffers,
            ..Emitter::new(self.program, self.layout.lanes())
        }
    }

    /// As [`Emitter::new`], for a vertex program whose call at dword 0 is
    /// `fetch` ([`Emitter::fetched`]): [`wide`](Emitter::wide) when that reads
    /// several buffers, as each may need a region of its own.
    pub(crate) fn fetching(program: &'a [u32], launched: usize, fetch: &'a fetch::Fetch) -> Self {
        Emitter {
            fetching: Some(fetch),
            ..Emitter::new(program, launched).wide(fetch.buffers() > 1)
        }
    }

    /// This emitter, when `wide` for waves given
    /// [`COMPUTE_REGIONS`](crate::COMPUTE_REGIONS) memory regions to read
    /// and none to write, but for the one a vertex's or pixel's may (`stores`):
    /// a mesh shader's (docs/shader-draw-form.md §12.4 step 86), a vertex's or
    /// pixel's whose launch names a table after the first (step 93) or the view
    /// heap (step 104), and a vertex's that fetches from several buffers (step
    /// 141). Its cases share
    /// functions however small the program, since eight regions' tests written
    /// out at each load came to twice the code of two. They are one loop now
    /// (step 137); whether such an entry still needs it is not measured.
    pub(crate) fn wide(self, wide: bool) -> Self {
        match wide {
            true => Emitter {
                regions: crate::COMPUTE_REGIONS,
                share_always: true,
                ..self
            },
            false => self,
        }
    }

    /// EXEC as a lane instruction reads it: in a pixel's waves, the
    /// launched lanes only (`lane_exec()`, as `Wave64::execute` narrows
    /// it); otherwise all of it, as it always was.
    fn exec(&self) -> &'static str {
        if self.pixel_quads {
            HELD_EXEC
        } else {
            WHOLE_EXEC
        }
    }

    /// Whether the waves are a pixel's that hold every lane of their quads.
    pub(crate) fn holds_quads(&self) -> bool {
        self.pixel_quads && self.layout.lanes() % QUAD_LANES == 0
    }

    /// The refusal `inst` gets while a helper lane is active
    /// (`launch::refusal_with_helpers`), and the test of the state for
    /// it; `None` in waves that have no helpers.
    fn helper_test(&self, inst: &Instruction) -> Option<(Refusal, &'static str)> {
        let helpers = self.pixel_quads && !self.holds_quads();
        let refusal = refusal_with_helpers(inst).filter(|_| helpers)?;
        let test = if refusal == HELPER_FIRST {
            FIRST_LANE_HELPER
        } else {
            "helpers_active()"
        };
        Some((refusal, test))
    }

    /// An emitter that surveys `program` in a whole wave of size `wave`:
    /// as [`Emitter::whole`], and its worklist goes on past an instruction
    /// that stops every wave. Its shader is not one to run.
    pub(crate) fn surveying(program: &'a [u32], wave: Wave) -> Self {
        Emitter {
            survey: true,
            ..Emitter::whole(program, wave)
        }
    }

    /// The case of the instruction at dword `at`: the statements that run
    /// it and set the place the wave goes next (`go`) or the reason it
    /// stops (`stop`). The dwords the program may go to next are added to
    /// `successors`.
    fn case(&mut self, at: usize, successors: &mut Vec<usize>) -> Case {
        let first_stop = self.reasons.len();
        self.always = false;
        let (text, inst) = match decode_wave(self.program, at, self.wave) {
            Ok((inst, dwords)) => {
                let code = self.instruction(at, &inst, at + dwords, successors);
                (format!("// {inst}\n{code}"), Some(inst))
            }
            // Its size is unknown, so a survey's path ends here too.
            Err(e) => (self.stop(Stop::Program(Error::Decode(e))), None),
        };
        Case {
            text,
            inst,
            stops: first_stop..self.reasons.len(),
            always: self.always,
        }
    }

    /// Marks the case being made, at dword `at`, as one that stops every
    /// wave. A survey goes on to `next`, the dword after `inst`, where a
    /// wave would, and into the place an `s_call_b64` names.
    fn stops_always(
        &mut self,
        at: usize,
        inst: &Instruction,
        next: usize,
        successors: &mut Vec<usize>,
    ) {
        self.always = true;
        if !self.survey {
            return;
        }
        let name = base_name(inst.info.name);
        if !NO_FALL_THROUGH.contains(&name) {
            successors.push(next);
        }
        if name == CALL_PLACE {
            // A place outside the program is not walked: there is no code.
            let place = immediate(inst).ok();
            self.called =
                place.and_then(|dwords| branch_target(at, next, dwords, self.program.len()).ok());
        }
    }

    fn instruction(
        &mut self,
        at: usize,
        inst: &Instruction,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        let program = self.program;
        let refused = |refusal| refused(program, at, inst, refusal);
        // The interpreter runs a fetch in place of the call before it asks
        // anything else of the instruction (`Wave64::step`).
        let fetch = self.fetching.filter(|_| at == 0);
        if let Some(fetch) = fetch.filter(|_| base_name(inst.info.name) == CALL_REGISTER) {
            return self.fetched(inst, fetch, next, successors);
        }
        // A wave not launched whole refuses first what no such wave runs,
        // then a lane instruction run with a lane active that was not
        // launched (`Wave64::launch_refusal`).
        let lanes = self.layout.lanes();
        let partial = lanes < self.wave.lanes();
        if let Some(refusal) = refusal_unlaunched(inst, lanes).filter(|_| partial) {
            self.stops_always(at, inst, next, successors);
            return self.stop(refused(refusal));
        }
        let unlaunched = partial && runs_lanes(inst);
        let refusal = if self.lds_dwords.is_some() {
            Wave64::group_refusal(inst)
        } else if self.writable {
            Wave64::writable_refusal(inst)
        } else if self.stores {
            Wave64::storing_refusal(inst, self.pixel_quads)
        } else if self.pixel_quads {
            Wave64::pixel_refusal(inst)
        } else {
            Wave64::refusal(inst)
        };
        if let Some(refusal) = refusal.or_else(|| unlinked(base_name(inst.info.name))) {
            self.stops_always(at, inst, next, successors);
            let stop = self.stop(refused(refusal));
            if !unlaunched {
                return stop;
            }
            let not_launched = self.stop(refused(LANE_NOT_LAUNCHED));
            // Then what a helper lane would change (`Wave64::launch_refusal`).
            let helper = match self.helper_test(inst) {
                Some((refusal, test)) => {
                    let helper = self.stop(refused(refusal));
                    format!("else if ({test})\n{{\n{helper}}}\n")
                }
                None => String::new(),
            };
            return format!(
                "if (outside_launched())\n{{\n{not_launched}}}\n{helper}else\n{{\n{stop}}}\n"
            );
        }
        self.cost.instructions += 1;
        let name = base_name(inst.info.name);
        self.float_pass = None;
        let body = match inst.encoding {
            Encoding::Sopp => return self.control(at, inst, name, next, successors),
            Encoding::Sop1 if name == READ_PLACE => self.read_place(inst, next),
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => scalar(inst, name),
            _ if interpolates(inst, name) => self.interpolated(inst, name),
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
                self.vector(at, inst, name)
            }
            Encoding::Ds => self.data_share(at, inst, name),
            Encoding::Exp => self.exported(inst),
            Encoding::Smem => self.scalar_load(inst, name),
            Encoding::Mubuf | Encoding::Mtbuf => match LaneWrite::of(inst, name) {
                // A write the refusal above let through: the wave's memory
                // is writable, or one region of a vertex's or a pixel's.
                Ok(write) => Some(self.lane_write(inst, &write)),
                Err(_) => self.lane_load(inst, name),
            },
            Encoding::Global => self.global_load(inst, name),
            Encoding::Mimg => match (ImageGather::of(inst, name), ImageSize::of(inst, name)) {
                (Ok(gather), _) => Some(self.image_gather(&gather)),
                (_, Ok(size)) => {
                    self.approximate.push(name);
                    Some(self.image_size(&size))
                }
                _ => self.image_access(at, inst, name),
            },
            _ => None,
        };
        let Some(mut body) = body else {
            return self.not_lowered(at, inst, next, successors);
        };
        if unlaunched {
            // Each tested after the body's own and overriding them, as the
            // interpreter refuses for the launch first: a lane not
            // launched, then what a helper lane would change.
            if let Some((refusal, test)) = self.helper_test(inst) {
                body.refusals.push(refusal);
                body.compute +=
                    &format!("if ({test})\n{{\nrefused = {}u;\n}}\n", body.refusals.len());
            }
            body.refusals.push(LANE_NOT_LAUNCHED);
            body.compute += &format!(
                "if (outside_launched())\n{{\nrefused = {}u;\n}}\n",
                body.refusals.len()
            );
        }
        self.finished(at, inst, body, next, successors)
    }

    /// The case of `inst`, at dword `at`, that runs `body` and goes on to
    /// `next`, or stops for the first of the body's refusals that applies.
    fn finished(
        &mut self,
        at: usize,
        inst: &Instruction,
        body: Body,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        successors.push(next);
        let advance = format!("go = {next}u;\n");
        let mut tail = String::new();
        for (number, refusal) in (1..).zip(body.refusals) {
            let stop = self.stop(refused(self.program, at, inst, refusal));
            tail += &format!("if (refused == {number}u)\n{{\n{stop}}}\nelse ");
        }
        tail += &format!("\n{{\n{}{advance}}}\n", body.commit);
        let text = format!("uint refused = 0u;\n{}", body.compute);
        if let Some((number, words)) = self.float_pass.take() {
            // The first run only gathers the lanes' operands: the case runs
            // again, on the same step, with the float unit's values.
            let words = match words {
                1 => String::new(),
                _ => format!("float_words = {words}u;\n"),
            };
            return format!("{text}if (float_given)\n{{\nfloat_given = false;\n{tail}}}\nelse\n{{\nfloat_wanted = {number}u;\n{words}}}\n");
        }
        text + &tail
    }

    /// The statement that stops the wave for `reason`.
    fn stop(&mut self, reason: Stop) -> String {
        self.reasons.push(reason);
        format!("stop = {}u;\n", self.reasons.len())
    }

    /// The program's own address (`Wave64::read_place`), of its dword `next`:
    /// one the interpreter makes up, so counted approximate. The entry's
    /// `mem_dword` then gives the program's data there (`lib.rs`,
    /// `program_data`).
    fn read_place(&mut self, inst: &Instruction, next: usize) -> Option<Body> {
        let address = place(next);
        let value = format!(
            "uint2({:#x}u, {:#x}u)",
            address as u32,
            address >> DWORD_BITS
        );
        let commit = write(inst, destination(inst).ok()?, &value)?;
        self.approximate.push(inst.info.name);
        self.reads_place = true;
        Some(Body {
            compute: String::new(),
            commit,
            refusals: Vec::new(),
        })
    }

    /// The vertex fetch (design vertex-fetch.md F5) in place of the call
    /// `inst` at dword 0, as `anaconda_wave::fetch` runs it: each active
    /// lane's inputs are read from the launch block's vertex buffers
    /// ([`fetch_function`]), then written, then the call's link
    /// (`jump::link`) goes to its destination pair, as a linked call's
    /// would, and the wave goes on to `next`. Not a stop that holds for
    /// every wave, so the worklist goes on to `next` and the layout holds
    /// the VGPRs behind the call. A refused link destination stops every
    /// wave, as the interpreter's fetch refuses it first.
    fn fetched(
        &mut self,
        inst: &Instruction,
        fetch: &fetch::Fetch,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        let at = 0;
        let destination = match link_destination(inst, CALL_REGISTER) {
            Ok(destination) => destination,
            Err(refusal) => {
                self.stops_always(at, inst, next, successors);
                return self.stop(refused(self.program, at, inst, refusal));
            }
        };
        let token = link(0, next);
        let value = format!("uint2({:#x}u, {:#x}u)", token as u32, token >> DWORD_BITS);
        let link_written = match destination.map(|dst| write(inst, dst, &value)) {
            None => String::new(),
            Some(Some(written)) => written,
            Some(None) => return self.not_lowered(at, inst, next, successors),
        };
        self.cost.instructions += 1;
        self.cost.lane_loops += 1;
        self.fetches = true;
        // As a lane instruction, in a wave not launched whole
        // (`Wave64::fetch`); tested first in `fetch`.
        let partial = self.layout.lanes() < self.wave.lanes();
        let mut refusals = FETCH_REFUSALS.to_vec();
        if partial {
            refusals.push(LANE_NOT_LAUNCHED);
        }
        let exec = self.exec();
        let (tables, compute, commit) = fetch_function(&mut self.layout, fetch, partial, exec);
        self.tables += &tables;
        let body = Body {
            compute,
            commit: format!("{commit}{link_written}"),
            refusals,
        };
        self.finished(at, inst, body, next, successors)
    }

    /// An instruction the interpreter runs and this module has no form
    /// for: the wave stops there, by name.
    fn not_lowered(
        &mut self,
        at: usize,
        inst: &Instruction,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        self.stops_always(at, inst, next, successors);
        self.stop(Stop::NotLowered {
            offset: at,
            instruction: inst.to_string(),
        })
    }

    /// An SOPP instruction: the program counter after it.
    fn control(
        &mut self,
        at: usize,
        inst: &Instruction,
        name: &str,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        if name == BARRIER && self.lds_dwords.is_some() {
            return self.barrier_pause(at, inst, next, successors);
        }
        let (when, dwords) = match Control::of(inst, name) {
            Ok(Control::End) => return "stop = ENDED;\n".to_string(),
            Ok(Control::Next) => {
                successors.push(next);
                return format!("go = {next}u;\n");
            }
            Ok(Control::Alloc) => {
                successors.push(next);
                let second = self.stop(refused(self.program, at, inst, SECOND_ALLOC));
                return format!("if (ld({ALLOC_SENT}u) != 0u)\n{{\n{second}}}\nelse\n{{\nst({ALLOC}u, ld({M0}u));\nst({ALLOC_SENT}u, 1u);\ngo = {next}u;\n}}\n");
            }
            Ok(Control::Branch { when, dwords }) => (when, dwords),
            Err(_) => return self.not_lowered(at, inst, next, successors),
        };
        let taken = match branch_target(at, next, dwords, self.program.len()) {
            Ok(target) => {
                successors.push(target);
                format!("go = {target}u;\n")
            }
            Err(outside) => self.stop(Stop::Program(outside)),
        };
        let vcc = vcc_mask(inst.wave);
        let condition = match when {
            Condition::Always => return taken,
            Condition::Scc(true) => "ld(SCC) != 0u".to_string(),
            Condition::Scc(false) => "ld(SCC) == 0u".to_string(),
            Condition::VccZero(true) => format!("!nonzero({vcc})"),
            Condition::VccZero(false) => format!("nonzero({vcc})"),
            Condition::ExecZero(true) => "!nonzero(pair(EXEC))".to_string(),
            Condition::ExecZero(false) => "nonzero(pair(EXEC))".to_string(),
        };
        successors.push(next);
        format!("if ({condition})\n{{\n{taken}}}\nelse\n{{\ngo = {next}u;\n}}\n")
    }

    /// An interpolation, while M0 is the wave's primitive mask: every
    /// active lane takes a copy of its attribute's parameter (`Read::Mov`),
    /// or the float unit's `I * P10 + P0` (`Read::P1`) or `J * P20 + D`
    /// (`Read::P2`), run as `input::INTERPOLATED_AS`. A half-float form
    /// widens its attribute's half floats first, and the second of them
    /// (`Read::P2Half`) rounds its result to one. Each lane's inputs are
    /// read before any lane is written.
    fn interpolated(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        let read = Interpolated::of(inst, name).ok()?;
        self.cost.lane_loops += 1;
        let half = read.half();
        let mut slot = |param| {
            self.layout.slot(match half {
                Some(word) => Slot::HalfAttribute(read.attr, read.chan, param, word),
                None => Slot::Attribute(read.attr, read.chan, param),
            })
        };
        let inputs = match read.read {
            Read::Mov(param) => Err(slot(param)),
            Read::P1 { i } | Read::P1Half { i, .. } => {
                Ok((i, slot(Param::P10), Ok(slot(Param::P0))))
            }
            Read::P2 { j } => Ok((j, slot(Param::P20), Err(read.dst))),
            Read::P2Half { j, sum, .. } => Ok((j, slot(Param::P20), Err(sum))),
        };
        // What the attribute's slot at `first` gives a lane.
        let given = |first: usize| match half {
            Some(_) => format!("widened_half(ld({first}u + lane))"),
            None => format!("ld({first}u + lane)"),
        };
        let dst = self.layout.vgpr(read.dst);
        let exec = self.exec();
        let mut compute = format!(
            "uint2 exec = {exec};\nif (nonzero(exec) && ld({M0}u) != ld({PRIM_MASK}u))\n{{\nrefused = 1u;\n}}\n"
        );
        let mut refusals = vec![NOT_THE_PRIM_MASK];
        let (lane, written) = match inputs {
            Err(from) => (format!("lane_result[lane] = ld({from}u + lane);\n"), "exec"),
            Ok((weight, difference, addend)) => {
                let weight = self.layout.vgpr(weight);
                let addend = match addend {
                    Ok(p0) => given(p0),
                    Err(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
                };
                let float = interpolation_op();
                let gather = self.float_gather(
                    inst,
                    base_name(inst.info.name),
                    &float,
                    float::Output::default(),
                    &addend,
                    (refusals.len(), 0),
                );
                refusals.extend(float.refusals);
                compute += &format!("uint2 written = {ZERO};\n");
                let value = match read.placed() {
                    Some(sub) => sdwa_place(
                        &format!("half_rounded(value, {TOWARD_ZERO})"),
                        sub,
                        &format!("ld({dst}u + lane)"),
                    ),
                    None => "value".to_string(),
                };
                let lane = format!(
                    "uint a = ld({weight}u + lane);\nuint b = {};\n{gather}if (why == 0u)\n{{\nlane_result[lane] = {value};\nwritten |= lane_mask(lane);\n}}\n",
                    given(difference)
                );
                (lane, "written")
            }
        };
        compute += &each_active_lane(&lane);
        Some(Body {
            compute,
            commit: format!("write_lanes({dst}u, {written});\n"),
            refusals,
        })
    }

    /// A MUBUF instruction: each active lane's dwords at its offset, or of
    /// its record with an index, read before any is written. With no lane
    /// active the descriptor is not refused. One call of the dword's
    /// helper, in a loop, so the compiler inlines it once.
    fn lane_load(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        let load = LaneLoad::of(inst, name).ok()?;
        if let Some(from) = load.typed {
            return Some(self.typed_load(inst, &load, from));
        }
        self.cost.lane_loops += 1;
        let first = load.descriptor;
        let offset = match load.offset_vgpr {
            Some(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
            None => "0u".to_string(),
        };
        // The descriptor's checks are numbered as the refusals they give.
        let refusals = [&INDEXED_REFUSALS[..], &[NOT_GIVEN, SELECTS_ONE, STRADDLES]].concat();
        let record = self.record(first, load.index_vgpr);
        let (descriptor, why) = record.descriptor();
        let read = record.of("lane_dword", "at, i");
        let number = |refusal| refusal_number(&refusals, refusal);
        let (not_given, selects_one, straddles) =
            (number(NOT_GIVEN), number(SELECTS_ONE), number(STRADDLES));
        let refuse = format!(
            "loaded.y == 0u ? {not_given}u : loaded.y == LOADED_SELECTS_ONE ? {selects_one}u : {straddles}u"
        );
        let lane = format!(
            "uint2 offset = add_pair(uint2({offset}, 0u), {}u);\n{}",
            load.offset,
            dwords_loaded(load.dwords, &read, &refuse)
        );
        let commit = self.loaded_written(load.dst, load.dwords);
        let exec = self.exec();
        let compute = format!(
            "uint2 exec = {exec};\n{descriptor}uint why = nonzero(exec) ? {why} : 0u;\nif (why != 0u)\n{{\nrefused = why;\n}}\nelse\n{}",
            each_active_lane(&lane)
        );
        Some(Body {
            compute,
            commit,
            refusals,
        })
    }

    /// A GLOBAL load (`anaconda_wave::memory::GlobalLoad`): each active
    /// lane's dwords, or 16 bits, at its 64-bit address, read before any is
    /// written. A wave with no lane active reads nothing.
    fn global_load(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        let load = GlobalLoad::of(inst, name).ok()?;
        self.cost.lane_loops += 1;
        let mut address = |i| format!("ld({}u + lane)", self.layout.vgpr(load.address + i));
        let start = match load.base {
            Some(first) => format!("add_pair(pair({first}u), {})", address(0)),
            None => format!("uint2({}, {})", address(0), address(1)),
        };
        // The signed offset's two dwords, added as one 64-bit number.
        let (low, high) = (load.offset as u32, (load.offset >> u32::BITS) as u32);
        // Of 16 bits: half of the dword that holds them, and an odd address
        // stays one. The half is counted, 0 or 1: with a shift of
        // `(offset.x & 2u) * 8u` the software adapter lavapipe always gave
        // the low one.
        let (dword, half) = match load.word {
            true => (
                format!(
                    "uint high = offset.x / {WORD_BYTES}u % 2u;\noffset.x -= high * {WORD_BYTES}u;\n"
                ),
                format!(
                    "lane_loaded[lane] = lane_loaded[lane] >> (high * {}u) & {:#x}u;\n",
                    u16::BITS,
                    u16::MAX
                ),
            ),
            false => Default::default(),
        };
        let lane = format!(
            "uint2 offset = add_pair({start}, {low}u) + uint2(0u, {high}u);\n{dword}{}{half}",
            dwords_loaded(load.dwords, "mem_dword(at)", "1u")
        );
        Some(Body {
            compute: format!("uint2 exec = {};\n{}", self.exec(), each_active_lane(&lane)),
            commit: self.loaded_written(load.dst, load.dwords),
            refusals: vec![NOT_GIVEN],
        })
    }

    /// Writes the dwords a lane load left in `lane_loaded` to the `dwords`
    /// VGPRs from `dst`.
    fn loaded_written(&mut self, dst: u8, dwords: u8) -> String {
        let written = (0..dwords).map(|i| {
            format!(
                "write_loaded({}u, {}u, exec);\n",
                self.layout.vgpr(dst + i),
                usize::from(i) * self.layout.lanes()
            )
        });
        written.collect()
    }

    /// A store or atomic in a wave given writable memory, or in a vertex's or
    /// a pixel's that stores (`anaconda_wave::store`). In a pixel's wave of its
    /// quad it stops first while a lane is active that the host does not
    /// cover ([`HELPER_STORE`]), and is then the pixel's own lane's, as an
    /// image write is ([`Emitter::image_access`]).
    fn lane_write(&mut self, inst: &Instruction, write: &LaneWrite) -> Body {
        self.cost.lane_loops += 1;
        self.approximate.push(inst.info.name);
        let mut body = match write.op {
            WriteOp::Typed(from) => self.typed_store(write, from),
            WriteOp::Store | WriteOp::Atomic(_) => self.dword_write(write),
        };
        if self.holds_quads() {
            body.compute += &helper_stop(&mut body.refusals);
            body.commit.insert_str(0, OWN_LANES_ALONE);
        }
        body
    }

    /// A store of whole dwords or an atomic: with a lane active, the descriptor's
    /// refusals, then each active lane's dwords, lowest lane first, placed
    /// as a load places them; the first that no region gives
    /// ([`NOT_GIVEN`]), that straddles ([`STRADDLES`]), or that is out of
    /// range in an atomic with `glc` ([`ATOMIC_RETURN`]) stops the wave
    /// before anything is written. Then the lanes write in ascending
    /// order, finding their places again, and an atomic with `glc`
    /// returns each lane's dword as it was. The lane order is the
    /// interpreter's choice, so the instruction is counted approximate.
    // shortcut: counted for every write, not only where two lanes meet at
    // a dword as the interpreter counts it; count in the state when a
    // compute program's ShaderApproximate count needs to tell them apart.
    fn dword_write(&mut self, write: &LaneWrite) -> Body {
        let place = write.place;
        let first = place.descriptor;
        let offset = match place.offset_vgpr {
            Some(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
            None => "0u".to_string(),
        };
        let mut refusals = [&INDEXED_REFUSALS[..], &[NOT_GIVEN, STRADDLES]].concat();
        let record = self.record(first, place.index_vgpr);
        let (descriptor, why) = record.descriptor();
        let placed = record.of("lane_place", "at");
        // Whether dword `i`'s range is the same without the SGPR offset
        // (`memory::soffset_place`): its range code at `unshifted`.
        let [range, unshifted] = ["at", "unshifted"].map(|at| record.of("lane_at", at) + ".z");
        let unshifted_range = format!("{range} == {unshifted}");
        if write.returns {
            refusals.push(ATOMIC_RETURN);
        }
        // With an SGPR offset each lane's offset holds it, and each dword
        // is refused first when its range is not the same without it.
        let (shifting, agreeing) = match place.soffset {
            None => (String::new(), String::new()),
            Some(sgpr) => {
                refusals.push(SOFFSET_RANGE);
                (
                    format!("uint2 unshifted_offset = offset;\noffset = add_pair(offset, ld({sgpr}u));\n"),
                    format!("uint2 unshifted = add_pair(unshifted_offset, i * DWORD_BYTES);\nif (!({unshifted_range}))\n{{\nrefuse = {}u;\n}}\n", refusals.len()),
                )
            }
        };
        // Each refusal by its number, 0 for one this write cannot give.
        let number = |refusal| {
            (1..)
                .zip(&refusals)
                .find(|(_, r)| **r == refusal)
                .map_or(0, |(n, _)| n)
        };
        let (not_given, straddles) = (number(NOT_GIVEN), number(STRADDLES));
        let dropped = if write.returns {
            number(ATOMIC_RETURN)
        } else {
            0
        };
        let placing = format!(
            "uint2 offset = add_pair(uint2({offset}, 0u), {}u);\n{shifting}",
            place.offset
        );
        let check = format!(
            "{placing}[loop] for (uint i = 0u; i < {}u; i++)\n{{\nuint2 at = add_pair(offset, i * DWORD_BYTES);\nuint2 place = {placed};\nuint refuse = place.y == PLACE_NOT_GIVEN ? {not_given}u : place.y == PLACE_STRADDLES ? {straddles}u : place.y == PLACE_DROPPED ? {dropped}u : 0u;\n{agreeing}if (refuse != 0u && refused == 0u)\n{{\nrefused = refuse;\n}}\n}}\n",
            write.memory_dwords()
        );
        let exec = self.exec();
        let compute = format!(
            "uint2 exec = {exec};\n{descriptor}uint why = nonzero(exec) ? {why} : 0u;\nif (why != 0u)\n{{\nrefused = why;\n}}\nelse\n{}",
            each_active_lane(&check)
        );
        let data = self.layout.vgpr(place.data);
        let lane = match write.op {
            // A typed store is lowered by `typed_store`.
            WriteOp::Store | WriteOp::Typed(_) => {
                // The data VGPRs' slots, chosen by `i` from constants: a
                // register's slots are not in order.
                let slots: Vec<usize> = (0..write.values)
                    .map(|i| self.layout.vgpr(place.data + i))
                    .collect();
                let mut slot = format!("{}u", slots[slots.len() - 1]);
                for (i, at) in slots.iter().enumerate().rev().skip(1) {
                    slot = format!("i == {i}u ? {at}u : {slot}");
                }
                format!(
                    "{placing}[loop] for (uint i = 0u; i < {}u; i++)\n{{\nuint2 at = add_pair(offset, i * DWORD_BYTES);\nuint data = {slot};\nmemory_store({placed}, ld(data + lane));\n}}\n",
                    write.values
                )
            }
            WriteOp::Atomic(atomic) => {
                let function = self.atomic_function(atomic);
                let compare = match atomic.compare_dword() {
                    Some(i) => format!("ld({}u + lane)", self.layout.vgpr(place.data + i)),
                    None => "0u".to_string(),
                };
                format!(
                    "{placing}uint2 at = offset;\nlane_result[lane] = {function}({placed}, ld({data}u + lane), {compare});\n"
                )
            }
        };
        let mut commit = each_active_lane(&lane);
        if write.returns {
            commit += &format!("write_lanes({data}u, exec);\n");
        }
        Body {
            compute,
            commit,
            refusals,
        }
    }

    /// A typed MUBUF or MTBUF store in a wave given writable memory
    /// (`Wave64::typed_targets`): with a lane active, the descriptor's
    /// refusals, the format's, [`STORE_CHANNELS`] and [`STORE_SELECT`],
    /// then each active lane's element, lowest lane first
    /// (store.hlsl's `typed_store`, added to the tables once), before any
    /// is written; then the lanes write in ascending order. One loop goes
    /// over the lanes twice, as a compiler writes the function out at each
    /// call. So it writes in `compute`: a compute program's wave is launched
    /// whole, so no refusal comes after the body's own. A pixel's that stores
    /// (`Emitter::stores`) is not, and writes in `commit`.
    fn typed_store(&mut self, write: &LaneWrite, from: TypedFrom) -> Body {
        self.add_once(&(typed_constants() + TYPED));
        if self.stores {
            self.add_once(&memory_merge(&written_regions(self.regions, true)));
        }
        self.add_once(TYPED_STORE);
        if write.d16 {
            self.add_once(D16);
        }
        let whole = self.layout.lanes() == self.wave.lanes();
        assert!(whole || self.stores, "launched whole");
        let place = write.place;
        let first = place.descriptor;
        let TypedPlace {
            index,
            indexed,
            descriptor,
            mut refusals,
            facts,
            offset,
        } = self.typed_place(first, place.index_vgpr, place.offset_vgpr, from);
        refusals.extend([FORMAT, STORE_CHANNELS, STORE_SELECT]);
        let (format_refused, channels_refused, select_refused) =
            (refusals.len() - 2, refusals.len() - 1, refusals.len());
        refusals.extend(TYPED_LANE_REFUSALS.map(|(refusal, _)| refusal));
        // Each of the format's channels selected in order: the select
        // fields of its `count` channels against their in-order pattern,
        // whole constants picked by `count`. A test of each field by
        // constant shifts refused a store on WARP that the interpreter
        // runs, as a shifted bit test did in the integer batch.
        let by_count = |value: &dyn Fn(u32) -> u32| {
            (1..4u32)
                .rev()
                .fold(format!("{:#x}u", value(4)), |rest, k| {
                    format!("count == {k}u ? {:#x}u : {rest}", value(k))
                })
        };
        let fields = |k: u32| (1u32 << (k * SELECT_BITS)) - 1;
        let pattern = |k: u32| (0..k).map(|c| (SELECT_X + c) << (c * SELECT_BITS)).sum();
        let in_order = format!(
            "count == 0u || (word3 & ({})) == ({})",
            by_count(&fields),
            by_count(&pattern)
        );
        let data = (0..4u8)
            .map(|c| match c < write.values {
                true if write.d16 => {
                    let pair = self.layout.vgpr(place.data + c / D16_VALUES);
                    let half = half_of(&format!("ld({pair}u + lane)"), c);
                    format!("typed_widened({half}, facts)")
                }
                true => format!("ld({}u + lane)", self.layout.vgpr(place.data + c)),
                false => "0u".to_string(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        let soffset = place
            .soffset
            .map_or("0u".to_string(), |sgpr| format!("ld({sgpr}u)"));
        let each_lane = |writing: &str| {
            each_unrefused_lane(&format!(
                "uint got = typed_store({first}u, facts, {indexed}, {index}, add_pair(uint2({offset}, 0u), {}u), {soffset}, uint4({data}), {writing});\nrefused = got != 0u ? {select_refused}u + got : 0u;\n",
                place.offset
            ))
        };
        let (check, commit) = match self.stores {
            true => (each_lane("false"), each_lane("true")),
            false => (
                format!(
                    "[loop] for (uint turn = 0u; turn < 2u; turn++)\n{}",
                    each_lane("turn == 1u")
                ),
                String::new(),
            ),
        };
        let exec = self.exec();
        let compute = format!(
            "uint2 exec = {exec};\nuint word3 = ld({}u);\nuint facts = {facts};\nuint count = typed_channels(facts);\nbool in_order = {in_order};\nuint descriptor = {descriptor};\nrefused = !nonzero(exec) ? 0u : descriptor != 0u ? descriptor : facts == 0u ? {format_refused}u : count > {}u ? {channels_refused}u : in_order ? 0u : {select_refused}u;\n{check}",
            first + 3,
            write.values,
        );
        Body {
            compute,
            commit,
            refusals,
        }
    }

    /// Adds `helpers` to the program's tables, unless they hold it.
    fn add_once(&mut self, helpers: &str) {
        if !self.tables.contains(helpers) {
            self.tables += helpers;
        }
    }

    /// The name of the function that runs `atomic` on the dword a place
    /// names and gives the dword as it was, added to the program's tables
    /// the first time an instruction needs it. It writes through
    /// `RWByteAddressBuffer`'s atomics, whose signed minimum and maximum
    /// are the forms given an `int` (`compute::written_memory`).
    fn atomic_function(&mut self, atomic: Atomic) -> String {
        let (method, value, signed) = interlocked(atomic);
        let name = format!("memory_{}", format!("{atomic:?}").to_lowercase());
        let declaration = format!("uint {name}(uint2 place, uint value, uint compare)");
        if self.tables.contains(&declaration) {
            return name;
        }
        let (old, given) = if signed {
            ("int signed_old = 0;\n", "asuint(signed_old)")
        } else {
            ("uint old = 0u;\n", "old")
        };
        let out = if signed { "signed_old" } else { "old" };
        let mut text = format!("\n{declaration}\n{{\n{old}");
        let written = written_regions(self.regions, self.stores);
        text += &region_branches(&written, false, |buffer| {
            format!("{buffer}.{method}(place.x * DWORD_BYTES, {value}, {out});\n")
        });
        text += &format!("return {given};\n}}\n");
        self.tables += &text;
        name
    }

    /// The record a lane access through the descriptor at SGPR `first`
    /// names, with index VGPR `index_vgpr` if it has `idxen`.
    fn record(&mut self, first: usize, index_vgpr: Option<u8>) -> Record {
        let index = match index_vgpr {
            Some(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
            None => "0u".to_string(),
        };
        Record {
            first,
            index,
            indexed: index_vgpr.is_some(),
        }
    }

    /// What a typed load and a typed store share: the HLSL of a lane's
    /// index, its offset and the format's facts, and the descriptor's
    /// refusal and the refusals it numbers, to which each caller adds its
    /// own. `first` is the descriptor's first SGPR.
    fn typed_place(
        &mut self,
        first: usize,
        index_vgpr: Option<u8>,
        offset_vgpr: Option<u8>,
        from: TypedFrom,
    ) -> TypedPlace {
        let mut lane_value = |vgpr: Option<u8>| match vgpr {
            Some(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
            None => "0u".to_string(),
        };
        let (index, offset) = (lane_value(index_vgpr), lane_value(offset_vgpr));
        // Without idxen typed_at reads a raw shape, else record 0
        // (`anaconda_wave::memory::lane_buffer`).
        let (indexed, descriptor) = match index_vgpr {
            Some(_) => ("true".to_string(), format!("indexed_refusal({first}u)")),
            None => (
                format!("(typed_base({first}u).z == 0u)"),
                format!("(typed_base({first}u).z != 0u ? 0u : indexed_refusal({first}u))"),
            ),
        };
        let refusals = INDEXED_REFUSALS.to_vec();
        let facts = match from {
            TypedFrom::Descriptor => {
                "TYPED_FACTS[(word3 >> FORMAT_SHIFT) & FORMAT_BITS]".to_string()
            }
            TypedFrom::Instruction(typed) => format!("{}u", typed_facts(typed)),
        };
        TypedPlace {
            index,
            indexed,
            descriptor,
            refusals,
            facts,
            offset,
        }
    }

    /// A typed MUBUF or MTBUF load (`Wave64::typed_read`): with a lane
    /// active, the descriptor's refusals, then the format's and its
    /// selects', then each lane's element (typed.hlsl's `typed_lane`),
    /// read before any is written. A `d16` form's results are made 16 bits
    /// by d16.hlsl's `typed_narrowed` and packed; how the console rounds
    /// them is taken (`anaconda_wave::memory`), so it is counted approximate.
    // shortcut: counted whatever the format, though one of 8- or 16-bit
    // integers or half floats rounds nothing; count by the format when a
    // program's ShaderApproximate count needs to tell them apart.
    fn typed_load(&mut self, inst: &Instruction, load: &LaneLoad, from: TypedFrom) -> Body {
        self.cost.lane_loops += 1;
        self.add_once(&(typed_constants() + TYPED));
        if load.d16 {
            self.approximate.push(inst.info.name);
            self.add_once(D16);
        }
        let first = load.descriptor;
        let TypedPlace {
            index,
            indexed,
            descriptor,
            mut refusals,
            mut facts,
            offset,
        } = self.typed_place(first, load.index_vgpr, load.offset_vgpr, from);
        // An instruction's own format was checked with it (`LaneLoad::of`).
        if load.d16 && from == TypedFrom::Descriptor {
            facts = format!("d16_loaded({facts})");
        }
        refusals.extend([FORMAT, SELECT]);
        let (format_refused, select_refused) = (refusals.len() - 1, refusals.len());
        let lane_refusals = TYPED_LANE_REFUSALS.map(|(refusal, _)| refusal);
        refusals.extend(&lane_refusals[..TYPED_LOAD_REFUSALS]);
        let written = 0..load.dwords;
        let joined = |each: &dyn Fn(u8) -> String, by: &str| {
            written.clone().map(each).collect::<Vec<_>>().join(by)
        };
        let fits = joined(&|j| format!("select_fits(selects[{j}], facts)"), " && ");
        let ones = joined(&|j| format!("selects[{j}] == SELECT_ONE"), " || ");
        let selects = (0..4)
            .map(|j| format!("(word3 >> {}u) & SELECT_MASK", j * SELECT_BITS))
            .collect::<Vec<_>>()
            .join(", ");
        let mut lane = format!(
            "uint4 typed_dwords;\nuint got = typed_lane({first}u, facts, {indexed}, {index}, add_pair(uint2({offset}, 0u), {}u), selects, selects_one, typed_dwords);\nif (got != 0u && refused == 0u)\n{{\nrefused = {select_refused}u + got;\n}}\n",
            load.offset
        );
        if load.d16 {
            lane += &self.narrowed(load);
        } else {
            for j in written {
                lane += &format!("lane_loaded[{j}u * HELD + lane] = typed_dwords[{j}];\n");
            }
        }
        let commit = self.loaded_written(load.dst, load.registers());
        let exec = self.exec();
        let compute = format!(
            "uint2 exec = {exec};\nuint word3 = ld({}u);\nuint facts = {facts};\nuint4 selects = uint4({selects});\nbool fits = {fits};\nbool selects_one = {ones};\nuint descriptor = {descriptor};\nuint why = !nonzero(exec) ? 0u : descriptor != 0u ? descriptor : facts == 0u ? {format_refused}u : fits ? 0u : {select_refused}u;\nif (why != 0u)\n{{\nrefused = why;\n}}\nelse\n{}",
            first + 3,
            each_active_lane(&lane)
        );
        Body {
            compute,
            commit,
            refusals,
        }
    }

    /// The results `typed_lane` left in `typed_dwords`, made 16 bits and
    /// packed for the VGPRs of the `d16` load `load`.
    fn narrowed(&mut self, load: &LaneLoad) -> String {
        let halves = (0..load.dwords)
            .map(|j| format!("typed_narrowed(typed_dwords[{j}], facts)"))
            .collect::<Vec<_>>();
        let packed = self.packed(load.dst, &halves).into_iter().enumerate();
        packed
            .map(|(i, held)| format!("lane_loaded[{i}u * HELD + lane] = {held};\n"))
            .collect()
    }

    /// What the VGPRs from `dst` on hold of `halves`, results of 16 bits, two
    /// to each. A high half no result replaces is kept.
    fn packed(&mut self, dst: u8, halves: &[String]) -> Vec<String> {
        let pairs = (dst..=u8::MAX).zip(halves.chunks(usize::from(D16_VALUES)));
        pairs
            .map(|(reg, pair)| {
                let high = match pair {
                    [_, high] => format!("{high} << {}u", u16::BITS),
                    _ => format!(
                        "ld({}u + lane) & {:#x}u",
                        self.layout.vgpr(reg),
                        !u32::from(u16::MAX)
                    ),
                };
                format!("{} | ({high})", pair[0])
            })
            .collect()
    }

    /// A MIMG instruction (`anaconda_wave::image`), by what the first
    /// lowering found of it ([`Emitter::images`]; with none yet, an empty
    /// body, and [`Emitter::samples`] set). With no lane active nothing is
    /// read. Then, in the interpreter's order: the S#'s refusals, by the
    /// words the SGPRs hold; the T# loaded against the words the launch block
    /// names the access's image for
    /// ([`NOT_GIVEN`](anaconda_wave::image::NOT_GIVEN)), which the host
    /// checked holds the T#'s levels, of its size and format; a T# of a format
    /// a depth compare, an atomic, or a sample of an image that may be of whole
    /// numbers does not run through (`TEXTURE_FORM`); for a T# of several
    /// levels, an S# the access does not run through (`SAMPLER_FORM`). Then,
    /// lane by lane, an `image_sample`'s levels and taps where it has several
    /// to choose from, by its footprint ([`Emitter::gradients`];
    /// `launch::LOD_FROM_QUAD` with none or one not finite) and the bias an
    /// `image_sample_b` gives, or the levels at the level of detail an
    /// `image_sample_l` gives, and the filtered or gathered texels, a NaN
    /// coordinate, bias or level, or a coordinate too large to snap, refused
    /// (`float::NAN`), or the texel its integer coordinates name, of the level
    /// an `image_load_mip` gives, 0 past the image's edge or last level
    /// (`crate::sample::image_text`). A store writes each active lane's texel
    /// once nothing refused ([`Emitter::texels_stored`]), and an atomic runs on
    /// it ([`Emitter::texel_atomic`]), one that returns refused with an active
    /// lane past an edge ([`ATOMIC_RETURN`]). In a pixel's wave of its quad
    /// either stops first while a lane is active that the host does not cover
    /// ([`HELPER_STORE`]), and is then the pixel's own lane's. The host's view gives the
    /// channels the T# selects, which the host's check makes sure of.
    fn image_access(&mut self, at: usize, inst: &Instruction, name: &str) -> Option<Body> {
        let access = ImageAccess::of(inst, name).ok()?;
        let Some(images) = &self.images else {
            self.samples = true;
            return Some(Body::default());
        };
        let exec = self.exec();
        let traced = images.accesses.get(&at).cloned();
        let traced = match traced.unwrap_or(Err(DESCRIPTOR_NOT_TRACED)) {
            Ok(traced) => traced,
            Err(refusal) => {
                return Some(Body {
                    compute: format!(
                        "uint2 exec = {exec};\nif (nonzero(exec))\n{{\nrefused = 1u;\n}}\n"
                    ),
                    commit: String::new(),
                    refusals: vec![refusal],
                })
            }
        };
        let image = image_name(&images.uses, traced.image);
        let texels = images.uses[traced.image].texels;
        self.cost.lane_loops += 1;
        self.approximate.push(inst.info.name);
        let mut refusals = Vec::new();
        let mut before = String::new();
        let by_quad = access.op.writes() && self.holds_quads();
        if by_quad {
            before = helper_stop(&mut refusals);
        }
        if let Some(sampler) = access.sampler {
            refusals.push(SAMPLER_FORM);
            before = match access.op {
                // It takes a bilinear sample's texels whatever the filters.
                ImageOp::GatherZero => "bool blends = true;\nbool run = true;\n".to_string(),
                _ => format!(
                    "uint filter = image_filter({sampler}u);\nbool blends = filter != IMAGE_POINT;\nbool run = filter < {};\n",
                    // Which of two filters is the footprint's to say.
                    match access.op.derives() {
                        true => "IMAGE_NOT_RUN",
                        false => "IMAGE_MIXED",
                    }
                ),
            };
            let mut of_shape = String::new();
            if access.shape == Shape::Volume {
                of_shape += &format!(" || !image_z_run({sampler}u)");
            }
            if access.op.derives() && matches!(access.shape, Shape::Line | Shape::Volume) {
                of_shape += &format!(" || image_aniso_ratio({sampler}u) != 0u");
            }
            let looked_at = match access.op {
                ImageOp::CompareZero => format!("s & {}u", !DEPTH_COMPARE_FUNC.1.mask()),
                _ => "s".to_string(),
            };
            before += &format!(
                "uint s = ld({sampler}u);\nif (!image_sampler_run({looked_at}) || !run{of_shape})\n{{\nrefused = 1u;\n}}\n"
            );
        }
        if let (true, Some(sampler)) = (access.op.derives(), access.sampler) {
            refusals.push(LOD_FROM_QUAD);
            before += &format!(
                "else if (image_filters_differ({sampler}u, filter))\n{{\nrefused = 2u;\n}}\n"
            );
        }
        let footprint = refusals.len();
        refusals.push(IMAGE_NOT_GIVEN);
        before += &format!(
            "uint2 dims;\nbool given = image_given({}u, {}u, dims);\nif (refused == 0u && !given)\n{{\nrefused = {}u;\n}}\n",
            traced.image,
            access.texture,
            refusals.len()
        );
        // The host checked the T#, its type and so these fields too; but not
        // that its format is one of this access.
        let t = access.texture;
        let other_format = match access.op {
            ImageOp::CompareZero => Some(format!("!image_compares({t}u)")),
            ImageOp::Atomic(_) => Some(format!(
                "image_field({t}u, IMAGE_FORMAT) != {FORMAT_32_UINT}u"
            )),
            op if op.samples() && texels != Texels::Floats => Some(format!("image_integers({t}u)")),
            _ => None,
        };
        // Nor that it is no cube map's, whose faces no footprint is taken on.
        let sampled_layers = access.op.samples() && access.shape == Shape::Layers;
        let of_cube = sampled_layers && access.op.derives();
        let of_cube = of_cube.then(|| format!("image_cube({t}u)"));
        for other_format in other_format.into_iter().chain(of_cube) {
            refusals.push(TEXTURE_FORM);
            before += &format!(
                "if (refused == 0u && {other_format})\n{{\nrefused = {}u;\n}}\n",
                refusals.len()
            );
        }
        let depth = match access.shape {
            Shape::Line | Shape::Plane => None,
            Shape::Volume => Some(format!(
                "max((image_field({t}u, DEPTH) + 1u) >> image_field({t}u, BASE_LEVEL), 1u)"
            )),
            Shape::Layers => Some(format!(
                "image_field({t}u, DEPTH) + 1u - image_field({t}u, BASE_ARRAY)"
            )),
        };
        // The sides its filter takes, and all three for its footprint.
        let (sides, all_sides) = match depth {
            Some(depth) if access.sampler.is_some() || access.returns => {
                before += &format!("uint3 sides = uint3(dims, {depth});\n");
                ("sides", "sides")
            }
            _ => ("dims", "uint3(dims, 1u)"),
        };
        // A load of no level reads the base level of several. A store through
        // them is not reached: the host gives it no such image
        // (`anaconda_memory::list::shader_view::stored`).
        if access.sampler.is_some() || access.op == ImageOp::LoadLevel {
            before += &format!(
                "uint last = image_field({t}u, LAST_LEVEL) - image_field({t}u, BASE_LEVEL);\n"
            );
        }
        if let Some(sampler) = access.sampler {
            let not_run = if access.op.takes_levels() {
                format!(
                    "image_field({sampler}u, LOD_BIAS_SEC) != 0u || image_field({sampler}u, MIP_FILTER) > MIP_LINEAR"
                )
            } else {
                let moved =
                    LEVEL_MOVED.map(|(at, bits)| format!("(ld({}u) & {bits}u)", sampler + at));
                format!("({}) != 0u", moved.join(" | "))
            };
            before += &format!(
                "if (refused == 0u && last != 0u && ({not_run}))\n{{\nrefused = 1u;\n}}\n"
            );
        }
        let mut place = self.coordinates(&access);
        // A cube map's are found on its faces first, and stay on them.
        let on_face = (sampled_layers && !access.op.derives()).then(|| {
            before += &format!("bool cube = image_cube({t}u);\ns = cube ? IMAGE_HELD : s;\n");
            std::mem::replace(&mut place, "on_face".to_string())
        });
        let given = access.given.map(|reg| self.layout.vgpr(reg));
        let gradients = match access.op.derives() {
            true => self.gradients(&access, traced.coordinates.as_deref()),
            false => None,
        };
        if let (true, None, Some(sampler)) = (access.op.derives(), &gradients, access.sampler) {
            before += &format!(
                "if (refused == 0u && image_chooses({sampler}u, last))\n{{\nrefused = {footprint}u;\n}}\n"
            );
        }
        let mut lanes = match access.op {
            ImageOp::Atomic(_) if access.returns => {
                refusals.push(ATOMIC_RETURN);
                let edges = match access.shape {
                    Shape::Line => "dims.x",
                    _ => sides,
                };
                let refusal = refusals.len();
                format!("if (any({place} >= {edges}))\n{{\nrefused = {refusal}u;\n}}\n")
            }
            ImageOp::Store | ImageOp::Atomic(_) => String::new(),
            ImageOp::Load | ImageOp::LoadLevel => {
                // The host reads 0 past an edge (the D3D11.3 functional
                // specification's `ld`, CREDITS.md).
                let count = access.address.iter().flatten().count();
                let (named, at, level) = match given {
                    // Of a level past the last, past each edge of that one.
                    Some(level) => (
                        format!(
                            "uint level = ld({level}u + lane);\nuint{count} at = {place} | (level <= last ? 0u : {}u);\n",
                            u32::MAX
                        ),
                        "at",
                        "min(level, last)",
                    ),
                    None => (String::new(), place.as_str(), "0"),
                };
                let at = format!("int{}({at}, {level})", count + 1);
                let texel = match texels {
                    Texels::Either | Texels::Counted => format!(
                        "uint4 bits;\n[branch] if (image_integers({t}u))\n{{\nbits = {}.Load({at});\n}}\nelse\n{{\nbits = asuint({image}.Load({at}));\n}}\n",
                        integers_name(&image)
                    ),
                    Texels::Floats => format!("uint4 bits = asuint({image}.Load({at}));\n"),
                };
                named + &texel + &self.texel_loaded(&access)
            }
            _ => {
                refusals.push(float::NAN);
                let nan = refusals.len();
                let loaded = self.texel_loaded(&access);
                let filtered =
                    format!("image_filtered({image}, {place}, {sides}, s, blends, reads, bits)");
                if let (Some(gradients), Some(sampler)) = (gradients, access.sampler) {
                    // A bias is looked at only where there is a level or a tap
                    // to choose, and refused after the footprint.
                    let (biased, bias, run) = match given {
                        Some(bias) => (
                            format!("int bias;\nbool biased = image_given_level(ld({bias}u + lane), {MOST_BIAS:?}f, bias) || !image_chooses({sampler}u, last);\n"),
                            "bias",
                            format!("({filtered} && biased)"),
                        ),
                        None => (String::new(), "0", filtered),
                    };
                    format!(
                        "{gradients}{biased}ImageReads reads;\nuint4 bits;\nif (!image_reads({sampler}u, along_x, along_y, {all_sides}, last, {bias}, reads))\n{{\nrefused = {footprint}u;\n}}\nelse if (!{run})\n{{\nrefused = {nan}u;\n}}\nelse\n{{\n{loaded}}}\n"
                    )
                } else if let (ImageOp::SampleLevel, Some(level), Some(sampler)) =
                    (access.op, given, access.sampler)
                {
                    // Of one level none is looked at.
                    format!(
                        "int lod;\nbool level_given = image_given_level(ld({level}u + lane), {MOST_LEVEL:?}f, lod) || last == 0u;\nImageReads reads = IMAGE_ONE;\nif (last != 0u)\n{{\nimage_levels({sampler}u, lod, last, reads);\n}}\nuint4 bits;\nif (!({filtered} && level_given))\n{{\nrefused = {nan}u;\n}}\nelse\n{{\n{loaded}}}\n"
                    )
                } else if let (ImageOp::CompareZero | ImageOp::GatherZero, Some(sampler)) =
                    (access.op, access.sampler)
                {
                    let (named, plane, slice, inside) = match access.shape {
                        Shape::Layers => (
                            format!("uint3 at = {place};\nuint slice;\nbool layered = image_layer(at.z, sides.z, slice);\n"),
                            "at.xy",
                            "slice, ",
                            " && layered",
                        ),
                        _ => (String::new(), place.as_str(), "", ""),
                    };
                    let over = match access.offset {
                        Some(reg) => self.offsets(reg),
                        None => NO_OFFSET.to_string(),
                    };
                    let bits = match given {
                        Some(reference) => format!(
                            "uint3 compare = uint3(image_field({sampler}u, DEPTH_COMPARE_FUNC), image_field({t}u, IMAGE_FORMAT), ld({reference}u + lane));\nuint4 bits = image_compared({image}, 0u, {slice}corners, w, blends, compare);\n"
                        ),
                        None => {
                            let channel = access.channels().next().unwrap_or_default();
                            format!(
                                "uint4 bits = image_gathered({image}, {slice}corners, {channel}u);\n"
                            )
                        }
                    };
                    format!(
                        "{named}uint4 corners;\nfloat2 w;\nif (!(image_corners({plane}, dims, s, blends, {over}, corners, w){inside}))\n{{\nrefused = {nan}u;\n}}\nelse\n{{\n{bits}{loaded}}}\n"
                    )
                } else if access.shape != Shape::Plane {
                    format!(
                        "ImageReads reads = IMAGE_ONE;\nuint4 bits;\nif (!{filtered})\n{{\nrefused = {nan}u;\n}}\nelse\n{{\n{loaded}}}\n"
                    )
                } else {
                    format!(
                        "uint4 corners;\nfloat2 w;\nif (!image_corners({place}, dims, s, blends, {NO_OFFSET}, corners, w))\n{{\nrefused = {nan}u;\n}}\nelse\n{{\nuint4 bits = image_blended({image}, 0u, corners, w, blends);\n{loaded}}}\n"
                    )
                }
            }
        };
        if let Some(named) = on_face {
            refusals.push(CUBE_COORDINATE);
            lanes = format!(
                "uint3 on_face = {named};\nif (!image_on_face(cube, sides.z, on_face))\n{{\nrefused = {}u;\n}}\nelse\n{{\n{lanes}}}\n",
                refusals.len()
            );
        }
        if !lanes.is_empty() {
            before += &each_unrefused_lane(&lanes);
        }
        let written = match access.op.writes() {
            true => 0,
            false => registers(results(&access).len() as u8, access.narrow).into(),
        };
        let mut commit: String = (0..written)
            .map(|i| {
                format!(
                    "write_loaded({}u, {}u, exec);\n",
                    self.layout.vgpr(access.vdata + i as u8),
                    i * self.layout.lanes()
                )
            })
            .collect();
        match access.op {
            ImageOp::Store => {
                commit = self.texels_stored(&access, &image, &place);
            }
            ImageOp::Atomic(atomic) => {
                commit = self.texel_atomic(&access, atomic, &integers_name(&image), &place);
            }
            _ => {}
        }
        if by_quad {
            commit.insert_str(0, OWN_LANES_ALONE);
        }
        Some(Body {
            compute: format!("uint2 exec = {exec};\nif (nonzero(exec))\n{{\n{before}}}\n"),
            commit,
            refusals,
        })
    }

    /// An image gather (`Wave64::image_gather`): with no lane active
    /// nothing is read. Otherwise an S# with a depth compare stops the
    /// wave (`SAMPLER_FORM`), then, in waves given no assumed result, so
    /// does the gather (`GATHER_NOT_GIVEN`); else each active lane's four
    /// data VGPRs get the assumed value. No image is bound or read, and a
    /// gather is no sample: it sets neither [`Emitter::samples`] nor
    /// [`Emitter::approximate`].
    fn image_gather(&mut self, gather: &ImageGather) -> Body {
        let exec = self.exec();
        let (word, bits) = DEPTH_COMPARE_FUNC;
        let mut refusals = vec![SAMPLER_FORM];
        let mut test = format!(
            "if (((ld({}u) >> {}u) & {}u) != {DEPTH_COMPARE_NEVER}u)\n{{\nrefused = 1u;\n}}\n",
            gather.sampler + word,
            bits.shift,
            bits.mask() >> bits.shift
        );
        // The value written when none is given is never committed: every
        // wave with a lane active has stopped first.
        let value = match self.gather_assumed {
            Some(value) => {
                self.gathers = true;
                value
            }
            None => {
                refusals.push(GATHER_NOT_GIVEN);
                test += "else\n{\nrefused = 2u;\n}\n";
                0
            }
        };
        self.cost.lane_loops += 1;
        let compute = format!(
            "uint2 exec = {exec};\nif (nonzero(exec))\n{{\n{test}}}\n{}",
            each_active_lane(&format!("lane_result[lane] = {value}u;\n"))
        );
        let commit = (0..GATHER_TEXELS)
            .map(|texel| {
                format!(
                    "write_lanes({}u, exec);\n",
                    self.layout.vgpr(gather.vdata + texel)
                )
            })
            .collect();
        Body {
            compute,
            commit,
            refusals,
        }
    }

    /// The size of an image (`Wave64::image_size`), `size`: with no lane active
    /// nothing is read. Otherwise a T# of another type than a 2D image's, or
    /// whose levels are out of order, stops the wave (`TEXTURE_FORM`); else
    /// each active lane gets its level's sides, 0 past the last one, and the
    /// number of levels; a null view's ([`Shape::null`]), told by every dword,
    /// has none. No image is bound or read.
    fn image_size(&mut self, size: &ImageSize) -> Body {
        let exec = self.exec();
        let field = |(word, bits): anaconda_wave::image::Field| {
            let mask = bits.mask() >> bits.shift;
            format!(
                "((ld({}u) >> {}u) & {mask}u)",
                size.texture + word,
                bits.shift
            )
        };
        let [first, last, kind, height] = [BASE_LEVEL, LAST_LEVEL, TYPE, HEIGHT].map(field);
        let shift = WIDTH_LO.1.width;
        let width = format!("{} | {} << {shift}u", field(WIDTH_LO), field(WIDTH_HI));
        let level = self.layout.vgpr(size.level);
        let null = (size.texture..).zip(Shape::Plane.null());
        let null: Vec<String> = null
            .map(|(sgpr, word)| format!("ld({sgpr}u) == {word}u"))
            .collect();
        let null = null.join(" && ");
        let channels = (0..CHANNELS).filter(|c| size.dmask >> c & 1 == 1);
        let lane = format!(
            "uint level = ld({level}u + lane);
bool held = level < count;
uint2 sides = (uint2({width}, {height}) + 1u) >> (first + (held ? level : 0u));
uint4 bits = uint4(held ? max(sides, 1u) : uint2(0u, 0u), 0u, count);
{}",
            self.loaded(channels.map(channel))
        );
        self.cost.lane_loops += 1;
        Body {
            compute: format!(
                "uint2 exec = {exec};
if (nonzero(exec))
{{
uint first = {first};
bool null_view = {null};
uint count = null_view ? 0u : {last} + 1u - first;
if ({kind} != {IMG_2D}u || {last} < first)
{{
refused = 1u;
}}
{}}}
",
                each_unrefused_lane(&lane)
            ),
            commit: self.loaded_written(size.vdata, size.dmask.count_ones() as u8),
            refusals: vec![TEXTURE_FORM],
        }
    }

    /// The footprint of lane `lane`'s image sample `access`, `along_x` and
    /// `along_y`, as the interpreter's `Wave64::footprint` takes it: from its
    /// quad's lanes where the wave holds them, else from the attribute channels
    /// `traced` the coordinates are interpolated from and the barycentrics'
    /// derivatives the wave was launched with
    /// (`anaconda_wave::image::derivative`). `None` with neither.
    fn gradients(&mut self, access: &ImageAccess, traced: Option<&[(u8, u8)]>) -> Option<String> {
        let axes = access.shape.axes();
        // An axis the footprint is not of does not change.
        let three = |bits: &mut dyn FnMut(usize) -> String| -> String {
            let of = |axis| {
                if axis < axes {
                    bits(axis)
                } else {
                    "0u".to_string()
                }
            };
            let held: Vec<String> = (0..MOST_COORDINATES).map(of).collect();
            format!("asfloat(uint3({}))", held.join(", "))
        };
        if self.holds_quads() {
            // The quad's lanes are its top left, top right, bottom left and
            // bottom right pixels.
            let [left, right, below] = ["left", "left + 1u", "left + 2u"]
                .map(|lane| three(&mut |axis| self.coordinate(access, axis, lane)));
            return Some(format!(
                "uint left = lane - lane % QUAD_LANES;
float3 at_left = {left};
precise float3 along_x = {right} - at_left;
precise float3 along_y = {below} - at_left;
"
            ));
        }
        let channels = traced?;
        let mut slot = |slot| self.layout.slot(slot);
        let d: Vec<String> = (0..DERIVATIVES as u8)
            .map(|k| format!("ld({}u + lane)", slot(Slot::Derivative(k))))
            .collect();
        let [p10, p20] = [Param::P10, Param::P20].map(|param| {
            three(&mut |axis| {
                let (attr, chan) = channels[axis];
                format!("ld({}u + lane)", slot(Slot::Attribute(attr, chan, param)))
            })
        });
        Some(format!(
            "float4 d = asfloat(uint4({}));
float3 p10 = {p10};
float3 p20 = {p20};
precise float3 along_x = p10 * d.x + p20 * d.y;
precise float3 along_y = p10 * d.z + p20 * d.w;
",
            d.join(", ")
        ))
    }

    /// An EXP instruction: its fields, EXEC and each source's lanes are
    /// recorded in its target's slot, unless the target was exported or
    /// its kind is done.
    fn exported(&mut self, inst: &Instruction) -> Option<Body> {
        let plan = Plan::of(inst).ok()?;
        self.cost.lane_loops += 1;
        let slot = self.layout.slot(Slot::Export(plan.how.target));
        let done = done_bit(plan.kind);
        let exec = self.exec();
        let compute = format!(
            "uint2 exec = {exec};\nif (ld({slot}u) != 0u || (ld({EXPORTS_DONE}u) & {done}u) != 0u)\n{{\nrefused = 1u;\n}}\n"
        );
        let mut commit = format!(
            "st({slot}u, {}u);\nstore_pair({}u, exec);\n",
            ExportFlags::of(&plan.how),
            slot + ExportSlot::LANES_AT
        );
        for (index, source) in plan.sources.iter().enumerate() {
            let at = self.layout.export_value(slot, index, 0);
            commit += &match source {
                Some(reg) => format!("export_lanes({at}u, {}u, exec);\n", self.layout.vgpr(*reg)),
                None => format!("export_lanes({at}u, 0u, uint2(0u, 0u));\n"),
            };
        }
        if plan.how.done {
            commit += &format!("st({EXPORTS_DONE}u, ld({EXPORTS_DONE}u) | {done}u);\n");
        }
        Some(Body {
            compute,
            commit,
            refusals: vec![REPEATED],
        })
    }

    /// The first dword of VGPR operand `op`'s lanes.
    fn vgpr(&mut self, op: &Operand) -> Option<usize> {
        Some(self.layout.vgpr(vgpr(op).ok()?))
    }

    /// A VOP1, VOP2, VOPC, VOP3 or VOP3P instruction.
    fn vector(&mut self, at: usize, inst: &Instruction, name: &str) -> Option<Body> {
        match name {
            "v_nop" => Some(Body::default()),
            "v_readlane_b32" => self.read_lane(inst),
            "v_readfirstlane_b32" => self.read_first_lane(inst),
            "v_writelane_b32" => self.write_lane(inst),
            INDEXED_SOURCE => self.move_indexed(inst, true),
            INDEXED_DESTINATION => self.move_indexed(inst, false),
            "v_permlane16_b32" => self.permute_rows(inst, false),
            "v_permlanex16_b32" => self.permute_rows(inst, true),
            SWAP => self.swap(inst),
            _ if mix::result(name).is_some() => self.mix(at, inst, name),
            _ if double::op(name).is_some() => self.double(inst, name),
            _ if WIDE_SHIFTS.iter().any(|(n, _)| *n == name) => self.shift_wide(inst, name),
            _ => {
                let (op, writes_exec) = lanewise(name)?;
                match op {
                    Lanewise::Half(_) => self.mix(at, inst, name),
                    Lanewise::WideCompare(_) => {
                        self.compare_wide(inst, compared(name)?, writes_exec)
                    }
                    _ => self.lanewise(at, inst, name, op, writes_exec),
                }
            }
        }
    }

    /// An exchange of two VGPRs in each active lane.
    fn swap(&mut self, inst: &Instruction) -> Option<Body> {
        self.cost.lane_loops += 1;
        let (dst, [src]) = one_destination(inst).ok()?;
        let (dst, src) = (self.vgpr(dst)?, self.vgpr(src)?);
        Some(Body {
            compute: format!("uint2 exec = {};\n", self.exec()),
            commit: each_active_lane(&format!(
                "uint held = ld({dst}u + lane);\nst({dst}u + lane, ld({src}u + lane));\nst({src}u + lane, held);\n"
            )),
            refusals: Vec::new(),
        })
    }

    /// Arithmetic of doubles (`anaconda_wave::double`, double.hlsl): every
    /// active lane computes before any writes the dwords of its result.
    // shortcut: one call an instruction, and a compiler inlines each: 43 sums,
    // what a shader of the title holds on average, took DXC 0.75 s and 85 KB.
    // Give them a unit as single floats have when a pipeline of them is slow.
    fn double(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        self.cost.lane_loops += 1;
        self.approximate.push(inst.info.name);
        self.add_once(DOUBLE);
        let mut compute = format!("uint2 exec = {};\n", self.exec());
        let mut given = String::new();
        for (source, every) in split(inst).1.iter().zip(["every_a", "every_b"]) {
            let pair = self.lane_pair(inst, source, every, &mut compute)?;
            let (abs, neg) = (source.input.abs, source.input.neg);
            given += &match abs || neg {
                true => format!("double_modified({pair}, {abs}, {neg}), "),
                false => format!("{pair}, "),
            };
        }
        let written = double::written(inst).ok()?;
        let dwords = ["result.x", "result.y"].map(String::from);
        let loaded = self.loaded(dwords.into_iter().take(written.len()));
        compute += &each_unrefused_lane(&format!(
            "uint why;\nuint2 result = {name}({given}{TOWARD_ZERO}, why);\nrefused = why;\n{loaded}"
        ));
        Some(Body {
            compute,
            commit: self.loaded_written(*written.first()?, written.len() as u8),
            refusals: double::REFUSALS.to_vec(),
        })
    }

    /// A move in each active lane, M0 added to the VGPR number of its
    /// source, or else of its destination. The first lowering's places are
    /// not in order yet; its text is not kept ([`crate::reached`]).
    fn move_indexed(&mut self, inst: &Instruction, source: bool) -> Option<Body> {
        self.cost.lane_loops += 1;
        self.indexes = true;
        let (dst, [src]) = one_destination(inst).ok()?;
        let named = vgpr(if source { src } else { dst }).ok()?;
        let mut compute = format!("uint2 exec = {};\n", self.exec());
        let value = self.lane_source(inst, src, "every_value", &mut compute)?;
        let dst = self.vgpr(dst)?;
        // An index past every VGPR reaches none.
        let Some(most) = self.vgprs.checked_sub(1 + usize::from(named)) else {
            return Some(Body {
                compute: compute + "refused = nonzero(exec) ? 1u : 0u;\n",
                commit: String::new(),
                refusals: vec![PAST_THE_VGPRS],
            });
        };
        compute += &format!("if (nonzero(exec) && ld({M0}u) > {most}u)\n{{\nrefused = 1u;\n}}\n");
        let index = format!("min(ld({M0}u), {most}u) * HELD");
        let commit = each_active_lane(&match source {
            true => format!(
                "st({dst}u + lane, ld({index} + {}u + lane));\n",
                self.layout.vgpr(named)
            ),
            false => format!("st({dst}u + {index} + lane, {value});\n"),
        });
        Some(Body {
            compute,
            commit,
            refusals: vec![PAST_THE_VGPRS],
        })
    }

    /// What a lane reads of a source of two dwords: the lane's own two, or
    /// the scalar one `before` the lanes names `every`.
    fn lane_pair(
        &mut self,
        inst: &Instruction,
        op: &Operand,
        every: &str,
        before: &mut String,
    ) -> Option<String> {
        Some(match LanePair::of(inst, op).ok()? {
            LanePair::Vgprs(regs) => {
                let [low, high] = regs.map(|reg| self.layout.vgpr(reg));
                format!("uint2(ld({low}u + lane), ld({high}u + lane))")
            }
            LanePair::Scalar(source) => {
                *before += &format!("uint2 {every} = {};\n", value(source, true));
                every.to_string()
            }
        })
    }

    /// A compare of two sources of 64 bits, `name` without its `v_cmp_` or
    /// `v_cmpx_`.
    fn compare_wide(&mut self, inst: &Instruction, name: &str, writes_exec: bool) -> Option<Body> {
        self.cost.lane_loops += 1;
        let (destinations, sources) = split(inst);
        let [a, b] = sources else {
            return None;
        };
        let mut compute = format!("uint2 exec = {};\nuint2 mask = {ZERO};\n", self.exec());
        let a = self.lane_pair(inst, a, "every_a", &mut compute)?;
        let b = self.lane_pair(inst, b, "every_b", &mut compute)?;
        compute += &each_active_lane(&format!(
            "if (cmp_{name}({a}, {b}))\n{{\nmask |= lane_mask(lane);\n}}\n"
        ));
        let mut commit = match destinations.first() {
            Some(dst) => write(inst, dst, "mask")?,
            None => String::new(),
        };
        if writes_exec {
            commit += "store_pair(EXEC, mask);\n";
        }
        Some(Body {
            compute,
            commit,
            refusals: Vec::new(),
        })
    }

    /// A shift of a 64-bit value: each active lane's two dwords, both read
    /// before either is written, as they may be the same registers.
    fn shift_wide(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        self.cost.lane_loops += 1;
        let (dst, [count, shifted]) = one_destination(inst).ok()?;
        let [low, high] = vgpr_pair(dst).ok()?.map(|reg| self.layout.vgpr(reg));
        let mut compute = format!("uint2 exec = {};\n", self.exec());
        let count = self.lane_source(inst, count, "every_count", &mut compute)?;
        let pair = self.lane_pair(inst, shifted, "every_value", &mut compute)?;
        Some(Body {
            compute,
            commit: each_active_lane(&format!(
                "uint2 shifted = {name}({count}, {pair});\nst({low}u + lane, shifted.x);\nst({high}u + lane, shifted.y);\n"
            )),
            refusals: Vec::new(),
        })
    }

    /// A lane-wise instruction: every active lane computes, then the mask
    /// destination, the VGPR destination and EXEC are written, in that
    /// order.
    fn lanewise(
        &mut self,
        at: usize,
        inst: &Instruction,
        name: &str,
        op: Lanewise,
        writes_exec: bool,
    ) -> Option<Body> {
        self.cost.lane_loops += 1;
        if rests_on_half_mode(name) {
            self.approximate.push(inst.info.name);
        }
        let (destinations, sources) = split(inst);
        let is_vgpr = |o: &&Operand| matches!(o.value, Value::Vgpr { .. });
        let vector_dst = destinations.iter().find(is_vgpr);
        let third = op.third_value(vector_dst, sources);
        let vector_dst = match vector_dst {
            Some(dst) => Some(self.vgpr(dst)?),
            None => None,
        };
        let mask_dst = destinations.iter().find(|o| !is_vgpr(o));

        // A third value is a lane's, not a mask.
        let mask_in = match sources.get(MASK_SOURCE) {
            Some(mask) if op.third().is_none() => read(inst, mask)?,
            _ => ZERO.to_string(),
        };
        let exec = self.exec();
        let mut compute = format!(
            "uint2 exec = {exec};\nuint2 mask_in = {mask_in};\nuint2 mask = {ZERO};\nuint2 written = {ZERO};\n"
        );
        let mut rest =
            [(sources.get(1), "every_b"), (third, "every_c")].map(|(source, every)| match source {
                Some(source) => self.lane_source(inst, source, every, &mut compute),
                None => Some("0u".to_string()),
            });
        let (b, c) = (rest[0].take()?, rest[1].take()?);
        let writes_mask = mask_dst.is_some() || writes_exec;
        let fetch = self.source0(at, inst, sources.first()?, &mut compute)?;
        // SDWA's fields (`anaconda_wave::sdwa`), on lane-wise integer
        // opcodes and compares and the conversions of an integer to a float,
        // of a float to an integer and between float sizes only: the
        // interpreter refuses it elsewhere. A half float result has them without SDWA, and so do
        // the sources of `v_pack_b32_f16`, by op_sel, and a 16-bit shift, a
        // packed one those of two words each.
        let sub_dword = SubDword::of(inst, op).ok()?;
        let selects = sub_dword.map_or(String::new(), |sub| {
            let [(a, a_sext), (b, b_sext)] = sub.sources;
            match sub.high {
                Some(high) => words_read("a", [a, high[0]]) + &words_read("b", [b, high[1]]),
                None => sdwa_read("a", a, a_sext) + &sdwa_read("b", b, b_sext),
            }
        });
        let placed = |value: String| match (sub_dword, vector_dst) {
            (Some(sub), Some(first)) => sdwa_place(&value, sub, &format!("ld({first}u + lane)")),
            _ => value,
        };

        let result =
            |call: &str| format!("lane_result[lane] = {call};\nwritten |= lane_mask(lane);\n");
        let carried = "if (carry)\n{\nmask |= lane_mask(lane);\n}\n";
        let apply = match op {
            Lanewise::Value(_) => result(&placed(format!("{name}(a, b)"))),
            Lanewise::Words(_) => format!(
                "uint value = {name}(a, b);\n{}",
                result(&placed("value".to_string()))
            ),
            Lanewise::ToHalf => format!(
                "uint value = {name}(a, {TOWARD_ZERO});\n{}",
                result(&placed("value".to_string()))
            ),
            Lanewise::OfHalf => result(&placed(format!("{name}(a)"))),
            Lanewise::Three(_) => result(&format!("{name}(a, b, {c})")),
            Lanewise::Numbered(_) => result(&format!("{name}(lane, a, b)")),
            Lanewise::Checked(..) => format!(
                "if ({name}_refuses(a, b))\n{{\nrefused = 1u;\n}}\nelse\n{{\n{}}}\n",
                result(&format!("{name}(a, b)"))
            ),
            Lanewise::Compare(_) => {
                let condition = compared(name)?;
                format!("if (cmp_{condition}(a, b))\n{{\nmask |= lane_mask(lane);\n}}\n")
            }
            Lanewise::CarryOut(_) => {
                format!(
                    "bool carry;\n{}{carried}",
                    result(&format!("{name}(a, b, carry)"))
                )
            }
            Lanewise::CarryIn(_) => format!(
                "bool carry;\n{}{carried}",
                result(&format!("{name}(a, b, lane_bit(mask_in, lane), carry)"))
            ),
            Lanewise::Select => result("lane_bit(mask_in, lane) ? b : a"),
            Lanewise::Float(float) => {
                let output = float::Output::of(inst);
                let before = fetch.refusal.iter().count();
                let called = base_name(inst.info.name);
                let gather = self.float_gather(inst, called, &float, output, &c, (before, 0));
                format!(
                    "{gather}if (why == 0u)\n{{\n{}}}\n",
                    result(&placed("value".to_string()))
                )
            }
            Lanewise::FloatCompare(relations) | Lanewise::HalfCompare(relations) => {
                let compared = match op {
                    Lanewise::HalfCompare(_) => "widened_half(a), widened_half(b)",
                    _ => "a, b",
                };
                format!(
                    "uint why;\nif (float_compare({relations}u, {compared}, why))\n{{\nmask |= lane_mask(lane);\n}}\n{}",
                    float_refusal(float::compare_refusals(relations), 0)
                )
            }
            // Lowered by `Emitter::mix` and `Emitter::compare_wide`.
            Lanewise::Half(_) | Lanewise::WideCompare(_) => return None,
            Lanewise::Class => format!(
                "uint why;\nif (float_class(a, b, why))\n{{\nmask |= lane_mask(lane);\n}}\n{}",
                float_refusal(&[float::DENORMAL], 0)
            ),
        };
        let run = format!("uint b = {b};\n{selects}{apply}");
        let lane = match (fetch.guarded, writes_mask) {
            (false, _) => format!("{}{run}", fetch.lines),
            (true, false) => format!("{}if (have)\n{{\n{run}}}\n", fetch.lines),
            (true, true) => format!(
                "{}if (have)\n{{\n{run}}}\nelse\n{{\nrefused = 1u;\n}}\n",
                fetch.lines
            ),
        };
        compute += &each_active_lane(&lane);

        let mut commit = String::new();
        if let Some(dst) = mask_dst {
            commit += &write(inst, dst, "mask")?;
        }
        if let Some(first) = vector_dst {
            commit += &format!("write_lanes({first}u, written);\n");
        }
        if writes_exec {
            commit += "store_pair(EXEC, mask);\n";
        }
        // A lane DPP16 disables has no mask bit to give; DPP8 disables none.
        let disabled = (fetch.guarded && writes_mask).then_some(MASK_BIT_OF_DISABLED_LANE);
        // Only float arithmetic's may come beside DPP's own: the
        // interpreter refuses DPP on the others that refuse a value.
        let unestablished = match op {
            Lanewise::Checked(_, refusal) => vec![refusal],
            Lanewise::Float(float) => float.stops(float::Output::of(inst)),
            Lanewise::FloatCompare(relations) | Lanewise::HalfCompare(relations) => {
                float::compare_refusals(relations).to_vec()
            }
            Lanewise::Class => vec![float::DENORMAL],
            _ => Vec::new(),
        };
        Some(Body {
            compute,
            commit,
            refusals: fetch
                .refusal
                .or(disabled)
                .into_iter()
                .chain(unestablished)
                .collect(),
        })
    }

    /// Half-float arithmetic, or of half floats and single ones together
    /// (`anaconda_wave::mix`): each source read whole; then, for each value
    /// it gives, the parts of them it reads widened, their abs and neg, and
    /// the float unit's operation on those, clamped where the instruction
    /// says and rounded into a word for a half-float result. DPP moves the
    /// first source.
    fn mix(&mut self, at: usize, inst: &Instruction, name: &str) -> Option<Body> {
        let plan = mix::Plan::of(inst, name).ok()?;
        self.cost.lane_loops += 1;
        let (destinations, _) = split(inst);
        let first = self.vgpr(destinations.first()?)?;
        let exec = self.exec();
        let mut compute = format!("uint2 exec = {exec};\nuint2 written = {ZERO};\n");
        let mut sources = Vec::new();
        let everies = ["every_a", "every_b", "every_c"];
        let moved = match inst.modifiers {
            Modifiers::Dpp16(_) | Modifiers::Dpp8(_) => {
                Some(self.source0(at, inst, plan.sources.first()?, &mut compute)?)
            }
            _ => None,
        };
        for (place, (source, every)) in plan.sources.iter().zip(everies).enumerate() {
            sources.push(match (&moved, place) {
                (Some(_), 0) => "moved".to_string(),
                _ => self.lane_source(inst, source, every, &mut compute)?,
            });
        }
        let stopped = moved.as_ref().and_then(|moved| moved.refusal);
        if plan.op.basis == Basis::Exact {
            // Its half denormals rest on the mode all the same.
            self.approximate.push(inst.info.name);
        }
        let output = float::Output::of(inst);
        let old = format!("ld({first}u + lane)");
        let before = stopped.iter().count();
        let mut lane = String::new();
        for (word, value) in plan.values.iter().enumerate() {
            let read = value.reads.iter().zip(&sources);
            let mut read: Vec<String> = read
                .map(|((part, input), bits)| {
                    let single = match part {
                        Part::Single => bits.to_string(),
                        Part::LowHalf => format!("widened_half({bits})"),
                        Part::HighHalf => format!("widened_half({bits} >> 16u)"),
                    };
                    format!("float_modified({single}, {}, {})", input.abs, input.neg)
                })
                .collect();
            read.resize(everies.len(), "0u".to_string());
            let gather = self.float_gather(
                inst,
                plan.called,
                &plan.op,
                output,
                &read[2],
                (before, word),
            );
            let placed = |old: &str| {
                value.written.map_or("value".to_string(), |written| {
                    let rounded = format!("half_rounded(value, {TOWARD_ZERO})");
                    sdwa_place(&rounded, written, old)
                })
            };
            let run = format!("uint a = {};\nuint b = {};\n{gather}", read[0], read[1]);
            lane += &match plan.values.len() {
                1 => format!(
                    "{run}if (why == 0u)\n{{\nlane_result[lane] = {};\nwritten |= lane_mask(lane);\n}}\n",
                    placed(&old)
                ),
                _ => format!(
                    "{{\n{run}if (why == 0u)\n{{\nwords = {};\n}}\n}}\n",
                    placed("words")
                ),
            };
        }
        if plan.values.len() > 1 {
            lane = format!("uint words = {old};\n{lane}lane_result[lane] = words;\nwritten |= lane_mask(lane);\n");
        }
        if let Some(moved) = moved {
            let have = if moved.guarded { "have" } else { "true" };
            lane = format!(
                "{}uint moved = a;\nif ({have})\n{{\n{lane}}}\n",
                moved.lines
            );
        }
        compute += &each_active_lane(&lane);
        Some(Body {
            compute,
            commit: format!("write_lanes({first}u, written);\n"),
            refusals: stopped.into_iter().chain(plan.op.stops(output)).collect(),
        })
    }

    /// The lane text that asks the float unit for float opcode `name`
    /// (run as the function `FLOAT_ALIASES` names for it) of `a` and `b`,
    /// declared before it, and `c`, and on the case's second run gives
    /// `value` and `why`, as `output` leaves it, with its refusals
    /// numbered after the body's first `before`; they are the lane's value
    /// number `word`. One call of each float
    /// function in the program, in the float unit: FXC inlines every
    /// call, and run 128's 17 inlined fused multiply-adds took 10 s to
    /// compile. A result that is not established is recorded
    /// ([`Emitter::approximate`]).
    fn float_gather(
        &mut self,
        inst: &Instruction,
        name: &'static str,
        float: &float::Op,
        output: float::Output,
        c: &str,
        (before, word): (usize, usize),
    ) -> String {
        if word == 0 && (float.basis != Basis::Exact || output.omod != 0) {
            self.approximate.push(inst.info.name);
        }
        let mut after = String::new();
        for (runs, call) in [
            (
                output.omod != 0,
                format!("float_output(value, {}u, why)", output.omod),
            ),
            (output.clamp, "float_clamp(value, why)".to_string()),
        ] {
            if runs {
                after += &format!("if (why == 0u)\n{{\nvalue = {call};\n}}\n");
            }
        }
        let called = crate::FLOAT_ALIASES
            .iter()
            .find(|(alias, _)| *alias == name)
            .map_or(name, |(_, called)| *called);
        let number = match self.float_ops.iter().position(|op| *op == called) {
            Some(place) => place + 1,
            None => {
                self.float_ops.push(called);
                self.float_ops.len()
            }
        };
        self.float_pass = Some((number, word + 1));
        self.float_words = self.float_words.max(word + 1);
        // A lane's place among the values of each kind ([`crate::float_unit`]).
        let place = |values: usize| match values {
            0 => "lane".to_string(),
            1 => "HELD + lane".to_string(),
            _ => format!("{values}u * HELD + lane"),
        };
        let out = place(word);
        let [a, b, source_c] = [0, 1, 2].map(|source| place(FLOAT_SOURCES * word + source));
        format!(
            "uint c = {c};\nuint why = 0u;\nuint value = 0u;\nif (float_given)\n{{\nvalue = float_out[{out}];\nwhy = float_why[{out}];\n}}\nelse\n{{\nfloat_in[{a}] = a;\nfloat_in[{b}] = b;\nfloat_in[{source_c}] = c;\nfloat_lanes |= lane_mask(lane);\n}}\n{after}{}",
            float_refusal(&float.stops(output), before)
        )
    }

    /// What `op` gives a lane, as an expression in the lane loop, with
    /// the operand's abs and neg (a float opcode's), which act on the sign
    /// of a half float for a half-float operand. A scalar is read
    /// once, before the loop, into `every`.
    fn lane_source(
        &mut self,
        inst: &Instruction,
        op: &Operand,
        every: &str,
        before: &mut String,
    ) -> Option<String> {
        let bits = match LaneSource::of(inst, op).ok()? {
            LaneSource::Vgpr(reg) => format!("ld({}u + lane)", self.layout.vgpr(reg)),
            LaneSource::Scalar(source) => {
                *before += &format!("uint {every} = {}.x;\n", value(source, false));
                every.to_string()
            }
        };
        let (abs, neg) = (op.input.abs, op.input.neg);
        Some(match op.consts.literal {
            _ if !abs && !neg => bits,
            LiteralClass::F16 => format!("(float_modified({bits} << 16u, {abs}, {neg}) >> 16u)"),
            _ => format!("float_modified({bits}, {abs}, {neg})"),
        })
    }

    /// Source 0 of a lane, moved across lanes by DPP16 or DPP8.
    fn source0(
        &mut self,
        at: usize,
        inst: &Instruction,
        src0: &Operand,
        before: &mut String,
    ) -> Option<Fetch> {
        match &inst.modifiers {
            Modifiers::Dpp16(dpp) => {
                self.cost.cross_lane += 1;
                let ctrl = dpp16_ctrl(dpp).ok()?;
                let first = self.vgpr(src0)?;
                let row = (0..ROW_LANES).map(|lane| dpp16_source(ctrl, lane));
                let table = self.table(at, row);
                // A source is invalid outside the row, or inactive without
                // `fi`; an invalid one reads 0 with `bound_ctrl` and
                // otherwise disables the lane's write.
                let active = if dpp.fi {
                    ""
                } else {
                    " && lane_bit(exec, source)"
                };
                let (row_mask, bank_mask, bound_ctrl) =
                    (dpp.row_mask, dpp.bank_mask, dpp.bound_ctrl);
                Some(Fetch {
                    lines: format!(
                        "bool have = (({row_mask}u >> (lane / ROW_LANES)) & 1u) != 0u
    && (({bank_mask}u >> (lane % ROW_LANES / BANK_LANES)) & 1u) != 0u;
uint a = 0u;
if (have)
{{
uint from = {table}[lane % ROW_LANES];
uint source = lane - lane % ROW_LANES + from % ROW_LANES;
if (from != NO_LANE{active})
{{
a = ld({first}u + source);
}}
else
{{
have = {bound_ctrl};
}}
}}
"
                    ),
                    guarded: true,
                    refusal: None,
                })
            }
            Modifiers::Dpp8(dpp) => {
                self.cost.cross_lane += 1;
                let first = self.vgpr(src0)?;
                let table = self.table(at, dpp.lanes.iter().map(|l| Some(usize::from(*l))));
                let inactive = if dpp.fi {
                    ""
                } else {
                    "if (refused == 0u && !lane_bit(exec, source))\n{\nrefused = 1u;\n}\n"
                };
                Some(Fetch {
                    lines: format!(
                        "uint source = lane - lane % DPP8_LANES + {table}[lane % DPP8_LANES];\n{inactive}uint a = ld({first}u + source);\n"
                    ),
                    guarded: false,
                    refusal: (!dpp.fi).then_some(DPP8_INACTIVE_SOURCE),
                })
            }
            _ => {
                let a = self.lane_source(inst, src0, "every_a", before)?;
                Some(Fetch {
                    lines: format!("uint a = {a};\n"),
                    guarded: false,
                    refusal: None,
                })
            }
        }
    }

    /// Declares the lane pattern of the instruction at `at` as a constant
    /// array (`None`: no source lane) and gives its name.
    fn table(&mut self, at: usize, lanes: impl Iterator<Item = Option<usize>>) -> String {
        let entries: Vec<String> = lanes
            .map(|lane| match lane {
                Some(lane) => format!("{lane}u"),
                None => "NO_LANE".to_string(),
            })
            .collect();
        let name = format!("lanes_at_{at}");
        self.tables += &format!(
            "static const uint {name}[{}] = {{ {} }};\n",
            entries.len(),
            entries.join(", ")
        );
        name
    }

    /// `v_readlane_b32`: one lane's VGPR value, whatever EXEC holds. The
    /// lane select is taken modulo the wave's lanes.
    fn read_lane(&mut self, inst: &Instruction) -> Option<Body> {
        self.cost.cross_lane += 1;
        let (dst, [src, select]) = one_destination(inst).ok()?;
        let (first, select) = (self.vgpr(src)?, read(inst, select)?);
        Some(Body {
            compute: format!("uint2 value = uint2(ld({first}u + {select}.x % LANES), 0u);\n"),
            commit: write(inst, dst, "value")?,
            refusals: Vec::new(),
        })
    }

    /// `v_readfirstlane_b32`: the VGPR value of the lowest active lane, or
    /// of lane 0 when no lane is active. The read stays inside the lanes
    /// held: a wave with a lane active beyond them is refused, but only
    /// after this has run.
    fn read_first_lane(&mut self, inst: &Instruction) -> Option<Body> {
        self.cost.cross_lane += 1;
        let (dst, [src]) = one_destination(inst).ok()?;
        let first = self.vgpr(src)?;
        let exec = self.exec();
        Some(Body {
            compute: format!(
                "uint2 value = uint2(ld({first}u + min(first_lane({exec}), HELD - 1u)), 0u);\n"
            ),
            commit: write(inst, dst, "value")?,
            refusals: Vec::new(),
        })
    }

    /// `v_writelane_b32`: a scalar into one lane, whatever EXEC holds.
    fn write_lane(&mut self, inst: &Instruction) -> Option<Body> {
        self.cost.cross_lane += 1;
        let (dst, [scalar, select]) = one_destination(inst).ok()?;
        let (first, scalar, select) = (self.vgpr(dst)?, read(inst, scalar)?, read(inst, select)?);
        Some(Body {
            compute: format!("uint value = {scalar}.x;\nuint select = {select}.x % LANES;\n"),
            commit: format!("st({first}u + select, value);\n"),
            refusals: Vec::new(),
        })
    }

    /// `v_permlane16_b32` and `v_permlanex16_b32` (`across`): each active
    /// lane reads the lane its select names, in its own row or the half's
    /// other row. op_sel bit 0 (`fi`) reads inactive lanes; otherwise an
    /// inactive source reads 0 with op_sel bit 1 (`bound_ctrl`) and leaves
    /// the destination as it was without. That bit 3 does nothing is assumed
    /// ([`PERMLANE_WITH_FI`]), so counted approximate.
    fn permute_rows(&mut self, inst: &Instruction, across: bool) -> Option<Body> {
        self.cost.lane_loops += 1;
        self.cost.cross_lane += 1;
        let Modifiers::Vop3 { op_sel, .. } = inst.modifiers else {
            return None;
        };
        if op_sel & PERMLANE_WITH_FI != 0 {
            self.approximate.push(inst.info.name);
        }
        let (dst, [src, low, high]) = one_destination(inst).ok()?;
        let (dst, src) = (self.vgpr(dst)?, self.vgpr(src)?);
        let (low, high) = (read(inst, low)?, read(inst, high)?);
        let other_row = if across { "ROW_LANES" } else { "0u" };
        let take =
            format!("lane_result[lane] = ld({src}u + source);\nwritten |= lane_mask(lane);\n");
        let zero = "lane_result[lane] = 0u;\nwritten |= lane_mask(lane);\n";
        let gather = match (op_sel & PERMLANE_FI != 0, op_sel & PERMLANE_BOUND_CTRL != 0) {
            (true, _) => take,
            (false, true) => {
                format!("if (lane_bit(exec, source))\n{{\n{take}}}\nelse\n{{\n{zero}}}\n")
            }
            (false, false) => format!("if (lane_bit(exec, source))\n{{\n{take}}}\n"),
        };
        let lane = format!(
            "uint position = lane % ROW_LANES;
uint select = shift_right_64(selects, position * PERMLANE_SELECT_BITS).x % ROW_LANES;
uint source = ((lane - position) ^ {other_row}) + select;
{gather}"
        );
        let exec = self.exec();
        Some(Body {
            compute: format!(
                "uint2 exec = {exec};\nuint2 selects = uint2({low}.x, {high}.x);\nuint2 written = {ZERO};\n{}",
                each_active_lane(&lane)
            ),
            commit: format!("write_lanes({dst}u, written);\n"),
            refusals: Vec::new(),
        })
    }

    /// A DS instruction that moves data between lanes without LDS memory.
    fn data_share(&mut self, at: usize, inst: &Instruction, name: &str) -> Option<Body> {
        let Modifiers::Ds { gds: false, .. } = inst.modifiers else {
            return None;
        };
        // Reached only in a group's waves (`Wave64::group_refusal`).
        if let Ok(access) = Access::of(inst, name) {
            return Some(self.lds_access(inst, &access));
        }
        let offset = inst.modifiers.ds_offset().unwrap_or_default();
        self.cost.lane_loops += 1;
        self.cost.cross_lane += 1;
        match name {
            "ds_swizzle_b32" => self.swizzle(at, inst, offset),
            "ds_bpermute_b32" => self.backward_permute(inst, offset),
            "ds_permute_b32" => self.forward_permute(inst, offset),
            _ => None,
        }
    }

    /// `s_barrier` in a group's wave: the wave goes on to `next` once its
    /// group's other waves are at a barrier or done (the compute group
    /// entry, `Lowered::compute_waves`), so it leaves `run()` there. A
    /// wave run alone, which writes memory its group may read, is refused
    /// there by the interpreter (`Wave64::writable_refusal`).
    fn barrier_pause(
        &mut self,
        at: usize,
        inst: &Instruction,
        next: usize,
        successors: &mut Vec<usize>,
    ) -> String {
        successors.push(next);
        if self.barriers.is_empty() {
            self.tables += &format!(
                "\n// A wave of the group waits at a barrier (§12.4 step 35).\nstatic const uint AT_BARRIER = {}u;\n",
                Status::AT_BARRIER
            );
        }
        self.barriers
            .push((next, refused(self.program, at, inst, SHARED_BARRIER)));
        format!("go = {next}u;\nstop = AT_BARRIER;\n")
    }

    /// An LDS instruction (`anaconda_wave::lds`) on the group's `lds`:
    /// every active lane's places checked, lowest lane first, by
    /// `lds_place`, which numbers the refusals as
    /// [`Access::place_refusals`]; then
    /// each lane, in ascending order, reads all it reads before any VGPR
    /// is written, or writes, or runs its atomic, whose returns are
    /// written once every lane has run. The lane order is the
    /// interpreter's choice, so an instruction it can decide a result of
    /// ([`Access::ordered`]) is counted approximate, as a store is.
    // shortcut: counted for every such instruction, not only where two
    // lanes meet at a dword, as `lane_write` counts it.
    fn lds_access(&mut self, inst: &Instruction, access: &Access) -> Body {
        self.cost.lane_loops += 1;
        if !self.lds {
            self.lds = true;
            let dwords = self.lds_dwords.expect("a group's waves");
            self.tables += &lds_functions(dwords);
        }
        if access.ordered() {
            self.approximate.push(inst.info.name);
        }
        let reads = access.op != lds::Op::Write;
        let refusals = access.place_refusals();
        let bytes = access.word.map_or(DWORD_BYTES, |_| WORD_BYTES);
        let address = self.layout.vgpr(access.address);
        let offsets = &access.offsets[..access.dwords];
        let address = format!("uint address = ld({address}u + lane);\n");
        let mut check = address.clone();
        for (i, offset) in offsets.iter().enumerate() {
            check += &format!(
                "uint why{i} = lds_place(address, {offset}u, {bytes}u, {reads});\nif (why{i} != 0u && refused == 0u)\n{{\nrefused = why{i};\n}}\n"
            );
        }
        let exec = self.exec();
        let compute = format!("uint2 exec = {exec};\n{}", each_active_lane(&check));
        let index = |offset: &u32| format!("(address + {offset}u) / DWORD_BYTES");
        let byte = format!("address + {}u", offsets[0]);
        let mut lane = address;
        let mut commit = String::new();
        match access.op {
            lds::Op::Read => {
                let first = self.layout.vgpr(access.registers[0]);
                for (i, offset) in offsets.iter().enumerate() {
                    let read = match access.word {
                        None => format!("lds[{}]", index(offset)),
                        Some(Word::Low) => self.lds_word("lds_word", &byte),
                        Some(Word::High) => format!(
                            "{} << 16u | (ld({first}u + lane) & 0xffffu)",
                            self.lds_word("lds_word", &byte)
                        ),
                    };
                    lane += &format!("lane_loaded[{i}u * HELD + lane] = {read};\n");
                }
                commit += &each_active_lane(&lane);
                for i in 0..access.dwords {
                    let dst = self.layout.vgpr(access.registers[0] + i as u8);
                    commit += &format!("write_loaded({dst}u, {i}u * HELD, exec);\n");
                }
            }
            lds::Op::Write => {
                for (offset, reg) in offsets.iter().zip(access.registers) {
                    let data = format!("ld({}u + lane)", self.layout.vgpr(reg));
                    lane += &match access.word {
                        None => format!("lds_store({}, {data});\n", index(offset)),
                        Some(word) => {
                            let data = match word {
                                Word::Low => format!("{data} & 0xffffu"),
                                Word::High => format!("{data} >> 16u"),
                            };
                            let store = self.lds_word("lds_store_word", &format!("{byte}, {data}"));
                            format!("{store};\n")
                        }
                    };
                }
                commit += &each_active_lane(&lane);
            }
            lds::Op::Atomic(atomic) => {
                let function = self.lds_atomic_function(atomic);
                let [value, compare] = access.registers.map(|reg| self.layout.vgpr(reg));
                // Kept even where no VGPR takes it: FXC does not finish a
                // program that calls one function with its result and without.
                lane += &format!(
                    "lane_result[lane] = {function}({}, ld({value}u + lane), ld({compare}u + lane));\n",
                    index(&offsets[0])
                );
                commit += &each_active_lane(&lane);
                if let Some(returned) = access.returned {
                    let dst = self.layout.vgpr(returned);
                    commit += &format!("write_lanes({dst}u, exec);\n");
                }
            }
        }
        Body {
            compute,
            commit,
            refusals,
        }
    }

    /// A call, with `given`, of `name`: `lds_word`, which gives the word at
    /// a byte of the group's `lds`, or `lds_store_word`, which writes one
    /// and marks it written. It is added to the program's tables the first
    /// time an instruction needs it.
    fn lds_word(&mut self, name: &str, given: &str) -> String {
        let (declaration, body) = match name {
            "lds_word" => (
                "uint lds_word(uint byte)",
                "return lds[byte / DWORD_BYTES] >> (byte % DWORD_BYTES * 8u) & 0xffffu;\n",
            ),
            _ => (
                "void lds_store_word(uint byte, uint word)",
                "uint index = byte / DWORD_BYTES;\nuint shift = byte % DWORD_BYTES * 8u;\nlds[index] = (lds[index] & ~(0xffffu << shift)) | word << shift;\nlds_written[index / LDS_MARKED] |= lds_words(byte, 2u);\n",
            ),
        };
        if !self.tables.contains(declaration) {
            self.tables += &format!("\n{declaration}\n{{\n{body}}}\n");
        }
        format!("{name}({given})")
    }

    /// The name of the function that runs `atomic` on dword `index` of the
    /// group's `lds` and gives the dword as it was, added to the program's
    /// tables the first time an instruction needs it. Plain code, not the
    /// interlocked calls of [`Emitter::atomic_function`]: one host thread
    /// runs the whole group, so nothing else writes its `lds`.
    fn lds_atomic_function(&mut self, atomic: Atomic) -> String {
        let result = match atomic {
            Atomic::Swap => "value",
            Atomic::CmpSwap => "old == compare ? value : old",
            Atomic::Add => "old + value",
            Atomic::Sub => "old - value",
            Atomic::Smin => "asuint(min(asint(old), asint(value)))",
            Atomic::Umin => "min(old, value)",
            Atomic::Smax => "asuint(max(asint(old), asint(value)))",
            Atomic::Umax => "max(old, value)",
            Atomic::And => "old & value",
            Atomic::Or => "old | value",
            Atomic::Xor => "old ^ value",
        };
        let name = format!("lds_{}", format!("{atomic:?}").to_lowercase());
        let declaration = format!("uint {name}(uint index, uint value, uint compare)");
        if !self.tables.contains(&declaration) {
            self.tables += &format!(
                "\n{declaration}\n{{\nuint old = lds[index];\nlds[index] = {result};\nreturn old;\n}}\n"
            );
        }
        name
    }

    /// `ds_swizzle_b32`: each active lane reads the lane of its half the
    /// pattern names; an inactive source reads 0.
    fn swizzle(&mut self, at: usize, inst: &Instruction, offset: u16) -> Option<Body> {
        let pattern = swizzle_pattern(offset).ok()?;
        let (dst, [src]) = one_destination(inst).ok()?;
        let (dst, src) = (self.vgpr(dst)?, self.vgpr(src)?);
        let half = (0..HALF_LANES).map(|lane| Some(swizzle_source(pattern, lane)));
        let table = self.table(at, half);
        let lane = format!(
            "uint source = lane - lane % HALF_LANES + {table}[lane % HALF_LANES];
lane_result[lane] = lane_bit(exec, source) ? ld({src}u + source) : 0u;
written |= lane_mask(lane);
"
        );
        Some(gathered(self.exec(), dst, &each_active_lane(&lane), None))
    }

    /// `ds_bpermute_b32`: each active lane reads the lane its address names
    /// (`(address + offset) / 4`, modulo 64); an inactive source reads 0.
    fn backward_permute(&mut self, inst: &Instruction, offset: u16) -> Option<Body> {
        let (dst, [address, data]) = one_destination(inst).ok()?;
        let (dst, address, data) = (self.vgpr(dst)?, self.vgpr(address)?, self.vgpr(data)?);
        let lane = format!(
            "{}else
{{
lane_result[lane] = lane_bit(exec, named) ? ld({data}u + named) : 0u;
written |= lane_mask(lane);
}}
",
            named_lane(inst, address, offset)
        );
        Some(gathered(
            self.exec(),
            dst,
            &each_active_lane(&lane),
            Some(permute_refusal(inst.wave)),
        ))
    }

    /// `ds_permute_b32`: each active lane sends its data to the lane its
    /// address names; of two senders the higher lane wins, and an active
    /// lane nobody sends to gets 0.
    fn forward_permute(&mut self, inst: &Instruction, offset: u16) -> Option<Body> {
        let (dst, [address, data]) = one_destination(inst).ok()?;
        let (dst, address, data) = (self.vgpr(dst)?, self.vgpr(address)?, self.vgpr(data)?);
        let send = format!(
            "{}else\n{{\nlane_received[named] = ld({data}u + lane);\n}}\n",
            named_lane(inst, address, offset)
        );
        let receive = "lane_result[lane] = lane_received[lane];\nwritten |= lane_mask(lane);\n";
        let lanes = format!(
            "clear_received();\n{}{}",
            each_active_lane(&send),
            each_active_lane(receive)
        );
        Some(gathered(
            self.exec(),
            dst,
            &lanes,
            Some(permute_refusal(inst.wave)),
        ))
    }
}

/// The group's LDS of `dwords` dwords (§12.4 step 35) and its helpers,
/// added to the program's tables with its first LDS instruction:
/// `groupshared`, so the one host thread of a guest group shares it with
/// nothing else; a bit a 16-bit word for whether a wave of the group wrote
/// it, zeroed by the compute group entry; `lds_place`, which gives the
/// number of the first of [`Access::place_refusals`] a lane's byte address
/// and offset meet, from 1, or 0 (the sum's carry is past the size, as the
/// interpreter's wide sum is); and `lds_store`, which writes a dword and
/// marks it written. Each has a single exit.
fn lds_functions(dwords: u32) -> String {
    let number = |refusal| 1 + PLACE_REFUSALS.iter().position(|r| *r == refusal).unwrap();
    let (unaligned, past, unwritten) = (
        number(lds::UNALIGNED),
        number(lds::PAST_SIZE),
        number(lds::UNWRITTEN),
    );
    let marked = DWORD_BITS / BOTH_WORDS.count_ones();
    let written_dwords = dwords.div_ceil(marked);
    format!(
        "
// The group's LDS (§12.4 step 35), and which words of its dwords a wave of
// the group wrote, a bit each: those of {marked} dwords in one.
static const uint LDS_DWORDS = {dwords}u;
static const uint LDS_MARKED = {marked}u;
static const uint LDS_WRITTEN_DWORDS = {written_dwords}u;
groupshared uint lds[LDS_DWORDS];
static uint lds_written[LDS_WRITTEN_DWORDS];

// The bits of the words of `bytes` bytes at `byte`, in the dword of
// lds_written that holds them.
uint lds_words(uint byte, uint bytes)
{{
return (bytes == DWORD_BYTES ? {BOTH_WORDS}u : 1u) << (byte / {WORD_BYTES}u % {DWORD_BITS}u);
}}

// The first refusal the `bytes` bytes at `address + offset` meet, from 1, or
// 0: not at a multiple of their number, at or past the LDS size (a carry
// too), or, for a read, a word no wave wrote.
uint lds_place(uint address, uint offset, uint bytes, bool reads)
{{
uint byte = address + offset;
uint index = byte / DWORD_BYTES;
uint why = 0u;
uint words = lds_words(byte, bytes);
if (byte % bytes != 0u)
{{
why = {unaligned}u;
}}
else if (byte < offset || index >= LDS_DWORDS)
{{
why = {past}u;
}}
else if (reads && (lds_written[min(index, LDS_DWORDS - 1u) / LDS_MARKED] & words) != words)
{{
why = {unwritten}u;
}}
return why;
}}

void lds_store(uint index, uint value)
{{
lds[index] = value;
lds_written[index / LDS_MARKED] |= lds_words(index * DWORD_BYTES, DWORD_BYTES);
}}
"
    )
}

/// The stop of `inst`, at dword `at` of `program`, refused for `refusal`.
fn refused(program: &[u32], at: usize, inst: &Instruction, refusal: Refusal) -> Stop {
    Stop::Program(Error::refused(program, at, inst, refusal))
}

/// What the lowered fetch refuses, in the interpreter's order for a lane:
/// the fetch's check sets `refused` to the number of the first, from 1,
/// for the lowest lane that refuses. A wave not launched whole adds
/// `LANE_NOT_LAUNCHED` after these, which the check tests before any lane.
const FETCH_REFUSALS: [Refusal; 2] = [FETCH_RANGE, NOT_GIVEN];

/// The HLSL of the fetch, as (tables, compute, commit): each buffer
/// header's constants, the `UNORM8` table when a normalised byte is read
/// and `fetch_dword` over `mem_dword` (prelude.hlsl), emitted only with
/// a fetch, so a program lowered without one is not changed; then the
/// case's two lane loops. `compute` refuses with the number of the first
/// of [`FETCH_REFUSALS`] that applies (or, in a wave not launched whole,
/// `partial`, a lane active that was not launched, first), each active
/// lane, lowest first, taking its vertex index from v0 as launched
/// ([`VERTEX_INDEX`]: the fetch runs at dword 0, before anything writes
/// it). `commit`, run only when nothing refused, reads again and writes
/// each used component to its VGPR: a float as it is, a normalised byte
/// through `UNORM8`, the bit patterns of [`unorm8_table`], so no float
/// arithmetic runs in HLSL, an unsigned byte masked out as it is, and a
/// half float through `widened_half`. The VGPRs it names are placed in
/// `layout`. Each buffer has its own constants and loops, a later one's named
/// by its number and the first's plainly, so that the text of a fetch from one
/// buffer is the same as before there could be more.
fn fetch_function(
    layout: &mut Layout,
    fetch: &fetch::Fetch,
    partial: bool,
    exec: &str,
) -> (String, String, String) {
    let index = layout.vgpr(VERTEX_INDEX);
    let parts: Vec<_> = (0..fetch.buffers())
        .map(|n| fetch_part(layout, fetch, n))
        .collect();
    let joined = |text: fn(&FetchPart) -> &str| parts.iter().map(text).collect::<String>();
    let table = if parts.iter().any(|part| part.unorm) {
        let bits: Vec<String> = unorm8_table().iter().map(|b| format!("{b:#x}u")).collect();
        format!(
            "static const uint UNORM8[{UNORM8_VALUES}] = {{ {} }};\n",
            bits.join(", ")
        )
    } else {
        String::new()
    };
    let not_launched = if partial {
        let number = FETCH_REFUSALS.len() + 1;
        format!("outside_launched() ? {number}u : 0u")
    } else {
        "0u".to_string()
    };
    let tables = format!(
        "{}{table}{}
// The dword `bytes` past `base`, as mem_dword gives it: not given where
// the sum wraps past the top of the address space, as the interpreter's
// checked sums are not.
uint2 fetch_dword(uint2 base, uint bytes)
{{
uint2 address = add_pair(base, bytes);
return mem_dword_in(address, address.y >= base.y);
}}
",
        joined(|part| &part.places),
        joined(|part| &part.constants),
    );
    // Inline in the case, each lane loop in its own block, as every other
    // lane instruction is. The check reads every dword; the commit, run
    // only when nothing refused, reads each component's dword again.
    let past: Vec<String> = (0..parts.len())
        .map(|n| format!("n >= vertices{}", buffer_suffix(n)))
        .collect();
    let check = format!(
        "if (refused == 0u)\n{{\nuint n = ld({index}u + lane);\nif ({})\n{{\nrefused = 1u;\n}}\nelse\n{{\n// Below vertices, size / stride: a vertex's bytes count in 32 bits.\n{}}}\n}}\n",
        past.join(" || "),
        joined(|part| &part.check)
    );
    let compute = format!(
        "uint2 exec = {exec};\n{}refused = {not_launched};\n{}",
        joined(|part| &part.header),
        each_active_lane(&check)
    );
    // Each buffer's base and stride are compute's: the commit is a block in
    // the same case.
    let writes = parts.iter().filter_map(|part| part.commit.as_ref());
    let commit = writes.map(|lane| each_active_lane(lane)).collect();
    (tables, compute, commit)
}

/// What the names of buffer `n`'s HLSL end with.
fn buffer_suffix(n: usize) -> String {
    if n == 0 {
        String::new()
    } else {
        n.to_string()
    }
}

/// The HLSL of one buffer of a fetch ([`fetch_function`]).
struct FetchPart {
    /// Where its header lies in the launch block.
    places: String,
    /// Its inputs' constants.
    constants: String,
    /// The locals its header gives.
    header: String,
    /// A lane's reads of every dword its inputs need.
    check: String,
    /// A lane's writes, `None` when no component is used.
    commit: Option<String>,
    /// Whether one is a normalised byte.
    unorm: bool,
}

/// The part of `fetch` that reads its buffer `buffer`.
fn fetch_part(layout: &mut Layout, fetch: &fetch::Fetch, buffer: usize) -> FetchPart {
    let of = buffer_suffix(buffer);
    // Every dword a vertex is read for, by its offset, for the check; and
    // every component written, as (dword offset, VGPR, shift, kind) with
    // kind 0 a float, 1 a normalised byte, 2 an unsigned byte, 3 a half
    // float.
    let (mut offsets, mut writes) = (Vec::new(), Vec::new());
    let inputs = fetch.inputs.iter();
    for input in inputs.filter(|input| usize::from(input.buffer) == buffer) {
        for c in input.used_components() {
            let to = layout.vgpr(input.first_vgpr + c);
            let (at, shift, kind) = match input.format {
                Format::Float32 { .. } => (input.offset + u32::from(c) * fetch::FLOAT_BYTES, 0, 0),
                Format::Unorm8x4 => (input.offset, u32::from(c) * u8::BITS, 1),
                Format::Uint8x4 => (input.offset, u32::from(c) * u8::BITS, 2),
                Format::Float16x4 => {
                    let dword = u32::from(c / 2) * fetch::FLOAT_BYTES;
                    (input.offset + dword, u32::from(c % 2) * u16::BITS, 3)
                }
            };
            if !offsets.contains(&at) {
                offsets.push(at);
            }
            writes.push((at, to, shift, kind));
        }
    }
    let list = |values: Vec<u32>| {
        let listed: Vec<String> = values.iter().map(|v| format!("{v}u")).collect();
        listed.join(", ")
    };
    let (dwords, components) = (offsets.len(), writes.len());
    let mut constants = String::new();
    if dwords != 0 {
        constants += &format!(
            "static const uint FETCH_OFFSETS{of}[{dwords}] = {{ {} }};\n",
            list(offsets)
        );
    }
    if components != 0 {
        for (name, field) in [
            ("FETCH_AT", 0),
            ("FETCH_TO", 1),
            ("FETCH_SHIFT", 2),
            ("FETCH_KIND", 3),
        ] {
            let values = writes
                .iter()
                .map(|w| [w.0, w.1 as u32, w.2, w.3][field])
                .collect();
            constants += &format!(
                "static const uint {name}{of}[{components}] = {{ {} }};\n",
                list(values)
            );
        }
    }
    // One read site in a loop over the dwords: FXC refused the vertex
    // entry (X3511, unrolling the program's loop) once a case held enough
    // reads written out one by one. Nothing is staged: an array indexed at
    // run time made FXC and WARP take most of an hour.
    let read = if dwords == 0 {
        String::new()
    } else {
        format!(
            "[loop] for (uint d{of} = 0u; d{of} < {dwords}u; d{of}++)\n{{\nif (fetch_dword(vertex_base{of}, at_vertex{of} + FETCH_OFFSETS{of}[d{of}]).y == 0u)\n{{\nrefused = 2u;\n}}\n}}\n"
        )
    };
    let at = launch_buffer(buffer);
    let (stride, vertices) = (at + BUFFER_STRIDE, at + BUFFER_VERTICES);
    // A kind past 0 is named only when an input is of it, the last unasked.
    let mut value = "word".to_string();
    let mut asked = format!("FETCH_KIND{of}[k] == 0u ? word : ");
    for (kind, read) in [
        (1, "UNORM8[byte]".to_string()),
        (2, "byte".to_string()),
        (3, format!("widened_half(word >> FETCH_SHIFT{of}[k])")),
    ] {
        if writes.iter().any(|w| w.3 == kind) {
            value = format!("{asked}{read}");
            asked += &format!("FETCH_KIND{of}[k] == {kind}u ? {read} : ");
        }
    }
    let byte = u8::MAX;
    let index = layout.vgpr(VERTEX_INDEX);
    FetchPart {
        places: format!(
            "static const uint LAUNCH_BUFFER{of} = {at}u;
static const uint LAUNCH_BUFFER{of}_STRIDE = {stride}u;
static const uint LAUNCH_BUFFER{of}_VERTICES = {vertices}u;
"
        ),
        constants,
        header: format!(
            "uint2 vertex_base{of} = uint2(launch[LAUNCH_BUFFER{of}], launch[LAUNCH_BUFFER{of} + 1u]);
uint stride{of} = launch[LAUNCH_BUFFER{of}_STRIDE];
uint vertices{of} = launch[LAUNCH_BUFFER{of}_VERTICES];
"
        ),
        check: format!("uint at_vertex{of} = n * stride{of};\n{read}"),
        commit: (components != 0).then(|| {
            format!(
                "uint at_vertex = ld({index}u + lane) * stride{of};\n[loop] for (uint k = 0u; k < {components}u; k++)\n{{\nuint word = fetch_dword(vertex_base{of}, at_vertex + FETCH_AT{of}[k]).x;\nuint byte = (word >> FETCH_SHIFT{of}[k]) & {byte}u;\nst(FETCH_TO{of}[k] + lane, {value});\n}}\n"
            )
        }),
        unorm: writes.iter().any(|w| w.3 == 1),
    }
}

/// The test that stops a write of a pixel's wave of its quad, by the last of
/// `refusals`, added here: a lane is active that the host does not cover.
fn helper_stop(refusals: &mut Vec<Refusal>) -> String {
    refusals.push(HELPER_STORE);
    let number = refusals.len();
    format!("if ((exec.x & ~covered) != 0u)\n{{\nrefused = {number}u;\n}}\n")
}

/// What leaves such a write to the pixel's own lane: each of the quad's
/// pixels runs the whole wave.
const OWN_LANES_ALONE: &str = "exec.x &= own_lanes;\n";

/// What the compare `name` asks: its condition and type.
fn compared(name: &str) -> Option<&str> {
    name.strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))
}

/// The statement that makes lane variable `name` the field SDWA selects of
/// it, zero- or sign-extended (`sdwa::Field::read`), by constant shifts;
/// none for the whole dword.
fn sdwa_read(name: &str, field: sdwa::Field, sext: bool) -> String {
    if field.whole() {
        return String::new();
    }
    let above = DWORD_BITS - field.width;
    if sext {
        let up = above - field.shift;
        format!("{name} = uint(int({name} << {up}u) >> {above}u);\n")
    } else {
        let bits = field.mask() >> field.shift;
        format!("{name} = ({name} >> {}u) & {bits:#x}u;\n", field.shift)
    }
}

/// The line that puts two words of source `name`'s dword in place of it, the
/// first low.
fn words_read(name: &str, words: [sdwa::Field; 2]) -> String {
    let [low, high] = words.map(|word| half_of(name, (word.shift / u16::BITS) as u8));
    format!("{name} = {low} | {high} << {}u;\n", u16::BITS)
}

/// `value` written to SDWA destination field of `sub`, `old` the
/// destination's dword before (`sdwa::SubDword::place`), by constant
/// shifts.
fn sdwa_place(value: &str, sub: SubDword, old: &str) -> String {
    let field = sub.destination;
    if field.whole() {
        return value.to_string();
    }
    let mask = field.mask();
    let placed = format!("((({value}) << {}u) & {mask:#x}u)", field.shift);
    match sub.unused {
        Unused::Pad => placed,
        Unused::SignExtend => {
            let above = DWORD_BITS - field.width;
            let down = above - field.shift;
            format!("uint(int(({value}) << {above}u) >> {down}u)")
        }
        Unused::Preserve => format!("(({old} & {:#x}u) | {placed})", !mask),
    }
}

/// The lines of a lane, after a float opcode has set `why`, that refuse
/// for it: each of `stops`, the opcode's refusals in the order the
/// interpreter checks them, is the instruction's refusal of that place
/// after the body's first `before`, and the first lane to refuse keeps its reason. The last of them takes
/// every code left, so a code the prelude gives and the opcode's table
/// lacks stops the lane instead of leaving it unwritten and running.
fn float_refusal(stops: &[Refusal], before: usize) -> String {
    let mut lines = String::new();
    for (place, stop) in (before + 1..).zip(stops) {
        let code = float::REFUSALS
            .iter()
            .position(|(_, refusal)| refusal == stop);
        let code = code.expect("a float opcode refuses with float refusals") + 1;
        let given = if place == before + stops.len() {
            "why != 0u".to_string()
        } else {
            format!("why == {code}u")
        };
        lines += &format!("if ({given} && refused == 0u)\n{{\nrefused = {place}u;\n}}\n");
    }
    lines
}

/// The body of an instruction that gives each active lane a new value of
/// the VGPR at `dst`: `lanes` fills `lane_result` and `written`, for the
/// lanes of `exec` ([`Emitter::exec`]).
fn gathered(exec: &str, dst: usize, lanes: &str, refusal: Option<Refusal>) -> Body {
    Body {
        compute: format!("uint2 exec = {exec};\nuint2 written = {ZERO};\n{lanes}"),
        commit: format!("write_lanes({dst}u, written);\n"),
        refusals: refusal.into_iter().collect(),
    }
}

/// Runs `lane` for each active lane the state holds, lowest first. The
/// loop has a block of its own: FXC keeps a loop's counter declared after
/// the loop.
fn each_active_lane(lane: &str) -> String {
    format!(
        "{{\n[loop] for (uint lane = 0u; lane < HELD; lane++)\n{{\nif (lane_bit(exec, lane))\n{{\n{lane}}}\n}}\n}}\n"
    )
}

/// The loop of `lane`'s lines over each lane of `exec` while no lane has
/// refused, as the interpreter stops at the first lane that refuses.
fn each_unrefused_lane(lane: &str) -> String {
    // In braces: FXC keeps a for loop's variable in the scope around it.
    format!("{{\n[loop] for (uint lane = 0u; lane < HELD; lane++)\n{{\nif (refused == 0u && lane_bit(exec, lane))\n{{\n{lane}}}\n}}\n}}\n")
}

/// The interlocked call that runs `atomic`, what it is given from a lane's
/// `value` and `compare`, and whether its number as it was is an `int`.
fn interlocked(atomic: Atomic) -> (&'static str, &'static str, bool) {
    match atomic {
        Atomic::Swap => ("InterlockedExchange", "value", false),
        Atomic::CmpSwap => ("InterlockedCompareExchange", "compare, value", false),
        Atomic::Add => ("InterlockedAdd", "value", false),
        // Adding the negation is a wrapping subtraction.
        Atomic::Sub => ("InterlockedAdd", "0u - value", false),
        Atomic::Smin => ("InterlockedMin", "int(value)", true),
        Atomic::Umin => ("InterlockedMin", "value", false),
        Atomic::Smax => ("InterlockedMax", "int(value)", true),
        Atomic::Umax => ("InterlockedMax", "value", false),
        Atomic::And => ("InterlockedAnd", "value", false),
        Atomic::Or => ("InterlockedOr", "value", false),
        Atomic::Xor => ("InterlockedXor", "value", false),
    }
}

/// Dword `at` of the four an image's helper gives.
fn channel(at: usize) -> String {
    format!("bits.{}", ["x", "y", "z", "w"][at])
}

/// A sample's offsets, in texels: none.
const NO_OFFSET: &str = "int2(0, 0)";

/// Which of the four dwords its helper gives each result of image access
/// `access` is, in order: a gather's are its texels.
fn results(access: &ImageAccess) -> Vec<usize> {
    match access.op {
        ImageOp::GatherZero => (0..usize::from(GATHER_TEXELS)).collect(),
        _ => access.channels().collect(),
    }
}

impl Emitter<'_> {
    /// The bits of coordinate `i` of `access` in the lane named `lane`, as
    /// the interpreter's `Wave64::place` has them.
    fn coordinate(&mut self, access: &ImageAccess, i: usize, lane: &str) -> String {
        let reg = access.address[i].expect("a coordinate its shape has");
        let held = format!("ld({}u + {lane})", self.layout.vgpr(reg));
        match (access.halves, access.op.samples()) {
            (false, _) => held,
            (true, false) => half_of(&held, i as u8),
            (true, true) => format!("widened_half({})", half_of(&held, i as u8)),
        }
    }

    /// The bits of lane `lane`'s coordinates of `access`.
    fn coordinates(&mut self, access: &ImageAccess) -> String {
        let count = access.address.iter().flatten().count();
        let held: Vec<String> = (0..count)
            .map(|i| self.coordinate(access, i, "lane"))
            .collect();
        match held.as_slice() {
            // A 1D image is filtered as one row.
            [x] if access.op.samples() => format!("uint2({x}, 0u)"),
            [x] => x.clone(),
            _ => format!("uint{}({})", held.len(), held.join(", ")),
        }
    }

    /// Puts `held` into `lane_loaded`, the i-th at `i * HELD`.
    fn loaded(&self, held: impl IntoIterator<Item = String>) -> String {
        let lanes = self.layout.lanes();
        let held = held.into_iter().enumerate();
        held.map(|(i, held)| format!("lane_loaded[{}u + lane] = {held};\n", i * lanes))
            .collect()
    }

    /// The results of `access` that `bits` holds, into `lane_loaded`, one to a
    /// VGPR or, where it is narrow, packed.
    fn texel_loaded(&mut self, access: &ImageAccess) -> String {
        let results = results(access);
        if !access.narrow {
            return self.loaded(results.into_iter().map(channel));
        }
        self.add_once(&narrowed_text());
        let halves = results
            .into_iter()
            .map(|c| format!("image_narrowed({}u, {})", access.texture, channel(c)))
            .collect::<Vec<_>>();
        let held = self.packed(access.vdata, &halves);
        self.loaded(held)
    }

    /// The texels across and down VGPR `reg` moves a lane's texels by
    /// (`anaconda_wave::image::offsets`).
    fn offsets(&mut self, reg: u8) -> String {
        let (bits, next) = OFFSET;
        let above = u32::BITS - bits.width;
        let held = format!("ld({}u + lane)", self.layout.vgpr(reg));
        format!(
            "int2(int({held} << {above}u) >> {above}u, int({held} << {}u) >> {above}u)",
            above - next
        )
    }

    /// The writes of image store `access` to `image`, each active lane's
    /// texel at its `place`, lowest lane first; the host drops one past an
    /// edge. Each channel is made what the T#'s format holds of it here
    /// (`image_stored`, `image_integers_stored`), which the host's own
    /// conversion then leaves as it is.
    fn texels_stored(&mut self, access: &ImageAccess, image: &str, place: &str) -> String {
        let mut data = ["0u"; CHANNELS].map(str::to_string);
        for (i, channel) in access.channels().enumerate() {
            let reg = self.layout.vgpr(access.vdata + i as u8);
            data[channel] = format!("ld({reg}u + lane)");
        }
        let t = access.texture;
        let word = t + IMAGE_FORMAT.0;
        each_active_lane(&format!(
            "uint4 data = uint4({});\n[branch] if (image_integers({t}u))\n{{\n{}[{place}] = image_integers_stored({t}u, data.x);\n}}\nelse\n{{\n{image}[{place}] = image_stored(ld({word}u), data);\n}}\n",
            data.join(", "),
            integers_name(image)
        ))
    }

    /// Image atomic `atomic` by `access` on `image`: each active lane's on the
    /// texel at its `place`, lowest lane first, the host dropping one past an
    /// edge; then each lane gets the texel as it found it, if it returns.
    fn texel_atomic(
        &mut self,
        access: &ImageAccess,
        atomic: Atomic,
        image: &str,
        place: &str,
    ) -> String {
        let [value, compare] = [Some(0), atomic.compare_dword()].map(|dword| match dword {
            Some(i) => format!("ld({}u + lane)", self.layout.vgpr(access.vdata + i)),
            None => "0u".to_string(),
        });
        // No image atomic run is a signed one (`anaconda_wave::image`).
        let (method, given, _) = interlocked(atomic);
        let mut commit = each_active_lane(&format!(
            "uint value = {value};\nuint compare = {compare};\nuint old = 0u;\n{method}({image}[{place}], {given}, old);\nlane_result[lane] = old;\n"
        ));
        if access.returns {
            commit += &format!("write_lanes({}u, exec);\n", self.layout.vgpr(access.vdata));
        }
        commit
    }
}

/// A lane load's `dwords` dwords into `lane_loaded`, each `read` of `at`,
/// its bytes past `offset`, whose y is 1 when it is given; the first that
/// is not stops the wave by refusal number `refuse`.
fn dwords_loaded(dwords: u8, read: &str, refuse: &str) -> String {
    format!(
        "[loop] for (uint i = 0u; i < {dwords}u; i++)\n{{\nuint2 at = add_pair(offset, i * DWORD_BYTES);\nuint2 loaded = {read};\nif (loaded.y != 1u && refused == 0u)\n{{\nrefused = {refuse};\n}}\nlane_loaded[i * HELD + lane] = loaded.x;\n}}\n"
    )
}

/// Half `i` of the packed halves `register` starts, low half first.
fn half_of(register: &str, i: u8) -> String {
    let shift = u32::from(i % D16_VALUES) * u16::BITS;
    format!("(({register} >> {shift}u) & {:#x}u)", u16::MAX)
}

/// Declares `named`, the lane, modulo 64, the address of `inst`, a
/// `ds_permute_b32` or `ds_bpermute_b32`, names, and refuses one outside
/// the 32 lanes it reaches; the caller adds the `else`.
fn named_lane(inst: &Instruction, address: usize, offset: u16) -> String {
    // LANES is 64 in a wave of 64 lanes alone.
    let most = match inst.wave {
        Wave::Wave32 => "(2u * HALF_LANES)",
        Wave::Wave64 => "LANES",
    };
    format!(
        "uint named = (ld({address}u + lane) + {offset}u) / PERMUTE_LANE_BYTES % {most};
if (named / HALF_LANES != lane / HALF_LANES)
{{
refused = 1u;
}}
"
    )
}

impl Emitter<'_> {
    /// An SMEM instruction: the dwords its base and offset name, from the
    /// wave's memory, all read before any is written. EXEC is not looked at.
    /// A dword through a descriptor wholly past its bound reads 0
    /// (`buffer_past`, §12.4 step 32), so the program is marked
    /// [`Emitter::past_bound_zero`].
    fn scalar_load(&mut self, inst: &Instruction, name: &str) -> Option<Body> {
        let load = ScalarLoad::of(inst, name).ok()?;
        let (mut compute, refusal) = match load.base {
            ScalarBase::Descriptor(first) => {
                self.past_bound_zero = true;
                (
                    format!("uint4 base = scalar_descriptor({first}u);\n"),
                    DESCRIPTOR,
                )
            }
            ScalarBase::Pointer(first) => (
                format!(
                    "uint3 pointer = pointer_base({first}u);\nuint4 base = uint4(pointer, 0u);\n"
                ),
                LOAD_POINTER,
            ),
        };
        let step = u32::try_from(DWORD_BYTES).ok()?;
        let (offset, count) = (load.offset, load.count);
        // One loop, not a line a dword: FXC's time grows with each inlined
        // read (run 122's dwordx16 loads stalled the first compile). It fills
        // a local array, so no SGPR is written at a run-time index: that turns
        // the whole state into an indexed array (run 125's compile took ~20 s).
        // The array starts at zero: FXC does not see that the loop fills it, and
        // refuses a vertex entry whose path hangs on a value from it (X4580,
        // SV_Position not written on every path).
        // The SGPR offset's two low bits are dropped (`ScalarLoad::offset_in`).
        let register = load.soffset.map_or("0u".to_string(), |s| {
            format!("(single({s}u).x & ~{}u)", step - 1)
        });
        compute += &format!("uint2 start = add_pair(uint2({offset}u, 0u), {register});\n");
        // Each dword's reason is told apart as the interpreter's
        // (`Wave64::scalar_memory`): wholly past the bound reads 0 with none,
        // then a straddle or a pair offset, then an unaligned address, then
        // memory not given; the first dword's that fails wins.
        let refusals = vec![refusal, NOT_GIVEN, SCALAR_PAST_BOUND, SCALAR_UNALIGNED];
        let number = |refusal| refusal_number(&refusals, refusal);
        let (descriptor, not_given, past, unaligned) = (
            number(refusal),
            number(NOT_GIVEN),
            number(SCALAR_PAST_BOUND),
            number(SCALAR_UNALIGNED),
        );
        compute += &format!(
        "uint loaded[{count}] = (uint[{count}])0;\nuint why = 0u;\n[loop] for (uint i = 0u; i < {count}u; i++)\n{{\nuint2 at = add_pair(start, {step}u * i);\nuint2 d = buffer_dword(base, at);\nbool zeroed = buffer_past(base, at);\nloaded[i] = zeroed ? 0u : d.x;\nuint reason = zeroed ? 0u : !buffer_holds(base, at, DWORD_BYTES) ? {past}u : (byte_address(base.xy, at).x & 3u) != 0u ? {unaligned}u : d.y == 0u ? {not_given}u : 0u;\nif (why == 0u)\n{{\nwhy = reason;\n}}\n}}\nrefused = base.z == 0u ? {descriptor}u : why;\n"
    );
        let commit = match load.run() {
            Some(first) => (0..usize::from(count))
                .map(|i| format!("st({}u, loaded[{i}]);\n", first + i))
                .collect(),
            None => write(inst, inst.operands.first()?, "uint2(loaded[0], 0u)")?,
        };
        Some(Body {
            compute,
            commit,
            refusals,
        })
    }
}

/// The number a body's `refused` gives `refusal` among `refusals`,
/// counted from 1 as [`Emitter::finished`] numbers them; 0 when absent.
fn refusal_number(refusals: &[Refusal], refusal: Refusal) -> usize {
    (1..)
        .zip(refusals)
        .find(|(_, r)| **r == refusal)
        .map_or(0, |(n, _)| n)
}

/// A SOP1, SOP2, SOPC or SOPK instruction.
fn scalar(inst: &Instruction, name: &str) -> Option<Body> {
    if let Some((operation, _, saved)) = scalar::exec_op(inst) {
        return exec_op(inst, operation, *saved);
    }
    if let Some((relation, _)) = compare_constant(name) {
        return compare_with(inst, relation);
    }
    match name {
        MOVE_CONSTANT => return move_constant(inst),
        MULTIPLY_CONSTANT => return multiply_constant(inst),
        ADD_CONSTANT => return add_constant(inst),
        EXTRACT_FIELD => return extract_field(inst, false),
        EXTRACT_SIGNED_FIELD => return extract_field(inst, true),
        // Nothing is outstanding when a wait is reached (`COUNTER_WAITS`).
        _ if COUNTER_WAITS.contains(&name) => return Some(Body::default()),
        CONDITIONAL_MOVE | CONDITIONAL_MOVE_64 => return conditional_move(inst),
        CLEAR_BIT | CLEAR_BIT_64 => return set_bit(inst, "old & ~bit"),
        SET_BIT | SET_BIT_64 => return set_bit(inst, "old | bit"),
        // What the interpreter runs of it changes the half-float rounding or
        // nothing it keeps (`set_mode`); the rest it refuses whatever a wave
        // holds.
        SET_REGISTER => {
            let set = set_mode(inst).ok()?;
            return Some(Body {
                commit: set.map_or(String::new(), |toward_zero| {
                    format!("st(HALF_TOWARD_ZERO, {}u);\n", u32::from(toward_zero))
                }),
                ..Body::default()
            });
        }
        _ => {}
    }
    PURE.iter().find(|(n, _)| *n == name)?;
    let (a, b) = (source(inst, Field::Ssrc0)?, source(inst, Field::Ssrc1)?);
    let store = match inst.operand(Field::Sdst) {
        Some(dst) => write(inst, dst, "result")?,
        None => String::new(),
    };
    Some(Body {
        compute: format!("bool scc = ld(SCC) != 0u;\nuint2 result = {name}({a}, {b}, scc);\n"),
        commit: format!("{store}st(SCC, scc ? 1u : 0u);\n"),
        refusals: Vec::new(),
    })
}

/// The EXEC operation `name` of `scalar::EXEC_OPS`: the destination gets
/// the old or the new EXEC, then EXEC and SCC are set.
fn exec_op(inst: &Instruction, name: &str, saved: Saved) -> Option<Body> {
    let kept = match saved {
        Saved::Before => "before",
        Saved::After => "after",
    };
    let after = format!("{name}({}, before)", source(inst, Field::Ssrc0)?);
    let after = match inst.wave {
        // The operations that invert set bits past the wave's mask.
        Wave::Wave32 => format!("uint2({after}.x, 0u)"),
        Wave::Wave64 => after,
    };
    Some(Body {
        compute: format!("uint2 before = pair(EXEC);\nuint2 after = {after};\n"),
        commit: format!(
            "{}store_pair(EXEC, after);\nst(SCC, nonzero(after) ? 1u : 0u);\n",
            write(inst, destination(inst).ok()?, kept)?
        ),
        refusals: Vec::new(),
    })
}

/// `s_movk_i32`: the sign-extended 16-bit immediate.
fn move_constant(inst: &Instruction) -> Option<Body> {
    let constant = u64::from(i32::from(immediate(inst).ok()?) as u32);
    Some(Body {
        compute: format!(
            "uint2 value = {};\n",
            value(Source::Constant(constant), false)
        ),
        commit: write(inst, destination(inst).ok()?, "value")?,
        refusals: Vec::new(),
    })
}

/// A compare of the destination field's register with the instruction's
/// constant, by the function of the compare of two registers, `relation`.
fn compare_with(inst: &Instruction, relation: &str) -> Option<Body> {
    let constant = Source::Constant(compared_constant(inst).ok()?.into());
    Some(Body {
        compute: format!(
            "bool scc = false;\n{relation}({}, {}, scc);\n",
            read(inst, destination(inst).ok()?)?,
            value(constant, false)
        ),
        commit: "st(SCC, scc ? 1u : 0u);\n".to_string(),
        refusals: Vec::new(),
    })
}

/// `s_mulk_i32`: the destination times the sign-extended 16-bit immediate,
/// the product's low dword.
fn multiply_constant(inst: &Instruction) -> Option<Body> {
    let dst = destination(inst).ok()?;
    let factor = i32::from(immediate(inst).ok()?) as u32;
    Some(Body {
        compute: format!(
            "uint2 result = uint2({}.x * {factor:#x}u, 0u);\n",
            read(inst, dst)?
        ),
        commit: write(inst, dst, "result")?,
        refusals: Vec::new(),
    })
}

/// `s_addk_i32`: the destination plus the sign-extended 16-bit immediate,
/// and SCC its signed overflow, by `s_add_i32`'s function.
fn add_constant(inst: &Instruction) -> Option<Body> {
    let dst = destination(inst).ok()?;
    let addend = value(
        Source::Constant(u64::from(i32::from(immediate(inst).ok()?) as u32)),
        false,
    );
    Some(Body {
        compute: format!(
            "bool scc = false;\nuint2 result = s_add_i32({}, {addend}, scc);\n",
            read(inst, dst)?
        ),
        commit: format!("{}st(SCC, scc ? 1u : 0u);\n", write(inst, dst, "result")?),
        refusals: Vec::new(),
    })
}

/// `s_bfe_u32`, or `s_bfe_i32` when `signed`: a field of source 0, named
/// by source 1, and SCC set when it is not zero. A field 32 or more bits
/// wide is refused, and so is a signed one that runs past bit 31.
fn extract_field(inst: &Instruction, signed: bool) -> Option<Body> {
    let (data, field) = (source(inst, Field::Ssrc0)?, source(inst, Field::Ssrc1)?);
    let name = if signed {
        EXTRACT_SIGNED_FIELD
    } else {
        EXTRACT_FIELD
    };
    let mut compute = format!(
        "bool scc;\nuint2 field = {field};\nuint2 result = {name}({data}, field, scc);\nif (field_width(field.x) >= {DWORD_BITS}u)\n{{\nrefused = 1u;\n}}\n"
    );
    let mut refusals = vec![FIELD_WIDTH];
    if signed {
        compute += &format!(
            "else if ((field.x & FIELD_OFFSET) + field_width(field.x) > {DWORD_BITS}u)\n{{\nrefused = 2u;\n}}\n"
        );
        refusals.push(SIGNED_FIELD_END);
    }
    Some(Body {
        compute,
        commit: format!(
            "{}st(SCC, scc ? 1u : 0u);\n",
            write(inst, destination(inst).ok()?, "result")?
        ),
        refusals,
    })
}

/// `s_cmov`: a move when SCC is set.
fn conditional_move(inst: &Instruction) -> Option<Body> {
    Some(Body {
        compute: format!("uint2 value = {};\n", source(inst, Field::Ssrc0)?),
        commit: format!(
            "if (ld(SCC) != 0u)\n{{\n{}}}\n",
            write(inst, destination(inst).ok()?, "value")?
        ),
        refusals: Vec::new(),
    })
}

/// `s_bitset0`/`s_bitset1`: one bit of the destination, numbered by source
/// 0 modulo the destination's width; `change` gives the new value from
/// `old` and `bit`.
fn set_bit(inst: &Instruction, change: &str) -> Option<Body> {
    let dst = destination(inst).ok()?;
    let width = if is_64(inst) { u64::BITS } else { DWORD_BITS };
    Some(Body {
        compute: format!(
            "uint2 old = {};\nuint2 bit = lane_mask({}.x % {width}u);\nuint2 result = {change};\n",
            read(inst, dst)?,
            source(inst, Field::Ssrc0)?
        ),
        commit: write(inst, dst, "result")?,
        refusals: Vec::new(),
    })
}

/// The value of source `field`, 0 when the opcode has none.
fn source(inst: &Instruction, field: Field) -> Option<String> {
    match inst.operand(field) {
        Some(op) => read(inst, op),
        None => Some(ZERO.to_string()),
    }
}

/// The value of scalar operand `op` of `inst`, as a `uint2` expression.
fn read(inst: &Instruction, op: &Operand) -> Option<String> {
    let (source, wide) = Source::of(inst, op).ok()?;
    Some(value(source, wide))
}

/// The VCC of a wave of size `wave` as a `uint2` expression: in one of 32
/// lanes its low half alone.
fn vcc_mask(wave: Wave) -> &'static str {
    match wave {
        Wave::Wave32 => "single(VCC)",
        Wave::Wave64 => "pair(VCC)",
    }
}

/// The value of `source` as a `uint2` expression: its low dword, or two
/// dwords when `wide`.
fn value(source: Source, wide: bool) -> String {
    let dwords = if wide { "pair" } else { "single" };
    match source {
        Source::Register(Register::Sgpr(first)) => format!("{dwords}({first}u)"),
        Source::Register(Register::VccLo) => format!("{dwords}({VCC}u)"),
        Source::Register(Register::VccHi) => format!("single({}u)", VCC + 1),
        Source::Register(Register::ExecLo) => format!("{dwords}({EXEC}u)"),
        Source::Register(Register::ExecHi) => format!("single({}u)", EXEC + 1),
        Source::Register(Register::M0) => format!("single({M0}u)"),
        Source::Register(Register::Null) => ZERO.to_string(),
        Source::Vccz(wave) => format!("is_zero({})", vcc_mask(wave)),
        Source::Execz => "is_zero(pair(EXEC))".to_string(),
        Source::Scc => format!("single({SCC}u)"),
        Source::Constant(value) => {
            let high = if wide { value >> DWORD_BITS } else { 0 };
            format!("uint2({:#x}u, {high:#x}u)", value as u32)
        }
    }
}

/// The statements that write `uint2` variable `value` to scalar destination
/// `op` of `inst`: its low dword, or both for a wide operand
/// (`Register::written`). `null` drops it.
fn write(inst: &Instruction, op: &Operand, value: &str) -> Option<String> {
    let (register, wide) = Register::written(inst, op).ok()?;
    let low = |first: usize| {
        if wide {
            format!("store_pair({first}u, {value});\n")
        } else {
            format!("st({first}u, {value}.x);\n")
        }
    };
    Some(match register {
        Register::Sgpr(first) => low(first),
        Register::VccLo => low(VCC),
        Register::VccHi => format!("st({}u, {value}.x);\n", VCC + 1),
        Register::ExecLo => low(EXEC),
        Register::ExecHi => format!("st({}u, {value}.x);\n", EXEC + 1),
        Register::M0 => format!("st({M0}u, {value}.x);\n"),
        Register::Null => String::new(),
    })
}
