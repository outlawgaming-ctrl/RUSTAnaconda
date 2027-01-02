//! The draw form's vertex and pixel entries (docs/shader-draw-form.md §3):
//! a program lowered for one lane ([`lower_lane`](crate::lower_lane)) run
//! as one vertex or one pixel of a draw.
//!
//! A pixel program that needs its neighbours is lowered for its quad's four
//! lanes ([`lower_quad`](crate::lower_quad), §11.7). Each of the quad's four
//! host invocations then launches the same wave: it takes the other pixels'
//! inputs from the host's fine screen derivatives, which are exact on the
//! 16-bit halves of a dword, checks that they are, and after the run takes
//! its own lane's exports.
//!
//! The wave's state is the invocation's own array, `static uint state[]`.
//! The entry fills its scalar head from the draw's launch block, every
//! other dword with zero and EXEC with the one lane (a quad's: with the
//! lanes of the pixels the host covers), puts what the draw gives in the
//! registers the launch map names, runs the same loop as the compute entry
//! and turns the export slots into the stage's outputs by the rules of
//! `anaconda_wave::export::meaning`. A lane that stops, or whose exports
//! have no meaning there, draws nothing: a vertex gives a NaN position and
//! a pixel is discarded, and the entry counts it in its `stops` buffer by
//! reason (§5; [`Lowered::draw_outcome`]).

use crate::container::VERTEX_INDEX;
use crate::input::INSTANCE_ID_VGPR;
use crate::rect::{GeometryStop, INFINITY, MAGNITUDE};
use crate::state::{ExportFlags, ExportSlot, Slot, SLOTS};
use crate::{float_constants, indented, Lowered, Stop, FLOAT};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_rdna::{EXP_MRT_LAST, EXP_NULL, EXP_PARAM_FIRST, EXP_POS_FIRST};
use anaconda_wave::export::{ColourFormat, Kind, SOURCES};
use anaconda_wave::input::Param;
use anaconda_wave::memory::NOT_GIVEN;
use anaconda_wave::sdwa::Field;
use anaconda_wave::{Error, QUAD_LANES};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write};

/// The profile of the vertex entry.
pub const VERTEX_PROFILE: &str = "vs_5_0";
/// The profile of the pixel entry.
pub const PIXEL_PROFILE: &str = "ps_5_0";

/// Parameters a vertex entry can hand on: the stage's 32 output registers
/// less the position's.
pub const PARAMETERS_OUT: usize = 31;
/// Parameter targets: `param0`..`param31`.
const PARAMETERS: u8 = 32;
/// Colour targets a pixel entry draws to: `SV_Target0`..`SV_Target6`. A
/// pixel shader's UAV registers are shared with its targets, and the
/// eighth is its `stops` buffer ([`PIXEL_STOPS`]).
const TARGETS: u8 = 7;
/// The UAV register of the vertex entry's `stops` buffer.
pub const VERTEX_STOPS: u8 = 0;
/// The UAV register of the pixel entry's `stops` buffer: past every
/// target, since a pixel shader's UAVs and targets share registers.
pub const PIXEL_STOPS: u8 = TARGETS;

/// Input registers of a pixel entry, and output registers of a geometry
/// entry: what a setup geometry entry hands on must fit both
/// ([`Setup::inputs`]).
pub const STAGE_REGISTERS: usize = 32;

/// The profile of the geometry entries ([`rectangle`], [`triangle`]).
pub const GEOMETRY_PROFILE: &str = "gs_5_0";
/// The UAV register of the geometry entry's `stops` buffer: not the
/// vertex entry's, whose length is its program's
/// [`draw_stop_slots`](Lowered::draw_stop_slots), and not the pixel
/// entry's.
pub const GEOMETRY_STOPS: u8 = 1;

/// Where a vertex wave is given what the draw launches it with, other than
/// the launch block (docs/shader-draw-form.md §4, launch map).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    /// The VGPR given the vertex index (`SV_VertexID`), if any.
    pub vertex_index: Option<u8>,
}

/// What each attribute a pixel program reads is linked to
/// (docs/shader-draw-form.md §4, attribute to parameter).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Linkage {
    /// Entry `n` is the vertex parameter attribute `n` reads.
    pub parameters: Vec<u8>,
    /// The parameters the vertex entry drawn with hands on
    /// ([`Lowered::handed_on`]): the pixel takes them all in, so its
    /// inputs match the vertex's outputs register for register. `None`:
    /// only the parameters read, which matches a vertex that hands on
    /// just those.
    pub handed_on: Option<Vec<u8>>,
}

/// Where a pixel wave is given what the draw launches it with
/// (docs/shader-draw-form.md §11.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelLaunch {
    /// The VGPR given I, the next one J, from the setup geometry entry;
    /// `None` when the pipeline has none. `Some(0)` is the PERSP_CENTER
    /// assumption (`Hatch::InterpolationAssumed`).
    pub barycentrics: Option<u8>,
}

/// What a pixel entry that interpolates takes from its setup geometry
/// entry ([`triangle`], [`rectangle`]), by vertex parameter
/// (docs/shader-draw-form.md §11.5). Each list is in parameter order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Setup {
    /// The parameters whose P0, vertex 0's value, the pixel reads, each
    /// with the channels read: bit `c` for channel `c`.
    pub read: Vec<(u8, u8)>,
    /// The parameters whose P10 it reads, each with the channels read
    /// (bit `c` for channel `c`), or of one in `halves` the half floats
    /// read: bit `c` for channel `c`'s low word, bit `4 + c` for its high.
    pub diff10: Vec<(u8, u8)>,
    /// The parameters whose P20 it reads, likewise.
    pub diff20: Vec<(u8, u8)>,
    /// The parameters whose differences it reads as half floats, two to a
    /// dword (`anaconda_wave::input::setup_halves`).
    pub halves: Vec<u8>,
}

impl Setup {
    /// Registers the pixel takes in, and the geometry entry hands on: the
    /// position, those of [`Setup::dwords`] and the barycentrics.
    pub fn inputs(&self) -> usize {
        2 + self.dwords().len().div_ceil(CHANNELS)
    }

    /// Each dword the pixel reads, in the order the geometry entry hands
    /// them on, four to a register: which value, of which parameter and
    /// channel. A dword not read takes no room, as a stage has only
    /// [`STAGE_REGISTERS`].
    fn dwords(&self) -> Vec<(Param, u8, usize)> {
        let lists = [
            (Param::P0, &self.read),
            (Param::P10, &self.diff10),
            (Param::P20, &self.diff20),
        ];
        let mut dwords = Vec::new();
        for (param, list) in lists {
            for (p, read) in list {
                // A half float's channel holds its low and its high word.
                let read = read | read >> CHANNELS;
                let channels = (0..CHANNELS).filter(|c| read >> c & 1 == 1);
                dwords.extend(channels.map(|c| (param, *p, c)));
            }
        }
        dwords
    }

    /// The single floats parameter `p` holds: a channel each, or two.
    fn floats(&self, p: u8) -> usize {
        if self.halves.contains(&p) {
            2 * CHANNELS
        } else {
            CHANNELS
        }
    }

    /// The parameters with a difference read, in order, each with its first
    /// place among a corner's `values` in a geometry entry; then a corner's
    /// places in all.
    fn differenced(&self) -> (BTreeMap<u8, usize>, usize) {
        let all = self.diff10.iter().chain(&self.diff20).map(|(p, _)| *p);
        let mut places = 0;
        let differenced = all.collect::<BTreeSet<u8>>().into_iter().map(|p| {
            let first = places;
            places += self.floats(p);
            (p, first)
        });
        (differenced.collect(), places)
    }

    /// Each difference a geometry entry makes, in order: its place among
    /// a corner's `values` and the vertex, 1 or 2, whose value less vertex 0's
    /// it is.
    fn differences(&self) -> Vec<(usize, u8)> {
        let (differenced, _) = self.differenced();
        let mut made = Vec::new();
        for (vertex, list) in [(1, &self.diff10), (2, &self.diff20)] {
            for (p, read) in list {
                for at in (0..self.floats(*p)).filter(|at| read >> at & 1 == 1) {
                    made.push((differenced[p] + at, vertex));
                }
            }
        }
        made
    }
}

/// Channels of a parameter.
const CHANNELS: usize = 4;

/// The shift of half float `at` of a parameter in its channel's dword: the
/// low words of the channels first, then the high ones.
fn half_shift(at: usize) -> u32 {
    Field::word(at >= CHANNELS).shift
}

/// The barycentrics (I, J) a setup geometry entry gives each corner of a
/// triangle: 0 at vertex 0, I at vertex 1, J at vertex 2.
pub const BARYCENTRICS: [[i32; 2]; 3] = [[0, 0], [1, 0], [0, 1]];

/// The barycentrics of a rectangle's fourth corner, opposite corner
/// `pivot`, on the plane of the three given corners: the pivot's two
/// neighbours' less its own. Exact small integers.
pub fn fourth_barycentrics(pivot: usize) -> [i32; 2] {
    let [next, previous, own] = [(pivot + 1) % 3, (pivot + 2) % 3, pivot].map(|c| BARYCENTRICS[c]);
    [0, 1].map(|i| next[i] + previous[i] - own[i])
}

/// A colour export slot and the host target it is drawn to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourTarget {
    /// The export target: `mrt0`..`mrt7`.
    pub slot: u8,
    /// The host render target, `SV_Target0`..`SV_Target7`.
    pub target: u8,
    /// The target's export format.
    pub format: ColourFormat,
    /// Whether the host target is an integer format: the entry hands it
    /// the export's bits as they are, not as floats.
    pub integer: bool,
}

/// Why an entry is not made: what it is given does not fit the program or
/// the host stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrawError {
    /// The program was lowered for a wave of more than one lane, and not
    /// for a pixel's quad.
    NotOneLane(usize),
    /// A mesh shader's program was lowered for a wave of fewer than 64
    /// lanes: a mesh group's waves are launched whole.
    NotWholeWave(usize),
    /// The program hands on more parameters than the vertex stage can.
    TooManyParameters(usize),
    /// The program reads an attribute the linkage does not link, or links
    /// to a parameter that does not exist.
    AttributeNotLinked(u8),
    /// A colour slot or target that does not exist, or one named twice
    /// (two slots for one target is dual-source blending, not established).
    Targets(ColourTarget),
    /// The program fetches its vertex from the vertex index in v0, and the
    /// launch puts the index elsewhere or nowhere.
    FetchIndex(Option<u8>),
    /// The pixel takes in more registers than a stage has
    /// ([`Setup::inputs`]).
    TooManyInputs(usize),
    /// The pixel reads the differences of a parameter both as single and as
    /// half floats: the console interpolates an attribute as one or the
    /// other.
    MixedInterpolation(u8),
    /// The pixel interpolates and its pipeline has no setup geometry
    /// entry to give it the differences and barycentrics.
    NoSetupStage,
    /// The program was lowered with writable memory
    /// ([`lower_compute`](crate::lower_compute)): it has only the compute
    /// entry ([`Lowered::compute_waves`]), whose memory is a UAV.
    Writable,
    /// The compute entry was asked of a program lowered with read-only
    /// memory: its stores would all stop.
    ReadOnly,
    /// The compute entry was asked for a group of no threads, or of more
    /// than [`COMPUTE_GROUP_WAVES`](crate::COMPUTE_GROUP_WAVES) waves of 64
    /// lanes hold.
    GroupThreads(usize),
    /// The compute entry was asked for groups of waves of another size than
    /// the program was lowered for, which is waves of this many lanes: its
    /// lane masks are of that size.
    WaveSize(usize),
}

impl fmt::Display for DrawError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DrawError::NotOneLane(lanes) => {
                write!(
                    f,
                    "a draw runs a wave of one lane, or of a pixel's quad, not {lanes}"
                )
            }
            DrawError::NotWholeWave(lanes) => {
                write!(f, "a mesh group runs waves of 64 lanes, not {lanes}")
            }
            DrawError::TooManyParameters(n) => {
                write!(
                    f,
                    "{n} parameters, the vertex stage hands on {PARAMETERS_OUT}"
                )
            }
            DrawError::AttributeNotLinked(attr) => write!(f, "attribute {attr} is not linked"),
            DrawError::Targets(t) => write!(f, "colour slot {} to target {}", t.slot, t.target),
            DrawError::FetchIndex(given) => {
                let given = given.map_or("nowhere".to_string(), |reg| format!("v{reg}"));
                write!(
                    f,
                    "the fetch reads the vertex index from v{VERTEX_INDEX}, the launch gives it to {given}"
                )
            }
            DrawError::TooManyInputs(n) => {
                write!(f, "{n} pixel inputs, a stage has {STAGE_REGISTERS}")
            }
            DrawError::MixedInterpolation(p) => {
                write!(f, "parameter {p} is interpolated as single and half floats")
            }
            DrawError::NoSetupStage => write!(
                f,
                "the pixel interpolates, and no setup geometry entry gives it differences"
            ),
            DrawError::Writable => {
                f.write_str("a program lowered with writable memory has only the compute entry")
            }
            DrawError::ReadOnly => {
                f.write_str("a compute entry of a program lowered with read-only memory")
            }
            DrawError::GroupThreads(threads) => write!(
                f,
                "a compute group of {threads} threads, not 1 to {}",
                crate::COMPUTE_GROUP_WAVES * anaconda_wave::compute::GROUP_THREADS
            ),
            DrawError::WaveSize(lanes) => {
                write!(
                    f,
                    "lowered for waves of {lanes} lanes, asked for another size"
                )
            }
        }
    }
}

impl std::error::Error for DrawError {}

/// The slot of the `stops` buffer that counts lanes stopped by the step
/// limit.
pub(crate) const STEP_LIMIT_SLOT: usize = 0;
/// The slot that counts lanes that ran to the end but whose exports have
/// no meaning in the stage (what `export::meaning` refuses, an export to a
/// target the stage has no output for, or none where it needs one).
pub(crate) const NO_MEANING_SLOT: usize = 1;
/// The slot of the first of the program's stop reasons
/// ([`Lowered::stops`]), the others following in order.
pub(crate) const FIRST_REASON_SLOT: usize = 2;

/// Dwords of a draw entry's `stops` buffer for a program of `reasons` stop
/// reasons: one per [`DrawStop`] it can give.
pub(crate) fn stop_slots(reasons: usize) -> usize {
    FIRST_REASON_SLOT + reasons
}

/// What each slot of a draw entry's `stops` buffer counts, in slot order,
/// for a program whose stop table is `stops`: the step limit, an export
/// with no meaning, then each stop reason as it prints.
pub fn draw_stop_names(stops: &[Stop]) -> Vec<String> {
    let mut names = vec![
        "the step limit".to_string(),
        "an export with no meaning in the stage".to_string(),
    ];
    names.extend(stops.iter().map(Stop::to_string));
    debug_assert_eq!(names.len(), stop_slots(stops.len()));
    names
}

/// The slots of a `stops` buffer, in [`draw_stop_names`]' order, that
/// count a load from memory the wave was not given, or a non-scalar load
/// not dword-aligned (`anaconda_wave::memory::NOT_GIVEN`; a scalar load
/// not aligned stops as `SCALAR_UNALIGNED`), in a program whose stop table is
/// `stops`, a callee's code run's included: the stops that the address an
/// entry that learns reported may explain (docs/shader-draw-form.md §12.4
/// steps 56 and 134).
pub fn not_given_stop_slots(stops: &[Stop]) -> Vec<usize> {
    fn not_given(error: &Error) -> bool {
        match error {
            Error::Refused { refusal, .. } => *refusal == NOT_GIVEN,
            Error::InRun { error, .. } => not_given(error),
            _ => false,
        }
    }
    (FIRST_REASON_SLOT..)
        .zip(stops)
        .filter(|(_, stop)| matches!(stop, Stop::Program(e) if not_given(e)))
        .map(|(slot, _)| slot)
        .collect()
}

/// Why lanes of a draw drew nothing, as the `stops` buffer counts them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrawStop {
    /// The step limit.
    StepLimit,
    /// The run ended, but an export has no meaning in the stage.
    NoMeaning,
    /// One of the program's stop reasons ([`Lowered::stops`]).
    Program(Stop),
}

impl Lowered {
    /// The stop slots of a draw entry's `stops` buffer, a dword each: one
    /// per [`DrawStop`] the program can give. The buffer of an entry that
    /// learns has [`miss_dwords`](Lowered::miss_dwords) after them.
    pub fn draw_stop_slots(&self) -> usize {
        stop_slots(self.stops().len())
    }

    /// Each reason with lanes stopped in `counts`, a draw's `stops` buffer
    /// read back, with their number. Each such reason is counted once in
    /// `tally` as `Hatch::ShaderStopped`: how often the host shades a
    /// vertex is its own choice, so the count says only that a reason was
    /// reached. A shader with [`approximations`](Lowered::approximations)
    /// is counted once as `Hatch::ShaderApproximate`.
    ///
    /// Panics when `counts` is not [`draw_stop_slots`](Lowered::draw_stop_slots)
    /// long.
    pub fn draw_outcome(&self, counts: &[u32], tally: &HatchTally) -> Vec<(DrawStop, u32)> {
        assert_eq!(
            counts.len(),
            self.draw_stop_slots(),
            "a stops buffer of this program"
        );
        self.count_approximate(tally);
        let reasons = self.stops().iter().cloned().map(DrawStop::Program);
        let stops = [DrawStop::StepLimit, DrawStop::NoMeaning]
            .into_iter()
            .chain(reasons);
        let reached: Vec<(DrawStop, u32)> = stops
            .zip(counts.iter().copied())
            .filter(|(_, count)| *count != 0)
            .collect();
        for _ in &reached {
            tally.add(Hatch::ShaderStopped);
        }
        reached
    }
}

/// The invocation's state and the helpers both draw entries use.
/// `stops` is the UAV register of the stops buffer.
fn draw_state(lowered: &Lowered, stops: u8) -> String {
    let mut text = String::new();
    let constants = [
        ("LAUNCH_DWORDS", SLOTS as u32),
        ("EXPORT_WRITTEN", ExportFlags::WRITTEN),
        ("EXPORT_ENABLE_SHIFT", ExportFlags::ENABLE_SHIFT),
        ("EXPORT_COMPR", ExportFlags::COMPR),
        ("EXPORT_VM", ExportFlags::VM),
        ("EXPORT_LANES_AT", ExportSlot::LANES_AT as u32),
        ("EXPORT_VALUES_AT", ExportSlot::VALUES_AT as u32),
        ("FORMAT_R32", ColourFormat::R32.field()),
        ("FORMAT_GR32", ColourFormat::Gr32.field()),
        ("FORMAT_AR32", ColourFormat::Ar32.field()),
        ("FORMAT_ABGR32", ColourFormat::Abgr32.field()),
        ("FORMAT_FP16_ABGR", ColourFormat::Abgr16Float.field()),
        ("FORMAT_UNORM16_ABGR", ColourFormat::Abgr16Unorm.field()),
        ("FORMAT_UINT16_ABGR", ColourFormat::Abgr16Uint.field()),
        ("STOP_STEP_LIMIT", STEP_LIMIT_SLOT as u32),
        ("STOP_NO_MEANING", NO_MEANING_SLOT as u32),
        ("STOP_FIRST_REASON", FIRST_REASON_SLOT as u32),
    ];
    for (name, value) in constants {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    text += &DRAW_STATE.replace("STOPS_REGISTER", &format!("u{stops}"));
    text += &lowered.memory_state();
    text += &lowered.program;
    text += COUNT_STOP;
    text += &lowered.report_miss(lowered.draw_stop_slots());
    text += RUN_UNLESS_LIMITED;
    text += DRAW_LAUNCH;
    text += match lowered.layout.lanes() {
        QUAD_LANES => QUAD_LANE,
        _ => ONE_LANE,
    };
    text += EXPORT_HELPERS;
    text
}

/// The state of a draw's invocation, and where its launch comes from.
const DRAW_STATE: &str = "
// The wave of this invocation.
static uint state[WAVE_DWORDS];
// A count for each reason a lane stops (see DrawStop::slot).
RWStructuredBuffer<uint> stops : register(STOPS_REGISTER);

uint ld(uint index)
{
return state[index];
}

void st(uint index, uint value)
{
state[index] = value;
}
";

/// Counts the wave in the `stops` buffer by its status, in the slots of
/// [`draw_stop_names`]: both draw entries and the compute entry of a
/// compute program ([`Lowered::compute_waves`]) use it, after the program.
pub(crate) const COUNT_STOP: &str = "
// Counts the lane as stopped, by its status: the step limit, a reason of
// the program's, or an export with no meaning where the run ended.
void count_stop()
{
uint status = ld(STATUS);
uint slot = STOP_NO_MEANING;
if (status == STEP_LIMITED)
{
slot = STOP_STEP_LIMIT;
}
else if (status != ENDED)
{
slot = STOP_FIRST_REASON + status - 1u;
}
InterlockedAdd(stops[slot], 1u);
}
";

/// Runs the wave unless a lane of its piece already stopped at the step
/// limit (docs/shader-draw-form.md §12.4 step 61): then it is left stopped
/// there unrun, so [`COUNT_STOP`] counts it in the same slot and a runaway
/// piece costs about one wave's run to the limit, not every wave's. The
/// read races on purpose: a lane that misses the count runs to the limit
/// itself, and the piece was already a stopped piece. With no limit
/// (`u32::MAX`) the slot never counts, so every lane runs. Both draw
/// entries call it in place of `run()`. A compute wave runs to its own
/// limit only: a launch test there would leave a later group unrun where
/// the group interpreter runs it. A mesh shader's waves pass counts no
/// stop and runs every wave. The slot is read once an
/// invocation.
pub(crate) const RUN_UNLESS_LIMITED: &str = "
// Runs the wave, or leaves it stopped at the step limit unrun once a lane
// of this piece stopped there before this invocation's first run.
// 0: not read yet, 1: no lane stopped there, 3: one did.
static uint limit_seen = 0u;
void run_unless_limited()
{
if (limit_seen == 0u)
{
if (stops[STOP_STEP_LIMIT] != 0u)
{
limit_seen = 3u;
}
else
{
limit_seen = 1u;
}
}
if (limit_seen == 3u)
{
st(STATUS, STEP_LIMITED);
}
else
{
run();
}
}
";

/// What both entries use after the program: the launch of one lane (a
/// quad's pixel entry then sets its own EXEC), and an export slot's fields.
const DRAW_LAUNCH: &str = "
// The state as the draw launches the wave: the launch block's scalar head
// (`launch`, declared with `memory`), zero elsewhere, EXEC the one lane.
void begin()
{
// Two loops: both arms of a ?: are read, and the launch block ends at
// LAUNCH_DWORDS.
for (uint i = 0u; i < LAUNCH_DWORDS; i++)
{
state[i] = launch[i];
}
for (uint j = LAUNCH_DWORDS; j < WAVE_DWORDS; j++)
{
state[j] = 0u;
}
st(EXEC, 1u);
st(EXEC + 1u, 0u);
}

bool written(uint first)
{
return (ld(first) & EXPORT_WRITTEN) != 0u;
}

uint enabled(uint first)
{
return ld(first) >> EXPORT_ENABLE_SHIFT & 15u;
}

bool compressed(uint first)
{
return (ld(first) & EXPORT_COMPR) != 0u;
}

bool valid_mask(uint first)
{
return (ld(first) & EXPORT_VM) != 0u;
}
";

/// Whether the invocation's lane is active at an export, and its dword of a
/// source: the one lane's.
const ONE_LANE: &str = "
bool active(uint first)
{
return (ld(first + EXPORT_LANES_AT) & 1u) != 0u;
}

uint source(uint first, uint index)
{
return ld(first + EXPORT_VALUES_AT + index);
}
";

/// [`ONE_LANE`] for a pixel's wave of its quad, and how each invocation of
/// the quad learns what all four are launched with.
const QUAD_LANE: &str = "
// The lane of this invocation's pixel: 0 to 3 are its quad's top left, top
// right, bottom left and bottom right pixels.
static uint own_lane = 0u;

bool active(uint first)
{
return (ld(first + EXPORT_LANES_AT) >> own_lane & 1u) != 0u;
}

uint source(uint first, uint index)
{
return ld(first + EXPORT_VALUES_AT + index * HELD + own_lane);
}

// The dword each pixel of the quad has as `own`, by lane. A float holds
// 16 bits, and the difference of two such numbers, exactly, so the fine
// derivatives of the two halves give the other pixels' as they are.
uint4 quad_dwords(uint own)
{
// To the right and below is a step on, to the left and above a step back.
float2 side = float2((own_lane & 1u) != 0u ? -1.0f : 1.0f, (own_lane & 2u) != 0u ? -1.0f : 1.0f);
precise float2 here = float2(own & 0xffffu, own >> 16);
precise float2 beside = here + side.x * ddx_fine(here);
precise float2 above_below = here + side.y * ddy_fine(here);
precise float2 across = beside + side.y * ddy_fine(beside);
uint4 low = uint4(here.x, beside.x, above_below.x, across.x);
uint4 high = uint4(here.y, beside.y, above_below.y, across.y);
uint4 dwords = low | high << 16;
dwords = (own_lane & 1u) != 0u ? dwords.yxwz : dwords;
return (own_lane & 2u) != 0u ? dwords.zwxy : dwords;
}

// A number of its own for each pixel of a quad, which the others can work
// out: what quad_read checks the derivatives with. Any two odd numbers whose
// halves have bits all over do.
static const uint MARK_X = 0x9e3779b1u;
static const uint MARK_Y = 0x85ebca77u;
uint quad_mark(uint2 pixel)
{
return pixel.x * MARK_X ^ pixel.y * MARK_Y;
}

// Whether quad_dwords gives `pixel` its quad's dwords: a host is not held to
// exact derivatives.
bool quad_read(uint2 pixel)
{
uint2 first = pixel & ~1u;
uint4 want = uint4(quad_mark(first), quad_mark(first + uint2(1u, 0u)), quad_mark(first + uint2(0u, 1u)), quad_mark(first + 1u));
return all(quad_dwords(quad_mark(pixel)) == want);
}
";

/// What both entries use after [`ONE_LANE`] or [`QUAD_LANE`]: an export
/// slot's dwords and colour.
const EXPORT_HELPERS: &str = "
// The dwords of the export at first, zero where a source is not enabled.
uint4 sources(uint first)
{
uint enable = enabled(first);
uint4 on = uint4(enable & 1u, enable >> 1 & 1u, enable >> 2 & 1u, enable >> 3 & 1u);
uint4 dwords = uint4(source(first, 0u), source(first, 1u), source(first, 2u), source(first, 3u));
return dwords * on;
}

// An active lane's colour from the export at first, read by format as
// export::meaning reads it; ok is cleared where it has none, and a channel
// the export gives no value is zero.
float4 colour(uint first, uint format, inout bool ok)
{
uint enable = enabled(first);
bool packed = format == FORMAT_FP16_ABGR || format == FORMAT_UNORM16_ABGR || format == FORMAT_UINT16_ABGR;
if (compressed(first) != packed || enable == 0u)
{
ok = false;
}
uint4 dwords = sources(first);
if (packed)
{
// Each dword is enabled by its two bits, both or neither: red and green
// in source 0's register, blue and alpha in source 2's.
uint low = enable & 3u;
uint high = enable >> 2 & 3u;
if ((low != 0u && low != 3u) || (high != 0u && high != 3u))
{
ok = false;
}
uint4 halves = uint4(dwords.x & 0xffffu, dwords.x >> 16, dwords.z & 0xffffu, dwords.z >> 16);
if (format == FORMAT_UINT16_ABGR)
{
return asfloat(halves);
}
return format == FORMAT_UNORM16_ABGR ? float4(halves) / 65535.0f : f16tof32(halves);
}
// The sources each 32-bit format takes.
uint takes = 0u;
if (format == FORMAT_R32)
{
takes = 1u;
}
else if (format == FORMAT_GR32 || format == FORMAT_AR32)
{
takes = 3u;
}
else if (format == FORMAT_ABGR32)
{
takes = 15u;
}
if ((enable & ~takes) != 0u)
{
ok = false;
}
float4 value = asfloat(dwords);
// 32_AR: alpha is in dword 1.
return format == FORMAT_AR32 ? float4(value.x, 0.0f, 0.0f, value.y) : value;
}
";

/// The export slots of the program by kind, with their first dwords.
pub(crate) fn exports(lowered: &Lowered, kind: Kind) -> Vec<(u8, usize)> {
    let placed = lowered.layout.placed();
    let slots = placed.filter_map(|(slot, first)| match slot {
        Slot::Export(target) if Kind::of(target) == Some(kind) => Some((target, first)),
        _ => None,
    });
    slots.collect()
}

/// The fields of the structure a vertex hands on and a pixel takes in: the
/// position, then each parameter by number, so that the host matches them
/// register for register.
pub(crate) fn stage_fields<'a>(parameters: impl IntoIterator<Item = &'a u8>) -> String {
    let mut text = String::from("float4 position : SV_Position;\n");
    for n in parameters {
        let _ = writeln!(text, "nointerpolation uint4 param{n} : PARAM{n};");
    }
    text
}

/// The parameter numbers structure `name` of entry text `hlsl` declares,
/// in declaration order (its `PARAMn` semantics, as [`stage_fields`]
/// writes them): empty for no such structure, or for what a setup entry
/// hands on ([`linked_fields`]). A refused pipeline's line gives the vertex
/// side's `Vertex` and the pixel's `Linked` by it, as the host matches them
/// register for register.
pub fn declared_parameters(hlsl: &str, name: &str) -> Vec<u8> {
    let Some(start) = hlsl.find(&format!("struct {name}\n")) else {
        return Vec::new();
    };
    let body = &hlsl[start..];
    let body = &body[..body.find("};").unwrap_or(body.len())];
    body.lines()
        .filter_map(|line| {
            let (_, n) = line.trim().strip_suffix(';')?.rsplit_once(": PARAM")?;
            n.parse().ok()
        })
        .collect()
}

/// The fields a setup geometry entry hands on and an interpolating pixel
/// takes in: the position, the dwords the pixel reads, and the
/// barycentrics, which the host interpolates.
fn linked_fields(setup: &Setup) -> String {
    let mut text = stage_fields(&[]);
    for k in 0..setup.dwords().len().div_ceil(CHANNELS) {
        let _ = writeln!(text, "nointerpolation uint4 flat{k} : FLAT{k};");
    }
    text + "float2 bary : BARY;\n"
}

/// The geometry entry that draws a console rectangle list as triangles
/// (docs/shader-draw-form.md §3, rectangle lists): HLSL for
/// [`GEOMETRY_PROFILE`], entry point [`ENTRY`](crate::ENTRY), placed
/// after a vertex entry that hands on `handed_on`
/// ([`Lowered::handed_on`]). It takes each primitive's three corners and
/// makes the choices [`fourth`](crate::fourth) makes, with the same
/// integer comparisons. A rectangle is drawn as the three corners as
/// given, then the fourth corner with the pivot's previous and next
/// corners, each a strip of its own. With no `setup`, every vertex
/// carries vertex 0's parameters, and it hands on the `Vertex` it takes
/// and no `SV_PrimitiveID`, which no pixel entry reads yet: position and
/// [`PARAMETERS_OUT`] parameters fill all 32 geometry output registers.
/// With a `setup`, it hands on what an interpolating pixel takes, as
/// [`triangle`] does: the rectangle is one primitive, so all six vertices
/// carry the differences of the three given corners, and the fourth
/// corner's barycentrics are [`fourth_barycentrics`]. Each
/// [`GeometryStop`] reached is counted in `RWStructuredBuffer<uint> stops`
/// at UAV register [`GEOMETRY_STOPS`], one zeroed dword per reason in
/// [`GeometryStop::slot`] order.
pub fn rectangle(handed_on: &[u8], setup: Option<&Setup>) -> String {
    let mut text = geometry_head(handed_on, setup);
    let _ = writeln!(
        text,
        "static const uint STOP_NOT_FLAT = {}u;",
        GeometryStop::NotFlat.slot()
    );
    let _ = writeln!(
        text,
        "static const uint STOP_NOT_ALIGNED = {}u;",
        GeometryStop::NotAligned.slot()
    );
    text += RECTANGLE_HELPERS;
    let out = if setup.is_some() { "Linked" } else { "Vertex" };
    let _ = write!(
        text,
        "
[maxvertexcount(6)]
void main(triangle Vertex v[3], inout TriangleStream<{out}> strip)
{{
uint4 corners[3];
corners[0] = asuint(v[0].position);
corners[1] = asuint(v[1].position);
corners[2] = asuint(v[2].position);
Rect rect = fourth(corners);
if (rect.stop != STOP_NONE)
{{
InterlockedAdd(stops[rect.stop], 1u);
}}
if (!rect.drawn)
{{
return;
}}
"
    );
    let bary = |corner: &str| match setup {
        Some(_) => format!("out_corner.bary = {corner};\n"),
        None => String::new(),
    };
    match setup {
        Some(setup) => text += &setup_body(setup, "out_corner"),
        None => {
            text += "Vertex out_corner;\n";
            for n in handed_on {
                let _ = writeln!(text, "out_corner.param{n} = v[0].param{n};");
            }
        }
    }
    let _ = write!(
        text,
        "for (uint c = 0u; c < 3u; c++)
{{
out_corner.position = asfloat(corners[c]);
{}strip.Append(out_corner);
}}
strip.RestartStrip();
uint4 second[3] = {{ rect.fourth, corners[(rect.pivot + 2u) % 3u], corners[(rect.pivot + 1u) % 3u] }};
",
        bary("BARY[c]")
    );
    if setup.is_some() {
        text += "float2 second_bary[3] = { FOURTH_BARY[rect.pivot], BARY[(rect.pivot + 2u) % 3u], BARY[(rect.pivot + 1u) % 3u] };\n";
    }
    let _ = write!(
        text,
        "for (uint s = 0u; s < 3u; s++)
{{
out_corner.position = asfloat(second[s]);
{}strip.Append(out_corner);
}}
strip.RestartStrip();
}}
",
        bary("second_bary[s]")
    );
    indented(&text)
}

/// The setup geometry entry of a triangle list whose pixel interpolates
/// (docs/shader-draw-form.md §11.5): HLSL for [`GEOMETRY_PROFILE`], entry
/// point [`ENTRY`](crate::ENTRY), placed after a vertex entry that hands
/// on `handed_on` and before a pixel entry that takes `setup`. For each
/// triangle it makes the P10 and P20 the pixel reads, each as
/// `anaconda_wave::input::setup` makes it, through one `float_add` call
/// of the shared software floats, and hands on the three vertices in
/// order with vertex 0's parameters, those differences and the
/// barycentrics [`BARYCENTRICS`]. A difference that is not established
/// drops the primitive, counted as [`GeometryStop::SetupNan`] or
/// [`GeometryStop::SetupDenormal`] in `stops` at UAV register
/// [`GEOMETRY_STOPS`]; a primitive with a NaN position, a vertex the
/// vertex entry stopped, is dropped uncounted.
pub fn triangle(handed_on: &[u8], setup: &Setup) -> String {
    let mut text = geometry_head(handed_on, Some(setup));
    text += "
[maxvertexcount(3)]
void main(triangle Vertex v[3], inout TriangleStream<Linked> strip)
{
";
    // The input array `v` is indexed by literals only: FXC refuses an
    // index it cannot fold (X4576, run 159), so each corner is written out.
    for c in 0..3 {
        let _ = write!(
            text,
            "uint4 position{c} = asuint(v[{c}].position);
if (is_nan(position{c}.x) || is_nan(position{c}.y) || is_nan(position{c}.z) || is_nan(position{c}.w))
{{
return;
}}
"
        );
    }
    text += &setup_body(setup, "out_vertex");
    for c in 0..3 {
        let _ = write!(
            text,
            "out_vertex.position = v[{c}].position;
out_vertex.bary = BARY[{c}];
strip.Append(out_vertex);
"
        );
    }
    text += "}
";
    indented(&text)
}

/// What both geometry entries start with: the software floats, the stops
/// buffer and the structures they take and, with a `setup`, hand on.
fn geometry_head(handed_on: &[u8], setup: Option<&Setup>) -> String {
    let mut text = float_constants() + FLOAT;
    let constants = [
        ("MAGNITUDE", MAGNITUDE),
        ("INFINITY", INFINITY),
        ("STOP_SETUP_NAN", GeometryStop::SetupNan.slot() as u32),
        (
            "STOP_SETUP_DENORMAL",
            GeometryStop::SetupDenormal.slot() as u32,
        ),
    ];
    for (name, value) in constants {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    let _ = write!(
        text,
        "RWStructuredBuffer<uint> stops : register(u{GEOMETRY_STOPS});

struct Vertex
{{
{}}};
",
        stage_fields(handed_on)
    );
    let Some(setup) = setup else {
        return text;
    };
    let _ = write!(text, "\nstruct Linked\n{{\n{}}};\n", linked_fields(setup));
    let float2 = |[i, j]: [i32; 2]| format!("float2({i}.0f, {j}.0f)");
    let fourth: Vec<String> = (0..3).map(|p| float2(fourth_barycentrics(p))).collect();
    let corners: Vec<String> = BARYCENTRICS.into_iter().map(float2).collect();
    let differences = setup.differences();
    // A table of none is not HLSL: one unused entry stands in.
    let table: Vec<String> = differences
        .iter()
        .map(|(at, vertex)| format!("uint2({at}u, {vertex}u)"))
        .collect();
    let table = if table.is_empty() {
        vec!["uint2(0u, 1u)".to_string()]
    } else {
        table
    };
    let _ = write!(
        text,
        "static const float2 BARY[3] = {{ {} }};
static const float2 FOURTH_BARY[3] = {{ {} }};
static const uint VALUES = {}u;
static const uint DIFFERENCES = {}u;
// Each difference: its dword among a corner's values, and the vertex less vertex 0.
static const uint2 DIFFERENCE[{}] = {{ {} }};
",
        corners.join(", "),
        fourth.join(", "),
        setup.differenced().1.max(1),
        differences.len(),
        table.len(),
        table.join(", ")
    );
    text
}

/// The lines of a geometry entry's `main` that make `setup`'s differences
/// of the corners `v`, drop the primitive with its reason counted where
/// one is not established, and fill `out` but for its position and
/// barycentrics. There is one `float_add` call, in a loop: FXC inlines every
/// call, and took 24 s over 80 of them.
fn setup_body(setup: &Setup, out: &str) -> String {
    // One array, a corner's values after another's: FXC reads an array of
    // three back from `v`, which the loop below may not index.
    let mut text = String::from("uint values[3u * VALUES];\n");
    let (differenced, _) = setup.differenced();
    // Each corner written out: `v` takes literal indices only (X4576).
    for k in 0..3 {
        if differenced.is_empty() {
            // Never read: no difference is made, but FXC wants it written.
            let _ = writeln!(text, "values[{k}u * VALUES] = 0u;");
        }
        for (n, first) in &differenced {
            for at in 0..setup.floats(*n) {
                let dword = format!("v[{k}].param{n}[{}u]", at % CHANNELS);
                let value = if setup.halves.contains(n) {
                    format!("widened_half({dword} >> {}u)", half_shift(at))
                } else {
                    dword
                };
                let _ = writeln!(text, "values[{k}u * VALUES + {}u] = {value};", first + at);
            }
        }
    }
    text += "uint diffs[2][VALUES];
for (uint i = 0u; i < VALUES; i++)
{
diffs[0][i] = 0u;
diffs[1][i] = 0u;
}
uint why = 0u;
[loop] for (uint d = 0u; d < DIFFERENCES; d++)
{
uint2 difference = DIFFERENCE[d];
uint made = 0u;
uint value = float_add(values[difference.y * VALUES + difference.x], values[difference.x] ^ FLOAT_SIGN, made);
diffs[difference.y - 1u][difference.x] = value;
if (why == 0u)
{
why = made;
}
}
if (why != 0u)
{
InterlockedAdd(stops[why == FLOAT_NAN ? STOP_SETUP_NAN : STOP_SETUP_DENORMAL], 1u);
return;
}
";
    let _ = writeln!(text, "Linked {out};");
    let dwords = setup.dwords().into_iter().map(|(param, n, chan)| {
        let index = match param {
            Param::P0 => return format!("v[0].param{n}[{chan}u]"),
            Param::P10 => 0,
            Param::P20 => 1,
        };
        let difference = |at: usize| format!("diffs[{index}][{}u]", differenced[&n] + at);
        let half = |at: usize| {
            format!(
                "(half_rounded({}, false) << {}u)",
                difference(at),
                half_shift(at)
            )
        };
        match setup.halves.contains(&n) {
            true => format!("{} | {}", half(chan), half(CHANNELS + chan)),
            false => difference(chan),
        }
    });
    let mut dwords: Vec<String> = dwords.collect();
    // A register is written whole, or FXC refuses the entry.
    dwords.resize(dwords.len().next_multiple_of(CHANNELS), "0u".to_string());
    for (k, register) in dwords.chunks(CHANNELS).enumerate() {
        let _ = writeln!(text, "{out}.flat{k} = uint4({});", register.join(", "));
    }
    text
}

/// The geometry entry's reading of three corners, as `rect::fourth`.
const RECTANGLE_HELPERS: &str = "
// No stop: the rectangle is drawn, or dropped uncounted.
static const uint STOP_NONE = 0xffffffffu;
static const uint X = 0u;
static const uint Y = 1u;
static const uint Z = 2u;
static const uint W = 3u;

struct Rect
{
bool drawn;
uint stop;
uint pivot;
uint4 fourth;
};

// Float equality of two dwords that are not NaN: +0 equals -0.
bool same(uint a, uint b)
{
return a == b || ((a | b) & MAGNITUDE) == 0u;
}

bool above_zero(uint bits)
{
return asint(bits) > 0;
}

bool level(uint4 corners[3], uint i)
{
return same(corners[0][i], corners[1][i]) && same(corners[0][i], corners[2][i]);
}

bool coincide(uint4 a, uint4 b)
{
return same(a[X], b[X]) && same(a[Y], b[Y]);
}

Rect fourth(uint4 corners[3])
{
Rect rect;
rect.drawn = false;
rect.stop = STOP_NONE;
rect.pivot = 0u;
rect.fourth = uint4(0u, 0u, 0u, 0u);
for (uint c = 0u; c < 3u; c++)
{
for (uint k = 0u; k < 4u; k++)
{
if (is_nan(corners[c][k]))
{
return rect;
}
}
}
bool positive = above_zero(corners[0][W]) && above_zero(corners[1][W]) && above_zero(corners[2][W]);
if (!level(corners, Z) || !level(corners, W) || !positive)
{
rect.stop = STOP_NOT_FLAT;
return rect;
}
bool equal = coincide(corners[0], corners[1]) || coincide(corners[0], corners[2]) || coincide(corners[1], corners[2]);
if (equal || level(corners, X) || level(corners, Y))
{
return rect;
}
for (uint pivot = 0u; pivot < 3u; pivot++)
{
uint4 p = corners[pivot];
uint4 next = corners[(pivot + 1u) % 3u];
uint4 previous = corners[(pivot + 2u) % 3u];
bool x_next = same(p[X], next[X]);
bool x_previous = same(p[X], previous[X]);
bool y_next = same(p[Y], next[Y]);
bool y_previous = same(p[Y], previous[Y]);
if ((x_next && y_previous) || (x_previous && y_next))
{
rect.drawn = true;
rect.pivot = pivot;
rect.fourth = uint4(x_next ? previous[X] : next[X], y_next ? previous[Y] : next[Y], p[Z], p[W]);
return rect;
}
}
rect.stop = STOP_NOT_ALIGNED;
return rect;
}
";

/// The parameter attribute `attr` reads by `linkage`: one that exists and
/// that the vertex drawn with hands on.
fn linked(linkage: &Linkage, attr: u8) -> Result<u8, DrawError> {
    let parameter = linkage.parameters.get(usize::from(attr)).copied();
    let handed = |p: &u8| linkage.handed_on.as_ref().map_or(true, |h| h.contains(p));
    parameter
        .filter(|p| *p < PARAMETERS && handed(p))
        .ok_or(DrawError::AttributeNotLinked(attr))
}

/// Clears `ok` where any export to `slots` was made.
fn refuse_written(text: &mut String, slots: &[(u8, usize)]) {
    for (_, first) in slots {
        let _ = writeln!(text, "if (written({first}u))\n{{\nok = false;\n}}");
    }
}

/// Refuses a wave that sent a mesh group's allocation request: the request
/// has a meaning only in a mesh group (§12), never in a draw's vertex or
/// pixel, so it must not be dropped there.
fn refuse_alloc(text: &mut String) {
    let _ = writeln!(
        text,
        "if (ld({}u) != 0u)\n{{\nok = false;\n}}",
        crate::state::ALLOC_SENT
    );
}

impl Lowered {
    /// The vertex entry of a program lowered for one lane: HLSL for
    /// [`VERTEX_PROFILE`], entry point [`ENTRY`](crate::ENTRY). Its
    /// bindings are `memory` (t0), as the compute entry's, and the draw's
    /// launch block ([`Layout::launch`](crate::Layout::launch)),
    /// `StructuredBuffer<uint> launch : register(t1)`, whose head it is
    /// launched with and whose tail says where `memory` is, and
    /// the counts of its lanes' stops, `RWStructuredBuffer<uint> stops`
    /// at UAV register [`VERTEX_STOPS`], of [`draw_stop_slots`](Lowered::draw_stop_slots)
    /// and [`miss_dwords`](Lowered::miss_dwords) zeroed dwords (a vertex stage writing it needs a device of feature
    /// level 11_1 or above). It
    /// hands on `pos0` as `SV_Position` and each parameter `n` the program
    /// exports as `nointerpolation uint4` `PARAMn`, its channels not
    /// enabled zero.
    ///
    /// A program lowered with a fetch ([`lower_lane_fetching`](crate::lower_lane_fetching))
    /// reads its vertex index from v0 as launched, so `launch` must give it
    /// there: otherwise every vertex would fetch from what v0 holds by
    /// default ([`DrawError::FetchIndex`]).
    pub fn vertex(&self, launch: &Launch) -> Result<String, DrawError> {
        self.one_lane()?;
        if self.fetches && launch.vertex_index != Some(VERTEX_INDEX) {
            return Err(DrawError::FetchIndex(launch.vertex_index));
        }
        let parameters = exports(self, Kind::Parameter);
        if parameters.len() > PARAMETERS_OUT {
            return Err(DrawError::TooManyParameters(parameters.len()));
        }
        let positions = exports(self, Kind::Position);
        let (pos0, others): (Vec<_>, Vec<_>) = positions
            .into_iter()
            .partition(|(target, _)| *target == EXP_POS_FIRST);

        let mut text = draw_state(self, VERTEX_STOPS);
        text += &format!(
            "\nstruct Vertex\n{{\n{}}};\n",
            stage_fields(&self.handed_on())
        );
        text += "\nVertex main(uint vertex : SV_VertexID, uint instance : SV_InstanceID)\n{\nbegin();\n";
        if let Some(reg) = launch.vertex_index {
            if let Some(first) = self.layout.first(Slot::Vgpr(reg)) {
                let _ = writeln!(text, "st({first}u, vertex);");
            }
        }
        // Both leave the draw's start out, as the console's v0 and v3 do.
        let instance_vgpr = INSTANCE_ID_VGPR as u8;
        let instance_at = (launch.vertex_index != Some(instance_vgpr))
            .then(|| self.layout.first(Slot::Vgpr(instance_vgpr)))
            .flatten();
        if let Some(first) = instance_at {
            let _ = writeln!(text, "st({first}u, instance);");
        }
        text += "run_unless_limited();\nVertex result;\nbool ok = ld(STATUS) == ENDED;\n";
        // Only pos0 and parameters have a meaning in a vertex.
        refuse_written(&mut text, &others);
        refuse_written(&mut text, &exports(self, Kind::Colour));
        refuse_written(&mut text, &exports(self, Kind::Primitive));
        refuse_alloc(&mut text);
        for (target, first) in &parameters {
            let n = target - EXP_PARAM_FIRST;
            let _ = write!(
                text,
                "result.param{n} = uint4(0u, 0u, 0u, 0u);
if (written({first}u))
{{
if (compressed({first}u) || !active({first}u))
{{
ok = false;
}}
result.param{n} = sources({first}u);
}}
"
            );
        }
        match pos0.first() {
            Some((_, first)) => {
                let _ = write!(
                    text,
                    "if (!written({first}u) || enabled({first}u) != 15u || compressed({first}u) || !active({first}u))
{{
ok = false;
}}
uint4 position = uint4(source({first}u, 0u), source({first}u, 1u), source({first}u, 2u), source({first}u, 3u));
"
                );
            }
            None => text += "ok = false;\nuint4 position = uint4(0u, 0u, 0u, 0u);\n",
        }
        // A NaN position drops the vertex's primitives.
        text += self.count_stopped();
        text += "result.position = asfloat(ok ? position : uint4(0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u));\nreturn result;\n}\n";
        Ok(indented(&(self.head.clone() + &text)))
    }

    /// The parameters [`vertex`](Lowered::vertex) hands on, in order: those
    /// the program exports, by number. Every stage declares them in this
    /// order, as the pixel takes them in: the layout's order is the order
    /// its slots were first visited, which a branch can put out of order,
    /// and the host matches the stages register for register (§12.4
    /// step 54).
    pub fn handed_on(&self) -> Vec<u8> {
        let parameters = exports(self, Kind::Parameter);
        let mut handed_on: Vec<u8> = parameters
            .iter()
            .map(|(target, _)| target - EXP_PARAM_FIRST)
            .collect();
        handed_on.sort_unstable();
        handed_on
    }

    /// What the pixel entry of this program takes from a setup geometry
    /// entry, its attributes linked by `linkage`, launched by `launch`:
    /// `None` when it reads no P10 or P20 and not the I or J `launch`
    /// names, so it needs none (docs/shader-draw-form.md §11.5).
    pub fn setup(
        &self,
        linkage: &Linkage,
        launch: &PixelLaunch,
    ) -> Result<Option<Setup>, DrawError> {
        let (mut read, mut diff10, mut diff20) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        // Whether each parameter's differences are read as half floats.
        let mut halves = BTreeMap::new();
        for (attr, chan, param, word, _) in self.attributes() {
            let p = linked(linkage, attr)?;
            let list = match param {
                Param::P0 => {
                    *read.entry(p).or_insert(0u8) |= 1 << chan;
                    continue;
                }
                Param::P10 => &mut diff10,
                Param::P20 => &mut diff20,
            };
            if *halves.entry(p).or_insert(word.is_some()) != word.is_some() {
                return Err(DrawError::MixedInterpolation(p));
            }
            let high = word == Some(Field::HIGH_WORD);
            *list.entry(p).or_insert(0u8) |=
                1 << (usize::from(chan) + usize::from(high) * CHANNELS);
        }
        let reads_barycentrics = launch.barycentrics.is_some_and(|first| {
            [first, first.saturating_add(1)]
                .iter()
                .any(|reg| self.layout.first(Slot::Vgpr(*reg)).is_some())
        });
        if diff10.is_empty() && diff20.is_empty() && !reads_barycentrics {
            return Ok(None);
        }
        let setup = Setup {
            read: read.into_iter().collect(),
            diff10: diff10.into_iter().collect(),
            diff20: diff20.into_iter().collect(),
            halves: halves
                .into_iter()
                .filter(|(_, h)| *h)
                .map(|(p, _)| p)
                .collect(),
        };
        match setup.inputs() {
            n if n > STAGE_REGISTERS => Err(DrawError::TooManyInputs(n)),
            _ => Ok(Some(setup)),
        }
    }

    /// The attribute slots the program reads, each with the word it reads
    /// as a half float, if it does, and its first dword.
    fn attributes(&self) -> Vec<(u8, u8, Param, Option<Field>, usize)> {
        let placed = self.layout.placed();
        let slots = placed.filter_map(|(slot, first)| match slot {
            Slot::Attribute(attr, chan, param) => Some((attr, chan, param, None, first)),
            Slot::HalfAttribute(attr, chan, param, word) => {
                Some((attr, chan, param, Some(word), first))
            }
            _ => None,
        });
        slots.collect()
    }

    /// The pixel entry of a program lowered for one lane, or for its quad's
    /// four ([`lower_quad`](crate::lower_quad)): HLSL for
    /// [`PIXEL_PROFILE`], entry point [`ENTRY`](crate::ENTRY), with the
    /// vertex entry's bindings but `stops`, at UAV register
    /// [`PIXEL_STOPS`]. Attribute `n` reads the
    /// `nointerpolation uint4` input `PARAMp`, `p` its parameter in
    /// `linkage`; each colour slot in `targets` is drawn to its target,
    /// read by its format, as `SV_Targett`. A pixel not active at a colour
    /// export with `vm`, or at one to `null`, is discarded; one active at
    /// that to `null` needs no target. A program that reads a P10 or P20
    /// ([`Lowered::setup`]) takes what its setup geometry entry hands on,
    /// and I and J from its barycentrics into the VGPRs `launch` names
    /// (docs/shader-draw-form.md §11.5).
    ///
    /// A quad's entry launches the wave of its pixel's quad
    /// (docs/shader-draw-form.md §11.7): EXEC is the pixels the host covers
    /// (`SV_Coverage`, which is 0 in the invocation it adds for a pixel it
    /// does not), I and J are each pixel's own, and an attribute, the same
    /// for the whole primitive, is in every lane. A write in it is the
    /// entry's own pixel's, as the host runs the entry for each. Where the host's
    /// derivatives do not give the other pixels' values exactly, the wave is
    /// not run and stops as
    /// [`QUAD_NOT_READ`](anaconda_wave::launch::QUAD_NOT_READ).
    pub fn pixel(
        &self,
        linkage: &Linkage,
        targets: &[ColourTarget],
        launch: &PixelLaunch,
    ) -> Result<String, DrawError> {
        let quad = self.layout.lanes() == QUAD_LANES;
        if !quad {
            self.one_lane()?;
        }
        let (mut slots, mut ends) = (BTreeSet::new(), BTreeSet::new());
        for t in targets {
            let fits = t.slot <= EXP_MRT_LAST && t.target < TARGETS;
            if !fits || !slots.insert(t.slot) || !ends.insert(t.target) {
                return Err(DrawError::Targets(*t));
            }
        }
        let attributes = self.attributes();
        let mut inputs = BTreeSet::new();
        for (attr, ..) in &attributes {
            inputs.insert(linked(linkage, *attr)?);
        }
        let setup = self.setup(linkage, launch)?;
        let barycentrics = match (&setup, launch.barycentrics) {
            (Some(_), None) => return Err(DrawError::NoSetupStage),
            (Some(_), Some(first)) => Some(first),
            (None, _) => None,
        };

        let mut text = draw_state(self, PIXEL_STOPS);
        // The position first, then the parameters by number, as the vertex
        // or setup geometry entry hands them on: the host matches a
        // pixel's inputs to the stage before's outputs by register.
        let fields = match &setup {
            Some(setup) => linked_fields(setup),
            None => {
                if let Some(handed) = &linkage.handed_on {
                    inputs.extend(handed.iter().filter(|p| **p < PARAMETERS));
                }
                stage_fields(&inputs)
            }
        };
        text += &format!("\nstruct Linked\n{{\n{fields}}};\n");
        text += "\nstruct Pixel\n{\n";
        for t in targets {
            let kind = if t.integer { "uint4" } else { "float4" };
            let _ = writeln!(text, "{kind} target{0} : SV_Target{0};", t.target);
        }
        if targets.is_empty() {
            // Of no target: such a pixel gives its depth or is discarded.
            text += "float4 target0 : SV_Target0;\n";
        }
        text += "};\n\n";
        // What only a quad's entry takes in before it begins, in uniform
        // flow as the derivatives need.
        text += if quad {
            "Pixel main(Linked linked, uint covered : SV_Coverage)
{
uint2 pixel = uint2(linked.position.xy);
own_lane = (pixel.x & 1u) | (pixel.y & 1u) << 1;
bool read = quad_read(pixel);
uint4 covers = quad_dwords(covered);
"
        } else {
            "Pixel main(Linked linked)\n{\n"
        };
        let launched_barycentrics: Vec<(usize, &str)> = barycentrics
            .into_iter()
            .flat_map(|first| [(first, "x"), (first.saturating_add(1), "y")])
            .filter_map(|(reg, channel)| Some((self.layout.first(Slot::Vgpr(reg))?, channel)))
            .collect();
        if quad {
            for (_, channel) in &launched_barycentrics {
                let _ = writeln!(
                    text,
                    "uint4 bary_{channel} = quad_dwords(asuint(linked.bary.{channel}));"
                );
            }
        }
        let derivatives: Vec<(u8, usize)> = self
            .layout
            .placed()
            .filter_map(|(slot, first)| match slot {
                Slot::Derivative(k) => Some((k, first)),
                _ => None,
            })
            .collect();
        if !derivatives.is_empty() {
            if barycentrics.is_none() {
                return Err(DrawError::NoSetupStage);
            }
            // In uniform flow, before anything else: an image sample's
            // footprint (docs/shader-draw-form.md §11.10).
            text += "float2 bary_dx = ddx_fine(linked.bary);\nfloat2 bary_dy = ddy_fine(linked.bary);\n";
        }
        text += "begin();\n";
        if quad {
            text += "st(EXEC, dot(uint4(covers != 0u), uint4(1u, 2u, 4u, 8u)));\n";
            if self.stores || self.images.iter().any(|image| image.stored) {
                text += "own_lanes = 1u << own_lane;\n";
            }
        }
        if !self.images.is_empty() {
            text += "images_at = LAUNCH_IMAGES + 1u;\n";
        }
        for (k, first) in derivatives {
            let value = ["bary_dx.x", "bary_dx.y", "bary_dy.x", "bary_dy.y"][usize::from(k)];
            let _ = writeln!(text, "st({first}u, asuint({value}));");
        }
        for (at, channel) in launched_barycentrics {
            if quad {
                for lane in 0..QUAD_LANES {
                    let _ = writeln!(text, "st({}u, bary_{channel}[{lane}u]);", at + lane);
                }
            } else {
                let _ = writeln!(text, "st({at}u, asuint(linked.bary.{channel}));");
            }
        }
        // With no setup entry, a pixel reads P0s alone, each in its place.
        let handed_on = setup.as_ref().map(Setup::dwords);
        for (attr, chan, param, word, first) in &attributes {
            let p = linkage.parameters[usize::from(*attr)];
            let wanted = (*param, p, usize::from(*chan));
            let dword = match handed_on.iter().flatten().position(|d| *d == wanted) {
                Some(at) => format!("linked.flat{}[{}u]", at / CHANNELS, at % CHANNELS),
                None => format!("linked.param{p}[{chan}u]"),
            };
            let value = match word {
                Some(word) => format!("({dword} >> {}u) & {:#x}u", word.shift, u16::MAX),
                None => dword,
            };
            for lane in 0..self.layout.lanes() {
                let _ = writeln!(text, "st({}u, {value});", first + lane);
            }
        }
        if quad {
            // Its last stop is the quad not read (`lower_quad`).
            let unread = self.stops().len();
            let _ = writeln!(text, "if (!read)\n{{\nst(STATUS, {unread}u);\n}}\nelse\n{{");
        }
        text += "run_unless_limited();\n";
        text += if quad { "}\n" } else { "" };
        text += "Pixel result;\nbool ok = ld(STATUS) == ENDED;\n";
        let colours = exports(self, Kind::Colour);
        text += &validity(&colours);
        if targets.is_empty() {
            // Its depth, if an export says it is valid. A colour goes
            // nowhere, so it is refused below.
            text += "result.target0 = float4(0.0f, 0.0f, 0.0f, 0.0f);\nok = ok && (valid || not_valid);\n";
        }
        // Only colour exports have a meaning in a pixel.
        refuse_written(&mut text, &exports(self, Kind::Position));
        refuse_written(&mut text, &exports(self, Kind::Parameter));
        refuse_written(&mut text, &exports(self, Kind::Primitive));
        refuse_alloc(&mut text);
        for (slot, first) in &colours {
            if !slots.contains(slot) && *slot != EXP_NULL {
                refuse_written(&mut text, &[(*slot, *first)]);
            }
        }
        for t in targets {
            // An integer target takes the export's dwords as bits.
            let cast = if t.integer { "asuint" } else { "" };
            let _ = writeln!(
                text,
                "result.target{} = {cast}(float4(0.0f, 0.0f, 0.0f, 0.0f));",
                t.target
            );
            // A pixel that is not valid needs no colour.
            let Some((_, first)) = colours.iter().find(|(slot, _)| *slot == t.slot) else {
                // A target its pixels never export to.
                text += "ok = ok && not_valid;\n";
                continue;
            };
            let _ = write!(
                text,
                "if (not_valid || !written({first}u) || !active({first}u))
{{
ok = ok && not_valid;
}}
else
{{
result.target{target} = {cast}(colour({first}u, {format}u, ok));
}}
",
                target = t.target,
                format = t.format.field(),
            );
        }
        text += self.count_stopped();
        text += "if (not_valid || !ok)\n{\ndiscard;\n}\nreturn result;\n}\n";
        Ok(indented(&(self.head.clone() + &text)))
    }

    /// What a draw's entry does for a lane that is not `ok`: counts it and,
    /// where the entry learns, reports what its stopped wave was not given.
    fn count_stopped(&self) -> &'static str {
        match self.learns() {
            false => "if (!ok)\n{\ncount_stop();\n}\n",
            true => "if (!ok)\n{\ncount_stop();\nreport_miss();\n}\n",
        }
    }

    fn one_lane(&self) -> Result<(), DrawError> {
        match self.layout.lanes() {
            1 => Ok(()),
            lanes => Err(DrawError::NotOneLane(lanes)),
        }
    }
}

/// The statements that say whether the pixel is valid, by its exports to
/// `colours`, each with its slot's first dword, as [`export::valid`] does:
/// `valid`, `not_valid`, or neither where no export says so. Where they
/// differ and the last is not known, `ok` is false.
fn validity(colours: &[(u8, usize)]) -> String {
    let mut text = "bool valid = false;\nbool not_valid = false;\n".to_string();
    for (_, first) in colours {
        let _ = write!(
            text,
            "if (valid_mask({first}u))
{{
valid = valid || active({first}u);
not_valid = not_valid || !active({first}u);
}}
"
        );
    }
    // Of one export there is none to differ from.
    if colours.len() > 1 {
        for (_, first) in colours {
            let _ = write!(
                text,
                "if (valid_mask({first}u) && (ld({first}u) & {}u) != 0u)
{{
valid = active({first}u);
not_valid = !valid;
}}
",
                ExportFlags::DONE
            );
        }
        text += "ok = ok && !(valid && not_valid);\n";
    }
    text
}

/// Sources of an export, as the entries' loops count them.
const _: () = assert!(SOURCES == 4);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lower, lower_lane};

    /// `s_endpgm`.
    const ENDPGM: u32 = 0xbf81_0000;
    /// `s_branch 5`: in a program of one dword, a branch outside it.
    const BRANCH_5: u32 = 0xbf82_0005;
    const STEP_LIMIT: u32 = 4;

    #[test]
    fn the_stop_names_follow_the_stops_buffer_slots() {
        let stopped = lower_lane(&[BRANCH_5], STEP_LIMIT);
        let names = draw_stop_names(stopped.stops());
        assert_eq!(names.len(), stopped.draw_stop_slots());
        assert_eq!(names[0], "the step limit");
        assert_eq!(names[2], stopped.stops()[0].to_string());
        assert_eq!(draw_stop_names(&[]).len(), stop_slots(0));
    }

    /// A one-lane lowering of `s_endpgm` whose state also holds `slots`, as
    /// a program naming them would.
    fn naming(slots: &[Slot]) -> Lowered {
        let mut lowered = lower_lane(&[ENDPGM], STEP_LIMIT);
        for slot in slots {
            lowered.layout.slot(*slot);
        }
        lowered
    }

    fn target(slot: u8, target: u8) -> ColourTarget {
        let format = ColourFormat::Abgr32;
        ColourTarget {
            slot,
            target,
            format,
            integer: false,
        }
    }

    #[test]
    fn a_draws_stops_are_read_by_slot_and_each_reason_reached_counted_once() {
        let lowered = lower_lane(&[BRANCH_5], STEP_LIMIT);
        let [reason] = lowered.stops() else {
            panic!("{:?}", lowered.stops());
        };
        assert_eq!(lowered.draw_stop_slots(), 3);
        let tally = HatchTally::new();
        assert_eq!(lowered.draw_outcome(&[0, 0, 0], &tally), []);
        assert_eq!(tally.get(Hatch::ShaderStopped), 0);
        let reached = lowered.draw_outcome(&[4, 0, 9], &tally);
        let program = DrawStop::Program(reason.clone());
        assert_eq!(reached, [(DrawStop::StepLimit, 4), (program, 9)]);
        assert_eq!(tally.get(Hatch::ShaderStopped), 2);
        assert_eq!(
            lowered.draw_outcome(&[0, 1, 0], &tally),
            [(DrawStop::NoMeaning, 1)]
        );
        assert_eq!(tally.get(Hatch::ShaderStopped), 3);
        // The shader's slots are the ones read here.
        let text = lowered.vertex(&Launch::default()).unwrap();
        for (name, slot) in [
            ("STOP_STEP_LIMIT", STEP_LIMIT_SLOT),
            ("STOP_NO_MEANING", NO_MEANING_SLOT),
            ("STOP_FIRST_REASON", FIRST_REASON_SLOT),
        ] {
            assert!(text.contains(&format!("static const uint {name} = {slot}u;")));
        }
    }

    #[test]
    fn only_a_one_lane_lowering_has_draw_entries() {
        let whole = lower(&[ENDPGM], STEP_LIMIT);
        let refused = Err(DrawError::NotOneLane(64));
        assert_eq!(whole.vertex(&Launch::default()), refused);
        assert_eq!(
            whole.pixel(&Linkage::default(), &[], &PixelLaunch::default()),
            refused
        );
        let lane = lower_lane(&[ENDPGM], STEP_LIMIT);
        assert!(lane.vertex(&Launch::default()).is_ok());
        assert!(lane
            .pixel(
                &Linkage::default(),
                &[target(0, 0)],
                &PixelLaunch::default()
            )
            .is_ok());
    }

    #[test]
    fn a_vertex_hands_on_pos0_and_each_parameter_it_exports() {
        let lowered = naming(&[
            Slot::Vgpr(3),
            Slot::Export(EXP_PARAM_FIRST + 5),
            Slot::Export(EXP_POS_FIRST),
        ]);
        let v3 = lowered.layout.first(Slot::Vgpr(3)).unwrap();
        let launch = Launch {
            vertex_index: Some(3),
        };
        let text = lowered.vertex(&launch).unwrap();
        assert!(text.contains("nointerpolation uint4 param5 : PARAM5;"));
        assert_eq!(lowered.handed_on(), [5]);
        assert!(text.contains(&format!("st({v3}u, vertex);")));
        assert!(
            !text.contains(", instance);"),
            "v3 is the vertex index here"
        );
        // Launched with the index in v0, v3 is the instance.
        let at_v0 = Launch {
            vertex_index: Some(0),
        };
        let text = lowered.vertex(&at_v0).unwrap();
        assert!(text.contains(&format!("st({v3}u, instance);")));
        assert!(text.contains("uint instance : SV_InstanceID"));
        assert!(text.contains("float4 position : SV_Position;"));
        // A VGPR the program never names is given nothing.
        let unnamed = Launch {
            vertex_index: Some(9),
        };
        assert!(!lowered.vertex(&unnamed).unwrap().contains(", vertex);"));
        // With no pos0 export, no vertex is drawn.
        let none = naming(&[]).vertex(&launch).unwrap();
        let lines: Vec<&str> = none.lines().map(str::trim).collect();
        let unset = ["ok = false;", "uint4 position = uint4(0u, 0u, 0u, 0u);"];
        assert!(lines.windows(2).any(|pair| pair == unset));

        let all: Vec<Slot> = (0..=PARAMETERS_OUT as u8)
            .map(|n| Slot::Export(EXP_PARAM_FIRST + n))
            .collect();
        let refused = Err(DrawError::TooManyParameters(PARAMETERS_OUT + 1));
        assert_eq!(naming(&all).vertex(&launch), refused);
        assert!(naming(&all[1..]).vertex(&launch).is_ok());
    }

    #[test]
    fn a_primitive_export_or_an_allocation_request_hands_nothing_on_in_a_vertex_or_a_pixel() {
        use anaconda_rdna::EXP_PRIM;
        let lowered = naming(&[Slot::Export(EXP_PRIM)]);
        let prim = lowered.layout.first(Slot::Export(EXP_PRIM)).unwrap();
        let refused = format!("if (written({prim}u))");
        let vertex = lowered.vertex(&Launch::default()).unwrap();
        assert!(vertex.contains(&refused), "{vertex}");
        let pixel = lowered
            .pixel(
                &Linkage::default(),
                &[target(0, 0)],
                &PixelLaunch::default(),
            )
            .unwrap();
        assert!(pixel.contains(&refused), "{pixel}");
        // Nor does an allocation request.
        let alloc = format!("if (ld({}u) != 0u)", crate::state::ALLOC_SENT);
        assert!(vertex.contains(&alloc), "{vertex}");
        assert!(pixel.contains(&alloc), "{pixel}");
    }

    #[test]
    fn an_export_to_null_draws_with_no_target_and_hands_nothing_on_in_a_vertex() {
        let text = |lowered: &Lowered, targets: &[ColourTarget]| {
            let launch = PixelLaunch::default();
            lowered
                .pixel(&Linkage::default(), targets, &launch)
                .unwrap()
        };
        let lowered = naming(&[Slot::Export(0), Slot::Export(EXP_NULL)]);
        let [mrt0, null] =
            [0, EXP_NULL].map(|slot| lowered.layout.first(Slot::Export(slot)).unwrap());
        let refused = |first| format!("if (written({first}u))\n    {{\n        ok = false;");
        // With no target, a pixel that reached one is drawn; a colour goes
        // nowhere, so it is refused.
        let depth = text(&lowered, &[]);
        assert!(depth.contains("ok = ok && (valid || not_valid);"));
        assert!(depth.contains(&refused(mrt0)) && !depth.contains(&refused(null)));
        // With one, a pixel it did not discard needs its colour.
        let colour = text(&lowered, &[target(0, 0), target(1, 1)]);
        assert_eq!(
            colour.matches("ok = ok && not_valid;").count(),
            2,
            "{colour}"
        );
        assert!(!colour.contains(&refused(null)));
        // The last export, the done one, says which pixels are valid.
        let last = |first| format!("if (valid_mask({first}u) && (ld({first}u) & 64u) != 0u)");
        assert!(colour.contains(&last(mrt0)) && colour.contains(&last(null)));
        let vertex = lowered.vertex(&Launch::default()).unwrap();
        assert!(vertex.contains(&refused(null)), "{vertex}");
    }

    #[test]
    fn an_integer_target_takes_the_exports_bits() {
        let lowered = naming(&[Slot::Export(0), Slot::Export(1)]);
        let linkage = Linkage::default();
        let integer = ColourTarget {
            integer: true,
            ..target(1, 1)
        };
        let text = lowered
            .pixel(&linkage, &[target(0, 0), integer], &PixelLaunch::default())
            .unwrap();
        assert!(text.contains("float4 target0 : SV_Target0;"));
        assert!(text.contains("uint4 target1 : SV_Target1;"));
        assert!(text.contains("result.target1 = asuint(colour("));
        assert!(text.contains("result.target0 = (colour("));
    }

    #[test]
    fn a_pixel_reads_its_attributes_by_linkage_and_draws_each_mapped_slot() {
        let lowered = naming(&[Slot::Attribute(1, 2, Param::P0), Slot::Export(3)]);
        let attr = lowered
            .layout
            .first(Slot::Attribute(1, 2, Param::P0))
            .unwrap();
        let linkage = Linkage {
            parameters: vec![0, 7],
            handed_on: None,
        };
        let text = lowered
            .pixel(&linkage, &[target(3, 1)], &PixelLaunch::default())
            .unwrap();
        assert!(text.contains("nointerpolation uint4 param7 : PARAM7;"));
        assert!(!text.contains("PARAM2"));
        // Every parameter its vertex hands on is taken in, read or not.
        let handed = Linkage {
            handed_on: Some(vec![2, 7, 9]),
            ..linkage.clone()
        };
        let text = lowered
            .pixel(&handed, &[target(3, 1)], &PixelLaunch::default())
            .unwrap();
        for p in [2, 7, 9] {
            assert!(text.contains(&format!("nointerpolation uint4 param{p} : PARAM{p};")));
        }
        // A parameter its vertex does not hand on is not linked.
        let missing = Linkage {
            handed_on: Some(vec![2]),
            ..linkage.clone()
        };
        let refused = Err(DrawError::AttributeNotLinked(1));
        assert_eq!(
            lowered.pixel(&missing, &[target(3, 1)], &PixelLaunch::default()),
            refused
        );
        assert!(text.contains(&format!("st({attr}u, linked.param7[2u]);")));
        assert!(text.contains("float4 target1 : SV_Target1;"));
        // Past every target: a pixel shader's UAVs share their registers.
        assert!(text.contains(&format!("stops : register(u{PIXEL_STOPS});")));
        assert!(text.contains(&format!("colour({}u, 9u, ok)", attr + 1)));

        for parameters in [vec![0], vec![0, PARAMETERS]] {
            let linkage = Linkage {
                parameters,
                handed_on: None,
            };
            let refused = Err(DrawError::AttributeNotLinked(1));
            assert_eq!(
                lowered.pixel(&linkage, &[target(3, 1)], &PixelLaunch::default()),
                refused
            );
        }
        for targets in [
            [target(3, 1), target(3, 2)],
            [target(3, 1), target(2, 1)],
            [target(3, 1), target(EXP_MRT_LAST + 1, 2)],
            [target(3, 1), target(2, TARGETS)],
        ] {
            let refused = Err(DrawError::Targets(targets[1]));
            assert_eq!(
                lowered.pixel(&linkage, &targets, &PixelLaunch::default()),
                refused
            );
        }
    }

    #[test]
    fn a_vertex_and_its_pixel_declare_parameters_exported_out_of_order_alike() {
        // Slots placed in visit order, not parameter order.
        let lowered = naming(&[
            Slot::Export(EXP_PARAM_FIRST + 7),
            Slot::Export(EXP_PARAM_FIRST + 2),
            Slot::Export(EXP_POS_FIRST),
        ]);
        let vertex = lowered.vertex(&Launch::default()).unwrap();
        let linkage = Linkage {
            parameters: Vec::new(),
            handed_on: Some(lowered.handed_on()),
        };
        let pixel = naming(&[])
            .pixel(&linkage, &[], &PixelLaunch::default())
            .unwrap();
        // The host matches them register for register.
        assert_eq!(declared_parameters(&pixel, "Linked"), [2, 7]);
        assert_eq!(declared_parameters(&vertex, "Vertex"), [2, 7]);
        let rectangle = rectangle(&lowered.handed_on(), None);
        assert_eq!(declared_parameters(&rectangle, "Vertex"), [2, 7]);
    }

    #[test]
    fn a_rectangle_entry_takes_and_hands_on_what_its_vertex_hands_on() {
        let lowered = naming(&[
            Slot::Export(EXP_PARAM_FIRST + 2),
            Slot::Export(EXP_PARAM_FIRST + 9),
            Slot::Export(EXP_POS_FIRST),
        ]);
        let handed_on = lowered.handed_on();
        let text = rectangle(&handed_on, None);
        let vertex = lowered.vertex(&Launch::default()).unwrap();
        let fields = |text: &str, name: &str| -> Vec<String> {
            let start = text.find(&format!("struct {name}\n")).unwrap();
            let end = start + text[start..].find("};").unwrap();
            text[start..end]
                .lines()
                .skip(2)
                .map(str::trim)
                .map(String::from)
                .collect()
        };
        // In and out, register for register as the vertex entry hands on.
        assert_eq!(fields(&text, "Vertex"), fields(&vertex, "Vertex"));
        assert!(text.contains("TriangleStream<Vertex> strip"));
        assert_eq!(text.matches("struct ").count(), 2, "Vertex and Rect only");
        // With every parameter a vertex hands on, the output is position
        // and 31 parameters: the 32 geometry output registers, none spare.
        let all: Vec<u8> = (0..PARAMETERS_OUT as u8).collect();
        assert_eq!(fields(&rectangle(&all, None), "Vertex").len(), 32);
        assert!(!text.contains("SV_PrimitiveID"));
        assert!(text.contains("[maxvertexcount(6)]"));
        assert_eq!(text.matches("strip.Append(out_corner);").count(), 2);
        assert_eq!(text.matches("strip.RestartStrip();").count(), 2);
        // Every vertex carries vertex 0's parameters.
        for n in handed_on {
            assert!(text.contains(&format!("out_corner.param{n} = v[0].param{n};")));
        }
        assert!(text.contains(&format!("stops : register(u{GEOMETRY_STOPS});")));
        assert!(![VERTEX_STOPS, PIXEL_STOPS].contains(&GEOMETRY_STOPS));
        // The shader's slots and float bits are the reference's.
        for (name, value) in [
            ("STOP_NOT_FLAT", GeometryStop::NotFlat.slot() as u32),
            ("STOP_NOT_ALIGNED", GeometryStop::NotAligned.slot() as u32),
            ("MAGNITUDE", MAGNITUDE),
            ("INFINITY", INFINITY),
        ] {
            assert!(text.contains(&format!("static const uint {name} = {value}u;")));
        }
        // The second strip is the fourth corner, then the pivot's previous
        // and next corners, as `Rect::second`.
        let second = "uint4 second[3] = { rect.fourth, corners[(rect.pivot + 2u) % 3u], corners[(rect.pivot + 1u) % 3u] };";
        assert!(text.contains(second));
        assert!(rectangle(&[], None)
            .contains("struct Vertex\n{\n    float4 position : SV_Position;\n};"));
    }

    #[test]
    fn declared_parameters_are_read_in_declaration_order() {
        let fields = stage_fields(&[7, 2, 30]);
        let text = format!("struct Other\n{{\nuint4 a : PARAM5;\n}};\nstruct Vertex\n{{\n{fields}}};\nuint4 b : PARAM9;\n");
        assert_eq!(declared_parameters(&text, "Vertex"), [7, 2, 30]);
        assert_eq!(declared_parameters(&text, "Other"), [5]);
        assert!(declared_parameters(&text, "Linked").is_empty());
        // The dwords a setup entry hands on and the position are not
        // parameters.
        let setup = linked_fields(&Setup {
            read: vec![(4, 1)],
            ..Setup::default()
        });
        let setup = format!("struct Linked\n{{\n{setup}}};\n");
        assert!(declared_parameters(&setup, "Linked").is_empty());
    }

    /// The fields of structure `name` in `text`, one a line.
    fn struct_fields(text: &str, name: &str) -> Vec<String> {
        let start = text.find(&format!("struct {name}\n")).expect(name);
        let end = start + text[start..].find("};").unwrap();
        text[start..end]
            .lines()
            .skip(2)
            .map(str::trim)
            .map(String::from)
            .collect()
    }

    #[test]
    fn a_sampling_pixel_takes_its_barycentrics_derivatives_before_it_begins() {
        let (_, linkage) = interpolating();
        let mut slots = vec![Slot::Vgpr(0), Slot::Vgpr(1)];
        slots.extend((0..4).map(Slot::Derivative));
        slots.extend([Slot::Attribute(0, 0, Param::P0), Slot::Export(0)]);
        let lowered = naming(&slots);
        let pixel = lowered
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        // First, in uniform flow.
        let body: Vec<&str> = pixel
            .split("main(Linked linked)\n{\n")
            .nth(1)
            .unwrap()
            .lines()
            .map(str::trim)
            .take(3)
            .collect();
        assert_eq!(
            body,
            [
                "float2 bary_dx = ddx_fine(linked.bary);",
                "float2 bary_dy = ddy_fine(linked.bary);",
                "begin();"
            ]
        );
        for (k, value) in ["bary_dx.x", "bary_dx.y", "bary_dy.x", "bary_dy.y"]
            .iter()
            .enumerate()
        {
            let first = lowered.layout.first(Slot::Derivative(k as u8)).unwrap();
            assert!(pixel.contains(&format!("st({first}u, asuint({value}));")));
        }
        let none = lowered.pixel(&linkage, &[target(0, 0)], &PixelLaunch::default());
        assert_eq!(none, Err(DrawError::NoSetupStage));
        // A pixel that only interpolates takes none.
        let (interpolating, linkage) = interpolating();
        let text = interpolating
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        assert!(!text.contains("ddx_fine"));
    }

    /// `v_mov_b32_e32 v2, v1`, `v_interp_p1_f32_e32 v2, v0, attr0.x`, `exp
    /// mrt0 v0, v1, v2, v3 done vm`, `s_endpgm`.
    const NAMES_I_AND_J: [u32; 5] = [0x7e04_0301, 0xc808_0000, 0xf800_180f, 0x0302_0100, ENDPGM];

    #[test]
    fn a_quads_pixel_launches_its_four_lanes_and_takes_its_own_lanes_export() {
        let launch = crate::container::PIXEL_LAUNCH;
        let linkage = Linkage {
            parameters: vec![4, 6],
            handed_on: None,
        };
        // `v_interp_p1ll_f16 v5, v0, attr1.x`, of half floats, then those.
        let program = [&[0xd742_0005, 0x0002_0001], &NAMES_I_AND_J[..]].concat();
        let quad = crate::lower_quad(&program, STEP_LIMIT, launch);
        let text = quad
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        let (helpers, body) = text
            .split_once("Pixel main(Linked linked, uint covered : SV_Coverage)\n{\n")
            .unwrap();
        // First what the derivatives give, in uniform flow.
        let lines: Vec<&str> = body.lines().map(str::trim).collect();
        assert_eq!(
            lines[..8],
            [
                "uint2 pixel = uint2(linked.position.xy);",
                "own_lane = (pixel.x & 1u) | (pixel.y & 1u) << 1;",
                "bool read = quad_read(pixel);",
                "uint4 covers = quad_dwords(covered);",
                "uint4 bary_x = quad_dwords(asuint(linked.bary.x));",
                "uint4 bary_y = quad_dwords(asuint(linked.bary.y));",
                "begin();",
                "st(EXEC, dot(uint4(covers != 0u), uint4(1u, 2u, 4u, 8u)));",
            ]
        );
        // Each lane's own I and J, and the primitive's P0 and P10 in all.
        for (slot, value) in [
            (Slot::Vgpr(0), ["bary_x[0u]", "bary_x[3u]"]),
            (Slot::Vgpr(1), ["bary_y[0u]", "bary_y[3u]"]),
            (Slot::Attribute(0, 0, Param::P0), ["linked.flat0[0u]"; 2]),
            (Slot::Attribute(0, 0, Param::P10), ["linked.flat0[2u]"; 2]),
            (
                Slot::HalfAttribute(1, 0, Param::P10, Field::LOW_WORD),
                ["(linked.flat0[3u] >> 0u) & 0xffffu"; 2],
            ),
        ] {
            let first = quad.layout.first(slot).unwrap();
            for (at, value) in [first, first + 3].into_iter().zip(value) {
                let line = format!("st({at}u, {value});");
                assert!(lines.contains(&line.as_str()), "{line}");
            }
        }
        // A quad not read is not run: it stops for the last reason.
        let not_read = format!("st(STATUS, {}u);", quad.stops().len());
        let unrun = ["if (!read)", "{", &not_read, "}", "else", "{"];
        let run = [&unrun[..], &["run_unless_limited();", "}"]].concat();
        assert!(lines.windows(run.len()).any(|w| w == run), "{body}");
        // The export's bit and dword are the invocation's own lane's.
        assert!(helpers.contains("(ld(first + EXPORT_LANES_AT) >> own_lane & 1u) != 0u"));
        assert!(helpers.contains("ld(first + EXPORT_VALUES_AT + index * HELD + own_lane)"));

        // The one-lane form has none of it, and a vertex has no quad.
        let lane = crate::lower_lane_with(&program, STEP_LIMIT, launch);
        let lane = lane
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        for quads in ["SV_Coverage", "own_lane", "quad_dwords"] {
            assert!(!lane.contains(quads), "{quads}");
        }
        assert_eq!(
            quad.vertex(&Launch::default()),
            Err(DrawError::NotOneLane(QUAD_LANES))
        );
    }

    /// A pixel lowering that reads attr0.x's P0 and P10, attr1.y's P20,
    /// I and J in v0 and v1, and exports to mrt0; attributes linked to
    /// parameters 4 and 6.
    fn interpolating() -> (Lowered, Linkage) {
        let lowered = naming(&[
            Slot::Vgpr(0),
            Slot::Vgpr(1),
            Slot::Attribute(0, 0, Param::P10),
            Slot::Attribute(0, 0, Param::P0),
            Slot::Attribute(1, 1, Param::P20),
            Slot::Export(0),
        ]);
        let linkage = Linkage {
            parameters: vec![4, 6],
            handed_on: Some(vec![2, 4, 6]),
        };
        (lowered, linkage)
    }

    const PERSP_CENTER: PixelLaunch = PixelLaunch {
        barycentrics: Some(0),
    };

    #[test]
    fn an_interpolating_pixel_takes_its_setup_entrys_fields_and_barycentrics() {
        let (lowered, linkage) = interpolating();
        let setup = lowered
            .setup(&linkage, &PERSP_CENTER)
            .unwrap()
            .expect("interpolates");
        assert_eq!(
            setup,
            Setup {
                read: vec![(4, 0b1)],
                diff10: vec![(4, 0b1)],
                diff20: vec![(6, 0b10)],
                halves: Vec::new(),
            }
        );
        // The position, three dwords in one register, the barycentrics.
        assert_eq!(setup.inputs(), 3);
        let pixel = lowered
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        let handed_on = [2, 4, 6];
        let vertex = naming(&handed_on.map(|n| Slot::Export(EXP_PARAM_FIRST + n)));
        let vertex = vertex.vertex(&Launch::default()).unwrap();
        for gs in [
            triangle(&handed_on, &setup),
            rectangle(&handed_on, Some(&setup)),
        ] {
            // Out as the pixel takes in; in as the vertex hands on.
            assert_eq!(
                struct_fields(&gs, "Linked"),
                struct_fields(&pixel, "Linked")
            );
            assert_eq!(
                struct_fields(&gs, "Vertex"),
                struct_fields(&vertex, "Vertex")
            );
            assert!(gs.contains("TriangleStream<Linked> strip"));
            // One call, in a loop: FXC inlines every call of a software
            // float.
            let calls = gs.matches("float_add(").count() - FLOAT.matches("float_add(").count();
            assert_eq!(calls, 1, "{gs}");
            assert!(gs.contains("[loop] for (uint d = 0u; d < DIFFERENCES; d++)"));
            assert!(
                gs.contains("static const uint2 DIFFERENCE[2] = { uint2(0u, 1u), uint2(5u, 2u) };")
            );
            let out = ["out_vertex", "out_corner"].map(|out| {
                format!("{out}.flat0 = uint4(v[0].param4[0u], diffs[0][0u], diffs[1][5u], 0u);\n")
            });
            assert!(out.iter().any(|line| gs.contains(line)), "{gs}");
        }
        assert_eq!(
            struct_fields(&pixel, "Linked"),
            [
                "float4 position : SV_Position;",
                "nointerpolation uint4 flat0 : FLAT0;",
                "float2 bary : BARY;",
            ]
        );
        let [v0, v1] = [0, 1].map(|reg| lowered.layout.first(Slot::Vgpr(reg)).unwrap());
        assert!(pixel.contains(&format!("st({v0}u, asuint(linked.bary.x));")));
        assert!(pixel.contains(&format!("st({v1}u, asuint(linked.bary.y));")));
        for (slot, field) in [
            (Slot::Attribute(0, 0, Param::P10), "flat0[1u]"),
            (Slot::Attribute(0, 0, Param::P0), "flat0[0u]"),
            (Slot::Attribute(1, 1, Param::P20), "flat0[2u]"),
        ] {
            let first = lowered.layout.first(slot).unwrap();
            assert!(
                pixel.contains(&format!("st({first}u, linked.{field});")),
                "{field}"
            );
        }
        // With no setup entry to give them, it is not made.
        let none = lowered.pixel(&linkage, &[target(0, 0)], &PixelLaunch::default());
        assert_eq!(none, Err(DrawError::NoSetupStage));
        // A pixel that reads neither I, J nor a difference needs none, and
        // takes no barycentrics.
        let flat = naming(&[Slot::Vgpr(2), Slot::Attribute(0, 0, Param::P0)]);
        assert_eq!(flat.setup(&linkage, &PERSP_CENTER), Ok(None));
        let text = flat
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        assert!(!text.contains("bary"));
        assert_eq!(
            text,
            flat.pixel(&linkage, &[target(0, 0)], &PixelLaunch::default())
                .unwrap()
        );
    }

    #[test]
    fn half_float_differences_are_made_by_word_and_packed_in_the_channels_dword() {
        let low = Field::LOW_WORD;
        let high = Field::HIGH_WORD;
        // attr0.y's high halves, attr1.x's low P20, and attr2.z as singles.
        let slots = [
            Slot::HalfAttribute(0, 1, Param::P10, high),
            Slot::HalfAttribute(0, 1, Param::P0, high),
            Slot::HalfAttribute(0, 1, Param::P20, high),
            Slot::HalfAttribute(1, 0, Param::P20, low),
            Slot::Attribute(2, 2, Param::P10),
        ];
        let linkage = Linkage {
            parameters: vec![4, 6, 7],
            handed_on: Some(vec![4, 6, 7]),
        };
        let lowered = naming(&slots);
        let setup = lowered.setup(&linkage, &PERSP_CENTER).unwrap().unwrap();
        assert_eq!(
            setup,
            Setup {
                read: vec![(4, 0b10)],
                diff10: vec![(4, 0b10_0000), (7, 0b100)],
                diff20: vec![(4, 0b10_0000), (6, 0b1)],
                halves: vec![4, 6],
            }
        );
        // Eight places each for parameters 4 and 6, then four for 7.
        for gs in [
            triangle(&[4, 6, 7], &setup),
            rectangle(&[4, 6, 7], Some(&setup)),
        ] {
            for line in [
                "static const uint VALUES = 20u;",
                "static const uint2 DIFFERENCE[4] = { uint2(5u, 1u), uint2(18u, 1u), uint2(5u, 2u), uint2(8u, 2u) };",
                "values[1u * VALUES + 1u] = widened_half(v[1].param4[1u] >> 0u);",
                "values[1u * VALUES + 5u] = widened_half(v[1].param4[1u] >> 16u);",
                "values[2u * VALUES + 18u] = v[2].param7[2u];",
                // Each channel read has a dword, its two half floats in it.
                ".flat0 = uint4(v[0].param4[1u], (half_rounded(diffs[0][1u], false) << 0u) | (half_rounded(diffs[0][5u], false) << 16u), diffs[0][18u], (half_rounded(diffs[1][1u], false) << 0u) | (half_rounded(diffs[1][5u], false) << 16u));",
                ".flat1 = uint4((half_rounded(diffs[1][8u], false) << 0u) | (half_rounded(diffs[1][12u], false) << 16u), 0u, 0u, 0u);",
            ] {
                assert!(gs.contains(line), "{line}: {gs}");
            }
        }
        let pixel = lowered
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        for (slot, value) in [
            (slots[0], "(linked.flat0[1u] >> 16u) & 0xffffu"),
            (slots[1], "(linked.flat0[0u] >> 16u) & 0xffffu"),
            (slots[2], "(linked.flat0[3u] >> 16u) & 0xffffu"),
            (slots[3], "(linked.flat1[0u] >> 0u) & 0xffffu"),
            (slots[4], "linked.flat0[2u]"),
        ] {
            let first = lowered.layout.first(slot).unwrap();
            assert!(
                pixel.contains(&format!("st({first}u, {value});")),
                "{value}"
            );
        }
    }

    #[test]
    fn a_parameter_interpolated_as_single_and_as_half_floats_is_refused() {
        let linkage = Linkage {
            parameters: vec![4, 4],
            handed_on: None,
        };
        let half = Slot::HalfAttribute(0, 0, Param::P10, Field::LOW_WORD);
        let made = |other| naming(&[half, other]).setup(&linkage, &PERSP_CENTER);
        // By another attribute of the same parameter too.
        for other in [
            Slot::Attribute(0, 0, Param::P20),
            Slot::Attribute(1, 3, Param::P10),
        ] {
            assert_eq!(made(other), Err(DrawError::MixedInterpolation(4)));
        }
        // P0 is the vertex's dword either way.
        assert!(made(Slot::Attribute(0, 0, Param::P0)).is_ok());
    }

    /// FXC refuses a geometry input array indexed by anything but a
    /// literal (X4576, run 159).
    fn indexes_v_by_literals_only(gs: &str) {
        for (at, _) in gs.match_indices("v[") {
            let index = gs[at + 2..].split(']').next().unwrap();
            assert!(index.parse::<u32>().is_ok(), "v[{index}] in\n{gs}");
        }
    }

    #[test]
    fn a_pixel_that_reads_i_or_j_alone_takes_a_setup_entry() {
        let linkage = Linkage {
            parameters: vec![4],
            handed_on: Some(vec![4]),
        };
        let two_channels = [0, 2].map(|c| Slot::Attribute(0, c, Param::P0));
        let lowered = naming(&[Slot::Vgpr(0), two_channels[0], two_channels[1]]);
        let setup = lowered.setup(&linkage, &PERSP_CENTER).unwrap();
        let setup = setup.expect("reads I");
        assert_eq!(
            setup,
            Setup {
                read: vec![(4, 0b101)],
                ..Setup::default()
            }
        );
        let gs = triangle(&[4], &setup);
        indexes_v_by_literals_only(&gs);
        indexes_v_by_literals_only(&rectangle(&[4], Some(&setup)));
        indexes_v_by_literals_only(&rectangle(&[4], None));
        assert!(gs.contains("static const uint DIFFERENCES = 0u;"));
        assert!(gs.contains("static const uint2 DIFFERENCE[1] = { uint2(0u, 1u) };"));
        assert!(gs.contains("values[2u * VALUES] = 0u;"));
        let pixel = lowered
            .pixel(&linkage, &[target(0, 0)], &PERSP_CENTER)
            .unwrap();
        let v0 = lowered.layout.first(Slot::Vgpr(0)).unwrap();
        assert!(pixel.contains(&format!("st({v0}u, asuint(linked.bary.x));")));
        // A dword each, in its own place.
        for (at, slot) in two_channels.into_iter().enumerate() {
            let first = lowered.layout.first(slot).unwrap();
            assert!(pixel.contains(&format!("st({first}u, linked.flat0[{at}u]);")));
        }
        assert_eq!(
            struct_fields(&gs, "Linked"),
            struct_fields(&pixel, "Linked")
        );
        // With no barycentrics launched, v0 is not I: no setup entry.
        assert_eq!(lowered.setup(&linkage, &PixelLaunch::default()), Ok(None));
    }

    #[test]
    fn the_barycentrics_are_the_corners_and_the_fourth_corner_is_on_their_plane() {
        assert_eq!(BARYCENTRICS, [[0, 0], [1, 0], [0, 1]]);
        let fourth: Vec<[i32; 2]> = (0..3).map(fourth_barycentrics).collect();
        assert_eq!(fourth, [[1, 1], [-1, 1], [1, -1]]);
        let (lowered, linkage) = interpolating();
        let setup = lowered.setup(&linkage, &PERSP_CENTER).unwrap().unwrap();
        let text = rectangle(&[4, 6], Some(&setup));
        assert!(text.contains("static const float2 BARY[3] = { float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f) };"));
        assert!(text.contains("static const float2 FOURTH_BARY[3] = { float2(1.0f, 1.0f), float2(-1.0f, 1.0f), float2(1.0f, -1.0f) };"));
        assert!(text.contains("float2 second_bary[3] = { FOURTH_BARY[rect.pivot], BARY[(rect.pivot + 2u) % 3u], BARY[(rect.pivot + 1u) % 3u] };"));
        for (name, stop) in [
            ("STOP_SETUP_NAN", GeometryStop::SetupNan),
            ("STOP_SETUP_DENORMAL", GeometryStop::SetupDenormal),
        ] {
            assert!(text.contains(&format!("static const uint {name} = {}u;", stop.slot())));
        }
    }

    #[test]
    fn a_pixels_inputs_fit_a_stages_registers() {
        // The registers a pixel takes that reads the first `dwords` values
        // of: channel c of every attribute, at P0, P10 and P20, c in turn.
        let inputs = |dwords: usize| {
            let values =
                (0..4).flat_map(|c| [Param::P0, Param::P10, Param::P20].map(|param| (c, param)));
            let slots: Vec<Slot> = values
                .flat_map(|(c, param)| (0..PARAMETERS).map(move |a| Slot::Attribute(a, c, param)))
                .take(dwords)
                .collect();
            let linkage = Linkage {
                parameters: (0..PARAMETERS).collect(),
                handed_on: None,
            };
            naming(&slots)
                .setup(&linkage, &PERSP_CENTER)
                .map(|setup| setup.expect("reads a P10").inputs())
        };
        // With the position and the barycentrics.
        for (dwords, registers) in [(33, 11), (36, 11), (37, 12), (117, 32), (120, 32)] {
            assert_eq!(inputs(dwords), Ok(registers), "{dwords} dwords");
        }
        let one_more = DrawError::TooManyInputs(STAGE_REGISTERS + 1);
        assert_eq!(inputs(121), Err(one_more));
    }
}
