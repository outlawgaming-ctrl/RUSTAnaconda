//! `anaconda-shader`: the shader translator (design.md §3, wave64; §5
//! step 5).
//!
//! [`lower`] turns a decoded RDNA2 wave64 program into a host compute
//! shader, as HLSL any Direct3D 12 driver compiles ([`PROFILE`]). One host
//! thread runs one console wave, lane by lane, so the result is the same on
//! every host: no host wave size, lane order or driver decides it. A lane
//! mask is a pair of dwords, the two wave32 halves of design §3, and each
//! instruction reads every lane before it writes one. [`lower_sized`] does
//! the same with a program of waves of 32 lanes, whose masks are one dword.
//!
//! The shader is exact or it stops: it does what `anaconda-wave` does for
//! every instruction that crate runs, by that crate's own operand rules,
//! opcode tables and lane patterns, and stops by name ([`Stop`]) where the
//! interpreter refuses. Its tests run the same programs on both and compare
//! every register.
//!
//! Single-float arithmetic is lowered to integer operations on the bits:
//! the shader uses no host float, so no compiler folding, host denormal
//! mode or host rounding decides a result, and the interpreter, which
//! uses the host's floats, is an independent check of it. Where the
//! interpreter's own result is not established (a result that rounds or is
//! a stand-in: `anaconda_wave::float::Basis`; one with an output
//! modifier: `anaconda_wave::float::Output`; a conversion, a pack,
//! arithmetic or a compare of half floats; arithmetic of doubles; a typed
//! load of 16 bits a result), the shader gives the same
//! result and says so ([`Lowered::approximations`]); reading its outcome
//! counts `Hatch::ShaderApproximate`.
//!
//! Each wave's registers are a run of dwords in one buffer ([`Layout`]). A
//! wave that stopped did not do its work; reading its outcome counts
//! `Hatch::ShaderStopped`.
//!
//! [`lower`] gives the wave form: a whole wave of 64 lanes, or of 32 for a
//! program compiled for such waves ([`lower_sized`]), whose state and lane
//! loops are then of 32 lanes too. A draw runs
//! each vertex or pixel in a host invocation of its own, as a wave
//! launched with that one lane; [`lower_lane`] gives that lowering, the
//! draw form (docs/shader-draw-form.md). It is the same lowering with a
//! state and lane loops of the one lane, and it stops where the
//! interpreter refuses such a wave (`anaconda_wave::launch`). A pixel
//! program that needs the other pixels of its 2x2 block
//! ([`Lowered::needs_quad`]) is lowered by [`lower_quad`] instead, for a
//! wave of the block's four lanes, which each of the four host invocations
//! runs to take its own lane's exports (§11.7).
//!
//! [`lower_compute`] gives the wave form of a compute program, whose waves
//! are given writable memory: its stores and atomics are lowered, and
//! [`Lowered::compute_waves`] runs a pass of its groups.
//!
//! [`container::read`] gives the program of a shader as the title hands it
//! to pipeline creation.

#![deny(missing_docs)]

mod compute;
pub mod container;
mod draw;
mod emit;
pub mod input;
mod mesh;
mod provenance;
mod quad;
mod rect;
mod sample;
mod shape;
mod state;
mod survey;

// The integration tests' corpus, for the shape round trip: it names this
// crate by its name.
#[cfg(test)]
extern crate self as anaconda_shader;
#[cfg(test)]
#[allow(dead_code, unused_imports)]
#[path = "../tests/corpus/mod.rs"]
mod corpus;

pub use anaconda_rdna::Wave;
pub use anaconda_wave::compute::GroupForm;
pub use anaconda_wave::export::ColourFormat;
pub use anaconda_wave::image::{BufferSite, ImageSite, ImageUse};
pub use anaconda_wave::mesh::GROUP_WAVES;
pub use compute::{
    lower_compute, lower_compute_shared, lower_compute_sized, lower_compute_wide,
    COMPUTE_GROUP_WAVES, COMPUTE_STOPS, LDS_ASSUMED_BYTES, MISS_DWORDS, WRITABLE_MEMORY1_REGISTER,
    WRITABLE_MEMORY2_REGISTER, WRITABLE_MEMORY_REGISTER, WRITABLE_MEMORY_REGISTERS,
};
pub use draw::{
    declared_parameters, draw_stop_names, fourth_barycentrics, not_given_stop_slots, rectangle,
    triangle, ColourTarget, DrawError, DrawStop, Launch, Linkage, PixelLaunch, Setup, BARYCENTRICS,
    GEOMETRY_PROFILE, GEOMETRY_STOPS, PARAMETERS_OUT, PIXEL_PROFILE, PIXEL_STOPS, STAGE_REGISTERS,
    VERTEX_PROFILE, VERTEX_STOPS,
};
pub use mesh::{
    assembly, lower_mesh, lower_mesh_given, mesh_stop_names, GROUP_VERTICES, READ_MEMORY_REGISTERS,
    WAVES_REGISTER, WRITTEN_REGISTER,
};
pub use provenance::{Most, Provenance};
pub use rect::{fourth, Corner, GeometryStop, Rect};
pub use sample::{
    images_read, IMAGES_READ, IMAGES_STORED, IMAGE_REGISTER, INTEGER_IMAGES_READ,
    INTEGER_IMAGE_REGISTER, WRITABLE_IMAGE_REGISTER, WRITABLE_INTEGER_IMAGE_REGISTER,
};
pub use state::{
    compute_pass_launches, draw_launch, give_images, give_written, learned_list, memory_image,
    wide_draw_launch, Layout, Region, Slot, Stop, COMPUTE_LEARNED, COMPUTE_REGIONS,
    COMPUTE_REGIONS_FIRST, DRAWS_LEARNED, DRAW_PRIM_MASK, MEMORY1_REGISTER,
};
pub use survey::{survey, survey_inputs, Count, Survey, Tally};

use anaconda_measure::{Hatch, HatchTally};
use anaconda_rdna::ErrorKind;
use anaconda_wave::fetch::Fetch;
use anaconda_wave::float;
use anaconda_wave::lanes::{
    BANK_LANES, DPP8_LANES, PERMLANE_SELECT_BITS, PERMUTE_LANE_BYTES, ROW_LANES,
};
use anaconda_wave::launch::{helper_lanes, QUAD_NOT_READ};
use anaconda_wave::memory::{
    ADD_TID, ADD_TID_ENABLE, BASE_HIGH, DESCRIPTOR, DWORD_BYTES, FORMAT_BITS, FORMAT_SHIFT,
    NO_BOUND, OOB_MODE, OOB_SELECT_BITS, OOB_SELECT_RAW, OOB_SELECT_SHIFT, OOB_SELECT_STRUCTURED,
    OOB_SELECT_WITH_OFFSET, RAW_BOUNDED, RAW_DWORDS, SELECT_BITS, SELECT_MASK, SELECT_ONE,
    SELECT_X, SELECT_ZERO, STRIDE_BITS, STRIDE_ONE, STRIDE_SHIFT, SWIZZLED, SWIZZLE_ENABLE,
    TYPED_FIELDS, TYPE_BITS,
};
use anaconda_wave::scalar::{FIELD_OFFSET, FIELD_WIDTH_BITS, FIELD_WIDTH_SHIFT, NOT_FOUND};
use anaconda_wave::store::LaneWrite;
use anaconda_wave::{base_name, Error, Refusal, HALF_LANES, LANES, QUAD_LANES, VGPRS};
use emit::{later_places, region_buffer, region_place, Emitter, INDEXED_REFUSALS, NO_LANE, PLACES};
use input::{InputRecord, InputRefusal};
use provenance::Leaf;
use state::{
    Status, AT, EXEC, HALF_TOWARD_ZERO, LAUNCH_LEARNED, LAUNCH_REGION, LAUNCH_REGION1,
    LAUNCH_REGION2, REGION_DWORDS, SCC, STATUS, STEPS, VCC,
};
use std::collections::BTreeMap;
use std::fmt::Write;

/// The lowered shader's entry point.
pub const ENTRY: &str = "main";

/// Float opcodes the float unit runs as another of the same function, so
/// FXC inlines it once: (opcode, the one called). The interpolations run
/// as `anaconda_wave::input::INTERPOLATED_AS`.
pub const FLOAT_ALIASES: &[(&str, &str)] = &[
    ("v_fmac_f32", "v_fma_f32"),
    ("v_fmaak_f32", "v_fma_f32"),
    ("v_fmamk_f32", "v_fma_f32"),
    ("v_interp_p1_f32", "v_fma_f32"),
    ("v_interp_p2_f32", "v_fma_f32"),
    ("v_interp_p1ll_f16", "v_fma_f32"),
    ("v_interp_p2_f16", "v_fma_f32"),
];
/// The most entries the tables that grow with the program, the shape
/// tables and the instructions' own, of an entry FXC compiles may hold
/// ([`shape_table_entries`]); an entry over it goes to DXC. FXC puts a
/// table indexed at run time in the immediate constant buffer, 4096
/// entries of 16 bytes at most, one entry per element; this leaves a
/// quarter for the prelude's fixed tables. An entry whose shape tables
/// are read from buffers ([`STATIC_SHAPE_BYTES`]) counts them all the
/// same, so it too goes to DXC.
pub const FXC_SHAPE_ENTRIES: usize = 3072;
/// The most bytes of shape tables a compute entry holds as `static const`
/// arrays; over it the entry reads them from buffers at
/// [`SHAPE_ROWS_REGISTER`] and [`SHAPE_ARGS_REGISTER`]
/// ([`Lowered::shape_image`]), because a driver refused pipelines whose
/// constant arrays held more than about 64 KiB (the cause is unverified,
/// §12.4 step 36). Half that, so the prelude's and the instructions' own
/// tables keep a static entry far from it.
pub const STATIC_SHAPE_BYTES: usize = 32 << 10;
/// The bytes of case text from which cases alike in all but their
/// literals share one function (`shape`). A shared function reads its
/// registers at indices from a table, which FXC compiles to indexed
/// temporaries: slower on the GPU, and FXC has failed with an internal
/// error on one such pixel entry. Below this every case keeps a function
/// of its own with its literals, as before; above it the text of one
/// function per instruction grows past what compilers and drivers take.
/// Whole waves have their own bound, [`COMPUTE_SHARE_LEAST_BYTES`], and a
/// wide vertex or pixel entry ([`LaneLaunch::wide`]) shares below this one
/// in spite of it: eight regions written out in each case's own function
/// came to 636 KB of code for a pixel of 216 dwords, shared to 132 KB
/// (docs/shader-draw-form.md §12.4 step 93). What the indexed temporaries
/// cost the GPU there is not measured.
pub const SHARE_LEAST_BYTES: usize = 1 << 20;
/// [`SHARE_LEAST_BYTES`] for whole waves, which run in a compute entry: a
/// compute program's; a mesh pass's of eight regions share below it too
/// ([`lower_mesh`]). Its registers are in a buffer, so
/// an index read from a table makes no indexed temporary, and a driver's
/// time for one pipeline rises faster than its size past about 450 KB of
/// code (docs/shader-draw-form.md §12.4 steps 73, 77 and 86).
pub const COMPUTE_SHARE_LEAST_BYTES: usize = 1 << 17;
/// The most bytes of constant arrays, its shape tables and its
/// instructions' own, with which an entry that has no table buffers, a
/// mesh pass's or a wide vertex or pixel entry, shares functions under
/// [`SHARE_LEAST_BYTES`]: a driver takes 64 KiB in a compute pipeline
/// (§12.4 step 36), and the prelude's take less than the 2 KiB left.
/// Whether it takes more in a graphics pipeline is not known.
pub const STATIC_ARRAY_BYTES: usize = 62 << 10;
/// What a typed load of the descriptor's format counts for towards
/// [`COMPUTE_SHARE_LEAST_BYTES`], and every typed store (`case_bytes`). Each
/// is some 2 KB of text and 8 to 15 KB of compiled code, as much as 3 to 5 KB
/// of other cases. It counts for more, so that eight share, as they have since
/// each was 20 KB or more (§12.4 steps 73 and 119): eight that share take FXC
/// a tenth of the time or less, and DXC about a seventh.
pub const TYPED_CASE_BYTES: usize = 1 << 14;
/// The SRV register (`t5`) of `shape_rows` in a compute entry whose shape
/// tables are read from buffers; t0 to t4 are the other entries'.
pub const SHAPE_ROWS_REGISTER: u8 = 5;
/// The SRV register (`t6`) of `shape_args` in such an entry.
pub const SHAPE_ARGS_REGISTER: u8 = 6;
/// How a lowered entry's first line starts: the entries of its shape
/// tables and its instructions' tables follow.
const SHAPE_ENTRIES_LINE: &str = "static const uint SHAPE_TABLE_ENTRIES = ";

/// The entries of the shape tables, rows and arguments, and of the
/// instructions' tables (lane patterns, fetch tables) of `hlsl`, an entry
/// of a lowered program, as its first line gives them: 0 for other text. Reading one line, so cheap enough for every compile.
pub fn shape_table_entries(hlsl: &str) -> usize {
    let first = hlsl.lines().next().unwrap_or_default();
    first
        .strip_prefix(SHAPE_ENTRIES_LINE)
        .and_then(|rest| rest.strip_suffix("u;"))
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

/// Whether FXC is given `hlsl`, an entry of a lowered program, by its
/// tables: at most [`FXC_SHAPE_ENTRIES`] by its first line
/// ([`shape_table_entries`]). An entry past it goes to DXC where DXC is
/// used, else to FXC as before, unless [`tables_in_buffers`].
pub fn fxc_takes(hlsl: &str) -> bool {
    shape_table_entries(hlsl) <= FXC_SHAPE_ENTRIES
}

/// How a lowered entry declares `shape_rows` when its shape tables are
/// read from buffers, at the start of a line.
const SHAPE_ROWS_BUFFER_LINE: &str = "\nStructuredBuffer<uint2> shape_rows :";

/// Whether `hlsl`, an entry of a lowered program, reads its shape tables
/// from buffers ([`STATIC_SHAPE_BYTES`]): such an entry compiles only by
/// DXC, as FXC would take it and might never finish (§12.4 step 36).
pub fn tables_in_buffers(hlsl: &str) -> bool {
    hlsl.contains(SHAPE_ROWS_BUFFER_LINE)
}

/// The elements of the constant arrays `text` declares, one a line as
/// `static const <type> <name>[<count>] = ...`.
fn array_entries(text: &str) -> usize {
    text.lines()
        .filter(|line| line.starts_with("static const "))
        .filter_map(|line| {
            line.split_once('[')?
                .1
                .split_once("] =")?
                .0
                .parse::<usize>()
                .ok()
        })
        .sum()
}

/// The profile the lowered shader compiles for: no host wave operations
/// and no 64-bit integers, so every Direct3D 12 driver runs it.
pub const PROFILE: &str = "cs_5_0";

/// What [`Lowered::stops_by_name`] calls a program that runs past its last
/// dword: no `s_endpgm` on the way, or an instruction the end cuts.
pub const PAST_END: &str = "(ran past the program end)";
/// What it calls a branch outside the program.
pub const BRANCH_OUTSIDE: &str = "(branch outside the program)";
/// What stands for the instruction of a stop that none gives: of a pixel whose
/// quad was not read ([`anaconda_wave::launch::QUAD_NOT_READ`]). One word, as
/// [`stop_name`] takes the first.
pub const NO_QUAD: &str = "(quad-not-read)";
/// What it calls a stop that is not a reason of the program's.
const NO_REASON: &str = "(not a reason)";

/// The software single floats ([`float_constants`] go before them): the
/// text a lowered shader and a setup geometry entry share
/// (docs/shader-draw-form.md §11.5).
pub(crate) const FLOAT: &str = include_str!("float.hlsl");
/// The helpers every lowered shader starts with, its memory reads
/// (`regions.hlsl`) for at most three regions. Its comment that the block
/// of a wave given two regions holds no third header is out of date: a mesh
/// draw's does, and a plain draw's with one wide stage, which the other
/// stage's entry does not read. It stays, as a changed byte of an entry
/// misses the compilers' and drivers' caches.
const PRELUDE: &str = concat!(
    include_str!("float.hlsl"),
    include_str!("prelude.hlsl"),
    include_str!("regions.hlsl"),
    include_str!("prelude_rest.hlsl")
);
/// [`PRELUDE`] for a wide compute entry ([`lower_compute_wide`]): its
/// memory reads loop over every region (`regions_wide.hlsl`), then search
/// the table of its program's learned commits (`learned.hlsl`). The prelude
/// is in files of its parts so that [`PRELUDE`] stays the text every other
/// entry had before the wide count, byte for byte (§12.4 step 46).
const PRELUDE_WIDE: &str = concat!(
    include_str!("float.hlsl"),
    include_str!("prelude.hlsl"),
    "#if __SHADER_TARGET_MAJOR >= 6
// Dword `at` of the list of learned commits, in the launch block.
uint learned_word(uint at)
{
    return launch[LAUNCH_LEARNED + at];
}
#endif

",
    include_str!("learned.hlsl"),
    include_str!("regions_wide.hlsl"),
    include_str!("prelude_rest.hlsl")
);
/// [`PRELUDE`] for a mesh shader's waves ([`lower_mesh`]) and for a wide
/// vertex or pixel entry ([`LaneLaunch::wide`]), which are given as many
/// regions as a wide compute entry and write none (`regions_read.hlsl`,
/// §12.4 steps 86 and 93; its comment names the mesh shader's waves alone
/// and stays, as [`PRELUDE`]'s does). [`TRY_REGIONS`] in it stands
/// for the steps that try each region ([`mesh::try_regions`]).
const PRELUDE_READ: &str = concat!(
    include_str!("float.hlsl"),
    include_str!("prelude.hlsl"),
    include_str!("regions_read.hlsl"),
    include_str!("prelude_rest.hlsl")
);
/// [`PRELUDE_READ`] for a wide vertex entry that stores
/// ([`LaneLaunch::stores`]): it may write one of the regions it reads
/// (`regions_stored.hlsl`, §12.4 step 130).
const PRELUDE_STORED: &str = concat!(
    include_str!("float.hlsl"),
    include_str!("prelude.hlsl"),
    include_str!("regions_stored.hlsl"),
    include_str!("prelude_rest.hlsl")
);
/// The text [`PRELUDE_READ`] and [`PRELUDE_STORED`] end with, before which
/// that of an entry that learns ([`LaneLaunch::learns`]) has its own
/// `mem_dword`.
const PRELUDE_REST: &str = include_str!("prelude_rest.hlsl");
/// What an entry that learns has for it: the table of learned commits and a
/// `mem_dword` that reads it where no region gives the dword (§12.4 step
/// 134).
const LEARNED_DWORD: &str = concat!(
    "#if __SHADER_TARGET_MAJOR >= 6
// Dword `at` of the list of learned commits, which every draw reads: in a
// buffer of its own, and not in each one's launch block.
StructuredBuffer<uint> learned_list : register(t0, space2);
uint learned_word(uint at)
{
    return learned_list[at];
}
#endif

",
    include_str!("learned.hlsl"),
    include_str!("regions_learned.hlsl")
);
/// How an entry that learns asks for a dword that may lie past its buffer's
/// bound, where the load reads 0, or stops whatever is learned: reported, its
/// address would hide one that a commit can be learned for.
const MEMORY_DWORD_IN: &str =
    "// mem_dword's, which notes no miss of an address not `within` its bounds.
uint2 mem_dword_in(uint2 address, bool within)
{
    uint before = missed_set;
    uint2 dword = mem_dword(address);
    missed_set = within ? missed_set : before;
    return dword;
}

";
/// The calls in [`PRELUDE_REST`] of a dword that may lie past its bound, and
/// what an entry that learns has for each.
const DWORDS_IN_BOUNDS: [(&str, &str); 2] = [
    (
        "mem_dword(byte_address(buffer.xy, at))",
        "mem_dword_in(byte_address(buffer.xy, at), buffer_holds(buffer, at, DWORD_BYTES))",
    ),
    ("mem_dword(at.xy)", "mem_dword_in(at.xy, at.z == RANGE_IN)"),
];
/// The name the regions' own `mem_dword` takes there.
const REGION_DWORD: &str = "uint2 region_dword(uint2 address)";
/// What [`PRELUDE_READ`] and [`PRELUDE_STORED`] hold in place of the steps
/// that try each region.
const TRY_REGIONS: &str = "TRY_REGIONS;";
/// Spaces a nested block is indented by.
const INDENT: usize = 4;

/// What running a lowered program exactly costs, by what it was lowered to
/// (design §3: the exact form is costly, and its cost is measured).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Instructions with a lowering.
    pub instructions: u32,
    /// Of those, the ones that loop over the wave's lanes.
    pub lane_loops: u32,
    /// Of those, the ones that move a value between lanes.
    pub cross_lane: u32,
}

/// A program as a host shader.
#[derive(Clone, Debug)]
pub struct Lowered {
    /// Where the shader keeps a wave's registers.
    pub layout: Layout,
    /// What the shader costs to run.
    pub cost: Cost,
    /// The constants the program's text uses, before the state it is run on.
    head: String,
    /// The program's text after its state: the prelude, the tables, a
    /// function per instruction shape and `run`, the whole run.
    program: String,
    /// Why the shader stops, by status number less one.
    reasons: Vec<Stop>,
    /// The instructions lowered whose results are not established.
    approximate: Vec<&'static str>,
    /// Whether a fetch runs in place of the call at dword 0
    /// ([`lower_fetching`]): it reads the vertex index from v0.
    fetches: bool,
    /// The images its accesses name ([`Lowered::images`]).
    images: Vec<ImageUse>,
    /// Whether the waves were given writable memory ([`lower_compute`]).
    writable: bool,
    /// Whether the wave was lowered to store ([`LaneLaunch::stores`]), and
    /// the buffer it does store to ([`Lowered::written`]).
    stores: bool,
    written: Option<Result<BufferSite, String>>,
    /// The memory regions the waves are given ([`Lowered::memory_regions`]).
    regions: usize,
    /// Whether they read learned commits after those ([`Lowered::learns`]).
    learns: bool,
    /// Whether an image gather was lowered with an assumed result.
    depth_assumed: bool,
    /// Whether a scalar load through a descriptor was lowered, which
    /// reads 0 for a dword wholly past the bound.
    past_bound_zero: bool,
    /// Whether the program's LDS instructions were lowered, on an LDS of
    /// the assumed size ([`compute::LDS_ASSUMED_BYTES`]).
    lds: bool,
    /// Each `s_barrier` lowered as a pause for the group: the dword the
    /// wave goes on at, and the refusal a wave run alone meets there.
    barriers: Vec<(usize, Stop)>,
    /// Whether the program needs its quad's other lanes
    /// ([`Lowered::needs_quad`]).
    needs_quad: bool,
    /// Whether the waves share a group: an LDS instruction or a barrier
    /// was lowered, so the compute entry runs a group's waves together.
    shares_group: bool,
    /// The shape tables' values when they are read from buffers, and the
    /// rows among them ([`Lowered::shape_image`]).
    shape_image: Vec<u32>,
    shape_rows: usize,
    step_limit: u32,
}

/// Lowers `program`, run from its first dword. A wave still running after
/// `step_limit` instructions stops there, so a runaway loop cannot hang the
/// GPU (design §3).
///
/// Lowering never fails: where the interpreter would stop, or an
/// instruction has no lowering, the shader stops the wave with that reason
/// ([`Lowered::stops`]) if the wave gets there.
pub fn lower(program: &[u32], step_limit: u32) -> Lowered {
    lower_sized(program, Wave::Wave64, step_limit)
}

/// As [`lower`], for a program compiled for waves of size `wave`, which its
/// container names
/// ([`Evidence::marked_wave`](container::Evidence::marked_wave)): as
/// `anaconda_wave` runs it in a wave of that size (`Wave64::wave`).
pub fn lower_sized(program: &[u32], wave: Wave, step_limit: u32) -> Lowered {
    lowered(Emitter::whole(program, wave), step_limit)
}

/// As [`lower`], for a wave launched with lane 0 alone
/// (`Wave64::launched` 1, as `Wave64::alone` gives): the wave of one
/// vertex or pixel of a draw. The state holds only that lane
/// ([`Layout::lanes`]).
pub fn lower_lane(program: &[u32], step_limit: u32) -> Lowered {
    lower_lane_with(program, step_limit, LaneLaunch::default())
}

/// How a wave of one lane, or of one quad, is launched beyond its lanes
/// (docs/shader-draw-form.md §11.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneLaunch {
    /// The size of the wave the lane's program was compiled for, which says
    /// what its instructions are and do (`Wave64::wave`).
    pub wave: Wave,
    /// Whether the wave is a pixel's (`Wave64::launched_pixel`): the
    /// other lanes of its lane's quad are helper lanes, which scalar code
    /// sees in EXEC and lane instructions never run. A wave of a whole quad
    /// ([`lower_quad`]) has none.
    pub pixel_quads: bool,
    /// The VGPR the wave is launched with I in, J in the next, if any (the
    /// pixel entry's [`PixelLaunch::barycentrics`]): in a wave of one lane,
    /// an image sample whose coordinates are interpolated on them takes its
    /// footprint from their screen derivatives
    /// (docs/shader-draw-form.md §11.10).
    pub barycentrics: Option<u8>,
    /// Whether the wave is given [`COMPUTE_REGIONS`] memory regions to
    /// read at [`READ_MEMORY_REGISTERS`], as a mesh shader's waves
    /// ([`lower_mesh`]), and not the first two alone: a lane, or a quad,
    /// whose launch names the table of a root parameter other than 0 or the
    /// view heap, or a vertex that stores (docs/shader-draw-form.md §12.4
    /// steps 93, 104 and 130).
    pub wide: bool,
    /// Whether a wide wave reads, where none of those regions gives a dword,
    /// the commits that draws' stops named, and reports the address of its own
    /// stop ([`Lowered::learns`]): one whose launch names the view heap.
    pub learns: bool,
    /// Whether a wide wave, a vertex's, may write one of those regions
    /// (`Wave64::stores`), at [`WRITTEN_REGISTER`] too: the one its launch
    /// block names after all else of the wave's ([`give_written`], §12.4
    /// step 130).
    pub stores: bool,
    /// The VGPRs the program is given (`Wave64::vgpr_count`).
    pub vgprs: usize,
}

/// [`lower_lane`]'s launch: a vertex's, in a wave of 64 lanes.
impl Default for LaneLaunch {
    fn default() -> LaneLaunch {
        LaneLaunch {
            // Not `Wave`'s own default, which is waves of 32 lanes.
            wave: Wave::Wave64,
            pixel_quads: false,
            barycentrics: None,
            wide: false,
            learns: false,
            stores: false,
            vgprs: VGPRS,
        }
    }
}

/// [`lower_lane`] for a wave launched as `launch` says: a pixel's wave
/// may widen EXEC to its lane's quad (`s_wqm`), and stops by name where
/// a helper lane would hand on a value the wave does not have
/// (`anaconda_wave::launch::HELPER_MASK` and the others).
pub fn lower_lane_with(program: &[u32], step_limit: u32, launch: LaneLaunch) -> Lowered {
    lower_launched(program, 1, step_limit, launch)
}

/// [`lower_lane_with`] for a wave launched with one whole quad
/// (`Wave64::quad`, docs/shader-draw-form.md §11.7): a pixel's whose
/// program needs its neighbours ([`Lowered::needs_quad`]). Lanes 0 to 3 are
/// the quad's top left, top right, bottom left and bottom right pixels. Its
/// last stop is the pixel entry's own, for a pixel whose quad the host does
/// not give ([`anaconda_wave::launch::QUAD_NOT_READ`]).
pub fn lower_quad(program: &[u32], step_limit: u32, launch: LaneLaunch) -> Lowered {
    let mut lowered = lower_launched(program, QUAD_LANES, step_limit, launch);
    lowered.reasons.push(Stop::Program(Error::Refused {
        offset: 0,
        instruction: NO_QUAD.to_string(),
        refusal: QUAD_NOT_READ,
    }));
    lowered
}

/// `program` lowered for a wave launched with `lanes` lanes as `launch`
/// says.
fn lower_launched(program: &[u32], lanes: usize, step_limit: u32, launch: LaneLaunch) -> Lowered {
    let mut emitter = Emitter::new(program, lanes).wide(launch.wide);
    emitter.wave = launch.wave;
    emitter.pixel_quads = launch.pixel_quads;
    emitter.barycentrics = launch.barycentrics;
    emitter.stores = launch.stores;
    emitter.learns = launch.learns;
    emitter.vgprs = launch.vgprs;
    lowered(emitter, step_limit)
}

/// As [`lower`], for a vertex program that runs `fetch` in place of its
/// call at dword 0 (design vertex-fetch.md F5), as
/// `anaconda_wave::jump::Code` does when given it: the inputs are read
/// from the vertex buffer of the launch block's header
/// ([`Layout::launch`]), for each lane the vertex v0 holds at launch. A
/// program whose dword 0 is not `s_swappc_b64` is lowered as [`lower`]
/// lowers it.
pub fn lower_fetching(program: &[u32], step_limit: u32, fetch: &Fetch) -> Lowered {
    lowered(Emitter::fetching(program, LANES, fetch), step_limit)
}

/// [`lower_fetching`] for a wave launched with lane 0 alone, as
/// [`lower_lane`], given the regions [`LaneLaunch::wide`] says by `wide`.
pub fn lower_lane_fetching(program: &[u32], step_limit: u32, fetch: &Fetch, wide: bool) -> Lowered {
    lowered(Emitter::fetching(program, 1, fetch).wide(wide), step_limit)
}

/// [`lower_lane_fetching`] of a vertex program whose fetch hands back
/// `record`, once the scan behind its call passes over what the lowering
/// reaches (`input::behind_call`, F5), or the scan's refusal: `NoCall`
/// when dword 0 is not an `s_swappc_b64` the fetch is lowered in place of.
pub(crate) fn lower_lane_behind_call(
    program: &[u32],
    step_limit: u32,
    fetch: &Fetch,
    record: &InputRecord,
    launch: LaneLaunch,
) -> Result<Lowered, InputRefusal> {
    let mut emitter = Emitter::fetching(program, 1, fetch).wide(launch.wide);
    emitter.stores = launch.stores;
    emitter.learns = launch.learns;
    emitter.vgprs = launch.vgprs;
    let (emitter, cases) = reached(emitter);
    let scan = input::behind_call(&cases, record).ok_or(InputRefusal::NoCall)?;
    scan.result()?;
    // A call whose link the lowering refuses stops there for every wave.
    if !emitter.fetches {
        return Err(InputRefusal::NoCall);
    }
    Ok(assembled(emitter, &cases, step_limit))
}

/// The program of `emitter` lowered: every case its first dword leads to.
fn lowered(emitter: Emitter, step_limit: u32) -> Lowered {
    let (emitter, cases) = reached(emitter);
    assembled(emitter, &cases, step_limit)
}

/// Every case the first dword of `emitter`'s program leads to, with the
/// emitter that lowered them.
///
/// A program with an image access is lowered twice: the first lowering's
/// cases say where each access's T# and coordinates come from
/// (`sample::facts`), which the second lowers it by. So is one with a move
/// through an index in M0, for the places of its VGPRs
/// (`Emitter::again`). A program with neither is lowered once, as it always
/// was.
pub(crate) fn reached(mut emitter: Emitter) -> (Emitter, BTreeMap<usize, emit::Reached>) {
    let cases = emit::reach(&mut emitter);
    if !emitter.samples && !emitter.indexes {
        return (emitter, cases);
    }
    let mut again = emitter.again();
    if emitter.samples {
        again.images = Some(sample::facts(
            &cases,
            emitter.barycentrics,
            emitter.pixel_quads,
        ));
    }
    let cases = emit::reach(&mut again);
    (again, cases)
}

/// The number an indexed lane load's descriptor refusal is given:
/// its place in [`INDEXED_REFUSALS`], from 1.
fn indexed_refusal(refusal: anaconda_wave::Refusal) -> usize {
    1 + INDEXED_REFUSALS
        .iter()
        .position(|r| *r == refusal)
        .expect("an indexed refusal")
}

/// What a case of this `text` counts for towards the bound its entry
/// shares functions from: its length, but for the typed accesses that
/// compile to more than theirs ([`TYPED_CASE_BYTES`]).
fn case_bytes(text: &str) -> usize {
    let typed = ["TYPED_FACTS[", "typed_store("];
    match typed.iter().any(|part| text.contains(part)) {
        true => TYPED_CASE_BYTES,
        false => text.len(),
    }
}

/// The shader of `emitter`'s `cases`.
fn assembled(emitter: Emitter, cases: &BTreeMap<usize, emit::Reached>, step_limit: u32) -> Lowered {
    let case_bytes: usize = cases.values().map(|r| case_bytes(&r.case.text)).sum();
    let needs_quad = quad::needs_quad(&emitter, cases);
    let written = emitter.stores.then(|| written_buffer(cases)).flatten();
    let holds_quads = emitter.holds_quads();
    let wide = emitter.regions > COMPUTE_REGIONS_FIRST;
    let learns = wide && emitter.learns;
    let layout = emitter.layout;
    let launched = layout.lanes();
    // A compute program's default and wide entries have the same cases, so
    // they choose the same form, which the shape tables a dispatch binds
    // rest on.
    let least = if launched == emitter.wave.lanes() {
        COMPUTE_SHARE_LEAST_BYTES
    } else {
        SHARE_LEAST_BYTES
    };
    let shaped = |share| {
        shape::shaped(
            cases.iter().map(|(at, r)| (*at, r.case.text.as_str())),
            share,
            emitter.table_buffers.then_some(STATIC_SHAPE_BYTES),
        )
    };
    let own_data = emitter.reads_place.then(|| program_data(emitter.program));
    let own_data = own_data.unwrap_or_default();
    let own_entries = array_entries(&emitter.tables) + array_entries(&own_data);
    let share = emitter.share_always || case_bytes >= least;
    let shaped = match shaped(share) {
        // shortcut: a mesh pass's or a wide vertex or pixel entry whose shared tables are past the bound keeps a function per instruction; bind it table buffers as a compute entry's when a run is held up by one.
        shared
            if share
                && !emitter.table_buffers
                && case_bytes < SHARE_LEAST_BYTES
                && shared.bytes + shape::ARG_BYTES * own_entries > STATIC_ARRAY_BYTES =>
        {
            shaped(false)
        }
        shaped => shaped,
    };
    let launched_mask = u64::MAX >> (LANES - launched);
    let helpers = if emitter.pixel_quads {
        helper_lanes(launched_mask)
    } else {
        0
    };
    // First, where the compile reads it (shape_table_entries).
    let entries = shaped.entries + own_entries;
    let mut text = format!("{SHAPE_ENTRIES_LINE}{entries}u;\n");
    for (name, value) in [
        ("LANES", emitter.wave.lanes()),
        ("HELD", launched),
        ("LAUNCHED_LOW", launched_mask as u32 as usize),
        ("LAUNCHED_HIGH", (launched_mask >> u32::BITS) as usize),
        ("HELPERS_LOW", helpers as u32 as usize),
        ("HELPERS_HIGH", (helpers >> u32::BITS) as usize),
        ("HALF_LANES", HALF_LANES),
        ("QUAD_LANES", QUAD_LANES),
        ("ROW_LANES", ROW_LANES),
        ("BANK_LANES", BANK_LANES),
        ("DPP8_LANES", DPP8_LANES),
        ("PERMLANE_SELECT_BITS", PERMLANE_SELECT_BITS),
        ("PERMUTE_LANE_BYTES", PERMUTE_LANE_BYTES as usize),
        ("NOT_FOUND", NOT_FOUND as usize),
        ("NO_LANE", NO_LANE as usize),
        ("VCC", VCC),
        ("EXEC", EXEC),
        ("SCC", SCC),
        ("HALF_TOWARD_ZERO", HALF_TOWARD_ZERO),
        ("STATUS", STATUS),
        ("AT", AT),
        ("STEPS", STEPS),
        ("LAUNCH_REGION", LAUNCH_REGION),
        ("LAUNCH_REGION1", LAUNCH_REGION1),
        ("LAUNCH_REGION2", LAUNCH_REGION2),
        ("WAVE_DWORDS", layout.wave_dwords()),
        ("STEP_LIMIT", step_limit as usize),
        ("ENDED", Status::ENDED as usize),
        ("STEP_LIMITED", Status::STEP_LIMIT as usize),
        ("RUNNING", Status::RUNNING as usize),
        ("NO_CASE", Status::NO_CASE as usize),
        ("STRIDE_SHIFT", STRIDE_SHIFT as usize),
        ("STRIDE_ONE", STRIDE_ONE as usize),
        ("NO_BOUND", NO_BOUND as usize),
        ("RAW_DWORDS", RAW_DWORDS as usize),
        ("RAW_BOUNDED", RAW_BOUNDED as usize),
        ("BASE_HIGH", BASE_HIGH as usize),
        ("STRIDE_BITS", STRIDE_BITS as usize),
        ("SWIZZLE_ENABLE", SWIZZLE_ENABLE as usize),
        ("TYPE_BITS", TYPE_BITS as usize),
        ("DWORD_BYTES", DWORD_BYTES as usize),
        ("ADD_TID_ENABLE", ADD_TID_ENABLE as usize),
        ("OOB_SELECT_SHIFT", OOB_SELECT_SHIFT as usize),
        ("OOB_SELECT_BITS", OOB_SELECT_BITS as usize),
        ("OOB_SELECT_WITH_OFFSET", OOB_SELECT_WITH_OFFSET as usize),
        ("OOB_SELECT_STRUCTURED", OOB_SELECT_STRUCTURED as usize),
        ("OOB_SELECT_RAW", OOB_SELECT_RAW as usize),
        ("SELECT_BITS", SELECT_BITS as usize),
        ("SELECT_MASK", SELECT_MASK as usize),
        ("SELECT_ONE", SELECT_ONE as usize),
        ("SELECT_ZERO", SELECT_ZERO as usize),
        ("SELECT_X", SELECT_X as usize),
        ("FORMAT_SHIFT", FORMAT_SHIFT as usize),
        ("FORMAT_BITS", FORMAT_BITS as usize),
        ("TYPED_FIELDS", TYPED_FIELDS as usize),
        ("REFUSED_NOT_BUFFER", indexed_refusal(DESCRIPTOR)),
        ("REFUSED_SWIZZLED", indexed_refusal(SWIZZLED)),
        ("REFUSED_ADD_TID", indexed_refusal(ADD_TID)),
        ("REFUSED_OOB_MODE", indexed_refusal(OOB_MODE)),
        ("FIELD_OFFSET", FIELD_OFFSET as usize),
        ("FIELD_WIDTH_SHIFT", FIELD_WIDTH_SHIFT as usize),
        ("FIELD_WIDTH_BITS", FIELD_WIDTH_BITS as usize),
    ] {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    for (name, value) in PLACES {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    for (name, value) in later_places(emitter.regions) {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    text += &float_constants();
    if learns {
        let most = match emitter.writable {
            true => COMPUTE_LEARNED,
            false => DRAWS_LEARNED,
        };
        let places = [
            ("LEARNED_MOST", most),
            ("REGION_DWORDS", REGION_DWORDS),
            ("LAUNCH_LEARNED", LAUNCH_LEARNED),
        ];
        // A draw's launch block holds no list of them.
        let places = &places[..if emitter.writable { 3 } else { 2 }];
        for (name, value) in places {
            let _ = writeln!(text, "static const uint {name} = {value}u;");
        }
    }
    let tried = || mesh::try_regions(emitter.regions, emitter.stores);
    let mut program = match (wide, emitter.writable) {
        (true, true) => PRELUDE_WIDE.to_string(),
        (true, false) if emitter.stores => PRELUDE_STORED.replace(TRY_REGIONS, &tried()),
        (true, false) => PRELUDE_READ.replace(TRY_REGIONS, &tried()),
        (false, _) => PRELUDE.to_string(),
    };
    if learns {
        let rest = program.split_off(program.len() - PRELUDE_REST.len());
        if !emitter.writable {
            program = program.replacen(MEMORY_DWORD, REGION_DWORD, 1) + LEARNED_DWORD;
        }
        program += MEMORY_DWORD_IN;
        program += &DWORDS_IN_BOUNDS
            .iter()
            .fold(rest, |rest, (any, within)| rest.replacen(any, within, 1));
    }
    if !own_data.is_empty() {
        program = own_data + &program.replacen(MEMORY_DWORD, GIVEN_DWORD, 1);
    }
    let images = emitter.images.unwrap_or_default();
    let quad_stores = holds_quads && images.uses.iter().any(|image| image.stored);
    if !images.uses.is_empty() {
        program += &sample::image_text(&images);
    }
    if quad_stores {
        program += QUAD_STORES;
    }
    program += &emitter.tables;
    let (float_state, float_unit) = float_unit(&emitter.float_ops, emitter.float_words);
    program += &float_state;
    program += &shaped.tables;
    program += &shaped.functions;
    program += &float_unit;
    let shares_group = emitter.lds || !emitter.barriers.is_empty();
    program += RUN_HEAD;
    // A group's wave runs on from where it paused at a barrier.
    program += if shares_group {
        RUN_FROM_STATE
    } else {
        RUN_FROM_START
    };
    if quad_stores {
        program += "covered = ld(EXEC);\n";
    }
    if learns {
        // A miss is of the step that stops the wave, never of one before it.
        program += &RUN_START.replacen("{\n", "{\nmissed_set = 0u;\n", 1);
    } else {
        program += RUN_START;
    }
    program += &shaped.dispatch;
    program += "}\n";
    if !emitter.float_ops.is_empty() {
        program += FLOAT_STEP;
    }
    program += RUN_END;

    let regions = if emitter.writable || wide {
        emitter.regions
    } else {
        READ_REGIONS
    };
    Lowered {
        head: text,
        program,
        layout,
        cost: emitter.cost,
        reasons: emitter.reasons,
        approximate: emitter.approximate,
        fetches: emitter.fetches,
        images: images.uses,
        writable: emitter.writable,
        stores: emitter.stores,
        written,
        regions,
        learns,
        depth_assumed: emitter.gathers,
        past_bound_zero: emitter.past_bound_zero,
        lds: emitter.lds,
        barriers: emitter.barriers,
        needs_quad,
        shares_group,
        shape_image: shaped.image,
        shape_rows: shaped.rows,
        step_limit,
    }
}

/// How the prelude defines its one read of the wave's memory, and the name
/// that read takes in an entry whose `mem_dword` is [`program_data`]'s.
const MEMORY_DWORD: &str = "uint2 mem_dword(uint2 address)";
const GIVEN_DWORD: &str = "uint2 given_dword(uint2 address)";

/// The `mem_dword` of an entry whose `program` reads its own address: the
/// program's data (`anaconda_wave::jump::data`) at the addresses it makes of
/// that, the wave's memory at every other. Empty for a program with no data,
/// whose prelude stays as it is.
fn program_data(program: &[u32]) -> String {
    let data = anaconda_wave::jump::data(program);
    if data.is_empty() {
        return String::new();
    }
    let first = anaconda_wave::jump::place(data.start);
    let dwords: Vec<String> = program[data].iter().map(|d| format!("{d:#x}u")).collect();
    let count = dwords.len();
    format!(
        "
// The dwords after the program's end, at the address s_getpc_b64 places them.
static const uint program_data[{count}] = {{ {} }};

{GIVEN_DWORD};

{MEMORY_DWORD}
{{
    // Past the data for an address before it, which wraps.
    uint index = (address.x - {:#x}u) >> 2u;
    bool own = address.y == {:#x}u && (address.x & 3u) == 0u && index < {count}u;
    uint2 dword = uint2(program_data[own ? index : 0u], 1u);
    if (!own)
    {{
        dword = given_dword(address);
    }}
    return dword;
}}
",
        dwords.join(", "),
        first as u32,
        first >> u32::BITS
    )
}

/// The one buffer the stores of whole dwords of `cases`, a storing
/// vertex's, write to, by where its V# is from: `None` when no lane reaches
/// one, or why the host cannot say which region of memory they all write.
fn written_buffer(cases: &BTreeMap<usize, emit::Reached>) -> Option<Result<BufferSite, String>> {
    let ran = cases.iter().filter(|(_, reached)| !reached.case.always);
    let mut stores = ran
        .filter_map(|(&at, reached)| {
            let inst = reached.case.inst.as_ref()?;
            let write = LaneWrite::of(inst, base_name(inst.info.name)).ok()?;
            Some((at, write.place.descriptor))
        })
        .peekable();
    stores.peek()?;
    let sources = provenance::ImageSources::of(cases);
    let buffers = stores.map(|(at, descriptor)| {
        let buffer = sources.buffer(at, descriptor);
        buffer.map_err(|leaf| format!("its V# rests on {}", leaf.of_a_base()))
    });
    Some(buffers.reduce(one_buffer).expect("a store"))
}

/// The one buffer that `first` and `next` both are.
fn one_buffer(
    first: Result<BufferSite, String>,
    next: Result<BufferSite, String>,
) -> Result<BufferSite, String> {
    let (first, next) = (first?, next?);
    match first == next {
        true => Ok(first),
        false => Err("stores through V#s from two places".to_string()),
    }
}

/// The regions every entry is given ([`READ_MEMORY`]) but a compute
/// program's, a mesh shader's waves and a wide lane's or quad's.
const READ_REGIONS: usize = 2;

pub(crate) const READ_MEMORY: &str = "
// The memory regions a wave is given.
static const uint MEMORY_REGIONS = 2u;
// The dwords of the first memory region every wave is given.
StructuredBuffer<uint> memory : register(t0);
// The dwords of the second region, as `memory`.
StructuredBuffer<uint> memory1 : register(t3);

uint memory_load(uint index)
{
return memory[index];
}

uint memory1_load(uint index)
{
return memory1[index];
}

// No third region: mem_dword reads none past MEMORY_REGIONS.
uint memory2_load(uint index)
{
return 0u;
}
";

/// Where the launch block holds the header of region `n`
/// (`state::launch_region`), as an entry's text says it.
pub(crate) fn region_header(n: usize) -> String {
    match n {
        0 => "LAUNCH_REGION".to_string(),
        1 => "LAUNCH_REGION1".to_string(),
        2 => "LAUNCH_REGION2".to_string(),
        n => format!(
            "LAUNCH_REGION2 + {}u",
            state::launch_region(n) - LAUNCH_REGION2
        ),
    }
}

/// The functions by which a wide compute entry's `mem_dword` and
/// `mem_place` (regions_wide.hlsl) take region `n` of the first
/// `regions`: where its header is in the launch
/// block ([`region_header`]), the place a write to it is given
/// (`emit::region_place`), and its dword at an index (its buffer's
/// `_load`). Each is one expression of `n`, which the callers' unrolled
/// loops give as a literal. A root view has no bounds and a select may run
/// every side, so `region_load` reads each other region at index 0, not
/// at region n's index, even if the compiler does not fold `n`.
pub(crate) fn region_functions(regions: usize) -> String {
    let chain = |of: &dyn Fn(usize) -> String| {
        let mut text = String::new();
        for n in 1..regions {
            let _ = write!(text, "n == {n}u ? {} : ", of(n));
        }
        text + &of(0)
    };
    format!(
        "
// Where the header of region n (below MEMORY_REGIONS) is in the launch
// block.
uint region_header(uint n)
{{
return {};
}}

// The place a write to region n is given (mem_place).
uint region_place(uint n)
{{
return {};
}}

// The dword at `index` of region n.
uint region_load(uint n, uint index)
{{
return {};
}}
",
        chain(&region_header),
        chain(&region_place),
        chain(&|n| format!("{}_load(n == {n}u ? index : 0u)", region_buffer(n)))
    )
}

/// The constants [`FLOAT`] reads: the float relations and the float
/// refusals, each refusal numbered by its place in `float::REFUSALS`.
pub(crate) fn float_constants() -> String {
    let mut text = String::new();
    for (name, value) in [
        ("FLOAT_LESS", float::LESS),
        ("FLOAT_EQUAL", float::EQUAL),
        ("FLOAT_GREATER", float::GREATER),
        ("FLOAT_UNORDERED", float::UNORDERED),
        ("FLOAT_ANY_RELATION", float::ANY_RELATION),
    ] {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    for (number, (name, _)) in (1..).zip(float::REFUSALS) {
        let _ = writeln!(text, "static const uint {name} = {number}u;");
    }
    text + &stand_in_tables()
}

/// The tables of `anaconda_wave::float::power` and `turn`, which
/// `float.hlsl`'s power of two, base-two logarithm, sine and cosine read: a
/// 64-bit entry as `uint2(low, high)`.
fn stand_in_tables() -> String {
    use anaconda_wave::float::power::{EXP_OFFSETS, EXP_SERIES, LOG_OFFSETS, LOG_SERIES};
    use anaconda_wave::float::turn::{COSINE_SERIES, SINE_SERIES, TWO_PI};
    let dwords = |values: &[u32]| -> String {
        let entries: Vec<String> = values.iter().map(|v| format!("{v:#x}u")).collect();
        entries.join(", ")
    };
    let pairs: Vec<String> = LOG_OFFSETS
        .iter()
        .map(|v| format!("uint2({:#x}u, {:#x}u)", *v as u32, v >> u32::BITS))
        .collect();
    let mut text = String::new();
    let _ = writeln!(
        text,
        "static const uint2 FLOAT_LOG_OFFSETS[{}] = {{ {} }};",
        LOG_OFFSETS.len(),
        pairs.join(", ")
    );
    let _ = writeln!(
        text,
        "static const uint2 FLOAT_TWO_PI = uint2({:#x}u, {:#x}u);",
        TWO_PI as u32,
        TWO_PI >> u32::BITS
    );
    for (name, values) in [
        ("FLOAT_LOG_SERIES", &LOG_SERIES[..]),
        ("FLOAT_EXP_OFFSETS", &EXP_OFFSETS[..]),
        ("FLOAT_EXP_SERIES", &EXP_SERIES[..]),
        ("FLOAT_SINE_SERIES", &SINE_SERIES[..]),
        ("FLOAT_COSINE_SERIES", &COSINE_SERIES[..]),
    ] {
        let _ = writeln!(
            text,
            "static const uint {name}[{}] = {{ {} }};",
            values.len(),
            dwords(values)
        );
    }
    text
}

/// The compute entry's state: the waves' states end to end in `waves`,
/// thread `x` running wave `x`.
pub(crate) const COMPUTE_STATE: &str = "
RWStructuredBuffer<uint> waves : register(u0);
// The first dword of the wave this thread runs.
static uint wave_base;

uint ld(uint index)
{
return waves[wave_base + index];
}

void st(uint index, uint value)
{
waves[wave_base + index] = value;
}
";

/// The compute entry: thread `x` runs wave `x`.
const COMPUTE_MAIN: &str = "
[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
wave_base = wave.x * WAVE_DWORDS;
run();
}
";

/// The run of the wave in the state, down to the first case: the wave runs
/// one instruction a turn until it stops, and the step limit is tested
/// before each.
///
/// Each instruction shape is a function of its own (`shape_` and its
/// number, [`shape`]), which gives where the wave goes next and whether it
/// stops; the case of the shape `shape_rows` gives the dword `pc` takes
/// that pair, and a dword with no instruction reads shape 0, which has no
/// case, as does one past the table. The switch is marked `[forcecase]`,
/// a switch in the compiled code. Left to choose, FXC tries to flatten it and fails
/// ("internal error: l-value expected") on programs with several
/// conditional branches, and on an assignment from inside a block of a case
/// to a variable the loop carries. Marked `[branch]`, a chain of ifs, it
/// took FXC 114 s to over 200 s on programs with two lane loops in a row
/// (`v_cmpx` then `exp`; the vertex fetch then `v_mov_b32`), in every form,
/// and with optimisation off still 32 s; `[forcecase]` compiles them in
/// under a second (fxc.exe on CI, 2026-12-06).
///
/// The loop is marked `[fastopt]`, which keeps FXC from unrolling it. With
/// `[loop]`, FXC refuses the `v_cmpx` then `exp` program ("can't unroll
/// loops marked with loop attribute").
const RUN_START: &str = "uint stop = RUNNING;
[fastopt] while (stop == RUNNING)
{
if (steps == STEP_LIMIT)
{
stop = STEP_LIMITED;
}
else
{
steps++;
uint2 next = uint2(pc, NO_CASE);
uint2 row = shape_rows[min(pc, SHAPE_ROWS - 1u)];
[forcecase] switch (row.x)
{
";

/// After a case that gathered a float opcode's operands: the float unit
/// gives the values and the case runs again, on the same step.
const FLOAT_STEP: &str = "if (float_wanted != 0u)
{
float_unit();
steps--;
}
";

/// The values the float unit takes for each it gives.
pub(crate) const FLOAT_SOURCES: usize = 3;

/// The float unit of a program whose float opcodes are `ops`: each is
/// called once, here, for every case that runs it. A case's first run
/// gathers each active lane's operands and names its opcode; the unit
/// gives each of those lanes its value and refusal; the case's second run
/// reads them (`float_given`) and commits. A lane asks for up to `words`
/// values, a packed opcode's case for two: their operands lie after the
/// first ones', and `float_words` says how many it asks for. Its state,
/// which the cases use, then the unit; both empty for no opcodes.
fn float_unit(ops: &[&str], words: usize) -> (String, String) {
    if ops.is_empty() {
        return (String::new(), String::new());
    }
    let (held, one) = match words {
        1 => ("HELD".to_string(), true),
        _ => (format!("{words} * HELD"), false),
    };
    let or = |one_word: &'static str, more: &'static str| if one { one_word } else { more };
    let state = format!(
        "
static uint float_wanted = 0u;
static bool float_given = false;
static uint2 float_lanes = uint2(0u, 0u);
static uint float_in[{} * HELD];
static uint float_out[{held}];
static uint float_why[{held}];
{}",
        FLOAT_SOURCES * words,
        or("", "static uint float_words = 1u;\n"),
    );
    let mut text = format!(
        "
void float_unit()
{{
uint op = float_wanted;
float_wanted = 0u;
{}[loop] for (uint lane = 0u; lane < HELD; lane++)
{{
if (lane_bit(float_lanes, lane))
{{
{}uint a = float_in[{}lane];
uint b = float_in[{}HELD + lane];
uint c = float_in[{}2u * HELD + lane];
uint why = 0u;
uint value = 0u;
[forcecase] switch (op)
{{
",
        or(
            "",
            "[loop] for (uint word = 0u; word < float_words; word++)\n{\n"
        ),
        or("", "uint first = 3u * HELD * word;\n"),
        or("", "first + "),
        or("", "first + "),
        or("", "first + "),
    );
    for (number, op) in (1..).zip(ops) {
        let _ = writeln!(text, "case {number}u:\nvalue = {op}(a, b, c, why);\nbreak;");
    }
    let place = or("lane", "HELD * word + lane");
    text += &format!(
        "default:\nbreak;\n}}\nfloat_out[{place}] = value;\nfloat_why[{place}] = why;\n}}\n}}\n"
    );
    text += or("", "}\nfloat_words = 1u;\n");
    text += "float_lanes = uint2(0u, 0u);\nfloat_given = true;\n}\n";
    (state, text)
}

/// What [`RUN_START`] follows: the function's head, then its program
/// counter and step count, [`RUN_FROM_START`] or [`RUN_FROM_STATE`].
const RUN_HEAD: &str = "
void run()
{
";
/// A wave run once, from dword 0.
const RUN_FROM_START: &str = "uint pc = 0u;
uint steps = 0u;
";
/// A group's wave, run on from where it paused (§12.4 step 35): its
/// state's place and steps, both 0 at its launch.
const RUN_FROM_STATE: &str = "uint pc = ld(AT);
uint steps = ld(STEPS);
";

/// What a pixel's wave of its quad that writes an image holds beside its
/// state: the host runs it once for each pixel it covers, and each writes
/// its own.
const QUAD_STORES: &str = "
// The lanes active at the launch: the pixels the host covers.
static uint covered = 0u;
// The lanes whose image writes this run makes: a pixel's entry has one.
static uint own_lanes = 15u;
";

/// The run after the last case and the float step: how it ended, for
/// [`Lowered::outcome`].
const RUN_END: &str = "pc = next.x;
stop = next.y;
}
}
st(STATUS, stop);
st(AT, pc);
st(STEPS, steps);
}
";

/// `stops` counted by [`stop_name`], as [`Lowered::stops_by_name`] gives
/// them.
pub(crate) fn stops_by_name(stops: &[Stop]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for stop in stops {
        *counts.entry(stop_name(stop)).or_default() += 1;
    }
    counts
}

/// What stops the wave at `stop`: the mnemonic of an instruction that is
/// refused or not lowered, with the modifier or operand if that is what is
/// refused of it, or what an image access's T# rests on if it is not
/// followed, or the kind of fault in the program, with what a word that does
/// not decode holds.
pub(crate) fn stop_name(stop: &Stop) -> String {
    let mnemonic = |instruction: &str| {
        let name = instruction.split_whitespace().next();
        name.unwrap_or_default().to_string()
    };
    let of_the_program = |refusal: &Refusal| {
        matches!(refusal, Refusal::Modifier(_) | Refusal::Operand)
            || Leaf::ALL.iter().any(|leaf| leaf.refusal() == *refusal)
    };
    let fault = match stop {
        Stop::Program(Error::Refused {
            instruction,
            refusal,
            ..
        }) if of_the_program(refusal) => {
            return format!("{} ({refusal})", mnemonic(instruction));
        }
        Stop::Program(Error::Refused { instruction, .. })
        | Stop::NotLowered { instruction, .. } => return mnemonic(instruction),
        Stop::Program(Error::Decode(e)) => match e.kind {
            ErrorKind::OutOfRange | ErrorKind::Truncated { .. } => PAST_END,
            // The bits every encoding but the scalar ones is told by.
            ErrorKind::UnknownEncoding => {
                return format!("(undecoded word: high bits {:#x})", e.word >> 26)
            }
            kind => return format!("(undecoded word: {kind})"),
        },
        Stop::Program(Error::BranchOutside { .. }) => BRANCH_OUTSIDE,
        // The shader gives these for a run, never for a program.
        Stop::Program(Error::StepLimit { .. }) | Stop::NotRun | Stop::BadStatus(_) => NO_REASON,
        // A lowering is of one code run, with no callee.
        Stop::Program(Error::Code(_) | Error::InRun { .. }) => NO_REASON,
    };
    fault.to_string()
}

/// `text` with each line indented by the braces around it.
fn indented(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let mut depth = 0usize;
    for line in text.lines() {
        let line = line.trim();
        let closes = line.starts_with('}');
        // A line holding a whole `{ ... }` leaves the depth as it was.
        let opens = line.matches('{').count();
        let shuts = line.matches('}').count();
        if closes {
            depth = depth.saturating_sub(1);
        }
        if !line.is_empty() {
            out += &" ".repeat(depth * INDENT);
            out += line;
        }
        out.push('\n');
        depth = (depth + opens).saturating_sub(shuts - usize::from(closes));
    }
    out
}

impl Lowered {
    /// The program as a shader that runs whole waves, which the tests
    /// compare with the interpreter: HLSL for [`PROFILE`], entry point
    /// [`ENTRY`]. Made when asked for, since no draw or dispatch uses it. Its
    /// bindings are `RWStructuredBuffer<uint> waves : register(u0)`, the
    /// waves' states end to end, `StructuredBuffer<uint> memory :
    /// register(t0)`, the dwords of the memory every wave is given
    /// ([`memory_image`]), `StructuredBuffer<uint> launch :
    /// register(t1)`, a launch block ([`Layout::launch`]) of which it reads
    /// only the tail, where that memory's region is, and
    /// `StructuredBuffer<uint> memory1 : register(t3)`
    /// ([`MEMORY1_REGISTER`]), a second region's dwords, which the tail
    /// gives 0 dwords when there is none; thread `x` of a dispatch runs
    /// wave `x`. A program lowered with writable memory
    /// ([`lower_compute`]) binds the two regions as
    /// `RWByteAddressBuffer memory` and `memory1` at UAV registers
    /// [`WRITABLE_MEMORY_REGISTER`] and [`WRITABLE_MEMORY1_REGISTER`]
    /// instead, and the others of its [`COMPUTE_REGIONS`] as `memory2`
    /// and on at [`WRITABLE_MEMORY_REGISTERS`], and writes them. One
    /// lowered for a mesh shader's waves ([`lower_mesh`]) or for a wide
    /// lane or quad ([`LaneLaunch::wide`]) reads eight, at
    /// [`READ_MEMORY_REGISTERS`], by the launch block of
    /// [`Layout::wide_launch`].
    ///
    /// For a program whose waves share a group ([`Lowered::shares_group`],
    /// §12.4 step 35) this entry runs each wave alone and once: it neither
    /// clears the LDS's written bits nor goes on from a barrier, so a wave
    /// that meets one is left at it and its [`outcome`](Lowered::outcome)
    /// is the interpreter's for a wave alone: the barrier refused, as one
    /// in a wave that may write memory its group reads. Such a program
    /// runs on the host through [`Lowered::compute_waves`] only, whose
    /// waves never end at a barrier.
    ///
    /// Such a compute program whose
    /// shape tables are over [`STATIC_SHAPE_BYTES`] also binds
    /// `StructuredBuffer<uint2> shape_rows` at [`SHAPE_ROWS_REGISTER`] and,
    /// when it has arguments, `StructuredBuffer<uint> shape_args` at
    /// [`SHAPE_ARGS_REGISTER`], filled from
    /// [`shape_image`](Lowered::shape_image).
    pub fn hlsl(&self) -> String {
        let memory = self.memory_state();
        indented(&(self.head.clone() + COMPUTE_STATE + &memory + &self.program + COMPUTE_MAIN))
    }

    /// The memory regions' declarations and readers, before the program: for
    /// waves given writable memory [`compute::written_memory`] of them, else
    /// read-only, [`READ_MEMORY`] or for a mesh shader's waves and a wide
    /// lane or quad [`mesh::read_memory`], and the one a vertex may write
    /// ([`mesh::stored_memory`]).
    fn memory_state(&self) -> String {
        match (self.writable, self.regions) {
            (true, regions) => compute::written_memory(regions),
            (false, READ_REGIONS) => READ_MEMORY.to_string(),
            (false, regions) => {
                let stored = self.stores.then(|| mesh::stored_memory(regions));
                mesh::read_memory(regions) + &stored.unwrap_or_default()
            }
        }
    }

    /// The buffer a program lowered to store ([`LaneLaunch::stores`]) writes,
    /// by where its V# is from, or why the host cannot follow its stores' V#s
    /// to one place; `None` for one with no store of whole dwords, the one
    /// write it runs.
    pub fn written(&self) -> Option<&Result<BufferSite, String>> {
        self.written.as_ref()
    }

    /// Every reason the shader can stop a wave for, other than the step
    /// limit: what the program holds that the interpreter refuses or the
    /// translator does not lower yet. Empty for a program that runs whole.
    pub fn stops(&self) -> &[Stop] {
        &self.reasons
    }

    /// The images the program's accesses name, each once: first those it
    /// reads, the `Texture2D<float4>` at [`IMAGE_REGISTER`] and each after
    /// it, then those it stores to, the `RWTexture2D<float4>` at
    /// [`WRITABLE_IMAGE_REGISTER`] and each after it. One of another
    /// [`ImageUse::shape`] is the type of that shape, and [`ImageUse::texels`]
    /// says what its texels may be: one of either kind is declared again, of
    /// whole numbers, as many registers after [`INTEGER_IMAGE_REGISTER`] or
    /// [`WRITABLE_INTEGER_IMAGE_REGISTER`], where the host gives the same
    /// view. The launch block must then say, in this order, which T# each is
    /// given for ([`give_images`]), or every lane that reaches an access of
    /// one not given stops (`anaconda_wave::image::NOT_GIVEN`). Only a program
    /// lowered with writable memory ([`lower_compute`]), or for a pixel
    /// ([`LaneLaunch::pixel_quads`]), stores.
    pub fn images(&self) -> &[ImageUse] {
        &self.images
    }

    /// Whether the program gathers from an image whose every texel is
    /// assumed (`anaconda_wave::image::FAR_DEPTH` in [`lower_compute`]):
    /// no image is bound for it, and each made dispatch of the program
    /// counts `Hatch::DepthPyramidAssumed`. False in the other lowerings,
    /// whose waves stop at a gather
    /// (`anaconda_wave::image::GATHER_NOT_GIVEN`).
    pub fn depth_assumed(&self) -> bool {
        self.depth_assumed
    }

    /// Whether the program loads scalars through a descriptor, whose
    /// dwords wholly past the bound read 0 (`anaconda_wave::memory::
    /// Buffer::scalar_dword_at`, docs/shader-draw-form.md §12.4 step 32):
    /// the RDNA3 and RDNA4 guides' rule, not the RDNA 2 guide's. Each
    /// made dispatch of such a program counts
    /// `Hatch::ScalarLoadPastBoundZero`, whether or not a dword was past:
    /// the lowered entry does not report the dwords it zero-filled.
    // shortcut: counted per dispatch of a program with such a load, not
    // per zero-filled dword as the interpreter counts; count in the stops
    // buffer when a run needs to tell the dispatches apart.
    pub fn past_bound_zero(&self) -> bool {
        self.past_bound_zero
    }

    /// Whether the program's LDS instructions were lowered on an LDS of
    /// the assumed size ([`compute::LDS_ASSUMED_BYTES`]): each made
    /// dispatch of such a program counts `Hatch::LdsSizeAssumed`.
    pub fn lds_assumed(&self) -> bool {
        self.lds
    }

    /// The memory regions the waves are given, each bound as its own
    /// buffer and given a header in the launch block:
    /// [`COMPUTE_REGIONS_FIRST`] for [`lower_compute`]'s,
    /// [`COMPUTE_REGIONS`] for [`lower_compute_wide`]'s, [`lower_mesh`]'s
    /// and a wide lane's or quad's ([`LaneLaunch::wide`]), and 2 for every
    /// other entry.
    pub fn memory_regions(&self) -> usize {
        self.regions
    }

    /// Whether the waves read the commits that earlier stops named where no
    /// region gives a dword, and their entry reports an address a stopped
    /// wave was not given, in the [`MISS_DWORDS`] after the slots of its
    /// `stops` buffer: a wide compute entry's, through a table of
    /// [`COMPUTE_LEARNED`] views in register space 1 (docs/shader-draw-form.md
    /// §12.4 step 123), and a draw's that was lowered to
    /// ([`LaneLaunch::learns`], step 134), through one of [`DRAWS_LEARNED`]
    /// whose list is at `t0` of space 2.
    pub fn learns(&self) -> bool {
        self.learns
    }

    /// Whether this is a pixel's wave of one lane that can stop only for
    /// want of its quad's other lanes, which [`lower_quad`] gives it
    /// (docs/shader-draw-form.md §11.7): the program reaches
    ///
    /// - a `ds_swizzle_b32` or DPP move inside each quad
    ///   (`anaconda_wave::launch::stays_in_quad`),
    /// - an `image_sample` or `_b` whose coordinates are not straight from an
    ///   interpolation, so that its footprint is not known, or
    /// - an instruction that a helper lane stops
    ///   (`anaconda_wave::launch::refusal_with_helpers`) while one may be
    ///   active: after an `s_wqm`, and before EXEC is put back from a copy
    ///   made before it.
    ///
    /// One that stops every wave, whatever it holds, does not count.
    ///
    /// False for every other form.
    pub fn needs_quad(&self) -> bool {
        self.needs_quad
    }

    /// Whether the waves of a group share an LDS or wait at a barrier
    /// (§12.4 step 35), so that the compute entry runs each group's waves
    /// together, one after another from barrier to barrier
    /// ([`compute_waves`](Lowered::compute_waves)).
    pub fn shares_group(&self) -> bool {
        self.shares_group
    }

    /// The values of the shape tables the shader reads from buffers, and
    /// the rows among them: each row's shape and first argument in turn,
    /// for `shape_rows` ([`SHAPE_ROWS_REGISTER`]), then the arguments, for
    /// `shape_args` ([`SHAPE_ARGS_REGISTER`]) from dword `2 * rows`.
    /// Empty, with 0 rows, when the text holds the tables: every entry but
    /// a compute program's with more than [`STATIC_SHAPE_BYTES`] of them.
    pub fn shape_image(&self) -> (&[u32], usize) {
        (&self.shape_image, self.shape_rows)
    }

    /// The mnemonic of each instruction lowered whose result is not
    /// established: one that rounds, on the assumption that the console
    /// rounds to nearest even, a reciprocal, root, power of two, base-two
    /// logarithm, sine or cosine, which runs as a stand-in for the console's,
    /// a float made a byte of a dword, whose rounding and range are assumed
    /// (`anaconda_wave::float::Basis`), one with an output modifier
    /// (`anaconda_wave::float::Output`), arithmetic of doubles, a conversion,
    /// a pack, arithmetic or a compare of half floats
    /// (`anaconda_wave::vector::rests_on_half_mode`), a typed load of 16
    /// bits a result (`anaconda_wave::memory::Typed::narrowed`), an image
    /// access, a read of the program's own address, which is made up
    /// (`anaconda_wave::jump::place`), or a write whose result can hang on the
    /// lanes' order ([`lower_compute`]). Empty for a program that is exact.
    pub fn approximations(&self) -> &[&'static str] {
        &self.approximate
    }

    /// Counts a shader with [`approximations`](Lowered::approximations)
    /// in `tally` as `Hatch::ShaderApproximate`: once each time an outcome
    /// is read, whether or not the wave or draw ran one of them.
    pub(crate) fn count_approximate(&self, tally: &HatchTally) {
        if !self.approximate.is_empty() {
            tally.add(Hatch::ShaderApproximate);
        }
    }

    /// [`stops`](Lowered::stops) counted by what stops the wave: the
    /// mnemonic of an instruction that is refused or not lowered, with the
    /// modifier or operand if that is what is refused of it, or what an
    /// image access's T# rests on if it is not followed, or the kind of
    /// fault in the program, with what a word that does not decode holds.
    /// This is the list of what the translator still owes the program, and
    /// of the instructions it lowers that stop for some values a wave can
    /// hold.
    pub fn stops_by_name(&self) -> BTreeMap<String, usize> {
        stops_by_name(&self.reasons)
    }

    /// How the wave whose `state` the shader left ran: the number of
    /// instructions, as `Wave64::run` gives it, or why the wave stopped.
    /// A stopped wave keeps the state the last completed instruction left,
    /// and is counted in `tally` as `Hatch::ShaderStopped`. A wave of a
    /// shader with [`approximations`](Lowered::approximations) is counted
    /// as `Hatch::ShaderApproximate`. A wave left at a barrier (by
    /// [`hlsl`](Lowered::hlsl), which runs it alone) is refused there, as
    /// `Wave64::run` refuses a wave alone that may write.
    ///
    /// Panics when `state` is not one wave's state in this layout.
    pub fn outcome(&self, state: &[u32], tally: &HatchTally) -> Result<u64, Stop> {
        self.layout.check(state);
        self.count_approximate(tally);
        let stop = match state[STATUS] {
            Status::ENDED => return Ok(u64::from(state[STEPS])),
            Status::STEP_LIMIT => Stop::Program(Error::StepLimit {
                offset: state[AT] as usize,
                limit: u64::from(self.step_limit),
            }),
            Status::NOT_RUN => Stop::NotRun,
            Status::AT_BARRIER => {
                let at = state[AT] as usize;
                match self.barriers.iter().find(|(next, _)| *next == at) {
                    Some((_, refused)) => refused.clone(),
                    None => Stop::BadStatus(Status::AT_BARRIER),
                }
            }
            status => match self.reasons.get((status as usize).wrapping_sub(1)) {
                Some(reason) => reason.clone(),
                None => Stop::BadStatus(status),
            },
        };
        tally.add(Hatch::ShaderStopped);
        Err(stop)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use anaconda_wave::Wave64;

    /// `v_fma_f32 v1, v0, v2, v3`, `v_interp_p1_f32_e32 v2, v0, attr0.x`,
    /// `v_interp_p2_f32_e32 v2, v1, attr0.x`, `s_endpgm`.
    const FUSED_AND_INTERPOLATED: &[u32] =
        &[0xd54b_0001, 0x040e_0500, 0xc808_0000, 0xc809_0001, ENDPGM];

    #[test]
    fn every_fused_sum_and_interpolation_is_one_case_of_the_float_unit() {
        use anaconda_wave::input::{Param, INTERPOLATED_AS};
        for (alias, called) in FLOAT_ALIASES
            .iter()
            .filter(|(a, _)| a.starts_with("v_interp_"))
        {
            assert_eq!(*called, INTERPOLATED_AS, "{alias}");
        }
        for lowered in [
            lower(FUSED_AND_INTERPOLATED, STEP_LIMIT),
            lower_lane(FUSED_AND_INTERPOLATED, STEP_LIMIT),
        ] {
            let own = lowered
                .program
                .strip_prefix(PRELUDE)
                .expect("the prelude first");
            assert_eq!(own.matches("v_fma_f32(a, b, c, why)").count(), 1, "{own}");
            assert_eq!(own.matches("value = v_").count(), 1, "one case: {own}");
            assert_eq!(
                lowered.approximations(),
                ["v_fma_f32", "v_interp_p1_f32_e32", "v_interp_p2_f32_e32"]
            );
            // Only the parameters read are placed: P10 and P0 by p1, P20
            // by p2.
            let attributes: Vec<Slot> = lowered
                .layout
                .slots()
                .iter()
                .copied()
                .filter(|slot| matches!(slot, Slot::Attribute(..)))
                .collect();
            assert_eq!(
                attributes,
                [Param::P10, Param::P0, Param::P20].map(|p| Slot::Attribute(0, 0, p))
            );
        }
    }

    /// `v_cvt_f32_u32_sdwa v1, v0 dst_sel:WORD_0
    /// dst_unused:UNUSED_PRESERVE src0_sel:WORD_1`, `s_endpgm`.
    const CONVERTED_HIGH_WORD_TO_LOW: &[u32] = &[0x7e02_0cf9, 0x0005_1400, ENDPGM];

    #[test]
    fn an_sdwa_conversion_to_a_float_reads_its_field_and_places_its_result() {
        for lowered in [
            lower(CONVERTED_HIGH_WORD_TO_LOW, STEP_LIMIT),
            lower_lane(CONVERTED_HIGH_WORD_TO_LOW, STEP_LIMIT),
            lower_compute(CONVERTED_HIGH_WORD_TO_LOW, STEP_LIMIT),
            lower_compute_shared(CONVERTED_HIGH_WORD_TO_LOW, STEP_LIMIT),
        ] {
            let not_lowered = |stop: &Stop| matches!(stop, Stop::NotLowered { .. });
            assert!(
                !lowered.stops().iter().any(not_lowered),
                "{:?}",
                lowered.stops()
            );
            let own = lowered
                .program
                .strip_prefix(PRELUDE)
                .expect("the prelude first");
            assert!(own.contains("a = (a >> 16u) & 0xffffu;"), "{own}");
            // The float unit's value to the low word, the high word kept.
            assert!(
                own.contains("& 0xffff0000u) | (((value) << 0u) & 0xffffu))"),
                "{own}"
            );
        }
    }

    /// What this proves: an entry of a program that reads its own address
    /// looks for each dword in the program's data first and then in the
    /// memory it is given, whose read has another name there; the data
    /// counts as the program's other tables do; and a program with no data
    /// keeps the prelude as it is. Each counts as approximate.
    #[test]
    fn a_program_that_reads_its_own_address_has_its_data_in_its_entry() {
        // `s_getpc_b64 s[0:1]`, then the end and two dwords.
        const OWN: [u32; 4] = [0xbe80_1f00, ENDPGM, 0x1111_1111, 0x2222_2222];
        let defined = |program: &str, name: &str| {
            let of = format!("uint2 {name}(uint2 address)\n{{");
            // The prelude's files have the line ends git checked them out with.
            program.replace('\r', "").matches(&of).count()
        };
        for lowered in [
            lower(&OWN, STEP_LIMIT),
            lower_lane(&OWN, STEP_LIMIT),
            lower_compute_wide(&OWN, STEP_LIMIT),
            lower_mesh(&OWN, STEP_LIMIT),
            // What one that learns reads past its data is a region's dword or a
            // learned commit's.
            lower_mesh_given(&OWN, VGPRS, true, STEP_LIMIT),
        ] {
            let program = &lowered.program;
            let of_a_region = usize::from(lowered.learns() && !lowered.writable);
            assert_eq!(defined(program, "region_dword"), of_a_region);
            assert_eq!(lowered.approximations(), ["s_getpc_b64"]);
            assert!(program.contains("program_data[2] = { 0x11111111u, 0x22222222u };"));
            // Dword 2 of the program is at 0x18 + 8.
            assert!(program.contains("(address.x - 0x20u) >> 2u"), "{program}");
            assert!(program.contains("address.y == 0xc0deu"));
            assert_eq!(defined(program, "mem_dword"), 1);
            assert_eq!(defined(program, "given_dword"), 1);
            // And the address read is its dword 1's.
            assert!(program.contains("uint2(0x1cu, 0xc0deu)"));
        }
        let entries = |lowered: &Lowered| shape_table_entries(&lowered.hlsl());
        let bare = lower(&OWN[..2], STEP_LIMIT);
        assert_eq!(
            entries(&lower(&OWN, STEP_LIMIT)),
            entries(&bare) + 2,
            "the data's entries"
        );
        assert!(bare.program.starts_with(PRELUDE));
        assert_eq!(bare.approximations(), ["s_getpc_b64"]);
    }

    #[test]
    fn the_software_floats_use_no_state_and_call_only_their_own_functions() {
        // And every form holds them, and the helpers after the memory reads.
        for prelude in [PRELUDE, PRELUDE_WIDE, PRELUDE_READ, PRELUDE_STORED] {
            assert!(prelude.starts_with(FLOAT));
            assert!(prelude.ends_with(include_str!("prelude_rest.hlsl")));
        }
        for state in ["ld(", "st(", "HELD", "register(", "LANES"] {
            assert!(!FLOAT.contains(state), "{state}");
        }
        let code: String = FLOAT
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n");
        let words = |text: &str| -> Vec<(String, bool)> {
            // Each identifier, and whether a `(` follows it.
            let mut out = Vec::new();
            let mut rest = text;
            while let Some(start) = rest.find(|c: char| c.is_ascii_alphabetic() || c == '_') {
                rest = &rest[start..];
                let end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                let called = rest[end..].trim_start().starts_with('(');
                out.push((rest[..end].to_string(), called));
                rest = &rest[end..];
            }
            out
        };
        let all = words(&code);
        let defined: Vec<&str> = all
            .windows(2)
            .filter(|w| ["uint", "uint2", "bool", "int"].contains(&w[0].0.as_str()) && w[1].1)
            .map(|w| w[1].0.as_str())
            .collect();
        let intrinsics = [
            "abs", "for", "if", "int", "max", "min", "return", "uint", "uint2",
        ];
        for (name, called) in &all {
            if *called {
                let known = defined.contains(&name.as_str()) || intrinsics.contains(&name.as_str());
                assert!(known, "float.hlsl calls {name}, which it does not define");
            }
        }
        // And the constants it reads but does not define are the float ones.
        let constants = float_constants();
        for (name, _) in all.iter().filter(|(n, c)| {
            !c && n
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
                && n.len() > 1
        }) {
            let own = FLOAT.contains(&format!("static const uint {name} ="));
            let given = constants.contains(&format!(" {name} ="));
            // The stand-ins' tables are arrays.
            let table = constants.contains(&format!(" {name}["));
            assert!(own || given || table, "{name}");
        }
    }

    /// `s_nop 0`.
    pub(crate) const NOP: u32 = 0xbf80_0000;
    /// `s_endpgm`.
    pub(crate) const ENDPGM: u32 = 0xbf81_0000;
    /// `s_branch 5`.
    const BRANCH_5: u32 = 0xbf82_0005;
    pub(crate) const STEP_LIMIT: u32 = 7;

    /// The state of a new wave with `status`, `at` and `steps` as a shader
    /// would leave them.
    fn left(lowered: &Lowered, status: u32, at: u32, steps: u32) -> Vec<u32> {
        let mut state = lowered.layout.store(&Wave64::new());
        (state[STATUS], state[AT], state[STEPS]) = (status, at, steps);
        state
    }

    #[test]
    fn an_outcome_is_the_interpreters_and_every_stopped_wave_is_counted() {
        let program = [NOP, BRANCH_5, ENDPGM];
        let lowered = lower(&program, STEP_LIMIT);
        let outside = Error::BranchOutside {
            offset: 1,
            target: 7,
        };
        assert_eq!(lowered.stops(), [Stop::Program(outside.clone())]);
        assert_eq!(
            Wave64::new().run(&program, u64::from(STEP_LIMIT)),
            Err(outside.clone())
        );

        let tally = HatchTally::new();
        let ended = left(&lowered, Status::ENDED, 2, 3);
        assert_eq!(lowered.outcome(&ended, &tally), Ok(3));
        assert_eq!(tally.get(Hatch::ShaderStopped), 0, "an ended wave is none");

        let stops = [
            (1, Stop::Program(outside)),
            (
                Status::STEP_LIMIT,
                Stop::Program(Error::StepLimit {
                    offset: 2,
                    limit: u64::from(STEP_LIMIT),
                }),
            ),
            (Status::NOT_RUN, Stop::NotRun),
            (2, Stop::BadStatus(2)),
            (Status::RUNNING, Stop::BadStatus(Status::RUNNING)),
        ];
        for (count, (status, stop)) in (1..).zip(stops) {
            let state = left(&lowered, status, 2, 3);
            assert_eq!(lowered.outcome(&state, &tally), Err(stop));
            assert_eq!(tally.get(Hatch::ShaderStopped), count);
        }
    }

    #[test]
    fn a_wave_left_at_a_barrier_by_the_lone_entry_is_refused_there_as_the_interpreter_does() {
        /// `s_barrier`.
        const BARRIER: u32 = 0xbf8a_0000;
        let program = [NOP, BARRIER, ENDPGM];
        let lowered = lower_compute(&program, STEP_LIMIT);
        assert!(lowered.shares_group() && lowered.hlsl().contains("stop = AT_BARRIER;"));
        // A wave alone that may write is refused at the barrier, which is
        // no stop of the group entry's.
        let mut alone = Wave64::new();
        alone.writable = true;
        let refused = alone.run(&program, u64::from(STEP_LIMIT)).unwrap_err();
        assert!(lowered.stops().is_empty());

        let tally = HatchTally::new();
        let paused = left(&lowered, Status::AT_BARRIER, 2, 2);
        let outcome = lowered.outcome(&paused, &tally);
        assert_eq!(outcome, Err(Stop::Program(refused)));
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);
        // A place no barrier goes on at is none the shader leaves.
        let elsewhere = left(&lowered, Status::AT_BARRIER, 1, 2);
        let outcome = lowered.outcome(&elsewhere, &tally);
        assert_eq!(outcome, Err(Stop::BadStatus(Status::AT_BARRIER)));
    }

    #[test]
    fn each_outcome_read_of_a_shader_with_results_not_established_is_counted() {
        /// `v_add_f32_e32 v1, v0, v2`, which rounds.
        const FLOAT_ADD: u32 = 0x0602_0500;
        /// `v_min_f32_e32 v1, v0, v2`, which is exact.
        const FLOAT_MIN: u32 = 0x1e02_0500;
        /// `s_cbranch_scc1 1`, over the add.
        const SKIP_ONE: u32 = 0xbf85_0001;
        let program = [SKIP_ONE, FLOAT_ADD, FLOAT_MIN, ENDPGM];
        let rounds = lower(&program, STEP_LIMIT);
        assert_eq!(rounds.approximations(), ["v_add_f32_e32"]);
        let exact = lower(&[FLOAT_MIN, ENDPGM], STEP_LIMIT);
        assert!(exact.approximations().is_empty());
        // The float refusals a wave's values can bring are stops of both.
        assert_eq!(rounds.stops().len(), 5, "{:?}", rounds.stops());
        assert_eq!(exact.stops().len(), 3, "{:?}", exact.stops());

        let tally = HatchTally::new();
        let ended = left(&exact, Status::ENDED, 1, 2);
        assert_eq!(exact.outcome(&ended, &tally), Ok(2));
        assert_eq!(tally.get(Hatch::ShaderApproximate), 0);
        // The count is of the shader, not of what a wave ran: a wave that
        // branched over the add is counted too, and so is one that stopped.
        let ended = left(&rounds, Status::ENDED, 3, 3);
        assert_eq!(rounds.outcome(&ended, &tally), Ok(3));
        assert_eq!(tally.get(Hatch::ShaderApproximate), 1);
        assert_eq!(tally.get(Hatch::ShaderStopped), 0);
        let stopped = left(&rounds, 1, 1, 1);
        assert!(rounds.outcome(&stopped, &tally).is_err());
        assert_eq!(tally.get(Hatch::ShaderApproximate), 2);
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);

        // A draw's outcome is one read.
        let lane = lower_lane(&program, STEP_LIMIT);
        assert_eq!(lane.approximations(), ["v_add_f32_e32"]);
        let none = vec![0; lane.draw_stop_slots()];
        assert_eq!(lane.draw_outcome(&none, &tally), []);
        assert_eq!(tally.get(Hatch::ShaderApproximate), 3);
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    }

    /// What this proves (§12.4 step 132): a row permute whose op_sel has the
    /// reserved bit 3 is the same text as without, and counts as approximate.
    #[test]
    fn a_row_permute_with_the_reserved_op_sel_bit_is_counted_approximate() {
        /// `v_permlanex16_b32 v1, v0, s0, s1 op_sel:[1,0]`.
        const WITH_FI: u32 = 0xd778_0801;
        let permuted = |bits: u32| lower(&[WITH_FI | bits, 0x0004_0100, ENDPGM], STEP_LIMIT);
        let (known, reserved) = (permuted(0), permuted(1 << 14));
        assert!(known.approximations().is_empty());
        assert_eq!(reserved.approximations(), ["v_permlanex16_b32"]);
        assert_eq!(reserved.hlsl(), known.hlsl());
    }

    #[test]
    fn half_float_opcodes_share_one_call_and_each_is_counted_approximate_once() {
        /// `v_add_f16_e32 v1, v0, v2`, `v_min_f16_e32 v1, v0, v2` and
        /// `v_cmp_lt_f16_e32 vcc, v0, v2`.
        const ADD: u32 = 0x6402_0500;
        const MIN: u32 = 0x7402_0500;
        const CMP_LT: u32 = 0x7d92_0500;
        /// `v_pk_add_f16 v1, v0, v2`.
        const PACKED_ADD: [u32; 2] = [0xcc0f_4001, 0x1802_0500];
        let called = |hlsl: &str| hlsl.matches("value = v_add_f16(a, b, c, why);").count();
        // One value a lane: the unit has no second one.
        let one = lower(&[ADD, MIN, CMP_LT, ENDPGM], STEP_LIMIT);
        assert_eq!(called(&one.hlsl()), 1);
        assert!(!one.hlsl().contains("float_words"));
        // The minimum and the compare are exact, but for half denormals.
        assert_eq!(
            one.approximations(),
            ["v_add_f16_e32", "v_min_f16_e32", "v_cmp_lt_f16_e32"]
        );
        let two = lower(&[ADD, PACKED_ADD[0], PACKED_ADD[1], ENDPGM], STEP_LIMIT);
        assert_eq!(called(&two.hlsl()), 1);
        assert!(two.hlsl().contains("word < float_words;"));
        assert_eq!(two.hlsl().matches("float_words = 2u;").count(), 1);
        // The start, and after each run of the unit.
        assert_eq!(two.hlsl().matches("float_words = 1u;").count(), 2);
        assert_eq!(two.approximations(), ["v_add_f16_e32", "v_pk_add_f16"]);
    }

    #[test]
    fn the_arithmetic_of_doubles_is_on_bits_once_a_program_and_counted_approximate() {
        /// `v_add_f64 v[4:5], v[0:1], v[2:3]`, and `v_add_f64 v[4:5], v[0:1],
        /// -|v[0:1]|`.
        const ADD: [u32; 2] = [0xd564_0004, 0x0002_0500];
        const ADD_MODIFIED: [u32; 2] = [0xd564_0204, 0x4002_0100];
        /// `v_cvt_f32_f64_e32 v4, v[0:1]`.
        const TO_SINGLE: u32 = 0x7e08_1f00;
        let [a, b] = [ADD, ADD_MODIFIED];
        let lowered = lower(&[a[0], a[1], b[0], b[1], TO_SINGLE, ENDPGM], STEP_LIMIT);
        let hlsl = lowered.hlsl();
        assert_eq!(hlsl.matches("uint2 v_add_f64(uint2 a, ").count(), 1);
        assert!(hlsl.contains(", true, true), ld(HALF_TOWARD_ZERO) != 0u, why);"));
        assert_eq!(
            lowered.approximations(),
            ["v_add_f64", "v_add_f64", "v_cvt_f32_f64_e32"]
        );
        // No host double anywhere in the shader's code.
        for line in hlsl.lines() {
            let code = line.split("//").next().unwrap_or_default();
            for host in ["double ", "double2", "double(", "asdouble"] {
                assert!(!code.contains(host), "{line}");
            }
        }
        let none = lower(&[ENDPGM], STEP_LIMIT).hlsl();
        assert!(!none.contains("double_"));
    }

    #[test]
    fn a_float_instruction_is_lowered_to_its_function_modifiers_and_refusals() {
        /// `v_fma_f32 v1, v0, v2, -|v3| ` and `v_add_f32_e64 v1, v0, v2
        /// clamp`.
        const FMA_NEG_ABS: [u32; 2] = [0xd54b_0401, 0x840e_0500];
        const ADD_CLAMP: [u32; 2] = [0xd503_8001, 0x0002_0500];
        /// `v_cmp_lt_f32_e32 vcc, v0, v2`.
        const CMP_LT: u32 = 0x7c02_0500;
        let program = [
            FMA_NEG_ABS[0],
            FMA_NEG_ABS[1],
            ADD_CLAMP[0],
            ADD_CLAMP[1],
            CMP_LT,
            ENDPGM,
        ];
        let lowered = lower(&program, STEP_LIMIT);
        let hlsl = &lowered.hlsl();
        // The third source with its modifiers; the clamp after the sum.
        assert!(hlsl.contains("uint c = float_modified(ld("), "{hlsl}");
        assert!(hlsl.contains(", true, true);"));
        // Each float opcode is called once, in the float unit.
        assert_eq!(hlsl.matches("value = v_fma_f32(a, b, c, why);").count(), 1);
        assert_eq!(hlsl.matches("value = v_add_f32(a, b, c, why);").count(), 1);
        assert_eq!(hlsl.matches("float_unit();").count(), 1);
        assert!(hlsl.contains("value = float_clamp(value, why);"));
        assert_eq!(hlsl.matches("float_clamp(value, why)").count(), 1);
        assert!(hlsl.contains("if (float_compare(1u, a, b, why))"));
        // Each instruction's last stop takes every code left: FLOAT_NAN
        // by its number in the two sums, the clamp's and the compare's
        // by none.
        assert_eq!(hlsl.matches("if (why == 1u && refused == 0u)").count(), 2);
        assert_eq!(hlsl.matches("if (why != 0u && refused == 0u)").count(), 3);
        assert!(!hlsl.contains("if (why == 3u"));
        // No host float anywhere in the shader's code.
        let code: String = hlsl
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default())
            .collect();
        for float in ["float ", "float(", "asfloat", "asuint", "double", "half "] {
            assert!(!code.contains(float), "{float}");
        }
        // The stops are the interpreter's refusals in its order: the
        // fused sum's two, the clamped sum's three, the compare's one.
        use anaconda_wave::float::{DENORMAL, NAN, SIGNED_ZERO};
        let refusals: Vec<_> = lowered
            .stops()
            .iter()
            .map(|stop| match stop {
                Stop::Program(Error::Refused {
                    offset, refusal, ..
                }) => (*offset, *refusal),
                other => panic!("{other}"),
            })
            .collect();
        assert_eq!(
            refusals,
            [
                (0, NAN),
                (0, DENORMAL),
                (2, NAN),
                (2, DENORMAL),
                (2, SIGNED_ZERO),
                (4, DENORMAL),
            ]
        );
        // The shader's numbers for them are their places in the list.
        for (number, (name, _)) in (1..).zip(float::REFUSALS) {
            assert!(hlsl.contains(&format!("static const uint {name} = {number}u;")));
        }
    }

    #[test]
    fn only_what_the_program_reaches_is_lowered_and_only_its_vgprs_have_state() {
        // s_branch 1 over v_mov_b32 v9, 7 to v_mov_b32 v1, 7.
        let lowered = lower(&[0xbf82_0001, 0x7e12_0287, 0x7e02_0287, ENDPGM], STEP_LIMIT);
        assert_eq!(lowered.layout.slots(), [Slot::Vgpr(1)]);
        assert!(lowered.stops().is_empty());
        assert_eq!(
            lowered.cost,
            Cost {
                instructions: 3,
                lane_loops: 1,
                cross_lane: 0
            }
        );
        assert!(lowered.hlsl().contains("// at 2:"));
        assert!(!lowered.hlsl().contains("// at 1:"));
    }

    #[test]
    fn a_primitive_export_has_a_slot_and_a_done_bit_of_its_own() {
        use anaconda_rdna::EXP_PRIM;
        use anaconda_wave::export::Kind;
        use state::{done_bit, EXPORTS_DONE};
        /// `exp prim v1, off, off, off done`.
        const EXPORT_PRIM: [u32; 2] = [0xf800_0941, 0x0000_0001];
        let lowered = lower(&[EXPORT_PRIM[0], EXPORT_PRIM[1], ENDPGM], STEP_LIMIT);
        assert_eq!(
            lowered.layout.slots(),
            [Slot::Export(EXP_PRIM), Slot::Vgpr(1)]
        );
        let done = done_bit(Kind::Primitive);
        assert_ne!(done, done_bit(Kind::Position));
        assert!(lowered.program.contains(&format!(
            "st({EXPORTS_DONE}u, ld({EXPORTS_DONE}u) | {done}u);"
        )));
        // Only a second export to the target stops.
        assert_eq!(lowered.stops().len(), 1);
    }

    #[test]
    fn a_typed_load_reads_its_formats_facts_from_one_table() {
        use anaconda_wave::memory::Typed;
        /// `buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen`.
        const LOAD_FORMAT: [u32; 2] = [0xe00c_1000, 0x8000_0401];
        /// `tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0
        /// format:[BUF_FMT_8_8_8_8_UNORM] offen`.
        const TLOAD_UNORM: [u32; 2] = [0xe9c3_1000, 0x8000_0401];
        /// `BUF_FMT_8_8_8_8_UNORM`.
        const UNORM_8_8_8_8: u32 = 56;
        /// `BUF_FMT_10_11_11_FLOAT`.
        const FLOAT_10_11_11: u32 = 36;
        let constants = emit::typed_constants();
        let (_, table) = constants.split_once("TYPED_FACTS[128] = { ").unwrap();
        let (table, _) = table.split_once(" }").unwrap();
        for (format, facts) in (0..).zip(table.split(", ")) {
            let want = Typed::of(format).map_or(0, emit::typed_facts);
            assert_eq!(facts, format!("{want}u"), "format {format}");
        }
        // A dword (log2 2) of three channels, the fifth number, then the 11,
        // 11 and 10 bits of x, y and z from bit 8 up, 6 each.
        let packed = emit::typed_facts(Typed::of(FLOAT_10_11_11).unwrap());
        assert_eq!(packed, 2 | 3 << 2 | 5 << 5 | 11 << 8 | 11 << 14 | 10 << 20);
        let mubuf = lower(&[LOAD_FORMAT[0], LOAD_FORMAT[1], ENDPGM], STEP_LIMIT);
        assert_eq!(mubuf.program.matches(&constants).count(), 1);
        assert!(mubuf
            .program
            .contains("uint facts = TYPED_FACTS[(word3 >> FORMAT_SHIFT) & FORMAT_BITS];"));
        // MTBUF's format is the instruction's: its facts are a constant.
        let mtbuf = lower(&[TLOAD_UNORM[0], TLOAD_UNORM[1], ENDPGM], STEP_LIMIT);
        let facts = emit::typed_facts(Typed::of(UNORM_8_8_8_8).unwrap());
        assert!(mtbuf.program.contains(&format!("uint facts = {facts}u;")));
        // A program of no typed access holds none of its helpers.
        let none = lower(&[ENDPGM], STEP_LIMIT).hlsl();
        assert!(!none.contains("TYPED_FACTS") && !none.contains("typed_lane("));
    }

    #[test]
    fn a_barrier_goes_on_and_an_allocation_request_is_kept_once() {
        use anaconda_wave::mesh::SECOND_ALLOC;
        use state::{ALLOC, ALLOC_SENT, M0};
        /// `s_barrier`.
        const BARRIER: u32 = 0xbf8a_0000;
        /// `s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)`.
        const ALLOC_REQ: u32 = 0xbf90_0009;
        let lowered = lower(&[BARRIER, ALLOC_REQ, ENDPGM], STEP_LIMIT);
        assert!(lowered
            .program
            .contains("uint stop = RUNNING;\ngo = 1u;\nreturn"));
        assert!(lowered.program.contains(&format!(
            "st({ALLOC}u, ld({M0}u));\nst({ALLOC_SENT}u, 1u);\ngo = 2u;"
        )));
        // Only a second request stops, by name.
        let refused = Stop::Program(Error::Refused {
            offset: 1,
            instruction: "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)".to_string(),
            refusal: SECOND_ALLOC,
        });
        assert_eq!(lowered.stops(), [refused]);
    }

    /// A program that samples is lowered twice: the second lowering is of
    /// the same wave size (§12.4 step 88).
    #[test]
    fn a_second_lowering_is_of_waves_of_the_same_size() {
        // v_cmp_lt_u32_e64 s3, 15, v0, whose mask is a pair in a wave of 64
        // lanes and may not start there; then image_sample v[0:3],
        // v[4:5], s[8:15], s[16:19].
        let program = [0xd4c1_0003, 0x0002_008f, 0xf080_0f08, 0x0082_0004, ENDPGM];
        let lowered = lower_sized(&program, Wave::Wave32, STEP_LIMIT);
        let stops = lowered.stops();
        assert!(!stops.is_empty(), "the sample's");
        for stop in stops {
            let of_the_sample = matches!(stop, Stop::Program(Error::Refused { offset: 2, .. }));
            assert!(of_the_sample, "{stop}");
        }
    }

    #[test]
    fn a_lowering_for_one_lane_holds_one_lane_and_has_that_waves_stops() {
        use anaconda_wave::launch::{CROSSES_UNLAUNCHED, LANE_NOT_LAUNCHED};
        /// `v_mov_b32 v1, 7`.
        const MOVE: u32 = 0x7e02_0287;
        /// `v_readlane_b32 s0, v0, 40`.
        const READ_LANE: [u32; 2] = [0xd760_0000, 0x0001_5100];
        let program = [MOVE, READ_LANE[0], READ_LANE[1], ENDPGM];
        let refused = |offset, instruction: &str, refusal| {
            Stop::Program(Error::Refused {
                offset,
                instruction: instruction.to_string(),
                refusal,
            })
        };

        let whole = lower(&program, STEP_LIMIT);
        assert_eq!(whole.layout.lanes(), LANES);
        assert!(whole.stops().is_empty());
        assert!(whole.hlsl().contains("static const uint HELD = 64u;"));
        let tests = |hlsl: &str| hlsl.matches("if (outside_launched())").count();
        assert_eq!(
            tests(&whole.hlsl()),
            0,
            "launched whole, no lane is outside"
        );

        let lane = lower_lane(&program, STEP_LIMIT);
        assert_eq!(lane.layout.lanes(), 1);
        assert_eq!(lane.layout.wave_dwords(), state::SLOTS + 1, "v1, one lane");
        assert!(lane.hlsl().contains("static const uint HELD = 1u;"));
        assert!(lane.hlsl().contains("static const uint LAUNCHED_LOW = 1u;"));
        assert!(lane
            .hlsl()
            .contains("static const uint LAUNCHED_HIGH = 0u;"));
        assert_eq!(
            lane.stops(),
            [
                refused(0, "v_mov_b32_e32 v1, 7", LANE_NOT_LAUNCHED),
                refused(1, "v_readlane_b32 s0, v0, 40", CROSSES_UNLAUNCHED),
            ]
        );
        assert_eq!(tests(&lane.hlsl()), 1, "the move's");
        // What comes after an instruction that always stops is not lowered.
        assert!(!lane.hlsl().contains("// at 3:"));

        // An instruction refused whatever the wave holds still stops first
        // for a lane that was not launched, as the interpreter does.
        /// `v_frexp_mant_f16_e32 v0, v1`.
        const REFUSED: u32 = 0x7e00_b301;
        let lane = lower_lane(&[REFUSED, ENDPGM], STEP_LIMIT);
        let reasons = lane.stops().iter().map(|stop| match stop {
            Stop::Program(Error::Refused { refusal, .. }) => *refusal,
            other => panic!("{other}"),
        });
        let reasons: Vec<_> = reasons.collect();
        assert_eq!(reasons, [anaconda_wave::Refusal::Opcode, LANE_NOT_LAUNCHED]);
        assert_eq!(tests(&lane.hlsl()), 1);
        let high = lowered(Emitter::new(&[ENDPGM], 33), STEP_LIMIT);
        assert!(high
            .hlsl()
            .contains("static const uint LAUNCHED_LOW = 4294967295u;"));
        assert!(high
            .hlsl()
            .contains("static const uint LAUNCHED_HIGH = 1u;"));
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 117): a float
    /// opcode's refusals are numbered after the one its DPP8 move has.
    #[test]
    fn a_float_opcode_numbers_its_refusals_after_its_moves_own() {
        // v_add_f32_dpp v1, v0, v2 dpp8:[7,6,5,4,3,2,1,0], then with fi:1.
        for (selector, first) in [(0xe9, 2), (0xea, 1)] {
            let moved = [0x0602_0400 | selector, 0x0539_7700, ENDPGM];
            let text = lower(&moved, STEP_LIMIT).hlsl();
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let numbered = format!("if (why == 1u && refused == 0u) {{ refused = {first}u;");
            assert!(text.contains(&numbered), "{selector:#x}");
        }
    }

    #[test]
    fn stops_are_counted_by_the_instruction_or_fault_that_makes_them() {
        /// `v_frexp_mant_f16_e32 v0, v1`, which the interpreter refuses.
        const REFUSED: u32 = 0x7e00_b301;
        /// No encoding has these high bits.
        const NO_ENCODING: u32 = 0xec44_60cd;
        // Branches lead to each fault: two mantissas of a half float, a word that does
        // not decode and a branch outside.
        let program = [
            0xbf85_0002, // s_cbranch_scc1 2
            REFUSED,
            ENDPGM,
            0xbf85_0001, // s_cbranch_scc1 1
            REFUSED,
            0xbf85_0001, // s_cbranch_scc1 1
            NO_ENCODING,
            BRANCH_5,
        ];
        let counted = |program: &[u32], want: &[(&str, usize)]| {
            let lowered = lower(program, STEP_LIMIT);
            let counts = lowered.stops_by_name();
            let counts: Vec<_> = counts.iter().map(|(name, n)| (&name[..], *n)).collect();
            assert_eq!(counts, want, "{program:#x?}");
        };
        let no_encoding = "(undecoded word: high bits 0x3b)";
        counted(
            &program,
            &[
                (BRANCH_OUTSIDE, 1),
                (no_encoding, 1),
                ("v_frexp_mant_f16_e32", 2),
            ],
        );
        // An opcode its encoding does not have: what does not decode of a
        // word is named.
        const NO_OPCODE: u32 = 0x3e00_0000;
        let no_opcode = "(undecoded word: VOP2 opcode 0x1f is not valid on gfx1030)";
        counted(&[NO_OPCODE, ENDPGM], &[(no_opcode, 1)]);
        // So is the modifier or the operand refused of an instruction that
        // runs without it: `v_cvt_f32_ubyte0_e64 v0, v1 mul:2` and
        // `v_mov_b32_e32 v0, src_shared_base`.
        let omod = "v_cvt_f32_ubyte0_e64 (modifier not applied: omod)";
        counted(&[0xd591_0000, 0x0800_0101, ENDPGM], &[(omod, 1)]);
        let base = "v_mov_b32_e32 (operand not modelled)";
        counted(&[0x7e00_02eb, ENDPGM], &[(base, 1)]);
        // No `s_endpgm`, and a literal the end cuts (`s_mov_b32 s0, lit`).
        const MOV_LITERAL: u32 = 0xbe80_03ff;
        for program in [&[0xbf80_0000][..], &[MOV_LITERAL]] {
            counted(program, &[(PAST_END, 1)]);
        }
        counted(&[ENDPGM], &[]);
    }

    #[test]
    fn memory_is_read_raw_at_the_region_the_launch_blocks_tail_names() {
        let lowered = lower(&[ENDPGM], STEP_LIMIT);
        let hlsl = &lowered.hlsl();
        let at = state::LAUNCH_REGION;
        assert!(hlsl.contains(&format!("static const uint LAUNCH_REGION = {at}u;")));
        let at1 = state::LAUNCH_REGION1;
        assert!(hlsl.contains(&format!("static const uint LAUNCH_REGION1 = {at1}u;")));
        assert!(hlsl.contains("StructuredBuffer<uint> launch : register(t1);"));
        assert!(hlsl.contains(&format!(
            "StructuredBuffer<uint> memory1 : register(t{MEMORY1_REGISTER});"
        )));
        assert!(hlsl.contains("uint2(launch[header], launch[header + 1u])"));
        assert!(hlsl.contains("index < launch[header + 2u]"));
        assert!(hlsl.contains("region_index(LAUNCH_REGION, address)"));
        assert!(hlsl.contains("region_index(LAUNCH_REGION1, address)"));
        let at2 = state::LAUNCH_REGION2;
        assert!(hlsl.contains(&format!("static const uint LAUNCH_REGION2 = {at2}u;")));
        assert!(hlsl.contains(
            "MEMORY_REGIONS > 2u ? region_index(LAUNCH_REGION2, address) : uint2(0u, 0u)"
        ));
        assert!(hlsl.contains("static const uint MEMORY_REGIONS = 2u;"));
        assert!(
            hlsl.contains(
                "first.y != 0u ? memory_load(first.x) : second.y != 0u ? memory1_load(second.x) : memory2_load(third.x)"
            ),
            "no header in t0 or t3, and the first region first"
        );
        // Only a wide compute entry finds a region by its number.
        assert!(!hlsl.contains("region_load"));
        assert!(hlsl.contains("return memory[index];"));
        assert!(hlsl.contains("return memory1[index];"));
        // The draw entries declare the block once, with the prelude.
        let vertex = lower_lane(&[ENDPGM], STEP_LIMIT)
            .vertex(&Launch::default())
            .unwrap();
        assert_eq!(vertex.matches("launch : register(t1)").count(), 1);
    }

    /// Programs whose one-lane lowering [`lower_lane`] must keep: every
    /// lane-body prologue a lane form reaches, a readfirstlane, an
    /// instruction refused whatever the wave holds, and EXEC widened.
    const KEPT_LANE_PROGRAMS: [&[u32]; 10] = [
        // v_mov_b32 v1, 7.
        &[0x7e02_0287, ENDPGM],
        // v_readfirstlane_b32 s2, v0.
        &[0x7e04_0500, ENDPGM],
        // exp pos0 v1, v2, v3, v0 done.
        &[0xf800_08cf, 0x0003_0201, ENDPGM],
        // v_cmp_lt_u32_e32 vcc, 3, v0; v_cmpx_gt_u32_e32 32, v0.
        &[0x7d82_0083, 0x7da8_00a0, ENDPGM],
        // v_add_co_u32 v4, vcc, v0, v2.
        &[0xd70f_6a04, 0x0002_0500, ENDPGM],
        // s_wqm_b64 exec, exec; v_mov_b32 v1, 7.
        &[0xbefe_0a7e, 0x7e02_0287, ENDPGM],
        // s_mov_b64 exec, -1; v_readfirstlane_b32 s2, v0.
        &[0xbefe_04c1, 0x7e04_0500, ENDPGM],
        // buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 offen (refused).
        &[0xe078_1000, 0x8000_0401, ENDPGM],
        // v_interp_mov_f32_e32 v2, p0, attr0.x.
        &[0xc80a_0002, ENDPGM],
        // buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen.
        &[0xe038_1000, 0x8000_0401, ENDPGM],
    ];

    /// FNV-1a of `text`: a digest that does not change with the toolchain.
    pub(crate) fn digest(text: &str) -> u64 {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        text.bytes().fold(OFFSET, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(PRIME)
        })
    }

    /// The text of a lowering that is the program's own: the shader less
    /// its prelude, the helper lanes' constants (§11.2) and the write
    /// places' (compute replay plan C2), which every lowering has and the
    /// prelude reads.
    fn own_text(lowered: &Lowered) -> String {
        let program = lowered
            .program
            .strip_prefix(PRELUDE)
            .expect("the prelude first");
        let head = lowered
            .head
            .lines()
            .filter(|line| !line.contains(" HELPERS_") && !line.contains(" PLACE_"));
        head.map(|line| format!("{line}\n")).collect::<String>() + program
    }

    #[test]
    fn a_lowering_for_one_lane_is_what_it_was() {
        let all: String = KEPT_LANE_PROGRAMS
            .iter()
            .map(|program| own_text(&lower_lane(program, STEP_LIMIT)))
            .collect();
        // Changed only by the head's LAUNCH_REGION1 line (the second
        // memory region's header), then by every state offset after the
        // head's two allocation dwords, then by the typed loads' constants
        // and facts table in the head, then by the typed stores' two lane
        // codes there (compute replay plan S), then by the four tables of
        // the power of two and the logarithm (compute replay plan I), then
        // by a lane load without idxen, which reads record 0 of a descriptor
        // of no raw shape (compute replay plan D), then by the head's
        // LAUNCH_REGION2 line (a compute program's third region's header),
        // then by the function per instruction shape and its tables
        // (docs/shader-draw-form.md §12.4 step 31), whose cases the shape
        // tests put back as they were, then by the launch block's offsets
        // after its images (step 87), by the half rounding's dword (step
        // 85), which moves every state offset after it, by the three
        // constants of the sine and the cosine in the head (step 92), by
        // the output modifier's there (step 97), and by the typed loads'
        // constants and facts table gone from it (step 119); the
        // rest of the programs' own text is as it was.
        assert_eq!(digest(&all), 15_723_591_636_186_637_698, "{all}");
    }

    /// An index in M0 names a VGPR by its place in the state, so a program
    /// with an indexed move has state for every VGPR it is given (§12.4
    /// step 116), and any other only for those it names.
    #[test]
    fn an_indexed_move_places_every_vgpr_a_program_is_given_in_order() {
        use state::M0;
        let given = |vgprs| LaneLaunch {
            vgprs,
            ..LaneLaunch::default()
        };
        let places = |lowered: &Lowered| -> Vec<_> {
            (0..=u8::MAX)
                .filter_map(|reg| Some((reg, lowered.layout.first(Slot::Vgpr(reg))?)))
                .collect()
        };
        // v_mov_b32_e32 v9, v5, which is past the 8 VGPRs given.
        let past = 0x7e12_0305;
        // v_movrels_b32_e32 v6, v2 and v_movreld_b32_e32 v2, v6.
        for indexed in [0x7e0c_8702, 0x7e04_8506] {
            let program = [past, indexed, ENDPGM];
            let lowered = lower_lane_with(&program, STEP_LIMIT, given(8));
            let placed = places(&lowered);
            let first = placed[0].1;
            let mut want: Vec<_> = (0..8).map(|reg| (reg, first + usize::from(reg))).collect();
            want.push((9, first + 8));
            assert_eq!(placed, want, "{indexed:#x}");
            // v2 is the register the index counts from, so v7 is 5 on.
            let hlsl = lowered.hlsl();
            assert!(hlsl.contains(&format!("ld({M0}u) > 5u")), "{hlsl}");
            assert!(hlsl.contains(&format!("min(ld({M0}u), 5u) * HELD")));

            // Given two VGPRs, no index is one of them.
            let none = lower_lane_with(&program, STEP_LIMIT, given(2));
            assert!(!none.hlsl().contains(&format!("min(ld({M0}u)")));
            let refused = none.stops().iter().any(|stop| {
                matches!(stop, Stop::Program(Error::Refused { offset: 1, refusal, .. })
                    if *refusal == anaconda_wave::vector::PAST_THE_VGPRS)
            });
            assert!(refused);
        }
        let plain = lower_lane_with(&[past, ENDPGM], STEP_LIMIT, given(8));
        assert_eq!(places(&plain).len(), 2);
        // Lowered twice too, for its image: image_load v4, v[0:1].
        let loads = [past, 0xf000_1108, 0x0002_0400, ENDPGM];
        let loads = lower_lane_with(&loads, STEP_LIMIT, given(8));
        assert_eq!(places(&loads).len(), 2);
    }

    #[test]
    fn a_pixels_lowering_runs_lane_bodies_on_its_lane_and_refuses_for_helpers() {
        use anaconda_wave::launch::{HELPER_FIRST, HELPER_MASK, HELPER_STORE, LANE_NOT_LAUNCHED};
        let pixel = LaneLaunch {
            pixel_quads: true,
            ..LaneLaunch::default()
        };
        for program in KEPT_LANE_PROGRAMS {
            let lowered = lower_lane_with(program, STEP_LIMIT, pixel);
            let own = own_text(&lowered);
            assert!(!own.contains("uint2 exec = pair(EXEC);"), "{own}");
            assert!(!own.contains("first_lane(pair(EXEC)), HELD"), "{own}");
            assert!(lowered
                .head
                .contains("static const uint HELPERS_LOW = 14u;"));
            assert!(lowered
                .head
                .contains("static const uint HELPERS_HIGH = 0u;"));
        }
        // Every lane body of these reads the launched lanes.
        let bodies = lower_lane_with(KEPT_LANE_PROGRAMS[2], STEP_LIMIT, pixel);
        assert_eq!(
            bodies.hlsl().matches("uint2 exec = lane_exec();").count(),
            1
        );
        for whole in [
            lower(&[ENDPGM], STEP_LIMIT),
            lower_lane(&[ENDPGM], STEP_LIMIT),
        ] {
            assert!(whole.hlsl().contains("static const uint HELPERS_LOW = 0u;"));
            assert!(whole
                .hlsl()
                .contains("static const uint HELPERS_HIGH = 0u;"));
        }

        // The refusals for helpers, after a lane not launched, each where
        // the interpreter gives it; none in a wave with no helpers.
        let reasons = |lowered: &Lowered| -> Vec<(usize, anaconda_wave::Refusal)> {
            let reasons = lowered.stops().iter().filter_map(|stop| match stop {
                Stop::Program(Error::Refused {
                    offset, refusal, ..
                }) => Some((*offset, *refusal)),
                _ => None,
            });
            reasons.collect()
        };
        // s_wqm_b64 exec, exec; v_cmp_lt_u32_e32 vcc, 3, v0;
        // v_readfirstlane_b32 s2, v0; buffer_store_dwordx4 v[4:7], v1,
        // s[0:3], 0 offen.
        let program = [
            0xbefe_0a7e,
            0x7d82_0083,
            0x7e04_0500,
            0xe078_1000,
            0x8000_0401,
            ENDPGM,
        ];
        let quads = lower_lane_with(&program, STEP_LIMIT, pixel);
        // These lanes are given no memory to write: the store stops.
        let read_only = anaconda_wave::store::READ_ONLY;
        assert_eq!(
            reasons(&quads),
            [
                (1, HELPER_MASK),
                (1, LANE_NOT_LAUNCHED),
                (2, HELPER_FIRST),
                (2, LANE_NOT_LAUNCHED),
                (3, read_only),
                (3, LANE_NOT_LAUNCHED),
                (3, HELPER_STORE),
            ]
        );
        assert_eq!(quads.hlsl().matches("if (helpers_active())").count(), 2);
        assert_eq!(
            quads.hlsl().matches("else if (helpers_active())").count(),
            1
        );
        let first = "if (nonzero(pair(EXEC)) && first_lane(pair(EXEC)) >= HELD)";
        assert_eq!(quads.hlsl().matches(first).count(), 1);
        let lane = lower_lane(&program, STEP_LIMIT);
        assert_eq!(
            reasons(&lane),
            [
                (1, LANE_NOT_LAUNCHED),
                (2, LANE_NOT_LAUNCHED),
                (3, read_only),
                (3, LANE_NOT_LAUNCHED),
            ]
        );
        assert!(!lane.hlsl().contains("helpers_active())\n"));
    }

    /// `ds_swizzle_b32 v3, v2 offset:swizzle(QUAD_PERM,1,1,3,3)`.
    pub(crate) const RIGHT_OF_ROW: [u32; 2] = [0xd8d4_80f5, 0x0300_0002];
    /// `ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)`: out of the quad.
    pub(crate) const OUT_OF_QUAD: [u32; 2] = [0xd8d4_401f, 0x0300_0002];
    /// `s_wqm_b64 exec, exec`.
    pub(crate) const WQM: u32 = 0xbefe_0a7e;
    /// `v_cmp_lt_u32_e32 vcc, 3, v0`.
    pub(crate) const COMPARE: u32 = 0x7d82_0083;

    #[test]
    fn a_quads_lowering_holds_its_four_lanes_and_stops_for_no_helper() {
        use anaconda_wave::launch::{CROSSES_UNLAUNCHED, LANE_NOT_LAUNCHED};
        let program = [
            RIGHT_OF_ROW[0],
            RIGHT_OF_ROW[1],
            WQM,
            COMPARE,
            OUT_OF_QUAD[0],
            OUT_OF_QUAD[1],
            ENDPGM,
        ];
        let quad = lower_quad(&program, STEP_LIMIT, container::PIXEL_LAUNCH);
        assert_eq!(quad.layout.lanes(), QUAD_LANES);
        for constant in ["HELD = 4u", "LAUNCHED_LOW = 15u", "HELPERS_LOW = 0u"] {
            let line = format!("static const uint {constant};");
            assert!(quad.head.contains(&line), "{line}");
        }
        assert!(!quad.program.contains("if (helpers_active())"));
        let stops: Vec<_> = quad
            .stops()
            .iter()
            .map(|stop| match stop {
                Stop::Program(Error::Refused {
                    offset, refusal, ..
                }) => (*offset, *refusal),
                other => panic!("{other}"),
            })
            .collect();
        // The last is the pixel entry's own, of no instruction.
        assert_eq!(
            stops,
            [
                (0, LANE_NOT_LAUNCHED),
                (3, LANE_NOT_LAUNCHED),
                (4, CROSSES_UNLAUNCHED),
                (0, QUAD_NOT_READ),
            ]
        );
        assert_eq!(quad.stops_by_name()[NO_QUAD], 1);
    }

    #[test]
    fn blocks_are_indented_by_their_braces() {
        assert_eq!(
            indented("a\n{\nb { c }\n{\nd\n}\n}\ne\n"),
            "a\n{\n    b { c }\n    {\n        d\n    }\n}\ne\n"
        );
    }
}
