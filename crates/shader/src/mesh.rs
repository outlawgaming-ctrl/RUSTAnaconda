//! The two entries a mesh shader is drawn with (docs/shader-draw-form.md
//! §12.3): its waves run in a compute entry made from the wave-form
//! lowering ([`Lowered::mesh_waves`]), and a fixed vertex entry
//! ([`assembly`]) draws what each group's two waves left in the `waves`
//! buffer, by the rules of `anaconda_wave::mesh::assemble`.

use crate::draw::{exports, stage_fields, FIRST_REASON_SLOT, STEP_LIMIT_SLOT};
use crate::emit::{region_buffer, Emitter};
use crate::state::{
    launch_region, ExportFlags, ExportSlot, Slot, Status, ALLOC, ALLOC_SENT, LAUNCH_FIRST_GROUP,
    SLOTS, STATUS,
};
use crate::{
    draw_stop_names, indented, lowered, region_header, DrawError, Lowered, Stop, COMPUTE_REGIONS,
    COMPUTE_STOPS, IMAGES_READ, IMAGE_REGISTER, MEMORY1_REGISTER, PARAMETERS_OUT, VERTEX_STOPS,
    WRITABLE_MEMORY_REGISTER,
};
use anaconda_rdna::{EXP_PARAM_FIRST, EXP_POS_FIRST, EXP_PRIM};
use anaconda_wave::access::DWORD_BITS;
use anaconda_wave::export::{Kind, FIELDS, INACTIVE, SOURCES};
use anaconda_wave::mesh::{
    ALLOC_NOT_FIRST, ALLOC_PRIMITIVES_SHIFT, ALLOC_VERTICES_MASK, CORNER_BITS, CORNER_SHIFTS,
    COUNTS, GROUP_THREADS, GROUP_WAVES, LAUNCH_EXEC, MAX_PRIMITIVES, MAX_VERTICES, NO_ALLOC,
    NULL_PRIMITIVE, PRIM_FIELDS, PRIM_NOT_EXPORTED, THREAD_VGPR, UNSEEN_PRIMITIVE_BITS,
    VERTEX_NOT_EXPORTED, WAVE_BITS, WAVE_SGPR, WAVE_SHIFT,
};
use anaconda_wave::{Refusal, LANES, VGPRS};
use std::fmt::Write;

/// The SRV register of the assembly entry's `waves`: the compute entry's
/// `waves` (u0), read as a resource. t0, t1 and t3 are the draw's
/// (`memory`, `launch` and `memory1`).
pub const WAVES_REGISTER: u8 = 4;
/// The SRV register of each region's buffer of a mesh shader's waves
/// ([`lower_mesh`]) and of a wide vertex or pixel entry
/// ([`LaneLaunch::wide`](crate::LaneLaunch::wide)), in region order:
/// `memory` and `memory1` where every entry has them, then `memory2` and
/// on after the last register an image may take ([`IMAGES_READ`] from
/// [`IMAGE_REGISTER`]).
pub const READ_MEMORY_REGISTERS: [u8; COMPUTE_REGIONS] = {
    let after = IMAGE_REGISTER + IMAGES_READ as u8;
    [
        0,
        MEMORY1_REGISTER,
        after,
        after + 1,
        after + 2,
        after + 3,
        after + 4,
        after + 5,
    ]
};

/// The UAV register of the region a wide vertex entry may write
/// ([`LaneLaunch::stores`](crate::LaneLaunch::stores)): after its
/// [`VERTEX_STOPS`], as a compute entry's first region.
pub const WRITTEN_REGISTER: u8 = WRITABLE_MEMORY_REGISTER;

/// Host vertices of a primitive: its corners.
const CORNERS: usize = 3;
/// Host vertices the assembly entry is drawn with for each group: three
/// for each primitive a group may ask for. A draw of
/// `DrawInstanced(GROUP_VERTICES, groups)` draws every group of a pass.
pub const GROUP_VERTICES: usize = CORNERS * MAX_PRIMITIVES as usize;

/// The position of a vertex the assembly entry drops: a quiet NaN, which
/// drops every primitive it is in, as a vertex entry's stopped lane does.
const DROPPED: u32 = 0x7fc0_0000;
/// The enable bits of an export with every source enabled.
const ALL_ENABLED: u32 = (1 << SOURCES) - 1;
/// What the assembly entry's refusal functions give where there is none.
const STOP_NONE: u32 = u32::MAX;

/// The slots of the assembly entry's `stops` buffer after the program's
/// stop reasons, in order, with their names in its HLSL: a wave the
/// compute entry did not run (its status still [`Stop::NotRun`]), then
/// each rule of `anaconda_wave::mesh::assemble` and the export meanings
/// it reads, by the refusal it gives.
const GROUP_STOPS: [(&str, GroupStop); 9] = [
    ("STOP_NOT_RUN", GroupStop::NotRun),
    ("STOP_NO_ALLOC", GroupStop::Refused(NO_ALLOC)),
    ("STOP_ALLOC_NOT_FIRST", GroupStop::Refused(ALLOC_NOT_FIRST)),
    ("STOP_COUNTS", GroupStop::Refused(COUNTS)),
    ("STOP_FIELDS", GroupStop::Refused(FIELDS)),
    (
        "STOP_PRIM_NOT_EXPORTED",
        GroupStop::Refused(PRIM_NOT_EXPORTED),
    ),
    ("STOP_PRIM_FIELDS", GroupStop::Refused(PRIM_FIELDS)),
    (
        "STOP_VERTEX_NOT_EXPORTED",
        GroupStop::Refused(VERTEX_NOT_EXPORTED),
    ),
    ("STOP_INACTIVE", GroupStop::Refused(INACTIVE)),
];

/// Why the assembly entry drew nothing of a group whose waves both ran
/// to the end, or did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupStop {
    /// The compute entry did not run one of the group's waves.
    NotRun,
    /// What `anaconda_wave::mesh::assemble` refuses the group for.
    Refused(Refusal),
}

impl GroupStop {
    /// What the slot is called in the stop names.
    fn name(self) -> String {
        match self {
            GroupStop::NotRun => Stop::NotRun.to_string(),
            GroupStop::Refused(refusal) => refusal.to_string(),
        }
    }
}

/// Dwords of the assembly entry's `stops` buffer for a program of
/// `reasons` stop reasons: a vertex entry's, then one for each way a
/// group is refused.
pub(crate) fn stop_slots(reasons: usize) -> usize {
    crate::draw::stop_slots(reasons) + GROUP_STOPS.len()
}

/// What each slot of the assembly entry's `stops` buffer counts, in slot
/// order, for a program whose stop table is `stops`: a vertex entry's
/// ([`draw_stop_names`]), then a wave the compute entry did not run, then
/// each refusal of a group, as it prints.
pub fn mesh_stop_names(stops: &[Stop]) -> Vec<String> {
    let mut names = draw_stop_names(stops);
    names.extend(GROUP_STOPS.iter().map(|(_, stop)| stop.name()));
    debug_assert_eq!(names.len(), stop_slots(stops.len()));
    names
}

/// As [`lower`](crate::lower), for the waves of a mesh shader, which are
/// given [`COMPUTE_REGIONS`] memory regions to read, each at its register
/// ([`READ_MEMORY_REGISTERS`]), at once and not once a draw wants them as
/// a compute program's are ([`lower_compute_wide`](crate::lower_compute_wide)):
/// no mesh draw seen fits in fewer than three (docs/shader-draw-form.md
/// §12.4 step 86). It agrees with [`lower`](crate::lower)'s on everything
/// but how it reads memory: the stops, the layout and the assembly entry.
///
/// Its cases share functions however small the program
/// (`Emitter::wide`): with a function for each instruction, one under
/// [`COMPUTE_SHARE_LEAST_BYTES`](crate::COMPUTE_SHARE_LEAST_BYTES) passes
/// the size a driver slows from.
pub fn lower_mesh(program: &[u32], step_limit: u32) -> Lowered {
    lower_mesh_given(program, VGPRS, false, step_limit)
}

/// As [`lower_mesh`], for a program given `vgprs` VGPRs
/// (`Wave64::vgpr_count`), which reads the commits draws' stops named where
/// it `learns` ([`LaneLaunch::learns`](crate::LaneLaunch::learns)).
pub fn lower_mesh_given(program: &[u32], vgprs: usize, learns: bool, step_limit: u32) -> Lowered {
    let mut emitter = Emitter::new(program, LANES).wide(true);
    emitter.vgprs = vgprs;
    emitter.learns = learns;
    lowered(emitter, step_limit)
}

/// The declarations of the `regions` memory regions a wide read-only entry
/// reads ([`READ_MEMORY_REGISTERS`]), before the program: their dword
/// readers, as [`READ_MEMORY`](crate::READ_MEMORY)'s, where the launch
/// block says how many answer a 32-bit address
/// ([`Layout::wide_launch`](crate::Layout::wide_launch)).
pub(crate) fn read_memory(regions: usize) -> String {
    let mut text = format!(
        "
// The memory regions a wave is given.
static const uint MEMORY_REGIONS = {regions}u;
// Where the launch block holds how many of them answer a 32-bit address.
static const uint LAUNCH_LOW_REGIONS = {}u;
",
        launch_region(regions)
    );
    for (n, register) in READ_MEMORY_REGISTERS.iter().enumerate().take(regions) {
        let buffer = region_buffer(n);
        let _ = write!(
            text,
            "StructuredBuffer<uint> {buffer} : register(t{register});

uint {buffer}_load(uint index)
{{
return {buffer}[index];
}}
"
        );
    }
    text
}

/// The declaration of the region a storing vertex entry may write
/// ([`LaneLaunch::stores`](crate::LaneLaunch::stores)), after
/// [`read_memory`] of the `regions` it reads: the buffer `stores_to` over that
/// region's memory, where the launch block says which region it is
/// ([`give_written`](crate::give_written)), and `memory_store`, which writes
/// a dword of it.
pub(crate) fn stored_memory(regions: usize) -> String {
    format!(
        "
// Where the launch block holds the region the program may write, as its
// number and 1 more, or 0 for none.
static const uint LAUNCH_WRITTEN_REGION = {}u;
// That region's dwords, raw, written in place, and read in place of the
// region's own buffer: a wave reads what it stored.
RWByteAddressBuffer stores_to : register(u{WRITTEN_REGISTER});

// Writes `value` to the dword at `place` (mem_place's form); nothing where
// it names no region.
void memory_store(uint2 place, uint value)
{{
if (place.y == PLACE_FIRST)
{{
stores_to.Store(place.x * DWORD_BYTES, value);
}}
}}
",
        launch_region(regions) + 1
    )
}

/// The steps of a wide read-only entry's `mem_dword` (regions_read.hlsl)
/// that try each of `regions` regions, the last first. With `stores`, a
/// storing entry's `mem_found` (regions_stored.hlsl).
pub(crate) fn try_regions(regions: usize, stores: bool) -> String {
    let step = |n| {
        let (header, buffer) = (region_header(n), region_buffer(n));
        let took = match stores {
            false => format!(
                "value = at.y != 0u ? {buffer}_load(at.x) : value;
given |= at.y;"
            ),
            true => format!(
                "found = at.y != 0u ? uint3({buffer}_load(at.x), at.x, {}u) : found;",
                n + 1
            ),
        };
        format!(
            "at = region_index({header}, address);
at = {n}u < answering ? at : uint2(0u, 0u);
{took}"
        )
    };
    (0..regions).rev().map(step).collect::<Vec<_>>().join("\n")
}

impl Lowered {
    /// The compute entry of a mesh shader's waves (docs/shader-draw-form.md
    /// §12.3), from a program lowered for them ([`lower_mesh`]; one
    /// lowered by [`lower`](crate::lower) reads two regions of the same
    /// launch block):
    /// HLSL for [`PROFILE`](crate::PROFILE), entry point
    /// [`ENTRY`](crate::ENTRY), with the bindings of [`Lowered::hlsl`].
    /// Thread `x` of a pass runs wave `x % 2` of group `first + x / 2`,
    /// `first` the pass's first group at the launch block's
    /// [`wide_launch`](crate::Layout::wide_launch) tail. It starts the
    /// wave's state from the block's scalar head, every other dword zero,
    /// launches it as `anaconda_wave::mesh::launch` does (EXEC every lane,
    /// its place in the group in `s3`, each lane's thread number in `v5`)
    /// and runs it; the state, exports and allocation request included,
    /// stays in `waves` for [`assembly`].
    ///
    /// For a program that learns ([`Lowered::learns`]) it also binds
    /// [`assembly`]'s `stops` buffer, at UAV register
    /// [`COMPUTE_STOPS`](crate::COMPUTE_STOPS): a wave that stops reports the
    /// address it was not given in the
    /// [`miss_dwords`](Lowered::miss_dwords) after its slots, where the
    /// assembly entry counts the stop.
    pub fn mesh_waves(&self) -> Result<String, DrawError> {
        whole_waves(self)?;
        let wave_field = ((1u32 << WAVE_BITS) - 1) << WAVE_SHIFT;
        let mut text = self.head.clone();
        for (name, value) in [
            ("LAUNCH_DWORDS", SLOTS as u32),
            ("LAUNCH_FIRST_GROUP", LAUNCH_FIRST_GROUP as u32),
            ("GROUP_WAVES", GROUP_WAVES as u32),
            ("GROUP_THREADS", GROUP_THREADS as u32),
            ("WAVE_SGPR", WAVE_SGPR as u32),
            ("WAVE_SHIFT", WAVE_SHIFT),
            ("WAVE_FIELD", wave_field),
            ("LAUNCH_EXEC_LOW", LAUNCH_EXEC as u32),
            ("LAUNCH_EXEC_HIGH", (LAUNCH_EXEC >> DWORD_BITS) as u32),
        ] {
            let _ = writeln!(text, "static const uint {name} = {value}u;");
        }
        if self.learns() {
            let _ = writeln!(
                text,
                "RWStructuredBuffer<uint> stops : register(u{COMPUTE_STOPS});"
            );
        }
        text += crate::COMPUTE_STATE;
        text += &self.memory_state();
        text += &self.program;
        text += &self.report_miss(stop_slots(self.stops().len()));
        text += "
[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
wave_base = wave.x * WAVE_DWORDS;
// Two loops: both arms of a ?: are read, and the launch block ends at
// LAUNCH_DWORDS.
for (uint i = 0u; i < LAUNCH_DWORDS; i++)
{
st(i, launch[i]);
}
for (uint j = LAUNCH_DWORDS; j < WAVE_DWORDS; j++)
{
st(j, 0u);
}
uint group = launch[LAUNCH_FIRST_GROUP] + wave.x / GROUP_WAVES;
uint in_group = wave.x % GROUP_WAVES;
st(EXEC, LAUNCH_EXEC_LOW);
st(EXEC + 1u, LAUNCH_EXEC_HIGH);
st(WAVE_SGPR, (ld(WAVE_SGPR) & ~WAVE_FIELD) | in_group << WAVE_SHIFT);
";
        // Only a VGPR the program names has state.
        if let Some(first) = self.layout.first(Slot::Vgpr(THREAD_VGPR)) {
            let _ = write!(
                text,
                "uint thread = group * GROUP_THREADS + in_group * LANES;
for (uint lane = 0u; lane < LANES; lane++)
{{
st({first}u + lane, thread + lane);
}}
"
            );
        }
        text += match self.learns() {
            false => "run();\n}\n",
            true => "run();\nreport_miss();\n}\n",
        };
        Ok(indented(&text))
    }
}

/// Refuses a program not lowered for whole waves: a mesh group's waves
/// are launched with every lane. A program lowered with writable memory
/// ([`lower_compute`](crate::lower_compute)) is refused too: a mesh
/// wave's memory is read-only, so its stores stop by name.
fn whole_waves(lowered: &Lowered) -> Result<(), DrawError> {
    if lowered.writable {
        return Err(DrawError::Writable);
    }
    match lowered.layout.lanes() {
        LANES => Ok(()),
        lanes => Err(DrawError::NotWholeWave(lanes)),
    }
}

/// The assembly entry of a mesh shader lowered for whole waves
/// (docs/shader-draw-form.md §12.3): HLSL for
/// [`VERTEX_PROFILE`](crate::VERTEX_PROFILE), entry point
/// [`ENTRY`](crate::ENTRY), drawn `DrawInstanced(GROUP_VERTICES, groups)`
/// after [`Lowered::mesh_waves`] ran the pass. Host vertex `3p + c` of
/// instance `g` is corner `c` of primitive `p` of the pass's group `g`.
///
/// Its bindings are `StructuredBuffer<uint> waves` at
/// [`WAVES_REGISTER`], the compute entry's states, and
/// `RWStructuredBuffer<uint> stops` at UAV register
/// [`VERTEX_STOPS`](crate::VERTEX_STOPS), of
/// [`mesh_stop_names`]`(lowered.stops()).len()` zeroed dwords. It hands on
/// what [`Lowered::vertex`] would: `pos0` as `SV_Position` and each
/// parameter `n` the program exports ([`Lowered::handed_on`]) as
/// `nointerpolation uint4` `PARAMn`, zero where the vertex's wave did not
/// export it, so the geometry and pixel entries link as they do after a
/// vertex entry.
///
/// It reads a group as `anaconda_wave::mesh::assemble` does, rule for
/// rule and in its order. A primitive past the group's count, or a null
/// one, is dropped (a NaN position) and not counted. A group whose waves
/// did not both run to the end is dropped and counted by the first
/// stopped wave's status, as a vertex entry counts a stopped lane; one
/// `assemble` refuses is dropped and counted by the refusal
/// ([`mesh_stop_names`]).
pub fn assembly(lowered: &Lowered) -> Result<String, DrawError> {
    whole_waves(lowered)?;
    let mut parameters = exports(lowered, Kind::Parameter);
    // Refused in `assemble`'s order: by target, not by layout.
    parameters.sort_unstable();
    if parameters.len() > PARAMETERS_OUT {
        return Err(DrawError::TooManyParameters(parameters.len()));
    }
    let layout = &lowered.layout;
    let prim = layout.first(Slot::Export(EXP_PRIM));
    let pos0 = layout.first(Slot::Export(EXP_POS_FIRST));
    // What `assemble` refuses as FIELDS whenever either wave made it.
    let unmeant: Vec<usize> = layout
        .placed()
        .filter_map(|(slot, first)| match slot {
            Slot::Export(target) => match Kind::of(target) {
                Some(Kind::Primitive | Kind::Parameter) => None,
                Some(Kind::Position) if target == EXP_POS_FIRST => None,
                _ => Some(first),
            },
            _ => None,
        })
        .collect();

    let reasons = lowered.stops().len();
    let mut text = String::new();
    let corner_mask = (1u32 << CORNER_BITS) - 1;
    let constants = [
        ("WAVE_DWORDS", layout.wave_dwords() as u32),
        ("LANES", LANES as u32),
        ("DWORD_BITS", DWORD_BITS),
        ("GROUP_WAVES", GROUP_WAVES as u32),
        ("CORNERS", CORNERS as u32),
        ("STATUS", STATUS as u32),
        ("ENDED", Status::ENDED),
        ("STEP_LIMITED", Status::STEP_LIMIT),
        ("REASONS", reasons as u32),
        ("ALLOC_SENT", ALLOC_SENT as u32),
        ("ALLOC", ALLOC as u32),
        ("ALLOC_PRIMITIVES_SHIFT", ALLOC_PRIMITIVES_SHIFT),
        ("ALLOC_VERTICES_MASK", ALLOC_VERTICES_MASK),
        ("MAX_VERTICES", MAX_VERTICES),
        ("MAX_PRIMITIVES", MAX_PRIMITIVES),
        ("NULL_PRIMITIVE", NULL_PRIMITIVE),
        ("UNSEEN_PRIMITIVE_BITS", UNSEEN_PRIMITIVE_BITS),
        ("CORNER_MASK", corner_mask),
        ("EXPORT_WRITTEN", ExportFlags::WRITTEN),
        ("EXPORT_ENABLE_SHIFT", ExportFlags::ENABLE_SHIFT),
        ("EXPORT_COMPR", ExportFlags::COMPR),
        ("EXPORT_LANES_AT", ExportSlot::LANES_AT as u32),
        ("EXPORT_VALUES_AT", ExportSlot::VALUES_AT as u32),
        ("ALL_ENABLED", ALL_ENABLED),
        ("DROPPED", DROPPED),
        ("STOP_NONE", STOP_NONE),
        ("STOP_STEP_LIMIT", STEP_LIMIT_SLOT as u32),
        ("STOP_FIRST_REASON", FIRST_REASON_SLOT as u32),
    ];
    for (name, value) in constants {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    let first_group_stop = crate::draw::stop_slots(reasons);
    for (slot, (name, _)) in (first_group_stop..).zip(GROUP_STOPS) {
        let _ = writeln!(text, "static const uint {name} = {slot}u;");
    }
    let shifts: Vec<String> = CORNER_SHIFTS.iter().map(|s| format!("{s}u")).collect();
    let _ = write!(
        text,
        "static const uint CORNER_SHIFTS[CORNERS] = {{ {} }};

StructuredBuffer<uint> waves : register(t{WAVES_REGISTER});
RWStructuredBuffer<uint> stops : register(u{VERTEX_STOPS});

struct Vertex
{{
{}}};
",
        shifts.join(", "),
        stage_fields(&lowered.handed_on())
    );
    text += ASSEMBLY_HELPERS;

    text += "
// Primitive p's export dword, in value: false where its thread was not
// active at its wave's exp prim, or its wave made none.
bool primitive(uint group, uint p, out uint value)
{
";
    match prim {
        Some(at) => {
            let _ = write!(
                text,
                "uint base = wave_at(group, p / LANES);
uint lane = p % LANES;
value = source(base, {at}u, 0u, lane);
return active(base, {at}u, lane);
"
            );
        }
        None => text += "value = 0u;\nreturn false;\n",
    }
    text += "}

// Why vertex v has no meaning as assemble reads it, or STOP_NONE: its
// pos0, then each parameter its wave exported.
uint vertex_refusal(uint group, uint v)
{
";
    match pos0 {
        Some(at) => {
            let _ = write!(
                text,
                "uint base = wave_at(group, v / LANES);
uint lane = v % LANES;
if (!active(base, {at}u, lane))
{{
return STOP_VERTEX_NOT_EXPORTED;
}}
if (compressed(base, {at}u) || enabled(base, {at}u) != ALL_ENABLED)
{{
return STOP_FIELDS;
}}
"
            );
            for (_, at) in &parameters {
                let _ = write!(
                    text,
                    "if (written(base, {at}u))
{{
if (!active(base, {at}u, lane))
{{
return STOP_INACTIVE;
}}
if (compressed(base, {at}u))
{{
return STOP_FIELDS;
}}
}}
"
                );
            }
            text += "return STOP_NONE;\n";
        }
        None => text += "return STOP_VERTEX_NOT_EXPORTED;\n",
    }
    text += "}

// Why the group's waves hand on no meshlet as assemble reads them, in
// its order, or STOP_NONE.
uint group_refusal(uint group)
{
uint first = wave_at(group, 0u);
uint second = wave_at(group, 1u);
if (waves[second + ALLOC_SENT] != 0u)
{
return STOP_ALLOC_NOT_FIRST;
}
if (waves[first + ALLOC_SENT] == 0u)
{
return STOP_NO_ALLOC;
}
uint request = waves[first + ALLOC];
uint vertices = request & ALLOC_VERTICES_MASK;
uint primitives = request >> ALLOC_PRIMITIVES_SHIFT;
if (vertices > MAX_VERTICES || primitives > MAX_PRIMITIVES)
{
return STOP_COUNTS;
}
";
    for at in &unmeant {
        let _ = write!(
            text,
            "if (written(first, {at}u) || written(second, {at}u))\n{{\nreturn STOP_FIELDS;\n}}\n"
        );
    }
    text += GROUP_PRIMITIVES;
    text += "
Vertex main(uint vertex : SV_VertexID, uint group : SV_InstanceID)
{
Vertex result;
";
    for (target, _) in &parameters {
        let n = target - EXP_PARAM_FIRST;
        let _ = writeln!(text, "result.param{n} = uint4(0u, 0u, 0u, 0u);");
    }
    text += "uint4 position = uint4(DROPPED, DROPPED, DROPPED, DROPPED);
uint first = wave_at(group, 0u);
uint second = wave_at(group, 1u);
uint stop = STOP_NONE;
if (waves[first + STATUS] != ENDED)
{
stop = status_slot(waves[first + STATUS]);
}
else if (waves[second + STATUS] != ENDED)
{
stop = status_slot(waves[second + STATUS]);
}
else
{
stop = group_refusal(group);
}
uint p = vertex / CORNERS;
uint value = NULL_PRIMITIVE;
if (stop != STOP_NONE)
{
InterlockedAdd(stops[stop], 1u);
}
else if (p < (waves[first + ALLOC] >> ALLOC_PRIMITIVES_SHIFT))
{
// Below the count the primitive was exported: group_refusal says so.
primitive(group, p, value);
}
// A null primitive's corners are any bits: zero them, so a flattened
// branch below reads inside the group.
if ((value & NULL_PRIMITIVE) != 0u)
{
value = NULL_PRIMITIVE;
}
if ((value & NULL_PRIMITIVE) == 0u)
{
";
    // Without pos0 every group with a triangle is refused above.
    if let Some(at) = pos0 {
        let _ = writeln!(
            text,
            "uint v = corner(value, vertex % CORNERS);
uint base = wave_at(group, v / LANES);
uint lane = v % LANES;
position = uint4(source(base, {at}u, 0u, lane), source(base, {at}u, 1u, lane), source(base, {at}u, 2u, lane), source(base, {at}u, 3u, lane));"
        );
        for (target, at) in &parameters {
            let n = target - EXP_PARAM_FIRST;
            let _ = writeln!(
                text,
                "if (written(base, {at}u))\n{{\nresult.param{n} = sources(base, {at}u, lane);\n}}"
            );
        }
    }
    text += "}\nresult.position = asfloat(position);\nreturn result;\n}\n";
    Ok(indented(&text))
}

/// The assembly entry's reading of the `waves` buffer: a wave's place, an
/// export slot's fields and dwords, and a stopped wave's slot.
const ASSEMBLY_HELPERS: &str = "
// The first dword of wave `wave` of the pass's group `group`.
uint wave_at(uint group, uint wave)
{
return (group * GROUP_WAVES + wave) * WAVE_DWORDS;
}

bool written(uint base, uint first)
{
return (waves[base + first] & EXPORT_WRITTEN) != 0u;
}

uint enabled(uint base, uint first)
{
return waves[base + first] >> EXPORT_ENABLE_SHIFT & ALL_ENABLED;
}

bool compressed(uint base, uint first)
{
return (waves[base + first] & EXPORT_COMPR) != 0u;
}

// Whether the export at first was made with lane active.
bool active(uint base, uint first, uint lane)
{
uint lanes = waves[base + first + EXPORT_LANES_AT + lane / DWORD_BITS];
return written(base, first) && (lanes >> (lane % DWORD_BITS) & 1u) != 0u;
}

uint source(uint base, uint first, uint index, uint lane)
{
return waves[base + first + EXPORT_VALUES_AT + index * LANES + lane];
}

// The lane's dwords of the export at first, zero where a source is not
// enabled.
uint4 sources(uint base, uint first, uint lane)
{
uint enable = enabled(base, first);
uint4 on = uint4(enable & 1u, enable >> 1 & 1u, enable >> 2 & 1u, enable >> 3 & 1u);
return uint4(source(base, first, 0u, lane), source(base, first, 1u, lane), source(base, first, 2u, lane), source(base, first, 3u, lane)) * on;
}

uint corner(uint value, uint c)
{
// Constant shifts, chosen after: a shift by a looked-up count read a
// wrong bit on WARP before (docs/shader-draw-form.md §12.4 step 5).
uint3 corners = uint3(value >> CORNER_SHIFTS[0], value >> CORNER_SHIFTS[1], value >> CORNER_SHIFTS[2]) & CORNER_MASK;
return c == 0u ? corners.x : (c == 1u ? corners.y : corners.z);
}

// The slot that counts a group one of whose waves ended with status, not
// ENDED: the step limit, a reason of the program's, or a wave the compute
// entry did not run (any status that is none of the program's).
uint status_slot(uint status)
{
if (status == STEP_LIMITED)
{
return STOP_STEP_LIMIT;
}
if (status > REASONS)
{
return STOP_NOT_RUN;
}
return STOP_FIRST_REASON + status - 1u;
}
";

/// The end of `group_refusal`: each primitive below the count, then each
/// vertex a triangle names, as `assemble` reads them.
const GROUP_PRIMITIVES: &str = "[loop] for (uint p = 0u; p < primitives; p++)
{
uint value;
if (!primitive(group, p, value))
{
return STOP_PRIM_NOT_EXPORTED;
}
if ((value & NULL_PRIMITIVE) == 0u)
{
if ((value & UNSEEN_PRIMITIVE_BITS) != 0u)
{
return STOP_PRIM_FIELDS;
}
for (uint c = 0u; c < CORNERS; c++)
{
if (corner(value, c) >= vertices)
{
return STOP_VERTEX_NOT_EXPORTED;
}
}
}
}
[loop] for (uint q = 0u; q < primitives; q++)
{
uint named;
primitive(group, q, named);
if ((named & NULL_PRIMITIVE) == 0u)
{
for (uint k = 0u; k < CORNERS; k++)
{
uint why = vertex_refusal(group, corner(named, k));
if (why != STOP_NONE)
{
return why;
}
}
}
}
return STOP_NONE;
}
";

#[cfg(test)]
mod tests;
