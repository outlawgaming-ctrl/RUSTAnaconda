//! The typed command list and the list methods it serves
//! (docs/shader-draw-form.md §9.5, §9.9 step 5).
//!
//! A method is served only when a run settled its signature and run 63,
//! run 68, run 69, run 78, run 83, run 88 or run 108 read its call site (§9.2):
//! slots 12, 13, 14, 20, 21, 22, 23, 25, 32, 33, 34, 35, 36, 39, 40, 44, 47, 48, 50, 52
//! and 71, and slot 146, whose record shape at the call site run 88 read (run 86
//! logged its records; its buffer group and layout 0x1f stay refused and
//! counted until a later PR), and slot 61's one-command indirect dispatch
//! or draw, whose shapes runs 182 and 334 logged, and slot 26's barrier on
//! every resource, whose call sites were read for §12.4 step 71, and slots
//! 28, 29 and 30's queries, whose calls run 334 logged (§12.4 step 126), and
//! slots 85 and 86's copies into a texture, whose calls it logged too (step
//! 128). Each handler checks every argument and records one [`Command`], or
//! nothing where no replay would read one; payloads passed by pointer are
//! copied through [`title_bytes`] at call time. A failed check,
//! or recording off (`ANACONDA_DRAW_REPLAY`, through
//! [`GpuMemory::replays_lists`](anaconda_memory::GpuMemory::replays_lists)),
//! goes to `unserved` as before: counted, `E_NOTIMPL`. Every call marks the
//! trace either way, so its counts stay whole. An unserved call, a served
//! slot's failed check included, also marks the list's recording, and
//! replay refuses every draw, clear, dispatch and texture copy after it (§9.9
//! step 11);
//! an unserved query call marks nothing, as the draws are right without it.
//!
//! Slot 12's and slot 13's draws and slot 14's dispatches are recorded as
//! work. The
//! queue's execute (the `queue` module) hands the recording to the
//! replayer and counts what it refuses as `Hatch::DrawDropped`; work in a
//! recording that is reset before any execute took it is counted at the
//! reset, so each recorded draw or dispatch that is not made is counted
//! once. Slot 71's value writes are the queue's to make at the execute;
//! writes in a recording reset before any execute took it are counted
//! `Hatch::GraphicsNotServed` at the reset. Slot 146's barrier records are
//! replayed in order; each one the host does not apply counts
//! `Hatch::BarrierNotApplied` at the execute, and each in a recording reset
//! before any execute took it, at the reset. So does each result of a
//! resolve no execute took, as `Hatch::QueryResultUnknown`, and each texture
//! copy, as `Hatch::CopySkipped`.
//! The first draws of each pipeline description are dumped with the state
//! bound before them (§9.9 step 6, [`recorded::dump`]).

use super::view::host_resource;
use super::COPY_BUFFER_REGION;
use super::{
    descriptor_bytes, increment, is_kind, trace, unserved, Heap, Object, Pipeline, RootSignature,
    CLEAR_DEPTH_STENCIL_VIEW, CLEAR_RENDER_TARGET_VIEW, DISPATCH, DRAW_INDEXED_INSTANCED,
    DRAW_INSTANCED, HEAP_KIND, IA_SET_INDEX_BUFFER, IA_SET_PRIMITIVE_TOPOLOGY,
    IA_SET_VERTEX_BUFFERS, LIST_KIND, OM_SET_BLEND_FACTOR, OM_SET_RENDER_TARGETS, PIPELINE_KIND,
    RESOURCE_KIND, ROOT_SIGNATURE_KIND, RS_SET_SCISSOR_RECTS, RS_SET_VIEWPORTS,
    SET_COMPUTE_ROOT_32BIT_CONSTANTS, SET_COMPUTE_ROOT_DESCRIPTOR_TABLE,
    SET_COMPUTE_ROOT_SIGNATURE, SET_DESCRIPTOR_HEAPS, SET_GRAPHICS_ROOT_32BIT_CONSTANTS,
    SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE, SET_GRAPHICS_ROOT_SIGNATURE, SET_GRAPHICS_ROOT_VIEW,
    SET_PIPELINE_STATE, S_OK, WAIT_MEMORY, WRITE_TIMESTAMP, WRITE_VALUE,
};
use super::{CommandSignature, COMMAND_SIGNATURE_KIND, DISPATCH_MESH, EXECUTE_INDIRECT};
use super::{QueryHeap, BEGIN_QUERY, END_QUERY, QUERY_HEAP_KIND, RESOLVE_QUERY_DATA};
use super::{WrittenBy, BARRIER, COPY_RESOURCE, COPY_TEXTURE_REGION, RESOURCE_BARRIER};
use super::{
    CLEAR_BRACKET, OM_SET_STENCIL_REF, SET_DEPTH_BOUNDS, SET_PIPELINE_BIT, SET_SAMPLE_MASK,
    SET_STATE_BYTES,
};
use crate::shaders::{title_bytes, title_writable};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::list::barrier::{
    buffer_gpu_written, buffer_resource, unordered_on_all, BarrierGroup, BufferEntry, PartCounts,
    TextureBarrier, BUFFER_BARRIERS_MAX, BUFFER_BARRIER_BYTES, BUFFER_ENTRY_BYTES, BUFFER_GROUP,
    GROUPS_MAX, GROUP_BYTES, RESOURCE_BARRIER_BYTES, TEXTURE_BARRIERS_MAX, TEXTURE_BARRIER_BYTES,
    TEXTURE_GROUP,
};
use anaconda_memory::list::copy::{
    location_resource, Buffer, BufferCopy, Copied, TextureCopy, LOCATION_BYTES,
};
use anaconda_memory::list::dump::Dumps;
use anaconda_memory::list::indirect::Argument;
use anaconda_memory::list::query;
use anaconda_memory::list::resolve::{resource_description, StopsRead};
use anaconda_memory::list::shader_view::Viewed;
use anaconda_memory::list::target::{TargetView, ENTRY_BYTES};
use anaconda_memory::list::view::DESCRIPTOR_BYTES;
use anaconda_memory::list::{
    self as recorded, Command, IndexBuffer, Recording, RenderTargets, Topology, ViewHeap,
    BLEND_FACTOR_BYTES, CLEAR_COLOR_BYTES, CPU_HANDLE_BYTES, DESCRIPTOR_HEAPS_MAX,
    DISPATCH_GROUPS_MAX, INDEX_BUFFER_VIEW_BYTES, MESH_ARGUMENT_BYTES, RECT_BYTES,
    RENDER_TARGETS_MAX, ROOT_CONSTANTS_MAX, ROOT_CONSTANT_BYTES, ROOT_PARAMETERS_MAX,
    STENCIL_REF_MAX, VERTEX_BUFFER_VIEW_BYTES, VERTEX_INPUT_SLOTS, VIEWPORTS_MAX, VIEWPORT_BYTES,
};
use anaconda_memory::list::{u32_at, u64_at};
use anaconda_native::with_run;
use anaconda_pipeline::root_signature::ParameterKind;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// The bytes of one object pointer in an array the title passes.
pub(super) const POINTER_BYTES: usize = 8;
/// The descriptor heap types a list binds
/// (`D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV` and `_SAMPLER`).
const SHADER_HEAP_TYPES: [u32; 2] = [0, 1];
/// `D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE`.
const SHADER_VISIBLE: u32 = 1;

/// A list's recording, and how much of its work an execute counted.
#[derive(Default)]
pub(super) struct Recorded {
    recording: Recording,
    /// The draws and dispatches the recording held when the queue's
    /// execute last took it, since the last reset: what was not made of
    /// them is counted, so the reset counts only the work after them.
    executed: u64,
    /// The value writes (slot 71) the recording held when an execute last
    /// took it, since the last reset: the execute made them.
    executed_writes: u64,
    /// The barrier records (slot 146) the recording held when an execute
    /// last took it, since the last reset: the execute counted them.
    executed_barriers: u64,
    /// The buffer copies (slot 15) the recording held when an execute last
    /// took it, since the last reset: the execute made them.
    executed_copies: u64,
    /// The texture copies (slots 85 and 86) the recording held when an
    /// execute last took it, since the last reset: the execute counted
    /// them.
    executed_texture_copies: u64,
    /// The query results (slot 30) the recording held when an execute last
    /// took it, since the last reset: the execute wrote them.
    executed_results: u64,
    /// The value of the last slot 20 call when lists are recorded, while
    /// it is one slot 20 does not serve: the draws after it are logged
    /// (§9.2 evidence).
    unserved_topology: Option<u32>,
}

impl Recorded {
    /// Notes that an execute took the recording as it is now.
    pub(super) fn mark_executed(&mut self) {
        self.executed = self.recording.work();
        self.executed_writes = self.recording.writes().count() as u64;
        self.executed_barriers = self.recording.barriers();
        self.executed_copies = self.recording.copies().count() as u64;
        self.executed_texture_copies = self.recording.texture_copies() as u64;
        self.executed_results = self.results();
    }

    /// How many query results its resolves name.
    fn results(&self) -> u64 {
        self.recording.resolves().map(|r| u64::from(r.count)).sum()
    }
}

impl Deref for Recorded {
    type Target = Recording;

    fn deref(&self) -> &Recording {
        &self.recording
    }
}

impl DerefMut for Recorded {
    fn deref_mut(&mut self) -> &mut Recording {
        &mut self.recording
    }
}

/// A command list: the object, then its recording. Close keeps the
/// recording; the reset clears it.
#[repr(C)]
pub(super) struct List {
    object: Object,
    recording: Mutex<Recorded>,
}

impl List {
    /// A list around `object`, with nothing recorded.
    pub(super) fn new(object: Object) -> List {
        List {
            object,
            recording: Mutex::default(),
        }
    }

    /// The list's recording, locked.
    pub(super) fn recording(&self) -> MutexGuard<'_, Recorded> {
        self.recording
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Empties the recording for the list's reset and returns the draws
    /// and dispatches it held that no execute took.
    pub(super) fn reset(&self) -> u64 {
        self.reset_dropped().work
    }

    /// Empties the recording for the list's reset and returns what it held
    /// that no execute took.
    fn reset_dropped(&self) -> Dropped {
        let mut recorded = self.recording();
        let writes = recorded.writes().count() as u64;
        let copies = recorded.copies().count() as u64;
        let texture_copies = recorded.texture_copies() as u64;
        let dropped = Dropped {
            work: recorded.work().saturating_sub(recorded.executed),
            writes: writes.saturating_sub(recorded.executed_writes),
            barriers: recorded
                .barriers()
                .saturating_sub(recorded.executed_barriers),
            copies: copies.saturating_sub(recorded.executed_copies),
            texture_copies: texture_copies.saturating_sub(recorded.executed_texture_copies),
            results: recorded.results().saturating_sub(recorded.executed_results),
        };
        recorded.clear();
        recorded.executed = 0;
        recorded.executed_writes = 0;
        recorded.executed_barriers = 0;
        recorded.executed_copies = 0;
        recorded.executed_texture_copies = 0;
        recorded.executed_results = 0;
        recorded.unserved_topology = None;
        dropped
    }
}

/// What a list's reset dropped: recorded, and taken by no execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dropped {
    /// Draws and dispatches.
    work: u64,
    /// Value writes (slot 71).
    writes: u64,
    /// Barrier records (slot 146).
    barriers: u64,
    /// Buffer copies (slot 15).
    copies: u64,
    /// Texture copies (slots 85 and 86).
    texture_copies: u64,
    /// Query results (slot 30).
    results: u64,
}

/// Empties the recording of the list `this`, for its reset. Work no
/// execute took is dropped here, and counted when a run is current.
// shortcut: work recorded in a list that is neither executed nor reset
// before the run ends is not counted; count it at the run's end if a run
// shows such lists.
pub(super) fn clear(this: *const List) {
    if with_run(|run| cleared(&run.hatches, this)).is_none() {
        // SAFETY: a list this module made, alive for the process.
        unsafe { &*this }.reset();
    }
}

/// Resets the list `this` and counts in `hatches` the work, the value
/// writes, the barrier records, the copies and the query results no execute
/// took.
pub(super) fn cleared(hatches: &HatchTally, this: *const List) {
    // SAFETY: a list this module made, alive for the process.
    let dropped = unsafe { &*this }.reset_dropped();
    count_dropped(hatches, dropped.work);
    count(hatches, Hatch::GraphicsNotServed, dropped.writes);
    count_unapplied(hatches, dropped.barriers);
    count(hatches, Hatch::BufferCopyOnCpu, dropped.copies);
    count(hatches, Hatch::CopySkipped, dropped.texture_copies);
    count(hatches, Hatch::QueryResultUnknown, dropped.results);
}

/// Marks the recording of the list `this`: method `slot` was called and
/// not recorded, so replay refuses the work after it (§9.9 step 11). A
/// barrier call (slot 146) is also recorded as lost, since its effect on
/// resource states outlasts the list.
pub(super) fn mark(this: *const List, slot: usize) {
    // SAFETY: a list this module made, alive for the process.
    let mut recording = unsafe { &*this }.recording();
    recording.mark(slot);
    if slot == BARRIER {
        recording.push(Command::LostBarrier);
    }
}

/// Switch naming the list slots whose unserved calls leave their list
/// unmarked.
const UNMARKED_SWITCH: &str = "ANACONDA_LIST_UNMARKED";

/// Whether an unserved call at list `slot` leaves its list unmarked
/// ([`UNMARKED_SWITCH`], read once). A switch value that does not parse is
/// logged and lets none pass, so every such call still marks its list.
pub(super) fn unmarked(slot: usize) -> bool {
    static SLOTS: OnceLock<BTreeSet<usize>> = OnceLock::new();
    SLOTS
        .get_or_init(|| {
            let switches = anaconda_switch::Switches::from_env().ok();
            let text = switches.as_ref().and_then(|s| s.text(UNMARKED_SWITCH));
            unmarked_slots(text.unwrap_or("")).unwrap_or_else(|e| {
                eprintln!("[graphics] {e}; every unserved list call marks its list");
                BTreeSet::new()
            })
        })
        .contains(&slot)
}

/// Whether the unserved call at list `slot` of the list `this` recorded
/// the unbind it leaves, so its list is not marked: a pipeline bind does
/// no work and writes no buffer, and with the unbind recorded every later
/// draw is refused `State` and every dispatch as undescribed, both counted.
/// Recording off pushes no unbind, so that call still marks.
pub(super) fn records_its_unset(this: *const List, slot: usize) -> bool {
    // SAFETY: a list this module made, alive for the process.
    slot == SET_PIPELINE_STATE
        && unsafe { &*this }.recording().commands().last() == Some(&Command::NoPipeline)
}

/// The slots `text` lists, comma-separated. Slot [`BARRIER`] is refused:
/// an unserved barrier always puts its resources out of step.
fn unmarked_slots(text: &str) -> Result<BTreeSet<usize>, String> {
    let slots = anaconda_switch::numbers(UNMARKED_SWITCH, text)?;
    if slots.contains(&BARRIER) {
        return Err(format!(
            "{UNMARKED_SWITCH}: slot {BARRIER} (barriers) always marks"
        ));
    }
    Ok(slots)
}

/// Counts `work` draws or dispatches that were recorded and not made.
pub(super) fn count_dropped(hatches: &HatchTally, work: u64) {
    count(hatches, Hatch::DrawDropped, work);
}

/// Counts `records` barrier records that were recorded and not applied.
pub(super) fn count_unapplied(hatches: &HatchTally, records: u64) {
    count(hatches, Hatch::BarrierNotApplied, records);
}

/// Counts `hatch` `n` times in `hatches`.
pub(super) fn count(hatches: &HatchTally, hatch: Hatch, n: u64) {
    for _ in 0..n {
        hatches.add(hatch);
    }
}

/// Counts what the stops of settled lists say (`GpuMemory::finish_work`):
/// each reason reached as `Hatch::ShaderStopped`, each stage at the step
/// limit as `Hatch::GpuStepLimitHit` (docs/shader-draw-form.md §12.4 step
/// 61), each query result they leave not known as
/// `Hatch::QueryResultUnknown` (step 136).
pub(super) fn count_stops(hatches: &HatchTally, stops: StopsRead) {
    count(hatches, Hatch::ShaderStopped, stops.reached);
    count(hatches, Hatch::GpuStepLimitHit, stops.step_limits_hit);
    count(hatches, Hatch::QueryResultUnknown, stops.query_results);
}

/// Whether the run's GPU wants the lists recorded.
pub(super) fn records() -> bool {
    with_run(|r| r.gpu().is_some_and(|gpu| gpu.replays_lists())).unwrap_or(false)
}

/// The eight words a list method is passed after `this`: rcx is `this`,
/// then rdx, r8, r9 and five stack words, as `method` logs them.
type Words = [usize; trace::ARGS];

/// Serves list method `slot` when `on`: records what `command` makes of
/// the recording and marks the trace. Off, or when `command` makes
/// nothing, the call is unserved with all its `words`, so the log shows
/// only what the title passed, and `unserved` marks the recording, so
/// replay refuses the work after it. A `command` that makes nothing leaves
/// the state bound before it, except slot 20's and slot 25's, which push
/// an unset themselves; slot 25's recorded unset leaves the list unmarked
/// ([`records_its_unset`]), as do the query slots, 28 to 30
/// ([`super::QUERY_SLOTS`]).
fn record(
    on: bool,
    this: *const List,
    slot: usize,
    words: Words,
    command: impl FnOnce(&mut Recording) -> Option<Command>,
) -> u32 {
    if on {
        // SAFETY: a list this module made, alive for the process.
        let list = unsafe { &*this };
        let made = {
            let mut recording = list.recording();
            command(&mut recording).map(|c| recording.push(c))
        };
        if made.is_some() {
            trace::mark(LIST_KIND, slot, this as usize, &words);
            return S_OK;
        }
    }
    unserved(LIST_KIND, slot, this as usize, words)
}

/// Whether `id`, a pointer the title passed in memory, names an object of
/// `kind` this module made. It is read through the system first: looking
/// at its vtable would fault on a pointer that is not readable.
pub(super) fn host_object(id: u64, kind: usize) -> bool {
    // A resource's record may be freed (§12.4 step 66): its word is only
    // looked up.
    if kind == RESOURCE_KIND {
        return host_resource(id).is_some();
    }
    title_bytes(id, POINTER_BYTES as u64).is_some() && is_kind(id as *const c_void, kind)
}

/// The `count` elements of `size` bytes the title passes at `at`, when
/// `count` is 1 to `max` and every byte is readable.
pub(super) fn counted(count: u32, max: u32, size: usize, at: u64) -> Option<Vec<u8>> {
    if !(1..=max).contains(&count) {
        return None;
    }
    title_bytes(at, (count as usize * size) as u64)
}

/// An extern handler for list method `slot`, in the shape of `method`:
/// `this`, then every word, handed to `serve` with whether lists are
/// recorded.
macro_rules! handler {
    ($(#[$doc:meta])* $name:ident, $serve:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub(super) extern "win64" fn $name(
            this: *const List,
            a: usize,
            b: usize,
            c: usize,
            s0: usize,
            s1: usize,
            s2: usize,
            s3: usize,
            s4: usize,
        ) -> u32 {
            $serve(records(), this, [a, b, c, s0, s1, s2, s3, s4])
        }
    };
}

handler!(
    /// Slot 12, `DrawInstanced(u32 vertices, u32 instances, u32 start
    /// vertex, u32 start instance)`, the start instance in the first stack
    /// word (run 69).
    draw_instanced,
    draw
);

/// The draws dumped so far in the run, across every list.
// shortcut: one table for the process; move it into the run's context when
// a second run in one process needs its own.
static DUMPS: Mutex<Dumps> = Mutex::new(Dumps::new());

fn draw(on: bool, this: *const List, words: Words) -> u32 {
    // Every u32 is a valid count or start, so the check is the width: the
    // call site writes 32 bits of each, and of the stack word only its low
    // dword, so the high bits are not the title's.
    let [vertices, instances, start_vertex, start_instance] = [0, 1, 2, 3].map(|i| words[i] as u32);
    let command = Command::Draw {
        vertices,
        instances,
        start_vertex,
        start_instance,
    };
    record_draw(on, this, DRAW_INSTANCED, words, command)
}

handler!(
    /// Slot 13, `DrawIndexedInstanced(u32 indices, u32 instances, u32 start
    /// index, i32 base vertex, u32 start instance)`, the last two in stack
    /// words (run 83).
    draw_indexed_instanced,
    draw_indexed
);

fn draw_indexed(on: bool, this: *const List, words: Words) -> u32 {
    // As for slot 12, every value is valid at the call and replay refuses
    // what it cannot make. The call site writes 32 bits of each, the two
    // stack words included, so their high dwords are old stack; the base
    // vertex is the low dword as a signed INT.
    let [indices, instances, start_index, base_vertex, start_instance] =
        [0, 1, 2, 3, 4].map(|i| words[i] as u32);
    let command = Command::DrawIndexed {
        indices,
        instances,
        start_index,
        base_vertex: base_vertex as i32,
        start_instance,
    };
    record_draw(on, this, DRAW_INDEXED_INSTANCED, words, command)
}

/// Records the draw `command` for list method `slot`, dumps it when it is
/// the first of its pipeline description, and logs the root views behind
/// the dumps in a frame logged in order.
fn record_draw(on: bool, this: *const List, slot: usize, words: Words, command: Command) -> u32 {
    // SAFETY: a list this module made, alive for the process.
    let after_topology = on
        .then(|| unsafe { &*this }.recording().unserved_topology)
        .flatten()
        .filter(|_| trace::take(&trace::TOPOLOGY_DRAWS, trace::TOPOLOGIES_LOGGED));
    let mut dump = None;
    let mut vertex0 = None;
    let status = record(on, this, slot, words, |r| {
        if after_topology.is_some() {
            vertex0 = vertex_buffer_0(r);
        }
        dump = recorded::dump::draw_dump(&DUMPS, r, command, gpu_region);
        Some(command)
    });
    let frame = trace::frame();
    if let Some(value) = after_topology {
        let line = trace::after_topology_line(value, &command, vertex0, trace::read);
        eprintln!("[graphics] frame {frame}: list {:#x} {line}", this as usize);
    }
    if let Some(lines) = dump {
        for line in lines {
            eprintln!("[graphics] frame {frame}: list {:#x} {line}", this as usize);
        }
    }
    root_view_bytes(trace::frame());
    status
}

/// The committed region that holds `address`, as the run's GPU memory
/// names it.
fn gpu_region(address: u64) -> Option<(u64, u64)> {
    with_run(|run| run.gpu()?.region(address)).flatten()
}

/// The `(address, stride)` of the vertex buffer `recording` binds at input
/// slot 0.
fn vertex_buffer_0(recording: &Recording) -> Option<(u64, u32)> {
    let span = *recorded::Bound::fold(recording.commands())
        .vertex_buffers
        .get(&0)?;
    let view = recorded::VertexBuffer::of_view(recording.bytes(span)?)?;
    Some((view.address, view.stride))
}

/// The lines logged after a logged unserved call of list method `slot`
/// with `words` (§9.2 evidence): the index buffer view, the copy's
/// objects and source bytes, or slot 62's first word.
pub(super) fn evidence(slot: usize, words: &Words) -> Vec<String> {
    match slot {
        trace::INDEX_BUFFER_LIKE if words[0] != 0 => {
            vec![trace::index_view_line(
                words[0] as u64,
                trace::read,
                gpu_region,
            )]
        }
        trace::COPY_LIKE => trace::copy_lines(words, host, trace::read).to_vec(),
        trace::LIST_62 => vec![trace::rdx_line(words[0], trace::read, &trace::tables())],
        _ => Vec::new(),
    }
}

/// What the host knows of the object `word` names, told by its vtable read
/// through the system, so a word that is no object costs only the read.
fn host(word: usize) -> Option<trace::Host> {
    let kind = trace::host_kind(word, &trace::read, &trace::tables())?;
    if kind != RESOURCE_KIND {
        return Some(trace::Host::Object(kind));
    }
    let resource = super::view::host_resource(word as u64)?;
    let (size, _, _) = crate::footprint::footprint(&resource.desc);
    Some(trace::Host::Resource {
        address: resource.address,
        size,
    })
}

/// Bytes logged behind each dumped root view address.
const ROOT_VIEW_BYTES: usize = 64;

/// In a frame logged in order, the bytes behind each dumped root view
/// address not yet logged in it, so the runs can tell what a view reads
/// and whether it changes between frames.
fn root_view_bytes(frame: u64) {
    if !trace::ORDER_FRAMES.contains(&frame) {
        return;
    }
    let views = DUMPS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .unshown_views(frame);
    for address in views {
        let bytes = trace::read(address, ROOT_VIEW_BYTES);
        eprintln!(
            "[graphics] frame {frame}: root view {}",
            trace::pointee(address, bytes.as_deref())
        );
    }
}

handler!(
    /// Slot 14, `Dispatch(u32 x, u32 y, u32 z)`: the thread group counts
    /// (run 78). The call site writes 32 bits of each and no stack word.
    dispatch,
    dispatched
);

fn dispatched(on: bool, this: *const List, words: Words) -> u32 {
    let [x, y, z] = group_counts(words);
    record(on, this, DISPATCH, words, |_| {
        groups_taken([x, y, z]).then_some(Command::Dispatch { x, y, z })
    })
}

/// The three thread group counts a dispatch passes in its first three
/// words; its call sites write 32 bits of each.
fn group_counts(words: Words) -> [u32; 3] {
    [0, 1, 2].map(|i| words[i] as u32)
}

/// Whether a dispatch of `groups` is served: each count 1 to
/// [`DISPATCH_GROUPS_MAX`]. D3D12 takes 0 as a dispatch of nothing, but no
/// logged call passes it, so it is not served.
fn groups_taken(groups: [u32; 3]) -> bool {
    groups
        .iter()
        .all(|count| (1..=DISPATCH_GROUPS_MAX).contains(count))
}

handler!(
    /// Slot 129, `DispatchMesh(u32 x, u32 y, u32 z)`: the thread group
    /// counts of a mesh dispatch, which draws with the mesh pipeline bound
    /// (docs/shader-draw-form.md §12). Recorded as slot 14's dispatches
    /// are; replay makes a direct `(n, 1, 1)` dispatch under a described
    /// mesh pipeline and refuses the rest.
    dispatch_mesh,
    dispatched_mesh
);

fn dispatched_mesh(on: bool, this: *const List, words: Words) -> u32 {
    let [x, y, z] = group_counts(words);
    record(on, this, DISPATCH_MESH, words, |_| {
        groups_taken([x, y, z]).then_some(Command::DispatchMesh { x, y, z })
    })
}

handler!(
    /// Slot 20, `IASetPrimitiveTopology(u32 topology)` (run 78). Only a
    /// triangle list, a triangle strip (run 181) and the console's
    /// rectangle list have logged calls, so only those values are served.
    set_primitive_topology,
    primitive_topology
);

fn primitive_topology(on: bool, this: *const List, words: Words) -> u32 {
    // The call site writes 32 bits, so the high bits are not the title's.
    let value = words[0] as u32;
    let unserved = Topology::of(value).is_none();
    if unserved && trace::take(&trace::TOPOLOGY_VALUES, trace::TOPOLOGIES_LOGGED) {
        let (frame, line) = (trace::frame(), trace::topology_line(value));
        eprintln!("[graphics] frame {frame}: list {:#x} {line}", this as usize);
    }
    if on {
        // SAFETY: a list this module made, alive for the process.
        unsafe { &*this }.recording().unserved_topology = unserved.then_some(value);
    }
    record(on, this, IA_SET_PRIMITIVE_TOPOLOGY, words, |r| {
        let topology = Topology::of(value);
        if topology.is_none() {
            // The call stays unserved, and the unset is recorded so no
            // replayed draw uses the topology set before it.
            r.push(Command::NoTopology);
        }
        topology.map(Command::Topology)
    })
}

/// A root parameter index as the call sites pass it: the whole word, a
/// zero-extended byte, below [`ROOT_PARAMETERS_MAX`].
fn root_index(word: usize) -> Option<u32> {
    u32::try_from(word)
        .ok()
        .filter(|&index| index < ROOT_PARAMETERS_MAX)
}

handler!(
    /// Slot 35 (PC slot 31), `SetComputeRootDescriptorTable(u32 index, u64
    /// GPU descriptor handle)` (run 78). No dispatch is replayed, so
    /// nothing reads it yet.
    set_compute_root_descriptor_table,
    compute_root_table
);

fn compute_root_table(on: bool, this: *const List, words: Words) -> u32 {
    let handle = words[1] as u64;
    record(on, this, SET_COMPUTE_ROOT_DESCRIPTOR_TABLE, words, |_| {
        let index = root_index(words[0])?;
        // A host-side guard, not part of the signature: the host's heaps
        // give GPU handles that are CPU addresses, so a table's first
        // descriptor must be readable. It goes if the two ever differ.
        let descriptor = u64::from(increment(SHADER_HEAP_TYPES[0]));
        title_bytes(handle, descriptor)?;
        Some(Command::ComputeRootTable { index, handle })
    })
}

handler!(
    /// Slot 36 (PC slot 32), `SetGraphicsRootDescriptorTable(u32 index, u64
    /// GPU descriptor handle)` (run 108: both call sites pass a zero-extended
    /// index and a handle in the first shader-visible heap).
    set_graphics_root_descriptor_table,
    graphics_root_table
);

fn graphics_root_table(on: bool, this: *const List, words: Words) -> u32 {
    let handle = words[1] as u64;
    record(on, this, SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE, words, |_| {
        let index = root_index(words[0])?;
        // The same host-side guard as slot 35's.
        let descriptor = u64::from(increment(SHADER_HEAP_TYPES[0]));
        title_bytes(handle, descriptor)?;
        Some(Command::GraphicsRootTable { index, handle })
    })
}

/// The bound graphics root signature's parameter `index`, when a graphics
/// root signature is bound, its layout was read and it has that parameter.
fn graphics_parameter(r: &Recording, index: u32) -> Option<&'static ParameterKind> {
    parameter(r.graphics_root_signature()?, index)
}

/// As [`graphics_parameter`], of the bound compute root signature.
fn compute_parameter(r: &Recording, index: u32) -> Option<&'static ParameterKind> {
    parameter(r.compute_root_signature()?, index)
}

/// Parameter `index` of the root signature `id`, when its layout was read
/// and it has that parameter.
fn parameter(id: u64, index: u32) -> Option<&'static ParameterKind> {
    // SAFETY: slots 33 and 34 record only root signatures this module
    // made, typed and alive for the process.
    let layout = unsafe { &*(id as *const RootSignature) }.layout.as_ref()?;
    layout.parameters.get(index as usize).map(|p| &p.kind)
}

handler!(
    /// Slot 44, a graphics root view: `(u32 index, u64 GPU virtual
    /// address)` (run 78). Its kind is the bound graphics root signature's
    /// parameter's, or unknown when that parameter is not a root view; the
    /// call is served either way and replay refuses a draw with a view that
    /// is not a CBV or SRV. A null address was never logged and is not
    /// served as an unbind.
    set_graphics_root_view,
    graphics_root_view
);

fn graphics_root_view(on: bool, this: *const List, words: Words) -> u32 {
    let address = words[1] as u64;
    record(on, this, SET_GRAPHICS_ROOT_VIEW, words, |r| {
        let index = root_index(words[0])?;
        if address == 0 {
            return None;
        }
        let kind = match graphics_parameter(r, index) {
            Some(&ParameterKind::View { kind, .. }) => Some(kind),
            _ => None,
        };
        Some(Command::GraphicsRootView {
            index,
            address,
            kind,
        })
    })
}

handler!(
    /// Slot 40 (PC slot 36), `SetGraphicsRoot32BitConstants(u32 index, u32
    /// count, *const u32, u32 offset)` (run 83). Its one call site writes
    /// the offset as a 32-bit 0, so only offset 0 is served.
    set_graphics_root_constants,
    graphics_root_constants
);

fn graphics_root_constants(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, SET_GRAPHICS_ROOT_32BIT_CONSTANTS, words, |r| {
        let (index, values) = root_constants(r, words, graphics_parameter)?;
        Some(Command::GraphicsRootConstants { index, values })
    })
}

handler!(
    /// Slot 39 (PC slot 35), `SetComputeRoot32BitConstants(u32 index, u32
    /// count, *const u32, u32 offset)`, checked as slot 40 is against the
    /// bound compute root signature. Run 182 logged index 1 or 2, one or
    /// four values, offset 0. No dispatch is replayed, so nothing reads it
    /// yet.
    set_compute_root_constants,
    compute_root_constants
);

fn compute_root_constants(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, SET_COMPUTE_ROOT_32BIT_CONSTANTS, words, |r| {
        let (index, values) = root_constants(r, words, compute_parameter)?;
        Some(Command::ComputeRootConstants { index, values })
    })
}

/// The index and copied values of a root constants call's `words`, when
/// the offset is 0 and `parameter` names constants that hold the count.
fn root_constants(
    r: &mut Recording,
    words: Words,
    parameter: fn(&Recording, u32) -> Option<&'static ParameterKind>,
) -> Option<(u32, recorded::Span)> {
    let (count, at, offset) = (words[1] as u32, words[2] as u64, words[3] as u32);
    let index = root_index(words[0])?;
    if offset != 0 {
        return None;
    }
    // The index means a parameter of the bound root signature of the
    // call's kind only, and must name constants that hold `count` dwords.
    match *parameter(r, index)? {
        ParameterKind::Constants { count: held, .. } if count <= held => {}
        _ => return None,
    }
    // The title reuses the buffer for every call: copy it now.
    let bytes = counted(count, ROOT_CONSTANTS_MAX, ROOT_CONSTANT_BYTES, at)?;
    Some((index, r.copy(&bytes).ok()?))
}

handler!(
    /// Slot 21, `RSSetViewports(u32 count, *const D3D12_VIEWPORT)`.
    set_viewports,
    viewports
);

fn viewports(on: bool, this: *const List, words: Words) -> u32 {
    let (count, at) = (words[0] as u32, words[1] as u64);
    record(on, this, RS_SET_VIEWPORTS, words, |r| {
        let bytes = counted(count, VIEWPORTS_MAX, VIEWPORT_BYTES, at)?;
        Some(Command::Viewports(r.copy(&bytes).ok()?))
    })
}

handler!(
    /// Slot 22, `RSSetScissorRects(u32 count, *const RECT)`.
    set_scissor_rects,
    scissors
);

fn scissors(on: bool, this: *const List, words: Words) -> u32 {
    let (count, at) = (words[0] as u32, words[1] as u64);
    record(on, this, RS_SET_SCISSOR_RECTS, words, |r| {
        let bytes = counted(count, VIEWPORTS_MAX, RECT_BYTES, at)?;
        Some(Command::Scissors(r.copy(&bytes).ok()?))
    })
}

handler!(
    /// Slot 23, `OMSetBlendFactor(*const [f32; 4])`.
    set_blend_factor,
    blend_factor
);

fn blend_factor(on: bool, this: *const List, words: Words) -> u32 {
    let at = words[0] as u64;
    record(on, this, OM_SET_BLEND_FACTOR, words, |r| {
        let bytes = title_bytes(at, BLEND_FACTOR_BYTES as u64)?;
        Some(Command::BlendFactor(r.copy(&bytes).ok()?))
    })
}

/// Serves a call at `slot` that records nothing, when lists are recorded
/// and `fits`: what it sets or orders changes no work the host makes. Any
/// other call is unserved and marks the list.
fn without_command(on: bool, this: *const List, slot: usize, words: Words, fits: bool) -> u32 {
    if on && fits {
        trace::mark(LIST_KIND, slot, this as usize, &words);
        return S_OK;
    }
    unserved(LIST_KIND, slot, this as usize, words)
}

// The next five are the title's pre-draw flush (run 92's call-site read):
// each is sent once after a list is taken, and again when its value
// changes; none's result is read.

handler!(
    /// Slot 24, a u32 in edx read as `OMSetStencilRef`.
    set_stencil_ref,
    stencil_ref
);

fn stencil_ref(on: bool, this: *const List, words: Words) -> u32 {
    // Run 92 logged 0 and run 185 0xff; a stencil plane holds 8 bits.
    let value = words[0] as u32;
    record(on, this, OM_SET_STENCIL_REF, words, |_| {
        (value <= STENCIL_REF_MAX).then_some(Command::StencilRef(value))
    })
}

/// Slot 70, `OMSetDepthBounds(f32 min, f32 max)`: the bounds come in xmm1
/// and xmm2, so this handler takes them as `f32`s and passes their bits as
/// the first two words.
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn set_depth_bounds(
    this: *const List,
    min: f32,
    max: f32,
    c: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    let words = [
        min.to_bits() as usize,
        max.to_bits() as usize,
        c,
        s0,
        s1,
        s2,
        s3,
        s4,
    ];
    depth_bounds(records(), this, words)
}

fn depth_bounds(on: bool, this: *const List, words: Words) -> u32 {
    let bounds = [words[0] as u32, words[1] as u32];
    let [min, max] = bounds.map(f32::from_bits);
    record(on, this, SET_DEPTH_BOUNDS, words, |_| {
        // D3D12 takes bounds in [0, 1], the least first.
        (0.0 <= min && min <= max && max <= 1.0).then_some(Command::DepthBounds(bounds))
    })
}

handler!(
    /// Slot 75, a console-only bit of the bound pipeline in edx.
    set_pipeline_bit,
    pipeline_bit
);

fn pipeline_bit(on: bool, this: *const List, words: Words) -> u32 {
    // shortcut: only 0, every logged value, is served, read as the bit
    // off; serve 1 once what it controls is read.
    let fits = words[0] as u32 == 0;
    without_command(on, this, SET_PIPELINE_BIT, words, fits)
}

handler!(
    /// Slot 101, a console-only on/off pair in edx and r8d around a run of
    /// render target clears.
    clear_bracket,
    bracket
);

/// Slot 101's first word, the only one logged.
const CLEAR_BRACKET_KIND: usize = 2;

fn bracket(on: bool, this: *const List, words: Words) -> u32 {
    // shortcut: read as a hint around the clears, which the host records
    // in order either way; record it if a run shows it changes a clear.
    let fits = words[0] as u32 as usize == CLEAR_BRACKET_KIND && words[1] as u32 <= 1;
    without_command(on, this, CLEAR_BRACKET, words, fits)
}

/// Bytes of slot 126's struct at r8: two u32.
const STATE_BYTES_STRUCT: u64 = 8;

handler!(
    /// Slot 126, three console-only state bytes: one in edx, two in the
    /// struct at r8.
    set_state_bytes,
    state_bytes
);

fn state_bytes(on: bool, this: *const List, words: Words) -> u32 {
    // shortcut: only all zero is served, every logged value and the one
    // the title's reset stores; serve others once what they control is
    // read.
    let rest = title_bytes(words[1] as u64, STATE_BYTES_STRUCT);
    let fits = words[0] as u32 == 0 && rest.is_some_and(|b| b.iter().all(|&b| b == 0));
    without_command(on, this, SET_STATE_BYTES, words, fits)
}

handler!(
    /// Slot 142, a console-only 64-bit mask in rdx, all ones by default.
    set_sample_mask,
    sample_mask
);

fn sample_mask(on: bool, this: *const List, words: Words) -> u32 {
    // Recorded as state, any value (§12.4 step 57): it does no work and
    // writes nothing, so it marks nothing.
    // shortcut: replay draws only under all ones, which masks no sample,
    // as a host pipeline's own sample mask does, and refuses a draw under
    // any other (`Refusal::SampleMask`); serve others once their bits are
    // read.
    let mask = words[0] as u64;
    record(on, this, SET_SAMPLE_MASK, words, |_| {
        Some(Command::SampleMask(mask))
    })
}

handler!(
    /// Slot 25, `SetPipelineState(pipeline object)`.
    set_pipeline_state,
    pipeline_state
);

fn pipeline_state(on: bool, this: *const List, words: Words) -> u32 {
    let pipeline = words[0] as *const c_void;
    record(on, this, SET_PIPELINE_STATE, words, |r| {
        // SAFETY: a pipeline this module made, alive for the process.
        let made =
            is_kind(pipeline, PIPELINE_KIND).then(|| unsafe { &*pipeline.cast::<Pipeline>() });
        match made {
            // A compute pipeline (run 88: set before a served dispatch)
            // replaces the graphics one, so a later draw finds none bound;
            // replay decodes its dispatches by its program's form and logs
            // the program by its number (§12.4 step 7, compute replay plan
            // C3).
            Some(p) if p.compute => Some(p.program.map_or(Command::NoPipeline, |(c, slots)| {
                r.set_program_slots(c.program, slots);
                Command::ComputePipeline(c)
            })),
            // A described pipeline, a mesh one included
            // (`recorded::Pipeline::mesh`): replay hands its mesh
            // dispatches to the host (§12.4 step 4).
            Some(Pipeline {
                description: Some(d),
                ..
            }) => Some(Command::Pipeline(*d)),
            // A mesh pipeline with no description: its mesh
            // dispatches are recorded, and refused by replay by why
            // (§12, §12.4 step 25).
            Some(Pipeline {
                mesh_gap: Some(gap),
                ..
            }) => Some(Command::MeshPipeline(*gap)),
            _ => {
                // Not a pipeline, or a graphics pipeline whose stream gives
                // no draw entries: the call stays unserved, and the unbind is
                // recorded so no replayed draw uses the pipeline bound before
                // it.
                r.push(Command::NoPipeline);
                None
            }
        }
    })
}

handler!(
    /// Slot 47 (PC slot 43), `IASetIndexBuffer(*const
    /// D3D12_INDEX_BUFFER_VIEW)` (run 83). Its one call site passes rdx
    /// only: null, or a view it builds of an address, a size and one of two
    /// formats.
    set_index_buffer,
    index_buffer
);

fn index_buffer(on: bool, this: *const List, words: Words) -> u32 {
    let at = words[0] as u64;
    record(on, this, IA_SET_INDEX_BUFFER, words, |_| {
        index_view(at, gpu_region)
    })
}

/// What a slot 47 call passing `at` records: an unbind for a null view;
/// otherwise the view, read once now, when its format is served (R16), its
/// size is not 0 and its bytes lie inside one region `region` tracks.
fn index_view(at: u64, region: impl Fn(u64) -> Option<(u64, u64)>) -> Option<Command> {
    if at == 0 {
        return Some(Command::IndexBuffer(None));
    }
    let view = title_bytes(at, INDEX_BUFFER_VIEW_BYTES as u64)?;
    let buffer = IndexBuffer::of_view(&view)?;
    let (start, len) = region(buffer.address)?;
    let end = buffer
        .address
        .checked_sub(start)?
        .checked_add(u64::from(buffer.size))?;
    (end <= len).then_some(Command::IndexBuffer(Some(buffer)))
}

handler!(
    /// Slot 48 (PC slot 44), `IASetVertexBuffers(u32 start, u32 count,
    /// *const D3D12_VERTEX_BUFFER_VIEW)`. Run 69's call site always starts
    /// at slot 0 and passes at least one packed view, so only that form is
    /// served.
    set_vertex_buffers,
    vertex_buffers
);

fn vertex_buffers(on: bool, this: *const List, words: Words) -> u32 {
    let (start, count, at) = (words[0] as u32, words[1] as u32, words[2] as u64);
    record(on, this, IA_SET_VERTEX_BUFFERS, words, |r| {
        if start != 0 {
            return None;
        }
        let bytes = counted(count, VERTEX_INPUT_SLOTS, VERTEX_BUFFER_VIEW_BYTES, at)?;
        Some(Command::VertexBuffers {
            start,
            count,
            views: Some(r.copy(&bytes).ok()?),
        })
    })
}

handler!(
    /// Slot 50 (PC slot 46), `OMSetRenderTargets(u32 count, *const CPU
    /// handle, BOOL single range, *const CPU handle or null)`. A count of 0
    /// binds no render target, as for a depth-only pass, and reads no
    /// handle.
    set_render_targets,
    render_targets
);

fn render_targets(on: bool, this: *const List, words: Words) -> u32 {
    let (count, handles) = (words[0] as u32, words[1] as u64);
    let (single_range, depth) = (words[2] as u32, words[3] as u64);
    record(on, this, OM_SET_RENDER_TARGETS, words, |r| {
        let targets = bound_targets(r, count, handles, single_range, depth)?;
        Some(Command::RenderTargets(targets))
    })
}

/// What a slot 50 call passing these words binds, with the bytes behind
/// each handle copied into `r` now, as D3D12 reads a CPU descriptor when
/// the call is recorded; `None` when a word fails a check. A single
/// range's descriptors past the first are not copied: the replay decode
/// refuses such a range.
fn bound_targets(
    r: &mut Recording,
    count: u32,
    handles: u64,
    single_range: u32,
    depth: u64,
) -> Option<RenderTargets> {
    // A BOOL other than 0 or 1 is not what the call site passes.
    let single_range = match single_range {
        0 => false,
        1 => true,
        _ => return None,
    };
    if count > RENDER_TARGETS_MAX {
        return None;
    }
    let depth = match depth {
        0 => None,
        at => Some(u64::from_le_bytes(
            title_bytes(at, CPU_HANDLE_BYTES as u64)?.try_into().ok()?,
        )),
    };
    let read = if single_range { 1 } else { count };
    let (handles, views) = match count {
        0 => (None, None),
        _ => {
            let bytes = counted(read, RENDER_TARGETS_MAX, CPU_HANDLE_BYTES, handles)?;
            let entries: Vec<u8> = bytes
                .chunks_exact(CPU_HANDLE_BYTES)
                .flat_map(|h| descriptor_entry(u64_at(h, 0)))
                .collect();
            (Some(r.copy(&bytes).ok()?), Some(r.copy(&entries).ok()?))
        }
    };
    let depth_view = match depth {
        Some(handle) => Some(r.copy(&descriptor_entry(handle)).ok()?),
        None => None,
    };
    Some(RenderTargets {
        count,
        handles,
        single_range,
        depth,
        views,
        depth_view,
    })
}

/// What slot 50 or slot 52 copies for the descriptor at `handle`: its 32
/// bytes, the description of the resource its view names and that
/// resource's title address (0 when it is not over title memory), or all zero
/// when its bytes are not readable or it holds no view the host made over
/// a resource the host made. The call stays served either way: the replay
/// decode refuses, and counts, a draw or clear of a target with no view.
fn descriptor_entry(handle: u64) -> Vec<u8> {
    let mut entry = vec![0; ENTRY_BYTES];
    let Some(descriptor) = title_bytes(handle, DESCRIPTOR_BYTES as u64) else {
        return entry;
    };
    let viewed = TargetView::from_descriptor(&descriptor)
        .and_then(|view| super::view::host_resource(view.resource));
    if let Some(resource) = viewed {
        let (view, rest) = entry.split_at_mut(DESCRIPTOR_BYTES);
        let (desc, address) = rest.split_at_mut(resource.desc.len());
        view.copy_from_slice(&descriptor);
        desc.copy_from_slice(&resource.desc);
        address.copy_from_slice(&resource.title_address().to_le_bytes());
    }
    entry
}

handler!(
    /// Slot 32 (PC slot 28), `SetDescriptorHeaps(u32 count, *const *heap)`.
    /// Each heap is one this module made, shader visible, and of a type no
    /// other heap in the call has, as D3D12 requires. The CBV/SRV/UAV
    /// heap's start is kept with the ids: a launch's view heap row holds
    /// it (docs/shader-draw-form.md §12.4 steps 21 and 104).
    set_descriptor_heaps,
    descriptor_heaps
);

fn descriptor_heaps(on: bool, this: *const List, words: Words) -> u32 {
    let (count, at) = (words[0] as u32, words[1] as u64);
    record(on, this, SET_DESCRIPTOR_HEAPS, words, |_| {
        let bytes = counted(count, DESCRIPTOR_HEAPS_MAX as u32, POINTER_BYTES, at)?;
        let mut heaps = [None; DESCRIPTOR_HEAPS_MAX];
        let mut view_heap = None;
        let mut seen = [false; SHADER_HEAP_TYPES.len()];
        for (entry, heap) in bytes.chunks_exact(POINTER_BYTES).zip(&mut heaps) {
            let id = u64::from_le_bytes(entry.try_into().ok()?);
            if !host_object(id, HEAP_KIND) {
                return None;
            }
            // SAFETY: a heap this module made, alive for the process.
            let made = unsafe { &*(id as *const Heap) };
            let [heap_type, count, flags, _] = made.desc;
            if !SHADER_HEAP_TYPES.contains(&heap_type)
                || flags & SHADER_VISIBLE == 0
                || seen[heap_type as usize]
            {
                return None;
            }
            seen[heap_type as usize] = true;
            *heap = Some(id);
            if heap_type == SHADER_HEAP_TYPES[0] {
                view_heap = Some(ViewHeap {
                    start: made.start,
                    bytes: u64::from(count) * u64::from(descriptor_bytes(heap_type)),
                });
            }
        }
        Some(Command::DescriptorHeaps {
            ids: heaps,
            view_heap,
        })
    })
}

/// The id of the root signature `words` pass first, when it is one this
/// module made: its address.
fn root_signature(words: Words) -> Option<u64> {
    is_kind(words[0] as *const c_void, ROOT_SIGNATURE_KIND).then_some(words[0] as u64)
}

handler!(
    /// Slot 33 (PC slot 29), `SetComputeRootSignature(root signature
    /// object)`. No dispatch is replayed, so nothing reads it yet.
    set_compute_root_signature,
    compute_root_signature
);

fn compute_root_signature(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, SET_COMPUTE_ROOT_SIGNATURE, words, |_| {
        Some(Command::ComputeRootSignature(root_signature(words)?))
    })
}

handler!(
    /// Slot 34 (PC slot 30), `SetGraphicsRootSignature(root signature
    /// object)`.
    set_graphics_root_signature,
    graphics_root_signature
);

fn graphics_root_signature(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, SET_GRAPHICS_ROOT_SIGNATURE, words, |_| {
        Some(Command::GraphicsRootSignature(root_signature(words)?))
    })
}

handler!(
    /// Slot 52 (PC slot 48), `ClearRenderTargetView(CPU handle, *const
    /// [f32; 4], u32 rects, *const RECT)`. Run 68's call site passes no
    /// rectangle, the whole target, so only that form is served.
    clear_render_target_view,
    clear_render_target
);

fn clear_render_target(on: bool, this: *const List, words: Words) -> u32 {
    let (handle, color) = (words[0] as u64, words[1] as u64);
    let (rects, rect_at) = (words[2] as u32, words[3]);
    record(on, this, CLEAR_RENDER_TARGET_VIEW, words, |r| {
        if handle == 0 || rects != 0 || rect_at != 0 {
            return None;
        }
        let color = title_bytes(color, CLEAR_COLOR_BYTES as u64)?;
        let view = descriptor_entry(handle);
        let color = r.copy(&color).ok()?;
        let rects = r.copy(&[]).ok()?;
        let view = r.copy(&view).ok()?;
        Some(Command::ClearRenderTarget {
            handle,
            color,
            rects,
            view,
        })
    })
}

/// Slot 51 (PC slot 47), `ClearDepthStencilView(CPU handle, flags, f32
/// depth, u8 stencil, u32 rects, *const RECT)`: the depth comes in xmm3, so
/// this handler takes it as an `f32` and passes its bits as the third word,
/// where r9 is unused. Runs 184 to 194 logged the stencil (2), the depth
/// (1) and both (3), each of the whole target.
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn clear_depth_stencil_view(
    this: *const List,
    handle: usize,
    flags: usize,
    depth: f32,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    let words = [handle, flags, depth.to_bits() as usize, s0, s1, s2, s3, s4];
    clear_depth_stencil(records(), this, words)
}

/// `D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL`.
const CLEAR_DEPTH_STENCIL: u32 = 3;

fn clear_depth_stencil(on: bool, this: *const List, words: Words) -> u32 {
    let (handle, flags, depth) = (words[0] as u64, words[1] as u32, words[2] as u32);
    let (stencil, rects, rect_at) = (words[3] as u8, words[4] as u32, words[5]);
    record(on, this, CLEAR_DEPTH_STENCIL_VIEW, words, |r| {
        let whole = rects == 0 && rect_at == 0;
        let flagged = flags != 0 && flags & !CLEAR_DEPTH_STENCIL == 0;
        // D3D12 takes a depth in [0, 1] only.
        let depth_ok = flags & 1 == 0 || (0.0..=1.0).contains(&f32::from_bits(depth));
        if handle == 0 || !whole || !flagged || !depth_ok {
            return None;
        }
        let view = r.copy(&descriptor_entry(handle)).ok()?;
        Some(Command::ClearDepthStencil {
            handle,
            flags: flags as u8,
            depth,
            stencil,
            view,
        })
    })
}

handler!(
    /// Slot 71, a value write `(u64 address, u32 value, u32 0, stack dword
    /// 0)` (run 88): the call site's one form, the value zero-extended from
    /// a 32-bit register, the third word zeroed whole and only the low
    /// dword of the stack word written. The queue writes the value at the
    /// execute (the `queue` module).
    write_value,
    value_written
);

fn value_written(on: bool, this: *const List, words: Words) -> u32 {
    let (address, value, third, s0) = (words[0] as u64, words[1] as u64, words[2], words[3]);
    record(on, this, WRITE_VALUE, words, |_| {
        let form = value >> u32::BITS == 0 && third == 0 && s0 as u32 == 0;
        if !form || address == 0 || address % VALUE_BYTES != 0 {
            return None;
        }
        // A write that cannot land at the execute is counted there; one
        // whose destination is not writable now is not served.
        title_writable(address, VALUE_BYTES).then_some(())?;
        Some(Command::WriteValue {
            address,
            value: value as u32,
        })
    })
}

handler!(
    /// Slot 72, a timestamp written to the 8 bytes at an address, `(u64
    /// address, 0, 0, stack 1)` (run 177), or a value written there for
    /// another list's slot 74 wait, `(u64 address, u32 value, 0x800, stack
    /// 0)` (run 186). The queue writes either at the execute (the `queue`
    /// module).
    write_timestamp,
    timestamp_written
);

fn timestamp_written(on: bool, this: *const List, words: Words) -> u32 {
    let (address, form) = (
        words[0] as u64,
        [words[1], words[2], words[3] as u32 as usize],
    );
    record(on, this, WRITE_TIMESTAMP, words, |_| {
        let signal = form[0] >> u32::BITS == 0 && form[1..] == [SIGNAL_FLAGS, 0];
        if (form != [0, 0, 1] && !signal) || address == 0 || address % TIMESTAMP_BYTES != 0 {
            return None;
        }
        title_writable(address, TIMESTAMP_BYTES).then_some(())?;
        Some(match signal {
            true => Command::Signal {
                address,
                value: form[0] as u64,
            },
            false => Command::Timestamp { address },
        })
    })
}

/// Slot 72's third word in its value form, every call of run 186.
const SIGNAL_FLAGS: usize = 0x800;

/// The bytes of a timestamp.
pub(super) const TIMESTAMP_BYTES: u64 = 8;

/// Slot 74's compare: greater or equal, its call site's one (run 177).
const GREATER_EQUAL: usize = 7;

handler!(
    /// Slot 74, a wait until the 64-bit value at an address is at least a
    /// value, `(u64 address, u32 7, u64 value, stack 0 or 1)` (runs 177 and
    /// 186). The queue checks it at the execute (the `queue` module): the
    /// value comes from the title's CPU or another list's slot 72 signal.
    wait_memory,
    memory_waited
);

fn memory_waited(on: bool, this: *const List, words: Words) -> u32 {
    let (address, compare, value) = (words[0] as u64, words[1] as u32 as usize, words[2] as u64);
    record(on, this, WAIT_MEMORY, words, |_| {
        let stack = words[3] as u32;
        if compare != GREATER_EQUAL || stack > 1 || address == 0 || address % TIMESTAMP_BYTES != 0 {
            return None;
        }
        Some(Command::Wait { address, value })
    })
}

handler!(
    /// Slot 15, `CopyBufferRegion(dst, u64 dst offset, src, u64 src offset,
    /// u64 bytes)` (run 143): a copy between two buffers this module made
    /// over title memory, each range inside its buffer, the two apart. The
    /// queue makes it on the CPU at the execute (the `queue` module). A
    /// copy from a buffer the title's GPU may write marks its destination
    /// so too (docs/shader-draw-form.md §12.4 step 6).
    copy_buffer_region,
    buffer_copied
);

fn buffer_copied(on: bool, this: *const List, words: Words) -> u32 {
    let [dst, dst_offset, src, src_offset, bytes] = [0, 1, 2, 3, 4].map(|i| words[i] as u64);
    record(on, this, COPY_BUFFER_REGION, words, |_| {
        let (dst, src) = (host_resource(dst)?, host_resource(src)?);
        (dst.title && src.title).then_some(())?;
        fn buffer(r: &super::Resource) -> Buffer<'_> {
            Buffer {
                address: r.address,
                desc: &r.desc,
            }
        }
        let copy = BufferCopy::checked(buffer(&dst), dst_offset, buffer(&src), src_offset, bytes)?;
        // A copy that cannot land at the execute is counted there; one
        // whose destination is not writable now is not served.
        title_writable(copy.dst, copy.bytes).then_some(())?;
        if src.gpu_written() {
            dst.mark_gpu_written(WrittenBy::Copy);
        }
        Some(Command::CopyBuffer(copy))
    })
}

handler!(
    /// Slot 86 (PC slot 17), `CopyResource(dst, src)`. Run 334 logged 8
    /// calls, all at frame 4224. Recorded when both are live and the
    /// destination is a texture; replay makes it on the host's textures or
    /// refuses it by name, and the list is not marked either way, as the
    /// copy sets no state (docs/shader-draw-form.md §12.4 step 128). Nothing
    /// says later that what a copy into a buffer wrote is missing, so that
    /// one is not served.
    copy_resource,
    resource_copied
);

fn resource_copied(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, COPY_RESOURCE, words, |r| {
        texture_copy(r, Copied::Whole, [words[0], words[1]].map(|w| w as u64))
    })
}

handler!(
    /// Slot 85 (PC slot 16), `CopyTextureRegion(*const dst location, u32 x,
    /// y, z, *const src location, *const box)`. Run 334 logged 8 calls, each
    /// of one whole subresource onto the same of another texture. Recorded as
    /// slot 86 is; one of a part is refused by replay.
    copy_texture_region,
    region_copied
);

fn region_copied(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, COPY_TEXTURE_REGION, words, |r| {
        let location = |at: usize| title_bytes(at as u64, LOCATION_BYTES as u64);
        let (dst, src) = (location(words[0])?, location(words[4])?);
        let at = [1, 2, 3].map(|i| words[i] as u32);
        let copied = Copied::region(&dst, at, &src, words[5] != 0);
        texture_copy(r, copied, [&dst, &src].map(|l| location_resource(l)))
    })
}

/// The copy of `copied` between the resources `ids`, the destination first,
/// what each is kept in `recording`'s arena.
fn texture_copy(recording: &mut Recording, copied: Copied, ids: [u64; 2]) -> Option<Command> {
    let of = |id| {
        let resource = host_resource(id)?;
        Some(Viewed {
            resource: id,
            address: resource.title_address(),
            desc: resource.desc,
        })
    };
    let textures = TextureCopy::recorded(&of(ids[0])?, &of(ids[1])?)?;
    let textures = recording.copy(&textures).ok()?;
    Some(Command::CopyTexture { copied, textures })
}

/// The query heap `words` name first, for a query of the type they name
/// second, when this module made it and the host counts that type.
fn query_heap(words: Words) -> Option<query::Heap> {
    let id = words[0] as u64;
    host_object(id, QUERY_HEAP_KIND).then_some(())?;
    // SAFETY: its vtable is the query heap's, so it is one made here,
    // alive for the process.
    let heap = unsafe { &*(id as *const QueryHeap) };
    query::Heap::of(id, heap.desc?, words[1] as u32)
}

handler!(
    /// Slot 28 (PC slot 52), `BeginQuery(query heap, type, u32 index)`. Run
    /// 334 logged 8 calls from frame 4224, each of an occlusion heap of
    /// 2,460 queries. Served for a sample count of a query in its heap;
    /// replay counts the draws after it (docs/shader-draw-form.md §12.4
    /// step 126).
    begin_query,
    query_begun
);

fn query_begun(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, BEGIN_QUERY, words, |_| {
        let query = query_heap(words)?.query(words[2] as u32)?;
        Some(Command::BeginQuery(query))
    })
}

handler!(
    /// Slot 29 (PC slot 53), `EndQuery(query heap, type, u32 index)`, as
    /// slot 28.
    end_query,
    query_ended
);

fn query_ended(on: bool, this: *const List, words: Words) -> u32 {
    record(on, this, END_QUERY, words, |_| {
        let query = query_heap(words)?.query(words[2] as u32)?;
        Some(Command::EndQuery(query))
    })
}

handler!(
    /// Slot 30 (PC slot 54), `ResolveQueryData(query heap, type, u32 start,
    /// u32 count, buffer, u64 offset)`. Run 334 logged 8 calls, each from
    /// query 0 to offset 0 of a buffer the title's CPU reads. Served into a
    /// committed buffer only: the host GPU cannot reach its memory, so
    /// nothing replayed reads it before the queue writes the results.
    /// Served or not, its buffer is marked as one the CPU writes out of
    /// order, so no indirect argument is read from it.
    resolve_query_data,
    queries_resolved
);

fn queries_resolved(on: bool, this: *const List, words: Words) -> u32 {
    let to = host_resource(words[4] as u64);
    if let Some(to) = &to {
        to.mark_gpu_written(WrittenBy::Copy);
    }
    record(on, this, RESOLVE_QUERY_DATA, words, |_| {
        let to = to.filter(|to| !to.title)?;
        let buffer = Buffer {
            address: to.address,
            desc: &to.desc,
        };
        // The count is a stack dword: its word's high half is old stack.
        let range = [words[2] as u32, words[3] as u32];
        let to = (words[4] as u64, buffer);
        let resolve = query_heap(words)?.resolve(range, to, words[5] as u64)?;
        Some(Command::ResolveQueries(resolve))
    })
}

handler!(
    /// Slot 61 (PC slot 59), `ExecuteIndirect(command signature, u32 max
    /// commands, argument buffer, u64 argument offset, count buffer, u64
    /// count offset)`. Every call run 182 logged, from frame 536, passes a
    /// signature of one 12-byte argument, one command and no count buffer.
    /// That form is served when the argument is a dispatch, as one
    /// `Command::DispatchIndirect`, which replay makes as slot 14's; or a
    /// mesh dispatch, as one `Command::DispatchMeshIndirect`, which replay
    /// makes as slot 129's. Each from the group counts replay reads in
    /// command order where the queue found them at the execute
    /// ([`indirect_argument`], [`mesh_argument`], docs/shader-draw-form.md
    /// §12.4 step 6, compute replay plan C6 and C7). The calls run 334
    /// logged from frame 4224 pass an indexed draw's argument in the same
    /// form: a draw, indexed or not, is recorded as one
    /// `Command::DrawIndirect`, which replay refuses by name (§12.4 step
    /// 81).
    execute_indirect,
    executed_indirect
);

/// `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW`.
const INDIRECT_DRAW: u32 = 0;
/// `D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED`.
const INDIRECT_DRAW_INDEXED: u32 = 1;
/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH`.
const INDIRECT_DISPATCH: u32 = 2;
/// The console's own dispatch argument type: its signature's stride is a
/// dispatch's 12 bytes, and nothing else is in it (run 184).
const INDIRECT_DISPATCH_CONSOLE: u32 = 105;
/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH`: the type of the mesh
/// pipelines' indirect calls, which pass the same one-command form.
const INDIRECT_DISPATCH_MESH: u32 = 10;

fn executed_indirect(on: bool, this: *const List, words: Words) -> u32 {
    let [signature, commands, arguments, offset, count] = [0, 1, 2, 3, 4].map(|i| words[i] as u64);
    record(on, this, EXECUTE_INDIRECT, words, |_| {
        let taken = commands == 1 && count == 0 && host_object(arguments, RESOURCE_KIND);
        taken.then_some(())?;
        match sole_argument(signature)? {
            // Its one argument is the draw, so the call binds nothing.
            kind @ (INDIRECT_DRAW | INDIRECT_DRAW_INDEXED) => Some(Command::DrawIndirect {
                arguments,
                offset,
                indexed: kind == INDIRECT_DRAW_INDEXED,
            }),
            INDIRECT_DISPATCH | INDIRECT_DISPATCH_CONSOLE => {
                Some(Command::DispatchIndirect { arguments, offset })
            }
            INDIRECT_DISPATCH_MESH => Some(Command::DispatchMeshIndirect {
                arguments,
                offset,
                buffer: host_resource(arguments)?.address,
            }),
            _ => None,
        }
    })
}

/// Indirect mesh arguments logged from the start of a run, with their
/// address, counts and mark: the evidence for the argument's layout and
/// whether the title's GPU writes it (docs/shader-draw-form.md §12.4 step
/// 6).
const MESH_ARGUMENTS_LOGGED: u32 = 16;
/// Indirect mesh arguments read so far, up to [`MESH_ARGUMENTS_LOGGED`].
static MESH_ARGUMENTS: AtomicU32 = AtomicU32::new(0);
/// Indirect mesh arguments not [0, 0, 0] logged past the first ones: the
/// first are read before any replayed dispatch wrote them, so a count a
/// dispatch wrote shows only here (compute replay plan D).
const NONZERO_MESH_ARGUMENTS_LOGGED: u32 = 32;
/// Such arguments logged so far, up to [`NONZERO_MESH_ARGUMENTS_LOGGED`].
static NONZERO_MESH_ARGUMENTS: AtomicU32 = AtomicU32::new(0);
/// Whether replay made a dispatch this run: until one is made nothing
/// replayed can have written an argument, so those past the first are not
/// read for the non-zero log.
static DISPATCH_MADE: AtomicBool = AtomicBool::new(false);

/// Notes that an execute's replay made `made` dispatches: once any is
/// made, indirect mesh arguments are read for the non-zero log.
pub(super) fn note_dispatches_made(made: u64) {
    if made > 0 {
        DISPATCH_MADE.store(true, Ordering::Relaxed);
    }
}

/// Whether an indirect mesh argument is read now, only to log it: one of
/// the `first` ones, or, once a dispatch was made this run, one that may
/// be logged as not [0, 0, 0] while `nonzero_logged` such are under their
/// cap.
fn read_to_log(first: bool, dispatch_made: bool, nonzero_logged: u32) -> bool {
    first || (dispatch_made && nonzero_logged < NONZERO_MESH_ARGUMENTS_LOGGED)
}

/// Whether an argument read as `groups` is logged as one not [0, 0, 0],
/// counted in `logged` up to [`NONZERO_MESH_ARGUMENTS_LOGGED`].
fn nonzero_logged(groups: [u32; 3], logged: &AtomicU32) -> bool {
    groups != [0; 3] && trace::take(logged, NONZERO_MESH_ARGUMENTS_LOGGED)
}

/// Indirect compute dispatch arguments logged from the start of a run, as
/// the mesh ones are: the group counts of the passes replay refuses, and
/// whether their buffers are GPU-written (docs/shader-draw-form.md §12.4
/// step 7).
const DISPATCH_ARGUMENTS_LOGGED: u32 = 32;
/// Indirect compute dispatch arguments logged so far, up to
/// [`DISPATCH_ARGUMENTS_LOGGED`].
static DISPATCH_ARGUMENTS: AtomicU32 = AtomicU32::new(0);

/// The group counts x, y, z an indirect dispatch's argument holds now, at
/// `offset` in the buffer resource object `arguments`, with where they lie
/// and the buffer; `None` when `arguments` is no buffer this module made,
/// the argument's bytes pass its width, or they cannot be read.
fn dispatch_argument(arguments: u64, offset: u64) -> Option<([u32; 3], u64, Arc<super::Resource>)> {
    let resource = host_resource(arguments)?;
    let buffer = Buffer {
        address: resource.address,
        desc: &resource.desc,
    };
    let at = buffer.at(offset, MESH_ARGUMENT_BYTES)?;
    let bytes = title_bytes(at, MESH_ARGUMENT_BYTES)?;
    let groups = [0, 1, 2].map(|i| u32_at(&bytes, i * std::mem::size_of::<u32>()));
    Some((groups, at, resource))
}

/// Logs `what`, an argument of `groups` at `at` in `resource`, with its
/// buffer's GPU-written mark.
fn log_argument(what: &str, groups: [u32; 3], at: u64, resource: &super::Resource) {
    eprintln!(
        "[graphics] frame {}: {what} at {at:#x}: {groups:?}, gpu written {}, marked by {}",
        trace::frame(),
        resource.gpu_written(),
        resource.written_by()
    );
}

/// Where an indirect dispatch's group counts lie, at `offset` in the
/// buffer resource object `arguments`, with what marked the buffer
/// GPU-written (compute replay plan C6), and the buffer; `None` when
/// `arguments` is no buffer this module made or the counts pass its
/// width. Nothing is read: replay reads the counts in command order.
pub(super) fn indirect_argument(
    arguments: u64,
    offset: u64,
) -> Option<(Argument, Arc<super::Resource>)> {
    let resource = host_resource(arguments)?;
    let buffer = Buffer {
        address: resource.address,
        desc: &resource.desc,
    };
    let argument = Argument {
        at: buffer.at(offset, MESH_ARGUMENT_BYTES)?,
        buffer: resource.address,
        writer: resource.writer(),
    };
    Some((argument, resource))
}

/// [`indirect_argument`] for an indirect mesh dispatch: its buffer is
/// noted for the compute root tables' log, once a buffer, and the first
/// [`MESH_ARGUMENTS_LOGGED`] are logged with what they hold now and their
/// mark, then, once a dispatch was made this run, those not [0, 0, 0] up
/// to [`NONZERO_MESH_ARGUMENTS_LOGGED`].
pub(super) fn mesh_argument(arguments: u64, offset: u64) -> Option<Argument> {
    let (argument, resource) = indirect_argument(arguments, offset)?;
    resource.note_mesh_arguments();
    let first = trace::take(&MESH_ARGUMENTS, MESH_ARGUMENTS_LOGGED);
    let dispatch_made = DISPATCH_MADE.load(Ordering::Relaxed);
    let nonzero = NONZERO_MESH_ARGUMENTS.load(Ordering::Relaxed);
    if read_to_log(first, dispatch_made, nonzero) {
        match dispatch_argument(arguments, offset) {
            Some((groups, at, resource)) => {
                if first || nonzero_logged(groups, &NONZERO_MESH_ARGUMENTS) {
                    log_argument("indirect mesh argument", groups, at, &resource)
                }
            }
            None if first => eprintln!(
                "[graphics] frame {}: indirect mesh argument at {:#x}: not read",
                trace::frame(),
                argument.at
            ),
            None => {}
        }
    }
    Some(argument)
}

/// Logs what an indirect compute dispatch's argument, at `offset` in the
/// buffer resource object `arguments`, holds now, for the first
/// [`DISPATCH_ARGUMENTS_LOGGED`] of a run; for one that cannot be read,
/// that it was not.
pub(super) fn log_dispatch_argument(arguments: u64, offset: u64) {
    if !trace::take(&DISPATCH_ARGUMENTS, DISPATCH_ARGUMENTS_LOGGED) {
        return;
    }
    match dispatch_argument(arguments, offset) {
        Some((groups, at, resource)) => {
            log_argument("indirect dispatch argument", groups, at, &resource)
        }
        None => eprintln!(
            "[graphics] frame {}: indirect dispatch argument at {offset:#x} in {arguments:#x}: \
             not read",
            trace::frame()
        ),
    }
}

/// Logs what an indirect compute dispatch of compute `program` (`None`:
/// no program bound) holds now at `offset` in the buffer resource object
/// `arguments`, and how its buffer was marked GPU-written, for a dispatch
/// the replayer logs (compute replay plan E): the cap is the replayer's
/// per program.
pub(super) fn log_program_dispatch_argument(program: Option<usize>, arguments: u64, offset: u64) {
    let program = program.map_or("none".to_string(), |p| p.to_string());
    match dispatch_argument(arguments, offset) {
        Some((groups, at, resource)) => log_argument(
            &format!("indirect dispatch argument of program {program}"),
            groups,
            at,
            &resource,
        ),
        None => eprintln!(
            "[graphics] frame {}: indirect dispatch argument of program {program} at {offset:#x} \
             in {arguments:#x}: not read",
            trace::frame()
        ),
    }
}

/// The argument type of `id` when it names a command signature this
/// module made with exactly one argument.
fn sole_argument(id: u64) -> Option<u32> {
    if !host_object(id, COMMAND_SIGNATURE_KIND) {
        return None;
    }
    // SAFETY: its vtable is the command signature's, so it is one made
    // here, alive for the process.
    let signature = unsafe { &*(id as *const CommandSignature) };
    match signature.arguments.as_deref()? {
        &[argument] => Some(argument),
        _ => None,
    }
}

/// The bytes slot 71 writes: one u32.
pub(super) const VALUE_BYTES: u64 = 4;

handler!(
    /// Slot 146, `Barrier(u32 group count, *const D3D12_BARRIER_GROUP)`
    /// (§9.2). Run 88 read the record shape at both call sites: one group
    /// per call, texture records 0x40 apart, the result never tested.
    /// Run 157 logged calls of two groups. A call of 1 to [`GROUPS_MAX`]
    /// groups is served: a buffer group as one `Command::BufferBarrier`,
    /// applied as nothing (`buffer_barriers`), a texture group as one
    /// `Command::Barrier`, in order; a global group, or any group
    /// not taken, leaves the call unserved and marks the list. A buffer
    /// record that gives unordered access marks its buffer as one the
    /// title's GPU may write (docs/shader-draw-form.md §12.4 step 6).
    barrier,
    barriers
);

fn barriers(on: bool, this: *const List, words: Words) -> u32 {
    let (groups, at) = (words[0] as u32, words[1] as u64);
    record(on, this, BARRIER, words, |r| {
        let bytes = counted(groups, GROUPS_MAX, GROUP_BYTES, at)?;
        // Every group is checked before any is recorded or counted.
        let mut taken = Vec::new();
        let mut buffer_records = 0;
        for group in bytes.chunks_exact(GROUP_BYTES) {
            let group = BarrierGroup::of(group)?;
            match group.kind {
                BUFFER_GROUP => {
                    let entries = buffer_barriers(group)?;
                    buffer_records += group.count;
                    taken.push((BUFFER_GROUP, group.count, entries));
                }
                TEXTURE_GROUP => taken.push((TEXTURE_GROUP, group.count, texture_barriers(group)?)),
                _ => return None,
            }
        }
        // One command per group, in order. A buffer group's entries are a
        // payload replay follows to know which buffers they open (compute
        // replay plan C6). With no room for them the group is still
        // recorded, with an empty span: replay then loses track of the
        // buffers only, not the textures' states.
        let mut commands = Vec::new();
        for (kind, records, bytes) in taken {
            commands.push(match kind {
                TEXTURE_GROUP => Command::Barrier(r.copy(&bytes).ok()?),
                _ => Command::BufferBarrier {
                    records,
                    entries: r.copy(&bytes).unwrap_or_default(),
                },
            });
        }
        with_run(|run| {
            count(
                &run.hatches,
                Hatch::BufferBarrierSkipped,
                buffer_records.into(),
            )
        });
        let last = commands.pop().unwrap_or(Command::BufferBarrier {
            records: 0,
            entries: Default::default(),
        });
        commands.into_iter().for_each(|c| r.push(c));
        Some(last)
    })
}

/// The records of a texture `group`, copied now (the title reuses its
/// records buffer for every call), when each is in the taken form on a
/// resource object this module made. Each copy holds its texture's counts,
/// of which replay knows only the address (docs/shader-draw-form.md §12.4
/// step 125).
fn texture_barriers(group: BarrierGroup) -> Option<Vec<u8>> {
    let bytes = counted(
        group.count,
        TEXTURE_BARRIERS_MAX,
        TEXTURE_BARRIER_BYTES,
        group.records,
    )?;
    let mut copied = Vec::with_capacity(bytes.len());
    for record in bytes.chunks_exact(TEXTURE_BARRIER_BYTES) {
        let barrier = TextureBarrier::of_record(record)?;
        let resource = host_resource(barrier.resource)?;
        let counts = Some(PartCounts::of(&resource_description(&resource.desc))?);
        copied.extend(TextureBarrier { counts, ..barrier }.to_record());
    }
    Some(copied)
}

/// The [`BufferEntry`] bytes of a buffer `group`'s records, when each
/// names a host resource object: they are applied as nothing and counted
/// `Hatch::BufferBarrierSkipped` once each by the caller, and the entries
/// kept for the log. Once all are taken, each record that gives unordered
/// access marks its buffer as one the title's GPU may write. A later group
/// that leaves the call unserved does not take the mark back: it only
/// refuses more.
fn buffer_barriers(group: BarrierGroup) -> Option<Vec<u8>> {
    let bytes = counted(
        group.count,
        BUFFER_BARRIERS_MAX,
        BUFFER_BARRIER_BYTES,
        group.records,
    )?;
    let mut written = Vec::new();
    let mut entries = Vec::with_capacity(group.count as usize * BUFFER_ENTRY_BYTES);
    for record in bytes.chunks_exact(BUFFER_BARRIER_BYTES) {
        let resource = host_resource(buffer_resource(record)?)?;
        entries.extend(BufferEntry::of_record(resource.address, record)?.to_bytes());
        if buffer_gpu_written(record) {
            written.push(resource);
        }
    }
    written
        .into_iter()
        .for_each(|r| r.mark_gpu_written(WrittenBy::Barrier));
    Some(entries)
}

handler!(
    /// Slot 26, `ResourceBarrier(u32 count, *const D3D12_RESOURCE_BARRIER)`
    /// (docs/shader-draw-form.md §12.4 step 71), in the one form every
    /// call site read passes: one unordered access barrier on every
    /// resource. None tests the result.
    resource_barrier,
    resource_barriers
);

fn resource_barriers(on: bool, this: *const List, words: Words) -> u32 {
    let record = title_bytes(words[1] as u64, RESOURCE_BARRIER_BYTES as u64);
    let fits = words[0] as u32 == 1 && record.is_some_and(|b| unordered_on_all(&b));
    if on && fits {
        // shortcut: applied as nothing, as every dispatch the host makes
        // ends in a barrier on each title region it wrote; record it as a
        // command once host work is made without one.
        with_run(|run| run.hatches.add(Hatch::BufferBarrierSkipped));
    }
    without_command(on, this, RESOURCE_BARRIER, words, fits)
}

#[cfg(test)]
mod tests {
    use super::super::tests::Method;
    use super::super::view::tests::{resource, resource_over};
    use super::super::{CLOSE, E_NOTIMPL, LIST_RESET_X, VTABLES};
    use super::*;
    use anaconda_memory::list::barrier::{
        ACCESS_AT, ACCESS_UNORDERED_ACCESS, RESOURCE_BARRIER_UAV,
    };
    use anaconda_memory::list::indirect::Writer;
    use anaconda_memory::list::replay::Unresolved;
    use anaconda_memory::list::target::fixture::{
        depth_desc, entry, render_target_desc, texture_desc, COLOR_FORMAT, DEPTH_FORMAT,
    };
    use anaconda_memory::list::target::{Target, TargetKind, DSV_TEXTURE2D};
    use anaconda_memory::list::{MeshGap, ARENA_BYTES_MAX};
    use anaconda_pipeline::root_signature::{Descriptor, Register};

    /// A list as the creator makes it, alive for the process.
    fn list() -> *const List {
        Box::leak(Box::new(List::new(Object::new(&VTABLES[LIST_KIND]))))
    }

    fn calls(slot: usize) -> u32 {
        super::super::tests::calls(LIST_KIND, slot)
    }

    /// `words` as a method's eight, the rest zero.
    fn w(words: &[usize]) -> Words {
        let mut all = [0; trace::ARGS];
        all[..words.len()].copy_from_slice(words);
        all
    }

    fn commands(this: *const List) -> Vec<Command> {
        // SAFETY: a list made by `list`.
        unsafe { &*this }.recording().commands().to_vec()
    }

    fn bytes(this: *const List, span: recorded::Span) -> Vec<u8> {
        // SAFETY: a list made by `list`.
        let list = unsafe { &*this };
        list.recording().bytes(span).unwrap().to_vec()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u32_bytes(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn address<T>(value: &T) -> usize {
        value as *const T as usize
    }

    #[test]
    fn unmarked_slots_are_whole_numbers_and_never_the_barrier() {
        assert_eq!(unmarked_slots(""), Ok(BTreeSet::new()));
        assert_eq!(
            unmarked_slots(" 24, 70 ,72"),
            Ok(BTreeSet::from([24, 70, 72]))
        );
        assert!(unmarked_slots("24,x").is_err());
        assert!(unmarked_slots("-1").is_err());
        assert!(unmarked_slots("70,146").unwrap_err().contains("146"));
    }

    #[test]
    fn viewports_and_scissors_are_recorded_with_their_bytes() {
        let l = list();
        let two = [[0.0f32, 0.0, 64.0, 32.0, 0.0, 1.0], [1.0; 6]];
        assert_eq!(viewports(true, l, w(&[2, address(&two)])), S_OK);
        let rect = [0i32, 0, 64, 32];
        assert_eq!(scissors(true, l, w(&[1, address(&rect)])), S_OK);
        let [Command::Viewports(v), Command::Scissors(s)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, v), f32_bytes(two.as_flattened()));
        let rect_bytes: Vec<u8> = rect.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(bytes(l, s), rect_bytes);
    }

    #[test]
    fn a_bad_count_or_a_null_pointer_is_not_served() {
        let l = list();
        let rects = [0i32; 4 * (VIEWPORTS_MAX as usize + 1)];
        let before = calls(RS_SET_SCISSOR_RECTS);
        assert_eq!(scissors(true, l, w(&[0, address(&rects)])), E_NOTIMPL);
        let past = VIEWPORTS_MAX as usize + 1;
        assert_eq!(scissors(true, l, w(&[past, address(&rects)])), E_NOTIMPL);
        assert_eq!(scissors(true, l, w(&[1, 0])), E_NOTIMPL);
        assert_eq!(viewports(true, l, w(&[1, 0])), E_NOTIMPL);
        assert_eq!(blend_factor(true, l, w(&[0])), E_NOTIMPL);
        assert!(calls(RS_SET_SCISSOR_RECTS) >= before + 3, "each is counted");
        assert!(commands(l).is_empty());
        // SAFETY: a list made by `list`.
        let mut r = unsafe { &*l }.recording();
        assert_eq!(r.copy(&[]).unwrap().start, 0, "no payload was kept");
    }

    #[test]
    fn the_blend_factor_is_recorded_with_its_bytes() {
        let l = list();
        let factor = [0.25f32, 0.5, 0.75, 1.0];
        assert_eq!(blend_factor(true, l, w(&[address(&factor)])), S_OK);
        let [Command::BlendFactor(span)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, span), f32_bytes(&factor));
    }

    #[test]
    fn a_pipeline_is_recorded_by_its_description_and_nothing_else_is() {
        let l = list();
        // The command is the pipeline's description number and whether
        // the host carries its state, both as the pipeline keeps them.
        let pipelines = [true, false].map(|state_carried| Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: Some(recorded::Pipeline {
                description: 7,
                state_carried,
                topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
                plan_changed: None,
                mesh: false,
                depth_unnamed: false,
                rectangle_cull_ignored: false,
            }),
            compute: false,
            program: None,
            mesh_gap: None,
        });
        for pipeline in &pipelines {
            let p: *const c_void = (pipeline as *const Pipeline).cast();
            assert_eq!(pipeline_state(true, l, w(&[p as usize])), S_OK);
        }
        let bound = pipelines.map(|p| Command::Pipeline(p.description.unwrap()));
        assert_eq!(commands(l), bound);
        let undescribed = Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: None,
            compute: false,
            program: None,
            mesh_gap: None,
        };
        let u: *const c_void = (&undescribed as *const Pipeline).cast();
        assert_eq!(pipeline_state(true, l, w(&[u as usize])), E_NOTIMPL);
        let not_one = Object::new(&VTABLES[LIST_KIND]);
        let n: *const c_void = (&not_one as *const Object).cast();
        assert_eq!(pipeline_state(true, l, w(&[n as usize])), E_NOTIMPL);
        assert_eq!(pipeline_state(true, l, w(&[0])), E_NOTIMPL);
        assert_eq!(commands(l)[..2], bound);
        assert_eq!(commands(l)[2..], [Command::NoPipeline; 3]);
    }

    #[test]
    fn a_compute_pipeline_is_served_as_its_program_or_an_unbind() {
        let l = list();
        let program = anaconda_memory::list::ComputePipeline {
            program: 3,
            form: anaconda_memory::list::ComputeForm::GroupShared,
            writes: anaconda_memory::list::ProgramWrites::Unknown,
            view_heap: false,
        };
        let mut write_slots = anaconda_pipeline::launch::WriteSlots::default();
        write_slots[0] = anaconda_pipeline::launch::SlotMask(0x10);
        let slots = anaconda_memory::list::ProgramSlots {
            write_slots,
            ..Default::default()
        };
        let [numbered, unread] = [Some((program, slots)), None].map(|program| Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: None,
            compute: true,
            program,
            mesh_gap: None,
        });
        for compute in [&numbered, &unread] {
            let c = compute as *const Pipeline as usize;
            assert_eq!(pipeline_state(true, l, w(&[c])), S_OK);
        }
        assert_eq!(
            commands(l),
            [Command::ComputePipeline(program), Command::NoPipeline]
        );
        // What its program's dispatches read is kept on the list.
        // SAFETY: a list made by `list`.
        let kept = unsafe { &*l }.recording().program_slots(3).copied();
        assert_eq!(kept, Some(slots));
        assert_eq!(
            marked(l),
            (0, None),
            "a compute pipeline does not mark the list"
        );
        // With recording off it stays unserved.
        let off = list();
        let c = &numbered as *const Pipeline as usize;
        assert_eq!(pipeline_state(false, off, w(&[c])), E_NOTIMPL);
    }

    #[test]
    fn a_mesh_pipeline_is_served_as_a_mesh_bind() {
        let gaps = [MeshGap::NoPixelShader, MeshGap::EntriesRefused];
        let [no_pixel, refused] = gaps.map(|gap| Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: None,
            compute: false,
            program: None,
            mesh_gap: Some(gap),
        });
        let l = list();
        for mesh in [&no_pixel, &refused] {
            let m = mesh as *const Pipeline as usize;
            assert_eq!(pipeline_state(true, l, w(&[m])), S_OK);
        }
        assert_eq!(commands(l), gaps.map(Command::MeshPipeline), "its gap");
        assert_eq!(marked(l), (0, None), "a mesh pipeline does not mark");
        let m = &no_pixel as *const Pipeline as usize;
        let off = list();
        assert_eq!(pipeline_state(false, off, w(&[m])), E_NOTIMPL);
        assert_eq!(marked(off).1, Some(SET_PIPELINE_STATE));
        // One with a description binds as it.
        let made = recorded::Pipeline {
            description: 7,
            state_carried: true,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: true,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        };
        let described = Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description: Some(made),
            compute: false,
            program: None,
            mesh_gap: None,
        };
        let l = list();
        let d = &described as *const Pipeline as usize;
        assert_eq!(pipeline_state(true, l, w(&[d])), S_OK);
        assert_eq!(commands(l), [Command::Pipeline(made)]);
    }

    #[test]
    fn a_mesh_dispatch_is_recorded_as_work_with_the_dispatch_rules() {
        let l = list();
        // The logged form: x, 1 and 1, then made-up leftover stack words.
        let logged = w(&[0x28, 1, 1, 7, 0x7fff, 7, 0, 0]);
        assert_eq!(dispatched_mesh(true, l, logged), S_OK);
        let max = DISPATCH_GROUPS_MAX as usize;
        assert_eq!(dispatched_mesh(true, l, w(&[max, 1, 1])), S_OK);
        let m = DISPATCH_GROUPS_MAX;
        assert_eq!(
            commands(l),
            [
                Command::DispatchMesh {
                    x: 0x28,
                    y: 1,
                    z: 1
                },
                Command::DispatchMesh { x: m, y: 1, z: 1 },
            ]
        );
        // SAFETY: a list made by `list`.
        assert_eq!(unsafe { &*l }.recording().work(), 2, "it is work");
        for words in [w(&[0, 1, 1]), w(&[1, 0, 1]), w(&[max + 1, 1, 1])] {
            let l = list();
            assert_eq!(dispatched_mesh(true, l, words), E_NOTIMPL, "{words:?}");
            assert_eq!(marked(l).1, Some(DISPATCH_MESH), "{words:?}");
        }
        let off = list();
        assert_eq!(dispatched_mesh(false, off, w(&[1, 1, 1])), E_NOTIMPL);
    }

    #[test]
    fn an_undescribed_pipeline_is_unserved_and_recorded_as_an_unbind() {
        let l = list();
        let described = recorded::Pipeline {
            description: 7,
            state_carried: true,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        };
        let [graphics, undescribed] = [Some(described), None].map(|description| Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description,
            compute: false,
            program: None,
            mesh_gap: None,
        });
        let address = |p: &Pipeline| p as *const Pipeline as usize;
        let before = calls(SET_PIPELINE_STATE);
        assert_eq!(pipeline_state(true, l, w(&[address(&graphics)])), S_OK);
        assert_eq!(
            pipeline_state(true, l, w(&[address(&undescribed)])),
            E_NOTIMPL
        );
        assert!(calls(SET_PIPELINE_STATE) > before, "counted unserved");
        assert_eq!(
            commands(l),
            [Command::Pipeline(described), Command::NoPipeline]
        );
        // With recording off, nothing is pushed, the unbind included.
        let off = list();
        assert_eq!(
            pipeline_state(false, off, w(&[address(&undescribed)])),
            E_NOTIMPL
        );
        assert_eq!(
            pipeline_state(false, off, w(&[address(&graphics)])),
            E_NOTIMPL
        );
        assert!(commands(off).is_empty());
    }

    /// A graphics pipeline with no description, and one described as
    /// `description`.
    fn undescribed_and_described(description: usize) -> [Pipeline; 2] {
        let described = recorded::Pipeline {
            description,
            state_carried: true,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        };
        [None, Some(described)].map(|description| Pipeline {
            object: Object::new(&VTABLES[PIPELINE_KIND]),
            description,
            compute: false,
            program: None,
            mesh_gap: None,
        })
    }

    #[test]
    fn an_undescribed_pipeline_does_not_mark_and_its_draws_are_refused_for_state() {
        let [undescribed, _] = undescribed_and_described(7);
        let l = list();
        let u = &undescribed as *const Pipeline as usize;
        assert_eq!(pipeline_state(true, l, w(&[u])), E_NOTIMPL);
        assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
        assert_eq!(marked(l), (0, None), "the unbind is recorded, not marked");
        // SAFETY: a list made by `list`.
        let r = unsafe { &*l }.recording();
        let executed = recorded::replay::refuse_all(&[&r]);
        assert_eq!(executed.draws_refused.of(Unresolved::State), 1);
    }

    #[test]
    fn a_described_bind_after_an_undescribed_one_draws_as_without_it() {
        let [undescribed, described] = undescribed_and_described(7);
        let refused = |binds: &[&Pipeline]| {
            let l = list();
            for p in binds {
                pipeline_state(true, l, w(&[*p as *const Pipeline as usize]));
            }
            assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
            // SAFETY: a list made by `list`.
            let r = unsafe { &*l }.recording();
            recorded::replay::refuse_all(&[&r]).draws_refused
        };
        let after_failed = refused(&[&undescribed, &described]);
        assert_eq!(after_failed.of(Unresolved::Marked), 0);
        assert_eq!(after_failed, refused(&[&described]));
    }

    /// How many times replay staled every open buffer of a list that
    /// opens a buffer for unordered access, then runs `call`, then, with
    /// `mark`, is marked at slot `slot`: a mark stales the open buffer
    /// once, so a check through this sees staling.
    fn open_buffer_staled(call: impl Fn(*const List), slot: usize, mark: bool) -> usize {
        use recorded::replay::{self, Refuses};
        /// Refuses all, and counts each time every open buffer was staled.
        #[derive(Default)]
        struct Staling(usize);
        impl replay::Host for Staling {
            fn draw(&mut self, d: &replay::Draw) -> Result<replay::Made, Unresolved> {
                Refuses.draw(d)
            }
            fn mesh(&mut self, m: &replay::MeshDraw) -> Result<replay::Made, Unresolved> {
                Refuses.mesh(m)
            }
            fn clear(&mut self, c: &replay::Clear) -> Result<(), Unresolved> {
                Refuses.clear(c)
            }
            fn barrier(&mut self, b: &replay::Barrier) -> Result<(), Unresolved> {
                Refuses.barrier(b)
            }
            fn clear_depth_stencil(
                &mut self,
                c: &replay::DepthStencilClear,
            ) -> Result<(), Unresolved> {
                Refuses.clear_depth_stencil(c)
            }
            fn staled_every_open(&mut self, _program: Option<usize>, _why: Unresolved) {
                self.0 += 1;
            }
        }
        /// A synthetic buffer address.
        const OPEN_BUFFER: u64 = 0x7000_2000;
        let l = list();
        {
            // SAFETY: a list made by `list`.
            let mut r = unsafe { &*l }.recording();
            let open = BufferEntry {
                address: OPEN_BUFFER,
                access: [0, ACCESS_UNORDERED_ACCESS],
            };
            let entries = r.copy(&open.to_bytes()).unwrap();
            r.push(Command::BufferBarrier {
                records: 1,
                entries,
            });
        }
        call(l);
        if mark {
            super::mark(l, slot);
        }
        // SAFETY: a list made by `list`.
        let r = unsafe { &*l }.recording();
        let mut host = Staling::default();
        replay::replay(&[&r], &mut host, &mut Default::default());
        host.0
    }

    #[test]
    fn an_undescribed_pipeline_leaves_an_open_buffer_fresh() {
        let [undescribed, _] = undescribed_and_described(7);
        let u = &undescribed as *const Pipeline as usize;
        let staled = |mark| {
            let bind = |l| assert_eq!(pipeline_state(true, l, w(&[u])), E_NOTIMPL);
            open_buffer_staled(bind, SET_PIPELINE_STATE, mark)
        };
        assert_eq!(staled(false), 0, "the failed bind stales nothing");
        // The check sees staling: a mark stales the open buffer.
        assert_eq!(staled(true), 1);
    }

    /// A descriptor holding a view of `kind` over a resource the host made,
    /// and the entry slot 50 or 52 copies for it.
    fn viewed(kind: TargetKind) -> ([u8; DESCRIPTOR_BYTES], Vec<u8>) {
        let (desc, view) = match kind {
            TargetKind::RenderTarget => (
                texture_desc(COLOR_FORMAT, 1, 1),
                render_target_desc(COLOR_FORMAT, 0),
            ),
            TargetKind::Depth => (
                texture_desc(DEPTH_FORMAT, 1, 1),
                depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0),
            ),
        };
        let made = resource(desc.clone()) as u64;
        let view = TargetView::checked(kind, made, &view, &desc).unwrap();
        (view.descriptor(), entry(&view, &desc))
    }

    #[test]
    fn an_entry_ends_with_its_resources_title_address() {
        const AT: u64 = 0x7f00_0000;
        let desc = texture_desc(COLOR_FORMAT, 1, 1);
        let view = render_target_desc(COLOR_FORMAT, 0);
        for (title, want) in [(true, AT), (false, 0)] {
            let made = resource_over(desc.clone(), AT, title) as u64;
            let kind = TargetKind::RenderTarget;
            let view = TargetView::checked(kind, made, &view, &desc).unwrap();
            let descriptor = view.descriptor();
            let entry = descriptor_entry(address(&descriptor) as u64);
            let bound = Target::bound(0, Some(&entry), kind).unwrap();
            assert_eq!(bound.address, want);
        }
    }

    #[test]
    fn render_targets_are_recorded_with_their_handles_views_and_depth() {
        let l = list();
        // Two descriptors in a row: a view the host made, then the title's
        // own words, which name none.
        let (first, first_entry) = viewed(TargetKind::RenderTarget);
        let mut descriptors = [first, [0; DESCRIPTOR_BYTES]];
        descriptors[1][..4].copy_from_slice(&0x0fu32.to_le_bytes());
        let (depth_descriptor, depth_entry) = viewed(TargetKind::Depth);
        let handles = [
            address(&descriptors[0]) as u64,
            address(&descriptors[1]) as u64,
        ];
        let depth = address(&depth_descriptor) as u64;
        let at = address(&handles);
        assert_eq!(
            render_targets(true, l, w(&[2, at, 0, address(&depth)])),
            S_OK
        );
        assert_eq!(render_targets(true, l, w(&[2, at, 1, 0])), S_OK);
        assert_eq!(
            render_targets(true, l, w(&[0, 0, 0, address(&depth)])),
            S_OK
        );
        let [Command::RenderTargets(two), Command::RenderTargets(range), Command::RenderTargets(depth_only)] =
            commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(
            (two.count, two.single_range, two.depth),
            (2, false, Some(depth))
        );
        let handle_bytes: Vec<u8> = handles.iter().flat_map(|h| h.to_le_bytes()).collect();
        assert_eq!(bytes(l, two.handles.unwrap()), handle_bytes);
        let mut entries = first_entry.clone();
        entries.extend([0; ENTRY_BYTES]);
        assert_eq!(bytes(l, two.views.unwrap()), entries);
        assert_eq!(bytes(l, two.depth_view.unwrap()), depth_entry);
        // A single range copies its first descriptor only.
        assert_eq!((range.single_range, range.depth), (true, None));
        assert_eq!(
            bytes(l, range.handles.unwrap()),
            handle_bytes[..CPU_HANDLE_BYTES]
        );
        assert_eq!(bytes(l, range.views.unwrap()), first_entry);
        assert_eq!((depth_only.count, depth_only.handles), (0, None));
        assert_eq!(depth_only.views, None);
        assert_eq!(bytes(l, depth_only.depth_view.unwrap()), depth_entry);
    }

    #[test]
    fn a_view_over_a_resource_the_host_did_not_make_is_copied_as_none() {
        let l = list();
        let made = TargetView::from_descriptor(&viewed(TargetKind::RenderTarget).0).unwrap();
        // The same record naming a word that is no resource object.
        let other = [0u64; 8];
        let forged = TargetView {
            resource: address(&other) as u64,
            ..made
        };
        let descriptor = forged.descriptor();
        let handle = address(&descriptor);
        assert_eq!(
            render_targets(true, l, w(&[1, address(&handle), 0, 0])),
            S_OK
        );
        let [Command::RenderTargets(one)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, one.views.unwrap()), [0; ENTRY_BYTES]);
        // A handle whose bytes cannot be read is copied as none too, and
        // the call is served: the replay decode refuses its draws.
        let null = 0u64;
        assert_eq!(render_targets(true, l, w(&[1, address(&null), 0, 0])), S_OK);
        assert_eq!(render_targets(true, l, w(&[0, 0, 0, address(&null)])), S_OK);
        let [_, Command::RenderTargets(unread), Command::RenderTargets(unread_depth)] =
            commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, unread.views.unwrap()), [0; ENTRY_BYTES]);
        assert_eq!(bytes(l, unread_depth.depth_view.unwrap()), [0; ENTRY_BYTES]);
    }

    #[test]
    fn bad_render_target_arguments_are_not_served() {
        let l = list();
        let handles = [0u64; RENDER_TARGETS_MAX as usize + 1];
        let at = address(&handles);
        let before = calls(OM_SET_RENDER_TARGETS);
        assert_eq!(
            render_targets(true, l, w(&[RENDER_TARGETS_MAX as usize + 1, at, 0, 0])),
            E_NOTIMPL
        );
        let past_in_one_range = RENDER_TARGETS_MAX as usize + 1;
        assert_eq!(
            render_targets(true, l, w(&[past_in_one_range, at, 1, 0])),
            E_NOTIMPL
        );
        assert_eq!(render_targets(true, l, w(&[1, 0, 0, 0])), E_NOTIMPL);
        assert_eq!(render_targets(true, l, w(&[1, at, 2, 0])), E_NOTIMPL);
        assert!(calls(OM_SET_RENDER_TARGETS) >= before + 4);
        assert!(commands(l).is_empty());
    }

    /// A heap as the creator makes it, of `heap_type` with `flags`,
    /// starting at a made-up address its type gives.
    fn heap(heap_type: u32, flags: u32) -> usize {
        let heap = Box::leak(Box::new(Heap {
            object: Object::new(&VTABLES[HEAP_KIND]),
            desc: [heap_type, HEAP_DESCRIPTORS, flags, 0],
            start: heap_start(heap_type),
        }));
        address(heap)
    }

    /// The descriptors of a heap [`heap`] makes.
    const HEAP_DESCRIPTORS: u32 = 3;

    /// The start [`heap`] gives a heap of `heap_type`.
    fn heap_start(heap_type: u32) -> u64 {
        0x7000_0000 + u64::from(heap_type) * 0x1000
    }

    #[test]
    fn descriptor_heaps_are_recorded_by_id_in_order() {
        let l = list();
        let (views, samplers) = (heap(0, SHADER_VISIBLE), heap(1, SHADER_VISIBLE));
        let both = [views, samplers];
        assert_eq!(descriptor_heaps(true, l, w(&[2, address(&both)])), S_OK);
        assert_eq!(descriptor_heaps(true, l, w(&[1, address(&both)])), S_OK);
        // The sampler heap alone binds no view heap.
        let samplers_only = [samplers];
        assert_eq!(
            descriptor_heaps(true, l, w(&[1, address(&samplers_only)])),
            S_OK
        );
        // The view heap's span: its start and its descriptors' bytes.
        let view_heap = Some(ViewHeap {
            start: heap_start(SHADER_HEAP_TYPES[0]),
            bytes: u64::from(HEAP_DESCRIPTORS) * DESCRIPTOR_BYTES as u64,
        });
        assert_eq!(
            commands(l),
            [
                Command::DescriptorHeaps {
                    ids: [Some(views as u64), Some(samplers as u64)],
                    view_heap,
                },
                Command::DescriptorHeaps {
                    ids: [Some(views as u64), None],
                    view_heap,
                },
                Command::DescriptorHeaps {
                    ids: [Some(samplers as u64), None],
                    view_heap: None,
                },
            ]
        );
    }

    #[test]
    fn bad_descriptor_heaps_are_not_served() {
        let l = list();
        let views = heap(0, SHADER_VISIBLE);
        let before = calls(SET_DESCRIPTOR_HEAPS);
        let refused: [[usize; 3]; 6] = [
            [views, views, 2],
            [views, heap(2, SHADER_VISIBLE), 2],
            [heap(1, 0), views, 1],
            [views, list() as usize, 2],
            [views, 0, 2],
            [views, heap(1, SHADER_VISIBLE), 3],
        ];
        for [a, b, count] in refused {
            let pair = [a, b];
            let words = w(&[count, address(&pair)]);
            assert_eq!(descriptor_heaps(true, l, words), E_NOTIMPL, "{count}");
        }
        assert_eq!(descriptor_heaps(true, l, w(&[0, 0])), E_NOTIMPL);
        assert_eq!(descriptor_heaps(true, l, w(&[1, 0])), E_NOTIMPL);
        assert!(calls(SET_DESCRIPTOR_HEAPS) >= before + 8);
        assert!(commands(l).is_empty());
    }

    #[test]
    fn root_signatures_are_recorded_by_id_and_nothing_else_is() {
        let l = list();
        let signature = Object::new(&VTABLES[ROOT_SIGNATURE_KIND]);
        let id = address(&signature);
        assert_eq!(graphics_root_signature(true, l, w(&[id])), S_OK);
        assert_eq!(compute_root_signature(true, l, w(&[id])), S_OK);
        let not_one = Object::new(&VTABLES[PIPELINE_KIND]);
        for words in [w(&[address(&not_one)]), w(&[0])] {
            assert_eq!(graphics_root_signature(true, l, words), E_NOTIMPL);
            assert_eq!(compute_root_signature(true, l, words), E_NOTIMPL);
        }
        assert_eq!(
            commands(l),
            [
                Command::GraphicsRootSignature(id as u64),
                Command::ComputeRootSignature(id as u64),
            ]
        );
    }

    /// A root signature as the creator makes it, its parameters
    /// `parameters`, alive for the process.
    fn typed_root_signature(parameters: Vec<ParameterKind>) -> usize {
        use anaconda_pipeline::root_signature::{Parameter, RootLayout, Version};
        let layout = RootLayout {
            version: Version::V1_0,
            flags: 0,
            parameters: parameters
                .into_iter()
                .map(|kind| Parameter {
                    kind,
                    visibility: 0,
                })
                .collect(),
            static_samplers: Vec::new(),
        };
        address(Box::leak(Box::new(RootSignature {
            object: Object::new(&VTABLES[ROOT_SIGNATURE_KIND]),
            layout: Some(layout),
        })))
    }

    fn constants(count: u32) -> ParameterKind {
        ParameterKind::Constants {
            register: Register { index: 0, space: 0 },
            count,
        }
    }

    /// A list with a root signature bound whose parameter 0 is a table and
    /// parameter 1 four root constants.
    fn with_constants() -> *const List {
        let l = list();
        let table = ParameterKind::Table(Vec::new());
        let signature = typed_root_signature(vec![table, constants(4)]);
        assert_eq!(graphics_root_signature(true, l, w(&[signature])), S_OK);
        l
    }

    #[test]
    fn root_constants_are_recorded_with_their_values() {
        let l = with_constants();
        let values = [0u32, 7, 9, 11];
        let at = address(&values);
        assert_eq!(graphics_root_constants(true, l, w(&[1, 3, at, 0])), S_OK);
        // The whole parameter; the stack words after the offset and the
        // offset's high dword are leftovers.
        let junk_high = 0xdead_beef_0000_0000;
        let words = w(&[1, 4, at, junk_high, 5, 6, 7, 8]);
        assert_eq!(graphics_root_constants(true, l, words), S_OK);
        let [_, Command::GraphicsRootConstants {
            index: 1,
            values: three,
        }, Command::GraphicsRootConstants {
            index: 1,
            values: four,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, three), u32_bytes(&values[..3]));
        assert_eq!(bytes(l, four), u32_bytes(&values));
    }

    #[test]
    fn compute_root_constants_are_checked_against_the_compute_signature() {
        // Run 182's forms: index 2, four values; index 1, one value; the
        // offset's high dword a leftover.
        let l = list();
        let table = ParameterKind::Table(Vec::new());
        let signature = typed_root_signature(vec![table, constants(1), constants(4)]);
        assert_eq!(compute_root_signature(true, l, w(&[signature])), S_OK);
        let values = [3u32, 5, 7, 9];
        let at = address(&values);
        assert_eq!(compute_root_constants(true, l, w(&[2, 4, at, 0])), S_OK);
        let words = w(&[1, 1, at, 0x1_0000_0000]);
        assert_eq!(compute_root_constants(true, l, words), S_OK);
        let [_, Command::ComputeRootConstants {
            index: 2,
            values: four,
        }, Command::ComputeRootConstants {
            index: 1,
            values: one,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, four), u32_bytes(&values));
        assert_eq!(bytes(l, one), u32_bytes(&values[..1]));
        assert_eq!(marked(l).1, None);
        // A table, more than the parameter holds, an offset.
        for words in [w(&[0, 1, at, 0]), w(&[1, 2, at, 0]), w(&[2, 4, at, 1])] {
            let l = list();
            assert_eq!(compute_root_signature(true, l, w(&[signature])), S_OK);
            assert_eq!(compute_root_constants(true, l, words), E_NOTIMPL);
            assert_eq!(marked(l).1, Some(SET_COMPUTE_ROOT_32BIT_CONSTANTS));
        }
        // Only a graphics root signature bound.
        let l = with_constants();
        assert_eq!(
            compute_root_constants(true, l, w(&[1, 1, at, 0])),
            E_NOTIMPL
        );
    }

    #[test]
    fn bad_root_constants_are_not_served_and_mark_the_list() {
        let values = [0u32; ROOT_CONSTANTS_MAX as usize + 1];
        let at = address(&values);
        let before = calls(SET_GRAPHICS_ROOT_32BIT_CONSTANTS);
        let refused = [
            // A table, an index past the signature, past the cap, too wide.
            w(&[0, 3, at, 0]),
            w(&[2, 3, at, 0]),
            w(&[ROOT_PARAMETERS_MAX as usize, 3, at, 0]),
            w(&[1 << 32 | 1, 3, at, 0]),
            // No constants, more than the parameter holds, a null pointer,
            // an offset.
            w(&[1, 0, at, 0]),
            w(&[1, 5, at, 0]),
            w(&[1, 3, 0, 0]),
            w(&[1, 3, at, 1]),
        ];
        for words in refused {
            let l = with_constants();
            assert_eq!(
                graphics_root_constants(true, l, words),
                E_NOTIMPL,
                "{words:?}"
            );
            assert_eq!(commands(l).len(), 1, "{words:?}");
            assert_eq!(marked(l).1, Some(SET_GRAPHICS_ROOT_32BIT_CONSTANTS));
        }
        // No graphics root signature bound, only a compute one.
        let l = list();
        let signature = typed_root_signature(vec![constants(4), constants(4)]);
        assert_eq!(compute_root_signature(true, l, w(&[signature])), S_OK);
        assert_eq!(
            graphics_root_constants(true, l, w(&[1, 3, at, 0])),
            E_NOTIMPL
        );
        // A signature whose blob was not read names no parameter.
        let unread = Box::leak(Box::new(RootSignature {
            object: Object::new(&VTABLES[ROOT_SIGNATURE_KIND]),
            layout: None,
        }));
        let l = list();
        assert_eq!(
            graphics_root_signature(true, l, w(&[address(unread)])),
            S_OK
        );
        assert_eq!(
            graphics_root_constants(true, l, w(&[1, 3, at, 0])),
            E_NOTIMPL
        );
        // A parameter as wide as the cap is taken, one past it is not.
        let l = list();
        let wide = typed_root_signature(vec![constants(ROOT_CONSTANTS_MAX + 1)]);
        assert_eq!(graphics_root_signature(true, l, w(&[wide])), S_OK);
        let max = ROOT_CONSTANTS_MAX as usize;
        assert_eq!(graphics_root_constants(true, l, w(&[0, max, at, 0])), S_OK);
        assert_eq!(
            graphics_root_constants(true, l, w(&[0, max + 1, at, 0])),
            E_NOTIMPL
        );
        assert!(calls(SET_GRAPHICS_ROOT_32BIT_CONSTANTS) >= before + 11);
    }

    #[test]
    fn a_whole_target_clear_is_recorded_with_its_colour() {
        let l = list();
        let color = [0.0f32, 0.25, 0.5, 1.0];
        let at = address(&color);
        let (descriptor, entry) = viewed(TargetKind::RenderTarget);
        let target = address(&descriptor);
        assert_eq!(clear_render_target(true, l, w(&[target, at, 0, 0])), S_OK);
        let [Command::ClearRenderTarget {
            handle,
            color: span,
            rects,
            view,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(handle, target as u64);
        assert_eq!(bytes(l, span), f32_bytes(&color));
        assert_eq!(rects.len, 0);
        assert_eq!(bytes(l, view), entry);
        let rect = [0i32, 0, 8, 8];
        for words in [
            w(&[0, at, 0, 0]),
            w(&[target, 0, 0, 0]),
            w(&[target, at, 1, address(&rect)]),
            w(&[target, at, 0, address(&rect)]),
            w(&[target, at, 1, 0]),
        ] {
            assert_eq!(clear_render_target(true, l, words), E_NOTIMPL);
        }
        assert_eq!(commands(l).len(), 1);
    }

    #[test]
    fn a_whole_target_depth_or_stencil_clear_is_recorded_with_its_values() {
        let (descriptor, entry) = viewed(TargetKind::Depth);
        let target = address(&descriptor);
        let one = 1f32.to_bits() as usize;
        // Run 184's form: the stencil word's upper bytes are leftovers.
        for (flags, depth) in [(2, 0), (1, one), (3, 0)] {
            let l = list();
            let words = w(&[target, flags, depth, 0xbf00_0105, 0, 0]);
            assert_eq!(clear_depth_stencil(true, l, words), S_OK);
            let clear = Command::ClearDepthStencil {
                handle: target as u64,
                flags: flags as u8,
                depth: depth as u32,
                stencil: 5,
                view: match commands(l)[..] {
                    [Command::ClearDepthStencil { view, .. }] => view,
                    _ => panic!("{:?}", commands(l)),
                },
            };
            assert_eq!(commands(l), [clear]);
            if let Command::ClearDepthStencil { view, .. } = clear {
                assert_eq!(bytes(l, view), entry);
            }
            assert_eq!(marked(l), (0, None));
        }
        let rect = [0i32, 0, 8, 8];
        let two = 2f32.to_bits() as usize;
        for (words, why) in [
            (w(&[0, 2, 0, 5]), "a null handle"),
            (w(&[target, 0, 0, 5]), "no flag"),
            (w(&[target, 4, 0, 5]), "another flag"),
            (w(&[target, 1, two, 5]), "a depth past 1"),
            (w(&[target, 2, 0, 5, 1, address(&rect)]), "a rectangle"),
            (w(&[target, 2, 0, 5, 0, address(&rect)]), "a stray pointer"),
        ] {
            let l = list();
            assert_eq!(clear_depth_stencil(true, l, words), E_NOTIMPL, "{why}");
            assert_eq!(marked(l).1, Some(CLEAR_DEPTH_STENCIL_VIEW), "{why}");
        }
    }

    #[test]
    fn a_draw_is_recorded_with_its_four_numbers() {
        let l = list();
        assert_eq!(draw(true, l, w(&[5, 1, 7, 0])), S_OK);
        // Only the low dword of the stack word is the title's.
        let junk_high = 0xdead_beef_0000_0002;
        assert_eq!(draw(true, l, w(&[6, 2, 4, junk_high])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::Draw {
                    vertices: 5,
                    instances: 1,
                    start_vertex: 7,
                    start_instance: 0,
                },
                Command::Draw {
                    vertices: 6,
                    instances: 2,
                    start_vertex: 4,
                    start_instance: 2,
                },
            ]
        );
    }

    #[test]
    fn an_indexed_draw_is_recorded_with_its_five_numbers() {
        let l = list();
        assert_eq!(draw_indexed(true, l, w(&[6, 1, 8, 0, 0])), S_OK);
        // The stack words' high dwords are old stack; the base vertex is
        // the low dword read as signed; the words after the fifth are
        // leftovers.
        let junk_high = 0xdead_beef_0000_0000;
        let minus_two = junk_high | 0xffff_fffe;
        let words = w(&[3, 2, 4, minus_two, junk_high | 5, 9, 9, 9]);
        assert_eq!(draw_indexed(true, l, words), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::DrawIndexed {
                    indices: 6,
                    instances: 1,
                    start_index: 8,
                    base_vertex: 0,
                    start_instance: 0,
                },
                Command::DrawIndexed {
                    indices: 3,
                    instances: 2,
                    start_index: 4,
                    base_vertex: -2,
                    start_instance: 5,
                },
            ]
        );
        // Recorded, it is work a reset counts.
        // SAFETY: a list made by `list`.
        assert_eq!(unsafe { &*l }.reset(), 2);
        // With recording off, it is unserved, counted and marks the list.
        let before = calls(DRAW_INDEXED_INSTANCED);
        assert_eq!(draw_indexed(false, l, w(&[6, 1, 8, 0, 0])), E_NOTIMPL);
        assert!(calls(DRAW_INDEXED_INSTANCED) > before);
        assert!(commands(l).is_empty());
        assert_eq!(marked(l).1, Some(DRAW_INDEXED_INSTANCED));
    }

    #[test]
    fn a_reset_counts_the_work_no_execute_took_and_only_once() {
        let l = list();
        // SAFETY: a list made by `list`.
        let typed = unsafe { &*l };
        let factor = [1.0f32; 4];
        assert_eq!(blend_factor(true, l, w(&[address(&factor)])), S_OK);
        for _ in 0..2 {
            assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        }
        assert_eq!(dispatched(true, l, w(&[3, 2, 1])), S_OK);
        // Unserved work was never recorded, so it is not counted here.
        assert_eq!(draw(false, l, w(&[6, 2, 4, 5])), E_NOTIMPL);
        assert_eq!(dispatched(true, l, w(&[0, 2, 1])), E_NOTIMPL);
        assert_eq!(typed.reset(), 3, "two draws and a dispatch");
        assert!(commands(l).is_empty());
        assert_eq!(typed.reset(), 0, "an empty recording drops nothing");

        // An execute counted this recording's work, so the reset does not;
        // work recorded after the execute is the reset's to count, and the
        // recording after that reset is on its own again.
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        typed.recording().mark_executed();
        assert_eq!(typed.reset(), 0);
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        typed.recording().mark_executed();
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        assert_eq!(dispatched(true, l, w(&[3, 2, 1])), S_OK);
        assert_eq!(typed.reset(), 2, "the work after the execute");
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        assert_eq!(typed.reset(), 1);

        let hatches = HatchTally::new();
        count_dropped(&hatches, 3);
        count_dropped(&hatches, 0);
        assert_eq!(hatches.get(Hatch::DrawDropped), 3);
    }

    #[test]
    fn the_lists_reset_counts_its_dropped_work_as_a_hatch() {
        let l = list();
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        assert_eq!(dispatched(true, l, w(&[3, 2, 1])), S_OK);
        let hatches = HatchTally::new();
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::DrawDropped), 2);
        assert!(commands(l).is_empty());
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::DrawDropped), 2, "nothing twice");
        // With no run current the reset still empties the recording.
        assert_eq!(draw(true, l, w(&[6, 2, 4, 5])), S_OK);
        clear(l);
        assert!(commands(l).is_empty());
    }

    #[test]
    fn a_value_write_is_recorded_for_its_one_form() {
        let l = list();
        let slots = [0u32; 2];
        let [at, next] = [0, 1].map(|i| &slots[i] as *const u32 as usize);
        // The stack word's high half is stale.
        let stale_high = 0x0000_0123_0000_0000;
        assert_eq!(value_written(true, l, w(&[at, 0x29])), S_OK);
        assert_eq!(
            value_written(true, l, w(&[next, u32::MAX as usize, 0, stale_high, 9])),
            S_OK
        );
        let write = |address: usize, value| Command::WriteValue {
            address: address as u64,
            value,
        };
        assert_eq!(commands(l), [write(at, 0x29), write(next, u32::MAX)]);
        assert_eq!(marked(l).1, None);
        let before = calls(WRITE_VALUE);
        for (words, why) in [
            (w(&[0, 1]), "a null address"),
            (w(&[at + 2, 1]), "a misaligned address"),
            (w(&[at, 1 << 32]), "a value past 32 bits"),
            (w(&[at, 1, 1]), "a third word"),
            (w(&[at, 1, 0, 1]), "a stack dword"),
        ] {
            let off = list();
            assert_eq!(value_written(true, off, words), E_NOTIMPL, "{why}");
            assert!(commands(off).is_empty(), "{why}");
            assert_eq!(marked(off).1, Some(WRITE_VALUE), "{why}");
        }
        assert!(calls(WRITE_VALUE) >= before + 5, "each is counted");
        // Off, it is unserved and marks the list.
        let off = list();
        assert_eq!(value_written(false, off, w(&[at, 1])), E_NOTIMPL);
        assert_eq!(marked(off).1, Some(WRITE_VALUE));
    }

    #[test]
    fn a_timestamp_is_recorded_for_its_one_form() {
        let l = list();
        let slot = 0u64;
        let at = &slot as *const u64 as usize;
        // The stack word's high half is stale.
        assert_eq!(
            timestamp_written(true, l, w(&[at, 0, 0, 0x0000_0123_0000_0001])),
            S_OK
        );
        assert_eq!(commands(l), [Command::Timestamp { address: at as u64 }]);
        assert_eq!(marked(l).1, None);
        for (words, why) in [
            (w(&[0, 0, 0, 1]), "a null address"),
            (w(&[at + 4, 0, 0, 1]), "a misaligned address"),
            (w(&[at, 1, 0, 1]), "a second word"),
            (w(&[at, 0, 0, 0]), "a stack word of 0"),
            (w(&[at, 0x254, 0x800, 1]), "a signal with a stack word of 1"),
            (w(&[at, 0x254, 0x400, 0]), "a signal with other flags"),
        ] {
            let off = list();
            assert_eq!(timestamp_written(true, off, words), E_NOTIMPL, "{why}");
            assert_eq!(marked(off).1, Some(WRITE_TIMESTAMP), "{why}");
        }
    }

    #[test]
    fn a_signal_is_recorded_with_its_value() {
        let l = list();
        let mut slot = 0u64;
        let at = &mut slot as *mut u64 as usize;
        // The stack word's high half is stale, as run 186's.
        let words = w(&[at, 0x254, 0x800, 0x0000_0015_0000_0000]);
        assert_eq!(timestamp_written(true, l, words), S_OK);
        let signal = Command::Signal {
            address: at as u64,
            value: 0x254,
        };
        assert_eq!(commands(l), [signal]);
        assert_eq!(marked(l).1, None);
    }

    #[test]
    fn a_wait_is_recorded_met_or_not_for_the_queue_to_check() {
        let l = list();
        let at = 0x1000;
        for (value, stack) in [(4, 1), (6, 0)] {
            assert_eq!(memory_waited(true, l, w(&[at, 7, value, stack])), S_OK);
        }
        let wait = |value| Command::Wait {
            address: at as u64,
            value,
        };
        assert_eq!(commands(l), [wait(4), wait(6)]);
        assert_eq!(marked(l).1, None);
        for (words, why) in [
            (w(&[at, 6, 5, 1]), "another compare"),
            (w(&[at, 7, 5, 2]), "a stack word of 2"),
            (w(&[at + 4, 7, 5, 1]), "a misaligned address"),
            (w(&[0, 7, 0, 1]), "a null address"),
        ] {
            let off = list();
            assert_eq!(memory_waited(true, off, words), E_NOTIMPL, "{why}");
            assert_eq!(marked(off).1, Some(WAIT_MEMORY), "{why}");
        }
    }

    #[test]
    fn a_reset_counts_the_value_writes_no_execute_took() {
        let l = list();
        // SAFETY: a list made by `list`.
        let typed = unsafe { &*l };
        let slot = 0u32;
        let at = &slot as *const u32 as usize;
        let hatches = HatchTally::new();
        assert_eq!(value_written(true, l, w(&[at, 1])), S_OK);
        typed.recording().mark_executed();
        assert_eq!(value_written(true, l, w(&[at, 2])), S_OK);
        assert_eq!(value_written(true, l, w(&[at, 3])), S_OK);
        cleared(&hatches, l);
        assert_eq!(
            hatches.get(Hatch::GraphicsNotServed),
            2,
            "after the execute"
        );
        assert_eq!(hatches.get(Hatch::DrawDropped), 0, "a write is not work");
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 2, "nothing twice");
    }

    /// A command signature as the creator makes it, with `arguments` read,
    /// by its address; alive for the process.
    fn signature(arguments: Option<Vec<u32>>) -> usize {
        let object = Object::new(&VTABLES[COMMAND_SIGNATURE_KIND]);
        address(Box::leak(Box::new(CommandSignature { object, arguments })))
    }

    #[test]
    fn an_indirect_dispatch_of_one_command_is_recorded() {
        let l = list();
        let dispatch = signature(Some(vec![INDIRECT_DISPATCH]));
        let arguments = resource(vec![0; super::super::RESOURCE_DESC_BYTES]);
        // Run 182's form: the stack words are leftovers.
        let words = w(&[dispatch, 1, arguments, 0x20, 0, 0, usize::MAX - 1, 7]);
        assert_eq!(executed_indirect(true, l, words), S_OK);
        let indirect = Command::DispatchIndirect {
            arguments: arguments as u64,
            offset: 0x20,
        };
        assert_eq!(commands(l), [indirect]);
        assert_eq!(marked(l), (0, None));
        // SAFETY: a list made by `list`.
        assert_eq!(unsafe { &*l }.recording().work(), 1, "it is work");
        let console = signature(Some(vec![INDIRECT_DISPATCH_CONSOLE]));
        let l = list();
        assert_eq!(
            executed_indirect(true, l, w(&[console, 1, arguments])),
            S_OK
        );
        assert_eq!(marked(l), (0, None), "the console's dispatch type");
        let mesh = signature(Some(vec![INDIRECT_DISPATCH_MESH]));
        let l = list();
        let words = w(&[mesh, 1, arguments, 0x40, 0, 0, 7, 0x7fff]);
        assert_eq!(executed_indirect(true, l, words), S_OK);
        let indirect = Command::DispatchMeshIndirect {
            arguments: arguments as u64,
            offset: 0x40,
            buffer: host_resource(arguments as u64).unwrap().address,
        };
        assert_eq!(commands(l), [indirect], "a mesh dispatch");
        let refused = [
            (
                w(&[
                    signature(Some(vec![INDIRECT_DISPATCH_MESH, 5])),
                    1,
                    arguments,
                ]),
                "a mesh dispatch and another argument",
            ),
            (w(&[mesh, 2, arguments]), "two mesh dispatches"),
            (w(&[signature(Some(vec![])), 1, arguments]), "no argument"),
            (
                w(&[signature(Some(vec![INDIRECT_DISPATCH, 5])), 1, arguments]),
                "two arguments",
            ),
            (w(&[signature(None), 1, arguments]), "arguments not read"),
            (w(&[arguments, 1, arguments]), "no signature"),
            (w(&[0, 1, arguments]), "a null signature"),
            (w(&[dispatch, 0, arguments]), "no command"),
            (w(&[dispatch, 2, arguments]), "two commands"),
            (w(&[dispatch, 1, arguments, 0, arguments]), "a count buffer"),
            (w(&[dispatch, 1, dispatch]), "no resource"),
            (w(&[dispatch, 1, 0]), "a null resource"),
        ];
        for (words, why) in refused {
            let l = list();
            assert_eq!(executed_indirect(true, l, words), E_NOTIMPL, "{why}");
            assert_eq!(marked(l).1, Some(EXECUTE_INDIRECT), "{why}");
        }
        let off = list();
        assert_eq!(executed_indirect(false, off, words), E_NOTIMPL);
        assert_eq!(
            marked(off).1,
            Some(EXECUTE_INDIRECT),
            "nothing while not recording"
        );
    }

    #[test]
    fn an_indirect_draw_of_one_command_is_recorded_and_marks_nothing() {
        let arguments = resource(vec![0; super::super::RESOURCE_DESC_BYTES]);
        for (kind, indexed) in [(INDIRECT_DRAW, false), (INDIRECT_DRAW_INDEXED, true)] {
            let one = signature(Some(vec![kind]));
            let l = list();
            // Run 334's form: the stack words past the count are leftovers.
            let words = w(&[one, 1, arguments, 0x30, 0, 0, 1, 0x7fff]);
            assert_eq!(executed_indirect(true, l, words), S_OK);
            let recorded = Command::DrawIndirect {
                arguments: arguments as u64,
                offset: 0x30,
                indexed,
            };
            assert_eq!(commands(l), [recorded]);
            assert_eq!(marked(l), (0, None), "the work after it is not marked");
            let two = signature(Some(vec![kind, kind]));
            let marks = [
                (w(&[one, 0, arguments]), "no command"),
                (w(&[one, 2, arguments]), "two commands"),
                (w(&[one, 1, arguments, 0, arguments]), "a count buffer"),
                (w(&[one, 1, one]), "no resource"),
                (w(&[one, 1, 0]), "a null resource"),
                (w(&[two, 1, arguments]), "two arguments"),
            ];
            for (words, why) in marks {
                let l = list();
                assert_eq!(executed_indirect(true, l, words), E_NOTIMPL, "{why}");
                assert_eq!(marked(l), (0, Some(EXECUTE_INDIRECT)), "{kind}: {why}");
                assert!(commands(l).is_empty(), "{kind}: {why}");
            }
            let off = list();
            assert_eq!(executed_indirect(false, off, words), E_NOTIMPL);
            assert_eq!(marked(off).1, Some(EXECUTE_INDIRECT), "not recording");
        }
        // Each other argument type of the PC, alone: buffer views, root
        // values, rays, and the incrementing constant, 11.
        for kind in (3..INDIRECT_DISPATCH_MESH).chain([11]) {
            let l = list();
            let words = w(&[signature(Some(vec![kind])), 1, arguments]);
            assert_eq!(executed_indirect(true, l, words), E_NOTIMPL, "{kind}");
            assert_eq!(marked(l).1, Some(EXECUTE_INDIRECT), "{kind}");
        }
    }

    #[test]
    fn a_dispatch_is_recorded_with_its_three_counts() {
        let l = list();
        let max = DISPATCH_GROUPS_MAX as usize;
        assert_eq!(dispatched(true, l, w(&[5, 3, 2])), S_OK);
        assert_eq!(dispatched(true, l, w(&[max, 1, max])), S_OK);
        // The stack words and the high dwords are not the title's.
        let junk_high = 0xdead_beef_0000_0007;
        assert_eq!(
            dispatched(true, l, w(&[junk_high, 1, 1, 9, 9, 9, 9, 9])),
            S_OK
        );
        let m = DISPATCH_GROUPS_MAX;
        assert_eq!(
            commands(l),
            [
                Command::Dispatch { x: 5, y: 3, z: 2 },
                Command::Dispatch { x: m, y: 1, z: m },
                Command::Dispatch { x: 7, y: 1, z: 1 },
            ]
        );
        let before = calls(DISPATCH);
        for words in [
            w(&[0, 1, 1]),
            w(&[1, 0, 1]),
            w(&[1, 1, 0]),
            w(&[max + 1, 1, 1]),
            w(&[1, max + 1, 1]),
            w(&[1, 1, max + 1]),
        ] {
            assert_eq!(dispatched(true, l, words), E_NOTIMPL, "{words:?}");
        }
        assert!(calls(DISPATCH) >= before + 6, "each is counted");
        assert_eq!(commands(l).len(), 3);
    }

    #[test]
    fn only_the_proven_topologies_are_recorded() {
        let l = list();
        let triangles = Topology::TRIANGLE_LIST_VALUE as usize;
        let rectangles = Topology::RECTANGLE_LIST_VALUE as usize;
        let strip = Topology::TRIANGLE_STRIP_VALUE as usize;
        assert_eq!(primitive_topology(true, l, w(&[triangles])), S_OK);
        // The other registers are leftovers.
        assert_eq!(primitive_topology(true, l, w(&[rectangles, 7, 9])), S_OK);
        assert_eq!(primitive_topology(true, l, w(&[strip])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::Topology(Topology::TriangleList),
                Command::Topology(Topology::RectangleList),
                Command::Topology(Topology::TriangleStrip),
            ]
        );
        let before = calls(IA_SET_PRIMITIVE_TOPOLOGY);
        // Undefined, points, lines, a line strip, and values past the
        // proven ones.
        for value in [0, 1, 2, 3, 7, 6, 0x10, 0x12, 0x13, 0x21, 0x100 + triangles] {
            assert_eq!(primitive_topology(true, l, w(&[value])), E_NOTIMPL);
        }
        assert!(calls(IA_SET_PRIMITIVE_TOPOLOGY) >= before + 11);
        // Each refused value unsets the topology, so no draw after it is
        // replayed with the one set before.
        assert_eq!(commands(l).len(), 3 + 11);
        assert_eq!(commands(l).last(), Some(&Command::NoTopology));
        assert_eq!(primitive_topology(false, l, w(&[3])), E_NOTIMPL);
        assert_eq!(commands(l).len(), 3 + 11, "nothing while not recording");
    }

    #[test]
    fn an_unserved_topology_is_kept_for_the_draws_after_it_until_reset() {
        let l = list();
        // SAFETY: a list made for the test, alive for the process.
        let unserved = || unsafe { &*l }.recording().unserved_topology;
        primitive_topology(true, l, w(&[3]));
        assert_eq!(unserved(), Some(3));
        let triangles = Topology::TRIANGLE_LIST_VALUE as usize;
        primitive_topology(true, l, w(&[triangles]));
        assert_eq!(unserved(), None, "a served value ends it");
        primitive_topology(true, l, w(&[6]));
        // SAFETY: as above.
        unsafe { &*l }.reset();
        assert_eq!(unserved(), None, "the reset ends it");
    }

    #[test]
    fn unserved_topologies_and_the_draws_after_them_are_logged_up_to_the_cap() {
        let l = list();
        // Other tests may take turns too, but none past the cap: after one
        // call more than the cap, each counter stands at it.
        for _ in 0..=trace::TOPOLOGIES_LOGGED {
            primitive_topology(true, l, w(&[3]));
            draw(true, l, w(&[3, 1, 0, 0]));
        }
        let taken = |counter: &std::sync::atomic::AtomicU32| {
            counter.load(std::sync::atomic::Ordering::Relaxed)
        };
        assert_eq!(taken(&trace::TOPOLOGY_VALUES), trace::TOPOLOGIES_LOGGED);
        assert_eq!(taken(&trace::TOPOLOGY_DRAWS), trace::TOPOLOGIES_LOGGED);
    }

    #[test]
    fn vertex_buffer_0_is_read_from_the_bound_view() {
        let mut r = Recording::new();
        assert_eq!(vertex_buffer_0(&r), None);
        let mut view = 0x1000u64.to_le_bytes().to_vec();
        view.extend(96u32.to_le_bytes());
        view.extend(12u32.to_le_bytes());
        let span = r.copy(&view).unwrap();
        r.push(Command::VertexBuffers {
            start: 0,
            count: 1,
            views: Some(span),
        });
        assert_eq!(vertex_buffer_0(&r), Some((0x1000, 12)));
    }

    #[test]
    fn a_compute_root_table_is_recorded_by_index_and_handle() {
        let l = list();
        let table = [0u8; 64];
        let at = address(&table);
        let last = ROOT_PARAMETERS_MAX as usize - 1;
        assert_eq!(compute_root_table(true, l, w(&[0, at])), S_OK);
        // r9 and the stack words are leftovers.
        assert_eq!(compute_root_table(true, l, w(&[last, at, 5, 6, 7])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::ComputeRootTable {
                    index: 0,
                    handle: at as u64
                },
                Command::ComputeRootTable {
                    index: last as u32,
                    handle: at as u64
                },
            ]
        );
        let before = calls(SET_COMPUTE_ROOT_DESCRIPTOR_TABLE);
        for words in [
            w(&[last + 1, at]),
            w(&[1 << 32, at]),
            w(&[usize::MAX, at]),
            w(&[0, 0]),
        ] {
            assert_eq!(compute_root_table(true, l, words), E_NOTIMPL, "{words:?}");
        }
        assert!(calls(SET_COMPUTE_ROOT_DESCRIPTOR_TABLE) >= before + 4);
        assert_eq!(commands(l).len(), 2);
    }

    #[test]
    fn a_graphics_root_table_is_recorded_by_index_and_handle() {
        let l = list();
        let table = [0u8; 64];
        let at = address(&table);
        let last = ROOT_PARAMETERS_MAX as usize - 1;
        assert_eq!(graphics_root_table(true, l, w(&[0, at])), S_OK);
        // r9 and the stack words are leftovers.
        assert_eq!(graphics_root_table(true, l, w(&[last, at, 5, 6, 7])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::GraphicsRootTable {
                    index: 0,
                    handle: at as u64
                },
                Command::GraphicsRootTable {
                    index: last as u32,
                    handle: at as u64
                },
            ]
        );
        let before = calls(SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE);
        for words in [
            w(&[last + 1, at]),
            w(&[1 << 32, at]),
            w(&[usize::MAX, at]),
            w(&[0, 0]),
        ] {
            assert_eq!(graphics_root_table(true, l, words), E_NOTIMPL, "{words:?}");
            assert_eq!(marked(l).1, Some(SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE));
        }
        assert!(calls(SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE) >= before + 4);
        assert_eq!(commands(l).len(), 2);
        // Recording off: unserved.
        let off = list();
        assert_eq!(graphics_root_table(false, off, w(&[0, at])), E_NOTIMPL);
        assert!(commands(off).is_empty());
    }

    #[test]
    fn a_graphics_root_view_is_recorded_by_index_and_address() {
        let l = list();
        let last = ROOT_PARAMETERS_MAX as usize - 1;
        assert_eq!(graphics_root_view(true, l, w(&[0, 0x7000_1000])), S_OK);
        // r9 and the stack words are leftovers; the address is a GPU
        // address, never read here.
        assert_eq!(graphics_root_view(true, l, w(&[last, 0x10, 1, 2, 3])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::GraphicsRootView {
                    index: 0,
                    address: 0x7000_1000,
                    kind: None
                },
                Command::GraphicsRootView {
                    index: last as u32,
                    address: 0x10,
                    kind: None
                },
            ]
        );
        let before = calls(SET_GRAPHICS_ROOT_VIEW);
        for words in [
            w(&[last + 1, 0x7000_1000]),
            w(&[1 << 32, 0x7000_1000]),
            w(&[0, 0]),
        ] {
            assert_eq!(graphics_root_view(true, l, words), E_NOTIMPL, "{words:?}");
        }
        assert!(calls(SET_GRAPHICS_ROOT_VIEW) >= before + 3);
        assert_eq!(commands(l).len(), 2);
    }

    fn root_view(kind: Descriptor) -> ParameterKind {
        ParameterKind::View {
            kind,
            register: Register { index: 0, space: 0 },
            flags: 0,
        }
    }

    /// The kind slot 44 records for a view at `index` on a list with
    /// `bind` bound first.
    fn view_kind(bind: impl FnOnce(*const List), index: usize) -> Option<Descriptor> {
        let l = list();
        bind(l);
        assert_eq!(graphics_root_view(true, l, w(&[index, 0x7000_1000])), S_OK);
        match commands(l).last() {
            Some(&Command::GraphicsRootView { kind, .. }) => kind,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_graphics_root_view_takes_its_kind_from_the_bound_root_signature() {
        let table = ParameterKind::Table(Vec::new());
        let signature = typed_root_signature(vec![
            root_view(Descriptor::Srv),
            root_view(Descriptor::Cbv),
            root_view(Descriptor::Uav),
            table,
            constants(4),
        ]);
        let graphics = |l| assert_eq!(graphics_root_signature(true, l, w(&[signature])), S_OK);
        let kinds = [
            Some(Descriptor::Srv),
            Some(Descriptor::Cbv),
            Some(Descriptor::Uav),
            None,
            None,
            // Past the signature's parameters.
            None,
        ];
        for (index, kind) in kinds.into_iter().enumerate() {
            assert_eq!(view_kind(graphics, index), kind, "parameter {index}");
        }
        // Only a graphics root signature names the parameter.
        let compute = |l| assert_eq!(compute_root_signature(true, l, w(&[signature])), S_OK);
        assert_eq!(view_kind(compute, 0), None, "a compute signature");
        assert_eq!(view_kind(|_| {}, 0), None, "no signature");
        // A signature whose blob was not read gives no kind.
        let unread = address(Box::leak(Box::new(RootSignature {
            object: Object::new(&VTABLES[ROOT_SIGNATURE_KIND]),
            layout: None,
        })));
        let unread = |l| assert_eq!(graphics_root_signature(true, l, w(&[unread])), S_OK);
        assert_eq!(view_kind(unread, 0), None, "an unread layout");
    }

    /// `views` as the title packs them: address, size, stride.
    fn view_bytes(views: &[(u64, u32, u32)]) -> Vec<u8> {
        views
            .iter()
            .flat_map(|&(at, size, stride)| {
                [
                    &at.to_le_bytes()[..],
                    &size.to_le_bytes(),
                    &stride.to_le_bytes(),
                ]
                .concat()
            })
            .collect()
    }

    #[test]
    fn vertex_buffers_are_recorded_with_their_views() {
        let l = list();
        let views = view_bytes(&[(0x1000, 96, 12), (0x2000, 64, 8)]);
        let at = views.as_ptr() as usize;
        assert_eq!(vertex_buffers(true, l, w(&[0, 2, at])), S_OK);
        let [Command::VertexBuffers {
            start: 0,
            count: 2,
            views: Some(span),
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, span), views);
    }

    #[test]
    fn bad_vertex_buffer_arguments_are_not_served() {
        let l = list();
        let slots = VERTEX_INPUT_SLOTS as usize;
        let views = vec![0u8; (slots + 1) * VERTEX_BUFFER_VIEW_BYTES];
        let at = views.as_ptr() as usize;
        let before = calls(IA_SET_VERTEX_BUFFERS);
        for words in [
            w(&[1, 1, at]),
            w(&[0, 0, at]),
            w(&[0, slots + 1, at]),
            w(&[0, 1, 0]),
        ] {
            assert_eq!(vertex_buffers(true, l, words), E_NOTIMPL, "{words:?}");
        }
        assert!(calls(IA_SET_VERTEX_BUFFERS) >= before + 4);
        assert!(commands(l).is_empty());
        assert_eq!(vertex_buffers(true, l, w(&[0, slots, at])), S_OK);
    }

    /// One region, 0x1000 to 0x1200, is tracked.
    fn region(address: u64) -> Option<(u64, u64)> {
        (0x1000..0x1200)
            .contains(&address)
            .then_some((0x1000, 0x200))
    }

    #[test]
    fn an_index_buffer_view_is_read_once_and_checked() {
        let view = view_bytes(&[(0x1100, 0x60, 0x39)]);
        let at = view.as_ptr() as u64;
        let buffer = IndexBuffer {
            address: 0x1100,
            size: 0x60,
            format: recorded::IndexFormat::R16,
        };
        assert_eq!(
            index_view(at, region),
            Some(Command::IndexBuffer(Some(buffer)))
        );
        assert_eq!(index_view(0, region), Some(Command::IndexBuffer(None)));
        let last = view_bytes(&[(0x1100, 0x100, 0x39)]);
        assert!(index_view(last.as_ptr() as u64, region).is_some());
        for (address, size, format) in [
            (0x1100, 0x60, 0x2a),
            (0x1100, 0x200, 0x39),
            (0x11ff, u32::MAX, 0x39),
            (0x1100, 0x60, 0x3e),
            (0x1100, 0x60, 0),
            (0x1100, 0, 0x39),
            (0x1200, 0x60, 0x39),
            (0, 0x60, 0x39),
        ] {
            let bad = view_bytes(&[(address, size, format)]);
            assert_eq!(
                index_view(bad.as_ptr() as u64, region),
                None,
                "{address:#x} {size:#x} {format:#x}"
            );
        }
    }

    #[test]
    fn a_null_index_buffer_view_is_recorded_as_an_unbind_and_others_mark() {
        let l = list();
        assert_eq!(index_buffer(true, l, w(&[0])), S_OK);
        assert_eq!(commands(l), [Command::IndexBuffer(None)]);
        // No run is current, so no region is tracked: a view is not served.
        let view = view_bytes(&[(0x1100, 0x60, 0x39)]);
        let before = calls(IA_SET_INDEX_BUFFER);
        assert_eq!(
            index_buffer(true, l, w(&[view.as_ptr() as usize])),
            E_NOTIMPL
        );
        assert!(calls(IA_SET_INDEX_BUFFER) > before);
        assert_eq!(commands(l).len(), 1);
        assert_eq!(marked(l).1, Some(IA_SET_INDEX_BUFFER));
    }

    #[test]
    fn with_recording_off_every_served_slot_is_unserved_and_counted() {
        // No run is current in a test, so the vtable's handlers find
        // recording off, as a run without `ANACONDA_DRAW_REPLAY` does.
        assert!(!records());
        let l = list();
        let this: *const Object = l.cast();
        let factor = [1.0f32; 4];
        let slot = |n: usize| VTABLES[LIST_KIND].0[n];
        for n in [
            DRAW_INSTANCED,
            DRAW_INDEXED_INSTANCED,
            RS_SET_VIEWPORTS,
            RS_SET_SCISSOR_RECTS,
            OM_SET_BLEND_FACTOR,
            SET_PIPELINE_STATE,
            OM_SET_RENDER_TARGETS,
            SET_DESCRIPTOR_HEAPS,
            SET_COMPUTE_ROOT_SIGNATURE,
            SET_GRAPHICS_ROOT_SIGNATURE,
            SET_GRAPHICS_ROOT_32BIT_CONSTANTS,
            SET_COMPUTE_ROOT_32BIT_CONSTANTS,
            IA_SET_VERTEX_BUFFERS,
            IA_SET_INDEX_BUFFER,
            CLEAR_RENDER_TARGET_VIEW,
            CLEAR_DEPTH_STENCIL_VIEW,
            DISPATCH,
            IA_SET_PRIMITIVE_TOPOLOGY,
            SET_COMPUTE_ROOT_DESCRIPTOR_TABLE,
            SET_GRAPHICS_ROOT_VIEW,
            WRITE_VALUE,
            COPY_BUFFER_REGION,
            COPY_TEXTURE_REGION,
            COPY_RESOURCE,
            BARRIER,
            RESOURCE_BARRIER,
            EXECUTE_INDIRECT,
            DISPATCH_MESH,
            OM_SET_STENCIL_REF,
            SET_DEPTH_BOUNDS,
            SET_PIPELINE_BIT,
            SET_STATE_BYTES,
            SET_SAMPLE_MASK,
            CLEAR_BRACKET,
            BEGIN_QUERY,
            END_QUERY,
            RESOLVE_QUERY_DATA,
        ] {
            let before = calls(n);
            // SAFETY: every served slot takes `this` and eight words; the
            // factor's address stands for any pointer.
            let f: Method = unsafe { std::mem::transmute(slot(n)) };
            let [a, b, c, s0, s1, s2, s3, s4] = w(&[1, address(&factor)]);
            assert_eq!(f(this, a, b, c, s0, s1, s2, s3, s4), E_NOTIMPL, "slot {n}");
            assert!(calls(n) > before, "slot {n} is counted");
        }
        // Only the lost barrier, which records no title work.
        assert_eq!(commands(l), [Command::LostBarrier]);
        assert_eq!(slot(DRAW_INSTANCED), draw_instanced as *const ());
        assert_eq!(
            slot(DRAW_INDEXED_INSTANCED),
            draw_indexed_instanced as *const ()
        );
        assert_eq!(slot(IA_SET_VERTEX_BUFFERS), set_vertex_buffers as *const ());
        assert_eq!(slot(IA_SET_INDEX_BUFFER), set_index_buffer as *const ());
        assert_eq!(slot(RS_SET_VIEWPORTS), set_viewports as *const ());
        assert_eq!(slot(RS_SET_SCISSOR_RECTS), set_scissor_rects as *const ());
        assert_eq!(slot(OM_SET_BLEND_FACTOR), set_blend_factor as *const ());
        assert_eq!(slot(SET_PIPELINE_STATE), set_pipeline_state as *const ());
        assert_eq!(slot(OM_SET_RENDER_TARGETS), set_render_targets as *const ());
        assert_eq!(
            slot(SET_DESCRIPTOR_HEAPS),
            set_descriptor_heaps as *const ()
        );
        assert_eq!(
            slot(SET_COMPUTE_ROOT_SIGNATURE),
            set_compute_root_signature as *const ()
        );
        assert_eq!(
            slot(SET_GRAPHICS_ROOT_SIGNATURE),
            set_graphics_root_signature as *const ()
        );
        assert_eq!(
            slot(SET_GRAPHICS_ROOT_32BIT_CONSTANTS),
            set_graphics_root_constants as *const ()
        );
        assert_eq!(
            slot(CLEAR_RENDER_TARGET_VIEW),
            clear_render_target_view as *const ()
        );
        assert_eq!(slot(DISPATCH), dispatch as *const ());
        assert_eq!(
            slot(IA_SET_PRIMITIVE_TOPOLOGY),
            set_primitive_topology as *const ()
        );
        assert_eq!(
            slot(SET_COMPUTE_ROOT_DESCRIPTOR_TABLE),
            set_compute_root_descriptor_table as *const ()
        );
        assert_eq!(
            slot(SET_GRAPHICS_ROOT_VIEW),
            set_graphics_root_view as *const ()
        );
        assert_eq!(slot(WRITE_VALUE), write_value as *const ());
        assert_eq!(slot(WRITE_TIMESTAMP), write_timestamp as *const ());
        assert_eq!(slot(WAIT_MEMORY), wait_memory as *const ());
        assert_eq!(slot(COPY_TEXTURE_REGION), copy_texture_region as *const ());
        assert_eq!(slot(COPY_RESOURCE), copy_resource as *const ());
        assert_eq!(slot(BARRIER), barrier as *const ());
        assert_eq!(slot(RESOURCE_BARRIER), resource_barrier as *const ());
        assert_eq!(slot(OM_SET_STENCIL_REF), set_stencil_ref as *const ());
        assert_eq!(slot(SET_DEPTH_BOUNDS), set_depth_bounds as *const ());
        assert_eq!(slot(SET_PIPELINE_BIT), set_pipeline_bit as *const ());
        assert_eq!(slot(SET_STATE_BYTES), set_state_bytes as *const ());
        assert_eq!(slot(SET_SAMPLE_MASK), set_sample_mask as *const ());
        assert_eq!(slot(CLEAR_BRACKET), clear_bracket as *const ());
        assert_eq!(slot(DISPATCH_MESH), dispatch_mesh as *const ());
        assert_eq!(slot(BEGIN_QUERY), begin_query as *const ());
        assert_eq!(slot(END_QUERY), end_query as *const ());
        assert_eq!(slot(RESOLVE_QUERY_DATA), resolve_query_data as *const ());
    }

    /// The draws `l`'s recording refuses for its mark, and its marking slot.
    fn marked(l: *const List) -> (u64, Option<usize>) {
        // SAFETY: a list made by `list`.
        let r = unsafe { &*l }.recording();
        let executed = recorded::replay::refuse_all(&[&r]);
        let why = recorded::replay::Unresolved::Marked;
        (
            executed.draws_refused.of(why),
            r.marked_before(r.commands().len()),
        )
    }

    #[test]
    fn a_failed_served_check_marks_the_recording_for_the_work_after_it() {
        let l = list();
        let draw_words = w(&[3, 1, 0, 0]);
        assert_eq!(graphics_root_view(true, l, w(&[0, 0x7000_1000])), S_OK);
        assert_eq!(draw(true, l, draw_words), S_OK);
        assert_eq!(marked(l), (0, None), "nothing is marked yet");
        // A null address is refused: the earlier view stays bound, so the
        // draw after it is refused for the mark.
        assert_eq!(graphics_root_view(true, l, w(&[0, 0])), E_NOTIMPL);
        assert_eq!(draw(true, l, draw_words), S_OK);
        assert_eq!(marked(l), (1, Some(SET_GRAPHICS_ROOT_VIEW)));
        // With recording off the call is unserved and marks the same way.
        let off = list();
        assert_eq!(blend_factor(false, off, w(&[0])), E_NOTIMPL);
        assert_eq!(marked(off).1, Some(OM_SET_BLEND_FACTOR));
    }

    #[test]
    fn a_stencil_reference_is_recorded_up_to_eight_bits() {
        let l = list();
        assert_eq!(stencil_ref(true, l, w(&[0])), S_OK);
        assert_eq!(stencil_ref(true, l, w(&[0xff])), S_OK);
        // Only the low dword is the title's.
        assert_eq!(stencil_ref(true, l, w(&[0xdead_0000_0007])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::StencilRef(0),
                Command::StencilRef(0xff),
                Command::StencilRef(7)
            ]
        );
        assert_eq!(marked(l), (0, None));
        assert_eq!(stencil_ref(true, l, w(&[0x100])), E_NOTIMPL);
        assert_eq!(marked(l).1, Some(OM_SET_STENCIL_REF));
    }

    #[test]
    fn depth_bounds_in_0_to_1_least_first_are_recorded() {
        let bits = |f: f32| f.to_bits() as usize;
        let l = list();
        assert_eq!(depth_bounds(true, l, w(&[bits(0.0), bits(1.0)])), S_OK);
        assert_eq!(depth_bounds(true, l, w(&[bits(0.25), bits(0.25)])), S_OK);
        assert_eq!(
            commands(l),
            [
                Command::DepthBounds([0, 0x3f80_0000]),
                Command::DepthBounds([0x3e80_0000; 2])
            ]
        );
        assert_eq!(marked(l), (0, None));
        for refused in [[0.5, 0.25], [-0.5, 1.0], [0.0, 2.0], [f32::NAN, 1.0]] {
            let l = list();
            let words = w(&[bits(refused[0]), bits(refused[1])]);
            assert_eq!(depth_bounds(true, l, words), E_NOTIMPL, "{refused:?}");
            assert_eq!(marked(l).1, Some(SET_DEPTH_BOUNDS));
        }
    }

    #[test]
    fn the_pre_draw_flush_is_served_for_its_logged_values_and_marks_otherwise() {
        let zeros = [0u32; 2];
        let draw_words = w(&[3, 1, 0, 0]);
        let served = |f: fn(bool, *const List, Words) -> u32, words: &[usize]| {
            let l = list();
            assert_eq!(f(true, l, w(words)), S_OK, "{words:x?}");
            assert_eq!(draw(true, l, draw_words), S_OK);
            assert_eq!(marked(l), (0, None), "{words:x?}");
            // SAFETY: a list made by `list`.
            assert!(
                unsafe { &*l }.recording().commands().len() == 1,
                "records nothing itself"
            );
        };
        let refused = |f: fn(bool, *const List, Words) -> u32, words: &[usize], slot: usize| {
            let l = list();
            assert_eq!(f(true, l, w(words)), E_NOTIMPL, "{words:x?}");
            assert_eq!(draw(true, l, draw_words), S_OK);
            assert_eq!(marked(l), (1, Some(slot)), "{words:x?}");
        };
        served(pipeline_bit, &[0]);
        refused(pipeline_bit, &[1], SET_PIPELINE_BIT);
        served(state_bytes, &[0, address(&zeros)]);
        refused(state_bytes, &[1, address(&zeros)], SET_STATE_BYTES);
        refused(state_bytes, &[0, address(&[0u32, 8])], SET_STATE_BYTES);
        refused(state_bytes, &[0, 0], SET_STATE_BYTES);
        served(bracket, &[2, 1]);
        served(bracket, &[2, 0]);
        refused(bracket, &[2, 2], CLEAR_BRACKET);
        refused(bracket, &[3, 1], CLEAR_BRACKET);
        // Recording off: unserved, as every served slot.
        let off = list();
        assert_eq!(depth_bounds(false, off, w(&[])), E_NOTIMPL);
        assert_eq!(marked(off).1, Some(SET_DEPTH_BOUNDS));
    }

    #[test]
    fn a_sample_mask_is_recorded_as_state_and_marks_nothing() {
        let l = list();
        assert_eq!(sample_mask(true, l, w(&[0xffff])), S_OK);
        assert_eq!(sample_mask(true, l, w(&[usize::MAX])), S_OK);
        assert_eq!(
            commands(l),
            [Command::SampleMask(0xffff), Command::SampleMask(u64::MAX)]
        );
        assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
        assert_eq!(marked(l), (0, None));
        // Recording off: unserved, as every served slot.
        let off = list();
        assert_eq!(sample_mask(false, off, w(&[0xffff])), E_NOTIMPL);
        assert_eq!(marked(off).1, Some(SET_SAMPLE_MASK));
    }

    #[test]
    fn a_sample_mask_leaves_an_open_buffer_fresh() {
        let staled = |mark| {
            let set = |l| assert_eq!(sample_mask(true, l, w(&[0xf0])), S_OK);
            open_buffer_staled(set, SET_SAMPLE_MASK, mark)
        };
        assert_eq!(
            staled(false),
            0,
            "a buffer open across the call is not stale"
        );
        // The check sees staling: a mark stales the open buffer.
        assert_eq!(staled(true), 1);
    }

    /// A list slot no handler serves.
    const UNSERVED: usize = 72;

    #[test]
    fn an_unserved_list_method_marks_the_recording() {
        let l = list();
        let this: *const Object = l.cast();
        // SAFETY: an unserved slot takes `this` and eight words.
        let unserved: Method = unsafe { std::mem::transmute(VTABLES[LIST_KIND].0[UNSERVED]) };
        assert_eq!(unserved(this, 0, 0, 0, 0, 0, 0, 0, 0), E_NOTIMPL);
        assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
        assert_eq!(marked(l), (1, Some(UNSERVED)));
        // The reset lifts the mark.
        // SAFETY: a list made by `list`.
        unsafe { &*l }.reset();
        assert_eq!(marked(l), (0, None));
    }

    #[test]
    fn close_keeps_the_recording_and_the_reset_clears_it() {
        let l = list();
        let factor = [1.0f32; 4];
        assert_eq!(blend_factor(true, l, w(&[address(&factor)])), S_OK);
        let this: *const c_void = l.cast();
        let call = |n: usize| {
            // SAFETY: close and the reset take only `this`.
            let f: extern "win64" fn(*const c_void) -> u32 =
                unsafe { std::mem::transmute(VTABLES[LIST_KIND].0[n]) };
            f(this)
        };
        // No other test resets a list, so the reset count is exact.
        let resets = calls(LIST_RESET_X);
        assert_eq!(call(CLOSE), S_OK);
        assert_eq!(commands(l).len(), 1);
        assert_eq!(calls(LIST_RESET_X), resets, "a close is not a reset");
        assert_eq!(call(LIST_RESET_X), S_OK);
        assert!(commands(l).is_empty());
        assert_eq!(calls(LIST_RESET_X), resets + 1);
    }
    /// A query heap as the creator makes it, alive for the process.
    fn query_heap_of(desc: Option<[u32; 3]>) -> usize {
        heap_of_kind(QUERY_HEAP_KIND, desc)
    }

    /// One whose vtable says it is an object of `kind`.
    fn heap_of_kind(kind: usize, desc: Option<[u32; 3]>) -> usize {
        let object = Object::new(&VTABLES[kind]);
        address(Box::leak(Box::new(QueryHeap { object, desc })))
    }

    /// A buffer of `bytes` in host memory, as a committed one is, alive
    /// for the process, and its address.
    fn committed_buffer(bytes: usize) -> (usize, u64) {
        let at = vec![0u8; bytes].leak().as_ptr() as u64;
        (resource_over(buffer_desc(bytes as u64), at, false), at)
    }

    /// Run 334's query heaps: 2,460 occlusion queries.
    const QUERY_HEAP_DESC: [u32; 3] = [0, 2460, 1];

    #[test]
    fn a_query_over_draws_is_recorded_and_its_results_are_resolved() {
        let heap = query_heap_of(Some(QUERY_HEAP_DESC));
        let (to, at) = committed_buffer(2460 * 8);
        let l = list();
        // The last words are leftovers, and the count's high half is stale.
        assert_eq!(query_begun(true, l, w(&[heap, 0, 7, 0x1234])), S_OK);
        assert_eq!(query_ended(true, l, w(&[heap, 0, 7, 0x660])), S_OK);
        let words = w(&[heap, 0, 7, 0xd_0000_0012, to, 0x10]);
        assert_eq!(queries_resolved(true, l, words), S_OK);
        let query = query::Query {
            heap: heap as u64,
            index: 7,
        };
        let resolve = query::Resolve {
            first: query,
            count: 0x12,
            buffer: to as u64,
            at: at + 0x10,
        };
        assert_eq!(
            commands(l),
            [
                Command::BeginQuery(query),
                Command::EndQuery(query),
                Command::ResolveQueries(resolve),
            ]
        );
        assert_eq!(marked(l), (0, None));
        // The CPU writes the results, out of order with replay.
        let writer = host_resource(to as u64).unwrap().writer();
        assert_eq!(writer, Writer::Copy);
    }

    #[test]
    fn a_query_call_that_is_not_served_marks_nothing() {
        let heap = query_heap_of(Some(QUERY_HEAP_DESC));
        let statistics = query_heap_of(Some([2, 4, 1]));
        let unread = query_heap_of(None);
        let other = heap_of_kind(HEAP_KIND, Some(QUERY_HEAP_DESC));
        let (to, to_at) = committed_buffer(64);
        let title = resource_over(buffer_desc(64), to_at, true);
        type Serve = fn(bool, *const List, Words) -> u32;
        let refused: [(Serve, &[usize], &str); 10] = [
            (query_begun, &[heap, 1, 0], "another type"),
            (query_begun, &[heap, 0, 2460], "past the heap"),
            (query_begun, &[statistics, 0, 0], "another heap"),
            (query_begun, &[unread, 0, 0], "a heap not described"),
            (query_begun, &[other, 0, 0], "no query heap"),
            (query_ended, &[heap, 0, 2460], "an end past the heap"),
            (queries_resolved, &[heap, 0, 0, 9, to, 0], "past the buffer"),
            (queries_resolved, &[heap, 0, 0, 1, title, 0], "title memory"),
            (queries_resolved, &[heap, 0, 0, 1, 0x1234, 0], "no buffer"),
            (query_ended, &[0, 0, 0], "nothing"),
        ];
        for (serve, words, why) in refused {
            let l = list();
            assert_eq!(serve(true, l, w(words)), E_NOTIMPL, "{why}");
            assert!(commands(l).is_empty(), "{why}");
            assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
            assert_eq!(marked(l), (0, None), "{why}");
        }
        // What the title's GPU would have written there is not known.
        let writer = host_resource(title as u64).unwrap().writer();
        assert_eq!(writer, Writer::Copy);
    }

    #[test]
    fn a_reset_counts_the_query_results_no_execute_took() {
        let heap = query_heap_of(Some(QUERY_HEAP_DESC));
        let (to, _) = committed_buffer(64);
        let l = list();
        let resolve = |count| queries_resolved(true, l, w(&[heap, 0, 0, count, to, 0]));
        let hatches = HatchTally::new();
        assert_eq!(resolve(4), S_OK);
        // SAFETY: a list made by `list`.
        unsafe { &*l }.recording().mark_executed();
        assert_eq!(resolve(2), S_OK);
        assert_eq!(resolve(1), S_OK);
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 3);
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 3, "nothing twice");
        assert_eq!(resolve(1), S_OK);
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 4);
    }

    /// A resource as the creator makes it, alive for the process.
    fn barrier_resource() -> u64 {
        resource(vec![0; super::super::RESOURCE_DESC_BYTES]) as u64
    }

    /// One texture barrier record in the PC layout on `resource`, flags 0,
    /// every subresource, from layout 6 to 2, with the counts of a
    /// [`barrier_resource`] as the api copies it.
    fn barrier_record(resource: u64) -> Vec<u8> {
        let barrier = TextureBarrier {
            resource,
            sync: [0x1000, 0x40],
            access: [0x80, 0x8],
            layout: [6, 2],
            range: anaconda_memory::list::barrier::ALL_SUBRESOURCES,
            counts: PartCounts::of(&resource_description(&[0; _])),
        };
        barrier.to_record().to_vec()
    }

    /// A barrier group's bytes: `kind`, `count`, then `records`.
    fn group(kind: u32, count: u32, records: usize) -> Vec<u8> {
        let mut g = u32_bytes(&[kind, count]);
        g.extend((records as u64).to_le_bytes());
        g
    }

    /// A buffer description of `width` bytes, as the device keeps it.
    fn buffer_desc(width: u64) -> Vec<u8> {
        let mut d = vec![0; super::super::RESOURCE_DESC_BYTES];
        d[..4].copy_from_slice(&1u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&width.to_le_bytes());
        d
    }

    #[test]
    fn a_buffer_copy_over_title_memory_is_recorded() {
        let (dst_bytes, src_bytes) = (vec![0u8; 0x100], vec![7u8; 0x200]);
        let over = |b: &Vec<u8>, title| {
            resource_over(buffer_desc(b.len() as u64), b.as_ptr() as u64, title)
        };
        let (dst, src) = (over(&dst_bytes, true), over(&src_bytes, true));
        let l = list();
        // Run 143's form: dst, dst offset, src, src offset, bytes.
        assert_eq!(copy(l, &[dst, 0x10, src, 0x80, 0x40]), S_OK);
        assert_eq!(
            commands(l),
            [Command::CopyBuffer(BufferCopy {
                dst: dst_bytes.as_ptr() as u64 + 0x10,
                src: src_bytes.as_ptr() as u64 + 0x80,
                bytes: 0x40,
            })]
        );
        assert_eq!(marked(l), (0, None));
        let texture = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let host = over(&dst_bytes, false);
        let refused: [(&[usize], &str); 5] = [
            (&[dst, 0, src, 0, 0], "no bytes"),
            (&[dst, 0xf0, src, 0, 0x20], "past dst"),
            (&[texture, 0, src, 0, 0x10], "a texture"),
            (&[host, 0, src, 0, 0x10], "host memory"),
            (&[dst, 0, 0x1234, 0, 0x10], "no object"),
        ];
        for (words, why) in refused {
            let l = list();
            assert_eq!(copy(l, words), E_NOTIMPL, "{why}");
            assert_eq!(marked(l).1, Some(COPY_BUFFER_REGION), "{why}");
        }
    }

    /// The texture copies `l` recorded.
    fn texture_copies(l: *const List) -> Vec<TextureCopy> {
        let copies = commands(l).into_iter().map(|command| match command {
            Command::CopyTexture { copied, textures } => {
                TextureCopy::of(&bytes(l, textures), copied).unwrap()
            }
            other => panic!("{other:?}"),
        });
        copies.collect()
    }

    /// A `D3D12_TEXTURE_COPY_LOCATION` of subresource `index` of `resource`.
    fn location(resource: usize, index: u32) -> Vec<u8> {
        let mut location = (resource as u64).to_le_bytes().to_vec();
        // The dword after the type is padding the title leaves stale.
        location.extend(u32_bytes(&[0, 0xcccc_cccc, index]));
        location
    }

    #[test]
    fn a_copy_into_a_texture_is_recorded_with_what_both_are() {
        let desc = |mips| texture_desc(COLOR_FORMAT, 1, mips);
        let dst = resource_over(desc(3), 0x12_0000, true);
        // A committed one: its memory is not where a T# names it.
        let src = resource_over(desc(1), 0x34_0000, false);
        let viewed = |resource: usize, address, mips| Viewed {
            resource: resource as u64,
            address,
            desc: desc(mips).try_into().unwrap(),
        };
        let copy = |copied| TextureCopy {
            dst: viewed(dst, 0x12_0000, 3),
            src: viewed(src, 0, 1),
            copied,
        };
        let l = list();
        // The words after the second are leftovers.
        assert_eq!(resource_copied(true, l, w(&[dst, src, 0x1234])), S_OK);
        let (to, from) = (location(dst, 2), location(src, 0));
        let region = |at: [usize; 3], boxed: usize| {
            let [x, y, z] = at;
            // The z's high half is old stack.
            let words = [address(&to[0]), x, y, z | 7 << 32, address(&from[0]), boxed];
            region_copied(true, l, w(&words))
        };
        assert_eq!(region([0; 3], 0), S_OK);
        assert_eq!(region([0, 0, 1], 0), S_OK);
        assert_eq!(region([0; 3], 0x1234), S_OK);
        let one = Copied::One { dst: 2, src: 0 };
        assert_eq!(
            texture_copies(l),
            [Copied::Whole, one, Copied::Part, Copied::Part].map(copy)
        );
        assert_eq!(marked(l), (0, None));
    }

    #[test]
    fn a_copy_that_is_not_into_a_live_texture_marks_its_list() {
        let texture = resource(texture_desc(COLOR_FORMAT, 1, 1));
        let buffer = resource(buffer_desc(0x100));
        for (ids, why) in [
            ([buffer, texture], "into a buffer"),
            ([0x1234, texture], "into no resource"),
            ([texture, 0x1234], "from no resource"),
        ] {
            let l = list();
            assert_eq!(resource_copied(true, l, w(&ids)), E_NOTIMPL, "{why}");
            assert_eq!(marked(l).1, Some(COPY_RESOURCE), "{why}");
            let [to, from] = ids.map(|id| location(id, 0));
            let words = [address(&to[0]), 0, 0, 0, address(&from[0]), 0];
            let l = list();
            assert_eq!(region_copied(true, l, w(&words)), E_NOTIMPL, "{why}");
            assert_eq!(marked(l).1, Some(COPY_TEXTURE_REGION), "{why}");
        }
        // No location.
        let l = list();
        assert_eq!(region_copied(true, l, w(&[0])), E_NOTIMPL);
        assert!(commands(l).is_empty());
        // One from a buffer is replay's to refuse.
        let l = list();
        assert_eq!(resource_copied(true, l, w(&[texture, buffer])), S_OK);
        assert_eq!(marked(l), (0, None));
    }

    #[test]
    fn a_reset_counts_the_texture_copies_no_execute_took() {
        let texture = || resource(texture_desc(COLOR_FORMAT, 1, 1));
        let (dst, src) = (texture(), texture());
        let l = list();
        let copied = || assert_eq!(resource_copied(true, l, w(&[dst, src])), S_OK);
        let hatches = HatchTally::new();
        copied();
        // SAFETY: a list made by `list`.
        unsafe { &*l }.recording().mark_executed();
        copied();
        copied();
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::CopySkipped), 2);
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::CopySkipped), 2, "nothing twice");
        copied();
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::CopySkipped), 3);
    }

    #[test]
    fn arguments_not_zero_are_logged_up_to_their_cap() {
        let logged = AtomicU32::new(0);
        assert!(!nonzero_logged([0, 0, 0], &logged));
        for n in 0..NONZERO_MESH_ARGUMENTS_LOGGED {
            assert!(nonzero_logged([0, 1, 1], &logged), "argument {n}");
            assert!(!nonzero_logged([0, 0, 0], &logged), "zeros are not counted");
        }
        assert!(!nonzero_logged([16, 1, 1], &logged), "past the cap");
    }

    #[test]
    fn arguments_past_the_first_are_read_only_once_a_dispatch_was_made() {
        assert!(
            read_to_log(true, false, 0),
            "the first, before any dispatch"
        );
        assert!(read_to_log(true, true, NONZERO_MESH_ARGUMENTS_LOGGED));
        assert!(!read_to_log(false, false, 0), "nothing replayed wrote it");
        assert!(read_to_log(false, true, 0));
        assert!(read_to_log(false, true, NONZERO_MESH_ARGUMENTS_LOGGED - 1));
        let full = NONZERO_MESH_ARGUMENTS_LOGGED;
        assert!(!read_to_log(false, true, full), "the log is full");
    }

    #[test]
    fn an_indirect_argument_is_found_in_its_buffer_with_its_mark() {
        let held = u32_bytes(&[0, 0, 5, 1, 1, 0xdead]);
        let width = held.len() as u64;
        let base = held.as_ptr() as u64;
        let buffer = resource_over(buffer_desc(width), base, true) as u64;
        let found = |at, writer| {
            Some(Argument {
                at,
                buffer: base,
                writer,
            })
        };
        assert_eq!(mesh_argument(buffer, 8), found(base + 8, Writer::Cpu));
        assert_eq!(mesh_argument(buffer, 12), found(base + 12, Writer::Cpu));
        assert_eq!(mesh_argument(buffer, 16), None, "past the width");
        assert_eq!(mesh_argument(buffer, u64::MAX), None, "wraps");
        let texture = resource(texture_desc(COLOR_FORMAT, 1, 1)) as u64;
        assert_eq!(mesh_argument(texture, 0), None, "not a buffer");
        let plain = [0u64; 4];
        assert_eq!(mesh_argument(plain.as_ptr() as u64, 0), None, "no resource");
        let resource = host_resource(buffer).unwrap();
        resource.mark_gpu_written(WrittenBy::Barrier);
        assert_eq!(mesh_argument(buffer, 8), found(base + 8, Writer::Barrier));
        // A copy's mark wins: it landed out of order.
        resource.mark_gpu_written(WrittenBy::Copy);
        let compute = indirect_argument(buffer, 8).map(|(a, _)| a);
        assert_eq!(compute, found(base + 8, Writer::Copy));
    }

    #[test]
    fn unordered_access_marks_a_buffer_and_a_copy_carries_the_mark() {
        let gpu_written = |resource: u64| host_resource(resource).unwrap().gpu_written();
        let written_by = |resource: u64| host_resource(resource).unwrap().written_by();
        let barred = |access: [u32; 2]| {
            let resource = barrier_resource();
            let mut record = buffer_record(resource);
            record[ACCESS_AT..ACCESS_AT + 8].copy_from_slice(&u32_bytes(&access));
            let g = group(BUFFER_GROUP, 1, record.as_ptr() as usize);
            assert_eq!(barriers(true, list(), w(&[1, g.as_ptr() as usize])), S_OK);
            let by = written_by(resource);
            assert_eq!(gpu_written(resource), by != "none", "{by}");
            by
        };
        let uav = ACCESS_UNORDERED_ACCESS;
        assert_eq!(barred([uav, 0x8]), "Barrier", "before");
        assert_eq!(barred([0x8, uav]), "Barrier", "after");
        assert_eq!(barred([0x80, 0x8]), "none", "neither");

        let held = [vec![0u8; 0x40], vec![0u8; 0x40], vec![0u8; 0x40]];
        let over = |b: &Vec<u8>| resource_over(buffer_desc(0x40), b.as_ptr() as u64, true);
        let [src, dst, refused_dst] = [0, 1, 2].map(|i| over(&held[i]));
        assert_eq!(copy(list(), &[dst, 0, src, 0, 4]), S_OK);
        assert!(!gpu_written(dst as u64), "from an unmarked buffer");
        host_resource(src as u64)
            .unwrap()
            .mark_gpu_written(WrittenBy::Barrier);
        // A copy that is not served carries nothing.
        assert_eq!(copy(list(), &[refused_dst, 0x3e, src, 0, 4]), E_NOTIMPL);
        assert!(!gpu_written(refused_dst as u64));
        assert_eq!(copy(list(), &[dst, 0, src, 0, 4]), S_OK);
        assert_eq!(written_by(dst as u64), "Copy", "from a marked buffer");
        // A buffer marked both ways names both.
        host_resource(dst as u64)
            .unwrap()
            .mark_gpu_written(WrittenBy::Barrier);
        assert_eq!(written_by(dst as u64), "Barrier and Copy");
    }

    /// Calls slot 15 on `l` with `words`, recording on.
    fn copy(l: *const List, words: &[usize]) -> u32 {
        buffer_copied(true, l, w(words))
    }

    /// One buffer barrier record in the PC layout on `resource`.
    fn buffer_record(resource: u64) -> Vec<u8> {
        let mut r = vec![0; BUFFER_BARRIER_BYTES];
        r[..16].copy_from_slice(&u32_bytes(&[0x1000, 0x40, 0x80, 0x8]));
        r[16..24].copy_from_slice(&resource.to_le_bytes());
        r[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
        r
    }

    #[test]
    fn a_buffer_barrier_group_is_served_as_nothing() {
        let l = list();
        let desc = vec![0; super::super::RESOURCE_DESC_BYTES];
        let at_title = resource_over(desc, 0xd659c4000, true) as u64;
        let records: Vec<u8> = (0..8)
            .flat_map(|n| buffer_record(if n == 0 { at_title } else { barrier_resource() }))
            .collect();
        let eight = group(BUFFER_GROUP, 8, records.as_ptr() as usize);
        assert_eq!(barriers(true, l, w(&[1, eight.as_ptr() as usize])), S_OK);
        let [Command::BufferBarrier {
            records: 8,
            entries,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        // Each record's buffer and access, kept for replay and the log.
        // SAFETY: a list made by `list`.
        let kept = unsafe { &*l }.recording().bytes(entries).unwrap().to_vec();
        assert_eq!(kept.len(), 8 * BUFFER_ENTRY_BYTES);
        let first = BufferEntry::of_bytes(&kept[..BUFFER_ENTRY_BYTES]).unwrap();
        assert_eq!(
            first,
            BufferEntry {
                address: 0xd659c4000,
                access: [0x80, 0x8]
            },
            "the buffer's title address, not its object"
        );
        assert_eq!(marked(l), (0, None));
        // Not a barrier record replay applies.
        // SAFETY: a list made by `list`.
        assert_eq!(unsafe { &*l }.recording().barriers(), 0);
        let null = buffer_record(0);
        let plain = [0u8; 64];
        let on_plain = buffer_record(plain.as_ptr() as u64);
        let refused = [
            group(BUFFER_GROUP, 0, records.as_ptr() as usize),
            group(
                BUFFER_GROUP,
                BUFFER_BARRIERS_MAX + 1,
                records.as_ptr() as usize,
            ),
            group(BUFFER_GROUP, 1, null.as_ptr() as usize),
            group(BUFFER_GROUP, 1, on_plain.as_ptr() as usize),
        ];
        for g in &refused {
            let l = list();
            assert_eq!(barriers(true, l, w(&[1, g.as_ptr() as usize])), E_NOTIMPL);
            assert_eq!(commands(l), [Command::LostBarrier]);
        }
    }

    #[test]
    fn a_call_of_several_groups_records_each_group() {
        // Run 157's form: a buffer group of 3, then a texture group; and a
        // second texture group after them.
        let buffers: Vec<u8> = (0..3)
            .flat_map(|_| buffer_record(barrier_resource()))
            .collect();
        let textures = [
            barrier_record(barrier_resource()),
            barrier_record(barrier_resource()),
        ]
        .concat();
        let groups = [
            group(BUFFER_GROUP, 3, buffers.as_ptr() as usize),
            group(TEXTURE_GROUP, 2, textures.as_ptr() as usize),
            group(TEXTURE_GROUP, 1, textures.as_ptr() as usize),
        ]
        .concat();
        let l = list();
        assert_eq!(barriers(true, l, w(&[3, groups.as_ptr() as usize])), S_OK);
        let [Command::BufferBarrier { records: 3, .. }, Command::Barrier(both), Command::Barrier(first)] =
            commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, both), textures);
        assert_eq!(bytes(l, first), textures[..TEXTURE_BARRIER_BYTES]);
        assert_eq!(marked(l), (0, None));
        // Buffer groups only: a command each.
        let two_buffers = [
            group(BUFFER_GROUP, 3, buffers.as_ptr() as usize),
            group(BUFFER_GROUP, 1, buffers.as_ptr() as usize),
        ]
        .concat();
        let l = list();
        let words = w(&[2, two_buffers.as_ptr() as usize]);
        assert_eq!(barriers(true, l, words), S_OK);
        let [Command::BufferBarrier { records: 3, .. }, Command::BufferBarrier { records: 1, .. }] =
            commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        // One group not taken leaves the whole call unserved.
        let global = [
            group(TEXTURE_GROUP, 1, textures.as_ptr() as usize),
            group(0, 1, textures.as_ptr() as usize),
        ]
        .concat();
        let l = list();
        let words = w(&[2, global.as_ptr() as usize]);
        assert_eq!(barriers(true, l, words), E_NOTIMPL);
        assert_eq!(commands(l), [Command::LostBarrier]);
    }

    #[test]
    fn buffer_barrier_entries_are_a_payload_and_need_room() {
        let buffers = buffer_record(barrier_resource());
        let textures = barrier_record(barrier_resource());
        let groups = [
            group(TEXTURE_GROUP, 1, textures.as_ptr() as usize),
            group(BUFFER_GROUP, 1, buffers.as_ptr() as usize),
        ]
        .concat();
        let filled = |room| {
            let l = list();
            let filler = vec![0; ARENA_BYTES_MAX - room];
            // SAFETY: a list made by `list`.
            unsafe { &*l }.recording().copy(&filler).unwrap();
            l
        };
        // Room for the texture record and no more: the call is still
        // served, its buffer group kept with no entries, so replay loses
        // track of the buffers only and the textures stay in step.
        let l = filled(TEXTURE_BARRIER_BYTES);
        assert_eq!(barriers(true, l, w(&[2, groups.as_ptr() as usize])), S_OK);
        let [Command::Barrier(texture), Command::BufferBarrier {
            records: 1,
            entries,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, texture), textures);
        assert_eq!(entries, recorded::Span::default());
        assert_eq!(marked(l), (0, None));
        // Room for both: the entries are kept in the arena.
        let l = filled(TEXTURE_BARRIER_BYTES + BUFFER_ENTRY_BYTES);
        assert_eq!(barriers(true, l, w(&[2, groups.as_ptr() as usize])), S_OK);
        let [Command::Barrier(texture), Command::BufferBarrier {
            records: 1,
            entries,
        }] = commands(l)[..]
        else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, texture), textures);
        assert_eq!(marked(l), (0, None));
        assert_eq!(bytes(l, entries).len(), BUFFER_ENTRY_BYTES);
    }

    #[test]
    fn a_call_of_ten_groups_and_long_groups_is_served() {
        // Run 182's form from frame 537: ten groups, texture and buffer in
        // turn, with up to 86 texture and 85 buffer records in a group.
        let buffers: Vec<u8> = (0..85)
            .flat_map(|_| buffer_record(barrier_resource()))
            .collect();
        let textures: Vec<u8> = (0..86)
            .flat_map(|_| barrier_record(barrier_resource()))
            .collect();
        let groups: Vec<u8> = (0..5)
            .flat_map(|_| {
                [
                    group(TEXTURE_GROUP, 86, textures.as_ptr() as usize),
                    group(BUFFER_GROUP, 85, buffers.as_ptr() as usize),
                ]
                .concat()
            })
            .collect();
        let l = list();
        assert_eq!(barriers(true, l, w(&[10, groups.as_ptr() as usize])), S_OK);
        assert_eq!(commands(l).len(), 10, "a command a group");
        for pair in commands(l).chunks_exact(2) {
            assert!(matches!(
                pair,
                [
                    Command::Barrier(_),
                    Command::BufferBarrier { records: 85, .. }
                ]
            ));
        }
        assert_eq!(marked(l), (0, None));
    }

    #[test]
    fn a_texture_barrier_group_is_recorded_with_its_records() {
        let l = list();
        let records = [
            barrier_record(barrier_resource()),
            barrier_record(barrier_resource()),
        ]
        .concat();
        let one = group(TEXTURE_GROUP, 1, records.as_ptr() as usize);
        let two = group(TEXTURE_GROUP, 2, records.as_ptr() as usize);
        // The stack words are leftovers.
        assert_eq!(
            barriers(true, l, w(&[1, one.as_ptr() as usize, 7, 9])),
            S_OK
        );
        assert_eq!(barriers(true, l, w(&[1, two.as_ptr() as usize])), S_OK);
        let [Command::Barrier(first), Command::Barrier(both)] = commands(l)[..] else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, first), records[..TEXTURE_BARRIER_BYTES]);
        assert_eq!(bytes(l, both), records);
        assert_eq!(marked(l), (0, None));
        // The cap itself is taken.
        let most: Vec<u8> = (0..TEXTURE_BARRIERS_MAX)
            .flat_map(|_| barrier_record(barrier_resource()))
            .collect();
        let capped = group(TEXTURE_GROUP, TEXTURE_BARRIERS_MAX, most.as_ptr() as usize);
        assert_eq!(barriers(true, l, w(&[1, capped.as_ptr() as usize])), S_OK);
        // A record on one subresource (run 96) is recorded as read.
        let mut part = barrier_record(barrier_resource());
        part[anaconda_memory::list::barrier::SUBRESOURCES_AT] = 0;
        let one = group(TEXTURE_GROUP, 1, part.as_ptr() as usize);
        assert_eq!(barriers(true, l, w(&[1, one.as_ptr() as usize])), S_OK);
        let Some(&Command::Barrier(span)) = commands(l).last() else {
            panic!("{:?}", commands(l));
        };
        assert_eq!(bytes(l, span), part);
        assert_eq!(marked(l), (0, None));
    }

    #[test]
    fn a_texture_barrier_is_recorded_with_the_counts_of_its_texture() {
        let texture = resource(texture_desc(COLOR_FORMAT, 6, 3)) as u64;
        let record = TextureBarrier::of_record(&barrier_record(texture)).unwrap();
        let counted = TextureBarrier {
            counts: PartCounts::of(&resource_description(
                &texture_desc(COLOR_FORMAT, 6, 3).try_into().unwrap(),
            )),
            ..record
        };
        // The title's padding, whatever it holds.
        for padding in [0, 0xcc] {
            let mut title = record.to_record();
            title[TEXTURE_BARRIER_BYTES - 4..].fill(padding);
            let l = list();
            let one = group(TEXTURE_GROUP, 1, title.as_ptr() as usize);
            assert_eq!(barriers(true, l, w(&[1, one.as_ptr() as usize])), S_OK);
            let [Command::Barrier(span)] = commands(l)[..] else {
                panic!("{:?}", commands(l));
            };
            assert_eq!(bytes(l, span), counted.to_record(), "{padding:#x}");
        }
    }

    #[test]
    fn every_other_barrier_form_is_unserved_and_marks_the_list() {
        let good = barrier_record(barrier_resource());
        let at = |bytes: &Vec<u8>| bytes.as_ptr() as usize;
        let past: Vec<u8> = (0..=TEXTURE_BARRIERS_MAX)
            .flat_map(|_| barrier_record(barrier_resource()))
            .collect();
        let mut flagged = good.clone();
        flagged[anaconda_memory::list::barrier::FLAGS_AT] = 2;
        let heap = Object::new(&VTABLES[HEAP_KIND]);
        let plain = [0u64; 8];
        // Each record lives to the end of the test: a group points at it.
        let null = barrier_record(0);
        let on_heap = barrier_record(address(&heap) as u64);
        let on_plain = barrier_record(address(&plain) as u64);
        let one = |records: &Vec<u8>| group(TEXTURE_GROUP, 1, at(records));
        let refused: Vec<(usize, Vec<u8>, &str)> = vec![
            (0, one(&good), "no groups"),
            (GROUPS_MAX as usize + 1, one(&good), "past the group cap"),
            (1, group(0, 1, at(&good)), "a global group"),
            (1, group(TEXTURE_GROUP, 0, at(&good)), "no records"),
            (
                1,
                group(TEXTURE_GROUP, TEXTURE_BARRIERS_MAX + 1, at(&past)),
                "past the cap",
            ),
            (1, group(TEXTURE_GROUP, 1, 0), "records unreadable"),
            (1, one(&flagged), "flags"),
            (1, one(&null), "a null resource"),
            (1, one(&on_heap), "a heap"),
            (1, one(&on_plain), "no object"),
        ];
        let before = calls(BARRIER);
        for (count, groups, why) in &refused {
            let l = list();
            let words = w(&[*count, groups.as_ptr() as usize]);
            assert_eq!(barriers(true, l, words), E_NOTIMPL, "{why}");
            // Lost: no resource is known to be in step after it.
            assert_eq!(commands(l), [Command::LostBarrier], "{why}");
            assert_eq!(marked(l).1, Some(BARRIER), "{why}");
        }
        let l = list();
        assert_eq!(
            barriers(true, l, w(&[1, 0])),
            E_NOTIMPL,
            "groups unreadable"
        );
        assert!(calls(BARRIER) > before + refused.len() as u32);
        // Off, the accepted form is unserved too.
        let off = list();
        let groups = one(&good);
        assert_eq!(
            barriers(false, off, w(&[1, groups.as_ptr() as usize])),
            E_NOTIMPL
        );
        assert_eq!(marked(off).1, Some(BARRIER));
    }

    /// Slot 26's record as its call sites build it: unordered access on
    /// every resource.
    fn unordered_record() -> Vec<u8> {
        let mut record = vec![0; RESOURCE_BARRIER_BYTES];
        record[..4].copy_from_slice(&RESOURCE_BARRIER_UAV.to_le_bytes());
        record
    }

    #[test]
    fn a_barrier_on_every_resource_is_counted_and_marks_nothing() {
        use anaconda_native::{with_current, RunContext};
        let record = unordered_record();
        // The third register and the stack words are leftovers.
        let words = w(&[1, record.as_ptr() as usize, 7, 9]);
        let hatches = Arc::new(HatchTally::new());
        let run = RunContext::new(0, Arc::clone(&hatches), None);
        let (l, before) = (list(), calls(RESOURCE_BARRIER));
        with_current(&run, || assert_eq!(resource_barriers(true, l, words), S_OK));
        assert_eq!(hatches.get(Hatch::BufferBarrierSkipped), 1);
        assert!(calls(RESOURCE_BARRIER) > before);
        assert_eq!(commands(l), [], "nothing would read a command");
        assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
        assert_eq!(marked(l), (0, None), "the draw after it is not refused");
    }

    #[test]
    fn every_other_resource_barrier_is_unserved_and_marks_the_list() {
        use anaconda_native::{with_current, RunContext};
        let good = [unordered_record(), unordered_record()].concat();
        let mut transition = good.clone();
        transition[..4].fill(0);
        let at = |bytes: &Vec<u8>| bytes.as_ptr() as usize;
        let hatches = Arc::new(HatchTally::new());
        let run = RunContext::new(0, Arc::clone(&hatches), None);
        for (on, count, records, why) in [
            (true, 0, at(&good), "no record"),
            (true, 2, at(&good), "two records"),
            (true, 1, 0, "a record not readable"),
            (true, 1, at(&transition), "another barrier"),
            (false, 1, at(&good), "recording off"),
        ] {
            let l = list();
            let served = with_current(&run, || resource_barriers(on, l, w(&[count, records])));
            assert_eq!(served, E_NOTIMPL, "{why}");
            assert_eq!(draw(true, l, w(&[3, 1, 0, 0])), S_OK);
            assert_eq!(marked(l), (1, Some(RESOURCE_BARRIER)), "{why}");
        }
        assert_eq!(hatches.get(Hatch::BufferBarrierSkipped), 0);
    }

    #[cfg(windows)]
    #[test]
    fn a_barrier_on_an_unreadable_resource_is_unserved() {
        // Without the read through the system, looking at the resource's
        // kind would fault.
        let l = list();
        let records = barrier_record(super::super::tests::reserved_page() as u64);
        let groups = group(TEXTURE_GROUP, 1, records.as_ptr() as usize);
        assert_eq!(
            barriers(true, l, w(&[1, groups.as_ptr() as usize])),
            E_NOTIMPL
        );
        assert_eq!(commands(l), [Command::LostBarrier]);
    }

    #[test]
    fn a_reset_counts_the_barriers_no_execute_took_and_only_once() {
        let l = list();
        // SAFETY: a list made by `list`.
        let typed = unsafe { &*l };
        let records = [
            barrier_record(barrier_resource()),
            barrier_record(barrier_resource()),
        ]
        .concat();
        let two = group(TEXTURE_GROUP, 2, records.as_ptr() as usize);
        let words = w(&[1, two.as_ptr() as usize]);
        let hatches = HatchTally::new();
        assert_eq!(barriers(true, l, words), S_OK);
        typed.recording().mark_executed();
        assert_eq!(barriers(true, l, words), S_OK);
        assert_eq!(barriers(true, l, words), S_OK);
        cleared(&hatches, l);
        assert_eq!(
            hatches.get(Hatch::BarrierNotApplied),
            4,
            "after the execute"
        );
        assert_eq!(hatches.get(Hatch::DrawDropped), 0, "a barrier is not work");
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
        cleared(&hatches, l);
        assert_eq!(hatches.get(Hatch::BarrierNotApplied), 4, "nothing twice");
    }
}
