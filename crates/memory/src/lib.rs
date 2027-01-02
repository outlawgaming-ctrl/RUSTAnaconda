//! `anaconda-memory`: the title's GPU memory, as pure logic (§2.1, §5
//! step 2).
//!
//! The title places GPU data itself, at addresses it chooses, and hands
//! those addresses to the GPU. Each GPU allocation becomes a host GPU
//! resource; [`AddressMap`] answers, for any title address, which resource
//! and which offset in it. The console maps one physical page at several
//! addresses, so the map is many-to-one: several title ranges may name the
//! same bytes of one resource.

use anaconda_pipeline::launch::{Launch, LaunchRefusal, StageMap};
use anaconda_pipeline::Carried;
use anaconda_wave::compute::GroupForm;
use anaconda_wave::image::{BufferSite, ImageUse};
use list::indirect::WrittenCounts;
use list::resolve::FetchFacts;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, TryLockError};

pub mod homes;
pub mod list;
pub mod pool;
pub mod reads;
pub mod sections;
mod text;
pub mod tiles;
pub mod touch;
pub mod twins;

pub use text::{
    shader_text_bytes, shed as shed_text, text_counts, KeptCode, Rebuild, ShaderText, TextCounts,
    TextId,
};

/// A host GPU resource, by the number its owner gave it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u64);

/// Where a title address lives: a resource and a byte offset in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub resource: ResourceId,
    pub offset: u64,
}

/// Why a range could not be mapped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MapError {
    /// The range has no bytes.
    Empty { start: u64 },
    /// The range runs past the end of the address space, or its offset
    /// past the end of the resource's.
    Overflow { start: u64, len: u64 },
    /// Part of the range is mapped already, by the range that starts at
    /// `existing.start`.
    Overlaps { start: u64, existing: Range<u64> },
}

impl fmt::Display for MapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MapError::Empty { start } => write!(f, "an empty range at {start:#x}"),
            MapError::Overflow { start, len } => {
                write!(
                    f,
                    "{len:#x} bytes at {start:#x} run past the end of the address space"
                )
            }
            MapError::Overlaps { start, existing } => write!(
                f,
                "the range at {start:#x} overlaps {:#x}..{:#x}, mapped already",
                existing.start, existing.end
            ),
        }
    }
}

impl std::error::Error for MapError {}

/// Where a run puts the title's GPU-visible memory: the host GPU side,
/// called from the console's allocation functions as the title commits.
pub trait GpuMemory: Send + Sync + fmt::Debug {
    /// Makes the `len` bytes the title committed at `address` a GPU
    /// resource, mapped in the run's address map, or says why not.
    fn commit(&self, address: u64, len: u64) -> Result<(), String>;

    /// The title allocated `section`, physical pages backed by one
    /// page-file section (docs/shader-draw-form.md §12.4 step 67.10).
    /// Nothing to do for a GPU that keys no pool.
    fn pool_section(&self, section: pool::Section) {
        let _ = section;
    }

    /// The host mapped `view` of the title's physical pages, whether the
    /// GPU may use it or not, so a GPU that keys the pool by page sees
    /// every alias (step 67.10). The default is the path before it: a
    /// GPU-visible view is a [`commit`](GpuMemory::commit), and any other
    /// is nothing to the GPU.
    fn pool_view(&self, view: pool::PoolView) -> Result<(), String> {
        if view.gpu_visible {
            self.commit(view.at, view.len)
        } else {
            Ok(())
        }
    }

    /// The host wrote `len` bytes at `offset` in pool page `page` with no
    /// view of the title's (step 67.10). Nothing to do for a GPU that
    /// keys no pool.
    fn pool_written(&self, page: u64, offset: u64, len: u64) {
        let _ = (page, offset, len);
    }

    /// Frees title memory with `free`, the host's free, decommit or unmap
    /// of the `len` bytes at `address` (with `len` 0 the whole allocation
    /// that starts there, as the host's `VirtualFree` takes them,
    /// [`freed`]), and gives its answer. No GPU resource stays open over
    /// the pages, or opens again over them, while they go; a region freed
    /// whole leaves the map once `free` succeeds, so a later commit there
    /// is mapped afresh.
    fn release(&self, address: u64, len: u64, free: &mut dyn FnMut() -> bool) -> bool {
        let _ = (address, len);
        free()
    }

    /// Card memory of at least `len` bytes that the CPU writes at the
    /// address returned, zeroed and committed for its life, homed in a GPU
    /// upload heap (docs/shader-draw-form.md §12.4 step 67.6); why not; or
    /// `None` when this GPU homes nothing.
    fn allocate(&self, len: u64) -> Option<Result<u64, homes::HomeKept>> {
        let _ = len;
        None
    }

    /// Whether this GPU homes title memory at all: a commit of the shape a
    /// home takes that the title did not declare write-combined is then
    /// counted as kept in system RAM.
    fn homes_memory(&self) -> bool {
        false
    }

    /// Counts the host's CPU read of `bytes` it found
    /// [`homed`](GpuMemory::homed): uncached, so slow (design §2.1).
    fn read_home(&self, bytes: u64) {
        let _ = bytes;
    }

    /// Whether `address` lies in memory [`allocate`](GpuMemory::allocate)
    /// gave and the title has not released.
    fn homed(&self, address: u64) -> bool {
        let _ = address;
        false
    }

    /// The base and length of the allocation that holds `address`: for a
    /// home ([`homed`](GpuMemory::homed)) the title's address and bytes,
    /// which the title's own frees and lengths rely on; otherwise the
    /// committed region's. `None` when no commit holds it or this GPU
    /// tracks none. Opens nothing.
    fn region(&self, address: u64) -> Option<(u64, u64)> {
        let _ = address;
        None
    }

    /// Makes a host graphics pipeline of `pipeline`'s draw entries
    /// (docs/shader-draw-form.md §8 step 6) and gives its number, the same
    /// number for the same description, or says why not; `None` when this
    /// GPU makes no draw pipelines. The GPU that holds the title's memory
    /// makes them, so their draws can read it.
    fn draw_pipeline(&self, pipeline: &DrawPipeline<'_>) -> Option<Result<usize, String>> {
        let _ = pipeline;
        None
    }

    /// Whether [`draw_pipeline`](GpuMemory::draw_pipeline) makes any: a
    /// graphics pipeline whose entries are not made is then one missing.
    fn makes_draw_pipelines(&self) -> bool {
        false
    }

    /// Whether the title's command lists are recorded for this GPU to
    /// replay (docs/shader-draw-form.md §9.5, §9.6; `ANACONDA_DRAW_REPLAY`).
    /// While it does not, list methods stay unserved and nothing is
    /// recorded.
    fn replays_lists(&self) -> bool {
        false
    }

    /// Whether the title's reserves are to be made write-watched
    /// (`MEM_WRITE_WATCH`), as the card-memory twins of its GPU memory
    /// need (docs/shader-draw-form.md §12.4 step 67.5): only once they are
    /// on and the device's probe has passed.
    fn watches_writes(&self) -> bool {
        false
    }

    /// The title's file reads can no longer be tracked
    /// ([`reads::Issued::Full`]): the OS may write such a read into title
    /// memory past its write watch, so no card-memory twin can be trusted
    /// from now on (docs/shader-draw-form.md §12.4 step 67.5b). Nothing to
    /// do for a GPU that keeps no twins.
    fn reads_unseen(&self) {}

    /// The title is about to issue a file read of `bytes` into `at`, with
    /// its `OVERLAPPED` at `overlapped` (0 for none): the read's id for
    /// [`read_returned`](GpuMemory::read_returned), or `None` when it is
    /// not tracked (no twins kept, or tracking stopped). Told before the OS
    /// call, so the twins list the span across every watch reset until the
    /// read has ended (docs/shader-draw-form.md §12.4 step 67.5b).
    fn read_issued(&self, at: u64, bytes: u64, overlapped: u64) -> Option<u64> {
        let _ = (at, bytes, overlapped);
        None
    }

    /// A file read the title issued was refused with `ERROR_NOACCESS`,
    /// which a write-protected page of the pool would cause
    /// (docs/shader-draw-form.md §12.4 step 67.11). Nothing to do for a
    /// GPU that protects no page.
    fn read_refused(&self) {}

    /// The read call of `id` returned: still `pending` (overlapped), or
    /// ended.
    fn read_returned(&self, id: u64, pending: bool) {
        let _ = (id, pending);
    }

    /// Replays the title's recorded `lists`, in order, and says what
    /// became of each draw, clear, dispatch, barrier and texture copy
    /// (docs/shader-draw-form.md §9.6). A GPU that replays nothing refuses
    /// them all. The GPU may still run them when it returns: what must
    /// wait for that goes to [`after_work`](GpuMemory::after_work).
    fn execute(&self, lists: &[&list::Recording]) -> list::replay::Executed {
        list::replay::refuse_all(lists)
    }

    /// For each resolve of the last [`execute`](GpuMemory::execute)'s
    /// lists, in order, what reads the results once the GPU has run them
    /// (docs/shader-draw-form.md §12.4 step 126); each is given once. One
    /// past the end is of queries nobody counted.
    fn query_results(&self) -> Vec<list::query::ReadSamples> {
        Vec::new()
    }

    /// Makes `action` once this GPU has run every list executed so far,
    /// after every action given before it (docs/shader-draw-form.md §12.4
    /// step 23): the title's value writes, timestamps, query results and
    /// fence signals, which the title must not see before the work they
    /// follow has run.
    /// `writes` names the title bytes the action writes, as (address,
    /// bytes): a free of other pages need not wait for it
    /// ([`release`](GpuMemory::release), §12.4 step 62). A GPU that runs
    /// nothing makes it at once.
    fn after_work(&self, writes: Vec<(u64, u64)>, action: Box<dyn FnOnce() + Send>) {
        let _ = writes;
        action();
    }

    /// Blocks until this GPU has run every list executed so far and every
    /// action given to [`after_work`](GpuMemory::after_work) before the
    /// call is made: title memory, the title's fences included, is then as
    /// the work so far left it. Never a spin. Returns what the stops of
    /// the lists it settled say that no execute has reported yet, for the
    /// caller to count as `Hatch::ShaderStopped`, `Hatch::GpuStepLimitHit`
    /// and `Hatch::QueryResultUnknown`.
    fn finish_work(&self) -> list::resolve::StopsRead {
        list::resolve::StopsRead::default()
    }

    /// What the present-like call reads back: the shown target's pixels,
    /// or why they could not be read (not an 8-bit RGBA target, or a host
    /// failure). `None` when this GPU shows no frame, or has drawn none
    /// yet.
    fn frame(&self) -> Option<Result<list::replay::Frame, String>> {
        None
    }

    /// What this GPU's replay has cost and holds so far in the run, for
    /// the run's measure line; `None` when it keeps no count.
    fn counters(&self) -> Option<HostCounters> {
        None
    }

    /// The title made a texture view over `viewed` (device methods 18, 19
    /// and 70), so a shader may now name it by a T#. Told on the title's thread
    /// at every such call, so it never waits for a replay in progress.
    /// Nothing to do for a GPU that replays nothing.
    fn texture_viewed(&self, viewed: &list::shader_view::Viewed) {
        let _ = viewed;
    }

    /// Lets go of what this GPU keeps for `released.resource` and its
    /// memory, then drops `released.keep`, once none of the work submitted
    /// so far can use either (docs/shader-draw-form.md §12.4 step 66).
    /// Never waits for the GPU on the calling thread. A GPU that replays
    /// nothing drops it at once.
    fn resource_released(&self, released: Released) {
        drop(released);
    }
}

/// A committed resource the title released for the last time
/// ([`GpuMemory::resource_released`]).
pub struct Released {
    /// The title's object, as recordings and views name it.
    pub resource: u64,
    /// Its host memory.
    pub address: u64,
    /// The bytes of that memory.
    pub bytes: u64,
    /// Dropping this frees the object's record and the memory.
    pub keep: Box<dyn Send>,
}

/// The committed resources the title released for good, kept until the
/// host GPU can let go of them (docs/shader-draw-form.md §12.4 step 66).
/// A list recorded before a release may be executed after it, against
/// D3D12's rules, and still name the resource; so one released since the
/// last execute is kept past the next one too, and let go only once that
/// execute has settled.
#[derive(Debug, Default)]
pub struct ReleaseQueue {
    /// Released since the last execute.
    since_execute: Vec<Released>,
    /// Released before the last execute: let go once it settles.
    before_execute: Vec<Released>,
}

impl ReleaseQueue {
    /// Keeps `released`.
    pub fn push(&mut self, released: Released) {
        self.since_execute.push(released);
    }

    /// At an execute, before its lists are replayed: those released since
    /// the last one may be named by them, so they wait for it.
    pub fn executing(&mut self) {
        self.before_execute.append(&mut self.since_execute);
    }

    /// Those that no execute since can name, to let go of once the last
    /// execute has settled.
    pub fn due(&mut self) -> Vec<Released> {
        std::mem::take(&mut self.before_execute)
    }
}

impl fmt::Debug for Released {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Released")
            .field("resource", &format_args!("{:#x}", self.resource))
            .field("address", &format_args!("{:#x}", self.address))
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// What a host GPU's replay has cost and holds so far in a run, for the
/// run's measure line (docs/shader-draw-form.md §12.4): each a running
/// total or read off a small structure, so gathering them walks no large
/// map. A count behind a lock that was held as the report ran is `None`,
/// said `busy`: the report at the time limit must end a run whose replay
/// is stuck, so it never waits on one ([`if_free`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostCounters {
    /// Host lists closed and submitted early so a dispatch could write a
    /// region the list's draws, or a dispatch's table of learned commits,
    /// read, or a dispatch or draw had room; `None` when the host could not
    /// read it without waiting.
    pub list_splits: Option<u64>,
    /// The indirect argument buffers replay follows and the refusals that
    /// staled them ([`WrittenCounts`]); `None` when the host could not
    /// read them without waiting.
    pub written: Option<WrittenCounts>,
    /// The waits for the GPU to run each execute's host lists; `None` when
    /// the host could not read them without waiting.
    pub gpu_waits: Option<GpuWaits>,
    /// The times a draw was given the regions its tables, their buffers and
    /// the view heap are in, or refused by them (docs/shader-draw-form.md
    /// §12.4 steps 93 and 104); `None` when the host could not read it
    /// without waiting.
    pub draw_regions: Option<StageTime>,
    /// The times the T# of an image a draw or dispatch names was found in
    /// title memory and read, or refused, its texture not counted
    /// (docs/shader-draw-form.md §12.4 step 108); `None` as the one before.
    pub t_sharps: Option<StageTime>,
    /// The title's frees of GPU-visible memory and what they waited for
    /// (docs/shader-draw-form.md §12.4 step 62).
    pub releases: ReleaseCounts,
    /// The compile workers' queue and time, and the draw pipelines'
    /// compile counts ([`CompileCounts`]).
    pub compile: CompileCounts,
    /// The bytes the draw pipelines' keys hold; `None` when a pipeline was
    /// being made.
    pub key_bytes: Option<KeyBytes>,
    /// The card-memory twins of title memory and their copies
    /// (docs/shader-draw-form.md §12.4 step 67.5); `None` when twins are
    /// off.
    pub twins: Option<twins::TwinsSeen>,
    /// The upload homes of title memory (docs/shader-draw-form.md §12.4
    /// step 67.6); `None` when homes are off.
    pub homes: Option<homes::HomesSeen>,
    /// The title's physical pool keyed by chunk (docs/shader-draw-form.md
    /// §12.4 step 67.10); `None` when it is not keyed.
    pub pool: Option<pool::PoolSeen>,
}

/// How long a stage of the shader compile work, or the host's work in a
/// call of the title's (step 69), took in a run: how many times it ended,
/// its total time and its longest, with any time a compile stage is in now
/// added, so one that never ends still shows
/// (docs/shader-draw-form.md §12.4 step 39).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageTime {
    /// Times it ended.
    pub count: u64,
    /// Its total time.
    pub total: std::time::Duration,
    /// The longest one.
    pub longest: std::time::Duration,
}

impl StageTime {
    /// Counts one ended stage that took `took`.
    pub fn add(&mut self, took: std::time::Duration) {
        self.count += 1;
        self.total += took;
        self.longest = self.longest.max(took);
    }
}

impl fmt::Display for StageTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} totalling {} ms, longest {} ms",
            self.count,
            self.total.as_millis(),
            self.longest.as_millis()
        )
    }
}

/// The shader compile work of a run so far, for its measure line
/// (docs/shader-draw-form.md §12.4 step 39): the workers' queue split by
/// class and compiler, the workers' time by stage, and the draw
/// pipelines' counts, which decide what to build next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileCounts {
    /// Entries queued now: compute entries DXC compiles, compute entries
    /// FXC compiles, draw entries DXC compiles, draw entries FXC compiles.
    pub queued: [usize; 4],
    /// Entries queued now that are urgent: what a mesh draw waits on, the
    /// entries of refused plain draws (docs/shader-draw-form.md §12.4 step
    /// 70) and the graphics states queued (step 105), which `queued` counts
    /// as draw entries, a DXC one when DXC compiled any of their entries.
    pub queued_urgent: usize,
    /// Of those, the entries in the two mesh tiers: what a refused mesh
    /// dispatch waits on (docs/shader-draw-form.md §12.4 step 51).
    pub queued_wanted: usize,
    /// Entries queued now in the wide tier: the wide compute entries of
    /// programs a made dispatch ran short of regions on
    /// (docs/shader-draw-form.md §12.4 step 56).
    pub queued_wide: usize,
    /// The longest an entry waited, or has waited, in the queue.
    pub longest_wait: std::time::Duration,
    /// Bytes of text the queued entries compile (§12.4 step 66).
    pub queued_text_bytes: usize,
    /// The compile workers' time lowering a compute entry, in FXC, in DXC,
    /// in the driver (a compute or graphics pipeline state) and idle, in
    /// that order.
    pub stages: [StageTime; 5],
    /// Workers in a stage other than idle now.
    pub busy: usize,
    /// The longest a worker has been in its stage now, idle excepted.
    pub longest_busy: std::time::Duration,
    /// The draw pipelines' counts; `None` when a pipeline was being made.
    pub pipelines: Option<PipelineCounts>,
}

/// What the host's draw and compute pipelines came to so far in a run
/// (docs/shader-draw-form.md §12.4 step 39).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCounts {
    /// Programs and descriptions that got no host pipeline ("no host
    /// pipeline" lines).
    pub not_made: u64,
    /// The graphics pipeline states made, on the replay thread or on a
    /// compile worker (§12.4 step 105); a mesh pipeline's waves are not.
    pub draw_driver: StageTime,
    /// Each driver create on the calling thread, graphics and waves apart:
    /// the slow ones and the longest (§12.4 step 53).
    pub calling_creates: CallingCreates,
    /// Compute programs refused for stale indirect arguments that have no
    /// entry queued or made: replay never asked for their pipeline.
    pub never_queued_programs: usize,
    /// Mesh pipeline descriptions drawn from stale arguments that have no
    /// entry queued or made.
    pub never_queued_descriptions: usize,
    /// Compute programs and mesh pipeline descriptions marked urgent.
    pub marked: usize,
    /// Of those marks, and of the raises of a refused draw's or mesh
    /// dispatch's pipeline (docs/shader-draw-form.md §12.4 steps 51 and
    /// 70), which `marked` leaves out, the ones that flagged an entry still
    /// compiling: a mark finds none when its entries are done or not
    /// compiled aside.
    pub flagged: u64,
    /// Of those marks, the ones whose compile a mark started, not a
    /// dispatch or draw.
    pub started_by_mark: u64,
    /// Compute programs whose wide entry a dispatch asked for, made or
    /// not (docs/shader-draw-form.md §12.4 step 46).
    pub widened: usize,
    /// Of those, the wide entries found made: the wait from the first
    /// dispatch that asked for one to the first that found it made
    /// (§12.4 step 56).
    pub wide_made: StageTime,
    /// Mesh pipeline descriptions a dispatch was refused for while their
    /// entries compiled, raised above urgent (§12.4 step 51).
    pub wanted: usize,
    /// Of those, the ones made: the wait from the first refusal to the
    /// first dispatch that found it made.
    pub wanted_made: StageTime,
    /// Of those, the ones no dispatch has found made yet: still
    /// compiling, or compiled and not asked for again since.
    pub wanted_waiting: usize,
    /// The longest one of those has waited since its first refusal.
    pub wanted_longest_waiting: std::time::Duration,
}

impl fmt::Display for CompileCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [compute_dxc, compute_fxc, draw_dxc, draw_fxc] = self.queued;
        let [lowering, fxc, dxc, driver, idle] = &self.stages;
        write!(
            f,
            "compile queue {} deep (compute {compute_dxc} DXC {compute_fxc} FXC, draw \
             {draw_dxc} DXC {draw_fxc} FXC, urgent {}, wanted {}), longest compile wait {} ms, \
             lowering {lowering}, FXC {fxc}, DXC {dxc}, driver {driver}, idle {idle}, {} busy (longest {} ms), ",
            self.queued.iter().sum::<usize>(),
            self.queued_urgent,
            self.queued_wanted,
            self.longest_wait.as_millis(),
            self.busy,
            self.longest_busy.as_millis(),
        )?;
        match self.pipelines {
            Some(p) => write!(
                f,
                "not made {}, draw driver {}, calling-thread creates {} \
                 ({} slow, longest {} ms), never queued {} programs {} descriptions, marked urgent {} ({} flagged, {} started by a mark), \
                 wanted mesh pipelines {} (made {}, longest wait {} ms, waiting {}, longest \
                 so far {} ms), widened {} (made {}, longest wait {} ms, queued {})",
                p.not_made,
                p.draw_driver,
                p.calling_creates.count,
                p.calling_creates.slow,
                p.calling_creates.longest.as_millis(),
                p.never_queued_programs,
                p.never_queued_descriptions,
                p.marked,
                p.flagged,
                p.started_by_mark,
                p.wanted,
                p.wanted_made.count,
                p.wanted_made.longest.as_millis(),
                p.wanted_waiting,
                p.wanted_longest_waiting.as_millis(),
                p.widened,
                p.wide_made.count,
                p.wide_made.longest.as_millis(),
                self.queued_wide
            ),
            None => write!(f, "pipelines busy"),
        }
    }
}

/// A driver create on the thread that asked for it (a title thread when
/// it replays) longer than this is slow: about 30 s with no title frame
/// ends a run (docs/shader-draw-form.md §12.4 step 53). After one, a compile
/// worker makes each new graphics state that is not waited for (step 105).
pub const SLOW_CALLING_CREATE: std::time::Duration = std::time::Duration::from_secs(1);

/// The driver creates made on the calling thread, not a compile worker:
/// how many, how many took longer than [`SLOW_CALLING_CREATE`], and the
/// longest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallingCreates {
    /// Creates.
    pub count: u64,
    /// Of those, the ones longer than [`SLOW_CALLING_CREATE`].
    pub slow: u64,
    /// The longest create, slow or not.
    pub longest: std::time::Duration,
}

impl CallingCreates {
    /// Counts one create that took `took`.
    pub fn add(&mut self, took: std::time::Duration) {
        self.count += 1;
        self.longest = self.longest.max(took);
        self.slow += u64::from(took > SLOW_CALLING_CREATE);
    }
}

/// The waits for the GPU to run the host lists of the title's executes
/// (docs/shader-draw-form.md §9.6, §12.4): how many, their total and the
/// longest, so a run says how much of the queue thread's time is the GPU's;
/// and the same split by who waited (§12.4 step 62).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuWaits {
    /// Waits taken.
    pub count: u64,
    /// Their total time.
    pub total: std::time::Duration,
    /// The longest one.
    pub longest: std::time::Duration,
    /// Waits of [`SLOW_GPU_WAIT`] or more.
    pub slow: u64,
    /// The same waits by caller, in [`WaitCaller::ALL`]'s order.
    pub by_caller: [StageTime; WaitCaller::ALL.len()],
}

/// Who waited for the GPU to run the last execute's host list
/// (docs/shader-draw-form.md §12.4 step 62): the title thread's time in
/// each is told apart on the measure line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitCaller {
    /// A wait for the work so far before an execute or a fence wait
    /// ([`GpuMemory::finish_work`]).
    FinishWork,
    /// The execute itself, when no finish came first.
    Execute,
    /// A wait inside an execute for its own earlier lists: before a fresh
    /// indirect argument is read, or when it splits its list.
    Inside,
    /// A commit of new pages into a region already open.
    Commit,
    /// A free of title memory ([`GpuMemory::release`]).
    Release,
    /// The frame's read-back.
    ReadBack,
    /// The replayer's drop at the end of the run.
    Drop,
}

impl WaitCaller {
    /// Every caller, in the order the measure line says them.
    pub const ALL: [WaitCaller; 7] = [
        WaitCaller::FinishWork,
        WaitCaller::Execute,
        WaitCaller::Inside,
        WaitCaller::Commit,
        WaitCaller::Release,
        WaitCaller::ReadBack,
        WaitCaller::Drop,
    ];

    /// Its name on the measure line.
    pub fn name(self) -> &'static str {
        match self {
            WaitCaller::FinishWork => "finish work",
            WaitCaller::Execute => "execute",
            WaitCaller::Inside => "inside an execute",
            WaitCaller::Commit => "commit",
            WaitCaller::Release => "release",
            WaitCaller::ReadBack => "read-back",
            WaitCaller::Drop => "drop",
        }
    }
}

/// A wait for the GPU this long or longer is logged with what its execute
/// held (run 233's loading lists took 80 to 130 ms each).
pub const SLOW_GPU_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

/// The first slow waits of a run logged, each of them, so a slow loading
/// phase does not flood the log; past them one is logged when it is the
/// longest yet by [`GpuWaits::add`]'s rule.
pub const SLOW_GPU_WAITS_LOGGED: u64 = 32;

impl GpuWaits {
    /// Counts one wait by `caller` that took `waited`; true when it is to
    /// be logged: a slow one that is one of the first
    /// [`SLOW_GPU_WAITS_LOGGED`], or the longest yet by reaching a multiple
    /// of [`SLOW_GPU_WAIT`] none before it did. So a list slower than all
    /// before it by a whole [`SLOW_GPU_WAIT`] is logged however late it
    /// comes, and in few lines however slowly the waits grow
    /// (docs/shader-draw-form.md §12.4 step 111).
    pub fn add(&mut self, caller: WaitCaller, waited: std::time::Duration) -> bool {
        let multiple = |wait: std::time::Duration| wait.as_millis() / SLOW_GPU_WAIT.as_millis();
        let longest_yet = multiple(waited) > multiple(self.longest);
        self.by_caller[caller as usize].add(waited);
        self.count += 1;
        self.total += waited;
        self.longest = self.longest.max(waited);
        if waited < SLOW_GPU_WAIT {
            return false;
        }
        self.slow += 1;
        self.slow <= SLOW_GPU_WAITS_LOGGED || longest_yet
    }

    /// The waits `caller` took.
    pub fn of(&self, caller: WaitCaller) -> StageTime {
        self.by_caller[caller as usize]
    }
}

impl fmt::Display for GpuWaits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPU waits {} totalling {} ms, longest {} ms",
            self.count,
            self.total.as_millis(),
            self.longest.as_millis()
        )?;
        let mut sep = " (";
        for caller in WaitCaller::ALL {
            write!(f, "{sep}{} {}", caller.name(), self.of(caller))?;
            sep = ", ";
        }
        write!(f, ")")
    }
}

/// The title's frees of GPU-visible memory ([`GpuMemory::release`]) and
/// what they waited for (docs/shader-draw-form.md §12.4 step 62): a free
/// that touches a region the GPU may use waits for it, on the title thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReleaseCounts {
    /// Frees that touched no held region.
    pub untracked: u64,
    /// Frees that touched held regions, every one closed (never opened, or
    /// closed again).
    pub closed: u64,
    /// Frees that touched a region open or being opened.
    pub open: u64,
    /// The frees' waits for writes held for the GPU's work to land.
    pub write_waits: StageTime,
    /// The frees' waits for the replay lock, which an execute holds.
    pub lock_waits: StageTime,
}

impl ReleaseCounts {
    /// Counts one free: of no region (`None`), or of regions all closed
    /// (`Some(false)`) or with one open (`Some(true)`).
    pub fn add(&mut self, open: Option<bool>) {
        match open {
            None => self.untracked += 1,
            Some(false) => self.closed += 1,
            Some(true) => self.open += 1,
        }
    }
}

impl fmt::Display for ReleaseCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "releases untracked {} closed {} open {}, release write waits {}, release lock \
             waits {}",
            self.untracked, self.closed, self.open, self.write_waits, self.lock_waits
        )
    }
}

/// The bytes the host draw pipelines' keys hold beyond their fixed size:
/// running totals, so the measure line walks no map. A draw entry's text is
/// shared, not held by a key, and counted by [`shader_text_bytes`] (docs/shader-draw-form.md §12.4 step
/// 66).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyBytes {
    /// The made pipelines' keys: their formats.
    pub made: usize,
    /// The keys of descriptions waiting for their entries: their formats.
    pub aside: usize,
    /// The host's own caches and their bounds (docs/shader-draw-form.md
    /// §12.4 step 67.13).
    pub host: HostCaches,
}

/// What the host GPU side keeps of its own, beyond the keys, and what its
/// bounds did (docs/shader-draw-form.md §12.4 step 67.13): running totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostCaches {
    /// Graphics pipeline states made and kept now.
    pub pipelines: usize,
    /// Let go past `ANACONDA_PIPELINES_KEPT`.
    pub pipelines_dropped: u64,
    /// Made again when a draw asked for one let go, with the creates' time.
    pub pipelines_remade: StageTime,
    /// Draws refused as one let go could not be made again (its code not
    /// read back); tried again at the next draw.
    pub remake_failed: u64,
    /// Executes that ended with more kept than the cap, every one drawn in
    /// that execute.
    pub over_kept: u64,
    /// Compute, mesh waves and wide compute states made (not capped).
    pub compute_states: usize,
    /// Compiled draw entry code blobs in memory.
    pub code_entries: usize,
    /// Their bytes, under `ANACONDA_COMPILED_CODE_MIB`.
    pub code_bytes: usize,
    /// Bytes written to the spill file.
    pub code_spilled: u64,
    /// Blobs read back from it.
    pub code_reread: u64,
    /// Times the spill file was refused: every blob after stays in memory.
    pub code_spill_failed: u64,
}

impl fmt::Display for HostCaches {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "host pipelines {} (dropped {}, made again {}, not made again {}, over the cap {}), \
             host compute states {}, host compiled code {} holding {} bytes (spilled {} bytes, \
             read back {}, spill refused {})",
            self.pipelines,
            self.pipelines_dropped,
            self.pipelines_remade,
            self.remake_failed,
            self.over_kept,
            self.compute_states,
            self.code_entries,
            self.code_bytes,
            self.code_spilled,
            self.code_reread,
            self.code_spill_failed
        )
    }
}

impl fmt::Display for HostCounters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.list_splits {
            Some(splits) => write!(f, "list splits {splits}, ")?,
            None => write!(f, "list splits busy, ")?,
        }
        match self.gpu_waits {
            Some(waits) => write!(f, "{waits}, ")?,
            None => write!(f, "GPU waits busy, ")?,
        }
        match self.draw_regions {
            Some(time) => write!(f, "draw regions {time}, ")?,
            None => write!(f, "draw regions busy, ")?,
        }
        match self.t_sharps {
            Some(time) => write!(f, "T#s {time}, ")?,
            None => write!(f, "T#s busy, ")?,
        }
        write!(f, "{}, ", self.releases)?;
        match self.written {
            Some(written) => write!(f, "{written}, ")?,
            None => write!(f, "buffers busy, ")?,
        }
        write!(f, "{}, key bytes ", self.compile)?;
        match self.key_bytes {
            Some(KeyBytes { made, aside, host }) => {
                write!(f, "made {made} aside {aside}, {host}")
            }
            None => write!(f, "busy"),
        }
    }
}

/// What `read` makes of the value `lock` guards, when no one holds it,
/// also after a panic poisoned it; `None`, without waiting, when it is
/// held.
pub fn if_free<T, R>(lock: &Mutex<T>, read: impl FnOnce(&T) -> R) -> Option<R> {
    match lock.try_lock() {
        Ok(held) => Some(read(&held)),
        Err(TryLockError::Poisoned(poisoned)) => Some(read(&poisoned.into_inner())),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// A host graphics pipeline: a pair of draw entries and the state of the
/// title's pipeline they are drawn with, in D3D12's numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawPipeline<'a> {
    /// The vertex entry's HLSL (`anaconda_shader::Lowered::vertex`), held
    /// once and shared with the host, which drops it when it is compiled
    /// (docs/shader-draw-form.md §12.4 step 66).
    pub vertex: &'a Arc<ShaderText>,
    /// The geometry entry's HLSL (`anaconda_shader::rectangle`) for a
    /// rectangle-list pipeline, or (`anaconda_shader::triangle`) for a
    /// triangle-list one whose pixel interpolates; `None` for every other.
    pub geometry: Option<&'a Arc<ShaderText>>,
    /// The pixel entry's HLSL (`anaconda_shader::Lowered::pixel`), `None`
    /// for a pipeline with no pixel shader, whose host pipeline writes
    /// depth and stencil only (docs/shader-draw-form.md §12.4 step 27);
    /// `stop_slots[1]` is 0 and `stop_names[1]` empty then.
    pub pixel: Option<&'a Arc<ShaderText>>,
    /// The DXGI format of each render target, in order.
    pub targets: &'a [u32],
    /// The depth target's DXGI format, 0 for none.
    pub depth: u32,
    /// The D3D12 primitive topology type the host draws with
    /// (`anaconda_pipeline::host_topology`).
    pub topology: u32,
    /// Samples a pixel.
    pub samples: u32,
    /// The title's blend, rasteriser and depth-stencil state.
    pub state: &'a Carried,
    /// How a draw fills the entries' launch SGPRs, or why it cannot
    /// (`anaconda_pipeline::launch::combined`). Per description, not per
    /// host pipeline: it is not part of what makes one.
    pub launch: Result<&'a Launch, LaunchRefusal>,
    /// The stop slots of the vertex, pixel and geometry entries' `stops`
    /// buffers, a dword each, before the address one that learns reports
    /// ([`DrawPipeline::learns`]); 0 for the geometry of a pipeline with no
    /// geometry entry.
    pub stop_slots: [usize; 3],
    /// What each slot of the vertex and pixel entries' `stops` buffers
    /// counts (`anaconda_shader::draw_stop_names`), for the log; a slot
    /// past them is named by its number. Empty at the title's create of a
    /// pipeline, where no draw keeps them.
    pub stop_names: [&'a [String]; 2],
    /// For the vertex entry (a mesh pipeline's waves') and for the pixel
    /// entry, where it learns from its stops
    /// (`anaconda_shader::container::DrawEntry::learns`,
    /// docs/shader-draw-form.md §12.4 step 134), the slots of its `stops`
    /// buffer that count a load from memory not given: the buffer then has
    /// the `anaconda_shader::MISS_DWORDS` of that load's address after its
    /// slots. `None` for an entry that does not.
    pub learns: [Option<&'a [usize]>; 2],
    /// What the vertex entry's fetch plan reads of a vertex in each vertex
    /// buffer slot (`anaconda_shader::input::plan`, design vertex-fetch.md
    /// F4), none for an entry that fetches nothing or whose plan is refused.
    /// An entry that fetches from several is wide (docs/shader-draw-form.md
    /// §12.4 step 141).
    pub fetch: &'a [FetchFacts],
    /// Whether the pixel entry interpolates, given its differences and
    /// barycentrics by the geometry entry, runs its pixel's whole quad, or
    /// is run as waves of 32 lanes by its record's mark
    /// (`Hatch::InterpolationAssumed`, docs/shader-draw-form.md §11.6, §11.7
    /// and §12.4 step 88).
    pub interpolates: bool,
    /// The images the vertex entry reads (a mesh pipeline's waves do), then
    /// those the pixel entry reads or stores to (docs/shader-draw-form.md §11.10): the draw's
    /// resolver reads each one's T# where it says and binds the image it
    /// names.
    pub images: [&'a [ImageUse]; 2],
    /// The descriptor table slots the rows of the vertex entry (a mesh
    /// pipeline's waves') name, then the pixel entry's, root parameter and
    /// slot, once each, where that entry is wide
    /// (`anaconda_shader::container::DrawEntry::table_slots`), else none:
    /// what a draw's entries are given regions for (docs/shader-draw-form.md
    /// §12.4 steps 86 and 93, `list::resolve::table_buffers`).
    pub table_slots: [&'a [(u8, u16)]; 2],
    /// For the vertex entry and for the pixel entry, where the V# of the
    /// buffer it stores to has its base from
    /// (`anaconda_shader::container::DrawEntry::written`,
    /// docs/shader-draw-form.md §12.4 steps 130 and 138), `None` for one
    /// that stores to none: such an entry is wide, and a draw is told which
    /// one of its regions may be written.
    pub written: [Option<&'a BufferSite>; 2],
    /// For a mesh pipeline (docs/shader-draw-form.md §12.3), the compute
    /// pass that runs its waves before `vertex`, its assembly entry, draws
    /// them; `None` for every other.
    pub mesh: Option<MeshPipeline<'a>>,
}

impl DrawPipeline<'_> {
    /// Whether a draw of the pipeline is given a list of regions
    /// ([`DrawPipeline::table_slots`]) and not the first two alone: a mesh
    /// pipeline's always, as its waves are, and every other's when an entry
    /// is wide.
    pub fn wide(&self) -> bool {
        let named = self.table_slots.iter().any(|slots| !slots.is_empty());
        let learns = self.learns.iter().any(Option::is_some);
        let stores = self.written.iter().any(Option::is_some);
        self.mesh.is_some() || named || learns || stores || self.fetch.len() > 1
    }
}

/// The compute pass of a mesh pipeline's draw (docs/shader-draw-form.md
/// §12.4 step 4): `anaconda_shader::MeshEntry`, as the GPU side takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshPipeline<'a> {
    /// The compute entry's HLSL (`anaconda_shader::Lowered::mesh_waves`),
    /// thread `x` running wave `x` of the pass.
    pub waves: &'a Arc<ShaderText>,
    /// Dwords of one wave's state in the `waves` buffer: a pass of `n`
    /// groups needs `2 * n` of them.
    pub wave_dwords: usize,
}

/// A compute program's entry as the GPU side takes it (compute replay
/// plan C4): `anaconda_shader::container::ComputeEntry` without its stop
/// table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeProgram {
    /// The compute entry's HLSL (`anaconda_shader::Lowered::compute_waves`),
    /// thread `x` of a pass running group `first + x`, its waves one after
    /// another.
    pub hlsl: String,
    /// Which root arguments fill the launch SGPRs; the group's numbers go
    /// in the SGPRs from `s[launch.user_sgprs]`.
    pub launch: StageMap,
    /// The descriptor table slots its launch rows name, root parameter and
    /// slot, once each: where a dispatch's buffers are read from
    /// (`list::resolve::dispatch_buffers`).
    pub table_slots: Vec<(u8, u16)>,
    /// The images it reads, then those it stores to
    /// (`anaconda_shader::Lowered::images`), the same in its wide entry: as
    /// [`DrawPipeline::images`].
    pub images: Vec<ImageUse>,
    /// The program's dwords, from which the slots of `table_slots` it
    /// never reads a buffer descriptor from are surveyed at replay, only
    /// once a dispatch is refused for a reason they can lift
    /// (`list::resolve::with_non_buffer_slots`).
    pub program: Vec<u32>,
    /// Dwords of one wave's state in the `waves` buffer.
    pub wave_dwords: usize,
    /// The waves of a group: a pass of `n` groups needs `n` times as many
    /// states (docs/shader-draw-form.md §12.4 step 35).
    pub waves_a_group: usize,
    /// What each slot of the entry's `stops` buffer counts, one name a
    /// slot (`anaconda_shader::draw_stop_names`).
    pub stop_names: Vec<String>,
    /// The slots of those that count a load from memory not given, the
    /// same in its wide entry (`anaconda_shader::not_given_stop_slots`,
    /// docs/shader-draw-form.md §12.4 step 56).
    pub not_given_stops: Vec<usize>,
    /// The values of the shape tables the entry reads from buffers, each
    /// row's two dwords then the arguments; empty when its text holds them
    /// (`anaconda_shader::Lowered::shape_image`). The host uploads them
    /// once and drops this copy.
    pub shape_image: Vec<u32>,
    /// The rows at the start of `shape_image`; 0 when it is empty.
    pub shape_rows: usize,
    /// The form of a group, its threads and the numbers it is launched
    /// with: what `hlsl` was made for, and what the host makes the
    /// program's wide entry for when a dispatch wants more regions than
    /// `hlsl` has
    /// (`anaconda_shader::container::compute_entry_wide`,
    /// docs/shader-draw-form.md §12.4 step 46).
    pub group: GroupForm,
    /// The step limit `hlsl` was lowered with, which the program's wide
    /// entry is lowered with too (docs/shader-draw-form.md §12.4 step 61).
    pub step_limit: u32,
    /// Whether the owner named it for evidence (`ANACONDA_DUMP_COMPUTE`):
    /// its first dispatch the host takes logs what its tables want
    /// (docs/shader-draw-form.md §12.4 step 41).
    pub dumped: bool,
    /// What the entry assumes, counted for each made dispatch.
    pub assumes: list::replay::MadeDispatch,
}

/// A compute program's entry, to be made on a compile worker
/// ([`Descriptions::compute`], docs/shader-draw-form.md §12.4 step 76).
pub struct ComputeLowering {
    /// The bytes of its code: what its job is ranked by, as the length of
    /// its HLSL is not known before it is lowered.
    pub code_bytes: usize,
    /// Lowers it, or says why it cannot be.
    #[allow(clippy::type_complexity)]
    pub lower: Box<dyn FnOnce() -> Result<ComputeProgram, String> + Send>,
}

/// The title's graphics pipeline descriptions by number
/// (docs/shader-draw-form.md §9.5), and its compute programs' entries,
/// kept by the api side, for a GPU side that makes host pipelines from
/// them at first use (§9.6) but cannot name the api's types.
pub trait Descriptions: Send + Sync {
    /// Hands description `description`'s draw pipeline to `make` and gives
    /// back what it made, or says why the description has none: no
    /// description has that number, the host does not carry its state, or
    /// its entries cannot be made. They are lowered by the first call that
    /// needs them, on the calling thread (docs/shader-draw-form.md §12.4
    /// step 75).
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String>;

    /// What makes compute program `program`'s entry (compute replay plan
    /// C4), given once, or why there is nothing to make. By default there
    /// is none.
    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        Err(format!("no compute program {program}"))
    }

    /// Whether the last view the title made, or copied, into the descriptor
    /// at title address `descriptor` is one the host did not serve, so the
    /// bytes there name another (docs/shader-draw-form.md §12.4 step 130).
    /// By default none is.
    fn unserved(&self, descriptor: u64) -> bool {
        let _ = descriptor;
        false
    }
}

/// One mapped range: where it ends and what its first byte is.
#[derive(Clone, Copy, Debug)]
struct Mapped {
    end: u64,
    at: Placement,
}

/// The map from title address ranges to resource placements. Ranges never
/// overlap; any number of them may name the same resource.
#[derive(Debug, Default)]
pub struct AddressMap {
    /// Each range by its first address.
    ranges: BTreeMap<u64, Mapped>,
}

impl AddressMap {
    /// An empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps the `len` bytes at title address `start` to `resource` from
    /// byte `offset` on.
    pub fn map(
        &mut self,
        start: u64,
        len: u64,
        resource: ResourceId,
        offset: u64,
    ) -> Result<(), MapError> {
        if len == 0 {
            return Err(MapError::Empty { start });
        }
        let (Some(end), Some(_)) = (start.checked_add(len), offset.checked_add(len)) else {
            return Err(MapError::Overflow { start, len });
        };
        // The nearest range starting before `end` is the only one that can
        // overlap, as ranges never overlap each other.
        if let Some((&s, m)) = self.ranges.range(..end).next_back() {
            if m.end > start {
                return Err(MapError::Overlaps {
                    start,
                    existing: s..m.end,
                });
            }
        }
        self.ranges.insert(
            start,
            Mapped {
                end,
                at: Placement { resource, offset },
            },
        );
        Ok(())
    }

    /// Unmaps the range that starts at `start`, returning its addresses and
    /// first placement, or `None` when no range starts there.
    pub fn unmap(&mut self, start: u64) -> Option<(Range<u64>, Placement)> {
        self.ranges.remove(&start).map(|m| (start..m.end, m.at))
    }

    /// Where the title address `address` lives, or `None` when it is in no
    /// mapped range.
    pub fn find(&self, address: u64) -> Option<Placement> {
        let (&start, m) = self.ranges.range(..=address).next_back()?;
        (address < m.end).then(|| Placement {
            resource: m.at.resource,
            offset: m.at.offset + (address - start),
        })
    }

    /// Every title range that names `resource`, in address order.
    pub fn aliases(&self, resource: ResourceId) -> impl Iterator<Item = Range<u64>> + '_ {
        self.ranges
            .iter()
            .filter(move |(_, m)| m.at.resource == resource)
            .map(|(&s, m)| s..m.end)
    }

    /// The ranges that freeing `len` bytes at `address` reaches
    /// ([`freed`]), by first address, and how each is freed.
    pub fn touched(&self, address: u64, len: u64) -> Vec<(u64, Freed)> {
        let end = address.saturating_add(len.max(1));
        // Ranges never overlap, so those that reach `address` are the last
        // ones starting before `end`, and each is freed in part or whole.
        self.ranges
            .range(..end)
            .rev()
            .take_while(|(_, m)| m.end > address)
            .map(|(&start, m)| (start, freed(start..m.end, address, len)))
            .collect()
    }

    /// How many ranges are mapped.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Whether no range is mapped.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// What freeing title memory does to one committed region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freed {
    /// None of its bytes go.
    Untouched,
    /// Some go, or a free inside it the host refuses: the region stays, but
    /// nothing may stay open over it.
    Part,
    /// All of it goes.
    Whole,
}

/// What freeing the `len` bytes at `address` does to the committed
/// `region`. `len` 0 frees the whole allocation that starts at `address`,
/// as the host's `VirtualFree` takes a size of 0; inside a region the host
/// refuses that, and it counts as [`Freed::Part`], which only closes it.
pub fn freed(region: Range<u64>, address: u64, len: u64) -> Freed {
    if len == 0 {
        // Inside it, the host refuses such a free; closing over it is safe.
        return if region.start == address {
            Freed::Whole
        } else if region.contains(&address) {
            Freed::Part
        } else {
            Freed::Untouched
        };
    }
    let end = address.saturating_add(len);
    if end <= region.start || region.end <= address {
        Freed::Untouched
    } else if address <= region.start && region.end <= end {
        Freed::Whole
    } else {
        Freed::Part
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stage that ended once, after `millis` ms, `count` times over.
    fn stage(count: u64, millis: u64) -> StageTime {
        let total = std::time::Duration::from_millis(millis);
        StageTime {
            count,
            total,
            longest: total,
        }
    }

    #[test]
    fn a_stage_keeps_its_count_total_and_longest() {
        let mut time = StageTime::default();
        time.add(std::time::Duration::from_millis(30));
        time.add(std::time::Duration::from_millis(50));
        time.add(std::time::Duration::from_millis(20));
        assert_eq!(time.count, 3);
        assert_eq!(time.total, std::time::Duration::from_millis(100));
        assert_eq!(time.longest, std::time::Duration::from_millis(50));
    }

    #[test]
    fn host_counters_read_as_one_measure_fragment() {
        let mut counters = HostCounters {
            list_splits: Some(4),
            written: Some(WrittenCounts {
                open: 3,
                open_most: 9,
                refused_unknown: 20,
                refused_named: 5,
                stale_ranges: 6,
                stale_ranges_most: 11,
                ranges_overflowed: 1,
                reopenings: 7,
                region_writes: Default::default(),
            }),
            gpu_waits: Some(GpuWaits {
                count: 2,
                total: std::time::Duration::from_micros(130_900),
                longest: std::time::Duration::from_micros(110_400),
                slow: 2,
                by_caller: [
                    stage(1, 110),
                    StageTime::default(),
                    StageTime::default(),
                    StageTime::default(),
                    stage(1, 20),
                    StageTime::default(),
                    StageTime::default(),
                ],
            }),
            draw_regions: Some(StageTime {
                longest: std::time::Duration::from_millis(5),
                ..stage(6, 12)
            }),
            t_sharps: Some(stage(7, 3)),
            releases: ReleaseCounts {
                untracked: 5,
                closed: 3,
                open: 1,
                write_waits: stage(2, 30),
                lock_waits: stage(4, 6),
            },
            compile: CompileCounts {
                queued: [1, 2, 3, 6],
                queued_urgent: 2,
                queued_wanted: 1,
                queued_wide: 1,
                longest_wait: std::time::Duration::from_millis(1500),
                queued_text_bytes: 0,
                stages: [
                    stage(3, 90),
                    stage(1, 40_000),
                    stage(2, 9000),
                    stage(2, 100_000),
                    stage(5, 7),
                ],
                busy: 3,
                longest_busy: std::time::Duration::from_millis(60_000),
                pipelines: Some(PipelineCounts {
                    not_made: 4,
                    draw_driver: stage(8, 300),
                    calling_creates: CallingCreates {
                        count: 9,
                        slow: 1,
                        longest: std::time::Duration::from_millis(2500),
                    },
                    never_queued_programs: 17,
                    never_queued_descriptions: 5,
                    marked: 9,
                    flagged: 7,
                    started_by_mark: 6,
                    widened: 2,
                    wide_made: stage(1, 70_000),
                    wanted: 3,
                    wanted_made: stage(2, 40_000),
                    wanted_waiting: 1,
                    wanted_longest_waiting: std::time::Duration::from_millis(9000),
                }),
            },
            key_bytes: Some(KeyBytes {
                made: 60,
                aside: 7,
                host: HostCaches {
                    pipelines: 5,
                    pipelines_dropped: 2,
                    pipelines_remade: stage(1, 3),
                    remake_failed: 2,
                    over_kept: 0,
                    compute_states: 4,
                    code_entries: 3,
                    code_bytes: 900,
                    code_spilled: 400,
                    code_reread: 1,
                    code_spill_failed: 0,
                },
            }),
            twins: None,
            homes: None,
            pool: None,
        };
        assert_eq!(
            counters.to_string(),
            "list splits 4, GPU waits 2 totalling 130 ms, longest 110 ms (finish work 1 \
             totalling 110 ms, longest 110 ms, execute 0 totalling 0 ms, longest 0 ms, inside an \
             execute 0 totalling 0 ms, longest 0 ms, commit 0 \
             totalling 0 ms, longest 0 ms, release 1 totalling 20 ms, longest 20 ms, read-back 0 \
             totalling 0 ms, longest 0 ms, drop 0 totalling 0 ms, longest 0 ms), draw regions 6 \
             totalling 12 ms, longest 5 ms, T#s 7 totalling 3 ms, longest 3 ms, releases \
             untracked 5 closed 3 open 1, release write waits 2 totalling 30 ms, longest 30 ms, \
             release lock waits 4 totalling 6 ms, longest 6 ms, buffers open 3 \
             (most 9), refusals of unknown writes 20 of named \
             writes 5, stale ranges 6 (most 11), range caps hit 1, reopenings 7, dispatch writes in all buffers: named 0x0 bytes in 0 views by 0 dispatches, unnamed by 0 dispatches in 0 buffers, partly by 0 dispatches in 0 buffers, skipped 0 dispatches, compile queue 12 deep (compute 1 DXC 2 FXC, draw 3 DXC 6 FXC, urgent 2, wanted 1), \
             longest compile wait 1500 ms, lowering 3 totalling 90 ms, longest 90 ms, FXC 1 totalling 40000 ms, longest 40000 ms, \
             DXC 2 totalling 9000 ms, longest 9000 ms, driver 2 totalling 100000 ms, \
             longest 100000 ms, idle 5 totalling 7 ms, longest 7 ms, 3 busy (longest \
             60000 ms), not made 4, draw driver 8 totalling 300 ms, \
             longest 300 ms, calling-thread creates 9 (1 slow, longest 2500 ms), never \
             queued 17 programs 5 descriptions, marked urgent 9 (7 flagged, \
             6 started by a mark), wanted mesh pipelines 3 (made 2, longest wait 40000 ms, \
             waiting 1, longest so far 9000 ms), widened 2 (made 1, longest wait 70000 ms, \
             queued 1), key bytes made 60 aside 7, host pipelines 5 (dropped 2, made \
             again 1 totalling 3 ms, longest 3 ms, not made again 2, over the cap 0), host compute \
             states 4, host compiled code 3 holding 900 bytes (spilled 400 bytes, read back 1, spill refused 0)"
        );
        counters.list_splits = None;
        counters.written = None;
        counters.gpu_waits = None;
        counters.draw_regions = None;
        counters.t_sharps = None;
        counters.key_bytes = None;
        counters.releases = ReleaseCounts::default();
        counters.compile = CompileCounts {
            queued: [0, 0, 0, 12],
            pipelines: None,
            ..CompileCounts::default()
        };
        assert_eq!(
            counters.to_string(),
            "list splits busy, GPU waits busy, draw regions busy, T#s busy, releases untracked 0 closed 0 open 0, release \
             write waits 0 totalling 0 ms, longest 0 ms, release lock waits 0 totalling 0 ms, \
             longest 0 ms, buffers busy, compile queue 12 deep (compute 0 \
             DXC 0 FXC, draw 0 DXC 12 FXC, urgent 0, wanted 0), longest compile wait 0 ms, lowering 0 totalling 0 ms, longest 0 ms, FXC 0 totalling 0 ms, \
             longest 0 ms, DXC 0 totalling 0 ms, longest 0 ms, driver 0 totalling 0 ms, \
             longest 0 ms, idle 0 totalling 0 ms, longest 0 ms, 0 busy (longest 0 ms), \
             pipelines busy, key bytes busy"
        );
    }

    #[test]
    fn a_calling_create_is_slow_only_above_the_limit_and_the_longest_is_kept() {
        let mut creates = CallingCreates::default();
        creates.add(SLOW_CALLING_CREATE);
        assert_eq!(creates.slow, 0, "at the limit: not slow");
        assert_eq!(creates.longest, SLOW_CALLING_CREATE);
        let slow = SLOW_CALLING_CREATE + std::time::Duration::from_micros(1);
        creates.add(slow);
        creates.add(std::time::Duration::from_millis(3));
        assert_eq!(
            creates,
            CallingCreates {
                count: 3,
                slow: 1,
                longest: slow
            }
        );
    }

    #[test]
    fn gpu_waits_keep_their_total_and_longest_and_log_the_first_slow_ones() {
        let mut waits = GpuWaits::default();
        let short = SLOW_GPU_WAIT - std::time::Duration::from_micros(1);
        let at = WaitCaller::FinishWork;
        assert!(!waits.add(at, short), "under the bound: not logged");
        assert!(waits.add(at, SLOW_GPU_WAIT), "at the bound: logged");
        for _ in 1..SLOW_GPU_WAITS_LOGGED {
            assert!(waits.add(at, SLOW_GPU_WAIT * 2));
        }
        assert!(
            !waits.add(at, SLOW_GPU_WAIT * 2),
            "past the cap: not logged"
        );
        assert_eq!(waits.count, SLOW_GPU_WAITS_LOGGED + 2);
        assert_eq!(waits.slow, SLOW_GPU_WAITS_LOGGED + 1);
        assert_eq!(waits.longest, SLOW_GPU_WAIT * 2);
        let total = short + SLOW_GPU_WAIT * (2 * SLOW_GPU_WAITS_LOGGED as u32 + 1);
        assert_eq!(waits.total, total);
        assert!(waits.to_string().starts_with(&format!(
            "GPU waits 34 totalling {} ms, longest 100 ms (",
            total.as_millis()
        )));
    }

    #[test]
    fn a_wait_past_the_first_slow_ones_is_logged_when_it_is_the_longest_yet() {
        let mut waits = GpuWaits::default();
        let at = WaitCaller::Inside;
        for _ in 0..SLOW_GPU_WAITS_LOGGED {
            waits.add(at, SLOW_GPU_WAIT * 2);
        }
        assert!(waits.add(at, SLOW_GPU_WAIT * 5), "the longest yet");
        assert!(!waits.add(at, SLOW_GPU_WAIT * 4), "slow, not the longest");
        assert!(!waits.add(at, SLOW_GPU_WAIT * 5), "no longer than it");
        assert!(waits.add(at, SLOW_GPU_WAIT * 6));
        // Waits that grow by a millisecond each, to past the time a GPU is
        // given: a line for each multiple reached, not one for each wait.
        let ms = std::time::Duration::from_millis;
        let logged = (300..=2100).filter(|&n| waits.add(at, ms(n))).count();
        assert_eq!(logged, 36, "350 ms to 2100 ms in steps of 50");
    }

    #[test]
    fn a_wait_goes_to_its_callers_total_and_the_whole_total_only() {
        let mut waits = GpuWaits::default();
        let ms = std::time::Duration::from_millis;
        waits.add(WaitCaller::Release, ms(7));
        waits.add(WaitCaller::Release, ms(3));
        waits.add(WaitCaller::Execute, ms(5));
        assert_eq!(
            (waits.count, waits.total, waits.longest),
            (3, ms(15), ms(7))
        );
        let release = StageTime {
            count: 2,
            total: ms(10),
            longest: ms(7),
        };
        assert_eq!(waits.of(WaitCaller::Release), release);
        assert_eq!(waits.of(WaitCaller::Execute), stage(1, 5));
        for caller in [
            WaitCaller::FinishWork,
            WaitCaller::Inside,
            WaitCaller::Commit,
            WaitCaller::ReadBack,
            WaitCaller::Drop,
        ] {
            assert_eq!(waits.of(caller), StageTime::default(), "{caller:?}");
        }
    }

    #[test]
    fn a_release_is_counted_by_what_it_touched() {
        let mut releases = ReleaseCounts::default();
        releases.add(None);
        releases.add(None);
        releases.add(Some(false));
        releases.add(Some(true));
        assert_eq!(
            (releases.untracked, releases.closed, releases.open),
            (2, 1, 1)
        );
    }

    #[test]
    fn a_held_lock_is_not_waited_on() {
        let lock = Mutex::new(5);
        let held = lock.lock().unwrap();
        assert_eq!(if_free(&lock, |n| *n), None, "held: not waited on");
        drop(held);
        assert_eq!(if_free(&lock, |n| *n + 1), Some(6));
        let poisoned = std::panic::catch_unwind(|| {
            let _held = lock.lock().unwrap();
            panic!("poisons the lock");
        });
        assert!(poisoned.is_err() && lock.is_poisoned());
        assert_eq!(if_free(&lock, |n| *n), Some(5), "poisoned is still read");
    }

    const A: ResourceId = ResourceId(1);
    const B: ResourceId = ResourceId(2);
    const PAGE: u64 = 0x1000;

    #[test]
    fn an_address_finds_its_resource_and_offset() {
        let mut map = AddressMap::new();
        map.map(0x10_0000, 4 * PAGE, A, 0x200).unwrap();
        assert_eq!(
            map.find(0x10_0000),
            Some(Placement {
                resource: A,
                offset: 0x200
            })
        );
        assert_eq!(
            map.find(0x10_0123),
            Some(Placement {
                resource: A,
                offset: 0x323
            })
        );
        let last = 0x10_0000 + 4 * PAGE - 1;
        assert_eq!(map.find(last).unwrap().offset, 0x200 + 4 * PAGE - 1);
        // The end is exclusive, and nothing below the start is mapped.
        assert_eq!(map.find(last + 1), None);
        assert_eq!(map.find(0x10_0000 - 1), None);
    }

    #[test]
    fn one_resource_may_be_mapped_at_several_addresses() {
        let mut map = AddressMap::new();
        map.map(0x10_0000, PAGE, A, 0).unwrap();
        map.map(0x80_0000, PAGE, A, 0).unwrap();
        map.map(0x90_0000, PAGE, B, 0).unwrap();
        assert_eq!(map.find(0x10_0010), map.find(0x80_0010));
        let aliases: Vec<_> = map.aliases(A).collect();
        assert_eq!(aliases, [0x10_0000..0x10_1000, 0x80_0000..0x80_1000]);
    }

    #[test]
    fn overlapping_ranges_are_refused() {
        let mut map = AddressMap::new();
        map.map(0x10_0000, 2 * PAGE, A, 0).unwrap();
        let existing = 0x10_0000..0x10_2000;
        // Into its tail, over its head, inside it, and around it.
        for (start, len) in [
            (0x10_1000, 2 * PAGE),
            (0xf_f000, 2 * PAGE),
            (0x10_0800, 8),
            (0xf_0000, 0x20_0000),
        ] {
            assert_eq!(
                map.map(start, len, B, 0),
                Err(MapError::Overlaps {
                    start,
                    existing: existing.clone()
                }),
                "{start:#x}+{len:#x}"
            );
        }
        // Touching it on either side is fine.
        map.map(0x10_2000, PAGE, B, 0).unwrap();
        map.map(0xf_f000, PAGE, B, 0).unwrap();
        assert_eq!(map.len(), 3);
    }

    #[test]
    fn empty_and_wrapping_ranges_are_refused() {
        let mut map = AddressMap::new();
        assert_eq!(map.map(PAGE, 0, A, 0), Err(MapError::Empty { start: PAGE }));
        assert_eq!(
            map.map(u64::MAX - 1, 4, A, 0),
            Err(MapError::Overflow {
                start: u64::MAX - 1,
                len: 4
            })
        );
        assert_eq!(
            map.map(PAGE, 4, A, u64::MAX - 1),
            Err(MapError::Overflow {
                start: PAGE,
                len: 4
            })
        );
        assert!(map.is_empty());
    }

    #[test]
    fn an_unmapped_range_is_gone_and_its_space_free() {
        let mut map = AddressMap::new();
        map.map(0x10_0000, PAGE, A, 0x40).unwrap();
        assert_eq!(map.unmap(0x10_0001), None, "only a range's start unmaps it");
        assert_eq!(
            map.unmap(0x10_0000),
            Some((
                0x10_0000..0x10_1000,
                Placement {
                    resource: A,
                    offset: 0x40
                }
            ))
        );
        assert_eq!(map.find(0x10_0000), None);
        map.map(0x10_0000, PAGE, B, 0).unwrap();
        assert_eq!(map.find(0x10_0000).unwrap().resource, B);
    }

    #[test]
    fn freeing_memory_touches_the_regions_it_covers() {
        let region = 0x10_0000..0x10_4000;
        // A size of 0 frees the whole allocation at its start, only there.
        assert_eq!(freed(region.clone(), 0x10_0000, 0), Freed::Whole);
        assert_eq!(freed(region.clone(), 0x10_1000, 0), Freed::Part);
        assert_eq!(freed(region.clone(), 0x10_4000, 0), Freed::Untouched);
        // Exactly, and from around it.
        assert_eq!(freed(region.clone(), 0x10_0000, 4 * PAGE), Freed::Whole);
        assert_eq!(freed(region.clone(), 0xf_0000, 0x20_0000), Freed::Whole);
        // Its head, its tail and a page inside.
        assert_eq!(freed(region.clone(), 0xf_f000, 2 * PAGE), Freed::Part);
        assert_eq!(freed(region.clone(), 0x10_3000, 2 * PAGE), Freed::Part);
        assert_eq!(freed(region.clone(), 0x10_1000, PAGE), Freed::Part);
        // Touching it on either side frees none of it.
        assert_eq!(freed(region.clone(), 0xf_f000, PAGE), Freed::Untouched);
        assert_eq!(freed(region.clone(), 0x10_4000, PAGE), Freed::Untouched);
        // A size that runs past the address space still frees to its end.
        assert_eq!(freed(region, 0x10_2000, u64::MAX), Freed::Part);
    }

    #[test]
    fn a_free_finds_each_mapped_range_it_reaches() {
        let mut m = AddressMap::new();
        m.map(0x10_0000, 4 * PAGE, A, 0).unwrap();
        m.map(0x10_4000, 4 * PAGE, B, 0).unwrap();
        m.map(0x20_0000, PAGE, A, 0).unwrap();
        // Across the seam of two ranges: the tail of one, all of the next.
        assert_eq!(
            m.touched(0x10_3000, 5 * PAGE),
            [(0x10_4000, Freed::Whole), (0x10_0000, Freed::Part)]
        );
        // A size of 0 at a range's start, inside one, and between them.
        assert_eq!(m.touched(0x20_0000, 0), [(0x20_0000, Freed::Whole)]);
        assert_eq!(m.touched(0x10_1000, 0), [(0x10_0000, Freed::Part)]);
        assert!(m.touched(0x10_8000, 0).is_empty());
        assert!(m.touched(0x10_8000, 0x10_0000 - 0x8000).is_empty());
        // To the end of the address space.
        assert_eq!(m.touched(0x20_0000, u64::MAX), [(0x20_0000, Freed::Whole)]);
    }

    /// A released resource of `resource`, holding nothing.
    fn released(resource: u64) -> Released {
        Released {
            resource,
            address: resource,
            bytes: 0,
            keep: Box::new(()),
        }
    }

    #[test]
    fn a_release_is_let_go_only_after_the_execute_that_follows_it() {
        let mut queue = ReleaseQueue::default();
        queue.push(released(1));
        assert!(queue.due().is_empty(), "not before an execute");
        queue.executing();
        queue.push(released(2));
        let due: Vec<_> = queue.due().iter().map(|r| r.resource).collect();
        assert_eq!(due, [1], "the one before the execute, once it settled");
        assert!(queue.due().is_empty(), "given once");
        queue.executing();
        let due: Vec<_> = queue.due().iter().map(|r| r.resource).collect();
        assert_eq!(due, [2]);
    }
}
