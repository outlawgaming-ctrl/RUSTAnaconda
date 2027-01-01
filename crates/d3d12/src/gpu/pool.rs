//! The title's physical pool in card memory by chunk
//! (docs/shader-draw-form.md §12.4 step 67.11; design §2.1, §2.2, §2.5):
//! the OS glue around [`anaconda_memory::pool::Watch`].
//!
//! A chunk the GPU reads gets a twin in a GPU upload heap, which draws
//! bind in place of a heap opened over each alias of its pages, so no
//! alias of a twinned chunk is made resident by the driver. A page is
//! copied into the twin at the GPU's first use of it (a feed), from a
//! read-only host view of the section ([`HostView`]) that a title unmap
//! cannot pull away. Fed pages are write-protected in every writable
//! alias: the first CPU write to one faults into [`on_write`], which marks
//! it dirty and makes it writable again, and the copy job before the next
//! execute's lists copies the dirty pages in and protects them again.
//!
//! Step 67.12: every [`TRIM_EVERY_JOBS`] jobs, a thread of its own
//! ([`Trimmer`]) samples the watch and takes the pages of twinned chunks
//! the CPU left alone out of the working set with `VirtualUnlock` in every
//! alias and the host view, contents kept, so their RAM can go; a page
//! used again comes back by a fault, and is counted.
//!
//! Step 67.16: with the age trim on, the trim thread also wakes after
//! [`TRIM_PERIOD`] with no job, and trims by age the pages of chunks with
//! no twin and no heap opened over any alias ([`trim_sample`]): a batch of
//! chunks is listed per hold of [`POOL_WATCH`], and its pages are checked
//! and trimmed [`anaconda_memory::pool::HOLD_MOST_SPANS`] OS calls per hold. With it off, the
//! thread wakes on jobs only, as before. A heap about to open over a pool view tells the
//! watch first, under its lock (`Watch::heap_opening`), so no trim runs on
//! pages an opened heap keeps resident.
//!
//! Step 67.15: where the device has no card memory the CPU writes, a
//! twin is a plain default-heap buffer ([`PoolTwinKind::Copied`]), and
//! the feeds' and the jobs' pages reach it by GPU copies through a
//! staging ring ([`PoolCopier`]) on the queue's submitter thread, in
//! queue order before every list sent later. Everything else (the watch,
//! the faults, the jobs, the pins and the trim) is as above.
//!
//! Lock order: replay, making, held, a twin's copy lock, the copier,
//! [`POOL_WATCH`], the pending reads' own lock. The handler takes
//! [`POOL_WATCH`] and nothing else; no thread writes title memory while
//! it holds it, and every protection change of an alias is made under it,
//! so a fault and a clean never interleave. On the mapped path a twin's
//! copy lock is held from the take of its pages to the end of their copy,
//! so a feed and a job never copy one page at once, the older bytes last.
//! On the copy path (step 67.15) a feed lets the lock go once its pages
//! are taken: every copy then runs on the queue's submitter thread in the
//! order the takes were sent, which keeps the older bytes from landing
//! last.
//!
//! Known risk: a title thread suspended (`SuspendThread`) while it holds
//! [`POOL_WATCH`] in the handler, for the microseconds of one fault, makes
//! every other pool fault, the job and the trim wait until it is resumed;
//! should the title never resume it before writing a fed page, the process
//! hangs. The handler waits on the lock rather than spin with
//! `try_lock` (coding rule 22); a lock-free dirty mark is the fix should a
//! run show the hang.

use super::context::{Adapter, GpuContext};
use super::pool_copy::PoolCopier;
use super::queue::InOrder;
use super::title_memory::TitleMemory;
use super::twins::make_twin;
use crate::card_memory::CardPath;
use anaconda_measure::memory::host_hard_faults;
use anaconda_memory::homes::{rounded, HomeCounts};
use anaconda_memory::pool::{
    page_runs, ChunkKey, Fault, PageSpan, PoolCounts, PoolKept, SampleCursor, Section, TrimSample,
    Watch, CHUNK_PAGES, TRIM_EVERY_JOBS, TRIM_PERIOD,
};
use anaconda_memory::reads::PendingReads;
use anaconda_memory::touch::POOL_PAGE_BYTES;
use anaconda_memory::twins::{fits, within_cap, TwinCounts};
use anaconda_watch::guard;
use anaconda_watch::{overlapped_done, Trim, WorkingSetPage};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource};
use windows::Win32::System::Memory::{
    MapViewOfFile, UnmapViewOfFile, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS,
};

/// The pool's watch, shared with the write-fault handler; `None` while no
/// heaps keep the pool in card memory.
// shortcut: a vectored handler has no context argument, so the watch is a
// static, as the physical-page table is; one heaps at a time claim it
// ([`claim`]), which is all a run needs.
static POOL_WATCH: Mutex<Option<Watch>> = Mutex::new(None);

/// The pool's watch, locked, also after a panic poisoned it: its tables
/// stay whole, as each method changes them in one step.
pub(crate) fn watch() -> MutexGuard<'static, Option<Watch>> {
    POOL_WATCH.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The write-fault handler's question: a write in a writable alias is
/// made writable again (and its page marked, if fed); anything else is
/// not ours.
/// A fault not ours whose page is writable now is stale: it waited on the
/// lock while its alias was restored and removed (a free) or the watch
/// was given back (the heaps' drop), so the write is made once more.
fn on_write(address: u64) -> bool {
    let mut watch = watch();
    let fault = watch.as_mut().map_or(Fault::NotOurs, |w| w.fault(address));
    match fault {
        Fault::Restore(span) => guard::protect(span.start, span.end - span.start, true).is_ok(),
        Fault::NotOurs => guard::writable_now(address),
    }
}

/// Claims the watch for one heaps; why not when another holds it.
pub(crate) fn claim() -> Result<(), String> {
    let mut watch = watch();
    if watch.is_some() {
        return Err("another title's heaps keep the pool in card memory".into());
    }
    *watch = Some(Watch::default());
    Ok(())
}

/// Gives the watch back, every page it protected writable again.
pub(crate) fn unclaim() {
    let mut watch = watch();
    if let Some(w) = watch.as_mut() {
        for key in w.twinned() {
            protect_all(&w.leave(key), true);
        }
    }
    *watch = None;
}

/// A heap about to open over the region at `base` (step 67.16), told to
/// the watch, when one runs, before the open and under its lock, so no
/// trim of a pool view's pages runs or starts once it is made. Dropped
/// before [`Self::opened`], as when the open panicked, it tells the watch
/// the heap never opened, so the view joins the age trim again.
pub(crate) struct HeapOpening {
    base: u64,
}

impl HeapOpening {
    /// Tells the watch; `pool_view` when the region is a view of the pool,
    /// so one the watch was never told of is counted.
    pub(crate) fn start(base: u64, pool_view: bool) -> HeapOpening {
        if let Some(w) = watch().as_mut() {
            w.heap_opening(base, pool_view);
        }
        HeapOpening { base }
    }

    /// The open returned: one that failed is told as a heap closed.
    pub(crate) fn opened(self, opened: bool) {
        let base = self.base;
        std::mem::forget(self);
        if !opened {
            heap_closed(base);
        }
    }
}

impl Drop for HeapOpening {
    fn drop(&mut self) {
        heap_closed(self.base);
    }
}

/// Tells the pool's watch, when one runs, that the heap over the region at
/// `base` closed or never opened.
pub(crate) fn heap_closed(base: u64) {
    if let Some(w) = watch().as_mut() {
        w.heap_closed(base);
    }
}

/// Makes every span of `spans` read-only, or writable with `writable`;
/// whether the OS took them all. Every span is tried, so a refusal leaves
/// no other span as it was.
pub(crate) fn protect_all(spans: &[Range<u64>], writable: bool) -> bool {
    let mut all = true;
    for span in spans {
        if let Err(e) = guard::protect(span.start, span.end - span.start, writable) {
            eprintln!(
                "[graphics] pool in VRAM: protection of {:#x}..{:#x} refused: {e}",
                span.start, span.end
            );
            all = false;
        }
    }
    all
}

/// Chunk `key` leaves the watch: every page it protected is writable
/// again.
pub(crate) fn unwatch(key: ChunkKey) {
    if let Some(w) = watch().as_mut() {
        protect_all(&w.leave(key), true);
    }
}

/// A read-only host view of one chunk of a section, unmapped on drop: the
/// source of every copy into its twin. It maps address space, not RAM:
/// the pages are the section's own.
pub(crate) struct HostView {
    at: u64,
}

// SAFETY: a mapped address, read by whichever thread copies; the view
// lives until the last holder drops it.
unsafe impl Send for HostView {}
unsafe impl Sync for HostView {}

impl HostView {
    /// The `len` bytes of chunk `key` of `section`, mapped read-only.
    fn map(section: &Section, key: ChunkKey, len: u64) -> Result<HostView, String> {
        let offset = key.index * CHUNK_PAGES * POOL_PAGE_BYTES;
        // SAFETY: the section's handle stays open for the run; the OS
        // checks the offset and length against it.
        let view = unsafe {
            MapViewOfFile(
                HANDLE(section.handle as *mut c_void),
                FILE_MAP_READ,
                (offset >> 32) as u32,
                offset as u32,
                len as usize,
            )
        };
        if view.Value.is_null() {
            return Err(format!(
                "cannot map chunk {} of the section at page {:#x}: {}",
                key.index,
                section.first,
                std::io::Error::last_os_error()
            ));
        }
        Ok(HostView {
            at: view.Value as u64,
        })
    }
}

impl Drop for HostView {
    fn drop(&mut self) {
        let view = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: self.at as *mut c_void,
        };
        // SAFETY: mapped by `map`, no copy reads it once its holder drops.
        if let Err(e) = unsafe { UnmapViewOfFile(view) } {
            eprintln!("[graphics] pool in VRAM: a host view did not unmap: {e}");
        }
    }
}

/// The card memory of a chunk twin.
enum TwinCard {
    /// Card memory the CPU writes, mapped: copied into by the CPU.
    Mapped(TitleMemory),
    /// A plain default-heap buffer, copied into by the GPU through the
    /// staging ring (step 67.15).
    Copied(ID3D12Resource),
}

/// A chunk's card-memory twin and the host view it is fed from.
pub(crate) struct PoolTwin {
    card: TwinCard,
    view: HostView,
    /// The chunk's bytes (a section's last chunk may be short).
    bytes: u64,
    /// Held from a take of its pages to the end of their copy, by a feed
    /// and by the job: without it, a feed's copy of a page could land
    /// after a job's newer copy of it, leaving the page clean and stale.
    copying: Mutex<()>,
}

impl PoolTwin {
    /// The buffer draws bind: byte `n` is chunk byte `n`.
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        match &self.card {
            TwinCard::Mapped(memory) => memory.buffer(),
            TwinCard::Copied(buffer) => buffer,
        }
    }

    /// The address of its read-only host view.
    pub(crate) fn host_at(&self) -> u64 {
        self.view.at
    }

    /// The card bytes it holds.
    pub(crate) fn card_bytes(&self) -> u64 {
        match &self.card {
            TwinCard::Mapped(memory) => memory.size(),
            // As the committed resource holds them.
            TwinCard::Copied(_) => rounded(self.bytes).unwrap_or(self.bytes),
        }
    }

    /// The byte ranges of the pages `pages` (one bit each) inside the
    /// chunk, joined where they touch.
    pub(crate) fn runs(&self, pages: u32) -> impl Iterator<Item = Range<u64>> {
        let bytes = self.bytes;
        page_runs(pages)
            .into_iter()
            .map(move |run| run.start * POOL_PAGE_BYTES..(run.end * POOL_PAGE_BYTES).min(bytes))
            .filter(|run| run.start < run.end)
    }

    /// Copies the pages `pages` (one bit each) from the host view into the
    /// mapped twin; the bytes copied. The caller holds `copying` but not
    /// the watch: a write meanwhile faults and is copied again.
    fn copy(&self, pages: u32) -> u64 {
        let TwinCard::Mapped(memory) = &self.card else {
            unreachable!("a twin copied by the GPU is never copied by the CPU");
        };
        let to = memory.mapped().expect("an upload heap is mapped");
        let mut copied = 0;
        for Range { start, end } in self.runs(pages) {
            // SAFETY: both spans lie inside the chunk's bytes, which the
            // view and the twin both hold, and never overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.view.at + start) as *const u8,
                    (to + start) as *mut u8,
                    (end - start) as usize,
                )
            };
            copied += end - start;
        }
        copied
    }
}

/// Feeds the twin of chunk `key` the pages `pages`: protected first in
/// every writable alias, then copied with the watch let go, by the CPU
/// now into a mapped twin, or by the GPU in queue work sent now
/// (step 67.15), ahead of every list sent later; the bytes. `Err` when
/// the OS refused a protection or the queue work could not be sent, so
/// the chunk is to leave, or when the watch holds no twin of it, so the
/// path is off.
pub(crate) fn feed(
    key: ChunkKey,
    pages: u32,
    twin: &Arc<PoolTwin>,
    maker: &PoolMaker,
) -> Result<u64, PoolKept> {
    let copying = lock(&twin.copying);
    let copied = maker
        .copied()
        .filter(|_| matches!(twin.card, TwinCard::Copied(_)));
    let (taken, number) = {
        let mut watch = watch();
        let Some(w) = watch.as_mut() else {
            return Err(PoolKept::Unavailable);
        };
        let Some((taken, protect)) = w.feed(key, pages) else {
            return Err(PoolKept::Unavailable);
        };
        if !protect_all(&protect, false) {
            protect_all(&protect, true);
            return Err(PoolKept::ProtectRefused);
        }
        let number = match copied {
            Some(_) => w.copy_queued(key, taken),
            None => 0,
        };
        (taken, number)
    };
    let Some((gpu, copier)) = copied else {
        return Ok(twin.copy(taken));
    };
    // The queue work takes the lock again, on the submitter thread.
    drop(copying);
    let bytes = twin.runs(taken).map(|run| run.end - run.start).sum();
    let work = copy_in(key, number, taken, twin.clone(), copier.clone());
    if let Err(why) = gpu.queue().in_order(work) {
        eprintln!("[graphics] pool in VRAM: a feed's copy: {why}; the chunk keeps its own heaps");
        return Err(PoolKept::CopyFailed);
    }
    Ok(bytes)
}

/// The queue work of a feed of a twin copied by the GPU: the pages
/// `pages` of chunk `key` read into the staging ring and copied into
/// `twin`, numbered `number` by the watch, then fit to trim again.
fn copy_in(
    key: ChunkKey,
    number: u64,
    pages: u32,
    twin: Arc<PoolTwin>,
    copier: Arc<Mutex<PoolCopier>>,
) -> InOrder {
    Box::new(move |queue| {
        let _copying = lock(&twin.copying);
        let mut copier = lock(&copier);
        let put = copier.put(queue, &twin, twin.runs(pages));
        if let Err(why) = put.and_then(|_| copier.flush(queue)) {
            copier.fail(why);
        }
        if let Some(w) = watch().as_mut() {
            w.copied(key, number, pages);
        }
    })
}

/// How chunk twins are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolTwinKind {
    /// In card memory the CPU writes, made on this path (steps 67.11,
    /// 67.14).
    Mapped(CardPath),
    /// In plain VRAM, filled by GPU copies (step 67.15).
    Copied,
}

/// What makes chunk twins: the device, the card budget and the one cap
/// shared with the twins and the upload homes.
pub(crate) struct PoolMaker {
    pub(crate) device: ID3D12Device,
    /// How the twins' card memory is made (steps 67.14, 67.15).
    pub(crate) kind: PoolTwinKind,
    /// The replayer's context and the copier of [`PoolTwinKind::Copied`]
    /// twins, once the heaps replay: without them no such twin is made.
    pub(crate) gpu: Option<Arc<GpuContext>>,
    pub(crate) copier: Option<Arc<Mutex<PoolCopier>>>,
    /// The staging ring's bytes for the copier.
    pub(crate) staging_bytes: u64,
    pub(crate) adapter: Option<Adapter>,
    /// `ANACONDA_VRAM_MIB`, 0 for none.
    pub(crate) cap: u64,
    /// Held while card memory is judged and made, shared with the twins
    /// and the homes.
    pub(crate) making: Arc<Mutex<()>>,
    pub(crate) twins: Option<Arc<TwinCounts>>,
    pub(crate) homes: Option<Arc<HomeCounts>>,
    pub(crate) counts: Arc<PoolCounts>,
}

impl PoolMaker {
    /// The context and copier twins in plain VRAM are filled with, on
    /// that path once the heaps replay.
    pub(crate) fn copied(&self) -> Option<(&Arc<GpuContext>, &Arc<Mutex<PoolCopier>>)> {
        Some((self.gpu.as_ref()?, self.copier.as_ref()?))
    }

    /// The card bytes twins, homes and chunk twins hold now.
    fn card_bytes(&self) -> u64 {
        let twins = self.twins.as_ref().map_or(0, |t| t.seen().twin_bytes);
        let homes = self.homes.as_ref().map_or(0, |h| h.bytes());
        twins
            .saturating_add(homes)
            .saturating_add(self.counts.twin_bytes())
    }

    /// The twin of chunk `key` of `section`, or why it keeps RAM. Installs
    /// the write-fault handler at the first, so it runs before every
    /// handler registered at start.
    pub(crate) fn make(&self, section: &Section, key: ChunkKey) -> Result<PoolTwin, PoolKept> {
        if let Err(e) = guard::install(on_write) {
            eprintln!("[graphics] pool in VRAM: the write-fault handler did not install: {e}");
            return Err(PoolKept::Unavailable);
        }
        if self.kind == PoolTwinKind::Copied && self.copied().is_none() {
            eprintln!(
                "[graphics] pool in VRAM: no copier for chunk twins in plain VRAM (no replayer, or \
                 its staging ring was refused)"
            );
            return Err(PoolKept::Unavailable);
        }
        let bytes = section.chunk_bytes(key.index);
        let _making = self.making.lock().unwrap_or_else(PoisonError::into_inner);
        let budget = self
            .adapter
            .as_ref()
            .and_then(Adapter::video_memory)
            .map(|v| (v.local.budget, v.local.usage));
        let fitted = |bytes| {
            budget.is_some_and(|(budget, usage)| fits(budget, usage, bytes, 0))
                && within_cap(self.cap, self.card_bytes(), bytes, 0)
        };
        let refused = |why: String| {
            eprintln!("[graphics] pool in VRAM: {why}; the chunk stays in system RAM");
            PoolKept::Spilled
        };
        let card = match self.kind {
            PoolTwinKind::Mapped(card) => {
                // The vendor's free bytes are asked before the heap only:
                // once made, they no longer count it.
                if !fitted(bytes) || !card.has_room(&self.device, bytes) {
                    return Err(PoolKept::Spilled);
                }
                let memory = TitleMemory::upload(&self.device, card, bytes).map_err(refused)?;
                // A heap padded for a map off the grain holds more: judged
                // as is against budget and cap; not against the vendor's
                // free bytes again, as the padding is one 64 KiB grain, far
                // inside the reserve.
                if memory.size() > bytes && !fitted(memory.size()) {
                    return Err(PoolKept::Spilled);
                }
                TwinCard::Mapped(memory)
            }
            PoolTwinKind::Copied => {
                if !rounded(bytes).is_some_and(fitted) {
                    return Err(PoolKept::Spilled);
                }
                TwinCard::Copied(make_twin(&self.device, bytes).map_err(refused)?)
            }
        };
        let view = HostView::map(section, key, bytes).map_err(refused)?;
        let twin = PoolTwin {
            card,
            view,
            bytes,
            copying: Mutex::new(()),
        };
        self.counts.twin_made(twin.card_bytes());
        Ok(twin)
    }
}

/// The copy job of one execute, for [`Queue::in_order`]: on the submitter
/// thread, before the execute's lists, it sets the pins to the reads in
/// flight (also with no twin, so the pins never grow past one execute's
/// reads), then for each twinned chunk takes its dirty pages, protects
/// them and copies them in. A chunk whose protection was refused or that
/// is hot is put in `leaving` for the next execute. Once read tracking
/// has stopped, every chunk is leaving and nothing says which pages a
/// read wrote: each twin is copied whole, protecting nothing, so this
/// execute's lists read no stale page. With `copier` (step 67.15) the
/// twins are filled by GPU copies through its staging ring, put on the
/// queue here, ahead of the lists.
///
/// [`Queue::in_order`]: super::queue::Queue::in_order
pub(crate) fn job(
    twins: Vec<(ChunkKey, Arc<PoolTwin>)>,
    reads: Option<Arc<PendingReads>>,
    counts: Arc<PoolCounts>,
    leaving: Arc<Mutex<Vec<(ChunkKey, PoolKept)>>>,
    trim: Option<Arc<TrimSignal>>,
    copier: Option<Arc<Mutex<PoolCopier>>>,
) -> InOrder {
    Box::new(move |queue| {
        let tracking = {
            let mut watch = watch();
            let Some(w) = watch.as_mut() else {
                return;
            };
            // Inside the watch's lock: a read issued after this pins its
            // span after the job lets go.
            let spans = match reads.as_ref() {
                Some(reads) => reads.in_flight(overlapped_done),
                None => Some(Vec::new()),
            };
            let tracking = spans.is_some();
            w.set_pins(spans.unwrap_or_default());
            tracking
        };
        if twins.is_empty() {
            return;
        }
        let mut copied = 0;
        // The pages taken for the copier, fit to trim once it read them.
        let mut queued = Vec::new();
        let mut failed = None;
        for (key, twin) in twins {
            let _copying = lock(&twin.copying);
            let mut hot = false;
            let pages = if tracking {
                let mut watch = watch();
                let Some(w) = watch.as_mut() else {
                    return;
                };
                let cleaned = w.clean(key);
                if !protect_all(&cleaned.protect, false) {
                    protect_all(&cleaned.protect, true);
                    lock(&leaving).push((key, PoolKept::ProtectRefused));
                }
                counts.faults(w.faults());
                if copier.is_some() {
                    let number = w.copy_queued(key, cleaned.pages);
                    queued.push((key, number, cleaned.pages));
                }
                hot = cleaned.hot;
                cleaned.pages
            } else {
                u32::MAX
            };
            match &copier {
                None => copied += twin.copy(pages),
                Some(copier) => match lock(copier).put(queue, &twin, twin.runs(pages)) {
                    Ok(bytes) => copied += bytes,
                    Err(why) => {
                        failed = Some(why);
                        break;
                    }
                },
            }
            if hot {
                lock(&leaving).push((key, PoolKept::Hot));
            }
        }
        if let Some(copier) = &copier {
            let mut copier = lock(copier);
            let flushed = match failed {
                Some(why) => Err(why),
                None => copier.flush(queue),
            };
            if let Err(why) = flushed {
                // Draws of this execute bind the twins: without the copy
                // they would read stale bytes, so the replay ends here.
                copier.fail(why);
            }
            drop(copier);
            if let Some(w) = watch().as_mut() {
                for (key, number, pages) in queued {
                    w.copied(key, number, pages);
                }
            }
        }
        counts.job(copied);
        if let Some(trim) = trim {
            trim.job_done();
        }
    })
}

/// What wakes the trim thread: the jobs since its last sample, its stop,
/// and with the age trim on, time.
pub(crate) struct TrimSignal {
    jobs: AtomicU32,
    state: Mutex<TrimState>,
    wake: Condvar,
}

/// [`TrimSignal`]'s state under its lock.
#[derive(Clone, Copy, Debug, Default)]
struct TrimState {
    /// A job made a sample due.
    due: bool,
    /// The thread is to stop.
    stop: bool,
    /// A sample also falls due after [`TRIM_PERIOD`] (the age trim on).
    timed: bool,
}

impl TrimSignal {
    /// A copy job ran: every [`TRIM_EVERY_JOBS`]th wakes the thread.
    fn job_done(&self) {
        if self.jobs.fetch_add(1, Ordering::Relaxed) % TRIM_EVERY_JOBS == TRIM_EVERY_JOBS - 1 {
            lock(&self.state).due = true;
            self.wake.notify_one();
        }
    }

    /// Whether a sample also falls due after [`TRIM_PERIOD`] with no job:
    /// with the age trim on, as chunks with no twin age with no copy job
    /// (step 67.16); off, only jobs wake the thread, as before.
    pub(crate) fn timed(&self, on: bool) {
        lock(&self.state).timed = on;
        // A wait under way takes the new rule now.
        self.wake.notify_one();
    }

    /// Waits for a sample to be due: a job's wake, or [`TRIM_PERIOD`] when
    /// timed. `false` once the thread is to stop. Blocks on the condition
    /// variable, never a spin.
    fn wait(&self) -> bool {
        let mut state = lock(&self.state);
        // A deadline, not a fresh period per wake: a spurious wake must not
        // restart the period, and a timed-out wait can end a little early
        // on a coarse system timer, so the clock decides.
        let deadline = Instant::now() + TRIM_PERIOD;
        loop {
            if state.due || state.stop {
                break;
            }
            if state.timed {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                state = self
                    .wake
                    .wait_timeout(state, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            } else {
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
        state.due = false;
        !state.stop
    }

    /// None due, not stopped, not timed.
    fn new() -> TrimSignal {
        TrimSignal {
            jobs: AtomicU32::new(0),
            state: Mutex::new(TrimState::default()),
            wake: Condvar::new(),
        }
    }
}

/// The `pool-trim` thread, stopped and joined on drop. Never a title
/// thread; it sleeps until a job wakes it or, timed, [`TRIM_PERIOD`]
/// passes.
pub(crate) struct Trimmer {
    signal: Arc<TrimSignal>,
    thread: Option<JoinHandle<()>>,
}

impl Trimmer {
    /// Starts the thread, counting into `counts`; why not when the OS
    /// refused it.
    pub(crate) fn start(counts: Arc<PoolCounts>) -> Result<Trimmer, String> {
        let signal = Arc::new(TrimSignal::new());
        let woken = signal.clone();
        let thread = std::thread::Builder::new()
            .name("pool-trim".into())
            .spawn(move || {
                while woken.wait() {
                    if !trim_sample(&counts) {
                        break;
                    }
                }
            })
            .map_err(|e| format!("the trim thread did not start: {e}"))?;
        Ok(Trimmer {
            signal,
            thread: Some(thread),
        })
    }

    /// What the copy jobs wake it with.
    pub(crate) fn signal(&self) -> Arc<TrimSignal> {
        self.signal.clone()
    }
}

impl Drop for Trimmer {
    fn drop(&mut self) {
        lock(&self.signal.state).stop = true;
        self.signal.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One trim sample, a batch of chunks at a time ([`Watch::trim_batch`]):
/// asks whether the pages out came back, then trims the quiet ones, a
/// piece of a chunk at a time under [`POOL_WATCH`] ([`anaconda_memory::pool::HOLD_MOST_SPANS`]
/// OS calls at most, or one page's views), so no chunk leaves (and no
/// heap opens over its aliases) while its pages are trimmed, and no write
/// is lost: a fed clean page is read-only in every writable alias, so a
/// write meanwhile waits in the handler; a page of a chunk with no twin
/// is only trimmed by age, its contents kept (step 67.16). The lock is
/// let go between batches and pieces, so a title thread waits on it for
/// one of them at most. Ends by reading the process's hard faults, here
/// and not on a title thread, as the read walks the system's process
/// list. `false` once a trim unlocked locked pages: trimming stops for
/// the run.
pub(crate) fn trim_sample(counts: &PoolCounts) -> bool {
    let mut cursor = SampleCursor::default();
    let mut held = Duration::ZERO;
    let done = 'sample: {
        loop {
            let Some((batch, more)) = holding(counts, &mut held, |w| w.trim_batch(&mut cursor))
            else {
                break 'sample false;
            };
            if !trim_listed(batch, counts, &mut held) {
                break 'sample false;
            }
            if !more {
                break;
            }
        }
        holding(counts, &mut held, |w| {
            counts.trimmed(w.out_pages());
            // Faults also between jobs, so the memory line is current.
            counts.faults(w.faults());
            counts.sampled(w.age_seen());
        })
        .is_some()
    };
    counts.sample_held(held);
    if done {
        counts.hard_faults(host_hard_faults());
    }
    done
}

/// `work` on the watch under [`POOL_WATCH`], the hold timed into `counts`
/// and added to the sample's `held` (step 67.16: title threads wait on
/// it); `None` once the watch was given back.
fn holding<T>(
    counts: &PoolCounts,
    held: &mut Duration,
    work: impl FnOnce(&mut Watch) -> T,
) -> Option<T> {
    let mut watch = watch();
    let started = Instant::now();
    let done = watch.as_mut().map(work);
    let took = started.elapsed();
    drop(watch);
    counts.held(took);
    *held += took;
    done
}

/// Runs `piece` on chunk `key`'s pages `bits` under [`POOL_WATCH`], a hold
/// per piece: each takes the pages it handled out of the rest, until none
/// is left or a piece handles none. `false` once a piece says to stop, or
/// the watch was given back.
fn in_pieces(
    counts: &PoolCounts,
    held: &mut Duration,
    mut bits: u32,
    mut piece: impl FnMut(&mut Watch, u32) -> Option<u32>,
) -> bool {
    while bits != 0 {
        match holding(counts, held, |w| piece(w, bits)) {
            Some(Some(0)) => return true,
            Some(Some(handled)) => bits &= !handled,
            Some(None) | None => return false,
        }
    }
    true
}

/// Checks and trims what one batch of a sample listed, a piece of a chunk
/// per hold of [`POOL_WATCH`]; `false` once a trim unlocked locked pages,
/// or the watch was given back.
fn trim_listed(sample: TrimSample, counts: &PoolCounts, held: &mut Duration) -> bool {
    let mut buffer = Vec::new();
    for (key, bits) in sample.check {
        let checked = in_pieces(counts, held, bits, |w, bits| {
            let (bits, spans) = w.to_check(key, bits);
            let present = present_of(&spans, &mut buffer, counts);
            // A page seen present is back, whatever another query answered.
            let (back, kept) = w.came_back(key, bits & present);
            counts.came_back(back.count_ones(), kept.count_ones());
            Some(bits)
        });
        if !checked {
            return false;
        }
    }
    for (key, bits) in sample.trim {
        let trimmed = in_pieces(counts, held, bits, |w, bits| {
            let (bits, spans) = w.to_trim(key, bits);
            if bits == 0 {
                return Some(0);
            }
            let mut worst = Trim::Trimmed;
            for span in &spans {
                match guard::trim(span.at, span.len()) {
                    Trim::Trimmed => {}
                    Trim::Refused if worst == Trim::Trimmed => worst = Trim::Refused,
                    Trim::Refused => {}
                    Trim::Unlocked => worst = Trim::Unlocked,
                }
            }
            match worst {
                Trim::Trimmed => {
                    w.trimmed(key, bits);
                }
                // Pages trimmed through some views only come back on use:
                // nothing is lost, they are only not counted, and wait
                // their quiet samples again before the next try.
                Trim::Refused => {
                    counts.trim_refused();
                    w.trim_refused(key, bits);
                }
                Trim::Unlocked => {
                    eprintln!(
                        "[graphics] pool in VRAM: a trim found pool pages locked and unlocked \
                         them; no more pool pages are trimmed this run"
                    );
                    counts.trim_unlocked();
                    counts.trimmed(w.out_pages());
                    return None;
                }
            }
            Some(bits)
        });
        if !trimmed {
            return false;
        }
    }
    true
}

/// The pages of `spans` the OS says are in the working set in any of
/// them, one bit each; a refused query is counted into `counts`.
fn present_of(spans: &[PageSpan], buffer: &mut Vec<WorkingSetPage>, counts: &PoolCounts) -> u32 {
    let mut present = 0u32;
    let mut refused = false;
    for span in spans {
        match guard::present(span.at, span.len(), buffer) {
            Some(masks) => {
                for (page, mask) in (span.first..).zip(masks) {
                    if mask != 0 {
                        present |= 1 << page;
                    }
                }
            }
            None => refused = true,
        }
    }
    if refused {
        counts.trim_refused();
    }
    present
}

/// The lock, also after a panic poisoned it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_memory::pool::Alias;

    #[test]
    fn a_heap_open_that_panicked_or_failed_gives_its_view_back_to_the_age_trim() {
        const AT: u64 = 0x1_0000_0000;
        claim().unwrap();
        if let Some(w) = watch().as_mut() {
            w.trim_by_age(true);
            w.section(Section {
                first: 1,
                pages: CHUNK_PAGES,
                handle: 0,
            });
            // Read-only, so no page of it is ever protected.
            let alias = Alias {
                len: POOL_PAGE_BYTES,
                page: 1,
                writable: false,
            };
            w.add_alias(AT, alias);
        }
        let heaped = || watch().as_ref().unwrap().age_seen().heaped_chunks;
        let panicked = std::panic::catch_unwind(|| {
            let _opening = HeapOpening::start(AT, true);
            assert_eq!(heaped(), 1, "counted before the open");
            panic!("a synthetic open that panics");
        });
        assert!(panicked.is_err());
        assert_eq!(heaped(), 0, "the unwind told the watch");
        HeapOpening::start(AT, true).opened(false);
        assert_eq!(heaped(), 0, "a failed open told the watch");
        HeapOpening::start(AT, true).opened(true);
        assert_eq!(heaped(), 1, "an open heap stays counted");
        heap_closed(AT);
        assert_eq!(heaped(), 0);
        unclaim();
    }

    #[test]
    fn a_stopped_signal_ends_the_wait() {
        let signal = TrimSignal::new();
        lock(&signal.state).stop = true;
        assert!(!signal.wait(), "stopped");
    }

    #[test]
    fn a_timed_sample_falls_due_after_its_period_with_no_job() {
        let signal = TrimSignal::new();
        signal.timed(true);
        let started = Instant::now();
        assert!(signal.wait(), "not stopped");
        assert!(started.elapsed() >= TRIM_PERIOD);
    }

    #[test]
    fn an_untimed_sample_waits_for_a_job_as_before_the_age_trim() {
        let signal = Arc::new(TrimSignal::new());
        let waiter = signal.clone();
        // Before the spawn: a thread the system starts late would time less
        // than the sleep below.
        let started = Instant::now();
        let waiting = std::thread::spawn(move || (waiter.wait(), started.elapsed()));
        std::thread::sleep(TRIM_PERIOD * 2);
        for _ in 0..TRIM_EVERY_JOBS {
            signal.job_done();
        }
        let (going, waited) = waiting.join().unwrap();
        assert!(going, "not stopped");
        assert!(waited >= TRIM_PERIOD * 2, "only the job woke it");
    }
}
