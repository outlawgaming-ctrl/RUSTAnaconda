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
//! Lock order: replay, making, held, a twin's copy lock, [`POOL_WATCH`],
//! the pending reads' own lock. The handler takes [`POOL_WATCH`] and
//! nothing else; no thread writes title memory while it holds it, and
//! every protection change of an alias is made under it, so a fault and a
//! clean never interleave. A twin's copy lock is held from the take of its
//! pages to the end of their copy, so a feed and a job never copy one
//! page at once, the older bytes last.
//!
//! Known risk: a title thread suspended (`SuspendThread`) while it holds
//! [`POOL_WATCH`] in the handler, for the microseconds of one fault, makes
//! every other pool fault, the job and the trim wait until it is resumed;
//! should the title never resume it before writing a fed page, the process
//! hangs. The handler waits on the lock rather than spin with
//! `try_lock` (coding rule 22); a lock-free dirty mark is the fix should a
//! run show the hang.

use super::context::Adapter;
use super::queue::InOrder;
use super::title_memory::TitleMemory;
use crate::card_memory::CardPath;
use anaconda_memory::homes::HomeCounts;
use anaconda_memory::pool::{
    page_runs, ChunkKey, Fault, PoolCounts, PoolKept, Section, Watch, CHUNK_PAGES, TRIM_EVERY_JOBS,
};
use anaconda_memory::reads::PendingReads;
use anaconda_memory::touch::POOL_PAGE_BYTES;
use anaconda_memory::twins::{fits, within_cap, TwinCounts};
use anaconda_watch::guard;
use anaconda_watch::{overlapped_done, Trim};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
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

/// A chunk's card-memory twin and the host view it is fed from.
pub(crate) struct PoolTwin {
    memory: TitleMemory,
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
        self.memory.buffer()
    }

    /// The address of its read-only host view.
    pub(crate) fn host_at(&self) -> u64 {
        self.view.at
    }

    /// The card bytes it holds.
    pub(crate) fn card_bytes(&self) -> u64 {
        self.memory.size()
    }

    /// Copies the pages `pages` (one bit each) from the host view into the
    /// twin; the bytes copied. The caller holds `copying` but not the
    /// watch: a write meanwhile faults and is copied again.
    fn copy(&self, pages: u32) -> u64 {
        let to = self.memory.mapped().expect("an upload heap is mapped");
        let mut copied = 0;
        for run in page_runs(pages) {
            let start = run.start * POOL_PAGE_BYTES;
            let end = (run.end * POOL_PAGE_BYTES).min(self.bytes);
            if start >= end {
                continue;
            }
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
/// every writable alias, then copied with the watch let go. `Err` when
/// the OS refused a protection, so the chunk is to leave, or when the
/// watch holds no twin of it, so the path is off.
pub(crate) fn feed(key: ChunkKey, pages: u32, twin: &PoolTwin) -> Result<u64, PoolKept> {
    let _copying = lock(&twin.copying);
    let taken = {
        let mut watch = watch();
        let Some((taken, protect)) = watch.as_mut().and_then(|w| w.feed(key, pages)) else {
            return Err(PoolKept::Unavailable);
        };
        if !protect_all(&protect, false) {
            protect_all(&protect, true);
            return Err(PoolKept::ProtectRefused);
        }
        taken
    };
    Ok(twin.copy(taken))
}

/// What makes chunk twins: the device, the card budget and the one cap
/// shared with the twins and the upload homes.
pub(crate) struct PoolMaker {
    pub(crate) device: ID3D12Device,
    /// How the twins' card memory is made (step 67.14).
    pub(crate) card: CardPath,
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
        // The vendor's free bytes are asked before the heap only: once
        // made, they no longer count it.
        if !fitted(bytes) || !self.card.has_room(&self.device, bytes) {
            return Err(PoolKept::Spilled);
        }
        let refused = |why: String| {
            eprintln!("[graphics] pool in VRAM: {why}; the chunk stays in system RAM");
            PoolKept::Spilled
        };
        let memory = TitleMemory::upload(&self.device, self.card, bytes).map_err(refused)?;
        // A heap padded for a map off the grain holds more: judged as is
        // against budget and cap; not against the vendor's free bytes
        // again, as the padding is one 64 KiB grain, far inside the reserve.
        if memory.size() > bytes && !fitted(memory.size()) {
            return Err(PoolKept::Spilled);
        }
        let view = HostView::map(section, key, bytes).map_err(refused)?;
        self.counts.twin_made(memory.size());
        Ok(PoolTwin {
            memory,
            view,
            bytes,
            copying: Mutex::new(()),
        })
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
/// execute's lists read no stale page.
///
/// [`Queue::in_order`]: super::queue::Queue::in_order
pub(crate) fn job(
    twins: Vec<(ChunkKey, Arc<PoolTwin>)>,
    reads: Option<Arc<PendingReads>>,
    counts: Arc<PoolCounts>,
    leaving: Arc<Mutex<Vec<(ChunkKey, PoolKept)>>>,
    trim: Option<Arc<TrimSignal>>,
) -> InOrder {
    Box::new(move |_queue| {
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
        for (key, twin) in twins {
            let _copying = lock(&twin.copying);
            if !tracking {
                copied += twin.copy(u32::MAX);
                continue;
            }
            let cleaned = {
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
                cleaned
            };
            copied += twin.copy(cleaned.pages);
            if cleaned.hot {
                lock(&leaving).push((key, PoolKept::Hot));
            }
        }
        counts.job(copied);
        if let Some(trim) = trim {
            trim.job_done();
        }
    })
}

/// What wakes the trim thread: the jobs since its last sample, and its
/// stop.
pub(crate) struct TrimSignal {
    jobs: AtomicU32,
    /// `(due, stop)`.
    state: Mutex<(bool, bool)>,
    wake: Condvar,
}

impl TrimSignal {
    /// A copy job ran: every [`TRIM_EVERY_JOBS`]th wakes the thread.
    fn job_done(&self) {
        if self.jobs.fetch_add(1, Ordering::Relaxed) % TRIM_EVERY_JOBS == TRIM_EVERY_JOBS - 1 {
            lock(&self.state).0 = true;
            self.wake.notify_one();
        }
    }

    /// Waits for a sample to be due; `false` once the thread is to stop.
    fn wait(&self) -> bool {
        let mut state = lock(&self.state);
        while !state.0 && !state.1 {
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.0 = false;
        !state.1
    }
}

/// The `pool-trim` thread, stopped and joined on drop. Never a title
/// thread; it sleeps until a job wakes it.
pub(crate) struct Trimmer {
    signal: Arc<TrimSignal>,
    thread: Option<JoinHandle<()>>,
}

impl Trimmer {
    /// Starts the thread, counting into `counts`; why not when the OS
    /// refused it.
    pub(crate) fn start(counts: Arc<PoolCounts>) -> Result<Trimmer, String> {
        let signal = Arc::new(TrimSignal {
            jobs: AtomicU32::new(0),
            state: Mutex::new((false, false)),
            wake: Condvar::new(),
        });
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
        lock(&self.signal.state).1 = true;
        self.signal.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One trim sample: asks whether the pages out came back, then trims the
/// quiet ones, a chunk at a time under [`POOL_WATCH`], so no chunk leaves
/// (and no heap opens over its aliases) while its pages are trimmed, and
/// no write is lost: a fed clean page is read-only in every writable
/// alias, so a write meanwhile waits in the handler. `false` once a trim
/// unlocked locked pages: trimming stops for the run.
pub(crate) fn trim_sample(counts: &PoolCounts) -> bool {
    let sample = match watch().as_mut() {
        Some(w) => w.trim_sample(),
        None => return false,
    };
    let mut buffer = Vec::new();
    for (key, bits) in sample.check {
        let mut watch = watch();
        let Some(w) = watch.as_mut() else {
            return false;
        };
        let (bits, spans) = w.to_check(key, bits);
        let mut present = 0u32;
        let mut refused = false;
        for span in &spans {
            match guard::present(span.at, span.len(), &mut buffer) {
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
        // A page seen present is back, whatever another query answered.
        let (back, kept) = w.came_back(key, bits & present);
        counts.came_back(back.count_ones(), kept.count_ones());
    }
    for (key, bits) in sample.trim {
        let mut watch = watch();
        let Some(w) = watch.as_mut() else {
            return false;
        };
        let (bits, spans) = w.to_trim(key, bits);
        if bits == 0 {
            continue;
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
            // nothing is lost, they are only not counted, and wait their
            // quiet samples again before the next try.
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
                return false;
            }
        }
    }
    if let Some(w) = watch().as_ref() {
        counts.trimmed(w.out_pages());
        // Faults also between jobs, so the memory line is current.
        counts.faults(w.faults());
    }
    true
}

/// The lock, also after a panic poisoned it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
