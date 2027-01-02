//! Card-memory twins of title memory that only draws and dispatches' tables
//! of learned commits read (docs/design.md §2.2, §2.5;
//! docs/shader-draw-form.md §12.4 steps 67.5 and 123): the OS's write
//! watch over a title region, the copy job that brings the pages the CPU
//! wrote into each twin before an execute's lists, and the start-up probe
//! that decides whether the device takes write-watched memory at all.
//!
//! Which region has a twin, and when, is [`super::title_memory`]'s; what
//! a use does to it and how pages become copies is
//! [`anaconda_memory::twins`].
//!
//! The job runs on the direct queue's submitter thread, in queue order
//! before the lists of the execute that sent it ([`Queue::in_order`]), so
//! the copies are ordered before every list that binds a twin with no
//! wait. Each twin's [`WriteWatch`] (`anaconda_watch`) reads and resets
//! its written pages with one call, so no write between a read and a
//! reset is lost, and it resets before the GPU copies: a write that lands
//! during the copy is listed again at the next execute. A new watch starts
//! all dirty, so a new twin is copied whole. Before the resets, the job
//! sweeps the title's file reads ([`PendingReads`], step 67.5b) and marks
//! the pages of each read in flight or ended since the last job in every
//! twin it touches: the OS's watch misses a read pending at a reset. The
//! GPU copies from the
//! buffer placed over the title's own pages, so no CPU thread touches the
//! bytes and no staging memory exists.
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::{buffer_desc, committed};
use super::context::GpuContext;
use super::queue::InOrder;
use super::tiles::{read_back, run_once};
use super::timeline::Timeline;
use super::title_memory::TitleMemory;
use anaconda_memory::reads::{PendingReads, Swept};
use anaconda_memory::twins::{coalesce, Run, TwinCounts};
use anaconda_watch::{overlapped_done, WriteWatch, MEM_WRITE_WATCH};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    VIRTUAL_ALLOCATION_TYPE,
};

/// A twin's card-memory buffer for a region of `len` bytes.
pub(crate) fn make_twin(device: &ID3D12Device, len: u64) -> Result<ID3D12Resource, String> {
    committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &buffer_desc(len),
        D3D12_RESOURCE_STATE_COMMON,
        None,
    )
}

/// A twin made for a region: the buffer its readers bind, and the write watch
/// over the region's title pages that says what to copy into it.
#[derive(Clone, Debug)]
pub(crate) struct MadeTwin {
    /// The card-memory buffer.
    pub buffer: ID3D12Resource,
    /// Made with the buffer, so a new twin starts all dirty. Locked only
    /// by the copy job, on the submitter thread.
    pub watch: Arc<Mutex<WriteWatch>>,
}

/// One twin as an execute's copy job sees it.
#[derive(Clone)]
pub(crate) struct CopyIn {
    /// The region's title address.
    pub base: u64,
    /// Its bytes.
    pub len: u64,
    /// The twin.
    pub twin: MadeTwin,
    /// The buffer over the title's pages, the copies' source.
    pub source: ID3D12Resource,
}

/// One direct command list of buffer copies and its allocator, closed
/// between uses: what every copy job on the direct queue records into
/// (the twins' [`Copier`], and the pool's chunk twins, step 67.15).
pub(crate) struct CopyList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Whose list it is, as the errors name it (`"the twins'"`).
    owner: &'static str,
}

impl CopyList {
    /// A closed list on `device`, its errors naming `owner`.
    pub(crate) fn new(device: &ID3D12Device, owner: &'static str) -> Result<CopyList, String> {
        // SAFETY: a live device.
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .map_err(|e| format!("cannot make {owner} command allocator: {e}"))?;
        // SAFETY: a live device and allocator; no initial pipeline.
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .map_err(|e| format!("cannot make {owner} command list: {e}"))?;
        // SAFETY: the list was just made open.
        unsafe { list.Close() }.map_err(|e| format!("cannot close {owner} list: {e}"))?;
        Ok(CopyList {
            allocator,
            list,
            owner,
        })
    }

    /// Opens the closed list to record into.
    ///
    /// # Safety
    /// The GPU is done with everything the list last recorded.
    pub(crate) unsafe fn open(&self) -> Result<(), String> {
        let owner = self.owner;
        self.allocator
            .Reset()
            .map_err(|e| format!("cannot reset {owner} allocator: {e}"))?;
        self.list
            .Reset(&self.allocator, None)
            .map_err(|e| format!("cannot reset {owner} list: {e}"))
    }

    /// The list, to record other copies into while it is open.
    pub(crate) fn recording(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Records a copy of `bytes` from `source` at `from` to `target` at
    /// `to`.
    ///
    /// # Safety
    /// The list is open, and both buffers live until the GPU has run it.
    pub(crate) unsafe fn copy(
        &self,
        target: &ID3D12Resource,
        to: u64,
        source: &ID3D12Resource,
        from: u64,
        bytes: u64,
    ) {
        self.list.CopyBufferRegion(target, to, source, from, bytes);
    }

    /// Closes the open list and puts it on `queue`.
    ///
    /// # Safety
    /// Only the queue's submitter thread calls it, in queue work
    /// ([`Queue::in_order`]).
    pub(crate) unsafe fn execute(&self, queue: &ID3D12CommandQueue) -> Result<(), String> {
        let owner = self.owner;
        self.list
            .Close()
            .map_err(|e| format!("cannot close {owner} list: {e}"))?;
        let list: ID3D12CommandList = self
            .list
            .cast()
            .map_err(|e| format!("{owner} list is no command list: {e}"))?;
        queue.ExecuteCommandLists(&[Some(list)]);
        Ok(())
    }
}

/// What the copy job keeps from one execute to the next: its list and
/// where it says what it did. Used on the submitter thread only, behind
/// a lock no other thread waits on.
pub(crate) struct Copier {
    list: CopyList,
    counts: Arc<TwinCounts>,
    /// The title's file reads, swept once per job.
    reads: Arc<PendingReads>,
    /// The regions whose copy-in failed: copied whole, and to leave the
    /// twins at the next execute.
    failed: Arc<Mutex<Vec<u64>>>,
    /// Failed when the job cannot copy, so the replay ends rather than
    /// draws reading a stale twin.
    timeline: Arc<Timeline>,
}

impl Copier {
    /// The job's list on `gpu`, closed, saying what it does to `counts`
    /// and `failed`, and sweeping `reads`.
    pub(crate) fn new(
        gpu: &GpuContext,
        counts: Arc<TwinCounts>,
        reads: Arc<PendingReads>,
        failed: Arc<Mutex<Vec<u64>>>,
    ) -> Result<Copier, String> {
        Ok(Copier {
            list: CopyList::new(gpu.device(), "the twins'")?,
            counts,
            reads,
            failed,
            timeline: gpu.queue().shared_timeline(),
        })
    }

    /// The runs of `copy` to bring into its twin, counted: the pages
    /// written since its watch was last read (all of them for a new
    /// twin) with the pages of the file reads `swept` lists, or the whole
    /// region when the read fails (then said in `failed`).
    fn runs(&self, copy: &CopyIn, swept: &Swept) -> Vec<Run> {
        let mut watch = lock(&copy.twin.watch);
        // Marked before the reset, so a read that ends after it is listed
        // again at the next job.
        for range in swept.within(copy.base..copy.base + copy.len) {
            self.counts.read_marked(range.end - range.start);
            watch.mark(range);
        }
        let written = watch.take().map_err(|e| e.to_string());
        drop(watch);
        let dirty = written.and_then(|written| {
            // Inside the region: the watch refuses a page outside it.
            let offsets: Vec<Range<u64>> = written
                .iter()
                .map(|r| r.start - copy.base..r.end - copy.base)
                .collect();
            coalesce(&offsets, copy.len)
        });
        match dirty {
            Ok(dirty) if dirty.bytes() == copy.len => {
                self.counts.copied_whole(copy.len);
                dirty.runs
            }
            Ok(dirty) => {
                self.counts.copied(&dirty);
                dirty.runs
            }
            Err(why) => {
                eprintln!(
                    "[graphics] VRAM twins: the watch of {:#x}: {why}; the region is copied whole and leaves the twins",
                    copy.base
                );
                lock(&self.failed).push(copy.base);
                self.counts.copied_whole(copy.len);
                vec![Run {
                    offset: 0,
                    bytes: copy.len,
                }]
            }
        }
    }

    /// Records and runs the copies of `copies` on `queue`; why not.
    // shortcut: the copies go on the direct queue, ahead of the lists in
    // queue order, not on a copy queue with a fence wait as design §2.2
    // has it; move them to a copy queue once a run shows the job's time on
    // the direct queue matters.
    fn run(&mut self, queue: &ID3D12CommandQueue, copies: &[CopyIn]) -> Result<(), String> {
        let started = Instant::now();
        // Once, before every reset of this job.
        let swept = self.reads.sweep(overlapped_done);
        let runs: Vec<(&CopyIn, Vec<Run>)> = copies
            .iter()
            .map(|copy| (copy, self.runs(copy, &swept)))
            .filter(|(_, runs)| !runs.is_empty())
            .collect();
        let bytes: u64 = runs.iter().flat_map(|(_, r)| r).map(|r| r.bytes).sum();
        if !runs.is_empty() {
            // SAFETY: the GPU is done with the last job's list: the
            // execute that sent this one settled after it first. The list
            // is closed; every buffer lives in `copies` until the closure
            // that holds them is dropped, after this call.
            unsafe {
                self.list.open()?;
                for (copy, runs) in &runs {
                    for run in runs {
                        self.list.copy(
                            &copy.twin.buffer,
                            run.offset,
                            &copy.source,
                            run.offset,
                            run.bytes,
                        );
                    }
                }
                self.list.execute(queue)?;
            }
        }
        self.counts.job(bytes, started.elapsed());
        Ok(())
    }
}

/// The lock, also after a panic poisoned it: the copier, a watch and the
/// failed list stay whole.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The queue work that copies `copies` in with `copier`, for
/// [`Queue::in_order`](super::queue::Queue::in_order). The buffers stay
/// alive in it until the submitter thread has put the copies on the queue,
/// and the settle of the execute that sent it waits for their fence value.
pub(crate) fn job(copier: Arc<Mutex<Option<Copier>>>, copies: Arc<[CopyIn]>) -> InOrder {
    Box::new(move |queue| {
        let mut copier = lock(&copier);
        let Some(copier) = copier.as_mut() else {
            return;
        };
        if let Err(why) = copier.run(queue, &copies) {
            // Draws of this execute bind the twins: without the copy they
            // would read stale bytes, so the replay ends here.
            copier
                .timeline
                .fail(format!("the VRAM twins' copy job: {why}"));
        }
    })
}

/// The probe's host memory: two 64 KiB tiles.
const PROBE_BYTES: usize = 2 << 16;
/// A host page.
const PAGE: usize = 4096;
/// The page the probe writes after the reset.
const PROBE_PAGE: usize = 5;
/// What the probe writes there.
const PROBE_BYTE: u8 = 0xa5;

/// The probe's write-watched host memory, freed on drop.
struct ProbeMemory {
    base: *mut u8,
}

impl ProbeMemory {
    fn new() -> Result<ProbeMemory, String> {
        // SAFETY: a fresh allocation, freed on drop.
        let base = unsafe {
            VirtualAlloc(
                None,
                PROBE_BYTES,
                MEM_RESERVE | MEM_COMMIT | VIRTUAL_ALLOCATION_TYPE(MEM_WRITE_WATCH),
                PAGE_READWRITE,
            )
        };
        if base.is_null() {
            return Err("the OS gives no write-watched memory".into());
        }
        Ok(ProbeMemory { base: base.cast() })
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the whole allocation, committed read-write, owned here.
        unsafe { std::slice::from_raw_parts_mut(self.base, PROBE_BYTES) }
    }
}

impl Drop for ProbeMemory {
    fn drop(&mut self) {
        // SAFETY: the allocation made in `new`; no heap is open over it.
        unsafe {
            let _ = VirtualFree(self.base.cast(), 0, MEM_RELEASE);
        }
    }
}

/// The byte the probe's pattern holds at `at`.
fn pattern(at: usize) -> u8 {
    (at.wrapping_mul(7) % 251) as u8 + 1
}

/// Whether the device takes a heap over write-watched memory and the
/// watch and the copies behave as the twins need: a whole copy reads the
/// pattern, a write after a reset is the one page listed, and its copy
/// reaches the twin. Run once before the title starts, on host memory of
/// its own; why not when any step fails.
// The watch lists one range here.
#[allow(clippy::single_range_in_vec_init)]
pub fn probe(gpu: &GpuContext) -> Result<(), String> {
    let mut memory = ProbeMemory::new()?;
    for (at, byte) in memory.bytes().iter_mut().enumerate() {
        *byte = pattern(at);
    }
    let base = memory.base as u64;
    let len = PROBE_BYTES as u64;
    // SAFETY: the base of a whole allocation, committed whole, that lives
    // until `memory` drops, after the heap.
    let opened = unsafe { TitleMemory::open(gpu.device(), memory.base.cast()) }
        .map_err(|why| format!("no heap opens over write-watched memory: {why}"))?;
    let twin = make_twin(gpu.device(), len)?;
    let mut watch = WriteWatch::new(base, len).map_err(|e| e.to_string())?;
    let copy = |offset: u64, bytes: u64| {
        // SAFETY: both buffers live past the wait; on a failure they are
        // leaked below.
        run_once(gpu, |list| unsafe {
            list.CopyBufferRegion(&twin, offset, opened.buffer(), offset, bytes)
        })
    };
    let checked = (|| {
        let all = watch
            .take()
            .map_err(|e| format!("the watch refused the probe's memory: {e}"))?;
        if all != [base..base + len] {
            return Err(format!("a new watch lists {all:#x?}, not the whole memory"));
        }
        copy(0, len)?;
        let whole = read_back(gpu, &twin, 0, PROBE_BYTES)?;
        if whole.iter().enumerate().any(|(at, &b)| b != pattern(at)) {
            return Err("a whole copy into the twin reads other bytes".into());
        }
        let written = PROBE_PAGE * PAGE;
        memory.bytes()[written] = PROBE_BYTE;
        let page_at = base + written as u64;
        let pages = watch.take().map_err(|e| e.to_string())?;
        if pages != [page_at..page_at + PAGE as u64] {
            return Err(format!(
                "the watch lists {pages:#x?}, not the page written at {page_at:#x}"
            ));
        }
        copy(written as u64, PAGE as u64)?;
        let page = read_back(gpu, &twin, written as u64, PAGE)?;
        if page[0] != PROBE_BYTE {
            return Err("a copy of the written page does not reach the twin".into());
        }
        Ok(())
    })();
    if checked.is_err() {
        // A list may still be queued over them (run_once leaks its own
        // allocator the same way): nothing is freed under it.
        std::mem::forget((memory, opened, twin));
    }
    checked
}

/// The probe's finding as one `[graphics]` line.
pub fn probe_line(found: &Result<(), String>) -> String {
    match found {
        Ok(()) => "VRAM twins: on: the device copies write-watched title memory into card memory"
            .to_string(),
        Err(why) => format!("VRAM twins: off for the run: {why}"),
    }
}
