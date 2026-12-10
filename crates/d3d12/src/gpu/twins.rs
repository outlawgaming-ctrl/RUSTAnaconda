//! Card-memory twins of title memory that only draws read (docs/design.md
//! §2.2, §2.5; docs/shader-draw-form.md §12.4 step 67.5): the OS's write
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
//! wait. It reads and resets each twin's written pages with one call
//! (`GetWriteWatch` with `WRITE_WATCH_FLAG_RESET`), so no write between a
//! read and a reset is lost, and it resets before the GPU copies: a write
//! that lands during the copy is listed again at the next execute. The
//! GPU copies from the buffer placed over the title's own pages, so no CPU
//! thread touches the bytes and no staging memory exists.
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::{buffer_desc, committed};
use super::context::GpuContext;
use super::queue::InOrder;
use super::tiles::{read_back, run_once};
use super::timeline::Timeline;
use super::title_memory::TitleMemory;
use anaconda_memory::twins::{coalesce, Run, TwinCounts};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Resource, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
};
use windows::Win32::System::Memory::{
    GetWriteWatch, ResetWriteWatch, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE,
};

/// `MEM_WRITE_WATCH`: the OS keeps which pages of a reserve are written.
/// Named here, as the `windows` crate keeps it in a feature the crate
/// does not take.
pub const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// `WRITE_WATCH_FLAG_RESET`: a watch read resets the pages it lists.
const WRITE_WATCH_FLAG_RESET: u32 = 1;
/// The most written pages one watch read lists. An array that comes back
/// full is taken as a whole copy, so nothing rests on what the OS does
/// with the pages it did not list.
const WATCH_PAGES_MOST: usize = 4096;

/// A twin made for a region: its buffer and when it was made.
pub(crate) fn make_twin(device: &ID3D12Device, len: u64) -> Result<ID3D12Resource, String> {
    committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &buffer_desc(len),
        D3D12_RESOURCE_STATE_COMMON,
        None,
    )
}

/// Whether the OS watches writes to the `len` bytes at `base`: a plain
/// reserve made with `MEM_WRITE_WATCH`. Lists nothing and resets nothing.
pub(crate) fn watched(base: u64, len: u64) -> bool {
    let mut one = [std::ptr::null_mut::<c_void>(); 1];
    let mut count = one.len();
    let mut granularity = 0u32;
    // SAFETY: a query only; every pointer outlives the call. Memory the OS
    // does not watch is refused, not touched.
    let failed = unsafe {
        GetWriteWatch(
            0,
            base as *const c_void,
            len as usize,
            Some(one.as_mut_ptr()),
            Some(&mut count),
            Some(&mut granularity),
        )
    };
    failed == 0
}

/// Resets the watch over the `len` bytes at `base`: false when the OS
/// refuses.
fn reset(base: u64, len: u64) -> bool {
    // SAFETY: a reset only; the OS refuses memory it does not watch.
    unsafe { ResetWriteWatch(base as *const c_void, len as usize) == 0 }
}

/// What one watch read of a region found.
enum Written {
    /// The written pages' offsets from the base, and the page size.
    Pages(Vec<u64>, u64),
    /// The array came back full: more may be written.
    Full,
}

/// Reads and resets the written pages of the `len` bytes at `base`, into
/// `addresses`; why not when the OS refuses.
fn read_and_reset(base: u64, len: u64, addresses: &mut [usize]) -> Result<Written, String> {
    let mut count = addresses.len();
    let mut granularity = 0u32;
    // SAFETY: `addresses` holds `count` pointer-sized entries; every
    // pointer outlives the call.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            base as *const c_void,
            len as usize,
            Some(addresses.as_mut_ptr().cast()),
            Some(&mut count),
            Some(&mut granularity),
        )
    };
    if failed != 0 {
        return Err(format!(
            "GetWriteWatch refused the {len:#x} bytes at {base:#x}"
        ));
    }
    if count == addresses.len() {
        return Ok(Written::Full);
    }
    let pages = addresses[..count]
        .iter()
        .map(|&at| (at as u64).wrapping_sub(base))
        .collect();
    Ok(Written::Pages(pages, u64::from(granularity)))
}

/// One twin as an execute's copy job sees it.
pub(crate) struct CopyIn {
    /// The region's title address.
    pub base: u64,
    /// Its bytes.
    pub len: u64,
    /// The twin.
    pub twin: ID3D12Resource,
    /// The buffer over the title's pages, the copies' source.
    pub source: ID3D12Resource,
    /// A new twin, copied whole after a reset.
    pub first: bool,
}

/// What the copy job keeps from one execute to the next: its list, the
/// watch's address array, and where it says what it did. Used on the
/// submitter thread only, behind a lock no other thread waits on.
pub(crate) struct Copier {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    addresses: Vec<usize>,
    counts: Arc<TwinCounts>,
    /// The regions whose watch read failed: copied whole, and to leave
    /// the twins at the next execute.
    failed: Arc<Mutex<Vec<u64>>>,
    /// Failed when the job cannot copy, so the replay ends rather than
    /// draws reading a stale twin.
    timeline: Arc<Timeline>,
}

impl Copier {
    /// The job's list on `gpu`, closed, saying what it does to `counts`
    /// and `failed`.
    pub(crate) fn new(
        gpu: &GpuContext,
        counts: Arc<TwinCounts>,
        failed: Arc<Mutex<Vec<u64>>>,
    ) -> Result<Copier, String> {
        let device = gpu.device();
        // SAFETY: a live device.
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
                .map_err(|e| format!("cannot make the twins' command allocator: {e}"))?;
        // SAFETY: a live device and allocator; no initial pipeline.
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .map_err(|e| format!("cannot make the twins' command list: {e}"))?;
        // SAFETY: the list was just made open.
        unsafe { list.Close() }.map_err(|e| format!("cannot close the twins' list: {e}"))?;
        Ok(Copier {
            allocator,
            list,
            addresses: vec![0; WATCH_PAGES_MOST],
            counts,
            failed,
            timeline: gpu.queue().shared_timeline(),
        })
    }

    /// The runs of `copy` to bring into its twin, counted: the written
    /// pages, or the whole region when it is new, its watch read came
    /// back full, or failed (then said in `failed`).
    fn runs(&mut self, copy: &CopyIn) -> Vec<Run> {
        let whole = vec![Run {
            offset: 0,
            bytes: copy.len,
        }];
        let read = if copy.first {
            match reset(copy.base, copy.len) {
                true => Ok(Written::Full),
                false => Err(format!("ResetWriteWatch refused {:#x}", copy.base)),
            }
        } else {
            read_and_reset(copy.base, copy.len, &mut self.addresses)
        };
        let dirty = read.and_then(|written| match written {
            Written::Full => Ok(None),
            Written::Pages(pages, page_bytes) => coalesce(pages, page_bytes, copy.len).map(Some),
        });
        match dirty {
            Ok(Some(dirty)) => {
                self.counts.copied(&dirty);
                dirty.runs
            }
            Ok(None) => {
                self.counts.copied_whole(copy.len);
                whole
            }
            Err(why) => {
                eprintln!(
                    "[graphics] VRAM twins: {why}; the region is copied whole and leaves the twins"
                );
                // A reset now: the whole copy below covers every write
                // before it, so the next read lists only later ones.
                reset(copy.base, copy.len);
                lock(&self.failed).push(copy.base);
                self.counts.copied_whole(copy.len);
                whole
            }
        }
    }

    /// Records and runs the copies of `copies` on `queue`; why not.
    fn run(&mut self, queue: &ID3D12CommandQueue, copies: &[CopyIn]) -> Result<(), String> {
        let started = Instant::now();
        let runs: Vec<(usize, Vec<Run>)> = copies
            .iter()
            .enumerate()
            .map(|(i, copy)| (i, self.runs(copy)))
            .filter(|(_, runs)| !runs.is_empty())
            .collect();
        let bytes: u64 = runs.iter().flat_map(|(_, r)| r).map(|r| r.bytes).sum();
        if !runs.is_empty() {
            // SAFETY: the GPU is done with the last job's list: the
            // execute that sent this one settled after it first. The list
            // is closed; every buffer lives in `copies` until the closure
            // that holds them is dropped, after this call.
            unsafe {
                self.allocator
                    .Reset()
                    .map_err(|e| format!("cannot reset the twins' allocator: {e}"))?;
                self.list
                    .Reset(&self.allocator, None)
                    .map_err(|e| format!("cannot reset the twins' list: {e}"))?;
                for (i, runs) in &runs {
                    let copy = &copies[*i];
                    for run in runs {
                        self.list.CopyBufferRegion(
                            &copy.twin,
                            run.offset,
                            &copy.source,
                            run.offset,
                            run.bytes,
                        );
                    }
                }
                self.list
                    .Close()
                    .map_err(|e| format!("cannot close the twins' list: {e}"))?;
                let list: ID3D12CommandList = self
                    .list
                    .cast()
                    .map_err(|e| format!("the twins' list is no command list: {e}"))?;
                queue.ExecuteCommandLists(&[Some(list)]);
            }
        }
        self.counts.job(bytes, started.elapsed());
        Ok(())
    }
}

/// The lock, also after a panic poisoned it: the copier and the failed
/// list stay whole.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The queue work that copies `copies` in with `copier`, for
/// [`Queue::in_order`](super::queue::Queue::in_order). The buffers stay
/// alive in it until the submitter thread has put the copies on the queue,
/// and the settle of the execute that sent it waits for their fence value.
pub(crate) fn job(copier: Arc<Mutex<Option<Copier>>>, copies: Vec<CopyIn>) -> InOrder {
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
    let copy = |offset: u64, bytes: u64| {
        // SAFETY: both buffers live past the wait; on a failure they are
        // leaked below.
        run_once(gpu, |list| unsafe {
            list.CopyBufferRegion(&twin, offset, opened.buffer(), offset, bytes)
        })
    };
    let checked = (|| {
        if !reset(base, len) {
            return Err("ResetWriteWatch refused the probe's memory".to_string());
        }
        copy(0, len)?;
        let whole = read_back(gpu, &twin, 0, PROBE_BYTES)?;
        if whole.iter().enumerate().any(|(at, &b)| b != pattern(at)) {
            return Err("a whole copy into the twin reads other bytes".into());
        }
        let written = PROBE_PAGE * PAGE;
        memory.bytes()[written] = PROBE_BYTE;
        let mut addresses = vec![0usize; WATCH_PAGES_MOST];
        let pages = match read_and_reset(base, len, &mut addresses)? {
            Written::Pages(pages, _) => pages,
            Written::Full => return Err("the watch lists every page".into()),
        };
        if pages != [written as u64] {
            return Err(format!(
                "the watch lists pages {pages:#x?}, not the one written at {written:#x}"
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
