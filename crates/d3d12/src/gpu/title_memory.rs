//! The title's own memory as a GPU resource, in place (§2.1, §5 step 2):
//! the system RAM tier. A heap is opened over pages the title already owns
//! and one buffer is placed across all of it, so the GPU reads and writes
//! the title's bytes where the title keeps them, with no copy to keep
//! current.
//!
//! [`TitleHeaps`] is a run's set of them: the title's GPU-visible commits,
//! mapped by address as they are made and opened on the GPU's first use of
//! each (§2.5), as opening one makes all of it resident. With
//! `ANACONDA_DRAW_REPLAY` it also owns the replayer of the title's recorded
//! lists (docs/shader-draw-form.md §9.6), and with `ANACONDA_DRAW_RESOLVE`
//! the first real resolver, which shares the regions and the draw
//! pipelines with the heaps.

use super::after_work::AfterWork;
use super::blit::buffer_desc;
use super::context::Adapter;
use super::context::GpuContext;
use super::draw::{compile_queue_counts, DrawPipelines};
use super::pool::{self as pool_vram, HeapOpening, PoolMaker, PoolTwin, PoolTwinKind, Trimmer};
use super::pool_copy::PoolCopier;
use super::replay::{Replayer, Resolve};
use super::resolve::{region_dwords, DrawResolver};
use super::twins::{self, Copier, CopyIn, MadeTwin};
use crate::card_memory::CardPath;
use crate::completions::PAGE_BYTES;
use crate::nvapi;
use crate::open_slot::{opened_meanwhile, release_wait, Claim, OpenSlot, ReleaseWait};
use crate::options::Opening;
use anaconda_measure::memory::{host_resident_split, size_text, ResidentSplit, TITLE_HEAPS_OPENED};
use anaconda_memory::homes::{
    aligned, freed, home_in, padded, rounded, HomeCounts, HomeFree, HomeKept,
};
use anaconda_memory::list::indirect::WrittenCounts;
use anaconda_memory::list::learned::HeldCommit;
use anaconda_memory::list::query::ReadSamples;
use anaconda_memory::list::replay::{refuse_all, Executed, Frame};
use anaconda_memory::list::resolve::StopsRead;
use anaconda_memory::list::shader_view::Viewed;
use anaconda_memory::list::Recording;
use anaconda_memory::pool::{
    page_bits, Alias, ChunkKey, ChunkSpan, Keyed, Pool, PoolCounts, PoolKept, PoolView, Section,
    POOL_STAGING_BYTES,
};
use anaconda_memory::reads::{Issued, PendingReads, OVERLAPPED_BYTES, READS_MOST};
use anaconda_memory::sections::{run_sections, Access};
use anaconda_memory::touch::POOL_PAGE_BYTES;
pub use anaconda_memory::twins::Use;
use anaconda_memory::twins::{fits, within_cap, Bound, Kept, Twin, TwinCounts};
use anaconda_memory::{
    if_free, AddressMap, CompileCounts, Descriptions, DrawPipeline, Freed, GpuMemory, GpuWaits,
    HostCounters, KeyBytes, PipelineCounts, Placement, ReleaseCounts, ReleaseQueue, Released,
    ResourceId, StageTime, WaitCaller,
};
use anaconda_watch::{overlapped_done, WriteWatch};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::c_void;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, LockResult, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Device3, ID3D12Heap, ID3D12Resource, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_GPU_UPLOAD,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ,
};
use windows::Win32::System::Memory::{
    VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS,
};

/// A heap over title memory and the buffer that spans it.
pub struct TitleMemory {
    /// Keeps the heap open while the buffer lives.
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    /// A second buffer over the same bytes ([`TitleMemory::writer`]), made
    /// at its first use.
    writer: OnceLock<ID3D12Resource>,
    size: u64,
    /// Why the buffer was placed without unordered access, so no dispatch
    /// writes it; `None` when it allows it. Shared, so a dispatch refused
    /// for it takes the reason without a copy.
    writes_refused: Option<Arc<str>>,
    /// Counts the heap in [`TITLE_HEAPS_OPENED`] while it is open; `None`
    /// for an upload home, which holds card memory, not the title's RAM.
    _opened: Option<HeapCounted>,
    /// Where an upload home is mapped for the heap's life
    /// ([`TitleMemory::upload`]); `None` for a heap over title RAM.
    mapped: Option<UploadMap>,
}

/// Where the CPU sees an upload home's heap.
#[derive(Clone, Copy)]
struct UploadMap {
    /// The CPU address of the buffer's byte 0, from `Map`.
    at: u64,
    /// The title's address of the home: the first aligned address at or
    /// after `at` ([`home_in`]), buffer byte `home - at`.
    home: u64,
}

/// A heap's bytes in [`TITLE_HEAPS_OPENED`], uncounted on drop.
struct HeapCounted(u64);

impl HeapCounted {
    fn new(bytes: u64) -> HeapCounted {
        TITLE_HEAPS_OPENED.add(bytes);
        HeapCounted(bytes)
    }
}

impl Drop for HeapCounted {
    fn drop(&mut self) {
        TITLE_HEAPS_OPENED.remove(self.0);
    }
}

/// A buffer in a heap opened over existing memory must allow cross-adapter
/// use; a replayed compute dispatch writes it in place through a UAV
/// (compute replay plan section 3.1).
const WRITABLE_FLAGS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAGS(
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0,
);
/// What a buffer over title memory is placed with when a driver refuses
/// [`WRITABLE_FLAGS`]: draws still read it.
const READ_ONLY_FLAGS: D3D12_RESOURCE_FLAGS = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;

/// Why a home in the vendor's CPU-visible video memory takes no dispatch's
/// write (step 67.14).
const VIDMEM_WRITES_REFUSED: &str =
    "a home in an upload-type heap (NVIDIA CPU-visible video memory) takes no GPU write";

/// What `make` makes with the flags `writable`, which hold unordered
/// access, or, when it refuses them, with `read_only` and why the first
/// were refused: a host that takes no unordered access on an opened heap,
/// or in a texture's format, then loses only the dispatches, not every
/// draw's memory or target. Both errors when neither is made.
pub(crate) fn writable_first<T>(
    [writable, read_only]: [D3D12_RESOURCE_FLAGS; 2],
    mut make: impl FnMut(D3D12_RESOURCE_FLAGS) -> Result<T, String>,
) -> Result<(T, Option<String>), String> {
    match make(writable) {
        Ok(made) => Ok((made, None)),
        Err(writable) => match make(read_only) {
            Ok(made) => Ok((made, Some(writable))),
            Err(read_only) => Err(format!(
                "{writable}; and without unordered access: {read_only}"
            )),
        },
    }
}

/// A buffer of `size` bytes with `flags` placed at the start of `heap`,
/// which lies `over` (for the error).
fn place_buffer(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
    over: &str,
) -> Result<ID3D12Resource, String> {
    let mut desc = buffer_desc(size);
    desc.Flags = flags;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: the heap and the descriptor outlive the call.
    unsafe { device.CreatePlacedResource(heap, 0, &desc, state, None, &mut buffer) }.map_err(
        |e| {
            format!(
                "cannot place a {size:#x}-byte buffer with flags {:#x} over {over}: {e}",
                flags.0
            )
        },
    )?;
    buffer.ok_or_else(|| "CreatePlacedResource gave no resource".to_string())
}

impl TitleMemory {
    /// Opens the region the title allocated at `address` for the GPU.
    ///
    /// # Safety
    ///
    /// `address` must be the base of a whole allocation, committed whole,
    /// that stays allocated while the result lives.
    pub unsafe fn open(
        device: &ID3D12Device,
        address: *const c_void,
    ) -> Result<TitleMemory, String> {
        let device3: ID3D12Device3 = device
            .cast()
            .map_err(|e| format!("the device cannot open heaps over existing memory: {e}"))?;
        // SAFETY: the caller's contract.
        let heap: ID3D12Heap = unsafe { device3.OpenExistingHeapFromAddress(address) }
            .map_err(|e| format!("cannot open a heap over the memory at {address:p}: {e}"))?;
        // SAFETY: a live heap.
        let size = unsafe { heap.GetDesc() }.SizeInBytes;
        let (buffer, writes_refused) =
            writable_first([WRITABLE_FLAGS, READ_ONLY_FLAGS], |flags| {
                place_buffer(
                    device,
                    &heap,
                    size,
                    flags,
                    D3D12_RESOURCE_STATE_COMMON,
                    &format!("the memory at {address:p}"),
                )
            })?;
        Ok(TitleMemory {
            heap,
            buffer,
            writer: OnceLock::new(),
            size,
            writes_refused: writes_refused.map(Arc::from),
            _opened: Some(HeapCounted::new(size)),
            mapped: None,
        })
    }

    /// A zeroed heap of card memory the CPU writes, made on `path`,
    /// holding a home of `len` bytes at [`Self::home`]
    /// (docs/shader-draw-form.md §12.4 steps 67.6, 67.14), with one buffer
    /// across it. In a GPU upload heap the buffer takes unordered access,
    /// so a dispatch writes it as it writes title RAM opened in place; in
    /// the vendor's CPU-visible video memory, an upload-type heap, it is
    /// read only ([`Self::writes_refused`]). The home is aligned as
    /// `VirtualAlloc` aligns an allocation, which the title may assume:
    /// where the device maps the heap off that grain, the heap is made
    /// again [`padded`] and the home starts at the first aligned address in
    /// it, so [`Self::size`] is the card bytes held. Refused when a heap,
    /// its buffer or its map is.
    pub fn upload(device: &ID3D12Device, path: CardPath, len: u64) -> Result<TitleMemory, String> {
        TitleMemory::upload_on(device, path, len, false)
    }

    /// [`Self::upload`], made [`padded`] at once when `skews`: the device
    /// already mapped an upload heap off the grain, so an exact heap would
    /// most likely be made, mapped and dropped for nothing.
    fn upload_on(
        device: &ID3D12Device,
        path: CardPath,
        len: u64,
        skews: bool,
    ) -> Result<TitleMemory, String> {
        if !skews {
            let exact = TitleMemory::upload_heap(device, path, len)?;
            if exact.mapped.is_some_and(|m| aligned(m.at)) {
                return Ok(exact);
            }
        }
        let padded_len =
            padded(len).ok_or_else(|| format!("a {len:#x}-byte upload home cannot be padded"))?;
        let memory = TitleMemory::upload_heap(device, path, padded_len)?;
        let mapped = memory.mapped.expect("an upload heap is mapped").at;
        let home = home_in(mapped, padded_len, len).ok_or_else(|| {
            format!(
                "no aligned {len:#x}-byte home in the {padded_len:#x} bytes mapped at {mapped:#x}"
            )
        })?;
        Ok(TitleMemory {
            mapped: Some(UploadMap { at: mapped, home }),
            ..memory
        })
    }

    /// A zeroed heap of `len` bytes on `path` with a buffer across it,
    /// mapped; its home is the mapped address, aligned or not.
    fn upload_heap(device: &ID3D12Device, path: CardPath, len: u64) -> Result<TitleMemory, String> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: len,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: match path {
                    CardPath::GpuUpload => D3D12_HEAP_TYPE_GPU_UPLOAD,
                    // The vendor's flag acts on upload-type heaps only.
                    CardPath::VendorVidmem => D3D12_HEAP_TYPE_UPLOAD,
                },
                ..Default::default()
            },
            Alignment: 0,
            // Zeroed (no CREATE_NOT_ZEROED): the title expects fresh pages
            // to read zero. No shared flag: an upload heap refuses them.
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let (heap, flags, state, writes_refused, over) = match path {
            CardPath::GpuUpload => {
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: `desc` and the out pointer outlive the call.
                unsafe { device.CreateHeap(&desc, &mut heap) }
                    .map_err(|e| format!("cannot make a {len:#x}-byte GPU upload heap: {e}"))?;
                let heap = heap.ok_or_else(|| "CreateHeap gave no heap".to_string())?;
                (
                    heap,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    "a GPU upload heap",
                )
            }
            // D3D12 keeps a buffer in an upload-type heap in GENERIC_READ,
            // without unordered access: the GPU never writes it.
            CardPath::VendorVidmem => (
                nvapi::loaded()
                    .map_err(String::from)
                    .and_then(|n| n.upload_heap(device, &desc))
                    .map_err(|e| {
                        format!("cannot make a {len:#x}-byte CPU-visible video memory heap: {e}")
                    })?,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                Some(Arc::from(VIDMEM_WRITES_REFUSED)),
                "a CPU-visible video memory heap",
            ),
        };
        let buffer = place_buffer(device, &heap, len, flags, state, over)?;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: a live buffer, mapped for its life; the empty read range
        // says the CPU reads nothing now.
        unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)) }
            .map_err(|e| format!("cannot map a {len:#x}-byte buffer over {over}: {e}"))?;
        let mapped = mapped as u64;
        if mapped == 0 {
            return Err(format!(
                "a {len:#x}-byte buffer over {over} is mapped at null"
            ));
        }
        Ok(TitleMemory {
            heap,
            buffer,
            writer: OnceLock::new(),
            size: len,
            writes_refused,
            _opened: None,
            mapped: Some(UploadMap {
                at: mapped,
                home: mapped,
            }),
        })
    }

    /// The CPU address of an upload home's buffer byte 0; `None` for a
    /// heap opened over title RAM.
    pub fn mapped(&self) -> Option<u64> {
        self.mapped.map(|m| m.at)
    }

    /// The title's address of an upload home, aligned: buffer byte
    /// `home - mapped`. `None` for a heap opened over title RAM.
    pub fn home(&self) -> Option<u64> {
        self.mapped.map(|m| m.home)
    }

    /// Why the buffer was placed without unordered access, so no dispatch
    /// may write it; `None` when it allows unordered access.
    pub fn writes_refused(&self) -> Option<&Arc<str>> {
        self.writes_refused.as_ref()
    }

    /// The buffer over the whole region: byte `n` is the title's byte at
    /// `address + n`, or for an upload home the byte at
    /// [`Self::mapped`]` + n`, before the home where the map is not
    /// aligned.
    pub fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// A second buffer over all of [`Self::buffer`]'s bytes, in the common
    /// state between draws: what a draw's vertices store through
    /// (docs/shader-draw-form.md §12.4 step 130) while the draw reads the
    /// region through the first, as one resource cannot be in the unordered
    /// access state and a read state. Refused when it cannot be placed.
    pub fn writer(&self, device: &ID3D12Device) -> Result<ID3D12Resource, String> {
        if let Some(made) = self.writer.get() {
            return Ok(made.clone());
        }
        // SAFETY: a live buffer.
        let flags = unsafe { self.buffer.GetDesc() }.Flags;
        let common = D3D12_RESOURCE_STATE_COMMON;
        let over = "a region a draw's vertices store to";
        let made = place_buffer(device, &self.heap, self.size, flags, common, over)?;
        Ok(self.writer.get_or_init(|| made).clone())
    }

    /// The heap opened over the region, which reserved buffers' tiles can
    /// be mapped onto (stage 67.3): heap tile `n` is the title's 64 KiB at
    /// `address + n * 64 KiB`.
    pub fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// The region's size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// The title's GPU-visible memory in a run: each commit mapped by title
/// address, and opened in place when [`Opening`] says; and, when asked
/// for, the draw pipelines that read it.
pub struct TitleHeaps {
    device: ID3D12Device,
    opening: Opening,
    /// Shared with the resolver, which opens the region a draw reads.
    held: Arc<SharedHeld>,
    /// The draw pipelines, shared with the resolver, which makes them by
    /// description.
    draws: Option<Arc<Mutex<DrawPipelines>>>,
    /// Whether the title's graphics pipelines make draw pipelines at
    /// creation (`ANACONDA_DRAW_PIPELINES`), not only the resolver.
    at_creation: bool,
    /// The resolver the replayer asks, when it is the first real one
    /// (`ANACONDA_DRAW_RESOLVE`); the replayer owns another handle and
    /// drops it after the GPU is done with its resources.
    resolver: Option<Arc<DrawResolver>>,
    /// The thread that makes the title's writes once the replayed work
    /// before them has run, with the replayer (docs/shader-draw-form.md
    /// §12.4 step 23). It drops before the replayer, having made every
    /// write it held.
    after_work: Option<AfterWork>,
    /// Whether the replayer takes work whose writes are not known under
    /// the old rule (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`).
    unknown_stales_arguments: bool,
    /// Whether every free that touches a region waits for all held writes
    /// and for the GPU, the old rule (`ANACONDA_RELEASE_WAITS_FOR_GPU`,
    /// docs/shader-draw-form.md §12.4 step 62).
    release_waits_for_gpu: bool,
    /// The replayer of the title's command lists, which are recorded when
    /// there is one (`ANACONDA_DRAW_REPLAY`). The last field: it keeps the
    /// GPU's queue alive, and so drops after everything made on the device.
    /// The lock is held for a whole execute, the wait for the last
    /// execute's list included ([`Replayer::settle`]), so executes run one
    /// at a time in call order; it is taken before `held` or `draws`,
    /// never after.
    replay: Option<Mutex<Replayer>>,
    /// What the measure line reads of the replayer, as of its last
    /// execute: the replay lock is held through an execute's fence waits,
    /// and this one only while it is copied, so the line never says
    /// `busy` for it (docs/shader-draw-form.md §12.4 step 49). Taken after
    /// the replay lock, never before.
    replay_seen: Mutex<ReplaySeen>,
    /// The frees of title memory and what they waited for, for the
    /// measure line (docs/shader-draw-form.md §12.4 step 62). Locked only
    /// to count or copy, after any other lock.
    releases: Mutex<ReleaseCounts>,
    /// The committed resources the title released for good, let go of
    /// once the execute after their release has settled
    /// ([`TitleHeaps::let_go`], docs/shader-draw-form.md §12.4 step 66).
    /// Locked only to push or take, after any other lock.
    released: Mutex<ReleaseQueue>,
    /// The card-memory twins' shared state, when `ANACONDA_VRAM_TWINS` is
    /// on and the probe passed ([`TitleHeaps::with_vram_twins`]).
    twins: Option<Twins>,
    /// The upload homes' shared state, when `ANACONDA_UPLOAD_HOMES` is on
    /// ([`TitleHeaps::with_upload_homes`]).
    homes: Option<Homes>,
    /// The most bytes twins and upload homes together may hold on the card
    /// (`ANACONDA_VRAM_MIB`), 0 for no cap but the card's budget.
    vram_cap: u64,
    /// The pool's counts, when its views are keyed by chunk
    /// (`ANACONDA_POOL_VRAM`, [`TitleHeaps::with_pool_vram`]).
    pool: Option<Arc<PoolCounts>>,
    /// Whether the pool's chunks get card-memory twins, watched by page
    /// protection: these heaps hold the pool's watch (step 67.11).
    pool_on: bool,
    /// Chunks the copy job found hot or could not protect, to leave the
    /// twin path at the next execute.
    pool_leaving: Arc<Mutex<Vec<(ChunkKey, PoolKept)>>>,
    /// The thread that trims the RAM under quiet twinned pages, while the
    /// pool's twins are on (step 67.12).
    pool_trim: Option<Trimmer>,
    /// The title's file reads, when the twins or the pool's twins track
    /// them (step 67.5b, 67.11).
    reads: Option<Arc<PendingReads>>,
    /// Held while card memory is judged and made, so twins, homes and the
    /// pool's twins never all fit the last of the budget (the lock order:
    /// replay, making, held).
    making: Arc<Mutex<()>>,
}

/// What the heaps keep for the upload homes beyond each region
/// (docs/shader-draw-form.md §12.4 step 67.6).
struct Homes {
    /// The running totals, shared with the held regions.
    counts: Arc<HomeCounts>,
    /// How the device makes them, where it can and the start-up probe
    /// passed: when `None`, each wanted home is counted and kept in system
    /// RAM.
    card: Option<CardPath>,
    /// The adapter whose card budget a home must fit.
    adapter: Option<Adapter>,
    /// A card budget to use in place of the OS's, for tests.
    budget: Option<u64>,
    /// Whether the device has mapped a home's heap off the 64 KiB grain:
    /// each later home is made padded at once, one heap, not two.
    skews: AtomicBool,
}

/// What the heaps keep for the card-memory twins beyond each region's
/// state (docs/shader-draw-form.md §12.4 step 67.5).
struct Twins {
    /// The running totals, shared with the held regions and the job.
    counts: Arc<TwinCounts>,
    /// The copy job's list and arrays, made at the first twin.
    copier: Arc<Mutex<Option<Copier>>>,
    /// The title's file reads, which the copy job marks in the twins
    /// (step 67.5b).
    reads: Arc<PendingReads>,
    /// The regions whose watch read failed in a job.
    failed: Arc<Mutex<Vec<u64>>>,
    /// A card budget to use in place of the OS's, for tests.
    budget: Option<u64>,
}

/// The replayer's counts the measure line says, as of its last execute
/// ([`TitleHeaps::counters`]).
#[derive(Clone, Default)]
struct ReplaySeen {
    list_splits: u64,
    written: WrittenCounts,
    gpu_waits: GpuWaits,
    indirect_stale_programs: HashSet<usize>,
    mesh_stale_descriptions: HashSet<usize>,
    urgent_marks: usize,
}

impl ReplaySeen {
    /// Takes `replayer`'s counts. Its sets only grow, so each is copied
    /// only when it grew: most executes copy no set.
    fn take(&mut self, replayer: &Replayer) {
        self.list_splits = replayer.list_splits();
        self.written = replayer.written_counts();
        self.gpu_waits = replayer.gpu_waits();
        self.urgent_marks = replayer.urgent_marks();
        let grown = |seen: &mut HashSet<usize>, now: &HashSet<usize>| {
            if seen.len() != now.len() {
                seen.clone_from(now);
            }
        };
        grown(
            &mut self.indirect_stale_programs,
            replayer.indirect_stale_programs(),
        );
        grown(
            &mut self.mesh_stale_descriptions,
            replayer.mesh_stale_descriptions(),
        );
    }
}

/// The committed regions by base, a region's resource id its base.
#[derive(Default)]
pub(crate) struct Held {
    map: AddressMap,
    regions: BTreeMap<u64, Region>,
    /// The commits the title made so far.
    committed: u64,
    /// Whether a region placed without unordered access was logged: a
    /// driver that refuses it refuses it for every region.
    writes_refused_logged: bool,
    /// The card-memory twins' bookkeeping; `None` while they are off.
    twins: Option<HeldTwins>,
    /// The upload homes' counts; `None` while they are off.
    homes: Option<Arc<HomeCounts>>,
    /// The title's physical pool keyed by chunk; `None` while it is not
    /// (docs/shader-draw-form.md §12.4 step 67.10).
    pool: Option<PoolHeld>,
}

/// The pool under the held lock: its keys and, when the path runs, its
/// chunks' card-memory twins (docs/shader-draw-form.md §12.4 step 67.11).
pub(crate) struct PoolHeld {
    keys: Pool,
    twins: Option<PoolTwins>,
}

/// The pool's chunk twins under the held lock.
struct PoolTwins {
    chunks: BTreeMap<ChunkKey, Chunk>,
    /// Twins let go of while lists may still read them: dropped at the
    /// next execute, once the GPU has settled.
    retired: Vec<Arc<PoolTwin>>,
    /// Every chunk left for the run, for this reason.
    off: Option<PoolKept>,
    maker: Arc<PoolMaker>,
}

/// One chunk of the pool the GPU used.
#[derive(Default)]
struct Chunk {
    /// Its twin: none, being made, or made.
    card: OpenSlot<Arc<PoolTwin>>,
    /// Why it keeps the per-view path for the run; `None` while it may
    /// have a twin. Invariant: no heap opens over an alias of a chunk
    /// until this is set and its pages are writable again.
    kept: Option<PoolKept>,
    /// A caller is feeding its twin: others wait.
    feeding: bool,
    /// Pages its twin is known to hold, as the watch last said: a use of
    /// these alone binds the twin with no watch lock taken. The watch's
    /// fed pages only grow until the chunk leaves, so this never says more.
    fed: u32,
}

impl PoolTwins {
    /// Chunk `key` leaves the twin path for `why`, counted when
    /// `counted`: every alias is made writable first, then its twin is
    /// retired, so a heap may open over its aliases after.
    fn leave(&mut self, key: ChunkKey, why: PoolKept, counted: bool) {
        let chunk = self.chunks.entry(key).or_default();
        if chunk.kept.is_some() {
            // Left before, its pages writable then: no watch lock again.
            return;
        }
        pool_vram::unwatch(key);
        chunk.kept = Some(why);
        if counted {
            self.maker.counts.kept(why);
        }
        if let OpenSlot::Open(_) = chunk.card {
            if let OpenSlot::Open(twin) = std::mem::take(&mut chunk.card) {
                self.maker.counts.twin_gone(twin.card_bytes());
                self.retired.push(twin);
            }
        }
    }

    /// Every chunk leaves for the run, for `why`, counted once.
    fn off(&mut self, why: PoolKept) -> bool {
        if self.off.is_some() {
            return false;
        }
        self.off = Some(why);
        self.maker.counts.kept(why);
        let keys: Vec<ChunkKey> = self.chunks.keys().copied().collect();
        for key in keys {
            self.leave(key, why, false);
        }
        true
    }

    /// Every chunk with a twin leaves for `why`.
    fn leave_all(&mut self, why: PoolKept) {
        let keys: Vec<ChunkKey> = self
            .chunks
            .iter()
            .filter(|(_, c)| c.card.get().is_some())
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            self.leave(key, why, true);
        }
    }
}

/// What [`Held::pool_route`] says a GPU use of a pool view is to do.
enum PoolRoute {
    /// Bind the chunk's twin at the view's offset.
    Ready(Opened),
    /// Another caller is making or feeding the twin: wait, then ask again.
    Wait,
    /// Make the twin of the chunk of this section, with the lock let go.
    Make(ChunkKey, Section, Arc<PoolMaker>),
    /// Feed the twin these pages, with the lock let go.
    Feed(ChunkKey, u32, Arc<PoolTwin>, Arc<PoolMaker>),
    /// The watch holds no twin of the chunk: the path is off for the run.
    Unwatched,
}

/// The twins' bookkeeping under the held lock: short lists, so an execute
/// walks no region map.
pub(crate) struct HeldTwins {
    counts: Arc<TwinCounts>,
    /// Bases of regions read for reading alone, by a draw or a dispatch's
    /// table of learned commits, since the last execute; a base may
    /// come twice (wanted, closed, read again).
    wanted: Vec<u64>,
    /// Bases of regions with a twin made.
    made: BTreeSet<u64>,
    /// What the copy job takes of `made`, built again only when it
    /// changes; `None` once it has.
    snapshot: Option<Arc<[CopyIn]>>,
    /// Twins retired while lists may still read them: let go of at the
    /// next execute, once the GPU has settled.
    retired: Vec<MadeTwin>,
    /// Regions kept in RAM not yet reported, by [`Kept::ALL`].
    kept: [u64; Kept::ALL.len()],
    /// The title's file reads outgrew their tracking: no twin is made
    /// from then on ([`GpuMemory::reads_unseen`]).
    unseen_reads: bool,
}

impl HeldTwins {
    fn new(counts: Arc<TwinCounts>) -> HeldTwins {
        HeldTwins {
            counts,
            wanted: Vec::new(),
            made: BTreeSet::new(),
            snapshot: None,
            retired: Vec::new(),
            kept: [0; Kept::ALL.len()],
            unseen_reads: false,
        }
    }

    /// Takes what `bound` says of the region at `base` of `len` bytes.
    fn take(&mut self, base: u64, len: u64, bound: Bound<MadeTwin>) {
        if bound.wanted {
            self.wanted.push(base);
        }
        if let Some(why) = bound.kept {
            self.kept[why.index()] += 1;
            self.counts.kept(why, len);
        }
        if let Some(twin) = bound.retired {
            self.let_go(base, len);
            self.retired.push(twin);
        }
    }

    /// The twin of the region at `base` of `len` bytes is gone.
    fn let_go(&mut self, base: u64, len: u64) {
        self.made.remove(&base);
        self.snapshot = None;
        self.counts.gone(len);
    }
}

/// A region opened for the GPU: the buffer that holds it, where in that
/// buffer it starts, its title address and its bytes.
pub(crate) struct Opened {
    pub(crate) buffer: ID3D12Resource,
    /// The buffer byte that holds the title's byte at `base`: 0 in a heap
    /// over the region or its twin; in the twin of a pool chunk, which
    /// holds more than one region, where the region's first page lies
    /// (design §2.1, docs/shader-draw-form.md §12.4 step 67.11).
    pub(crate) at: u64,
    pub(crate) base: u64,
    pub(crate) len: u64,
}

impl Opened {
    /// The region's title address and bytes.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.base, self.len)
    }

    /// The buffer byte that holds the title's byte at `address`, which
    /// lies in the region or at its end.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        debug_assert!((self.base..=self.base + self.len).contains(&address));
        self.at + (address - self.base)
    }

    /// The GPU address of the title's byte at `address`, which lies in the
    /// region.
    pub(crate) fn gpu_address(&self, address: u64) -> u64 {
        // SAFETY: a live buffer: this value holds it, and no free closes
        // its heap while the execute holds the replay lock.
        let start = unsafe { self.buffer.GetGPUVirtualAddress() };
        start + self.offset(address)
    }
}

/// The held regions, shared with the resolver, and the condition an open
/// made with their lock let go ends on ([`SharedHeld::opened_at`]).
#[derive(Default)]
pub(crate) struct SharedHeld {
    held: Mutex<Held>,
    /// Told when a region's open ends, made or failed.
    open_ended: Condvar,
    /// Whether upload homes are on, read without the lock so a reader
    /// with them off takes none.
    homes_on: AtomicBool,
}

/// What [`SharedHeld::opened_at`] found of a region.
enum Found {
    /// Open: the buffer, base and bytes.
    Ready(Opened),
    /// Another caller is opening it.
    Opening,
    /// This caller opens it: its base and bytes, and whether it is a pool
    /// view.
    ToOpen(u64, u64, bool),
}

impl SharedHeld {
    /// The regions, locked. Never held while a heap is opened: lookups
    /// ([`Held::region_of`]) wait only for short work.
    pub(crate) fn lock(&self) -> LockResult<MutexGuard<'_, Held>> {
        self.held.lock()
    }

    /// Counts the host's CPU read of `bytes` at `address` when it lies in
    /// an upload home; takes no lock while homes are off.
    pub(crate) fn read_title(&self, address: u64, bytes: u64) {
        if !self.homes_on.load(Ordering::Relaxed) {
            return;
        }
        if let Some(home) = self.lock().unwrap().home_counts_at(address) {
            home.read(bytes);
        }
    }

    /// The region that holds `address`, opened on `device` (made
    /// resident) if this is its first use, or `None` when no commit holds
    /// the address. The heap is opened with the lock let go (run 233: one
    /// open held every record thread's lookup for 663 ms); another caller
    /// for the same region waits for that open, and a close waits for it
    /// too ([`SharedHeld::until_opened`]), so the region is neither closed
    /// nor freed while it opens.
    /// With twins on, `used` says how GPU work uses it: a read of a region
    /// with a twin answers the twin, a write keeps the region in RAM.
    pub(crate) fn opened_at(
        &self,
        device: &ID3D12Device,
        address: u64,
        used: Use,
    ) -> Result<Option<Opened>, String> {
        let mut held = self.lock().unwrap();
        loop {
            let Some(at) = held.map.find(address) else {
                return Ok(None);
            };
            let base = at.resource.0;
            if let Some(route) = held.pool_route(base, used) {
                held = match route {
                    PoolRoute::Ready(opened) => return Ok(Some(opened)),
                    PoolRoute::Wait => self.open_ended.wait(held).unwrap(),
                    PoolRoute::Make(key, section, maker) => {
                        drop(held);
                        let unwinding = PoolUnwind { shared: self, key };
                        let made = maker.make(&section, key);
                        std::mem::forget(unwinding);
                        let mut held = self.lock().unwrap();
                        held.pool_made(key, made);
                        self.open_ended.notify_all();
                        held
                    }
                    PoolRoute::Feed(key, pages, twin, maker) => {
                        drop(held);
                        let unwinding = PoolUnwind { shared: self, key };
                        let fed = pool_vram::feed(key, pages, &twin, &maker);
                        std::mem::forget(unwinding);
                        let mut held = self.lock().unwrap();
                        held.pool_fed(key, pages, fed);
                        self.open_ended.notify_all();
                        held
                    }
                    PoolRoute::Unwatched => {
                        held.pool_off(PoolKept::Unavailable);
                        held
                    }
                };
                continue;
            }
            let region = held
                .regions
                .get_mut(&base)
                .expect("a mapped range names a held region");
            let found = match region.opened.claim() {
                Claim::Ready(memory) => Found::Ready(Opened {
                    buffer: memory.buffer().clone(),
                    at: 0,
                    base: region.base,
                    len: region.len,
                }),
                Claim::Wait => Found::Opening,
                Claim::Mine => Found::ToOpen(region.base, region.len, region.pool.is_some()),
            };
            match found {
                Found::Ready(opened) => {
                    held.log_writes_refused(base);
                    return Ok(Some(held.bind_twin(opened, used)));
                }
                Found::Opening => held = self.open_ended.wait(held).unwrap(),
                Found::ToOpen(base, len, pool) => {
                    drop(held);
                    let unwinding = OpenUnwind { shared: self, base };
                    // Before the open, under the watch's lock: no trim of
                    // a pool view's pages runs or starts once it returns
                    // (step 67.16). Declared after the unwind guard, so a
                    // panic tells the watch first, as it takes no other
                    // lock, then wakes the waiters.
                    let opening = HeapOpening::start(base, pool);
                    // What one open makes resident, to size step 67.17:
                    // not for pool views, which are many and small.
                    let before = (!pool).then(host_resident_split).flatten();
                    let made = open_region(device, base, len);
                    opening.opened(made.is_ok());
                    std::mem::forget(unwinding);
                    if made.is_ok() && !pool {
                        eprintln!(
                            "[graphics] {}",
                            heap_opened_text(base, len, before, host_resident_split())
                        );
                    }
                    held = self.lock().unwrap();
                    let region = held
                        .regions
                        .get_mut(&base)
                        .expect("a region is not freed while it opens");
                    let failed = made.as_ref().err().cloned();
                    region.opened.opened(made.ok());
                    self.open_ended.notify_all();
                    if let Some(e) = failed {
                        return Err(e);
                    }
                }
            }
        }
    }

    /// `held`, once no region at `bases` is opening, so each may be
    /// closed: the lock is let go while it waits.
    fn until_opened<'a>(
        &self,
        mut held: MutexGuard<'a, Held>,
        bases: &[u64],
    ) -> MutexGuard<'a, Held> {
        while bases.iter().any(|base| {
            held.regions
                .get(base)
                .is_some_and(|region| region.opened.is_opening())
        }) {
            held = self.open_ended.wait(held).unwrap();
        }
        held
    }
}

/// Closes again a region whose open panicked, and wakes its waiters, so
/// they and every later close do not wait forever for an open that has
/// ended. Forgotten once the open returns.
struct OpenUnwind<'a> {
    shared: &'a SharedHeld,
    base: u64,
}

impl Drop for OpenUnwind<'_> {
    fn drop(&mut self) {
        // The pool's watch was told first, by `HeapOpening`'s drop.
        // Never panics while unwinding: a poisoned lock still holds whole
        // regions, as only this caller touches one that is opening.
        let mut held = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(region) = held.regions.get_mut(&self.base) {
            region.opened.opened(None);
        }
        self.shared.open_ended.notify_all();
    }
}

/// The line on a heap opened over the `len` bytes at `base` that is no
/// pool view (docs/shader-draw-form.md §12.4 step 67.16): the process's
/// private resident memory `before` and `after` the open, as an open makes
/// the whole allocation resident.
fn heap_opened_text(
    base: u64,
    len: u64,
    before: Option<ResidentSplit>,
    after: Option<ResidentSplit>,
) -> String {
    let resident = |split: Option<ResidentSplit>| {
        split.map_or("not read".to_string(), |s| size_text(s.private_resident))
    };
    format!(
        "title heap opened over {base:#x}+{len:#x}: private resident {} before, {} after",
        resident(before),
        resident(after)
    )
}

/// Ends a pool chunk's make or feed whose caller panicked, and wakes its
/// waiters, so none waits forever. Forgotten once the work returns.
struct PoolUnwind<'a> {
    shared: &'a SharedHeld,
    key: ChunkKey,
}

impl Drop for PoolUnwind<'_> {
    fn drop(&mut self) {
        let mut held = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let twins = held.pool.as_mut().and_then(|p| p.twins.as_mut());
        if let Some(chunk) = twins.and_then(|t| t.chunks.get_mut(&self.key)) {
            if chunk.card.is_opening() {
                chunk.card.opened(None);
            }
            chunk.feeding = false;
        }
        self.shared.open_ended.notify_all();
    }
}

impl Held {
    /// How many regions of title RAM are open, and so resident; upload
    /// homes are not counted.
    fn opened(&self) -> usize {
        self.regions
            .values()
            .filter(|r| r.opened.get().is_some() && !r.is_home())
            .count()
    }

    /// The base and bytes of the committed region that holds `address`.
    pub(crate) fn region_of(&self, address: u64) -> Option<(u64, u64)> {
        let at = self.map.find(address)?;
        let region = &self.regions[&at.resource.0];
        Some((region.base, region.len))
    }

    /// The number of the title's last commit of pages of the region at `base`,
    /// held: no other commit of the run has it.
    pub(crate) fn last_committed(&self, base: u64) -> u64 {
        self.regions[&base].committed
    }

    /// The committed region that holds `address`, with the pool pages under
    /// it.
    pub(crate) fn commit_of(&self, address: u64) -> Option<HeldCommit> {
        let at = self.map.find(address)?;
        let region = &self.regions[&at.resource.0];
        Some(HeldCommit {
            base: region.base,
            len: region.len,
            pages: region.pages.clone(),
        })
    }

    /// How many twins were let go of since the last execute began: a buffer
    /// opened to read before the last of them may be a twin that GPU work
    /// recorded since does not write.
    pub(crate) fn twins_let_go(&self) -> usize {
        let pool = self.pool.as_ref().and_then(|pool| pool.twins.as_ref());
        self.twins.as_ref().map_or(0, |twins| twins.retired.len())
            + pool.map_or(0, |twins| twins.retired.len())
    }

    /// The title's address and bytes of the upload home that holds
    /// `address`, if one does: not its region's, which starts at the
    /// heap's mapped byte 0, before the home where the map is not aligned.
    fn home_of(&self, address: u64) -> Option<(u64, u64)> {
        let at = self.map.find(address)?;
        let (home, len) = self.regions.get(&at.resource.0)?.home()?;
        (home..home + len).contains(&address).then_some((home, len))
    }

    /// The upload homes' counts, when `address` lies in a home: the
    /// host's CPU reads there are uncached, so slow (design §2.1).
    pub(crate) fn home_counts_at(&self, address: u64) -> Option<Arc<HomeCounts>> {
        let homes = self.homes.as_ref()?;
        self.home_of(address)?;
        Some(homes.clone())
    }

    /// Drops the region at `base` from the map, which a free took whole.
    /// A home's heap goes with it.
    fn forget(&mut self, base: u64) {
        self.map.unmap(base);
        if let Some(region) = self.regions.remove(&base) {
            let heap = region.opened.get().filter(|m| m.home().is_some());
            if let (Some(heap), Some(counts)) = (heap, &self.homes) {
                counts.gone(heap.size());
            }
        }
    }

    /// What a GPU use of the region at `base` as `used` is to do when it
    /// is a keyed pool view, its use counted in the pool's chunks; `None`
    /// for today's path: not a pool view, the pool's twins off, or its
    /// chunk kept in RAM, which a write or a view across two chunks makes
    /// it first (docs/shader-draw-form.md §12.4 step 67.11).
    fn pool_route(&mut self, base: u64, used: Use) -> Option<PoolRoute> {
        let region = self.regions.get_mut(&base)?;
        let PoolHeld { keys, twins } = self.pool.as_mut()?;
        let keyed = region.pool.as_mut()?;
        keys.used(keyed, used);
        let at = keyed.at;
        let twins = twins.as_mut().filter(|t| t.off.is_none())?;
        let key = match at.chunks {
            ChunkSpan::One(key) => key,
            ChunkSpan::Crosses(..) => {
                // shortcut: whole chunks keep RAM for one view across them;
                // key such a view by page if a run shows many.
                for key in at.chunks.keys() {
                    twins.leave(key, PoolKept::Crossed, true);
                }
                return None;
            }
        };
        if used == Use::Write {
            // shortcut: one write keeps the whole chunk in RAM; decide by
            // page if a run shows chunks lost to a few written pages.
            twins.leave(key, PoolKept::GpuWritten, true);
            return None;
        }
        let maker = twins.maker.clone();
        let chunk = twins.chunks.entry(key).or_default();
        if chunk.kept.is_some() {
            return None;
        }
        if chunk.feeding {
            return Some(PoolRoute::Wait);
        }
        let twin = match chunk.card.claim() {
            Claim::Wait => return Some(PoolRoute::Wait),
            Claim::Mine => {
                let section = keys
                    .section_of(key.section_first)
                    .expect("a keyed view's section is known");
                return Some(PoolRoute::Make(key, section, maker));
            }
            Claim::Ready(twin) => twin.clone(),
        };
        let pages = page_bits(at.offset, region.len);
        if pages & !chunk.fed != 0 {
            // A twin the watch does not know would be bound unfed.
            let Some(unfed) = pool_vram::watch()
                .as_ref()
                .and_then(|w| w.unfed(key, pages))
            else {
                return Some(PoolRoute::Unwatched);
            };
            if unfed != 0 {
                chunk.feeding = true;
                return Some(PoolRoute::Feed(key, unfed, twin, maker));
            }
            chunk.fed |= pages;
        }
        Some(PoolRoute::Ready(Opened {
            buffer: twin.buffer().clone(),
            at: at.offset,
            base,
            len: region.len,
        }))
    }

    /// The key of the GPU-visible pool view `view`; `None` when the pool
    /// is not keyed, or the view lies in no section known, counted then.
    fn pool_key(&self, view: &PoolView) -> Option<Keyed> {
        let pool = self.pool.as_ref()?;
        let keyed = pool.keys.key(view);
        if keyed.is_none() {
            if let Some(twins) = &pool.twins {
                twins.maker.counts.kept(PoolKept::NoSection);
            }
        }
        keyed
    }

    /// The pool's chunk twins, when the path runs.
    fn pool_twins(&mut self) -> Option<&mut PoolTwins> {
        self.pool.as_mut()?.twins.as_mut()
    }

    /// Takes what [`PoolMaker::make`] made for chunk `key`: its twin, now
    /// watched, or why it keeps RAM. A twin made for a chunk that left
    /// meanwhile goes at once: no list ever bound it.
    fn pool_made(&mut self, key: ChunkKey, made: Result<PoolTwin, PoolKept>) {
        let Some(twins) = self.pool_twins() else {
            return;
        };
        let counts = twins.maker.counts.clone();
        let open = twins.off.is_none();
        let chunk = twins.chunks.entry(key).or_default();
        match made {
            Ok(twin) if open && chunk.kept.is_none() => {
                if let Some(w) = pool_vram::watch().as_mut() {
                    w.twin(key, twin.host_at());
                }
                chunk.card.opened(Some(Arc::new(twin)));
            }
            Ok(twin) => {
                chunk.card.opened(None);
                counts.twin_gone(twin.card_bytes());
            }
            Err(why) => {
                chunk.card.opened(None);
                if why == PoolKept::Unavailable {
                    self.pool_off(why);
                } else {
                    twins.leave(key, why, true);
                }
            }
        }
    }

    /// The pool's twins are off for the run for `why` (once, logged).
    fn pool_off(&mut self, why: PoolKept) {
        if self.pool_twins().is_some_and(|t| t.off(why)) {
            eprintln!("[graphics] pool in VRAM: every pool view keeps its own heap in system RAM for the run");
        }
    }

    /// Takes what a feed of the pages `pages` of chunk `key` did: the
    /// bytes copied, or why the chunk leaves, or the path is off.
    fn pool_fed(&mut self, key: ChunkKey, pages: u32, fed: Result<u64, PoolKept>) {
        let Some(twins) = self.pool_twins() else {
            return;
        };
        if let Some(chunk) = twins.chunks.get_mut(&key) {
            chunk.feeding = false;
            if fed.is_ok() {
                chunk.fed |= pages;
            }
        }
        match fed {
            Ok(bytes) => twins.maker.counts.fed(bytes),
            Err(PoolKept::Unavailable) => self.pool_off(PoolKept::Unavailable),
            Err(why) => twins.leave(key, why, true),
        }
    }

    /// With the GPU settled: drops retired twins, makes the chunks in
    /// `leaving` leave, and gives every twin the copy job is to keep
    /// current.
    fn pool_twins_now(
        &mut self,
        leaving: Vec<(ChunkKey, PoolKept)>,
    ) -> Vec<(ChunkKey, Arc<PoolTwin>)> {
        let Some(twins) = self.pool_twins() else {
            return Vec::new();
        };
        twins.retired.clear();
        for (key, why) in leaving {
            twins.leave(key, why, true);
        }
        twins
            .chunks
            .iter()
            .filter_map(|(&key, chunk)| Some((key, chunk.card.get()?.clone())))
            .collect()
    }

    /// Logs, the first time in the run, that the open region at `base`
    /// is placed without unordered access.
    fn log_writes_refused(&mut self, base: u64) {
        if self.writes_refused_logged {
            return;
        }
        if let Some(why) = self.writes_refused(base) {
            eprintln!(
                "[graphics] title memory: the region at {base:#x} is placed without unordered \
                 access, so draws read it and no dispatch writes it: {why}"
            );
            self.writes_refused_logged = true;
        }
    }

    /// Whether the region at `base` is open, and if so whether its buffer
    /// takes unordered access: `None` when it is not open. Opens nothing.
    pub(crate) fn open_unordered(&self, base: u64) -> Option<bool> {
        let memory = self.regions.get(&base)?.opened.get()?;
        Some(memory.writes_refused().is_none())
    }

    /// Why the region at `base` was placed without unordered access, so
    /// no dispatch may write it; `None` when it allows it or is not open.
    pub(crate) fn writes_refused(&self, base: u64) -> Option<&Arc<str>> {
        self.regions.get(&base)?.writes_refused()
    }

    /// The buffer a draw's vertices store to the open region at `base`
    /// through ([`TitleMemory::writer`]), or why there is none.
    pub(crate) fn writer(
        &self,
        device: &ID3D12Device,
        base: u64,
    ) -> Result<ID3D12Resource, String> {
        let open = self.regions.get(&base).and_then(|r| r.opened.get());
        let memory = open.ok_or_else(|| format!("the region at {base:#x} is not open"))?;
        memory.writer(device)
    }

    /// What a free of the `len` bytes at `address` waits for, under the
    /// old rule when `old_rule` ([`release_wait`]).
    fn release_wait(&self, address: u64, len: u64, old_rule: bool) -> Option<ReleaseWait> {
        let touched = self.map.touched(address, len);
        let slots = touched
            .iter()
            .filter_map(|(base, _)| self.regions.get(base).map(|r| &r.opened));
        release_wait(slots, old_rule)
    }

    /// Closes the heap over the region at `base`, if open: its next use
    /// opens it again over the pages it has then, and wants a twin again.
    /// Not while it is opening ([`SharedHeld::until_opened`]), and only
    /// with no GPU work able to use it, so its twin goes at once.
    fn close(&mut self, base: u64) {
        // A home is the title's memory itself: closing it would free it.
        if let Some(region) = self.regions.get_mut(&base).filter(|r| !r.is_home()) {
            let was_open = region.opened.get().is_some();
            region.opened.close();
            if was_open {
                // The lock order: held, then the pool's watch.
                pool_vram::heap_closed(base);
            }
            if let (Some(_), Some(twins)) = (region.twin.closed(), &mut self.twins) {
                twins.let_go(base, region.len);
            }
        }
    }

    /// `opened`, the open region's buffer, base and bytes, or its twin in
    /// its place, after `used` is taken. Unchanged with twins off.
    fn bind_twin(&mut self, opened: Opened, used: Use) -> Opened {
        let (base, len) = (opened.base, opened.len);
        // A home is in card memory already: it never wants a twin.
        if self.regions.get(&base).is_some_and(Region::is_home) {
            return opened;
        }
        // A write the dispatch will be refused for leaves the twin be.
        let refused = used == Use::Write
            && (self.writes_refused(base).is_some() || region_dwords(len).is_none());
        let Some(twins) = &mut self.twins else {
            return opened;
        };
        let Some(region) = self.regions.get_mut(&base).filter(|_| !refused) else {
            return opened;
        };
        let bound = region.twin.bind(used);
        let twin = bound.twin.as_ref().map(|t| t.buffer.clone());
        twins.take(base, len, bound);
        match twin {
            Some(buffer) => Opened {
                buffer,
                at: 0,
                base,
                len,
            },
            None => opened,
        }
    }

    /// Takes what [`TitleHeaps::make_twins`] made for the region at `base`
    /// of `len` bytes: its twin, or why it keeps the in-place path. A twin
    /// made for a region no longer wanted (a write meanwhile) is let go.
    fn made_twin(&mut self, base: u64, len: u64, made: Result<MadeTwin, Kept>) {
        let Some(twins) = &mut self.twins else {
            return;
        };
        // A file opened while it was made: it goes at once.
        let made = match made {
            Ok(_) if twins.unseen_reads => {
                twins.counts.gone(len);
                Err(Kept::UnseenReads)
            }
            made => made,
        };
        let region = self
            .regions
            .get_mut(&base)
            .filter(|r| matches!(r.twin, Twin::Wanted));
        match (region, made) {
            (Some(region), Ok(twin)) => {
                region.twin = Twin::Made(twin);
                twins.made.insert(base);
                twins.snapshot = None;
            }
            (Some(region), Err(why)) => twins.take(base, len, region.twin.keep(why)),
            (None, Ok(_)) => twins.counts.gone(len),
            (None, Err(_)) => {}
        }
    }

    /// Every twin as the copy job takes it, `None` with none: built again
    /// only when the twins changed. A twin whose region is not open has no
    /// source: it leaves the twins (never expected, as a close lets the
    /// twin go).
    fn copies_in(&mut self) -> Option<Arc<[CopyIn]>> {
        let twins = self.twins.as_mut()?;
        if twins.snapshot.is_none() {
            let mut copies = Vec::with_capacity(twins.made.len());
            let mut sourceless = Vec::new();
            for &base in &twins.made {
                let region = self.regions.get(&base);
                match region.map(|r| (r, &r.twin, r.opened.get())) {
                    Some((region, Twin::Made(twin), Some(memory))) => copies.push(CopyIn {
                        base,
                        len: region.len,
                        twin: twin.clone(),
                        source: memory.buffer().clone(),
                    }),
                    _ => sourceless.push(base),
                }
            }
            for base in sourceless {
                self.keep_twin(base, Kept::CopyFailed);
                if let Some(twins) = &mut self.twins {
                    twins.made.remove(&base);
                }
            }
            let twins = self.twins.as_mut()?;
            twins.snapshot = Some(copies.into());
        }
        let twins = self.twins.as_ref()?;
        twins.snapshot.clone().filter(|copies| !copies.is_empty())
    }

    /// Keeps every region with a twin in RAM for `why`.
    fn keep_every_twin(&mut self, why: Kept) {
        let bases: Vec<u64> = self
            .twins
            .as_ref()
            .map_or(Vec::new(), |t| t.made.iter().copied().collect());
        for base in bases {
            self.keep_twin(base, why);
        }
    }

    /// Keeps the region that holds `address` in RAM for `why`, if any,
    /// retiring its twin.
    fn keep_twin(&mut self, address: u64, why: Kept) {
        let Some(twins) = &mut self.twins else {
            return;
        };
        let Some(at) = self.map.find(address) else {
            return;
        };
        let Some(region) = self.regions.get_mut(&at.resource.0) else {
            return;
        };
        twins.take(region.base, region.len, region.twin.keep(why));
    }
}

/// One whole title allocation the GPU may use.
struct Region {
    base: u64,
    /// The bytes mapped at `base`.
    len: u64,
    /// The heap over it: closed, opening or open.
    opened: OpenSlot<TitleMemory>,
    /// Its card-memory twin (docs/shader-draw-form.md §12.4 step 67.5).
    twin: Twin<MadeTwin>,
    /// Where it lies in the pool, when it is a view of physical pages
    /// keyed by chunk (step 67.10).
    pool: Option<Keyed>,
    /// The numbers of the pool pages it is a view of, keyed or not; empty
    /// for an allocation of its own (step 123).
    pages: Range<u64>,
    /// The number, among all the title's commits ([`Held::committed`]), of the
    /// last of its pages: an open that failed may succeed after the next.
    committed: u64,
}

impl Region {
    /// Whether the region is an upload home: card memory with no RAM
    /// behind it, open for its life.
    fn is_home(&self) -> bool {
        self.home().is_some()
    }

    /// An upload home's title address and bytes, which end where the
    /// region does; `None` for title RAM.
    fn home(&self) -> Option<(u64, u64)> {
        let home = self.opened.get()?.home()?;
        Some((home, self.base + self.len - home))
    }

    /// Why the open buffer over the region takes no unordered access.
    fn writes_refused(&self) -> Option<&Arc<str>> {
        self.opened.get()?.writes_refused()
    }
}

/// The heap over the whole allocation of `len` bytes at `base`, opened on
/// `device`.
fn open_region(device: &ID3D12Device, base: u64, len: u64) -> Result<TitleMemory, String> {
    // The device refuses a heap over an allocation with pages not
    // committed (E_INVALIDARG), so refuse it here, by name.
    // shortcut: a reserve committed in parts reaches the GPU only
    // once all of it is committed; open the committed run alone
    // (OpenExistingHeapFromAddress1) when a title needs that.
    if !readable(base, len) {
        return Err(format!(
            "the {len:#x} bytes at {base:#x} are not all committed and readable; \
             a heap opens over a wholly committed allocation only"
        ));
    }
    // SAFETY: the base of a whole allocation, checked at commit,
    // committed whole, checked above; a free lets go of the region
    // before the host frees its pages, and waits for an open first.
    let memory = unsafe { TitleMemory::open(device, base as *const c_void) }?;
    // The address map was made from the query at commit; a heap
    // shorter than that would leave mapped addresses past its end.
    if memory.size() < len {
        return Err(format!(
            "the heap over {base:#x} holds {:#x} bytes, fewer than the {len:#x} committed",
            memory.size(),
        ));
    }
    Ok(memory)
}

impl TitleHeaps {
    /// None yet, opened on `device` on the GPU's first use of each.
    pub fn new(device: ID3D12Device) -> TitleHeaps {
        TitleHeaps::with_opening(device, Opening::default())
    }

    /// None yet, opened on `device` when `opening` says.
    pub fn with_opening(device: ID3D12Device, opening: Opening) -> TitleHeaps {
        TitleHeaps {
            device,
            opening,
            held: Arc::default(),
            draws: None,
            at_creation: false,
            resolver: None,
            after_work: None,
            unknown_stales_arguments: false,
            release_waits_for_gpu: false,
            replay: None,
            replay_seen: Mutex::default(),
            releases: Mutex::default(),
            released: Mutex::default(),
            twins: None,
            homes: None,
            vram_cap: 0,
            pool: None,
            pool_on: false,
            pool_leaving: Arc::default(),
            pool_trim: None,
            reads: None,
            making: Arc::default(),
        }
    }

    /// These heaps, making draw pipelines when the title makes graphics
    /// pipelines (`ANACONDA_DRAW_PIPELINES`).
    pub fn with_draw_pipelines(mut self) -> TitleHeaps {
        self.draws = Some(Arc::new(Mutex::new(DrawPipelines::new(
            self.device.clone(),
        ))));
        self.at_creation = true;
        self
    }

    /// These heaps, their replayer, made later, taking work whose writes
    /// are not known under the old rule when `old_rule`
    /// (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`, docs/shader-draw-form.md §12.4
    /// step 47). Asked before [`Self::with_draw_replay`].
    pub fn with_unknown_stales_arguments(mut self, old_rule: bool) -> TitleHeaps {
        debug_assert!(
            self.replay.is_none(),
            "the replayer was made under the rule before this"
        );
        self.unknown_stales_arguments = old_rule;
        self
    }

    /// These heaps, every free that touches a region waiting for all held
    /// writes and for the GPU when `old_rule`
    /// (`ANACONDA_RELEASE_WAITS_FOR_GPU`, docs/shader-draw-form.md §12.4
    /// step 62).
    pub fn with_release_waits_for_gpu(mut self, old_rule: bool) -> TitleHeaps {
        self.release_waits_for_gpu = old_rule;
        self
    }

    /// These heaps, keeping a card-memory twin of each write-watched region
    /// that only draws and dispatches' tables of learned commits read when
    /// `on` (`ANACONDA_VRAM_TWINS`, with the
    /// device's [`twins::probe`] passed; docs/shader-draw-form.md §12.4
    /// step 67.5). Twins are made and copied only with a replayer.
    pub fn with_vram_twins(mut self, on: bool) -> TitleHeaps {
        if !on {
            return self;
        }
        let counts = Arc::new(TwinCounts::default());
        self.held.lock().unwrap().twins = Some(HeldTwins::new(counts.clone()));
        let reads = Arc::new(PendingReads::new(counts.clone()));
        self.reads = Some(reads.clone());
        self.twins = Some(Twins {
            reads,
            counts,
            copier: Arc::default(),
            failed: Arc::default(),
            budget: None,
        });
        self
    }

    /// These heaps, homing the commits the title asks
    /// [`GpuMemory::allocate`] for in card memory the CPU writes, made on
    /// `card`, judged against `adapter`'s card budget
    /// (`ANACONDA_UPLOAD_HOMES`, docs/shader-draw-form.md §12.4 steps 67.6,
    /// 67.14); with no `card` (none on the device, or the probe failed)
    /// each is counted and kept in system RAM.
    pub fn with_upload_homes(
        mut self,
        card: Option<CardPath>,
        adapter: Option<Adapter>,
    ) -> TitleHeaps {
        let counts = Arc::new(HomeCounts::default());
        self.held.lock().unwrap().homes = Some(counts.clone());
        self.held.homes_on.store(true, Ordering::Relaxed);
        self.homes = Some(Homes {
            counts,
            card,
            adapter,
            budget: None,
            skews: AtomicBool::new(false),
        });
        self
    }

    /// These heaps, keeping the title's physical pool in card memory by
    /// chunk when `on` (`ANACONDA_POOL_VRAM`, docs/shader-draw-form.md
    /// §12.4 steps 67.10, 67.11): its views are keyed by chunk and counted,
    /// and a chunk the GPU reads gets a twin in card memory the CPU writes,
    /// made on `card` (step 67.14), or with no `card` and `copy`
    /// (`ANACONDA_POOL_TWIN_COPY`, step 67.15) in plain VRAM filled by GPU
    /// copies, which needs the replayer ([`Self::with_draw_replay`]);
    /// judged against `adapter`'s card budget and the one cap, its pages
    /// watched by page protection. With neither, heaps open at commit, or
    /// another heaps hold the pool's watch, the views are only keyed and
    /// each keeps its own heap, counted once (`Hatch::PoolVramUnavailable`).
    /// Asked after the twins, the homes and the cap, whose card bytes it
    /// shares.
    pub fn with_pool_vram(
        mut self,
        on: bool,
        card: Option<CardPath>,
        copy: bool,
        adapter: Option<Adapter>,
    ) -> TitleHeaps {
        if !on {
            return self;
        }
        let keys = Pool::default();
        let counts = keys.counts().clone();
        self.pool = Some(counts.clone());
        let kind = match card {
            Some(card) => Ok(PoolTwinKind::Mapped(card)),
            None if copy => Ok(PoolTwinKind::Copied),
            None => Err("the device has no card memory the CPU writes".to_string()),
        };
        let card = match kind {
            Ok(_) if self.opening == Opening::AtCommit => {
                Err("heaps open over title memory at commit".to_string())
            }
            Ok(kind) => pool_vram::claim().map(|()| kind),
            Err(why) => Err(why),
        };
        let twins = match card {
            Err(why) => {
                eprintln!(
                    "[graphics] pool in VRAM: {why}; every pool view keeps its own heap in system RAM"
                );
                counts.kept(PoolKept::Unavailable);
                None
            }
            Ok(card) => {
                self.pool_on = true;
                match Trimmer::start(counts.clone()) {
                    Ok(trimmer) => self.pool_trim = Some(trimmer),
                    // The twins run as in step 67.11, their RAM kept.
                    Err(why) => {
                        eprintln!("[graphics] pool in VRAM: {why}; no pool page is trimmed");
                        counts.trim_refused();
                    }
                }
                self.reads
                    .get_or_insert_with(|| Arc::new(PendingReads::new(Arc::default())));
                Some(PoolTwins {
                    chunks: BTreeMap::new(),
                    retired: Vec::new(),
                    off: None,
                    maker: Arc::new(PoolMaker {
                        device: self.device.clone(),
                        kind: card,
                        gpu: None,
                        copier: None,
                        staging_bytes: POOL_STAGING_BYTES,
                        adapter,
                        cap: self.vram_cap,
                        making: self.making.clone(),
                        twins: self.twins.as_ref().map(|t| t.counts.clone()),
                        homes: self.homes.as_ref().map(|h| h.counts.clone()),
                        counts,
                    }),
                })
            }
        };
        self.held.lock().unwrap().pool = Some(PoolHeld { keys, twins });
        self
    }

    /// These heaps, their pool's trim also trimming by age the pages of
    /// chunks with no twin when `on` (`ANACONDA_POOL_AGE_TRIM`,
    /// docs/shader-draw-form.md §12.4 step 67.16). Asked after
    /// [`Self::with_pool_vram`], before the title maps any view; nothing
    /// while the pool's watch does not run.
    /// On, the trim thread also samples every [`anaconda_memory::pool::TRIM_PERIOD`] with no
    /// copy job; off, it wakes on jobs only, as before step 67.16.
    pub fn with_pool_age_trim(self, on: bool) -> TitleHeaps {
        if self.pool_on {
            if let Some(w) = pool_vram::watch().as_mut() {
                w.trim_by_age(on);
            }
            if let Some(trimmer) = &self.pool_trim {
                trimmer.signal().timed(on);
            }
        }
        self
    }

    /// The pool's step of an execute of `lists`, with `replayer` settled,
    /// before its lists are recorded: drops retired twins, makes the
    /// chunks the last job found hot or unprotectable leave, and sends the
    /// job that copies the dirty pages of every twin in ahead of the
    /// lists; sent with no twin too, as it also drops the pins of reads
    /// that ended. With no list, no job: the pages stay dirty for the next.
    /// The chunks kept in RAM since the last one, by [`PoolKept::ALL`],
    /// for the execute's hatches (docs/shader-draw-form.md §12.4 step
    /// 67.11).
    fn pool_before_lists(
        &self,
        replayer: &mut Replayer,
        lists: &[&Recording],
    ) -> [u64; PoolKept::ALL.len()] {
        let Some(counts) = &self.pool else {
            return [0; PoolKept::ALL.len()];
        };
        if self.pool_on && !replayer.has_failed() {
            let leaving = std::mem::take(
                &mut *self
                    .pool_leaving
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
            );
            let mut held = self.held.lock().unwrap();
            let twins = held.pool_twins_now(leaving);
            if !lists.is_empty() {
                let copier = held.pool_twins().and_then(|t| t.maker.copier.clone());
                let copied = copier.is_some();
                let job = pool_vram::job(
                    twins,
                    self.reads.clone(),
                    counts.clone(),
                    self.pool_leaving.clone(),
                    self.pool_trim.as_ref().map(Trimmer::signal),
                    copier,
                );
                match replayer.gpu().queue().in_order(job) {
                    // The settle waits for the GPU's copies too, also when
                    // the execute submits no list.
                    Ok(sent) if copied => replayer.copies_sent(sent.value),
                    Ok(_) => {}
                    Err(why) => {
                        // Without the copies the twins would be stale:
                        // every one leaves before a list can bind it.
                        eprintln!("[graphics] pool in VRAM: {why}; every chunk twin leaves");
                        if let Some(twins) = held.pool_twins() {
                            twins.leave_all(PoolKept::CopyFailed);
                        }
                    }
                }
            }
        }
        counts.take_kept()
    }

    /// These heaps with the pool's trim thread stopped, so samples run only
    /// through [`Self::pool_trim_samples`]: the thread samples every
    /// [`anaconda_memory::pool::TRIM_PERIOD`] on its own with the age trim
    /// on (step 67.16),
    /// which would age pages between a test's samples. For tests.
    pub fn without_pool_trim_thread(mut self) -> TitleHeaps {
        self.pool_trim = None;
        self
    }

    /// Runs `n` samples of the pool's trim on the calling thread now, as
    /// the trim thread would after `n` waits: for tests.
    pub fn pool_trim_samples(&self, n: u8) {
        if let (true, Some(counts)) = (self.pool_on, &self.pool) {
            for _ in 0..n {
                pool_vram::trim_sample(counts);
            }
        }
    }

    /// These heaps, the staging ring of their pool twins in plain VRAM
    /// `bytes` long in place of [`POOL_STAGING_BYTES`]: for tests. Asked
    /// before [`Self::with_draw_replay`], which makes the ring.
    pub fn with_pool_staging_bytes(self, bytes: u64) -> TitleHeaps {
        debug_assert!(
            self.replay.is_none(),
            "the staging ring was made before this"
        );
        self.with_pool_maker(|maker| maker.staging_bytes = bytes);
        self
    }

    /// Runs `change` on the pool's twin maker, while the heaps are being
    /// built and nothing else holds it.
    fn with_pool_maker(&self, change: impl FnOnce(&mut PoolMaker)) {
        let mut held = self.held.lock().unwrap();
        if let Some(twins) = held.pool_twins() {
            let maker = Arc::get_mut(&mut twins.maker)
                .expect("the pool's maker is held by nothing else while the heaps are built");
            change(maker);
        }
    }

    /// These heaps, their upload homes judged against a card budget of
    /// `bytes` with no usage, in place of the OS's: for tests.
    pub fn with_home_budget(mut self, bytes: u64) -> TitleHeaps {
        if let Some(homes) = &mut self.homes {
            homes.budget = Some(bytes);
        }
        self
    }

    /// The bytes twins and upload homes hold on the card now, which the
    /// one cap bounds together.
    fn card_bytes(&self) -> u64 {
        let twins = self
            .twins
            .as_ref()
            .map_or(0, |t| t.counts.seen().twin_bytes);
        let homes = self.homes.as_ref().map_or(0, |h| h.counts.bytes());
        let pool = self.pool.as_ref().map_or(0, |p| p.twin_bytes());
        twins.saturating_add(homes).saturating_add(pool)
    }

    /// [`GpuMemory::allocate`] with homes on: a home of `len` bytes,
    /// rounded, or why it keeps system RAM, counted.
    fn make_home(&self, homes: &Homes, len: u64) -> Result<u64, HomeKept> {
        let _making = self.making.lock().unwrap_or_else(PoisonError::into_inner);
        let rounded_len = rounded(len).ok_or(HomeKept::Spilled);
        let made = rounded_len.and_then(|len| {
            let Some(card) = homes.card else {
                return Err(HomeKept::NotAvailable);
            };
            let budget = match homes.budget {
                Some(bytes) => Some((bytes, 0)),
                None => homes
                    .adapter
                    .as_ref()
                    .and_then(Adapter::video_memory)
                    .map(|v| (v.local.budget, v.local.usage)),
            };
            let fitted = |bytes| {
                budget.is_some_and(|(budget, usage)| fits(budget, usage, bytes, 0))
                    && within_cap(self.vram_cap, self.card_bytes(), bytes, 0)
            };
            // The vendor's free bytes are asked before the heap only: once
            // made, they no longer count it.
            if !fitted(len) || !card.has_room(&self.device, len) {
                return Err(HomeKept::Spilled);
            }
            let started = Instant::now();
            let skews = homes.skews.load(Ordering::Relaxed);
            let memory = TitleMemory::upload_on(&self.device, card, len, skews).map_err(|why| {
                eprintln!("[graphics] upload homes: {why}; the commit stays in system RAM");
                HomeKept::Spilled
            })?;
            // A heap padded for a map off the grain holds more card memory
            // than the home: judged and counted as it is against budget and
            // cap; not against the vendor's free bytes again, as the padding
            // is one 64 KiB grain, far inside the reserve.
            let card = memory.size();
            if card > len {
                homes.skews.store(true, Ordering::Relaxed);
            }
            if card > len && !fitted(card) {
                return Err(HomeKept::Spilled);
            }
            // The region starts at the buffer's byte 0, so a GPU offset is
            // an address less its base, as for title RAM; the title sees
            // the home, which ends where the region does.
            // shortcut: the bytes before the home are held but not homed, so
            // a free there goes to the host and is refused; the title never
            // holds them. Give them their own answer if a free there is seen.
            let base = memory.mapped().expect("an upload home is mapped");
            let home = memory.home().expect("an upload home is mapped");
            let region_len = home - base + len;
            let mut held = self.held.lock().unwrap();
            if let Err(e) = held.map.map(base, region_len, ResourceId(base), 0) {
                eprintln!("[graphics] upload homes: {e}; the commit stays in system RAM");
                return Err(HomeKept::Spilled);
            }
            let region = Region {
                base,
                len: region_len,
                opened: OpenSlot::Open(memory),
                twin: Twin::None,
                pool: None,
                pages: 0..0,
                // Open for its life.
                committed: 0,
            };
            held.regions.insert(base, region);
            homes.counts.made(card, started.elapsed());
            Ok(home)
        });
        if let Err(why) = made {
            homes.counts.kept(why, rounded_len.unwrap_or(len));
        }
        made
    }

    /// These heaps, their twins together holding at most `bytes` of card
    /// memory (`ANACONDA_VRAM_MIB`; 0 for no cap but the card's budget).
    /// A region past it keeps the in-place path, counted
    /// `Hatch::TwinSpilled`.
    pub fn with_twin_cap(mut self, bytes: u64) -> TitleHeaps {
        self.vram_cap = bytes;
        self
    }

    /// These heaps, their twins judged against a card budget of `bytes`
    /// with no usage, in place of the OS's: for tests.
    pub fn with_twin_budget(mut self, bytes: u64) -> TitleHeaps {
        if let Some(twins) = &mut self.twins {
            twins.budget = Some(bytes);
        }
        self
    }

    /// The twins' step of an execute of `lists`, with `replayer` settled,
    /// before its lists are recorded: lets go of retired twins, makes the
    /// twins drawn regions want, and sends the job that copies their
    /// written pages in ahead of the lists. An execute with no list binds
    /// no twin, so it sends no job: the pages stay listed for the next.
    /// After a failure nothing is done, as what the GPU holds is left. The
    /// regions kept in RAM since the last one, by [`Kept::ALL`], for the
    /// execute's hatches.
    fn twins_before_lists(
        &self,
        replayer: &mut Replayer,
        lists: &[&Recording],
    ) -> [u64; Kept::ALL.len()] {
        let Some(twins) = &self.twins else {
            return [0; Kept::ALL.len()];
        };
        if !replayer.has_failed() {
            let wanted = self.twins_wanted(twins);
            let made = self.make_twins(twins, replayer, wanted);
            let mut held = self.held.lock().unwrap();
            for (base, len, made) in made {
                held.made_twin(base, len, made);
            }
            let copies = held.copies_in().filter(|_| !lists.is_empty());
            if let Some(copies) = copies {
                if let Err(why) = self.send_copies(twins, replayer, copies) {
                    // Without the copies the twins would be stale: every
                    // one leaves before a list can bind it.
                    eprintln!("[graphics] VRAM twins: {why}; every twin leaves");
                    held.keep_every_twin(Kept::CopyFailed);
                }
            }
        }
        let mut held = self.held.lock().unwrap();
        held.twins
            .as_mut()
            .map_or([0; Kept::ALL.len()], |t| std::mem::take(&mut t.kept))
    }

    /// With the GPU settled: lets go of retired twins, retires those whose
    /// copy-in failed, and takes the regions newly wanted that are open,
    /// once each, with their bytes. After the title's file reads outgrew
    /// their tracking, each is kept in RAM instead.
    fn twins_wanted(&self, twins: &Twins) -> Vec<(u64, u64)> {
        let failed =
            std::mem::take(&mut *twins.failed.lock().unwrap_or_else(PoisonError::into_inner));
        let mut held = self.held.lock().unwrap();
        for base in failed {
            held.keep_twin(base, Kept::CopyFailed);
        }
        let held = &mut *held;
        let Some(state) = &mut held.twins else {
            return Vec::new();
        };
        state.retired.clear();
        let mut bases = std::mem::take(&mut state.wanted);
        bases.sort_unstable();
        bases.dedup();
        let mut wanted = Vec::new();
        for base in bases {
            let Some(region) = held.regions.get_mut(&base) else {
                continue;
            };
            match (&region.twin, region.opened.get()) {
                (Twin::Wanted, Some(_)) if state.unseen_reads => {
                    state.take(base, region.len, region.twin.keep(Kept::UnseenReads));
                }
                (Twin::Wanted, Some(_)) => wanted.push((base, region.len)),
                // Closed meanwhile: wanted again at its next read.
                (Twin::Wanted, None) => region.twin = Twin::None,
                _ => {}
            }
        }
        wanted
    }

    /// The twins of `wanted` made, or why each keeps the in-place path,
    /// with the held lock let go: a buffer is made as a heap is opened.
    fn make_twins(
        &self,
        twins: &Twins,
        replayer: &Replayer,
        wanted: Vec<(u64, u64)>,
    ) -> Vec<(u64, u64, Result<MadeTwin, Kept>)> {
        if wanted.is_empty() {
            return Vec::new();
        }
        // Before the first watch: a read that ended earlier needs no
        // listing, as each new twin is copied whole.
        twins.reads.watch_from_now();
        let budget = match twins.budget {
            Some(bytes) => Some((bytes, 0)),
            None => replayer
                .gpu()
                .adapter()
                .video_memory()
                .map(|v| (v.local.budget, v.local.usage)),
        };
        // Homes and twins share the one cap: no home is made while these
        // are judged and made (the lock order: replay, making, held).
        let _making = self.making.lock().unwrap_or_else(PoisonError::into_inner);
        let held = self.card_bytes();
        let mut pending = 0u64;
        wanted
            .into_iter()
            .map(|(base, len)| {
                let watch = match WriteWatch::new(base, len) {
                    Ok(watch) if anaconda_watch::watched(base, len) => watch,
                    _ => return (base, len, Err(Kept::NotWatched)),
                };
                let fitted = budget
                    .is_some_and(|(budget, usage)| fits(budget, usage, len, pending))
                    && within_cap(self.vram_cap, held, len, pending);
                if !fitted {
                    return (base, len, Err(Kept::Spilled));
                }
                let started = Instant::now();
                match twins::make_twin(&self.device, len) {
                    Ok(buffer) => {
                        pending += len;
                        twins.counts.made(len, started.elapsed());
                        let watch = Arc::new(Mutex::new(watch));
                        (base, len, Ok(MadeTwin { buffer, watch }))
                    }
                    Err(why) => {
                        eprintln!("[graphics] VRAM twins: {why}; the region stays in system RAM");
                        (base, len, Err(Kept::Spilled))
                    }
                }
            })
            .collect()
    }

    /// Sends the job that copies `copies` in, before the next lists, and
    /// tells `replayer` to wait for it.
    fn send_copies(
        &self,
        twins: &Twins,
        replayer: &mut Replayer,
        copies: Arc<[CopyIn]>,
    ) -> Result<(), String> {
        let gpu = replayer.gpu().clone();
        {
            let mut copier = twins.copier.lock().unwrap_or_else(PoisonError::into_inner);
            if copier.is_none() {
                *copier = Some(Copier::new(
                    &gpu,
                    twins.counts.clone(),
                    twins.reads.clone(),
                    twins.failed.clone(),
                )?);
            }
        }
        let sent = gpu
            .queue()
            .in_order(twins::job(twins.copier.clone(), copies))?;
        replayer.copies_sent(sent.value);
        Ok(())
    }

    /// These heaps, with draw pipelines made at a draw compiling their
    /// entries aside ([`DrawPipelines::compile_aside`]).
    pub fn with_compiles_aside(mut self) -> TitleHeaps {
        let device = self.device.clone();
        let draws = self
            .draws
            .get_or_insert_with(|| Arc::new(Mutex::new(DrawPipelines::new(device))));
        if let Ok(mut draws) = draws.lock() {
            draws.compile_aside();
        }
        self
    }

    /// These heaps, with the title's command lists recorded and replayed
    /// on `gpu`'s queue through the first real resolver
    /// ([`DrawResolver`], `ANACONDA_DRAW_RESOLVE`), which makes host
    /// pipelines from `descriptions` at the first draw of each `listed`
    /// description. Draw pipelines
    /// are made at creation only if [`with_draw_pipelines`] asked.
    ///
    /// [`with_draw_pipelines`]: TitleHeaps::with_draw_pipelines
    pub fn with_draw_resolve(
        mut self,
        gpu: Arc<GpuContext>,
        descriptions: Arc<dyn Descriptions>,
        listed: BTreeSet<usize>,
    ) -> Result<TitleHeaps, String> {
        let device = &self.device;
        let draws = self
            .draws
            .get_or_insert_with(|| Arc::new(Mutex::new(DrawPipelines::new(device.clone()))))
            .clone();
        let resolver = Arc::new(DrawResolver::new(
            gpu.clone(),
            descriptions,
            listed,
            draws,
            self.held.clone(),
        )?);
        self.resolver = Some(resolver.clone());
        self.with_draw_replay(gpu, Box::new(resolver))
    }

    /// The first real resolver, when the heaps replay through it.
    pub fn resolver(&self) -> Option<&DrawResolver> {
        self.resolver.as_deref()
    }

    /// The host texture the resolver made for the title's target resource
    /// `resource`, if any: for tests and the frame read-back.
    pub fn host_target(&self, resource: u64) -> Option<ID3D12Resource> {
        self.resolver.as_ref()?.host_target(resource)
    }

    /// These heaps, with the title's command lists recorded and replayed
    /// on `gpu`'s queue (`ANACONDA_DRAW_REPLAY`), `resolve` naming what a
    /// recording does not. `gpu` must be the context of the heaps' device:
    /// a replayed draw reads the memory opened on it.
    pub fn with_draw_replay(
        mut self,
        gpu: Arc<GpuContext>,
        resolve: Box<dyn Resolve>,
    ) -> Result<TitleHeaps, String> {
        if gpu.device() != &self.device {
            return Err("the replay context is on another device than the title's heaps".into());
        }
        self.after_work = Some(AfterWork::new(gpu.clone())?);
        // Pool twins in plain VRAM are copied on its queue (step 67.15).
        self.with_pool_maker(|maker| {
            if maker.kind != PoolTwinKind::Copied {
                return;
            }
            match PoolCopier::new(&gpu, maker.staging_bytes, maker.counts.clone()) {
                Ok(copier) => {
                    maker.gpu = Some(gpu.clone());
                    maker.copier = Some(Arc::new(Mutex::new(copier)));
                }
                Err(why) => eprintln!("[graphics] pool in VRAM: the chunk twins' copier: {why}"),
            }
        });
        let old_rule = self.unknown_stales_arguments;
        self.replay = Some(Mutex::new(Replayer::new(gpu, resolve, old_rule)?));
        Ok(self)
    }

    /// The region and offset behind a title address. Opens nothing.
    pub fn find(&self, address: u64) -> Option<Placement> {
        self.held.lock().unwrap().map.find(address)
    }

    /// For the GPU's use of a title address: the buffer over its region and
    /// the offset in it, the region opened (made resident) if this is its
    /// first use, or `None` when no commit holds the address.
    pub fn use_at(&self, address: u64) -> Result<Option<(ID3D12Resource, u64)>, String> {
        self.used_at(address, Use::Read)
    }

    /// [`Self::use_at`] for a use that is `used`: with twins on, a read of
    /// a region with a twin answers the twin, a write keeps it in RAM.
    pub fn used_at(
        &self,
        address: u64,
        used: Use,
    ) -> Result<Option<(ID3D12Resource, u64)>, String> {
        let opened = self.held.opened_at(&self.device, address, used)?;
        Ok(opened.map(|opened| {
            let offset = opened.offset(address);
            (opened.buffer, offset)
        }))
    }

    /// How many regions are open, and so resident.
    pub fn opened(&self) -> usize {
        self.held.lock().unwrap().opened()
    }

    /// Waits until no GPU work can use a heap, and holds it so: the last
    /// execute's list is settled, and the next is not recorded while the
    /// replay lock is held. Take it before closing a heap (the lock order:
    /// replay, then held). The wait is counted as `caller`'s.
    fn idle(&self, caller: WaitCaller) -> Option<MutexGuard<'_, Replayer>> {
        self.replay.as_ref().map(|r| {
            let mut replayer = r.lock().unwrap();
            replayer.settle(caller);
            replayer
        })
    }

    /// The release counts, to add to.
    fn releases(&self) -> MutexGuard<'_, ReleaseCounts> {
        self.releases.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The rest of [`GpuMemory::release`], with `held` locked and no GPU
    /// work able to use a heap at the pages: closes the regions the free
    /// touches, frees with `free`, and lets go of each region freed whole.
    fn free_regions(
        &self,
        held: MutexGuard<'_, Held>,
        address: u64,
        len: u64,
        free: &mut dyn FnMut() -> bool,
    ) -> bool {
        let bases: Vec<u64> = held
            .map
            .touched(address, len)
            .iter()
            .map(|&(base, _)| base)
            .collect();
        let mut held = self.held.until_opened(held, &bases);
        let touched = held.map.touched(address, len);
        for &(base, _) in &touched {
            held.close(base);
        }
        if !free() {
            // Refused: every region keeps its pages, and opens again on its
            // next use.
            return false;
        }
        for (base, how) in touched {
            // Only a release (length 0) at the home lets go of a home,
            // though its region starts before it where its map is off the
            // grain; a decommit of all of it keeps it, zeroed.
            let forgotten = match held.regions.get(&base).and_then(Region::home) {
                Some((home, _)) => len == 0 && address == home,
                None => how == Freed::Whole,
            };
            if forgotten {
                held.forget(base);
            }
        }
        true
    }

    /// Lets go of the resources released before the last execute, with
    /// `replayer` settled, so the GPU has run every list that could name
    /// them ([`ReleaseQueue`]): replay's state for them goes now, and their records and
    /// memory once every held write queued before them is made
    /// (docs/shader-draw-form.md §12.4 step 66). Never waits.
    fn let_go(&self, replayer: &mut Replayer) {
        let released = lock_released(&self.released).due();
        if released.is_empty() {
            return;
        }
        let keeps = replayer.released(released);
        self.after_work(Vec::new(), Box::new(move || drop(keeps)));
    }

    /// [`GpuMemory::finish_work`]: settles the last execute and makes the
    /// held writes, then returns the stop reasons the settled lists reached
    /// that no execute has reported.
    pub fn settle(&self) -> StopsRead {
        let stops =
            self.idle(WaitCaller::FinishWork)
                .map_or(StopsRead::default(), |mut replayer| {
                    self.let_go(&mut replayer);
                    replayer.take_stops()
                });
        if let Some(after_work) = &self.after_work {
            after_work.finish();
        }
        stops
    }

    /// [`GpuMemory::commit`], and for the GPU-visible pool view `view`
    /// its region keyed by chunk under the same hold of `held`, so no use
    /// finds the view unkeyed (step 67.10). A region that fails keeps no
    /// key: an old key would name pages that are gone.
    fn commit_keyed(&self, address: u64, view: Option<&PoolView>) -> Result<(), String> {
        // Refused here, as when every commit opened at once, rather than
        // only at the GPU's first use: the device cannot open any.
        self.device
            .cast::<ID3D12Device3>()
            .map_err(|e| format!("the device cannot open heaps over existing memory: {e}"))?;
        let base = allocation_base(address)?;
        let len = allocation_len(base)?;
        let mut held = self.held.lock().unwrap();
        // A view is an allocation of its own, so its region's base.
        let view = view.filter(|v| v.at == base);
        let keyed = view.map(|v| held.pool_key(v));
        let pages = view.map_or(0..0, |v| v.page..v.page + v.len.div_ceil(POOL_PAGE_BYTES));
        held.committed += 1;
        let committed = held.committed;
        if let Some(region) = held.regions.get_mut(&base) {
            region.committed = committed;
            if view.is_some() {
                region.pages = pages;
            }
            // An allocation keeps its size; another size means a free was
            // missed, and the old heap would name pages that are gone.
            if region.len != len {
                region.pool = None;
                return Err(format!(
                    "the allocation at {base:#x} now spans {len:#x} bytes, not the {:#x} held",
                    region.len
                ));
            }
            if let Some(keyed) = keyed {
                region.pool = keyed;
            }
            if !region.opened.is_closed() {
                // New pages in an allocation already open: close it, to
                // open again over them, once no GPU work uses it and no
                // open of it is under way.
                drop(held);
                let _idle = self.idle(WaitCaller::Commit);
                let held = self.held.lock().unwrap();
                self.held.until_opened(held, &[base]).close(base);
            }
            return Ok(());
        }
        let mut region = Region {
            base,
            len,
            opened: OpenSlot::Closed,
            twin: Twin::None,
            pool: keyed.flatten(),
            pages,
            committed,
        };
        if self.opening == Opening::AtCommit {
            // Not mapped yet, so no other caller sees it opening.
            region.opened = OpenSlot::Open(open_region(&self.device, base, len)?);
        }
        held.map
            .map(base, len, ResourceId(base), 0)
            .map_err(|e| e.to_string())?;
        held.regions.insert(base, region);
        Ok(())
    }
}

impl Drop for TitleHeaps {
    fn drop(&mut self) {
        // Every page the pool's watch protected is writable again before
        // anything else goes: title threads may still write them.
        if self.pool_on {
            // The trim thread first: it holds the watch while it trims.
            self.pool_trim = None;
            pool_vram::unclaim();
        }
        // shortcut: homes still held are leaked, as title threads may still
        // write them through their pointers after the heaps go; the
        // process ends after a run. Free them through `release` (as tests
        // do) if heaps are ever dropped mid-run.
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let homes: Vec<u64> = held
            .regions
            .values()
            .filter(|r| r.is_home())
            .map(|r| r.base)
            .collect();
        for base in homes {
            held.map.unmap(base);
            std::mem::forget(held.regions.remove(&base));
        }
    }
}

impl fmt::Debug for TitleHeaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = self.held.lock().unwrap();
        f.debug_struct("TitleHeaps")
            .field("opening", &self.opening)
            .field("regions", &held.regions.len())
            .field("opened", &held.opened())
            .finish()
    }
}

impl GpuMemory for TitleHeaps {
    /// Maps the whole allocation that holds `address`, as a heap opens over
    /// a whole allocation only, once all of it is committed: a commit inside
    /// one held already is in it.
    fn commit(&self, address: u64, _len: u64) -> Result<(), String> {
        self.commit_keyed(address, None)
    }

    fn release(&self, address: u64, len: u64, free: &mut dyn FnMut() -> bool) -> bool {
        let home = self
            .homes
            .as_ref()
            .and_then(|_| self.held.lock().unwrap().home_of(address));
        let counts = self.homes.as_ref().map(|h| h.counts.clone());
        // A home is no host memory: the host's free is never called.
        let mut home_free = home.map(|(base, home_len)| {
            move || match freed(base, home_len, address, len) {
                HomeFree::Release => true,
                HomeFree::NotHome | HomeFree::Refuse => false,
                HomeFree::Decommit { offset, len } => {
                    // shortcut: zeroed with the replay and held locks taken,
                    // so a large decommit stalls recording meanwhile; zero
                    // after dropping held if a run shows the wait.
                    // SAFETY: inside the home, mapped while it is held; no
                    // GPU work can use it, as the free settles first.
                    unsafe { std::ptr::write_bytes((base + offset) as *mut u8, 0, len as usize) };
                    if let Some(counts) = &counts {
                        counts.decommitted();
                    }
                    true
                }
            }
        });
        let pool_on = self.pool_on && home.is_none();
        let mut pool_free;
        let free: &mut dyn FnMut() -> bool = if let Some(home_free) = &mut home_free {
            home_free
        } else if pool_on {
            // A pool view leaves the watch, its pages writable, before the
            // host unmaps it, so no job protects an address that is gone;
            // a refused unmap puts it back, its fed pages dirty, losing no
            // write.
            pool_free = move || {
                let removed = pool_vram::watch().as_mut().and_then(|w| {
                    let alias = w.alias(address)?;
                    pool_vram::protect_all(&w.remove_alias(address), true);
                    Some(alias)
                });
                let freed = free();
                if let (false, Some(alias)) = (freed, removed) {
                    if let Some(w) = pool_vram::watch().as_mut() {
                        // Writable and unwatched meanwhile: left so, dirty.
                        w.add_alias(address, alias);
                        w.dirty_alias(address);
                    }
                }
                freed
            };
            &mut pool_free
        } else {
            free
        };
        // A held write may target the pages: it lands before they are
        // freed, never into memory reused after. A write elsewhere never
        // depended on the free, so it is not waited for (§12.4 step 62).
        let old_rule = self.release_waits_for_gpu;
        if let Some(after_work) = &self.after_work {
            let started = Instant::now();
            let waited = if old_rule {
                after_work.finish()
            } else {
                after_work.finish_over(address, len)
            };
            if waited {
                self.releases().write_waits.add(started.elapsed());
            }
        }
        let held = self.held.lock().unwrap();
        let Some(mut wait) = held.release_wait(address, len, old_rule) else {
            // Most frees are of memory the GPU never held: no wait for it,
            // but `held` stays locked, so no commit maps the pages meanwhile.
            self.releases().add(None);
            return free();
        };
        drop(held);
        let mut lock_waited = Duration::ZERO;
        loop {
            // The replay lock (no execute records) and `held` (no draw
            // opens a heap) until the host has freed the pages; and, for an
            // open region, idle: no GPU work uses its heap.
            let started = Instant::now();
            let mut replay = self.replay.as_ref().map(|r| r.lock().unwrap());
            lock_waited += started.elapsed();
            if let Some(replayer) = &mut replay {
                if wait == ReleaseWait::Idle {
                    replayer.settle(WaitCaller::Release);
                }
            }
            let held = self.held.lock().unwrap();
            let now = held.release_wait(address, len, false);
            if opened_meanwhile(wait, now) {
                wait = ReleaseWait::Idle;
                continue;
            }
            // Counted as finally decided, so a free that waited again for a
            // region opened meanwhile counts as open, and its lock waits as
            // one.
            let mut releases = self.releases();
            releases.add(now.map(|now| now == ReleaseWait::Idle));
            if replay.is_some() {
                releases.lock_waits.add(lock_waited);
            }
            drop(releases);
            return self.free_regions(held, address, len, free);
        }
    }

    fn pool_section(&self, section: Section) {
        if let Some(pool) = &mut self.held.lock().unwrap().pool {
            pool.keys.section(section);
        }
        if self.pool_on {
            if let Some(w) = pool_vram::watch().as_mut() {
                w.section(section);
            }
        }
    }

    /// A GPU-visible view is a commit, as before; with the pool keyed its
    /// region also learns its chunks. With the pool's twins on, every view
    /// joins the watch, so a write through any alias of a fed page is
    /// seen. A view the CPU alone sees is nothing else to the GPU.
    fn pool_view(&self, view: PoolView) -> Result<(), String> {
        if self.pool_on {
            if let Some(w) = pool_vram::watch().as_mut() {
                let alias = Alias {
                    len: view.len,
                    page: view.page,
                    writable: view.writable,
                };
                // Protected under the same hold, so no write through the
                // new view is missed; refused, it stays writable, dirty.
                let protect = w.add_alias(view.at, alias);
                if !pool_vram::protect_all(&protect, false) {
                    pool_vram::protect_all(&protect, true);
                    w.dirty_alias(view.at);
                }
            }
        }
        if !view.gpu_visible {
            return Ok(());
        }
        self.commit_keyed(view.at, Some(&view))
    }

    fn pool_written(&self, page: u64, _offset: u64, _len: u64) {
        if self.pool_on {
            if let Some(w) = pool_vram::watch().as_mut() {
                w.written(page);
            }
        }
    }

    fn allocate(&self, len: u64) -> Option<Result<u64, HomeKept>> {
        let homes = self.homes.as_ref()?;
        Some(self.make_home(homes, len))
    }

    fn homes_memory(&self) -> bool {
        self.homes.is_some()
    }

    fn read_home(&self, bytes: u64) {
        if let Some(homes) = &self.homes {
            homes.counts.read(bytes);
        }
    }

    fn homed(&self, address: u64) -> bool {
        self.homes.is_some() && self.held.lock().unwrap().home_of(address).is_some()
    }

    /// A home's title address and bytes, as the title allocated it;
    /// otherwise the committed region's.
    fn region(&self, address: u64) -> Option<(u64, u64)> {
        let held = self.held.lock().unwrap();
        held.home_of(address).or_else(|| held.region_of(address))
    }

    fn draw_pipeline(&self, pipeline: &DrawPipeline<'_>) -> Option<Result<usize, String>> {
        let draws = self.draws.as_ref().filter(|_| self.at_creation)?;
        Some(draws.lock().unwrap().make(pipeline))
    }

    fn makes_draw_pipelines(&self) -> bool {
        self.at_creation
    }

    fn replays_lists(&self) -> bool {
        self.replay.is_some()
    }

    fn watches_writes(&self) -> bool {
        self.twins.is_some() && self.replay.is_some()
    }

    fn read_issued(&self, at: u64, bytes: u64, overlapped: u64) -> Option<u64> {
        // No twin is made without a replayer: nothing to list.
        let twins_on = self.twins.is_some() && self.replay.is_some();
        let reads = self.reads.as_ref().filter(|_| twins_on || self.pool_on)?;
        let issued = reads.issue(at, bytes, overlapped, overlapped_done);
        if self.pool_on && bytes != 0 {
            // The kernel's write into a read-only page would fail with no
            // fault to catch: the span, and the `OVERLAPPED` the kernel
            // writes its status to, stay writable while it is in flight.
            if let Some(w) = pool_vram::watch().as_mut() {
                pool_vram::protect_all(&w.pin(at..at.saturating_add(bytes)), true);
                if overlapped != 0 {
                    let status = overlapped..overlapped.saturating_add(OVERLAPPED_BYTES);
                    pool_vram::protect_all(&w.pin(status), true);
                }
            }
        }
        match issued {
            Issued::Tracked(id) => Some(id),
            Issued::Nothing => None,
            Issued::Full => {
                self.reads_unseen();
                None
            }
        }
    }

    fn read_returned(&self, id: u64, pending: bool) {
        if let Some(reads) = &self.reads {
            reads.returned(id, pending);
        }
    }

    fn read_refused(&self) {
        if !self.pool_on {
            return;
        }
        let mut held = self.held.lock().unwrap();
        if held
            .pool_twins()
            .is_some_and(|t| t.off(PoolKept::ReadRefused))
        {
            eprintln!(
                "[graphics] pool in VRAM: a file read of the title's was refused with ERROR_NOACCESS; every chunk twin leaves for the run"
            );
        }
    }

    fn reads_unseen(&self) {
        let mut held = self.held.lock().unwrap();
        if let Some(twins) = held.pool_twins() {
            if twins.off(PoolKept::UnseenReads) {
                eprintln!(
                    "[graphics] pool in VRAM: more file reads in flight than the host tracks ({READS_MOST}); every chunk twin leaves for the run"
                );
            }
        }
        if self.twins.is_none() {
            return;
        }
        let first = held
            .twins
            .as_mut()
            .is_some_and(|t| !std::mem::replace(&mut t.unseen_reads, true));
        if first {
            eprintln!(
                "[graphics] VRAM twins: more file reads in flight than the twins track ({READS_MOST}), which the OS may write past the write watch; every twin leaves for the run"
            );
            held.keep_every_twin(Kept::UnseenReads);
        }
    }

    fn frame(&self) -> Option<Result<Frame, String>> {
        // Under the replay lock, so no execute moves the texture's state
        // between the read and the copy.
        let mut replay = self.replay.as_ref()?.lock().unwrap();
        let (texture, state) = self.resolver.as_ref()?.shown()?;
        Some(replay.read_back(&texture, state))
    }

    fn counters(&self) -> Option<HostCounters> {
        // Never waits on the replay lock, which an execute holds through
        // its fence waits, nor the draws', which a pipeline made at creation
        // holds through FXC: the report at the time limit must end a stuck
        // run. The replayer's counts are read as of its last execute.
        let seen = self
            .replay_seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let list_splits = Some(seen.list_splits);
        let written = Some(seen.written);
        let gpu_waits = Some(seen.gpu_waits);
        let draw_regions = self
            .resolver
            .as_ref()
            .map_or(Some(StageTime::default()), |r| r.draw_regions());
        let t_sharps = self
            .resolver
            .as_ref()
            .map_or(Some(StageTime::default()), |r| r.t_sharps());
        let never_asked = Some((
            seen.indirect_stale_programs,
            seen.mesh_stale_descriptions,
            seen.urgent_marks,
        ));
        let draws = self.draws.as_ref().map_or(
            Some((KeyBytes::default(), Some(PipelineCounts::default()))),
            |draws| {
                if_free(draws, |draws| {
                    let counts = never_asked
                        .as_ref()
                        .map(|(programs, descriptions, marked)| PipelineCounts {
                            marked: *marked,
                            ..draws.counts(programs, descriptions)
                        });
                    (draws.key_bytes(), counts)
                })
            },
        );
        let key_bytes = draws.map(|(bytes, _)| bytes);
        let compile = CompileCounts {
            pipelines: draws.and_then(|(_, counts)| counts),
            ..compile_queue_counts()
        };
        Some(HostCounters {
            list_splits,
            written,
            gpu_waits,
            draw_regions,
            t_sharps,
            releases: *self.releases(),
            compile,
            key_bytes,
            twins: self.twins.as_ref().map(|t| t.counts.seen()),
            homes: self.homes.as_ref().map(|h| h.counts.seen()),
            pool: self.pool.as_ref().map(|counts| counts.seen()),
        })
    }

    fn after_work(&self, writes: Vec<(u64, u64)>, action: Box<dyn FnOnce() + Send>) {
        // The title's value writes are the console GPU's (step 67.1).
        for &(address, bytes) in &writes {
            run_sections().access(address, bytes, Access::GpuWrite);
        }
        if self.pool_on {
            // As for a twin, below: the chunk keeps RAM.
            let mut held = self.held.lock().unwrap();
            for &(address, bytes) in &writes {
                // Every page it lands in: a write across a chunk's end
                // names both chunks.
                let last = address.saturating_add(bytes.max(1) - 1);
                let keys: Vec<ChunkKey> = pool_vram::watch().as_ref().map_or(Vec::new(), |w| {
                    (address / POOL_PAGE_BYTES..=last / POOL_PAGE_BYTES)
                        .filter_map(|page| w.chunk_at((page * POOL_PAGE_BYTES).max(address)))
                        .map(|(key, _)| key)
                        .collect()
                });
                if let Some(twins) = held.pool_twins() {
                    for key in keys {
                        twins.leave(key, PoolKept::GpuWritten, true);
                    }
                }
            }
        }
        if self.twins.is_some() {
            // A value write lands once the work before it has run, maybe
            // after the next execute's copies: its region keeps the
            // in-place path (stage 67.5c reads it back instead).
            let mut held = self.held.lock().unwrap();
            for &(address, _) in &writes {
                held.keep_twin(address, Kept::GpuWritten);
            }
        }
        match &self.after_work {
            Some(after_work) => after_work.push(writes, action),
            None => action(),
        }
    }

    fn finish_work(&self) -> StopsRead {
        self.settle()
    }

    /// Told to the resolver past the replay lock, which an execute holds
    /// for its whole length.
    fn texture_viewed(&self, viewed: &Viewed) {
        if let Some(resolver) = &self.resolver {
            resolver.texture_viewed(viewed);
        }
    }

    /// With a replayer, queued for the next execute or settle, which let
    /// go once the GPU has run what could use it; without one, dropped
    /// behind the held writes, or at once.
    fn resource_released(&self, released: Released) {
        match &self.replay {
            Some(_) => lock_released(&self.released).push(released),
            None => self.after_work(Vec::new(), Box::new(move || drop(released))),
        }
    }

    fn execute(&self, lists: &[&Recording]) -> Executed {
        match &self.replay {
            // A panic inside an execute poisons the lock, as for `held`:
            // the next execute then panics too rather than replay on a
            // host list left half recorded.
            Some(replayer) => {
                let mut replayer = replayer.lock().unwrap();
                // Settled first, as the execute would, so the resources
                // released since the last one are let go of before this
                // execute's lists can name a new one at their address.
                replayer.settle(WaitCaller::Execute);
                self.let_go(&mut replayer);
                // Those released since the last execute may be named by
                // lists recorded before their release: kept past this one.
                lock_released(&self.released).executing();
                let [gpu_written, not_watched, spilled, copy_failed, unseen_reads] =
                    self.twins_before_lists(&mut replayer, lists);
                let pool_kept = self.pool_before_lists(&mut replayer, lists);
                let executed = replayer.execute(lists);
                let [pool_trim_refused, pool_trim_unlocked] =
                    self.pool.as_ref().map_or([0; 2], |p| p.take_trim());
                let executed = Executed {
                    pool_kept,
                    pool_trim_refused,
                    pool_trim_unlocked,
                    twins_spilled: executed.twins_spilled + spilled,
                    twins_not_watched: executed.twins_not_watched + not_watched,
                    twins_gpu_written: executed.twins_gpu_written + gpu_written,
                    twins_copy_failed: executed.twins_copy_failed + copy_failed,
                    twins_unseen_reads: executed.twins_unseen_reads + unseen_reads,
                    twins_reads_collapsed: executed.twins_reads_collapsed
                        + self.twins.as_ref().map_or(0, |t| t.reads.take_collapses()),
                    twins_overlapped_unreadable: executed.twins_overlapped_unreadable
                        + self.twins.as_ref().map_or(0, |t| t.reads.take_unreadable()),
                    ..executed
                };
                self.replay_seen
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take(&replayer);
                executed
            }
            None => refuse_all(lists),
        }
    }

    fn query_results(&self) -> Vec<ReadSamples> {
        let replayer = self.replay.as_ref();
        replayer.map_or(Vec::new(), |r| r.lock().unwrap().query_results())
    }
}

/// The released resources queued, also after a panic poisoned the lock:
/// a push or a take leaves the list whole.
fn lock_released(released: &Mutex<ReleaseQueue>) -> MutexGuard<'_, ReleaseQueue> {
    released.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The base of the allocation that holds `address`.
fn allocation_base(address: u64) -> Result<u64, String> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query only; `info` outlives the call.
    let got = unsafe {
        VirtualQuery(
            Some(address as *const c_void),
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got == 0 || info.AllocationBase.is_null() {
        return Err(format!("no allocation holds {address:#x}"));
    }
    Ok(info.AllocationBase as u64)
}

/// The bytes of the whole allocation that starts at `address`, as the heap
/// opened over it spans: every run of pages that shares its base.
fn allocation_len(address: u64) -> Result<u64, String> {
    let mut len = 0u64;
    loop {
        let at = address.wrapping_add(len) as *const c_void;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query only; `info` outlives the call.
        let got =
            unsafe { VirtualQuery(Some(at), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.AllocationBase as u64 != address {
            break;
        }
        len += info.RegionSize as u64;
    }
    if len == 0 {
        // A heap opens over a whole allocation, never part of one.
        return Err(format!(
            "no allocation starts at {address:#x}; only whole allocations open in place"
        ));
    }
    Ok(len)
}

/// The most pages [`resident_pages`] asks about; a longer range is
/// queried by region.
const RESIDENT_PAGES_MAX: u64 = 16;

/// Whether every page from `address` to `end` passes `ok` on its
/// protection, read from the working set: a page there is committed. None
/// when a page is not in the working set or the range is long; the caller
/// then queries by region. `VirtualQuery` sizes the region it answers for,
/// which costs milliseconds over a title's large views (run 189).
fn resident_pages(address: u64, end: u64, ok: impl Fn(u32) -> bool) -> Option<bool> {
    use anaconda_watch::{query_working_set, WorkingSetPage};
    let first = address / PAGE_BYTES;
    let last = end.checked_sub(1)? / PAGE_BYTES;
    if last - first >= RESIDENT_PAGES_MAX {
        return None;
    }
    let mut pages: Vec<WorkingSetPage> = (first..=last)
        .map(|p| WorkingSetPage::at(p * PAGE_BYTES))
        .collect();
    if !query_working_set(&mut pages) {
        return None;
    }
    let mut all = true;
    for page in &pages {
        if !page.present() {
            return None;
        }
        all &= ok(page.protection());
    }
    Some(all)
}

/// Whether the working-set query, [`readable`]'s fast path, answers for
/// every page of the `len` bytes at `address`.
pub(crate) fn in_working_set(address: u64, len: u64) -> bool {
    address
        .checked_add(len)
        .and_then(|end| resident_pages(address, end, |_| true))
        .is_some()
}

/// Whether every page of the `len` bytes at `address` is committed and
/// readable by the CPU (not `PAGE_NOACCESS` or `PAGE_GUARD`): a held region
/// is a whole allocation, which may hold pages only reserved.
pub fn readable(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let unreadable = PAGE_NOACCESS.0 | PAGE_GUARD.0;
    if let Some(readable) = resident_pages(address, end, |p| p & unreadable == 0) {
        return readable;
    }
    let mut at = address;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query only; `info` outlives the call.
        let got = unsafe {
            VirtualQuery(
                Some(at as *const c_void),
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.State != MEM_COMMIT || info.Protect.0 & unreadable != 0 {
            return false;
        }
        match (info.BaseAddress as u64).checked_add(info.RegionSize as u64) {
            Some(next) => at = next,
            // The run reaches the top of the address space, past `end`.
            None => return true,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{
        heap_opened_text, twins, writable_first, Bound, GpuContext, Held, HeldTwins, MadeTwin,
        OpenSlot, Region, ResidentSplit, TitleHeaps, WriteWatch, READ_ONLY_FLAGS, WRITABLE_FLAGS,
    };
    use crate::gpu::resolve::tests::{executing, is_noted, viewed, NoDescriptions};
    use crate::gpu::timeline::tests::warp;
    use anaconda_harness::require_gpu;
    use anaconda_memory::{GpuMemory, Released};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Duration;
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS;

    /// Heaps that replay through the real resolver, on `gpu`.
    fn resolving(gpu: GpuContext) -> TitleHeaps {
        let gpu = Arc::new(gpu);
        TitleHeaps::new(gpu.device().clone())
            .with_draw_resolve(gpu, Arc::new(NoDescriptions), Default::default())
            .unwrap()
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 134): a region's
    /// twin that a use lets go of is counted, so a table of views made before
    /// is made again.
    #[test]
    fn a_regions_twin_let_go_of_is_counted() {
        let gpu = require_gpu!(warp());
        let mut held = Held {
            twins: Some(HeldTwins::new(Arc::default())),
            ..Held::default()
        };
        assert_eq!(held.twins_let_go(), 0);
        let (base, len) = (0x7d_0000_0000, 0x1_0000);
        let twin = MadeTwin {
            buffer: twins::make_twin(gpu.device(), len).unwrap(),
            watch: Arc::new(Mutex::new(WriteWatch::new(base, len).unwrap())),
        };
        let bound = Bound {
            twin: None,
            wanted: false,
            kept: None,
            retired: Some(twin),
        };
        held.twins.as_mut().unwrap().take(base, len, bound);
        assert_eq!(held.twins_let_go(), 1);
    }

    /// What this proves: the title's texture view reaches the resolver while
    /// an execute holds the replay lock and the resolver, so its thread
    /// never waits for one.
    #[test]
    fn a_texture_view_is_noted_while_a_replay_is_in_progress() {
        /// Long past what a note takes, so only a wait for the lock is.
        const LIMIT: Duration = Duration::from_secs(10);
        let heaps = resolving(require_gpu!(warp()));
        let resolver = heaps.resolver().unwrap();
        let viewed = viewed(1, 28, 0);
        let (said, noted) = mpsc::channel();
        std::thread::scope(|threads| {
            let replay = heaps.replay.as_ref().unwrap().lock().unwrap();
            let execute = (replay, executing(resolver));
            threads.spawn(|| {
                heaps.texture_viewed(&viewed);
                said.send(()).unwrap();
            });
            let noted = noted.recv_timeout(LIMIT);
            drop(execute);
            assert_eq!(noted, Ok(()));
        });
        assert!(is_noted(resolver, &viewed));
    }

    /// What this proves: the note of a released resource's view goes with
    /// the rest the replay keeps for it, once the execute after the release
    /// has settled.
    #[test]
    fn a_texture_view_is_forgotten_with_its_released_resource() {
        let heaps = resolving(require_gpu!(warp()));
        let resolver = heaps.resolver().unwrap();
        let viewed = viewed(1, 28, 0);
        heaps.texture_viewed(&viewed);
        heaps.resource_released(Released {
            resource: viewed.resource,
            address: viewed.address,
            bytes: 0,
            keep: Box::new(()),
        });
        assert!(is_noted(resolver, &viewed), "a list may still name it");
        heaps.execute(&[]);
        heaps.finish_work();
        assert!(!is_noted(resolver, &viewed));
    }

    #[test]
    fn a_heap_opened_line_names_the_region_and_private_resident_around_it() {
        let split = |private_resident| ResidentSplit {
            private_resident,
            ..ResidentSplit::default()
        };
        assert_eq!(
            heap_opened_text(
                0x1_0000,
                0x20_0000,
                Some(split(1 << 20)),
                Some(split(3 << 20))
            ),
            "title heap opened over 0x10000+0x200000: private resident 1.0 MiB before, \
             3.0 MiB after"
        );
        assert_eq!(
            heap_opened_text(0x1_0000, 0x20_0000, None, None),
            "title heap opened over 0x10000+0x200000: private resident not read before, \
             not read after"
        );
    }

    /// What [`writable_first`] gave: the flags placed with and why
    /// unordered access was refused, or both refusals.
    type Placed = Result<(i32, Option<String>), String>;

    /// Places with the flags each attempt is given, refusing those in
    /// `refused`, and notes the attempts.
    fn attempts(refused: &[D3D12_RESOURCE_FLAGS]) -> (Placed, Vec<D3D12_RESOURCE_FLAGS>) {
        let mut tried = Vec::new();
        let placed = writable_first([WRITABLE_FLAGS, READ_ONLY_FLAGS], |flags| {
            tried.push(flags);
            if refused.contains(&flags) {
                Err(format!("refused {:#x}", flags.0))
            } else {
                Ok(flags.0)
            }
        });
        (placed, tried)
    }

    #[test]
    fn a_region_not_open_says_no_unordered_access_and_opens_nothing() {
        let mut held = Held::default();
        assert_eq!(held.open_unordered(0x1000), None, "no region");
        let region = Region {
            base: 0x1000,
            len: 0x1000,
            opened: OpenSlot::Closed,
            twin: Default::default(),
            pool: None,
            pages: 0..0,
            committed: 1,
        };
        held.regions.insert(0x1000, region);
        assert_eq!(held.open_unordered(0x1000), None, "held, closed");
        assert!(held.regions[&0x1000].opened.get().is_none(), "still closed");
    }

    #[test]
    fn a_buffer_is_placed_writable_when_the_driver_takes_it() {
        let (placed, tried) = attempts(&[]);
        assert_eq!(placed, Ok((WRITABLE_FLAGS.0, None)));
        assert_eq!(tried, [WRITABLE_FLAGS], "one attempt");
    }

    #[test]
    fn a_refused_unordered_access_falls_back_to_a_read_only_buffer() {
        let (placed, tried) = attempts(&[WRITABLE_FLAGS]);
        let why = format!("refused {:#x}", WRITABLE_FLAGS.0);
        assert_eq!(placed, Ok((READ_ONLY_FLAGS.0, Some(why))));
        assert_eq!(tried, [WRITABLE_FLAGS, READ_ONLY_FLAGS]);
    }

    #[test]
    fn a_buffer_placed_neither_way_names_both_refusals() {
        let (placed, _) = attempts(&[WRITABLE_FLAGS, READ_ONLY_FLAGS]);
        let e = placed.unwrap_err();
        assert!(
            e.contains(&format!("refused {:#x}", WRITABLE_FLAGS.0)),
            "{e}"
        );
        assert!(
            e.contains(&format!("refused {:#x}", READ_ONLY_FLAGS.0)),
            "{e}"
        );
    }
}
