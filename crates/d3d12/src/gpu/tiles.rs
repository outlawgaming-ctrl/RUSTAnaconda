//! Tile mappings of the queue's page pool (docs/design.md §2.1, §2.5;
//! docs/shader-draw-form.md §12.4 step 67, stage 67.3): a reserved buffer
//! whose 64 KiB tiles are mapped onto a heap that holds the pool, and
//! unmapped to null tiles, in queue order.
//!
//! # Where the pool lives, and why its CPU side stays in RAM
//!
//! The title makes the pool itself: it reserves a physical-page range with
//! a null address, allocates the pool's physical pages and maps them all
//! into that range in order, then registers the range (device slot 74).
//! It also maps the same pages at CPU twin addresses of its own, one per
//! title GPU page (step 60b, §1.2), and writes the GPU ranges' bytes there.
//! So the CPU reads and writes pool pages through page-file section views
//! at several title-held addresses. A D3D12 `Map` pointer is one driver
//! chosen address and cannot be those views: whatever heap the GPU reads,
//! the pool's CPU side stays the section, a RAM twin. A GPU upload heap
//! therefore buys the pool nothing a default heap does not.
//!
//! Three homes for the heap the tiles map onto ([`Home`]):
//!
//! - [`Home::InPlace`]: the pool's own section opened in place
//!   (`OpenExistingHeapFromAddress`), as step 60b's held commit already is.
//!   System RAM; the CPU's writes are the GPU's bytes with no copy. This is
//!   the first home stage 67.3 maps onto: it ends the host views, splits
//!   and remade views of step 60b, but GPU reads still go to RAM.
//! - [`Home::Default`]: a default heap in card memory, the section its RAM
//!   twin. Exact only with the twin kept current both ways: CPU writes
//!   copied in (write watching of section views, §4.3 of the plan, stage
//!   67.5) and GPU writes read back before the CPU reads (design §2.3).
//! - [`Home::GpuUpload`]: a GPU upload heap, where the device has them
//!   (step 67.0). The same twin rule as a default heap.
//!
//! The documentation does not settle whether a device maps reserved
//! tiles onto every home (`OpenExistingHeapFromAddress` says its heaps
//! take reserved resources, but they are cross-adapter heaps, which take
//! only placed resources made cross-adapter, and `UpdateTileMappings`
//! returns nothing), nor how a placed buffer over the whole heap and the
//! tiles behave together. So [`probe`] tries each home once, on synthetic
//! bytes, before anything relies on it: every property the mapping path
//! needs, checked on the device itself. It tries no combination the
//! documentation calls invalid: the shared-heaps page says cross-adapter
//! sharing does not work with `CreateReservedResource`, and on WARP a
//! cross-adapter reserved buffer mapped onto an opened heap removed the
//! device, so no reserved buffer is made cross-adapter.

use super::blit::{aliasing, buffer_desc, committed, uploaded};
use super::context::{Adapter, GpuContext};
use super::draw::debug_errors_from;
use super::event::Event;
use super::queue::{Queue, Submitted};
use super::title_memory::TitleMemory;
use anaconda_memory::tiles::check;
pub use anaconda_memory::tiles::{TileRun, TILE_BYTES};
use std::ffi::c_void;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12Heap, ID3D12InfoQueue, ID3D12Resource,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE,
    D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TILED_RESOURCES_TIER_2,
    D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES,
    D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAGS, D3D12_TILE_RANGE_FLAG_NONE,
    D3D12_TILE_RANGE_FLAG_NULL, D3D12_TILE_REGION_SIZE,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, SEC_COMMIT,
};

const _: () = assert!(TILE_BYTES == D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64);

/// One tile, as a length.
const TILE: usize = TILE_BYTES as usize;

/// The flags a reserved buffer is made with in every home, tried in this
/// order: unordered access first, so a replayed dispatch can write through
/// it. Never cross-adapter: the shared-heaps page says cross-adapter
/// sharing does not work with `CreateReservedResource`.
const RESERVED_FLAGS: [D3D12_RESOURCE_FLAGS; 2] = [
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE,
];

/// Tiles in the probe's heap and in its reserved buffer.
const PROBE_TILES: u32 = 2;

/// The probe's synthetic page patterns, one per write, so each read names
/// the write it must see: heap tile 0 (never mapped), the first contents
/// of heap tile 1, a CPU write after mapping, a GPU write through a tile,
/// a GPU write to a null tile, and the two writes of the aliasing lists.
const HEAP_0_SEED: u8 = 0x10;
const FIRST_SEED: u8 = 0x22;
const CPU_WRITE_SEED: u8 = 0x34;
const GPU_WRITE_SEED: u8 = 0x46;
const NULL_WRITE_SEED: u8 = 0x58;
const ALIAS_PLACED_SEED: u8 = 0x6a;
const ALIAS_TILE_SEED: u8 = 0x7c;

/// Whether `device` has tiled resources at tier 2 or above, where a read
/// of a null tile gives 0 and a write to one is dropped; why not, when not.
pub fn tier_2(device: &ID3D12Device) -> Result<(), String> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the structure the feature names, outliving the call.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }
    .map_err(|e| format!("the device does not say its tiled resources tier: {e}"))?;
    if options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
        return Err(format!(
            "tiled resources tier {} is below 2",
            options.TiledResourcesTier.0
        ));
    }
    Ok(())
}

/// A reserved buffer of `bytes`, every tile unmapped, made with `flags`.
pub fn reserved_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<ID3D12Resource, String> {
    let mut desc = buffer_desc(bytes);
    desc.Flags = flags;
    let mut reserved: Option<ID3D12Resource> = None;
    // SAFETY: the description and out pointer outlive the call.
    unsafe {
        device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
    }
    .map_err(|e| {
        format!(
            "cannot make a {bytes:#x}-byte reserved buffer with flags {:#x}: {e}",
            flags.0
        )
    })?;
    reserved.ok_or_else(|| "CreateReservedResource gave no resource".into())
}

/// Maps `runs` of `resource`'s tiles onto `heap`, or to null tiles, in one
/// `UpdateTileMappings` call made on `queue`'s submitter thread: after
/// every list submitted before it, before every list submitted after it,
/// first run to last (a later run wins where two overlap). Refused, with
/// nothing sent, when the runs do not fit the resource and the heap
/// ([`check`]); the call itself checks nothing and returns nothing. The
/// fence value signalled after it.
///
/// `resource` must be a reserved buffer; a list that uses it while the
/// mapping changes must be ordered by this call, as any list is.
pub fn update_tiles(
    queue: &Queue,
    resource: &ID3D12Resource,
    heap: Option<&ID3D12Heap>,
    runs: Vec<TileRun>,
) -> Result<Submitted, String> {
    // SAFETY: live interfaces; the descriptions are plain data.
    let resource_tiles = unsafe { resource.GetDesc() }.Width.div_ceil(TILE_BYTES);
    // SAFETY: as above.
    let heap_tiles = heap.map(|heap| unsafe { heap.GetDesc() }.SizeInBytes / TILE_BYTES);
    check(&runs, resource_tiles, heap_tiles).map_err(|refusal| refusal.to_string())?;
    u32::try_from(runs.len()).map_err(|_| format!("{} tile runs in one call", runs.len()))?;
    let (resource, heap) = (resource.clone(), heap.cloned());
    queue.in_order(Box::new(move |queue| {
        // SAFETY: the runs fit the resource and the heap (checked above),
        // and the submitter thread orders the call among the lists.
        unsafe { update_tile_mappings(queue, &resource, heap.as_ref(), &runs) }
    }))
}

/// The `UpdateTileMappings` call of [`update_tiles`]: one region and one
/// range a run, so each range covers its region's tiles exactly.
///
/// # Safety
///
/// `runs` passed [`check`] for `resource` and `heap` and are at most
/// `u32::MAX`, and the caller is the queue's submitter thread.
unsafe fn update_tile_mappings(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    heap: Option<&ID3D12Heap>,
    runs: &[TileRun],
) {
    let starts: Vec<_> = runs
        .iter()
        .map(|run| D3D12_TILED_RESOURCE_COORDINATE {
            X: run.tile,
            ..Default::default()
        })
        .collect();
    let sizes: Vec<_> = runs
        .iter()
        .map(|run| D3D12_TILE_REGION_SIZE {
            NumTiles: run.count,
            ..Default::default()
        })
        .collect();
    let flags: Vec<D3D12_TILE_RANGE_FLAGS> = runs
        .iter()
        .map(|run| match run.heap_tile {
            Some(_) => D3D12_TILE_RANGE_FLAG_NONE,
            None => D3D12_TILE_RANGE_FLAG_NULL,
        })
        .collect();
    let offsets: Vec<u32> = runs.iter().map(|run| run.heap_tile.unwrap_or(0)).collect();
    let counts: Vec<u32> = runs.iter().map(|run| run.count).collect();
    // At most u32::MAX runs: the caller's contract.
    let n = runs.len() as u32;
    // SAFETY: every array has `n` entries and outlives the call; the
    // caller's contract for the runs and the order.
    unsafe {
        queue.UpdateTileMappings(
            resource,
            n,
            Some(starts.as_ptr()),
            Some(sizes.as_ptr()),
            heap,
            n,
            Some(flags.as_ptr()),
            Some(offsets.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

/// A closed command list and the allocator it was recorded on, which must
/// live until the GPU has run it.
pub struct Recorded {
    /// The allocator under the list.
    pub allocator: ID3D12CommandAllocator,
    /// The list, closed.
    pub list: ID3D12CommandList,
}

/// One list recorded with `record` on a new allocator, closed.
pub fn record(
    gpu: &GpuContext,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Result<Recorded, String> {
    let device = gpu.device();
    // SAFETY: a live device.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| format!("cannot make a command allocator: {e}"))?;
    // SAFETY: a live device and allocator; no initial pipeline.
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .map_err(|e| format!("cannot make a command list: {e}"))?;
    record(&list);
    // SAFETY: the list is open.
    unsafe { list.Close() }.map_err(|e| format!("cannot close a command list: {e}"))?;
    let list = list
        .cast()
        .map_err(|e| format!("a graphics command list is no command list: {e}"))?;
    Ok(Recorded { allocator, list })
}

/// Records one list with `record`, submits it and blocks until the GPU has
/// run it; why not, when the device refuses or is removed. When the submit
/// or the wait fails the list may still be queued, so its allocator is
/// leaked rather than freed under it (the caller leaks what the list uses
/// the same way, with [`keep_while_queued`]).
pub fn run_once(
    gpu: &GpuContext,
    record_list: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Result<(), String> {
    let recorded = record(gpu, record_list)?;
    let waited = gpu
        .queue()
        .submit(vec![recorded.list.clone()])
        .and_then(|ran| gpu.queue().timeline().wait(ran.value, &mut Event::new()?));
    if let Err(why) = waited {
        keep_while_queued(gpu, recorded);
        return Err(why);
    }
    match gpu.health().check("a list of the tile probe") {
        Some(removal) => Err(format!("the device was removed: {removal}")),
        None => Ok(()),
    }
}

/// Leaks `held`, which a list that failed may still use, unless the device
/// is removed: then no list runs any more, and a leak would keep the
/// removed device alive, so that the next device made on the adapter
/// would be the removed one again ([`GpuContext::remake`]).
fn keep_while_queued<T>(gpu: &GpuContext, held: T) {
    if gpu
        .health()
        .check("a failed list of the tile probe")
        .is_none()
    {
        std::mem::forget(held);
    }
}

/// A readback buffer of `bytes`, in the copy destination state.
pub fn readback_buffer(gpu: &GpuContext, bytes: usize) -> Result<ID3D12Resource, String> {
    committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(bytes as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
}

/// The first `bytes` of `buffer`, a readback or GPU upload buffer the GPU
/// is done writing, mapped and copied out.
pub fn mapped_bytes(buffer: &ID3D12Resource, bytes: usize) -> Result<Vec<u8>, String> {
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: bytes,
    };
    // SAFETY: the buffer is at least `bytes` long, mapped until Unmap, and
    // the GPU is done writing it; nothing is written, so the written range
    // is empty.
    unsafe {
        buffer
            .Map(0, Some(&all), Some(&mut mapped))
            .map_err(|e| format!("cannot map a buffer to read it: {e}"))?;
        let read = std::slice::from_raw_parts(mapped.cast::<u8>(), bytes).to_vec();
        buffer.Unmap(0, Some(&D3D12_RANGE::default()));
        Ok(read)
    }
}

/// `bytes` of `from` from byte `offset`, as the GPU reads them: copied
/// into a readback buffer, waited for and mapped.
pub fn read_back(
    gpu: &GpuContext,
    from: &ID3D12Resource,
    offset: u64,
    bytes: usize,
) -> Result<Vec<u8>, String> {
    copied_back(gpu, from, offset, bytes, false)
}

/// [`read_back`], the copy after an aliasing barrier onto `from` when
/// `aliased`: `from` shares memory another resource may have used.
fn copied_back(
    gpu: &GpuContext,
    from: &ID3D12Resource,
    offset: u64,
    bytes: usize,
    aliased: bool,
) -> Result<Vec<u8>, String> {
    let readback = readback_buffer(gpu, bytes)?;
    // SAFETY: both buffers live until the GPU has run the list, or are
    // leaked when it may still run.
    let ran = run_once(gpu, |list| unsafe {
        if aliased {
            list.ResourceBarrier(&[aliasing(None, Some(from))]);
        }
        list.CopyBufferRegion(&readback, 0, from, offset, bytes as u64);
    });
    if let Err(why) = ran {
        keep_while_queued(gpu, readback);
        return Err(why);
    }
    mapped_bytes(&readback, bytes)
}

/// `bytes` as dwords, little-endian, for an upload buffer.
fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Copies `bytes` into `to` at byte `offset` on the GPU, after an aliasing
/// barrier onto `to`, and waits.
fn gpu_write(
    gpu: &GpuContext,
    to: &ID3D12Resource,
    offset: u64,
    bytes: &[u8],
) -> Result<(), String> {
    let source = uploaded(gpu.device(), &dwords(bytes))?;
    // SAFETY: both buffers live until the GPU has run the list, or are
    // leaked when it may still run.
    let ran = run_once(gpu, |list| unsafe {
        list.ResourceBarrier(&[aliasing(None, Some(to))]);
        list.CopyBufferRegion(to, offset, &source, 0, bytes.len() as u64);
    });
    if ran.is_err() {
        keep_while_queued(gpu, source);
    }
    ran
}

/// Host memory as the run backs the console's physical pages: a section of
/// the page file and one view of all of it. Unmapped and closed on drop.
pub struct HostPages {
    section: HANDLE,
    view: *mut c_void,
    bytes: usize,
}

impl HostPages {
    /// `tiles` tiles of fresh, zeroed page-file memory, mapped once.
    pub fn new(tiles: u32) -> Result<HostPages, String> {
        let bytes = u64::from(tiles) * TILE_BYTES;
        let (high, low) = ((bytes >> 32) as u32, bytes as u32);
        // SAFETY: a new unnamed section, closed on drop.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                None,
                PAGE_READWRITE | SEC_COMMIT,
                high,
                low,
                PCWSTR::null(),
            )
        }
        .map_err(|e| format!("cannot make a {bytes:#x}-byte section: {e}"))?;
        let bytes = bytes as usize;
        // SAFETY: the section just made, viewed whole.
        let view = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, bytes) };
        if view.Value.is_null() {
            let why = windows::core::Error::from_win32();
            // SAFETY: the section made above, with no view.
            let _ = unsafe { CloseHandle(section) };
            return Err(format!("cannot view a {bytes:#x}-byte section: {why}"));
        }
        Ok(HostPages {
            section,
            view: view.Value,
            bytes,
        })
    }

    /// The view's base: the base of a whole allocation, committed whole.
    pub fn at(&self) -> *mut c_void {
        self.view
    }

    /// The view's bytes, for the CPU to read and write.
    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view is `bytes` long and lives as long as `self`.
        unsafe { std::slice::from_raw_parts_mut(self.view.cast::<u8>(), self.bytes) }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        // SAFETY: the view and section `new` made, no longer used; a
        // failure leaks them, which ends with the process.
        unsafe {
            let _ = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view });
            let _ = CloseHandle(self.section);
        }
    }
}

/// The byte at `i` of the probe's pattern from `seed`: never 0, so a null
/// tile's zeros cannot pass for it, and not constant, so a shifted or
/// partial read shows.
pub fn pattern_byte(seed: u8, i: usize) -> u8 {
    ((i % 251) as u8 ^ seed) | 1
}

/// One tile of pattern `seed`.
pub fn pattern_tile(seed: u8) -> Vec<u8> {
    (0..TILE).map(|i| pattern_byte(seed, i)).collect()
}

/// A heap the queue's page pool may live in (see the module's doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// The pool's host pages opened in place: system RAM, no copy.
    InPlace,
    /// A default heap in card memory, the host pages its RAM twin.
    Default,
    /// A GPU upload heap in card memory the CPU maps, the host pages its
    /// RAM twin.
    GpuUpload,
}

impl Home {
    /// Every home, in the order [`probe`] tries them.
    pub const ALL: [Home; 3] = [Home::InPlace, Home::Default, Home::GpuUpload];

    /// The home's name in the probe's line.
    pub fn name(self) -> &'static str {
        match self {
            Home::InPlace => "in place",
            Home::Default => "default heap",
            Home::GpuUpload => "GPU upload heap",
        }
    }
}

/// What [`probe`] found for one home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// Every property held with a reserved buffer of these flags.
    Works(D3D12_RESOURCE_FLAGS),
    /// The device has no such home or makes no such buffer: the host keeps
    /// the step 60b path there, and nothing is wrong.
    Unsupported(String),
    /// The device took the mapping but a property failed, or the debug
    /// layer reported an error: a driver or host bug to look at.
    Wrong(String),
    /// The device was removed while the home was tried (the attempt's
    /// flags and the removal): the home is not usable and the host keeps
    /// the step 60b path there. Not a wrong property, but on hardware a
    /// driver reset, to look at.
    RemovesDevice(String),
}

/// A probe heap of [`PROBE_TILES`] tiles in `home`, with a placed buffer
/// across it and the CPU's way to its bytes. Fields drop in order: the
/// resources before the memory under them.
struct ProbeHeap {
    home: Home,
    heap: ID3D12Heap,
    placed: ID3D12Resource,
    /// [`Home::InPlace`]: the heap opened over `host`.
    _opened: Option<TitleMemory>,
    /// [`Home::InPlace`]: the host pages under the heap.
    host: Option<HostPages>,
}

impl ProbeHeap {
    /// The heap, or why the device has none in `home`.
    fn new(gpu: &GpuContext, home: Home) -> Result<ProbeHeap, String> {
        match home {
            Home::InPlace => {
                let host = HostPages::new(PROBE_TILES)?;
                // SAFETY: the view is a whole allocation, committed whole,
                // and outlives the heap (field order).
                let opened = unsafe { TitleMemory::open(gpu.device(), host.at()) }?;
                Ok(ProbeHeap {
                    home,
                    heap: opened.heap().clone(),
                    placed: opened.buffer().clone(),
                    _opened: Some(opened),
                    host: Some(host),
                })
            }
            Home::Default => ProbeHeap::made(gpu, home, D3D12_HEAP_TYPE_DEFAULT),
            // GPU upload heaps only, not step 67.14's vendor memory: the
            // tile probe needs GPU writes, which that memory never takes.
            Home::GpuUpload if gpu.gpu_upload_heaps() => {
                ProbeHeap::made(gpu, home, D3D12_HEAP_TYPE_GPU_UPLOAD)
            }
            Home::GpuUpload => Err("the device makes no GPU upload heaps".into()),
        }
    }

    /// A heap of type `kind` the host makes, and a buffer placed across it.
    fn made(gpu: &GpuContext, home: Home, kind: D3D12_HEAP_TYPE) -> Result<ProbeHeap, String> {
        let device = gpu.device();
        let bytes = u64::from(PROBE_TILES) * TILE_BYTES;
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: `desc` and the out pointer outlive the call.
        unsafe { device.CreateHeap(&desc, &mut heap) }
            .map_err(|e| format!("cannot make a {}: {e}", home.name()))?;
        let heap = heap.ok_or("CreateHeap gave no heap")?;
        let mut placed: Option<ID3D12Resource> = None;
        // SAFETY: the heap holds the buffer; the description and out
        // pointer outlive the call.
        unsafe {
            device.CreatePlacedResource(
                &heap,
                0,
                &buffer_desc(bytes),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
        }
        .map_err(|e| format!("cannot place a buffer in a {}: {e}", home.name()))?;
        Ok(ProbeHeap {
            home,
            heap,
            placed: placed.ok_or("CreatePlacedResource gave no resource")?,
            _opened: None,
            host: None,
        })
    }

    /// Writes `bytes` into heap tile `tile` the way the CPU reaches this
    /// home: the host pages, a copy from the RAM twin, or the mapped
    /// pointer.
    fn cpu_write(&mut self, gpu: &GpuContext, tile: usize, bytes: &[u8]) -> Result<(), String> {
        let offset = tile * TILE;
        if let Some(host) = &mut self.host {
            host.bytes()[offset..offset + bytes.len()].copy_from_slice(bytes);
            return Ok(());
        }
        if self.home == Home::Default {
            return gpu_write(gpu, &self.placed, offset as u64, bytes);
        }
        let mut mapped = std::ptr::null_mut();
        let written = D3D12_RANGE {
            Begin: offset,
            End: offset + bytes.len(),
        };
        // SAFETY: the placed buffer covers the heap, mapped until Unmap;
        // no list that uses the heap is running (each is waited for).
        unsafe {
            self.placed
                .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
                .map_err(|e| format!("cannot map the GPU upload buffer: {e}"))?;
            let at = mapped.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
            self.placed.Unmap(0, Some(&written));
        }
        Ok(())
    }

    /// Heap tile `tile` as the CPU reads this home: the host pages, a
    /// readback into the RAM twin, or the mapped pointer.
    fn cpu_read(&mut self, gpu: &GpuContext, tile: usize) -> Result<Vec<u8>, String> {
        let offset = tile * TILE;
        if let Some(host) = &mut self.host {
            return Ok(host.bytes()[offset..offset + TILE].to_vec());
        }
        if self.home == Home::Default {
            return copied_back(gpu, &self.placed, offset as u64, TILE, true);
        }
        let read = mapped_bytes(&self.placed, offset + TILE)?;
        Ok(read[offset..].to_vec())
    }
}

/// Fails with `why` unless `held`.
fn expect(held: bool, why: &str) -> Result<(), String> {
    if held {
        Ok(())
    } else {
        Err(why.into())
    }
}

/// Every property the queue's tile mappings need, on `heap` and a
/// reserved buffer of [`PROBE_TILES`] tiles over it; the first that fails.
fn properties(
    gpu: &GpuContext,
    heap: &mut ProbeHeap,
    reserved: &ID3D12Resource,
) -> Result<(), String> {
    let queue = gpu.queue();
    let onto = |tile, heap_tile| TileRun {
        tile,
        count: 1,
        heap_tile: Some(heap_tile),
    };
    let null = |tile| TileRun {
        tile,
        count: 1,
        heap_tile: None,
    };
    let tile_read = |tile: u64| copied_back(gpu, reserved, tile * TILE_BYTES, TILE, true);
    let zeros = |bytes: &[u8]| bytes.iter().all(|&b| b == 0);
    let tile_offset = |tile: u64| tile * TILE_BYTES;

    heap.cpu_write(gpu, 0, &pattern_tile(HEAP_0_SEED))?;
    heap.cpu_write(gpu, 1, &pattern_tile(FIRST_SEED))?;
    // Both tiles onto heap tile 1: a heap offset not 0, and one pool page
    // at two title GPU addresses.
    update_tiles(
        queue,
        reserved,
        Some(&heap.heap),
        vec![onto(0, 1), onto(1, 1)],
    )?;
    let first = pattern_tile(FIRST_SEED);
    expect(
        tile_read(0)? == first,
        "a tile onto heap tile 1 reads other bytes than the heap tile",
    )?;
    expect(
        tile_read(1)? == first,
        "a second tile onto the same heap tile reads other bytes",
    )?;

    heap.cpu_write(gpu, 1, &pattern_tile(CPU_WRITE_SEED))?;
    expect(
        tile_read(0)? == pattern_tile(CPU_WRITE_SEED),
        "the GPU does not read a CPU write made after the mapping",
    )?;

    gpu_write(gpu, reserved, tile_offset(0), &pattern_tile(GPU_WRITE_SEED))?;
    let written = pattern_tile(GPU_WRITE_SEED);
    expect(
        heap.cpu_read(gpu, 1)? == written,
        "a GPU write through a tile does not reach the heap tile under it",
    )?;

    update_tiles(queue, reserved, None, vec![null(1)])?;
    expect(zeros(&tile_read(1)?), "a null tile does not read 0")?;
    expect(
        tile_read(0)? == written,
        "a null unmap of one tile moved the other",
    )?;
    gpu_write(
        gpu,
        reserved,
        tile_offset(1),
        &pattern_tile(NULL_WRITE_SEED),
    )?;
    expect(zeros(&tile_read(1)?), "a write to a null tile is read back")?;
    expect(
        heap.cpu_read(gpu, 0)? == pattern_tile(HEAP_0_SEED) && heap.cpu_read(gpu, 1)? == written,
        "a write to a null tile reached the heap",
    )?;

    aliased_in_one_list(gpu, heap, reserved)?;

    update_tiles(queue, reserved, None, vec![null(0)])?;
    expect(zeros(&tile_read(0)?), "an unmapped tile does not read 0")?;
    expect(
        heap.cpu_read(gpu, 1)? == pattern_tile(ALIAS_TILE_SEED),
        "an unmap changed the heap tile it left",
    )
}

/// Tile 0 of `reserved` is mapped onto heap tile 1: one list writes
/// through the placed buffer and reads through the tile, another writes
/// through the tile and reads through the placed buffer, each with an
/// aliasing barrier between, as the pool's placed buffer and the title GPU
/// ranges' tiles will be used in one list.
fn aliased_in_one_list(
    gpu: &GpuContext,
    heap: &ProbeHeap,
    reserved: &ID3D12Resource,
) -> Result<(), String> {
    let heap_tile_1 = TILE_BYTES;
    let read = |from: &ID3D12Resource,
                from_offset: u64,
                to: &ID3D12Resource,
                to_offset: u64,
                seed: u8|
     -> Result<Vec<u8>, String> {
        let source = uploaded(gpu.device(), &dwords(&pattern_tile(seed)))?;
        let readback = readback_buffer(gpu, TILE)?;
        // SAFETY: every buffer lives until the GPU has run the list, or is
        // leaked when it may still run.
        let ran = run_once(gpu, |list| unsafe {
            list.ResourceBarrier(&[aliasing(None, Some(to))]);
            list.CopyBufferRegion(to, to_offset, &source, 0, TILE_BYTES);
            list.ResourceBarrier(&[aliasing(Some(to), Some(from))]);
            list.CopyBufferRegion(&readback, 0, from, from_offset, TILE_BYTES);
        });
        if let Err(why) = ran {
            keep_while_queued(gpu, (source, readback));
            return Err(why);
        }
        mapped_bytes(&readback, TILE)
    };
    expect(
        read(reserved, 0, &heap.placed, heap_tile_1, ALIAS_PLACED_SEED)?
            == pattern_tile(ALIAS_PLACED_SEED),
        "in one list, the tile does not read the placed buffer's write",
    )?;
    expect(
        read(&heap.placed, heap_tile_1, reserved, 0, ALIAS_TILE_SEED)?
            == pattern_tile(ALIAS_TILE_SEED),
        "in one list, the placed buffer does not read the tile's write",
    )
}

/// The device's info queue, which exists only while the debug layer runs.
fn info_queue(device: &ID3D12Device) -> Option<ID3D12InfoQueue> {
    device.cast().ok()
}

/// The debug layer's errors since message `first`, as one refusal.
fn debug_clean(queue: Option<&ID3D12InfoQueue>, first: u64) -> Result<(), String> {
    let errors = queue
        .map(|q| debug_errors_from(q, first))
        .unwrap_or_default();
    match errors.as_slice() {
        [] => Ok(()),
        _ => Err(format!("debug layer: {}", errors.join(" | "))),
    }
}

/// What the device does with the queue's tile mappings in `home`: each
/// reserved-buffer flag set ([`RESERVED_FLAGS`]) is tried in order until
/// every property holds ([`properties`]: reads and writes of the CPU and
/// the GPU, a heap offset, two tiles onto one heap tile, null tiles,
/// writes to them, aliasing in one list, and no debug-layer error). The
/// device's removed reason is asked after each step: once it is removed,
/// nothing more is tried on it.
///
/// `gpu` should be a device of the probe's own ([`probe_on_own_device`]):
/// a removal here ends everything made on the device.
pub fn probe_home(gpu: &GpuContext, home: Home) -> Found {
    if let Err(why) = tier_2(gpu.device()) {
        return Found::Unsupported(why);
    }
    let made = ProbeHeap::new(gpu, home);
    if let Some(removal) = gpu.health().check("the tile probe's heap") {
        return Found::RemovesDevice(format!("making the heap: {removal}"));
    }
    let mut heap = match made {
        Ok(heap) => heap,
        Err(why) => return Found::Unsupported(why),
    };
    let info = info_queue(gpu.device());
    let (mut refused, mut wrong) = (Vec::new(), Vec::new());
    for &flags in &RESERVED_FLAGS {
        let size = u64::from(PROBE_TILES) * TILE_BYTES;
        // SAFETY: a live info queue.
        let first = info
            .as_ref()
            .map_or(0, |q| unsafe { q.GetNumStoredMessages() });
        let tried = reserved_buffer(gpu.device(), size, flags).map(|reserved| {
            properties(gpu, &mut heap, &reserved).and_then(|()| debug_clean(info.as_ref(), first))
        });
        if let Some(removal) = gpu.health().check("the tile probe") {
            let said = match tried {
                Ok(Err(why)) | Err(why) => format!(" (the attempt said: {why})"),
                Ok(Ok(())) => String::new(),
            };
            return Found::RemovesDevice(format!("flags {:#x}: {removal}{said}", flags.0));
        }
        match tried {
            Ok(Ok(())) => return Found::Works(flags),
            Ok(Err(why)) => wrong.push(format!("flags {:#x}: {why}", flags.0)),
            Err(why) => refused.push(why),
        }
    }
    if wrong.is_empty() {
        Found::Unsupported(refused.join("; "))
    } else {
        wrong.extend(refused);
        Found::Wrong(wrong.join("; "))
    }
}

/// [`probe_home`] on a device of its own, made on `adapter` for this home
/// and released, with everything made on it, before this returns. D3D12
/// makes one device per adapter in a process: while another device on
/// `adapter` lives (the title's), the one made here is that device, so
/// call this before the title's device is made. A device made here that is
/// already removed means something made on an earlier one is still held:
/// a host bug, said as [`Found::Wrong`].
pub fn probe_on_own_device(adapter: &Adapter, home: Home) -> Found {
    let gpu = match GpuContext::new(adapter) {
        Ok(gpu) => gpu,
        Err(why) => return Found::Unsupported(format!("no device to probe on: {why}")),
    };
    if let Some(removal) = gpu.health().check("a device made for the tile probe") {
        return Found::Wrong(format!(
            "the device made for this home is a removed one ({removal}): something made on an earlier device is still held"
        ));
    }
    probe_home(&gpu, home)
}

/// [`probe_on_own_device`] for every home, in [`Home::ALL`]'s order, so a
/// home that removes its device leaves the others' devices whole.
///
/// Run it once a run, before the title's device is made and off the
/// title's threads, on no title memory: it makes its own synthetic pages.
/// A removal here is still a removal on the card: on hardware it is a
/// driver reset that disturbs every program on the GPU, which is why
/// `ANACONDA_QUEUE_TILE_MAPPINGS`, which runs it, stays off by default
/// and is not turned on in a run without consent for that run.
pub fn probe(adapter: &Adapter) -> Vec<(Home, Found)> {
    Home::ALL
        .iter()
        .map(|&home| (home, probe_on_own_device(adapter, home)))
        .collect()
}

/// The probe's findings as one line, for the `[graphics]` log.
pub fn probe_line(found: &[(Home, Found)]) -> String {
    let homes: Vec<String> = found
        .iter()
        .map(|(home, found)| match found {
            Found::Works(flags) => format!("{}: works, reserved flags {:#x}", home.name(), flags.0),
            Found::Unsupported(why) => format!("{}: not supported ({why})", home.name()),
            Found::Wrong(why) => format!("{}: WRONG ({why})", home.name()),
            Found::RemovesDevice(why) => format!("{}: removes the device ({why})", home.name()),
        })
        .collect();
    format!("queue tile mappings: {}", homes.join("; "))
}
