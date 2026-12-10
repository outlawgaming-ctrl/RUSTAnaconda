//! Tile mappings onto memory opened in place (docs/design.md §2.1, §2.5;
//! docs/shader-draw-form.md §12.4 step 67, stage 67.3): a reserved buffer
//! whose 64 KiB tiles are mapped onto a heap opened over host memory with
//! `OpenExistingHeapFromAddress`, and unmapped to null tiles.
//!
//! Whether a device takes such a mapping is not settled by the
//! documentation: the page on opening existing heaps allows reserved
//! resources in them, the page on shared heaps says cross-adapter sharing
//! does not work with reserved resources, and `UpdateTileMappings` returns
//! nothing. So [`probe`] tries it once on host memory, before anything
//! relies on it. Nothing uses this module yet; the queue's page mappings
//! move onto it in later commits of stage 67.3, behind a switch.

use super::blit::{buffer_desc, committed};
use super::context::GpuContext;
use super::event::Event;
use super::title_memory::TitleMemory;
use std::ffi::c_void;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12Heap, ID3D12Resource, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FEATURE_D3D12_OPTIONS,
    D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TILED_RESOURCES_TIER_2, D3D12_TILED_RESOURCE_COORDINATE,
    D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES, D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAGS,
    D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NULL, D3D12_TILE_REGION_SIZE,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, SEC_COMMIT,
};

/// One tile of a reserved resource: also the console's page.
pub const TILE_BYTES: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// The flags a reserved buffer is made with, tried in this order: unordered
/// access first, so a replayed dispatch can write through it, and
/// cross-adapter first within each, as buffers placed over opened heaps
/// need it.
const RESERVED_FLAGS: [D3D12_RESOURCE_FLAGS; 4] = [
    D3D12_RESOURCE_FLAGS(
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0,
    ),
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_NONE,
];

/// The probe's synthetic bytes: not constant, so a shifted or partial read
/// shows, and never 0, so a null tile's zeros cannot pass for them.
const PROBE_SEED: u8 = 0x5a;

/// A run of a reserved resource's tiles: `count` tiles from `tile`, mapped
/// onto the heap's tiles from `heap_tile`, or to null tiles when `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRun {
    /// The resource's first tile.
    pub tile: u32,
    /// Tiles in the run.
    pub count: u32,
    /// The heap's first tile, or `None` for null tiles.
    pub heap_tile: Option<u32>,
}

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

/// Maps each of `runs` of `resource`'s tiles onto `heap`, or to null tiles,
/// in one `UpdateTileMappings` call on `queue`: after the lists already on
/// the queue, before the ones put on it later. Refused, with nothing
/// called, when a run names a heap tile and there is no heap, or a run is
/// empty.
///
/// # Safety
///
/// No list that uses `resource` may still be waiting to reach `queue`
/// (in [`super::queue::Queue`]'s channel), or it would run with the new
/// mapping; and each heap tile a run names must lie in `heap`.
pub unsafe fn update_tiles(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    heap: Option<&ID3D12Heap>,
    runs: &[TileRun],
) -> Result<(), String> {
    if let Some(empty) = runs.iter().find(|run| run.count == 0) {
        return Err(format!("an empty tile run: {empty:?}"));
    }
    if heap.is_none() {
        if let Some(mapped) = runs.iter().find(|run| run.heap_tile.is_some()) {
            return Err(format!("a tile run onto no heap: {mapped:?}"));
        }
    }
    // One region and one range a run, so each range covers its region's
    // tiles exactly, as the call requires.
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
    let n = u32::try_from(runs.len()).map_err(|_| "too many tile runs for one call")?;
    // SAFETY: every array has `n` entries and outlives the call; the
    // caller's contract for the resource, the heap and the queue order.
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
    Ok(())
}

/// Records one list with `record`, submits it and blocks until the GPU has
/// run it; why not, when the device refuses or is removed.
fn run_once(
    gpu: &GpuContext,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Result<(), String> {
    let device = gpu.device();
    // SAFETY: a live device; the allocator outlives the wait below.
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
    let ran = gpu.queue().submit(vec![list])?.value;
    gpu.queue().timeline().wait(ran, &mut Event::new()?)?;
    match gpu.health().check("a copy of tiles to a readback buffer") {
        Some(removal) => Err(format!("the device was removed: {removal}")),
        None => Ok(()),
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
    let readback = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(bytes as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )?;
    // SAFETY: both buffers live until the GPU has run the list.
    run_once(gpu, |list| unsafe {
        list.CopyBufferRegion(&readback, 0, from, offset, bytes as u64);
    })?;
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: bytes,
    };
    // SAFETY: the buffer is `bytes` long, mapped until Unmap, and the GPU
    // is done writing it.
    unsafe {
        readback
            .Map(0, Some(&all), Some(&mut mapped))
            .map_err(|e| format!("cannot map a readback buffer: {e}"))?;
        let read = std::slice::from_raw_parts(mapped.cast::<u8>(), bytes).to_vec();
        readback.Unmap(0, None);
        Ok(read)
    }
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

/// The byte at `i` of the probe's pattern from `seed`: never 0.
pub fn pattern_byte(seed: u8, i: usize) -> u8 {
    ((i % 251) as u8 ^ seed) | 1
}

/// Whether `gpu` maps a reserved buffer's tile onto a heap opened over
/// host memory, and maps it back to a null tile: the flags the reserved
/// buffer takes when it does, why not when it does not.
///
/// One tile of host page-file memory is filled with a pattern and opened
/// in place, as the queue's page pool will be; a one-tile reserved buffer
/// is mapped onto it and read by the GPU, then mapped to null and read
/// again, which must give 0. Each flag set of [`RESERVED_FLAGS`] is tried
/// in order until one reads right. It never touches title memory: a fresh
/// pool page is all 0, as a null tile reads, so a probe there proves
/// nothing.
///
/// Run it once a device, off the title's threads. On a driver that
/// mishandles the mapping it may remove the device.
pub fn probe(gpu: &GpuContext) -> Result<D3D12_RESOURCE_FLAGS, String> {
    tier_2(gpu.device())?;
    let mut host = HostPages::new(1)?;
    host.bytes()
        .iter_mut()
        .enumerate()
        .for_each(|(i, byte)| *byte = pattern_byte(PROBE_SEED, i));
    let expected = host.bytes().to_vec();
    // SAFETY: the view is a whole allocation, committed whole, and it
    // outlives `pool` (declared after it, so dropped first).
    let pool = unsafe { TitleMemory::open(gpu.device(), host.at()) }?;
    let mut refused = Vec::new();
    for flags in RESERVED_FLAGS {
        match maps_and_unmaps(gpu, pool.heap(), flags, &expected) {
            Ok(()) => return Ok(flags),
            Err(why) => refused.push(format!("flags {:#x}: {why}", flags.0)),
        }
    }
    Err(refused.join("; "))
}

/// One try of [`probe`]: a reserved buffer with `flags`, its tile mapped
/// onto tile 0 of `heap`, which holds `expected`, then to null.
fn maps_and_unmaps(
    gpu: &GpuContext,
    heap: &ID3D12Heap,
    flags: D3D12_RESOURCE_FLAGS,
    expected: &[u8],
) -> Result<(), String> {
    let device = gpu.device();
    let reserved = reserved_buffer(device, TILE_BYTES, flags)?;
    let tile = |heap_tile| TileRun {
        tile: 0,
        count: 1,
        heap_tile,
    };
    // SAFETY: no list uses the buffer before this mapping, and each copy
    // below is waited for before the next mapping, so no list that uses
    // it waits in the queue's channel; heap tile 0 lies in the heap.
    unsafe { update_tiles(gpu.queue().raw(), &reserved, Some(heap), &[tile(Some(0))]) }?;
    if read_back(gpu, &reserved, 0, expected.len())? != expected {
        return Err("the mapped tile reads other bytes than the host memory under it".into());
    }
    // SAFETY: as above; null tiles name no heap.
    unsafe { update_tiles(gpu.queue().raw(), &reserved, None, &[tile(None)]) }?;
    if read_back(gpu, &reserved, 0, expected.len())?
        .iter()
        .any(|&byte| byte != 0)
    {
        return Err("the null tile does not read 0".into());
    }
    Ok(())
}
