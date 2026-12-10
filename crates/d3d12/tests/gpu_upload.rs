//! GPU upload heaps on WARP and on hardware (docs/design.md §2.1, step
//! 67.0): card memory the CPU writes through a mapped pointer. Where the
//! device has them, a placed buffer in one is mapped, written by the CPU
//! and read by the GPU, byte for byte; then a reserved buffer's tile is
//! mapped onto the same heap, which the plan needs for the queue's page
//! pool, and what the device did with it is said. Where the device has no
//! GPU upload heaps the test says so and passes: WARP need not have them,
//! and the host's fallback is today's path.
//!
//! The tests take turns at WARP, as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{buffer_desc, committed};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Heap, ID3D12Resource,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS,
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED,
    D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES,
    D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_REGION_SIZE,
};

/// One tile: the unit of a reserved resource's mappings, and the console's
/// page.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;
/// Tiles in the test heap.
const HEAP_TILES: u64 = 2;
/// The synthetic bytes the CPU writes: a counter, so a shifted or partial
/// copy shows.
const PATTERN_STEP: u32 = 0x0101_0101;

/// Held by each test while it uses WARP. A static, since libtest gives its
/// tests nothing else to share.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it ends
/// last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, GpuContext), String> {
    // A test that panicked in its turn poisons the lock; WARP is unharmed.
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Ok((
        turn,
        GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)?,
    ))
}

/// The dwords the CPU writes into one tile.
fn pattern() -> Vec<u32> {
    (0..(TILE / 4) as u32)
        .map(|n| n.wrapping_mul(PATTERN_STEP))
        .collect()
}

/// Records one list with `record`, submits it and blocks until the GPU has
/// run it; why not, when the device refuses or removes itself, so a test
/// that only documents a refusal can say it.
fn run(gpu: &GpuContext, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<(), String> {
    let device = gpu.device();
    // Alive until the wait below is over.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| format!("cannot make a command allocator: {e}"))?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .map_err(|e| format!("cannot make a command list: {e}"))?;
    record(&list);
    unsafe { list.Close() }.map_err(|e| format!("cannot close the list: {e}"))?;
    let list = list
        .cast()
        .map_err(|e| format!("the list is no command list: {e}"))?;
    let ran = gpu.queue().submit(vec![list])?.value;
    gpu.queue().timeline().wait(ran, &mut Event::new()?)
}

/// The first tile of `buffer` as the GPU reads it: copied into a readback
/// buffer and mapped; why not, when the copy fails or the device is
/// removed before the readback is mapped.
fn gpu_read(gpu: &GpuContext, buffer: &ID3D12Resource) -> Result<Vec<u32>, String> {
    let readback = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(TILE),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )?;
    // SAFETY: both buffers live until the GPU has run the list.
    run(gpu, |list| unsafe {
        list.CopyBufferRegion(&readback, 0, buffer, 0, TILE);
    })?;
    if let Some(removal) = gpu.health().check("a copy into a readback buffer") {
        return Err(format!("the device was removed: {removal}"));
    }
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: TILE as usize,
    };
    // SAFETY: the buffer is one tile, mapped until Unmap.
    unsafe {
        readback
            .Map(0, Some(&all), Some(&mut mapped))
            .map_err(|e| format!("cannot map the readback buffer: {e}"))?;
        let read = std::slice::from_raw_parts(mapped.cast::<u32>(), (TILE / 4) as usize).to_vec();
        readback.Unmap(0, None);
        Ok(read)
    }
}

/// A heap of [`HEAP_TILES`] tiles in card memory the CPU can map.
fn upload_heap(device: &ID3D12Device) -> Result<ID3D12Heap, String> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP_TILES * TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: `desc` and the out pointer outlive the call.
    unsafe { device.CreateHeap(&desc, &mut heap) }
        .map_err(|e| format!("cannot make a GPU upload heap: {e}"))?;
    heap.ok_or_else(|| "CreateHeap gave no heap".into())
}

/// Maps a one-tile reserved buffer's tile onto tile 0 of `heap`, where the
/// placed buffer lies, and gives what the GPU reads through it; or why
/// it could not be made.
fn tiled_over(gpu: &GpuContext, heap: &ID3D12Heap) -> Result<Vec<u32>, String> {
    let device = gpu.device();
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
    if options.TiledResourcesTier == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
        return Err("the device has no tiled resources".into());
    }
    let mut reserved: Option<ID3D12Resource> = None;
    // SAFETY: the description and out pointer outlive the call.
    unsafe {
        device.CreateReservedResource(
            &buffer_desc(TILE),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut reserved,
        )
    }
    .map_err(|e| format!("cannot make a reserved buffer: {e}"))?;
    let reserved = reserved.ok_or("CreateReservedResource gave no resource")?;
    let start = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 1,
        ..Default::default()
    };
    let (flags, offset, count) = (D3D12_TILE_RANGE_FLAG_NONE, 0u32, 1u32);
    // SAFETY: every pointer is to a local that outlives the call; the
    // queue's later submissions run after the mapping, in queue order.
    unsafe {
        gpu.queue().raw().UpdateTileMappings(
            &reserved,
            1,
            Some(&start),
            Some(&size),
            heap,
            1,
            Some(&flags),
            Some(&offset),
            Some(&count),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    gpu_read(gpu, &reserved)
}

/// What this proves: where GPU upload heaps exist, the CPU writes card
/// memory through a placed buffer's mapped pointer and the GPU reads those
/// bytes with no copy between. What it documents, without failing: whether
/// a reserved buffer's tile can be mapped onto the same heap.
#[test]
fn a_gpu_upload_heap_holds_what_the_cpu_wrote_for_the_gpu() {
    let (_turn, gpu) = require_gpu!(warp());
    if !gpu.gpu_upload_heaps() {
        eprintln!("GPU upload heaps: not supported on this device; nothing to check");
        return;
    }
    let device = gpu.device();
    let heap = upload_heap(device).unwrap();
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: the heap holds the tile; the description and out pointer
    // outlive the call.
    unsafe {
        device.CreatePlacedResource(
            &heap,
            0,
            &buffer_desc(TILE),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut placed,
        )
    }
    .unwrap();
    let placed = placed.unwrap();
    let written = pattern();
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: TILE as usize,
    };
    // SAFETY: the buffer is one tile, mapped until Unmap; the CPU reads
    // nothing of it (write-combined on a discrete card).
    unsafe {
        placed
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
            .unwrap();
        std::ptr::copy_nonoverlapping(written.as_ptr(), mapped.cast::<u32>(), written.len());
        placed.Unmap(0, Some(&all));
    }
    assert!(
        gpu_read(&gpu, &placed).unwrap() == written,
        "the GPU read other bytes"
    );
    eprintln!("GPU upload heaps: supported; a placed buffer's CPU writes read back on the GPU");
    match tiled_over(&gpu, &heap) {
        Ok(read) if read == written => eprintln!(
            "GPU upload heaps: a reserved buffer's tile mapped onto the heap reads the placed buffer's bytes"
        ),
        Ok(_) => eprintln!(
            "GPU upload heaps: a reserved buffer's tile mapped onto the heap reads other bytes"
        ),
        Err(why) => eprintln!("GPU upload heaps: a tile mapped onto the heap: {why}"),
    }
}
