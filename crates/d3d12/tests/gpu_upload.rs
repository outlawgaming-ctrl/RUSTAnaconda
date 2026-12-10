//! GPU upload heaps on WARP (docs/design.md §2.1, step 67.0): card memory
//! the CPU writes through a mapped pointer. Where the device has them, a
//! placed buffer in one is mapped, written by the CPU and read by the GPU,
//! byte for byte. Where the device has no GPU upload heaps the test says so
//! and passes: WARP need not have them, and the host's fallback is today's
//! path. A reserved buffer's tiles mapped onto such a heap are checked by
//! the tile probe (`tests/tiles.rs`, stage 67.3), on WARP and on hardware.
//!
//! The tests take turns at WARP, as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::buffer_desc;
use anaconda_d3d12::gpu::tiles::{read_back, TILE_BYTES as TILE};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Heap, ID3D12Resource, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_STATE_COMMON,
};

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

/// The first tile of `buffer` as the GPU reads it, as dwords.
fn gpu_read(gpu: &GpuContext, buffer: &ID3D12Resource) -> Result<Vec<u32>, String> {
    let bytes = read_back(gpu, buffer, 0, TILE as usize)?;
    Ok(bytes
        .chunks(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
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

/// What this proves: where GPU upload heaps exist, the CPU writes card
/// memory through a placed buffer's mapped pointer and the GPU reads those
/// bytes with no copy between.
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
}
