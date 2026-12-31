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

use anaconda_d3d12::card_memory::CardPath;
use anaconda_d3d12::gpu::tiles::{read_back, TILE_BYTES as TILE};
use anaconda_d3d12::gpu::title_memory::TitleMemory;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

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

/// The tile of `buffer` from byte `offset` as the GPU reads it, as dwords.
fn gpu_read(gpu: &GpuContext, buffer: &ID3D12Resource, offset: u64) -> Result<Vec<u32>, String> {
    let bytes = read_back(gpu, buffer, offset, TILE as usize)?;
    Ok(bytes
        .chunks(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// What this proves: where GPU upload heaps exist, the CPU writes card
/// memory through the mapped pointer of an upload home's buffer
/// (`TitleMemory::upload`, step 67.6) and the GPU reads those bytes with
/// no copy between, at the 64 KiB-aligned home the title would get even
/// where the device maps the heap off that grain.
#[test]
fn a_gpu_upload_heap_holds_what_the_cpu_wrote_for_the_gpu() {
    let (_turn, gpu) = require_gpu!(warp());
    if !gpu.gpu_upload_heaps() {
        eprintln!("GPU upload heaps: not supported on this device; nothing to check");
        return;
    }
    let home = TitleMemory::upload(gpu.device(), CardPath::GpuUpload, TILE).unwrap();
    let written = pattern();
    let at = home.home().expect("an upload home is mapped");
    assert_eq!(at % TILE, 0, "the home is aligned");
    let offset = at - home.mapped().expect("an upload home is mapped");
    // SAFETY: the home is one tile, mapped for its life; the CPU reads
    // nothing of it (write-combined on a discrete card).
    unsafe { std::ptr::copy_nonoverlapping(written.as_ptr(), at as *mut u32, written.len()) };
    assert!(
        gpu_read(&gpu, home.buffer(), offset).unwrap() == written,
        "the GPU read other bytes"
    );
    eprintln!("GPU upload heaps: supported; a placed buffer's CPU writes read back on the GPU");
}
