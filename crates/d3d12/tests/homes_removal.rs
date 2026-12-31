//! An upload home after its device is removed, on WARP
//! (docs/shader-draw-form.md §12.4 step 67.6). In a test binary of its own:
//! D3D12 makes one device per adapter in a process, so a device removed
//! here would be the device of every other WARP test running beside it.
//! What it pins: the title's threads may still write a home after a
//! removal, so the mapped pointer must stay usable while the home is held,
//! and a release then still answers. Skipped, with a line, without card
//! memory the CPU writes.

#![cfg(windows)]

use anaconda_d3d12::gpu::title_memory::TitleHeaps;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Opening};
use anaconda_harness::require_gpu;
use anaconda_memory::homes::HOME_ALIGNMENT;
use anaconda_memory::GpuMemory;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Device5;

/// A card budget every home in this test fits.
const ROOMY_BUDGET: u64 = 64 << 30;

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
}

#[test]
fn r1_a_home_stays_usable_after_its_device_is_removed() {
    let gpu = require_gpu!(warp());
    let card = gpu.card_memory(true);
    if card.path().is_none() {
        eprintln!("skipped: r1: no card memory the CPU writes: {card}");
        return;
    }
    let heaps = TitleHeaps::with_opening(gpu.device().clone(), Opening::FirstUse)
        .with_upload_homes(card.path(), Some(gpu.adapter().clone()))
        .with_home_budget(ROOMY_BUDGET);
    let at = heaps.allocate(HOME_ALIGNMENT).unwrap().unwrap();
    let Ok(device) = gpu.device().cast::<ID3D12Device5>() else {
        eprintln!("skipped: r1: the device cannot be removed on purpose");
        assert!(heaps.release(at, 0, &mut || false));
        return;
    };
    // SAFETY: the device is live; removing it is what the test is for.
    unsafe { device.RemoveDevice() };
    assert!(gpu.health().check("the test").is_some(), "removed");
    // SAFETY: inside the home, held until the release below.
    let read = unsafe {
        (at as *mut u32).write_volatile(0x1234_5678);
        (at as *const u32).read_volatile()
    };
    eprintln!("r1: after removal the home reads {read:#x}");
    assert!(heaps.release(at, 0, &mut || false));
}
