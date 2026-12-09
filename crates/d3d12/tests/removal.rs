//! A removed device made again, on WARP, headless. In a test binary of its
//! own: D3D12 makes one device per adapter in a process, so a device
//! removed here would be the device of every other WARP test running
//! beside it.

#![cfg(windows)]

use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Offscreen};
use anaconda_harness::require_gpu;
use anaconda_window::blit::Image;
use std::sync::Arc;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Device5;

fn warp() -> Result<Arc<GpuContext>, String> {
    // DRED without the debug layer, so the removal below reads its output
    // (docs/shader-draw-form.md §12.4 step 63); WARP's lines are not
    // promised, so only that the read does not crash is checked.
    if let Err(e) = anaconda_d3d12::enable_dred() {
        eprintln!("running without DRED: {e}");
    }
    let adapter = Adapter::enumerate(AdapterKind::Warp, false)?;
    GpuContext::new(&adapter).map(Arc::new)
}

/// Removes `gpu`'s device on purpose, as a driver update would.
fn remove(gpu: &GpuContext) {
    let device: ID3D12Device5 = gpu
        .device()
        .cast()
        .expect("WARP's device is an ID3D12Device5");
    // SAFETY: the device is live; removing it is what the test is for.
    unsafe { device.RemoveDevice() };
    assert!(gpu.health().check("the test").is_some(), "removed");
}

/// Draws one frame on `gpu`, waiting for the GPU to finish it.
fn draws(gpu: Arc<GpuContext>) -> Result<(), String> {
    let mut off = Offscreen::new(gpu, 2, 2)?;
    let frame = Image {
        width: 2,
        height: 2,
        rgba8: Arc::new(vec![200; 16]),
    };
    let (drawn, _) = off.present(&frame)?;
    let gpu = off.gpu().clone();
    gpu.queue()
        .timeline()
        .wait(drawn, &mut anaconda_d3d12::gpu::event::Event::new()?)
}

#[test]
fn a_removed_device_is_made_again_as_a_new_working_one_once_released() {
    let gpu = require_gpu!(warp());
    draws(gpu.clone()).unwrap();
    remove(&gpu);
    assert!(
        draws(gpu.clone()).is_err(),
        "a removed device draws nothing"
    );
    // Held elsewhere, the removed device would come back as the "new"
    // one: refused, with the reason.
    let held = gpu.clone();
    let e = GpuContext::remake(gpu).err().expect("refused while shared");
    assert!(e.contains("still shared"), "{e}");
    // Released everywhere: a new device, not removed, that draws.
    let again = Arc::new(GpuContext::remake(held).unwrap());
    assert!(
        again.health().check("the test").is_none(),
        "a working device"
    );
    draws(again.clone()).unwrap();
    assert!(again.health().check("the test").is_none());
}
