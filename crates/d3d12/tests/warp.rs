//! The D3D12 path end to end on WARP, the software adapter, so runners with
//! no GPU run it headless: a device, an offscreen target (no swapchain, no
//! window), a known frame uploaded through the ring and drawn letterboxed,
//! then read back here, in the test only (the presenter never reads back),
//! and compared pixel by pixel.
//!
//! The tests take turns at WARP ([`WARP_TURN`]): libtest runs them on
//! parallel threads, D3D12 gives every context on an adapter the same
//! device, and WARP's shader compiler, which runs while a queue executes
//! its first draw with a pipeline, crashes (an access violation inside
//! `d3d10warp`) when two queues of one device compile at once.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{buffer_desc, committed, transition, FRAME_FORMAT};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Offscreen};
use anaconda_harness::require_gpu;
use anaconda_window::blit::{blit, Image};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_HEAP_TYPE_READBACK, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
};

/// Bytes per RGBA8 pixel.
const PIXEL: usize = 4;

/// Most a bilinear channel may differ from the CPU blit's: both weigh in
/// 256ths, rounded differently.
const BILINEAR_TOLERANCE: u8 = 2;

/// Held by each test while it uses WARP (see the file's docs). A static,
/// since libtest gives its tests nothing else to share; the device it
/// guards is the process's own.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it
/// ends last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, Arc<GpuContext>), String> {
    // A test that panicked in its turn poisons the lock; WARP is unharmed.
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let adapter = Adapter::enumerate(AdapterKind::Warp, false)?;
    assert_eq!(adapter.kind(), AdapterKind::Warp);
    let gpu = GpuContext::new(&adapter)?;
    Ok((turn, Arc::new(gpu)))
}

fn image(width: u32, height: u32, rgba: Vec<u8>) -> Image {
    Image {
        width,
        height,
        rgba8: Arc::new(rgba),
    }
}

/// The target's pixels as 0RGB, once the GPU reaches `drawn`: copied into
/// a readback buffer and mapped. Test only.
fn read_back(off: &Offscreen, drawn: u64) -> Vec<u32> {
    let gpu = off.gpu();
    let device = gpu.device();
    let (width, height) = off.size();
    let desc = unsafe { off.texture().GetDesc() };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        )
    };
    let buffer = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(total),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(off.texture()) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    unsafe {
        list.ResourceBarrier(&[transition(
            off.texture(),
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.ResourceBarrier(&[transition(
            off.texture(),
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_PRESENT,
        )]);
        list.Close().unwrap();
    }
    let mut done = Event::new().unwrap();
    let timeline = gpu.queue().timeline();
    timeline.wait(drawn, &mut done).unwrap();
    let read = gpu
        .queue()
        .submit(vec![list.cast().unwrap()])
        .unwrap()
        .value;
    timeline.wait(read, &mut done).unwrap();
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: total as usize,
    };
    unsafe { buffer.Map(0, Some(&all), Some(&mut mapped)) }.unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(mapped as *const u8, total as usize) };
    let pitch = footprint.Footprint.RowPitch as usize;
    let mut out = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height as usize {
        let row = &bytes[y * pitch..][..width as usize * PIXEL];
        out.extend(
            row.chunks_exact(PIXEL)
                .map(|p| u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])),
        );
    }
    unsafe { buffer.Unmap(0, None) };
    out
}

/// Largest channel difference between two 0RGB pixels.
fn channel_gap(a: u32, b: u32) -> u8 {
    (0..3)
        .map(|k| {
            let (x, y) = ((a >> (8 * k)) as u8, (b >> (8 * k)) as u8);
            x.abs_diff(y)
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn a_frame_at_its_own_size_is_copied_exactly_between_black_bars() {
    let (_turn, gpu) = require_gpu!(warp());
    assert_eq!(FRAME_FORMAT.0, 28, "RGBA8 UNORM, not sRGB");
    // 4x2 into 4x4: a black row above and below.
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    let px: Vec<u32> = (0..8u32).map(|i| 0x10_2030 * (i + 1)).collect();
    let rgba: Vec<u8> = px
        .iter()
        .flat_map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8, 255])
        .collect();
    let (drawn, placed) = off.present(&image(4, 2, rgba)).unwrap();
    assert!(placed.is_some());
    let got = read_back(&off, drawn);
    let mut want = vec![0; 4];
    want.extend(px.iter().map(|p| p & 0xFF_FFFF));
    want.extend([0; 4]);
    assert_eq!(got, want);
}

#[test]
fn a_scaled_frame_matches_the_cpu_blit() {
    let (_turn, gpu) = require_gpu!(warp());
    // 2x1, red then blue, into 4x4, as the CPU blit's own test.
    let frame = image(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255]);
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    let (drawn, _) = off.present(&frame).unwrap();
    let got = read_back(&off, drawn);
    let mut want = vec![0; 16];
    blit(&frame, &mut want, 4, 4);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            channel_gap(g, w) <= BILINEAR_TOLERANCE,
            "pixel {i}: GPU {g:06x}, CPU {w:06x}"
        );
    }
    // The bars are exactly black.
    assert!(
        got[..4].iter().chain(&got[12..]).all(|&p| p == 0),
        "{got:06x?}"
    );
}

#[test]
fn the_upload_ring_is_reused_and_grown_across_frames_and_sizes() {
    let (_turn, gpu) = require_gpu!(warp());
    let mut off = Offscreen::new(gpu, 8, 8).unwrap();
    // More frames than the ring holds, then a frame larger than the first
    // but smaller than the ring (made again all the same), then one larger
    // than the ring, then a smaller one: each shows only its own colour.
    let sizes = [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (3, 3),
        (3, 3),
        (8, 8),
        (4, 4),
    ];
    for (n, &(w, h)) in sizes.iter().enumerate() {
        let shade = 25 * (n as u8 + 1);
        let rgba = [shade, 255 - shade, 7, 255].repeat((w * h) as usize);
        let (drawn, placed) = off.present(&image(w, h, rgba)).unwrap();
        assert_eq!(placed.map(|p| (p.width, p.height)), Some((8, 8)));
        let got = read_back(&off, drawn);
        let want = u32::from(shade) << 16 | u32::from(255 - shade) << 8 | 7;
        assert!(got.iter().all(|&p| p == want), "frame {n}: {got:06x?}");
    }
}

#[test]
fn a_frame_without_pixels_leaves_only_the_bars() {
    let (_turn, gpu) = require_gpu!(warp());
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    // Claims 4x4 but holds one pixel: never drawn.
    let (drawn, placed) = off.present(&image(4, 4, vec![255; 4])).unwrap();
    assert_eq!(placed, None);
    assert!(read_back(&off, drawn).iter().all(|&p| p == 0));
}

#[test]
fn a_fence_value_never_sent_is_refused_not_waited_for() {
    let (_turn, gpu) = require_gpu!(warp());
    let timeline = gpu.queue().timeline();
    let mut event = Event::new().unwrap();
    let past = timeline.sent() + 1;
    let e = timeline.wait(past, &mut event).unwrap_err();
    assert!(e.contains("never come"), "{e}");
    // An empty submission still signals, and is waited for.
    let value = gpu.queue().submit(Vec::new()).unwrap().value;
    timeline.wait(value, &mut event).unwrap();
    assert!(timeline.completed() >= value);
    assert!(gpu.health().check("the test").is_none());
}
