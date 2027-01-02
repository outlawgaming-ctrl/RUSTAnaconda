//! Tile mappings of the queue's page pool (docs/design.md §2.1, §2.5;
//! stage 67.3): the gate of stage 67.3. The probe checks, in each home the
//! pool may live in (opened in place, a default heap, a GPU upload heap),
//! every property the mapping path needs; these tests run it on WARP, on
//! WARP with the debug layer, and on this machine's card, and check what
//! the probe does not: an unmap's place among submitted lists, and the
//! refusals made before anything is sent.
//!
//! A home the device does not have, or a mapping it refuses, is said and
//! passes: the host then keeps the step 60b path. A home whose attempt
//! removes the device is said too, as not usable (the host keeps the step
//! 60b path there); each home runs on a device of its own, so a removal
//! cannot spoil the others' findings. A mapping the device takes but gets
//! wrong fails the test, on purpose: that is what the gate is for.
//!
//! The hardware and debug-layer runs are ignored by default:
//! `cargo test -p anaconda-d3d12 --test tiles -- --include-ignored`.
//!
//! The tests take turns at WARP, as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::aliasing;
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::tiles::{
    mapped_bytes, pattern_tile, probe, probe_line, probe_on_own_device, readback_buffer, record,
    reserved_buffer, tier_2, update_tiles, Found, Home, HostPages, Recorded, TileRun, TILE_BYTES,
};
use anaconda_d3d12::gpu::title_memory::TitleMemory;
use anaconda_d3d12::options::DEBUG_SWITCH;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_gpu, switches_for_tests};
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource, D3D12_RESOURCE_FLAG_NONE};

/// One tile, as a length.
const TILE: usize = TILE_BYTES as usize;
/// The synthetic bytes of the test's pool page.
const SEED: u8 = 0x2e;

/// Held by each test while it uses WARP. A static, since libtest gives its
/// tests nothing else to share.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at the GPU and an adapter of `kind`, with the debug layer when
/// `debug`. Bind the turn first, so that it ends last, after everything
/// made on the adapter's devices is released.
fn adapter(kind: AdapterKind, debug: bool) -> Result<(MutexGuard<'static, ()>, Adapter), String> {
    // A test that panicked in its turn poisons the lock; WARP is unharmed.
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Ok((turn, Adapter::enumerate(kind, debug)?))
}

/// A turn at the GPU and a context on a WARP adapter, as [`adapter`].
fn warp() -> Result<(MutexGuard<'static, ()>, GpuContext), String> {
    let (turn, adapter) = adapter(AdapterKind::Warp, false)?;
    Ok((turn, GpuContext::new(&adapter)?))
}

/// Runs the probe, each home on a device of its own, prints its line and
/// the homes not usable for a removal, and fails on a home it found wrong.
fn gate(adapter: &Adapter) {
    let found = probe(adapter);
    eprintln!("{}", probe_line(&found));
    let removes: Vec<_> = found
        .iter()
        .filter(|(_, found)| matches!(found, Found::RemovesDevice(_)))
        .map(|(home, _)| home.name())
        .collect();
    if !removes.is_empty() {
        eprintln!("not usable, the device removed: {removes:?}");
    }
    let wrong: Vec<_> = found
        .iter()
        .filter(|(_, found)| matches!(found, Found::Wrong(_)))
        .collect();
    assert!(wrong.is_empty(), "the gate failed: {wrong:?}");
}

/// What this proves: on WARP, each home either has every property the
/// queue's tile mappings need or is not there.
#[test]
fn the_probe_finds_every_property_or_no_home_on_warp() {
    let (_turn, adapter) = require_gpu!(adapter(AdapterKind::Warp, false));
    gate(&adapter);
}

/// The same with the debug layer on, which also fails a home whose lists
/// it reports an error for (aliasing, states, tile ranges).
#[test]
#[ignore = "debug layer: needs the Graphics Tools; run with --include-ignored"]
fn the_probe_finds_every_property_or_no_home_on_warp_with_the_debug_layer() {
    let (_turn, adapter) = require_gpu!(adapter(AdapterKind::Warp, true));
    gate(&adapter);
}

/// The gate of stage 67.3 on this machine's card, with the debug layer
/// when `ANACONDA_D3D12_DEBUG=1`.
#[test]
#[ignore = "hardware: the gate of stage 67.3 on this machine's card"]
fn the_probe_finds_every_property_or_no_home_on_this_machines_card() {
    let debug = switches_for_tests().flag(DEBUG_SWITCH);
    let (_turn, adapter) = require_gpu!(adapter(AdapterKind::Hardware, debug));
    gate(&adapter);
}

/// Tile `tile` of `reserved` copied into a new readback buffer by a closed
/// list; the list's allocator and the readback live in the result.
fn copy_out(gpu: &GpuContext, reserved: &ID3D12Resource, tile: u64) -> (Recorded, ID3D12Resource) {
    let readback = readback_buffer(gpu, TILE).unwrap();
    // SAFETY: both buffers live until the list has run.
    let recorded = record(gpu, |list| unsafe {
        list.ResourceBarrier(&[aliasing(None, Some(reserved))]);
        list.CopyBufferRegion(&readback, 0, reserved, tile * TILE_BYTES, TILE_BYTES);
    })
    .unwrap();
    (recorded, readback)
}

/// What this proves: an unmap sent between two submitted lists takes
/// effect between them, in queue order, with no wait for the first list.
#[test]
fn an_unmap_between_two_lists_keeps_its_place_in_the_queue() {
    let (_turn, adapter) = require_gpu!(adapter(AdapterKind::Warp, false));
    // On a device of the probe's own, released before the test's is made.
    let Found::Works(flags) = probe_on_own_device(&adapter, Home::InPlace) else {
        eprintln!("tile mappings in place: not used on this device; nothing to check");
        return;
    };
    let gpu = GpuContext::new(&adapter).unwrap();
    let mut host = HostPages::new(1).unwrap();
    host.bytes().copy_from_slice(&pattern_tile(SEED));
    // SAFETY: the view is a whole allocation, committed whole, and
    // outlives the heap (declared after it, so dropped first).
    let pool = unsafe { TitleMemory::open(gpu.device(), host.at()) }.unwrap();
    let reserved = reserved_buffer(gpu.device(), TILE_BYTES, flags).unwrap();
    let onto = TileRun {
        tile: 0,
        count: 1,
        heap_tile: Some(0),
    };
    let null = TileRun {
        heap_tile: None,
        ..onto
    };
    update_tiles(gpu.queue(), &reserved, Some(pool.heap()), vec![onto]).unwrap();
    let (first, before) = copy_out(&gpu, &reserved, 0);
    let (second, after) = copy_out(&gpu, &reserved, 0);
    gpu.queue().submit(vec![first.list.clone()]).unwrap();
    update_tiles(gpu.queue(), &reserved, None, vec![null]).unwrap();
    let ran = gpu.queue().submit(vec![second.list.clone()]).unwrap().value;
    gpu.queue()
        .timeline()
        .wait(ran, &mut Event::new().unwrap())
        .unwrap();
    assert!(
        mapped_bytes(&before, TILE).unwrap() == pattern_tile(SEED),
        "the first list did not read the page"
    );
    assert!(
        mapped_bytes(&after, TILE).unwrap().iter().all(|&b| b == 0),
        "the second list did not read the null tile"
    );
}

/// What this proves: runs that do not fit the resource or the heap are
/// refused before anything is sent to the queue.
#[test]
fn update_tiles_refuses_runs_that_do_not_fit_before_sending_anything() {
    let (_turn, gpu) = require_gpu!(warp());
    if let Err(why) = tier_2(gpu.device()) {
        eprintln!("tile mappings: not used on this device ({why}); nothing to check");
        return;
    }
    let reserved = reserved_buffer(gpu.device(), TILE_BYTES, D3D12_RESOURCE_FLAG_NONE).unwrap();
    let past = TileRun {
        tile: 1,
        count: 1,
        heap_tile: None,
    };
    let onto_none = TileRun {
        tile: 0,
        count: 1,
        heap_tile: Some(0),
    };
    let sent = gpu.queue().timeline().sent();
    for runs in [vec![], vec![past], vec![onto_none]] {
        assert!(update_tiles(gpu.queue(), &reserved, None, runs).is_err());
    }
    assert_eq!(gpu.queue().timeline().sent(), sent, "nothing was sent");
}
