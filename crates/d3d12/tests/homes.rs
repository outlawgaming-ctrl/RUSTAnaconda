//! Upload homes of title memory on WARP (docs/shader-draw-form.md §12.4
//! step 67.6): the probe, a home made with no system RAM and answered in
//! place by a use, the CPU's and the GPU's writes seen by the other, the
//! frees, a budget and a cap too small, a cap too small for a home's
//! padding where the device maps its heap off the 64 KiB grain, a draw's read with twins on, and
//! homes not available. WARP may or may not make GPU upload heaps (and
//! never has the vendor's CPU-visible video memory, step 67.14): a test
//! that needs card memory the CPU writes checks the fallback without it,
//! prints one `skipped:` line and passes. WARP is an integrated adapter, where the
//! host's policy homes nothing, so the tests turn homes on themselves.

#![cfg(windows)]

use anaconda_d3d12::card_memory::{CardMemory, CardPath};
use anaconda_d3d12::gpu::blit::uploaded;
use anaconda_d3d12::gpu::homes::{probe, probe_line};
use anaconda_d3d12::gpu::replay::Unproven;
use anaconda_d3d12::gpu::tiles::{read_back, run_once};
use anaconda_d3d12::gpu::title_memory::{TitleHeaps, Use};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Opening};
use anaconda_harness::require_gpu;
use anaconda_measure::memory::TITLE_HEAPS_OPENED;
use anaconda_memory::homes::{HomeKept, HOME_ALIGNMENT};
use anaconda_memory::list::Recording;
use anaconda_memory::GpuMemory;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A home's asked length: not a whole block, so rounding shows.
const ASKED: u64 = HOME_ALIGNMENT + 100;
/// A card budget no home fits (1 GiB is kept free).
const TINY_BUDGET: u64 = 1 << 20;
/// A card budget every home in these tests fits.
const ROOMY_BUDGET: u64 = 64 << 30;

/// Held by each test while it uses WARP, as in `title_memory.rs`.
static WARP_TURN: Mutex<()> = Mutex::new(());

fn warp() -> Result<(MutexGuard<'static, ()>, Arc<GpuContext>), String> {
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)?;
    Ok((turn, Arc::new(gpu)))
}

/// The card memory the CPU writes on `gpu`, the vendor's allowed.
fn card(gpu: &GpuContext) -> CardMemory {
    gpu.card_memory(true)
}

/// Heaps on `gpu` with homes on, made as the device can, judged against
/// `budget`.
fn heaps(gpu: &GpuContext, budget: u64) -> TitleHeaps {
    TitleHeaps::with_opening(gpu.device().clone(), Opening::FirstUse)
        .with_upload_homes(card(gpu).path(), Some(gpu.adapter().clone()))
        .with_home_budget(budget)
}

/// Whether `gpu` has card memory the CPU writes; else checks that a wanted
/// home falls back to system RAM, counted, and says the test is skipped.
fn upload_heaps(gpu: &GpuContext, test: &str) -> bool {
    let card = card(gpu);
    if card.path().is_some() {
        return true;
    }
    fallback(&heaps(gpu, ROOMY_BUDGET));
    eprintln!("skipped: {test}: no card memory the CPU writes: {card}");
    false
}

/// A wanted home is refused as not available, nothing is held, nothing
/// opened, and the refusal is counted with its rounded bytes.
fn fallback(heaps: &TitleHeaps) {
    assert_eq!(heaps.allocate(ASKED), Some(Err(HomeKept::NotAvailable)));
    assert_eq!(heaps.opened(), 0);
    let homes = heaps.counters().unwrap().homes.unwrap();
    assert_eq!(homes.homes, 0);
    assert_eq!(
        homes.kept[HomeKept::NotAvailable as usize],
        (1, 2 * HOME_ALIGNMENT)
    );
}

/// A home made by `heaps`, its address.
fn home(heaps: &TitleHeaps) -> u64 {
    heaps.allocate(ASKED).unwrap().unwrap()
}

/// The `len` bytes at `address` through the CPU.
fn cpu(address: u64, len: usize) -> Vec<u8> {
    // SAFETY: inside a home the test holds, mapped for its life.
    unsafe { std::slice::from_raw_parts(address as *const u8, len) }.to_vec()
}

#[test]
fn h1_the_probe_passes_or_says_why_and_never_panics() {
    let (_turn, gpu) = require_gpu!(warp());
    let card = card(&gpu);
    let found = probe(&gpu, &card);
    eprintln!("{}", probe_line(&found));
    if let CardMemory::None(why) = card {
        assert_eq!(found, Err(why));
    }
}

#[test]
fn h2_a_home_is_aligned_zeroed_rounded_and_used_in_place() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h2") {
        return;
    }
    let heaps = heaps(&gpu, ROOMY_BUDGET);
    let opened_before = TITLE_HEAPS_OPENED.holder();
    let at = home(&heaps);
    assert_eq!(at % HOME_ALIGNMENT, 0);
    assert!(heaps.homed(at) && heaps.homed(at + ASKED));
    assert!(
        !heaps.homed(at + 2 * HOME_ALIGNMENT),
        "past the rounded end"
    );
    assert_eq!(heaps.region(at), Some((at, 2 * HOME_ALIGNMENT)));
    // Where the device maps the heap off the grain, the home starts past
    // byte 0 of its buffer: each use is offset from there.
    let (buffer, offset) = heaps.use_at(at).unwrap().unwrap();
    assert_eq!(heaps.use_at(at + 5).unwrap().unwrap().1, offset + 5);
    // A heap padded for that holds one block more of card memory, counted;
    // its home may still land at byte 0 when the padded map is aligned.
    let homes = heaps.counters().unwrap().homes.unwrap();
    let padded = 3 * HOME_ALIGNMENT;
    assert!([2 * HOME_ALIGNMENT, padded].contains(&homes.home_bytes));
    assert!(
        offset == 0 || homes.home_bytes == padded,
        "off byte 0: padded"
    );
    assert_eq!(heaps.opened(), 0, "a home is not title RAM opened");
    assert_eq!(TITLE_HEAPS_OPENED.holder(), opened_before);
    let seen = read_back(&gpu, &buffer, offset, ASKED as usize).unwrap();
    assert!(seen.iter().all(|&b| b == 0), "zeroed");
    // SAFETY: inside the home.
    unsafe { ((at + 9) as *mut u8).write_volatile(0x5a) };
    assert_eq!(read_back(&gpu, &buffer, offset + 9, 1).unwrap(), [0x5a]);
    drop(buffer);
    assert!(heaps.release(at, 0, &mut || panic!("no host free for a home")));
}

#[test]
fn h3_a_gpu_write_is_what_the_cpu_reads() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h3") {
        return;
    }
    if card(&gpu).path() == Some(CardPath::VendorVidmem) {
        eprintln!(
            "skipped: h3: a home in the vendor's CPU-visible video memory takes no GPU write"
        );
        return;
    }
    let heaps = heaps(&gpu, ROOMY_BUDGET);
    let at = home(&heaps);
    let into = HOME_ALIGNMENT;
    let source = uploaded(gpu.device(), &[0x3c3c_3c3c; 4]).unwrap();
    let (buffer, offset) = heaps.used_at(at, Use::Write).unwrap().unwrap();
    // SAFETY: both buffers live past the wait.
    run_once(&gpu, |list| unsafe {
        list.CopyBufferRegion(&buffer, offset + into, &source, 0, 16)
    })
    .unwrap();
    assert_eq!(cpu(at + into, 16), [0x3c; 16]);
    drop(buffer);
    assert!(heaps.release(at, 0, &mut || false));
}

#[test]
fn h4_a_release_drops_the_home_and_a_decommit_zeroes_and_keeps_it() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h4") {
        return;
    }
    let heaps = heaps(&gpu, ROOMY_BUDGET);
    let at = home(&heaps);
    assert!(!heaps.release(at + 8, 0, &mut || true), "length 0 inside");
    // SAFETY: inside the home.
    unsafe { std::ptr::write_bytes(at as *mut u8, 0x77, 8192) };
    assert!(heaps.release(at + 4096, 1, &mut || panic!("no host free")));
    assert_eq!(cpu(at, 4096), vec![0x77; 4096], "the page before stays");
    assert_eq!(cpu(at + 4096, 4096), vec![0; 4096], "the page decommitted");
    assert!(heaps.homed(at), "kept");
    // A decommit of all of it keeps it too, every byte zeroed.
    // SAFETY: inside the home.
    unsafe { std::ptr::write_bytes(at as *mut u8, 0x77, 8192) };
    assert!(heaps.release(at, 2 * HOME_ALIGNMENT, &mut || panic!("no host free")));
    assert!(heaps.homed(at), "kept whole");
    assert_eq!(cpu(at, 8192), vec![0; 8192], "zeroed whole");
    let homes = heaps.counters().unwrap().homes.unwrap();
    assert_eq!((homes.homes, homes.decommits), (1, 2));
    assert!(heaps.release(at, 0, &mut || panic!("no host free")));
    assert!(heaps.find(at).is_none() && !heaps.homed(at));
    let homes = heaps.counters().unwrap().homes.unwrap();
    assert_eq!((homes.homes, homes.home_bytes, homes.decommits), (0, 0, 2));
    let again = home(&heaps);
    assert!(heaps.release(again, 0, &mut || false));
}

#[test]
fn h5_a_budget_or_cap_too_small_spills_and_holds_nothing() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h5") {
        return;
    }
    let tiny = heaps(&gpu, TINY_BUDGET);
    assert_eq!(tiny.allocate(ASKED), Some(Err(HomeKept::Spilled)));
    let capped = heaps(&gpu, ROOMY_BUDGET).with_twin_cap(HOME_ALIGNMENT);
    assert_eq!(capped.allocate(ASKED), Some(Err(HomeKept::Spilled)));
    for heaps in [tiny, capped] {
        let homes = heaps.counters().unwrap().homes.unwrap();
        assert_eq!(homes.homes, 0);
        assert_eq!(
            homes.kept[HomeKept::Spilled as usize],
            (1, 2 * HOME_ALIGNMENT)
        );
    }
}

#[test]
fn h5b_a_cap_that_holds_the_home_but_not_its_padding_spills() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h5b") {
        return;
    }
    let rounded = 2 * HOME_ALIGNMENT;
    let capped = heaps(&gpu, ROOMY_BUDGET).with_twin_cap(rounded);
    let homes = || capped.counters().unwrap().homes.unwrap();
    match capped.allocate(ASKED) {
        // Mapped on the grain: the home is its buffer's byte 0, unpadded.
        Some(Ok(at)) => {
            assert_eq!(capped.use_at(at).unwrap().unwrap().1, 0);
            assert_eq!((homes().homes, homes().home_bytes), (1, rounded));
            assert!(capped.release(at, 0, &mut || false));
            eprintln!("skipped: h5b: the device maps upload heaps on the grain");
        }
        // Off the grain: the padded heap is past the cap, so it is dropped.
        Some(Err(HomeKept::Spilled)) => {
            assert_eq!((homes().homes, homes().home_bytes), (0, 0));
            assert_eq!(homes().kept[HomeKept::Spilled as usize], (1, rounded));
            assert_eq!(capped.opened(), 0);
            // Once a map skewed, each home is made padded at once.
            let roomy = heaps(&gpu, ROOMY_BUDGET);
            let homes = [home(&roomy), home(&roomy)];
            for at in homes {
                assert_eq!(at % HOME_ALIGNMENT, 0);
                assert_eq!(roomy.region(at), Some((at, rounded)));
            }
            let seen = roomy.counters().unwrap().homes.unwrap();
            assert_eq!(
                (seen.homes, seen.home_bytes),
                (2, 2 * (rounded + HOME_ALIGNMENT))
            );
            for at in homes {
                assert!(roomy.release(at, 0, &mut || false));
            }
        }
        other => panic!("neither a home nor spilled: {other:?}"),
    }
}

#[test]
fn h6_with_twins_on_a_draw_reads_the_home_and_no_twin_is_made() {
    let (_turn, gpu) = require_gpu!(warp());
    if !upload_heaps(&gpu, "h6") {
        return;
    }
    let heaps = heaps(&gpu, ROOMY_BUDGET)
        .with_vram_twins(true)
        .with_twin_budget(ROOMY_BUDGET)
        .with_draw_replay(gpu.clone(), Box::new(Unproven))
        .unwrap();
    let at = home(&heaps);
    let (buffer, _) = heaps.used_at(at, Use::Read).unwrap().unwrap();
    let executed = heaps.execute(&[&Recording::default()]);
    heaps.settle();
    assert_eq!(executed.twins_spilled + executed.twins_not_watched, 0);
    let (again, _) = heaps.used_at(at, Use::Read).unwrap().unwrap();
    assert_eq!(again, buffer, "the home's buffer, not a twin");
    let twins = heaps.counters().unwrap().twins.unwrap();
    assert_eq!(twins.made, 0);
    drop((buffer, again));
    assert!(heaps.release(at, 0, &mut || false));
}

#[test]
fn h7_homes_not_available_fall_back_on_any_device() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::with_opening(gpu.device().clone(), Opening::FirstUse)
        .with_upload_homes(None, Some(gpu.adapter().clone()));
    fallback(&heaps);
    // Homes off: nothing is asked of the GPU at all.
    let off = TitleHeaps::with_opening(gpu.device().clone(), Opening::FirstUse);
    assert_eq!(off.allocate(ASKED), None);
    assert!(off.counters().unwrap().homes.is_none());
}
