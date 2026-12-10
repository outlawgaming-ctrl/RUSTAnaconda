//! Card-memory twins of title memory that only draws read, on WARP
//! (docs/shader-draw-form.md §12.4 step 67.5): the probe, a twin made at
//! the execute after a draw's read and bound in place of the in-place
//! buffer, the CPU's writes copied in at each execute and nothing when
//! none, and the regions that keep the in-place path: one a dispatch
//! writes, one the OS does not watch, one over the budget, and every one
//! once the title opens a file overlapped or unbuffered. A free lets the
//! twin go. WARP is an integrated adapter, where the host makes no twin;
//! the tests turn them on themselves. A device that refuses a heap over
//! write-watched memory skips them, with a line that says so.

#![cfg(windows)]

use anaconda_d3d12::gpu::replay::Unproven;
use anaconda_d3d12::gpu::tiles::read_back;
use anaconda_d3d12::gpu::title_memory::{TitleHeaps, Use};
use anaconda_d3d12::gpu::twins::{probe, probe_line};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Opening};
use anaconda_harness::require_gpu;
use anaconda_memory::list::replay::Executed;
use anaconda_memory::list::Recording;
use anaconda_memory::GpuMemory;
use anaconda_watch::MEM_WRITE_WATCH;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    VIRTUAL_ALLOCATION_TYPE,
};

/// The title region's size.
const BYTES: usize = 1 << 20;
/// A host page.
const PAGE: usize = 4096;

/// Held by each test while it uses WARP, as in `title_memory.rs`.
static WARP_TURN: Mutex<()> = Mutex::new(());

fn warp() -> Result<(MutexGuard<'static, ()>, Arc<GpuContext>), String> {
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)?;
    Ok((turn, Arc::new(gpu)))
}

/// A fresh region of [`BYTES`], write-watched when `watched`, holding the
/// test pattern.
fn region(watched: bool) -> *mut u8 {
    let flag = if watched { MEM_WRITE_WATCH } else { 0 };
    // SAFETY: a fresh allocation; each test frees it.
    let at = unsafe {
        VirtualAlloc(
            None,
            BYTES,
            MEM_RESERVE | MEM_COMMIT | VIRTUAL_ALLOCATION_TYPE(flag),
            PAGE_READWRITE,
        )
    };
    assert!(!at.is_null());
    let at = at.cast::<u8>();
    for i in 0..BYTES {
        // SAFETY: inside the region.
        unsafe { at.add(i).write(pattern(i)) };
    }
    at
}

fn pattern(i: usize) -> u8 {
    (i % 253) as u8
}

/// Heaps on `gpu` with twins on and a replayer, judged against `budget`.
fn heaps(gpu: &Arc<GpuContext>, budget: u64) -> TitleHeaps {
    TitleHeaps::with_opening(gpu.device().clone(), Opening::FirstUse)
        .with_vram_twins(true)
        .with_twin_budget(budget)
        .with_draw_replay(gpu.clone(), Box::new(Unproven))
        .unwrap()
}

/// Why the probe may fail on a working build: the device or the OS
/// refuses the memory. Any other failure is a bug in the twins.
const REFUSALS: [&str; 2] = [
    "no heap opens over write-watched memory",
    "the OS gives no write-watched memory",
];

/// Whether the probe passed on `gpu`, else a skip line saying why.
fn probed(gpu: &GpuContext) -> bool {
    let found = probe(gpu);
    if let Err(why) = &found {
        eprintln!("skipped: {}", probe_line(&found));
        assert!(REFUSALS.iter().any(|r| why.starts_with(r)), "{why}");
    }
    found.is_ok()
}

/// An execute of one list with nothing in it, which sends the copy job
/// as any list does, then settled, so the job's counts are in.
fn execute(heaps: &TitleHeaps) -> Executed {
    let executed = heaps.execute(&[&Recording::default()]);
    heaps.settle();
    executed
}

/// Frees a region made by [`region`]. Every buffer a use answered must be
/// dropped first: a buffer placed over the region holds its heap open, and
/// the OS refuses to release pages a heap is open over (`E_INVALIDARG`).
fn free(at: *mut u8) {
    // SAFETY: an allocation made by `region`; no heap is open over it.
    unsafe { VirtualFree(at.cast::<c_void>(), 0, MEM_RELEASE) }.unwrap();
}

#[test]
fn the_probe_passes_or_says_why() {
    let (_turn, gpu) = require_gpu!(warp());
    let found = probe(&gpu);
    eprintln!("{}", probe_line(&found));
    if let Err(why) = &found {
        assert!(REFUSALS.iter().any(|r| why.starts_with(r)), "{why}");
    }
}

#[test]
fn a_drawn_region_gets_a_twin_and_the_cpu_writes_reach_it() {
    let (_turn, gpu) = require_gpu!(warp());
    if !probed(&gpu) {
        return;
    }
    let at = region(true);
    let base = at as u64;
    let heaps = heaps(&gpu, u64::MAX);
    assert!(heaps.watches_writes());
    heaps.commit(base, BYTES as u64).unwrap();
    let (in_place, offset) = heaps.use_at(base + 16).unwrap().unwrap();
    assert_eq!(offset, 16);
    execute(&heaps);
    let (twin, _) = heaps.use_at(base).unwrap().unwrap();
    assert_ne!(twin, in_place, "the twin is bound after the execute");
    assert_eq!(
        read_back(&gpu, &twin, 0, 64).unwrap(),
        (0..64).map(pattern).collect::<Vec<_>>()
    );
    let first = heaps.counters().unwrap().twins.unwrap();
    assert_eq!((first.twins, first.twin_bytes), (1, BYTES as u64));
    assert_eq!(first.whole_copies, 1);

    for page in [3, 7] {
        // SAFETY: inside the region.
        unsafe { at.add(page * PAGE).write(0xee) };
    }
    execute(&heaps);
    for page in [3, 7] {
        let got = read_back(&gpu, &twin, (page * PAGE) as u64, 1).unwrap();
        assert_eq!(got, [0xee], "page {page}");
    }
    let written = heaps.counters().unwrap().twins.unwrap();
    assert_eq!(written.pages, 2);
    // Pages 3 and 7 are within 64 KiB of each other: one copy of 3 to 7.
    assert_eq!(written.copied_bytes - first.copied_bytes, 5 * PAGE as u64);
    assert_eq!(written.copies - first.copies, 1);

    heaps.execute(&[]);
    let no_list = heaps.counters().unwrap().twins.unwrap();
    assert_eq!(no_list, written, "an execute with no list sends no job");

    execute(&heaps);
    let quiet = heaps.counters().unwrap().twins.unwrap();
    assert_eq!(quiet.copied_bytes, written.copied_bytes, "nothing written");

    // SAFETY: inside the region.
    unsafe { at.add(9 * PAGE).write(0x11) };
    execute(&heaps);
    assert_eq!(
        read_back(&gpu, &twin, (9 * PAGE) as u64, 1).unwrap(),
        [0x11]
    );

    drop(in_place);
    assert!(heaps.release(base, 0, &mut || {
        free(at);
        true
    }));
    assert_eq!(heaps.counters().unwrap().twins.unwrap().twins, 0, "freed");
}

#[test]
fn a_dispatch_s_write_keeps_the_region_in_ram() {
    let (_turn, gpu) = require_gpu!(warp());
    if !probed(&gpu) {
        return;
    }
    let at = region(true);
    let base = at as u64;
    let heaps = heaps(&gpu, u64::MAX);
    heaps.commit(base, BYTES as u64).unwrap();
    let (in_place, _) = heaps.use_at(base).unwrap().unwrap();
    execute(&heaps);
    let (written, _) = heaps.used_at(base, Use::Write).unwrap().unwrap();
    assert_eq!(written, in_place, "a write uses the title's pages");
    let executed = execute(&heaps);
    assert_eq!(executed.twins_gpu_written, 1);
    let (read, _) = heaps.use_at(base).unwrap().unwrap();
    assert_eq!(read, in_place, "in place for good");
    let seen = heaps.counters().unwrap().twins.unwrap();
    assert_eq!((seen.twins, seen.twin_bytes), (0, 0));
    assert_eq!(execute(&heaps).twins_gpu_written, 0, "counted once");
    drop((in_place, written, read));
    drop(heaps);
    free(at);
}

#[test]
fn an_unwatched_region_and_one_over_the_budget_keep_the_in_place_path() {
    let (_turn, gpu) = require_gpu!(warp());
    if !probed(&gpu) {
        return;
    }
    for (watched, budget) in [(false, u64::MAX), (true, 0)] {
        let at = region(watched);
        let base = at as u64;
        let heaps = heaps(&gpu, budget);
        heaps.commit(base, BYTES as u64).unwrap();
        let (in_place, _) = heaps.use_at(base).unwrap().unwrap();
        let executed = execute(&heaps);
        assert_eq!(
            (executed.twins_not_watched, executed.twins_spilled),
            if watched { (0, 1) } else { (1, 0) }
        );
        let (again, _) = heaps.use_at(base).unwrap().unwrap();
        assert_eq!(again, in_place);
        drop((in_place, again));
        drop(heaps);
        free(at);
    }
}

#[test]
fn a_commit_into_an_open_region_lets_its_twin_go_and_the_next_is_copied_whole() {
    let (_turn, gpu) = require_gpu!(warp());
    if !probed(&gpu) {
        return;
    }
    let at = region(true);
    let base = at as u64;
    let heaps = heaps(&gpu, u64::MAX);
    heaps.commit(base, BYTES as u64).unwrap();
    heaps.use_at(base).unwrap().unwrap();
    execute(&heaps);
    // A commit inside the open allocation closes it.
    heaps.commit(base + PAGE as u64, PAGE as u64).unwrap();
    assert_eq!(heaps.counters().unwrap().twins.unwrap().twins, 0);
    heaps.use_at(base).unwrap().unwrap();
    execute(&heaps);
    let seen = heaps.counters().unwrap().twins.unwrap();
    assert_eq!((seen.twins, seen.made, seen.whole_copies), (1, 2, 2));
    drop(heaps);
    free(at);
}

#[test]
fn a_file_opened_for_unseen_reads_lets_every_twin_go_for_the_run() {
    let (_turn, gpu) = require_gpu!(warp());
    if !probed(&gpu) {
        return;
    }
    let (first, second) = (region(true), region(true));
    let heaps = heaps(&gpu, u64::MAX);
    heaps.commit(first as u64, BYTES as u64).unwrap();
    heaps.commit(second as u64, BYTES as u64).unwrap();
    let (in_place, _) = heaps.use_at(first as u64).unwrap().unwrap();
    execute(&heaps);
    assert_ne!(heaps.use_at(first as u64).unwrap().unwrap().0, in_place);
    heaps.reads_unseen();
    heaps.reads_unseen();
    assert_eq!(heaps.counters().unwrap().twins.unwrap().twins, 0);
    assert_eq!(heaps.use_at(first as u64).unwrap().unwrap().0, in_place);
    let (second_in_place, _) = heaps.use_at(second as u64).unwrap().unwrap();
    assert_eq!(
        execute(&heaps).twins_unseen_reads,
        2,
        "the twin and the read"
    );
    assert_eq!(
        heaps.use_at(second as u64).unwrap().unwrap().0,
        second_in_place
    );
    assert_eq!(execute(&heaps).twins_unseen_reads, 0, "counted once");
    drop((in_place, second_in_place));
    drop(heaps);
    free(first);
    free(second);
}
