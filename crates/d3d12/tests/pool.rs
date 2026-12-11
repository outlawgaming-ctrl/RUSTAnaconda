//! The title's physical pool keyed by chunk on WARP
//! (docs/shader-draw-form.md §12.4 steps 67.10, 67.11, 67.15, 67.16): with
//! `ANACONDA_POOL_VRAM` on and the copy path off, every alias of a pool
//! page still opens its own heap, as before, and the counts name the one
//! chunk they share; with twins, the aliases share the chunk's twin.
//!
//! The tests twin chunks in plain VRAM filled by GPU copies through a
//! staging ring (step 67.15), whatever the device offers, so the path
//! never goes untested should WARP gain card memory the CPU writes; one
//! test runs the mapped path where the device has such memory. The bytes
//! are checked as the GPU reads them.
//!
//! The tests take turns at WARP ([`WARP_TURN`]), as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::replay::Unproven;
use anaconda_d3d12::gpu::tiles::read_back;
use anaconda_d3d12::gpu::title_memory::{TitleHeaps, Use};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_memory::list::Recording;
use anaconda_memory::pool::{PoolKept, PoolSeen, PoolView, Section, COLD_SAMPLES};
use anaconda_memory::GpuMemory;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualAlloc2, VirtualFree,
    VirtualProtect, MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
    PAGE_PROTECTION_FLAGS, PAGE_READWRITE, SEC_COMMIT,
};
use windows::Win32::System::Threading::GetCurrentProcess;

/// The console's physical page, and the host's allocation granule: 64 KiB.
const PAGE: usize = 1 << 16;
/// The pool page number the test's section starts at.
const FIRST_PAGE: u64 = 1;
/// The pages of one whole chunk.
const CHUNK: usize = 32;
/// A staging ring of one page, smaller than a chunk.
const SMALL_RING: u64 = PAGE as u64;

/// Held by each test while it uses WARP.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it ends
/// last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, Arc<GpuContext>), String> {
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Ok((
        turn,
        Arc::new(GpuContext::new(&Adapter::enumerate(
            AdapterKind::Warp,
            false,
        )?)?),
    ))
}

/// Heaps on `gpu` with the pool's twins on in plain VRAM filled by GPU
/// copies, a twin cap of `cap` bytes (0 for none), a staging ring of
/// `staging` bytes (0 for the default) and a replayer when `replay`. The
/// trim samples only when a test asks.
fn heaps(gpu: &Arc<GpuContext>, cap: u64, staging: u64, replay: bool) -> TitleHeaps {
    let mut heaps = TitleHeaps::new(gpu.device().clone())
        .with_twin_cap(cap)
        .with_pool_vram(true, None, true, Some(gpu.adapter().clone()))
        .without_pool_trim_thread();
    if staging != 0 {
        heaps = heaps.with_pool_staging_bytes(staging);
    }
    if replay {
        heaps = heaps
            .with_draw_replay(gpu.clone(), Box::new(Unproven))
            .unwrap();
    }
    heaps
}

/// A new unnamed section of `pages` pages; the test closes it.
fn section(pages: usize) -> HANDLE {
    // SAFETY: a new unnamed section, closed by the test.
    unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE | SEC_COMMIT,
            0,
            (pages * PAGE) as u32,
            PCWSTR::null(),
        )
    }
    .unwrap()
}

/// A fresh placeholder of `pages` pages.
fn placeholder(pages: usize) -> *mut c_void {
    // SAFETY: a fresh placeholder; the test releases it.
    let at = unsafe {
        VirtualAlloc2(
            None,
            None,
            pages * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS.0,
            None,
        )
    };
    assert!(!at.is_null());
    at
}

/// Maps the first `pages` pages of `section` over a new placeholder, as
/// the run maps physical pages.
fn view(section: HANDLE, pages: usize) -> *mut c_void {
    view_at(section, 0, pages)
}

/// Maps `pages` pages of `section` from its page `first` over a new
/// placeholder.
fn view_at(section: HANDLE, first: usize, pages: usize) -> *mut c_void {
    let at = placeholder(pages);
    // SAFETY: a placeholder and a section of at least `first + pages` pages.
    let view = unsafe {
        MapViewOfFile3(
            section,
            None,
            Some(at),
            (first * PAGE) as u64,
            pages * PAGE,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE.0,
            None,
        )
    };
    assert_eq!(view.Value, at);
    view.Value
}

/// Unmaps the views `ats` and frees their placeholders, then closes
/// `section`. Everything bound to them must be dropped first.
fn release(section: HANDLE, ats: &[*mut c_void]) {
    for &at in ats {
        // SAFETY: a view mapped by `view`, no longer used.
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS { Value: at },
                MEM_PRESERVE_PLACEHOLDER,
            )
        }
        .unwrap();
        // SAFETY: the placeholder left by the view, no longer used.
        unsafe { VirtualFree(at, 0, MEM_RELEASE) }.unwrap();
    }
    // SAFETY: the section made by `section`, its views unmapped.
    unsafe { CloseHandle(section) }.unwrap();
}

/// The pool's section of `pages` pages, told to `heaps`, and its views
/// at `ats`, each of every page, writable and GPU-visible.
fn keyed(heaps: &TitleHeaps, handle: HANDLE, pages: usize, ats: &[*mut c_void]) {
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: pages as u64,
        handle: handle.0 as usize,
    });
    for &at in ats {
        heaps
            .pool_view(PoolView {
                at: at as u64,
                len: (pages * PAGE) as u64,
                page: FIRST_PAGE,
                writable: true,
                gpu_visible: true,
            })
            .unwrap();
    }
}

/// The pool's counts now.
fn pool(heaps: &TitleHeaps) -> PoolSeen {
    heaps.counters().and_then(|c| c.pool).unwrap()
}

/// An execute of one empty list, which sends the copy job, then settled.
fn execute(heaps: &TitleHeaps) {
    heaps.execute(&[&Recording::default()]);
    heaps.settle();
}

/// The test pattern's byte at `at`.
fn pattern(at: usize) -> u8 {
    (at % 251) as u8
}

/// Writes `byte` at `at`.
fn write(at: *mut c_void, offset: usize, byte: u8) {
    // SAFETY: the tests write inside views they mapped.
    unsafe { (at as *mut u8).add(offset).write_volatile(byte) }
}

/// Reads the byte at `at`.
fn read(at: *mut c_void, offset: usize) -> u8 {
    // SAFETY: the tests read inside views they mapped.
    unsafe { (at as *const u8).add(offset).read_volatile() }
}

/// `bytes` of `twin` from `offset`, as the GPU reads them: after every
/// copy sent before.
fn gpu_bytes(gpu: &GpuContext, twin: &ID3D12Resource, offset: usize, bytes: usize) -> Vec<u8> {
    read_back(gpu, twin, offset as u64, bytes).unwrap()
}

#[test]
fn two_aliases_of_one_page_open_two_heaps_and_count_one_chunk() {
    let (_turn, gpu) = require_gpu!(warp());
    // Neither card memory nor the copy path: the views are keyed and
    // counted only, as with ANACONDA_POOL_TWIN_COPY=0.
    let heaps = TitleHeaps::new(gpu.device().clone()).with_pool_vram(true, None, false, None);
    let section = section(1);
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: 1,
        handle: section.0 as usize,
    });
    let (a, b) = (view(section, 1), view(section, 1));
    let alias = |at: *mut c_void| PoolView {
        at: at as u64,
        len: PAGE as u64,
        page: FIRST_PAGE,
        writable: true,
        gpu_visible: true,
    };
    // A view the GPU cannot see is nothing to it.
    let unseen = PoolView {
        gpu_visible: false,
        ..alias(a)
    };
    heaps.pool_view(unseen).unwrap();
    assert_eq!(heaps.find(a as u64), None);
    for at in [a, b] {
        heaps.pool_view(alias(at)).unwrap();
    }
    let (first, offset) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(offset, 0);
    let (second, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_ne!(first.as_raw(), second.as_raw(), "one heap for each alias");
    let pool = pool(&heaps);
    assert_eq!(pool.keyed, 2);
    assert_eq!((pool.used_chunks, pool.used_bytes), (1, PAGE as u64));
    assert_eq!(
        (pool.crossing, pool.no_section, pool.written_views),
        (0, 0, 0)
    );
    assert_eq!(pool.kept[PoolKept::Unavailable.index()], 1);
    assert_eq!(pool.twin_chunks, 0);
    drop((first, second, heaps));
    release(section, &[a, b]);
}

#[test]
fn the_pool_is_not_counted_while_off() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone());
    assert_eq!(heaps.counters().and_then(|c| c.pool), None);
}

#[test]
fn aliases_share_the_chunk_twin_until_a_write_keeps_it_in_ram() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, true);
    let section = section(1);
    let (a, b) = (view(section, 1), view(section, 1));
    write(a, 0, 1);
    keyed(&heaps, section, 1, &[a, b]);
    let (first, offset) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(offset, 0);
    let (second, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_eq!(first.as_raw(), second.as_raw(), "one twin for both aliases");
    assert_eq!(heaps.opened(), 0, "no heap over either alias");
    assert_eq!(gpu_bytes(&gpu, &first, 0, 1), [1], "fed");
    let seen = pool(&heaps);
    assert_eq!((seen.twin_chunks, seen.fed_bytes), (1, PAGE as u64));
    // Fed pages are read-only in every alias: a write faults once, is
    // made writable again, lands, and the next execute copies it in.
    write(b, 0, 2);
    assert_eq!(read(a, 0), 2);
    execute(&heaps);
    assert_eq!(gpu_bytes(&gpu, &first, 0, 1), [2], "copied at the execute");
    assert_eq!(pool(&heaps).copied_bytes, PAGE as u64);
    // A write by the GPU keeps the chunk in RAM: its own heap, writable.
    let (written, _) = heaps.used_at(a as u64, Use::Write).unwrap().unwrap();
    assert_ne!(written.as_raw(), first.as_raw());
    let seen = pool(&heaps);
    assert_eq!(seen.kept[PoolKept::GpuWritten.index()], 1);
    assert_eq!(seen.twin_chunks, 0);
    write(a, 0, 3);
    write(b, 0, 4);
    assert_eq!(read(a, 0), 4);
    drop((first, second, written, heaps));
    release(section, &[a, b]);
}

#[test]
fn a_quiet_twinned_page_is_trimmed_keeps_its_bytes_and_comes_back_on_use() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, true);
    let section = section(1);
    let (a, b) = (view(section, 1), view(section, 1));
    write(a, 0, 7);
    keyed(&heaps, section, 1, &[a, b]);
    let (twin, _) = heaps.use_at(a as u64).unwrap().unwrap();
    // After the feed's copy, which a page waiting for it is never trimmed
    // before.
    assert_eq!(gpu_bytes(&gpu, &twin, 0, 1), [7]);
    heaps.pool_trim_samples(COLD_SAMPLES - 1);
    assert_eq!(pool(&heaps).trimmed_bytes, 0, "not quiet long enough");
    heaps.pool_trim_samples(1);
    let seen = pool(&heaps);
    assert_eq!(seen.trimmed_bytes, PAGE as u64, "one page, both aliases");
    assert_eq!((seen.trim_refused, seen.trim_unlocked), (0, 0));
    // The twin is still what draws bind, and the page keeps its bytes.
    let (again, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_eq!(again.as_raw(), twin.as_raw());
    assert_eq!(read(b, 0), 7);
    heaps.pool_trim_samples(1);
    let seen = pool(&heaps);
    assert_eq!((seen.came_back, seen.trimmed_bytes), (1, 0));
    // A write after the trim faults once, lands, and marks the page.
    write(a, 0, 8);
    assert_eq!(read(b, 0), 8);
    // The count is published at a job or a trim sample.
    heaps.pool_trim_samples(1);
    assert!(pool(&heaps).faults >= 1);
    execute(&heaps);
    assert_eq!(gpu_bytes(&gpu, &twin, 0, 1), [8], "copied at the execute");
    drop((twin, again, heaps));
    release(section, &[a, b]);
}

#[test]
fn a_twin_holds_every_page_and_each_cpu_write_after_an_execute() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, true);
    let section = section(CHUNK);
    let (a, b) = (view(section, CHUNK), view(section, CHUNK));
    for at in 0..CHUNK * PAGE {
        write(a, at, pattern(at));
    }
    keyed(&heaps, section, CHUNK, &[a, b]);
    let (twin, _) = heaps.use_at(a as u64).unwrap().unwrap();
    let whole = gpu_bytes(&gpu, &twin, 0, CHUNK * PAGE);
    assert!(
        whole
            .iter()
            .enumerate()
            .all(|(at, &byte)| byte == pattern(at)),
        "every page fed"
    );
    // One fault each, through the other alias; copied at the execute.
    let written = [3 * PAGE + 5, 17 * PAGE + 9];
    for at in written {
        write(b, at, 0xa5);
    }
    execute(&heaps);
    for at in written {
        assert_eq!(gpu_bytes(&gpu, &twin, at, 1), [0xa5]);
    }
    let seen = pool(&heaps);
    assert_eq!(seen.copied_bytes, 2 * PAGE as u64, "the written pages only");
    assert_eq!(seen.faults, 2);
    drop((twin, heaps));
    release(section, &[a, b]);
}

#[test]
fn a_feed_larger_than_the_staging_ring_waits_and_lands() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, SMALL_RING, true);
    let section = section(CHUNK);
    let a = view(section, CHUNK);
    for at in 0..CHUNK * PAGE {
        write(a, at, pattern(at));
    }
    keyed(&heaps, section, CHUNK, &[a]);
    let (twin, _) = heaps.use_at(a as u64).unwrap().unwrap();
    let whole = gpu_bytes(&gpu, &twin, 0, CHUNK * PAGE);
    assert!(
        whole
            .iter()
            .enumerate()
            .all(|(at, &byte)| byte == pattern(at)),
        "every page lands"
    );
    assert!(pool(&heaps).staging_waits >= 1, "a chunk outgrows the ring");
    drop((twin, heaps));
    release(section, &[a]);
}

#[test]
fn a_job_copying_more_than_the_staging_ring_across_two_twins_lands() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, SMALL_RING, true);
    let pages = 2 * CHUNK;
    let section = section(pages);
    // Each chunk in views of its own, two aliases each, as a view that
    // crosses chunks keeps its RAM.
    let a = [view_at(section, 0, CHUNK), view_at(section, CHUNK, CHUNK)];
    let b = [view_at(section, 0, CHUNK), view_at(section, CHUNK, CHUNK)];
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: pages as u64,
        handle: section.0 as usize,
    });
    for (chunk, &at) in [0, 1, 0, 1].iter().zip(a.iter().chain(&b)) {
        heaps
            .pool_view(PoolView {
                at: at as u64,
                len: (CHUNK * PAGE) as u64,
                page: FIRST_PAGE + (chunk * CHUNK) as u64,
                writable: true,
                gpu_visible: true,
            })
            .unwrap();
    }
    let (first, offset) = heaps.use_at(a[0] as u64).unwrap().unwrap();
    assert_eq!(offset, 0);
    let (second, offset) = heaps.use_at(a[1] as u64).unwrap().unwrap();
    assert_eq!(offset, 0);
    assert_ne!(first.as_raw(), second.as_raw(), "one twin for each chunk");
    let waits = pool(&heaps).staging_waits;
    // Every page of both chunks written through the other alias: dirty,
    // so the job copies 2 chunks through a ring of one page.
    for (chunk, &at) in b.iter().enumerate() {
        for offset in 0..CHUNK * PAGE {
            write(at, offset, pattern(chunk * CHUNK * PAGE + offset + 1));
        }
    }
    execute(&heaps);
    for (twin, from) in [(&first, 0), (&second, CHUNK * PAGE)] {
        let bytes = gpu_bytes(&gpu, twin, 0, CHUNK * PAGE);
        assert!(
            bytes
                .iter()
                .enumerate()
                .all(|(at, &byte)| byte == pattern(from + at + 1)),
            "every page of the twin at {from:#x} copied by the job"
        );
    }
    let seen = pool(&heaps);
    assert_eq!(seen.copied_bytes, (pages * PAGE) as u64);
    assert!(seen.staging_waits > waits, "the job outgrows the ring");
    drop((first, second, heaps));
    let views: Vec<_> = a.iter().chain(&b).copied().collect();
    release(section, &views);
}

#[test]
fn a_twin_in_card_memory_the_cpu_writes_holds_each_cpu_write_after_an_execute() {
    let (_turn, gpu) = require_gpu!(warp());
    let card = gpu.card_memory(true);
    let Some(path) = card.path() else {
        eprintln!("skipped: the device makes no card memory the CPU writes: {card}");
        return;
    };
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_pool_vram(true, Some(path), true, Some(gpu.adapter().clone()))
        .with_draw_replay(gpu.clone(), Box::new(Unproven))
        .unwrap();
    let section = section(1);
    let (a, b) = (view(section, 1), view(section, 1));
    write(a, 0, 1);
    keyed(&heaps, section, 1, &[a, b]);
    let (twin, _) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(heaps.opened(), 0, "no heap over either alias");
    assert_eq!(gpu_bytes(&gpu, &twin, 0, 1), [1], "fed");
    write(b, 0, 2);
    execute(&heaps);
    assert_eq!(gpu_bytes(&gpu, &twin, 0, 1), [2], "copied at the execute");
    assert_eq!(pool(&heaps).staging_waits, 0, "no staging ring");
    drop((twin, heaps));
    release(section, &[a, b]);
}

#[test]
fn a_twin_over_the_cap_keeps_the_per_view_heap() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 1, 0, true);
    let section = section(1);
    let a = view(section, 1);
    keyed(&heaps, section, 1, &[a]);
    let (opened, _) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(heaps.opened(), 1, "its own heap");
    let seen = pool(&heaps);
    assert_eq!(seen.kept[PoolKept::Spilled.index()], 1);
    assert_eq!(seen.twin_chunks, 0);
    drop((opened, heaps));
    release(section, &[a]);
}

#[test]
fn the_copy_path_needs_the_replayer() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, false);
    let section = section(1);
    let a = view(section, 1);
    keyed(&heaps, section, 1, &[a]);
    let (opened, _) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(heaps.opened(), 1, "its own heap");
    let seen = pool(&heaps);
    assert_eq!(seen.kept[PoolKept::Unavailable.index()], 1);
    assert_eq!(seen.twin_chunks, 0);
    drop((opened, heaps));
    release(section, &[a]);
}

/// Sets the protection of the first `pages` pages at `at`.
fn protect(at: *mut c_void, pages: usize, protection: PAGE_PROTECTION_FLAGS) {
    let mut old = PAGE_PROTECTION_FLAGS::default();
    // SAFETY: a view the test mapped, of at least `pages` pages.
    unsafe { VirtualProtect(at, pages * PAGE, protection, &mut old) }.unwrap();
}

#[test]
fn a_page_no_twin_holds_is_trimmed_by_age_with_no_twin_and_keeps_its_bytes() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, true).with_pool_age_trim(true);
    let section = section(1);
    let (a, b) = (view(section, 1), view(section, 1));
    keyed(&heaps, section, 1, &[a, b]);
    // Written by the CPU, never used by the GPU: no twin, no heap.
    write(a, 0, 9);
    heaps.pool_trim_samples(COLD_SAMPLES - 1);
    assert_eq!(pool(&heaps).trimmed_bytes, 0, "not old enough");
    heaps.pool_trim_samples(1);
    let seen = pool(&heaps);
    assert_eq!(seen.twin_chunks, 0, "no twin anywhere");
    assert_eq!(seen.trimmed_bytes, PAGE as u64, "one page, both aliases");
    assert_eq!((seen.age.chunks, seen.age.out_pages), (1, 1));
    assert_eq!((seen.trim_refused, seen.trim_unlocked), (0, 0));
    assert_eq!(seen.age.aliases, 2);
    // Its bytes come back with it.
    assert_eq!(read(b, 0), 9);
    heaps.pool_trim_samples(1);
    let seen = pool(&heaps);
    assert_eq!((seen.age.came_back, seen.age.out_pages), (1, 0));
    drop(heaps);
    release(section, &[a, b]);
}

#[test]
fn with_the_age_trim_off_no_page_without_a_twin_is_trimmed() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 0, 0, true).with_pool_age_trim(false);
    let section = section(1);
    let a = view(section, 1);
    keyed(&heaps, section, 1, &[a]);
    write(a, 0, 1);
    heaps.pool_trim_samples(2 * COLD_SAMPLES);
    let seen = pool(&heaps);
    assert_eq!((seen.trimmed_bytes, seen.age.chunks), (0, 0));
    drop(heaps);
    release(section, &[a]);
}

#[test]
fn a_view_under_a_heap_a_gpu_use_opened_is_never_trimmed_by_age() {
    let (_turn, gpu) = require_gpu!(warp());
    // A cap of one byte: the chunk's twin is spilled, so the use opens a
    // heap over the view.
    let heaps = heaps(&gpu, 1, 0, true).with_pool_age_trim(true);
    let section = section(1);
    let a = view(section, 1);
    keyed(&heaps, section, 1, &[a]);
    let (opened, _) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(heaps.opened(), 1, "its own heap");
    heaps.pool_trim_samples(2 * COLD_SAMPLES);
    let seen = pool(&heaps);
    assert_eq!(seen.age.heaped_chunks, 1);
    assert_eq!((seen.age.chunks, seen.age.trimmed), (0, 0));
    assert_eq!((seen.trimmed_bytes, seen.trim_unlocked), (0, 0));
    drop((opened, heaps));
    release(section, &[a]);
}

#[test]
fn a_heap_that_failed_to_open_leaves_its_view_to_the_age_trim() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = heaps(&gpu, 1, 0, true).with_pool_age_trim(true);
    let section = section(1);
    let a = view(section, 1);
    keyed(&heaps, section, 1, &[a]);
    // An unreadable view: the device's open is refused by name.
    protect(a, 1, PAGE_NOACCESS);
    assert!(heaps.use_at(a as u64).is_err());
    protect(a, 1, PAGE_READWRITE);
    heaps.pool_trim_samples(1);
    let seen = pool(&heaps);
    assert_eq!(seen.age.heaped_chunks, 0, "the failed open told the watch");
    assert_eq!(seen.age.chunks, 1);
    drop(heaps);
    release(section, &[a]);
}
