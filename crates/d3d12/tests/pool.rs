//! The title's physical pool keyed by chunk on WARP
//! (docs/shader-draw-form.md §12.4 steps 67.10, 67.11): with
//! `ANACONDA_POOL_VRAM` on and no GPU upload heaps, every alias of a pool
//! page still opens its own heap, as before, and the counts name the one
//! chunk they share; with them, the aliases share the chunk's twin.
//!
//! The tests take turns at WARP ([`WARP_TURN`]), as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::title_memory::{TitleHeaps, Use};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_memory::pool::{PoolKept, PoolView, Section, COLD_SAMPLES};
use anaconda_memory::GpuMemory;
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualAlloc2, VirtualFree,
    MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
};
use windows::Win32::System::Threading::GetCurrentProcess;

/// The console's physical page, and the host's allocation granule: 64 KiB.
const PAGE: usize = 1 << 16;
/// The pool page number the test's section starts at.
const FIRST_PAGE: u64 = 1;

/// Held by each test while it uses WARP.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it ends
/// last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, GpuContext), String> {
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Ok((
        turn,
        GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)?,
    ))
}

/// A fresh one-page placeholder.
fn placeholder() -> *mut c_void {
    // SAFETY: a fresh placeholder; the test releases it.
    let at = unsafe {
        VirtualAlloc2(
            None,
            None,
            PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS.0,
            None,
        )
    };
    assert!(!at.is_null());
    at
}

/// Maps the page of `section` over the placeholder at `at`, as the run maps
/// a physical page.
fn view(section: HANDLE, at: *mut c_void) -> *mut c_void {
    // SAFETY: a one-page placeholder and a one-page section.
    let view = unsafe {
        MapViewOfFile3(
            section,
            None,
            Some(at),
            0,
            PAGE,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE.0,
            None,
        )
    };
    assert_eq!(view.Value, at);
    view.Value
}

#[test]
fn two_aliases_of_one_page_open_two_heaps_and_count_one_chunk() {
    let (_turn, gpu) = require_gpu!(warp());
    // No upload heaps: the views are keyed and counted only.
    let heaps = TitleHeaps::new(gpu.device().clone()).with_pool_vram(true, None, false, None);
    // SAFETY: a new unnamed one-page section, closed below.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE | SEC_COMMIT,
            0,
            PAGE as u32,
            PCWSTR::null(),
        )
    }
    .unwrap();
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: 1,
        handle: section.0 as usize,
    });
    let (a, b) = (view(section, placeholder()), view(section, placeholder()));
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
    let pool = heaps.counters().and_then(|c| c.pool).unwrap();
    assert_eq!(pool.keyed, 2);
    assert_eq!((pool.used_chunks, pool.used_bytes), (1, PAGE as u64));
    assert_eq!(
        (pool.crossing, pool.no_section, pool.written_views),
        (0, 0, 0)
    );
    assert_eq!(pool.kept[PoolKept::Unavailable.index()], 1);
    assert_eq!(pool.twin_chunks, 0);
    drop((first, second, heaps));
    for at in [a, b] {
        // SAFETY: a view mapped above, no longer used.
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
    // SAFETY: the section made above, its views unmapped.
    unsafe { CloseHandle(section) }.unwrap();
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
    let card = gpu.card_memory(true);
    if card.path().is_none() {
        eprintln!("skipped: no card memory the CPU writes: {card}");
        return;
    }
    let heaps = TitleHeaps::new(gpu.device().clone()).with_pool_vram(
        true,
        card.path(),
        false,
        Some(gpu.adapter().clone()),
    );
    // SAFETY: a new unnamed one-page section, closed below.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE | SEC_COMMIT,
            0,
            PAGE as u32,
            PCWSTR::null(),
        )
    }
    .unwrap();
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: 1,
        handle: section.0 as usize,
    });
    let (a, b) = (view(section, placeholder()), view(section, placeholder()));
    // SAFETY: inside the views mapped above.
    let write = |at: *mut c_void, value: u8| unsafe { (at as *mut u8).write_volatile(value) };
    // SAFETY: as above.
    let read = |at: *mut c_void| unsafe { (at as *const u8).read_volatile() };
    write(a, 1);
    for at in [a, b] {
        heaps
            .pool_view(PoolView {
                at: at as u64,
                len: PAGE as u64,
                page: FIRST_PAGE,
                writable: true,
                gpu_visible: true,
            })
            .unwrap();
    }
    let (first, offset) = heaps.use_at(a as u64).unwrap().unwrap();
    assert_eq!(offset, 0);
    let (second, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_eq!(first.as_raw(), second.as_raw(), "one twin for both aliases");
    assert_eq!(heaps.opened(), 0, "no heap over either alias");
    let pool = heaps.counters().and_then(|c| c.pool).unwrap();
    assert_eq!((pool.twin_chunks, pool.fed_bytes), (1, PAGE as u64));
    // Fed pages are read-only in every alias: a write faults once, is
    // made writable again and lands.
    write(b, 2);
    assert_eq!(read(a), 2);
    // A write by the GPU keeps the chunk in RAM: its own heap, writable.
    let (written, _) = heaps.used_at(a as u64, Use::Write).unwrap().unwrap();
    assert_ne!(written.as_raw(), first.as_raw());
    let pool = heaps.counters().and_then(|c| c.pool).unwrap();
    assert_eq!(pool.kept[PoolKept::GpuWritten.index()], 1);
    assert_eq!(pool.twin_chunks, 0);
    write(a, 3);
    write(b, 4);
    assert_eq!(read(a), 4);
    drop((first, second, written, heaps));
    for at in [a, b] {
        // SAFETY: a view mapped above, no longer used.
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
    // SAFETY: the section made above, its views unmapped.
    unsafe { CloseHandle(section) }.unwrap();
}

#[test]
fn a_quiet_twinned_page_is_trimmed_keeps_its_bytes_and_comes_back_on_use() {
    let (_turn, gpu) = require_gpu!(warp());
    let card = gpu.card_memory(true);
    if card.path().is_none() {
        eprintln!("skipped: no card memory the CPU writes: {card}");
        return;
    }
    let heaps = TitleHeaps::new(gpu.device().clone()).with_pool_vram(
        true,
        card.path(),
        false,
        Some(gpu.adapter().clone()),
    );
    // SAFETY: a new unnamed one-page section, closed below.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE | SEC_COMMIT,
            0,
            PAGE as u32,
            PCWSTR::null(),
        )
    }
    .unwrap();
    heaps.pool_section(Section {
        first: FIRST_PAGE,
        pages: 1,
        handle: section.0 as usize,
    });
    let (a, b) = (view(section, placeholder()), view(section, placeholder()));
    // SAFETY: inside the views mapped above.
    let write = |at: *mut c_void, value: u8| unsafe { (at as *mut u8).write_volatile(value) };
    // SAFETY: as above.
    let read = |at: *mut c_void| unsafe { (at as *const u8).read_volatile() };
    write(a, 7);
    for at in [a, b] {
        heaps
            .pool_view(PoolView {
                at: at as u64,
                len: PAGE as u64,
                page: FIRST_PAGE,
                writable: true,
                gpu_visible: true,
            })
            .unwrap();
    }
    let (twin, _) = heaps.use_at(a as u64).unwrap().unwrap();
    let pool = || heaps.counters().and_then(|c| c.pool).unwrap();
    heaps.pool_trim_samples(COLD_SAMPLES - 1);
    assert_eq!(pool().trimmed_bytes, 0, "not quiet long enough");
    heaps.pool_trim_samples(1);
    assert_eq!(pool().trimmed_bytes, PAGE as u64, "one page, both aliases");
    assert_eq!((pool().trim_refused, pool().trim_unlocked), (0, 0));
    // The twin is still what draws bind, and the page keeps its bytes.
    let (again, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_eq!(again.as_raw(), twin.as_raw());
    assert_eq!(read(b), 7);
    heaps.pool_trim_samples(1);
    assert_eq!((pool().came_back, pool().trimmed_bytes), (1, 0));
    // A write after the trim faults once, lands, and marks the page.
    write(a, 8);
    assert_eq!(read(b), 8);
    // The count is published at a job or a trim sample.
    heaps.pool_trim_samples(1);
    assert!(pool().faults >= 1);
    drop((twin, again, heaps));
    for at in [a, b] {
        // SAFETY: a view mapped above, no longer used.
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
    // SAFETY: the section made above, its views unmapped.
    unsafe { CloseHandle(section) }.unwrap();
}
