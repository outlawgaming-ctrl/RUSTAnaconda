//! The title's physical pool keyed by chunk on WARP
//! (docs/shader-draw-form.md §12.4 step 67.10): with
//! `ANACONDA_POOL_VRAM`'s path on, every alias of a pool page still opens
//! its own heap, as before, and the counts name the one chunk they share.
//!
//! The tests take turns at WARP ([`WARP_TURN`]), as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::title_memory::TitleHeaps;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_memory::pool::{PoolView, Section};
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
    let heaps = TitleHeaps::new(gpu.device().clone()).with_pool_vram(true);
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
