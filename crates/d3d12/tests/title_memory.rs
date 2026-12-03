//! The title's memory as a GPU resource in place, on WARP: the GPU reads
//! bytes the CPU wrote into title memory, and the CPU sees bytes the GPU
//! wrote there, with no copy between; and a run's commits are opened only
//! on the GPU's first use of each.
//!
//! The tests take turns at WARP ([`WARP_TURN`]), as `warp.rs` explains
//! (WARP crashes when two queues of one device compile at once), and so
//! that no other test's memory lands in a working-set measurement.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{buffer_desc, committed};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::title_memory::{TitleHeaps, TitleMemory};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Opening};
use anaconda_harness::require_gpu;
use anaconda_measure::memory::host_rss;
use anaconda_memory::{GpuMemory, Placement, ResourceId};
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Resource,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

/// The title region's size: one 64 KiB allocation granule, times 16.
const BYTES: usize = 1 << 20;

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

/// A fresh read-write title region of `bytes`, committed and untouched.
fn title_region(bytes: usize) -> *mut std::ffi::c_void {
    // SAFETY: a fresh allocation; each test releases it.
    let region = unsafe { VirtualAlloc(None, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!region.is_null());
    region
}

/// Reads the first [`BYTES`] of `from` back to the CPU through the GPU.
fn gpu_read(gpu: &GpuContext, from: &ID3D12Resource) -> Vec<u8> {
    let readback = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(BYTES as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    gpu_copy(gpu, &readback, from);
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: BYTES,
    };
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let read = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES).to_vec();
        readback.Unmap(0, None);
        read
    }
}

/// Copies all of `from` into `to` on the GPU and blocks until it is done.
fn gpu_copy(gpu: &GpuContext, to: &ID3D12Resource, from: &ID3D12Resource) {
    let device = gpu.device();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    unsafe {
        list.CopyBufferRegion(to, 0, from, 0, BYTES as u64);
        list.Close().unwrap();
    }
    let value = gpu
        .queue()
        .submit(vec![list.cast().unwrap()])
        .unwrap()
        .value;
    gpu.queue()
        .timeline()
        .wait(value, &mut Event::new().unwrap())
        .unwrap();
}

/// The byte at `i` of pattern `seed`: not constant, so a partial or shifted
/// copy is seen.
fn pattern(seed: u8, i: usize) -> u8 {
    (i % 251) as u8 ^ seed
}

#[test]
fn the_gpu_reads_and_writes_title_memory_in_place() {
    let (_turn, gpu) = require_gpu!(warp());
    let region = title_region(BYTES);
    let title = unsafe { std::slice::from_raw_parts_mut(region.cast::<u8>(), BYTES) };
    title
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = pattern(0, i));
    {
        // SAFETY: a whole committed region, freed only after this scope.
        let memory = unsafe { TitleMemory::open(gpu.device(), region) }.unwrap();
        assert!(memory.size() >= BYTES as u64);

        // The GPU reads what the CPU wrote.
        let read = gpu_read(&gpu, memory.buffer());
        assert_eq!(read, &title[..], "the GPU did not read the title's bytes");

        // The CPU sees what the GPU wrote.
        let upload = committed(
            gpu.device(),
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(BYTES as u64),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )
        .unwrap();
        let mut mapped = std::ptr::null_mut();
        unsafe {
            upload
                .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
                .unwrap();
            let bytes = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), BYTES);
            bytes
                .iter_mut()
                .enumerate()
                .for_each(|(i, b)| *b = pattern(0x5a, i));
            upload.Unmap(0, None);
        }
        gpu_copy(&gpu, memory.buffer(), &upload);
        let wrong = title
            .iter()
            .enumerate()
            .position(|(i, &b)| b != pattern(0x5a, i));
        assert_eq!(
            wrong, None,
            "the title's memory does not hold what the GPU wrote"
        );
    }
    unsafe { VirtualFree(region, 0, MEM_RELEASE) }.unwrap();
}

#[test]
fn a_title_commit_is_mapped_at_once_and_opened_on_first_use() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone());
    let title = title_region(BYTES);
    let bytes = unsafe { std::slice::from_raw_parts_mut(title.cast::<u8>(), BYTES) };
    bytes
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = pattern(0x33, i));
    let base = title as u64;
    heaps.commit(base, BYTES as u64).unwrap();
    // Mapped, but not opened: nothing is made resident by the commit.
    assert_eq!(heaps.opened(), 0);
    assert_eq!(
        heaps.find(base + 5),
        Some(Placement {
            resource: ResourceId(0),
            offset: 5
        })
    );
    assert_eq!(heaps.opened(), 0, "a lookup alone opens nothing");
    assert_eq!(heaps.find(base + BYTES as u64), None);
    assert!(heaps.use_at(base + BYTES as u64).unwrap().is_none());
    assert_eq!(heaps.opened(), 0);

    // The first use opens it, over the title's own bytes.
    let (buffer, offset) = heaps.use_at(base + 5).unwrap().unwrap();
    assert_eq!(offset, 5);
    assert_eq!(heaps.opened(), 1);
    let read = gpu_read(&gpu, &buffer);
    assert_eq!(read, &bytes[..], "the GPU did not read the title's bytes");
    // Later uses find the same buffer, opened once.
    let (again, _) = heaps.use_at(base + BYTES as u64 - 1).unwrap().unwrap();
    assert_eq!(again, buffer);
    assert_eq!(heaps.opened(), 1);

    // Part of an allocation is refused, not opened over the whole.
    assert!(heaps.commit(base + 0x1_0000, 0x1_0000).is_err());
    drop((buffer, again, heaps));
    // SAFETY: the region allocated above, no longer used.
    unsafe { VirtualFree(title, 0, MEM_RELEASE) }.unwrap();
}

#[test]
fn the_old_path_opens_each_commit_as_it_is_made() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::with_opening(gpu.device().clone(), Opening::AtCommit);
    let title = title_region(BYTES);
    let base = title as u64;
    heaps.commit(base, BYTES as u64).unwrap();
    assert_eq!(heaps.opened(), 1);
    let (_, offset) = heaps.use_at(base + 7).unwrap().unwrap();
    assert_eq!(offset, 7);
    assert_eq!(heaps.opened(), 1);
    drop(heaps);
    // SAFETY: the region allocated above, no longer used.
    unsafe { VirtualFree(title, 0, MEM_RELEASE) }.unwrap();
}

/// A pool the size the title's smallest start-up pools come in, untouched.
const POOL: usize = 256 << 20;
/// Working-set growth over committing [`POOL`] that counts as making it
/// resident: an eighth of it, well above the noise of a few pages.
const RESIDENT_GROWTH: u64 = (POOL as u64) / 8;

/// How much the working set grows over committing an untouched [`POOL`]
/// opened as `opening` says.
fn growth_over_commit(gpu: &GpuContext, opening: Opening) -> u64 {
    let heaps = TitleHeaps::with_opening(gpu.device().clone(), opening);
    let title = title_region(POOL);
    let before = host_rss().expect("Windows reports the working set");
    heaps.commit(title as u64, POOL as u64).unwrap();
    let grew = host_rss().unwrap().saturating_sub(before);
    eprintln!(
        "{opening:?}: working set +{} MiB over a {} MiB commit",
        grew >> 20,
        POOL >> 20
    );
    drop(heaps);
    // SAFETY: the region allocated above, no longer used.
    unsafe { VirtualFree(title, 0, MEM_RELEASE) }.unwrap();
    grew
}

#[test]
fn committing_an_untouched_pool_leaves_it_out_of_the_working_set() {
    let (_turn, gpu) = require_gpu!(warp());
    let at_commit = growth_over_commit(&gpu, Opening::AtCommit);
    let first_use = growth_over_commit(&gpu, Opening::FirstUse);
    // A driver that pins what it opens (hardware does; WARP may not) shows
    // the old path's cost, which first use must not pay.
    if at_commit >= RESIDENT_GROWTH {
        assert!(
            first_use < RESIDENT_GROWTH,
            "first use grew the working set {first_use:#x} at commit"
        );
    } else {
        eprintln!("this adapter does not pin opened memory; growth not compared");
    }
}
