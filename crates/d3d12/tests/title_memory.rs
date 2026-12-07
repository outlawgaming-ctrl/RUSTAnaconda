//! The title's memory as a GPU resource in place, on WARP: the GPU reads
//! bytes the CPU wrote into title memory, and the CPU sees bytes the GPU
//! wrote there, with no copy between; a run's commits are opened only on
//! the GPU's first use of each; and what the title frees, decommits or
//! unmaps is let go of, so a later commit there is mapped afresh.
//!
//! The tests take turns at WARP ([`WARP_TURN`]), as `warp.rs` explains
//! (WARP crashes when two queues of one device compile at once), and so
//! that no other test's memory lands in a working-set measurement.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{blob_bytes, buffer_desc, committed, transition};
use anaconda_d3d12::gpu::draw::{
    compile, compute_pipeline, compute_root_signature, COMPUTE_WRITABLE_MEMORY_ROOT,
};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::title_memory::{readable, TitleHeaps, TitleMemory};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext, Opening};
use anaconda_harness::require_gpu;
use anaconda_measure::memory::host_rss;
use anaconda_memory::{GpuMemory, Placement, ResourceId};
use anaconda_shader::{ENTRY, PROFILE, WRITABLE_MEMORY_REGISTER};
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12Device, ID3D12Device3, ID3D12GraphicsCommandList, ID3D12Heap,
    ID3D12Resource, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualProtect, MEMORY_MAPPED_VIEW_ADDRESS, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READWRITE, SEC_COMMIT,
};
use windows::Win32::System::Threading::GetCurrentProcess;

/// The title region's size: one 64 KiB allocation granule, times 16.
const BYTES: usize = 1 << 20;
/// The console's physical page, and the host's allocation granule: 64 KiB.
const PAGE: usize = 1 << 16;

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
fn title_region(bytes: usize) -> *mut c_void {
    // SAFETY: a fresh allocation; each test releases it.
    let region = unsafe { VirtualAlloc(None, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!region.is_null());
    region
}

/// The title's bytes at `at`, `len` of them.
///
/// # Safety
///
/// `at` must hold `len` committed bytes for as long as the slice is used.
unsafe fn title_bytes<'a>(at: *mut c_void, len: usize) -> &'a mut [u8] {
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts_mut(at.cast::<u8>(), len) }
}

/// Reads the first [`BYTES`] of `from` back to the CPU through the GPU.
fn gpu_read(gpu: &GpuContext, from: &ID3D12Resource) -> Vec<u8> {
    gpu_read_at(gpu, from, 0, BYTES)
}

/// Reads `len` bytes of `from` from byte `offset` back to the CPU through
/// the GPU.
fn gpu_read_at(gpu: &GpuContext, from: &ID3D12Resource, offset: u64, len: usize) -> Vec<u8> {
    let readback = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(len as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    gpu_copy_at(gpu, &readback, from, offset, len);
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE { Begin: 0, End: len };
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let read = std::slice::from_raw_parts(mapped.cast::<u8>(), len).to_vec();
        readback.Unmap(0, None);
        read
    }
}

/// Copies all of `from` into `to` on the GPU and blocks until it is done.
fn gpu_copy(gpu: &GpuContext, to: &ID3D12Resource, from: &ID3D12Resource) {
    gpu_copy_at(gpu, to, from, 0, BYTES);
}

/// Copies `len` bytes of `from` from byte `offset` to the start of `to` on
/// the GPU and blocks until it is done.
fn gpu_copy_at(
    gpu: &GpuContext,
    to: &ID3D12Resource,
    from: &ID3D12Resource,
    offset: u64,
    len: usize,
) {
    // SAFETY: both buffers live until the list has run.
    run_list(gpu, |list| unsafe {
        list.CopyBufferRegion(to, 0, from, offset, len as u64)
    });
}

/// Records a list with `record`, runs it on `gpu`'s queue and blocks until
/// it is done.
fn run_list(gpu: &GpuContext, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    let device = gpu.device();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    record(&list);
    unsafe { list.Close() }.unwrap();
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

/// Threads of a group of [`writes_each_dword`]'s shader.
const GROUP_THREADS: u32 = 64;
/// Groups the shader is dispatched with.
const WRITING_GROUPS: u32 = 4;
/// What thread `t` writes to dword `t`, less `t`: no dword of
/// [`pattern`] `0x77` reads as it.
const WRITTEN_MARK: u32 = 0xc0de_0000;
/// The seed of the title's bytes before the dispatch.
const BEFORE_SEED: u8 = 0x77;

/// A compute shader that writes `WRITTEN_MARK + t` to dword `t` of the
/// buffer at the root UAV where a compute program's writable `memory` is
/// bound (`anaconda_shader::WRITABLE_MEMORY_REGISTER`), for each thread
/// `t` of its dispatch.
fn writes_each_dword() -> String {
    format!(
        "RWByteAddressBuffer memory : register(u{WRITABLE_MEMORY_REGISTER});
[numthreads({GROUP_THREADS}, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{{
memory.Store(thread.x * 4u, {WRITTEN_MARK}u + thread.x);
}}
"
    )
}

/// A heap opened over the title region at `address` and a buffer placed
/// across it, as `TitleMemory::open` places one, that also allows
/// unordered access (compute replay plan section 3.1).
///
/// # Safety
///
/// As `TitleMemory::open`.
unsafe fn open_unordered(
    device: &ID3D12Device,
    address: *mut c_void,
) -> (ID3D12Heap, ID3D12Resource) {
    let device3: ID3D12Device3 = device.cast().unwrap();
    // SAFETY: the caller's contract.
    let heap: ID3D12Heap = unsafe { device3.OpenExistingHeapFromAddress(address) }.unwrap();
    // SAFETY: a live heap.
    let mut desc = buffer_desc(unsafe { heap.GetDesc() }.SizeInBytes);
    desc.Flags =
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: the heap and the descriptor outlive the call.
    unsafe {
        device.CreatePlacedResource(
            &heap,
            0,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    }
    .unwrap();
    (heap, buffer.unwrap())
}

/// What this proves: a buffer placed over title memory as the title's own
/// regions are can be made with unordered access, and a compute shader's
/// stores through a root UAV on it land in the title's bytes, seen by the
/// CPU once the fence is reached, with the transitions the host's compute
/// pass records around a dispatch (compute replay plan C4). WARP only:
/// the PC's driver is not shown by it.
#[test]
fn a_compute_shader_writes_title_memory_in_place_through_a_root_uav() {
    let (_turn, gpu) = require_gpu!(warp());
    let region = title_region(BYTES);
    // SAFETY: the region is committed until it is freed below.
    let title = unsafe { title_bytes(region, BYTES) };
    title
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = pattern(BEFORE_SEED, i));
    {
        let device = gpu.device();
        // SAFETY: a whole committed region, freed only after this scope.
        let (_heap, buffer) = unsafe { open_unordered(device, region) };
        let root = compute_root_signature(device).unwrap();
        let code = compile(&writes_each_dword(), ENTRY, PROFILE).unwrap();
        let pipeline = compute_pipeline(device, &root, blob_bytes(&code)).unwrap();
        // SAFETY: the pipeline, its root signature and the buffer live
        // until the list has run; the buffer starts in the common state.
        run_list(&gpu, |list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.ResourceBarrier(&[transition(
                &buffer,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetComputeRootUnorderedAccessView(
                COMPUTE_WRITABLE_MEMORY_ROOT,
                buffer.GetGPUVirtualAddress(),
            );
            list.Dispatch(WRITING_GROUPS, 1, 1);
            list.ResourceBarrier(&[transition(
                &buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        });
    }
    let written = (WRITING_GROUPS * GROUP_THREADS) as usize;
    for (t, dword) in title[..written * 4].chunks_exact(4).enumerate() {
        let dword = u32::from_le_bytes(dword.try_into().unwrap());
        assert_eq!(dword, WRITTEN_MARK + t as u32, "dword {t}");
    }
    let wrong = (written * 4..BYTES).find(|&i| title[i] != pattern(BEFORE_SEED, i));
    assert_eq!(wrong, None, "a byte past the threads' dwords changed");
    // SAFETY: the region allocated above, no longer used.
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
            resource: ResourceId(base),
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

    // A later commit inside it is the same region, opened again over the
    // pages it has then on its next use.
    heaps.commit(base + 0x1_0000, 0x1_0000).unwrap();
    assert_eq!(
        heaps.find(base + 0x1_0000).unwrap().resource,
        ResourceId(base)
    );
    assert_eq!(heaps.opened(), 0);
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

#[test]
fn a_commit_inside_a_reserve_maps_its_whole_allocation() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone());
    // SAFETY: a fresh reserve, released below.
    let reserve = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!reserve.is_null());
    let base = reserve as u64;
    let inside = reserve.wrapping_byte_add(4 * PAGE);
    // SAFETY: a page of the reserve above.
    let page = unsafe { VirtualAlloc(Some(inside), PAGE, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(page, inside);
    // SAFETY: the page committed above.
    let bytes = unsafe { title_bytes(page, PAGE) };
    bytes
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = pattern(0x21, i));

    heaps.commit(page as u64, PAGE as u64).unwrap();
    assert_eq!(
        heaps.find(page as u64),
        Some(Placement {
            resource: ResourceId(base),
            offset: 4 * PAGE as u64
        })
    );
    // The device opens no heap over an allocation with pages not
    // committed, so the GPU's use waits for the rest of it.
    let refused = heaps.use_at(page as u64).unwrap_err();
    assert!(refused.contains("wholly committed"), "{refused}");
    assert_eq!(heaps.opened(), 0);
    // SAFETY: the rest of the reserve above; the page keeps its bytes.
    let all = unsafe { VirtualAlloc(Some(reserve), BYTES, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(all, reserve);
    heaps.commit(base, BYTES as u64).unwrap();
    let (buffer, offset) = heaps.use_at(page as u64).unwrap().unwrap();
    assert_eq!(offset, 4 * PAGE as u64);
    let read = gpu_read_at(&gpu, &buffer, offset, PAGE);
    assert_eq!(read, &bytes[..], "the GPU did not read the committed page");
    drop((buffer, heaps));
    // SAFETY: the reserve made above, no longer used.
    unsafe { VirtualFree(reserve, 0, MEM_RELEASE) }.unwrap();
}

#[test]
fn only_committed_readable_pages_are_readable() {
    // SAFETY: a fresh reserve, released below.
    let reserve = unsafe { VirtualAlloc(None, 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!reserve.is_null());
    let base = reserve as u64;
    let page = PAGE as u64;
    // SAFETY: the middle two pages of the reserve above.
    let inside = unsafe {
        VirtualAlloc(
            Some(reserve.wrapping_byte_add(PAGE)),
            2 * PAGE,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    assert!(!inside.is_null());
    // Untouched, then resident: the working set answers for the second.
    for _ in 0..2 {
        assert!(readable(base + page, 2 * page));
        assert!(readable(base + page + 8, 8));
        // SAFETY: the two committed pages above.
        unsafe { std::ptr::write_bytes(inside.cast::<u8>(), 1, 2 * PAGE) };
    }
    assert!(readable(base + page + 5, 0));
    // Into a reserved page on either side.
    assert!(!readable(base, 2 * page));
    assert!(!readable(base + 2 * page, 2 * page));
    // A committed page the CPU may not read: a guard page, then one with
    // no access. A query does not trip the guard.
    let last = inside.wrapping_byte_add(PAGE);
    for protection in [PAGE_READWRITE | PAGE_GUARD, PAGE_NOACCESS] {
        let mut old = PAGE_PROTECTION_FLAGS::default();
        // SAFETY: the last committed page above, which nothing reads.
        unsafe { VirtualProtect(last, PAGE, protection, &mut old) }.unwrap();
        assert!(!readable(base + page, 2 * page), "{protection:?}");
        assert!(readable(base + page, page), "{protection:?}");
    }
    // A range past the top of the address space.
    assert!(!readable(u64::MAX - 1, 4));
    // SAFETY: the reserve made above, no longer used.
    unsafe { VirtualFree(reserve, 0, MEM_RELEASE) }.unwrap();
}

#[test]
fn a_freed_region_is_let_go_and_one_freed_in_part_opens_again() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone());
    let title = title_region(BYTES);
    let base = title as u64;
    heaps.commit(base, BYTES as u64).unwrap();
    heaps.use_at(base).unwrap().unwrap();
    assert_eq!(heaps.opened(), 1);

    // A page decommitted: the region stays mapped, closed, and refused
    // while it has a gap, as the device opens no heap over one.
    let gap = title.wrapping_byte_add(PAGE);
    // SAFETY: a page of the region above, no longer used.
    let decommit = &mut || unsafe { VirtualFree(gap, PAGE, MEM_DECOMMIT) }.is_ok();
    assert!(heaps.release(base + PAGE as u64, PAGE as u64, decommit));
    assert_eq!(heaps.opened(), 0);
    let refused = heaps.use_at(base).unwrap_err();
    assert!(refused.contains("wholly committed"), "{refused}");
    // Committed again: its next use opens it over the pages it has now.
    // SAFETY: the page decommitted above.
    let page = unsafe { VirtualAlloc(Some(gap), PAGE, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(page, gap);
    heaps.commit(page as u64, PAGE as u64).unwrap();
    // SAFETY: the region's first page, committed throughout.
    let first = unsafe { title_bytes(title, PAGE) };
    first
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = pattern(0x6e, i));
    let (buffer, offset) = heaps.use_at(base).unwrap().unwrap();
    assert_eq!((offset, heaps.opened()), (0, 1));
    assert_eq!(gpu_read_at(&gpu, &buffer, 0, PAGE), &first[..]);
    drop(buffer);

    // A free the host refuses leaves the region held, closed.
    assert!(!heaps.release(base, 0, &mut || false));
    assert_eq!((heaps.find(base).is_some(), heaps.opened()), (true, 0));
    // All of it freed: gone from the map, so a commit at the same address
    // is mapped afresh, not refused as an overlap. The host's answer is
    // faked, so no other allocation can take the address meanwhile.
    assert!(heaps.release(base, 0, &mut || true));
    assert_eq!((heaps.find(base), heaps.opened()), (None, 0));
    heaps.commit(base, BYTES as u64).unwrap();
    assert!(heaps.use_at(base + 9).unwrap().is_some());
    drop(heaps);
    // SAFETY: the region above, no longer used.
    unsafe { VirtualFree(title, 0, MEM_RELEASE) }.unwrap();
}

/// A one-page placeholder, as the run's physical-page ranges are split
/// into.
fn placeholder() -> *mut c_void {
    // SAFETY: a fresh placeholder; each test releases it.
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

/// Unmaps the view at `at`, keeping its placeholder, as a scatter does.
fn unview(at: *mut c_void) {
    // SAFETY: a view `view` mapped, no longer used.
    unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS { Value: at },
            MEM_PRESERVE_PLACEHOLDER,
        )
    }
    .unwrap();
}

#[test]
fn the_gpu_reads_a_physical_page_at_each_address_it_is_mapped_at() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone());
    // One page of the page file, as the run backs the console's physical
    // pages, mapped at two addresses.
    // SAFETY: a new unnamed section, closed below.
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
    let (a, b) = (view(section, placeholder()), view(section, placeholder()));
    // SAFETY: the page mapped at `a`.
    let page = unsafe { title_bytes(a, PAGE) };
    page.iter_mut()
        .enumerate()
        .for_each(|(i, x)| *x = pattern(0x4c, i));
    for at in [a, b] {
        heaps.commit(at as u64, PAGE as u64).unwrap();
        let (buffer, offset) = heaps.use_at(at as u64).unwrap().unwrap();
        assert_eq!(offset, 0);
        let read = gpu_read_at(&gpu, &buffer, 0, PAGE);
        assert_eq!(read, &page[..], "the GPU did not read the page at {at:p}");
    }

    // A scatter unmaps the slot at `b` and maps the page there again: the
    // GPU lets go first, so the new view is mapped afresh.
    let unmap = &mut || {
        unview(b);
        true
    };
    assert!(heaps.release(b as u64, PAGE as u64, unmap));
    assert_eq!(heaps.find(b as u64), None);
    let b = view(section, b);
    heaps.commit(b as u64, PAGE as u64).unwrap();
    let (buffer, _) = heaps.use_at(b as u64).unwrap().unwrap();
    assert_eq!(gpu_read_at(&gpu, &buffer, 0, PAGE), &page[..]);
    drop((buffer, heaps));
    for at in [a, b] {
        unview(at);
        // SAFETY: the placeholder left by the view, no longer used.
        unsafe { VirtualFree(at, 0, MEM_RELEASE) }.unwrap();
    }
    // SAFETY: the section made above, its views unmapped.
    unsafe { CloseHandle(section) }.unwrap();
}
