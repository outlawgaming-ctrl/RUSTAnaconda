//! The title's memory as a GPU resource in place, on WARP: the GPU reads
//! bytes the CPU wrote into title memory, and the CPU sees bytes the GPU
//! wrote there, with no copy between.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{buffer_desc, committed};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::title_memory::TitleMemory;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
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

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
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
    let gpu = require_gpu!(warp());
    let region = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!region.is_null());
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
        let desc = buffer_desc(BYTES as u64);
        let readback = committed(
            gpu.device(),
            D3D12_HEAP_TYPE_READBACK,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )
        .unwrap();
        gpu_copy(&gpu, &readback, memory.buffer());
        let mut mapped = std::ptr::null_mut();
        let all = D3D12_RANGE {
            Begin: 0,
            End: BYTES,
        };
        unsafe {
            readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
            let read = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES);
            assert_eq!(read, &title[..], "the GPU did not read the title's bytes");
            readback.Unmap(0, None);
        }

        // The CPU sees what the GPU wrote.
        let upload = committed(
            gpu.device(),
            D3D12_HEAP_TYPE_UPLOAD,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )
        .unwrap();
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
