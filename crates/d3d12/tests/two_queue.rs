//! The two-queue sync test of §5 step 3, on D3D12 (WARP, so runners with no
//! GPU run it). It is half of the test that settles §3's open decision
//! between D3D12 and Vulkan.
//!
//! A copy queue writes a buffer and signals a fence; a direct queue waits on
//! that fence, then copies the buffer out. The direct queue's work is
//! submitted first, so the test fails if the wait does not hold it: its
//! completion must not arrive before the copy queue's work is submitted,
//! and the bytes read back must be the ones written.

#![cfg(windows)]

use anaconda_d3d12::fence_event::Woken;
use anaconda_d3d12::gpu::blit::{buffer_desc, committed};
use anaconda_d3d12::gpu::event::{Event, Waited};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use std::time::Duration;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource, D3D12_COMMAND_LIST_TYPE,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ,
};

/// Bytes copied: large enough that a copy not held by the wait would be
/// seen in flight.
const BYTES: u64 = 16 << 20;
/// The fence value the copy queue signals when its write is done.
const WRITTEN: u64 = 1;
/// The fence value the direct queue signals when its read is done.
const READ: u64 = 2;
/// How long the held direct queue is watched before the write is sent. Not
/// a timeout that lets work run: the test fails if the read lands in it.
const HELD_FOR: Duration = Duration::from_millis(200);

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
}

fn queue(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> ID3D12CommandQueue {
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: kind,
        ..Default::default()
    };
    unsafe { device.CreateCommandQueue(&desc) }.unwrap()
}

/// A closed list of `kind` that copies all of `from` into `to`, with its
/// allocator, which must live until the list has run.
fn copy_list(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    to: &ID3D12Resource,
    from: &ID3D12Resource,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &allocator, None) }.unwrap();
    unsafe {
        list.CopyBufferRegion(to, 0, from, 0, BYTES);
        list.Close().unwrap();
    }
    (allocator, list)
}

/// The byte at `i` of the written pattern: not constant, so a partial or
/// shifted copy is seen.
fn pattern(i: usize) -> u8 {
    (i % 251) as u8
}

#[test]
fn a_queue_waiting_on_another_runs_after_it() {
    let gpu = require_gpu!(warp());
    let device = gpu.device();
    let copy = queue(device, D3D12_COMMAND_LIST_TYPE_COPY);
    let direct = queue(device, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();

    let upload = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        &buffer_desc(BYTES),
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
    )
    .unwrap();
    // Common state: buffers promote to the copy states on either queue.
    let shared = committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &buffer_desc(BYTES),
        D3D12_RESOURCE_STATE_COMMON,
        None,
    )
    .unwrap();
    let readback = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(BYTES),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    let mut mapped = std::ptr::null_mut();
    unsafe {
        upload
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
            .unwrap();
        let bytes = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), BYTES as usize);
        bytes
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = pattern(i));
        upload.Unmap(0, None);
    }
    let (_write_allocator, write) =
        copy_list(device, D3D12_COMMAND_LIST_TYPE_COPY, &shared, &upload);
    let (_read_allocator, read) =
        copy_list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, &readback, &shared);

    // The reader first: it must wait for the writer's signal.
    unsafe {
        direct.Wait(&fence, WRITTEN).unwrap();
        direct.ExecuteCommandLists(&[Some(read.cast().unwrap())]);
        direct.Signal(&fence, READ).unwrap();
    }
    let mut done = Event::new().unwrap();
    done.signal_at(&fence, READ).unwrap();
    assert_eq!(
        done.wait(HELD_FOR).unwrap(),
        Waited::TimedOut,
        "the read ran before the write was sent: the wait did not hold it"
    );
    assert_eq!(unsafe { fence.GetCompletedValue() }, 0);

    unsafe {
        copy.ExecuteCommandLists(&[Some(write.cast().unwrap())]);
        copy.Signal(&fence, WRITTEN).unwrap();
    }
    assert_eq!(done.wait(Duration::MAX).unwrap(), Waited::Signalled(0));
    assert_eq!(done.woken(), Woken::Reached);

    let all = D3D12_RANGE {
        Begin: 0,
        End: BYTES as usize,
    };
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), BYTES as usize);
        let wrong = bytes.iter().enumerate().position(|(i, &b)| b != pattern(i));
        readback.Unmap(0, None);
        assert_eq!(wrong, None, "the bytes read back are not the ones written");
    }
}
