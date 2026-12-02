//! The title's fences on WARP (design §3, decision on memory-value waits):
//! a queue held on a title fence runs only once another queue signals it,
//! and a CPU wait ends when the memory meets it, woken by the fence of the
//! address it polls.

#![cfg(windows)]

use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::title_fences::TitleFences;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_pm4::fences::FenceId;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12Device, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
};

const GATE: FenceId = FenceId(0);
const AFTER: FenceId = FenceId(1);
/// How long the held queue is watched. Not a timeout that lets work run:
/// the test fails if the held signal lands in it.
const HELD_FOR: Duration = Duration::from_millis(200);

fn warp() -> Result<GpuContext, String> {
    GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
}

fn queue(device: &ID3D12Device) -> ID3D12CommandQueue {
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    unsafe { device.CreateCommandQueue(&desc) }.unwrap()
}

#[test]
fn a_gpu_wait_holds_its_queue_until_the_fence_is_signalled() {
    let gpu = require_gpu!(warp());
    let fences = TitleFences::new(gpu.device().clone());
    let (held, other) = (queue(gpu.device()), queue(gpu.device()));
    fences.gpu_wait(&held, GATE, 2).unwrap();
    fences.signal(&held, AFTER, 1).unwrap();
    std::thread::sleep(HELD_FOR);
    assert_eq!(fences.completed(AFTER).unwrap(), 0, "the wait did not hold");
    // One short of the wait's value still holds it.
    fences.signal(&other, GATE, 1).unwrap();
    std::thread::sleep(HELD_FOR);
    assert_eq!(fences.completed(AFTER).unwrap(), 0, "met below its value");
    fences.signal(&other, GATE, 2).unwrap();
    let after = || fences.completed(AFTER).unwrap() >= 1;
    fences
        .cpu_wait(Some(AFTER), after, &mut Event::new().unwrap())
        .unwrap();
}

#[test]
fn a_cpu_wait_ends_when_the_memory_meets_it() {
    let gpu = require_gpu!(warp());
    let fences = TitleFences::new(gpu.device().clone());
    let releaser = queue(gpu.device());
    let memory = AtomicU32::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            // Advances that leave the wait unmet wake it, and it waits on.
            for value in 1..=3 {
                std::thread::sleep(HELD_FOR / 4);
                memory.store(value, Ordering::SeqCst);
                fences.signal(&releaser, GATE, u64::from(value)).unwrap();
            }
        });
        let met = || memory.load(Ordering::SeqCst) == 3;
        fences
            .cpu_wait(Some(GATE), met, &mut Event::new().unwrap())
            .unwrap();
        assert_eq!(memory.load(Ordering::SeqCst), 3);
    });
}

#[test]
fn a_cpu_wait_nothing_can_end_is_an_error() {
    let gpu = require_gpu!(warp());
    let fences = TitleFences::new(gpu.device().clone());
    let mut event = Event::new().unwrap();
    assert!(fences.cpu_wait(None, || false, &mut event).is_err());
    assert!(fences.cpu_wait(None, || true, &mut event).is_ok());
}
