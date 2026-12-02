//! The title's fences on D3D12 (design §3, decision on memory-value waits):
//! each [`FenceId`] the packet planner gives is a D3D12 fence. A release
//! signals it from the queue; a wait the planner gave the GPU is a queue
//! wait; any other wait blocks on the CPU until the memory meets it, woken
//! each time the fence of that address advances, never by polling.
//! [`TitleQueue`] runs the title's command buffers that way on one queue.

use super::event::{wait_watched, Event};
use crate::fence_event::Woken;
use crate::watch::UNFINISHED;
use anaconda_pm4::fences::FenceId;
use anaconda_pm4::run::Target;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12Device, ID3D12Fence, D3D12_FENCE_FLAG_NONE,
};

/// The run's title fences, made as the planner first names them.
pub struct TitleFences {
    device: ID3D12Device,
    fences: Mutex<Vec<ID3D12Fence>>,
}

impl TitleFences {
    /// None yet, made on `device`.
    pub fn new(device: ID3D12Device) -> TitleFences {
        TitleFences {
            device,
            fences: Mutex::default(),
        }
    }

    /// Fence `id`, made (with every id below it) at 0 when first named.
    fn fence(&self, id: FenceId) -> Result<ID3D12Fence, String> {
        let mut fences = self.fences.lock().unwrap();
        while fences.len() <= id.0 {
            // SAFETY: a plain fence on a live device.
            let fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
                .map_err(|e| format!("cannot make title fence {}: {e}", fences.len()))?;
            fences.push(fence);
        }
        Ok(fences[id.0].clone())
    }

    /// The value fence `id` has reached.
    pub fn completed(&self, id: FenceId) -> Result<u64, String> {
        // SAFETY: a live fence.
        Ok(unsafe { self.fence(id)?.GetCompletedValue() })
    }

    /// Signals fence `id` to `value` once `queue`'s work before it is done.
    pub fn signal(
        &self,
        queue: &ID3D12CommandQueue,
        id: FenceId,
        value: u64,
    ) -> Result<(), String> {
        // SAFETY: a live queue and fence.
        unsafe { queue.Signal(&self.fence(id)?, value) }
            .map_err(|e| format!("cannot signal title fence {} to {value}: {e}", id.0))
    }

    /// Holds `queue`'s later work until fence `id` reaches `value`.
    pub fn gpu_wait(
        &self,
        queue: &ID3D12CommandQueue,
        id: FenceId,
        value: u64,
    ) -> Result<(), String> {
        // SAFETY: a live queue and fence.
        unsafe { queue.Wait(&self.fence(id)?, value) }.map_err(|e| {
            format!(
                "cannot hold a queue on title fence {} at {value}: {e}",
                id.0
            )
        })
    }

    /// Blocks until `met()` holds, checking again each time fence `writer`
    /// (the fence of the address the wait polls) advances. With no writer
    /// nothing on the GPU can change the value, so a wait not met already
    /// would never end: that deadlock is an error, never a pass.
    pub fn cpu_wait(
        &self,
        writer: Option<FenceId>,
        met: impl Fn() -> bool,
        event: &mut Event,
    ) -> Result<(), String> {
        let Some(id) = writer else {
            return if met() {
                Ok(())
            } else {
                Err("a wait on memory no title fence writes would never end".into())
            };
        };
        let fence = self.fence(id)?;
        loop {
            // Read before the check, so an advance between the two still wakes.
            // SAFETY: a live fence.
            let seen = unsafe { fence.GetCompletedValue() };
            if met() {
                return Ok(());
            }
            // A removed device reads every fence as all ones.
            if seen == u64::MAX {
                return Err(format!("title fence {} reads removed", id.0));
            }
            event.signal_at(&fence, seen + 1)?;
            // Only the fence's own signal ends this round: a stray one waits on.
            loop {
                // Logged while late, never given up on: the wait is real.
                wait_watched(&[event.handle()], UNFINISHED, || {
                    eprintln!(
                        "d3d12: a title wait on fence {} at {seen} is still unmet",
                        id.0
                    );
                    Ok(())
                })?;
                if event.woken() == Woken::Reached {
                    break;
                }
            }
        }
    }
}

/// A host queue running the title's command buffers: the packet runner's
/// target, over the title's memory in place.
pub struct TitleQueue<'a> {
    pub queue: &'a ID3D12CommandQueue,
    pub fences: &'a TitleFences,
}

impl Target for TitleQueue<'_> {
    fn signal(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.fences.signal(self.queue, fence, value)
    }

    fn gpu_wait(&self, fence: FenceId, value: u64) -> Result<(), String> {
        self.fences.gpu_wait(self.queue, fence, value)
    }

    fn cpu_wait(&self, writer: Option<FenceId>, met: &dyn Fn() -> bool) -> Result<(), String> {
        self.fences.cpu_wait(writer, met, &mut Event::new()?)
    }

    fn read(&self, address: u64) -> u32 {
        // SAFETY: the title's GPU addresses are its own, mapped in place in
        // this process; the GPU or another title thread may write it, so
        // it is read once, as it is now.
        unsafe { std::ptr::read_volatile(address as *const u32) }
    }

    fn commands(&self, address: u64, dwords: u32) -> Result<Vec<u32>, String> {
        if address == 0 || address % 4 != 0 {
            return Err(format!(
                "indirect buffer at {address:#x} is not a dword address"
            ));
        }
        // SAFETY: as `read`: title memory the title handed the GPU.
        let words = unsafe { std::slice::from_raw_parts(address as *const u32, dwords as usize) };
        Ok(words.to_vec())
    }
}
