//! A command allocator and command list per frame in flight, reused frame
//! after frame (port plan, 60 fps: reuse command lists; growing them each
//! frame cost 0.9 ms elsewhere). A slot is reset only once the fence of its
//! last submission passed, so its list has surely reached the queue (the
//! submitter thread runs it later than it is sent).

use super::event::Event;
use super::timeline::Timeline;
use crate::fence_ring::FenceRing;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12Device, ID3D12GraphicsCommandList, D3D12_COMMAND_LIST_TYPE_DIRECT,
};

/// The allocators and command lists of the frames in flight.
pub struct Commands {
    slots_made: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    slots: FenceRing,
    /// The event slot waits block on.
    event: Event,
}

impl Commands {
    /// `frames` slots (the frames in flight), each list closed.
    pub fn new(device: &ID3D12Device, frames: usize) -> Result<Commands, String> {
        let slots = FenceRing::new(frames)?;
        let slots_made = (0..frames)
            .map(|_| slot(device))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Commands {
            slots_made,
            slots,
            event: Event::new()?,
        })
    }

    /// Waits for the next slot's last submission, then opens the list on
    /// its allocator.
    pub fn begin(&mut self, timeline: &Timeline) -> Result<&ID3D12GraphicsCommandList, String> {
        let (at, busy_until) = self.slots.next();
        timeline.wait(busy_until, &mut self.event)?;
        let (allocator, list) = &self.slots_made[at];
        // SAFETY: the GPU is done with the slot's last submission (waited
        // above), so its list was run and may be reset, and is closed.
        unsafe {
            allocator
                .Reset()
                .map_err(|e| format!("cannot reset a command allocator: {e}"))?;
            list.Reset(allocator, None)
                .map_err(|e| format!("cannot reset a command list: {e}"))?;
        }
        Ok(list)
    }

    /// Closes the list begun, for submitting.
    pub fn close(&self) -> Result<ID3D12GraphicsCommandList, String> {
        let list = &self.slots_made[self.slots.next().0].1;
        // SAFETY: the list is open (begun).
        unsafe { list.Close() }.map_err(|e| format!("cannot close a command list: {e}"))?;
        Ok(list.clone())
    }

    /// The slot begun was submitted, signalling `value`.
    pub fn submitted(&mut self, value: u64) {
        self.slots.submitted(value);
    }
}

/// One allocator and a closed command list on it.
fn slot(
    device: &ID3D12Device,
) -> Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList), String> {
    // SAFETY: device is live.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
            .map_err(|e| format!("cannot create a command allocator: {e}"))?;
    // SAFETY: device and allocator are live; no initial pipeline.
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .map_err(|e| format!("cannot create a command list: {e}"))?;
    // SAFETY: the list was just made open; closed until a frame begins.
    unsafe { list.Close() }.map_err(|e| format!("cannot close a command list: {e}"))?;
    Ok((allocator, list))
}
