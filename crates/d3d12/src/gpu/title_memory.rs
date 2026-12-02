//! The title's own memory as a GPU resource, in place (§2.1, §5 step 2):
//! the system RAM tier. A heap is opened over pages the title already owns
//! and one buffer is placed across all of it, so the GPU reads and writes
//! the title's bytes where the title keeps them, with no copy to keep
//! current.

use super::blit::buffer_desc;
use std::ffi::c_void;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Device3, ID3D12Heap, ID3D12Resource,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_STATE_COMMON,
};

/// A heap over title memory and the buffer that spans it.
pub struct TitleMemory {
    /// Keeps the heap open while the buffer lives.
    _heap: ID3D12Heap,
    buffer: ID3D12Resource,
    size: u64,
}

impl TitleMemory {
    /// Opens the region the title allocated at `address` for the GPU.
    ///
    /// # Safety
    ///
    /// `address` must be the base of a whole `VirtualAlloc` region,
    /// committed, that stays allocated while the result lives.
    pub unsafe fn open(
        device: &ID3D12Device,
        address: *const c_void,
    ) -> Result<TitleMemory, String> {
        let device3: ID3D12Device3 = device
            .cast()
            .map_err(|e| format!("the device cannot open heaps over existing memory: {e}"))?;
        // SAFETY: the caller's contract.
        let heap: ID3D12Heap = unsafe { device3.OpenExistingHeapFromAddress(address) }
            .map_err(|e| format!("cannot open a heap over the memory at {address:p}: {e}"))?;
        // SAFETY: a live heap.
        let size = unsafe { heap.GetDesc() }.SizeInBytes;
        let mut desc = buffer_desc(size);
        // A buffer in a heap opened over existing memory must allow cross-adapter use.
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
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
        .map_err(|e| {
            format!("cannot place a {size:#x}-byte buffer over the memory at {address:p}: {e}")
        })?;
        let buffer = buffer.ok_or("CreatePlacedResource gave no resource")?;
        Ok(TitleMemory {
            _heap: heap,
            buffer,
            size,
        })
    }

    /// The buffer over the whole region: byte `n` is the title's byte at
    /// `address + n`.
    pub fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// The region's size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
}
