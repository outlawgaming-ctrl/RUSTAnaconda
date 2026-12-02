//! The title's own memory as a GPU resource, in place (§2.1, §5 step 2):
//! the system RAM tier. A heap is opened over pages the title already owns
//! and one buffer is placed across all of it, so the GPU reads and writes
//! the title's bytes where the title keeps them, with no copy to keep
//! current.
//!
//! [`TitleHeaps`] is a run's set of them: the title's GPU-visible commits,
//! each opened as it is made and mapped by address.

use super::blit::buffer_desc;
use anaconda_memory::{AddressMap, GpuMemory, Placement, ResourceId};
use std::ffi::c_void;
use std::fmt;
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Device3, ID3D12Heap, ID3D12Resource,
    D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, D3D12_RESOURCE_STATE_COMMON,
};
use windows::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};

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

/// The title's GPU-visible memory in a run: each commit opened in place,
/// found by title address.
pub struct TitleHeaps {
    device: ID3D12Device,
    held: Mutex<Held>,
}

/// The opened regions, a region's resource id its index.
#[derive(Default)]
struct Held {
    map: AddressMap,
    regions: Vec<TitleMemory>,
}

impl TitleHeaps {
    /// None yet, opened on `device` as the title commits.
    pub fn new(device: ID3D12Device) -> TitleHeaps {
        TitleHeaps {
            device,
            held: Mutex::default(),
        }
    }

    /// The region and offset behind a title address.
    pub fn find(&self, address: u64) -> Option<Placement> {
        self.held.lock().unwrap().map.find(address)
    }
}

impl fmt::Debug for TitleHeaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = self.held.lock().unwrap();
        f.debug_struct("TitleHeaps")
            .field("regions", &held.regions.len())
            .finish()
    }
}

// shortcut: opening a region makes all of it resident (the title's
// start-up pools, ~4.6 GiB, became resident on the PC though barely
// touched); open each on its first GPU use once step 3 translates GPU
// commands, before step 9 sets a residency budget.
// shortcut: a region the title frees stays opened (the heap then names
// freed pages); unmap it from the console's free call once the title is
// seen to free GPU memory.
impl GpuMemory for TitleHeaps {
    fn commit(&self, address: u64, _len: u64) -> Result<(), String> {
        let at = address as *const c_void;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query only; `info` outlives the call.
        let got =
            unsafe { VirtualQuery(Some(at), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 {
            return Err(format!("no memory at {address:#x}"));
        }
        // A heap opens over a whole allocation, never part of one.
        if info.AllocationBase as u64 != address {
            return Err(format!(
                "inside the allocation at {:p}; only whole allocations open in place",
                info.AllocationBase
            ));
        }
        // SAFETY: the base of a live allocation; the title keeps it while
        // it uses it (see the shortcut above for frees).
        let region = unsafe { TitleMemory::open(&self.device, at) }?;
        let mut held = self.held.lock().unwrap();
        let id = ResourceId(held.regions.len() as u64);
        held.map
            .map(address, region.size(), id, 0)
            .map_err(|e| e.to_string())?;
        held.regions.push(region);
        Ok(())
    }
}
