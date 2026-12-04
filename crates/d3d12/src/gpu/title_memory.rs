//! The title's own memory as a GPU resource, in place (§2.1, §5 step 2):
//! the system RAM tier. A heap is opened over pages the title already owns
//! and one buffer is placed across all of it, so the GPU reads and writes
//! the title's bytes where the title keeps them, with no copy to keep
//! current.
//!
//! [`TitleHeaps`] is a run's set of them: the title's GPU-visible commits,
//! mapped by address as they are made and opened on the GPU's first use of
//! each (§2.5), as opening one makes all of it resident. With
//! `ANACONDA_DRAW_REPLAY` it also owns the replayer of the title's recorded
//! lists (docs/shader-draw-form.md §9.6).

use super::blit::buffer_desc;
use super::context::GpuContext;
use super::draw::DrawPipelines;
use super::replay::{Replayer, Resolve};
use crate::options::Opening;
use anaconda_memory::list::replay::{refuse_all, Executed};
use anaconda_memory::list::Recording;
use anaconda_memory::{AddressMap, DrawPipeline, GpuMemory, Placement, ResourceId};
use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, Mutex};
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

/// The title's GPU-visible memory in a run: each commit mapped by title
/// address, and opened in place when [`Opening`] says; and, when asked
/// for, the draw pipelines that read it.
pub struct TitleHeaps {
    device: ID3D12Device,
    opening: Opening,
    held: Mutex<Held>,
    /// The draw pipelines made as the title makes graphics pipelines
    /// (`ANACONDA_DRAW_PIPELINES`), shared with the replay's resolver.
    draws: Option<Arc<Mutex<DrawPipelines>>>,
    /// The replayer of the title's command lists, which are recorded when
    /// there is one (`ANACONDA_DRAW_REPLAY`). The last field: it keeps the
    /// GPU's queue alive, and so drops after everything made on the device.
    /// The lock is held for a whole execute, its fence wait included, so
    /// executes run one at a time in call order; it is taken before `held`
    /// or `draws`, never after.
    replay: Option<Mutex<Replayer>>,
}

/// The committed regions, a region's resource id its index.
#[derive(Default)]
struct Held {
    map: AddressMap,
    regions: Vec<Region>,
}

impl Held {
    /// How many regions are open, and so resident.
    fn opened(&self) -> usize {
        self.regions.iter().filter(|r| r.opened.is_some()).count()
    }
}

/// One whole title allocation the GPU may use.
struct Region {
    base: u64,
    /// The bytes mapped at `base`.
    len: u64,
    /// The heap over it, once opened.
    opened: Option<TitleMemory>,
}

impl Region {
    /// The buffer over the region, opening it on `device` the first time.
    fn buffer(&mut self, device: &ID3D12Device) -> Result<&ID3D12Resource, String> {
        if self.opened.is_none() {
            // SAFETY: the base of a whole allocation, checked at commit; the
            // title keeps it while it uses it (see the shortcut on frees).
            let memory = unsafe { TitleMemory::open(device, self.base as *const c_void) }?;
            // The address map was made from the query at commit; a heap
            // shorter than that would leave mapped addresses past its end.
            if memory.size() < self.len {
                return Err(format!(
                    "the heap over {:#x} holds {:#x} bytes, fewer than the {:#x} committed",
                    self.base,
                    memory.size(),
                    self.len
                ));
            }
            self.opened = Some(memory);
        }
        Ok(self.opened.as_ref().expect("opened above").buffer())
    }
}

impl TitleHeaps {
    /// None yet, opened on `device` on the GPU's first use of each.
    pub fn new(device: ID3D12Device) -> TitleHeaps {
        TitleHeaps::with_opening(device, Opening::default())
    }

    /// None yet, opened on `device` when `opening` says.
    pub fn with_opening(device: ID3D12Device, opening: Opening) -> TitleHeaps {
        TitleHeaps {
            device,
            opening,
            held: Mutex::default(),
            draws: None,
            replay: None,
        }
    }

    /// These heaps, making draw pipelines in `pipelines` when the title
    /// makes graphics pipelines (`ANACONDA_DRAW_PIPELINES`). `pipelines`
    /// must be on the heaps' device.
    pub fn with_draw_pipelines(mut self, pipelines: Arc<Mutex<DrawPipelines>>) -> TitleHeaps {
        self.draws = Some(pipelines);
        self
    }

    /// These heaps, with the title's command lists recorded and replayed
    /// on `gpu`'s queue (`ANACONDA_DRAW_REPLAY`), `resolve` naming what a
    /// recording does not. `gpu` must be the context of the heaps' device:
    /// a replayed draw reads the memory opened on it.
    pub fn with_draw_replay(
        mut self,
        gpu: Arc<GpuContext>,
        resolve: Box<dyn Resolve>,
    ) -> Result<TitleHeaps, String> {
        if gpu.device() != &self.device {
            return Err("the replay context is on another device than the title's heaps".into());
        }
        self.replay = Some(Mutex::new(Replayer::new(gpu, resolve)?));
        Ok(self)
    }

    /// The region and offset behind a title address. Opens nothing.
    pub fn find(&self, address: u64) -> Option<Placement> {
        self.held.lock().unwrap().map.find(address)
    }

    /// For the GPU's use of a title address: the buffer over its region and
    /// the offset in it, the region opened (made resident) if this is its
    /// first use, or `None` when no commit holds the address.
    pub fn use_at(&self, address: u64) -> Result<Option<(ID3D12Resource, u64)>, String> {
        let mut held = self.held.lock().unwrap();
        let Some(at) = held.map.find(address) else {
            return Ok(None);
        };
        let region = &mut held.regions[at.resource.0 as usize];
        Ok(Some((region.buffer(&self.device)?.clone(), at.offset)))
    }

    /// How many regions are open, and so resident.
    pub fn opened(&self) -> usize {
        self.held.lock().unwrap().opened()
    }
}

impl fmt::Debug for TitleHeaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let held = self.held.lock().unwrap();
        f.debug_struct("TitleHeaps")
            .field("opening", &self.opening)
            .field("regions", &held.regions.len())
            .field("opened", &held.opened())
            .finish()
    }
}

// shortcut: a region the title frees stays mapped, and opened if it was
// (the heap then names freed pages); unmap it from the console's free call
// once the title is seen to free GPU memory.
impl GpuMemory for TitleHeaps {
    fn commit(&self, address: u64, _len: u64) -> Result<(), String> {
        // Refused here, as when every commit opened at once, rather than
        // only at the GPU's first use: the device cannot open any.
        self.device
            .cast::<ID3D12Device3>()
            .map_err(|e| format!("the device cannot open heaps over existing memory: {e}"))?;
        let len = allocation_len(address)?;
        let mut region = Region {
            base: address,
            len,
            opened: None,
        };
        if self.opening == Opening::AtCommit {
            region.buffer(&self.device)?;
        }
        let mut held = self.held.lock().unwrap();
        let id = ResourceId(held.regions.len() as u64);
        held.map
            .map(address, len, id, 0)
            .map_err(|e| e.to_string())?;
        held.regions.push(region);
        Ok(())
    }

    fn region(&self, address: u64) -> Option<(u64, u64)> {
        let held = self.held.lock().unwrap();
        let at = held.map.find(address)?;
        let region = &held.regions[at.resource.0 as usize];
        Some((region.base, region.len))
    }

    fn draw_pipeline(&self, pipeline: &DrawPipeline<'_>) -> Option<Result<usize, String>> {
        let draws = self.draws.as_ref()?;
        Some(draws.lock().unwrap().make(pipeline))
    }

    fn makes_draw_pipelines(&self) -> bool {
        self.draws.is_some()
    }

    fn replays_lists(&self) -> bool {
        self.replay.is_some()
    }

    fn execute(&self, lists: &[&Recording]) -> Executed {
        match &self.replay {
            // A panic inside an execute poisons the lock, as for `held`:
            // the next execute then panics too rather than replay on a
            // host list left half recorded.
            Some(replayer) => replayer.lock().unwrap().execute(lists),
            None => refuse_all(lists),
        }
    }
}

/// The bytes of the whole allocation that starts at `address`, as the heap
/// opened over it spans: every run of pages that shares its base.
fn allocation_len(address: u64) -> Result<u64, String> {
    let mut len = 0u64;
    loop {
        let at = address.wrapping_add(len) as *const c_void;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query only; `info` outlives the call.
        let got =
            unsafe { VirtualQuery(Some(at), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.AllocationBase as u64 != address {
            break;
        }
        len += info.RegionSize as u64;
    }
    if len == 0 {
        // A heap opens over a whole allocation, never part of one.
        return Err(format!(
            "no allocation starts at {address:#x}; only whole allocations open in place"
        ));
    }
    Ok(len)
}
