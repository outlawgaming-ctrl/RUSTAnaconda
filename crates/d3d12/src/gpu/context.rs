//! The adapter (enumerated once, then passed around), the device made on
//! it, the record of the device's removal, and a device made again after
//! one.

use super::queue::Queue;
use crate::card_memory::{choose, CardMemory, NVIDIA_VENDOR_ID};
use crate::device_memory::{DeviceMemory, UploadHeaps};
use crate::nvapi;
use crate::removal::{
    breadcrumb_lines, cut_walk_line, page_fault_lines, Allocation, Breadcrumbs, Removal,
    BREADCRUMB_RING, DRED_NODES_WALKED,
};
use anaconda_measure::memory::{Segment, VideoMemory};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug, ID3D12Device,
    ID3D12DeviceConfiguration, ID3D12DeviceRemovedExtendedData,
    ID3D12DeviceRemovedExtendedDataSettings, D3D12_AUTO_BREADCRUMB_NODE,
    D3D12_AUTO_BREADCRUMB_OP_BARRIER, D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION,
    D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW, D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW,
    D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW, D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION,
    D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE, D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION,
    D3D12_AUTO_BREADCRUMB_OP_DISPATCH, D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH,
    D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED, D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED,
    D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION, D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT,
    D3D12_AUTO_BREADCRUMB_OP_PRESENT, D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE,
    D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER, D3D12_DRED_ALLOCATION_NODE,
    D3D12_DRED_ALLOCATION_TYPE, D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR,
    D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST, D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE,
    D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE, D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP,
    D3D12_DRED_ALLOCATION_TYPE_FENCE, D3D12_DRED_ALLOCATION_TYPE_HEAP,
    D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE, D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP,
    D3D12_DRED_ALLOCATION_TYPE_RESOURCE, D3D12_DRED_ENABLEMENT_FORCED_ON, D3D12_FEATURE,
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_ARCHITECTURE,
    D3D12_FEATURE_DATA_D3D12_OPTIONS16,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory4, IDXGIFactory6,
    DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_MEMORY_SEGMENT_GROUP,
    DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
    DXGI_QUERY_VIDEO_MEMORY_INFO,
};

/// The feature level the device is made at: the lowest D3D12 has, since the
/// presenter needs no more (port plan, 60 fps: request only the GPU
/// features in use; an unused one held 0.6 GB elsewhere). The title's D3D12
/// mapping raises it when it needs more.
const FEATURE_LEVEL: windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL = D3D_FEATURE_LEVEL_11_0;

/// Which adapter to make the device on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    /// The fastest hardware adapter that can make a D3D12 device.
    Hardware,
    /// WARP, the software adapter every Windows has: for tests on machines
    /// with no GPU, headless. It compiles a pipeline's shaders while a queue
    /// runs its first draw, and crashes when two queues of one device do so
    /// at once: tests that draw on it in parallel take turns
    /// (`tests/warp.rs`).
    Warp,
}

/// An adapter, enumerated once and passed to whatever makes a device on it
/// (a device removed is made again on the same adapter).
#[derive(Clone)]
pub struct Adapter {
    factory: IDXGIFactory4,
    adapter: IDXGIAdapter1,
    /// Finds the same adapter again from a new factory.
    luid: LUID,
    name: String,
    /// Its dedicated memory, as DXGI describes it.
    dedicated: u64,
    /// Its PCI vendor id, as DXGI describes it.
    vendor_id: u32,
    kind: AdapterKind,
    /// The debug layer and DRED are on (turned on before any device).
    debug: bool,
}

impl Adapter {
    /// Finds the adapter of `kind`. `debug` turns on the D3D12 debug layer
    /// and DRED, here, before any device is made: turned on while a device
    /// exists, the debug layer removes it. So call this once per process
    /// with `debug`, before the first device. The process's D3D12 runtime
    /// is chosen before either ([`crate::runtime::selected`]).
    pub fn enumerate(kind: AdapterKind, debug: bool) -> Result<Adapter, String> {
        crate::runtime::selected();
        if debug {
            enable_debug()?;
        }
        Adapter::find(kind, None, debug)
    }

    /// A new factory and in it the adapter of `kind`: the one of `luid`
    /// when given and still there.
    fn find(kind: AdapterKind, luid: Option<LUID>, debug: bool) -> Result<Adapter, String> {
        let flags = if debug {
            DXGI_CREATE_FACTORY_DEBUG
        } else {
            DXGI_CREATE_FACTORY_FLAGS(0)
        };
        // SAFETY: plain factory creation; the result is an owned interface.
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(flags) }
            .map_err(|e| format!("cannot create a DXGI factory: {e}"))?;
        // SAFETY: factory is live; a LUID no longer listed is an error.
        let same = luid.and_then(|l| unsafe { factory.EnumAdapterByLuid::<IDXGIAdapter1>(l) }.ok());
        let adapter = match (same, kind) {
            (Some(a), _) => a,
            // SAFETY: factory is live; WARP is always present on Windows 10+.
            (None, AdapterKind::Warp) => unsafe { factory.EnumWarpAdapter::<IDXGIAdapter1>() }
                .map_err(|e| format!("no WARP adapter: {e}"))?,
            (None, AdapterKind::Hardware) => hardware_adapter(&factory)?,
        };
        // SAFETY: adapter is live.
        let desc = unsafe { adapter.GetDesc1() }.map_err(|e| e.to_string())?;
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        Ok(Adapter {
            factory,
            adapter,
            luid: desc.AdapterLuid,
            name: String::from_utf16_lossy(&desc.Description[..len]),
            dedicated: desc.DedicatedVideoMemory as u64,
            vendor_id: desc.VendorId,
            kind,
            debug,
        })
    }

    /// This adapter when its factory is still current, else the same one
    /// (or, gone, another of its kind) from a new factory: after a driver
    /// update removes the device, the old factory and adapter are stale.
    /// Never turns the debug layer on again.
    fn current(&self) -> Result<Adapter, String> {
        // SAFETY: the factory is live.
        if unsafe { self.factory.IsCurrent() }.as_bool() {
            return Ok(self.clone());
        }
        eprintln!("d3d12: the adapters changed: finding {} again", self.name);
        Adapter::find(self.kind, Some(self.luid), self.debug)
    }

    /// The adapter's name, for the log.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its PCI vendor id (`DXGI_ADAPTER_DESC1::VendorId`).
    pub fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    /// Which kind of adapter it is.
    pub fn kind(&self) -> AdapterKind {
        self.kind
    }

    /// Whether the debug layer and DRED are on.
    pub fn debug(&self) -> bool {
        self.debug
    }

    /// The DXGI factory it came from (swapchains are made with it).
    pub fn factory(&self) -> &IDXGIFactory4 {
        &self.factory
    }

    /// The OS's budget for the process on this adapter and what it uses
    /// now (design §2.5): one cheap call per segment group, never a wait.
    /// `None` when DXGI cannot say (no `IDXGIAdapter3`, or a stale
    /// adapter after a removal).
    pub fn video_memory(&self) -> Option<VideoMemory> {
        let adapter = self.adapter.cast::<IDXGIAdapter3>().ok()?;
        let segment = |group: DXGI_MEMORY_SEGMENT_GROUP| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: the adapter is live; `info` outlives the call. Node 0:
            // the host makes its devices on one node.
            unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
            Some(Segment {
                budget: info.Budget,
                usage: info.CurrentUsage,
            })
        };
        Some(VideoMemory {
            local: segment(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?,
            non_local: segment(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?,
        })
    }
}

/// Fills `data`, the structure of `feature`, from `device`; whether the
/// runtime answered (an older one does not know newer features).
///
/// # Safety
/// `T` is the structure D3D12 defines for `feature`.
unsafe fn feature<T>(device: &ID3D12Device, feature: D3D12_FEATURE, data: &mut T) -> bool {
    // `data` is `T`, outlives the call, and is the feature's structure
    // (the caller's promise).
    device
        .CheckFeatureSupport(
            feature,
            std::ptr::from_mut(data).cast::<c_void>(),
            std::mem::size_of::<T>() as u32,
        )
        .is_ok()
}

/// What `device` on `adapter` says about its memory (step 67.0): the
/// runtime version it runs on (step 67.0a), GPU upload heaps, whether it is
/// UMA, and the budget.
fn device_memory(device: &ID3D12Device, adapter: &Adapter) -> DeviceMemory {
    let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: the structure of D3D12_FEATURE_D3D12_OPTIONS16.
    let upload_heaps =
        match unsafe { feature(device, D3D12_FEATURE_D3D12_OPTIONS16, &mut options16) } {
            false => UploadHeaps::NotReported,
            true if options16.GPUUploadHeapSupported.as_bool() => UploadHeaps::Supported,
            true => UploadHeaps::NotSupported,
        };
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: the structure of D3D12_FEATURE_ARCHITECTURE; node 0.
    let integrated = unsafe { feature(device, D3D12_FEATURE_ARCHITECTURE, &mut architecture) }
        .then(|| architecture.UMA.as_bool());
    let runtime = device
        .cast::<ID3D12DeviceConfiguration>()
        .ok()
        // SAFETY: the interface was just given by a live device.
        .map(|configuration| unsafe { configuration.GetDesc() }.SDKVersion);
    DeviceMemory {
        runtime,
        upload_heaps,
        integrated,
        dedicated: adapter.dedicated,
        video: adapter.video_memory(),
    }
}

/// Whether a device of [`FEATURE_LEVEL`] can be made on `adapter`, without
/// making one.
fn supports_d3d12(adapter: &IDXGIAdapter1) -> bool {
    // SAFETY: a null result pointer asks only whether creation would
    // succeed (documented D3D12CreateDevice behaviour).
    unsafe {
        D3D12CreateDevice(
            adapter,
            FEATURE_LEVEL,
            std::ptr::null_mut::<Option<ID3D12Device>>(),
        )
    }
    .is_ok()
}

/// The first hardware adapter, fastest first where DXGI can order them,
/// that can make a D3D12 device.
fn hardware_adapter(factory: &IDXGIFactory4) -> Result<IDXGIAdapter1, String> {
    let by_speed = factory.cast::<IDXGIFactory6>().ok();
    for index in 0.. {
        // SAFETY: factory is live; an index past the last gives NOT_FOUND.
        let got = unsafe {
            match &by_speed {
                Some(f6) => f6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                ),
                None => factory.EnumAdapters1(index),
            }
        };
        let adapter = match got {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => return Err(format!("cannot list adapter {index}: {e}")),
        };
        // SAFETY: adapter is live.
        let software = unsafe { adapter.GetDesc1() }
            .is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
        if !software && supports_d3d12(&adapter) {
            return Ok(adapter);
        }
    }
    Err("no hardware adapter can make a D3D12 device".into())
}

/// Turns on the debug layer and DRED, before any device is made.
fn enable_debug() -> Result<(), String> {
    // The SDK first, so the debug layer loaded is the SDK's own.
    crate::runtime::selected();
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: out pointer to a local Option.
    unsafe { D3D12GetDebugInterface(&mut debug) }.map_err(|e| {
        format!(
            "{}=1 but no D3D12 debug layer (install Graphics Tools): {e}",
            crate::options::DEBUG_SWITCH
        )
    })?;
    // SAFETY: the interface was just returned.
    unsafe { debug.ok_or("no debug interface")?.EnableDebugLayer() };
    enable_dred()
}

/// Turns on DRED's breadcrumbs and page fault reporting, without the
/// debug layer (docs/shader-draw-form.md §12.4 step 63). The settings are
/// the process's: call it before the device it is wanted on is made. Its
/// output is read at a removal ([`Health::check`]).
pub fn enable_dred() -> Result<(), String> {
    crate::runtime::selected();
    let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
    // SAFETY: out pointer to a local Option.
    unsafe { D3D12GetDebugInterface(&mut dred) }.map_err(|e| format!("no DRED settings: {e}"))?;
    let dred = dred.ok_or("no DRED settings")?;
    // SAFETY: the interface was just returned.
    unsafe {
        dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
    }
    Ok(())
}

/// Turns DRED on when `options` ask for it without the debug layer (whose
/// setup turns it on already), logging whether it is on. Every maker of a
/// device calls it first: D3D12 gives one device per adapter in a process,
/// so a device made before it would leave the switch doing nothing.
pub fn enable_dred_if_asked(options: &crate::Options) {
    if !options.dred || options.debug {
        return;
    }
    match enable_dred() {
        Ok(()) => eprintln!("d3d12: DRED on, without the debug layer"),
        Err(e) => eprintln!(
            "d3d12: {}=1 but {e}; running without DRED",
            crate::options::DRED_SWITCH
        ),
    }
}

/// Watches one device for removal and records the first one seen.
pub struct Health {
    device: ID3D12Device,
    removal: Mutex<Option<Removal>>,
}

impl Health {
    fn new(device: ID3D12Device) -> Health {
        Health {
            device,
            removal: Mutex::new(None),
        }
    }

    /// The device's removal, if it was removed: recorded (and logged, with
    /// DRED's output when DRED was turned on) the first time, at
    /// `seen_at`.
    pub fn check(&self, seen_at: &str) -> Option<Removal> {
        let mut kept = self.removal.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(r) = kept.as_ref() {
            return Some(r.clone());
        }
        // SAFETY: device is live (removed or not, the call is valid).
        let code = match unsafe { self.device.GetDeviceRemovedReason() } {
            Ok(()) => return None,
            Err(e) => e.code().0 as u32,
        };
        let r = Removal {
            code,
            seen_at: seen_at.to_string(),
            // DRED off, its getters fail and nothing is said.
            dred: self.dred(),
        };
        eprintln!("d3d12: {r}");
        *kept = Some(r.clone());
        Some(r)
    }

    /// The removal recorded, if any, without asking the device.
    pub fn recorded(&self) -> Option<Removal> {
        self.removal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// DRED's lines: where each command list the GPU had not finished
    /// stopped, and the page fault with the allocations that held its
    /// address ([`breadcrumb_lines`], [`page_fault_lines`]). With DRED
    /// off, its getters fail and nothing is said.
    fn dred(&self) -> Vec<String> {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData>() else {
            return vec!["DRED: not available on this device".into()];
        };
        let mut out = Vec::new();
        // SAFETY: DRED's output is valid while the device lives; every
        // node pointer is followed only while non-null, and a history is
        // read only up to the ring's length and its node's count.
        unsafe {
            if let Ok(crumbs) = dred.GetAutoBreadcrumbsOutput() {
                let mut lists = Vec::new();
                let mut node: *const D3D12_AUTO_BREADCRUMB_NODE = crumbs.pHeadAutoBreadcrumbNode;
                while let Some(n) = node.as_ref().filter(|_| lists.len() < DRED_NODES_WALKED) {
                    lists.push(breadcrumbs(n));
                    node = n.pNext;
                }
                out.extend(breadcrumb_lines(&lists, &op_name));
                out.extend(cut_walk_line("command lists", lists.len()));
            }
            if let Ok(fault) = dred.GetPageFaultAllocationOutput() {
                let live = allocations(fault.pHeadExistingAllocationNode);
                let freed = allocations(fault.pHeadRecentFreedAllocationNode);
                out.extend(page_fault_lines(fault.PageFaultVA, &live, &freed));
                out.extend(cut_walk_line("live allocations", live.len()));
                out.extend(cut_walk_line("freed allocations", freed.len()));
            }
        }
        out
    }
}

/// One command list's breadcrumbs, copied out of DRED's node `n`; the
/// history only for a list the GPU had not finished.
///
/// # Safety
/// `n` is a node of the output of a live device's DRED.
unsafe fn breadcrumbs(n: &D3D12_AUTO_BREADCRUMB_NODE) -> Breadcrumbs {
    let done = n.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
    let kept = n.BreadcrumbCount.min(BREADCRUMB_RING) as usize;
    let history = if done < n.BreadcrumbCount && !n.pCommandHistory.is_null() {
        std::slice::from_raw_parts(n.pCommandHistory, kept)
            .iter()
            .map(|op| op.0 as u32)
            .collect()
    } else {
        Vec::new()
    };
    Breadcrumbs {
        name: wide_name(n.pCommandListDebugNameW),
        count: n.BreadcrumbCount,
        done,
        history,
    }
}

/// The allocations of DRED's list from `node`, in order, at most
/// [`DRED_NODES_WALKED`].
///
/// # Safety
/// `node` is null or a node of the output of a live device's DRED.
unsafe fn allocations(mut node: *const D3D12_DRED_ALLOCATION_NODE) -> Vec<Allocation> {
    let mut out = Vec::new();
    while let Some(n) = node.as_ref().filter(|_| out.len() < DRED_NODES_WALKED) {
        out.push(Allocation {
            kind: allocation_kind(n.AllocationType),
            name: wide_name(n.ObjectNameW),
        });
        node = n.pNext;
    }
    out
}

/// A debug name DRED gives, if any.
///
/// # Safety
/// `name` is null or a NUL-terminated string that outlives the call.
unsafe fn wide_name(name: PCWSTR) -> Option<String> {
    (!name.is_null()).then(|| name.to_string().unwrap_or_else(|e| e.to_string()))
}

/// The name of a breadcrumb operation the replay records, else its
/// number.
fn op_name(op: u32) -> String {
    let named = [
        (D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED, "DrawInstanced"),
        (
            D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED,
            "DrawIndexedInstanced",
        ),
        (D3D12_AUTO_BREADCRUMB_OP_DISPATCH, "Dispatch"),
        (D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH, "DispatchMesh"),
        (D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT, "ExecuteIndirect"),
        (
            D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION,
            "CopyBufferRegion",
        ),
        (
            D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION,
            "CopyTextureRegion",
        ),
        (D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE, "CopyResource"),
        (
            D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW,
            "ClearRenderTargetView",
        ),
        (
            D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW,
            "ClearDepthStencilView",
        ),
        (
            D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW,
            "ClearUnorderedAccessView",
        ),
        (D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER, "ResourceBarrier"),
        (D3D12_AUTO_BREADCRUMB_OP_BARRIER, "Barrier"),
        (
            D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE,
            "ResolveSubresource",
        ),
        (D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION, "BeginSubmission"),
        (D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION, "EndSubmission"),
        (D3D12_AUTO_BREADCRUMB_OP_PRESENT, "Present"),
    ];
    named
        .iter()
        .find(|(known, _)| known.0 as u32 == op)
        .map_or_else(|| format!("operation {op}"), |(_, name)| name.to_string())
}

/// The name of a DRED allocation's kind, else its number.
fn allocation_kind(kind: D3D12_DRED_ALLOCATION_TYPE) -> String {
    let named = [
        (D3D12_DRED_ALLOCATION_TYPE_RESOURCE, "resource"),
        (D3D12_DRED_ALLOCATION_TYPE_HEAP, "heap"),
        (
            D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP,
            "descriptor heap",
        ),
        (D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE, "pipeline state"),
        (D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST, "command list"),
        (
            D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR,
            "command allocator",
        ),
        (D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE, "command queue"),
        (
            D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE,
            "command signature",
        ),
        (D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP, "query heap"),
        (D3D12_DRED_ALLOCATION_TYPE_FENCE, "fence"),
    ];
    named
        .iter()
        .find(|(known, _)| *known == kind)
        .map_or_else(|| format!("kind {}", kind.0), |(_, name)| name.to_string())
}

/// A device on an adapter, its direct queue (with the queue's submitter
/// thread and timeline fence), and its removal record. Shared as an `Arc`
/// by whoever draws with it; nothing here is a static.
pub struct GpuContext {
    adapter: Adapter,
    device: ID3D12Device,
    queue: Queue,
    health: Arc<Health>,
    /// Whether the adapter is UMA; `None` when the device did not say.
    integrated: Option<bool>,
    /// What the device said about its memory when it was made (step 67.0).
    memory: DeviceMemory,
}

impl GpuContext {
    /// Makes a device on `adapter`, with DRED's output in the removal
    /// record when DRED was turned on before ([`enable_dred`]).
    pub fn new(adapter: &Adapter) -> Result<GpuContext, String> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the adapter is live; out pointer to a local Option.
        unsafe { D3D12CreateDevice(&adapter.adapter, FEATURE_LEVEL, &mut device) }
            .map_err(|e| format!("cannot make a D3D12 device on {}: {e}", adapter.name))?;
        let device = device.ok_or("D3D12CreateDevice gave no device")?;
        let memory = device_memory(&device, adapter);
        eprintln!("{memory}");
        let health = Arc::new(Health::new(device.clone()));
        let queue = Queue::new(&device, health.clone())?;
        Ok(GpuContext {
            adapter: adapter.clone(),
            device,
            queue,
            health,
            integrated: memory.integrated,
            memory,
        })
    }

    /// Makes the context again after its device was removed. `old` must be
    /// the last reference to the context, and whatever was made on its
    /// device must be released already: D3D12 makes one device per adapter
    /// in a process, so while anything holds the removed one, a new device
    /// on the adapter is that removed one again. The adapter is found again
    /// when DXGI says it is stale; the debug layer is not turned on again
    /// (that would remove the new device).
    pub fn remake(old: Arc<GpuContext>) -> Result<GpuContext, String> {
        let old = Arc::into_inner(old).ok_or(
            "the removed device's context is still shared: a new device would be the removed one",
        )?;
        let adapter = old.adapter.clone();
        // The queue's threads, the fence and the device go here.
        drop(old);
        let gpu = GpuContext::new(&adapter.current()?)?;
        if let Some(r) = gpu.health.check("a device made again") {
            return Err(format!(
                "the device made again is the removed one ({r}): something made on it is still held"
            ));
        }
        Ok(gpu)
    }

    /// The adapter the device is on.
    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }

    /// The device.
    pub fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// The direct queue: submissions go through its submitter thread.
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// The device's removal record.
    pub fn health(&self) -> &Health {
        &self.health
    }

    /// The device's removal record, shared, for a timeline of its own.
    pub(crate) fn shared_health(&self) -> Arc<Health> {
        Arc::clone(&self.health)
    }

    /// Whether the debug layer is on.
    pub fn debug(&self) -> bool {
        self.adapter.debug
    }

    /// Whether the device makes GPU upload heaps: card memory the CPU
    /// writes through a mapped pointer (design §2.1, step 67.0).
    pub fn gpu_upload_heaps(&self) -> bool {
        self.memory.upload_heaps == UploadHeaps::Supported
    }

    /// Which card memory the CPU can write on this device
    /// (docs/shader-draw-form.md §12.4 step 67.14). Loads the vendor's
    /// library only where the device makes no GPU upload heaps and
    /// `vendor_on` (`ANACONDA_NVAPI_CPU_VIDMEM`) and the adapter is that
    /// vendor's; no other device is ever handed to it.
    pub fn card_memory(&self, vendor_on: bool) -> CardMemory {
        let vendor_adapter = self.adapter.vendor_id() == NVIDIA_VENDOR_ID;
        choose(self.memory.upload_heaps, vendor_on, vendor_adapter, || {
            nvapi::loaded()?.vidmem(&self.device)
        })
    }

    /// What the device said about its memory when it was made: its budget
    /// as it was then.
    pub fn memory(&self) -> &DeviceMemory {
        &self.memory
    }

    /// Whether the adapter is UMA (an integrated GPU, or WARP), its card
    /// memory system memory; `None` when the device did not say.
    pub fn integrated(&self) -> Option<bool> {
        self.integrated
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        // Resources made on the device may still be read by the GPU: wait
        // for all of it (a removed device's fence completes at once).
        if let Err(e) = self.queue.wait_idle() {
            eprintln!("d3d12: on release: {e}");
        }
    }
}
