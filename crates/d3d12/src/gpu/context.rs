//! The adapter (enumerated once, then passed around), the device made on
//! it, and the record of the device's removal.

use super::queue::Queue;
use crate::removal::Removal;
use std::sync::{Arc, Mutex, PoisonError};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug, ID3D12Device,
    ID3D12DeviceRemovedExtendedData, ID3D12DeviceRemovedExtendedDataSettings,
    D3D12_AUTO_BREADCRUMB_NODE, D3D12_DRED_ENABLEMENT_FORCED_ON,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory4, IDXGIFactory6, DXGI_ADAPTER_FLAG_SOFTWARE,
    DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_NOT_FOUND,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
};

/// The feature level the device is made at: the lowest D3D12 has, since the
/// presenter needs no more (port plan, 60 fps: request only the GPU
/// features in use; an unused one held 0.6 GB elsewhere). The title's D3D12
/// mapping raises it when it needs more.
const FEATURE_LEVEL: windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL = D3D_FEATURE_LEVEL_11_0;

/// Most breadcrumb nodes (one per command list) logged from DRED.
const DRED_NODES_LOGGED: usize = 16;

/// Which adapter to make the device on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    /// The fastest hardware adapter that can make a D3D12 device.
    Hardware,
    /// WARP, the software adapter every Windows has: for tests on machines
    /// with no GPU, headless.
    Warp,
}

/// An adapter, enumerated once and passed to whatever makes a device on it
/// (a device removed is made again on the same adapter).
#[derive(Clone)]
pub struct Adapter {
    factory: IDXGIFactory4,
    adapter: IDXGIAdapter1,
    name: String,
    kind: AdapterKind,
}

impl Adapter {
    /// Finds the adapter of `kind`. `debug` makes the DXGI factory a
    /// debug one.
    pub fn enumerate(kind: AdapterKind, debug: bool) -> Result<Adapter, String> {
        let flags = if debug {
            DXGI_CREATE_FACTORY_DEBUG
        } else {
            DXGI_CREATE_FACTORY_FLAGS(0)
        };
        // SAFETY: plain factory creation; the result is an owned interface.
        let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(flags) }
            .map_err(|e| format!("cannot create a DXGI factory: {e}"))?;
        let adapter = match kind {
            // SAFETY: factory is live; WARP is always present on Windows 10+.
            AdapterKind::Warp => unsafe { factory.EnumWarpAdapter::<IDXGIAdapter1>() }
                .map_err(|e| format!("no WARP adapter: {e}"))?,
            AdapterKind::Hardware => hardware_adapter(&factory)?,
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
            name: String::from_utf16_lossy(&desc.Description[..len]),
            kind,
        })
    }

    /// The adapter's name, for the log.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Which kind of adapter it is.
    pub fn kind(&self) -> AdapterKind {
        self.kind
    }

    /// The DXGI factory it came from (swapchains are made with it).
    pub fn factory(&self) -> &IDXGIFactory4 {
        &self.factory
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

/// Turns on the debug layer and DRED, before the device is made.
fn enable_debug() -> Result<(), String> {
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

/// Watches one device for removal and records the first one seen.
pub struct Health {
    device: ID3D12Device,
    debug: bool,
    removal: Mutex<Option<Removal>>,
}

impl Health {
    fn new(device: ID3D12Device, debug: bool) -> Health {
        Health {
            device,
            debug,
            removal: Mutex::new(None),
        }
    }

    /// The device's removal, if it was removed: recorded (and logged, with
    /// DRED's output when the debug switch is on) the first time, at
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
            dred: if self.debug { self.dred() } else { Vec::new() },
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

    /// DRED's breadcrumbs (the last operation of each command list the GPU
    /// was in) and page fault address.
    fn dred(&self) -> Vec<String> {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData>() else {
            return vec!["DRED: not available on this device".into()];
        };
        let mut out = Vec::new();
        // SAFETY: DRED's output is valid while the device lives; every node
        // pointer is followed only while non-null, at most
        // DRED_NODES_LOGGED times.
        unsafe {
            if let Ok(crumbs) = dred.GetAutoBreadcrumbsOutput() {
                let mut node: *const D3D12_AUTO_BREADCRUMB_NODE = crumbs.pHeadAutoBreadcrumbNode;
                while !node.is_null() && out.len() < DRED_NODES_LOGGED {
                    let n = &*node;
                    let done = if n.pLastBreadcrumbValue.is_null() {
                        0
                    } else {
                        *n.pLastBreadcrumbValue
                    };
                    let last = (done < n.BreadcrumbCount && !n.pCommandHistory.is_null())
                        .then(|| (*n.pCommandHistory.add(done as usize)).0);
                    out.push(format!(
                        "DRED: command list at {} of {} operations, next op {last:?}",
                        done, n.BreadcrumbCount
                    ));
                    node = n.pNext;
                }
            }
            if let Ok(fault) = dred.GetPageFaultAllocationOutput() {
                if fault.PageFaultVA != 0 {
                    out.push(format!("DRED: page fault at {:#x}", fault.PageFaultVA));
                }
            }
        }
        out
    }
}

/// A device on an adapter, its direct queue (with the queue's submitter
/// thread and timeline fence), and its removal record. Shared as an `Arc`
/// by whoever draws with it; nothing here is a static.
pub struct GpuContext {
    adapter: Adapter,
    device: ID3D12Device,
    queue: Queue,
    health: Arc<Health>,
    debug: bool,
}

impl GpuContext {
    /// Makes a device on `adapter`, with the debug layer and DRED when
    /// `debug` (the [`crate::options::DEBUG_SWITCH`] switch).
    pub fn new(adapter: &Adapter, debug: bool) -> Result<GpuContext, String> {
        if debug {
            enable_debug()?;
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the adapter is live; out pointer to a local Option.
        unsafe { D3D12CreateDevice(&adapter.adapter, FEATURE_LEVEL, &mut device) }
            .map_err(|e| format!("cannot make a D3D12 device on {}: {e}", adapter.name))?;
        let device = device.ok_or("D3D12CreateDevice gave no device")?;
        let health = Arc::new(Health::new(device.clone(), debug));
        let queue = Queue::new(&device, health.clone())?;
        Ok(GpuContext {
            adapter: adapter.clone(),
            device,
            queue,
            health,
            debug,
        })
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

    /// Whether the debug layer is on.
    pub fn debug(&self) -> bool {
        self.debug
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
