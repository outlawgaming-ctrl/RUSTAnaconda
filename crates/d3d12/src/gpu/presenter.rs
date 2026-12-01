//! The D3D12 presenter (port plan C8): a flip-model swapchain
//! (`FLIP_DISCARD`) in a non-sRGB format, frame latency 2 through the
//! swapchain's waitable object (blocked on before each frame, never spun
//! on), tearing as a mode of its own, and a CPU frame drawn into the back
//! buffer through the upload ring and a letterboxed GPU blit, with no
//! readback. Presents are made on the window's thread, never waited for
//! on another (see [`super::queue`]). A resize remakes the back buffers; a
//! removed device is recorded with its reason, everything made on it is
//! released, and the device, swapchain and renderer are made again on the
//! same adapter (found again when DXGI says it is stale).

use super::blit::{Target, FRAME_FORMAT};
use super::context::{Adapter, GpuContext};
use super::event::{wait_watched, Event};
use super::render::Renderer;
use crate::options::{Options, SyncMode};
use crate::removal::{present_outcome, PresentOutcome};
use crate::watch::UNFINISHED;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_window::{Image, MakePresenter, Presenter};
use std::sync::Arc;
use windows::core::{Interface, BOOL};
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Resource, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_ALPHA_MODE_IGNORE, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    IDXGIFactory5, IDXGISwapChain3, DXGI_FEATURE_PRESENT_ALLOW_TEARING, DXGI_MWA_NO_ALT_ENTER,
    DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT,
};
use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
use winit::window::Window;

/// Frames the CPU may queue ahead of the display (RustXenon's
/// `desired_maximum_frame_latency`): one shown, one waiting.
const FRAME_LATENCY: u32 = 2;

/// Back buffers: one per frame queued, and one being drawn.
const BACK_BUFFERS: u32 = FRAME_LATENCY + 1;

/// How often a frame still waiting on the swapchain's waitable object is
/// logged and the device checked for removal. The frame keeps waiting: a
/// timeout that let it go on would hide what stalled the display (coding
/// rule 21).
const WAITABLE_CHECK: std::time::Duration = UNFINISHED;

/// Vertical blanks a vsync present waits; a tearing one waits none.
const VSYNC_INTERVAL: u32 = 1;
const TEARING_INTERVAL: u32 = 0;

/// The window's native handle.
fn hwnd(window: &Window) -> Result<HWND, String> {
    let handle = window
        .window_handle()
        .map_err(|e| format!("the window has no handle: {e}"))?;
    match handle.as_raw() {
        RawWindowHandle::Win32(h) => Ok(HWND(h.hwnd.get() as *mut std::ffi::c_void)),
        other => Err(format!("not a Win32 window: {other:?}")),
    }
}

/// Whether the display can tear (flip model, windowed or borderless).
fn tearing_supported(adapter: &Adapter) -> bool {
    let Ok(factory) = adapter.factory().cast::<IDXGIFactory5>() else {
        return false;
    };
    let mut allow = BOOL(0);
    // SAFETY: the out pointer is a local BOOL of the size passed.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            &mut allow as *mut BOOL as *mut std::ffi::c_void,
            std::mem::size_of::<BOOL>() as u32,
        )
    };
    asked.is_ok() && allow.as_bool()
}

/// A swapchain, its waitable object and its back buffers' views.
struct Swap {
    chain: IDXGISwapChain3,
    /// Signalled when the display can take another frame; closed on drop.
    waitable: Event,
    rtv_heap: ID3D12DescriptorHeap,
    rtv_step: usize,
    buffers: Vec<ID3D12Resource>,
    width: u32,
    height: u32,
    flags: DXGI_SWAP_CHAIN_FLAG,
}

impl Swap {
    fn new(
        gpu: &GpuContext,
        window: HWND,
        width: u32,
        height: u32,
        tearing: bool,
    ) -> Result<Swap, String> {
        let flags = if tearing {
            DXGI_SWAP_CHAIN_FLAG(
                DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0
                    | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0,
            )
        } else {
            DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
        };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            // Frame bytes are shown as they are, as the CPU path shows
            // them: no conversion from sRGB on the way out.
            Format: FRAME_FORMAT,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BACK_BUFFERS,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: flags.0 as u32,
        };
        let factory = gpu.adapter().factory();
        // SAFETY: the queue, window and desc are live for the call.
        let chain =
            unsafe { factory.CreateSwapChainForHwnd(gpu.queue().raw(), window, &desc, None, None) }
                .map_err(|e| format!("cannot create the swapchain: {e}"))?
                .cast::<IDXGISwapChain3>()
                .map_err(|e| format!("the swapchain is older than IDXGISwapChain3: {e}"))?;
        // SAFETY: the factory and window are live. Full screen is the
        // window's own borderless kind; DXGI's exclusive mode stays off.
        unsafe { factory.MakeWindowAssociation(window, DXGI_MWA_NO_ALT_ENTER) }
            .map_err(|e| format!("cannot keep Alt+Enter from the swapchain: {e}"))?;
        // SAFETY: the swapchain was made with the waitable flag.
        let waitable = unsafe {
            chain
                .SetMaximumFrameLatency(FRAME_LATENCY)
                .map_err(|e| format!("cannot set the frame latency: {e}"))?;
            Event::from_owned(chain.GetFrameLatencyWaitableObject())?
        };
        let heap = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: BACK_BUFFERS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        let device = gpu.device();
        // SAFETY: the device is live; heap outlives the call.
        let rtv_heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap) }
            .map_err(|e| format!("cannot create the back buffers' RTV heap: {e}"))?;
        // SAFETY: the device is live.
        let rtv_step =
            unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) }
                as usize;
        let mut swap = Swap {
            chain,
            waitable,
            rtv_heap,
            rtv_step,
            buffers: Vec::new(),
            width,
            height,
            flags,
        };
        swap.fetch_buffers(gpu)?;
        Ok(swap)
    }

    /// The back buffers and a view of each.
    fn fetch_buffers(&mut self, gpu: &GpuContext) -> Result<(), String> {
        self.buffers = (0..BACK_BUFFERS)
            .map(|i| {
                // SAFETY: i is below the swapchain's buffer count.
                unsafe { self.chain.GetBuffer::<ID3D12Resource>(i) }
                    .map_err(|e| format!("cannot get back buffer {i}: {e}"))
            })
            .collect::<Result<_, _>>()?;
        for (i, buffer) in self.buffers.iter().enumerate() {
            // SAFETY: the buffer and heap are live; i is inside the heap.
            unsafe {
                gpu.device()
                    .CreateRenderTargetView(buffer, None, self.rtv(i))
            };
        }
        Ok(())
    }

    /// The view of back buffer `i`.
    fn rtv(&self, i: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: the heap is live.
        let start = unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + i * self.rtv_step,
        }
    }

    /// Back buffers of `width` x `height`, once the GPU has finished with
    /// the old ones.
    fn resize(&mut self, gpu: &GpuContext, width: u32, height: u32) -> Result<(), String> {
        gpu.queue().wait_idle()?;
        // Every reference to the old buffers goes before ResizeBuffers.
        self.buffers.clear();
        // SAFETY: no back buffer is referenced now (cleared above, and the
        // GPU is idle).
        unsafe {
            self.chain
                .ResizeBuffers(BACK_BUFFERS, width, height, FRAME_FORMAT, self.flags)
        }
        .map_err(|e| format!("cannot resize the swapchain to {width}x{height}: {e}"))?;
        self.width = width;
        self.height = height;
        self.fetch_buffers(gpu)
    }
}

/// What is made on one device. Dropped together, in field order: the
/// swapchain, then the renderer, then the context, so that nothing holds
/// a removed device when it is made again.
struct OnDevice {
    /// Made with the first frame, at the window's size then.
    swap: Option<Swap>,
    renderer: Renderer,
    gpu: Arc<GpuContext>,
}

impl OnDevice {
    fn new(gpu: Arc<GpuContext>) -> Result<OnDevice, String> {
        Ok(OnDevice {
            swap: None,
            renderer: Renderer::new(&gpu, BACK_BUFFERS as usize)?,
            gpu,
        })
    }
}

/// Presents frames in a window through D3D12.
pub struct D3D12Presenter {
    /// Kept so the window, and so `hwnd`, outlives the swapchain.
    _window: Arc<Window>,
    hwnd: HWND,
    /// Presents tear: asked for and the display can.
    tearing: bool,
    /// None only after a device could not be made again: every present
    /// then fails, and the window goes back to the CPU.
    on: Option<OnDevice>,
}

impl D3D12Presenter {
    /// A presenter for `window` on a new device on `adapter`. Tearing asked
    /// for where the display cannot is counted as
    /// [`Hatch::TearingUnsupported`] in `hatches`, and presents wait for
    /// the vertical blank instead.
    pub fn new(
        window: Arc<Window>,
        adapter: Adapter,
        options: Options,
        hatches: &HatchTally,
    ) -> Result<D3D12Presenter, String> {
        let hwnd = hwnd(&window)?;
        let tearing = options.sync == SyncMode::Tearing
            && {
                let can = tearing_supported(&adapter);
                if !can {
                    eprintln!("d3d12: tearing asked for, but the display cannot tear: presents wait for the vertical blank");
                    hatches.add(Hatch::TearingUnsupported);
                }
                can
            };
        let on = OnDevice::new(Arc::new(GpuContext::new(&adapter)?))?;
        eprintln!(
            "d3d12: frames presented on {} ({}, frame latency {FRAME_LATENCY})",
            adapter.name(),
            if tearing { "tearing" } else { "vsync" },
        );
        Ok(D3D12Presenter {
            _window: window,
            hwnd,
            tearing,
            on: Some(on),
        })
    }

    /// The sync interval and flags presents meet the display with.
    fn present_mode(&self) -> (u32, DXGI_PRESENT) {
        if self.tearing {
            (TEARING_INTERVAL, DXGI_PRESENT_ALLOW_TEARING)
        } else {
            (VSYNC_INTERVAL, DXGI_PRESENT(0))
        }
    }

    /// One present; an error the caller checks for a removed device.
    fn try_present(&mut self, frame: &Image, width: u32, height: u32) -> Result<bool, String> {
        let (sync_interval, flags) = self.present_mode();
        let on = self
            .on
            .as_mut()
            .ok_or("no D3D12 device: it was removed and could not be made again")?;
        let swap = match on.swap.as_mut() {
            Some(s) => {
                if (s.width, s.height) != (width, height) {
                    s.resize(&on.gpu, width, height)?;
                }
                s
            }
            None => on
                .swap
                .insert(Swap::new(&on.gpu, self.hwnd, width, height, self.tearing)?),
        };
        // Frame latency: block until the display can take another frame,
        // however long that is, unless the device is gone.
        let health = on.gpu.health();
        wait_watched(&[swap.waitable.handle()], WAITABLE_CHECK, || {
            eprintln!(
                "d3d12: the display has taken no frame for {WAITABLE_CHECK:?}: still waiting"
            );
            match health.check("the swapchain's waitable object") {
                Some(r) => Err(r.to_string()),
                None => Ok(()),
            }
        })?;
        // SAFETY: the swapchain is live; only this thread uses it.
        let index = unsafe { swap.chain.GetCurrentBackBufferIndex() } as usize;
        let buffer = swap
            .buffers
            .get(index)
            .ok_or_else(|| format!("back buffer {index} of {}", swap.buffers.len()))?
            .clone();
        let target = Target {
            resource: &buffer,
            rtv: swap.rtv(index),
            width,
            height,
        };
        // On the queue when this returns: the present below follows it.
        on.renderer.draw(&on.gpu, frame, &target, true)?;
        // Made here, on the window's thread, never waited for elsewhere.
        // SAFETY: the swapchain is live; only this thread uses it.
        let code = unsafe { swap.chain.Present(sync_interval, flags) };
        match present_outcome(code.0 as u32) {
            PresentOutcome::Shown => Ok(true),
            PresentOutcome::Hidden => Ok(false),
            PresentOutcome::DeviceLost | PresentOutcome::Failed => Err(format!(
                "present failed: {}",
                windows::core::Error::from_hresult(code)
            )),
        }
    }

    /// Makes the device, swapchain and renderer again after the device was
    /// removed: everything made on the removed device is released first
    /// ([`GpuContext::remake`]).
    fn rebuild(&mut self) -> Result<(), String> {
        let OnDevice {
            swap,
            renderer,
            gpu,
        } = self.on.take().ok_or("no device to make again")?;
        // The swapchain first: it lets go of the window too, before a new
        // one is made for it.
        drop(swap);
        drop(renderer);
        let gpu = Arc::new(GpuContext::remake(gpu)?);
        eprintln!("d3d12: device made again on {}", gpu.adapter().name());
        self.on = Some(OnDevice::new(gpu)?);
        Ok(())
    }
}

impl Presenter for D3D12Presenter {
    fn present(&mut self, frame: &Image, width: u32, height: u32) -> Result<bool, String> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        match self.try_present(frame, width, height) {
            Ok(shown) => Ok(shown),
            Err(e) => {
                // A removed device (recorded with its reason by the check)
                // is made again; this frame is not shown. Anything else is
                // the window's to handle.
                let removed = self
                    .on
                    .as_ref()
                    .and_then(|on| on.gpu.health().check("a present"));
                if removed.is_none() {
                    return Err(e);
                }
                self.rebuild()?;
                Ok(false)
            }
        }
    }

    fn follow_refresh(&mut self, _refresh_mhz: u32) {
        // The waitable object follows the display's own refresh, wherever
        // the window is: nothing to set.
    }
}

impl Drop for D3D12Presenter {
    fn drop(&mut self) {
        // The back buffers may still be read by the GPU or the display.
        if let Some(on) = &self.on {
            if let Err(e) = on.gpu.queue().wait_idle() {
                eprintln!("d3d12: presenter release: {e}");
            }
        }
    }
}

/// Builds the D3D12 presenter on the window's thread, for
/// [`anaconda_window::Link::attach`].
pub fn make_presenter(
    adapter: Adapter,
    options: Options,
    hatches: Arc<HatchTally>,
) -> MakePresenter {
    Box::new(move |window| {
        D3D12Presenter::new(window, adapter, options, &hatches)
            .map(|p| Box::new(p) as Box<dyn Presenter>)
    })
}
