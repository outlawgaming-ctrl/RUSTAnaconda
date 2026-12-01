//! A present target with no swapchain and no window: a render target
//! texture frames are drawn into exactly as into a swapchain's back buffer.
//! Tests use it on WARP, headless; they read it back themselves (the
//! presenter never reads back).

use super::blit::{committed, texture_desc, Target, FRAME_FORMAT};
use super::context::GpuContext;
use super::render::Renderer;
use crate::placement::Placement;
use anaconda_window::Image;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Resource, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT,
};

/// Frames in flight on an offscreen target: one is drawn while the one
/// before may still be read.
const OFFSCREEN_FRAMES: usize = 2;

/// A render target texture and what draws into it.
pub struct Offscreen {
    gpu: Arc<GpuContext>,
    texture: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    width: u32,
    height: u32,
    renderer: Renderer,
}

impl Offscreen {
    /// A `width` x `height` target on `gpu`, in the `PRESENT` (`COMMON`)
    /// state between frames.
    pub fn new(gpu: Arc<GpuContext>, width: u32, height: u32) -> Result<Offscreen, String> {
        if width == 0 || height == 0 {
            return Err(format!("offscreen target {width}x{height} is empty"));
        }
        let device = gpu.device();
        let clear = D3D12_CLEAR_VALUE {
            Format: FRAME_FORMAT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                Color: [0.0, 0.0, 0.0, 1.0],
            },
        };
        let texture = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                width,
                height,
                FRAME_FORMAT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_PRESENT,
            Some(&clear),
        )?;
        let heap = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: device is live; heap outlives the call.
        let rtv_heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap) }
            .map_err(|e| format!("cannot create an RTV heap: {e}"))?;
        // SAFETY: the texture and heap are live.
        unsafe {
            device.CreateRenderTargetView(
                &texture,
                None,
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        let renderer = Renderer::new(&gpu, OFFSCREEN_FRAMES)?;
        Ok(Offscreen {
            gpu,
            texture,
            rtv_heap,
            width,
            height,
            renderer,
        })
    }

    /// Draws `frame` letterboxed into the target. Returns the fence value
    /// the GPU reaches once it is drawn, and where the frame went (none:
    /// only the bars).
    pub fn present(&mut self, frame: &Image) -> Result<(u64, Option<Placement>), String> {
        let target = Target {
            resource: &self.texture,
            // SAFETY: the heap is live.
            rtv: unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() },
            width: self.width,
            height: self.height,
        };
        let submitted = self.renderer.draw(&self.gpu, frame, &target, false)?;
        let placed = Placement::of(frame.width, frame.height, self.width, self.height)
            .filter(|_| frame.bytes().is_some());
        Ok((submitted.value, placed))
    }

    /// The target texture, in the `PRESENT` (`COMMON`) state once the
    /// fence value [`Offscreen::present`] gave has passed.
    pub fn texture(&self) -> &ID3D12Resource {
        &self.texture
    }

    /// The GPU it draws on.
    pub fn gpu(&self) -> &Arc<GpuContext> {
        &self.gpu
    }

    /// The target's size.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl Drop for Offscreen {
    fn drop(&mut self) {
        // The texture and the renderer's resources may still be in use.
        if let Err(e) = self.gpu.queue().wait_idle() {
            eprintln!("d3d12: offscreen release: {e}");
        }
    }
}
