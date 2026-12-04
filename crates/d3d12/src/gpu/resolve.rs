//! The first resolver a run uses (first-draw PR K,
//! docs/shader-draw-form.md §9.6, §9.9 step 11), behind
//! `ANACONDA_DRAW_RESOLVE`: it names the host pipeline of each listed
//! description, makes a host texture for each title resource a target view
//! or a barrier names, and the views over them. It names no shader inputs
//! yet ([`Resolve::arguments`] stays `None`: which root argument feeds which
//! SGPR is not established), so every draw is still refused, for
//! [`Unresolved::Arguments`]; clears and barriers are made.
//!
//! A host texture is the host's own, not placed over the title's memory:
//! a render target is GPU-owned (§2.3) and the title's bytes there are in
//! the console's layout. It is made at the first view that names its
//! resource, from the resource description that view carries, in the
//! state the title's barriers left it in (a barrier before then is only
//! noted, [`Held::NotYet`]), or else in the render target or depth write
//! state. Each is logged with its title address and size.

use super::blit::committed;
use super::draw::DrawPipelines;
use super::replay::{Held, Pipeline, Resolve};
use anaconda_memory::list::barrier::{STATE_DEPTH_WRITE, STATE_RENDER_TARGET};
use anaconda_memory::list::replay::{Barrier, Unresolved};
use anaconda_memory::list::target::{
    Target, TargetKind, TargetView, DSV_TEXTURE2DARRAY, RTV_TEXTURE2D,
};
use anaconda_memory::Descriptions;
use anaconda_texture::{Description, DESCRIPTION_BYTES};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Device, ID3D12Resource, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DEPTH_STENCIL_VIEW_DESC_0, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DSV_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RENDER_TARGET_VIEW_DESC_0, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_STATES, D3D12_RTV_DIMENSION_TEXTURE2D, D3D12_TEX2D_ARRAY_DSV, D3D12_TEX2D_DSV,
    D3D12_TEX2D_RTV, D3D12_TEXTURE_LAYOUT_UNKNOWN,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

/// Views each kind's heap holds: run 86 logged 256 render target and 256
/// depth views made by the title.
// shortcut: a fixed heap; once it is full a new view is refused (logged
// once, the draw or clear refused for its target); grow it when a run fills
// it.
const VIEWS_MAX: u32 = 1024;

// The views the resolver makes must be the ones the decode takes.
const _: () = {
    assert!(RTV_TEXTURE2D == D3D12_RTV_DIMENSION_TEXTURE2D.0 as u32);
    assert!(DSV_TEXTURE2DARRAY == D3D12_DSV_DIMENSION_TEXTURE2DARRAY.0 as u32);
};

/// The run's resolver: see the module docs.
pub struct Resolver {
    device: ID3D12Device,
    /// The run's draw pipelines, shared with the heaps that make them at
    /// creation (`ANACONDA_DRAW_PIPELINES`), so a pipeline is made once.
    pipelines: Arc<Mutex<DrawPipelines>>,
    descriptions: Box<dyn Descriptions>,
    /// The description numbers whose draws get a pipeline.
    listed: BTreeSet<usize>,
    made: Mutex<Made>,
}

/// What the resolver has made, and noted.
struct Made {
    /// Each title resource object's host texture, or `None` once making it
    /// failed (logged once).
    resources: HashMap<u64, Option<HostTexture>>,
    /// The state the title's barriers left a resource in before its host
    /// texture is made.
    noted: HashMap<u64, u32>,
    views: HashMap<TargetView, D3D12_CPU_DESCRIPTOR_HANDLE>,
    render_targets: Views,
    depths: Views,
}

/// A host texture made for a title resource.
struct HostTexture {
    resource: ID3D12Resource,
    /// The kind of view it was made for: a texture allows render targets
    /// or depth, never both.
    kind: TargetKind,
    /// The title's description it was made from.
    desc: [u8; DESCRIPTION_BYTES],
}

/// One kind's descriptor heap and how much of it is used.
struct Views {
    /// Keeps the handles valid.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    increment: usize,
    used: u32,
    /// Whether a view was refused for want of room, which is logged once.
    full: bool,
}

impl Views {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> Result<Views, String> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: VIEWS_MAX,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: the device is live; desc outlives the call.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }
            .map_err(|e| format!("cannot create a {kind:?} heap: {e}"))?;
        Ok(Views {
            // SAFETY: the heap is live.
            start: unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr,
            // SAFETY: the device is live.
            increment: unsafe { device.GetDescriptorHandleIncrementSize(kind) } as usize,
            _heap: heap,
            used: 0,
            full: false,
        })
    }

    /// The next free handle, or `None` when the heap is full (logged
    /// once).
    fn next(&mut self) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if self.used == VIEWS_MAX {
            if !self.full {
                eprintln!("[graphics] resolve: all {VIEWS_MAX} views of a kind are used");
                self.full = true;
            }
            return None;
        }
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + self.used as usize * self.increment,
        };
        self.used += 1;
        Some(handle)
    }
}

impl Resolver {
    /// A resolver on `device` that names the pipelines of the `listed`
    /// descriptions from `descriptions`, through `pipelines`.
    pub fn new(
        device: ID3D12Device,
        pipelines: Arc<Mutex<DrawPipelines>>,
        descriptions: Box<dyn Descriptions>,
        listed: BTreeSet<usize>,
    ) -> Result<Resolver, String> {
        let made = Made {
            resources: HashMap::new(),
            noted: HashMap::new(),
            views: HashMap::new(),
            render_targets: Views::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)?,
            depths: Views::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)?,
        };
        Ok(Resolver {
            device,
            pipelines,
            descriptions,
            listed,
            made: Mutex::new(made),
        })
    }

    /// The host texture made for the title resource object `id`, if any.
    pub fn texture(&self, id: u64) -> Option<ID3D12Resource> {
        let made = self.made.lock().unwrap();
        made.resources
            .get(&id)?
            .as_ref()
            .map(|t| t.resource.clone())
    }

    /// The host view of `target`, made now with its texture if new, or
    /// `None` when either cannot be made.
    fn view(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let mut made = self.made.lock().unwrap();
        if let Some(&handle) = made.views.get(&target.view) {
            return Some(handle);
        }
        let resource = made.texture(&self.device, target)?;
        let view = &target.view;
        let handle = match view.kind {
            TargetKind::RenderTarget => made.render_targets.next()?,
            TargetKind::Depth => made.depths.next()?,
        };
        // SAFETY: the texture, made for this kind of view, and the heap are
        // live; the description outlives the call.
        unsafe {
            match view.kind {
                TargetKind::RenderTarget => self.device.CreateRenderTargetView(
                    &resource,
                    Some(&render_target_desc(view)),
                    handle,
                ),
                TargetKind::Depth => {
                    self.device
                        .CreateDepthStencilView(&resource, Some(&depth_desc(view)), handle)
                }
            }
        }
        made.views.insert(*view, handle);
        Some(handle)
    }
}

impl Made {
    /// The host texture of `target`'s resource, made now if it is new, or
    /// `None` when it cannot be made or was made for another kind of view
    /// or from another description.
    fn texture(&mut self, device: &ID3D12Device, target: &Target) -> Option<ID3D12Resource> {
        let id = target.view.resource;
        let kind = target.view.kind;
        let desc: [u8; DESCRIPTION_BYTES] =
            target.resource.get(..DESCRIPTION_BYTES)?.try_into().ok()?;
        if let Some(made) = self.resources.get(&id) {
            let made = made.as_ref()?;
            return (made.kind == kind && made.desc == desc).then(|| made.resource.clone());
        }
        let d = Description::from_bytes(&desc);
        let state = self.noted.remove(&id).unwrap_or(match kind {
            TargetKind::RenderTarget => STATE_RENDER_TARGET,
            TargetKind::Depth => STATE_DEPTH_WRITE,
        });
        let made = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &host_desc(&d, kind),
            D3D12_RESOURCE_STATES(state as i32),
            None,
        );
        let line = format!(
            "{id:#x}: {}x{}, {} slices, {} mips, format {:#x}, for {kind:?} views, state {state:#x}",
            d.width, d.height, d.depth_or_array, d.mips, d.format
        );
        let made = match made {
            Ok(resource) => {
                eprintln!("[graphics] resolve: texture made for {line}");
                Some(HostTexture {
                    resource,
                    kind,
                    desc,
                })
            }
            Err(e) => {
                eprintln!("[graphics] resolve: no texture for {line}: {e}");
                None
            }
        };
        let resource = made.as_ref().map(|t| t.resource.clone());
        self.resources.insert(id, made);
        resource
    }
}

/// The host description of a texture the title described as `d`, made for
/// `kind` views: a 2D texture in the host's own layout and alignment.
// shortcut: the title's resource flags are not read (the decode does not
// check them either); the texture allows only the kind of view it is made
// for. Read them once a run shows one resource used both ways.
fn host_desc(d: &Description, kind: TargetKind) -> D3D12_RESOURCE_DESC {
    let flags: D3D12_RESOURCE_FLAGS = match kind {
        TargetKind::RenderTarget => D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        TargetKind::Depth => D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: d.width,
        Height: d.height,
        DepthOrArraySize: d.depth_or_array,
        MipLevels: d.mips,
        Format: DXGI_FORMAT(d.format as i32),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: d.samples,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    }
}

/// The host render target view of `view`: a 2D texture view of its mip.
fn render_target_desc(view: &TargetView) -> D3D12_RENDER_TARGET_VIEW_DESC {
    D3D12_RENDER_TARGET_VIEW_DESC {
        Format: DXGI_FORMAT(view.format as i32),
        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_RTV {
                MipSlice: view.mip,
                PlaneSlice: 0,
            },
        },
    }
}

/// The host depth view of `view`: a 2D texture view, or a 2D texture array
/// view of its slices, of its mip, with no flags.
fn depth_desc(view: &TargetView) -> D3D12_DEPTH_STENCIL_VIEW_DESC {
    let format = DXGI_FORMAT(view.format as i32);
    let (dimension, anonymous) = if view.dimension == DSV_TEXTURE2DARRAY {
        (
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
            D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                    MipSlice: view.mip,
                    FirstArraySlice: view.first_slice,
                    ArraySize: view.slices,
                },
            },
        )
    } else {
        (
            D3D12_DSV_DIMENSION_TEXTURE2D,
            D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_DSV { MipSlice: view.mip },
            },
        )
    };
    D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: format,
        ViewDimension: dimension,
        Flags: D3D12_DSV_FLAG_NONE,
        Anonymous: anonymous,
    }
}

impl Resolve for Resolver {
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        if !self.listed.contains(&description) {
            return Err(Unresolved::Pipeline);
        }
        self.pipelines
            .lock()
            .unwrap()
            .described(description, &*self.descriptions)
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (target.view.kind == TargetKind::RenderTarget)
            .then(|| self.view(target))
            .flatten()
    }

    fn depth_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (target.view.kind == TargetKind::Depth)
            .then(|| self.view(target))
            .flatten()
    }

    fn resource(&self, barrier: &Barrier) -> Option<Held> {
        let mut made = self.made.lock().unwrap();
        match made.resources.get(&barrier.resource) {
            Some(texture) => texture.as_ref().map(|t| Held::Made(t.resource.clone())),
            None => {
                made.noted.insert(barrier.resource, barrier.kind.after());
                Some(Held::NotYet)
            }
        }
    }
}
