//! A CPU frame onto a render target: its rows written into the upload ring
//! (persistent, mapped once, handed out at offsets, see
//! [`crate::upload_ring`]), copied into a frame texture, then drawn
//! bilinear into the target's letterbox rectangle ([`Placement`]) over a
//! black clear. No readback: the GPU only reads what the CPU wrote.
//!
//! The shader is the RustXenon window's present shader (`crates/window/
//! src/gpu.rs`, WGSL) in HLSL: one triangle over the viewport.

use super::event::Event;
use super::queue::Queue;
use super::timeline::Timeline;
use crate::placement::Placement;
use crate::upload_ring::{ring_to_make, texture_layout, Full, TextureLayout, UploadRing};
use anaconda_pipeline::OPAQUE;
use anaconda_window::Image;
use std::mem::ManuallyDrop;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

/// The frame texture's format: frame bytes as they are, RGBA8, no sRGB
/// conversion (the CPU path shows them so too).
pub const FRAME_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

/// The black the target is cleared to: the letterbox bars.
const BARS: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Vertices of the one triangle that covers the viewport.
const TRIANGLE_VERTICES: u32 = 3;

/// The frame is drawn bilinear, clamped at the edges, as the CPU path
/// ([`anaconda_window::blit`]) draws it.
const SHADER: &str = r"
Texture2D frame : register(t0);
SamplerState linear_clamp : register(s0);

struct Out {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

Out vs(uint i : SV_VertexID) {
    // One triangle over the viewport: uv 0..1 inside it.
    float2 uv = float2((i << 1) & 2, i & 2);
    Out o;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

float4 ps(Out v) : SV_Target {
    return float4(frame.Sample(linear_clamp, v.uv).rgb, 1.0);
}
";

/// What a frame is drawn into.
pub struct Target<'a> {
    pub resource: &'a ID3D12Resource,
    /// Its render target view, in [`FRAME_FORMAT`].
    pub rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub width: u32,
    pub height: u32,
}

/// A transition barrier for all of `resource`.
pub fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    transition_of(resource, all, before, after)
}

/// A transition barrier for the subresource numbered `subresource` of
/// `resource`.
pub fn transition_of(
    resource: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // A borrowed pointer: not released when the barrier drops.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Records a copy of the rows at `placed` in `buffer` over the one level of
/// `texture`, which is in the copy destination state and goes to `after`.
///
/// # Safety
/// As [`copy_level`].
unsafe fn copy_rows(
    list: &ID3D12GraphicsCommandList,
    rows: (&ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
    texture: &ID3D12Resource,
    after: D3D12_RESOURCE_STATES,
) {
    copy_level(list, rows, (texture, 0));
    list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
}

/// Where a copy reads or writes all of `texture`'s `subresource`.
///
/// # Safety
/// `texture` outlives the location, which borrows its pointer.
pub unsafe fn subresource_location(
    texture: &ID3D12Resource,
    subresource: u32,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::transmute_copy(texture),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource,
        },
    }
}

/// Records a copy of the rows at `placed` in `buffer` over the subresource
/// numbered `subresource` of `texture`, which is in the copy destination
/// state.
///
/// # Safety
/// The list is open, and both resources live until the GPU has run it.
pub unsafe fn copy_level(
    list: &ID3D12GraphicsCommandList,
    (buffer, placed): (&ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
    (texture, subresource): (&ID3D12Resource, u32),
) {
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // A borrowed pointer: not released when the location drops.
        pResource: std::mem::transmute_copy(buffer),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: placed,
        },
    };
    let to = subresource_location(texture, subresource);
    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
}

/// An aliasing barrier: `after` is used next over memory that `before`
/// used, either of them any placed or reserved resource when `None`. D3D12
/// asks for one between uses of two resources that share memory, such as a
/// placed buffer and a reserved buffer's tiles over one heap (stage 67.3).
pub fn aliasing(
    before: Option<&ID3D12Resource>,
    after: Option<&ID3D12Resource>,
) -> D3D12_RESOURCE_BARRIER {
    // Borrowed pointers, as `transition` takes them: not released when the
    // barrier drops.
    let borrowed = |resource: Option<&ID3D12Resource>| {
        resource.map_or(ManuallyDrop::new(None), |resource| unsafe {
            std::mem::transmute_copy(resource)
        })
    };
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: borrowed(before),
                pResourceAfter: borrowed(after),
            }),
        },
    }
}

/// A 2D resource description: one mip, one sample.
pub fn texture_desc(
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    }
}

/// A buffer resource description of `bytes`.
pub fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(0),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

/// A committed resource on a heap of `heap` type.
pub fn committed(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
) -> Result<ID3D12Resource, String> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    committed_on(device, &props, desc, state, clear)
}

/// A buffer on the upload heap holding `dwords`, in the generic read
/// state, for the GPU to read where it lies: mapped, filled and unmapped
/// once.
pub fn uploaded(device: &ID3D12Device, dwords: &[u32]) -> Result<ID3D12Resource, String> {
    let bytes = std::mem::size_of_val(dwords);
    let buffer = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        &buffer_desc(bytes as u64),
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
    )?;
    let mut mapped = std::ptr::null_mut();
    let written = D3D12_RANGE {
        Begin: 0,
        End: bytes,
    };
    // SAFETY: the buffer is `bytes` long, mapped until Unmap, and `dwords`
    // is that long; the CPU reads nothing of it.
    unsafe {
        buffer
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
            .map_err(|e| format!("cannot map an upload buffer: {e}"))?;
        std::ptr::copy_nonoverlapping(dwords.as_ptr(), mapped.cast::<u32>(), dwords.len());
        buffer.Unmap(0, Some(&written));
    }
    Ok(buffer)
}

/// A committed resource on a heap of the properties `props`, such as a
/// custom heap's.
pub fn committed_on(
    device: &ID3D12Device,
    props: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: Option<&D3D12_CLEAR_VALUE>,
) -> Result<ID3D12Resource, String> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: every pointer is to a local that outlives the call.
    unsafe {
        device.CreateCommittedResource(
            props,
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            clear.map(|c| c as *const _),
            &mut made,
        )
    }
    .map_err(|e| {
        format!(
            "cannot create a {}x{} resource: {e}",
            desc.Width, desc.Height
        )
    })?;
    made.ok_or_else(|| "CreateCommittedResource gave no resource".into())
}

/// Compiles one entry point of [`SHADER`].
fn compile(entry: &str, target: &str) -> Result<ID3DBlob, String> {
    super::draw::compile(SHADER, entry, target)
        .map_err(|e| format!("cannot compile the present shader: {e}"))
}

/// A blob's bytes.
pub fn blob_bytes(b: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns this many bytes at this pointer while it lives.
    unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()) }
}

/// A blob's bytes as text (compiler messages).
pub(crate) fn blob_text(b: &ID3DBlob) -> String {
    String::from_utf8_lossy(blob_bytes(b)).into_owned()
}

/// The root signature: the frame texture (one SRV table) and a static
/// linear, clamped sampler, both for the pixel shader.
fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 0,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        MinLOD: 0.0,
        MaxLOD: D3D12_FLOAT32_MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &param,
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    super::draw::created_root_signature(device, &desc, "root signature")
}

/// The pipeline: [`SHADER`] into a [`FRAME_FORMAT`] target, drawn
/// [`OPAQUE`].
fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> Result<ID3D12PipelineState, String> {
    let vs = compile("vs", "vs_5_0")?;
    let ps = compile("ps", "ps_5_0")?;
    let targets = super::draw::Targets {
        formats: vec![FRAME_FORMAT],
        depth: DXGI_FORMAT_UNKNOWN,
        topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        samples: 1,
    };
    super::draw::pipeline(
        device,
        root,
        blob_bytes(&vs),
        None,
        Some(blob_bytes(&ps)),
        &targets,
        &OPAQUE,
    )
    .map_err(|e| format!("cannot create the present pipeline: {e}"))
}

/// The persistent upload buffer: mapped once, written at offsets the ring
/// hands out, never read by the CPU (it is write-combined memory). Also
/// the pool copier's staging ring (step 67.15).
pub(crate) struct UploadBuffer {
    pub(crate) resource: ID3D12Resource,
    mapped: *mut u8,
    pub(crate) ring: UploadRing,
}

// SAFETY: `mapped` points into `resource`, which the buffer owns; only the
// thread holding the buffer (by `&mut`) writes through it.
unsafe impl Send for UploadBuffer {}

impl UploadBuffer {
    pub(crate) fn new(device: &ID3D12Device, capacity: u64) -> Result<UploadBuffer, String> {
        let ring = UploadRing::new(capacity)?;
        let resource = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(capacity),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )?;
        // The CPU reads nothing back from it.
        let none_read = D3D12_RANGE { Begin: 0, End: 0 };
        let mut mapped = std::ptr::null_mut();
        // SAFETY: an upload buffer maps for its life; out pointer to a local.
        unsafe { resource.Map(0, Some(&none_read), Some(&mut mapped)) }
            .map_err(|e| format!("cannot map the upload ring: {e}"))?;
        Ok(UploadBuffer {
            resource,
            mapped: mapped as *mut u8,
            ring,
        })
    }

    /// The offset of `bytes` free bytes, once the GPU has read older pieces
    /// where the ring is full: each wait is on `timeline`, by `event`, and
    /// told to `waited`. `None` where no wait would free them
    /// ([`Full::TooLarge`]).
    pub(crate) fn space(
        &mut self,
        timeline: &Timeline,
        event: &mut Event,
        bytes: u64,
        mut waited: impl FnMut(Duration),
    ) -> Result<Option<u64>, String> {
        loop {
            self.ring.retire(timeline.completed());
            match self.ring.alloc(bytes) {
                Ok(at) => return Ok(Some(at)),
                Err(Full::TooLarge) => return Ok(None),
                Err(Full::WaitFor(value)) => {
                    let started = Instant::now();
                    timeline.wait(value, event)?;
                    waited(started.elapsed());
                }
            }
        }
    }

    /// Writes the `len` bytes at `src` at `offset`.
    ///
    /// # Safety
    /// The ring handed out `len` bytes from `offset` and the GPU is done
    /// with them; `src` is readable for `len` bytes.
    pub(crate) unsafe fn write_at(&mut self, offset: u64, src: *const u8, len: usize) {
        debug_assert!(offset + len as u64 <= self.ring.capacity());
        std::ptr::copy_nonoverlapping(src, self.mapped.add(offset as usize), len);
    }

    /// The `len` bytes at `offset`, to write; reading them is slow.
    ///
    /// # Safety
    /// The ring handed out `len` bytes from `offset` and the GPU is done
    /// with them.
    pub(crate) unsafe fn piece(&mut self, offset: u64, len: usize) -> &mut [u8] {
        debug_assert!(offset + len as u64 <= self.ring.capacity());
        std::slice::from_raw_parts_mut(self.mapped.add(offset as usize), len)
    }

    /// Writes `src`'s rows at `offset` with `layout`'s row pitch.
    fn write(&mut self, offset: u64, layout: TextureLayout, src: &[u8]) {
        let rows = src.chunks_exact(layout.row_bytes as usize);
        for (i, row) in rows.enumerate() {
            let at = offset + i as u64 * layout.row_pitch;
            debug_assert!(at + layout.row_bytes <= self.ring.capacity());
            // SAFETY: the ring handed out `layout.bytes` from `offset`,
            // inside the mapped buffer, and the GPU is done with them.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row.as_ptr(),
                    self.mapped.add(at as usize),
                    row.len(),
                );
            }
        }
    }
}

impl Drop for UploadBuffer {
    fn drop(&mut self) {
        // SAFETY: mapped in new; nothing written is to be flushed.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// The frame texture and its size.
struct FrameTexture {
    resource: ID3D12Resource,
    width: u32,
    height: u32,
}

/// How many frames' worth of bytes the upload ring holds, of the frame
/// being uploaded: the frames in flight, so a frame never waits for the GPU
/// to read an older one.
const RING_FRAMES: u64 = 3;

/// A shader-visible heap of `count` CBV, SRV and UAV descriptors.
pub fn shader_visible_heap(
    device: &ID3D12Device,
    count: u32,
) -> Result<ID3D12DescriptorHeap, String> {
    let heap = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: count,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: device is live; heap outlives the call.
    unsafe { device.CreateDescriptorHeap(&heap) }
        .map_err(|e| format!("cannot create a shader-visible heap of {count}: {e}"))
}

/// Draws CPU frames into targets.
pub struct Blitter {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    /// One shader-visible descriptor: the frame texture's view.
    srv_heap: ID3D12DescriptorHeap,
    texture: Option<FrameTexture>,
    upload: Option<UploadBuffer>,
    /// The event ring and resize waits block on.
    event: Event,
}

impl Blitter {
    /// The pipeline and descriptor heap; the texture and the upload ring
    /// come with the first frame.
    pub fn new(device: &ID3D12Device) -> Result<Blitter, String> {
        let root = root_signature(device)?;
        let pipeline = pipeline(device, &root)?;
        let srv_heap = shader_visible_heap(device, 1)?;
        Ok(Blitter {
            device: device.clone(),
            root,
            pipeline,
            srv_heap,
            texture: None,
            upload: None,
            event: Event::new()?,
        })
    }

    /// `layout.bytes` of the upload ring, waiting for the GPU to finish
    /// with older pieces. The ring is made again, once the GPU no longer
    /// reads the old one, when it cannot hold [`RING_FRAMES`] such pieces
    /// ([`ring_to_make`]), or when a piece cannot be had at all.
    fn upload_space(&mut self, queue: &Queue, layout: TextureLayout) -> Result<u64, String> {
        let capacity = self.upload.as_ref().map(|u| u.ring.capacity());
        if let Some(size) = ring_to_make(capacity, layout.bytes, RING_FRAMES) {
            self.remake_upload(queue, size)?;
        }
        loop {
            let upload = self.upload.as_mut().ok_or("no upload ring")?;
            let (timeline, event) = (queue.timeline(), &mut self.event);
            if let Some(offset) = upload.space(timeline, event, layout.bytes, |_| ())? {
                return Ok(offset);
            }
            // Room held by pieces of a submission never made (a frame whose
            // recording failed): start a ring afresh.
            let size = upload.ring.capacity();
            self.remake_upload(queue, size)?;
        }
    }

    /// A new upload ring of `size` bytes, once the GPU no longer reads the
    /// old one.
    fn remake_upload(&mut self, queue: &Queue, size: u64) -> Result<(), String> {
        queue
            .timeline()
            .wait(queue.timeline().sent(), &mut self.event)?;
        // The old ring goes first: both are never held at once.
        self.upload = None;
        self.upload = Some(UploadBuffer::new(&self.device, size)?);
        Ok(())
    }

    /// The frame texture at `width` x `height`: kept when the size is the
    /// same, else made again once the GPU no longer reads the old one.
    fn texture(&mut self, queue: &Queue, width: u32, height: u32) -> Result<(), String> {
        if self
            .texture
            .as_ref()
            .is_some_and(|t| (t.width, t.height) == (width, height))
        {
            return Ok(());
        }
        queue
            .timeline()
            .wait(queue.timeline().sent(), &mut self.event)?;
        let resource = committed(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(width, height, FRAME_FORMAT, D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            None,
        )?;
        // SAFETY: the heap and resource are live; the GPU reads no view
        // in the heap now (waited above).
        unsafe {
            self.device.CreateShaderResourceView(
                &resource,
                None,
                self.srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        self.texture = Some(FrameTexture {
            resource,
            width,
            height,
        });
        Ok(())
    }

    /// Records `frame` drawn letterboxed into `target` on `list`, which
    /// `queue` will run. The target starts and ends in the `PRESENT`
    /// (`COMMON`) state. A frame with no pixels leaves only the bars.
    /// Call [`Blitter::submitted`] with the submission's fence value.
    pub fn record(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        queue: &Queue,
        frame: &Image,
        target: &Target,
    ) -> Result<(), String> {
        let drawn = match (frame.bytes(), texture_layout(frame.width, frame.height)) {
            (Some(src), Some(layout)) => {
                self.copy_in(list, queue, src, layout, frame.width, frame.height)?;
                Placement::of(frame.width, frame.height, target.width, target.height)
            }
            _ => None,
        };
        // SAFETY: every resource and descriptor recorded lives until the
        // submission's fence passes (the owners wait for it before
        // releasing them).
        unsafe {
            list.ResourceBarrier(&[transition(
                target.resource,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            list.ClearRenderTargetView(target.rtv, &BARS, None);
            if let Some(p) = drawn {
                let [x, y, w, h] = p.viewport();
                let [left, top, right, bottom] = p.scissor();
                list.OMSetRenderTargets(1, Some(&target.rtv), false, None);
                list.SetGraphicsRootSignature(&self.root);
                list.SetDescriptorHeaps(&[Some(self.srv_heap.clone())]);
                list.SetGraphicsRootDescriptorTable(
                    0,
                    self.srv_heap.GetGPUDescriptorHandleForHeapStart(),
                );
                list.SetPipelineState(&self.pipeline);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: x,
                    TopLeftY: y,
                    Width: w,
                    Height: h,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left,
                    top,
                    right,
                    bottom,
                }]);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(TRIANGLE_VERTICES, 1, 0, 0);
            }
            list.ResourceBarrier(&[transition(
                target.resource,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
        }
        Ok(())
    }

    /// Writes the frame's rows into the ring and records their copy into
    /// the frame texture, which ends ready for the pixel shader.
    fn copy_in(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        queue: &Queue,
        src: &[u8],
        layout: TextureLayout,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.texture(queue, width, height)?;
        let offset = self.upload_space(queue, layout)?;
        let upload = self.upload.as_mut().ok_or("no upload ring")?;
        upload.write(offset, layout, src);
        let texture = &self.texture.as_ref().ok_or("no frame texture")?.resource;
        let rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: FRAME_FORMAT,
                Width: width,
                Height: height,
                Depth: 1,
                RowPitch: u32::try_from(layout.row_pitch)
                    .map_err(|_| format!("frame {width}x{height}: rows too wide"))?,
            },
        };
        // SAFETY: both resources live until the submission's fence passes;
        // the ring piece is not handed out again before then.
        unsafe {
            list.ResourceBarrier(&[transition(
                texture,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            copy_rows(
                list,
                (&upload.resource, rows),
                texture,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );
        }
        Ok(())
    }

    /// The pieces of the ring written since the last call are read by the
    /// submission that signals `value`.
    pub fn submitted(&mut self, value: u64) {
        if let Some(u) = self.upload.as_mut() {
            u.ring.close(value);
        }
    }
}
