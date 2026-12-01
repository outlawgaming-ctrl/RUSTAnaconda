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
use crate::placement::Placement;
use crate::upload_ring::{ring_to_make, texture_layout, Full, TextureLayout, UploadRing};
use anaconda_window::Image;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use windows::core::{s, PCSTR};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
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
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // A borrowed pointer: not released when the barrier drops.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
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
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: every pointer is to a local that outlives the call.
    unsafe {
        device.CreateCommittedResource(
            &props,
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
fn compile(entry: PCSTR, target: PCSTR) -> Result<ID3DBlob, String> {
    let mut code = None;
    let mut errors = None;
    // SAFETY: the source and names outlive the call; out pointers are to
    // locals.
    let r = unsafe {
        D3DCompile(
            SHADER.as_ptr() as *const c_void,
            SHADER.len(),
            s!("present"),
            None,
            None,
            entry,
            target,
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = r {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        return Err(format!("cannot compile the present shader: {e} {detail}"));
    }
    code.ok_or_else(|| "D3DCompile gave no code".into())
}

/// A blob's bytes.
fn blob_bytes(b: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns this many bytes at this pointer while it lives.
    unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()) }
}

/// A blob's bytes as text (compiler messages).
fn blob_text(b: &ID3DBlob) -> String {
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
    let mut blob = None;
    let mut errors = None;
    // SAFETY: desc and what it points to outlive the call.
    unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut errors),
        )
    }
    .map_err(|e| {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        format!("cannot serialize the root signature: {e} {detail}")
    })?;
    let blob = blob.ok_or("no root signature blob")?;
    // SAFETY: the blob holds a serialized root signature.
    unsafe { device.CreateRootSignature(0, blob_bytes(&blob)) }
        .map_err(|e| format!("cannot create the root signature: {e}"))
}

/// The pipeline: [`SHADER`] into a [`FRAME_FORMAT`] target, no blending,
/// no depth.
fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> Result<ID3D12PipelineState, String> {
    let vs = compile(s!("vs"), s!("vs_5_0"))?;
    let ps = compile(s!("ps"), s!("ps_5_0"))?;
    let bytecode = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
        // SAFETY: the blob lives until the pipeline is made.
        pShaderBytecode: unsafe { b.GetBufferPointer() },
        BytecodeLength: unsafe { b.GetBufferSize() },
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: bytecode(&vs),
        PS: bytecode(&ps),
        BlendState: blend,
        SampleMask: D3D12_DEFAULT_SAMPLE_MASK,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    desc.RTVFormats[0] = FRAME_FORMAT;
    // SAFETY: desc and the blobs it points to outlive the call.
    unsafe { device.CreateGraphicsPipelineState(&desc) }
        .map_err(|e| format!("cannot create the present pipeline: {e}"))
}

/// The persistent upload buffer: mapped once, written at offsets the ring
/// hands out, never read by the CPU (it is write-combined memory).
struct UploadBuffer {
    resource: ID3D12Resource,
    mapped: *mut u8,
    ring: UploadRing,
}

impl UploadBuffer {
    fn new(device: &ID3D12Device, capacity: u64) -> Result<UploadBuffer, String> {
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
        let heap = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: device is live; heap outlives the call.
        let srv_heap = unsafe { device.CreateDescriptorHeap(&heap) }
            .map_err(|e| format!("cannot create the SRV heap: {e}"))?;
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
            upload.ring.retire(queue.timeline().completed());
            match upload.ring.alloc(layout.bytes) {
                Ok(offset) => return Ok(offset),
                Err(Full::WaitFor(value)) => queue.timeline().wait(value, &mut self.event)?,
                Err(Full::TooLarge) => {
                    // Room held by pieces of a submission never made (a
                    // frame whose recording failed): start a ring afresh.
                    let size = upload.ring.capacity();
                    self.remake_upload(queue, size)?;
                }
            }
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
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // Borrowed pointers: not released when the locations drop.
            pResource: unsafe { std::mem::transmute_copy(&upload.resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: FRAME_FORMAT,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: u32::try_from(layout.row_pitch)
                            .map_err(|_| format!("frame {width}x{height}: rows too wide"))?,
                    },
                },
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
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
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[transition(
                texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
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
