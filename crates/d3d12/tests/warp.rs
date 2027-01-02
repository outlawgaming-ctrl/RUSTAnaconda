//! The D3D12 path end to end on WARP, the software adapter, so runners with
//! no GPU run it headless: a device, an offscreen target (no swapchain, no
//! window), a known frame uploaded through the ring and drawn letterboxed,
//! then read back here, in the test only (the presenter never reads back),
//! and compared pixel by pixel. The replayer's tests are here too: one
//! hand-built recording replayed into a small target
//! (docs/shader-draw-form.md §9.9 step 10).
//!
//! The tests take turns at WARP ([`WARP_TURN`]): libtest runs them on
//! parallel threads, D3D12 gives every context on an adapter the same
//! device, and WARP's shader compiler, which runs while a queue executes
//! its first draw with a pipeline, crashes (an access violation inside
//! `d3d10warp`) when two queues of one device compile at once.

#![cfg(windows)]

use anaconda_d3d12::compile_queue::Tier;
use anaconda_d3d12::gpu::blit::{
    blob_bytes, buffer_desc, committed, texture_desc, transition, FRAME_FORMAT,
};
use anaconda_d3d12::gpu::draw::{self, Targets};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::replay::{Arguments, Held, Pipeline, Resolve, Unproven};
use anaconda_d3d12::gpu::title_memory::TitleHeaps;
use anaconda_d3d12::{watch, Adapter, AdapterKind, GpuContext, Offscreen};
use anaconda_harness::require_gpu;
use anaconda_memory::list::barrier::{PartCounts, Parts};
use anaconda_memory::list::query::{Query, ReadSamples, Resolve as QueryResolve, Unknown};
use anaconda_memory::list::replay::{Barrier, Draw, Executed, Unresolved};
use anaconda_memory::list::resolve::{resource_description, StopsRead, HANG_PIECES_LOGGED};
use anaconda_memory::list::target::fixture as target_fixture;
use anaconda_memory::list::target::{Target, TargetKind, TargetView};
use anaconda_memory::list::{
    self as recorded, Command, IndexBuffer, IndexFormat, Recording, RenderTargets, Topology,
};
use anaconda_memory::{Descriptions, GpuMemory};
use anaconda_pipeline::OPAQUE;
use anaconda_shader::{
    COMPUTE_REGIONS, ENTRY, GEOMETRY_PROFILE, GEOMETRY_STOPS, PIXEL_PROFILE, PIXEL_STOPS,
    VERTEX_PROFILE, VERTEX_STOPS,
};
use anaconda_window::blit::{blit, Image};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12DescriptorHeap, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_PRESENT,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;

/// Bytes per RGBA8 pixel.
const PIXEL: usize = 4;

/// Most a bilinear channel may differ from the CPU blit's: both weigh in
/// 256ths, rounded differently.
const BILINEAR_TOLERANCE: u8 = 2;

/// Held by each test while it uses WARP (see the file's docs). A static,
/// since libtest gives its tests nothing else to share; the device it
/// guards is the process's own.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it
/// ends last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, Arc<GpuContext>), String> {
    // A test that panicked in its turn poisons the lock; WARP is unharmed.
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let adapter = Adapter::enumerate(AdapterKind::Warp, false)?;
    assert_eq!(adapter.kind(), AdapterKind::Warp);
    let gpu = GpuContext::new(&adapter)?;
    Ok((turn, Arc::new(gpu)))
}

fn image(width: u32, height: u32, rgba: Vec<u8>) -> Image {
    Image {
        width,
        height,
        rgba8: Arc::new(rgba),
    }
}

/// Records one list with `record`, submits it and blocks until the GPU has
/// run it: one submission. Test only.
fn run(gpu: &GpuContext, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    let device = gpu.device();
    // Alive until the wait below is over.
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    record(&list);
    unsafe { list.Close() }.unwrap();
    let ran = gpu
        .queue()
        .submit(vec![list.cast().unwrap()])
        .unwrap()
        .value;
    gpu.queue()
        .timeline()
        .wait(ran, &mut Event::new().unwrap())
        .unwrap();
}

/// The pixels of `texture` as 0RGB, once the GPU reaches `drawn`: copied
/// into a readback buffer and mapped. The texture is in the `rest` state
/// between uses, and is left in it. Test only.
fn read_back(
    gpu: &GpuContext,
    texture: &ID3D12Resource,
    rest: D3D12_RESOURCE_STATES,
    drawn: u64,
) -> Vec<u32> {
    let device = gpu.device();
    let desc = unsafe { texture.GetDesc() };
    let (width, height) = (desc.Width as u32, desc.Height);
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    unsafe {
        device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        )
    };
    let buffer = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(total),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    let from = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    };
    gpu.queue()
        .timeline()
        .wait(drawn, &mut Event::new().unwrap())
        .unwrap();
    run(gpu, |list| unsafe {
        list.ResourceBarrier(&[transition(texture, rest, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, rest)]);
    });
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: total as usize,
    };
    unsafe { buffer.Map(0, Some(&all), Some(&mut mapped)) }.unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(mapped as *const u8, total as usize) };
    let pitch = footprint.Footprint.RowPitch as usize;
    let mut out = Vec::with_capacity(width as usize * height as usize);
    for y in 0..height as usize {
        let row = &bytes[y * pitch..][..width as usize * PIXEL];
        out.extend(
            row.chunks_exact(PIXEL)
                .map(|p| u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])),
        );
    }
    unsafe { buffer.Unmap(0, None) };
    out
}

/// The target's pixels as 0RGB, once the GPU reaches `drawn`.
fn shown(off: &Offscreen, drawn: u64) -> Vec<u32> {
    read_back(
        off.gpu(),
        off.texture(),
        D3D12_RESOURCE_STATE_PRESENT,
        drawn,
    )
}

/// Largest channel difference between two 0RGB pixels.
fn channel_gap(a: u32, b: u32) -> u8 {
    (0..3)
        .map(|k| {
            let (x, y) = ((a >> (8 * k)) as u8, (b >> (8 * k)) as u8);
            x.abs_diff(y)
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn a_frame_at_its_own_size_is_copied_exactly_between_black_bars() {
    let (_turn, gpu) = require_gpu!(warp());
    assert_eq!(FRAME_FORMAT.0, 28, "RGBA8 UNORM, not sRGB");
    // 4x2 into 4x4: a black row above and below.
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    let px: Vec<u32> = (0..8u32).map(|i| 0x10_2030 * (i + 1)).collect();
    let rgba: Vec<u8> = px
        .iter()
        .flat_map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8, 255])
        .collect();
    let (drawn, placed) = off.present(&image(4, 2, rgba)).unwrap();
    assert!(placed.is_some());
    let got = shown(&off, drawn);
    let mut want = vec![0; 4];
    want.extend(px.iter().map(|p| p & 0xFF_FFFF));
    want.extend([0; 4]);
    assert_eq!(got, want);
}

#[test]
fn a_scaled_frame_matches_the_cpu_blit() {
    let (_turn, gpu) = require_gpu!(warp());
    // 2x1, red then blue, into 4x4, as the CPU blit's own test.
    let frame = image(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255]);
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    let (drawn, _) = off.present(&frame).unwrap();
    let got = shown(&off, drawn);
    let mut want = vec![0; 16];
    blit(&frame, &mut want, 4, 4);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            channel_gap(g, w) <= BILINEAR_TOLERANCE,
            "pixel {i}: GPU {g:06x}, CPU {w:06x}"
        );
    }
    // The bars are exactly black.
    assert!(
        got[..4].iter().chain(&got[12..]).all(|&p| p == 0),
        "{got:06x?}"
    );
}

#[test]
fn the_upload_ring_is_reused_and_grown_across_frames_and_sizes() {
    let (_turn, gpu) = require_gpu!(warp());
    let mut off = Offscreen::new(gpu, 8, 8).unwrap();
    // More frames than the ring holds, then a frame larger than the first
    // but smaller than the ring (made again all the same), then one larger
    // than the ring, then a smaller one: each shows only its own colour.
    let sizes = [
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (2, 2),
        (3, 3),
        (3, 3),
        (8, 8),
        (4, 4),
    ];
    for (n, &(w, h)) in sizes.iter().enumerate() {
        let shade = 25 * (n as u8 + 1);
        let rgba = [shade, 255 - shade, 7, 255].repeat((w * h) as usize);
        let (drawn, placed) = off.present(&image(w, h, rgba)).unwrap();
        assert_eq!(placed.map(|p| (p.width, p.height)), Some((8, 8)));
        let got = shown(&off, drawn);
        let want = u32::from(shade) << 16 | u32::from(255 - shade) << 8 | 7;
        assert!(got.iter().all(|&p| p == want), "frame {n}: {got:06x?}");
    }
}

/// What this proves: a pipeline that tests depth bounds is made through
/// the pipeline state stream on a device that has the test, with the rest
/// of its state as the plain description gives it.
#[test]
fn a_pipeline_testing_depth_bounds_is_made_where_the_test_is_supported() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS2, D3D12_FEATURE_DATA_D3D12_OPTIONS2,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
    let (_turn, gpu) = require_gpu!(warp());
    let device = gpu.device();
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
    // SAFETY: `options` is the structure the feature names, and outlives
    // the call.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS2,
            std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    };
    let vertex = "float4 main(uint v : SV_VertexID) : SV_Position { return float4(0, 0, 0.5, 1); }";
    let pixel = "float4 main() : SV_Target { return 1; }";
    let [vs, ps] = [(vertex, VERTEX_PROFILE), (pixel, PIXEL_PROFILE)]
        .map(|(hlsl, profile)| draw::compile(hlsl, "main", profile).unwrap());
    let root = draw::root_signature(device, false, false).unwrap();
    let mut state = OPAQUE;
    state.depth_stencil.depth_bounds_test = true;
    let made = draw::pipeline(
        device,
        &root,
        blob_bytes(&vs),
        None,
        Some(blob_bytes(&ps)),
        &Targets {
            formats: vec![FRAME_FORMAT],
            depth: DXGI_FORMAT_D32_FLOAT,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            samples: 1,
        },
        &state,
    );
    if asked.is_ok() && options.DepthBoundsTestSupported.as_bool() {
        made.unwrap();
    } else {
        assert!(made.is_err(), "made without the test");
    }
}

#[test]
fn a_frame_without_pixels_leaves_only_the_bars() {
    let (_turn, gpu) = require_gpu!(warp());
    let mut off = Offscreen::new(gpu, 4, 4).unwrap();
    // Claims 4x4 but holds one pixel: never drawn.
    let (drawn, placed) = off.present(&image(4, 4, vec![255; 4])).unwrap();
    assert_eq!(placed, None);
    assert!(shown(&off, drawn).iter().all(|&p| p == 0));
}

#[test]
fn a_fence_value_never_sent_is_refused_not_waited_for() {
    let (_turn, gpu) = require_gpu!(warp());
    let timeline = gpu.queue().timeline();
    let mut event = Event::new().unwrap();
    let past = timeline.sent() + 1;
    let e = timeline.wait(past, &mut event).unwrap_err();
    assert!(e.contains("never come"), "{e}");
    // An empty submission still signals, and is waited for.
    let value = gpu.queue().submit(Vec::new()).unwrap().value;
    timeline.wait(value, &mut event).unwrap();
    assert!(timeline.completed() >= value);
    assert!(gpu.health().check("the test").is_none());
}

/// The side of the replay tests' square target, in pixels.
const SIDE: u32 = 8;
/// The clear colour, and the 0RGB pixel it leaves.
const CLEAR: [f32; 4] = [0.2, 0.4, 0.6, 1.0];
const CLEARED: u32 = 0x33_6699;
/// The colour the pixel entry reads from `memory` (t0), as 0RGB.
const COLOUR: u32 = 0x40_80c0;
/// The pixels the vertex entry reads from `launch` (t1): x then y each.
const POINTS: [[u32; 2]; 3] = [[1, 1], [6, 2], [3, 5]];
/// The vertices of the triangle drawn over each point: the replayer draws
/// the recorded topology, a triangle list.
const CORNERS: u32 = 3;
/// What each entry writes to the first dword of its own `stops` buffer.
const VERTEX_MARKER: u32 = 0x5645_5254;
const PIXEL_MARKER: u32 = 0x5049_5845;
const GEOMETRY_MARKER: u32 = 0x4745_4F4D;
/// The description number and the title handle the test's resolver knows,
/// and ones it does not. Title handles are plain numbers to the host.
const KNOWN: usize = 7;
const UNKNOWN: usize = 8;
const TARGET_HANDLE: u64 = 0x100;
const UNKNOWN_HANDLE: u64 = 0x200;
/// The R16 indices of the indexed draw's buffer, two to a dword: the
/// first point's corners, then the third point's.
const INDICES: [u32; 3] = [1 << 16, 2 | (6 << 16), 7 | (8 << 16)];
/// The title address the indexed draw's buffer is recorded at; only the
/// resolver gives it meaning.
const TITLE_INDICES: u64 = 0x3000;
/// The title resource object the barrier tests name; only the resolver
/// gives it meaning.
const TITLE_RESOURCE: u64 = 0x4000;

/// What the replay tests draw with and into: a target in the render target
/// state, the four buffers behind the draw root signature's parameters,
/// and a triangle pipeline whose entries read or write each of them, a
/// geometry entry among them as a rectangle pipeline has.
struct Scene {
    target: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    /// `memory` (t0): the colour.
    colours: ID3D12Resource,
    /// `launch` (t1): the points.
    points: ID3D12Resource,
    /// The vertex, the pixel and the geometry entry's `stops`.
    stops: [ID3D12Resource; 3],
    /// The index buffer, holding [`INDICES`].
    indices: ID3D12Resource,
    root: ID3D12RootSignature,
    state: ID3D12PipelineState,
}

impl Scene {
    fn new(gpu: &GpuContext) -> Scene {
        let device = gpu.device();
        let target = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                SIDE,
                SIDE,
                FRAME_FORMAT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        )
        .unwrap();
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .unwrap();
        // SAFETY: the heap and target are live.
        unsafe {
            device.CreateRenderTargetView(
                &target,
                None,
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
            )
        };
        // Root descriptors take structured buffers, not typed ones, and
        // each stage's `stops` sits at the register the root signature
        // gives that stage.
        let half = SIDE / 2;
        let vertex = format!(
            "StructuredBuffer<uint> points : register(t1);
RWStructuredBuffer<uint> stops : register(u{VERTEX_STOPS});
float4 main(uint vertex : SV_VertexID) : SV_Position
{{
    stops[0] = {VERTEX_MARKER}u;
    // One triangle for each point, from its pixel's corner: it covers that
    // pixel's centre and no other.
    uint which = vertex / {CORNERS}u;
    uint corner = vertex % {CORNERS}u;
    float2 reach = float2(corner == 1u ? 1.5 : 0.0, corner == 2u ? 1.5 : 0.0);
    float2 pixel = float2(points[2u * which], points[2u * which + 1u]) + reach;
    return float4(pixel.x / {half}.0 - 1.0, 1.0 - pixel.y / {half}.0, 0.5, 1.0);
}}
"
        );
        let pixel = format!(
            "StructuredBuffer<uint> colours : register(t0);
RWStructuredBuffer<uint> stops : register(u{PIXEL_STOPS});
float4 main() : SV_Target
{{
    stops[0] = {PIXEL_MARKER}u;
    uint c = colours[0];
    return float4((c >> 16) & 255u, (c >> 8) & 255u, c & 255u, 255u) / 255.0;
}}
"
        );
        // The replayer cannot tell a rectangle pipeline from a triangle one:
        // a geometry entry that hands each triangle on unchanged proves it
        // binds that entry's stops.
        let geometry = format!(
            "struct Corner {{ float4 position : SV_Position; }};
RWStructuredBuffer<uint> stops : register(u{GEOMETRY_STOPS});
[maxvertexcount({CORNERS})]
void main(triangle Corner corners[{CORNERS}], inout TriangleStream<Corner> output)
{{
    stops[0] = {GEOMETRY_MARKER}u;
    for (uint i = 0u; i < {CORNERS}u; i++)
    {{
        output.Append(corners[i]);
    }}
}}
"
        );
        let root = draw::root_signature(device, false, false).unwrap();
        let [vs, gs, ps] = [
            (&vertex, VERTEX_PROFILE),
            (&geometry, GEOMETRY_PROFILE),
            (&pixel, PIXEL_PROFILE),
        ]
        .map(|(hlsl, profile)| draw::compile(hlsl, ENTRY, profile).unwrap());
        let state = draw::pipeline(
            device,
            &root,
            blob_bytes(&vs),
            Some(blob_bytes(&gs)),
            Some(blob_bytes(&ps)),
            &Targets {
                formats: vec![FRAME_FORMAT],
                depth: DXGI_FORMAT_UNKNOWN,
                topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                samples: 1,
            },
            &OPAQUE,
        )
        .unwrap();
        let mut stops = buffer_desc(DWORD as u64);
        stops.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // Made in the common state, which every buffer decays to after a
        // list: the draw's root UAV and the test's copy each promote it.
        let stops = [(); 3].map(|()| {
            committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                &stops,
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )
            .unwrap()
        });
        Scene {
            target,
            rtv_heap,
            colours: uploaded(gpu, &[COLOUR]),
            points: uploaded(gpu, POINTS.as_flattened()),
            stops,
            indices: uploaded(gpu, &INDICES),
            root,
            state,
        }
    }

    /// A resolver that knows this scene and nothing else.
    fn resolver(&self) -> Fixed {
        let address = |buffer: &ID3D12Resource| unsafe { buffer.GetGPUVirtualAddress() };
        Fixed {
            state: self.state.clone(),
            root: self.root.clone(),
            // SAFETY: the heap is live.
            view: unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() },
            arguments: Arguments {
                // No second region: the block's header gives it no dwords.
                memory: [address(&self.colours); COMPUTE_REGIONS],
                launch: address(&self.points),
                vertex_stops: address(&self.stops[0]),
                pixel_stops: address(&self.stops[1]),
                geometry_stops: address(&self.stops[2]),
                approximate: false,
                fetch_assumed: false,
                interpolation_assumed: false,
                placeholder: false,
                loaded: false,
                footprint_assumed: false,
                store_depth_assumed: false,
                fill: false,
                images: [None; 2],
                stored: Vec::new(),
                written: None,
                learned: None,
                slots_passed_over: 0,
            },
            index: Some(address(&self.indices)),
            resource: Some(self.target.clone()),
        }
    }
}

/// The bytes of one dword.
const DWORD: usize = 4;

/// A buffer in an upload heap holding `dwords`.
fn uploaded(gpu: &GpuContext, dwords: &[u32]) -> ID3D12Resource {
    let bytes = std::mem::size_of_val(dwords);
    let buffer = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_UPLOAD,
        &buffer_desc(bytes as u64),
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
    )
    .unwrap();
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the buffer is `bytes` long, mapped until Unmap, and `dwords`
    // is that long. The empty range says nothing is read.
    unsafe {
        buffer
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
            .unwrap();
        std::ptr::copy_nonoverlapping(dwords.as_ptr().cast::<u8>(), mapped.cast::<u8>(), bytes);
        buffer.Unmap(0, None);
    }
    buffer
}

/// The first dword of `buffer`, once the GPU has run everything sent.
/// `buffer` is in the common state between lists, as every buffer is: the
/// copy promotes it to a copy source and it decays again after the list.
fn first_dword(gpu: &GpuContext, buffer: &ID3D12Resource) -> u32 {
    let readback = committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(DWORD as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    // SAFETY: both buffers live until the GPU has run the list.
    run(gpu, |list| unsafe {
        list.CopyBufferRegion(&readback, 0, buffer, 0, DWORD as u64);
    });
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: DWORD,
    };
    // SAFETY: the buffer is one dword, mapped until Unmap.
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let dword = mapped.cast::<u32>().read_unaligned();
        readback.Unmap(0, None);
        dword
    }
}

/// The answers for one [`Scene`]: its pipeline for [`KNOWN`], its target
/// for [`TARGET_HANDLE`], its four buffers and its index buffer, when
/// `index` names one, for any title index buffer. The one root
/// signature object is the pipeline's and the draw's, and the scene keeps
/// every resource alive and the target in the render target state.
struct Fixed {
    state: ID3D12PipelineState,
    root: ID3D12RootSignature,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
    arguments: Arguments,
    index: Option<u64>,
    /// The host resource behind [`TITLE_RESOURCE`]: the scene's target.
    resource: Option<ID3D12Resource>,
}

impl Resolve for Fixed {
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        (description == KNOWN)
            .then(|| Pipeline {
                state: self.state.clone(),
                root: self.root.clone(),
                wide: false,
                waited: true,
                waves: None,
                tables: None,
                reads_learned: false,
            })
            .ok_or(Unresolved::Pipeline)
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (target.handle == TARGET_HANDLE).then_some(self.view)
    }

    fn index_buffer(&self, _buffer: &IndexBuffer) -> Option<u64> {
        self.index
    }

    fn arguments(&self, _draw: &Draw) -> Result<Arguments, Unresolved> {
        Ok(self.arguments.clone())
    }

    fn resource(&self, barrier: &Barrier) -> Option<Held> {
        self.resource
            .clone()
            .filter(|_| barrier.resource == TITLE_RESOURCE)
            .map(Held::Made)
    }

    /// The scene's entries stop nowhere: what they write is a marker.
    fn stopped(&self, _stops: u64) -> bool {
        false
    }
}

/// The recorded pipeline command for the description numbered
/// `description`.
fn pipeline(description: usize) -> Command {
    Command::Pipeline(recorded::Pipeline {
        description,
        state_carried: true,
        topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
        plan_changed: None,
        mesh: false,
        depth_unnamed: false,
        rectangle_cull_ignored: false,
    })
}

/// A made-up resource object, which the resolver here never reads.
const RESOURCE: u64 = 0x7000;

/// What slot 50 or 52 copies for a handle holding a render target view
/// of [`RESOURCE`].
fn view_entry(r: &mut Recording) -> recorded::Span {
    target_fixture::render_target_entry(r, target_fixture::COLOR_FORMAT, RESOURCE)
}

/// The recorded command binding the one render target at `handle`.
fn target(r: &mut Recording, handle: u64) -> Command {
    target_fixture::bound_render_target(r, handle, target_fixture::COLOR_FORMAT, RESOURCE)
}

/// The commands that clear the target and set every piece of state a draw
/// into it needs, the known pipeline and the known target last.
fn prologue(r: &mut Recording) -> Vec<Command> {
    let le = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let side = SIDE as f32;
    let color = r.copy(&le(&CLEAR)).unwrap();
    let rects = r.copy(&[]).unwrap();
    let viewport = r.copy(&le(&[0.0, 0.0, side, side, 0.0, 1.0])).unwrap();
    let scissor: Vec<u8> = [0, 0, SIDE as i32, SIDE as i32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let scissor = r.copy(&scissor).unwrap();
    let factor = r.copy(&le(&[1.0; 4])).unwrap();
    let view = view_entry(r);
    vec![
        Command::ClearRenderTarget {
            handle: TARGET_HANDLE,
            color,
            rects,
            view,
        },
        Command::Viewports(viewport),
        Command::Scissors(scissor),
        Command::BlendFactor(factor),
        Command::Topology(Topology::TriangleList),
        pipeline(KNOWN),
        Command::GraphicsRootSignature(1),
        target(r, TARGET_HANDLE),
    ]
}

/// Two hand-built lists. The first clears the target, draws the points,
/// then makes three draws that must be refused: from start instance 1, with
/// an unknown description, and to an unknown target. The second is a lone
/// draw, which inherits nothing from the first.
fn recordings() -> [Recording; 2] {
    let draw = |start_instance| Command::Draw {
        vertices: POINTS.len() as u32 * CORNERS,
        instances: 1,
        start_vertex: 0,
        start_instance,
    };
    let mut r = Recording::new();
    let mut commands = prologue(&mut r);
    let unknown = target(&mut r, UNKNOWN_HANDLE);
    commands.extend([
        draw(0),
        draw(1),
        pipeline(UNKNOWN),
        draw(0),
        pipeline(KNOWN),
        unknown,
        draw(0),
    ]);
    for command in commands {
        r.push(command);
    }
    let mut lone = Recording::new();
    lone.push(draw(0));
    [r, lone]
}

/// How many of `executed`'s draws were refused for each of `reasons`, and
/// that no other draw was refused.
fn refused(executed: &Executed, reasons: &[(Unresolved, u64)]) {
    for &(why, count) in reasons {
        assert_eq!(executed.draws_refused.of(why), count, "{why:?}");
    }
    let all: u64 = reasons.iter().map(|&(_, count)| count).sum();
    assert_eq!(executed.draws_refused.total(), all, "{executed:?}");
}

/// What this proves: the pixels and the markers, on WARP. [`warp`] turns
/// the debug layer off, so it does not prove the replayer's calls valid to
/// D3D12. The depth target, more than one target and resource state changes
/// are not exercised.
#[test]
fn a_recorded_list_is_replayed_into_its_target_and_the_rest_refused() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
        .unwrap();
    assert!(heaps.replays_lists());
    let [first, lone] = recordings();
    let timeline = gpu.queue().timeline();
    let sent = timeline.sent();
    let executed = heaps.execute(&[&first, &lone]);
    assert_eq!(timeline.sent(), sent + 1, "one host list for the execute");
    // What waits for the list is made only once the GPU has run it, and
    // a settle returns only then (§12.4 step 23).
    let list_ran = Arc::new(AtomicBool::new(false));
    let seen = list_ran.clone();
    let on = gpu.clone();
    // A free waits for a held write into its pages (§12.4 step 62).
    let page = 0u64;
    let at = std::ptr::addr_of!(page) as u64;
    heaps.after_work(
        vec![(at, 8)],
        Box::new(move || {
            let ran = on.queue().timeline().completed() > sent;
            seen.store(ran, Ordering::SeqCst);
        }),
    );
    let mut made_before_free = false;
    heaps.release(at, 8, &mut || {
        made_before_free = list_ran.load(Ordering::SeqCst);
        true
    });
    assert!(made_before_free, "a free ran before the held write");
    heaps.settle();
    assert!(
        timeline.completed() >= timeline.sent(),
        "settle returned before the GPU had run the list"
    );
    assert!(
        list_ran.load(Ordering::SeqCst),
        "a write held for the list was made before the GPU had run it"
    );
    assert_eq!((executed.draws_made, executed.draws_waited), (1, 1));
    assert_eq!(executed.clears_made, 1);
    assert_eq!(executed.clears_refused.total(), 0);
    refused(
        &executed,
        &[
            (Unresolved::State, 2),
            (Unresolved::Pipeline, 1),
            (Unresolved::Targets, 1),
        ],
    );

    let pixels = read_back(
        &gpu,
        &scene.target,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        timeline.sent(),
    );
    let mut want = vec![CLEARED; (SIDE * SIDE) as usize];
    for [x, y] in POINTS {
        want[(y * SIDE + x) as usize] = COLOUR;
    }
    assert_eq!(pixels, want, "{pixels:06x?}");
    // Each stage wrote its own buffer: swapped parameters would swap these.
    assert_eq!(first_dword(&gpu, &scene.stops[0]), VERTEX_MARKER);
    assert_eq!(first_dword(&gpu, &scene.stops[1]), PIXEL_MARKER);
    assert_eq!(first_dword(&gpu, &scene.stops[2]), GEOMETRY_MARKER);

    // A second execute reuses the one slot, its last list long run.
    let again = heaps.execute(&[&first]);
    assert_eq!((again.draws_made, again.clears_made), (1, 1));
    assert_eq!(
        timeline.sent(),
        sent + 6,
        "the first list, four reads, then one more list"
    );
    drop(heaps);
}

/// The value a [`Gated`]'s gate is signalled to, to open it.
const OPEN: u64 = 1;

/// A scene's answers, for a queue held at `gate`. The gate opens twice
/// [`watch::SLOW`] after the made draws are first counted, which is where a
/// list is split, so the wait for that list is a slow one. Keeps how many
/// draws were made and shown to have run each time their lines are asked
/// for.
struct Gated {
    scene: Fixed,
    gate: ID3D12Fence,
    made: AtomicUsize,
    asked: Arc<Mutex<Vec<(usize, usize)>>>,
}

impl Resolve for Gated {
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        self.scene.pipeline(description)
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.scene.render_target(target)
    }

    fn arguments(&self, draw: &Draw) -> Result<Arguments, Unresolved> {
        self.made.fetch_add(1, Ordering::SeqCst);
        self.scene.arguments(draw)
    }

    fn pending_count(&self) -> usize {
        let gate = self.gate.clone();
        std::thread::spawn(move || {
            std::thread::sleep(2 * watch::SLOW);
            // SAFETY: the fence is live. Opening twice changes nothing.
            unsafe { gate.Signal(OPEN) }.unwrap();
        });
        self.made.load(Ordering::SeqCst)
    }

    fn pending_lines(&self, _last: usize, ran: usize) -> Vec<String> {
        let made = self.made.load(Ordering::SeqCst);
        self.asked.lock().unwrap().push((made, ran));
        Vec::new()
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 111): when the GPU
/// takes long to run a list a draw past the bound split, the lines asked
/// for are of that list's draws as not shown to have run, and of the draw
/// it was split for, made last.
#[test]
fn a_slow_list_that_is_split_names_its_draws_as_not_shown_to_have_run() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    // SAFETY: the device is live.
    let gate: ID3D12Fence = unsafe { gpu.device().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let asked = Arc::default();
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(
            gpu.clone(),
            Box::new(Gated {
                scene: scene.resolver(),
                gate: gate.clone(),
                made: AtomicUsize::new(0),
                asked: Arc::clone(&asked),
            }),
        )
        .unwrap();
    let mut list = Recording::new();
    for command in prologue(&mut list) {
        list.push(command);
    }
    for _ in 0..=HANG_PIECES_LOGGED {
        list.push(Command::Draw {
            vertices: CORNERS,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        });
    }
    // SAFETY: the queue and the fence are live.
    unsafe { gpu.queue().raw().Wait(&gate, OPEN) }.unwrap();
    let executed = heaps.execute(&[&list]);
    // SAFETY: the fence is live. For an execute that split no list.
    unsafe { gate.Signal(OPEN) }.unwrap();
    heaps.settle();
    let made = HANG_PIECES_LOGGED + 1;
    assert_eq!(executed.draws_made, made as u64, "{executed:?}");
    assert_eq!(asked.lock().unwrap().first(), Some(&(made, 0)));
    drop(heaps);
}

/// What this proves (docs/shader-draw-form.md §12.4 step 126): the samples
/// each query of the title counts, also where queries overlap and their
/// draws go to two host lists, and which counts are not known.
#[test]
fn a_query_counts_the_samples_of_its_draws_across_host_lists() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
        .unwrap();
    let query = |index| Query {
        heap: 0x5000,
        index,
    };
    let resolve = |count| {
        Command::ResolveQueries(QueryResolve {
            first: query(0),
            count,
            buffer: 0x6000,
            at: 0x8000,
        })
    };
    // Each point's triangle covers one pixel, of one sample.
    let draw = |points| Command::Draw {
        vertices: points * CORNERS,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    };
    let [all, one] = [draw(POINTS.len() as u32), draw(1)];
    let mut r = Recording::new();
    let mut commands = prologue(&mut r);
    // No point lies in this pixel.
    let corner: Vec<u8> = [0i32, 0, 1, 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let corner = Command::Scissors(r.copy(&corner).unwrap());
    commands.extend([
        all,
        Command::BeginQuery(query(0)),
        all,
        Command::BeginQuery(query(1)),
    ]);
    // More draws than one host list holds.
    commands.extend([one; HANG_PIECES_LOGGED]);
    commands.extend([
        Command::EndQuery(query(1)),
        one,
        Command::EndQuery(query(0)),
        all,
        Command::BeginQuery(query(2)),
        one,
        pipeline(UNKNOWN),
        one,
        pipeline(KNOWN),
        Command::EndQuery(query(2)),
        corner,
        Command::BeginQuery(query(3)),
        all,
        Command::EndQuery(query(3)),
    ]);
    for command in commands {
        r.push(command);
    }
    // The title resolves in another list, here with a query never begun.
    let mut resolving = Recording::new();
    resolving.push(resolve(5));
    let timeline = gpu.queue().timeline();
    let sent = timeline.sent();
    let executed = heaps.execute(&[&r, &resolving]);
    assert!(timeline.sent() > sent + 1, "the list was not split");
    refused(&executed, &[(Unresolved::Pipeline, 1)]);
    assert_eq!(
        (executed.query_results, executed.query_results_unknown),
        (5, 2)
    );
    let first = heaps.query_results();
    heaps.settle();
    assert!(heaps.query_results().is_empty(), "given once");

    // The next execute counts query 1 again, on a queue that is held, and
    // resolves the others as the last left them.
    // SAFETY: the device is live.
    let gate: ID3D12Fence = unsafe { gpu.device().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let mut r = Recording::new();
    let mut commands = prologue(&mut r);
    commands.extend([
        Command::BeginQuery(query(1)),
        one,
        Command::EndQuery(query(1)),
        resolve(2),
        resolve(1),
    ]);
    for command in commands {
        r.push(command);
    }
    // SAFETY: the queue and the fence are live.
    unsafe { gpu.queue().raw().Wait(&gate, OPEN) }.unwrap();
    heaps.execute(&[&r]);
    let mut again = heaps.query_results();
    let early = again.pop().unwrap()();
    // SAFETY: the fence is live.
    unsafe { gate.Signal(OPEN) }.unwrap();
    heaps.settle();
    let not_counted = Err(Unknown::NotCounted);
    assert_eq!(early, [not_counted], "read before the GPU had run the list");

    let read = |reads: Vec<ReadSamples>| reads.into_iter().map(|read| read()).collect::<Vec<_>>();
    let points = POINTS.len() as u64;
    let many = HANG_PIECES_LOGGED as u64;
    let whole = Ok(points + many + 1);
    let counted = [whole, Ok(many), not_counted, Ok(0), not_counted];
    assert_eq!(read(first), [counted]);
    assert_eq!(read(again), [[whole, Ok(1)]]);
    drop(heaps);
}

/// A scene's answers, for a draw whose stop is asked for on one thread while
/// another settles its execute: each answer takes a moment, and is that it
/// stopped once [`Resolve::ran`] has freed its `stops` buffers.
struct Asked {
    scene: Fixed,
    /// Whether a stop was asked for, and whether the buffers were freed.
    seen: Mutex<[bool; 2]>,
    changed: Condvar,
}

impl Resolve for Asked {
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        self.scene.pipeline(description)
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.scene.render_target(target)
    }

    fn arguments(&self, draw: &Draw) -> Result<Arguments, Unresolved> {
        self.scene.arguments(draw)
    }

    fn stopped(&self, _stops: u64) -> bool {
        let mut seen = self.seen.lock().unwrap();
        seen[0] = true;
        self.changed.notify_all();
        let moment = Duration::from_millis(200);
        let waited = self
            .changed
            .wait_timeout_while(seen, moment, |[_, ran]| !*ran);
        waited.unwrap().0[1]
    }

    fn ran(&self) -> StopsRead {
        self.seen.lock().unwrap()[1] = true;
        self.changed.notify_all();
        StopsRead::default()
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 136): while the
/// results of a query are read on one thread, a settle on another frees no
/// `stops` buffer of its draws.
#[test]
fn a_settle_waits_for_a_read_of_its_querys_stops() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let asked = Arc::new(Asked {
        scene: scene.resolver(),
        seen: Mutex::new([false; 2]),
        changed: Condvar::new(),
    });
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(asked.clone()))
        .unwrap();
    let query = Query {
        heap: 0x5000,
        index: 0,
    };
    let mut list = Recording::new();
    let mut commands = prologue(&mut list);
    commands.extend([
        Command::BeginQuery(query),
        Command::Draw {
            vertices: CORNERS,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        },
        Command::EndQuery(query),
        Command::ResolveQueries(QueryResolve {
            first: query,
            count: 1,
            buffer: 0x6000,
            at: 0x8000,
        }),
    ]);
    commands.into_iter().for_each(|command| list.push(command));
    heaps.execute(&[&list]);
    let read = heaps.query_results().pop().unwrap();
    gpu.queue().wait_idle().unwrap();
    let counts = std::thread::scope(|threads| {
        let reading = threads.spawn(read);
        let seen = asked.seen.lock().unwrap();
        let long = Duration::from_secs(10);
        let asking = asked
            .changed
            .wait_timeout_while(seen, long, |[asked, _]| !*asked);
        drop(asking.unwrap());
        heaps.settle();
        reading.join().unwrap()
    });
    assert_eq!(counts, [Ok(1)]);
    assert_eq!(*asked.seen.lock().unwrap(), [true; 2], "asked and settled");
    drop(heaps);
}

/// What this proves (docs/shader-draw-form.md §12.4 step 126): a query begun
/// again frees the host queries of its last count, so a run that asks each
/// frame never uses them up.
#[test]
fn a_query_begun_again_frees_its_host_queries() {
    /// More counts than the host has queries.
    const EXECUTES: u32 = 16 * 1024 / 64 + 1;
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
        .unwrap();
    let mut list = Recording::new();
    for command in prologue(&mut list) {
        list.push(command);
    }
    let query = |index| Query {
        heap: 0x5000,
        index,
    };
    for index in 0..64 {
        list.push(Command::BeginQuery(query(index)));
        list.push(Command::Draw {
            vertices: CORNERS,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        });
        list.push(Command::EndQuery(query(index)));
    }
    list.push(Command::ResolveQueries(QueryResolve {
        first: query(0),
        count: 64,
        buffer: 0x6000,
        at: 0x8000,
    }));
    for _ in 0..EXECUTES {
        let executed = heaps.execute(&[&list]);
        assert_eq!(executed.query_results_unknown, 0);
        drop(heaps.query_results());
    }
    heaps.settle();
    drop(heaps);
}

#[test]
fn a_run_resolver_makes_nothing_and_submits_nothing() {
    let (_turn, gpu) = require_gpu!(warp());
    let [first, lone] = recordings();
    let timeline = gpu.queue().timeline();
    let sent = timeline.sent();
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(Unproven))
        .unwrap();
    let executed = heaps.execute(&[&first, &lone]);
    assert_eq!((executed.draws_made, executed.clears_made), (0, 0));
    refused(
        &executed,
        &[(Unresolved::Pipeline, 3), (Unresolved::State, 2)],
    );
    assert_eq!(executed.clears_refused.of(Unresolved::Targets), 1);
    assert_eq!(executed.clears_refused.total(), 1);
    assert_eq!(timeline.sent(), sent, "nothing made, nothing submitted");
    assert_eq!(heaps.opened(), 0);

    // Heaps with no replayer record nothing and refuse as a GPU that
    // replays nothing does.
    let plain = TitleHeaps::new(gpu.device().clone());
    assert!(!plain.replays_lists());
    let executed = plain.execute(&[&first, &lone]);
    refused(&executed, &[(Unresolved::Host, 3), (Unresolved::State, 2)]);
    assert_eq!(executed.clears_refused.of(Unresolved::Host), 1);
    assert_eq!(timeline.sent(), sent);
    assert!(plain.frame().is_none() && heaps.frame().is_none());
}

/// A resolver whose pipelines all still compile, keeping each description
/// it is asked to raise, with its tier, in order.
#[derive(Default)]
struct StillCompiling {
    raised: Mutex<Vec<(usize, Tier)>>,
}

impl Resolve for StillCompiling {
    fn pipeline(&self, _description: usize) -> Result<Pipeline, Unresolved> {
        Err(Unresolved::PipelineCompiling)
    }

    fn urgent_pipeline(&self, description: usize, tier: Tier) {
        self.raised.lock().unwrap().push((description, tier));
    }
}

/// The description number the mesh dispatch below binds.
const MESH: usize = 9;

/// One list whose only work is a mesh dispatch of one group under the mesh
/// pipeline described as [`MESH`].
fn mesh_recording() -> Recording {
    let mut r = Recording::new();
    let mut commands = prologue(&mut r);
    let Command::Pipeline(described) = pipeline(MESH) else {
        unreachable!("a pipeline command");
    };
    commands.extend([
        Command::Pipeline(recorded::Pipeline {
            mesh: true,
            ..described
        }),
        Command::DispatchMesh { x: 1, y: 1, z: 1 },
    ]);
    for command in commands {
        r.push(command);
    }
    r
}

/// What this proves (docs/shader-draw-form.md §12.4 steps 51 and 70): a
/// plain draw refused while its pipeline compiles raises that pipeline's
/// entries to `DrawRefused`, a mesh dispatch to `MeshRefused`, each once a
/// description however many draws and executes ask for it; a draw refused
/// before its pipeline is asked for raises nothing.
#[test]
fn a_draw_refused_while_its_pipeline_compiles_raises_its_entries_once() {
    let (_turn, gpu) = require_gpu!(warp());
    let compiling = Arc::new(StillCompiling::default());
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(compiling.clone()))
        .unwrap();
    let [first, lone] = recordings();
    let executed = heaps.execute(&[&lone]);
    refused(&executed, &[(Unresolved::State, 1)]);
    assert_eq!(*compiling.raised.lock().unwrap(), [], "no pipeline bound");
    for _ in 0..2 {
        // Two draws of `KNOWN`, one of `UNKNOWN` and one with a start
        // instance, then the mesh dispatch.
        let executed = heaps.execute(&[&first, &mesh_recording()]);
        refused(
            &executed,
            &[(Unresolved::PipelineCompiling, 4), (Unresolved::State, 1)],
        );
    }
    assert_eq!(
        *compiling.raised.lock().unwrap(),
        [
            (KNOWN, Tier::DrawRefused),
            (UNKNOWN, Tier::DrawRefused),
            (MESH, Tier::MeshRefused)
        ]
    );
}

/// One list that binds an R16 index buffer at [`TITLE_INDICES`] and makes
/// one indexed draw of its last three indices: the third point's corners.
fn indexed_recording() -> Recording {
    let mut r = Recording::new();
    let mut commands = prologue(&mut r);
    commands.extend([
        Command::IndexBuffer(Some(IndexBuffer {
            address: TITLE_INDICES,
            size: (INDICES.len() * DWORD) as u32,
            format: IndexFormat::R16,
        })),
        Command::DrawIndexed {
            indices: CORNERS,
            instances: 1,
            start_index: CORNERS,
            base_vertex: 0,
            start_instance: 0,
        },
    ]);
    for command in commands {
        r.push(command);
    }
    r
}

/// What this proves: the replayer binds the host index buffer its resolver
/// names, in the recorded format, and draws from the recorded start index,
/// so only the third point is drawn; with no host buffer named, the draw is
/// refused and nothing is drawn. On WARP, with the debug layer off.
#[test]
fn an_indexed_draw_uses_the_resolved_index_buffer_or_is_refused_without_one() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let list = indexed_recording();
    let timeline = gpu.queue().timeline();

    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
        .unwrap();
    let executed = heaps.execute(&[&list]);
    assert_eq!(executed.draws_made, 1, "{executed:?}");
    refused(&executed, &[]);
    let pixels = read_back(
        &gpu,
        &scene.target,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        timeline.sent(),
    );
    let mut want = vec![CLEARED; (SIDE * SIDE) as usize];
    let [x, y] = POINTS[2];
    want[(y * SIDE + x) as usize] = COLOUR;
    assert_eq!(pixels, want, "{pixels:06x?}");
    drop(heaps);

    let unnamed = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(
            gpu.clone(),
            Box::new(Fixed {
                index: None,
                ..scene.resolver()
            }),
        )
        .unwrap();
    let executed = unnamed.execute(&[&list]);
    assert_eq!((executed.draws_made, executed.clears_made), (0, 1));
    refused(&executed, &[(Unresolved::IndexBuffer, 1)]);
    let pixels = read_back(
        &gpu,
        &scene.target,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        timeline.sent(),
    );
    assert_eq!(pixels, vec![CLEARED; (SIDE * SIDE) as usize]);
    drop(unnamed);
}

/// The counts of [`TITLE_RESOURCE`]'s texture: a 2D one of one mip level.
fn part_counts() -> PartCounts {
    let desc = target_fixture::texture_desc(RGBA8, 1, 1);
    PartCounts::of(&resource_description(&desc.try_into().unwrap())).unwrap()
}

/// One texture barrier record on [`TITLE_RESOURCE`] from layout `before`
/// to `after`, flags 0, every subresource, in the PC layout.
fn barrier_record(before: u32, after: u32) -> Vec<u8> {
    let barrier = anaconda_memory::list::barrier::TextureBarrier {
        resource: TITLE_RESOURCE,
        sync: [0, 0],
        access: [0, 0],
        layout: [before, after],
        range: anaconda_memory::list::barrier::ALL_SUBRESOURCES,
        counts: Some(part_counts()),
    };
    barrier.to_record().to_vec()
}

/// One list that moves the target from render target to shader resource
/// and back, binds it and clears it.
fn barrier_recording() -> Recording {
    use anaconda_memory::list::barrier::{LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE};
    let mut r = Recording::new();
    let to_read = r
        .copy(&barrier_record(
            LAYOUT_RENDER_TARGET,
            LAYOUT_SHADER_RESOURCE,
        ))
        .unwrap();
    let back = r
        .copy(&barrier_record(
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_RENDER_TARGET,
        ))
        .unwrap();
    let le: Vec<u8> = CLEAR.iter().flat_map(|v| v.to_le_bytes()).collect();
    let color = r.copy(&le).unwrap();
    let rects = r.copy(&[]).unwrap();
    let view = view_entry(&mut r);
    let bind = target(&mut r, TARGET_HANDLE);
    for command in [
        Command::Barrier(to_read),
        Command::Barrier(back),
        bind,
        Command::ClearRenderTarget {
            handle: TARGET_HANDLE,
            color,
            rects,
            view,
        },
    ] {
        r.push(command);
    }
    r
}

/// What this proves: the replayer applies recorded barriers on the host
/// resource its resolver names, in order, so a clear after them lands on a
/// target the list left in the render target state. On WARP, with the
/// debug layer off, so it does not prove each barrier's before state valid
/// to D3D12.
#[test]
fn recorded_barriers_are_applied_in_order_around_a_clear() {
    let (_turn, gpu) = require_gpu!(warp());
    let scene = Scene::new(&gpu);
    let list = barrier_recording();
    let timeline = gpu.queue().timeline();
    let sent = timeline.sent();
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
        .unwrap();
    let executed = heaps.execute(&[&list]);
    assert_eq!((executed.barriers_made, executed.clears_made), (2, 1));
    assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
    assert_eq!(timeline.sent(), sent + 1, "one host list for the execute");
    let pixels = read_back(
        &gpu,
        &scene.target,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        timeline.sent(),
    );
    assert_eq!(pixels, vec![CLEARED; (SIDE * SIDE) as usize]);
    drop(heaps);
}

/// What this proves: a run's resolver names no resource, so the first
/// barrier is refused for it and leaves the resource out of step; so is the
/// second, though it brings the title's layout back to where it was; the
/// clear after them, of another resource, reaches the resolver, which names
/// no target; and nothing is submitted.
#[test]
fn a_run_resolver_applies_no_barrier() {
    let (_turn, gpu) = require_gpu!(warp());
    let list = barrier_recording();
    let timeline = gpu.queue().timeline();
    let sent = timeline.sent();
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(Unproven))
        .unwrap();
    let executed = heaps.execute(&[&list]);
    assert_eq!(executed.barriers_made, 0);
    assert_eq!(executed.barriers_refused.of(Unresolved::Resource), 2);
    assert_eq!(executed.barriers_refused.total(), 2, "{executed:?}");
    assert_eq!(executed.clears_refused.of(Unresolved::Targets), 1);
    assert_eq!(executed.clears_refused.total(), 1, "{executed:?}");
    assert_eq!(timeline.sent(), sent, "nothing made, nothing submitted");
}

/// The api's descriptions when none can be made into a pipeline.
struct NoDescriptions;

impl Descriptions for NoDescriptions {
    fn make(
        &self,
        description: usize,
        _make: &mut dyn FnMut(&anaconda_memory::DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        Err(format!("no description {description}"))
    }
}

/// `DXGI_FORMAT_R8G8B8A8_UNORM`, which [`read_back`] reads.
const RGBA8: u32 = 28;

/// A view of `kind` over [`TITLE_RESOURCE`], a 2D texture of one mip in
/// `format`, and the bytes slot 50 or 52 copies for a target holding it.
fn title_view(kind: TargetKind, format: u32) -> (TargetView, Vec<u8>) {
    let desc = target_fixture::texture_desc(format, 1, 1);
    let view = match kind {
        TargetKind::RenderTarget => target_fixture::render_target_desc(format, 0),
        TargetKind::Depth => target_fixture::depth_desc(
            format,
            anaconda_memory::list::target::DSV_TEXTURE2D,
            0,
            0,
            0,
        ),
    };
    let made = TargetView::checked(kind, TITLE_RESOURCE, &view, &desc).unwrap();
    let entry = target_fixture::entry(&made, &desc);
    (made, entry)
}

/// One list as the title's frame orders it around a draw: a barrier into
/// the render target layout before the host has a texture for the
/// resource, a clear of it, a barrier back to shader resource, then a draw
/// of a listed description and one of a description not listed.
fn resolved_recording() -> Recording {
    use anaconda_memory::list::barrier::{LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE};
    let mut r = Recording::new();
    let le = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let into = r
        .copy(&barrier_record(
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_RENDER_TARGET,
        ))
        .unwrap();
    let out = r
        .copy(&barrier_record(
            LAYOUT_RENDER_TARGET,
            LAYOUT_SHADER_RESOURCE,
        ))
        .unwrap();
    let (_, entry) = title_view(TargetKind::RenderTarget, RGBA8);
    let view = r.copy(&entry).unwrap();
    let color = r.copy(&le(&CLEAR)).unwrap();
    let rects = r.copy(&[]).unwrap();
    let side = target_fixture::SIDE as f32;
    let viewport = r.copy(&le(&[0.0, 0.0, side, side, 0.0, 1.0])).unwrap();
    let scissor: Vec<u8> = [0, 0, side as i32, side as i32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let scissor = r.copy(&scissor).unwrap();
    let factor = r.copy(&le(&[1.0; 4])).unwrap();
    let bind = Command::RenderTargets(RenderTargets {
        count: 1,
        handles: Some(r.copy(&TARGET_HANDLE.to_le_bytes()).unwrap()),
        single_range: false,
        depth: None,
        views: Some(r.copy(&entry).unwrap()),
        depth_view: None,
    });
    let draw = Command::Draw {
        vertices: CORNERS,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    };
    for command in [
        Command::Barrier(into),
        Command::ClearRenderTarget {
            handle: TARGET_HANDLE,
            color,
            rects,
            view,
        },
        Command::Barrier(out),
        Command::Viewports(viewport),
        Command::Scissors(scissor),
        Command::BlendFactor(factor),
        Command::Topology(Topology::TriangleList),
        Command::GraphicsRootSignature(1),
        bind,
        pipeline(KNOWN),
        draw,
        pipeline(UNKNOWN),
        draw,
    ] {
        r.push(command);
    }
    r
}

/// What this proves: the run's resolver notes a barrier on a resource it
/// has no texture for, makes the texture at the first view that names it
/// in the state that barrier left, clears it through the view it makes,
/// applies the next barrier on it, and names a pipeline only for a listed
/// description; a depth view is refused as a render target. On WARP, with the debug layer off, so it does not prove the
/// states valid to D3D12.
#[test]
fn the_run_resolver_makes_textures_and_views_for_clears_and_barriers() {
    let (_turn, gpu) = require_gpu!(warp());
    let device = gpu.device().clone();
    let heaps = TitleHeaps::new(device)
        .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), [KNOWN].into())
        .unwrap();
    assert!(heaps.host_target(TITLE_RESOURCE).is_none());
    let executed = heaps.execute(&[&resolved_recording()]);
    assert_eq!(executed.barriers_made, 2, "{executed:?}");
    assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
    assert_eq!(executed.clears_made, 1, "{executed:?}");
    refused(
        &executed,
        &[(Unresolved::PipelineNotMade, 1), (Unresolved::Pipeline, 1)],
    );
    let texture = heaps
        .host_target(TITLE_RESOURCE)
        .expect("made at the clear");
    let pixels = read_back(
        &gpu,
        &texture,
        D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        gpu.queue().timeline().sent(),
    );
    let side = target_fixture::SIDE as usize;
    assert_eq!(pixels, vec![CLEARED; side * side]);

    // A depth view is never a render target, whatever resource it is over.
    let (depth, _) = title_view(TargetKind::Depth, target_fixture::DEPTH_FORMAT);
    let resource = target_fixture::texture_desc(target_fixture::DEPTH_FORMAT, 1, 1)
        .try_into()
        .unwrap();
    let as_depth = Target {
        handle: TARGET_HANDLE,
        view: depth,
        resource,
        address: 0,
    };
    let resolver = heaps.resolver().expect("replays through the resolver");
    assert!(resolver.render_target(&as_depth).is_none());
    drop(heaps);
}

/// One list that clears [`TITLE_RESOURCE`]'s target, an RGBA8 texture whose
/// description holds the resource flags `flags`, then moves it into
/// unordered access, through a write's barrier there, and out to the direct
/// queue's read layout.
fn unordered_recording(flags: u32) -> Recording {
    use anaconda_memory::list::barrier::{
        LAYOUT_DIRECT_QUEUE_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE,
        LAYOUT_UNORDERED_ACCESS,
    };
    let (made, _) = title_view(TargetKind::RenderTarget, RGBA8);
    let desc = target_fixture::with_flags(target_fixture::texture_desc(RGBA8, 1, 1), flags);
    let mut r = Recording::new();
    let barriers = [
        [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
        [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS],
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_QUEUE_GENERIC_READ],
    ]
    .map(|[before, after]| Command::Barrier(r.copy(&barrier_record(before, after)).unwrap()));
    let color: Vec<u8> = CLEAR.iter().flat_map(|v| v.to_le_bytes()).collect();
    let clear = Command::ClearRenderTarget {
        handle: TARGET_HANDLE,
        color: r.copy(&color).unwrap(),
        rects: r.copy(&[]).unwrap(),
        view: r.copy(&target_fixture::entry(&made, &desc)).unwrap(),
    };
    let [first, rest @ ..] = barriers;
    for command in [first, clear].into_iter().chain(rest) {
        r.push(command);
    }
    r
}

/// What this proves (docs/shader-draw-form.md §12.4, 83): a target whose
/// description allows unordered access gets a host texture that goes into
/// it, stays there over a write's barrier and comes out readable with what
/// it held, in a read state a colour texture has; one that does not allow
/// it refuses the barrier in, and so the resource stays out of step until
/// a barrier the host can apply.
#[test]
fn a_target_goes_into_unordered_access_and_back_where_its_description_allows_it() {
    use anaconda_memory::list::barrier::{
        STATE_COPY_SOURCE, STATE_DEPTH_READ, STATE_TEXTURE_READ, STATE_UNORDERED_ACCESS,
    };
    let (_turn, gpu) = require_gpu!(warp());
    let side = target_fixture::SIDE as usize;
    for (flags, made, refused) in [(0x30_0004, 4, 0), (0x30_0000, 2, 2)] {
        let heaps = TitleHeaps::new(gpu.device().clone())
            .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), [KNOWN].into())
            .unwrap();
        let executed = heaps.execute(&[&unordered_recording(flags)]);
        assert_eq!(executed.clears_made, 1, "{executed:?}");
        assert_eq!(executed.barriers_made, made, "{flags:#x}: {executed:?}");
        let of = executed.barriers_refused.of(Unresolved::Resource);
        assert_eq!(of, refused, "{flags:#x}: {executed:?}");
        assert_eq!(executed.barriers_refused.total(), refused, "{executed:?}");
        let parts = Parts::all(part_counts());
        let held = heaps.resolver().unwrap().states(TITLE_RESOURCE, parts)[0].unwrap();
        assert_eq!(held, STATE_TEXTURE_READ & !STATE_DEPTH_READ, "{flags:#x}");
        assert_eq!(
            held & (STATE_COPY_SOURCE | STATE_UNORDERED_ACCESS),
            STATE_COPY_SOURCE
        );
        let pixels = read_back(
            &gpu,
            &heaps.host_target(TITLE_RESOURCE).unwrap(),
            D3D12_RESOURCE_STATES(held as i32),
            gpu.queue().timeline().sent(),
        );
        assert_eq!(pixels, vec![CLEARED; side * side], "{flags:#x}");
        drop(heaps);
    }
}

/// A resolver that makes nothing and keeps each resource the replayer says
/// the title put in unordered access.
struct Opened(Arc<Mutex<Vec<u64>>>);

impl Resolve for Opened {
    fn opened_unordered(&self, resource: u64) {
        self.0.lock().unwrap().push(resource);
    }
}

/// What this proves (docs/shader-draw-form.md §12.4, 83): the replayer
/// tells its resolver of each record into unordered access, though the
/// barrier is refused.
#[test]
fn the_resolver_is_told_of_a_refused_barrier_into_unordered_access() {
    let (_turn, gpu) = require_gpu!(warp());
    let opened = Arc::default();
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_replay(gpu.clone(), Box::new(Opened(Arc::clone(&opened))))
        .unwrap();
    let executed = heaps.execute(&[&unordered_recording(0)]);
    assert_eq!(executed.barriers_made, 0, "{executed:?}");
    assert_eq!(*opened.lock().unwrap(), [TITLE_RESOURCE; 2]);
    drop(heaps);
}

/// Sets its flag when dropped: stands in for a released resource's record.
struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 66): a resource
/// the title released for good is let go of once the execute after its
/// release has settled, not before, so a list recorded before the release
/// and executed after it still finds its texture: then its host texture
/// goes, its record is dropped, and a later execute that names the same
/// object makes a new texture. On WARP.
#[test]
fn a_released_resource_s_texture_goes_once_the_next_execute_settles() {
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), [KNOWN].into())
        .unwrap();
    heaps.execute(&[&resolved_recording()]);
    let first = heaps
        .host_target(TITLE_RESOURCE)
        .expect("made at the clear");
    let dropped = Arc::new(AtomicBool::new(false));
    heaps.resource_released(anaconda_memory::Released {
        resource: TITLE_RESOURCE,
        address: 0,
        bytes: 0,
        keep: Box::new(DropFlag(Arc::clone(&dropped))),
    });
    assert!(!dropped.load(Ordering::SeqCst), "queued, not dropped");
    assert!(heaps.host_target(TITLE_RESOURCE).is_some());
    heaps.finish_work();
    assert!(
        !dropped.load(Ordering::SeqCst),
        "no execute since the release"
    );
    // A list recorded before the release, executed after it.
    heaps.execute(&[&resolved_recording()]);
    let kept = heaps.host_target(TITLE_RESOURCE).expect("still there");
    assert_eq!(first.as_raw(), kept.as_raw());
    drop(kept);
    heaps.finish_work();
    assert!(
        dropped.load(Ordering::SeqCst),
        "dropped once that execute settled"
    );
    assert!(heaps.host_target(TITLE_RESOURCE).is_none());
    heaps.execute(&[&resolved_recording()]);
    let again = heaps.host_target(TITLE_RESOURCE).expect("made again");
    assert_ne!(first.as_raw(), again.as_raw());
    drop(heaps);
}

/// What this proves (docs/shader-draw-form.md §12.4 step 62): a free of a
/// region the GPU never opened, while a list is in flight, takes no wait
/// for the GPU, and the list's draws are made; with
/// `ANACONDA_RELEASE_WAITS_FOR_GPU`'s old rule the same free waits for the
/// list. The waits are read by caller, so the test does not race WARP.
#[test]
fn a_region_never_opened_is_freed_without_a_wait_for_the_list_in_flight() {
    use anaconda_memory::WaitCaller;
    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const BYTES: usize = 0x1_0000;
    let (_turn, gpu) = require_gpu!(warp());
    for (old_rule, release_waits) in [(false, 0), (true, 1)] {
        let scene = Scene::new(&gpu);
        let heaps = TitleHeaps::new(gpu.device().clone())
            .with_release_waits_for_gpu(old_rule)
            .with_draw_replay(gpu.clone(), Box::new(scene.resolver()))
            .unwrap();
        // SAFETY: a fresh allocation, released by the free below.
        let region = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!region.is_null());
        let base = region as u64;
        heaps.commit(base, BYTES as u64).unwrap();
        let [first, lone] = recordings();
        let timeline = gpu.queue().timeline();
        let sent = timeline.sent();
        let executed = heaps.execute(&[&first, &lone]);
        assert_eq!(timeline.sent(), sent + 1, "a list in flight");
        assert!(heaps.release(base, 0, &mut || {
            // SAFETY: the allocation made above, unused since.
            unsafe { VirtualFree(region, 0, MEM_RELEASE) }.is_ok()
        }));
        assert_eq!(heaps.find(base), None, "the region is let go");
        // An execute of nothing settles the list and takes the counts.
        heaps.execute(&[]);
        let waits = heaps.counters().unwrap().gpu_waits.unwrap();
        assert_eq!(
            waits.of(WaitCaller::Release).count,
            release_waits,
            "old rule {old_rule}"
        );
        assert_eq!(waits.count, 1, "the list is waited for once");
        assert_eq!((executed.draws_made, executed.clears_made), (1, 1));
    }
}

/// What this proves: the run's resolver names an index buffer in title
/// memory by the GPU address of the buffer over its region, at the same
/// offset, and names none for one outside a region or past its end.
#[test]
fn the_run_resolver_reads_index_buffers_in_place() {
    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const BYTES: usize = 0x1_0000;
    let (_turn, gpu) = require_gpu!(warp());
    let heaps = TitleHeaps::new(gpu.device().clone())
        .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), [KNOWN].into())
        .unwrap();
    // SAFETY: a fresh allocation, released below.
    let region = unsafe { VirtualAlloc(None, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!region.is_null());
    let base = region as u64;
    heaps.commit(base, BYTES as u64).unwrap();
    let buffer = |address, size| IndexBuffer {
        address,
        size,
        format: IndexFormat::R16,
    };
    let resolver = heaps.resolver().expect("replays through the resolver");
    let (over, offset) = heaps.use_at(base + 0x100).unwrap().unwrap();
    assert_eq!(offset, 0x100);
    // SAFETY: a live buffer.
    let start = unsafe { over.GetGPUVirtualAddress() };
    assert_eq!(
        resolver.index_buffer(&buffer(base + 0x100, 12)),
        Some(start + 0x100)
    );
    assert_eq!(
        resolver.index_buffer(&buffer(base + BYTES as u64 - 2, 2)),
        Some(start + BYTES as u64 - 2)
    );
    assert_eq!(
        resolver.index_buffer(&buffer(base + BYTES as u64 - 2, 4)),
        None,
        "past the end"
    );
    assert_eq!(resolver.index_buffer(&buffer(0x1000, 4)), None, "no region");
    drop(over);
    drop(heaps);
    // SAFETY: allocated above; nothing uses it now.
    unsafe { VirtualFree(region, 0, MEM_RELEASE) }.unwrap();
}
