//! Draws on WARP through the draw form's vertex and pixel entries
//! (docs/shader-draw-form.md §6, step 4): the hand-written vertex and pixel
//! shapes of the corpus, lowered for one lane, drawn as points and as a
//! triangle into a float target that is read back and compared with what
//! `export::meaning` makes of the interpreter's exports for each vertex and
//! pixel.

use super::{blob_bytes, compile, turn, uploaded};
use crate::corpus::{PIXEL_SHAPE, STEP_LIMIT, VERTEX_SHAPE};
use anaconda_d3d12::gpu::blit::{buffer_desc, committed, texture_desc, transition};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_rdna::{EXP_PARAM_FIRST, EXP_POS_FIRST};
use anaconda_shader::{
    lower_lane, ColourTarget, DrawStop, Launch, Linkage, Lowered, Stop, PIXEL_PROFILE, PIXEL_STOPS,
    VERTEX_PROFILE, VERTEX_STOPS,
};
use anaconda_wave::export::{meaning, ColourFormat, Output};
use anaconda_wave::memory::Memory;
use anaconda_wave::Wave64;
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    ID3DBlob, D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
};

/// The target's width and height in pixels.
const SIZE: u32 = 8;
/// Dwords of a target pixel: four 32-bit float channels.
const CHANNELS: usize = 4;
/// What the target is cleared to: a value no pixel here draws.
const CLEAR: f32 = -2.0;
/// The primitive mask the pixels are launched with, in M0 too.
const PRIM_MASK: u32 = 0x0000_5a5a;
/// The address the vertex shape's descriptor names (see `READ_MEMORY`).
const MEMORY_BASE: u64 = 0x1_ffff_ff00;
/// Each vertex's depth.
const DEPTH: f32 = 0.5;
/// What the vertex shape loads into its parameter's last channel.
const PARAMETER_W: u32 = 0x1234_5678;
/// The vertex shape reads at the vertex index's bits 4 to 9, as a byte
/// offset: a vertex's four dwords are at index / 4.
const INDEX_STEP: u32 = 16;

/// A vertex index whose dwords are past the memory the vertex is given: its
/// load is refused, so the vertex stops.
const OUTSIDE: u32 = 0x3f0;

/// The pixels three points are drawn at.
const POINTS: [(u32, u32); 3] = [(1, 2), (5, 3), (6, 6)];
/// A triangle's corners in clip space, the first the provoking vertex.
const TRIANGLE: [(f32, f32); 3] = [(-0.75, -0.75), (0.75, -0.5), (-0.25, 0.75)];

/// The vertex whose position and parameter come from memory dwords
/// `index / 4` on: x and y, the depth, then [`PARAMETER_W`].
fn placed(memory: &mut Memory, index: u32, (x, y): (f32, f32)) {
    let first = (index / 4) as usize;
    let dwords = [x.to_bits(), y.to_bits(), DEPTH.to_bits(), PARAMETER_W];
    memory.dwords[first..first + 4].copy_from_slice(&dwords);
}

/// Clip space x and y of the centre of pixel `(px, py)`.
fn centre((px, py): (u32, u32)) -> (f32, f32) {
    let size = SIZE as f32;
    let x = (2 * px + 1) as f32 / size - 1.0;
    let y = 1.0 - (2 * py + 1) as f32 / size;
    (x, y)
}

/// A wave of one lane as the draw launches it: what the launch block
/// gives, and `memory`.
fn launched(memory: &Memory) -> Wave64 {
    let mut wave = Wave64::new();
    wave.launched = 1;
    wave.exec = 1;
    wave.m0 = PRIM_MASK;
    wave.prim_mask = PRIM_MASK;
    wave.memory = memory.clone();
    wave
}

/// The interpreter's vertex `index`: its position and its parameter's
/// dwords, by `export::meaning`.
fn vertex(memory: &Memory, index: u32) -> ([f32; 4], [u32; 4]) {
    let mut wave = launched(memory);
    wave.set_vgpr(0, 0, index);
    wave.run(VERTEX_SHAPE, u64::from(STEP_LIMIT)).unwrap();
    let any = ColourFormat::Abgr32;
    let position = meaning(&wave.exports[&EXP_POS_FIRST], 0, any);
    let parameter = meaning(&wave.exports[&EXP_PARAM_FIRST], 0, any);
    let (Ok(Output::Position(position)), Ok(Output::Parameter(parameter))) = (position, parameter)
    else {
        panic!("vertex {index}: {position:?}, {parameter:?}");
    };
    (
        position.map(f32::from_bits),
        parameter.map(|c| c.unwrap_or(0)),
    )
}

/// The interpreter's pixel given the parameter `parameter` as attribute 0:
/// its colour's dwords, red to alpha, zero where the export gives none.
fn pixel(memory: &Memory, parameter: [u32; 4]) -> [u32; CHANNELS] {
    let mut wave = launched(memory);
    for chan in 0..4 {
        wave.set_attribute(0, chan, 0, parameter[usize::from(chan)]);
    }
    wave.run(PIXEL_SHAPE, u64::from(STEP_LIMIT)).unwrap();
    match meaning(&wave.exports[&0], 0, ColourFormat::Abgr16Float) {
        Ok(Output::Colour(colour)) => colour.map(|c| c.unwrap_or(0)),
        other => panic!("pixel of {parameter:x?}: {other:?}"),
    }
}

/// Why the interpreter stops vertex `index`.
fn vertex_stop(memory: &Memory, index: u32) -> Stop {
    let mut wave = launched(memory);
    wave.set_vgpr(0, 0, index);
    Stop::Program(wave.run(VERTEX_SHAPE, u64::from(STEP_LIMIT)).unwrap_err())
}

/// The pixel `position` lands on, by the viewport over the whole target.
fn landing(position: [f32; 4]) -> (u32, u32) {
    let size = SIZE as f32;
    let x = (position[0] / position[3] + 1.0) * size / 2.0;
    let y = (1.0 - position[1] / position[3]) * size / 2.0;
    (x.floor() as u32, y.floor() as u32)
}

#[test]
fn points_and_a_triangle_draw_what_the_interpreter_exports() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; 64],
    };
    let points: Vec<u32> = (1..=POINTS.len() as u32).map(|k| k * INDEX_STEP).collect();
    let corners: Vec<u32> = (4..4 + TRIANGLE.len() as u32)
        .map(|k| k * INDEX_STEP)
        .collect();
    for (index, at) in points.iter().zip(POINTS) {
        placed(&mut memory, *index, centre(at));
    }
    for (index, at) in corners.iter().zip(TRIANGLE) {
        placed(&mut memory, *index, at);
    }

    let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
    let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
    let draw = Draw::new(&gpu, &vs, &ps, &memory);
    let clear = [CLEAR.to_bits(); CHANNELS];

    // Each point covers the one pixel its position lands on.
    let mut expected = vec![clear; (SIZE * SIZE) as usize];
    for (index, at) in points.iter().zip(POINTS) {
        let (position, parameter) = vertex(&memory, *index);
        assert_eq!(landing(position), at, "vertex {index}");
        expected[(at.1 * SIZE + at.0) as usize] = pixel(&memory, parameter);
    }
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &points);
    assert_eq!(drawn.pixels, expected, "points");
    let tally = HatchTally::new();
    assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
    assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);

    // A vertex that stops draws nothing, and is counted by its reason.
    let mut more = points.clone();
    more.push(OUTSIDE);
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &more);
    assert_eq!(drawn.pixels, expected, "points and one that stops");
    let reached = vs.draw_outcome(&drawn.vertex_stops, &tally);
    let stop = DrawStop::Program(vertex_stop(&memory, OUTSIDE));
    assert!(
        matches!(&reached[..], [(s, n)] if *s == stop && *n >= 1),
        "{reached:?}, the interpreter's {stop:?}"
    );
    assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);

    // The triangle's pixels take the provoking vertex's parameter: those
    // whose centre is inside are drawn, those outside are not, and those
    // on an edge are left to the host's rules.
    let corner: Vec<[f32; 4]> = corners.iter().map(|i| vertex(&memory, *i).0).collect();
    let colour = pixel(&memory, vertex(&memory, corners[0]).1);
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &corners);
    assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
    assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
    let mut inside = 0;
    for (at, got) in drawn.pixels.iter().enumerate() {
        let at = (at as u32 % SIZE, at as u32 / SIZE);
        let (x, y) = centre(at);
        let side =
            |a: [f32; 4], b: [f32; 4]| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        let sides = [
            side(corner[0], corner[1]),
            side(corner[1], corner[2]),
            side(corner[2], corner[0]),
        ];
        if sides.iter().all(|s| *s > f32::EPSILON) || sides.iter().all(|s| *s < -f32::EPSILON) {
            inside += 1;
            assert_eq!(*got, colour, "pixel {at:?} is inside");
        } else if sides.iter().any(|s| s.abs() <= f32::EPSILON) {
            assert!(*got == colour || *got == clear, "pixel {at:?} on an edge");
        } else {
            assert_eq!(*got, clear, "pixel {at:?} is outside");
        }
    }
    assert!(inside > 0, "the triangle covers pixel centres");
}

/// What a draw left: the target and each stage's stops buffer.
struct Drawn {
    /// Each pixel's four channels' dwords, row by row.
    pixels: Vec<[u32; CHANNELS]>,
    vertex_stops: Vec<u32>,
    pixel_stops: Vec<u32>,
}

/// What the draws share: the pipelines' shaders, root signature, memory,
/// launch block and target.
struct Draw {
    /// Each stage's stops buffer's dwords.
    vertex_slots: usize,
    pixel_slots: usize,
    root: ID3D12RootSignature,
    vs: ID3DBlob,
    ps: ID3DBlob,
    memory: ID3D12Resource,
    launch: ID3D12Resource,
    target: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
}

/// Root parameters: `memory` (t0), `launch` (t1), and each stage's
/// `stops` ([`VERTEX_STOPS`], [`PIXEL_STOPS`]).
const MEMORY: u32 = 0;
const LAUNCH: u32 = 1;
const VERTEX_STOPS_ROOT: u32 = 2;
const PIXEL_STOPS_ROOT: u32 = 3;

impl Draw {
    fn new(gpu: &GpuContext, vs: &Lowered, ps: &Lowered, memory: &Memory) -> Draw {
        let device = gpu.device();
        let vertex = vs
            .vertex(&Launch {
                vertex_index: Some(0),
            })
            .unwrap();
        let linkage = Linkage {
            parameters: vec![0],
        };
        let targets = [ColourTarget {
            slot: 0,
            target: 0,
            format: ColourFormat::Abgr16Float,
        }];
        let pixel = ps.pixel(&linkage, &targets).unwrap();
        // Both entries read only the scalar head of the block.
        let launch = vs.layout.store(&launched(memory));
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .unwrap();
        let target = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(
                SIZE,
                SIZE,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        )
        .unwrap();
        // SAFETY: the heap and target are live.
        unsafe {
            device.CreateRenderTargetView(
                &target,
                None,
                rtv_heap.GetCPUDescriptorHandleForHeapStart(),
            )
        };
        Draw {
            vertex_slots: vs.draw_stop_slots(),
            pixel_slots: ps.draw_stop_slots(),
            root: root_signature(device),
            vs: compile(&vertex, VERTEX_PROFILE).unwrap(),
            ps: compile(&pixel, PIXEL_PROFILE).unwrap(),
            memory: uploaded(device, &anaconda_shader::memory_image(memory)),
            launch: uploaded(device, &launch),
            target,
            rtv_heap,
        }
    }

    /// What `indices` drawn as `topology` leave, into the target cleared
    /// and stops buffers zeroed.
    fn run(&self, gpu: &GpuContext, topology: D3D_PRIMITIVE_TOPOLOGY, indices: &[u32]) -> Drawn {
        let device = gpu.device();
        let kind = if topology == D3D_PRIMITIVE_TOPOLOGY_POINTLIST {
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
        } else {
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
        };
        let pipeline = self.pipeline(device, kind);
        let index_buffer = uploaded(device, indices);
        let desc = unsafe { self.target.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: out pointers are to locals.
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
        let readback = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(total),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )
        .unwrap();
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .unwrap();
        let rtv = unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // Borrowed pointers: not released when the locations drop.
            pResource: unsafe { std::mem::transmute_copy(&self.target) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&readback) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let size = std::mem::size_of_val(indices) as u32;
        let counters =
            [self.vertex_slots, self.pixel_slots].map(|slots| Counter::new(device, slots));
        // SAFETY: every resource recorded lives until the GPU has run the
        // list.
        unsafe {
            for counter in &counters {
                counter.zero(&list);
            }
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.ClearRenderTargetView(rtv, &[CLEAR; CHANNELS], None);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRootShaderResourceView(MEMORY, self.memory.GetGPUVirtualAddress());
            list.SetGraphicsRootShaderResourceView(LAUNCH, self.launch.GetGPUVirtualAddress());
            for (parameter, counter) in [VERTEX_STOPS_ROOT, PIXEL_STOPS_ROOT]
                .into_iter()
                .zip(&counters)
            {
                list.SetGraphicsRootUnorderedAccessView(
                    parameter,
                    counter.buffer.GetGPUVirtualAddress(),
                );
            }
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: SIZE as f32,
                Height: SIZE as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: SIZE as i32,
                bottom: SIZE as i32,
            }]);
            list.IASetPrimitiveTopology(topology);
            list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: index_buffer.GetGPUVirtualAddress(),
                SizeInBytes: size,
                Format: DXGI_FORMAT_R32_UINT,
            }));
            list.DrawIndexedInstanced(indices.len() as u32, 1, 0, 0, 0);
            list.ResourceBarrier(&[transition(
                &self.target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.ResourceBarrier(&[transition(
                &self.target,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            for counter in &counters {
                counter.copy_out(&list);
            }
            list.Close().unwrap();
        }
        let ran = gpu
            .queue()
            .submit(vec![list.cast().unwrap()])
            .unwrap()
            .value;
        gpu.queue()
            .timeline()
            .wait(ran, &mut Event::new().unwrap())
            .unwrap();

        let mut mapped = std::ptr::null_mut();
        let all = D3D12_RANGE {
            Begin: 0,
            End: total as usize,
        };
        // SAFETY: the buffer is `total` bytes, mapped until Unmap.
        unsafe { readback.Map(0, Some(&all), Some(&mut mapped)) }.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(mapped as *const u8, total as usize) };
        let pitch = footprint.Footprint.RowPitch as usize;
        let pixel_bytes = CHANNELS * 4;
        let mut out = Vec::with_capacity((SIZE * SIZE) as usize);
        for y in 0..SIZE as usize {
            let row = &bytes[y * pitch..][..SIZE as usize * pixel_bytes];
            out.extend(row.chunks_exact(pixel_bytes).map(|p| {
                std::array::from_fn(|c| u32::from_le_bytes(p[4 * c..4 * c + 4].try_into().unwrap()))
            }));
        }
        unsafe { readback.Unmap(0, None) };
        let [vertex_stops, pixel_stops] = counters.map(|counter| counter.read());
        Drawn {
            pixels: out,
            vertex_stops,
            pixel_stops,
        }
    }

    /// The pipeline drawing `kind` primitives into the target: no
    /// blending, no depth, no culling.
    fn pipeline(
        &self,
        device: &ID3D12Device,
        kind: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    ) -> ID3D12PipelineState {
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
            pRootSignature: unsafe { std::mem::transmute_copy(&self.root) },
            VS: bytecode(&self.vs),
            PS: bytecode(&self.ps),
            BlendState: blend,
            SampleMask: D3D12_DEFAULT_SAMPLE_MASK,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: kind,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        // SAFETY: desc and the blobs it points to outlive the call.
        unsafe { device.CreateGraphicsPipelineState(&desc) }.unwrap()
    }
}

/// A stage's `stops` buffer: zeroed before a draw and read back after it.
struct Counter {
    buffer: ID3D12Resource,
    zeros: ID3D12Resource,
    readback: ID3D12Resource,
    slots: usize,
}

impl Counter {
    fn new(device: &ID3D12Device, slots: usize) -> Counter {
        let bytes = (slots * 4) as u64;
        let mut desc = buffer_desc(bytes);
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        Counter {
            buffer: committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
            )
            .unwrap(),
            zeros: uploaded(device, &vec![0; slots]),
            readback: committed(
                device,
                D3D12_HEAP_TYPE_READBACK,
                &buffer_desc(bytes),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
            )
            .unwrap(),
            slots,
        }
    }

    /// Records zeroing the buffer and readying it for the draw.
    unsafe fn zero(&self, list: &ID3D12GraphicsCommandList) {
        list.CopyResource(&self.buffer, &self.zeros);
        list.ResourceBarrier(&[transition(
            &self.buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }

    /// Records copying the counts out after the draw.
    unsafe fn copy_out(&self, list: &ID3D12GraphicsCommandList) {
        list.ResourceBarrier(&[transition(
            &self.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&self.readback, &self.buffer);
    }

    /// The counts, once the list has run.
    fn read(&self) -> Vec<u32> {
        let mut mapped = std::ptr::null_mut();
        let all = D3D12_RANGE {
            Begin: 0,
            End: self.slots * 4,
        };
        // SAFETY: the buffer is `slots` dwords, mapped until Unmap.
        unsafe {
            self.readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
            let counts = std::slice::from_raw_parts(mapped as *const u32, self.slots).to_vec();
            self.readback.Unmap(0, None);
            counts
        }
    }
}

/// The root signature of the draw entries: `memory` (t0) and `launch`
/// (t1), SRVs in the root for both stages, and each stage's `stops`,
/// a UAV in the root seen by that stage alone.
fn root_signature(device: &ID3D12Device) -> ID3D12RootSignature {
    let parameter = |kind, register, visibility| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: visibility,
    };
    let (srv, uav) = (D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV);
    let parameters = [
        parameter(srv, 0, D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, 1, D3D12_SHADER_VISIBILITY_ALL),
        parameter(uav, VERTEX_STOPS.into(), D3D12_SHADER_VISIBILITY_VERTEX),
        parameter(uav, PIXEL_STOPS.into(), D3D12_SHADER_VISIBILITY_PIXEL),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob = None;
    // SAFETY: desc and what it points to outlive the call.
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None) }
        .unwrap();
    // SAFETY: the blob holds a serialized root signature.
    unsafe { device.CreateRootSignature(0, blob_bytes(&blob.unwrap())) }.unwrap()
}
