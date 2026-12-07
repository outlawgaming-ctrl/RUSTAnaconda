//! A mesh shader on WARP (docs/shader-draw-form.md §12.4 step 3): the
//! corpus's mesh-shaped program run for a pass of two groups through its
//! compute entry (`Lowered::mesh_waves`), each wave compared with
//! `anaconda_wave::mesh::launch` and the interpreter; then the waves drawn
//! through the assembly entry and the pixel shape, the target compared
//! with the triangles `anaconda_wave::mesh::assemble` gives.

use super::draw::{pixel, triangles_drawn, Counter, Readback, CHANNELS, CLEAR};
use super::{compile, root_signature, run, turn, uploaded};
use crate::corpus::mesh::{head, interpreted, memory, request, FIRST_GROUP, GROUPS, MESH_GROUP};
use crate::corpus::{PIXEL_SHAPE, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::{blob_bytes, committed, texture_desc};
use anaconda_d3d12::gpu::draw::{created_root_signature, pipeline, Targets};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::HatchTally;
use anaconda_pipeline::OPAQUE;
use anaconda_shader::{
    assembly, lower, lower_lane, memory_image, mesh_stop_names, ColourTarget, Linkage, Lowered,
    PixelLaunch, Region, Stop, GROUP_VERTICES, MEMORY1_REGISTER, PIXEL_PROFILE, PIXEL_STOPS,
    PROFILE, VERTEX_PROFILE, VERTEX_STOPS, WAVES_REGISTER,
};
use anaconda_wave::export::ColourFormat;
use anaconda_wave::memory::Memory;
use anaconda_wave::mesh::{assemble, Meshlet, COUNTS, GROUP_WAVES};
use anaconda_wave::{Refusal, Wave64, LANES};
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN};

/// The target's width and height in pixels.
const SIZE: u32 = 16;
/// The root parameters of the mesh draw: `memory` (t0) and `launch` (t1),
/// which the pixel entry declares, each stage's `stops`, `memory1` (t3)
/// and the assembly entry's `waves`.
const MEMORY_ROOT: u32 = 0;
const LAUNCH_ROOT: u32 = 1;
const VERTEX_STOPS_ROOT: u32 = 2;
const PIXEL_STOPS_ROOT: u32 = 3;
const MEMORY1_ROOT: u32 = 4;
const WAVES_ROOT: u32 = 5;

/// The states the pass's waves leave: `lowered`'s compute entry run on
/// WARP over `memory`, one thread a wave, from a launch block whose first
/// group is [`FIRST_GROUP`]. The buffer it starts from is zero: the entry
/// fills each state itself.
fn pass(gpu: &GpuContext, lowered: &Lowered, memory: &Memory) -> Vec<u32> {
    let root = root_signature(gpu);
    let code = compile(&lowered.mesh_waves().unwrap(), PROFILE).unwrap();
    let regions = [Region::of(memory), Region::NONE];
    let launch = lowered
        .layout
        .mesh_launch(&head(memory), regions, None, FIRST_GROUP);
    let waves = GROUPS as usize * GROUP_WAVES;
    let before = vec![0; waves * lowered.layout.wave_dwords()];
    let image = memory_image(memory);
    run(gpu, &root, &code, &before, &image, None, &launch, waves)
}

#[test]
fn a_mesh_pass_leaves_each_wave_as_launch_and_the_interpreter_do() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let lowered = lower(MESH_GROUP, STEP_LIMIT);
    let scene = memory(None);
    let after = pass(&gpu, &lowered, &scene);
    let expected = interpreted(&scene, STEP_LIMIT);
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    assert_eq!(states.len(), expected.len());
    let tally = HatchTally::new();
    for (x, ((launched, ran, ended), state)) in expected.iter().zip(states).enumerate() {
        let at = format!("wave {x} of the pass");
        assert!(ended.is_ok(), "{at}: {ended:?}");
        let outcome = lowered.outcome(state, &tally);
        assert_eq!(outcome, ended.clone().map_err(Stop::Program), "{at}");
        let mut shader = launched.clone();
        lowered.layout.load(state, &mut shader);
        assert_eq!(shader.sgprs, ran.sgprs, "{at}: SGPRs");
        assert_eq!(shader.vcc, ran.vcc, "{at}: VCC");
        assert_eq!(shader.exec, ran.exec, "{at}: EXEC");
        assert_eq!(shader.m0, ran.m0, "{at}: M0");
        assert_eq!(shader.scc, ran.scc, "{at}: SCC");
        assert_eq!(shader.alloc, ran.alloc, "{at}: allocation request");
        assert_eq!(shader.exports, ran.exports, "{at}: exports");
        for reg in 0..=u8::MAX {
            for lane in 0..LANES {
                let (got, want) = (shader.vgpr(reg, lane), ran.vgpr(reg, lane));
                assert_eq!(got, want, "{at}: v{reg} lane {lane}");
            }
        }
    }
    // Only wave 0 of each group asks for its meshlet.
    let asked: Vec<bool> = expected
        .iter()
        .map(|(_, ran, _)| ran.alloc.is_some())
        .collect();
    assert_eq!(asked, [true, false, true, false]);
}

/// Each group of the pass's meshlet, or why it has none, by
/// `anaconda_wave::mesh::assemble` of the interpreter's waves over
/// `memory`.
fn meshlets(memory: &Memory) -> Vec<Result<Meshlet, Refusal>> {
    let ran: Vec<Wave64> = interpreted(memory, STEP_LIMIT)
        .into_iter()
        .map(|(_, ran, _)| ran)
        .collect();
    ran.chunks_exact(GROUP_WAVES)
        .map(|group| assemble(&[group[0].clone(), group[1].clone()]))
        .collect()
}

/// Each triangle of `meshlet` with its corners in clip space and the
/// colour the pixel shape draws its first corner's `param0` in.
fn triangles(meshlet: &Meshlet, memory: &Memory) -> Vec<(Vec<[f32; 4]>, [u32; CHANNELS])> {
    let vertex = |v: u32| meshlet.vertices[v as usize].as_ref().unwrap();
    let made = meshlet.triangles.iter().flatten().map(|&corners| {
        let positions = corners.map(|v| vertex(v).position.map(f32::from_bits));
        let parameter = vertex(corners[0]).parameters[&0];
        (positions.to_vec(), pixel(memory, parameter))
    });
    made.collect()
}

#[test]
fn a_mesh_pass_draws_the_triangles_its_groups_assemble() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let lowered = lower(MESH_GROUP, STEP_LIMIT);
    let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
    let draw = MeshDraw::new(&gpu, &lowered, &ps);
    let clear = [CLEAR.to_bits(); CHANNELS];

    // Both groups draw their one triangle; the null primitives and those
    // past each group's count draw nothing, and nothing is counted.
    let scene = memory(None);
    let drawn = draw.run(&gpu, &scene, &pass(&gpu, &lowered, &scene));
    let expected: Vec<_> = meshlets(&scene)
        .iter()
        .flat_map(|meshlet| triangles(meshlet.as_ref().unwrap(), &scene))
        .collect();
    assert_eq!(expected.len(), GROUPS as usize, "a triangle a group");
    let list: Vec<_> = expected
        .iter()
        .map(|(c, colour)| (&c[..], *colour))
        .collect();
    let inside = triangles_drawn(&drawn.pixels, SIZE, &list, clear);
    assert!(inside.iter().all(|n| *n > 0), "{inside:?}");
    assert!(
        drawn.vertex_stops.iter().all(|n| *n == 0),
        "{:?}",
        drawn.vertex_stops
    );
    assert!(
        drawn.pixel_stops.iter().all(|n| *n == 0),
        "{:?}",
        drawn.pixel_stops
    );

    // A first group asking for more than 128 vertices is refused: none of
    // its host vertices draws, each is counted by the refusal's slot, and
    // the second group draws as before.
    let refused = memory(Some(request((129, 1))));
    let groups = meshlets(&refused);
    assert_eq!(groups[0], Err(COUNTS));
    let drawn = draw.run(&gpu, &refused, &pass(&gpu, &lowered, &refused));
    let second = triangles(groups[1].as_ref().unwrap(), &refused);
    let list: Vec<_> = second.iter().map(|(c, colour)| (&c[..], *colour)).collect();
    let inside = triangles_drawn(&drawn.pixels, SIZE, &list, clear);
    assert!(inside[0] > 0, "{inside:?}");
    let names = mesh_stop_names(lowered.stops());
    let counts = names.iter().position(|n| *n == COUNTS.to_string()).unwrap();
    for (slot, (name, count)) in names.iter().zip(&drawn.vertex_stops).enumerate() {
        let want = if slot == counts {
            GROUP_VERTICES as u32
        } else {
            0
        };
        assert_eq!(*count, want, "slot {slot}: {name}");
    }
}

/// What a mesh draw left: the target and each stage's stops buffer.
struct Drawn {
    /// Each pixel's four channels' dwords, row by row.
    pixels: Vec<[u32; CHANNELS]>,
    vertex_stops: Vec<u32>,
    pixel_stops: Vec<u32>,
}

/// What the mesh draws share: the pipeline, its root signature and the
/// target, and each stage's stops buffer's dwords.
struct MeshDraw {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    target: ID3D12Resource,
    rtv_heap: ID3D12DescriptorHeap,
    vertex_slots: usize,
    pixel_slots: usize,
    /// The program whose waves are drawn: the pixel entry's launch block
    /// is made in its layout, as the draws' are.
    lowered: Lowered,
}

impl MeshDraw {
    /// The draw of `lowered`'s waves through its assembly entry and the
    /// pixel entry of `ps`, linked to what the assembly entry hands on.
    fn new(gpu: &GpuContext, lowered: &Lowered, ps: &Lowered) -> MeshDraw {
        let device = gpu.device();
        let vertex = assembly(lowered).unwrap();
        let linkage = Linkage {
            parameters: vec![0],
            handed_on: Some(lowered.handed_on()),
        };
        let targets = [ColourTarget {
            slot: 0,
            target: 0,
            format: ColourFormat::Abgr16Float,
            integer: false,
        }];
        let pixel = ps
            .pixel(&linkage, &targets, &PixelLaunch::default())
            .unwrap();
        let root = mesh_root_signature(device);
        let vs = compile(&vertex, VERTEX_PROFILE).unwrap();
        let ps_code = compile(&pixel, PIXEL_PROFILE).unwrap();
        let formats = Targets {
            formats: vec![DXGI_FORMAT_R32G32B32A32_FLOAT],
            depth: DXGI_FORMAT_UNKNOWN,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            samples: 1,
        };
        let pipeline = pipeline(
            device,
            &root,
            blob_bytes(&vs),
            None,
            blob_bytes(&ps_code),
            &formats,
            &OPAQUE,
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
        MeshDraw {
            root,
            pipeline,
            target,
            rtv_heap,
            vertex_slots: mesh_stop_names(lowered.stops()).len(),
            pixel_slots: ps.draw_stop_slots(),
            lowered: lowered.clone(),
        }
    }

    /// What the pass's `waves`, run over `memory`, leave drawn as
    /// `DrawInstanced(GROUP_VERTICES, GROUPS)` into the target cleared,
    /// with the stops buffers zeroed.
    fn run(&self, gpu: &GpuContext, memory: &Memory, waves: &[u32]) -> Drawn {
        let device = gpu.device();
        let regions = [Region::of(memory), Region::NONE];
        let launch = self
            .lowered
            .layout
            .launch(&head(memory), regions, None, None);
        let launch = uploaded(device, &launch);
        let bound = uploaded(device, &memory_image(memory));
        let waves = uploaded(device, waves);
        let counters = [self.vertex_slots, self.pixel_slots].map(|n| Counter::new(device, n));
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .unwrap();
        let rtv = unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: every resource recorded lives until the GPU has run the
        // list.
        unsafe {
            for counter in &counters {
                counter.zero(&list);
            }
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.ClearRenderTargetView(rtv, &[CLEAR; CHANNELS], None);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetGraphicsRootShaderResourceView(MEMORY_ROOT, bound.GetGPUVirtualAddress());
            list.SetGraphicsRootShaderResourceView(LAUNCH_ROOT, launch.GetGPUVirtualAddress());
            // No second region (its header's count is 0): `memory` stands in.
            list.SetGraphicsRootShaderResourceView(MEMORY1_ROOT, bound.GetGPUVirtualAddress());
            list.SetGraphicsRootShaderResourceView(WAVES_ROOT, waves.GetGPUVirtualAddress());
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
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(GROUP_VERTICES as u32, GROUPS, 0, 0);
        }
        let pixels = Readback::record(device, &list, &self.target);
        // SAFETY: as above.
        unsafe {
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
        let [vertex_stops, pixel_stops] = counters.map(|counter| counter.read());
        Drawn {
            pixels: pixels.pixels(),
            vertex_stops,
            pixel_stops,
        }
    }
}

/// The root signature of the mesh draw: the draw entries' bindings the
/// assembly and pixel entries use, and `waves` for the vertex stage.
fn mesh_root_signature(device: &ID3D12Device) -> ID3D12RootSignature {
    let parameter = |kind, register: u8, visibility| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register.into(),
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: visibility,
    };
    let (srv, uav) = (D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV);
    // In the order of MEMORY_ROOT, LAUNCH_ROOT, VERTEX_STOPS_ROOT,
    // PIXEL_STOPS_ROOT, MEMORY1_ROOT and WAVES_ROOT.
    let parameters = [
        parameter(srv, 0, D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, 1, D3D12_SHADER_VISIBILITY_ALL),
        parameter(uav, VERTEX_STOPS, D3D12_SHADER_VISIBILITY_VERTEX),
        parameter(uav, PIXEL_STOPS, D3D12_SHADER_VISIBILITY_PIXEL),
        parameter(srv, MEMORY1_REGISTER, D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, WAVES_REGISTER, D3D12_SHADER_VISIBILITY_VERTEX),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    created_root_signature(device, &desc, "mesh draw root signature").unwrap()
}
