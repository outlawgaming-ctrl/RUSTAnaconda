//! A mesh shader on WARP (docs/shader-draw-form.md §12.4 step 3): the
//! corpus's mesh-shaped program run for a pass of two groups through its
//! compute entry (`Lowered::mesh_waves`), each wave compared with
//! `anaconda_wave::mesh::launch` and the interpreter; then the waves drawn
//! through the assembly entry and the pixel shape, the target compared
//! with the triangles `anaconda_wave::mesh::assemble` gives.

use super::draw::{pixel, triangles_drawn, Counter, Readback, CHANNELS, CLEAR};
use super::image::{bound, table};
use super::{compile, run, turn, uploaded};
use crate::corpus::image::every_step;
use crate::corpus::mesh::{
    head, interpreted, memory, mesh_group_past_sharing, pieces, request, FIRST_GROUP, GROUPS,
    MESH_GROUP, SHARING_STEP_LIMIT,
};
use crate::corpus::{PIXEL_SHAPE, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::{blob_bytes, committed, texture_desc};
// The mesh draw is made over the run's draw root signature, whose
// `waves` parameter the assembly entry reads.
use anaconda_d3d12::gpu::draw::{
    mesh_root_signature, pipeline, root_signature as draw_root_signature, Targets, LAUNCH_ROOT,
    MEMORY1_ROOT, MEMORY_ROOT, PIXEL_STOPS_ROOT, VERTEX_STOPS_ROOT, WAVES_ROOT,
};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::HatchTally;
use anaconda_pipeline::OPAQUE;
use anaconda_shader::{
    assembly, give_images, lower_lane, lower_mesh, memory_image, mesh_stop_names, ColourTarget,
    Linkage, Lowered, PixelLaunch, Region, Stop, COMPUTE_REGIONS, GROUP_VERTICES, PIXEL_PROFILE,
    PROFILE, VERTEX_PROFILE,
};
use anaconda_wave::export::ColourFormat;
use anaconda_wave::image::Image;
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

/// The states the pass's waves leave: `lowered`'s compute entry run on
/// WARP over `memory`, one thread a wave, from a launch block whose first
/// group is [`FIRST_GROUP`]. The memory is given in as many adjacent
/// regions as the waves read, so a wave finds its records in each of them.
fn pass(gpu: &GpuContext, lowered: &Lowered, memory: &Memory) -> Vec<u32> {
    let regions = pieces(memory, COMPUTE_REGIONS);
    assert_eq!(regions.len(), COMPUTE_REGIONS);
    pass_over(gpu, lowered, &head(memory), &regions, COMPUTE_REGIONS, None)
}

/// The states the pass's waves leave launched as `head` is, over `regions`,
/// of which the first `low` answer a 32-bit address, the one image they
/// name `image`. The buffer it starts from is zero: the entry fills each
/// state itself.
fn pass_over(
    gpu: &GpuContext,
    lowered: &Lowered,
    head: &Wave64,
    regions: &[Memory],
    low: usize,
    image: Option<&Image>,
) -> Vec<u32> {
    let root = mesh_root_signature(gpu.device()).unwrap();
    let code = compile(&lowered.mesh_waves().unwrap(), PROFILE).unwrap();
    let headers: Vec<_> = regions.iter().map(Region::of).collect();
    let layout = &lowered.layout;
    let mut launch = layout.wide_launch(head, &headers, low, None, FIRST_GROUP);
    // Kept until the pass has run, as the heap does not keep it.
    let texture = image.map(|image| {
        give_images(&mut launch, 1, &[Some(image.t)], &[]);
        bound(gpu, image, false, false)
    });
    let table = texture
        .as_ref()
        .map(|texture| table(gpu, &[Some(texture)], &[]));
    let waves = GROUPS as usize * GROUP_WAVES;
    let before = vec![0; waves * layout.wave_dwords()];
    let images: Vec<_> = regions.iter().map(memory_image).collect();
    let images: Vec<_> = images.iter().map(Vec::as_slice).collect();
    run(
        gpu,
        &root,
        &code,
        &before,
        &images,
        &launch,
        waves,
        table.as_ref(),
    )
}

/// What this proves (§12.4 step 86): a wave reads an address whose high
/// half is 0 in the regions the launch block says answer one, and stops,
/// counted, when only a later region would: that one's bytes are of its own
/// high half. Of two that answer it, the first gives the dword. An address
/// with both halves is read in any region.
#[test]
fn a_32_bit_address_is_read_in_a_mesh_passes_low_regions_alone() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // s_load_dword s4, s[0:1], 0x0; s_endpgm
    let lowered = lower_mesh(&[0xf400_0100, 0xfa00_0000, 0xbf81_0000], STEP_LIMIT);
    // One dword each, no two alike in their low halves.
    let regions: Vec<_> = (0..COMPUTE_REGIONS as u64)
        .map(|n| Memory {
            base: (n + 1) << 32 | (n + 1) << 12,
            dwords: vec![0x100 + n as u32],
        })
        .collect();
    let given = regions[5].clone();
    let loaded = |regions: &[Memory], high: u32, low: usize| {
        let mut head = Wave64::new();
        head.sgprs[..2].copy_from_slice(&[given.base as u32, high]);
        let after = pass_over(&gpu, &lowered, &head, regions, low, None);
        let states = after.chunks_exact(lowered.layout.wave_dwords());
        let each: Vec<_> = states
            .map(|state| {
                let ended = lowered.outcome(state, &HatchTally::new());
                let mut wave = head.clone();
                lowered.layout.load(state, &mut wave);
                ended.is_ok().then_some(wave.sgprs[4])
            })
            .collect();
        assert!(each.iter().all(|wave| *wave == each[0]), "{each:?}");
        each[0]
    };
    let answered = Some(given.dwords[0]);
    assert_eq!(loaded(&regions, 0, 6), answered, "the sixth answers");
    assert_eq!(loaded(&regions, 0, 5), None, "the sixth does not");
    let high = (given.base >> 32) as u32;
    assert_eq!(loaded(&regions, high, 0), answered, "by both halves");
    // The third given the sixth's low half.
    let mut alike = regions;
    alike[2].base = 3 << 32 | u64::from(given.base as u32);
    let first = Some(alike[2].dwords[0]);
    assert_eq!(loaded(&alike, 0, 6), first, "the first that answers");
    assert_eq!(loaded(&alike, high, 6), answered, "by both halves");
}

/// What this proves (§12.4 steps 86 and 87): the waves of a mesh pass read
/// the image bound for a T# in their sixth region, whose list of images is
/// behind all eight regions' headers. Where that region does not answer
/// the T#'s 32-bit address, each wave stops.
#[test]
fn a_mesh_pass_reads_an_image_whose_t_sharp_is_in_a_later_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    #[rustfmt::skip]
    let program = [
        0xbe81_0380, // s_mov_b32 s1, 0
        0xf40c_0a00, 0xfa00_0000, // s_load_dwordx8 s[40:47], s[0:1]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e50_0283, // v_mov_b32_e32 v40, 3
        0x7e52_0282, // v_mov_b32_e32 v41, 2
        0xf000_1f08, 0x000a_2a28, // image_load v[42:45], v[40:41], s[40:47] dmask:0xf unorm
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0xbf81_0000, // s_endpgm
    ];
    let lowered = lower_mesh(&program, STEP_LIMIT);
    let (image, _) = every_step();
    let regions: Vec<_> = (0..COMPUTE_REGIONS as u64)
        .map(|n| Memory {
            base: (n + 1) << 32 | (n + 1) << 12,
            dwords: image.t.map(|dword| dword * u32::from(n == 5)).into(),
        })
        .collect();
    let mut head = Wave64::new();
    head.sgprs[0] = regions[5].base as u32;
    let texel = image.texels[(2 * image.width + 3) as usize];
    for (low, read) in [(6, true), (5, false)] {
        let after = pass_over(&gpu, &lowered, &head, &regions, low, Some(&image));
        for state in after.chunks_exact(lowered.layout.wave_dwords()) {
            let ended = lowered.outcome(state, &HatchTally::new());
            assert_eq!(ended.is_ok(), read, "{ended:?}");
            let mut wave = head.clone();
            lowered.layout.load(state, &mut wave);
            assert_ne!(wave.exec, 0);
            let lanes = (0..LANES).filter(|lane| read && wave.exec >> lane & 1 != 0);
            for lane in lanes {
                let got = [42, 43, 44, 45].map(|vgpr| wave.vgpr(vgpr, lane));
                assert_eq!(got, texel, "lane {lane}");
            }
        }
    }
}

#[test]
fn a_mesh_pass_leaves_each_wave_as_launch_and_the_interpreter_do() {
    passes_as_interpreted(MESH_GROUP, STEP_LIMIT);
}

/// What this proves (§12.4 step 77): an entry whose cases share functions
/// runs its waves as one with a function per instruction does.
#[test]
fn a_mesh_pass_whose_cases_share_functions_leaves_each_wave_as_the_interpreter_does() {
    passes_as_interpreted(&mesh_group_past_sharing(), SHARING_STEP_LIMIT);
}

/// The pass of `program`, within `step_limit` steps, compared wave by wave
/// with [`interpreted`]: the outcome, every register, the allocation
/// request and the exports.
fn passes_as_interpreted(program: &[u32], step_limit: u32) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let lowered = lower_mesh(program, step_limit);
    let scene = memory(None);
    let after = pass(&gpu, &lowered, &scene);
    let expected = interpreted(program, &scene, step_limit);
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
pub(super) fn meshlets(memory: &Memory) -> Vec<Result<Meshlet, Refusal>> {
    let ran: Vec<Wave64> = interpreted(MESH_GROUP, memory, STEP_LIMIT)
        .into_iter()
        .map(|(_, ran, _)| ran)
        .collect();
    ran.chunks_exact(GROUP_WAVES)
        .map(|group| assemble(&[group[0].clone(), group[1].clone()]))
        .collect()
}

/// Each triangle of `meshlet` with its corners in clip space and the
/// colour the pixel shape draws its first corner's `param0` in.
pub(super) fn triangles(
    meshlet: &Meshlet,
    memory: &Memory,
) -> Vec<(Vec<[f32; 4]>, [u32; CHANNELS])> {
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
    let lowered = lower_mesh(MESH_GROUP, STEP_LIMIT);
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
        let root = draw_root_signature(device, false, false).unwrap();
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
            Some(blob_bytes(&ps_code)),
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
        let launch = self.lowered.layout.launch(&head(memory), regions, None);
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
                counter.fill(&list);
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
        let pixels = Readback::record(
            device,
            &list,
            &self.target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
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
