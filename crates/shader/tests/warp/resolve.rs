//! Draws on WARP through the first real resolver
//! (docs/shader-draw-form.md §9.6; §9.9 step 11, first-draw PR K): hand-
//! built lists replayed by `TitleHeaps` with `with_draw_resolve`, which
//! makes the host pipeline by description, the host target from the
//! recorded view, the launch block from the description's launch map,
//! the memory from the title region the root view lies in, and the
//! `stops` buffers, read back after the list ran.
//!
//! The vertex shape takes its buffer's base from `s[8:9]`
//! ([`VERTEX_FROM_SGPRS`]), as a console vertex shader takes a root view's
//! address, and its region is a host allocation opened as title memory is.
//! A fetching vertex entry (design vertex-fetch.md F7) reads its position
//! from a bound vertex buffer through the launch block's buffer header,
//! with no root view, so the region is the buffer's.
//! A mesh dispatch (§12.4 step 4) runs the corpus's mesh-shaped program
//! through its waves' compute pipeline and draws its assembly entry, in
//! the resolver's passes.
//! Not exercised here: a depth target, hardware, and a write-watched
//! region.

mod learned;
mod pixel_store;
mod vertex_buffers;
mod vertex_store;

use super::draw::{
    described_when_done, layers, pixel, placed, triangle_drawn, triangles_drawn, vertex, Listed,
    Readback, CHANNELS, CLEAR, DEPTH, HOST_BYTES, MEMORY_BASE, TRIANGLE,
};
use super::mesh::{meshlets, triangles};
use super::{turn, uploaded};
use crate::corpus::compute::{
    lshl_add, table_stores_through, HEAP_LOADS, HEAP_LOADS_HEAP_SGPR, HEAP_LOADS_INDEX,
    HEAP_LOADS_INDEX_SGPR, HEAP_LOADS_TABLE_SGPR, HEAP_LOADS_USER_SGPRS, TABLE_STORES,
    TABLE_STORES_CONSTANT_SGPR, TABLE_STORES_RECORD, TABLE_STORES_TABLE_SGPR,
    TABLE_STORES_USER_SGPRS,
};
use crate::corpus::mesh::{
    self, mesh_group_of_table, FIRST_GROUP, GROUPS, MESH_GROUP, MESH_TABLE_SGPR,
};
use crate::corpus::{PIXEL_SHAPE, STEP_LIMIT, VERTEX_FROM_SGPRS};
use anaconda_d3d12::compile_queue::Tier;
use anaconda_d3d12::gpu::blit::{copy_level, transition};
use anaconda_d3d12::gpu::draw::DrawPipelines;
use anaconda_d3d12::gpu::dxc;
use anaconda_d3d12::gpu::tiles::{run_once, HostPages};
use anaconda_d3d12::gpu::title_memory::TitleHeaps;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_dxc, require_gpu};
use anaconda_memory::list::barrier::{
    BufferEntry, PartCounts, TextureBarrier, ACCESS_UNORDERED_ACCESS, ALL_SUBRESOURCES,
    LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_QUEUE_GENERIC_READ, LAYOUT_RENDER_TARGET,
    LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, TEXTURE_BARRIER_BYTES,
};
use anaconda_memory::list::indirect::{Argument, Writer};
use anaconda_memory::list::query::{Count, Query, Resolve as QueryResolve, Unknown};
use anaconda_memory::list::replay::{Executed, Unresolved};
use anaconda_memory::list::resolve::{
    resource_description, FetchFacts, FetchInput, COMPUTE_GROUPS_PER_PASS, COMPUTE_PASSES_MAX,
    DRAW_PASSES, HANG_PIECES_LOGGED,
};
use anaconda_memory::list::shader_view::fixture::{
    at_address, laid_out_desc, shaped_desc, shaped_unordered_desc, shaped_view_desc, streamed_desc,
    texture_view_desc_at, unordered_texture_desc, DIMENSION, MIP_LEVELS, MOST_DETAILED_MIP,
};
use anaconda_memory::list::shader_view::{Shape, TextureView, Viewed};
use anaconda_memory::list::table::{TableRead, WriteTargets, TABLE_READ_BYTES};
use anaconda_memory::list::target::fixture::{
    bound_render_target, depth_desc, entry_at, render_target_desc, render_target_entry,
    texture_desc, with, with_flags, DEPTH_FORMAT, SIDE,
};
use anaconda_memory::list::target::{
    TargetKind, TargetView, ALLOW_DEPTH_STENCIL, ALLOW_UNORDERED_ACCESS, CLEAR_DEPTH,
    CLEAR_STENCIL, DSV_TEXTURE2D, DSV_TEXTURE2DARRAY, READ_ONLY_DEPTH,
};
use anaconda_memory::list::view::fixture::{
    shader_resource_desc, unordered_desc, R32_TYPELESS, UNORDERED_RAW,
};
use anaconda_memory::list::view::{BufferView, NullView, DESCRIPTOR_BYTES};
use anaconda_memory::list::{
    self as recorded, Command, IndexBuffer, IndexFormat, Recording, RenderTargets, Topology,
    VertexBuffer, ViewHeap, DISPATCH_GROUPS_MAX,
};
use anaconda_memory::pool::{PoolView, Section};
use anaconda_memory::{
    ComputeLowering, ComputeProgram, Descriptions, DrawPipeline, GpuMemory, MeshPipeline,
    WaitCaller,
};
use anaconda_pipeline::launch::{
    Launch as SgprLaunch, LaunchRefusal, SlotMask, Source, SourceKind, StageMap,
};
use anaconda_pipeline::root_signature::Descriptor;
use anaconda_pipeline::{Carried, DepthStencil, OPAQUE, TOPOLOGY_TRIANGLE};
use anaconda_rdna::Wave;
use anaconda_shader::container::PIXEL_LAUNCH;
use anaconda_shader::{
    assembly, draw_stop_names, lower_compute, lower_compute_shared, lower_compute_sized,
    lower_lane, lower_lane_fetching, lower_lane_with, lower_mesh, lower_mesh_given,
    mesh_stop_names, not_given_stop_slots, triangle, ColourTarget, GroupForm, ImageUse, LaneLaunch,
    Launch, Linkage, Lowered, PixelLaunch, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST,
    STATIC_SHAPE_BYTES,
};
use anaconda_wave::compute::GROUP_THREADS;
use anaconda_wave::export::ColourFormat;
use anaconda_wave::fetch::{Fetch, Format, Input, FLOAT_BYTES};
use anaconda_wave::image::BufferSite;
use anaconda_wave::memory::{Memory, RAW_BOUNDED, RAW_DWORDS};
use anaconda_wave::mesh::MAX_VERTICES;
use anaconda_wave::VGPRS;
use std::collections::{BTreeSet, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, HANDLE as OsHandle, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Resource, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BLEND_BLEND_FACTOR,
    D3D12_COMPARISON_FUNC, D3D12_COMPARISON_FUNC_ALWAYS, D3D12_COMPARISON_FUNC_EQUAL,
    D3D12_DEPTH_WRITE_MASK_ALL, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_STENCIL_OP,
    D3D12_STENCIL_OP_INCR_SAT, D3D12_STENCIL_OP_KEEP,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFileEx, UnmapViewOfFile, VirtualAlloc, VirtualFree,
    FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    PAGE_READWRITE, SEC_COMMIT,
};

/// The descriptions [`described`] lists, by number.
const DRAWS: usize = 0;
/// One drawing to another format than the bound view's.
const OTHER_FORMAT: usize = 1;
/// One whose launch map is refused.
const NO_LAUNCH: usize = 2;
/// One whose launch map names no root view.
const NO_VIEW: usize = 3;
/// One whose vertex entry fetches its position, with no root view.
const FETCHES: usize = 4;
/// One whose vertex entry fetches, with root view 0 choosing the region.
const FETCHES_IN_VIEW: usize = 5;
/// The mesh description, alone in its list ([`mesh_described`]).
const MESH: usize = 0;
/// The target's format, and the other format.
const FLOAT4: u32 = DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32;
const UNORM4: u32 = DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32;
/// The title's handle and resource object for the one target.
const HANDLE: u64 = 0x100;
const RESOURCE: u64 = 0x7000;
/// The title resource object of an 8-bit RGBA target.
const RGBA8_RESOURCE: u64 = 0x7100;
/// The vertex shape's dwords: four for each vertex it reads.
const SCENE_DWORDS: usize = 64;
/// Where the root view lies in the allocation: the scene's dwords end at
/// the region's end, so a vertex past them reads outside it.
const SCENE_AT: usize = HOST_BYTES - SCENE_DWORDS * 4;
/// The vertex shape reads vertex `n`'s dwords at byte `n * VERTEX_BYTES`.
const VERTEX_BYTES: u32 = 16;
/// The first vertex whose dwords are past the region.
const PAST: u32 = (SCENE_DWORDS / 4) as u32;
/// An address no commit holds.
const UNTRACKED: u64 = 0x10;
/// The SGPRs the vertex shape reads its base from, and the user SGPRs.
const PAIR_FIRST: u8 = 8;
const USER_SGPRS: u16 = 10;

/// A fetching vertex program, synthetic encodings: `s_swappc_b64 s[4:5],
/// s[4:5]` (the call the fetch takes the place of), `v_mov_b32_e32 v7,
/// 1.0`, `exp pos0 v4, v5, v6, v7 done`, `exp param0 v4, v5, v6, v7`,
/// `s_endpgm`: the fetched position is exported as itself and as the
/// parameter.
const FETCH_POSITION: &[u32] = &[
    0xbe84_2104,
    0x7e0e_02f2,
    0xf800_08cf,
    0x0706_0504,
    0xf800_020f,
    0x0706_0504,
    0xbf81_0000,
];
/// The fetched vertex: x, y and depth as three floats.
const FETCHED_FLOATS: u32 = 3;
const FETCHED_STRIDE: u32 = FETCHED_FLOATS * FLOAT_BYTES;
/// Where the fetched vertices lie in the allocation: its start, apart
/// from the scene at its end.
const FETCHED_AT: usize = 0;

/// The plan [`FETCH_POSITION`] is lowered with: three floats at 0 to
/// v4-v6.
fn position_fetch() -> Fetch {
    Fetch {
        inputs: vec![Input {
            first_vgpr: 4,
            used: 0b111,
            format: Format::Float32 {
                components: FETCHED_FLOATS as u8,
            },
            offset: 0,
            buffer: 0,
        }],
        vertex_id: true,
        instance_id: false,
    }
}

/// What the resolver reads of that plan: slot 0, one vertex's bytes.
fn position_facts() -> FetchFacts {
    FetchFacts {
        slot: 0,
        reads: FETCHED_STRIDE,
        inputs: vec![FetchInput {
            semantic: "POSITION0".to_string(),
            offset: 0,
            components: FETCHED_FLOATS,
            component_bytes: FLOAT_BYTES,
        }],
    }
}

/// The fetched triangle's vertex `n`: its position, and its parameter,
/// the same values as dwords.
fn fetched_vertex(n: usize) -> ([f32; 4], [u32; 4]) {
    let (x, y) = TRIANGLE[n];
    let position = [x, y, DEPTH, 1.0];
    (position, position.map(f32::to_bits))
}

/// The memory the vertex shape reads: the triangle's corners as vertices
/// 0, 1 and 2, the rest zero; at the base the interpreter's vertex shape
/// names, as it reads the same dwords as [`VERTEX_FROM_SGPRS`] given that
/// base in `s[8:9]` (the corpus test of that shape).
fn scene() -> Memory {
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; SCENE_DWORDS],
    };
    for (n, corner) in (0..).zip(TRIANGLE) {
        placed(&mut memory, n * VERTEX_BYTES, corner);
    }
    memory
}

/// The launch map the descriptions take: the pair from `s[8:9]` of root
/// view 0, the mask after the user SGPRs.
fn sgpr_launch() -> SgprLaunch {
    SgprLaunch {
        sources: vec![Source {
            first: PAIR_FIRST,
            kind: SourceKind::View { parameter: 0 },
        }],
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    }
}

/// The images `lowered` names, for the test binary's life.
fn images_of(lowered: &Lowered) -> &'static [ImageUse] {
    Box::leak(lowered.images().into())
}

/// A pipeline of `vs` and the pixel shape drawing to the float target,
/// with the launch map [`sgpr_launch`]. Its text lives for the test
/// binary.
fn pipeline_of(vs: &Lowered) -> DrawPipeline<'static> {
    pipeline_with(vs, &lower_lane(PIXEL_SHAPE, STEP_LIMIT))
}

/// [`pipeline_of`] of the pixel program `ps`, which exports as the pixel
/// shape does.
fn pipeline_with(vs: &Lowered, ps: &Lowered) -> DrawPipeline<'static> {
    pipeline_launched(vs, ps, &PixelLaunch::default())
}

/// [`pipeline_with`] of a pixel program launched as `pixel` says, with the
/// setup geometry entry its interpolations need if any.
fn pipeline_launched(vs: &Lowered, ps: &Lowered, pixel: &PixelLaunch) -> DrawPipeline<'static> {
    let vertex = vs
        .vertex(&Launch {
            vertex_index: Some(0),
        })
        .unwrap();
    let setup = ps.setup(&linked(vs), pixel).unwrap();
    let pixel = pixel_shape(vs, ps, pixel);
    DrawPipeline {
        vertex: super::shared(vertex),
        geometry: (setup.as_ref()).map(|setup| super::shared(triangle(&vs.handed_on(), setup))),
        pixel: Some(super::shared(pixel)),
        targets: &[FLOAT4],
        depth: 0,
        topology: TOPOLOGY_TRIANGLE,
        samples: 1,
        state: &OPAQUE,
        launch: Ok(Box::leak(Box::new(sgpr_launch()))),
        stop_slots: [vs.draw_stop_slots(), ps.draw_stop_slots(), 0],
        stop_names: [&[], &[]],
        learns: [vs, ps].map(learns),
        fetch: &[],
        interpolates: setup.is_some(),
        images: [images_of(vs), images_of(ps)],
        table_slots: [&[], &[]],
        written: [vs, ps].map(written_of),
        mesh: None,
    }
}

/// The `stops` slots of `lowered`'s entry that count a load not given, where
/// it learns from its stops.
fn learns(lowered: &Lowered) -> Option<&'static [usize]> {
    let slots = || &*not_given_stop_slots(lowered.stops()).leak();
    lowered.learns().then(slots)
}

/// Where the buffer `lowered` stores to is named, where it stores.
fn written_of(lowered: &Lowered) -> Option<&'static BufferSite> {
    let site = lowered.written()?.clone().expect("its base");
    Some(Box::leak(Box::new(site)))
}

/// What links a pixel program's attribute 0 to what `vs` hands on.
fn linked(vs: &Lowered) -> Linkage {
    Linkage {
        parameters: vec![0],
        handed_on: Some(vs.handed_on()),
    }
}

/// The pixel shape `ps`'s entry, launched as `launch` says, linked to what
/// `vs` hands on and drawing to the float target.
fn pixel_shape(vs: &Lowered, ps: &Lowered, launch: &PixelLaunch) -> String {
    let targets = [ColourTarget {
        slot: 0,
        target: 0,
        format: ColourFormat::Abgr16Float,
        integer: false,
    }];
    ps.pixel(&linked(vs), &targets, launch).unwrap()
}

/// The mesh description: [`MESH_GROUP`]'s assembly entry and the pixel
/// shape drawing to the float target, with the waves' compute entry,
/// s[0:1] from root view 0 (the memory's address, as the corpus launches
/// it).
fn mesh_pipeline() -> DrawPipeline<'static> {
    mesh_pipeline_with(MESH_GROUP, PIXEL_SHAPE)
}

/// [`mesh_pipeline`] of the mesh program `mesh` and the pixel program
/// `pixel`, which takes root view 0 in s[8:9].
fn mesh_pipeline_with(mesh: &[u32], pixel: &[u32]) -> DrawPipeline<'static> {
    let view = |first| Source {
        first,
        kind: SourceKind::View { parameter: 0 },
    };
    mesh_pipeline_of(
        mesh,
        &lower_lane(pixel, STEP_LIMIT),
        [0, PAIR_FIRST].map(view).into(),
        [&[], &[]],
    )
}

/// As [`mesh_pipeline_with`] of the lowered pixel program `ps`, launched
/// from `sources`, the mesh program's rows and the pixel's naming the
/// table slots `table_slots`.
fn mesh_pipeline_of(
    mesh: &[u32],
    ps: &Lowered,
    sources: Vec<Source>,
    table_slots: [&'static [(u8, u16)]; 2],
) -> DrawPipeline<'static> {
    mesh_pipeline_lowered(&lower_mesh(mesh, STEP_LIMIT), ps, sources, table_slots)
}

/// As [`mesh_pipeline_of`] of a mesh program `lowered`.
fn mesh_pipeline_lowered(
    lowered: &Lowered,
    ps: &Lowered,
    sources: Vec<Source>,
    table_slots: [&'static [(u8, u16)]; 2],
) -> DrawPipeline<'static> {
    let launch: &SgprLaunch = Box::leak(Box::new(SgprLaunch {
        sources,
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    }));
    DrawPipeline {
        vertex: super::shared(assembly(lowered).unwrap()),
        geometry: None,
        pixel: Some(super::shared(pixel_shape(
            lowered,
            ps,
            &PixelLaunch::default(),
        ))),
        targets: &[FLOAT4],
        depth: 0,
        topology: TOPOLOGY_TRIANGLE,
        samples: 1,
        state: &OPAQUE,
        launch: Ok(launch),
        stop_slots: [
            mesh_stop_names(lowered.stops()).len(),
            ps.draw_stop_slots(),
            0,
        ],
        stop_names: [&[], &[]],
        learns: [lowered, ps].map(learns),
        fetch: &[],
        interpolates: false,
        images: [images_of(lowered), images_of(ps)],
        table_slots,
        written: [lowered, ps].map(written_of),
        mesh: Some(MeshPipeline {
            waves: super::shared(lowered.mesh_waves().unwrap()),
            wave_dwords: lowered.layout.wave_dwords(),
        }),
    }
}

/// The one description [`MESH`].
fn mesh_described() -> Listed<'static> {
    Listed {
        pipelines: vec![mesh_pipeline()],
        asked: AtomicUsize::new(0),
    }
}

/// The descriptions: [`DRAWS`], [`OTHER_FORMAT`], [`NO_LAUNCH`] and
/// [`NO_VIEW`], each the shapes' entries, then [`FETCHES`] and
/// [`FETCHES_IN_VIEW`], the fetching program's.
fn described() -> Listed<'static> {
    let draws = pipeline_of(&lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT));
    let no_view = Ok(&*Box::leak(Box::new(SgprLaunch {
        sources: Vec::new(),
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    })));
    let fetching = lower_lane_fetching(FETCH_POSITION, STEP_LIMIT, &position_fetch(), false);
    let fetches_in_view = DrawPipeline {
        fetch: Box::leak(Box::new([position_facts()])),
        ..pipeline_of(&fetching)
    };
    Listed {
        pipelines: vec![
            draws,
            DrawPipeline {
                targets: &[UNORM4],
                ..draws
            },
            DrawPipeline {
                launch: Err(LaunchRefusal::Kind(2)),
                ..draws
            },
            DrawPipeline {
                launch: no_view,
                ..draws
            },
            DrawPipeline {
                launch: no_view,
                ..fetches_in_view
            },
            fetches_in_view,
        ],
        asked: AtomicUsize::new(0),
    }
}

/// Little-endian bytes of `values`.
fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A list that sets every piece of state a draw of `description` needs,
/// with root view 0 (or `view` index) at `address`, then draws `vertices`;
/// cleared first when `clear`.
fn list(description: usize, view: u32, address: u64, vertices: u32, clear: bool) -> Recording {
    list_into(
        FLOAT4,
        RESOURCE,
        description,
        (view, address),
        None,
        vertices,
        clear,
    )
}

/// The clear of a target of `format`: [`CLEAR`] for the float target, and
/// mid grey for an 8-bit one, which shows apart from the triangle drawn on
/// it ([`CLEAR`] would read back as the triangle's own bytes).
fn clear_colour(format: u32) -> [f32; CHANNELS] {
    if format == UNORM4 {
        [0.5; CHANNELS]
    } else {
        [CLEAR; CHANNELS]
    }
}

/// As [`list`], into a target of `format` over the title resource
/// `resource`, with root view `view.0` at `view.1`, and `vertex_buffer`
/// bound at slot 0 when given.
fn list_into(
    format: u32,
    resource: u64,
    description: usize,
    (view, address): (u32, u64),
    vertex_buffer: Option<VertexBuffer>,
    vertices: u32,
    clear: bool,
) -> Recording {
    let view = (view, address);
    let mut r = bound_list(format, resource, description, view, vertex_buffer, clear);
    push_draw(&mut r, vertices);
    r
}

/// Records into `r` a draw of `vertices`.
fn push_draw(r: &mut Recording, vertices: u32) {
    r.push(Command::Draw {
        vertices,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    });
}

/// The title's bind of `buffer` at `slot`, its view kept by `r`.
fn bound_vertices(r: &mut Recording, slot: u32, buffer: VertexBuffer) -> Command {
    let view = [
        &buffer.address.to_le_bytes()[..],
        &buffer.size.to_le_bytes(),
        &buffer.stride.to_le_bytes(),
    ];
    Command::VertexBuffers {
        start: slot,
        count: 1,
        views: Some(r.copy(&view.concat()).unwrap()),
    }
}

/// [`list_into`] before its draw.
fn bound_list(
    format: u32,
    resource: u64,
    description: usize,
    (view, address): (u32, u64),
    vertex_buffer: Option<VertexBuffer>,
    clear: bool,
) -> Recording {
    let mut r = Recording::new();
    let side = SIDE as f32;
    let mut commands = Vec::new();
    if clear {
        commands.push(Command::ClearRenderTarget {
            handle: HANDLE,
            color: r.copy(&le(&clear_colour(format))).unwrap(),
            rects: r.copy(&[]).unwrap(),
            view: render_target_entry(&mut r, format, resource),
        });
    }
    let scissor: Vec<u8> = [0, 0, SIDE as i32, SIDE as i32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    commands.extend([
        Command::Viewports(r.copy(&le(&[0.0, 0.0, side, side, 0.0, 1.0])).unwrap()),
        Command::Scissors(r.copy(&scissor).unwrap()),
        Command::BlendFactor(r.copy(&le(&[1.0; 4])).unwrap()),
        Command::Topology(Topology::TriangleList),
        Command::Pipeline(recorded::Pipeline {
            description,
            state_carried: true,
            topology_type: TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        }),
        Command::GraphicsRootSignature(1),
        Command::GraphicsRootView {
            index: view,
            address,
            kind: Some(Descriptor::Srv),
        },
        bound_render_target(&mut r, HANDLE, format, resource),
    ]);
    if let Some(buffer) = vertex_buffer {
        commands.push(bound_vertices(&mut r, 0, buffer));
    }
    for command in commands {
        r.push(command);
    }
    r
}

/// Writes the fetched triangle's vertices at [`FETCHED_AT`] of a title's
/// `dwords`.
fn write_fetched(dwords: &mut [u32]) {
    let fetched = (0..TRIANGLE.len()).flat_map(|n| fetched_vertex(n).1[..3].to_vec());
    for (dword, value) in dwords[FETCHED_AT / 4..].iter_mut().zip(fetched) {
        *dword = value;
    }
}

/// A host allocation holding the scene at [`SCENE_AT`], opened as title
/// memory under heaps replaying through the resolver, and the root view
/// address of the scene. The allocation is freed by [`Title::drop`],
/// after the heaps.
struct Title {
    heaps: Option<TitleHeaps>,
    host: *mut std::ffi::c_void,
    address: u64,
}

impl Title {
    fn new(gpu: &Arc<GpuContext>) -> Title {
        let listed = [
            DRAWS,
            OTHER_FORMAT,
            NO_LAUNCH,
            NO_VIEW,
            FETCHES,
            FETCHES_IN_VIEW,
        ];
        Title::of(gpu, described(), listed.into(), |dwords| {
            dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
            write_fetched(dwords);
        })
    }

    /// As [`Title::new`], with the descriptions `described`, of which
    /// `listed` are resolved, and the allocation's dwords written by
    /// `fill`.
    fn of(
        gpu: &Arc<GpuContext>,
        described: impl Descriptions + 'static,
        listed: BTreeSet<usize>,
        fill: impl FnOnce(&mut [u32]),
    ) -> Title {
        Title::of_heaps(
            TitleHeaps::new(gpu.device().clone()),
            gpu,
            described,
            listed,
            fill,
        )
    }

    /// As [`Title::of`], with the old rule for indirect arguments past
    /// work whose writes are not known when `old_rule`
    /// (`TitleHeaps::with_unknown_stales_arguments`).
    fn of_rule(
        gpu: &Arc<GpuContext>,
        described: impl Descriptions + 'static,
        listed: BTreeSet<usize>,
        old_rule: bool,
        fill: impl FnOnce(&mut [u32]),
    ) -> Title {
        let heaps = TitleHeaps::new(gpu.device().clone()).with_unknown_stales_arguments(old_rule);
        Title::of_heaps(heaps, gpu, described, listed, fill)
    }

    /// As [`Title::of`], its pipelines' entries compiled aside, as the run
    /// compiles them ([`TitleHeaps::with_compiles_aside`]).
    fn of_aside(
        gpu: &Arc<GpuContext>,
        described: impl Descriptions + 'static,
        listed: BTreeSet<usize>,
        fill: impl FnOnce(&mut [u32]),
    ) -> Title {
        let heaps = TitleHeaps::new(gpu.device().clone()).with_compiles_aside();
        Title::of_heaps(heaps, gpu, described, listed, fill)
    }

    /// As [`Title::of`], over `heaps`.
    fn of_heaps(
        heaps: TitleHeaps,
        gpu: &Arc<GpuContext>,
        described: impl Descriptions + 'static,
        listed: BTreeSet<usize>,
        fill: impl FnOnce(&mut [u32]),
    ) -> Title {
        // SAFETY: a fresh allocation, released in `drop`.
        let host =
            unsafe { VirtualAlloc(None, HOST_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!host.is_null());
        // SAFETY: the allocation is HOST_BYTES long, and not yet shared.
        fill(unsafe { std::slice::from_raw_parts_mut(host.cast::<u32>(), HOST_BYTES / 4) });
        let heaps = heaps
            .with_draw_resolve(gpu.clone(), Arc::new(described), listed)
            .unwrap();
        heaps.commit(host as u64, HOST_BYTES as u64).unwrap();
        Title {
            heaps: Some(heaps),
            host,
            address: host as u64 + SCENE_AT as u64,
        }
    }

    /// The view of the fetched triangle's vertices.
    fn fetched(&self) -> VertexBuffer {
        VertexBuffer {
            address: self.host as u64 + FETCHED_AT as u64,
            size: TRIANGLE.len() as u32 * FETCHED_STRIDE,
            stride: FETCHED_STRIDE,
        }
    }

    fn heaps(&self) -> &TitleHeaps {
        self.heaps.as_ref().unwrap()
    }

    /// What replaying `list` made of it.
    fn execute(&self, list: &Recording) -> Executed {
        self.execute_all(&[list])
    }

    /// What replaying `lists` made of them, once the GPU has run them
    /// (`TitleHeaps::settle`), with the stop reasons they reached, the
    /// stages at the step limit and the query results not known for a stop.
    fn execute_all(&self, lists: &[&Recording]) -> Executed {
        let executed = self.heaps().execute(lists);
        let settled = self.heaps().settle();
        Executed {
            stops_reached: executed.stops_reached + settled.reached,
            step_limits_hit: executed.step_limits_hit + settled.step_limits_hit,
            query_results_unknown: executed.query_results_unknown + settled.query_results,
            ..executed
        }
    }

    /// What the queries of each resolve of the last execute counted, read
    /// now.
    fn counts(&self) -> Vec<Vec<Count>> {
        let reads = self.heaps().query_results();
        reads.into_iter().map(|read| read()).collect()
    }
}

/// The occlusion query `index` of the title's one query heap.
fn query(index: u32) -> Query {
    Query {
        heap: 0x5000,
        index,
    }
}

/// The resolve of the first `count` queries.
fn resolve_queries(count: u32) -> Command {
    Command::ResolveQueries(QueryResolve {
        first: query(0),
        count,
        buffer: 0x6000,
        at: 0x8000,
    })
}

/// The pixels of `title`'s target that are not its clear's.
fn pixels_drawn(gpu: &GpuContext, title: &Title) -> u64 {
    let drawn = |pixel: &&[u32; CHANNELS]| **pixel != [CLEAR.to_bits(); CHANNELS];
    target_pixels(gpu, title).iter().filter(drawn).count() as u64
}

impl Drop for Title {
    fn drop(&mut self) {
        // The replayer waited for its lists: the heaps may close before
        // the allocation goes.
        drop(self.heaps.take());
        // SAFETY: the allocation made in `new`, no longer used.
        unsafe { VirtualFree(self.host, 0, MEM_RELEASE) }.unwrap();
    }
}

/// What this proves: a draw replayed through the resolver reads the
/// title region its root view lies in, at an address inside the region,
/// and draws the interpreter's triangle into the host target the
/// resolver made, after the recorded clear through the same view.
#[test]
fn a_draw_through_the_resolver_reads_its_root_view_region_into_a_host_target() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::new(&gpu);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute(&list(DRAWS, 0, title.address, 3, true));
    assert_eq!(
        executed,
        Executed {
            draws_made: 1,
            draws_waited: 1,
            clears_made: 1,
            draws_approximate: 1,
            draws_placeholder: 1,
            ..Executed::default()
        }
    );
    assert_eq!(gpu.queue().timeline().sent(), sent + 1, "one host list");

    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    let pixels = Readback::of(&gpu, &target);
    let memory = scene();
    let corner: Vec<[f32; 4]> = (0..3)
        .map(|n| vertex(&memory, n * VERTEX_BYTES).0)
        .collect();
    let colour = pixel(&memory, vertex(&memory, 0).1);
    let clear = [CLEAR.to_bits(); CHANNELS];
    let inside = triangle_drawn(&pixels, SIDE, &corner, colour, clear);
    assert!(inside > 0, "the triangle covers pixel centres");

    // The frame's shown target is that target, which is not 8-bit RGBA,
    // so it is not read back.
    let shown = title.heaps().frame().expect("a draw named a target");
    assert!(shown.is_err_and(|e| e.contains("8-bit RGBA")));
}

/// What this proves: the frame read back is the target of the last draw
/// made, an 8-bit RGBA one, as the GPU left it: the clear with the
/// triangle over part of it, in rows of the target's width.
#[test]
fn the_frame_reads_back_the_last_drawn_rgba8_target() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::new(&gpu);
    assert!(title.heaps().frame().is_none(), "nothing drawn yet");
    let list = list_into(
        UNORM4,
        RGBA8_RESOURCE,
        OTHER_FORMAT,
        (0, title.address),
        None,
        3,
        true,
    );
    let executed = title.execute(&list);
    assert_eq!(executed.draws_made, 1, "{executed:?}");
    let frame = title
        .heaps()
        .frame()
        .expect("a draw named a target")
        .unwrap();
    assert_eq!((frame.width, frame.height), (SIDE, SIDE));
    assert_eq!(frame.rgba.len(), (SIDE * SIDE * 4) as usize);
    let pixels: Vec<&[u8]> = frame.rgba.chunks_exact(4).collect();
    let cleared = pixels[0];
    let drawn = pixels.iter().filter(|p| **p != cleared).count();
    assert!(
        drawn > 0 && drawn < pixels.len(),
        "the triangle covers part of the clear: {drawn} of {}",
        pixels.len()
    );
}

/// What this proves: with placeholder fill on, a placeholder target is
/// filled with magenta before its first draw in each execute, so the
/// pixels the triangle did not cover read back magenta, the same in the
/// next execute, after that list's own clear.
#[test]
fn a_placeholder_target_is_filled_before_its_first_draw_in_each_execute() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::new(&gpu);
    title.heaps().resolver().unwrap().fill_placeholders();
    let magenta = [255, 0, 255, 255];
    let drawn = |clear: bool| {
        let list = list_into(
            UNORM4,
            RGBA8_RESOURCE,
            OTHER_FORMAT,
            (0, title.address),
            None,
            3,
            clear,
        );
        let executed = title.execute(&list);
        assert_eq!(
            (executed.draws_made, executed.draws_placeholder),
            (1, 1),
            "{executed:?}"
        );
        let frame = title.heaps().frame().unwrap().unwrap();
        let pixels: Vec<[u8; 4]> = frame
            .rgba
            .chunks_exact(4)
            .map(|p| p.try_into().unwrap())
            .collect();
        pixels.iter().filter(|&&p| p == magenta).count()
    };
    let filled = drawn(false);
    assert!(
        filled > 0 && filled < (SIDE * SIDE) as usize,
        "magenta around the triangle: {filled}"
    );
    assert_eq!(drawn(true), filled, "filled again, over the clear");
}

/// What this proves: each refusal the resolver adds is counted under its
/// own reason, a vertex that reads past its region stops and is counted,
/// and the rings are free again for the next execute.
#[test]
fn the_resolver_refuses_by_name_and_counts_stops() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::new(&gpu);
    let refused = |list: Recording, why: Unresolved| {
        let executed = title.execute(&list);
        assert_eq!(executed.draws_made, 0, "{why:?}: {executed:?}");
        assert_eq!(executed.draws_refused.of(why), 1, "{executed:?}");
        assert_eq!(executed.draws_refused.total(), 1, "{executed:?}");
    };
    refused(list(DRAWS, 0, UNTRACKED, 3, false), Unresolved::Memory);
    refused(
        list(OTHER_FORMAT, 0, title.address, 3, false),
        Unresolved::TargetFormat,
    );
    refused(
        list(NO_LAUNCH, 0, title.address, 3, false),
        Unresolved::LaunchSgprs,
    );
    refused(
        list(DRAWS, 1, title.address, 3, false),
        Unresolved::LaunchSgprs,
    );
    // With no root view the draw is made over no memory: the vertex
    // shape's reads stop their lanes.
    let executed = title.execute(&list(NO_VIEW, 0, title.address, 3, false));
    assert_eq!(executed.draws_made, 1, "{executed:?}");
    assert!(executed.stops_reached >= 1, "{executed:?}");

    // The last triangle's vertices past the region stop: the draw is
    // made, and their one reason is counted. Twice, so the rings were
    // freed after the first.
    for _ in 0..2 {
        let executed = title.execute(&list(DRAWS, 0, title.address, PAST + 2, false));
        assert_eq!(executed.draws_made, 1, "{executed:?}");
        assert_eq!(executed.stops_reached, 1, "{executed:?}");
    }
}

/// What this proves: a draw with no root view whose vertex entry fetches
/// reads its positions from the bound vertex buffer through the launch
/// block's buffer header, in the region opened at the buffer, and draws
/// the triangle it exports, counted as assumed; a draw with no buffer
/// bound is `VertexBuffer`, and a buffer outside the region the root
/// view chose is `FetchRegion`.
#[test]
fn a_draw_fetches_its_vertices_from_its_buffer_and_refuses_another_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::new(&gpu);
    let fetching = |description, view, buffer| {
        let root = (0, view);
        title.execute(&list_into(
            FLOAT4,
            RESOURCE,
            description,
            root,
            buffer,
            3,
            true,
        ))
    };
    let executed = fetching(FETCHES, title.address, Some(title.fetched()));
    assert_eq!(
        (
            executed.draws_made,
            executed.draws_fetch_assumed,
            executed.stops_reached
        ),
        (1, 1, 0),
        "{executed:?}"
    );
    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    let pixels = Readback::of(&gpu, &target);
    let corner: Vec<[f32; 4]> = (0..3).map(|n| fetched_vertex(n).0).collect();
    let colour = pixel(&scene(), fetched_vertex(0).1);
    let clear = [CLEAR.to_bits(); CHANNELS];
    let inside = triangle_drawn(&pixels, SIDE, &corner, colour, clear);
    assert!(inside > 0, "the fetched triangle covers pixel centres");

    let refused = |executed: Executed, why: Unresolved| {
        assert_eq!(executed.draws_made, 0, "{why:?}: {executed:?}");
        assert_eq!(executed.draws_refused.of(why), 1, "{executed:?}");
    };
    refused(
        fetching(FETCHES, title.address, None),
        Unresolved::VertexBuffer,
    );
    let elsewhere = VertexBuffer {
        address: UNTRACKED,
        ..title.fetched()
    };
    refused(
        fetching(FETCHES_IN_VIEW, title.address, Some(elsewhere)),
        Unresolved::FetchRegion,
    );
}

/// A list that clears the float target, binds the mesh description with
/// root view 0 at `address` and every piece of state its draw needs, and
/// dispatches `groups` mesh groups.
fn mesh_list(address: u64, groups: u32) -> Recording {
    let dispatch = Command::DispatchMesh {
        x: groups,
        y: 1,
        z: 1,
    };
    mesh_list_ending(address, dispatch)
}

/// As [`mesh_list`], ending with the mesh `dispatch`.
fn mesh_list_ending(address: u64, dispatch: Command) -> Recording {
    mesh_list_of(address, &[], dispatch)
}

/// As [`mesh_list_ending`], with each of `tables` bound at its root
/// parameter.
fn mesh_list_of(address: u64, tables: &[(u32, u64)], dispatch: Command) -> Recording {
    let mut r = Recording::new();
    let side = SIDE as f32;
    let scissor: Vec<u8> = [0, 0, SIDE as i32, SIDE as i32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let commands = [
        Command::ClearRenderTarget {
            handle: HANDLE,
            color: r.copy(&le(&clear_colour(FLOAT4))).unwrap(),
            rects: r.copy(&[]).unwrap(),
            view: render_target_entry(&mut r, FLOAT4, RESOURCE),
        },
        Command::Viewports(r.copy(&le(&[0.0, 0.0, side, side, 0.0, 1.0])).unwrap()),
        Command::Scissors(r.copy(&scissor).unwrap()),
        Command::BlendFactor(r.copy(&le(&[1.0; 4])).unwrap()),
        Command::Pipeline(recorded::Pipeline {
            description: MESH,
            state_carried: true,
            topology_type: TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: true,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        }),
        Command::GraphicsRootSignature(1),
        Command::GraphicsRootView {
            index: 0,
            address,
            kind: Some(Descriptor::Srv),
        },
        bound_render_target(&mut r, HANDLE, FLOAT4, RESOURCE),
    ];
    let tables = tables
        .iter()
        .map(|&(index, handle)| Command::GraphicsRootTable { index, handle });
    for command in commands.into_iter().chain(tables).chain([dispatch]) {
        r.push(command);
    }
    r
}

/// What this proves: a mesh dispatch replayed through the resolver runs
/// its waves' compute pipeline over the title region its root view lies
/// in and draws, through its assembly entry, the triangles
/// `anaconda_wave::mesh::assemble` gives for its groups, into the host
/// target; it counts `Hatch::MeshLaunchAssumed`. Groups 0 to 4 ask for
/// nothing (their count dwords are zero) and draw nothing. An indirect
/// dispatch whose argument in title memory the CPU wrote with the same
/// groups draws the same pixels, read with no wait, and counts
/// `Hatch::MeshIndirectAssumed` too (docs/shader-draw-form.md §12.4 step
/// 6, compute replay plan C6); one whose argument was not found stays
/// refused.
#[test]
fn a_mesh_dispatch_through_the_resolver_draws_its_groups_triangles() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let scene = mesh::memory(None);
    let title = Title::of(&gpu, mesh_described(), [MESH].into(), |dwords| {
        dwords[..scene.dwords.len()].copy_from_slice(&scene.dwords);
        dwords[ARGUMENT_AT / 4..][..3].copy_from_slice(&[FIRST_GROUP + GROUPS, 1, 1]);
    });
    let executed = title.execute(&mesh_list(title.host as u64, FIRST_GROUP + GROUPS));
    assert_eq!(
        executed,
        Executed {
            draws_made: 1,
            draws_waited: 1,
            clears_made: 1,
            draws_approximate: 1,
            draws_placeholder: 1,
            draws_mesh_launch_assumed: 1,
            ..Executed::default()
        }
    );

    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    let pixels = assert_scene_drawn(&gpu, &title);

    // An indirect mesh dispatch with no count read stays refused, by name.
    let indirect = Command::DispatchMeshIndirect {
        arguments: 0,
        offset: 0,
        buffer: 0,
    };
    let mut unread = mesh_list(title.host as u64, 1);
    unread.push(indirect);
    let executed = title.execute(&unread);
    assert_eq!(executed.draws_made, 1);
    assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirect), 1);

    // With its argument found where the CPU wrote the same groups, it
    // draws as the direct one.
    let mut read = mesh_list_ending(title.host as u64, indirect);
    let index = read.commands().len() - 1;
    read.set_arguments(vec![(index, argument(&title, Writer::Cpu))]);
    let executed = title.execute(&read);
    assert_eq!(executed.draws_made, 1);
    assert_eq!(executed.draws_refused.total(), 0);
    assert_eq!(executed.draws_mesh_launch_assumed, 1);
    assert_eq!(executed.draws_mesh_indirect_assumed, 1);
    assert_eq!(executed.indirect_flushes, 0, "the CPU's: no wait");
    assert_eq!(Readback::of(&gpu, &target), pixels);
}

/// What this proves (docs/shader-draw-form.md §12.4 steps 126 and 136): a
/// query of the title counts the samples a mesh dispatch draws, one for each
/// pixel of its triangles, which do not overlap. With a group that stops for
/// what it asks for, the other drawn as before, it is not known.
#[test]
fn a_query_counts_the_samples_a_mesh_dispatch_draws() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let refused = mesh::request((MAX_VERTICES + 1, 1));
    for (first_request, stops) in [(None, false), (Some(refused), true)] {
        let scene = mesh::memory(first_request);
        let title = Title::of(&gpu, mesh_described(), [MESH].into(), |dwords| {
            dwords[..scene.dwords.len()].copy_from_slice(&scene.dwords);
        });
        let mut list = mesh_list_ending(title.host as u64, Command::BeginQuery(query(0)));
        for command in [
            Command::DispatchMesh {
                x: FIRST_GROUP + GROUPS,
                y: 1,
                z: 1,
            },
            Command::EndQuery(query(0)),
            resolve_queries(1),
        ] {
            list.push(command);
        }
        let executed = title.execute(&list);
        assert_eq!(
            (executed.draws_made, executed.query_results_unknown),
            (1, u64::from(stops))
        );
        let counts = title.counts();
        if stops {
            assert!(pixels_drawn(&gpu, &title) > 0, "the other group");
            assert_eq!(counts, [[Err(Unknown::Stopped)]]);
        } else {
            assert_scene_drawn(&gpu, &title);
            assert_eq!(counts, [[Ok(pixels_drawn(&gpu, &title))]]);
        }
    }
}

/// The target of `title` after a draw of the mesh scene, checked to hold
/// the triangles of its groups over [`CLEAR`] and nothing else.
fn assert_scene_drawn(gpu: &GpuContext, title: &Title) -> Vec<[u32; CHANNELS]> {
    assert_scene_drawn_in(gpu, title, None)
}

/// As [`assert_scene_drawn`], every triangle in `colour` when given.
fn assert_scene_drawn_in(
    gpu: &GpuContext,
    title: &Title,
    colour: Option<[u32; CHANNELS]>,
) -> Vec<[u32; CHANNELS]> {
    let pixels = target_pixels(gpu, title);
    let scene = mesh::memory(None);
    let expected: Vec<_> = meshlets(&scene)
        .iter()
        .flat_map(|meshlet| triangles(meshlet.as_ref().unwrap(), &scene))
        .collect();
    assert_eq!(expected.len(), GROUPS as usize, "a triangle a group");
    let list: Vec<_> = expected
        .iter()
        .map(|(c, own)| (&c[..], colour.unwrap_or(*own)))
        .collect();
    let clear = [CLEAR.to_bits(); CHANNELS];
    let inside = triangles_drawn(&pixels, SIDE, &list, clear);
    assert!(inside.iter().all(|n| *n > 0), "{inside:?}");
    pixels
}

/// Where the indirect tests' argument lies in the allocation: past the
/// mesh scene, apart from the counting program's count.
const ARGUMENT_AT: usize = SCENE_AT;

/// The argument at [`ARGUMENT_AT`] in `title`'s allocation, in a buffer
/// that starts there, marked by `writer`.
fn argument(title: &Title, writer: Writer) -> Argument {
    let at = title.host as u64 + ARGUMENT_AT as u64;
    Argument {
        at,
        buffer: at,
        writer,
    }
}

/// A counting compute program, synthetic encodings: builds a raw
/// descriptor whose base is the table's low half, `s8`, in s[0:3]
/// (`s_mov_b32 s0, s8`, then as `THREE_REGION_WRITES` does), then every
/// lane adds 1 to the dword at that address (`v_mov_b32_e32 v1, 0`,
/// `v_mov_b32_e32 v2, 1`, `buffer_atomic_add v2, v1, s[0:3], 0 offen`),
/// `s_endpgm`: a pass leaves 64 times its groups there.
const COUNTS: &[u32] = &[
    0xbe80_0308,
    0xbe81_03ff,
    0x0001_0000,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x7e02_0280,
    0x7e04_0281,
    0xe0c8_1000,
    0x8000_0201,
    0xbf81_0000,
];
/// The SGPR [`COUNTS`] reads the table's low half from, and its user
/// SGPRs: the group's number goes in the next.
const COUNT_TABLE_SGPR: u8 = 8;
const COUNT_USER_SGPRS: u16 = 9;
/// Where the count lies in the allocation, and the table handle naming it.
const COUNT_AT: usize = 0x100;
/// Groups dispatched: more than one pass's, so the second pass's waves
/// are launched from their own block.
const COUNT_GROUPS: u32 = COMPUTE_GROUPS_PER_PASS + 2;
/// Each allocation dword before the dispatch, apart from the count's 0.
const UNTOUCHED: u32 = 0x5eed_0000;
/// Lanes of a group: each adds 1.
const GROUP_LANES: u32 = 64;

/// The one compute program, [`COUNTS`], numbered 0: no descriptions.
struct Counts(ComputeProgram);

/// The compute program [`Counts`] also gives program 0's entry as.
const SAME_ENTRY: usize = 2;

impl Descriptions for Counts {
    fn make(
        &self,
        description: usize,
        _make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        Err(format!("no description {description}"))
    }

    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        let entry = (program == 0 || program == SAME_ENTRY)
            .then(|| self.0.clone())
            .ok_or_else(|| format!("no compute program {program}"))?;
        Ok(ComputeLowering {
            code_bytes: std::mem::size_of_val(entry.program.as_slice()),
            lower: Box::new(move || Ok(entry)),
        })
    }
}

/// [`COUNTS`]'s entry, its launch map naming root table 0 at
/// [`COUNT_TABLE_SGPR`].
fn counts() -> Counts {
    counts_of(COUNTS, &lower_compute(COUNTS, STEP_LIMIT), GROUP_THREADS)
}

/// `s_branch` over the number of dwords in its low half.
const BRANCH: u32 = 0xbf82_0000;
/// `s_nop 0`: what the dwords a branch passes over hold.
const NOP: u32 = 0xbf80_0000;

/// [`COUNTS`] after a branch over [`STATIC_SHAPE_BYTES`] / 8 dwords that
/// never run, its cases sharing functions: its shape tables are past the
/// static bound, rows and arguments, so its entry reads them from
/// buffers (§12.4 step 36). It counts as [`counts`] does.
fn far_counts() -> Counts {
    let skipped = STATIC_SHAPE_BYTES / 8;
    let program: Vec<u32> = std::iter::once(BRANCH | skipped as u32)
        .chain(std::iter::repeat(NOP).take(skipped))
        .chain(COUNTS.iter().copied())
        .collect();
    let lowered = lower_compute_shared(&program, STEP_LIMIT);
    let (image, rows) = lowered.shape_image();
    assert!(
        image.len() > 2 * rows && rows > skipped,
        "rows and arguments in buffers"
    );
    counts_of(&program, &lowered, GROUP_THREADS)
}

/// The entry of `lowered`, `program` lowered, for groups of the form
/// `group`, its launch map naming root table 0 at [`COUNT_TABLE_SGPR`].
fn counts_of(program: &[u32], lowered: &Lowered, group: impl Into<GroupForm>) -> Counts {
    let group = group.into();
    Counts(ComputeProgram {
        hlsl: lowered.compute_waves(group).unwrap(),
        launch: StageMap {
            user_sgprs: COUNT_USER_SGPRS,
            sources: vec![Source {
                first: COUNT_TABLE_SGPR,
                kind: SourceKind::Table { parameter: 0 },
            }],
        },
        table_slots: Vec::new(),
        images: lowered.images().to_vec(),
        program: program.to_vec(),
        wave_dwords: lowered.layout.wave_dwords(),
        waves_a_group: group.waves(),
        stop_names: draw_stop_names(lowered.stops()),
        not_given_stops: not_given_stop_slots(lowered.stops()),
        shape_image: lowered.shape_image().0.to_vec(),
        shape_rows: lowered.shape_image().1,
        group,
        step_limit: STEP_LIMIT,
        dumped: false,
        assumes: Default::default(),
    })
}

/// What this proves: made aside, a compute program's dispatches are
/// refused as compiling until its job is done; then its pipeline is
/// waited for by the dispatch that finds it, and found by the next. A
/// second program with the same entry gets the same pipeline state
/// (docs/shader-draw-form.md §12.4 step 76). On WARP.
#[test]
fn compute_pipelines_compiled_aside_refuse_dispatches_until_done() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let mut computes = DrawPipelines::new(gpu.device().clone());
    computes.compile_aside();
    let program = counts();
    let compiling = Err(Unresolved::PipelineCompiling);
    assert_eq!(computes.compute(0, &program).map(|_| ()), compiling);
    // Asked for while program 0's entry compiles: a job of its own, whose
    // program is given that one's state.
    let twin = computes.compute(SAME_ENTRY, &program).map(|_| ());
    assert_eq!(twin, compiling);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let mut made_when_done = |n| loop {
        match computes.compute(n, &program) {
            Err(Unresolved::PipelineCompiling) if std::time::Instant::now() < until => {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            made => break made,
        }
    };
    // Asked for first, so its dispatches find program 0's still being made.
    let made = made_when_done(SAME_ENTRY);
    let Ok((same, _)) = made else {
        panic!("compute program {SAME_ENTRY} not made: {:?}", made.err());
    };
    assert!(same.waited, "made by the call that found it");
    let made = made_when_done(0);
    let Ok((first, _)) = made else {
        panic!("compute program 0 not made: {:?}", made.err());
    };
    assert!(first.waited);
    assert_eq!(same.state, first.state, "one state a text");
    let Ok((again, _)) = computes.compute(0, &program) else {
        panic!("compute program 0 not found");
    };
    assert!(!again.waited);
    assert_eq!(again.state, first.state);
    assert_eq!(
        computes.compute(1, &program).err(),
        Some(Unresolved::PipelineNotMade),
        "no entry"
    );
}

/// What this proves: an urgent mark before any dispatch starts a compute
/// program's entry compiling aside and flags it (§12.4 step 39); a mark
/// of a program with no entry, or of one whose pipeline is made, flags
/// nothing. That a flagged entry is taken first is shown by the unit
/// tests. On WARP.
#[test]
fn an_urgent_mark_starts_a_compute_entry_and_flags_it() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let mut computes = DrawPipelines::new(gpu.device().clone());
    computes.compile_aside();
    let program = counts();
    let none = HashSet::new();
    let flagged_and_started = |computes: &DrawPipelines| {
        let counts = computes.counts(&none, &none);
        (counts.flagged, counts.started_by_mark)
    };
    computes.urgent_compute(0, Tier::Urgent, &program);
    assert_eq!(
        flagged_and_started(&computes),
        (1, 1),
        "started and flagged"
    );
    computes.urgent_compute(1, Tier::Urgent, &program);
    assert_eq!(flagged_and_started(&computes), (1, 1), "no entry");
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let made = loop {
        match computes.compute(0, &program) {
            Err(Unresolved::PipelineCompiling) if std::time::Instant::now() < until => {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            made => break made,
        }
    };
    assert!(made.is_ok(), "compute program 0 not made: {:?}", made.err());
    computes.urgent_compute(0, Tier::Urgent, &program);
    assert_eq!(flagged_and_started(&computes), (1, 1), "made already");
}

/// What this proves (§12.4 step 51): a mesh pipeline raised to
/// `MeshRefused` while it compiles aside is counted wanted and waiting
/// once, however often it is raised; once a draw of it finds it made it
/// is counted made with its wait, and no longer waiting; a raise after
/// that counts nothing. With the tiers off, as `DrawPipelines::new` leaves
/// them (`ANACONDA_MESH_TIERS` unset), the entries are stored as urgent and
/// the wanted counters count the same. A raise
/// to `Urgent` alone counts nothing wanted. On WARP.
#[test]
fn a_mesh_pipeline_raised_while_it_compiles_is_counted_wanted_until_made() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let none = HashSet::new();
    for tiers_on in [true, false] {
        // Fresh texts each pass: a host cache releases the texts it
        // compiled, and a second cache cannot compile released ones.
        let described = mesh_described();
        let mut draws = DrawPipelines::new(gpu.device().clone());
        draws.compile_aside();
        if tiers_on {
            draws.mesh_tiers();
        }
        let wanted = |draws: &DrawPipelines| {
            let counts = draws.counts(&none, &none);
            (
                counts.wanted,
                counts.wanted_made.count,
                counts.wanted_waiting,
            )
        };
        draws.urgent_described(MESH, Tier::Urgent, &described);
        assert_eq!(wanted(&draws), (0, 0, 0), "urgent alone is not wanted");
        draws.urgent_described(MESH, Tier::MeshRefused, &described);
        draws.urgent_described(MESH, Tier::MeshRefused, &described);
        assert_eq!(wanted(&draws), (1, 0, 1), "wanted once, waiting");
        let made = described_when_done(&mut draws, MESH, &described);
        assert!(made.is_ok(), "mesh pipeline not made: {:?}", made.err());
        assert_eq!(wanted(&draws), (1, 1, 0), "made, no longer waiting");
        draws.urgent_described(MESH, Tier::MeshRefused, &described);
        assert_eq!(wanted(&draws), (1, 1, 0), "made already");
    }
}

/// What this proves (§12.4 step 59): a wanted mesh pipeline whose
/// entries' jobs are over is made by `finish_wanted`, with no draw asking
/// for it, and counted made; a draw then finds it made without waiting.
/// While its jobs run, a call finishes nothing or finds it not ready. On
/// WARP.
#[test]
fn a_wanted_mesh_pipeline_is_finished_with_no_draw_asking() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let described = mesh_described();
    let none = HashSet::new();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    draws.compile_aside();
    assert_eq!(draws.finish_wanted(&described), None, "nothing wanted");
    draws.urgent_described(MESH, Tier::MeshRefused, &described);
    let made = |draws: &DrawPipelines| draws.counts(&none, &none).wanted_made.count;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while made(&draws) == 0 && std::time::Instant::now() < until {
        // Finishes only MESH, and only once its jobs are over.
        let finished = draws.finish_wanted(&described);
        assert!(matches!(finished, None | Some(MESH)), "{finished:?}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(made(&draws), 1, "made with no draw asking");
    assert_eq!(draws.counts(&none, &none).wanted_waiting, 0);
    assert_eq!(draws.finish_wanted(&described), None, "no longer wanted");
    let found = draws.described(MESH, &described);
    let Ok(pipeline) = found else {
        panic!("mesh pipeline not found: {:?}", found.err());
    };
    assert!(!pipeline.waited, "made before the draw");
}

/// What this proves (§12.4 steps 55 and 105): with its vertex and pixel
/// entries compiled already, a mesh description is refused as compiling
/// while its waves' job runs, then while its graphics state's does, and is
/// made with its waves' compute state by the draw that finds that job over:
/// neither create is on the calling thread, and both graphics states are
/// counted as made. A raise to `MeshRefused` reaches the waves' job's mark:
/// with the other entries done, only that mark can flag the description. On
/// WARP.
#[test]
fn a_mesh_pipeline_is_refused_while_its_waves_are_made_aside() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let described = mesh_described();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    draws.compile_aside();
    let none = HashSet::new();
    let calling = |draws: &DrawPipelines| draws.counts(&none, &none).calling_creates.count;
    // The same entries with no waves, made in line: only the waves are left.
    let made = draws.make(&DrawPipeline {
        mesh: None,
        ..mesh_pipeline()
    });
    assert!(made.is_ok(), "no waves pipeline not made: {:?}", made.err());
    assert_eq!(calling(&draws), 1, "its graphics state");
    draws.mesh_tiers();
    // Starts the waves' job; its mark is looked up before any draw takes
    // the job's answer.
    draws.urgent_described(MESH, Tier::MeshRefused, &described);
    let counts = draws.counts(&none, &none);
    assert_eq!(
        (counts.flagged, counts.started_by_mark),
        (1, 1),
        "the waves' mark raised"
    );
    assert_eq!(
        draws.described(MESH, &described).map(|_| ()),
        Err(Unresolved::PipelineCompiling),
        "the waves' job runs"
    );
    let made = described_when_done(&mut draws, MESH, &described);
    let Ok(pipeline) = made else {
        panic!("mesh pipeline not made: {:?}", made.err());
    };
    assert!(pipeline.waves.is_some(), "made with its waves");
    let counts = draws.counts(&none, &none);
    assert_eq!(counts.calling_creates.count, 1, "both on a worker");
    assert_eq!(counts.draw_driver.count, 2, "its graphics state made");
}

/// What this proves (§12.4 step 105): two mesh descriptions of one key,
/// asked for in turn as a frame's dispatches do, wait for one graphics
/// state on a compile worker and are both given it. A third of the same
/// entries without a pixel one, which draws depth only, is made by its
/// first draw, on the calling thread. On WARP.
#[test]
fn mesh_descriptions_of_one_key_share_one_state_made_aside() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let depth_only = DrawPipeline {
        pixel: None,
        targets: &[],
        ..mesh_pipeline()
    };
    // Each with texts of its own, as the title's descriptions have.
    let described = Listed {
        pipelines: vec![mesh_pipeline(), mesh_pipeline(), depth_only],
        asked: AtomicUsize::new(0),
    };
    let none = HashSet::new();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    draws.compile_aside();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let made = loop {
        let both = [0, 1].map(|description| draws.described(description, &described));
        let waits = |made: &Result<_, _>| matches!(made, Err(Unresolved::PipelineCompiling));
        if !both.iter().any(waits) || std::time::Instant::now() >= until {
            break both;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let [Ok(first), Ok(second)] = made else {
        panic!("not both made: {:?}", made.map(|made| made.err()));
    };
    assert_eq!(first.state, second.state, "one state a key");
    let counts = draws.counts(&none, &none);
    assert_eq!(
        (counts.draw_driver.count, counts.calling_creates.count),
        (1, 0),
        "made once, and on a worker"
    );
    let made = draws.described(2, &described);
    assert!(made.is_ok(), "depth only not made: {:?}", made.err());
    assert_eq!(draws.counts(&none, &none).calling_creates.count, 1);
}

/// What this proves (§12.4 step 105): a graphics state the worker cannot
/// make, here one of more targets than D3D12 has, comes back as its
/// description's refusal, logged and counted once and not asked for again;
/// another description of its key is given the same refusal at its first
/// draw, with no second job. On WARP.
#[test]
fn a_mesh_state_refused_on_a_worker_refuses_every_description_of_its_key() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let too_many = || DrawPipeline {
        targets: &[FLOAT4; 9],
        ..mesh_pipeline()
    };
    let described = Listed {
        pipelines: vec![too_many(), too_many()],
        asked: AtomicUsize::new(0),
    };
    let none = HashSet::new();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    draws.compile_aside();
    let not_made = Some(Unresolved::PipelineNotMade);
    let refused = described_when_done(&mut draws, 0, &described);
    assert_eq!(refused.err(), not_made);
    assert_eq!(draws.described(0, &described).err(), not_made);
    assert_eq!(described.asked.load(Ordering::Relaxed), 1, "asked for once");
    let counts = draws.counts(&none, &none);
    assert_eq!((counts.not_made, counts.calling_creates.count), (1, 0));
    assert_eq!(draws.described(1, &described).err(), not_made);
}

/// A list that binds compute program 0, with root table 0 at `table`
/// when given, and dispatches `groups`.
fn count_list(table: Option<u64>, groups: [u32; 3]) -> Recording {
    dispatch_list(0, table, groups)
}

/// [`count_list`] of compute program `program`.
fn dispatch_list(program: usize, table: Option<u64>, groups: [u32; 3]) -> Recording {
    let mut r = Recording::new();
    r.push(Command::ComputePipeline(recorded::ComputePipeline {
        program,
        form: recorded::ComputeForm::Waves,
        writes: anaconda_memory::list::ProgramWrites::Unknown,
        view_heap: false,
    }));
    r.push(Command::ComputeRootSignature(1));
    if let Some(handle) = table {
        r.push(Command::ComputeRootTable { index: 0, handle });
    }
    let [x, y, z] = groups;
    r.push(Command::Dispatch { x, y, z });
    r
}

/// What this proves (compute replay plan C4): a dispatch replayed through
/// the resolver runs its compute entry in passes over the title region
/// its root table lies in, written in place through a UAV: the count its
/// lanes add lands in the title's bytes, and no other dword changes. It is
/// counted made (each made dispatch counts `Hatch::ComputeLaunchAssumed`),
/// with what its entry is said to assume, and no stop reached. One of more
/// groups than are made for one, one with no table bound for the root table
/// its launch map names, and one whose table lies in no title region, are
/// refused by name and write nothing.
#[test]
fn a_dispatch_through_the_resolver_writes_its_count_into_the_title_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let mut program = counts();
    program.0.assumes.depth_assumed = true;
    program.0.assumes.lds_assumed = true;
    let title = Title::of(&gpu, program, BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        dwords[COUNT_AT / 4] = 0;
    });
    // SAFETY: the allocation lives as long as `title`; the replayer has
    // waited for its list before `execute` returns.
    let dwords =
        || unsafe { std::slice::from_raw_parts(title.host.cast::<u32>(), HOST_BYTES / 4).to_vec() };
    let handle = title.host as u64 + COUNT_AT as u64;
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute(&count_list(Some(handle), [COUNT_GROUPS, 1, 1]));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            dispatches_depth_assumed: 1,
            dispatches_lds_assumed: 1,
            ..Executed::default()
        }
    );
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 1,
        "one host list: no draw read the region first"
    );
    let mut expected = vec![UNTOUCHED; HOST_BYTES / 4];
    expected[COUNT_AT / 4] = COUNT_GROUPS * GROUP_LANES;
    assert!(dwords() == expected, "only the count is written, and whole");

    let refused = |list: Recording, why: Unresolved| {
        let executed = title.execute(&list);
        assert_eq!(executed.dispatches_made, 0, "{why:?}: {executed:?}");
        assert_eq!(executed.dispatches_refused.of(why), 1, "{executed:?}");
    };
    refused(
        count_list(Some(handle), [DISPATCH_GROUPS_MAX; 3]),
        Unresolved::ComputeGroups,
    );
    // The launch SGPRs are filled before the region is looked for.
    refused(count_list(None, [1, 1, 1]), Unresolved::RootTable);
    refused(count_list(Some(UNTRACKED), [1, 1, 1]), Unresolved::Memory);
    assert!(dwords() == expected, "a refused dispatch writes nothing");
}

/// What this proves (§12.4 step 82): a dispatch of groups in x, y and z
/// made through the resolver runs every group once, over more than one
/// pass, each given its numbers in y and z: each adds its count at a dword
/// of its y and z. On WARP.
#[test]
fn a_dispatch_in_y_and_z_through_the_resolver_gives_each_group_its_numbers() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const GROUPS_Y: u32 = 3;
    const GROUPS_Z: u32 = 2;
    // As COUNTS, its address moved 4 bytes a group in y and 16 one in z,
    // whose numbers come after the one in x.
    let (group_y, group_z) = (COUNT_USER_SGPRS as u32 + 1, COUNT_USER_SGPRS as u32 + 2);
    let (head, adds) = COUNTS.split_at(7);
    let program = [
        head,
        &lshl_add(1, group_y, 2, 1),
        &lshl_add(1, group_z, 4, 1),
        adds,
    ]
    .concat();
    let form = GroupForm {
        group_numbers: [true; 3],
        ..GROUP_THREADS.into()
    };
    let counts = counts_of(&program, &lower_compute(&program, STEP_LIMIT), form);
    let at = |y, z| (COUNT_AT / 4) + (y + 4 * z) as usize;
    let places = || (0..GROUPS_Z).flat_map(|z| (0..GROUPS_Y).map(move |y| (y, z)));
    let title = Title::of(&gpu, counts, BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        for (y, z) in places() {
            dwords[at(y, z)] = 0;
        }
    });
    let handle = title.host as u64 + COUNT_AT as u64;
    let executed = title.execute(&count_list(
        Some(handle),
        [COUNT_GROUPS, GROUPS_Y, GROUPS_Z],
    ));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    let mut expected = vec![UNTOUCHED; HOST_BYTES / 4];
    for (y, z) in places() {
        expected[at(y, z)] = COUNT_GROUPS * GROUP_LANES;
    }
    // SAFETY: as in the one-dimension dispatch's test.
    let dwords = unsafe { std::slice::from_raw_parts(title.host.cast::<u32>(), HOST_BYTES / 4) };
    assert!(dwords == expected, "each group counted once, at its place");
}

/// What this proves (§12.4 step 35): a dispatch of a program that waits
/// at a barrier, in groups of two waves, made through the resolver, whose
/// `waves` buffer holds two states a group: every thread of every group
/// adds its 1, and it is counted made, with no pass skipped. On WARP.
#[test]
fn a_two_wave_group_dispatch_through_the_resolver_counts_every_thread() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // s_barrier first: the group's waves meet there, then each counts.
    let program = [&[0xbf8a_0000], COUNTS].concat();
    let threads = 2 * GROUP_THREADS;
    let title = Title::of(
        &gpu,
        counts_of(&program, &lower_compute(&program, STEP_LIMIT), threads),
        BTreeSet::new(),
        |dwords| {
            dwords.fill(UNTOUCHED);
            dwords[COUNT_AT / 4] = 0;
        },
    );
    // SAFETY: as in the one-wave dispatch's test.
    let dwords =
        || unsafe { std::slice::from_raw_parts(title.host.cast::<u32>(), HOST_BYTES / 4).to_vec() };
    let handle = title.host as u64 + COUNT_AT as u64;
    let executed = title.execute(&count_list(Some(handle), [COUNT_GROUPS, 1, 1]));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    let mut expected = vec![UNTOUCHED; HOST_BYTES / 4];
    expected[COUNT_AT / 4] = COUNT_GROUPS * threads as u32;
    assert!(dwords() == expected, "every thread counted once");
}

/// What this proves (§12.4 step 36): a program whose entry reads its
/// shape tables from buffers, handed over through the descriptions, is
/// made and dispatched through the resolver, its tables bound by the
/// recorder, and counts in the title region as [`COUNTS`] does.
#[test]
fn a_dispatch_of_an_entry_with_tables_in_buffers_writes_its_count() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // Its tables in buffers compile only by DXC.
    let _dxc = require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    let title = Title::of(&gpu, far_counts(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        dwords[COUNT_AT / 4] = 0;
    });
    let handle = title.host as u64 + COUNT_AT as u64;
    let executed = title.execute(&count_list(Some(handle), [COUNT_GROUPS, 1, 1]));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    // SAFETY: the allocation lives as long as `title`; the replayer has
    // waited for its list before `execute` returns.
    let dwords =
        unsafe { std::slice::from_raw_parts(title.host.cast::<u32>(), HOST_BYTES / 4).to_vec() };
    let mut expected = vec![UNTOUCHED; HOST_BYTES / 4];
    expected[COUNT_AT / 4] = COUNT_GROUPS * GROUP_LANES;
    assert!(dwords == expected, "only the count is written, and whole");
}

/// [`COUNTS`] with its launch naming the view heap's base at
/// [`COUNT_TABLE_SGPR`], and root table 0 the SGPR before, which it does
/// not read: the table only places the first region (§12.4 step 21).
fn heap_counts() -> Counts {
    let Counts(mut program) = counts();
    program.launch.sources = vec![
        Source {
            first: COUNT_TABLE_SGPR - 1,
            kind: SourceKind::Table { parameter: 0 },
        },
        Source {
            first: COUNT_TABLE_SGPR,
            kind: SourceKind::ViewHeap,
        },
    ];
    Counts(program)
}

/// A list that binds compute program 0, whose launch names the view heap,
/// with root table 0 at `table` and the CBV/SRV/UAV heap `view_heap`
/// bound when given, and dispatches one group.
fn heap_count_list(table: u64, view_heap: Option<ViewHeap>) -> Recording {
    let mut r = Recording::new();
    r.push(Command::DescriptorHeaps {
        ids: [Some(1), None],
        view_heap,
    });
    r.push(Command::ComputePipeline(recorded::ComputePipeline {
        program: 0,
        form: recorded::ComputeForm::Waves,
        writes: anaconda_memory::list::ProgramWrites::Unknown,
        view_heap: true,
    }));
    r.push(Command::ComputeRootSignature(1));
    r.push(Command::ComputeRootTable {
        index: 0,
        handle: table,
    });
    r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    r
}

/// What this proves (§12.4 step 21): a dispatch whose launch names the
/// view heap's base is launched with the bound heap's low half in that
/// SGPR, so the wave reads and writes at the heap's start in the title
/// region: the count lands there and nowhere else, counted made. With no
/// view heap bound it is refused as `ViewHeapUnbound` and writes nothing.
#[test]
fn a_view_heap_dispatch_is_launched_with_the_bound_heaps_start() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::of(&gpu, heap_counts(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        dwords[COUNT_AT / 4] = 0;
    });
    // The table places the region; the heap lies in it, apart, so it is
    // given no region of its own.
    let table = title.host as u64;
    let heap = ViewHeap {
        start: title.host as u64 + COUNT_AT as u64,
        bytes: DESCRIPTOR_BYTES as u64,
    };
    let executed = title.execute(&heap_count_list(table, Some(heap)));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    let mut expected = vec![UNTOUCHED; HOST_BYTES / 4];
    expected[COUNT_AT / 4] = GROUP_LANES;
    assert!(
        dwords_at(title.host as u64, HOST_BYTES) == expected,
        "only the dword at the heap's start is written"
    );
    let executed = title.execute(&heap_count_list(table, None));
    assert_eq!(executed.dispatches_made, 0, "{executed:?}");
    assert_eq!(
        executed.dispatches_refused.of(Unresolved::ViewHeapUnbound),
        1,
        "{executed:?}"
    );
    assert!(dwords_at(title.host as u64, HOST_BYTES) == expected);
}

/// The draw descriptions of [`described`] and the compute program of
/// [`counts`].
struct DrawsAndCounts<C>(Listed<'static>, C);

impl<C: Descriptions> Descriptions for DrawsAndCounts<C> {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        self.0.make(description, make)
    }

    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        self.1.compute(program)
    }
}

/// The waits inside `title`'s executes for their own earlier lists.
fn waits_inside(title: &Title) -> u64 {
    let counters = title.heaps().counters().unwrap();
    counters.gpu_waits.unwrap().of(WaitCaller::Inside).count
}

/// What this proves (compute replay plan C4): a dispatch that writes the
/// title region a draw earlier in the same execute read is recorded in a
/// host list of its own, submitted after the draw's, so the buffer is in
/// the common state its transition names rather than the read state the
/// draw promoted it to. Both are made, and the count lands in the
/// title's bytes as when the dispatch runs alone.
#[test]
fn a_dispatch_after_a_draw_that_read_its_region_starts_a_new_host_list() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let described = DrawsAndCounts(described(), counts());
    let title = Title::of(&gpu, described, [DRAWS].into(), |dwords| {
        dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
        dwords[COUNT_AT / 4] = 0;
    });
    let draw = list(DRAWS, 0, title.address, 3, true);
    let dispatch = count_list(
        Some(title.host as u64 + COUNT_AT as u64),
        [COUNT_GROUPS, 1, 1],
    );
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&[&draw, &dispatch]);
    assert_eq!(
        executed,
        Executed {
            draws_made: 1,
            draws_waited: 1,
            clears_made: 1,
            draws_approximate: 1,
            draws_placeholder: 1,
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 2,
        "the draw's list, then the dispatch's"
    );
    assert_eq!(waits_inside(&title), 1);
    // SAFETY: the allocation lives as long as `title`; the replayer has
    // waited for its lists before `execute_all` returns.
    let count = unsafe { *title.host.cast::<u32>().add(COUNT_AT / 4) };
    assert_eq!(count, COUNT_GROUPS * GROUP_LANES);
}

/// Where the image tests' T#s lie in the allocation, [`TEXTURE_A`]'s and
/// then [`TEXTURE_B`]'s, past a table's first [`IMAGES_IN_TABLE`] bytes;
/// the vertex shape's scene is before the table.
const IMAGE_SCENE_AT: usize = 0x8000;
const IMAGE_TABLE_AT: usize = IMAGE_SCENE_AT + 0x100;
const IMAGES_IN_TABLE: usize = 0x20;
/// Bytes of a T#.
const T_BYTES: usize = 32;
/// The title's resource objects of the two textures, and their addresses.
const TEXTURE_A: (u64, u64) = (0x7200, 0x4_0000_0000);
const TEXTURE_B: (u64, u64) = (0x7300, 0x5_0000_0000);
/// A resource the title lays over [`TEXTURE_A`]'s memory later.
const TEXTURE_OVER_A: (u64, u64) = (0x7400, TEXTURE_A.1);

/// The inline constant 0.0, which a texel nothing wrote holds.
const ZERO: u32 = 0x80;
/// The inline constants 1.0 and 4.0: what each holds first at texel (3, 4),
/// which thread 35 stores, of a group's second wave in waves of 32 lanes.
const FIRST_IN_A: u32 = 0xf2;
const FIRST_IN_B: u32 = 0xf6;

/// A compute program that stores to both textures, synthetic encodings:
/// thread `t` of a group, its number in v0, leaves (1, x, y, 0.5) in A and
/// (y, x, 4, 2) in B at x = `t % 8`, y = `t / 8`. The table's low half is
/// in s8.
#[rustfmt::skip]
const IMAGE_STORES: &[u32] = &[
    0xbe89_0380, // s_mov_b32 s9, 0
    0xf40c_0a04, 0xfa00_0020, // s_load_dwordx8 s[40:47], s[8:9], 0x20
    0xf40c_0c04, 0xfa00_0040, // s_load_dwordx8 s[48:55], s[8:9], 0x40
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x3602_0087, // v_and_b32_e32 v1, 7, v0
    0x2c04_0083, // v_lshrrev_b32_e32 v2, 3, v0
    0x7e08_02f2, // v_mov_b32_e32 v4, 1.0
    0x7e0a_0d01, // v_cvt_f32_u32_e32 v5, v1
    0x7e0c_0d02, // v_cvt_f32_u32_e32 v6, v2
    0x7e0e_02f0, // v_mov_b32_e32 v7, 0.5
    0xf020_1f08, 0x000a_0401, // image_store v[4:7], v[1:2], s[40:47] dmask:0xf unorm
    0x7e10_0306, // v_mov_b32_e32 v8, v6
    0x7e12_0305, // v_mov_b32_e32 v9, v5
    0x7e14_02f6, // v_mov_b32_e32 v10, 4.0
    0x7e16_02f4, // v_mov_b32_e32 v11, 2.0
    0xf020_1f08, 0x000c_0801, // image_store v[8:11], v[1:2], s[48:55] dmask:0xf unorm
    0xbf81_0000, // s_endpgm
];

/// `program` run only when a texture holds what [`IMAGE_STORES`] leaves in
/// it: it ends where the first channel of texel (3, 4) is not `value`, an
/// inline constant. The T# is at byte `offset` from the address in
/// s[`pair`:`pair` + 1].
#[rustfmt::skip]
fn once_stored(pair: u32, offset: usize, value: u32, program: &[u32]) -> Vec<u32> {
    let mut gated = vec![
        0xf40c_0a00 | (pair / 2), 0xfa00_0000 | offset as u32, // s_load_dwordx8 s[40:47]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e50_0283, // v_mov_b32_e32 v40, 3
        0x7e52_0284, // v_mov_b32_e32 v41, 4
        0xf000_1f08, 0x000a_2a28, // image_load v[42:45], v[40:41], s[40:47] dmask:0xf unorm
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0x7c1a_5400 | value, // v_cmp_neq_f32_e32 vcc, value, v42
        0xbf86_0001, // s_cbranch_vccz 1
        0xbf81_0000, // s_endpgm
    ];
    gated.extend(program);
    gated
}

/// A pixel program that draws A's second and third channels and B's third
/// and fourth at texel (3, 4), the T#s at byte `offset` from the address in
/// s[8:9], exported as the pixel shape does; synthetic encodings.
#[rustfmt::skip]
const fn image_pixel(offset: usize) -> [u32; 17] {
    [
        0xf40c_0a04, 0xfa00_0000 | offset as u32, // s_load_dwordx8 s[40:47], s[8:9]
        0xf40c_0c04, 0xfa00_0020 + offset as u32, // s_load_dwordx8 s[48:55], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e50_0283, // v_mov_b32_e32 v40, 3
        0x7e52_0284, // v_mov_b32_e32 v41, 4
        0xf000_1f08, 0x000a_0028, // image_load v[0:3], v[40:41], s[40:47] dmask:0xf unorm
        0xf000_1f08, 0x000c_0428, // image_load v[4:7], v[40:41], s[48:55] dmask:0xf unorm
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0x5e10_0501, // v_cvt_pkrtz_f16_f32_e32 v8, v1, v2
        0x5e12_0f06, // v_cvt_pkrtz_f16_f32_e32 v9, v6, v7
        0xf800_1c0f, 0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
        0xbf81_0000, // s_endpgm
    ]
}
/// What it draws after [`IMAGE_STORES`].
const IMAGE_COLOUR: [f32; CHANNELS] = [3.0, 4.0, 4.0, 2.0];

/// The root parameter of a table in a region of its own, past a mesh draw's
/// first two.
const APART: u32 = 2;

/// A mesh pipeline of pixel program `pixel`, its waves run only when the
/// image whose T# is first in table [`APART`] holds `value`
/// ([`once_stored`]).
fn mesh_pipeline_apart(value: u32, pixel: &[u32]) -> DrawPipeline<'static> {
    let mut mesh = vec![0xbe87_0380]; // s_mov_b32 s7, 0
    mesh.extend(once_stored(6, 0, value, MESH_GROUP));
    let view = SourceKind::View { parameter: 0 };
    let table = |parameter| SourceKind::Table { parameter };
    let sources = [
        (0, view),
        (PAIR_FIRST, view),
        (4, table(1)),
        (6, table(APART as u8)),
    ]
    .map(|(first, kind)| Source { first, kind });
    let ps = lower_lane(pixel, STEP_LIMIT);
    mesh_pipeline_of(&mesh, &ps, sources.into(), [&[(APART as u8, 0)], &[]])
}

/// A list of `title`'s mesh draw of [`mesh_pipeline_apart`], its table 1 at
/// `table` and table [`APART`] the first bytes of `apart`.
fn mesh_list_apart(title: &Title, table: u64, apart: &Allocation) -> Recording {
    let tables = [(1, table), (APART, apart.address())];
    let groups = Command::DispatchMesh {
        x: FIRST_GROUP + GROUPS,
        y: 1,
        z: 1,
    };
    mesh_list_of(title.host as u64, &tables, groups)
}

/// Compute programs by number.
struct Programs(Vec<Counts>);

impl Descriptions for Programs {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        self.0[0].make(description, make)
    }

    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        self.0[program].compute(0)
    }
}

/// Writes 0 over every level and slice of `texture`, in the state `held` and
/// left in it. Direct3D promises no content to a texture nothing wrote: WARP
/// has given one the texels of a texture released before it.
fn zero(gpu: &GpuContext, texture: &ID3D12Resource, held: D3D12_RESOURCE_STATES) {
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    let parts = usize::from(desc.MipLevels) * layers(&desc);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts];
    let mut bytes = 0u64;
    // SAFETY: out pointers to locals, with a footprint for each subresource.
    unsafe {
        gpu.device().GetCopyableFootprints(
            &desc,
            0,
            parts as u32,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            Some(&mut bytes),
        );
    }
    let zeros = uploaded(gpu.device(), &vec![0; bytes as usize / 4]);
    // SAFETY: both outlive the call, which waits for the list.
    run_once(gpu, |list| unsafe {
        list.ResourceBarrier(&[transition(texture, held, D3D12_RESOURCE_STATE_COPY_DEST)]);
        for (part, &rows) in (0..).zip(&rows) {
            copy_level(list, (&zeros, rows), (texture, part));
        }
        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, held)]);
    })
    .unwrap();
}

/// What this proves (docs/shader-draw-form.md §12.4 step 87): a dispatch
/// that stores to two textures, one at its second mip level, each through
/// the T# the title's view wrote, leaves in both what the vertex, pixel and
/// mesh entries of later draws and the entry of a later dispatch read, each
/// through its own table, the mesh entry's and one pixel entry's in a
/// region past the first two (steps 86 and 93), on each host list of an
/// execute. Before it, a dispatch that
/// reads one reads 0, counted as a placeholder, and makes no texture for
/// it. On WARP.
#[test]
fn a_dispatch_writes_textures_that_later_draws_and_dispatches_read() {
    dispatches_write_textures_that_later_work_reads(Wave::Wave64);
}

/// What this proves (docs/shader-draw-form.md §12.4 step 88): the same when
/// the dispatches run as waves of 32 lanes, two a group, both of which
/// store and read.
#[test]
fn a_dispatch_of_waves_of_32_lanes_writes_textures_that_later_work_reads() {
    dispatches_write_textures_that_later_work_reads(Wave::Wave32);
}

/// The two tests above, their dispatches run as waves of size `wave`.
fn dispatches_write_textures_that_later_work_reads(wave: Wave) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const DRAW: usize = 1;
    const FROM_APART: usize = 2;
    const PIXEL_FROM_APART: usize = 3;
    const MESH_IMAGES: usize = IMAGE_TABLE_AT + IMAGES_IN_TABLE;
    const DRAW_IMAGES: usize = MESH_IMAGES - IMAGE_SCENE_AT;
    let gated = once_stored(
        PAIR_FIRST.into(),
        DRAW_IMAGES,
        FIRST_IN_A,
        VERTEX_FROM_SGPRS,
    );
    let mut from_apart = vec![0xbe81_0380]; // s_mov_b32 s1, 0
    from_apart.extend(once_stored(0, 0, ZERO, VERTEX_FROM_SGPRS));
    let mut with_table = sgpr_launch();
    let table = SourceKind::Table {
        parameter: APART as u8,
    };
    with_table.sources.insert(
        0,
        Source {
            first: 0,
            kind: table,
        },
    );
    // The pixel's T#s in the later of two tables, past its first two
    // regions (step 93), beside a vertex entry given those two alone.
    let mut pixel_from_apart = vec![
        0xbe88_0300, // s_mov_b32 s8, s0
        0xbe89_0380, // s_mov_b32 s9, 0
    ];
    pixel_from_apart.extend(image_pixel(0));
    let mut with_tables = with_table.clone();
    with_tables.sources.insert(
        1,
        Source {
            first: 2,
            kind: SourceKind::Table { parameter: 1 },
        },
    );
    let described = Listed {
        pipelines: vec![
            mesh_pipeline_apart(FIRST_IN_A, &image_pixel(MESH_IMAGES)),
            pipeline_with(
                &lower_lane(&gated, STEP_LIMIT),
                &lower_lane(&image_pixel(DRAW_IMAGES), STEP_LIMIT),
            ),
            DrawPipeline {
                launch: Ok(Box::leak(Box::new(with_table))),
                ..pipeline_of(&lower_lane(&from_apart, STEP_LIMIT))
            },
            DrawPipeline {
                launch: Ok(Box::leak(Box::new(with_tables))),
                table_slots: [&[], &[(APART as u8, 0), (APART as u8, 1)]],
                ..pipeline_with(
                    &lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT),
                    &lower_lane_with(&pixel_from_apart, STEP_LIMIT, WIDE_LANE),
                )
            },
        ],
        asked: AtomicUsize::new(0),
    };
    let named = described.pipelines.iter().map(|p| p.images.map(<[_]>::len));
    assert_eq!(named.collect::<Vec<_>>(), [[1, 2], [1, 2], [1, 0], [0, 2]]);
    let mut counts = vec![0xbe89_0380]; // s_mov_b32 s9, 0
    counts.extend(once_stored(
        COUNT_TABLE_SGPR.into(),
        IMAGES_IN_TABLE + T_BYTES,
        FIRST_IN_B,
        COUNTS,
    ));
    let group = GroupForm {
        wave,
        ..GROUP_THREADS.into()
    };
    let programs = [IMAGE_STORES, &counts].map(|program| {
        let lowered = lower_compute_sized(program, wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        counts_of(program, &lowered, group)
    });

    let desc = with_flags(texture_desc(FLOAT4, 1, 2), ALLOW_UNORDERED_ACCESS);
    let textures = [(TEXTURE_A, 0), (TEXTURE_B, 1)];
    let scenes = [mesh::memory(None), scene()];
    // Made first, so freed after the heaps.
    let spare = [0; 3].map(Allocation::of);
    let title = Title::of(
        &gpu,
        DrawsAndCounts(described, Programs(programs.into())),
        [MESH, DRAW, FROM_APART, PIXEL_FROM_APART].into(),
        |dwords| {
            for (scene, at) in scenes.iter().zip([0, IMAGE_SCENE_AT]) {
                dwords[at / 4..][..scene.dwords.len()].copy_from_slice(&scene.dwords);
            }
            let places = dwords[(IMAGE_TABLE_AT + IMAGES_IN_TABLE) / 4..].chunks_exact_mut(8);
            for (place, ((resource, address), mip)) in places.zip(textures) {
                let view = unordered_texture_desc(FLOAT4, mip);
                let view = TextureView::unordered(resource, address, &view, &desc).unwrap();
                place.copy_from_slice(&view.texture.words());
            }
        },
    );
    let viewed = |(resource, address)| {
        title.heaps().texture_viewed(&Viewed {
            resource,
            address,
            desc: desc.clone().try_into().unwrap(),
        });
    };
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    // SAFETY: the allocation lives as long as `title`; the replayer has
    // waited for its list before `execute` returns.
    let count = || unsafe {
        title
            .host
            .cast::<u32>()
            .add(IMAGE_TABLE_AT / 4)
            .read_volatile()
    };
    let counting = dispatch_list(1, Some(table), [1, 1, 1]);
    let scene_at = title.host as u64 + IMAGE_SCENE_AT as u64;
    let drawing = list(DRAW, 0, scene_at, 3, true);
    let apart = clear_of_title(&title, &spare);
    apart.commit(title.heaps());
    let t_sharps = dwords_at(table + IMAGES_IN_TABLE as u64, 2 * T_BYTES);
    // SAFETY: as `count`'s, of an allocation no list has used yet.
    unsafe { std::ptr::copy_nonoverlapping(t_sharps.as_ptr(), apart.0.cast(), t_sharps.len()) };
    let meshes = mesh_list_apart(&title, table, apart);
    // No view says what the T#s name: the lanes stop, nothing is refused.
    for (list, of) in [(&counting, [0, 1]), (&drawing, [1, 0]), (&meshes, [1, 0])] {
        let executed = title.execute(list);
        assert_eq!([executed.draws_made, executed.dispatches_made], of);
        assert!(executed.stops_reached > 0, "{executed:?}");
        assert_eq!(executed.dispatches_placeholder, 0, "it read none");
    }

    let mut storing = dispatch_list(0, Some(table), [1, 1, 1]);
    let layouts = [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE];
    move_images(&mut storing, &[TEXTURE_A, TEXTURE_B], &desc, layouts);
    let mut opening = Recording::new();
    move_images(
        &mut opening,
        &[TEXTURE_A, TEXTURE_B],
        &desc,
        [layouts[1], layouts[0]],
    );

    let before = Executed {
        dispatches_made: 1,
        dispatches_placeholder: 1,
        ..Executed::default()
    };
    viewed(TEXTURE_B);
    assert_eq!(title.execute(&counting), before);
    assert!(title.heaps().host_target(TEXTURE_B.0).is_none());
    // Its lanes stop at the store to A, before the one to B.
    let executed = title.execute(&storing);
    assert_eq!((executed.dispatches_made, executed.stops_reached), (1, 1));
    let held = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    zero(&gpu, &title.heaps().host_target(TEXTURE_B.0).unwrap(), held);
    assert_eq!(title.execute(&counting), before, "B is not written");
    assert_eq!(count(), 0, "it read B as it was");

    viewed(TEXTURE_A);
    let from_apart = |description| {
        let mut r = list(description, 0, scene_at, 0, true);
        for (index, handle) in [(1, table), (APART, apart.address())] {
            r.push(Command::GraphicsRootTable { index, handle });
        }
        r.push(Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        });
        r
    };
    let executed = title.execute(&from_apart(FROM_APART));
    assert_eq!((executed.draws_made, executed.stops_reached), (1, 0));
    // Its programs load their images: no footprint.
    assert_eq!(executed.draws_footprint_assumed, 0);

    title.execute(&opening);
    let executed = title.execute_all(&[&storing, &counting, &drawing]);
    assert_eq!(
        (executed.dispatches_made, executed.dispatches_placeholder),
        (2, 0),
        "{executed:?}"
    );
    assert_eq!((executed.draws_made, executed.stops_reached), (1, 0));
    assert_eq!(count(), GROUP_LANES, "it read what was stored");
    let level_0 = title.heaps().host_target(TEXTURE_B.0).unwrap();
    let level_0 = Readback::of_state::<CHANNELS>(&gpu, &level_0, held);
    assert!(
        level_0.iter().flatten().all(|&dword| dword == 0),
        "only 1 is"
    );
    let drawn = || {
        let target = title.heaps().host_target(RESOURCE).expect("a host target");
        Readback::of(&gpu, &target)
    };
    let colour = IMAGE_COLOUR.map(f32::to_bits);
    let clear = [CLEAR.to_bits(); CHANNELS];
    let corner = [0, 1, 2].map(|n| vertex(&scenes[1], n * VERTEX_BYTES).0);
    assert!(triangle_drawn(&drawn(), SIDE, &corner, colour, clear) > 0);
    let executed = title.execute(&from_apart(PIXEL_FROM_APART));
    assert_eq!((executed.draws_made, executed.stops_reached), (1, 0));
    assert!(triangle_drawn(&drawn(), SIDE, &corner, colour, clear) > 0);

    // Nothing wrote it: the T# still means the texture stored to last.
    viewed(TEXTURE_OVER_A);
    // Two passes, whose launch blocks share one list of images.
    let groups = COMPUTE_GROUPS_PER_PASS + 1;
    let counting = dispatch_list(1, Some(table), [groups, 1, 1]);
    // The mesh draw reads the region the dispatch after it writes, so that
    // one finds its images on a second host list.
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&[&counting, &meshes, &counting]);
    assert_eq!(gpu.queue().timeline().sent(), sent + 2, "two host lists");
    assert_eq!((executed.draws_made, executed.stops_reached), (1, 0));
    assert_eq!(count(), (1 + 2 * groups) * GROUP_LANES);
    let expected: Vec<_> = meshlets(&scenes[0])
        .iter()
        .flat_map(|meshlet| triangles(meshlet.as_ref().unwrap(), &scenes[0]))
        .collect();
    let list: Vec<_> = expected.iter().map(|(c, _)| (&c[..], colour)).collect();
    let inside = triangles_drawn(&drawn(), SIDE, &list, clear);
    assert!(inside.iter().all(|n| *n > 0), "{inside:?}");
}

/// A pixel program that stores (1, 2, 4, 0.5) to A's texel (3, 4) and, when
/// it `counts`, adds 1 to B's, a whole number, then draws [`IMAGE_COLOUR`];
/// the T#s as in [`image_pixel`]. Synthetic encodings.
#[rustfmt::skip]
fn storing_pixel(offset: usize, counts: bool) -> Vec<u32> {
    let mut program = vec![
        0xf40c_0a04, 0xfa00_0000 | offset as u32, // s_load_dwordx8 s[40:47], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e02_0283, // v_mov_b32_e32 v1, 3
        0x7e04_0284, // v_mov_b32_e32 v2, 4
        0x7e08_02f2, // v_mov_b32_e32 v4, 1.0
        0x7e0a_02f4, // v_mov_b32_e32 v5, 2.0
        0x7e0c_02f6, // v_mov_b32_e32 v6, 4.0
        0x7e0e_02f0, // v_mov_b32_e32 v7, 0.5
        0xf020_1f08, 0x000a_0401, // image_store v[4:7], v[1:2], s[40:47] dmask:0xf unorm
    ];
    let count = [
        0xf40c_0c04, 0xfa00_0020 + offset as u32, // s_load_dwordx8 s[48:55], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e06_0281, // v_mov_b32_e32 v3, 1
        0xf044_1108, 0x000c_0301, // image_atomic_add v3, v[1:2], s[48:55] dmask:0x1 unorm
    ];
    program.extend(count.into_iter().filter(|_| counts));
    program.extend([
        0x7e10_02ff, 0x4400_4200, // v_mov_b32_e32 v8, 0x44004200
        0x7e12_02ff, 0x4000_4400, // v_mov_b32_e32 v9, 0x40004400
        0xf800_1c0f, 0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
        0xbf81_0000, // s_endpgm
    ]);
    program
}

/// What this proves (docs/shader-draw-form.md §12.4 step 124): the pixels of
/// made draws, of a pipeline given two regions, of one given a list of them
/// and of a mesh draw, store to a texture through the T# the title's view
/// wrote, and those of the first and the last count in another too, each
/// pixel once; a later dispatch reads what they stored. With one of the images
/// not given, none counts as written; and a draw whose depth test may reject a
/// pixel, the mesh draw too, counts the order it assumes. On WARP.
#[test]
fn draws_pixels_store_to_images_and_count_in_them_for_later_work_to_read() {
    const R32_UINT: u32 = DXGI_FORMAT_R32_UINT.0 as u32;
    const COUNTING: usize = 1;
    const WIDE: usize = 2;
    const WIDE_PIXEL: LaneLaunch = LaneLaunch {
        wide: true,
        ..PIXEL_LAUNCH
    };
    const TESTED: Carried = {
        let mut state = OPAQUE;
        state.depth_stencil.depth = true;
        state
    };
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const T_SHARPS: usize = IMAGE_TABLE_AT + IMAGES_IN_TABLE;
    let vertex_entry = lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT);
    let pixel_entry = |offset| {
        let program = storing_pixel(offset, true);
        lower_lane_with(&program, STEP_LIMIT, PIXEL_LAUNCH)
    };
    // Its T# in a table, and its pixel entry given a list of regions.
    let mut wide = vec![
        0xbe88_0300, // s_mov_b32 s8, s0
        0xbe89_0380, // s_mov_b32 s9, 0
    ];
    wide.extend(storing_pixel(IMAGES_IN_TABLE, false));
    let mut with_table = sgpr_launch();
    let view = SourceKind::View { parameter: 0 };
    let table = SourceKind::Table { parameter: 1 };
    with_table.sources.insert(
        0,
        Source {
            first: 0,
            kind: table,
        },
    );
    let described = Listed {
        pipelines: vec![
            DrawPipeline {
                state: &TESTED,
                ..mesh_pipeline_of(
                    MESH_GROUP,
                    &pixel_entry(T_SHARPS),
                    [0, PAIR_FIRST]
                        .map(|first| Source { first, kind: view })
                        .into(),
                    [&[], &[]],
                )
            },
            DrawPipeline {
                state: &TESTED,
                ..pipeline_with(&vertex_entry, &pixel_entry(T_SHARPS - IMAGE_SCENE_AT))
            },
            DrawPipeline {
                launch: Ok(Box::leak(Box::new(with_table))),
                table_slots: [&[], &[(1, 1)]],
                ..pipeline_with(
                    &vertex_entry,
                    &lower_lane_with(&wide, STEP_LIMIT, WIDE_PIXEL),
                )
            },
        ],
        asked: AtomicUsize::new(0),
    };
    // Counts its lanes when A's texel (3, 4) holds what a pixel stored.
    let mut reading = vec![0xbe89_0380]; // s_mov_b32 s9, 0
    reading.extend(once_stored(
        COUNT_TABLE_SGPR.into(),
        IMAGES_IN_TABLE,
        FIRST_IN_A,
        COUNTS,
    ));
    let lowered = lower_compute(&reading, STEP_LIMIT);
    let reading = counts_of(&reading, &lowered, GROUP_THREADS);

    let [stored, counted] = [FLOAT4, R32_UINT]
        .map(|format| with_flags(texture_desc(format, 1, 1), ALLOW_UNORDERED_ACCESS));
    let textures = [
        (TEXTURE_A, FLOAT4, &stored),
        (TEXTURE_B, R32_UINT, &counted),
    ];
    let scenes = [mesh::memory(None), scene()];
    let title = Title::of(
        &gpu,
        DrawsAndCounts(described, reading),
        [MESH, COUNTING, WIDE].into(),
        |dwords| {
            for (scene, at) in scenes.iter().zip([0, IMAGE_SCENE_AT]) {
                dwords[at / 4..][..scene.dwords.len()].copy_from_slice(&scene.dwords);
            }
            let places = dwords[T_SHARPS / 4..].chunks_exact_mut(8);
            for (place, ((resource, address), format, desc)) in places.zip(textures) {
                let view = unordered_texture_desc(format, 0);
                let view = TextureView::unordered(resource, address, &view, desc).unwrap();
                place.copy_from_slice(&view.texture.words());
            }
        },
    );
    let viewed = |(resource, address), desc: &[u8]| {
        title.heaps().texture_viewed(&Viewed {
            resource,
            address,
            desc: desc.try_into().unwrap(),
        });
    };
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let read_so_far = || dwords_at(table, 4)[0];
    let layouts = [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE];
    let mut opening = Recording::new();
    move_images(
        &mut opening,
        &[TEXTURE_A, TEXTURE_B],
        &stored,
        [layouts[1], layouts[0]],
    );
    let scene_at = title.host as u64 + IMAGE_SCENE_AT as u64;
    let counting = list(COUNTING, 0, scene_at, 3, true);
    let mut wide = list(WIDE, 0, scene_at, 0, true);
    wide.push(Command::GraphicsRootTable {
        index: 1,
        handle: table,
    });
    wide.push(Command::Draw {
        vertices: 3,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    });
    let meshes = mesh_list(title.host as u64, FIRST_GROUP + GROUPS);
    let mut closing = Recording::new();
    move_images(&mut closing, &[TEXTURE_A, TEXTURE_B], &stored, layouts);
    let reading = count_list(Some(table), [1, 1, 1]);

    // B is not given: what the pixels stored to A before it does not count
    // as the whole of what they store.
    title.execute(&opening);
    viewed(TEXTURE_A, &stored);
    let executed = title.execute_all(&[&counting, &closing]);
    assert_eq!(executed.draws_made, 1);
    assert!(executed.stops_reached > 0, "{executed:?}");
    // Nothing wrote it: the T# still means the texture stored to last.
    viewed(TEXTURE_OVER_A, &stored);
    assert_eq!(title.execute(&reading).dispatches_placeholder, 1);
    assert_eq!(read_so_far(), GROUP_LANES, "stored before they stopped");
    viewed(TEXTURE_B, &counted);

    let held = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    let host = |(resource, _): (u64, u64)| title.heaps().host_target(resource).unwrap();
    let clear = [CLEAR.to_bits(); CHANNELS];
    let colour = IMAGE_COLOUR.map(f32::to_bits);
    let corner = [0, 1, 2].map(|n| vertex(&scenes[1], n * VERTEX_BYTES).0);
    let covered = || {
        let drawn = Readback::of(&gpu, &host((RESOURCE, 0)));
        drawn.iter().filter(|&&pixel| pixel != clear).count() as u32
    };
    // What they left: that in the one texel, and 0 in every other.
    let assert_left = |count: Option<u32>| {
        let at = 4 * SIDE as usize + 3;
        let stored: Vec<[u32; CHANNELS]> = Readback::of_state(&gpu, &host(TEXTURE_A), held);
        for (n, texel) in stored.iter().enumerate() {
            let left = if n == at {
                [1.0, 2.0, 4.0, 0.5]
            } else {
                [0.0; CHANNELS]
            };
            assert_eq!(*texel, left.map(f32::to_bits), "A's texel {n}");
        }
        let Some(count) = count else { return };
        let counted: Vec<[u32; 1]> = Readback::of_state(&gpu, &host(TEXTURE_B), held);
        for (n, texel) in counted.iter().enumerate() {
            assert_eq!(*texel, [if n == at { count } else { 0 }], "B's texel {n}");
        }
    };

    zero(&gpu, &host(TEXTURE_A), held);
    title.execute(&opening);
    let executed = title.execute_all(&[&wide, &closing, &reading]);
    let made = |executed: Executed| (executed.draws_made, executed.stops_reached);
    assert_eq!(made(executed), (1, 0));
    assert_eq!(executed.draws_store_depth_assumed, 0);
    assert_eq!(executed.dispatches_placeholder, 0);
    assert_eq!(read_so_far(), 2 * GROUP_LANES);
    assert_left(None);

    // The first of these makes B's texture, which is then cleared.
    title.execute(&opening);
    title.execute_all(&[&counting, &closing]);
    for texture in [TEXTURE_A, TEXTURE_B] {
        zero(&gpu, &host(texture), held);
    }
    title.execute(&opening);
    let executed = title.execute_all(&[&counting, &counting, &closing, &reading]);
    assert_eq!(made(executed), (2, 0));
    assert_eq!(executed.draws_store_depth_assumed, 2);
    assert_eq!(read_so_far(), 3 * GROUP_LANES);
    let drawn = Readback::of(&gpu, &host((RESOURCE, 0)));
    assert!(triangle_drawn(&drawn, SIDE, &corner, colour, clear) > 0);
    assert_left(Some(2 * covered()));

    for texture in [TEXTURE_A, TEXTURE_B] {
        zero(&gpu, &host(texture), held);
    }
    title.execute(&opening);
    let executed = title.execute_all(&[&meshes, &closing, &reading]);
    assert_eq!(made(executed), (1, 0));
    assert_eq!(executed.draws_store_depth_assumed, 1);
    assert_eq!(executed.dispatches_placeholder, 0);
    assert_eq!(read_so_far(), 4 * GROUP_LANES);
    assert_scene_drawn_in(&gpu, &title, Some(colour));
    assert_left(Some(covered()));
}

/// A compute program of `access`, an image access of x in v1, y in v2 and z
/// in v3, or of x in v0 alone, its data in v4; the T# is at byte `offset`
/// from the table whose low half is in s8. Thread `t` of a group has
/// `t % 8`, `t / 8 % 4` and `t / 32` there, and `t + 1` in v4. Synthetic
/// encodings, without an `s_endpgm`.
#[rustfmt::skip]
fn at_a_texel_each(offset: usize, access: [u32; 2]) -> Vec<u32> {
    vec![
        0xbe89_0380, // s_mov_b32 s9, 0
        0xf40c_0a04, 0xfa00_0000 | offset as u32, // s_load_dwordx8 s[40:47], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x3602_0087, // v_and_b32_e32 v1, 7, v0
        0xd548_0002, 0x0209_0700, // v_bfe_u32 v2, v0, 3, 2
        0x2c06_0085, // v_lshrrev_b32_e32 v3, 5, v0
        0x4a08_0081, // v_add_nc_u32_e32 v4, 1, v0
        0x7e08_0d04, // v_cvt_f32_u32_e32 v4, v4
        access[0], access[1],
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
    ]
}

/// A title of `programs`, whose table names in its images' places the T#s of
/// the unordered-access view `stored` and of the views `read` of the one
/// texture [`TEXTURE_A`], described by `desc`.
fn image_title(
    gpu: &Arc<GpuContext>,
    programs: [Counts; 3],
    desc: &[u8],
    stored: &[u8],
    read: &[Vec<u8>],
) -> Title {
    let (resource, address) = TEXTURE_A;
    let title = Title::of(gpu, Programs(programs.into()), BTreeSet::new(), |dwords| {
        let stored = TextureView::unordered(resource, address, stored, desc);
        let read = (read.iter()).map(|view| TextureView::checked(resource, address, view, desc));
        let places = dwords[(IMAGE_TABLE_AT + IMAGES_IN_TABLE) / 4..].chunks_exact_mut(8);
        for (place, view) in places.zip([stored].into_iter().chain(read)) {
            place.copy_from_slice(&view.expect("a view served").texture.words());
        }
    });
    title.heaps().texture_viewed(&Viewed {
        resource,
        address,
        desc: desc.try_into().unwrap(),
    });
    title
}

/// The barrier record of `range` of `resource`, a texture `desc` describes,
/// from the first of `layout` to the second.
fn record_of(
    resource: u64,
    desc: &[u8],
    range: [u32; 6],
    layout: [u32; 2],
) -> [u8; TEXTURE_BARRIER_BYTES] {
    let barrier = TextureBarrier {
        resource,
        sync: [0; 2],
        access: [0; 2],
        layout,
        range,
        counts: PartCounts::of(&resource_description(desc.try_into().unwrap())),
    };
    barrier.to_record()
}

/// Records into `r` the barriers of the whole of each of `textures`, a
/// resource and its address, with the mip levels and slices `desc` says,
/// from the first of `layout` to the second.
fn move_images(r: &mut Recording, textures: &[(u64, u64)], desc: &[u8], layout: [u32; 2]) {
    let barriers =
        (textures.iter()).map(|&(resource, _)| record_of(resource, desc, ALL_SUBRESOURCES, layout));
    let barriers: Vec<_> = barriers.collect();
    let barriers = r.copy(&barriers.concat()).unwrap();
    r.push(Command::Barrier(barriers));
}

/// Records into `r` the barrier of `range` of [`TEXTURE_A`], which `desc`
/// describes, from the first of `layout` to the second.
fn move_part(r: &mut Recording, desc: &[u8], range: [u32; 6], layout: [u32; 2]) {
    let barrier = r
        .copy(&record_of(TEXTURE_A.0, desc, range, layout))
        .unwrap();
    r.push(Command::Barrier(barrier));
}

/// The dispatches made, those of them that read a placeholder's texels, and
/// the stops reached.
fn counted(executed: Executed) -> (u64, u64, u64) {
    (
        executed.dispatches_made,
        executed.dispatches_placeholder,
        executed.stops_reached,
    )
}

/// What this proves (docs/shader-draw-form.md §12.4 step 102): through the
/// T#s the title's view calls write, a dispatch stores to a 1D and a 3D
/// image and to two layers of an array, a thread to each texel, and the next
/// one reads every thread's own back. One that reads another level, or a
/// layer further on, reads what is there, the 0 this test wrote, and is
/// counted as a placeholder's. With the title's view of no resource there
/// (step 122) a store lands nowhere, the image keeping its texels, and a load
/// reads 0, and no placeholder's. On WARP.
#[test]
fn a_dispatch_stores_to_an_image_of_each_shape_and_the_next_reads_it() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const SLICES: u16 = 4;
    let (resource, _) = TEXTURE_A;
    let all: u32 = (1..=GROUP_LANES).sum();
    // Of each shape: `image_store v4` and `image_load v4`, the level and the
    // slices stored to, those read where less was, and what is there: in an
    // array, of its second half of the threads alone.
    let second_half = (GROUP_LANES / 2 + 1..=GROUP_LANES).sum();
    for (shape, accesses, stored, apart, left) in [
        (
            Shape::Line,
            [[0xf020_1100, 0x000a_0400], [0xf000_1100, 0x000a_0400]],
            (0, [0, 1]),
            (1, [0, 1]),
            0,
        ),
        (
            Shape::Volume,
            [[0xf020_1110, 0x000a_0401], [0xf000_1110, 0x000a_0401]],
            (1, [0, 2]),
            (0, [0, 4]),
            0,
        ),
        (
            Shape::Layers,
            [[0xf020_1128, 0x000a_0401], [0xf000_1128, 0x000a_0401]],
            (1, [1, 2]),
            (1, [2, 2]),
            second_half,
        ),
    ] {
        let [store, load] = accesses;
        let mut storing = at_a_texel_each(IMAGES_IN_TABLE, store);
        storing.push(0xbf81_0000); // s_endpgm
        let reading = |t_sharp: usize| {
            let mut reading = at_a_texel_each(IMAGES_IN_TABLE + t_sharp * T_BYTES, load);
            // What it read, in place of the 1 each lane adds:
            // `v_cvt_u32_f32_e32 v2, v4` for `v_mov_b32_e32 v2, 1`.
            reading.extend(COUNTS.iter().map(|&word| match word {
                0x7e04_0281 => 0x7e04_0f04,
                word => word,
            }));
            reading
        };
        let programs = [storing, reading(1), reading(2)].map(|program| {
            counts_of(
                &program,
                &lower_compute(&program, STEP_LIMIT),
                GROUP_THREADS,
            )
        });
        let desc = with_flags(
            shaped_desc(
                FLOAT4,
                shape,
                if shape == Shape::Line { 1 } else { SLICES },
                2,
            ),
            ALLOW_UNORDERED_ACCESS,
        );
        let stored_to = shaped_unordered_desc(FLOAT4, shape, stored.0, stored.1);
        let read = [stored, apart]
            .map(|(level, slices)| shaped_view_desc(FLOAT4, shape, [level, 1], slices));
        let title = image_title(&gpu, programs, &desc, &stored_to, &read);
        let table = title.host as u64 + IMAGE_TABLE_AT as u64;
        let sum = || dwords_at(table, 4)[0];
        let mut opening = Recording::new();
        move_images(
            &mut opening,
            &[TEXTURE_A],
            &desc,
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
        );
        let [mut storing, reading, apart] =
            [0, 1, 2].map(|program| dispatch_list(program, Some(table), [1, 1, 1]));
        move_images(
            &mut storing,
            &[TEXTURE_A],
            &desc,
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
        );

        title.execute(&opening);
        // The first store makes the texture; `opening` forgets what it wrote.
        title.execute(&storing);
        let made = title.heaps().host_target(resource).unwrap();
        zero(&gpu, &made, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        title.execute(&opening);
        let executed = title.execute_all(&[&storing, &reading]);
        assert_eq!(counted(executed), (2, 0, 0), "{shape:?}");
        assert_eq!(sum(), all, "{shape:?}");
        assert_eq!(counted(title.execute(&apart)), (1, 1, 0), "{shape:?}");
        assert_eq!(sum(), all + left, "{shape:?}");

        // In the places of the T# stored to and of the last one read.
        for place in [0, 2] {
            let (null, at) = (shape.null(), IMAGES_IN_TABLE + place * T_BYTES);
            let at = (table + at as u64) as *mut u32;
            // SAFETY: the place lies in the table, which no list now uses.
            unsafe { std::ptr::copy_nonoverlapping(null.as_ptr(), at, null.len()) };
        }
        let storing = dispatch_list(0, Some(table), [1, 1, 1]);
        let executed = title.execute_all(&[&storing, &reading, &apart]);
        assert_eq!(counted(executed), (3, 0, 0), "{shape:?}");
        assert_eq!(sum(), 2 * all + left, "{shape:?}");
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 110): a dispatch that
/// loads a level it gives (`image_load_mip`) counts as a placeholder's when
/// any level of its image was written by nothing, and not when all were; it
/// reads the level named. On WARP.
#[test]
fn a_load_of_a_given_level_counts_every_level_of_its_image() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let (resource, _) = TEXTURE_A;
    // `image_store v4, v[1:2]`: 1.0 from every thread, in place of a number
    // of its own, as two of them write each texel.
    let mut storing = at_a_texel_each(IMAGES_IN_TABLE, [0xf020_1108, 0x000a_0401]);
    for word in &mut storing {
        if *word == 0x4a08_0081 {
            *word = 0x7e08_0281; // v_mov_b32_e32 v4, 1
        }
    }
    storing.push(0xbf81_0000); // s_endpgm
    let reading = |t_sharp: usize| {
        // `image_load_mip v4, v[1:3]`: of level 1 in the second half of the
        // threads. `v_cvt_u32_f32_e32 v2, v4` for `v_mov_b32_e32 v2, 1`.
        let at = IMAGES_IN_TABLE + t_sharp * T_BYTES;
        let mut reading = at_a_texel_each(at, [0xf004_1108, 0x000a_0401]);
        reading.extend(COUNTS.iter().map(|&word| match word {
            0x7e04_0281 => 0x7e04_0f04,
            word => word,
        }));
        reading
    };
    let programs = [storing, reading(1), reading(2)].map(|program| {
        let lowered = lower_compute(&program, STEP_LIMIT);
        counts_of(&program, &lowered, GROUP_THREADS)
    });
    let desc = with_flags(
        shaped_desc(FLOAT4, Shape::Plane, 1, 2),
        ALLOW_UNORDERED_ACCESS,
    );
    let stored_to = shaped_unordered_desc(FLOAT4, Shape::Plane, 1, [0, 1]);
    let read =
        [[1, 1], [0, 2]].map(|levels| shaped_view_desc(FLOAT4, Shape::Plane, levels, [0, 1]));
    let title = image_title(&gpu, programs, &desc, &stored_to, &read);
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let mut opening = Recording::new();
    move_images(
        &mut opening,
        &[TEXTURE_A],
        &desc,
        [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
    );
    let [mut storing, whole, apart] =
        [0, 1, 2].map(|program| dispatch_list(program, Some(table), [1, 1, 1]));
    move_images(
        &mut storing,
        &[TEXTURE_A],
        &desc,
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
    );
    title.execute(&opening);
    // Through a T# of level 1 alone, its one level is level 0 of the image.
    let executed = title.execute_all(&[&storing, &whole]);
    assert_eq!(counted(executed), (2, 0, 0));
    assert_eq!(dwords_at(table, 4)[0], GROUP_LANES / 2);
    // Some of what level 0 may hold, which nothing wrote, stops a lane.
    let made = title.heaps().host_target(resource).unwrap();
    zero(&gpu, &made, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    assert_eq!(counted(title.execute(&apart)), (1, 1, 0));
}

/// What this proves (docs/shader-draw-form.md §12.4 step 114): dispatches
/// store whole numbers to an image, add to them by `image_atomic_add`, each
/// after the one before, and load them; and one that adds to an image nothing
/// wrote counts as a placeholder's, as it reads what was there. On WARP.
#[test]
fn a_dispatch_counts_in_an_image_of_whole_numbers_and_the_next_loads_them() {
    const R32_UINT: u32 = DXGI_FORMAT_R32_UINT.0 as u32;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Of v4, v[1:2]: `image_store`, `image_atomic_add`, `image_load`, the
    // data of the first two a whole number.
    let [store, add, load] = [0xf020_1108, 0xf044_1108, 0xf000_1108].map(|access| {
        let t_sharp = usize::from(access == 0xf000_1108);
        let program = at_a_texel_each(IMAGES_IN_TABLE + t_sharp * T_BYTES, [access, 0x000a_0401]);
        let whole = program.into_iter().filter(|&word| word != 0x7e08_0d04);
        whole.collect::<Vec<u32>>()
    });
    // `v_mov_b32_e32 v4, 0` for the thread's number; and what was loaded in
    // place of the 1 each lane adds: `v_mov_b32_e32 v2, v4`.
    let cleared = store.into_iter().map(|word| match word {
        0x4a08_0081 => 0x7e08_0280,
        word => word,
    });
    let summed = COUNTS.iter().map(|&word| match word {
        0x7e04_0281 => 0x7e04_0304,
        word => word,
    });
    let programs = [
        cleared.chain([0xbf81_0000]).collect(),
        [&add[..], &[0xbf81_0000]].concat(),
        load.into_iter().chain(summed).collect(),
    ]
    .map(|program: Vec<u32>| {
        let lowered = lower_compute(&program, STEP_LIMIT);
        counts_of(&program, &lowered, GROUP_THREADS)
    });
    let desc = with_flags(
        shaped_desc(R32_UINT, Shape::Plane, 1, 1),
        ALLOW_UNORDERED_ACCESS,
    );
    let stored_to = shaped_unordered_desc(R32_UINT, Shape::Plane, 0, [0, 1]);
    let read = shaped_view_desc(R32_UINT, Shape::Plane, [0, 1], [0, 1]);
    let title = image_title(&gpu, programs, &desc, &stored_to, &[read]);
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let mut opening = Recording::new();
    move_images(
        &mut opening,
        &[TEXTURE_A],
        &desc,
        [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
    );
    let [clearing, adding, mut last, reading] =
        [0, 1, 1, 2].map(|program| dispatch_list(program, Some(table), [1, 1, 1]));
    move_images(
        &mut last,
        &[TEXTURE_A],
        &desc,
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
    );
    title.execute(&opening);
    assert_eq!(
        counted(title.execute(&adding)),
        (1, 1, 0),
        "nothing written"
    );
    let executed = title.execute_all(&[&clearing, &adding, &last, &reading]);
    assert_eq!(counted(executed), (4, 0, 0));
    // Two threads add to each texel, twice, and two load it.
    let all: u32 = (1..=GROUP_LANES).sum();
    assert_eq!(dwords_at(table, 4)[0], 2 * 2 * all);
}

/// Where the places [`reading_title`] writes begin in the allocation, and
/// the bytes of one: a triangle over the whole target, as the vertex shape
/// reads it, then a T#.
const READS_AT: usize = IMAGE_SCENE_AT;
const READ_BYTES: usize = 0x200;
/// Where the T# lies in a place.
const READ_T_SHARP: usize = SCENE_DWORDS * 4;
/// `image_load v0, v[40:42], s[40:47]` of a 2D image, which takes no third
/// coordinate, and of an array.
const LOAD_PLANE: [u32; 2] = [0xf000_1108, 0x000a_0028];
const LOAD_LAYER: [u32; 2] = [0xf000_1128, 0x000a_0028];

/// A pipeline over a whole target whose pixels are, in every channel, 1 more
/// than the first channel of texel (3, 4) of the image of a place's T#, loaded
/// by `load`; synthetic encodings.
#[rustfmt::skip]
fn one_more(load: [u32; 2]) -> DrawPipeline<'static> {
    let pixel = [
        0xf40c_0a04, 0xfa00_0000 | READ_T_SHARP as u32, // s_load_dwordx8 s[40:47], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e50_0283, // v_mov_b32_e32 v40, 3
        0x7e52_0284, // v_mov_b32_e32 v41, 4
        0x7e54_0280, // v_mov_b32_e32 v42, 0
        load[0], load[1],
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0x0600_00f2, // v_add_f32_e32 v0, 1.0, v0
        0x5e10_0100, // v_cvt_pkrtz_f16_f32_e32 v8, v0, v0
        0xf800_1c0f, 0x0000_0808, // exp mrt0 v8, v8, v8, v8 done compr vm
        0xbf81_0000, // s_endpgm
    ];
    pipeline_with(
        &lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT),
        &lower_lane(&pixel, STEP_LIMIT),
    )
}

/// A title of `pipelines` with a place for each of `views`, its T# of
/// [`TEXTURE_A`], which `desc` describes.
fn reading_title(
    gpu: &Arc<GpuContext>,
    pipelines: Vec<DrawPipeline<'static>>,
    desc: &[u8],
    views: &[Vec<u8>],
) -> Title {
    let (resource, address) = TEXTURE_A;
    let mut whole = scene();
    for (n, corner) in (0..).zip([(-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)]) {
        placed(&mut whole, n * VERTEX_BYTES, corner);
    }
    let listed = (0..pipelines.len()).collect();
    let asked = AtomicUsize::new(0);
    let title = Title::of(gpu, Listed { pipelines, asked }, listed, |dwords| {
        let places = dwords[READS_AT / 4..].chunks_exact_mut(READ_BYTES / 4);
        for (place, view) in places.zip(views) {
            let view = TextureView::checked(resource, address, view, desc).unwrap();
            place[..SCENE_DWORDS].copy_from_slice(&whole.dwords);
            place[SCENE_DWORDS..][..T_BYTES / 4].copy_from_slice(&view.texture.words());
        }
    });
    title.heaps().texture_viewed(&Viewed {
        resource,
        address,
        desc: desc.try_into().unwrap(),
    });
    title
}

/// A list that draws `description` of `title` over what `bound` records a
/// binding of, reading place `place`.
fn reading_list(
    title: &Title,
    description: usize,
    place: usize,
    bound: impl FnOnce(&mut Recording) -> Command,
) -> Recording {
    let address = (title.host as usize + READS_AT + place * READ_BYTES) as u64;
    let mut r = bound_list(FLOAT4, RESOURCE, description, (0, address), None, false);
    let bound = bound(&mut r);
    r.push(bound);
    push_draw(&mut r, 3);
    r
}

/// The descriptor of the view `view` of [`TEXTURE_A`], which `desc`
/// describes, copied into `r`.
fn entry_of(r: &mut Recording, kind: TargetKind, view: &[u8], desc: &[u8]) -> recorded::Span {
    let (resource, address) = TEXTURE_A;
    let view = TargetView::checked(kind, resource, view, desc).unwrap();
    r.copy(&entry_at(&view, desc, address)).unwrap()
}

/// The binding of the float target, and of the depth view `view` of
/// [`TEXTURE_A`] when given.
fn bound_with(r: &mut Recording, desc: &[u8], view: Option<&[u8]>) -> Command {
    let Command::RenderTargets(bound) = bound_render_target(r, HANDLE, FLOAT4, RESOURCE) else {
        unreachable!("it binds a render target");
    };
    Command::RenderTargets(RenderTargets {
        depth: view.map(|_| HANDLE),
        depth_view: view.map(|view| entry_of(r, TargetKind::Depth, view, desc)),
        ..bound
    })
}

/// Asserts that every pixel of `title`'s float target is `value` in each
/// channel.
fn assert_whole(gpu: &GpuContext, title: &Title, value: f32) {
    let pixels = target_pixels(gpu, title);
    let other = pixels.iter().find(|&&p| p != [value.to_bits(); CHANNELS]);
    assert_eq!(other.map(|p| p.map(f32::from_bits)), None, "not {value}");
}

/// What this proves (docs/shader-draw-form.md §12.4 step 125): each draw
/// reads the mip level the draw before it drew, in one list, with a record
/// for one level between them; the texture, whose other levels were put in
/// a read layout before the host made it, is drawn to all the same; and
/// after a record of the whole every level is read. On WARP.
#[test]
fn a_draw_reads_the_mip_the_draw_before_it_wrote_down_a_chain() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const MIPS: u32 = 4;
    let desc = texture_desc(FLOAT4, 1, MIPS as u16);
    let views = (0..MIPS).map(|mip| shaped_view_desc(FLOAT4, Shape::Plane, [mip, 1], [0, 1]));
    let views: Vec<_> = views.collect();
    let title = reading_title(&gpu, vec![one_more(LOAD_PLANE)], &desc, &views);
    let mip_of = |mip| [mip, 1, 0, 1, 0, 1];
    let (read, target) = (LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET);

    let mut last = Recording::new();
    move_part(&mut last, &desc, ALL_SUBRESOURCES, [target, read]);
    move_part(&mut last, &desc, mip_of(0), [read, target]);
    let view = entry_of(
        &mut last,
        TargetKind::RenderTarget,
        &render_target_desc(FLOAT4, 0),
        &desc,
    );
    let clear = Command::ClearRenderTarget {
        handle: HANDLE,
        color: last.copy(&le(&[1.0; CHANNELS])).unwrap(),
        rects: last.copy(&[]).unwrap(),
        view,
    };
    last.push(clear);
    move_part(&mut last, &desc, mip_of(0), [target, read]);
    let mut lists = Vec::new();
    for mip in 1..MIPS {
        move_part(&mut last, &desc, mip_of(mip), [read, target]);
        let next = reading_list(&title, 0, mip as usize - 1, |r| {
            let Command::RenderTargets(bound) = bound_with(r, &desc, None) else {
                unreachable!("it binds a render target");
            };
            let view = render_target_desc(FLOAT4, mip);
            Command::RenderTargets(RenderTargets {
                views: Some(entry_of(r, TargetKind::RenderTarget, &view, &desc)),
                ..bound
            })
        });
        lists.push(std::mem::replace(&mut last, next));
        move_part(&mut last, &desc, mip_of(mip), [target, read]);
    }
    let whole = [read, LAYOUT_DIRECT_QUEUE_GENERIC_READ];
    move_part(&mut last, &desc, ALL_SUBRESOURCES, whole);
    lists.push(last);
    let executed = title.execute_all(&lists.iter().collect::<Vec<_>>());
    assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
    let made = (executed.clears_made, executed.draws_made);
    assert_eq!((made, executed.stops_reached), ((1, 3), 0), "{executed:?}");
    for mip in 0..MIPS {
        let reading = reading_list(&title, 0, mip as usize, |r| bound_with(r, &desc, None));
        let executed = title.execute(&reading);
        let made = (executed.draws_made, executed.stops_reached);
        assert_eq!(made, (1, 0), "{executed:?}");
        // 1 in the first level, 1 more in each after it, and in the target.
        assert_whole(&gpu, &title, (mip + 2) as f32);
    }
}

/// [`one_more`] of `load`, its depth and stencil as `state` says, with a
/// depth target of `format`.
fn one_more_deep(load: [u32; 2], format: u32, state: DepthStencil) -> DrawPipeline<'static> {
    DrawPipeline {
        depth: format,
        state: Box::leak(Box::new(Carried {
            depth_stencil: state,
            ..OPAQUE
        })),
        ..one_more(load)
    }
}

/// A clear to depth 0.25 and stencil 0 of the planes `planes` of the depth
/// view `view` of [`TEXTURE_A`], recorded into `r`.
fn clear_depth(r: &mut Recording, planes: u8, view: &[u8], desc: &[u8]) {
    let view = entry_of(r, TargetKind::Depth, view, desc);
    r.push(Command::ClearDepthStencil {
        handle: HANDLE,
        flags: planes,
        depth: 0.25f32.to_bits(),
        stencil: 0,
        view,
    });
}

/// What this proves (docs/shader-draw-form.md §12.4 step 125): with one
/// slice of a depth array in a read layout and the other in a depth write
/// one, a draw writes the second's depth while its pixels read the first;
/// then the second is read. On WARP.
#[test]
fn one_slice_of_a_depth_array_is_drawn_while_another_is_read() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const R32_FLOAT: u32 = 41;
    let desc = with_flags(texture_desc(R32_TYPELESS, 2, 1), ALLOW_DEPTH_STENCIL);
    let views = [0, 1].map(|slice| shaped_view_desc(R32_FLOAT, Shape::Layers, [0, 1], [slice, 1]));
    let written = DepthStencil {
        depth: true,
        depth_write_mask: D3D12_DEPTH_WRITE_MASK_ALL.0 as u32,
        depth_function: D3D12_COMPARISON_FUNC_ALWAYS.0 as u32,
        ..OPAQUE.depth_stencil
    };
    let pipelines = vec![
        one_more_deep(LOAD_LAYER, DEPTH_FORMAT, written),
        one_more(LOAD_LAYER),
    ];
    let title = reading_title(&gpu, pipelines, &desc, &views);
    let slice = |slice| depth_desc(DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, slice, 1);
    let to_read = [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE];

    let mut opening = Recording::new();
    for of in [0, 1] {
        clear_depth(&mut opening, CLEAR_DEPTH, &slice(of), &desc);
    }
    move_part(&mut opening, &desc, [1, 0, 0, 0, 0, 0], to_read);
    let mut drawing = reading_list(&title, 0, 1, |r| bound_with(r, &desc, Some(&slice(0))));
    move_part(&mut drawing, &desc, [0, 1, 0, 1, 0, 1], to_read);
    let reading = reading_list(&title, 1, 0, |r| bound_with(r, &desc, None));
    for (lists, drawn) in [
        (&[&opening, &drawing][..], 1.25),
        (&[&reading], 1.0 + DEPTH),
    ] {
        let executed = title.execute_all(lists);
        let made = (executed.draws_made, executed.stops_reached);
        assert_eq!(made, (1, 0), "{executed:?}");
        assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
        assert_whole(&gpu, &title, drawn);
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 125): with the depth
/// plane of a depth-stencil texture in a read layout and its stencil plane in
/// a depth write one, a draw through a read-only depth view writes the
/// stencil while its pixels read the depth; a later draw is let through by
/// the stencil it left, and was not before. On WARP.
#[test]
fn the_depth_plane_is_read_while_the_stencil_plane_is_written() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const R32G8X24_TYPELESS: u32 = 19;
    const D32_FLOAT_S8X24_UINT: u32 = 20;
    const R32_FLOAT_X8X24_TYPELESS: u32 = 21;
    let desc = with_flags(texture_desc(R32G8X24_TYPELESS, 1, 1), ALLOW_DEPTH_STENCIL);
    let read = shaped_view_desc(R32_FLOAT_X8X24_TYPELESS, Shape::Plane, [0, 1], [0, 1]);
    let stenciled = |pass: D3D12_STENCIL_OP, function: D3D12_COMPARISON_FUNC| {
        let mut state = OPAQUE.depth_stencil;
        state.stencil = true;
        for face in [&mut state.front, &mut state.back] {
            face.pass = pass.0 as u32;
            face.function = function.0 as u32;
        }
        one_more_deep(LOAD_PLANE, D32_FLOAT_S8X24_UINT, state)
    };
    const COUNTS_UP: usize = 0;
    const WHERE_COUNTED: usize = 1;
    let pipelines = vec![
        stenciled(D3D12_STENCIL_OP_INCR_SAT, D3D12_COMPARISON_FUNC_ALWAYS),
        stenciled(D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_EQUAL),
    ];
    let title = reading_title(&gpu, pipelines, &desc, &[read]);
    let view = depth_desc(D32_FLOAT_S8X24_UINT, DSV_TEXTURE2D, 0, 0, 0);
    let mut opening = Recording::new();
    clear_depth(&mut opening, CLEAR_DEPTH | CLEAR_STENCIL, &view, &desc);
    let of_depth = [0, 1, 0, 1, 0, 1];
    let layout = [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_QUEUE_GENERIC_READ];
    move_part(&mut opening, &desc, of_depth, layout);
    title.execute(&opening);
    // The description's flags follow its format and dimension.
    let view = with(view, 8, READ_ONLY_DEPTH);
    for (description, drawn) in [
        (WHERE_COUNTED, 5.0),
        (COUNTS_UP, 1.25),
        (WHERE_COUNTED, 1.25),
    ] {
        let mut clearing = Recording::new();
        let clear = Command::ClearRenderTarget {
            handle: HANDLE,
            color: clearing.copy(&le(&[5.0; CHANNELS])).unwrap(),
            rects: clearing.copy(&[]).unwrap(),
            view: render_target_entry(&mut clearing, FLOAT4, RESOURCE),
        };
        clearing.push(clear);
        let drawing = reading_list(&title, description, 0, |r| {
            r.push(Command::StencilRef(1));
            bound_with(r, &desc, Some(&view))
        });
        let executed = title.execute_all(&[&clearing, &drawing]);
        let made = (executed.draws_made, executed.stops_reached);
        assert_eq!(made, (1, 0), "{executed:?}");
        assert_whole(&gpu, &title, drawn);
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 125): a dispatch
/// stores to one mip level what it read of the level above, which the one
/// before it stored, each level going to a read layout by a record of its
/// own. On WARP.
#[test]
fn a_dispatch_reads_the_mip_the_dispatch_before_it_wrote_down_a_chain() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const MIPS: u32 = 4;
    const TABLE_BYTES: usize = IMAGES_IN_TABLE + 2 * T_BYTES;
    // `image_store v4, v[1:2], s[40:47]`: 1.0 from every thread, in place of
    // a number of its own, as two of them write each texel.
    let mut first = at_a_texel_each(IMAGES_IN_TABLE, [0xf020_1108, 0x000a_0401]);
    for word in &mut first {
        if *word == 0x4a08_0081 {
            *word = 0x7e08_0281; // v_mov_b32_e32 v4, 1
        }
    }
    first.push(0xbf81_0000); // s_endpgm
                             // `image_load v4, v[1:2], s[40:47]` of the table's second T#.
    let load = [0xf000_1108, 0x000a_0401];
    let mut step = at_a_texel_each(IMAGES_IN_TABLE + T_BYTES, load);
    #[rustfmt::skip]
    step.extend([
        0xf40c_0c04, 0xfa00_0000 | IMAGES_IN_TABLE as u32, // s_load_dwordx8 s[48:55], s[8:9]
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x0608_08f2, // v_add_f32_e32 v4, 1.0, v4
        0xf020_1108, 0x000c_0401, // image_store v4, v[1:2], s[48:55] dmask:0x1 unorm
        0xbf81_0000, // s_endpgm
    ]);
    let mut summed = at_a_texel_each(IMAGES_IN_TABLE + T_BYTES, load);
    // What it read, in place of the 1 each lane adds:
    // `v_cvt_u32_f32_e32 v2, v4` for `v_mov_b32_e32 v2, 1`.
    summed.extend(COUNTS.iter().map(|&word| match word {
        0x7e04_0281 => 0x7e04_0f04,
        word => word,
    }));
    let programs = [first, step, summed].map(|program| {
        let lowered = lower_compute(&program, STEP_LIMIT);
        counts_of(&program, &lowered, GROUP_THREADS)
    });
    let desc = with_flags(texture_desc(FLOAT4, 1, MIPS as u16), ALLOW_UNORDERED_ACCESS);
    let (resource, address) = TEXTURE_A;
    // Table `n` names level `n` to store to and the one before it to read,
    // the first the last.
    let title = Title::of(&gpu, Programs(programs.into()), BTreeSet::new(), |dwords| {
        let tables = dwords[IMAGE_TABLE_AT / 4..].chunks_exact_mut(TABLE_BYTES / 4);
        for (table, mip) in tables.zip(0..MIPS) {
            let stored = shaped_unordered_desc(FLOAT4, Shape::Plane, mip, [0, 1]);
            let stored = TextureView::unordered(resource, address, &stored, &desc).unwrap();
            let before = (mip + MIPS - 1) % MIPS;
            let read = shaped_view_desc(FLOAT4, Shape::Plane, [before, 1], [0, 1]);
            let read = TextureView::checked(resource, address, &read, &desc).unwrap();
            let images = table[IMAGES_IN_TABLE / 4..].chunks_exact_mut(T_BYTES / 4);
            for (image, view) in images.zip([stored, read]) {
                image.copy_from_slice(&view.texture.words());
            }
        }
    });
    title.heaps().texture_viewed(&Viewed {
        resource,
        address,
        desc: desc.clone().try_into().unwrap(),
    });
    let table = |n: u32| (title.host as usize + IMAGE_TABLE_AT + n as usize * TABLE_BYTES) as u64;
    let (read, unordered) = (LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS);
    let mut opening = Recording::new();
    move_part(&mut opening, &desc, ALL_SUBRESOURCES, [read, unordered]);
    let mut lists = vec![opening];
    for mip in 0..MIPS {
        let program = usize::from(mip != 0);
        let mut storing = dispatch_list(program, Some(table(mip)), [1, 1, 1]);
        move_part(&mut storing, &desc, [mip, 0, 0, 0, 0, 0], [unordered, read]);
        lists.push(storing);
    }
    lists.push(dispatch_list(2, Some(table(0)), [1, 1, 1]));
    let executed = title.execute_all(&lists.iter().collect::<Vec<_>>());
    assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
    assert_eq!(counted(executed), (5, 0, 0), "{executed:?}");
    // 1 in the first level, and 1 more in each after it.
    assert_eq!(dwords_at(table(0), 4)[0], GROUP_LANES * MIPS);
}

/// Bytes of a 64 KiB tile.
const TILE_BYTES: usize = 0x1_0000;

/// What [`TEXELS`] multiplies a lane's place by, at the table's start, and
/// where it leaves each lane's texel, four floats.
const TEXEL_STEP_AT: usize = 0;
const TEXELS_AT: usize = 0x100;
const TEXEL_LANES: usize = 64;

/// A compute program that reads an image, synthetic encodings: lane `l`
/// leaves the texel at x = `l % 8`, y = `l / 8`, both times the table's
/// first dword, [`TEXELS_AT`] bytes past the table. The T# is the one at
/// [`IMAGES_IN_TABLE`], the table's low half is in s8, and the buffer is
/// as in [`COUNTS`].
#[rustfmt::skip]
const TEXELS: &[u32] = &[
    0xbe89_0380, // s_mov_b32 s9, 0
    0xf400_0284, 0xfa00_0000, // s_load_dword s10, s[8:9], 0
    0xf40c_0a04, 0xfa00_0020, // s_load_dwordx8 s[40:47], s[8:9], 0x20
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xd765_0000, 0x0001_00c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0xd766_0000, 0x0002_00c1, // v_mbcnt_hi_u32_b32 v0, -1, v0
    0x3602_0087, // v_and_b32_e32 v1, 7, v0
    0x2c04_0083, // v_lshrrev_b32_e32 v2, 3, v0
    0xd569_0001, 0x0000_1501, // v_mul_lo_u32 v1, v1, s10
    0xd569_0002, 0x0000_1502, // v_mul_lo_u32 v2, v2, s10
    0xf000_1f08, 0x000a_0401, // image_load v[4:7], v[1:2], s[40:47] dmask:0xf unorm
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xbe80_0308, // s_mov_b32 s0, s8
    0xbe81_03ff, 0x0001_0000, // s_mov_b32 s1, 0x10000
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, 0x1101_4fac, // s_mov_b32 s3, 0x11014fac
    0x3406_0084, // v_lshlrev_b32_e32 v3, 4, v0
    0xe078_1100, 0x8000_0403, // buffer_store_dwordx4 v[4:7], v3, s[0:3], 0 offen offset:256
    0xbf81_0000, // s_endpgm
];

/// [`TEXELS`], but lane `l` samples at u = `l % 8`, v = `l / 8`, both times
/// the table's first dword as a float, by the nearest texel of level `l / 8`
/// (`image_sample_l`); encodings by llvm-mc.
#[rustfmt::skip]
const LEVEL_TEXELS: &[u32] = &[
    0xbe89_0380, // s_mov_b32 s9, 0
    0xf400_0284, 0xfa00_0000, // s_load_dword s10, s[8:9], 0
    0xf40c_0a04, 0xfa00_0020, // s_load_dwordx8 s[40:47], s[8:9], 0x20
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xbe90_0380, // s_mov_b32 s16, 0
    0xbe91_03ff, 0x00ff_f000, // s_mov_b32 s17, 0xfff000
    0xbe92_03ff, 0x0400_0000, // s_mov_b32 s18, 0x4000000
    0xbe93_0380, // s_mov_b32 s19, 0
    0xd765_0000, 0x0001_00c1, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0xd766_0000, 0x0002_00c1, // v_mbcnt_hi_u32_b32 v0, -1, v0
    0x3602_0087, // v_and_b32_e32 v1, 7, v0
    0x2c04_0083, // v_lshrrev_b32_e32 v2, 3, v0
    0x7e02_0d01, // v_cvt_f32_u32_e32 v1, v1
    0x7e06_0d02, // v_cvt_f32_u32_e32 v3, v2
    0x1002_020a, // v_mul_f32_e32 v1, s10, v1
    0x1004_060a, // v_mul_f32_e32 v2, s10, v3
    0xf090_0f08, 0x008a_0401, // image_sample_l v[4:7], v[1:3], s[40:47], s[16:19] dmask:0xf
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xbe80_0308, // s_mov_b32 s0, s8
    0xbe81_03ff, 0x0001_0000, // s_mov_b32 s1, 0x10000
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, 0x1101_4fac, // s_mov_b32 s3, 0x11014fac
    0x3406_0084, // v_lshlrev_b32_e32 v3, 4, v0
    0xe078_1100, 0x8000_0403, // buffer_store_dwordx4 v[4:7], v3, s[0:3], 0 offen offset:256
    0xbf81_0000, // s_endpgm
];

/// A pixel program that samples two images at its interpolated attribute
/// 0's x and y, their T#s as [`image_pixel`]'s, each by the nearest texel of
/// the nearest level, the second through an S# of a bias of a level down.
/// It draws the first two channels of each, exported as the pixel shape
/// does; encodings by llvm-mc.
#[rustfmt::skip]
const fn level_pixel(offset: usize) -> [u32; 31] {
    [
        0xf40c_0a04, 0xfa00_0000 | offset as u32, // s_load_dwordx8 s[40:47], s[8:9]
        0xf40c_0c04, 0xfa00_0020 + offset as u32, // s_load_dwordx8 s[48:55], s[8:9]
        0xbe90_0380, // s_mov_b32 s16, 0
        0xbe91_03ff, 0x00ff_f000, // s_mov_b32 s17, 0xfff000
        0xbe92_03ff, 0x0400_0000, // s_mov_b32 s18, 0x4000000
        0xbe93_0380, // s_mov_b32 s19, 0
        0xbe94_0380, // s_mov_b32 s20, 0
        0xbe95_03ff, 0x00ff_f000, // s_mov_b32 s21, 0xfff000
        0xbe96_03ff, 0x0400_3f00, // s_mov_b32 s22, 0x4003f00
        0xbe97_0380, // s_mov_b32 s23, 0
        0xc808_0000, // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xc809_0001, // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xc80c_0100, // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xc80d_0101, // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xf080_0308, 0x008a_0402, // image_sample v[4:5], v[2:3], s[40:47], s[16:19] dmask:0x3
        0xf080_0308, 0x00ac_0602, // image_sample v[6:7], v[2:3], s[48:55], s[20:23] dmask:0x3
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0x5e10_0b04, // v_cvt_pkrtz_f16_f32_e32 v8, v4, v5
        0x5e12_0f06, // v_cvt_pkrtz_f16_f32_e32 v9, v6, v7
        0xf800_1c0f, 0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
        0xbf81_0000, // s_endpgm
    ]
}

/// A streamed texture of the tests: its resource description, the view the
/// title makes of it, and its first byte's address.
struct Streamed {
    desc: Vec<u8>,
    format: u32,
    mips: u32,
    address: u64,
}

impl Streamed {
    /// One in `format`, `side` texels across and down and of `mips` levels,
    /// its first byte the first of `memory`.
    fn of(format: u32, side: u32, mips: u16, memory: &HostPages) -> Streamed {
        Streamed {
            desc: streamed_desc(format, side, mips),
            format,
            mips: mips.into(),
            address: memory.at() as u64,
        }
    }

    /// The title's view call of it: tells `title`, as the api does.
    fn view(&self, title: &Title) {
        title.heaps().texture_viewed(&Viewed {
            resource: 0,
            address: self.address,
            desc: self.desc.clone().try_into().unwrap(),
        });
    }

    /// The T# of a view of its levels from `first` on.
    fn t_sharp(&self, first: u32) -> [u32; T_BYTES / 4] {
        let view = with(
            texture_view_desc_at(self.format, self.address),
            MOST_DETAILED_MIP,
            first,
        );
        let view = with(view, MIP_LEVELS, self.mips - first);
        let view = TextureView::at_address(&self.desc, &view).unwrap();
        view.texture.words()
    }
}

/// The byte of the block at column `x` and row `y` of 16-byte blocks in a
/// 64 KiB tile of the console's order, its bits from bit 4 up: the vendor's
/// table, written out apart from the one `anaconda_texture::Order` holds.
fn in_tile(x: usize, y: usize) -> usize {
    let bits = [
        x,
        y,
        x >> 1,
        y >> 1,
        y >> 2,
        x >> 2,
        y >> 3,
        x >> 3,
        y >> 4,
        x >> 4,
        y >> 5,
        x >> 5,
    ];
    let place = |(n, bit): (usize, &usize)| (bit & 1) << (4 + n);
    bits.iter().enumerate().map(place).sum()
}

/// What this proves (docs/shader-draw-form.md §12.4 step 89): a texture the
/// title reads from its files into its own memory and views there reaches the
/// shaders. A dispatch reads, at the base level its T# names of a full chain
/// in the console's order, the title's blocks, in a tile, across tiles and in
/// the mip tail; bytes changed in place show after the title's next view of
/// it and not before; a block of BC1, BC3, BC4, BC5 and BC7 gives its texel;
/// and the programs of a draw and of a mesh draw read two of them, the mesh
/// waves' T# in a region past their first two (step 86). A dispatch that gets
/// a host list of its own after that draw (step 82) reads what was loaded for
/// it while the draw's was still open. Each is counted as loaded, and no
/// dispatch as a placeholder's. A dispatch that samples one at the level each
/// lane gives reads that level, and counts it (step 98), as does a draw or a
/// mesh draw whose vertex or pixel program samples one, whatever its levels;
/// a dispatch that loads its texels does not. On WARP.
#[test]
fn a_texture_streamed_into_title_memory_reaches_dispatches_and_draws() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let spare = [0; 3].map(Allocation::of);
    const BC1: u32 = 71;
    const BC3: u32 = 77;
    const BC4: u32 = 80;
    const BC5: u32 = 83;
    const BC7: u32 = 98;
    const BC5_SIDE: u32 = 512;
    const BC5_LEVELS: u16 = 10;
    const BLOCK_BYTES: usize = 16;
    const BLOCK_TEXELS: u32 = 4;
    const TILE_BLOCKS: usize = 64;
    /// Levels of it, where each starts, and how many texels apart its lanes
    /// read: the mip tail is first, its biggest level (2) in the tail's
    /// upper half, then the whole tiles. At these steps no two bits of a
    /// block's column or row agree in all lanes.
    const LEVELS: [(u32, usize, u32); 4] = [
        (0, 0x2_0000, 52),
        (1, 0x1_0000, 28),
        (3, 0x4000, 5),
        (4, 0x2000, 4),
    ];
    /// Tiles of it: the tail's, level 1's and level 0's four.
    const BC5_TILES: u32 = 6;

    // Every texel of a block is one colour, its column and its row, both
    // past its level; `turned` the other way round.
    let colour = |level: u32, x: u32, y: u32, turned: bool| {
        if turned { [y, x] } else { [x, y] }.map(|n| (n + 1 + level) as u8)
    };
    let blocks = |memory: &mut [u8], turned: bool| {
        for (level, start, _) in LEVELS {
            let across = (BC5_SIDE >> level) / BLOCK_TEXELS;
            for (x, y) in
                (0..across * across).map(|n| ((n % across) as usize, (n / across) as usize))
            {
                let tile =
                    y / TILE_BLOCKS * (across as usize).div_ceil(TILE_BLOCKS) + x / TILE_BLOCKS;
                let at = start + tile * TILE_BYTES + in_tile(x % TILE_BLOCKS, y % TILE_BLOCKS);
                let [red, green] = colour(level, x as u32, y as u32, turned);
                let mut block = [0; BLOCK_BYTES];
                block[..2].fill(red);
                block[BLOCK_BYTES / 2..][..2].fill(green);
                memory[at..][..BLOCK_BYTES].copy_from_slice(&block);
            }
        }
    };
    // One colour each: yellow, a blue of no alpha, red, white.
    let yellow = [0xe0, 0xff, 0xe0, 0xff, 0, 0, 0, 0];
    let blue = [0x1f, 0, 0x1f, 0, 0, 0, 0, 0];
    let white = (0x40 | ((1u128 << 58) - 1) << 7).to_le_bytes();
    let solid: [(u32, Vec<u8>, [f32; CHANNELS]); 4] = [
        (BC1, yellow.into(), [1.0, 1.0, 0.0, 1.0]),
        (BC3, [[0; 8], blue].concat(), [0.0, 0.0, 1.0, 0.0]),
        (
            BC4,
            vec![0xff, 0xff, 0, 0, 0, 0, 0, 0],
            [1.0, 0.0, 0.0, 1.0],
        ),
        (BC7, white.into(), [1.0; CHANNELS]),
    ];
    let mut chain = HostPages::new(BC5_TILES).unwrap();
    blocks(chain.bytes(), false);
    let singles = solid.each_ref().map(|(_, block, _)| {
        let mut memory = HostPages::new(1).unwrap();
        let blocks = memory.bytes().chunks_exact_mut(block.len());
        blocks.for_each(|b| b.copy_from_slice(block));
        memory
    });

    const DRAW: usize = 1;
    const SAMPLING_DRAW: usize = 2;
    const LEVEL_DRAW: usize = 3;
    /// The compute program [`LEVEL_TEXELS`]; [`TEXELS`] is 0.
    const LEVEL_TEXELS_PROGRAM: usize = 1;
    const MESH_IMAGES: usize = IMAGE_TABLE_AT + IMAGES_IN_TABLE;
    const DRAW_IMAGES: usize = MESH_IMAGES - IMAGE_SCENE_AT;
    /// A second table for [`TEXELS`], past what it leaves for the first.
    const SECOND_TABLE: usize = TEXELS_AT + TEXEL_LANES * CHANNELS * 4;
    // A program's loads made image_samples through the S# in s[16:19].
    let by_sample = |dword| match dword {
        0xf000_1f08 => 0xf080_0f08,
        0x000a_0028 | 0x000c_0428 | 0x000a_2a28 => dword | 4 << 21,
        _ => dword,
    };
    let sampling = |images| image_pixel(images).map(by_sample);
    // Run where the first's first channel is 0.
    let sampling_vertex: Vec<u32> =
        (once_stored(PAIR_FIRST.into(), DRAW_IMAGES, ZERO, VERTEX_FROM_SGPRS).into_iter())
            .map(by_sample)
            .collect();
    let described = Listed {
        pipelines: vec![
            mesh_pipeline_apart(FIRST_IN_A, &sampling(MESH_IMAGES)),
            pipeline_with(
                &lower_lane(&sampling_vertex, STEP_LIMIT),
                &lower_lane(&image_pixel(DRAW_IMAGES), STEP_LIMIT),
            ),
            pipeline_with(
                &lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT),
                &lower_lane(&sampling(DRAW_IMAGES), STEP_LIMIT),
            ),
            pipeline_launched(
                &lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT),
                &lower_lane_with(&level_pixel(DRAW_IMAGES), STEP_LIMIT, PIXEL_LAUNCH),
                &PixelLaunch {
                    barycentrics: PIXEL_LAUNCH.barycentrics,
                },
            ),
        ],
        asked: AtomicUsize::new(0),
    };
    let programs = [TEXELS, LEVEL_TEXELS]
        .map(|program| counts_of(program, &lower_compute(program, STEP_LIMIT), GROUP_THREADS));
    let scenes = [mesh::memory(None), scene()];
    let described = DrawsAndCounts(described, Programs(programs.into()));
    let listed = [MESH, DRAW, SAMPLING_DRAW, LEVEL_DRAW].into();
    let title = Title::of(&gpu, described, listed, |dwords| {
        for (scene, at) in scenes.iter().zip([0, IMAGE_SCENE_AT]) {
            dwords[at / 4..][..scene.dwords.len()].copy_from_slice(&scene.dwords);
        }
    });
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let write = |at: usize, words: &[u32]| {
        // SAFETY: inside the allocation, which lives as long as `title`;
        // the replayer has waited for its lists before `execute` returns.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr(),
                (table as *mut u32).add(at / 4),
                words.len(),
            )
        };
    };
    let loaded = Executed {
        dispatches_made: 1,
        dispatches_loaded: 1,
        ..Executed::default()
    };
    // What compute program `program` leaves of `t_sharp`, its first dword
    // `step`.
    let left = |program, t_sharp: [u32; T_BYTES / 4], step: u32| -> Vec<[f32; CHANNELS]> {
        write(TEXEL_STEP_AT, &[step]);
        write(IMAGES_IN_TABLE, &t_sharp);
        let executed = title.execute(&dispatch_list(program, Some(table), [1, 1, 1]));
        let samples = u64::from(program == LEVEL_TEXELS_PROGRAM);
        let want = Executed {
            dispatches_footprint_assumed: samples,
            ..loaded
        };
        assert_eq!(executed, want);
        let read = dwords_at(table + TEXELS_AT as u64, TEXEL_LANES * CHANNELS * 4);
        let texel = |texel: &[u32]| std::array::from_fn(|n| f32::from_bits(texel[n]));
        read.chunks_exact(CHANNELS).map(texel).collect()
    };
    // The texels the lanes load `step` texels apart through `t_sharp`.
    let read = |t_sharp, step| left(0, t_sharp, step);
    // A host may be a unit in the last place off.
    let steps = |texel: &[f32; CHANNELS]| texel.map(|c| (c * 255.0 * 4096.0).round() / 4096.0);
    let assert_blocks = |streamed: &Streamed, turned: bool| {
        for (level, _, step) in LEVELS {
            for (lane, texel) in read(streamed.t_sharp(level), step).iter().enumerate() {
                let [x, y] = [lane % 8, lane / 8].map(|n| n as u32 * step / BLOCK_TEXELS);
                let [red, green] = colour(level, x, y, turned).map(f32::from);
                let want = [red, green, 0.0, 255.0];
                assert_eq!(steps(texel), want, "level {level}, lane {lane}");
            }
        }
    };
    let streamed = Streamed::of(BC5, BC5_SIDE, BC5_LEVELS, &chain);
    streamed.view(&title);
    assert_blocks(&streamed, false);
    blocks(chain.bytes(), true);
    assert_blocks(&streamed, false);
    streamed.view(&title);
    assert_blocks(&streamed, true);

    // Eight lanes across each of the first eight levels.
    let sampled = left(
        LEVEL_TEXELS_PROGRAM,
        streamed.t_sharp(0),
        (1.0f32 / 8.0).to_bits(),
    );
    for (level, ..) in LEVELS {
        let apart = (BC5_SIDE >> level) / BLOCK_TEXELS;
        for x in 0..8 {
            let [red, green] = colour(level, x * apart / 8, level * apart / 8, true).map(f32::from);
            let texel = &sampled[(8 * level + x) as usize];
            let want = [red, green, 0.0, 255.0];
            assert_eq!(steps(texel), want, "level {level}, lane {x} across");
        }
    }

    // Two blocks a side: the draws read texel (3, 4).
    let singles: Vec<Streamed> = (solid.iter().zip(&singles))
        .map(|(&(format, ..), memory)| Streamed::of(format, 2 * BLOCK_TEXELS, 1, memory))
        .collect();
    for (streamed, (format, _, colour)) in singles.iter().zip(&solid) {
        streamed.view(&title);
        let read = read(streamed.t_sharp(0), 0);
        assert!(
            read.iter().all(|texel| texel == colour),
            "format {format}: {read:?}"
        );
    }

    let counted = |executed: &Executed| {
        [
            executed.draws_made,
            executed.draws_loaded,
            executed.draws_footprint_assumed,
        ]
    };
    // An image_sample is given a T# of several levels, and stops where no
    // footprint chooses among them, as at the same texel in each pixel.
    let scene_at = title.host as u64 + IMAGE_SCENE_AT as u64;
    for (t_sharp, stops) in [(streamed.t_sharp(0), true), (singles[0].t_sharp(0), false)] {
        write(IMAGES_IN_TABLE, &[t_sharp; 2].concat());
        let executed = title.execute(&list(SAMPLING_DRAW, 0, scene_at, 3, true));
        assert_eq!(counted(&executed), [1; 3], "{executed:?}");
        assert_eq!(executed.stops_reached > 0, stops);
    }

    let clear = [CLEAR.to_bits(); CHANNELS];
    let drawn = |list: &Recording, sampled: u64| {
        let executed = title.execute(list);
        assert_eq!(
            (counted(&executed), executed.stops_reached),
            ([1, 1, sampled], 0),
            "{executed:?}"
        );
        let target = title.heaps().host_target(RESOURCE).expect("a host target");
        Readback::of(&gpu, &target)
    };
    // The coordinates are the pixel's place in clip space, so the image lies
    // twice across the target each way: of 512 texels at level 0, a pixel
    // covers one at level 4, and level 3 is where the bias leads. The second
    // T#'s base level is not the texture's.
    const NEAREST: u32 = 4;
    assert_eq!(2 * (BC5_SIDE >> NEAREST), SIDE);
    write(
        IMAGES_IN_TABLE,
        &[streamed.t_sharp(0), streamed.t_sharp(1)].concat(),
    );
    let pixels = drawn(&list(LEVEL_DRAW, 0, scene_at, 3, true), 1);
    let mut inside = 0;
    for (n, got) in (0u32..).zip(&pixels).filter(|(_, got)| **got != clear) {
        // From the top, as v falls.
        let place = [n % SIDE, SIDE - 1 - n / SIDE].map(|at| (2 * at + 1) as f32 / SIDE as f32);
        let want = [NEAREST, NEAREST - 1].map(|level| {
            let side = BC5_SIDE >> level;
            let [x, y] = place.map(|at| (at * side as f32) as u32 % side / BLOCK_TEXELS);
            colour(level, x, y, true).map(u32::from)
        });
        let got = got.map(|c| (f32::from_bits(c) * 255.0).round() as u32);
        assert_eq!(got, *want.as_flattened(), "pixel {n}");
        inside += 1;
    }

    // The pixel program reads blue's second and third channels, and
    // yellow's third and fourth.
    write(
        IMAGES_IN_TABLE,
        &[singles[1].t_sharp(0), singles[0].t_sharp(0)].concat(),
    );
    let colour = [0.0f32, 1.0, 0.0, 1.0].map(f32::to_bits);
    let corner = [0, 1, 2].map(|n| vertex(&scenes[1], n * VERTEX_BYTES).0);
    // Its vertex program samples, its pixel program loads.
    let triangle = drawn(&list(DRAW, 0, scene_at, 3, true), 1);
    assert!(triangle_drawn(&triangle, SIDE, &corner, colour, clear) > 0);
    let same = triangle.iter().filter(|pixel| **pixel != clear).count();
    assert_eq!(inside, same, "each pixel of the triangle sampled");
    let apart = clear_of_title(&title, &spare);
    apart.commit(title.heaps());
    let apart_t_sharp = singles[0].t_sharp(0);
    // SAFETY: the allocation is not yet shared.
    unsafe {
        std::ptr::copy_nonoverlapping(apart_t_sharp.as_ptr(), apart.0.cast(), apart_t_sharp.len())
    };
    let meshes = mesh_list_apart(&title, table, apart);
    let corners: Vec<_> = (meshlets(&scenes[0]).iter())
        .flat_map(|meshlet| triangles(meshlet.as_ref().unwrap(), &scenes[0]))
        .collect();
    let expected: Vec<_> = corners.iter().map(|(c, _)| (&c[..], colour)).collect();
    let drawn_whole = |pixels: &[[u32; CHANNELS]]| {
        let inside = triangles_drawn(pixels, SIDE, &expected, clear);
        assert!(inside.iter().all(|n| *n > 0), "{inside:?}");
    };
    drawn_whole(&drawn(&meshes, 1));

    // The dispatch writes the region the mesh draw reads.
    let second = table + SECOND_TABLE as u64;
    write(SECOND_TABLE + TEXEL_STEP_AT, &[0]);
    write(SECOND_TABLE + IMAGES_IN_TABLE, &singles[2].t_sharp(0));
    singles[0].view(&title);
    singles[2].view(&title);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&[&meshes, &dispatch_list(0, Some(second), [1; 3])]);
    assert_eq!(counted(&executed), [1; 3], "{executed:?}");
    assert_eq!(
        [executed.dispatches_made, executed.dispatches_loaded],
        [1; 2]
    );
    assert_eq!(executed.stops_reached, 0, "{executed:?}");
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 4,
        "two host lists, and the copies of two loads"
    );
    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    drawn_whole(&Readback::of(&gpu, &target));
    let texels = dwords_at(second + TEXELS_AT as u64, TEXEL_LANES * CHANNELS * 4);
    let red = solid[2].2.map(f32::to_bits);
    assert!(texels.chunks_exact(CHANNELS).all(|texel| texel == red));
}

/// [`TEXELS`], but lane `l` reads the texel at x and y = `l % 8` times the
/// table's first dword, of slice `l / 8` of an array.
fn slice_texels() -> Vec<u32> {
    let words = TEXELS.iter().flat_map(|&word| match word {
        0x2c04_0083 => vec![0x2c06_0083], // v_lshrrev_b32_e32 v3, 3, v0
        0xd569_0002 => vec![0x7e04_0301], // v_mov_b32_e32 v2, v1
        0x0000_1502 => vec![],
        // image_load v[4:7], v[1:3], s[40:47] dmask:0xf 2D_ARRAY unorm
        0xf000_1f08 => vec![0xf000_1f28],
        word => vec![word],
    });
    words.collect()
}

/// What this proves (docs/shader-draw-form.md §12.4 step 139): the textures
/// the title lays in its own memory and views there reach a dispatch: the
/// slices of an array and the faces of its cubes, each from the first the T#
/// names on, at a later mip level too; a 2D view of an array, of its first
/// slice; the levels of a texture in the title's own rows; and the three
/// channels of an R9G9B9E5_SHAREDEXP texel and the four numbers of an
/// R8G8B8A8_UINT one. On WARP.
#[test]
fn slices_cubes_and_rows_viewed_in_title_memory_reach_a_dispatch() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const RGBA8: u32 = 28;
    const RGBA8_UINT: u32 = 30;
    const R32_FLOAT: u32 = 41;
    const R9G9B9E5: u32 = 67;
    /// The host's rows, and the title's own.
    const ROWS: [u32; 2] = [0, 0x100];
    const CUBE: u32 = 9;
    const CUBE_ARRAY: u32 = 10;
    const MEMORY_TILES: u32 = 4;
    // Each dword of title memory is a texel of its own.
    let texel = |format: u32, n: u32| match format {
        R32_FLOAT => (n as f32).to_bits(),
        RGBA8 | RGBA8_UINT => (n + 1).wrapping_mul(0x0102_0305),
        _ => n.wrapping_mul(0x9e37_79b9),
    };
    let channels = |format: u32, texel: u32| match format {
        R32_FLOAT => [f32::from_bits(texel), 0.0, 0.0, 1.0],
        RGBA8 => texel.to_le_bytes().map(|byte| f32::from(byte) / 255.0),
        RGBA8_UINT => texel.to_le_bytes().map(f32::from),
        _ => {
            let unit = 2f32.powi((texel >> 27) as i32 - 24);
            let [r, g, b] = [0, 9, 18].map(|at| (texel >> at & 0x1ff) as f32 * unit);
            [r, g, b, 1.0]
        }
    };
    let programs = [TEXELS, &slice_texels()]
        .map(|program| counts_of(program, &lower_compute(program, STEP_LIMIT), GROUP_THREADS));
    let title = Title::of(&gpu, Programs(programs.into()), BTreeSet::new(), |_| ());
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let mut memory = HostPages::new(MEMORY_TILES).unwrap();
    let address = memory.at() as u64;

    let array = |levels, slices| (Shape::Layers, None, levels, slices);
    let cubes = |dimension, slices| (Shape::Layers, Some(dimension), [0, 1], slices);
    let plane = |levels| (Shape::Plane, None, levels, [0, 1]);
    // A texture's format, sides, slices, levels and layout; its views, each a
    // shape, a cube's dimension, its levels and its slices; and the slices the
    // lanes then read.
    for (format, sides, (slices, mips), layout, views) in [
        (
            RGBA8,
            [1, 1],
            (12, 1),
            ROWS[0],
            vec![
                (array([0, 1], [0, 12]), 0..8),
                (array([0, 1], [5, 7]), 5..12),
                (cubes(CUBE, [0, 0]), 0..6),
                (cubes(CUBE_ARRAY, [6, 1]), 6..12),
                (plane([0, 1]), 0..1),
            ],
        ),
        (
            RGBA8_UINT,
            [1, 1],
            (6, 1),
            ROWS[1],
            vec![(cubes(CUBE, [0, 0]), 0..6), (plane([0, 1]), 0..1)],
        ),
        (
            R32_FLOAT,
            [128, 72],
            (1, 7),
            ROWS[1],
            [0, 1, 3].map(|at| (plane([at, 7 - at]), 0..1)).into(),
        ),
        (
            R9G9B9E5,
            [64, 32],
            (3, 2),
            ROWS[0],
            vec![(array([1, 1], [1, 2]), 1..3), (plane([0, 1]), 0..1)],
        ),
    ] {
        let dwords = memory.bytes().chunks_exact_mut(4);
        for (n, dword) in (0..).zip(dwords) {
            dword.copy_from_slice(&texel(format, n).to_le_bytes());
        }
        let desc = shaped_desc(format, Shape::Layers, slices, mips);
        let desc = laid_out_desc(desc, sides, layout);
        title.heaps().texture_viewed(&Viewed {
            resource: 0,
            address,
            desc: desc.clone().try_into().unwrap(),
        });
        let texels_of = |level: u32| sides.map(|side| side >> level);
        let level_texels = |level| texels_of(level).iter().product::<u32>();
        let slice_texels: u32 = (0..mips.into()).map(level_texels).sum();
        for ((shape, cube, levels, of), read) in views {
            let view = shaped_view_desc(format, shape, levels, of);
            let view = match cube {
                Some(dimension) => with(view, DIMENSION, dimension),
                None => view,
            };
            let view = TextureView::at_address(&desc, &at_address(view, address)).unwrap();
            let [width, height] = texels_of(levels[0]);
            // As far apart as the image's shorter side lets eight lie.
            let step = width.min(height) / 8;
            let t_sharp = view.texture.words();
            for (at, words) in [(TEXEL_STEP_AT, &[step][..]), (IMAGES_IN_TABLE, &t_sharp)] {
                let to = (table + at as u64) as *mut u32;
                // SAFETY: inside the allocation, which no list now uses.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
            }
            let program = usize::from(shape == Shape::Layers);
            let executed = title.execute(&dispatch_list(program, Some(table), [1, 1, 1]));
            let want = Executed {
                dispatches_made: 1,
                dispatches_loaded: 1,
                ..Executed::default()
            };
            assert_eq!(executed, want);
            let left = dwords_at(table + TEXELS_AT as u64, TEXEL_LANES * CHANNELS * 4);
            let level_at: u32 = (0..levels[0]).map(level_texels).sum();
            for (lane, got) in (0..).zip(left.chunks_exact(CHANNELS)) {
                // Each eight lanes are a row of the 2D program's texels, and a
                // slice of the array's.
                let (x, eight) = (lane % 8 * step, lane / 8);
                let (slice, y) = match shape {
                    Shape::Plane => (read.start, eight * step),
                    _ => (read.start + eight, x),
                };
                if !read.contains(&slice) {
                    continue;
                }
                let at = slice * slice_texels + level_at + y * width + x;
                let want = channels(format, texel(format, at));
                let got = [0, 1, 2, 3].map(|c| match format {
                    RGBA8_UINT => got[c] as f32,
                    _ => f32::from_bits(got[c]),
                });
                // A host may be a unit in the last place off for a byte.
                let close = (want.iter().zip(got)).all(|(want, got)| (want - got).abs() < 1e-6);
                assert!(
                    close,
                    "format {format}, {view:?}: slice {slice}, lane {lane}: {got:?}, not {want:?}"
                );
            }
        }
    }
}

/// Loads into the eight SGPRs from `first` on, for each `(first, byte)` of
/// `loads`, the T# off the view heap, its low half in s6, at the index in
/// byte `byte` of the block whose V# is first in the table whose low half is
/// in s4; synthetic encodings.
#[rustfmt::skip]
fn indexed_t_sharps(loads: &[(u32, usize)]) -> Vec<u32> {
    let mut program = vec![
        0xbe85_0380, // s_mov_b32 s5, 0
        0xbe87_0380, // s_mov_b32 s7, 0
        0xf408_0e02, 0xfa00_0000, // s_load_dwordx4 s[56:59], s[4:5], 0x0
    ];
    for &(first, byte) in loads {
        program.extend([
            0xf420_0f1c, 0xfa00_0000 | byte as u32, // s_buffer_load_dword s60, s[56:59], byte
            0x8f3c_853c, // s_lshl_b32 s60, s60, 5
            0xf40c_0003 | first << 6, 0x7800_0000, // s_load_dwordx8 s[first..], s[6:7], s60
        ]);
    }
    program
}

/// What this proves (docs/shader-draw-form.md §12.4 step 108): a mesh stage
/// and the pixel stage of its draw read textures whose T#s they load off the
/// bound view heap, in a commit of its own, at indexes a block in memory
/// holds, each draw at the indexes there when it is made. When a dispatch of
/// the same execute writes the mesh's index, or the pixel's, after the host
/// read it, the T#s the lanes then load are another texture's, and they stop
/// before they read it: the draw leaves no colour. On WARP.
#[test]
fn a_mesh_draw_reads_textures_off_the_view_heap_at_indexes_in_a_block() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let spare = [0; 3].map(Allocation::of);
    // A block of each format is one colour: yellow, a blue of no alpha and
    // white.
    const BC1: u32 = 71;
    const BC3: u32 = 77;
    let yellow = [0xe0, 0xff, 0xe0, 0xff, 0, 0, 0, 0];
    let blue = [0, 0, 0, 0, 0, 0, 0, 0, 0x1f, 0, 0x1f, 0, 0, 0, 0, 0];
    let white = [0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
    let solid: [(u32, &[u8]); 3] = [(BC1, &yellow), (BC3, &blue), (BC1, &white)];
    let memory = solid.map(|(_, block)| {
        let mut memory = HostPages::new(1).unwrap();
        let blocks = memory.bytes().chunks_exact_mut(block.len());
        blocks.for_each(|b| b.copy_from_slice(block));
        memory
    });
    /// Where the block lies past its table, its bytes, and where in it the
    /// indexes are of the mesh program's texture, which is the pixel's
    /// second too, and of the pixel's first, each where a table can start.
    const BLOCK_AT: usize = 0x40;
    const BLOCK_BYTES: u32 = 0x60;
    const MESH_INDEX: usize = 0x20;
    const PIXEL_INDEX: usize = 0x40;
    // Its waves run only when the texel's first channel is 1.
    let gated = once_stored(0, 0, FIRST_IN_A, MESH_GROUP);
    let mesh = [&indexed_t_sharps(&[(40, MESH_INDEX)]), &gated[2..]].concat();
    let loads = indexed_t_sharps(&[(40, PIXEL_INDEX), (48, MESH_INDEX)]);
    let pixel = [&loads[..], &image_pixel(0)[4..]].concat();
    let pixel = lower_lane_with(&pixel, STEP_LIMIT, WIDE_LANE);
    let view = SourceKind::View { parameter: 0 };
    let table = SourceKind::Table { parameter: 1 };
    let sources = [
        (0, view),
        (PAIR_FIRST, view),
        (4, table),
        (6, SourceKind::ViewHeap),
    ]
    .map(|(first, kind)| Source { first, kind });
    let slots: [&[(u8, u16)]; 2] = [&[(1, 0)], &[(1, 0)]];
    let described = Listed {
        pipelines: vec![mesh_pipeline_of(&mesh, &pixel, sources.into(), slots)],
        asked: AtomicUsize::new(0),
    };
    let images = described.pipelines[0].images.map(<[_]>::len);
    assert_eq!(images, [1, 2], "each T# is followed");
    let scene = mesh::memory(None);
    let described = DrawsAndCounts(described, counts());
    let title = Title::of(&gpu, described, [MESH].into(), |dwords| {
        dwords[..scene.dwords.len()].copy_from_slice(&scene.dwords);
    });
    let table = title.host as u64 + IMAGE_TABLE_AT as u64;
    let block = table + BLOCK_AT as u64;
    write_table(table, &[raw_record(block, BLOCK_BYTES)]);
    let heap = clear_of_title(&title, &spare);
    heap.commit(title.heaps());
    let streamed = [0, 1, 2].map(|n| Streamed::of(solid[n].0, 8, 1, &memory[n]));
    /// Each texture's index, and the one a dispatch leaves in its place,
    /// where the heap holds the other's T#.
    const YELLOW: u32 = 5;
    const BLUE: u32 = 6;
    const WHITE: u32 = 7;
    let held = [
        (YELLOW, 0),
        (BLUE, 1),
        (WHITE, 2),
        (YELLOW + GROUP_LANES, 2),
        (BLUE + GROUP_LANES, 0),
    ];
    for (index, n) in held {
        let mut record = [0; DESCRIPTOR_BYTES];
        let words = streamed[n].t_sharp(0);
        for (to, word) in record.chunks_exact_mut(4).zip(words) {
            to.copy_from_slice(&word.to_le_bytes());
        }
        write_heap_record_at(heap.address(), index, record);
    }
    streamed.iter().for_each(|streamed| streamed.view(&title));
    let write_index = |byte: usize, index: u32| {
        // SAFETY: inside the allocation, which lives as long as `title`; the
        // replayer has waited for its lists before `execute` returns.
        unsafe { ((block + byte as u64) as *mut u32).write_volatile(index) };
    };

    let bound = Command::GraphicsRootTable {
        index: 1,
        handle: table,
    };
    let mut meshes = mesh_list_of(title.host as u64, &[], bound);
    meshes.push(Command::DescriptorHeaps {
        ids: [Some(1), None],
        view_heap: Some(ViewHeap {
            start: heap.address(),
            bytes: ALLOCATION_BYTES as u64,
        }),
    });
    meshes.push(Command::DispatchMesh {
        x: FIRST_GROUP + GROUPS,
        y: 1,
        z: 1,
    });
    let clear = [CLEAR.to_bits(); CHANNELS];
    let corners: Vec<_> = (meshlets(&scene).iter())
        .flat_map(|meshlet| triangles(meshlet.as_ref().unwrap(), &scene))
        .collect();
    // Blue's second and third channels, then the third and fourth of the
    // texture the mesh program reads.
    for (index, third) in [(YELLOW, 0.0f32), (WHITE, 1.0)] {
        write_index(MESH_INDEX, index);
        write_index(PIXEL_INDEX, BLUE);
        let executed = title.execute(&meshes);
        assert_eq!(executed.draws_made, 1, "{executed:?}");
        assert_eq!(executed.stops_reached, 0, "{executed:?}");
        let colour = [0.0, 1.0, third, 1.0].map(f32::to_bits);
        let expected: Vec<_> = corners.iter().map(|(c, _)| (&c[..], colour)).collect();
        let inside = triangles_drawn(&target_pixels(&gpu, &title), SIDE, &expected, clear);
        assert!(inside.iter().all(|n| *n > 0), "{inside:?}");
    }

    // The mesh program's T# and the pixel's two, at each draw.
    let timed = title.heaps().counters().unwrap().t_sharps.unwrap();
    assert_eq!(timed.count, 2 * 3);

    for byte in [MESH_INDEX, PIXEL_INDEX] {
        write_index(MESH_INDEX, YELLOW);
        write_index(PIXEL_INDEX, BLUE);
        let writes = count_list(Some(block + byte as u64), [1, 1, 1]);
        let executed = title.execute_all(&[&writes, &meshes]);
        let made = (executed.dispatches_made, executed.draws_made);
        assert_eq!(made, (1, 1), "{executed:?}");
        assert!(executed.stops_reached > 0, "{executed:?}");
        let pixels = target_pixels(&gpu, &title);
        assert!(
            pixels.iter().all(|pixel| *pixel == clear),
            "index at {byte}"
        );
    }
}

/// `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT`, which the title closes an
/// argument buffer to after the pass that writes it.
const INDIRECT_ARGUMENT: u32 = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;

/// Pushes on `r` a buffer barrier call of one record on the buffer at
/// `buffer`, from access `before` to `after`, kept as the api keeps it.
fn push_buffer_barrier(r: &mut Recording, buffer: u64, [before, after]: [u32; 2]) {
    let entry = BufferEntry {
        address: buffer,
        access: [before, after],
    };
    let entries = r.copy(&entry.to_bytes()).unwrap();
    r.push(Command::BufferBarrier {
        records: 1,
        entries,
    });
}

/// [`count_list`], its dispatch between barriers that open the buffer at
/// `buffer` for unordered access and close it to indirect argument
/// access, as the title brackets the passes that write its counts.
fn writing_list(table: Option<u64>, groups: [u32; 3], buffer: u64) -> Recording {
    let direct = count_list(table, groups);
    let mut r = Recording::new();
    let (dispatch, bind) = direct.commands().split_last().unwrap();
    bind.iter().for_each(|&command| r.push(command));
    push_buffer_barrier(&mut r, buffer, [0, ACCESS_UNORDERED_ACCESS]);
    r.push(*dispatch);
    push_buffer_barrier(&mut r, buffer, [ACCESS_UNORDERED_ACCESS, INDIRECT_ARGUMENT]);
    r
}

/// Where the indirect dispatch's own count lies, apart from the count its
/// argument is.
const SECOND_COUNT_AT: usize = COUNT_AT + 0x40;

/// What this proves (compute replay plan C6, C7): a dispatch writes its
/// count, 64 for each of its groups, as x of an argument whose y and z
/// are 1, and an indirect dispatch later in the same execute reads that
/// argument after the host has waited for the first and runs that many
/// groups: its own count is 64 times the first's. One wait, and two host
/// lists. When the writer is refused (no table bound, so its writes are
/// not known), the argument is read past it and counted
/// (docs/shader-draw-form.md §12.4 step 47); under the old rule it is
/// stale: the indirect dispatch is refused by name, not read, and writes
/// nothing.
#[test]
fn an_indirect_dispatch_runs_the_groups_a_dispatch_before_it_wrote() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title_under = |old_rule: bool| {
        Title::of_rule(&gpu, counts(), BTreeSet::new(), old_rule, |dwords| {
            dwords.fill(UNTOUCHED);
            dwords[COUNT_AT / 4..][..3].copy_from_slice(&[0, 1, 1]);
            dwords[SECOND_COUNT_AT / 4] = 0;
        })
    };
    let title = title_under(false);
    let dword = |title: &Title, at: usize| {
        // SAFETY: inside the allocation, which lives as long as `title`;
        // the replayer has waited for its lists before `execute` returns.
        unsafe { *title.host.cast::<u32>().add(at / 4) }
    };
    let indirect_after = |title: &Title, writer: bool| {
        let buffer = title.host as u64 + COUNT_AT as u64;
        let mut r = writing_list(writer.then_some(buffer), [1, 1, 1], buffer);
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: title.host as u64 + SECOND_COUNT_AT as u64,
        });
        let index = r.commands().len();
        r.push(Command::DispatchIndirect {
            arguments: 0,
            offset: 0,
        });
        let argument = Argument {
            at: buffer,
            buffer,
            writer: Writer::Barrier,
        };
        r.set_arguments(vec![(index, argument)]);
        r
    };
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute(&indirect_after(&title, true));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 2,
            dispatches_indirect_assumed: 1,
            indirect_flushes: 1,
            ..Executed::default()
        }
    );
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 2,
        "the writer's list, then the reader's"
    );
    assert_eq!(waits_inside(&title), 1);
    assert_eq!(dword(&title, COUNT_AT), GROUP_LANES, "the argument's x");
    assert_eq!(dword(&title, SECOND_COUNT_AT), GROUP_LANES * GROUP_LANES);

    // The writer refused: its writes are not known and its tables showed
    // no view, so the argument is read past it, counted.
    let executed = title.execute(&indirect_after(&title, false));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(executed.dispatches_refused.of(Unresolved::RootTable), 1);
    let why = Unresolved::ComputeIndirectStale;
    assert_eq!(executed.dispatches_refused.of(why), 0, "{executed:?}");
    assert_eq!(executed.seen_past_unknown_reads, 1);

    // Under the old rule the argument is stale and nothing reads it.
    let title = title_under(true);
    let before = dword(&title, SECOND_COUNT_AT);
    let executed = title.execute(&indirect_after(&title, false));
    assert_eq!(executed.dispatches_made, 0);
    assert_eq!(executed.dispatches_refused.of(Unresolved::RootTable), 1);
    let why = Unresolved::ComputeIndirectStale;
    assert_eq!(executed.dispatches_refused.of(why), 1, "{executed:?}");
    assert_eq!(executed.indirect_flushes, 0);
    assert_eq!(
        dword(&title, SECOND_COUNT_AT),
        before,
        "a refused dispatch writes nothing"
    );
}

/// What this proves (docs/shader-draw-form.md §12.4 step 23): an execute
/// returns once its list is submitted, and the next execute first waits
/// for it (`Replayer::settle`): an indirect dispatch there reads, in place,
/// the argument the first execute's dispatch wrote, and runs that many
/// groups. The first execute is not settled by the test.
#[test]
fn the_next_execute_reads_what_an_unsettled_execute_wrote() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::of(&gpu, counts(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        dwords[COUNT_AT / 4..][..3].copy_from_slice(&[0, 1, 1]);
        dwords[SECOND_COUNT_AT / 4] = 0;
    });
    let buffer = title.host as u64 + COUNT_AT as u64;
    let writer = writing_list(Some(buffer), [1, 1, 1], buffer);
    let first = title.heaps().execute(&[&writer]);
    assert_eq!(first.dispatches_made, 1, "{first:?}");

    let bound = count_list(Some(title.host as u64 + SECOND_COUNT_AT as u64), [1, 1, 1]);
    let mut reader = Recording::new();
    let (_, bind) = bound.commands().split_last().unwrap();
    bind.iter().for_each(|&command| reader.push(command));
    let index = reader.commands().len();
    reader.push(Command::DispatchIndirect {
        arguments: 0,
        offset: 0,
    });
    let argument = Argument {
        at: buffer,
        buffer,
        writer: Writer::Barrier,
    };
    reader.set_arguments(vec![(index, argument)]);
    let second = title.execute(&reader);
    assert_eq!(second.dispatches_made, 1, "{second:?}");
    assert_eq!(second.indirect_flushes, 0, "the settle waited, not a flush");
    // SAFETY: inside the allocation, which lives as long as `title`;
    // `execute` settled both lists.
    let dword = |at: usize| unsafe { *title.host.cast::<u32>().add(at / 4) };
    assert_eq!(dword(COUNT_AT), GROUP_LANES, "the argument's x");
    assert_eq!(dword(SECOND_COUNT_AT), GROUP_LANES * GROUP_LANES);
}

/// What this proves (compute replay plan C6): an indirect mesh dispatch
/// whose argument buffer a made dispatch had open, in an earlier list of
/// the same execute, is read only after the host waited for that
/// dispatch, and draws the groups its argument holds as the direct
/// dispatch draws them.
#[test]
fn an_indirect_mesh_dispatch_after_a_made_dispatch_waits_and_draws() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let scene = mesh::memory(None);
    let described = DrawsAndCounts(mesh_described(), counts());
    let title = Title::of(&gpu, described, [MESH].into(), |dwords| {
        dwords[..scene.dwords.len()].copy_from_slice(&scene.dwords);
        dwords[ARGUMENT_AT / 4..][..3].copy_from_slice(&[FIRST_GROUP + GROUPS, 1, 1]);
        dwords[SECOND_COUNT_AT_MESH / 4] = 0;
    });
    let direct = title.execute(&mesh_list(title.host as u64, FIRST_GROUP + GROUPS));
    assert_eq!(direct.draws_made, 1);
    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    let pixels = Readback::of(&gpu, &target);

    let argument = argument(&title, Writer::Barrier);
    let count = title.host as u64 + SECOND_COUNT_AT_MESH as u64;
    let writer = writing_list(Some(count), [1, 1, 1], argument.buffer);
    let indirect = Command::DispatchMeshIndirect {
        arguments: 0,
        offset: 0,
        buffer: argument.buffer,
    };
    let mut read = mesh_list_ending(title.host as u64, indirect);
    let index = read.commands().len() - 1;
    read.set_arguments(vec![(index, argument)]);
    let executed = title.execute_all(&[&writer, &read]);
    assert_eq!(executed.dispatches_made, 1);
    assert_eq!(executed.draws_made, 1, "{executed:?}");
    assert_eq!(executed.draws_refused.total(), 0);
    assert_eq!(executed.draws_mesh_indirect_assumed, 1);
    assert_eq!(executed.indirect_flushes, 1);
    assert_eq!(Readback::of(&gpu, &target), pixels);
    // SAFETY: inside the allocation; the replayer waited for its lists.
    let written = unsafe { *title.host.cast::<u32>().add(SECOND_COUNT_AT_MESH / 4) };
    assert_eq!(written, GROUP_LANES, "the dispatch ran");

    // The open list has no room for one more draw: the wait submits it, so
    // the indirect draw starts a list of its own and splits none (§12.4
    // step 111).
    let direct = mesh_list(title.host as u64, FIRST_GROUP + GROUPS);
    let mut full = vec![&direct; HANG_PIECES_LOGGED - 1];
    full.insert(0, &writer);
    full.push(&read);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&full);
    assert_eq!(executed.draws_made, HANG_PIECES_LOGGED as u64);
    assert_eq!(executed.indirect_flushes, 1, "{executed:?}");
    assert_eq!(gpu.queue().timeline().sent(), sent + 2);
    assert_eq!(Readback::of(&gpu, &target), pixels);
}

/// Where the mesh test's dispatch writes its count: past the argument at
/// [`ARGUMENT_AT`], inside the allocation.
const SECOND_COUNT_AT_MESH: usize = ARGUMENT_AT + 0x40;

/// Groups of a [`TABLE_STORES`] dispatch, and the bytes of each thread's
/// element: its root constant.
const STORE_GROUPS: u32 = 16;
const STORE_STRIDE: u32 = 32;
/// The bytes the dispatch's buffer holds: one element a thread.
const STORE_BYTES: usize = (STORE_GROUPS * GROUP_LANES * STORE_STRIDE) as usize;
/// Where the table lies in the title's allocation.
const STORE_TABLE_AT: usize = 0x100;
/// Each buffer dword before the dispatch.
const STORE_PATTERN: u32 = 0x0bad_f00d;
/// The bytes of an [`Allocation`]: room for the stored buffer.
const ALLOCATION_BYTES: usize = 1 << 16;

/// A host allocation of [`ALLOCATION_BYTES`], each dword one value, to be
/// committed as title memory; freed on drop, so made before the heaps
/// that hold it.
struct Allocation(*mut std::ffi::c_void);

impl Allocation {
    fn of(fill: u32) -> Allocation {
        // SAFETY: a fresh allocation, released in `drop`.
        let host = unsafe {
            VirtualAlloc(
                None,
                ALLOCATION_BYTES,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!host.is_null());
        let allocation = Allocation(host);
        allocation.fill(fill);
        allocation
    }

    /// Sets each dword to `fill`, while no list the replayer has not
    /// finished with uses it.
    fn fill(&self, fill: u32) {
        // SAFETY: the allocation is ALLOCATION_BYTES long, and the
        // replayer has waited for its lists before `execute` returns.
        unsafe { std::slice::from_raw_parts_mut(self.0.cast::<u32>(), ALLOCATION_BYTES / 4) }
            .fill(fill);
    }

    fn address(&self) -> u64 {
        self.0 as u64
    }

    /// Commits it as title memory to `heaps`.
    fn commit(&self, heaps: &TitleHeaps) {
        heaps
            .commit(self.address(), ALLOCATION_BYTES as u64)
            .unwrap();
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: the allocation made in `of`, no longer used.
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) }.unwrap();
    }
}

/// `bytes` dwords at `address`, which the replayer has finished with.
fn dwords_at(address: u64, bytes: usize) -> Vec<u32> {
    // SAFETY: a live allocation of the test's; the replayer has waited for
    // its lists before `execute` returns.
    unsafe { std::slice::from_raw_parts(address as *const u32, bytes / 4).to_vec() }
}

/// Writes `dwords` at `address`, in a test's allocation the replayer has
/// finished with.
fn write_dwords(address: u64, dwords: &[u32]) {
    // SAFETY: the allocation holds them there.
    unsafe { std::ptr::copy_nonoverlapping(dwords.as_ptr(), address as *mut u32, dwords.len()) };
}

/// [`TABLE_STORES`]' entry as program 0, its launch map a table at s4 and
/// one root constant at s5, its rows naming table 0's `slots`.
fn stores(slots: Vec<(u8, u16)>) -> Counts {
    table_stores(TABLE_STORES, slots)
}

/// As [`stores`], with the program storing through the buffer descriptor
/// in each of table slots `read` in turn ([`table_stores_through`]).
fn stores_through(read: &[u16], slots: Vec<(u8, u16)>) -> Counts {
    let offsets: Vec<u32> = read
        .iter()
        .map(|&slot| u32::from(slot) * DESCRIPTOR_BYTES as u32)
        .collect();
    table_stores(&table_stores_through(&offsets), slots)
}

/// `program`, of [`TABLE_STORES`]' launch, as program 0: a table at s4
/// and one root constant at s5, its rows naming table 0's `slots`.
fn table_stores(program: &[u32], slots: Vec<(u8, u16)>) -> Counts {
    let launch = StageMap {
        user_sgprs: TABLE_STORES_USER_SGPRS,
        sources: vec![
            Source {
                first: TABLE_STORES_TABLE_SGPR,
                kind: SourceKind::Table { parameter: 0 },
            },
            Source {
                first: TABLE_STORES_CONSTANT_SGPR,
                kind: SourceKind::Constants {
                    parameter: 1,
                    count: 1,
                },
            },
        ],
    };
    lowered_program(program, launch, slots)
}

/// `program`'s entry as program 0, with its launch map and its rows
/// naming table 0's `slots`.
fn lowered_program(program: &[u32], launch: StageMap, slots: Vec<(u8, u16)>) -> Counts {
    let lowered = lower_compute(program, STEP_LIMIT);
    Counts(ComputeProgram {
        hlsl: lowered.compute_waves(GROUP_THREADS).unwrap(),
        launch,
        table_slots: slots,
        images: lowered.images().to_vec(),
        program: program.to_vec(),
        wave_dwords: lowered.layout.wave_dwords(),
        waves_a_group: 1,
        stop_names: draw_stop_names(lowered.stops()),
        not_given_stops: not_given_stop_slots(lowered.stops()),
        shape_image: lowered.shape_image().0.to_vec(),
        shape_rows: lowered.shape_image().1,
        group: GROUP_THREADS.into(),
        step_limit: STEP_LIMIT,
        dumped: false,
        assumes: Default::default(),
    })
}

/// A writable view record of the [`STORE_BYTES`] at `address`: a raw view,
/// as [`TABLE_STORES`] stores at byte offsets (`offen`), bounded by its
/// bytes.
fn store_record(address: u64) -> [u8; DESCRIPTOR_BYTES] {
    store_record_of(address, STORE_BYTES as u64)
}

/// As [`store_record`], of the `bytes` at `address`.
fn store_record_of(address: u64, bytes: u64) -> [u8; DESCRIPTOR_BYTES] {
    let dwords = (bytes / std::mem::size_of::<u32>() as u64) as u32;
    let desc = unordered_desc(R32_TYPELESS, 0, dwords, 0, UNORDERED_RAW);
    BufferView::unordered(address, bytes, &desc)
        .unwrap()
        .descriptor()
}

/// Writes `descriptors` into the table at `table` from slot 0.
fn write_table(table: u64, descriptors: &[[u8; DESCRIPTOR_BYTES]]) {
    let bytes = descriptors.concat();
    // SAFETY: the table lies in the test's allocation, which holds its
    // first TABLE_READ_BYTES.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), table as *mut u8, bytes.len()) };
}

/// A list that binds program 0 with root table 0 at `table` and root
/// constant 1 the stride, and dispatches [`STORE_GROUPS`]; with the table
/// read as the queue reads it at the execute.
fn store_list(table: u64) -> Recording {
    store_list_of(&[(0, table)], STORE_GROUPS)
}

/// As [`store_list`], of `groups`, with each of `tables` bound at its root
/// parameter.
fn store_list_of(tables: &[(u32, u64)], groups: u32) -> Recording {
    let mut r = Recording::new();
    r.push(Command::ComputePipeline(recorded::ComputePipeline {
        program: 0,
        form: recorded::ComputeForm::Waves,
        writes: anaconda_memory::list::ProgramWrites::Unknown,
        view_heap: false,
    }));
    r.push(Command::ComputeRootSignature(1));
    for &(index, handle) in tables {
        r.push(Command::ComputeRootTable { index, handle });
    }
    let values = r.copy(&STORE_STRIDE.to_le_bytes()).unwrap();
    r.push(Command::ComputeRootConstants { index: 1, values });
    r.push(Command::Dispatch {
        x: groups,
        y: 1,
        z: 1,
    });
    let reads = tables.iter().map(|&(index, table)| {
        let bytes = dwords_at(table, TABLE_READ_BYTES as usize);
        let bytes: Vec<u8> = bytes.iter().flat_map(|d| d.to_le_bytes()).collect();
        TableRead::of(index, table, Some(&bytes), &WriteTargets::new(), false)
    });
    let index = r.commands().len() - 1;
    r.set_dispatch_tables(vec![(index, reads.collect())]);
    r
}

/// Each thread's element of `dwords`, the buffer after a made dispatch:
/// the stored record in its first 16 bytes, the pattern after.
fn assert_stored(dwords: &[u32]) {
    let element = (STORE_STRIDE / 4) as usize;
    for (n, element) in dwords.chunks_exact(element).enumerate() {
        assert_eq!(element[..4], TABLE_STORES_RECORD, "element {n}");
        assert!(
            element[4..].iter().all(|&d| d == STORE_PATTERN),
            "element {n}: {element:x?}"
        );
    }
}

/// What this proves (compute replay plan D): a dispatch of the smallest
/// title program's shape, its table in one title region and the buffer its
/// slot 0 names in another, binds the second region from the view record
/// in the slot; every thread's record lands in the buffer's bytes, the
/// rest of each element and the table's region stay as they were, and it
/// is counted made with no stop.
#[test]
fn a_dispatch_writes_the_buffer_its_slot_names_in_a_second_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let title = Title::of(&gpu, stores(vec![(0, 0)]), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    target.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(table, &[store_record(target.address())]);
    let before = dwords_at(title.host as u64, HOST_BYTES);
    let executed = title.execute(&store_list(table));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_stored(&dwords_at(target.address(), STORE_BYTES));
    assert!(
        dwords_at(title.host as u64, HOST_BYTES) == before,
        "the table's region is unchanged"
    );
}

/// The bytes of a buffer [`TABLE_STORES`] stores through that lie before
/// the end of a commit, the rest in the next: the record of one element
/// lies on both sides, two dwords in each.
const STORED_BEFORE: u64 = STORE_BYTES as u64 / 2 + 8;

/// What this proves (§12.4 step 127): a dispatch whose slot names a buffer
/// that runs through adjacent commits is given each as a region of its own,
/// and writes each: every thread's record lands, one of them over each
/// boundary, and no other byte of the commits changes. Over two commits the
/// default entry's three regions hold them with the table's; over three the
/// program is widened, and stores in the last too. One that runs on into no
/// held commit is refused `Memory` and writes nothing.
#[test]
fn a_dispatch_writes_its_buffer_through_adjacent_commits() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let run: Vec<Allocation>;
    let title = Title::of(&gpu, stores(vec![(0, 0)]), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    run = adjacent_clear_of_title(&title, 3, STORE_PATTERN);
    for allocation in &run {
        allocation.commit(title.heaps());
    }
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let all = run.len() * ALLOCATION_BYTES;
    let before = ALLOCATION_BYTES - STORED_BEFORE as usize;
    let target = run[0].address() + before as u64;
    let after = STORED_BEFORE + ALLOCATION_BYTES as u64;
    // To the second commit's end exactly; then into the third, with three
    // times the groups, so that it is stored in as well.
    let rounds = [(1, after, 0), (3, 3 * STORE_BYTES as u64, 1)];
    for (times, bytes, wide) in rounds {
        run.iter().for_each(|a| a.fill(STORE_PATTERN));
        write_table(table, &[store_record_of(target, bytes)]);
        let list = store_list_of(&[(0, table)], times as u32 * STORE_GROUPS);
        let executed = title.execute(&list);
        let made = Executed {
            dispatches_made: 1,
            ..Executed::default()
        };
        assert_eq!(executed, made, "{bytes:#x} bytes");
        assert_eq!(widened(&title), wide, "{bytes:#x} bytes");
        let dwords = dwords_at(run[0].address(), all);
        let (stored, rest) = dwords[before / 4..].split_at(times * STORE_BYTES / 4);
        assert_stored(stored);
        let mut around = dwords[..before / 4].iter().chain(rest);
        assert!(around.all(|&d| d == STORE_PATTERN), "{bytes:#x} bytes");
    }
    // Four bytes past the last commit.
    run.iter().for_each(|a| a.fill(STORE_PATTERN));
    let bytes = (all - before) as u64 + 4;
    write_table(table, &[store_record_of(target, bytes)]);
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 0, "{executed:?}");
    assert_eq!(executed.dispatches_refused.of(Unresolved::Memory), 1);
    let untouched = dwords_at(run[0].address(), all);
    assert!(untouched.iter().all(|&d| d == STORE_PATTERN));
}

/// What this proves: with the table and the buffer in one region the
/// dispatch is made all the same, in one host list.
#[test]
fn a_dispatch_whose_buffer_shares_the_tables_region_is_made() {
    const BUFFER_AT: usize = 0x1000;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let title = Title::of(&gpu, stores(vec![(0, 0)]), BTreeSet::new(), |dwords| {
        dwords.fill(STORE_PATTERN);
    });
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let target = title.host as u64 + BUFFER_AT as u64;
    write_table(table, &[store_record(target)]);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(gpu.queue().timeline().sent(), sent + 1);
    assert_stored(&dwords_at(target, STORE_BYTES));
}

/// A program of one table, its low half in s4, whose thread `n`, in v0,
/// loads element `n` of slot 1's typed buffer and the second dword of
/// element `n` of slot 2's structured one and stores both at element `n`
/// of slot 0's; encodings by llvm-mc.
#[rustfmt::skip]
const VIEW_LOADS: &[u32] = &[
    0xbe85_0380, // s_mov_b32 s5, 0
    0xf408_0202, 0xfa00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xf408_0302, 0xfa00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
    0xf408_0402, 0xfa00_0040, // s_load_dwordx4 s[16:19], s[4:5], 0x40
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xe000_2000, 0x8003_0100, // buffer_load_format_x v1, v0, s[12:15], 0 idxen
    0xe030_2004, 0x8004_0200, // buffer_load_dword v2, v0, s[16:19], 0 idxen offset:4
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xe074_2000, 0x8002_0100, // buffer_store_dwordx2 v[1:2], v0, s[8:11], 0 idxen
    0xbf81_0000, // s_endpgm
];

/// What this proves (§12.4 step 118): the views device method 18 makes of a
/// buffer, in slots of a table the title copied its descriptors into, give
/// a dispatch their regions, and its waves read each element in the view's
/// format from the view's first one on, and 0 past its last. A program
/// that stores through such a view is refused, and the buffer keeps its
/// bytes. In the place of each view one of no resource (step 122) reads 0
/// and keeps no store, with no region for it and no stop.
#[test]
fn a_dispatch_reads_a_typed_and_a_structured_shader_view() {
    const R8_UINT: u32 = 62;
    const TYPED_FIRST: usize = 5;
    const TYPED: usize = 48;
    const STRUCTURED_AT: usize = 0x1000;
    const STRUCTURED_FIRST: usize = 3;
    const STRUCTURED_STRIDE: usize = 12;
    const STORED_STRIDE: u32 = 8;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let source = Allocation::of(0);
    let bytes: Vec<u8> = (0..ALLOCATION_BYTES)
        .map(|n| (n * 7 + n / 256) as u8)
        .collect();
    // SAFETY: the allocation is that long, and no list uses it yet.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), source.0.cast(), bytes.len()) };
    let launch = StageMap {
        user_sgprs: TABLE_STORES_USER_SGPRS,
        sources: vec![Source {
            first: TABLE_STORES_TABLE_SGPR,
            kind: SourceKind::Table { parameter: 0 },
        }],
    };
    let counts = lowered_program(VIEW_LOADS, launch, vec![(0, 0), (0, 1), (0, 2)]);
    let title = Title::of(&gpu, counts, BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    target.commit(title.heaps());
    source.commit(title.heaps());

    let all = ALLOCATION_BYTES as u64;
    let stored = unordered_desc(0, 0, GROUP_LANES, STORED_STRIDE, 0);
    let typed = shader_resource_desc(R8_UINT, TYPED_FIRST as u64, TYPED as u32, 0, 0);
    let structured = shader_resource_desc(
        0,
        STRUCTURED_FIRST as u64,
        GROUP_LANES,
        STRUCTURED_STRIDE as u32,
        0,
    );
    let structured_at = source.address() + STRUCTURED_AT as u64;
    let views = [
        BufferView::unordered(target.address(), all, &stored),
        BufferView::shader_resource(source.address(), all, &typed),
        BufferView::shader_resource(structured_at, all - STRUCTURED_AT as u64, &structured),
    ]
    .map(|view| view.expect("a view taken").descriptor());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(table, &views);
    // The program said to store through one slot of the table alone.
    let execute = |stored: u16| {
        let mut r = Recording::new();
        r.push(Command::ComputePipeline(recorded::ComputePipeline {
            program: 0,
            form: recorded::ComputeForm::Waves,
            writes: recorded::ProgramWrites::Named,
            view_heap: false,
        }));
        r.push(Command::ComputeRootSignature(1));
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: table,
        });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let bytes = dwords_at(table, TABLE_READ_BYTES as usize);
        let bytes: Vec<u8> = bytes.iter().flat_map(|d| d.to_le_bytes()).collect();
        let read = TableRead::of(0, table, Some(&bytes), &WriteTargets::new(), false);
        let index = r.commands().len() - 1;
        r.set_dispatch_tables(vec![(index, vec![read])]);
        let mut slots = recorded::ProgramSlots::default();
        slots.write_slots[0] = SlotMask::bit(stored).unwrap();
        r.set_program_slots(0, slots);
        title.execute(&r)
    };
    let refused = execute(1);
    assert_eq!(refused.dispatches_made, 0, "{refused:?}");
    assert_eq!(
        refused
            .dispatches_refused
            .of(Unresolved::ComputeStoreReadOnly),
        1,
        "{refused:?}"
    );
    let executed = execute(0);
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    let written = dwords_at(target.address(), ALLOCATION_BYTES);
    let (lanes, rest) = written.split_at(GROUP_LANES as usize * 2);
    for (n, lane) in lanes.chunks_exact(2).enumerate() {
        let typed = match n < TYPED {
            true => bytes[TYPED_FIRST + n].into(),
            false => 0,
        };
        let at = STRUCTURED_AT + (STRUCTURED_FIRST + n) * STRUCTURED_STRIDE + 4;
        let structured = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(lane, [typed, structured], "lane {n}");
    }
    assert!(rest.iter().all(|&d| d == STORE_PATTERN));
    let null = NullView::Buffer.descriptor();
    for (views, left) in [
        ([views[0], null, null], vec![0; lanes.len()]),
        ([null, views[1], views[2]], vec![STORE_PATTERN; lanes.len()]),
    ] {
        target.fill(STORE_PATTERN);
        write_table(table, &views);
        assert_eq!(execute(0), executed);
        let written = dwords_at(target.address(), ALLOCATION_BYTES);
        assert_eq!(written[..lanes.len()], left);
        assert!(written[lanes.len()..].iter().all(|&d| d == STORE_PATTERN));
    }
    let after = dwords_at(source.address(), ALLOCATION_BYTES);
    assert!(after.iter().flat_map(|d| d.to_le_bytes()).eq(bytes));
}

/// Where [`HEAP_LOADS`]' source dword lies in the title's allocation,
/// and its value.
const HEAP_SOURCE_AT: usize = 0x1000;
const HEAP_SOURCE: u32 = 0xfeed_1234;

/// [`HEAP_LOADS`]' entry as program 0: root table 0 at s4, the view heap
/// at s5 and root constant 1, the record's index, at s6; its rows name
/// table 0's slot 0.
fn heap_loads() -> Counts {
    let launch = StageMap {
        user_sgprs: HEAP_LOADS_USER_SGPRS,
        sources: vec![
            Source {
                first: HEAP_LOADS_TABLE_SGPR,
                kind: SourceKind::Table { parameter: 0 },
            },
            Source {
                first: HEAP_LOADS_HEAP_SGPR,
                kind: SourceKind::ViewHeap,
            },
            Source {
                first: HEAP_LOADS_INDEX_SGPR,
                kind: SourceKind::Constants {
                    parameter: 1,
                    count: 1,
                },
            },
        ],
    };
    lowered_program(HEAP_LOADS, launch, vec![(0, 0)])
}

/// A list that binds [`heap_loads`] with root table 0 at `table`, the
/// view heap `heap` and root constant 1 [`HEAP_LOADS_INDEX`], and
/// dispatches one group; with the table read as the queue reads it at the
/// execute. Its writes are not known: the heap's records are not read.
fn heap_load_list(table: u64, heap: ViewHeap) -> Recording {
    heap_load_list_at(table, heap, HEAP_LOADS_INDEX)
}

/// As [`heap_load_list`], with root constant 1, the record's index,
/// `index`.
fn heap_load_list_at(table: u64, heap: ViewHeap, index: u32) -> Recording {
    let mut r = Recording::new();
    r.push(Command::DescriptorHeaps {
        ids: [Some(1), None],
        view_heap: Some(heap),
    });
    r.push(Command::ComputePipeline(recorded::ComputePipeline {
        program: 0,
        form: recorded::ComputeForm::Waves,
        writes: anaconda_memory::list::ProgramWrites::Unknown,
        view_heap: true,
    }));
    r.push(Command::ComputeRootSignature(1));
    r.push(Command::ComputeRootTable {
        index: 0,
        handle: table,
    });
    let values = r.copy(&index.to_le_bytes()).unwrap();
    r.push(Command::ComputeRootConstants { index: 1, values });
    r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
    let bytes = dwords_at(table, TABLE_READ_BYTES as usize);
    let bytes: Vec<u8> = bytes.iter().flat_map(|d| d.to_le_bytes()).collect();
    let read = TableRead::of(0, table, Some(&bytes), &WriteTargets::new(), false);
    let index = r.commands().len() - 1;
    r.set_dispatch_tables(vec![(index, vec![read])]);
    r
}

/// Writes into `heap`'s record [`HEAP_LOADS_INDEX`] a raw bounded V# of
/// the one dword at `source`, as the title writes one.
fn write_heap_record(heap: &Allocation, source: u64) {
    let v_sharp = [source as u32, (source >> 32) as u32, 4, RAW_BOUNDED];
    let at = heap.address() + u64::from(HEAP_LOADS_INDEX) * DESCRIPTOR_BYTES as u64;
    // SAFETY: the record lies in the test's allocation, not yet shared.
    unsafe { std::ptr::copy_nonoverlapping(v_sharp.as_ptr(), at as *mut u32, v_sharp.len()) };
}

/// The title of [`heap_loads`], its source dword set, its table at
/// [`STORE_TABLE_AT`] naming `target` in slot 0, and the heap in the
/// first of `heaps` whose low half neither lands in the title's window
/// nor crosses 4 GiB (either would be refused, by chance of where the
/// allocations fall), with its record naming the source; the title, the
/// heap's span and its allocation.
fn heap_title<'a>(
    gpu: &Arc<GpuContext>,
    target: &Allocation,
    heaps: &'a [Allocation],
) -> (Title, ViewHeap, &'a Allocation) {
    let title = Title::of(gpu, heap_loads(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
        dwords[HEAP_SOURCE_AT / 4] = HEAP_SOURCE;
    });
    target.commit(title.heaps());
    write_table(
        title.host as u64 + STORE_TABLE_AT as u64,
        &[store_record(target.address())],
    );
    let heap = clear_of_title(&title, heaps);
    write_heap_record(heap, title.host as u64 + HEAP_SOURCE_AT as u64);
    let span = ViewHeap {
        start: heap.address(),
        bytes: ALLOCATION_BYTES as u64,
    };
    (title, span, heap)
}

/// The first of `allocations` whose low half neither lands in `title`'s
/// window nor crosses 4 GiB: a wave reading it by its low half is served
/// its own bytes, whatever its high half.
fn clear_of_title<'a>(title: &Title, allocations: &'a [Allocation]) -> &'a Allocation {
    allocations
        .iter()
        .find(|allocation| clear_of(title, allocation.address(), ALLOCATION_BYTES as u64))
        .expect("an allocation clear of the title's window")
}

/// Whether the low half of the `bytes` bytes at `address` neither lands
/// in `title`'s window nor crosses 4 GiB.
fn clear_of(title: &Title, address: u64, bytes: u64) -> bool {
    let low = address as u32;
    let offset = u64::from(low.wrapping_sub(title.host as u32));
    offset >= HOST_BYTES as u64 && offset + bytes <= 1 << 32 && u64::from(low) + bytes <= 1 << 32
}

/// Tries at finding room for adjacent allocations: another thread may
/// take the room between its release and the allocations.
const ADJACENT_TRIES: usize = 16;

impl Allocation {
    /// The allocation of [`ALLOCATION_BYTES`] at `address`, each dword
    /// `fill`, or `None` when that room is taken.
    fn at(address: u64, fill: u32) -> Option<Allocation> {
        // SAFETY: a fresh allocation at a free address, released in `drop`.
        let host = unsafe {
            VirtualAlloc(
                Some(address as *const std::ffi::c_void),
                ALLOCATION_BYTES,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        (!host.is_null()).then(|| {
            let allocation = Allocation(host);
            allocation.fill(fill);
            allocation
        })
    }
}

/// `count` allocations, each its own, one starting where the one before
/// ends, their whole span clear of `title`'s window ([`clear_of`]), each
/// dword `fill`: room is reserved, released, then taken allocation by
/// allocation.
fn adjacent_clear_of_title(title: &Title, count: usize, fill: u32) -> Vec<Allocation> {
    for _ in 0..ADJACENT_TRIES {
        let bytes = count * ALLOCATION_BYTES;
        // SAFETY: a reserve released at once; only its address is kept.
        let room = unsafe { VirtualAlloc(None, bytes, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!room.is_null());
        // SAFETY: the reserve just made.
        unsafe { VirtualFree(room, 0, MEM_RELEASE) }.unwrap();
        let base = room as u64;
        if !clear_of(title, base, bytes as u64) {
            continue;
        }
        let made: Vec<_> = (0..count)
            .map_while(|n| Allocation::at(base + (n * ALLOCATION_BYTES) as u64, fill))
            .collect();
        if made.len() == count {
            return made;
        }
    }
    panic!("no room for {count} adjacent allocations clear of the title's window");
}

/// What this proves (§12.4 step 43): a dispatch whose launch names the
/// view heap, the heap in a commit of its own, is given the heap's commit
/// as its second region and its buffer's as the third; the wave loads the
/// heap record at a run-time index (a root constant, past the records the
/// queue reads on the CPU) through the heap SGPR's low half, loads the
/// dword that record names in the table's region, and stores it through
/// table slot 0. Counted made with no stop; the heap and the table's
/// region are unchanged.
#[test]
fn a_dispatch_loads_a_heap_record_at_a_run_time_index_from_the_heaps_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps; a spare heap in case the first
    // falls where it would be refused.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let (title, span, heap) = heap_title(&gpu, &target, &heaps);
    heap.commit(title.heaps());
    let (heap_before, title_before) = (
        dwords_at(heap.address(), ALLOCATION_BYTES),
        dwords_at(title.host as u64, HOST_BYTES),
    );
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let executed = title.execute(&heap_load_list(table, span));
    // The record is a V# the title wrote, not a host record, so step 52
    // gives it no region of its own and counts it not taken.
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            heap_records_not_given: 1,
            ..Executed::default()
        }
    );
    let stored = dwords_at(target.address(), STORE_BYTES);
    assert_eq!(stored[0], HEAP_SOURCE, "the dword the heap record names");
    assert!(stored[1..].iter().all(|&d| d == STORE_PATTERN));
    assert!(dwords_at(heap.address(), ALLOCATION_BYTES) == heap_before);
    assert!(dwords_at(title.host as u64, HOST_BYTES) == title_before);
}

/// What this proves (§12.4 step 43): with the heap in memory never
/// committed as title memory, the dispatch is refused as `Memory`, nothing
/// recorded, and its buffer unchanged.
#[test]
fn a_dispatch_whose_heap_has_no_region_is_refused_as_memory() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let (target, heaps) = (Allocation::of(STORE_PATTERN), [Allocation::of(0)]);
    let (title, span, _) = heap_title(&gpu, &target, &heaps);
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let executed = title.execute(&heap_load_list(table, span));
    assert_eq!(executed.dispatches_made, 0, "{executed:?}");
    assert_eq!(
        executed.dispatches_refused.of(Unresolved::Memory),
        1,
        "{executed:?}"
    );
    assert!(dwords_at(target.address(), STORE_BYTES)
        .iter()
        .all(|&d| d == STORE_PATTERN));
}

/// Where the heap record tests of §12.4 step 52 keep the view heap when
/// it shares the table's region, and its bytes: past the table and
/// [`HEAP_SOURCE_AT`], room for the records the tests index.
const HEAP_IN_TITLE_AT: usize = 0x4000;
const HEAP_IN_TITLE_BYTES: u64 = 0x800;
/// A second record index and the dword its buffer holds.
const OTHER_INDEX: u32 = HEAP_LOADS_INDEX + 1;
const OTHER_SOURCE: u32 = 0xfeed_5678;

/// Writes `record` at index `index` of the view heap starting at `heap`.
fn write_heap_record_at(heap: u64, index: u32, record: [u8; DESCRIPTOR_BYTES]) {
    let at = heap + u64::from(index) * DESCRIPTOR_BYTES as u64;
    // SAFETY: the record lies in one of the test's allocations, which the
    // replayer has finished with.
    unsafe { std::ptr::copy_nonoverlapping(record.as_ptr(), at as *mut u8, record.len()) };
}

/// The title of [`heap_loads`], its table at [`STORE_TABLE_AT`] naming
/// `target` in slot 0 and its view heap at [`HEAP_IN_TITLE_AT`], in the
/// table's region; the title and the heap's span.
fn heap_in_title(gpu: &Arc<GpuContext>, target: &Allocation) -> (Title, ViewHeap) {
    let title = Title::of(gpu, heap_loads(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    target.commit(title.heaps());
    write_table(
        title.host as u64 + STORE_TABLE_AT as u64,
        &[store_record(target.address())],
    );
    let heap = ViewHeap {
        start: title.host as u64 + HEAP_IN_TITLE_AT as u64,
        bytes: HEAP_IN_TITLE_BYTES,
    };
    (title, heap)
}

/// What this proves (§12.4 step 52): a dispatch whose heap record, at the
/// index a root constant gives, is a host record of a buffer in an
/// allocation of its own that no table slot names, is given that
/// allocation's commit as a region: the wave loads the dword the record
/// names and stores it, with no stop, the region counted. With
/// `give_no_heap_record_regions` (`ANACONDA_HEAP_RECORDS_NOT_GIVEN`) the
/// same dispatch is made as before step 52, and its wave stops at that
/// load.
#[test]
fn a_dispatch_is_given_the_allocation_its_heap_record_names() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let sources = [Allocation::of(HEAP_SOURCE), Allocation::of(HEAP_SOURCE)];
    let (title, heap) = heap_in_title(&gpu, &target);
    let source = clear_of_title(&title, &sources);
    source.commit(title.heaps());
    write_heap_record_at(heap.start, HEAP_LOADS_INDEX, store_record(source.address()));
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let executed = title.execute(&heap_load_list(table, heap));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            heap_record_regions: 1,
            ..Executed::default()
        }
    );
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);

    target.fill(STORE_PATTERN);
    title
        .heaps()
        .resolver()
        .unwrap()
        .give_no_heap_record_regions();
    let executed = title.execute(&heap_load_list(table, heap));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(executed.heap_record_regions, 0, "{executed:?}");
    assert!(executed.stops_reached >= 1, "{executed:?}");
    assert_ne!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
}

/// What this proves (§12.4 step 52): the heap record is read at each
/// dispatch, so a dispatch whose root constant indexes another record,
/// over another allocation, loads from its own buffer.
#[test]
fn each_dispatch_reads_the_heap_record_its_own_constant_indexes() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let firsts = [Allocation::of(HEAP_SOURCE), Allocation::of(HEAP_SOURCE)];
    let others = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let (title, heap) = heap_in_title(&gpu, &target);
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    for (index, sources, value) in [
        (HEAP_LOADS_INDEX, &firsts, HEAP_SOURCE),
        (OTHER_INDEX, &others, OTHER_SOURCE),
    ] {
        let source = clear_of_title(&title, sources);
        source.commit(title.heaps());
        write_heap_record_at(heap.start, index, store_record(source.address()));
        target.fill(STORE_PATTERN);
        let executed = title.execute(&heap_load_list_at(table, heap, index));
        assert_eq!(
            executed,
            Executed {
                dispatches_made: 1,
                heap_record_regions: 1,
                ..Executed::default()
            },
            "record {index}"
        );
        assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], value);
    }
}

/// What this proves (§12.4 step 52): a free-list link at the index a root
/// constant gives is no host record: no region is opened for it, it is
/// counted not taken, and the dispatch is made as before.
#[test]
fn a_link_at_a_heap_index_is_not_taken_and_the_dispatch_is_made() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let (title, heap) = heap_in_title(&gpu, &target);
    let mut link = [0u8; DESCRIPTOR_BYTES];
    link[0] = 0x63;
    write_heap_record_at(heap.start, HEAP_LOADS_INDEX, link);
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let executed = title.execute(&heap_load_list(table, heap));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(
        (
            executed.heap_record_regions,
            executed.heap_records_not_given
        ),
        (0, 1),
        "{executed:?}"
    );
}

/// What this proves (§12.4 step 52): a heap record whose buffer runs
/// through two adjacent allocations, each its own commit, is given both,
/// in order, the default entry's regions full at the second so the
/// program is widened in line; the third allocation after them, held but
/// past the record's span, is not given: two regions counted, the record
/// not partly given.
#[test]
fn a_heap_record_through_two_adjacent_allocations_is_given_both() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made or declared first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let run: Vec<Allocation>;
    let (title, heap) = heap_in_title(&gpu, &target);
    run = adjacent_clear_of_title(&title, 3, HEAP_SOURCE);
    for allocation in &run {
        allocation.commit(title.heaps());
    }
    let record = store_record_of(run[0].address(), 2 * ALLOCATION_BYTES as u64);
    write_heap_record_at(heap.start, HEAP_LOADS_INDEX, record);
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    assert_eq!(widened(&title), 0);
    let executed = title.execute(&heap_load_list(table, heap));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            heap_record_regions: 2,
            ..Executed::default()
        }
    );
    assert_eq!(widened(&title), 1);
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
}

/// Commits the view heap `heap` (spanning `span`) and the first of
/// `sources` clear of `title`'s window, and writes the heap record at
/// [`HEAP_LOADS_INDEX`] naming that source: with the table's and slot 0's
/// buffer's, four regions, one past the default entry's; the source.
fn four_region_heap_record<'a>(
    title: &Title,
    span: ViewHeap,
    heap: &Allocation,
    sources: &'a [Allocation],
) -> &'a Allocation {
    heap.commit(title.heaps());
    let source = clear_of_title(title, sources);
    source.commit(title.heaps());
    write_heap_record_at(span.start, HEAP_LOADS_INDEX, store_record(source.address()));
    source
}

/// What this proves (§12.4 step 52), compiled in line: with the table's,
/// the heap's and slot 0's buffer's regions filling the default entry, a
/// heap record's buffer in a fourth allocation widens the program once,
/// and the dispatch runs on the wide entry: the wave loads the record's
/// dword with no stop, the record's region counted.
#[test]
fn a_heap_record_past_three_regions_widens_the_program() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let sources = [Allocation::of(HEAP_SOURCE), Allocation::of(HEAP_SOURCE)];
    let (title, span, heap) = heap_title(&gpu, &target, &heaps);
    four_region_heap_record(&title, span, heap, &sources);
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    assert_eq!(widened(&title), 0);
    let executed = title.execute(&heap_load_list(table, span));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            heap_record_regions: 1,
            ..Executed::default()
        }
    );
    assert_eq!(widened(&title), 1);
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
}

/// What this proves (§12.4 step 52), compiled aside as the run compiles:
/// the same dispatch is never refused for its heap record: once its
/// default entry is made it is made on it with the three regions that
/// fit, its wave stopping at the record's load, counted partly given,
/// while the wide entry compiles; once that is made, a later dispatch
/// loads the record's dword with no stop.
#[test]
fn a_heap_record_past_three_regions_runs_on_the_default_entry_until_the_wide_one_is_made() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let sources = [Allocation::of(HEAP_SOURCE), Allocation::of(HEAP_SOURCE)];
    let title = Title::of_aside(&gpu, heap_loads(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    target.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(table, &[store_record(target.address())]);
    let heap = clear_of_title(&title, &heaps);
    let span = ViewHeap {
        start: heap.address(),
        bytes: ALLOCATION_BYTES as u64,
    };
    four_region_heap_record(&title, span, heap, &sources);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let replay_until = |done: &dyn Fn(&Executed) -> bool| loop {
        target.fill(STORE_PATTERN);
        let executed = title.execute(&heap_load_list(table, span));
        if done(&executed) || std::time::Instant::now() >= until {
            break executed;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    // The first made dispatch runs on the default entry and starts the
    // wide one.
    let first = replay_until(&|e| e.dispatches_made == 1);
    assert_eq!(first.dispatches_made, 1, "{first:?}");
    assert_eq!(
        first.dispatches_refused.of(Unresolved::PipelineCompiling),
        0,
        "{first:?}"
    );
    assert_eq!(first.heap_records_partly, 1, "{first:?}");
    assert!(first.stops_reached >= 1, "{first:?}");
    assert_eq!(widened(&title), 1);
    let wide = replay_until(&|e| e.dispatches_made == 1 && e.stops_reached == 0);
    assert_eq!(
        wide,
        Executed {
            dispatches_made: 1,
            heap_record_regions: 1,
            ..Executed::default()
        }
    );
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
}

/// `s_load_dword s6, s[4:5], 0x80`: the record's index, read from the
/// table's region at [`DATA_INDEX_AT`] past the table, over the root
/// constant's.
const LOAD_DATA_INDEX: [u32; 2] = [0xf400_0182, 0xfa00_0080];
/// Bytes past the table where [`data_indexed_heap_loads`] reads its index.
const DATA_INDEX_AT: u64 = 0x80;
/// `s_waitcnt lgkmcnt(0)`.
const WAIT_SCALAR: u32 = 0xbf8c_c07f;
/// Where [`HEAP_LOADS`] has made s[4:5] the table's address.
const HEAP_LOADS_TABLE_MADE: usize = 3;

/// [`heap_loads`], its record's index read from data (§12.4 step 56):
/// after s[4:5] is the table's address it loads s6 from
/// [`DATA_INDEX_AT`] past the table and waits, so the record the wave
/// loads is not the one the root constant names, which the host walks.
fn data_indexed_heap_loads() -> Counts {
    let program = [
        &HEAP_LOADS[..HEAP_LOADS_TABLE_MADE],
        &LOAD_DATA_INDEX[..],
        &[WAIT_SCALAR],
        &HEAP_LOADS[HEAP_LOADS_TABLE_MADE..],
    ]
    .concat();
    let Counts(heap_loads) = heap_loads();
    let launch = heap_loads.launch;
    lowered_program(&program, launch, vec![(0, 0)])
}

/// A made-up place above 4 GiB to look for room from, and the step
/// between tries: a wave names an allocation there by both halves.
const ABOVE_4_GIB: u64 = 0x7d_0000_0000;
const ABOVE_4_GIB_STEP: u64 = 0x100_0000;

/// An allocation of [`ALLOCATION_BYTES`] above 4 GiB, each dword `fill`,
/// at the first free place of [`ADJACENT_TRIES`] from [`ABOVE_4_GIB`].
fn allocation_above_4_gib(fill: u32) -> Allocation {
    (0..ADJACENT_TRIES as u64)
        .find_map(|n| Allocation::at(ABOVE_4_GIB + n * ABOVE_4_GIB_STEP, fill))
        .expect("room above 4 GiB")
}

/// The title of [`data_indexed_heap_loads`], its heap in an allocation of
/// its own, the root constant's record ([`HEAP_LOADS_INDEX`]) naming a
/// buffer in another (the walk gives it: four regions, so the wide entry)
/// and the data's record ([`OTHER_INDEX`], read from the table's region)
/// naming `learned`, which no table slot, root constant or record the
/// host reads names. Returns the title, the heap's span and the table.
fn learned_title(
    gpu: &Arc<GpuContext>,
    target: &Allocation,
    heaps: &[Allocation],
    walked: &[Allocation],
    learned: &Allocation,
) -> (Title, ViewHeap, u64) {
    let title = Title::of(gpu, data_indexed_heap_loads(), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    target.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(table, &[store_record(target.address())]);
    // SAFETY: past the table's one record, in the title's allocation.
    unsafe { *((table + DATA_INDEX_AT) as *mut u32) = OTHER_INDEX };
    let heap = clear_of_title(&title, heaps);
    let span = ViewHeap {
        start: heap.address(),
        bytes: ALLOCATION_BYTES as u64,
    };
    let walked = four_region_heap_record(&title, span, heap, walked);
    assert_ne!(walked.address(), learned.address());
    learned.commit(title.heaps());
    write_heap_record_at(span.start, OTHER_INDEX, store_record(learned.address()));
    (title, span, table)
}

/// The root parameter of the table [`tables_store`]'s program reads.
const READ_TABLE: u8 = 2;

/// A store no lane with one to run reaches, to the image of a T# a table's
/// address in s[`pair`:`pair` + 1] leads to.
#[rustfmt::skip]
const fn passed_store(pair: u32) -> [u32; 5] {
    [
        0xbf89_0004, // s_cbranch_execnz 4
        0xf40c_0a00 | (pair / 2), 0xfa00_0000, // s_load_dwordx8 s[40:47], 0x0
        0xf020_1f08, 0x000a_0000, // image_store v[0:3], v[0:1], s[40:47] dmask:0xf unorm
    ]
}

/// [`TABLE_STORES`]' entry as program 0, reading root table
/// [`READ_TABLE`], with the tables `before` named before it in s0 and on,
/// which the program never reads, after a store to an image no lane
/// reaches: its entry declares the image all the same, so it is made only
/// over the root signature that has one.
fn tables_store(before: &[u8]) -> Counts {
    let row = |first, kind| Source { first, kind };
    let table = |parameter| SourceKind::Table { parameter };
    let before = (0..).zip(before).map(|(n, &p)| row(n, table(p)));
    let constant = SourceKind::Constants {
        parameter: 1,
        count: 1,
    };
    let read = [
        row(TABLE_STORES_TABLE_SGPR, table(READ_TABLE)),
        row(TABLE_STORES_CONSTANT_SGPR, constant),
    ];
    let launch = StageMap {
        user_sgprs: TABLE_STORES_USER_SGPRS,
        sources: before.chain(read).collect(),
    };
    let store = passed_store(TABLE_STORES_TABLE_SGPR.into());
    let program = [&store[..], TABLE_STORES].concat();
    let made = lowered_program(&program, launch, vec![(READ_TABLE, 0)]);
    assert!(made.0.images.iter().any(|image| image.stored));
    made
}

/// The places above 4 GiB to try for an allocation that `title`'s window
/// serves none of, no two alike in their low halves.
fn places_apart(title: &Title) -> impl Iterator<Item = u64> + '_ {
    (0..ADJACENT_TRIES as u64)
        .map(|n| ABOVE_4_GIB + n * ABOVE_4_GIB_STEP)
        .filter(|&at| clear_of(title, at, ALLOCATION_BYTES as u64))
}

/// What this proves (§12.4 step 80): a dispatch whose launch names two
/// tables, the second in a commit of its own, is given that commit before
/// its buffer's: the wave loads the buffer's record through the second
/// table's low half, which the buffer's commit, 4 GiB above, would serve
/// as well. Counted made with no stop, every thread's record stored, and
/// both tables' commits unchanged.
#[test]
fn a_dispatch_reads_its_second_table_from_a_region_before_its_buffers() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let (tables, target);
    let title = Title::of(&gpu, tables_store(&[0]), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    (tables, target) = places_apart(&title)
        .find_map(|at| {
            let tables = Allocation::at(at, UNTOUCHED)?;
            Some((tables, Allocation::at(at + (1 << 32), STORE_PATTERN)?))
        })
        .expect("room for two allocations 4 GiB apart");
    tables.commit(title.heaps());
    target.commit(title.heaps());
    let first = title.host as u64 + STORE_TABLE_AT as u64;
    let second = tables.address() + STORE_TABLE_AT as u64;
    write_table(second, &[store_record(target.address())]);
    let before = (
        dwords_at(title.host as u64, HOST_BYTES),
        dwords_at(tables.address(), ALLOCATION_BYTES),
    );
    let list = store_list_of(&[(0, first), (u32::from(READ_TABLE), second)], STORE_GROUPS);
    assert_eq!(
        title.execute(&list),
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_stored(&dwords_at(target.address(), STORE_BYTES));
    assert!(dwords_at(title.host as u64, HOST_BYTES) == before.0);
    assert!(dwords_at(tables.address(), ALLOCATION_BYTES) == before.1);
}

/// The launch of [`mesh_group_of_table`]'s description: root view 0 and
/// table 1, which the program reads nothing through, and table
/// [`READ_TABLE`].
fn table_mesh_sources() -> Vec<Source> {
    let source = |first, kind| Source { first, kind };
    let table = |parameter| SourceKind::Table { parameter };
    vec![
        source(6, SourceKind::View { parameter: 0 }),
        source(4, table(1)),
        source(MESH_TABLE_SGPR, table(READ_TABLE)),
    ]
}

/// A title of [`mesh_group_of_table`]'s description, its rows naming the
/// first two slots of table [`READ_TABLE`], and of [`counts`]' program.
fn table_mesh_title(gpu: &Arc<GpuContext>) -> Title {
    table_mesh_title_with(gpu, counts())
}

/// As [`table_mesh_title`], with the compute programs of `programs`.
fn table_mesh_title_with(gpu: &Arc<GpuContext>, programs: impl Descriptions + 'static) -> Title {
    let slots = &[(READ_TABLE, 0), (READ_TABLE, 1)];
    let described = Listed {
        pipelines: vec![mesh_pipeline_of(
            &mesh_group_of_table(),
            &lower_lane(PIXEL_SHAPE, STEP_LIMIT),
            table_mesh_sources(),
            [slots, &[]],
        )],
        asked: AtomicUsize::new(0),
    };
    let described = DrawsAndCounts(described, programs);
    Title::of(gpu, described, [MESH].into(), |dwords| {
        dwords.fill(UNTOUCHED)
    })
}

/// A list of `title`'s mesh draw ([`table_mesh_title`]), its root view and
/// table 1 in the title's window and table [`READ_TABLE`] at `table`.
fn table_mesh_list(title: &Title, table: u64) -> Recording {
    let host = title.host as u64;
    let tables = [
        (1, host + STORE_TABLE_AT as u64),
        (u32::from(READ_TABLE), table),
    ];
    let dispatch = Command::DispatchMesh {
        x: FIRST_GROUP + GROUPS,
        y: 1,
        z: 1,
    };
    mesh_list_of(host, &tables, dispatch)
}

/// What a made draw of [`table_mesh_title`] leaves of its execute.
fn table_mesh_made() -> Executed {
    Executed {
        draws_made: 1,
        clears_made: 1,
        draws_approximate: 1,
        draws_placeholder: 1,
        draws_mesh_launch_assumed: 1,
        ..Executed::default()
    }
}

/// Writes the mesh scene at `at`, in a test's allocations, and gives a raw
/// bounded V# of it, as the title writes one.
fn write_mesh_scene(at: u64) -> [u8; DESCRIPTOR_BYTES] {
    let scene = mesh::memory(None).dwords;
    // SAFETY: the allocations hold the scene there, not yet shared.
    unsafe { std::ptr::copy_nonoverlapping(scene.as_ptr(), at as *mut u32, scene.len()) };
    raw_record(at, 4 * scene.len() as u32)
}

/// A raw bounded V# of the `bytes` at `at`, as the title writes one.
fn raw_record(at: u64, bytes: u32) -> [u8; DESCRIPTOR_BYTES] {
    let mut record = [0; DESCRIPTOR_BYTES];
    let v_sharp = [at as u32, (at >> 32) as u32, bytes, RAW_BOUNDED];
    for (to, dword) in record.chunks_exact_mut(4).zip(v_sharp) {
        to.copy_from_slice(&dword.to_le_bytes());
    }
    record
}

/// What this proves (§12.4 step 86): a mesh draw whose waves read through a
/// later table, in a commit of its own, a buffer in another, draws that
/// buffer's triangles with no stop. The buffer's commit lies 4 GiB above
/// the table's, so it would serve the table's low half were it given
/// first. A slot the rows name whose buffer is in no held commit, never
/// read, is counted and the draw the same. A dispatch of the same execute
/// that writes the buffer's commit, a region past the first two, gets a
/// host list of its own. With the later table in no held commit the draw
/// is refused `Memory`.
#[test]
fn a_mesh_draw_reads_its_buffer_through_a_later_table_each_in_its_own_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let (tables, target);
    let title = table_mesh_title(&gpu);
    (tables, target) = places_apart(&title)
        .find_map(|at| {
            let tables = Allocation::at(at, UNTOUCHED)?;
            Some((tables, Allocation::at(at + (1 << 32), UNTOUCHED)?))
        })
        .expect("room for two allocations 4 GiB apart");
    tables.commit(title.heaps());
    target.commit(title.heaps());
    let table = tables.address() + STORE_TABLE_AT as u64;
    let scene = write_mesh_scene(target.address());
    write_table(table, &[scene, [0; DESCRIPTOR_BYTES]]);
    let draw = table_mesh_list(&title, table);
    let first = title.execute(&draw);
    let waited = Executed {
        draws_waited: 1,
        ..table_mesh_made()
    };
    assert_eq!(first, waited);
    let pixels = assert_scene_drawn(&gpu, &title);

    write_table(table, &[scene, store_record(UNHELD_AT)]);
    let passed_over = Executed {
        slots_in_no_commit: 1,
        ..table_mesh_made()
    };
    assert_eq!(title.execute(&draw), passed_over);
    assert_eq!(assert_scene_drawn(&gpu, &title), pixels);

    // Past the scene, in the target's commit, which holds the descriptor
    // the dispatch's table is given a region for.
    let count = target.address() + (ALLOCATION_BYTES - DESCRIPTOR_BYTES) as u64;
    let sent = gpu.queue().timeline().sent();
    let writes = count_list(Some(count), [1, 1, 1]);
    let executed = title.execute_all(&[&draw, &writes]);
    assert_eq!((executed.draws_made, executed.dispatches_made), (1, 1));
    assert_eq!(executed.stops_reached, 0);
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 2,
        "the draw's list, then the dispatch's"
    );
    assert_eq!(dwords_at(count, 4), [UNTOUCHED + GROUP_LANES]);

    let refused = title.execute(&table_mesh_list(&title, UNHELD_AT));
    assert_eq!(refused.draws_made, 0, "{refused:?}");
    assert_eq!(refused.draws_refused.of(Unresolved::Memory), 1);
}

/// A lane given every region a wide draw's entries read.
const WIDE_LANE: LaneLaunch = LaneLaunch {
    wave: Wave::Wave64,
    pixel_quads: false,
    barycentrics: None,
    wide: true,
    learns: false,
    stores: false,
    vgprs: VGPRS,
};
/// The table [`COLOUR_PIXEL`] reads, past the tables of any first stage,
/// and the SGPR its low half is in, the next launched with 0.
const COLOUR_TABLE: u8 = 3;
const COLOUR_TABLE_SGPR: u8 = 12;

/// A pixel program that draws the four floats at the start of the buffer
/// whose descriptor is in slot 0 of table [`COLOUR_TABLE`], exported as the
/// pixel shape does; synthetic encodings.
#[rustfmt::skip]
const COLOUR_PIXEL: &[u32] = &[
    0xf404_0006, 0xfa00_0000, // s_load_dwordx2 s[0:1], s[12:13], 0x0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf408_0300, 0xfa00_0000, // s_load_dwordx4 s[12:15], s[0:1], 0x0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x7e00_020c, // v_mov_b32_e32 v0, s12
    0x7e02_020d, // v_mov_b32_e32 v1, s13
    0x7e04_020e, // v_mov_b32_e32 v2, s14
    0x7e06_020f, // v_mov_b32_e32 v3, s15
    0x5e10_0300, // v_cvt_pkrtz_f16_f32_e32 v8, v0, v1
    0x5e12_0702, // v_cvt_pkrtz_f16_f32_e32 v9, v2, v3
    0xf800_1c0f, 0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
    0xbf81_0000, // s_endpgm
];

/// Writes `floats` at the start of `buffer` and its V# into slot 0 of the
/// table at the start of `table`, slot 1 `second`.
fn write_table_of(
    table: &Allocation,
    buffer: &Allocation,
    floats: &[f32],
    second: [u8; DESCRIPTOR_BYTES],
) {
    // SAFETY: a few floats in a live allocation, which the replayer has
    // finished with.
    unsafe { std::ptr::copy_nonoverlapping(floats.as_ptr(), buffer.0.cast(), floats.len()) };
    let record = raw_record(buffer.address(), std::mem::size_of_val(floats) as u32);
    write_table(table.address(), &[record, second]);
}

/// The pixels of `title`'s target.
fn target_pixels(gpu: &GpuContext, title: &Title) -> Vec<[u32; CHANNELS]> {
    let target = title.heaps().host_target(RESOURCE).expect("a host target");
    Readback::of(gpu, &target)
}

/// What this proves (§12.4 step 93): the pixel entry of a mesh pipeline
/// reads a buffer through a table its rows alone name, each in a commit of
/// its own, past the regions of the mesh stage's table and buffer: every
/// triangle in that buffer's colour and no stop. With that table in no held
/// commit the draw is refused `Memory`.
#[test]
fn a_mesh_draws_pixel_reads_a_buffer_through_a_table_it_alone_names() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let apart: Vec<Allocation>;
    let mut sources = table_mesh_sources();
    sources.push(Source {
        first: COLOUR_TABLE_SGPR,
        kind: SourceKind::Table {
            parameter: COLOUR_TABLE,
        },
    });
    let described = Listed {
        pipelines: vec![mesh_pipeline_of(
            &mesh_group_of_table(),
            &lower_lane_with(COLOUR_PIXEL, STEP_LIMIT, WIDE_LANE),
            sources,
            [&[(READ_TABLE, 0)], &[(COLOUR_TABLE, 0)]],
        )],
        asked: AtomicUsize::new(0),
    };
    let title = Title::of(&gpu, described, [MESH].into(), |dwords| {
        dwords.fill(UNTOUCHED)
    });
    apart = places_apart(&title)
        .filter_map(|at| Allocation::at(at, UNTOUCHED))
        .take(4)
        .collect();
    let [table, scene, colours, colour] = &apart[..] else {
        panic!("no room for four allocations above 4 GiB");
    };
    for allocation in &apart {
        allocation.commit(title.heaps());
    }
    write_table(table.address(), &[write_mesh_scene(scene.address())]);
    write_table_of(colours, colour, &IMAGE_COLOUR, [0; DESCRIPTOR_BYTES]);
    let list = |colours| {
        let tables = [
            (1, title.host as u64 + STORE_TABLE_AT as u64),
            (u32::from(READ_TABLE), table.address()),
            (u32::from(COLOUR_TABLE), colours),
        ];
        let groups = Command::DispatchMesh {
            x: FIRST_GROUP + GROUPS,
            y: 1,
            z: 1,
        };
        mesh_list_of(title.host as u64, &tables, groups)
    };
    let made = Executed {
        draws_waited: 1,
        ..table_mesh_made()
    };
    assert_eq!(title.execute(&list(colours.address())), made);
    assert_scene_drawn_in(&gpu, &title, Some(IMAGE_COLOUR.map(f32::to_bits)));

    let refused = title.execute(&list(UNHELD_AT));
    assert_eq!(refused.draws_made, 0, "{refused:?}");
    assert_eq!(refused.draws_refused.of(Unresolved::Memory), 1);
}

/// [`FETCH_POSITION`] with the position's last channel loaded from the
/// start of the buffer whose descriptor is in slot 0 of table 1, in place
/// of 1.0. The table's low half is in s8, and s9 is launched with 0.
#[rustfmt::skip]
const FETCH_AND_LOAD: &[u32] = &[
    0xbe84_2104, // s_swappc_b64 s[4:5], s[4:5]
    0xf404_0004, 0xfa00_0000, // s_load_dwordx2 s[0:1], s[8:9], 0x0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf400_0000, 0xfa00_0000, // s_load_dword s0, s[0:1], 0x0
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x7e0e_0200, // v_mov_b32_e32 v7, s0
    0xf800_08cf, 0x0706_0504, // exp pos0 v4, v5, v6, v7 done
    0xf800_020f, 0x0706_0504, // exp param0 v4, v5, v6, v7
    0xbf81_0000, // s_endpgm
];

/// The description of [`FETCH_AND_LOAD`] and [`COLOUR_PIXEL`], launched from
/// their two tables and no root view, the pixel's rows naming two slots.
fn table_draw() -> DrawPipeline<'static> {
    let source = |first, parameter| Source {
        first,
        kind: SourceKind::Table { parameter },
    };
    let launch = SgprLaunch {
        sources: vec![
            source(PAIR_FIRST, 1),
            source(COLOUR_TABLE_SGPR, COLOUR_TABLE),
        ],
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    };
    DrawPipeline {
        launch: Ok(Box::leak(Box::new(launch))),
        fetch: Box::leak(Box::new([position_facts()])),
        table_slots: [&[(1, 0)], &[(COLOUR_TABLE, 0), (COLOUR_TABLE, 1)]],
        ..pipeline_with(
            &lower_lane_fetching(FETCH_AND_LOAD, STEP_LIMIT, &position_fetch(), true),
            &lower_lane_with(COLOUR_PIXEL, STEP_LIMIT, WIDE_LANE),
        )
    }
}

/// What this proves (§12.4 step 93): a draw with no mesh whose stages name
/// two tables reads through each, a buffer behind each, and its fetched
/// vertices, all in commits of their own, with no stop. A slot the rows name
/// whose buffer is in no held commit, never read, is counted and the draw
/// the same. In one host list with a draw given two regions, each drawn
/// after the other, both draw what they do alone. A dispatch of the same
/// execute that writes the colour's commit, a region past the first two,
/// gets a host list of its own. With the later table in no held commit the
/// draw is refused `Memory`.
#[test]
fn a_draw_reads_through_every_table_its_stages_name() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const NARROW: usize = 0;
    const WIDE: usize = 1;
    // Declared first, so freed after the heaps.
    let apart: Vec<Allocation>;
    let described = Listed {
        pipelines: vec![
            pipeline_of(&lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT)),
            table_draw(),
        ],
        asked: AtomicUsize::new(0),
    };
    let described = DrawsAndCounts(described, counts());
    let title = Title::of(&gpu, described, [NARROW, WIDE].into(), |dwords| {
        dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
        write_fetched(dwords);
    });
    apart = places_apart(&title)
        .filter_map(|at| Allocation::at(at, UNTOUCHED))
        .take(4)
        .collect();
    let [scales, scale, colours, colour] = &apart[..] else {
        panic!("no room for four allocations above 4 GiB");
    };
    for allocation in &apart {
        allocation.commit(title.heaps());
    }
    const SCALE: f32 = 2.0;
    write_table_of(scales, scale, &[SCALE], [0; DESCRIPTOR_BYTES]);
    write_table_of(colours, colour, &IMAGE_COLOUR, [0; DESCRIPTOR_BYTES]);
    let wide = |colours, clear| {
        let root = (0, title.address);
        // Past its commit's end: one buffer, unlike several (step 141), need
        // not be given whole.
        let buffer = Some(VertexBuffer {
            size: HOST_BYTES as u32 + FETCHED_STRIDE,
            ..title.fetched()
        });
        let mut list = list_into(FLOAT4, RESOURCE, WIDE, root, buffer, 0, clear);
        for (index, handle) in [(1, scales.address()), (COLOUR_TABLE.into(), colours)] {
            list.push(Command::GraphicsRootTable { index, handle });
        }
        list.push(Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        });
        list
    };
    let drawing = wide(colours.address(), true);
    let counted = |executed: Executed| {
        (
            executed.draws_made,
            executed.stops_reached,
            executed.slots_in_no_commit,
        )
    };
    assert_eq!(counted(title.execute(&drawing)), (1, 0, 0));
    let drawn = target_pixels(&gpu, &title);
    let clear = [CLEAR.to_bits(); CHANNELS];
    let corner = [0, 1, 2].map(|n| fetched_vertex(n).0.map(|c| c / SCALE));
    let in_colour = IMAGE_COLOUR.map(f32::to_bits);
    assert!(triangle_drawn(&drawn, SIDE, &corner, in_colour, clear) > 0);

    write_table_of(colours, colour, &IMAGE_COLOUR, store_record(UNHELD_AT));
    assert_eq!(counted(title.execute(&drawing)), (1, 0, 1));
    assert!(target_pixels(&gpu, &title) == drawn);
    write_table_of(colours, colour, &IMAGE_COLOUR, [0; DESCRIPTOR_BYTES]);

    let narrow = |clear| list(NARROW, 0, title.address, 3, clear);
    assert_eq!(counted(title.execute(&narrow(true))), (1, 0, 0));
    let mut both = target_pixels(&gpu, &title);
    for (pixel, over) in both.iter_mut().zip(&drawn) {
        if *over != clear {
            *pixel = *over;
        }
    }
    let sent = gpu.queue().timeline().sent();
    let again = wide(colours.address(), false);
    let turns = [&narrow(true), &again, &narrow(false), &again];
    assert_eq!(counted(title.execute_all(&turns)), (4, 0, 0));
    assert_eq!(gpu.queue().timeline().sent(), sent + 1, "one host list");
    assert!(target_pixels(&gpu, &title) == both);

    // Past the colour, in its commit, which holds the descriptor the
    // dispatch's table is given a region for.
    let count = colour.address() + (ALLOCATION_BYTES - DESCRIPTOR_BYTES) as u64;
    let writes = count_list(Some(count), [1, 1, 1]);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&[&drawing, &writes]);
    assert_eq!((executed.draws_made, executed.dispatches_made), (1, 1));
    assert_eq!(executed.stops_reached, 0);
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 2,
        "the draw's list, then the dispatch's"
    );
    assert_eq!(dwords_at(count, 4), [UNTOUCHED + GROUP_LANES]);

    let refused = title.execute(&wide(UNHELD_AT, true));
    assert_eq!(refused.draws_made, 0, "{refused:?}");
    assert_eq!(refused.draws_refused.of(Unresolved::Memory), 1);
}

/// The SGPRs [`heap_load`] takes the view heap's low half and a record's
/// index, a root constant, from, and that constant's root parameter. The
/// SGPR between them is launched with 0.
const DRAW_HEAP_SGPR: u8 = 12;
const DRAW_INDEX_SGPR: u8 = 14;
const DRAW_INDEX_PARAMETER: u8 = 4;

/// Loads s[0:1], the address in the V# of the view heap record `past`
/// records after the one a root constant indexes; synthetic encodings.
#[rustfmt::skip]
fn heap_load(past: u32) -> [u32; 3] {
    [
        0x8f0e_850e, // s_lshl_b32 s14, s14, 5
        0xf404_0006, 0x1c00_0000 + past * DESCRIPTOR_BYTES as u32, // s_load_dwordx2 s[0:1], s[12:13], s14 offset:32*past
    ]
}

/// What this proves (§12.4 step 104): a mesh stage, a vertex stage and the
/// pixel stage of each load a V# off the bound view heap at a root constant,
/// through the low half their launch gives them, and read its buffer. The
/// heap is in a commit of its own, and so are the buffers, 4 GiB above the
/// heap's, so that theirs would serve the heap's low half were it given
/// first. The table that names the buffers' commit lies in the root view's,
/// so the first table's region has no bytes. Every triangle is right
/// and no stop. With no heap bound each draw is refused `ViewHeapUnbound`,
/// and with the heap in no held commit `Memory`.
#[test]
fn each_stage_of_a_draw_loads_off_the_view_heap_in_a_commit_of_its_own() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const PLAIN: usize = MESH + 1;
    const SCALE: f32 = 2.0;
    // Declared first, so freed after the heaps.
    let (heap, buffers);
    let table_1 = Source {
        first: PAIR_FIRST,
        kind: SourceKind::Table { parameter: 1 },
    };
    let off_heap = [
        Source {
            first: DRAW_HEAP_SGPR,
            kind: SourceKind::ViewHeap,
        },
        Source {
            first: DRAW_INDEX_SGPR,
            kind: SourceKind::Constants {
                parameter: DRAW_INDEX_PARAMETER,
                count: 1,
            },
        },
    ];
    let mesh = [&heap_load(0)[..], &mesh_group_of_table()[2..]].concat();
    let vertex = [&FETCH_AND_LOAD[..1], &heap_load(1), &FETCH_AND_LOAD[3..]].concat();
    let pixel = [&heap_load(2)[..], &COLOUR_PIXEL[2..]].concat();
    let pixel = lower_lane_with(&pixel, STEP_LIMIT, WIDE_LANE);
    let plain = SgprLaunch {
        sources: [&[table_1][..], &off_heap].concat(),
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    };
    let described = Listed {
        pipelines: vec![
            mesh_pipeline_of(
                &mesh,
                &pixel,
                [&table_mesh_sources()[..], &off_heap].concat(),
                [&[(READ_TABLE, 0)], &[]],
            ),
            DrawPipeline {
                launch: Ok(Box::leak(Box::new(plain))),
                fetch: Box::leak(Box::new([position_facts()])),
                table_slots: [&[(1, 0)], &[]],
                ..pipeline_with(
                    &lower_lane_fetching(&vertex, STEP_LIMIT, &position_fetch(), true),
                    &pixel,
                )
            },
        ],
        asked: AtomicUsize::new(0),
    };
    let title = Title::of(&gpu, described, [MESH, PLAIN].into(), write_fetched);
    (heap, buffers) = places_apart(&title)
        .find_map(|at| {
            let heap = Allocation::at(at, UNTOUCHED)?;
            Some((heap, Allocation::at(at + (1 << 32), UNTOUCHED)?))
        })
        .expect("room for two allocations 4 GiB apart");
    heap.commit(title.heaps());
    buffers.commit(title.heaps());
    let scene = write_mesh_scene(buffers.address());
    // Past the scene, in its commit.
    let floats = [&[SCALE][..], &IMAGE_COLOUR].concat();
    let scale = buffers.address() + (ALLOCATION_BYTES / 2) as u64;
    // SAFETY: a few floats in a live allocation, not yet shared.
    unsafe { std::ptr::copy_nonoverlapping(floats.as_ptr(), scale as *mut f32, floats.len()) };
    let records = [scene, raw_record(scale, 4), raw_record(scale + 4, 16)];
    for (index, record) in (HEAP_LOADS_INDEX..).zip(records) {
        write_heap_record_at(heap.address(), index, record);
    }
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(table, &[scene]);

    // `list` with the view heap at `start` bound, the index set, then `draw`.
    let drawing = |mut list: Recording, start: Option<u64>, draw| {
        let values = list.copy(&HEAP_LOADS_INDEX.to_le_bytes()).unwrap();
        let index = DRAW_INDEX_PARAMETER.into();
        list.push(Command::GraphicsRootConstants { index, values });
        list.push(Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap: start.map(|start| ViewHeap {
                start,
                bytes: ALLOCATION_BYTES as u64,
            }),
        });
        list.push(draw);
        list
    };
    let bound_table = |index| Command::GraphicsRootTable {
        index,
        handle: table,
    };
    let mesh_draw = |start| {
        let host = title.host as u64;
        let list = mesh_list_of(host, &[(1, table)], bound_table(READ_TABLE.into()));
        let groups = Command::DispatchMesh {
            x: FIRST_GROUP + GROUPS,
            y: 1,
            z: 1,
        };
        drawing(list, start, groups)
    };
    let plain_draw = |start| {
        let root = (0, title.address);
        let buffer = Some(title.fetched());
        let mut list = list_into(FLOAT4, RESOURCE, PLAIN, root, buffer, 0, true);
        list.push(bound_table(1));
        let vertices = Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 0,
        };
        drawing(list, start, vertices)
    };
    let made = |executed: Executed| (executed.draws_made, executed.stops_reached);
    let colour = IMAGE_COLOUR.map(f32::to_bits);
    assert_eq!(
        made(title.execute(&mesh_draw(Some(heap.address())))),
        (1, 0)
    );
    assert_scene_drawn_in(&gpu, &title, Some(colour));
    assert_eq!(
        made(title.execute(&plain_draw(Some(heap.address())))),
        (1, 0)
    );
    let corner = [0, 1, 2].map(|n| fetched_vertex(n).0.map(|c| c / SCALE));
    let clear = [CLEAR.to_bits(); CHANNELS];
    let pixels = target_pixels(&gpu, &title);
    assert!(triangle_drawn(&pixels, SIDE, &corner, colour, clear) > 0);

    for (start, why) in [
        (None, Unresolved::ViewHeapUnbound),
        (Some(UNHELD_AT), Unresolved::Memory),
    ] {
        for list in [mesh_draw(start), plain_draw(start)] {
            let refused = title.execute(&list);
            assert_eq!(refused.draws_made, 0, "{refused:?}");
            assert_eq!(refused.draws_refused.of(why), 1, "{refused:?}");
        }
    }
}

/// What this proves (§12.4 step 111): a host list holds as many draws as the
/// log names of one that failed, and one more starts a second. A refused
/// draw, before them and after them, counts nothing and starts none. The
/// draws lie on each other and each is blended by a factor of its own, so
/// one drawn twice, left out or out of order shows: over two lists they
/// leave the pixels an execute of each leaves.
#[test]
fn a_host_list_holds_as_many_draws_as_the_log_names_of_a_failed_one() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let mut state = OPAQUE;
    for target in &mut state.blend.targets {
        target.blend = true;
        target.destination = D3D12_BLEND_BLEND_FACTOR.0 as u32;
    }
    let described = Listed {
        pipelines: vec![DrawPipeline {
            state: Box::leak(Box::new(state)),
            ..pipeline_of(&lower_lane(VERTEX_FROM_SGPRS, STEP_LIMIT))
        }],
        asked: AtomicUsize::new(0),
    };
    let title = Title::of(&gpu, described, [DRAWS].into(), |dwords| {
        dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
    });
    // A refused draw, the made `draws`, then another refused one.
    let blended = |draws: Range<usize>, clear| {
        let mut r = list(DRAWS, 0, UNTRACKED, 3, clear);
        let made = draws.map(|n| (title.address, n));
        for (address, n) in made.chain([(UNTRACKED, 0)]) {
            let factor = (n + 1) as f32 / (2 * HANG_PIECES_LOGGED) as f32;
            let factor = r.copy(&le(&[factor; CHANNELS])).unwrap();
            r.push(Command::BlendFactor(factor));
            r.push(Command::GraphicsRootView {
                index: 0,
                address,
                kind: Some(Descriptor::Srv),
            });
            r.push(Command::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            });
        }
        r
    };
    let most = HANG_PIECES_LOGGED;
    let [whole, cut] = [(most, 1), (most + 1, 2)].map(|(draws, lists)| {
        let sent = gpu.queue().timeline().sent();
        let executed = title.execute(&blended(0..draws, true));
        let refused = executed.draws_refused.of(Unresolved::Memory);
        assert_eq!((executed.draws_made, refused), (draws as u64, 2));
        assert_eq!(gpu.queue().timeline().sent(), sent + lists, "{draws} draws");
        target_pixels(&gpu, &title)
    });
    assert_eq!(waits_inside(&title), 1);
    assert!(whole != cut, "the draw in the second list shows");
    for n in 0..=most {
        assert_eq!(title.execute(&blended(n..n + 1, n == 0)).draws_made, 1);
    }
    assert!(target_pixels(&gpu, &title) == cut);
}

/// What this proves (§12.4 step 111): a draw that starts a list is noted as
/// reading its index buffer in that list, not in the one before: a dispatch
/// after it that writes the buffer's commit, which nothing else reads,
/// starts a third.
#[test]
fn a_draw_that_starts_a_list_reads_its_index_buffer_in_that_list() {
    const INDICES: [u32; 3] = [0, 1, 2];
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let written = Allocation::of(0);
    let described = DrawsAndCounts(described(), counts());
    let title = Title::of(&gpu, described, [DRAWS].into(), |dwords| {
        dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
    });
    written.commit(title.heaps());
    // Past the count, in its commit.
    let indices = written.address() + (ALLOCATION_BYTES / 2) as u64;
    // SAFETY: a few dwords in a live allocation no list uses yet.
    unsafe { std::ptr::copy_nonoverlapping(INDICES.as_ptr(), indices as *mut u32, INDICES.len()) };
    let plain = list(DRAWS, 0, title.address, 3, false);
    // The last plain draw, then the indexed one.
    let mut indexed = list(DRAWS, 0, title.address, 3, false);
    indexed.push(Command::IndexBuffer(Some(IndexBuffer {
        address: indices,
        size: std::mem::size_of_val(&INDICES) as u32,
        format: IndexFormat::R32,
    })));
    indexed.push(Command::DrawIndexed {
        indices: INDICES.len() as u32,
        instances: 1,
        start_index: 0,
        base_vertex: 0,
        start_instance: 0,
    });
    let dispatch = count_list(Some(written.address()), [1, 1, 1]);
    let mut lists = vec![&plain; HANG_PIECES_LOGGED - 1];
    lists.extend([&indexed, &dispatch]);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&lists);
    let made = (executed.draws_made, executed.dispatches_made);
    assert_eq!(made, (HANG_PIECES_LOGGED as u64 + 1, 1), "{executed:?}");
    assert_eq!(gpu.queue().timeline().sent(), sent + 3);
    assert_eq!(dwords_at(written.address(), 4), [GROUP_LANES]);
}

/// What this proves (§12.4 steps 82, 86 and 111): a host list holds the
/// passes of the mesh draws and dispatches of an execute up to the most,
/// whichever comes first, a mesh draw of fewer passes counted as a plain
/// draw is; one pass more starts a second list. The draw reads nothing the
/// dispatches write, so no list is split for that.
#[test]
fn a_host_list_holds_the_most_passes_of_mesh_draws_and_dispatches_together() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let apart: Vec<Allocation>;
    let title = table_mesh_title(&gpu);
    apart = places_apart(&title)
        .filter_map(|at| Allocation::at(at, UNTOUCHED))
        .take(2)
        .collect();
    let [target, counted] = &apart[..] else {
        panic!("no room for two allocations above 4 GiB");
    };
    target.commit(title.heaps());
    counted.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(
        table,
        &[write_mesh_scene(target.address()), [0; DESCRIPTOR_BYTES]],
    );
    let draw = table_mesh_list(&title, table);
    // A pass each.
    let dispatches = |count| {
        let mut list = count_list(Some(counted.address()), [1, 1, 1]);
        for _ in 1..count {
            list.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        }
        list
    };
    let most = COMPUTE_PASSES_MAX - DRAW_PASSES as u32;
    for (count, lists) in [(most, 1), (most + 1, 2)] {
        let writes = dispatches(count);
        for order in [[&draw, &writes], [&writes, &draw]] {
            let sent = gpu.queue().timeline().sent();
            let executed = title.execute_all(&order);
            let made = (executed.draws_made, executed.dispatches_made);
            assert_eq!(made, (1, u64::from(count)));
            assert_eq!(gpu.queue().timeline().sent(), sent + lists);
        }
    }
}

/// What this proves (§12.4 step 86): a mesh draw's buffer that runs on into
/// the commit after its base's is given both, a region each, and read with
/// no stop.
#[test]
fn a_mesh_draws_buffer_over_two_adjacent_commits_is_read_in_both() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Declared first, so freed after the heaps.
    let (before, after);
    let title = table_mesh_title(&gpu);
    (before, after) = places_apart(&title)
        .find_map(|at| {
            let before = Allocation::at(at, UNTOUCHED)?;
            let next = at + ALLOCATION_BYTES as u64;
            Some((before, Allocation::at(next, UNTOUCHED)?))
        })
        .expect("room for two adjacent allocations");
    before.commit(title.heaps());
    after.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    // The records lie on both sides of the boundary.
    let scene = write_mesh_scene(after.address() - 0x1000);
    write_table(table, &[scene, [0; DESCRIPTOR_BYTES]]);
    let executed = title.execute(&table_mesh_list(&title, table));
    let made = Executed {
        draws_waited: 1,
        ..table_mesh_made()
    };
    assert_eq!(executed, made);
    assert_scene_drawn(&gpu, &title);
}

/// What this proves (§12.4 step 127): a dispatch that writes a buffer over
/// two adjacent commits is kept apart, commit by commit, from what reaches
/// the same bytes through other buffers. Of its regions a mesh draw before
/// it read the last alone, which puts it in a host list of its own. In one
/// list, the dispatch after it, whose table lies in the second commit, adds
/// to a dword it stored, and the draw after both draws as before.
#[test]
fn a_dispatch_over_adjacent_commits_is_kept_apart_from_others_of_one_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made or declared first, so freed after the heaps.
    let stored = Allocation::of(UNTOUCHED);
    let run: Vec<Allocation>;
    let programs = Programs(vec![stores(vec![(0, 0)]), counts()]);
    let title = table_mesh_title_with(&gpu, programs);
    run = adjacent_clear_of_title(&title, 2, STORE_PATTERN);
    for allocation in run.iter().chain([&stored]) {
        allocation.commit(title.heaps());
    }
    let second = run[1].address();
    // The mesh scene lies past the stored bytes, in the second commit.
    let scene = write_mesh_scene(second + STORE_BYTES as u64);
    let drawn = title.host as u64 + STORE_TABLE_AT as u64;
    write_table(drawn, &[scene, [0; DESCRIPTOR_BYTES]]);
    let draw = table_mesh_list(&title, drawn);
    assert_eq!(title.execute(&draw).draws_made, 1);
    let pixels = assert_scene_drawn(&gpu, &title);

    write_table(stored.address(), &[store_record(second - STORED_BEFORE)]);
    let store = store_list(stored.address());
    // The first element that lies whole in the second commit.
    let element = u64::from(STORE_STRIDE) - 8;
    let add = dispatch_list(1, Some(second + element), [1, 1, 1]);
    for (lists, made, sends) in [
        (vec![&draw, &store], (1, 1), 2),
        (vec![&store, &add, &draw], (1, 2), 1),
    ] {
        let sent = gpu.queue().timeline().sent();
        let executed = title.execute_all(&lists);
        assert_eq!((executed.draws_made, executed.dispatches_made), made);
        assert_eq!(executed.stops_reached, 0, "{executed:?}");
        assert_eq!(gpu.queue().timeline().sent(), sent + sends);
        assert_eq!(assert_scene_drawn(&gpu, &title), pixels);
    }
    let mut dwords = dwords_at(second - STORED_BEFORE, STORE_BYTES);
    dwords[((STORED_BEFORE + element) / 4) as usize] -= GROUP_LANES;
    assert_stored(&dwords);
}

/// What this proves (§12.4 steps 46 and 80), compiled in line: a dispatch
/// whose launch names four tables, each in a commit of its own, is refused
/// at the fourth on the default entry's three regions, its program is
/// widened (counted once), and the dispatch is made on the wide entry: the
/// wave reads the fourth table, and every thread's record is stored.
#[test]
fn a_dispatch_whose_tables_pass_three_regions_runs_on_the_wide_entry() {
    /// The tables named and not read, the first in the title's region.
    const UNREAD: [u8; 3] = [0, 3, 4];
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let apart: Vec<Allocation>;
    let title = Title::of(&gpu, tables_store(&UNREAD), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    apart = places_apart(&title)
        .filter_map(|at| Allocation::at(at, UNTOUCHED))
        .take(UNREAD.len())
        .collect();
    assert_eq!(apart.len(), UNREAD.len(), "room above 4 GiB");
    for allocation in apart.iter().chain([&target]) {
        allocation.commit(title.heaps());
    }
    let first = title.host as u64 + STORE_TABLE_AT as u64;
    let handles = apart.iter().map(|a| a.address() + STORE_TABLE_AT as u64);
    let parameters = UNREAD.into_iter().chain([READ_TABLE]).map(u32::from);
    let tables: Vec<_> = parameters.zip([first].into_iter().chain(handles)).collect();
    let (_, read) = tables[UNREAD.len()];
    write_table(read, &[store_record(target.address())]);
    assert_eq!(widened(&title), 0);
    assert_eq!(
        title.execute(&store_list_of(&tables, STORE_GROUPS)),
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_eq!(widened(&title), 1);
    assert_stored(&dwords_at(target.address(), STORE_BYTES));
}

/// What this proves (§12.4 step 56), compiled in line: a dispatch on the
/// wide entry whose wave loads through a record only the wave reads (its
/// index is data) stops at that load and reports the address; the held
/// commit there is learned, and the next dispatch is given it in its table
/// (step 123), or as a region where FXC compiled the entry, whose text has
/// no table, and stores the loaded dword with no stop, the dispatch
/// counted learned once. With `give_no_learned_regions`
/// (`ANACONDA_LEARNED_REGIONS_NOT_GIVEN`) a fresh title's dispatches stop
/// every time and nothing is counted.
#[test]
fn a_stopped_wide_dispatch_teaches_its_program_the_commit_it_missed() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let given = match dxc::loaded() {
        Ok(_) => (0, 1, 1),
        Err(_) => (1, 0, 0),
    };
    let gpu = Arc::new(gpu);
    for not_given in [false, true] {
        // Made first, so freed after the heaps.
        let target = Allocation::of(STORE_PATTERN);
        let heaps = [Allocation::of(0), Allocation::of(0)];
        let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
        let learned = allocation_above_4_gib(HEAP_SOURCE);
        let (title, span, table) = learned_title(&gpu, &target, &heaps, &walked, &learned);
        if not_given {
            title.heaps().resolver().unwrap().give_no_learned_regions();
        }
        let first = title.execute(&heap_load_list(table, span));
        assert_eq!(first.dispatches_made, 1, "{first:?}");
        assert_eq!(first.heap_record_regions, 1, "{first:?}");
        assert!(first.stops_reached >= 1, "{first:?}");
        assert_eq!(first.regions_learned_from_stop, 0, "{first:?}");
        assert_eq!(widened(&title), 1);
        assert_ne!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
        target.fill(STORE_PATTERN);
        let second = title.execute(&heap_load_list(table, span));
        if not_given {
            assert!(second.stops_reached >= 1, "{second:?}");
            assert_eq!(second.regions_learned_from_stop, 0, "{second:?}");
            assert_ne!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
            assert_eq!(learned_given(&title), (0, 0, 0));
        } else {
            assert_eq!(learned_given(&title), given);
            assert_eq!(
                second,
                Executed {
                    dispatches_made: 1,
                    heap_record_regions: 1,
                    regions_learned_from_stop: 1,
                    ..Executed::default()
                }
            );
            assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], HEAP_SOURCE);
        }
    }
}

/// The commits `title`'s dispatches were given for earlier stops: as
/// regions, in how many tables, and by how many views of them.
fn learned_given(title: &Title) -> (u64, u64, u64) {
    let resolver = title.heaps().resolver().unwrap();
    let counts = resolver.learned_counts().expect("the resolver is idle");
    (counts.given, counts.tables.count, counts.views)
}

/// A program that adds up a chain of links (§12.4 step 123), each in
/// memory that only the one before names: its table's low half in s4, as
/// [`HEAP_LOADS`]'. It loads slot 0's buffer descriptor and the address of
/// the first link ([`DATA_INDEX_AT`] past the table), then link by link
/// four dwords ([`write_link`]), the next one's address and a value it
/// adds, until that address is 0; every thread stores the sum at the start
/// of slot 0's buffer.
const CHAIN: &[u32] = &[
    0xbe85_0380, // s_mov_b32 s5, 0
    0xf408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xfa00_0000,
    0xf404_0302, // s_load_dwordx2 s[12:13], s[4:5], 0x80
    0xfa00_0080,
    0xbe94_0380, // s_mov_b32 s20, 0
    WAIT_SCALAR,
    0xf408_0406, // s_load_dwordx4 s[16:19], s[12:13], 0x0
    0xfa00_0000,
    WAIT_SCALAR,
    0x8014_1314, // s_add_u32 s20, s20, s19
    0xbe8c_0410, // s_mov_b64 s[12:13], s[16:17]
    0x880e_1110, // s_or_b32 s14, s16, s17
    0xbf85_fff9, // s_cbranch_scc1 -7: the next link's load
    0x7e02_0214, // v_mov_b32 v1, s20
    0xe070_0000, // buffer_store_dword v1, off, s[8:11], 0
    0x8002_0100,
    0xbf81_0000, // s_endpgm
];
/// The bytes of a link.
const LINK_BYTES: u64 = 16;
/// Bytes from one of a [`chain_title`]'s tables to the next, past what a
/// dispatch's table read covers.
const CHAIN_TABLES: u64 = 0x400;

/// Writes at `at`, in an allocation of the test's, the link of [`CHAIN`]
/// that holds `value` and names the one at `next`, 0 for none.
fn write_link(at: u64, next: u64, value: u32) {
    let link = [next as u32, (next >> u32::BITS) as u32, 0, value];
    // SAFETY: the test's, which the replayer has finished with.
    unsafe { std::ptr::copy_nonoverlapping(link.as_ptr(), at as *mut u32, link.len()) };
}

/// The title of [`CHAIN`], its heap and the four regions its dispatches
/// are given by name as a [`learned_title`]'s, and the heap's span.
fn chain_title(
    gpu: &Arc<GpuContext>,
    heaps: &[Allocation],
    walked: &[Allocation],
) -> (Title, ViewHeap) {
    let memory = TitleHeaps::new(gpu.device().clone());
    chain_title_of(CHAIN, memory, gpu, heaps, walked)
}

/// As [`chain_title`] of `program`, launched as [`CHAIN`], over the title
/// heaps `memory`.
fn chain_title_of(
    program: &[u32],
    memory: TitleHeaps,
    gpu: &Arc<GpuContext>,
    heaps: &[Allocation],
    walked: &[Allocation],
) -> (Title, ViewHeap) {
    let Counts(heap_loads) = heap_loads();
    let chain = lowered_program(program, heap_loads.launch, vec![(0, 0)]);
    let fill = |dwords: &mut [u32]| dwords.fill(UNTOUCHED);
    let title = Title::of_heaps(memory, gpu, chain, BTreeSet::new(), fill);
    let heap = clear_of_title(&title, heaps);
    let span = ViewHeap {
        start: heap.address(),
        bytes: ALLOCATION_BYTES as u64,
    };
    four_region_heap_record(&title, span, heap, walked);
    (title, span)
}

/// A list of one dispatch of `title`'s [`CHAIN`] from the link at `first`,
/// by the title's table `n`, which stores the sum at `to`.
fn chain_list(title: &Title, span: ViewHeap, n: u64, first: u64, to: u64) -> Recording {
    let table = title.host as u64 + STORE_TABLE_AT as u64 + n * CHAIN_TABLES;
    write_table(table, &[store_record(to)]);
    // SAFETY: past the table's one record, in the title's allocation.
    unsafe { ((table + DATA_INDEX_AT) as *mut u64).write_unaligned(first) };
    heap_load_list(table, span)
}

/// Made dispatches, each whole.
fn made_whole(dispatches: u64) -> Executed {
    Executed {
        dispatches_made: dispatches,
        heap_record_regions: dispatches,
        ..Executed::default()
    }
}

/// What this proves (§12.4 step 123), compiled in line by DXC, whose
/// entries alone have the table: a dispatch whose loads walk twelve held
/// commits, in no order of their addresses and each named only by the one
/// before, stops at the first it is not given and learns one a dispatch;
/// once it has learned them all it runs whole and stores the right sum,
/// each read through its table. Before, four were kept, each new one in
/// place of the oldest, and it never ended.
#[test]
fn a_dispatch_learns_a_chain_of_twelve_commits_one_a_stop_then_runs_whole() {
    const LINKS: usize = 12;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let commits: [Allocation; LINKS] = std::array::from_fn(|_| allocation_above_4_gib(UNTOUCHED));
    let (title, span) = chain_title(&gpu, &heaps, &walked);
    target.commit(title.heaps());
    // Link n, at another place in each commit: every fifth commit in turn.
    let link = |n: usize| commits[n * 5 % LINKS].address() + n as u64 * 0x104;
    let value = |n: usize| 0x100_0001 * (n as u32 + 1);
    for (n, commit) in commits.iter().enumerate() {
        commit.commit(title.heaps());
        let next = if n + 1 < LINKS { link(n + 1) } else { 0 };
        write_link(link(n), next, value(n));
    }
    let list = || chain_list(&title, span, 0, link(0), target.address());
    for n in 0..LINKS {
        let stopped = title.execute(&list());
        assert_eq!(stopped.dispatches_made, 1, "{stopped:?}");
        assert!(stopped.stops_reached >= 1, "link {n}: {stopped:?}");
        // The one before's, counted by the execute after it.
        let taught = u64::from(n > 0);
        assert_eq!(stopped.regions_learned_from_stop, taught, "{stopped:?}");
    }
    let whole = title.execute(&list());
    assert_eq!(
        whole,
        Executed {
            regions_learned_from_stop: 1,
            ..made_whole(1)
        }
    );
    let sum = (0..LINKS).map(value).fold(0, u32::wrapping_add);
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], sum);
    // None as a region; a table of one commit, then of each more.
    let tables = LINKS as u64;
    assert_eq!(
        learned_given(&title),
        (0, tables, tables * (tables + 1) / 2)
    );
}

/// What this proves (§12.4 step 123): a learned commit gives its first and
/// its last dword; a load that runs one dword past it, and one at its
/// address with a high half of 0, which names no one commit, stop.
#[test]
fn a_learned_commit_gives_its_first_and_last_dword_and_nothing_past_it() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let commit = allocation_above_4_gib(0);
    let (title, span) = chain_title(&gpu, &heaps, &walked);
    for allocation in [&target, &commit] {
        allocation.commit(title.heaps());
    }
    let (first, end) = (commit.address(), commit.address() + ALLOCATION_BYTES as u64);
    // The first link's first dword is the commit's; the last one's value is
    // the commit's last.
    let last = end - LINK_BYTES;
    write_link(first, last, 0x1000);
    write_link(last, 0, 0x234);
    let execute = |at: u64| {
        target.fill(STORE_PATTERN);
        let executed = title.execute(&chain_list(&title, span, 0, at, target.address()));
        (executed, dwords_at(target.address(), STORE_BYTES)[0])
    };
    let (learning, _) = execute(first);
    assert!(learning.stops_reached >= 1, "{learning:?}");
    let (whole, sum) = execute(first);
    assert_eq!((whole.stops_reached, sum), (0, 0x1234), "{whole:?}");
    for outside in [last + 4, first & u64::from(u32::MAX)] {
        let (stopped, sum) = execute(outside);
        assert!(stopped.stops_reached >= 1, "{outside:#x}: {stopped:?}");
        assert_ne!(sum, 0x1234);
    }
    let (whole, sum) = execute(first);
    assert_eq!((whole.stops_reached, sum), (0, 0x1234), "{whole:?}");
}

/// What this proves (§12.4 step 123): in one host list a dispatch reads a
/// commit through its table, the next writes it as its slot 0's buffer, a
/// region, and the third reads it through the table again. The list is
/// split once, before the write, as the first read left the commit's
/// buffer in a read state; and the third dispatch reads the bytes the
/// second wrote.
#[test]
fn a_dispatch_that_writes_a_commit_read_by_a_table_splits_the_list_once() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let targets = [Allocation::of(STORE_PATTERN), Allocation::of(STORE_PATTERN)];
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let commits = [(); 2].map(|_| allocation_above_4_gib(0));
    let (title, span) = chain_title(&gpu, &heaps, &walked);
    for allocation in targets.iter().chain(&commits) {
        allocation.commit(title.heaps());
    }
    let [read, other] = commits.each_ref().map(Allocation::address);
    write_link(read, 0, 0x11);
    write_link(other, 0, 0x22);
    // The value of the link at `read`, its fourth dword.
    let written = read + LINK_BYTES - 4;
    let [before, after] = targets.each_ref().map(Allocation::address);
    let lists = [
        chain_list(&title, span, 0, read, before),
        chain_list(&title, span, 1, other, written),
        chain_list(&title, span, 2, read, after),
    ];
    // Each commit is learned at a stop of its own.
    for list in [&lists[0], &chain_list(&title, span, 3, other, after)] {
        let learning = title.execute(list);
        assert!(learning.stops_reached >= 1, "{learning:?}");
    }
    let splits = || title.heaps().counters().unwrap().list_splits.unwrap();
    let split = splits();
    let executed = title.execute_all(&lists.each_ref());
    assert_eq!(
        executed,
        Executed {
            regions_learned_from_stop: 1,
            ..made_whole(3)
        }
    );
    assert_eq!(splits() - split, 1, "before the write alone");
    let sum = |at| dwords_at(at, STORE_BYTES)[0];
    assert_eq!((sum(before), sum(after)), (0x11, 0x22));
}

/// What this proves (§12.4 step 123): a learned commit the title freed is
/// not given, and its bytes are read no more; one it mapped again at the
/// same address is read as it is now.
#[test]
fn a_learned_commit_freed_and_mapped_again_reads_its_new_bytes() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let old = allocation_above_4_gib(0);
    let (title, span) = chain_title(&gpu, &heaps, &walked);
    for allocation in [&target, &old] {
        allocation.commit(title.heaps());
    }
    let at = old.address();
    write_link(at, 0, 0x11);
    let execute = || {
        target.fill(STORE_PATTERN);
        let executed = title.execute(&chain_list(&title, span, 0, at, target.address()));
        let stopped = executed.stops_reached >= 1;
        (stopped, dwords_at(target.address(), STORE_BYTES)[0])
    };
    assert!(execute().0, "not learned yet");
    assert_eq!(execute(), (false, 0x11));
    let mut freed = Some(old);
    assert!(title.heaps().release(at, 0, &mut || {
        drop(freed.take());
        true
    }));
    // Mapped again between two executes: the base was not forgotten, and
    // the commit there now is another.
    let new = Allocation::at(at, 0).expect("the room just freed");
    write_link(at, 0, 0x22);
    new.commit(title.heaps());
    assert_eq!(execute(), (false, 0x22));
    let mut freed = Some(new);
    assert!(title.heaps().release(at, 0, &mut || {
        drop(freed.take());
        true
    }));
    // Freed: in no table, so the waves stop.
    let (stopped, sum) = execute();
    assert!(stopped && ![0x11, 0x22].contains(&sum), "{sum:#x}");
}

/// The one page at `at`, page `page` of the pool, as the run tells the
/// title's views.
fn page_view(at: u64, page: u64) -> PoolView {
    PoolView {
        at,
        len: ALLOCATION_BYTES as u64,
        page,
        writable: true,
        gpu_visible: true,
    }
}

/// What this proves (§12.4 step 123): a learned view of a pool page that
/// lies under a region of the dispatch too, a named slot's or one the heap
/// records' walk gave, is given as a region, as before the table, and never
/// in it: a buffer bound for writing and one bound for reading alone would
/// lie over the same bytes. A view of another page is read through the
/// table.
#[test]
fn a_learned_view_of_a_page_a_region_lies_over_is_a_region_too() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let views = [(); 3].map(|_| allocation_above_4_gib(0));
    let (title, span) = chain_title(&gpu, &heaps, &walked);
    // The first view is of the named buffer's page, the second of the one
    // the walk gives a region over, whichever of the two it is.
    let told = [&target, &walked[0], &walked[1]];
    for (view, page) in told.into_iter().chain(&views).zip([7, 8, 8, 7, 8, 9]) {
        let view = page_view(view.address(), page);
        title.heaps().pool_view(view).unwrap();
    }
    let [alias, walked_alias, apart] = views.each_ref().map(Allocation::address);
    write_link(alias, walked_alias, 0x1000);
    write_link(walked_alias, apart, 0x200);
    write_link(apart, 0, 0x34);
    let list = || chain_list(&title, span, 0, alias, target.address());
    for given in [(0, 0, 0), (1, 0, 0), (3, 0, 0)] {
        let learning = title.execute(&list());
        assert!(learning.stops_reached >= 1, "{learning:?}");
        assert_eq!(learned_given(&title), given);
    }
    let whole = title.execute(&list());
    assert_eq!(whole.stops_reached, 0, "{whole:?}");
    assert_eq!(dwords_at(target.address(), STORE_BYTES)[0], 0x1234);
    assert_eq!(learned_given(&title), (5, 1, 1));
}

/// A section of the title's page pool with views of one page of it each,
/// above 4 GiB, as the run maps physical pages; unmapped and closed on
/// drop, so made before the heaps that hold them.
struct PoolSection {
    handle: OsHandle,
    /// Each view's page in the section, and where it is mapped.
    views: Vec<(u64, *mut std::ffi::c_void)>,
}

impl PoolSection {
    /// The pages of the section, in one chunk.
    const PAGES: u64 = 4;
    /// The number of its first page in the pool.
    const FIRST: u64 = 1;

    /// One with a view of each of `pages`.
    fn of(pages: &[u64]) -> PoolSection {
        let bytes = Self::PAGES * ALLOCATION_BYTES as u64;
        let protect = PAGE_READWRITE | SEC_COMMIT;
        // SAFETY: a new unnamed section, closed in `drop`.
        let handle = unsafe {
            let name = PCWSTR::null();
            CreateFileMappingW(INVALID_HANDLE_VALUE, None, protect, 0, bytes as u32, name)
        };
        let handle = handle.unwrap();
        let map = |page: u64, at: u64| {
            let (from, at) = (page * ALLOCATION_BYTES as u64, Some(at as *const _));
            // SAFETY: a view of pages of the section at a free address,
            // unmapped in `drop`.
            unsafe { MapViewOfFileEx(handle, FILE_MAP_WRITE, 0, from as u32, ALLOCATION_BYTES, at) }
                .Value
        };
        let view = |&page: &u64| {
            let at = (0..ADJACENT_TRIES as u64)
                .map(|n| map(page, ABOVE_4_GIB + n * ABOVE_4_GIB_STEP))
                .find(|at| !at.is_null());
            (page, at.expect("room above 4 GiB"))
        };
        let views = pages.iter().map(view).collect();
        PoolSection { handle, views }
    }

    /// Tells `heaps` of the section and its views.
    fn tell(&self, heaps: &TitleHeaps) {
        heaps.pool_section(Section {
            first: Self::FIRST,
            pages: Self::PAGES,
            handle: self.handle.0 as usize,
        });
        for &(page, at) in &self.views {
            let view = page_view(at as u64, Self::FIRST + page);
            heaps.pool_view(view).unwrap();
        }
    }
}

impl Drop for PoolSection {
    fn drop(&mut self) {
        for &(_, at) in &self.views {
            // SAFETY: a view made in `of`, no longer used.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at }) }.unwrap();
        }
        // SAFETY: the section made in `of`, its views unmapped.
        unsafe { CloseHandle(self.handle) }.unwrap();
    }
}

/// What this proves (§12.4 step 123), with the title's page pool kept in
/// card memory by chunk (`ANACONDA_POOL_VRAM`): a learned view is read from
/// its chunk's twin, at the place of its page there and not at the twin's
/// start. Then, in one host list, a dispatch reads the page through its
/// table, the next writes it through another view of it, for which the
/// chunk leaves card memory, and the third reads the bytes written, through
/// a heap over the view alone.
#[test]
fn a_learned_view_is_read_at_its_page_of_its_pool_chunks_twin() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let targets = [Allocation::of(STORE_PATTERN), Allocation::of(STORE_PATTERN)];
    let heaps = [Allocation::of(0), Allocation::of(0)];
    let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
    let other = allocation_above_4_gib(0);
    let pool = PoolSection::of(&[2, 2]);
    let memory = TitleHeaps::new(gpu.device().clone())
        .with_pool_vram(true, None, true, Some(gpu.adapter().clone()))
        .without_pool_trim_thread();
    let (title, span) = chain_title_of(CHAIN, memory, &gpu, &heaps, &walked);
    for allocation in targets.iter().chain([&other]) {
        allocation.commit(title.heaps());
    }
    pool.tell(title.heaps());
    let [read, other_view] = [0, 1].map(|n| pool.views[n].1 as u64);
    write_link(read, 0, 0x11);
    write_link(other.address(), 0, 0x22);
    let twins = || {
        let seen = title.heaps().counters().unwrap().pool.unwrap();
        (seen.twin_chunks, seen.written_chunks)
    };
    let [before, after] = targets.each_ref().map(Allocation::address);
    let sum = |at| dwords_at(at, STORE_BYTES)[0];
    // Each commit is learned at a stop of its own.
    for first in [read, other.address()] {
        let learning = title.execute(&chain_list(&title, span, 3, first, before));
        assert!(learning.stops_reached >= 1, "{learning:?}");
    }
    let whole = title.execute(&chain_list(&title, span, 3, read, before));
    assert_eq!((whole.stops_reached, sum(before)), (0, 0x11), "{whole:?}");
    assert_eq!(twins(), (1, 0), "read from the chunk's twin");
    targets[0].fill(STORE_PATTERN);
    let written = other_view + LINK_BYTES - 4;
    let lists = [
        chain_list(&title, span, 0, read, before),
        chain_list(&title, span, 1, other.address(), written),
        chain_list(&title, span, 2, read, after),
    ];
    let executed = title.execute_all(&lists.each_ref());
    assert_eq!(executed.dispatches_made, 3, "{executed:?}");
    assert_eq!(executed.stops_reached, 0, "{executed:?}");
    assert_eq!((sum(before), sum(after)), (0x11, 0x22));
    assert_eq!(twins(), (0, 1), "the write keeps the chunk in system RAM");
}

/// A made-up base above 4 GiB that no test commits, below every place one
/// tries ([`ABOVE_4_GIB`]): a named slot's buffer in no held commit (§12.4
/// step 48).
const UNHELD_AT: u64 = ABOVE_4_GIB - (1 << 32) + 0x1000;

/// What this proves (§12.4 step 48): a named slot whose buffer lies at a
/// base above 4 GiB in no held commit is passed over, not refused: with
/// the program storing through slot 0 only, a passed-over slot 1 leaves
/// the dispatch made, counted once, with no stop and slot 0's buffer
/// stored; a passed-over slot 0, which the program stores through, is
/// made, counted, and its waves stop (`PLACE_NOT_GIVEN`). With
/// `refuse_unheld_slots` (`ANACONDA_UNHELD_SLOT_REFUSED`) the same
/// dispatch is refused `Memory` and nothing is counted passed over.
#[test]
fn a_slot_in_no_held_commit_above_4_gib_is_passed_over_or_refused_by_the_switch() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let target = Allocation::of(STORE_PATTERN);
    let title = Title::of(
        &gpu,
        stores(vec![(0, 0), (0, 1)]),
        BTreeSet::new(),
        |dwords| {
            dwords.fill(UNTOUCHED);
        },
    );
    target.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;

    // Slot 1, never stored through, passed over.
    write_table(
        table,
        &[store_record(target.address()), store_record(UNHELD_AT)],
    );
    let executed = title.execute(&store_list(table));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            slots_in_no_commit: 1,
            ..Executed::default()
        }
    );
    assert_stored(&dwords_at(target.address(), STORE_BYTES));

    // Slot 0, stored through, passed over: made, and its waves stop.
    write_table(
        table,
        &[store_record(UNHELD_AT), store_record(target.address())],
    );
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(executed.slots_in_no_commit, 1, "{executed:?}");
    assert!(executed.stops_reached >= 1, "{executed:?}");

    // The switch refuses it as before.
    title.heaps().resolver().unwrap().refuse_unheld_slots();
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 0, "{executed:?}");
    assert_eq!(
        executed.dispatches_refused.of(Unresolved::Memory),
        1,
        "{executed:?}"
    );
    assert_eq!(executed.slots_in_no_commit, 0, "{executed:?}");
}

/// What this proves: a named slot that holds a free-list link, not a view
/// record, is a buffer of no records (§12.4 step 40): the dispatch is made,
/// its stores through that slot are dropped as out of range, and the
/// buffer in the next slot is unchanged.
#[test]
fn a_link_is_a_buffer_of_no_bytes() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let first = Allocation::of(STORE_PATTERN);
    let title = Title::of(
        &gpu,
        stores(vec![(0, 0), (0, 1), (0, 2)]),
        BTreeSet::new(),
        |dwords| dwords.fill(UNTOUCHED),
    );
    first.commit(title.heaps());
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    // A free-list link, as the title leaves a descriptor no view filled.
    let mut link = [0u8; DESCRIPTOR_BYTES];
    link[0] = 0x63;
    write_table(table, &[link, store_record(first.address())]);
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(
        executed
            .dispatches_refused
            .of(Unresolved::ComputeDescriptor),
        0,
        "{executed:?}"
    );
    let untouched = vec![STORE_PATTERN; STORE_BYTES / 4];
    assert!(dwords_at(first.address(), STORE_BYTES) == untouched);
}

/// What this proves: records in more regions than a dispatch is given, at
/// slots the program never reads a buffer from, are passed over (the slot
/// survey, made at the first refusal they cause, §12.4 step 26): the table
/// and a buffer in each of [`COMPUTE_REGIONS`] slots are one region too
/// many (`Refused::Regions`), the program reads a buffer from slot 0 only,
/// so the dispatch is made with two on the default entry, the program
/// not widened (§12.4 step 46), writes slot 0's buffer and leaves the
/// others unchanged. A buffer past the regions the launch block holds is
/// refused headless (`anaconda_memory::list::resolve` tests, `PastMost`).
#[test]
fn slots_never_read_as_buffers_are_passed_over_past_the_most_regions() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let buffers: Vec<Allocation> = (0..COMPUTE_REGIONS)
        .map(|_| Allocation::of(STORE_PATTERN))
        .collect();
    let slots = (0..COMPUTE_REGIONS as u16).map(|slot| (0, slot)).collect();
    let title = Title::of(&gpu, stores(slots), BTreeSet::new(), |dwords| {
        dwords.fill(UNTOUCHED);
    });
    for buffer in &buffers {
        buffer.commit(title.heaps());
    }
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let records: Vec<_> = buffers.iter().map(|b| store_record(b.address())).collect();
    write_table(table, &records);
    let executed = title.execute(&store_list(table));
    assert_eq!(executed.dispatches_made, 1, "{executed:?}");
    assert_eq!(widened(&title), 0, "two regions after the survey");
    assert_eq!(
        executed.dispatches_refused.of(Unresolved::Memory),
        0,
        "{executed:?}"
    );
    assert_stored(&dwords_at(buffers[0].address(), STORE_BYTES));
    let untouched = vec![STORE_PATTERN; STORE_BYTES / 4];
    for buffer in &buffers[1..] {
        assert!(dwords_at(buffer.address(), STORE_BYTES) == untouched);
    }
}

/// The table slots the wide resolver tests' program stores through: one
/// buffer region each, so with the table's region one past the default
/// entry's three after the slot survey passes over the slots before
/// them.
const WIDE_READ: [u16; 3] = [
    COMPUTE_REGIONS as u16 - 4,
    COMPUTE_REGIONS as u16 - 3,
    COMPUTE_REGIONS as u16 - 2,
];

/// The compute programs whose wide entry a dispatch asked for so far.
fn widened(title: &Title) -> usize {
    let counters = title.heaps().counters().expect("the host's counters");
    counters
        .compile
        .pipelines
        .expect("the pipelines' counts")
        .widened
}

/// That every buffer of `buffers`, one a table slot from 0, in a slot of
/// [`WIDE_READ`] was stored and every other is unchanged.
fn assert_stored_through_wide_read(buffers: &[Allocation]) {
    let untouched = vec![STORE_PATTERN; STORE_BYTES / 4];
    for (slot, buffer) in buffers.iter().enumerate() {
        let dwords = dwords_at(buffer.address(), STORE_BYTES);
        if WIDE_READ.contains(&(slot as u16)) {
            assert_stored(&dwords);
        } else {
            assert!(dwords == untouched, "slot {slot}");
        }
    }
}

/// What this proves (§12.4 step 46), compiled in line: a dispatch whose
/// program stores through the buffers in table slots [`WIDE_READ`], each
/// in a commit of its own, wants four regions after the slot survey
/// passes over the other slots: it is refused `PastMost` at the default
/// entry's three, its program is widened (counted once), and the
/// dispatch is given its regions again, bound over the wide root
/// signature, and made once: every read buffer is stored, through a
/// region past the third, and the others are unchanged.
#[test]
fn a_dispatch_writes_a_buffer_in_its_last_region() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let buffers: Vec<Allocation> = (1..COMPUTE_REGIONS)
        .map(|_| Allocation::of(STORE_PATTERN))
        .collect();
    let slots = (0..buffers.len() as u16).map(|slot| (0, slot)).collect();
    let title = Title::of(
        &gpu,
        stores_through(&WIDE_READ, slots),
        BTreeSet::new(),
        |dwords| {
            dwords.fill(UNTOUCHED);
        },
    );
    for buffer in &buffers {
        buffer.commit(title.heaps());
    }
    let table = title.host as u64 + STORE_TABLE_AT as u64;
    let records: Vec<_> = buffers.iter().map(|b| store_record(b.address())).collect();
    write_table(table, &records);
    assert_eq!(widened(&title), 0);
    let executed = title.execute(&store_list(table));
    assert_eq!(
        executed,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_eq!(widened(&title), 1);
    assert_stored_through_wide_read(&buffers);
}

/// Where [`a_dispatch_past_three_regions_waits_for_the_wide_entry_while_one_within_runs`]
/// keeps its second table: past the first's slots, in the same region.
const NARROW_TABLE_AT: usize = STORE_TABLE_AT + 0x1000;

/// What this proves (§12.4 step 46), compiled aside as the run compiles:
/// a dispatch of a program whose buffers fit in three regions is made on
/// its default entry; the first dispatch of the same program wanting
/// four regions after the survey, once that entry is made, starts the
/// wide entry and is refused as compiling, made nothing, and the
/// dispatches after are refused so until the wide entry is made on a
/// compile worker. Then it stores through every read buffer and leaves
/// the others unchanged, the program counted widened once, and a
/// dispatch that fits in three regions is still made, on the default
/// entry, with the wide one made.
#[test]
fn a_dispatch_past_three_regions_waits_for_the_wide_entry_while_one_within_runs() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let buffers: Vec<Allocation> = (1..COMPUTE_REGIONS)
        .map(|_| Allocation::of(STORE_PATTERN))
        .collect();
    let near = Allocation::of(STORE_PATTERN);
    let slots = (0..buffers.len() as u16).map(|slot| (0, slot)).collect();
    let title = Title::of_aside(
        &gpu,
        stores_through(&WIDE_READ, slots),
        BTreeSet::new(),
        |dwords| dwords.fill(UNTOUCHED),
    );
    for buffer in buffers.iter().chain([&near]) {
        buffer.commit(title.heaps());
    }
    let wide = title.host as u64 + STORE_TABLE_AT as u64;
    let records: Vec<_> = buffers.iter().map(|b| store_record(b.address())).collect();
    write_table(wide, &records);
    // Every slot names the one buffer: the table's region and its own.
    let narrow = title.host as u64 + NARROW_TABLE_AT as u64;
    write_table(narrow, &vec![store_record(near.address()); buffers.len()]);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let made_when_compiled = |table| loop {
        let executed = title.execute(&store_list(table));
        let compiling = executed
            .dispatches_refused
            .of(Unresolved::PipelineCompiling);
        if executed.dispatches_made == 1 || compiling == 0 || std::time::Instant::now() >= until {
            break executed;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    // The first dispatch starts the default entry compiling, refused
    // before its regions are asked for.
    let first = title.execute(&store_list(wide));
    assert_eq!(first.dispatches_made, 0, "{first:?}");
    let within = made_when_compiled(narrow);
    assert_eq!(within.dispatches_made, 1, "{within:?}");
    assert_stored(&dwords_at(near.address(), STORE_BYTES));
    let untouched = vec![STORE_PATTERN; STORE_BYTES / 4];
    for buffer in &buffers {
        assert!(dwords_at(buffer.address(), STORE_BYTES) == untouched);
    }
    assert_eq!(widened(&title), 0, "a dispatch within three widens nothing");
    // The default entry is made: this dispatch starts the wide one.
    let started = title.execute(&store_list(wide));
    assert_eq!(started.dispatches_made, 0, "{started:?}");
    assert_eq!(
        started.dispatches_refused.of(Unresolved::PipelineCompiling),
        1,
        "{started:?}"
    );
    assert_eq!(widened(&title), 1);
    let past = made_when_compiled(wide);
    assert_eq!(past.dispatches_made, 1, "{past:?}");
    assert_eq!(
        past.dispatches_refused.of(Unresolved::Memory),
        0,
        "{past:?}"
    );
    assert_stored_through_wide_read(&buffers);
    // With the wide entry made, a dispatch within three keeps the default.
    near.fill(STORE_PATTERN);
    let again = title.execute(&store_list(narrow));
    assert_eq!(
        again,
        Executed {
            dispatches_made: 1,
            ..Executed::default()
        }
    );
    assert_stored(&dwords_at(near.address(), STORE_BYTES));
    assert_eq!(widened(&title), 1);
}
