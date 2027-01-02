//! Draws on WARP through the draw form's vertex and pixel entries
//! (docs/shader-draw-form.md §6, step 4): the hand-written vertex and pixel
//! shapes of the corpus, lowered for one lane, drawn as points and as a
//! triangle into a float target that is read back and compared with what
//! `export::meaning` makes of the interpreter's exports for each vertex and
//! pixel. The points are drawn once more with `memory` a buffer placed in
//! a heap opened over host memory, as title memory is opened
//! (docs/shader-draw-form.md §9.6, "Memory at t0"). Rectangle lists are
//! drawn through the geometry entry too (design/rect-list.md §7), counting
//! how often each pixel is covered by blending.

mod store;
mod vertex_store;

use super::image::table;
use super::{colour_targets, compile, turn, uploaded, STALE};
use crate::corpus::image::{
    sampled_image, sampled_t, sampled_texels, IMAGE_SIZE, LAST_LEVEL, TITLE_SAMPLER, T_OFFSET,
};
use crate::corpus::mesh::pieces;
use crate::corpus::{program_of, quad, PIXEL_SHAPE, STEP_LIMIT, VERTEX_SHAPE};
use anaconda_d3d12::gpu::blit::{blob_bytes, buffer_desc, committed, texture_desc, transition};
use anaconda_d3d12::gpu::draw::{
    pipeline, root_signature, DrawPipelines, Targets, DRAW_MEMORY_ROOTS, GEOMETRY_STOPS_ROOT,
    IMAGE_ROOT, LAUNCH_ROOT, PIXEL_STOPS_ROOT, VERTEX_STOPS_ROOT, WRITTEN_ROOT,
};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::replay::Pipeline;
use anaconda_d3d12::gpu::title_memory::TitleMemory;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::list::replay::Unresolved;
use anaconda_memory::{Descriptions, DrawPipeline};
use anaconda_pipeline::launch::LaunchRefusal;
use anaconda_pipeline::{Carried, OPAQUE};
use anaconda_rdna::{Wave, EXP_PARAM_FIRST, EXP_POS_FIRST};
use anaconda_shader::container::PIXEL_LAUNCH;
use anaconda_shader::{
    give_images, lower_lane, lower_lane_with, lower_quad, memory_image, rectangle, triangle,
    ColourTarget, DrawStop, GeometryStop, LaneLaunch, Launch, Linkage, Lowered, PixelLaunch,
    Region, Stop, COMPUTE_REGIONS, GEOMETRY_PROFILE, PIXEL_PROFILE, VERTEX_PROFILE,
};
use anaconda_wave::export::{meaning, valid, ColourFormat, Output};
use anaconda_wave::float;
use anaconda_wave::image::{
    Image, MIP_FILTER_LINEAR, MIP_FILTER_POINT, SAMPLER_FORM, SNAP_LIMIT, SUBTEXEL_BITS,
    TEX_CLAMP_LAST_TEXEL, TEX_WRAP, XY_FILTER_ANISO_BILINEAR, XY_FILTER_BILINEAR, XY_FILTER_POINT,
};
use anaconda_wave::input::{setup, setup_halves, Param};
use anaconda_wave::launch::{LOD_FROM_QUAD, QUAD_NOT_READ};
use anaconda_wave::memory::Memory;
use anaconda_wave::{Error, Refusal, Wave64, LANES, QUAD_LANES};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    ID3DBlob, D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT,
};
use windows::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
};

/// The target's width and height in pixels.
const SIZE: u32 = 8;
/// Dwords of a target pixel: four 32-bit float channels.
pub(super) const CHANNELS: usize = 4;
/// What the target is cleared to: a value no pixel here draws.
pub(super) const CLEAR: f32 = -2.0;
/// The primitive mask the pixels are launched with, in M0 too.
const PRIM_MASK: u32 = 0x0000_5a5a;
/// The address the vertex shape's descriptor names (see `READ_MEMORY`).
pub(super) const MEMORY_BASE: u64 = 0x1_ffff_ff00;
/// Each vertex's depth.
pub(super) const DEPTH: f32 = 0.5;
/// What the vertex shape loads into its parameter's last channel.
pub(super) const PARAMETER_W: u32 = 0x1234_5678;
/// The vertex shape reads at the vertex index's bits 4 to 9, as a byte
/// offset: a vertex's four dwords are at index / 4.
const INDEX_STEP: u32 = 16;

/// A vertex index whose dwords are past the memory the vertex is given: its
/// load is refused, so the vertex stops.
pub(super) const OUTSIDE: u32 = 0x3f0;

/// The pixels three points are drawn at.
const POINTS: [(u32, u32); 3] = [(1, 2), (5, 3), (6, 6)];
/// The host allocation the in-place memory is opened over: one 64 KiB
/// allocation granule.
pub(super) const HOST_BYTES: usize = 1 << 16;
/// A triangle's corners in clip space, the first the provoking vertex.
pub(super) const TRIANGLE: [(f32, f32); 3] = [(-0.75, -0.75), (0.75, -0.5), (-0.25, 0.75)];

/// The vertex whose position and parameter come from memory dwords
/// `index / 4` on: x and y, the depth, then [`PARAMETER_W`].
pub(super) fn placed(memory: &mut Memory, index: u32, (x, y): (f32, f32)) {
    let first = (index / 4) as usize;
    let dwords = [x.to_bits(), y.to_bits(), DEPTH.to_bits(), PARAMETER_W];
    memory.dwords[first..first + 4].copy_from_slice(&dwords);
}

/// Clip space x and y of the centre of pixel `(px, py)`.
fn centre(at: (u32, u32)) -> (f32, f32) {
    centre_in(at, SIZE)
}

/// Clip space x and y of the centre of pixel `(px, py)` of a square target
/// `size` pixels across.
fn centre_in((px, py): (u32, u32), size: u32) -> (f32, f32) {
    let size = size as f32;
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
pub(super) fn vertex(memory: &Memory, index: u32) -> ([f32; 4], [u32; 4]) {
    let (position, parameters) = vertex_of(VERTEX_SHAPE, memory, index);
    (position, parameters[0])
}

/// [`vertex`] of `program`, which hands on parameters from 0 on: each one's
/// dwords.
fn vertex_of(program: &[u32], memory: &Memory, index: u32) -> ([f32; 4], Vec<[u32; 4]>) {
    let mut wave = launched(memory);
    wave.set_vgpr(0, 0, index);
    wave.run(program, u64::from(STEP_LIMIT)).unwrap();
    let any = ColourFormat::Abgr32;
    let position = match meaning(&wave.exports[&EXP_POS_FIRST], 0, any) {
        Ok(Output::Position(position)) => position.map(f32::from_bits),
        other => panic!("vertex {index}: {other:?}"),
    };
    let parameters = (EXP_PARAM_FIRST..).map_while(|target| wave.exports.get(&target));
    let parameters = parameters.map(|export| match meaning(export, 0, any) {
        Ok(Output::Parameter(parameter)) => parameter.map(|c| c.unwrap_or(0)),
        other => panic!("vertex {index}: {other:?}"),
    });
    (position, parameters.collect())
}

/// The interpreter's pixel given the parameter `parameter` as attribute 0:
/// its colour's dwords, red to alpha, zero where the export gives none.
pub(super) fn pixel(memory: &Memory, parameter: [u32; 4]) -> [u32; CHANNELS] {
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
pub(super) fn vertex_stop(memory: &Memory, index: u32) -> Stop {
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

/// The state of a title pipeline that blends by source alpha, culls back
/// faces and tests and writes depth: what `OPAQUE` leaves off.
fn blended_deep() -> Carried {
    let n = |value: i32| value as u32;
    let mut state = OPAQUE;
    for target in &mut state.blend.targets {
        target.blend = true;
        target.source = n(D3D12_BLEND_SRC_ALPHA.0);
        target.destination = n(D3D12_BLEND_INV_SRC_ALPHA.0);
    }
    state.rasterizer.cull_mode = n(D3D12_CULL_MODE_BACK.0);
    state.rasterizer.depth_bias_clamp = 0.5f32.to_bits();
    let depth = &mut state.depth_stencil;
    depth.depth = true;
    depth.depth_write_mask = n(D3D12_DEPTH_WRITE_MASK_ALL.0);
    depth.depth_function = n(D3D12_COMPARISON_FUNC_LESS_EQUAL.0);
    depth.stencil = true;
    depth.front.pass = n(D3D12_STENCIL_OP_REPLACE.0);
    state
}

/// The run's draw pipelines (`DrawPipelines`, what a title's graphics
/// pipeline makes under `ANACONDA_DRAW_PIPELINES`): made on WARP from the
/// shapes' entries, once for each description.
#[test]
fn draw_pipelines_are_made_once_for_each_description() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (vertex, pixel) = shape_entries();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    let described = |topology| shape_pipeline(&vertex, &pixel, topology);
    let triangles = described(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    assert_eq!(draws.make(&triangles), Ok(0));
    // Its entries' texts are dropped once compiled (§12.4 step 66); a new
    // pipeline of the same texts finds the entries by id.
    assert!(triangles.vertex.text().is_none() && triangles.pixel.unwrap().text().is_none());
    assert_eq!(
        draws.make(&described(D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT)),
        Ok(1)
    );
    assert_eq!(draws.make(&triangles), Ok(0));
    // The title's state is carried: the same entries blending, culling and
    // testing depth into a depth target are another pipeline, made once.
    let state = blended_deep();
    let deep = DrawPipeline {
        depth: DXGI_FORMAT_D24_UNORM_S8_UINT.0 as u32,
        state: &state,
        ..triangles
    };
    assert_eq!(draws.make(&deep), Ok(2));
    assert_eq!(draws.make(&deep), Ok(2));
    let culled_only = blended_deep();
    let culled = DrawPipeline {
        state: &Carried {
            blend: OPAQUE.blend,
            depth_stencil: OPAQUE.depth_stencil,
            ..culled_only
        },
        ..triangles
    };
    assert_eq!(draws.make(&culled), Ok(3));
    assert_eq!(draws.make(&triangles), Ok(0));
    // A rectangle list's geometry entry makes another pipeline, made once.
    let geometry = super::shared(rectangle(&[0], None));
    let rectangles = DrawPipeline {
        geometry: Some(geometry),
        ..triangles
    };
    assert_eq!(draws.make(&rectangles), Ok(4));
    assert_eq!(draws.make(&rectangles), Ok(4));
    // An entry the compiler refuses is named: DXC's 6.0 profile by
    // default (§12.4 step 42), FXC's where DXC is not found.
    let broken = DrawPipeline {
        pixel: Some(super::shared("not hlsl")),
        ..triangles
    };
    let refused = draws.make(&broken).unwrap_err();
    assert!(
        ["ps_6_0", "ps_5_0"]
            .iter()
            .any(|profile| refused.starts_with(&format!("the {profile} entry does not compile: "))),
        "{refused}"
    );

    // By the api's description number (first-draw PR I): made at its first
    // use, which waited for the compile, then found; one made at creation
    // is found and not waited for; a refusal is asked for once.
    let lines = described(D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE);
    let listed = Listed {
        pipelines: vec![triangles, broken, lines],
        asked: AtomicUsize::new(0),
    };
    let Ok(first) = draws.described(2, &listed) else {
        panic!("description 2 not made");
    };
    assert!(first.waited);
    let Ok(again) = draws.described(2, &listed) else {
        panic!("description 2 not found");
    };
    assert!(!again.waited);
    assert_eq!(again.state, first.state);
    assert_eq!(listed.asked.load(Ordering::Relaxed), 1);
    assert_eq!(draws.make(&lines), Ok(5));
    // A pipeline with no pixel shader (§12.4 step 27) writes depth and
    // stencil only: made with no pixel entry, once, another than `deep`.
    let depth_only = DrawPipeline {
        pixel: None,
        targets: &[],
        ..deep
    };
    assert_eq!(draws.make(&depth_only), Ok(6));
    assert_eq!(draws.make(&depth_only), Ok(6));
    let Ok(preloaded) = draws.described(0, &listed) else {
        panic!("description 0 not found");
    };
    assert!(!preloaded.waited);
    let not_made = Some(Unresolved::PipelineNotMade);
    assert_eq!(draws.described(1, &listed).err(), not_made);
    assert_eq!(draws.described(1, &listed).err(), not_made);
    assert_eq!(draws.described(3, &listed).err(), not_made);
    assert_eq!(listed.asked.load(Ordering::Relaxed), 4);
}

/// What this proves: compiled aside, a description's draws are refused as
/// compiling, without asking for the description again, until its entries
/// are done; then its pipeline is made, and an entry FXC refuses is
/// refused as not made. The state of a small plain pipeline is made by the
/// draw that finds the entries done, so another pipeline of the same entries
/// is made by its first draw and never refused (§12.4 step 105). On WARP.
#[test]
fn draw_pipelines_compiled_aside_refuse_draws_until_done() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (vertex, pixel) = shape_entries();
    let mut draws = DrawPipelines::new(gpu.device().clone());
    draws.compile_aside();
    let triangles = shape_pipeline(&vertex, &pixel, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    let broken = DrawPipeline {
        pixel: Some(super::shared("not hlsl")),
        ..triangles
    };
    let lines = shape_pipeline(&vertex, &pixel, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE);
    let listed = Listed {
        pipelines: vec![triangles, broken, lines],
        asked: AtomicUsize::new(0),
    };
    let none = HashSet::new();
    let calling = |draws: &DrawPipelines| draws.counts(&none, &none).calling_creates.count;
    let compiling = Err(Unresolved::PipelineCompiling);
    assert_eq!(draws.described(0, &listed).map(|_| ()), compiling);
    let made = described_when_done(&mut draws, 0, &listed);
    assert!(made.is_ok(), "{:?}", made.err());
    assert!(draws.described(0, &listed).is_ok(), "found once made");
    assert_eq!(calling(&draws), 1, "made by the draw that found it ready");
    let made = draws.described(2, &listed);
    assert!(made.is_ok(), "refused at its first draw: {:?}", made.err());
    assert_eq!(calling(&draws), 2);
    let refused = described_when_done(&mut draws, 1, &listed);
    assert_eq!(refused.err(), Some(Unresolved::PipelineNotMade));
    assert_eq!(
        listed.asked.load(Ordering::Relaxed),
        3,
        "each asked for once"
    );
}

/// What draws of `description` come to once they are not refused as
/// compiling, asked for again and again as a run's frames do.
pub(super) fn described_when_done(
    draws: &mut DrawPipelines,
    description: usize,
    listed: &dyn Descriptions,
) -> Result<Pipeline, Unresolved> {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        match draws.described(description, listed) {
            Err(Unresolved::PipelineCompiling) if std::time::Instant::now() < until => {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            made => return made,
        }
    }
}

/// The vertex and pixel entries of the shapes these tests draw.
fn shape_entries() -> (String, String) {
    let vertex = lower_lane(VERTEX_SHAPE, STEP_LIMIT)
        .vertex(&Launch {
            vertex_index: Some(0),
        })
        .unwrap();
    let targets = [ColourTarget {
        slot: 0,
        target: 0,
        format: ColourFormat::Abgr16Float,
        integer: false,
    }];
    let linkage = Linkage {
        parameters: vec![0],
        handed_on: Some(vec![0]),
    };
    let pixel = lower_lane(PIXEL_SHAPE, STEP_LIMIT)
        .pixel(&linkage, &targets, &PixelLaunch::default())
        .unwrap();
    (vertex, pixel)
}

/// An opaque pipeline of `vertex` and `pixel` drawing `topology` into one
/// float target.
fn shape_pipeline<'a>(
    vertex: &'a str,
    pixel: &'a str,
    topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
) -> DrawPipeline<'a> {
    const FLOAT: [u32; 1] = [DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32];
    DrawPipeline {
        vertex: super::shared(vertex),
        geometry: None,
        pixel: Some(super::shared(pixel)),
        targets: &FLOAT,
        depth: 0,
        topology: topology.0 as u32,
        samples: 1,
        state: &OPAQUE,
        launch: Err(LaunchRefusal::NotRead),
        stop_slots: [0; 3],
        stop_names: [&[], &[]],
        learns: [None; 2],
        fetch: None,
        interpolates: false,
        images: [&[], &[]],
        table_slots: [&[], &[]],
        written: [None; 2],
        mesh: None,
    }
}

/// The api's descriptions as a test lists them, a description's number its
/// place, counting each time one is asked for.
pub(super) struct Listed<'a> {
    pub(super) pipelines: Vec<DrawPipeline<'a>>,
    pub(super) asked: AtomicUsize,
}

impl Descriptions for Listed<'_> {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        let pipeline = self.pipelines.get(description).ok_or("no description")?;
        make(pipeline)
    }
}

/// The memory the vertex shape reads its vertices from: the points'
/// indices, then the triangle's corners'.
fn scene() -> (Memory, Vec<u32>, Vec<u32>) {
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
    (memory, points, corners)
}

/// The target the vertices `points` draw as points: each covers the one
/// pixel its position lands on.
fn points_drawn(memory: &Memory, points: &[u32]) -> Vec<[u32; CHANNELS]> {
    let mut expected = vec![[CLEAR.to_bits(); CHANNELS]; (SIZE * SIZE) as usize];
    for (index, at) in points.iter().zip(POINTS) {
        let (position, parameter) = vertex(memory, *index);
        assert_eq!(landing(position), at, "vertex {index}");
        expected[(at.1 * SIZE + at.0) as usize] = pixel(memory, parameter);
    }
    expected
}

#[test]
fn points_and_a_triangle_draw_what_the_interpreter_exports() {
    points_and_a_triangle_draw_as_interpreted(false);
}

/// What this proves (§12.4 step 93): the vertices of a wide entry read
/// their memory in whichever of its eight regions holds it, the last ones
/// too.
#[test]
fn points_and_a_triangle_of_wide_entries_draw_what_the_interpreter_exports() {
    points_and_a_triangle_draw_as_interpreted(true);
}

/// `memory` as the regions a pair of entries is given: whole, or, for `wide`
/// ones, cut into as many as they read, its first dwords in the last.
fn given(memory: &Memory, wide: bool) -> Vec<Memory> {
    let mut regions = pieces(memory, if wide { COMPUTE_REGIONS } else { 1 });
    regions.reverse();
    regions
}

fn points_and_a_triangle_draw_as_interpreted(wide: bool) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, points, corners) = scene();

    let lane = LaneLaunch {
        wide,
        ..LaneLaunch::default()
    };
    let vs = lower_lane_with(VERTEX_SHAPE, STEP_LIMIT, lane);
    let ps = lower_lane_with(PIXEL_SHAPE, STEP_LIMIT, lane);
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let mut draw = Draw::new(&gpu, &vs, &ps, &memory, bound);
    if wide {
        let launched = launched(&memory);
        draw = draw.over(&gpu, &vs, (&launched, &given(&memory, wide)), 0);
    }
    let clear = [CLEAR.to_bits(); CHANNELS];

    let expected = points_drawn(&memory, &points);
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &points, &OPAQUE);
    assert_eq!(drawn.pixels, expected, "points");
    let tally = HatchTally::new();
    assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
    assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);

    // A vertex that stops draws nothing, and is counted by its reason.
    let mut more = points.clone();
    more.push(OUTSIDE);
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &more, &OPAQUE);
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
    let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &corners, &OPAQUE);
    assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
    assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
    let inside = triangle_drawn(&drawn.pixels, SIZE, &corner, colour, clear);
    assert!(inside > 0, "the triangle covers pixel centres");

    // The title's state reaches the host pipeline (docs/shader-draw-form.md
    // §9.9 step 9): a write mask of none leaves the target clear, and of
    // culling front and back faces one removes the triangle and the other
    // leaves it as drawn.
    let untouched = vec![clear; (SIZE * SIZE) as usize];
    let triangle = |state: &Carried| {
        draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, &corners, state)
            .pixels
    };
    let mut masked = OPAQUE;
    for target in &mut masked.blend.targets {
        target.write_mask = 0;
    }
    assert!(triangle(&masked) == untouched, "a write mask of none");
    let [front, back] = [D3D12_CULL_MODE_FRONT, D3D12_CULL_MODE_BACK].map(|mode| {
        let mut culled = OPAQUE;
        culled.rasterizer.cull_mode = mode.0 as u32;
        triangle(&culled)
    });
    assert!(
        (front == untouched && back == drawn.pixels)
            || (back == untouched && front == drawn.pixels),
        "one cull mode removes the triangle, the other keeps it"
    );
}

/// `v_interp_mov_f32_e32 v0, p0, attr0.x`, then `v_cmp_lt_f32_e32 vcc, 0,
/// v0`: VCC is the lane to the right of the target's middle.
const RIGHT_OF_MIDDLE: [u32; 2] = [0xc802_0002, 0x7c02_0080];
/// `exp mrt0 v0, v0, v0, v0 done vm`.
const ITS_COLOUR: [u32; 2] = [0xf800_180f, 0];
/// The same not `done`, and to `mrt1`.
const ITS_COLOUR_FIRST: [u32; 2] = [0xf800_100f, 0];
const ITS_SECOND_COLOUR: [u32; 2] = [0xf800_181f, 0];
/// The first with `compr`, which its target's format does not take.
const ITS_COLOUR_PACKED: [u32; 2] = [0xf800_140f, 0];
/// `exp null off, off, off, off done vm`, with no `vm`, and with no `done`.
const TO_NULL: [u32; 2] = [0xf800_1890, 0];
const TO_NULL_NOT_VALID: [u32; 2] = [0xf800_0890, 0];
const TO_NULL_FIRST: [u32; 2] = [0xf800_1090, 0];
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;

/// What a pixel leaves.
#[derive(Clone, Debug)]
enum Left {
    /// Its depth and a colour for each target.
    Drawn(Vec<[u32; CHANNELS]>),
    Discarded,
    /// Nothing, and a stop counted.
    Stopped,
}

/// What the interpreter's pixel of `program` leaves, given `parameter` as
/// attribute 0 and a target for each of the first `targets` colours.
fn left(program: &[u32], memory: &Memory, parameter: [u32; 4], targets: usize) -> Left {
    let mut wave = launched(memory);
    wave.set_attribute(0, 0, 0, parameter[0]);
    wave.run(program, u64::from(STEP_LIMIT)).unwrap();
    match valid(&wave.exports, 0) {
        Ok(Some(false)) => return Left::Discarded,
        // With no target, its depth is all there is to say of it.
        Ok(None) if targets == 0 => return Left::Stopped,
        Err(_) => return Left::Stopped,
        Ok(_) => {}
    }
    let colour = |slot: usize| {
        let export = wave.exports.get(&(slot as u8))?;
        match meaning(export, 0, ColourFormat::Abgr32) {
            Ok(Output::Colour(colour)) => Some(colour.map(|channel| channel.unwrap_or(0))),
            _ => None,
        }
    };
    let colours: Option<Vec<_>> = (0..targets).map(colour).collect();
    colours.map_or(Left::Stopped, Left::Drawn)
}

/// What this proves (§12.4 step 106): a pixel that exports to `null` gives
/// its depth, or is discarded where the lane is not active, with no colour
/// target and with one; the last export with `vm` says which, whatever one
/// before it said; and one whose target it leaves without a colour, or that
/// no export says is valid, draws nothing and is counted.
#[test]
fn a_pixel_that_exports_to_null_draws_its_depth_or_is_discarded() {
    const FAR: f32 = 1.0;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, points, _) = scene();
    let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let mut state = OPAQUE;
    state.depth_stencil.depth = true;
    state.depth_stencil.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL.0 as u32;
    // `s_and_b64 exec, exec, vcc`; `s_mov_b64 exec, 0` and `, 1`;
    // `s_cbranch_vccz`.
    let to_the_right = &[0x87fe_6a7e][..];
    let (no_lane, the_lane) = (&[0xbefe_0480][..], &[0xbefe_0481][..]);
    let unless_right = |skipped: u32| vec![0xbf86_0000 | skipped];
    let colour = [&ITS_COLOUR[..], &[ENDPGM]].concat();
    let colours = [&ITS_COLOUR_FIRST[..], &ITS_SECOND_COLOUR, &[ENDPGM]].concat();
    let drawn = || Left::Drawn(Vec::new());
    // What is left to the left of the target's middle, and to the right.
    let cases: [(&str, Vec<u32>, [Left; 2]); 11] = [
        (
            "the depth of the lanes still active",
            [to_the_right, &TO_NULL].concat(),
            [Left::Discarded, drawn()],
        ),
        (
            "a depth no export says is valid",
            [to_the_right, &TO_NULL_NOT_VALID].concat(),
            [Left::Stopped, Left::Stopped],
        ),
        (
            "no export on one path",
            [&unless_right(2)[..], &TO_NULL].concat(),
            [Left::Stopped, drawn()],
        ),
        (
            "a colour, or the pixel discarded",
            [&unless_right(3)[..], &colour, no_lane, &TO_NULL].concat(),
            [Left::Discarded, drawn()],
        ),
        (
            "a colour, or none for its target",
            [&unless_right(3)[..], &colour, &TO_NULL].concat(),
            [Left::Stopped, drawn()],
        ),
        (
            "valid by the last export, not by the first",
            [to_the_right, &TO_NULL_FIRST, the_lane, &ITS_COLOUR].concat(),
            [drawn(), drawn()],
        ),
        (
            "valid by the last export, with no colour from the first",
            [to_the_right, &ITS_COLOUR_FIRST, the_lane, &TO_NULL].concat(),
            [Left::Stopped, drawn()],
        ),
        (
            "a colour its target does not take, looked at where valid",
            [&ITS_COLOUR_PACKED, to_the_right, &TO_NULL].concat(),
            [Left::Discarded, Left::Stopped],
        ),
        (
            "two exports that differ, and none the last",
            [to_the_right, &TO_NULL_FIRST, the_lane, &ITS_COLOUR_FIRST].concat(),
            [Left::Stopped, drawn()],
        ),
        (
            "not valid, by the first of two colours alone",
            [&unless_right(5)[..], &colours, no_lane, &ITS_COLOUR].concat(),
            [Left::Discarded, drawn()],
        ),
        (
            "not valid, by the second alone",
            [&unless_right(5)[..], &colours, no_lane, &ITS_SECOND_COLOUR].concat(),
            [Left::Discarded, drawn()],
        ),
    ];
    for (name, body, sides) in cases {
        let program = [&RIGHT_OF_MIDDLE[..], &body, &[ENDPGM]].concat();
        let ps = lower_lane(&program, STEP_LIMIT);
        let how = (PixelLaunch::default(), ColourFormat::Abgr32);
        let draw = Draw::with(&gpu, &vs, &ps, &memory, bound.clone(), how);
        let targets = draw.targets.len();
        let result = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &points, &state);

        let clear = vec![[CLEAR.to_bits(); CHANNELS]; (SIZE * SIZE) as usize];
        let mut pixels = vec![clear; targets];
        let mut depths = vec![[FAR.to_bits()]; (SIZE * SIZE) as usize];
        let mut stopped = 0;
        for (index, at) in points.iter().zip(POINTS) {
            let (_, parameter) = vertex(&memory, *index);
            let left = left(&program, &memory, parameter, targets);
            let want = &sides[usize::from(at.0 >= SIZE / 2)];
            let same = std::mem::discriminant(&left) == std::mem::discriminant(want);
            assert!(same, "{name}, at {at:?}: {left:?}");
            let place = (at.1 * SIZE + at.0) as usize;
            match left {
                Left::Drawn(colours) => {
                    for (pixels, colour) in pixels.iter_mut().zip(colours) {
                        pixels[place] = colour;
                    }
                    depths[place] = [DEPTH.to_bits()];
                }
                Left::Discarded => {}
                Left::Stopped => stopped += 1,
            }
        }
        assert_eq!(result.depths, depths, "{name}");
        let drawn = std::iter::once(result.pixels).chain(result.more);
        for (target, (drawn, pixels)) in drawn.zip(pixels).enumerate() {
            assert_eq!(drawn, pixels, "{name}, target {target}");
        }
        let reached = ps.draw_outcome(&result.pixel_stops, &HatchTally::new());
        let counted = [(DrawStop::NoMeaning, stopped)];
        assert_eq!(reached, counted[usize::from(stopped == 0)..], "{name}");
    }
}

/// How many pixels of the square target `pixels`, `size` across, a
/// triangle with clip space corners `corner` covers in `colour` over
/// `clear`: those whose centre is inside are drawn, those outside are not,
/// and those on an edge are left to the host's rules.
pub(super) fn triangle_drawn(
    pixels: &[[u32; CHANNELS]],
    size: u32,
    corner: &[[f32; 4]],
    colour: [u32; CHANNELS],
    clear: [u32; CHANNELS],
) -> usize {
    triangles_drawn(pixels, size, &[(corner, colour)], clear)[0]
}

/// [`triangle_drawn`] of each of `triangles`, which do not overlap, each
/// with its clip space corners and colour: a pixel whose centre is inside
/// one is drawn in its colour, one on an edge of some is left to the
/// host's rules, and the rest are `clear`.
pub(super) fn triangles_drawn(
    pixels: &[[u32; CHANNELS]],
    size: u32,
    triangles: &[(&[[f32; 4]], [u32; CHANNELS])],
    clear: [u32; CHANNELS],
) -> Vec<usize> {
    assert_eq!(pixels.len(), (size * size) as usize);
    let mut inside = vec![0; triangles.len()];
    for (at, got) in pixels.iter().enumerate() {
        let at = (at as u32 % size, at as u32 / size);
        let (x, y) = centre_in(at, size);
        let side =
            |a: [f32; 4], b: [f32; 4]| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        let (mut within, mut edges) = (None, Vec::new());
        for (k, (corner, colour)) in triangles.iter().enumerate() {
            let sides = [
                side(corner[0], corner[1]),
                side(corner[1], corner[2]),
                side(corner[2], corner[0]),
            ];
            if sides.iter().all(|s| *s > f32::EPSILON) || sides.iter().all(|s| *s < -f32::EPSILON) {
                within = Some((k, *colour));
            } else if sides.iter().any(|s| s.abs() <= f32::EPSILON) {
                edges.push(*colour);
            }
        }
        match within {
            Some((k, colour)) => {
                inside[k] += 1;
                assert_eq!(*got, colour, "pixel {at:?} is inside triangle {k}");
            }
            None if !edges.is_empty() => assert!(
                *got == clear || edges.contains(got),
                "pixel {at:?} on an edge"
            ),
            None => assert_eq!(*got, clear, "pixel {at:?} is outside"),
        }
    }
    inside
}

/// What this proves (§12.4 steps 86 and 93): a wide pixel entry reads an
/// address whose high half is 0 in the regions the launch block says answer
/// one, and draws nothing, counted, when only a later region would; beside
/// a vertex entry given the first two regions alone, which reads the same
/// block and the same root signature.
#[test]
fn a_32_bit_address_is_read_in_a_wide_draws_low_regions_alone() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    #[rustfmt::skip]
    let loading = [
        0xf400_0100, 0xfa00_0000, // s_load_dword s4, s[0:1], 0x0
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0x7e00_0204, // v_mov_b32_e32 v0, s4
        0xf800_180f, 0x0000_0000, // exp mrt0 v0, v0, v0, v0 done vm
        0xbf81_0000, // s_endpgm
    ];
    let (memory, points, _) = scene();
    // The scene, then one dword each, no two alike in their low halves.
    let apart = (1..COMPUTE_REGIONS as u32).map(|n| Memory {
        base: u64::from(n) << 32 | u64::from(n) << 12,
        dwords: vec![(n as f32).to_bits()],
    });
    let regions: Vec<_> = [memory.clone()].into_iter().chain(apart).collect();
    let mut head = launched(&memory);
    head.sgprs[0] = regions[5].base as u32;
    let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
    let wide = LaneLaunch {
        wide: true,
        ..LaneLaunch::default()
    };
    let ps = lower_lane_with(&loading, STEP_LIMIT, wide);
    let clear = [CLEAR.to_bits(); CHANNELS];
    for (low, colour) in [(6, [regions[5].dwords[0]; CHANNELS]), (5, clear)] {
        let bound = uploaded(gpu.device(), &memory_image(&memory));
        let format = (PixelLaunch::default(), ColourFormat::Abgr32);
        let draw = Draw::with(&gpu, &vs, &ps, &memory, bound, format);
        let draw = draw.over(&gpu, &vs, (&head, &regions), low);
        let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &points, &OPAQUE);
        let mut expected = vec![clear; (SIZE * SIZE) as usize];
        for (x, y) in POINTS {
            expected[(y * SIZE + x) as usize] = colour;
        }
        assert_eq!(drawn.pixels, expected, "{low} low regions");
        let tally = HatchTally::new();
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        let stopped = ps.draw_outcome(&drawn.pixel_stops, &tally);
        assert_eq!(stopped.is_empty(), colour != clear, "{stopped:?}");
    }
}

/// The question the shader resources plan's Q15 asks first: the draw root
/// signature's `memory` (t0), a root SRV, reads a buffer placed in a heap
/// opened over host memory, as `TitleMemory` opens title memory. The
/// points draw as they do from an upload heap.
#[test]
fn a_draw_reads_memory_from_a_buffer_placed_over_host_memory() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, points, _) = scene();
    // SAFETY: a fresh allocation, released at the end of the test.
    let host = unsafe { VirtualAlloc(None, HOST_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!host.is_null());
    // SAFETY: the allocation is HOST_BYTES long and holds the memory's
    // dwords, a few hundred bytes.
    unsafe {
        let dwords = std::slice::from_raw_parts_mut(host.cast::<u32>(), HOST_BYTES / 4);
        dwords[..memory.dwords.len()].copy_from_slice(&memory.dwords);
    }
    {
        // SAFETY: a whole committed allocation, freed only after this scope.
        let title = unsafe { TitleMemory::open(gpu.device(), host) }.unwrap();
        let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
        let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
        let draw = Draw::new(&gpu, &vs, &ps, &memory, title.buffer().clone());
        let drawn = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &points, &OPAQUE);
        assert_eq!(drawn.pixels, points_drawn(&memory, &points), "points");
        let tally = HatchTally::new();
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
        // The draw has run: the heap may close before the allocation goes.
        drop((draw, title));
    }
    // SAFETY: the allocation made above, no longer used.
    unsafe { VirtualFree(host, 0, MEM_RELEASE) }.unwrap();
}

/// Rectangles in clip space, as three corners each, with edges on pixel
/// boundaries: the whole target and a part of it, each in the corner order
/// of the title's logged draws (the right angle at vertex 1) and of Mesa's
/// blits (at vertex 0).
const RECTANGLES: [[(f32, f32); 3]; 4] = [
    [(-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)],
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0)],
    [(-0.5, 0.5), (-0.5, -0.25), (0.75, -0.25)],
    [(-0.5, 0.5), (-0.5, -0.25), (0.75, 0.5)],
];
/// A right angle turned off the axes.
const ROTATED: [(f32, f32); 3] = [(0.0, -0.5), (0.5, 0.0), (0.0, 0.5)];
/// The depth of the corner made not flat.
const OTHER_DEPTH: f32 = 0.25;

/// The memory the vertex shape reads rectangles' corners from, and the
/// indices of each of [`RECTANGLES`]; of [`ROTATED`]; and of the first of
/// them with vertex 1 at [`OTHER_DEPTH`].
fn rectangle_scene() -> (Memory, Vec<[u32; 3]>, [u32; 3], [u32; 3]) {
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; 128],
    };
    let mut slot = 0;
    let mut place = |memory: &mut Memory, corners: [(f32, f32); 3]| {
        corners.map(|at| {
            slot += 1;
            let index = slot * INDEX_STEP;
            placed(memory, index, at);
            index
        })
    };
    let rectangles = RECTANGLES.map(|r| place(&mut memory, r)).to_vec();
    let rotated = place(&mut memory, ROTATED);
    let unflat = place(&mut memory, RECTANGLES[0]);
    memory.dwords[(unflat[1] / 4) as usize + 2] = OTHER_DEPTH.to_bits();
    (memory, rectangles, rotated, unflat)
}

/// The title's state with each target adding what is drawn to what is
/// there, so a pixel's value counts how often it was covered.
fn additive() -> Carried {
    let one = D3D12_BLEND_ONE.0 as u32;
    let mut state = OPAQUE;
    for target in &mut state.blend.targets {
        target.blend = true;
        (target.source, target.destination) = (one, one);
        (target.source_alpha, target.destination_alpha) = (one, one);
    }
    state
}

#[test]
fn a_rectangle_list_covers_each_pixel_of_the_rectangle_once_with_vertex_0s_parameter() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, rectangles, _, _) = rectangle_scene();
    let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
    let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let draw = Draw::new(&gpu, &vs, &ps, &memory, bound);
    let tally = HatchTally::new();
    for (corners, at) in rectangles.iter().zip(RECTANGLES) {
        // The console's flat read is vertex 0's everywhere, so every
        // covered pixel takes it once, in both host triangles.
        let colours = corners.map(|i| pixel(&memory, vertex(&memory, i).1));
        assert!(
            colours[1] != colours[0] && colours[2] != colours[0],
            "{at:?}: each corner's parameter tells it apart"
        );
        let once = colours[0].map(|c| (CLEAR + f32::from_bits(c)).to_bits());
        let xs = at.map(|(x, _)| x);
        let ys = at.map(|(_, y)| y);
        let between = |v: f32, ends: [f32; 3]| {
            let least = ends.iter().copied().fold(f32::INFINITY, f32::min);
            let most = ends.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            least < v && v < most
        };
        let expected: Vec<_> = (0..SIZE * SIZE)
            .map(|n| {
                let (x, y) = centre((n % SIZE, n / SIZE));
                if between(x, xs) && between(y, ys) {
                    once
                } else {
                    [CLEAR.to_bits(); CHANNELS]
                }
            })
            .collect();
        let drawn = draw.rectangles(&gpu, corners, &additive());
        assert!(drawn.pixels == expected, "{at:?}");
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
        assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
    }
    assert_eq!(tally.get(Hatch::ShaderStopped), 0);
}

#[test]
fn a_rectangle_the_host_cannot_draw_exactly_draws_nothing_and_is_counted() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, rectangles, rotated, unflat) = rectangle_scene();
    let vs = lower_lane(VERTEX_SHAPE, STEP_LIMIT);
    let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let draw = Draw::new(&gpu, &vs, &ps, &memory, bound);
    let untouched = vec![[CLEAR.to_bits(); CHANNELS]; (SIZE * SIZE) as usize];
    for (corners, stop) in [
        (rotated, GeometryStop::NotAligned),
        (unflat, GeometryStop::NotFlat),
    ] {
        let tally = HatchTally::new();
        let drawn = draw.rectangles(&gpu, &corners, &additive());
        assert!(drawn.pixels == untouched, "{stop:?}");
        assert_eq!(
            GeometryStop::outcome(&drawn.geometry_stops, &tally),
            [(stop, 1)]
        );
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    }
    // A corner the vertex entry stopped drops the rectangle: counted as the
    // vertex's stop, not again as a rectangle's.
    let tally = HatchTally::new();
    let [first, _, third] = rectangles[0];
    let drawn = draw.rectangles(&gpu, &[first, OUTSIDE, third], &additive());
    assert!(drawn.pixels == untouched, "a stopped corner");
    assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
    let reached = vs.draw_outcome(&drawn.vertex_stops, &tally);
    let stop = DrawStop::Program(vertex_stop(&memory, OUTSIDE));
    assert!(
        matches!(&reached[..], [(s, n)] if *s == stop && *n >= 1),
        "{reached:?}, the interpreter's {stop:?}"
    );
    assert_eq!(tally.get(Hatch::ShaderStopped), 1);
}

/// The pixel of docs/shader-draw-form.md §11.8 step 6: it widens EXEC to
/// its quad, interpolates attr0.x and attr0.y, narrows back and exports
/// I, J and the two values. M0 holds the primitive mask from the launch.
const INTERPOLATING: &[u32] = &[
    0xbe84_047e, // s_mov_b64 s[4:5], exec
    0xbefe_0a7e, // s_wqm_b64 exec, exec
    0xc808_0000, // v_interp_p1_f32_e32 v2, v0, attr0.x
    0xc809_0001, // v_interp_p2_f32_e32 v2, v1, attr0.x
    0xc80c_0100, // v_interp_p1_f32_e32 v3, v0, attr0.y
    0xc80d_0101, // v_interp_p2_f32_e32 v3, v1, attr0.y
    0x87fe_047e, // s_and_b64 exec, exec, s[4:5]
    0xf800_180f, // exp mrt0 v0, v1, v2, v3 done vm
    0x0302_0100,
    0xbf81_0000, // s_endpgm
];

/// 2^-125 and the float after it: their difference is below the smallest
/// normal.
const TINY: u32 = 0x0100_0000;
const TINY_NEXT: u32 = TINY + 1;

/// The size of a pixel's waves, its program ([`program_of`] that size) and
/// how its attribute is set up from three vertices' dwords of a channel.
type Interpolating<'a> = (Wave, &'a [u32], fn([u32; 3]) -> Result<[u32; 3], Refusal>);

/// The interpreter's pixel of `program` given barycentrics `i` and `j` and
/// each attribute set up by `set_up` from the vertices' `parameters` of its
/// number: its colour's dwords.
fn interpolated(
    memory: &Memory,
    (size, program, set_up): Interpolating,
    [i, j]: [u32; 2],
    parameters: &[Vec<[u32; 4]>; 3],
) -> [u32; CHANNELS] {
    let mut wave = launched(memory);
    wave.wave = size;
    wave.pixel_quads = true;
    wave.set_vgpr(0, 0, i);
    wave.set_vgpr(1, 0, j);
    for attr in 0..parameters[0].len() {
        let corners = parameters.each_ref().map(|corner| corner[attr]);
        quad::set_up(&mut wave, (attr as u8, 0), corners, set_up);
    }
    let program = program_of(program, size);
    wave.run(&program, u64::from(STEP_LIMIT)).unwrap();
    match meaning(&wave.exports[&0], 0, ColourFormat::Abgr32) {
        Ok(Output::Colour(colour)) => colour.map(|c| c.unwrap_or(0)),
        other => panic!("pixel at {i:#x}, {j:#x}: {other:?}"),
    }
}

/// [`INTERPOLATING`] of an attribute of half floats: it exports I, J and
/// the values of the high halves of attr0.x and attr0.y, the first rounded
/// toward zero into v4's low word, the second to nearest into its high one.
const INTERPOLATING_HALVES: &[u32] = &[
    0xbe84_047e, // s_mov_b64 s[4:5], exec
    0xbefe_0a7e, // s_wqm_b64 exec, exec
    0xba80_0881, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3
    0x0000_0003,
    0xd742_0002, // v_interp_p1ll_f16 v2, v0, attr0.x high
    0x0002_0100,
    0xd75a_0004, // v_interp_p2_f16 v4, v1, attr0.x, v2 high
    0x040a_0300,
    0xba80_0881, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 0
    0x0000_0000,
    0xd742_0003, // v_interp_p1ll_f16 v3, v0, attr0.y high
    0x0002_0140,
    0xd75a_4004, // v_interp_p2_f16 v4, v1, attr0.y, v3 high, op_sel's bit 3
    0x040e_0340,
    0x87fe_047e, // s_and_b64 exec, exec, s[4:5]
    0x7e0a_1704, // v_cvt_f32_f16_e32 v5, v4
    0x7e0c_16f9, // v_cvt_f32_f16_sdwa v6, v4 dst_sel:DWORD
    0x0005_0604, // dst_unused:UNUSED_PAD src0_sel:WORD_1
    0xf800_180f, // exp mrt0 v0, v1, v5, v6 done vm
    0x0605_0100,
    0xbf81_0000, // s_endpgm
];

/// Draws a triangle and a rectangle of the vertices `corners` with the vertex
/// program `vertices` and the pixel `interpolating`, lowered by `lower`, and
/// checks each pixel drawn against the interpreter's for the barycentrics it
/// exports; gives the pixel's lowering and the draw.
fn draws_its_barycentrics(
    gpu: &GpuContext,
    memory: &Memory,
    (vertices, interpolating): (&[u32], Interpolating),
    lower: fn(&[u32], u32, LaneLaunch) -> Lowered,
    corners: ([u32; 3], [u32; 3]),
) -> (Lowered, Draw) {
    let vs = lower_lane(vertices, STEP_LIMIT);
    let (wave, program, _) = interpolating;
    let quads = LaneLaunch {
        wave,
        pixel_quads: true,
        ..LaneLaunch::default()
    };
    let ps = lower(&program_of(program, wave), STEP_LIMIT, quads);
    let bound = uploaded(gpu.device(), &memory_image(memory));
    let launch = PixelLaunch {
        barycentrics: Some(0),
    };
    let draw = Draw::with(gpu, &vs, &ps, memory, bound, (launch, ColourFormat::Abgr32));
    let clear = [CLEAR.to_bits(); CHANNELS];
    for (corners, rectangle) in [(corners.0, false), (corners.1, true)] {
        let parameters = corners.map(|i| vertex_of(vertices, memory, i).1);
        let drawn = if rectangle {
            draw.rectangles(gpu, &corners, &OPAQUE)
        } else {
            draw.triangles(gpu, &corners, &OPAQUE)
        };
        let tally = HatchTally::new();
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
        assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
        assert_eq!(tally.get(Hatch::ShaderApproximate), 1, "p1 and p2");
        let covered: Vec<&[u32; CHANNELS]> = drawn.pixels.iter().filter(|p| **p != clear).collect();
        assert!(covered.len() > 4, "{corners:?}: {} pixels", covered.len());
        for colour in covered {
            let barycentrics = [colour[0], colour[1]];
            assert_eq!(
                *colour,
                interpolated(memory, interpolating, barycentrics, &parameters),
                "{corners:?}"
            );
        }
    }
    (ps, draw)
}

/// The vertices of [`TRIANGLE`] and of one of [`RECTANGLES`]: the memory that
/// holds them and their indices.
fn triangle_and_rectangle() -> (Memory, ([u32; 3], [u32; 3])) {
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; 128],
    };
    let mut slot = 0;
    let mut place = |corners: [(f32, f32); 3]| {
        corners.map(|at| {
            slot += 1;
            placed(&mut memory, slot * INDEX_STEP, at);
            slot * INDEX_STEP
        })
    };
    let corners = (place(TRIANGLE), place(RECTANGLES[2]));
    (memory, corners)
}

#[test]
fn a_half_float_pixel_draws_what_the_interpreter_gives_its_barycentrics() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, corners) = triangle_and_rectangle();
    for wave in [Wave::Wave64, Wave::Wave32] {
        let interpolating: Interpolating = (wave, INTERPOLATING_HALVES, setup_halves);
        let interpolating = (VERTEX_SHAPE, interpolating);
        draws_its_barycentrics(&gpu, &memory, interpolating, lower_lane_with, corners);
        // As its quad, where each pixel is the lane of its own place.
        draws_its_barycentrics(&gpu, &memory, interpolating, lower_quad, corners);
    }
}

#[test]
fn an_interpolating_pixel_draws_what_the_interpreter_gives_its_barycentrics() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; 128],
    };
    let mut slot = 0;
    let mut place = |memory: &mut Memory, corners: [(f32, f32); 3]| {
        corners.map(|at| {
            slot += 1;
            let index = slot * INDEX_STEP;
            placed(memory, index, at);
            index
        })
    };
    let drawn_whole = place(&mut memory, TRIANGLE);
    let rectangle_corners = place(&mut memory, RECTANGLES[2]);
    // x differs by a denormal between vertices 0 and 1; by infinity less
    // infinity, a NaN.
    let [tiny, tiny_next] = [TINY, TINY_NEXT].map(f32::from_bits);
    let denormal = place(&mut memory, [(tiny, -1.0), (tiny_next, 1.0), (1.0, 0.0)]);
    let nan = place(
        &mut memory,
        [(f32::INFINITY, -1.0), (f32::INFINITY, 1.0), (0.0, 0.0)],
    );
    let corners = (drawn_whole, rectangle_corners);
    let (ps, draw) = draws_its_barycentrics(
        &gpu,
        &memory,
        (VERTEX_SHAPE, (Wave::Wave64, INTERPOLATING, setup)),
        lower_lane_with,
        corners,
    );
    let clear = [CLEAR.to_bits(); CHANNELS];
    // A difference the interpreter refuses drops the primitive, counted by
    // its reason, and none of its pixels is drawn.
    for (corners, stop, refusal) in [
        (denormal, GeometryStop::SetupDenormal, float::DENORMAL),
        (nan, GeometryStop::SetupNan, float::NAN),
    ] {
        let parameters = corners.map(|i| vertex(&memory, i).1);
        let xs = parameters.map(|parameter| parameter[0]);
        assert_eq!(setup(xs), Err(refusal));
        let drawn = draw.triangles(&gpu, &corners, &OPAQUE);
        assert!(drawn.pixels.iter().all(|p| *p == clear), "{stop:?}");
        let tally = HatchTally::new();
        assert_eq!(
            GeometryStop::outcome(&drawn.geometry_stops, &tally),
            [(stop, 1)]
        );
        assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    }
}

/// The attributes [`reads_many`] reads: their P0, P10 and P20, a register
/// each, would take more than the 32 a stage has.
const MANY: u32 = 11;

/// [`VERTEX_SHAPE`] handing on [`MANY`] parameters, each channel the vertex's
/// x or y but channel `k % 4` of parameter `k`, a number of its own.
fn hands_on_many() -> Vec<u32> {
    let mut program = VERTEX_SHAPE[..VERTEX_SHAPE.len() - 3].to_vec();
    for k in 0..MANY {
        // v_add_nc_u32_e32 v8, (k + 1) << 12, v4
        program.extend([0x4a10_08ff, (k + 1) << 12]);
        let mut vgprs = [5, 4, 5, 4];
        vgprs[k as usize % CHANNELS] = 8;
        // exp param[k] of them
        program.extend([0xf800_020f | k << 4, u32::from_le_bytes(vgprs)]);
    }
    program.push(0xbf81_0000); // s_endpgm
    program
}

/// A pixel that exports I, J, a mix of the three values of each attribute's
/// own channel ([`hands_on_many`]), made a normal number, and the last one
/// interpolated.
fn reads_many() -> Vec<u32> {
    let own = |k: u32| k << 10 | (k % CHANNELS as u32) << 8;
    let mut program = vec![0x7e04_0280]; // v_mov_b32_e32 v2, 0
    for k in 0..MANY {
        for param in [Param::P10, Param::P20, Param::P0] {
            program.extend([
                0xc80e_0000 | own(k) | param as u32, // v_interp_mov_f32_e32 v3
                0xd543_0002,                         // v_mad_u32_u24 v2, v2, 5, v3
                0x040d_0b02,
            ]);
        }
    }
    program.extend([
        0x3604_04ff, // v_and_b32_e32 v2, 0x1fffffff, v2
        0x1fff_ffff,
        0x3804_04ff, // v_or_b32_e32 v2, 0x20000000, v2
        0x2000_0000,
        0xc810_0000 | own(MANY - 1), // v_interp_p1_f32_e32 v4, v0
        0xc811_0001 | own(MANY - 1), // v_interp_p2_f32_e32 v4, v1
        0xf800_180f,                 // exp mrt0 v0, v1, v2, v4 done vm
        0x0402_0100,
        0xbf81_0000, // s_endpgm
    ]);
    program
}

#[test]
fn a_pixel_that_reads_many_parameters_is_given_each_in_its_place() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, corners) = triangle_and_rectangle();
    let (vertices, pixel) = (hands_on_many(), reads_many());
    let interpolating: Interpolating = (Wave::Wave64, &pixel, setup);
    let drawn = (&vertices[..], interpolating);
    draws_its_barycentrics(&gpu, &memory, drawn, lower_lane_with, corners);
}

/// A pixel shaped as the title's that samples: `s_mov_b32 s1, 0`,
/// `s_load_dwordx8 s[4:11], s[0:1], 0x20` (the T#), `s_load_dwordx4
/// s[16:19], s[0:1], 0x40` (the S#), attr0.x and attr0.y interpolated into
/// v2 and v3 (`v_interp_p1_f32` on v0, `p2` on v1), `s_waitcnt lgkmcnt(0)`,
/// `image_sample v[11:12], v[2:3], s[4:11], s[16:19] dmask:0x3` (2D), `exp
/// mrt0 v0, v1, v11, v12 done vm`, `s_endpgm`. Encodings by llvm-mc
/// (gfx1030, the same in waves of 64 lanes and of 32).
const SAMPLING: &[u32] = &[
    0xbe81_0380,
    0xf40c_0100,
    0xfa00_0020,
    0xf408_0400,
    0xfa00_0040,
    0xc808_0000,
    0xc809_0001,
    0xc80c_0100,
    0xc80d_0101,
    0xbf8c_c07f,
    0xf080_0308,
    0x0081_0b02,
    0xf800_180f,
    0x0c0b_0100,
    0xbf81_0000,
];

/// [`SAMPLING`] with the pixel's own I as a bias: `v_mov_b32_e32 v4, v0` and
/// `image_sample_b v[11:12], [v4, v2, v3], s[4:11], s[16:19] dmask:0x3` in
/// the sample's place.
const SAMPLING_BIASED: &[u32] = &[
    0xbe81_0380,
    0xf40c_0100,
    0xfa00_0020,
    0xf408_0400,
    0xfa00_0040,
    0xc808_0000,
    0xc809_0001,
    0xc80c_0100,
    0xc80d_0101,
    0xbf8c_c07f,
    0x7e08_0300,
    0xf094_030a,
    0x0081_0b04,
    0x0000_0302,
    0xf800_180f,
    0x0c0b_0100,
    0xbf81_0000,
];

/// The S#s the image is sampled through: the clamp of both axes, then
/// `MAX_ANISO_RATIO`; `MIN_LOD` and `MAX_LOD`; then `LOD_BIAS`,
/// `LOD_BIAS_SEC`, the magnification and minification filters, and
/// `MIP_FILTER`.
const SAMPLED_THROUGH: [[u32; 4]; 11] = {
    const fn sampler(
        clamp: u32,
        ratio: u32,
        lods: [u32; 2],
        bias: u32,
        xy: u32,
        mip: u32,
    ) -> [u32; 4] {
        let clamps = clamp | clamp << 3;
        let filters = xy << 20 | xy << 22 | mip << 26;
        [
            clamps | ratio << 9,
            lods[0] | lods[1] << 12,
            bias | filters,
            0,
        ]
    }
    const ANY: [u32; 2] = [0, 0xc00];
    let (wrap, last) = (TEX_WRAP, TEX_CLAMP_LAST_TEXEL);
    let (point, blend) = (XY_FILTER_POINT, XY_FILTER_BILINEAR);
    let aniso = XY_FILTER_ANISO_BILINEAR;
    [
        TITLE_SAMPLER,
        sampler(wrap, 0, ANY, 0, blend, MIP_FILTER_LINEAR),
        // 16 taps at most, and a ratio no name has, taken as no more.
        sampler(last, 4, ANY, 0, aniso, MIP_FILTER_LINEAR),
        sampler(wrap, 7, ANY, 0, aniso, MIP_FILTER_POINT),
        sampler(last, 0, ANY, 0, point, MIP_FILTER_POINT),
        sampler(wrap, 2, ANY, 0, aniso, 0),
        // Limits of 1.5 and 2.25 levels, and biases of 0.75 up and down.
        sampler(wrap, 1, [0x180, 0x240], 0, aniso, MIP_FILTER_LINEAR),
        sampler(last, 2, ANY, 0xc0, point, MIP_FILTER_LINEAR),
        sampler(last, 2, ANY, 0x3f40, aniso, MIP_FILTER_POINT),
        // The limits the other way round, and a ratio its filters do not
        // ask for.
        sampler(wrap, 2, [0x240, 0x180], 0, blend, MIP_FILTER_LINEAR),
        // The title's with `ANISO_OVERRIDE`.
        [0x400, 0x00c0_0000, 0x38f0_0000, 0],
    ]
};

/// The coordinates of the target's top left corner, and their derivatives
/// along the screen's x and then its y in texels of the base level.
type Footprint = ([f32; 2], [[f32; 2]; 2]);

/// The footprints the image is sampled at: each level they choose is the
/// middle of one of its 256 steps or well inside it, each count of taps a
/// whole ratio or well past one, and no tap near the edge of a texel's step,
/// so the last bits a rasteriser is free in choose no other.
fn footprints() -> Vec<Footprint> {
    let square = |level: f32| [[level.exp2(), 0.0], [0.0, level.exp2()]];
    let mut footprints = [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0 + 77.0 / 256.0, 5.25, 7.0]
        .map(square)
        .to_vec();
    footprints.extend([
        [[2.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 3.0]],
        [[0.0, 2.0], [8.0, 0.0]],
        [[8.0, 0.0], [0.0, 1.0]],
        [[32.0, 0.0], [0.0, 1.0]],
        // No wider than a quarter of a texel: 3 taps, not 10; and one,
        // though the last bits make the other side longer than a texel.
        [[2.5, 0.0], [0.0, 0.25]],
        [[1.0 + 1.0 / 2048.0, 0.0], [0.0, 0.25]],
        // Skewed, of ratios 5 and 2.5 and a determinant less than 0.
        [[3.0, 4.0], [1.0, 3.0]],
        [[-0.5, -4.0], [3.0, 4.0]],
        // Past what squares, which is looked at only where there is a level
        // or a tap to choose.
        [[1e30, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, 1e30]],
    ]);
    // Across the largest coordinate that snaps, which a pixel's first taps
    // alone are past.
    let largest = SNAP_LIMIT / (1 << SUBTEXEL_BITS) as f32;
    let far = (largest + 3.5 * 16.0 - 4.0) / IMAGE_SIZE.0 as f32;
    let near = footprints
        .into_iter()
        .map(|footprint| ([0.3137, -0.2071], footprint));
    near.chain([([far, 0.0], [[-16.0, 0.0], [0.0, 1.0]])])
        .collect()
}

/// Attribute 0 of the vertices at the target's top left, bottom left and top
/// right for a footprint.
fn parameters((first, along): Footprint) -> [[u32; 4]; 3] {
    // What each axis adds from one side of the target to the other.
    let [x, y] = along.map(|[u, v]| {
        let side = |texels: f32, size: u32| texels * SIZE as f32 / size as f32;
        [side(u, IMAGE_SIZE.0), side(v, IMAGE_SIZE.1)]
    });
    let at = |by: [f32; 2]| [first[0] + by[0], first[1] + by[1], 0.0, 0.0].map(f32::to_bits);
    [at([0.0; 2]), at(y), at(x)]
}

/// [`texture_of_levels`] of one level.
pub(super) fn texture_of(
    gpu: &GpuContext,
    texels: &[u32],
    size: (u32, u32),
    format: DXGI_FORMAT,
    how: (D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES),
) -> ID3D12Resource {
    let desc = texture_desc(size.0, size.1, format, how.0);
    texture_of_levels(gpu, &[texels], desc, how.1)
}

/// How many layers a texture of `desc` has.
pub(super) fn layers(desc: &D3D12_RESOURCE_DESC) -> usize {
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => desc.DepthOrArraySize.into(),
    }
}

/// A texture as `desc` but of `levels`, each as many dwords of its format, by
/// rows, then by slices or layers, uploaded on `gpu`'s queue and left in the
/// state `after`.
pub(super) fn texture_of_levels(
    gpu: &GpuContext,
    levels: &[&[u32]],
    desc: D3D12_RESOURCE_DESC,
    after: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let device = gpu.device();
    let desc = D3D12_RESOURCE_DESC {
        MipLevels: levels.len() as u16,
        ..desc
    };
    let texture = committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    let mut uploads = Vec::new();
    let layers = layers(&desc);
    // Subresources count every level of a layer before the next layer's.
    let parts = (0..).zip(levels).flat_map(|(level, texels)| {
        let places = (level..).step_by(levels.len());
        places.zip(texels.chunks_exact(texels.len() / layers))
    });
    for (subresource, texels) in parts {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: out pointers are to locals.
        unsafe {
            device.GetCopyableFootprints(
                &desc,
                subresource,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut total),
            )
        };
        let pitch = footprint.Footprint.RowPitch as usize / 4;
        let mut dwords = vec![0u32; total as usize / 4];
        let rows = footprint.Footprint.Height * footprint.Footprint.Depth;
        let rows = texels.chunks_exact(texels.len() / rows as usize);
        for (y, row) in rows.enumerate() {
            dwords[y * pitch..][..row.len()].copy_from_slice(row);
        }
        let upload = uploaded(device, &dwords);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // Borrowed pointers: not released when the locations drop.
            pResource: unsafe { std::mem::transmute_copy(&texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: subresource,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&upload) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        // SAFETY: the texture and the upload buffers live until the GPU has
        // run the list.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        uploads.push(upload);
    }
    // SAFETY: as above.
    unsafe {
        list.ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, after)]);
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
    texture
}

/// The texture the drawn pixels sample, of the levels `texels`
/// ([`sampled_texels`]).
fn sampled_texture(gpu: &GpuContext, texels: &[Vec<[u32; CHANNELS]>]) -> ID3D12Resource {
    let levels: Vec<_> = texels.iter().map(|level| level.as_flattened()).collect();
    let how = (
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    let (width, height) = IMAGE_SIZE;
    let desc = texture_desc(width, height, DXGI_FORMAT_R32G32B32A32_FLOAT, how.0);
    texture_of_levels(gpu, &levels, desc, how.1)
}

/// The interpreter's pixel of `program` given barycentrics `i` and `j`,
/// attribute 0 set up from the vertices' `parameters`, and `image`, in `wave`
/// as launched: its colour's dwords, or why it stops. I is y / 8 and J is
/// x / 8 across the target.
fn sampled(
    program: &[u32],
    wave: &Wave64,
    [i, j]: [u32; 2],
    parameters: [[u32; 4]; 3],
    image: &Image,
) -> Result<[u32; CHANNELS], Stop> {
    // dI/dx, dJ/dx, dI/dy, dJ/dy as the rasteriser gives them, near enough
    // (`footprints`).
    let step = 1.0 / SIZE as f32;
    let derivatives = [0.0, step, step, 0.0];
    let mut wave = wave.clone();
    wave.pixel_quads = true;
    wave.set_vgpr(0, 0, i);
    wave.set_vgpr(1, 0, j);
    quad::set_up(&mut wave, (0, 0), parameters, setup);
    wave.images = vec![image.clone()];
    wave.give_barycentric_derivatives(0, [derivatives.map(f32::to_bits); LANES]);
    let ran = wave.run(program, u64::from(STEP_LIMIT));
    ran.map_err(Stop::Program)?;
    match meaning(&wave.exports[&0], 0, ColourFormat::Abgr32) {
        Ok(Output::Colour(colour)) => Ok(colour.map(|c| c.unwrap_or(0))),
        other => panic!("pixel at {i:#x}, {j:#x}: {other:?}"),
    }
}

/// Checks that each of the `pixels` inside the triangle is as the interpreter
/// samples it in `program` ([`sampled`]), or not drawn where that stops, and
/// gives each of its stops in turn.
fn as_sampled(
    program: &[u32],
    pixels: &[[u32; CHANNELS]],
    wave: &Wave64,
    parameters: [[u32; 4]; 3],
    image: &Image,
    at: &str,
) -> Vec<Stop> {
    let mut stops = Vec::new();
    for (n, colour) in (0..).zip(pixels) {
        let [i, j] = [n / SIZE, n % SIZE].map(|at| (at as f32 + 0.5) / SIZE as f32);
        let drawn = *colour != [CLEAR.to_bits(); CHANNELS];
        // Outside the triangle, or on the edge that is not its own.
        if !drawn && i + j >= 1.0 {
            continue;
        }
        let barycentrics = match drawn {
            true => [colour[0], colour[1]],
            false => [i, j].map(f32::to_bits),
        };
        match sampled(program, wave, barycentrics, parameters, image) {
            Ok(want) => assert_eq!(*colour, want, "{at}: {i}, {j}"),
            Err(why) => {
                assert!(!drawn, "{at}: {i}, {j}: {why:?}");
                stops.push(why);
            }
        }
    }
    stops.dedup();
    stops
}

/// What the draws of a pixel that samples share.
struct SampledScene<const N: usize> {
    vs: Lowered,
    /// The T# and the S#, not yet given, at the memory's first dwords, then
    /// the vertices, each with its parameter ([`put_parameters`]) in the
    /// dwords after its position's.
    memory: Memory,
    /// Each triangle's.
    indices: [[u32; 3]; N],
    draw: Draw,
}

/// The scene of `triangles`, in clip space, drawn by `ps`, which names an
/// image, and by a vertex entry that is wide when `ps` is.
fn sampled_scene<const N: usize>(
    gpu: &GpuContext,
    ps: &Lowered,
    triangles: [[(f32, f32); 3]; N],
) -> SampledScene<N> {
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: vec![0; 128],
    };
    let mut slots = (3..).step_by(2).map(|slot| slot * INDEX_STEP);
    let indices = triangles.map(|corners| {
        corners.map(|at| {
            let index = slots.next().expect("without end");
            placed(&mut memory, index, at);
            index
        })
    });
    // The vertex shape with its parameter loaded from the dwords after its
    // position's, so a footprint is whatever its vertices say.
    let mut shape = VERTEX_SHAPE.to_vec();
    shape[9] |= INDEX_STEP;
    let lane = LaneLaunch {
        wide: ps.memory_regions() == COMPUTE_REGIONS,
        ..LaneLaunch::default()
    };
    let vs = lower_lane_with(&shape, STEP_LIMIT, lane);
    assert!(!ps.images().is_empty(), "{:?}", ps.stops());
    let launch = PixelLaunch {
        barycentrics: PIXEL_LAUNCH.barycentrics,
    };
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let format = (launch, ColourFormat::Abgr32);
    let mut draw = Draw::with(gpu, &vs, ps, &memory, bound, format);
    draw.root = root_signature(gpu.device(), lane.wide, stores(ps)).unwrap();
    SampledScene {
        vs,
        memory,
        indices,
        draw,
    }
}

/// Puts each of a triangle's `parameters` after the position of its index.
fn put_parameters(memory: &mut Memory, indices: &[u32; 3], parameters: [[u32; 4]; 3]) {
    for (index, parameter) in indices.iter().zip(parameters) {
        let dword = ((index + INDEX_STEP) / 4) as usize;
        memory.dwords[dword..dword + 4].copy_from_slice(&parameter);
    }
}

/// The wave a [`SampledScene`] is launched from: s0 leads to the T#.
fn sampling_head(memory: &Memory) -> Wave64 {
    let mut head = launched(memory);
    head.sgprs[0] = (MEMORY_BASE as u32).wrapping_sub(T_OFFSET);
    head
}

/// A triangle over half the target, in clip space.
const HALF_DRAWN: [(f32, f32); 3] = [(-1.0, 1.0), (-1.0, -1.0), (1.0, 1.0)];

#[test]
fn a_sampling_pixel_draws_what_the_interpreter_samples() {
    samples_in_waves_of(SAMPLING, Wave::Wave64, false);
}

#[test]
fn a_biased_sampling_pixel_draws_what_the_interpreter_samples() {
    samples_in_waves_of(SAMPLING_BIASED, Wave::Wave64, false);
}

#[test]
fn a_sampling_pixel_of_waves_of_32_lanes_draws_what_the_interpreter_samples() {
    samples_in_waves_of(SAMPLING, Wave::Wave32, false);
}

#[test]
fn a_wide_sampling_pixel_draws_what_the_interpreter_samples() {
    samples_in_waves_of(SAMPLING, Wave::Wave64, true);
}

#[test]
fn a_wide_sampling_pixel_of_waves_of_32_lanes_draws_what_the_interpreter_samples() {
    samples_in_waves_of(SAMPLING, Wave::Wave32, true);
}

/// Draws `program` in waves of `size`, its entries `wide` or not. What this
/// proves: an `image_sample`, biased or not, of one level or of several
/// reads, for each footprint and through each S#, the levels and taps the
/// interpreter does, blended to the same bits; and stops where it stops. Wide
/// (§12.4 step 93), it loads the T# and the S# from the last of eight regions
/// and finds the image's list behind the headers of them all.
fn samples_in_waves_of(program: &[u32], size: Wave, wide: bool) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let quads = LaneLaunch {
        wave: size,
        wide,
        ..PIXEL_LAUNCH
    };
    let ps = lower_lane_with(program, STEP_LIMIT, quads);
    let SampledScene {
        vs,
        mut memory,
        indices: [indices],
        mut draw,
    } = sampled_scene(&gpu, &ps, [HALF_DRAWN]);
    let triangles = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    let pipeline = draw.pipeline(gpu.device(), triangles, draw.triangle_gs.as_ref(), &OPAQUE);
    let cases = footprints();
    // Beside the S#s run, `LOD_BIAS_SEC` 1, `MIP_FILTER` 3, and a plain
    // magnification filter with an anisotropic minification one.
    let mut samplers = SAMPLED_THROUGH.to_vec();
    let [first, lods, filters, last] = SAMPLED_THROUGH[2];
    let plain = (XY_FILTER_ANISO_BILINEAR ^ XY_FILTER_BILINEAR) << 20;
    samplers.extend(
        [filters | 1 << 14, filters | 3 << 26, filters ^ plain]
            .map(|filters| [first, lods, filters, last]),
    );
    let mut stopped = Vec::new();
    for last_level in [0, LAST_LEVEL] {
        let t = sampled_t(last_level);
        let texels = sampled_texels(&t);
        let texture = sampled_texture(&gpu, &texels);
        let image = sampled_image(&t, &texels);
        memory.dwords[..8].copy_from_slice(&image.t);
        let mut head = sampling_head(&memory);
        head.wave = size;
        draw = draw.sampling(&gpu, &vs, (&head, &given(&memory, wide)), image.t, texture);
        for (s, case) in samplers
            .iter()
            .flat_map(|s| cases.iter().map(move |case| (s, case)))
        {
            let at = format!("last level {last_level}, {s:x?}, {case:?}");
            memory.dwords[8..12].copy_from_slice(s);
            let parameters = parameters(*case);
            put_parameters(&mut memory, &indices, parameters);
            draw.memory = uploaded_each(&gpu, &given(&memory, wide));
            let drawn = draw.drawn(&gpu, triangles, &pipeline, &indices);
            let mut wave = head.clone();
            wave.memory = memory.clone();
            let stops = as_sampled(program, &drawn.pixels, &wave, parameters, &image, &at);
            let tally = HatchTally::new();
            assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), [], "{at}");
            assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
            let reached = ps.draw_outcome(&drawn.pixel_stops, &tally).into_iter();
            let reached: Vec<_> = reached.map(|(stop, _)| stop).collect();
            let want: Vec<_> = stops.iter().cloned().map(DrawStop::Program).collect();
            assert_eq!(reached, want, "{at}");
            // The interpolations and the sample.
            assert_eq!(tally.get(Hatch::ShaderApproximate), 1);
            stopped.extend(stops);
        }
    }
    for refusal in [SAMPLER_FORM, LOD_FROM_QUAD, float::NAN] {
        let why = |why: &Stop| matches!(why, Stop::Program(Error::Refused { refusal: r, .. }) if *r == refusal);
        assert!(stopped.iter().any(why), "{refusal:?}");
    }
}

/// Half the target, some of whose quads it covers whole, and a small triangle
/// aslant, in clip space.
const QUADS_DRAWN: [[(f32, f32); 3]; 2] = [HALF_DRAWN, [(-0.7, 0.72), (-0.35, -0.7), (0.68, 0.15)]];

/// The scene of [`quad::PIXEL`] drawn on [`QUADS_DRAWN`] in waves of `size`,
/// its entries `wide` or not ([`given`]), its lowering and its image.
fn quad_scene(gpu: &GpuContext, size: Wave, wide: bool) -> (SampledScene<2>, Lowered, Image) {
    let t = sampled_t(LAST_LEVEL);
    let texels = sampled_texels(&t);
    let image = sampled_image(&t, &texels);
    let launch = LaneLaunch {
        wave: size,
        wide,
        ..PIXEL_LAUNCH
    };
    let ps = lower_quad(&program_of(quad::PIXEL, size), STEP_LIMIT, launch);
    let mut scene = sampled_scene(gpu, &ps, QUADS_DRAWN);
    let memory = &mut scene.memory;
    memory.dwords[..8].copy_from_slice(&image.t);
    memory.dwords[8..12].copy_from_slice(&TITLE_SAMPLER);
    for indices in &scene.indices {
        put_parameters(memory, indices, quad::PARAMETERS);
    }
    let texture = sampled_texture(gpu, &texels);
    let (head, regions) = (sampling_head(memory), given(memory, wide));
    let draw = scene.draw;
    scene.draw = draw.sampling(gpu, &scene.vs, (&head, &regions), image.t, texture);
    scene.draw.memory = uploaded_each(gpu, &regions);
    (scene, ps, image)
}

#[test]
fn a_pixel_that_needs_its_quad_draws_what_the_interpreters_quad_hands_on() {
    draws_a_quad_in_waves_of(Wave::Wave64, false);
}

#[test]
fn a_pixel_of_waves_of_32_lanes_that_needs_its_quad_draws_what_the_interpreters_quad_hands_on() {
    draws_a_quad_in_waves_of(Wave::Wave32, false);
}

#[test]
fn a_wide_pixel_that_needs_its_quad_draws_what_the_interpreters_quad_hands_on() {
    draws_a_quad_in_waves_of(Wave::Wave64, true);
}

#[test]
fn a_wide_pixel_of_waves_of_32_lanes_that_needs_its_quad_draws_what_the_interpreters_quad_hands_on()
{
    draws_a_quad_in_waves_of(Wave::Wave32, true);
}

/// What this proves: a pixel, of waves of `size`, that needs its quad's other
/// pixels is drawn as the interpreter's wave of that quad hands it on, every
/// export to the bit, also where the triangle covers only part of the quad.
/// Each pixel reads of the quad's others what those export themselves, and
/// EXEC at launch is the pixels covered. `wide` (§12.4 step 93), its four
/// lanes read their memory in the last of eight regions.
fn draws_a_quad_in_waves_of(size: Wave, wide: bool) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (scene, ps, image) = quad_scene(&gpu, size, wide);
    let SampledScene {
        vs,
        memory,
        indices,
        draw,
    } = scene;
    let clear: quad::Drawn = [[CLEAR.to_bits(); CHANNELS]; quad::TARGETS];
    for (triangle, indices) in indices.iter().enumerate() {
        let drawn = draw.triangles(&gpu, indices, &OPAQUE);
        let tally = HatchTally::new();
        assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
        assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
        assert_eq!(ps.draw_outcome(&drawn.pixel_stops, &tally), []);
        // Every pixel inside is drawn: one discarded for another lane's bit
        // would pass below for one not covered.
        let corner: Vec<[f32; 4]> = indices.iter().map(|i| vertex(&memory, *i).0).collect();
        let (mark, none) = ([0; CHANNELS], clear[0]);
        let marked = drawn
            .pixels
            .iter()
            .map(|p| if *p == none { none } else { mark });
        triangle_drawn(&marked.collect::<Vec<_>>(), SIZE, &corner, mark, none);
        let pixel = |x: u32, y: u32| -> quad::Drawn {
            let at = (y * SIZE + x) as usize;
            let mut targets = std::iter::once(&drawn.pixels).chain(&drawn.more);
            std::array::from_fn(|_| targets.next().expect("a target")[at])
        };
        let (mut whole, mut partly) = (0, 0);
        for (x, y) in (0..SIZE * SIZE / 4).map(|n| (n % (SIZE / 2) * 2, n / (SIZE / 2) * 2)) {
            let pixels =
                [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(right, down)| pixel(x + right, y + down));
            let covered: Vec<usize> = (0..QUAD_LANES)
                .filter(|lane| pixels[*lane] != clear)
                .collect();
            let Some(first) = covered.first() else {
                continue;
            };
            let at = format!("triangle {triangle}, quad at {x}, {y}, covered {covered:?}");
            // What one pixel reads of the others is what they export.
            let barycentrics = quad::barycentrics(*first, &pixels[*first]);
            for lane in &covered {
                let read = quad::barycentrics(*lane, &pixels[*lane]);
                assert_eq!(read, barycentrics, "{at}: lane {lane}");
            }
            // The pixels not covered lie on the triangle's plane too.
            for of in 0..2 {
                let [left, right, below, far] = barycentrics.map(|ij| f32::from_bits(ij[of]));
                let off = (left + far) - (right + below);
                assert!(off.abs() < 1.0 / 1024.0, "{at}: {barycentrics:x?}");
            }
            let exec = covered.iter().fold(0, |exec, lane| exec | 1 << lane);
            let wave = quad::launched(size, &memory, PRIM_MASK, &barycentrics, exec, &image);
            for (lane, want) in quad::handed_on(wave).into_iter().enumerate() {
                assert_eq!(pixels[lane], want.unwrap_or(clear), "{at}: lane {lane}");
            }
            if covered.len() == QUAD_LANES {
                whole += 1;
            } else {
                partly += 1;
            }
        }
        assert!(
            whole > 0 && partly > 0,
            "triangle {triangle}: {whole}, {partly}"
        );
    }
}

/// A host whose screen derivatives are not the quad's differences, here those
/// of the diagonal pixel alone, runs no wave: each pixel stops by name.
#[test]
fn a_pixel_whose_quad_the_derivatives_do_not_give_draws_nothing_and_is_counted() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (scene, ps, _) = quad_scene(&gpu, Wave::Wave64, false);
    let SampledScene {
        indices, mut draw, ..
    } = scene;
    let spoilt = draw.pixel.replace("ddy_fine(beside)", "ddy_fine(here)");
    assert!(spoilt != draw.pixel, "the exchange is in the entry");
    draw.ps = compile(&spoilt, PIXEL_PROFILE).unwrap();
    let drawn = draw.triangles(&gpu, &indices[0], &OPAQUE);
    let clear = [CLEAR.to_bits(); CHANNELS];
    for target in std::iter::once(&drawn.pixels).chain(&drawn.more) {
        assert!(target.iter().all(|pixel| *pixel == clear), "drew");
    }
    let tally = HatchTally::new();
    let reached = ps.draw_outcome(&drawn.pixel_stops, &tally);
    let [(DrawStop::Program(Stop::Program(Error::Refused { refusal, .. })), _)] = &reached[..]
    else {
        panic!("{reached:?}");
    };
    assert_eq!(*refusal, QUAD_NOT_READ);
    assert_eq!(tally.get(Hatch::ShaderStopped), 1);
}

/// What a draw left: the targets and each stage's stops buffer.
struct Drawn {
    /// Each pixel's four channels' dwords, row by row, of the first target.
    pixels: Vec<[u32; CHANNELS]>,
    /// The same of each target after it.
    more: Vec<Vec<[u32; CHANNELS]>>,
    /// Each pixel's depth, a float's dword, over one cleared to 1.
    depths: Vec<[u32; 1]>,
    vertex_stops: Vec<u32>,
    pixel_stops: Vec<u32>,
    /// The geometry entry's, zero when the draw had none.
    geometry_stops: Vec<u32>,
}

/// A buffer of each of `regions`' dwords.
fn uploaded_each(gpu: &GpuContext, regions: &[Memory]) -> Vec<ID3D12Resource> {
    let upload = |region| uploaded(gpu.device(), &memory_image(region));
    regions.iter().map(upload).collect()
}

/// The launch block of a draw launched as `wave` and given `regions`: one,
/// or a wide entry's several, of which the first `low` answer a 32-bit
/// address.
fn block(vs: &Lowered, (wave, regions): (&Wave64, &[Memory]), low: usize) -> Vec<u32> {
    let headers: Vec<_> = regions.iter().map(Region::of).collect();
    match headers[..] {
        [region] => vs.layout.launch(wave, [region, Region::NONE], None),
        _ => vs.layout.wide_launch(wave, &headers, low, None, 0),
    }
}

/// Whether `ps` stores to an image, which its root signature then has.
fn stores(ps: &Lowered) -> bool {
    ps.images().iter().any(|image| image.stored)
}

/// The places of `heap`'s render target views, from the first on.
fn views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
) -> impl Iterator<Item = D3D12_CPU_DESCRIPTOR_HANDLE> {
    // SAFETY: a live heap of the device's.
    let (first, step) = unsafe {
        (
            heap.GetCPUDescriptorHandleForHeapStart().ptr,
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize,
        )
    };
    (0..).map(move |n| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: first + n * step,
    })
}

/// What the draws share: the pipelines' shaders, root signature, the
/// buffers of the memory regions, launch block and targets.
struct Draw {
    /// Each stage's stops buffer's dwords.
    vertex_slots: usize,
    pixel_slots: usize,
    root: ID3D12RootSignature,
    vs: ID3DBlob,
    /// The rectangle-list geometry entry after `vs`.
    gs: ID3DBlob,
    /// The triangle list's setup geometry entry, for a pixel that
    /// interpolates.
    triangle_gs: Option<ID3DBlob>,
    /// The pixel entry's text, and as compiled.
    pixel: String,
    ps: ID3DBlob,
    memory: Vec<ID3D12Resource>,
    launch: ID3D12Resource,
    /// One for each colour slot the pixel exports to, its view in `rtv_heap`.
    targets: Vec<ID3D12Resource>,
    rtv_heap: ID3D12DescriptorHeap,
    /// The depth target, and its view.
    depth: (ID3D12Resource, ID3D12DescriptorHeap),
    /// The table of the pixel's images, its heap's start, and their textures,
    /// for a pixel that names any.
    image: Option<(ID3D12DescriptorHeap, Vec<ID3D12Resource>)>,
    /// What a storing vertex entry writes, filled before each draw.
    written: Option<Counter>,
}

impl Draw {
    /// Draws over `memory`, whose dwords `bound` holds from its start.
    fn new(
        gpu: &GpuContext,
        vs: &Lowered,
        ps: &Lowered,
        memory: &Memory,
        bound: ID3D12Resource,
    ) -> Draw {
        let flat = (PixelLaunch::default(), ColourFormat::Abgr16Float);
        Draw::with(gpu, vs, ps, memory, bound, flat)
    }

    /// [`Draw::new`] of a pixel launched as `launch`, exporting in
    /// `format`: one that interpolates is drawn through its setup
    /// geometry entries (docs/shader-draw-form.md §11.5).
    fn with(
        gpu: &GpuContext,
        vs: &Lowered,
        ps: &Lowered,
        memory: &Memory,
        bound: ID3D12Resource,
        (launch, format): (PixelLaunch, ColourFormat),
    ) -> Draw {
        let device = gpu.device();
        let vertex = vs
            .vertex(&Launch {
                vertex_index: Some(0),
            })
            .unwrap();
        let linkage = Linkage {
            parameters: vs.handed_on(),
            handed_on: Some(vs.handed_on()),
        };
        let targets = colour_targets(ps, format);
        let pixel = ps.pixel(&linkage, &targets, &launch).unwrap();
        let setup = ps.setup(&linkage, &launch).unwrap();
        let handed_on = vs.handed_on();
        let triangles = setup.as_ref().map(|setup| triangle(&handed_on, setup));
        // Both entries read the block's scalar head, the same in either
        // program's layout, and the region's header in its tail.
        let launch = block(vs, (&launched(memory), std::slice::from_ref(memory)), 0);
        let heap_of = |kind, views| -> ID3D12DescriptorHeap {
            unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: views,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
            .unwrap()
        };
        // A heap is of one view at least.
        let views_of = targets.len().max(1) as u32;
        let rtv_heap = heap_of(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, views_of);
        let dsv_heap = heap_of(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1);
        let desc = texture_desc(
            SIZE,
            SIZE,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let (heap, state) = (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        let targets: Vec<ID3D12Resource> = targets
            .iter()
            .map(|_| committed(device, heap, &desc, state, None).unwrap())
            .collect();
        for (target, view) in targets.iter().zip(views(device, &rtv_heap)) {
            // SAFETY: the heap and target are live.
            unsafe { device.CreateRenderTargetView(target, None, view) };
        }
        let of_depth = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let desc = texture_desc(SIZE, SIZE, DXGI_FORMAT_D32_FLOAT, of_depth);
        let state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        let depth = committed(device, heap, &desc, state, None).unwrap();
        // SAFETY: as above.
        unsafe {
            let view = dsv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateDepthStencilView(&depth, None, view);
        }
        Draw {
            vertex_slots: vs.draw_stop_slots(),
            pixel_slots: ps.draw_stop_slots(),
            root: root_signature(device, false, stores(ps)).unwrap(),
            vs: compile(&vertex, VERTEX_PROFILE).unwrap(),
            gs: compile(&rectangle(&handed_on, setup.as_ref()), GEOMETRY_PROFILE).unwrap(),
            triangle_gs: triangles.map(|hlsl| compile(&hlsl, GEOMETRY_PROFILE).unwrap()),
            ps: compile(&pixel, PIXEL_PROFILE).unwrap(),
            pixel,
            memory: vec![bound],
            launch: uploaded(device, &launch),
            targets,
            rtv_heap,
            depth: (depth, dsv_heap),
            image: None,
            written: None,
        }
    }

    /// The draw over the root signature of wide entries, launched as the
    /// wave is and given the regions ([`block`]).
    fn over(
        mut self,
        gpu: &GpuContext,
        vs: &Lowered,
        launched: (&Wave64, &[Memory]),
        low: usize,
    ) -> Draw {
        self.root = root_signature(gpu.device(), true, false).unwrap();
        self.memory = uploaded_each(gpu, launched.1);
        self.launch = uploaded(gpu.device(), &block(vs, launched, low));
        self
    }

    /// The draw with its launch block made for `launched` ([`block`]), whose
    /// regions all answer a 32-bit address, the pixel's image given as
    /// `words`, and `texture` bound as the sampled image (`IMAGE_ROOT`), as
    /// the resolver binds one.
    fn sampling(
        self,
        gpu: &GpuContext,
        vs: &Lowered,
        launched: (&Wave64, &[Memory]),
        words: [u32; 8],
        texture: ID3D12Resource,
    ) -> Draw {
        let heap = table(gpu, &[Some(&texture)], &[]);
        self.given(gpu, vs, launched, &[words], (heap, vec![texture]))
    }

    /// As [`sampling`](Draw::sampling), the pixel's images given as `words`
    /// and bound by the table in the heap `images` holds with its textures.
    fn given(
        mut self,
        gpu: &GpuContext,
        vs: &Lowered,
        launched: (&Wave64, &[Memory]),
        words: &[[u32; 8]],
        images: (ID3D12DescriptorHeap, Vec<ID3D12Resource>),
    ) -> Draw {
        let mut launch = block(vs, launched, launched.1.len());
        let words: Vec<_> = words.iter().copied().map(Some).collect();
        give_images(&mut launch, 1, &[], &words);
        self.launch = uploaded(gpu.device(), &launch);
        self.image = Some(images);
        self
    }

    /// What `indices` drawn as `topology` with the title's `state` leave,
    /// into the targets cleared and stops buffers zeroed.
    fn run(
        &self,
        gpu: &GpuContext,
        topology: D3D_PRIMITIVE_TOPOLOGY,
        indices: &[u32],
        state: &Carried,
    ) -> Drawn {
        let pipeline = self.pipeline(gpu.device(), topology, None, state);
        self.drawn(gpu, topology, &pipeline, indices)
    }

    /// What `indices` drawn as the console's rectangle list with the
    /// title's `state` leave: a triangle list through the geometry entry,
    /// as the replay draws one.
    fn rectangles(&self, gpu: &GpuContext, indices: &[u32], state: &Carried) -> Drawn {
        let topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        let pipeline = self.pipeline(gpu.device(), topology, Some(&self.gs), state);
        self.drawn(gpu, topology, &pipeline, indices)
    }

    /// What `indices` drawn as a triangle list with the title's `state`
    /// leave, through the setup geometry entry when the pixel
    /// interpolates, as the api's pipeline draws one.
    fn triangles(&self, gpu: &GpuContext, indices: &[u32], state: &Carried) -> Drawn {
        let topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        let pipeline = self.pipeline(gpu.device(), topology, self.triangle_gs.as_ref(), state);
        self.drawn(gpu, topology, &pipeline, indices)
    }

    /// What `indices` drawn as `topology` through `pipeline`, one of
    /// [`Draw::pipeline`]'s, leave.
    fn drawn(
        &self,
        gpu: &GpuContext,
        topology: D3D_PRIMITIVE_TOPOLOGY,
        pipeline: &ID3D12PipelineState,
        indices: &[u32],
    ) -> Drawn {
        let device = gpu.device();
        let index_buffer = uploaded(device, indices);
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .unwrap();
        let rtv = unsafe { self.rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        let (depth, dsv_heap) = &self.depth;
        let dsv = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };
        let size = std::mem::size_of_val(indices) as u32;
        let slots = [self.vertex_slots, self.pixel_slots, GeometryStop::ALL.len()];
        let counters = slots.map(|slots| Counter::new(device, slots));
        // SAFETY: every resource recorded lives until the GPU has run the
        // list.
        unsafe {
            for counter in counters.iter().chain(&self.written) {
                counter.fill(&list);
            }
            // The targets' views follow each other from the first on.
            let count = self.targets.len() as u32;
            list.OMSetRenderTargets(count, (count != 0).then_some(&rtv as _), true, Some(&dsv));
            list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            for (_, view) in self.targets.iter().zip(views(device, &self.rtv_heap)) {
                list.ClearRenderTargetView(view, &[CLEAR; CHANNELS], None);
            }
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(pipeline);
            list.SetGraphicsRootShaderResourceView(LAUNCH_ROOT, self.launch.GetGPUVirtualAddress());
            // Narrow entries have no second region (its header's count is
            // 0): the first stands in.
            let bound = self.memory.len().max(2);
            for (n, &root) in DRAW_MEMORY_ROOTS[..bound].iter().enumerate() {
                let memory = self.memory.get(n).unwrap_or(&self.memory[0]);
                list.SetGraphicsRootShaderResourceView(root, memory.GetGPUVirtualAddress());
            }
            for (parameter, counter) in [VERTEX_STOPS_ROOT, PIXEL_STOPS_ROOT, GEOMETRY_STOPS_ROOT]
                .into_iter()
                .zip(&counters)
            {
                list.SetGraphicsRootUnorderedAccessView(
                    parameter,
                    counter.buffer.GetGPUVirtualAddress(),
                );
            }
            if let Some(written) = &self.written {
                let at = written.buffer.GetGPUVirtualAddress();
                list.SetGraphicsRootUnorderedAccessView(WRITTEN_ROOT, at);
            }
            if let Some((heap, _)) = &self.image {
                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetGraphicsRootDescriptorTable(
                    IMAGE_ROOT,
                    heap.GetGPUDescriptorHandleForHeapStart(),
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
        }
        let held = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let targets = self.targets.iter();
        let targets: Vec<Readback> = targets
            .map(|target| Readback::record(device, &list, target, held))
            .collect();
        let depths = Readback::record(device, &list, depth, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        // SAFETY: as above.
        unsafe {
            for counter in counters.iter().chain(&self.written) {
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

        let [vertex_stops, pixel_stops, geometry_stops] = counters.map(|counter| counter.read());
        let mut targets = targets.iter().map(Readback::pixels);
        Drawn {
            pixels: targets.next().unwrap_or_default(),
            more: targets.collect(),
            depths: depths.pixels(),
            vertex_stops,
            pixel_stops,
            geometry_stops,
        }
    }

    /// The pipeline drawing primitives of `topology`, through the geometry
    /// entry `gs` if any, into the targets with the title's `state`.
    fn pipeline(
        &self,
        device: &ID3D12Device,
        topology: D3D_PRIMITIVE_TOPOLOGY,
        gs: Option<&ID3DBlob>,
        state: &Carried,
    ) -> ID3D12PipelineState {
        let targets = Targets {
            formats: vec![DXGI_FORMAT_R32G32B32A32_FLOAT; self.targets.len()],
            depth: DXGI_FORMAT_D32_FLOAT,
            topology: if topology == D3D_PRIMITIVE_TOPOLOGY_POINTLIST {
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
            } else {
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
            },
            samples: 1,
        };
        pipeline(
            device,
            &self.root,
            blob_bytes(&self.vs),
            gs.map(blob_bytes),
            Some(blob_bytes(&self.ps)),
            &targets,
            state,
        )
        .unwrap()
    }
}

/// A target's pixels copied into a readback buffer by a recorded list.
pub(super) struct Readback {
    buffer: ID3D12Resource,
    /// One a layer.
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    total: u64,
}

impl Readback {
    /// Records into `list` copying `target`, a texture of one level in the
    /// state `held`, which it is left in.
    pub(super) fn record(
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        target: &ID3D12Resource,
        held: D3D12_RESOURCE_STATES,
    ) -> Readback {
        // SAFETY: a live texture.
        let desc = unsafe { target.GetDesc() };
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); layers(&desc)];
        let mut total = 0u64;
        // SAFETY: out pointers are to locals, with a footprint a layer.
        unsafe {
            device.GetCopyableFootprints(
                &desc,
                0,
                footprints.len() as u32,
                0,
                Some(footprints.as_mut_ptr()),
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
        let from = |layer| D3D12_TEXTURE_COPY_LOCATION {
            // Borrowed pointers: not released when the locations drop.
            pResource: unsafe { std::mem::transmute_copy(target) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: layer,
            },
        };
        let to = |footprint| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        // SAFETY: the target and the buffer live until the GPU has run the
        // list.
        unsafe {
            list.ResourceBarrier(&[transition(target, held, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            for (layer, &footprint) in (0..).zip(&footprints) {
                list.CopyTextureRegion(&to(footprint), 0, 0, 0, &from(layer), None);
            }
            list.ResourceBarrier(&[transition(target, D3D12_RESOURCE_STATE_COPY_SOURCE, held)]);
        }
        Readback {
            buffer,
            footprints,
            total,
        }
    }

    /// Each pixel's `N` dwords, the texture's format's, row by row and then
    /// by slices or layers, once the list has run.
    pub(super) fn pixels<const N: usize>(&self) -> Vec<[u32; N]> {
        let mut mapped = std::ptr::null_mut();
        let all = D3D12_RANGE {
            Begin: 0,
            End: self.total as usize,
        };
        // SAFETY: the buffer is `total` bytes, mapped until Unmap.
        unsafe { self.buffer.Map(0, Some(&all), Some(&mut mapped)) }.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(mapped as *const u8, self.total as usize) };
        let pixel_bytes = N * 4;
        let mut out = Vec::new();
        for layer in &self.footprints {
            let size = layer.Footprint;
            let bytes = &bytes[layer.Offset as usize..];
            for y in 0..(size.Height * size.Depth) as usize {
                let row = y * size.RowPitch as usize;
                let row = &bytes[row..][..size.Width as usize * pixel_bytes];
                out.extend(row.chunks_exact(pixel_bytes).map(|p| {
                    std::array::from_fn(|c| {
                        u32::from_le_bytes(p[4 * c..4 * c + 4].try_into().unwrap())
                    })
                }));
            }
        }
        unsafe { self.buffer.Unmap(0, None) };
        out
    }

    /// The pixels of `target`, a render target of four 32-bit channels,
    /// copied by a list of its own on `gpu`'s queue.
    pub(super) fn of(gpu: &GpuContext, target: &ID3D12Resource) -> Vec<[u32; CHANNELS]> {
        Readback::of_state(gpu, target, D3D12_RESOURCE_STATE_RENDER_TARGET)
    }

    /// As [`of`](Readback::of), of a texture of `N` dwords a pixel in the
    /// state `held`.
    pub(super) fn of_state<const N: usize>(
        gpu: &GpuContext,
        target: &ID3D12Resource,
        held: D3D12_RESOURCE_STATES,
    ) -> Vec<[u32; N]> {
        let device = gpu.device();
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .unwrap();
        let readback = Readback::record(device, &list, target, held);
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
        readback.pixels()
    }
}

/// A buffer a shader writes, filled before a run and read back after it:
/// a stage's `stops` buffer, zeroed, or a compute program's memory.
pub(super) struct Counter {
    pub(super) buffer: ID3D12Resource,
    contents: ID3D12Resource,
    readback: ID3D12Resource,
    slots: usize,
}

impl Counter {
    pub(super) fn new(device: &ID3D12Device, slots: usize) -> Counter {
        Counter::filled(device, &vec![0; slots])
    }

    /// A buffer that [`fill`](Counter::fill) fills with `dwords`.
    pub(super) fn filled(device: &ID3D12Device, dwords: &[u32]) -> Counter {
        let slots = dwords.len();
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
            contents: uploaded(device, dwords),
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

    /// Records filling the buffer with what it was made with and readying
    /// it for the run.
    pub(super) unsafe fn fill(&self, list: &ID3D12GraphicsCommandList) {
        list.CopyResource(&self.buffer, &self.contents);
        list.ResourceBarrier(&[transition(
            &self.buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }

    /// Records copying the counts out after the draw.
    pub(super) unsafe fn copy_out(&self, list: &ID3D12GraphicsCommandList) {
        list.ResourceBarrier(&[transition(
            &self.buffer,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&self.readback, &self.buffer);
    }

    /// The counts, once the list has run.
    pub(super) fn read(&self) -> Vec<u32> {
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
