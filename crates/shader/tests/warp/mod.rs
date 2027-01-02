//! The corpus on WARP: each lowered shader is compiled by the host's HLSL
//! compiler and run as a compute pipeline over one buffer of waves, and
//! the buffer is read back and compared with the interpreter's waves.
//!
//! The draws through the vertex and pixel entries are in [`draw`], a
//! mesh shader's pass and draw in [`mesh`], a compute program's pass in
//! [`compute`], its image accesses in [`image`], a pixel's buffer writes in
//! [`pixel_store`], and those through the first real resolver in [`resolve`]. The
//! tests of this binary take turns at WARP ([`turn`]; see
//! `crates/d3d12/tests/warp.rs`: two queues of one device must not compile
//! shaders at once).

mod compute;
mod draw;
mod image;
mod mesh;
mod pixel_store;
mod resolve;

use crate::corpus;
use anaconda_d3d12::gpu::blit::{self, blob_bytes, buffer_desc, committed, transition};
use anaconda_d3d12::gpu::draw::{mesh_root_signature, ShapeTableBuffer};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_measure::HatchTally;
use anaconda_rdna::Wave;
use anaconda_shader::{
    lower, lower_compute, lower_lane, lower_lane_fetching, ColourTarget, Launch, Linkage, Lowered,
    PixelLaunch, Region, Slot, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST, ENTRY, PIXEL_PROFILE,
    PROFILE, VERTEX_PROFILE,
};
use anaconda_wave::compute::GROUP_THREADS;
use anaconda_wave::export::ColourFormat;
use anaconda_wave::Wave64;
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12DescriptorHeap, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
};

/// Bytes in a dword.
const DWORD: usize = 4;
/// What a buffer read in place of the written one holds.
const STALE: u32 = 0xdead_beef;
// The root parameters of the shader's bindings, the run's; only the tests
// of image accesses bind the image's table, and a reading test's
// `memory1` is bound to `memory` again when it gives no second region
// (its header's count is 0).
use anaconda_d3d12::gpu::draw::{
    COMPUTE_IMAGE_ROOT, COMPUTE_LAUNCH_ROOT as LAUNCH, COMPUTE_STOPS_ROOT as STOPS,
    COMPUTE_WAVES_ROOT as WAVES, COMPUTE_WRITABLE_MEMORY_ROOTS as WRITABLE_MEMORY,
    MESH_MEMORY_ROOTS as MESH_MEMORY,
};
use draw::Counter;

/// Held by each test while it uses WARP. Bind it before the context, so
/// that it is released last.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP; a test that panicked in its turn leaves WARP unharmed.
/// `text` as a pipeline holds it, for the run of the tests.
fn shared(
    text: impl Into<std::sync::Arc<str>>,
) -> &'static std::sync::Arc<anaconda_memory::ShaderText> {
    Box::leak(Box::new(std::sync::Arc::new(
        anaconda_memory::ShaderText::new(text),
    )))
}

fn turn() -> MutexGuard<'static, ()> {
    WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The corpus's programs are checked in this many parts, each a test of
/// its own, so that a runner that gives each test a process (CI runs
/// cargo-nextest on Windows) runs them on WARP side by side; in one process
/// the parts take turns. So many that, with no shader compiled before,
/// each ends well inside CI's limit per test.
const PARTS: usize = 16;

#[test]
fn every_program_of_part_0_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(0);
}

#[test]
fn every_program_of_part_1_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(1);
}

#[test]
fn every_program_of_part_2_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(2);
}

#[test]
fn every_program_of_part_3_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(3);
}

#[test]
fn every_program_of_part_4_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(4);
}

#[test]
fn every_program_of_part_5_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(5);
}

#[test]
fn every_program_of_part_6_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(6);
}

#[test]
fn every_program_of_part_7_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(7);
}

#[test]
fn every_program_of_part_8_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(8);
}

#[test]
fn every_program_of_part_9_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(9);
}

#[test]
fn every_program_of_part_10_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(10);
}

#[test]
fn every_program_of_part_11_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(11);
}

#[test]
fn every_program_of_part_12_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(12);
}

#[test]
fn every_program_of_part_13_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(13);
}

#[test]
fn every_program_of_part_14_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(14);
}

#[test]
fn every_program_of_part_15_leaves_each_wave_as_the_interpreter_does() {
    every_program_of_part_leaves_each_wave_as_the_interpreter_does(15);
}

/// Every [`PARTS`]th program of the corpus from the `part`th compiles in
/// each entry and leaves each wave as the interpreter does.
fn every_program_of_part_leaves_each_wave_as_the_interpreter_does(part: usize) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let programs: Vec<Vec<u32>> = corpus::programs()
        .into_iter()
        .skip(part)
        .step_by(PARTS)
        .collect();
    // Every shader the host's compiler refuses, before any is run: one run
    // of the test names them all. Each program is compiled as the wave
    // form, and the draw form in all three of its entries.
    let mut compiled = Compiled::default();
    let mut refused = Vec::new();
    let mut times: Vec<Timed> = Vec::new();
    for program in &programs {
        let whole = lower(program, corpus::STEP_LIMIT);
        let lane = lower_lane(program, corpus::STEP_LIMIT);
        let entries = [
            ("wave", PROFILE, whole.hlsl()),
            ("lane", PROFILE, lane.hlsl()),
            (
                "vertex",
                VERTEX_PROFILE,
                lane.vertex(&VERTEX_INDEX).unwrap(),
            ),
            ("pixel", PIXEL_PROFILE, pixel(&lane)),
        ];
        for (form, profile, hlsl) in entries {
            let started = Instant::now();
            let code = compiled.code(&hlsl, profile);
            times.push((form, started.elapsed(), program.clone()));
            if let Err(error) = code {
                refused.push(format!("{program:#x?}, {form}: {error}"));
            }
        }
    }
    report(&times);
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    corpus::check_all(&programs, |lowered, before, image, launch, waves| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        run(&gpu, &root, &code, before, &[image], launch, waves, None)
    });
}

/// The corpus's programs of waves of 32 lanes are checked in this many
/// parts, for the reason of [`PARTS`].
const NARROW_PARTS: usize = 2;

#[test]
fn every_narrow_program_of_part_0_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_narrow_program_of_part_leaves_each_wave_as_the_interpreter_does(0);
}

#[test]
fn every_narrow_program_of_part_1_leaves_each_wave_of_32_lanes_as_the_interpreter_does() {
    every_narrow_program_of_part_leaves_each_wave_as_the_interpreter_does(1);
}

/// Every [`NARROW_PARTS`]th of the programs whose instructions follow the
/// wave's size, from the `part`th, leaves each wave of 32 lanes as the
/// interpreter does (docs/shader-draw-form.md §12.4 step 88).
fn every_narrow_program_of_part_leaves_each_wave_as_the_interpreter_does(part: usize) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let programs: Vec<Vec<u32>> = corpus::narrow_programs()
        .into_iter()
        .skip(part)
        .step_by(NARROW_PARTS)
        .collect();
    let mut compiled = Compiled::default();
    corpus::check_narrow(&programs, |lowered, before, image, launch, waves| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        run(&gpu, &root, &code, before, &[image], launch, waves, None)
    });
}

#[test]
fn every_fetch_leaves_each_wave_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // Of several buffers it reads every region a mesh stage does.
    let root = mesh_root_signature(gpu.device()).unwrap();
    // The draw form's vertex entry of each fetching program compiles too.
    for program in corpus::FETCH_PROGRAMS {
        for fetch in &corpus::fetches() {
            let lane = lower_lane_fetching(program, corpus::STEP_LIMIT, fetch, false);
            let vertex = lane.vertex(&VERTEX_INDEX).unwrap();
            if let Err(error) = compile(&vertex, VERTEX_PROFILE) {
                panic!("{program:#x?}, vertex: {error}");
            }
        }
    }
    let mut compiled = Compiled::default();
    corpus::check_fetching(|lowered, before, image, launch, waves| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        let images = vec![image; lowered.memory_regions()];
        run(&gpu, &root, &code, before, &images, launch, waves, None)
    });
}

#[test]
fn a_pixels_helper_lanes_leave_each_wave_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let mut compiled = Compiled::default();
    for wave in [Wave::Wave64, Wave::Wave32] {
        corpus::check_helpers(wave, |lowered, before, image, launch, waves| {
            let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
            run(&gpu, &root, &code, before, &[image], launch, waves, None)
        });
    }
}

#[test]
fn a_pixels_quad_leaves_each_wave_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let mut compiled = Compiled::default();
    for wave in [Wave::Wave64, Wave::Wave32] {
        corpus::quad::check_quads(wave, |lowered, before, image, launch, waves| {
            let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
            run(&gpu, &root, &code, before, &[image], launch, waves, None)
        });
    }
}

#[test]
fn the_sine_and_cosine_of_every_exponent_are_the_interpreters() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    corpus::check_turns(|lowered, before, image, launch, waves| {
        let code = compile(&lowered.hlsl(), PROFILE).unwrap();
        run(&gpu, &root, &code, before, &[image], launch, waves, None)
    });
}

/// The corpus's writing programs are checked in this many parts, for the
/// reason of [`PARTS`].
const WRITING_PARTS: usize = 60;

#[test]
fn every_writing_program_of_part_0_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(0);
}

#[test]
fn every_writing_program_of_part_1_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(1);
}

#[test]
fn every_writing_program_of_part_2_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(2);
}

#[test]
fn every_writing_program_of_part_3_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(3);
}

#[test]
fn every_writing_program_of_part_4_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(4);
}

#[test]
fn every_writing_program_of_part_5_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(5);
}

#[test]
fn every_writing_program_of_part_6_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(6);
}

#[test]
fn every_writing_program_of_part_7_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(7);
}

#[test]
fn every_writing_program_of_part_8_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(8);
}

#[test]
fn every_writing_program_of_part_9_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(9);
}

#[test]
fn every_writing_program_of_part_10_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(10);
}

#[test]
fn every_writing_program_of_part_11_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(11);
}

#[test]
fn every_writing_program_of_part_12_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(12);
}

#[test]
fn every_writing_program_of_part_13_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(13);
}

#[test]
fn every_writing_program_of_part_14_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(14);
}

#[test]
fn every_writing_program_of_part_15_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(15);
}

#[test]
fn every_writing_program_of_part_16_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(16);
}

#[test]
fn every_writing_program_of_part_17_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(17);
}

#[test]
fn every_writing_program_of_part_18_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(18);
}

#[test]
fn every_writing_program_of_part_19_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(19);
}

#[test]
fn every_writing_program_of_part_20_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(20);
}

#[test]
fn every_writing_program_of_part_21_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(21);
}

#[test]
fn every_writing_program_of_part_22_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(22);
}

#[test]
fn every_writing_program_of_part_23_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(23);
}

#[test]
fn every_writing_program_of_part_24_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(24);
}

#[test]
fn every_writing_program_of_part_25_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(25);
}

#[test]
fn every_writing_program_of_part_26_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(26);
}

#[test]
fn every_writing_program_of_part_27_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(27);
}

#[test]
fn every_writing_program_of_part_28_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(28);
}

#[test]
fn every_writing_program_of_part_29_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(29);
}

#[test]
fn every_writing_program_of_part_30_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(30);
}

#[test]
fn every_writing_program_of_part_31_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(31);
}

#[test]
fn every_writing_program_of_part_32_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(32);
}

#[test]
fn every_writing_program_of_part_33_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(33);
}

#[test]
fn every_writing_program_of_part_34_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(34);
}

#[test]
fn every_writing_program_of_part_35_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(35);
}

#[test]
fn every_writing_program_of_part_36_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(36);
}

#[test]
fn every_writing_program_of_part_37_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(37);
}

#[test]
fn every_writing_program_of_part_38_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(38);
}

#[test]
fn every_writing_program_of_part_39_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(39);
}

#[test]
fn every_writing_program_of_part_40_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(40);
}

#[test]
fn every_writing_program_of_part_41_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(41);
}

#[test]
fn every_writing_program_of_part_42_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(42);
}

#[test]
fn every_writing_program_of_part_43_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(43);
}

#[test]
fn every_writing_program_of_part_44_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(44);
}

#[test]
fn every_writing_program_of_part_45_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(45);
}

#[test]
fn every_writing_program_of_part_46_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(46);
}

#[test]
fn every_writing_program_of_part_47_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(47);
}

#[test]
fn every_writing_program_of_part_48_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(48);
}

#[test]
fn every_writing_program_of_part_49_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(49);
}

#[test]
fn every_writing_program_of_part_50_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(50);
}

#[test]
fn every_writing_program_of_part_51_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(51);
}

#[test]
fn every_writing_program_of_part_52_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(52);
}

#[test]
fn every_writing_program_of_part_53_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(53);
}

#[test]
fn every_writing_program_of_part_54_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(54);
}

#[test]
fn every_writing_program_of_part_55_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(55);
}

#[test]
fn every_writing_program_of_part_56_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(56);
}

#[test]
fn every_writing_program_of_part_57_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(57);
}

#[test]
fn every_writing_program_of_part_58_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(58);
}

#[test]
fn every_writing_program_of_part_59_leaves_each_wave_and_its_memory_as_the_interpreter_does() {
    every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(59);
}

/// Every [`WRITING_PARTS`]th writing program from the `part`th compiles in
/// both compute entries and leaves each wave and its memory as the
/// interpreter does.
fn every_writing_program_of_part_leaves_each_wave_and_its_memory_as_the_interpreter_does(
    part: usize,
) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    // Every program's two compute entries compile before any is run.
    let mut compiled = Compiled::default();
    let mut refused = Vec::new();
    let programs: Vec<Vec<u32>> = corpus::writing_programs()
        .into_iter()
        .skip(part)
        .step_by(WRITING_PARTS)
        .collect();
    let mut times: Vec<Timed> = Vec::new();
    for program in &programs {
        let lowered = lower_compute(program, corpus::STEP_LIMIT);
        let entries = [
            ("state", lowered.hlsl()),
            ("pass", lowered.compute_waves(GROUP_THREADS).unwrap()),
        ];
        for (form, hlsl) in entries {
            let started = Instant::now();
            let code = compiled.code(&hlsl, PROFILE);
            times.push((form, started.elapsed(), program.clone()));
            if let Err(error) = code {
                refused.push(format!("{program:#x?}, {form}: {error}"));
            }
        }
    }
    report(&times);
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    corpus::check_writing(&programs, Wave::Wave64, |lowered, before, image, launch| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        let [states, memory, _]: [Vec<u32>; 3] = run_writing(
            &gpu,
            (&root, lowered.memory_regions()),
            blob_bytes(&code),
            before,
            &[image],
            lowered.shape_image(),
            launch,
            1,
            1,
            None,
        )
        .try_into()
        .unwrap();
        (states, memory)
    });
}

#[test]
fn a_scalar_load_partly_or_wholly_past_its_bound_leaves_each_wave_as_the_interpreter_does() {
    // Also in the corpus's parts; alone here, so that a failure names the
    // zero-fill (docs/shader-draw-form.md §12.4 step 32).
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let programs: Vec<Vec<u32>> = [
        corpus::SCALAR_PARTLY_PAST,
        corpus::SCALAR_SGPR_PAST,
        corpus::SCALAR_ONE_PAST,
        corpus::SCALAR_UNALIGNED_PAST,
        corpus::SCALAR_STRADDLE,
        corpus::SCALAR_PAST_4_GIB,
    ]
    .map(<[u32]>::to_vec)
    .into();
    let mut compiled = Compiled::default();
    corpus::check_all(&programs, |lowered, before, image, launch, waves| {
        let code = compiled.code(&lowered.hlsl(), PROFILE).unwrap();
        run(&gpu, &root, &code, before, &[image], launch, waves, None)
    });
}

#[test]
fn a_load_reads_the_first_region_where_it_gives_the_address_else_the_second() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    // s_mov_b32 s3, 0, then s_load_dword s4, s[2:3], 0x0: a 32-bit
    // address, widened against each region's base.
    let program = [0xbe83_0380, 0xf400_0101, 0xfa00_0000, 0xbf81_0000];
    let lowered = lower(&program, corpus::STEP_LIMIT);
    // The regions' low halves overlap at 0x8..0x10, so an address there
    // is given by both.
    let first = [10, 11, 12, 13];
    let second = [20, 21, 22, 23];
    let regions = [
        Region {
            base: 0x1_0000_0000,
            dwords: first.len() as u32,
        },
        Region {
            base: 0x2_0000_0008,
            dwords: second.len() as u32,
        },
    ];
    // By the address in s2: what s4 loads, or `None` for a stopped wave.
    let cases = [
        (0x0, Some(10)),  // the first region only
        (0x14, Some(23)), // the second region only
        (0x8, Some(12)),  // both: the first wins
        (0x40, None),     // neither: the lane stops
    ];
    let worlds: Vec<Wave64> = cases
        .iter()
        .map(|&(address, _)| {
            let mut wave = Wave64::new();
            wave.sgprs[2] = address;
            wave
        })
        .collect();
    let before: Vec<u32> = worlds
        .iter()
        .flat_map(|wave| lowered.layout.store(wave))
        .collect();
    let launch = lowered.layout.launch(&Wave64::new(), regions, None);
    let code = compile(&lowered.hlsl(), PROFILE).unwrap();
    let after = run(
        &gpu,
        &root,
        &code,
        &before,
        &[&first, &second],
        &launch,
        worlds.len(),
        None,
    );
    let tally = HatchTally::new();
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    for ((address, loaded), (world, state)) in cases.iter().zip(worlds.iter().zip(states)) {
        let outcome = lowered.outcome(state, &tally);
        let mut wave = world.clone();
        lowered.layout.load(state, &mut wave);
        match loaded {
            Some(value) => {
                assert!(outcome.is_ok(), "{address:#x}: {outcome:?}");
                assert_eq!(wave.sgprs[4], *value, "{address:#x}");
            }
            None => assert!(outcome.is_err(), "{address:#x}: the lane stops"),
        }
    }
}

/// Each source a test has compiled, by profile, with what the compiler
/// gave: the corpus compiles each program's forms before it runs them, and
/// the fetch check runs one lane form for each buffer, so a run takes the
/// code already made rather than compiling the same source again (FXC
/// takes minutes over some lane forms).
#[derive(Default)]
struct Compiled(HashMap<(&'static str, String), Result<ID3DBlob, String>>);

impl Compiled {
    /// `hlsl` compiled for `profile`, compiled once.
    fn code(&mut self, hlsl: &str, profile: &'static str) -> Result<ID3DBlob, String> {
        self.0
            .entry((profile, hlsl.to_owned()))
            .or_insert_with(|| compile(hlsl, profile))
            .clone()
    }
}

/// A compile: the entry, how long it took and the program's dwords.
type Timed = (&'static str, Duration, Vec<u32>);

/// Where the corpus's vertex programs are given the vertex index.
const VERTEX_INDEX: Launch = Launch {
    vertex_index: Some(0),
};

/// The pixel entry of `lane` with each attribute linked to the parameter
/// of its number and each colour slot drawn to the target of its number.
fn pixel(lane: &Lowered) -> String {
    let linkage = Linkage {
        parameters: (0..32).collect(),
        handed_on: None,
    };
    let targets = colour_targets(lane, ColourFormat::Abgr32);
    // An interpolating program takes I and J in v0 and v1, as the api
    // draws one.
    let launch = PixelLaunch {
        barycentrics: Some(0),
    };
    lane.pixel(&linkage, &targets, &launch).unwrap()
}

/// Each colour slot `pixel` exports to, in `format`, drawn to the target of
/// its number.
fn colour_targets(pixel: &Lowered, format: ColourFormat) -> Vec<ColourTarget> {
    let slots = pixel.layout.slots().iter();
    let targets = slots.filter_map(|slot| match slot {
        Slot::Export(mrt @ 0..=7) => Some(ColourTarget {
            slot: *mrt,
            target: *mrt,
            format,
            integer: false,
        }),
        _ => None,
    });
    targets.collect()
}

/// Writes each entry's compile times to the log, past the test harness's
/// capture, so a passing run shows them (docs/shader-draw-form.md §7).
fn report(times: &[Timed]) {
    let mut log = std::io::stderr();
    for form in ["wave", "lane", "vertex", "pixel", "state", "pass"] {
        let of: Vec<&Timed> = times.iter().filter(|t| t.0 == form).collect();
        let total: Duration = of.iter().map(|t| t.1).sum();
        let Some(slowest) = of.iter().max_by_key(|t| t.1) else {
            continue;
        };
        let _ = writeln!(
            log,
            "compile {form}: {} programs, {total:.2?} in all, slowest {:.2?}: {:x?}",
            of.len(),
            slowest.1,
            slowest.2
        );
    }
}

/// The root signature of a lowered shader: the run's
/// (`anaconda_d3d12::gpu::draw::compute_root_signature`), for an entry of
/// three regions at most, every one but a wide compute entry.
fn root_signature(gpu: &GpuContext) -> ID3D12RootSignature {
    wide_root_signature(gpu, COMPUTE_REGIONS_FIRST)
}

/// As [`root_signature`], for an entry of `regions` regions
/// (`Lowered::memory_regions`).
fn wide_root_signature(gpu: &GpuContext, regions: usize) -> ID3D12RootSignature {
    anaconda_d3d12::gpu::draw::compute_root_signature(gpu.device(), regions, false).unwrap()
}

/// As [`root_signature`], for an entry that reads an image, or `stores` to
/// one.
fn image_root_signature(gpu: &GpuContext, stores: bool) -> ID3D12RootSignature {
    let (device, regions) = (gpu.device(), COMPUTE_REGIONS_FIRST);
    anaconda_d3d12::gpu::draw::compute_root_signature(device, regions, stores).unwrap()
}

/// `hlsl` compiled for `profile` the way the run compiles its draw
/// entries (`anaconda_d3d12::gpu::draw::compile`), or the compiler's
/// messages.
fn compile(hlsl: &str, profile: &str) -> Result<ID3DBlob, String> {
    anaconda_d3d12::gpu::draw::compile(hlsl, ENTRY, profile)
}

/// Compiled compute `code` as a pipeline, as the run makes a mesh
/// pipeline's (`anaconda_d3d12::gpu::draw::compute_pipeline`).
fn pipeline(gpu: &GpuContext, root: &ID3D12RootSignature, code: &[u8]) -> ID3D12PipelineState {
    anaconda_d3d12::gpu::draw::compute_pipeline(gpu.device(), root, code).unwrap()
}

/// Runs a lowered shader's compiled `code` on the `waves` waves of
/// `before`, one thread a wave, with `images` bound as its memory regions
/// in order (`memory1` the first again when it is alone, and those past
/// the second only over `root`s of a mesh pass), the `launch` block and
/// the images' `table` if any, and gives their states back: uploaded, run
/// in place, and read back.
#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    code: &ID3DBlob,
    before: &[u32],
    images: &[&[u32]],
    launch: &[u32],
    waves: usize,
    table: Option<&ID3D12DescriptorHeap>,
) -> Vec<u32> {
    let device = gpu.device();
    let pipeline = pipeline(gpu, root, blob_bytes(code));
    let bytes = std::mem::size_of_val(before);
    let all = D3D12_RANGE {
        Begin: 0,
        End: bytes,
    };
    let none = D3D12_RANGE::default();
    let buffer =
        |heap, state| committed(device, heap, &buffer_desc(bytes as u64), state, None).unwrap();

    let upload = uploaded(device, before);
    // The shader reads the memory where it was uploaded.
    let memory: Vec<_> = images.iter().map(|image| uploaded(device, image)).collect();
    let launch = uploaded(device, launch);
    let mut desc = buffer_desc(bytes as u64);
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let states: ID3D12Resource = committed(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        &desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap();
    let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    // SAFETY: every resource recorded lives until the GPU has run the list.
    unsafe {
        list.CopyResource(&states, &upload);
        list.ResourceBarrier(&[transition(
            &states,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetComputeRootSignature(root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(WAVES, states.GetGPUVirtualAddress());
        list.SetComputeRootShaderResourceView(LAUNCH, launch.GetGPUVirtualAddress());
        for (n, root) in MESH_MEMORY
            .into_iter()
            .enumerate()
            .take(memory.len().max(2))
        {
            let region = memory.get(n).unwrap_or(&memory[0]);
            list.SetComputeRootShaderResourceView(root, region.GetGPUVirtualAddress());
        }
        bind_images(&list, table);
        list.Dispatch(waves as u32, 1, 1);
        list.ResourceBarrier(&[transition(
            &states,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&readback, &states);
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
    // SAFETY: the buffer is `bytes` long and mapped until Unmap.
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let after = std::slice::from_raw_parts(mapped as *const u32, bytes / DWORD).to_vec();
        readback.Unmap(0, Some(&none));
        after
    }
}

/// Runs a compute program's compiled `code` ([`lower_compute`]) of
/// `regions` regions (`Lowered::memory_regions`) over `root`, made for as
/// many, for `waves` threads over the states `before`, with `images`
/// bound writable as the first memory regions in order, each region after
/// them bound to the first's buffer again, as the run binds a region not
/// given (its header gives 0 dwords), the shape tables' image and rows
/// (`Lowered::shape_image`) bound as buffers when not empty, the `launch`
/// block, a `stops` buffer of `stops` zeroed dwords and the image's `table`
/// if any, and gives back the states, each image and the stops in that order.
#[allow(clippy::too_many_arguments)]
fn run_writing(
    gpu: &GpuContext,
    (root, regions): (&ID3D12RootSignature, usize),
    code: &[u8],
    before: &[u32],
    images: &[&[u32]],
    (tables, rows): (&[u32], usize),
    launch: &[u32],
    waves: usize,
    stops: usize,
    table: Option<&ID3D12DescriptorHeap>,
) -> Vec<Vec<u32>> {
    assert!((1..=regions).contains(&images.len()) && regions <= COMPUTE_REGIONS);
    let device = gpu.device();
    let tables = (!tables.is_empty()).then(|| ShapeTableBuffer::new(device, tables, rows).unwrap());
    let mut written = vec![Counter::filled(device, before)];
    written.extend(images.iter().map(|image| Counter::filled(device, image)));
    written.push(Counter::new(device, stops));
    let launch = uploaded(device, launch);
    let (states, counts) = (&written[0], &written[written.len() - 1]);
    let given = &written[1..=images.len()];
    run_in_place(gpu, root, code, &written, waves, |list| {
        // SAFETY: every buffer bound lives until `run_in_place` returns.
        unsafe {
            list.SetComputeRootUnorderedAccessView(WAVES, states.buffer.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(LAUNCH, launch.GetGPUVirtualAddress());
            for (n, root) in WRITABLE_MEMORY.into_iter().enumerate().take(regions) {
                let region = given.get(n).unwrap_or(&given[0]);
                list.SetComputeRootUnorderedAccessView(root, region.buffer.GetGPUVirtualAddress());
            }
            list.SetComputeRootUnorderedAccessView(STOPS, counts.buffer.GetGPUVirtualAddress());
            if let Some(tables) = &tables {
                tables.bind(list);
            }
            bind_images(list, table);
        }
    })
}

/// Runs `code` over `root` for `waves` threads with what `bind` binds, and
/// gives back what it leaves in each of `written`: each filled, run in place,
/// and read back.
fn run_in_place(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    code: &[u8],
    written: &[Counter],
    waves: usize,
    bind: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Vec<Vec<u32>> {
    let device = gpu.device();
    let pipeline = pipeline(gpu, root, code);
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    // SAFETY: every resource recorded lives until the GPU has run the list.
    unsafe {
        for buffer in written {
            buffer.fill(&list);
        }
        list.SetComputeRootSignature(root);
        list.SetPipelineState(&pipeline);
        bind(&list);
        list.Dispatch(waves as u32, 1, 1);
        for buffer in written {
            buffer.copy_out(&list);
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
    written.iter().map(|buffer| buffer.read()).collect()
}

/// Binds the images' table of a compute root signature, the start of heap
/// `table`, if any.
fn bind_images(list: &ID3D12GraphicsCommandList, table: Option<&ID3D12DescriptorHeap>) {
    let Some(heap) = table else {
        return;
    };
    // SAFETY: the callers keep the heap until the GPU has run the list.
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        let first = heap.GetGPUDescriptorHandleForHeapStart();
        list.SetComputeRootDescriptorTable(COMPUTE_IMAGE_ROOT, first);
    }
}

/// A buffer in an upload heap holding `dwords`.
fn uploaded(device: &ID3D12Device, dwords: &[u32]) -> ID3D12Resource {
    blit::uploaded(device, dwords).unwrap()
}
