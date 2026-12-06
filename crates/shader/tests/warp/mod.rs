//! The corpus on WARP: each lowered shader is compiled by the host's HLSL
//! compiler and run as a compute pipeline over one buffer of waves, and
//! the buffer is read back and compared with the interpreter's waves.
//!
//! The draws through the vertex and pixel entries are in [`draw`], and
//! those through the first real resolver in [`resolve`]. The
//! tests of this binary take turns at WARP ([`turn`]; see
//! `crates/d3d12/tests/warp.rs`: two queues of one device must not compile
//! shaders at once).

mod draw;
mod resolve;

use crate::corpus;
use anaconda_d3d12::gpu::blit::{buffer_desc, committed, transition};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_shader::{
    lower, lower_lane, lower_lane_fetching, ColourTarget, Launch, Linkage, Lowered, Slot, ENTRY,
    PIXEL_PROFILE, PROFILE, VERTEX_PROFILE,
};
use anaconda_wave::export::ColourFormat;
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12Device, ID3D12GraphicsCommandList, ID3D12PipelineState,
    ID3D12Resource, ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL,
};

/// Bytes in a dword.
const DWORD: usize = 4;
/// The root parameters of the shader's bindings: `waves` (u0), `memory`
/// (t0) and `launch` (t1).
const WAVES: u32 = 0;
const MEMORY: u32 = 1;
const LAUNCH: u32 = 2;

/// Held by each test while it uses WARP. Bind it before the context, so
/// that it is released last.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP; a test that panicked in its turn leaves WARP unharmed.
fn turn() -> MutexGuard<'static, ()> {
    WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The corpus's programs are checked in this many parts, each a test of
/// its own, so that a runner that gives each test a process (CI runs
/// cargo-nextest on Windows) runs them on WARP side by side; in one process
/// the parts take turns.
const PARTS: usize = 4;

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
            ("wave", PROFILE, whole.hlsl.clone()),
            ("lane", PROFILE, lane.hlsl.clone()),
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
        let code = compiled.code(&lowered.hlsl, PROFILE).unwrap();
        run(&gpu, &root, &code, before, image, launch, waves)
    });
}

#[test]
fn every_fetch_leaves_each_wave_as_the_interpreter_does() {
    let t0 = Instant::now();
    eprintln!("DIAG start");
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    eprintln!("DIAG device {:.2?}", t0.elapsed());
    let root = root_signature(&gpu);
    eprintln!("DIAG root {:.2?}", t0.elapsed());
    let dir = std::env::var("RUNNER_TEMP").unwrap_or_else(|_| ".".into());
    // The draw form's vertex entry of each fetching program compiles too.
    for (p, program) in corpus::FETCH_PROGRAMS.iter().enumerate() {
        for (f, fetch) in corpus::fetches().iter().enumerate() {
            let t = Instant::now();
            let lane = lower_lane_fetching(program, corpus::STEP_LIMIT, fetch);
            eprintln!("DIAG lower {p}{f} {:.2?}", t.elapsed());
            let t = Instant::now();
            let vertex = lane.vertex(&VERTEX_INDEX).unwrap();
            eprintln!("DIAG vertex text {p}{f} {:.2?} {} bytes", t.elapsed(), vertex.len());
            std::fs::write(format!("{dir}/vtx{p}{f}.hlsl"), &vertex).unwrap();
            std::fs::write(format!("{dir}/lane{p}{f}.hlsl"), &lane.hlsl).unwrap();
            let t = Instant::now();
            if let Err(error) = compile(&vertex, VERTEX_PROFILE) {
                panic!("{program:#x?}, vertex: {error}");
            }
            eprintln!("DIAG vertex compile {p}{f} {:.2?}", t.elapsed());
        }
    }
    let mut compiled = Compiled::default();
    let started = Instant::now();
    eprintln!("DIAG fetch: compile loop done");
    corpus::check_fetching(|lowered, before, image, launch, waves| {
        let t = Instant::now();
        let code = compiled.code(&lowered.hlsl, PROFILE).unwrap();
        let compile = t.elapsed();
        let t = Instant::now();
        let after = run(&gpu, &root, &code, before, image, launch, waves);
        eprintln!("DIAG fetch run: {} waves, hlsl {} bytes, dxbc {} bytes, compile {compile:.2?}, run {:.2?}, since start {:.2?}", waves, lowered.hlsl.len(), unsafe { code.GetBufferSize() }, t.elapsed(), started.elapsed());
        after
    });
    eprintln!("DIAG fetch: check done {:.2?}", started.elapsed());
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
    let targets: Vec<ColourTarget> = lane
        .layout
        .slots()
        .iter()
        .filter_map(|slot| match slot {
            Slot::Export(mrt @ 0..=7) => Some(ColourTarget {
                slot: *mrt,
                target: *mrt,
                format: ColourFormat::Abgr32,
            }),
            _ => None,
        })
        .collect();
    lane.pixel(&linkage, &targets).unwrap()
}

/// Writes each entry's compile times to the log, past the test harness's
/// capture, so a passing run shows them (docs/shader-draw-form.md §7).
fn report(times: &[Timed]) {
    let mut log = std::io::stderr();
    for form in ["wave", "lane", "vertex", "pixel"] {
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

/// The root signature of a lowered shader: `waves`, a UAV, and `memory`
/// and `launch`, SRVs, all in the root.
fn root_signature(gpu: &GpuContext) -> ID3D12RootSignature {
    let parameter = |kind, register| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    // In the order of WAVES, MEMORY and LAUNCH.
    let parameters = [
        parameter(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    anaconda_d3d12::gpu::draw::created_root_signature(gpu.device(), &desc, "root signature")
        .unwrap()
}

/// `hlsl` compiled for `profile` the way the run compiles its draw
/// entries (`anaconda_d3d12::gpu::draw::compile`), or the compiler's
/// messages.
fn compile(hlsl: &str, profile: &str) -> Result<ID3DBlob, String> {
    anaconda_d3d12::gpu::draw::compile(hlsl, ENTRY, profile)
}

/// Compiled compute `code` as a pipeline.
fn pipeline(gpu: &GpuContext, root: &ID3D12RootSignature, code: &ID3DBlob) -> ID3D12PipelineState {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        CS: D3D12_SHADER_BYTECODE {
            // SAFETY: the blob lives until the pipeline is made.
            pShaderBytecode: unsafe { code.GetBufferPointer() },
            BytecodeLength: unsafe { code.GetBufferSize() },
        },
        ..Default::default()
    };
    // SAFETY: desc and what it points to outlive the call.
    unsafe { gpu.device().CreateComputePipelineState(&desc) }.unwrap()
}

/// Runs a lowered shader's compiled `code` on the `waves` waves of
/// `before`, one thread a wave, with the memory `image` and the `launch`
/// block, and gives their states back: uploaded, run in place, and read
/// back.
fn run(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    code: &ID3DBlob,
    before: &[u32],
    image: &[u32],
    launch: &[u32],
    waves: usize,
) -> Vec<u32> {
    let device = gpu.device();
    let t = Instant::now();
    let pipeline = pipeline(gpu, root, code);
    eprintln!("DIAG pipeline {:.2?}", t.elapsed());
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
    let memory = uploaded(device, image);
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
        list.SetComputeRootShaderResourceView(MEMORY, memory.GetGPUVirtualAddress());
        list.SetComputeRootShaderResourceView(LAUNCH, launch.GetGPUVirtualAddress());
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
    let t = Instant::now();
    gpu.queue()
        .timeline()
        .wait(ran, &mut Event::new().unwrap())
        .unwrap();
    eprintln!("DIAG execute {:.2?}", t.elapsed());

    let mut mapped = std::ptr::null_mut();
    // SAFETY: the buffer is `bytes` long and mapped until Unmap.
    unsafe {
        readback.Map(0, Some(&all), Some(&mut mapped)).unwrap();
        let after = std::slice::from_raw_parts(mapped as *const u32, bytes / DWORD).to_vec();
        readback.Unmap(0, Some(&none));
        after
    }
}

/// A buffer in an upload heap holding `dwords`.
fn uploaded(device: &ID3D12Device, dwords: &[u32]) -> ID3D12Resource {
    let bytes = std::mem::size_of_val(dwords);
    let buffer = committed(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        &buffer_desc(bytes as u64),
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
    )
    .unwrap();
    let mut mapped = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: bytes,
    };
    // SAFETY: the buffer is `bytes` long, mapped until Unmap, and `dwords`
    // is that long.
    unsafe {
        buffer
            .Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped))
            .unwrap();
        std::ptr::copy_nonoverlapping(dwords.as_ptr(), mapped as *mut u32, dwords.len());
        buffer.Unmap(0, Some(&all));
    }
    buffer
}
