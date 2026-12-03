//! The corpus on WARP: each lowered shader is compiled by the host's HLSL
//! compiler and run as a compute pipeline over one buffer of waves, and
//! the buffer is read back and compared with the interpreter's waves.
//!
//! The draws through the vertex and pixel entries are in [`draw`]. The
//! tests of this binary take turns at WARP ([`turn`]; see
//! `crates/d3d12/tests/warp.rs`: two queues of one device must not compile
//! shaders at once).

mod draw;

use crate::corpus;
use anaconda_d3d12::gpu::blit::{buffer_desc, committed, transition};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_shader::{
    lower, lower_lane, ColourTarget, Launch, Linkage, Lowered, Slot, ENTRY, PIXEL_PROFILE, PROFILE,
    VERTEX_PROFILE,
};
use anaconda_wave::export::ColourFormat;
use std::ffi::{c_void, CString};
use std::io::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use windows::core::{s, Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D12SerializeRootSignature, ID3D12CommandAllocator, ID3D12Device, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
    D3D12_ROOT_PARAMETER_TYPE_SRV, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL,
    D3D_ROOT_SIGNATURE_VERSION_1,
};

/// Bytes in a dword.
const DWORD: usize = 4;
/// The root parameters of the shader's bindings: `waves` (u0) and
/// `memory` (t0).
const WAVES: u32 = 0;
const MEMORY: u32 = 1;

/// Held by each test while it uses WARP. Bind it before the context, so
/// that it is released last.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP; a test that panicked in its turn leaves WARP unharmed.
fn turn() -> MutexGuard<'static, ()> {
    WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn every_program_leaves_each_wave_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    // Every shader the host's compiler refuses, before any is run: one run
    // of the test names them all. Each program is compiled as the wave
    // form, and the draw form in all three of its entries.
    let mut refused = Vec::new();
    let mut times: Vec<Timed> = Vec::new();
    for program in &corpus::programs() {
        let whole = lower(program, corpus::STEP_LIMIT);
        let lane = lower_lane(program, corpus::STEP_LIMIT);
        let entries = [
            ("wave", PROFILE, whole.hlsl.clone()),
            ("lane", PROFILE, lane.hlsl.clone()),
            ("vertex", VERTEX_PROFILE, lane.vertex(&LAUNCH).unwrap()),
            ("pixel", PIXEL_PROFILE, pixel(&lane)),
        ];
        for (form, profile, hlsl) in entries {
            let started = Instant::now();
            let compiled = compile(&hlsl, profile);
            times.push((form, started.elapsed(), program.clone()));
            if let Err(error) = compiled {
                refused.push(format!("{program:#x?}, {form}: {error}"));
            }
        }
    }
    report(&times);
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    corpus::check_all(|lowered, before, image, waves| {
        run(&gpu, &root, lowered, before, image, waves)
    });
}

/// A compile: the entry, how long it took and the program's dwords.
type Timed = (&'static str, Duration, Vec<u32>);

/// Where the corpus's vertex programs are given the vertex index.
const LAUNCH: Launch = Launch {
    vertex_index: Some(0),
};

/// The pixel entry of `lane` with each attribute linked to the parameter
/// of its number and each colour slot drawn to the target of its number.
fn pixel(lane: &Lowered) -> String {
    let linkage = Linkage {
        parameters: (0..32).collect(),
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

/// A blob's bytes.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns this many bytes at this pointer while it lives.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())
    }
}

/// The root signature of a lowered shader: `waves`, a UAV, and `memory`,
/// an SRV, both in the root.
fn root_signature(gpu: &GpuContext) -> ID3D12RootSignature {
    let parameter = |kind| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let parameters = [
        parameter(D3D12_ROOT_PARAMETER_TYPE_UAV),
        parameter(D3D12_ROOT_PARAMETER_TYPE_SRV),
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
    unsafe {
        gpu.device()
            .CreateRootSignature(0, blob_bytes(&blob.unwrap()))
    }
    .unwrap()
}

/// `hlsl` compiled for `profile` the way the present shader is
/// (`anaconda_d3d12::gpu::blit`, whose compile is its own), or the
/// compiler's messages.
fn compile(hlsl: &str, profile: &str) -> Result<ID3DBlob, String> {
    let (entry, profile) = (CString::new(ENTRY).unwrap(), CString::new(profile).unwrap());
    let mut code = None;
    let mut errors = None;
    // SAFETY: the source and names outlive the call; out pointers are to
    // locals.
    let compiled = unsafe {
        D3DCompile(
            hlsl.as_ptr() as *const c_void,
            hlsl.len(),
            s!("lowered"),
            None,
            None,
            PCSTR(entry.as_ptr() as *const u8),
            PCSTR(profile.as_ptr() as *const u8),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    compiled.map_err(|e| {
        let detail = errors
            .map(|blob| String::from_utf8_lossy(blob_bytes(&blob)).into_owned())
            .unwrap_or_default();
        format!("{e} {detail}")
    })?;
    Ok(code.unwrap())
}

/// `lowered` as a compute pipeline.
fn pipeline(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    lowered: &Lowered,
) -> ID3D12PipelineState {
    let code = compile(&lowered.hlsl, PROFILE).unwrap();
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

/// Runs `lowered` on the `waves` waves of `before`, one thread a wave, with
/// the memory `image`, and gives their states back: uploaded, run in place,
/// and read back.
fn run(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    lowered: &Lowered,
    before: &[u32],
    image: &[u32],
    waves: usize,
) -> Vec<u32> {
    let device = gpu.device();
    let pipeline = pipeline(gpu, root, lowered);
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
