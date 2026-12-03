//! The corpus on WARP: each lowered shader is compiled by the host's HLSL
//! compiler and run as a compute pipeline over one buffer of waves, and
//! the buffer is read back and compared with the interpreter's waves.
//!
//! This is the only test of this binary that uses WARP, so it needs no
//! turn at it (see `crates/d3d12/tests/warp.rs`: two queues of one device
//! must not compile shaders at once).

use crate::corpus;
use anaconda_d3d12::gpu::blit::{buffer_desc, committed, transition};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use anaconda_shader::{lower, Lowered, ENTRY, PROFILE};
use std::ffi::{c_void, CString};
use windows::core::{s, Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D12SerializeRootSignature, ID3D12CommandAllocator, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE,
    D3D12_SHADER_BYTECODE, D3D12_SHADER_VISIBILITY_ALL, D3D_ROOT_SIGNATURE_VERSION_1,
};

/// Bytes in a dword.
const DWORD: usize = 4;
/// The root parameter of the shader's one binding, `waves` (u0).
const WAVES: u32 = 0;

#[test]
fn every_program_leaves_each_wave_as_the_interpreter_does() {
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    // Every shader the host's compiler refuses, before any is run: one run
    // of the test names them all.
    let refused: Vec<String> = corpus::programs()
        .iter()
        .filter_map(|program| {
            let lowered = lower(program, corpus::STEP_LIMIT);
            let error = compile(&lowered).err()?;
            Some(format!("{program:#x?}: {error}"))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
    corpus::check_all(|lowered, before, waves| run(&gpu, &root, lowered, before, waves));
}

/// A blob's bytes.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob owns this many bytes at this pointer while it lives.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())
    }
}

/// The root signature of a lowered shader: `waves`, a UAV in the root.
fn root_signature(gpu: &GpuContext) -> ID3D12RootSignature {
    let waves = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &waves,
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

/// `lowered` compiled the way the present shader is
/// (`anaconda_d3d12::gpu::blit`, whose compile is its own), or the
/// compiler's messages.
fn compile(lowered: &Lowered) -> Result<ID3DBlob, String> {
    compile_with(lowered, D3DCOMPILE_OPTIMIZATION_LEVEL3)
}

fn compile_with(lowered: &Lowered, flags: u32) -> Result<ID3DBlob, String> {
    let (entry, profile) = (CString::new(ENTRY).unwrap(), CString::new(PROFILE).unwrap());
    let mut code = None;
    let mut errors = None;
    // SAFETY: the source and names outlive the call; out pointers are to
    // locals.
    let compiled = unsafe {
        D3DCompile(
            lowered.hlsl.as_ptr() as *const c_void,
            lowered.hlsl.len(),
            s!("lowered"),
            None,
            None,
            PCSTR(entry.as_ptr() as *const u8),
            PCSTR(profile.as_ptr() as *const u8),
            flags,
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
    let code = compile(lowered).unwrap();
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

/// Runs `lowered` on the `waves` waves of `before`, one thread a wave, and
/// gives their states back: uploaded, run in place, and read back.
fn run(
    gpu: &GpuContext,
    root: &ID3D12RootSignature,
    lowered: &Lowered,
    before: &[u32],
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

    let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the buffer is `bytes` long, mapped until Unmap, and `before`
    // is that long.
    unsafe {
        upload.Map(0, Some(&none), Some(&mut mapped)).unwrap();
        std::ptr::copy_nonoverlapping(before.as_ptr(), mapped as *mut u32, before.len());
        upload.Unmap(0, Some(&all));
    }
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

// TEMPORARY (removed before the PR is ready): which form of the loop FXC
// accepts for the programs it refuses.
#[test]
fn zz_probe_fxc_forms() {
    use windows::Win32::Graphics::Direct3D::Fxc::{
        D3DCOMPILE_OPTIMIZATION_LEVEL0, D3DCOMPILE_OPTIMIZATION_LEVEL1,
        D3DCOMPILE_SKIP_OPTIMIZATION,
    };
    let ifs = |hlsl: &str, chain: bool| {
        let mut first = true;
        hlsl.lines()
            .map(|line| {
                let t = line.trim();
                if t == "switch (pc)" {
                    String::new()
                } else if let Some(n) = t.strip_prefix("case ").and_then(|r| r.strip_suffix(":")) {
                    let head = if chain && !first { "else if" } else { "if" };
                    first = false;
                    format!("{head} (pc == {n}) {{")
                } else if t == "break;" {
                    "}".to_string()
                } else {
                    line.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    type Form = Box<dyn Fn(&str) -> String>;
    let forms: Vec<(&str, Form, u32)> = vec![
        (
            "as is",
            Box::new(|h| h.to_string()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "O0",
            Box::new(|h| h.to_string()),
            D3DCOMPILE_OPTIMIZATION_LEVEL0,
        ),
        (
            "O1",
            Box::new(|h| h.to_string()),
            D3DCOMPILE_OPTIMIZATION_LEVEL1,
        ),
        (
            "skip opt",
            Box::new(|h| h.to_string()),
            D3DCOMPILE_SKIP_OPTIMIZATION,
        ),
        (
            "ifs",
            Box::new(move |h| ifs(h, false)),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "else ifs",
            Box::new(move |h| ifs(h, true)),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "no [loop]",
            Box::new(|h| h.replace("[loop] while", "while")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "[forcecase]",
            Box::new(|h| h.replace("switch (pc)", "[forcecase] switch (pc)")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "[branch]",
            Box::new(|h| h.replace("switch (pc)", "[branch] switch (pc)")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "[call]",
            Box::new(|h| h.replace("switch (pc)", "[call] switch (pc)")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "[flatten]",
            Box::new(|h| h.replace("switch (pc)", "[flatten] switch (pc)")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "pc copy",
            Box::new(|h| h.replace("switch (pc)", "uint here = pc;\nswitch (here)")),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
        (
            "for loop",
            Box::new(|h| {
                h.replace(
                    "[loop] while (stop == RUNNING)",
                    "[loop] for (uint turn = 0u; turn <= STEP_LIMIT && stop == RUNNING; turn++)",
                )
            }),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
        ),
    ];
    let mut report = String::new();
    for program in corpus::programs() {
        let lowered = lower(&program, corpus::STEP_LIMIT);
        if compile(&lowered).is_ok() {
            continue;
        }
        for (name, form, flags) in &forms {
            let mut changed = lowered.clone();
            changed.hlsl = form(&lowered.hlsl);
            let result = compile_with(&changed, *flags)
                .map(|_| ())
                .map_err(|e| e.replace("\n", " "));
            report += &format!("PROBE {:#x} {name}: {result:?}\n", program[0]);
        }
    }
    panic!("{report}");
}
