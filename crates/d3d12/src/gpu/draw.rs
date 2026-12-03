//! Host graphics pipelines from the draw form's vertex and pixel entries
//! (docs/shader-draw-form.md §5, §8 step 6): FXC, the entries' root
//! signature, and the pipeline over them.

use super::blit::{blob_bytes, blob_text};
use anaconda_memory::DrawPipeline;
use anaconda_shader::{ENTRY, PIXEL_PROFILE, PIXEL_STOPS, VERTEX_PROFILE, VERTEX_STOPS};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use windows::core::PCSTR;
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{
    ID3DBlob, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
    D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_12_1,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

/// The root parameters of [`root_signature`], by index.
pub const MEMORY_ROOT: u32 = 0;
pub const LAUNCH_ROOT: u32 = 1;
pub const VERTEX_STOPS_ROOT: u32 = 2;
pub const PIXEL_STOPS_ROOT: u32 = 3;

/// The lowest feature level the entries run at: a vertex entry writes its
/// `stops` buffer, and UAVs outside the pixel and compute stages need
/// 11_1 (docs/shader-draw-form.md §5).
const LEAST_LEVEL: D3D_FEATURE_LEVEL = D3D_FEATURE_LEVEL_11_1;

/// Compiles the `entry` of `hlsl` for `profile` with FXC; the error holds
/// the compiler's messages.
pub fn compile(hlsl: &str, entry: &str, profile: &str) -> Result<ID3DBlob, String> {
    let (entry, profile) = CString::new(entry)
        .ok()
        .zip(CString::new(profile).ok())
        .ok_or("an entry or profile with a NUL in it")?;
    let mut code = None;
    let mut errors = None;
    // SAFETY: the source and names outlive the call; out pointers are to
    // locals.
    let compiled = unsafe {
        D3DCompile(
            hlsl.as_ptr() as *const c_void,
            hlsl.len(),
            PCSTR(c"lowered".as_ptr().cast()),
            None,
            None,
            PCSTR(entry.as_ptr().cast()),
            PCSTR(profile.as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    compiled.map_err(|e| {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        format!("{e} {detail}")
    })?;
    code.ok_or_else(|| "D3DCompile gave no code".into())
}

/// The highest feature level `device` supports.
pub fn highest_level(device: &ID3D12Device) -> Result<D3D_FEATURE_LEVEL, String> {
    let levels = [
        D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_12_1,
    ];
    let mut data = D3D12_FEATURE_DATA_FEATURE_LEVELS {
        NumFeatureLevels: levels.len() as u32,
        pFeatureLevelsRequested: levels.as_ptr(),
        MaxSupportedFeatureLevel: D3D_FEATURE_LEVEL_11_0,
    };
    // SAFETY: `data` and the levels it points to outlive the call.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FEATURE_LEVELS,
            &mut data as *mut _ as *mut c_void,
            std::mem::size_of_val(&data) as u32,
        )
    }
    .map_err(|e| format!("cannot read the feature levels: {e}"))?;
    Ok(data.MaxSupportedFeatureLevel)
}

/// The root signature of the draw entries: `memory` (t0) and `launch`
/// (t1), SRVs in the root for both stages, and each stage's `stops`, a UAV
/// in the root seen by that stage alone.
pub fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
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
    // In the order of MEMORY_ROOT, LAUNCH_ROOT, VERTEX_STOPS_ROOT and
    // PIXEL_STOPS_ROOT.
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
    created_root_signature(device, &desc, "draw root signature")
}

/// The root signature `desc` describes, serialized and created on
/// `device`; errors name it as `what`.
pub fn created_root_signature(
    device: &ID3D12Device,
    desc: &D3D12_ROOT_SIGNATURE_DESC,
    what: &str,
) -> Result<ID3D12RootSignature, String> {
    let mut blob = None;
    let mut errors = None;
    // SAFETY: desc and what it points to outlive the call.
    unsafe {
        D3D12SerializeRootSignature(
            desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut errors),
        )
    }
    .map_err(|e| {
        let detail = errors.map(|b| blob_text(&b)).unwrap_or_default();
        format!("cannot serialize the {what}: {e} {detail}")
    })?;
    let blob = blob.ok_or("no root signature blob")?;
    // SAFETY: the blob holds a serialized root signature.
    unsafe { device.CreateRootSignature(0, blob_bytes(&blob)) }
        .map_err(|e| format!("cannot create the {what}: {e}"))
}

/// What a pipeline draws to and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Targets {
    /// Each render target's format, in order.
    pub formats: Vec<DXGI_FORMAT>,
    /// The depth target's format; `DXGI_FORMAT_UNKNOWN` for none.
    pub depth: DXGI_FORMAT,
    pub topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    /// Samples a pixel.
    pub samples: u32,
}

/// The pipeline of the compiled `vs` and `ps` entries over `root`,
/// drawing to `targets`: every channel written, no blending, no depth or
/// stencil test, no culling.
// shortcut: the title's blend, rasteriser and depth-stencil state are not
// carried over yet; carry them when draws are recorded (§8 step 6).
pub fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &ID3DBlob,
    ps: &ID3DBlob,
    targets: &Targets,
) -> Result<ID3D12PipelineState, String> {
    if targets.formats.len() > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize {
        return Err(format!("{} render targets", targets.formats.len()));
    }
    let bytecode = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
        // SAFETY: the blob lives until the pipeline is made.
        pShaderBytecode: unsafe { b.GetBufferPointer() },
        BytecodeLength: unsafe { b.GetBufferSize() },
    };
    let mut blend = D3D12_BLEND_DESC {
        IndependentBlendEnable: true.into(),
        ..Default::default()
    };
    blend.RenderTarget = [D3D12_RENDER_TARGET_BLEND_DESC {
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    }; 8];
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: bytecode(vs),
        PS: bytecode(ps),
        BlendState: blend,
        SampleMask: D3D12_DEFAULT_SAMPLE_MASK,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: targets.topology,
        NumRenderTargets: targets.formats.len() as u32,
        DSVFormat: targets.depth,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: targets.samples.max(1),
            Quality: 0,
        },
        ..Default::default()
    };
    desc.RTVFormats[..targets.formats.len()].copy_from_slice(&targets.formats);
    // SAFETY: desc and the blobs it points to outlive the call.
    unsafe { device.CreateGraphicsPipelineState(&desc) }
        .map_err(|e| format!("cannot create the pipeline: {e}"))
}

/// The draw pipelines a run has made, each made once: the entries compiled
/// once each, over one root signature.
pub struct DrawPipelines {
    device: ID3D12Device,
    /// The root signature, or why the device makes no draw pipelines.
    root: Result<ID3D12RootSignature, String>,
    /// Each entry compiled, or FXC's refusal, so a refused entry many
    /// pipelines share is compiled once.
    compiled: HashMap<(String, &'static str), Result<ID3DBlob, String>>,
    made: HashMap<(String, String, Vec<u32>, [u32; 3]), usize>,
    pipelines: Vec<ID3D12PipelineState>,
}

impl DrawPipelines {
    /// None yet, on `device`.
    pub fn new(device: ID3D12Device) -> DrawPipelines {
        let root = highest_level(&device).and_then(|level| {
            if level.0 < LEAST_LEVEL.0 {
                return Err(format!(
                    "the device's highest feature level is {:#x}; the draw entries need {:#x}",
                    level.0, LEAST_LEVEL.0
                ));
            }
            root_signature(&device)
        });
        DrawPipelines {
            device,
            root,
            compiled: HashMap::new(),
            made: HashMap::new(),
            pipelines: Vec::new(),
        }
    }

    /// `pipeline`'s number, made now if it is new.
    pub fn make(&mut self, pipeline: &DrawPipeline<'_>) -> Result<usize, String> {
        let root = self.root.as_ref().map_err(Clone::clone)?.clone();
        let p = pipeline;
        let key = (
            p.vertex.to_string(),
            p.pixel.to_string(),
            p.targets.to_vec(),
            [p.depth, p.topology, p.samples],
        );
        if let Some(&n) = self.made.get(&key) {
            return Ok(n);
        }
        let targets = Targets {
            formats: p.targets.iter().map(|&f| DXGI_FORMAT(f as i32)).collect(),
            depth: DXGI_FORMAT(p.depth as i32),
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE(p.topology as i32),
            samples: p.samples,
        };
        let vs = self.compiled(pipeline.vertex, VERTEX_PROFILE)?;
        let ps = self.compiled(pipeline.pixel, PIXEL_PROFILE)?;
        let made = self::pipeline(&self.device, &root, &vs, &ps, &targets)?;
        let n = self.pipelines.len();
        self.pipelines.push(made);
        self.made.insert(key, n);
        Ok(n)
    }

    /// `hlsl` compiled for `profile`, compiled now if it is new.
    fn compiled(&mut self, hlsl: &str, profile: &'static str) -> Result<ID3DBlob, String> {
        let key = (hlsl.to_string(), profile);
        let code = self.compiled.entry(key).or_insert_with(|| {
            compile(hlsl, ENTRY, profile)
                .map_err(|e| format!("the {profile} entry does not compile: {e}"))
        });
        code.clone()
    }
}
