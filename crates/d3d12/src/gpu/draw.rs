//! Host graphics pipelines from the draw form's vertex and pixel entries
//! (docs/shader-draw-form.md §5, §8 step 6): FXC, the entries' root
//! signature, and the pipeline over them.

use super::blit::{blob_bytes, blob_text};
use super::replay::Pipeline;
use anaconda_memory::list::replay::Unresolved;
use anaconda_memory::list::resolve::DrawFacts;
use anaconda_memory::{Descriptions, DrawPipeline};
use anaconda_pipeline::{Carried, StencilOps, TargetBlend};
use anaconda_shader::{
    ENTRY, GEOMETRY_PROFILE, GEOMETRY_STOPS, IMAGE_REGISTER, MEMORY1_REGISTER, PIXEL_PROFILE,
    PIXEL_STOPS, VERTEX_PROFILE, VERTEX_STOPS,
};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::time::Instant;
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
/// The geometry entry's `stops` (design/rect-list.md §5,
/// docs/shader-draw-form.md §11.5).
pub const GEOMETRY_STOPS_ROOT: u32 = 4;
/// The pixel entry's sampled image, a table of one SRV at
/// [`IMAGE_REGISTER`] in a shader-visible heap; bound only for a draw
/// whose pixel entry samples.
pub const IMAGE_ROOT: u32 = 5;
/// `memory1` ([`MEMORY1_REGISTER`]), the draw's second region of title
/// memory: a descriptor table's, read where the first region gives
/// nothing.
pub const MEMORY1_ROOT: u32 = 6;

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

/// The root signature of the draw entries: `memory` (t0), one region's
/// dwords raw, so it can be a buffer placed over title memory, and
/// `launch` (t1), whose tail holds that region's header; SRVs in the root
/// for every stage; and each stage's `stops`, a UAV in the root seen by
/// that stage alone, the geometry entry's bound only for a pipeline with a
/// geometry entry: a rectangle list, or a triangle list whose pixel
/// interpolates; the pixel entry's sampled image, a table of one SRV
/// ([`IMAGE_ROOT`]); and `memory1` ([`MEMORY1_ROOT`]), a second region's
/// dwords raw, as `memory`.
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
    let image = image_range();
    // In the order of MEMORY_ROOT, LAUNCH_ROOT, VERTEX_STOPS_ROOT,
    // PIXEL_STOPS_ROOT, GEOMETRY_STOPS_ROOT, IMAGE_ROOT and MEMORY1_ROOT.
    let parameters = [
        parameter(srv, 0, D3D12_SHADER_VISIBILITY_ALL),
        parameter(srv, 1, D3D12_SHADER_VISIBILITY_ALL),
        parameter(uav, VERTEX_STOPS.into(), D3D12_SHADER_VISIBILITY_VERTEX),
        parameter(uav, PIXEL_STOPS.into(), D3D12_SHADER_VISIBILITY_PIXEL),
        parameter(uav, GEOMETRY_STOPS.into(), D3D12_SHADER_VISIBILITY_GEOMETRY),
        image_table(&image),
        parameter(srv, MEMORY1_REGISTER.into(), D3D12_SHADER_VISIBILITY_ALL),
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

/// The one SRV at [`IMAGE_REGISTER`] a sampling pixel entry reads.
pub fn image_range() -> D3D12_DESCRIPTOR_RANGE {
    D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: IMAGE_REGISTER.into(),
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }
}

/// A pixel-visible table parameter of the one range `range`, which must
/// outlive the parameter's use.
pub fn image_table(range: &D3D12_DESCRIPTOR_RANGE) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: range,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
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

/// The pipeline of the compiled `vs`, `gs` (a rectangle list's geometry
/// entry, or an interpolating triangle list's setup entry, if any) and `ps` entries over `root`, drawing to `targets` with
/// the title's blend, rasteriser and depth-stencil `state`
/// (docs/shader-draw-form.md §9.9 step 9).
pub fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &ID3DBlob,
    gs: Option<&ID3DBlob>,
    ps: &ID3DBlob,
    targets: &Targets,
    state: &Carried,
) -> Result<ID3D12PipelineState, String> {
    if targets.formats.len() > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize {
        return Err(format!("{} render targets", targets.formats.len()));
    }
    let bytecode = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
        // SAFETY: the blob lives until the pipeline is made.
        pShaderBytecode: unsafe { b.GetBufferPointer() },
        BytecodeLength: unsafe { b.GetBufferSize() },
    };
    let (blend, r, d) = (&state.blend, &state.rasterizer, &state.depth_stencil);
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // A borrowed pointer: not released when desc drops.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: bytecode(vs),
        GS: gs.map(bytecode).unwrap_or_default(),
        PS: bytecode(ps),
        BlendState: D3D12_BLEND_DESC {
            AlphaToCoverageEnable: blend.alpha_to_coverage.into(),
            IndependentBlendEnable: blend.independent.into(),
            RenderTarget: blend.targets.map(target_blend),
        },
        SampleMask: state.sample_mask,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE(r.fill_mode as i32),
            CullMode: D3D12_CULL_MODE(r.cull_mode as i32),
            FrontCounterClockwise: r.front_counter_clockwise.into(),
            DepthBias: r.depth_bias,
            DepthBiasClamp: f32::from_bits(r.depth_bias_clamp),
            SlopeScaledDepthBias: f32::from_bits(r.slope_scaled_depth_bias),
            DepthClipEnable: r.depth_clip.into(),
            MultisampleEnable: r.multisample.into(),
            AntialiasedLineEnable: r.antialiased_line.into(),
            ForcedSampleCount: r.forced_sample_count,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(r.conservative as i32),
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: d.depth.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK(d.depth_write_mask as i32),
            DepthFunc: D3D12_COMPARISON_FUNC(d.depth_function as i32),
            StencilEnable: d.stencil.into(),
            StencilReadMask: d.stencil_read_mask,
            StencilWriteMask: d.stencil_write_mask,
            FrontFace: stencil_ops(&d.front),
            BackFace: stencil_ops(&d.back),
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

/// One render target's blend state as D3D12 takes it.
fn target_blend(t: TargetBlend) -> D3D12_RENDER_TARGET_BLEND_DESC {
    D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: t.blend.into(),
        LogicOpEnable: t.logic_op_enable.into(),
        SrcBlend: D3D12_BLEND(t.source as i32),
        DestBlend: D3D12_BLEND(t.destination as i32),
        BlendOp: D3D12_BLEND_OP(t.operation as i32),
        SrcBlendAlpha: D3D12_BLEND(t.source_alpha as i32),
        DestBlendAlpha: D3D12_BLEND(t.destination_alpha as i32),
        BlendOpAlpha: D3D12_BLEND_OP(t.operation_alpha as i32),
        LogicOp: D3D12_LOGIC_OP(t.logic_op as i32),
        RenderTargetWriteMask: t.write_mask,
    }
}

/// One face's stencil operations as D3D12 takes them.
fn stencil_ops(ops: &StencilOps) -> D3D12_DEPTH_STENCILOP_DESC {
    D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(ops.fail as i32),
        StencilDepthFailOp: D3D12_STENCIL_OP(ops.depth_fail as i32),
        StencilPassOp: D3D12_STENCIL_OP(ops.pass as i32),
        StencilFunc: D3D12_COMPARISON_FUNC(ops.function as i32),
    }
}

/// What a draw pipeline is made from: the vertex, geometry and pixel
/// entries' HLSL, the target formats, the depth format, topology and
/// samples, and the title's state.
type PipelineKey = (String, Option<String>, String, Vec<u32>, [u32; 3], Carried);

/// The draw pipelines a run has made, each made once: the entries compiled
/// once each, over one root signature.
pub struct DrawPipelines {
    device: ID3D12Device,
    /// The root signature, or why the device makes no draw pipelines.
    root: Result<ID3D12RootSignature, String>,
    /// Each entry compiled, or FXC's refusal, so a refused entry many
    /// pipelines share is compiled once.
    compiled: HashMap<(String, &'static str), Result<ID3DBlob, String>>,
    made: HashMap<PipelineKey, usize>,
    pipelines: Vec<ID3D12PipelineState>,
    /// Each api description number asked for, and the number of its
    /// pipeline here or why it was not made, so a refused one is asked
    /// for and logged once.
    described: HashMap<usize, Result<usize, String>>,
    /// What each description asked for says of its draws, kept when it
    /// was first asked for.
    facts: HashMap<usize, DrawFacts>,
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
            described: HashMap::new(),
            facts: HashMap::new(),
        }
    }

    /// The host pipeline of the api's description numbered `description`
    /// (docs/shader-draw-form.md §9.6), made at its first use from what
    /// `descriptions` holds of it, and whether this call made it: the draw
    /// then waited for its compile. A pipeline made before, at creation
    /// under `ANACONDA_DRAW_PIPELINES`, is only found. A failure is logged
    /// the first time and refused as [`Unresolved::PipelineNotMade`].
    pub fn described(
        &mut self,
        description: usize,
        descriptions: &dyn Descriptions,
    ) -> Result<Pipeline, Unresolved> {
        let made_before = self.pipelines.len();
        let made = match self.described.get(&description) {
            Some(made) => made.clone(),
            None => {
                let mut facts = None;
                let made = descriptions.make(description, &mut |p| {
                    facts = Some(DrawFacts::of(p));
                    self.make(p)
                });
                if let Some(facts) = facts {
                    self.facts.insert(description, facts);
                }
                if let Err(e) = &made {
                    eprintln!("[graphics] description {description}: no host pipeline: {e}");
                }
                self.described.insert(description, made.clone());
                made
            }
        };
        let n = made.map_err(|_| Unresolved::PipelineNotMade)?;
        // `descriptions` is outside code: a number `make` never gave is
        // refused, not indexed.
        let state = self
            .pipelines
            .get(n)
            .ok_or(Unresolved::PipelineNotMade)?
            .clone();
        let root = self
            .root
            .as_ref()
            .map_err(|_| Unresolved::PipelineNotMade)?;
        Ok(Pipeline {
            state,
            root: root.clone(),
            // `make` gives a new pipeline the next number.
            waited: n >= made_before,
        })
    }

    /// What description `description`'s pipeline says of its draws, once
    /// [`described`](DrawPipelines::described) was asked for it.
    pub fn facts(&self, description: usize) -> Option<&DrawFacts> {
        self.facts.get(&description)
    }

    /// `pipeline`'s number, made now if it is new.
    pub fn make(&mut self, pipeline: &DrawPipeline<'_>) -> Result<usize, String> {
        let root = self.root.as_ref().map_err(Clone::clone)?.clone();
        let p = pipeline;
        let key = (
            p.vertex.to_string(),
            p.geometry.map(str::to_string),
            p.pixel.to_string(),
            p.targets.to_vec(),
            [p.depth, p.topology, p.samples],
            *p.state,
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
        let started = Instant::now();
        let vs = self.compiled(pipeline.vertex, VERTEX_PROFILE)?;
        let gs = match pipeline.geometry {
            Some(hlsl) => Some(self.compiled(hlsl, GEOMETRY_PROFILE)?),
            None => None,
        };
        let ps = self.compiled(pipeline.pixel, PIXEL_PROFILE)?;
        let compiled = started.elapsed();
        let made = self::pipeline(
            &self.device,
            &root,
            &vs,
            gs.as_ref(),
            &ps,
            &targets,
            p.state,
        )?;
        let n = self.pipelines.len();
        // A draw waits for both: a run tells a compile stall from GPU time.
        eprintln!(
            "[graphics] host pipeline {n}: compiled in {} ms ({} + {} chars), made in {} ms",
            compiled.as_millis(),
            pipeline.vertex.len(),
            pipeline.pixel.len(),
            (started.elapsed() - compiled).as_millis()
        );
        self.pipelines.push(made);
        self.made.insert(key, n);
        Ok(n)
    }

    /// `hlsl` compiled for `profile`, compiled now if it is new.
    fn compiled(&mut self, hlsl: &str, profile: &'static str) -> Result<ID3DBlob, String> {
        let key = (hlsl.to_string(), profile);
        let code = self.compiled.entry(key).or_insert_with(|| {
            dump(hlsl, profile);
            let started = Instant::now();
            let code = compile(hlsl, ENTRY, profile);
            eprintln!(
                "[graphics] {profile} compiled in {} ms ({} chars)",
                started.elapsed().as_millis(),
                hlsl.len()
            );
            code.map_err(|e| format!("the {profile} entry does not compile: {e}"))
        });
        code.clone()
    }
}

/// Writes `hlsl` to the `ANACONDA_HLSL_DUMP` folder, if one is set, and
/// logs where; a failure is logged and nothing else changes.
fn dump(hlsl: &str, profile: &str) {
    let Some(dir) = anaconda_switch::Switches::from_env()
        .ok()
        .and_then(|s| s.text("ANACONDA_HLSL_DUMP").map(str::to_string))
    else {
        return;
    };
    // FNV-1a: a stable name for the same text across runs.
    let hash = hlsl.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let path = std::path::Path::new(&dir).join(format!("{profile}-{hash:016x}.hlsl"));
    match std::fs::write(&path, hlsl) {
        Ok(()) => eprintln!("[graphics] HLSL written to {}", path.display()),
        Err(e) => eprintln!("[graphics] cannot write {}: {e}", path.display()),
    }
}
