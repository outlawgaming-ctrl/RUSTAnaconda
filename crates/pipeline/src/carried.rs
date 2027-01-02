//! The title's pipeline state the host carries into its own pipeline
//! (docs/shader-draw-form.md §9.9 step 9): the blend, sample mask,
//! rasteriser and depth-stencil state of a graphics pipeline, checked field
//! by field against what a D3D12 graphics pipeline description can hold.
//!
//! The values are D3D12's, as the parser reads them. A value the host has
//! no meaning for, a record the host cannot draw with, and a missing state
//! record are each a refusal that names it, never a default: a draw with a
//! pipeline whose state is not carried is refused (§9.6). Fields that have
//! no effect, such as the factors of a target that does not blend, are
//! given D3D12's default values, so pipelines that draw the same compare
//! equal.

use crate::{
    Blend, DepthStencil, Kind, Pipeline, Rasterizer, Stage, StencilOps, Subobject, TargetBlend,
    MAX_RENDER_TARGETS,
};

// D3D12_BLEND: the factors from ZERO to SRC_ALPHA_SAT have no gaps; 12 and
// 13 are not factors.
const BLEND_ZERO: u32 = 1;
const BLEND_ONE: u32 = 2;
const BLEND_SRC_COLOR: u32 = 3;
const BLEND_INV_SRC_COLOR: u32 = 4;
const BLEND_DEST_ALPHA: u32 = 7;
const BLEND_INV_DEST_ALPHA: u32 = 8;
const BLEND_DEST_COLOR: u32 = 9;
const BLEND_INV_DEST_COLOR: u32 = 10;
const BLEND_SRC_ALPHA_SAT: u32 = 11;
const BLEND_BLEND_FACTOR: u32 = 14;
const BLEND_INV_BLEND_FACTOR: u32 = 15;
// The dual-source factors, SRC1_COLOR to INV_SRC1_ALPHA, with no gaps.
const BLEND_SRC1_COLOR: u32 = 16;
const BLEND_INV_SRC1_COLOR: u32 = 17;
const BLEND_INV_SRC1_ALPHA: u32 = 19;
/// The factors that read a colour, which D3D12 refuses for alpha.
const COLOUR_FACTORS: [u32; 6] = [
    BLEND_SRC_COLOR,
    BLEND_INV_SRC_COLOR,
    BLEND_DEST_COLOR,
    BLEND_INV_DEST_COLOR,
    BLEND_SRC1_COLOR,
    BLEND_INV_SRC1_COLOR,
];

/// Whether `blend` reads the pixel's second source (dual-source blending):
/// a factor of the first target's, the only one D3D12 lets read it.
pub fn dual_source(blend: &Blend) -> bool {
    let t = &blend.targets[0];
    t.blend
        && [t.source, t.destination, t.source_alpha, t.destination_alpha]
            .iter()
            .any(|f| (BLEND_SRC1_COLOR..=BLEND_INV_SRC1_ALPHA).contains(f))
}

// D3D12_BLEND_OP: ADD to MAX, with no gaps.
const BLEND_OP_ADD: u32 = 1;
const BLEND_OP_MAX: u32 = 5;

/// D3D12_LOGIC_OP_NOOP, the logic op of a target that does none.
const LOGIC_OP_NOOP: u32 = 4;
/// D3D12_COLOR_WRITE_ENABLE_ALL: every bit a write mask may hold.
const WRITE_ALL: u8 = 0xf;

const FILL_WIREFRAME: u32 = 2;
const FILL_SOLID: u32 = 3;
const CULL_NONE: u32 = 1;
const CULL_FRONT: u32 = 2;
const CULL_BACK: u32 = 3;
/// D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF.
const CONSERVATIVE_OFF: u32 = 0;
/// D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON.
const CONSERVATIVE_ON: u32 = 1;

const DEPTH_WRITE_ZERO: u32 = 0;
const DEPTH_WRITE_ALL: u32 = 1;

// D3D12_COMPARISON_FUNC: NEVER to ALWAYS, with no gaps.
const COMPARISON_NEVER: u32 = 1;
const COMPARISON_LESS: u32 = 2;
const COMPARISON_ALWAYS: u32 = 8;

// D3D12_STENCIL_OP: KEEP to DECR, with no gaps.
const STENCIL_KEEP: u32 = 1;
const STENCIL_DECR: u32 = 8;
/// D3D12_DEFAULT_STENCIL_READ_MASK and _WRITE_MASK.
const STENCIL_MASK_ALL: u8 = 0xff;

// D3D12_PRIMITIVE_TOPOLOGY_TYPE: POINT, LINE and TRIANGLE. PATCH needs hull
// code, which is refused.
const TOPOLOGY_POINT: u32 = 1;
/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE`, a type a triangle list does not
/// draw under.
pub const TOPOLOGY_LINE: u32 = 2;
/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE`, the type a triangle list draws
/// under.
pub const TOPOLOGY_TRIANGLE: u32 = 3;
/// The console's rectangle list as a pipeline's topology type, which
/// D3D12 does not have (design/rect-list.md §5): carried, and drawn under
/// a host pipeline of type [`TOPOLOGY_TRIANGLE`] with a geometry entry that
/// makes each rectangle's fourth corner ([`host_topology`]).
pub const TOPOLOGY_RECTANGLE: u32 = 19;

/// The D3D12 topology type the host draws a pipeline of `topology_type`
/// with: a rectangle list as triangles, every other type as it is.
pub fn host_topology(topology_type: u32) -> u32 {
    if topology_type == TOPOLOGY_RECTANGLE {
        TOPOLOGY_TRIANGLE
    } else {
        topology_type
    }
}

/// D3D12_DEFAULT_SAMPLE_MASK: every sample written.
const SAMPLE_MASK_ALL: u32 = u32::MAX;

/// DXGI_FORMAT_UNKNOWN: no depth target.
const NO_DEPTH_FORMAT: u32 = 0;
/// The DXGI formats a depth target can have: D32_FLOAT_S8X24_UINT,
/// D32_FLOAT, D24_UNORM_S8_UINT, D16_UNORM and the console's
/// D16_UNORM_S8_UINT (118, drawn on the host as D24_UNORM_S8_UINT).
const DEPTH_FORMATS: [u32; 5] = [20, 40, 45, 55, 118];

/// A target that does not blend, with D3D12's default factors.
const NO_BLEND: TargetBlend = TargetBlend {
    blend: false,
    logic_op_enable: false,
    source: BLEND_ONE,
    destination: BLEND_ZERO,
    operation: BLEND_OP_ADD,
    source_alpha: BLEND_ONE,
    destination_alpha: BLEND_ZERO,
    operation_alpha: BLEND_OP_ADD,
    logic_op: LOGIC_OP_NOOP,
    write_mask: WRITE_ALL,
};

/// The stencil operations of a face with the stencil test off: D3D12's
/// defaults.
const NO_STENCIL: StencilOps = StencilOps {
    fail: STENCIL_KEEP,
    depth_fail: STENCIL_KEEP,
    pass: STENCIL_KEEP,
    function: COMPARISON_ALWAYS,
};

/// The host's own state for a pipeline that is not the title's: every
/// channel written, no blending, no depth or stencil test, no culling.
pub const OPAQUE: Carried = Carried {
    blend: Blend {
        alpha_to_coverage: false,
        independent: true,
        targets: [NO_BLEND; MAX_RENDER_TARGETS],
    },
    sample_mask: SAMPLE_MASK_ALL,
    rasterizer: Rasterizer {
        fill_mode: FILL_SOLID,
        cull_mode: CULL_NONE,
        front_counter_clockwise: false,
        depth_bias: 0,
        depth_bias_clamp: 0,
        slope_scaled_depth_bias: 0,
        depth_clip: true,
        multisample: false,
        antialiased_line: false,
        forced_sample_count: 0,
        conservative: CONSERVATIVE_OFF,
    },
    depth_stencil: DepthStencil {
        depth: false,
        depth_write_mask: DEPTH_WRITE_ZERO,
        depth_function: COMPARISON_LESS,
        stencil: false,
        stencil_read_mask: STENCIL_MASK_ALL,
        stencil_write_mask: STENCIL_MASK_ALL,
        front: NO_STENCIL,
        back: NO_STENCIL,
        depth_bounds_test: false,
    },
};

/// A graphics pipeline's state the host carries, beside its shaders and
/// target formats; in D3D12's numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Carried {
    pub blend: Blend,
    pub sample_mask: u32,
    pub rasterizer: Rasterizer,
    pub depth_stencil: DepthStencil,
}

/// The state of `pipeline` the host carries, or why it carries none: the
/// first record or field it cannot draw with.
pub fn carried(pipeline: &Pipeline<'_>) -> Result<Carried, String> {
    if pipeline.kind != Kind::Graphics {
        return Err("a compute pipeline has no draw state".into());
    }
    let (mut blend, mut sample_mask, mut rasterizer, mut depth_stencil) = (None, None, None, None);
    let (mut topology, mut depth_format) = (None, NO_DEPTH_FORMAT);
    for subobject in &pipeline.subobjects {
        match subobject {
            Subobject::Blend(b) => blend = Some(carried_blend(b)?),
            Subobject::SampleMask(mask) => sample_mask = Some(*mask),
            Subobject::Rasterizer(r) => rasterizer = Some(carried_rasterizer(r)?),
            Subobject::DepthStencil(d) => depth_stencil = Some(carried_depth_stencil(d)?),
            Subobject::Shader {
                stage: stage @ (Stage::Hull | Stage::Domain | Stage::Geometry),
                code: Some(_),
            } => return Err(format!("{stage:?} code, which the draw entries do not run")),
            Subobject::StreamOutput(output) if output.declaration_count != 0 => {
                return Err("stream output".into())
            }
            Subobject::ViewInstancing { count, .. } if *count != 0 => {
                return Err(format!("{count} view instances"))
            }
            Subobject::Flags(flags) if *flags != 0 => {
                return Err(format!("pipeline flags {flags:#x}"))
            }
            Subobject::SampleDesc { quality, .. } if *quality != 0 => {
                return Err(format!("sample quality {quality}"))
            }
            Subobject::SampleDesc { count: 0, .. } => return Err("sample count 0".into()),
            Subobject::PrimitiveTopology(t) => {
                if !(TOPOLOGY_POINT..=TOPOLOGY_TRIANGLE).contains(t) && *t != TOPOLOGY_RECTANGLE {
                    return Err(format!("topology type {t}"));
                }
                topology = Some(*t);
            }
            Subobject::DepthStencilFormat(format) => depth_format = *format,
            Subobject::StripCutValue(value) if *value != 0 => {
                return Err(format!("strip cut value {value}"))
            }
            Subobject::Console { id, .. } => return Err(format!("console record {id:#x}")),
            _ => {}
        }
    }
    let mut carried = Carried {
        blend: blend.ok_or("no blend record")?,
        sample_mask: sample_mask.ok_or("no sample mask record")?,
        rasterizer: rasterizer.ok_or("no rasterizer record")?,
        depth_stencil: depth_stencil.ok_or("no depth-stencil record")?,
    };
    // D3D12 takes no topology record as an undefined topology, which no
    // graphics pipeline draws with.
    let topology = topology.ok_or("no topology record")?;
    carried.depth_stencil = with_depth_format(&carried.depth_stencil, depth_format)?;
    if topology == TOPOLOGY_RECTANGLE {
        carried = carried_rectangle(carried)?;
    }
    Ok(carried)
}

/// `state` for a rectangle list, which the host draws as triangles that
/// have a facing of their own. Under cull mode back a rectangle is taken
/// never to be a back face ([`rectangle_cull_ignored`]): it is not culled,
/// and both host faces do the front stencil operations. What else of this
/// state turns on the facing is refused: cull mode front, which some
/// hardware does apply to rectangles, and with no culling, stencil
/// operations that differ by face.
fn carried_rectangle(mut state: Carried) -> Result<Carried, String> {
    let depth_stencil = &mut state.depth_stencil;
    match state.rasterizer.cull_mode {
        CULL_FRONT => return Err(format!("rectangle with cull mode {CULL_FRONT}")),
        CULL_BACK => {
            state.rasterizer.cull_mode = CULL_NONE;
            depth_stencil.back = depth_stencil.front;
        }
        _ if depth_stencil.stencil && depth_stencil.front != depth_stencil.back => {
            return Err("rectangle with stencil operations that differ by face".into());
        }
        _ => {}
    }
    Ok(state)
}

/// The rasteriser record of a rectangle-list `pipeline` that asks to cull
/// back faces, which [`carried`] leaves out: a rectangle list is taken not
/// to be culled by facing (docs/shader-draw-form.md §3, "Rectangle lists").
/// That is inferred from public drivers, not seen on the console, so its
/// made draws are counted (`Hatch::RectangleCullAssumed`). `None` for
/// every other pipeline.
pub fn rectangle_cull_ignored(pipeline: &Pipeline<'_>) -> Option<Rasterizer> {
    let mut rectangles = false;
    let mut culling = None;
    for subobject in &pipeline.subobjects {
        match subobject {
            Subobject::PrimitiveTopology(t) => rectangles = *t == TOPOLOGY_RECTANGLE,
            Subobject::Rasterizer(r) => culling = (r.cull_mode == CULL_BACK).then_some(*r),
            _ => {}
        }
    }
    culling.filter(|_| rectangles)
}

/// Whether `pipeline` tests depth or stencil but names no depth format:
/// [`carried`] gives it no test, which is what the console does with no
/// depth target bound; a draw with one bound is the replay's to refuse.
pub fn depth_unnamed(pipeline: &Pipeline<'_>) -> bool {
    let mut format = NO_DEPTH_FORMAT;
    let mut tested = false;
    for subobject in &pipeline.subobjects {
        match subobject {
            Subobject::DepthStencilFormat(f) => format = *f,
            Subobject::DepthStencil(d) => tested = tests(d),
            _ => {}
        }
    }
    tested && format == NO_DEPTH_FORMAT
}

/// Whether `d` tests depth, stencil or depth bounds.
fn tests(d: &DepthStencil) -> bool {
    d.depth || d.stencil || d.depth_bounds_test
}

/// Whether a test of `d` may reject a pixel: whether it runs before or after
/// the pixel's shader then decides what a store of that shader leaves
/// (docs/shader-draw-form.md §12.4 step 124).
pub fn may_reject(d: &DepthStencil) -> bool {
    let faces = [d.front.function, d.back.function];
    d.depth && d.depth_function != COMPARISON_ALWAYS
        || d.stencil && faces != [COMPARISON_ALWAYS; 2]
        || d.depth_bounds_test
}

/// `depth_stencil` testing a depth target of the DXGI `format`, a depth
/// format or none. With none it tests nothing ([`depth_unnamed`]).
fn with_depth_format(depth_stencil: &DepthStencil, format: u32) -> Result<DepthStencil, String> {
    if format == NO_DEPTH_FORMAT {
        return Ok(DepthStencil {
            depth: false,
            stencil: false,
            depth_bounds_test: false,
            ..*depth_stencil
        });
    }
    if !DEPTH_FORMATS.contains(&format) {
        return Err(format!("depth format {format}, not a depth format"));
    }
    Ok(*depth_stencil)
}

/// `blend`, every target checked, even those past the render target
/// count. Without independent blending D3D12 draws every target with the
/// first one's state, so the others are given that state.
fn carried_blend(blend: &Blend) -> Result<Blend, String> {
    let mut carried = *blend;
    for (i, target) in blend.targets.iter().enumerate() {
        carried.targets[i] = if i == 0 || blend.independent {
            carried_target(target, i == 0).map_err(|e| format!("blend target {i}: {e}"))?
        } else {
            carried.targets[0]
        };
    }
    Ok(carried)
}

/// `target`'s blend state, whose factors may read the second source when
/// it is the first target (`first`).
fn carried_target(target: &TargetBlend, first: bool) -> Result<TargetBlend, String> {
    if target.logic_op_enable {
        return Err(format!("logic op {}", target.logic_op));
    }
    if target.write_mask > WRITE_ALL {
        return Err(format!("write mask {:#x}", target.write_mask));
    }
    if !target.blend {
        return Ok(TargetBlend {
            write_mask: target.write_mask,
            ..NO_BLEND
        });
    }
    let factors = [
        ("source", target.source, false),
        ("destination", target.destination, false),
        ("source alpha", target.source_alpha, true),
        ("destination alpha", target.destination_alpha, true),
    ];
    for (name, factor, alpha) in factors {
        let known = (BLEND_ZERO..=BLEND_SRC_ALPHA_SAT).contains(&factor)
            || [BLEND_BLEND_FACTOR, BLEND_INV_BLEND_FACTOR].contains(&factor)
            || first && (BLEND_SRC1_COLOR..=BLEND_INV_SRC1_ALPHA).contains(&factor);
        if !known || alpha && COLOUR_FACTORS.contains(&factor) {
            return Err(format!("{name} factor {factor}"));
        }
    }
    for (name, op) in [
        ("operation", target.operation),
        ("alpha operation", target.operation_alpha),
    ] {
        if !(BLEND_OP_ADD..=BLEND_OP_MAX).contains(&op) {
            return Err(format!("{name} {op}"));
        }
    }
    Ok(TargetBlend {
        logic_op: LOGIC_OP_NOOP,
        ..*target
    })
}

/// The source factors that read the target: DEST_ALPHA, INV_DEST_ALPHA,
/// DEST_COLOR, INV_DEST_COLOR and SRC_ALPHA_SAT (min of source alpha and
/// one minus destination alpha).
const DESTINATION_FACTORS: [u32; 5] = [
    BLEND_DEST_ALPHA,
    BLEND_INV_DEST_ALPHA,
    BLEND_DEST_COLOR,
    BLEND_INV_DEST_COLOR,
    BLEND_SRC_ALPHA_SAT,
];
/// D3D12_BLEND_OP_MIN; MIN and MAX ignore the factors and read the target.
const BLEND_OP_MIN: u32 = 4;
/// The depth formats with no stencil plane: D32_FLOAT and D16_UNORM. A
/// draw keeps the stencil plane of any other, whatever its state.
const DEPTH_ONLY_FORMATS: [u32; 2] = [40, 55];

/// Whether a draw with the carried `state`, `targets` render targets and
/// a depth target of the DXGI `depth_format` (0 for none) writes every
/// value of each target it covers without reading the old one: no
/// blending that reads the target, a full write mask, no alpha to
/// coverage or sample mask that keeps samples, and, with a depth target,
/// a depth-only format written ALWAYS with stencil off. Coverage itself is
/// the caller's to prove (first-draw PR K item 5).
pub fn overwrites_all(state: &Carried, targets: usize, depth_format: u32) -> bool {
    let colour = !state.blend.alpha_to_coverage
        && state.sample_mask == SAMPLE_MASK_ALL
        && state
            .blend
            .targets
            .iter()
            .take(targets)
            .all(overwrites_target);
    colour && overwrites_depth(&state.depth_stencil, depth_format)
}

/// Whether a target drawn with `target` keeps nothing of its old values.
fn overwrites_target(target: &TargetBlend) -> bool {
    let reads = |source: u32, destination: u32, operation: u32| {
        destination != BLEND_ZERO
            || DESTINATION_FACTORS.contains(&source)
            || operation >= BLEND_OP_MIN
    };
    let blend_reads = target.blend
        && (reads(target.source, target.destination, target.operation)
            || reads(
                target.source_alpha,
                target.destination_alpha,
                target.operation_alpha,
            ));
    target.write_mask == WRITE_ALL && !target.logic_op_enable && !blend_reads
}

/// Whether a depth target of `format` drawn with `d` keeps nothing of its
/// old values; true with no depth target.
fn overwrites_depth(d: &DepthStencil, format: u32) -> bool {
    format == NO_DEPTH_FORMAT
        || DEPTH_ONLY_FORMATS.contains(&format)
            && d.depth
            && d.depth_function == COMPARISON_ALWAYS
            && d.depth_write_mask == DEPTH_WRITE_ALL
            && !d.stencil
}

fn carried_rasterizer(r: &Rasterizer) -> Result<Rasterizer, String> {
    if !(FILL_WIREFRAME..=FILL_SOLID).contains(&r.fill_mode) {
        return Err(format!("fill mode {}", r.fill_mode));
    }
    if !(CULL_NONE..=CULL_BACK).contains(&r.cull_mode) {
        return Err(format!("cull mode {}", r.cull_mode));
    }
    if r.forced_sample_count != 0 {
        return Err(format!("forced sample count {}", r.forced_sample_count));
    }
    // Carried as it is: a host without conservative rasterization makes
    // no pipeline, and its draws are refused as not made.
    if r.conservative > CONSERVATIVE_ON {
        return Err(format!("conservative rasterization {}", r.conservative));
    }
    for (name, bits) in [
        ("depth bias clamp", r.depth_bias_clamp),
        ("slope-scaled depth bias", r.slope_scaled_depth_bias),
    ] {
        if !f32::from_bits(bits).is_finite() {
            return Err(format!("{name} {bits:#x}, not a finite float"));
        }
    }
    Ok(*r)
}

fn carried_depth_stencil(d: &DepthStencil) -> Result<DepthStencil, String> {
    let comparison = |function| (COMPARISON_NEVER..=COMPARISON_ALWAYS).contains(&function);
    let mut carried = *d;
    if d.depth {
        if !(DEPTH_WRITE_ZERO..=DEPTH_WRITE_ALL).contains(&d.depth_write_mask) {
            return Err(format!("depth write mask {}", d.depth_write_mask));
        }
        if !comparison(d.depth_function) {
            return Err(format!("depth function {}", d.depth_function));
        }
    } else {
        carried.depth_write_mask = DEPTH_WRITE_ZERO;
        carried.depth_function = COMPARISON_LESS;
    }
    if d.stencil {
        for (face, ops) in [("front", d.front), ("back", d.back)] {
            let operations = [ops.fail, ops.depth_fail, ops.pass];
            if let Some(op) = operations
                .into_iter()
                .find(|op| !(STENCIL_KEEP..=STENCIL_DECR).contains(op))
            {
                return Err(format!("{face} stencil op {op}"));
            }
            if !comparison(ops.function) {
                return Err(format!("{face} stencil function {}", ops.function));
            }
        }
    } else {
        carried.stencil_read_mask = STENCIL_MASK_ALL;
        carried.stencil_write_mask = STENCIL_MASK_ALL;
        carried.front = NO_STENCIL;
        carried.back = NO_STENCIL;
    }
    Ok(carried)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Blob;

    const BLEND_SRC_ALPHA: u32 = 5;
    const BLEND_INV_SRC_ALPHA: u32 = 6;
    const STENCIL_REPLACE: u32 = 3;
    const COMPARISON_LESS_EQUAL: u32 = 4;

    const CODE: Option<Blob> = Some(Blob {
        address: 0x1000,
        len: 0x10,
    });

    /// A target blending source over destination by source alpha.
    const OVER: TargetBlend = TargetBlend {
        blend: true,
        source: BLEND_SRC_ALPHA,
        destination: BLEND_INV_SRC_ALPHA,
        ..NO_BLEND
    };

    fn rasterizer() -> Rasterizer {
        Rasterizer {
            fill_mode: FILL_SOLID,
            cull_mode: CULL_BACK,
            front_counter_clockwise: true,
            depth_bias: -2,
            depth_bias_clamp: 0.25f32.to_bits(),
            slope_scaled_depth_bias: 1.5f32.to_bits(),
            depth_clip: true,
            multisample: false,
            antialiased_line: false,
            forced_sample_count: 0,
            conservative: CONSERVATIVE_OFF,
        }
    }

    fn depth_stencil() -> DepthStencil {
        let ops = StencilOps {
            pass: STENCIL_REPLACE,
            ..NO_STENCIL
        };
        DepthStencil {
            depth: true,
            depth_write_mask: DEPTH_WRITE_ALL,
            depth_function: COMPARISON_LESS_EQUAL,
            stencil: true,
            stencil_read_mask: 0x0f,
            stencil_write_mask: 0xf0,
            front: ops,
            back: ops,
            depth_bounds_test: false,
        }
    }

    fn blend() -> Blend {
        let mut targets = [NO_BLEND; 8];
        targets[1] = OVER;
        Blend {
            alpha_to_coverage: true,
            independent: true,
            targets,
        }
    }

    /// A graphics pipeline with every state record, and `extra` after them.
    fn pipeline(extra: Vec<Subobject<'static>>) -> Pipeline<'static> {
        let mut subobjects = vec![
            Subobject::Shader {
                stage: Stage::Vertex,
                code: CODE,
            },
            Subobject::Shader {
                stage: Stage::Pixel,
                code: CODE,
            },
            Subobject::Blend(Box::new(blend())),
            Subobject::SampleMask(u32::MAX),
            Subobject::Rasterizer(rasterizer()),
            Subobject::DepthStencil(depth_stencil()),
            Subobject::PrimitiveTopology(TOPOLOGY_TRIANGLE),
            Subobject::DepthStencilFormat(DEPTH_FORMATS[0]),
        ];
        subobjects.extend(extra);
        Pipeline {
            kind: Kind::Graphics,
            subobjects,
        }
    }

    /// The refusal of a pipeline with `extra` after its state records.
    fn refusal(extra: Subobject<'static>) -> String {
        carried(&pipeline(vec![extra])).unwrap_err()
    }

    #[test]
    fn every_state_record_is_carried_as_it_is() {
        let state = carried(&pipeline(vec![
            Subobject::SampleDesc {
                count: 1,
                quality: 0,
            },
            Subobject::InputLayout {
                elements: 0,
                count: 0,
            },
        ]))
        .unwrap();
        assert_eq!(
            state,
            Carried {
                blend: blend(),
                sample_mask: u32::MAX,
                rasterizer: rasterizer(),
                depth_stencil: depth_stencil(),
            }
        );
        assert_eq!(f32::from_bits(state.rasterizer.depth_bias_clamp), 0.25);
    }

    #[test]
    fn each_missing_state_record_is_named() {
        for (index, name) in [
            (2, "no blend record"),
            (3, "no sample mask record"),
            (4, "no rasterizer record"),
            (5, "no depth-stencil record"),
        ] {
            let mut without = pipeline(Vec::new());
            without.subobjects.remove(index);
            assert_eq!(carried(&without), Err(name.to_string()));
        }
        let compute = Pipeline {
            kind: Kind::Compute,
            subobjects: Vec::new(),
        };
        assert_eq!(
            carried(&compute),
            Err("a compute pipeline has no draw state".to_string())
        );
        let mut untopological = pipeline(Vec::new());
        untopological
            .subobjects
            .retain(|s| !matches!(s, Subobject::PrimitiveTopology(_)));
        assert_eq!(
            carried(&untopological),
            Err("no topology record".to_string())
        );
    }

    #[test]
    fn records_the_draw_entries_cannot_draw_with_are_refused() {
        for stage in [Stage::Hull, Stage::Domain, Stage::Geometry] {
            let code = Subobject::Shader { stage, code: CODE };
            assert_eq!(
                refusal(code),
                format!("{stage:?} code, which the draw entries do not run")
            );
            // A stage left empty is no code.
            let empty = Subobject::Shader { stage, code: None };
            assert!(carried(&pipeline(vec![empty])).is_ok());
        }
        let output = |declaration_count| {
            Subobject::StreamOutput(crate::StreamOutput {
                declarations: 0,
                declaration_count,
                strides: 0,
                stride_count: 0,
                rasterized_stream: 0,
            })
        };
        assert_eq!(refusal(output(1)), "stream output");
        assert!(carried(&pipeline(vec![output(0)])).is_ok());
        let views = |count| Subobject::ViewInstancing {
            count,
            locations: 0,
            flags: 0,
        };
        assert_eq!(refusal(views(2)), "2 view instances");
        assert!(carried(&pipeline(vec![views(0)])).is_ok());
        assert_eq!(refusal(Subobject::Flags(1)), "pipeline flags 0x1");
        assert!(carried(&pipeline(vec![Subobject::Flags(0)])).is_ok());
        let samples = Subobject::SampleDesc {
            count: 4,
            quality: 1,
        };
        assert_eq!(refusal(samples), "sample quality 1");
        let samples = Subobject::SampleDesc {
            count: 0,
            quality: 0,
        };
        assert_eq!(refusal(samples), "sample count 0");
        assert_eq!(refusal(Subobject::PrimitiveTopology(4)), "topology type 4");
        assert_eq!(refusal(Subobject::PrimitiveTopology(0)), "topology type 0");
        assert!(carried(&pipeline(vec![Subobject::PrimitiveTopology(
            TOPOLOGY_POINT
        )]))
        .is_ok());
        assert_eq!(host_topology(TOPOLOGY_POINT), TOPOLOGY_POINT);
        assert_eq!(host_topology(TOPOLOGY_RECTANGLE), TOPOLOGY_TRIANGLE);
        assert_eq!(refusal(Subobject::StripCutValue(1)), "strip cut value 1");
        assert!(carried(&pipeline(vec![Subobject::StripCutValue(0)])).is_ok());
        let console = Subobject::Console {
            id: 0x30,
            payload: &[],
        };
        assert_eq!(refusal(console), "console record 0x30");
    }

    #[test]
    fn a_depth_format_is_a_depth_format_and_none_tests_nothing() {
        for format in DEPTH_FORMATS {
            let named = Subobject::DepthStencilFormat(format);
            assert!(carried(&pipeline(vec![named])).is_ok(), "{format}");
        }
        // DXGI's R32_FLOAT, a colour format.
        const COLOUR_FORMAT: u32 = 41;
        assert_eq!(
            refusal(Subobject::DepthStencilFormat(COLOUR_FORMAT)),
            "depth format 41, not a depth format"
        );
        let none = Subobject::DepthStencilFormat(NO_DEPTH_FORMAT);
        assert!(depth_unnamed(&pipeline(vec![none.clone()])));
        assert!(!depth_unnamed(&pipeline(vec![
            Subobject::DepthStencilFormat(DEPTH_FORMATS[0])
        ])));
        let tests = [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ];
        for (depth, stencil, depth_bounds_test) in tests {
            let mut tested = pipeline(vec![none.clone()]);
            for s in &mut tested.subobjects {
                if let Subobject::DepthStencil(d) = s {
                    *d = DepthStencil {
                        depth,
                        stencil,
                        depth_bounds_test,
                        ..*d
                    };
                }
            }
            assert!(depth_unnamed(&tested));
            let untested = carried(&tested).unwrap().depth_stencil;
            assert!(!super::tests(&untested));
        }
        // No test needs no depth target.
        let mut untested = pipeline(vec![none]);
        for s in &mut untested.subobjects {
            if let Subobject::DepthStencil(d) = s {
                (d.depth, d.stencil) = (false, false);
            }
        }
        assert!(carried(&untested).is_ok());
    }

    /// The refusal of the blend state with target 1 changed by `change`.
    /// The first target may blend with the pixel's second colour; others
    /// may not, nor may an alpha factor read its colour.
    #[test]
    fn second_source_factors_are_carried_on_the_first_target_only() {
        let mut blend = blend();
        blend.targets[0] = OVER;
        assert!(!dual_source(&blend));
        blend.targets[0].destination = BLEND_INV_SRC1_COLOR;
        blend.targets[0].source_alpha = BLEND_INV_SRC1_ALPHA;
        assert_eq!(carried_blend(&blend), Ok(blend));
        assert!(dual_source(&blend));
        let mut alpha = blend;
        alpha.targets[0].destination_alpha = BLEND_SRC1_COLOR;
        assert_eq!(
            carried_blend(&alpha),
            Err("blend target 0: destination alpha factor 16".into())
        );
        let mut off = blend;
        off.targets[0].blend = false;
        assert!(!dual_source(&off));
    }

    fn blend_refusal(change: impl FnOnce(&mut TargetBlend)) -> Result<Blend, String> {
        let mut blend = blend();
        change(&mut blend.targets[1]);
        carried_blend(&blend)
    }

    #[test]
    fn each_blend_value_the_host_has_no_meaning_for_is_refused() {
        let refused = |change: fn(&mut TargetBlend), why: &str| {
            assert_eq!(blend_refusal(change), Err(format!("blend target 1: {why}")));
        };
        refused(|t| t.logic_op_enable = true, "logic op 4");
        refused(|t| t.write_mask = 0x10, "write mask 0x10");
        refused(|t| t.source = 12, "source factor 12");
        refused(|t| t.destination = 0, "destination factor 0");
        // The dual-source factors: the pixel entry writes no second colour.
        refused(|t| t.source = 16, "source factor 16");
        refused(|t| t.destination_alpha = 21, "destination alpha factor 21");
        refused(
            |t| t.source_alpha = BLEND_SRC_COLOR,
            "source alpha factor 3",
        );
        refused(|t| t.operation = 6, "operation 6");
        refused(|t| t.operation_alpha = 0, "alpha operation 0");
        // The ends of each range are values.
        for factor in [
            BLEND_ZERO,
            BLEND_SRC_ALPHA_SAT,
            BLEND_BLEND_FACTOR,
            BLEND_INV_BLEND_FACTOR,
        ] {
            assert!(blend_refusal(|t| t.source = factor).is_ok(), "{factor}");
        }
        assert!(blend_refusal(|t| t.source_alpha = BLEND_SRC_ALPHA_SAT).is_ok());
        assert!(blend_refusal(|t| t.operation = BLEND_OP_MAX).is_ok());
    }

    #[test]
    fn blend_fields_with_no_effect_take_the_defaults() {
        // A target that does not blend: its factors are not read.
        let off = blend_refusal(|t| {
            *t = TargetBlend {
                blend: false,
                source: 0,
                logic_op: 0,
                write_mask: 0x3,
                ..OVER
            }
        });
        let off = off.unwrap().targets[1];
        assert_eq!(
            off,
            TargetBlend {
                write_mask: 0x3,
                ..NO_BLEND
            }
        );
        // A blending target's logic op is not read either.
        let over = blend_refusal(|t| t.logic_op = 0).unwrap().targets[1];
        assert_eq!(over, OVER);
        // Without independent blending every target draws as the first.
        let mut shared = blend();
        shared.independent = false;
        shared.targets[0] = OVER;
        shared.targets[2].source = 0;
        assert_eq!(carried_blend(&shared).unwrap().targets, [OVER; 8]);
        shared.targets[0].source = 0;
        assert_eq!(
            carried_blend(&shared),
            Err("blend target 0: source factor 0".to_string())
        );
    }

    #[test]
    fn each_rasterizer_value_the_host_has_no_meaning_for_is_refused() {
        let refused = |change: fn(&mut Rasterizer)| {
            let mut r = rasterizer();
            change(&mut r);
            carried_rasterizer(&r).unwrap_err()
        };
        assert_eq!(refused(|r| r.fill_mode = 1), "fill mode 1");
        assert_eq!(refused(|r| r.fill_mode = 4), "fill mode 4");
        assert_eq!(refused(|r| r.cull_mode = 0), "cull mode 0");
        assert_eq!(refused(|r| r.cull_mode = 4), "cull mode 4");
        assert_eq!(
            refused(|r| r.forced_sample_count = 4),
            "forced sample count 4"
        );
        assert_eq!(
            refused(|r| r.conservative = 2),
            "conservative rasterization 2"
        );
        assert_eq!(
            refused(|r| r.depth_bias_clamp = f32::NAN.to_bits()),
            "depth bias clamp 0x7fc00000, not a finite float"
        );
        assert_eq!(
            refused(|r| r.slope_scaled_depth_bias = f32::INFINITY.to_bits()),
            "slope-scaled depth bias 0x7f800000, not a finite float"
        );
        let wire = Rasterizer {
            fill_mode: FILL_WIREFRAME,
            cull_mode: CULL_NONE,
            ..rasterizer()
        };
        assert_eq!(carried_rasterizer(&wire), Ok(wire));
    }

    #[test]
    fn each_depth_stencil_value_the_host_has_no_meaning_for_is_refused() {
        let refused = |change: fn(&mut DepthStencil)| {
            let mut d = depth_stencil();
            change(&mut d);
            carried_depth_stencil(&d).unwrap_err()
        };
        assert_eq!(refused(|d| d.depth_write_mask = 2), "depth write mask 2");
        assert_eq!(refused(|d| d.depth_function = 0), "depth function 0");
        assert_eq!(refused(|d| d.depth_function = 9), "depth function 9");
        assert_eq!(refused(|d| d.front.fail = 0), "front stencil op 0");
        assert_eq!(refused(|d| d.back.pass = 9), "back stencil op 9");
        assert_eq!(refused(|d| d.back.depth_fail = 9), "back stencil op 9");
        assert_eq!(
            refused(|d| d.front.function = 9),
            "front stencil function 9"
        );
        assert_eq!(refused(|d| d.back.function = 0), "back stencil function 0");
    }

    #[test]
    fn depth_stencil_fields_with_no_effect_take_the_defaults() {
        let off = DepthStencil {
            depth: false,
            depth_write_mask: 7,
            depth_function: 0,
            stencil: false,
            front: StencilOps {
                fail: 0,
                depth_fail: 0,
                pass: 0,
                function: 0,
            },
            ..depth_stencil()
        };
        assert_eq!(
            carried_depth_stencil(&off),
            Ok(DepthStencil {
                depth: false,
                depth_write_mask: DEPTH_WRITE_ZERO,
                depth_function: COMPARISON_LESS,
                stencil: false,
                stencil_read_mask: STENCIL_MASK_ALL,
                stencil_write_mask: STENCIL_MASK_ALL,
                front: NO_STENCIL,
                back: NO_STENCIL,
                depth_bounds_test: false,
            })
        );
    }

    /// A rectangle-list pipeline (topology type 19) with the rasteriser
    /// state `r`, its topology record replacing the triangle's.
    fn rectangles(r: Rasterizer) -> Pipeline<'static> {
        let mut rectangles = pipeline(Vec::new());
        for subobject in &mut rectangles.subobjects {
            match subobject {
                Subobject::PrimitiveTopology(t) => *t = TOPOLOGY_RECTANGLE,
                Subobject::Rasterizer(old) => *old = r,
                _ => {}
            }
        }
        rectangles
    }

    #[test]
    fn a_rectangle_list_is_never_culled_by_its_back_face() {
        for front_counter_clockwise in [false, true] {
            for cull_mode in [CULL_NONE, CULL_BACK] {
                let asked = Rasterizer {
                    cull_mode,
                    front_counter_clockwise,
                    ..rasterizer()
                };
                let state = carried(&rectangles(asked)).unwrap();
                let unculled = Rasterizer {
                    cull_mode: CULL_NONE,
                    ..asked
                };
                assert_eq!(state.rasterizer, unculled);
            }
        }
        // Cull mode front, and a value that is no cull mode, are refused.
        for (cull_mode, refusal) in [
            (CULL_FRONT, "rectangle with cull mode 2"),
            (0, "cull mode 0"),
        ] {
            let refused = Rasterizer {
                cull_mode,
                ..rasterizer()
            };
            assert_eq!(carried(&rectangles(refused)), Err(refusal.to_string()));
        }
        let conservative = Rasterizer {
            conservative: CONSERVATIVE_ON,
            ..rasterizer()
        };
        assert!(carried(&rectangles(conservative)).is_ok());
    }

    #[test]
    fn a_rectangle_list_s_stencil_is_its_front_face_s_or_the_same_on_both() {
        let stencil = |stencil, pass| DepthStencil {
            stencil,
            back: StencilOps { pass, ..NO_STENCIL },
            ..depth_stencil()
        };
        // The last record of a kind is the one carried.
        let with = |mut pipeline: Pipeline<'static>, asked| {
            pipeline.subobjects.push(Subobject::DepthStencil(asked));
            carried(&pipeline).map(|state| state.depth_stencil)
        };
        let rectangle = |cull_mode| {
            rectangles(Rasterizer {
                cull_mode,
                ..rasterizer()
            })
        };
        // Front replaces, back keeps.
        let differs = stencil(true, STENCIL_KEEP);
        let same = stencil(true, STENCIL_REPLACE);
        // Culling back faces, it is a front face: the host's two both do
        // the front operations.
        assert_eq!(with(rectangle(CULL_BACK), differs), Ok(same));
        assert_eq!(with(rectangle(CULL_BACK), same), Ok(same));
        // With no culling, which face it is matters when they differ.
        assert_eq!(
            with(rectangle(CULL_NONE), differs),
            Err("rectangle with stencil operations that differ by face".to_string())
        );
        assert_eq!(with(rectangle(CULL_NONE), same), Ok(same));
        assert!(with(rectangle(CULL_NONE), stencil(false, STENCIL_KEEP)).is_ok());
        // With no depth format named, nothing tests stencil.
        let mut unnamed = rectangle(CULL_NONE);
        let named = Subobject::DepthStencilFormat(DEPTH_FORMATS[0]);
        unnamed.subobjects.retain(|s| *s != named);
        assert!(with(unnamed, differs).is_ok());
        // A triangle list, which has a facing, is carried as it is.
        assert_eq!(with(pipeline(Vec::new()), differs), Ok(differs));
    }

    #[test]
    fn only_a_rectangle_list_that_asks_for_culling_has_it_ignored() {
        let asking = |cull_mode| Rasterizer {
            cull_mode,
            front_counter_clockwise: true,
            ..rasterizer()
        };
        let back = asking(CULL_BACK);
        assert_eq!(rectangle_cull_ignored(&rectangles(back)), Some(back));
        // Cull mode front is refused, so nothing is drawn without it.
        for cull_mode in [CULL_NONE, CULL_FRONT] {
            let asked = asking(cull_mode);
            assert_eq!(rectangle_cull_ignored(&rectangles(asked)), None);
        }
        // The test pipeline draws triangles and culls back faces.
        assert_eq!(rectangle_cull_ignored(&pipeline(Vec::new())), None);
    }

    /// A depth target written ALWAYS, all of it, with stencil off.
    fn depth_written() -> Carried {
        let mut state = OPAQUE;
        let d = &mut state.depth_stencil;
        d.depth = true;
        d.depth_function = COMPARISON_ALWAYS;
        d.depth_write_mask = DEPTH_WRITE_ALL;
        state
    }

    /// D3D12_BLEND_OP_SUBTRACT, which reads only the factors.
    const BLEND_OP_SUBTRACT: u32 = 2;
    /// DXGI_FORMAT_D32_FLOAT, a depth format with no stencil plane.
    const DEPTH_ONLY: u32 = DEPTH_ONLY_FORMATS[0];

    #[test]
    fn opaque_overwrites_all_and_each_read_of_the_old_values_does_not() {
        assert!(overwrites_all(&OPAQUE, 1, NO_DEPTH_FORMAT));
        assert!(overwrites_all(&depth_written(), 1, DEPTH_ONLY));
        // A blend that reads only the source keeps nothing.
        let mut source_only = OPAQUE;
        source_only.blend.targets[0] = TargetBlend {
            blend: true,
            source: BLEND_SRC_ALPHA,
            destination: BLEND_ZERO,
            operation: BLEND_OP_SUBTRACT,
            ..NO_BLEND
        };
        assert!(overwrites_all(&source_only, 1, NO_DEPTH_FORMAT));

        let target = |change: fn(&mut TargetBlend)| {
            let mut state = OPAQUE;
            state.blend.targets[0] = TargetBlend {
                blend: true,
                ..NO_BLEND
            };
            change(&mut state.blend.targets[0]);
            state
        };
        let reads: [(&str, Carried); 11] = [
            ("over", target(|t| *t = OVER)),
            (
                "a destination factor",
                target(|t| t.destination = BLEND_ONE),
            ),
            (
                "a destination alpha factor",
                target(|t| t.destination_alpha = BLEND_ONE),
            ),
            (
                "a DEST source factor",
                target(|t| t.source = BLEND_DEST_COLOR),
            ),
            (
                "an INV_DEST alpha source factor",
                target(|t| t.source_alpha = BLEND_INV_DEST_ALPHA),
            ),
            ("SRC_ALPHA_SAT", target(|t| t.source = BLEND_SRC_ALPHA_SAT)),
            ("MIN", target(|t| t.operation = BLEND_OP_MIN)),
            ("MAX", target(|t| t.operation_alpha = BLEND_OP_MAX)),
            ("a partial write mask", {
                let mut s = OPAQUE;
                s.blend.targets[0].write_mask = WRITE_ALL >> 1;
                s
            }),
            ("a logic op", {
                let mut s = OPAQUE;
                s.blend.targets[0].logic_op_enable = true;
                s
            }),
            ("alpha to coverage", {
                let mut s = OPAQUE;
                s.blend.alpha_to_coverage = true;
                s
            }),
        ];
        for (what, state) in reads {
            assert!(!overwrites_all(&state, 1, NO_DEPTH_FORMAT), "{what}");
        }
        let mut masked = OPAQUE;
        masked.sample_mask = 0;
        assert!(
            !overwrites_all(&masked, 1, NO_DEPTH_FORMAT),
            "a sample mask"
        );
    }

    #[test]
    fn a_test_may_reject_when_it_is_on_and_not_always() {
        let of = |change: fn(&mut DepthStencil)| {
            let mut d = OPAQUE.depth_stencil;
            change(&mut d);
            may_reject(&d)
        };
        // OPAQUE's depth function is LESS, with the test off.
        assert!(!of(|_| ()));
        assert!(of(|d| d.depth = true));
        assert!(!of(|d| {
            (d.depth, d.depth_function) = (true, COMPARISON_ALWAYS);
        }));
        assert!(!of(|d| d.stencil = true), "ALWAYS on both faces");
        assert!(!of(|d| d.back.function = COMPARISON_LESS), "off");
        assert!(of(|d| {
            (d.stencil, d.front.function) = (true, COMPARISON_LESS);
        }));
        assert!(of(|d| {
            (d.stencil, d.back.function) = (true, COMPARISON_LESS);
        }));
        assert!(of(|d| d.depth_bounds_test = true));
    }

    #[test]
    fn a_depth_target_is_overwritten_only_written_always_with_no_stencil() {
        let depth = |change: fn(&mut DepthStencil)| {
            let mut state = depth_written();
            change(&mut state.depth_stencil);
            state
        };
        let kept: [(&str, Carried); 4] = [
            (
                "a test other than ALWAYS",
                depth(|d| d.depth_function = COMPARISON_LESS),
            ),
            (
                "depth write ZERO",
                depth(|d| d.depth_write_mask = DEPTH_WRITE_ZERO),
            ),
            ("depth off", depth(|d| d.depth = false)),
            ("stencil on", depth(|d| d.stencil = true)),
        ];
        for (what, state) in kept {
            assert!(!overwrites_all(&state, 1, DEPTH_ONLY), "{what}");
        }
        // A stencil plane keeps its old values with stencil off.
        assert!(!overwrites_all(&depth_written(), 1, DEPTH_FORMATS[0]));
        assert!(
            !overwrites_all(&OPAQUE, 1, DEPTH_ONLY),
            "depth off keeps it"
        );
    }

    #[test]
    fn an_unbound_targets_state_is_ignored() {
        let mut state = OPAQUE;
        state.blend.targets[1] = OVER;
        assert!(overwrites_all(&state, 1, NO_DEPTH_FORMAT));
        assert!(!overwrites_all(&state, 2, NO_DEPTH_FORMAT));
    }

    /// The D3D12 values named here against the host's header, checked while
    /// compiling for Windows.
    #[cfg(windows)]
    const _: () = {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let pairs = [
            (BLEND_ZERO, D3D12_BLEND_ZERO.0),
            (BLEND_ONE, D3D12_BLEND_ONE.0),
            (BLEND_SRC_COLOR, D3D12_BLEND_SRC_COLOR.0),
            (BLEND_INV_SRC_COLOR, D3D12_BLEND_INV_SRC_COLOR.0),
            (BLEND_SRC_ALPHA, D3D12_BLEND_SRC_ALPHA.0),
            (BLEND_INV_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA.0),
            (BLEND_DEST_ALPHA, D3D12_BLEND_DEST_ALPHA.0),
            (BLEND_INV_DEST_ALPHA, D3D12_BLEND_INV_DEST_ALPHA.0),
            (BLEND_DEST_COLOR, D3D12_BLEND_DEST_COLOR.0),
            (BLEND_INV_DEST_COLOR, D3D12_BLEND_INV_DEST_COLOR.0),
            (BLEND_SRC_ALPHA_SAT, D3D12_BLEND_SRC_ALPHA_SAT.0),
            (BLEND_BLEND_FACTOR, D3D12_BLEND_BLEND_FACTOR.0),
            (BLEND_INV_BLEND_FACTOR, D3D12_BLEND_INV_BLEND_FACTOR.0),
            (BLEND_OP_ADD, D3D12_BLEND_OP_ADD.0),
            (BLEND_OP_MIN, D3D12_BLEND_OP_MIN.0),
            (BLEND_OP_MAX, D3D12_BLEND_OP_MAX.0),
            (LOGIC_OP_NOOP, D3D12_LOGIC_OP_NOOP.0),
            (WRITE_ALL as u32, D3D12_COLOR_WRITE_ENABLE_ALL.0),
            (FILL_WIREFRAME, D3D12_FILL_MODE_WIREFRAME.0),
            (FILL_SOLID, D3D12_FILL_MODE_SOLID.0),
            (CULL_NONE, D3D12_CULL_MODE_NONE.0),
            (CULL_FRONT, D3D12_CULL_MODE_FRONT.0),
            (CULL_BACK, D3D12_CULL_MODE_BACK.0),
            (
                CONSERVATIVE_OFF,
                D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF.0,
            ),
            (CONSERVATIVE_ON, D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON.0),
            (DEPTH_WRITE_ZERO, D3D12_DEPTH_WRITE_MASK_ZERO.0),
            (DEPTH_WRITE_ALL, D3D12_DEPTH_WRITE_MASK_ALL.0),
            (COMPARISON_NEVER, D3D12_COMPARISON_FUNC_NEVER.0),
            (COMPARISON_LESS, D3D12_COMPARISON_FUNC_LESS.0),
            (COMPARISON_LESS_EQUAL, D3D12_COMPARISON_FUNC_LESS_EQUAL.0),
            (COMPARISON_ALWAYS, D3D12_COMPARISON_FUNC_ALWAYS.0),
            (STENCIL_KEEP, D3D12_STENCIL_OP_KEEP.0),
            (STENCIL_REPLACE, D3D12_STENCIL_OP_REPLACE.0),
            (STENCIL_DECR, D3D12_STENCIL_OP_DECR.0),
            (
                STENCIL_MASK_ALL as u32,
                D3D12_DEFAULT_STENCIL_READ_MASK as i32,
            ),
            (
                STENCIL_MASK_ALL as u32,
                D3D12_DEFAULT_STENCIL_WRITE_MASK as i32,
            ),
            (TOPOLOGY_POINT, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT.0),
            (TOPOLOGY_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE.0),
            (TOPOLOGY_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0),
            (SAMPLE_MASK_ALL, D3D12_DEFAULT_SAMPLE_MASK as i32),
            (DEPTH_FORMATS[0], DXGI_FORMAT_D32_FLOAT_S8X24_UINT.0),
            (DEPTH_FORMATS[1], DXGI_FORMAT_D32_FLOAT.0),
            (DEPTH_FORMATS[2], DXGI_FORMAT_D24_UNORM_S8_UINT.0),
            (DEPTH_FORMATS[3], DXGI_FORMAT_D16_UNORM.0),
            (DEPTH_ONLY_FORMATS[0], DXGI_FORMAT_D32_FLOAT.0),
            (DEPTH_ONLY_FORMATS[1], DXGI_FORMAT_D16_UNORM.0),
        ];
        let mut i = 0;
        while i < pairs.len() {
            assert!(pairs[i].0 as i32 == pairs[i].1);
            i += 1;
        }
    };
}
