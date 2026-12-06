//! Streams generated here, record by record, the way a title's compiler lays
//! them out: `Element` is the stream's record, and `rustc` works out every
//! offset and size from `repr(C)` mirrors of the D3D12 structures. On
//! Windows the mirrors are checked against the host's own structures.

use super::*;
#[cfg(windows)]
use std::mem::align_of;
use std::mem::{offset_of, size_of};
#[cfg(windows)]
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::DXGI_SAMPLE_DESC};

/// What the generated records hold wherever no field is: a title's padding
/// is whatever was in memory.
const PADDING: u8 = 0xcd;

/// A `repr(C)` mirror of a D3D12 structure, with the structure's own field
/// names, checked against the host's structure field by field.
macro_rules! mirror {
    ($name:ident = $host:ident { $($field:ident: $kind:ty),* $(,)? }) => {
        #[repr(C)]
        #[allow(non_snake_case, dead_code)]
        struct $name { $($field: $kind),* }

        // Checked while compiling for Windows, so a wrong mirror is a
        // build error there.
        #[cfg(windows)]
        const _: () = {
            assert!(size_of::<$name>() == size_of::<$host>());
            assert!(align_of::<$name>() == align_of::<$host>());
            $(assert!(offset_of!($name, $field) == offset_of!($host, $field));)*
        };
    };
}

mirror!(
    ShaderBytecode = D3D12_SHADER_BYTECODE {
        pShaderBytecode: u64,
        BytecodeLength: u64,
    }
);
mirror!(
    StreamOutputDesc = D3D12_STREAM_OUTPUT_DESC {
        pSODeclaration: u64,
        NumEntries: u32,
        pBufferStrides: u64,
        NumStrides: u32,
        RasterizedStream: u32,
    }
);
mirror!(
    TargetBlendDesc = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: u32,
        LogicOpEnable: u32,
        SrcBlend: u32,
        DestBlend: u32,
        BlendOp: u32,
        SrcBlendAlpha: u32,
        DestBlendAlpha: u32,
        BlendOpAlpha: u32,
        LogicOp: u32,
        RenderTargetWriteMask: u8,
    }
);
mirror!(
    BlendDesc = D3D12_BLEND_DESC {
        AlphaToCoverageEnable: u32,
        IndependentBlendEnable: u32,
        RenderTarget: [TargetBlendDesc; MAX_RENDER_TARGETS],
    }
);
mirror!(
    RasterizerDesc = D3D12_RASTERIZER_DESC {
        FillMode: u32,
        CullMode: u32,
        FrontCounterClockwise: u32,
        DepthBias: i32,
        DepthBiasClamp: f32,
        SlopeScaledDepthBias: f32,
        DepthClipEnable: u32,
        MultisampleEnable: u32,
        AntialiasedLineEnable: u32,
        ForcedSampleCount: u32,
        ConservativeRaster: u32,
    }
);
mirror!(
    StencilOpDesc = D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: u32,
        StencilDepthFailOp: u32,
        StencilPassOp: u32,
        StencilFunc: u32,
    }
);
mirror!(
    DepthStencilDesc = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: u32,
        DepthWriteMask: u32,
        DepthFunc: u32,
        StencilEnable: u32,
        StencilReadMask: u8,
        StencilWriteMask: u8,
        FrontFace: StencilOpDesc,
        BackFace: StencilOpDesc,
    }
);
mirror!(
    DepthStencilDesc1 = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: u32,
        DepthWriteMask: u32,
        DepthFunc: u32,
        StencilEnable: u32,
        StencilReadMask: u8,
        StencilWriteMask: u8,
        FrontFace: StencilOpDesc,
        BackFace: StencilOpDesc,
        DepthBoundsTestEnable: u32,
    }
);
mirror!(
    InputLayoutDesc = D3D12_INPUT_LAYOUT_DESC {
        pInputElementDescs: u64,
        NumElements: u32,
    }
);
mirror!(
    RtFormatArray = D3D12_RT_FORMAT_ARRAY {
        RTFormats: [u32; MAX_RENDER_TARGETS],
        NumRenderTargets: u32,
    }
);
mirror!(
    SampleDesc = DXGI_SAMPLE_DESC {
        Count: u32,
        Quality: u32,
    }
);
mirror!(
    CachedPipelineState = D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: u64,
        CachedBlobSizeInBytes: u64,
    }
);
mirror!(
    ViewInstancingDesc = D3D12_VIEW_INSTANCING_DESC {
        ViewInstanceCount: u32,
        pViewInstanceLocations: u64,
        Flags: u32,
    }
);

/// A stream record: the tag, then the structure, aligned like a pointer.
#[repr(C, align(8))]
struct Element<T> {
    tag: u32,
    payload: T,
}

/// A record of type `id` being generated: all padding until fields are set.
struct Generated {
    bytes: Vec<u8>,
    /// Where the payload starts.
    payload: usize,
}

fn record<T>(id: u32) -> Generated {
    let mut bytes = vec![PADDING; size_of::<Element<T>>()];
    bytes[..TAG_SIZE].copy_from_slice(&id.to_le_bytes());
    Generated {
        bytes,
        payload: offset_of!(Element<T>, payload),
    }
}

impl Generated {
    /// Sets the field at `offset` in the payload.
    fn put<const N: usize>(mut self, offset: usize, value: [u8; N]) -> Generated {
        let at = self.payload + offset;
        self.bytes[at..at + N].copy_from_slice(&value);
        self
    }
}

/// Sets fields of a record by the structure's own field names.
macro_rules! set {
    ($record:expr, $mirror:ty { $($field:ident: $value:expr),* $(,)? }) => {
        $record$(.put(offset_of!($mirror, $field), $value.to_le_bytes()))*
    };
}

/// A record whose payload is one dword.
fn dword(id: u32, value: u32) -> Vec<u8> {
    record::<u32>(id).put(0, value.to_le_bytes()).bytes
}

fn shader(id: u32, address: u64, len: u64) -> Vec<u8> {
    set!(
        record::<ShaderBytecode>(id),
        ShaderBytecode {
            pShaderBytecode: address,
            BytecodeLength: len,
        }
    )
    .bytes
}

/// Checks what one state record decodes to.
fn assert_decodes(record: Vec<u8>, expected: Subobject<'_>) {
    // A lone state record is no pipeline, so it is parsed beside a shader.
    let stream = before_a_shader(record);
    let pipeline = parse(&stream).unwrap();
    assert_eq!(pipeline.subobjects.len(), 2, "{pipeline:?}");
    assert_eq!(pipeline.subobjects[0], expected);
}

/// `record` followed by a vertex shader, so the record's size is checked by
/// the walk finding the next tag.
fn before_a_shader(mut record: Vec<u8>) -> Vec<u8> {
    record.extend(shader(VERTEX_SHADER, 0x1000, 16));
    record
}

fn stencil_ops(base: usize, first: u32) -> [(usize, u32); 4] {
    [
        (base + offset_of!(StencilOpDesc, StencilFailOp), first),
        (
            base + offset_of!(StencilOpDesc, StencilDepthFailOp),
            first + 1,
        ),
        (base + offset_of!(StencilOpDesc, StencilPassOp), first + 2),
        (base + offset_of!(StencilOpDesc, StencilFunc), first + 3),
    ]
}

fn depth_stencil_record<T>(id: u32, front: usize, back: usize) -> Generated {
    // Both depth-stencil structures start with the same fields.
    let mut record = set!(
        record::<T>(id),
        DepthStencilDesc {
            DepthEnable: 1u32,
            DepthWriteMask: 0u32,
            DepthFunc: 4u32,
            StencilEnable: 0x100u32,
            StencilReadMask: 0x0fu8,
            StencilWriteMask: 0xf0u8,
        }
    );
    for (offset, value) in stencil_ops(front, 1)
        .into_iter()
        .chain(stencil_ops(back, 5))
    {
        record = record.put(offset, value.to_le_bytes());
    }
    record
}

fn depth_stencil(depth_bounds_test: bool) -> DepthStencil {
    DepthStencil {
        depth: true,
        depth_write_mask: 0,
        depth_function: 4,
        stencil: true,
        stencil_read_mask: 0x0f,
        stencil_write_mask: 0xf0,
        front: StencilOps {
            fail: 1,
            depth_fail: 2,
            pass: 3,
            function: 4,
        },
        back: StencilOps {
            fail: 5,
            depth_fail: 6,
            pass: 7,
            function: 8,
        },
        depth_bounds_test,
    }
}

fn older_depth_stencil() -> Vec<u8> {
    depth_stencil_record::<DepthStencilDesc>(
        DEPTH_STENCIL,
        offset_of!(DepthStencilDesc, FrontFace),
        offset_of!(DepthStencilDesc, BackFace),
    )
    .bytes
}

fn newer_depth_stencil(depth_bounds_test: u32) -> Vec<u8> {
    let record = depth_stencil_record::<DepthStencilDesc1>(
        DEPTH_STENCIL_1,
        offset_of!(DepthStencilDesc1, FrontFace),
        offset_of!(DepthStencilDesc1, BackFace),
    );
    set!(
        record,
        DepthStencilDesc1 {
            DepthBoundsTestEnable: depth_bounds_test,
        }
    )
    .bytes
}

/// A blend record whose every field differs: target `i`'s fields count up
/// from `16 * i`.
fn blend() -> (Vec<u8>, Blend) {
    let mut record = set!(
        record::<BlendDesc>(BLEND),
        BlendDesc {
            AlphaToCoverageEnable: 0u32,
            IndependentBlendEnable: 1u32,
        }
    );
    let mut targets = Vec::new();
    for i in 0..MAX_RENDER_TARGETS {
        let n = 16 * i as u32;
        let base = offset_of!(BlendDesc, RenderTarget) + i * size_of::<TargetBlendDesc>();
        let fields = [
            (offset_of!(TargetBlendDesc, BlendEnable), 1),
            (offset_of!(TargetBlendDesc, LogicOpEnable), 0),
            (offset_of!(TargetBlendDesc, SrcBlend), n + 2),
            (offset_of!(TargetBlendDesc, DestBlend), n + 3),
            (offset_of!(TargetBlendDesc, BlendOp), n + 4),
            (offset_of!(TargetBlendDesc, SrcBlendAlpha), n + 5),
            (offset_of!(TargetBlendDesc, DestBlendAlpha), n + 6),
            (offset_of!(TargetBlendDesc, BlendOpAlpha), n + 7),
            (offset_of!(TargetBlendDesc, LogicOp), n + 8),
        ];
        for (offset, value) in fields {
            record = record.put(base + offset, value.to_le_bytes());
        }
        let mask = base + offset_of!(TargetBlendDesc, RenderTargetWriteMask);
        record = record.put(mask, [i as u8 + 1]);
        targets.push(TargetBlend {
            blend: true,
            logic_op_enable: false,
            source: n + 2,
            destination: n + 3,
            operation: n + 4,
            source_alpha: n + 5,
            destination_alpha: n + 6,
            operation_alpha: n + 7,
            logic_op: n + 8,
            write_mask: i as u8 + 1,
        });
    }
    let expected = Blend {
        alpha_to_coverage: false,
        independent: true,
        targets: targets.try_into().unwrap(),
    };
    (record.bytes, expected)
}

fn rasterizer() -> Vec<u8> {
    set!(
        record::<RasterizerDesc>(RASTERIZER),
        RasterizerDesc {
            FillMode: 3u32,
            CullMode: 2u32,
            FrontCounterClockwise: 0u32,
            DepthBias: -7i32,
            DepthBiasClamp: 0.5f32,
            SlopeScaledDepthBias: -1.25f32,
            DepthClipEnable: 1u32,
            MultisampleEnable: 0u32,
            AntialiasedLineEnable: 1u32,
            ForcedSampleCount: 4u32,
            ConservativeRaster: 1u32,
        }
    )
    .bytes
}

fn render_target_formats(count: u32) -> Vec<u8> {
    let mut record = set!(
        record::<RtFormatArray>(RENDER_TARGET_FORMATS),
        RtFormatArray {
            NumRenderTargets: count,
        }
    );
    for i in 0..MAX_RENDER_TARGETS {
        let at = offset_of!(RtFormatArray, RTFormats) + i * size_of::<u32>();
        record = record.put(at, (20 + i as u32).to_le_bytes());
    }
    record.bytes
}

fn stream_output() -> Vec<u8> {
    set!(
        record::<StreamOutputDesc>(STREAM_OUTPUT),
        StreamOutputDesc {
            pSODeclaration: 0x1111_2222_3333u64,
            NumEntries: 5u32,
            pBufferStrides: 0x4444_5555_6666u64,
            NumStrides: 2u32,
            RasterizedStream: 1u32,
        }
    )
    .bytes
}

fn input_layout() -> Vec<u8> {
    set!(
        record::<InputLayoutDesc>(INPUT_LAYOUT),
        InputLayoutDesc {
            pInputElementDescs: 0x7000_0000_1000u64,
            NumElements: 6u32,
        }
    )
    .bytes
}

fn sample_desc() -> Vec<u8> {
    set!(
        record::<SampleDesc>(SAMPLE_DESC),
        SampleDesc {
            Count: 4u32,
            Quality: 1u32,
        }
    )
    .bytes
}

fn cached_pipeline(address: u64, len: u64) -> Vec<u8> {
    set!(
        record::<CachedPipelineState>(CACHED_PIPELINE),
        CachedPipelineState {
            pCachedBlob: address,
            CachedBlobSizeInBytes: len,
        }
    )
    .bytes
}

fn view_instancing() -> Vec<u8> {
    set!(
        record::<ViewInstancingDesc>(VIEW_INSTANCING),
        ViewInstancingDesc {
            ViewInstanceCount: 2u32,
            pViewInstanceLocations: 0x9000u64,
            Flags: 1u32,
        }
    )
    .bytes
}

fn root_signature() -> Vec<u8> {
    record::<u64>(ROOT_SIGNATURE)
        .put(0, 0xabcd_0000u64.to_le_bytes())
        .bytes
}

/// Every state record with a public layout and what each decodes to.
fn state_records() -> Vec<(Vec<u8>, Subobject<'static>)> {
    let (blend_record, blend) = blend();
    vec![
        (root_signature(), Subobject::RootSignature(0xabcd_0000)),
        (
            stream_output(),
            Subobject::StreamOutput(StreamOutput {
                declarations: 0x1111_2222_3333,
                declaration_count: 5,
                strides: 0x4444_5555_6666,
                stride_count: 2,
                rasterized_stream: 1,
            }),
        ),
        (blend_record, Subobject::Blend(Box::new(blend))),
        (
            dword(SAMPLE_MASK, 0xffff_fff0),
            Subobject::SampleMask(0xffff_fff0),
        ),
        (
            rasterizer(),
            Subobject::Rasterizer(Rasterizer {
                fill_mode: 3,
                cull_mode: 2,
                front_counter_clockwise: false,
                depth_bias: -7,
                depth_bias_clamp: 0.5f32.to_bits(),
                slope_scaled_depth_bias: (-1.25f32).to_bits(),
                depth_clip: true,
                multisample: false,
                antialiased_line: true,
                forced_sample_count: 4,
                conservative: 1,
            }),
        ),
        (
            newer_depth_stencil(1),
            Subobject::DepthStencil(depth_stencil(true)),
        ),
        (
            input_layout(),
            Subobject::InputLayout {
                elements: 0x7000_0000_1000,
                count: 6,
            },
        ),
        (dword(STRIP_CUT_VALUE, 2), Subobject::StripCutValue(2)),
        (
            dword(PRIMITIVE_TOPOLOGY, 3),
            Subobject::PrimitiveTopology(3),
        ),
        (
            render_target_formats(3),
            Subobject::RenderTargetFormats {
                formats: [20, 21, 22, 23, 24, 25, 26, 27],
                count: 3,
            },
        ),
        (
            dword(DEPTH_STENCIL_FORMAT, 40),
            Subobject::DepthStencilFormat(40),
        ),
        (
            sample_desc(),
            Subobject::SampleDesc {
                count: 4,
                quality: 1,
            },
        ),
        (dword(NODE_MASK, 1), Subobject::NodeMask(1)),
        (
            cached_pipeline(0x5000, 0x200),
            Subobject::CachedPipeline(Some(Blob {
                address: 0x5000,
                len: 0x200,
            })),
        ),
        (dword(FLAGS, 4), Subobject::Flags(4)),
        (
            view_instancing(),
            Subobject::ViewInstancing {
                count: 2,
                locations: 0x9000,
                flags: 1,
            },
        ),
    ]
}

const STAGES: [(u32, Stage); 6] = [
    (VERTEX_SHADER, Stage::Vertex),
    (PIXEL_SHADER, Stage::Pixel),
    (DOMAIN_SHADER, Stage::Domain),
    (HULL_SHADER, Stage::Hull),
    (GEOMETRY_SHADER, Stage::Geometry),
    (COMPUTE_SHADER, Stage::Compute),
];

/// A graphics pipeline with every public subobject type: the five graphics
/// stages with code, compute left empty, and each state record.
fn full_graphics() -> (Vec<Vec<u8>>, Vec<Subobject<'static>>) {
    let (mut records, mut expected) = (Vec::new(), Vec::new());
    for (id, stage) in STAGES {
        let code = (stage != Stage::Compute).then_some(Blob {
            address: 0x10_0000 * u64::from(id),
            len: 64,
        });
        let (address, len) = code.map_or((0, 0), |c| (c.address, c.len));
        records.push(shader(id, address, len));
        expected.push(Subobject::Shader { stage, code });
    }
    for (record, subobject) in state_records() {
        records.push(record);
        expected.push(subobject);
    }
    (records, expected)
}

/// The type numbers as the public header gives them, written out here so
/// that a wrong constant in the parser fails a test.
#[test]
fn each_type_number_is_the_public_header_s() {
    let stages = [
        (1, Stage::Vertex),
        (2, Stage::Pixel),
        (3, Stage::Domain),
        (4, Stage::Hull),
        (5, Stage::Geometry),
        (6, Stage::Compute),
    ];
    for (id, stage) in stages {
        let stream = shader(id, 0x4000, 0x80);
        match parse(&stream).unwrap().subobjects[0] {
            Subobject::Shader { stage: found, .. } => assert_eq!(found, stage),
            ref other => panic!("{other:?}"),
        }
    }
    let name = |record: Vec<u8>| {
        let stream = before_a_shader(record);
        let text = format!("{:?}", parse(&stream).unwrap().subobjects[0]);
        text.split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap()
            .to_owned()
    };
    for (id, variant) in [
        (9, "SampleMask"),
        (13, "StripCutValue"),
        (14, "PrimitiveTopology"),
        (16, "DepthStencilFormat"),
        (18, "NodeMask"),
        (20, "Flags"),
    ] {
        assert_eq!(name(dword(id, 0)), variant, "type {id}");
    }
    let by_first_byte = [
        (root_signature(), 0, "RootSignature"),
        (stream_output(), 7, "StreamOutput"),
        (blend().0, 8, "Blend"),
        (rasterizer(), 10, "Rasterizer"),
        (older_depth_stencil(), 11, "DepthStencil"),
        (input_layout(), 12, "InputLayout"),
        (render_target_formats(0), 15, "RenderTargetFormats"),
        (sample_desc(), 17, "SampleDesc"),
        (cached_pipeline(0, 0), 19, "CachedPipeline"),
        (newer_depth_stencil(0), 21, "DepthStencil"),
        (view_instancing(), 22, "ViewInstancing"),
    ];
    for (record, id, variant) in by_first_byte {
        assert_eq!(record[0], id, "{variant}");
        assert_eq!(name(record), variant, "type {id}");
    }
}

/// The same numbers against the host's header, checked while compiling for
/// Windows.
#[cfg(windows)]
const _: () = {
    let pairs = [
        (
            ROOT_SIGNATURE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        ),
        (VERTEX_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS),
        (PIXEL_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS),
        (DOMAIN_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS),
        (HULL_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS),
        (GEOMETRY_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS),
        (COMPUTE_SHADER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS),
        (
            STREAM_OUTPUT,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
        ),
        (BLEND, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND),
        (SAMPLE_MASK, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK),
        (RASTERIZER, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER),
        (
            DEPTH_STENCIL,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
        ),
        (
            INPUT_LAYOUT,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
        ),
        (
            STRIP_CUT_VALUE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
        ),
        (
            PRIMITIVE_TOPOLOGY,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        ),
        (
            RENDER_TARGET_FORMATS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        ),
        (
            DEPTH_STENCIL_FORMAT,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
        ),
        (SAMPLE_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC),
        (NODE_MASK, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK),
        (
            CACHED_PIPELINE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
        ),
        (FLAGS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS),
        (
            DEPTH_STENCIL_1,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
        ),
        (
            VIEW_INSTANCING,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
        ),
    ];
    let mut i = 0;
    while i < pairs.len() {
        assert!(pairs[i].0 == pairs[i].1 .0 as u32);
        i += 1;
    }
};

#[test]
fn each_state_record_decodes_to_its_fields() {
    for (record, expected) in state_records() {
        assert_decodes(record, expected);
    }
}

#[test]
fn each_stage_s_record_gives_its_code() {
    for (id, stage) in STAGES {
        let stream = shader(id, 0x4000, 0x80);
        let pipeline = parse(&stream).unwrap();
        let code = Some(Blob {
            address: 0x4000,
            len: 0x80,
        });
        assert_eq!(pipeline.subobjects, [Subobject::Shader { stage, code }]);
        let compute = stage == Stage::Compute;
        let kind = if compute {
            Kind::Compute
        } else {
            Kind::Graphics
        };
        assert_eq!(pipeline.kind, kind);
    }
}

#[test]
fn a_graphics_pipeline_with_every_public_type_parses_in_stream_order() {
    let (records, expected) = full_graphics();
    let stream = records.concat();
    let pipeline = parse(&stream).unwrap();
    assert_eq!(pipeline.kind, Kind::Graphics);
    assert_eq!(pipeline.subobjects, expected);
}

#[test]
fn a_compute_pipeline_parses_with_the_graphics_stages_empty() {
    let mut stream = root_signature();
    stream.extend(shader(VERTEX_SHADER, 0, 0));
    stream.extend(shader(COMPUTE_SHADER, 0x8000, 0x40));
    stream.extend(dword(NODE_MASK, 0));
    stream.extend(cached_pipeline(0, 0));
    let pipeline = parse(&stream).unwrap();
    assert_eq!(pipeline.kind, Kind::Compute);
    assert_eq!(pipeline.subobjects[4], Subobject::CachedPipeline(None));
}

#[test]
fn the_record_sizes_are_those_of_the_public_structures() {
    // Counted by hand from the public structure definitions, as a check on
    // the layouts rustc gives the mirrors.
    let sizes = [
        (root_signature(), 16),
        (shader(VERTEX_SHADER, 0, 0), 24),
        (stream_output(), 40),
        (blend().0, 336),
        (dword(SAMPLE_MASK, 0), 8),
        (rasterizer(), 48),
        (older_depth_stencil(), 56),
        (input_layout(), 24),
        (render_target_formats(0), 40),
        (sample_desc(), 16),
        (cached_pipeline(0, 0), 24),
        (newer_depth_stencil(0), 64),
        (view_instancing(), 32),
    ];
    for (record, size) in sizes {
        assert_eq!(record.len(), size, "type {}", record[0]);
    }
}

#[test]
fn the_older_depth_stencil_record_has_no_depth_bounds_test() {
    let off = Subobject::DepthStencil(depth_stencil(false));
    assert_decodes(older_depth_stencil(), off.clone());
    assert_decodes(newer_depth_stencil(0), off);
}

/// A stream shaped like run 53c's with the console's shader record: the
/// root signature, the record where the vertex shader stands, then the
/// pixel shader and the rest.
#[test]
fn the_console_s_shader_record_gives_its_code_in_the_vertex_shader_s_place() {
    let mut stream = root_signature();
    stream.extend(shader(PRIMITIVE_SHADER, 0x7811_db65, 0xa9c));
    stream.extend(shader(PIXEL_SHADER, 0x7811_eca9, 0x8d0));
    stream.extend(render_target_formats(2));
    let pipeline = parse(&stream).unwrap();
    assert_eq!(pipeline.kind, Kind::Graphics);
    assert_eq!(
        pipeline.subobjects[1],
        Subobject::Shader {
            stage: Stage::Primitive,
            code: Some(Blob {
                address: 0x7811_db65,
                len: 0xa9c
            }),
        }
    );
    assert_eq!(shader(PRIMITIVE_SHADER, 0, 0).len(), 24);
}

#[test]
fn every_type_above_the_public_ones_is_refused_where_it_stands() {
    let vertex = shader(VERTEX_SHADER, 0x1000, 16);
    for id in [23, 25, 26, 27, 28, 29, 30, 31, 0x8000_0000, u32::MAX] {
        // A valid record on each side: neither is handed back.
        let mut stream = vertex.clone();
        stream.extend(dword(id, 0));
        stream.extend(dword(FLAGS, 0));
        let at = vertex.len();
        assert_eq!(parse(&stream), Err(PipelineError::Unknown { at, id }));
    }
}

#[test]
fn a_stream_cut_inside_any_record_is_truncated() {
    let (records, _) = full_graphics();
    let stream = records.concat();
    let mut start = 0;
    for record in &records {
        for cut in start + 1..start + record.len() {
            match parse(&stream[..cut]) {
                Err(PipelineError::Truncated { at, needs }) => {
                    assert_eq!(at, start);
                    // More than the cut holds, and no more than the record.
                    assert!(needs > cut - start && needs <= record.len(), "{needs}");
                }
                other => panic!("cut at {cut}: {other:?}"),
            }
        }
        start += record.len();
    }
}

#[test]
fn a_cut_field_says_how_far_the_record_reaches_at_least() {
    let vertex = shader(VERTEX_SHADER, 0x1000, 16);
    for (cut, needs) in [(2, 4), (12, 16), (20, 24)] {
        let error = PipelineError::Truncated { at: 0, needs };
        assert_eq!(parse(&vertex[..cut]), Err(error));
    }
    let text = PipelineError::Truncated { at: 24, needs: 16 }.to_string();
    let expected = "the subobject at byte 24 is at least 16 bytes and the stream ends first";
    assert_eq!(text, expected);
}

#[test]
fn a_record_s_padding_must_be_in_the_stream() {
    // The sample description's fields end 4 bytes before its record does.
    let mut stream = shader(VERTEX_SHADER, 0x1000, 16);
    let at = stream.len();
    stream.extend(sample_desc());
    stream.truncate(stream.len() - 4);
    let needs = 16;
    assert_eq!(parse(&stream), Err(PipelineError::Truncated { at, needs }));
}

#[test]
fn a_second_record_of_a_type_is_refused() {
    let mut stream = before_a_shader(dword(FLAGS, 0));
    let at = stream.len();
    stream.extend(dword(FLAGS, 0));
    let id = FLAGS;
    assert_eq!(parse(&stream), Err(PipelineError::Duplicate { at, id }));
}

#[test]
fn the_two_depth_stencil_types_are_one_state() {
    let (older, newer) = (older_depth_stencil(), newer_depth_stencil(1));
    for (first, second) in [(&older, &newer), (&newer, &older)] {
        let mut stream = before_a_shader(first.clone());
        let at = stream.len();
        stream.extend(second);
        let id = u32::from(second[0]);
        assert_eq!(parse(&stream), Err(PipelineError::Duplicate { at, id }));
    }
}

#[test]
fn half_a_blob_is_refused() {
    let vertex = shader(VERTEX_SHADER, 0x1000, 16);
    let at = vertex.len();
    for (address, len) in [(0, 16), (0x1000, 0)] {
        for record in [
            shader(PIXEL_SHADER, address, len),
            cached_pipeline(address, len),
        ] {
            let id = u32::from(record[0]);
            let error = PipelineError::Blob {
                at,
                id,
                address,
                len,
            };
            assert_eq!(parse(&[vertex.clone(), record].concat()), Err(error));
        }
    }
}

#[test]
fn more_render_targets_than_a_pipeline_has_is_refused() {
    let vertex = shader(VERTEX_SHADER, 0x1000, 16);
    let most = MAX_RENDER_TARGETS as u32;
    assert!(parse(&[vertex.clone(), render_target_formats(most)].concat()).is_ok());
    let (at, count) = (vertex.len(), most + 1);
    let error = PipelineError::RenderTargets { at, count };
    let stream = [vertex, render_target_formats(count)].concat();
    assert_eq!(parse(&stream), Err(error));
}

#[test]
fn compute_code_with_graphics_code_is_refused() {
    let mut stream = shader(COMPUTE_SHADER, 0x1000, 16);
    stream.extend(shader(PIXEL_SHADER, 0x2000, 16));
    assert_eq!(parse(&stream), Err(PipelineError::Mixed));
}

#[test]
fn a_stream_with_no_code_is_refused() {
    assert_eq!(parse(&[]), Err(PipelineError::NoShader));
    let mut stream = shader(VERTEX_SHADER, 0, 0);
    stream.extend(dword(FLAGS, 0));
    assert_eq!(parse(&stream), Err(PipelineError::NoShader));
}

#[test]
fn a_bool_is_true_for_any_value_but_zero() {
    for (value, expected) in [(0, false), (1, true), (0x100, true), (u32::MAX, true)] {
        let record = set!(
            record::<RasterizerDesc>(RASTERIZER),
            RasterizerDesc {
                DepthClipEnable: value,
            }
        );
        let stream = before_a_shader(record.bytes);
        match &parse(&stream).unwrap().subobjects[0] {
            Subobject::Rasterizer(r) => assert_eq!(r.depth_clip, expected, "{value:#x}"),
            other => panic!("{other:?}"),
        }
    }
}

/// A console table for the tests: one type, 40 bytes a record.
const TEST_CONSOLE: &[ConsoleRecord] = &[ConsoleRecord { id: 77, size: 40 }];

fn console_record() -> Vec<u8> {
    let mut record = vec![0x5a; TEST_CONSOLE[0].size];
    record[..TAG_SIZE].copy_from_slice(&TEST_CONSOLE[0].id.to_le_bytes());
    record
}

#[test]
fn a_console_record_in_the_table_is_stepped_over_by_its_size() {
    let stream = before_a_shader(console_record());
    let pipeline = parse_with(&stream, TEST_CONSOLE).unwrap();
    let payload = &[0x5a; 36][..];
    assert_eq!(pipeline.subobjects.len(), 2);
    assert_eq!(
        pipeline.subobjects[0],
        Subobject::Console { id: 77, payload }
    );
    // The same stream against the real table: the type is not in it.
    let unknown = PipelineError::Unknown { at: 0, id: 77 };
    assert_eq!(parse(&stream), Err(unknown));
}

#[test]
fn a_console_record_cut_short_is_truncated() {
    let mut stream = shader(VERTEX_SHADER, 0x1000, 16);
    let at = stream.len();
    stream.extend(&console_record()[..32]);
    let error = PipelineError::Truncated { at, needs: 40 };
    assert_eq!(parse_with(&stream, TEST_CONSOLE), Err(error));
}

#[test]
fn a_second_console_record_of_a_type_is_refused() {
    let mut stream = console_record();
    stream.extend(console_record());
    let error = PipelineError::Duplicate { at: 40, id: 77 };
    assert_eq!(parse_with(&stream, TEST_CONSOLE), Err(error));
}

#[test]
fn the_console_table_holds_whole_records_of_console_types_only() {
    for (i, record) in CONSOLE_RECORDS.iter().enumerate() {
        assert!(record.id > VIEW_INSTANCING, "{record:?} is a public type");
        assert!(record.size >= POINTER_ALIGN, "{record:?}");
        assert_eq!(record.size % POINTER_ALIGN, 0, "{record:?}");
        let again = CONSOLE_RECORDS[..i].iter().any(|r| r.id == record.id);
        assert!(!again, "{record:?} is listed twice");
    }
}

#[test]
fn an_error_names_the_type_and_where_it_is() {
    let text = PipelineError::Unknown { at: 24, id: 26 }.to_string();
    assert_eq!(
        text,
        "subobject type 26 at byte 24: its size is not established"
    );
}

mirror!(
    InputElementDesc = D3D12_INPUT_ELEMENT_DESC {
        SemanticName: u64,
        SemanticIndex: u32,
        Format: u32,
        InputSlot: u32,
        AlignedByteOffset: u32,
        InputSlotClass: u32,
        InstanceDataStepRate: u32,
    }
);

/// An element desc laid out by the mirror, with `offset` as given.
fn element_desc(offset: u32) -> [u8; INPUT_ELEMENT_BYTES] {
    let desc = Generated {
        bytes: vec![PADDING; INPUT_ELEMENT_BYTES],
        payload: 0,
    };
    set!(
        desc,
        InputElementDesc {
            SemanticName: 0x7000_0000_2000u64,
            SemanticIndex: 1u32,
            Format: 28u32,
            InputSlot: 2u32,
            AlignedByteOffset: offset,
            InputSlotClass: 1u32,
            InstanceDataStepRate: 3u32,
        }
    )
    .bytes
    .try_into()
    .unwrap()
}

#[test]
fn an_input_element_desc_is_its_public_structure() {
    assert_eq!(size_of::<InputElementDesc>(), INPUT_ELEMENT_BYTES);
    let fields = [
        (offset_of!(InputElementDesc, SemanticName), ELEMENT_NAME_AT),
        (
            offset_of!(InputElementDesc, SemanticIndex),
            ELEMENT_INDEX_AT,
        ),
        (offset_of!(InputElementDesc, Format), ELEMENT_FORMAT_AT),
        (offset_of!(InputElementDesc, InputSlot), ELEMENT_SLOT_AT),
        (
            offset_of!(InputElementDesc, AlignedByteOffset),
            ELEMENT_OFFSET_AT,
        ),
        (
            offset_of!(InputElementDesc, InputSlotClass),
            ELEMENT_CLASS_AT,
        ),
        (
            offset_of!(InputElementDesc, InstanceDataStepRate),
            ELEMENT_STEP_AT,
        ),
    ];
    for (mirror, ours) in fields {
        assert_eq!(mirror, ours);
    }
}

#[test]
fn an_input_element_is_read_from_its_desc_and_name() {
    let desc = element_desc(12);
    assert_eq!(InputElement::name_address(&desc), 0x7000_0000_2000);
    let element = InputElement::parse(&desc, b"TEXCOORD\0junk").unwrap();
    assert_eq!(
        element,
        InputElement {
            semantic: "TEXCOORD".to_string(),
            index: 1,
            format: 28,
            slot: 2,
            offset: 12,
            class: 1,
            step: 3,
        }
    );
}

#[test]
fn an_append_aligned_offset_is_kept_as_given() {
    let element = InputElement::parse(&element_desc(APPEND_ALIGNED), b"POSITION\0").unwrap();
    assert_eq!(element.offset, 0xFFFF_FFFF);
}

#[test]
fn more_input_elements_than_d3d12_allows_are_refused() {
    assert_eq!(input_layout_bytes(32), Ok(32 * 32));
    assert_eq!(input_layout_bytes(0), Ok(0));
    assert_eq!(input_layout_bytes(33), Err(InputLayoutError::Count(33)));
}

#[test]
fn a_semantic_name_with_no_end_within_the_cap_is_refused() {
    let desc = element_desc(0);
    let long = [b'A'; MOST_SEMANTIC_BYTES + 1];
    assert_eq!(
        InputElement::parse(&desc, &long),
        Err(InputLayoutError::Unterminated)
    );
    // The end just past the cap is not looked at.
    let mut late = long;
    late[MOST_SEMANTIC_BYTES] = 0;
    assert_eq!(
        InputElement::parse(&desc, &late),
        Err(InputLayoutError::Unterminated)
    );
    assert_eq!(
        InputElement::parse(&desc, b""),
        Err(InputLayoutError::Unterminated)
    );
    let mut last = long;
    last[MOST_SEMANTIC_BYTES - 1] = 0;
    let element = InputElement::parse(&desc, &last).unwrap();
    assert_eq!(element.semantic.len(), MOST_SEMANTIC_BYTES - 1);
}
