use super::*;
use crate::dxbc::{CONTAINER_SIZE_AT, PART_COUNT_AT, PART_HEADER};

/// The bytes of the part's header: version, parameter count and offset,
/// sampler count and offset, flags.
const HEADER: usize = 6 * DWORD;

const VERSIONS: [Version; 3] = [Version::V1_0, Version::V1_1, Version::V1_2];

fn register(index: u32, space: u32) -> Register {
    Register { index, space }
}

fn version_value(version: Version) -> u32 {
    match version {
        Version::V1_0 => VERSION_1_0,
        Version::V1_1 => VERSION_1_1,
        Version::V1_2 => VERSION_1_2,
    }
}

fn range_type(kind: Descriptor) -> u32 {
    match kind {
        Descriptor::Srv => 0,
        Descriptor::Uav => 1,
        Descriptor::Cbv => 2,
        Descriptor::Sampler => 3,
    }
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `layout` laid out as the public serialiser lays it out: the header, the
/// parameter array, each parameter's payload in turn, then the samplers.
fn serialise(layout: &RootLayout) -> Vec<u8> {
    let version = layout.version;
    let flagged = version != Version::V1_0;
    let n = layout.parameters.len() as u32;
    let mut w = vec![
        version_value(version),
        n,
        HEADER as u32,
        layout.static_samplers.len() as u32,
        0,
        layout.flags,
    ];
    let array = w.len();
    w.resize(array + 3 * layout.parameters.len(), 0);
    for (i, parameter) in layout.parameters.iter().enumerate() {
        let payload = (w.len() * DWORD) as u32;
        let kind = match &parameter.kind {
            ParameterKind::Table(ranges) => {
                w.extend([ranges.len() as u32, ((w.len() + 2) * DWORD) as u32]);
                for range in ranges {
                    w.extend([
                        range_type(range.kind),
                        range.count,
                        range.register.index,
                        range.register.space,
                    ]);
                    if flagged {
                        w.push(range.flags);
                    }
                    w.push(range.offset);
                }
                PARAMETER_TABLE
            }
            ParameterKind::Constants { register, count } => {
                w.extend([register.index, register.space, *count]);
                PARAMETER_CONSTANTS
            }
            ParameterKind::View {
                kind,
                register,
                flags,
            } => {
                w.extend([register.index, register.space]);
                if flagged {
                    w.push(*flags);
                }
                match kind {
                    Descriptor::Cbv => PARAMETER_CBV,
                    Descriptor::Srv => PARAMETER_SRV,
                    Descriptor::Uav => PARAMETER_UAV,
                    Descriptor::Sampler => unreachable!("not a root view"),
                }
            }
        };
        w[array + 3 * i..array + 3 * i + 3].copy_from_slice(&[kind, parameter.visibility, payload]);
    }
    w[4] = (w.len() * DWORD) as u32;
    for sampler in &layout.static_samplers {
        // Filter to max LOD: values the reader steps over.
        w.extend(0xa0..0xaa);
        w.extend([
            sampler.register.index,
            sampler.register.space,
            sampler.visibility,
        ]);
        if version == Version::V1_2 {
            w.push(0x5a);
        }
    }
    bytes_of(&w)
}

/// A DXBC container of `parts`, each a tag and its data.
fn container(parts: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let header = PART_COUNT_AT + DWORD + parts.len() * DWORD;
    let mut out = DXBC_TAG.to_vec();
    out.extend([0x11; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend([0; 8]);
    let mut data = Vec::new();
    for (tag, part) in parts {
        out.extend(((header + data.len()) as u32).to_le_bytes());
        data.extend(tag);
        data.extend((part.len() as u32).to_le_bytes());
        data.extend(*part);
    }
    out.extend(data);
    let size = out.len() as u32;
    out[CONTAINER_SIZE_AT..CONTAINER_SIZE_AT + 4].copy_from_slice(&size.to_le_bytes());
    out[PART_COUNT_AT..PART_COUNT_AT + 4].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    out
}

/// Every parameter kind, a sampler range, the unbounded and append values
/// and a static sampler; flags only where `version` has them.
fn every_kind(version: Version) -> RootLayout {
    let flag = |f| if version == Version::V1_0 { 0 } else { f };
    let range = |kind, count, index, flags, offset| Range {
        kind,
        count,
        register: register(index, 1),
        flags: flag(flags),
        offset,
    };
    RootLayout {
        version,
        flags: 0x1,
        parameters: vec![
            Parameter {
                kind: ParameterKind::View {
                    kind: Descriptor::Cbv,
                    register: register(0, 0),
                    flags: flag(0x2),
                },
                visibility: 1,
            },
            Parameter {
                kind: ParameterKind::View {
                    kind: Descriptor::Srv,
                    register: register(1, 2),
                    flags: 0,
                },
                visibility: 0,
            },
            Parameter {
                kind: ParameterKind::View {
                    kind: Descriptor::Uav,
                    register: register(3, 0),
                    flags: flag(0x4),
                },
                visibility: 5,
            },
            Parameter {
                kind: ParameterKind::Constants {
                    register: register(4, 0),
                    count: 6,
                },
                visibility: 7,
            },
            Parameter {
                kind: ParameterKind::Table(vec![
                    range(Descriptor::Srv, 4, 0, 0x8, 0),
                    range(Descriptor::Uav, 1, 2, 0, APPEND),
                    range(Descriptor::Cbv, 2, 5, 0x1, 9),
                    range(Descriptor::Sampler, UNBOUNDED, 0, 0, APPEND),
                ]),
                visibility: 5,
            },
        ],
        static_samplers: vec![StaticSampler {
            register: register(3, 1),
            visibility: 5,
        }],
    }
}

#[test]
fn every_parameter_kind_reads_back_bare_and_contained_in_each_version() {
    for version in VERSIONS {
        let layout = every_kind(version);
        let part = serialise(&layout);
        assert_eq!(parse(&part), Ok(layout.clone()), "{version} bare");
        let other: &[u8] = &[1, 2, 3, 4];
        let blob = container(&[(*b"ISG1", other), (RTS0_TAG, &part)]);
        assert_eq!(parse(&blob), Ok(layout), "{version} contained");
    }
}

#[test]
fn ranges_views_and_samplers_take_each_version_s_size() {
    // Hand-laid: a table of one range, a root view and a sampler, so each
    // size is counted here and not taken from the serialiser above.
    let blob = |version: u32, range: &[u32], view: &[u32], sampler_flags: &[u32]| {
        let mut w = vec![version, 2, 24, 1, 0, 0];
        w.extend([0, 0, 48, 2, 1, 0]); // a table at 48, a root CBV after it
        w.extend([1, 56]); // one range, at 56
        w.extend(range);
        let view_at = (w.len() * DWORD) as u32;
        w[11] = view_at;
        w.extend(view);
        w[4] = (w.len() * DWORD) as u32;
        w.extend([0; 10]);
        w.extend([7, 0, 0]);
        w.extend(sampler_flags);
        bytes_of(&w)
    };
    let cases = [
        (1, &[2, 3, 4, 0, 5][..], &[6, 0][..], &[][..], 0, 0),
        (2, &[2, 3, 4, 0, 8, 5], &[6, 0, 2], &[], 8, 2),
        (3, &[2, 3, 4, 0, 8, 5], &[6, 0, 2], &[1], 8, 2),
    ];
    let mut lengths = Vec::new();
    for (version, range, view, sampler_flags, range_flags, view_flags) in cases {
        let bytes = blob(version, range, view, sampler_flags);
        lengths.push(bytes.len());
        let layout = parse(&bytes).unwrap();
        assert_eq!(
            layout.parameters[0].kind,
            ParameterKind::Table(vec![Range {
                kind: Descriptor::Cbv,
                count: 3,
                register: register(4, 0),
                flags: range_flags,
                offset: 5,
            }]),
            "version {version}"
        );
        assert_eq!(
            layout.parameters[1].kind,
            ParameterKind::View {
                kind: Descriptor::Cbv,
                register: register(6, 0),
                flags: view_flags,
            }
        );
        assert_eq!(layout.static_samplers[0].register, register(7, 0));
        // Without its last byte, the sampler runs past the end.
        assert_eq!(
            parse(&bytes[..bytes.len() - 1]),
            Err(truncated(
                "static sampler",
                bytes.len() - 13 * DWORD - (sampler_flags.len() * DWORD)
            ))
        );
    }
    // 1.1 adds a dword to the range and to the view; 1.2 one to the sampler.
    assert_eq!(
        lengths,
        [
            24 + 24 + 8 + 20 + 8 + 52,
            24 + 24 + 8 + 24 + 12 + 52,
            24 + 24 + 8 + 24 + 12 + 56
        ]
    );
}

#[test]
fn every_shorter_blob_is_refused() {
    let part = serialise(&every_kind(Version::V1_1));
    let blob = container(&[(RTS0_TAG, &part)]);
    for len in 0..part.len() {
        assert!(parse(&part[..len]).is_err(), "part cut at {len}");
    }
    for len in 0..blob.len() {
        assert!(parse(&blob[..len]).is_err(), "container cut at {len}");
    }
}

/// A part that reads back, with `w` changed by `change`.
fn changed(change: impl FnOnce(&mut Vec<u32>)) -> Vec<u8> {
    let part = serialise(&every_kind(Version::V1_1));
    let mut w: Vec<u32> = part
        .chunks(DWORD)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    change(&mut w);
    bytes_of(&w)
}

/// The dword where parameter `n`'s header starts.
fn parameter_word(n: usize) -> usize {
    HEADER / DWORD + 3 * n
}

#[test]
fn each_refusal_is_named() {
    assert_eq!(parse(&[]), Err(truncated("root signature header", 0)));
    for version in [0, 4] {
        assert_eq!(
            parse(&changed(|w| w[0] = version)),
            Err(RootSignatureError::Version(version))
        );
    }
    assert_eq!(
        parse(&changed(|w| w[1] = MAX_PARAMETERS + 1)),
        Err(RootSignatureError::TooManyParameters(MAX_PARAMETERS + 1))
    );
    assert_eq!(
        parse(&changed(|w| w[parameter_word(2)] = 5)),
        Err(RootSignatureError::ParameterType {
            parameter: 2,
            found: 5
        })
    );
    assert_eq!(
        parse(&changed(|w| w[parameter_word(1) + 1] = 8)),
        Err(RootSignatureError::Visibility {
            of: "parameter",
            index: 1,
            found: 8
        })
    );
    // The table's third range: its type is the first dword after the
    // table's two and two 6-dword ranges.
    assert_eq!(
        parse(&changed(|w| {
            let table = w[parameter_word(4) + 2] as usize / DWORD;
            w[table + 2 + 2 * 6] = 4;
        })),
        Err(RootSignatureError::RangeType {
            parameter: 4,
            range: 2,
            found: 4
        })
    );
    assert_eq!(
        parse(&changed(|w| {
            let last = w.len() - 1;
            w[last] = 8;
        })),
        Err(RootSignatureError::Visibility {
            of: "static sampler",
            index: 0,
            found: 8
        })
    );
    // Offsets past the end, one per array and payload.
    let past = |at: usize, what| {
        let part = changed(|w| w[at] = u32::MAX);
        assert_eq!(
            parse(&part),
            Err(truncated(what, u32::MAX as usize)),
            "{what}"
        );
    };
    past(2, "parameter");
    past(4, "static sampler");
    past(parameter_word(0) + 2, "root view");
    past(parameter_word(3) + 2, "root constants");
    past(parameter_word(4) + 2, "descriptor table");
    assert_eq!(
        parse(&changed(|w| {
            let table = w[parameter_word(4) + 2] as usize / DWORD;
            w[table + 1] = u32::MAX;
        })),
        Err(truncated("descriptor range", u32::MAX as usize))
    );
}

#[test]
fn sixty_four_parameters_are_read_and_sixty_five_are_not() {
    let mut layout = RootLayout {
        version: Version::V1_0,
        flags: 0,
        parameters: vec![
            Parameter {
                kind: ParameterKind::Constants {
                    register: register(0, 0),
                    count: 1,
                },
                visibility: 0,
            };
            MAX_PARAMETERS as usize
        ],
        static_samplers: Vec::new(),
    };
    assert_eq!(parse(&serialise(&layout)), Ok(layout.clone()));
    layout.parameters.push(layout.parameters[0].clone());
    assert_eq!(
        parse(&serialise(&layout)),
        Err(RootSignatureError::TooManyParameters(MAX_PARAMETERS + 1))
    );
}

#[test]
fn container_refusals_are_named() {
    let part = serialise(&every_kind(Version::V1_0));
    let other: &[u8] = &[0; 4];
    assert_eq!(
        parse(&container(&[(*b"ISG1", other)])),
        Err(RootSignatureError::NoRootSignaturePart)
    );
    let mut blob = container(&[(RTS0_TAG, &part)]);
    let size = blob.len() as u32 + 1;
    blob[CONTAINER_SIZE_AT..CONTAINER_SIZE_AT + 4].copy_from_slice(&size.to_le_bytes());
    assert_eq!(parse(&blob), Err(truncated("container", 0)));

    let mut blob = container(&[(RTS0_TAG, &part)]);
    let part_at = PART_COUNT_AT + 2 * DWORD;
    let size = part.len() as u32 + 1;
    blob[part_at + DWORD..part_at + PART_HEADER].copy_from_slice(&size.to_le_bytes());
    assert_eq!(
        parse(&blob),
        Err(truncated("RTS0 part", part_at + PART_HEADER))
    );

    let mut blob = container(&[(RTS0_TAG, &part)]);
    blob[PART_COUNT_AT + DWORD..part_at].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        parse(&blob),
        Err(truncated("part header", u32::MAX as usize))
    );

    // A part count past the offsets there are.
    let mut blob = container(&[]);
    blob[PART_COUNT_AT..PART_COUNT_AT + DWORD].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        parse(&blob),
        Err(truncated("part offset", PART_COUNT_AT + DWORD))
    );
}

#[test]
fn a_layout_is_one_line() {
    let line = every_kind(Version::V1_1).to_string();
    assert_eq!(
        line,
        "root signature 1.1 flags 0x1, 5 parameters: \
         0: root CBV b0 space 0 flags 0x2 vertex; \
         1: root SRV t1 space 2 all; \
         2: root UAV u3 space 0 flags 0x4 pixel; \
         3: 6 constants b4 space 0 mesh; \
         4: table [SRV 4 t0 space 1 offset 0 flags 0x8, UAV 1 u2 space 1 offset append, \
         CBV 2 b5 space 1 offset 9 flags 0x1, sampler unbounded s0 space 1 offset append] pixel; \
         1 static samplers: s3 space 1 pixel;"
    );
    assert!(!line.contains('\n'));
}

/// The host's serialiser's output for a version 1.1 description reads back
/// as that description.
#[cfg(windows)]
#[test]
fn the_host_serialiser_s_blob_reads_back() {
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;

    let ranges = [
        D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 4,
            BaseShaderRegister: 1,
            RegisterSpace: 2,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        },
    ];
    let parameters = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                    Num32BitValues: 3,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let samplers = [D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        MaxLOD: f32::MAX,
        ShaderRegister: 2,
        RegisterSpace: 3,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        ..Default::default()
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: parameters.len() as u32,
                pParameters: parameters.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: the description and its arrays outlive the call.
    unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
    let blob = blob.unwrap();
    // SAFETY: the blob's own pointer and size.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    assert_eq!(&bytes[..4], &DXBC_TAG);
    let flags = |f: i32| f as u32;
    assert_eq!(
        parse(bytes),
        Ok(RootLayout {
            version: Version::V1_1,
            flags: flags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT.0),
            parameters: vec![
                Parameter {
                    kind: ParameterKind::View {
                        kind: Descriptor::Cbv,
                        register: register(0, 0),
                        flags: flags(D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE.0),
                    },
                    visibility: D3D12_SHADER_VISIBILITY_VERTEX.0 as u32,
                },
                Parameter {
                    kind: ParameterKind::Constants {
                        register: register(1, 0),
                        count: 3,
                    },
                    visibility: D3D12_SHADER_VISIBILITY_ALL.0 as u32,
                },
                Parameter {
                    kind: ParameterKind::Table(vec![
                        Range {
                            kind: Descriptor::Srv,
                            count: 4,
                            register: register(1, 2),
                            flags: flags(D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC.0),
                            offset: 0,
                        },
                        Range {
                            kind: Descriptor::Uav,
                            count: 1,
                            register: register(0, 0),
                            flags: 0,
                            offset: APPEND,
                        },
                    ]),
                    visibility: D3D12_SHADER_VISIBILITY_PIXEL.0 as u32,
                },
            ],
            static_samplers: vec![StaticSampler {
                register: register(2, 3),
                visibility: D3D12_SHADER_VISIBILITY_PIXEL.0 as u32,
            }],
        })
    );
}

/// The named version and parameter type values are the host's.
#[cfg(windows)]
#[test]
fn the_named_values_are_the_host_s() {
    use windows::Win32::Graphics::Direct3D12::*;

    for (ours, host) in [
        (VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_0.0),
        (VERSION_1_1, D3D_ROOT_SIGNATURE_VERSION_1_1.0),
        (VERSION_1_2, D3D_ROOT_SIGNATURE_VERSION_1_2.0),
        (
            PARAMETER_TABLE,
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE.0,
        ),
        (
            PARAMETER_CONSTANTS,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS.0,
        ),
        (PARAMETER_CBV, D3D12_ROOT_PARAMETER_TYPE_CBV.0),
        (PARAMETER_SRV, D3D12_ROOT_PARAMETER_TYPE_SRV.0),
        (PARAMETER_UAV, D3D12_ROOT_PARAMETER_TYPE_UAV.0),
    ] {
        assert_eq!(ours as i32, host);
    }
}
