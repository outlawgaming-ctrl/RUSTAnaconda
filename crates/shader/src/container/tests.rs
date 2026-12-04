//! Containers built here field by field, in the shape the title's have:
//! no game bytes (DATA-RULES.md).

use super::*;
use crate::lower;
use anaconda_rdna::decode;

/// `s_nop 0`.
const NOP: u32 = 0xbf80_0000;
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// `v_exp_f32_e32 v0, v1`, which the interpreter refuses.
const FLOAT_EXP: u32 = 0x7e00_4b01;
/// The slot the title's pixel shaders use.
const PIXEL_SLOT: usize = 5;
/// Where the test shaders keep their stage record, clear of the slots.
const RECORD_AT: u64 = 0xb0;
/// Bytes of the stage record before the code in the test shaders: the
/// title's records are longer than the two fields read.
const RECORD_BYTES: usize = 0x40;
/// A row type and a part tag `read` has no use for.
const OTHER_BLOCK: u32 = 0x12;
const OTHER_PART: &[u8; 4] = b"PSV0";
const STEP_LIMIT: u32 = 16;

/// An identity instruction carrying `bits`: a VOP3 `v_nop` with VGPR
/// sources and a literal third.
fn identity_group(bits: u32) -> [u32; IDENTITY_GROUP] {
    let first = vop3::OPCODE.put(vop3::PREFIX.put(bits & 0xffff), VOP3_NOP);
    let [a, b, c] = vop3_sources::SRC;
    let second = c.put(b.put(a.put(0, 0x1a6), 0x194), LITERAL.into());
    [first, second, bits]
}

fn identity() -> [u32; IDENTITY_DWORDS] {
    let (a, b) = (identity_group(0x1234_5678), identity_group(0x9abc_def0));
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

fn bytes(dwords: &[u32]) -> Vec<u8> {
    dwords.iter().flat_map(|d| d.to_le_bytes()).collect()
}

/// An unpacked shader whose `slots` each name the one stage record, which
/// names `code`.
fn fssm(slots: &[usize], code: &[u8]) -> Vec<u8> {
    let mut payload = vec![0; RECORD_AT as usize + RECORD_BYTES];
    for slot in 0..STAGE_SLOTS {
        let value = if slots.contains(&slot) {
            RECORD_AT
        } else {
            NO_STAGE
        };
        let at = STAGE_SLOTS_AT as usize + slot * 8;
        payload[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    let record = RECORD_AT as usize;
    let code_at = payload.len() as u64;
    payload[record..record + 8].copy_from_slice(&code_at.to_le_bytes());
    payload[record + 8..record + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
    payload.extend_from_slice(code);

    let mut shader = bytes(&[FSSM_TAG, FSSM_VERSION]);
    shader.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    shader.extend(payload);
    shader
}

/// A packed shader block that declares `unpacked` bytes for `shader`.
fn xbch(shader: &[u8], unpacked: u64) -> Vec<u8> {
    let stream = miniz_oxide::deflate::compress_to_vec_zlib(shader, 6);
    let mut block = bytes(&[XBCH_TAG, XBCH_VERSION]);
    block.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    block.extend_from_slice(&unpacked.to_le_bytes());
    block.extend(stream);
    block
}

/// A `DXIL` part's data: the program header, then a table of `blocks`
/// (type, bytes) and the blocks.
fn dxil(blocks: &[(u32, &[u8])]) -> Vec<u8> {
    let mut part = bytes(&[0x66, 0, DXIL_TAG, 0x106, 0, 0]);
    let rows = blocks.len() as u32;
    part.extend(bytes(&[XDAT_TAG, rows, rows * XDAT_ROW as u32]));
    let mut at = part.len() as u32 + rows * XDAT_ROW as u32;
    for (kind, block) in blocks {
        part.extend(bytes(&[*kind, at, block.len() as u32]));
        at += block.len() as u32;
    }
    for (_, block) in blocks {
        part.extend_from_slice(block);
    }
    part
}

/// A DXBC container of `parts` (tag, data).
fn dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = DXBC_PARTS_AT as usize + 4 + parts.len() * 4;
    let size: usize = parts
        .iter()
        .map(|(_, data)| PART_HEADER as usize + data.len())
        .sum();
    let mut container = b"DXBC".to_vec();
    container.extend([0; 16]);
    container.extend(bytes(&[1, (header + size) as u32, parts.len() as u32]));
    let mut at = header;
    for (_, data) in parts {
        container.extend((at as u32).to_le_bytes());
        at += PART_HEADER as usize + data.len();
    }
    for (tag, data) in parts {
        container.extend_from_slice(*tag);
        container.extend((data.len() as u32).to_le_bytes());
        container.extend_from_slice(data);
    }
    container
}

/// A container shaped like the title's around the unpacked `shader`:
/// other parts and blocks on both sides of the ones read.
fn container_of(shader: &[u8]) -> Vec<u8> {
    let block = xbch(shader, shader.len() as u64);
    let part = dxil(&[
        (OTHER_BLOCK, &[7; 16]),
        (XDAT_PACKED_SHADER, &block),
        (7, &[9; 28]),
    ]);
    dxbc(&[
        (OTHER_PART, &[1; 20]),
        (b"DXIL", &part),
        (b"PRIV", &[2; 12]),
    ])
}

/// The identity, then `program`, as a stage's code.
fn code(program: &[u32]) -> Vec<u8> {
    let mut dwords = identity().to_vec();
    dwords.extend_from_slice(program);
    bytes(&dwords)
}

fn container(program: &[u32]) -> Vec<u8> {
    container_of(&fssm(&[PIXEL_SLOT], &code(program)))
}

/// `container` with the dword at `at` of its first `needle` replaced.
fn with_dword(mut container: Vec<u8>, needle: &[u8], at: usize, value: u32) -> Vec<u8> {
    let found = container
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("the needle is in the container");
    container[found + at..found + at + 4].copy_from_slice(&value.to_le_bytes());
    container
}

fn unexpected(what: &'static str, found: u64) -> Result<ConsoleShader, ContainerError> {
    Err(ContainerError::Unexpected { what, found })
}

#[test]
fn a_container_gives_its_stage_identity_and_program_and_the_program_lowers() {
    let program = [NOP, ENDPGM, 0xbf9f_0000];
    let shader = read(&container(&program)).expect("a whole container");
    assert_eq!(
        shader,
        ConsoleShader {
            hardware_stage: PIXEL_SLOT,
            identity: identity(),
            program: program.to_vec(),
        }
    );
    assert!(lower(&shader.program, STEP_LIMIT).stops().is_empty());
}

#[test]
fn the_identity_is_what_the_decoder_calls_a_nop_and_three_dwords_long() {
    let group = identity_group(0xffff_ffff);
    let (nop, dwords) = decode(&group, 0).expect("a VOP3 instruction");
    assert_eq!(nop.to_string(), "v_nop");
    // The decoder follows llvm-mc, which gives an instruction with no
    // operands no literal: the dword after it is the one `read` steps over.
    assert_eq!(dwords + 1, IDENTITY_GROUP);
}

#[test]
fn bytes_past_the_containers_own_size_are_not_read() {
    let mut bytes = container(&[ENDPGM]);
    let whole = read(&bytes);
    bytes.extend([0xff; 5]);
    assert_eq!(read(&bytes), whole);
    assert!(whole.is_ok());
}

#[test]
fn a_container_cut_anywhere_is_an_error() {
    let bytes = container(&[NOP, ENDPGM]);
    for len in 0..bytes.len() {
        assert!(read(&bytes[..len]).is_err(), "cut to {len} bytes");
    }
}

#[test]
fn no_changed_bit_makes_a_read_panic() {
    let bytes = container(&[NOP, ENDPGM]);
    for bit in 0..bytes.len() * 8 {
        let mut changed = bytes.clone();
        changed[bit / 8] ^= 1 << (bit % 8);
        // Ok or an error, either is fine: this must only return.
        let _ = read(&changed);
    }
}

#[test]
fn each_layers_tag_and_version_is_checked() {
    let good = || container(&[ENDPGM]);
    assert_eq!(
        read(&with_dword(good(), b"DXBC", 0, 0x1234)),
        unexpected("container tag", 0x1234)
    );
    // The part header's tag and size come before the program header.
    let program_tag = PART_HEADER as usize + PROGRAM_TAG_AT as usize;
    assert_eq!(
        read(&with_dword(good(), b"DXIL", program_tag, 5)),
        unexpected("program tag", 5)
    );
    // A PC shader: bitcode where the console keeps its block table.
    assert_eq!(
        read(&with_dword(good(), b"XDAT", 0, 0xdec0_4342)),
        unexpected("block table tag", 0xdec0_4342)
    );
    assert_eq!(
        read(&with_dword(good(), b"XDAT", 8, 35)),
        unexpected("block table size", 35)
    );
    assert_eq!(
        read(&with_dword(good(), b"XBCH", 0, 6)),
        unexpected("packed shader tag", 6)
    );
    assert_eq!(
        read(&with_dword(good(), b"XBCH", 4, 4)),
        unexpected("packed shader version", 4)
    );

    let shader = fssm(&[PIXEL_SLOT], &code(&[ENDPGM]));
    assert_eq!(
        read(&container_of(&with_dword(shader.clone(), b"FSSM", 0, 8))),
        unexpected("shader tag", 8)
    );
    assert_eq!(
        read(&container_of(&with_dword(
            shader.clone(),
            b"FSSM",
            4,
            0x102
        ))),
        unexpected("shader version", 0x102)
    );
    let short = shader.len() as u32 - FSSM_HEADER as u32 - 1;
    assert_eq!(
        read(&container_of(&with_dword(shader, b"FSSM", 8, short))),
        unexpected("payload size", short.into())
    );
}

#[test]
fn a_container_without_the_part_or_the_block_says_which_is_missing() {
    let shader = fssm(&[PIXEL_SLOT], &code(&[ENDPGM]));
    let block = xbch(&shader, shader.len() as u64);
    let part = dxil(&[(XDAT_PACKED_SHADER, &block)]);
    assert_eq!(
        read(&dxbc(&[(OTHER_PART, &part)])),
        Err(ContainerError::Missing("DXIL part"))
    );
    let part = dxil(&[(OTHER_BLOCK, &block)]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        Err(ContainerError::Missing("packed shader block"))
    );
    let part = dxil(&[(XDAT_PACKED_SHADER, &block), (XDAT_PACKED_SHADER, &block)]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        unexpected("a second packed shader block's row", 1)
    );
}

#[test]
fn a_packed_shader_must_inflate_to_exactly_its_declared_size() {
    let shader = fssm(&[PIXEL_SLOT], &code(&[ENDPGM]));
    let len = shader.len() as u64;
    for (declared, expected) in [(len - 1, false), (len, true), (len + 1, false)] {
        let part = dxil(&[(XDAT_PACKED_SHADER, &xbch(&shader, declared))]);
        let read = read(&dxbc(&[(b"DXIL", &part)]));
        assert_eq!(read.is_ok(), expected, "{declared} of {len} bytes declared");
        if !expected {
            assert_eq!(read, Err(ContainerError::Inflate { declared }));
        }
    }
    // More than any stream of its size inflates to: refused unread.
    let part = dxil(&[(XDAT_PACKED_SHADER, &xbch(&shader, u64::MAX))]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        unexpected("unpacked size", u64::MAX)
    );
    // Not a zlib stream at all.
    let mut block = xbch(&shader, len);
    block[XBCH_HEADER as usize] ^= 0xff;
    let part = dxil(&[(XDAT_PACKED_SHADER, &block)]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        Err(ContainerError::Inflate { declared: len })
    );
}

#[test]
fn exactly_one_hardware_stage_slot_is_in_use() {
    let code = code(&[ENDPGM]);
    for slot in 0..STAGE_SLOTS {
        let shader = read(&container_of(&fssm(&[slot], &code)));
        assert_eq!(shader.map(|s| s.hardware_stage), Ok(slot));
    }
    for slots in [vec![], vec![4, 5], vec![0, 6, 11]] {
        assert_eq!(
            read(&container_of(&fssm(&slots, &code))),
            Err(ContainerError::Stages(slots))
        );
    }
}

#[test]
fn code_is_whole_dwords_that_start_with_the_identity() {
    let read_code = |code: &[u8]| read(&container_of(&fssm(&[PIXEL_SLOT], code)));
    let good = code(&[ENDPGM]);
    assert_eq!(
        read_code(&good[..good.len() - 1]),
        unexpected("code size (in whole dwords, the rest)", 3)
    );
    let identity_bytes = (IDENTITY_DWORDS * DWORD) as u64;
    assert_eq!(
        read_code(&good[..identity_bytes as usize - DWORD]),
        Err(ContainerError::Truncated {
            what: "identity",
            offset: 0,
            len: identity_bytes
        })
    );
    // The identity alone is a program of no dwords.
    assert_eq!(
        read_code(&good[..identity_bytes as usize]).map(|s| s.program),
        Ok(vec![])
    );

    // Each group is checked: its instruction, then each of its sources
    // naming a literal or not.
    let [a, b, c] = vop3_sources::SRC;
    let literal = u32::from(LITERAL);
    for group in [0, IDENTITY_GROUP] {
        let first = identity()[group];
        // Another encoding, VOP3 with another opcode, the opcode under
        // another prefix.
        for bad in [NOP, vop3::OPCODE.put(first, 0), first ^ (1 << 31)] {
            let mut dwords = identity();
            dwords[group] = bad;
            assert_eq!(
                read_code(&bytes(&dwords)),
                unexpected("an identity instruction", bad.into())
            );
        }
        let second = identity()[group + 1];
        for sources in [
            a.put(second, literal),
            b.put(second, literal),
            c.put(second, 0),
        ] {
            let mut dwords = identity();
            dwords[group + 1] = sources;
            assert_eq!(
                read_code(&bytes(&dwords)),
                unexpected("an identity instruction's sources", sources.into())
            );
        }
    }
}

#[test]
fn offsets_and_sizes_past_the_end_are_errors_that_name_the_field() {
    let shader = fssm(&[PIXEL_SLOT], &code(&[ENDPGM]));
    let record = FSSM_HEADER as usize + RECORD_AT as usize;
    let at = |shader: &[u8], offset: usize, value: u64| {
        let mut shader = shader.to_vec();
        shader[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        read(&container_of(&shader))
    };
    let truncated = |what, offset, len| Err(ContainerError::Truncated { what, offset, len });

    let payload = (shader.len() - FSSM_HEADER as usize) as u64;
    let code_at = payload - (IDENTITY_DWORDS as u64 + 1) * DWORD as u64;
    assert_eq!(
        at(&shader, record, payload),
        truncated("code", payload, code_at.abs_diff(payload))
    );
    assert_eq!(
        at(&shader, record + 8, u64::MAX),
        truncated("code", code_at, u64::MAX)
    );
    let slot = FSSM_HEADER as usize + STAGE_SLOTS_AT as usize + PIXEL_SLOT * 8;
    assert_eq!(
        at(&shader, slot, u64::MAX - 3),
        truncated("code offset", u64::MAX - 3, 8)
    );
    assert_eq!(
        at(&shader, slot, payload - 8),
        truncated("code size", payload, 8)
    );
}

#[test]
fn the_layout_is_the_one_the_titles_shaders_have() {
    // The builders above use the reader's constants, so a changed constant
    // would change both: these are the values read off real shaders.
    assert_eq!(
        (XDAT_PACKED_SHADER, XBCH_VERSION, FSSM_VERSION, VOP3_NOP),
        (0x0d, 3, 0x101, 0x180)
    );
    assert_eq!((STAGE_SLOTS_AT, STAGE_SLOTS, QWORD), (8, 12, 8));
    assert_eq!(NO_STAGE, 0xdead_beef_dead_beef);
    assert_eq!((XBCH_PACKED_AT, XBCH_UNPACKED_AT, XBCH_HEADER), (8, 16, 24));
    assert_eq!((FSSM_SIZE_AT, FSSM_HEADER, PROGRAM_HEADER), (8, 16, 24));
    assert_eq!((DXBC_SIZE_AT, DXBC_PARTS_AT, PART_HEADER), (24, 28, 8));
    assert_eq!((XDAT_HEADER, XDAT_ROW, PROGRAM_TAG_AT), (12, 12, 8));
    assert_eq!((SECOND_DWORD, THIRD_DWORD, LITERAL), (4, 8, 255));
}

#[test]
fn each_tables_sizes_bound_what_is_read() {
    let good = || container(&[ENDPGM]);
    let truncated = |what, read: Result<ConsoleShader, ContainerError>| match read {
        Err(ContainerError::Truncated { what: named, .. }) => assert_eq!(named, what),
        other => panic!("{what}: {other:?}"),
    };
    let len = good().len() as u32;
    // The container's own size ends it, whatever bytes follow.
    // The part after the DXIL part is 12 bytes and its header: one byte
    // more off the size cuts the DXIL part.
    let cut = PART_HEADER as u32 + 12 + 1;
    let mut longer = with_dword(good(), b"DXBC", DXBC_SIZE_AT as usize, len - cut);
    longer.extend([0; 64]);
    truncated("DXIL part", read(&longer));
    truncated(
        "container",
        read(&with_dword(good(), b"DXBC", DXBC_SIZE_AT as usize, len + 1)),
    );
    // A part's offset and size, a row's offset and size, the packed size.
    let first_part = DXBC_PARTS_AT as usize + 4;
    truncated(
        "part tag",
        read(&with_dword(good(), b"DXBC", first_part, len)),
    );
    truncated("DXIL part", read(&with_dword(good(), b"DXIL", 4, len)));
    let row = (XDAT_HEADER + XDAT_ROW) as usize; // the packed shader's row
    for field in [SECOND_DWORD, THIRD_DWORD] {
        let bytes = with_dword(good(), b"XDAT", row + field as usize, len);
        truncated("packed shader block", read(&bytes));
    }
    let block = xbch(&fssm(&[PIXEL_SLOT], &code(&[ENDPGM])), 0);
    let packed = block.len() as u32 - XBCH_HEADER as u32;
    let packed_at = XBCH_PACKED_AT as usize;
    truncated(
        "packed shader",
        read(&with_dword(good(), b"XBCH", packed_at, packed + 1)),
    );
    // One byte short, the stream is cut, though the block holds the byte.
    assert!(matches!(
        read(&with_dword(good(), b"XBCH", packed_at, packed - 1)),
        Err(ContainerError::Inflate { .. })
    ));
    // A row's size ends its block, whatever bytes follow it in the part.
    let size = XBCH_HEADER as u32 + packed - 1;
    truncated(
        "packed shader",
        read(&with_dword(
            good(),
            b"XDAT",
            row + THIRD_DWORD as usize,
            size,
        )),
    );
    // A part's size ends the part: here after its rows, before the blocks
    // they name, which the container still holds.
    let rows = (PROGRAM_HEADER + XDAT_HEADER + 3 * XDAT_ROW) as u32;
    let cut = with_dword(good(), b"DXIL", 4, rows);
    truncated("packed shader block", read(&cut));
}

#[test]
fn a_report_names_the_stage_the_size_and_what_stops_the_program() {
    assert_eq!(
        report(&container(&[NOP, ENDPGM]), true),
        (
            "hardware stage 5, 2 dwords, 2 instructions lowered, runs whole".to_string(),
            Some("survey: hardware stage 5, 2 dwords, 2 instructions reached".to_string())
        )
    );
    // The survey line names the stop whole and goes on past it.
    assert_eq!(
        report(&container(&[FLOAT_EXP, ENDPGM]), true),
        (
            "hardware stage 5, 2 dwords, 0 instructions lowered, stops at: v_exp_f32_e32 x1"
                .to_string(),
            Some(
                "survey: hardware stage 5, 2 dwords, 2 instructions reached | first stops: \
                 dword 0: v_exp_f32_e32 v0, v1: opcode not run by the reference interpreter | \
                 stops: v_exp_f32_e32 x1"
                    .to_string()
            )
        )
    );
    // A container that is not read has no program to survey.
    assert_eq!(
        report(b"DXB", true),
        (
            "not read: container tag: needs 0x4 bytes at offset 0x0, past the end".to_string(),
            None
        )
    );
    // Not asked for: the same first line, and no survey is made.
    assert_eq!(
        report(&container(&[FLOAT_EXP, ENDPGM]), false),
        (
            "hardware stage 5, 2 dwords, 0 instructions lowered, stops at: v_exp_f32_e32 x1"
                .to_string(),
            None
        )
    );
}

#[test]
fn a_pipelines_draw_entries_are_made_or_say_why_not() {
    let shader = container(&[NOP, ENDPGM]);
    let one = [ColourFormat::Abgr32];
    assert_eq!(
        report_of(&shader, &shader, &one),
        "draw entries: vertex made, pixel made"
    );
    // A pixel entry draws to at most seven targets.
    let line = report_of(&shader, &shader, &[ColourFormat::R32; 8]);
    assert!(
        line.starts_with("draw entries: vertex made, pixel not made: "),
        "{line}"
    );
    let line = report_of(b"DXBC", &shader, &one);
    assert!(
        line.starts_with("draw entries: vertex not read: "),
        "{line}"
    );
    assert!(line.ends_with(", pixel made"), "{line}");
}

#[test]
fn each_draw_entry_keeps_its_programs_stop_table() {
    let stopping = container(&[FLOAT_EXP, ENDPGM]);
    let whole = container(&[NOP, ENDPGM]);
    let (vertex, pixel) = draw_entries(&stopping, &whole, &[ColourFormat::Abgr32]);
    let (vertex, pixel) = (vertex.unwrap(), pixel.unwrap());
    let refused =
        |stop: &Stop| matches!(stop, Stop::Program(e) if e.to_string().contains("v_exp_f32_e32"));
    assert!(!vertex.stops.is_empty(), "{:?}", vertex.stops);
    assert!(vertex.stops.iter().all(refused), "{:?}", vertex.stops);
    assert!(pixel.stops.is_empty());
    assert!(!vertex.hlsl.is_empty() && !pixel.hlsl.is_empty());
}

fn report_of(vertex: &[u8], pixel: &[u8], targets: &[ColourFormat]) -> String {
    let (vertex, pixel) = draw_entries(vertex, pixel, targets);
    draw_line(&vertex, &pixel)
}
