//! Containers built here field by field, in the shape the title's have:
//! no game bytes (DATA-RULES.md).

use super::testcontainer::*;
use super::*;
use crate::lower;
use anaconda_pipeline::dxbc::{CONTAINER_SIZE_AT, PART_COUNT_AT, PART_HEADER};
use anaconda_pipeline::launch::{
    LaunchRefusal, SlotMask, Source, SourceKind, StageMap, WriteSlots, NO_SLOTS_NAMED,
    WRITE_SLOTS_HEAP,
};
use anaconda_rdna::decode;
use anaconda_wave::image::{Load, LoadBase, Step, Word};
use std::sync::Arc;

/// A record long enough for its decoded fields and its tables' counts.
const FILLED_RECORD_BYTES: usize = 0x60;

/// `s_nop 0`.
const NOP: u32 = 0xbf80_0000;
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// `v_frexp_mant_f16_e32 v0, v1`, which the interpreter refuses.
const REFUSED: u32 = 0x7e00_b301;
/// Bytes of the stage record before the code in the test shaders: the
/// title's records are longer than the two fields read.
const RECORD_BYTES: usize = 0x40;
const STEP_LIMIT: u32 = 16;

/// An unpacked shader whose `slots` each name the one stage record, which
/// names `code`.
fn fssm(slots: &[usize], code: &[u8]) -> Vec<u8> {
    fssm_with(slots, &[0; RECORD_BYTES], code, &[])
}

/// A container shaped like the title's around the unpacked `shader`:
/// other parts and blocks on both sides of the ones read.
fn container_of(shader: &[u8]) -> Vec<u8> {
    container_with_psv0(shader, &[1; 20])
}

fn container(program: &[u32]) -> Vec<u8> {
    container_of(&fssm(&[PIXEL_STAGE], &code(program)))
}

/// `container`, its stage record marked `mark` where one of a program for
/// waves of 32 lanes holds [`WAVE_32_MARK`].
fn marked(container: &[u8], mark: u32) -> Vec<u8> {
    let dxil = part(container, DXIL_TAG, "").unwrap().unwrap();
    let rows = block_rows(dxil).unwrap();
    let packed = block(dxil, rows, XDAT_PACKED_SHADER, "");
    let mut shader = unpack(packed.unwrap().unwrap()).unwrap();
    let at = FSSM_HEADER + RECORD_AT + USER_SGPRS_AT;
    let field = u32_at(&shader, at, "").unwrap();
    put(&mut shader, at, field & !LOW_HALF | mark);
    let psv0 = part(container, PSV0_TAG, "").unwrap().unwrap();
    container_with_psv0(&shader, psv0)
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
    let code_at = (RECORD_AT as usize + RECORD_BYTES) as u32;
    assert_eq!(
        shader,
        ConsoleShader {
            hardware_stage: PIXEL_STAGE,
            identity: identity(),
            program: program.to_vec(),
            evidence: Evidence {
                record: bytes(&[code_at, 0, code(&program).len() as u32, 0])
                    .into_iter()
                    .chain([0; RECORD_BYTES - RECORD_HEAD as usize])
                    .collect(),
                user_sgpr_table: Ok(vec![]),
                second_table: Ok(vec![]),
                same_in_all: Ok(Some(vec![7; 16])),
                psv0: Ok(Some(vec![1; 20])),
                isg1: Ok(Some(vec![3; 8])),
                osg1: Ok(Some(vec![4; 6])),
            },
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
    let program_tag = PART_HEADER + PROGRAM_TAG_AT as usize;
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

    let shader = fssm(&[PIXEL_STAGE], &code(&[ENDPGM]));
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
    let shader = fssm(&[PIXEL_STAGE], &code(&[ENDPGM]));
    let block = xbch(&shader, shader.len() as u64);
    let part = dxil(&[(XDAT_PACKED_SHADER, &block)]);
    assert_eq!(
        read(&dxbc(&[(&PSV0_TAG.to_le_bytes(), &part)])),
        Err(ContainerError::Missing("DXIL part"))
    );
    let part = dxil(&[(XDAT_SAME_IN_ALL, &block)]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        Err(ContainerError::Missing("packed shader block"))
    );
    let part = dxil(&[(XDAT_PACKED_SHADER, &block), (XDAT_PACKED_SHADER, &block)]);
    assert_eq!(
        read(&dxbc(&[(b"DXIL", &part)])),
        unexpected("a second row of a block's type", 1)
    );
}

#[test]
fn a_packed_shader_must_inflate_to_exactly_its_declared_size() {
    let shader = fssm(&[PIXEL_STAGE], &code(&[ENDPGM]));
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
    let read_code = |code: &[u8]| read(&container_of(&fssm(&[PIXEL_STAGE], code)));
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
    let shader = fssm(&[PIXEL_STAGE], &code(&[ENDPGM]));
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
    let slot = FSSM_HEADER as usize + STAGE_SLOTS_AT as usize + PIXEL_STAGE * 8;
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
    assert_eq!((XDAT_HEADER, XDAT_ROW, PROGRAM_TAG_AT), (12, 12, 8));
    assert_eq!((SECOND_DWORD, THIRD_DWORD, LITERAL), (4, 8, 255));
    assert_eq!(XDAT_SAME_IN_ALL, 0x12);
    assert_eq!(
        (RECORD_HEAD, USER_SGPRS_AT, RECORD_STAGE_AT, VGPRS_AT),
        (0x10, 0x14, 0x40, 0x50)
    );
    let tables = [&USER_SGPR_TABLE, &SECOND_TABLE].map(|t| (t.offset_at, t.count_at));
    assert_eq!(tables, [(0x28, 0x38), (0x30, 0x3c)]);
    assert_eq!(TABLE_ROW_DWORDS, 5);
    assert_eq!(
        (PIXEL_STAGE, EXPORT_PATCH_DWORDS_AT, EXPORT_TABLE_AT),
        (5, 0x19c, 0x1a0)
    );
    assert_eq!(
        (
            EXPORT_TARGETS,
            EXPORT_SLOT_BYTES,
            EXPORT_FORMATS,
            EXPORT_SNIPPET_BYTES
        ),
        (8, 0x194, 10, 0x28)
    );
    // A slot is its offset and its snippets; the table ends at 0xe40.
    assert_eq!(
        EXPORT_SLOT_BYTES,
        SECOND_DWORD + EXPORT_FORMATS * EXPORT_SNIPPET_BYTES
    );
    assert_eq!(EXPORT_TABLE_AT + EXPORT_TARGETS * EXPORT_SLOT_BYTES, 0xe40);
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
    let mut longer = with_dword(good(), b"DXBC", CONTAINER_SIZE_AT, len - cut);
    longer.extend([0; 64]);
    truncated("DXIL part", read(&longer));
    truncated(
        "container",
        read(&with_dword(good(), b"DXBC", CONTAINER_SIZE_AT, len + 1)),
    );
    // A part's offset and size, a row's offset and size, the packed size.
    let first_part = PART_COUNT_AT + 4;
    truncated(
        "part header",
        read(&with_dword(good(), b"DXBC", first_part, len)),
    );
    truncated("DXIL part", read(&with_dword(good(), b"DXIL", 4, len)));
    let row = (XDAT_HEADER + XDAT_ROW) as usize; // the packed shader's row
    for field in [SECOND_DWORD, THIRD_DWORD] {
        let bytes = with_dword(good(), b"XDAT", row + field as usize, len);
        truncated("packed shader block", read(&bytes));
    }
    let block = xbch(&fssm(&[PIXEL_STAGE], &code(&[ENDPGM])), 0);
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
    let evidence = |program: &[u32]| evidence_line(&read(&container(program)).unwrap());
    assert_eq!(
        report(&container(&[NOP, ENDPGM]), true),
        (
            "hardware stage 5, 2 dwords, 2 instructions lowered, runs whole".to_string(),
            vec![
                "survey: hardware stage 5, 2 dwords, 2 instructions reached".to_string(),
                evidence(&[NOP, ENDPGM])
            ]
        )
    );
    // The survey line names the stop whole and goes on past it.
    assert_eq!(
        report(&container(&[REFUSED, ENDPGM]), true),
        (
            "hardware stage 5, 2 dwords, 0 instructions lowered, stops at: v_frexp_mant_f16_e32 x1"
                .to_string(),
            vec![
                "survey: hardware stage 5, 2 dwords, 2 instructions reached | first stops: \
                 dword 0: v_frexp_mant_f16_e32 v0, v1: opcode not run by the reference interpreter | \
                 stops: v_frexp_mant_f16_e32 x1"
                    .to_string(),
                evidence(&[REFUSED, ENDPGM])
            ]
        )
    );
    // A container that is not read has no program to survey.
    assert_eq!(
        report(b"DXB", true),
        (
            "not read: container tag: needs 0x4 bytes at offset 0x0, past the end".to_string(),
            vec![]
        )
    );
    // Not asked for: the program is not lowered, so nothing is said of its
    // stops, and no survey is made.
    assert_eq!(
        report(&container(&[REFUSED, ENDPGM]), false),
        (
            "hardware stage 5, 2 dwords".to_string(),
            vec![evidence(&[REFUSED, ENDPGM])]
        )
    );
}

#[test]
fn a_stop_for_how_an_instruction_is_written_names_its_first_ones_words() {
    /// `s_cbranch_scc1` past the next three dwords.
    const OVER_3: u32 = 0xbf85_0003;
    let program = [
        // `s_load_dwordx4 s[4:7], s[0:1], null`, which is served: only what
        // the wave holds stops it.
        0xf408_0100,
        0xfa00_0000,
        OVER_3,
        // `v_permlanex16_b32 v1, v0, s0, s1` and then of v2, with op_sel's
        // bit 2, for which llvm-mc prints nothing.
        0xd778_2001,
        0x0004_0100,
        ENDPGM,
        OVER_3,
        0xd778_2002,
        0x0004_0100,
        ENDPGM,
        OVER_3,
        // An image sample of texels, not of the unit square.
        0xf080_1308,
        0x0081_0b02,
        ENDPGM,
        REFUSED,
    ];
    let (line, _) = report(&container(&program), true);
    let stops = line.split_once("stops at: ").unwrap().1;
    assert_eq!(
        stops,
        "image_sample x1 [image_sample v[11:12], v[2:3], s[4:11], s[16:19] dmask:0x3 \
         dim:SQ_RSRC_IMG_2D unorm (0xf0801308 0x00810b02)] s_load_dwordx4 x4 \
         v_frexp_mant_f16_e32 x1 v_permlanex16_b32 (modifier not applied: op_sel) x2 \
         [v_permlanex16_b32 v1, v0, s0, s1 (0xd7782001 0x00040100)]"
    );
}

#[test]
fn a_pipelines_draw_entries_are_made_or_say_why_not() {
    let shader = container(&[NOP, ENDPGM]);
    let pixel = patched_pixel(1);
    let one = [ColourFormat::Abgr32];
    assert_eq!(
        report_of(&shader, &pixel, &one),
        "draw entries: vertex made (runs whole), pixel made (runs whole)"
    );
    // Each made entry names what stops its program, counted by its stop
    // table, which has a row for each place the lane form stops.
    let stopping = container(&[REFUSED, ENDPGM]);
    assert_eq!(
        report_of(&stopping, &pixel, &one),
        "draw entries: vertex made (stops at: v_frexp_mant_f16_e32 x2), pixel made (runs whole)"
    );
    // A pixel entry draws to at most seven targets.
    let line = report_of(&shader, &patched_pixel(8), &[ColourFormat::R32; 8]);
    assert!(
        line.starts_with("draw entries: vertex made (runs whole), pixel not made: "),
        "{line}"
    );
    let line = report_of(b"DXBC", &pixel, &one);
    assert!(
        line.starts_with("draw entries: vertex not read: "),
        "{line}"
    );
    assert!(line.ends_with(", pixel made (runs whole)"), "{line}");
    // A pixel shader whose export is not patched is read but not patched.
    assert_eq!(
        report_of(&shader, &shader, &one),
        "draw entries: vertex made (runs whole), pixel not patched: export patch length: needs 0x4 bytes \
         at offset 0x19c, past the end"
    );
    // A bound target it has no patch for is left unwritten.
    assert_eq!(
        report_of(&shader, &pixel, &[ColourFormat::R32; 2]),
        "draw entries: vertex made (runs whole), pixel made (runs whole)"
    );
    let (_, made) = draw_entries(
        &shader,
        &pixel,
        &[ColourFormat::R32; 2],
        None,
        StepLimits::BUILT_IN,
    );
    let made = made.unwrap();
    assert_eq!(made.unwritten, [1]);
    assert!(made.hlsl.contains("SV_Target0") && !made.hlsl.contains("SV_Target1"));
}

#[test]
fn a_draw_lowers_its_pixel_with_helper_lanes_and_its_vertex_without() {
    // `s_wqm_b64 exec, exec; v_mov_b32_e32 v1, 7`, then the export.
    let quad = [0xbefe_0a7e, 0x7e02_0287];
    let program = [&quad[..], &shipped_pixel_program()].concat();
    let record = pixel_record_for(1, IDENTITY_DWORDS as u32 + quad.len() as u32);
    let pixel = container_of(&fssm_with(&[PIXEL_STAGE], &record, &code(&program), &[]));
    let vertex = container(&[quad[0], quad[1], ENDPGM]);
    let (vertex, pixel) = draw_entries(
        &vertex,
        &pixel,
        &[ColourFormat::Abgr32],
        None,
        StepLimits::BUILT_IN,
    );
    let (vertex, pixel) = (vertex.unwrap(), pixel.unwrap());
    // The pixel's wave has its lane's quad as helpers (§11.2), so the
    // lane move after `s_wqm` runs there; the vertex's has none. (The stop
    // tables cannot say which: both keep a LANE_NOT_LAUNCHED row, which a
    // wider EXEC would still reach.)
    assert!(pixel.hlsl.contains("static const uint HELPERS_LOW = 14u;"));
    assert!(vertex.hlsl.contains("static const uint HELPERS_LOW = 0u;"));
}

/// The pixel entry of `program` before the shipped pixel's export.
fn pixel_entry_of(program: &[u32]) -> DrawEntry {
    let record = pixel_record_for(1, (IDENTITY_DWORDS + program.len()) as u32);
    let program = [program, &shipped_pixel_program()].concat();
    let pixel = container_of(&fssm_with(&[PIXEL_STAGE], &record, &code(&program), &[]));
    let targets = [ColourFormat::Abgr32];
    pixel_entry(&pixel, &targets, 0, None, StepLimits::BUILT_IN).unwrap()
}

/// A pixel program that needs its quad and, of 20 attributes or more, has
/// a state past the bound of one: [`RIGHT_OF_ROW`](crate::tests::RIGHT_OF_ROW),
/// `v_mov_b32_e32 vN, v2` to every VGPR, an export of v0 to v3 to every
/// colour target but mrt0 and every parameter, and the four channels of
/// `attributes` attributes read by `v_interp_mov_f32_e32 v2, p0`.
fn large_in_quad(attributes: u32) -> Vec<u32> {
    use anaconda_rdna::{EXP_MRT_LAST, EXP_PARAM_FIRST, EXP_PARAM_LAST};
    let moves = (0..256).map(|reg| 0x7e00_0302 | reg << 17);
    let targets = (1..=EXP_MRT_LAST).chain(EXP_PARAM_FIRST..=EXP_PARAM_LAST);
    let exports = targets.flat_map(|to| [0xf800_000f | u32::from(to) << 4, 0x0302_0100]);
    let channels = (0..attributes * 4).map(|channel| 0xc80a_0002 | channel << 8);
    let program = crate::tests::RIGHT_OF_ROW.into_iter().chain(moves);
    program.chain(exports).chain(channels).collect()
}

#[test]
fn a_pixel_runs_its_whole_quad_only_where_it_needs_it_and_its_state_fits() {
    use crate::tests::RIGHT_OF_ROW;
    let held = |entry: &DrawEntry| {
        let lanes = [1, 4].map(|n| format!("static const uint HELD = {n}u;"));
        let held = lanes.map(|line| entry.hlsl.contains(&line));
        // The quad form's own stop is in the table the draw's counts are
        // read by.
        let unread = entry.stop_names().last().unwrap().contains("whose quad");
        assert_eq!((held[1], held[0]), (unread, !unread));
        // These take in no I or J: only the quad's EXEC is assumed.
        assert_eq!(entry.launch_assumed(), held[1]);
        if held[1] {
            4
        } else {
            1
        }
    };
    assert_eq!(held(&pixel_entry_of(&[NOP])), 1);
    assert_eq!(held(&pixel_entry_of(&RIGHT_OF_ROW)), 4);
    assert_eq!(held(&pixel_entry_of(&large_in_quad(0))), 4);
    let past = pixel_entry_of(&large_in_quad(20));
    assert_eq!(held(&past), 1, "its state is past the bound");
}

#[test]
fn each_draw_entry_keeps_its_programs_stop_table() {
    let stopping = container(&[REFUSED, ENDPGM]);
    let whole = patched_pixel(1);
    let (vertex, pixel) = draw_entries(
        &stopping,
        &whole,
        &[ColourFormat::Abgr32],
        None,
        StepLimits::BUILT_IN,
    );
    let (vertex, pixel) = (vertex.unwrap(), pixel.unwrap());
    let refused = |stop: &Stop| matches!(stop, Stop::Program(e) if e.to_string().contains("v_frexp_mant_f16_e32"));
    assert!(!vertex.stops.is_empty(), "{:?}", vertex.stops);
    assert!(vertex.stops.iter().all(refused), "{:?}", vertex.stops);
    assert!(pixel.stops.is_empty());
    assert!(!vertex.hlsl.is_empty() && !pixel.hlsl.is_empty());
}

#[test]
fn each_draw_entry_carries_its_launch_pair_or_why_not_and_its_stop_slots() {
    let code = code(&[REFUSED, ENDPGM]);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let vertex = container_of(&fssm_with(&[VERTEX_SLOT], &record, &code, &tail));
    let (vertex, pixel) = draw_entries(
        &vertex,
        &patched_pixel(1),
        &[ColourFormat::Abgr32],
        None,
        StepLimits::BUILT_IN,
    );
    let (vertex, pixel) = (vertex.unwrap(), pixel.unwrap());
    assert_eq!(
        vertex.user_sgprs,
        Ok(StageMap {
            user_sgprs: 10,
            sources: vec![Source {
                first: 8,
                kind: SourceKind::View { parameter: 0 }
            }]
        })
    );
    // The test pixel record names no row: no SGPR.
    let sources = pixel.user_sgprs.clone().map(|map| map.sources);
    assert_eq!(sources, Ok(Vec::new()));
    // A table that runs past the payload is not read.
    let (mut record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    put(&mut record, USER_SGPR_TABLE.count_at, 3);
    let unread = container_of(&fssm_with(&[VERTEX_SLOT], &record, &code, &tail));
    let (unread, _) = draw_entries(
        &unread,
        &patched_pixel(1),
        &[ColourFormat::Abgr32],
        None,
        StepLimits::BUILT_IN,
    );
    assert_eq!(unread.unwrap().user_sgprs, Err(LaunchRefusal::NotRead));
    // The stops buffer's dwords are the lowered program's.
    let lowered = crate::lower_lane(&[REFUSED, ENDPGM], VERTEX_STEP_LIMIT);
    assert!(!vertex.stops.is_empty());
    assert_eq!(vertex.stop_slots(), lowered.draw_stop_slots());
    assert_eq!(pixel.stop_slots(), 2, "the step limit and no meaning");
    // And its names, one a slot.
    let names = crate::draw_stop_names(lowered.stops());
    assert_eq!(vertex.stop_names(), names);
    assert_eq!(names.len(), vertex.stop_slots());
    assert_eq!(pixel.stop_names(), crate::draw_stop_names(&[]));
}

/// Vertex containers, pixel containers and target formats.
type Pairs = (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<Vec<ColourFormat>>);

/// Vertex containers, pixel containers and target formats whose pairs
/// make and refuse entries in each way the tests above show.
fn pairs_corpus() -> Pairs {
    let stopping = code(&[REFUSED, ENDPGM]);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &stopping);
    let launched = container_of(&fssm_with(&[VERTEX_SLOT], &record, &stopping, &tail));
    // `s_wqm_b64 exec, exec; v_mov_b32_e32 v1, 7`, then the export.
    let quad = [0xbefe_0a7e, 0x7e02_0287];
    let program = [&quad[..], &shipped_pixel_program()].concat();
    let record = pixel_record_for(1, IDENTITY_DWORDS as u32 + quad.len() as u32);
    let helpers = container_of(&fssm_with(&[PIXEL_STAGE], &record, &code(&program), &[]));
    let vertices = vec![
        container(&[NOP, ENDPGM]),
        container(&[REFUSED, ENDPGM]),
        container(&[quad[0], quad[1], ENDPGM]),
        launched,
        b"DXBC".to_vec(),
    ];
    let pixels = vec![
        patched_pixel(1),
        patched_pixel(8),
        container(&[NOP, ENDPGM]),
        helpers,
        b"DXBC".to_vec(),
    ];
    let targets = vec![
        vec![ColourFormat::Abgr32],
        vec![ColourFormat::Abgr16Float],
        vec![ColourFormat::R32; 2],
        vec![ColourFormat::R32; 8],
    ];
    (vertices, pixels, targets)
}

#[test]
fn one_vertex_half_serves_every_pixel_it_is_paired_with() {
    // The api lowers each half once and pairs them (run 135): that must
    // make what lowering the pair whole makes, entry for entry.
    let (vertices, pixels, targets) = pairs_corpus();
    // The layout goes to the vertex half alone, whichever one is bound.
    let layouts: [Option<InputLayout>; 3] =
        [None, Some(Ok(Vec::new())), Some(Err("refused".to_string()))];
    for layout in &layouts {
        for vertex in &vertices {
            let (vertex_half, handed_on) =
                vertex_entry(vertex, layout.as_ref(), StepLimits::BUILT_IN);
            for pixel in &pixels {
                for targets in &targets {
                    let whole = draw_entries(
                        vertex,
                        pixel,
                        targets,
                        layout.as_ref(),
                        StepLimits::BUILT_IN,
                    );
                    let pixel_half =
                        pixel_entry(pixel, targets, 0, handed_on.clone(), StepLimits::BUILT_IN);
                    assert_eq!(whole, (vertex_half.clone(), pixel_half));
                }
            }
        }
    }
}

fn report_of(vertex: &[u8], pixel: &[u8], targets: &[ColourFormat]) -> String {
    let (vertex, pixel) = draw_entries(vertex, pixel, targets, None, StepLimits::BUILT_IN);
    draw_line(vertex.as_ref(), pixel.as_ref())
}

/// The slot the title's vertex shaders use.
const VERTEX_SLOT: usize = 4;
/// A pixel record through its export table.
const PIXEL_RECORD_BYTES: usize = (EXPORT_TABLE_AT + EXPORT_TARGETS * EXPORT_SLOT_BYTES) as usize;
/// The test pixel records' patch length, in dwords: any up to a snippet's.
const PATCH_DWORDS: usize = 4;

#[test]
fn the_user_sgpr_count_leaves_out_the_records_top_byte() {
    // A third of the vertex records seen hold 0x04XX0004 here: the count is
    // the low byte of the high half only.
    let code = code(&[ENDPGM]);
    let (mut record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    put(&mut record, USER_SGPRS_AT, 0x0409_0004);
    let shader = evidence_of(&record, &code, &tail).unwrap();
    assert_eq!(shader.evidence.user_sgprs(), Ok(9));
    assert!(
        evidence_line(&shader).contains("+0x14=04090004"),
        "the raw field stays in the line"
    );
}

fn evidence_of(record: &[u8], code: &[u8], tail: &[u8]) -> Result<ConsoleShader, ContainerError> {
    read(&container_of(&fssm_with(
        &[PIXEL_STAGE],
        record,
        code,
        tail,
    )))
}

#[test]
fn the_record_gives_its_verified_fields_and_its_tables_rows() {
    let code = code(&[ENDPGM]);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let shader = evidence_of(&record, &code, &tail).unwrap();
    let evidence = &shader.evidence;
    assert_eq!(evidence.record.len(), FILLED_RECORD_BYTES);
    assert_eq!(
        &evidence.record[RECORD_HEAD as usize..],
        &record[RECORD_HEAD as usize..]
    );
    assert_eq!(evidence.record_stage(), Ok(5));
    assert_eq!(evidence.user_sgprs(), Ok(10));
    assert_eq!(evidence.vgprs(), Ok(3));
    assert_eq!(evidence.user_sgpr_table, Ok(vec![ROW]));
    assert_eq!(evidence.second_table, Ok(vec![SECOND_ROW]));
    // A pixel record this short has no export table.
    let line = evidence_line(&shader);
    assert!(
        line.starts_with(
            "evidence: record 0x60 bytes, hardware stage 5, user SGPRs 10, VGPRs 3, \
             nonzero dwords: +0x14=000a0000 +0x28="
        ),
        "{line}"
    );
    assert!(line.contains(" +0x40=00020105 +0x50=00d00003"), "{line}");
    assert!(
        line.contains(
            "; user SGPR table [[00000001, 00000000, 00000002, 00000000, 00000008]]; second table \
             [[00000100, 00000000, 00000000, 00000001, 00000804]]; export patches not read \
             (export patch length: needs 0x4 bytes at offset 0x19c, past the end); block 0x12 \
             0x10 bytes [07070707, 07070707, 07070707, 07070707]; PSV0 0x14 bytes [01010101, \
             01010101, 01010101, 01010101, 01010101]; ISG1 0x8 bytes [03030303, 03030303]; \
             OSG1 0x6 bytes [04040404, 00000404]"
        ),
        "{line}"
    );
    // The head is not repeated as a field.
    assert!(!line.contains(" +0x0="), "{line}");
}

#[test]
fn a_record_too_short_for_a_field_names_the_field() {
    let code = code(&[ENDPGM]);
    // The head alone: the code is read, each field is not.
    let shader = evidence_of(&[0; RECORD_HEAD as usize], &code, &[]).unwrap();
    let evidence = &shader.evidence;
    let truncated = |what, offset| {
        Some(ContainerError::Truncated {
            what,
            offset,
            len: 4,
        })
    };
    assert_eq!(
        evidence.record_stage().err(),
        truncated("record's hardware stage", RECORD_STAGE_AT)
    );
    assert_eq!(
        evidence.user_sgprs().err(),
        truncated("user SGPR count", USER_SGPRS_AT)
    );
    assert_eq!(evidence.vgprs().err(), truncated("VGPR count", VGPRS_AT));
    assert_eq!(
        evidence.user_sgpr_table.clone().err(),
        truncated("user SGPR table count", USER_SGPR_TABLE.count_at)
    );
    assert_eq!(
        evidence.second_table.clone().err(),
        truncated("second table count", SECOND_TABLE.count_at)
    );
    assert_eq!(shader.program, [ENDPGM]);
    let line = evidence_line(&shader);
    assert!(
        line.starts_with(
            "evidence: record 0x10 bytes, hardware stage not read (record's hardware stage: \
             needs 0x4 bytes at offset 0x40, past the end), user SGPRs not read"
        ),
        "{line}"
    );

    // One byte short of each field, then just long enough.
    type Field = fn(&Evidence) -> Option<ContainerError>;
    let fields: [(u64, &str, Field); 5] = [
        (RECORD_STAGE_AT, "record's hardware stage", |e| {
            e.record_stage().err()
        }),
        (USER_SGPRS_AT, "user SGPR count", |e| e.user_sgprs().err()),
        (VGPRS_AT, "VGPR count", |e| e.vgprs().err()),
        (USER_SGPR_TABLE.count_at, "user SGPR table count", |e| {
            e.user_sgpr_table.clone().err()
        }),
        (SECOND_TABLE.count_at, "second table count", |e| {
            e.second_table.clone().err()
        }),
    ];
    for (at, what, field) in fields {
        let len = at as usize + DWORD;
        let short = evidence_of(&vec![0; len - 1], &code, &[]).unwrap();
        assert_eq!(field(&short.evidence), truncated(what, at), "{what}");
        let whole = evidence_of(&vec![0; len], &code, &[]).unwrap();
        assert_eq!(field(&whole.evidence), None, "{what}");
    }
}

#[test]
fn code_inside_or_before_the_records_head_is_refused() {
    let code = code(&[ENDPGM]);
    let record = RECORD_AT;
    for offset in [record + RECORD_HEAD - 1, record, record - 1, 0] {
        let mut shader = fssm(&[PIXEL_STAGE], &code);
        // The code moved: its bytes are still read where the offset points.
        let at = FSSM_HEADER as usize + record as usize;
        shader[at..at + 8].copy_from_slice(&offset.to_le_bytes());
        assert_eq!(
            read(&container_of(&shader)),
            unexpected("code offset, not after the stage record's head", offset),
            "code at {offset:#x}"
        );
    }
    // Right after the head, the record is its head alone.
    let shader = evidence_of(&[0; RECORD_HEAD as usize], &code, &[]).unwrap();
    assert_eq!(shader.evidence.record.len(), RECORD_HEAD as usize);
}

#[test]
fn a_table_past_the_payload_names_the_table_and_one_with_no_rows_is_not_read() {
    let code = code(&[ENDPGM]);
    let (mut record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    // One row more than the tail holds.
    put(&mut record, SECOND_TABLE.count_at, 2);
    let shader = evidence_of(&record, &code, &tail).unwrap();
    let row_bytes = (TABLE_ROW_DWORDS * DWORD) as u64;
    let tail_at = after_code(FILLED_RECORD_BYTES, &code);
    assert_eq!(
        shader.evidence.second_table,
        Err(ContainerError::Truncated {
            what: "second table",
            offset: tail_at + row_bytes,
            len: 2 * row_bytes
        })
    );
    assert_eq!(shader.evidence.user_sgpr_table, Ok(vec![ROW]));
    // No rows: the offset, a slot's unset value as in the title's, is not
    // read.
    put_qword(&mut record, SECOND_TABLE.offset_at, NO_STAGE);
    put(&mut record, SECOND_TABLE.count_at, 0);
    let shader = evidence_of(&record, &code, &tail).unwrap();
    assert_eq!(shader.evidence.second_table, Ok(vec![]));
    put(&mut record, SECOND_TABLE.count_at, 1);
    let shader = evidence_of(&record, &code, &tail).unwrap();
    assert_eq!(
        shader.evidence.second_table,
        Err(ContainerError::Truncated {
            what: "second table",
            offset: NO_STAGE,
            len: row_bytes
        })
    );
}

/// The dwords of the export snippet for `format` in the test pixel
/// records, each distinct.
fn snippet(format: u32) -> [u32; PATCH_DWORDS] {
    std::array::from_fn(|n| 0xbf80_0000 | format << 8 | n as u32)
}

/// A pixel record whose export table writes target 0
/// at dword `at` of `code` with format 4's snippet, and no other target.
fn pixel_record(at: u32) -> Vec<u8> {
    pixel_record_for(1, at)
}

/// A pixel record whose export table writes its first `targets` targets,
/// each at dword `at` of `code`, and no other target.
fn pixel_record_for(targets: u64, at: u32) -> Vec<u8> {
    let mut record = vec![0; PIXEL_RECORD_BYTES];
    put(&mut record, EXPORT_PATCH_DWORDS_AT, PATCH_DWORDS as u32);
    for target in 0..EXPORT_TARGETS {
        let slot = export_slot(target);
        put(
            &mut record,
            slot,
            if target < targets { at } else { NO_PATCH },
        );
        for format in 0..EXPORT_FORMATS {
            put_snippet(&mut record, target, format, &snippet(format as u32));
        }
    }
    record
}

/// `record` with `dwords` as target `target`'s snippet for `format`.
fn put_snippet(record: &mut [u8], target: u64, format: u64, dwords: &[u32]) {
    let snippet_at = export_slot(target) + SECOND_DWORD + format * EXPORT_SNIPPET_BYTES;
    for (n, &dword) in dwords.iter().enumerate() {
        put(record, snippet_at + (n * DWORD) as u64, dword);
    }
}

/// The program the test pixel containers ship: format 4's snippet right
/// after the identity, then the end.
fn shipped_pixel_program() -> Vec<u32> {
    [&snippet(4)[..], &[ENDPGM]].concat()
}

/// A pixel container of [`shipped_pixel_program`] whose first `targets`
/// targets are each patched at the program's first dword.
fn patched_pixel(targets: u64) -> Vec<u8> {
    let record = pixel_record_for(targets, IDENTITY_DWORDS as u32);
    let code = code(&shipped_pixel_program());
    container_of(&fssm_with(&[PIXEL_STAGE], &record, &code, &[]))
}

/// `exp mrt0 v0, v0, v1, v1 done compr vm`: the half floats of two
/// registers.
const EXPORT_COLOUR_HALVES: [u32; 2] = [0xf800_1c0f, 0x0000_0100];
/// `exp mrt0 v0, v1, v2, v3 done vm`.
const EXPORT_COLOUR: [u32; 2] = [0xf800_180f, 0x0302_0100];

#[test]
fn each_bound_target_is_patched_with_its_formats_snippet_and_nothing_else() {
    // The patch in the program's second dword, the identity counted.
    let at = IDENTITY_DWORDS as u32 + 1;
    let program = [&[NOP][..], &snippet(4), &[ENDPGM; 3]].concat();
    let code = code(&program);
    let shader = evidence_of(&pixel_record_for(2, at), &code, &[]).unwrap();
    let patched = |formats: &[ColourFormat]| shader.patched_program(formats);
    let with = |format: u32| [&[NOP][..], &snippet(format), &[ENDPGM; 3]].concat();
    assert_eq!(patched(&[ColourFormat::Abgr32]), Ok(with(9)));
    assert_eq!(patched(&[ColourFormat::R32]), Ok(with(1)));
    // No target bound: the code as shipped.
    assert_eq!(patched(&[]), Ok(program.clone()));
    // Both targets patch the same dwords here: the last bound wins.
    assert_eq!(
        patched(&[ColourFormat::Gr32, ColourFormat::Ar32]),
        Ok(with(3))
    );
    // The shipped code is kept as it is.
    assert_eq!(shader.program, program);

    // A bound target with no patch is left unwritten, and one past the
    // table is refused.
    let three = [ColourFormat::R32; 3];
    assert_eq!(patched(&three), Ok(with(1)));
    assert_eq!(shader.unwritten(3), Ok(vec![2]));
    assert_eq!(shader.unwritten(2), Ok(vec![]));
    let all = [ColourFormat::R32; EXPORT_TARGETS as usize + 1];
    assert_eq!(
        patched(&all),
        Err(ContainerError::Unexpected {
            what: "bound render target count",
            found: EXPORT_TARGETS + 1
        })
    );

    // A format whose snippet is all zeros, and one with a zero dword.
    let mut record = pixel_record_for(2, at);
    put_snippet(&mut record, 1, 9, &[0; PATCH_DWORDS]);
    put_snippet(&mut record, 0, 1, &[0, 0, 0, NOP]);
    let shader = evidence_of(&record, &code, &[]).unwrap();
    let formats = [ColourFormat::R32, ColourFormat::Abgr32];
    assert_eq!(
        shader.patched_program(&formats),
        Err(ContainerError::NoExportSnippet {
            target: 1,
            format: 9
        })
    );
    assert_eq!(
        ContainerError::NoExportSnippet {
            target: 1,
            format: 9
        }
        .to_string(),
        "target 1 has no export snippet for format 9"
    );
    assert_eq!(
        shader.patched_program(&formats[..1]),
        Ok([&[NOP][..], &[0, 0, 0, NOP], &[ENDPGM; 3]].concat())
    );

    // A patch over the identity.
    let first = IDENTITY_DWORDS as u32;
    for over in [first - 1, 0] {
        let shader = evidence_of(&pixel_record(over), &code, &[]).unwrap();
        assert_eq!(
            shader.patched_program(&formats[..1]),
            Err(ContainerError::Unexpected {
                what: "export patch offset",
                found: over.into()
            })
        );
    }
    let shader = evidence_of(&pixel_record(first), &code, &[]).unwrap();
    assert!(shader.patched_program(&formats[..1]).is_ok());

    // A patch that runs past the program, by one dword.
    let past = (code.len() / DWORD - PATCH_DWORDS + 1) as u32;
    let shader = evidence_of(&pixel_record(past), &code, &[]).unwrap();
    assert_eq!(
        shader.patched_program(&formats[..1]),
        Err(ContainerError::Truncated {
            what: "export patch",
            offset: past.into(),
            len: PATCH_DWORDS as u64
        })
    );
    let shader = evidence_of(&pixel_record(past - 1), &code, &[]).unwrap();
    assert!(shader.patched_program(&formats[..1]).is_ok());

    // The length is checked as the evidence checks it.
    let mut record = pixel_record(at);
    put(&mut record, EXPORT_PATCH_DWORDS_AT, 0);
    let shader = evidence_of(&record, &code, &[]).unwrap();
    assert_eq!(
        shader.patched_program(&formats[..1]).err(),
        unexpected_patch(0).err()
    );

    // Another stage's code is not patched.
    let shader = read(&container_of(&fssm_with(
        &[VERTEX_SLOT],
        &pixel_record(at),
        &code,
        &[],
    )))
    .unwrap();
    assert_eq!(shader.patched_program(&formats), Ok(program));
}

#[test]
fn a_pixel_entry_lowers_the_export_its_targets_format_patches_in() {
    let vertex = container(&[NOP, ENDPGM]);
    // Shipped with the half float export, as the title's are.
    let mut record = pixel_record(IDENTITY_DWORDS as u32);
    let half = [NOP, NOP, EXPORT_COLOUR_HALVES[0], EXPORT_COLOUR_HALVES[1]];
    let full = [NOP, NOP, EXPORT_COLOUR[0], EXPORT_COLOUR[1]];
    put_snippet(
        &mut record,
        0,
        ColourFormat::Abgr16Float.field().into(),
        &half,
    );
    put_snippet(&mut record, 0, ColourFormat::Abgr32.field().into(), &full);
    let pixel = container_of(&fssm_with(
        &[PIXEL_STAGE],
        &record,
        &code(&[&half[..], &[ENDPGM]].concat()),
        &[],
    ));
    // The export's flags, as the entry stores them.
    let flags = |compr| {
        let how = anaconda_rdna::Export {
            target: 0,
            enable: 0xf,
            compr,
            done: true,
            vm: true,
        };
        format!("u, {}u);", crate::state::ExportFlags::of(&how))
    };
    let hlsl = |format| {
        draw_entries(&vertex, &pixel, &[format], None, StepLimits::BUILT_IN)
            .1
            .unwrap()
            .hlsl
    };
    let wide = hlsl(ColourFormat::Abgr32);
    assert!(wide.contains(&flags(false)), "{wide}");
    assert!(!wide.contains(&flags(true)), "{wide}");
    let packed = hlsl(ColourFormat::Abgr16Float);
    assert!(packed.contains(&flags(true)), "{packed}");
    assert!(!packed.contains(&flags(false)), "{packed}");
}

/// What this proves (§12.4 step 88): a pixel's record says the size of the
/// wave its lane is of, as a compute program's does, and one that says no
/// known size has no entry.
#[test]
fn a_pixel_entry_is_a_lane_of_the_waves_its_record_marks() {
    let vertex = container(&[NOP, ENDPGM]);
    // Of v2: v0 and v1 hold I and J, which are assumed in themselves.
    let compare = [COMPARE_TO_S3[0], COMPARE_TO_S3[1] + (2 << 9)];
    let pixel_of = |program: &[&[u32]]| {
        let code = code(&[program.concat(), vec![ENDPGM]].concat());
        let record = pixel_record(IDENTITY_DWORDS as u32);
        container_of(&fssm_with(&[PIXEL_STAGE], &record, &code, &[]))
    };
    let whole = pixel_of(&[&compare]);
    let made = |pixel: &[u8]| pixel_entry(pixel, &[], 0, None, StepLimits::BUILT_IN);
    let said = |pixel: &[u8]| report_of(&vertex, pixel, &[]);
    let misaligned = |entry: &DrawEntry| {
        let mut stops = entry.stops.iter().map(Stop::to_string);
        stops.any(|stop| stop.contains("a misaligned SGPR tuple"))
    };
    // In waves of 64 lanes the compare's mask does not start at s3.
    let wide = made(&whole).unwrap();
    assert_eq!((wide.wave, wide.launch_assumed()), (Wave::Wave64, false));
    assert!(misaligned(&wide));
    assert!(!said(&whole).contains("waves of"), "{}", said(&whole));
    let marked_32 = marked(&whole, WAVE_32_MARK);
    let narrow = made(&marked_32).unwrap();
    assert_eq!((narrow.wave, narrow.launch_assumed()), (Wave::Wave32, true));
    assert!(!misaligned(&narrow));
    assert!(
        said(&marked_32).ends_with(", waves of 32 lanes)"),
        "{}",
        said(&marked_32)
    );
    // And so is the wave of its whole quad, where it needs that (§11.7).
    let quad = pixel_of(&[&crate::tests::RIGHT_OF_ROW, &compare]);
    for (quad, wide) in [(marked(&quad, WAVE_32_MARK), false), (quad, true)] {
        let entry = made(&quad).unwrap();
        assert!(entry.stop_names().last().unwrap().contains("whose quad"));
        assert!(entry.launch_assumed());
        assert_eq!(misaligned(&entry), wide);
    }
    assert_eq!(
        made(&marked(&whole, 0x4)),
        Err("not made: marked 0x4, no known wave size".to_string())
    );
}

#[test]
fn a_pixel_record_says_where_each_target_is_patched_and_what_the_code_ships() {
    // The patch in the program's second dword, the identity counted.
    let at = IDENTITY_DWORDS as u32 + 1;
    // Padded, so a patch as long as a snippet still fits.
    let program = [&[NOP][..], &snippet(4), &[ENDPGM; 10]].concat();
    let code = code(&program);
    let shader = evidence_of(&pixel_record(at), &code, &[]).unwrap();
    assert_eq!(
        shader.export_patches(),
        Ok(vec![ExportPatch {
            target: 0,
            at,
            shipped: Some(4)
        }])
    );
    let line = evidence_line(&shader);
    assert!(
        line.contains("; target 0 patched at dword 7, ships format 4; block 0x12"),
        "{line}"
    );
    // The log stops before the table: its snippets are code.
    let length = format!(" +0x19c={PATCH_DWORDS:08x};");
    assert!(line.contains(&length), "{line}");
    let hex = format!("{:08x}", snippet(4)[0]);
    assert!(!line.contains(&hex), "{line}");

    // Code no snippet matches ships none.
    let other = [&[NOP][..], &snippet(10), &[ENDPGM]].concat();
    let shader = evidence_of(&pixel_record(at), &self::code(&other), &[]).unwrap();
    assert_eq!(shader.export_patches().unwrap()[0].shipped, None);

    // A patch that runs past the code, by one dword.
    let past = (code.len() / DWORD - PATCH_DWORDS + 1) as u32;
    let shader = evidence_of(&pixel_record(past), &code, &[]).unwrap();
    assert_eq!(
        shader.export_patches(),
        Err(ContainerError::Truncated {
            what: "export patch",
            offset: past.into(),
            len: PATCH_DWORDS as u64
        })
    );
    let shader = evidence_of(&pixel_record(past - 1), &code, &[]).unwrap();
    assert!(shader.export_patches().is_ok());

    // A patch over the identity is refused, as the draw refuses it.
    let over = IDENTITY_DWORDS as u32 - 1;
    let shader = evidence_of(&pixel_record(over), &code, &[]).unwrap();
    assert_eq!(
        shader.export_patches(),
        Err(ContainerError::Unexpected {
            what: "export patch offset",
            found: over.into()
        })
    );

    // A patch of no dwords, and one longer than a snippet.
    let mut record = pixel_record(at);
    put(&mut record, EXPORT_PATCH_DWORDS_AT, 0);
    let shader = evidence_of(&record, &code, &[]).unwrap();
    assert_eq!(shader.export_patches(), unexpected_patch(0));
    let most = (EXPORT_SNIPPET_BYTES / DWORD as u64) as u32;
    put(&mut record, EXPORT_PATCH_DWORDS_AT, most + 1);
    let shader = evidence_of(&record, &code, &[]).unwrap();
    assert_eq!(shader.export_patches(), unexpected_patch(most + 1));
    put(&mut record, EXPORT_PATCH_DWORDS_AT, most);
    let shader = evidence_of(&record, &code, &[]).unwrap();
    assert!(shader.export_patches().is_ok());

    // A record cut inside the table names what it cut.
    let cut = |len: usize| {
        let shader = evidence_of(&pixel_record(at)[..len], &code, &[]).unwrap();
        match shader.export_patches() {
            Err(ContainerError::Truncated { what, .. }) => what,
            other => panic!("cut to {len:#x}: {other:?}"),
        }
    };
    let snippets_end =
        (EXPORT_TABLE_AT + SECOND_DWORD + EXPORT_FORMATS * EXPORT_SNIPPET_BYTES) as usize;
    assert_eq!(cut(EXPORT_TABLE_AT as usize + 3), "export patch offset");
    assert_eq!(
        cut(snippets_end - EXPORT_SNIPPET_BYTES as usize + PATCH_DWORDS * DWORD - 1),
        "export snippet"
    );
    // The last target's offset.
    assert_eq!(
        cut(PIXEL_RECORD_BYTES - EXPORT_SLOT_BYTES as usize + 3),
        "export patch offset"
    );
    assert_eq!(
        cut(EXPORT_PATCH_DWORDS_AT as usize + 3),
        "export patch length"
    );

    // Another stage's record has no export table, and is logged whole.
    let shader = read(&container_of(&fssm_with(
        &[VERTEX_SLOT],
        &pixel_record(at),
        &code,
        &[],
    )))
    .unwrap();
    assert_eq!(shader.export_patches(), Ok(vec![]));
    assert!(evidence_line(&shader).contains(&hex));
}

fn unexpected_patch(len: u32) -> Result<Vec<ExportPatch>, ContainerError> {
    Err(ContainerError::Unexpected {
        what: "export patch length",
        found: len.into(),
    })
}

#[test]
fn a_container_without_the_kept_parts_or_block_says_so_and_still_reads() {
    let shader = fssm(&[PIXEL_STAGE], &code(&[ENDPGM]));
    let block = xbch(&shader, shader.len() as u64);
    let part = dxil(&[(XDAT_PACKED_SHADER, &block)]);
    let shader = read(&dxbc(&[(b"DXIL", &part)])).unwrap();
    let evidence = &shader.evidence;
    assert_eq!(
        (
            &evidence.same_in_all,
            &evidence.psv0,
            &evidence.isg1,
            &evidence.osg1
        ),
        (&Ok(None), &Ok(None), &Ok(None), &Ok(None))
    );
    let line = evidence_line(&shader);
    assert!(
        line.ends_with("; no block 0x12; no PSV0; no ISG1; no OSG1"),
        "{line}"
    );
    // A second block of the kept type is kept as an error; the program is
    // still read.
    let part = dxil(&[
        (XDAT_PACKED_SHADER, &block),
        (XDAT_SAME_IN_ALL, &[0; 16]),
        (XDAT_SAME_IN_ALL, &[0; 16]),
    ]);
    let shader = read(&dxbc(&[(b"DXIL", &part)])).unwrap();
    assert_eq!(shader.program, [ENDPGM]);
    let second = ContainerError::Unexpected {
        what: "a second row of a block's type",
        found: 2,
    };
    assert_eq!(shader.evidence.same_in_all, Err(second));
    let line = evidence_line(&shader);
    assert!(
        line.contains("; block 0x12 not read (a second row of a block's type is 0x2,"),
        "{line}"
    );
    // A kept part's size past the container names the part.
    let good = container(&[ENDPGM]);
    let len = good.len() as u32;
    let cut = read(&with_dword(good, b"ISG1", 4, len)).unwrap();
    assert!(
        matches!(
            cut.evidence.isg1,
            Err(ContainerError::Truncated {
                what: "ISG1 part",
                ..
            })
        ),
        "{:?}",
        cut.evidence.isg1
    );
    assert_eq!(cut.evidence.osg1, Ok(Some(vec![4; 6])));
    // A part after the DXIL part whose offset runs past the container: the
    // lookup of a part that is not there reaches it, the DXIL lookup not.
    let mut two = dxbc(&[(b"DXIL", &part), (b"PRIV", &[2; 12])]);
    let second_part = PART_COUNT_AT + 2 * DWORD;
    two[second_part..second_part + DWORD].copy_from_slice(&u32::MAX.to_le_bytes());
    let shader = read(&two).unwrap();
    assert!(
        matches!(
            shader.evidence.psv0,
            Err(ContainerError::Truncated {
                what: "part header",
                ..
            })
        ),
        "{:?}",
        shader.evidence.psv0
    );
}

#[test]
fn the_draw_line_says_whether_the_vertex_entry_fetches() {
    assert_eq!(fetch_said(&None), "", "no fetch tried: the line as before");
    let refused = Some(Err(InputRefusal::NoCall));
    assert_eq!(fetch_said(&refused), "; fetch refused: NoCall");
    let plan = Fetch {
        inputs: Vec::new(),
        reads: 0,
    };
    assert_eq!(fetch_said(&Some(Ok(plan))), "; fetches");
}

#[test]
fn a_primitive_shader_gets_a_mesh_entry_and_any_other_stage_none() {
    // exp pos0 v1, v2, v3, v0 done; exp param2 v4, off, off, off.
    let program = [0xf800_08cf, 0x0003_0201, 0xf800_0221, 0x0000_0004, ENDPGM];
    let code = code(&program);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let primitive = container_of(&fssm_with(&[PRIMITIVE_STAGE], &record, &code, &tail));
    let (made, handed_on) = mesh_entry(&primitive, StepLimits::BUILT_IN);
    let made = made.unwrap();
    let lowered = crate::lower_mesh(&program, MESH_STEP_LIMIT);
    assert_eq!(handed_on, Some(vec![2]));
    assert_eq!(made.handed_on, [2]);
    assert_eq!(made.hlsl, crate::assembly(&lowered).unwrap());
    let mesh = made.mesh.as_ref().unwrap();
    assert_eq!(mesh.waves_hlsl, lowered.mesh_waves().unwrap());
    assert_eq!(mesh.wave_dwords, lowered.layout.wave_dwords());
    assert_eq!(made.stops, lowered.stops());
    assert_eq!(made.stop_names(), crate::mesh_stop_names(lowered.stops()));
    assert_eq!(made.stop_slots(), made.stop_names().len());
    assert!(made.stop_slots() > crate::draw::stop_slots(made.stops.len()));
    let launch = read(&primitive).unwrap().evidence.launch_sgprs();
    assert!(launch.is_ok());
    assert_eq!(made.user_sgprs, launch);
    assert_eq!((made.fetch, made.setup), (None, None));
    // The slots its rows name come with its waves; one past 64 Ki
    // descriptors could not be given a region, so its launch is refused.
    let with_rows = |slot_row| {
        let rows = [[3, 0, 1, 0, 8], slot_row];
        let (record, tail) = record_with_rows(FILLED_RECORD_BYTES, &code, &rows);
        let shader = fssm_with(&[PRIMITIVE_STAGE], &record, &code, &tail);
        mesh_entry(&container_of(&shader), StepLimits::BUILT_IN)
            .0
            .unwrap()
    };
    let named = with_rows([3, 16, 1, 0, 0x109]);
    assert!(named.user_sgprs.is_ok(), "{:?}", named.user_sgprs);
    assert_eq!(named.table_slots, [(0, 0), (1, 2)]);
    let past = with_rows([3, 8 << 16, 1, 0, 0x109]);
    assert!(past.user_sgprs.is_err(), "{:?}", past.user_sgprs);
    assert_eq!(past.table_slots, []);
    // Its record would be refused as a vertex shader's.
    assert_eq!(vertex_inputs(&primitive, true), Ok(None));
    assert!(vertex_inputs(&primitive, false).is_err());
    assert_eq!(vertex_inputs(b"DXBC", false), Ok(None), "not read");

    // A vertex shader's container is not a mesh shader's.
    let vertex = container_of(&fssm_with(&[VERTEX_SLOT], &record, &code, &tail));
    let (refused, handed_on) = mesh_entry(&vertex, StepLimits::BUILT_IN);
    assert_eq!(
        refused,
        Err("not made: hardware stage 4, not the primitive stage 8".to_string())
    );
    assert_eq!(handed_on, None);
    let (not_read, handed_on) = mesh_entry(b"DXBC", StepLimits::BUILT_IN);
    assert!(not_read.unwrap_err().starts_with("not read: "));
    assert_eq!(handed_on, None);
    let (vertex, _) = vertex_entry(&vertex, None, StepLimits::BUILT_IN);
    assert_eq!(vertex.unwrap().mesh, None);
}

/// What this proves (§12.4 step 88): a vertex or primitive entry, which
/// runs waves of 64 lanes alone, is not made of a program marked for any
/// other, and the mark of a vertex program that calls a fetch is no size.
#[test]
fn a_vertex_or_primitive_program_marked_for_other_waves_gets_no_entry() {
    let code = code(&[ENDPGM]);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let container = |slot| container_of(&fssm_with(&[slot], &record, &code, &tail));
    let (vertex, primitive) = (container(VERTEX_SLOT), container(PRIMITIVE_STAGE));
    let made = |mark| {
        [
            vertex_entry(&marked(&vertex, mark), None, StepLimits::BUILT_IN),
            mesh_entry(&marked(&primitive, mark), StepLimits::BUILT_IN),
        ]
    };
    for mark in [0, FETCH_MARK] {
        for (entry, handed_on) in made(mark) {
            assert_eq!(entry.unwrap().wave, Wave::Wave64, "{mark:#x}");
            assert!(handed_on.is_some(), "{mark:#x}");
        }
    }
    for mark in [WAVE_32_MARK, WAVE_32_MARK | FETCH_MARK, 0x40] {
        let why = format!(
            "not made: marked {mark:#x}, where a vertex or primitive entry runs waves of 64 \
             lanes alone"
        );
        for refused in made(mark) {
            assert_eq!(refused, (Err(why.clone()), None));
        }
    }
}

/// `s_barrier`.
const BARRIER: u32 = 0xbf8a_0000;
/// `ds_read_b32 v1, v0`, an LDS read.
const LDS_READ: [u32; 2] = [0xd8d8_0000, 0x0100_0000];
/// `ds_nop`, which touches no LDS memory.
const DS_NOP: [u32; 2] = [0xd850_0000, 0];
/// `ds_swizzle_b32 v1, v0 offset:swizzle(BITMASK_PERM, ...)`, which moves
/// data between lanes and runs.
const SWIZZLE: [u32; 2] = [0xd8d4_001f, 0x0100_0000];

#[test]
fn the_threads_a_group_are_read_where_the_public_layout_keeps_them() {
    let one_wave = [64, 1, 1];
    assert_eq!(group_threads(&psv0(PSV0_INFO_SIZE, one_wave)), Ok(one_wave));
    let second = PSV0_INFO_WITH_THREADS as u32;
    assert_eq!(group_threads(&psv0(second, [8, 8, 1])), Ok([8, 8, 1]));
    // An earlier revision holds none.
    assert_eq!(
        group_threads(&psv0(second - 1, one_wave)),
        Err("a PSV0 runtime info of 47 bytes, too short for the threads a group".to_string())
    );
    assert_eq!(
        group_threads(&[1, 0]),
        Err("no PSV0 runtime info size".to_string())
    );
    let whole = psv0(PSV0_INFO_SIZE, one_wave);
    let cut = &whole[..PSV0_INFO_SIZE_BYTES + PSV0_THREADS_AT + 8];
    assert_eq!(
        group_threads(cut),
        Err("a PSV0 part shorter than its runtime info".to_string())
    );
    assert_eq!(
        group_threads(&psv0(PSV0_INFO_SIZE, [64, 0, 1])),
        Err("[64, 0, 1] threads a group".to_string())
    );
}

#[test]
fn a_compute_entry_carries_the_shape_tables_it_reads_from_buffers() {
    // Two instructions an addition, a row each: past the static tables.
    let additions = crate::STATIC_SHAPE_BYTES / 16;
    let program = crate::corpus::compute::many_instances(additions as u32, None);
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let made = compute_entry(
        &compute_container(&program, &one_wave),
        StepLimits::BUILT_IN,
    )
    .unwrap();
    let lowered = crate::lower_compute(&program, COMPUTE_STEP_LIMIT);
    let (image, rows) = lowered.shape_image();
    assert!(rows > 0);
    assert_eq!(
        (made.shape_image.as_slice(), made.shape_rows),
        (image, rows)
    );
}

#[test]
fn a_compute_program_of_one_wave_a_group_gets_its_entry() {
    let program = [SWIZZLE[0], SWIZZLE[1], ENDPGM];
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let made = compute_entry(
        &compute_container(&program, &one_wave),
        StepLimits::BUILT_IN,
    )
    .unwrap();
    let lowered = crate::lower_compute(&program, COMPUTE_STEP_LIMIT);
    assert_eq!(
        made.hlsl,
        lowered
            .compute_waves(anaconda_wave::compute::GROUP_THREADS)
            .unwrap()
    );
    assert_eq!(made.stops, lowered.stops());
    assert_eq!(made.stop_names, crate::draw_stop_names(lowered.stops()));
    assert_eq!(made.wave_dwords, lowered.layout.wave_dwords());
    assert_eq!(made.waves_a_group, 1);
    assert!(!made.lds_assumed && !made.approximate);
    // An instruction whose result is not established (step 131):
    // `s_getpc_b64 s[0:1]`.
    let own_address = compute_container(&[0xbe80_1f00, ENDPGM], &one_wave);
    assert!(entry_as_refused(&own_address).unwrap().approximate);
    assert!(made.shape_image.is_empty(), "small tables stay in the text");
    assert_eq!(made.shape_rows, 0);
    // The filled record's ten user SGPRs and its one row, a root view.
    assert_eq!(made.launch.user_sgprs, 10);
    let view = Source {
        first: 8,
        kind: SourceKind::View { parameter: 0 },
    };
    assert_eq!(made.launch.sources, [view]);
}

#[test]
fn a_group_shared_program_of_one_or_more_waves_gets_its_group_entry() {
    // A barrier, then an LDS read (§12.4 step 35).
    let program = [BARRIER, LDS_READ[0], LDS_READ[1], ENDPGM];
    let lowered = crate::lower_compute(&program, COMPUTE_STEP_LIMIT);
    for (threads, waves) in [(64, 1), (128, 2), (200, 4), (256, 4), (1024, 16)] {
        let psv0 = psv0(PSV0_INFO_SIZE, [threads, 1, 1]);
        let made =
            compute_entry(&compute_container(&program, &psv0), StepLimits::BUILT_IN).unwrap();
        assert_eq!(made.hlsl, lowered.compute_waves(threads as usize).unwrap());
        assert_eq!(made.waves_a_group, waves, "{threads} threads");
        assert!(made.lds_assumed);
        assert!(made.hlsl.contains("groupshared uint lds[LDS_DWORDS];"));
        // Its wide entry, made from what the entry keeps (§12.4 step 46).
        // The record gives each lane 3 VGPRs (step 116).
        let form = GroupForm {
            vgprs: 3,
            ..(threads as usize).into()
        };
        assert_eq!(made.group, form);
        let wide = crate::lower_compute_wide(&program, COMPUTE_STEP_LIMIT);
        assert_eq!(
            compute_entry_wide(&made.program, made.group, made.step_limit),
            Ok(wide.compute_waves(threads as usize).unwrap())
        );
    }
    // A wide entry for more threads than an entry runs together is
    // refused as compute_waves refuses it.
    let wide = crate::lower_compute_wide(&program, COMPUTE_STEP_LIMIT);
    let refused = wide.compute_waves(1025).unwrap_err();
    assert_eq!(
        compute_entry_wide(&program, 1025.into(), COMPUTE_STEP_LIMIT),
        Err(format!("not made: {refused}"))
    );
    assert_eq!(
        refused.to_string(),
        "a compute group of 1025 threads, not 1 to 1024"
    );
    // A barrier alone shares the group but assumes no LDS size.
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let made = compute_entry(
        &compute_container(&[BARRIER, ENDPGM], &one_wave),
        StepLimits::BUILT_IN,
    )
    .unwrap();
    assert!(!made.lds_assumed && made.hlsl.contains("AT_BARRIER"));
    // Groups of more threads than an entry runs together are refused.
    let past = psv0(PSV0_INFO_SIZE, [1025, 1, 1]);
    assert_eq!(
        compute_entry(&compute_container(&program, &past), StepLimits::BUILT_IN),
        Err(ComputeNotMade::GroupShared(
            "[1025, 1, 1] threads a group, more than 1024".to_string()
        ))
    );
}

/// A compute container of `program`, one wave a group, whose user-SGPR
/// table holds `rows` and whose record says `user_sgprs`.
fn compute_container_with_rows(
    program: &[u32],
    user_sgprs: u32,
    rows: &[[u32; TABLE_ROW_DWORDS]],
) -> Vec<u8> {
    let code = code(program);
    let (mut record, tail) = record_with_rows(COMPUTE_RECORD_BYTES, &code, rows);
    put(&mut record, USER_SGPRS_AT, user_sgprs << HIGH_HALF_SHIFT);
    put(&mut record, LAUNCH_WORD_AT, launch_word(user_sgprs, 1, 1));
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &record, &code, &tail);
    container_with_psv0(&shader, &psv0(PSV0_INFO_SIZE, [64, 1, 1]))
}

/// As [`filled_record`], its user-SGPR table holding `rows`.
fn record_with_rows(
    len: usize,
    code: &[u8],
    rows: &[[u32; TABLE_ROW_DWORDS]],
) -> (Vec<u8>, Vec<u8>) {
    let (mut record, _) = filled_record(len, code);
    let row_bytes = (TABLE_ROW_DWORDS * DWORD) as u64;
    put(&mut record, USER_SGPR_TABLE.count_at, rows.len() as u32);
    let second_at = after_code(len, code) + rows.len() as u64 * row_bytes;
    put_qword(&mut record, SECOND_TABLE.offset_at, second_at);
    (
        record,
        bytes(&[rows.concat(), SECOND_ROW.to_vec()].concat()),
    )
}

/// What this proves (§12.4 steps 93 and 104): a vertex or pixel entry is
/// given every region, and the slots its rows name, when they name the table
/// of a root parameter other than 0, that one alone too, or the view heap;
/// with rows of table 0 only, a row of kind 6 beside them too,
/// its text is the one of no row. A slot no region can be given for refuses
/// the launch of a stage that would be wide, and changes nothing of one
/// that is not; rows that name the heap and no slot refuse it too. So too
/// for a pixel run as its whole quad (step 91), one too
/// large for that, and one of waves of 32 lanes (step 88): each keeps its
/// form either way.
#[test]
fn a_draw_entry_is_wide_when_its_rows_name_a_later_table() {
    // v_mov_b32_e32 v0, 0; v_mov_b32_e32 v1, 3: one shape.
    let moves = [0x7e00_0280, 0x7e02_0283];
    let in_quad = [&moves[..], &crate::tests::RIGHT_OF_ROW].concat();
    let large = [&moves[..], &large_in_quad(20)].concat();
    let row = |parameter: u32, slot: u32, sgpr: u32| [3, slot * 8, 1, 0, parameter << 8 | sgpr];
    const HEAP: [u32; TABLE_ROW_DWORDS] = [5, 0, 1, 0, 9];
    for (stage, program, mark, lanes, held) in [
        (VERTEX_SLOT, &moves[..], 0, 64, 1),
        (PIXEL_STAGE, &moves, 0, 64, 1),
        (PIXEL_STAGE, &moves, WAVE_32_MARK, 32, 1),
        (PIXEL_STAGE, &in_quad, 0, 64, 4),
        (PIXEL_STAGE, &in_quad, WAVE_32_MARK, 32, 4),
        (PIXEL_STAGE, &large, 0, 64, 1),
    ] {
        let code = code(&[program, &[ENDPGM]].concat());
        let made = |rows: &[_]| {
            let (mut record, tail) = record_with_rows(PIXEL_RECORD_BYTES, &code, rows);
            put(&mut record, EXPORT_PATCH_DWORDS_AT, PATCH_DWORDS as u32);
            let container = container_of(&fssm_with(&[stage], &record, &code, &tail));
            let container = marked(&container, mark);
            let entry = match stage {
                PIXEL_STAGE => pixel_entry(&container, &[], 0, None, StepLimits::BUILT_IN),
                _ => vertex_entry(&container, None, StepLimits::BUILT_IN).0,
            };
            let entry = entry.unwrap();
            for constant in [format!("LANES = {lanes}u"), format!("HELD = {held}u")] {
                let line = format!("static const uint {constant};");
                assert!(entry.hlsl.contains(&line), "{line} {rows:?}");
            }
            entry
        };
        let regions = |entry: &DrawEntry| {
            let declared = |register: &&u8| entry.hlsl.contains(&format!("(t{register})"));
            crate::READ_MEMORY_REGISTERS.iter().filter(declared).count()
        };
        let narrow = made(&[]);
        assert_eq!((regions(&narrow), &narrow.table_slots[..]), (2, &[][..]));
        assert!(!narrow.hlsl.contains("shape_args["), "{}", narrow.hlsl);
        let first = made(&[row(0, 0, 8), row(0, 5, 8)]);
        assert!(first
            .user_sgprs
            .as_ref()
            .is_ok_and(|map| map.sources.len() == 1));
        assert!(first.hlsl == narrow.hlsl, "rows of table 0 change the text");
        assert_eq!(first.table_slots, []);
        let sampler_heap = made(&[row(0, 0, 8), [6, 0, 1, 0, 9]]);
        assert!(sampler_heap.hlsl == narrow.hlsl, "a row of kind 6");
        for (rows, slots) in [
            (&[row(0, 0, 8), row(1, 2, 9)][..], &[(0, 0), (1, 2)][..]),
            (&[row(1, 2, 9)], &[(1, 2)]),
            (&[row(0, 0, 8), HEAP], &[(0, 0)]),
        ] {
            let wide = made(rows);
            assert!(wide.user_sgprs.is_ok(), "{:?}", wide.user_sgprs);
            assert_eq!((regions(&wide), &wide.table_slots[..]), (8, slots));
            assert!(wide.hlsl.contains("shape_args["), "{}", wide.hlsl);
        }
        const PAST: u32 = 1 << 16;
        let past = made(&[row(0, 0, 8), row(1, PAST, 9)]);
        let refused = LaunchRefusal::Reserved {
            dword: 1,
            value: PAST * 8,
        };
        assert_eq!(past.user_sgprs, Err(refused));
        assert_eq!(past.table_slots, []);
        assert!(past.hlsl == narrow.hlsl, "a refused stage's text");
        assert_eq!(made(&[row(0, PAST, 8)]), made(&[row(0, 0, 8)]));
        let heap_alone = made(&[HEAP]);
        let refused = Err(LaunchRefusal::HeapWithoutTable);
        assert_eq!(heap_alone.user_sgprs, refused);
        assert!(heap_alone.hlsl == narrow.hlsl, "a refused stage's text");
    }
}

/// The wide draw entries of a program that loads, its rows naming also `row`:
/// a vertex's, one that stores too, a pixel's and a mesh shader's, each with
/// the text its waves run.
fn wide_entries(row: [u32; TABLE_ROW_DWORDS]) -> [(DrawEntry, String); 4] {
    // s_load_dwordx4 s[0:3], s[8:9], 0x20; buffer_load_dword v8, v1, s[0:3],
    // 0 offen; and a store through the same V#.
    let loads = [0xf408_0004, 0xfa00_0020, 0xe030_1000, 0x8000_0801];
    let stores = [&loads[..], &STORE_S0].concat();
    let rows = [[3, 0, 1, 0, 8], row];
    let made = |stage, program: &[u32]| {
        let code = code(&[program, &[ENDPGM]].concat());
        let (mut record, tail) = record_with_rows(PIXEL_RECORD_BYTES, &code, &rows);
        put(&mut record, EXPORT_PATCH_DWORDS_AT, PATCH_DWORDS as u32);
        let container = container_of(&fssm_with(&[stage], &record, &code, &tail));
        let entry = match stage {
            PIXEL_STAGE => pixel_entry(&container, &[], 0, None, StepLimits::BUILT_IN),
            PRIMITIVE_STAGE => mesh_entry(&container, StepLimits::BUILT_IN).0,
            _ => vertex_entry(&container, None, StepLimits::BUILT_IN).0,
        };
        let entry = entry.unwrap();
        let waves = entry.mesh.as_ref().map(|mesh| mesh.waves_hlsl.clone());
        let text = waves.unwrap_or_else(|| entry.hlsl.clone());
        (entry, text)
    };
    [
        made(VERTEX_SLOT, &loads),
        made(VERTEX_SLOT, &stores),
        made(PIXEL_STAGE, &loads),
        made(PRIMITIVE_STAGE, &loads),
    ]
}

/// What this proves (§12.4 step 134): a wide draw entry whose rows name the
/// view heap, and no other, learns: each of its loads that no region serves is
/// searched for in the table of learned commits, which FXC does not read; and
/// it reports what its stopped wave was not given, once, after all its stop
/// slots, its stop counted first and its pixel not yet discarded.
#[test]
fn a_draw_entry_learns_when_its_rows_name_the_view_heap() {
    use crate::compute::tests::{guarded, holds_no_table, reports_what_stopped_it};
    for (entry, text) in wide_entries([5, 0, 1, 0, 9]) {
        let slots = crate::not_given_stop_slots(&entry.stops);
        assert!(!slots.is_empty());
        assert_eq!(entry.learns, Some(slots));
        let flag = entry.stop_slots();
        assert!(text.contains(&format!("static const uint STOP_MISS_FLAG = {flag}u;")));
        let (guarded, fxc) = guarded(&text);
        for line in [
            "StructuredBuffer<uint> learned_list : register(t0, space2);",
            "return learned_list[at];",
            "static const uint LEARNED_MOST = 1024u;",
            "ByteAddressBuffer learned[LEARNED_MOST] : register(t0, space1);",
            "dword = learned_dword(address);",
        ] {
            let of = if line.contains("LEARNED_MOST =") {
                &fxc
            } else {
                &guarded
            };
            assert_eq!(of.matches(line).count(), 1, "{line}");
        }
        holds_no_table(&fxc);
        reports_what_stopped_it(&text, &entry.stops);
        // Said of an address alone that could name a commit, and by no entry
        // FXC compiled, which has no table.
        let teaches = "missed_set != 0u && missed.y != 0u && (missed.x & 3u) == 0u)";
        assert_eq!(guarded.matches(teaches).count(), 1);
        assert!(!fxc.contains("STOP_MISS_FLAG]"));
        // Declared once and called once.
        assert_eq!(text.matches("report_miss()").count(), 2);
        let called = text.rfind("report_miss();").unwrap();
        let counted = text.rfind("count_stop();");
        assert_eq!(counted.is_none(), entry.mesh.is_some(), "the assembly's");
        assert!(counted.map_or(true, |at| at < called));
        assert!(text.rfind("discard;").map_or(true, |at| called < at));
        assert!(text.rfind("run").unwrap() < called);
    }
    for (entry, text) in wide_entries([3, 16, 1, 0, 0x109]) {
        assert_eq!(entry.learns, None);
        for learning in ["missed", "learned", "LEARNED", "STOP_MISS_FLAG", "space"] {
            assert!(!text.contains(learning), "{learning}");
        }
    }
}

#[test]
fn a_wide_draw_entry_that_does_not_learn_is_what_it_was_before_any_did() {
    // Pinned on the text before step 134, again when step 119's typed helpers
    // left the prelude, the texts diffed to differ in that alone, by 137, and
    // by 138, which moved the register of what the vertex's stores write.
    let texts = wide_entries([3, 16, 1, 0, 0x109]).map(|(_, text)| text);
    assert_eq!(
        crate::tests::digest(&texts.concat()),
        10_884_823_959_297_433_878,
        "{texts:?}"
    );
}

#[test]
fn a_compute_program_whose_rows_start_at_s4_gets_its_entry() {
    // A table at s4 (slots 0 and 1) and one root constant at s5; 6 user
    // SGPRs, so the group's number is in s6.
    let rows = [[3, 0, 1, 0, 4], [3, 8, 1, 0, 4], [0, 0, 1, 0, 0x105]];
    let container = compute_container_with_rows(&[ENDPGM], 6, &rows);
    let made = compute_entry(&container, StepLimits::BUILT_IN).unwrap();
    assert_eq!(made.launch.user_sgprs, 6);
    assert_eq!(
        made.launch.sources,
        [
            Source {
                first: 4,
                kind: SourceKind::Table { parameter: 0 },
            },
            Source {
                first: 5,
                kind: SourceKind::Constants {
                    parameter: 1,
                    count: 1
                },
            },
        ]
    );
    assert_eq!(made.table_slots, [(0, 0), (0, 1)]);
    // The same rows read as a graphics stage's are still refused.
    let evidence = read(&container).unwrap().evidence;
    assert!(matches!(
        evidence.launch_sgprs(),
        Err(LaunchRefusal::Range { first: 4, .. })
    ));
    assert!(evidence.compute_launch_sgprs().is_ok());
    // Below s4 is refused for compute too.
    let below = compute_container_with_rows(&[ENDPGM], 6, &[[3, 0, 1, 0, 3]]);
    assert_eq!(
        compute_entry(&below, StepLimits::BUILT_IN),
        Err(ComputeNotMade::Undescribed(
            "launch SGPRs: SGPRs from s3, outside s4 to the 6 user SGPRs or the SGPR file"
                .to_string()
        ))
    );
}

#[test]
fn a_launch_line_of_a_long_table_is_short_and_holds_no_raw_row() {
    // 280 static samplers and 20 slots of one table at s4, then a constant
    // at s5 and kind 5 at s6: the smallest program's rows past the eighth
    // run are counted, not said.
    let mut rows: Vec<[u32; TABLE_ROW_DWORDS]> = (0..280).map(|n| [4, 0, 0, 0, n << 8]).collect();
    rows.extend((0..20).map(|n| [3, n * 8, 1, 0, 4]));
    rows.push([0, 0, 1, 0, 0x105]);
    rows.push([5, 0, 1, 0, 6]);
    let line = compute_launch_line(&compute_container_with_rows(&[ENDPGM], 7, &rows));
    assert_eq!(
        line,
        "threads a group [64, 1, 1], user SGPRs 7, rows 302 (kind 0 x1, kind 3 x20, kind 4 \
         x280, kind 5 x1), launch s4 from root table 0, s5 from root constants 1, s6 from the \
         view heap, group s7, group numbers \"x\", thread numbers \"x\", PSV0 info past the \
         threads [00000000]"
    );
    assert!(line.len() < 300, "{} bytes", line.len());
    // More than eight runs: the rest are counted.
    let many: Vec<_> = (0..10).map(|n| [0, 0, 1, 0, (n << 8) | (4 + n)]).collect();
    let line = compute_launch_line(&compute_container_with_rows(&[ENDPGM], 14, &many));
    assert!(line.contains(", and 2 more, group s14,"), "{line}");
}

/// `s_load_dwordx4 s[8:11], s[4:5], <offset>`: a V# off the table at s4.
fn table_v_sharp(offset: u32) -> [u32; 2] {
    [0xf408_0202, 0xfa00_0000 | offset]
}

/// `s_load_dwordx4 s[8:11], s[6:7], <offset>`: a V# off the SGPR pair
/// whose low half is s6.
fn s6_v_sharp(offset: u32) -> [u32; 2] {
    [0xf408_0203, 0xfa00_0000 | offset]
}

/// `buffer_store_dword v4, v1, s[8:11], 0 offen`.
const STORE_S8: [u32; 2] = [0xe070_1000, 0x8002_0401];
/// `buffer_store_dword v4, v1, s[0:3], 0 offen`: a V# in launch SGPRs.
const STORE_S0: [u32; 2] = [0xe070_1000, 0x8000_0401];
/// `global_store_dword v[2:3], v4, off`.
const GLOBAL_STORE: [u32; 2] = [0xdc70_8000, 0x007d_0402];

#[test]
fn a_compute_program_of_a_partial_wave_a_group_gets_its_entry() {
    let program = [SWIZZLE[0], SWIZZLE[1], ENDPGM];
    let lowered = crate::lower_compute(&program, COMPUTE_STEP_LIMIT);
    for threads in [1, 17, 63] {
        let partial = psv0(PSV0_INFO_SIZE, [threads, 1, 1]);
        let made =
            compute_entry(&compute_container(&program, &partial), StepLimits::BUILT_IN).unwrap();
        // The entry launches the group's lanes only.
        assert_eq!(
            made.hlsl,
            lowered.compute_waves(threads as usize).unwrap(),
            "{threads} threads"
        );
    }
}

/// Write slots with `mask` at `index` alone.
fn only(index: usize, mask: u64) -> Result<WriteSlots, WritesUnknown> {
    let mut slots = WriteSlots::default();
    slots[index] = SlotMask(mask);
    Ok(slots)
}

#[test]
fn a_program_s_write_slots_are_named_only_when_each_write_goes_through_a_table_slot_read() {
    const READ: u64 = 0x100;
    let slots = |program: &[u32], user_sgprs, rows: &[[u32; TABLE_ROW_DWORDS]]| {
        let program = [program, &[ENDPGM]].concat();
        compute_writes(
            &compute_container_with_rows(&program, user_sgprs, rows),
            READ,
        )
        .slots
    };
    // A table at s4, a constant at s5.
    let table = [3, 0, 1, 0, 4];
    let rows = [table, [0, 0, 1, 0, 0x105]];
    let store_at = |offset| [&table_v_sharp(offset)[..], &STORE_S8].concat();
    assert_eq!(slots(&[], 6, &rows), only(0, 0), "no write");
    assert_eq!(slots(&[], 4, &[]), only(0, 0), "no rows: no table");
    assert_eq!(slots(&store_at(0x20), 6, &rows), only(0, 1 << 1));
    assert_eq!(slots(&store_at(0x80), 6, &rows), only(0, 1 << 4));
    assert_eq!(
        slots(&store_at(0xe0), 6, &rows),
        only(0, 1 << 7),
        "the last slot read"
    );
    // Two stores: the union of their slots.
    let both = [store_at(0x20), store_at(0x80)].concat();
    assert_eq!(slots(&both, 6, &rows), only(0, 1 << 1 | 1 << 4));
    // A V# that starts no slot is not a host record's: the offset is said.
    assert_eq!(
        slots(&store_at(0x10), 6, &rows),
        Err(WritesUnknown::NoSlot(0x10))
    );
    assert_eq!(
        slots(&store_at(0xf0), 6, &rows),
        Err(WritesUnknown::NoSlot(0xf0))
    );
    assert_eq!(
        slots(&[both, store_at(0x10)].concat(), 6, &rows),
        Err(WritesUnknown::NoSlot(0x10))
    );
    // The rows name slot 0 only, but the program loads past those read.
    assert_eq!(
        slots(&store_at(0x100), 6, &rows),
        Err(WritesUnknown::PastRead(0x100))
    );
    // A read long enough for it: slot 8 and slot 33 are named, slot 64,
    // past the mask's bits, is not.
    let wide = |offset| {
        let program = [&store_at(offset)[..], &[ENDPGM]].concat();
        compute_writes(
            &compute_container_with_rows(&program, 6, &rows),
            2 * SlotMask::BYTES,
        )
        .slots
    };
    assert_eq!(wide(0x100), only(0, 1 << 8), "slot 8");
    assert_eq!(wide(0x420), only(0, 1 << 33), "slot 33");
    assert_eq!(wide(0x7e0), only(0, 1 << 63), "the mask's last slot");
    assert_eq!(wide(0x800), Err(WritesUnknown::PastRead(0x800)), "slot 64");
    assert_eq!(
        slots(&STORE_S0, 6, &rows),
        Err(WritesUnknown::NotOffATable),
        "a V# not from a table"
    );
    // A V# loaded off s0, which no table row fills.
    let off_s0 = [0xf408_0200, 0xfa00_0020];
    assert_eq!(
        slots(&[&off_s0[..], &STORE_S8].concat(), 6, &rows),
        Err(WritesUnknown::NotOffATable)
    );
    assert_eq!(
        slots(&GLOBAL_STORE, 6, &rows),
        Err(WritesUnknown::MemoryWrite),
        "a write to an address"
    );
    // `s_setpc_b64 s[0:1]`: a jump to a register.
    assert_eq!(
        slots(&[0xbe80_2000], 6, &rows),
        Err(WritesUnknown::NotFollowed)
    );
    assert_eq!(
        slots(&[0xffff_ffff], 6, &rows),
        Err(WritesUnknown::NotDecoded)
    );
    // A root view: its writes are in no table.
    let view = [1, 0, 2, 0, 0x105];
    assert_eq!(slots(&[], 7, &[table, view]), Err(WritesUnknown::RootView));
    // A row kind not known may reach anything.
    assert_eq!(
        slots(&[], 6, &[table, [6, 0, 1, 0, 5]]),
        Err(WritesUnknown::RowKind(6))
    );
    // Rows not taken, or no container.
    assert_eq!(
        slots(&[], 4, &[table, [0, 0, 1, 0, 0x105]]),
        Err(WritesUnknown::NotRead),
        "past the SGPRs"
    );
    assert_eq!(
        compute_writes(b"DXBC", READ).slots,
        Err(WritesUnknown::NotRead)
    );
    // The slots the rows name: slot 0 of table 0, then slot 9 too.
    let named = |rows: &[[u32; TABLE_ROW_DWORDS]]| {
        let container = compute_container_with_rows(&[ENDPGM], 6, rows);
        compute_writes(&container, READ).slots_named
    };
    let mut want = NO_SLOTS_NAMED;
    want[0] = 1;
    assert_eq!(named(&rows), want);
    want[0] = 10;
    assert_eq!(named(&[table, [3, 9 * 8, 1, 0, 4], rows[1]]), want);
    let unread = compute_writes(b"DXBC", READ).slots_named;
    assert_eq!(unread, NO_SLOTS_NAMED, "no rows read");
}

#[test]
fn a_program_s_write_slots_are_kept_for_each_table_by_its_root_parameter() {
    const READ: u64 = 0x100;
    // The table of parameter 0 at s4, a constant at s5, the table of
    // parameter `second` at s6.
    let slots = |program: &[u32], second: u32| {
        let rows = [
            [3, 0, 1, 0, 4],
            [0, 0, 1, 0, 0x105],
            [3, 0, 1, 0, second << 8 | 6],
        ];
        let program = [program, &[ENDPGM]].concat();
        compute_writes(&compute_container_with_rows(&program, 7, &rows), READ).slots
    };
    let first = [&table_v_sharp(0x20)[..], &STORE_S8].concat();
    let second = [&s6_v_sharp(0x80)[..], &STORE_S8].concat();
    let both = [&first[..], &second].concat();
    // Slot 1 of one table and slot 4 of the other: a mask each, one bit
    // each, not their union in both.
    let mut want = WriteSlots::default();
    want[0] = SlotMask(1 << 1);
    want[4] = SlotMask(1 << 4);
    assert_eq!(slots(&both, 4), Ok(want));
    // A table no store goes through has a mask of 0.
    assert_eq!(slots(&first, 4), only(0, 1 << 1));
    assert_eq!(slots(&second, 4), only(4, 1 << 4));
    assert_eq!(slots(&[], 4), only(0, 0), "no store: every mask 0");
    // Two rows of one parameter share its mask.
    assert_eq!(slots(&both, 0), only(0, 1 << 1 | 1 << 4));
    // The last parameter kept, then one past it: a store through it is
    // not known; one that stores only elsewhere is.
    assert_eq!(slots(&second, 6), only(6, 1 << 4));
    assert_eq!(slots(&second, 7), Err(WritesUnknown::ParameterPast(7)));
    assert_eq!(slots(&first, 7), only(0, 1 << 1));
}

#[test]
fn write_slots_said_name_each_table_or_why_they_are_not_known() {
    let said = |slots| {
        ComputeWrites {
            slots,
            slots_named: NO_SLOTS_NAMED,
            view_heap: false,
        }
        .to_string()
    };
    let mut slots = WriteSlots::default();
    slots[1] = SlotMask(0x3);
    slots[WRITE_SLOTS_HEAP] = SlotMask(0x1);
    assert_eq!(said(Ok(slots)), "write slots {table 1: 0x3, heap: 0x1}");
    assert_eq!(said(Ok(WriteSlots::default())), "write slots {}");
    for (why, text) in [
        (WritesUnknown::NotRead, "launch rows not read"),
        (WritesUnknown::RootView, "a root view row"),
        (WritesUnknown::RowKind(6), "a row of kind 6 not known"),
        (
            WritesUnknown::ParameterPast(7),
            "a store through the table of parameter 7",
        ),
        (WritesUnknown::NotDecoded, "an instruction not decoded"),
        (WritesUnknown::NotFollowed, "a jump or call not followed"),
        (
            WritesUnknown::MemoryWrite,
            "a flat or global or scalar write",
        ),
        (
            WritesUnknown::NotOffATable,
            "a store through a descriptor not loaded whole off a table",
        ),
        (
            WritesUnknown::NoSlot(0x10),
            "a store at offset 0x10 that starts no slot",
        ),
        (
            WritesUnknown::PastRead(0x100),
            "a store at offset 0x100 past the bytes read",
        ),
    ] {
        assert_eq!(said(Err(why)), format!("write slots not known: {text}"));
        assert!(!text.contains(','), "one grep counts it: {text}");
    }
}

#[test]
fn a_view_heap_program_s_write_slots_are_named_only_through_heap_records_read() {
    const READ: u64 = 0x100;
    // A table at s4, a constant at s5, the view heap's base at s6.
    let rows = [[3, 0, 1, 0, 4], [0, 0, 1, 0, 0x105], [5, 0, 1, 0, 6]];
    let container =
        |program: &[u32]| compute_container_with_rows(&[program, &[ENDPGM]].concat(), 7, &rows);
    let slots = |program: &[u32]| compute_writes(&container(program), READ).slots;
    let store_off_heap = |offset| [&s6_v_sharp(offset)[..], &STORE_S8].concat();
    assert!(compute_writes(&container(&[]), READ).view_heap);
    assert_eq!(slots(&[]), only(0, 0), "no write");
    assert_eq!(
        slots(&store_off_heap(0x40)),
        only(WRITE_SLOTS_HEAP, 1 << 2),
        "a heap record"
    );
    assert_eq!(
        slots(&store_off_heap(0xe0)),
        only(WRITE_SLOTS_HEAP, 1 << 7),
        "the last heap record read"
    );
    // A record past those the queue reads is not known.
    assert_eq!(
        slots(&store_off_heap(0x100)),
        Err(WritesUnknown::PastRead(0x100))
    );
    // Through the table at s4 as well: a mask each.
    let both = [&table_v_sharp(0x20)[..], &STORE_S8, &store_off_heap(0x40)].concat();
    let mut want = WriteSlots::default();
    want[0] = SlotMask(1 << 1);
    want[WRITE_SLOTS_HEAP] = SlotMask(1 << 2);
    assert_eq!(slots(&both), Ok(want));
    // Without the heap row s6 holds nothing a read names.
    let unheaped = [&store_off_heap(0x40)[..], &[ENDPGM]].concat();
    let unheaped = compute_container_with_rows(&unheaped, 7, &rows[..2]);
    assert_eq!(
        compute_writes(&unheaped, READ).slots,
        Err(WritesUnknown::NotOffATable)
    );
    // A program with no view heap row, or no container, names none.
    assert!(!compute_writes(&unheaped, READ).view_heap);
    assert!(!compute_writes(b"DXBC", READ).view_heap);
}

#[test]
fn a_store_through_a_heap_record_at_a_run_time_index_is_not_known() {
    // A table at s4, a constant at s5, the view heap's base at s6.
    let rows = [[3, 0, 1, 0, 4], [0, 0, 1, 0, 0x105], [5, 0, 1, 0, 6]];
    // `s_load_dwordx4 s[8:11], s[6:7], s9`: the record's offset is in a
    // register, so which record is not known (§12.4 step 43).
    let run_time_record = [0xf408_0203, 0x1200_0000];
    let program = [&run_time_record[..], &STORE_S8, &[ENDPGM]].concat();
    let writes = compute_writes(&compute_container_with_rows(&program, 7, &rows), 0x100);
    assert!(writes.view_heap);
    assert_eq!(writes.slots, Err(WritesUnknown::NotOffATable));
}

/// `s_load_dwordx8 s[8:15], s[4:5], 0x40`: a T# off slot 2 of the table
/// at s4.
const TABLE_T_SHARP_SLOT_2: [u32; 2] = [0xf40c_0202, 0xfa00_0040];
/// `image_sample v[0:3], v[4:5], s[8:15], s[16:19]`: reads the T# at s8.
const SAMPLE_S8: [u32; 2] = [0xf080_0f08, 0x0082_0004];
/// The image a program reads through it.
fn slot_2_read() -> ImageUse {
    ImageUse {
        shape: anaconda_wave::image::Shape::Plane,
        site: anaconda_wave::image::ImageSite::through(4, true, 0x40),
        stored: false,
        texels: anaconda_wave::image::Texels::Floats,
        sampled: true,
        levels: true,
    }
}
/// The vertex entry of `program`, whose record's table holds `rows`.
fn vertex_of(program: &[u32], rows: &[[u32; TABLE_ROW_DWORDS]]) -> DrawEntry {
    let code = code(&[program, &[ENDPGM]].concat());
    let (record, tail) = record_with_rows(PIXEL_RECORD_BYTES, &code, rows);
    let container = container_of(&fssm_with(&[VERTEX_SLOT], &record, &code, &tail));
    let (entry, _) = vertex_entry(&container, None, StepLimits::BUILT_IN);
    entry.unwrap()
}

/// What this proves (§12.4 step 130): the entry of a vertex program that
/// stores through a V# its launch leads to is given every region and one it
/// may write, whatever its rows name, and names where the V#'s base is from;
/// one whose V# the host cannot follow, or that stores through two, stops at
/// its stores as before and says why in the draw's line.
#[test]
fn a_vertex_entry_stores_only_where_the_host_can_follow_its_descriptor() {
    // s_load_dwordx4 s[0:3], s[8:9], 0x20: the table's second slot.
    let loaded = [&[0xf408_0004, 0xfa00_0020][..], &STORE_S0].concat();
    let table = [3, 8, 1, 0, 8];
    let site = BufferSite {
        steps: Arc::new([Step::Load(Load {
            base: LoadBase::Pointer([Word::Launch(8), Word::Launch(9)]),
            offset: 0x20,
            register: Word::Constant(0),
            count: 4,
        })]),
        base: [Word::Of(0, 0), Word::Of(0, 1)],
    };
    let writes = |entry: &DrawEntry| {
        let regions = entry.hlsl.contains("(t76)");
        let written = entry.hlsl.contains("RWByteAddressBuffer stores_to");
        assert_eq!(regions, written, "every region, and one of them written");
        written
    };
    let read_only = READ_ONLY.to_string();
    let refused = |entry: &DrawEntry| {
        let mut stops = entry.stops.iter();
        stops.any(|stop| stop.to_string().contains(&read_only))
    };
    for (rows, slots) in [(&[table][..], &[(0, 1)][..]), (&[], &[])] {
        let entry = vertex_of(&loaded, rows);
        assert_eq!(entry.written, Some(Ok(site.clone())));
        assert_eq!(entry.table_slots, slots);
        assert!(writes(&entry) && !refused(&entry), "{:?}", entry.stops);
        let line = draw_line(Ok(&entry), Err(&String::new()));
        assert!(line.contains("; stores)"), "{line}");
    }
    // v_readfirstlane_b32 s0, v0 after the load: a lane's own base. Then a
    // store through the V# in s[0:3], and one through the next slot's.
    let of_a_lane = [&loaded[..2], &[0x7e00_0500], &STORE_S0].concat();
    let next = [&[0xf408_0004, 0xfa00_0040][..], &STORE_S0].concat();
    for (program, why) in [
        (of_a_lane, "its V# rests on a vector instruction's result"),
        (
            [&loaded[..], &next].concat(),
            "stores through V#s from two places",
        ),
    ] {
        let entry = vertex_of(&program, &[table]);
        assert_eq!(entry.written, Some(Err(why.to_string())));
        assert!(!writes(&entry) && refused(&entry), "{:?}", entry.stops);
        assert_eq!(entry.table_slots, [], "narrow, as with no store");
        let line = draw_line(Ok(&entry), Err(&String::new()));
        assert!(
            line.contains(&format!("; store not followed: {why})")),
            "{line}"
        );
    }
    // A store through the same V# twice is one place.
    let twice = [&loaded[..], &STORE_S0].concat();
    assert_eq!(vertex_of(&twice, &[table]).written, Some(Ok(site.clone())));
    // An atomic's place does not count: every lane stops at it.
    // buffer_atomic_add v0, v0, s[0:3], 0 idxen, through the next slot's V#.
    let atomic = [0xf408_0004, 0xfa00_0040, 0xe0c8_2000, 0x8000_0000];
    let atomic = vertex_of(&[&loaded[..], &atomic].concat(), &[table]);
    assert_eq!(atomic.written, Some(Ok(site.clone())));
    // A program with an image access is lowered twice, and stores both times.
    let samples = [&loaded[..], &TABLE_T_SHARP_SLOT_2, &SAMPLE_S8].concat();
    let samples = vertex_of(&samples, &[table]);
    assert_eq!(samples.written, Some(Ok(site)));
    assert!(
        writes(&samples) && !refused(&samples),
        "{:?}",
        samples.stops
    );
    // Rows that name a slot past the most leave its regions unknown, so the
    // launch is refused, on root parameter 0 too.
    let reserved = vertex_of(&loaded, &[[3, 8 << 16, 1, 0, 8]]);
    let launched = reserved.user_sgprs;
    assert!(matches!(launched, Err(LaunchRefusal::Reserved { .. })));
    assert_eq!(reserved.table_slots, []);
    // An image's store alone is no buffer's: the entry is as it was.
    // image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D.
    let image = vertex_of(&[0xf020_1f08, 0x0002_0004], &[table]);
    assert!(!writes(&image) && refused(&image), "{:?}", image.stops);
    assert_eq!((image.written, &image.table_slots[..]), (None, &[][..]));
}

/// The pixel entry of `program`, which has no target, whose record's table
/// holds `rows`.
fn pixel_of(program: &[u32], rows: &[[u32; TABLE_ROW_DWORDS]]) -> DrawEntry {
    let code = code(&[program, &[ENDPGM]].concat());
    let (mut record, tail) = record_with_rows(PIXEL_RECORD_BYTES, &code, rows);
    put(&mut record, EXPORT_PATCH_DWORDS_AT, PATCH_DWORDS as u32);
    let container = container_of(&fssm_with(&[PIXEL_STAGE], &record, &code, &tail));
    pixel_entry(&container, &[], 0, None, StepLimits::BUILT_IN).unwrap()
}

/// What this proves (§12.4 step 138): a pixel's entry, a lane or its quad's,
/// is made to store as a vertex's is, and an atomic there is a write like a
/// store, but for one that returns, which stops by name whatever else the
/// program writes.
#[test]
fn a_pixel_entry_stores_only_where_the_host_can_follow_its_descriptor() {
    // s_load_dwordx4 s[0:3], s[8:9], 0x20, and the next slot's V#.
    let [loaded, next] = [0x20, 0x40].map(|at| [0xf408_0004, 0xfa00_0000 | at]);
    // buffer_atomic_add v4, s[0:3], 0 offen; and the same with glc.
    let [add, returning] = [0xe0c8_1000, 0xe0c8_5000].map(|word| [word, 0x8000_0401]);
    let table = [3, 8, 1, 0, 8];
    let none: &[u32] = &[];
    for (quad, held) in [(none, 1), (&crate::tests::RIGHT_OF_ROW, 4)] {
        let made = |parts: &[&[u32]]| {
            let entry = pixel_of(&[quad, &parts.concat()].concat(), &[table]);
            let lanes = format!("static const uint HELD = {held}u;");
            assert!(entry.hlsl.contains(&lanes), "{lanes}");
            let writes = entry.hlsl.contains("RWByteAddressBuffer stores_to");
            assert_eq!(entry.hlsl.contains("(t76)"), writes, "every region");
            assert_eq!(entry.table_slots.is_empty(), !writes);
            let stops = entry.stops.iter().map(Stop::to_string);
            let stops: String = stops.collect::<Vec<_>>().join("; ");
            (entry.written.map(|written| written.is_ok()), writes, stops)
        };
        let followed = |parts: &[&[u32]]| {
            let (written, writes, stops) = made(parts);
            assert_eq!((written, writes), (Some(true), true), "{stops}");
            assert!(!stops.contains(&READ_ONLY.to_string()), "{stops}");
            stops
        };
        let returns = anaconda_wave::store::PIXEL_RETURN.to_string();
        for parts in [
            &[&loaded[..], &STORE_S0][..],
            &[&loaded, &add],
            &[&loaded, &STORE_S0, &add],
        ] {
            assert!(!followed(parts).contains(&returns));
        }
        assert!(followed(&[&loaded, &STORE_S0, &returning]).contains(&returns));
        // Two places, an atomic's one of them, and a base of a lane's own
        // (v_readfirstlane_b32 s0, v0).
        for parts in [
            &[&loaded[..], &STORE_S0, &next, &add][..],
            &[&loaded, &[0x7e00_0500], &STORE_S0],
        ] {
            let (written, writes, stops) = made(parts);
            assert_eq!((written, writes), (Some(false), false));
            assert!(stops.contains(&READ_ONLY.to_string()), "{stops}");
        }
        // No write that runs, and no write.
        let (written, writes, stops) = made(&[&loaded, &returning]);
        assert_eq!((written, writes), (None, false));
        assert!(stops.contains(&READ_ONLY.to_string()), "{stops}");
        assert_eq!(made(&[&loaded]).0, None);
    }
}

/// `s_load_dwordx4 s[8:11], s[4:5], s9`: a V# off the table at s4 at an
/// offset register.
const TABLE_V_SHARP_AT_S9: [u32; 2] = [0xf408_0202, 0x1200_0000];

#[test]
fn each_entry_hands_on_the_images_it_reads() {
    let program = [&TABLE_T_SHARP_SLOT_2[..], &SAMPLE_S8, &[ENDPGM]].concat();
    let (vertex, _) = vertex_entry(&container(&program), None, StepLimits::BUILT_IN);
    assert_eq!(vertex.unwrap().images, [slot_2_read()]);
    let code = code(&program);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let primitive = container_of(&fssm_with(&[PRIMITIVE_STAGE], &record, &code, &tail));
    let (mesh, _) = mesh_entry(&primitive, StepLimits::BUILT_IN);
    assert_eq!(mesh.unwrap().images, [slot_2_read()]);
    let rows = [[3, 0, 1, 0, 4], [0, 0, 1, 0, 0x105]];
    let compute = compute_container_with_rows(&program, 6, &rows);
    let compute = compute_entry(&compute, StepLimits::BUILT_IN);
    assert_eq!(compute.unwrap().images, [slot_2_read()]);
}

/// What this proves (§12.4 step 116): each entry of one shader holds an index
/// in M0 to the VGPRs its stage record gives.
#[test]
fn each_entry_ends_an_index_at_the_vgprs_its_record_gives() {
    // v_movrels_b32_e32 v1, v0.
    let code = code(&[0x7e02_8700, ENDPGM]);
    let limits = StepLimits::BUILT_IN;
    for stage in [VERTEX_SLOT, PIXEL_STAGE, PRIMITIVE_STAGE] {
        let (mut record, tail) = filled_record(PIXEL_RECORD_BYTES, &code);
        put(&mut record, VGPRS_AT, 7);
        put(&mut record, EXPORT_PATCH_DWORDS_AT, PATCH_DWORDS as u32);
        let container = container_of(&fssm_with(&[stage], &record, &code, &tail));
        let entry = match stage {
            PIXEL_STAGE => pixel_entry(&container, &[], 0, None, limits),
            VERTEX_SLOT => vertex_entry(&container, None, limits).0,
            _ => mesh_entry(&container, limits).0,
        };
        let entry = entry.unwrap();
        let waves = entry.mesh.map_or(entry.hlsl, |mesh| mesh.waves_hlsl);
        let past = format!("ld({}u) > 6u", crate::state::M0);
        assert!(waves.contains(&past), "{stage}");
    }
}

#[test]
fn a_named_slot_the_program_reads_no_buffer_from_is_a_non_buffer_slot() {
    let slots = |program: &[u32]| {
        let program = [program, &[ENDPGM]].concat();
        // A table at s4 naming slots 0 and 2, a constant at s5.
        let rows = [[3, 0, 1, 0, 4], [3, 0x10, 1, 0, 4], [0, 0, 1, 0, 0x105]];
        let made = compute_entry(
            &compute_container_with_rows(&program, 6, &rows),
            StepLimits::BUILT_IN,
        )
        .unwrap();
        assert_eq!(made.table_slots, [(0, 0), (0, 2)]);
        let (launch, table_slots) = (&made.launch, &made.table_slots);
        non_buffer_slots(&made.program, made.group.wave, launch, table_slots)
    };
    let store_at = |offset| [&table_v_sharp(offset)[..], &STORE_S8].concat();
    let sample = [&TABLE_T_SHARP_SLOT_2[..], &SAMPLE_S8].concat();
    // Slot 2 is read as an image only, slot 0 as a buffer.
    assert_eq!(slots(&[&sample[..], &store_at(0)].concat()), [(0, 2)]);
    // A buffer read through slot 2 makes it a buffer slot.
    assert_eq!(slots(&store_at(0x40)), [(0, 0)]);
    assert_eq!(slots(&[]), [(0, 0), (0, 2)], "no buffer read at all");
    // A V# off another launch SGPR is in no table slot.
    let off_s0 = [0xf408_0200, 0xfa00_0020];
    assert_eq!(slots(&[&off_s0[..], &STORE_S8].concat()), [(0, 0), (0, 2)]);
    // Where the pass cannot name the slot, every slot may be a buffer's.
    assert_eq!(slots(&STORE_S0), [], "a V# in launch SGPRs");
    let dynamic = [&TABLE_V_SHARP_AT_S9[..], &STORE_S8].concat();
    assert_eq!(
        slots(&[&sample[..], &dynamic].concat()),
        [],
        "at an offset register"
    );
}

/// `image_gather4_l v[0:3], v[4:6], s[8:15], s[16:19] dmask:0x1`: a
/// gather through the T# at s8.
const GATHER_S8: [u32; 2] = [0xf110_0108, 0x0082_0004];

#[test]
fn a_gather_s_slot_is_a_non_buffer_slot_and_its_entry_assumes_the_depth() {
    let made = |program: &[u32]| {
        let program = [program, &[ENDPGM]].concat();
        // A table at s4 naming slots 0 and 2, a constant at s5.
        let rows = [[3, 0, 1, 0, 4], [3, 0x10, 1, 0, 4], [0, 0, 1, 0, 0x105]];
        compute_entry(
            &compute_container_with_rows(&program, 6, &rows),
            StepLimits::BUILT_IN,
        )
    };
    let store = [&table_v_sharp(0)[..], &STORE_S8].concat();
    let gather = [&TABLE_T_SHARP_SLOT_2[..], &GATHER_S8, &store].concat();
    let entry = made(&gather).unwrap();
    assert_eq!(
        non_buffer_slots(
            &entry.program,
            entry.group.wave,
            &entry.launch,
            &entry.table_slots
        ),
        [(0, 2)]
    );
    assert!(entry.depth_assumed);
    let line = compute_line(&Ok(entry));
    assert!(
        line.starts_with("compute entry made (") && line.ends_with(", gathers assumed far depth)"),
        "{line}"
    );
    let plain = made(&store).unwrap();
    assert!(!plain.depth_assumed);
    assert!(!compute_line(&Ok(plain)).contains("gathers"));
}

/// `container`'s entry, or why it is not made, which is what
/// `compute_refusal` says before anything is lowered.
fn entry_as_refused(container: &[u8]) -> Result<ComputeEntry, ComputeNotMade> {
    let entry = compute_entry(container, StepLimits::BUILT_IN);
    assert_eq!(compute_refusal(container).as_ref(), entry.as_ref().err());
    entry
}

#[test]
fn a_ds_nop_is_not_an_lds_access() {
    let program = [DS_NOP[0], DS_NOP[1], ENDPGM];
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    assert!(entry_as_refused(&compute_container(&program, &one_wave)).is_ok());
}

#[test]
fn a_compute_program_is_refused_by_the_first_reason_in_order() {
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let entry = |program: &[u32], psv0: &[u8]| {
        let program = [program, &[ENDPGM]].concat();
        entry_as_refused(&compute_container(&program, psv0)).unwrap_err()
    };
    let undescribed = |why: &str| ComputeNotMade::Undescribed(why.to_string());
    let shared = |why: &str| ComputeNotMade::GroupShared(why.to_string());
    assert!(matches!(
        entry_as_refused(b"DXBC"),
        Err(ComputeNotMade::Undescribed(why)) if why.starts_with("not read: ")
    ));
    // No PSV0 part, or one with no threads.
    let code = code(&[ENDPGM]);
    let (mut record, tail) = filled_record(COMPUTE_RECORD_BYTES, &code);
    put(&mut record, LAUNCH_WORD_AT, launch_word(10, 1, 1));
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &record, &code, &tail);
    let block = xbch(&shader, shader.len() as u64);
    let part = dxil(&[(XDAT_PACKED_SHADER, &block)]);
    let no_psv0 = dxbc(&[(b"DXIL", &part)]);
    assert_eq!(entry_as_refused(&no_psv0), Err(undescribed("no PSV0 part")));
    assert_eq!(
        entry(&[], &psv0(24, [64, 1, 1])),
        undescribed("a PSV0 runtime info of 24 bytes, too short for the threads a group")
    );
    // More waves a group than an entry runs together, before its launch.
    // The last overflows a u64 product of the three counts.
    for threads in [
        [1025, 1, 1],
        [1024, 2, 1],
        [32, 33, 1],
        [16, 16, 8],
        [1 << 31, 1 << 31, 4],
    ] {
        assert_eq!(
            entry(&[], &psv0(PSV0_INFO_SIZE, threads)),
            shared(&format!("{threads:?} threads a group, more than 1024"))
        );
    }
    // A launch word that is not followed: of another user SGPR count than
    // the record's, one that asks for scratch memory's offset or the
    // group's size, one of the undefined thread numbers, and none.
    let launched = |word: u32| {
        entry_as_refused(&compute_container_launched(&[ENDPGM], &one_wave, word)).unwrap_err()
    };
    assert_eq!(
        launched(launch_word(9, 1, 1)),
        undescribed("launch word 0x92 of 9 user SGPRs, where the record has 10")
    );
    for (bit, word) in [(1, "0x95"), (1 << 10, "0x494")] {
        assert_eq!(
            launched(launch_word(10, 1, 1) | bit),
            undescribed(&format!(
                "launch word {word} asks for scratch or the group's size in an SGPR"
            ))
        );
    }
    assert_eq!(
        launched(launch_word(10, 1, 4)),
        undescribed("launch word 0x1894 of no known thread numbers")
    );
    let (short, tail_of_short) = filled_record(FILLED_RECORD_BYTES, &code);
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &short, &code, &tail_of_short);
    let refused = entry_as_refused(&container_with_psv0(&shader, &one_wave));
    assert!(
        matches!(&refused, Err(ComputeNotMade::Undescribed(why)) if why.starts_with("launch word not read: ")),
        "{refused:?}"
    );
    // A mark of no known wave size: what a fetching vertex record holds,
    // and the known one with another bit.
    for (mark, said) in [(0x4, "0x4"), (0x21, "0x21")] {
        let container = marked(&compute_container(&[ENDPGM], &one_wave), mark);
        assert_eq!(
            entry_as_refused(&container),
            Err(undescribed(&format!("marked {said}, no known wave size")))
        );
    }
    // Launch rows not read: a row kind no table has.
    let mut bad_row = tail.clone();
    bad_row[..DWORD].copy_from_slice(&0x7fu32.to_le_bytes());
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &record, &code, &bad_row);
    assert_eq!(
        entry_as_refused(&container_with_psv0(&shader, &one_wave)),
        Err(undescribed(
            "launch SGPRs: row kind 0x7f, which is not known"
        ))
    );
}

#[test]
fn a_group_of_any_dimensions_gets_the_launch_its_record_asks_for() {
    let lowered = crate::lower_compute(&[ENDPGM], COMPUTE_STEP_LIMIT);
    // The threads of a group, the group's numbers by their bits and how
    // many of a thread's, as the title's records pair them, and the one
    // that asks for z without y.
    for (threads, groups, numbers, waves) in [
        ([64, 1, 1], 0b001, 1, 1),
        ([64, 1, 1], 0b011, 2, 1),
        ([8, 8, 1], 0b011, 2, 1),
        ([8, 8, 1], 0b001, 1, 1),
        ([4, 4, 4], 0b111, 3, 1),
        ([1, 1, 64], 0b101, 3, 1),
        ([16, 16, 1], 0b011, 2, 4),
        ([8, 8, 2], 0b111, 3, 2),
        ([256, 2, 1], 0b011, 2, 8),
        ([8, 8, 8], 0b111, 3, 8),
        ([32, 32, 1], 0b011, 2, 16),
        ([1024, 1, 1], 0b001, 1, 16),
    ] {
        let container = compute_container_launched(
            &[ENDPGM],
            &psv0(PSV0_INFO_SIZE, threads),
            launch_word(10, groups, numbers),
        );
        let made = compute_entry(&container, StepLimits::BUILT_IN).unwrap();
        let group = GroupForm {
            wave: Wave::Wave64,
            threads: threads.map(|n| n as usize),
            thread_numbers: numbers as usize,
            group_numbers: [0, 1, 2].map(|axis| groups >> axis & 1 != 0),
            vgprs: made.group.vgprs,
        };
        assert_eq!(made.group, group);
        assert_eq!(made.waves_a_group, waves, "{threads:?}");
        assert_eq!(made.hlsl, lowered.compute_waves(group).unwrap());
    }
}

/// `v_cmp_lt_u32_e64 s3, 15, v0` in a wave of 32 lanes. In one of 64 its
/// mask is two SGPRs, and a pair does not start at s3.
const COMPARE_TO_S3: [u32; 2] = [0xd4c1_0003, 0x0002_008f];

/// What this proves (§12.4 step 88): a record marked as of waves of 32
/// lanes gets, in any dimensions, entries and surveys of such waves.
#[test]
fn a_marked_compute_program_is_read_and_made_as_waves_of_32_lanes() {
    let program = [&COMPARE_TO_S3[..], &[ENDPGM]].concat();
    let regions = crate::COMPUTE_REGIONS_FIRST;
    let narrow =
        |regions| crate::lower_compute_sized(&program, Wave::Wave32, regions, COMPUTE_STEP_LIMIT);
    let lowered = narrow(regions);
    assert_eq!(lowered.stops(), []);
    for (threads, waves) in [
        ([1, 1, 1], 1),
        ([32, 1, 1], 1),
        ([33, 1, 1], 2),
        ([64, 1, 1], 2),
        ([8, 8, 1], 2),
        ([8, 1, 8], 2),
        ([16, 16, 1], 8),
        ([256, 2, 1], 16),
        ([8, 8, 8], 16),
        ([32, 32, 1], 32),
        ([1024, 1, 1], 32),
    ] {
        let whole = compute_container(&program, &psv0(PSV0_INFO_SIZE, threads));
        let made = entry_as_refused(&marked(&whole, WAVE_32_MARK)).unwrap();
        let group = GroupForm {
            wave: Wave::Wave32,
            threads: threads.map(|n| n as usize),
            vgprs: 3,
            ..1.into()
        };
        assert_eq!(made.group, group);
        assert_eq!(made.waves_a_group, waves, "{threads:?}");
        assert_eq!(made.wave_dwords, lowered.layout.wave_dwords());
        assert_eq!(made.stops, []);
        assert_eq!(made.hlsl, lowered.compute_waves(group).unwrap());
        // The wide entry, made later from what the entry keeps.
        assert_eq!(
            compute_entry_wide(&made.program, made.group, made.step_limit),
            Ok(narrow(crate::COMPUTE_REGIONS).compute_waves(group).unwrap())
        );
        // Without the mark it stops at the compare.
        assert_eq!(entry_as_refused(&whole).unwrap().stops.len(), 1);
    }
    let one_wave = compute_container(&program, &psv0(PSV0_INFO_SIZE, [32, 1, 1]));
    let marked_wave = |mark| {
        read(&marked(&one_wave, mark))
            .unwrap()
            .evidence
            .marked_wave()
    };
    assert_eq!(marked_wave(0), Ok(Wave::Wave64));
    assert_eq!(marked_wave(WAVE_32_MARK), Ok(Wave::Wave32));
    // Its report lowers and surveys it so too; one of no known size as
    // waves of 64.
    let reported = |container: &[u8]| report(container, true);
    let (line, more) = reported(&marked(&one_wave, WAVE_32_MARK));
    assert!(
        line.ends_with("2 instructions lowered, runs whole"),
        "{line}"
    );
    assert!(more[0].ends_with("2 instructions reached"), "{}", more[0]);
    for unmarked in [one_wave.clone(), marked(&one_wave, 0x4)] {
        let (line, more) = reported(&unmarked);
        assert!(line.ends_with("stops at: v_cmp_lt_u32_e64 x1"), "{line}");
        assert!(
            more[0].contains("| stops: v_cmp_lt_u32_e64 x1"),
            "{}",
            more[0]
        );
    }
}

#[test]
fn the_slots_of_a_marked_program_are_read_as_waves_of_32_lanes() {
    // A table at s4 naming slots 0 and 2; the compare to s3, then a store
    // through slot 2.
    let rows = [[3, 0, 1, 0, 4], [3, 0x10, 1, 0, 4], [0, 0, 1, 0, 0x105]];
    let store = [
        &COMPARE_TO_S3[..],
        &table_v_sharp(0x40),
        &STORE_S8,
        &[ENDPGM],
    ]
    .concat();
    let whole = compute_container_with_rows(&store, 6, &rows);
    let narrow = marked(&whole, WAVE_32_MARK);
    let slots = |container: &[u8]| compute_writes(container, 0x100).slots;
    assert_eq!(slots(&narrow), only(0, 1 << 2));
    assert_eq!(slots(&marked(&whole, 0x4)), Err(WritesUnknown::NotRead));
    assert_ne!(slots(&whole), slots(&narrow), "a pair from s3 writes s4");
    let made = entry_as_refused(&narrow).unwrap();
    let passed_over = |wave| non_buffer_slots(&made.program, wave, &made.launch, &made.table_slots);
    assert_eq!(passed_over(made.group.wave), [(0, 0)]);
    assert_ne!(passed_over(Wave::Wave64), [(0, 0)]);
}

#[test]
fn a_compute_launch_line_says_the_threads_rows_and_launch_made_or_not() {
    let program = [ENDPGM];
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let container = compute_container(&program, &one_wave);
    let line = compute_launch_line(&container);
    assert_eq!(
        line,
        "threads a group [64, 1, 1], user SGPRs 10, rows 1 (kind 1 x1), launch s[8:9] from \
         root view 0, group s10, group numbers \"x\", thread numbers \"x\", PSV0 info past the \
         threads [00000000]"
    );
    // A runtime info that ends at the threads has nothing past them.
    let second = psv0(PSV0_INFO_WITH_THREADS as u32, [64, 1, 1]);
    let line = compute_launch_line(&compute_container(&program, &second));
    assert!(
        line.ends_with(", group s10, group numbers \"x\", thread numbers \"x\""),
        "{line}"
    );
    let word = |word| compute_launch_line(&compute_container_launched(&program, &second, word));
    let line = word(launch_word(10, 0b101, 3));
    assert!(
        line.ends_with(", group numbers \"xz\", thread numbers \"xyz\""),
        "{line}"
    );
    let line = compute_launch_line(&marked(&container, WAVE_32_MARK));
    assert!(
        line.contains(", thread numbers \"x\", waves of 32 lanes, PSV0 info"),
        "{line}"
    );
    let line = compute_launch_line(&marked(&container, 0x4));
    assert!(
        line.contains(", launch not followed: marked 0x4, no known wave size, PSV0 info"),
        "{line}"
    );
    let line = word(launch_word(9, 1, 1));
    assert!(
        line.ends_with(
            ", launch not followed: launch word 0x92 of 9 user SGPRs, where the record has 10"
        ),
        "{line}"
    );
    assert_eq!(
        compute_rows_line(&container),
        "user SGPR table [[00000001, 00000000, 00000002, 00000000, 00000008]]"
    );
    assert!(compute_rows_line(b"DXBC").starts_with("user SGPR table not read: "));
    // Said even where the entry is refused: another group, a row not known.
    let code = code(&program);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &code);
    let mut bad_row = tail.clone();
    bad_row[..DWORD].copy_from_slice(&0x7fu32.to_le_bytes());
    let shader = fssm_with(&[COMPUTE_TEST_SLOT], &record, &code, &bad_row);
    let square = psv0(PSV0_INFO_SIZE, [8, 8, 1]);
    let line = compute_launch_line(&container_with_psv0(&shader, &square));
    assert!(
        line.starts_with("threads a group [8, 8, 1], user SGPRs 10, "),
        "{line}"
    );
    assert!(
        line.contains(", launch not taken: row kind 0x7f, which is not known"),
        "{line}"
    );
    let short = psv0(24, [64, 1, 1]);
    let line = compute_launch_line(&container_with_psv0(&shader, &short));
    assert!(
        line.starts_with(
            "threads a group not read (a PSV0 runtime info of 24 bytes, too short for the \
             threads a group), "
        ),
        "{line}"
    );
    assert!(compute_launch_line(b"DXBC").starts_with("launch not read: "));
}

/// `s_branch -1`: a branch to itself, a loop that never ends.
const BRANCH_TO_SELF: u32 = 0xbf82_ffff;

/// The HLSL line that sets a lowered entry's step limit to `limit`.
fn step_limit_line(limit: u32) -> String {
    format!("static const uint STEP_LIMIT = {limit}u;")
}

/// The texts of a branch-to-self program's entries made through each real
/// entry path with `limits`: vertex, pixel, mesh (its waves' pass), compute
/// and wide compute, beside the limit each kind should have.
fn branch_to_self_entries(limits: StepLimits) -> [(&'static str, String, u32); 5] {
    let looping = [BRANCH_TO_SELF, ENDPGM];
    let vertex = container(&looping);
    let pixel_program = [&[BRANCH_TO_SELF][..], &shipped_pixel_program()].concat();
    let record = pixel_record_for(1, IDENTITY_DWORDS as u32 + 1);
    let pixel = container_of(&fssm_with(
        &[PIXEL_STAGE],
        &record,
        &code(&pixel_program),
        &[],
    ));
    let (vertex, pixel) = draw_entries(&vertex, &pixel, &[ColourFormat::Abgr32], None, limits);
    let mesh_code = code(&looping);
    let (record, tail) = filled_record(FILLED_RECORD_BYTES, &mesh_code);
    let primitive = container_of(&fssm_with(&[PRIMITIVE_STAGE], &record, &mesh_code, &tail));
    let mesh = mesh_entry(&primitive, limits).0.unwrap().mesh.unwrap();
    let one_wave = psv0(PSV0_INFO_SIZE, [64, 1, 1]);
    let compute = compute_entry(&compute_container(&looping, &one_wave), limits).unwrap();
    let wide = compute_entry_wide(&compute.program, compute.group, compute.step_limit).unwrap();
    [
        ("vertex", vertex.unwrap().hlsl, limits.vertex),
        ("pixel", pixel.unwrap().hlsl, limits.pixel),
        ("mesh", mesh.waves_hlsl, limits.mesh),
        ("compute", compute.hlsl, limits.compute),
        ("wide compute", wide, limits.compute),
    ]
}

#[test]
fn every_gpu_entry_stops_a_runaway_loop_at_its_kinds_step_limit() {
    let built_in = branch_to_self_entries(StepLimits::BUILT_IN);
    let limits = [
        VERTEX_STEP_LIMIT,
        PIXEL_STEP_LIMIT,
        MESH_STEP_LIMIT,
        COMPUTE_STEP_LIMIT,
        COMPUTE_STEP_LIMIT,
    ];
    for ((kind, hlsl, limit), built) in built_in.iter().zip(limits) {
        assert_eq!(*limit, built, "{kind}");
        assert!(hlsl.contains(&step_limit_line(built)), "{kind}");
        // The interpreter stops the same loop at exactly that step.
        assert_eq!(
            anaconda_wave::Wave64::new().run(&[BRANCH_TO_SELF, ENDPGM], u64::from(built)),
            Err(anaconda_wave::Error::StepLimit {
                offset: 0,
                limit: u64::from(built)
            }),
            "{kind}"
        );
    }
    for (kind, hlsl, _) in branch_to_self_entries(StepLimits::from_switch(STEP_LIMITS_OFF)) {
        assert!(hlsl.contains(&step_limit_line(u32::MAX)), "{kind}");
    }
    let asked = 1000;
    for (kind, hlsl, _) in branch_to_self_entries(StepLimits::from_switch(asked)) {
        assert!(hlsl.contains(&step_limit_line(asked as u32)), "{kind}");
    }
}

#[test]
fn a_draw_or_dispatch_with_a_lane_at_the_step_limit_launches_no_more_lanes() {
    for (kind, hlsl, _) in branch_to_self_entries(StepLimits::BUILT_IN) {
        let launched = hlsl.matches("run_unless_limited();").count();
        let tested = hlsl.matches("if (stops[STOP_STEP_LIMIT] != 0u)").count();
        if kind == "mesh" || kind.contains("compute") {
            // A mesh waves pass has no stops buffer: the pixels it draws
            // have. A compute wave runs at most its own limit: a launch
            // test there would leave a later group unrun, which the group
            // interpreter does not do.
            assert_eq!((launched, tested), (0, 0), "{kind}");
        } else {
            assert_eq!((launched, tested), (1, 1), "{kind}");
        }
    }
}

#[test]
fn the_step_limit_switch_keeps_the_built_in_limits_removes_them_or_sets_one_for_all() {
    assert_eq!(
        StepLimits::from_switch(STEP_LIMITS_BUILT_IN),
        StepLimits::BUILT_IN
    );
    assert_eq!(
        StepLimits::from_switch(STEP_LIMITS_OFF),
        StepLimits::all(u32::MAX)
    );
    assert_eq!(StepLimits::from_switch(2), StepLimits::all(2));
    assert_eq!(
        StepLimits::from_switch(u64::from(u32::MAX)),
        StepLimits::all(u32::MAX)
    );
    assert_eq!(
        StepLimits::from_switch(u64::from(u32::MAX) + 1),
        StepLimits::all(u32::MAX),
        "past a u32: no limit"
    );
    // The one-lane kinds stop sooner than the wave kinds, whose step does
    // the work of a whole wave.
    let built_in = StepLimits::BUILT_IN;
    assert!(built_in.pixel < built_in.mesh && built_in.vertex < built_in.compute);
}
