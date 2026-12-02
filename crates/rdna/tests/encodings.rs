//! Hand-written word vectors for every encoding, decoded and printed.
//!
//! The words were assembled once with llvm-mc 18 (`-mcpu=gfx1030`) and the
//! texts are its disassembly; these tests need no llvm-mc. The second table
//! holds the cases where llvm-mc's output follows a rule of its own, one per
//! rule the decoder carries.

use anaconda_rdna::table::Field;
use anaconda_rdna::{
    decode, decode_wave, identify, Encoding, ErrorKind, InputMods, Modifiers, Program, Special,
    Value, Wave,
};

/// One instruction per encoding and extension: words and llvm-mc's text.
const ENCODINGS: &[(&[u32], &str)] = &[
    (&[0x8000_ff01, 0x1234_5678], "s_add_u32 s0, s1, 0x12345678"),
    (&[0xbe82_047e], "s_mov_b64 s[2:3], exec"),
    (&[0xb005_1234], "s_movk_i32 s5, 0x1234"),
    (&[0xbf06_c001], "s_cmp_eq_u32 s1, 64"),
    (&[0xbf8c_0321], "s_waitcnt vmcnt(1) expcnt(2) lgkmcnt(3)"),
    (&[0xbf84_fffc], "s_cbranch_scc0 65532"),
    (
        &[0xf408_0101, 0xfa00_0010],
        "s_load_dwordx4 s[4:7], s[2:3], 0x10",
    ),
    (&[0x0602_04f2], "v_add_f32_e32 v1, 1.0, v2"),
    (&[0x7e00_02f7], "v_mov_b32_e32 v0, -4.0"),
    (&[0x7c02_06f0], "v_cmp_lt_f32_e32 vcc_lo, 0.5, v3"),
    (
        &[0xd503_8200, 0x2002_0501],
        "v_add_f32_e64 v0, -v1, |v2| clamp",
    ),
    (
        &[0xd54b_0000, 0x0c0e_0501],
        "v_fma_f32 v0, v1, v2, v3 mul:2",
    ),
    (&[0xd70f_0400, 0x0002_0501], "v_add_co_u32 v0, s4, v1, v2"),
    (
        &[0xcc0f_4800, 0x1002_0501],
        "v_pk_add_f16 v0, v1, v2 op_sel:[1,0] op_sel_hi:[0,1]",
    ),
    (&[0xc800_0901], "v_interp_p1_f32_e32 v0, v1, attr2.y"),
    (
        &[0x7e02_02f9, 0x0005_0102],
        "v_mov_b32_sdwa v1, v2 dst_sel:BYTE_1 dst_unused:UNUSED_PAD src0_sel:WORD_1",
    ),
    (
        &[0x0600_04fa, 0xff00_b101],
        "v_add_f32_dpp v0, v1, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
    ),
    (
        &[0x0600_04e9, 0x0539_7701],
        "v_add_f32_dpp v0, v1, v2 dpp8:[7,6,5,4,3,2,1,0]",
    ),
    (
        &[0xd838_0804, 0x0003_0201],
        "ds_write2_b32 v1, v2, v3 offset0:4 offset1:8",
    ),
    (
        &[0xe030_5010, 0x8001_0102],
        "buffer_load_dword v1, v2, s[4:7], 0 offen offset:16 glc",
    ),
    (
        &[0xea05_0004, 0x0101_0100],
        "tbuffer_store_format_xy v[1:2], off, s[4:7], s1 format:[BUF_FMT_32_32_FLOAT] offset:4",
    ),
    (
        &[0xf080_0f08, 0x0082_0004],
        "image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    ),
    (
        &[0xf0a0_010a, 0x0082_0001, 0x0000_0905],
        "image_sample_c v0, [v1, v5, v9], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    ),
    (
        &[0xf800_180f, 0x0302_0100],
        "exp mrt0 v0, v1, v2, v3 done vm",
    ),
    (
        &[0xdc30_8ff8, 0x017d_0002],
        "global_load_dword v1, v[2:3], off offset:-8",
    ),
    (
        &[0xdc70_4004, 0x0003_0200],
        "scratch_store_dword off, v2, s3 offset:4",
    ),
    (
        &[0xdcc9_0000, 0x017d_0402],
        "flat_atomic_add v1, v[2:3], v4 glc",
    ),
];

/// Words where llvm-mc applies a rule of its own, and its text.
const RULES: &[(&[u32], &str)] = &[
    // v_nop keeps an extension dword; v_clrexcp ignores its src0 field.
    (&[0x7e00_00ea, 0xbf80_0000], "v_nop dpp8:[0,0,0,0,0,7,7,5] fi:1"),
    (&[0x7e00_82f9], "v_clrexcp"),
    // An image atomic with a data size it has no form for prints its default
    // form: one data dword and as many NSA addresses as the encoding holds.
    (
        &[0xf247_1342, 0x0000_02c0, 0xf591_b0fa],
        "image_atomic_add v2, [v192, v250, v176, v145], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_1D unorm slc tfe lwe",
    ),
    // Data past v255: the default form again.
    (
        &[0xf000_0300, 0x0000_ff01],
        "image_load v255, v1, s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_1D",
    ),
    // Addresses past v255: the default form again.
    (
        &[0xf1bc_0a00, 0x7545_e9fc],
        "image_sample_c_cd_cl_o v233, v[252:255], s[20:27], s[40:43] dmask:0xa dim:SQ_RSRC_IMG_1D a16",
    ),
    // dmask 0 is not printed.
    (
        &[0xf000_2040, 0x8006_0110],
        "image_load v1, v16, s[24:31] dim:SQ_RSRC_IMG_1D glc d16",
    ),
    // Scratch saddr 0x7f: no address at all.
    (&[0xdc70_4900, 0x2f7f_e0aa], "scratch_store_dword off, v224, off offset:-1792"),
    // A load to LDS has no data register.
    (&[0xe029_0006, 0x0004_1020], "buffer_load_ushort off, s[16:19], s0 offset:6 lds"),
    // MTBUF ignores tfe.
    (
        &[0xe800_0404, 0x018c_0001],
        "tbuffer_load_format_x v0, off, s[48:51], s1 format:[BUF_FMT_INVALID] offset:1028",
    ),
    // Cache invalidations print no modifiers.
    (&[0xe1c4_0064, 0x0011_082c], "buffer_gl0_inv"),
    // A negated constant is neg(..); a negated integer source is sext(..).
    (&[0xd503_0000, 0x2002_0280], "v_add_f32_e64 v0, neg(0), v1"),
    (&[0xd762_0203, 0x4000_0000], "v_ldexp_f32 v3, s0, sext(s0)"),
    (
        &[0x7600_02fa, 0xff40_e400],
        "v_ldexp_f16_dpp v0, v0, sext(v1) quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf",
    ),
    // DPP abs on an integer source does not print.
    (
        &[0x1b08_f8fa, 0xbf80_0000],
        "v_dot4c_i32_i8_dpp v132, v0, v124 quad_perm:[0,0,0,0] row_mask:0xb bank_mask:0xf",
    ),
    (
        &[0xd8d4_0043, 0x2900_0008],
        "ds_swizzle_b32 v41, v8 offset:swizzle(BITMASK_PERM,\"0001p\")",
    ),
    // Literal constants print by the opcode's class: a 32-bit value equal to
    // an inline constant prints as it; f16 sources read the low half.
    (&[0xba80_0000, 0xbf80_0000], "s_setreg_imm32_b32 hwreg(0, 0, 1), -1.0"),
    (&[0x6e00_02ff, 0x0000_3c00], "v_fmamk_f16 v0, 1.0, 0x3c00, v1"),
    // s_atc_probe: a small number, no cache bits.
    (&[0xf498_722a, 0x8571_053c], "s_atc_probe 0x48, s[84:85], s66 offset:-0xefac4"),
    // A null soffset with offset 0 prints as null.
    (&[0xf400_0001, 0xfa00_0000], "s_load_dword s0, s[2:3], null"),
    // ds_gws opcodes decode with gds.
    (&[0xd866_0000, 0x0000_0000], "ds_gws_init v0 gds"),
    // SGPR pairs align down to an even register.
    (&[0xbe83_0403], "s_mov_b64 s[2:3], s[2:3]"),
    // VOP1 SDWA prints clamp, omod and src0 sign extension, as VOP2 does.
    (
        &[0x7e02_02f9, 0x0006_2600],
        "v_mov_b32_sdwa v1, v0 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
    ),
    (
        &[0x7e24_4ef9, 0x0000_4022],
        "v_log_f32_sdwa v18, v34 mul:2 dst_sel:BYTE_0 dst_unused:UNUSED_PAD src0_sel:BYTE_0",
    ),
    (
        &[0x7e02_02f9, 0x000e_0600],
        "v_mov_b32_sdwa v1, sext(v0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
    ),
    (
        &[0x0202_dcf9, 0x0616_2600],
        "v_cndmask_b32_sdwa v1, -v0, v110, vcc_lo clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
    ),
    // v_nop keeps an SDWA dword whose only bits are destination selects.
    (&[0x7e00_00f9, 0x0000_1f00], "v_nop"),
    // VOPC SDWA writes an SGPR when bit 15 is set, else VCC.
    (
        &[0x7c02_04f9, 0x0006_8601],
        "v_cmp_lt_f32_sdwa s6, v1, v2 src0_sel:DWORD src1_sel:BYTE_0",
    ),
    (
        &[0x7c02_04f9, 0x0006_0601],
        "v_cmp_lt_f32_sdwa vcc_lo, v1, v2 src0_sel:DWORD src1_sel:BYTE_0",
    ),
    // VOP3b: the abs bits hold the carry-out SGPR.
    (&[0xd70f_0100, 0x0002_0501], "v_add_co_u32 v0, s1, v1, v2"),
    // s_endpgm prints its immediate when it is not zero.
    (&[0xbf81_0005], "s_endpgm 5"),
    // A FLAT atomic without glc returns nothing.
    (&[0xdcc8_0000, 0x017d_0402], "flat_atomic_add v[2:3], v4"),
    // A GLOBAL load to LDS writes no VGPR.
    (
        &[0xde21_a488, 0x007d_0010],
        "global_load_ubyte v[16:17], off offset:1160 glc lds",
    ),
    // An NSA form holds at least two addresses: one address prints the
    // default form, four addresses.
    (
        &[0xf000_0102, 0x0000_0201, 0x0403_0201],
        "image_load v2, [v1, v1, v2, v3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_1D",
    ),
    // More addresses than any form holds: the default form.
    (
        &[0xf004_0138, 0x0000_0201],
        "image_load_mip v2, v1, s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA_ARRAY",
    ),
];

fn check(table: &[(&[u32], &str)]) {
    for (words, text) in table {
        let (inst, len) = decode(words, 0).unwrap_or_else(|e| panic!("{words:08x?} ({text}): {e}"));
        assert_eq!(
            inst.to_string()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            *text
        );
        assert_eq!(len, words.len(), "{text}: size");
        assert_eq!(inst.dwords, len);
    }
}

#[test]
fn every_encoding_decodes_and_prints() {
    check(ENCODINGS);
    // Each encoding is covered.
    for encoding in Encoding::ALL {
        assert!(
            ENCODINGS
                .iter()
                .any(|(w, _)| identify(w[0]) == Some(encoding)),
            "{encoding} has no vector"
        );
    }
}

#[test]
fn llvm_rules_are_followed() {
    check(RULES);
}

#[test]
fn operands_are_exact() {
    // s_add_u32 s0, s1, 0x12345678
    let (inst, _) = decode(&[0x8000_ff01, 0x1234_5678], 0).unwrap();
    assert_eq!(inst.encoding, Encoding::Sop2);
    assert_eq!(
        inst.operand(Field::Sdst).unwrap().value,
        Value::Sgpr {
            first: 0,
            count: 1,
            misaligned: false
        }
    );
    assert_eq!(
        inst.operand(Field::Ssrc1).unwrap().value,
        Value::Literal(0x1234_5678)
    );
    // s_mov_b64 s[2:3], exec
    let (inst, _) = decode(&[0xbe82_047e], 0).unwrap();
    assert_eq!(
        inst.operand(Field::Ssrc0).unwrap().value,
        Value::Special {
            reg: Special::ExecLo,
            count: 2
        }
    );
    // v_add_f32_e64 v0, -v1, |v2| clamp
    let (inst, _) = decode(&[0xd503_8200, 0x2002_0501], 0).unwrap();
    let src0 = inst.operand(Field::Src0).unwrap();
    assert_eq!(src0.value, Value::Vgpr { first: 1, count: 1 });
    assert_eq!(
        src0.input,
        InputMods {
            neg: true,
            abs: false,
            sext: false
        }
    );
    assert!(inst.operand(Field::Src1).unwrap().input.abs);
    assert!(matches!(
        inst.modifiers,
        Modifiers::Vop3 { clamp: true, .. }
    ));
    // image_sample_c v0, [v1, v5, v9], ...: non-sequential addresses.
    let (inst, len) = decode(&[0xf0a0_010a, 0x0082_0001, 0x0000_0905], 0).unwrap();
    assert_eq!(len, 3);
    assert_eq!(
        inst.operand(Field::Vaddr).unwrap().value,
        Value::VgprList(vec![1, 5, 9])
    );
}

#[test]
fn lane_masks_follow_the_wave_size() {
    // v_cmp_lt_f32_e32 writes vcc_lo in wave32 and vcc in wave64.
    let words = [0x7c02_06f0];
    let (w32, _) = decode_wave(&words, 0, Wave::Wave32).unwrap();
    let (w64, _) = decode_wave(&words, 0, Wave::Wave64).unwrap();
    assert_eq!(w32.to_string(), "v_cmp_lt_f32_e32 vcc_lo, 0.5, v3");
    assert_eq!(w64.to_string(), "v_cmp_lt_f32_e32 vcc, 0.5, v3");
    // v_add_co_u32's carry-out is one SGPR or a pair.
    let words = [0xd70f_0400, 0x0002_0501];
    let (w64, _) = decode_wave(&words, 0, Wave::Wave64).unwrap();
    assert_eq!(w64.to_string(), "v_add_co_u32 v0, s[4:5], v1, v2");
}

#[test]
fn unknown_opcode_is_an_error_with_offset_and_word() {
    // SOP1 opcode 0xff does not exist.
    let words = [0xbf80_0000, 0xbe80_ff00];
    let e = decode(&words, 1).unwrap_err();
    assert_eq!(e.offset, 1);
    assert_eq!(e.word, 0xbe80_ff00);
    assert_eq!(
        e.kind,
        ErrorKind::UnknownOpcode {
            encoding: Encoding::Sop1,
            opcode: 0xff
        }
    );
    assert!(e.to_string().contains("0xbe80ff00"), "{e}");
}

#[test]
fn unknown_encoding_is_an_error() {
    let word = 0xfc00_0000;
    assert_eq!(identify(word), None);
    let e = decode(&[word], 0).unwrap_err();
    assert_eq!(e.kind, ErrorKind::UnknownEncoding);
}

#[test]
fn missing_dwords_are_an_error() {
    // s_add_u32 with its literal cut off.
    let e = decode(&[0x8000_ff01], 0).unwrap_err();
    assert_eq!(
        e.kind,
        ErrorKind::Truncated {
            needed: 2,
            available: 1
        }
    );
    let e = decode(&[0xbf80_0000], 1).unwrap_err();
    assert_eq!(e.kind, ErrorKind::OutOfRange);
}

#[test]
fn program_walks_until_the_first_error() {
    // s_add_u32 (2 dwords), v_add_f32_e32, then an unknown word.
    let words = [
        0x8000_ff01,
        0x1234_5678,
        0x0602_04f2,
        0xfc00_0000,
        0xbf80_0000,
    ];
    let walked: Vec<_> = Program::new(&words, Wave::Wave32).collect();
    assert_eq!(walked.len(), 3);
    let offsets: Vec<usize> = walked
        .iter()
        .filter_map(|r| r.as_ref().ok().map(|(at, _)| *at))
        .collect();
    assert_eq!(offsets, [0, 2]);
    let e = walked[2].as_ref().unwrap_err();
    assert_eq!((e.offset, e.kind), (3, ErrorKind::UnknownEncoding));
}

#[test]
fn image_fields_an_opcode_cannot_take_are_errors() {
    // image_atomic_add with d16.
    let e = decode(&[0xf044_0100, 0x8000_0000], 0).unwrap_err();
    assert_eq!(
        e.kind,
        ErrorKind::BadModifier {
            modifier: "d16",
            value: 1
        }
    );
    // image_sample with two NSA dwords: its addresses fit in one.
    let e = decode(&[0xf080_0104, 0, 0, 0], 0).unwrap_err();
    assert_eq!(
        e.kind,
        ErrorKind::BadModifier {
            modifier: "nsa",
            value: 2
        }
    );
}

/// Words llvm-mc 18 refuses ("invalid instruction encoding"), and why we do.
const REFUSED: &[(&[u32], ErrorKind)] = &[
    // A tuple that starts on a register with no tuple form.
    (
        &[0xbe80_046b],
        ErrorKind::BadOperand {
            field: Field::Ssrc0,
            code: 107,
        },
    ),
    (
        &[0xbe80_047c],
        ErrorKind::BadOperand {
            field: Field::Ssrc0,
            code: 124,
        },
    ),
    (
        &[0xbefc_0480],
        ErrorKind::BadOperand {
            field: Field::Sdst,
            code: 124,
        },
    ),
    (
        &[0x7c40_006b],
        ErrorKind::BadOperand {
            field: Field::Src0,
            code: 107,
        },
    ),
    (
        &[0xe80f_0000, 0x001f_0000],
        ErrorKind::BadOperand {
            field: Field::Srsrc,
            code: 124,
        },
    ),
    (
        &[0xf40c_1af6, 0x045b_a161],
        ErrorKind::BadOperand {
            field: Field::Sdata,
            code: 107,
        },
    ),
    // Tuples past the last VGPR, SGPR or TTMP.
    (
        &[0x7c40_01ff],
        ErrorKind::BadOperand {
            field: Field::Src0,
            code: 511,
        },
    ),
    (
        &[0xdc38_8000, 0xfe7d_0000],
        ErrorKind::BadOperand {
            field: Field::Vdst,
            code: 510,
        },
    ),
    (
        &[0xe80f_0000, 0x2fc6_fec1],
        ErrorKind::BadOperand {
            field: Field::Vdata,
            code: 510,
        },
    ),
    (
        &[0xf42f_f992, 0x4400_0100],
        ErrorKind::BadOperand {
            field: Field::Sdata,
            code: 102,
        },
    ),
    (
        &[0xf40f_5ee2, 0xbde3_f9b3],
        ErrorKind::BadOperand {
            field: Field::Sdata,
            code: 123,
        },
    ),
    // Operand kinds the opcode's field does not take (flagged by llvm-mc).
    (
        &[0xd400_00a1, 0x0000_5981],
        ErrorKind::BadOperand {
            field: Field::Vdst,
            code: 161,
        },
    ),
    (
        &[0xbee6_2081],
        ErrorKind::BadOperand {
            field: Field::Ssrc0,
            code: 129,
        },
    ),
    (
        &[0x8800_41fe],
        ErrorKind::BadOperand {
            field: Field::Ssrc0,
            code: 254,
        },
    ),
    (
        &[0x7ed0_8646],
        ErrorKind::BadOperand {
            field: Field::Src0,
            code: 70,
        },
    ),
    // Extensions the opcode does not have.
    (
        &[0x7c04_00e9, 0x0101_0000],
        ErrorKind::UnsupportedExtension {
            encoding: Encoding::Vopc,
            opcode: 0x02,
            extension: "dpp8",
        },
    ),
    (
        &[0x7c45_7ef9, 0x0060_1401],
        ErrorKind::UnsupportedExtension {
            encoding: Encoding::Vopc,
            opcode: 0x22,
            extension: "sdwa",
        },
    ),
    (
        &[0x7e00_04ea, 0x8246_0405],
        ErrorKind::UnsupportedExtension {
            encoding: Encoding::Vop1,
            opcode: 0x02,
            extension: "dpp8",
        },
    ),
    (
        &[0x78eb_a8e9, 0x4229_58d5],
        ErrorKind::UnsupportedExtension {
            encoding: Encoding::Vop2,
            opcode: 0x3c,
            extension: "dpp8",
        },
    ),
    (
        &[0x7e80_20f9, 0x2000_0810],
        ErrorKind::UnsupportedExtension {
            encoding: Encoding::Vop1,
            opcode: 0x10,
            extension: "sdwa",
        },
    ),
    // Modifiers the opcode does not take.
    (
        &[0xdc20_2000, 0x007d_0000],
        ErrorKind::BadModifier {
            modifier: "lds",
            value: 1,
        },
    ),
    (
        &[0xdc58_a000, 0x0a7d_a607],
        ErrorKind::BadModifier {
            modifier: "lds",
            value: 1,
        },
    ),
    (
        &[0x1a00_9afa, 0x24d1_78c9],
        ErrorKind::BadModifier {
            modifier: "dpp_ctrl",
            value: 0x178,
        },
    ),
    // v_interp_mov_f32_e64 has no high half.
    (
        &[0xd602_c2e7, 0x101a_81cd],
        ErrorKind::BadModifier {
            modifier: "high",
            value: 1,
        },
    ),
    // ds_nop takes neither gds nor an offset; ds_gws_init needs gds.
    (
        &[0xd852_0000, 0x0000_0000],
        ErrorKind::BadModifier {
            modifier: "gds",
            value: 1,
        },
    ),
    (
        &[0xd850_0005, 0x0000_0000],
        ErrorKind::BadModifier {
            modifier: "offset",
            value: 5,
        },
    ),
    (
        &[0xd864_0000, 0x0000_0000],
        ErrorKind::BadModifier {
            modifier: "gds",
            value: 0,
        },
    ),
    // A buffer load to LDS has no status dword.
    (
        &[0xe001_0000, 0x0080_0000],
        ErrorKind::BadModifier {
            modifier: "tfe",
            value: 1,
        },
    ),
    // A ray test takes dim 0 only, no dlc, and no default form.
    (
        &[0xf198_9f09, 0x0000_0400],
        ErrorKind::BadModifier {
            modifier: "dim",
            value: 1,
        },
    ),
    (
        &[0xf198_9f81, 0x0000_0400],
        ErrorKind::BadModifier {
            modifier: "dlc",
            value: 1,
        },
    ),
    (
        &[0xf198_9f05, 0x0000_0400, 0, 0],
        ErrorKind::BadModifier {
            modifier: "nsa",
            value: 2,
        },
    ),
];

#[test]
fn words_llvm_mc_refuses_are_errors() {
    for (words, kind) in REFUSED {
        let e = decode(words, 0).expect_err(&format!("{words:08x?} decoded"));
        assert_eq!(e.kind, *kind, "{words:08x?}");
    }
}

/// llvm-mc decodes v_nop alone when the DPP16 or SDWA dword names a source,
/// has source modifiers or sets a select v_nop lacks (it warns on the next
/// dword).
#[test]
fn v_nop_with_an_extension_dword_it_cannot_take_is_one_dword() {
    for words in [
        [0x7e00_00fa, 0xff10_e400],
        [0x7e00_00fa, 0xff00_e401],
        [0x7e00_00f9, 0x0006_0000],
        [0x7e00_00f9, 0x0020_0000],
    ] {
        let (inst, len) = decode(&words, 0).unwrap();
        assert_eq!(
            (inst.to_string(), len),
            ("v_nop".to_string(), 1),
            "{words:08x?}"
        );
    }
}

#[test]
fn v_nop_without_its_extension_dword_is_one_dword() {
    let (inst, len) = decode(&[0x7e00_00ea], 0).unwrap();
    assert_eq!((inst.to_string(), len), ("v_nop".to_string(), 1));
}
