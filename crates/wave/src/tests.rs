//! Programs run on the interpreter, one per wave operation, with the
//! results the ISA gives written out lane by lane.
//!
//! Each instruction is written as llvm-mc prints it, with the words llvm-mc
//! assembled it to (gfx1030, wave64). [`program`] checks that every line
//! decodes to its text, and the decoder's text is cross-checked against
//! llvm-mc's, so the words do what the text says without llvm-mc at test
//! time. The refusal table also holds words llvm-mc only disassembles, or
//! refuses, and so do a few rows whose text shows half of their literal or
//! none of it; each such line says so.

use crate::access::INLINE_HIGH_WORD;
use crate::export::{Exported, PRIMITIVE_FIELDS, REPEATED, SOURCES};
use crate::input::{setup, setup_halves, Param, Tag, NOT_THE_PRIM_MASK};
use crate::launch::{
    crosses, packing_difference, reads_mask_as_number, refusal_unlaunched, refusal_with_helpers,
    stays_in_quad, CROSSES_UNLAUNCHED, HELPER_FIRST, HELPER_MASK, HELPER_STORE, LANE_NOT_LAUNCHED,
    MASK_AS_NUMBER,
};
use crate::memory::{
    widened, Memory, Number, Typed, ADD_TID, ADD_TID_ENABLE, DESCRIPTOR, DWORD_BYTES,
    ELEMENT_STRADDLES, FORMAT, FORMAT_SHIFT, HALF_NAN, LOAD_POINTER, NOT_GIVEN, NO_BOUND, OOB_MODE,
    OOB_SELECT_BITS, OOB_SELECT_RAW, OOB_SELECT_SHIFT, OOB_SELECT_STRUCTURED, RAW_BOUNDED,
    RAW_DWORDS, SCALAR_PAST_BOUND, SCALAR_UNALIGNED, SELECT, SELECTS_ONE, SELECT_BITS, SELECT_MASK,
    SELECT_ONE, SELECT_X, SELECT_ZERO, SOFFSET_RANGE, STORE_VALUE, STRADDLES, STRIDE_SHIFT,
    SWIZZLED, SWIZZLE_ENABLE, TYPED_FIELDS, TYPED_FORMATS, TYPE_BITS, UNALIGNED,
};
use crate::mesh::{MESSAGE, SECOND_ALLOC};
use crate::scalar::{
    extracted, extracted_signed, COMPARE_CONSTANT, COUNTER_WAITS, FIELD_WIDTH, MODE_DENORMALS_KEPT,
    MODE_HALF_ROUND, MODE_ROUND, PURE, REGISTER_BITS, SIGNED_FIELD_END,
};
use crate::store::{
    ATOMIC_RETURN, READ_ONLY, SHARED_BARRIER, STORE_CHANNELS, STORE_SELECT, VERTEX_WRITE,
};
use crate::vector::{plain, COMPARES, LANEWISE, PAST_THE_VGPRS};
use crate::{
    base_name, double, float, Error, Refusal, Wave64, HALF_LANES, HALVES, LANES, QUAD_LANES, VGPRS,
};
use anaconda_rdna::{decode_wave, Encoding, ErrorKind, Instruction, Modifiers, Wave};
use std::cmp::Ordering::{self, Equal, Greater, Less};

mod narrow;
mod pixel_store;

/// One instruction: its text and its words.
pub(crate) type Line = (&'static str, &'static [u32]);
/// A lane's expected value or source lane.
type ByLane<T> = fn(usize) -> T;

/// More steps than any test program takes.
pub(crate) const STEP_LIMIT: u64 = 1_000;
/// Every lane active.
pub(crate) const ALL_LANES: u64 = u64::MAX;
/// A value no test writes: a lane that still holds it was left alone.
pub(crate) const UNTOUCHED: u32 = 0xdead_beef;
/// An SGPR pair that holds `UNTOUCHED` in both dwords.
const UNTOUCHED_PAIR: u64 = (UNTOUCHED as u64) << u32::BITS | UNTOUCHED as u64;
/// What the tests put in v0: lane `l` holds `SOURCE + l`.
const SOURCE: u32 = 100;

pub(crate) const ENDPGM: Line = ("s_endpgm", &[0xbf810000]);
const NOP: Line = ("s_nop 0", &[0xbf800000]);

/// Concatenates `lines`, checking each decodes to exactly its words and
/// prints as its text.
pub(crate) fn program(lines: &[Line]) -> Vec<u32> {
    program_of(Wave::Wave64, lines)
}

/// As [`program`], for waves of size `size`.
fn program_of(size: Wave, lines: &[Line]) -> Vec<u32> {
    let mut words = Vec::new();
    for (text, encoded) in lines {
        let (inst, len) = decode_wave(encoded, 0, size).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(len, encoded.len(), "{text}: dwords");
        let printed = inst.to_string();
        assert_eq!(
            printed.split_whitespace().collect::<Vec<_>>(),
            text.split_whitespace().collect::<Vec<_>>(),
            "the words of {text:?} decode as {printed:?}"
        );
        words.extend_from_slice(encoded);
    }
    words
}

fn run(wave: &mut Wave64, lines: &[Line]) -> Result<u64, Error> {
    wave.run(&program_of(wave.wave, lines), STEP_LIMIT)
}

/// The decoded instruction of `line`.
pub(crate) fn decoded(line: Line) -> Instruction {
    program(&[line]);
    decode_wave(line.1, 0, Wave::Wave64).unwrap().0
}

/// Everything a test program can change: the scalar state and v0..v2 of
/// every lane.
fn snapshot(wave: &Wave64) -> (Vec<u32>, u64, u64, u32, bool, Vec<u32>) {
    let vgprs = (0..3)
        .flat_map(|reg| (0..LANES).map(move |l| (reg, l)))
        .map(|(reg, l)| wave.vgpr(reg, l))
        .collect();
    (
        wave.sgprs.to_vec(),
        wave.vcc,
        wave.exec,
        wave.m0,
        wave.scc,
        vgprs,
    )
}

/// Sets VGPR `reg` of every lane to `value(lane)`.
fn fill(wave: &mut Wave64, reg: u8, value: impl Fn(usize) -> u32) {
    for lane in 0..LANES {
        wave.set_vgpr(reg, lane, value(lane));
    }
}

/// Checks VGPR `reg` of every lane against `want(lane)`.
fn expect(wave: &Wave64, reg: u8, want: impl Fn(usize) -> u32) {
    let got: Vec<u32> = (0..LANES).map(|l| wave.vgpr(reg, l)).collect();
    let want: Vec<u32> = (0..LANES).map(want).collect();
    assert_eq!(got, want, "v{reg} by lane");
}

/// A wave with every lane active, v0 = `SOURCE + lane` and v1 untouched.
fn source_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |l| SOURCE + l as u32);
    fill(&mut wave, 1, |_| UNTOUCHED);
    wave
}

pub(crate) fn pair(wave: &Wave64, first: usize) -> u64 {
    u64::from(wave.sgprs[first]) | u64::from(wave.sgprs[first + 1]) << 32
}

pub(crate) fn set_pair(wave: &mut Wave64, first: usize, value: u64) {
    wave.sgprs[first] = value as u32;
    wave.sgprs[first + 1] = (value >> 32) as u32;
}

/// The refusal a run stopped on.
pub(crate) fn refusal(result: Result<u64, Error>) -> Refusal {
    match result {
        Err(Error::Refused { refusal, .. }) => refusal,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// Lanes above `lane`, as a wave lane mask.
fn lanes_above(lane: u32) -> u64 {
    !((1u64 << (lane + 1)) - 1)
}

// --- Lane numbers and lane masks -------------------------------------------

const MBCNT_LO_ALL: Line = ("v_mbcnt_lo_u32_b32 v0, -1, 0", &[0xd7650000, 0x000100c1]);
const MBCNT_HI_ALL: Line = ("v_mbcnt_hi_u32_b32 v0, -1, v0", &[0xd7660000, 0x000200c1]);
const MBCNT_LO_S0: Line = ("v_mbcnt_lo_u32_b32 v1, s0, 0", &[0xd7650001, 0x00010000]);
const MBCNT_HI_S1: Line = ("v_mbcnt_hi_u32_b32 v1, s1, v1", &[0xd7660001, 0x00020201]);

#[test]
fn mbcnt_numbers_the_lanes_of_both_halves() {
    let mask = 0x0f0f_f0f0_aaaa_5555u64;
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    set_pair(&mut wave, 0, mask);
    run(
        &mut wave,
        &[MBCNT_LO_ALL, MBCNT_HI_ALL, MBCNT_LO_S0, MBCNT_HI_S1, ENDPGM],
    )
    .unwrap();
    expect(&wave, 0, |l| l as u32);
    expect(&wave, 1, |l| (mask & ((1u64 << l) - 1)).count_ones());
}

#[test]
fn inactive_lanes_keep_their_vgprs() {
    let exec = 0x0000_ffff_ffff_0000;
    let mut wave = Wave64::new();
    wave.exec = exec;
    fill(&mut wave, 0, |_| UNTOUCHED);
    run(&mut wave, &[MBCNT_LO_ALL, MBCNT_HI_ALL, ENDPGM]).unwrap();
    expect(&wave, 0, |l| {
        if exec >> l & 1 == 1 {
            l as u32
        } else {
            UNTOUCHED
        }
    });
}

const CMP_GT_40_S4: Line = ("v_cmp_gt_u32_e64 s[4:5], v0, 40", &[0xd4c40004, 0x00015100]);
const CMP_LT_3_VCC: Line = ("v_cmp_lt_u32_e32 vcc, 3, v0", &[0x7d820083]);

#[test]
fn compares_write_zero_for_inactive_lanes_and_halves() {
    for exec in [
        0x00ff_00ff_00ff_00ff,
        0x0000_0000_ffff_ffff,
        0xffff_ffff_0000_0000,
        0,
    ] {
        let mut wave = Wave64::new();
        wave.exec = exec;
        fill(&mut wave, 0, |l| l as u32);
        set_pair(&mut wave, 4, ALL_LANES);
        wave.vcc = ALL_LANES;
        run(&mut wave, &[CMP_GT_40_S4, CMP_LT_3_VCC, ENDPGM]).unwrap();
        assert_eq!(pair(&wave, 4), exec & lanes_above(40), "exec {exec:#x}");
        assert_eq!(wave.vcc, exec & lanes_above(3), "exec {exec:#x}");
    }
}

const CMPX_GT_32: Line = ("v_cmpx_gt_u32_e32 32, v0", &[0x7da800a0]);
const CBRANCH_EXECZ_1: Line = ("s_cbranch_execz 1", &[0xbf880001]);
const MOV_V1_7: Line = ("v_mov_b32_e32 v1, 7", &[0x7e020287]);

#[test]
fn cmpx_narrows_exec_and_execz_branches_past_the_body() {
    let body = [CMPX_GT_32, CBRANCH_EXECZ_1, MOV_V1_7, ENDPGM];
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |l| l as u32);
    fill(&mut wave, 1, |_| UNTOUCHED);
    run(&mut wave, &body).unwrap();
    assert_eq!(wave.exec, 0xffff_ffff, "32 > lane keeps the low half");
    expect(&wave, 1, |l| if l < 32 { 7 } else { UNTOUCHED });

    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |_| SOURCE);
    fill(&mut wave, 1, |_| UNTOUCHED);
    assert_eq!(run(&mut wave, &body), Ok(3), "the move is branched over");
    assert_eq!(wave.exec, 0);
    expect(&wave, 1, |_| UNTOUCHED);
}

const ADD_CO: Line = ("v_add_co_u32 v4, vcc, v0, v2", &[0xd70f6a04, 0x00020500]);
const ADD_CO_CI: Line = ("v_add_co_ci_u32_e32 v5, vcc, v1, v3, vcc", &[0x500a0701]);

#[test]
fn carries_chain_lane_by_lane_and_are_zero_for_inactive_lanes() {
    let a = |l: usize| (l as u64) << 32 | (l as u64 * 0x0500_0000) & 0xffff_ffff;
    let b = |l: usize| 0xffff_ffff_8000_0000 + l as u64;
    let exec = 0x5555_5555_ffff_0000u64;
    let mut wave = Wave64::new();
    wave.exec = exec;
    wave.vcc = ALL_LANES;
    fill(&mut wave, 0, |l| a(l) as u32);
    fill(&mut wave, 1, |l| (a(l) >> 32) as u32);
    fill(&mut wave, 2, |l| b(l) as u32);
    fill(&mut wave, 3, |l| (b(l) >> 32) as u32);
    fill(&mut wave, 4, |_| UNTOUCHED);
    fill(&mut wave, 5, |_| UNTOUCHED);
    run(&mut wave, &[ADD_CO, ADD_CO_CI, ENDPGM]).unwrap();
    let sum = |l: usize| u128::from(a(l)) + u128::from(b(l));
    let active = |l: usize| exec >> l & 1 == 1;
    expect(
        &wave,
        4,
        |l| if active(l) { sum(l) as u32 } else { UNTOUCHED },
    );
    expect(&wave, 5, |l| {
        if active(l) {
            (sum(l) >> 32) as u32
        } else {
            UNTOUCHED
        }
    });
    let carries = (0..LANES).filter(|l| active(*l) && sum(*l) >> 64 == 1);
    assert_eq!(wave.vcc, carries.fold(0, |m, l| m | 1 << l));
}

const CMP_LT_20_VCC: Line = ("v_cmp_lt_u32_e32 vcc, 20, v0", &[0x7d820094]);
const AND_SAVEEXEC_VCC: Line = ("s_and_saveexec_b64 s[0:1], vcc", &[0xbe80246a]);
const MOV_V1_1: Line = ("v_mov_b32_e32 v1, 1", &[0x7e020281]);
const ANDN2_SAVEEXEC_S2: Line = ("s_andn2_saveexec_b64 s[2:3], s[0:1]", &[0xbe822700]);
const MOV_V1_2: Line = ("v_mov_b32_e32 v1, 2", &[0x7e020282]);
const RESTORE_EXEC: Line = ("s_mov_b64 exec, s[0:1]", &[0xbefe0400]);
const ADD_V2_10: Line = ("v_add_nc_u32_e32 v2, 10, v1", &[0x4a04028a]);

#[test]
fn saveexec_runs_an_if_and_an_else_then_restores_exec() {
    let exec = ALL_LANES & !1;
    let mut wave = Wave64::new();
    wave.exec = exec;
    fill(&mut wave, 0, |l| l as u32);
    fill(&mut wave, 1, |_| UNTOUCHED);
    fill(&mut wave, 2, |_| UNTOUCHED);
    let lines = [
        CMP_LT_20_VCC,
        AND_SAVEEXEC_VCC,
        MOV_V1_1,
        ANDN2_SAVEEXEC_S2,
        MOV_V1_2,
        RESTORE_EXEC,
        ADD_V2_10,
        ENDPGM,
    ];
    run(&mut wave, &lines).unwrap();
    let branch = |l: usize| match l {
        0 => UNTOUCHED,
        1..=20 => 2,
        _ => 1,
    };
    expect(&wave, 1, branch);
    expect(
        &wave,
        2,
        |l| if l == 0 { UNTOUCHED } else { branch(l) + 10 },
    );
    assert_eq!(wave.exec, exec);
    assert_eq!(pair(&wave, 2), lanes_above(20), "the if's lanes");
    assert!(wave.scc, "the else had lanes");
}

// --- Every lane-wise opcode ------------------------------------------------

/// Source 0 (v0) and source 1 (v2) of lane `l`: entry `l % 4`. Shift
/// amounts of 20, 0, 33 and 31; sums and differences that carry or borrow.
const LANEWISE_INPUTS: [(u32, u32); 4] = [
    (0x0000_0014, 0xffff_fffe),
    (0x8000_0000, 0x8000_0000),
    (0x0000_0021, 0x8000_00f0),
    (0xffff_ffff, 0x0000_0000),
];
/// The carry-in and select mask, in VCC and s[4:5]: inputs 0 and 2 in the
/// low half and 1 and 3 in the high half, so the halves differ.
const MASK_IN: u64 = 0xaaaa_aaaa_5555_5555;

/// Where a lane-wise opcode writes its lane mask.
#[derive(Clone, Copy, Debug)]
enum MaskTo {
    Vcc,
    Exec,
    S4,
}

/// A lane-wise opcode with its v1 results and lane-mask bits, by input:
/// the low half's four, then the high half's. `None`: it writes no VGPR or
/// no lane mask.
type LanewiseCase = (
    Line,
    Option<[u32; HALVES * LANEWISE_INPUTS.len()]>,
    Option<(MaskTo, u8)>,
);

/// The results the ISA gives for [`LANEWISE_INPUTS`], worked out apart from
/// the interpreter.
const LANEWISE_CASES: &[LanewiseCase] = &[
    (
        ("v_alignbyte_b32 v1, v0, v0, 1", &[0xd54f0001, 0x02060100]),
        Some([
            0x14000000, 0x00800000, 0x21000000, 0xffffffff, 0x14000000, 0x00800000, 0x21000000,
            0xffffffff,
        ]),
        None,
    ),
    // The high word of v1 is kept.
    (
        ("v_add_nc_u16 v1, v0, v2", &[0xd7030001, 0x00020500]),
        Some([
            0xdead0012, 0xdead0000, 0xdead0111, 0xdeadffff, 0xdead0012, 0xdead0000, 0xdead0111,
            0xdeadffff,
        ]),
        None,
    ),
    (
        ("v_alignbit_b32 v1, v0, v0, 7", &[0xd54e0001, 0x021e0100]),
        Some([
            0x28000000, 0x01000000, 0x42000000, 0xffffffff, 0x28000000, 0x01000000, 0x42000000,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_mul_i32_i24_e32 v1, v0, v2", &[0x12020500]),
        Some([
            0xffffffd8, 0x00000000, 0x00001ef0, 0x00000000, 0xffffffd8, 0x00000000, 0x00001ef0,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_mul_hi_i32_i24_e32 v1, v0, v2", &[0x14020500]),
        Some([
            0xffffffff, 0x00000000, 0x00000000, 0x00000000, 0xffffffff, 0x00000000, 0x00000000,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_mul_hi_i32 v1, v0, v2", &[0xd56c0001, 0x00020500]),
        Some([
            0xffffffff, 0x40000000, 0xffffffef, 0x00000000, 0xffffffff, 0x40000000, 0xffffffef,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_bfm_b32 v1, v0, v2", &[0xd7630001, 0x00020500]),
        Some([
            0xc0000000, 0x00000000, 0x00010000, 0x7fffffff, 0xc0000000, 0x00000000, 0x00010000,
            0x7fffffff,
        ]),
        None,
    ),
    // The high word of v1 is kept.
    (
        ("v_lshlrev_b16 v1, v0, v2", &[0xd7140001, 0x00020500]),
        Some([
            0xdeadffe0, 0xdead0000, 0xdead01e0, 0xdead0000, 0xdeadffe0, 0xdead0000, 0xdead01e0,
            0xdead0000,
        ]),
        None,
    ),
    (
        ("v_lshrrev_b16 v1, v0, v2", &[0xd7070001, 0x00020500]),
        Some([
            0xdead0fff, 0xdead0000, 0xdead0078, 0xdead0000, 0xdead0fff, 0xdead0000, 0xdead0078,
            0xdead0000,
        ]),
        None,
    ),
    (
        ("v_ashrrev_i16 v1, v0, v2", &[0xd7080001, 0x00020500]),
        Some([
            0xdeadffff, 0xdead0000, 0xdead0078, 0xdead0000, 0xdeadffff, 0xdead0000, 0xdead0078,
            0xdead0000,
        ]),
        None,
    ),
    (
        ("v_mov_b32_e32 v1, v0", &[0x7e020300]),
        Some([
            0x00000014, 0x80000000, 0x00000021, 0xffffffff, 0x00000014, 0x80000000, 0x00000021,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_not_b32_e32 v1, v0", &[0x7e026f00]),
        Some([
            0xffffffeb, 0x7fffffff, 0xffffffde, 0x00000000, 0xffffffeb, 0x7fffffff, 0xffffffde,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_bfrev_b32_e32 v1, v0", &[0x7e027100]),
        Some([
            0x28000000, 0x00000001, 0x84000000, 0xffffffff, 0x28000000, 0x00000001, 0x84000000,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_bfrev_b32_e32 v1, -2", &[0x7e0270c2]),
        Some([
            0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff,
            0x7fffffff,
        ]),
        None,
    ),
    (
        ("v_add_nc_u32_e32 v1, v0, v2", &[0x4a020500]),
        Some([
            0x00000012, 0x00000000, 0x80000111, 0xffffffff, 0x00000012, 0x00000000, 0x80000111,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_sub_nc_u32_e32 v1, v0, v2", &[0x4c020500]),
        Some([
            0x00000016, 0x00000000, 0x7fffff31, 0xffffffff, 0x00000016, 0x00000000, 0x7fffff31,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_subrev_nc_u32_e32 v1, v0, v2", &[0x4e020500]),
        Some([
            0xffffffea, 0x00000000, 0x800000cf, 0x00000001, 0xffffffea, 0x00000000, 0x800000cf,
            0x00000001,
        ]),
        None,
    ),
    (
        ("v_mul_lo_u32 v1, v0, v2", &[0xd5690001, 0x00020500]),
        Some([
            0xffffffd8, 0x00000000, 0x80001ef0, 0x00000000, 0xffffffd8, 0x00000000, 0x80001ef0,
            0x00000000,
        ]),
        None,
    ),
    // 20 * (2^32 - 2), 2^31 squared, and 33 * (2^31 + 240).
    (
        ("v_mul_hi_u32 v1, v0, v2", &[0xd56a0001, 0x00020500]),
        Some([
            0x00000013, 0x40000000, 0x00000010, 0x00000000, 0x00000013, 0x40000000, 0x00000010,
            0x00000000,
        ]),
        None,
    ),
    // v2 shifted by v0's low 5 bits (20, 0, 1 of 33, 31), plus v0.
    (
        ("v_lshl_add_u32 v1, v2, v0, v0", &[0xd7460001, 0x04020102]),
        Some([
            0xffe00014, 0x00000000, 0x00000201, 0xffffffff, 0xffe00014, 0x00000000, 0x00000201,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_lshl_or_b32 v1, v2, v0, v0", &[0xd76f0001, 0x04020102]),
        Some([
            0xffe00014, 0x80000000, 0x000001e1, 0xffffffff, 0xffe00014, 0x80000000, 0x000001e1,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_add_lshl_u32 v1, v0, v2, v0", &[0xd7470001, 0x04020500]),
        Some([
            0x01200000, 0x00000000, 0x00000222, 0x80000000, 0x01200000, 0x00000000, 0x00000222,
            0x80000000,
        ]),
        None,
    ),
    (
        ("v_xad_u32 v1, v0, v2, v0", &[0xd7450001, 0x04020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f2, 0xfffffffe, 0xfffffffe, 0x80000000, 0x800000f2,
            0xfffffffe,
        ]),
        None,
    ),
    (
        ("v_bfi_b32 v1, v0, v2, 64", &[0xd54a0001, 0x03020500]),
        Some([
            0x00000054, 0x80000040, 0x00000060, 0x00000000, 0x00000054, 0x80000040, 0x00000060,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_med3_u32 v1, v0, v2, 64", &[0xd5590001, 0x03020500]),
        Some([
            0x00000040, 0x80000000, 0x00000040, 0x00000040, 0x00000040, 0x80000000, 0x00000040,
            0x00000040,
        ]),
        None,
    ),
    (
        ("v_med3_i32 v1, v0, v2, 64", &[0xd5580001, 0x03020500]),
        Some([
            0x00000014, 0x80000000, 0x00000021, 0x00000000, 0x00000014, 0x80000000, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    // The low words, then the high word of each source in its place, a
    // literal's among them, and an inline 1.0.
    (
        ("v_pack_b32_f16 v1, v0, v2", &[0xd7110001, 0x00020500]),
        Some([
            0xfffe0014, 0x00000000, 0x00f00021, 0x0000ffff, 0xfffe0014, 0x00000000, 0x00f00021,
            0x0000ffff,
        ]),
        None,
    ),
    (
        (
            "v_pack_b32_f16 v1, v0, v2 op_sel:[1,0,0]",
            &[0xd7110801, 0x00020500],
        ),
        Some([
            0xfffe0000, 0x00008000, 0x00f00000, 0x0000ffff, 0xfffe0000, 0x00008000, 0x00f00000,
            0x0000ffff,
        ]),
        None,
    ),
    (
        (
            "v_pack_b32_f16 v1, v0, v2 op_sel:[0,1,0]",
            &[0xd7111001, 0x00020500],
        ),
        Some([
            0xffff0014, 0x80000000, 0x80000021, 0x0000ffff, 0xffff0014, 0x80000000, 0x80000021,
            0x0000ffff,
        ]),
        None,
    ),
    // Words llvm-mc only disassembles: the text has the literal's low word.
    (
        (
            "v_pack_b32_f16 v1, 0x3e00, v2 op_sel:[1,0,0]",
            &[0xd7110801, 0x000204ff, 0x42003e00],
        ),
        Some([
            0xfffe4200, 0x00004200, 0x00f04200, 0x00004200, 0xfffe4200, 0x00004200, 0x00f04200,
            0x00004200,
        ]),
        None,
    ),
    (
        ("v_pack_b32_f16 v1, v0, 1.0", &[0xd7110001, 0x0001e500]),
        Some([
            0x3c000014, 0x3c000000, 0x3c000021, 0x3c00ffff, 0x3c000014, 0x3c000000, 0x3c000021,
            0x3c00ffff,
        ]),
        None,
    ),
    // Either word of an inline 0 is 0.
    (
        (
            "v_pack_b32_f16 v1, v0, 0 op_sel:[0,1,0]",
            &[0xd7111001, 0x00010100],
        ),
        Some([
            0x00000014, 0x00000000, 0x00000021, 0x0000ffff, 0x00000014, 0x00000000, 0x00000021,
            0x0000ffff,
        ]),
        None,
    ),
    (
        ("v_or3_b32 v1, v0, v2, 64", &[0xd7720001, 0x03020500]),
        Some([
            0xfffffffe, 0x80000040, 0x800000f1, 0xffffffff, 0xfffffffe, 0x80000040, 0x800000f1,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_and_or_b32 v1, v0, v2, 64", &[0xd7710001, 0x03020500]),
        Some([
            0x00000054, 0x80000040, 0x00000060, 0x00000040, 0x00000054, 0x80000040, 0x00000060,
            0x00000040,
        ]),
        None,
    ),
    (
        ("v_add3_u32 v1, v0, v2, v0", &[0xd76d0001, 0x04020500]),
        Some([
            0x00000026, 0x80000000, 0x80000132, 0xfffffffe, 0x00000026, 0x80000000, 0x80000132,
            0xfffffffe,
        ]),
        None,
    ),
    (
        ("v_mul_u32_u24_e64 v1, v0, v2", &[0xd50b0001, 0x00020500]),
        Some([
            0x13ffffd8, 0x00000000, 0x00001ef0, 0x00000000, 0x13ffffd8, 0x00000000, 0x00001ef0,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_mad_u32_u24 v1, v0, v2, v0", &[0xd5430001, 0x04020500]),
        Some([
            0x13ffffec, 0x80000000, 0x00001f11, 0xffffffff, 0x13ffffec, 0x80000000, 0x00001f11,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_mad_i32_i24 v1, v0, v2, v0", &[0xd5420001, 0x04020500]),
        Some([
            0xffffffec, 0x80000000, 0x00001f11, 0xffffffff, 0xffffffec, 0x80000000, 0x00001f11,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_bfe_u32 v1, v2, v0, v0", &[0xd5480001, 0x04020102]),
        Some([
            0x00000fff, 0x00000000, 0x00000000, 0x00000000, 0x00000fff, 0x00000000, 0x00000000,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_bfe_i32 v1, v2, v0, v0", &[0xd5490001, 0x04020102]),
        Some([
            0xffffffff, 0x00000000, 0x00000000, 0x00000000, 0xffffffff, 0x00000000, 0x00000000,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_perm_b32 v1, v0, v2, v0", &[0xd7440001, 0x04020500]),
        Some([
            0xfefefeff, 0xff000000, 0xf0f0f0ff, 0xffffffff, 0xfefefeff, 0xff000000, 0xf0f0f0ff,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_min_u32_e32 v1, v0, v2", &[0x26020500]),
        Some([
            0x00000014, 0x80000000, 0x00000021, 0x00000000, 0x00000014, 0x80000000, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_max_u32_e32 v1, v0, v2", &[0x28020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0xfffffffe, 0x80000000, 0x800000f0,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_min_i32_e32 v1, v0, v2", &[0x22020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0xfffffffe, 0x80000000, 0x800000f0,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_max_i32_e32 v1, v0, v2", &[0x24020500]),
        Some([
            0x00000014, 0x80000000, 0x00000021, 0x00000000, 0x00000014, 0x80000000, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_min3_u32 v1, v0, v2, 64", &[0xd5530001, 0x03020500]),
        Some([
            0x00000014, 0x00000040, 0x00000021, 0x00000000, 0x00000014, 0x00000040, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_max3_u32 v1, v0, v2, 64", &[0xd5560001, 0x03020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0xfffffffe, 0x80000000, 0x800000f0,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_min3_i32 v1, v0, v2, 64", &[0xd5520001, 0x03020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0xfffffffe, 0x80000000, 0x800000f0,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_max3_i32 v1, v0, v2, 64", &[0xd5550001, 0x03020500]),
        Some([
            0x00000040, 0x00000040, 0x00000040, 0x00000040, 0x00000040, 0x00000040, 0x00000040,
            0x00000040,
        ]),
        None,
    ),
    (
        ("v_ffbh_u32_e32 v1, v0", &[0x7e027300]),
        Some([
            0x0000001b, 0x00000000, 0x0000001a, 0x00000000, 0x0000001b, 0x00000000, 0x0000001a,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_ffbl_b32_e32 v1, v0", &[0x7e027500]),
        Some([
            0x00000002, 0x0000001f, 0x00000000, 0x00000000, 0x00000002, 0x0000001f, 0x00000000,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_ffbh_i32_e32 v1, v2", &[0x7e027702]),
        Some([
            0x0000001f, 0x00000001, 0x00000001, 0xffffffff, 0x0000001f, 0x00000001, 0x00000001,
            0xffffffff,
        ]),
        None,
    ),
    // 2, 1, 2 and 32 bits set in v0, plus v2.
    (
        ("v_bcnt_u32_b32 v1, v0, v2", &[0xd7640001, 0x00020500]),
        Some([
            0x00000000, 0x80000001, 0x800000f2, 0x00000020, 0x00000000, 0x80000001, 0x800000f2,
            0x00000020,
        ]),
        None,
    ),
    (
        ("v_and_b32_e32 v1, v0, v2", &[0x36020500]),
        Some([
            0x00000014, 0x80000000, 0x00000020, 0x00000000, 0x00000014, 0x80000000, 0x00000020,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_or_b32_e32 v1, v0, v2", &[0x38020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f1, 0xffffffff, 0xfffffffe, 0x80000000, 0x800000f1,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_xor_b32_e32 v1, v0, v2", &[0x3a020500]),
        Some([
            0xffffffea, 0x00000000, 0x800000d1, 0xffffffff, 0xffffffea, 0x00000000, 0x800000d1,
            0xffffffff,
        ]),
        None,
    ),
    (
        ("v_xnor_b32_e32 v1, v0, v2", &[0x3c020500]),
        Some([
            0x00000015, 0xffffffff, 0x7fffff2e, 0x00000000, 0x00000015, 0xffffffff, 0x7fffff2e,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_lshlrev_b32_e32 v1, v0, v2", &[0x34020500]),
        Some([
            0xffe00000, 0x80000000, 0x000001e0, 0x00000000, 0xffe00000, 0x80000000, 0x000001e0,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_lshrrev_b32_e32 v1, v0, v2", &[0x2c020500]),
        Some([
            0x00000fff, 0x80000000, 0x40000078, 0x00000000, 0x00000fff, 0x80000000, 0x40000078,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_ashrrev_i32_e32 v1, v0, v2", &[0x30020500]),
        Some([
            0xffffffff, 0x80000000, 0xc0000078, 0x00000000, 0xffffffff, 0x80000000, 0xc0000078,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_add_co_u32 v1, vcc, v0, v2", &[0xd70f6a01, 0x00020500]),
        Some([
            0x00000012, 0x00000000, 0x80000111, 0xffffffff, 0x00000012, 0x00000000, 0x80000111,
            0xffffffff,
        ]),
        Some((MaskTo::Vcc, 0b00110011)),
    ),
    (
        ("v_sub_co_u32 v1, vcc, v0, v2", &[0xd7106a01, 0x00020500]),
        Some([
            0x00000016, 0x00000000, 0x7fffff31, 0xffffffff, 0x00000016, 0x00000000, 0x7fffff31,
            0xffffffff,
        ]),
        Some((MaskTo::Vcc, 0b01010101)),
    ),
    (
        ("v_subrev_co_u32 v1, vcc, v0, v2", &[0xd7196a01, 0x00020500]),
        Some([
            0xffffffea, 0x00000000, 0x800000cf, 0x00000001, 0xffffffea, 0x00000000, 0x800000cf,
            0x00000001,
        ]),
        Some((MaskTo::Vcc, 0b10001000)),
    ),
    (
        ("v_add_co_ci_u32_e32 v1, vcc, v0, v2, vcc", &[0x50020500]),
        Some([
            0x00000013, 0x00000000, 0x80000112, 0xffffffff, 0x00000012, 0x00000001, 0x80000111,
            0x00000000,
        ]),
        Some((MaskTo::Vcc, 0b10110011)),
    ),
    (
        ("v_sub_co_ci_u32_e32 v1, vcc, v0, v2, vcc", &[0x52020500]),
        Some([
            0x00000015, 0x00000000, 0x7fffff30, 0xffffffff, 0x00000016, 0xffffffff, 0x7fffff31,
            0xfffffffe,
        ]),
        Some((MaskTo::Vcc, 0b01110101)),
    ),
    (
        ("v_subrev_co_ci_u32_e32 v1, vcc, v0, v2, vcc", &[0x54020500]),
        Some([
            0xffffffe9, 0x00000000, 0x800000ce, 0x00000001, 0xffffffea, 0xffffffff, 0x800000cf,
            0x00000000,
        ]),
        Some((MaskTo::Vcc, 0b10101000)),
    ),
    (
        ("v_cndmask_b32_e32 v1, v0, v2, vcc", &[0x02020500]),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0x00000014, 0x80000000, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    (
        (
            "v_cndmask_b32_e64 v1, v0, v2, s[4:5]",
            &[0xd5010001, 0x00120500],
        ),
        Some([
            0xfffffffe, 0x80000000, 0x800000f0, 0xffffffff, 0x00000014, 0x80000000, 0x00000021,
            0x00000000,
        ]),
        None,
    ),
    // The VOP3 form's abs and neg act on a source's sign bit, as on a
    // float's.
    (
        (
            "v_cndmask_b32_e64 v1, v0, -v2, vcc",
            &[0xd5010001, 0x41aa0500],
        ),
        Some([
            0x7ffffffe, 0x80000000, 0x000000f0, 0xffffffff, 0x00000014, 0x00000000, 0x00000021,
            0x80000000,
        ]),
        None,
    ),
    (
        (
            "v_cndmask_b32_e64 v1, -|v0|, |v2|, s[4:5]",
            &[0xd5010301, 0x20120500],
        ),
        Some([
            0x7ffffffe, 0x80000000, 0x000000f0, 0xffffffff, 0x80000014, 0x00000000, 0x80000021,
            0x00000000,
        ]),
        None,
    ),
    (
        ("v_cmp_f_i32_e32 vcc, v0, v2", &[0x7d000500]),
        None,
        Some((MaskTo::Vcc, 0b00000000)),
    ),
    (
        ("v_cmp_lt_i32_e32 vcc, v0, v2", &[0x7d020500]),
        None,
        Some((MaskTo::Vcc, 0b10001000)),
    ),
    (
        ("v_cmp_eq_i32_e32 vcc, v0, v2", &[0x7d040500]),
        None,
        Some((MaskTo::Vcc, 0b00100010)),
    ),
    (
        ("v_cmp_le_i32_e32 vcc, v0, v2", &[0x7d060500]),
        None,
        Some((MaskTo::Vcc, 0b10101010)),
    ),
    (
        ("v_cmp_gt_i32_e32 vcc, v0, v2", &[0x7d080500]),
        None,
        Some((MaskTo::Vcc, 0b01010101)),
    ),
    (
        ("v_cmp_ne_i32_e32 vcc, v0, v2", &[0x7d0a0500]),
        None,
        Some((MaskTo::Vcc, 0b11011101)),
    ),
    (
        ("v_cmp_ge_i32_e32 vcc, v0, v2", &[0x7d0c0500]),
        None,
        Some((MaskTo::Vcc, 0b01110111)),
    ),
    (
        ("v_cmp_t_i32_e32 vcc, v0, v2", &[0x7d0e0500]),
        None,
        Some((MaskTo::Vcc, 0b11111111)),
    ),
    (
        ("v_cmp_f_u32_e32 vcc, v0, v2", &[0x7d800500]),
        None,
        Some((MaskTo::Vcc, 0b00000000)),
    ),
    (
        ("v_cmp_lt_u32_e32 vcc, v0, v2", &[0x7d820500]),
        None,
        Some((MaskTo::Vcc, 0b01010101)),
    ),
    (
        ("v_cmp_eq_u32_e32 vcc, v0, v2", &[0x7d840500]),
        None,
        Some((MaskTo::Vcc, 0b00100010)),
    ),
    (
        ("v_cmp_le_u32_e32 vcc, v0, v2", &[0x7d860500]),
        None,
        Some((MaskTo::Vcc, 0b01110111)),
    ),
    (
        ("v_cmp_gt_u32_e32 vcc, v0, v2", &[0x7d880500]),
        None,
        Some((MaskTo::Vcc, 0b10001000)),
    ),
    (
        ("v_cmp_ne_u32_e32 vcc, v0, v2", &[0x7d8a0500]),
        None,
        Some((MaskTo::Vcc, 0b11011101)),
    ),
    (
        ("v_cmp_ge_u32_e32 vcc, v0, v2", &[0x7d8c0500]),
        None,
        Some((MaskTo::Vcc, 0b10101010)),
    ),
    (
        ("v_cmp_t_u32_e32 vcc, v0, v2", &[0x7d8e0500]),
        None,
        Some((MaskTo::Vcc, 0b11111111)),
    ),
    (
        ("v_cmp_lt_i32_e64 s[4:5], v0, v2", &[0xd4810004, 0x00020500]),
        None,
        Some((MaskTo::S4, 0b10001000)),
    ),
    (
        ("v_cmpx_lt_i32_e32 v0, v2", &[0x7d220500]),
        None,
        Some((MaskTo::Exec, 0b10001000)),
    ),
    (
        ("v_cmpx_ge_u32_e64 v0, v2", &[0xd4d6007e, 0x00020500]),
        None,
        Some((MaskTo::Exec, 0b10101010)),
    ),
];

/// The index of lane `l` in a case's results.
fn case_index(l: usize) -> usize {
    l / HALF_LANES * LANEWISE_INPUTS.len() + l % LANEWISE_INPUTS.len()
}

/// `v_mbcnt`, whose result depends on the lane number, has its own test.
#[test]
fn every_lanewise_opcode_gives_the_isa_result_in_both_halves() {
    for (line, values, mask) in LANEWISE_CASES {
        let mut wave = Wave64::new();
        wave.exec = ALL_LANES;
        wave.vcc = MASK_IN;
        set_pair(&mut wave, 4, MASK_IN);
        fill(&mut wave, 0, |l| {
            LANEWISE_INPUTS[l % LANEWISE_INPUTS.len()].0
        });
        fill(&mut wave, 1, |_| UNTOUCHED);
        fill(&mut wave, 2, |l| {
            LANEWISE_INPUTS[l % LANEWISE_INPUTS.len()].1
        });
        run(&mut wave, &[*line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        let got: Vec<u32> = (0..LANES).map(|l| wave.vgpr(1, l)).collect();
        let want: Vec<u32> = (0..LANES)
            .map(|l| values.map_or(UNTOUCHED, |v| v[case_index(l)]))
            .collect();
        assert_eq!(got, want, "{}: v1 by lane", line.0);
        let (mut vcc, mut exec, mut s4) = (MASK_IN, ALL_LANES, MASK_IN);
        if let Some((to, bits)) = mask {
            let lanes = (0..LANES).filter(|l| bits >> case_index(*l) & 1 == 1);
            let written = lanes.fold(0, |m, l| m | 1 << l);
            match to {
                MaskTo::Vcc => vcc = written,
                MaskTo::Exec => exec = written,
                MaskTo::S4 => s4 = written,
            }
        }
        assert_eq!(wave.vcc, vcc, "{}: VCC", line.0);
        assert_eq!(wave.exec, exec, "{}: EXEC", line.0);
        assert_eq!(pair(&wave, 4), s4, "{}: s[4:5]", line.0);
    }
}

// --- SDWA -------------------------------------------------------------------

/// What the SDWA lines read: v0, v2 and s0, and v1 before them.
const SDWA_V0: u32 = 0xf1e2_d3c4;
const SDWA_V2: u32 = 0x8070_60df;
const SDWA_S0: u32 = 0x1234_80ff;
const SDWA_OLD: u32 = 0x1234_5678;

/// Lane-wise integer opcodes and conversions of an integer to a float with
/// SDWA, and v1 in each active lane after, worked out by hand from the
/// selects.
const SDWA_CASES: [(Line, u32); 12] = [
    // -3614 (0xf1e2) * 223 (0xdf).
    (
        (
            "v_mul_i32_i24_sdwa v1, sext(v0), v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:BYTE_0",
            &[0x120204f9, 0x000d0600],
        ),
        0xfff3_b3de,
    ),
    // 0xd3c4 & v2.
    (
        (
            "v_and_b32_sdwa v1, v0, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD",
            &[0x360204f9, 0x06040600],
        ),
        0x0000_40c4,
    ),
    // 0xd3 & 0x8070 = 0x50 to the high word, the low word kept.
    (
        (
            "v_and_b32_sdwa v1, v0, v2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1 src1_sel:WORD_1",
            &[0x360204f9, 0x05011500],
        ),
        0x0050_5678,
    ),
    // 0xfffffff1 & 0xdf = 0xd1 to byte 2, copies of its bit 7 above.
    (
        (
            "v_and_b32_sdwa v1, sext(v0), v2 dst_sel:BYTE_2 dst_unused:UNUSED_SEXT src0_sel:BYTE_3 src1_sel:BYTE_0",
            &[0x360204f9, 0x000b0a00],
        ),
        0xffd1_0000,
    ),
    (
        (
            "v_mov_b32_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD",
            &[0x7e0202f9, 0x00060500],
        ),
        0xd3c4_0000,
    ),
    (
        (
            "v_mov_b32_sdwa v1, sext(v0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
            &[0x7e0202f9, 0x000d0600],
        ),
        0xffff_f1e2,
    ),
    // 0x80 + 0xdf = 0x15f: its low byte over v1's.
    (
        (
            "v_add_nc_u32_sdwa v1, s0, v2 dst_sel:BYTE_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1 src1_sel:BYTE_0",
            &[0x4a0204f9, 0x00811000],
        ),
        0x1234_565f,
    ),
    // 0xf1e2 = 61922.0.
    (
        (
            "v_cvt_f32_u32_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
            &[0x7e020cf9, 0x00050600],
        ),
        0x4771_e200,
    ),
    // 0xfffffff1 read unsigned rounds to 2^32.
    (
        (
            "v_cvt_f32_u32_sdwa v1, sext(v0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3",
            &[0x7e020cf9, 0x000b0600],
        ),
        0x4f80_0000,
    ),
    // 0xfffff1e2 = -3614.0.
    (
        (
            "v_cvt_f32_i32_sdwa v1, sext(v0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
            &[0x7e020af9, 0x000d0600],
        ),
        0xc561_e000,
    ),
    // 0xf1e2d3c4 rounds to 0x4f71e2d4: its low word over v1's.
    (
        (
            "v_cvt_f32_u32_sdwa v1, v0 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
            &[0x7e020cf9, 0x00061400],
        ),
        0x1234_e2d4,
    ),
    // The low byte of 0xf1e2, 226.0.
    (
        (
            "v_cvt_f32_ubyte0_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
            &[0x7e0222f9, 0x00050600],
        ),
        0x4362_0000,
    ),
];

#[test]
fn sdwa_reads_and_writes_the_fields_it_selects() {
    let exec = 0xffff_0000_0000_ffff;
    for (line, want) in SDWA_CASES {
        let mut wave = Wave64::new();
        wave.exec = exec;
        wave.sgprs[0] = SDWA_S0;
        fill(&mut wave, 0, |_| SDWA_V0);
        fill(&mut wave, 1, |_| SDWA_OLD);
        fill(&mut wave, 2, |_| SDWA_V2);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        expect(
            &wave,
            1,
            |l| {
                if exec >> l & 1 == 1 {
                    want
                } else {
                    SDWA_OLD
                }
            },
        );
    }
}

/// What this proves: a single float made an integer is placed in the field
/// SDWA selects, cut to its bits, and a part of a float is no source.
#[test]
fn a_float_made_an_integer_is_placed_in_the_field_sdwa_selects() {
    // 300.7, whose integer is 0x12c.
    let of_v0 = |line| {
        let mut wave = float_wave(0, [0x4396_599a, 0, SDWA_OLD]);
        run(&mut wave, &[line, ENDPGM]).map(|_| wave.vgpr(1, 0))
    };
    let placed: [(Line, u32); 2] = [
        (
            (
                "v_cvt_u32_f32_sdwa v1, v0 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
                &[0x7e020ef9, 0x00061100],
            ),
            0x1234_2c78,
        ),
        (
            (
                "v_cvt_u32_f32_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e020ef9, 0x00060500],
            ),
            0x012c_0000,
        ),
    ];
    for (line, want) in placed {
        assert_eq!(of_v0(line), Ok(want), "{}", line.0);
    }
}

// --- Half floats ------------------------------------------------------------

const PACK_HALVES: Line = ("v_cvt_pkrtz_f16_f32_e32 v1, v0, v2", &[0x5e020500]);
/// The same with DPP (`quad_perm:[0,1,2,3]`): llvm-mc assembles it.
const PACK_HALVES_DPP: Line = (
    "v_cvt_pkrtz_f16_f32_dpp v1, v0, v2 quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf",
    &[0x5e0204fa, 0xff00e400],
);

/// Single floats and the half float each rounds to toward zero, worked
/// out by hand: exact values, values between two half floats (0.1, and
/// one unit below 1 + 2/1024, which rounding to nearest takes up), the
/// largest half float and finite values past it, the infinities, both
/// zeros, and the smallest normal half float of both signs, which values
/// a little over it give too.
const HALVES_OF: [(u32, u32); 16] = [
    (0x3f80_0000, 0x3c00), // 1.0
    (0xc000_0000, 0xc000), // -2.0
    (0x3dcc_cccd, 0x2e66), // 0.1
    (0x3f80_3fff, 0x3c01),
    (0x477f_e000, 0x7bff), // 65504, the largest half float
    (0x477f_f000, 0x7bff), // 65520, which rounding to nearest makes infinite
    (0x7f7f_ffff, 0x7bff),
    (0xff7f_ffff, 0xfbff),
    (0x7f80_0000, 0x7c00),
    (0xff80_0000, 0xfc00),
    (0x0000_0000, 0x0000),
    (0x8000_0000, 0x8000),
    (0x3880_0000, 0x0400), // 2^-14, the smallest normal half float
    (0xb880_0000, 0x8400),
    (0x3880_0001, 0x0400),
    (0x3f7f_ffff, 0x3bff), // the single float under 1.0
];
/// A quiet NaN.
const NAN: u32 = 0x7fc0_0000;

/// The entry of [`HALVES_OF`] lane `l` has in v0, and in v2: the halves
/// of the wave differ, and so do the two sources.
fn half_case(l: usize, source: usize) -> (u32, u32) {
    HALVES_OF[(l + l / HALF_LANES + 5 * source) % HALVES_OF.len()]
}

#[test]
fn two_singles_pack_into_half_floats_rounded_toward_zero() {
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |l| half_case(l, 0).0);
    fill(&mut wave, 2, |l| half_case(l, 1).0);
    run(&mut wave, &[PACK_HALVES, ENDPGM]).unwrap();
    expect(&wave, 1, |l| {
        half_case(l, 0).1 | half_case(l, 1).1 << u16::BITS
    });
}

#[test]
fn a_nan_and_a_value_below_the_smallest_normal_half_are_packed() {
    // NaNs keep their sign and the top of their payload, quiet; a value
    // below 2^-14 gives a half denormal toward zero; a single denormal,
    // and anything under 2^-24, a zero of its sign.
    let cases = [
        (NAN, 0x7e00),
        (0x7f80_0001, 0x7e00),
        (0xffff_ffff, 0xffff),
        (0x7fc0_2000, 0x7e01),
        (0x3800_0000, 0x0200), // 2^-15
        (0x387f_ffff, 0x03ff), // under 2^-14: the largest half denormal
        (0xb380_0000, 0x8001), // -2^-24, the smallest half denormal
        (0x337f_ffff, 0x0000), // under 2^-24
        (0x0080_0000, 0x0000), // the smallest normal single
        (0x0000_0001, 0x0000), // a single denormal
        (0x807f_ffff, 0x8000),
    ];
    for (single, half) in cases {
        for reg in [0, 2] {
            let mut wave = Wave64::new();
            wave.exec = 1;
            wave.set_vgpr(reg, 0, single);
            run(&mut wave, &[PACK_HALVES, ENDPGM]).unwrap();
            let shift = if reg == 0 { 0 } else { u16::BITS };
            assert_eq!(wave.vgpr(1, 0), half << shift, "v{reg} {single:#x}");
        }
    }
}

#[test]
fn dpp_is_taken_on_the_pack_now_it_refuses_no_value() {
    assert_eq!(Wave64::refusal(&decoded(PACK_HALVES_DPP)), None);
}

const TO_HALF: Line = ("v_cvt_f16_f32_e32 v1, v0", &[0x7e021500]);
const OF_HALF: Line = ("v_cvt_f32_f16_e32 v1, v0", &[0x7e021700]);

/// A wave of lane 0 alone, `source` in its v0 and [`UNTOUCHED`] in v1, that
/// rounds half floats toward zero or to nearest even.
fn half_wave(source: u32, toward_zero: bool) -> Wave64 {
    let mut wave = source_wave();
    wave.exec = 1;
    wave.set_vgpr(0, 0, source);
    wave.half_toward_zero = toward_zero;
    wave
}

/// v1 of lane 0 after `line` in [`half_wave`].
fn half_result(line: Line, source: u32, toward_zero: bool) -> u32 {
    let mut wave = half_wave(source, toward_zero);
    run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
    wave.vgpr(1, 0)
}

/// Single floats, and the half floats they round to nearest even and toward
/// zero, worked out by hand.
const HALVES_BOTH_WAYS: [(u32, u32, u32); 20] = [
    (0x3f80_0000, 0x3c00, 0x3c00), // 1.0
    (0x3dcc_cccd, 0x2e66, 0x2e66), // 0.1
    (0x3eaa_aaab, 0x3555, 0x3555), // 1/3
    (0x3f2a_aaab, 0x3955, 0x3955), // 2/3
    (0x3f80_3fff, 0x3c02, 0x3c01), // a unit under 1 + 2/1024
    (0x3f80_1000, 0x3c00, 0x3c00), // a tie to the even one under it
    (0x3f80_1001, 0x3c01, 0x3c00), // over that tie
    (0x3f80_3000, 0x3c02, 0x3c01), // a tie to the even one over it
    (0xbf80_3000, 0xbc02, 0xbc01),
    (0x3f7f_ffff, 0x3c00, 0x3bff), // up into the next exponent
    (0x477f_efff, 0x7bff, 0x7bff), // under 65520
    (0x477f_f000, 0x7c00, 0x7bff), // 65520: a tie, to the infinity
    (0xff7f_ffff, 0xfc00, 0xfbff),
    (0x387f_ffff, 0x0400, 0x03ff), // under 2^-14, up to the smallest normal
    (0x3800_0000, 0x0200, 0x0200), // 2^-15, a half denormal
    (0x3340_0000, 0x0001, 0x0000), // 3 * 2^-26, over the tie under 2^-24
    (0x3300_0000, 0x0000, 0x0000), // 2^-25: a tie, to zero
    (0x3300_0001, 0x0001, 0x0000),
    (0x32ff_ffff, 0x0000, 0x0000),
    (0x807f_ffff, 0x8000, 0x8000), // a single denormal
];

#[test]
fn a_single_becomes_the_half_float_the_modes_rounding_gives() {
    for (single, nearest, toward_zero) in HALVES_BOTH_WAYS {
        for (mode, want) in [(false, nearest), (true, toward_zero)] {
            let got = half_result(TO_HALF, single, mode);
            let kept = UNTOUCHED & !u32::from(u16::MAX);
            assert_eq!(got, kept | want, "{single:#x}, toward zero {mode}");
        }
    }
    // Neither a zero, an infinity nor a NaN rounds.
    for (single, half) in [
        (0, 0),
        (0x8000_0000, 0x8000),
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
        (0x7f80_0001, 0x7e00),
        (0xffff_ffff, 0xffff),
    ] {
        for mode in [false, true] {
            let got = half_result(TO_HALF, single, mode) & u32::from(u16::MAX);
            assert_eq!(got, half, "{single:#x}, toward zero {mode}");
        }
    }
}

/// The value of a half float that is not a NaN or an infinity, from its
/// fields.
fn half_value(bits: u32) -> f32 {
    let (exponent, fraction) = (bits >> 10 & 0x1f, (bits & 0x3ff) as f32);
    let unit = 2f32.powi(-24);
    let magnitude = match exponent {
        0 => fraction * unit,
        e => (1024.0 + fraction) * unit * 2f32.powi(e as i32 - 1),
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

#[test]
fn every_half_float_widens_to_its_value_and_narrows_back() {
    const INFINITY: u32 = 0x7c00;
    const QUIET: u32 = 0x200;
    let there_and_back = program(&[OF_HALF, ("v_cvt_f16_f32_e32 v2, v1", &[0x7e041501]), ENDPGM]);
    let mut wave = source_wave();
    fill(&mut wave, 2, |_| 0);
    for toward_zero in [false, true] {
        wave.half_toward_zero = toward_zero;
        for first in (0..=u16::MAX).step_by(LANES) {
            let bits = |l: usize| u32::from(first) + l as u32;
            // The high word is not read.
            fill(&mut wave, 0, |l| UNTOUCHED << u16::BITS | bits(l));
            wave.run(&there_and_back, STEP_LIMIT).unwrap();
            expect(&wave, 1, |l| {
                let (sign, magnitude) = ((bits(l) & 0x8000) << 16, bits(l) & 0x7fff);
                match magnitude {
                    INFINITY => sign | 0x7f80_0000,
                    // Quiet, with the sign and the payload kept.
                    m if m > INFINITY => sign | 0x7fc0_0000 | (m & 0x3ff) << 13,
                    _ => half_value(bits(l)).to_bits(),
                }
            });
            expect(&wave, 2, |l| match bits(l) {
                nan if nan & 0x7fff > INFINITY => nan | QUIET,
                same => same,
            });
        }
    }
}

#[test]
fn a_half_conversions_sources_and_its_other_word_are_read_as_halves() {
    // (the instruction, v0, v1 after it).
    let cases: [(Line, u32, u32); 15] = [
        (
            ("v_cvt_f16_f32_e64 v1, -|v0|", &[0xd58a0101, 0x20000100]),
            TWO,
            0x5555_c000,
        ),
        (
            (
                "v_cvt_f16_f32_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
                &[0x7e0214f9, 0x00061500],
            ),
            TWO,
            0x4000_5555,
        ),
        (
            (
                "v_cvt_f16_f32_sdwa v1, v0 dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e0214f9, 0x00060400],
            ),
            TWO,
            0x0000_4000,
        ),
        (
            (
                "v_cvt_f16_f32_dpp v1, v0 quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf",
                &[0x7e0214fa, 0xff00e400],
            ),
            TWO,
            0x5555_4000,
        ),
        // Half floats: an inline constant is one, and abs and neg act on
        // bit 15.
        (("v_cvt_f32_f16_e32 v1, 1.0", &[0x7e0216f2]), 0, ONE),
        // All ones, a NaN.
        (("v_cvt_f32_f16_e32 v1, -1", &[0x7e0216c1]), 0, 0xffff_e000),
        // s0 holds 0xc000_3c00.
        (("v_cvt_f32_f16_e32 v1, s0", &[0x7e021600]), 0, ONE),
        (
            ("v_cvt_f32_f16_e64 v1, -v0", &[0xd58b0001, 0x20000100]),
            0x4000_3c00,
            0xbf80_0000,
        ),
        (
            ("v_cvt_f32_f16_e64 v1, |v0|", &[0xd58b0101, 0x00000100]),
            0x4000_bc00,
            ONE,
        ),
        (
            (
                "v_cvt_f32_f16_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
                &[0x7e0216f9, 0x00050600],
            ),
            0x4000_3c00,
            TWO,
        ),
        (
            (
                "v_cvt_f32_f16_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e0216f9, 0x00060600],
            ),
            0x4000_3c00,
            ONE,
        ),
        (OF_HALF, 0x4000_3c00, ONE),
        (OF_HALF, 0x0001, 0x3380_0000), // 2^-24, a half denormal
        (OF_HALF, 0x8000, 0x8000_0000),
        (TO_HALF, ONE, 0x5555_3c00),
    ];
    for (line, source, want) in cases {
        let mut wave = half_wave(source, false);
        wave.sgprs[0] = 0xc000_3c00;
        wave.set_vgpr(1, 0, 0x5555_5555);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        let got = wave.vgpr(1, 0);
        assert_eq!(got, want, "{}: {got:#x}", line.0);
        assert_eq!(wave.vgpr(1, 1), UNTOUCHED, "{}: an idle lane", line.0);
    }
}

#[test]
fn a_half_conversions_clamp_omod_and_sdwa_forms_not_run_are_refused_by_name() {
    let cases: [(Line, &str); 6] = [
        (
            ("v_cvt_f16_f32_e64 v1, v0 clamp", &[0xd58a8001, 0x00000100]),
            "clamp",
        ),
        (
            ("v_cvt_f32_f16_e64 v1, v0 clamp", &[0xd58b8001, 0x00000100]),
            "clamp",
        ),
        (
            ("v_cvt_f32_f16_e64 v1, v0 mul:2", &[0xd58b0001, 0x08000100]),
            "omod",
        ),
        (
            (
                "v_cvt_f16_f32_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e0214f9, 0x00060600],
            ),
            "sdwa dst_sel not a word of a half float",
        ),
        (
            (
                "v_cvt_f16_f32_sdwa v1, -v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
                &[0x7e0214f9, 0x00161500],
            ),
            "source abs, neg or sext",
        ),
        (
            (
                "v_cvt_f32_f16_sdwa v1, |v0| dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
                &[0x7e0216f9, 0x00250600],
            ),
            "source abs, neg or sext",
        ),
    ];
    for (line, name) in cases {
        let mut wave = half_wave(ONE, false);
        let before = snapshot(&wave);
        let want = Refusal::Modifier(name);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
    }
}

#[test]
fn a_mode_write_sets_the_half_rounding_for_what_runs_after_it() {
    let mut wave = half_wave(0x3f80_3fff, false);
    let half = |wave: &Wave64| wave.vgpr(1, 0) & u32::from(u16::MAX);
    run(&mut wave, &[TO_HALF, SETREG_HALF_ROUND, ENDPGM]).unwrap();
    assert_eq!((half(&wave), wave.half_toward_zero), (0x3c02, true));
    // A write of other fields leaves it.
    run(&mut wave, &[SETREG_SINGLE_FLUSH, TO_HALF, ENDPGM]).unwrap();
    assert_eq!((half(&wave), wave.half_toward_zero), (0x3c01, true));
    run(&mut wave, &[SETREG_HALF_NEAREST, TO_HALF, ENDPGM]).unwrap();
    assert_eq!((half(&wave), wave.half_toward_zero), (0x3c02, false));
}

// --- A pixel shader's attributes ---------------------------------------------

const ATTR0_X: Line = ("v_interp_mov_f32_e32 v2, p0, attr0.x", &[0xc80a0002]);
const ATTR1_Y: Line = ("v_interp_mov_f32_e32 v1, p0, attr1.y", &[0xc8060502]);
/// A primitive mask to launch a wave with.
const PRIM_MASK: u32 = 0x8421_0c03;

/// A wave launched with [`PRIM_MASK`] that has copied it to M0, as a pixel
/// shader does first, with attr0.x = 500 + lane and attr1.y = 900 - lane.
fn pixel_wave(exec: u64) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = exec;
    (wave.prim_mask, wave.m0) = (PRIM_MASK, PRIM_MASK);
    fill(&mut wave, 1, |_| UNTOUCHED);
    fill(&mut wave, 2, |_| UNTOUCHED);
    for lane in 0..LANES {
        wave.set_attribute(0, 0, lane, 500 + lane as u32);
        wave.set_attribute(1, 1, lane, 900 - lane as u32);
    }
    wave
}

#[test]
fn an_attribute_read_gives_each_active_lane_its_primitives_value() {
    let exec = 0xf0f0_0000_8000_0005;
    let active = |l: usize| exec >> l & 1 == 1;
    let mut wave = pixel_wave(exec);
    run(&mut wave, &[ATTR0_X, ATTR1_Y, ENDPGM]).unwrap();
    expect(
        &wave,
        2,
        |l| {
            if active(l) {
                500 + l as u32
            } else {
                UNTOUCHED
            }
        },
    );
    expect(
        &wave,
        1,
        |l| {
            if active(l) {
                900 - l as u32
            } else {
                UNTOUCHED
            }
        },
    );
    assert_eq!(wave.m0, PRIM_MASK, "M0 is only read");

    // The channel and the attribute both choose: attr0.y and attr1.x were
    // never set, and one never set reads 0.
    assert_eq!(wave.attribute(0, 1, 5), 0);
    assert_eq!(wave.attribute(1, 0, 5), 0);
    let attr0_y: Line = ("v_interp_mov_f32_e32 v2, p0, attr0.y", &[0xc80a0102]);
    run(&mut wave, &[attr0_y, ENDPGM]).unwrap();
    expect(&wave, 2, |l| if active(l) { 0 } else { UNTOUCHED });
}

#[test]
fn an_attribute_is_not_read_while_m0_is_not_the_primitive_mask() {
    let mut wave = pixel_wave(1 << 40);
    wave.m0 = PRIM_MASK ^ 1;
    let before = snapshot(&wave);
    let stopped = refusal(run(&mut wave, &[ATTR0_X, ENDPGM]));
    assert_eq!(stopped, NOT_THE_PRIM_MASK);
    assert!(snapshot(&wave) == before, "wrote");

    // No lane reads, so M0 is not asked about.
    wave.exec = 0;
    run(&mut wave, &[ATTR0_X, ENDPGM]).unwrap();
    assert!(snapshot(&wave).5 == before.5, "wrote a VGPR");
}

#[test]
fn a_mov_reads_each_of_the_three_parameters() {
    let lines: [(Line, Param); 3] = [
        (
            ("v_interp_mov_f32_e32 v2, p10, attr0.x", &[0xc80a0000]),
            Param::P10,
        ),
        (
            ("v_interp_mov_f32_e32 v2, p20, attr0.x", &[0xc80a0001]),
            Param::P20,
        ),
        (ATTR0_X, Param::P0),
    ];
    for (line, param) in lines {
        let mut wave = pixel_wave(1 << 9);
        for (value, p) in (7u32..).zip(Param::ALL) {
            wave.set_attribute_param(0, 0, p, 9, value);
        }
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(2, 9), 7 + param as u32, "{}", line.0);
        assert_eq!(wave.vgpr(2, 8), UNTOUCHED, "{}", line.0);
    }
}

const P1: Line = ("v_interp_p1_f32_e32 v2, v0, attr0.x", &[0xc8080000]);
const P2: Line = ("v_interp_p2_f32_e32 v2, v1, attr0.x", &[0xc8090001]);
/// p2 into the register that holds J.
const P2_OVER_J: Line = ("v_interp_p2_f32_e32 v1, v1, attr0.x", &[0xc8050001]);

/// A pixel wave of lane 0 alone active, with I in v0, J in v1, attr0.x's
/// P10, P20 and P0, and `d` in v2.
fn interpolating_wave(i: u32, j: u32, [p10, p20, p0]: [u32; 3], d: u32) -> Wave64 {
    let mut wave = pixel_wave(1);
    wave.set_vgpr(0, 0, i);
    wave.set_vgpr(1, 0, j);
    wave.set_vgpr(2, 0, d);
    for (param, value) in [(Param::P10, p10), (Param::P20, p20), (Param::P0, p0)] {
        wave.set_attribute_param(0, 0, param, 0, value);
    }
    wave
}

#[test]
fn p1_is_i_times_p10_plus_p0_and_p2_is_j_times_p20_plus_d() {
    let mut wave = interpolating_wave(HALF, ONE, [TWO, 0x4040_0000, ONE], UNTOUCHED);
    run(&mut wave, &[P1, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(2, 0), TWO, "0.5 * 2 + 1");
    run(&mut wave, &[P2, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(2, 0), 0x40a0_0000, "1 * 3 + 2");
}

#[test]
fn p1_rounds_once() {
    // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24: rounded first, it is 1 + 2^-11 and
    // the sum 0; fused, the sum is 2^-24.
    let a = 0x3f80_0800;
    let mut wave = interpolating_wave(a, 0, [a, 0, 0xbf80_1000], 0);
    run(&mut wave, &[P1, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(2, 0), 0x3380_0000);
}

#[test]
fn p2_reads_its_destination_before_writing_it() {
    // J = 2 is also D: 2 * 3 + 2.
    let mut wave = interpolating_wave(0, TWO, [0, 0x4040_0000, 0], 0);
    run(&mut wave, &[P2_OVER_J, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(1, 0), 0x4100_0000);
}

#[test]
fn an_interpolation_refuses_what_its_float_row_refuses() {
    let nan = interpolating_wave(0x7fc0_0000, 0, [TWO, 0, ONE], 0);
    // 0.5 * 2^-125 = 2^-126, the smallest normal, refused as a result.
    let denormal = interpolating_wave(HALF, 0, [0x0100_0000, 0, 0], 0);
    for (mut wave, want) in [(nan, float::NAN), (denormal, float::DENORMAL)] {
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[P1, ENDPGM])), want);
        assert!(snapshot(&wave) == before, "wrote");
    }
}

#[test]
fn an_interpolation_needs_m0_to_be_the_prim_mask_and_an_active_lane() {
    let mut wave = interpolating_wave(HALF, ONE, [TWO, TWO, ONE], UNTOUCHED);
    wave.m0 ^= 1;
    for line in [P1, P2] {
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), NOT_THE_PRIM_MASK);
    }
    wave.exec = 0;
    run(&mut wave, &[P1, P2, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(2, 0), UNTOUCHED);
}

#[test]
fn the_other_interpolation_forms_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 11] = [
        (
            ("v_interp_mov_f32_e32 v2, p0, attr32.x", &[0xc80a8002]),
            Refusal::Operand,
        ),
        (
            (
                "v_interp_mov_f32_e64 v2, p0, attr0.x",
                &[0xd6020002, 0x00000400],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "v_interp_p1_f32_e64 v2, v0, attr0.x",
                &[0xd6000002, 0x00020000],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "v_interp_p2_f32_e64 v2, v1, attr0.x",
                &[0xd6010002, 0x00020200],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "v_interp_p1lv_f16 v2, v0, attr0.x, v1",
                &[0xd7430002, 0x04060000],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "v_interp_p1ll_f16 v2, v0, attr32.x",
                &[0xd7420002, 0x00020020],
            ),
            Refusal::Operand,
        ),
        (
            (
                "v_interp_p1ll_f16 v2, -v0, attr0.x",
                &[0xd7420002, 0x40020000],
            ),
            Refusal::Modifier("neg"),
        ),
        // The attribute's neg bit, which the decoder does not show.
        (
            (
                "v_interp_p1ll_f16 v2, v0, attr0.x",
                &[0xd7420002, 0x20020000],
            ),
            Refusal::Modifier("neg"),
        ),
        (
            (
                "v_interp_p1ll_f16 v2, v0, attr0.x clamp",
                &[0xd7428002, 0x00020000],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_interp_p1ll_f16 v2, v0, attr0.x mul:2",
                &[0xd7420002, 0x08020000],
            ),
            Refusal::Modifier("omod"),
        ),
        (
            (
                "v_interp_p2_f16 v2, v1, attr0.x, v2 clamp",
                &[0xd75a8002, 0x040a0200],
            ),
            Refusal::Modifier("clamp"),
        ),
    ];
    for (line, want) in cases {
        let mut wave = pixel_wave(ALL_LANES);
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
}

const P1_HALF: Line = (
    "v_interp_p1ll_f16 v2, v0, attr0.x",
    &[0xd7420002, 0x00020000],
);
const P1_HALF_HIGH: Line = (
    "v_interp_p1ll_f16 v2, v0, attr0.x high",
    &[0xd7420002, 0x00020100],
);
const P2_HALF: Line = (
    "v_interp_p2_f16 v3, v1, attr0.x, v2",
    &[0xd75a0003, 0x040a0200],
);
const P2_HALF_HIGH: Line = (
    "v_interp_p2_f16 v3, v1, attr0.x, v2 high",
    &[0xd75a0003, 0x040a0300],
);
/// p2 into the register that holds the sum.
const P2_HALF_OVER_SUM: Line = (
    "v_interp_p2_f16 v2, v1, attr0.x, v2",
    &[0xd75a0002, 0x040a0200],
);

/// An attribute of half floats in both words: P10 2 and 1, P20 3 and -1,
/// P0 1 and 0.5.
const HALVES_ATTRIBUTE: [u32; 3] = [0x3c00_4000, 0xbc00_4200, 0x3800_3c00];

#[test]
fn a_half_attributes_first_half_is_a_single_and_its_second_a_half() {
    let i_j = || interpolating_wave(HALF, ONE, HALVES_ATTRIBUTE, UNTOUCHED);
    for (first, second, single, half) in [
        // 0.5 * 2 + 1, then 1 * 3 + 2.
        (P1_HALF, P2_HALF, TWO, 0x4500),
        // 0.5 * 1 + 0.5, then 1 * -1 + 1.
        (P1_HALF_HIGH, P2_HALF_HIGH, ONE, 0x0000),
    ] {
        let mut wave = i_j();
        wave.set_vgpr(3, 0, 0x5555_5555);
        run(&mut wave, &[first, second, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(2, 0), single, "{}", first.0);
        // Its high word is kept.
        assert_eq!(wave.vgpr(3, 0), 0x5555_0000 | half, "{}", second.0);
    }
    let mut wave = i_j();
    wave.set_vgpr(2, 0, TWO);
    run(&mut wave, &[P2_HALF_OVER_SUM, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(2, 0), 0x4000_4500);
}

/// `line` with op_sel `bits`, which llvm-mc 18 has no text for.
fn with_op_sel((_, words): Line, bits: u32) -> [u32; 3] {
    const OP_SEL_SHIFT: u32 = 11;
    [words[0] | bits << OP_SEL_SHIFT, words[1], ENDPGM.1[0]]
}

#[test]
fn op_sel_puts_a_half_attribute_in_the_high_word() {
    let mut wave = interpolating_wave(HALF, ONE, HALVES_ATTRIBUTE, TWO);
    wave.set_vgpr(3, 0, 0x5555_5555);
    wave.run(&with_op_sel(P2_HALF, 8), STEP_LIMIT).unwrap();
    assert_eq!(wave.vgpr(3, 0), 0x4500_5555);
    // The first half gives a single, which has no high word; a source's
    // high word is not read.
    for (line, bits) in [(P1_HALF, 8), (P2_HALF, 1)] {
        let words = with_op_sel(line, bits);
        let (inst, _) = decode_wave(&words, 0, Wave::Wave64).unwrap();
        let want = Some(Refusal::Modifier("op_sel"));
        assert_eq!(Wave64::refusal(&inst), want, "{}", line.0);
    }
}

#[test]
fn a_half_attributes_second_half_rounds_as_the_mode_says() {
    // 0 * 3 and a unit under 1 + 2/1024.
    let mut wave = interpolating_wave(0, 0, HALVES_ATTRIBUTE, 0x3f80_3fff);
    wave.set_vgpr(3, 0, 0);
    run(&mut wave, &[P2_HALF, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(3, 0), 0x3c02);
    run(&mut wave, &[SETREG_HALF_ROUND, P2_HALF, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(3, 0), 0x3c01);
}

#[test]
fn a_half_attribute_refuses_what_its_float_row_refuses() {
    // P10 a half NaN; I * P10 a single denormal.
    let nan = interpolating_wave(ONE, 0, [0x7e00, 0, 0], 0);
    let denormal = interpolating_wave(0x0100_0000, 0, [0x3400, 0, 0], 0);
    for (mut wave, want) in [(nan, float::NAN), (denormal, float::DENORMAL)] {
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[P1_HALF, ENDPGM])), want);
        assert!(snapshot(&wave) == before, "wrote");
    }
    let mut wave = interpolating_wave(ONE, ONE, HALVES_ATTRIBUTE, ONE);
    wave.m0 ^= 1;
    for line in [P1_HALF, P2_HALF] {
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), NOT_THE_PRIM_MASK);
    }
}

#[test]
fn setup_of_halves_gives_each_words_differences_as_halves() {
    // Low words 1, 3, 0.5; high words 0.5, 0.5, -1.
    assert_eq!(
        setup_halves([0x3800_3c00, 0x3800_4200, 0xbc00_3800]),
        Ok([0x3800_3c00, 0x0000_4000, 0xbe00_b800])
    );
    // 1 + 1/1024 less -(2^-11 + 2^-12): a quarter of a unit under the next
    // half float over 1 + 1/1024, to which it rounds.
    assert_eq!(
        setup_halves([0x9200, 0x3c01, 0x9200]),
        Ok([0x9200, 0x3c02, 0])
    );
    // Half denormals differ exactly: 3 * 2^-24 less 2^-24.
    assert_eq!(setup_halves([1, 3, 1]), Ok([1, 2, 0]));
    assert_eq!(setup_halves([0x3c00, 0x7e00_3c00, 0]), Err(float::NAN));
}

#[test]
fn setup_gives_p0_and_the_differences_of_vertices_1_and_2() {
    assert_eq!(setup([ONE, 0x4040_0000, HALF]), Ok([ONE, TWO, 0xbf00_0000]));
    // A difference that cancels is +0, as a sum of floats is.
    assert_eq!(setup([ONE, ONE, ONE]), Ok([ONE, 0, 0]));
    assert_eq!(setup([ONE, 0x7fc0_0000, ONE]), Err(float::NAN));
    // 2^-125 apart by one unit: the difference is below the smallest normal.
    assert_eq!(setup([0x0100_0000, 0x0100_0001, ONE]), Err(float::DENORMAL));
}

// --- Exports -----------------------------------------------------------------

const EXPORT_POS0: Line = ("exp pos0 v1, v2, v3, v0 done", &[0xf80008cf, 0x00030201]);
const EXPORT_PARAM0: Line = ("exp param0 v4, v5, v6, v7", &[0xf800020f, 0x07060504]);
const EXPORT_MRT0: Line = (
    "exp mrt0 v0, v0, off, off done compr vm",
    &[0xf8001c03, 0x00000000],
);
const EXPORT_POS1: Line = ("exp pos1 v0, v0, v0, v0 done", &[0xf80008df, 0x00000000]);
const EXPORT_MRT1: Line = ("exp mrt1 v1, off, v2, off", &[0xf8000015, 0x00020001]);

/// A wave whose VGPR `reg` holds `100 * reg + lane` in every lane.
fn numbered_wave(exec: u64) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = exec;
    for reg in 0..8 {
        fill(&mut wave, reg, |l| 100 * u32::from(reg) + l as u32);
    }
    wave
}

/// The values an export of the VGPRs `sources` records in [`numbered_wave`]
/// with EXEC `exec`.
fn numbered_values(exec: u64, sources: [Option<u8>; SOURCES]) -> [[u32; LANES]; SOURCES] {
    sources.map(|source| {
        std::array::from_fn(|l| match source {
            Some(reg) if exec >> l & 1 == 1 => 100 * u32::from(reg) + l as u32,
            _ => 0,
        })
    })
}

#[test]
fn an_export_records_its_fields_and_each_active_lanes_dwords() {
    let exec = 0x8000_0001_0000_f00f;
    let mut wave = numbered_wave(exec);
    let before = snapshot(&wave);
    run(
        &mut wave,
        &[EXPORT_POS0, EXPORT_PARAM0, EXPORT_MRT1, ENDPGM],
    )
    .unwrap();
    assert!(snapshot(&wave) == before, "an export writes no register");
    assert_eq!(
        wave.exports.keys().copied().collect::<Vec<_>>(),
        [1, 12, 32]
    );

    let pos0 = &wave.exports[&12];
    assert!(pos0.how.done && !pos0.how.compr && !pos0.how.vm);
    assert_eq!(pos0.how.enable, 0xf);
    assert_eq!(pos0.lanes, exec);
    assert_eq!(
        pos0.values,
        numbered_values(exec, [Some(1), Some(2), Some(3), Some(0)])
    );
    let param0 = &wave.exports[&32];
    assert!(!param0.how.done);
    assert_eq!(
        param0.values,
        numbered_values(exec, [Some(4), Some(5), Some(6), Some(7)])
    );
    // `off` records zeros.
    let mrt1 = &wave.exports[&1];
    assert_eq!(mrt1.how.enable, 0b0101);
    assert_eq!(
        mrt1.values,
        numbered_values(exec, [Some(1), None, Some(2), None])
    );
}

#[test]
fn a_compressed_export_is_recorded_as_given_and_with_no_lane_too() {
    let mut wave = numbered_wave(ALL_LANES);
    run(&mut wave, &[EXPORT_MRT0, ENDPGM]).unwrap();
    let mrt0 = &wave.exports[&0];
    assert!(mrt0.how.compr && mrt0.how.done && mrt0.how.vm);
    assert_eq!(
        mrt0.values,
        numbered_values(ALL_LANES, [Some(0), Some(0), None, None])
    );

    let mut wave = numbered_wave(0);
    run(&mut wave, &[EXPORT_MRT0, ENDPGM]).unwrap();
    let none = Exported {
        how: mrt0.how,
        lanes: 0,
        values: [[0; LANES]; SOURCES],
    };
    assert_eq!(wave.exports[&0], none);
}

#[test]
fn a_target_exported_twice_or_after_its_kinds_done_is_refused() {
    let cases: [(&[Line], &[u8]); 4] = [
        (&[EXPORT_PARAM0, EXPORT_PARAM0], &[32]),
        (&[EXPORT_POS0, EXPORT_POS1], &[12]),
        (&[EXPORT_MRT0, EXPORT_MRT1], &[0]),
        // Done ends its own kind only, and a target not yet exported is
        // still free.
        (
            &[EXPORT_POS0, EXPORT_PARAM0, EXPORT_MRT1, EXPORT_PARAM0],
            &[1, 12, 32],
        ),
    ];
    for (lines, kept) in cases {
        let mut wave = numbered_wave(ALL_LANES);
        let mut program = lines.to_vec();
        program.push(ENDPGM);
        let stopped = run(&mut wave, &program);
        let last = (lines.len() - 1) * 2;
        assert!(
            matches!(stopped, Err(Error::Refused { offset, refusal, .. }) if offset == last && refusal == REPEATED),
            "{lines:?}: {stopped:?}"
        );
        let targets: Vec<u8> = wave.exports.keys().copied().collect();
        assert_eq!(targets, kept, "{lines:?}: the first exports are kept");
    }
}

#[test]
fn exports_to_targets_not_modelled_are_refused_whatever_the_wave_holds() {
    let lines: [Line; 3] = [
        ("exp mrtz v0, off, off, off", &[0xf8000081, 0x00000000]),
        ("exp pos4 v0, off, off, off", &[0xf8000101, 0x00000000]),
        (
            "exp invalid_target_10 v0, off, off, off",
            &[0xf80000a1, 0x00000000],
        ),
    ];
    for line in lines {
        let mut wave = numbered_wave(ALL_LANES);
        assert_eq!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            Refusal::Operand,
            "{}",
            line.0
        );
        assert!(wave.exports.is_empty(), "{}", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(Refusal::Operand));
    }
    let last: Line = ("exp param31 v3, off, off, off", &[0xf80003f1, 0x00000003]);
    let mut wave = numbered_wave(ALL_LANES);
    run(&mut wave, &[last, ENDPGM]).unwrap();
    assert_eq!(wave.exports[&63].values[0][5], 305);
}

/// What a program that draws depth alone ends with.
const EXPORT_NULL: Line = (
    "exp null off, off, off, off done vm",
    &[0xf8001890, 0x00000000],
);

#[test]
fn an_export_to_null_gives_no_colour_and_says_which_lanes_are_valid() {
    use crate::export::{meaning, ColourFormat, Output, INACTIVE};
    let given = |wave: &Wave64, lane| meaning(&wave.exports[&9], lane, ColourFormat::Abgr32);
    let not_valid: Line = ("exp null off, off, off, off", &[0xf8000090, 0x00000000]);
    for (line, inactive) in [
        (EXPORT_NULL, Ok(Output::Discard)),
        (not_valid, Err(INACTIVE)),
    ] {
        let mut wave = numbered_wave(0b10);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.exports[&9].values, [[0; LANES]; SOURCES]);
        assert_eq!(given(&wave, 1), Ok(Output::Colour([None; SOURCES])));
        assert_eq!(given(&wave, 0), inactive, "{}", line.0);
    }
    // It is of the colours' type: done ends both.
    for lines in [[EXPORT_NULL, EXPORT_MRT1], [EXPORT_MRT0, EXPORT_NULL]] {
        let mut wave = numbered_wave(ALL_LANES);
        let stopped = run(&mut wave, &[lines[0], lines[1], ENDPGM]);
        assert_eq!(refusal(stopped), REPEATED);
    }
}

#[test]
fn a_pixel_is_valid_by_the_last_export_with_vm() {
    use crate::export::{valid, VALID_MASKS};
    // Lane 0 is active at the first export of each and not at the second,
    // lane 1 at the second alone.
    let run_of = |first: Line, second: Line| {
        let narrow: Line = ("s_mov_b64 exec, 2", &[0xbefe0482]);
        let mut wave = numbered_wave(1);
        run(&mut wave, &[first, narrow, second, ENDPGM]).unwrap();
        [0, 1, 2].map(|lane| valid(&wave.exports, lane))
    };
    let colour: Line = ("exp mrt0 v1, v2, v3, v4", &[0xf800000f, 0x04030201]);
    let colour_vm: Line = ("exp mrt0 v1, v2, v3, v4 vm", &[0xf800100f, 0x04030201]);
    let second_last: Line = ("exp mrt1 v1, v2, v3, v4 done vm", &[0xf800181f, 0x04030201]);
    let null: Line = ("exp null off, off, off, off done", &[0xf8000890, 0]);
    let null_vm: Line = ("exp null off, off, off, off vm", &[0xf8001090, 0]);
    let yes = Ok(Some(true));
    let no = Ok(Some(false));
    for (first, second, lanes) in [
        (colour_vm, EXPORT_NULL, [no, yes, no]),
        // As the slots are numbered, the last is not the highest.
        (null_vm, second_last, [no, yes, no]),
        (colour, EXPORT_NULL, [no, yes, no]),
        // The last does not say, and only one before it does.
        (colour_vm, null, [yes, no, no]),
        (colour, null, [Ok(None); 3]),
        // Two say it, and neither is known to be the last.
        (colour_vm, null_vm, [Err(VALID_MASKS), Err(VALID_MASKS), no]),
    ] {
        assert_eq!(
            run_of(first, second),
            lanes,
            "{} then {}",
            first.0,
            second.0
        );
    }
}

#[test]
fn an_export_to_null_that_sends_data_is_refused_whatever_the_wave_holds() {
    let lines: [Line; 2] = [
        (
            "exp null v0, off, off, off done vm",
            &[0xf8001891, 0x00000000],
        ),
        (
            "exp null off, off, off, off done compr vm",
            &[0xf8001c90, 0x00000000],
        ),
    ];
    for line in lines {
        let mut wave = numbered_wave(ALL_LANES);
        let stopped = run(&mut wave, &[line, ENDPGM]);
        assert_eq!(refusal(stopped), crate::export::FIELDS, "{}", line.0);
        assert!(wave.exports.is_empty(), "{}", line.0);
        assert_eq!(
            Wave64::refusal(&decoded(line)),
            Some(crate::export::FIELDS),
            "{}",
            line.0
        );
    }
}

const EXPORT_PRIM: Line = ("exp prim v1, off, off, off done", &[0xf8000941, 0x00000001]);

#[test]
fn a_primitive_export_is_recorded_as_the_others_and_is_done_once() {
    let exec = 0x0000_0003_8000_0001;
    let mut wave = numbered_wave(exec);
    run(&mut wave, &[EXPORT_PRIM, EXPORT_POS0, ENDPGM]).unwrap();
    let prim = &wave.exports[&20];
    assert!(prim.how.done && !prim.how.compr && !prim.how.vm);
    assert_eq!(prim.how.enable, 1);
    assert_eq!(prim.lanes, exec);
    assert_eq!(
        prim.values,
        numbered_values(exec, [Some(1), None, None, None])
    );
    // Its done ends its own kind only.
    let mut wave = numbered_wave(exec);
    let stopped = run(&mut wave, &[EXPORT_PRIM, EXPORT_PRIM, ENDPGM]);
    assert_eq!(refusal(stopped), REPEATED);
}

#[test]
fn a_primitive_export_of_other_than_x_alone_is_refused_whatever_the_wave_holds() {
    let lines: [Line; 4] = [
        ("exp prim v1, v2, off, off", &[0xf8000143, 0x00000201]),
        ("exp prim v1, v1, off, off compr", &[0xf8000543, 0x00000001]),
        ("exp prim v1, off, off, off vm", &[0xf8001141, 0x00000001]),
        ("exp prim off, off, off, off", &[0xf8000140, 0x00000000]),
    ];
    for line in lines {
        let mut wave = numbered_wave(ALL_LANES);
        assert_eq!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            PRIMITIVE_FIELDS,
            "{}",
            line.0
        );
        assert!(wave.exports.is_empty(), "{}", line.0);
        assert_eq!(
            Wave64::refusal(&decoded(line)),
            Some(PRIMITIVE_FIELDS),
            "{}",
            line.0
        );
    }
}

// --- Scalar buffer loads -----------------------------------------------------

const LOAD_0X100: Line = (
    "s_buffer_load_dword s4, s[0:3], 0x100",
    &[0xf4200100, 0xfa000100],
);
const LOAD_0X3FC: Line = (
    "s_buffer_load_dword s4, s[0:3], 0x3fc",
    &[0xf4200100, 0xfa0003fc],
);
const LOAD_0X400: Line = (
    "s_buffer_load_dword s4, s[0:3], 0x400",
    &[0xf4200100, 0xfa000400],
);
const LOAD_INTO_S0: Line = (
    "s_buffer_load_dword s0, s[0:3], null",
    &[0xf4200000, 0xfa000000],
);
const LOAD_INTO_NULL: Line = (
    "s_buffer_load_dword null, s[0:3], null",
    &[0xf4201f40, 0xfa000000],
);
const LOAD_UNALIGNED: Line = (
    "s_buffer_load_dword s4, s[0:3], 0x1",
    &[0xf4200100, 0xfa000001],
);
/// The base the tests' memory starts at: the low dword carries into the
/// high one 0x100 bytes in.
const MEMORY_BASE: u64 = 0x1_ffff_ff00;
/// Dwords of the tests' memory.
const MEMORY_DWORDS: u32 = 256;

/// A wave given [`MEMORY_DWORDS`] dwords at [`MEMORY_BASE`], dword `i`
/// holding `0x5000 + i`, with s[0:3] its descriptor.
fn memory_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.memory = Memory {
        base: MEMORY_BASE,
        dwords: (0..MEMORY_DWORDS).map(|i| 0x5000 + i).collect(),
    };
    let high = (MEMORY_BASE >> u32::BITS) as u32 | 1 << 16;
    wave.sgprs[..4].copy_from_slice(&[MEMORY_BASE as u32, high, NO_BOUND, RAW_DWORDS]);
    wave.sgprs[4] = UNTOUCHED;
    wave
}

#[test]
fn a_scalar_load_reads_the_dword_its_descriptor_and_offset_name() {
    assert_eq!(
        RAW_DWORDS, 0x1101_4fac,
        "the fields compose the shaders' word"
    );
    // Whatever EXEC holds: none, here.
    let mut wave = memory_wave();
    run(&mut wave, &[LOAD_0X100, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4], 0x5040, "past the carry into the high dword");
    run(&mut wave, &[LOAD_0X3FC, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4], 0x50ff, "the last dword given");

    // The result may replace the descriptor's own first dword, and a load
    // into null is dropped.
    run(&mut wave, &[LOAD_INTO_S0, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[0], 0x5000);
    let mut wave = memory_wave();
    let before = snapshot(&wave);
    run(&mut wave, &[LOAD_INTO_NULL, ENDPGM]).unwrap();
    assert!(snapshot(&wave) == before, "null wrote");
}

const LOAD_X2: Line = (
    "s_buffer_load_dwordx2 s[4:5], s[0:3], null",
    &[0xf4240100, 0xfa000000],
);
const LOAD_X4_AT_8: Line = (
    "s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8",
    &[0xf4280200, 0xfa000008],
);

#[test]
fn a_wide_scalar_load_reads_a_run_of_dwords_into_a_run_of_sgprs() {
    let mut wave = memory_wave();
    run(&mut wave, &[LOAD_X2, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4..6], [0x5000, 0x5001]);
    run(&mut wave, &[LOAD_X4_AT_8, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[8..12], [0x5002, 0x5003, 0x5004, 0x5005]);
}

/// A wave whose s[0:3] is a bounded descriptor of `bytes` bytes at the
/// tests' memory, with s[4..20] set to a value no load reads, so that a
/// zero read is seen written.
fn bounded(bytes: u32) -> Wave64 {
    let mut wave = memory_wave();
    let high = (MEMORY_BASE >> u32::BITS) as u32;
    wave.sgprs[..4].copy_from_slice(&[MEMORY_BASE as u32, high, bytes, RAW_BOUNDED]);
    wave.sgprs[4..20].fill(UNTOUCHED);
    wave
}

#[test]
fn a_bounded_descriptor_reads_within_its_bytes_and_zero_wholly_past_them() {
    assert_eq!(
        RAW_BOUNDED, 0x3101_4fac,
        "raw dwords, the byte offset checked"
    );
    // Bytes 8 to 24: all inside a bound of 24, two of four inside one of
    // 16, none inside 8 or 0. Each dword past is 0, and counted.
    let cases: [(u32, [u32; 4], u64); 4] = [
        (24, [0x5002, 0x5003, 0x5004, 0x5005], 0),
        (16, [0x5002, 0x5003, 0, 0], 2),
        (8, [0; 4], 4),
        (0, [0; 4], 4),
    ];
    for (bytes, want, zeroed) in cases {
        let mut wave = bounded(bytes);
        run(&mut wave, &[LOAD_X4_AT_8, ENDPGM]).unwrap();
        assert_eq!(wave.sgprs[8..12], want, "{bytes}");
        assert_eq!(wave.past_bound_zeroed, zeroed, "{bytes}");
    }
    // A two-dword load half past the bound.
    let mut wave = bounded(4);
    run(&mut wave, &[LOAD_X2, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4..6], [0x5000, 0]);
    assert_eq!(wave.past_bound_zeroed, 1);
    // A bound that is not a multiple of 4: the dword across it is refused
    // (the guides disagree there), and nothing is written or counted.
    let mut wave = bounded(23);
    let before = snapshot(&wave);
    assert_eq!(
        refusal(run(&mut wave, &[LOAD_X4_AT_8, ENDPGM])),
        SCALAR_PAST_BOUND
    );
    assert!(snapshot(&wave) == before, "a straddle wrote");
    assert_eq!(wave.past_bound_zeroed, 0);
    // A swizzled one is not read.
    let mut wave = bounded(24);
    wave.sgprs[1] |= 1 << 31;
    assert_eq!(refusal(run(&mut wave, &[LOAD_X4_AT_8, ENDPGM])), DESCRIPTOR);
}

#[test]
fn a_dword_past_the_bound_forms_no_address_but_one_inside_still_must() {
    // An unaligned base wholly past the bound reads zeros: no address is
    // formed, so its alignment is not looked at.
    let mut unaligned = bounded(0);
    unaligned.sgprs[0] += 1;
    run(&mut unaligned, &[LOAD_X4_AT_8, ENDPGM]).unwrap();
    assert_eq!(unaligned.sgprs[8..12], [0; 4]);
    // Each dword in order: a first dword inside the bound and outside the
    // memory is not given though a later one is past the bound.
    let mut below = bounded(12);
    below.sgprs[0] = (MEMORY_BASE as u32).wrapping_sub(0x200);
    let before = snapshot(&below);
    assert_eq!(refusal(run(&mut below, &[LOAD_X4_AT_8, ENDPGM])), NOT_GIVEN);
    assert!(snapshot(&below) == before, "a refused load wrote");
    assert_eq!(below.past_bound_zeroed, 0, "a refused load counted");
}

#[test]
fn a_stride_widens_a_scalar_load_s_bound_to_the_records_times_it() {
    // 2 records of 16 bytes hold bytes 8 to 24; 1 holds two of the dwords.
    let cases: [(u32, [u32; 4]); 2] = [
        (2, [0x5002, 0x5003, 0x5004, 0x5005]),
        (1, [0x5002, 0x5003, 0, 0]),
    ];
    for (records, want) in cases {
        let mut wave = bounded(records);
        wave.sgprs[1] |= 16 << 16;
        run(&mut wave, &[LOAD_X4_AT_8, ENDPGM]).unwrap();
        assert_eq!(wave.sgprs[8..12], want, "{records} records");
    }
}

/// `s_buffer_load_dwordx2 s[4:5], s[0:3], s12 offset:0x10`.
const LOAD_X2_SGPR: Line = (
    "s_buffer_load_dwordx2 s[4:5], s[0:3], s12 offset:0x10",
    &[0xf4240100, 0x18000010],
);

#[test]
fn an_sgpr_offset_far_past_the_bound_reads_zeros_but_one_past_4_gib_is_refused() {
    let mut wave = bounded(24);
    wave.sgprs[12] = 0xffff_ffe0;
    run(&mut wave, &[LOAD_X2_SGPR, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4..6], [0, 0]);
    assert_eq!(wave.past_bound_zeroed, 2);
    // The immediate plus the SGPR at 4 GiB and past: whether the console
    // wraps the sum is not stated. At 0xffff_ffec the first dword is past
    // the bound and would read 0, but the second is at 4 GiB, so the
    // load is refused with nothing written or counted.
    for register in [0xffff_ffec, 0xffff_fff0, 0xffff_fff4, 0xffff_fffc] {
        let mut wave = bounded(24);
        wave.sgprs[12] = register;
        let before = snapshot(&wave);
        assert_eq!(
            refusal(run(&mut wave, &[LOAD_X2_SGPR, ENDPGM])),
            SCALAR_PAST_BOUND,
            "{register:#x}"
        );
        assert!(snapshot(&wave) == before, "{register:#x} wrote");
        assert_eq!(wave.past_bound_zeroed, 0, "{register:#x} counted");
    }
}

#[test]
fn a_one_dword_load_past_the_bound_writes_0_through_its_operand() {
    let mut wave = bounded(0x100);
    run(&mut wave, &[LOAD_0X100, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4], 0);
    assert_eq!(wave.past_bound_zeroed, 1);
    let mut wave = bounded(0x104);
    run(&mut wave, &[LOAD_0X100, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[4], 0x5040);
    assert_eq!(wave.past_bound_zeroed, 0);
}

#[test]
fn a_32_bit_address_is_read_in_the_window_the_memory_starts_in() {
    let memory = Memory {
        base: 0x1_2f2f_0000,
        dwords: vec![7, 8],
    };
    assert_eq!(memory.dword(0x2f2f_0004), Some(8));
    assert_eq!(memory.dword(0x1_2f2f_0004), Some(8));
    assert_eq!(memory.dword(0x2_2f2f_0004), None);
    let low = Memory {
        base: 0x1000,
        dwords: vec![7],
    };
    assert_eq!(low.dword(0x1000), Some(7));
    assert_eq!(low.dword(0xffc), None, "below the base");
    // A region across a 4 GiB line (run 164's: 0xbfff0000 to
    // 0x1093f0000): a low half below the base's names the bytes past it.
    let across = Memory {
        base: 0xffff_fff8,
        dwords: vec![1, 2, 3, 4],
    };
    assert_eq!(across.dword(0xffff_fffc), Some(2));
    assert_eq!(across.dword(0x0000_0004), Some(4), "the last dword");
    assert_eq!(across.dword(0x1_0000_0004), Some(4));
    assert_eq!(across.dword(0x0000_0008), None, "past the end");
    assert_eq!(widened(0x0000_0010, 0xbfff_0000), 0x1_0000_0010);
    assert_eq!(widened(0x1_0000_0010, 0xbfff_0000), 0x1_0000_0010);
}

#[test]
fn a_dword_is_written_where_it_is_read_and_nowhere_else() {
    let mut across = Memory {
        base: 0xffff_fff8,
        dwords: vec![1, 2, 3, 4],
    };
    // A 32-bit address names the same dword for a write as for a read.
    assert_eq!(across.set_dword(0x0000_0004, 9), Some(()));
    assert_eq!(across.dword(0x1_0000_0004), Some(9));
    let before = across.clone();
    for address in [0x0000_0008, 0xffff_fff4, 0xffff_fff9] {
        assert_eq!(across.set_dword(address, 5), None, "{address:#x}");
    }
    assert_eq!(across, before, "a write not given writes nothing");
}

#[test]
fn a_load_through_another_descriptor_or_outside_the_memory_is_refused() {
    // A scalar load reads raw dwords whatever word 3's format and channel
    // selects say.
    for bit in [0, 12, 24, 28] {
        let mut wave = memory_wave();
        wave.sgprs[3] ^= 1 << bit;
        run(&mut wave, &[LOAD_0X100, ENDPGM]).unwrap();
        assert_eq!(wave.sgprs[4], 0x5040, "word 3 bit {bit}");
    }
    // Not a buffer, swizzled, or a bound past a dword of bytes (a stride
    // of 3 times every record).
    for (word, bit) in [(1, 17), (1, 31), (3, 30), (3, 31)] {
        let mut wave = memory_wave();
        wave.sgprs[word] ^= 1 << bit;
        let before = snapshot(&wave);
        assert_eq!(
            refusal(run(&mut wave, &[LOAD_0X100, ENDPGM])),
            DESCRIPTOR,
            "word {word} bit {bit}"
        );
        assert!(snapshot(&wave) == before, "word {word} bit {bit} wrote");
    }
    // One past the end, unaligned, and below the base.
    let mut below = memory_wave();
    below.sgprs[0] = (MEMORY_BASE as u32).wrapping_sub(0x200);
    let cases = [
        (memory_wave(), LOAD_0X400, NOT_GIVEN),
        (memory_wave(), LOAD_UNALIGNED, SCALAR_UNALIGNED),
        (below, LOAD_0X100, NOT_GIVEN),
    ];
    for (mut wave, line, want) in cases {
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
    }
    assert_eq!(Wave64::refusal(&decoded(LOAD_0X100)), None);
}

#[test]
fn scalar_memory_forms_not_modelled_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 4] = [
        (
            (
                "s_buffer_load_dword s4, s[0:3], vcc_lo",
                &[0xf4200100, 0xd4000000],
            ),
            Refusal::Operand,
        ),
        (
            (
                "s_buffer_load_dword s4, s[0:3], 0x10 glc",
                &[0xf4210100, 0xfa000010],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "s_buffer_load_dword s4, s[0:3], 0x4 dlc",
                &[0xf4204100, 0xfa000004],
            ),
            Refusal::Modifier("dlc"),
        ),
        // A negative offset: llvm-mc assembles none, but disassembles this.
        (
            (
                "s_buffer_load_dword s4, s[0:3], -0x4",
                &[0xf4200100, 0xfa1ffffc],
            ),
            Refusal::Operand,
        ),
    ];
    for (line, want) in cases {
        let mut wave = memory_wave();
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
}

#[test]
fn memory_gives_aligned_dwords_inside_it_only() {
    let memory = memory_wave().memory;
    assert_eq!(memory.dword(MEMORY_BASE), Some(0x5000));
    assert_eq!(memory.dword(MEMORY_BASE + 4), Some(0x5001));
    assert_eq!(memory.dword(MEMORY_BASE + 2), None);
    assert_eq!(memory.dword(MEMORY_BASE - 4), None);
    assert_eq!(
        memory.dword(MEMORY_BASE + 4 * u64::from(MEMORY_DWORDS)),
        None
    );
    assert_eq!(Memory::default().dword(0), None);
}

// --- Scalar pointer loads ----------------------------------------------------

const POINTER_X1: Line = ("s_load_dword s4, s[2:3], 0x3fc", &[0xf4000101, 0xfa0003fc]);
const POINTER_X2: Line = (
    "s_load_dwordx2 s[4:5], s[2:3], 0x10",
    &[0xf4040101, 0xfa000010],
);
const POINTER_X4: Line = (
    "s_load_dwordx4 s[4:7], s[2:3], 0x10",
    &[0xf4080101, 0xfa000010],
);
const POINTER_X8: Line = (
    "s_load_dwordx8 s[8:15], s[2:3], 0x20",
    &[0xf40c0201, 0xfa000020],
);
/// Across the carry of the base's low dword, 0x100 bytes in.
const POINTER_X16: Line = (
    "s_load_dwordx16 s[4:19], s[2:3], 0xf8",
    &[0xf4100101, 0xfa0000f8],
);
/// Its last dword is one past the memory's end.
const POINTER_X16_PAST: Line = (
    "s_load_dwordx16 s[4:19], s[2:3], 0x3c4",
    &[0xf4100101, 0xfa0003c4],
);
/// Onto the pointer: s[0:3] takes s2 and s3, then the pair alone.
const POINTER_ONTO_ITS_BASE: Line = (
    "s_load_dwordx4 s[0:3], s[2:3], null",
    &[0xf4080001, 0xfa000000],
);
const POINTER_ONTO_ITS_PAIR: Line = (
    "s_load_dwordx2 s[2:3], s[2:3], 0x3f8",
    &[0xf4040081, 0xfa0003f8],
);

/// Into the last SGPRs a tuple can name: s105 is the last.
const POINTER_X16_TOP: Line = (
    "s_load_dwordx16 s[88:103], s[2:3], 0x10",
    &[0xf4101601, 0xfa000010],
);
const POINTER_X2_TOP: Line = (
    "s_load_dwordx2 s[104:105], s[2:3], 0x10",
    &[0xf4041a01, 0xfa000010],
);

/// A wave given the tests' memory, with its base as the pointer in s[2:3]
/// and every other SGPR [`UNTOUCHED`].
fn pointer_wave() -> Wave64 {
    let mut wave = memory_wave();
    wave.sgprs.fill(UNTOUCHED);
    wave.sgprs[2] = MEMORY_BASE as u32;
    wave.sgprs[3] = (MEMORY_BASE >> u32::BITS) as u32;
    wave
}

#[test]
fn a_pointer_load_reads_the_dwords_its_base_and_offset_name_into_count_sgprs() {
    // The line, its first destination SGPR, dwords and first memory dword.
    let cases = [
        (POINTER_X1, 4, 1, 0xff),
        (POINTER_X2, 4, 2, 0x4),
        (POINTER_X4, 4, 4, 0x4),
        (POINTER_X8, 8, 8, 0x8),
        (POINTER_X16, 4, 16, 0x3e),
        (POINTER_ONTO_ITS_BASE, 0, 4, 0),
        (POINTER_ONTO_ITS_PAIR, 2, 2, 0xfe),
        (POINTER_X16_TOP, 88, 16, 0x4),
        (POINTER_X2_TOP, 104, 2, 0x4),
    ];
    for (line, first, count, dword) in cases {
        // Whatever EXEC holds: a scalar load does not look at it.
        for exec in [0, ALL_LANES] {
            let mut wave = pointer_wave();
            wave.exec = exec;
            let mut want = wave.clone();
            for i in 0..count {
                want.sgprs[first + i] = 0x5000 + dword + i as u32;
            }
            run(&mut wave, &[line, ENDPGM]).unwrap();
            assert!(snapshot(&wave) == snapshot(&want), "{}", line.0);
        }
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
    // A tuple past s105 does not decode, so no load writes past the file.
    let past = decode_wave(&[0xf4101801, 0xfa000010], 0, Wave::Wave64);
    assert!(past.is_err(), "s_load_dwordx16 s[96:111] decoded");
}

#[test]
fn a_pointer_load_adds_its_offset_sgpr_without_its_two_low_bits() {
    // s5 = 0x13 reads from byte 0x10, dword 4; with 0x8 more, dword 6.
    let cases: [(Line, u32); 2] = [
        (
            ("s_load_dword s4, s[2:3], s5", &[0xf4000101, 0x0a000000]),
            4,
        ),
        (
            (
                "s_load_dword s4, s[2:3], s5 offset:0x8",
                &[0xf4000101, 0x0a000008],
            ),
            6,
        ),
    ];
    for (line, dword) in cases {
        let mut wave = pointer_wave();
        wave.sgprs[5] = 0x13;
        let mut want = wave.clone();
        want.sgprs[4] = 0x5000 + dword;
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert!(snapshot(&wave) == snapshot(&want), "{}", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
    // A buffer load adds it the same way.
    let line: Line = (
        "s_buffer_load_dword s4, s[0:3], s5",
        &[0xf4200100, 0x0a000000],
    );
    let mut wave = memory_wave();
    wave.sgprs[5] = 0x13;
    let mut want = wave.clone();
    want.sgprs[4] = 0x5004;
    run(&mut wave, &[line, ENDPGM]).unwrap();
    assert!(snapshot(&wave) == snapshot(&want), "{}", line.0);
}

#[test]
fn a_pointer_load_refused_by_its_values_writes_nothing() {
    // A base outside the memory, past its end in the last dword only, and
    // pointers that are not canonical: each upper bit's end and the low
    // bits.
    let mut below = pointer_wave();
    below.sgprs[2] -= 0x200;
    let cases = [
        (below, POINTER_X4, NOT_GIVEN),
        (pointer_wave(), POINTER_X16_PAST, NOT_GIVEN),
    ];
    let pointers = [(3, 1 << 16), (3, 1 << 31), (2, 1), (2, 2)];
    let pointers = pointers.map(|(sgpr, bit)| {
        let mut wave = pointer_wave();
        wave.sgprs[sgpr] ^= bit;
        (wave, POINTER_X2, LOAD_POINTER)
    });
    for (mut wave, line, want) in cases.into_iter().chain(pointers) {
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn pointer_load_forms_not_modelled_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 9] = [
        (
            (
                "s_load_dword s4, s[2:3], 0x10 glc",
                &[0xf4010101, 0xfa000010],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "s_load_dword s4, s[2:3], 0x10 dlc",
                &[0xf4004101, 0xfa000010],
            ),
            Refusal::Modifier("dlc"),
        ),
        (
            // An offset register that is not one SGPR.
            ("s_load_dword s4, s[2:3], vcc_lo", &[0xf4000101, 0xd4000000]),
            Refusal::Operand,
        ),
        // A negative offset: llvm-mc assembles none, but disassembles this.
        (
            ("s_load_dword s4, s[2:3], -0x4", &[0xf4000101, 0xfa1ffffc]),
            Refusal::Operand,
        ),
        (
            ("s_load_dword s4, s[2:3], 0x2", &[0xf4000101, 0xfa000002]),
            Refusal::Operand,
        ),
        // A base pair that is not SGPRs.
        (
            ("s_load_dword s4, vcc, 0x10", &[0xf4000135, 0xfa000010]),
            Refusal::Operand,
        ),
        // Destinations that are not SGPRs.
        (
            (
                "s_load_dword vcc_lo, s[2:3], null",
                &[0xf4001a81, 0xfa000000],
            ),
            Refusal::Operand,
        ),
        (
            ("s_load_dword null, s[2:3], null", &[0xf4001f41, 0xfa000000]),
            Refusal::Operand,
        ),
        // The encoding names s5, which no tuple of four starts on; llvm-mc
        // prints the aligned tuple.
        (
            (
                "s_load_dwordx4 s[4:7], s[2:3], 0x10",
                &[0xf4080141, 0xfa000010],
            ),
            Refusal::Unestablished("a misaligned SGPR tuple"),
        ),
    ];
    for (line, want) in cases {
        let mut wave = pointer_wave();
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{} wrote", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
    // A destination of another number of SGPRs than the opcode reads,
    // which the decoder does not give: set by hand.
    let mut inst = decoded(POINTER_X16);
    inst.operands[0] = decoded(POINTER_X2).operands[0].clone();
    let mut wave = pointer_wave();
    let before = snapshot(&wave);
    assert_eq!(wave.execute(&inst).err(), Some(Refusal::Operand));
    assert!(snapshot(&wave) == before, "a narrow destination wrote");
    assert_eq!(Wave64::refusal(&inst), Some(Refusal::Operand));
}

// --- Between the halves ----------------------------------------------------

const READLANE_40: Line = ("v_readlane_b32 s0, v0, 40", &[0xd7600000, 0x00015100]);
const READLANE_S10: Line = ("v_readlane_b32 s1, v0, s10", &[0xd7600001, 0x00001500]);
const READFIRSTLANE: Line = ("v_readfirstlane_b32 s2, v0", &[0x7e040500]);
const READFIRSTLANE_EXEC: Line = ("v_readfirstlane_b32 exec_lo, v0", &[0x7efc0500]);
const WRITELANE_63: Line = ("v_writelane_b32 v1, s3, 63", &[0xd7610001, 0x00017e03]);

#[test]
fn readlane_writelane_and_readfirstlane_cross_the_halves_whatever_exec_holds() {
    let lines = [
        READLANE_40,
        READLANE_S10,
        READFIRSTLANE,
        WRITELANE_63,
        ENDPGM,
    ];
    let mut wave = source_wave();
    wave.exec = 0x0000_ffff_0000_0000;
    wave.sgprs[10] = 64 + 7;
    wave.sgprs[3] = 0x1234;
    run(&mut wave, &lines).unwrap();
    assert_eq!(wave.sgprs[0], SOURCE + 40);
    assert_eq!(wave.sgprs[1], SOURCE + 7, "the lane select is modulo 64");
    assert_eq!(
        wave.sgprs[2],
        SOURCE + 32,
        "the first active lane is in the high half"
    );
    expect(&wave, 1, |l| if l == 63 { 0x1234 } else { UNTOUCHED });

    wave.exec = 0;
    run(&mut wave, &lines).unwrap();
    assert_eq!(wave.sgprs[2], SOURCE, "no active lane reads lane 0");
}

// --- DPP -------------------------------------------------------------------

const DPP_SHR: Line = (
    "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff011100],
);
const DPP_SHR_BOUND: Line = (
    "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    &[0x7e0202fa, 0xff091100],
);
const DPP_SHR_ROWS_0_3: Line = (
    "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0x9 bank_mask:0xf bound_ctrl:1",
    &[0x7e0202fa, 0x9f091100],
);
const DPP_SHR_BANK_0: Line = (
    "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0x1 bound_ctrl:1",
    &[0x7e0202fa, 0xf1091100],
);
const DPP_SHR_FI: Line = (
    "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1",
    &[0x7e0202fa, 0xff0d1100],
);
const DPP_QUAD_REVERSE: Line = (
    "v_mov_b32_dpp v1, v0 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff001b00],
);
const DPP_SHL_15: Line = (
    "v_mov_b32_dpp v1, v0 row_shl:15 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff010f00],
);
const DPP_ROR_4: Line = (
    "v_mov_b32_dpp v1, v0 row_ror:4 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff012400],
);
const DPP_MIRROR: Line = (
    "v_mov_b32_dpp v1, v0 row_mirror row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff014000],
);
const DPP_HALF_MIRROR: Line = (
    "v_mov_b32_dpp v1, v0 row_half_mirror row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff014100],
);
const DPP_SHARE_5: Line = (
    "v_mov_b32_dpp v1, v0 row_share:5 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff015500],
);
const DPP_XMASK_1: Line = (
    "v_mov_b32_dpp v1, v0 row_xmask:1 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff016100],
);

/// The lane `l` reads under `row_shr:1`, or `None` at a row's first lane.
fn shifted_right(l: usize) -> Option<u32> {
    (l % 16 != 0).then(|| SOURCE + l as u32 - 1)
}

#[test]
fn dpp16_moves_lanes_within_rows() {
    let cases: [(Line, ByLane<u32>); 11] = [
        (DPP_SHR, |l| shifted_right(l).unwrap_or(UNTOUCHED)),
        (DPP_SHR_BOUND, |l| shifted_right(l).unwrap_or(0)),
        // The row mask counts the wave's rows: row 0 of the low half and
        // row 1 of the high half.
        (DPP_SHR_ROWS_0_3, |l| match l / 16 {
            1 | 2 => UNTOUCHED,
            _ => shifted_right(l).unwrap_or(0),
        }),
        (DPP_SHR_BANK_0, |l| match l % 16 {
            0..=3 => shifted_right(l).unwrap_or(0),
            _ => UNTOUCHED,
        }),
        (DPP_QUAD_REVERSE, |l| {
            SOURCE + (l - l % 4 + 3 - l % 4) as u32
        }),
        (DPP_SHL_15, |l| {
            if l % 16 == 0 {
                SOURCE + l as u32 + 15
            } else {
                UNTOUCHED
            }
        }),
        (DPP_ROR_4, |l| {
            SOURCE + (l - l % 16 + (l % 16 + 12) % 16) as u32
        }),
        (DPP_MIRROR, |l| SOURCE + (l - l % 16 + 15 - l % 16) as u32),
        (DPP_HALF_MIRROR, |l| SOURCE + (l - l % 8 + 7 - l % 8) as u32),
        (DPP_SHARE_5, |l| SOURCE + (l - l % 16 + 5) as u32),
        (DPP_XMASK_1, |l| SOURCE + (l ^ 1) as u32),
    ];
    for (line, want) in cases {
        let mut wave = source_wave();
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let got: Vec<u32> = (0..LANES).map(|l| wave.vgpr(1, l)).collect();
        let want: Vec<u32> = (0..LANES).map(want).collect();
        assert_eq!(got, want, "{}", line.0);
    }
}

#[test]
fn dpp16_inactive_sources_follow_fi_and_bound_ctrl() {
    // Lanes 5 and 40 are off: lanes 6 and 41 read them. Each half reads
    // its own EXEC bits.
    let exec = ALL_LANES & !(1 << 5 | 1 << 40);
    let read_off = |l: usize| l == 6 || l == 41;
    let cases: [(Line, ByLane<Option<u32>>); 3] = [
        (DPP_SHR, |_| None),
        (DPP_SHR_BOUND, |_| Some(0)),
        (DPP_SHR_FI, |l| Some(SOURCE + l as u32 - 1)),
    ];
    for (line, from_off_lane) in cases {
        let mut wave = source_wave();
        wave.exec = exec;
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let bound = line.0.contains("bound_ctrl");
        expect(&wave, 1, |l| match l {
            _ if exec >> l & 1 == 0 => UNTOUCHED,
            _ if read_off(l) => from_off_lane(l).unwrap_or(UNTOUCHED),
            _ => shifted_right(l).unwrap_or(if bound { 0 } else { UNTOUCHED }),
        });
    }
}

const DPP_ADD_SWAP: Line = (
    "v_add_nc_u32_dpp v1, v0, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
    &[0x4a0204fa, 0xff00b100],
);
const DPP_SHR_IN_PLACE: Line = (
    "v_mov_b32_dpp v0, v0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
    &[0x7e0002fa, 0xff091100],
);

#[test]
fn dpp16_moves_only_source_0_and_reads_before_writing() {
    let mut wave = source_wave();
    fill(&mut wave, 2, |l| 1000 * l as u32);
    run(&mut wave, &[DPP_ADD_SWAP, DPP_SHR_IN_PLACE, ENDPGM]).unwrap();
    expect(&wave, 1, |l| SOURCE + (l ^ 1) as u32 + 1000 * l as u32);
    expect(&wave, 0, |l| shifted_right(l).unwrap_or(0));
}

const DPP8_REVERSE: Line = (
    "v_mov_b32_dpp v1, v0 dpp8:[7,6,5,4,3,2,1,0]",
    &[0x7e0202e9, 0x05397700],
);
const DPP8_REVERSE_FI: Line = (
    "v_mov_b32_dpp v1, v0 dpp8:[7,6,5,4,3,2,1,0] fi:1",
    &[0x7e0202ea, 0x05397700],
);

#[test]
fn dpp8_moves_lanes_within_groups_of_eight() {
    let reversed = |l: usize| SOURCE + (l - l % 8 + 7 - l % 8) as u32;
    let mut wave = source_wave();
    run(&mut wave, &[DPP8_REVERSE, ENDPGM]).unwrap();
    expect(&wave, 1, reversed);

    // One lane off, in either half; the lane of its group's mirror reads
    // it. Each half reads its own EXEC bits.
    for off in [3, 35] {
        let exec = ALL_LANES & !(1 << off);
        let mut wave = source_wave();
        wave.exec = exec;
        run(&mut wave, &[DPP8_REVERSE_FI, ENDPGM]).unwrap();
        expect(&wave, 1, |l| if l == off { UNTOUCHED } else { reversed(l) });

        let mut wave = source_wave();
        wave.exec = exec;
        assert!(
            matches!(
                refusal(run(&mut wave, &[DPP8_REVERSE, ENDPGM])),
                Refusal::Unestablished(_)
            ),
            "lane {off} off"
        );
        expect(&wave, 1, |_| UNTOUCHED);
    }
}

/// What an instruction gives a lane of the float DPP moves to it (`None`
/// where DPP disables the lane), its second source and its old destination.
type Moved32 = fn(Option<f32>, f32, f32) -> f32;

/// Float arithmetic with DPP, and the control it is moved by.
const FLOAT_DPP: [(Line, ByLane<Option<usize>>, Moved32); 9] = [
    (
        (
            "v_add_f32_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
            &[0x060204fa, 0xff011100],
        ),
        row_before,
        |a, b, old| a.map_or(old, |a| a + b),
    ),
    (
        (
            "v_add_f32_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
            &[0x060204fa, 0xff091100],
        ),
        row_before,
        |a, b, _| a.unwrap_or(0.0) + b,
    ),
    (
        (
            "v_min_f32_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
            &[0x1e0204fa, 0xff011100],
        ),
        row_before,
        |a, b, old| a.map_or(old, |a| a.min(b)),
    ),
    (
        (
            "v_max_f32_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf fi:1",
            &[0x200204fa, 0xff051100],
        ),
        row_before,
        |a, b, old| a.map_or(old, |a| a.max(b)),
    ),
    (
        (
            "v_fmac_f32_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
            &[0x560204fa, 0xff011100],
        ),
        row_before,
        |a, b, old| a.map_or(old, |a| a * b + old),
    ),
    (
        (
            "v_sqrt_f32_dpp v1, v0 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf",
            &[0x7e0266fa, 0xff001b00],
        ),
        |lane| Some(lane ^ 3),
        |a, _, old| a.map_or(old, f32::sqrt),
    ),
    (
        (
            "v_cvt_f32_ubyte0_dpp v1, v0 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf",
            &[0x7e0222fa, 0xff001b00],
        ),
        |lane| Some(lane ^ 3),
        |a, _, old| a.map_or(old, |a| (a.to_bits() & 0xff) as f32),
    ),
    (
        (
            "v_add_f32_dpp v1, v0, v2 dpp8:[7,6,5,4,3,2,1,0]",
            &[0x060204e9, 0x05397700],
        ),
        |lane| Some(lane ^ 7),
        |a, b, old| a.map_or(old, |a| a + b),
    ),
    (
        (
            "v_add_f32_dpp v1, v0, v2 dpp8:[7,6,5,4,3,2,1,0] fi:1",
            &[0x060204ea, 0x05397700],
        ),
        |lane| Some(lane ^ 7),
        |a, b, old| a.map_or(old, |a| a + b),
    ),
];

/// The lane before `lane` in its row.
fn row_before(lane: usize) -> Option<usize> {
    (lane % 16 != 0).then(|| lane - 1)
}

/// A wave whose v0, v1 and v2 hold [`LANE_FLOATS`], as single floats, or as the half floats `half` makes of them with other
/// bits above.
fn lane_floats(half: Option<fn(f32) -> u32>) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    for (reg, value) in LANE_FLOATS.iter().enumerate() {
        fill(&mut wave, reg as u8, |lane| match half {
            Some(half) => HALF_ABOVE | half(value(lane)),
            None => value(lane).to_bits(),
        });
    }
    wave
}

/// What v0, v1 and v2 of [`lane_floats`] hold: a square in v0.
const LANE_FLOATS: [fn(usize) -> f32; 3] = [
    |lane| ((lane % 32) * (lane % 32)) as f32,
    |lane| 3.0 + lane as f32,
    |lane| 20.0 - 0.5 * lane as f32,
];
const HALF_ABOVE: u32 = 0x1234_0000;

#[test]
fn float_arithmetic_takes_its_first_source_from_the_lane_dpp_names() {
    let [a, old, b] = LANE_FLOATS;
    // Lanes 6 and 41 are off.
    for exec in [ALL_LANES, ALL_LANES & !(1 << 6 | 1 << 41)] {
        for (line, from, gives) in FLOAT_DPP {
            let active = |lane: usize| exec >> lane & 1 == 1;
            let fi = line.0.ends_with("fi:1");
            if exec != ALL_LANES && line.0.contains("dpp8") && !fi {
                // An inactive lane's value is refused, as any opcode's.
                continue;
            }
            let mut wave = lane_floats(None);
            wave.exec = exec;
            run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e:?}", line.0));
            for lane in 0..LANES {
                let moved = from(lane).filter(|from| fi || active(*from)).map(a);
                let want = match active(lane) {
                    true => gives(moved, b(lane), old(lane)),
                    false => old(lane),
                };
                let got = f32::from_bits(wave.vgpr(1, lane));
                assert_eq!(got, want, "{} lane {lane}", line.0);
            }
        }
    }
}

const HALF_ADD_DPP: Line = (
    "v_add_f16_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
    &[0x640204fa, 0xff011100],
);
const HALF_ADD_DPP8: Line = (
    "v_add_f16_dpp v1, v0, v2 dpp8:[7,6,5,4,3,2,1,0]",
    &[0x640204e9, 0x05397700],
);

#[test]
fn half_float_arithmetic_takes_its_first_source_from_the_lane_dpp_names() {
    let half = |value: f32| crate::vector::half_rounded(value.to_bits(), false);
    let [a, old, b] = LANE_FLOATS;
    let bound: Line = (
        "v_add_f16_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        &[0x640204fa, 0xff091100],
    );
    let fused: Line = (
        "v_fmac_f16_dpp v1, v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
        &[0x6c0204fa, 0xff011100],
    );
    let cases: [(Line, ByLane<Option<usize>>, Moved32); 4] = [
        (HALF_ADD_DPP, row_before, |a, b, old| {
            a.map_or(old, |a| a + b)
        }),
        (bound, row_before, |a, b, _| a.unwrap_or(0.0) + b),
        (fused, row_before, |a, b, old| {
            a.map_or(old, |a| a.mul_add(b, old))
        }),
        (
            HALF_ADD_DPP8,
            |lane| Some(lane ^ 7),
            |a, b, old| a.map_or(old, |a| a + b),
        ),
    ];
    for (line, from, gives) in cases {
        let mut wave = lane_floats(Some(half));
        run(&mut wave, &[line, ENDPGM]).unwrap();
        // The high word is kept, as without DPP.
        expect(&wave, 1, |lane| {
            HALF_ABOVE | half(gives(from(lane).map(a), b(lane), old(lane)))
        });
    }
}

#[test]
fn a_float_opcode_with_dpp_refuses_only_for_the_lanes_it_computes() {
    let run_with = |line: Line, nan_in: usize, off: u64| {
        let single = line.0.contains("f32");
        let mut wave = lane_floats(match single {
            true => None,
            false => Some(|value| crate::vector::half_rounded(value.to_bits(), false)),
        });
        let nan = if single { 0x7fc0_0000 } else { 0x7e00 };
        wave.exec &= !off;
        wave.set_vgpr(0, nan_in, nan);
        let ran = run(&mut wave, &[line, ENDPGM]);
        ran.err().map(|e| refusal(Err(e)))
    };
    let nan = Some(crate::float::NAN);
    let inactive = Some(crate::lanes::DPP8_INACTIVE_SOURCE);
    let [(shifted, ..), .., (reversed, ..), _] = FLOAT_DPP;
    for line in [shifted, HALF_ADD_DPP] {
        // Lane 15 is its row's last: no lane reads it.
        assert_eq!(run_with(line, 15, 0), None, "{}", line.0);
        assert_eq!(run_with(line, 14, 0), nan, "{}", line.0);
        // Nor does one that DPP disables, its source being off.
        assert_eq!(run_with(line, 14, 1 << 14), None, "{}", line.0);
    }
    // The first lane that stops says why: lane 2 reads lane 5, and lane 1
    // lane 6.
    for line in [reversed, HALF_ADD_DPP8] {
        assert_eq!(run_with(line, 6, 1 << 5), nan, "{}", line.0);
        assert_eq!(run_with(line, 5, 1 << 6), inactive, "{}", line.0);
    }
}

// --- Row permutes ----------------------------------------------------------

const PERMLANE: Line = ("v_permlane16_b32 v1, v0, s0, s1", &[0xd7770001, 0x00040100]);
const PERMLANE_BOUND: Line = (
    "v_permlane16_b32 v1, v0, s0, s1 op_sel:[0,1]",
    &[0xd7771001, 0x00040100],
);
const PERMLANE_FI: Line = (
    "v_permlane16_b32 v1, v0, s0, s1 op_sel:[1,0]",
    &[0xd7770801, 0x00040100],
);
/// As [`PERMLANE_FI`] with op_sel bit 3, which llvm-mc does not print for
/// it, as an older compiler wrote it (§12.4 step 132).
const PERMLANE_BIT_3: Line = (
    "v_permlane16_b32 v1, v0, s0, s1 op_sel:[1,0]",
    &[0xd7774801, 0x00040100],
);
const PERMLANEX: Line = (
    "v_permlanex16_b32 v1, v0, s0, s1",
    &[0xd7780001, 0x00040100],
);
/// Selects that reverse each row: lane `i` reads lane `15 - i`.
const REVERSE_SELECTS: [u32; 2] = [0x89ab_cdef, 0x0123_4567];
/// Selects where lane `i` reads lane `i`.
const IDENTITY_SELECTS: [u32; 2] = [0x7654_3210, 0xfedc_ba98];

#[test]
fn permlane16_gathers_within_rows_and_permlanex16_from_the_halfs_other_row() {
    let mut wave = source_wave();
    wave.sgprs[..2].copy_from_slice(&REVERSE_SELECTS);
    run(&mut wave, &[PERMLANE, ENDPGM]).unwrap();
    expect(&wave, 1, |l| SOURCE + (l - l % 16 + 15 - l % 16) as u32);

    let mut wave = source_wave();
    wave.sgprs[..2].copy_from_slice(&IDENTITY_SELECTS);
    run(&mut wave, &[PERMLANEX, ENDPGM]).unwrap();
    expect(&wave, 1, |l| SOURCE + (l ^ 16) as u32);
}

#[test]
fn permlane16_inactive_sources_follow_its_op_sel_bits() {
    // Lanes 15 and 47 are off: lanes 0 and 32 read them.
    let exec = ALL_LANES & !(1 << 15 | 1 << 47);
    let cases = [
        (PERMLANE, [UNTOUCHED, UNTOUCHED]),
        (PERMLANE_BOUND, [0, 0]),
        (PERMLANE_FI, [SOURCE + 15, SOURCE + 47]),
        (PERMLANE_BIT_3, [SOURCE + 15, SOURCE + 47]),
    ];
    for (line, [lane_0, lane_32]) in cases {
        let mut wave = source_wave();
        wave.exec = exec;
        wave.sgprs[..2].copy_from_slice(&REVERSE_SELECTS);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        expect(&wave, 1, |l| match l {
            0 => lane_0,
            32 => lane_32,
            15 | 47 => UNTOUCHED,
            _ => SOURCE + (l - l % 16 + 15 - l % 16) as u32,
        });
    }
}

/// What this proves (§12.4 step 132): op_sel bit 3 beside bit 0 does nothing,
/// in either opcode, with the bound control or without, in waves of both
/// sizes.
#[test]
fn a_row_permute_leaves_the_same_with_op_sel_bit_3_as_without() {
    let bit_3 = 1 << 14;
    for word in [0xd777_0801, 0xd777_1801, 0xd778_0801, 0xd778_1801] {
        for size in [Wave::Wave64, Wave::Wave32] {
            let left = |word: u32| {
                let mut wave = source_wave();
                (wave.wave, wave.launched) = (size, size.lanes());
                // Lane 15 is off: lanes 0 and 16 read it, in a row permute
                // and across the half.
                wave.exec = ALL_LANES >> (LANES - size.lanes()) & !(1 << 15);
                wave.sgprs[..2].copy_from_slice(&REVERSE_SELECTS);
                let program = [word, 0x0004_0100, ENDPGM.1[0]];
                wave.run(&program, STEP_LIMIT).unwrap();
                (0..size.lanes()).map(|lane| wave.vgpr(1, lane)).collect()
            };
            let [with, without]: [Vec<u32>; 2] = [word | bit_3, word].map(left);
            assert_eq!(with, without, "{word:#x}, {size:?}");
            assert!(with.contains(&(SOURCE + 15)), "the lane that is off");
        }
    }
}

// --- LDS lane moves --------------------------------------------------------

const SWIZZLE_SWAP_16: Line = (
    "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,16)",
    &[0xd8d4401f, 0x01000000],
);
const SWIZZLE_QUAD: Line = (
    "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
    &[0xd8d480b1, 0x01000000],
);
const SWIZZLE_BROADCAST: Line = (
    "ds_swizzle_b32 v1, v0 offset:swizzle(BROADCAST,32,5)",
    &[0xd8d400a0, 0x01000000],
);
const SWIZZLE_NO_FORM: Line = (
    "ds_swizzle_b32 v1, v0 offset:33024",
    &[0xd8d48100, 0x01000000],
);

#[test]
fn swizzles_stay_in_their_half_and_read_zero_from_inactive_lanes() {
    let cases: [(Line, ByLane<usize>); 3] = [
        (SWIZZLE_SWAP_16, |l| l ^ 16),
        (SWIZZLE_QUAD, |l| l ^ 1),
        (SWIZZLE_BROADCAST, |l| l - l % 32 + 5),
    ];
    for (line, source) in cases {
        let mut wave = source_wave();
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let got: Vec<u32> = (0..LANES).map(|l| wave.vgpr(1, l)).collect();
        let want: Vec<u32> = (0..LANES).map(|l| SOURCE + source(l) as u32).collect();
        assert_eq!(got, want, "{}", line.0);
    }

    let mut wave = source_wave();
    wave.exec = ALL_LANES & !(1 << 16);
    run(&mut wave, &[SWIZZLE_SWAP_16, ENDPGM]).unwrap();
    expect(&wave, 1, |l| match l {
        0 => 0,
        16 => UNTOUCHED,
        _ => SOURCE + (l ^ 16) as u32,
    });

    let mut wave = source_wave();
    assert!(matches!(
        refusal(run(&mut wave, &[SWIZZLE_NO_FORM, ENDPGM])),
        Refusal::Unestablished(_)
    ));
}

const BPERMUTE: Line = ("ds_bpermute_b32 v1, v2, v0", &[0xdacc0000, 0x01000002]);
const BPERMUTE_OFFSET_4: Line = (
    "ds_bpermute_b32 v1, v2, v0 offset:4",
    &[0xdacc0004, 0x01000002],
);
const PERMUTE: Line = ("ds_permute_b32 v1, v2, v0", &[0xdac80000, 0x01000002]);

#[test]
fn bpermute_reads_the_addressed_lane_of_its_half() {
    let mut wave = source_wave();
    // Lane 1 is off, so lane 0 reads 0 from it.
    wave.exec = ALL_LANES & !(1 << 1);
    // Addresses past 64 lanes wrap.
    fill(&mut wave, 2, |l| ((l ^ 1) + LANES) as u32 * 4);
    run(&mut wave, &[BPERMUTE, ENDPGM]).unwrap();
    expect(&wave, 1, |l| match l {
        0 => 0,
        1 => UNTOUCHED,
        _ => SOURCE + (l ^ 1) as u32,
    });

    let mut wave = source_wave();
    fill(&mut wave, 2, |l| ((l ^ 1) as u32 * 4).wrapping_sub(4));
    run(&mut wave, &[BPERMUTE_OFFSET_4, ENDPGM]).unwrap();
    expect(&wave, 1, |l| SOURCE + (l ^ 1) as u32);
}

#[test]
fn permutes_naming_the_other_half_are_refused_and_write_nothing() {
    for line in [BPERMUTE, PERMUTE] {
        let mut wave = source_wave();
        fill(&mut wave, 2, |l| (l as u32 ^ 32) * 4);
        assert!(matches!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            Refusal::Unestablished(_)
        ));
        expect(&wave, 1, |_| UNTOUCHED);
    }
}

#[test]
fn permute_sends_to_the_addressed_lane_and_the_highest_sender_wins() {
    let mut wave = source_wave();
    wave.exec = ALL_LANES & !(1 << 31);
    // Every lane sends to its half's first lane (lane 32 as 96, wrapping).
    fill(&mut wave, 2, |l| if l < 32 { 0 } else { (32 + 64) * 4 });
    run(&mut wave, &[PERMUTE, ENDPGM]).unwrap();
    expect(&wave, 1, |l| match l {
        0 => SOURCE + 30,
        32 => SOURCE + 63,
        31 => UNTOUCHED,
        _ => 0,
    });
}

// --- Scalar ----------------------------------------------------------------

const BCNT1_EXEC: Line = ("s_bcnt1_i32_b64 s0, exec", &[0xbe80107e]);
const FF1_EXEC: Line = ("s_ff1_i32_b64 s1, exec", &[0xbe81147e]);
const FLBIT_EXEC: Line = ("s_flbit_i32_b64 s2, exec", &[0xbe82167e]);
const WQM_EXEC: Line = ("s_wqm_b64 s[4:5], exec", &[0xbe840a7e]);
const QUADMASK_EXEC: Line = ("s_quadmask_b64 s[6:7], exec", &[0xbe862d7e]);
const BITSET1_40: Line = ("s_bitset1_b64 s[8:9], 40", &[0xbe881ea8]);
const BITCMP1_40: Line = ("s_bitcmp1_b64 s[8:9], 40", &[0xbf0fa808]);
const FF1_ZERO: Line = ("s_ff1_i32_b64 s10, 0", &[0xbe8a1480]);

#[test]
fn scalar_lane_mask_operations_see_all_64_lanes() {
    let mut wave = Wave64::new();
    wave.exec = 1 << 4 | 1 << 40;
    let lines = [
        BCNT1_EXEC,
        FF1_EXEC,
        FLBIT_EXEC,
        WQM_EXEC,
        QUADMASK_EXEC,
        BITSET1_40,
        BITCMP1_40,
        FF1_ZERO,
        ENDPGM,
    ];
    run(&mut wave, &lines).unwrap();
    assert_eq!(wave.sgprs[0], 2);
    assert_eq!(wave.sgprs[1], 4);
    assert_eq!(wave.sgprs[2], 63 - 40);
    assert_eq!(pair(&wave, 4), 0xf << 40 | 0xf << 4);
    assert_eq!(pair(&wave, 6), 1 << 10 | 1 << 1);
    assert_eq!(pair(&wave, 8), 1 << 40);
    assert!(wave.scc, "bit 40 is set");
    assert_eq!(wave.sgprs[10], u32::MAX, "no bit found is -1");
}

const ADD_U32: Line = ("s_add_u32 s0, s0, s2", &[0x80000200]);
const ADDC_U32: Line = ("s_addc_u32 s1, s1, s3", &[0x82010301]);
const SUB_I32: Line = ("s_sub_i32 s4, s4, 1", &[0x81848104]);
const CSELECT_B64: Line = ("s_cselect_b64 s[6:7], -1, 0", &[0x858680c1]);
const LSHL_B64: Line = ("s_lshl_b64 s[8:9], 1, s10", &[0x8f880a81]);
const ASHR_I32: Line = ("s_ashr_i32 s11, s11, 36", &[0x910ba40b]);
const CMP_LT_I32: Line = ("s_cmp_lt_i32 s12, 0", &[0xbf04800c]);
const CMP_LT_U32: Line = ("s_cmp_lt_u32 s12, 0", &[0xbf0a800c]);
const MOVK: Line = ("s_movk_i32 s13, 0x8000", &[0xb00d8000]);
const CMOV_9: Line = ("s_cmov_b32 s14, 9", &[0xbe8e0589]);

#[test]
fn scalar_arithmetic_sets_scc_as_each_opcode_defines() {
    let mut wave = Wave64::new();
    set_pair(&mut wave, 0, 0x0000_0001_ffff_fff0);
    set_pair(&mut wave, 2, 0x0000_0002_0000_0020);
    wave.sgprs[4] = i32::MIN as u32;
    wave.sgprs[10] = 64 + 3;
    wave.sgprs[11] = 0x8000_0000;
    wave.sgprs[12] = u32::MAX;
    let lines = [
        ADD_U32,
        ADDC_U32,
        SUB_I32,
        CSELECT_B64,
        LSHL_B64,
        ASHR_I32,
        CMP_LT_I32,
        MOVK,
        CMOV_9,
        ENDPGM,
    ];
    run(&mut wave, &lines).unwrap();
    assert_eq!(pair(&wave, 0), 0x0000_0004_0000_0010, "a 64-bit add");
    assert_eq!(wave.sgprs[4], i32::MAX as u32, "wraps");
    assert_eq!(pair(&wave, 6), u64::MAX, "the overflow set SCC");
    assert_eq!(pair(&wave, 8), 1 << 3, "the shift is modulo 64");
    assert_eq!(wave.sgprs[11], 0xf800_0000, "the shift is modulo 32");
    assert_eq!(wave.sgprs[13], 0xffff_8000, "sign-extended");
    assert_eq!(wave.sgprs[14], 9, "-1 < 0 signed");

    wave.sgprs[14] = UNTOUCHED;
    run(&mut wave, &[CMP_LT_U32, CMOV_9, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[14], UNTOUCHED, "nothing is below 0 unsigned");
}

/// The scalar sources: s0..s3.
/// Shift amounts and bit numbers: s1 is 20 in 32 bits and 52 in 64, s2 is
/// 7 in 32 bits and 39 in 64.
const SCALAR_INPUTS: [u32; 4] = [0x8000_0f20, 0x0000_0034, 0x0000_0067, 0xffff_0000];

/// A scalar opcode with s[4:5] (which start untouched) and SCC after it,
/// for SCC clear then set before it.
type ScalarCase = (Line, [(u64, bool); 2]);

/// The results the ISA gives for [`SCALAR_INPUTS`], worked out apart from
/// the interpreter.
const SCALAR_CASES: &[ScalarCase] = &[
    (
        ("s_abs_i32 s4, s0", &[0xbe843400]),
        [(0xdeadbeef_7ffff0e0, true), (0xdeadbeef_7ffff0e0, true)],
    ),
    (
        ("s_abs_i32 s4, s1", &[0xbe843401]),
        [(0xdeadbeef_00000034, true), (0xdeadbeef_00000034, true)],
    ),
    (
        ("s_abs_i32 s4, 0", &[0xbe843480]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, false)],
    ),
    // The one value without a positive twin stays as it is.
    (
        ("s_abs_i32 s4, 0x80000000", &[0xbe8434ff, 0x80000000]),
        [(0xdeadbeef_80000000, true), (0xdeadbeef_80000000, true)],
    ),
    (
        ("s_bfm_b32 s4, s1, s2", &[0x92040201]),
        [(0xdeadbeef_07ffff80, false), (0xdeadbeef_07ffff80, true)],
    ),
    (
        ("s_bfm_b32 s4, 5, 31", &[0x92049f85]),
        [(0xdeadbeef_80000000, false), (0xdeadbeef_80000000, true)],
    ),
    (
        ("s_mov_b32 s4, s0", &[0xbe840300]),
        [(0xdeadbeef_80000f20, false), (0xdeadbeef_80000f20, true)],
    ),
    (
        ("s_mov_b64 s[4:5], s[0:1]", &[0xbe840400]),
        [(0x00000034_80000f20, false), (0x00000034_80000f20, true)],
    ),
    (
        ("s_not_b32 s4, s0", &[0xbe840700]),
        [(0xdeadbeef_7ffff0df, true), (0xdeadbeef_7ffff0df, true)],
    ),
    (
        ("s_not_b64 s[4:5], s[0:1]", &[0xbe840800]),
        [(0xffffffcb_7ffff0df, true), (0xffffffcb_7ffff0df, true)],
    ),
    (
        ("s_bcnt0_i32_b32 s4, s0", &[0xbe840d00]),
        [(0xdeadbeef_0000001a, true), (0xdeadbeef_0000001a, true)],
    ),
    (
        ("s_bcnt0_i32_b64 s4, s[0:1]", &[0xbe840e00]),
        [(0xdeadbeef_00000037, true), (0xdeadbeef_00000037, true)],
    ),
    (
        ("s_bcnt1_i32_b32 s4, s0", &[0xbe840f00]),
        [(0xdeadbeef_00000006, true), (0xdeadbeef_00000006, true)],
    ),
    (
        ("s_bcnt1_i32_b64 s4, s[0:1]", &[0xbe841000]),
        [(0xdeadbeef_00000009, true), (0xdeadbeef_00000009, true)],
    ),
    (
        ("s_ff0_i32_b32 s4, s0", &[0xbe841100]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, true)],
    ),
    (
        ("s_ff0_i32_b64 s4, s[2:3]", &[0xbe841202]),
        [(0xdeadbeef_00000003, false), (0xdeadbeef_00000003, true)],
    ),
    (
        ("s_ff1_i32_b32 s4, s0", &[0xbe841300]),
        [(0xdeadbeef_00000005, false), (0xdeadbeef_00000005, true)],
    ),
    (
        ("s_ff1_i32_b64 s4, s[2:3]", &[0xbe841402]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, true)],
    ),
    (
        ("s_flbit_i32_b32 s4, s1", &[0xbe841501]),
        [(0xdeadbeef_0000001a, false), (0xdeadbeef_0000001a, true)],
    ),
    (
        ("s_flbit_i32_b64 s4, s[0:1]", &[0xbe841600]),
        [(0xdeadbeef_0000001a, false), (0xdeadbeef_0000001a, true)],
    ),
    (
        ("s_wqm_b32 s4, s0", &[0xbe840900]),
        [(0xdeadbeef_f0000ff0, true), (0xdeadbeef_f0000ff0, true)],
    ),
    (
        ("s_wqm_b64 s[4:5], s[0:1]", &[0xbe840a00]),
        [(0x000000ff_f0000ff0, true), (0x000000ff_f0000ff0, true)],
    ),
    (
        ("s_quadmask_b32 s4, s0", &[0xbe842c00]),
        [(0xdeadbeef_00000086, true), (0xdeadbeef_00000086, true)],
    ),
    (
        ("s_quadmask_b64 s[4:5], s[2:3]", &[0xbe842d02]),
        [(0x00000000_0000f003, true), (0x00000000_0000f003, true)],
    ),
    (
        ("s_add_u32 s4, s0, s3", &[0x80040300]),
        [(0xdeadbeef_7fff0f20, true), (0xdeadbeef_7fff0f20, true)],
    ),
    (
        ("s_sub_u32 s4, s0, s3", &[0x80840300]),
        [(0xdeadbeef_80010f20, true), (0xdeadbeef_80010f20, true)],
    ),
    (
        ("s_addc_u32 s4, s0, s3", &[0x82040300]),
        [(0xdeadbeef_7fff0f20, true), (0xdeadbeef_7fff0f21, true)],
    ),
    (
        ("s_subb_u32 s4, s1, s0", &[0x82840001]),
        [(0xdeadbeef_7ffff114, true), (0xdeadbeef_7ffff113, true)],
    ),
    (
        ("s_add_i32 s4, s0, s3", &[0x81040300]),
        [(0xdeadbeef_7fff0f20, true), (0xdeadbeef_7fff0f20, true)],
    ),
    (
        ("s_sub_i32 s4, s1, s0", &[0x81840001]),
        [(0xdeadbeef_7ffff114, false), (0xdeadbeef_7ffff114, false)],
    ),
    (
        ("s_mul_i32 s4, s0, s3", &[0x93040300]),
        [(0xdeadbeef_f0e00000, false), (0xdeadbeef_f0e00000, true)],
    ),
    (
        ("s_and_b32 s4, s0, s3", &[0x87040300]),
        [(0xdeadbeef_80000000, true), (0xdeadbeef_80000000, true)],
    ),
    (
        ("s_and_b64 s[4:5], s[0:1], s[2:3]", &[0x87840200]),
        [(0x00000000_00000020, true), (0x00000000_00000020, true)],
    ),
    (
        ("s_or_b32 s4, s0, s3", &[0x88040300]),
        [(0xdeadbeef_ffff0f20, true), (0xdeadbeef_ffff0f20, true)],
    ),
    (
        ("s_or_b64 s[4:5], s[0:1], s[2:3]", &[0x88840200]),
        [(0xffff0034_80000f67, true), (0xffff0034_80000f67, true)],
    ),
    (
        ("s_xor_b32 s4, s0, s3", &[0x89040300]),
        [(0xdeadbeef_7fff0f20, true), (0xdeadbeef_7fff0f20, true)],
    ),
    (
        ("s_xor_b64 s[4:5], s[0:1], s[2:3]", &[0x89840200]),
        [(0xffff0034_80000f47, true), (0xffff0034_80000f47, true)],
    ),
    (
        ("s_andn2_b32 s4, s0, s3", &[0x8a040300]),
        [(0xdeadbeef_00000f20, true), (0xdeadbeef_00000f20, true)],
    ),
    (
        ("s_andn2_b64 s[4:5], s[0:1], s[2:3]", &[0x8a840200]),
        [(0x00000034_80000f00, true), (0x00000034_80000f00, true)],
    ),
    (
        ("s_orn2_b32 s4, s0, s3", &[0x8b040300]),
        [(0xdeadbeef_8000ffff, true), (0xdeadbeef_8000ffff, true)],
    ),
    (
        ("s_orn2_b64 s[4:5], s[0:1], s[2:3]", &[0x8b840200]),
        [(0x0000ffff_ffffffb8, true), (0x0000ffff_ffffffb8, true)],
    ),
    (
        ("s_nand_b32 s4, s0, s3", &[0x8c040300]),
        [(0xdeadbeef_7fffffff, true), (0xdeadbeef_7fffffff, true)],
    ),
    (
        ("s_nand_b64 s[4:5], s[0:1], s[2:3]", &[0x8c840200]),
        [(0xffffffff_ffffffdf, true), (0xffffffff_ffffffdf, true)],
    ),
    (
        ("s_nor_b32 s4, s0, s3", &[0x8d040300]),
        [(0xdeadbeef_0000f0df, true), (0xdeadbeef_0000f0df, true)],
    ),
    (
        ("s_nor_b64 s[4:5], s[0:1], s[2:3]", &[0x8d840200]),
        [(0x0000ffcb_7ffff098, true), (0x0000ffcb_7ffff098, true)],
    ),
    (
        ("s_xnor_b32 s4, s0, s3", &[0x8e040300]),
        [(0xdeadbeef_8000f0df, true), (0xdeadbeef_8000f0df, true)],
    ),
    (
        ("s_xnor_b64 s[4:5], s[0:1], s[2:3]", &[0x8e840200]),
        [(0x0000ffcb_7ffff0b8, true), (0x0000ffcb_7ffff0b8, true)],
    ),
    (
        ("s_lshl_b32 s4, s0, s1", &[0x8f040100]),
        [(0xdeadbeef_f2000000, true), (0xdeadbeef_f2000000, true)],
    ),
    (
        ("s_lshl_b64 s[4:5], s[0:1], s2", &[0x8f840200]),
        [(0x00079000_00000000, true), (0x00079000_00000000, true)],
    ),
    (
        ("s_lshr_b32 s4, s0, s1", &[0x90040100]),
        [(0xdeadbeef_00000800, true), (0xdeadbeef_00000800, true)],
    ),
    (
        ("s_lshr_b64 s[4:5], s[0:1], s2", &[0x90840200]),
        [(0x00000000_00000000, false), (0x00000000_00000000, false)],
    ),
    (
        ("s_ashr_i32 s4, s0, s1", &[0x91040100]),
        [(0xdeadbeef_fffff800, true), (0xdeadbeef_fffff800, true)],
    ),
    (
        ("s_ashr_i64 s[4:5], s[2:3], s2", &[0x91840202]),
        [(0xffffffff_fffffe00, true), (0xffffffff_fffffe00, true)],
    ),
    (
        ("s_cselect_b32 s4, s0, s3", &[0x85040300]),
        [(0xdeadbeef_ffff0000, false), (0xdeadbeef_80000f20, true)],
    ),
    (
        ("s_cselect_b64 s[4:5], s[0:1], s[2:3]", &[0x85840200]),
        [(0xffff0000_00000067, false), (0x00000034_80000f20, true)],
    ),
    (
        ("s_cmp_eq_i32 s0, s1", &[0xbf000100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_lg_i32 s0, s1", &[0xbf010100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_gt_i32 s0, s1", &[0xbf020100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_ge_i32 s0, s1", &[0xbf030100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_lt_i32 s0, s1", &[0xbf040100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_le_i32 s0, s1", &[0xbf050100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_eq_u32 s0, s1", &[0xbf060100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_lg_u32 s0, s1", &[0xbf070100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_gt_u32 s0, s1", &[0xbf080100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_ge_u32 s0, s1", &[0xbf090100]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmp_lt_u32 s0, s1", &[0xbf0a0100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_le_u32 s0, s1", &[0xbf0b0100]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_eq_u64 s[0:1], s[2:3]", &[0xbf120200]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_cmp_lg_u64 s[0:1], s[2:3]", &[0xbf130200]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_bitcmp0_b32 s3, s1", &[0xbf0c0103]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_bitcmp1_b32 s3, s1", &[0xbf0d0103]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_bitcmp0_b64 s[2:3], s1", &[0xbf0e0102]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_deadbeef, false)],
    ),
    (
        ("s_bitcmp1_b64 s[2:3], s1", &[0xbf0f0102]),
        [(0xdeadbeef_deadbeef, true), (0xdeadbeef_deadbeef, true)],
    ),
    (
        ("s_cmov_b64 s[4:5], s[2:3]", &[0xbe840602]),
        [(0xdeadbeef_deadbeef, false), (0xffff0000_00000067, true)],
    ),
    (
        ("s_bitset0_b32 s4, s2", &[0xbe841b02]),
        [(0xdeadbeef_deadbe6f, false), (0xdeadbeef_deadbe6f, true)],
    ),
    (
        ("s_bitset1_b32 s4, s1", &[0xbe841d01]),
        [(0xdeadbeef_debdbeef, false), (0xdeadbeef_debdbeef, true)],
    ),
    (
        ("s_bitset0_b64 s[4:5], s2", &[0xbe841c02]),
        [(0xdeadbe6f_deadbeef, false), (0xdeadbe6f_deadbeef, true)],
    ),
    (
        ("s_movk_i32 s4, 0x7fff", &[0xb0047fff]),
        [(0xdeadbeef_00007fff, false), (0xdeadbeef_00007fff, true)],
    ),
    (
        ("s_add_u32 s4, 0x7fffffff, 1", &[0x800481ff, 0x7fffffff]),
        [(0xdeadbeef_80000000, false), (0xdeadbeef_80000000, false)],
    ),
    (
        ("s_add_i32 s4, s3, -1", &[0x8104c103]),
        [(0xdeadbeef_fffeffff, false), (0xdeadbeef_fffeffff, false)],
    ),
    (
        ("s_not_b32 s4, -1", &[0xbe8407c1]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, false)],
    ),
    (
        ("s_ff0_i32_b32 s4, -1", &[0xbe8411c1]),
        [(0xdeadbeef_ffffffff, false), (0xdeadbeef_ffffffff, true)],
    ),
    (
        ("s_flbit_i32_b32 s4, 0", &[0xbe841580]),
        [(0xdeadbeef_ffffffff, false), (0xdeadbeef_ffffffff, true)],
    ),
    // 0xdeadbeef times -0x8000; SCC is left alone.
    (
        ("s_mulk_i32 s4, 0x8000", &[0xb8048000]),
        [(0xdeadbeef_20888000, false), (0xdeadbeef_20888000, true)],
    ),
    // Four bits of s0 from bit 8, and s1's field: no bits from bit 20.
    (
        ("s_bfe_u32 s4, s0, 0x40008", &[0x9384ff00, 0x00040008]),
        [(0xdeadbeef_0000000f, true), (0xdeadbeef_0000000f, true)],
    ),
    (
        ("s_bfe_u32 s4, s0, s1", &[0x93840100]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, false)],
    ),
    // The scalar batch: s0 reversed, the high dwords of s0 times s3
    // unsigned and signed, and SCC set when source 0 is the minimum or
    // maximum chosen, clear when the two are equal.
    (
        ("s_brev_b32 s4, s0", &[0xbe840b00]),
        [(0xdeadbeef_04f00001, false), (0xdeadbeef_04f00001, true)],
    ),
    (
        ("s_mul_hi_u32 s4, s0, s3", &[0x9a840300]),
        [(0xdeadbeef_7fff8f1f, false), (0xdeadbeef_7fff8f1f, true)],
    ),
    (
        ("s_mul_hi_i32 s4, s0, s3", &[0x9b040300]),
        [(0xdeadbeef_00007fff, false), (0xdeadbeef_00007fff, true)],
    ),
    (
        ("s_min_u32 s4, s0, s1", &[0x83840100]),
        [(0xdeadbeef_00000034, false), (0xdeadbeef_00000034, false)],
    ),
    (
        ("s_max_u32 s4, s0, s1", &[0x84840100]),
        [(0xdeadbeef_80000f20, true), (0xdeadbeef_80000f20, true)],
    ),
    (
        ("s_min_i32 s4, s0, s1", &[0x83040100]),
        [(0xdeadbeef_80000f20, true), (0xdeadbeef_80000f20, true)],
    ),
    (
        ("s_max_i32 s4, s0, s1", &[0x84040100]),
        [(0xdeadbeef_00000034, false), (0xdeadbeef_00000034, false)],
    ),
    (
        ("s_min_u32 s4, s1, s1", &[0x83840101]),
        [(0xdeadbeef_00000034, false), (0xdeadbeef_00000034, false)],
    ),
    (
        ("s_max_i32 s4, s2, s2", &[0x84040202]),
        [(0xdeadbeef_00000067, true), (0xdeadbeef_00000067, true)],
    ),
    // 0xdeadbeef less 0x8000, no signed overflow.
    (
        ("s_addk_i32 s4, 0x8000", &[0xb7848000]),
        [(0xdeadbeef_dead3eef, false), (0xdeadbeef_dead3eef, false)],
    ),
    // Four bits of s0 from bit 8, all set, so -1; and s1's field, which
    // is 0 bits wide.
    (
        ("s_bfe_i32 s4, s0, 0x40008", &[0x9404ff00, 0x00040008]),
        [(0xdeadbeef_ffffffff, true), (0xdeadbeef_ffffffff, true)],
    ),
    (
        ("s_bfe_i32 s4, s0, s1", &[0x94040100]),
        [(0xdeadbeef_00000000, false), (0xdeadbeef_00000000, false)],
    ),
    (
        ("s_cmov_b32 s4, s1", &[0xbe840501]),
        [(0xdeadbeef_deadbeef, false), (0xdeadbeef_00000034, true)],
    ),
    (
        ("s_bitset1_b64 s[4:5], s1", &[0xbe841e01]),
        [(0xdebdbeef_deadbeef, false), (0xdebdbeef_deadbeef, true)],
    ),
];

#[test]
fn every_scalar_opcode_gives_the_isa_result_and_scc() {
    for (line, results) in SCALAR_CASES {
        for (scc, want) in [false, true].into_iter().zip(results) {
            let mut wave = Wave64::new();
            wave.sgprs[..SCALAR_INPUTS.len()].copy_from_slice(&SCALAR_INPUTS);
            set_pair(&mut wave, 4, UNTOUCHED_PAIR);
            wave.scc = scc;
            run(&mut wave, &[*line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
            assert_eq!(
                (pair(&wave, 4), wave.scc),
                *want,
                "{} with SCC {scc}",
                line.0
            );
            assert_eq!(
                wave.sgprs[..SCALAR_INPUTS.len()],
                SCALAR_INPUTS,
                "{}",
                line.0
            );
        }
    }
}

/// A float of a whole number 0..=255, made from its bits apart from the
/// interpreter: the exponent of its highest set bit, and the bits below it
/// as the fraction's highest.
fn float_of_byte(byte: u32) -> u32 {
    const FRACTION_BITS: u32 = 23;
    const BIAS: u32 = 127;
    if byte == 0 {
        return 0;
    }
    let highest = byte.ilog2();
    (BIAS + highest) << FRACTION_BITS
        | (byte << (FRACTION_BITS - highest)) & ((1 << FRACTION_BITS) - 1)
}

#[test]
fn every_byte_of_every_place_converts_to_its_float_whatever_is_around_it() {
    let lines: [Line; 4] = [
        ("v_cvt_f32_ubyte0_e32 v1, v0", &[0x7e022300]),
        ("v_cvt_f32_ubyte1_e32 v1, v0", &[0x7e022500]),
        ("v_cvt_f32_ubyte2_e32 v1, v0", &[0x7e022700]),
        ("v_cvt_f32_ubyte3_e32 v1, v0", &[0x7e022900]),
    ];
    assert_eq!(
        [1, 2, 255].map(float_of_byte),
        [F1, 0x4000_0000, 0x437f_0000]
    );
    for (place, line) in lines.into_iter().enumerate() {
        let shift = place as u32 * u8::BITS;
        for first in (0..=u8::MAX as usize).step_by(LANES) {
            let byte = |l: usize| (first + l) as u32;
            // The other three bytes hold bits that change with the lane.
            let around = |l: usize| 0xa5c3_96e1u32.rotate_left(l as u32) & !(0xff << shift);
            let mut wave = source_wave();
            fill(&mut wave, 0, |l| around(l) | byte(l) << shift);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            expect(&wave, 1, |l| float_of_byte(byte(l)));
        }
    }
}

const LSHL_ADD: Line = ("v_lshl_add_u32 v1, v0, v2, v0", &[0xd7460001, 0x04020500]);
const LSHLREV: Line = ("v_lshlrev_b32_e32 v1, v2, v0", &[0x34020102]);

#[test]
fn a_shift_count_is_its_low_five_bits_from_0_to_63_and_past() {
    const SHIFTED: u32 = 3;
    // Lane `l` shifts by `l`; the odd lanes have every higher bit set too.
    let count = |l: usize| l as u32 | if l % 2 == 1 { !0x3f } else { 0 };
    let moved = |l: usize| ((u64::from(SHIFTED) << (l % 32)) & u64::from(u32::MAX)) as u32;
    for (line, plus) in [(LSHL_ADD, SHIFTED), (LSHLREV, 0)] {
        let mut wave = source_wave();
        fill(&mut wave, 0, |_| SHIFTED);
        fill(&mut wave, 2, count);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        expect(&wave, 1, |l| moved(l).wrapping_add(plus));
    }
}

/// Source 0 (v0), source 1 (v2), source 2 (v3) and the result the ISA
/// gives, worked out apart from the interpreter.
type EdgeCase = (u32, u32, u32, u32);

/// A packed pair of dwords for `v_perm_b32` whose odd bytes have both
/// signs: bytes 7 to 4 (source 0) and 3 to 0 (source 1).
const PERM_HIGH: u32 = 0x7f80_90c1;
const PERM_LOW: u32 = 0x8001_7fa2;
/// What a bit search gives when it finds none.
const NONE_FOUND: u32 = crate::scalar::NOT_FOUND as u32;

/// The integer opcodes of the first instruction batch at their edges: widths and offsets of 0, 31 and
/// past bit 4, fields past bit 31, the bits above a 24-bit source, every
/// kind of `v_perm_b32` selector, and the bit searches of 0 and of all ones.
const INTEGER_EDGES: &[(Line, &[EdgeCase])] = &[
    (
        ("v_alignbyte_b32 v1, v0, v2, 0", &[0xd54f0001, 0x02020500]),
        &[(0x1234_5678, 0x9abc_def0, 0, 0x9abc_def0)],
    ),
    (
        ("v_alignbyte_b32 v1, v0, v2, 3", &[0xd54f0001, 0x020e0500]),
        &[
            (0x1234_5678, 0x9abc_def0, 0, 0x3456_789a),
            (0xffff_ffff, 0, 0, 0xffff_ff00),
        ],
    ),
    (
        ("v_add_nc_u16 v1, v0, v2", &[0xd7030001, 0x00020500]),
        &[
            (0xffff, 1, 0, 0xdead_0000),
            (0x1234_8000, 0xffff_7fff, 0, 0xdead_ffff),
        ],
    ),
    (
        ("v_alignbit_b32 v1, v0, v2, v3", &[0xd54e0001, 0x040e0500]),
        &[
            (0x1234_5678, 0x9abc_def0, 0, 0x9abc_def0),
            (0x1234_5678, 0x9abc_def0, 4, 0x89ab_cdef),
            (0x1234_5678, 0x9abc_def0, 0x0000_001f, 0x2468_acf1),
            (0x1234_5678, 0x9abc_def0, 0x0000_0024, 0x89ab_cdef),
            (0xffff_ffff, 0, 1, 0x8000_0000),
        ],
    ),
    (
        ("v_mul_i32_i24_e32 v1, v0, v2", &[0x12020500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 1),
            (0x0080_0000, 0x0080_0000, 0, 0),
            (0x0100_0002, 0x0300_fffd, 0, 0x0001_fffa),
            (0x007f_ffff, 0x00ff_ffff, 0, 0xff80_0001),
        ],
    ),
    (
        ("v_mul_hi_i32_i24_e32 v1, v0, v2", &[0x14020500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 0),
            (0x0080_0000, 0x0080_0000, 0, 0x0000_4000),
            (0x0080_0000, 0x007f_ffff, 0, 0xffff_c000),
            (0x0100_0002, 0xff00_0003, 0, 0),
            (0x00ff_ffff, 1, 0, 0xffff_ffff),
        ],
    ),
    (
        ("v_mul_hi_i32 v1, v0, v2", &[0xd56c0001, 0x00020500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 0),
            (0x8000_0000, 0x8000_0000, 0, 0x4000_0000),
            (0x8000_0000, 0x7fff_ffff, 0, 0xc000_0000),
            (0x7fff_ffff, 0x7fff_ffff, 0, 0x3fff_ffff),
            (0xffff_ffff, 1, 0, 0xffff_ffff),
        ],
    ),
    (
        ("v_bfm_b32 v1, v0, v2", &[0xd7630001, 0x00020500]),
        &[
            (0, 5, 0, 0),
            (8, 4, 0, 0x0000_0ff0),
            (0x0000_001f, 0, 0, 0x7fff_ffff),
            (0x0000_001f, 0x0000_001f, 0, 0x8000_0000),
            (0x0000_0020, 0, 0, 0),
            (0x0000_0028, 0x0000_0024, 0, 0x0000_0ff0),
        ],
    ),
    (
        ("v_lshrrev_b16 v1, v0, v2", &[0xd7070001, 0x00020500]),
        &[
            (0, 0x1234_f00f, 0, 0xdead_f00f),
            (4, 0x1234_f00f, 0, 0xdead_0f00),
            (0x0000_000f, 0x1234_f00f, 0, 0xdead_0001),
            (0x0000_0010, 0x1234_f00f, 0, 0xdead_f00f),
            (0x0001_0004, 0xffff_700f, 0, 0xdead_0700),
        ],
    ),
    (
        ("v_ashrrev_i16 v1, v0, v2", &[0xd7080001, 0x00020500]),
        &[
            (0, 0x1234_f00f, 0, 0xdead_f00f),
            (4, 0x1234_f00f, 0, 0xdead_ff00),
            (0x0000_000f, 0x1234_f00f, 0, 0xdead_ffff),
            (0x0000_0010, 0x1234_f00f, 0, 0xdead_f00f),
            (0x0001_0004, 0xffff_700f, 0, 0xdead_0700),
        ],
    ),
    (
        ("v_lshlrev_b16 v1, v0, v2", &[0xd7140001, 0x00020500]),
        &[
            (0, 0x1234_f00f, 0, 0xdead_f00f),
            (4, 0x1234_f00f, 0, 0xdead_00f0),
            (0x0000_000f, 0x1234_f00f, 0, 0xdead_8000),
            (0x0000_0010, 0x1234_f00f, 0, 0xdead_f00f),
            (0x0001_0004, 0xffff_700f, 0, 0xdead_00f0),
        ],
    ),
    (
        ("v_lshrrev_b16 v1, 4, v2", &[0xd7070001, 0x00020484]),
        &[(4, 0x1234_f00f, 0, 0xdead_0f00)],
    ),
    (
        ("v_bfe_u32 v1, v0, v2, v3", &[0xd5480001, 0x040e0500]),
        &[
            (0xffff_ffff, 0, 0, 0),
            (0xffff_ffff, 0, 31, 0x7fff_ffff),
            (0x1234_5678, 4, 8, 0x67),
            (0x1234_5678, 0x24, 0x28, 0x67),
            (0x8000_0000, 31, 1, 1),
            (0xf000_0000, 28, 8, 0xf),
            (0x1234_5678, 0, 32, 0),
        ],
    ),
    (
        ("v_bfe_i32 v1, v0, v2, v3", &[0xd5490001, 0x040e0500]),
        &[
            (0xffff_ffff, 0, 0, 0),
            (0x80, 0, 8, 0xffff_ff80),
            (0x7f, 0, 8, 0x7f),
            (0x8000_0000, 31, 1, 0xffff_ffff),
            (0xf000_0000, 28, 8, 0xffff_ffff),
            (0x7000_0000, 28, 8, 7),
            (0x1234_5f78, 4, 8, 0xffff_fff7),
            (0x1234_5f78, 0x24, 0x28, 0xffff_fff7),
        ],
    ),
    (
        ("v_mad_u32_u24 v1, v0, v2, v3", &[0xd5430001, 0x040e0500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 0xfe00_0001),
            (0x0100_0002, 0x0300_0003, 1, 7),
            (0x00ff_ffff, 2, 0xffff_ffff, 0x01ff_fffd),
            (0, 0xffff_ffff, 5, 5),
        ],
    ),
    (
        ("v_mul_u32_u24_e32 v1, v0, v2", &[0x16020500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 0xfe00_0001),
            (0x0100_0002, 0x0300_0003, 0, 6),
            (0x00ff_ffff, 2, 0, 0x01ff_fffe),
        ],
    ),
    (
        ("v_mad_i32_i24 v1, v0, v2, v3", &[0xd5420001, 0x040e0500]),
        &[
            (0xffff_ffff, 0xffff_ffff, 0, 1),
            (0x0080_0000, 2, 0, 0xff00_0000),
            (0x0100_0002, 0x0300_0003, 1, 7),
            (0x00ff_ffff, 5, 10, 5),
            (0x007f_ffff, 0x007f_ffff, 0, 0xff00_0001),
        ],
    ),
    (
        ("v_perm_b32 v1, v0, v2, v3", &[0xd7440001, 0x040e0500]),
        &[
            (PERM_HIGH, PERM_LOW, 0x0302_0100, PERM_LOW),
            (PERM_HIGH, PERM_LOW, 0x0706_0504, PERM_HIGH),
            (PERM_HIGH, PERM_LOW, 0x0b0a_0908, 0x00ff_ff00),
            (PERM_HIGH, PERM_LOW, 0x0c0d_0eff, 0x00ff_ffff),
            (PERM_HIGH, PERM_LOW, 0x0d0c_0c0d, 0xff00_00ff),
            (PERM_HIGH, PERM_LOW, 0x0007_0401, 0xa27f_c17f),
            (PERM_HIGH, PERM_LOW, 0x1080_0e05, 0xffff_ff90),
        ],
    ),
    (
        ("v_bfrev_b32_e64 v1, v0", &[0xd5b80001, 0x00000100]),
        &[
            (0, 0, 0, 0),
            (1, 0, 0, 0x8000_0000),
            (0x8000_0000, 0, 0, 1),
            (0xffff_ffff, 0, 0, 0xffff_ffff),
            (0x0001_0000, 0, 0, 0x0000_8000),
            (0x1234_5678, 0, 0, 0x1e6a_2c48),
        ],
    ),
    (
        ("v_ffbh_u32_e64 v1, v0", &[0xd5b90001, 0x00000100]),
        &[
            (0, 0, 0, NONE_FOUND),
            (1, 0, 0, 31),
            (0x8000_0000, 0, 0, 0),
            (0xffff_ffff, 0, 0, 0),
            (0x0001_0000, 0, 0, 15),
            (0x7fff_ffff, 0, 0, 1),
        ],
    ),
    (
        ("v_ffbl_b32_e64 v1, v0", &[0xd5ba0001, 0x00000100]),
        &[
            (0, 0, 0, NONE_FOUND),
            (1, 0, 0, 0),
            (0x8000_0000, 0, 0, 31),
            (0xffff_ffff, 0, 0, 0),
            (0x0001_0000, 0, 0, 16),
            (0xffff_fffe, 0, 0, 1),
        ],
    ),
    (
        ("v_ffbh_i32_e64 v1, v0", &[0xd5bb0001, 0x00000100]),
        &[
            (0, 0, 0, NONE_FOUND),
            (0xffff_ffff, 0, 0, NONE_FOUND),
            (1, 0, 0, 31),
            (0x8000_0000, 0, 0, 1),
            (0x4000_0000, 0, 0, 1),
            (0xffff_fffe, 0, 0, 31),
            (0x0001_0000, 0, 0, 15),
        ],
    ),
    (
        ("v_min_i32_e64 v1, v0, v2", &[0xd5110001, 0x00020500]),
        &[
            (0x8000_0000, 0x7fff_ffff, 0, 0x8000_0000),
            (0xffff_ffff, 0, 0, 0xffff_ffff),
        ],
    ),
    (
        ("v_max_u32_e64 v1, v0, v2", &[0xd5140001, 0x00020500]),
        &[
            (0x8000_0000, 0x7fff_ffff, 0, 0x8000_0000),
            (0xffff_ffff, 0, 0, 0xffff_ffff),
        ],
    ),
];

#[test]
fn the_integer_batch_gives_the_isa_result_at_its_edges() {
    for (line, cases) in INTEGER_EDGES {
        let case = |l: usize| cases[l % cases.len()];
        let mut wave = source_wave();
        fill(&mut wave, 0, |l| case(l).0);
        fill(&mut wave, 2, |l| case(l).1);
        fill(&mut wave, 3, |l| case(l).2);
        run(&mut wave, &[*line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        let got: Vec<u32> = (0..LANES).map(|l| wave.vgpr(1, l)).collect();
        let want: Vec<u32> = (0..LANES).map(|l| case(l).3).collect();
        assert_eq!(got, want, "{}: v1 by lane", line.0);
    }
    // These are integer results: a VOP3 clamp bit is refused, not applied,
    // and nothing is written.
    let clamped: Line = (
        "v_mad_u32_u24 v1, v0, v2, v3 clamp",
        &[0xd5438001, 0x040e0500],
    );
    let mut wave = source_wave();
    let before = snapshot(&wave);
    assert_eq!(
        refusal(run(&mut wave, &[clamped, ENDPGM])),
        Refusal::Modifier("clamp")
    );
    assert!(snapshot(&wave) == before);
    assert_eq!(
        Wave64::refusal(&decoded(clamped)),
        Some(Refusal::Modifier("clamp"))
    );
}

const BFE_S0_S1: Line = ("s_bfe_u32 s4, s0, s1", &[0x93840100]);
const MULK_3: Line = ("s_mulk_i32 s4, 0x3", &[0xb8040003]);
const MULK_MINUS_3: Line = ("s_mulk_i32 s4, 0xfffd", &[0xb804fffd]);
const CMPK_EXEC_LO: Line = ("s_cmpk_lg_u32 exec_lo, 0x1", &[0xb57e0001]);
const MULK_EXEC_LO: Line = ("s_mulk_i32 exec_lo, 0x3", &[0xb87e0003]);
const MULK_VCC_LO: Line = ("s_mulk_i32 vcc_lo, 0x3", &[0xb86a0003]);

#[test]
fn a_bit_field_is_extracted_for_every_offset_and_every_width_below_32() {
    const DATA: u32 = 0x9e37_79b9;
    // Bits of the second source outside the offset and the width.
    const AROUND: u32 = 0xff80_ffe0;
    const WIDTHS: u32 = 128;
    for around in [0, AROUND] {
        for offset in 0..u32::BITS {
            for width in 0..WIDTHS {
                let field = around | width << 16 | offset;
                let mut wave = Wave64::new();
                (wave.sgprs[0], wave.sgprs[1], wave.sgprs[4]) = (DATA, field, UNTOUCHED);
                wave.scc = width % 2 == 0;
                let before = snapshot(&wave);
                let ran = run(&mut wave, &[BFE_S0_S1, ENDPGM]);
                let at = format!("offset {offset}, width {width}");
                if width >= u32::BITS {
                    assert_eq!(refusal(ran), FIELD_WIDTH, "{at}");
                    assert!(snapshot(&wave) == before, "{at}: wrote");
                    assert_eq!(extracted(DATA, field), None, "{at}");
                    continue;
                }
                ran.unwrap_or_else(|e| panic!("{at}: {e}"));
                // The bits from `offset`, and of them the lowest `width`.
                let from = u64::from(DATA) >> offset;
                let want = (from % (1u64 << width)) as u32;
                assert_eq!((wave.sgprs[4], wave.scc), (want, want != 0), "{at}");
            }
        }
    }
    // A field that would reach past bit 31 ends there: 4 bits are left
    // from bit 28 whatever width is asked for.
    assert_eq!(extracted(DATA, 31 << 16 | 28), Some(DATA >> 28));
    // A destination that is not written is refused before the width is
    // looked at, so the translator's stop for it is the interpreter's.
    let unwritten: Line = ("s_bfe_u32 ttmp0, s0, s1", &[0x93ec0100]);
    let mut wave = Wave64::new();
    wave.sgprs[1] = u32::BITS << 16;
    assert_eq!(
        refusal(run(&mut wave, &[unwritten, ENDPGM])),
        Refusal::Operand
    );
    assert_eq!(Wave64::refusal(&decoded(unwritten)), Some(Refusal::Operand));
}

#[test]
fn a_multiply_by_a_constant_wraps_and_extends_the_constants_sign() {
    for (line, start, want) in [
        (MULK_3, 7, 21),
        (MULK_3, 0x8000_0001, 0x8000_0003),
        (MULK_MINUS_3, 7, -21i32 as u32),
        (MULK_MINUS_3, 0x8000_0000, 0x8000_0000),
    ] {
        for scc in [false, true] {
            let mut wave = Wave64::new();
            (wave.sgprs[4], wave.sgprs[5], wave.scc) = (start, UNTOUCHED, scc);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            let at = format!("{} of {start:#x}", line.0);
            assert_eq!((wave.sgprs[4], wave.sgprs[5]), (want, UNTOUCHED), "{at}");
            assert_eq!(wave.scc, scc, "{at}: SCC");
        }
    }
    // Its destination is its source: EXEC's low dword, whose high dword
    // is left alone.
    let mut wave = Wave64::new();
    wave.exec = 0x0000_0005_8000_0002;
    run(&mut wave, &[MULK_EXEC_LO, ENDPGM]).unwrap();
    assert_eq!(wave.exec, 0x0000_0005_8000_0006);
}

const BFE_I32_S0_S1: Line = ("s_bfe_i32 s4, s0, s1", &[0x94040100]);
const ADDK_1: Line = ("s_addk_i32 s4, 0x1", &[0xb7840001]);
const ADDK_MINUS_1: Line = ("s_addk_i32 s4, 0xffff", &[0xb784ffff]);
const ADDK_EXEC_LO: Line = ("s_addk_i32 exec_lo, 0x1", &[0xb7fe0001]);

#[test]
fn a_signed_bit_field_is_extracted_for_every_offset_and_width_inside_bit_31() {
    const DATA: [u32; 2] = [0x9e37_79b9, 0x61c8_8646];
    // Bits of the second source outside the offset and the width.
    const AROUND: u32 = 0xff80_ffe0;
    const WIDTHS: u32 = 128;
    for data in DATA {
        for around in [0, AROUND] {
            for offset in 0..u32::BITS {
                for width in 0..WIDTHS {
                    let field = around | width << 16 | offset;
                    let mut wave = Wave64::new();
                    (wave.sgprs[0], wave.sgprs[1], wave.sgprs[4]) = (data, field, UNTOUCHED);
                    wave.scc = width % 2 == 0;
                    let before = snapshot(&wave);
                    let ran = run(&mut wave, &[BFE_I32_S0_S1, ENDPGM]);
                    let at = format!("{data:#x}, offset {offset}, width {width}");
                    let refused = if width >= u32::BITS {
                        Some(FIELD_WIDTH)
                    } else if offset + width > u32::BITS {
                        Some(SIGNED_FIELD_END)
                    } else {
                        None
                    };
                    if let Some(why) = refused {
                        assert_eq!(refusal(ran), why, "{at}");
                        assert!(snapshot(&wave) == before, "{at}: wrote");
                        assert_eq!(extracted_signed(data, field), Err(why), "{at}");
                        continue;
                    }
                    ran.unwrap_or_else(|e| panic!("{at}: {e}"));
                    // The `width` bits from `offset` as a number, less
                    // 2^width when the top one is set.
                    let bits = (u64::from(data) >> offset) % (1u64 << width);
                    let negative = width > 0 && bits >> (width - 1) == 1;
                    let value = bits as i64 - if negative { 1i64 << width } else { 0 };
                    let want = value as u32;
                    assert_eq!((wave.sgprs[4], wave.scc), (want, want != 0), "{at}");
                }
            }
        }
    }
    // A destination that is not written is refused before the field is
    // looked at, as for the unsigned extract.
    let unwritten: Line = ("s_bfe_i32 ttmp0, s0, s1", &[0x946c0100]);
    let mut wave = Wave64::new();
    wave.sgprs[1] = u32::BITS << 16;
    assert_eq!(
        refusal(run(&mut wave, &[unwritten, ENDPGM])),
        Refusal::Operand
    );
}

#[test]
fn a_constant_added_sets_scc_on_signed_overflow_not_on_carry() {
    for (line, start, want) in [
        (ADDK_1, 7, (8, false)),
        (ADDK_1, 0x7fff_ffff, (0x8000_0000, true)),
        // A carry out of bit 31 that is no signed overflow.
        (ADDK_1, 0xffff_ffff, (0, false)),
        (ADDK_MINUS_1, 0x8000_0000, (0x7fff_ffff, true)),
        (ADDK_MINUS_1, 0, (0xffff_ffff, false)),
    ] {
        for scc in [false, true] {
            let mut wave = Wave64::new();
            (wave.sgprs[4], wave.sgprs[5], wave.scc) = (start, UNTOUCHED, scc);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            let at = format!("{} of {start:#x} with SCC {scc}", line.0);
            assert_eq!((wave.sgprs[4], wave.scc), want, "{at}");
            assert_eq!(wave.sgprs[5], UNTOUCHED, "{at}");
        }
    }
    // Its destination is its source: EXEC's low dword, whose high dword
    // is left alone.
    let mut wave = Wave64::new();
    wave.exec = 0x0000_0005_8000_0002;
    run(&mut wave, &[ADDK_EXEC_LO, ENDPGM]).unwrap();
    assert_eq!(wave.exec, 0x0000_0005_8000_0003);
}

/// The compares with a constant, each with the constant 0xffff: -1 to a
/// signed relation and 65,535 to an unsigned one. Whether each holds for
/// the values of [`COMPARED`].
const CONSTANT_COMPARES: [(Line, [bool; 4]); 12] = {
    const T: bool = true;
    const F: bool = false;
    [
        (("s_cmpk_eq_i32 s0, 0xffff", &[0xb180ffff]), [T, F, F, F]),
        (("s_cmpk_lg_i32 s0, 0xffff", &[0xb200ffff]), [F, T, T, T]),
        (("s_cmpk_gt_i32 s0, 0xffff", &[0xb280ffff]), [F, T, T, F]),
        (("s_cmpk_ge_i32 s0, 0xffff", &[0xb300ffff]), [T, T, T, F]),
        (("s_cmpk_lt_i32 s0, 0xffff", &[0xb380ffff]), [F, F, F, T]),
        (("s_cmpk_le_i32 s0, 0xffff", &[0xb400ffff]), [T, F, F, T]),
        (("s_cmpk_eq_u32 s0, 0xffff", &[0xb480ffff]), [F, T, F, F]),
        (("s_cmpk_lg_u32 s0, 0xffff", &[0xb500ffff]), [T, F, T, T]),
        (("s_cmpk_gt_u32 s0, 0xffff", &[0xb580ffff]), [T, F, F, T]),
        (("s_cmpk_ge_u32 s0, 0xffff", &[0xb600ffff]), [T, T, F, T]),
        (("s_cmpk_lt_u32 s0, 0xffff", &[0xb680ffff]), [F, F, T, F]),
        (("s_cmpk_le_u32 s0, 0xffff", &[0xb700ffff]), [F, T, T, F]),
    ]
};
/// -1, 65,535, 0 and the lowest signed number.
const COMPARED: [u32; 4] = [u32::MAX, 0xffff, 0, 0x8000_0000];

#[test]
fn a_compare_with_a_constant_sets_scc_alone_by_the_sign_of_its_relation() {
    for (line, holds) in CONSTANT_COMPARES {
        for (value, want) in COMPARED.into_iter().zip(holds) {
            for scc in [false, true] {
                let mut wave = source_wave();
                (wave.sgprs[0], wave.scc) = (value, scc);
                let mut left = wave.clone();
                left.scc = want;
                run(&mut wave, &[line, ENDPGM]).unwrap();
                let same = snapshot(&wave) == snapshot(&left);
                assert!(same, "{} of {value:#x} with SCC {scc}", line.0);
            }
        }
    }
    // Every one the decoder knows.
    let known = (0..=u16::MAX).step_by(0x80).filter(|high| {
        let word = [u32::from(*high) << u16::BITS, 0];
        decode_wave(&word, 0, Wave::Wave64).is_ok_and(|(inst, _)| {
            inst.encoding == Encoding::Sopk && inst.info.name.starts_with(COMPARE_CONSTANT)
        })
    });
    assert_eq!(known.count(), CONSTANT_COMPARES.len());
}

#[test]
fn a_mixed_result_rounds_to_a_half_float_as_the_waves_mode_says() {
    // 1 plus three quarters of a half float's unit there.
    let mixlo: Line = ("v_fma_mixlo_f16 v1, v0, v2, v3", &[0xcc210001, 0x040e0500]);
    for (toward_zero, want) in [(false, 0x3c01), (true, 0x3c00)] {
        let mut wave = float_wave(FLOAT_LANES[1], [F1, F1, 0x3a40_0000]);
        wave.half_toward_zero = toward_zero;
        run(&mut wave, &[mixlo, ENDPGM]).unwrap();
        let got = wave.vgpr(1, FLOAT_LANES[1]);
        assert_eq!(got, 0x3a40_0000 | want, "toward zero {toward_zero}");
    }
}

#[test]
fn a_counter_wait_goes_on_to_the_next_instruction_and_changes_nothing() {
    let waits: [Line; 8] = [
        ("s_waitcnt_vmcnt null, 0x0", &[0xbc7d0000]),
        ("s_waitcnt_expcnt null, 0x0", &[0xbcfd0000]),
        ("s_waitcnt_lgkmcnt null, 0x0", &[0xbd7d0000]),
        ("s_waitcnt_vscnt null, 0x0", &[0xbbfd0000]),
        ("s_waitcnt_vmcnt s0, 0x3", &[0xbc000003]),
        ("s_waitcnt_expcnt s0, 0x3", &[0xbc800003]),
        ("s_waitcnt_lgkmcnt s0, 0x3", &[0xbd000003]),
        ("s_waitcnt_vscnt s0, 0x3", &[0xbb800003]),
    ];
    for name in COUNTER_WAITS {
        assert!(
            waits.iter().any(|(text, _)| text.starts_with(name)),
            "{name}"
        );
    }
    for line in waits {
        for scc in [false, true] {
            let mut wave = Wave64::new();
            wave.sgprs[..SCALAR_INPUTS.len()].copy_from_slice(&SCALAR_INPUTS);
            wave.scc = scc;
            let before = snapshot(&wave);
            // Two steps: the wait, then the end.
            assert_eq!(run(&mut wave, &[line, ENDPGM]), Ok(2), "{}", line.0);
            assert!(snapshot(&wave) == before, "{}: wrote", line.0);
        }
    }
}

/// Every opcode of the interpreter's tables has a row in a case table, so
/// a new opcode cannot go untested.
#[test]
fn every_table_opcode_has_a_case() {
    let names = |cases: &mut dyn Iterator<Item = Line>| -> Vec<String> {
        cases
            .map(|(text, _)| base_name(text.split_whitespace().next().unwrap()).to_string())
            .collect()
    };
    let lanewise = names(&mut LANEWISE_CASES.iter().map(|case| case.0));
    let scalar = names(&mut SCALAR_CASES.iter().map(|case| case.0));
    // `v_mbcnt`, the packed shifts and the half-float conversions have tests of
    // their own.
    let own = |name: &&str| {
        let halves = [PACK_HALVES, TO_HALF, OF_HALF];
        let kinds = ["v_mbcnt", "v_pk_"];
        kinds.iter().any(|kind| name.starts_with(kind))
            || halves.iter().any(|line| line.0.starts_with(name))
    };
    for name in LANEWISE.iter().map(|(n, _)| *n).filter(|n| !own(n)) {
        assert!(lanewise.iter().any(|n| n == name), "{name}");
    }
    let compared = names(&mut WORD_COMPARES.into_iter().chain(WIDE_COMPARES));
    let wide = crate::vector::WIDE_COMPARES.iter().map(|(n, _)| *n);
    for condition in COMPARES.iter().map(|(n, _)| *n).chain(wide) {
        let name = format!("v_cmp_{condition}");
        let mut cased = lanewise.iter().chain(&compared);
        assert!(cased.any(|n| *n == name), "{name}");
    }
    // The float opcodes have cases of their own, in both encodings where
    // the opcode has two.
    let float_cases = FLOAT_CASES
        .iter()
        .map(|case| case.0 .0.split_whitespace().next().unwrap());
    let float_cases: Vec<&str> = float_cases.collect();
    for (name, _) in float::OPS {
        let both = ["_e32", "_e64"].map(|encoding| format!("{name}{encoding}"));
        let cased =
            float_cases.contains(name) || both.iter().all(|n| float_cases.contains(&n.as_str()));
        assert!(cased, "{name}");
    }
    for (name, _) in crate::half::RUN_AS {
        assert!(float_cases.iter().any(|n| base_name(n) == *name), "{name}");
    }
    let compares = names(&mut FLOAT_COMPARES.into_iter());
    for condition in float::COMPARES {
        for prefix in ["v_cmp", "v_cmpx"] {
            let name = format!("{prefix}_{condition}");
            assert_eq!(compares.iter().filter(|n| **n == name).count(), 2, "{name}");
        }
    }
    for (name, _) in PURE {
        assert!(scalar.iter().any(|n| n == name), "{name}");
    }
}

#[test]
fn exec_operations_save_the_old_or_new_exec_and_set_scc() {
    let source = 0x00ff_00ff_0f0f_0f0fu64;
    let exec = 0x0000_ffff_ffff_0000u64;
    let cases: [(Line, u64, u64); 12] = [
        (
            ("s_and_saveexec_b64 s[2:3], s[0:1]", &[0xbe822400]),
            source & exec,
            exec,
        ),
        (
            ("s_or_saveexec_b64 s[2:3], s[0:1]", &[0xbe822500]),
            source | exec,
            exec,
        ),
        (
            ("s_xor_saveexec_b64 s[2:3], s[0:1]", &[0xbe822600]),
            source ^ exec,
            exec,
        ),
        (
            ("s_andn2_saveexec_b64 s[2:3], s[0:1]", &[0xbe822700]),
            source & !exec,
            exec,
        ),
        (
            ("s_orn2_saveexec_b64 s[2:3], s[0:1]", &[0xbe822800]),
            source | !exec,
            exec,
        ),
        (
            ("s_nand_saveexec_b64 s[2:3], s[0:1]", &[0xbe822900]),
            !(source & exec),
            exec,
        ),
        (
            ("s_nor_saveexec_b64 s[2:3], s[0:1]", &[0xbe822a00]),
            !(source | exec),
            exec,
        ),
        (
            ("s_xnor_saveexec_b64 s[2:3], s[0:1]", &[0xbe822b00]),
            !(source ^ exec),
            exec,
        ),
        (
            ("s_andn1_saveexec_b64 s[2:3], s[0:1]", &[0xbe823700]),
            !source & exec,
            exec,
        ),
        (
            ("s_orn1_saveexec_b64 s[2:3], s[0:1]", &[0xbe823800]),
            !source | exec,
            exec,
        ),
        (
            ("s_andn1_wrexec_b64 s[2:3], s[0:1]", &[0xbe823900]),
            !source & exec,
            !source & exec,
        ),
        (
            ("s_andn2_wrexec_b64 s[2:3], s[0:1]", &[0xbe823a00]),
            source & !exec,
            source & !exec,
        ),
    ];
    for (line, new_exec, saved) in cases {
        let mut wave = Wave64::new();
        wave.exec = exec;
        set_pair(&mut wave, 0, source);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.exec, new_exec, "{}", line.0);
        assert_eq!(pair(&wave, 2), saved, "{}", line.0);
        assert!(wave.scc, "{}", line.0);
    }

    let mut wave = Wave64::new();
    wave.exec = exec;
    wave.scc = true;
    run(&mut wave, &[cases[0].0, ENDPGM]).unwrap();
    assert_eq!(wave.exec, 0);
    assert!(!wave.scc, "no lane left");
}

// --- Program control -------------------------------------------------------

const MOV_S0_5: Line = ("s_mov_b32 s0, 5", &[0xbe800385]);
const ADD_S1_2: Line = ("s_add_u32 s1, s1, 2", &[0x80018201]);
const SUB_S0_1: Line = ("s_sub_u32 s0, s0, 1", &[0x80808100]);
const CMP_LG_S0_0: Line = ("s_cmp_lg_u32 s0, 0", &[0xbf078000]);
const LOOP_BACK: Line = ("s_cbranch_scc1 65532", &[0xbf85fffc]);
const BRANCH_SELF: Line = ("s_branch 65535", &[0xbf82ffff]);

#[test]
fn loops_branch_back_until_scc_clears() {
    let mut wave = Wave64::new();
    let lines = [MOV_S0_5, ADD_S1_2, SUB_S0_1, CMP_LG_S0_0, LOOP_BACK, ENDPGM];
    assert_eq!(run(&mut wave, &lines), Ok(1 + 5 * 4 + 1));
    assert_eq!(wave.sgprs[1], 10);
}

#[test]
fn a_runaway_loop_stops_at_the_step_limit() {
    let mut wave = Wave64::new();
    assert_eq!(
        run(&mut wave, &[BRANCH_SELF]),
        Err(Error::StepLimit {
            offset: 0,
            limit: STEP_LIMIT
        })
    );
}

const VCCZ_SKIP: Line = ("s_cbranch_vccz 1", &[0xbf860001]);
const VCCNZ_SKIP: Line = ("s_cbranch_vccnz 1", &[0xbf870001]);
const MOV_S0_VCCZ: Line = ("s_mov_b32 s0, src_vccz", &[0xbe8003fb]);
const MOV_S1_EXECZ: Line = ("s_mov_b32 s1, src_execz", &[0xbe8103fc]);
const MOV_S2_1: Line = ("s_mov_b32 s2, 1", &[0xbe820381]);
const MOV_S0_NEG_1: Line = ("s_mov_b32 s0, -1", &[0xbe8003c1]);

#[test]
fn vcc_and_exec_tests_read_all_64_bits() {
    let mut wave = Wave64::new();
    wave.vcc = 1 << 40;
    let lines = [
        MOV_S0_VCCZ,
        MOV_S1_EXECZ,
        VCCZ_SKIP,
        MOV_S2_1,
        VCCNZ_SKIP,
        MOV_S0_NEG_1,
        ENDPGM,
    ];
    run(&mut wave, &lines).unwrap();
    assert_eq!(
        wave.sgprs[0], 0,
        "VCC is not zero, and the -1 is branched over"
    );
    assert_eq!(wave.sgprs[1], 1, "EXEC is zero");
    assert_eq!(wave.sgprs[2], 1, "vccz did not branch");
}

const BARRIER: Line = ("s_barrier", &[0xbf8a0000]);

#[test]
fn a_barrier_changes_nothing_while_lds_stays_refused_outside_a_group_and_writes_outside_a_writable_wave(
) {
    let mut wave = source_wave();
    let before = snapshot(&wave);
    assert_eq!(run(&mut wave, &[BARRIER, ENDPGM]), Ok(2));
    assert!(snapshot(&wave) == before, "a barrier writes no register");
    // The barrier is exact only while no wave can see another's LDS or
    // memory writes (`Control::of`): LDS stays refused outside a group,
    // whose waves wait at a real one (`crate::group`).
    let lds: [Line; 2] = [
        ("ds_read_b32 v1, v0", &[0xd8d80000, 0x01000000]),
        ("ds_write_b32 v0, v1", &[0xd8340000, 0x00000100]),
    ];
    for line in lds {
        assert!(Wave64::refusal(&decoded(line)).is_some(), "{}", line.0);
        let mut wave = source_wave();
        assert!(run(&mut wave, &[line, ENDPGM]).is_err(), "{}", line.0);
    }
    // A write is refused by name in a wave whose memory is read-only,
    // though the memory it names is given.
    let mut wave = store_data_wave(|_| 0);
    wave.writable = false;
    assert_eq!(refusal(run(&mut wave, &[STORE_DWORD, ENDPGM])), READ_ONLY);
    assert_eq!(wave.memory.dwords, memory_with([]));
    assert_eq!(Wave64::refusal(&decoded(STORE_DWORD)), Some(READ_ONLY));
    // A wave that may write refuses the barrier instead, and writes
    // nothing; a new wave, read-only, runs it.
    let mut wave = store_data_wave(|_| 0);
    let before = (snapshot(&wave), low_vgprs(&wave));
    assert_eq!(refusal(run(&mut wave, &[BARRIER, ENDPGM])), SHARED_BARRIER);
    assert!((snapshot(&wave), low_vgprs(&wave)) == before);
    assert_eq!(wave.memory.dwords, memory_with([]));
    assert_eq!(Wave64::refusal(&decoded(BARRIER)), None);
}

/// Every opcode the decoder knows in the memory encodings, swept: each one
/// that reaches LDS (every DS instruction but the three lane exchanges) or
/// writes memory (a store or an atomic) must stay refused in a new wave,
/// whose memory is read-only and which is in no group, or the barrier
/// that runs as nothing is no longer exact. `anaconda-shader` lowers by the same `Wave64::refusal`,
/// so its shaders keep stopping at every such access.
#[test]
fn every_shared_access_the_decoder_knows_stays_refused_for_the_barrier() {
    /// The lane exchanges DS runs without LDS.
    const EXCHANGES: [&str; 3] = ["ds_swizzle_b32", "ds_permute_b32", "ds_bpermute_b32"];
    /// (prefix, opcode bit count) of DS, MUBUF, flat/global/scratch and
    /// MIMG; each opcode sits at bit 18.
    const FAMILIES: [(u32, u32); 4] = [(0b110110, 8), (0b111000, 7), (0b110111, 7), (0b111100, 7)];
    /// The flat segment field (bits 14..15): flat, scratch, global.
    const SEGMENTS: [u32; 3] = [0, 1, 2];
    let mut shared = 0;
    for (prefix, bits) in FAMILIES {
        for op in 0..1u32 << bits {
            for segment in SEGMENTS {
                let first = prefix << 26 | op << 18 | segment << 14;
                let Ok((inst, _)) = decode_wave(&[first, 0, 0, 0, 0], 0, Wave::Wave64) else {
                    continue;
                };
                let name = base_name(inst.info.name);
                let lds = name.starts_with("ds_") && !EXCHANGES.contains(&name);
                if lds || name.contains("_store") || name.contains("_atomic") {
                    shared += 1;
                    assert!(Wave64::refusal(&inst).is_some(), "{name} runs");
                }
            }
        }
    }
    // The sweep reached the families, not just nothing.
    assert!(shared > 100, "{shared} shared accesses swept");
}

const ALLOC_REQ: Line = ("s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)", &[0xbf900009]);
/// 3 primitives and 5 vertices, as a mesh shader packs them.
const MOV_M0_ALLOC: Line = ("s_mov_b32 m0, 0x3005", &[0xbefc03ff, 0x00003005]);

#[test]
fn an_allocation_request_records_m0_and_changes_no_register() {
    let mut wave = source_wave();
    run(&mut wave, &[MOV_M0_ALLOC, ENDPGM]).unwrap();
    let before = snapshot(&wave);
    assert_eq!(wave.alloc, None);
    run(&mut wave, &[ALLOC_REQ, ENDPGM]).unwrap();
    assert_eq!(wave.alloc, Some(0x3005));
    assert!(snapshot(&wave) == before, "a request writes no register");
    assert_eq!(Wave64::refusal(&decoded(ALLOC_REQ)), None);
}

#[test]
fn a_second_allocation_request_in_a_wave_is_refused() {
    let mut wave = Wave64::new();
    wave.m0 = 7;
    let stopped = run(&mut wave, &[ALLOC_REQ, MOV_M0_ALLOC, ALLOC_REQ, ENDPGM]);
    assert!(
        matches!(stopped, Err(Error::Refused { offset: 3, refusal, .. }) if refusal == SECOND_ALLOC),
        "{stopped:?}"
    );
    assert_eq!(wave.alloc, Some(7), "the first request is kept");
}

#[test]
fn every_other_message_is_refused_whatever_the_wave_holds() {
    let lines: [Line; 3] = [
        ("s_sendmsg sendmsg(MSG_INTERRUPT)", &[0xbf900001]),
        ("s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)", &[0xbf900003]),
        // The request's message with a stream set.
        ("s_sendmsg sendmsg(9, 0, 1)", &[0xbf900109]),
    ];
    for line in lines {
        let mut wave = Wave64::new();
        assert_eq!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            MESSAGE,
            "{}",
            line.0
        );
        assert_eq!(wave.alloc, None, "{}", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(MESSAGE), "{}", line.0);
    }
}

// --- Whole instructions ----------------------------------------------------

const ADD_CO_OVER_ITS_SOURCE: Line = ("v_add_co_u32 v0, s[4:5], s4, v0", &[0xd70f0400, 0x00020004]);

#[test]
fn both_halves_read_the_sources_before_either_writes() {
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |l| l as u32);
    set_pair(&mut wave, 4, 5);
    run(&mut wave, &[ADD_CO_OVER_ITS_SOURCE, ENDPGM]).unwrap();
    expect(&wave, 0, |l| 5 + l as u32);
    assert_eq!(pair(&wave, 4), 0, "no lane carried");
}

const MOV_B64_INV_TWO_PI: Line = ("s_mov_b64 s[0:1], 0.15915494309189532", &[0xbe8004f8]);
const MOV_B64_LITERAL: Line = ("s_mov_b64 s[0:1], 0x7fffffff", &[0xbe8004ff, 0x7fffffff]);
const MOV_B64_SIGN_LITERAL: Line = ("s_mov_b64 s[0:1], 0x80000000", &[0xbe8004ff, 0x80000000]);
const MOV_EXEC_NEG_1: Line = ("s_mov_b64 exec, -1", &[0xbefe04c1]);

#[test]
fn constants_read_at_their_operand_width() {
    let mut wave = Wave64::new();
    run(&mut wave, &[MOV_B64_INV_TWO_PI, ENDPGM]).unwrap();
    assert_eq!(
        pair(&wave, 0),
        0x3fc4_5f30_6dc9_c882,
        "the hardware's 1/(2*pi)"
    );
    run(&mut wave, &[MOV_B64_LITERAL, MOV_EXEC_NEG_1, ENDPGM]).unwrap();
    assert_eq!(pair(&wave, 0), 0x7fff_ffff);
    assert_eq!(wave.exec, ALL_LANES, "inline -1 is sign-extended");
    assert!(matches!(
        refusal(run(&mut wave, &[MOV_B64_SIGN_LITERAL, ENDPGM])),
        Refusal::Unestablished(_)
    ));
}

// --- Single floats -----------------------------------------------------------

/// 1.5, 2.5 and 0.5, and a few more floats the cases use.
const F1_5: u32 = 0x3fc0_0000;
const F2_5: u32 = 0x4020_0000;
const F0_5: u32 = 0x3f00_0000;
const F1: u32 = 0x3f80_0000;
const F4: u32 = 0x4080_0000;
const MINUS: u32 = 0x8000_0000;
const INFINITE: u32 = 0x7f80_0000;
/// The largest denormal.
const DENORMAL_FLOAT: u32 = 0x007f_ffff;
/// A dword whose four bytes differ.
const BYTES: u32 = 0x4433_22ff;
/// What VCC's low dword holds in the float cases: 2.5, for the lines that
/// read it as a value.
const VCC_FLOAT: u32 = F2_5;

/// A float instruction with values of one lane and what it gives: v0, v2
/// and v3 hold the three values, and so does v1 for the last, which
/// `v_fmac_f32` reads; the result is v1's, or a refusal.
type FloatCase = (Line, &'static [([u32; 3], Result<u32, Refusal>)]);

/// The results IEEE arithmetic gives, worked out by hand.
const FLOAT_CASES: &[FloatCase] = &[
    // Cube map directions (x, y, z): the face, its coordinates and twice the
    // axis it is across. z goes before y, and y before x, where they are equal.
    (
        ("v_cubeid_f32 v1, v0, v2, v3", &[0xd5440001, 0x040e0500]),
        &[
            ([F4, F1_5, F2_5 | MINUS], Ok(0)),
            ([F4 | MINUS, F1_5, F2_5], Ok(F1)),
            ([F1_5, F2_5, F2_5 | MINUS], Ok(0x40a0_0000)),
            ([F2_5, F2_5, F1_5], Ok(0x4000_0000)),
            ([F2_5, F2_5 | MINUS, F1_5], Ok(0x4040_0000)),
            ([F1_5, F2_5, F4], Ok(F4)),
            // A zero is not below 0, whatever its sign.
            ([0, 0, MINUS], Ok(F4)),
            ([NAN, F1, F1], Err(float::NAN)),
            ([F1, DENORMAL_FLOAT, F1], Err(float::DENORMAL)),
        ],
    ),
    (
        ("v_cubesc_f32 v1, v0, v2, v3", &[0xd5450001, 0x040e0500]),
        &[
            ([F4, F1_5, F2_5], Ok(F2_5 | MINUS)),
            ([F4 | MINUS, F1_5, F2_5], Ok(F2_5)),
            ([F1_5, F4, F2_5], Ok(F1_5)),
            ([F1_5, F4 | MINUS, F2_5], Ok(F1_5)),
            ([F1_5, F2_5, F4], Ok(F1_5)),
            ([F1_5, F2_5, F4 | MINUS], Ok(F1_5 | MINUS)),
        ],
    ),
    (
        ("v_cubetc_f32 v1, v0, v2, v3", &[0xd5460001, 0x040e0500]),
        &[
            ([F4, F1_5, F2_5], Ok(F1_5 | MINUS)),
            ([F4 | MINUS, F1_5, F2_5], Ok(F1_5 | MINUS)),
            ([F1_5, F4, F2_5], Ok(F2_5)),
            ([F1_5, F4 | MINUS, F2_5], Ok(F2_5 | MINUS)),
            ([F1_5, F2_5, F4], Ok(F2_5 | MINUS)),
            ([F1_5, F2_5, F4 | MINUS], Ok(F2_5 | MINUS)),
        ],
    ),
    (
        ("v_cubema_f32 v1, v0, v2, v3", &[0xd5470001, 0x040e0500]),
        &[
            ([F4, F1_5, F2_5], Ok(0x4100_0000)),
            ([F1_5, F4 | MINUS, F2_5], Ok(0xc100_0000)),
            ([F1_5, F2_5, F2_5], Ok(0x40a0_0000)),
            ([0, MINUS, MINUS], Ok(MINUS)),
            // Twice the largest float is past it.
            ([F1, 0x7f7f_ffff, F1], Ok(INFINITE)),
            ([F1, INFINITE | MINUS, F1], Ok(INFINITE | MINUS)),
            ([0x0080_0000, 0, 0], Ok(0x0100_0000)),
        ],
    ),
    // |-4| and -(-2.5): the face across z, and its negative side.
    (
        ("v_cubeid_f32 v1, |v0|, -v2, v3", &[0xd5440101, 0x440e0500]),
        &[
            ([F4 | MINUS, F2_5, F1_5], Ok(0)),
            ([F1_5, F2_5, F1_5], Ok(0x4040_0000)),
        ],
    ),
    // Byte v2[1:0] of v3.
    (
        ("v_cvt_pk_u8_f32 v1, v0, v2, v3", &[0xd55e0001, 0x040e0500]),
        &[
            ([F2_5, 0, BYTES], Ok(0x4433_2202)),
            ([F1_5, 5, BYTES], Ok(0x4433_01ff)),
            ([0x437f_8000, 2, BYTES], Ok(0x44ff_22ff)),
            ([INFINITE, 3, BYTES], Ok(0xff33_22ff)),
            ([INFINITE | MINUS, 3, BYTES], Ok(0x0033_22ff)),
            ([F4 | MINUS, 1, BYTES], Ok(0x4433_00ff)),
            ([0x437e_ffff, 1, BYTES], Ok(0x4433_feff)),
            ([DENORMAL_FLOAT, 0, BYTES], Ok(0x4433_2200)),
            ([0x3f7f_ffff, 0, BYTES], Ok(0x4433_2200)),
            ([NAN, 0, BYTES], Err(float::NAN)),
        ],
    ),
    (
        ("v_add_f32_e32 v1, v0, v2", &[0x06020500]),
        &[
            ([F1_5, F2_5, 0], Ok(F4)),
            ([INFINITE, INFINITE | MINUS, 0], Err(float::NAN)),
            ([NAN, F1, 0], Err(float::NAN)),
            ([F1, DENORMAL_FLOAT, 0], Err(float::DENORMAL)),
        ],
    ),
    (
        ("v_sub_f32_e32 v1, v0, v2", &[0x08020500]),
        &[([F1_5, F2_5, 0], Ok(F1 | MINUS))],
    ),
    (
        ("v_subrev_f32_e32 v1, v0, v2", &[0x0a020500]),
        &[([F1_5, F2_5, 0], Ok(F1))],
    ),
    (
        ("v_mul_f32_e32 v1, v0, v2", &[0x10020500]),
        &[
            ([F1_5, F2_5, 0], Ok(0x4070_0000)),
            // 2^-126 * 0.5 is too small for a normal float.
            ([0x0080_0000, F0_5, 0], Err(float::DENORMAL)),
        ],
    ),
    // A zero times a NaN or an infinity is +0; otherwise a product.
    (
        ("v_mul_legacy_f32_e32 v1, v0, v2", &[0x0e020500]),
        &[([0, INFINITE, 0], Ok(0))],
    ),
    (
        ("v_mul_legacy_f32_e64 v1, v0, v2", &[0xd5070001, 0x00020500]),
        &[
            ([F1_5, F2_5, 0], Ok(0x4070_0000)),
            ([MINUS, NAN, 0], Ok(0)),
            ([INFINITE, 0, 0], Ok(0)),
            ([NAN, F1, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_min_f32_e32 v1, v0, v2", &[0x1e020500]),
        &[
            ([F1_5, F2_5, 0], Ok(F1_5)),
            ([0, MINUS, 0], Err(float::SIGNED_ZERO)),
        ],
    ),
    (
        ("v_max_f32_e32 v1, v0, v2", &[0x20020500]),
        &[([F1_5, F2_5, 0], Ok(F2_5))],
    ),
    // 1.5 * 2.5 + 0.5 = 4.25, the 0.5 from the destination.
    (
        ("v_fmac_f32_e32 v1, v0, v2", &[0x56020500]),
        &[
            ([F1_5, F2_5, F0_5], Ok(0x4088_0000)),
            ([F1_5, F2_5, NAN], Err(float::NAN)),
        ],
    ),
    (
        ("v_cvt_f32_i32_e32 v1, v0", &[0x7e020b00]),
        &[([0xffff_ffff, 0, 0], Ok(F1 | MINUS))],
    ),
    // 2^32 - 1 rounds to 2^32.
    (
        ("v_cvt_f32_u32_e32 v1, v0", &[0x7e020d00]),
        &[([0xffff_ffff, 0, 0], Ok(0x4f80_0000))],
    ),
    // The bytes of 0x443322ff are 255, 34, 51 and 68; the bits above and
    // below a byte are not read.
    (
        ("v_cvt_f32_ubyte0_e32 v1, v0", &[0x7e022300]),
        &[
            ([BYTES, 0, 0], Ok(0x437f_0000)),
            ([0xffff_ff00, 0, 0], Ok(0)),
        ],
    ),
    (
        ("v_cvt_f32_ubyte1_e32 v1, v0", &[0x7e022500]),
        &[
            ([BYTES, 0, 0], Ok(0x4208_0000)),
            ([0xffff_00ff, 0, 0], Ok(0)),
        ],
    ),
    (
        ("v_cvt_f32_ubyte2_e32 v1, v0", &[0x7e022700]),
        &[
            ([BYTES, 0, 0], Ok(0x424c_0000)),
            ([0xff00_ffff, 0, 0], Ok(0)),
        ],
    ),
    (
        ("v_cvt_f32_ubyte3_e32 v1, v0", &[0x7e022900]),
        &[
            ([BYTES, 0, 0], Ok(0x4288_0000)),
            ([0x00ff_ffff, 0, 0], Ok(0)),
        ],
    ),
    (
        ("v_cvt_u32_f32_e32 v1, v0", &[0x7e020f00]),
        &[
            ([F2_5, 0, 0], Ok(2)),
            ([F1 | MINUS, 0, 0], Err(float::OUT_OF_RANGE)),
        ],
    ),
    (
        ("v_cvt_i32_f32_e32 v1, v0", &[0x7e021100]),
        &[
            ([F2_5 | MINUS, 0, 0], Ok(0xffff_fffe)),
            ([NAN, 0, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_fract_f32_e32 v1, v0", &[0x7e024100]),
        &[
            ([F2_5, 0, 0], Ok(F0_5)),
            // 1 - 2^-30 rounds to 1.
            ([0xb180_0000, 0, 0], Err(float::FRACT_ONE)),
        ],
    ),
    (
        ("v_trunc_f32_e32 v1, v0", &[0x7e024300]),
        &[([F2_5 | MINUS, 0, 0], Ok(0xc000_0000))],
    ),
    (
        ("v_ceil_f32_e32 v1, v0", &[0x7e024500]),
        &[([F2_5, 0, 0], Ok(0x4040_0000))],
    ),
    (
        ("v_rndne_f32_e32 v1, v0", &[0x7e024700]),
        &[([F2_5, 0, 0], Ok(0x4000_0000))],
    ),
    (
        ("v_floor_f32_e32 v1, v0", &[0x7e024900]),
        &[([F2_5 | MINUS, 0, 0], Ok(0xc040_0000))],
    ),
    (
        ("v_rcp_f32_e32 v1, v0", &[0x7e025500]),
        &[([0x4000_0000, 0, 0], Ok(F0_5))],
    ),
    (
        ("v_rcp_iflag_f32_e32 v1, v0", &[0x7e025700]),
        &[([F4, 0, 0], Ok(0x3e80_0000))],
    ),
    (
        ("v_rsq_f32_e32 v1, v0", &[0x7e025d00]),
        &[([F4, 0, 0], Ok(F0_5))],
    ),
    (
        ("v_sqrt_f32_e32 v1, v0", &[0x7e026700]),
        &[
            ([F4, 0, 0], Ok(0x4000_0000)),
            ([F1 | MINUS, 0, 0], Err(float::NAN)),
        ],
    ),
    // 2^0.5, and 2^-126, the smallest normal; 2^-1.
    (
        ("v_exp_f32_e32 v1, v0", &[0x7e024b00]),
        &[
            ([F0_5, 0, 0], Ok(0x3fb5_04f3)),
            ([0xc2fc_0000, 0, 0], Err(float::DENORMAL)),
        ],
    ),
    (
        ("v_exp_f32_e64 v1, -v0", &[0xd5a50001, 0x20000100]),
        &[([F1, 0, 0], Ok(F0_5))],
    ),
    // Mixed precision: 1.5 times 2.5, a half float in v2's high word.
    (
        (
            "v_fma_mix_f32 v1, v0, v2, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]",
            &[0xcc201001, 0x12020500],
        ),
        &[([F1_5, 0x4100_3c00, 0], Ok(0x4070_0000))],
    ),
    // -1.5 (v0's high word) times |-2| (v2's low word) plus 0.5 (v3's low
    // word); a half NaN, a half denormal (2^-24, which takes three units
    // from 0.5), and both.
    (
        (
            "v_fma_mix_f32 v1, -v0, |v2|, v3 op_sel:[1,0,0] op_sel_hi:[1,1,1]",
            &[0xcc204a01, 0x3c0e0500],
        ),
        &[
            ([0x3e00_0000, 0x0000_c000, 0x0000_3800], Ok(0xc020_0000)),
            ([0x7e00_0000, 0x0000_c000, 0x0000_3800], Err(float::NAN)),
            ([0x3e00_0000, 0x0000_0001, 0x0000_3800], Ok(0x3eff_fffd)),
            ([0x3e00_0000, 0x0000_0001, 0x0000_7e00], Err(float::NAN)),
        ],
    ),
    // Constants: 1.0 as a single and as a half float; the words of a
    // literal, 1.5 and 3, each a half float, of which the low one alone is
    // printed; and a literal of 32 bits, the single 2.5.
    (
        ("v_fma_mix_f32 v1, v0, v2, 1.0", &[0xcc200001, 0x03ca0500]),
        &[([F1_5, F2_5, 0], Ok(0x4098_0000))],
    ),
    (
        (
            "v_fma_mix_f32 v1, v0, v2, 1.0 op_sel_hi:[0,0,1]",
            &[0xcc204001, 0x03ca0500],
        ),
        &[([F1_5, F2_5, 0], Ok(0x4098_0000))],
    ),
    // Words llvm-mc only disassembles: the text has the literal's low word.
    (
        (
            "v_fma_mix_f32 v1, v0, 0x3e00, 0x3e00 op_sel:[0,0,1] op_sel_hi:[0,1,1]",
            &[0xcc206001, 0x13fdff00, 0x42003e00],
        ),
        &[([F2_5, 0, 0], Ok(0x40d8_0000))],
    ),
    (
        (
            "v_fma_mix_f32 v1, v0, v2, 0 op_sel:[0,0,1] op_sel_hi:[0,0,1]",
            &[0xcc206001, 0x02020500],
        ),
        &[([F1_5, F2_5, 0], Ok(0x4070_0000))],
    ),
    // Words llvm-mc only disassembles: the literal 2.5 prints as 0.
    (
        (
            "v_fma_mix_f32 v1, v0, v2, 0",
            &[0xcc200001, 0x03fe0500, 0x40200000],
        ),
        &[([F1_5, F2_5, 0], Ok(0x40c8_0000))],
    ),
    // To a half float, 4.25 from a third source that is the half 0.5: in
    // the low or the high word, the other kept (v1 held the third source).
    // 2^-30 + 1 + 2^-11 is rounded to a single, then from a tie to 1: once
    // it would give 1 + 2^-10. Then 2^-24, a half denormal, and 65520, which
    // rounds to an infinity.
    (
        (
            "v_fma_mixlo_f16 v1, v0, v2, v3 op_sel_hi:[0,0,1]",
            &[0xcc214001, 0x040e0500],
        ),
        &[([F1_5, F2_5, 0xabcd_3800], Ok(0xabcd_4440))],
    ),
    (
        (
            "v_fma_mixhi_f16 v1, v0, v2, v3 op_sel_hi:[0,0,1]",
            &[0xcc224001, 0x040e0500],
        ),
        &[([F1_5, F2_5, 0xabcd_3800], Ok(0x4440_3800))],
    ),
    (
        ("v_fma_mixlo_f16 v1, v0, v2, v3", &[0xcc210001, 0x040e0500]),
        &[
            ([0x3080_0000, F1, 0x3f80_1000], Ok(0x3f80_3c00)),
            ([0x3380_0000, F1, 0], Ok(0x0000_0001)),
            ([0x477f_e000, F1, 0x4180_0000], Ok(0x4180_7c00)),
            ([NAN, F1, 0], Err(float::NAN)),
            ([DENORMAL_FLOAT, F1, 0], Err(float::DENORMAL)),
        ],
    ),
    // 1 less a product, clamped: 0 for 1.5 (v0's high word) times 2.5, and
    // 0.75 for a half of a half.
    (
        (
            "v_fma_mixhi_f16 v1, v0, -v2, 1.0 op_sel:[1,0,0] op_sel_hi:[1,0,0] clamp",
            &[0xcc228801, 0x4bca0500],
        ),
        &[
            ([0x3e00_0000, F2_5, 0x1234_5678], Ok(0x0000_5678)),
            ([0x3800_0000, F0_5, 0x1234_5678], Ok(0x3a00_5678)),
        ],
    ),
    // The constant added, then the constant multiplied by.
    (
        (
            "v_fmaak_f32 v1, v0, v2, 0x3f000000",
            &[0x5a020500, 0x3f000000],
        ),
        &[([F1_5, F2_5, 0], Ok(0x4088_0000))],
    ),
    (
        (
            "v_fmamk_f32 v1, v0, 0x3f000000, v2",
            &[0x58020500, 0x3f000000],
        ),
        &[([F1_5, F2_5, 0], Ok(0x4050_0000))],
    ),
    // A zero times anything is +0, and the sum is one like another.
    (
        ("v_fma_legacy_f32 v1, v0, v2, v3", &[0xd5400001, 0x040e0500]),
        &[
            ([F1_5, F2_5, F0_5], Ok(0x4088_0000)),
            ([MINUS, NAN, F0_5], Ok(F0_5)),
            ([INFINITE, 0, MINUS], Ok(0)),
            ([0, F1, NAN], Err(float::NAN)),
            ([NAN, F1, 0], Err(float::NAN)),
        ],
    ),
    // Three single floats: 3.75, clamped to 1.
    (
        (
            "v_fma_mix_f32 v1, v0, v2, v3 clamp",
            &[0xcc208001, 0x040e0500],
        ),
        &[([F1_5, F2_5, 0], Ok(F1))],
    ),
    // log2 4, of -1, and of |-4| and 0.5 clamped.
    (
        ("v_log_f32_e32 v1, v0", &[0x7e024f00]),
        &[
            ([F4, 0, 0], Ok(0x4000_0000)),
            ([F1 | MINUS, 0, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_log_f32_e64 v1, |v0| clamp", &[0xd5a78101, 0x00000100]),
        &[([F4 | MINUS, 0, 0], Ok(F1)), ([F0_5, 0, 0], Ok(0))],
    ),
    // The sine of a quarter turn, of an infinity, and of half a turn and
    // its opposite's; the cosine of one turn and a half, clamped, and of an
    // eighth.
    (
        ("v_sin_f32_e32 v1, v0", &[0x7e026b00]),
        &[
            ([0x3e80_0000, 0, 0], Ok(F1)),
            ([float::INFINITY, 0, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_sin_f32_e64 v1, -v0", &[0xd5b50001, 0x20000100]),
        &[([0x3e80_0000, 0, 0], Ok(F1 | MINUS)), ([F0_5, 0, 0], Ok(0))],
    ),
    (
        ("v_cos_f32_e32 v1, v0", &[0x7e026d00]),
        &[([0x3e00_0000, 0, 0], Ok(0x3f35_04f3))],
    ),
    (
        ("v_cos_f32_e64 v1, |v0| clamp", &[0xd5b68101, 0x00000100]),
        &[([F1_5 | MINUS, 0, 0], Ok(0)), ([F1, 0, 0], Ok(F1))],
    ),
    (
        ("v_add_f32_e64 v1, v0, v2", &[0xd5030001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(F4))],
    ),
    (
        ("v_sub_f32_e64 v1, v0, v2", &[0xd5040001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(F1 | MINUS))],
    ),
    (
        ("v_subrev_f32_e64 v1, v0, v2", &[0xd5050001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(F1))],
    ),
    (
        ("v_mul_f32_e64 v1, v0, v2", &[0xd5080001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(0x4070_0000))],
    ),
    (
        ("v_min_f32_e64 v1, v0, v2", &[0xd50f0001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(F1_5))],
    ),
    (
        ("v_max_f32_e64 v1, v0, v2", &[0xd5100001, 0x00020500]),
        &[([F1_5, F2_5, 0], Ok(F2_5))],
    ),
    (
        ("v_fmac_f32_e64 v1, v0, v2", &[0xd52b0001, 0x00020500]),
        &[([F1_5, F2_5, F0_5], Ok(0x4088_0000))],
    ),
    (
        ("v_cvt_f32_i32_e64 v1, v0", &[0xd5850001, 0x00000100]),
        &[([0xffff_ffff, 0, 0], Ok(F1 | MINUS))],
    ),
    (
        ("v_cvt_f32_u32_e64 v1, v0", &[0xd5860001, 0x00000100]),
        &[([0xffff_ffff, 0, 0], Ok(0x4f80_0000))],
    ),
    (
        ("v_cvt_f32_ubyte0_e64 v1, v0", &[0xd5910001, 0x00000100]),
        &[([BYTES, 0, 0], Ok(0x437f_0000))],
    ),
    (
        ("v_cvt_f32_ubyte1_e64 v1, v0", &[0xd5920001, 0x00000100]),
        &[([BYTES, 0, 0], Ok(0x4208_0000))],
    ),
    (
        ("v_cvt_f32_ubyte2_e64 v1, v0", &[0xd5930001, 0x00000100]),
        &[([BYTES, 0, 0], Ok(0x424c_0000))],
    ),
    (
        ("v_cvt_f32_ubyte3_e64 v1, v0", &[0xd5940001, 0x00000100]),
        &[([BYTES, 0, 0], Ok(0x4288_0000))],
    ),
    (
        ("v_cvt_u32_f32_e64 v1, v0", &[0xd5870001, 0x00000100]),
        &[([F2_5, 0, 0], Ok(2))],
    ),
    (
        ("v_cvt_i32_f32_e64 v1, v0", &[0xd5880001, 0x00000100]),
        &[([F2_5 | MINUS, 0, 0], Ok(0xffff_fffe))],
    ),
    (
        ("v_fract_f32_e64 v1, v0", &[0xd5a00001, 0x00000100]),
        &[([F2_5, 0, 0], Ok(F0_5))],
    ),
    (
        ("v_trunc_f32_e64 v1, v0", &[0xd5a10001, 0x00000100]),
        &[([F2_5 | MINUS, 0, 0], Ok(0xc000_0000))],
    ),
    (
        ("v_ceil_f32_e64 v1, v0", &[0xd5a20001, 0x00000100]),
        &[([F2_5, 0, 0], Ok(0x4040_0000))],
    ),
    (
        ("v_rndne_f32_e64 v1, v0", &[0xd5a30001, 0x00000100]),
        &[([F2_5, 0, 0], Ok(0x4000_0000))],
    ),
    (
        ("v_floor_f32_e64 v1, v0", &[0xd5a40001, 0x00000100]),
        &[([F2_5 | MINUS, 0, 0], Ok(0xc040_0000))],
    ),
    (
        ("v_rcp_f32_e64 v1, v0", &[0xd5aa0001, 0x00000100]),
        &[([0x4000_0000, 0, 0], Ok(F0_5))],
    ),
    (
        ("v_rcp_iflag_f32_e64 v1, v0", &[0xd5ab0001, 0x00000100]),
        &[([F4, 0, 0], Ok(0x3e80_0000))],
    ),
    (
        ("v_rsq_f32_e64 v1, v0", &[0xd5ae0001, 0x00000100]),
        &[([F4, 0, 0], Ok(F0_5))],
    ),
    (
        ("v_sqrt_f32_e64 v1, v0", &[0xd5b30001, 0x00000100]),
        &[([F4, 0, 0], Ok(0x4000_0000))],
    ),
    (
        ("v_fma_f32 v1, v0, v2, v3", &[0xd54b0001, 0x040e0500]),
        &[
            ([F1_5, F2_5, F0_5], Ok(0x4088_0000)),
            // Rounded once: a product rounded first gives 0 for
            // (1 + 2^-23)^2 - (1 + 2^-22), which is 2^-46.
            ([0x3f80_0001, 0x3f80_0001, 0xbf80_0002], Ok(0x2880_0000)),
            ([F1, F1, DENORMAL_FLOAT], Err(float::DENORMAL)),
        ],
    ),
    (
        ("v_min3_f32 v1, v0, v2, v3", &[0xd5510001, 0x040e0500]),
        &[([F1_5, F2_5, F0_5], Ok(F0_5))],
    ),
    (
        ("v_max3_f32 v1, v0, v2, v3", &[0xd5540001, 0x040e0500]),
        &[([F1_5, F2_5, F0_5], Ok(F2_5))],
    ),
    (
        ("v_med3_f32 v1, v0, v2, v3", &[0xd5570001, 0x040e0500]),
        &[
            ([F1_5, F2_5, F0_5], Ok(F1_5)),
            ([F1_5, 0, MINUS], Err(float::SIGNED_ZERO)),
        ],
    ),
    // Source modifiers: the absolute value, then the negation.
    (
        ("v_add_f32_e64 v1, |v0|, v2", &[0xd5030101, 0x00020500]),
        &[([F1_5 | MINUS, F2_5, 0], Ok(F4))],
    ),
    (
        ("v_add_f32_e64 v1, v0, -v2", &[0xd5030001, 0x40020500]),
        &[([F1_5, F2_5, 0], Ok(F1 | MINUS))],
    ),
    (
        ("v_add_f32_e64 v1, -|v0|, -|v2|", &[0xd5030301, 0x60020500]),
        &[([F1_5, F2_5 | MINUS, 0], Ok(F4 | MINUS))],
    ),
    // 1.5 * 2.5 - 0.5 = 3.25.
    (
        ("v_fma_f32 v1, v0, v2, -|v3|", &[0xd54b0401, 0x840e0500]),
        &[([F1_5, F2_5, F0_5], Ok(0x4050_0000))],
    ),
    (
        ("v_floor_f32_e64 v1, -|v0|", &[0xd5a40101, 0x20000100]),
        &[([F2_5, 0, 0], Ok(0xc040_0000))],
    ),
    (
        ("v_cvt_i32_f32_e64 v1, -v0", &[0xd5880001, 0x20000100]),
        &[([F2_5, 0, 0], Ok(0xffff_fffe))],
    ),
    // A clamp to 0..1 comes last; a result of -0 has no established
    // clamp.
    (
        ("v_add_f32_e64 v1, v0, v2 clamp", &[0xd5038001, 0x00020500]),
        &[
            ([F1_5, F2_5, 0], Ok(F1)),
            ([F1_5 | MINUS, F2_5 | MINUS, 0], Ok(0)),
            ([0x3e80_0000, 0x3e80_0000, 0], Ok(F0_5)),
            ([F0_5, F0_5, 0], Ok(F1)),
            ([MINUS, MINUS, 0], Err(float::SIGNED_ZERO)),
            ([INFINITE, INFINITE | MINUS, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_mul_f32_e64 v1, v0, v2 clamp", &[0xd5088001, 0x00020500]),
        &[
            ([F1_5, F2_5, 0], Ok(F1)),
            ([0, F2_5 | MINUS, 0], Err(float::SIGNED_ZERO)),
        ],
    ),
    (
        ("v_max_f32_e64 v1, v0, v2 clamp", &[0xd5108001, 0x00020500]),
        &[
            ([F1_5, F2_5, 0], Ok(F1)),
            ([F1_5 | MINUS, F2_5 | MINUS, 0], Ok(0)),
            ([0, MINUS, 0], Err(float::SIGNED_ZERO)),
        ],
    ),
    (
        ("v_fma_f32 v1, v0, v2, v3 clamp", &[0xd54b8001, 0x040e0500]),
        &[([F1_5, F2_5, F0_5], Ok(F1))],
    ),
    (
        ("v_fmac_f32_e64 v1, v0, v2 clamp", &[0xd52b8001, 0x00020500]),
        &[([F1_5, F2_5 | MINUS, F0_5], Ok(0))],
    ),
    (
        ("v_cvt_f32_i32_e64 v1, v0 clamp", &[0xd5858001, 0x00000100]),
        &[
            ([5, 0, 0], Ok(F1)),
            ([1, 0, 0], Ok(F1)),
            ([0, 0, 0], Ok(0)),
            ([0xffff_ffff, 0, 0], Ok(0)),
        ],
    ),
    // The output modifier, before the clamp: a zero loses its sign, a result
    // past the largest float is an infinity, and halving stops at the
    // smallest normal, as every result does, and for an infinity.
    (
        ("v_add_f32_e64 v1, v0, v2 mul:2", &[0xd5030001, 0x08020500]),
        &[
            ([F1_5, F2_5, 0], Ok(0x4100_0000)),
            ([MINUS, MINUS, 0], Ok(0)),
            ([0x7f00_0000, 0, 0], Ok(INFINITE)),
            ([INFINITE | MINUS, F1, 0], Ok(INFINITE | MINUS)),
            ([NAN, F1, 0], Err(float::NAN)),
        ],
    ),
    (
        (
            "v_sub_f32_e64 v1, v0, -|v2| mul:4",
            &[0xd5040201, 0x50020500],
        ),
        &[([F1_5 | MINUS, F2_5, 0], Ok(0x4080_0000))],
    ),
    (
        (
            "v_add_f32_e64 v1, v0, v2 clamp mul:2",
            &[0xd5038001, 0x08020500],
        ),
        &[
            ([F0_5, 0x3e80_0000, 0], Ok(F1)),
            ([0x3e00_0000, 0x3e00_0000, 0], Ok(F0_5)),
            ([MINUS, MINUS, 0], Ok(0)),
        ],
    ),
    (
        ("v_max_f32_e64 v1, v0, v2 mul:4", &[0xd5100001, 0x10020500]),
        &[
            ([0x0080_0000, 0, 0], Ok(0x0180_0000)),
            ([0xff7f_ffff, 0xff7f_ffff, 0], Ok(INFINITE | MINUS)),
            ([MINUS, MINUS, 0], Ok(0)),
        ],
    ),
    // Halved to the smallest normal itself, and to the next float.
    (
        ("v_max_f32_e64 v1, v0, v2 div:2", &[0xd5100001, 0x18020500]),
        &[
            ([0x0100_0000, 0x8080_0000, 0], Err(float::DENORMAL)),
            ([0x0100_0001, 0x8080_0000, 0], Ok(0x0080_0001)),
        ],
    ),
    (
        ("v_mul_f32_e64 v1, v0, v2 div:2", &[0xd5080001, 0x18020500]),
        &[
            ([F1_5, F2_5, 0], Ok(0x3ff0_0000)),
            ([0x8100_0001, F1, 0], Ok(0x8080_0001)),
            ([0x0100_0000, F1, 0], Err(float::DENORMAL)),
            ([INFINITE, F1, 0], Err(float::HALVED_INFINITY)),
            ([0x7f00_0000, F2_5 | MINUS, 0], Err(float::HALVED_INFINITY)),
        ],
    ),
    (
        (
            "v_fma_f32 v1, v0, v2, v3 clamp mul:4",
            &[0xd54b8001, 0x140e0500],
        ),
        &[([F0_5, 0x3e80_0000, 0], Ok(F0_5))],
    ),
    (
        ("v_fmac_f32_e64 v1, v0, v2 div:2", &[0xd52b0001, 0x18020500]),
        &[([F1_5, F2_5, F0_5], Ok(0x4008_0000))],
    ),
    (
        ("v_cvt_f32_i32_e64 v1, v0 mul:2", &[0xd5850001, 0x08000100]),
        &[([3, 0, 0], Ok(0x40c0_0000)), ([0, 0, 0], Ok(0))],
    ),
    (
        ("v_rcp_f32_e64 v1, v0 div:2", &[0xd5aa0001, 0x18000100]),
        &[([F0_5, 0, 0], Ok(F1))],
    ),
    // Constants and scalars as sources: 1.0 + 2.5; 1.5 times VCC's low
    // dword, and plus it; the median of a value, 0 and 1.0.
    (
        ("v_add_f32_e64 v1, 1.0, v2", &[0xd5030001, 0x000204f2]),
        &[([0, F2_5, 0], Ok(0x4060_0000))],
    ),
    (
        ("v_fma_f32 v1, v0, vcc_lo, v3", &[0xd54b0001, 0x040cd500]),
        &[([F1_5, 0, F0_5], Ok(0x4088_0000))],
    ),
    (
        ("v_fma_f32 v1, v0, v2, vcc_lo", &[0xd54b0001, 0x01aa0500]),
        &[([F1_5, F2_5, 0], Ok(0x40c8_0000))],
    ),
    (
        ("v_med3_f32 v1, v0, 0, 1.0", &[0xd5570001, 0x03c90100]),
        &[
            ([F1_5, 0, 0], Ok(F1)),
            ([F1_5 | MINUS, 0, 0], Ok(0)),
            ([F0_5, 0, 0], Ok(F0_5)),
        ],
    ),
    // Half floats: each from its source's low word, which is all that is
    // read, into the low word of v1, whose high word is kept.
    // 1.5 + 2.5; 2048 + 1 and 2050 + 1, each half way between two; two
    // denormals; past the largest.
    (
        ("v_add_f16_e32 v1, v0, v2", &[0x64020500]),
        &[
            ([0xffff_3e00, 0x7e00_4100, 0xabcd_ffff], Ok(0xabcd_4400)),
            ([0x6800, 0x3c00, 0], Ok(0x6800)),
            ([0x6801, 0x3c00, 0], Ok(0x6802)),
            ([1, 1, 0], Ok(2)),
            ([0x7bff, 0x7bff, 0], Ok(0x7c00)),
            ([0x3e00, 0xbe00, 0], Ok(0)),
            ([0x8000, 0x8000, 0], Ok(0x8000)),
            ([0x7c00, 0xfc00, 0], Err(float::NAN)),
            ([0x7e00, 0x3c00, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_sub_f16_e32 v1, v0, v2", &[0x66020500]),
        &[([0x4100, 0x3e00, 0xabcd_0000], Ok(0xabcd_3c00))],
    ),
    // 1.5 * 2.5; 1.5 of the least denormal, half way, and its half.
    (
        ("v_mul_f16_e32 v1, v0, v2", &[0x6a020500]),
        &[
            ([0x3e00, 0x4100, 0xabcd_0000], Ok(0xabcd_4380)),
            ([3, 0x3800, 0], Ok(2)),
            ([1, 0x3800, 0], Ok(0)),
            ([0, 0x7c00, 0], Err(float::NAN)),
        ],
    ),
    // 1.5 * 2.5 + 0.5, the 0.5 from the destination's low word.
    (
        ("v_fmac_f16_e32 v1, v0, v2", &[0x6c020500]),
        &[([0x3e00, 0x4100, 0xabcd_3800], Ok(0xabcd_4440))],
    ),
    (
        ("v_min_f16_e32 v1, v0, v2", &[0x74020500]),
        &[
            ([0x3e00, 0x4100, 0], Ok(0x3e00)),
            ([0, 0x8000, 0], Err(float::SIGNED_ZERO)),
        ],
    ),
    (
        ("v_max_f16_e32 v1, v0, v2", &[0x72020500]),
        &[([0x3e00, 0x4100, 0], Ok(0x4100))],
    ),
    (
        ("v_trunc_f16_e32 v1, v0", &[0x7e02bb00]),
        &[([0xc100, 0, 0xabcd_0000], Ok(0xabcd_c000))],
    ),
    // 1 / 3; the root of 2; 2^0.5; the sine and the cosine of an eighth and a
    // half turn.
    (
        ("v_rcp_f16_e32 v1, v0", &[0x7e02a900]),
        &[([0x4200, 0, 0], Ok(0x3555))],
    ),
    (
        ("v_sqrt_f16_e32 v1, v0", &[0x7e02ab00]),
        &[
            ([0x4000, 0, 0], Ok(0x3da8)),
            ([0xbc00, 0, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_exp_f16_e32 v1, v0", &[0x7e02b100]),
        &[
            ([0x3800, 0, 0], Ok(0x3da8)),
            ([0x7bff, 0, 0], Ok(0x7c00)),
            ([0x7e00, 0, 0], Err(float::NAN)),
        ],
    ),
    (
        ("v_sin_f16_e32 v1, v0", &[0x7e02c100]),
        &[([0x3000, 0, 0], Ok(0x39a8))],
    ),
    (
        ("v_cos_f16_e32 v1, v0", &[0x7e02c300]),
        &[([0x3800, 0, 0], Ok(0xbc00))],
    ),
    // Clamped, with a neg and an abs; an inline constant as a half float.
    (
        (
            "v_add_f16_e64 v1, -v0, |v2| clamp",
            &[0xd5328201, 0x20020500],
        ),
        &[
            ([0xb400, 0xb800, 0xabcd_0000], Ok(0xabcd_3a00)),
            ([0x3c00, 0x3800, 0], Ok(0)),
            ([0xc000, 0x3c00, 0], Ok(0x3c00)),
        ],
    ),
    (
        ("v_mul_f16_e64 v1, v0, 2.0", &[0xd5350001, 0x0001e900]),
        &[([0x3e00, 0, 0], Ok(0x4200))],
    ),
    (
        ("v_sub_f16_e64 v1, 1.0, v0", &[0xd5330001, 0x000200f2]),
        &[([0x3400, 0, 0], Ok(0x3a00))],
    ),
    (
        (
            "v_max_f16_e64 v1, v0, 0x4100",
            &[0xd5390001, 0x0001ff00, 0x00004100],
        ),
        &[([0x3e00, 0, 0], Ok(0x4100))],
    ),
    // A sum just below the middle of two half floats, which a single float
    // takes for the middle; then each source's word, and the result's, by
    // op_sel: 1.5 * -2.5 + 4.
    (
        ("v_fma_f16 v1, v0, v2, v3", &[0xd74b0001, 0x040e0500]),
        &[([0x1001, 0x3bfe, 0xabcd_3c01], Ok(0xabcd_3c01))],
    ),
    (
        (
            "v_fma_f16 v1, v0, -v2, |v3| op_sel:[1,0,1,1]",
            &[0xd74b6c01, 0x440e0500],
        ),
        &[([0x3e00_ffff, 0xffff_4100, 0xc400_1234], Ok(0x3400_1234))],
    ),
    // Words by SDWA: the result's high one, the rest kept; its low one over
    // zeros, a whole dword's low word read.
    (
        (
            "v_add_f16_sdwa v1, v0, v2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_0",
            &[0x640204f9, 0x04051500],
        ),
        &[([0x3e00_ffff, 0xffff_4100, 0xabcd_1234], Ok(0x4400_1234))],
    ),
    (
        (
            "v_mul_f16_sdwa v1, -v0, |v2| dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_1",
            &[0x6a0204f9, 0x25160400],
        ),
        &[([0xffff_3e00, 0xc100_ffff, UNTOUCHED], Ok(0xc380))],
    ),
    (
        (
            "v_rcp_f16_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1",
            &[0x7e02a8f9, 0x00051500],
        ),
        &[([0x4000_ffff, 0, 0xabcd_1234], Ok(0x3800_1234))],
    ),
    // A constant second source, which only SDWA gives this encoding.
    (
        (
            "v_add_f16_sdwa v1, v0, 1.0 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:DWORD",
            &[0x6403e4f9, 0x86051400],
        ),
        &[([0x3e00_ffff, 0, 0xabcd_1234], Ok(0xabcd_4100))],
    ),
    // Packed: 1.5 + 2.5 over 1 + 2; then by op_sel and the negs, 1.5 - 2 in
    // the low word and 2.5 - 1 in the high one.
    (
        ("v_pk_add_f16 v1, v0, v2", &[0xcc0f4001, 0x18020500]),
        &[
            ([0x3e00_3c00, 0x4100_4000, UNTOUCHED], Ok(0x4400_4200)),
            ([0x3e00_7e00, 0x4100_4000, 0], Err(float::NAN)),
            ([0x7e00_3c00, 0x4100_4000, 0], Err(float::NAN)),
        ],
    ),
    (
        (
            "v_pk_add_f16 v1, v0, v2 op_sel:[1,0] op_sel_hi:[0,1] neg_lo:[0,1] neg_hi:[1,0]",
            &[0xcc0f4901, 0x50020500],
        ),
        &[([0x3e00_3c00, 0x4100_4000, 0], Ok(0x3e00_b800))],
    ),
    (
        ("v_pk_mul_f16 v1, v0, v2", &[0xcc104001, 0x18020500]),
        &[([0x3e00_3c00, 0x4100_4000, 0], Ok(0x4380_4000))],
    ),
    (
        (
            "v_pk_mul_f16 v1, v0, 2.0 op_sel_hi:[1,0]",
            &[0xcc104001, 0x0801e900],
        ),
        &[([0x3e00_3c00, 0, 0], Ok(0x4200_4000))],
    ),
    (
        ("v_pk_fma_f16 v1, v0, v2, v3", &[0xcc0e4001, 0x1c0e0500]),
        &[
            ([0x3e00_3c00, 0x4100_4000, 0x3800_b800], Ok(0x4440_3e00)),
            ([0x3c00_1001, 0x3c00_3bfe, 0x3c00_3c01], Ok(0x4000_3c01)),
        ],
    ),
    (
        (
            "v_pk_fma_f16 v1, v0, v2, v3 clamp",
            &[0xcc0ec001, 0x1c0e0500],
        ),
        &[([0x3e00_3c00, 0x4100_4000, 0xc400_b800], Ok(0x0000_3c00))],
    ),
    (
        ("v_pk_min_f16 v1, v0, v2", &[0xcc114001, 0x18020500]),
        &[([0x3e00_4200, 0x4100_4000, 0], Ok(0x3e00_4000))],
    ),
    (
        ("v_pk_max_f16 v1, v0, v2", &[0xcc124001, 0x18020500]),
        &[([0x3e00_4200, 0x4100_4000, 0], Ok(0x4100_4200))],
    ),
];

/// The lanes the float cases run in, one of each half.
const FLOAT_LANES: [usize; 2] = [3, 40];

/// A wave with lane `lane` alone active and `values` in it: v0, v2 and
/// v3, and the third in v1 too.
fn float_wave(lane: usize, [a, b, c]: [u32; 3]) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 1 << lane;
    wave.vcc = u64::from(VCC_FLOAT);
    set_pair(&mut wave, 4, UNTOUCHED_PAIR);
    for reg in 0..4 {
        fill(&mut wave, reg, |_| UNTOUCHED);
    }
    for (reg, value) in [(0, a), (2, b), (3, c), (1, c)] {
        wave.set_vgpr(reg, lane, value);
    }
    wave
}

#[test]
fn every_float_opcode_gives_the_ieee_result_or_its_refusal() {
    for (line, cases) in FLOAT_CASES {
        for (values, want) in *cases {
            for lane in FLOAT_LANES {
                let mut wave = float_wave(lane, *values);
                let before = snapshot(&wave);
                let ran = run(&mut wave, &[*line, ENDPGM]);
                let at = format!("{} {values:#010x?} lane {lane}", line.0);
                match want {
                    Ok(result) => {
                        ran.unwrap_or_else(|e| panic!("{at}: {e}"));
                        expect(&wave, 1, |l| if l == lane { *result } else { UNTOUCHED });
                    }
                    Err(why) => {
                        assert_eq!(refusal(ran), *why, "{at}");
                        assert!(snapshot(&wave) == before, "{at}: wrote");
                    }
                }
            }
        }
    }
}

/// Every single-float compare, in the order of the conditions' numbers:
/// `v_cmp` to VCC, `v_cmpx`, `v_cmp` to s[4:5] and `v_cmpx` as VOP3.
const FLOAT_COMPARES: [Line; 64] = [
    ("v_cmp_f_f32_e32 vcc, v0, v2", &[0x7c000500]),
    ("v_cmp_lt_f32_e32 vcc, v0, v2", &[0x7c020500]),
    ("v_cmp_eq_f32_e32 vcc, v0, v2", &[0x7c040500]),
    ("v_cmp_le_f32_e32 vcc, v0, v2", &[0x7c060500]),
    ("v_cmp_gt_f32_e32 vcc, v0, v2", &[0x7c080500]),
    ("v_cmp_lg_f32_e32 vcc, v0, v2", &[0x7c0a0500]),
    ("v_cmp_ge_f32_e32 vcc, v0, v2", &[0x7c0c0500]),
    ("v_cmp_o_f32_e32 vcc, v0, v2", &[0x7c0e0500]),
    ("v_cmp_u_f32_e32 vcc, v0, v2", &[0x7c100500]),
    ("v_cmp_nge_f32_e32 vcc, v0, v2", &[0x7c120500]),
    ("v_cmp_nlg_f32_e32 vcc, v0, v2", &[0x7c140500]),
    ("v_cmp_ngt_f32_e32 vcc, v0, v2", &[0x7c160500]),
    ("v_cmp_nle_f32_e32 vcc, v0, v2", &[0x7c180500]),
    ("v_cmp_neq_f32_e32 vcc, v0, v2", &[0x7c1a0500]),
    ("v_cmp_nlt_f32_e32 vcc, v0, v2", &[0x7c1c0500]),
    ("v_cmp_tru_f32_e32 vcc, v0, v2", &[0x7c1e0500]),
    ("v_cmpx_f_f32_e32 v0, v2", &[0x7c200500]),
    ("v_cmpx_lt_f32_e32 v0, v2", &[0x7c220500]),
    ("v_cmpx_eq_f32_e32 v0, v2", &[0x7c240500]),
    ("v_cmpx_le_f32_e32 v0, v2", &[0x7c260500]),
    ("v_cmpx_gt_f32_e32 v0, v2", &[0x7c280500]),
    ("v_cmpx_lg_f32_e32 v0, v2", &[0x7c2a0500]),
    ("v_cmpx_ge_f32_e32 v0, v2", &[0x7c2c0500]),
    ("v_cmpx_o_f32_e32 v0, v2", &[0x7c2e0500]),
    ("v_cmpx_u_f32_e32 v0, v2", &[0x7c300500]),
    ("v_cmpx_nge_f32_e32 v0, v2", &[0x7c320500]),
    ("v_cmpx_nlg_f32_e32 v0, v2", &[0x7c340500]),
    ("v_cmpx_ngt_f32_e32 v0, v2", &[0x7c360500]),
    ("v_cmpx_nle_f32_e32 v0, v2", &[0x7c380500]),
    ("v_cmpx_neq_f32_e32 v0, v2", &[0x7c3a0500]),
    ("v_cmpx_nlt_f32_e32 v0, v2", &[0x7c3c0500]),
    ("v_cmpx_tru_f32_e32 v0, v2", &[0x7c3e0500]),
    ("v_cmp_f_f32_e64 s[4:5], v0, v2", &[0xd4000004, 0x00020500]),
    ("v_cmp_lt_f32_e64 s[4:5], v0, v2", &[0xd4010004, 0x00020500]),
    ("v_cmp_eq_f32_e64 s[4:5], v0, v2", &[0xd4020004, 0x00020500]),
    ("v_cmp_le_f32_e64 s[4:5], v0, v2", &[0xd4030004, 0x00020500]),
    ("v_cmp_gt_f32_e64 s[4:5], v0, v2", &[0xd4040004, 0x00020500]),
    ("v_cmp_lg_f32_e64 s[4:5], v0, v2", &[0xd4050004, 0x00020500]),
    ("v_cmp_ge_f32_e64 s[4:5], v0, v2", &[0xd4060004, 0x00020500]),
    ("v_cmp_o_f32_e64 s[4:5], v0, v2", &[0xd4070004, 0x00020500]),
    ("v_cmp_u_f32_e64 s[4:5], v0, v2", &[0xd4080004, 0x00020500]),
    (
        "v_cmp_nge_f32_e64 s[4:5], v0, v2",
        &[0xd4090004, 0x00020500],
    ),
    (
        "v_cmp_nlg_f32_e64 s[4:5], v0, v2",
        &[0xd40a0004, 0x00020500],
    ),
    (
        "v_cmp_ngt_f32_e64 s[4:5], v0, v2",
        &[0xd40b0004, 0x00020500],
    ),
    (
        "v_cmp_nle_f32_e64 s[4:5], v0, v2",
        &[0xd40c0004, 0x00020500],
    ),
    (
        "v_cmp_neq_f32_e64 s[4:5], v0, v2",
        &[0xd40d0004, 0x00020500],
    ),
    (
        "v_cmp_nlt_f32_e64 s[4:5], v0, v2",
        &[0xd40e0004, 0x00020500],
    ),
    (
        "v_cmp_tru_f32_e64 s[4:5], v0, v2",
        &[0xd40f0004, 0x00020500],
    ),
    ("v_cmpx_f_f32_e64 v0, v2", &[0xd410007e, 0x00020500]),
    ("v_cmpx_lt_f32_e64 v0, v2", &[0xd411007e, 0x00020500]),
    ("v_cmpx_eq_f32_e64 v0, v2", &[0xd412007e, 0x00020500]),
    ("v_cmpx_le_f32_e64 v0, v2", &[0xd413007e, 0x00020500]),
    ("v_cmpx_gt_f32_e64 v0, v2", &[0xd414007e, 0x00020500]),
    ("v_cmpx_lg_f32_e64 v0, v2", &[0xd415007e, 0x00020500]),
    ("v_cmpx_ge_f32_e64 v0, v2", &[0xd416007e, 0x00020500]),
    ("v_cmpx_o_f32_e64 v0, v2", &[0xd417007e, 0x00020500]),
    ("v_cmpx_u_f32_e64 v0, v2", &[0xd418007e, 0x00020500]),
    ("v_cmpx_nge_f32_e64 v0, v2", &[0xd419007e, 0x00020500]),
    ("v_cmpx_nlg_f32_e64 v0, v2", &[0xd41a007e, 0x00020500]),
    ("v_cmpx_ngt_f32_e64 v0, v2", &[0xd41b007e, 0x00020500]),
    ("v_cmpx_nle_f32_e64 v0, v2", &[0xd41c007e, 0x00020500]),
    ("v_cmpx_neq_f32_e64 v0, v2", &[0xd41d007e, 0x00020500]),
    ("v_cmpx_nlt_f32_e64 v0, v2", &[0xd41e007e, 0x00020500]),
    ("v_cmpx_tru_f32_e64 v0, v2", &[0xd41f007e, 0x00020500]),
];

/// The relations of the ISA's condition numbers: bit 0 less, bit 1 equal,
/// bit 2 greater, bit 3 unordered.
const LESS: usize = 1;
const EQUAL: usize = 2;
const GREATER: usize = 4;
const UNORDERED: usize = 8;

/// Values of v0 and v2 with the relation they have, worked out by hand.
const RELATED: [(u32, u32, usize); 8] = [
    (F1_5, F2_5, LESS),
    (F2_5 | MINUS, F1_5 | MINUS, LESS),
    (F2_5, F2_5, EQUAL),
    (0, MINUS, EQUAL),
    (F2_5, F1_5, GREATER),
    (INFINITE, F1, GREATER),
    (NAN, F1, UNORDERED),
    (F1, NAN | MINUS, UNORDERED),
];

#[test]
fn every_float_compare_holds_for_the_relations_of_its_number() {
    let conditions = float::COMPARES.len();
    for (index, line) in FLOAT_COMPARES.into_iter().enumerate() {
        let number = index % conditions;
        let name = base_name(line.0.split_whitespace().next().unwrap());
        let condition = float::COMPARES[number];
        assert!(name.ends_with(&format!("_{condition}")), "{name}");
        for (a, b, relation) in RELATED {
            for lane in FLOAT_LANES {
                let mut wave = float_wave(lane, [a, b, 0]);
                // An inactive lane with the opposite answer is not read.
                let other = (lane + 1) % LANES;
                wave.set_vgpr(0, other, if relation == UNORDERED { F1 } else { NAN });
                wave.set_vgpr(2, other, F1);
                run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
                let holds = u64::from(number & relation != 0) << lane;
                let (mut vcc, mut exec, mut s4) = (u64::from(VCC_FLOAT), 1 << lane, UNTOUCHED_PAIR);
                match index / conditions {
                    0 => vcc = holds,
                    2 => s4 = holds,
                    _ => exec = holds,
                }
                let at = format!("{} {a:#x} {b:#x} lane {lane}", line.0);
                assert_eq!(wave.vcc, vcc, "{at}: VCC");
                assert_eq!(wave.exec, exec, "{at}: EXEC");
                assert_eq!(pair(&wave, 4), s4, "{at}: s[4:5]");
            }
        }
        // A denormal is refused by every condition that reads its
        // sources: all but the first and the last.
        for values in [[DENORMAL_FLOAT, F1, 0], [F1, 1 | MINUS, 0]] {
            let mut wave = float_wave(FLOAT_LANES[1], values);
            let before = snapshot(&wave);
            let ran = run(&mut wave, &[line, ENDPGM]);
            if number == 0 || number == conditions - 1 {
                ran.unwrap_or_else(|e| panic!("{}: {e}", line.0));
            } else {
                assert_eq!(refusal(ran), float::DENORMAL, "{}", line.0);
                assert!(snapshot(&wave) == before, "{}: wrote", line.0);
            }
        }
    }
}

const CMP_LT_ABS_NEG: Line = (
    "v_cmp_lt_f32_e64 s[4:5], |v0|, -v2",
    &[0xd4010104, 0x40020500],
);

#[test]
fn a_float_compare_reads_its_sources_with_their_modifiers() {
    // |-1.5| < -(-2.5), and 1.5 is not below -2.5.
    for (a, b, holds) in [(F1_5 | MINUS, F2_5 | MINUS, 1), (F1_5, F2_5, 0)] {
        let mut wave = float_wave(3, [a, b, 0]);
        run(&mut wave, &[CMP_LT_ABS_NEG, ENDPGM]).unwrap();
        assert_eq!(pair(&wave, 4), holds << 3, "{a:#x} {b:#x}");
    }
}

/// What this proves: a compare of half floats reads each source's low word, or
/// the one SDWA names, with its abs and neg, and holds as the same one of the
/// single floats they are does.
#[test]
fn a_compare_of_half_floats_is_that_of_their_single_floats() {
    type Relation = fn(f32, f32) -> bool;
    let plain: [(Line, Relation); 6] = [
        (("v_cmp_lt_f16_e32 vcc, v0, v2", &[0x7d920500]), |a, b| {
            a < b
        }),
        (("v_cmp_eq_f16_e32 vcc, v0, v2", &[0x7d940500]), |a, b| {
            a == b
        }),
        (("v_cmp_le_f16_e32 vcc, v0, v2", &[0x7d960500]), |a, b| {
            a <= b
        }),
        (("v_cmp_gt_f16_e32 vcc, v0, v2", &[0x7d980500]), |a, b| {
            a > b
        }),
        (("v_cmp_neq_f16_e32 vcc, v0, v2", &[0x7dda0500]), |a, b| {
            a != b
        }),
        (("v_cmpx_gt_f16_e32 v0, v2", &[0x7db80500]), |a, b| a > b),
    ];
    // Denormals, zeros of both signs, a NaN, an infinity.
    let values = [0x3e00, 0x4100, 0xbe00, 0, 0x8000, 1, 2, 0x7e00, 0x7c00];
    let pairs = values.iter().flat_map(|a| values.map(|b| (*a, b)));
    for (a, b) in pairs {
        for (line, relation) in plain {
            for lane in FLOAT_LANES {
                let mut wave = float_wave(lane, [a | 0x7e00_0000, b | 0x1234_0000, 0]);
                run(&mut wave, &[line, ENDPGM]).unwrap();
                let held = match line.0.starts_with("v_cmpx") {
                    true => wave.exec,
                    false => wave.vcc,
                };
                let single = |half| f32::from_bits(crate::vector::widened(half));
                let holds = relation(single(a), single(b));
                let at = format!("{} of {a:#x}, {b:#x}", line.0);
                assert_eq!(held, u64::from(holds) << lane, "{at}");
            }
        }
    }
    let ran = |line: Line, a: u32, b: u32| {
        let mut wave = float_wave(3, [a, b, 0]);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        (pair(&wave, 4) >> 3 & 1, wave.vcc >> 3 & 1)
    };
    let modified: Line = (
        "v_cmp_lt_f16_e64 s[4:5], |v0|, -v2",
        &[0xd4c90104, 0x40020500],
    );
    assert_eq!(ran(modified, 0xbe00, 0xc100).0, 1);
    assert_eq!(ran(modified, 0x3e00, 0x4100).0, 0);
    let one: Line = (
        "v_cmp_gt_f16_e64 s[4:5], v0, 1.0",
        &[0xd4cc0004, 0x0001e500],
    );
    assert_eq!([0x3c01, 0x3c00].map(|a| ran(one, a, 0).0), [1, 0]);
    let words: Line = (
        "v_cmp_eq_f16_sdwa vcc, v0, v2 src0_sel:WORD_1 src1_sel:WORD_1",
        &[0x7d9404f9, 0x05050000],
    );
    assert_eq!(ran(words, 0x3e00_0001, 0x3e00_0002).1, 1);
    assert_eq!(ran(words, 0x3e00_0001, 0x4100_0001).1, 0);
    let constant: Line = (
        "v_cmp_gt_f16_sdwa vcc, v0, 1.0 src0_sel:WORD_1 src1_sel:DWORD",
        &[0x7d99e4f9, 0x86050000],
    );
    assert_eq!(
        [0x3c01_0000, 0x3c00_ffff].map(|a| ran(constant, a, 0).1),
        [1, 0]
    );
}

/// What this proves: each half-float result is rounded as the wave's mode says,
/// a packed one in both words, and from the sum itself: 2048 less 2^-24 is
/// below 2048 toward zero, though it is 2048 as a single float.
#[test]
fn half_float_arithmetic_rounds_as_the_waves_mode_says() {
    let add: Line = ("v_add_f16_e32 v1, v0, v2", &[0x64020500]);
    let packed: Line = ("v_pk_fma_f16 v1, v0, v2, v3", &[0xcc0e4001, 0x1c0e0500]);
    for (line, values, nearest, toward_zero) in [
        (add, [0x6800, 0x8001, 0], 0x6800, 0x67ff),
        (add, [0x7bff, 0x7bff, 0], 0x7c00, 0x7bff),
        (
            packed,
            [0x6800_3e01, 0x3c00_3e01, 0x8001_0000],
            0x6800_4082,
            0x67ff_4081,
        ),
    ] {
        let mut wave = float_wave(3, values);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(1, 3), nearest, "{}", line.0);
        let mut wave = float_wave(3, values);
        run(&mut wave, &[SETREG_HALF_ROUND, line, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(1, 3), toward_zero, "{}", line.0);
    }
}

// --- The class of a float, compares with SDWA, shifts of 64 bits --------------

/// A single float of each class, by its bit of `v_cmp_class_f32`'s source 1.
const OF_CLASSES: [u32; 10] = [
    0xff80_0001,
    0x7fc0_0000,
    INFINITE | MINUS,
    F1_5 | MINUS,
    1 | MINUS,
    MINUS,
    0,
    DENORMAL_FLOAT,
    0x0080_0000,
    INFINITE,
];

/// The test in each encoding, and where each leaves its mask.
const CLASS_TESTS: [(Line, MaskTo); 4] = [
    (
        ("v_cmp_class_f32_e32 vcc, v0, v2", &[0x7d100500]),
        MaskTo::Vcc,
    ),
    (
        (
            "v_cmp_class_f32_e64 s[4:5], v0, v2",
            &[0xd4880004, 0x00020500],
        ),
        MaskTo::S4,
    ),
    (("v_cmpx_class_f32_e32 v0, v2", &[0x7d300500]), MaskTo::Exec),
    (
        ("v_cmpx_class_f32_e64 v0, v2", &[0xd498007e, 0x00020500]),
        MaskTo::Exec,
    ),
];

/// The lane mask `to` names after `line` runs in [`float_wave`] on `values`.
fn mask_after(line: Line, to: MaskTo, values: [u32; 3]) -> Result<u64, Refusal> {
    const LANE: usize = 37;
    let mut wave = float_wave(LANE, values);
    run(&mut wave, &[line, ENDPGM]).map_err(|e| refusal(Err(e)))?;
    Ok(match to {
        MaskTo::Vcc => wave.vcc,
        MaskTo::Exec => wave.exec,
        MaskTo::S4 => pair(&wave, 4),
    } >> LANE)
}

#[test]
fn a_float_is_of_the_one_class_it_is_and_a_denormal_of_none_told_from_a_zero() {
    for (line, to) in CLASS_TESTS {
        for (class, bits) in OF_CLASSES.into_iter().enumerate() {
            let at = format!("{} {bits:#x}", line.0);
            let of = |classes: u32| mask_after(line, to, [bits, classes, 0]);
            // A denormal's bit and the zero's of its sign.
            let zero = match class {
                4 => 5,
                7 => 6,
                _ => class,
            };
            if zero != class {
                assert_eq!(of(1 << class), Err(float::DENORMAL), "{at}");
                assert_eq!(of(1 << zero), Err(float::DENORMAL), "{at}");
            }
            let own = 1 << class | 1 << zero;
            assert_eq!(of(own), Ok(1), "{at}");
            // Every other class, and the bits above, which name none.
            assert_eq!(of(!own), Ok(0), "{at}");
        }
    }
    // A literal: a signalling NaN, and an infinity and a zero of each sign.
    const SOME: u32 = 0x265;
    let some = (
        "v_cmp_class_f32_e64 s[4:5], v0, 0x265",
        &[0xd4880004, 0x0001ff00, 0x00000265][..],
    );
    for (class, bits) in OF_CLASSES.into_iter().enumerate() {
        let want = match class {
            4 | 7 => Err(float::DENORMAL),
            _ => Ok(u64::from(SOME >> class & 1)),
        };
        assert_eq!(mask_after(some, MaskTo::S4, [bits, 0, 0]), want, "{class}");
    }
    // The modifiers act on the sign.
    let not = (
        "v_cmp_class_f32_e64 s[4:5], -v0, v2",
        &[0xd4880004, 0x20020500][..],
    );
    let size = (
        "v_cmp_class_f32_e64 s[4:5], |v0|, v2",
        &[0xd4880104, 0x00020500][..],
    );
    for (line, bits, class) in [
        (not, INFINITE, 2),
        (not, MINUS, 6),
        (size, INFINITE | MINUS, 9),
        (size, 0xffc0_0000, 1),
    ] {
        let got = mask_after(line, MaskTo::S4, [bits, 1 << class, 0]);
        assert_eq!(got, Ok(1), "{} {bits:#x}", line.0);
    }
}

/// Compares with SDWA, where each leaves its mask, and values of v0 and v2
/// with what it says of them, worked out by hand from the selects.
type SdwaCompare = (Line, MaskTo, &'static [(u32, u32, u64)]);
const SDWA_COMPARES: [SdwaCompare; 7] = [
    (
        (
            "v_cmp_eq_u32_sdwa vcc, v0, v2 src0_sel:BYTE_1 src1_sel:DWORD",
            &[0x7d8404f9, 0x06010000],
        ),
        MaskTo::Vcc,
        &[(0xf1e2_d3c4, 0xd3, 1), (0xf1e2_d3c4, 0xd3c4, 0)],
    ),
    (
        (
            "v_cmp_eq_u32_sdwa s[4:5], v0, v2 src0_sel:WORD_0 src1_sel:BYTE_0",
            &[0x7d8404f9, 0x00048400],
        ),
        MaskTo::S4,
        &[(0x1234_00c4, 0x8070_60c4, 1), (0x1234_01c4, 0xc4, 0)],
    ),
    // -128 is below 1, and 127 is not.
    (
        (
            "v_cmp_lt_i32_sdwa vcc, sext(v0), sext(v2) src0_sel:BYTE_0 src1_sel:WORD_1",
            &[0x7d0204f9, 0x0d080000],
        ),
        MaskTo::Vcc,
        &[(0x80, 0x0001_0000, 1), (0x7f, 0x0001_0000, 0)],
    ),
    (
        (
            "v_cmpx_ne_u32_sdwa v0, v2 src0_sel:BYTE_0 src1_sel:DWORD",
            &[0x7daa04f9, 0x06000000],
        ),
        MaskTo::Exec,
        &[(0x1234_0005, 5, 0), (0x1234_0005, 0x1234_0005, 1)],
    ),
    (
        (
            "v_cmpx_eq_u32_sdwa 0, v0 src0_sel:DWORD src1_sel:BYTE_3",
            &[0x7da400f9, 0x03860080],
        ),
        MaskTo::Exec,
        &[(0x00ff_ffff, 0, 1), (0x0100_0000, 0, 0)],
    ),
    (
        (
            "v_cmp_eq_u16_sdwa s[4:5], v0, v2 src0_sel:WORD_1 src1_sel:BYTE_1",
            &[0x7d5404f9, 0x01058400],
        ),
        MaskTo::S4,
        &[(0x0012_9999, 0x9999_1299, 1), (0x0112_9999, 0x9999_1299, 0)],
    ),
    (
        (
            "v_cmp_lt_i16_sdwa vcc, sext(v0), v2 src0_sel:BYTE_0 src1_sel:WORD_1",
            &[0x7d1204f9, 0x05080000],
        ),
        MaskTo::Vcc,
        &[(0x80, 0xff81_0000, 1), (0x80, 0xff80_0000, 0), (0x7f, 0, 0)],
    ),
];

#[test]
fn a_compare_reads_the_fields_sdwa_selects() {
    for (line, to, cases) in SDWA_COMPARES {
        for &(a, b, holds) in cases {
            let got = mask_after(line, to, [a, b, 0]);
            assert_eq!(got, Ok(holds), "{} {a:#x} {b:#x}", line.0);
        }
    }
}

// --- The integer compares of 16 and of 64 bits ------------------------------

/// The compares of v0 and v2 as 16-bit integers.
const WORD_COMPARES: [Line; 12] = [
    ("v_cmp_lt_i16_e32 vcc, v0, v2", &[0x7d120500]),
    ("v_cmp_eq_i16_e32 vcc, v0, v2", &[0x7d140500]),
    ("v_cmp_le_i16_e32 vcc, v0, v2", &[0x7d160500]),
    ("v_cmp_gt_i16_e32 vcc, v0, v2", &[0x7d180500]),
    ("v_cmp_ne_i16_e32 vcc, v0, v2", &[0x7d1a0500]),
    ("v_cmp_ge_i16_e32 vcc, v0, v2", &[0x7d1c0500]),
    ("v_cmp_lt_u16_e32 vcc, v0, v2", &[0x7d520500]),
    ("v_cmp_eq_u16_e32 vcc, v0, v2", &[0x7d540500]),
    ("v_cmp_le_u16_e32 vcc, v0, v2", &[0x7d560500]),
    ("v_cmp_gt_u16_e32 vcc, v0, v2", &[0x7d580500]),
    ("v_cmp_ne_u16_e32 vcc, v0, v2", &[0x7d5a0500]),
    ("v_cmp_ge_u16_e32 vcc, v0, v2", &[0x7d5c0500]),
];

/// The compares of v[0:1] and v[2:3] as 64-bit integers.
const WIDE_COMPARES: [Line; 16] = [
    ("v_cmp_f_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d400500]),
    ("v_cmp_lt_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d420500]),
    ("v_cmp_eq_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d440500]),
    ("v_cmp_le_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d460500]),
    ("v_cmp_gt_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d480500]),
    ("v_cmp_ne_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d4a0500]),
    ("v_cmp_ge_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d4c0500]),
    ("v_cmp_t_i64_e32 vcc, v[0:1], v[2:3]", &[0x7d4e0500]),
    ("v_cmp_f_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dc00500]),
    ("v_cmp_lt_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dc20500]),
    ("v_cmp_eq_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dc40500]),
    ("v_cmp_le_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dc60500]),
    ("v_cmp_gt_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dc80500]),
    ("v_cmp_ne_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dca0500]),
    ("v_cmp_ge_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dcc0500]),
    ("v_cmp_t_u64_e32 vcc, v[0:1], v[2:3]", &[0x7dce0500]),
];

/// Two sources, and how the first stands to the second as signed and as
/// unsigned integers.
const WORD_PAIRS: [(u32, u32, [Ordering; 2]); 6] = [
    (5, 5, [Equal; 2]),
    (5, 6, [Less; 2]),
    // The high words say the opposite, and are not read.
    (0xffff_0005, 0x0000_0006, [Less; 2]),
    (0x0000_0006, 0xffff_0006, [Equal; 2]),
    (0x8000, 0x7fff, [Less, Greater]),
    (0xffff, 0xfffe, [Greater; 2]),
];
const WIDE_PAIRS: [(u64, u64, [Ordering; 2]); 8] = [
    (0, 0, [Equal; 2]),
    (0x1_0000_0000, 0x1_0000_0000, [Equal; 2]),
    // One dword alike, each in turn.
    (0x1_0000_0001, 0x1_0000_0002, [Less; 2]),
    (0x2_0000_0001, 0x1_0000_0001, [Greater; 2]),
    // The high dwords say one thing, the low ones the other.
    (0x1_ffff_ffff, 0x2_0000_0000, [Less; 2]),
    (
        0x8000_0000_0000_0000,
        0x7fff_ffff_ffff_ffff,
        [Less, Greater],
    ),
    // The low dword has no sign of its own.
    (0x8000_0000, 0x7fff_ffff, [Greater; 2]),
    (u64::MAX, u64::MAX - 1, [Greater; 2]),
];

/// Whether the integer compare `line` names holds of sources that stand as
/// `orders` says, signed and unsigned.
fn holds(line: Line, orders: [Ordering; 2]) -> bool {
    let name = base_name(line.0.split(' ').next().unwrap());
    let mut words = name.split('_').skip(2);
    let (condition, kind) = (words.next().unwrap(), words.next().unwrap());
    let order = orders[usize::from(kind.starts_with('u'))];
    match condition {
        "f" => false,
        "lt" => order == Less,
        "eq" => order == Equal,
        "le" => order != Greater,
        "gt" => order == Greater,
        "ne" => order != Equal,
        "ge" => order != Less,
        "t" => true,
        _ => panic!("{condition}"),
    }
}

#[test]
fn a_compare_of_16_bit_integers_reads_the_low_word_of_each_source() {
    for line in WORD_COMPARES {
        for (a, b, orders) in WORD_PAIRS {
            let got = mask_after(line, MaskTo::Vcc, [a, b, 0]);
            let want = u64::from(holds(line, orders));
            assert_eq!(got, Ok(want), "{} {a:#x} {b:#x}", line.0);
        }
    }
}

/// A wave of every pair of [`WIDE_PAIRS`] in v[0:1] and v[2:3], over and
/// over, with every third lane inactive.
fn wide_pairs_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 0x6db6_db6d_b6db_6db6;
    wave.vcc = ALL_LANES;
    for (reg, dword) in [(0, 0), (1, 1), (2, 2), (3, 3)] {
        fill(&mut wave, reg, |lane| {
            let (a, b, _) = WIDE_PAIRS[lane % WIDE_PAIRS.len()];
            ([a, b][dword / 2] >> (dword % 2 * 32)) as u32
        });
    }
    wave
}

#[test]
fn a_compare_of_64_bit_integers_reads_two_dwords_as_one_number() {
    for line in WIDE_COMPARES {
        let mut wave = wide_pairs_wave();
        run(&mut wave, &[line, ENDPGM]).unwrap();
        for lane in 0..LANES {
            let (a, b, orders) = WIDE_PAIRS[lane % WIDE_PAIRS.len()];
            // A lane that is not active has a 0.
            let want = wave.exec >> lane & 1 == 1 && holds(line, orders);
            let got = wave.vcc >> lane & 1 == 1;
            assert_eq!(got, want, "{} {a:#x} {b:#x} lane {lane}", line.0);
        }
    }
}

/// Compares whose mask goes elsewhere or whose source is a scalar, and the
/// lanes of [`wide_pairs_wave`]'s first eight, all active, they hold for.
const WIDE_COMPARES_ELSEWHERE: [(Line, MaskTo, u64); 8] = [
    (
        ("v_cmpx_ne_u64_e32 0, v[2:3]", &[0x7dea0480]),
        MaskTo::Exec,
        0b1111_1110,
    ),
    (
        (
            "v_cmpx_lt_u64_e64 v[0:1], v[2:3]",
            &[0xd4f1007e, 0x00020500],
        ),
        MaskTo::Exec,
        0b0001_0100,
    ),
    (
        (
            "v_cmp_ne_u64_e64 s[4:5], v[0:1], v[2:3]",
            &[0xd4e50004, 0x00020500],
        ),
        MaskTo::S4,
        0b1111_1100,
    ),
    (
        (
            "v_cmp_eq_u64_e64 s[4:5], s[2:3], v[2:3]",
            &[0xd4e20004, 0x00020402],
        ),
        MaskTo::S4,
        0b0000_0100,
    ),
    // An inline integer has its sign in both dwords.
    (
        (
            "v_cmp_gt_i64_e64 s[4:5], -1, v[2:3]",
            &[0xd4a40004, 0x000204c1],
        ),
        MaskTo::S4,
        0b1000_0000,
    ),
    (
        (
            "v_cmp_lt_u64_e32 vcc, 0x12345678, v[2:3]",
            &[0x7dc204ff, 0x12345678],
        ),
        MaskTo::Vcc,
        0b1111_1110,
    ),
    // A literal's bit 31 is its sign for a signed compare alone.
    (
        (
            "v_cmp_lt_u64_e32 vcc, 0x92345678, v[2:3]",
            &[0x7dc204ff, 0x92345678],
        ),
        MaskTo::Vcc,
        0b1011_1110,
    ),
    (
        (
            "v_cmp_lt_i64_e32 vcc, 0xffffff00, v[2:3]",
            &[0x7d4204ff, 0xffffff00],
        ),
        MaskTo::Vcc,
        0b1111_1111,
    ),
];

#[test]
fn a_compare_of_64_bit_integers_takes_a_scalar_and_writes_any_mask() {
    for (line, to, want) in WIDE_COMPARES_ELSEWHERE {
        let mut wave = wide_pairs_wave();
        wave.exec = 0xff;
        set_pair(&mut wave, 2, 0x1_0000_0002);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let (exec, mask) = match to {
            MaskTo::Vcc => (0xff, wave.vcc),
            MaskTo::S4 => (0xff, pair(&wave, 4)),
            MaskTo::Exec => (want, wave.exec),
        };
        assert_eq!((wave.exec, mask), (exec, want), "{}", line.0);
    }
}

/// Shifts of v[2:3] or a constant by v0, with v0, v2 and v3, the first
/// register written and the value left there.
type WideCase = (Line, u8, &'static [([u32; 3], u64)]);
const WIDE_CASES: [WideCase; 8] = [
    (
        (
            "v_lshlrev_b64 v[4:5], v0, v[2:3]",
            &[0xd6ff0004, 0x00020500],
        ),
        4,
        &[
            ([0, 0x89ab_cdef, 0x0123_4567], 0x0123_4567_89ab_cdef),
            ([4, 0x89ab_cdef, 0x0123_4567], 0x1234_5678_9abc_def0),
            ([32, 0x89ab_cdef, 0x0123_4567], 0x89ab_cdef_0000_0000),
            ([36, 0x89ab_cdef, 0x0123_4567], 0x9abc_def0_0000_0000),
            // Bits 5:0 of the count.
            ([64, 0x89ab_cdef, 0x0123_4567], 0x0123_4567_89ab_cdef),
        ],
    ),
    (
        (
            "v_lshrrev_b64 v[4:5], v0, v[2:3]",
            &[0xd7000004, 0x00020500],
        ),
        4,
        &[
            ([4, 0x89ab_cdef, 0x8123_4567], 0x0812_3456_789a_bcde),
            ([63, 0x89ab_cdef, 0x8123_4567], 1),
        ],
    ),
    (
        (
            "v_ashrrev_i64 v[4:5], v0, v[2:3]",
            &[0xd7010004, 0x00020500],
        ),
        4,
        &[
            ([4, 0x89ab_cdef, 0x8123_4567], 0xf812_3456_789a_bcde),
            ([4, 0x89ab_cdef, 0x7123_4567], 0x0712_3456_789a_bcde),
            ([63, 0x89ab_cdef, 0x8123_4567], u64::MAX),
        ],
    ),
    // Over its own sources: both dwords are read first.
    (
        (
            "v_lshlrev_b64 v[3:4], v2, v[2:3]",
            &[0xd6ff0003, 0x00020502],
        ),
        3,
        &[([0, 4, 0x0123_4567], 0x1234_5670_0000_0040)],
    ),
    (
        (
            "v_lshrrev_b64 v[2:3], v2, v[2:3]",
            &[0xd7000002, 0x00020502],
        ),
        2,
        &[([0, 4, 0x0123_4567], 0x0012_3456_7000_0000)],
    ),
    (
        ("v_lshlrev_b64 v[4:5], v0, 1", &[0xd6ff0004, 0x00010300]),
        4,
        &[([40, 0, 0], 1 << 40)],
    ),
    // An inline integer has its sign in both dwords.
    (
        ("v_lshlrev_b64 v[4:5], v0, -1", &[0xd6ff0004, 0x00018300]),
        4,
        &[([8, 0, 0], 0xffff_ffff_ffff_ff00)],
    ),
    (
        (
            "v_lshlrev_b64 v[4:5], v0, s[2:3]",
            &[0xd6ff0004, 0x00000500],
        ),
        4,
        &[([1, 0, 0], 0x2222_2222_4444_4444)],
    ),
];

#[test]
fn a_shift_of_64_bits_moves_bits_between_its_two_dwords() {
    const LANE: usize = 37;
    for (line, to, cases) in WIDE_CASES {
        for (values, want) in cases {
            let mut wave = float_wave(LANE, *values);
            set_pair(&mut wave, 2, 0x1111_1111_2222_2222);
            let other = wave.clone();
            run(&mut wave, &[line, ENDPGM]).unwrap();
            let [low, high] = [to, to + 1].map(|reg| u64::from(wave.vgpr(reg, LANE)));
            assert_eq!(low | high << 32, *want, "{} {values:x?}", line.0);
            // A lane that is not active keeps both.
            for reg in [to, to + 1] {
                assert_eq!(wave.vgpr(reg, 5), other.vgpr(reg, 5), "{}", line.0);
            }
        }
    }
    for (name, _) in crate::vector::WIDE_SHIFTS {
        let cased = WIDE_CASES.iter().any(|case| case.0 .0.starts_with(name));
        assert!(cased, "{name}");
    }
}

// --- Moves through an index in M0 -------------------------------------------

/// What lane `lane` of VGPR `reg` holds in [`registers_wave`].
fn in_register(reg: usize, lane: usize) -> u32 {
    (reg * 0x100 + lane) as u32
}

/// A wave whose every VGPR lane says which it is, with M0 `index`.
fn registers_wave(index: u32) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 0x8000_0001_0000_0005;
    wave.m0 = index;
    wave.sgprs[5] = 0x5555;
    for reg in 0..VGPRS {
        fill(&mut wave, reg as u8, |lane| in_register(reg, lane));
    }
    wave
}

/// What a move through an index writes to each lane.
enum Moved {
    /// The lane's own value of this VGPR.
    Register(usize),
    /// This value.
    Value(u32),
}

/// A move, M0, and the VGPR it writes with what.
const INDEXED_MOVES: [(Line, u32, usize, Moved); 8] = [
    (
        ("v_movrels_b32_e32 v5, v1", &[0x7e0a8701]),
        3,
        5,
        Moved::Register(4),
    ),
    // To its own first register, of which the index reads the next.
    (
        ("v_movrels_b32_e32 v2, v2", &[0x7e048702]),
        1,
        2,
        Moved::Register(3),
    ),
    (
        ("v_movrels_b32_e64 v4, v0", &[0xd5c30004, 0x00000100]),
        0,
        4,
        Moved::Register(0),
    ),
    (
        ("v_movrels_b32_e32 v4, v250", &[0x7e0887fa]),
        5,
        4,
        Moved::Register(255),
    ),
    (
        ("v_movreld_b32_e32 v5, v1", &[0x7e0a8501]),
        2,
        7,
        Moved::Register(1),
    ),
    (
        ("v_movreld_b32_e32 v6, s5", &[0x7e0c8405]),
        1,
        7,
        Moved::Value(0x5555),
    ),
    (
        ("v_movreld_b32_e32 v4, 1.0", &[0x7e0884f2]),
        0,
        4,
        Moved::Value(0x3f80_0000),
    ),
    (
        ("v_movreld_b32_e32 v250, v0", &[0x7ff48500]),
        5,
        255,
        Moved::Register(0),
    ),
];

#[test]
fn a_move_through_an_index_adds_m0_to_the_number_of_one_register() {
    for (line, index, to, moved) in INDEXED_MOVES {
        let mut wave = registers_wave(index);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        for (reg, lane) in (0..VGPRS).flat_map(|reg| (0..LANES).map(move |l| (reg, l))) {
            let active = wave.exec >> lane & 1 == 1;
            let want = match moved {
                Moved::Register(from) if active && reg == to => in_register(from, lane),
                Moved::Value(value) if active && reg == to => value,
                _ => in_register(reg, lane),
            };
            let got = wave.vgpr(reg as u8, lane);
            assert_eq!(got, want, "{} v{reg} lane {lane}", line.0);
        }
    }
}

#[test]
fn an_index_past_the_vgprs_a_program_is_given_is_refused_while_a_lane_is_active() {
    // The register each adds M0 to is v1, or v5.
    for (line, first) in [(INDEXED_MOVES[0].0, 1), (INDEXED_MOVES[4].0, 5)] {
        for given in [8, VGPRS] {
            let ran = |index: u32, exec| {
                let mut wave = registers_wave(index);
                (wave.vgpr_count, wave.exec) = (given, exec);
                let ran = run(&mut wave, &[line, ENDPGM]);
                ran.map(|_| wave).map_err(|e| refusal(Err(e)))
            };
            let last = given as u32 - 1 - first;
            assert!(ran(last, 1).is_ok(), "{} of {given}", line.0);
            for past in [last + 1, u32::MAX] {
                let at = format!("{} of {given}, {past:#x}", line.0);
                assert_eq!(ran(past, 1).err(), Some(PAST_THE_VGPRS), "{at}");
                // With no lane active nothing is read and nothing written.
                let wave = ran(past, 0).unwrap();
                let kept = (0..VGPRS).all(|r| wave.vgpr(r as u8, 0) == in_register(r, 0));
                assert!(kept, "{at}");
            }
        }
    }
}

const FMA_VCC_LO: Line = ("v_fma_f32 v1, v0, v2, vcc_lo", &[0xd54b0001, 0x01aa0500]);

#[test]
fn float_modifiers_not_applied_are_refused_whatever_the_wave_holds() {
    let source_mods = Refusal::Modifier("DPP16 source neg or abs");
    let sdwa_mods = Refusal::Modifier("source abs, neg or sext");
    let cases: [(Line, Refusal); 34] = [
        // A neg of the source DPP moves, and an abs of the other.
        (
            (
                "v_add_f32_dpp v1, -v0, v2 row_shr:1 row_mask:0xf bank_mask:0xf",
                &[0x060204fa, 0xff111100],
            ),
            source_mods,
        ),
        (
            (
                "v_add_f32_dpp v1, v0, |v2| row_shr:1 row_mask:0xf bank_mask:0xf",
                &[0x060204fa, 0xff811100],
            ),
            source_mods,
        ),
        // A compare of half floats: a byte, an inline constant's high word,
        // a neg by SDWA.
        (
            (
                "v_cmp_lt_f16_sdwa vcc, v0, v2 src0_sel:BYTE_1 src1_sel:WORD_0",
                &[0x7d9204f9, 0x04010000],
            ),
            Refusal::Modifier("sdwa byte of a half float"),
        ),
        (
            (
                "v_cmp_lt_f16_sdwa vcc, 1.0, v2 src0_sel:WORD_1 src1_sel:DWORD",
                &[0x7d9204f9, 0x068500f2],
            ),
            INLINE_HIGH_WORD,
        ),
        (
            (
                "v_cmp_eq_f16_sdwa vcc, -v0, v2 src0_sel:WORD_0 src1_sel:WORD_0",
                &[0x7d9404f9, 0x04140000],
            ),
            sdwa_mods,
        ),
        // The conversion of an inline constant's high word.
        (
            (
                "v_cvt_f32_f16_sdwa v1, 1.0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
                &[0x7e0216f9, 0x008506f2],
            ),
            INLINE_HIGH_WORD,
        ),
        // Bits of a modifier the opcode does not take, which llvm-mc
        // refuses and no text shows: a sign extension, the op_sel of a
        // source and of the result, and the op_sel, neg_lo and neg_hi of a
        // third source.
        (
            (
                "v_rcp_f16_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1",
                &[0x7e02a8f9, 0x000d1500],
            ),
            sdwa_mods,
        ),
        (
            ("v_add_f16_e64 v1, v0, v2", &[0xd5320801, 0x00020500]),
            Refusal::Modifier("op_sel"),
        ),
        (
            ("v_add_f16_e64 v1, v0, v2", &[0xd5324001, 0x00020500]),
            Refusal::Modifier("op_sel"),
        ),
        (
            ("v_pk_add_f16 v1, v0, v2", &[0xcc0f6001, 0x18020500]),
            Refusal::Modifier("op_sel"),
        ),
        (
            ("v_pk_add_f16 v1, v0, v2", &[0xcc0f4001, 0x98020500]),
            Refusal::Modifier("neg"),
        ),
        (
            ("v_pk_add_f16 v1, v0, v2", &[0xcc0f4401, 0x18020500]),
            Refusal::Modifier("neg"),
        ),
        // Half-float arithmetic: a neg with DPP, a byte of a half float, a dword to
        // write one to, an output modifier, a clamp SDWA gives, and the high
        // word of an inline constant, one value's and a packed one's.
        (
            (
                "v_add_f16_dpp v1, v0, -v2 row_shr:1 row_mask:0xf bank_mask:0xf",
                &[0x640204fa, 0xff411100],
            ),
            source_mods,
        ),
        (
            (
                "v_rcp_f16_sdwa v1, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1",
                &[0x7e02a8f9, 0x00011500],
            ),
            Refusal::Modifier("sdwa byte of a half float"),
        ),
        (
            (
                "v_rcp_f16_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
                &[0x7e02a8f9, 0x00050600],
            ),
            Refusal::Modifier("sdwa dst_sel not a word of a half float"),
        ),
        (
            ("v_add_f16_e64 v1, v0, v2 mul:2", &[0xd5320001, 0x08020500]),
            Refusal::Modifier("omod"),
        ),
        (
            (
                "v_add_f16_sdwa v1, v0, v2 clamp dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_0",
                &[0x640204f9, 0x04053500],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_fma_f16 v1, v0, 1.0, v3 op_sel:[0,1,0,0]",
                &[0xd74b1001, 0x040de500],
            ),
            INLINE_HIGH_WORD,
        ),
        (
            ("v_pk_mul_f16 v1, v0, 2.0", &[0xcc104001, 0x1801e900]),
            INLINE_HIGH_WORD,
        ),
        // A byte made a float takes no modifier: its clamp, omod and SDWA
        // forms.
        (
            (
                "v_cvt_f32_ubyte0_e64 v1, v0 clamp",
                &[0xd5918001, 0x00000100],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_cvt_f32_ubyte0_e64 v1, v0 mul:2",
                &[0xd5910001, 0x08000100],
            ),
            Refusal::Modifier("omod"),
        ),
        (
            (
                "v_cvt_f32_ubyte1_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e0224f9, 0x00060600],
            ),
            Refusal::Modifier("sdwa"),
        ),
        // One to an integer takes a whole float and no modifier.
        (
            (
                "v_cvt_u32_f32_sdwa v1, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0",
                &[0x7e020ef9, 0x00040600],
            ),
            Refusal::Modifier("sdwa part of a single float"),
        ),
        (
            (
                "v_cvt_u32_f32_sdwa v1, |v0| dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e020ef9, 0x00260600],
            ),
            Refusal::Modifier("source abs, neg or sext"),
        ),
        // A conversion that takes SDWA still refuses its clamp and omod.
        (
            (
                "v_cvt_f32_u32_sdwa v1, v0 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e020cf9, 0x00062600],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_cvt_f32_u32_sdwa v1, v0 mul:2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD",
                &[0x7e020cf9, 0x00064600],
            ),
            Refusal::Modifier("omod"),
        ),
        // A third source that names no value is refused before a lane
        // runs.
        (
            ("v_fma_f32 v1, v0, v2, ttmp0", &[0xd54b0001, 0x01b20500]),
            Refusal::Operand,
        ),
        // An output modifier of an integer result.
        (
            ("v_cvt_i32_f32_e64 v1, v0 mul:2", &[0xd5880001, 0x08000100]),
            Refusal::Modifier("omod"),
        ),
        // A clamp of an integer result, and of a compare, where it asks
        // for a signalling one.
        (
            ("v_cvt_i32_f32_e64 v1, v0 clamp", &[0xd5888001, 0x00000100]),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_cmp_lt_f32_e64 s[4:5], v0, v2 clamp",
                &[0xd4018004, 0x00020500],
            ),
            Refusal::Modifier("clamp"),
        ),
        // Bits the opcode has no modifier for, which the decoder takes
        // and cannot print: neg and abs of an integer source, and abs of
        // a third source the opcode has not.
        (
            ("v_cvt_f32_i32_e64 v1, v0", &[0xd5850001, 0x20000100]),
            Refusal::Modifier("neg"),
        ),
        (
            ("v_cvt_f32_i32_e64 v1, v0", &[0xd5850101, 0x00000100]),
            Refusal::Modifier("abs"),
        ),
        (
            ("v_add_f32_e64 v1, v0, v2", &[0xd5030401, 0x00020500]),
            Refusal::Modifier("abs"),
        ),
        // Opcodes with no established result stay refused.
        (
            ("v_frexp_mant_f16_e64 v1, v0", &[0xd5d90001, 0x00000100]),
            Refusal::Opcode,
        ),
    ];
    for (line, why) in cases {
        assert_eq!(Wave64::refusal(&decoded(line)), Some(why), "{}", line.0);
        let mut wave = float_wave(3, [F1_5, F2_5, F0_5]);
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), why, "{}", line.0);
        assert!(snapshot(&wave) == before, "{}: wrote", line.0);
    }
    // A float opcode's third source is a value: a lane mask there is read
    // as a number, which a wave not launched whole refuses.
    assert!(reads_mask_as_number(&decoded(FMA_VCC_LO)));
    let mut wave = float_wave(0, [F1_5, F2_5, 0]).alone(0);
    assert_eq!(
        refusal(run(&mut wave, &[FMA_VCC_LO, ENDPGM])),
        MASK_AS_NUMBER
    );
}

#[test]
fn the_first_lane_to_refuse_names_the_stop() {
    // Lane 5 has a denormal and lane 40 a NaN: the lower lane's refusal,
    // though a NaN comes first within a lane.
    let add: Line = ("v_add_f32_e32 v1, v0, v2", &[0x06020500]);
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    fill(&mut wave, 0, |_| F1_5);
    fill(&mut wave, 2, |_| F2_5);
    wave.set_vgpr(0, 5, DENORMAL_FLOAT);
    wave.set_vgpr(2, 40, NAN);
    let before = snapshot(&wave);
    assert_eq!(refusal(run(&mut wave, &[add, ENDPGM])), float::DENORMAL);
    assert!(snapshot(&wave) == before, "wrote");
    // With lane 5 inactive, lane 40's.
    wave.exec = !(1 << 5);
    assert_eq!(refusal(run(&mut wave, &[add, ENDPGM])), float::NAN);
    // With neither, every lane left is written.
    wave.exec = !(1 << 5 | 1 << 40);
    run(&mut wave, &[add, ENDPGM]).unwrap();
    expect(&wave, 1, |l| if l == 5 || l == 40 { 0 } else { F4 });
}

// --- Doubles, an exchange of registers, shifts of two words -----------------

/// A wave with lane `lane` active, `a` in its v[0:1] and `b` in its v[2:3].
fn double_wave(lane: usize, [a, b]: [u64; 2]) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 1 << lane;
    set_pair(&mut wave, 4, DOUBLE_THIRD);
    for (reg, dword) in [a, a >> 32, b, b >> 32].into_iter().enumerate() {
        fill(&mut wave, reg as u8, |_| dword as u32);
    }
    for reg in 4..6 {
        fill(&mut wave, reg, |_| UNTOUCHED);
    }
    wave
}

/// 1/3, whose 53 bits are 0101...01.
const DOUBLE_THIRD: u64 = 0x3fd5_5555_5555_5555;
const DOUBLE_ONE: u64 = double_of(0);
const DOUBLE_INFINITE: u64 = double_of(1024);
const DOUBLE_MAX: u64 = DOUBLE_INFINITE - 1;
/// The smallest normal double.
const DOUBLE_MIN: u64 = double_of(-1022);
const DOUBLE_NAN: u64 = DOUBLE_INFINITE | 1 << 51;
const DOUBLE_MINUS: u64 = 1 << 63;

/// 2 to the `exponent`.
const fn double_of(exponent: i32) -> u64 {
    ((1023 + exponent) as u64) << 52
}

const ADD_DOUBLES: Line = (
    "v_add_f64 v[4:5], v[0:1], v[2:3]",
    &[0xd5640004, 0x00020500],
);

/// Two doubles, their sum rounded to nearest even, and toward zero.
const DOUBLE_SUMS: [([u64; 2], u64, u64); 21] = [
    (
        [DOUBLE_ONE, double_of(1)],
        double_of(1) | 1 << 51,
        double_of(1) | 1 << 51,
    ),
    // Half the last place past an even significand, past an odd one, and a
    // little more than half past an even one.
    ([DOUBLE_ONE, double_of(-53)], DOUBLE_ONE, DOUBLE_ONE),
    (
        [DOUBLE_ONE + 1, double_of(-53)],
        DOUBLE_ONE + 2,
        DOUBLE_ONE + 1,
    ),
    ([DOUBLE_ONE, double_of(-53) + 1], DOUBLE_ONE + 1, DOUBLE_ONE),
    // Below a power of two the places are half as far apart.
    (
        [DOUBLE_ONE, double_of(-54) | DOUBLE_MINUS],
        DOUBLE_ONE,
        DOUBLE_ONE - 1,
    ),
    (
        [DOUBLE_ONE, double_of(-53) | DOUBLE_MINUS],
        DOUBLE_ONE - 1,
        DOUBLE_ONE - 1,
    ),
    // A term far below the last place still pulls toward zero, whichever
    // comes first.
    (
        [DOUBLE_ONE, double_of(-1000) | DOUBLE_MINUS],
        DOUBLE_ONE,
        DOUBLE_ONE - 1,
    ),
    (
        [double_of(-1000), DOUBLE_ONE | DOUBLE_MINUS],
        DOUBLE_ONE | DOUBLE_MINUS,
        (DOUBLE_ONE - 1) | DOUBLE_MINUS,
    ),
    ([DOUBLE_ONE, double_of(-1000)], DOUBLE_ONE, DOUBLE_ONE),
    // A carry and a borrow between the dwords.
    (
        [0x4330_0000_ffff_ffff, DOUBLE_ONE],
        0x4330_0001_0000_0000,
        0x4330_0001_0000_0000,
    ),
    (
        [0x4330_0001_0000_0000, DOUBLE_ONE | DOUBLE_MINUS],
        0x4330_0000_ffff_ffff,
        0x4330_0000_ffff_ffff,
    ),
    // All but the last place cancels.
    (
        [DOUBLE_ONE + 1, DOUBLE_ONE | DOUBLE_MINUS],
        double_of(-52),
        double_of(-52),
    ),
    // Zeros: +0 from numbers that cancel, -0 from two of them alone.
    ([DOUBLE_ONE | DOUBLE_MINUS, DOUBLE_ONE], 0, 0),
    ([DOUBLE_MINUS, DOUBLE_MINUS], DOUBLE_MINUS, DOUBLE_MINUS),
    ([DOUBLE_MINUS, 0], 0, 0),
    ([DOUBLE_MINUS, DOUBLE_THIRD], DOUBLE_THIRD, DOUBLE_THIRD),
    // Past the largest, by half its last place as well, and infinity itself.
    ([DOUBLE_MAX, DOUBLE_MAX], DOUBLE_INFINITE, DOUBLE_MAX),
    (
        [DOUBLE_MAX | DOUBLE_MINUS, double_of(970) | DOUBLE_MINUS],
        DOUBLE_INFINITE | DOUBLE_MINUS,
        DOUBLE_MAX | DOUBLE_MINUS,
    ),
    ([DOUBLE_MAX, double_of(969)], DOUBLE_MAX, DOUBLE_MAX),
    (
        [DOUBLE_ONE, DOUBLE_INFINITE | DOUBLE_MINUS],
        DOUBLE_INFINITE | DOUBLE_MINUS,
        DOUBLE_INFINITE | DOUBLE_MINUS,
    ),
    // The smallest result that runs.
    (
        [double_of(-1021) + 1, DOUBLE_MIN | DOUBLE_MINUS],
        DOUBLE_MIN + 2,
        DOUBLE_MIN + 2,
    ),
];

#[test]
fn a_sum_of_doubles_rounds_once_as_the_waves_mode_says() {
    for lane in [0, 37] {
        for (values, nearest, toward_zero) in DOUBLE_SUMS {
            let [a, b] = values;
            for (lines, want) in [
                (&[ADD_DOUBLES, ENDPGM][..], nearest),
                (&[SETREG_HALF_ROUND, ADD_DOUBLES, ENDPGM], toward_zero),
            ] {
                let mut wave = double_wave(lane, values);
                run(&mut wave, lines).unwrap();
                let got = [4, 5].map(|reg| wave.vgpr(reg, lane));
                let want = [want as u32, (want >> 32) as u32];
                assert_eq!(got, want, "{a:#x} + {b:#x}, {} lines", lines.len());
                assert_eq!(wave.vgpr(4, lane + 1), UNTOUCHED);
            }
        }
    }
}

#[test]
fn a_sum_of_doubles_takes_its_sources_as_the_instruction_says() {
    let third = f64::from_bits(DOUBLE_THIRD);
    let values = [-1.5f64, -0.25];
    let cases: [(Line, f64); 6] = [
        (
            (
                "v_add_f64 v[4:5], -v[0:1], |v[2:3]|",
                &[0xd5640204, 0x20020500],
            ),
            1.75,
        ),
        (
            ("v_add_f64 v[4:5], v[0:1], 1.0", &[0xd5640004, 0x0001e500]),
            -0.5,
        ),
        // A literal is the high dword.
        (
            (
                "v_add_f64 v[4:5], v[0:1], 0x40590000",
                &[0xd5640004, 0x0001ff00, 0x40590000],
            ),
            98.5,
        ),
        (
            (
                "v_add_f64 v[4:5], v[0:1], s[4:5]",
                &[0xd5640004, 0x00000900],
            ),
            -1.5 + third,
        ),
        (
            (
                "v_add_f64 v[4:5], v[0:1], -v[0:1]",
                &[0xd5640004, 0x40020100],
            ),
            0.0,
        ),
        (
            (
                "v_add_f64 v[4:5], v[0:1], -|v[0:1]|",
                &[0xd5640204, 0x40020100],
            ),
            -3.0,
        ),
    ];
    for (line, want) in cases {
        let mut wave = double_wave(3, values.map(f64::to_bits));
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let [low, high] = [4, 5].map(|reg| u64::from(wave.vgpr(reg, 3)));
        assert_eq!(low | high << 32, want.to_bits(), "{}", line.0);
    }
    // Over its own sources: both dwords are read first.
    let over: Line = (
        "v_add_f64 v[1:2], v[0:1], v[2:3]",
        &[0xd5640001, 0x00020500],
    );
    let mut wave = double_wave(3, [third.to_bits(), DOUBLE_ONE]);
    run(&mut wave, &[over, ENDPGM]).unwrap();
    let want = (third + 1.0).to_bits();
    let got = [1, 2].map(|reg| wave.vgpr(reg, 3));
    assert_eq!(got, [want as u32, (want >> 32) as u32]);
}

const TO_SINGLE: Line = ("v_cvt_f32_f64_e32 v4, v[0:1]", &[0x7e081f00]);

/// A double, the single float nearest it, and whether it is that.
const DOUBLES_AS_SINGLES: [(u64, u32, bool); 15] = [
    (DOUBLE_ONE | 1 << 51, F1_5, true),
    (DOUBLE_THIRD, 0x3eaa_aaab, false),
    // Half the last place past an even significand, past an odd one, and the
    // least more than half.
    (0x3ff0_0000_1000_0000, 0x3f80_0000, false),
    (0x3ff0_0000_3000_0000, 0x3f80_0002, false),
    (0x3ff0_0000_1000_0001, 0x3f80_0001, false),
    (0x3ff0_0000_0000_0001, 0x3f80_0000, false),
    (0, 0, true),
    (DOUBLE_MINUS, MINUS, true),
    (DOUBLE_INFINITE | DOUBLE_MINUS, INFINITE | MINUS, true),
    // The largest, half its last place past it, 2 to the 128, and the largest
    // double.
    (0x47ef_ffff_e000_0000, 0x7f7f_ffff, true),
    (0x47ef_ffff_f000_0000, INFINITE, false),
    (0x47f0_0000_0000_0000, INFINITE, false),
    (DOUBLE_MAX | DOUBLE_MINUS, INFINITE | MINUS, false),
    // The smallest past the smallest normal, which a double just below it
    // gives as well.
    (0x3810_0000_2000_0000, 0x0080_0001, true),
    (0x3810_0000_1fff_ffff, 0x0080_0001, false),
];

/// What this proves: a conversion rounds to nearest even, and while doubles
/// round toward zero runs only of what a single float holds.
#[test]
fn a_double_becomes_its_nearest_single_float() {
    for (double, single, exact) in DOUBLES_AS_SINGLES {
        let mut wave = double_wave(3, [double, 0]);
        run(&mut wave, &[TO_SINGLE, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(4, 3), single, "{double:#x}");
        assert_eq!(wave.vgpr(5, 3), UNTOUCHED, "{double:#x}");
        let mut wave = double_wave(3, [double, 0]);
        let ran = run(&mut wave, &[SETREG_HALF_ROUND, TO_SINGLE, ENDPGM]);
        match exact {
            true => ran.map(|_| ()).unwrap(),
            false => assert_eq!(refusal(ran), double::NARROWED, "{double:#x}"),
        }
        let want = if exact { single } else { UNTOUCHED };
        assert_eq!(wave.vgpr(4, 3), want, "{double:#x}");
    }
    let modified: [(Line, u32); 4] = [
        (
            ("v_cvt_f32_f64_e64 v4, -v[0:1]", &[0xd58f0004, 0x20000100]),
            F1_5,
        ),
        (
            ("v_cvt_f32_f64_e64 v4, |v[0:1]|", &[0xd58f0104, 0x00000100]),
            F1_5,
        ),
        (("v_cvt_f32_f64_e32 v4, 1.0", &[0x7e081ef2]), 0x3f80_0000),
        // Over its own source.
        (
            ("v_cvt_f32_f64_e32 v1, v[0:1]", &[0x7e021f00]),
            F1_5 | MINUS,
        ),
    ];
    for (line, want) in modified {
        let mut wave = double_wave(3, [(-1.5f64).to_bits(), 0]);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let to = if line.0.contains(" v1,") { 1 } else { 4 };
        assert_eq!(wave.vgpr(to, 3), want, "{}", line.0);
    }
}

#[test]
fn doubles_outside_the_domain_are_refused_by_value_and_write_nothing() {
    let denormal = DOUBLE_MIN - 1;
    let sums = [
        ([DOUBLE_NAN, DOUBLE_ONE], float::NAN),
        ([DOUBLE_ONE, DOUBLE_NAN | DOUBLE_MINUS], float::NAN),
        // The least NaN: a bit of the low dword alone.
        ([DOUBLE_INFINITE + 1, DOUBLE_ONE], float::NAN),
        (
            [DOUBLE_INFINITE, DOUBLE_INFINITE | DOUBLE_MINUS],
            float::NAN,
        ),
        // A NaN comes first.
        ([denormal, DOUBLE_NAN], float::NAN),
        ([denormal, DOUBLE_ONE], float::DENORMAL),
        ([DOUBLE_ONE, 1], float::DENORMAL),
        // The smallest normal, and half of it.
        (
            [double_of(-1021), DOUBLE_MIN | DOUBLE_MINUS],
            float::DENORMAL,
        ),
        (
            [DOUBLE_MIN | 1 << 51, DOUBLE_MIN | DOUBLE_MINUS],
            float::DENORMAL,
        ),
    ];
    let singles = [
        (DOUBLE_NAN, float::NAN),
        (denormal, float::DENORMAL),
        // The smallest normal single float, what rounds to it, and less.
        (0x3810_0000_0000_0000, float::DENORMAL),
        (0x380f_ffff_ffff_ffff, float::DENORMAL),
        (0x36a0_0000_0000_0000, float::DENORMAL),
        (DOUBLE_MIN | DOUBLE_MINUS, float::DENORMAL),
    ];
    let sums = sums.map(|(values, why)| (ADD_DOUBLES, values, why));
    let singles = singles.map(|(value, why)| (TO_SINGLE, [value, 0], why));
    for (line, values, why) in sums.into_iter().chain(singles) {
        for lines in [&[line, ENDPGM][..], &[SETREG_HALF_ROUND, line, ENDPGM]] {
            let mut wave = double_wave(3, values);
            let at = format!("{} {values:x?}", line.0);
            assert_eq!(refusal(run(&mut wave, lines)), why, "{at}");
            assert_eq!(wave.vgpr(4, 3), UNTOUCHED, "{at}");
        }
    }
    // An inline integer is its own bits, a denormal.
    let three: Line = ("v_add_f64 v[4:5], v[0:1], 3", &[0xd5640004, 0x00010700]);
    let mut wave = double_wave(3, [DOUBLE_ONE; 2]);
    assert_eq!(refusal(run(&mut wave, &[three, ENDPGM])), float::DENORMAL);
    // One lane's refusal keeps every other's result out.
    let mut wave = double_wave(3, [DOUBLE_ONE; 2]);
    wave.exec = ALL_LANES;
    wave.set_vgpr(1, 40, (DOUBLE_NAN >> 32) as u32);
    assert_eq!(refusal(run(&mut wave, &[ADD_DOUBLES, ENDPGM])), float::NAN);
    expect(&wave, 4, |_| UNTOUCHED);
}

#[test]
fn forms_of_doubles_exchanges_and_packed_shifts_not_run_are_refused_by_name() {
    let cases: [(Line, Refusal); 12] = [
        (
            (
                "v_add_f64 v[4:5], v[0:1], v[2:3] clamp",
                &[0xd5648004, 0x00020500],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_add_f64 v[4:5], v[0:1], v[2:3] mul:2",
                &[0xd5640004, 0x08020500],
            ),
            Refusal::Modifier("omod"),
        ),
        // Bits the decoder takes and cannot print.
        (
            (
                "v_add_f64 v[4:5], v[0:1], v[2:3]",
                &[0xd5640804, 0x00020500],
            ),
            Refusal::Modifier("op_sel"),
        ),
        (
            (
                "v_cvt_f32_f64_e64 v4, v[0:1] clamp",
                &[0xd58f8004, 0x00000100],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_cvt_f32_f64_e64 v4, v[0:1] div:2",
                &[0xd58f0004, 0x18000100],
            ),
            Refusal::Modifier("omod"),
        ),
        (("v_swap_b32 v1, src_scc", &[0x7e02cafd]), Refusal::Operand),
        (
            (
                "v_pk_lshlrev_b16 v1, v0, v2 clamp",
                &[0xcc04c001, 0x18020500],
            ),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_pk_lshlrev_b16 v1, v0, v2 neg_lo:[1,0]",
                &[0xcc044001, 0x38020500],
            ),
            Refusal::Modifier("neg"),
        ),
        (
            (
                "v_pk_lshrrev_b16 v1, v0, v2 neg_hi:[0,1]",
                &[0xcc054201, 0x18020500],
            ),
            Refusal::Modifier("neg"),
        ),
        (
            ("v_pk_lshlrev_b16 v1, v0, v2", &[0xcc046001, 0x18020500]),
            Refusal::Modifier("op_sel"),
        ),
        // The high word of an inline integer, and an inline float.
        (
            ("v_pk_lshlrev_b16 v1, 4, v2", &[0xcc044001, 0x18020484]),
            INLINE_HIGH_WORD,
        ),
        (
            (
                "v_pk_lshlrev_b16 v1, 1.0, v2 op_sel_hi:[0,1]",
                &[0xcc044001, 0x100204f2],
            ),
            Refusal::Operand,
        ),
    ];
    for (line, why) in cases {
        assert_eq!(Wave64::refusal(&decoded(line)), Some(why), "{}", line.0);
        let mut wave = float_wave(3, [F1_5, F2_5, F0_5]);
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), why, "{}", line.0);
        assert!(snapshot(&wave) == before, "{}: wrote", line.0);
    }
}

#[test]
fn an_exchange_writes_both_registers_in_the_active_lanes() {
    let swap: Line = ("v_swap_b32 v1, v2", &[0x7e02cb02]);
    let itself: Line = ("v_swap_b32 v2, v2", &[0x7e04cb02]);
    let mut wave = registers_wave(0);
    run(&mut wave, &[swap, itself, ENDPGM]).unwrap();
    for (reg, other) in [(1, 2), (2, 1), (3, 3)] {
        expect(&wave, reg, |lane| {
            let active = wave.exec >> lane & 1 == 1;
            in_register(usize::from(if active { other } else { reg }), lane)
        });
    }
}

#[test]
fn a_packed_shift_moves_each_word_by_its_own_count() {
    // Counts 1 and 0x14, whose bits 3:0 are 4, and two words.
    const COUNTS: u32 = 0x0014_0001;
    const VALUES: u32 = 0x8765_4321;
    let cases: [(Line, u32); 7] = [
        (
            ("v_pk_lshlrev_b16 v1, v0, v2", &[0xcc044001, 0x18020500]),
            0x7650_8642,
        ),
        (
            ("v_pk_lshrrev_b16 v1, v0, v2", &[0xcc054001, 0x18020500]),
            0x0876_2190,
        ),
        // Each result by the other word's count.
        (
            (
                "v_pk_lshlrev_b16 v1, v0, v2 op_sel:[1,0] op_sel_hi:[0,1]",
                &[0xcc044801, 0x10020500],
            ),
            0x0eca_3210,
        ),
        // Each result of the other word.
        (
            (
                "v_pk_lshrrev_b16 v1, v0, v2 op_sel:[0,1] op_sel_hi:[1,0]",
                &[0xcc055001, 0x08020500],
            ),
            0x0432_43b2,
        ),
        (
            (
                "v_pk_lshlrev_b16 v1, 4, v2 op_sel_hi:[0,1]",
                &[0xcc044001, 0x10020484],
            ),
            0x7650_3210,
        ),
        (
            (
                "v_pk_lshrrev_b16 v1, 8, v2 op_sel_hi:[0,1]",
                &[0xcc054001, 0x10020488],
            ),
            0x0087_0043,
        ),
        // A literal has both words.
        (
            (
                "v_pk_lshlrev_b16 v1, 0x40003, v2",
                &[0xcc044001, 0x180204ff, 0x00040003],
            ),
            0x7650_1908,
        ),
    ];
    for (line, want) in cases {
        let mut wave = float_wave(3, [COUNTS, VALUES, 0]);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.vgpr(1, 3), want, "{}", line.0);
    }
}

// --- Refusals --------------------------------------------------------------

#[test]
fn what_is_not_run_exactly_is_refused_by_name_and_writes_nothing() {
    let misaligned = Refusal::Unestablished("a misaligned SGPR tuple");
    let dpp16_source_mods = Refusal::Modifier("DPP16 source neg or abs");
    let byte_count = crate::vector::BYTE_COUNT;
    let cases: [(Line, Refusal); 70] = [
        (("v_frexp_mant_f16_e32 v0, v1", &[0x7e00b301]), Refusal::Opcode),
        // A count of bytes past a dword's, and ones only a wave knows.
        (
            ("v_alignbyte_b32 v1, v0, v2, 4", &[0xd54f0001, 0x02120500]),
            byte_count,
        ),
        (
            ("v_alignbyte_b32 v1, v0, v2, -1", &[0xd54f0001, 0x03060500]),
            byte_count,
        ),
        (
            ("v_alignbyte_b32 v1, v0, v2, v3", &[0xd54f0001, 0x040e0500]),
            byte_count,
        ),
        (
            (
                "v_add_nc_u16 v1, v0, v2 op_sel:[1,0,0]",
                &[0xd7030801, 0x00020500],
            ),
            Refusal::Modifier("op_sel"),
        ),
        (
            ("v_add_nc_u16 v1, v0, v2 clamp", &[0xd7038001, 0x00020500]),
            Refusal::Modifier("clamp"),
        ),
        // Hardware register writes: a single-float round mode other than
        // nearest even, single-float denormals kept in results, MODE bits
        // past 7, another register, and the
        // forms that read or write a register's value.
        (SETREG_ROUND_UP, MODE_ROUND),
        (SETREG_ROUND_BIT_1, MODE_ROUND),
        (SETREG_TOWARD_ZERO, MODE_ROUND),
        (SETREG_SINGLE_KEPT, MODE_DENORMALS_KEPT),
        (SETREG_MODE_10, REGISTER_BITS),
        (SETREG_MODE_BIT_8, REGISTER_BITS),
        (SETREG_MODE_WHOLE, REGISTER_BITS),
        (SETREG_TRAPSTS, REGISTER_BITS),
        (SETREG_FROM_SGPR, Refusal::Opcode),
        (GETREG_MODE, Refusal::Opcode),
        // The clamp bit of an opcode of three sources and of a shift of 64
        // bits, which the decoder takes and cannot print, and a field width
        // that is a constant.
        (
            ("v_lshl_add_u32 v1, v0, v2, v0", &[0xd7468001, 0x04020500]),
            Refusal::Modifier("clamp"),
        ),
        (
            ("v_lshlrev_b64 v[0:1], v2, v[3:4]", &[0xd6ff8000, 0x00020702]),
            Refusal::Modifier("clamp"),
        ),
        // A count that is not run.
        (
            (
                "v_lshlrev_b64 v[4:5], src_shared_limit, v[2:3]",
                &[0xd6ff0004, 0x000204ec],
            ),
            Refusal::Operand,
        ),
        (
            ("s_bfe_u32 s4, s0, 0x200000", &[0x9384ff00, 0x00200000]),
            FIELD_WIDTH,
        ),
        (
            ("s_bfe_i32 s4, s0, 0x8001c", &[0x9404ff00, 0x0008001c]),
            SIGNED_FIELD_END,
        ),
        // A pointer load runs (see the scalar pointer loads below); one
        // whose offset is not a whole dword does not.
        (
            ("s_load_dword s0, s[0:1], 0x2", &[0xf4000000, 0xfa000002]),
            Refusal::Operand,
        ),
        (
            ("s_bitreplicate_b64_b32 s[0:1], s2", &[0xbe803b02]),
            Refusal::Opcode,
        ),
        (
            ("ds_read_b32 v1, v0", &[0xd8d80000, 0x01000000]),
            Refusal::Opcode,
        ),
        (
            ("s_mov_b32 s0, src_shared_base", &[0xbe8003eb]),
            Refusal::Operand,
        ),
        (
            (
                "v_add_nc_u32_e64 v0, v1, v2 clamp",
                &[0xd5258000, 0x00020501],
            ),
            Refusal::Modifier("clamp"),
        ),
        // The high word of an inline constant, mixed and packed; op_sel on
        // a single float; a packed opcode that is not run; and the abs and
        // the clamp of a pack.
        (
            (
                "v_fma_mix_f32 v1, v0, v2, 1.0 op_sel:[0,0,1] op_sel_hi:[0,0,1]",
                &[0xcc206001, 0x03ca0500],
            ),
            INLINE_HIGH_WORD,
        ),
        (
            (
                "v_pack_b32_f16 v1, v0, 1.0 op_sel:[0,1,0]",
                &[0xd7111001, 0x0001e500],
            ),
            INLINE_HIGH_WORD,
        ),
        (
            (
                "v_fma_mix_f32 v1, v0, v2, v3 op_sel:[1,0,0]",
                &[0xcc200801, 0x040e0500],
            ),
            Refusal::Modifier("op_sel"),
        ),
        (
            ("v_pk_add_u16 v1, v0, v2", &[0xcc0a4001, 0x18020500]),
            Refusal::Opcode,
        ),
        (
            ("v_pack_b32_f16 v1, |v0|, v2", &[0xd7110101, 0x00020500]),
            Refusal::Modifier("abs"),
        ),
        (
            ("v_pack_b32_f16 v1, v0, v2 clamp", &[0xd7118001, 0x00020500]),
            Refusal::Modifier("clamp"),
        ),
        (
            (
                "v_pack_b32_f16 v1, v0, v2 op_sel:[0,0,1]",
                &[0xd7114001, 0x00020500],
            ),
            Refusal::Modifier("op_sel"),
        ),
        // SDWA on what is not a lane-wise integer opcode, and its clamp.
        (
            (
                "v_cmp_class_f32_sdwa vcc, v0, v2 src0_sel:WORD_0 src1_sel:DWORD",
                &[0x7d1004f9, 0x06040000],
            ),
            Refusal::Modifier("sdwa"),
        ),
        // SDWA's bit that negates source 0, on an opcode that takes none:
        // llvm-mc refuses the words.
        (
            (
                "v_cmp_eq_u32_sdwa vcc, v0, v2 src0_sel:BYTE_1 src1_sel:DWORD",
                &[0x7d8404f9, 0x06110000],
            ),
            Refusal::Modifier("source abs, neg or sext"),
        ),
        // A `v_cmpx` has no destination for the words to name: bit 15 set,
        // which llvm-mc does not print.
        (
            (
                "v_cmpx_ne_u32_sdwa v0, v2 src0_sel:BYTE_0 src1_sel:DWORD",
                &[0x7daa04f9, 0x06008000],
            ),
            Refusal::Modifier("sdwa"),
        ),
        (
            ("v_lshlrev_b64 v[4:5], v0, 0x92345678", &[0xd6ff0004, 0x0001ff00, 0x92345678]),
            Refusal::Unestablished("a literal with bit 31 set in a 64-bit integer operand"),
        ),
        (
            ("s_ashr_i64 s[4:5], 0x92345678, 3", &[0x918483ff, 0x92345678]),
            Refusal::Unestablished("a literal with bit 31 set in a 64-bit integer operand"),
        ),
        // Bits of the words set by hand, which llvm-mc does not take.
        (
            ("v_cmp_ne_u64_e64 s[4:5], v[0:1], v[2:3]", &[0xd4e58004, 0x00020500]),
            Refusal::Modifier("clamp"),
        ),
        (
            ("v_cmpx_lt_u64_e64 v[0:1], v[2:3]", &[0xd4f10004, 0x00020500]),
            Refusal::Unestablished("a v_cmpx_e64 destination field other than exec_lo"),
        ),
        // An inline constant's high word, and a byte of it.
        (
            (
                "v_cmp_eq_u16_sdwa vcc, -1, v2 src0_sel:WORD_1 src1_sel:DWORD",
                &[0x7d5404f9, 0x068500c1],
            ),
            INLINE_HIGH_WORD,
        ),
        (
            (
                "v_cvt_f32_f16_sdwa v1, -1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2",
                &[0x7e0216f9, 0x008206c1],
            ),
            INLINE_HIGH_WORD,
        ),
        // llvm-mc disassembles the words of the first but refuses its text.
        (
            ("v_movrels_b32_e64 v1, null", &[0xd5c30001, 0x0000007d]),
            Refusal::Operand,
        ),
        (
            (
                "v_movreld_b32_sdwa v4, v0 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0",
                &[0x7e0884f9, 0x00040600],
            ),
            Refusal::Modifier("sdwa"),
        ),
        (
            (
                "v_movrels_b32_dpp v4, v0 quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf",
                &[0x7e0886fa, 0xff00e400],
            ),
            Refusal::Modifier("DPP on this opcode"),
        ),
        (
            ("v_cmp_eq_u16_e32 vcc, 0x3c00, v2", &[0x7d5404f2]),
            Refusal::Operand,
        ),
        // The words hold inline 1.0, which llvm-mc prints as half float bits.
        (
            ("v_lshrrev_b16 v1, v0, 0x3c00", &[0xd7070001, 0x0001e500]),
            Refusal::Operand,
        ),
        (
            (
                "v_add_co_ci_u32_sdwa v1, vcc, v0, v2, vcc dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD",
                &[0x500204f9, 0x06040600],
            ),
            Refusal::Modifier("sdwa"),
        ),
        (
            (
                "v_cndmask_b32_sdwa v1, v0, v2, vcc dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD",
                &[0x020204f9, 0x06040600],
            ),
            Refusal::Modifier("sdwa"),
        ),
        (
            (
                "v_add_nc_u32_sdwa v1, v0, v2 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
                &[0x4a0204f9, 0x06062600],
            ),
            Refusal::Modifier("clamp"),
        ),
        (("s_mov_b32 s0, ttmp0", &[0xbe80036c]), Refusal::Operand),
        (
            ("s_and_saveexec_b64 exec, s[0:1]", &[0xbefe2400]),
            Refusal::Unestablished("a saveexec whose destination is EXEC"),
        ),
        // The encodings name s5, s3 and s5: llvm-mc prints the aligned pairs.
        (("s_mov_b64 s[4:5], s[2:3]", &[0xbe850402]), misaligned),
        (("s_mov_b64 s[4:5], s[2:3]", &[0xbe840403]), misaligned),
        (
            ("v_cmp_eq_u32_e64 s[4:5], v0, v1", &[0xd4c20005, 0x00020300]),
            misaligned,
        ),
        // A lane read's source is a VGPR. llvm-mc's assembler refuses the
        // first three texts (it takes src_lds_direct) but disassembles the
        // words to them.
        (
            ("v_readlane_b32 s0, src_scc, s1", &[0xd7600000, 0x000002fd]),
            Refusal::Operand,
        ),
        (
            ("v_readfirstlane_b32 s0, src_scc", &[0x7e0004fd]),
            Refusal::Operand,
        ),
        (
            ("v_readfirstlane_b32 s0, null", &[0x7e00047d]),
            Refusal::Operand,
        ),
        (
            ("v_readfirstlane_b32 s0, src_lds_direct", &[0x7e0004fe]),
            Refusal::Operand,
        ),
        // The destination field names s4, not exec_lo; llvm-mc ignores it.
        (
            ("v_cmpx_ge_u32_e64 v0, v2", &[0xd4d60004, 0x00020500]),
            Refusal::Unestablished("a v_cmpx_e64 destination field other than exec_lo"),
        ),
        (
            (
                "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,16) gds",
                &[0xd8d6401f, 0x01000000],
            ),
            Refusal::Modifier("gds"),
        ),
        // op_sel bit 2, which llvm-mc does not print for v_permlane16_b32.
        (
            ("v_permlane16_b32 v1, v0, s0, s1", &[0xd7772001, 0x00040100]),
            Refusal::Modifier("op_sel"),
        ),
        // The same beside bit 0, and bit 3 alone and beside bit 1.
        (
            (
                "v_permlanex16_b32 v1, v0, s0, s1 op_sel:[1,0]",
                &[0xd7782801, 0x00040100],
            ),
            Refusal::Modifier("op_sel"),
        ),
        (
            (
                "v_permlanex16_b32 v1, v0, s0, s1",
                &[0xd7784001, 0x00040100],
            ),
            Refusal::Modifier("op_sel"),
        ),
        (
            (
                "v_permlanex16_b32 v1, v0, s0, s1 op_sel:[0,1]",
                &[0xd7785001, 0x00040100],
            ),
            Refusal::Modifier("op_sel"),
        ),
        // llvm-mc refuses the words below for bits the opcode has no
        // modifier for; the decoder takes them (its cross-check calls them
        // stray bits) and reports them, but cannot print them.
        (
            ("v_add_nc_u32_e64 v0, v1, v2", &[0xd5250000, 0x08020501]),
            Refusal::Modifier("omod"),
        ),
        (
            ("v_add_nc_u32_e64 v0, v1, v2", &[0xd5250100, 0x00020501]),
            Refusal::Modifier("abs"),
        ),
        (
            ("v_add_nc_u32_e64 v0, v1, v2", &[0xd5250000, 0x20020501]),
            Refusal::Modifier("neg"),
        ),
        // DPP16 src0 neg (bit 20), then src1 neg (bit 22).
        (
            (
                "v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
                &[0x7e0202fa, 0xff191100],
            ),
            dpp16_source_mods,
        ),
        (
            (
                "v_add_nc_u32_dpp v1, v0, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
                &[0x4a0204fa, 0xff40b100],
            ),
            dpp16_source_mods,
        ),
    ];
    for (line, want) in cases {
        let mut wave = source_wave();
        for (s, value) in (0u32..).zip(wave.sgprs.iter_mut()) {
            *value = SOURCE + s;
        }
        let before = snapshot(&wave);
        let result = run(&mut wave, &[NOP, line, ENDPGM]);
        // A modifier's or an operand's has the words, as its text may leave
        // out the bit it is refused for.
        let instruction = match want {
            Refusal::Modifier(_) | Refusal::Operand => {
                let words: Vec<_> = line.1.iter().map(|w| format!("{w:#010x}")).collect();
                format!("{} ({})", line.0, words.join(" "))
            }
            _ => line.0.to_string(),
        };
        assert_eq!(
            result,
            Err(Error::Refused {
                offset: 1,
                instruction,
                refusal: want,
            }),
            "{}",
            line.0
        );
        assert!(snapshot(&wave) == before, "{} wrote something", line.0);
        assert_eq!(
            Wave64::refusal(&decoded(line)),
            Some(want),
            "{}: refused whatever the wave holds",
            line.0
        );
    }
}

/// `s_setreg_imm32_b32` writes of MODE (id 1) that run: round modes nearest
/// even, and denormals kept of both precisions but in single-float
/// results; literal bits
/// past the size, which are not written; the half and double round mode
/// toward zero, and to nearest even; the single-float denormal mode
/// flushing both ways; bit 1 of the single-float round mode cleared.
const SETREG_MODE_D0: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0xd0",
    &[0xba803801, 0x000000d0],
);
const SETREG_MODE_HIGH_LITERAL: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0x3d0",
    &[0xba803801, 0x000003d0],
);
const SETREG_HALF_ROUND: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3",
    &[0xba800881, 0x00000003],
);
const SETREG_HALF_NEAREST: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 0",
    &[0xba800881, 0x00000000],
);
const SETREG_SINGLE_FLUSH: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0",
    &[0xba800901, 0x00000000],
);
const SETREG_ROUND_BIT_1_CLEAR: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 1, 1), 0",
    &[0xba800041, 0x00000000],
);
/// Writes refused: the single-float round mode toward +infinity, toward
/// -infinity by its bit 1 alone, and toward zero; single-float denormals
/// kept in results; MODE bits 9:0, bit 8,
/// all 32; TRAPSTS (id 3); a register's value written and read.
const SETREG_ROUND_UP: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0xf1",
    &[0xba803801, 0x000000f1],
);
const SETREG_ROUND_BIT_1: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 1, 1), 1",
    &[0xba800041, 0x00000001],
);
const SETREG_TOWARD_ZERO: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 3",
    &[0xba800801, 0x00000003],
);
const SETREG_SINGLE_KEPT: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 5, 1), 1",
    &[0xba800141, 0x00000001],
);
const SETREG_MODE_10: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0",
    &[0xba804801, 0x00000000],
);
const SETREG_MODE_BIT_8: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 1), 0",
    &[0xba800201, 0x00000000],
);
const SETREG_MODE_WHOLE: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_MODE), 0",
    &[0xba80f801, 0x00000000],
);
const SETREG_TRAPSTS: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_TRAPSTS, 0, 8), 0",
    &[0xba803803, 0x00000000],
);
const SETREG_FLAT_SCRATCH_LO: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_FLAT_SCR_LO), 0",
    &[0xba80f814, 0x00000000],
);
const SETREG_FLAT_SCRATCH_HI: Line = (
    "s_setreg_imm32_b32 hwreg(HW_REG_FLAT_SCR_HI), 0x400",
    &[0xba80f815, 0x00000400],
);
const SETREG_FROM_SGPR: Line = ("s_setreg_b32 hwreg(HW_REG_MODE, 0, 8), s0", &[0xb9803801]);
const GETREG_MODE: Line = ("s_getreg_b32 s0, hwreg(HW_REG_MODE, 0, 8)", &[0xb9003801]);

#[test]
fn a_mode_write_that_keeps_single_floats_nearest_even_runs_and_changes_nothing() {
    for line in [
        SETREG_MODE_D0,
        SETREG_MODE_HIGH_LITERAL,
        SETREG_HALF_NEAREST,
        SETREG_SINGLE_FLUSH,
        SETREG_ROUND_BIT_1_CLEAR,
        SETREG_FLAT_SCRATCH_LO,
        SETREG_FLAT_SCRATCH_HI,
    ] {
        let mut wave = source_wave();
        wave.scc = true;
        let before = snapshot(&wave);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        assert!(snapshot(&wave) == before, "{} wrote something", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
}

/// What a write of `literal` to `size` bits of hardware register `id` from
/// bit `offset` does, bit by bit: it runs when it writes the flat scratch
/// base, or only MODE bits 7:0, no set bit to the single-float round mode,
/// bits 1:0, nor to the one that keeps single-float denormals in results,
/// 5, and both bits of the half-float one, 3:2, alike or neither.
fn mode_write_expected(id: u32, offset: u32, size: u32, literal: u32) -> Option<Refusal> {
    const MODE: u32 = 1;
    const MODE_FIELDS: u32 = 8;
    const ROUND_FIELD: u32 = 2;
    const FLAT_SCRATCH: [u32; 2] = [20, 21];
    if FLAT_SCRATCH.contains(&id) {
        return None;
    }
    if id != MODE || offset + size > MODE_FIELDS {
        return Some(REGISTER_BITS);
    }
    let rounds =
        (offset..offset + size).any(|bit| bit < ROUND_FIELD && literal >> (bit - offset) & 1 == 1);
    if rounds {
        return Some(MODE_ROUND);
    }
    let written = |bit: u32| {
        let held = (offset..offset + size).contains(&bit);
        held.then(|| literal >> (bit - offset) & 1)
    };
    if written(5) == Some(1) {
        return Some(MODE_DENORMALS_KEPT);
    }
    (written(2) != written(3)).then_some(MODE_HALF_ROUND)
}

#[test]
fn every_register_offset_and_size_of_a_register_write_runs_or_is_refused_by_its_bits() {
    const ID_FIELD: u32 = 64;
    const OFFSET_SHIFT: u32 = 6;
    const SIZE_SHIFT: u32 = 11;
    const SETREG_IMM32: u32 = 0xba80_0000;
    // Literal bits past every size; every low byte is tried for MODE.
    const AROUND: u32 = 0x5a5a_5a00;
    let mut wave = source_wave();
    let before = snapshot(&wave);
    for id in 0..ID_FIELD {
        for offset in 0..u32::BITS {
            for size in 1..=u32::BITS {
                let low_bytes = if id == 1 { 0..=0xff } else { 0..=1 };
                for literal in low_bytes.flat_map(|byte| [byte, AROUND | byte]) {
                    let word =
                        SETREG_IMM32 | (size - 1) << SIZE_SHIFT | offset << OFFSET_SHIFT | id;
                    let program = [word, literal, ENDPGM.1[0]];
                    let at = format!("id {id}, offset {offset}, size {size}, literal {literal:#x}");
                    let (inst, _) = decode_wave(&program, 0, Wave::Wave64).unwrap();
                    let want = mode_write_expected(id, offset, size, literal);
                    assert_eq!(Wave64::refusal(&inst), want, "{at}");
                    match wave.run(&program, STEP_LIMIT) {
                        Ok(_) => assert_eq!(want, None, "{at}"),
                        Err(Error::Refused { refusal, .. }) => {
                            assert_eq!(Some(refusal), want, "{at}")
                        }
                        Err(e) => panic!("{at}: {e}"),
                    }
                }
            }
        }
    }
    assert!(
        snapshot(&wave) == before,
        "a register write wrote something"
    );
}

/// The translator asks [`Wave64::refusal`] what to refuse before any wave
/// runs, so only the five refusals that need an active lane may depend on
/// what a wave holds.
#[test]
fn only_a_refusal_that_needs_an_active_lane_depends_on_the_wave() {
    for (line, _, _) in LANEWISE_CASES {
        assert_eq!(Wave64::refusal(&decoded(*line)), None, "{}", line.0);
    }
    for line in [
        DPP8_REVERSE,
        BPERMUTE,
        PERMUTE,
        DPP_CARRY_SHR,
        PACK_HALVES,
        ATTR0_X,
        ATTR1_Y,
        EXPORT_POS0,
        EXPORT_MRT0,
    ] {
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }

    // A source no lane reads, since none is active, is refused all the
    // same, and so is the destination of a move SCC does not make.
    let mut inst = decoded(ADD_V2_10);
    inst.operands[1].input.neg = true;
    let unread = Some(Refusal::Modifier("source abs, neg or sext"));
    assert_eq!(Wave64::new().execute(&inst).err(), unread);
    assert_eq!(Wave64::refusal(&inst), unread);

    let mut inst = decoded(CMOV_9);
    inst.operands[0] = decoded(LOAD_DWORDX4).operands[0].clone();
    let mut wave = Wave64::new();
    assert!(!wave.scc);
    assert_eq!(wave.execute(&inst).err(), Some(Refusal::Operand));
}

const LOAD_DWORDX4: Line = (
    "s_load_dwordx4 s[0:3], s[0:1], null",
    &[0xf4080000, 0xfa000000],
);

/// Refusals for what the decoder can give but no opcode the interpreter
/// runs has, checked on decoded instructions changed by hand.
#[test]
fn source_modifiers_interpolation_halves_and_wide_tuples_are_refused() {
    let mut inst = decoded(ADD_V2_10);
    inst.operands[1].input.neg = true;
    assert_eq!(
        plain(&inst, 0),
        Err(Refusal::Modifier("source abs, neg or sext"))
    );

    let mut inst = decoded(ADD_CO_OVER_ITS_SOURCE);
    if let Modifiers::Vop3 { high, .. } = &mut inst.modifiers {
        *high = true;
    }
    assert_eq!(plain(&inst, 0), Err(Refusal::Modifier("high")));

    let inst = decoded(LOAD_DWORDX4);
    let mut wave = Wave64::new();
    assert_eq!(wave.read(&inst, &inst.operands[0]), Err(Refusal::Operand));
    assert_eq!(
        wave.write(&inst, &inst.operands[0], 0),
        Err(Refusal::Operand)
    );
}

const DPP_CARRY_SHR: Line = (
    "v_add_co_ci_u32_dpp v1, vcc, v0, v2, vcc row_shr:1 row_mask:0xf bank_mask:0xf",
    &[0x500204fa, 0xff011100],
);

#[test]
fn a_lane_mask_bit_of_a_lane_dpp_leaves_unwritten_is_refused_and_writes_nothing() {
    let mut wave = source_wave();
    wave.vcc = 0x1234;
    assert!(matches!(
        refusal(run(&mut wave, &[DPP_CARRY_SHR, ENDPGM])),
        Refusal::Unestablished(_)
    ));
    assert_eq!(wave.vcc, 0x1234);
    expect(&wave, 1, |_| UNTOUCHED);
}

#[test]
fn branches_and_falling_off_the_end_leave_the_program_with_an_error() {
    let mut wave = Wave64::new();
    assert_eq!(
        run(&mut wave, &[("s_branch 5", &[0xbf820005]), ENDPGM]),
        Err(Error::BranchOutside {
            offset: 0,
            target: 6
        })
    );
    match run(&mut wave, &[NOP]) {
        Err(Error::Decode(e)) => {
            assert_eq!(e.offset, 1);
            assert_eq!(e.kind, ErrorKind::OutOfRange);
        }
        other => panic!("ran off the end: {other:?}"),
    }
}

#[test]
fn errors_name_the_instruction() {
    let mut wave = Wave64::new();
    let error = run(
        &mut wave,
        &[NOP, ("v_frexp_mant_f16_e32 v0, v1", &[0x7e00b301])],
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "dword 1: v_frexp_mant_f16_e32 v0, v1: opcode not run by the reference interpreter"
    );
    let error = run(&mut wave, &[BRANCH_SELF]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "dword 0: still running after 1000 instructions"
    );
    let error = run(&mut wave, &[("s_branch 5", &[0xbf820005]), ENDPGM]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "dword 0: branch to dword 6, outside the program"
    );
}

// --- Lane buffer loads -------------------------------------------------------

const LOAD_X4: Line = (
    "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
    &[0xe0381000, 0x80000401],
);
const LOAD_X4_16: Line = (
    "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen offset:16",
    &[0xe0381010, 0x80000401],
);
/// Writes the register its offset is in.
const LOAD_X3_OVER_OFFSET: Line = (
    "buffer_load_dwordx3 v[1:3], v1, s[0:3], 0 offen",
    &[0xe03c1000, 0x80000101],
);
/// Lanes 0, 5, 32 and 63.
const SOME_LANES: u64 = 1 | 1 << 5 | 1 << 32 | 1 << 63;

/// v0..v8 of every lane.
fn low_vgprs(wave: &Wave64) -> Vec<u32> {
    (0..9)
        .flat_map(|reg| (0..LANES).map(move |l| wave.vgpr(reg, l)))
        .collect()
}

/// [`memory_wave`] with v0..v8 of every lane [`UNTOUCHED`], v1 of lane `l`
/// set to `offset(l)` and [`SOME_LANES`] active.
fn lane_load_wave(offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = memory_wave();
    for lane in 0..LANES {
        for reg in 0..9 {
            wave.set_vgpr(reg, lane, UNTOUCHED);
        }
        wave.set_vgpr(1, lane, offset(lane));
    }
    wave.exec = SOME_LANES;
    wave
}

#[test]
fn a_lane_load_reads_each_active_lanes_dwords_at_its_offset() {
    // Lane l reads from byte 16 * l: dwords 4l..4l+3, the last lane's the
    // last four given.
    let mut wave = lane_load_wave(|lane| 16 * lane as u32);
    run(&mut wave, &[LOAD_X4, ENDPGM]).unwrap();
    for lane in 0..LANES {
        for i in 0..4 {
            let want = if SOME_LANES >> lane & 1 == 1 {
                0x5000 + 4 * lane as u32 + i
            } else {
                UNTOUCHED
            };
            assert_eq!(wave.vgpr(4 + i as u8, lane), want, "lane {lane} v{}", 4 + i);
        }
    }

    // The instruction's offset adds to each lane's.
    let mut wave = lane_load_wave(|lane| 4 * lane as u32);
    run(&mut wave, &[LOAD_X4_16, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(4, 5), 0x5000 + 5 + 4);
    assert_eq!(wave.vgpr(7, 63), 0x5000 + 63 + 4 + 3);

    // Every lane's offset is read before any result is written over it.
    let mut wave = lane_load_wave(|lane| 12 * lane as u32);
    run(&mut wave, &[LOAD_X3_OVER_OFFSET, ENDPGM]).unwrap();
    for lane in [0, 5, 32, 63] {
        let first = 0x5000 + 3 * lane as u32;
        let got: Vec<u32> = (1..4).map(|reg| wave.vgpr(reg, lane)).collect();
        assert_eq!(got, [first, first + 1, first + 2], "lane {lane}");
    }
    assert_eq!(wave.vgpr(1, 1), 12, "an inactive lane's offset kept");
    assert_eq!(Wave64::refusal(&decoded(LOAD_X4)), None);
}

#[test]
fn a_lane_load_past_the_memory_or_through_another_descriptor_writes_nothing() {
    // Lane 63 one dword past the end, lane 32 unaligned, and lane 5 with
    // an offset that would wrap back into the memory in 32 bits: it is
    // added in 64.
    let cases: [(&str, Wave64, Line); 3] = [
        (
            "past the end",
            lane_load_wave(|lane| 16 * lane as u32),
            LOAD_X4_16,
        ),
        (
            "unaligned",
            lane_load_wave(|lane| if lane == 32 { 2 } else { 0 }),
            LOAD_X4,
        ),
        (
            "past 2^32",
            lane_load_wave(|lane| if lane == 5 { u32::MAX - 3 } else { 0 }),
            LOAD_X4,
        ),
    ];
    for (what, mut wave, line) in cases {
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            NOT_GIVEN,
            "{what}"
        );
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{what} wrote"
        );
    }

    let mut wave = lane_load_wave(|_| 0);
    wave.sgprs[3] |= TYPE_BITS;
    let before = low_vgprs(&wave);
    assert_eq!(refusal(run(&mut wave, &[LOAD_X4, ENDPGM])), DESCRIPTOR);
    assert!(low_vgprs(&wave) == before, "a refused descriptor wrote");

    // With no lane active nothing is read, the descriptor included.
    wave.exec = 0;
    run(&mut wave, &[LOAD_X4, ENDPGM]).unwrap();
    assert!(low_vgprs(&wave) == before, "no lane active, and it wrote");
}

const GLOBAL_X1: Line = (
    "global_load_dword v4, v1, s[2:3]",
    &[0xdc308000, 0x04020001],
);
const GLOBAL_X1_BACK: Line = (
    "global_load_dword v4, v1, s[2:3] offset:-8",
    &[0xdc308ff8, 0x04020001],
);
const GLOBAL_X3: Line = (
    "global_load_dwordx3 v[4:6], v1, s[2:3]",
    &[0xdc3c8000, 0x04020001],
);
const GLOBAL_X4_16: Line = (
    "global_load_dwordx4 v[4:7], v1, s[2:3] offset:16",
    &[0xdc388010, 0x04020001],
);
const GLOBAL_X2_PAIR: Line = (
    "global_load_dwordx2 v[4:5], v[1:2], off",
    &[0xdc348000, 0x047d0001],
);
const GLOBAL_X1_PAIR_BACK: Line = (
    "global_load_dword v4, v[1:2], off offset:-2048",
    &[0xdc308800, 0x047d0001],
);
const GLOBAL_WORD: Line = (
    "global_load_ushort v4, v1, s[2:3]",
    &[0xdc288000, 0x04020001],
);
const GLOBAL_WORD_PAIR_BACK: Line = (
    "global_load_ushort v4, v[1:2], off offset:-2",
    &[0xdc288ffe, 0x047d0001],
);
/// Writes the registers its address is in.
const GLOBAL_X4_OVER_ADDRESS: Line = (
    "global_load_dwordx4 v[1:4], v[1:2], off",
    &[0xdc388000, 0x017d0001],
);

/// [`lane_load_wave`] with `base` in s[2:3].
fn global_wave(base: u64, offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = lane_load_wave(offset);
    wave.sgprs[2..4].copy_from_slice(&[base as u32, (base >> u32::BITS) as u32]);
    wave
}

/// [`global_wave`] with each lane's `address` in v[1:2].
fn global_pair_wave(address: impl Fn(usize) -> u64) -> Wave64 {
    let mut wave = global_wave(0, |lane| address(lane) as u32);
    for lane in 0..LANES {
        wave.set_vgpr(2, lane, (address(lane) >> u32::BITS) as u32);
    }
    wave
}

/// Asserts that `dst..` of each lane of [`SOME_LANES`] hold `want(lane)`
/// dwords on, as the memory numbers them, and that the others kept theirs.
fn global_read(wave: &Wave64, dst: u8, dwords: u8, want: impl Fn(usize) -> u32) {
    for lane in 0..LANES {
        for i in 0..dwords {
            let want = match SOME_LANES >> lane & 1 {
                1 => 0x5000 + want(lane) + u32::from(i),
                _ => UNTOUCHED,
            };
            assert_eq!(wave.vgpr(dst + i, lane), want, "lane {lane}, v{}", dst + i);
        }
        assert_eq!(wave.vgpr(dst + dwords, lane), UNTOUCHED, "lane {lane}");
    }
}

#[test]
fn a_global_load_reads_at_an_sgpr_pair_plus_each_lanes_offset() {
    let by_16 = |lane: usize| 16 * lane as u32;
    let mut wave = global_wave(MEMORY_BASE - 16, by_16);
    run(&mut wave, &[GLOBAL_X4_16, ENDPGM]).unwrap();
    global_read(&wave, 4, 4, |lane| 4 * lane as u32);
    let mut wave = global_wave(MEMORY_BASE + 8, by_16);
    run(&mut wave, &[GLOBAL_X1_BACK, ENDPGM]).unwrap();
    global_read(&wave, 4, 1, |lane| 4 * lane as u32);
    // The VGPR is zero-extended: 4 GiB less 4 up from a base that far
    // down, not 4 bytes back from it, where nothing is given.
    let mut wave = global_wave(MEMORY_BASE + 0x104 - (1 << 32), |_| 0xffff_fffc);
    run(&mut wave, &[GLOBAL_X3, ENDPGM]).unwrap();
    global_read(&wave, 4, 3, |_| 64);
}

#[test]
fn a_global_load_without_an_sgpr_pair_reads_at_each_lanes_own_address() {
    let own = |lane: usize| MEMORY_BASE + 8 * lane as u64;
    let mut wave = global_pair_wave(own);
    run(&mut wave, &[GLOBAL_X2_PAIR, ENDPGM]).unwrap();
    global_read(&wave, 4, 2, |lane| 2 * lane as u32);
    let mut wave = global_pair_wave(|lane| own(lane) + 2048);
    run(&mut wave, &[GLOBAL_X1_PAIR_BACK, ENDPGM]).unwrap();
    global_read(&wave, 4, 1, |lane| 2 * lane as u32);
    let mut wave = global_pair_wave(own);
    run(&mut wave, &[GLOBAL_X4_OVER_ADDRESS, ENDPGM]).unwrap();
    for lane in SOME {
        for i in 0..4 {
            assert_eq!(
                wave.vgpr(1 + i, lane),
                0x5000 + 2 * lane as u32 + u32::from(i)
            );
        }
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 142): each lane
/// reads the half of a dword its address names, zero-extended, at both kinds
/// of address.
#[test]
fn a_global_load_of_16_bits_reads_the_half_its_address_names() {
    let dword = |n: u32| (0x8000 | n) << u16::BITS | 0x9000 | n;
    let filled = |mut wave: Wave64| {
        let dwords = (0..).zip(&mut wave.memory.dwords);
        dwords.for_each(|(n, to)| *to = dword(n));
        wave
    };
    for (line, wave) in [
        (
            GLOBAL_WORD,
            global_wave(MEMORY_BASE, |lane| 2 * lane as u32),
        ),
        (
            GLOBAL_WORD_PAIR_BACK,
            global_pair_wave(|lane| MEMORY_BASE + 2 * lane as u64 + 2),
        ),
    ] {
        let mut wave = filled(wave);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        for lane in 0..LANES {
            let half = u16::BITS * (lane as u32 % 2);
            let want = match SOME_LANES >> lane & 1 {
                1 => dword(lane as u32 / 2) >> half & u32::from(u16::MAX),
                _ => UNTOUCHED,
            };
            assert_eq!(wave.vgpr(4, lane), want, "{}, lane {lane}", line.0);
        }
    }
}

#[test]
fn a_global_load_of_a_dword_not_given_writes_nothing() {
    let last = MEMORY_BASE + 4 * u64::from(MEMORY_DWORDS) - 4;
    let only = |bad: u32| move |lane| if lane == 63 { bad } else { 0 };
    for (what, line, wave) in [
        ("past the end", GLOBAL_X1, global_wave(last, only(4))),
        ("its third", GLOBAL_X3, global_wave(last - 8, only(4))),
        (
            "before",
            GLOBAL_X1_BACK,
            global_wave(MEMORY_BASE, |lane| if lane == 63 { 4 } else { 8 }),
        ),
        ("unaligned", GLOBAL_X1, global_wave(MEMORY_BASE, only(2))),
        ("odd", GLOBAL_WORD, global_wave(MEMORY_BASE, only(1))),
        (
            "odd in the high half",
            GLOBAL_WORD,
            global_wave(MEMORY_BASE, only(3)),
        ),
        (
            "16 bits past the end",
            GLOBAL_WORD,
            global_wave(last, only(4)),
        ),
        // 4 GiB less 4 up, not 4 bytes back.
        (
            "up",
            GLOBAL_X1,
            global_wave(MEMORY_BASE + 4, only(u32::MAX - 3)),
        ),
    ] {
        let mut wave = wave;
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(
            refusal(run(&mut wave, &[line, ENDPGM])),
            NOT_GIVEN,
            "{what}"
        );
        assert!((snapshot(&wave), low_vgprs(&wave)) == before, "{what}");
        // With no lane active nothing is read.
        wave.exec = 0;
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

#[test]
fn global_forms_not_modelled_are_refused_whatever_the_wave_holds() {
    let modifier = Refusal::Modifier;
    let cases: [(Line, Refusal); 10] = [
        (
            (
                "global_load_dwordx4 v[4:7], v1, s[2:3] glc",
                &[0xdc398000, 0x04020001],
            ),
            modifier("glc"),
        ),
        (
            (
                "global_load_dwordx4 v[4:7], v1, s[2:3] slc",
                &[0xdc3a8000, 0x04020001],
            ),
            modifier("slc"),
        ),
        (
            (
                "global_load_dwordx4 v[4:7], v1, s[2:3] dlc",
                &[0xdc389000, 0x04020001],
            ),
            modifier("dlc"),
        ),
        (
            (
                "global_load_dword v1, s[2:3] lds",
                &[0xdc30a000, 0x00020001],
            ),
            modifier("lds"),
        ),
        (
            ("global_load_dword v4, v1, vcc", &[0xdc308000, 0x046a0001]),
            Refusal::Operand,
        ),
        // The encoding names s3; llvm-mc prints the aligned pair.
        (
            (
                "global_load_dword v4, v1, s[2:3]",
                &[0xdc308000, 0x04030001],
            ),
            Refusal::Unestablished("a misaligned SGPR tuple"),
        ),
        (
            (
                "global_load_sshort v4, v1, s[2:3]",
                &[0xdc2c8000, 0x04020001],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "global_store_dword v1, v4, s[2:3]",
                &[0xdc708000, 0x00020401],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "global_atomic_add v1, v4, s[2:3]",
                &[0xdcc88000, 0x00020401],
            ),
            Refusal::Opcode,
        ),
        (
            ("flat_load_dword v4, v[1:2]", &[0xdc300000, 0x047d0001]),
            Refusal::Opcode,
        ),
    ];
    for (line, want) in cases {
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
        assert_eq!(
            Wave64::writable_refusal(&decoded(line)),
            Some(want),
            "{}",
            line.0
        );
        // Refused with no lane active too, as a new wave has none.
        let mut wave = global_wave(MEMORY_BASE, |_| 0);
        wave.exec = 0;
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
    }
    for line in [
        GLOBAL_WORD,
        GLOBAL_X1,
        GLOBAL_X2_PAIR,
        GLOBAL_X3,
        GLOBAL_X4_16,
    ] {
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn lane_memory_forms_not_modelled_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 7] = [
        (
            (
                "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 idxen glc",
                &[0xe0386000, 0x80000401],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen glc",
                &[0xe0385000, 0x80000401],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen slc",
                &[0xe0381000, 0x80400401],
            ),
            Refusal::Modifier("slc"),
        ),
        (
            (
                "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen dlc",
                &[0xe0389000, 0x80000401],
            ),
            Refusal::Modifier("dlc"),
        ),
        (
            (
                "buffer_load_dwordx4 v[4:7], v1, s[0:3], 4 offen",
                &[0xe0381000, 0x84000401],
            ),
            Refusal::Operand,
        ),
        (
            (
                "buffer_load_short_d16 v4, v1, s[0:3], 0 offen",
                &[0xe0901000, 0x80000401],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "buffer_store_byte v4, v1, s[0:3], 0 offen",
                &[0xe0601000, 0x80000401],
            ),
            Refusal::Opcode,
        ),
    ];
    for (line, want) in cases {
        let mut wave = lane_load_wave(|_| 0);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{} wrote",
            line.0
        );
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
}

// --- Indexed lane buffer loads ----------------------------------------------

const LOAD_IDX_X4: Line = (
    "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 idxen",
    &[0xe0382000, 0x80000401],
);
/// Index in v1, offset in v2.
const LOAD_IDX_OFF_X2_4: Line = (
    "buffer_load_dwordx2 v[4:5], v[1:2], s[0:3], 0 idxen offen offset:4",
    &[0xe0343004, 0x80000401],
);
const LOAD_IDX_DWORD: Line = (
    "buffer_load_dword v4, v1, s[0:3], 0 idxen",
    &[0xe0302000, 0x80000401],
);
/// A record's bytes in the indexed tests.
const RECORD: u32 = 16;
/// Records in the indexed tests' buffer.
const RECORDS: u32 = 8;
/// The index of [`SOME_LANES`]: the first, one between, the last in range
/// and the first out of range.
const INDICES: [(usize, u32); 4] = [(0, 0), (5, 4), (32, RECORDS - 1), (63, RECORDS)];

/// [`lane_load_wave`] with the lanes of [`INDICES`] their index in v1 and
/// `offset` in v2, and a descriptor of [`RECORDS`] records of `stride`
/// bytes from the memory's base, range-checked by `oob_select`.
fn indexed_wave(stride: u32, oob_select: u32, offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = lane_load_wave(|_| 0);
    for (lane, index) in INDICES {
        wave.set_vgpr(1, lane, index);
    }
    for lane in 0..LANES {
        wave.set_vgpr(2, lane, offset(lane));
    }
    wave.sgprs[1] = (MEMORY_BASE >> u32::BITS) as u32 | stride << STRIDE_SHIFT;
    wave.sgprs[2] = RECORDS;
    wave.sgprs[3] = RAW_DWORDS & !OOB_SELECT_BITS | oob_select << OOB_SELECT_SHIFT;
    wave
}

/// v4.. of the lanes of [`INDICES`], `dwords` each.
fn indexed_read(wave: &Wave64, dwords: u8) -> Vec<Vec<u32>> {
    INDICES
        .iter()
        .map(|(lane, _)| (0..dwords).map(|i| wave.vgpr(4 + i, *lane)).collect())
        .collect()
}

/// The dword at byte `at` of the memory.
fn at_byte(at: u32) -> u32 {
    0x5000 + at / DWORD_BYTES as u32
}

#[test]
fn an_indexed_load_reads_its_records_dwords_and_0_past_the_last_record() {
    // OOB_SELECT 1: the index alone is checked.
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    let record = |index: u32| (0..4).map(|i| at_byte(RECORD * index + 4 * i)).collect();
    assert_eq!(
        indexed_read(&wave, 4),
        [record(0), record(4), record(RECORDS - 1), vec![0; 4]]
    );
    assert_eq!(wave.vgpr(4, 1), UNTOUCHED, "an inactive lane");
    assert_eq!(Wave64::refusal(&decoded(LOAD_IDX_X4)), None);

    // One dword, and the index register written over.
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    run(&mut wave, &[LOAD_IDX_DWORD, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 1),
        [[at_byte(0)], [at_byte(64)], [at_byte(112)], [0]]
    );

    // With offen the offset is in the second VGPR, after the instruction's
    // own; OOB_SELECT 1 reads past the record into the next one.
    let offset = |lane| if lane == 5 { 8 } else { 0 };
    let mut wave = indexed_wave(RECORD, 1, offset);
    run(&mut wave, &[LOAD_IDX_OFF_X2_4, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 2),
        [
            vec![at_byte(4), at_byte(8)],
            vec![at_byte(64 + 12), at_byte(64 + 16)],
            vec![at_byte(112 + 4), at_byte(112 + 8)],
            vec![0, 0],
        ]
    );
}

#[test]
fn an_indexed_load_checks_each_dword_by_its_oob_select() {
    // OOB_SELECT 0 also checks each dword's offset against the stride:
    // lane 5's second dword, at byte 16 of a 16-byte record, reads 0.
    let offset = |lane| if lane == 5 { 8 } else { 0 };
    let mut wave = indexed_wave(RECORD, 0, offset);
    run(&mut wave, &[LOAD_IDX_OFF_X2_4, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 2),
        [
            vec![at_byte(4), at_byte(8)],
            vec![at_byte(64 + 12), 0],
            vec![at_byte(112 + 4), at_byte(112 + 8)],
            vec![0, 0],
        ]
    );

    // A stride of 0: every index names byte 0, and OOB_SELECT 1 still
    // checks it; OOB_SELECT 0 finds every offset past the stride.
    let mut wave = indexed_wave(0, 1, |_| 0);
    run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    let first: Vec<u32> = (0..4).map(|i| at_byte(4 * i)).collect();
    assert_eq!(
        indexed_read(&wave, 4),
        [first.clone(), first.clone(), first, vec![0; 4]]
    );
    let mut wave = indexed_wave(0, 0, |_| 0);
    run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    assert_eq!(indexed_read(&wave, 4), vec![vec![0; 4]; 4]);

    // OOB_SELECT 3 with a stride of 0 checks each dword's bytes against
    // num_records, whatever the index: 8 records are 8 bytes here, so a
    // lane at offset 0 reads bytes 4 to 8 and 8 to 12, the second out.
    let offset = |lane| if lane == 32 { 4 } else { 0 };
    let mut wave = indexed_wave(0, 3, offset);
    run(&mut wave, &[LOAD_IDX_OFF_X2_4, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 2),
        [
            vec![at_byte(4), 0],
            vec![at_byte(4), 0],
            vec![0, 0],
            vec![at_byte(4), 0],
        ]
    );
}

#[test]
fn an_indexed_load_through_a_descriptor_not_modelled_writes_nothing() {
    let swizzled = |wave: &mut Wave64| wave.sgprs[1] |= SWIZZLE_ENABLE;
    let add_tid = |wave: &mut Wave64| wave.sgprs[3] |= ADD_TID_ENABLE;
    let not_a_buffer = |wave: &mut Wave64| wave.sgprs[3] |= TYPE_BITS;
    let unchanged = |_: &mut Wave64| {};
    // Lane 0's x channel selects 1; lane 63 is out of range.
    let selects_one = |wave: &mut Wave64| wave.sgprs[3] = wave.sgprs[3] & !SELECT_MASK | SELECT_ONE;
    let past_memory = |wave: &mut Wave64| {
        wave.sgprs[2] = u32::MAX;
        wave.set_vgpr(1, 63, MEMORY_DWORDS * DWORD_BYTES as u32 / RECORD);
    };
    type Case = (&'static str, u32, u32, fn(&mut Wave64), Refusal);
    let cases: [Case; 9] = [
        ("swizzled", RECORD, 1, swizzled, SWIZZLED),
        ("thread id", RECORD, 1, add_tid, ADD_TID),
        ("not a buffer", RECORD, 1, not_a_buffer, DESCRIPTOR),
        ("OOB_SELECT 2", RECORD, 2, unchanged, OOB_MODE),
        ("OOB_SELECT 3 with a stride", RECORD, 3, unchanged, OOB_MODE),
        // 6 bytes: the second dword, bytes 4 to 8, straddles the bound.
        (
            "OOB_SELECT 3, straddling",
            0,
            3,
            |wave| wave.sgprs[2] = 6,
            STRADDLES,
        ),
        (
            "out of range, selecting 1",
            RECORD,
            1,
            selects_one,
            SELECTS_ONE,
        ),
        ("past the memory", RECORD, 1, past_memory, NOT_GIVEN),
        // Swizzle is named before the thread id.
        (
            "swizzled and thread id",
            RECORD,
            1,
            |wave| {
                wave.sgprs[1] |= SWIZZLE_ENABLE;
                wave.sgprs[3] |= ADD_TID_ENABLE;
            },
            SWIZZLED,
        ),
    ];
    for (what, stride, oob_select, change, want) in cases {
        let mut wave = indexed_wave(stride, oob_select, |_| 0);
        change(&mut wave);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(
            refusal(run(&mut wave, &[LOAD_IDX_X4, ENDPGM])),
            want,
            "{what}"
        );
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{what} wrote"
        );
        // With no lane active nothing is read, the descriptor included.
        wave.exec = 0;
        run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    }

    // A channel select of 1 is read only where a dword is out of range.
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    selects_one(&mut wave);
    wave.exec &= !(1 << 63);
    run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(4, 0), at_byte(0));
}

// --- Typed lane buffer loads -------------------------------------------------

const LOAD_FORMAT_X: Line = (
    "buffer_load_format_x v4, v1, s[0:3], 0 offen",
    &[0xe0001000, 0x80000401],
);
const LOAD_FORMAT_XY: Line = (
    "buffer_load_format_xy v[4:5], v1, s[0:3], 0 offen",
    &[0xe0041000, 0x80000401],
);
const LOAD_FORMAT_XYZ: Line = (
    "buffer_load_format_xyz v[4:6], v1, s[0:3], 0 offen",
    &[0xe0081000, 0x80000401],
);
const LOAD_FORMAT_XYZW: Line = (
    "buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen",
    &[0xe00c1000, 0x80000401],
);
const LOAD_FORMAT_IDX_XYZW: Line = (
    "buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 idxen",
    &[0xe00c2000, 0x80000401],
);
/// Index in v1, offset in v2.
const LOAD_FORMAT_IDX_OFF_XY_4: Line = (
    "buffer_load_format_xy v[4:5], v[1:2], s[0:3], 0 idxen offen offset:4",
    &[0xe0043004, 0x80000401],
);
const TLOAD_32_FLOAT_X: Line = (
    "tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen",
    &[0xe8b01000, 0x80000401],
);
const TLOAD_16_16_FLOAT_XY: Line = (
    "tbuffer_load_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_FLOAT] offen",
    &[0xe8e91000, 0x80000401],
);
const TLOAD_32_32_32_UINT_XYZ: Line = (
    "tbuffer_load_format_xyz v[4:6], v1, s[0:3], 0 format:[BUF_FMT_32_32_32_UINT] offen",
    &[0xea421000, 0x80000401],
);
const TLOAD_8_8_8_8_UNORM_XYZW: Line = (
    "tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen",
    &[0xe9c31000, 0x80000401],
);
const TLOAD_16_16_16_16_SNORM_IDX_XYZW: Line = (
    "tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SNORM] idxen",
    &[0xea132000, 0x80000401],
);
/// MTBUF's default format, 8_UNORM, which llvm-mc does not print.
const TLOAD_8_UNORM_X: Line = (
    "tbuffer_load_format_x v4, v1, s[0:3], 0 offen",
    &[0xe8081000, 0x80000401],
);

/// Channel selects of the element's own channels, in order.
const XYZW: [u32; 4] = [SELECT_X, SELECT_X + 1, SELECT_X + 2, SELECT_X + 3];
/// A channel select the descriptor reserves.
const SELECT_RESERVED: u32 = 2;
/// Unified formats the interpreter does not read: `10_11_11_UNORM`, which
/// the vendor's RDNA 2 table does not list, `INVALID`, and the first number
/// past the table.
const FORMAT_10_11_11_UNORM: u32 = 30;
const FORMAT_INVALID: u32 = 0;
const FORMAT_PAST_TABLE: u32 = 78;
/// Unified formats by name, where a test reads one by itself.
const FORMAT_16_FLOAT: u32 = 13;
const FORMAT_10_11_11_FLOAT: u32 = 36;
const FORMAT_11_11_10_FLOAT: u32 = 43;
const FORMAT_2_10_10_10_UNORM: u32 = 50;
const FORMAT_2_10_10_10_SSCALED: u32 = 53;
const FORMAT_8_8_8_8_USCALED: u32 = 58;
const FORMAT_8_8_8_8_SSCALED: u32 = 59;
const FORMAT_16_UINT: u32 = 11;
const FORMAT_32_UINT: u32 = 20;
const FORMAT_32_FLOAT: u32 = 22;
const FORMAT_16_16_UINT: u32 = 27;
const FORMAT_16_16_SNORM: u32 = 24;
const FORMAT_8_8_8_8_UINT: u32 = 60;
const FORMAT_32_32_UINT: u32 = 62;
const FORMAT_32_32_32_32_UINT: u32 = 75;
/// A single float's 1.0.
const FLOAT_ONE: u32 = 0x3f80_0000;
/// A single float's -1.0.
const FLOAT_MINUS_ONE: u32 = 0xbf80_0000;

/// Word 3's typed fields: format `format` and channel selects `selects`
/// of x, y, z and w.
fn typed_fields(format: u32, selects: [u32; 4]) -> u32 {
    let selects = selects
        .iter()
        .rev()
        .fold(0, |word, select| word << SELECT_BITS | select);
    format << FORMAT_SHIFT | selects
}

/// The first dwords of the typed tests' memory: bytes 01 7f ff 80; half
/// floats -2 and 1; 16-bit ffff, 8000, 8001 and 7fff; half floats 2^-24
/// (subnormal), infinity, 0x3555 and -0; then a half-float NaN.
const TYPED_MEMORY: [u32; 7] = [
    0x80ff_7f01,
    0x3c00_c000,
    0x8000_ffff,
    0x7fff_8001,
    0x7c00_0001,
    0x8000_3555,
    0x0000_7e00,
];
/// The byte of [`TYPED_MEMORY`]'s half-float NaN.
const HALF_NAN_BYTE: u32 = 24;

/// [`lane_load_wave`] with every lane's offset `offset`, the memory
/// starting with [`TYPED_MEMORY`], and word 3 typed by `format` and
/// `selects`.
fn typed_wave(format: u32, selects: [u32; 4], offset: u32) -> Wave64 {
    let mut wave = lane_load_wave(|_| offset);
    wave.memory.dwords[..TYPED_MEMORY.len()].copy_from_slice(&TYPED_MEMORY);
    wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(format, selects);
    wave
}

/// v4.., `count` dwords, of the active lanes of [`SOME_LANES`], which all
/// read the same element.
fn typed_read(wave: &Wave64, count: usize) -> Vec<u32> {
    let lanes: Vec<Vec<u32>> = [0, 5, 32, 63]
        .iter()
        .map(|&lane| (0..count as u8).map(|i| wave.vgpr(4 + i, lane)).collect())
        .collect();
    assert!(lanes.iter().all(|l| *l == lanes[0]), "{lanes:x?}");
    assert_eq!(wave.vgpr(4, 1), UNTOUCHED, "an inactive lane");
    lanes[0].clone()
}

#[test]
fn a_typed_load_makes_each_channel_by_its_descriptors_format() {
    // (format, byte offset, load, dwords) for each format read. The dwords
    // were worked out from TYPED_MEMORY in exact rationals, apart from the
    // interpreter: UNORM c / (2^n - 1), SNORM c / (2^(n-1) - 1) with the
    // most negative -1.0, each rounded once to nearest even (D3D11.3
    // §3.2.3), and half floats widened exactly (§3.1.5).
    let cases: [(u32, u32, Line, Vec<u32>); 51] = [
        (1, 2, LOAD_FORMAT_X, vec![0x3f80_0000]),
        (2, 3, LOAD_FORMAT_X, vec![0xbf80_0000]),
        (5, 1, LOAD_FORMAT_X, vec![0x0000_007f]),
        (6, 2, LOAD_FORMAT_X, vec![0xffff_ffff]),
        (7, 8, LOAD_FORMAT_X, vec![0x3f80_0000]),
        (8, 12, LOAD_FORMAT_X, vec![0xbf80_0000]),
        (11, 10, LOAD_FORMAT_X, vec![0x0000_8000]),
        (12, 10, LOAD_FORMAT_X, vec![0xffff_8000]),
        (13, 4, LOAD_FORMAT_X, vec![0xc000_0000]),
        (14, 2, LOAD_FORMAT_XY, vec![0x3f80_0000, 0x3f00_8081]),
        (15, 0, LOAD_FORMAT_XY, vec![0x3c01_0204, 0x3f80_0000]),
        (18, 2, LOAD_FORMAT_XY, vec![0x0000_00ff, 0x0000_0080]),
        (19, 2, LOAD_FORMAT_XY, vec![0xffff_ffff, 0xffff_ff80]),
        (20, 0, LOAD_FORMAT_X, vec![0x80ff_7f01]),
        (21, 0, LOAD_FORMAT_X, vec![0x80ff_7f01]),
        (22, 0, LOAD_FORMAT_X, vec![0x80ff_7f01]),
        (23, 8, LOAD_FORMAT_XY, vec![0x3f80_0000, 0x3f00_0080]),
        (24, 12, LOAD_FORMAT_XY, vec![0xbf80_0000, 0x3f80_0000]),
        (27, 8, LOAD_FORMAT_XY, vec![0x0000_ffff, 0x0000_8000]),
        (28, 8, LOAD_FORMAT_XY, vec![0xffff_ffff, 0xffff_8000]),
        (29, 4, LOAD_FORMAT_XY, vec![0xc000_0000, 0x3f80_0000]),
        (
            56,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x3b80_8081, 0x3efe_feff, 0x3f80_0000, 0x3f00_8081],
        ),
        (
            57,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x3c01_0204, 0x3f80_0000, 0xbc01_0204, 0xbf80_0000],
        ),
        (
            60,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x0000_0001, 0x0000_007f, 0x0000_00ff, 0x0000_0080],
        ),
        (
            61,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x0000_0001, 0x0000_007f, 0xffff_ffff, 0xffff_ff80],
        ),
        (62, 0, LOAD_FORMAT_XY, vec![0x80ff_7f01, 0x3c00_c000]),
        (63, 0, LOAD_FORMAT_XY, vec![0x80ff_7f01, 0x3c00_c000]),
        (64, 0, LOAD_FORMAT_XY, vec![0x80ff_7f01, 0x3c00_c000]),
        (
            65,
            8,
            LOAD_FORMAT_XYZW,
            vec![0x3f80_0000, 0x3f00_0080, 0x3f00_0180, 0x3eff_ff00],
        ),
        (
            66,
            8,
            LOAD_FORMAT_XYZW,
            vec![0xb800_0100, 0xbf80_0000, 0xbf80_0000, 0x3f80_0000],
        ),
        (
            69,
            8,
            LOAD_FORMAT_XYZW,
            vec![0x0000_ffff, 0x0000_8000, 0x0000_8001, 0x0000_7fff],
        ),
        (
            70,
            8,
            LOAD_FORMAT_XYZW,
            vec![0xffff_ffff, 0xffff_8000, 0xffff_8001, 0x0000_7fff],
        ),
        (
            71,
            16,
            LOAD_FORMAT_XYZW,
            vec![0x3380_0000, 0x7f80_0000, 0x3eaa_a000, 0x8000_0000],
        ),
        (
            72,
            0,
            LOAD_FORMAT_XYZ,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff],
        ),
        (
            73,
            0,
            LOAD_FORMAT_XYZ,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff],
        ),
        (
            74,
            0,
            LOAD_FORMAT_XYZ,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff],
        ),
        (
            75,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff, 0x7fff_8001],
        ),
        (
            76,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff, 0x7fff_8001],
        ),
        (
            77,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff, 0x7fff_8001],
        ),
        // The whole numbers themselves, as floats.
        (3, 2, LOAD_FORMAT_X, vec![0x437f_0000]),
        (4, 3, LOAD_FORMAT_X, vec![0xc300_0000]),
        (9, 8, LOAD_FORMAT_X, vec![0x477f_ff00]),
        (10, 10, LOAD_FORMAT_X, vec![0xc700_0000]),
        (16, 2, LOAD_FORMAT_XY, vec![0x437f_0000, 0x4300_0000]),
        (17, 2, LOAD_FORMAT_XY, vec![0xbf80_0000, 0xc300_0000]),
        (25, 8, LOAD_FORMAT_XY, vec![0x477f_ff00, 0x4700_0000]),
        (26, 8, LOAD_FORMAT_XY, vec![0xbf80_0000, 0xc700_0000]),
        (
            58,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x3f80_0000, 0x42fe_0000, 0x437f_0000, 0x4300_0000],
        ),
        (
            59,
            0,
            LOAD_FORMAT_XYZW,
            vec![0x3f80_0000, 0x42fe_0000, 0xbf80_0000, 0xc300_0000],
        ),
        (
            67,
            8,
            LOAD_FORMAT_XYZW,
            vec![0x477f_ff00, 0x4700_0000, 0x4700_0100, 0x46ff_fe00],
        ),
        (
            68,
            8,
            LOAD_FORMAT_XYZW,
            vec![0xbf80_0000, 0xc700_0000, 0xc6ff_fe00, 0x46ff_fe00],
        ),
    ];
    for (format, _) in TYPED_FORMATS {
        let here = cases.iter().any(|case| case.0 == format);
        let packed = PACKED_CASES.iter().any(|case| case.0 == format);
        assert!(here != packed, "format {format}");
    }
    for (format, offset, line, want) in cases {
        let mut wave = typed_wave(format, XYZW, offset);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("format {format}: {e}"));
        assert_eq!(typed_read(&wave, want.len()), want, "format {format}");
    }
    assert_eq!(Wave64::refusal(&decoded(LOAD_FORMAT_XYZW)), None);
}

/// (format, dword, channels) of each packed format. The channels were put
/// in the dword, and the dwords they give worked out in exact rationals,
/// apart from the interpreter, as in the test above: each number's ends,
/// each float's 1.0, infinity, least and greatest subnormal and greatest
/// number, and every channel of its own value, so that none can be taken for
/// another.
const PACKED_CASES: [(u32, u32, &[u32]); 19] = [
    // 10_11_11_FLOAT
    (36, 0x7020_03c0, &[0x3f80_0000, 0x4000_0000, 0x3f00_0000]),
    // 10_11_11_FLOAT
    (36, 0x007d_f801, &[0x3580_0000, 0x477e_0000, 0x3600_0000]),
    // 10_11_11_FLOAT
    (36, 0xf801_ffc0, &[0x7f80_0000, 0x387c_0000, 0x7f80_0000]),
    // 10_11_11_FLOAT
    (36, 0xf7fe_07bf, &[0x477e_0000, 0x7f80_0000, 0x477c_0000]),
    // 11_11_10_FLOAT
    (43, 0x7010_01e0, &[0x3f80_0000, 0x4000_0000, 0x3f00_0000]),
    // 11_11_10_FLOAT
    (43, 0x003e_fc01, &[0x3600_0000, 0x477e_0000, 0x3580_0000]),
    // 11_11_10_FLOAT
    (43, 0xf800_ffe0, &[0x7f80_0000, 0x387c_0000, 0x7f80_0000]),
    // 10_10_10_2_UNORM
    (
        44,
        0x8000_1ffd,
        &[0x3eaa_aaab, 0x3f80_0000, 0x3a80_2008, 0x3f00_2008],
    ),
    // 10_10_10_2_SNORM
    (
        45,
        0xffdf_f802,
        &[0xbf80_0000, 0xbf80_0000, 0x3f80_0000, 0xbb00_4020],
    ),
    // 10_10_10_2_SNORM
    (
        45,
        0x0000_1807,
        &[0xbf80_0000, 0xbf80_0000, 0x3b00_4020, 0x0000_0000],
    ),
    // 10_10_10_2_UINT
    (
        48,
        0x8000_1ffe,
        &[0x0000_0002, 0x0000_03ff, 0x0000_0001, 0x0000_0200],
    ),
    // 10_10_10_2_SINT
    (
        49,
        0x8000_1ffe,
        &[0xffff_fffe, 0xffff_ffff, 0x0000_0001, 0xffff_fe00],
    ),
    // 2_10_10_10_UNORM
    (
        50,
        0xa000_07ff,
        &[0x3f80_0000, 0x3a80_2008, 0x3f00_2008, 0x3f2a_aaab],
    ),
    // 2_10_10_10_SNORM
    (
        51,
        0xbff7_fe00,
        &[0xbf80_0000, 0x3f80_0000, 0xbb00_4020, 0xbf80_0000],
    ),
    // 2_10_10_10_SNORM
    (
        51,
        0x4000_0601,
        &[0xbf80_0000, 0x3b00_4020, 0x0000_0000, 0x3f80_0000],
    ),
    // 2_10_10_10_USCALED
    (
        52,
        0xa000_07ff,
        &[0x447f_c000, 0x3f80_0000, 0x4400_0000, 0x4000_0000],
    ),
    // 2_10_10_10_SSCALED
    (
        53,
        0xa007_ffff,
        &[0xbf80_0000, 0x43ff_8000, 0xc400_0000, 0xc000_0000],
    ),
    // 2_10_10_10_UINT
    (
        54,
        0xa000_07ff,
        &[0x0000_03ff, 0x0000_0001, 0x0000_0200, 0x0000_0002],
    ),
    // 2_10_10_10_SINT
    (
        55,
        0xa007_ffff,
        &[0xffff_ffff, 0x0000_01ff, 0xffff_fe00, 0xffff_fffe],
    ),
];

#[test]
fn a_packed_typed_load_makes_each_channel_from_its_bits_of_one_dword() {
    for (format, dword, want) in PACKED_CASES {
        let mut wave = typed_wave(format, XYZW, 4);
        wave.memory.dwords[1] = dword;
        let line = [LOAD_FORMAT_XYZ, LOAD_FORMAT_XYZW][want.len() - 3];
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("format {format}: {e}"));
        let got = typed_read(&wave, want.len());
        assert_eq!(got, want, "format {format} {dword:#x}: {got:x?}");
    }
}

#[test]
fn a_typed_formats_channels_are_its_names_from_the_last_up() {
    // `tbuffer_load_format_x v4, v1, s[0:3], 0 offen` of each format field:
    // the disassembler's name for it lists its channels' bits from the
    // highest. The 14 formats of these names that the vendor's RDNA 2 table
    // does not list are refused, with every number that has no name.
    const NOT_LISTED: [u32; 14] = [30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 46, 47];
    let numbers = [
        (Number::Unorm, "UNORM"),
        (Number::Snorm, "SNORM"),
        (Number::Uscaled, "USCALED"),
        (Number::Sscaled, "SSCALED"),
        (Number::Uint, "UINT"),
        (Number::Sint, "SINT"),
        (Number::Float, "FLOAT"),
    ];
    for format in 0..1 << 7 {
        let words = [0xe800_1000 | format << 19, 0x8000_0401];
        let text = anaconda_rdna::decode(&words, 0).unwrap().0.to_string();
        let name = match text.split_once("BUF_FMT_") {
            Some((_, rest)) => rest.split(']').next().unwrap(),
            // MTBUF's default, which is not printed.
            None if format == 1 => "8_UNORM",
            None => "INVALID",
        };
        let Some((bits, number)) = name.rsplit_once('_') else {
            assert_eq!(Typed::of(format), Err(FORMAT), "{format}: {name}");
            continue;
        };
        if NOT_LISTED.contains(&format) {
            assert_eq!(Typed::of(format), Err(FORMAT), "{format}: {name}");
            continue;
        }
        let typed = Typed::of(format).unwrap_or_else(|e| panic!("{format}: {name}: {e}"));
        let bits: Vec<u8> = bits.split('_').rev().map(|b| b.parse().unwrap()).collect();
        let channels = usize::from(typed.channels);
        assert_eq!(typed.bits[..channels], bits, "{format}: {name}");
        assert!(typed.bits[channels..].iter().all(|b| *b == 0), "{name}");
        let (_, number) = numbers
            .iter()
            .find(|(_, n)| *n == number)
            .map(|n| (n.1, n.0))
            .unwrap();
        assert_eq!(typed.number, number, "{format}: {name}");
        let whole = bits.iter().all(|b| *b == bits[0]);
        assert_eq!(typed.bytes, if whole { bits[0] / 8 } else { 4 }, "{name}");
        let all: u32 = bits.iter().map(|b| u32::from(*b)).sum();
        assert_eq!(typed.element_bytes(), u64::from(all / 8), "{name}");
    }
}

#[test]
fn a_float_of_11_or_10_bits_is_the_number_its_exponent_and_fraction_give() {
    // Every one (D3D11.3 §3.1.6): 5 bits of exponent, then the fraction; a
    // double holds each exactly, and so does the half float a `d16` load
    // gives.
    let formats = [
        (FORMAT_10_11_11_FLOAT, [11, 11, 10]),
        (FORMAT_11_11_10_FLOAT, [10, 11, 11]),
    ];
    for (format, widths) in formats {
        let typed = Typed::of(format).unwrap();
        for (c, bits) in widths.into_iter().enumerate() {
            let fraction_bits = bits - 5;
            for raw in 0..1u32 << bits {
                let (exponent, fraction) = (raw >> fraction_bits, raw & ((1 << fraction_bits) - 1));
                let fraction_of_1 = f64::from(fraction) / f64::from(1 << fraction_bits);
                let value = match (exponent, fraction) {
                    (0, _) => fraction_of_1 * 2f64.powi(-14),
                    (31, 0) => f64::INFINITY,
                    (31, _) => {
                        assert_eq!(typed.channel(c, raw), Err(HALF_NAN), "{bits}: {raw:#x}");
                        continue;
                    }
                    _ => (1.0 + fraction_of_1) * 2f64.powi(exponent as i32 - 15),
                };
                let made = typed.channel(c, raw).unwrap();
                assert_eq!(f64::from(f32::from_bits(made)), value, "{bits}: {raw:#x}");
                assert_eq!(
                    typed.widened(typed.narrowed(made)),
                    made,
                    "{bits}: {raw:#x}"
                );
                assert_eq!(typed.stored(c, made), Ok(raw), "{bits}: {raw:#x}");
            }
        }
    }
}

#[test]
fn an_mtbuf_load_reads_by_its_own_format() {
    // Word 3 names a format not read: the instruction's overrides it.
    let cases: [(Line, u32, Vec<u32>); 5] = [
        (
            TLOAD_8_8_8_8_UNORM_XYZW,
            0,
            vec![0x3b80_8081, 0x3efe_feff, 0x3f80_0000, 0x3f00_8081],
        ),
        (TLOAD_32_FLOAT_X, 4, vec![0x3c00_c000]),
        (TLOAD_16_16_FLOAT_XY, 4, vec![0xc000_0000, 0x3f80_0000]),
        (
            TLOAD_32_32_32_UINT_XYZ,
            0,
            vec![0x80ff_7f01, 0x3c00_c000, 0x8000_ffff],
        ),
        (TLOAD_8_UNORM_X, 2, vec![FLOAT_ONE]),
    ];
    for (line, offset, want) in cases {
        let mut wave = typed_wave(FORMAT_10_11_11_UNORM, XYZW, offset);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{}: {e}", line.0));
        assert_eq!(typed_read(&wave, want.len()), want, "{}", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
}

const LOAD_D16_X: Line = (
    "buffer_load_format_d16_x v4, v1, s[0:3], 0 offen",
    &[0xe2001000, 0x80000401],
);
const LOAD_D16_XY: Line = (
    "buffer_load_format_d16_xy v4, v1, s[0:3], 0 offen",
    &[0xe2041000, 0x80000401],
);
const LOAD_D16_XYZ: Line = (
    "buffer_load_format_d16_xyz v[4:5], v1, s[0:3], 0 offen",
    &[0xe2081000, 0x80000401],
);
const LOAD_D16_XYZW: Line = (
    "buffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 offen",
    &[0xe20c1000, 0x80000401],
);
const LOAD_D16_IDX_XYZ: Line = (
    "buffer_load_format_d16_xyz v[4:5], v1, s[0:3], 0 idxen",
    &[0xe2082000, 0x80000401],
);
const TLOAD_D16_X: Line = (
    "tbuffer_load_format_d16_x v4, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen",
    &[0xe8b01000, 0x80200401],
);
const TLOAD_D16_XY: Line = (
    "tbuffer_load_format_d16_xy v4, v1, s[0:3], 0 format:[BUF_FMT_16_16_FLOAT] offen",
    &[0xe8e91000, 0x80200401],
);
const TLOAD_D16_XYZ: Line = (
    "tbuffer_load_format_d16_xyz v[4:5], v1, s[0:3], 0 format:[BUF_FMT_32_32_32_UINT] offen",
    &[0xea421000, 0x80200401],
);
const TLOAD_D16_XYZW: Line = (
    "tbuffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen",
    &[0xe9c31000, 0x80200401],
);
/// The high half of an [`UNTOUCHED`] VGPR, which a `d16` load keeps.
const KEPT_HIGH: u32 = UNTOUCHED & 0xffff_0000;

#[test]
fn a_d16_load_packs_two_results_a_vgpr_and_keeps_the_half_none_replaces() {
    // (load, format, the first three dwords read, v4 and v5). The halves
    // were worked out by hand from D3D's quotients and the binary16 format.
    let cases: [(Line, u32, [u32; 3], [u32; 2]); 20] = [
        // 1, 1/1023, 512/1023 and 2/3; then -1, 1, -1/511 and 1.
        (
            LOAD_D16_XYZW,
            FORMAT_2_10_10_10_UNORM,
            [0xa000_07ff, 0, 0],
            [0x1401_3c00, 0x3955_3801],
        ),
        (
            LOAD_D16_XYZW,
            51,
            [0x7ff7_fe00, 0, 0],
            [0x3c00_bc00, 0x3c00_9802],
        ),
        // 511, -512, -1 and -2; then the bytes 1, 255, 128 and 7.
        (
            LOAD_D16_XYZW,
            FORMAT_2_10_10_10_SSCALED,
            [0xbff8_01ff, 0, 0],
            [0xe000_5ffc, 0xc000_bc00],
        ),
        (
            LOAD_D16_XYZW,
            58,
            [0x0780_ff01, 0, 0],
            [0x5bf8_3c00, 0x4700_5800],
        ),
        // The least subnormal, the greatest number and infinity, each moved
        // up to be a half float.
        (
            LOAD_D16_XYZ,
            FORMAT_10_11_11_FLOAT,
            [0xf83d_f801, 0, 0],
            [0x7bf0_0010, KEPT_HIGH | 0x7c00],
        ),
        // 1/255, 127/255, 1 and 128/255, each the nearest half.
        (
            LOAD_D16_XYZW,
            56,
            [0x80ff_7f01, 0, 0],
            [0x37f8_1c04, 0x3804_3c00],
        ),
        (
            LOAD_D16_XYZ,
            FORMAT_8_8_8_8_UINT,
            [0x80ff_7f01, 0, 0],
            [0x007f_0001, KEPT_HIGH | 0x00ff],
        ),
        // -1 and -128, sign-extended.
        (
            LOAD_D16_XY,
            19,
            [0x5555_80ff, 0, 0],
            [0xff80_ffff, UNTOUCHED],
        ),
        (
            LOAD_D16_X,
            FORMAT_16_FLOAT,
            [0x3c00_c000, 0, 0],
            [KEPT_HIGH | 0xc000, UNTOUCHED],
        ),
        // A half denormal and an infinity are kept as they are.
        (
            LOAD_D16_XY,
            29,
            [0xfc00_0001, 0, 0],
            [0xfc00_0001, UNTOUCHED],
        ),
        // Single floats toward zero: 1 and almost a half's unit more, and
        // 65536, past the largest half, which it gives; a denormal is 0.
        (
            LOAD_D16_XY,
            64,
            [0x3f80_1fff, 0x4780_0000, 0],
            [0x7bff_3c00, UNTOUCHED],
        ),
        (
            LOAD_D16_XY,
            64,
            [0x8000_0001, 0xff80_0000, 0],
            [0xfc00_8000, UNTOUCHED],
        ),
        // A single NaN is a quiet half one, with its sign.
        (
            LOAD_D16_X,
            FORMAT_32_FLOAT,
            [0xffa0_0000, 0, 0],
            [KEPT_HIGH | 0xff00, UNTOUCHED],
        ),
        // Integers clamped: the last that fits and one past it, either way.
        (
            LOAD_D16_XY,
            FORMAT_32_32_UINT,
            [0xffff, 0x8000, 0],
            [0x8000_ffff, UNTOUCHED],
        ),
        (
            LOAD_D16_XY,
            FORMAT_32_32_UINT,
            [0x1_0000, u32::MAX, 0],
            [u32::MAX, UNTOUCHED],
        ),
        (
            LOAD_D16_XY,
            63,
            [0xffff_7fff, 0x8000, 0],
            [0x7fff_8000, UNTOUCHED],
        ),
        (
            LOAD_D16_XY,
            63,
            [0xffff_8000, 0x7fff, 0],
            [0x7fff_8000, UNTOUCHED],
        ),
        // The instruction's own format: single floats, half floats, dwords.
        (
            TLOAD_D16_X,
            FORMAT_10_11_11_UNORM,
            [0xbf80_0000, 0, 0],
            [KEPT_HIGH | 0xbc00, UNTOUCHED],
        ),
        (
            TLOAD_D16_XY,
            FORMAT_10_11_11_UNORM,
            [0x3c00_c000, 0, 0],
            [0x3c00_c000, UNTOUCHED],
        ),
        (
            TLOAD_D16_XYZ,
            FORMAT_10_11_11_UNORM,
            [1, 2, 3],
            [0x0002_0001, KEPT_HIGH | 3],
        ),
    ];
    let read = |wave: &Wave64| [wave.vgpr(4, 5), wave.vgpr(5, 5)];
    for (line, format, memory, want) in cases {
        let what = format!("{} format {format}", line.0);
        let mut wave = typed_wave(format, XYZW, 0);
        wave.memory.dwords[..3].copy_from_slice(&memory);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(read(&wave), want, "{what}: {:x?}", read(&wave));
        assert_eq!(wave.vgpr(4, 1), UNTOUCHED, "{what}: an inactive lane");
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{what}");
    }
    // The instruction's 8_8_8_8_UNORM, by the selects w, 0, 1 and x.
    let selects = [SELECT_X + 3, SELECT_ZERO, SELECT_ONE, SELECT_X];
    let mut wave = typed_wave(FORMAT_10_11_11_UNORM, selects, 0);
    run(&mut wave, &[TLOAD_D16_XYZW, ENDPGM]).unwrap();
    assert_eq!(read(&wave), [0x0000_3804, 0x1c04_3c00]);
}

#[test]
fn a_d16_load_of_16_bit_scaled_channels_is_refused_by_the_descriptors_format() {
    for format in [9, 10, 25, 26, 67, 68] {
        let mut wave = typed_wave(format, XYZW, 0);
        let before = (snapshot(&wave), low_vgprs(&wave));
        let refused = refusal(run(&mut wave, &[LOAD_D16_X, ENDPGM]));
        assert_eq!(refused, FORMAT, "format {format}");
        assert!((snapshot(&wave), low_vgprs(&wave)) == before);
    }
}

#[test]
fn a_d16_load_of_a_record_out_of_range_writes_zeros_and_keeps_the_high_half() {
    let mut wave = strided_wave(0, 1);
    wave.sgprs[3] = wave.sgprs[3] & !TYPED_FIELDS | typed_fields(FORMAT_8_8_8_8_UINT, XYZW);
    wave.set_vgpr(5, 5, UNTOUCHED);
    run(&mut wave, &[LOAD_D16_IDX_XYZ, ENDPGM]).unwrap();
    assert_eq!([wave.vgpr(4, 5), wave.vgpr(5, 5)], [0, KEPT_HIGH]);
}

#[test]
fn a_d16_load_rounds_every_normalized_value_to_the_nearest_half_float() {
    // Every channel of 2, 8, 10 and 16 bits. A half float from 0 to 1 is a
    // whole number of 2^-24, so the distances from c / max compare exactly.
    let units = |half: u32| match half >> 10 {
        0 => i64::from(half),
        e => i64::from(half & 0x3ff | 0x400) << (e - 1),
    };
    // (format, channel, bits): 8_UNORM, 16_UNORM and 2_10_10_10_UNORM, then
    // the SNORM of each.
    for (format, channel, bits) in [
        (1, 0, 8),
        (7, 0, 16),
        (50, 0, 10),
        (50, 3, 2),
        (2, 0, 8),
        (8, 0, 16),
        (51, 0, 10),
        (51, 3, 2),
    ] {
        let typed = Typed::of(format).unwrap();
        let number = typed.number;
        for raw in 0..1u32 << bits {
            let (sign, c, max) = match number {
                Number::Unorm => (0, i64::from(raw), (1 << bits) - 1),
                _ => {
                    let max = (1 << (bits - 1)) - 1;
                    let signed = i64::from((raw << (32 - bits)) as i32 >> (32 - bits));
                    let sign = if signed < 0 { 0x8000 } else { 0 };
                    (sign, signed.abs().min(max), max)
                }
            };
            let half = typed.narrowed(typed.channel(channel, raw).unwrap());
            assert_eq!(half & 0x8000, sign, "{number:?} {raw:#x}");
            let magnitude = half & 0x7fff;
            let off = |half: u32| (units(half) * max - (c << 24)).abs();
            assert!(
                off(magnitude) < off(magnitude + 1)
                    && (magnitude == 0 || off(magnitude) < off(magnitude - 1)),
                "{number:?} {raw:#x} gave {half:#x}"
            );
        }
    }
}

#[test]
fn a_typed_loads_channel_selects_give_0_1_or_a_channel() {
    // 8_8_8_8_UINT selected w, 0, 1 and x: an integer format's 1 is 1.
    let selects = [SELECT_X + 3, SELECT_ZERO, SELECT_ONE, SELECT_X];
    let mut wave = typed_wave(FORMAT_8_8_8_8_UINT, selects, 0);
    run(&mut wave, &[LOAD_FORMAT_XYZW, ENDPGM]).unwrap();
    assert_eq!(typed_read(&wave, 4), [0x80, 0, 1, 1]);

    // One channel of 32_FLOAT filled to four: a float format's 1 is 1.0.
    let selects = [SELECT_X, SELECT_ZERO, SELECT_ONE, SELECT_ONE];
    let mut wave = typed_wave(FORMAT_32_FLOAT, selects, 0);
    run(&mut wave, &[LOAD_FORMAT_XYZW, ENDPGM]).unwrap();
    assert_eq!(typed_read(&wave, 4), [0x80ff_7f01, 0, FLOAT_ONE, FLOAT_ONE]);

    // And a scaled one's, packed or not, signed or not: w of
    // 2_10_10_10_SSCALED is -2, of 8_8_8_8_SSCALED -128 and of
    // 8_8_8_8_USCALED 128.
    let selects = [SELECT_X + 3, SELECT_ZERO, SELECT_ONE, SELECT_ONE];
    for (format, w) in [
        (FORMAT_2_10_10_10_SSCALED, -2.0f32),
        (FORMAT_8_8_8_8_SSCALED, -128.0),
        (FORMAT_8_8_8_8_USCALED, 128.0),
    ] {
        let mut wave = typed_wave(format, selects, 0);
        run(&mut wave, &[LOAD_FORMAT_XYZW, ENDPGM]).unwrap();
        assert_eq!(typed_read(&wave, 4), [w.to_bits(), 0, FLOAT_ONE, FLOAT_ONE]);
    }

    // Only the selects of the dwords written are checked: a reserved z
    // and a w past 16_16_SNORM's two channels are left alone by xy.
    let selects = [SELECT_X + 1, SELECT_X, SELECT_RESERVED, SELECT_X + 3];
    let mut wave = typed_wave(FORMAT_16_16_SNORM, selects, 12);
    run(&mut wave, &[LOAD_FORMAT_XY, ENDPGM]).unwrap();
    assert_eq!(typed_read(&wave, 2), [FLOAT_ONE, FLOAT_MINUS_ONE]);
}

#[test]
fn a_typed_load_not_modelled_writes_nothing() {
    let unchanged = |_: &mut Wave64| {};
    // 6 bytes of a host-written view: an 8-byte element does not fit.
    let bound_6 = |wave: &mut Wave64| {
        wave.sgprs[1] = (MEMORY_BASE >> u32::BITS) as u32;
        wave.sgprs[2] = 6;
        wave.sgprs[3] = RAW_BOUNDED & !TYPED_FIELDS | wave.sgprs[3] & TYPED_FIELDS;
    };
    let not_a_buffer = |wave: &mut Wave64| wave.sgprs[3] |= TYPE_BITS;
    let reserved = [SELECT_RESERVED, SELECT_X + 1, SELECT_X + 2, SELECT_X + 3];
    let last_dwords = (MEMORY_DWORDS - 2) * DWORD_BYTES as u32;
    type Case = (
        &'static str,
        u32,
        [u32; 4],
        u32,
        Line,
        fn(&mut Wave64),
        Refusal,
    );
    let cases: [Case; 15] = [
        (
            "10_11_11_UNORM",
            FORMAT_10_11_11_UNORM,
            XYZW,
            0,
            LOAD_FORMAT_X,
            unchanged,
            FORMAT,
        ),
        (
            "INVALID",
            FORMAT_INVALID,
            XYZW,
            0,
            LOAD_FORMAT_X,
            unchanged,
            FORMAT,
        ),
        // Byte 2 of a packed element's dword is where no channel starts.
        (
            "a packed element at byte 2",
            FORMAT_2_10_10_10_UNORM,
            XYZW,
            2,
            LOAD_FORMAT_X,
            unchanged,
            UNALIGNED,
        ),
        (
            "a packed element's missing channel",
            FORMAT_10_11_11_FLOAT,
            XYZW,
            0,
            LOAD_FORMAT_XYZW,
            unchanged,
            SELECT,
        ),
        (
            "past the table",
            FORMAT_PAST_TABLE,
            XYZW,
            0,
            LOAD_FORMAT_X,
            unchanged,
            FORMAT,
        ),
        (
            "a reserved select",
            FORMAT_32_UINT,
            reserved,
            0,
            LOAD_FORMAT_X,
            unchanged,
            SELECT,
        ),
        (
            "a select of a missing channel",
            FORMAT_16_16_UINT,
            XYZW,
            0,
            LOAD_FORMAT_XYZ,
            unchanged,
            SELECT,
        ),
        (
            "16 bits at an odd byte",
            FORMAT_16_UINT,
            XYZW,
            1,
            LOAD_FORMAT_X,
            unchanged,
            UNALIGNED,
        ),
        (
            "32 bits at byte 2",
            FORMAT_32_UINT,
            XYZW,
            2,
            LOAD_FORMAT_X,
            unchanged,
            UNALIGNED,
        ),
        (
            "a half-float NaN",
            FORMAT_16_FLOAT,
            XYZW,
            HALF_NAN_BYTE,
            LOAD_FORMAT_X,
            unchanged,
            HALF_NAN,
        ),
        (
            "past the memory",
            FORMAT_32_32_32_32_UINT,
            XYZW,
            last_dwords,
            LOAD_FORMAT_XYZW,
            unchanged,
            NOT_GIVEN,
        ),
        (
            "past a bound",
            FORMAT_32_32_UINT,
            XYZW,
            0,
            LOAD_FORMAT_XY,
            bound_6,
            NOT_GIVEN,
        ),
        (
            "not a buffer",
            FORMAT_32_UINT,
            XYZW,
            0,
            LOAD_FORMAT_X,
            not_a_buffer,
            DESCRIPTOR,
        ),
        // The descriptor's shape is named before the format, the format
        // before the selects.
        (
            "shape and format",
            FORMAT_10_11_11_UNORM,
            XYZW,
            0,
            LOAD_FORMAT_X,
            not_a_buffer,
            DESCRIPTOR,
        ),
        (
            "format and select",
            FORMAT_10_11_11_UNORM,
            reserved,
            0,
            LOAD_FORMAT_X,
            unchanged,
            FORMAT,
        ),
    ];
    for (what, format, selects, offset, line, change, want) in cases {
        let mut wave = typed_wave(format, selects, offset);
        change(&mut wave);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{what}");
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{what} wrote"
        );
        // With no lane active nothing is read, the descriptor included.
        wave.exec = 0;
        run(&mut wave, &[line, ENDPGM]).unwrap();
    }

    // Inside a bound it reads.
    let mut wave = typed_wave(FORMAT_32_32_UINT, XYZW, 0);
    bound_6(&mut wave);
    wave.sgprs[2] = 8;
    run(&mut wave, &[LOAD_FORMAT_XY, ENDPGM]).unwrap();
    assert_eq!(typed_read(&wave, 2), &TYPED_MEMORY[..2]);
}

#[test]
fn typed_forms_not_run_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 6] = [
        // A half float does not hold every 16-bit integer.
        (
            (
                "tbuffer_load_format_d16_x v4, v1, s[0:3], 0 format:[BUF_FMT_16_SSCALED] offen",
                &[0xe8501000, 0x80200401],
            ),
            FORMAT,
        ),
        (
            (
                "tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_10_11_11_UNORM] offen",
                &[0xe8f01000, 0x80000401],
            ),
            FORMAT,
        ),
        (
            (
                "tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_USCALED] offen",
                &[0xe9701000, 0x80000401],
            ),
            FORMAT,
        ),
        (
            (
                "tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_INVALID] offen",
                &[0xe8001000, 0x80000401],
            ),
            FORMAT,
        ),
        (
            (
                "buffer_load_format_x v4, v1, s[0:3], 0 offen glc",
                &[0xe0005000, 0x80000401],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "tbuffer_store_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_10_11_11_UNORM] offen",
                &[0xe8f41000, 0x80000401],
            ),
            FORMAT,
        ),
    ];
    for (line, want) in cases {
        let mut wave = typed_wave(FORMAT_32_UINT, XYZW, 0);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{} wrote",
            line.0
        );
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
}

/// [`indexed_wave`] with word 3's typed fields `format` and `selects`.
fn indexed_typed_wave(
    stride: u32,
    oob_select: u32,
    format: u32,
    selects: [u32; 4],
    offset: impl Fn(usize) -> u32,
) -> Wave64 {
    let mut wave = indexed_wave(stride, oob_select, offset);
    wave.sgprs[3] = wave.sgprs[3] & !TYPED_FIELDS | typed_fields(format, selects);
    wave
}

#[test]
fn an_indexed_typed_load_reads_its_records_element_and_0_past_the_last() {
    // OOB_SELECT 1: 32_32_32_32_UINT reads as buffer_load_dwordx4 does.
    let mut wave = indexed_typed_wave(RECORD, 1, FORMAT_32_32_32_32_UINT, XYZW, |_| 0);
    run(&mut wave, &[LOAD_FORMAT_IDX_XYZW, ENDPGM]).unwrap();
    let record = |index: u32| (0..4).map(|i| at_byte(RECORD * index + 4 * i)).collect();
    assert_eq!(
        indexed_read(&wave, 4),
        [record(0), record(4), record(RECORDS - 1), vec![0; 4]]
    );
    assert_eq!(wave.vgpr(4, 1), UNTOUCHED, "an inactive lane");

    // 8_8_8_8_UINT selected y, 0, x and w: record r's first dword is
    // 0x5000 + 4r, bytes 4r, 0x50, 0 and 0. Out of range, every dword 0.
    let selects = [SELECT_X + 1, SELECT_ZERO, SELECT_X, SELECT_X + 3];
    let mut wave = indexed_typed_wave(RECORD, 1, FORMAT_8_8_8_8_UINT, selects, |_| 0);
    run(&mut wave, &[LOAD_FORMAT_IDX_XYZW, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 4),
        [
            vec![0x50, 0, 0, 0],
            vec![0x50, 0, 16, 0],
            vec![0x50, 0, 28, 0],
            vec![0, 0, 0, 0]
        ]
    );

    // MTBUF's 16_16_16_16_SNORM over word 3's 32_32_32_32_UINT: halves
    // 0x5000 + 4r, 0, 0x5001 + 4r, 0, divided by 32767.
    let mut wave = indexed_typed_wave(RECORD, 1, FORMAT_32_32_32_32_UINT, XYZW, |_| 0);
    run(&mut wave, &[TLOAD_16_16_16_16_SNORM_IDX_XYZW, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 4),
        [
            vec![0x3f20_0140, 0, 0x3f20_0340, 0],
            vec![0x3f20_2140, 0, 0x3f20_2340, 0],
            vec![0x3f20_3940, 0, 0x3f20_3b40, 0],
            vec![0, 0, 0, 0]
        ]
    );
}

#[test]
fn an_indexed_typed_load_checks_its_whole_element() {
    // OOB_SELECT 0: an 8-byte element at byte 4 + v2 of a 16-byte record.
    // Lane 5's at 16 is past the stride and reads 0.
    let offset = |lane| if lane == 5 { 12 } else { 0 };
    let mut wave = indexed_typed_wave(RECORD, 0, FORMAT_32_32_UINT, XYZW, offset);
    run(&mut wave, &[LOAD_FORMAT_IDX_OFF_XY_4, ENDPGM]).unwrap();
    assert_eq!(
        indexed_read(&wave, 2),
        [
            vec![at_byte(4), at_byte(8)],
            vec![0, 0],
            vec![at_byte(112 + 4), at_byte(112 + 8)],
            vec![0, 0],
        ]
    );

    // OOB_SELECT 3, stride 0: the element's bytes against num_records.
    // 12 bytes hold bytes 4 to 12; 4 hold none of them, so it reads 0.
    for (records, want) in [(12, vec![at_byte(4), at_byte(8)]), (4, vec![0, 0])] {
        let mut wave = indexed_typed_wave(0, 3, FORMAT_32_32_UINT, XYZW, |_| 0);
        wave.sgprs[2] = records;
        run(&mut wave, &[LOAD_FORMAT_IDX_OFF_XY_4, ENDPGM]).unwrap();
        assert_eq!(indexed_read(&wave, 2), vec![want; INDICES.len()]);
    }

    // Lane 63's index is past the last record.
    let one_in_z = [SELECT_X, SELECT_X + 1, SELECT_ONE, SELECT_X + 3];
    type Case = (&'static str, u32, u32, u32, fn(&mut Wave64), Line, Refusal);
    let cases: [Case; 5] = [
        // Lane 5's element at byte 12 ends past the 16-byte stride.
        (
            "past the stride",
            RECORD,
            0,
            FORMAT_32_32_UINT,
            |wave| wave.set_vgpr(2, 5, 8),
            LOAD_FORMAT_IDX_OFF_XY_4,
            ELEMENT_STRADDLES,
        ),
        // Bytes 4 to 12 against 6 bytes.
        (
            "past num_records",
            0,
            3,
            FORMAT_32_32_UINT,
            |wave| wave.sgprs[2] = 6,
            LOAD_FORMAT_IDX_OFF_XY_4,
            ELEMENT_STRADDLES,
        ),
        // A packed element is one dword: bytes 4 to 8 against 6.
        (
            "a packed element past num_records",
            0,
            3,
            FORMAT_2_10_10_10_UNORM,
            |wave| wave.sgprs[2] = 6,
            LOAD_FORMAT_IDX_OFF_XY_4,
            ELEMENT_STRADDLES,
        ),
        (
            "out of range, selecting 1",
            RECORD,
            1,
            FORMAT_32_32_32_32_UINT,
            |_| {},
            LOAD_FORMAT_IDX_XYZW,
            SELECTS_ONE,
        ),
        (
            "not a buffer",
            RECORD,
            1,
            FORMAT_32_32_32_32_UINT,
            |wave| wave.sgprs[3] |= TYPE_BITS,
            LOAD_FORMAT_IDX_XYZW,
            DESCRIPTOR,
        ),
    ];
    for (what, stride, oob_select, format, change, line, want) in cases {
        let selects = if want == SELECTS_ONE { one_in_z } else { XYZW };
        let mut wave = indexed_typed_wave(stride, oob_select, format, selects, |_| 0);
        change(&mut wave);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{what}");
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == before,
            "{what} wrote"
        );
    }

    // A select of 1 in range gives the format's 1.
    let mut wave = indexed_typed_wave(RECORD, 1, FORMAT_32_32_32_32_UINT, one_in_z, |_| 0);
    wave.exec &= !(1 << 63);
    run(&mut wave, &[LOAD_FORMAT_IDX_XYZW, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(6, 0), 1);
}

/// Typed loads after the descriptor of the tests' memory is built, as a
/// shader builds it (s0 = 0xffffff00, s1 = 0x10001, s2 = -1, then s3), each
/// lane's offset from v0. The WARP corpus (`anaconda-shader`'s tests) runs
/// these too, on memory of other values.
const TYPED_FLOWS: [&[u32]; 7] = [
    // s3 = 8_8_8_8_UNORM selecting xyzw; v_and_b32 v1, 0x3fc, v0;
    // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1103_8fac,
        0x3602_00ff,
        0x0000_03fc,
        0xe00c_1000,
        0x8000_0401,
    ],
    // s3 = 16_16_16_16_SNORM selecting w, z, 1, 0; v1 = v0 & 0x3f6.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1104_2077,
        0x3602_00ff,
        0x0000_03f6,
        0xe00c_1000,
        0x8000_0401,
    ],
    // s3 = 8_SNORM; v1 = v0 & 0x3ff, every byte;
    // buffer_load_format_x v4, v1, s[0:3], 0 offen.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1100_2fac,
        0x3602_00ff,
        0x0000_03ff,
        0xe000_1000,
        0x8000_0401,
    ],
    // s3 = 32_UINT, overridden by
    // tbuffer_load_format_xy v[4:5], v1, s[0:3], 0
    // format:[BUF_FMT_16_16_FLOAT] offen; v1 = v0 & 0x3fc.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_03fc,
        0xe8e9_1000,
        0x8000_0401,
    ],
    // tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_16_SINT]
    // offen; v1 = v0 & 0x3fe.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_03fe,
        0xe860_1000,
        0x8000_0401,
    ],
    // Indexed: s1 = 0x100001 (stride 16), s2 = 48 records, s3 =
    // 8_8_SINT selecting y, x through OOB_SELECT 0; v1 = v0 & 63 (records
    // 48 to 63 out of range), v2 = v0 & 30 (bytes past the stride out of
    // range); buffer_load_format_xy v[4:5], v[1:2], s[0:3], 0 idxen offen
    // offset:4.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_03b0,
        0xbe83_03ff,
        0x0101_3025,
        0x3602_00bf,
        0x3604_009e,
        0xe004_3004,
        0x8000_0401,
    ],
    // Indexed: s2 = 64 records, s3 = 32_32_32_32_FLOAT through
    // OOB_SELECT 1; v1 = v0 & 0x7f (records 64 on out of range);
    // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 idxen.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_03c0,
        0xbe83_03ff,
        0x1104_dfac,
        0x3602_00ff,
        0x0000_007f,
        0xe00c_2000,
        0x8000_0401,
    ],
];

#[test]
fn typed_flows_read_through_the_descriptor_they_build() {
    // Lane 8 of each, v0 = 8 and the memory's dword i 0x5000 + i: worked
    // out as the format table's dwords were.
    let wants: [Vec<u32>; 7] = [
        // Bytes 2, 0x50, 0, 0 by 255.
        vec![0x3c00_8081, 0x3ea0_a0a1, 0, 0],
        // Halves 0x5000, 0, 0x5001, 0 selected w, z, 1, 0.
        vec![0, 0x3f20_0340, FLOAT_ONE, 0],
        // Byte 2 by 127.
        vec![0x3c81_0204],
        // Half floats 0x5002 and 0.
        vec![0x4200_4000, 0],
        // 0x5002 sign-extended from 16 bits.
        vec![0x5002],
        // Record 8, byte 12: dword 35, bytes 0x23 and 0x50, selected y, x.
        vec![0x50, 0x23],
        // Record 8: dwords 32 to 35.
        vec![0x5020, 0x5021, 0x5022, 0x5023],
    ];
    for (flow, want) in TYPED_FLOWS.iter().zip(wants) {
        let mut wave = memory_wave();
        wave.exec = ALL_LANES;
        fill(&mut wave, 0, |lane| lane as u32);
        let program = [flow, &[ENDPGM.1[0]][..]].concat();
        wave.run(&program, STEP_LIMIT).unwrap();
        let got: Vec<u32> = (0..want.len() as u8).map(|i| wave.vgpr(4 + i, 8)).collect();
        assert_eq!(got, want, "{flow:x?}");
    }
}

// --- A wave launched with only some lanes ----------------------------------

const MOV_V1_S0: Line = ("v_mov_b32_e32 v1, s0", &[0x7e020200]);
const EXPORT_PARAM0_V1: Line = ("exp param0 v1, v1, v1, v1", &[0xf800020f, 0x01010101]);
const ADD_V1_V0_10: Line = ("v_add_nc_u32_e32 v1, 10, v0", &[0x4a02008a]);
const MOV_S1_EXEC_LO: Line = ("s_mov_b32 s1, exec_lo", &[0xbe81037e]);
const MOV_EXEC_2: Line = ("s_mov_b64 exec, 2", &[0xbefe0482]);
pub(crate) const WQM_EXEC_EXEC: Line = ("s_wqm_b64 exec, exec", &[0xbefe0a7e]);
pub(crate) const MOV_S4_EXEC: Line = ("s_mov_b64 s[4:5], exec", &[0xbe84047e]);
pub(crate) const BCNT1_S4: Line = ("s_bcnt1_i32_b64 s0, s[4:5]", &[0xbe801004]);
const LSHL_ADD_VCC_LO: Line = (
    "v_lshl_add_u32 v1, v0, v2, vcc_lo",
    &[0xd7460001, 0x01aa0500],
);
const MOV_V1_VCC_LO: Line = ("v_mov_b32_e32 v1, vcc_lo", &[0x7e02026a]);
const CSELECT_VCC_EXEC: Line = ("s_cselect_b64 vcc, vcc, exec", &[0x85ea7e6a]);
const CSELECT_EXECZ: Line = ("s_cselect_b32 s1, src_execz, s0", &[0x850100fc]);

/// The instructions that reach another lane or read a lane's number.
const CROSSING: [Line; 11] = [
    MBCNT_LO_ALL,
    MBCNT_HI_ALL,
    READLANE_40,
    WRITELANE_63,
    DPP_SHR,
    DPP_QUAD_REVERSE,
    DPP8_REVERSE_FI,
    PERMLANE,
    SWIZZLE_QUAD,
    BPERMUTE,
    PERMUTE,
];

#[test]
fn a_lane_alone_is_lane_0_of_a_wave_of_its_own_and_runs_as_it_did() {
    let mut whole = source_wave();
    whole.exec = 1 << 40 | 1 << 3;
    whole.vcc = 1 << 40 | 1;
    whole.sgprs[7] = 77;
    (whole.half_toward_zero, whole.vgpr_count) = (true, 9);
    whole.set_attribute(2, 1, 40, 0x21);
    whole.set_attribute_param(2, 1, Param::P10, 40, 0x10);
    whole.set_attribute_param(2, 1, Param::P20, 40, 0x20);
    let mut alone = whole.alone(40);
    assert_eq!((alone.launched, alone.exec), (1, 1));
    assert_eq!(alone.vcc, 1, "its own bit of VCC, as lane 0's");
    assert_eq!(whole.alone(3).vcc, 0);
    assert_eq!(alone.sgprs[7], 77);
    assert_eq!((alone.half_toward_zero, alone.vgpr_count), (true, 9));
    assert_eq!(alone.vgpr(0, 0), SOURCE + 40);
    assert_eq!(alone.attribute(2, 1, 0), 0x21);
    assert_eq!(alone.attribute_param(2, 1, Param::P10, 0), 0x10);
    assert_eq!(alone.attribute_param(2, 1, Param::P20, 0), 0x20);
    assert_eq!(alone.vgpr(0, 3), 0, "lane 3 was not launched");
    assert_eq!(whole.alone(4).exec, 0, "a lane that was not active");

    run(&mut whole, &[ADD_V1_V0_10, READFIRSTLANE, ENDPGM]).unwrap();
    run(&mut alone, &[ADD_V1_V0_10, READFIRSTLANE, ENDPGM]).unwrap();
    assert_eq!(alone.vgpr(1, 0), whole.vgpr(1, 40));
    assert_eq!(alone.vgpr(1, 1), 0, "only its own lane is written");
    // The first active lane of the wave of one lane is that lane.
    assert_eq!(alone.sgprs[2], SOURCE + 40);
    assert_eq!(whole.sgprs[2], SOURCE + 3);
}

#[test]
fn a_lane_that_was_not_launched_may_not_become_active() {
    let mut wave = source_wave().alone(5);
    let before = snapshot(&wave);
    // Scalar instructions run whatever EXEC holds; the next lane
    // instruction is refused and writes nothing.
    let widened = [MOV_EXEC_NEG_1, MOV_S1_EXEC_LO, MOV_V1_7, ENDPGM];
    let stopped = refusal(run(&mut wave, &widened));
    assert_eq!(stopped, LANE_NOT_LAUNCHED);
    assert_eq!(wave.sgprs[1], u32::MAX, "the scalar move ran");
    assert!(snapshot(&wave).5 == before.5, "wrote a VGPR");

    // The lane read first would be lane 1, which was not launched; and a
    // pixel's program that adds its quad's other lanes stops when they
    // would run, unless the lane is not active itself.
    let mut wave = source_wave().alone(5);
    let stopped = refusal(run(&mut wave, &[MOV_EXEC_2, READFIRSTLANE, ENDPGM]));
    assert_eq!(stopped, LANE_NOT_LAUNCHED);
    let quad = [WQM_EXEC_EXEC, MOV_V1_7, ENDPGM];
    let mut wave = source_wave().alone(5);
    assert_eq!(refusal(run(&mut wave, &quad)), LANE_NOT_LAUNCHED);
    assert_eq!(wave.exec, 0xf);
    wave.exec = 0;
    run(&mut wave, &quad).unwrap();

    // An export is a lane instruction too.
    let mut wave = source_wave().alone(5);
    let stopped = refusal(run(&mut wave, &[MOV_EXEC_NEG_1, EXPORT_POS0, ENDPGM]));
    assert_eq!(stopped, LANE_NOT_LAUNCHED);
    assert!(wave.exports.is_empty());

    // Launched whole, every lane may be active.
    let mut wave = source_wave();
    wave.exec = 1;
    run(&mut wave, &[MOV_EXEC_NEG_1, MOV_V1_7, ENDPGM]).unwrap();
    expect(&wave, 1, |_| 7);

    // Two lanes launched: lane 1 may be active, lane 2 not.
    let mut wave = source_wave();
    (wave.launched, wave.exec) = (2, 0b11);
    run(&mut wave, &[MOV_V1_7, ENDPGM]).unwrap();
    wave.exec = 0b101;
    assert_eq!(
        refusal(run(&mut wave, &[MOV_V1_7, ENDPGM])),
        LANE_NOT_LAUNCHED
    );
}

#[test]
fn nothing_reaches_across_lanes_in_a_wave_not_launched_whole() {
    for line in CROSSING {
        assert!(crosses(&decoded(line)), "{}", line.0);
        // With no lane active too: the refusal is the instruction's.
        for exec in [1, 0] {
            let mut wave = source_wave().alone(5);
            wave.exec = exec;
            let before = snapshot(&wave);
            let stopped = refusal(run(&mut wave, &[line, ENDPGM]));
            assert_eq!(stopped, CROSSES_UNLAUNCHED, "{}", line.0);
            assert!(snapshot(&wave) == before, "{}: wrote", line.0);
        }
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
    for line in [MOV_V1_7, READFIRSTLANE, EXPORT_POS0, MOV_EXEC_NEG_1] {
        assert!(!crosses(&decoded(line)), "{}", line.0);
    }
}

#[test]
fn a_lane_mask_is_not_read_as_a_number_in_a_wave_not_launched_whole() {
    for line in [
        BCNT1_EXEC,
        FF1_EXEC,
        MOV_S1_EXECZ,
        CSELECT_EXECZ,
        MOV_V1_VCC_LO,
        // A mask shifted is one of two dwords.
        ("v_lshrrev_b64 v[4:5], v0, exec", &[0xd7000004, 0x0000fd00]),
        ("v_lshrrev_b64 v[4:5], v0, vcc", &[0xd7000004, 0x0000d500]),
        // A destination multiplied is read, and so is a third value.
        MULK_EXEC_LO,
        MULK_VCC_LO,
        LSHL_ADD_VCC_LO,
        // So is one compared with a constant.
        CMPK_EXEC_LO,
    ] {
        assert!(reads_mask_as_number(&decoded(line)), "{}", line.0);
        for exec in [1, 0] {
            let mut wave = source_wave().alone(5);
            wave.exec = exec;
            let before = snapshot(&wave);
            let stopped = refusal(run(&mut wave, &[line, ENDPGM]));
            assert_eq!(stopped, MASK_AS_NUMBER, "{}", line.0);
            assert!(snapshot(&wave) == before, "{}: wrote", line.0);
        }
        // Launched whole, it runs.
        run(&mut source_wave(), &[line, ENDPGM]).unwrap();
    }
    // Masks moved, combined and selected as masks, a mask read by lane (a
    // carry in), and a count of something else are not such a read.
    for line in [
        CSELECT_VCC_EXEC,
        MOV_S1_EXEC_LO,
        MOV_S4_EXEC,
        WQM_EXEC_EXEC,
        AND_SAVEEXEC_VCC,
        RESTORE_EXEC,
        ADD_CO_CI,
        BCNT1_S4,
        MOV_V1_7,
    ] {
        assert!(!reads_mask_as_number(&decoded(line)), "{}", line.0);
        let mut wave = source_wave().alone(5);
        wave.exec = 0;
        run(&mut wave, &[line, ENDPGM]).unwrap();
    }
}

#[test]
fn a_lane_takes_its_own_bit_of_a_selected_mask_alone_as_in_its_wave() {
    let program = program(&[
        ("v_cmp_gt_u32_e32 vcc, 3, v0", &[0x7d880083]),
        ("s_cmp_eq_u32 s0, 0", &[0xbf068000]),
        CSELECT_VCC_EXEC,
        ("v_cndmask_b32_e32 v1, 1, v0, vcc", &[0x02020081]),
        EXPORT_PARAM0_V1,
        ENDPGM,
    ]);
    for s0 in [0, 1] {
        let mut wave = Wave64::new();
        wave.exec = 0b1111_0000_1111;
        wave.sgprs[0] = s0;
        fill(&mut wave, 0, |lane| lane as u32);
        assert_eq!(packing_difference(&program, &wave, STEP_LIMIT, 1), Ok(None));
        wave.run(&program, STEP_LIMIT).unwrap();
        // VCC, the lanes below 3, where s0 is 0, and EXEC where it is not.
        let by = |lane: u32| if s0 == 1 || lane < 3 { lane } else { 1 };
        for lane in [0, 2, 3, 8, 11] {
            let got = wave.exports[&32].values[0][lane as usize];
            assert_eq!(got, by(lane), "s0 {s0}, lane {lane}");
        }
    }
}

#[test]
#[should_panic(expected = "a wave is launched with 1 to 64 lanes")]
fn a_wave_launched_with_no_lane_is_not_run() {
    let mut wave = Wave64::new();
    wave.launched = 0;
    let _ = run(&mut wave, &[MOV_V1_7, ENDPGM]);
}

#[test]
fn a_program_that_counts_its_wave_hands_on_another_value_alone() {
    let mut wave = source_wave();
    wave.exec = 0b1100;
    // Each lane exports its own value: the same alone and together.
    let own = program(&[ADD_V1_V0_10, EXPORT_PARAM0_V1, ENDPGM]);
    assert_eq!(packing_difference(&own, &wave, STEP_LIMIT, 1), Ok(None));
    // The number of active lanes is 2 together and 1 alone. Counted in a
    // copy of EXEC, no instruction is refused alone: only the values tell.
    let lines = [MOV_S4_EXEC, BCNT1_S4, MOV_V1_S0, EXPORT_PARAM0_V1, ENDPGM];
    let counted = program(&lines);
    assert_eq!(
        packing_difference(&counted, &wave, STEP_LIMIT, 1),
        Ok(Some(2))
    );
    let mut alone = wave.alone(2);
    alone.run(&counted, STEP_LIMIT).unwrap();
    assert_eq!(alone.exports[&32].values[0][0], 1);
    // One active lane counts 1 either way.
    wave.exec = 1 << 9;
    assert_eq!(packing_difference(&counted, &wave, STEP_LIMIT, 1), Ok(None));
    // A lane that stops alone differs, and a whole wave that stops gives
    // its error.
    wave.exec = 0b1100;
    let crossing = program(&[DPP_QUAD_REVERSE, EXPORT_PARAM0_V1, ENDPGM]);
    assert_eq!(
        packing_difference(&crossing, &wave, STEP_LIMIT, 1),
        Ok(Some(2))
    );
    let refused = program(&[SWIZZLE_NO_FORM, ENDPGM]);
    assert!(packing_difference(&refused, &wave, STEP_LIMIT, 1).is_err());
    // With no lane active there is no lane to differ.
    wave.exec = 0;
    assert_eq!(packing_difference(&own, &wave, STEP_LIMIT, 1), Ok(None));
}

// --- Helper lanes of a pixel's wave (docs/shader-draw-form.md §11.2) -------

const STORE_X4: Line = (
    "buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 offen",
    &[0xe0781000, 0x80000401],
);
const MOV_M0_S2: Line = ("s_mov_b32 m0, s2", &[0xbefc0302]);
pub(crate) const AND_EXEC_S4: Line = ("s_and_b64 exec, exec, s[4:5]", &[0x87fe047e]);
const AND_EXEC_S6: Line = ("s_and_b64 exec, exec, s[6:7]", &[0x87fe067e]);
const MOV_EXEC_S4: Line = ("s_mov_b64 exec, s[4:5]", &[0xbefe0404]);
/// Lane 0 of a pixel's wave launched with it alone, and its helpers.
const QUAD: u64 = 0xf;

/// A pixel's wave launched with lane 0 alone, active, as
/// [`source_wave`]'s lane 0 holds it.
fn pixel_lane() -> Wave64 {
    let mut wave = Wave64::launched_pixel(1);
    wave.exec = 1;
    fill(&mut wave, 0, |l| if l == 0 { SOURCE } else { 0 });
    wave
}

#[test]
fn a_quad_is_filled_and_its_other_lanes_are_helpers() {
    use crate::launch::{helper_lanes, quad_fill};
    assert_eq!(quad_fill(0), 0);
    assert_eq!(quad_fill(1), QUAD);
    assert_eq!(quad_fill(1 << 63 | 0b10_0000), 0xf000_0000_0000_00f0);
    assert_eq!(helper_lanes(1), 0b1110);
    assert_eq!(helper_lanes(ALL_LANES), 0, "launched whole, no helper");
    assert_eq!(helper_lanes(0b11), 0b1100);
}

#[test]
fn a_pixel_widened_to_its_quad_runs_lane_instructions_on_its_lane_only() {
    let mut wave = pixel_lane();
    run(&mut wave, &[WQM_EXEC_EXEC, MOV_V1_7, ENDPGM]).unwrap();
    assert_eq!(wave.exec, QUAD, "scalar code sees the helpers");
    expect(&wave, 1, |l| if l == 0 { 7 } else { 0 });
    // Helpers alone active: no lane runs, and nothing is refused.
    let mut wave = pixel_lane();
    wave.exec = 0b1110;
    run(&mut wave, &[MOV_V1_7, ENDPGM]).unwrap();
    expect(&wave, 1, |_| 0);
    assert_eq!(wave.exec, 0b1110);
    // `alone` keeps the wave a pixel's.
    let mut whole = Wave64::launched_pixel(LANES);
    whole.exec = 1 << 9;
    let mut alone = whole.alone(9);
    assert!(alone.pixel_quads);
    run(&mut alone, &[WQM_EXEC_EXEC, MOV_V1_7, ENDPGM]).unwrap();
}

#[test]
fn a_pixel_still_may_not_widen_past_its_quad_and_a_vertex_not_to_it() {
    let mut wave = pixel_lane();
    let widened = [MOV_EXEC_NEG_1, MOV_V1_7, ENDPGM];
    assert_eq!(refusal(run(&mut wave, &widened)), LANE_NOT_LAUNCHED);
    let mut wave = pixel_lane();
    let other_quad = [MOV_EXEC_2, WQM_EXEC_EXEC, MOV_EXEC_NEG_1, MOV_V1_7, ENDPGM];
    assert_eq!(refusal(run(&mut wave, &other_quad)), LANE_NOT_LAUNCHED);
    // A wave not a pixel's has no helpers.
    let mut wave = pixel_lane();
    wave.pixel_quads = false;
    let quad = [WQM_EXEC_EXEC, MOV_V1_7, ENDPGM];
    assert_eq!(refusal(run(&mut wave, &quad)), LANE_NOT_LAUNCHED);
}

#[test]
fn what_a_helper_would_hand_on_is_refused_by_name_and_writes_nothing() {
    let cases = [
        (CMP_LT_3_VCC, QUAD, HELPER_MASK),
        (CMP_GT_40_S4, QUAD, HELPER_MASK),
        (CMPX_GT_32, QUAD, HELPER_MASK),
        (ADD_CO, QUAD, HELPER_MASK),
        (ADD_CO_CI, QUAD, HELPER_MASK),
        (STORE_X4, QUAD, HELPER_STORE),
        // The lowest active lane a helper.
        (READFIRSTLANE, 0b0010, HELPER_FIRST),
        // A first-lane read into EXEC: the helpers put back would
        // overwrite it, whichever lane is first.
        (READFIRSTLANE_EXEC, QUAD, HELPER_MASK),
    ];
    for (line, exec, want) in cases {
        let mut wave = pixel_lane();
        wave.exec = exec;
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{}: wrote", line.0);
        assert_eq!(
            refusal_with_helpers(&decoded(line)),
            Some(want),
            "{}",
            line.0
        );
        // With no helper active it is what it was.
        let mut wave = pixel_lane();
        let ran = run(&mut wave, &[line, ENDPGM]);
        assert!(!matches!(ran, Err(Error::Refused { refusal, .. }) if refusal == want));
    }
    // A first-lane read from the held lane reads it.
    let mut wave = pixel_lane();
    wave.exec = 0b0011;
    run(&mut wave, &[READFIRSTLANE, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[2], SOURCE);
    for line in [MOV_V1_7, EXPORT_POS0, WQM_EXEC_EXEC, ATTR0_X, LOAD_X4] {
        assert_eq!(refusal_with_helpers(&decoded(line)), None, "{}", line.0);
    }
    // A move between lanes is still refused for what it is.
    let mut wave = pixel_lane();
    let crossing = [WQM_EXEC_EXEC, DPP_QUAD_REVERSE, ENDPGM];
    assert_eq!(refusal(run(&mut wave, &crossing)), CROSSES_UNLAUNCHED);
}

#[test]
fn an_export_under_helpers_records_the_held_lane() {
    let mut wave = pixel_lane();
    run(&mut wave, &[WQM_EXEC_EXEC, EXPORT_POS0, ENDPGM]).unwrap();
    let exported: Vec<u64> = wave.exports.values().map(|e| e.lanes).collect();
    assert_eq!(exported, [1]);
    assert_eq!(wave.exec, QUAD);
}

#[test]
fn a_pixel_that_widens_to_its_quad_hands_on_the_same_alone() {
    // The shape of a pixel program that widens to its quads, reads an
    // attribute (as a flat read: interpolation is §11 step 1) and narrows
    // back before it exports.
    let shape = program(&[
        MOV_S4_EXEC,
        WQM_EXEC_EXEC,
        MOV_M0_S2,
        ATTR0_X,
        AND_EXEC_S4,
        EXPORT_MRT1,
        ENDPGM,
    ]);
    let mut wave = pixel_wave(1 << 4 | 1 << 9 | 1 << 40);
    wave.pixel_quads = true;
    wave.sgprs[2] = PRIM_MASK;
    assert_eq!(packing_difference(&shape, &wave, STEP_LIMIT, 1), Ok(None));
    // The same shape interpolating as the motivating program does
    // (§11.3): I in v0, J in v1, p1 then p2 into v2.
    let interpolating = program(&[
        MOV_S4_EXEC,
        WQM_EXEC_EXEC,
        MOV_M0_S2,
        P1,
        P2,
        AND_EXEC_S4,
        EXPORT_MRT1,
        ENDPGM,
    ]);
    let mut lit = wave.clone();
    fill(&mut lit, 0, |l| HALF + l as u32);
    fill(&mut lit, 1, |_| ONE);
    for lane in 0..LANES {
        lit.set_attribute_param(0, 0, Param::P10, lane, TWO + lane as u32);
        lit.set_attribute_param(0, 0, Param::P20, lane, HALF);
        lit.set_attribute(0, 0, lane, ONE);
    }
    assert_eq!(
        packing_difference(&interpolating, &lit, STEP_LIMIT, 1),
        Ok(None)
    );
    let mut alone = lit.alone(9);
    alone.run(&interpolating, STEP_LIMIT).unwrap();
    assert_ne!(alone.vgpr(2, 0), lit.vgpr(2, 9), "v2 was interpolated");
    // A scalar write in a branch that only a helper keeps alive: lane 1 of
    // a lane's wave alone, which no lane of the whole wave is active in.
    let branch = program(&[
        MOV_S4_EXEC,
        WQM_EXEC_EXEC,
        AND_EXEC_S6,
        CBRANCH_EXECZ_1,
        MOV_S0_5,
        MOV_EXEC_S4,
        MOV_V1_S0,
        EXPORT_PARAM0_V1,
        ENDPGM,
    ]);
    set_pair(&mut wave, 6, 1 << 1);
    wave.sgprs[0] = 0;
    assert_eq!(
        packing_difference(&branch, &wave, STEP_LIMIT, 1),
        Ok(Some(4))
    );
    let mut alone = wave.alone(4);
    alone.run(&branch, STEP_LIMIT).unwrap();
    assert_eq!(alone.exports[&32].values[0][0], 5);
}

// --- A pixel's wave of whole quads (docs/shader-draw-form.md §11.7) --------

const DPP_QUAD_ROWS_0_2: Line = (
    "v_mov_b32_dpp v1, v0 quad_perm:[3,2,1,0] row_mask:0x7 bank_mask:0xf",
    &[0x7e0202fa, 0x7f001b00],
);
const DPP_QUAD_BANKS_1_3: Line = (
    "v_mov_b32_dpp v1, v0 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xe",
    &[0x7e0202fa, 0xfe001b00],
);
const DPP_XMASK_4: Line = (
    "v_mov_b32_dpp v1, v0 row_xmask:4 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff016400],
);
const DPP_SHARE_1: Line = (
    "v_mov_b32_dpp v1, v0 row_share:1 row_mask:0xf bank_mask:0xf",
    &[0x7e0202fa, 0xff015100],
);
const DPP8_QUADS: Line = (
    "v_mov_b32_dpp v1, v0 dpp8:[1,0,3,2,5,4,7,6]",
    &[0x7e0202e9, 0xde54c100],
);
const DPP8_QUADS_DIFFER: Line = (
    "v_mov_b32_dpp v1, v0 dpp8:[1,0,3,2,6,7,4,5]",
    &[0x7e0202e9, 0xb3e4c100],
);
const SWIZZLE_SWAP_2: Line = (
    "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,2)",
    &[0xd8d4081f, 0x01000000],
);
const SWIZZLE_SWAP_4: Line = (
    "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,4)",
    &[0xd8d4101f, 0x01000000],
);

/// The moves that are the same in every quad and keep to it.
const IN_QUAD: [Line; 6] = [
    DPP_QUAD_REVERSE,
    DPP_XMASK_1,
    DPP_ADD_SWAP,
    DPP8_QUADS,
    SWIZZLE_QUAD,
    SWIZZLE_SWAP_2,
];

/// The other moves: what each asks is which lane of the wave it runs in, or
/// for a lane of another quad.
const PAST_QUAD: [Line; 19] = [
    DPP_QUAD_ROWS_0_2,
    DPP_QUAD_BANKS_1_3,
    DPP_XMASK_4,
    DPP_SHARE_1,
    DPP_SHR,
    DPP_SHL_15,
    DPP_HALF_MIRROR,
    DPP8_REVERSE_FI,
    DPP8_QUADS_DIFFER,
    SWIZZLE_SWAP_4,
    SWIZZLE_SWAP_16,
    SWIZZLE_BROADCAST,
    SWIZZLE_NO_FORM,
    READLANE_40,
    WRITELANE_63,
    PERMLANE,
    MBCNT_LO_ALL,
    BPERMUTE,
    PERMUTE,
];

/// `line`'s instruction with the modifiers of `other`'s, as no encoding of
/// gfx10.3 has them together.
fn with_modifiers(line: Line, other: Line) -> Instruction {
    Instruction {
        modifiers: decoded(other).modifiers,
        ..decoded(line)
    }
}

#[test]
fn a_move_stays_in_its_quad_only_if_every_quad_moves_alike_within_itself() {
    for line in IN_QUAD {
        assert!(stays_in_quad(&decoded(line)), "{}", line.0);
    }
    for line in PAST_QUAD.into_iter().chain([MOV_V1_7, READFIRSTLANE]) {
        assert!(!stays_in_quad(&decoded(line)), "{}", line.0);
    }
    // A lane's number read through a quad's DPP is still its number.
    let counted = with_modifiers(MBCNT_LO_ALL, DPP_QUAD_REVERSE);
    assert!(!stays_in_quad(&counted));
    // The other data share moves read their offset as another thing.
    for line in [BPERMUTE, PERMUTE] {
        assert!(!stays_in_quad(&with_modifiers(line, SWIZZLE_QUAD)));
    }
    // A DPP control no name has.
    let mut reserved = decoded(DPP_QUAD_REVERSE);
    let Modifiers::Dpp16(dpp) = &mut reserved.modifiers else {
        panic!("{reserved}");
    };
    dpp.ctrl = 0x100;
    assert!(!stays_in_quad(&reserved));
}

#[test]
fn a_move_in_its_quad_runs_only_where_whole_quads_are_launched() {
    for line in IN_QUAD {
        let inst = decoded(line);
        for (launched, want) in [
            (1, Some(CROSSES_UNLAUNCHED)),
            (2, Some(CROSSES_UNLAUNCHED)),
            (6, Some(CROSSES_UNLAUNCHED)),
            (QUAD_LANES, None),
            (2 * QUAD_LANES, None),
        ] {
            let got = refusal_unlaunched(&inst, launched);
            assert_eq!(got, want, "{}, {launched} lanes", line.0);
        }
    }
}

/// The quad the tests below take out of a wave, its lanes 8 to 11.
const TAKEN: usize = 2;
const TAKEN_FIRST: usize = TAKEN * QUAD_LANES;
/// The active lanes of that quad, and so of its wave.
const TAKEN_EXEC: u64 = 0b0110;

/// A pixel's whole wave with each lane's v0 and v1 as [`source_wave`]'s, v2
/// to v5 other numbers, and lanes active in the quad [`TAKEN`] only.
fn quads_wave() -> Wave64 {
    let mut wave = source_wave();
    for reg in 2..6 {
        fill(&mut wave, reg, |l| u32::MAX - (l * usize::from(reg)) as u32);
    }
    wave.pixel_quads = true;
    wave.exec = TAKEN_EXEC << TAKEN_FIRST;
    wave.vcc = 0xa5 << (TAKEN_FIRST - 1);
    (wave.m0, wave.prim_mask) = (PRIM_MASK, PRIM_MASK);
    wave
}

#[test]
fn a_quad_is_lanes_0_to_3_of_a_wave_of_its_own() {
    let mut whole = quads_wave();
    // Lanes of the quads beside it, active here and not there.
    whole.exec |= 1 << (TAKEN_FIRST - 1) | 1 << (TAKEN_FIRST + QUAD_LANES) | 1 << 63;
    whole.sgprs[7] = 77;
    for lane in 0..LANES {
        whole.set_attribute_param(2, 1, Param::P20, lane, 1000 + lane as u32);
    }
    let derivatives = std::array::from_fn(|lane| [0, 1, 2, 3].map(|k| 10 * lane as u32 + k));
    whole.give_barycentric_derivatives(0, derivatives);
    // Lane 2 of the quad no longer holds I.
    whole.set_vgpr(0, TAKEN_FIRST + 2, 7);
    let quad = whole.quad(TAKEN);
    assert_eq!(quad.launched, QUAD_LANES);
    assert!(quad.pixel_quads);
    assert_eq!(quad.exec, TAKEN_EXEC, "only its own lanes");
    // 0xa5 from the lane before its first on: 0, 1, 0, 0 in its own.
    assert_eq!(quad.vcc, 0b0010, "only its own bits");
    assert_eq!(quad.sgprs[7], 77);
    for lane in 0..LANES {
        let held = lane < QUAD_LANES;
        let from = TAKEN_FIRST + lane;
        let of = |value: u32| if held { value } else { 0 };
        for reg in 0..6 {
            let want = if held { whole.vgpr(reg, from) } else { 0 };
            assert_eq!(quad.vgpr(reg, lane), want, "v{reg} lane {lane}");
        }
        let attribute = quad.attribute_param(2, 1, Param::P20, lane);
        assert_eq!(attribute, of(1000 + from as u32), "lane {lane}");
        let given = quad.barycentric_derivatives().unwrap()[lane];
        let want = [0, 1, 2, 3].map(|k| of(10 * from as u32 + k));
        assert_eq!(given, want, "lane {lane}");
        let marks = [0, 1].map(|reg| quad.tag(reg, lane));
        let want = [
            (held && lane != 2).then_some(Tag::I),
            held.then_some(Tag::J),
        ];
        assert_eq!(marks, want, "lane {lane}");
    }
}

#[test]
fn a_quad_alone_runs_as_it_did_in_its_wave() {
    let quad_bits = |mask: u64| mask >> TAKEN_FIRST & QUAD;
    // Each under `s_wqm`, as a pixel's program runs them.
    for line in [
        WQM_EXEC_EXEC,
        CMP_LT_3_VCC,
        CMP_GT_40_S4,
        CMPX_GT_32,
        ADD_CO,
        ADD_CO_CI,
        READFIRSTLANE,
    ]
    .into_iter()
    .chain(IN_QUAD)
    {
        let lines = [WQM_EXEC_EXEC, line, MOV_S1_EXEC_LO, ENDPGM];
        let mut whole = quads_wave();
        // 32 is above v0 in lanes 0 to 2 of the quad.
        for lane in 0..3 {
            whole.set_vgpr(0, TAKEN_FIRST + lane, lane as u32);
        }
        let mut quad = whole.quad(TAKEN);
        run(&mut whole, &lines).unwrap();
        run(&mut quad, &lines).unwrap();
        assert_eq!(quad.exec, quad_bits(whole.exec), "{}", line.0);
        assert_eq!(quad.sgprs[1], quad.exec as u32, "{}", line.0);
        assert_eq!(quad.vcc, quad_bits(whole.vcc), "{}", line.0);
        assert_eq!(quad.sgprs[2], whole.sgprs[2], "{}", line.0);
        assert_eq!(pair(&quad, 4), quad_bits(pair(&whole, 4)), "{}", line.0);
        for (reg, lane) in (0..6).flat_map(|reg| (0..QUAD_LANES).map(move |l| (reg, l))) {
            assert_eq!(
                quad.vgpr(reg, lane),
                whole.vgpr(reg, TAKEN_FIRST + lane),
                "{}: v{reg} lane {lane}",
                line.0
            );
        }
        // What it ran is not a lane's to run alone, but for `s_wqm` and the
        // first lane's read by the first lane.
        let mut alone = quads_wave().alone(TAKEN_FIRST + 1);
        let alone = run(&mut alone, &lines);
        let runs = [WQM_EXEC_EXEC, READFIRSTLANE].contains(&line);
        assert_eq!(alone.is_ok(), runs, "{}", line.0);
    }
}

#[test]
fn a_quad_alone_is_refused_what_looks_past_it() {
    let masks = [BCNT1_EXEC, MOV_S1_EXECZ, MOV_V1_VCC_LO, MULK_EXEC_LO];
    let crossing = PAST_QUAD.map(|line| (line, CROSSES_UNLAUNCHED));
    let counting = masks.map(|line| (line, MASK_AS_NUMBER));
    for (line, want) in crossing.into_iter().chain(counting) {
        let mut wave = quads_wave().quad(TAKEN);
        let before = snapshot(&wave);
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert!(snapshot(&wave) == before, "{}: wrote", line.0);
    }
    // Nor may a lane past it become active.
    let mut wave = quads_wave().quad(TAKEN);
    let widened = [MOV_EXEC_NEG_1, MOV_V1_7, ENDPGM];
    assert_eq!(refusal(run(&mut wave, &widened)), LANE_NOT_LAUNCHED);
}

#[test]
fn a_quad_hands_on_the_same_alone_unless_it_counts_its_wave() {
    let quads =
        |program: &[u32], wave: &Wave64| packing_difference(program, wave, STEP_LIMIT, QUAD_LANES);
    // The quad's first lane is not active, so a lane takes its own place in
    // the quad's exports and not the first.
    let mut wave = quads_wave();
    wave.exec |= 1 << 41;
    let moved = program(&[
        MOV_S4_EXEC,
        WQM_EXEC_EXEC,
        DPP_QUAD_REVERSE,
        AND_EXEC_S4,
        EXPORT_PARAM0_V1,
        ENDPGM,
    ]);
    let first = TAKEN_FIRST + 1;
    assert_eq!(quads(&moved, &wave), Ok(None));
    assert_eq!(
        packing_difference(&moved, &wave, STEP_LIMIT, 1),
        Ok(Some(first)),
        "a lane alone stops"
    );
    // Three lanes are active together, and two or one in their quads.
    let counted = program(&[MOV_S4_EXEC, BCNT1_S4, MOV_V1_S0, EXPORT_PARAM0_V1, ENDPGM]);
    assert_eq!(quads(&counted, &wave), Ok(Some(first)));
    // One quad's lanes count themselves either way.
    wave.exec = TAKEN_EXEC << TAKEN_FIRST;
    assert_eq!(quads(&counted, &wave), Ok(None));
}

/// An export to `target` with `enable`, `compr` and `vm`, active in `lanes`,
/// whose source `s` holds `values[s]` in every lane.
fn made_export(
    target: u8,
    enable: u8,
    compr: bool,
    vm: bool,
    lanes: u64,
    values: [u32; SOURCES],
) -> Exported {
    Exported {
        how: anaconda_rdna::Export {
            target,
            enable,
            compr,
            done: true,
            vm,
        },
        lanes,
        values: values.map(|v| [v; LANES]),
    }
}

const ONE: u32 = 0x3f80_0000;
const TWO: u32 = 0x4000_0000;
const HALF: u32 = 0x3f00_0000;
const QUARTER: u32 = 0x3e80_0000;

#[test]
fn a_position_parameter_and_colour_mean_what_the_host_draws() {
    use crate::export::{meaning, ColourFormat as F, Output, FIELDS, PRIMITIVE};
    let pos0 = made_export(12, 0xf, false, false, 1, [ONE, TWO, HALF, QUARTER]);
    assert_eq!(
        meaning(&pos0, 0, F::R32),
        Ok(Output::Position([ONE, TWO, HALF, QUARTER]))
    );
    // pos1..pos3, or pos0 with a channel missing or compressed, are refused.
    let pos1 = made_export(13, 0xf, false, false, 1, [ONE; SOURCES]);
    assert_eq!(meaning(&pos1, 0, F::R32), Err(FIELDS));
    for (enable, compr) in [(0x7, false), (0xf, true)] {
        let pos0 = made_export(12, enable, compr, false, 1, [ONE; SOURCES]);
        assert_eq!(
            meaning(&pos0, 0, F::R32),
            Err(FIELDS),
            "{enable:#x} {compr}"
        );
    }

    let param = made_export(33, 0b1010, false, false, 1, [1, 2, 3, 4]);
    assert_eq!(
        meaning(&param, 0, F::R32),
        Ok(Output::Parameter([None, Some(2), None, Some(4)]))
    );
    let param = made_export(33, 0b0011, true, false, 1, [1, 1, 3, 3]);
    assert_eq!(meaning(&param, 0, F::R32), Err(FIELDS));
    // A primitive is the group's, active or not.
    for lanes in [0, 1] {
        let prim = made_export(20, 1, false, false, lanes, [5, 0, 0, 0]);
        assert_eq!(meaning(&prim, 0, F::R32), Err(PRIMITIVE));
    }

    // Each format puts its dwords in its channels.
    let mrt = |enable, compr, values| made_export(2, enable, compr, false, 1, values);
    let all = [ONE, TWO, HALF, QUARTER];
    let cases = [
        (F::R32, 0b0001, [Some(ONE), None, None, None]),
        (F::Gr32, 0b0011, [Some(ONE), Some(TWO), None, None]),
        (F::Gr32, 0b0010, [None, Some(TWO), None, None]),
        (F::Ar32, 0b0011, [Some(ONE), None, None, Some(TWO)]),
        (F::Abgr32, 0b1111, all.map(Some)),
        (F::Abgr32, 0b0100, [None, None, Some(HALF), None]),
    ];
    for (format, enable, out) in cases {
        let made = mrt(enable, false, all);
        assert_eq!(
            meaning(&made, 0, format),
            Ok(Output::Colour(out)),
            "{format:?}"
        );
    }
    // Half floats: 1.0 and 2.0 in source 0, 0.5 and 0.25 in source 2.
    let halves = [0x4000_3c00, 0x4000_3c00, 0x3400_3800, 0x3400_3800];
    assert_eq!(
        meaning(&mrt(0xf, true, halves), 0, F::Abgr16Float),
        Ok(Output::Colour(all.map(Some)))
    );
    assert_eq!(
        meaning(&mrt(0xc, true, halves), 0, F::Abgr16Float),
        Ok(Output::Colour([None, None, Some(HALF), Some(QUARTER)]))
    );
    // Unsigned fractions: 1.0 and 0.0 in sources 0 and 2.
    let fractions = [0x0000_ffff; SOURCES];
    assert_eq!(
        meaning(&mrt(0xf, true, fractions), 0, F::Abgr16Unorm),
        Ok(Output::Colour([ONE, 0, ONE, 0].map(Some)))
    );
    // Unsigned integers: their bits.
    assert_eq!(
        meaning(&mrt(0x3, true, [0x0002_0001; SOURCES]), 0, F::Abgr16Uint),
        Ok(Output::Colour([Some(1), Some(2), None, None]))
    );
    // Fields the format does not take.
    let refused = [
        (F::Abgr16Unorm, 0b0001, false),
        (F::R32, 0b0010, false),
        (F::R32, 0b0000, false),
        (F::Gr32, 0b0100, false),
        (F::Ar32, 0b1000, false),
        (F::Abgr32, 0b1111, true),
        (F::Abgr16Float, 0b1111, false),
        (F::Abgr16Float, 0b0001, true),
        (F::Abgr16Float, 0b0000, true),
    ];
    for (format, enable, compr) in refused {
        let made = mrt(enable, compr, halves);
        assert_eq!(
            meaning(&made, 0, format),
            Err(FIELDS),
            "{format:?} {enable:#06b}"
        );
    }
}

#[test]
fn a_lane_not_active_discards_only_at_a_colour_export_with_vm() {
    use crate::export::{meaning, ColourFormat as F, Output, INACTIVE};
    // Lane 1 is active, lane 0 is not.
    let colour = |vm| made_export(0, 1, false, vm, 0b10, [ONE; SOURCES]);
    assert_eq!(meaning(&colour(true), 0, F::R32), Ok(Output::Discard));
    assert_eq!(meaning(&colour(false), 0, F::R32), Err(INACTIVE));
    assert_eq!(
        meaning(&colour(true), 1, F::R32),
        Ok(Output::Colour([Some(ONE), None, None, None]))
    );
    for target in [12, 32] {
        let made = made_export(target, 0xf, false, true, 0b10, [ONE; SOURCES]);
        assert_eq!(meaning(&made, 0, F::R32), Err(INACTIVE), "target {target}");
    }
}

#[test]
fn only_the_colour_formats_shaders_use_are_read() {
    use crate::export::{ColourFormat as F, FORMAT};
    let read = [
        (1, F::R32),
        (2, F::Gr32),
        (3, F::Ar32),
        (4, F::Abgr16Float),
        (5, F::Abgr16Unorm),
        (7, F::Abgr16Uint),
        (9, F::Abgr32),
    ];
    for field in 0..16 {
        let expected = read
            .iter()
            .find(|r| r.0 == field)
            .map(|r| r.1)
            .ok_or(FORMAT);
        assert_eq!(F::of(field), expected, "field {field}");
        if let Ok(format) = expected {
            assert_eq!(format.field(), field, "{format:?} names its own field");
        }
    }
}

#[test]
fn every_half_float_is_its_single_float_exactly() {
    use crate::export::half_to_single;
    let cases = [
        (0x0000, 0x0000_0000),
        (0x8000, 0x8000_0000),
        (0x3c00, ONE),
        (0xc000, 0xc000_0000),
        // Largest half, smallest normal, largest and smallest denormal.
        (0x7bff, 0x477f_e000),
        (0x0400, 0x3880_0000),
        (0x03ff, 0x387f_c000),
        (0x0001, 0x3380_0000),
        (0x8001, 0xb380_0000),
        (0x7c00, 0x7f80_0000),
        (0xfc00, 0xff80_0000),
        // A NaN keeps its payload.
        (0x7e00, 0x7fc0_0000),
        (0x7c01, 0x7f80_2000),
    ];
    for (half, single) in cases {
        assert_eq!(half_to_single(half), single, "{half:#06x}");
    }
    // Every finite half against the host's own conversion of its value.
    for half in (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00) {
        let exponent = i32::from(half >> 10 & 0x1f);
        let mantissa = f64::from(half & 0x3ff);
        let magnitude = if exponent == 0 {
            mantissa * 2f64.powi(-24)
        } else {
            (1024.0 + mantissa) * 2f64.powi(exponent - 25)
        };
        let value = if half >> 15 == 1 {
            -magnitude
        } else {
            magnitude
        };
        assert_eq!(
            half_to_single(half),
            (value as f32).to_bits(),
            "{half:#06x}"
        );
    }
}

// --- Lane buffer writes (compute replay plan C1) ------------------------------

pub(crate) const STORE_DWORD: Line = (
    "buffer_store_dword v4, v1, s[0:3], 0 offen",
    &[0xe0701000, 0x80000401],
);
const STORE_X2: Line = (
    "buffer_store_dwordx2 v[4:5], v1, s[0:3], 0 offen",
    &[0xe0741000, 0x80000401],
);
const STORE_X3: Line = (
    "buffer_store_dwordx3 v[4:6], v1, s[0:3], 0 offen",
    &[0xe07c1000, 0x80000401],
);
const STORE_X4_16: Line = (
    "buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 offen offset:16",
    &[0xe0781010, 0x80000401],
);
const STORE_IDX_X4: Line = (
    "buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 idxen",
    &[0xe0782000, 0x80000401],
);
/// Index in v1, offset in v2.
const STORE_IDX_OFF_X2_4: Line = (
    "buffer_store_dwordx2 v[4:5], v[1:2], s[0:3], 0 idxen offen offset:4",
    &[0xe0743004, 0x80000401],
);
const ATOMIC_ADD: Line = (
    "buffer_atomic_add v4, v1, s[0:3], 0 offen glc",
    &[0xe0c85000, 0x80000401],
);
const ATOMIC_ADD_NO_RETURN: Line = (
    "buffer_atomic_add v4, v1, s[0:3], 0 offen",
    &[0xe0c81000, 0x80000401],
);
const ATOMIC_ADD_IDX: Line = (
    "buffer_atomic_add v4, v1, s[0:3], 0 idxen glc",
    &[0xe0c86000, 0x80000401],
);
const ATOMIC_ADD_IDX_NO_RETURN: Line = (
    "buffer_atomic_add v4, v1, s[0:3], 0 idxen",
    &[0xe0c82000, 0x80000401],
);
const CMPSWAP: Line = (
    "buffer_atomic_cmpswap v[4:5], v1, s[0:3], 0 offen glc",
    &[0xe0c45000, 0x80000401],
);

/// [`lane_load_wave`] given its memory to write.
fn store_wave(offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = lane_load_wave(offset);
    wave.writable = true;
    wave
}

/// The tests' memory as [`memory_wave`] gives it, with dword `i` set to
/// `value` for each `(i, value)` of `written`.
fn memory_with(written: impl IntoIterator<Item = (u32, u32)>) -> Vec<u32> {
    let mut dwords: Vec<u32> = (0..MEMORY_DWORDS).map(|i| 0x5000 + i).collect();
    for (i, value) in written {
        dwords[i as usize] = value;
    }
    dwords
}

/// What the store tests put in v4.. of lane `l`: dword `i` of its data.
fn store_data(l: usize, i: u8) -> u32 {
    0xa000 + 0x10 * l as u32 + u32::from(i)
}

/// Sets v4..v8 of every lane to its [`store_data`].
fn fill_store_data(wave: &mut Wave64) {
    for i in 0..4 {
        fill(wave, 4 + i, |l| store_data(l, i));
    }
}

/// [`store_wave`] with v4..v8 of every lane its [`store_data`].
fn store_data_wave(offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = store_wave(offset);
    fill_store_data(&mut wave);
    wave
}

/// [`indexed_wave`] given its memory to write, v4..v8 its
/// [`store_data`].
fn indexed_store_wave(stride: u32, oob_select: u32, offset: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = indexed_wave(stride, oob_select, offset);
    wave.writable = true;
    fill_store_data(&mut wave);
    wave
}

/// The lanes of [`SOME_LANES`].
const SOME: [usize; 4] = [0, 5, 32, 63];

#[test]
fn a_store_writes_each_active_lanes_dwords_at_its_offset_and_no_register() {
    // Lane l writes from byte 16 * l: dwords 4l.., the rest kept.
    for (line, dwords) in [
        (STORE_DWORD, 1),
        (STORE_X2, 2),
        (STORE_X3, 3),
        (STORE_X4, 4),
    ] {
        let mut wave = store_data_wave(|lane| 16 * lane as u32);
        let registers = (snapshot(&wave), low_vgprs(&wave));
        run(&mut wave, &[line, ENDPGM]).unwrap();
        let written = SOME.iter().flat_map(|&l| {
            (0..dwords).map(move |i| (4 * l as u32 + u32::from(i), store_data(l, i)))
        });
        assert_eq!(wave.memory.dwords, memory_with(written), "{}", line.0);
        assert!(
            (snapshot(&wave), low_vgprs(&wave)) == registers,
            "{}: a store writes no register",
            line.0
        );
        assert_eq!(wave.lane_order_chosen, 0, "{}: no two lanes met", line.0);
        assert_eq!(
            Wave64::refusal(&decoded(line)),
            Some(READ_ONLY),
            "{}: a new wave's memory is read-only",
            line.0
        );
    }
    // The instruction's offset adds to each lane's: lane 5 at byte 4 * 5
    // + 16, dword 9.
    let mut wave = store_data_wave(|lane| 4 * lane as u32);
    wave.exec = 1 << 5;
    run(&mut wave, &[STORE_X4_16, ENDPGM]).unwrap();
    let written = (0..4).map(|i| (9 + u32::from(i), store_data(5, i)));
    assert_eq!(wave.memory.dwords, memory_with(written));
}

#[test]
fn an_indexed_store_drops_its_out_of_range_dwords_by_the_loads_checks() {
    // OOB_SELECT 1: records 0, 4 and 7 written; lane 63's index 8 is past
    // the last record, so bytes 128.. (dwords 32..36) keep their values.
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    run(&mut wave, &[STORE_IDX_X4, ENDPGM]).unwrap();
    let records = [(0, 0), (5, 4), (32, RECORDS - 1)];
    let written = records.iter().flat_map(|&(l, index)| {
        (0..4).map(move |i| (RECORD / 4 * index + u32::from(i), store_data(l, i)))
    });
    assert_eq!(wave.memory.dwords, memory_with(written));
    assert_eq!(Wave64::refusal(&decoded(STORE_IDX_X4)), Some(READ_ONLY));

    // OOB_SELECT 0 also checks each dword's offset against the stride:
    // lane 5's second dword, at byte 16 of its record, is dropped.
    let offset = |lane| if lane == 5 { 8 } else { 0 };
    let mut wave = indexed_store_wave(RECORD, 0, offset);
    run(&mut wave, &[STORE_IDX_OFF_X2_4, ENDPGM]).unwrap();
    let written = [
        (1, store_data(0, 0)),
        (2, store_data(0, 1)),
        (16 + 3, store_data(5, 0)),
        (28 + 1, store_data(32, 0)),
        (28 + 2, store_data(32, 1)),
    ];
    assert_eq!(wave.memory.dwords, memory_with(written));

    // OOB_SELECT 3: a dword that straddles num_records bytes is refused as
    // a load's is, and the lane before it writes nothing either.
    let offset = |lane| if lane == 5 { 2 } else { 0 };
    let mut wave = indexed_store_wave(0, 3, offset);
    assert_eq!(
        refusal(run(&mut wave, &[STORE_IDX_OFF_X2_4, ENDPGM])),
        STRADDLES
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
}

#[test]
fn a_store_through_an_all_zero_descriptor_writes_nothing() {
    // Word 3 of 0 is OOB_SELECT 0 with a stride of 0 and num_records 0:
    // every index is at or past num_records, so every dword of a raw,
    // indexed or plain store is out of range and dropped, as the hardware
    // drops it. A table slot of zeros names no buffer a dispatch writes
    // (docs/shader-draw-form.md §12.4 step 34).
    for line in [STORE_DWORD, STORE_X4, STORE_IDX_X4, STORE_IDX_OFF_X2_4] {
        let mut wave = store_data_wave(|lane| 16 * lane as u32);
        wave.sgprs[..4].copy_from_slice(&[0; 4]);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.memory.dwords, memory_with([]), "{}", line.0);
    }
}

#[test]
fn a_lane_load_through_an_all_zero_descriptor_reads_zeros() {
    // As the store's: every index and offset is out of range of
    // num_records 0, and each channel select of 0 reads 0, so a table slot
    // of zeros reads as a buffer of no bytes (docs/shader-draw-form.md
    // §12.4 step 38).
    for (line, dwords) in [
        (LOAD_X4, 4),
        (LOAD_IDX_X4, 4),
        (LOAD_IDX_OFF_X2_4, 2),
        (LOAD_IDX_DWORD, 1),
    ] {
        let mut wave = indexed_wave(RECORD, 1, |_| 0);
        wave.sgprs[..4].copy_from_slice(&[0; 4]);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(
            indexed_read(&wave, dwords),
            vec![vec![0; usize::from(dwords)]; INDICES.len()],
            "{}",
            line.0
        );
    }
}

#[test]
fn a_typed_load_or_a_returning_atomic_through_an_all_zero_descriptor_is_refused() {
    // Format 0 is no format the interpreter reads, so a typed load through
    // a slot of zeros stops the wave before its selects are read; and
    // what an out-of-range atomic returns is not given (docs/
    // shader-draw-form.md §12.4 step 38).
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    wave.sgprs[..4].copy_from_slice(&[0; 4]);
    assert_eq!(refusal(run(&mut wave, &[LOAD_FORMAT_X, ENDPGM])), FORMAT);
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    wave.sgprs[..4].copy_from_slice(&[0; 4]);
    assert_eq!(
        refusal(run(&mut wave, &[ATOMIC_ADD_IDX, ENDPGM])),
        ATOMIC_RETURN
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
    // Without glc its add is dropped and the wave runs on.
    run(&mut wave, &[ATOMIC_ADD_IDX_NO_RETURN, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([]));
}

#[test]
fn a_descriptor_of_no_records_reads_zeros_and_drops_stores_whatever_its_base() {
    // A table slot whose first dwords are [0x124, 0, 0, 0]: base 0x124,
    // outside the wave's memory, and num_records 0. By the range checks
    // above, under OOB_SELECT 0, 1 or 3, stride or none, every index is at or
    // past num_records, so every dword is out of range: a load reads 0, a
    // store or an atomic without glc is dropped, and no address is formed
    // (a formed one would be refused as in no memory given). The resolver
    // passes such a slot over as a buffer of no bytes
    // (docs/shader-draw-form.md §12.4 step 40).
    let base = 0x124;
    let descriptors = [
        [base, 0, 0, 0],
        [base, RECORD << STRIDE_SHIFT, 0, 0],
        [base, 0, 0, OOB_SELECT_STRUCTURED << OOB_SELECT_SHIFT],
        // OOB_SELECT 3 with a stride of 0, not the raw shape: the offset
        // is checked against num_records bytes, so it too is out.
        [base, 0, 0, OOB_SELECT_RAW << OOB_SELECT_SHIFT],
    ];
    for words in descriptors {
        for line in [STORE_DWORD, STORE_X4, STORE_IDX_X4, STORE_IDX_OFF_X2_4] {
            let mut wave = store_data_wave(|lane| 16 * lane as u32);
            wave.sgprs[..4].copy_from_slice(&words);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            assert_eq!(wave.memory.dwords, memory_with([]), "{words:x?} {}", line.0);
        }
        let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
        wave.sgprs[..4].copy_from_slice(&words);
        run(&mut wave, &[ATOMIC_ADD_IDX_NO_RETURN, ENDPGM]).unwrap();
        assert_eq!(wave.memory.dwords, memory_with([]), "{words:x?}");
        for (line, dwords) in [
            (LOAD_X4, 4),
            (LOAD_IDX_X4, 4),
            (LOAD_IDX_OFF_X2_4, 2),
            (LOAD_IDX_DWORD, 1),
        ] {
            let mut wave = indexed_wave(RECORD, 1, |_| 0);
            wave.sgprs[..4].copy_from_slice(&words);
            // Stale destinations, so a 0 read shows the load wrote them.
            for (lane, _) in INDICES {
                (0..dwords).for_each(|i| wave.set_vgpr(4 + i, lane, UNTOUCHED));
            }
            run(&mut wave, &[line, ENDPGM]).unwrap();
            assert_eq!(
                indexed_read(&wave, dwords),
                vec![vec![0; usize::from(dwords)]; INDICES.len()],
                "{words:x?} {}",
                line.0
            );
        }
    }
    // The exact raw shape of no records is a raw buffer of bound 0: a
    // lane access without idxen is refused as not given, counted, not
    // read as 0; with idxen it is a record read and reads 0.
    let raw = [base, 0, 0, RAW_BOUNDED];
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    wave.sgprs[..4].copy_from_slice(&raw);
    assert_eq!(refusal(run(&mut wave, &[LOAD_X4, ENDPGM])), NOT_GIVEN);
    let mut wave = indexed_wave(RECORD, 1, |_| 0);
    wave.sgprs[..4].copy_from_slice(&raw);
    run(&mut wave, &[LOAD_IDX_X4, ENDPGM]).unwrap();
    assert_eq!(indexed_read(&wave, 4), vec![vec![0; 4]; INDICES.len()]);
    // A scalar load through it: every dword past a bound of 0, read as 0
    // and counted.
    let mut wave = bounded(0);
    wave.sgprs[..4].copy_from_slice(&descriptors[0]);
    run(&mut wave, &[LOAD_X4_AT_8, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[8..12], [0; 4]);
    assert_eq!(wave.past_bound_zeroed, 4);
}

#[test]
fn a_store_past_the_memory_or_a_raw_bound_or_in_a_read_only_wave_writes_nothing() {
    let bounded = |bytes: u32| {
        let mut wave = store_data_wave(|lane| 16 * lane as u32);
        let high = (MEMORY_BASE >> u32::BITS) as u32;
        wave.sgprs[..4].copy_from_slice(&[MEMORY_BASE as u32, high, bytes, RAW_BOUNDED]);
        wave
    };
    let mut read_only = store_data_wave(|lane| 16 * lane as u32);
    read_only.writable = false;
    let cases = [
        // Lane 63 writes dwords 256..260 of 256.
        (
            "past the memory",
            store_data_wave(|l| 16 * l as u32),
            STORE_X4_16,
            NOT_GIVEN,
        ),
        // Lane 63's last dword ends at byte 1024, past a bound of 1023.
        ("past the bound", bounded(16 * 64 - 1), STORE_X4, NOT_GIVEN),
        ("read-only", read_only, STORE_X4, READ_ONLY),
    ];
    for (what, mut wave, line, want) in cases {
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{what}");
        assert_eq!(wave.memory.dwords, memory_with([]), "{what}: wrote");
        assert!((snapshot(&wave), low_vgprs(&wave)) == before, "{what}");
    }
    // Within the bound it writes.
    let mut wave = bounded(16 * 64);
    run(&mut wave, &[STORE_X4, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords[4 * 63], store_data(63, 0));

    // A read-only wave refuses a write whatever EXEC holds, as
    // `Wave64::refusal` gives it; a writable one with no lane active
    // writes nothing and reads no descriptor.
    let mut wave = store_data_wave(|_| 0);
    wave.writable = false;
    wave.exec = 0;
    assert_eq!(refusal(run(&mut wave, &[STORE_X4, ENDPGM])), READ_ONLY);
    let mut wave = store_data_wave(|_| 0);
    wave.exec = 0;
    wave.sgprs[3] = 0;
    run(&mut wave, &[STORE_X4, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([]));
}

/// One lane's atomic: (line, the dword before, data, compare, the dword
/// after), worked out by hand from the ISA guide's opcode entries.
type AtomicCase = (Line, u32, u32, u32, u32);

const ATOMIC_CASES: [AtomicCase; 13] = [
    (
        (
            "buffer_atomic_swap v4, v1, s[0:3], 0 offen glc",
            &[0xe0c05000, 0x80000401],
        ),
        7,
        9,
        0,
        9,
    ),
    // Equal to the compare value: the new value is written.
    (CMPSWAP, 7, 9, 7, 9),
    (CMPSWAP, 7, 9, 8, 7),
    // Wraps.
    (ATOMIC_ADD, 0xffff_fffe, 3, 0, 1),
    (
        (
            "buffer_atomic_sub v4, v1, s[0:3], 0 offen glc",
            &[0xe0cc5000, 0x80000401],
        ),
        1,
        3,
        0,
        0xffff_fffe,
    ),
    // -1 against 1, signed and unsigned.
    (
        (
            "buffer_atomic_smin v4, v1, s[0:3], 0 offen glc",
            &[0xe0d45000, 0x80000401],
        ),
        u32::MAX,
        1,
        0,
        u32::MAX,
    ),
    (
        (
            "buffer_atomic_umin v4, v1, s[0:3], 0 offen glc",
            &[0xe0d85000, 0x80000401],
        ),
        u32::MAX,
        1,
        0,
        1,
    ),
    (
        (
            "buffer_atomic_smax v4, v1, s[0:3], 0 offen glc",
            &[0xe0dc5000, 0x80000401],
        ),
        u32::MAX,
        1,
        0,
        1,
    ),
    (
        (
            "buffer_atomic_umax v4, v1, s[0:3], 0 offen glc",
            &[0xe0e05000, 0x80000401],
        ),
        u32::MAX,
        1,
        0,
        u32::MAX,
    ),
    (
        (
            "buffer_atomic_and v4, v1, s[0:3], 0 offen glc",
            &[0xe0e45000, 0x80000401],
        ),
        0b1100,
        0b1010,
        0,
        0b1000,
    ),
    (
        (
            "buffer_atomic_or v4, v1, s[0:3], 0 offen glc",
            &[0xe0e85000, 0x80000401],
        ),
        0b1100,
        0b1010,
        0,
        0b1110,
    ),
    (
        (
            "buffer_atomic_xor v4, v1, s[0:3], 0 offen glc",
            &[0xe0ec5000, 0x80000401],
        ),
        0b1100,
        0b1010,
        0,
        0b0110,
    ),
    // Without glc nothing is returned.
    (ATOMIC_ADD_NO_RETURN, 0xffff_fffe, 3, 0, 1),
];

#[test]
fn each_atomic_writes_its_result_and_with_glc_returns_the_dword_before() {
    /// The dword lane 5 reaches: byte 12.
    const AT: u32 = 3;
    for (line, old, data, compare, new) in ATOMIC_CASES {
        let mut wave = store_wave(|_| 4 * AT);
        wave.exec = 1 << 5;
        wave.memory.dwords[AT as usize] = old;
        wave.set_vgpr(4, 5, data);
        wave.set_vgpr(5, 5, compare);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.memory.dwords, memory_with([(AT, new)]), "{}", line.0);
        let returned = if line.0.ends_with("glc") { old } else { data };
        expect(&wave, 4, |l| if l == 5 { returned } else { UNTOUCHED });
        assert_eq!(wave.vgpr(5, 5), compare, "{}: v5 is only read", line.0);
        assert_eq!(
            Wave64::refusal(&decoded(line)),
            Some(READ_ONLY),
            "{}",
            line.0
        );
    }
}

#[test]
fn lanes_write_in_ascending_order_and_count_where_the_order_decides() {
    // Every active lane adds lane + 1 to dword 0: each returns the dword
    // with the lanes below it added, and the dword ends with all four.
    let mut wave = store_wave(|_| 0);
    fill(&mut wave, 4, |l| l as u32 + 1);
    run(&mut wave, &[ATOMIC_ADD, ENDPGM]).unwrap();
    let returned = [0x5000, 0x5000 + 1, 0x5000 + 1 + 6, 0x5000 + 1 + 6 + 33];
    for (lane, want) in SOME.into_iter().zip(returned) {
        assert_eq!(wave.vgpr(4, lane), want, "lane {lane}");
    }
    assert_eq!(wave.memory.dwords[0], 0x5000 + 1 + 6 + 33 + 64);
    assert_eq!(wave.lane_order_chosen, 1);

    // Four lanes store to dword 0: the highest lane's dword is kept.
    let mut wave = store_data_wave(|_| 0);
    run(&mut wave, &[STORE_DWORD, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([(0, store_data(63, 0))]));
    assert_eq!(wave.lane_order_chosen, 1);
    run(&mut wave, &[STORE_DWORD, STORE_DWORD, ENDPGM]).unwrap();
    assert_eq!(wave.lane_order_chosen, 3, "counted by instruction");

    // One lane alone decides nothing, nor do lanes that never meet.
    let mut wave = store_data_wave(|_| 0);
    wave.exec = 1;
    run(&mut wave, &[STORE_X4, ENDPGM]).unwrap();
    assert_eq!(wave.lane_order_chosen, 0);
}

#[test]
fn a_32_bit_address_and_its_full_form_are_one_dword_to_the_order_count() {
    // Records of 16 bytes from the memory base's low half alone: lane 0's
    // record 0 is at 0xffff_ff00, a 32-bit address, and lane 5's record
    // 2^28 at 0x1_ffff_ff00, its full form. Both write dword 0.
    const FULL_FORM_INDEX: u32 = 1 << 28;
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    wave.exec = 1 | 1 << 5;
    wave.set_vgpr(1, 5, FULL_FORM_INDEX);
    wave.sgprs[1] = RECORD << STRIDE_SHIFT;
    wave.sgprs[2] = u32::MAX;
    run(&mut wave, &[STORE_IDX_X4, ENDPGM]).unwrap();
    let written = (0..4).map(|i| (u32::from(i), store_data(5, i)));
    assert_eq!(wave.memory.dwords, memory_with(written), "lane 5's kept");
    assert_eq!(wave.lane_order_chosen, 1);
}

#[test]
fn a_writable_wave_runs_every_write_and_refuses_the_barrier_whatever_it_holds() {
    for line in [STORE_DWORD, STORE_IDX_X4, ATOMIC_ADD, CMPSWAP] {
        let inst = decoded(line);
        assert_eq!(Wave64::refusal(&inst), Some(READ_ONLY), "{}", line.0);
        assert_eq!(Wave64::writable_refusal(&inst), None, "{}", line.0);
    }
    assert_eq!(Wave64::refusal(&decoded(BARRIER)), None);
    assert_eq!(
        Wave64::writable_refusal(&decoded(BARRIER)),
        Some(SHARED_BARRIER)
    );
    // The rest as in a read-only wave: a load, a write form not run.
    assert_eq!(Wave64::writable_refusal(&decoded(LOAD_X4)), None);
    let glc_store = Wave64::writable_refusal(&decoded((
        "buffer_store_dword v4, v1, s[0:3], 0 offen glc",
        &[0xe0705000, 0x80000401],
    )));
    assert_eq!(glc_store, Some(Refusal::Modifier("glc")));
}

#[test]
fn a_writable_waves_lane_alone_writes_as_it_did() {
    let whole = store_data_wave(|lane| 16 * lane as u32);
    let mut alone = whole.alone(5);
    assert!(alone.writable);
    run(&mut alone, &[STORE_DWORD, ENDPGM]).unwrap();
    assert_eq!(alone.memory.dwords, memory_with([(20, store_data(5, 0))]));

    let mut read_only = whole.clone();
    read_only.writable = false;
    let mut alone = read_only.alone(5);
    assert_eq!(refusal(run(&mut alone, &[STORE_DWORD, ENDPGM])), READ_ONLY);
}

/// What this proves: a vertex's wave that stores writes what a writable one
/// does, plain and indexed, its lanes alone too; that it writes nothing by an
/// atomic or a typed store; that `s_barrier` runs in it as in a read-only
/// wave; and that the refusals known before a run are those of the run.
#[test]
fn a_vertexs_wave_stores_dwords_as_a_writable_one_does_and_writes_no_other_way() {
    let raw = || store_data_wave(|lane| 16 * lane as u32);
    let as_vertex = |wave: &Wave64| Wave64 {
        writable: false,
        stores: true,
        ..wave.clone()
    };
    for (wave, line) in [
        (raw(), STORE_X4),
        (raw(), STORE_PLAIN_X4_16),
        (indexed_store_wave(RECORD, 1, |_| 0), STORE_IDX_X4),
    ] {
        for lanes in [wave.clone(), wave.alone(5)] {
            let (mut vertex, mut writable) = (as_vertex(&lanes), lanes);
            run(&mut vertex, &[BARRIER, line, ENDPGM]).unwrap();
            run(&mut writable, &[line, ENDPGM]).unwrap();
            assert_ne!(vertex.memory.dwords, memory_with([]), "{}", line.0);
            assert!(vertex.memory == writable.memory, "{}", line.0);
        }
        let mut alone = as_vertex(&wave).alone(5);
        run(&mut alone, &[line, ENDPGM]).unwrap();
        assert_eq!(
            Wave64::storing_refusal(&decoded(line), false),
            None,
            "{}",
            line.0
        );
    }
    for line in [ATOMIC_ADD, ATOMIC_ADD_IDX_NO_RETURN, STORE_FORMAT_X] {
        let mut vertex = as_vertex(&indexed_store_wave(RECORD, 1, |_| 0));
        // Refused with no lane active too, as a read-only wave's write is.
        for exec in [vertex.exec, 0] {
            vertex.exec = exec;
            let why = refusal(run(&mut vertex, &[line, ENDPGM]));
            assert_eq!(why, VERTEX_WRITE, "{}", line.0);
        }
        assert_eq!(vertex.memory.dwords, memory_with([]), "{}", line.0);
        assert_eq!(
            Wave64::storing_refusal(&decoded(line), false),
            Some(VERTEX_WRITE)
        );
        assert_eq!(Wave64::refusal(&decoded(line)), Some(READ_ONLY));
    }
    // What is no write is refused as in every other wave.
    for line in [BARRIER, MOV_V1_7, SWIZZLE_NO_FORM] {
        let inst = decoded(line);
        assert_eq!(
            Wave64::storing_refusal(&inst, false),
            Wave64::refusal(&inst)
        );
    }
}

/// What this proves: a program whose every export is the same alone, but that
/// leaves other memory when its lanes run one after the other, differs; and
/// that one whose lanes each store to their own dword does not.
#[test]
fn a_program_whose_lanes_read_what_the_others_store_differs_alone() {
    let mut wave = store_data_wave(|lane| 16 * lane as u32);
    (wave.writable, wave.stores) = (false, true);
    let differs = |lines: &[Line]| packing_difference(&program(lines), &wave, STEP_LIMIT, 1);
    assert_eq!(differs(&[STORE_X4, ENDPGM]), Ok(None));
    // Every lane adds one to dword 0: one more in all when they run at once.
    let count = [LOAD_PLAIN, ADD_V4_1, STORE_PLAIN, ENDPGM];
    assert_eq!(differs(&count), Ok(Some(SOME[0])));
}

const ADD_V4_1: Line = ("v_add_nc_u32_e32 v4, 1, v4", &[0x4a080881]);
const STORE_PLAIN: Line = (
    "buffer_store_dword v4, off, s[0:3], 0",
    &[0xe0700000, 0x80000400],
);

#[test]
fn an_out_of_range_atomic_writes_nothing_and_its_return_is_refused() {
    // Lane 63's index is past the last record: its add is dropped.
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    fill(&mut wave, 4, |_| 1);
    run(&mut wave, &[ATOMIC_ADD_IDX_NO_RETURN, ENDPGM]).unwrap();
    let written = [(0, 0x5001), (16, 0x5011), (28, 0x501d)];
    assert_eq!(wave.memory.dwords, memory_with(written));
    expect(&wave, 4, |_| 1);

    // With glc what it would return is not given.
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    let before = (snapshot(&wave), low_vgprs(&wave));
    assert_eq!(
        refusal(run(&mut wave, &[ATOMIC_ADD_IDX, ENDPGM])),
        ATOMIC_RETURN
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
    assert!((snapshot(&wave), low_vgprs(&wave)) == before);
    // In range it returns.
    wave.exec = SOME_LANES & !(1 << 63);
    run(&mut wave, &[ATOMIC_ADD_IDX, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(4, 5), 0x5010);
}

#[test]
fn write_forms_not_run_are_refused_whatever_the_wave_holds() {
    let cases: [(Line, Refusal); 6] = [
        (
            (
                "buffer_store_dword v4, v1, s[0:3], 0 offen glc",
                &[0xe0705000, 0x80000401],
            ),
            Refusal::Modifier("glc"),
        ),
        (
            (
                "buffer_store_dword v4, v1, s[0:3], 0 offen slc",
                &[0xe0701000, 0x80400401],
            ),
            Refusal::Modifier("slc"),
        ),
        (
            (
                "buffer_store_dword v4, v1, s[0:3], 1 offen",
                &[0xe0701000, 0x81000401],
            ),
            Refusal::Operand,
        ),
        (
            (
                "buffer_atomic_add v4, v1, s[0:3], 0 offen glc slc",
                &[0xe0c85000, 0x80400401],
            ),
            Refusal::Modifier("slc"),
        ),
        (
            (
                "buffer_atomic_inc v4, v1, s[0:3], 0 offen glc",
                &[0xe0f05000, 0x80000401],
            ),
            Refusal::Opcode,
        ),
        (
            (
                "buffer_atomic_add_x2 v[4:5], v1, s[0:3], 0 offen glc",
                &[0xe1485000, 0x80000401],
            ),
            Refusal::Opcode,
        ),
    ];
    for (line, want) in cases {
        let mut wave = store_data_wave(|_| 0);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{}", line.0);
        assert_eq!(wave.memory.dwords, memory_with([]), "{}: wrote", line.0);
        assert!((snapshot(&wave), low_vgprs(&wave)) == before, "{}", line.0);
        assert_eq!(Wave64::refusal(&decoded(line)), Some(want), "{}", line.0);
    }
}

// --- Store forms (compute replay plan S) ---------------------------------------

/// The plain form: no address VGPR, every lane at the instruction's offset.
const STORE_PLAIN_X4_16: Line = (
    "buffer_store_dwordx4 v[4:7], off, s[0:3], 0 offset:16",
    &[0xe0780010, 0x80000400],
);
const STORE_PLAIN_S4_8: Line = (
    "buffer_store_dword v4, off, s[0:3], s4 offset:8",
    &[0xe0700008, 0x04000400],
);
const ATOMIC_ADD_PLAIN_S4: Line = (
    "buffer_atomic_add v4, off, s[0:3], s4 glc",
    &[0xe0c84000, 0x04000400],
);
const STORE_S4: Line = (
    "buffer_store_dword v4, v1, s[0:3], s4 offen",
    &[0xe0701000, 0x04000401],
);
const STORE_IDX_S4: Line = (
    "buffer_store_dword v4, v1, s[0:3], s4 idxen",
    &[0xe0702000, 0x04000401],
);

#[test]
fn a_plain_store_writes_at_the_instruction_and_sgpr_offsets() {
    // Every lane writes dwords 4..8, the last lane last.
    let mut wave = store_data_wave(|_| UNTOUCHED);
    run(&mut wave, &[STORE_PLAIN_X4_16, ENDPGM]).unwrap();
    let written = (0..4).map(|i| (4 + u32::from(i), store_data(63, i)));
    assert_eq!(wave.memory.dwords, memory_with(written));
    assert_eq!(wave.lane_order_chosen, 1, "the lanes meet");
    assert_eq!(
        Wave64::refusal(&decoded(STORE_PLAIN_X4_16)),
        Some(READ_ONLY)
    );
    assert_eq!(Wave64::writable_refusal(&decoded(STORE_PLAIN_X4_16)), None);

    // s4 = 32 and offset:8: byte 40, dword 10.
    let mut wave = store_data_wave(|_| UNTOUCHED);
    wave.sgprs[4] = 32;
    run(&mut wave, &[STORE_PLAIN_S4_8, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([(10, store_data(63, 0))]));

    // With offen, s4 = 4 adds to each lane's 16 * l: dword 4l + 1.
    let mut wave = store_data_wave(|l| 16 * l as u32);
    wave.sgprs[4] = 4;
    run(&mut wave, &[STORE_S4, ENDPGM]).unwrap();
    let written = SOME.map(|l| (4 * l as u32 + 1, store_data(l, 0)));
    assert_eq!(wave.memory.dwords, memory_with(written));
    assert_eq!(wave.lane_order_chosen, 0);

    // With idxen, s4 = 8 is a byte of the record: dword 4 * index + 2;
    // lane 63's record 8 is past the last (OOB_SELECT 1) and dropped.
    let mut wave = indexed_store_wave(RECORD, 1, |_| 0);
    wave.sgprs[4] = 8;
    run(&mut wave, &[STORE_IDX_S4, ENDPGM]).unwrap();
    let written = [(0, 0), (5, 4), (32, RECORDS - 1)]
        .map(|(l, index)| (RECORD / 4 * index + 2, store_data(l, 0)));
    assert_eq!(wave.memory.dwords, memory_with(written));
}

#[test]
fn a_plain_atomic_returns_each_lanes_dword_as_it_was() {
    // s4 = 12: every lane adds its data to dword 3, lowest lane first,
    // and gets the dword as it was before its own add.
    let mut wave = store_data_wave(|_| UNTOUCHED);
    wave.sgprs[4] = 12;
    run(&mut wave, &[ATOMIC_ADD_PLAIN_S4, ENDPGM]).unwrap();
    let mut sum = 0x5003;
    for l in SOME {
        assert_eq!(wave.vgpr(4, l), sum, "lane {l}");
        sum += store_data(l, 0);
    }
    assert_eq!(wave.memory.dwords, memory_with([(3, sum)]));
    assert_eq!(wave.lane_order_chosen, 1);
}

// --- Byte offsets through a strided record (compute replay plan D) ----------

/// [`store_data_wave`] at `16 * l` through a host view's structured record:
/// a stride of [`RECORD`], `records` records from the memory's base,
/// range-checked by `oob_select`.
fn strided_wave(records: u32, oob_select: u32) -> Wave64 {
    let mut wave = store_data_wave(|l| 16 * l as u32);
    wave.sgprs[1] = (MEMORY_BASE >> u32::BITS) as u32 | RECORD << STRIDE_SHIFT;
    wave.sgprs[2] = records;
    wave.sgprs[3] = RAW_DWORDS & !OOB_SELECT_BITS | oob_select << OOB_SELECT_SHIFT;
    wave
}

#[test]
fn a_byte_offset_through_a_strided_record_reads_record_0() {
    // OOB_SELECT 1 checks the index alone, 0 without idxen: with one
    // record each lane reads its offset's dwords, past the stride too.
    // The typed load reads the record's 32_UINT.
    for (line, dwords) in [(LOAD_X4, 4), (LOAD_FORMAT_X, 1)] {
        let mut wave = strided_wave(1, 1);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        for l in SOME {
            let got: Vec<u32> = (0..dwords).map(|i| wave.vgpr(4 + i, l)).collect();
            let want: Vec<u32> = (0..dwords)
                .map(|i| 0x5000 + 4 * l as u32 + u32::from(i))
                .collect();
            assert_eq!(got, want, "{} {l}", line.0);
        }
        // With no record, record 0 is out of range: every dword reads 0.
        let mut wave = strided_wave(0, 1);
        run(&mut wave, &[line, ENDPGM]).unwrap();
        for l in SOME {
            assert_eq!(wave.vgpr(4, l), 0, "{} {l}", line.0);
        }
    }
    // OOB_SELECT 0 checks the offset against the stride too: lane 0's
    // offset 0 is in range, the others' (80 and up) are not.
    let mut wave = strided_wave(1, 0);
    run(&mut wave, &[LOAD_X4, ENDPGM]).unwrap();
    assert_eq!(wave.vgpr(7, 0), 0x5003);
    assert_eq!(wave.vgpr(4, 5), 0);
    // OOB_SELECT 3 with a stride stays refused, writing nothing.
    let mut wave = strided_wave(1, 3);
    let before = low_vgprs(&wave);
    assert_eq!(refusal(run(&mut wave, &[LOAD_X4, ENDPGM])), OOB_MODE);
    assert!(low_vgprs(&wave) == before);
}

#[test]
fn a_write_through_a_strided_record_lands_at_record_0() {
    // A store at each lane's offset.
    let mut wave = strided_wave(1, 1);
    run(&mut wave, &[STORE_DWORD, ENDPGM]).unwrap();
    let written = SOME.map(|l| (4 * l as u32, store_data(l, 0)));
    assert_eq!(wave.memory.dwords, memory_with(written));
    let mut wave = strided_wave(0, 1);
    run(&mut wave, &[STORE_DWORD, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([]), "dropped");

    // The plain form with an SGPR offset (s4 = 12): every lane adds to
    // dword 3, past the stride, and gets it as it was.
    let mut wave = strided_wave(1, 1);
    wave.sgprs[4] = 12;
    run(&mut wave, &[ATOMIC_ADD_PLAIN_S4, ENDPGM]).unwrap();
    let mut sum = 0x5003;
    for l in SOME {
        assert_eq!(wave.vgpr(4, l), sum, "lane {l}");
        sum += store_data(l, 0);
    }
    assert_eq!(wave.memory.dwords, memory_with([(3, sum)]));
    // With no record the add is out of range: one returning is refused,
    // writing nothing.
    let mut wave = strided_wave(0, 1);
    wave.sgprs[4] = 12;
    assert_eq!(
        refusal(run(&mut wave, &[ATOMIC_ADD_PLAIN_S4, ENDPGM])),
        ATOMIC_RETURN
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
}

#[test]
fn an_sgpr_offset_is_refused_where_the_range_check_would_read_it() {
    // A raw bound of 1024 bytes: lane 63's dword at 16 * 63 is in range,
    // and with s4 = 16 past it, so the place depends on the check.
    let bounded = |soffset| {
        let mut wave = store_data_wave(|l| 16 * l as u32);
        let high = (MEMORY_BASE >> u32::BITS) as u32;
        let words = [MEMORY_BASE as u32, high, 16 * 64, RAW_BOUNDED, soffset];
        wave.sgprs[..5].copy_from_slice(&words);
        wave
    };
    let mut wave = bounded(16);
    let before = (snapshot(&wave), low_vgprs(&wave));
    assert_eq!(refusal(run(&mut wave, &[STORE_S4, ENDPGM])), SOFFSET_RANGE);
    assert_eq!(wave.memory.dwords, memory_with([]));
    assert!((snapshot(&wave), low_vgprs(&wave)) == before);
    // With s4 = 12 both ways are in range: dword 4l + 3.
    let mut wave = bounded(12);
    run(&mut wave, &[STORE_S4, ENDPGM]).unwrap();
    let written = SOME.map(|l| (4 * l as u32 + 3, store_data(l, 0)));
    assert_eq!(wave.memory.dwords, memory_with(written));

    // OOB_SELECT 0 checks the offset against the stride: s4 = 16 makes
    // every in-range record's dword out of range, but only if counted.
    let mut wave = indexed_store_wave(RECORD, 0, |_| 0);
    wave.sgprs[4] = RECORD;
    assert_eq!(
        refusal(run(&mut wave, &[STORE_IDX_S4, ENDPGM])),
        SOFFSET_RANGE
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
}

#[test]
fn a_load_keeps_refusing_an_sgpr_offset() {
    let line: Line = (
        "buffer_load_dword v4, v1, s[0:3], s4 offen",
        &[0xe0301000, 0x04000401],
    );
    let want = Refusal::Operand;
    let mut wave = lane_load_wave(|_| 0);
    wave.sgprs[4] = 0;
    let before = (snapshot(&wave), low_vgprs(&wave));
    assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want);
    assert!((snapshot(&wave), low_vgprs(&wave)) == before);
    let inst = decoded(line);
    assert_eq!(Wave64::refusal(&inst), Some(want));
    assert_eq!(Wave64::writable_refusal(&inst), Some(want));
}

/// The plain form: no address VGPR, every lane at the instruction's
/// offset.
const LOAD_PLAIN: Line = (
    "buffer_load_dword v4, off, s[0:3], 0",
    &[0xe0300000, 0x80000400],
);
const LOAD_PLAIN_4: Line = (
    "buffer_load_dword v4, off, s[0:3], 0 offset:4",
    &[0xe0300004, 0x80000400],
);
const LOAD_X4_PLAIN: Line = (
    "buffer_load_dwordx4 v[4:7], off, s[0:3], 0",
    &[0xe0380000, 0x80000400],
);
const LOAD_FORMAT_X_PLAIN_4: Line = (
    "buffer_load_format_x v4, off, s[0:3], 0 offset:4",
    &[0xe0000004, 0x80000400],
);

/// Asserts that v4.. of each lane of [`SOME_LANES`] read `want`, and that
/// the inactive lane 1 kept its v4.
fn plain_read(wave: &Wave64, want: &[u32]) {
    for lane in SOME {
        for (i, &value) in want.iter().enumerate() {
            assert_eq!(
                wave.vgpr(4 + i as u8, lane),
                value,
                "lane {lane} v{}",
                4 + i
            );
        }
    }
    assert_eq!(wave.vgpr(4, 1), UNTOUCHED, "an inactive lane");
}

#[test]
fn a_plain_load_reads_at_the_instructions_offset_for_every_active_lane() {
    // v1 holds a different offset in each lane; the plain form reads none.
    let lanes = |lane: usize| 16 * lane as u32;
    let mut wave = lane_load_wave(lanes);
    run(&mut wave, &[LOAD_X4_PLAIN, ENDPGM]).unwrap();
    plain_read(&wave, &[0x5000, 0x5001, 0x5002, 0x5003]);
    let mut wave = lane_load_wave(lanes);
    run(&mut wave, &[LOAD_PLAIN, ENDPGM]).unwrap();
    plain_read(&wave, &[0x5000]);
    // A typed load reads one element there, by the descriptor's 32_UINT.
    let mut wave = lane_load_wave(lanes);
    run(&mut wave, &[LOAD_FORMAT_X_PLAIN_4, ENDPGM]).unwrap();
    plain_read(&wave, &[0x5001]);

    // A raw bound checks the instruction's offset: bytes 4 to 8 lie
    // inside 8 bytes, not inside 7, which is not given.
    let bounded = |bytes: u32| {
        let mut wave = lane_load_wave(lanes);
        let high = (MEMORY_BASE >> u32::BITS) as u32;
        wave.sgprs[..4].copy_from_slice(&[MEMORY_BASE as u32, high, bytes, RAW_BOUNDED]);
        wave
    };
    let mut wave = bounded(8);
    run(&mut wave, &[LOAD_PLAIN_4, ENDPGM]).unwrap();
    plain_read(&wave, &[0x5001]);
    let mut wave = bounded(7);
    let before = (snapshot(&wave), low_vgprs(&wave));
    assert_eq!(refusal(run(&mut wave, &[LOAD_PLAIN_4, ENDPGM])), NOT_GIVEN);
    assert!((snapshot(&wave), low_vgprs(&wave)) == before);

    // A structured record is read as record 0, the offset checked against
    // the stride (OOB_SELECT 0): in range with one record, 0 with none.
    let strided = |records: u32| {
        let mut wave = lane_load_wave(lanes);
        wave.sgprs[1] = (MEMORY_BASE >> u32::BITS) as u32 | RECORD << STRIDE_SHIFT;
        wave.sgprs[2] = records;
        wave.sgprs[3] = RAW_DWORDS & !OOB_SELECT_BITS;
        wave
    };
    let mut wave = strided(1);
    run(&mut wave, &[LOAD_PLAIN_4, ENDPGM]).unwrap();
    plain_read(&wave, &[0x5001]);
    let mut wave = strided(0);
    run(&mut wave, &[LOAD_PLAIN_4, ENDPGM]).unwrap();
    plain_read(&wave, &[0]);
}

const STORE_FORMAT_X: Line = (
    "buffer_store_format_x v4, v1, s[0:3], 0 offen",
    &[0xe0101000, 0x80000401],
);
const STORE_FORMAT_XY: Line = (
    "buffer_store_format_xy v[4:5], v1, s[0:3], 0 offen",
    &[0xe0141000, 0x80000401],
);
const STORE_FORMAT_XYZ: Line = (
    "buffer_store_format_xyz v[4:6], v1, s[0:3], 0 offen",
    &[0xe0181000, 0x80000401],
);
const STORE_FORMAT_XYZW: Line = (
    "buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen",
    &[0xe01c1000, 0x80000401],
);
const STORE_FORMAT_PLAIN_S4: Line = (
    "buffer_store_format_xyzw v[4:7], off, s[0:3], s4 offset:4",
    &[0xe01c0004, 0x04000400],
);
const STORE_FORMAT_IDX: Line = (
    "buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 idxen",
    &[0xe01c2000, 0x80000401],
);
/// The format the instruction names, not the descriptor's.
const TSTORE_8_8_UNORM: Line = (
    "tbuffer_store_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_8_8_UNORM] offen",
    &[0xe8751000, 0x80000401],
);

/// [`store_wave`] with lane 5 alone active at byte `offset`, word 3 typed
/// by `format` with the selects x, y, z, w, and v4..v8 of every lane
/// `data`.
fn typed_store_wave(format: u32, offset: u32, data: [u32; 4]) -> Wave64 {
    let mut wave = store_wave(|_| offset);
    wave.exec = 1 << 5;
    wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(format, XYZW);
    for (reg, value) in (4..).zip(data) {
        fill(&mut wave, reg, |_| value);
    }
    wave
}

/// The single float nearest `value`.
fn single(value: f64) -> u32 {
    (value as f32).to_bits()
}

/// One typed store: (store, format, byte, data, dwords written).
type TypedStoreCase = (Line, u32, u32, [u32; 4], &'static [(u32, u32)]);

/// Typed stores of every number format and channel size, each worked out
/// by hand: the bits whose typed load gives the data back.
const TYPED_STORE_CASES: [TypedStoreCase; 12] = [
    (
        STORE_FORMAT_XYZW,
        FORMAT_32_32_32_32_UINT,
        0,
        [1, 2, 3, 4],
        &[(0, 1), (1, 2), (2, 3), (3, 4)],
    ),
    (
        STORE_FORMAT_XYZ,
        74,
        4,
        [FLOAT_ONE, FLOAT_MINUS_ONE, 0x7f80_0000, 0],
        &[(1, FLOAT_ONE), (2, FLOAT_MINUS_ONE), (3, 0x7f80_0000)],
    ),
    // 16_FLOAT 1.0 in the high half of dword 1.
    (
        STORE_FORMAT_X,
        13,
        6,
        [FLOAT_ONE, 0, 0, 0],
        &[(1, 0x3c00_5001)],
    ),
    // 8_SINT -2 in byte 1.
    (
        STORE_FORMAT_X,
        6,
        1,
        [0xffff_fffe, 0, 0, 0],
        &[(0, 0x0000_fe00)],
    ),
    // 16_16_FLOAT: 2^-24, the least subnormal half, and -infinity.
    (
        STORE_FORMAT_XY,
        29,
        12,
        [0x3380_0000, 0xff80_0000, 0, 0],
        &[(3, 0xfc00_0001)],
    ),
    (
        STORE_FORMAT_XY,
        27,
        16,
        [0xffff, 0, 0, 0],
        &[(4, 0x0000_ffff)],
    ),
    (
        STORE_FORMAT_XYZW,
        60,
        20,
        [1, 2, 3, 0xff],
        &[(5, 0xff03_0201)],
    ),
    (
        STORE_FORMAT_XY,
        63,
        24,
        [u32::MAX, 7, 0, 0],
        &[(6, u32::MAX), (7, 7)],
    ),
    // 8_SNORM -1.0 (-127) in byte 3.
    (
        STORE_FORMAT_X,
        2,
        3,
        [FLOAT_MINUS_ONE, 0, 0, 0],
        &[(0, 0x8100_5000)],
    ),
    // 16_16_SNORM -1.0 (-32767), and 0.
    (
        STORE_FORMAT_XY,
        24,
        8,
        [FLOAT_MINUS_ONE, 0, 0, 0],
        &[(2, 0x0000_8001)],
    ),
    // Partial: xyzw into 32_UINT writes x alone, xyz into 8_8_UNORM x
    // and y.
    (
        STORE_FORMAT_XYZW,
        FORMAT_32_UINT,
        0,
        [9, 8, 7, 6],
        &[(0, 9)],
    ),
    (
        STORE_FORMAT_XYZ,
        14,
        2,
        [FLOAT_ONE, 0, 123, 0],
        &[(0, 0x00ff_5000)],
    ),
];

#[test]
fn a_typed_store_writes_its_formats_channels_and_keeps_the_other_bytes() {
    // Normalized quotients are not constants: 8_8_8_8_UNORM 0, 1.0,
    // 128/255 and 1/255, and 16_16_SNORM 1/32767 and -1/32767.
    let unorm = [0, FLOAT_ONE, single(128.0 / 255.0), single(1.0 / 255.0)];
    let snorm = [single(1.0 / 32767.0), single(-1.0 / 32767.0), 0, 0];
    let quotients: [TypedStoreCase; 2] = [
        (STORE_FORMAT_XYZW, 56, 0, unorm, &[(0, 0x0180_ff00)]),
        (STORE_FORMAT_XY, 24, 8, snorm, &[(2, 0xffff_0001)]),
    ];
    for (line, format, at, data, written) in TYPED_STORE_CASES.into_iter().chain(quotients) {
        let what = format!("{} format {format}", line.0);
        let mut wave = typed_store_wave(format, at, data);
        let registers = (snapshot(&wave), low_vgprs(&wave));
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = memory_with(written.iter().copied());
        assert_eq!(wave.memory.dwords, want, "{what}");
        assert!((snapshot(&wave), low_vgprs(&wave)) == registers, "{what}");
        assert_eq!(Wave64::refusal(&decoded(line)), Some(READ_ONLY), "{what}");
        assert_eq!(Wave64::writable_refusal(&decoded(line)), None, "{what}");
    }

    // An MTBUF store's own format: 8_8_UNORM, whatever the descriptor's.
    let data = [FLOAT_ONE, single(1.0 / 255.0), 0, 0];
    let mut wave = typed_store_wave(FORMAT_32_UINT, 0, data);
    run(&mut wave, &[TSTORE_8_8_UNORM, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([(0, 0x0000_01ff)]));
}

#[test]
fn a_packed_typed_store_writes_the_dword_its_load_reads() {
    // What each packed load gives is stored as the same bits, but for the
    // most negative SNORM, as -1.0 is the next one's too.
    for (format, dword, channels) in PACKED_CASES {
        let mut data = [0xdead_beef; 4];
        data[..channels.len()].copy_from_slice(channels);
        let want = match (format, dword) {
            (45, 0xffdf_f802) => 0xffdf_f807,
            (51, 0xbff7_fe00) => 0xfff7_fe01,
            _ => dword,
        };
        // One given more values than channels leaves the last.
        let mut wave = typed_store_wave(format, 4, data);
        run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM]).unwrap_or_else(|e| panic!("{format}: {e}"));
        let got = wave.memory.dwords[1];
        assert_eq!(got, want, "format {format} {dword:#x}: {got:#x}");
        assert_eq!(wave.memory.dwords, memory_with([(1, want)]));
    }
}

#[test]
fn a_scaled_store_writes_whole_numbers_and_a_packed_one_halves() {
    let cases: [TypedStoreCase; 5] = [
        // 8_8_8_8_SSCALED -128, 127, 0 and 1.
        (
            STORE_FORMAT_XYZW,
            59,
            0,
            [0xc300_0000, 0x42fe_0000, 0, FLOAT_ONE],
            &[(0, 0x0100_7f80)],
        ),
        // 8_USCALED 255 in byte 1, and 16_USCALED 65535 in the high half.
        (
            STORE_FORMAT_X,
            3,
            1,
            [0x437f_0000, 0, 0, 0],
            &[(0, 0x0000_ff00)],
        ),
        (
            STORE_FORMAT_X,
            9,
            6,
            [0x477f_ff00, 0, 0, 0],
            &[(1, 0xffff_5001)],
        ),
        // The half floats 511, -512, -1 and -2 as 2_10_10_10_SSCALED, and
        // 1, 2 and 0.5 as 10_11_11_FLOAT.
        (
            STORE_D16_XYZW,
            FORMAT_2_10_10_10_SSCALED,
            0,
            [0xe000_5ffc, 0xc000_bc00, 7, 7],
            &[(0, 0xbff8_01ff)],
        ),
        (
            STORE_D16_XYZ,
            FORMAT_10_11_11_FLOAT,
            0,
            [0x4000_3c00, 0xdead_3800, 7, 7],
            &[(0, 0x7020_03c0)],
        ),
    ];
    for (line, format, at, data, written) in cases {
        let what = format!("{} format {format}", line.0);
        let mut wave = typed_store_wave(format, at, data);
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = memory_with(written.iter().copied());
        assert_eq!(wave.memory.dwords, want, "{what}");
    }
}

#[test]
fn a_packed_or_scaled_store_of_a_value_its_bits_do_not_hold_writes_nothing() {
    // (format, x, what x is). y, z and w are 0.
    let cases: [(u32, u32, &str); 18] = [
        (54, 1024, "the first integer past 10 bits"),
        (55, 512, "the first past 10 signed bits"),
        (FORMAT_2_10_10_10_UNORM, single(0.5), "no quotient of 1023"),
        (FORMAT_2_10_10_10_UNORM, single(2.0), "past 1"),
        (51, 0x8000_0000, "-0.0"),
        (52, single(0.5), "no whole number"),
        (52, single(1024.0), "the first past 10 bits"),
        (52, FLOAT_MINUS_ONE, "a negative number"),
        (52, 0x8000_0000, "-0.0"),
        (52, 0x7fc0_0000, "a NaN"),
        (FORMAT_2_10_10_10_SSCALED, single(512.0), "past 511"),
        (FORMAT_2_10_10_10_SSCALED, single(-513.0), "past -512"),
        (FORMAT_10_11_11_FLOAT, FLOAT_MINUS_ONE, "a negative float"),
        (FORMAT_10_11_11_FLOAT, 0x8000_0000, "-0.0"),
        (
            FORMAT_10_11_11_FLOAT,
            single(1.0 / 3.0),
            "7 bits of fraction",
        ),
        (FORMAT_10_11_11_FLOAT, 0x7fc0_0000, "a NaN"),
        // Half of the least subnormal of 11 bits, which one of 10 is past.
        (FORMAT_10_11_11_FLOAT, 0x3500_0000, "under the least"),
        (
            FORMAT_11_11_10_FLOAT,
            0x3580_0000,
            "under the least of 10 bits",
        ),
    ];
    for (format, x, what) in cases {
        let mut wave = typed_store_wave(format, 0, [x, 0, 0, 0]);
        let refused = refusal(run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM]));
        assert_eq!(refused, STORE_VALUE, "format {format}: {what}");
        assert_eq!(wave.memory.dwords, memory_with([]), "{format}: {what}");
    }
    // The last channel's value is looked at as the first's.
    let mut wave = typed_store_wave(54, 0, [0, 0, 0, 4]);
    let refused = refusal(run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM]));
    assert_eq!(refused, STORE_VALUE);
    // A packed element starts at a dword alone.
    let mut wave = typed_store_wave(54, 2, [0; 4]);
    let refused = refusal(run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM]));
    assert_eq!(refused, UNALIGNED);
    // Lanes that write one packed element meet, once an instruction.
    let mut wave = store_wave(|_| 0);
    wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(54, XYZW);
    for reg in 4..8 {
        fill(&mut wave, reg, |l| l as u32 & 3);
    }
    run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([(0, 0xc030_0c03)]));
    assert_eq!(wave.lane_order_chosen, 1);
}

const STORE_D16_X: Line = (
    "buffer_store_format_d16_x v4, v1, s[0:3], 0 offen",
    &[0xe2101000, 0x80000401],
);
const STORE_D16_XY: Line = (
    "buffer_store_format_d16_xy v4, v1, s[0:3], 0 offen",
    &[0xe2141000, 0x80000401],
);
const STORE_D16_XYZ: Line = (
    "buffer_store_format_d16_xyz v[4:5], v1, s[0:3], 0 offen",
    &[0xe2181000, 0x80000401],
);
const STORE_D16_XYZW: Line = (
    "buffer_store_format_d16_xyzw v[4:5], v1, s[0:3], 0 offen",
    &[0xe21c1000, 0x80000401],
);
const TSTORE_D16_X: Line = (
    "tbuffer_store_format_d16_x v4, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen",
    &[0xe8b41000, 0x80200401],
);
const TSTORE_D16_XY: Line = (
    "tbuffer_store_format_d16_xy v4, v1, s[0:3], 0 format:[BUF_FMT_16_16_FLOAT] offen",
    &[0xe8ed1000, 0x80200401],
);
const TSTORE_D16_XYZ: Line = (
    "tbuffer_store_format_d16_xyz v[4:5], v1, s[0:3], 0 format:[BUF_FMT_32_32_32_UINT] offen",
    &[0xea461000, 0x80200401],
);
const TSTORE_D16_XYZW: Line = (
    "tbuffer_store_format_d16_xyzw v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SINT] offen",
    &[0xea371000, 0x80200401],
);

#[test]
fn a_d16_store_writes_the_dwords_its_packed_halves_stand_for() {
    let cases: [TypedStoreCase; 12] = [
        // Half floats to half floats: the bits as they are, a denormal,
        // -0 and an infinity among them.
        (
            STORE_D16_XYZW,
            71,
            0,
            [0x3c00_c000, 0x8000_0001, 7, 7],
            &[(0, 0x3c00_c000), (1, 0x8000_0001)],
        ),
        (
            STORE_D16_X,
            FORMAT_16_FLOAT,
            6,
            [0x1234_7c00, 7, 7, 7],
            &[(1, 0x7c00_5001)],
        ),
        // Widened to single floats, a NaN quiet.
        (
            STORE_D16_XYZW,
            77,
            0,
            [0x3c00_c000, 0xfd01_0001, 7, 7],
            &[
                (0, 0xc000_0000),
                (1, FLOAT_ONE),
                (2, 0x3380_0000),
                (3, 0xffe0_2000),
            ],
        ),
        // 1, 0, 0 and 1 in bytes.
        (
            STORE_D16_XYZW,
            56,
            0,
            [0x0000_3c00, 0x3c00_0000, 7, 7],
            &[(0, 0xff00_00ff)],
        ),
        (
            STORE_D16_XY,
            FORMAT_16_16_SNORM,
            8,
            [0x3c00_bc00, 7, 7, 7],
            &[(2, 0x7fff_8001)],
        ),
        // Integers: zero- and sign-extended.
        (
            STORE_D16_XY,
            FORMAT_32_32_UINT,
            0,
            [0x0001_ffff, 7, 7, 7],
            &[(0, 0xffff), (1, 1)],
        ),
        (
            STORE_D16_XY,
            63,
            0,
            [0x0001_ffff, 7, 7, 7],
            &[(0, u32::MAX), (1, 1)],
        ),
        (
            STORE_D16_XYZ,
            72,
            4,
            [0x0002_0001, 0xdead_0003, 7, 7],
            &[(1, 1), (2, 2), (3, 3)],
        ),
        // The instruction's own format, whatever the descriptor's.
        (
            TSTORE_D16_X,
            FORMAT_10_11_11_UNORM,
            0,
            [0x5678_bc00, 7, 7, 7],
            &[(0, FLOAT_MINUS_ONE)],
        ),
        (
            TSTORE_D16_XY,
            FORMAT_10_11_11_UNORM,
            0,
            [0x3c00_c000, 7, 7, 7],
            &[(0, 0x3c00_c000)],
        ),
        (
            TSTORE_D16_XYZ,
            FORMAT_10_11_11_UNORM,
            0,
            [0x0002_0001, 0xdead_0003, 7, 7],
            &[(0, 1), (1, 2), (2, 3)],
        ),
        (
            TSTORE_D16_XYZW,
            FORMAT_10_11_11_UNORM,
            0,
            [0x8000_ffff, 0x7fff_0001, 7, 7],
            &[(0, 0x8000_ffff), (1, 0x7fff_0001)],
        ),
    ];
    for (line, format, at, data, written) in cases {
        let what = format!("{} format {format}", line.0);
        let mut wave = typed_store_wave(format, at, data);
        let registers = (snapshot(&wave), low_vgprs(&wave));
        run(&mut wave, &[line, ENDPGM]).unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = memory_with(written.iter().copied());
        assert_eq!(wave.memory.dwords, want, "{what}");
        assert!((snapshot(&wave), low_vgprs(&wave)) == registers, "{what}");
        assert_eq!(Wave64::refusal(&decoded(line)), Some(READ_ONLY), "{what}");
        assert_eq!(Wave64::writable_refusal(&decoded(line)), None, "{what}");
    }
}

#[test]
fn a_d16_store_its_format_does_not_hold_or_has_no_channels_for_writes_nothing() {
    let cases: [(&str, Line, u32, u32, Refusal); 6] = [
        ("8_UNORM 0.5", STORE_D16_X, 1, 0x3800, STORE_VALUE),
        ("8_UINT 256", STORE_D16_X, 5, 256, STORE_VALUE),
        ("8_SINT 128", STORE_D16_X, 6, 128, STORE_VALUE),
        ("16_FLOAT NaN", STORE_D16_X, 13, 0x7e00, STORE_VALUE),
        ("x of two", STORE_D16_X, 29, 0, STORE_CHANNELS),
        ("xyz of four", STORE_D16_XYZ, 71, 0, STORE_CHANNELS),
    ];
    for (what, line, format, data, want) in cases {
        let mut wave = typed_store_wave(format, 0, [data, 0, 0, 0]);
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{what}");
        assert_eq!(wave.memory.dwords, memory_with([]), "{what}: wrote");
        assert!((snapshot(&wave), low_vgprs(&wave)) == before, "{what}");
    }
}

#[test]
fn a_typed_store_counts_only_lanes_that_meet_at_a_channel() {
    // Lanes 0, 5, 32 and 63 write bytes 0, 1, 2 and 3 of dword 0: no two
    // meet. Then lane 32 writes byte 0 too, after lane 0.
    for (lane_32, want, chosen) in [(2, 0x3f20_0500, 0), (0, 0x3f00_0520, 1)] {
        let at = move |l| match l {
            0 => 0,
            5 => 1,
            32 => lane_32,
            _ => 3,
        };
        let mut wave = store_wave(at);
        wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(5, XYZW);
        fill(&mut wave, 4, |l| l as u32);
        run(&mut wave, &[STORE_FORMAT_X, ENDPGM]).unwrap();
        assert_eq!(wave.memory.dwords, memory_with([(0, want)]));
        assert_eq!(wave.lane_order_chosen, chosen);
    }

    // The plain form with s4 = 12: every lane at byte 16, the last last.
    let mut wave = store_data_wave(|_| UNTOUCHED);
    wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(FORMAT_32_32_32_32_UINT, XYZW);
    wave.sgprs[4] = 12;
    run(&mut wave, &[STORE_FORMAT_PLAIN_S4, ENDPGM]).unwrap();
    let written = (0..4).map(|i| (4 + u32::from(i), store_data(63, i)));
    assert_eq!(wave.memory.dwords, memory_with(written));
    assert_eq!(wave.lane_order_chosen, 1);
}

#[test]
fn an_indexed_typed_store_drops_an_element_out_of_range_whole() {
    let typed = |stride, oob_select, format| {
        let mut wave = indexed_store_wave(stride, oob_select, |_| 0);
        wave.sgprs[3] = wave.sgprs[3] & !TYPED_FIELDS | typed_fields(format, XYZW);
        wave
    };
    // Records 0, 4 and 7 written; lane 63's record 8 is past the last.
    let records = [(0, 0), (5, 4), (32, RECORDS - 1)];
    let mut wave = typed(RECORD, 1, FORMAT_32_32_32_32_UINT);
    run(&mut wave, &[STORE_FORMAT_IDX, ENDPGM]).unwrap();
    let written = records.iter().flat_map(|&(l, index)| {
        (0..4).map(move |i| (RECORD / 4 * index + u32::from(i), store_data(l, i)))
    });
    assert_eq!(wave.memory.dwords, memory_with(written));
    // The width is the format's: one dword a record of 4 bytes.
    let mut wave = typed(4, 1, FORMAT_32_UINT);
    run(&mut wave, &[STORE_FORMAT_IDX, ENDPGM]).unwrap();
    let written = records.map(|(l, index)| (index, store_data(l, 0)));
    assert_eq!(wave.memory.dwords, memory_with(written));
    // OOB_SELECT 0: a 16-byte element in an 8-byte stride straddles it.
    let mut wave = typed(8, 0, FORMAT_32_32_32_32_UINT);
    assert_eq!(
        refusal(run(&mut wave, &[STORE_FORMAT_IDX, ENDPGM])),
        ELEMENT_STRADDLES
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
}

#[test]
fn a_typed_store_not_established_writes_nothing() {
    let x = |format, value| typed_store_wave(format, 0, [value, 0, 0, 0]);
    let with_selects = |format, selects| {
        let mut wave = typed_store_wave(format, 0, [1, 2, 3, 4]);
        wave.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(format, selects);
        wave
    };
    let mut bounded = typed_store_wave(FORMAT_32_32_32_32_UINT, 0, [1, 2, 3, 4]);
    bounded.sgprs[1] = (MEMORY_BASE >> u32::BITS) as u32;
    bounded.sgprs[2] = 8;
    bounded.sgprs[3] = RAW_BOUNDED & !TYPED_FIELDS | typed_fields(FORMAT_32_32_32_32_UINT, XYZW);
    // Lane 32 of four writes 256 as 8_UINT; the lanes before it write
    // nothing either.
    let mut one_lane = store_wave(|l| l as u32);
    one_lane.sgprs[3] = RAW_DWORDS & !TYPED_FIELDS | typed_fields(5, XYZW);
    fill(&mut one_lane, 4, |l| if l == 32 { 256 } else { 1 });
    let w_zero = [SELECT_X, SELECT_X + 1, SELECT_X + 2, SELECT_ZERO];
    let x_from_y = [SELECT_X + 1, SELECT_ZERO, SELECT_ZERO, SELECT_ONE];
    let cases: [(&str, Wave64, Line, Refusal); 17] = [
        ("8_UINT 256", x(5, 256), STORE_FORMAT_X, STORE_VALUE),
        ("8_SINT 128", x(6, 128), STORE_FORMAT_X, STORE_VALUE),
        (
            "8_UNORM 0.5",
            x(1, single(0.5)),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        (
            "8_UNORM 2.0",
            x(1, single(2.0)),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        (
            "8_SNORM -0.0",
            x(2, 0x8000_0000),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        (
            "16_FLOAT 1/3",
            x(13, single(1.0 / 3.0)),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        (
            "16_FLOAT NaN",
            x(13, 0x7fc0_0000),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        (
            "16_FLOAT 2^16",
            x(13, single(65536.0)),
            STORE_FORMAT_X,
            STORE_VALUE,
        ),
        ("a lane of four", one_lane, STORE_FORMAT_X, STORE_VALUE),
        (
            "10_11_11_UNORM",
            x(FORMAT_10_11_11_UNORM, 0),
            STORE_FORMAT_XYZ,
            FORMAT,
        ),
        ("INVALID", x(0, 1), STORE_FORMAT_X, FORMAT),
        (
            "x of four",
            x(FORMAT_32_32_32_32_UINT, 1),
            STORE_FORMAT_X,
            STORE_CHANNELS,
        ),
        ("xyz of four", x(56, 0), STORE_FORMAT_XYZ, STORE_CHANNELS),
        (
            "w selected 0",
            with_selects(75, w_zero),
            STORE_FORMAT_XYZW,
            STORE_SELECT,
        ),
        (
            "x from y",
            with_selects(FORMAT_32_UINT, x_from_y),
            STORE_FORMAT_X,
            STORE_SELECT,
        ),
        (
            "16_FLOAT at byte 1",
            typed_store_wave(13, 1, [FLOAT_ONE; 4]),
            STORE_FORMAT_X,
            UNALIGNED,
        ),
        ("past the bound", bounded, STORE_FORMAT_XYZW, NOT_GIVEN),
    ];
    for (what, mut wave, line, want) in cases {
        let before = (snapshot(&wave), low_vgprs(&wave));
        assert_eq!(refusal(run(&mut wave, &[line, ENDPGM])), want, "{what}");
        assert_eq!(wave.memory.dwords, memory_with([]), "{what}: wrote");
        assert!((snapshot(&wave), low_vgprs(&wave)) == before, "{what}");
    }
    // Past the memory: the last dword of 256 is given, the next is not.
    let mut wave = typed_store_wave(FORMAT_32_32_32_32_UINT, 1020, [1, 2, 3, 4]);
    assert_eq!(
        refusal(run(&mut wave, &[STORE_FORMAT_XYZW, ENDPGM])),
        NOT_GIVEN
    );
    assert_eq!(wave.memory.dwords, memory_with([]));
    // Selects past a format's channels are not read: x, 0, 0, 1 of
    // 32_UINT writes.
    let x_only = [SELECT_X, SELECT_ZERO, SELECT_ZERO, SELECT_ONE];
    let mut wave = with_selects(FORMAT_32_UINT, x_only);
    run(&mut wave, &[STORE_FORMAT_X, ENDPGM]).unwrap();
    assert_eq!(wave.memory.dwords, memory_with([(0, 1)]));
}
