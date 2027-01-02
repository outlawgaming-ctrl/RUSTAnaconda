//! A wave of 32 lanes (docs/shader-draw-form.md §12.4 step 88): each
//! instruction whose meaning follows the wave's size.
//!
//! The words are llvm-mc's for gfx1030 in waves of 32 lanes. The shader
//! crate's corpus reads each `&[0x...]` here too, and runs it in such waves
//! alone.

use super::*;
use crate::access::EXEC_UPPER;
use crate::lanes::{PERMUTE_ACROSS_HALVES, PERMUTE_PAST_WAVE};
use crate::scalar::EXEC_OPS;

/// The lanes of a wave of 32.
const NARROW: usize = HALF_LANES;
/// Every lane of it, as a lane mask.
const NARROW_LANES: u64 = ALL_LANES >> NARROW;
/// The refusal of a pair that starts at an odd SGPR.
const MISALIGNED: Refusal = Refusal::Unestablished("a misaligned SGPR tuple");

/// A wave of 32 lanes launched whole with every lane active: v0 the lane's
/// number, in the lanes past the wave too, v1 and every SGPR untouched.
fn narrow_wave() -> Wave64 {
    let mut wave = Wave64::new();
    (wave.wave, wave.launched) = (Wave::Wave32, NARROW);
    wave.exec = NARROW_LANES;
    wave.sgprs.fill(UNTOUCHED);
    fill(&mut wave, 0, |l| l as u32);
    fill(&mut wave, 1, |_| UNTOUCHED);
    wave
}

/// `wave` as a wave of 64 lanes, every lane active.
fn widened_wave(mut wave: Wave64) -> Wave64 {
    (wave.wave, wave.launched, wave.exec) = (Wave::Wave64, LANES, ALL_LANES);
    wave
}

/// Checks VGPR `reg` of the wave's 32 lanes against `want(lane)`.
fn expect_narrow(wave: &Wave64, reg: u8, want: impl Fn(usize) -> u32) {
    let got: Vec<u32> = (0..NARROW).map(|l| wave.vgpr(reg, l)).collect();
    let want: Vec<u32> = (0..NARROW).map(want).collect();
    assert_eq!(got, want, "v{reg} by lane");
}

const CMP_S8: Line = ("v_cmp_lt_u32_e64 s8, 15, v0", &[0xd4c10008, 0x0002008f]);
const CMP_S5: Line = ("v_cmp_lt_u32_e64 s5, 15, v0", &[0xd4c10005, 0x0002008f]);
const CMP_VCC_HI: Line = ("v_cmp_lt_u32_e64 vcc_hi, 15, v0", &[0xd4c1006b, 0x0002008f]);
/// The lanes of a wave of 32 above lane 15.
const ABOVE_15: u32 = 0xffff_0000;

#[test]
fn a_compare_writes_one_sgpr_whichever_it_is() {
    let mut wave = narrow_wave();
    wave.vcc = 0x1111_1111_2222_2222;
    run(&mut wave, &[CMP_S8, CMP_S5, CMP_VCC_HI, ENDPGM]).unwrap();
    assert_eq!((wave.sgprs[8], wave.sgprs[9]), (ABOVE_15, UNTOUCHED));
    assert_eq!((wave.sgprs[5], wave.sgprs[6]), (ABOVE_15, UNTOUCHED));
    assert_eq!(wave.vcc, 0xffff_0000_2222_2222, "vcc_hi alone");
    // The same words in a wave of 64 lanes: a pair, which writes over the
    // register beside it, and none at an odd one.
    let mut wide = widened_wave(narrow_wave());
    let words = |line: Line| [line.1, ENDPGM.1].concat();
    wide.run(&words(CMP_S8), STEP_LIMIT).unwrap();
    assert_eq!((wide.sgprs[8], wide.sgprs[9]), (ABOVE_15, u32::MAX));
    let refused = wide.run(&words(CMP_S5), STEP_LIMIT);
    assert_eq!(refusal(refused), MISALIGNED);
}

const SELECT_S5: Line = ("v_cndmask_b32_e64 v1, 1, 2, s5", &[0xd5010001, 0x00150481]);
const SELECT_VCC_HI: Line = (
    "v_cndmask_b32_e64 v1, 1, 2, vcc_hi",
    &[0xd5010001, 0x01ad0481],
);
const SELECT_VCC: Line = ("v_cndmask_b32_e32 v1, 7, v0, vcc_lo", &[0x02020087]);

#[test]
fn a_select_reads_one_sgpr_whichever_it_is() {
    const MASK: u32 = 0x8001_0ff3;
    let picks = |l: usize| MASK >> l & 1 == 1;
    let mut wave = narrow_wave();
    (wave.sgprs[5], wave.sgprs[6]) = (MASK, !MASK);
    run(&mut wave, &[SELECT_S5, ENDPGM]).unwrap();
    expect_narrow(&wave, 1, |l| if picks(l) { 2 } else { 1 });
    wave.vcc = u64::from(MASK) << NARROW | u64::from(!MASK);
    run(&mut wave, &[SELECT_VCC_HI, ENDPGM]).unwrap();
    expect_narrow(&wave, 1, |l| if picks(l) { 2 } else { 1 });
    run(&mut wave, &[SELECT_VCC, ENDPGM]).unwrap();
    expect_narrow(&wave, 1, |l| if picks(l) { 7 } else { l as u32 });
    assert_eq!(wave.vgpr(1, NARROW), UNTOUCHED, "no lane past the wave");
}

const ADD_CO_S5: Line = ("v_add_co_u32 v1, s5, v0, v2", &[0xd70f0501, 0x00020500]);
const ADD_CI_S7: Line = (
    "v_add_co_ci_u32_e64 v3, s7, v0, v2, s5",
    &[0xd5280703, 0x00160500],
);
const ADD_CI_VCC: Line = (
    "v_add_co_ci_u32_e32 v3, vcc_lo, v0, v2, vcc_lo",
    &[0x50060500],
);

#[test]
fn a_carry_goes_out_to_and_comes_in_from_one_sgpr() {
    // Lane `l` adds `-l`: every lane but lane 0 carries, and with a carry
    // in each sum is one more.
    let mut wave = narrow_wave();
    fill(&mut wave, 2, |l| (l as u32).wrapping_neg());
    run(&mut wave, &[ADD_CO_S5, ADD_CI_S7, ENDPGM]).unwrap();
    expect_narrow(&wave, 1, |_| 0);
    expect_narrow(&wave, 3, |l| u32::from(l != 0));
    assert_eq!(wave.sgprs[5..9], [!1, UNTOUCHED, !1, UNTOUCHED]);
    wave.vcc = 0x1234_5678_0000_0001;
    run(&mut wave, &[ADD_CI_VCC, ENDPGM]).unwrap();
    expect_narrow(&wave, 3, |l| u32::from(l == 0));
    assert_eq!(wave.vcc, 0x1234_5678_ffff_fffe, "vcc_hi is not its own");
}

const CMP_VCC: Line = ("v_cmp_gt_u32_e32 vcc_lo, 16, v0", &[0x7d880090]);
const CMPX: Line = ("v_cmpx_gt_u32_e32 16, v0", &[0x7da80090]);
const BRANCH_VCCZ: Line = ("s_cbranch_vccz 1", &[0xbf860001]);
const BRANCH_VCCNZ: Line = ("s_cbranch_vccnz 1", &[0xbf870001]);
const SET_S0: Line = ("s_mov_b32 s0, 1", &[0xbe800381]);
const SET_S1: Line = ("s_mov_b32 s1, 1", &[0xbe810381]);
const READ_VCCZ: Line = ("s_mov_b32 s2, src_vccz", &[0xbe8203fb]);
const READ_EXECZ: Line = ("s_mov_b32 s2, src_execz", &[0xbe8203fc]);

#[test]
fn a_compare_to_vcc_keeps_its_upper_half_and_one_to_exec_has_none() {
    let mut wave = narrow_wave();
    wave.vcc = 0xfeed_f00d_0000_0000;
    run(&mut wave, &[CMP_VCC, CMPX, READ_EXECZ, ENDPGM]).unwrap();
    assert_eq!(wave.vcc, 0xfeed_f00d_0000_ffff);
    assert_eq!((wave.exec, wave.sgprs[2]), (0xffff, 0));
}

#[test]
fn vcc_is_zero_by_its_low_half_alone() {
    let lines = [BRANCH_VCCZ, SET_S0, BRANCH_VCCNZ, SET_S1, READ_VCCZ, ENDPGM];
    for (low, high) in [(0, 1), (1, 0), (0, 0), (1, 1)] {
        let mut wave = narrow_wave();
        wave.sgprs[..3].fill(0);
        wave.vcc = high << NARROW | low;
        run(&mut wave, &lines).unwrap();
        let zero = u32::from(low == 0);
        // Each branch skips the move after it.
        assert_eq!(wave.sgprs[..3], [1 - zero, zero, zero], "{low}, {high}");
        // In a wave of 64 lanes both halves count.
        let mut wide = widened_wave(wave);
        wide.sgprs[..3].fill(0);
        run(&mut wide, &lines).unwrap();
        let zero = u32::from((low, high) == (0, 0));
        assert_eq!(wide.sgprs[..3], [1 - zero, zero, zero], "{low}, {high}");
    }
}

/// Each EXEC operation of a wave of 32 lanes, `s6` its source and `s5` its
/// destination, with the new EXEC's bit for the source's and EXEC's: bit
/// `2 * source + exec` of the number.
const NARROW_EXEC_OPS: [(Line, u8); 12] = [
    (("s_and_saveexec_b32 s5, s6", &[0xbe853c06]), 0b1000),
    (("s_or_saveexec_b32 s5, s6", &[0xbe853d06]), 0b1110),
    (("s_xor_saveexec_b32 s5, s6", &[0xbe853e06]), 0b0110),
    (("s_andn2_saveexec_b32 s5, s6", &[0xbe853f06]), 0b0100),
    (("s_orn2_saveexec_b32 s5, s6", &[0xbe854006]), 0b1101),
    (("s_nand_saveexec_b32 s5, s6", &[0xbe854106]), 0b0111),
    (("s_nor_saveexec_b32 s5, s6", &[0xbe854206]), 0b0001),
    (("s_xnor_saveexec_b32 s5, s6", &[0xbe854306]), 0b1001),
    (("s_andn1_saveexec_b32 s5, s6", &[0xbe854406]), 0b0010),
    (("s_orn1_saveexec_b32 s5, s6", &[0xbe854506]), 0b1011),
    (("s_andn1_wrexec_b32 s5, s6", &[0xbe854606]), 0b0010),
    (("s_andn2_wrexec_b32 s5, s6", &[0xbe854706]), 0b0100),
];

#[test]
fn the_exec_operations_of_a_wave_of_32_lanes_act_on_the_low_half() {
    for (line, bits) in NARROW_EXEC_OPS {
        // The third pair leaves no lane for the operations that could.
        for (source, exec) in [
            (0xff00_ff01u32, 0x0ff0_0f05u32),
            (0, u32::MAX),
            (u32::MAX, 0),
            (0xaaaa_aaaa, 0xaaaa_aaaa),
        ] {
            let at = format!("{}, {source:#x}, {exec:#x}", line.0);
            let mut wave = narrow_wave();
            (wave.exec, wave.sgprs[6]) = (exec.into(), source);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            let bit = |l: usize| bits >> (2 * (source >> l & 1) + (exec >> l & 1)) & 1;
            let after = (0..NARROW).fold(0, |mask, l| mask | u32::from(bit(l)) << l);
            let kept = if line.0.contains("wrexec") {
                after
            } else {
                exec
            };
            assert_eq!(wave.exec, u64::from(after), "{at}: EXEC");
            assert_eq!(wave.sgprs[5], kept, "{at}: destination");
            assert_eq!(wave.scc, after != 0, "{at}: SCC");
            assert_eq!(wave.sgprs[4], UNTOUCHED);
            assert_eq!(wave.sgprs[7], UNTOUCHED);
        }
    }
}

const SAVE_TO_EXEC: Line = ("s_and_saveexec_b32 exec_lo, s6", &[0xbefe3c06]);
const WIDE_SAVE: Line = ("s_and_saveexec_b64 s[4:5], s[6:7]", &[0xbe842406]);

#[test]
fn an_exec_operation_of_the_other_size_is_refused() {
    for (line, _) in NARROW_EXEC_OPS {
        let mut wide = widened_wave(narrow_wave());
        assert_eq!(
            refusal(wide.run(line.1, STEP_LIMIT)),
            Refusal::Opcode,
            "{}",
            line.0
        );
    }
    // Every `_b64` form: each opcode's first dword, by the decoder's table.
    let wide = anaconda_rdna::table::opcodes(anaconda_rdna::Encoding::Sop1);
    for (name, _, _) in EXEC_OPS {
        let info = wide.iter().find(|info| info.name == *name).unwrap();
        let word = WIDE_SAVE.1[0] & !0xff00 | u32::from(info.op) << 8;
        let refused = narrow_wave().run(&[word], STEP_LIMIT);
        assert_eq!(refusal(refused), Refusal::Opcode, "{name}");
    }
    let refused = run(&mut narrow_wave(), &[SAVE_TO_EXEC]);
    let wanted = Refusal::Unestablished("a saveexec whose destination is EXEC");
    assert_eq!(refusal(refused), wanted);
}

/// Instructions that name EXEC's upper half, by itself or as the second
/// dword of a 64-bit operand.
const EXEC_UPPER_LINES: [Line; 8] = [
    ("s_mov_b32 exec_hi, s5", &[0xbeff0305]),
    ("s_mov_b32 exec_hi, -1", &[0xbeff03c1]),
    ("s_mov_b32 s5, exec_hi", &[0xbe85037f]),
    ("v_mov_b32_e32 v1, exec_hi", &[0x7e02027f]),
    ("s_mov_b64 exec, -1", &[0xbefe04c1]),
    ("s_mov_b64 s[4:5], exec", &[0xbe84047e]),
    ("s_mov_b64 exec, s[4:5]", &[0xbefe0404]),
    (
        "v_cmp_lt_u32_e64 exec_hi, 15, v0",
        &[0xd4c1007f, 0x0002008f],
    ),
];

#[test]
fn a_wave_of_32_lanes_that_names_execs_upper_half_stops_by_name() {
    for line in EXEC_UPPER_LINES {
        let inst = decode_wave(line.1, 0, Wave::Wave32).unwrap().0;
        // Found whatever the wave holds, so with no lane active too.
        assert_eq!(Wave64::refusal(&inst), Some(EXEC_UPPER), "{}", line.0);
        let refused = run(&mut narrow_wave(), &[line, ENDPGM]);
        assert_eq!(refusal(refused), EXEC_UPPER, "{}", line.0);
    }
}

const WRITE_VCC_HI: Line = ("s_mov_b32 vcc_hi, s5", &[0xbeeb0305]);
const READ_VCC_HI: Line = ("s_mov_b32 s7, vcc_hi", &[0xbe87036b]);
const LANES_READ_VCC_HI: Line = ("v_mov_b32_e32 v1, vcc_hi", &[0x7e02026b]);
const READ_VCC_PAIR: Line = ("s_mov_b64 s[8:9], vcc", &[0xbe88046a]);

#[test]
fn vccs_upper_half_is_an_ordinary_register_in_a_wave_of_32_lanes() {
    let mut wave = narrow_wave();
    wave.vcc = 0x1111_1111_2222_2222;
    wave.sgprs[5] = 0x55;
    let lines = [
        WRITE_VCC_HI,
        READ_VCC_HI,
        LANES_READ_VCC_HI,
        READ_VCC_PAIR,
        ENDPGM,
    ];
    run(&mut wave, &lines).unwrap();
    assert_eq!(wave.vcc, 0x0000_0055_2222_2222);
    assert_eq!(wave.sgprs[7..10], [0x55, 0x2222_2222, 0x55]);
    expect_narrow(&wave, 1, |_| 0x55);
}

const READ_LANE_33: Line = ("v_readlane_b32 s5, v0, 33", &[0xd7600005, 0x00014300]);
const READ_LANE_S6: Line = ("v_readlane_b32 s5, v0, s6", &[0xd7600005, 0x00000d00]);
const WRITE_LANE_33: Line = ("v_writelane_b32 v1, s5, 33", &[0xd7610001, 0x00014205]);

#[test]
fn a_lane_select_is_taken_modulo_32() {
    let mut wave = narrow_wave();
    run(&mut wave, &[READ_LANE_33, WRITE_LANE_33, ENDPGM]).unwrap();
    assert_eq!(wave.sgprs[5], 1, "lane 1's number");
    expect(&wave, 1, |l| if l == 1 { 1 } else { UNTOUCHED });
    for (select, lane) in [(31, 31), (32, 0), (63, 31), (u32::MAX, 31)] {
        wave.sgprs[6] = select;
        run(&mut wave, &[READ_LANE_S6, ENDPGM]).unwrap();
        assert_eq!(wave.sgprs[5], lane, "lane {select}");
    }
}

const PERMUTE: Line = ("ds_permute_b32 v1, v2, v0", &[0xdac80000, 0x01000002]);
const BACKWARD_PERMUTE: Line = ("ds_bpermute_b32 v1, v2, v0", &[0xdacc0000, 0x01000002]);

#[test]
fn a_permute_reaches_the_waves_lanes_and_none_past_them() {
    for line in [PERMUTE, BACKWARD_PERMUTE] {
        // The lanes reversed, by the address modulo 64 lanes, as both
        // readings of it have it.
        for turns in [0, 1] {
            let mut wave = narrow_wave();
            fill(&mut wave, 2, |l| (31 - l as u32 % 32 + 64 * turns) * 4);
            run(&mut wave, &[line, ENDPGM]).unwrap();
            expect_narrow(&wave, 1, |l| 31 - l as u32);
        }
        // Lane 33 is none of the wave's modulo 64, and lane 1 modulo 32.
        let mut wave = narrow_wave();
        fill(&mut wave, 2, |_| 33 * 4);
        let refused = run(&mut wave, &[line, ENDPGM]);
        assert_eq!(refusal(refused), PERMUTE_PAST_WAVE, "{}", line.0);
        let refused = run(&mut widened_wave(wave), &[line, ENDPGM]);
        assert_eq!(refusal(refused), PERMUTE_ACROSS_HALVES, "{}", line.0);
    }
}

/// What the lanes of a wave of 32 read of each other as the low half of a
/// wave of 64 does: the operations never leave 32 lanes.
const WITHIN_32: [Line; 5] = [
    ("v_mbcnt_lo_u32_b32 v1, -1, 0", &[0xd7650001, 0x000100c1]),
    (
        "v_mov_b32_dpp v1, v0 row_ror:1 row_mask:0xf bank_mask:0xf",
        &[0x7e0202fa, 0xff012100],
    ),
    (
        "v_permlanex16_b32 v1, v0, s0, s1",
        &[0xd7780001, 0x00040100],
    ),
    (
        "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,16)",
        &[0xd8d4401f, 0x01000000],
    ),
    ("v_readfirstlane_b32 s5, v0", &[0x7e0a0500]),
];
const MBCNT_HI: Line = ("v_mbcnt_hi_u32_b32 v1, -1, v0", &[0xd7660001, 0x000200c1]);

#[test]
fn the_moves_within_32_lanes_are_those_of_a_low_half() {
    for line in WITHIN_32 {
        let mut wave = narrow_wave();
        (wave.sgprs[0], wave.sgprs[1]) = (0x7654_3210, 0xfedc_ba98);
        let mut wide = widened_wave(wave.clone());
        run(&mut wave, &[line, ENDPGM]).unwrap();
        run(&mut wide, &[line, ENDPGM]).unwrap();
        assert_eq!(wave.sgprs, wide.sgprs, "{}", line.0);
        expect_narrow(&wave, 1, |l| wide.vgpr(1, l));
        assert_eq!(wave.vgpr(1, NARROW), UNTOUCHED, "{}", line.0);
    }
    // No lane of the wave has one below it in the upper half.
    let mut wave = narrow_wave();
    run(&mut wave, &[MBCNT_HI, ENDPGM]).unwrap();
    expect_narrow(&wave, 1, |l| l as u32);
}

const SAVE_VCC: Line = ("s_and_saveexec_b32 s5, vcc_lo", &[0xbe853c6a]);
const COUNT_EXEC: Line = ("s_bcnt1_i32_b32 s5, exec_lo", &[0xbe850f7e]);

#[test]
fn a_lane_of_a_wave_of_32_runs_alone_in_a_wave_of_32() {
    let mut whole = narrow_wave();
    whole.vcc = 1 << 9;
    let mut alone = whole.alone(9);
    assert_eq!((alone.wave, alone.launched), (Wave::Wave32, 1));
    // Its bit of a mask is its own; how many lanes share the wave is not.
    run(&mut alone, &[SAVE_VCC, SELECT_S5, ENDPGM]).unwrap();
    assert_eq!((alone.exec, alone.sgprs[5]), (1, 1));
    assert_eq!(alone.vgpr(1, 0), 2);
    let refused = run(&mut alone, &[COUNT_EXEC]);
    assert_eq!(refusal(refused), MASK_AS_NUMBER);
    let refused = run(&mut alone, &[READ_LANE_33]);
    assert_eq!(refusal(refused), CROSSES_UNLAUNCHED);
}

const SELECT_MASK: Line = ("s_cselect_b32 s5, vcc_lo, exec_lo", &[0x85057e6a]);
const SELECT_EXEC: Line = ("s_cselect_b32 exec_lo, s5, s7", &[0x857e0705]);

#[test]
fn a_select_between_lane_masks_takes_one_dword() {
    const MASK: u32 = 0x8001_0ff3;
    for (scc, taken, left) in [(true, MASK, MASK), (false, u32::MAX, !MASK)] {
        let mut wave = narrow_wave();
        wave.scc = scc;
        wave.vcc = 0xfeed_f00d << NARROW | u64::from(MASK);
        wave.sgprs[7] = !MASK;
        let mut alone = wave.alone(9);
        run(&mut wave, &[SELECT_MASK, SELECT_EXEC, ENDPGM]).unwrap();
        assert_eq!((wave.sgprs[5], wave.sgprs[6]), (taken, UNTOUCHED));
        assert_eq!(wave.exec, u64::from(left));
        // A lane alone has its own bit of either mask.
        run(&mut alone, &[SELECT_MASK, ENDPGM]).unwrap();
        assert_eq!(alone.sgprs[5], 1, "lane 9 is set in both");
        for wave in [&mut wave, &mut alone] {
            let refused = run(wave, &[CSELECT_VCC_EXEC]);
            assert_eq!(refusal(refused), EXEC_UPPER);
        }
    }
}
