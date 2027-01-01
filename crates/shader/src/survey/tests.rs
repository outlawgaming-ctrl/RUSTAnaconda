//! Programs here are hand-assembled from the encodings' field tables
//! (`anaconda_rdna::layout`); each test checks the text its words decode
//! to, so a word that is not the instruction meant fails it.

use super::*;
use crate::emit::NO_CALLEE;
use crate::lower;
use anaconda_wave::jump::CODE_NOT_GIVEN;
use anaconda_wave::Refusal;

/// `s_nop 0`.
const NOP: u32 = 0xbf80_0000;
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// `s_cbranch_scc1 2`.
const SKIP_TWO: u32 = 0xbf85_0002;
/// `s_swappc_b64 s[4:5], s[2:3]`: a call, with no callee linked.
const CALL: u32 = 0xbe84_2102;
/// `s_setpc_b64 s[2:3]`: a jump to a register's address.
const JUMP: u32 = 0xbe80_2002;
/// `s_call_b64 s[4:5], 1`: a call to a place in the program.
const CALL_PLACE: u32 = 0xbb04_0001;
/// `s_cbranch_scc1 1`.
const SKIP_ONE: u32 = 0xbf85_0001;
/// `s_cbranch_scc1 -3`.
const BACK_THREE: u32 = 0xbf85_fffd;
/// `s_branch 5`.
const AHEAD_FIVE: u32 = 0xbf82_0005;
/// `s_load_dwordx4 s[4:7], s[2:3], 0x20`, its data register encoded as
/// s5, which no tuple of four starts on.
const LOAD_4_MISALIGNED: [u32; 2] = [0xf408_0141, 0xfa00_0020];
/// The bit of an image instruction's first dword that gives it one more
/// address dword.
const ONE_MORE_ADDRESS_DWORD: u32 = 1 << 1;
/// The bit of an export's first dword that marks its sources compressed.
const COMPRESSED: u32 = 1 << 10;
/// `exp pos0 v0, v1, v2, v3 done vm`.
const EXPORT_POSITION: [u32; 2] = [0xf800_18cf, 0x0302_0100];
/// `exp param0 v0, v1, v2, v3`.
const EXPORT_PARAMETER: [u32; 2] = [0xf800_020f, 0x0302_0100];
/// `v_frexp_mant_f16_e32 v0, v1`, which the interpreter refuses.
const REFUSED: u32 = 0x7e00_b301;
/// No encoding has these high bits.
const NO_ENCODING: u32 = 0xec44_60cd;
/// What the log calls it.
const UNDECODED: &str = "(undecoded word: high bits 0x3b)";
/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0x1c3`: single floats
/// rounded toward zero, which the interpreter refuses.
const SET_MODE: [u32; 2] = [0xba80_3801, 0x0000_01c3];
/// `s_load_dwordx8 s[8:15], s[2:3], 0x20`.
const LOAD_8: [u32; 2] = [0xf40c_0201, 0xfa00_0020];
/// `s_load_dwordx4 s[4:7], s[2:3], s5 glc`: an offset register.
const LOAD_4_REGISTER: [u32; 2] = [0xf409_0101, 0x0a00_0000];
/// `s_load_dwordx4 s[4:7], s[2:3], -0x2 dlc`: the 21-bit offset -2.
const LOAD_4_BEFORE: [u32; 2] = [0xf408_4101, 0xfa1f_fffe];
/// `image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf` of a 2D
/// image (dimension 1).
const SAMPLE: [u32; 2] = [0xf080_0f08, 0x0082_0004];
/// `exp mrt0 v0, v1, v2, v3 done vm`.
const EXPORT_COLOUR: [u32; 2] = [0xf800_180f, 0x0302_0100];
/// `exp mrtz v0, off, off, off`: a target the interpreter does not model.
const EXPORT_DEPTH: [u32; 2] = [0xf800_0081, 0x0000_0000];

/// One instance of `kind`, `assumed` of it behind a call.
fn one(kind: &str, assumed: u32) -> (String, Count) {
    (kind.to_string(), Count { all: 1, assumed })
}

fn tally<const N: usize>(counts: [(String, Count); N]) -> Tally {
    counts.into_iter().collect()
}

#[test]
fn a_survey_goes_on_past_an_instruction_that_stops_every_wave() {
    let program = [REFUSED, REFUSED, NOP, ENDPGM];
    // Lowering sees the first stop only.
    let lowered = lower(&program, 1);
    assert_eq!(lowered.stops().len(), 1);
    assert!(!lowered.hlsl().contains("// at 1:"));

    let found = survey(&program);
    assert_eq!(found.reached, 4);
    let twice = Count { all: 2, assumed: 0 };
    assert_eq!(
        found.stops,
        tally([("v_frexp_mant_f16_e32".to_string(), twice)])
    );
    // Only the first is one a wave reaches; it is named whole, with why.
    assert_eq!(
        found.first_stops,
        ["dword 0: v_frexp_mant_f16_e32 v0, v1: opcode not run by the reference interpreter"]
    );
    assert_eq!(
        found.to_string(),
        "4 instructions reached | first stops: dword 0: v_frexp_mant_f16_e32 v0, v1: opcode not run \
         by the reference interpreter | stops: v_frexp_mant_f16_e32 x2"
    );
    // A program that runs whole has nothing to list.
    assert_eq!(survey(&[NOP, ENDPGM]).to_string(), "2 instructions reached");
}

#[test]
fn a_word_that_does_not_decode_ends_the_path() {
    // Its size is unknown, so the `s_endpgm` after it is never decoded.
    let found = survey(&[REFUSED, NO_ENCODING, ENDPGM]);
    assert_eq!(found.reached, 1);
    assert_eq!(
        found.stops,
        tally([
            one(&format!("{BEHIND_A_STOP}{UNDECODED}"), 0),
            one("v_frexp_mant_f16_e32", 0)
        ])
    );
    // So does the program's end, and a jump: what follows may be data.
    let found = survey(&[REFUSED]);
    assert_eq!(
        found.stops,
        tally([
            one(&format!("{BEHIND_A_STOP}{}", crate::PAST_END), 0),
            one("v_frexp_mant_f16_e32", 0)
        ])
    );
    let found = survey(&[JUMP, REFUSED, ENDPGM]);
    assert_eq!(found.reached, 1);
    assert_eq!(found.stops, tally([one("s_setpc_b64", 0)]));
    assert_eq!(
        found.first_stops,
        [format!("dword 0: s_setpc_b64 s[2:3]: {CODE_NOT_GIVEN}")]
    );
}

#[test]
fn what_is_reached_only_behind_an_unlinked_call_is_an_assumed_return() {
    let found = survey(&[REFUSED, CALL, REFUSED, ENDPGM]);
    assert_eq!(found.reached, 4);
    // The call itself is behind the first stop, not behind a call.
    assert_eq!(
        found.stops,
        tally([
            one("s_swappc_b64", 0),
            (
                "v_frexp_mant_f16_e32".to_string(),
                Count { all: 2, assumed: 1 }
            ),
        ])
    );
    assert_eq!(found.first_stops.len(), 1);
    assert!(found
        .to_string()
        .contains(" | stops: s_swappc_b64 x1; v_frexp_mant_f16_e32 x2~1 | "));

    // A branch around the call: what follows is reached without it too,
    // so it is no assumed return, though the path by the call is walked
    // first. What comes after it is not behind the call either.
    let around = [SKIP_TWO, CALL, NOP, REFUSED, REFUSED, ENDPGM];
    let found = survey(&around);
    assert_eq!(found.reached, 6);
    assert_eq!(
        found.stops,
        tally([
            one("s_swappc_b64", 0),
            (
                "v_frexp_mant_f16_e32".to_string(),
                Count { all: 2, assumed: 0 }
            ),
        ])
    );
    assert_eq!(
        found.first_stops,
        [
            format!("dword 1: s_swappc_b64 s[4:5], s[2:3]: {NO_CALLEE}"),
            "dword 3: v_frexp_mant_f16_e32 v0, v1: opcode not run by the reference interpreter"
                .to_string(),
        ]
    );
}

#[test]
fn register_writes_images_exports_and_loads_are_counted_by_their_forms() {
    let program: Vec<u32> = [
        &SET_MODE[..],
        &LOAD_8,
        &LOAD_8,
        &LOAD_4_REGISTER,
        &[CALL],
        &LOAD_4_BEFORE,
        &SAMPLE,
        &EXPORT_COLOUR,
        &EXPORT_DEPTH,
        &SET_MODE,
        &[ENDPGM],
    ]
    .concat();
    let lowered = lower(&program, 1);
    assert_eq!(
        lowered.stops()[0].to_string(),
        "dword 0: s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0x1c3: hardware result not \
         established: a single-float round mode other than nearest even"
    );
    let found = survey(&program);
    assert_eq!(found.reached, 11);
    assert_eq!(
        found.set_registers,
        tally([("(1, 0, 8, 0x1c3)".to_string(), Count { all: 2, assumed: 1 })])
    );
    assert_eq!(
        found.loads,
        tally([
            one("s_load_dwordx4 dlc negative unaligned", 1),
            one("s_load_dwordx4 glc soffset", 0),
            (
                "s_load_dwordx8 plain".to_string(),
                Count { all: 2, assumed: 0 }
            ),
        ])
    );
    assert_eq!(found.images, tally([one("image_sample dim:1", 1)]));
    assert_eq!(
        found.exports,
        tally([
            one("mrt en:0xf done vm: lowered", 1),
            one("target 8 en:0x1: operand not modelled", 1),
        ])
    );
    let stops: Vec<_> = found
        .stops
        .iter()
        .map(|(name, n)| (&**name, n.all))
        .collect();
    assert_eq!(
        stops,
        [
            ("exp (operand not modelled)", 1),
            // No `image_sample` or `s_load_dwordx8`: the plain forms are
            // lowered, and stop a wave by its values or the lowering's
            // own refusals only (docs/shader-draw-form.md §11.10).
            ("s_load_dwordx4 (modifier not applied: dlc)", 1),
            ("s_load_dwordx4 (modifier not applied: glc)", 1),
            ("s_setreg_imm32_b32", 2),
            ("s_swappc_b64", 1),
        ]
    );
    let line = found.to_string();
    for part in [
        " | setreg: (1, 0, 8, 0x1c3) x2~1 | ",
        " | image: image_sample dim:1 x1~1 | ",
        " | exp: mrt en:0xf done vm: lowered x1~1; target 8 en:0x1: operand not modelled x1~1 | ",
        " | load: s_load_dwordx4 dlc negative unaligned x1~1; s_load_dwordx4 glc soffset x1; \
         s_load_dwordx8 plain x2",
    ] {
        assert!(line.contains(part), "{part}\n{line}");
    }
}

#[test]
fn an_images_flags_are_named() {
    let image = |word: u32, second: u32| {
        let found = survey(&[SAMPLE[0] | word, SAMPLE[1] | second, ENDPGM]);
        found.images.into_keys().next().unwrap()
    };
    // unorm, glc, r128, tfe, lwe, slc and dlc are bits of the first dword;
    // a16 and d16 of the second.
    assert_eq!(image(1 << 12, 0), "image_sample dim:1 unorm");
    assert_eq!(
        image(1 << 13 | 1 << 25 | 1 << 7, 0),
        "image_sample dim:1 glc slc dlc"
    );
    assert_eq!(
        image(1 << 15 | 1 << 16 | 1 << 17, 0),
        "image_sample dim:1 r128 tfe lwe"
    );
    assert_eq!(image(0, 1 << 30 | 1 << 31), "image_sample dim:1 a16 d16");
}

#[test]
fn a_long_line_is_cut_and_the_rest_counted() {
    let mut found = Survey {
        reached: 1,
        ..Survey::default()
    };
    for stop in 0..MOST_FIRST_STOPS + 2 {
        found.first_stops.push(format!("stop {stop}"));
    }
    for kind in 0..MOST_KINDS + 3 {
        found
            .loads
            .insert(format!("kind {kind:02}"), Count::default());
    }
    let line = found.to_string();
    assert!(
        line.contains("; stop 7; and 2 more | load: kind 00 x0; "),
        "{line}"
    );
    assert!(line.ends_with("; kind 47 x0; and 3 more"), "{line}");
    // Exactly the most are listed whole.
    found.first_stops.truncate(MOST_FIRST_STOPS);
    found.loads.retain(|kind, _| kind.as_str() < "kind 48");
    let line = found.to_string();
    assert!(!line.contains("more"), "{line}");
    assert!(line.ends_with("; kind 47 x0"), "{line}");
}

#[test]
fn a_fault_only_a_path_past_a_stop_reaches_is_counted_apart() {
    // A wave reaches these: they are the program's own faults.
    for (program, fault) in [
        (&[NO_ENCODING][..], UNDECODED),
        (&[NOP], crate::PAST_END),
        (&[AHEAD_FIVE], crate::BRANCH_OUTSIDE),
    ] {
        assert_eq!(survey(program).stops, tally([one(fault, 0)]), "{fault}");
        // Behind a stop the survey may have walked off the code itself.
        let behind: Vec<u32> = [&[REFUSED], program].concat();
        let apart = format!("{BEHIND_A_STOP}{fault}");
        assert_eq!(
            survey(&behind).stops,
            tally([one(&apart, 0), one("v_frexp_mant_f16_e32", 0)]),
            "{fault}"
        );
        // Behind a call it is an assumed return as well.
        let behind: Vec<u32> = [&[CALL], program].concat();
        assert_eq!(
            survey(&behind).stops,
            tally([one(&apart, 1), one("s_swappc_b64", 0)]),
            "{fault}"
        );
    }
    assert_eq!(
        survey(&[REFUSED, AHEAD_FIVE]).to_string(),
        "2 instructions reached | first stops: dword 0: v_frexp_mant_f16_e32 v0, v1: opcode not run \
         by the reference interpreter | stops: behind a stop (branch outside the program) x1; \
         v_frexp_mant_f16_e32 x1"
    );
}

#[test]
fn a_path_ends_at_each_instruction_no_wave_falls_through() {
    for (word, stop, refusal) in [
        (JUMP, "dword 0: s_setpc_b64 s[2:3]", CODE_NOT_GIVEN),
        (0xbe80_2202, "dword 0: s_rfe_b64 s[2:3]", Refusal::Opcode),
        (0xbf9b_0000, "dword 0: s_endpgm_saved", Refusal::Opcode),
        (
            0xbf9e_0000,
            "dword 0: s_endpgm_ordered_ps_done",
            Refusal::Opcode,
        ),
        (0xbf9f_0000, "dword 0: s_code_end", Refusal::Opcode),
    ] {
        let found = survey(&[word, REFUSED, ENDPGM]);
        assert_eq!(found.reached, 1, "{stop}");
        assert_eq!(found.first_stops, [format!("{stop}: {refusal}")]);
    }
}

#[test]
fn a_call_to_a_place_in_the_program_is_a_call_too() {
    let found = survey(&[CALL_PLACE, REFUSED, ENDPGM]);
    assert_eq!(found.reached, 3);
    assert_eq!(
        found.first_stops,
        [format!("dword 0: s_call_b64 s[4:5], 1: {NO_CALLEE}")]
    );
    assert_eq!(
        found.stops,
        tally([one("s_call_b64", 0), one("v_frexp_mant_f16_e32", 1)])
    );
    // The place it names is walked too, behind its refusal: the callee's
    // registers are the caller's, so it is no assumed return.
    let found = survey(&[CALL_PLACE, ENDPGM, REFUSED, ENDPGM]);
    assert_eq!(found.reached, 4);
    assert_eq!(
        found.stops,
        tally([one("s_call_b64", 0), one("v_frexp_mant_f16_e32", 0)])
    );
    // A place outside the program is not.
    let outside = CALL_PLACE | 0x10;
    let found = survey(&[outside, ENDPGM]);
    assert_eq!(found.reached, 2);
    assert_eq!(found.stops, tally([one("s_call_b64", 0)]));
}

#[test]
fn a_loop_past_a_stop_ends_and_the_least_path_stands() {
    // A branch back to a stop: the survey ends, each case counted once.
    let found = survey(&[REFUSED, NOP, BACK_THREE, ENDPGM]);
    assert_eq!(found.reached, 4);
    assert_eq!(found.stops, tally([one("v_frexp_mant_f16_e32", 0)]));

    // The loop's body is walked behind the call first, then again from
    // the branch around the call: what follows the loop is behind nothing.
    let found = survey(&[SKIP_ONE, CALL, NOP, BACK_THREE, REFUSED, ENDPGM]);
    assert_eq!(found.reached, 6);
    assert_eq!(
        found.stops,
        tally([one("s_swappc_b64", 0), one("v_frexp_mant_f16_e32", 0)])
    );
    assert_eq!(found.first_stops.len(), 2);
}

#[test]
fn the_rarer_forms_of_loads_images_and_exports_are_named() {
    let kinds = |program: &[u32], tally: fn(Survey) -> Tally| {
        let program: Vec<u32> = [program, &[ENDPGM]].concat();
        tally(survey(&program)).into_keys().collect::<Vec<_>>()
    };
    assert_eq!(
        kinds(&LOAD_4_MISALIGNED, |found| found.loads),
        ["s_load_dwordx4 misaligned"]
    );
    let more = [SAMPLE[0] | ONE_MORE_ADDRESS_DWORD, SAMPLE[1], 5];
    assert_eq!(
        kinds(&more, |found| found.images),
        ["image_sample dim:1 nsa"]
    );
    let compressed = [EXPORT_COLOUR[0] | COMPRESSED, EXPORT_COLOUR[1]];
    assert_eq!(
        kinds(&compressed, |found| found.exports),
        ["mrt en:0xf compr done vm: lowered"]
    );
    assert_eq!(
        kinds(&EXPORT_POSITION, |found| found.exports),
        ["pos en:0xf done vm: lowered"]
    );
    assert_eq!(
        kinds(&EXPORT_PARAMETER, |found| found.exports),
        ["param en:0xf: lowered"]
    );
    // `exp null off, off, off, off done vm`.
    assert_eq!(
        kinds(&[0xf800_1890, 0], |found| found.exports),
        ["null en:0x0 done vm: lowered"]
    );
    // An export the interpreter runs and lowering has no form for.
    let not_lowered = Stop::NotLowered {
        offset: 0,
        instruction: "exp".to_string(),
    };
    assert_eq!(outcome(Some(&not_lowered)), "not lowered yet");
}

#[test]
fn a_register_immediate_wider_than_its_field_is_no_register_write() {
    let (inst, _) = anaconda_rdna::decode_wave(&SET_MODE, 0, anaconda_rdna::Wave::Wave64).unwrap();
    assert_eq!(set_register(&inst).as_deref(), Some("(1, 0, 8, 0x1c3)"));
    let mut wide = inst.clone();
    for operand in &mut wide.operands {
        if let Value::Imm(bits) = &mut operand.value {
            *bits |= 1 << u16::BITS;
        }
    }
    assert_eq!(set_register(&wide), None);
}

#[test]
fn a_calling_vertex_shader_is_scanned_behind_its_call_and_others_are_not() {
    use crate::input::{InputEntry, InputRecord};
    /// `v_mov_b32_e32 v20, v7`: v7 is no input of the record below.
    const READ_V7: u32 = 0x7e28_0307;
    let record = InputRecord {
        entries: vec![InputEntry {
            register: 0,
            used: 0x7,
            first_vgpr: 4,
        }],
        vertex_id: false,
        instance_id: false,
    };
    let line = survey_inputs(&[CALL, READ_V7, ENDPGM], Wave::Wave64, Some(&record)).to_string();
    assert!(line.ends_with(" | behind call: FetchReads v7"), "{line}");
    // No call at dword 0, or no record: no scan.
    assert_eq!(
        survey_inputs(&[READ_V7, ENDPGM], Wave::Wave64, Some(&record)).behind_call,
        None
    );
    assert_eq!(survey(&[CALL, READ_V7, ENDPGM]).behind_call, None);
}
