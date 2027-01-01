//! Calls and returns between code runs: the shader resources plan's
//! section 7 call list, hand-assembled as in `crate::tests`. These words are
//! kept out of that file on purpose: the shader corpus takes every program
//! there, and the lowering refuses calls and jumps until a callee can be
//! linked (plan PR 10b).

use super::*;
use crate::tests::{
    decoded, pair, program, refusal, set_pair, Line, ALL_LANES, ENDPGM, STEP_LIMIT,
};
use crate::LANES;

/// Where the first callee's code is.
const ENTRY: u64 = 0x0001_0000_0100;
/// Where the second callee's code is.
const ENTRY_INNER: u64 = 0x0001_0000_0200;
/// The SGPR pair the calls write their return address to.
pub(crate) const LINK_PAIR: usize = 30;
/// The SGPR pair that holds the first callee's entry.
const TARGET_PAIR: usize = 2;
/// The SGPR pair that holds the second callee's entry.
const INNER_PAIR: usize = 4;
/// The SGPR pair a callee that calls keeps its return address in.
const SAVED_PAIR: usize = 6;

pub(crate) const CALL: Line = ("s_swappc_b64 s[30:31], s[2:3]", &[0xbe9e2102]);
const CALL_INNER: Line = ("s_swappc_b64 s[30:31], s[4:5]", &[0xbe9e2104]);
const CALL_INTO_EXEC: Line = ("s_swappc_b64 exec, s[2:3]", &[0xbefe2102]);
const CALL_TO_NULL: Line = ("s_swappc_b64 null, s[2:3]", &[0xbefd2102]);
const CALL_OVER_TARGET: Line = ("s_swappc_b64 s[2:3], s[2:3]", &[0xbe822102]);
const CALL_LITERAL_SOURCE: Line = (
    "s_swappc_b64 s[30:31], 0x12345678",
    &[0xbe9e21ff, 0x12345678],
);
const CALL_PLACE_1: Line = ("s_call_b64 s[30:31], 1", &[0xbb1e0001]);
const CALL_PLACE_5: Line = ("s_call_b64 s[30:31], 5", &[0xbb1e0005]);
pub(crate) const RETURN: Line = ("s_setpc_b64 s[30:31]", &[0xbe80201e]);
const RETURN_TO_TARGET_PAIR: Line = ("s_setpc_b64 s[2:3]", &[0xbe802002]);
const SAVE_LINK: Line = ("s_mov_b64 s[6:7], s[30:31]", &[0xbe86041e]);
const RESTORE_LINK: Line = ("s_mov_b64 s[30:31], s[6:7]", &[0xbe9e0406]);
const ADD_TO_LINK: Line = ("s_add_u32 s30, s30, 4", &[0x801e841e]);
const SET_V1: Line = ("v_mov_b32_e32 v1, 7", &[0x7e020287]);
const SET_V2: Line = ("v_mov_b32_e32 v2, 9", &[0x7e040289]);
const BUMP_V1: Line = ("v_add_nc_u32_e32 v1, 1, v1", &[0x4a020281]);
const NOT_RUN: Line = ("s_bitreplicate_b64_b32 s[0:1], s2", &[0xbe803b02]);

/// A wave with every lane active and the callees' entries in s[2:3] and
/// s[4:5].
fn calling_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = ALL_LANES;
    set_pair(&mut wave, TARGET_PAIR, ENTRY);
    set_pair(&mut wave, INNER_PAIR, ENTRY_INNER);
    wave
}

/// Runs `main` with callees at `ENTRY` and `ENTRY_INNER`.
fn run_with(wave: &mut Wave64, main: &[Line], callees: [&[Line]; 2]) -> Result<u64, Error> {
    let main = program(main);
    let [outer, inner] = callees.map(program);
    let code = Code::new(
        &main,
        vec![
            Callee {
                entry: ENTRY,
                code: &outer,
            },
            Callee {
                entry: ENTRY_INNER,
                code: &inner,
            },
        ],
        None,
    )
    .unwrap();
    wave.run_code(&code, STEP_LIMIT)
}

/// Whether every lane holds `value` in VGPR `reg`.
fn every_lane(wave: &Wave64, reg: u8, value: u32) -> bool {
    (0..LANES).all(|lane| wave.vgpr(reg, lane) == value)
}

#[test]
fn a_callee_writes_a_vgpr_and_returns_after_the_call() {
    let mut wave = calling_wave();
    let ran = run_with(&mut wave, &[CALL, SET_V2, ENDPGM], [&[SET_V1, RETURN], &[]]);
    assert_eq!(ran, Ok(5));
    assert!(every_lane(&wave, 1, 7) && every_lane(&wave, 2, 9));
    // The return address is the token of the dword after the call.
    assert_eq!(pair(&wave, LINK_PAIR), link(0, 1));
}

#[test]
fn one_callee_returns_to_each_of_two_call_sites() {
    let mut wave = calling_wave();
    let ran = run_with(&mut wave, &[CALL, CALL, ENDPGM], [&[BUMP_V1, RETURN], &[]]);
    assert_eq!(ran, Ok(7));
    assert!(every_lane(&wave, 1, 2));
    assert_eq!(pair(&wave, LINK_PAIR), link(0, 2));
}

#[test]
fn a_callee_that_calls_saves_and_restores_its_link_pair() {
    let mut wave = calling_wave();
    let outer: &[Line] = &[SAVE_LINK, CALL_INNER, RESTORE_LINK, RETURN];
    let ran = run_with(
        &mut wave,
        &[CALL, SET_V2, ENDPGM],
        [outer, &[SET_V1, RETURN]],
    );
    assert_eq!(ran, Ok(9));
    assert!(every_lane(&wave, 1, 7) && every_lane(&wave, 2, 9));
    assert_eq!(pair(&wave, SAVED_PAIR), link(0, 1));
    assert_eq!(pair(&wave, LINK_PAIR), link(0, 1));
}

#[test]
fn a_call_reads_its_target_before_it_writes_the_same_pair() {
    let mut wave = calling_wave();
    let callee: &[Line] = &[SET_V1, RETURN_TO_TARGET_PAIR];
    let ran = run_with(
        &mut wave,
        &[CALL_OVER_TARGET, SET_V2, ENDPGM],
        [callee, &[]],
    );
    assert_eq!(ran, Ok(5));
    assert!(every_lane(&wave, 1, 7) && every_lane(&wave, 2, 9));
    assert_eq!(pair(&wave, TARGET_PAIR), link(0, 1));
}

#[test]
fn a_call_to_null_hands_over_no_return_address() {
    // The callee returns to the token the call would have written, which
    // the wave was never given.
    let mut wave = calling_wave();
    set_pair(&mut wave, LINK_PAIR, link(0, 1));
    let ran = run_with(&mut wave, &[CALL_TO_NULL, ENDPGM], [&[RETURN], &[]]);
    match ran {
        Err(Error::InRun { run: 1, error }) => assert!(matches!(
            *error,
            Error::Refused {
                offset: 0,
                refusal: CODE_NOT_GIVEN,
                ..
            }
        )),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_call_to_a_place_outside_its_run_writes_nothing() {
    let mut wave = calling_wave();
    let before = pair(&wave, LINK_PAIR);
    let ran = run_with(&mut wave, &[CALL_PLACE_5, ENDPGM], [&[], &[]]);
    assert_eq!(
        ran,
        Err(Error::BranchOutside {
            offset: 0,
            target: 6
        })
    );
    assert_eq!(pair(&wave, LINK_PAIR), before);
}

#[test]
fn a_call_to_a_place_in_its_run_returns_to_the_dword_after_it() {
    let mut wave = calling_wave();
    let ran = run_with(
        &mut wave,
        &[CALL_PLACE_1, ENDPGM, SET_V1, RETURN],
        [&[], &[]],
    );
    assert_eq!(ran, Ok(4));
    assert!(every_lane(&wave, 1, 7));
    assert_eq!(pair(&wave, LINK_PAIR), link(0, 1));
}

#[test]
fn a_call_to_a_missing_callee_is_refused_and_writes_nothing() {
    let mut wave = calling_wave();
    set_pair(&mut wave, TARGET_PAIR, ENTRY + 4);
    let before = pair(&wave, LINK_PAIR);
    let ran = run_with(&mut wave, &[CALL, ENDPGM], [&[ENDPGM], &[]]);
    assert_eq!(refusal(ran), CODE_NOT_GIVEN);
    assert_eq!(pair(&wave, LINK_PAIR), before);
    // A program of one run knows no entry at all.
    let mut alone = calling_wave();
    assert_eq!(
        refusal(alone.run(&program(&[CALL, ENDPGM]), STEP_LIMIT)),
        CODE_NOT_GIVEN
    );
}

#[test]
fn a_jump_to_an_address_no_entry_has_is_refused() {
    // A return address changed as a number, which the lowering refuses
    // statically as a link read.
    let mut wave = calling_wave();
    let callee: &[Line] = &[ADD_TO_LINK, RETURN];
    let ran = run_with(&mut wave, &[CALL, ENDPGM], [callee, &[]]);
    let stop = Error::InRun {
        run: 1,
        error: Box::new(Error::Refused {
            offset: 1,
            instruction: RETURN.0.to_string(),
            refusal: CODE_NOT_GIVEN,
        }),
    };
    assert_eq!(ran, Err(stop.clone()));
    assert_eq!(
        stop.to_string(),
        format!("code run 1: dword 1: s_setpc_b64 s[30:31]: {CODE_NOT_GIVEN}")
    );
    // The token of a call the wave has not made is no entry either.
    let mut wave = calling_wave();
    set_pair(&mut wave, LINK_PAIR, link(0, 1));
    let ran = wave.run(&program(&[RETURN, ENDPGM]), STEP_LIMIT);
    assert_eq!(refusal(ran), CODE_NOT_GIVEN);
}

#[test]
fn a_stop_in_a_callee_names_its_code_run() {
    let mut wave = calling_wave();
    let ran = run_with(&mut wave, &[CALL, ENDPGM], [&[NOT_RUN], &[]]);
    match ran {
        Err(Error::InRun { run: 1, error }) => {
            assert!(matches!(
                *error,
                Error::Refused {
                    offset: 0,
                    refusal: Refusal::Opcode,
                    ..
                }
            ));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_return_address_goes_only_to_sgprs_whatever_the_wave_holds() {
    assert_eq!(
        Wave64::refusal(&decoded(CALL_INTO_EXEC)),
        Some(LINK_DESTINATION)
    );
    assert_eq!(
        Wave64::refusal(&decoded(CALL_LITERAL_SOURCE)),
        Some(CALL_LITERAL)
    );
    for line in [CALL, CALL_TO_NULL, CALL_PLACE_1, RETURN] {
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn code_runs_are_refused_where_an_entry_is_ambiguous() {
    let words = program(&[ENDPGM]);
    let at = |entry| Callee {
        entry,
        code: &words,
    };
    let refused = |callees| Code::new(&words, callees, None).unwrap_err();
    assert_eq!(
        refused(vec![at(ENTRY), at(ENTRY)]),
        Error::Code("two callees at one entry")
    );
    assert_eq!(
        refused(vec![at(link(0, 0))]),
        Error::Code("a callee entry with the high bits of a link")
    );
    assert!(Code::new(&words, vec![at(ENTRY), at(ENTRY_INNER)], None).is_ok());
    // With the main run, one callee too many for a token's run number.
    let many = (0..MOST_RUNS as u64).map(|n| at(ENTRY + 4 * n)).collect();
    assert_eq!(
        refused(many),
        Error::Code("more code runs than a link token names")
    );
}

#[test]
fn a_link_token_names_its_run_and_dword() {
    assert_ne!(link(0, 1), link(1, 1));
    assert_ne!(link(0, 1), link(0, 2));
    assert_eq!(link(1, 1) >> TAG_SHIFT, LINK_TAG);
}
