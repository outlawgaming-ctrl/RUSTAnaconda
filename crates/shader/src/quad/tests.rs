use super::*;
use crate::container::PIXEL_LAUNCH;
use crate::tests::{COMPARE, ENDPGM, NOP, OUT_OF_QUAD, RIGHT_OF_ROW, STEP_LIMIT, WQM};
use crate::{lower, lower_lane, lower_lane_with, lower_quad, LaneLaunch};
use anaconda_rdna::{decode_wave, Wave};

/// `v_mov_b32_dpp v1, v2 quad_perm:[1,1,3,3] row_mask:0xf bank_mask:0xf`.
const RIGHT_BY_DPP: [u32; 2] = [0x7e02_02fa, 0xff00_f502];
/// `v_sub_f32_dpp v3, v2, v2` of the same lanes: a derivative in one
/// instruction.
const SUBTRACT_BY_DPP: [u32; 2] = [0x0806_04fa, 0xff00_f502];
/// `buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 offen`.
const STORE: [u32; 2] = [0xe078_1000, 0x8000_0401];
/// `image_store v[4:7], v[2:3], s[4:11] dmask:0xf unorm`.
const STORE_IMAGE: [u32; 2] = [0xf020_1f08, 0x0001_0402];
/// `s_mov_b64 s[4:5], exec`.
const SAVE: u32 = 0xbe84_047e;
/// `s_mov_b64 exec, s[4:5]`.
const RESTORE: u32 = 0xbefe_0404;

/// Whether a pixel of `program` needs its quad.
fn needs(program: &[u32]) -> bool {
    let program = [program, &[ENDPGM]].concat();
    // No other form does: a vertex's, a quad's own, whole waves.
    for other in [
        lower_lane(&program, STEP_LIMIT),
        lower_quad(&program, STEP_LIMIT, PIXEL_LAUNCH),
        lower(&program, STEP_LIMIT),
    ] {
        assert!(!other.needs_quad(), "{program:x?}");
    }
    lower_lane_with(&program, STEP_LIMIT, PIXEL_LAUNCH).needs_quad()
}

#[test]
fn a_pixels_lane_needs_its_quad_for_a_move_in_it_that_runs() {
    assert!(needs(&RIGHT_OF_ROW) && needs(&RIGHT_BY_DPP) && needs(&SUBTRACT_BY_DPP));
    // The quad form stops at this too.
    assert!(!needs(&OUT_OF_QUAD));
}

#[test]
fn a_pixels_lane_needs_its_quad_for_a_mask_while_a_helper_may_be_active() {
    assert!(needs(&[WQM, COMPARE]));
    assert!(!needs(&[COMPARE]) && !needs(&[COMPARE, WQM]));
    // A store stops every wave, whatever it holds.
    assert!(!needs(&[WQM, STORE[0], STORE[1]]) && !needs(&[WQM]));
    // One to an image stops a lane with a helper active, and not its quad
    // with every pixel covered.
    let image = |before: &[u32]| needs(&[before, &STORE_IMAGE].concat());
    assert!(image(&[WQM]) && !image(&[]) && !image(&[SAVE, WQM, RESTORE]));
    // Put back before the compare from a copy made before the helpers.
    let put_back = |by: &[u32]| !needs(&[&[SAVE, WQM], by, &[COMPARE]].concat());
    assert!(put_back(&[RESTORE]) && !put_back(&[]));
    assert!(needs(&[WQM, SAVE, RESTORE, COMPARE]));
    // On one path of two: `s_cbranch_scc0` past the next dword, or three back.
    const PAST_NEXT: u32 = 0xbf84_0001;
    const THREE_BACK: u32 = 0xbf84_fffc;
    assert!(!put_back(&[PAST_NEXT, RESTORE]) && needs(&[PAST_NEXT, WQM, COMPARE]));
    assert!(put_back(&[PAST_NEXT, RESTORE, RESTORE]));
    assert!(needs(&[NOP, COMPARE, WQM, THREE_BACK]));
}

/// What this proves (§12.4 step 138): each way a pixel writes a buffer, in a
/// quad that stores, checks before it writes that no helper is active, and
/// writes for the pixel that runs the quad alone, to the one buffer; a lane
/// has no other to write for, and needs its quad while a helper may be active.
#[test]
fn a_quads_buffer_writes_are_for_the_pixel_that_runs_it() {
    // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen; and
    // buffer_atomic_add v4, v1, s[0:3], 0 offen.
    const TYPED: [u32; 2] = [0xe01c_1000, 0x8000_0401];
    const ADD: [u32; 2] = [0xe0c8_1000, 0x8000_0401];
    let storing = LaneLaunch {
        wide: true,
        stores: true,
        ..PIXEL_LAUNCH
    };
    let linkage = crate::Linkage {
        parameters: vec![0],
        handed_on: None,
    };
    let launch = crate::PixelLaunch {
        barycentrics: Some(0),
    };
    for (write, writes) in [
        (STORE, "stores_to.Store("),
        (TYPED, "stores_to.InterlockedOr("),
        (ADD, "stores_to.InterlockedAdd("),
    ] {
        let program = [&write[..], &[ENDPGM]].concat();
        let quad = lower_quad(&program, STEP_LIMIT, storing);
        let lane = lower_lane_with(&program, STEP_LIMIT, storing);
        assert!(!lane.needs_quad());
        let helped = [&[WQM], &program[..]].concat();
        assert!(lower_lane_with(&helped, STEP_LIMIT, storing).needs_quad());
        for (lowered, times) in [(quad, 1), (lane, 0)] {
            let entry = lowered.pixel(&linkage, &[], &launch).unwrap();
            assert!(entry.contains(writes), "{writes}\n{entry}");
            for text in [
                "if ((exec.x & ~covered) != 0u)",
                "exec.x &= own_lanes;",
                "own_lanes = 1u << own_lane;",
                "covered = ld(EXEC);",
            ] {
                assert_eq!(entry.matches(text).count(), times, "{text}\n{entry}");
            }
        }
    }
}

/// A wave of 32 lanes keeps EXEC in one dword, and its instructions are the
/// 32-bit ones.
#[test]
fn a_pixels_lane_of_waves_of_32_needs_its_quad_as_one_of_waves_of_64_does() {
    const WQM: u32 = 0xbefe_097e; // s_wqm_b32 exec_lo, exec_lo
    const SAVE: u32 = 0xbe84_037e; // s_mov_b32 s4, exec_lo
    const RESTORE: u32 = 0xbefe_0304; // s_mov_b32 exec_lo, s4
    let launch = LaneLaunch {
        wave: Wave::Wave32,
        ..PIXEL_LAUNCH
    };
    let needs = |program: &[u32]| {
        let program = [program, &[ENDPGM]].concat();
        lower_lane_with(&program, STEP_LIMIT, launch).needs_quad()
    };
    assert!(needs(&RIGHT_OF_ROW) && needs(&[WQM, COMPARE]) && !needs(&[COMPARE]));
    assert!(needs(&[SAVE, WQM, COMPARE]) && !needs(&[SAVE, WQM, RESTORE, COMPARE]));
}

/// What [`masks_after`] makes of the masks `before`, which are known to hold
/// no helper lane, when it is `word`, which reads `text`, that runs.
fn after(wave: Wave, word: u32, text: &str, before: &[Register]) -> Vec<Register> {
    let (inst, _) = decode_wave(&[word], 0, wave).unwrap();
    assert_eq!(inst.to_string(), text);
    let mut masks = masks_after(before, &inst);
    masks.sort_by_key(|mask| format!("{mask:?}"));
    masks
}

#[test]
fn a_mask_of_32_lanes_is_one_sgpr() {
    let [exec, s4, s5] = [Register::ExecLo, Register::Sgpr(4), Register::Sgpr(5)];
    for (word, text, before, want) in [
        (
            0xbe84_037e,
            "s_mov_b32 s4, exec_lo",
            &[exec][..],
            &[exec, s4][..],
        ),
        (0xbefe_0304, "s_mov_b32 exec_lo, s4", &[s4], &[exec, s4]),
        (
            0xbefe_097e,
            "s_wqm_b32 exec_lo, exec_lo",
            &[exec, s4],
            &[s4],
        ),
        (
            0x877e_047e,
            "s_and_b32 exec_lo, exec_lo, s4",
            &[s4],
            &[exec, s4],
        ),
        (
            0xbe85_3c6a,
            "s_and_saveexec_b32 s5, vcc_lo",
            &[exec],
            &[exec, s5],
        ),
        // The dword after it is another mask's.
        (0xbe85_0380, "s_mov_b32 s5, 0", &[exec, s4, s5], &[exec, s4]),
        (0xbe84_0380, "s_mov_b32 s4, 0", &[exec, s4], &[exec]),
        // Both dwords of a pair, of no lanes a mask is kept in.
        (
            0xbe84_0406,
            "s_mov_b64 s[4:5], s[6:7]",
            &[exec, s4, Register::Sgpr(6)],
            &[exec, Register::Sgpr(6)],
        ),
    ] {
        let got = after(Wave::Wave32, word, text, before);
        assert_eq!(got, want, "{text} after {before:?}");
    }
}

#[test]
fn a_mask_is_known_to_hold_no_helper_by_what_makes_it() {
    let [exec, s4, s6] = [Register::ExecLo, Register::Sgpr(4), Register::Sgpr(6)];
    for (word, text, before, want) in [
        (SAVE, "s_mov_b64 s[4:5], exec", &[exec][..], &[exec, s4][..]),
        (SAVE, "s_mov_b64 s[4:5], exec", &[s4], &[]),
        (RESTORE, "s_mov_b64 exec, s[4:5]", &[s4], &[exec, s4]),
        (RESTORE, "s_mov_b64 exec, s[4:5]", &[exec], &[]),
        (WQM, "s_wqm_b64 exec, exec", &[exec, s4], &[s4]),
        (0xbefe_0482, "s_mov_b64 exec, 2", &[exec, s4], &[s4]),
        (0xbefe_0304, "s_mov_b32 exec_lo, s4", &[exec, s4], &[s4]),
        // Of either.
        (
            0x87fe_047e,
            "s_and_b64 exec, exec, s[4:5]",
            &[s4],
            &[exec, s4],
        ),
        (
            0x87fe_047e,
            "s_and_b64 exec, exec, s[4:5]",
            &[exec],
            &[exec],
        ),
        (0x87fe_047e, "s_and_b64 exec, exec, s[4:5]", &[], &[]),
        // Of the first alone.
        (
            0x8afe_047e,
            "s_andn2_b64 exec, exec, s[4:5]",
            &[exec],
            &[exec],
        ),
        (0x8afe_047e, "s_andn2_b64 exec, exec, s[4:5]", &[s4], &[s4]),
        // Of both.
        (
            0x88fe_047e,
            "s_or_b64 exec, exec, s[4:5]",
            &[exec, s4],
            &[exec, s4],
        ),
        (0x88fe_047e, "s_or_b64 exec, exec, s[4:5]", &[s4], &[s4]),
        (
            0x89fe_047e,
            "s_xor_b64 exec, exec, s[4:5]",
            &[exec, s4],
            &[exec, s4],
        ),
        (0x89fe_047e, "s_xor_b64 exec, exec, s[4:5]", &[exec], &[]),
        // EXEC from before is kept, whatever the new one.
        (
            0xbe86_246a,
            "s_and_saveexec_b64 s[6:7], vcc",
            &[exec],
            &[exec, s6],
        ),
        (0xbe86_246a, "s_and_saveexec_b64 s[6:7], vcc", &[s6], &[]),
        (
            0xbe86_2504,
            "s_or_saveexec_b64 s[6:7], s[4:5]",
            &[exec, s4],
            &[exec, s4, s6],
        ),
        (
            0xbe86_2504,
            "s_or_saveexec_b64 s[6:7], s[4:5]",
            &[exec],
            &[s6],
        ),
        (
            0xbe86_2404,
            "s_and_saveexec_b64 s[6:7], s[4:5]",
            &[s4],
            &[exec, s4],
        ),
        // The new one is.
        (
            0xbe86_3a04,
            "s_andn2_wrexec_b64 s[6:7], s[4:5]",
            &[s4],
            &[exec, s4, s6],
        ),
        (0x7da2_0083, "v_cmpx_lt_u32_e32 3, v0", &[exec], &[exec]),
        (0x7da2_0083, "v_cmpx_lt_u32_e32 3, v0", &[s4], &[s4]),
        // A dword written of a pair, or of none.
        (0xbe84_0380, "s_mov_b32 s4, 0", &[exec, s4], &[exec]),
        (0xbe85_0380, "s_mov_b32 s5, 0", &[exec, s4], &[exec]),
        (0xbe83_0380, "s_mov_b32 s3, 0", &[exec, s4], &[exec, s4]),
    ] {
        let got = after(Wave::Wave64, word, text, before);
        assert_eq!(got, want, "{text} after {before:?}");
    }
}
