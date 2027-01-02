//! What a pixel's wave writes to its images: its covered pixels' texels.

use super::access::{placed, texels, STORE};
use super::integer::{counting, UMAX, UMAX_GLC};
use super::*;
use crate::launch::{packing_difference, HELPER_STORE};
use crate::store;
use crate::tests::{AND_EXEC_S4, BCNT1_S4, MOV_S4_EXEC, STORE_DWORD, WQM_EXEC_EXEC};
use crate::QUAD_LANES;

const ADD: Line = (
    "image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0441108, 0x00020400],
);
const MOV_V4_S0: Line = ("v_mov_b32_e32 v4, s0", &[0x7e080200]);
/// To itself: never ends in a wave of no active lane.
const IDLE_LOOPS: Line = ("s_cbranch_execz 65535", &[0xbf88_ffff]);
/// The lanes covered, of several quads: two of the first, one of the last.
const COVERED: u64 = 0b1010 | 1 << 62;

/// `wave` as a pixel's, whose memory is never writable, with [`COVERED`]
/// lanes.
fn pixels(mut wave: Wave64) -> Wave64 {
    (wave.pixel_quads, wave.writable, wave.exec) = (true, false, COVERED);
    wave
}

/// A lane's own place in the image, which holds no texel for the rest.
fn own(lane: usize) -> (u32, u32) {
    (lane as u32 % WIDTH, lane as u32 / WIDTH)
}

fn ran(wave: &Wave64, lines: &[Line]) -> (Wave64, Result<u64, crate::Error>) {
    let mut wave = wave.clone();
    let end = wave.run(&program(&[lines, &[ENDPGM]].concat()), STEP_LIMIT);
    (wave, end)
}

/// What this proves: a store and an atomic of a pixel's wave leave the image
/// as a compute wave of the same active lanes does, and the same when each
/// pixel, or each quad, runs in a wave of its own, one after the other.
#[test]
fn a_pixels_image_writes_are_its_covered_lanes_own() {
    for (line, wave) in [
        (STORE, placed(own)),
        (ADD, counting(own, |lane| lane as u32 + 1)),
        (ADD, counting(|_| (1, 1), |lane| lane as u32 + 1)),
    ] {
        let (compute, end) = ran(
            &Wave64 {
                exec: COVERED,
                ..wave.clone()
            },
            &[line],
        );
        end.unwrap();
        assert!(texels(&compute) != texels(&wave), "{}: wrote", line.0);
        let whole = pixels(wave);
        let (pixel, end) = ran(&whole, &[line]);
        end.unwrap();
        assert!(texels(&pixel) == texels(&compute), "{}", line.0);
        assert_eq!(pixel.lane_order_chosen, compute.lane_order_chosen);
        for count in [1, QUAD_LANES] {
            let mut images = whole.images.clone();
            for first in (0..LANES).step_by(count) {
                let mut part = match count {
                    1 => whole.alone(first),
                    _ => whole.quad(first / count),
                };
                part.images = images;
                // Under `s_wqm` and back, as a pixel's program goes.
                let (part, end) = ran(&part, &[MOV_S4_EXEC, WQM_EXEC_EXEC, AND_EXEC_S4, line]);
                end.unwrap();
                images = part.images;
            }
            assert!(images == compute.images, "{}: {count} a wave", line.0);
        }
    }
}

/// What this proves: the packing check compares what a pixel's wave leaves in
/// its images too. Each lane adds to a texel of its own: its own number, the
/// same alone and together, or the number of lanes active, which is not. A group
/// with no lane active is not run.
#[test]
fn a_program_that_writes_what_its_wave_counts_to_an_image_differs_alone() {
    let wave = pixels(counting(own, |lane| lane as u32 + 1));
    let counted = program(&[MOV_S4_EXEC, BCNT1_S4, MOV_V4_S0, ADD, ENDPGM]);
    for group in [1, QUAD_LANES] {
        let differs = |program: &[u32]| packing_difference(program, &wave, STEP_LIMIT, group);
        assert_eq!(
            differs(&program(&[IDLE_LOOPS, ADD, ENDPGM])),
            Ok(None),
            "{group}"
        );
        assert_eq!(differs(&counted), Ok(Some(1)), "{group}");
    }
}

/// What this proves: a program that the whole wave ends, and each group alone,
/// but that loops on what the groups before it wrote, differs from the first
/// such group on.
#[test]
fn a_program_that_stops_on_what_another_lane_wrote_differs_alone() {
    // Each v5 holds what this texel does.
    let wave = pixels(counting(|_| (2, 1), |_| 1));
    let program = program(&[
        (
            "image_load v6, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf000_1108, 0x0002_0600],
        ),
        ADD,
        ("v_cmpx_ne_u32_e32 v6, v5", &[0x7daa_0b06]),
        ("s_cbranch_execz 1", &[0xbf88_0001]),
        ("s_cbranch_execnz 65535", &[0xbf89_ffff]),
        ENDPGM,
    ]);
    // The whole wave loads it before any lane adds to it.
    for (group, want) in [(1, 3), (QUAD_LANES, 62)] {
        let differs = packing_difference(&program, &wave, STEP_LIMIT, group);
        assert_eq!(differs, Ok(Some(want)), "{group}");
    }
}

/// What this proves: with a lane active that the draw does not cover a
/// pixel's image write is refused, whether the wave holds that lane or not,
/// and writes nothing; with no lane active it runs as nothing.
#[test]
fn a_pixels_image_write_with_an_uncovered_lane_active_is_refused() {
    let whole = pixels(placed(own));
    for (wave, what) in [
        (whole.clone(), "whole"),
        (whole.quad(0), "its quad"),
        (whole.alone(1), "its lane"),
    ] {
        let (after, end) = ran(&wave, &[WQM_EXEC_EXEC, STORE]);
        assert_eq!(refusal(end), HELPER_STORE, "{what}");
        assert!(after.images == wave.images, "{what}: wrote");
    }
    // A quad with no pixel covered, widened to nothing.
    let (after, end) = ran(&whole.quad(5), &[WQM_EXEC_EXEC, STORE]);
    end.unwrap();
    assert!(after.images == whole.images);
    // A wave that is not a pixel's has no such lane.
    let compute = Wave64 {
        pixel_quads: false,
        writable: true,
        ..whole
    };
    ran(&compute, &[WQM_EXEC_EXEC, STORE]).1.unwrap();
}

/// What this proves: an atomic that returns is refused by name in a pixel's
/// wave, whatever EXEC holds, as is every write to a buffer, and
/// `pixel_refusal` says so of each and lets the other image writes run.
#[test]
fn a_pixel_gets_no_atomics_value_and_writes_no_buffer() {
    for exec in [COVERED, 0] {
        let mut wave = pixels(counting(own, |_| 1));
        wave.exec = exec;
        refused(wave.clone(), UMAX_GLC, store::PIXEL_RETURN, "returning");
        refused(wave, STORE_DWORD, store::READ_ONLY, "a buffer's");
    }
    for (line, want) in [
        (STORE, None),
        (ADD, None),
        (UMAX, None),
        (UMAX_GLC, Some(store::PIXEL_RETURN)),
        (STORE_DWORD, Some(store::READ_ONLY)),
        (SAMPLE, None),
    ] {
        let inst = decoded(line);
        assert_eq!(Wave64::pixel_refusal(&inst), want, "{}", line.0);
        // A compute wave's rule is another.
        assert_eq!(Wave64::writable_refusal(&inst), None, "{}", line.0);
    }
    // What no wave runs no pixel's does.
    let no_form: Line = (
        "image_store v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm glc",
        &[0xf0203f08, 0x00020400],
    );
    assert_eq!(Wave64::pixel_refusal(&decoded(no_form)), Some(FORM));
}
