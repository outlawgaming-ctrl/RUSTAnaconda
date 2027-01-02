//! What a pixel's wave that stores writes to buffers: its covered pixels'
//! dwords (docs/shader-draw-form.md §12.4 step 138).

use super::*;
use crate::store::PIXEL_RETURN;

/// The lanes covered, of several quads: lane 5 of the second and two of the
/// last.
const COVERED: u64 = 1 << 5 | 0b1010 << 60;

/// `wave` as a pixel's that stores, with [`COVERED`] lanes.
fn pixels(wave: &Wave64) -> Wave64 {
    Wave64 {
        pixel_quads: true,
        writable: false,
        stores: true,
        exec: COVERED,
        ..wave.clone()
    }
}

/// A store of whole dwords, a typed one of four channels in a dword and an atomic
/// whose lanes meet at one dword, each with a writable wave for it.
fn writes() -> [(Line, Wave64); 3] {
    let typed = typed_store_wave(60, 0, [1, 2, 3, 4]);
    let mut apart = typed.clone();
    fill(&mut apart, 1, |lane| 4 * lane as u32);
    [
        (STORE_X4, store_data_wave(|lane| 16 * (lane as u32 % 8))),
        (STORE_FORMAT_XYZW, apart),
        (ATOMIC_ADD_NO_RETURN, store_data_wave(|_| 8)),
    ]
}

/// What this proves: each write of a pixel's wave leaves the memory as a
/// writable wave of the same active lanes does, and the same when each pixel,
/// or each quad, runs in a wave of its own, one after the other.
#[test]
fn a_pixels_buffer_writes_are_its_covered_lanes_own() {
    for (line, writable) in writes() {
        let whole = pixels(&writable);
        let mut compute = Wave64 {
            exec: COVERED,
            ..writable
        };
        run(&mut compute, &[line, ENDPGM]).unwrap();
        assert_ne!(compute.memory.dwords, memory_with([]), "{}", line.0);
        let mut pixel = whole.clone();
        run(&mut pixel, &[line, ENDPGM]).unwrap();
        assert!(pixel.memory == compute.memory, "{}", line.0);
        assert_eq!(pixel.lane_order_chosen, compute.lane_order_chosen);
        for count in [1, QUAD_LANES] {
            let mut memory = whole.memory.clone();
            for first in (0..LANES).step_by(count) {
                let mut part = match count {
                    1 => whole.alone(first),
                    _ => whole.quad(first / count),
                };
                part.memory = memory;
                // Under `s_wqm` and back, as a pixel's program goes.
                let back = [MOV_S4_EXEC, WQM_EXEC_EXEC, AND_EXEC_S4, line, ENDPGM];
                run(&mut part, &back).unwrap();
                memory = part.memory;
            }
            assert!(memory == compute.memory, "{}: {count} a wave", line.0);
        }
        let inst = decoded(line);
        assert_eq!(Wave64::storing_refusal(&inst, true), None, "{}", line.0);
        assert_eq!(Wave64::pixel_refusal(&inst), Some(READ_ONLY));
    }
}

/// What this proves: with a lane active that the draw does not cover a
/// pixel's buffer write is refused, whether the wave holds that lane or not,
/// and writes nothing; with no lane active it runs as nothing.
#[test]
fn a_pixels_buffer_write_with_an_uncovered_lane_active_is_refused() {
    for (line, writable) in writes() {
        let whole = pixels(&writable);
        for (wave, what) in [
            (whole.clone(), "whole"),
            (whole.quad(1), "its quad"),
            (whole.alone(5), "its lane"),
        ] {
            let mut after = wave.clone();
            let end = run(&mut after, &[WQM_EXEC_EXEC, line, ENDPGM]);
            assert_eq!(refusal(end), HELPER_STORE, "{what}: {}", line.0);
            assert!(after.memory == wave.memory, "{what}: {} wrote", line.0);
        }
        // A quad with no pixel covered, widened to nothing.
        let mut idle = whole.quad(0);
        run(&mut idle, &[WQM_EXEC_EXEC, line, ENDPGM]).unwrap();
        assert!(idle.memory == whole.memory);
    }
}

/// What this proves: an atomic that returns is refused by name in a pixel's
/// wave that stores, whatever EXEC holds, and writes nothing; and what is no
/// buffer write is refused, or run, as in each pixel's wave.
#[test]
fn a_pixel_that_stores_gets_no_atomics_value() {
    for exec in [COVERED, 0] {
        let mut wave = pixels(&store_data_wave(|lane| 16 * lane as u32));
        wave.exec = exec;
        let why = refusal(run(&mut wave, &[ATOMIC_ADD, ENDPGM]));
        assert_eq!(why, PIXEL_RETURN);
        assert_eq!(wave.memory.dwords, memory_with([]));
    }
    let storing = |line| Wave64::storing_refusal(&decoded(line), true);
    assert_eq!(storing(ATOMIC_ADD), Some(PIXEL_RETURN));
    for line in [BARRIER, MOV_V1_7, SWIZZLE_NO_FORM, IMAGE_STORE] {
        assert_eq!(storing(line), Wave64::pixel_refusal(&decoded(line)));
    }
    assert_eq!(storing(IMAGE_STORE), None);
}

const IMAGE_STORE: Line = (
    "image_store v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0201f08, 0x00020400],
);
