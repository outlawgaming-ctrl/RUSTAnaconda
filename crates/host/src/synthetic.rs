//! A stand-in title for Phase 0: deterministic frames, stub calls, copies and
//! one escape hatch, so capture, compare and measurement are exercised end to
//! end with no game data. Deleted once real titles run (step 1).

use crate::Run;
use anaconda_compare::Image;
use anaconda_measure::{Category, Hatch};

/// Size of the drawn frame. Small: it exists to be compared, not looked at.
pub const FRAME_WIDTH: u32 = 64;
pub const FRAME_HEIGHT: u32 = 36;

/// Bytes of the fake per-frame constant upload.
const CONSTANT_BYTES: u64 = 64 * 1024;
/// Bytes of the fake texture upload made every [`TEXTURE_EVERY`] frames.
const TEXTURE_BYTES: u64 = 1024 * 1024;
const TEXTURE_EVERY: u64 = 10;
/// The stand-in drops one draw every this many frames, so a hatch shows in
/// the measurement and the baseline compare has something to catch.
const DROPPED_DRAW_EVERY: u64 = 30;
/// Title return address the stand-in reports for its stub calls.
const FAKE_CALLER: u64 = 0x1_4000_1000;

/// What the stand-in does each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub frames: u64,
    /// Shift of the drawn pattern, so two "builds" can differ on purpose.
    pub pattern_shift: u8,
}

/// Runs `options.frames` frames, saving captured ones. Stops at the first
/// trapped stub under `ANACONDA_STUBS=trap`.
pub fn run(run: &mut Run, options: Options) -> Result<(), String> {
    for n in 0..options.frames {
        frame(run, n, options.pattern_shift)?;
    }
    Ok(())
}

fn frame(run: &mut Run, n: u64, shift: u8) -> Result<(), String> {
    run.stubs
        .hit("StandInFrameBegin", FAKE_CALLER)
        .map_err(|e| e.to_string())?;
    if n % TEXTURE_EVERY == 0 {
        run.stubs
            .hit("StandInTextureLoad", FAKE_CALLER)
            .map_err(|e| e.to_string())?;
        run.measure.copy(Category::Texture, TEXTURE_BYTES, 0);
    }
    // The constants are rewritten every frame but only half of them change.
    run.measure
        .copy(Category::Constants, CONSTANT_BYTES, CONSTANT_BYTES / 2);
    run.measure.dirty(CONSTANT_BYTES / 2);
    if n % DROPPED_DRAW_EVERY == DROPPED_DRAW_EVERY - 1 {
        run.measure.hatch(Hatch::DrawDropped);
    }
    let image = draw(n, shift);
    if let Some(spec) = &run.capture {
        spec.save(n, &image)?;
    }
    run.measure.end_frame();
    Ok(())
}

/// A moving diagonal gradient: different every frame, identical every run.
pub fn draw(n: u64, shift: u8) -> Image {
    let mut img = Image::filled(FRAME_WIDTH, FRAME_HEIGHT, [0, 0, 0, 255]);
    for y in 0..FRAME_HEIGHT {
        for x in 0..FRAME_WIDTH {
            let v = (x + y + n as u32) as u8;
            img.set_pixel(x, y, [v.wrapping_mul(4), v.wrapping_add(shift), 128, 255]);
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::{Switches, REGISTRY};

    fn run_with(pairs: &[(&str, &str)]) -> Run {
        let vars = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string()));
        Run::new(Switches::from_vars(REGISTRY, vars).unwrap()).unwrap()
    }

    #[test]
    fn counts_stubs_copies_and_hatches() {
        let mut r = run_with(&[]);
        run(
            &mut r,
            Options {
                frames: 60,
                pattern_shift: 0,
            },
        )
        .unwrap();
        let s = r.summary();
        assert_eq!(s.frames, 60);
        assert_eq!(s.stubs["StandInFrameBegin"], 60);
        assert_eq!(s.stubs["StandInTextureLoad"], 6);
        assert_eq!(s.stats["hatch.DrawDropped"].total, 2.0);
        assert_eq!(s.stats["copied.Texture"].total, (6 * TEXTURE_BYTES) as f64);
    }

    #[test]
    fn trap_stops_at_the_first_stub() {
        let mut r = run_with(&[("ANACONDA_STUBS", "trap")]);
        let e = run(
            &mut r,
            Options {
                frames: 5,
                pattern_shift: 0,
            },
        )
        .unwrap_err();
        assert!(e.contains("StandInFrameBegin"), "{e}");
        assert_eq!(r.measure.frames().len(), 0);
    }

    #[test]
    fn frames_are_repeatable_and_shift_changes_them() {
        assert_eq!(draw(7, 0), draw(7, 0));
        assert_ne!(draw(7, 0), draw(8, 0));
        assert_ne!(draw(7, 0), draw(7, 40));
    }
}
