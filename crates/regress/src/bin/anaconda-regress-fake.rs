//! Test double for `anaconda-regress`: follows the program contract with
//! synthetic frames only (no game). Used by the runner's own tests.
//!
//! Reads its switches and writes its summary through `anaconda_host::Run`,
//! as the host does, and counts frames from 0 up to the last one captured.
//! Options: `--noise N` changes N pixels a lot, `--broken` draws a wrong
//! square, `--hatch` counts one escape hatch in the first frame,
//! `--hatch-at-exit` counts one after the last frame closed, `--unmeasured`
//! closes no frame in the measurement, `--no-summary` writes no measurement
//! summary, `--crash` exits with `fake::CRASH_STATUS`, `--hang` never exits,
//! `--skip N` does not write frame N.

use anaconda_compare::Image;
use anaconda_host::Run;
use anaconda_measure::Hatch;
use anaconda_regress::fake::{CRASH_STATUS, HEIGHT, WIDTH};
use anaconda_switch::Switches;
use std::process::ExitCode;

/// Gradient steps per pixel, so neighbouring pixels differ.
const RED_STEP: u32 = 4;
const GREEN_STEP: u32 = 7;
const OPAQUE: u8 = 255;
const NOISE: [u8; 4] = [255, 255, 255, OPAQUE];
const WRONG: [u8; 4] = [255, 0, 255, OPAQUE];
/// The square `--broken` draws: x and y ranges.
const WRONG_X: std::ops::Range<u32> = 20..50;
const WRONG_Y: std::ops::Range<u32> = 10..30;

#[derive(Default)]
struct Options {
    noise: u32,
    broken: bool,
    hatch: bool,
    hatch_at_exit: bool,
    unmeasured: bool,
    summary: bool,
    skip: Option<u64>,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("anaconda-regress-fake: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut o = Options {
        summary: true,
        ..Options::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--noise" => o.noise = val()?.parse().map_err(|_| "--noise takes a count")?,
            "--skip" => o.skip = Some(val()?.parse().map_err(|_| "--skip takes a frame")?),
            "--broken" => o.broken = true,
            "--hatch" => o.hatch = true,
            "--hatch-at-exit" => o.hatch_at_exit = true,
            "--unmeasured" => o.unmeasured = true,
            "--no-summary" => o.summary = false,
            "--crash" => return Ok(ExitCode::from(CRASH_STATUS)),
            // Blocks for good without using the CPU; park can wake spuriously.
            "--hang" => loop {
                std::thread::park();
            },
            _ => return Err(format!("unknown option {a}")),
        }
    }
    let mut run = Run::new(
        Switches::from_env().map_err(|e| e.to_string())?,
        // The fake has no run log; first stub calls go to stderr.
        Box::new(|line| eprintln!("{line}")),
    )?;
    let spec = run.capture.clone().ok_or("no frames to capture")?;
    let last = spec.frames.last().copied().unwrap_or_default();
    if o.hatch {
        run.measure.hatch(Hatch::DrawDropped);
    }
    for n in 0..=last {
        if spec.wants(n) && o.skip != Some(n) {
            spec.save(n, &draw(n, &o))?;
        }
        if !o.unmeasured {
            run.measure.end_frame();
        }
    }
    if o.hatch_at_exit {
        run.measure.hatch(Hatch::CopySkipped);
    }
    if o.summary {
        run.save_summary()?.ok_or("no summary file named")?;
    }
    Ok(ExitCode::SUCCESS)
}

/// A gradient that differs per frame and is identical every run.
fn draw(frame: u64, o: &Options) -> Image {
    let mut img = Image::filled(WIDTH, HEIGHT, [0, 0, 0, OPAQUE]);
    // Truncating to a byte is the point: a repeating, stable pattern.
    let blue = frame as u8;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let px = [(x * RED_STEP) as u8, (y * GREEN_STEP) as u8, blue, OPAQUE];
            img.set_pixel(x, y, px);
        }
    }
    for i in 0..o.noise {
        img.set_pixel(i % WIDTH, i / WIDTH % HEIGHT, NOISE);
    }
    if o.broken {
        for y in WRONG_Y {
            for x in WRONG_X {
                img.set_pixel(x, y, WRONG);
            }
        }
    }
    img
}
