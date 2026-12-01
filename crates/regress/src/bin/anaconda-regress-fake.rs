//! Test double for `anaconda-regress`: follows the program contract with
//! synthetic frames only (no game). Used by the runner's own tests.
//!
//! Reads the capture and measurement switches like the host does. Extra
//! options: `--noise N` changes N pixels a lot, `--broken` draws a wrong
//! square, `--hatch` counts one escape hatch, `--no-summary` writes no
//! measurement summary, `--crash` exits with status 3, `--hang` never
//! exits, `--skip N` does not write frame N.

use anaconda_compare::capture::CaptureSpec;
use anaconda_compare::Image;
use anaconda_measure::{Hatch, Recorder};
use anaconda_switch::Switches;
use std::process::ExitCode;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 36;
/// Gradient steps per pixel, so neighbouring pixels differ.
const RED_STEP: u32 = 4;
const GREEN_STEP: u32 = 7;
const OPAQUE: u8 = 255;
const NOISE: [u8; 4] = [255, 255, 255, OPAQUE];
const WRONG: [u8; 4] = [255, 0, 255, OPAQUE];
/// The square `--broken` draws: x and y ranges.
const WRONG_X: std::ops::Range<u32> = 20..50;
const WRONG_Y: std::ops::Range<u32> = 10..30;
/// Exit status of `--crash`.
const CRASH_STATUS: u8 = 3;

#[derive(Default)]
struct Options {
    noise: u32,
    broken: bool,
    hatch: bool,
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
            "--press" => println!("input {}", val()?),
            "--noise" => o.noise = val()?.parse().map_err(|_| "--noise takes a count")?,
            "--skip" => o.skip = Some(val()?.parse().map_err(|_| "--skip takes a frame")?),
            "--broken" => o.broken = true,
            "--hatch" => o.hatch = true,
            "--no-summary" => o.summary = false,
            "--crash" => return Ok(ExitCode::from(CRASH_STATUS)),
            // Blocks for good without using the CPU; park can wake spuriously.
            "--hang" => loop {
                std::thread::park();
            },
            _ => println!("ignored {a}"),
        }
    }
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    let spec = CaptureSpec::parse(
        switches.text("ANACONDA_CAPTURE_FRAMES"),
        switches.text("ANACONDA_CAPTURE_DIR"),
    )?
    .ok_or("ANACONDA_CAPTURE_FRAMES is not set")?;
    let mut measure = Recorder::new();
    if o.hatch {
        measure.hatch(Hatch::DrawDropped);
    }
    for &n in &spec.frames {
        if o.skip != Some(n) {
            spec.save(n, &draw(n, &o))?;
        }
        measure.end_frame();
    }
    if o.summary {
        let out = switches
            .text("ANACONDA_MEASURE_OUT")
            .ok_or("ANACONDA_MEASURE_OUT is not set")?;
        std::fs::write(out, measure.summary().to_json()).map_err(|e| format!("{out}: {e}"))?;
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
