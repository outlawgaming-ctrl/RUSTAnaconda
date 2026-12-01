//! `anaconda-compare`: diff and blink two frames from the command line.

use anaconda_compare::capture::{compare_dirs, FrameResult, DEFAULT_BLINK_MS, DIR_SWITCH};
use anaconda_compare::{diff, load_png, save_blink, save_png, side_by_side, Tolerance};
use std::path::PathBuf;
use std::process::ExitCode;

/// The usage text, with the defaults the code actually uses.
fn usage() -> String {
    let tol = Tolerance::default();
    format!(
        "\
usage:
  anaconda-compare diff <expected.png> <actual.png> [--out sheet.png] [--channel N] [--max-bad F]
      Prints how many pixels differ by more than N (default {channel}) in any of R, G, B.
      Exits 1 when more than fraction F (default {max_bad}) of pixels differ.
      --out writes expected | actual | diff side by side (bad pixels in red).
  anaconda-compare blink <a.png> <b.png> --out blink.png [--ms N]
      Writes an animated PNG flipping between a and b every N ms (default {DEFAULT_BLINK_MS}).
  anaconda-compare dirs <build-a captures> <build-b captures> [--channel N] [--max-bad F]
      Compares every frame-NNNNNN.png of two builds' capture folders
      ({DIR_SWITCH}). Exits 1 when any frame fails or is in one folder only.",
        channel = tol.channel,
        max_bad = tol.max_bad_fraction,
    )
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("anaconda-compare: {e}\n\n{}", usage());
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let mut files = Vec::new();
    let mut out = None;
    let mut tol = Tolerance::default();
    let mut ms = DEFAULT_BLINK_MS;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(val()?)),
            "--channel" => tol.channel = val()?.parse().map_err(|_| "--channel takes 0 to 255")?,
            "--max-bad" => {
                tol.max_bad_fraction = val()?
                    .parse()
                    .ok()
                    .filter(|f| (0.0..=1.0).contains(f))
                    .ok_or("--max-bad takes a fraction from 0 to 1")?
            }
            "--ms" => ms = val()?.parse().map_err(|_| "--ms takes a number")?,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let [a, b] = files.as_slice() else {
        return Err("need exactly two paths".into());
    };
    if args.first().map(String::as_str) == Some("dirs") {
        return compare_capture_dirs(a, b, &tol);
    }
    let (a_img, b_img) = (load_png(a)?, load_png(b)?);
    match args.first().map(String::as_str) {
        Some("diff") => {
            let d = diff(&a_img, &b_img, tol.channel)?;
            let pass = d.passes(&tol);
            println!(
                "{}: {} of {} pixels differ by more than {} ({:.4}%, limit {:.4}%), largest difference {}",
                if pass { "PASS" } else { "FAIL" },
                d.bad_pixels,
                d.total_pixels,
                tol.channel,
                d.bad_fraction() * 100.0,
                tol.max_bad_fraction * 100.0,
                d.max_channel_delta
            );
            if let Some(out) = out {
                save_png(&out, &side_by_side(&[&a_img, &b_img, &d.image]))?;
            }
            Ok(if pass {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Some("blink") => {
            save_blink(&out.ok_or("blink needs --out")?, &a_img, &b_img, ms)?;
            Ok(ExitCode::SUCCESS)
        }
        _ => Err("first argument must be diff, blink or dirs".into()),
    }
}

fn compare_capture_dirs(
    a: &std::path::Path,
    b: &std::path::Path,
    tol: &Tolerance,
) -> Result<ExitCode, String> {
    let results = compare_dirs(a, b, tol, None)?;
    if results.is_empty() {
        return Err("no frame-NNNNNN.png files in either folder".into());
    }
    for r in &results {
        match r {
            FrameResult::Compared {
                name,
                pass,
                bad_fraction,
                ..
            } => println!(
                "{}: {name} ({:.4}% of pixels differ)",
                if *pass { "PASS" } else { "FAIL" },
                bad_fraction * 100.0
            ),
            FrameResult::Missing { name, why } => println!("FAIL: {name} ({why})"),
        }
    }
    let failed = results.iter().filter(|r| !r.passes()).count();
    println!("{} of {} frames failed", failed, results.len());
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
