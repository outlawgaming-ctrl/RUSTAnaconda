//! `anaconda-host`: the host program.

use anaconda_host::synthetic::{self, Options};
use anaconda_host::Run;
use anaconda_measure::{compare, Slack, Summary};
use anaconda_switch::{Switches, REGISTRY};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  anaconda-host --probe
      Prints every registered switch and the ones set away from default.
  anaconda-host --synthetic <frames> [--shift N] [--baseline summary.json]
      Runs the Phase 0 stand-in title (no game data). Captures frames named by
      ANACONDA_CAPTURE_FRAMES into ANACONDA_CAPTURE_DIR and writes the
      measurement summary to ANACONDA_MEASURE_OUT. With --baseline, exits 1
      when anything measured got worse than that saved summary.";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("anaconda-host: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    eprint!("{}", switches.banner());
    match args.first().map(String::as_str) {
        Some("--probe") => {
            probe();
            Ok(ExitCode::SUCCESS)
        }
        Some("--synthetic") => synthetic_run(switches, &args[1..]),
        _ => Err("first argument must be --probe or --synthetic".into()),
    }
}

fn probe() {
    println!("{} registered switches:", REGISTRY.len());
    for s in REGISTRY {
        println!("  {:<28} {:?}\n      {}", s.name, s.kind, s.doc);
    }
}

fn synthetic_run(switches: Switches, args: &[String]) -> Result<ExitCode, String> {
    let mut options = Options {
        frames: 0,
        pattern_shift: 0,
    };
    let mut baseline = None;
    let mut it = args.iter();
    let frames = it.next().ok_or("--synthetic needs a frame count")?;
    options.frames = frames
        .parse()
        .map_err(|_| format!("{frames:?} is not a frame count"))?;
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--shift" => {
                options.pattern_shift = val()?.parse().map_err(|_| "--shift takes 0 to 255")?
            }
            "--baseline" => baseline = Some(PathBuf::from(val()?)),
            _ => return Err(format!("unknown option {a}")),
        }
    }

    let mut run = Run::new(switches)?;
    let result = synthetic::run(&mut run, options);
    // The report and summary are written even when a trapped stub stopped
    // the run: they say where it stopped.
    eprint!("{}", run.stubs.report_text());
    if let Some(path) = run.save_summary()? {
        eprintln!("[measure] summary written to {}", path.display());
    }
    result?;

    let Some(path) = baseline else {
        return Ok(ExitCode::SUCCESS);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = Summary::from_json(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let worse = compare(&base, &run.summary(), Slack::default());
    for w in &worse {
        println!("WORSE: {w}");
    }
    println!(
        "{} counter(s) worse than baseline {}",
        worse.len(),
        path.display()
    );
    Ok(if worse.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
