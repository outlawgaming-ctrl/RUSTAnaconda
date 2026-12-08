//! `anaconda-host`: the host program.

use anaconda_compare::capture::{CaptureSpec, DIR_SWITCH, FRAMES_SWITCH};
use anaconda_host::log::Log;
use anaconda_host::synthetic::{self, Options};
use anaconda_host::title;
use anaconda_host::{log_dir, Run, BUILD};
use anaconda_measure::memory::{host_rss, rust_heap, Counting};
use anaconda_measure::{compare, utc_now, Slack, Summary};
use anaconda_native::Placement;
use anaconda_stub::Policy;
use anaconda_switch::{Switches, REGISTRY};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

/// Counts the bytes the Rust heap holds, so the measurement can tell Rust
/// heap growth from memory a driver or C library takes. Declared here, not
/// in a library: only the program decides its allocator, and a library
/// declaring one would clash with any other binary that links it.
#[global_allocator]
static ALLOC: Counting = Counting;

const BYTES_PER_KIB: u64 = 1 << 10;
const BYTES_PER_MIB: u64 = 1 << 20;

const USAGE: &str = "\
usage:
  anaconda-host --probe
      Prints every registered switch and the ones set away from default.
  anaconda-host --synthetic <frames> [--shift N] [--baseline summary.json]
      Runs the Phase 0 stand-in title (no game data). Captures frames named by
      ANACONDA_CAPTURE_FRAMES into ANACONDA_CAPTURE_DIR and writes the
      measurement summary to ANACONDA_MEASURE_OUT. With --baseline, exits 1
      when anything measured got worse than that saved summary.
  anaconda-host --title <executable>
      Loads the title's executable with the host functions served so far
      (every other import a loud stub, under ANACONDA_STUBS), runs its entry
      point and logs how the run ended, the stub report and the escape
      hatches counted. Exits 1 unless the title exited by itself. Title runs
      need Windows.";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(code) => code,
        Err(e) => {
            // The build id here too: a bad switch stops before the log
            // opens. Errors after it opens are in the log as well.
            eprintln!("anaconda-host (build {BUILD}): {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    let program = std::env::current_exe().unwrap_or_default();
    let log = Arc::new(Log::open(&log_dir(&switches, &program)));
    log.line(&format!("build {BUILD}, started {}", utc_now()));
    log.line(&switches.banner());
    let result = match args.first().map(String::as_str) {
        Some("--probe") => {
            probe();
            Ok(ExitCode::SUCCESS)
        }
        Some("--synthetic") => synthetic_run(switches, &log, &args[1..]),
        Some("--title") => title_run(switches, &log, &args[1..]),
        _ => Err("first argument must be --probe, --synthetic or --title".into()),
    };
    // Why a run stopped is what the kept log is read for.
    if let Err(e) = &result {
        log.line(&format!("stopped: {e}"));
    }
    result
}

fn probe() {
    println!("{} registered switches:", REGISTRY.len());
    for s in REGISTRY {
        println!("  {:<28} {:?}\n      {}", s.name, s.kind, s.doc);
    }
}

fn synthetic_run(switches: Switches, log: &Arc<Log>, args: &[String]) -> Result<ExitCode, String> {
    let mut options = Options {
        frames: 0,
        pattern_shift: 0,
        frame_interval: synthetic::FRAME_INTERVAL,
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

    let stub_log = Arc::clone(log);
    let mut run = Run::new(switches, Box::new(move |line| stub_log.line(line)))?;
    let result = synthetic::run(&mut run, options);
    // The report and summary are written even when a trapped stub stopped
    // the run: they say where it stopped.
    log.line(&run.stubs.report_text());
    for spread in run.measure.spreads() {
        log.line(&spread.to_string());
    }
    log.line(&memory_line());
    if let Some(path) = run.save_summary()? {
        log.line(&format!("[measure] summary written to {}", path.display()));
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
        "{} counter(s) worse than baseline {} (build {})",
        worse.len(),
        path.display(),
        if base.build.is_empty() {
            "not recorded"
        } else {
            &base.build
        }
    );
    Ok(if worse.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn title_run(switches: Switches, log: &Arc<Log>, args: &[String]) -> Result<ExitCode, String> {
    let [path] = args else {
        return Err("--title needs the executable's path".into());
    };
    let stubs_word = switches.choice("ANACONDA_STUBS");
    let policy = Policy::from_switch(stubs_word)
        .ok_or_else(|| format!("ANACONDA_STUBS={stubs_word} has no stub policy"))?;
    let stub_log = Arc::clone(log);
    let seconds = switches.count("ANACONDA_RUN_SECONDS");
    let limit_log = Arc::clone(log);
    let limit: Option<title::Limit> = (seconds > 0).then(|| {
        let on_limit: Box<dyn FnOnce(title::Ended) + Send> =
            Box::new(move |ended| report(&limit_log, &ended));
        (std::time::Duration::from_secs(seconds), on_limit)
    });
    let gpu = anaconda_d3d12::Options::from_switches(&switches)?;
    let capture = CaptureSpec::parse(switches.text(FRAMES_SWITCH), switches.text(DIR_SWITCH))?;
    if let Some(spec) = capture {
        // Only a resolved draw's target is read back: without one a
        // capture would save nothing.
        if gpu.draw_resolve.is_empty() {
            return Err(format!(
                "{FRAMES_SWITCH} in a title run needs ANACONDA_DRAW_RESOLVE: only a drawn target is captured"
            ));
        }
        anaconda_api::capture_frames(spec);
    }
    let ended = title::run(
        Path::new(path),
        policy,
        Placement::from_switches(&switches),
        Box::new(move |line| stub_log.line(line)),
        switches.text("ANACONDA_GAME_DIR").map(Path::new),
        gpu,
        limit,
    )?;
    report(log, &ended);
    Ok(if ended.outcome.starts_with("the title exited") {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// Writes a title run's end to the log, and its outcome to stdout.
fn report(log: &Log, ended: &title::Ended) {
    for text in [&ended.outcome, &ended.stubs, &ended.hatches] {
        log.line(text);
    }
    log.line(&memory_line());
    log.line(&ended.counters);
    println!("{}", ended.outcome);
}

/// The memory held at the end of the run, for the log.
fn memory_line() -> String {
    let rss = host_rss().map_or("?".into(), size_text);
    format!(
        "[measure] host {rss} resident, Rust heap {}",
        size_text(rust_heap() as u64)
    )
}

/// `bytes` in KiB below 1 MiB and in MiB to a tenth above, so a small heap
/// and small growth still show.
fn size_text(bytes: u64) -> String {
    if bytes < BYTES_PER_MIB {
        format!("{} KiB", bytes / BYTES_PER_KIB)
    } else {
        format!("{:.1} MiB", bytes as f64 / BYTES_PER_MIB as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_show_below_a_mib() {
        assert_eq!(size_text(0), "0 KiB");
        assert_eq!(size_text(BYTES_PER_MIB - 1), "1023 KiB");
        assert_eq!(size_text(BYTES_PER_MIB), "1.0 MiB");
        assert_eq!(size_text(BYTES_PER_MIB * 3 / 2), "1.5 MiB");
    }
}
