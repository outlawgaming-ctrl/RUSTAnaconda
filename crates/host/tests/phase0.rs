//! Phase 0 end to end, headless and with no game data: two runs of the
//! stand-in title capture frames, the frames of two "builds" are compared,
//! and a measurement baseline catches a change.

use anaconda_compare::capture::compare_dirs;
use anaconda_compare::Tolerance;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The host with a clean switch set, whatever the caller's shell holds, and
/// its run log in `work`: never beside the binary, where parallel tests
/// would race on one log and overwrite a developer's own.
fn host(work: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_anaconda-host"));
    for (k, _) in std::env::vars() {
        if k.starts_with("ANACONDA_") {
            c.env_remove(k);
        }
    }
    c.env("ANACONDA_WORK", work);
    c
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("anaconda-phase0-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn synthetic(work: &Path, capture: &Path, summary: &Path, extra: &[&str]) -> std::process::Output {
    host(work)
        .args(["--synthetic", "60"])
        .args(extra)
        .env("ANACONDA_CAPTURE_FRAMES", "10,59")
        .env("ANACONDA_CAPTURE_DIR", capture)
        .env("ANACONDA_MEASURE_OUT", summary)
        .output()
        .unwrap()
}

#[test]
fn capture_compare_and_baseline() {
    let root = temp_dir("run");
    let (a, b, c) = (root.join("a"), root.join("b"), root.join("c"));
    let base = root.join("base.json");

    let out = synthetic(&root.join("work-a"), &a, &base, &[]);
    assert!(out.status.success(), "{out:?}");
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(log.contains("unimplemented: StandInFrameBegin"), "{log}");
    assert!(a.join("frame-000010.png").exists());
    assert!(!a.join("frame-000011.png").exists());

    // The same build again matches the baseline and its frames.
    let again = root.join("again.json");
    let out = synthetic(
        &root.join("work-b"),
        &b,
        &again,
        &["--baseline", base.to_str().unwrap()],
    );
    assert!(out.status.success(), "{out:?}");

    // A "build" that draws differently fails the frame compare.
    let out = synthetic(
        &root.join("work-c"),
        &c,
        &root.join("c.json"),
        &["--shift", "40"],
    );
    assert!(out.status.success(), "{out:?}");

    let exact = Tolerance {
        channel: 0,
        max_bad_fraction: 0.0,
    };
    assert!(compare_dirs(&a, &b, &exact, None)
        .unwrap()
        .iter()
        .all(|r| r.passes()));
    let changed = compare_dirs(&a, &c, &exact, None).unwrap();
    assert_eq!(changed.len(), 2);
    assert!(changed.iter().all(|r| !r.passes()));

    let summary_text = std::fs::read_to_string(&base).unwrap();
    assert!(summary_text.contains("hatch.DrawDropped"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn probe_lists_switches_and_unknown_switch_fails() {
    let root = temp_dir("probe");
    let out = host(&root).arg("--probe").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("ANACONDA_GAME_DIR"));

    let out = host(&root)
        .arg("--probe")
        // Misspelled on purpose, and split so the census does not read it.
        .env(concat!("ANACONDA_", "GAME_DRI"), "x")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("not a registered switch"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn baseline_catches_a_worse_run() {
    let root = temp_dir("worse");
    let base = root.join("base.json");
    // A baseline with no hatches at all: the stand-in's dropped draws are new.
    std::fs::write(&base, r#"{"frames": 1, "stats": {}, "stubs": {}}"#).unwrap();
    let out = host(&root)
        .args(["--synthetic", "30", "--baseline", base.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("WORSE: hatch.DrawDropped"), "{stdout}");
    assert!(stdout.contains("StandInFrameBegin (new)"), "{stdout}");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_log_and_summary_carry_the_build_and_the_last_log_is_kept() {
    let root = temp_dir("log");
    let summary = root.join("summary.json");
    let run = |frames: &str| {
        let out = host(&root)
            .args(["--synthetic", frames])
            .env("ANACONDA_MEASURE_OUT", &summary)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    };
    run("3");
    run("90");
    let log = std::fs::read_to_string(root.join("anaconda-host.log")).unwrap();
    let prev = std::fs::read_to_string(root.join("anaconda-host.prev.log")).unwrap();
    assert!(prev.contains("  3  StandInFrameBegin"), "{prev}");
    assert!(log.contains("  90  StandInFrameBegin"), "{log}");
    assert!(log.contains("over 25.0 ms: 1"), "{log}");
    assert!(
        log.contains("resident, Rust heap ") && log.contains(" KiB"),
        "{log}"
    );

    let saved =
        anaconda_measure::Summary::from_json(&std::fs::read_to_string(&summary).unwrap()).unwrap();
    assert!(!saved.build.is_empty());
    let first = log.lines().next().unwrap();
    assert!(first.starts_with(&format!("[{} ", saved.build)), "{first}");
    assert!(
        first.contains(&format!("build {}, started 20", saved.build)),
        "{first}"
    );
    assert_eq!(saved.stats["pace.hitches"].total, 2.0);
    assert!(saved.stats["mem.rust_heap_bytes"].max > 0.0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_log_says_why_a_run_stopped() {
    let root = temp_dir("trap");
    let out = host(&root)
        .args(["--synthetic", "5"])
        .env("ANACONDA_STUBS", "trap")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let log = std::fs::read_to_string(root.join("anaconda-host.log")).unwrap();
    // The stub's first call and the error that stopped the run, both stamped.
    let first_call = log
        .lines()
        .find(|l| l.contains("[stub] unimplemented: StandInFrameBegin (first call"))
        .unwrap_or_else(|| panic!("no first-call line in\n{log}"));
    let stopped = log
        .lines()
        .find(|l| l.contains("stopped: unimplemented console call StandInFrameBegin"))
        .unwrap_or_else(|| panic!("no stop line in\n{log}"));
    assert!(stopped.contains("(ANACONDA_STUBS=trap)"), "{stopped}");
    let build = log.lines().next().unwrap().split(' ').next().unwrap();
    assert!(
        first_call.starts_with(build) && stopped.starts_with(build),
        "{log}"
    );
    // A bad --baseline is logged too.
    let out = host(&root)
        .args([
            "--synthetic",
            "1",
            "--baseline",
            root.join("none.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let log = std::fs::read_to_string(root.join("anaconda-host.log")).unwrap();
    assert!(
        log.contains("stopped: ") && log.contains("none.json"),
        "{log}"
    );
    std::fs::remove_dir_all(root).unwrap();
}
