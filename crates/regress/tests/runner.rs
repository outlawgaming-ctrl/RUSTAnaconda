//! The runner against the fake program: synthetic frames only, no game.

use anaconda_compare::capture::FrameResult;
use anaconda_regress::fake;
use anaconda_regress::job::Job;
use anaconda_regress::wait::{wait_or_stop, Ended};
use anaconda_regress::{find_tests, Outcome, Runner, TestCase};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const FAKE: &str = env!("CARGO_BIN_EXE_anaconda-regress-fake");
/// A made-up executable hash: the per-game folder name.
const SHA: &str = "00000000000000000000000000000000000000000000000000000000000000aa";
const TOL: &str = "[tolerance]\nchannel = 8\nmax_bad_fraction = 0.01\n";
/// Pixels in a fake frame.
const FAKE_PIXELS: f64 = (fake::WIDTH * fake::HEIGHT) as f64;
/// Images side by side in a comparison sheet: expected, actual, diff.
const SHEET_IMAGES: u32 = 3;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("anaconda-regress-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn games(root: &Path) -> PathBuf {
    root.join("games")
}

fn write_test(root: &Path, name: &str, toml: &str) -> TestCase {
    let dir = games(root).join(SHA).join("tests").join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("test.toml"), toml).unwrap();
    TestCase::from_dir(&dir).unwrap()
}

fn runner(root: &Path, bless: bool) -> Runner {
    Runner {
        program: FAKE.into(),
        program_args: vec![],
        work: root.join("work"),
        bless,
    }
}

fn results(root: &Path, name: &str) -> PathBuf {
    root.join("work/regress").join(SHA).join(name)
}

/// Each frame as (file name, passes).
fn frames(o: &Outcome) -> Vec<(String, bool)> {
    o.frames
        .iter()
        .map(|f| (f.name().to_string(), f.passes()))
        .collect()
}

#[test]
fn bless_then_pass_then_tolerance() {
    let root = scratch("bless");
    let t = write_test(&root, "title", &format!("frames = [3, 7]\n{TOL}"));

    // No expected frames yet.
    let o = runner(&root, false).run(&t);
    assert!(!o.passed());
    assert!(o.error.as_deref().unwrap().contains("--bless"), "{o:?}");

    let o = runner(&root, true).run(&t);
    assert!(o.passed(), "{o:?}");
    assert_eq!(o.blessed.len(), 2);
    let expected = results(&root, "title").join("expected");
    assert!(expected.join("frame-000007.png").is_file());
    // Expected frames are game output: never next to test.toml in git.
    assert!(!t.dir.join("expected").exists());

    let o = runner(&root, false).run(&t);
    assert!(o.passed(), "{o:?}");
    assert!(o.blessed.is_empty());
    let run = results(&root, "title").join("run");
    assert!(run.join("frame-000003.sheet.png").is_file());
    assert!(run.join("frame-000003.blink.png").is_file());

    // 20 of 2304 pixels (0.87%) off: inside a 1% limit, outside 0.1%.
    let noisy = |limit: &str| {
        fs::write(
            t.dir.join("test.toml"),
            format!("frames = [3, 7]\nargs = [\"--noise\", \"20\"]\n[tolerance]\nchannel = 8\nmax_bad_fraction = {limit}\n"),
        )
        .unwrap();
        runner(&root, false).run(&t)
    };
    assert!(noisy("0.01").passed());
    let o = noisy("0.001");
    assert_eq!(
        frames(&o),
        [
            ("frame-000003.png".to_string(), false),
            ("frame-000007.png".to_string(), false)
        ]
    );
    let FrameResult::Compared { bad_fraction, .. } = &o.frames[0] else {
        panic!("{o:?}");
    };
    assert!((bad_fraction - 20.0 / FAKE_PIXELS).abs() < 1e-9);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn wrong_frame_fails_with_pictures() {
    let root = scratch("broken");
    let t = write_test(&root, "menu", &format!("frames = [1]\n{TOL}"));
    assert!(runner(&root, true).run(&t).passed());
    fs::write(
        t.dir.join("test.toml"),
        format!("frames = [1]\nargs = [\"--broken\"]\n{TOL}"),
    )
    .unwrap();
    let o = runner(&root, false).run(&t);
    assert!(!o.passed());
    let FrameResult::Compared {
        pass: false,
        sheet: Some(sheet),
        ..
    } = &o.frames[0]
    else {
        panic!("{o:?}");
    };
    let sheet = anaconda_compare::load_png(sheet).unwrap();
    assert_eq!(
        (sheet.width, sheet.height),
        (
            SHEET_IMAGES * fake::WIDTH + (SHEET_IMAGES - 1) * anaconda_compare::GAP,
            fake::HEIGHT
        )
    );

    // --bless never replaces an expected frame that exists.
    let o = runner(&root, true).run(&t);
    assert!(!o.passed() && o.blessed.is_empty(), "{o:?}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn any_hatch_fails_the_test() {
    let root = scratch("hatch");
    let t = write_test(&root, "hatch", &format!("frames = [1]\n{TOL}"));
    assert!(runner(&root, true).run(&t).passed());
    fs::write(
        t.dir.join("test.toml"),
        format!("frames = [1]\nargs = [\"--hatch\"]\n{TOL}"),
    )
    .unwrap();
    let o = runner(&root, false).run(&t);
    // The frames match; only the hatch fails it.
    assert!(o.frames.iter().all(FrameResult::passes), "{o:?}");
    assert!(!o.passed());
    // Frames 0 and 1 were measured.
    assert_eq!(o.hatches, ["hatch.DrawDropped: 1 in 2 frames"]);
    assert!(anaconda_regress::report(&o).contains("escape hatch used: hatch.DrawDropped"));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_run_with_a_hatch_is_never_blessed() {
    let root = scratch("hatch-bless");
    let t = write_test(
        &root,
        "fresh",
        &format!("frames = [1]\nargs = [\"--hatch\"]\n{TOL}"),
    );
    let o = runner(&root, true).run(&t);
    assert!(!o.passed() && o.blessed.is_empty(), "{o:?}");
    assert!(
        o.error.as_deref().unwrap().contains("not blessing"),
        "{o:?}"
    );
    let expected = results(&root, "fresh").join("expected");
    let saved = fs::read_dir(&expected).map_or(0, Iterator::count);
    assert_eq!(saved, 0, "frames blessed from a run with a hatch");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_hatch_after_the_last_frame_still_fails() {
    let root = scratch("hatch-exit");
    let t = write_test(&root, "exit", &format!("frames = [1]\n{TOL}"));
    assert!(runner(&root, true).run(&t).passed());
    fs::write(
        t.dir.join("test.toml"),
        format!("frames = [1]\nargs = [\"--hatch-at-exit\"]\n{TOL}"),
    )
    .unwrap();
    let o = runner(&root, false).run(&t);
    assert!(o.frames.iter().all(FrameResult::passes), "{o:?}");
    assert_eq!(o.hatches, ["hatch.CopySkipped: 1 in 3 frames"]);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_summary_that_measured_no_frames_fails() {
    let root = scratch("unmeasured");
    let t = write_test(&root, "blind", &format!("frames = [1]\n{TOL}"));
    assert!(runner(&root, true).run(&t).passed());
    fs::write(
        t.dir.join("test.toml"),
        format!("frames = [1]\nargs = [\"--unmeasured\"]\n{TOL}"),
    )
    .unwrap();
    let o = runner(&root, false).run(&t);
    assert!(
        o.error.as_deref().unwrap().contains("covers 0 frames"),
        "{o:?}"
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn crash_hang_missing_frame_and_missing_summary_fail() {
    let root = scratch("bad");
    let crash = write_test(
        &root,
        "crash",
        &format!("frames = [1]\nargs = [\"--crash\"]\n{TOL}"),
    );
    let o = runner(&root, true).run(&crash);
    assert!(o.error.as_deref().unwrap().contains("exited"), "{o:?}");

    let hang = write_test(
        &root,
        "hang",
        &format!("frames = [1]\ntimeout_secs = 1\nargs = [\"--hang\"]\n{TOL}"),
    );
    let o = runner(&root, true).run(&hang);
    assert!(
        o.error.as_deref().unwrap().contains("still running"),
        "{o:?}"
    );

    let skip = write_test(
        &root,
        "skip",
        &format!("frames = [1, 2]\nargs = [\"--skip\", \"2\"]\n{TOL}"),
    );
    let o = runner(&root, true).run(&skip);
    assert!(!o.passed());
    assert_eq!(o.blessed.len(), 1);
    assert!(
        matches!(&o.frames[1], FrameResult::Missing { name, .. } if name == "frame-000002.png")
    );

    let quiet = write_test(
        &root,
        "quiet",
        &format!("frames = [1]\nargs = [\"--no-summary\"]\n{TOL}"),
    );
    let o = runner(&root, true).run(&quiet);
    assert!(
        o.error
            .as_deref()
            .unwrap()
            .contains("no measurement summary"),
        "{o:?}"
    );
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_frame_only_one_side_has_fails() {
    let root = scratch("extra");
    let t = write_test(&root, "extra", &format!("frames = [1, 2]\n{TOL}"));
    assert!(runner(&root, true).run(&t).passed());
    // The test now wants fewer frames, but an old expected one is left over.
    fs::write(t.dir.join("test.toml"), format!("frames = [1]\n{TOL}")).unwrap();
    let o = runner(&root, false).run(&t);
    assert_eq!(
        frames(&o),
        [
            ("frame-000001.png".to_string(), true),
            ("frame-000002.png".to_string(), false)
        ]
    );

    // A frame the program stops writing fails, even though an earlier run
    // left it in the run folder.
    fs::write(
        t.dir.join("test.toml"),
        format!("frames = [1]\nargs = [\"--skip\", \"1\"]\n{TOL}"),
    )
    .unwrap();
    fs::remove_file(results(&root, "extra").join("expected/frame-000002.png")).unwrap();
    let o = runner(&root, false).run(&t);
    assert_eq!(frames(&o), [("frame-000001.png".to_string(), false)]);
    fs::remove_dir_all(&root).unwrap();
}

/// Checks that process `pid` is gone, not even a zombie: reaped.
#[cfg(unix)]
fn assert_reaped(pid: u32) {
    let pid = libc::pid_t::try_from(pid).unwrap();
    // SAFETY: signal 0 only checks that the process exists.
    let r = unsafe { libc::kill(pid, 0) };
    let e = std::io::Error::last_os_error();
    assert!(
        r == -1 && e.raw_os_error() == Some(libc::ESRCH),
        "process {pid} is still there"
    );
}

/// No portable way to look a process up by id; the Unix check covers it.
#[cfg(not(unix))]
fn assert_reaped(_pid: u32) {}

#[test]
fn a_timed_out_program_is_stopped_and_reaped() {
    let mut cmd = Command::new(FAKE);
    cmd.arg("--hang")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd.spawn().unwrap();
    let pid = child.id();
    let job = Job::new().unwrap();
    job.add(&child).unwrap();
    let limit = Duration::from_millis(200);
    let start = Instant::now();
    assert_eq!(wait_or_stop(child, limit, job).unwrap(), Ended::TimedOut);
    assert!(start.elapsed() >= limit);
    assert_reaped(pid);
}

#[test]
fn a_quick_program_returns_its_status() {
    let child = Command::new(FAKE)
        .arg("--crash")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    let job = Job::new().unwrap();
    job.add(&child).unwrap();
    let ended = wait_or_stop(child, Duration::from_secs(30), job).unwrap();
    let Ended::Exited(status) = ended else {
        panic!("{ended:?}");
    };
    assert_eq!(status.code(), Some(i32::from(fake::CRASH_STATUS)));
    assert_reaped(pid);
}

#[test]
fn tests_must_sit_in_the_games_layout() {
    let root = scratch("layout");
    let stray = root.join("loose");
    fs::create_dir_all(&stray).unwrap();
    fs::write(stray.join("test.toml"), format!("frames = [1]\n{TOL}")).unwrap();
    assert!(find_tests(std::slice::from_ref(&root)).is_err());
    fs::remove_dir_all(&stray).unwrap();

    write_test(&root, "b", &format!("frames = [1]\n{TOL}"));
    write_test(&root, "a", &format!("frames = [1]\n{TOL}"));
    let found = find_tests(&[games(&root)]).unwrap();
    let names: Vec<_> = found.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
    // The same test given twice is one test.
    let twice = find_tests(&[games(&root), games(&root).join(SHA)]).unwrap();
    assert_eq!(twice.len(), 2);

    // Two checkouts with the same game and test name would share results.
    let other = root.join("other");
    let dir = other.join(SHA).join("tests").join("a");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("test.toml"), format!("frames = [1]\n{TOL}")).unwrap();
    let e = find_tests(&[games(&root), other]).unwrap_err();
    assert!(e.contains("two tests"), "{e}");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn command_line_finds_tests_and_sets_exit_code() {
    let root = scratch("cli");
    write_test(&root, "a", &format!("frames = [2]\n{TOL}"));
    write_test(&root, "b", &format!("frames = [200]\n{TOL}"));
    let run = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_anaconda-regress"))
            .env_remove("ANACONDA_REGRESS_PROGRAM")
            .arg("--program")
            .arg(FAKE)
            .arg("--work")
            .arg(root.join("work"))
            .args(extra)
            .arg(games(&root))
            .output()
            .unwrap()
    };
    let o = run(&["--bless"]);
    assert!(o.status.success(), "{o:?}");
    let o = run(&[]);
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{text}");
    assert!(
        text.contains(&format!("PASS {SHA}/a frame-000002.png"))
            && text.contains("2 of 2 tests passed"),
        "{text}"
    );

    // A changed frame makes the whole run fail.
    fs::copy(
        results(&root, "a").join("expected/frame-000002.png"),
        results(&root, "b").join("expected/frame-000200.png"),
    )
    .unwrap();
    let o = run(&[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stdout).contains(&format!("FAIL {SHA}/b frame-000200.png")));

    // No program anywhere is a usage error.
    let o = Command::new(env!("CARGO_BIN_EXE_anaconda-regress"))
        .env_remove("ANACONDA_REGRESS_PROGRAM")
        .arg("--work")
        .arg(root.join("work"))
        .arg(games(&root))
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    fs::remove_dir_all(&root).unwrap();
}
