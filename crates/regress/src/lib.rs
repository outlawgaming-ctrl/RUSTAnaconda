//! `anaconda-regress`: game-level regression tests.
//!
//! Ported from the owner's own `xenon-regress` (RustXenon, MIT); see
//! CREDITS.md.
//!
//! A test is a folder `games/<sha256>/tests/<name>/` holding `test.toml` (the
//! definition, safe for git). Its expected frames are game output, so they
//! live only in the local work folder, at
//! `<work>/regress/<sha256>/<name>/expected/`. The runner starts a program
//! headless, lets it capture the listed frames, compares each with the
//! expected frame within the test's tolerance (`anaconda_compare::capture::
//! compare_dirs`),
//! and fails the test when the run counted any escape hatch.
//!
//! # Program contract
//!
//! The runner starts
//!
//! ```text
//! <program> <args after --> <test args>
//! ```
//!
//! with `ANACONDA_CAPTURE_FRAMES`, `ANACONDA_CAPTURE_DIR` and
//! `ANACONDA_MEASURE_OUT` set, the switches `anaconda_host::Run` reads. It
//! expects the program to save every listed frame (`CaptureSpec`), write a
//! measurement summary that covers at least every frame up to the last one
//! listed, and exit with status 0. Anything else fails the test. Its output
//! goes to `<work>/regress/<sha256>/<name>/run/program.log`.
//!
//! Not yet here: scripted input (port plan, ported later), and the noise
//! band (repeated runs reporting the run-to-run spread of the timing
//! statistics), which waits for timing worth banding: the per-thread
//! profiler (port plan A3) and GPU timestamps from the D3D12 presenter (C8).
//!
//! Pure logic and child processes only: no window, sound or GPU here.

pub mod fake;
pub mod job;
pub mod wait;

use anaconda_compare::capture::{compare_dirs, frame_file_name, CaptureSpec, FrameResult};
use anaconda_compare::Tolerance;
use anaconda_measure::{Summary, OUT_SWITCH};
use serde::Deserialize;
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;
use wait::{wait_or_stop, Ended};

/// File that marks a folder as a test.
pub const TEST_FILE: &str = "test.toml";
/// The folder under `games/<sha256>/` that holds a game's tests.
pub const TESTS_FOLDER: &str = "tests";
/// Length of a SHA-256 in lowercase hex: the name of a game's folder.
const SHA256_HEX_LEN: usize = 64;
/// Time limit of a test that names none. Generous: a cold start of a title
/// with no shader cache can take minutes.
const DEFAULT_TIMEOUT_SECS: u64 = 300;
/// Prefix of the measurement counters that count escape hatches.
const HATCH_PREFIX: &str = "hatch.";

/// `test.toml`. Unknown keys are refused so nothing else creeps in.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TestDef {
    /// Frame numbers to capture and compare, counted as the host counts them
    /// for `ANACONDA_CAPTURE_FRAMES`.
    pub frames: BTreeSet<u64>,
    /// Extra program arguments for this test.
    #[serde(default)]
    pub args: Vec<String>,
    /// The run fails, and the program is stopped, if it has not exited by then.
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
    /// Required: multi-thread runs are not exactly repeatable.
    pub tolerance: TolDef,
}

fn default_timeout() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

/// The `[tolerance]` table of `test.toml`.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TolDef {
    /// Per-channel difference (0 to 255) a pixel may have and still match.
    pub channel: u8,
    /// Fraction (0 to 1) of pixels allowed to exceed `channel`.
    pub max_bad_fraction: f64,
}

impl From<TolDef> for Tolerance {
    fn from(t: TolDef) -> Self {
        Tolerance {
            channel: t.channel,
            max_bad_fraction: t.max_bad_fraction,
        }
    }
}

impl TestDef {
    /// Parses and checks a `test.toml`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let def: TestDef = toml::from_str(text).map_err(|e| e.to_string())?;
        if def.frames.is_empty() {
            return Err("frames must list at least one frame".into());
        }
        if def.timeout_secs == 0 {
            return Err("timeout_secs must be at least 1".into());
        }
        if !(0.0..=1.0).contains(&def.tolerance.max_bad_fraction) {
            return Err("tolerance.max_bad_fraction must be between 0 and 1".into());
        }
        Ok(def)
    }

    /// Reads `test.toml` from a test folder.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let p = dir.join(TEST_FILE);
        let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", p.display()))
    }
}

/// One test folder and its id.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TestCase {
    /// `games/<sha256>/tests/<name>`.
    pub dir: PathBuf,
    /// The game folder's name: the SHA-256 of its executable.
    pub game: String,
    pub name: String,
}

impl TestCase {
    /// Checks that `dir` sits at `<sha256>/tests/<name>`.
    pub fn from_dir(dir: &Path) -> Result<TestCase, String> {
        let file_name = |p: Option<&Path>| {
            p.and_then(Path::file_name)
                .and_then(|n| n.to_str())
                .map(str::to_string)
        };
        let bad = || {
            format!(
                "{}: a test folder must be games/<sha256>/{TESTS_FOLDER}/<name>",
                dir.display()
            )
        };
        let name = file_name(Some(dir)).ok_or_else(bad)?;
        let tests = dir.parent();
        if file_name(tests).as_deref() != Some(TESTS_FOLDER) {
            return Err(bad());
        }
        let game = file_name(tests.and_then(Path::parent)).ok_or_else(bad)?;
        let is_sha = game.len() == SHA256_HEX_LEN
            && game
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !is_sha {
            return Err(bad());
        }
        Ok(TestCase {
            dir: dir.to_path_buf(),
            game,
            name,
        })
    }

    /// `<sha256>/<name>`: unique across games, and the results folder.
    pub fn id(&self) -> String {
        format!("{}/{}", self.game, self.name)
    }
}

/// Test folders at or below each path, sorted. Fails on a folder outside
/// the `games/<sha256>/tests/<name>` layout, or two tests with the same id
/// (their results would overwrite each other).
pub fn find_tests(paths: &[PathBuf]) -> Result<Vec<TestCase>, String> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        if dir.join(TEST_FILE).is_file() {
            out.push(dir.to_path_buf());
            return Ok(());
        }
        let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let is_dir = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", entry.path().display()))?
                .is_dir();
            if is_dir {
                walk(&entry.path(), out)?;
            }
        }
        Ok(())
    }
    let mut dirs = Vec::new();
    for p in paths {
        walk(p, &mut dirs)?;
    }
    dirs.sort();
    dirs.dedup();
    let cases = dirs
        .iter()
        .map(|d| TestCase::from_dir(d))
        .collect::<Result<Vec<_>, _>>()?;
    let mut ids = HashSet::new();
    for c in &cases {
        if !ids.insert(c.id()) {
            return Err(format!(
                "two tests are named {}; results would overwrite each other",
                c.id()
            ));
        }
    }
    Ok(cases)
}

/// How one test came out.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub id: String,
    /// Set when the run itself failed (bad definition, crash, timeout, no
    /// summary, no expected frames).
    pub error: Option<String>,
    /// Hatch counters that were not zero, as `hatch.<Name>: <total>`.
    pub hatches: Vec<String>,
    /// One result per frame, expected (`a`) against actual (`b`).
    pub frames: Vec<FrameResult>,
    /// Frame files saved as expected in this run (`--bless`).
    pub blessed: BTreeSet<String>,
}

impl Outcome {
    /// No run error, no hatch, every frame within tolerance.
    pub fn passed(&self) -> bool {
        self.error.is_none() && self.hatches.is_empty() && self.frames.iter().all(|f| f.passes())
    }
}

/// What to run and where to put results.
pub struct Runner {
    pub program: PathBuf,
    /// Arguments passed before each test's own (game folder and the like).
    pub program_args: Vec<String>,
    /// The local work folder (`ANACONDA_WORK`): expected frames and results
    /// go under `<work>/regress/<sha256>/<name>/`.
    pub work: PathBuf,
    /// Save the actual frame as expected where none exists yet.
    pub bless: bool,
}

/// Where one test's files go in the work folder.
struct Paths {
    expected: PathBuf,
    /// Cleared at the start of every run.
    run: PathBuf,
    actual: PathBuf,
    log: PathBuf,
    summary: PathBuf,
}

impl Paths {
    fn new(work: &Path, case: &TestCase) -> Paths {
        let base = work.join("regress").join(&case.game).join(&case.name);
        let run = base.join("run");
        Paths {
            expected: base.join("expected"),
            actual: run.join("actual"),
            log: run.join("program.log"),
            summary: run.join("measure.json"),
            run,
        }
    }
}

impl Runner {
    /// Runs one test. Never panics on a bad test; every problem lands in the
    /// [`Outcome`].
    pub fn run(&self, case: &TestCase) -> Outcome {
        let mut outcome = Outcome {
            id: case.id(),
            error: None,
            hatches: Vec::new(),
            frames: Vec::new(),
            blessed: BTreeSet::new(),
        };
        if let Err(e) = self.run_inner(case, &mut outcome) {
            outcome.error = Some(e);
        }
        outcome
    }

    fn run_inner(&self, case: &TestCase, outcome: &mut Outcome) -> Result<(), String> {
        let def = TestDef::load(&case.dir)?;
        let paths = Paths::new(&self.work, case);
        // The run folder is ours; start each run clean so old frames never pass.
        if paths.run.exists() {
            fs::remove_dir_all(&paths.run).map_err(|e| format!("{}: {e}", paths.run.display()))?;
        }
        fs::create_dir_all(&paths.actual)
            .map_err(|e| format!("{}: {e}", paths.actual.display()))?;

        let capture = CaptureSpec {
            frames: def.frames.clone(),
            dir: paths.actual.clone(),
        };
        self.run_program(&def, &capture, &paths)?;
        let summary = read_summary(&paths.summary)?;
        check_measured(&summary, &def.frames)?;
        outcome.hatches = nonzero_hatches(&summary);

        let wanted: BTreeSet<String> = def.frames.iter().map(|&n| frame_file_name(n)).collect();
        if self.bless && !outcome.hatches.is_empty() {
            // Its frames may be approximated; as the baseline they would
            // make later hatch-free runs fail, or hide a wrong frame.
            return Err("not blessing: the run counted escape hatches".into());
        }
        if self.bless {
            outcome.blessed = bless(&wanted, &paths.actual, &paths.expected)?;
        } else if !paths.expected.is_dir() {
            return Err(format!(
                "no expected frames in {}; run with --bless to accept the actual ones",
                paths.expected.display()
            ));
        }
        let tol = Tolerance::from(def.tolerance);
        outcome.frames = compare_dirs(&paths.expected, &paths.actual, &tol, Some(&paths.run))?;
        // A wanted frame that neither folder holds would not show up at all.
        let seen: BTreeSet<&str> = outcome.frames.iter().map(FrameResult::name).collect();
        let lost: Vec<String> = wanted
            .iter()
            .filter(|n| !seen.contains(n.as_str()))
            .cloned()
            .collect();
        for name in lost {
            outcome.frames.push(FrameResult::Missing {
                name,
                why: "neither captured nor expected".into(),
            });
        }
        outcome.frames.sort_by(|x, y| x.name().cmp(y.name()));
        Ok(())
    }

    fn run_program(
        &self,
        def: &TestDef,
        capture: &CaptureSpec,
        paths: &Paths,
    ) -> Result<(), String> {
        let log = &paths.log;
        let log_file = fs::File::create(log).map_err(|e| format!("{}: {e}", log.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("{}: {e}", log.display()))?;
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.program_args).args(&def.args);
        cmd.envs(capture.switch_values())
            .env(OUT_SWITCH, &paths.summary)
            .stdin(Stdio::null())
            .stdout(log_file)
            .stderr(log_err);
        let job = job::Job::new().map_err(|e| format!("cannot make a job object: {e}"))?;
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", self.program.display()))?;
        if let Err(e) = job.add(&child) {
            // Outside the job it could outlive a timeout; do not run it at all.
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("cannot put the program in a job object: {e}"));
        }
        let limit = Duration::from_secs(def.timeout_secs);
        match wait_or_stop(child, limit, job)
            .map_err(|e| format!("waiting for the program: {e}"))?
        {
            Ended::Exited(status) if status.success() => Ok(()),
            Ended::Exited(status) => Err(format!(
                "program exited with {status}; see {}",
                log.display()
            )),
            Ended::TimedOut => Err(format!(
                "program still running after {} s; stopped it; see {}",
                def.timeout_secs,
                log.display()
            )),
        }
    }
}

/// Copies each wanted frame that has no expected copy yet from `actual` to
/// `expected`. Returns the names copied.
fn bless(
    wanted: &BTreeSet<String>,
    actual: &Path,
    expected: &Path,
) -> Result<BTreeSet<String>, String> {
    fs::create_dir_all(expected).map_err(|e| format!("{}: {e}", expected.display()))?;
    let mut blessed = BTreeSet::new();
    for name in wanted {
        let (from, to) = (actual.join(name), expected.join(name));
        if to.exists() || !from.is_file() {
            continue;
        }
        fs::copy(&from, &to).map_err(|e| format!("cannot save {}: {e}", to.display()))?;
        blessed.insert(name.clone());
    }
    Ok(blessed)
}

/// Reads the summary the program wrote to `ANACONDA_MEASURE_OUT`.
fn read_summary(path: &Path) -> Result<Summary, String> {
    let text = fs::read_to_string(path).map_err(|e| {
        format!(
            "program wrote no measurement summary to {}: {e}",
            path.display()
        )
    })?;
    Summary::from_json(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Fails when the summary covers fewer frames than the run captured: the
/// hatch count would then say nothing about the frames it left out.
fn check_measured(summary: &Summary, frames: &BTreeSet<u64>) -> Result<(), String> {
    let Some(&last) = frames.last() else {
        return Ok(());
    };
    if summary.frames > last {
        return Ok(());
    }
    Err(format!(
        "the measurement summary covers {} frames, but frame {last} was captured; \
         its hatch count would miss frames",
        summary.frames
    ))
}

/// Every `hatch.*` counter with any non-zero statistic. A regression run
/// passes only with none: a skipped, forced or approximated piece of work
/// can hide a wrong frame (coding rule 21).
pub fn nonzero_hatches(summary: &Summary) -> Vec<String> {
    summary
        .stats
        .iter()
        .filter(|(name, _)| name.starts_with(HATCH_PREFIX))
        .filter(|(_, s)| [s.mean, s.p95, s.max, s.total].iter().any(|&v| v != 0.0))
        .map(|(name, s)| format!("{name}: {} in {} frames", s.total, summary.frames))
        .collect()
}

/// The lines printed for one test.
pub fn report(o: &Outcome) -> String {
    let mut s = String::new();
    if let Some(e) = &o.error {
        s += &format!("FAIL {}: {e}\n", o.id);
    }
    for h in &o.hatches {
        s += &format!("FAIL {}: escape hatch used: {h}\n", o.id);
    }
    for f in &o.frames {
        s += &frame_line(&o.id, f, o.blessed.contains(f.name()));
        s.push('\n');
    }
    s
}

fn frame_line(id: &str, f: &FrameResult, blessed: bool) -> String {
    match f {
        FrameResult::Compared { name, .. } if blessed => {
            format!("BLESSED {id} {name}: saved as expected")
        }
        FrameResult::Compared {
            name,
            pass,
            bad_fraction,
            max_channel_delta,
            sheet,
        } => {
            let mut line = format!(
                "{} {id} {name}: {:.4}% of pixels differ, largest difference {max_channel_delta}",
                if *pass { "PASS" } else { "FAIL" },
                bad_fraction * 100.0,
            );
            if let Some(p) = sheet {
                line += &format!(", picture {}", p.display());
            }
            line
        }
        FrameResult::Missing { name, why } => format!("FAIL {id} {name}: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_measure::{Hatch, Recorder};

    const TOL: &str = "[tolerance]\nchannel = 8\nmax_bad_fraction = 0.01\n";
    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn parse_full_definition() {
        let d = TestDef::parse(
            r#"
            frames = [600, 300, 300]
            args = ["--skip-intro"]
            timeout_secs = 60
            [tolerance]
            channel = 8
            max_bad_fraction = 0.001
            "#,
        )
        .unwrap();
        assert_eq!(d.frames.into_iter().collect::<Vec<_>>(), [300, 600]);
        assert_eq!(d.timeout_secs, 60);
        assert_eq!(d.tolerance.channel, 8);
    }

    #[test]
    fn defaults_and_frame_zero() {
        let d = TestDef::parse(&format!("frames = [0]\n{TOL}")).unwrap();
        assert_eq!(d.timeout_secs, DEFAULT_TIMEOUT_SECS);
        assert!(d.args.is_empty());
    }

    #[test]
    fn tolerance_is_required() {
        assert!(TestDef::parse("frames = [1]").is_err());
    }

    #[test]
    fn unknown_keys_and_bad_values_are_refused() {
        assert!(TestDef::parse(&format!("frames = [1]\npixels = []\n{TOL}")).is_err());
        // No program takes scripted input yet.
        assert!(TestDef::parse(&format!("frames = [1]\ninput = \"100:a\"\n{TOL}")).is_err());
        assert!(TestDef::parse(&format!("frames = []\n{TOL}")).is_err());
        assert!(TestDef::parse(&format!("frames = [1]\ntimeout_secs = 0\n{TOL}")).is_err());
        for bad in ["2.0", "-0.1", "nan"] {
            let text = format!("frames = [1]\n[tolerance]\nchannel = 8\nmax_bad_fraction = {bad}");
            assert!(TestDef::parse(&text).is_err(), "{bad}");
        }
        assert!(TestDef::parse(&format!("frames = [1]\n{TOL}")).is_ok());
    }

    #[test]
    fn test_folders_follow_the_games_layout() {
        let ok = Path::new("games").join(SHA).join("tests").join("menu");
        let case = TestCase::from_dir(&ok).unwrap();
        assert_eq!(case.id(), format!("{SHA}/menu"));
        for bad in [
            Path::new("games").join(SHA).join("other").join("menu"),
            Path::new("games")
                .join(&SHA[1..])
                .join("tests")
                .join("menu"),
            Path::new("games")
                .join(SHA.to_uppercase())
                .join("tests")
                .join("menu"),
            PathBuf::from("menu"),
        ] {
            assert!(TestCase::from_dir(&bad).is_err(), "{}", bad.display());
        }
    }

    fn summary_with(hatches: u64) -> Summary {
        let mut r = Recorder::new();
        r.end_frame();
        for _ in 0..hatches {
            r.hatch(Hatch::DrawDropped);
        }
        r.end_frame();
        r.summary()
    }

    #[test]
    fn any_hatch_is_reported() {
        assert!(nonzero_hatches(&summary_with(0)).is_empty());
        let found = nonzero_hatches(&summary_with(1));
        assert_eq!(found, ["hatch.DrawDropped: 1 in 2 frames"]);
    }

    #[test]
    fn a_hatch_seen_only_in_one_statistic_still_counts() {
        let mut s = summary_with(0);
        s.stats.get_mut("hatch.CopySkipped").unwrap().max = 1.0;
        assert_eq!(nonzero_hatches(&s).len(), 1);
    }

    #[test]
    fn a_summary_must_cover_every_captured_frame() {
        let frames: BTreeSet<u64> = [0, 1].into();
        // summary_with closes two frames: 0 and 1.
        assert!(check_measured(&summary_with(0), &frames).is_ok());
        let e = check_measured(&summary_with(0), &[0, 2].into()).unwrap_err();
        assert!(e.contains("covers 2 frames"), "{e}");
        assert!(check_measured(&Recorder::new().summary(), &[0].into()).is_err());
    }

    #[test]
    fn other_counters_are_not_hatches() {
        let mut s = summary_with(0);
        s.stats.get_mut("copied.Texture").unwrap().total = 5.0;
        assert!(nonzero_hatches(&s).is_empty());
    }
}
