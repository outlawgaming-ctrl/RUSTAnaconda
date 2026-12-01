//! `anaconda-host`: the host program's run context.
//!
//! [`Run`] holds what every part of a run shares: the switches read at start,
//! the stub log and the measurement recorder. It is passed explicitly; there
//! are no globals. The binary installs `anaconda_measure::memory::Counting`
//! as its allocator, so the run can count the Rust heap.
//!
//! [`BUILD`] names the source commit the host was built from; it stamps
//! every [`log::Log`] line and every saved [`Summary`].
//!
//! Until the executable loader exists (step 1 of `docs/design.md`),
//! [`synthetic`] stands in for a title: a frame loop that calls stubs, makes
//! copies, uses one escape hatch and draws a frame on the CPU, so the whole
//! Phase 0 path (switch banner, loud stubs, capture, compare, baseline) runs
//! end to end without any game data.

pub mod log;
pub mod synthetic;

use anaconda_compare::capture::CaptureSpec;
use anaconda_measure::{Recorder, Summary};
use anaconda_stub::{Policy, Sink, StubLog};
use anaconda_switch::Switches;
use std::path::{Path, PathBuf};

/// Source commit this host was built from, 12 hex digits, with `-dirty`
/// when tracked files had local edits, or `unknown` when built outside git.
/// Set by `build.rs`.
pub const BUILD: &str = env!("HOST_BUILD_ID");

/// Folder for the run log: the local work folder (`ANACONDA_WORK`) when set,
/// else the folder of the program itself, as `program` (the running
/// executable's path) says.
pub fn log_dir(switches: &Switches, program: &Path) -> PathBuf {
    match switches.text("ANACONDA_WORK") {
        Some(work) => PathBuf::from(work),
        None => program.parent().unwrap_or(Path::new(".")).to_path_buf(),
    }
}

/// Everything a run shares.
pub struct Run {
    pub switches: Switches,
    pub stubs: StubLog,
    pub measure: Recorder,
    pub capture: Option<CaptureSpec>,
    pub measure_out: Option<PathBuf>,
}

impl Run {
    /// Builds the run from its switches. A stub's first-call line goes to
    /// `stub_sink` (the host passes its [`log::Log`]). Fails with a message
    /// on any switch that does not fit together with the others.
    pub fn new(switches: Switches, stub_sink: Sink) -> Result<Run, String> {
        let stubs_word = switches.choice("ANACONDA_STUBS");
        let policy = Policy::from_switch(stubs_word)
            .ok_or_else(|| format!("ANACONDA_STUBS={stubs_word} has no stub policy"))?;
        let capture = CaptureSpec::parse(
            switches.text("ANACONDA_CAPTURE_FRAMES"),
            switches.text("ANACONDA_CAPTURE_DIR"),
        )?;
        let measure_out = switches.text("ANACONDA_MEASURE_OUT").map(PathBuf::from);
        Ok(Run {
            stubs: StubLog::with_sink(policy, stub_sink),
            measure: Recorder::new(),
            capture,
            measure_out,
            switches,
        })
    }

    /// The run's measurement, with the build id and the stub counts folded
    /// in.
    pub fn summary(&self) -> Summary {
        let mut summary = self.measure.summary();
        summary.build = BUILD.to_string();
        summary.stubs = self
            .stubs
            .report()
            .into_iter()
            .map(|c| (c.name, c.calls))
            .collect();
        summary
    }

    /// Writes the summary to `ANACONDA_MEASURE_OUT`, when set.
    pub fn save_summary(&self) -> Result<Option<PathBuf>, String> {
        let Some(path) = &self.measure_out else {
            return Ok(None);
        };
        std::fs::write(path, self.summary().to_json())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Some(path.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::REGISTRY;

    fn switches(pairs: &[(&str, &str)]) -> Switches {
        let vars = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string()));
        Switches::from_vars(REGISTRY, vars).unwrap()
    }

    #[test]
    fn the_build_id_is_baked_in_and_stamps_the_summary() {
        assert!(!BUILD.is_empty());
        let run = Run::new(switches(&[]), Box::new(|_| ())).unwrap();
        assert_eq!(run.summary().build, BUILD);
    }

    #[test]
    fn the_log_goes_to_the_work_folder_or_beside_the_program() {
        let program = Path::new("/opt/anaconda/bin/anaconda-host");
        assert_eq!(
            log_dir(&switches(&[]), program),
            Path::new("/opt/anaconda/bin")
        );
        assert_eq!(
            log_dir(&switches(&[("ANACONDA_WORK", "/work")]), program),
            Path::new("/work")
        );
        assert_eq!(log_dir(&switches(&[]), Path::new("")), Path::new("."));
    }
}
