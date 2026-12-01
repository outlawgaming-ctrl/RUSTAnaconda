//! `anaconda-host`: the host program's run context.
//!
//! [`Run`] holds what every part of a run shares: the switches read at start,
//! the stub log and the measurement recorder. It is passed explicitly; there
//! are no globals.
//!
//! Until the executable loader exists (step 1 of `docs/design.md`),
//! [`synthetic`] stands in for a title: a frame loop that calls stubs, makes
//! copies, uses one escape hatch and draws a frame on the CPU, so the whole
//! Phase 0 path (switch banner, loud stubs, capture, compare, baseline) runs
//! end to end without any game data.

pub mod synthetic;

use anaconda_compare::capture::CaptureSpec;
use anaconda_measure::{Recorder, Summary};
use anaconda_stub::{Policy, StubLog};
use anaconda_switch::Switches;
use std::path::PathBuf;

/// Everything a run shares.
pub struct Run {
    pub switches: Switches,
    pub stubs: StubLog,
    pub measure: Recorder,
    pub capture: Option<CaptureSpec>,
    pub measure_out: Option<PathBuf>,
}

impl Run {
    /// Builds the run from its switches. Fails with a message on any switch
    /// that does not fit together with the others.
    pub fn new(switches: Switches) -> Result<Run, String> {
        let stubs_word = switches.choice("ANACONDA_STUBS");
        let policy = Policy::from_switch(stubs_word)
            .ok_or_else(|| format!("ANACONDA_STUBS={stubs_word} has no stub policy"))?;
        let capture = CaptureSpec::parse(
            switches.text("ANACONDA_CAPTURE_FRAMES"),
            switches.text("ANACONDA_CAPTURE_DIR"),
        )?;
        let measure_out = switches.text("ANACONDA_MEASURE_OUT").map(PathBuf::from);
        Ok(Run {
            stubs: StubLog::new(policy),
            measure: Recorder::new(),
            capture,
            measure_out,
            switches,
        })
    }

    /// The run's measurement, with the stub counts folded in.
    pub fn summary(&self) -> Summary {
        let mut summary = self.measure.summary();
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
