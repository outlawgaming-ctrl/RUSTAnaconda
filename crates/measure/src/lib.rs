//! `anaconda-measure`: measure first, then build.
//!
//! A [`Recorder`] collects, frame by frame:
//!
//! - bytes copied between CPU and GPU, by [`Category`], and how many of those
//!   bytes were the same as last time (copies that need not have happened);
//! - dirty bytes found by write watching;
//! - every [`Hatch`]: a wait, draw, copy, readback or shader that was
//!   skipped, forced or approximated;
//! - CPU time per named thread.
//!
//! [`Recorder::summary`] turns that into a [`Summary`]: mean, p95, max and
//! total per counter. A summary saved from a known-good run is the baseline;
//! [`compare`] lists what got worse. Summaries hold game behaviour, so they
//! live in the local work folder, never in git (DATA-RULES.md).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// What a CPU ↔ GPU copy was for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Category {
    Texture,
    Buffer,
    RenderTarget,
    Constants,
    Streaming,
    Readback,
}

impl Category {
    pub const ALL: [Category; 6] = [
        Category::Texture,
        Category::Buffer,
        Category::RenderTarget,
        Category::Constants,
        Category::Streaming,
        Category::Readback,
    ];
}

/// An escape hatch: work skipped, forced or approximated. The goal of every
/// build step is to bring its hatches to zero (`docs/design.md` §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Hatch {
    /// A fence or memory-value wait let work run before it was met.
    SyncForcedPass,
    /// A draw or dispatch dropped because its pipeline was missing or still
    /// compiling.
    DrawDropped,
    /// A pipeline the title asked for that could not be made.
    PipelineMissing,
    /// A shader run in an approximate form (for example wave64 not exact).
    ShaderApproximate,
    /// A copy skipped because a target used a stand-in format.
    CopySkipped,
    /// A CPU read of GPU-written memory that was not read back.
    ReadbackDropped,
    /// A placeholder or neutral texture drawn instead of the real one.
    PlaceholderTexture,
}

impl Hatch {
    pub const ALL: [Hatch; 7] = [
        Hatch::SyncForcedPass,
        Hatch::DrawDropped,
        Hatch::PipelineMissing,
        Hatch::ShaderApproximate,
        Hatch::CopySkipped,
        Hatch::ReadbackDropped,
        Hatch::PlaceholderTexture,
    ];
}

/// The counters of one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub copied: BTreeMap<Category, u64>,
    pub unchanged: BTreeMap<Category, u64>,
    pub dirty_bytes: u64,
    pub hatches: BTreeMap<Hatch, u64>,
    pub thread_ms: BTreeMap<String, f64>,
}

/// Collects counters frame by frame. Owned by the frame loop and passed to
/// whoever records into it.
#[derive(Clone, Debug, Default)]
pub struct Recorder {
    done: Vec<Frame>,
    current: Frame,
}

impl Recorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a copy of `bytes`, of which `unchanged` were the same as the
    /// previous copy of that memory.
    pub fn copy(&mut self, category: Category, bytes: u64, unchanged: u64) {
        debug_assert!(unchanged <= bytes, "more unchanged bytes than copied");
        *self.current.copied.entry(category).or_default() += bytes;
        *self.current.unchanged.entry(category).or_default() += unchanged.min(bytes);
    }

    /// Records bytes found dirty by write watching.
    pub fn dirty(&mut self, bytes: u64) {
        self.current.dirty_bytes += bytes;
    }

    /// Records one use of an escape hatch.
    pub fn hatch(&mut self, hatch: Hatch) {
        *self.current.hatches.entry(hatch).or_default() += 1;
    }

    /// Records CPU time a named thread spent in this frame.
    pub fn thread_time(&mut self, thread: &str, ms: f64) {
        *self
            .current
            .thread_ms
            .entry(thread.to_string())
            .or_default() += ms;
    }

    /// Closes the current frame and starts the next.
    pub fn end_frame(&mut self) {
        self.done.push(std::mem::take(&mut self.current));
    }

    /// Frames closed so far.
    pub fn frames(&self) -> &[Frame] {
        &self.done
    }

    /// Statistics over every closed frame.
    pub fn summary(&self) -> Summary {
        let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let n = self.done.len();
        let mut push = |key: String, i: usize, v: f64| {
            series.entry(key).or_insert_with(|| vec![0.0; n])[i] = v;
        };
        for (i, f) in self.done.iter().enumerate() {
            for c in Category::ALL {
                let copied = f.copied.get(&c).copied().unwrap_or(0);
                let unchanged = f.unchanged.get(&c).copied().unwrap_or(0);
                push(format!("copied.{c:?}"), i, copied as f64);
                push(format!("unchanged.{c:?}"), i, unchanged as f64);
            }
            push("dirty_bytes".into(), i, f.dirty_bytes as f64);
            for h in Hatch::ALL {
                push(
                    format!("hatch.{h:?}"),
                    i,
                    f.hatches.get(&h).copied().unwrap_or(0) as f64,
                );
            }
            for (t, ms) in &f.thread_ms {
                push(format!("thread_ms.{t}"), i, *ms);
            }
        }
        Summary {
            frames: n as u64,
            stats: series.into_iter().map(|(k, v)| (k, Stat::of(v))).collect(),
            stubs: BTreeMap::new(),
        }
    }
}

/// Statistics of one counter over a run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    pub mean: f64,
    pub p95: f64,
    pub max: f64,
    pub total: f64,
}

/// Index of the 95th percentile in a sorted list of `n` values (nearest rank).
fn p95_index(n: usize) -> usize {
    const P95_PERCENT: usize = 95;
    (n * P95_PERCENT).div_ceil(100).saturating_sub(1)
}

impl Stat {
    fn of(mut values: Vec<f64>) -> Stat {
        if values.is_empty() {
            return Stat {
                mean: 0.0,
                p95: 0.0,
                max: 0.0,
                total: 0.0,
            };
        }
        values.sort_by(f64::total_cmp);
        let total: f64 = values.iter().sum();
        Stat {
            mean: total / values.len() as f64,
            p95: values[p95_index(values.len())],
            max: *values.last().unwrap(),
            total,
        }
    }
}

/// A run's measurement: the baseline file format.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub frames: u64,
    /// Counter name → statistics. Names are `copied.<Category>`,
    /// `unchanged.<Category>`, `dirty_bytes`, `hatch.<Hatch>` and
    /// `thread_ms.<thread>`.
    pub stats: BTreeMap<String, Stat>,
    /// Unimplemented calls by name → call count (from `anaconda-stub`).
    #[serde(default)]
    pub stubs: BTreeMap<String, u64>,
}

impl Summary {
    /// The summary as pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a summary always serializes")
    }

    /// Reads a summary written by [`Self::to_json`].
    pub fn from_json(text: &str) -> Result<Summary, String> {
        serde_json::from_str(text).map_err(|e| format!("not a measurement summary: {e}"))
    }
}

/// How much a mean may grow before [`compare`] calls it worse. Runs with
/// several threads are not exactly repeatable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slack {
    /// Allowed growth of a mean, as a fraction (0.05 = 5 %).
    pub mean_growth: f64,
}

impl Default for Slack {
    fn default() -> Self {
        Slack { mean_growth: 0.05 }
    }
}

/// One thing that got worse against the baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct Worse {
    pub counter: String,
    pub baseline: f64,
    pub now: f64,
}

impl fmt::Display for Worse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {:.1} -> {:.1} per frame",
            self.counter, self.baseline, self.now
        )
    }
}

/// Counters whose mean grew past `slack`, plus any hatch or stub that went
/// from zero to non-zero (a new hatch is worse at any size).
pub fn compare(baseline: &Summary, now: &Summary, slack: Slack) -> Vec<Worse> {
    let mut worse = Vec::new();
    for (name, stat) in &now.stats {
        let base = baseline.stats.get(name).map_or(0.0, |s| s.mean);
        let is_hatch = name.starts_with("hatch.");
        let grew = if is_hatch {
            stat.mean > base
        } else {
            stat.mean > base * (1.0 + slack.mean_growth) && stat.mean > 0.0
        };
        if grew {
            worse.push(Worse {
                counter: name.clone(),
                baseline: base,
                now: stat.mean,
            });
        }
    }
    for (name, &calls) in &now.stubs {
        if !baseline.stubs.contains_key(name) {
            worse.push(Worse {
                counter: format!("stub.{name} (new)"),
                baseline: 0.0,
                now: calls as f64 / now.frames.max(1) as f64,
            });
        }
    }
    worse
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(frames: &[(u64, u64, u64)]) -> Recorder {
        let mut r = Recorder::new();
        for &(copied, unchanged, hatches) in frames {
            r.copy(Category::Texture, copied, unchanged);
            for _ in 0..hatches {
                r.hatch(Hatch::DrawDropped);
            }
            r.end_frame();
        }
        r
    }

    #[test]
    fn frames_keep_their_own_counters() {
        let mut r = Recorder::new();
        r.copy(Category::Buffer, 100, 40);
        r.copy(Category::Buffer, 50, 0);
        r.dirty(4096);
        r.thread_time("main", 3.5);
        r.end_frame();
        r.end_frame();
        let f = r.frames();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].copied[&Category::Buffer], 150);
        assert_eq!(f[0].unchanged[&Category::Buffer], 40);
        assert_eq!(f[0].dirty_bytes, 4096);
        assert_eq!(f[0].thread_ms["main"], 3.5);
        assert_eq!(f[1], Frame::default());
    }

    #[test]
    fn summary_statistics() {
        let r = run(&[(10, 0, 0), (20, 0, 0), (30, 0, 1), (40, 0, 0)]);
        let s = r.summary();
        assert_eq!(s.frames, 4);
        let t = s.stats["copied.Texture"];
        assert_eq!((t.mean, t.max, t.total), (25.0, 40.0, 100.0));
        assert_eq!(t.p95, 40.0);
        assert_eq!(s.stats["hatch.DrawDropped"].total, 1.0);
        // Every category and hatch has a line, even at zero.
        assert_eq!(s.stats["copied.Readback"].total, 0.0);
        assert_eq!(s.stats["hatch.SyncForcedPass"].total, 0.0);
    }

    #[test]
    fn p95_index_uses_nearest_rank() {
        assert_eq!(p95_index(1), 0);
        assert_eq!(p95_index(20), 18);
        assert_eq!(p95_index(100), 94);
    }

    #[test]
    fn empty_run_summarizes_to_zero_frames() {
        let s = Recorder::new().summary();
        assert_eq!(s.frames, 0);
        assert!(s.stats.is_empty());
    }

    #[test]
    fn json_round_trip() {
        let mut s = run(&[(10, 5, 1)]).summary();
        s.stubs.insert("SomeCall".into(), 3);
        assert_eq!(Summary::from_json(&s.to_json()).unwrap(), s);
        assert!(Summary::from_json("{}").is_err());
    }

    #[test]
    fn compare_flags_growth_past_slack_only() {
        let base = run(&[(100, 0, 0)]).summary();
        let same = run(&[(104, 0, 0)]).summary();
        let more = run(&[(110, 0, 0)]).summary();
        assert!(compare(&base, &same, Slack::default()).is_empty());
        let w = compare(&base, &more, Slack::default());
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].counter, "copied.Texture");
    }

    #[test]
    fn any_new_hatch_is_worse() {
        let base = run(&[(100, 0, 0), (100, 0, 0)]).summary();
        let now = run(&[(100, 0, 0), (100, 0, 1)]).summary();
        let w = compare(&base, &now, Slack { mean_growth: 10.0 });
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].counter, "hatch.DrawDropped");
    }

    #[test]
    fn a_new_stub_is_worse() {
        let base = run(&[(1, 0, 0)]).summary();
        let mut now = base.clone();
        now.stubs.insert("NewCall".into(), 2);
        let w = compare(&base, &now, Slack::default());
        assert_eq!(w.len(), 1);
        assert!(w[0].counter.contains("NewCall"));
    }

    #[test]
    fn fewer_bytes_is_not_worse() {
        let base = run(&[(100, 0, 1)]).summary();
        let now = run(&[(50, 0, 0)]).summary();
        assert!(compare(&base, &now, Slack::default()).is_empty());
    }
}
