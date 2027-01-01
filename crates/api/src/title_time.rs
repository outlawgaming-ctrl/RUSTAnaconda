//! How long the host works inside the calls the title makes while it
//! loads (docs/shader-draw-form.md §12.4 step 69): a title thread that
//! creates a pipeline state or hands over a storage request waits until the
//! call returns, so this work is part of how long a loading screen stays
//! up. Running totals over every thread, for the `[measure] title calls`
//! line; nothing is skipped or moved.

use anaconda_memory::StageTime;
use std::fmt;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Work timed, in the order the line says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// A whole graphics pipeline-state create call, its log lines and its
    /// object made.
    GraphicsCreate,
    /// A whole compute pipeline-state create call, its log lines and its
    /// object made.
    ComputeCreate,
    /// Reading a shader seen for the first time for its log lines, and
    /// lowering it too in a run that surveys its shaders.
    ShaderReport,
    /// Making a pipeline's vertex or mesh and pixel entries: at the first
    /// draw that asks for them, inside the title's execute call, or in the
    /// create call of a run that surveys its shaders or makes draw
    /// pipelines (docs/shader-draw-form.md §12.4 step 74).
    DrawEntries,
    /// Making a compute program's entry.
    ComputeEntry,
    /// Surveying what a compute program may write.
    ComputeWrites,
    /// Serving a storage request: its read and its decoding.
    StorageRequest,
}

/// Each [`Work`] and its name on the line, at the index of its number.
const NAMES: [(Work, &str); 7] = [
    (Work::GraphicsCreate, "graphics creates"),
    (Work::ComputeCreate, "compute creates"),
    (Work::ShaderReport, "shader reports"),
    (Work::DrawEntries, "draw entries"),
    (Work::ComputeEntry, "compute entries"),
    (Work::ComputeWrites, "compute write surveys"),
    (Work::StorageRequest, "storage requests"),
];

/// The time of each [`Work`] so far, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleTimes([StageTime; NAMES.len()]);

impl TitleTimes {
    /// None spent.
    const fn new() -> TitleTimes {
        const NONE: StageTime = StageTime {
            count: 0,
            total: Duration::ZERO,
            longest: Duration::ZERO,
        };
        TitleTimes([NONE; NAMES.len()])
    }

    /// Counts one `work` that took `took`.
    fn add(&mut self, work: Work, took: Duration) {
        self.0[work as usize].add(took);
    }
}

impl fmt::Display for TitleTimes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "title calls:")?;
        for (n, (work, name)) in NAMES.into_iter().enumerate() {
            let separator = if n == 0 { "" } else { "," };
            write!(f, "{separator} {name} {}", self.0[work as usize])?;
        }
        Ok(())
    }
}

/// The run's times. A process total, as the title's create calls carry no
/// host state (coding rule 16).
static TIMES: Mutex<TitleTimes> = Mutex::new(TitleTimes::new());

/// Runs `work`, counting its time as `kind`. Nested work counts in each
/// kind it is under, so the parts of a create call are also in its whole.
pub(crate) fn timed<T>(kind: Work, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let done = work();
    let took = start.elapsed();
    TIMES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .add(kind, took);
    #[cfg(test)]
    HERE.with_borrow_mut(|here| here.push(kind));
    done
}

#[cfg(test)]
thread_local! {
    /// What [`timed`] ended on this thread, for [`timed_here`].
    static HERE: std::cell::RefCell<Vec<Work>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The work timed on this thread since the last call, in the order it
/// ended, so a test sees its own calls only.
#[cfg(test)]
pub(crate) fn timed_here() -> Vec<Work> {
    HERE.with_borrow_mut(std::mem::take)
}

/// The times so far.
pub fn title_times() -> TitleTimes {
    *TIMES.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_each_work_under_its_own_name() {
        for (n, (work, _)) in NAMES.into_iter().enumerate() {
            assert_eq!(work as usize, n, "{work:?}");
        }
        let mut times = TitleTimes::new();
        for ms in [20, 50] {
            times.add(Work::ComputeWrites, Duration::from_millis(ms));
        }
        times.add(Work::StorageRequest, Duration::from_millis(7));
        let none = "0 totalling 0 ms, longest 0 ms";
        assert_eq!(
            times.to_string(),
            format!(
                "title calls: graphics creates {none}, compute creates {none}, \
                 shader reports {none}, draw entries {none}, compute entries {none}, \
                 compute write surveys 2 totalling 70 ms, longest 50 ms, \
                 storage requests 1 totalling 7 ms, longest 7 ms"
            )
        );
    }

    #[test]
    fn timed_work_runs_once_and_adds_its_time() {
        const WORKED: Duration = Duration::from_millis(2);
        let of = |times: TitleTimes| times.0[Work::StorageRequest as usize];
        let before = of(title_times());
        let mut runs = 0;
        let done = timed(Work::StorageRequest, || {
            runs += 1;
            std::thread::sleep(WORKED);
            "done"
        });
        let after = of(title_times());
        assert_eq!((done, runs), ("done", 1));
        // Other tests may serve requests at once, so at least this one.
        assert!(after.count > before.count);
        assert!(after.total >= before.total + WORKED);
        assert!(after.longest >= WORKED);
    }
}
