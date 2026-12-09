//! The GPU hang watch of one timeline fence: its last submissions and when
//! the GPU was seen to finish each, so a log tells a GPU hang or a slow
//! submission apart from a CPU stall. Pure logic, tested headless; the
//! D3D12 side feeds it from a thread that blocks on the fence's event
//! (never polling), with [`UNFINISHED`] as that wait's timeout.
//!
//! Ported from RustXenon `crates/draw/src/watch.rs` (see CREDITS.md). Each
//! submission here is the fence value it signals, and finishes are seen
//! when the fence's event fires, not by a periodic look, so the original's
//! "seen late" bound is not needed.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Submissions kept, for the dump when the device is removed.
pub const KEPT: usize = 32;

/// A submission the GPU has not finished after this long is reported, once.
/// Also how long the watch thread blocks on the fence before it looks.
pub const UNFINISHED: Duration = Duration::from_secs(1);

/// A finished submission this long or longer is reported when it is the
/// longest yet.
pub const SLOW: Duration = Duration::from_millis(250);

struct Entry {
    /// The fence value the submission signals.
    value: u64,
    at: Instant,
    /// Command lists in the submission.
    lists: usize,
    done: Option<Instant>,
    /// Reported as unfinished already.
    late: bool,
}

/// The last [`KEPT`] submissions of one fence, in submission order.
#[derive(Default)]
pub struct Ring {
    entries: VecDeque<Entry>,
    submitted: u64,
    longest: Duration,
    /// The dump was logged for a removed device: once a fence's run.
    dumped: bool,
}

impl Ring {
    /// Notes the submission of `lists` command lists signalling `value`,
    /// made at `at`. A full ring drops its oldest finished entry, or else
    /// its second oldest: the oldest unfinished one is what a hang is stuck
    /// on (the GPU finishes a queue's submissions in order).
    pub fn submitted(&mut self, value: u64, at: Instant, lists: usize) {
        if self.entries.len() == KEPT {
            let drop = self.entries.iter().position(|e| e.done.is_some());
            self.entries.remove(drop.unwrap_or(1));
        }
        self.entries.push_back(Entry {
            value,
            at,
            lists,
            done: None,
            late: false,
        });
        self.submitted += 1;
    }

    /// The fence value of the oldest submission not seen finished.
    pub fn oldest_unfinished(&self) -> Option<u64> {
        self.entries
            .iter()
            .find(|e| e.done.is_none())
            .map(|e| e.value)
    }

    /// The fence reached `completed` by `at`: every submission at or below
    /// it finished. Returns the report when one took the longest yet, from
    /// [`SLOW`] up.
    pub fn finished(&mut self, completed: u64, at: Instant) -> Option<String> {
        let mut slow = None;
        for e in self
            .entries
            .iter_mut()
            .filter(|e| e.value <= completed && e.done.is_none())
        {
            e.done = Some(at);
            let took = at.saturating_duration_since(e.at);
            if took > self.longest {
                self.longest = took;
                slow = (took >= SLOW).then(|| format!("{}, the longest yet", describe(e, at)));
            }
        }
        slow
    }

    /// Each submission still unfinished after [`UNFINISHED`] at `now` that
    /// was not reported yet.
    pub fn late(&mut self, now: Instant) -> Vec<String> {
        let mut out = Vec::new();
        for e in &mut self.entries {
            if e.done.is_none() && !e.late && now.saturating_duration_since(e.at) >= UNFINISHED {
                e.late = true;
                out.push(describe(e, now));
            }
        }
        out
    }

    /// Every kept submission, oldest first, for a removed device.
    pub fn dump(&self, now: Instant) -> Vec<String> {
        self.entries.iter().map(|e| describe(e, now)).collect()
    }

    /// The dump for a device removed by `now`, then every submission
    /// closed so the watch idles. A removed device's fence reads
    /// `FENCE_REMOVED`, which is no finish: marking the hung submission
    /// done at `now` first would print it as finished, so its line keeps
    /// how long it ran unfinished (docs/shader-draw-form.md §12.4 step 61).
    /// The longest-yet report is left alone.
    pub fn removed(&mut self, now: Instant) -> Vec<String> {
        let dump = self.dump(now);
        for e in self.entries.iter_mut().filter(|e| e.done.is_none()) {
            e.done = Some(now);
        }
        dump
    }

    /// Whether the [`dump`](Ring::dump) is still to be logged for a
    /// removed device: true the first time only, whichever path recorded
    /// the removal first (docs/shader-draw-form.md §12.4 step 61), so a
    /// removal a fence wait saw first still gets its dump, once.
    pub fn dump_due(&mut self) -> bool {
        !std::mem::replace(&mut self.dumped, true)
    }

    /// Submissions noted, and those of the kept ones not seen finished.
    pub fn counts(&self) -> (u64, usize) {
        let open = self.entries.iter().filter(|e| e.done.is_none()).count();
        (self.submitted, open)
    }
}

/// One line for a submission, as of `now`.
fn describe(e: &Entry, now: Instant) -> String {
    let state = match e.done {
        Some(done) => format!(
            "took {} ms",
            done.saturating_duration_since(e.at).as_millis()
        ),
        None => format!(
            "unfinished after {} ms",
            now.saturating_duration_since(e.at).as_millis()
        ),
    };
    format!(
        "GPU submission to fence value {} ({} command lists) {state}",
        e.value, e.lists
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn an_unfinished_submission_is_reported_once_after_a_second() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        r.submitted(7, t0, 3);
        assert!(r.late(t0 + 999 * MS).is_empty());
        assert_eq!(
            r.late(t0 + UNFINISHED),
            ["GPU submission to fence value 7 (3 command lists) unfinished after 1000 ms"]
        );
        assert!(r.late(t0 + 2 * UNFINISHED).is_empty(), "once");
        assert_eq!(r.oldest_unfinished(), Some(7));
        r.finished(7, t0 + 3 * UNFINISHED);
        assert_eq!(r.counts(), (1, 0));
        assert_eq!(r.oldest_unfinished(), None);
    }

    #[test]
    fn a_removed_devices_dump_is_due_once() {
        let mut r = Ring::default();
        assert!(r.dump_due());
        assert!(!r.dump_due(), "once");
        r.submitted(1, Instant::now(), 1);
        assert!(!r.dump_due(), "still once after more submissions");
    }

    #[test]
    fn a_removed_devices_dump_shows_the_hung_submission_unfinished() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        r.submitted(1, t0, 1);
        r.finished(1, t0 + 10 * MS);
        r.submitted(2, t0 + 20 * MS, 4);
        assert_eq!(
            r.removed(t0 + 2020 * MS),
            [
                "GPU submission to fence value 1 (1 command lists) took 10 ms",
                "GPU submission to fence value 2 (4 command lists) unfinished after 2000 ms",
            ]
        );
        assert_eq!(r.oldest_unfinished(), None, "closed, so the watch idles");
        r.submitted(3, t0 + 2030 * MS, 1);
        assert_eq!(
            r.finished(3, t0 + 2030 * MS + SLOW),
            Some(format!(
                "GPU submission to fence value 3 (1 command lists) took {} ms, the longest yet",
                SLOW.as_millis()
            )),
            "the removal set no longest"
        );
    }

    #[test]
    fn only_a_new_longest_from_slow_up_is_reported() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        let mut reports = Vec::new();
        for (i, took) in [100, 300, 260, 400].into_iter().enumerate() {
            let value = i as u64 + 1;
            r.submitted(value, t0, 1);
            reports.extend(r.finished(value, t0 + took * MS));
        }
        // 100 ms is the longest yet but fast; 260 is not the longest.
        assert_eq!(
            reports,
            [
                "GPU submission to fence value 2 (1 command lists) took 300 ms, the longest yet",
                "GPU submission to fence value 4 (1 command lists) took 400 ms, the longest yet",
            ]
        );
    }

    #[test]
    fn reaching_a_value_finishes_those_before_it_only() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        for value in 1..=3 {
            r.submitted(value, t0, 1);
        }
        r.finished(2, t0 + 10 * MS);
        assert_eq!(r.oldest_unfinished(), Some(3));
        assert_eq!(r.counts(), (3, 1));
        // A removed device's fence reads u64::MAX: everything finished.
        r.finished(u64::MAX, t0 + 20 * MS);
        assert_eq!(r.counts(), (3, 0));
    }

    #[test]
    fn a_full_ring_keeps_the_submission_a_hang_is_stuck_on() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        // The GPU never finishes the first one; the CPU keeps submitting.
        for i in 0..KEPT + 10 {
            r.submitted(i as u64 + 1, t0 + i as u32 * MS, 1);
        }
        let dump = r.dump(t0 + UNFINISHED);
        assert_eq!(dump.len(), KEPT);
        assert!(
            dump[0].starts_with("GPU submission to fence value 1 "),
            "{}",
            dump[0]
        );
        assert!(
            dump[1].starts_with("GPU submission to fence value 12 "),
            "{}",
            dump[1]
        );
        assert_eq!(r.late(t0 + UNFINISHED)[0], dump[0]);
    }

    #[test]
    fn a_full_ring_drops_finished_submissions_first() {
        let t0 = Instant::now();
        let mut r = Ring::default();
        for i in 0..KEPT as u64 {
            r.submitted(i + 1, t0, 1);
            if i < 4 {
                r.finished(i + 1, t0);
            }
        }
        r.submitted(KEPT as u64 + 1, t0, 1);
        let dump = r.dump(t0);
        assert!(
            dump[0].starts_with("GPU submission to fence value 2 "),
            "{}",
            dump[0]
        );
        assert_eq!(r.counts(), (KEPT as u64 + 1, KEPT - 3));
    }
}
