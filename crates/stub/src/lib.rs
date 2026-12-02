//! `anaconda-stub`: loud stubs.
//!
//! An unimplemented console function never quietly returns 0. Its host
//! replacement calls [`StubLog::hit`] with its name and the title's return
//! address. The first call of each name is logged; every call is counted; and
//! [`StubLog::report`] lists names by how often they were called, which is the
//! order later work follows (`docs/design.md` §5, step 11).
//!
//! With [`Policy::Trap`] the first call of any stub is an error, for runs that
//! must not go past the first unimplemented call.
//!
//! The log is passed to whoever needs it (no global), and is safe to share
//! between title threads.

use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;

/// What happens when a stub is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Log the first call of each name, count all, carry on.
    Log,
    /// Refuse the call: the caller stops the run with the error.
    Trap,
}

impl Policy {
    /// Parses the `ANACONDA_STUBS` switch value (`log` or `trap`).
    pub fn from_switch(word: &str) -> Option<Policy> {
        match word {
            "log" => Some(Policy::Log),
            "trap" => Some(Policy::Trap),
            _ => None,
        }
    }
}

/// Whether a call was the first of its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    First,
    Repeat,
}

/// A stub called under [`Policy::Trap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unimplemented {
    pub name: String,
    pub caller: u64,
}

impl fmt::Display for Unimplemented {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unimplemented console call {} from {:#x} (ANACONDA_STUBS=trap)",
            self.name, self.caller
        )
    }
}

impl std::error::Error for Unimplemented {}

/// One line of the frequency report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubCount {
    pub name: String,
    pub calls: u64,
    /// Return address of the first call, to find the title code that made it.
    pub first_caller: u64,
}

/// Receives the one log line per stub name. The host passes its logger;
/// tests pass a collector.
pub type Sink = Box<dyn Fn(&str) + Send + Sync>;

/// Counts calls of unimplemented functions by name.
pub struct StubLog {
    policy: Policy,
    sink: Sink,
    counts: Mutex<HashMap<String, StubCount>>,
}

impl StubLog {
    /// A log that writes its lines to standard error.
    pub fn new(policy: Policy) -> Self {
        Self::with_sink(policy, Box::new(|line| eprintln!("{line}")))
    }

    /// A log that writes its lines to `sink`.
    pub fn with_sink(policy: Policy, sink: Sink) -> Self {
        StubLog {
            policy,
            sink,
            counts: Mutex::new(HashMap::new()),
        }
    }

    /// What happens when a stub is called.
    pub fn policy(&self) -> Policy {
        self.policy
    }

    /// Records one call of the stub `name` from title address `caller`.
    ///
    /// Logs the first call of each name. Under [`Policy::Trap`] every call
    /// is still counted, then refused.
    pub fn hit(&self, name: &str, caller: u64) -> Result<Hit, Unimplemented> {
        self.hit_noting(name, caller, String::new)
    }

    /// [`Self::hit`], with `note()` added to the first call's log line, for
    /// what the caller does about the call (such as the value it returns
    /// under [`Policy::Log`]). `note` runs only for the first call.
    pub fn hit_noting(
        &self,
        name: &str,
        caller: u64,
        note: impl FnOnce() -> String,
    ) -> Result<Hit, Unimplemented> {
        let hit = {
            let mut counts = self.counts.lock().unwrap_or_else(|p| p.into_inner());
            match counts.get_mut(name) {
                Some(c) => {
                    c.calls += 1;
                    Hit::Repeat
                }
                None => {
                    counts.insert(
                        name.to_string(),
                        StubCount {
                            name: name.to_string(),
                            calls: 1,
                            first_caller: caller,
                        },
                    );
                    Hit::First
                }
            }
        };
        if hit == Hit::First {
            let mut line = format!(
                "[stub] unimplemented: {name} (first call, from {caller:#x}); later calls are counted"
            );
            let note = note();
            if !note.is_empty() {
                line.push_str("; ");
                line.push_str(&note);
            }
            (self.sink)(&line);
        }
        match self.policy {
            Policy::Log => Ok(hit),
            Policy::Trap => Err(Unimplemented {
                name: name.to_string(),
                caller,
            }),
        }
    }

    /// Every stub called so far, most calls first, then by name.
    pub fn report(&self) -> Vec<StubCount> {
        let counts = self.counts.lock().unwrap_or_else(|p| p.into_inner());
        let mut lines: Vec<StubCount> = counts.values().cloned().collect();
        lines.sort_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.name.cmp(&b.name)));
        lines
    }

    /// The report as text, one stub per line, for the end of a run.
    pub fn report_text(&self) -> String {
        let report = self.report();
        if report.is_empty() {
            return "[stub] no unimplemented calls\n".to_string();
        }
        let mut out = format!(
            "[stub] {} unimplemented function(s) called:\n",
            report.len()
        );
        for c in report {
            out.push_str(&format!(
                "[stub] {:>10}  {}  (first from {:#x})\n",
                c.calls, c.name, c.first_caller
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn collecting(policy: Policy) -> (StubLog, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink_lines = Arc::clone(&lines);
        let log = StubLog::with_sink(
            policy,
            Box::new(move |l| sink_lines.lock().unwrap().push(l.to_string())),
        );
        (log, lines)
    }

    #[test]
    fn logs_once_per_name_and_counts_every_call() {
        let (log, lines) = collecting(Policy::Log);
        assert_eq!(log.hit("FnA", 0x1000), Ok(Hit::First));
        assert_eq!(log.hit("FnA", 0x2000), Ok(Hit::Repeat));
        assert_eq!(log.hit("FnB", 0x3000), Ok(Hit::First));
        assert_eq!(log.hit("FnA", 0x1000), Ok(Hit::Repeat));
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("FnA") && lines[0].contains("0x1000"));
        assert!(lines[1].contains("FnB"));
    }

    #[test]
    fn note_goes_on_the_first_line_only() {
        let (log, lines) = collecting(Policy::Log);
        let mut notes = 0;
        for _ in 0..2 {
            log.hit_noting("FnN", 0x10, || {
                notes += 1;
                "returns 0".to_string()
            })
            .unwrap();
        }
        assert_eq!(notes, 1, "the note is built for the first call only");
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].ends_with("; returns 0"), "{}", lines[0]);
    }

    #[test]
    fn report_is_by_frequency_then_name() {
        let (log, _) = collecting(Policy::Log);
        for (name, n) in [("Rare", 1), ("Often", 5), ("AlsoRare", 1)] {
            for _ in 0..n {
                log.hit(name, 0x10).unwrap();
            }
        }
        let names: Vec<_> = log
            .report()
            .into_iter()
            .map(|c| (c.name, c.calls))
            .collect();
        assert_eq!(
            names,
            [
                ("Often".to_string(), 5),
                ("AlsoRare".to_string(), 1),
                ("Rare".to_string(), 1)
            ]
        );
    }

    #[test]
    fn first_caller_is_kept() {
        let (log, _) = collecting(Policy::Log);
        log.hit("Fn", 0xaaa).unwrap();
        log.hit("Fn", 0xbbb).unwrap();
        assert_eq!(log.report()[0].first_caller, 0xaaa);
    }

    #[test]
    fn trap_refuses_and_still_counts() {
        let (log, lines) = collecting(Policy::Trap);
        let e = log.hit("FnT", 0x42).unwrap_err();
        assert_eq!(e.name, "FnT");
        assert!(e.to_string().contains("ANACONDA_STUBS=trap"));
        assert_eq!(log.report()[0].calls, 1);
        assert_eq!(lines.lock().unwrap().len(), 1);
    }

    #[test]
    fn empty_report_says_so() {
        let (log, _) = collecting(Policy::Log);
        assert!(log.report_text().contains("no unimplemented calls"));
    }

    #[test]
    fn counts_from_several_threads_add_up() {
        const THREADS: u64 = 4;
        const CALLS: u64 = 1000;
        let (log, lines) = collecting(Policy::Log);
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..CALLS {
                        log.hit("Shared", 0x1).unwrap();
                    }
                });
            }
        });
        assert_eq!(log.report()[0].calls, THREADS * CALLS);
        assert_eq!(lines.lock().unwrap().len(), 1);
    }

    #[test]
    fn policy_parses_switch_words() {
        assert_eq!(Policy::from_switch("log"), Some(Policy::Log));
        assert_eq!(Policy::from_switch("trap"), Some(Policy::Trap));
        assert_eq!(Policy::from_switch("Trap"), None);
    }
}
