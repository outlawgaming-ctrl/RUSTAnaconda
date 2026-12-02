//! How a run ends, and the event the host's main thread blocks on until it
//! does (rule 22: it never spins).

use anaconda_stub::Unimplemented;
use std::fmt;
use std::sync::{Condvar, Mutex};

/// Why title code was stopped before it returned.
///
/// The patch-site handler ([`crate::fault`]) builds the variants a fault
/// raises inside exception dispatch, so those hold integers only and are
/// made without allocating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Host code called from title code panicked. The panic is caught before
    /// it can unwind into title frames.
    HostPanic(String),
    /// The island routine of the patch at `rva` faulted (only `clzero`'s
    /// can, on a line it may not write). The island has no unwind data, so
    /// the title's own handlers could not see the fault as the original's.
    IslandFault {
        /// RVA of the patch site.
        rva: u32,
    },
    /// Title code faulted on a thread the host did not create, so it never
    /// got the run's TLS slot: a TLS read with no slot.
    ForeignThread {
        /// RVA of the faulting instruction.
        rva: u32,
        /// The nearest rewritten TLS site at or before it, if any.
        tls_site: Option<u32>,
    },
    /// An exception in title code that no title handler took, caught at
    /// the enter it would have crossed ([`crate::seh`]).
    TitleException {
        /// The exception code.
        code: u32,
        /// Where it was raised: an address, since it may be outside the
        /// image.
        at: u64,
    },
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StopReason::HostPanic(message) => write!(f, "host panic: {message}"),
            StopReason::IslandFault { rva } => {
                write!(f, "fault in the island routine of the patch at {rva:#x}")
            }
            StopReason::ForeignThread { rva, tls_site } => {
                write!(
                    f,
                    "title code faulted at {rva:#x} on a thread the host did not create (a TLS read with no slot; "
                )?;
                match tls_site {
                    Some(site) => write!(f, "nearest TLS site {site:#x})"),
                    None => write!(f, "no TLS site before it)"),
                }
            }
            StopReason::TitleException { code, at } => write!(
                f,
                "title exception {code:#x} at {at:#x} that no title handler took"
            ),
        }
    }
}

/// A terminal stop raised inside title code: [`crate::entry::enter`]
/// returns it after abandoning the title frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// A stub was called under `ANACONDA_STUBS=trap`.
    Trapped(Unimplemented),
    /// The run was stopped for another reason.
    Stopped(StopReason),
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stop::Trapped(u) => write!(f, "trapped: {u}"),
            Stop::Stopped(reason) => write!(f, "stopped: {reason}"),
        }
    }
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The entry point returned this exit code (its `int` in eax).
    Exited(u32),
    /// A stub was called under `ANACONDA_STUBS=trap`.
    Trapped(Unimplemented),
    /// The run was stopped for another reason.
    Stopped(StopReason),
}

impl From<Stop> for Outcome {
    fn from(stop: Stop) -> Outcome {
        match stop {
            Stop::Trapped(u) => Outcome::Trapped(u),
            Stop::Stopped(reason) => Outcome::Stopped(reason),
        }
    }
}

/// The one-shot event that ends a run. Title threads signal it; the host's
/// main thread waits on it. The first outcome wins.
#[derive(Debug, Default)]
pub struct RunEnd {
    outcome: Mutex<Option<Outcome>>,
    ended: Condvar,
}

impl RunEnd {
    /// An event not yet signalled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ends the run with `outcome`. Returns false, changing nothing, when the
    /// run had already ended: the first outcome is the one reported.
    pub fn signal(&self, outcome: Outcome) -> bool {
        let mut slot = self.outcome.lock().unwrap_or_else(|p| p.into_inner());
        if slot.is_some() {
            return false;
        }
        *slot = Some(outcome);
        self.ended.notify_all();
        true
    }

    /// Blocks until the run has ended, then returns how.
    pub fn wait(&self) -> Outcome {
        let slot = self.outcome.lock().unwrap_or_else(|p| p.into_inner());
        let slot = self
            .ended
            .wait_while(slot, |o| o.is_none())
            .unwrap_or_else(|p| p.into_inner());
        slot.clone()
            .expect("wait_while returns once an outcome is set")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_blocks_until_a_signal_from_another_thread() {
        const CODE: u32 = 42;
        let end = RunEnd::new();
        let got = std::thread::scope(|s| {
            s.spawn(|| assert!(end.signal(Outcome::Exited(CODE))));
            end.wait()
        });
        assert_eq!(got, Outcome::Exited(CODE));
    }

    #[test]
    fn the_first_outcome_wins() {
        let end = RunEnd::new();
        assert!(end.signal(Outcome::Exited(1)));
        assert!(!end.signal(Outcome::Exited(2)));
        assert_eq!(end.wait(), Outcome::Exited(1));
        assert_eq!(
            end.wait(),
            Outcome::Exited(1),
            "waiting again sees the same end"
        );
    }

    #[test]
    fn stops_become_outcomes() {
        let reason = StopReason::HostPanic("boom".into());
        assert_eq!(
            Outcome::from(Stop::Stopped(reason.clone())),
            Outcome::Stopped(reason)
        );
        let u = Unimplemented {
            name: "a.dll!F".into(),
            caller: 1,
        };
        assert_eq!(Outcome::from(Stop::Trapped(u.clone())), Outcome::Trapped(u));
    }

    #[test]
    fn fault_stops_name_their_rvas_in_hex() {
        let island = StopReason::IslandFault { rva: 0x2a0 }.to_string();
        assert!(island.contains("patch at 0x2a0"), "{island}");
        let foreign = |tls_site| {
            StopReason::ForeignThread {
                rva: 0x1f0,
                tls_site,
            }
            .to_string()
        };
        let near = foreign(Some(0x1e0));
        assert!(
            near.contains("at 0x1f0") && near.contains("did not create"),
            "{near}"
        );
        assert!(near.contains("nearest TLS site 0x1e0"), "{near}");
        assert!(foreign(None).contains("no TLS site before it"));
        let exception = StopReason::TitleException {
            code: 0xc000_0005,
            at: 0x1_4000_100f,
        }
        .to_string();
        assert!(
            exception.contains("0xc0000005 at 0x14000100f"),
            "{exception}"
        );
    }
}
