//! What a host function may know about the run calling it: the title's
//! image base and the run's hatch tally. A host function has no argument
//! for them (it has the console function's signature), so the title thread
//! holds the run's context in a thread-local while its run lasts.

use anaconda_measure::HatchTally;
use std::cell::Cell;
use std::ptr;
use std::sync::Arc;

/// The run a title thread belongs to.
#[derive(Debug)]
pub struct RunContext {
    /// Where the title's image is mapped: its module handle.
    pub base: u64,
    /// The run's escape hatch counts.
    pub hatches: Arc<HatchTally>,
}

thread_local! {
    /// This thread's run, or null outside one. A thread-local, not a
    /// global: each title thread belongs to one run, and host functions
    /// reach it with no argument to carry it.
    static CURRENT: Cell<*const RunContext> = const { Cell::new(ptr::null()) };
}

/// Calls `f` with this thread's run, or returns `None` when the thread is
/// in no run.
pub fn with_run<R>(f: impl FnOnce(&RunContext) -> R) -> Option<R> {
    let current = CURRENT.with(Cell::get);
    // SAFETY: a non-null pointer is a context `Current` keeps alive.
    (!current.is_null()).then(|| f(unsafe { &*current }))
}

/// Makes a context this thread's run until dropped.
pub(crate) struct Current<'a> {
    outer: *const RunContext,
    _context: std::marker::PhantomData<&'a RunContext>,
}

impl<'a> Current<'a> {
    pub(crate) fn set(context: &'a RunContext) -> Current<'a> {
        Current {
            outer: CURRENT.with(|c| c.replace(context)),
            _context: std::marker::PhantomData,
        }
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.outer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_run_is_known_only_while_it_is_current() {
        assert!(with_run(|r| r.base).is_none());
        let context = RunContext {
            base: 0x1_4000_0000,
            hatches: Arc::new(HatchTally::new()),
        };
        {
            let _current = Current::set(&context);
            assert_eq!(with_run(|r| r.base), Some(0x1_4000_0000));
        }
        assert!(with_run(|r| r.base).is_none());
    }
}
