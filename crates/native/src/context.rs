//! What a host function may know about the run calling it: the title's
//! image base and the run's hatch tally. A host function has no argument
//! for them (it has the console function's signature), so the title thread
//! holds the run's context in a thread-local while its run lasts.
//!
//! The context also builds the title's own threads (`CreateThread`): each
//! gets the run's context, its TLS block and the TLS callbacks, as the main
//! title thread does.

use crate::entry;
use crate::run_end::{Outcome, RunEnd, StopReason};
use crate::tls::{self, ThreadTls};
use anaconda_loader::tls::Tls;
use anaconda_measure::HatchTally;
use anaconda_memory::GpuMemory;
use anaconda_scan::plan::TlsSlot;
use std::cell::Cell;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

/// The run a title thread belongs to.
#[derive(Debug)]
pub struct RunContext {
    /// Where the title's image is mapped: its module handle.
    pub base: u64,
    /// The run's escape hatch counts.
    pub hatches: Arc<HatchTally>,
    /// What a new title thread needs, when the run can start them.
    pub(crate) threads: Option<Arc<Threads>>,
    /// Where the title's GPU-visible commits go, when the run has a GPU.
    pub(crate) gpu: Option<Arc<dyn GpuMemory>>,
    /// The player's game folder the title's package drive maps to.
    pub(crate) game_dir: Option<Arc<Path>>,
}

/// What every title thread of a run shares.
#[derive(Debug)]
pub(crate) struct Threads {
    pub tls: Option<Tls>,
    pub slot: Option<TlsSlot>,
    /// Bytes of stack a thread reserves when the title asks for the default.
    pub stack: usize,
    /// Where a thread that stops the run reports it.
    pub end: Arc<RunEnd>,
}

/// `DLL_THREAD_ATTACH`: the reason a TLS callback gets as a thread starts.
const DLL_THREAD_ATTACH: u64 = 2;
/// `DLL_THREAD_DETACH`: the reason as a thread returns.
const DLL_THREAD_DETACH: u64 = 3;

impl RunContext {
    /// A run that starts no title threads: for host functions called
    /// outside a loaded title, as in their tests.
    pub fn new(base: u64, hatches: Arc<HatchTally>, gpu: Option<Arc<dyn GpuMemory>>) -> Self {
        RunContext {
            base,
            hatches,
            threads: None,
            gpu,
            game_dir: None,
        }
    }

    /// The stack a title thread reserves when it asks for the default, or
    /// `None` when this run starts no threads.
    pub fn default_stack(&self) -> Option<usize> {
        self.threads.as_ref().map(|t| t.stack)
    }

    /// This run, with its package drive served from `dir`.
    pub fn with_game_dir(mut self, dir: &Path) -> Self {
        self.game_dir = Some(Arc::from(dir));
        self
    }

    /// The game folder the title's files are served from, when set.
    pub fn game_dir(&self) -> Option<&Path> {
        self.game_dir.as_deref()
    }

    /// The run's GPU memory, or `None` when the run has no GPU.
    pub fn gpu(&self) -> Option<&dyn GpuMemory> {
        self.gpu.as_deref()
    }

    /// The body of a new title thread that calls `start(param)`, to run on
    /// a fresh OS thread (the caller makes it, so the console's creation
    /// flags apply). It runs in this run, with its own TLS block and the
    /// TLS callbacks around it, and returns the thread's exit code. A stop
    /// in it ends the run, as a stop on the main thread does.
    ///
    /// `None` when this run starts no threads.
    ///
    /// # Safety
    ///
    /// As [`entry::enter`]: `start` is title code, trusted to follow the
    /// Win64 ABI. The run's image must stay mapped while the thread runs.
    // shortcut: a thread still running when the run ends keeps running title
    // code; the title runner ends the process then. Join or stop them before
    // an image is ever unloaded in a live process.
    pub unsafe fn title_thread(
        &self,
        start: u64,
        param: u64,
    ) -> Option<impl FnOnce() -> u32 + Send + 'static> {
        let threads = Arc::clone(self.threads.as_ref()?);
        let (base, hatches, gpu) = (self.base, Arc::clone(&self.hatches), self.gpu.clone());
        let game_dir = self.game_dir.clone();
        Some(move || {
            let context = RunContext {
                base,
                hatches,
                threads: Some(Arc::clone(&threads)),
                gpu,
                game_dir,
            };
            let _current = Current::set(&context);
            let ran = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                let tls = threads.tls.as_ref();
                let _thread = threads.slot.map(|s| ThreadTls::install(base, tls, s));
                if let Some(t) = tls {
                    tls::run_callbacks(base, t, DLL_THREAD_ATTACH, &context.hatches)?;
                }
                let rax = entry::enter(start, [param, 0, 0])?;
                if let Some(t) = tls {
                    tls::run_callbacks(base, t, DLL_THREAD_DETACH, &context.hatches)?;
                }
                Ok::<u64, crate::run_end::Stop>(rax)
            }));
            match ran {
                // A thread's DWORD exit code is in eax.
                Ok(Ok(rax)) => rax as u32,
                Ok(Err(stop)) => {
                    // The run's end may not be reported while another
                    // title thread still runs (run 33), so say it here.
                    eprintln!("[native] a title thread {stop}");
                    threads.end.signal(stop.into());
                    0
                }
                Err(_) => {
                    threads.end.signal(Outcome::Stopped(StopReason::HostPanic(
                        "a title thread panicked outside title code".into(),
                    )));
                    0
                }
            }
        })
    }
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

/// Runs `f` with `context` as this thread's run ([`with_run`]), as on a
/// title thread: for tests of what a title call counts in its run.
pub fn with_current<R>(context: &RunContext, f: impl FnOnce() -> R) -> R {
    let _current = Current::set(context);
    f()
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
        let context = RunContext::new(0x1_4000_0000, Arc::new(HatchTally::new()), None);
        {
            let _current = Current::set(&context);
            assert_eq!(with_run(|r| r.base), Some(0x1_4000_0000));
        }
        assert!(with_run(|r| r.base).is_none());
    }

    #[test]
    fn a_run_without_threads_starts_none() {
        let context = RunContext::new(0, Arc::new(HatchTally::new()), None);
        assert_eq!(context.default_stack(), None);
        // SAFETY: no title code runs, as no body is made.
        assert!(unsafe { context.title_thread(0, 0) }.is_none());
    }
}
