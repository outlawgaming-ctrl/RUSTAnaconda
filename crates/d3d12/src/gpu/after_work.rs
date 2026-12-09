//! The thread that makes what must wait for the host GPU's work
//! (docs/shader-draw-form.md §9.6, §12.4 step 23): the title's value
//! writes, timestamps and fence signals of an execute, and the signals it
//! queues after one. Each waits for the value the queue's timeline was last
//! sent when it came, on an event of the thread's own (never a spin), and
//! they are made in the order they came ([`Completions`]).

use super::context::GpuContext;
use super::event::Event;
use crate::completions::Completions;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

/// Something made once the GPU work submitted before it has run.
pub type Action = Box<dyn FnOnce() + Send>;

/// The held actions and the thread that makes them.
pub struct AfterWork {
    gpu: Arc<GpuContext>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// What the callers and the thread share.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// Told when an action is held, actions are made, or the thread is to
    /// stop or has ended.
    changed: Condvar,
}

#[derive(Default)]
struct State {
    held: Completions<Action>,
    /// The thread is to end once nothing is held.
    stop: bool,
    /// The thread has ended: an action is then made at once, as before
    /// this thread, and nothing waits for it.
    ended: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // An action that panicked leaves the state whole: it was taken
        // before it ran.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Marks the thread ended when it returns or unwinds, so no caller waits
/// for it forever.
struct Ended<'a>(&'a Shared);

impl Drop for Ended<'_> {
    fn drop(&mut self) {
        self.0.lock().ended = true;
        self.0.changed.notify_all();
    }
}

impl AfterWork {
    /// The thread for the work on `gpu`'s queue.
    pub fn new(gpu: Arc<GpuContext>) -> Result<AfterWork, String> {
        let shared = Arc::new(Shared::default());
        let mut event = Event::new()?;
        let (g, s) = (gpu.clone(), shared.clone());
        let thread = std::thread::Builder::new()
            .name("d3d12 after work".into())
            .spawn(move || make_in_order(&g, &s, &mut event))
            .map_err(|e| format!("cannot start the after-work thread: {e}"))?;
        Ok(AfterWork {
            gpu,
            shared,
            thread: Some(thread),
        })
    }

    /// Makes `action`, which writes the title bytes `writes` names as
    /// (address, bytes), once the GPU has run every submission sent to the
    /// queue so far, after every action held before it: at once when
    /// nothing is held and the GPU has run all of it already.
    pub fn push(&self, writes: &[(u64, u64)], action: Action) {
        let mut state = self.shared.lock();
        if state.ended {
            drop(state);
            action();
            return;
        }
        // Read under the lock, so a later push never takes a lower value.
        let timeline = self.gpu.queue().timeline();
        let after = timeline.sent();
        if state.held.next().is_none() && timeline.completed() >= after {
            // Under the lock, as the thread makes its actions, so every
            // action before this one is made already: the order holds.
            action();
            return;
        }
        state.held.push(after, writes.to_vec(), action);
        drop(state);
        self.shared.changed.notify_all();
    }

    /// Blocks until every action held when it is called has been made.
    /// Whether it had to block.
    pub fn finish(&self) -> bool {
        self.finish_through(|held| Some(held.pushed()))
    }

    /// Blocks until every held action that writes into the pages the `len`
    /// bytes at `address` touch has been made, with every action before it:
    /// a free of those pages waits for no other (docs/shader-draw-form.md §12.4 step
    /// 62). A `len` of 0 finishes everything, as [`AfterWork::finish`].
    /// Whether it had to block.
    pub fn finish_over(&self, address: u64, len: u64) -> bool {
        self.finish_through(|held| held.last_over(address, len))
    }

    /// Blocks until the action whose ticket `ticket` reads off the held
    /// actions has been taken; at once when it names none. Whether it had
    /// to block.
    fn finish_through(&self, ticket: impl FnOnce(&Completions<Action>) -> Option<u64>) -> bool {
        let mut state = self.shared.lock();
        let Some(ticket) = ticket(&state.held) else {
            return false;
        };
        let mut waited = false;
        while !state.held.taken_through(ticket) && !state.ended {
            waited = true;
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        waited
    }
}

impl Drop for AfterWork {
    fn drop(&mut self) {
        // The thread makes what is held, then ends.
        self.shared.lock().stop = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The thread: waits for the oldest held action's value, makes every
/// action the GPU has passed, in order, and ends when told to once nothing
/// is held. After a failed wait the GPU's work is not coming (a removed
/// device, a dead submitter): the actions are made at once from then on,
/// as an execute made them before this thread, so the title is not left
/// waiting on a value that never comes.
fn make_in_order(gpu: &GpuContext, shared: &Shared, event: &mut Event) {
    let _ended = Ended(shared);
    let mut failed = false;
    let mut state = shared.lock();
    loop {
        let Some(after) = state.held.next() else {
            if state.stop {
                return;
            }
            state = shared
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            continue;
        };
        drop(state);
        let mut reached = after;
        if !failed {
            if let Err(e) = gpu.queue().timeline().wait(after, event) {
                eprintln!("[graphics] after work: {e}; title writes are made unwaited from now");
                failed = true;
            }
        }
        if failed {
            reached = u64::MAX;
        }
        state = shared.lock();
        // Made under the lock, so `finish` sees them made once taken.
        for action in state.held.take_passed(reached) {
            action();
        }
        shared.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::AfterWork;
    use crate::gpu::timeline::tests::{warp, Gate};
    use anaconda_harness::require_gpu;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// What this proves (docs/shader-draw-form.md §12.4 step 62): while the
    /// GPU has not run the work an action follows, a finish over other
    /// pages returns at once and leaves the action held, and a finish over
    /// its page waits for it.
    #[test]
    fn a_finish_over_other_pages_does_not_wait_for_a_held_write() {
        let gpu = Arc::new(require_gpu!(warp()));
        let after_work = AfterWork::new(gpu.clone()).unwrap();
        let gate = Gate::close(&gpu);
        gpu.queue().submit(Vec::new()).unwrap();
        let made = Arc::new(AtomicBool::new(false));
        let seen = made.clone();
        after_work.push(
            &[(0x1_0008, 8)],
            Box::new(move || seen.store(true, Ordering::SeqCst)),
        );
        let other_page = after_work.finish_over(0x2_0000, 0x1000);
        let made_before_open = made.load(Ordering::SeqCst);
        gate.open();
        // Whether this one blocks depends on how soon the thread sees the
        // gate open; either way the write is made before it returns.
        after_work.finish_over(0x1_0000, 4);
        assert!(!other_page, "other pages: no wait");
        assert!(!made_before_open, "the gate holds the work");
        assert!(
            made.load(Ordering::SeqCst),
            "made before its page's finish returns"
        );
    }
}
