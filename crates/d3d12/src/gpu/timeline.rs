//! A queue's timeline fence: each submission signals the next value. Waits
//! block on an event (`SetEventOnCompletion`, then `WaitForSingleObject`),
//! never spin. A watch thread of its own blocks on the oldest unfinished
//! value the same way, with [`UNFINISHED`] as the timeout, and feeds the
//! hang watch ([`crate::watch::Ring`]): a submission the GPU has not
//! finished after that long is logged, and the device is checked for
//! removal. A timeout never lets a waiter go on (coding rule 21): waiters
//! keep waiting until the value is reached, the device is removed, or the
//! submitter failed, which they block on too (an event of its own), so a
//! failure ends every wait at once.
//!
//! Every event the fence is asked to signal awaits one value at a time and
//! stays open until that signal is taken ([`crate::fence_event`]): the
//! fence may signal it after its value already reads reached, and a closed
//! handle's value is the next one made in the process.

use super::context::Health;
use super::event::{wait_handles, wait_watched, Event, Waited};
use crate::fence_event::{Woken, FENCE_REMOVED};
use crate::watch::{Ring, UNFINISHED};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, D3D12_FENCE_FLAG_NONE};

/// How long the watch thread blocks when nothing is in flight: until a
/// submission or the stop, in effect forever.
const IDLE_WAIT: Duration = Duration::MAX;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the timeline, its users and its watch thread share.
struct Shared {
    fence: ID3D12Fence,
    health: Arc<Health>,
    ring: Mutex<Ring>,
    /// The highest value a submission was sent to signal.
    sent: Mutex<u64>,
    /// Why the submitter stopped signalling, once it has.
    failed: Mutex<Option<String>>,
    /// Signalled, for good, once `failed` is set: waiters block on it.
    failed_event: Event,
    /// Signalled for each submission noted, to wake an idle watch.
    submitted: Event,
    /// Signalled to stop the watch thread.
    stop: Event,
}

impl Shared {
    /// Notes what the fence reached by `now` in the ring and logs what is
    /// due: a new longest submission, one still unfinished after
    /// [`UNFINISHED`], or the device's removal with the ring's dump. The
    /// ring is locked only to read it: the submitter locks it after every
    /// signal, so it never waits behind the log or the removal check.
    fn look(&self, now: Instant) {
        // SAFETY: the fence is live.
        let completed = unsafe { self.fence.GetCompletedValue() };
        let (slow, late, suspect, dump) = {
            let mut ring = lock(&self.ring);
            let slow = ring.finished(completed, now);
            let late = ring.late(now);
            let suspect = completed == FENCE_REMOVED || !late.is_empty();
            let dump = if suspect { ring.dump(now) } else { Vec::new() };
            (slow, late, suspect, dump)
        };
        if let Some(slow) = slow {
            eprintln!("d3d12: {slow}");
        }
        for line in &late {
            eprintln!("d3d12: {line}");
        }
        if suspect {
            let first = self.health.recorded().is_none();
            if self.health.check("the GPU hang watch").is_some() && first {
                for line in dump {
                    eprintln!("d3d12:   {line}");
                }
            }
        }
    }
}

/// A timeline fence with its hang watch.
pub struct Timeline {
    shared: Arc<Shared>,
    watch: Option<JoinHandle<()>>,
}

impl Timeline {
    /// A timeline fence on `device`, at 0, and its watch thread named
    /// after `queue_name`.
    pub fn new(
        device: &ID3D12Device,
        health: Arc<Health>,
        queue_name: &str,
    ) -> Result<Timeline, String> {
        // SAFETY: device is live.
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .map_err(|e| format!("cannot create a fence: {e}"))?;
        let shared = Arc::new(Shared {
            fence,
            health,
            ring: Mutex::new(Ring::default()),
            sent: Mutex::new(0),
            failed: Mutex::new(None),
            failed_event: Event::manual()?,
            submitted: Event::new()?,
            stop: Event::new()?,
        });
        let s = shared.clone();
        let watch = std::thread::Builder::new()
            .name(format!("d3d12 {queue_name} watch"))
            .spawn(move || watch(&s))
            .map_err(|e| format!("cannot start the GPU hang watch: {e}"))?;
        Ok(Timeline {
            shared,
            watch: Some(watch),
        })
    }

    /// The fence, for the submitter to signal.
    pub fn fence(&self) -> &ID3D12Fence {
        &self.shared.fence
    }

    /// The value the GPU has reached.
    pub fn completed(&self) -> u64 {
        // SAFETY: the fence is live.
        unsafe { self.shared.fence.GetCompletedValue() }
    }

    /// The highest value a submission was sent to signal.
    pub fn sent(&self) -> u64 {
        *lock(&self.shared.sent)
    }

    /// A submission was sent to signal `value` (values only grow).
    pub(crate) fn sending(&self, value: u64) {
        let mut sent = lock(&self.shared.sent);
        *sent = (*sent).max(value);
    }

    /// The submitter signalled `value` after `lists` command lists: the
    /// hang watch times it from now.
    pub(crate) fn signalled(&self, value: u64, lists: usize) -> Result<(), String> {
        lock(&self.shared.ring).submitted(value, Instant::now(), lists);
        self.shared.submitted.set()
    }

    /// The submitter can no longer signal: every waiter stops with `why`.
    pub(crate) fn fail(&self, why: String) {
        lock(&self.shared.failed).get_or_insert(why);
        // Ends every wait, now and later; a failure to signal leaves the
        // waiters to their removal check each UNFINISHED, logged.
        if let Err(e) = self.shared.failed_event.set() {
            eprintln!("d3d12: cannot wake the fence's waiters: {e}");
        }
        // Wakes the watch so it looks at once.
        let _ = self.shared.submitted.set();
    }

    /// Blocks until the GPU reaches `value`, on `event` (the caller's own,
    /// so waiters on several threads never share one). An error when the
    /// value was never sent, the device was removed or the submitter
    /// failed; `event` then may still await the value, and refuses another
    /// until its signal is taken.
    pub fn wait(&self, value: u64, event: &mut Event) -> Result<(), String> {
        let sent = self.sent();
        if value > sent {
            return Err(format!(
                "fence value {value} waited on but only {sent} was sent: it would never come"
            ));
        }
        if self.completed() < value {
            event.signal_at(&self.shared.fence, value)?;
            const FAILED: usize = 1;
            let handles = [event.handle(), self.shared.failed_event.handle()];
            loop {
                // The watch thread logs the late submission; this waiter
                // keeps waiting unless the GPU cannot come.
                let woken = wait_watched(&handles, UNFINISHED, || {
                    match self.shared.health.check("a fence wait") {
                        Some(r) => Err(r.to_string()),
                        None => Ok(()),
                    }
                })?;
                if woken == FAILED {
                    let why = lock(&self.shared.failed).clone();
                    return Err(why.unwrap_or_else(|| "the submitter failed".into()));
                }
                // Only the fence reaching the value ends the wait: a stray
                // signal must not let the caller free what the GPU reads.
                if event.woken() == Woken::Reached {
                    break;
                }
                eprintln!(
                    "d3d12: a wait for fence value {value} was woken at {}: waiting on",
                    self.completed()
                );
            }
        }
        if self.completed() == FENCE_REMOVED {
            let why = self.shared.health.check("a fence wait");
            return Err(why.map_or("the fence reads removed".into(), |r| r.to_string()));
        }
        Ok(())
    }
}

impl Drop for Timeline {
    fn drop(&mut self) {
        if self.shared.stop.set().is_ok() {
            if let Some(t) = self.watch.take() {
                let _ = t.join();
            }
        }
    }
}

/// The watch thread: blocks on the oldest unfinished value with
/// [`UNFINISHED`] as the timeout, or, with nothing in flight, on the next
/// submission; looks at the fence after each wake.
fn watch(s: &Shared) {
    // Dropped on return only once the fence's signal on it is taken.
    let Ok(mut reached) = Event::new() else {
        eprintln!("d3d12: no GPU hang watch: cannot create its event");
        return;
    };
    loop {
        let oldest = lock(&s.ring).oldest_unfinished();
        let waited = match oldest {
            Some(value) => {
                // Asked once per value: one asked for before, finished or
                // not, is still to be taken first.
                if reached.awaiting().is_none() {
                    if let Err(e) = reached.signal_at(&s.fence, value) {
                        eprintln!("d3d12: the GPU hang watch stops: {e}");
                        return;
                    }
                }
                wait_handles(&[reached.handle(), s.stop.handle()], UNFINISHED)
            }
            None => wait_handles(&[s.submitted.handle(), s.stop.handle()], IDLE_WAIT),
        };
        const STOP: usize = 1;
        match waited {
            Ok(Waited::Signalled(STOP)) => return,
            Ok(Waited::Signalled(_)) => {
                // Either event: `submitted` takes no fence signal, and a
                // stray wake of `reached` leaves its value awaited.
                if oldest.is_some() {
                    reached.woken();
                }
                s.look(Instant::now());
            }
            Ok(Waited::TimedOut) => s.look(Instant::now()),
            Err(e) => {
                eprintln!("d3d12: the GPU hang watch stops: {e}");
                return;
            }
        }
        if s.health.recorded().is_some() {
            // A removed device finishes nothing more: nothing to watch.
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::context::{Adapter, AdapterKind, GpuContext};
    use crate::gpu::event::{Event, Waited};
    use crate::watch::UNFINISHED;
    use anaconda_harness::require_gpu;
    use std::time::{Duration, Instant};

    fn warp() -> Result<GpuContext, String> {
        GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
    }

    #[test]
    fn a_failed_submitter_ends_a_wait_at_once_not_at_a_timeout() {
        let gpu = require_gpu!(warp());
        let timeline = gpu.queue().timeline();
        // A value sent but never to be signalled: the submitter failed.
        let never = timeline.sent() + 1;
        timeline.sending(never);
        timeline.fail("the test's submitter failed".into());
        let started = Instant::now();
        let e = timeline
            .wait(never, &mut Event::new().unwrap())
            .unwrap_err();
        assert!(e.contains("the test's submitter failed"), "{e}");
        // Blocked on the failure's event, not woken by a timeout to see it.
        assert!(started.elapsed() < UNFINISHED, "{:?}", started.elapsed());
        // And it stays failed for every later wait.
        assert!(timeline.wait(never, &mut Event::new().unwrap()).is_err());
    }

    #[test]
    fn an_event_still_awaiting_a_value_is_not_asked_for_another() {
        let gpu = require_gpu!(warp());
        let timeline = gpu.queue().timeline();
        let never = timeline.sent() + 1;
        timeline.sending(never);
        timeline.fail("the test's submitter failed".into());
        let mut event = Event::new().unwrap();
        assert!(timeline.wait(never, &mut event).is_err());
        // The fence may still signal it at `never`: it keeps that value,
        // and is dropped open, so no later handle gets that signal.
        assert_eq!(event.awaiting(), Some(never));
        let e = timeline.wait(never, &mut event).unwrap_err();
        assert!(e.contains(&format!("awaiting fence value {never}")), "{e}");
    }

    #[test]
    fn a_wait_takes_the_fences_signal_and_leaves_none_behind() {
        let gpu = require_gpu!(warp());
        let queue = gpu.queue();
        let mut event = Event::new().unwrap();
        for _ in 0..3 {
            let value = queue.submit(Vec::new()).unwrap().value;
            queue.timeline().wait(value, &mut event).unwrap();
            assert!(queue.timeline().completed() >= value);
            assert_eq!(event.awaiting(), None);
        }
        // No signal waits on the event for a later wait to take.
        assert_eq!(event.wait(Duration::ZERO), Ok(Waited::TimedOut));
    }
}
