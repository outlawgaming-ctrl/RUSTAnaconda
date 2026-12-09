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
    /// [`UNFINISHED`], or the device's removal with the ring's dump, once
    /// whoever recorded the removal ([`Ring::dump_due`]). The
    /// ring is locked only to read it: the submitter locks it after every
    /// signal, so it never waits behind the log or the removal check.
    fn look(&self, now: Instant) {
        // SAFETY: the fence is live.
        let completed = unsafe { self.fence.GetCompletedValue() };
        // The fence reads removed once the device is; a removal already
        // recorded counts too, so the watch's last look always dumps.
        let removed = completed == FENCE_REMOVED || self.health.recorded().is_some();
        let (slow, late, suspect, dump) = {
            let mut ring = lock(&self.ring);
            if removed {
                (None, Vec::new(), true, ring.removed(now))
            } else {
                let slow = ring.finished(completed, now);
                let late = ring.late(now);
                let suspect = !late.is_empty();
                let dump = if suspect { ring.dump(now) } else { Vec::new() };
                (slow, late, suspect, dump)
            }
        };
        if let Some(slow) = slow {
            eprintln!("d3d12: {slow}");
        }
        for line in &late {
            eprintln!("d3d12: {line}");
        }
        // Dumped whichever path recorded the removal first: a fence wait
        // often sees it before the watch does (§12.4 step 61).
        if suspect
            && self.health.check("the GPU hang watch").is_some()
            && lock(&self.ring).dump_due()
        {
            eprintln!("d3d12: the device was removed; the last submissions:");
            for line in dump {
                eprintln!("d3d12:   {line}");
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
        self.wait_with(value, event, || {})
    }

    /// [`Timeline::wait`], running `before_block` each time the wait has
    /// asked the fence to signal `event` and is about to block on it. A
    /// test hook: it lets a test hold the GPU until the wait is pending,
    /// or has taken a stray wake, with no sleep or poll.
    fn wait_with(
        &self,
        value: u64,
        event: &mut Event,
        mut before_block: impl FnMut(),
    ) -> Result<(), String> {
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
                before_block();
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
            // A removed device finishes nothing more: nothing to watch. A
            // fence wait may have recorded the removal after this wake's
            // look: one more look dumps the ring then, and `dump_due`
            // keeps it to once (§12.4 step 61).
            s.look(Instant::now());
            return;
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::Timeline;
    use crate::gpu::context::{Adapter, AdapterKind, GpuContext};
    use crate::gpu::event::{Event, Waited};
    use crate::gpu::queue::Queue;
    use crate::watch::UNFINISHED;
    use anaconda_harness::require_gpu;
    use std::time::{Duration, Instant};
    use windows::Win32::Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE};
    use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, D3D12_FENCE_FLAG_NONE};
    use windows::Win32::System::Threading::GetCurrentProcess;

    pub(in crate::gpu) fn warp() -> Result<GpuContext, String> {
        GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)
    }

    /// The value a gate's fence is signalled to, to open it.
    const OPEN: u64 = 1;

    /// A fence the queue waits on, GPU side, before whatever is submitted
    /// next, signalled from the CPU: it holds that submission unfinished
    /// until the test opens it. Opened on drop too, so a failed test does
    /// not leave the context's release waiting on the GPU for ever (declare
    /// it after the context, so it drops first).
    pub(in crate::gpu) struct Gate {
        fence: ID3D12Fence,
    }

    impl Gate {
        pub(in crate::gpu) fn close(gpu: &GpuContext) -> Gate {
            // SAFETY: the device is live.
            let fence: ID3D12Fence =
                unsafe { gpu.device().CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let queue: &Queue = gpu.queue();
            // SAFETY: the queue and the fence are live. Queued from this
            // thread before the next submission is sent, so ahead of its
            // signal.
            unsafe { queue.raw().Wait(&fence, OPEN) }.unwrap();
            Gate { fence }
        }

        pub(in crate::gpu) fn open(&self) {
            // SAFETY: the fence is live.
            unsafe { self.fence.Signal(OPEN) }.unwrap();
        }
    }

    impl Drop for Gate {
        fn drop(&mut self) {
            // SAFETY: the fence is live. Opening twice changes nothing.
            let _ = unsafe { self.fence.Signal(OPEN) };
        }
    }

    /// The same kernel event as `event` under a handle of its own, to look
    /// at its state once `event` has closed its handle.
    fn twin(event: &Event) -> Event {
        let mut twin = HANDLE::default();
        // SAFETY: both process handles are this process's pseudo handle;
        // the source handle is live, and the copy is owned by the result.
        unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                event.handle(),
                GetCurrentProcess(),
                &mut twin,
                0,
                false,
                DUPLICATE_SAME_ACCESS,
            )
        }
        .unwrap();
        Event::from_owned(twin).unwrap()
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
            let gate = Gate::close(&gpu);
            let value = queue.submit(Vec::new()).unwrap().value;
            let mut blocks = 0;
            // The gate holds the fence below `value` until the wait has
            // asked for its signal and is about to block on it.
            queue
                .timeline()
                .wait_with(value, &mut event, || {
                    blocks += 1;
                    gate.open();
                })
                .unwrap();
            assert_eq!(blocks, 1, "pending once, woken by the fence");
            assert!(queue.timeline().completed() >= value);
            assert_eq!(event.awaiting(), None);
        }
        // No signal waits on the event for a later wait to take.
        assert_eq!(event.wait(Duration::ZERO), Ok(Waited::TimedOut));
    }

    #[test]
    fn a_stray_wake_does_not_end_a_wait_before_the_fence_reaches_its_value() {
        let gpu = require_gpu!(warp());
        let gate = Gate::close(&gpu);
        let timeline: &Timeline = gpu.queue().timeline();
        let value = gpu.queue().submit(Vec::new()).unwrap().value;
        let mut event = Event::new().unwrap();
        // Another thread signals the event while the gate holds the fence
        // below `value`: the wait's first block takes that signal.
        std::thread::scope(|s| s.spawn(|| event.set()).join())
            .unwrap()
            .unwrap();
        let mut seen = Vec::new();
        timeline
            .wait_with(value, &mut event, || {
                seen.push(timeline.completed());
                // Blocking again after the stray wake: only now may the
                // fence go on.
                if seen.len() == 2 {
                    gate.open();
                }
            })
            .unwrap();
        assert!(timeline.completed() >= value);
        assert_eq!(seen.len(), 2, "blocked again after the stray wake");
        assert!(seen.iter().all(|&c| c < value), "{seen:?} below {value}");
        assert_eq!(event.awaiting(), None, "the fence's signal was taken");
    }

    #[test]
    fn a_dropped_event_takes_the_fences_signal_before_it_closes() {
        let gpu = require_gpu!(warp());
        let queue = gpu.queue();
        let value = queue.submit(Vec::new()).unwrap().value;
        let mut event = Event::new().unwrap();
        event.signal_at(queue.timeline().fence(), value).unwrap();
        let twin = twin(&event);
        // Takes the fence's signal through the twin and puts it back: the
        // value is then reached and its signal is surely on the event, not
        // taken by a wait on `event` itself.
        assert_eq!(twin.wait(UNFINISHED), Ok(Waited::Signalled(0)));
        twin.set().unwrap();
        assert!(queue.timeline().completed() >= value);
        assert_eq!(event.awaiting(), Some(value));
        drop(event);
        // The drop returned having taken the signal: none is left behind.
        assert_eq!(twin.wait(Duration::ZERO), Ok(Waited::TimedOut));
    }
}
