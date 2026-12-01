//! A queue's timeline fence: each submission signals the next value. Waits
//! block on an event (`SetEventOnCompletion`, then `WaitForSingleObject`),
//! never spin. A watch thread of its own blocks on the oldest unfinished
//! value the same way, with [`UNFINISHED`] as the timeout, and feeds the
//! hang watch ([`crate::watch::Ring`]): a submission the GPU has not
//! finished after that long is logged, and the device is checked for
//! removal. A timeout never lets a waiter go on (coding rule 21): waiters
//! keep waiting until the value is reached, the device is removed, or the
//! submitter failed.

use super::context::Health;
use super::event::{wait_handles, Event, Waited};
use crate::watch::{Ring, UNFINISHED};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, D3D12_FENCE_FLAG_NONE};

/// The value a fence reads once its device is removed.
const REMOVED_VALUE: u64 = u64::MAX;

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
    /// Signalled for each submission noted, to wake an idle watch.
    submitted: Event,
    /// Signalled to stop the watch thread.
    stop: Event,
}

impl Shared {
    /// Notes what the fence reached by `now` in the ring and logs what is
    /// due: a new longest submission, one still unfinished after
    /// [`UNFINISHED`], or the device's removal with the ring's dump.
    fn look(&self, now: Instant) {
        // SAFETY: the fence is live.
        let completed = unsafe { self.fence.GetCompletedValue() };
        let mut ring = lock(&self.ring);
        if let Some(slow) = ring.finished(completed, now) {
            eprintln!("d3d12: {slow}");
        }
        let late = ring.late(now);
        for line in &late {
            eprintln!("d3d12: {line}");
        }
        if completed == REMOVED_VALUE || !late.is_empty() {
            let first = self.health.recorded().is_none();
            if self.health.check("the GPU hang watch").is_some() && first {
                for line in ring.dump(now) {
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
        // Wake the watch so it looks at once; waiters see the failure at
        // their next timeout.
        let _ = self.shared.submitted.set();
    }

    /// Blocks until the GPU reaches `value`, on `event` (the caller's own,
    /// so waiters on several threads never share one). An error when the
    /// value was never sent, the device was removed or the submitter
    /// failed.
    pub fn wait(&self, value: u64, event: &Event) -> Result<(), String> {
        let sent = self.sent();
        if value > sent {
            return Err(format!(
                "fence value {value} waited on but only {sent} was sent: it would never come"
            ));
        }
        if self.completed() < value {
            // SAFETY: the fence and the event are live; the event stays
            // open until this function returns.
            unsafe {
                self.shared
                    .fence
                    .SetEventOnCompletion(value, event.handle())
            }
            .map_err(|e| format!("cannot wait on fence value {value}: {e}"))?;
            while event.wait(UNFINISHED)? == Waited::TimedOut {
                // The watch thread logs the late submission; this waiter
                // keeps waiting unless the GPU cannot come.
                if let Some(r) = self.shared.health.check("a fence wait") {
                    return Err(r.to_string());
                }
                if let Some(why) = lock(&self.shared.failed).clone() {
                    return Err(why);
                }
            }
        }
        if self.completed() == REMOVED_VALUE {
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
    let Ok(reached) = Event::new() else {
        eprintln!("d3d12: no GPU hang watch: cannot create its event");
        return;
    };
    loop {
        let oldest = lock(&s.ring).oldest_unfinished();
        let waited = match oldest {
            Some(value) => {
                // SAFETY: the fence and event are live while this thread
                // runs.
                if let Err(e) = unsafe { s.fence.SetEventOnCompletion(value, reached.handle()) } {
                    eprintln!("d3d12: the GPU hang watch stops: {e}");
                    return;
                }
                wait_handles(&[reached.handle(), s.stop.handle()], UNFINISHED)
            }
            None => wait_handles(&[s.submitted.handle(), s.stop.handle()], IDLE_WAIT),
        };
        const STOP: usize = 1;
        match waited {
            Ok(Waited::Signalled(STOP)) => return,
            Ok(_) => s.look(Instant::now()),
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
