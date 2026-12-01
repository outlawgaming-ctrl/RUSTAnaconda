//! The title's frame event: a counter that a vertical-blank source bumps
//! once a frame and title threads block on. Blocking only: a waiter sleeps
//! on a condition variable until the count passes what it last saw, and a
//! signal wakes threads only when one is waiting.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// The event was closed (the run is stopping): no more frames will come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

impl std::fmt::Display for Closed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the frame event was closed")
    }
}

impl std::error::Error for Closed {}

#[derive(Debug, Default)]
struct State {
    /// Frames signalled since the event was made.
    count: u64,
    /// Threads blocked in [`FrameEvent::wait_past`] now.
    waiters: u32,
    closed: bool,
}

/// One frame event, shared by the source that signals it and every thread
/// that waits on it.
#[derive(Debug, Default)]
pub struct FrameEvent {
    state: Mutex<State>,
    ready: Condvar,
    /// Tests block on it until a waiter has parked, instead of spinning.
    #[cfg(test)]
    parked: Condvar,
}

impl FrameEvent {
    /// An open event at count zero.
    pub fn new() -> FrameEvent {
        FrameEvent::default()
    }

    /// The counter only ever grows, so a waiter that panicked while holding
    /// the lock leaves it consistent: carry on with it.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One more frame: wakes every waiter, if any.
    pub fn signal(&self) {
        let mut s = self.lock();
        s.count += 1;
        if s.waiters > 0 {
            self.ready.notify_all();
        }
    }

    /// No more frames: every waiter, now and later, returns [`Closed`] once
    /// it has seen the last count.
    pub fn close(&self) {
        self.lock().closed = true;
        self.ready.notify_all();
    }

    /// Frames signalled so far.
    pub fn count(&self) -> u64 {
        self.lock().count
    }

    /// Blocks until more than `seen` frames were signalled and returns the
    /// count then; [`Closed`] when the event closed first.
    pub fn wait_past(&self, seen: u64) -> Result<u64, Closed> {
        let mut s = self.lock();
        while s.count <= seen && !s.closed {
            s.waiters += 1;
            #[cfg(test)]
            self.parked.notify_all();
            s = self.ready.wait(s).unwrap_or_else(PoisonError::into_inner);
            s.waiters -= 1;
        }
        if s.count > seen {
            Ok(s.count)
        } else {
            Err(Closed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    /// How long a test gives a woken thread to answer; a hang fails the
    /// test instead of stalling the run.
    const ANSWER: Duration = Duration::from_secs(10);

    /// Starts a thread waiting past `seen`, and returns once it is blocked.
    fn waiter(ev: &Arc<FrameEvent>, seen: u64) -> mpsc::Receiver<Result<u64, Closed>> {
        let (tx, rx) = mpsc::channel();
        let e = ev.clone();
        std::thread::spawn(move || tx.send(e.wait_past(seen)).unwrap());
        // Counted as a waiter only under the lock it then waits with, so
        // once counted it is parked on `ready`.
        let mut s = ev.lock();
        while s.waiters == 0 {
            s = ev.parked.wait(s).unwrap();
        }
        drop(s);
        rx
    }

    #[test]
    fn a_signal_wakes_a_blocked_waiter() {
        let ev = Arc::new(FrameEvent::new());
        let rx = waiter(&ev, 0);
        assert!(rx.try_recv().is_err(), "returned before a frame");
        ev.signal();
        assert_eq!(rx.recv_timeout(ANSWER).unwrap(), Ok(1));
        assert_eq!(ev.lock().waiters, 0);
    }

    #[test]
    fn a_frame_already_signalled_does_not_block() {
        let ev = FrameEvent::new();
        ev.signal();
        ev.signal();
        assert_eq!(ev.count(), 2);
        assert_eq!(ev.wait_past(0), Ok(2));
        assert_eq!(ev.wait_past(1), Ok(2));
    }

    #[test]
    fn close_wakes_waiters_and_refuses_later_waits() {
        let ev = Arc::new(FrameEvent::new());
        let rx = waiter(&ev, 0);
        ev.close();
        assert_eq!(rx.recv_timeout(ANSWER).unwrap(), Err(Closed));
        assert_eq!(ev.wait_past(0), Err(Closed));
        // A frame signalled before the close is still delivered.
        let ev = FrameEvent::new();
        ev.signal();
        ev.close();
        assert_eq!(ev.wait_past(0), Ok(1));
        assert_eq!(ev.wait_past(1), Err(Closed));
    }
}
