//! A Win32 event owned and closed on drop, and blocking waits on events
//! (never a spin, coding rule 22).
//!
//! An event a fence was asked to signal is closed only once that signal
//! can no longer reach it ([`crate::fence_event`]): the fence keeps the
//! raw handle value, which Win32 reuses for the next handle made in the
//! process as soon as it is closed.

use crate::fence_event::{Registration, Release, Woken};
use crate::watch::UNFINISHED;
use std::time::Duration;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_EVENT, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{
    CreateEventW, SetEvent, WaitForMultipleObjects, WaitForSingleObject,
};

/// How a wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waited {
    /// The handle at this index of those waited on was signalled.
    Signalled(usize),
    /// The timeout passed first.
    TimedOut,
}

/// An owned waitable handle (an auto-reset event this crate made, or one
/// handed over), closed when dropped once no fence signal can still reach
/// it.
pub struct Event {
    handle: HANDLE,
    /// The fence asked to signal it, while its signal may still come.
    fence: Option<ID3D12Fence>,
    registration: Registration,
}

// SAFETY: an event handle may be waited on, signalled and closed from any
// thread, and a fence may be read from any thread; this type closes the
// handle once, on drop.
unsafe impl Send for Event {}
// SAFETY: as above: waits and SetEvent on one handle from several threads
// at once are allowed; the registration changes only through `&mut`.
unsafe impl Sync for Event {}

impl Event {
    /// A new unsignalled auto-reset event: one wait takes each signal.
    pub fn new() -> Result<Event, String> {
        Event::create(false)
    }

    /// A new unsignalled manual-reset event: once signalled, every wait on
    /// it, now or later, ends at once (a state that never ends, such as a
    /// failure).
    pub fn manual() -> Result<Event, String> {
        Event::create(true)
    }

    fn create(manual_reset: bool) -> Result<Event, String> {
        // SAFETY: no attributes and no name; the handle is owned by the
        // returned value.
        unsafe { CreateEventW(None, manual_reset, false, None) }
            .map(Event::owning)
            .map_err(|e| format!("cannot create an event: {e}"))
    }

    fn owning(handle: HANDLE) -> Event {
        Event {
            handle,
            fence: None,
            registration: Registration::default(),
        }
    }

    /// Takes ownership of `handle`, a waitable handle someone else made for
    /// the caller to close (a swapchain's frame latency object).
    pub fn from_owned(handle: HANDLE) -> Result<Event, String> {
        if handle.is_invalid() {
            return Err("no waitable handle".into());
        }
        Ok(Event::owning(handle))
    }

    /// The raw handle, for waits and for DXGI calls that signal it. A fence
    /// is asked to signal it only through [`Event::signal_at`].
    pub fn handle(&self) -> HANDLE {
        self.handle
    }

    /// Asks `fence` to signal this (auto-reset) event once it reaches
    /// `value`. One value at a time: the wait that takes the signal tells
    /// [`Event::woken`], and until then the event stays open even when
    /// dropped.
    pub fn signal_at(&mut self, fence: &ID3D12Fence, value: u64) -> Result<(), String> {
        self.registration.register(value)?;
        // SAFETY: the fence and the handle are live, and the handle stays
        // open until the fence's signal is taken (see Drop).
        if let Err(e) = unsafe { fence.SetEventOnCompletion(value, self.handle) } {
            self.registration.refused();
            return Err(format!("cannot wait on fence value {value}: {e}"));
        }
        self.fence = Some(fence.clone());
        Ok(())
    }

    /// The fence value [`Event::signal_at`] asked for, while its signal may
    /// still come.
    pub fn awaiting(&self) -> Option<u64> {
        self.registration.awaiting()
    }

    /// A wait just took a signal on this event: whether it was the fence's.
    pub fn woken(&mut self) -> Woken {
        let completed = self.completed();
        let woken = self.registration.woken(completed);
        if woken == Woken::Reached {
            self.fence = None;
        }
        woken
    }

    /// What the fence asked to signal this event reads (0 when none was).
    fn completed(&self) -> u64 {
        // SAFETY: the fence is live (held here).
        self.fence
            .as_ref()
            .map_or(0, |f| unsafe { f.GetCompletedValue() })
    }

    /// Signals the event.
    pub fn set(&self) -> Result<(), String> {
        // SAFETY: the handle is a live event owned by self.
        unsafe { SetEvent(self.handle) }.map_err(|e| format!("cannot signal an event: {e}"))
    }

    /// Blocks until the event is signalled or `timeout` passes.
    pub fn wait(&self, timeout: Duration) -> Result<Waited, String> {
        wait_handles(&[self.handle], timeout)
    }

    /// Blocks until the fence's signal, which surely comes, is taken.
    /// An error when the device is removed first: its signal may never
    /// come.
    fn drain(&mut self) -> Result<(), String> {
        let value = self.awaiting().unwrap_or_default();
        loop {
            wait_watched(&[self.handle], UNFINISHED, || {
                match self.registration.release(self.completed()) {
                    Release::KeepOpen => Err(format!(
                        "the fence will not signal value {value}: the device was removed"
                    )),
                    _ => {
                        eprintln!("d3d12: still waiting for fence value {value}'s signal");
                        Ok(())
                    }
                }
            })?;
            if self.woken() == Woken::Reached {
                return Ok(());
            }
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        let release = self.registration.release(self.completed());
        let closable = match release {
            Release::Close => true,
            Release::Drain => self
                .drain()
                .map_err(|e| eprintln!("d3d12: an event stays open: {e}"))
                .is_ok(),
            Release::KeepOpen => {
                let value = self.awaiting().unwrap_or_default();
                eprintln!(
                    "d3d12: an event stays open: fence value {value} may still signal it \
                     (one handle, never reused)"
                );
                false
            }
        };
        if closable {
            // SAFETY: the handle is owned by self and closed only here, and
            // no fence signal can reach it any more. A failure leaks one
            // handle; nothing more can be done in a drop.
            let _ = unsafe { CloseHandle(self.handle) };
        }
    }
}

/// Whole milliseconds of `timeout` for a Win32 wait, below `INFINITE`.
fn millis(timeout: Duration) -> u32 {
    const LONGEST_FINITE_MS: u32 = u32::MAX - 1;
    u32::try_from(timeout.as_millis()).map_or(LONGEST_FINITE_MS, |ms| ms.min(LONGEST_FINITE_MS))
}

/// Blocks until one of `handles` is signalled or `timeout` passes.
pub fn wait_handles(handles: &[HANDLE], timeout: Duration) -> Result<Waited, String> {
    let ms = millis(timeout);
    // SAFETY: every handle is a live waitable handle its owner keeps open
    // for the call.
    let got: WAIT_EVENT = unsafe {
        match handles {
            [one] => WaitForSingleObject(*one, ms),
            many => WaitForMultipleObjects(many, false, ms),
        }
    };
    if got == WAIT_TIMEOUT {
        return Ok(Waited::TimedOut);
    }
    let index = got.0.wrapping_sub(WAIT_OBJECT_0.0) as usize;
    if index < handles.len() {
        return Ok(Waited::Signalled(index));
    }
    Err(format!(
        "wait on {} handle(s) failed ({:#x}): {}",
        handles.len(),
        got.0,
        windows::core::Error::from_win32()
    ))
}

/// Blocks until one of `handles` is signalled and returns its index. A
/// timeout never ends the wait (coding rule 21: one that let the caller go
/// on would hide what stalled it): every `period` without a signal,
/// `on_late` runs, to log or to check that what is awaited can still come,
/// and its error ends the wait instead.
pub fn wait_watched(
    handles: &[HANDLE],
    period: Duration,
    mut on_late: impl FnMut() -> Result<(), String>,
) -> Result<usize, String> {
    loop {
        match wait_handles(handles, period)? {
            Waited::Signalled(index) => return Ok(index),
            Waited::TimedOut => on_late()?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A period short enough for tests to wait through several.
    const SHORT: Duration = Duration::from_millis(5);

    #[test]
    fn a_watched_wait_outlasts_its_timeouts_until_signalled() {
        let event = Event::new().unwrap();
        let mut late = 0;
        let got = wait_watched(&[event.handle()], SHORT, || {
            late += 1;
            // Signalled only after two timeouts, which did not end the wait.
            if late == 2 {
                event.set()?;
            }
            Ok(())
        });
        assert_eq!(got, Ok(0));
        assert_eq!(late, 2);
    }

    #[test]
    fn a_watched_wait_ends_when_the_late_check_fails() {
        let event = Event::new().unwrap();
        let got = wait_watched(&[event.handle()], SHORT, || Err("removed".into()));
        assert_eq!(got, Err("removed".into()));
    }

    #[test]
    fn a_watched_wait_names_the_handle_signalled() {
        let (first, second) = (Event::new().unwrap(), Event::manual().unwrap());
        second.set().unwrap();
        let handles = [first.handle(), second.handle()];
        let never_late = || -> Result<(), String> { panic!("signalled already") };
        assert_eq!(wait_watched(&handles, SHORT, never_late), Ok(1));
        // A manual-reset event stays signalled for every later wait.
        assert_eq!(wait_watched(&handles, SHORT, never_late), Ok(1));
        first.set().unwrap();
        assert_eq!(wait_watched(&handles, SHORT, never_late), Ok(0));
        // An auto-reset one was taken by that wait.
        assert_eq!(second.wait(SHORT), Ok(Waited::Signalled(0)));
        assert_eq!(first.wait(SHORT), Ok(Waited::TimedOut));
    }
}
