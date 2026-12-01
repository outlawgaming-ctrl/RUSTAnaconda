//! A Win32 event owned and closed on drop, and blocking waits on events
//! (never a spin, coding rule 22).

use std::time::Duration;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_EVENT, WAIT_OBJECT_0, WAIT_TIMEOUT};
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
/// handed over), closed when dropped.
pub struct Event(HANDLE);

// SAFETY: an event handle may be waited on, signalled and closed from any
// thread; this type closes it once, on drop.
unsafe impl Send for Event {}
// SAFETY: as above: waits and SetEvent on one handle from several threads
// at once are allowed.
unsafe impl Sync for Event {}

impl Event {
    /// A new unsignalled auto-reset event.
    pub fn new() -> Result<Event, String> {
        // SAFETY: no attributes and no name; the handle is owned by the
        // returned value.
        unsafe { CreateEventW(None, false, false, None) }
            .map(Event)
            .map_err(|e| format!("cannot create an event: {e}"))
    }

    /// Takes ownership of `handle`, a waitable handle someone else made for
    /// the caller to close (a swapchain's frame latency object).
    pub fn from_owned(handle: HANDLE) -> Result<Event, String> {
        if handle.is_invalid() {
            return Err("no waitable handle".into());
        }
        Ok(Event(handle))
    }

    /// The raw handle, for D3D12 and DXGI calls that signal it.
    pub fn handle(&self) -> HANDLE {
        self.0
    }

    /// Signals the event.
    pub fn set(&self) -> Result<(), String> {
        // SAFETY: the handle is a live event owned by self.
        unsafe { SetEvent(self.0) }.map_err(|e| format!("cannot signal an event: {e}"))
    }

    /// Blocks until the event is signalled or `timeout` passes.
    pub fn wait(&self, timeout: Duration) -> Result<Waited, String> {
        wait_handles(&[self.0], timeout)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the handle is owned by self and closed only here. A
        // failure leaks one handle; nothing more can be done in a drop.
        let _ = unsafe { CloseHandle(self.0) };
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
