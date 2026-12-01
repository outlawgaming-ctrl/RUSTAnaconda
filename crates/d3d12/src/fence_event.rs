//! The bookkeeping of an event a fence was asked to signal
//! (`SetEventOnCompletion`). Pure logic, tested headless; the D3D12 event
//! ([`crate::gpu::event`] on Windows) keeps one per handle.
//!
//! The fence keeps the raw handle value, not a reference to the event, and
//! may call `SetEvent` on it some time after its completed value already
//! reads past the value asked for. Win32 hands a closed handle's value to
//! the next handle made in the process at once, so an event closed while a
//! signal on it may still come lets that signal wake whatever another
//! thread just made: a waiter that then frees memory the GPU still reads.
//! So an event is asked for at most one value at a time, the wake that
//! takes the signal is noted, and an event whose signal may still come is
//! not closed until the signal is taken, or ever when it may not come.

/// The value a fence reads once its device is removed.
pub const FENCE_REMOVED: u64 = u64::MAX;

/// What one event awaits from a fence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Registration {
    /// The value the fence was asked to signal the event at, until a wake
    /// takes that signal.
    awaiting: Option<u64>,
}

/// What a wake on the event was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Woken {
    /// The fence reached the value awaited: its signal was taken.
    Reached,
    /// The fence has not reached the value awaited, or none was: the signal
    /// came from elsewhere, and the fence's own may still come.
    Stray,
}

/// What may be done with the event's handle when it is released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// No signal can come: close it.
    Close,
    /// The fence reached the value awaited, so its signal comes, if it has
    /// not already: block until it is taken, then close.
    Drain,
    /// The signal may come or may never come (the value is unreached, or
    /// the device was removed): leave the handle open for good, so its
    /// value is never reused.
    KeepOpen,
}

impl Registration {
    /// The value awaited, if a signal from the fence may still come.
    pub fn awaiting(&self) -> Option<u64> {
        self.awaiting
    }

    /// The fence is about to be asked to signal the event at `value`. An
    /// error when it awaits a value already: two signals for one wait would
    /// leave one behind for the next.
    pub fn register(&mut self, value: u64) -> Result<(), String> {
        if let Some(earlier) = self.awaiting {
            return Err(format!(
                "an event awaiting fence value {earlier} was asked for {value} too"
            ));
        }
        self.awaiting = Some(value);
        Ok(())
    }

    /// The fence refused to signal the event: nothing is awaited.
    pub fn refused(&mut self) {
        self.awaiting = None;
    }

    /// A wait on the event ended with it signalled, the fence reading
    /// `completed`.
    pub fn woken(&mut self, completed: u64) -> Woken {
        match self.awaiting {
            Some(value) if completed >= value => {
                self.awaiting = None;
                Woken::Reached
            }
            _ => Woken::Stray,
        }
    }

    /// What to do with the handle on release, the fence reading
    /// `completed`.
    pub fn release(&self, completed: u64) -> Release {
        match self.awaiting {
            None => Release::Close,
            // A removed device's fence may never fire what it was asked.
            Some(_) if completed == FENCE_REMOVED => Release::KeepOpen,
            Some(value) if completed >= value => Release::Drain,
            Some(_) => Release::KeepOpen,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unused_event_is_closed() {
        let r = Registration::default();
        assert_eq!(r.awaiting(), None);
        assert_eq!(r.release(0), Release::Close);
    }

    #[test]
    fn a_wake_once_the_value_is_reached_takes_the_signal() {
        let mut r = Registration::default();
        r.register(5).unwrap();
        assert_eq!(r.awaiting(), Some(5));
        assert_eq!(r.woken(5), Woken::Reached);
        assert_eq!(r.awaiting(), None);
        assert_eq!(r.release(5), Release::Close);
        // Free again for the next value.
        r.register(6).unwrap();
        assert_eq!(r.woken(9), Woken::Reached);
    }

    #[test]
    fn a_wake_before_the_value_is_stray_and_keeps_awaiting() {
        let mut r = Registration::default();
        assert_eq!(r.woken(3), Woken::Stray, "nothing awaited");
        r.register(5).unwrap();
        assert_eq!(r.woken(4), Woken::Stray);
        assert_eq!(r.awaiting(), Some(5));
        assert_eq!(r.woken(5), Woken::Reached);
    }

    #[test]
    fn one_value_at_a_time() {
        let mut r = Registration::default();
        r.register(5).unwrap();
        let e = r.register(6).unwrap_err();
        assert!(e.contains("fence value 5"), "{e}");
        assert_eq!(r.awaiting(), Some(5), "the first is still awaited");
        r.refused();
        assert_eq!(r.awaiting(), None);
        r.register(6).unwrap();
    }

    #[test]
    fn a_signal_still_to_come_is_taken_before_the_handle_closes() {
        let mut r = Registration::default();
        r.register(5).unwrap();
        // Reached, but the wake that takes the signal has not happened:
        // the signal may still be on its way to the handle.
        assert_eq!(r.release(5), Release::Drain);
        assert_eq!(r.release(7), Release::Drain);
    }

    #[test]
    fn a_signal_that_may_never_come_leaves_the_handle_open() {
        let mut r = Registration::default();
        r.register(5).unwrap();
        assert_eq!(r.release(4), Release::KeepOpen, "unreached");
        assert_eq!(r.release(FENCE_REMOVED), Release::KeepOpen, "removed");
    }
}
