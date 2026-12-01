//! Fine system timer resolution while a [`crate::vblank::Vblank`] runs.
//!
//! On Windows a timed wait (`recv_timeout`, `Condvar::wait_timeout`) wakes
//! only on the system timer tick, 15.6 ms by default. A 60 Hz clock
//! (16.7 ms) then wakes at 15.6 or 31.2 ms, so frames from the clock arrive
//! unevenly and a display blank can't be told from a late wake. Raising the
//! resolution to 1 ms for as long as the vblank thread lives keeps clock
//! frames within about a millisecond. Elsewhere timed waits are already
//! fine, and the guard does nothing.

/// Holds the 1 ms timer resolution until dropped. Each guard pairs one
/// raise with one release, as the Windows API asks.
pub struct FineTimer {
    #[cfg(windows)]
    raised: bool,
}

/// Timer resolution asked for, in milliseconds.
#[cfg(windows)]
const RESOLUTION_MS: u32 = 1;

#[cfg(windows)]
mod sys {
    /// `TIMERR_NOERROR`.
    pub const OK: u32 = 0;
    #[link(name = "winmm")]
    extern "system" {
        pub fn timeBeginPeriod(period: u32) -> u32;
        pub fn timeEndPeriod(period: u32) -> u32;
    }
}

impl FineTimer {
    /// Raises the timer resolution. If Windows refuses, waits stay coarse;
    /// that is logged, and the vblank thread still works (its frames are
    /// only less even).
    pub fn raise() -> FineTimer {
        #[cfg(windows)]
        {
            // SAFETY: a plain call with no pointers; paired in Drop.
            let raised = unsafe { sys::timeBeginPeriod(RESOLUTION_MS) } == sys::OK;
            if !raised {
                eprintln!("vblank: Windows refused a {RESOLUTION_MS} ms timer; clock frames may be uneven");
            }
            FineTimer { raised }
        }
        #[cfg(not(windows))]
        FineTimer {}
    }
}

impl Drop for FineTimer {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.raised {
            // SAFETY: matches the successful timeBeginPeriod in raise().
            unsafe { sys::timeEndPeriod(RESOLUTION_MS) };
        }
    }
}
