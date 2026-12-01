//! The vertical-blank thread: signals the title's [`FrameEvent`] once a
//! frame, on the monitor's own vertical blank when the monitor runs at the
//! title's rate, else on a [`Pacer`] clock at the title's rate. It runs on
//! its own thread, not on the window's event loop, so frames keep coming
//! headless and while the window is busy.
//!
//! Every wait blocks: the display wait in the driver, the clock on a
//! condition variable until the next deadline (or until it is stopped).

use crate::frame_event::FrameEvent;
use crate::pacer::Pacer;
use crate::vsync::Vsync;
use anaconda_measure::{Hatch, Recorder};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A display's vertical blank to block on.
pub trait WaitVblank: Send {
    /// Blocks until the next vertical blank; false when the driver failed.
    fn wait(&mut self) -> bool;
}

impl WaitVblank for Vsync {
    fn wait(&mut self) -> bool {
        Vsync::wait(self)
    }
}

/// How far a monitor's refresh period may be from the title's frame period
/// for its vertical blank to stand for the title's: 59.94 and 60 Hz are the
/// same to a 60 Hz title, 50, 75 or 144 Hz are not.
pub const REFRESH_MATCH: Duration = Duration::from_millis(1);

const MILLIHERTZ_PER_HERTZ: f64 = 1000.0;

/// Whether a monitor refreshing at `refresh_mhz` millihertz (0: not known)
/// runs at the title's `hz` within [`REFRESH_MATCH`].
pub fn refresh_matches(refresh_mhz: u32, hz: f64) -> bool {
    if refresh_mhz == 0 || !(hz.is_finite() && hz > 0.0) {
        return false;
    }
    let monitor = 1.0 / (f64::from(refresh_mhz) / MILLIHERTZ_PER_HERTZ);
    (monitor - 1.0 / hz).abs() <= REFRESH_MATCH.as_secs_f64()
}

/// Where the frame event's ticks come from.
pub enum Source {
    /// A display's vertical blank; `hz` is the title's rate, for the clock
    /// that takes over if the display wait fails.
    Display {
        vblank: Box<dyn WaitVblank>,
        hz: f64,
    },
    /// A clock at the title's `hz`. `stands_in_for_display`: a display at
    /// the title's rate was there but could not be opened, so the clock
    /// approximates its vertical blank (a counted hatch).
    Clock {
        hz: f64,
        stands_in_for_display: bool,
    },
}

impl Source {
    /// The vertical blank of `monitor` (its GDI name and refresh in
    /// millihertz, as [`crate::Link::monitor`] reports it) when it refreshes
    /// at the title's `hz` and opens; else a clock at `hz`. With no window
    /// (headless) the clock is the real source, not a stand-in.
    pub fn for_monitor(monitor: Option<(&str, u32)>, hz: f64) -> Source {
        let Some((name, mhz)) = monitor.filter(|m| refresh_matches(m.1, hz)) else {
            return Source::Clock {
                hz,
                stands_in_for_display: false,
            };
        };
        match Vsync::open(name) {
            Some(v) => Source::Display {
                vblank: Box::new(v),
                hz,
            },
            None => {
                eprintln!("vblank: cannot open {name} ({mhz} mHz); a clock stands in");
                Source::Clock {
                    hz,
                    stands_in_for_display: true,
                }
            }
        }
    }
}

/// What the thread runs on now.
enum Running {
    /// The display, and the clock to switch to if it fails.
    Display(Box<dyn WaitVblank>, Pacer),
    Clock(Pacer),
}

/// Shared between the [`Vblank`] handle and its thread.
#[derive(Default)]
struct Shared {
    stop: Mutex<bool>,
    stopping: Condvar,
    /// Times a clock stood in for a display since the last
    /// [`Vblank::record`].
    stand_ins: Mutex<u64>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // Plain flags and counters: a panic elsewhere leaves them valid.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The running vertical-blank thread. Dropping it stops the thread (within
/// one frame) and closes the event, so title threads blocked on it return.
pub struct Vblank {
    shared: Arc<Shared>,
    event: Arc<FrameEvent>,
    thread: Option<JoinHandle<()>>,
}

impl Vblank {
    /// Starts signalling `event` from `source`. Fails on a rate that is not
    /// a positive number (see [`Pacer::new`]) or when no thread can start.
    pub fn spawn(source: Source, event: Arc<FrameEvent>) -> Result<Vblank, String> {
        let shared = Arc::new(Shared::default());
        let now = Instant::now();
        let running = match source {
            Source::Display { vblank, hz } => Running::Display(vblank, Pacer::new(hz, now)?),
            Source::Clock {
                hz,
                stands_in_for_display,
            } => {
                if stands_in_for_display {
                    *lock(&shared.stand_ins) += 1;
                }
                Running::Clock(Pacer::new(hz, now)?)
            }
        };
        let (s, e) = (shared.clone(), event.clone());
        let thread = std::thread::Builder::new()
            .name("vblank".into())
            .spawn(move || run(&s, &e, running))
            .map_err(|e| format!("cannot start the vblank thread: {e}"))?;
        Ok(Vblank {
            shared,
            event,
            thread: Some(thread),
        })
    }

    /// Counts, as [`Hatch::VblankFromClock`], each time a clock stood in for
    /// the display since the last call.
    pub fn record(&self, rec: &mut Recorder) {
        let n = std::mem::take(&mut *lock(&self.shared.stand_ins));
        for _ in 0..n {
            rec.hatch(Hatch::VblankFromClock);
        }
    }
}

impl Drop for Vblank {
    fn drop(&mut self) {
        *lock(&self.shared.stop) = true;
        self.shared.stopping.notify_all();
        if let Some(t) = self.thread.take() {
            if t.join().is_err() {
                eprintln!("vblank: the thread panicked");
            }
        }
        self.event.close();
    }
}

fn run(shared: &Shared, event: &FrameEvent, mut running: Running) {
    loop {
        running = match running {
            Running::Display(mut vblank, mut clock) => {
                if *lock(&shared.stop) {
                    return;
                }
                if vblank.wait() {
                    event.signal();
                    Running::Display(vblank, clock)
                } else {
                    eprintln!("vblank: the display wait failed; a clock stands in");
                    *lock(&shared.stand_ins) += 1;
                    let now = Instant::now();
                    // Start the clock now: the display's last frame was on
                    // time, so the next one is due one period on.
                    clock.due(now);
                    Running::Clock(clock)
                }
            }
            Running::Clock(mut clock) => {
                if !wait_for_tick(shared, &mut clock) {
                    return;
                }
                event.signal();
                Running::Clock(clock)
            }
        }
    }
}

/// Blocks until `clock` has a frame due (true) or the thread is stopped
/// (false). Waits on the stop condition until the deadline: woken early only
/// to stop.
fn wait_for_tick(shared: &Shared, clock: &mut Pacer) -> bool {
    let mut stop = lock(&shared.stop);
    loop {
        if *stop {
            return false;
        }
        let now = Instant::now();
        if clock.due(now) {
            return true;
        }
        let left = clock.next().saturating_duration_since(now);
        stop = (shared.stopping.wait_timeout(stop, left))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// Plenty of time for a 1 kHz clock to tick; a hang fails the test.
    const ANSWER: Duration = Duration::from_secs(10);
    const FAST_HZ: f64 = 1000.0;

    /// Clock stand-ins `rec` counted; none when it counted nothing at all.
    fn clock_hatches(rec: &Recorder) -> f64 {
        let s = rec.summary();
        s.stats
            .get("hatch.VblankFromClock")
            .map_or(0.0, |h| h.total)
    }

    #[test]
    fn refresh_matching() {
        assert!(refresh_matches(60_000, 60.0) && refresh_matches(59_940, 60.0));
        assert!(refresh_matches(120_000, 120.0));
        assert!(!refresh_matches(0, 60.0) && !refresh_matches(50_000, 60.0));
        assert!(!refresh_matches(144_000, 60.0) && !refresh_matches(30_000, 60.0));
        assert!(!refresh_matches(60_000, 0.0) && !refresh_matches(60_000, f64::NAN));
    }

    #[test]
    fn headless_uses_the_clock_without_a_hatch() {
        let s = Source::for_monitor(None, 60.0);
        assert!(matches!(
            s,
            Source::Clock {
                stands_in_for_display: false,
                ..
            }
        ));
        // A monitor at another rate: the clock is right, not a stand-in.
        let s = Source::for_monitor(Some(("x", 144_000)), 60.0);
        assert!(matches!(
            s,
            Source::Clock {
                stands_in_for_display: false,
                ..
            }
        ));
        // A matching monitor that will not open: a stand-in, counted.
        let s = Source::for_monitor(Some(("not a display", 60_000)), 60.0);
        assert!(matches!(
            s,
            Source::Clock {
                stands_in_for_display: true,
                ..
            }
        ));
        let v = Vblank::spawn(s, Arc::new(FrameEvent::new())).unwrap();
        let mut rec = Recorder::new();
        v.record(&mut rec);
        v.record(&mut rec);
        assert_eq!(clock_hatches(&rec), 1.0);
    }

    #[test]
    fn the_clock_signals_frames_and_stopping_closes_the_event() {
        let event = Arc::new(FrameEvent::new());
        let v = Vblank::spawn(
            Source::Clock {
                hz: FAST_HZ,
                stands_in_for_display: false,
            },
            event.clone(),
        )
        .unwrap();
        let seen = event.wait_past(0).unwrap();
        assert!(event.wait_past(seen).unwrap() > seen);
        let mut rec = Recorder::new();
        v.record(&mut rec);
        assert_eq!(clock_hatches(&rec), 0.0);
        drop(v);
        let last = event.count();
        assert_eq!(event.wait_past(last), Err(crate::frame_event::Closed));
    }

    #[test]
    fn a_slow_clock_still_stops_at_once() {
        // One frame a day: dropping must wake the wait, not sit it out.
        let event = Arc::new(FrameEvent::new());
        let v = Vblank::spawn(
            Source::Clock {
                hz: 1.0 / 86_400.0,
                stands_in_for_display: false,
            },
            event.clone(),
        )
        .unwrap();
        // The first frame is due at once.
        assert_eq!(event.wait_past(0), Ok(1));
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            drop(v);
            tx.send(()).unwrap();
        });
        rx.recv_timeout(ANSWER)
            .expect("the vblank thread did not stop");
    }

    /// A display that blanks `good` times, then fails.
    struct Failing {
        good: u32,
    }

    impl WaitVblank for Failing {
        fn wait(&mut self) -> bool {
            self.good = match self.good.checked_sub(1) {
                Some(n) => n,
                None => return false,
            };
            true
        }
    }

    #[test]
    fn a_failing_display_hands_over_to_the_clock_once_and_counts_it() {
        const GOOD: u32 = 3;
        let event = Arc::new(FrameEvent::new());
        let v = Vblank::spawn(
            Source::Display {
                vblank: Box::new(Failing { good: GOOD }),
                hz: FAST_HZ,
            },
            event.clone(),
        )
        .unwrap();
        // Frames keep coming past the display's last one.
        let mut seen = 0;
        while seen <= u64::from(GOOD) {
            seen = event.wait_past(seen).unwrap();
        }
        let mut rec = Recorder::new();
        v.record(&mut rec);
        assert_eq!(clock_hatches(&rec), 1.0);
    }

    #[test]
    fn a_bad_rate_is_refused_before_a_thread_starts() {
        for hz in [0.0, -1.0, f64::NAN] {
            let s = Source::Clock {
                hz,
                stands_in_for_display: false,
            };
            assert!(Vblank::spawn(s, Arc::new(FrameEvent::new())).is_err());
        }
    }
}
