//! The vertical-blank thread: signals the title's [`FrameEvent`] once a
//! frame at the title's rate. With a window on a monitor that refreshes at
//! that rate, each of the monitor's vertical blanks raises one, so the title
//! makes exactly one frame a refresh; a [`Pacer`] clock raises the frame
//! instead whenever the display's is late by [`DISPLAY_SLACK_SHARE`] of a
//! period, comes at another interval, or is not there at all. It runs on its
//! own thread, not on the window's event loop, so frames keep coming
//! headless and while the window is busy.
//!
//! The display's wait runs on a thread of its own too and sends each
//! vertical blank's time over a channel, so the thread that raises frames
//! never blocks in the driver: a stalled or switched-off display only means
//! the clock stands in. That waiter follows the window to another monitor
//! (reopening the wait there) as the window reports it in
//! [`Link::monitor`].
//!
//! Every wait blocks: the display waiter in the driver or on the channel of
//! monitor changes, the raiser on its channel until the clock's next
//! deadline. Nothing spins or polls.

use crate::frame_event::FrameEvent;
use crate::link::{Link, Monitor};
use crate::pacer::Pacer;
use crate::timer::FineTimer;
use crate::vsync::Vsync;
use anaconda_measure::{Hatch, HatchTally};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A display's vertical blank to block on.
pub trait WaitVblank: Send {
    /// Blocks until the next vertical blank and gives its time; none when
    /// the driver failed. The driver's wait gives no time, so the real
    /// display stamps the wake-up; a test display gives the blank's own
    /// deadline, so its intervals do not carry the test machine's wake-up
    /// jitter.
    fn wait(&mut self) -> Option<Instant>;
}

impl WaitVblank for Vsync {
    fn wait(&mut self) -> Option<Instant> {
        Vsync::wait(self).then(Instant::now)
    }
}

/// Opens the vertical-blank wait of a monitor by its GDI name; none when it
/// cannot be opened.
pub type OpenVblank = Box<dyn FnMut(&str) -> Option<Box<dyn WaitVblank>> + Send>;

/// How far, as a share of the title's rate, a monitor's reported refresh may
/// be from it for its vertical blank to stand for the title's: 59.94 Hz is
/// 0.1% from 60 and matches; 59 or 61 Hz (1.7%) do not, nor does any rate a
/// whole hertz or more off at 120 Hz and below. The reported rate is exact,
/// so this can be tight.
pub const REFRESH_MATCH: f64 = 0.002;

/// How far, as a share of the title's period, a measured interval between
/// two of the display's vertical blanks may be from it for the second to
/// raise a frame. Measured times carry the waiting thread's wake-up jitter,
/// so this is loose; it still tells a missed blank (twice the period) or a
/// monitor that changed mode (50, 75 or 144 Hz against 60) from the
/// title's rate. A blank it turns away leaves that frame to the clock.
pub const INTERVAL_MATCH: f64 = 0.1;

/// The clock waits this share of a period past the display's due vertical
/// blank before raising the frame itself (4 ms at 60 Hz, as RustXenon had).
pub const DISPLAY_SLACK_SHARE: u32 = 4;

const MILLIHERTZ_PER_HERTZ: f64 = 1000.0;

/// Whether `a` is within `share` of `b` (both positive).
fn near(a: f64, b: f64, share: f64) -> bool {
    (a / b - 1.0).abs() <= share
}

/// Whether a monitor refreshing at `refresh_mhz` millihertz (0: not known)
/// runs at the title's `hz` within [`REFRESH_MATCH`].
pub fn refresh_matches(refresh_mhz: u32, hz: f64) -> bool {
    if refresh_mhz == 0 || !(hz.is_finite() && hz > 0.0) {
        return false;
    }
    near(
        f64::from(refresh_mhz) / MILLIHERTZ_PER_HERTZ,
        hz,
        REFRESH_MATCH,
    )
}

/// Whether a measured `interval` between two vertical blanks is the title's
/// `period` within [`INTERVAL_MATCH`].
pub fn interval_matches(interval: Duration, period: Duration) -> bool {
    !period.is_zero() && near(interval.as_secs_f64(), period.as_secs_f64(), INTERVAL_MATCH)
}

/// The monitor's vertical blank, followed through the window's [`Link`].
pub struct Display {
    /// The window, which reports the monitor it is on.
    pub link: Arc<Link>,
    /// Opens a monitor's vertical-blank wait: [`Display::vsync`] for the real
    /// one.
    pub open: OpenVblank,
}

impl Display {
    /// The real vertical blank ([`Vsync`]) of whichever monitor the window
    /// behind `link` is on.
    pub fn vsync(link: Arc<Link>) -> Display {
        Display {
            link,
            open: Box::new(|name| Vsync::open(name).map(|v| Box::new(v) as Box<dyn WaitVblank>)),
        }
    }
}

/// What the display waiter tells the raiser.
enum ToRaiser {
    /// Whether the window's monitor refreshes at the title's rate now: while
    /// it does, a frame the clock raises stands in for the display's.
    AtRate(bool),
    /// The display's vertical blank came at this time.
    Blank(Instant),
    /// The [`Vblank`] was dropped.
    Stop,
}

/// What the display waiter hears.
enum ToWaiter {
    /// The window is on this monitor now (none: not known).
    Monitor(Option<Monitor>),
    /// The [`Vblank`] was dropped.
    Stop,
}

/// The running vertical-blank thread. Dropping it stops the thread at once
/// and closes the event, so title threads blocked on it return.
pub struct Vblank {
    raiser: Sender<ToRaiser>,
    waiter: Option<Sender<ToWaiter>>,
    event: Arc<FrameEvent>,
    thread: Option<JoinHandle<()>>,
    /// Keeps timed waits fine-grained on Windows while frames are raised;
    /// dropped after the thread has stopped (fields drop after `drop`).
    _timer: FineTimer,
}

impl Vblank {
    /// Starts signalling `event` at the title's `hz`, from the display's
    /// vertical blank when `display` is given and its monitor runs at that
    /// rate, else from a clock (headless, the clock is the real source).
    /// Each frame the clock raises while the monitor runs at the title's
    /// rate is counted in `hatches` as [`Hatch::VblankFromClock`]. Fails on
    /// a rate [`Pacer::new`] refuses, or when a thread cannot start.
    pub fn spawn(
        hz: f64,
        display: Option<Display>,
        event: Arc<FrameEvent>,
        hatches: Arc<HatchTally>,
    ) -> Result<Vblank, String> {
        let clock = Pacer::new(hz, Instant::now())?;
        let timer = FineTimer::raise();
        let (raiser, raiser_rx) = mpsc::channel();
        let e = event.clone();
        let thread = std::thread::Builder::new()
            .name("vblank".into())
            .spawn(move || raise(clock, &raiser_rx, &e, &hatches))
            .map_err(|e| format!("cannot start the vblank thread: {e}"))?;
        let mut v = Vblank {
            raiser,
            waiter: None,
            event,
            thread: Some(thread),
            _timer: timer,
        };
        if let Some(d) = display {
            v.waiter = Some(start_waiter(hz, d, v.raiser.clone())?);
        }
        Ok(v)
    }
}

/// Starts the display waiter, fed the window's monitor as it changes.
fn start_waiter(
    hz: f64,
    display: Display,
    raiser: Sender<ToRaiser>,
) -> Result<Sender<ToWaiter>, String> {
    let (tx, rx) = mpsc::channel();
    let Display { link, mut open } = display;
    let watch = tx.clone();
    link.watch_monitor(Box::new(move |m| {
        watch.send(ToWaiter::Monitor(m.cloned())).is_ok()
    }));
    std::thread::Builder::new()
        .name("vsync".into())
        .spawn(move || wait_display(hz, &mut open, &rx, &raiser))
        .map_err(|e| format!("cannot start the display vertical blank thread: {e}"))?;
    Ok(tx)
}

impl Drop for Vblank {
    fn drop(&mut self) {
        // The display waiter is not joined: it may be inside the driver's
        // wait, which only a vertical blank ends. It stops at its next send,
        // or at once when it waits for a monitor change.
        if let Some(w) = &self.waiter {
            let _ = w.send(ToWaiter::Stop);
        }
        // Fails only when the raiser already ended (it panicked).
        let _ = self.raiser.send(ToRaiser::Stop);
        if let Some(t) = self.thread.take() {
            if t.join().is_err() {
                eprintln!("vblank: the thread panicked");
            }
        }
        self.event.close();
    }
}

/// The raiser: signals `event` from the display's vertical blanks while
/// they come on time and at the title's rate, and from `clock` otherwise.
/// Ported from RustXenon's `start_vblank`.
fn raise(mut clock: Pacer, rx: &Receiver<ToRaiser>, event: &FrameEvent, hatches: &HatchTally) {
    let period = clock.period();
    let slack = period / DISPLAY_SLACK_SHARE;
    // A monitor at the title's rate is there, so the clock only stands in.
    let mut at_rate = false;
    // The display's last vertical blank, and when a frame was last raised.
    let (mut prev, mut raised): (Option<Instant>, Option<Instant>) = (None, None);
    loop {
        let now = Instant::now();
        if clock.due(now) {
            if at_rate {
                hatches.add(Hatch::VblankFromClock);
            }
            raised = Some(now);
            event.signal();
            continue;
        }
        match rx.recv_timeout(clock.next().saturating_duration_since(now)) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(ToRaiser::Stop) | Err(RecvTimeoutError::Disconnected) => return,
            Ok(ToRaiser::AtRate(yes)) => (at_rate, prev) = (yes, None),
            Ok(ToRaiser::Blank(t)) => {
                let (follow, raises) = display_blank(prev, raised, t, period);
                if follow {
                    // The clock moves behind the display, so the next blank
                    // raises and the two lock instead of drifting side by
                    // side.
                    clock.defer(t + period + slack);
                }
                if raises {
                    raised = Some(t);
                    event.signal();
                }
                prev = Some(t);
            }
        }
    }
}

/// What the display's vertical blank at `t` does, given the one before it
/// (`prev`) and when a frame was last raised (`raised`), for a title frame
/// every `period`: whether the clock should follow it (it came one period
/// after the one before, so the display runs at the title's rate), and
/// whether it raises a frame (it follows, and the clock has not raised this
/// frame already, half a period or less ago). Ported from RustXenon's
/// `display_raises`.
fn display_blank(
    prev: Option<Instant>,
    raised: Option<Instant>,
    t: Instant,
    period: Duration,
) -> (bool, bool) {
    let follow = prev.is_some_and(|p| interval_matches(t.saturating_duration_since(p), period));
    let fresh = raised.map_or(true, |r| t.saturating_duration_since(r) > period / 2);
    (follow, follow && fresh)
}

/// The display waiter: waits on the vertical blank of the monitor the
/// window is on while it runs at the title's `hz`, and sends each blank's
/// time to the raiser. Ported from RustXenon's `start_display_vsync`, with
/// its timed retries replaced by waiting for the window to report another
/// monitor.
fn wait_display(
    hz: f64,
    open: &mut OpenVblank,
    rx: &Receiver<ToWaiter>,
    raiser: &Sender<ToRaiser>,
) {
    let Ok(ToWaiter::Monitor(mut monitor)) = rx.recv() else {
        return;
    };
    loop {
        let at_rate = monitor.as_ref().filter(|m| refresh_matches(m.1, hz));
        if raiser.send(ToRaiser::AtRate(at_rate.is_some())).is_err() {
            return;
        }
        let next = match at_rate {
            None => rx.recv(),
            Some((name, mhz)) => {
                match open(name) {
                    None => {
                        eprintln!("vblank: cannot wait on {name}'s vertical blank ({mhz} mHz); a clock stands in");
                        rx.recv()
                    }
                    Some(mut v) => {
                        eprintln!("vblank: waiting on {name}'s vertical blank");
                        match follow(v.as_mut(), rx, raiser) {
                            Followed::Moved(m) => Ok(ToWaiter::Monitor(m)),
                            Followed::Failed => {
                                eprintln!("vblank: {name}'s vertical blank wait failed; a clock stands in");
                                rx.recv()
                            }
                            Followed::Stopped => return,
                        }
                    }
                }
            }
        };
        match next {
            Ok(ToWaiter::Monitor(m)) => monitor = m,
            Ok(ToWaiter::Stop) | Err(_) => return,
        }
    }
}

/// How following one monitor's vertical blank ended.
enum Followed {
    /// The window reported this monitor instead.
    Moved(Option<Monitor>),
    /// The driver's wait failed.
    Failed,
    /// The [`Vblank`] was dropped.
    Stopped,
}

/// Sends each of `vblank`'s blanks to the raiser until the window reports
/// another monitor (looked at after each blank, so within one refresh), the
/// wait fails, or the [`Vblank`] is dropped.
fn follow(
    vblank: &mut dyn WaitVblank,
    rx: &Receiver<ToWaiter>,
    raiser: &Sender<ToRaiser>,
) -> Followed {
    loop {
        let Some(blank) = vblank.wait() else {
            return Followed::Failed;
        };
        if raiser.send(ToRaiser::Blank(blank)).is_err() {
            return Followed::Stopped;
        }
        // Only the newest report counts.
        let mut moved = None;
        loop {
            match rx.try_recv() {
                Ok(ToWaiter::Monitor(m)) => moved = Some(m),
                Ok(ToWaiter::Stop) | Err(TryRecvError::Disconnected) => return Followed::Stopped,
                Err(TryRecvError::Empty) => break,
            }
        }
        if let Some(m) = moved {
            return Followed::Moved(m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_event::Closed;
    use crate::pad::Pad;
    use std::sync::Mutex;

    /// How long a test gives a blocked call to answer; a hang fails the
    /// test instead of stalling the run.
    const ANSWER: Duration = Duration::from_secs(10);
    /// A title rate whose frames come fast enough for tests, and its
    /// refresh in millihertz.
    const HZ: f64 = 100.0;
    const HZ_MHZ: u32 = 100_000;
    /// A display at another rate.
    const OTHER_MHZ: u32 = 144_000;
    /// A slow title rate for tests that measure the display's intervals:
    /// [`INTERVAL_MATCH`] of its period (10 ms) is far more than a loaded
    /// machine's wake-up jitter, which at [`HZ`] (1 ms) it is not.
    const SLOW_HZ: f64 = 10.0;
    const SLOW_HZ_MHZ: u32 = 10_000;

    fn period() -> Duration {
        Duration::from_secs_f64(1.0 / HZ)
    }

    /// `event.wait_past(seen)` on another thread, failing the test when it
    /// does not answer within [`ANSWER`].
    fn wait_within(event: &Arc<FrameEvent>, seen: u64) -> Result<u64, Closed> {
        let (tx, rx) = mpsc::channel();
        let e = event.clone();
        std::thread::spawn(move || {
            let _ = tx.send(e.wait_past(seen));
        });
        rx.recv_timeout(ANSWER)
            .expect("no frame and no close in time")
    }

    /// Drops `v` on another thread, failing the test when that does not
    /// return within [`ANSWER`]; then the event must be closed.
    fn stop_within(v: Vblank, event: &FrameEvent) {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            drop(v);
            let _ = tx.send(());
        });
        rx.recv_timeout(ANSWER)
            .expect("the vblank thread did not stop");
        assert_eq!(event.wait_past(event.count()), Err(Closed));
    }

    /// Waits for frames until `done` holds, failing after [`ANSWER`].
    fn frames_until(event: &Arc<FrameEvent>, mut done: impl FnMut() -> bool) -> u64 {
        let start = Instant::now();
        let mut seen = event.count();
        while !done() {
            assert!(start.elapsed() < ANSWER, "not done in time");
            seen = wait_within(event, seen).unwrap();
        }
        seen
    }

    /// A window link on `monitor`.
    fn link_on(monitor: Option<Monitor>) -> Arc<Link> {
        let l = Link::with_reader(Arc::new(HatchTally::new()), Box::new(Pad::default));
        l.set_monitor(monitor);
        Arc::new(l)
    }

    fn monitor(name: &str, mhz: u32) -> Option<Monitor> {
        Some((name.into(), mhz))
    }

    /// A display whose blanks come every `period` on a deadline, from a
    /// timed wait on a channel; it fails when the channel's sender goes.
    struct Ticking {
        period: Duration,
        next: Instant,
        gone: Receiver<()>,
    }

    impl Ticking {
        fn new(period: Duration) -> (Sender<()>, Ticking) {
            let (tx, gone) = mpsc::channel();
            let next = Instant::now() + period;
            (tx, Ticking { period, next, gone })
        }
    }

    impl WaitVblank for Ticking {
        fn wait(&mut self) -> Option<Instant> {
            let left = self.next.saturating_duration_since(Instant::now());
            if !matches!(self.gone.recv_timeout(left), Err(RecvTimeoutError::Timeout)) {
                return None;
            }
            let blank = self.next;
            self.next += self.period;
            Some(blank)
        }
    }

    /// A display that never blanks again: the driver stalled.
    struct Stalled(Receiver<()>);

    impl WaitVblank for Stalled {
        fn wait(&mut self) -> Option<Instant> {
            // Blocks until the test ends and drops the sender.
            let _ = self.0.recv();
            None
        }
    }

    /// Opens `vblank` once, for any monitor.
    fn opens_once(vblank: impl WaitVblank + 'static) -> OpenVblank {
        let mut v = Some(Box::new(vblank) as Box<dyn WaitVblank>);
        Box::new(move |_| v.take())
    }

    #[test]
    fn refresh_matching() {
        assert!(refresh_matches(60_000, 60.0) && refresh_matches(59_940, 60.0));
        assert!(refresh_matches(120_000, 120.0) && refresh_matches(119_880, 120.0));
        // Close but not the title's rate: the frame event would drift.
        assert!(!refresh_matches(61_000, 60.0) && !refresh_matches(62_000, 60.0));
        assert!(!refresh_matches(59_000, 60.0));
        assert!(!refresh_matches(130_000, 120.0) && !refresh_matches(110_000, 120.0));
        assert!(!refresh_matches(121_000, 120.0));
        assert!(!refresh_matches(0, 60.0) && !refresh_matches(50_000, 60.0));
        assert!(!refresh_matches(144_000, 60.0) && !refresh_matches(30_000, 60.0));
        assert!(!refresh_matches(60_000, 0.0) && !refresh_matches(60_000, f64::NAN));
    }

    #[test]
    fn interval_matching() {
        let us = Duration::from_micros;
        let sixty = us(16_667);
        assert!(interval_matches(us(16_683), sixty) && interval_matches(us(17_500), sixty));
        assert!(!interval_matches(us(33_333), sixty), "a missed blank");
        assert!(!interval_matches(us(6_944), sixty), "144 Hz");
        assert!(!interval_matches(us(20_000), sixty), "50 Hz");
        assert!(!interval_matches(us(13_333), sixty), "75 Hz");
        assert!(!interval_matches(sixty, Duration::ZERO));
    }

    #[test]
    fn a_display_blank_raises_only_on_time_and_not_twice() {
        let p = period();
        let t0 = Instant::now();
        let t = t0 + p;
        // The first blank, or one after a missed blank: nothing to go by.
        assert_eq!(display_blank(None, None, t, p), (false, false));
        assert_eq!(display_blank(Some(t0), None, t + p, p), (false, false));
        // One period on: follows and raises.
        assert_eq!(display_blank(Some(t0), None, t, p), (true, true));
        assert_eq!(display_blank(Some(t0), Some(t0), t, p), (true, true));
        // The clock raised this frame a moment ago: followed, not raised
        // twice.
        assert_eq!(
            display_blank(Some(t0), Some(t - p / 4), t, p),
            (true, false)
        );
        assert_eq!(
            display_blank(Some(t0), Some(t - p / 2), t, p),
            (true, false)
        );
    }

    #[test]
    fn headless_the_clock_signals_frames_without_a_hatch_and_stops() {
        let hatches = Arc::new(HatchTally::new());
        let event = Arc::new(FrameEvent::new());
        let v = Vblank::spawn(HZ, None, event.clone(), hatches.clone()).unwrap();
        let seen = wait_within(&event, 0).unwrap();
        assert!(wait_within(&event, seen).unwrap() > seen);
        assert_eq!(hatches.get(Hatch::VblankFromClock), 0);
        stop_within(v, &event);
    }

    #[test]
    fn a_slow_clock_still_stops_at_once() {
        // One frame every half hour: dropping must wake the wait, not sit
        // it out.
        const SLOW_HZ: f64 = 1.0 / 1800.0;
        let event = Arc::new(FrameEvent::new());
        let v = Vblank::spawn(SLOW_HZ, None, event.clone(), Arc::new(HatchTally::new())).unwrap();
        // The first frame is due at once.
        assert_eq!(wait_within(&event, 0), Ok(1));
        stop_within(v, &event);
    }

    #[test]
    fn a_display_at_the_title_rate_drives_frames_and_still_stops() {
        const FRAMES: u64 = 12;
        let hatches = Arc::new(HatchTally::new());
        let event = Arc::new(FrameEvent::new());
        let (_alive, display) = Ticking::new(Duration::from_secs_f64(1.0 / SLOW_HZ));
        let d = Display {
            link: link_on(monitor("a", SLOW_HZ_MHZ)),
            open: opens_once(display),
        };
        let v = Vblank::spawn(SLOW_HZ, Some(d), event.clone(), hatches.clone()).unwrap();
        let start = event.count();
        frames_until(&event, || event.count() >= start + FRAMES);
        // The clock stands in only until the display's first interval is
        // measured, or for a blank the test machine woke late for.
        let stand_ins = hatches.get(Hatch::VblankFromClock);
        assert!(stand_ins < FRAMES / 2, "{stand_ins} of {FRAMES}");
        // Its blanks keep coming: dropping must not wait on them.
        stop_within(v, &event);
    }

    #[test]
    fn a_stalled_display_hands_frames_to_the_clock_and_still_stops() {
        let hatches = Arc::new(HatchTally::new());
        let event = Arc::new(FrameEvent::new());
        let (_stall, stalled) = mpsc::channel();
        let d = Display {
            link: link_on(monitor("a", HZ_MHZ)),
            open: opens_once(Stalled(stalled)),
        };
        let v = Vblank::spawn(HZ, Some(d), event.clone(), hatches.clone()).unwrap();
        // Frames keep coming, each one counted as the clock standing in.
        frames_until(&event, || hatches.get(Hatch::VblankFromClock) >= 2);
        stop_within(v, &event);
    }

    #[test]
    fn a_display_blanking_at_another_rate_never_drives_frames() {
        // The monitor reports the title's rate, but blanks at twice it (it
        // changed mode): every frame comes from the clock, one a period.
        const FRAMES: u64 = 8;
        let hatches = Arc::new(HatchTally::new());
        let event = Arc::new(FrameEvent::new());
        let (_alive, display) = Ticking::new(period() / 2);
        let d = Display {
            link: link_on(monitor("a", HZ_MHZ)),
            open: opens_once(display),
        };
        let v = Vblank::spawn(HZ, Some(d), event.clone(), hatches.clone()).unwrap();
        // Count from the first stand-in, once the waiter reported the rate.
        let first = frames_until(&event, || hatches.get(Hatch::VblankFromClock) > 0);
        let t = Instant::now();
        frames_until(&event, || event.count() >= first + FRAMES);
        // A clock frame never comes before its deadline.
        assert!(
            t.elapsed() >= period() * (FRAMES as u32 - 1),
            "{:?}",
            t.elapsed()
        );
        assert!(hatches.get(Hatch::VblankFromClock) >= FRAMES);
        stop_within(v, &event);
    }

    #[test]
    fn the_waiter_follows_the_window_to_another_monitor() {
        let event = Arc::new(FrameEvent::new());
        let link = link_on(monitor("a", HZ_MHZ));
        let (opened_tx, opened) = mpsc::channel();
        let alive = Arc::new(Mutex::new(Vec::new()));
        let a = alive.clone();
        let open: OpenVblank = Box::new(move |name| {
            let _ = opened_tx.send(name.to_string());
            let (tx, d) = Ticking::new(period());
            a.lock().unwrap().push(tx);
            Some(Box::new(d) as Box<dyn WaitVblank>)
        });
        let d = Display {
            link: link.clone(),
            open,
        };
        let v = Vblank::spawn(HZ, Some(d), event.clone(), Arc::new(HatchTally::new())).unwrap();
        let next_open = || opened.recv_timeout(ANSWER).expect("a monitor opened");
        assert_eq!(next_open(), "a");
        link.set_monitor(monitor("b", HZ_MHZ));
        assert_eq!(next_open(), "b");
        // A monitor at another rate is not opened; the next one at the
        // title's rate is.
        link.set_monitor(monitor("c", OTHER_MHZ));
        link.set_monitor(monitor("d", HZ_MHZ));
        assert_eq!(next_open(), "d");
        stop_within(v, &event);
    }

    /// A display that blanks `good` times on time, then fails.
    struct Failing {
        good: u32,
        on_time: Ticking,
    }

    impl WaitVblank for Failing {
        fn wait(&mut self) -> Option<Instant> {
            self.good = self.good.checked_sub(1)?;
            self.on_time.wait()
        }
    }

    #[test]
    fn a_failing_display_hands_over_to_the_clock_and_counts_it() {
        const GOOD: u32 = 3;
        let hatches = Arc::new(HatchTally::new());
        let event = Arc::new(FrameEvent::new());
        let (_alive, on_time) = Ticking::new(period());
        let d = Display {
            link: link_on(monitor("a", HZ_MHZ)),
            open: opens_once(Failing {
                good: GOOD,
                on_time,
            }),
        };
        let v = Vblank::spawn(HZ, Some(d), event.clone(), hatches.clone()).unwrap();
        // Frames keep coming past the display's last one, from the clock.
        frames_until(&event, || {
            event.count() > u64::from(GOOD) * 2 && hatches.get(Hatch::VblankFromClock) > 0
        });
        stop_within(v, &event);
    }

    #[test]
    fn a_bad_rate_is_refused_before_a_thread_starts() {
        for hz in [0.0, -1.0, f64::NAN, 1e-19] {
            let e = Vblank::spawn(
                hz,
                None,
                Arc::new(FrameEvent::new()),
                Arc::new(HatchTally::new()),
            );
            assert!(e.is_err(), "{hz}");
        }
    }
}
