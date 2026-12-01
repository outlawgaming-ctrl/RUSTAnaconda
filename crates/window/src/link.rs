//! What the host and the window thread share: the newest frame to present,
//! the stop screen's text, the controller, the monitor the window is on, and
//! the hand-over of a GPU presenter. No window is needed to use or test it:
//! without one, the newest frame simply waits.

use crate::blit::{Image, Pixels};
use crate::pad::{closes_stop_screen, filtered, Pad};
use crate::present::MakePresenter;
use crate::xinput;
use anaconda_measure::{Hatch, HatchTally, Recorder, Spread};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};

/// Wakes the window's event loop. Set by the window thread once it runs.
pub(crate) type Wake = Box<dyn Fn() + Send>;

/// Whether the window presents with the presenter it was handed.
pub(crate) type Answer = mpsc::Sender<Result<(), String>>;

/// Reads the controller's raw state.
pub(crate) type ReadPad = Box<dyn FnMut() -> Pad + Send>;

/// A monitor as the window sees it: its GDI name and refresh in millihertz.
pub type Monitor = (String, u32);

/// Told of each change of the window's monitor (none: not known); returns
/// false once it no longer listens, and is then forgotten.
pub(crate) type WatchMonitor = Box<dyn FnMut(Option<&Monitor>) -> bool + Send>;

/// The presenter hand-over, as the window thread sees it.
#[derive(Default)]
pub(crate) enum Attach {
    /// Nothing asked.
    #[default]
    Idle,
    /// A presenter to make, and where to answer.
    Asked(MakePresenter, Answer),
    /// The window is gone: a request now fails at once rather than waiting
    /// for an answer that cannot come.
    Closed,
}

/// Counters the window thread adds to, for its log and [`Link::record`].
#[derive(Debug, Default)]
struct Counts {
    /// Frames handed over since the window last logged them.
    handed: u32,
    /// Frames never shown since the window last logged them.
    dropped: u32,
    /// Frames presented since the window opened.
    presents: u32,
    /// Pacing summaries since the last record.
    spreads: Vec<Spread>,
}

/// The controller, read when the title asks for it.
struct Controls {
    read: ReadPad,
    /// The buttons and triggers last written to the log.
    logged: (u16, u8, u8),
    /// The stop screen is up, and whether its close buttons were seen up
    /// since ([`closes_stop_screen`]).
    stop: Option<bool>,
}

/// The window's monitor and who follows it.
#[derive(Default)]
struct Monitors {
    current: Option<Monitor>,
    watchers: Vec<WatchMonitor>,
}

/// Shared between the host and the window thread.
pub struct Link {
    /// The newest frame handed over and not yet taken by the window. A newer
    /// one replaces it, so frames never queue up behind each other.
    frame: Mutex<Option<Image>>,
    counts: Mutex<Counts>,
    /// The run's hatch counts: frames never shown and failed presenter
    /// hand-overs are counted here as they happen.
    hatches: Arc<HatchTally>,
    text: Mutex<Option<Vec<String>>>,
    controls: Mutex<Controls>,
    /// The stop screen's close buttons were pressed: the window closes.
    close_asked: Mutex<bool>,
    wake: Mutex<Option<Wake>>,
    attach: Mutex<Attach>,
    monitor: Mutex<Monitors>,
}

/// Every field is plain data, consistent between statements, so a panic on
/// another thread while one was held leaves nothing half done.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Link {
    /// A link that counts its hatches in `hatches` and reads the first
    /// connected XInput controller.
    pub fn new(hatches: Arc<HatchTally>) -> Link {
        let mut pad = xinput::Reader::default();
        Link::with_reader(hatches, Box::new(move || pad.read()))
    }

    /// A link whose controller is read through `read`.
    pub(crate) fn with_reader(hatches: Arc<HatchTally>, read: ReadPad) -> Link {
        Link {
            frame: Mutex::default(),
            counts: Mutex::default(),
            hatches,
            text: Mutex::default(),
            controls: Mutex::new(Controls {
                read,
                logged: (0, 0, 0),
                stop: None,
            }),
            close_asked: Mutex::default(),
            wake: Mutex::default(),
            attach: Mutex::default(),
            monitor: Mutex::default(),
        }
    }

    /// Hands the window a new frame. The newest frame wins: one handed over
    /// earlier and not yet taken by the window is dropped unshown and
    /// counted as [`Hatch::FrameDropped`].
    pub fn show(&self, width: u32, height: u32, rgba8: Pixels) {
        let img = Image {
            width,
            height,
            rgba8,
        };
        let replaced = lock(&self.frame).replace(img).is_some();
        {
            let mut c = lock(&self.counts);
            c.handed += 1;
            if replaced {
                c.dropped += 1;
            }
        }
        if replaced {
            self.hatches.add(Hatch::FrameDropped);
        }
        self.wake();
    }

    /// Has the window present through the presenter `make` builds from now
    /// on, and blocks until the window answers. An error (the presenter
    /// could not be made, or the window is gone) leaves frames on the CPU
    /// path and is counted as [`Hatch::PresentFallback`]. A second request
    /// while one waits for the window is refused at once and not counted:
    /// the first may still succeed.
    pub fn attach(&self, make: MakePresenter) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let asked = {
            let mut a = lock(&self.attach);
            match *a {
                Attach::Closed => Err("the window is closed"),
                Attach::Asked(..) => return Err("a presenter hand-over is already pending".into()),
                Attach::Idle => {
                    *a = Attach::Asked(make, tx);
                    Ok(())
                }
            }
        };
        let answer = match asked {
            Ok(()) => {
                self.wake();
                // The window answers, or drops the request when it closes.
                rx.recv()
                    .unwrap_or_else(|_| Err("the window closed before taking the presenter".into()))
            }
            Err(e) => Err(e.into()),
        };
        if answer.is_err() {
            self.hatches.add(Hatch::PresentFallback);
        }
        answer
    }

    /// The presenter handed over failed and frames went back to the CPU
    /// one: counted as [`Hatch::PresentFallback`].
    pub(crate) fn fell_back(&self) {
        self.hatches.add(Hatch::PresentFallback);
    }

    /// Replaces the picture with these lines of text (green on dark, the
    /// newest at the bottom) for good: later frames are ignored. Esc closes
    /// the window, and so do B or Back when the controller is next read
    /// ([`Link::pad`]), once they were seen up.
    pub fn show_text(&self, lines: Vec<String>) {
        *lock(&self.text) = Some(lines);
        lock(&self.controls).stop.get_or_insert(false);
        self.wake();
    }

    /// The GDI name of the monitor the window is on (as `\\.\DISPLAY1`)
    /// and its refresh in millihertz; none before the window opens or off
    /// Windows.
    pub fn monitor(&self) -> Option<Monitor> {
        lock(&self.monitor).current.clone()
    }

    /// Frames presented since the window opened.
    pub fn presents(&self) -> u32 {
        lock(&self.counts).presents
    }

    /// Reads the controller now, with the standard dead zones: called when
    /// the title asks for its state, so the controller is read once a
    /// title frame and never on a timer (XInput has no change
    /// notification). Each change of buttons or triggers is logged, so a
    /// log shows what the title was given when controls misbehave. With the
    /// stop screen up, B or Back pressed here closes the window.
    pub fn pad(&self) -> Pad {
        let pad;
        let closes = {
            let mut c = lock(&self.controls);
            pad = filtered((c.read)());
            let key = (pad.buttons, pad.lt, pad.rt);
            if key != c.logged {
                c.logged = key;
                eprintln!(
                    "window: pad buttons {:#06x} lt {} rt {}",
                    key.0, key.1, key.2
                );
            }
            c.stop
                .as_mut()
                .is_some_and(|armed| closes_stop_screen(armed, pad.buttons))
        };
        if closes {
            *lock(&self.close_asked) = true;
            self.wake();
        }
        pad
    }

    /// Adds the pacing summaries since the last call to `rec`. Hatches are
    /// not here: they went to the run's [`HatchTally`] as they happened.
    pub fn record(&self, rec: &mut Recorder) {
        let spreads = std::mem::take(&mut lock(&self.counts).spreads);
        for s in spreads {
            rec.pace(s);
        }
    }

    fn wake(&self) {
        if let Some(w) = &*lock(&self.wake) {
            w();
        }
    }

    // The window thread's side.

    pub(crate) fn set_wake(&self, wake: Wake) {
        *lock(&self.wake) = Some(wake);
    }

    /// The newest frame handed over, if the window has not taken it yet.
    pub(crate) fn take_frame(&self) -> Option<Image> {
        lock(&self.frame).take()
    }

    /// A frame the window took could not be shown (the window is minimised
    /// or the present failed): counted as [`Hatch::FrameDropped`].
    pub(crate) fn not_shown(&self) {
        lock(&self.counts).dropped += 1;
        self.hatches.add(Hatch::FrameDropped);
    }

    /// The text asked for since the last call.
    pub(crate) fn take_text(&self) -> Option<Vec<String>> {
        lock(&self.text).take()
    }

    /// Whether the stop screen's close buttons were pressed.
    pub(crate) fn close_asked(&self) -> bool {
        *lock(&self.close_asked)
    }

    /// Only Windows names monitors the vertical-blank wait can open.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn set_monitor(&self, monitor: Option<Monitor>) {
        let mut m = lock(&self.monitor);
        if m.current != monitor {
            m.current = monitor;
            let Monitors { current, watchers } = &mut *m;
            watchers.retain_mut(|w| w(current.as_ref()));
        }
    }

    /// Has `watch` told of the monitor now and of each change after.
    pub(crate) fn watch_monitor(&self, mut watch: WatchMonitor) {
        let mut m = lock(&self.monitor);
        if watch(m.current.as_ref()) {
            m.watchers.push(watch);
        }
    }

    /// A pending presenter request, if any; a closed link keeps none.
    pub(crate) fn take_attach(&self) -> Option<(MakePresenter, Answer)> {
        let mut a = lock(&self.attach);
        match std::mem::take(&mut *a) {
            Attach::Asked(make, answer) => Some((make, answer)),
            other => {
                *a = other;
                None
            }
        }
    }

    /// The window is gone: answers a pending request with an error and
    /// fails later ones at once.
    pub(crate) fn close(&self) {
        *lock(&self.attach) = Attach::Closed;
        *lock(&self.wake) = None;
    }

    /// A frame reached the screen.
    pub(crate) fn presented(&self) {
        lock(&self.counts).presents += 1;
    }

    /// A pacing summary for [`Link::record`].
    pub(crate) fn pace(&self, s: Spread) {
        lock(&self.counts).spreads.push(s);
    }

    /// Frames handed over and never shown since the last call, for the log.
    pub(crate) fn take_log_counts(&self) -> (u32, u32) {
        let mut c = lock(&self.counts);
        (
            std::mem::take(&mut c.handed),
            std::mem::take(&mut c.dropped),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pad::{BUTTON_B, BUTTON_BACK};

    fn pixels(v: u8) -> Pixels {
        Arc::new(vec![v; 4])
    }

    fn first_byte(img: &Image) -> u8 {
        img.bytes().unwrap()[0]
    }

    /// A link with no controller, and its hatch counts.
    fn link() -> (Arc<HatchTally>, Link) {
        let hatches = Arc::new(HatchTally::new());
        let l = Link::with_reader(hatches.clone(), Box::new(Pad::default));
        (hatches, l)
    }

    /// How long a test gives a blocked call to answer; a hang fails the
    /// test instead of stalling the run.
    const ANSWER: std::time::Duration = std::time::Duration::from_secs(10);

    #[test]
    fn the_newest_frame_wins_and_replaced_ones_are_counted() {
        let (hatches, link) = link();
        assert!(link.take_frame().is_none());
        for v in 1..=3 {
            link.show(1, 1, pixels(v));
        }
        assert_eq!(first_byte(&link.take_frame().unwrap()), 3);
        assert!(link.take_frame().is_none(), "taken once");
        assert_eq!(hatches.get(Hatch::FrameDropped), 2);
        // A frame taken but not shown is dropped too.
        link.show(1, 1, pixels(4));
        let _ = link.take_frame();
        link.not_shown();
        assert_eq!(hatches.get(Hatch::FrameDropped), 3);
        assert_eq!(link.take_log_counts(), (4, 3));
        assert_eq!(link.take_log_counts(), (0, 0));
        assert_eq!(hatches.get(Hatch::PresentFallback), 0);
    }

    #[test]
    fn attaching_to_a_closed_window_fails_at_once_and_is_counted() {
        let (hatches, link) = link();
        let link = Arc::new(link);
        link.close();
        let (tx, rx) = mpsc::channel();
        let l = link.clone();
        std::thread::spawn(move || tx.send(l.attach(Box::new(|_| unreachable!()))).unwrap());
        let e = rx
            .recv_timeout(ANSWER)
            .expect("attach blocked")
            .unwrap_err();
        assert!(e.contains("closed"), "{e}");
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
    }

    /// Has `link` tell the returned channel each time it wakes the window.
    fn wakes(link: &Link) -> mpsc::Receiver<()> {
        let (tx, rx) = mpsc::channel::<()>();
        link.set_wake(Box::new(move || {
            let _ = tx.send(());
        }));
        rx
    }

    /// Plays the window thread: answers the first request with `answer`,
    /// or closes when `answer` is none.
    fn window(link: &Arc<Link>, answer: Option<Result<(), String>>) -> std::thread::JoinHandle<()> {
        let woken = wakes(link);
        let l = link.clone();
        std::thread::spawn(move || {
            // Woken by the request, as the event loop would be.
            woken.recv().unwrap();
            let (_make, reply) = l.take_attach().expect("a request");
            match answer {
                Some(a) => reply.send(a).unwrap(),
                None => {
                    drop(reply);
                    l.close();
                }
            }
        })
    }

    #[test]
    fn a_presenter_failing_after_the_hand_over_is_counted() {
        let (hatches, link) = link();
        link.fell_back();
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
    }

    #[test]
    fn attach_blocks_for_the_window_answer() {
        let (hatches, link) = link();
        let link = Arc::new(link);
        let w = window(&link, Some(Ok(())));
        assert_eq!(link.attach(Box::new(|_| unreachable!())), Ok(()));
        w.join().unwrap();
        let w = window(&link, Some(Err("no device".into())));
        assert_eq!(
            link.attach(Box::new(|_| unreachable!())),
            Err("no device".into())
        );
        w.join().unwrap();
        // A window that closes with the request pending answers it too.
        let w = window(&link, None);
        let e = link.attach(Box::new(|_| unreachable!())).unwrap_err();
        assert!(e.contains("closed"), "{e}");
        w.join().unwrap();
        assert_eq!(hatches.get(Hatch::PresentFallback), 2);
    }

    #[test]
    fn a_second_attach_while_one_waits_is_refused_and_the_first_still_answered() {
        let (hatches, link) = link();
        let link = Arc::new(link);
        let woken = wakes(&link);
        let (tx, first) = mpsc::channel();
        let l = link.clone();
        std::thread::spawn(move || tx.send(l.attach(Box::new(|_| unreachable!()))).unwrap());
        // The first request is pending once it woke the window.
        woken.recv_timeout(ANSWER).expect("the first request");
        let (tx, second) = mpsc::channel();
        let l = link.clone();
        std::thread::spawn(move || tx.send(l.attach(Box::new(|_| unreachable!()))).unwrap());
        let e = second
            .recv_timeout(ANSWER)
            .expect("the second attach blocked")
            .unwrap_err();
        assert!(e.contains("already pending"), "{e}");
        let (_make, reply) = link.take_attach().expect("the first request");
        reply.send(Ok(())).unwrap();
        assert_eq!(first.recv_timeout(ANSWER).expect("attach blocked"), Ok(()));
        assert_eq!(hatches.get(Hatch::PresentFallback), 0);
    }

    #[test]
    fn a_closed_link_keeps_no_request() {
        let (_, link) = link();
        assert!(link.take_attach().is_none());
        link.close();
        assert!(link.take_attach().is_none());
    }

    #[test]
    fn the_stop_screen_closes_on_a_fresh_close_button_when_the_pad_is_read() {
        let held = Arc::new(Mutex::new(Pad::default()));
        let h = held.clone();
        let link = Link::with_reader(Arc::new(HatchTally::new()), Box::new(move || *lock(&h)));
        let woken = wakes(&link);
        // No stop screen: the close buttons are the title's.
        lock(&held).buttons = BUTTON_B;
        assert_eq!(link.pad().buttons, BUTTON_B);
        assert!(!link.close_asked());
        link.show_text(vec!["stopped".into()]);
        woken.try_recv().expect("show_text wakes the window");
        // Still held from before the stop: not a close.
        link.pad();
        assert!(!link.close_asked());
        lock(&held).buttons = 0;
        link.pad();
        lock(&held).buttons = BUTTON_BACK;
        link.pad();
        assert!(link.close_asked());
        woken.try_recv().expect("a close wakes the window");
    }

    #[test]
    fn text_and_monitor_pass_through_and_watchers_hear_changes_only() {
        let (_, link) = link();
        assert_eq!(link.take_text(), None);
        link.show_text(vec!["stopped".into()]);
        assert_eq!(link.take_text(), Some(vec!["stopped".to_string()]));
        assert_eq!(link.take_text(), None);
        assert_eq!(link.pad(), Pad::default());
        let heard = Arc::new(Mutex::new(Vec::new()));
        let h = heard.clone();
        link.watch_monitor(Box::new(move |m| {
            lock(&h).push(m.cloned());
            true
        }));
        // A watcher that stops listening is told once and then forgotten.
        let once = Arc::new(Mutex::new(0));
        let o = once.clone();
        link.watch_monitor(Box::new(move |_| {
            *lock(&o) += 1;
            false
        }));
        let one: Monitor = (r"\\.\DISPLAY1".into(), 60_000);
        link.set_monitor(Some(one.clone()));
        link.set_monitor(Some(one.clone()));
        let faster: Monitor = (r"\\.\DISPLAY1".into(), 144_000);
        link.set_monitor(Some(faster.clone()));
        assert_eq!(link.monitor(), Some(faster.clone()));
        assert_eq!(*lock(&heard), [None, Some(one), Some(faster)]);
        assert_eq!(*lock(&once), 1);
        link.presented();
        assert_eq!(link.presents(), 1);
    }

    #[test]
    fn record_drains_pacing_once() {
        use std::time::{Duration, Instant};
        const INTERVAL: Duration = Duration::from_millis(16);
        let (_, link) = link();
        let mut pacing = anaconda_measure::Pacing::new(INTERVAL).unwrap();
        let t = Instant::now();
        pacing.mark(t);
        pacing.mark(t + INTERVAL);
        link.pace(pacing.take().unwrap());
        let mut rec = Recorder::new();
        link.record(&mut rec);
        link.record(&mut rec);
        assert_eq!(rec.spreads().len(), 1);
    }
}
