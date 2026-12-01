//! What the host and the window thread share: the bounded queue of frames
//! to present, the stop screen's text, the pad as last read, the monitor the
//! window is on, and the hand-over of a GPU presenter. No window is needed
//! to use or test it: without one, frames simply wait in the queue.

use crate::blit::{Image, Pixels};
use crate::pad::Pad;
use crate::present::MakePresenter;
use anaconda_measure::{Hatch, Recorder, Spread};
use std::collections::VecDeque;
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};

/// Frames handed over and not yet presented, at most: more drops the oldest.
/// A producer writes frames into [`QUEUE`] + 2 buffers in turn (the queued
/// ones, one taken but not yet presented, one being written).
pub const QUEUE: usize = 2;

/// Puts `x` at the back of `q`, dropping the front one first when `q`
/// already holds `cap` (at least one); whether one was dropped.
pub fn push_bounded<T>(q: &mut VecDeque<T>, x: T, cap: usize) -> bool {
    let full = q.len() >= cap.max(1);
    if full {
        q.pop_front();
    }
    q.push_back(x);
    full
}

/// Wakes the window's event loop. Set by the window thread once it runs.
pub(crate) type Wake = Box<dyn Fn() + Send>;

/// Whether the window presents with the presenter it was handed.
pub(crate) type Answer = mpsc::Sender<Result<(), String>>;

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

/// Counters the window thread adds to and [`Link::record`] drains.
#[derive(Debug, Default)]
struct Counts {
    /// Frames handed over since the window last logged them.
    handed: u32,
    /// Frames dropped unshown from a full queue, since the last log and
    /// since the last record.
    dropped_logged: u32,
    dropped_unrecorded: u64,
    /// Frames presented since the window opened.
    presents: u32,
    /// Presenters that could not be attached, since the last record.
    fallbacks_unrecorded: u64,
    /// Pacing summaries since the last record.
    spreads: Vec<Spread>,
}

/// Shared between the host and the window thread.
#[derive(Default)]
pub struct Link {
    /// Frames handed over and not yet presented, oldest first (at most
    /// [`QUEUE`]): each is presented in turn.
    frames: Mutex<VecDeque<Image>>,
    counts: Mutex<Counts>,
    text: Mutex<Option<Vec<String>>>,
    pad: Mutex<Pad>,
    wake: Mutex<Option<Wake>>,
    attach: Mutex<Attach>,
    /// The GDI name of the monitor the window is on, and its refresh in
    /// millihertz, as last seen.
    monitor: Mutex<Option<(String, u32)>>,
}

/// Every field is plain data, consistent between statements, so a panic on
/// another thread while one was held leaves nothing half done.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Link {
    /// Hands the window a new frame, shown after those before it; with
    /// [`QUEUE`] waiting already, the oldest of them is dropped unshown and
    /// counted as [`Hatch::FrameDropped`].
    pub fn show(&self, width: u32, height: u32, rgba8: Pixels) {
        let img = Image {
            width,
            height,
            rgba8,
        };
        let dropped = push_bounded(&mut lock(&self.frames), img, QUEUE);
        {
            let mut c = lock(&self.counts);
            c.handed += 1;
            if dropped {
                c.dropped_logged += 1;
                c.dropped_unrecorded += 1;
            }
        }
        self.wake();
    }

    /// Has the window present through the presenter `make` builds from now
    /// on, and blocks until the window answers. An error (the presenter
    /// could not be made, or the window is gone) leaves frames on the CPU
    /// path and is counted as [`Hatch::PresentFallback`].
    pub fn attach(&self, make: MakePresenter) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let asked = {
            let mut a = lock(&self.attach);
            match *a {
                Attach::Closed => false,
                _ => {
                    *a = Attach::Asked(make, tx);
                    true
                }
            }
        };
        let answer = if asked {
            self.wake();
            // The window answers, or drops the request when it closes.
            rx.recv()
                .unwrap_or_else(|_| Err("the window closed before taking the presenter".into()))
        } else {
            Err("the window is closed".into())
        };
        if answer.is_err() {
            lock(&self.counts).fallbacks_unrecorded += 1;
        }
        answer
    }

    /// Replaces the picture with these lines of text (green on dark, the
    /// newest at the bottom) for good: later frames are ignored, and Esc, B
    /// or Back closes the window.
    pub fn show_text(&self, lines: Vec<String>) {
        *lock(&self.text) = Some(lines);
        self.wake();
    }

    /// The GDI name of the monitor the window is on (as `\\.\DISPLAY1`)
    /// and its refresh in millihertz; none before the window opens or off
    /// Windows.
    pub fn monitor(&self) -> Option<(String, u32)> {
        lock(&self.monitor).clone()
    }

    /// Frames presented since the window opened.
    pub fn presents(&self) -> u32 {
        lock(&self.counts).presents
    }

    /// The controller as last read.
    pub fn pad(&self) -> Pad {
        *lock(&self.pad)
    }

    /// Adds what happened since the last call to `rec`: frames dropped
    /// unshown ([`Hatch::FrameDropped`]), presenters that could not be
    /// attached ([`Hatch::PresentFallback`]), and pacing summaries.
    pub fn record(&self, rec: &mut Recorder) {
        let (dropped, fallbacks, spreads) = {
            let mut c = lock(&self.counts);
            (
                std::mem::take(&mut c.dropped_unrecorded),
                std::mem::take(&mut c.fallbacks_unrecorded),
                std::mem::take(&mut c.spreads),
            )
        };
        for _ in 0..dropped {
            rec.hatch(Hatch::FrameDropped);
        }
        for _ in 0..fallbacks {
            rec.hatch(Hatch::PresentFallback);
        }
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

    /// The oldest queued frame, and whether more wait behind it; notes the
    /// queue's length in `most` first.
    pub(crate) fn next_frame(&self, most: &mut usize) -> (Option<Image>, bool) {
        let mut q = lock(&self.frames);
        *most = (*most).max(q.len());
        (q.pop_front(), !q.is_empty())
    }

    /// The text asked for since the last call.
    pub(crate) fn take_text(&self) -> Option<Vec<String>> {
        lock(&self.text).take()
    }

    pub(crate) fn set_pad(&self, pad: Pad) {
        *lock(&self.pad) = pad;
    }

    /// Only Windows names monitors the vertical-blank wait can open.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn set_monitor(&self, monitor: Option<(String, u32)>) {
        *lock(&self.monitor) = monitor;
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

    /// Puts back a request the window could not serve yet.
    pub(crate) fn put_back_attach(&self, make: MakePresenter, answer: Answer) {
        let mut a = lock(&self.attach);
        if let Attach::Idle = *a {
            *a = Attach::Asked(make, answer);
        }
        // Closed or asked again meanwhile: dropping `answer` answers this
        // request with an error.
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

    /// Frames handed over and dropped since the last call, for the log.
    pub(crate) fn take_log_counts(&self) -> (u32, u32) {
        let mut c = lock(&self.counts);
        (
            std::mem::take(&mut c.handed),
            std::mem::take(&mut c.dropped_logged),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn pixels(v: u8) -> Pixels {
        Arc::new(vec![v; 4])
    }

    fn first_byte(img: &Image) -> u8 {
        img.bytes().unwrap()[0]
    }

    #[test]
    fn queue_keeps_order_and_drops_the_oldest() {
        let mut q = VecDeque::new();
        assert!(!push_bounded(&mut q, 1, QUEUE));
        assert!(!push_bounded(&mut q, 2, QUEUE));
        // Full: 1 goes, 2 and 3 stay in order.
        assert!(push_bounded(&mut q, 3, QUEUE));
        assert_eq!(q, [2, 3]);
        assert_eq!(q.pop_front(), Some(2));
        assert!(!push_bounded(&mut q, 4, QUEUE));
        assert_eq!(q, [3, 4]);
        // A cap of 0 still holds the newest.
        let mut one = VecDeque::new();
        push_bounded(&mut one, 1, 0);
        assert!(push_bounded(&mut one, 2, 0));
        assert_eq!(one, [2]);
    }

    #[test]
    fn dropped_frames_are_counted_hatches() {
        let link = Link::default();
        for v in 1..=4 {
            link.show(1, 1, pixels(v));
        }
        let mut most = 0;
        let (f, more) = link.next_frame(&mut most);
        assert_eq!((first_byte(&f.unwrap()), more, most), (3, true, QUEUE));
        assert_eq!(link.take_log_counts(), (4, 2));
        assert_eq!(link.take_log_counts(), (0, 0));
        let mut rec = Recorder::new();
        link.record(&mut rec);
        // Drained once: a second record adds nothing.
        link.record(&mut rec);
        let s = rec.summary();
        assert_eq!(s.stats["hatch.FrameDropped"].total, 2.0);
        assert_eq!(s.stats["hatch.PresentFallback"].total, 0.0);
    }

    /// How long a test gives a blocked call to answer; a hang fails the
    /// test instead of stalling the run.
    const ANSWER: std::time::Duration = std::time::Duration::from_secs(10);

    #[test]
    fn attaching_to_a_closed_window_fails_at_once_and_is_counted() {
        let link = Arc::new(Link::default());
        link.close();
        let (tx, rx) = mpsc::channel();
        let l = link.clone();
        std::thread::spawn(move || tx.send(l.attach(Box::new(|_| unreachable!()))).unwrap());
        let e = rx
            .recv_timeout(ANSWER)
            .expect("attach blocked")
            .unwrap_err();
        assert!(e.contains("closed"), "{e}");
        let mut rec = Recorder::new();
        link.record(&mut rec);
        assert_eq!(rec.summary().stats["hatch.PresentFallback"].total, 1.0);
    }

    /// Plays the window thread: answers the first request with `answer`,
    /// or closes when `answer` is none.
    fn window(link: &Arc<Link>, answer: Option<Result<(), String>>) -> std::thread::JoinHandle<()> {
        let (tx, rx) = mpsc::channel::<()>();
        let l = link.clone();
        link.set_wake(Box::new(move || {
            let _ = tx.send(());
        }));
        std::thread::spawn(move || {
            // Woken by the request, as the event loop would be.
            rx.recv().unwrap();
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
    fn attach_blocks_for_the_window_answer() {
        let link = Arc::new(Link::default());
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
        let mut rec = Recorder::new();
        link.record(&mut rec);
        assert_eq!(rec.summary().stats["hatch.PresentFallback"].total, 2.0);
    }

    #[test]
    fn a_request_put_back_waits_and_a_closed_link_keeps_none() {
        let link = Link::default();
        assert!(link.take_attach().is_none());
        let (tx, rx) = mpsc::channel();
        link.put_back_attach(Box::new(|_| unreachable!()), tx);
        assert!(link.take_attach().is_some());
        // Taken and dropped: the asker hears it.
        assert!(rx.recv().is_err());
        let (tx, rx) = mpsc::channel();
        link.close();
        link.put_back_attach(Box::new(|_| unreachable!()), tx);
        assert!(rx.recv().is_err());
        assert!(link.take_attach().is_none());
    }

    #[test]
    fn text_pad_and_monitor_pass_through() {
        let link = Link::default();
        assert_eq!(link.take_text(), None);
        link.show_text(vec!["stopped".into()]);
        assert_eq!(link.take_text(), Some(vec!["stopped".to_string()]));
        assert_eq!(link.take_text(), None);
        let pad = Pad {
            buttons: 1,
            ..Pad::default()
        };
        link.set_pad(pad);
        assert_eq!(link.pad(), pad);
        assert_eq!(link.monitor(), None);
        link.set_monitor(Some((r"\\.\DISPLAY1".into(), 60_000)));
        assert_eq!(link.monitor().unwrap().1, 60_000);
        link.presented();
        assert_eq!(link.presents(), 1);
    }
}
