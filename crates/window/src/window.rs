//! The window itself: a winit event loop on its own thread that presents the
//! queued frames, reads the controller, notes the monitor, and shows the
//! stop screen. Needs a display, so it holds only glue; the logic it calls
//! ([`crate::blit`], [`crate::text`], [`crate::pad`], [`crate::Link`]) is
//! tested headless.

use crate::blit::{orgb_to_image, Image};
use crate::link::Link;
use crate::pad::{filtered, Pad, BUTTON_B, BUTTON_BACK};
use crate::present::{Presenter, SoftPresenter};
use crate::text::text;
use crate::xinput;
use anaconda_measure::Pacing;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

/// How often the controller is read while no frame is waiting: about
/// 250 Hz. XInput has no change notification, so it can only be asked;
/// frames do not wait for this, they wake the loop when handed over.
const INPUT_POLL: Duration = Duration::from_millis(4);

/// How often the window logs frames handed over, dropped and presented,
/// and looks at its monitor again.
const LOG_PERIOD: Duration = Duration::from_secs(1);

/// The console's usual output size, and a 60 Hz title's frame interval.
const DEFAULT_WIDTH: u32 = 1280;
const DEFAULT_HEIGHT: u32 = 720;
const DEFAULT_RATE_HZ: u32 = 60;

/// How the window opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub width: u32,
    pub height: u32,
    /// Borderless full screen on the primary monitor, never exclusive: an
    /// exclusive window stays above every app, screen capture (streaming)
    /// cannot see it, and it changes the monitor's refresh rate.
    pub fullscreen: bool,
    /// The frame interval the title asked for: presents further apart than
    /// half again this are hitches in the pacing summaries.
    pub frame_interval: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            fullscreen: false,
            frame_interval: Duration::from_secs(1) / DEFAULT_RATE_HZ,
        }
    }
}

/// Closes the link when the window thread ends, however it ends, so a
/// pending [`Link::attach`] is answered instead of blocking for good.
struct CloseOnDrop(Arc<Link>);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Opens the window on a new thread. `on_close` runs on that thread when the
/// player closes it, or after printing why no window could be opened. Fails
/// on a size or frame interval of zero, or when no thread can start.
pub fn spawn(
    title: String,
    cfg: Config,
    on_close: impl FnOnce() + Send + 'static,
) -> Result<Arc<Link>, String> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err(format!("window size {}x{} is empty", cfg.width, cfg.height));
    }
    let pace = Pacing::new(cfg.frame_interval)?;
    let link = Arc::new(Link::default());
    let l = link.clone();
    std::thread::Builder::new()
        .name("window".into())
        .spawn(move || {
            let _close = CloseOnDrop(l.clone());
            match event_loop() {
                Ok(ev) => {
                    let proxy = ev.create_proxy();
                    l.set_wake(Box::new(move || {
                        // Fails only once the loop has ended: nothing to wake.
                        let _ = proxy.send_event(());
                    }));
                    if let Err(e) = ev.run_app(&mut App::new(title, cfg, l.clone(), pace)) {
                        eprintln!("window: {e}");
                    }
                }
                Err(e) => eprintln!("window: cannot open one: {e}"),
            }
            on_close();
        })
        .map_err(|e| format!("cannot start the window thread: {e}"))?;
    Ok(link)
}

fn event_loop() -> Result<EventLoop<()>, winit::error::EventLoopError> {
    let mut b = EventLoop::builder();
    #[cfg(windows)]
    winit::platform::windows::EventLoopBuilderExtWindows::with_any_thread(&mut b, true);
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        winit::platform::x11::EventLoopBuilderExtX11::with_any_thread(&mut b, true);
        winit::platform::wayland::EventLoopBuilderExtWayland::with_any_thread(&mut b, true);
    }
    b.build()
}

struct App {
    title: String,
    cfg: Config,
    link: Arc<Link>,
    /// The last pad state written to the log: buttons and triggers.
    logged: (u16, u8, u8),
    pad: xinput::Reader,
    window: Option<Arc<Window>>,
    /// Made when first drawn with: the CPU one unless a GPU one was handed
    /// over.
    presenter: Option<Box<dyn Presenter>>,
    /// Kept so a resize can redraw it.
    last: Option<Image>,
    /// Text shown instead of frames, and whether the close buttons have
    /// been seen up since (so a button held at the stop does not close it).
    text: Option<(Vec<String>, bool)>,
    /// Intervals between new frames as they are presented.
    pace: Pacing,
    /// Frames presented, and the most queued at once, since `counted`,
    /// when the window last logged frames handed over, dropped and shown.
    presented: u32,
    queued: usize,
    counted: Instant,
}

impl App {
    fn new(title: String, cfg: Config, link: Arc<Link>, pace: Pacing) -> Self {
        App {
            title,
            cfg,
            link,
            logged: (0, 0, 0),
            pad: xinput::Reader::default(),
            window: None,
            presenter: None,
            last: None,
            text: None,
            pace,
            presented: 0,
            queued: 0,
            counted: Instant::now(),
        }
    }

    /// Notes the window's monitor and refresh for the vertical-blank
    /// thread, and has the presenter follow the refresh.
    fn note_monitor(&mut self) {
        let Some(m) = self.window.as_ref().and_then(|w| w.current_monitor()) else {
            return;
        };
        let mhz = m.refresh_rate_millihertz().unwrap_or(0);
        if let Some(p) = self.presenter.as_mut() {
            p.follow_refresh(mhz);
        }
        #[cfg(windows)]
        {
            use winit::platform::windows::MonitorHandleExtWindows;
            self.link.set_monitor(Some((m.native_id(), mhz)));
        }
    }

    /// Shows the text or the last frame; whether it reached the screen.
    fn draw(&mut self) -> bool {
        let Some(w) = self.window.clone() else {
            return false;
        };
        let size = w.inner_size();
        let (ww, wh) = (size.width, size.height);
        if ww == 0 || wh == 0 {
            return false;
        }
        let picture = match (&self.text, &self.last) {
            (Some((lines, _)), _) => {
                let mut buf = vec![0; ww as usize * wh as usize];
                text(lines, &mut buf, ww, wh);
                orgb_to_image(&buf, ww, wh)
            }
            (None, Some(img)) => img.clone(),
            (None, None) => return false,
        };
        let p = self
            .presenter
            .get_or_insert_with(|| Box::new(SoftPresenter::new(w)));
        match p.present(&picture, ww, wh) {
            Ok(shown) => shown,
            Err(e) => {
                eprintln!("window: present: {e}");
                false
            }
        }
    }

    /// Serves a pending presenter hand-over: the new presenter takes the
    /// window over from the CPU path, or frames stay on the CPU.
    fn serve_attach(&mut self) {
        let Some((make, answer)) = self.link.take_attach() else {
            return;
        };
        let Some(w) = self.window.clone() else {
            // No window yet: asked again next turn.
            self.link.put_back_attach(make, answer);
            return;
        };
        // The CPU surface lets go of the window first.
        self.presenter = None;
        let made = make(w).map(|p| self.presenter = Some(p));
        self.note_monitor();
        if let Err(e) = &made {
            eprintln!("window: frames stay on the CPU: {e}");
        }
        // The asker may have stopped waiting: nothing to tell then.
        let _ = answer.send(made);
        self.draw();
    }

    /// One line per change of buttons or triggers, so a log shows what the
    /// title was given when controls misbehave.
    fn log_pad(&mut self, pad: Pad) {
        let key = (pad.buttons, pad.lt, pad.rt);
        if key != self.logged {
            self.logged = key;
            eprintln!(
                "window: pad buttons {:#06x} lt {} rt {}",
                key.0, key.1, key.2
            );
        }
    }

    /// Presents the oldest queued frame, if any; whether more wait.
    fn present_next(&mut self) -> bool {
        let (fresh, more) = self.link.next_frame(&mut self.queued);
        if let Some(img) = fresh.filter(|_| self.text.is_none()) {
            self.last = Some(img);
            if self.draw() {
                self.presented += 1;
                self.link.presented();
                if let Some(s) = self.pace.frame(Instant::now()) {
                    eprintln!("window: {s}");
                    self.link.pace(s);
                }
            }
        }
        more
    }

    fn log_frames(&mut self) {
        if self.counted.elapsed() < LOG_PERIOD {
            return;
        }
        self.counted = Instant::now();
        self.note_monitor();
        let (handed, dropped) = self.link.take_log_counts();
        if handed + self.presented > 0 {
            eprintln!(
                "window: [frames] handed over {handed}, dropped {dropped}, presented {}, queued at most {}",
                self.presented, self.queued
            );
        }
        (self.presented, self.queued) = (0, 0);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, ev: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let c = self.cfg;
        let fullscreen = c.fullscreen.then(|| {
            Fullscreen::Borderless(
                ev.primary_monitor()
                    .or_else(|| ev.available_monitors().next()),
            )
        });
        let attrs = Window::default_attributes()
            .with_title(self.title.clone())
            .with_inner_size(winit::dpi::LogicalSize::new(
                f64::from(c.width),
                f64::from(c.height),
            ))
            .with_fullscreen(fullscreen);
        match ev.create_window(attrs) {
            Ok(w) => {
                self.window = Some(Arc::new(w));
                self.note_monitor();
            }
            Err(e) => {
                eprintln!("window: {e}");
                ev.exit();
            }
        }
    }

    fn window_event(&mut self, ev: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        match e {
            WindowEvent::CloseRequested => ev.exit(),
            WindowEvent::KeyboardInput { event, .. } => {
                let escape = event.physical_key == PhysicalKey::Code(KeyCode::Escape);
                if escape && event.state == ElementState::Pressed && self.text.is_some() {
                    ev.exit();
                }
            }
            WindowEvent::Resized(_) | WindowEvent::RedrawRequested => {
                self.draw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, ev: &ActiveEventLoop) {
        let pad = filtered(self.pad.read());
        self.log_pad(pad);
        self.link.set_pad(pad);
        self.serve_attach();
        if let Some(lines) = self.link.take_text() {
            self.text = Some((lines, false));
            self.draw();
        }
        if let Some((_, armed)) = self.text.as_mut() {
            let held = pad.buttons & (BUTTON_B | BUTTON_BACK) != 0;
            if *armed && held {
                ev.exit();
            }
            *armed |= !held;
        }
        // One frame a turn, oldest first: with a GPU presenter's swapchain
        // full, a present waits for the next refresh, so queued frames are
        // shown one a refresh, in order.
        let more = self.present_next();
        self.log_frames();
        ev.set_control_flow(match more {
            true => ControlFlow::Poll,
            false => ControlFlow::WaitUntil(Instant::now() + INPUT_POLL),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_configs_are_refused_before_a_window_opens() {
        let empty = Config {
            width: 0,
            ..Config::default()
        };
        assert!(spawn("t".into(), empty, || {}).is_err());
        let unpaced = Config {
            frame_interval: Duration::ZERO,
            ..Config::default()
        };
        assert!(spawn("t".into(), unpaced, || {}).is_err());
        assert_eq!(
            Config::default().frame_interval,
            Duration::from_nanos(16_666_666)
        );
    }
}
