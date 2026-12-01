//! The window itself: a winit event loop on its own thread that presents the
//! newest frame, notes the monitor, and shows the stop screen. It sleeps
//! until something wakes it (a frame, text, a presenter hand-over, a close
//! request or a window event): no timer, so nothing here polls. Needs a
//! display, so it holds only glue; the logic it calls ([`crate::blit`],
//! [`crate::text`], [`crate::Link`]) is tested headless.

use crate::blit::{orgb_to_image, Image};
use crate::link::Link;
use crate::present::{Presenter, SoftPresenter};
use crate::text::text;
use anaconda_measure::{HatchTally, Pacing};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

/// How often, at most, the window logs frames handed over, dropped and
/// presented, and looks at its monitor again. Checked when the loop wakes,
/// never on a timer of its own.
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

/// Opens the window on a new thread. Hatches (frames never shown, failed
/// presenter hand-overs) are counted in `hatches`. `on_close` runs on that
/// thread when the player closes it, or after printing why no window could
/// be opened. Fails on a size or frame interval of zero, or when no thread
/// can start.
pub fn spawn(
    title: String,
    cfg: Config,
    hatches: Arc<HatchTally>,
    on_close: impl FnOnce() + Send + 'static,
) -> Result<Arc<Link>, String> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err(format!("window size {}x{} is empty", cfg.width, cfg.height));
    }
    let pace = Pacing::new(cfg.frame_interval)?;
    let link = Arc::new(Link::new(hatches));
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
    window: Option<Arc<Window>>,
    /// Made when first drawn with: the CPU one unless a GPU one was handed
    /// over.
    presenter: Option<Box<dyn Presenter>>,
    /// The presenter is the one handed over, not the CPU one.
    on_gpu: bool,
    /// Kept so a resize can redraw it.
    last: Option<Image>,
    /// Text shown instead of frames, for good.
    text: Option<Vec<String>>,
    /// Intervals between new frames as they are presented.
    pace: Pacing,
    /// Frames presented since `counted`, when the window last logged frames
    /// handed over, dropped and shown.
    presented: u32,
    counted: Instant,
}

impl App {
    fn new(title: String, cfg: Config, link: Arc<Link>, pace: Pacing) -> Self {
        App {
            title,
            cfg,
            link,
            window: None,
            presenter: None,
            on_gpu: false,
            last: None,
            text: None,
            pace,
            presented: 0,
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
            (Some(lines), _) => {
                let mut buf = vec![0; ww as usize * wh as usize];
                text(lines, &mut buf, ww, wh);
                orgb_to_image(&buf, ww, wh)
            }
            (None, Some(img)) => img.clone(),
            (None, None) => return false,
        };
        let p = self
            .presenter
            .get_or_insert_with(|| Box::new(SoftPresenter::new(w.clone())));
        match p.present(&picture, ww, wh) {
            Ok(shown) => shown,
            Err(e) => {
                eprintln!("window: present: {e}");
                if self.on_gpu {
                    // A GPU presenter that fails for good (it rebuilds on
                    // its own after a device loss) hands the window back to
                    // the CPU, counted, rather than dropping every frame.
                    eprintln!("window: frames go to the CPU from now on");
                    self.on_gpu = false;
                    self.presenter = Some(Box::new(SoftPresenter::new(w)));
                    self.link.fell_back();
                }
                false
            }
        }
    }

    /// Serves a pending presenter hand-over: the new presenter takes the
    /// window over from the CPU path, or frames stay on the CPU.
    fn serve_attach(&mut self) {
        // No window yet: the request waits in the link until there is one
        // (resumed wakes the loop again by creating it).
        let Some(w) = self.window.clone() else {
            return;
        };
        let Some((make, answer)) = self.link.take_attach() else {
            return;
        };
        // The CPU surface lets go of the window first.
        self.presenter = None;
        let made = make(w).map(|p| self.presenter = Some(p));
        self.on_gpu = made.is_ok();
        self.note_monitor();
        if let Err(e) = &made {
            eprintln!("window: frames stay on the CPU: {e}");
        }
        // The asker may have stopped waiting: nothing to tell then.
        let _ = answer.send(made);
        self.draw();
    }

    /// Presents the newest frame handed over, if any. A frame taken but not
    /// shown (the window is minimised, or the present failed) is counted as
    /// dropped. With the stop screen up, frames are taken and let go
    /// uncounted on purpose: the run has stopped, so they are not work the
    /// title expected to see, and the text stays on screen for good.
    fn present_next(&mut self) {
        if self.window.is_none() {
            // Kept in the link: a newer one replaces it (counted) or the
            // window shows it once it opens.
            return;
        }
        let Some(img) = self.link.take_frame() else {
            return;
        };
        if self.text.is_some() {
            return;
        }
        self.last = Some(img);
        if !self.draw() {
            self.link.not_shown();
            return;
        }
        self.presented += 1;
        self.link.presented();
        if let Some(s) = self.pace.frame(Instant::now()) {
            eprintln!("window: {s}");
            self.link.pace(s);
        }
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
                "window: [frames] handed over {handed}, dropped {dropped}, presented {}",
                self.presented
            );
        }
        self.presented = 0;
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
                // Serve what waited for the window.
                self.serve_attach();
                self.present_next();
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
            WindowEvent::Moved(_) => self.note_monitor(),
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
        if self.link.close_asked() {
            ev.exit();
            return;
        }
        self.serve_attach();
        if let Some(lines) = self.link.take_text() {
            self.text = Some(lines);
            self.draw();
        }
        // The newest frame only: frames never queue up. With a GPU
        // presenter, the swapchain's waitable object paces presents to the
        // refresh; the CPU path shows each frame as it comes.
        self.present_next();
        self.log_frames();
        ev.set_control_flow(ControlFlow::Wait);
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
        let hatches = Arc::new(HatchTally::new());
        assert!(spawn("t".into(), empty, hatches.clone(), || {}).is_err());
        let unpaced = Config {
            frame_interval: Duration::ZERO,
            ..Config::default()
        };
        assert!(spawn("t".into(), unpaced, hatches, || {}).is_err());
        assert_eq!(
            Config::default().frame_interval,
            Duration::from_nanos(16_666_666)
        );
    }
}
