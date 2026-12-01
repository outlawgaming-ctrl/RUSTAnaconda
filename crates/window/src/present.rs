//! How frames reach the window. [`Presenter`] is what the window draws
//! through; [`SoftPresenter`] copies frames with the CPU (bilinear,
//! letterboxed, see [`crate::blit`]) and is used until a GPU presenter is
//! handed over with [`crate::Link::attach`], or when that fails. The D3D12
//! presenter (port plan C8: flip model, waitable swapchain, frame latency 2)
//! implements the same trait.

use crate::blit::{blit, Image};
use std::num::NonZeroU32;
use std::sync::Arc;
use winit::window::Window;

/// Shows frames in a window.
pub trait Presenter {
    /// Shows `frame` scaled to fit a `width` x `height` window, keeping its
    /// shape ([`crate::blit::fit`]); `Ok(false)` when nothing reached the
    /// screen (say the window is minimised), an error when the presenter
    /// failed.
    fn present(&mut self, frame: &Image, width: u32, height: u32) -> Result<bool, String>;

    /// The window's monitor refreshes at `refresh_mhz` millihertz now (0:
    /// not known), for a presenter that paces itself to it.
    fn follow_refresh(&mut self, refresh_mhz: u32);
}

/// Builds a presenter for the window, on the window's thread: handed to
/// [`crate::Link::attach`].
pub type MakePresenter = Box<dyn FnOnce(Arc<Window>) -> Result<Box<dyn Presenter>, String> + Send>;

type Surface = softbuffer::Surface<Arc<Window>, Arc<Window>>;

/// The CPU presenter: frames scaled into a `softbuffer` surface.
pub struct SoftPresenter {
    window: Arc<Window>,
    /// Made when first drawn to, so a GPU presenter handed over before the
    /// first frame never shares the window with one.
    surface: Option<Surface>,
}

impl SoftPresenter {
    /// A CPU presenter for `window`.
    pub fn new(window: Arc<Window>) -> SoftPresenter {
        SoftPresenter {
            window,
            surface: None,
        }
    }

    fn surface(&mut self) -> Result<&mut Surface, String> {
        if self.surface.is_none() {
            let cx = softbuffer::Context::new(self.window.clone()).map_err(|e| e.to_string())?;
            let s = Surface::new(&cx, self.window.clone()).map_err(|e| e.to_string())?;
            self.surface = Some(s);
        }
        Ok(self.surface.as_mut().expect("made above"))
    }
}

impl Presenter for SoftPresenter {
    fn present(&mut self, frame: &Image, width: u32, height: u32) -> Result<bool, String> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Ok(false);
        };
        let s = self.surface()?;
        s.resize(w, h).map_err(|e| e.to_string())?;
        let mut buf = s.buffer_mut().map_err(|e| e.to_string())?;
        blit(frame, &mut buf, width, height);
        buf.present().map_err(|e| e.to_string())?;
        Ok(true)
    }

    fn follow_refresh(&mut self, _refresh_mhz: u32) {
        // A CPU copy is shown when it is made; nothing to pace.
    }
}
