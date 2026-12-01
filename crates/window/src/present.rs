//! How frames reach the window. [`Presenter`] is what the window draws
//! through; [`SoftPresenter`] copies frames with the CPU (bilinear,
//! letterboxed, see [`crate::blit`]) and is used until a GPU presenter is
//! handed over with [`crate::Link::attach`], or when that fails. The D3D12
//! presenter (port plan C8: flip model, waitable swapchain, frame latency 2)
//! implements the same trait.

use crate::blit::{blit, Image};
use crate::link::Link;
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

/// The presenter the window draws through: the CPU one until a presenter
/// is handed over, and the CPU one again, counted, once that one fails.
/// Holds the window's choice so it is tested without a window.
#[derive(Default)]
pub(crate) struct Presenting {
    current: Option<Box<dyn Presenter>>,
    /// `current` is the presenter handed over, not the CPU one.
    handed_over: bool,
}

impl Presenting {
    /// Lets go of the presenter, so another can take the window over.
    pub(crate) fn release(&mut self) {
        self.current = None;
        self.handed_over = false;
    }

    /// Draws through `presenter`, handed over, from now on.
    pub(crate) fn hand_over(&mut self, presenter: Box<dyn Presenter>) {
        self.current = Some(presenter);
        self.handed_over = true;
    }

    /// Has the presenter follow the monitor's refresh (`refresh_mhz`).
    pub(crate) fn follow_refresh(&mut self, refresh_mhz: u32) {
        if let Some(p) = self.current.as_mut() {
            p.follow_refresh(refresh_mhz);
        }
    }

    /// Shows `frame` in a `width` x `height` window; whether it reached the
    /// screen. With no presenter yet, the CPU one `cpu` makes is used. A
    /// presenter handed over that fails (for good: the D3D12 one rebuilds
    /// on its own after a device loss) is replaced by the CPU one and
    /// counted once by `link` as a `PresentFallback`, rather than dropping
    /// every frame from then on; a failing CPU one has nothing to fall back
    /// to and is kept.
    pub(crate) fn present(
        &mut self,
        frame: &Image,
        width: u32,
        height: u32,
        cpu: impl FnOnce() -> Box<dyn Presenter>,
        link: &Link,
    ) -> bool {
        let p = self.current.get_or_insert_with(cpu);
        match p.present(frame, width, height) {
            Ok(shown) => shown,
            Err(e) => {
                eprintln!("window: present: {e}");
                if self.handed_over {
                    eprintln!("window: frames go to the CPU from now on");
                    // Released before the CPU one is made: it takes the
                    // window over on its first frame.
                    self.release();
                    link.fell_back();
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pad::Pad;
    use anaconda_measure::{Hatch, HatchTally};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Which stub presented, in order.
    type Calls = Rc<RefCell<Vec<&'static str>>>;

    /// A presenter that answers every present with `result`.
    struct Stub {
        name: &'static str,
        result: Result<bool, String>,
        calls: Calls,
    }

    impl Presenter for Stub {
        fn present(&mut self, _: &Image, _: u32, _: u32) -> Result<bool, String> {
            self.calls.borrow_mut().push(self.name);
            self.result.clone()
        }

        fn follow_refresh(&mut self, _refresh_mhz: u32) {}
    }

    fn stub(name: &'static str, result: Result<bool, String>, calls: &Calls) -> Box<dyn Presenter> {
        Box::new(Stub {
            name,
            result,
            calls: calls.clone(),
        })
    }

    fn link() -> (Arc<HatchTally>, Link) {
        let hatches = Arc::new(HatchTally::new());
        let l = Link::with_reader(hatches.clone(), Box::new(Pad::default));
        (hatches, l)
    }

    fn frame() -> Image {
        Image {
            width: 1,
            height: 1,
            rgba8: Arc::new(vec![0; 4]),
        }
    }

    #[test]
    fn a_failing_handed_over_presenter_gives_way_to_the_cpu_counted_once() {
        let (hatches, link) = link();
        let calls = Calls::default();
        let mut p = Presenting::default();
        p.hand_over(stub("gpu", Err("device gone".into()), &calls));
        let cpu = || stub("cpu", Ok(true), &calls);
        assert!(!p.present(&frame(), 4, 4, cpu, &link), "not shown");
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
        // From now on the CPU presents, and nothing more is counted.
        for _ in 0..2 {
            assert!(p.present(&frame(), 4, 4, cpu, &link));
        }
        assert_eq!(hatches.get(Hatch::PresentFallback), 1);
        assert_eq!(*calls.borrow(), ["gpu", "cpu", "cpu"]);
    }

    #[test]
    fn a_failing_cpu_presenter_is_kept_and_not_counted() {
        let (hatches, link) = link();
        let calls = Calls::default();
        let mut p = Presenting::default();
        let first = || stub("cpu 1", Err("no surface".into()), &calls);
        assert!(!p.present(&frame(), 4, 4, first, &link));
        let second = || stub("cpu 2", Ok(true), &calls);
        assert!(!p.present(&frame(), 4, 4, second, &link));
        assert_eq!(hatches.get(Hatch::PresentFallback), 0);
        assert_eq!(*calls.borrow(), ["cpu 1", "cpu 1"]);
    }

    #[test]
    fn a_working_handed_over_presenter_stays() {
        let (hatches, link) = link();
        let calls = Calls::default();
        let mut p = Presenting::default();
        p.hand_over(stub("gpu", Ok(true), &calls));
        let cpu = || stub("cpu", Ok(true), &calls);
        assert!(p.present(&frame(), 4, 4, cpu, &link));
        assert!(p.present(&frame(), 4, 4, cpu, &link));
        assert_eq!(hatches.get(Hatch::PresentFallback), 0);
        assert_eq!(*calls.borrow(), ["gpu", "gpu"]);
        // Released for another hand-over: the CPU draws until then.
        p.release();
        assert!(p.present(&frame(), 4, 4, cpu, &link));
        assert_eq!(*calls.borrow(), ["gpu", "gpu", "cpu"]);
    }
}
