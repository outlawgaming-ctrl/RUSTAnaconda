//! `anaconda-window`: the game window and the present loop (port plan C7,
//! `docs/design.md` §5 step 3).
//!
//! - [`Link`] is what the host and the window share: the newest frame (a
//!   newer one replaces it, counted as a hatch, so frames never queue up),
//!   the stop screen's text, the controller (read when the title asks) and
//!   the monitor.
//! - [`spawn`] opens the window on its own thread. Frames are presented
//!   through a [`Presenter`]: the CPU one ([`SoftPresenter`]: bilinear,
//!   letterboxed) until a GPU presenter is handed over with
//!   [`Link::attach`]. The D3D12 presenter (port plan C8) implements the
//!   trait; a failed hand-over is a counted hatch and frames stay on the CPU,
//!   and a GPU presenter that fails later hands frames back to the CPU,
//!   counted the same way.
//! - [`Vblank`] is a thread that signals the title's [`FrameEvent`] once a
//!   frame, from the monitor's vertical blank ([`Vsync`], waited on by a
//!   thread of its own that follows the window between monitors) or a
//!   [`Pacer`] clock standing in when the display is late, at another rate
//!   or missing. Title threads block on the event; nothing in this crate
//!   spins or polls, the window's event loop included.
//!
//! Everything but [`spawn`] and [`SoftPresenter`] runs and is tested with
//! no window, so the host can run headless ([`PresentMode::Headless`]).

pub mod blit;
pub mod frame_event;
pub mod link;
pub mod pacer;
pub mod pad;
pub mod present;
pub mod text;
pub mod timer;
pub mod vblank;
pub mod vsync;
mod window;
mod xinput;

pub use blit::{Image, Pixels};
pub use frame_event::{Closed, FrameEvent};
pub use link::{Link, Monitor};
pub use pacer::Pacer;
pub use pad::Pad;
pub use present::{MakePresenter, Presenter, SoftPresenter};
pub use vblank::{Display, OpenVblank, Vblank, WaitVblank};
pub use vsync::Vsync;
pub use window::{spawn, Config};
pub use xinput::Reader as PadReader;

use anaconda_switch::Switches;

/// Switch choosing where frames are shown.
pub const PRESENT_SWITCH: &str = "ANACONDA_PRESENT";

/// Where frames are shown, from [`PRESENT_SWITCH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    /// A window on the desktop.
    Window,
    /// Borderless full screen on the primary monitor.
    Fullscreen,
    /// No window: the frame event runs on the clock (tests, CI, capture).
    Headless,
}

impl PresentMode {
    /// The mode a switch word names.
    pub fn from_word(word: &str) -> Option<PresentMode> {
        match word {
            "window" => Some(PresentMode::Window),
            "fullscreen" => Some(PresentMode::Fullscreen),
            "none" => Some(PresentMode::Headless),
            _ => None,
        }
    }

    /// The mode the run's switches ask for.
    pub fn from_switches(switches: &Switches) -> Result<PresentMode, String> {
        let word = switches.choice(PRESENT_SWITCH);
        Self::from_word(word).ok_or_else(|| format!("{PRESENT_SWITCH}={word} has no present mode"))
    }

    /// `base` with this mode's screen setting; none when headless.
    pub fn config(self, base: Config) -> Option<Config> {
        match self {
            PresentMode::Window => Some(Config {
                fullscreen: false,
                ..base
            }),
            PresentMode::Fullscreen => Some(Config {
                fullscreen: true,
                ..base
            }),
            PresentMode::Headless => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::{Default as SwitchDefault, REGISTRY};

    #[test]
    fn every_present_word_has_a_mode() {
        let switch = REGISTRY
            .iter()
            .find(|s| s.name == PRESENT_SWITCH)
            .expect("registered");
        let SwitchDefault::Choice(words) = switch.default else {
            panic!("{PRESENT_SWITCH} is a choice");
        };
        for word in words {
            assert!(PresentMode::from_word(word).is_some(), "{word}");
        }
        assert_eq!(PresentMode::from_word("Window"), None);
        let defaults = Switches::defaults();
        assert_eq!(
            PresentMode::from_switches(&defaults),
            Ok(PresentMode::Window)
        );
    }

    #[test]
    fn modes_set_the_screen() {
        let base = Config {
            fullscreen: true,
            ..Config::default()
        };
        assert!(!PresentMode::Window.config(base).unwrap().fullscreen);
        assert!(
            PresentMode::Fullscreen
                .config(Config::default())
                .unwrap()
                .fullscreen
        );
        assert_eq!(PresentMode::Headless.config(base), None);
    }
}
