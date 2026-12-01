//! The first connected XInput controller (Windows); no controller elsewhere.

#[cfg(windows)]
mod sys {
    use crate::pad::{Pad, BUTTON_GUIDE};

    #[repr(C)]
    #[derive(Default)]
    struct State {
        packet: u32,
        buttons: u16,
        lt: u8,
        rt: u8,
        lx: i16,
        ly: i16,
        rx: i16,
        ry: i16,
    }

    #[link(name = "xinput")]
    extern "system" {
        fn XInputGetState(user: u32, state: *mut State) -> u32;
    }

    /// `ERROR_SUCCESS`.
    const OK: u32 = 0;

    /// The reading of XInput port `user`, none when nothing is there.
    pub fn get(user: u32) -> Option<Pad> {
        let mut s = State::default();
        // SAFETY: `s` is a valid XINPUT_STATE for the call to fill.
        (unsafe { XInputGetState(user, &mut s) } == OK).then_some(Pad {
            // Bit for bit the console's layout; the guide button is the
            // system's, not the title's.
            buttons: s.buttons & !BUTTON_GUIDE,
            lt: s.lt,
            rt: s.rt,
            lx: s.lx,
            ly: s.ly,
            rx: s.rx,
            ry: s.ry,
        })
    }
}

#[cfg(windows)]
pub use windows::Reader;

#[cfg(windows)]
mod windows {
    use crate::pad::Pad;
    use std::time::{Duration, Instant};

    /// XInput serves ports 0 to 3.
    const PORTS: std::ops::Range<u32> = 0..4;
    /// Asking an empty port is slow, so ports are searched again at most
    /// this often.
    const SEARCH_AGAIN: Duration = Duration::from_secs(1);

    /// The first connected controller.
    #[derive(Default)]
    pub struct Reader {
        port: Option<u32>,
        searched: Option<Instant>,
    }

    impl Reader {
        /// The controller's raw reading; centred when none is connected.
        pub fn read(&mut self) -> Pad {
            if let Some(p) = self.port.and_then(super::sys::get) {
                return p;
            }
            self.port = None;
            if self.searched.is_some_and(|t| t.elapsed() < SEARCH_AGAIN) {
                return Pad::default();
            }
            self.searched = Some(Instant::now());
            for user in PORTS {
                if let Some(p) = super::sys::get(user) {
                    eprintln!("window: controller on XInput port {user}");
                    self.port = Some(user);
                    return p;
                }
            }
            Pad::default()
        }
    }
}

/// shortcut: no controller off Windows; add one if the host ever runs the
/// title on another system.
#[cfg(not(windows))]
#[derive(Default)]
pub struct Reader(());

#[cfg(not(windows))]
impl Reader {
    /// Always centred.
    pub fn read(&mut self) -> crate::pad::Pad {
        crate::pad::Pad::default()
    }
}
