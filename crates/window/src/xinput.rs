//! The first connected XInput controller (Windows); no controller elsewhere.

#[cfg(windows)]
mod sys {
    use crate::pad::{Pad, BUTTON_GUIDE};
    use std::sync::OnceLock;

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

    type GetState = unsafe extern "system" fn(user: u32, state: *mut State) -> u32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> isize;
        fn GetProcAddress(module: isize, name: *const u8) -> Option<GetState>;
    }

    /// `XInputGetState`, from `xinput1_4.dll` loaded at the first reading,
    /// not at process start: once loaded, XInput starts its input host on
    /// a pool thread, and on the Agility SDK that start ended the process
    /// in a fast fail when it ran beside the SDK's device factory.
    fn xinput_get_state() -> Option<GetState> {
        static GET: OnceLock<Option<GetState>> = OnceLock::new();
        *GET.get_or_init(|| {
            let name: Vec<u16> = "xinput1_4.dll".encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-ended system DLL name; the module stays loaded.
            let module = unsafe { LoadLibraryW(name.as_ptr()) };
            if module == 0 {
                eprintln!("window: xinput1_4.dll did not load: no controller");
                return None;
            }
            // SAFETY: a loaded module and a NUL-ended name; the export has
            // the type `GetState` names.
            unsafe { GetProcAddress(module, c"XInputGetState".as_ptr().cast()) }
        })
    }

    /// `ERROR_SUCCESS`.
    const OK: u32 = 0;

    /// The reading of XInput port `user`, none when nothing is there.
    pub fn get(user: u32) -> Option<Pad> {
        let get_state = xinput_get_state()?;
        let mut s = State::default();
        // SAFETY: `s` is a valid XINPUT_STATE for the call to fill.
        (unsafe { get_state(user, &mut s) } == OK).then_some(Pad {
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
