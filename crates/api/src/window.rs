//! The title's `ShowWindow` (§5 step 11, user32 forwards): served over the
//! forward to the host's, with every command that would activate the
//! window changed to its no-activate form. A run in the background must
//! never take the owner's focus (owner, 2026-12-06), and the title's window
//! only needs to exist and pump messages.

use anaconda_native::HostTable;
use std::sync::OnceLock;

/// `SW_SHOWNORMAL`, `SW_SHOWMINIMIZED`, `SW_SHOWMAXIMIZED`, `SW_SHOW`,
/// `SW_RESTORE`, `SW_SHOWDEFAULT`.
const ACTIVATING: [i32; 6] = [1, 2, 3, 5, 9, 10];
/// `SW_SHOWNOACTIVATE`.
const SHOW_NO_ACTIVATE: i32 = 4;
/// `SW_SHOWMINNOACTIVE`.
const MINIMIZED_NO_ACTIVATE: i32 = 7;
/// See [`ACTIVATING`].
const SHOW_MINIMIZED: i32 = 2;

/// `ShowWindow(window, command)`.
type Show = unsafe extern "system" fn(usize, i32) -> i32;

/// The host's `ShowWindow`, found once.
static HOST: OnceLock<Option<usize>> = OnceLock::new();

/// The command the host is asked for in place of `command`: the same, but
/// never one that activates the window.
fn inactive(command: i32) -> i32 {
    match command {
        SHOW_MINIMIZED => MINIMIZED_NO_ACTIVATE,
        c if ACTIVATING.contains(&c) => SHOW_NO_ACTIVATE,
        c => c,
    }
}

/// The title's `ShowWindow`: the host's, never activating.
extern "win64" fn show(window: usize, command: i32) -> i32 {
    let Some(host) = *HOST.get_or_init(os::host) else {
        return 0;
    };
    // SAFETY: the host export's signature; the arguments pass through.
    unsafe { std::mem::transmute::<usize, Show>(host)(window, inactive(command)) }
}

/// Serves the title's `ShowWindow` imports, over the forward to the host's.
pub(crate) fn serve<'a>(
    table: &mut HostTable,
    dlls: impl IntoIterator<Item = &'a anaconda_loader::imports::ImportDll>,
) {
    for slot in anaconda_loader::imports::slots(dlls) {
        if slot.name.ends_with("!ShowWindow") {
            // SAFETY: the export's signature, register arguments only; it
            // lives as long as the program.
            unsafe { table.insert(&slot.name, show as *const ()) };
        }
    }
}

#[cfg(windows)]
mod os {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// The host `user32.dll`'s `ShowWindow`.
    pub(super) fn host() -> Option<usize> {
        let name: Vec<u16> = "user32.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-ended system DLL name, kept loaded.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-ended name.
        unsafe { GetProcAddress(module, c"ShowWindow".as_ptr().cast()) }.map(|f| f as usize)
    }
}

#[cfg(not(windows))]
mod os {
    /// Titles run only on Windows.
    pub(super) fn host() -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_command_activates_the_window() {
        for command in 0..=11 {
            assert!(
                !ACTIVATING.contains(&inactive(command)),
                "{command} -> {}",
                inactive(command)
            );
        }
        assert_eq!(inactive(5), SHOW_NO_ACTIVATE);
        assert_eq!(inactive(2), MINIMIZED_NO_ACTIVATE);
        assert_eq!(inactive(0), 0, "SW_HIDE is kept");
    }
}
