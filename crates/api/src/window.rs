//! The title's `ShowWindow` and `CreateWindowExA` (§5 step 11, user32
//! forwards): served over the forwards to the host's, never activating the
//! window: every show command that would activate it is changed to its
//! no-activate form, and each window is made `WS_EX_NOACTIVATE`. A run in
//! the background must never take the owner's focus (owner, 2026-12-06),
//! and the title's window only needs to exist and pump messages. With
//! `ANACONDA_WINDOW_FOCUS=1` both pass through unchanged, for a person
//! working in the window.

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

/// `WS_EX_NOACTIVATE`.
const NO_ACTIVATE: u32 = 0x0800_0000;

/// `ShowWindow(window, command)`.
type Show = unsafe extern "system" fn(usize, i32) -> i32;
/// `CreateWindowExA(ex_style, class, name, style, x, y, width, height,
/// parent, menu, instance, param)`.
type Create = unsafe extern "system" fn(
    u32,
    usize,
    usize,
    u32,
    i32,
    i32,
    i32,
    i32,
    usize,
    usize,
    usize,
    usize,
) -> usize;

/// The host's `ShowWindow` and `CreateWindowExA`, found once.
static HOST: OnceLock<Option<usize>> = OnceLock::new();
static HOST_CREATE: OnceLock<Option<usize>> = OnceLock::new();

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
    let Some(host) = *HOST.get_or_init(|| os::host(c"ShowWindow")) else {
        return 0;
    };
    // SAFETY: the host export's signature; the arguments pass through.
    unsafe { std::mem::transmute::<usize, Show>(host)(window, inactive(command)) }
}

/// The title's `CreateWindowExA`: the host's, with `WS_EX_NOACTIVATE`, so
/// a window created visible does not take the focus either.
#[allow(clippy::too_many_arguments)]
extern "win64" fn create(
    ex_style: u32,
    class: usize,
    name: usize,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: usize,
    menu: usize,
    instance: usize,
    param: usize,
) -> usize {
    let Some(host) = *HOST_CREATE.get_or_init(|| os::host(c"CreateWindowExA")) else {
        return 0;
    };
    // SAFETY: the host export's signature; the title's arguments pass
    // through, the extended style with one bit more.
    unsafe {
        std::mem::transmute::<usize, Create>(host)(
            ex_style | NO_ACTIVATE,
            class,
            name,
            style,
            x,
            y,
            width,
            height,
            parent,
            menu,
            instance,
            param,
        )
    }
}

/// Serves the title's `ShowWindow` and `CreateWindowExA` imports, over the
/// forwards to the host's, unless `ANACONDA_WINDOW_FOCUS` is set.
pub(crate) fn serve<'a>(
    table: &mut HostTable,
    dlls: impl IntoIterator<Item = &'a anaconda_loader::imports::ImportDll>,
) {
    let focus = anaconda_switch::Switches::from_env()
        .map(|s| s.flag("ANACONDA_WINDOW_FOCUS"))
        .unwrap_or(false);
    if focus {
        return;
    }
    for slot in anaconda_loader::imports::slots(dlls) {
        if slot.name.ends_with("!ShowWindow") {
            // SAFETY: the export's signature, register arguments only; it
            // lives as long as the program.
            unsafe { table.insert(&slot.name, show as *const ()) };
        } else if slot.name.ends_with("!CreateWindowExA") {
            // SAFETY: as above; its stack arguments are passed on as the
            // same win64 call.
            unsafe { table.insert(&slot.name, create as *const ()) };
        }
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::CStr;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// The host `user32.dll`'s export `function`.
    pub(super) fn host(function: &CStr) -> Option<usize> {
        let name: Vec<u16> = "user32.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-ended system DLL name, kept loaded.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-ended name.
        unsafe { GetProcAddress(module, function.as_ptr().cast()) }.map(|f| f as usize)
    }
}

#[cfg(not(windows))]
mod os {
    /// Titles run only on Windows.
    pub(super) fn host(_: &std::ffi::CStr) -> Option<usize> {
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
