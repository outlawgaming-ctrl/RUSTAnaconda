//! The title's command line, `atexit` and unhandled-exception filter, served by the host (§5 step 1, host
//! functions). The C runtime's own functions would hand the title the
//! host's command line (`anaconda-host --title ...`); a console title is
//! started with none, so it sees only its own name.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::{c_char, c_int};
use std::sync::atomic::{AtomicPtr, Ordering};

/// The name the title's `argv[0]` holds.
// shortcut: a fixed name, not the executable's; pass the real one when a
// title is found to read it.
pub(crate) const ARGV0: &std::ffi::CStr = c"title.exe";

/// A pointer the title only reads, shared by every thread.
#[repr(transparent)]
struct Shared<T>(T);
// SAFETY: the pointers name immutable statics.
unsafe impl<T> Sync for Shared<T> {}

static ARGC: c_int = 1;
static ARGV: Shared<[*const c_char; 2]> = Shared([ARGV0.as_ptr(), std::ptr::null()]);
static ARGV_POINTER: Shared<*const *const c_char> = Shared(ARGV.0.as_ptr());

extern "win64" fn p_argc() -> *const c_int {
    &ARGC
}

extern "win64" fn p_argv() -> *const *const *const c_char {
    &ARGV_POINTER.0
}

/// Success: `argc` and `argv` are already set.
extern "win64" fn configure_narrow_argv(_mode: c_int) -> c_int {
    0
}

/// The command line after the program name: empty.
extern "win64" fn narrow_winmain_command_line() -> *const c_char {
    c"".as_ptr()
}

/// The whole command line, as `GetCommandLineA` gives it: the program name
/// alone, matching `argv`, so no switch the title tests for is on.
const COMMAND_LINE: &std::ffi::CStr = ARGV0;
/// The same, in UTF-16 (the name is ASCII), for `GetCommandLineW`.
static COMMAND_LINE_W: [u16; COMMAND_LINE.to_bytes().len() + 1] = {
    let mut w = [0u16; COMMAND_LINE.to_bytes().len() + 1];
    let mut i = 0;
    while i < COMMAND_LINE.to_bytes().len() {
        w[i] = COMMAND_LINE.to_bytes()[i] as u16;
        i += 1;
    }
    w
};

extern "win64" fn get_command_line_a() -> *const c_char {
    COMMAND_LINE.as_ptr()
}

extern "win64" fn get_command_line_w() -> *const u16 {
    COMMAND_LINE_W.as_ptr()
}

/// The filter the title last set.
// shortcut: one per process, as on the console; move it into the run
// context if two titles ever share a process.
static FILTER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Keeps the title's unhandled-exception filter and returns the one before
/// it. Counted, as the host never calls it.
extern "win64" fn set_unhandled_exception_filter(filter: *mut ()) -> *mut () {
    with_run(|r| r.hatches.add(Hatch::ExceptionFilterNotRun));
    FILTER.swap(filter, Ordering::AcqRel)
}

/// The C runtime's invalid-parameter and pure-call handlers the title last
/// set.
// shortcut: one per process, as FILTER.
static INVALID_PARAMETER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static PURECALL: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// `_set_invalid_parameter_handler`: kept, counted as never run, and the
/// one before returned.
extern "win64" fn set_invalid_parameter_handler(handler: *mut ()) -> *mut () {
    with_run(|r| r.hatches.add(Hatch::ExceptionFilterNotRun));
    INVALID_PARAMETER.swap(handler, Ordering::AcqRel)
}

/// `_set_purecall_handler`: as `_set_invalid_parameter_handler`.
extern "win64" fn set_purecall_handler(handler: *mut ()) -> *mut () {
    with_run(|r| r.hatches.add(Hatch::ExceptionFilterNotRun));
    PURECALL.swap(handler, Ordering::AcqRel)
}

/// What a lifecycle registration points at: only its address is used.
static REGISTRATION: u8 = 0;

/// `RegisterAppStateChangeNotification(routine, context, registration)` and
/// `RegisterAppConstrainedChangeNotification`, same shape: accepted, with a
/// registration the host owns. The routine is never called: the host never
/// suspends or constrains the title, so the console would not call it
/// either.
// shortcut: no suspend or constrained state; call the routine when the host
// pauses the title (a minimised window, say).
extern "win64" fn register_change_notification(
    _routine: *const (),
    _context: *const (),
    registration: *mut *const u8,
) -> u32 {
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the title's out-pointer, not null.
    unsafe { *registration = &REGISTRATION };
    0
}

/// `Unregister...ChangeNotification(registration)`: nothing to release.
extern "win64" fn unregister_change_notification(_registration: *const u8) {}

const ERROR_INVALID_PARAMETER: u32 = 87;

/// The lifecycle functions, by their name in the app-notify API set.
const APP_NOTIFY: &[(&str, *const ())] = &[
    (
        "RegisterAppConstrainedChangeNotification",
        register_change_notification as *const (),
    ),
    (
        "RegisterAppStateChangeNotification",
        register_change_notification as *const (),
    ),
    (
        "UnregisterAppConstrainedChangeNotification",
        unregister_change_notification as *const (),
    ),
    (
        "UnregisterAppStateChangeNotification",
        unregister_change_notification as *const (),
    ),
];

/// Registers a function to run at exit: accepted, and counted as dropped.
// shortcut: the function never runs, as the host does not serve `exit`
// yet; keep the list and run it there when it does.
extern "win64" fn crt_atexit(_function: *const ()) -> c_int {
    with_run(|r| r.hatches.add(Hatch::AtExitDropped));
    0
}

/// Registers the main thread's `thread_local` destructors, run at exit:
/// accepted, and counted as dropped, as `_crt_atexit`.
extern "win64" fn register_thread_local_exe_atexit_callback(_callback: *const ()) {
    with_run(|r| r.hatches.add(Hatch::AtExitDropped));
}

/// The functions served here, by their C runtime name.
const CRT: &[(&str, *const ())] = &[
    ("__p___argc", p_argc as *const ()),
    ("__p___argv", p_argv as *const ()),
    ("_configure_narrow_argv", configure_narrow_argv as *const ()),
    ("_crt_atexit", crt_atexit as *const ()),
    (
        "_set_invalid_parameter_handler",
        set_invalid_parameter_handler as *const (),
    ),
    ("_set_purecall_handler", set_purecall_handler as *const ()),
    (
        "_get_narrow_winmain_command_line",
        narrow_winmain_command_line as *const (),
    ),
    (
        "_register_thread_local_exe_atexit_callback",
        register_thread_local_exe_atexit_callback as *const (),
    ),
];

/// The functions served here from `vcruntime140.dll`, which also exports
/// the pure-call setter.
const VCRUNTIME: &[(&str, *const ())] =
    &[("_set_purecall_handler", set_purecall_handler as *const ())];

/// The functions served here, by their Win32 name.
const WIN32: &[(&str, *const ())] = &[
    ("GetCommandLineA", get_command_line_a as *const ()),
    ("GetCommandLineW", get_command_line_w as *const ()),
    (
        "SetUnhandledExceptionFilter",
        set_unhandled_exception_filter as *const (),
    ),
];

/// The host function for the import `name` (`dll!function`), if it is one
/// of these, from the DLL or API set that exports it.
fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    let list = if dll.starts_with("api-ms-win-crt-runtime-") || dll == "ucrtbase.dll" {
        CRT
    } else if dll == "vcruntime140.dll" {
        VCRUNTIME
    } else if dll.starts_with("api-ms-win-core-psm-appnotify-") {
        APP_NOTIFY
    } else if dll.starts_with("api-ms-win-core-processenvironment-")
        || dll.starts_with("api-ms-win-core-errorhandling-")
        || dll == "kernel32.dll"
        || dll == "kernelbase.dll"
    {
        WIN32
    } else {
        return None;
    };
    list.iter().find(|(n, _)| *n == function).map(|&(_, f)| f)
}

/// Serves each import of `dlls` that is one of these, replacing any
/// forward.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: each is an `extern "win64"` function with the C
            // runtime function's signature, taking no stack arguments, and
            // lives as long as the program.
            unsafe { table.insert(&slot.name, f) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn the_title_sees_only_its_own_name() {
        // SAFETY: the pointers name the statics above.
        unsafe {
            assert_eq!(*p_argc(), 1);
            let argv = *p_argv();
            assert_eq!(CStr::from_ptr(*argv), ARGV0);
            assert!((*argv.add(1)).is_null());
            assert_eq!(CStr::from_ptr(narrow_winmain_command_line()), c"");
        }
        assert_eq!(configure_narrow_argv(1), 0);
        assert_eq!(crt_atexit(std::ptr::null()), 0);
        register_thread_local_exe_atexit_callback(std::ptr::null());
    }

    #[test]
    fn the_command_line_is_the_program_name_in_both_widths() {
        // SAFETY: both name the statics above, NUL-terminated.
        unsafe {
            assert_eq!(CStr::from_ptr(get_command_line_a()), ARGV0);
            let w = get_command_line_w();
            let len = (0..).take_while(|&i| *w.add(i) != 0).count();
            let text = String::from_utf16(std::slice::from_raw_parts(w, len)).unwrap();
            assert_eq!(text.as_bytes(), ARGV0.to_bytes());
        }
    }

    #[test]
    fn the_exception_filter_returns_the_one_before() {
        let a = 0x1000 as *mut ();
        let b = 0x2000 as *mut ();
        let before = set_unhandled_exception_filter(a);
        assert_eq!(set_unhandled_exception_filter(b), a);
        assert_eq!(set_unhandled_exception_filter(before), b);
    }

    #[test]
    fn the_crt_handlers_return_the_ones_before() {
        let a = 0x1000 as *mut ();
        for set in [set_invalid_parameter_handler, set_purecall_handler] {
            let before = set(a);
            assert_eq!(set(before), a);
        }
    }

    #[test]
    fn lifecycle_registrations_are_accepted() {
        let mut registration = std::ptr::null();
        assert_eq!(
            register_change_notification(std::ptr::null(), std::ptr::null(), &mut registration),
            0
        );
        assert!(!registration.is_null());
        unregister_change_notification(registration);
        assert_eq!(
            register_change_notification(std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
            ERROR_INVALID_PARAMETER
        );
        assert!(
            own("api-ms-win-core-psm-appnotify-l1-1-0.dll!RegisterAppStateChangeNotification")
                .is_some()
        );
        assert!(own("api-ms-win-crt-runtime-l1-1-0.dll!_set_purecall_handler").is_some());
        assert!(own("VCRUNTIME140.dll!_set_purecall_handler").is_some());
        assert_eq!(own("vcruntime140.dll!memcpy"), None);
    }

    #[test]
    fn only_these_imports_are_served() {
        assert_eq!(
            own("api-ms-win-crt-runtime-l1-1-0.dll!__p___argv"),
            Some(p_argv as *const ())
        );
        assert!(own("UCRTBASE.dll!_configure_narrow_argv").is_some());
        assert_eq!(own("other.dll!__p___argv"), None);
        assert_eq!(own("api-ms-win-crt-runtime-l1-1-0.dll!exit"), None);
        assert_eq!(
            own("api-ms-win-core-processenvironment-l1-1-0.dll!GetCommandLineA"),
            Some(get_command_line_a as *const ())
        );
        assert!(
            own("api-ms-win-core-errorhandling-l1-1-0.dll!SetUnhandledExceptionFilter").is_some()
        );
        assert_eq!(
            own("api-ms-win-crt-runtime-l1-1-0.dll!GetCommandLineA"),
            None
        );
        assert_eq!(own("kernel32.dll!__p___argv"), None);
    }
}
