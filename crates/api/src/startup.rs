//! The title's command line and `atexit`, served by the host (§5 step 1, host
//! functions). The C runtime's own functions would hand the title the
//! host's command line (`anaconda-host --title ...`); a console title is
//! started with none, so it sees only its own name.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::{c_char, c_int};

/// The name the title's `argv[0]` holds.
// shortcut: a fixed name, not the executable's; pass the real one when a
// title is found to read it.
const ARGV0: &std::ffi::CStr = c"title.exe";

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

/// Registers a function to run at exit: accepted, and counted as dropped.
// shortcut: the function never runs, as the host does not serve `exit`
// yet; keep the list and run it there when it does.
extern "win64" fn crt_atexit(_function: *const ()) -> c_int {
    with_run(|r| r.hatches.add(Hatch::AtExitDropped));
    0
}

/// The functions served here, by their C runtime name.
const OWN: &[(&str, *const ())] = &[
    ("__p___argc", p_argc as *const ()),
    ("__p___argv", p_argv as *const ()),
    ("_configure_narrow_argv", configure_narrow_argv as *const ()),
    ("_crt_atexit", crt_atexit as *const ()),
    (
        "_get_narrow_winmain_command_line",
        narrow_winmain_command_line as *const (),
    ),
];

/// The host function for the import `name` (`dll!function`), if it is one
/// of these, from the C runtime's API set or DLL.
fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    if !(dll.starts_with("api-ms-win-crt-runtime-") || dll == "ucrtbase.dll") {
        return None;
    }
    OWN.iter().find(|(n, _)| *n == function).map(|&(_, f)| f)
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
    }

    #[test]
    fn only_the_c_runtime_imports_are_served() {
        assert_eq!(
            own("api-ms-win-crt-runtime-l1-1-0.dll!__p___argv"),
            Some(p_argv as *const ())
        );
        assert!(own("UCRTBASE.dll!_configure_narrow_argv").is_some());
        assert_eq!(own("other.dll!__p___argv"), None);
        assert_eq!(own("api-ms-win-crt-runtime-l1-1-0.dll!exit"), None);
    }
}
