//! A stand-in for the console's game runtime DLL (§5 step 11, "the rest, by
//! frequency"). The title loads it by name at start-up and looks its
//! functions up one by one; with no module its start-up assert fires. The
//! stand-in is a module handle the host owns: `GetProcAddress` on it gives
//! only the functions served here, and names and counts every other.

use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_void;

/// The runtime DLL's name, lower case.
pub(crate) const NAME: &str = "xgameruntime.dll";

/// What the stand-in's handle points at: only its address is used, as a
/// handle no host module has.
static MODULE: u8 = 0;

/// The stand-in's module handle.
pub(crate) fn handle() -> *mut c_void {
    std::ptr::addr_of!(MODULE).cast_mut().cast()
}

/// `XGameRuntimeInitialize()`: the runtime is ready, `S_OK`.
extern "win64" fn x_game_runtime_initialize() -> i32 {
    0
}

/// `XGameRuntimeUninitialize()`: nothing to release.
extern "win64" fn x_game_runtime_uninitialize() {}

/// The functions served here.
const OWN: &[(&str, *const c_void)] = &[
    (
        "XGameRuntimeInitialize",
        x_game_runtime_initialize as *const c_void,
    ),
    (
        "XGameRuntimeUninitialize",
        x_game_runtime_uninitialize as *const c_void,
    ),
];

/// The stand-in's function `name` (a name, or `#n` for an ordinal), or
/// null, named and counted.
pub(crate) fn proc(name: &str) -> *const c_void {
    if let Some(&(_, f)) = OWN.iter().find(|(n, _)| *n == name) {
        return f;
    }
    eprintln!("[runtime] not served: {NAME}!{name}");
    with_run(|r| r.hatches.add(Hatch::GameRuntimeNotServed));
    std::ptr::null()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_is_served_and_others_are_not() {
        let init = proc("XGameRuntimeInitialize");
        assert!(!init.is_null());
        // SAFETY: the served function's own signature.
        let init: extern "win64" fn() -> i32 = unsafe { std::mem::transmute(init) };
        assert_eq!(init(), 0);
        assert!(proc("XGameGetXboxTitleId").is_null());
        assert!(proc("#5").is_null());
        assert!(!handle().is_null());
    }
}
