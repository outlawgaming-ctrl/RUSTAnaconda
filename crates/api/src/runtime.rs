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

const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;

// shortcut: the five functions below take the signatures of the public SDK's
// runtime-init header (versions by value, GUIDs by pointer); their arguments
// are only logged and an out-pointer only nulled. Check them when run 17
// shows what the title does next.

/// `InitializeApiImpl(sdk_version, services_version)`: the runtime starts,
/// `S_OK`.
extern "win64" fn initialize_api_impl(sdk: u64, services: u64) -> i32 {
    eprintln!("[runtime] start-up, versions {sdk:#x} {services:#x}");
    S_OK
}

/// `InitializeApiImplEx(sdk_version, services_version, options)`.
extern "win64" fn initialize_api_impl_ex(sdk: u64, services: u64, _options: *const c_void) -> i32 {
    initialize_api_impl(sdk, services)
}

/// `UninitializeApiImpl()`: nothing to release.
extern "win64" fn uninitialize_api_impl() {}

/// `QueryApiImpl(provider, interface, out)`: no runtime interface is served
/// yet; each one asked for is named and counted, and `out` nulled.
extern "win64" fn query_api_impl(
    provider: *const [u8; 16],
    interface: *const [u8; 16],
    out: *mut *const c_void,
) -> i32 {
    let guid = |g: *const [u8; 16]| {
        // SAFETY: the title's GUID, when not null.
        (!g.is_null()).then(|| unsafe { *g })
    };
    eprintln!(
        "[runtime] interface not served: provider {:02x?} interface {:02x?}",
        guid(provider),
        guid(interface)
    );
    with_run(|r| r.hatches.add(Hatch::GameRuntimeNotServed));
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *out = std::ptr::null() };
    }
    E_NOINTERFACE
}

/// `XErrorReport(hr, message)`: the code is logged; the message pointer is
/// not read, its type unchecked.
extern "win64" fn x_error_report(hr: i32, _message: *const c_void) {
    eprintln!("[runtime] title error report {:#010x}", hr as u32);
}

/// The functions served here.
const OWN: &[(&str, *const c_void)] = &[
    ("InitializeApiImpl", initialize_api_impl as *const c_void),
    (
        "InitializeApiImplEx",
        initialize_api_impl_ex as *const c_void,
    ),
    (
        "InitializeApiImplEx2",
        initialize_api_impl_ex as *const c_void,
    ),
    ("QueryApiImpl", query_api_impl as *const c_void),
    (
        "UninitializeApiImpl",
        uninitialize_api_impl as *const c_void,
    ),
    ("XErrorReport", x_error_report as *const c_void),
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
        let query = proc("QueryApiImpl");
        // SAFETY: the served function's own signature.
        let query: extern "win64" fn(*const [u8; 16], *const [u8; 16], *mut *const c_void) -> i32 =
            unsafe { std::mem::transmute(query) };
        let mut out = handle().cast_const();
        assert_eq!(query(&[1; 16], std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(
            query(&[1; 16], &[2; 16], std::ptr::null_mut()),
            E_NOINTERFACE
        );
        assert!(proc("XGameGetXboxTitleId").is_null());
        assert!(proc("#5").is_null());
        assert!(!handle().is_null());
    }
}
