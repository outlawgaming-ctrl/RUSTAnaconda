//! A stand-in for the console's game runtime DLL (§5 step 11, "the rest, by
//! frequency"). The title loads it by name at start-up and looks its
//! functions up one by one; with no module its start-up assert fires. The
//! stand-in is a module handle the host owns: `GetProcAddress` on it gives
//! only the functions served here, and names and counts every other.

use crate::sound::guid;
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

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

pub(crate) const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
pub(crate) const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;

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

/// The sandbox query's provider and interface (run 60: the title's int3 at
/// title+0x3dda76b fires when its sandbox name is empty).
const SANDBOX: ([u8; 16], [u8; 16]) = (
    guid("E349BD1A-FC20-4E40-B99C-4178CC6B409F"),
    guid("1861CF2E-E18B-4834-A9F5-B4A4E6EFB4CF"),
);
/// The connectivity hint's provider and interface, polled about 118 times
/// a second (runs 58, 60).
const CONNECTIVITY: ([u8; 16], [u8; 16]) = (
    guid("37E56907-2F10-41E8-B72F-36EDB185331A"),
    guid("BF2346B2-39AF-4658-B5EA-44713C7E83B3"),
);

/// Method slots a served interface's table holds; a slot not served is
/// named and refused, never null.
pub(crate) const SLOTS: usize = 40;

/// A served runtime interface: a table pointer, as COM lays it out. The
/// title never calls `AddRef` and calls `Release` once a query, so each is
/// static and `Release` does nothing.
#[repr(C)]
pub(crate) struct Interface {
    pub(crate) methods: &'static [usize; SLOTS],
}

pub(crate) fn table(served: &[(usize, *const ())]) -> [usize; SLOTS] {
    let mut t = [not_served as *const () as usize; SLOTS];
    t[1] = add_ref as *const () as usize;
    t[2] = release as *const () as usize;
    for &(slot, f) in served {
        t[slot] = f as usize;
    }
    t
}

fn sandbox_interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| table(&[(4, sandbox_id as *const ())])),
    })
}

fn connectivity_interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| {
            table(&[
                (15, connectivity_hint as *const ()),
                (16, register_hint_changed as *const ()),
                (17, unregister_hint_changed as *const ()),
            ])
        }),
    })
}

extern "win64" fn add_ref(_: *const Interface) -> u32 {
    1
}
extern "win64" fn release(_: *const Interface) -> u32 {
    1
}
extern "win64" fn not_served(_: *const Interface) -> i32 {
    eprintln!("[runtime] interface method not served");
    with_run(|r| r.hatches.add(Hatch::GameRuntimeNotServed));
    E_NOTIMPL
}

/// The sandbox name (slot 4, `(size, buffer, used)`): a retail one, as the
/// player's console would have.
extern "win64" fn sandbox_id(
    _: *const Interface,
    size: usize,
    buffer: *mut u8,
    used: *mut u64,
) -> i32 {
    const NAME: &[u8] = b"RETAIL\0";
    if buffer.is_null() || size < NAME.len() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's buffer of `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(NAME.as_ptr(), buffer, NAME.len()) };
    if !used.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *used = NAME.len() as u64 };
    }
    S_OK
}

/// The connectivity hint (slot 15, a 16-byte record): no network, but the
/// network layer is up, as `WSAStartup` answers not ready. Level 1 (none) at
/// +0, cost and interface type 0, initialised (1) at +0xc. A 0 there made
/// one start-up thread wait for a change callback forever.
extern "win64" fn connectivity_hint(_: *const Interface, hint: *mut [u8; 16]) -> i32 {
    if hint.is_null() {
        return E_INVALIDARG;
    }
    let mut h = [0u8; 16];
    h[0] = 1;
    h[0xc] = 1;
    // SAFETY: the title's 16-byte record.
    unsafe { *hint = h };
    S_OK
}

/// Registers a change callback (slot 16): taken, never called, as the hint
/// never changes. The token goes in the fifth argument.
extern "win64" fn register_hint_changed(
    _: *const Interface,
    _queue: *const c_void,
    _context: *const c_void,
    _callback: *const c_void,
    token: *mut u64,
) -> i32 {
    if !token.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *token = 1 };
    }
    S_OK
}

/// Unregisters it (slot 17): done, `true`.
extern "win64" fn unregister_hint_changed(_: *const Interface, _token: u64, _wait: u8) -> u8 {
    1
}

/// Provider and interface pairs already named on stderr: each is named
/// once (one was polled about 118 times a second) and every query counted.
static NAMED: Mutex<Vec<([u8; 16], [u8; 16])>> = Mutex::new(Vec::new());

/// `QueryApiImpl(provider, interface, out)`: the sandbox and connectivity
/// interfaces; any other is named once, counted each time, and `out`
/// nulled.
extern "win64" fn query_api_impl(
    provider: *const [u8; 16],
    interface: *const [u8; 16],
    out: *mut *const c_void,
) -> i32 {
    // SAFETY: the title's GUIDs, when not null.
    let pair = unsafe { provider.as_ref().copied().zip(interface.as_ref().copied()) };
    let served = match pair {
        Some(p) if p == SANDBOX => Some(sandbox_interface()),
        Some(p) if p == CONNECTIVITY => Some(connectivity_interface()),
        Some(p) if p == crate::user::USER => Some(crate::user::interface()),
        Some(p) if p == crate::user::GAMERTAG => Some(crate::user::gamertag_interface()),
        Some(p) if p == crate::save::SAVE => Some(crate::save::interface()),
        Some(p) if p == crate::save::TITLE_ID => Some(crate::save::title_id_interface()),
        Some(p) if p == crate::xasync::ASYNC => Some(crate::xasync::interface()),
        _ => None,
    };
    if let Some(object) = served {
        if out.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title's out-pointer.
        unsafe { *out = (object as *const Interface).cast() };
        return S_OK;
    }
    with_run(|r| r.hatches.add(Hatch::GameRuntimeNotServed));
    let key = pair.unwrap_or_default();
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if !named.contains(&key) {
        named.push(key);
        eprintln!(
            "[runtime] interface not served (named once, counted each query): \
             provider {:02x?} interface {:02x?}",
            pair.map(|p| p.0),
            pair.map(|p| p.1)
        );
    }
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

        // The sandbox: "RETAIL", NUL-ended.
        let mut object: *const c_void = std::ptr::null();
        assert_eq!(query(&SANDBOX.0, &SANDBOX.1, &mut object), S_OK);
        let methods = unsafe { (*object.cast::<Interface>()).methods };
        let sandbox: extern "win64" fn(*const Interface, usize, *mut u8, *mut u64) -> i32 =
            unsafe { std::mem::transmute(methods[4]) };
        let (mut buffer, mut used) = ([0xffu8; 0x20], 0u64);
        assert_eq!(
            sandbox(object.cast(), 0x20, buffer.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&buffer[..7], b"RETAIL\0");
        assert_eq!(used, 7);
        assert_eq!(
            sandbox(object.cast(), 4, buffer.as_mut_ptr(), &mut used),
            E_INVALIDARG
        );

        // Connectivity: no network, initialised.
        assert_eq!(query(&CONNECTIVITY.0, &CONNECTIVITY.1, &mut object), S_OK);
        let methods = unsafe { (*object.cast::<Interface>()).methods };
        let hint: extern "win64" fn(*const Interface, *mut [u8; 16]) -> i32 =
            unsafe { std::mem::transmute(methods[15]) };
        let mut h = [0xffu8; 16];
        assert_eq!(hint(object.cast(), &mut h), S_OK);
        assert_eq!(h, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
        // The title's own reads: level 3 or 4 is internet; +0xc must be 1.
        assert!(u32::from_le_bytes(h[..4].try_into().unwrap()).wrapping_sub(3) >= 2);
        assert_eq!(h[0xc] & 1, 1);
        let release_slot: extern "win64" fn(*const Interface) -> u32 =
            unsafe { std::mem::transmute(methods[2]) };
        assert_eq!(release_slot(object.cast()), 1);
        let unknown: extern "win64" fn(*const Interface) -> i32 =
            unsafe { std::mem::transmute(methods[20]) };
        assert_eq!(unknown(object.cast()), E_NOTIMPL);
        assert!(proc("#5").is_null());
        assert!(!handle().is_null());
    }
}
