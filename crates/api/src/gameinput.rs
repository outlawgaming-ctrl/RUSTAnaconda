//! The title's input, served by the host (§5 step 1, host functions):
//! `GameInputCreate` gives one `IGameInput` with no devices and no
//! readings, so the title's start-up gets the object it dereferences.
//! Real devices come with input dispatch (§5 step 11).
//!
//! The vtable follows the `IGameInput` interface (version 0) in its order.
//! Every method that hands out an object writes null and fails; callback
//! registrations succeed with a token and never call back, as no device
//! ever arrives.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

const S_OK: u32 = 0;
const E_NOTIMPL: u32 = 0x8000_4001;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_POINTER: u32 = 0x8000_4003;
/// `GAMEINPUT_E_DEVICE_NOT_FOUND`.
const DEVICE_NOT_FOUND: u32 = 0x838a_0002;
/// `GAMEINPUT_E_READING_NOT_FOUND`.
const READING_NOT_FOUND: u32 = 0x838a_0003;

/// `IID_IUnknown`, as its bytes in memory.
const IID_IUNKNOWN: [u8; 16] = guid(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
/// `IID_IGameInput` (version 0).
const IID_IGAMEINPUT: [u8; 16] = guid(
    0x11be_2a7e,
    0x4254,
    0x445a,
    [0x9c, 0x09, 0xff, 0xc4, 0x0f, 0x00, 0x69, 0x18],
);

const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> [u8; 16] {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

/// The one object: a pointer to the vtable, as COM lays it out.
#[repr(C)]
struct Object {
    vtable: &'static Vtable,
}

/// The methods, in the interface's order.
#[repr(transparent)]
struct Vtable([*const (); 22]);
// SAFETY: immutable, and it names only functions.
unsafe impl Sync for Vtable {}

static OBJECT: Object = Object { vtable: &VTABLE };

/// Writes null to an out-pointer the title passed, if any.
fn clear(out: *mut *const c_void) {
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *out = std::ptr::null() };
    }
}

extern "win64" fn query_interface(
    this: *const Object,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's IID.
    let iid = unsafe { *iid };
    if iid == IID_IUNKNOWN || iid == IID_IGAMEINPUT {
        // SAFETY: the title's out-pointer.
        unsafe { *out = this.cast() };
        S_OK
    } else {
        clear(out);
        E_NOINTERFACE
    }
}

/// The object is static: its count never reaches zero.
extern "win64" fn add_ref(_this: *const Object) -> u32 {
    1
}

extern "win64" fn release(_this: *const Object) -> u32 {
    1
}

/// Microseconds since the first call: the console's clock is monotonic in
/// microseconds, with no epoch the title relies on.
extern "win64" fn get_current_timestamp(_this: *const Object) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// `GetCurrentReading(kind, device, reading)`.
extern "win64" fn get_current_reading(
    _this: *const Object,
    _kind: u32,
    _device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    READING_NOT_FOUND
}

/// `GetNextReading` and `GetPreviousReading(reference, kind, device, reading)`.
extern "win64" fn get_relative_reading(
    _this: *const Object,
    _reference: *const c_void,
    _kind: u32,
    _device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    READING_NOT_FOUND
}

/// `GetTemporalReading(timestamp, device, reading)`.
extern "win64" fn get_temporal_reading(
    _this: *const Object,
    _timestamp: u64,
    _device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    READING_NOT_FOUND
}

/// The next callback token: never zero.
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> u32 {
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *out = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) };
    }
    S_OK
}

/// `RegisterReadingCallback(device, kind, threshold, context, callback, token)`.
extern "win64" fn register_reading_callback(
    _this: *const Object,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `RegisterDeviceCallback(device, kind, status, enumeration, context, callback, token)`.
#[allow(clippy::too_many_arguments)]
extern "win64" fn register_device_callback(
    _this: *const Object,
    _device: *const c_void,
    _kind: u32,
    _status: u32,
    _enumeration: u32,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `RegisterSystemButtonCallback(device, buttons, context, callback, token)`.
extern "win64" fn register_system_button_callback(
    _this: *const Object,
    _device: *const c_void,
    _buttons: u32,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `RegisterKeyboardLayoutCallback(device, context, callback, token)`.
extern "win64" fn register_keyboard_layout_callback(
    _this: *const Object,
    _device: *const c_void,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `StopCallback(token)`: nothing calls back.
extern "win64" fn stop_callback(_this: *const Object, _token: u64) {}

/// `UnregisterCallback(token, timeout)`: true, as nothing is running.
extern "win64" fn unregister_callback(_this: *const Object, _token: u64, _timeout: u64) -> bool {
    true
}

/// `CreateDispatcher(dispatcher)`.
extern "win64" fn create_dispatcher(_this: *const Object, out: *mut *const c_void) -> u32 {
    clear(out);
    E_NOTIMPL
}

/// `CreateAggregateDevice(kind, device)`.
extern "win64" fn create_aggregate_device(
    _this: *const Object,
    _kind: u32,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    E_NOTIMPL
}

/// The `FindDeviceFrom*(key, device)` methods: no device is ever found.
extern "win64" fn find_device(
    _this: *const Object,
    _key: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    DEVICE_NOT_FOUND
}

/// `EnableOemDeviceSupport(vendor, product, interface, collection)`.
extern "win64" fn enable_oem_device_support(
    _this: *const Object,
    _v: u16,
    _p: u16,
    _i: u8,
    _c: u8,
) -> u32 {
    S_OK
}

/// `SetFocusPolicy(policy)`.
extern "win64" fn set_focus_policy(_this: *const Object, _policy: u32) {}

static VTABLE: Vtable = Vtable([
    query_interface as *const (),
    add_ref as *const (),
    release as *const (),
    get_current_timestamp as *const (),
    get_current_reading as *const (),
    get_relative_reading as *const (), // GetNextReading
    get_relative_reading as *const (), // GetPreviousReading
    get_temporal_reading as *const (),
    register_reading_callback as *const (),
    register_device_callback as *const (),
    register_system_button_callback as *const (),
    register_keyboard_layout_callback as *const (),
    stop_callback as *const (),
    unregister_callback as *const (),
    create_dispatcher as *const (),
    create_aggregate_device as *const (),
    find_device as *const (), // FindDeviceFromId
    find_device as *const (), // FindDeviceFromObject
    find_device as *const (), // FindDeviceFromPlatformHandle
    find_device as *const (), // FindDeviceFromPlatformString
    enable_oem_device_support as *const (),
    set_focus_policy as *const (),
]);

/// `GameInputCreate(gameInput)`: the one object, counted, as it has no
/// devices.
extern "win64" fn game_input_create(out: *mut *const Object) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::InputNotServed));
    // SAFETY: the title's out-pointer.
    unsafe { *out = &OBJECT };
    S_OK
}

/// Serves `GameInputCreate`, by name or as ordinal 1.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        let Some((dll, function)) = slot.name.split_once('!') else {
            continue;
        };
        if dll.eq_ignore_ascii_case("gameinput.dll")
            && (function == "GameInputCreate" || function == "#1")
        {
            // SAFETY: the console function's signature, no stack arguments,
            // and it lives as long as the program.
            unsafe { table.insert(&slot.name, game_input_create as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls vtable entry `i` of `object` as `F`.
    fn method<F: Copy>(object: *const Object, i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&(*object).vtable.0[i]) }
    }

    #[test]
    fn create_gives_an_object_with_no_devices_or_readings() {
        let mut p: *const Object = std::ptr::null();
        assert_eq!(game_input_create(&mut p), S_OK);
        assert!(!p.is_null());

        let release: extern "win64" fn(*const Object) -> u32 = method(p, 2);
        assert_eq!(release(p), 1);

        let mut reading = 1 as *const c_void;
        let current: extern "win64" fn(
            *const Object,
            u32,
            *const c_void,
            *mut *const c_void,
        ) -> u32 = method(p, 4);
        assert_eq!(
            current(p, 0, std::ptr::null(), &mut reading),
            READING_NOT_FOUND
        );
        assert!(reading.is_null());

        let (mut a, mut b) = (0u64, 0u64);
        let device_callback: extern "win64" fn(
            *const Object,
            *const c_void,
            u32,
            u32,
            u32,
            *const c_void,
            *const c_void,
            *mut u64,
        ) -> u32 = method(p, 9);
        assert_eq!(
            device_callback(
                p,
                std::ptr::null(),
                0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut a
            ),
            S_OK
        );
        assert_eq!(
            device_callback(
                p,
                std::ptr::null(),
                0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                &mut b
            ),
            S_OK
        );
        assert!(a != 0 && a != b, "tokens are distinct and non-zero");

        let mut device = 1 as *const c_void;
        let find: extern "win64" fn(*const Object, *const c_void, *mut *const c_void) -> u32 =
            method(p, 19);
        assert_eq!(find(p, std::ptr::null(), &mut device), DEVICE_NOT_FOUND);
        assert!(device.is_null());
    }

    #[test]
    fn query_interface_answers_only_its_own_interfaces() {
        let mut out: *const c_void = std::ptr::null();
        assert_eq!(query_interface(&OBJECT, &IID_IGAMEINPUT, &mut out), S_OK);
        assert_eq!(out, (&OBJECT as *const Object).cast());
        assert_eq!(query_interface(&OBJECT, &IID_IUNKNOWN, &mut out), S_OK);
        assert_eq!(query_interface(&OBJECT, &[7; 16], &mut out), E_NOINTERFACE);
        assert!(out.is_null());
    }

    #[test]
    fn the_unknown_iid_has_its_standard_layout() {
        assert_eq!(IID_IUNKNOWN[8], 0xc0);
        assert_eq!(&IID_IGAMEINPUT[..4], &[0x7e, 0x2a, 0xbe, 0x11]);
    }
}
