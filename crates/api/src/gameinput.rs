//! The title's input, served by the host (§5 step 1, host functions):
//! `GameInputCreate` gives one `IGameInput` with one gamepad, read from the
//! PC's first XInput controller, or from the keyboard while the title's
//! window has focus (Enter A, Escape B, Tab Menu, Backspace View, the arrow
//! keys the d-pad). Run 64: the title asks for connected gamepads with
//! blocking enumeration and, told of none, waits at a full-screen pass for
//! a controller press.
//!
//! The vtables follow the `IGameInput`, `IGameInputDevice` and
//! `IGameInputReading` interfaces (version 0) in their order. Other device
//! kinds never arrive: their callbacks get a token and are never called.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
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

/// `GameInputKindGamepad`.
const KIND_GAMEPAD: u32 = 0x0004_0000;
/// `GameInputDeviceConnected`.
const CONNECTED: u32 = 1;

/// A static object: a pointer to its vtable, as COM lays it out.
#[repr(C)]
struct Object<const N: usize> {
    vtable: &'static Vtable<N>,
}

/// The methods, in the interface's order.
#[repr(transparent)]
struct Vtable<const N: usize>([*const (); N]);
// SAFETY: immutable, and it names only functions.
unsafe impl<const N: usize> Sync for Vtable<N> {}

/// The `IGameInput` object.
type Input = Object<22>;
static OBJECT: Input = Object { vtable: &VTABLE };

/// Writes null to an out-pointer the title passed, if any.
fn clear(out: *mut *const c_void) {
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *out = std::ptr::null() };
    }
}

extern "win64" fn query_interface(
    this: *const Input,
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
extern "win64" fn add_ref(_this: *const Input) -> u32 {
    1
}

extern "win64" fn release(_this: *const Input) -> u32 {
    1
}

/// Microseconds since the first call: the console's clock is monotonic in
/// microseconds, with no epoch the title relies on.
extern "win64" fn get_current_timestamp(_this: *const Input) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// `GetCurrentReading(kind, device, reading)`: the gamepad's state now,
/// when the title asks for gamepad input from any device or ours.
extern "win64" fn get_current_reading(
    _this: *const Input,
    kind: u32,
    device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    if kind & KIND_GAMEPAD == 0 || !(device.is_null() || device == gamepad()) {
        clear(out);
        return READING_NOT_FOUND;
    }
    let sequence = lock(&HISTORY).sample(pad::sample(), get_current_timestamp(&OBJECT));
    // SAFETY: the title's out-pointer.
    unsafe { *out = reading(sequence) };
    S_OK
}

/// `GetNextReading(reference, kind, device, reading)`: the reading after
/// `reference`, taking the pad's state first so a press since then is seen.
extern "win64" fn get_next_reading(
    _this: *const Input,
    reference: *const c_void,
    kind: u32,
    device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    relative_reading(reference, kind, device, out, Step::Next)
}

/// `GetPreviousReading(reference, kind, device, reading)`.
extern "win64" fn get_previous_reading(
    _this: *const Input,
    reference: *const c_void,
    kind: u32,
    device: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    relative_reading(reference, kind, device, out, Step::Previous)
}

/// Which neighbour of a reading `relative_reading` gives.
#[derive(Clone, Copy)]
enum Step {
    Next,
    Previous,
}

/// The gamepad reading `step` from `reference`, while it is held.
fn relative_reading(
    reference: *const c_void,
    kind: u32,
    device: *const c_void,
    out: *mut *const c_void,
    step: Step,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    clear(out);
    if kind & KIND_GAMEPAD == 0 || !(device.is_null() || device == gamepad()) {
        return READING_NOT_FOUND;
    }
    let mut history = lock(&HISTORY);
    history.sample(pad::sample(), get_current_timestamp(&OBJECT));
    match history.step(reference, step) {
        Some(sequence) => {
            // SAFETY: the title's out-pointer.
            unsafe { *out = reading(sequence) };
            S_OK
        }
        None => READING_NOT_FOUND,
    }
}

/// `GetTemporalReading(timestamp, device, reading)`.
extern "win64" fn get_temporal_reading(
    _this: *const Input,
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
    _this: *const Input,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `GameInputDeviceCallback(token, context, device, timestamp, current,
/// previous)`.
type DeviceCallback = extern "win64" fn(u64, *const c_void, *const c_void, u64, u32, u32);

/// `RegisterDeviceCallback(device, kind, status, enumeration, context, callback, token)`:
/// with an enumeration asked for, tells a gamepad callback of the one
/// gamepad, connected, before returning, as the console does for devices
/// already present. Nothing calls back later: the gamepad never leaves.
#[allow(clippy::too_many_arguments)]
extern "win64" fn register_device_callback(
    _this: *const Input,
    device: *const c_void,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *const c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> u32 {
    let result = token(out);
    let ours = device.is_null() || device == gamepad();
    if let Some(callback) = callback {
        if ours && kind & KIND_GAMEPAD != 0 && status & CONNECTED != 0 && enumeration != 0 {
            // SAFETY: written by `token` just above, when not null.
            let token = if out.is_null() { 0 } else { unsafe { *out } };
            callback(
                token,
                context,
                gamepad(),
                get_current_timestamp(&OBJECT),
                CONNECTED,
                0,
            );
        }
    }
    result
}

/// `RegisterSystemButtonCallback(device, buttons, context, callback, token)`.
extern "win64" fn register_system_button_callback(
    _this: *const Input,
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
    _this: *const Input,
    _device: *const c_void,
    _context: *const c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> u32 {
    token(out)
}

/// `StopCallback(token)`: nothing calls back.
extern "win64" fn stop_callback(_this: *const Input, _token: u64) {}

/// `UnregisterCallback(token, timeout)`: true, as nothing is running.
extern "win64" fn unregister_callback(_this: *const Input, _token: u64, _timeout: u64) -> bool {
    true
}

/// `CreateDispatcher(dispatcher)`.
extern "win64" fn create_dispatcher(_this: *const Input, out: *mut *const c_void) -> u32 {
    clear(out);
    E_NOTIMPL
}

/// `CreateAggregateDevice(kind, device)`.
extern "win64" fn create_aggregate_device(
    _this: *const Input,
    _kind: u32,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    E_NOTIMPL
}

/// The `FindDeviceFrom*(key, device)` methods: the gamepad is found only
/// through its callback.
extern "win64" fn find_device(
    _this: *const Input,
    _key: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    clear(out);
    DEVICE_NOT_FOUND
}

/// `EnableOemDeviceSupport(vendor, product, interface, collection)`.
extern "win64" fn enable_oem_device_support(
    _this: *const Input,
    _v: u16,
    _p: u16,
    _i: u8,
    _c: u8,
) -> u32 {
    S_OK
}

/// `SetFocusPolicy(policy)`.
extern "win64" fn set_focus_policy(_this: *const Input, _policy: u32) {}

static VTABLE: Vtable<22> = Vtable([
    query_interface as *const (),
    add_ref as *const (),
    release as *const (),
    get_current_timestamp as *const (),
    get_current_reading as *const (),
    get_next_reading as *const (),
    get_previous_reading as *const (),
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

// The gamepad: `IGameInputDevice` (version 0).

/// The gamepad's `IGameInputDevice`.
type Device = Object<22>;
static DEVICE: Device = Object {
    vtable: &DEVICE_VTABLE,
};

fn gamepad() -> *const c_void {
    (&DEVICE as *const Device).cast()
}

/// `QueryInterface` of the device and reading: themselves as `IUnknown`.
extern "win64" fn unknown_only(
    this: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's IID.
    if unsafe { *iid } == IID_IUNKNOWN {
        // SAFETY: the title's out-pointer.
        unsafe { *out = this };
        S_OK
    } else {
        clear(out);
        E_NOINTERFACE
    }
}

/// `AddRef` and `Release` of a static object.
extern "win64" fn one(_this: *const c_void) -> u32 {
    1
}

/// Bytes of `GameInputDeviceInfo` (version 0) the title may read.
const INFO_BYTES: usize = 0x100;

/// A Microsoft vendor id and a controller product id, the gamepad's kind,
/// and a fixed device id; every count is zero and every pointer null.
///
/// shortcut: a stand-in description, counted as `InputNotServed`; fill
/// the gamepad's info block when the title is seen reading more of it.
#[repr(C, align(8))]
struct Info([u8; INFO_BYTES]);

static INFO: Info = Info(info_bytes());

const fn info_bytes() -> [u8; INFO_BYTES] {
    let mut b = [0u8; INFO_BYTES];
    let size = (INFO_BYTES as u32).to_le_bytes();
    let (vendor, product) = (0x045e_u16.to_le_bytes(), 0x0b12_u16.to_le_bytes());
    let kind = KIND_GAMEPAD.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        b[i] = size[i];
        // supportedInput.
        b[0x68 + i] = kind[i];
        i += 1;
    }
    b[4] = vendor[0];
    b[5] = vendor[1];
    b[6] = product[0];
    b[7] = product[1];
    // usage page 1 (generic desktop), usage 5 (game pad).
    b[12] = 1;
    b[14] = 5;
    // deviceId and deviceRootId: 32 bytes each.
    let mut j = 0;
    while j < 32 {
        b[0x20 + j] = 0xa5;
        b[0x40 + j] = 0xa5;
        j += 1;
    }
    // deviceFamily: GameInputFamilyXboxOne.
    b[0x60] = 1;
    b
}

/// `GetDeviceInfo()`.
extern "win64" fn get_device_info(_this: *const c_void) -> *const Info {
    // Counted once: run 66 read it every frame once a player held the pad.
    static COUNTED: std::sync::Once = std::sync::Once::new();
    COUNTED.call_once(|| {
        with_run(|r| r.hatches.add(Hatch::InputNotServed));
    });
    &INFO
}

/// `GetDeviceStatus()`: connected.
extern "win64" fn get_device_status(_this: *const c_void) -> u32 {
    CONNECTED
}

/// `GetBatteryState(state)`: zeroed, the status unknown.
extern "win64" fn get_battery_state(_this: *const c_void, state: *mut [u8; 0x18]) {
    if !state.is_null() {
        // SAFETY: the title's block.
        unsafe { state.write_unaligned([0; 0x18]) };
    }
}

/// The force-feedback, haptic, raw-report and power methods: no motors, no
/// raw access; the void ones do nothing.
extern "win64" fn not_supported(_this: *const c_void) -> u32 {
    E_NOTIMPL
}

extern "win64" fn nothing(_this: *const c_void) {}

extern "win64" fn no(_this: *const c_void) -> bool {
    false
}

static DEVICE_VTABLE: Vtable<22> = Vtable([
    unknown_only as *const (),
    one as *const (),
    one as *const (),
    get_device_info as *const (),
    get_device_status as *const (),
    get_battery_state as *const (),
    not_supported as *const (), // CreateForceFeedbackEffect
    no as *const (),            // IsForceFeedbackMotorPoweredOn
    nothing as *const (),       // SetForceFeedbackMotorGain
    not_supported as *const (), // SetHapticMotorState
    nothing as *const (),       // SetRumbleState
    nothing as *const (),       // SetInputSynchronizationState
    nothing as *const (),       // SendInputSynchronizationHint
    nothing as *const (),       // PowerOff
    not_supported as *const (), // CreateRawDeviceReport
    not_supported as *const (), // GetRawDeviceFeature
    not_supported as *const (), // SetRawDeviceFeature
    not_supported as *const (), // SendRawDeviceOutput
    not_supported as *const (), // SendRawDeviceOutputWithResponse
    not_supported as *const (), // ExecuteRawDeviceIoControl
    no as *const (),            // AcquireExclusiveRawDeviceAccess
    nothing as *const (),       // ReleaseExclusiveRawDeviceAccess
]);

// The reading: `IGameInputReading` (version 0).

/// The readings the title can hold: each new pad state gets the next one,
/// so a reading the title kept keeps its own state (run 89: only the first
/// press became an event while one shared reading showed every state).
///
/// shortcut: a reading's object is reused after `HELD_READINGS` newer
/// states, so a reading kept that long shows a newer state; count the
/// title's references if a run shows it keeping one.
type Reading = Object<25>;
const HELD_READINGS: usize = 64;
static READINGS: [Reading; HELD_READINGS] = [const {
    Object {
        vtable: &READING_VTABLE,
    }
}; HELD_READINGS];

/// The reading object for `sequence`.
fn reading(sequence: u64) -> *const c_void {
    (&READINGS[History::slot(sequence)] as *const Reading).cast()
}

/// The pad's state when a reading was taken, with its sequence number (new
/// state, new number) and time.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Snapshot {
    state: pad::State,
    sequence: u64,
    timestamp: u64,
}

/// The last `HELD_READINGS` snapshots, by sequence number from 1; `latest`
/// is 0 before the first.
struct History {
    snapshots: [Option<Snapshot>; HELD_READINGS],
    latest: u64,
}

static HISTORY: Mutex<History> = Mutex::new(History::new());

impl History {
    const fn new() -> History {
        History {
            snapshots: [None; HELD_READINGS],
            latest: 0,
        }
    }

    fn slot(sequence: u64) -> usize {
        (sequence % HELD_READINGS as u64) as usize
    }

    /// Takes the pad's `state`: a state unlike the latest one becomes a new
    /// snapshot. Answers the latest sequence number.
    fn sample(&mut self, state: pad::State, timestamp: u64) -> u64 {
        if self.get(self.latest).map(|s| s.state) != Some(state) {
            self.latest += 1;
            self.snapshots[Self::slot(self.latest)] = Some(Snapshot {
                state,
                sequence: self.latest,
                timestamp,
            });
        }
        self.latest
    }

    /// The snapshot of `sequence`, while it is held.
    fn get(&self, sequence: u64) -> Option<&Snapshot> {
        let held = sequence != 0
            && sequence <= self.latest
            && self.latest - sequence < HELD_READINGS as u64;
        if held {
            self.snapshots[Self::slot(sequence)].as_ref()
        } else {
            None
        }
    }

    /// The snapshot the reading object `this` shows, when it is one of ours.
    fn of(&self, this: *const c_void) -> Option<&Snapshot> {
        let offset = (this as usize).wrapping_sub(READINGS.as_ptr() as usize);
        let size = std::mem::size_of::<Reading>();
        let slot = offset / size;
        if offset % size == 0 && slot < HELD_READINGS {
            self.snapshots[slot].as_ref()
        } else {
            None
        }
    }

    /// The sequence number `step` from the reading `reference`, while held.
    fn step(&self, reference: *const c_void, step: Step) -> Option<u64> {
        let from = self.of(reference)?.sequence;
        let to = match step {
            Step::Next => from + 1,
            Step::Previous => from - 1,
        };
        self.get(to).map(|s| s.sequence)
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `GetInputKind()`.
extern "win64" fn get_input_kind(_this: *const c_void) -> u32 {
    KIND_GAMEPAD
}

/// `GetSequenceNumber(kind)`.
extern "win64" fn get_sequence_number(this: *const c_void, kind: u32) -> u64 {
    if kind & KIND_GAMEPAD == 0 {
        return 0;
    }
    lock(&HISTORY).of(this).map_or(0, |r| r.sequence)
}

/// `GetTimestamp()`.
extern "win64" fn get_timestamp(this: *const c_void) -> u64 {
    lock(&HISTORY).of(this).map_or(0, |r| r.timestamp)
}

/// `GetDevice(device)`.
extern "win64" fn get_device(_this: *const c_void, out: *mut *const c_void) {
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { *out = gamepad() };
    }
}

/// `GetRawReport(report)`: none.
extern "win64" fn get_raw_report(_this: *const c_void, out: *mut *const c_void) -> bool {
    clear(out);
    false
}

/// The count methods: no controller axes, buttons, switches, keys or
/// touches.
extern "win64" fn zero(_this: *const c_void) -> u32 {
    0
}

/// The `Get*State(count, state)` array methods: nothing written.
extern "win64" fn none_written(_this: *const c_void, _count: u32, _state: *mut c_void) -> u32 {
    0
}

/// `GetGamepadState(state)`.
extern "win64" fn get_gamepad_state(this: *const c_void, out: *mut pad::State) -> bool {
    if out.is_null() {
        return false;
    }
    let Some(state) = lock(&HISTORY).of(this).map(|r| r.state) else {
        return false;
    };
    // SAFETY: the title's `GameInputGamepadState`.
    unsafe { out.write_unaligned(state) };
    true
}

/// The other kinds' `Get*State(state)`: not this reading's kind.
extern "win64" fn no_state(_this: *const c_void, _state: *mut c_void) -> bool {
    false
}

static READING_VTABLE: Vtable<25> = Vtable([
    unknown_only as *const (),
    one as *const (),
    one as *const (),
    get_input_kind as *const (),
    get_sequence_number as *const (),
    get_timestamp as *const (),
    get_device as *const (),
    get_raw_report as *const (),
    zero as *const (),         // GetControllerAxisCount
    none_written as *const (), // GetControllerAxisState
    zero as *const (),         // GetControllerButtonCount
    none_written as *const (), // GetControllerButtonState
    zero as *const (),         // GetControllerSwitchCount
    none_written as *const (), // GetControllerSwitchState
    zero as *const (),         // GetKeyCount
    none_written as *const (), // GetKeyState
    no_state as *const (),     // GetMouseState
    zero as *const (),         // GetTouchCount
    none_written as *const (), // GetTouchState
    no_state as *const (),     // GetMotionState
    no_state as *const (),     // GetArcadeStickState
    no_state as *const (),     // GetFlightStickState
    get_gamepad_state as *const (),
    no_state as *const (), // GetRacingWheelState
    no_state as *const (), // GetUiNavigationState
]);

/// The PC's controller and keyboard, as one console gamepad.
#[cfg_attr(not(windows), allow(dead_code))]
mod pad {
    /// `GameInputGamepadState`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub(super) struct State {
        pub(super) buttons: u32,
        pub(super) left_trigger: f32,
        pub(super) right_trigger: f32,
        pub(super) left_x: f32,
        pub(super) left_y: f32,
        pub(super) right_x: f32,
        pub(super) right_y: f32,
    }

    // `GameInputGamepadButtons`.
    pub(super) const MENU: u32 = 0x1;
    pub(super) const VIEW: u32 = 0x2;
    pub(super) const A: u32 = 0x4;
    pub(super) const B: u32 = 0x8;
    pub(super) const UP: u32 = 0x40;
    pub(super) const DOWN: u32 = 0x80;
    pub(super) const LEFT: u32 = 0x100;
    pub(super) const RIGHT: u32 = 0x200;

    /// XInput's `wButtons` bits, as console buttons: d-pad, start, back,
    /// thumbs, shoulders, then A B X Y.
    const XINPUT: [(u16, u32); 14] = [
        (0x0001, UP),
        (0x0002, DOWN),
        (0x0004, LEFT),
        (0x0008, RIGHT),
        (0x0010, MENU),
        (0x0020, VIEW),
        (0x0040, 0x1000),
        (0x0080, 0x2000),
        (0x0100, 0x400),
        (0x0200, 0x800),
        (0x1000, A),
        (0x2000, B),
        (0x4000, 0x10),
        (0x8000, 0x20),
    ];

    /// `XINPUT_GAMEPAD`: buttons, triggers 0 to 255, sticks -32768 to 32767.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct XGamepad {
        pub(super) buttons: u16,
        pub(super) left_trigger: u8,
        pub(super) right_trigger: u8,
        pub(super) thumb_lx: i16,
        pub(super) thumb_ly: i16,
        pub(super) thumb_rx: i16,
        pub(super) thumb_ry: i16,
    }

    pub(super) fn from_xinput(g: &XGamepad) -> State {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        State {
            buttons: XINPUT
                .iter()
                .filter(|(x, _)| g.buttons & x != 0)
                .fold(0, |b, (_, c)| b | c),
            left_trigger: f32::from(g.left_trigger) / 255.0,
            right_trigger: f32::from(g.right_trigger) / 255.0,
            left_x: stick(g.thumb_lx),
            left_y: stick(g.thumb_ly),
            right_x: stick(g.thumb_rx),
            right_y: stick(g.thumb_ry),
        }
    }

    /// Virtual keys, as console buttons.
    pub(super) const KEYS: [(i32, u32); 8] = [
        (0x0d, A),     // Enter
        (0x1b, B),     // Escape
        (0x09, MENU),  // Tab
        (0x08, VIEW),  // Backspace
        (0x26, UP),    // Up
        (0x28, DOWN),  // Down
        (0x25, LEFT),  // Left
        (0x27, RIGHT), // Right
    ];

    /// The controller and keyboard now.
    #[cfg(windows)]
    pub(super) fn sample() -> State {
        let mut state = os::controller().map_or_else(State::default, |g| from_xinput(&g));
        if os::focused() {
            for (key, button) in KEYS {
                if os::key_down(key) {
                    state.buttons |= button;
                }
            }
        }
        state
    }

    /// No controller off Windows.
    #[cfg(not(windows))]
    pub(super) fn sample() -> State {
        State::default()
    }

    #[cfg(windows)]
    mod os {
        use super::XGamepad;
        use std::sync::OnceLock;
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        type Export = unsafe extern "system" fn() -> isize;

        /// An export of a system DLL, looked up once.
        fn export(dll: &str, name: &core::ffi::CStr) -> Option<Export> {
            let wide: Vec<u16> = dll.encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-ended system DLL name, kept loaded.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: a loaded module and a NUL-ended name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
        }

        type GetState = unsafe extern "system" fn(u32, *mut [u8; 16]) -> u32;
        type KeyState = unsafe extern "system" fn(i32) -> i16;
        type WindowProcess = unsafe extern "system" fn(isize, *mut u32) -> u32;

        /// `XInputGetState(0)`'s gamepad, if a controller is in slot 0.
        pub(super) fn controller() -> Option<XGamepad> {
            static F: OnceLock<Option<GetState>> = OnceLock::new();
            // SAFETY: the export's type.
            let get = (*F.get_or_init(|| {
                export("xinput1_4.dll", c"XInputGetState")
                    .map(|e| unsafe { std::mem::transmute::<Export, GetState>(e) })
            }))?;
            // XINPUT_STATE: packet number, then the gamepad.
            let mut s = [0u8; 16];
            // SAFETY: a 16-byte XINPUT_STATE.
            if unsafe { get(0, &mut s) } != 0 {
                return None;
            }
            let i16_at = |i: usize| i16::from_le_bytes([s[i], s[i + 1]]);
            Some(XGamepad {
                buttons: u16::from_le_bytes([s[4], s[5]]),
                left_trigger: s[6],
                right_trigger: s[7],
                thumb_lx: i16_at(8),
                thumb_ly: i16_at(10),
                thumb_rx: i16_at(12),
                thumb_ry: i16_at(14),
            })
        }

        /// Whether the foreground window is this process's.
        pub(super) fn focused() -> bool {
            static F: OnceLock<Option<(Export, WindowProcess)>> = OnceLock::new();
            let Some((foreground, process)) = *F.get_or_init(|| {
                let f = export("user32.dll", c"GetForegroundWindow")?;
                let p = export("user32.dll", c"GetWindowThreadProcessId")?;
                // SAFETY: the exports' types.
                Some(unsafe { (f, std::mem::transmute::<Export, WindowProcess>(p)) })
            }) else {
                return false;
            };
            let mut pid = 0;
            // SAFETY: plain calls; `pid` is ours.
            unsafe {
                let window = foreground();
                window != 0 && process(window, &mut pid) != 0 && pid == std::process::id()
            }
        }

        /// Whether a virtual key is held now.
        pub(super) fn key_down(key: i32) -> bool {
            static F: OnceLock<Option<KeyState>> = OnceLock::new();
            let Some(get) = *F.get_or_init(|| {
                export("user32.dll", c"GetAsyncKeyState")
                    .map(|e| unsafe { std::mem::transmute::<Export, KeyState>(e) })
            }) else {
                return false;
            };
            // SAFETY: a plain call.
            unsafe { get(key) < 0 }
        }
    }
}

/// `GameInputCreate(gameInput)`: the one object, counted, as the device's
/// description is a stand-in.
extern "win64" fn game_input_create(out: *mut *const Input) -> u32 {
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
    fn method<F: Copy>(object: *const Input, i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&(*object).vtable.0[i]) }
    }

    #[test]
    fn create_gives_an_object_with_no_devices_or_readings() {
        let mut p: *const Input = std::ptr::null();
        assert_eq!(game_input_create(&mut p), S_OK);
        assert!(!p.is_null());

        let release: extern "win64" fn(*const Input) -> u32 = method(p, 2);
        assert_eq!(release(p), 1);

        let mut reading = 1 as *const c_void;
        let current: extern "win64" fn(
            *const Input,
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
            *const Input,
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
        let find: extern "win64" fn(*const Input, *const c_void, *mut *const c_void) -> u32 =
            method(p, 19);
        assert_eq!(find(p, std::ptr::null(), &mut device), DEVICE_NOT_FOUND);
        assert!(device.is_null());
    }

    #[test]
    fn query_interface_answers_only_its_own_interfaces() {
        let mut out: *const c_void = std::ptr::null();
        assert_eq!(query_interface(&OBJECT, &IID_IGAMEINPUT, &mut out), S_OK);
        assert_eq!(out, (&OBJECT as *const Input).cast());
        assert_eq!(query_interface(&OBJECT, &IID_IUNKNOWN, &mut out), S_OK);
        assert_eq!(query_interface(&OBJECT, &[7; 16], &mut out), E_NOINTERFACE);
        assert!(out.is_null());
    }

    #[test]
    fn the_unknown_iid_has_its_standard_layout() {
        assert_eq!(IID_IUNKNOWN[8], 0xc0);
        assert_eq!(&IID_IGAMEINPUT[..4], &[0x7e, 0x2a, 0xbe, 0x11]);
    }

    #[test]
    fn a_gamepad_callback_hears_of_the_gamepad_before_registering_returns() {
        type Heard = (u64, usize, usize, u32, u32);
        static HEARD: Mutex<Vec<Heard>> = Mutex::new(Vec::new());
        extern "win64" fn heard(
            token: u64,
            context: *const c_void,
            device: *const c_void,
            _time: u64,
            now: u32,
            before: u32,
        ) {
            lock(&HEARD).push((token, context as usize, device as usize, now, before));
        }
        let null = std::ptr::null();
        let mut token = 0;
        let context = 0x1234 as *const c_void;
        // Run 64's call: gamepads, connected, blocking enumeration.
        let r = register_device_callback(
            &OBJECT,
            null,
            KIND_GAMEPAD,
            CONNECTED,
            2,
            context,
            Some(heard),
            &mut token,
        );
        assert_eq!(r, S_OK);
        // Keyboards, and gamepads with no enumeration, hear nothing.
        let mut other = 0;
        register_device_callback(&OBJECT, null, 0x10, 1, 2, context, Some(heard), &mut other);
        register_device_callback(
            &OBJECT,
            null,
            KIND_GAMEPAD,
            1,
            0,
            context,
            Some(heard),
            &mut other,
        );
        let heard = lock(&HEARD);
        assert_eq!(*heard, [(token, 0x1234, gamepad() as usize, CONNECTED, 0)]);
    }

    #[test]
    fn the_gamepad_reads_as_a_gamepad_with_a_sequence() {
        let mut reading: *const c_void = std::ptr::null();
        assert_eq!(
            get_current_reading(&OBJECT, KIND_GAMEPAD, gamepad(), &mut reading),
            S_OK
        );
        assert!(lock(&HISTORY).of(reading).is_some());
        assert!(get_sequence_number(reading, KIND_GAMEPAD) >= 1);
        let mut state = pad::State {
            buttons: 7,
            ..Default::default()
        };
        assert!(get_gamepad_state(reading, &mut state));
        // A PC may have a controller in slot 0; elsewhere there is none.
        #[cfg(not(windows))]
        assert_eq!(state, pad::State::default());
        assert_eq!(
            get_current_reading(&OBJECT, 0x10, std::ptr::null(), &mut reading),
            READING_NOT_FOUND
        );
        assert!(reading.is_null());
        assert_eq!(get_device_status(gamepad()), CONNECTED);
        // supportedInput, at +0x68 of the info block.
        assert_eq!(INFO.0[0x68..0x6c], KIND_GAMEPAD.to_le_bytes());
    }

    #[test]
    fn each_new_state_is_its_own_reading_with_neighbours() {
        let pressed = pad::State {
            buttons: pad::A,
            ..Default::default()
        };
        let mut h = History::new();
        assert_eq!(h.sample(pad::State::default(), 10), 1);
        assert_eq!(
            h.sample(pad::State::default(), 11),
            1,
            "same state, same reading"
        );
        assert_eq!(h.sample(pressed, 12), 2);
        assert_eq!(h.sample(pad::State::default(), 13), 3);
        // A kept reading still shows the press after the release.
        let held = h.of(reading(2)).unwrap();
        assert_eq!(
            (held.state, held.sequence, held.timestamp),
            (pressed, 2, 12)
        );
        assert_eq!(h.of(reading(3)).unwrap().state, pad::State::default());
        assert_ne!(reading(2), reading(3));
        // Next and previous walk the held readings and stop at either end.
        assert_eq!(h.step(reading(2), Step::Next), Some(3));
        assert_eq!(h.step(reading(2), Step::Previous), Some(1));
        assert_eq!(h.step(reading(3), Step::Next), None);
        assert_eq!(h.step(reading(1), Step::Previous), None);
        // Not one of ours, or inside one: no reading.
        assert!(h.of(std::ptr::null()).is_none());
        assert!(h.of(reading(1).wrapping_byte_add(1)).is_none());
        assert_eq!(h.step(gamepad(), Step::Next), None);
    }

    #[test]
    fn a_reading_is_reused_only_after_the_held_count() {
        let mut h = History::new();
        for n in 0..=HELD_READINGS as u32 {
            let state = pad::State {
                buttons: n,
                ..Default::default()
            };
            h.sample(state, 0);
        }
        let latest = HELD_READINGS as u64 + 1;
        assert_eq!(reading(latest), reading(1));
        assert!(h.get(1).is_none(), "the oldest is dropped");
        assert_eq!(h.get(2).unwrap().sequence, 2);
        assert_eq!(h.of(reading(latest)).unwrap().sequence, latest);
        assert_eq!(h.step(reading(2), Step::Previous), None);
    }

    #[test]
    fn xinput_buttons_and_sticks_map_to_console_ones() {
        let s = pad::from_xinput(&pad::XGamepad {
            buttons: 0x1000 | 0x0010 | 0x0001,
            left_trigger: 255,
            thumb_lx: -32768,
            thumb_ry: 32767,
            ..Default::default()
        });
        assert_eq!(s.buttons, pad::A | pad::MENU | pad::UP);
        assert_eq!(s.left_trigger, 1.0);
        assert_eq!(s.left_x, -1.0);
        assert_eq!(s.right_y, 1.0);
        assert!(pad::KEYS.iter().any(|&(k, b)| k == 0x0d && b == pad::A));
    }
}
