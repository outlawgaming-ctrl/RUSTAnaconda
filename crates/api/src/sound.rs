//! A stand-in sound output for a PC with none active (§5 step 11). The
//! title's audio renderer opens its device through the MMDevice API; with
//! no active render endpoint it leaves its renderer's lock held and its
//! frame loop stops (runs 53e, 54). This serves one render endpoint whose
//! audio client accepts the title's samples and plays them nowhere, at the
//! sample rate, counted. A PC with an active endpoint keeps its own.
//!
//! The objects are COM objects in layout: a method table pointer first.
//! They are made once and never freed (reference counts are answered 1).

use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const S_OK: u32 = 0;
const E_POINTER: u32 = 0x8000_4003;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_NOTIMPL: u32 = 0x8000_4001;
/// `HRESULT_FROM_WIN32(ERROR_NOT_FOUND)`.
const E_NOTFOUND: u32 = 0x8007_0490;
const AUDCLNT_E_NOT_INITIALIZED: u32 = 0x8889_0001;
const AUDCLNT_E_BUFFER_TOO_LARGE: u32 = 0x8889_0006;

/// `eRender` and `DEVICE_STATE_ACTIVE`.
const RENDER: u32 = 0;
const ACTIVE: u32 = 1;

/// The device period: 10 ms in 100 ns units, as PCs commonly give.
const PERIOD: i64 = 100_000;
/// The mix format: 48 kHz stereo 32-bit float.
const RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const BLOCK: u16 = CHANNELS * 4;

/// A GUID from its text form, as it lies in memory.
const fn guid(text: &str) -> [u8; 16] {
    let t = text.as_bytes();
    const fn hex(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => c - b'A' + 10,
        }
    }
    const fn byte(t: &[u8], at: usize) -> u8 {
        hex(t[at]) << 4 | hex(t[at + 1])
    }
    // Text offsets of each byte in memory order: Data1..3 little-endian.
    const AT: [usize; 16] = [6, 4, 2, 0, 11, 9, 16, 14, 19, 21, 24, 26, 28, 30, 32, 34];
    let mut out = [0; 16];
    let mut i = 0;
    while i < 16 {
        out[i] = byte(t, AT[i]);
        i += 1;
    }
    out
}

const IID_UNKNOWN: [u8; 16] = guid("00000000-0000-0000-C000-000000000046");
const IID_ENUMERATOR: [u8; 16] = guid("A95664D2-9614-4F35-A746-DE8DB63617E6");
const IID_COLLECTION: [u8; 16] = guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E");
const IID_DEVICE: [u8; 16] = guid("D666063F-1587-4E43-81F1-B948E807363F");
const IID_AUDIO_CLIENT: [u8; 16] = guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2");
const IID_RENDER_CLIENT: [u8; 16] = guid("F294ACFC-3146-4483-A7BF-ADDCA7C260E2");
const IEEE_FLOAT: [u8; 16] = guid("00000003-0000-0010-8000-00AA00389B71");

/// The stand-in's endpoint id, as `GetId` gives it.
const ENDPOINT_ID: &str = "{0.0.0.00000000}.{anaconda-null-render}";

/// A COM object: its method table, then nothing the title reads.
#[repr(C)]
struct Object {
    methods: *const usize,
}
// SAFETY: the table it points at is never written after it is built.
unsafe impl Sync for Object {}
unsafe impl Send for Object {}

/// The five objects, one each, made on first use.
// shortcut: one endpoint and one client for the process; a title that opens
// two streams would share one clock. Give each Activate its own client if a
// run shows a second.
struct Objects {
    enumerator: Object,
    collection: Object,
    device: Object,
    client: Object,
    render: Object,
}

static OBJECTS: OnceLock<Box<Objects>> = OnceLock::new();
// shortcut: process-wide, as the objects are (see `Objects`).
static TABLES: OnceLock<[Vec<usize>; 5]> = OnceLock::new();

fn tables() -> &'static [Vec<usize>; 5] {
    TABLES.get_or_init(|| {
        let unknown = |qi: usize| {
            vec![
                qi,
                add_ref as *const () as usize,
                release as *const () as usize,
            ]
        };
        let with = |mut v: Vec<usize>, more: &[usize]| {
            v.extend_from_slice(more);
            v
        };
        [
            with(
                unknown(enumerator_qi as *const () as usize),
                &[
                    enum_endpoints as *const () as usize,
                    default_endpoint as *const () as usize,
                    get_device as *const () as usize,
                    ok_1 as *const () as usize,
                    ok_1 as *const () as usize,
                ],
            ),
            with(
                unknown(collection_qi as *const () as usize),
                &[get_count as *const () as usize, item as *const () as usize],
            ),
            with(
                unknown(device_qi as *const () as usize),
                &[
                    activate as *const () as usize,
                    not_impl_2 as *const () as usize,
                    get_id as *const () as usize,
                    get_state as *const () as usize,
                ],
            ),
            with(
                unknown(client_qi as *const () as usize),
                &[
                    initialize as *const () as usize,
                    buffer_size as *const () as usize,
                    stream_latency as *const () as usize,
                    current_padding as *const () as usize,
                    format_supported as *const () as usize,
                    mix_format as *const () as usize,
                    device_period as *const () as usize,
                    start as *const () as usize,
                    stop as *const () as usize,
                    reset as *const () as usize,
                    set_event as *const () as usize,
                    get_service as *const () as usize,
                ],
            ),
            with(
                unknown(render_qi as *const () as usize),
                &[
                    get_buffer as *const () as usize,
                    release_buffer as *const () as usize,
                ],
            ),
        ]
    })
}

fn objects() -> &'static Objects {
    OBJECTS.get_or_init(|| {
        let t = tables();
        Box::new(Objects {
            enumerator: Object {
                methods: t[0].as_ptr(),
            },
            collection: Object {
                methods: t[1].as_ptr(),
            },
            device: Object {
                methods: t[2].as_ptr(),
            },
            client: Object {
                methods: t[3].as_ptr(),
            },
            render: Object {
                methods: t[4].as_ptr(),
            },
        })
    })
}

/// The stand-in's enumerator, counted once per creation.
pub(crate) fn enumerator() -> *const c_void {
    eprintln!("[sound] served without sound: a stand-in render endpoint");
    with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
    (&objects().enumerator as *const Object).cast()
}

/// Writes `object` through `out`, or `E_POINTER`.
fn give(out: *mut *const c_void, object: &Object) -> u32 {
    // SAFETY: the title's out-pointer, when not null.
    match unsafe { out.as_mut() } {
        Some(out) => {
            *out = (object as *const Object).cast();
            S_OK
        }
        None => E_POINTER,
    }
}

/// `QueryInterface` against `ids`, giving `object`.
fn query(iid: *const [u8; 16], ids: &[[u8; 16]], object: &Object, out: *mut *const c_void) -> u32 {
    // SAFETY: the title's interface id, when not null.
    match unsafe { iid.as_ref() } {
        Some(iid) if *iid == IID_UNKNOWN || ids.contains(iid) => give(out, object),
        iid => {
            eprintln!("[sound] not served: interface {iid:02x?}");
            if let Some(out) = unsafe { out.as_mut() } {
                *out = std::ptr::null();
            }
            E_NOINTERFACE
        }
    }
}

extern "win64" fn add_ref(_: *const c_void) -> u32 {
    1
}
extern "win64" fn release(_: *const c_void) -> u32 {
    1
}
extern "win64" fn ok_1(_: *const c_void, _: *const c_void) -> u32 {
    S_OK
}
extern "win64" fn not_impl_2(_: *const c_void, _: u32, out: *mut *const c_void) -> u32 {
    if let Some(out) = unsafe { out.as_mut() } {
        *out = std::ptr::null();
    }
    E_NOTIMPL
}

extern "win64" fn enumerator_qi(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_ENUMERATOR], &objects().enumerator, out)
}
extern "win64" fn collection_qi(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_COLLECTION], &objects().collection, out)
}
extern "win64" fn device_qi(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_DEVICE], &objects().device, out)
}
extern "win64" fn client_qi(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_AUDIO_CLIENT], &objects().client, out)
}
extern "win64" fn render_qi(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_RENDER_CLIENT], &objects().render, out)
}

/// Render endpoints of `flow` and `state`: the one, or none.
fn listed(flow: u32, state: u32) -> u32 {
    u32::from((flow == RENDER || flow == 2) && state & ACTIVE != 0)
}

/// `EnumAudioEndpoints(flow, state, collection)`. The collection holds the
/// endpoint only for render and active; the flow it was asked for is kept
/// so `GetCount` can answer.
extern "win64" fn enum_endpoints(
    _: *const c_void,
    flow: u32,
    state: u32,
    out: *mut *const c_void,
) -> u32 {
    *LISTED.lock().unwrap() = listed(flow, state);
    give(out, &objects().collection)
}
// shortcut: one collection object, so the last enumeration's count wins.
static LISTED: Mutex<u32> = Mutex::new(1);

/// `GetDefaultAudioEndpoint(flow, role, device)`.
extern "win64" fn default_endpoint(
    _: *const c_void,
    flow: u32,
    _role: u32,
    out: *mut *const c_void,
) -> u32 {
    if flow != RENDER {
        if let Some(out) = unsafe { out.as_mut() } {
            *out = std::ptr::null();
        }
        return E_NOTFOUND;
    }
    give(out, &objects().device)
}

/// `GetDevice(id, device)`: the one endpoint, whatever the id.
extern "win64" fn get_device(_: *const c_void, _id: *const u16, out: *mut *const c_void) -> u32 {
    give(out, &objects().device)
}

extern "win64" fn get_count(_: *const c_void, count: *mut u32) -> u32 {
    match unsafe { count.as_mut() } {
        Some(count) => {
            *count = *LISTED.lock().unwrap();
            S_OK
        }
        None => E_POINTER,
    }
}

extern "win64" fn item(_: *const c_void, index: u32, out: *mut *const c_void) -> u32 {
    if index >= *LISTED.lock().unwrap() {
        if let Some(out) = unsafe { out.as_mut() } {
            *out = std::ptr::null();
        }
        return E_NOTFOUND;
    }
    give(out, &objects().device)
}

/// `IMMDevice::Activate(iid, context, params, out)`: the audio client.
extern "win64" fn activate(
    _: *const c_void,
    iid: *const [u8; 16],
    _context: u32,
    _params: *const c_void,
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_AUDIO_CLIENT], &objects().client, out)
}

/// `GetId(id)`: a task-memory string, as the caller frees it.
extern "win64" fn get_id(_: *const c_void, out: *mut *mut u16) -> u32 {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return E_POINTER;
    };
    let wide: Vec<u16> = ENDPOINT_ID.encode_utf16().chain([0]).collect();
    let Some(memory) = os::task_alloc(wide.len() * 2) else {
        return 0x8007_000e;
    };
    // SAFETY: task memory of `wide.len()` units.
    unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), memory.cast(), wide.len()) };
    *out = memory.cast();
    S_OK
}

extern "win64" fn get_state(_: *const c_void, state: *mut u32) -> u32 {
    match unsafe { state.as_mut() } {
        Some(state) => {
            *state = ACTIVE;
            S_OK
        }
        None => E_POINTER,
    }
}

/// The client's stream: what the title wrote, and the clock that plays it.
#[derive(Debug, Default)]
struct Stream {
    initialised: bool,
    rate: u32,
    frames: u32,
    written: u64,
    /// Frames played before `since`.
    played: u64,
    /// When playing started, while started.
    since: Option<Instant>,
    event: usize,
    scratch: Vec<u8>,
}

impl Stream {
    /// Frames written and not yet played at `now`. An underrun plays only
    /// what was written.
    fn padding(&mut self, now: Instant) -> u32 {
        if let Some(since) = self.since {
            let played = self.played
                + (now - since).as_nanos() as u64 * u64::from(self.rate) / 1_000_000_000;
            if played >= self.written {
                self.played = self.written;
                self.since = Some(now);
            }
        }
        let played = match self.since {
            Some(since) => {
                self.played + (now - since).as_nanos() as u64 * u64::from(self.rate) / 1_000_000_000
            }
            None => self.played,
        };
        (self.written - played.min(self.written)) as u32
    }
}

// shortcut: the one client's one stream, process-wide (see `Objects`).
static STREAM: Mutex<Stream> = Mutex::new(Stream {
    initialised: false,
    rate: 0,
    frames: 0,
    written: 0,
    played: 0,
    since: None,
    event: 0,
    scratch: Vec::new(),
});

/// `Initialize(mode, flags, duration, period, format, session)`.
extern "win64" fn initialize(
    _: *const c_void,
    _mode: u32,
    flags: u32,
    duration: i64,
    _period: i64,
    format: *const u8,
    _session: *const c_void,
) -> u32 {
    if format.is_null() {
        return E_POINTER;
    }
    // SAFETY: a WAVEFORMATEX: channels at +2, rate at +4, block at +12.
    let (channels, rate, block) = unsafe {
        (
            format.add(2).cast::<u16>().read_unaligned(),
            format.add(4).cast::<u32>().read_unaligned(),
            format.add(12).cast::<u16>().read_unaligned(),
        )
    };
    let duration = duration.max(PERIOD * 2);
    let frames = (duration as u64 * u64::from(rate) / 10_000_000) as u32;
    eprintln!(
        "[sound] stream: {channels} channels at {rate} Hz, {block} bytes a frame, \
         {frames} frames, flags {flags:#x}"
    );
    let mut s = STREAM.lock().unwrap();
    *s = Stream {
        initialised: true,
        rate,
        frames,
        scratch: vec![0; frames as usize * usize::from(block)],
        ..Stream::default()
    };
    S_OK
}

extern "win64" fn buffer_size(_: *const c_void, frames: *mut u32) -> u32 {
    let s = STREAM.lock().unwrap();
    if !s.initialised {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    match unsafe { frames.as_mut() } {
        Some(f) => {
            *f = s.frames;
            S_OK
        }
        None => E_POINTER,
    }
}

extern "win64" fn stream_latency(_: *const c_void, latency: *mut i64) -> u32 {
    match unsafe { latency.as_mut() } {
        Some(l) => {
            *l = PERIOD;
            S_OK
        }
        None => E_POINTER,
    }
}

extern "win64" fn current_padding(_: *const c_void, padding: *mut u32) -> u32 {
    let mut s = STREAM.lock().unwrap();
    if !s.initialised {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    match unsafe { padding.as_mut() } {
        Some(p) => {
            *p = s.padding(Instant::now());
            S_OK
        }
        None => E_POINTER,
    }
}

/// `IsFormatSupported`: any shared-mode format, as the null sink plays
/// nothing.
extern "win64" fn format_supported(
    _: *const c_void,
    _mode: u32,
    _format: *const u8,
    closest: *mut *mut u8,
) -> u32 {
    if let Some(closest) = unsafe { closest.as_mut() } {
        *closest = std::ptr::null_mut();
    }
    S_OK
}

/// `GetMixFormat(format)`: 48 kHz stereo float, in task memory.
extern "win64" fn mix_format(_: *const c_void, out: *mut *mut u8) -> u32 {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return E_POINTER;
    };
    let mut f = Vec::with_capacity(40);
    f.extend_from_slice(&0xfffe_u16.to_le_bytes());
    f.extend_from_slice(&CHANNELS.to_le_bytes());
    f.extend_from_slice(&RATE.to_le_bytes());
    f.extend_from_slice(&(RATE * u32::from(BLOCK)).to_le_bytes());
    f.extend_from_slice(&BLOCK.to_le_bytes());
    f.extend_from_slice(&32_u16.to_le_bytes());
    f.extend_from_slice(&22_u16.to_le_bytes());
    f.extend_from_slice(&32_u16.to_le_bytes());
    f.extend_from_slice(&3_u32.to_le_bytes());
    f.extend_from_slice(&IEEE_FLOAT);
    let Some(memory) = os::task_alloc(f.len()) else {
        return 0x8007_000e;
    };
    // SAFETY: task memory of `f.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(f.as_ptr(), memory.cast(), f.len()) };
    *out = memory.cast();
    S_OK
}

extern "win64" fn device_period(_: *const c_void, default: *mut i64, minimum: *mut i64) -> u32 {
    if let Some(d) = unsafe { default.as_mut() } {
        *d = PERIOD;
    }
    if let Some(m) = unsafe { minimum.as_mut() } {
        *m = PERIOD * 3 / 10;
    }
    S_OK
}

extern "win64" fn start(_: *const c_void) -> u32 {
    let mut s = STREAM.lock().unwrap();
    if !s.initialised {
        return AUDCLNT_E_NOT_INITIALIZED;
    }
    if s.since.is_none() {
        s.since = Some(Instant::now());
    }
    static CLOCK: OnceLock<()> = OnceLock::new();
    CLOCK.get_or_init(|| {
        std::thread::spawn(tick);
    });
    S_OK
}

/// Wakes the title each device period while the stream plays, as a PC's
/// event-driven endpoint does. It sleeps between periods.
fn tick() {
    loop {
        std::thread::sleep(Duration::from_nanos(PERIOD as u64 * 100));
        let event = {
            let s = STREAM.lock().unwrap();
            if s.since.is_none() {
                continue;
            }
            s.event
        };
        if event != 0 {
            os::set_event(event);
        }
    }
}

extern "win64" fn stop(_: *const c_void) -> u32 {
    let mut s = STREAM.lock().unwrap();
    let now = Instant::now();
    s.padding(now);
    if let Some(since) = s.since.take() {
        let played = s.played + (now - since).as_nanos() as u64 * u64::from(s.rate) / 1_000_000_000;
        s.played = played.min(s.written);
    }
    S_OK
}

extern "win64" fn reset(_: *const c_void) -> u32 {
    let mut s = STREAM.lock().unwrap();
    s.written = 0;
    s.played = 0;
    S_OK
}

extern "win64" fn set_event(_: *const c_void, event: usize) -> u32 {
    STREAM.lock().unwrap().event = event;
    S_OK
}

extern "win64" fn get_service(
    _: *const c_void,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    query(iid, &[IID_RENDER_CLIENT], &objects().render, out)
}

/// `GetBuffer(frames, data)`: room in the scratch buffer, never played.
extern "win64" fn get_buffer(_: *const c_void, frames: u32, data: *mut *mut u8) -> u32 {
    let mut s = STREAM.lock().unwrap();
    let free = s.frames - s.padding(Instant::now()).min(s.frames);
    if frames > free {
        return AUDCLNT_E_BUFFER_TOO_LARGE;
    }
    match unsafe { data.as_mut() } {
        Some(d) => {
            *d = s.scratch.as_mut_ptr();
            S_OK
        }
        None => E_POINTER,
    }
}

extern "win64" fn release_buffer(_: *const c_void, frames: u32, _flags: u32) -> u32 {
    STREAM.lock().unwrap().written += u64::from(frames);
    S_OK
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::System::Threading::SetEvent;

    type Alloc = unsafe extern "system" fn(usize) -> *mut c_void;
    type Export = unsafe extern "system" fn() -> isize;

    /// `CoTaskMemAlloc`, as callers free with `CoTaskMemFree`.
    pub(super) fn task_alloc(bytes: usize) -> Option<*mut c_void> {
        let name: Vec<u16> = "combase.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-ended system DLL name, kept loaded.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module, a NUL-ended name and the export's type.
        let alloc = unsafe {
            std::mem::transmute::<Export, Alloc>(GetProcAddress(
                module,
                c"CoTaskMemAlloc".as_ptr().cast(),
            )?)
        };
        // SAFETY: an allocation of `bytes`.
        let memory = unsafe { alloc(bytes) };
        (!memory.is_null()).then_some(memory)
    }

    /// Signals the title's event handle.
    pub(super) fn set_event(event: usize) {
        // SAFETY: the handle the title gave `SetEventHandle`.
        unsafe { SetEvent(event as _) };
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::c_void;

    pub(super) fn task_alloc(bytes: usize) -> Option<*mut c_void> {
        Some(
            Box::leak(vec![0u8; bytes].into_boxed_slice())
                .as_mut_ptr()
                .cast(),
        )
    }

    pub(super) fn set_event(_: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guids_lie_in_memory_order() {
        assert_eq!(&IID_ENUMERATOR[..4], &[0xd2, 0x64, 0x56, 0xa9]);
        assert_eq!(&IID_ENUMERATOR[4..8], &[0x14, 0x96, 0x35, 0x4f]);
        assert_eq!(
            &IID_ENUMERATOR[8..],
            &[0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6]
        );
        assert_eq!(IID_UNKNOWN[8], 0xc0);
    }

    #[test]
    fn the_clock_plays_what_was_written_and_no_more() {
        let t0 = Instant::now();
        let mut s = Stream {
            initialised: true,
            rate: 48_000,
            frames: 4800,
            written: 960,
            ..Stream::default()
        };
        assert_eq!(s.padding(t0), 960, "stopped: nothing plays");
        s.since = Some(t0);
        assert_eq!(s.padding(t0 + Duration::from_millis(10)), 480);
        // An underrun plays only what was written, then waits for more.
        assert_eq!(s.padding(t0 + Duration::from_millis(100)), 0);
        s.written += 480;
        assert_eq!(s.padding(t0 + Duration::from_millis(100)), 480);
    }

    #[test]
    fn one_active_render_endpoint_is_listed() {
        assert_eq!(listed(RENDER, ACTIVE), 1);
        assert_eq!(listed(2, 0xf), 1);
        assert_eq!(listed(1, ACTIVE), 0, "no capture");
        assert_eq!(listed(RENDER, 0x4), 0, "only active");
    }

    #[test]
    fn the_endpoint_opens_a_client_that_takes_samples() {
        type Qi = extern "win64" fn(*const c_void, *const [u8; 16], *mut *const c_void) -> u32;
        let e = enumerator();
        // SAFETY: the stand-in's own objects and tables.
        let method =
            |o: *const c_void, slot: usize| unsafe { *(*(o as *const Object)).methods.add(slot) };
        let mut q: *const c_void = std::ptr::null();
        let qi: Qi = unsafe { std::mem::transmute::<usize, Qi>(method(e, 0)) };
        assert_eq!(qi(e, &IID_ENUMERATOR, &mut q), S_OK);
        assert_eq!(qi(e, &IID_RENDER_CLIENT, &mut q), E_NOINTERFACE);
        let mut device: *const c_void = std::ptr::null();
        assert_eq!(default_endpoint(e, RENDER, 0, &mut device), S_OK);
        let mut client: *const c_void = std::ptr::null();
        assert_eq!(
            activate(
                device,
                &IID_AUDIO_CLIENT,
                0x17,
                std::ptr::null(),
                &mut client
            ),
            S_OK
        );
        let mut format: *mut u8 = std::ptr::null_mut();
        assert_eq!(mix_format(client, &mut format), S_OK);
        assert_eq!(
            initialize(client, 0, 0x4_0000, 200_000, 0, format, std::ptr::null()),
            S_OK
        );
        let mut frames = 0;
        assert_eq!(buffer_size(client, &mut frames), S_OK);
        assert_eq!(frames, 960, "20 ms at 48 kHz");
        let mut render: *const c_void = std::ptr::null();
        assert_eq!(get_service(client, &IID_RENDER_CLIENT, &mut render), S_OK);
        let mut data: *mut u8 = std::ptr::null_mut();
        assert_eq!(get_buffer(render, 480, &mut data), S_OK);
        assert!(!data.is_null());
        assert_eq!(release_buffer(render, 480, 0), S_OK);
        let mut padding = 0;
        assert_eq!(current_padding(client, &mut padding), S_OK);
        assert_eq!(padding, 480);
        assert_eq!(
            get_buffer(render, 960, &mut data),
            AUDCLNT_E_BUFFER_TOO_LARGE
        );
    }
}
