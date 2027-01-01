//! The storage factory's queue and status array (§5 step 8), from run 38's
//! call sites, in the PC's shapes: `CreateQueue(desc, riid, out)` (factory
//! slot 10) and `CreateStatusArray(capacity, name, riid, out)` (slot 5).
//!
//! The queue serves each request when it is enqueued: it reads the source
//! (a range of a storage file, or title memory), inflates it when the
//! request says it is zlib-compressed, and writes the destination. The
//! console's request is 0x48 bytes (run 39), not the PC's layout:
//!
//! | offset | field |
//! |---|---|
//! | 0x00 | options: bit 0 zlib, bits 1 to 4 BCPack mode, bit 21 paged, bit 22 memory source |
//! | 0x08 | destination address; paged, its first page's entry in the title's page-number table |
//! | 0x10 | paged: the offset in the first page (u16) |
//! | 0x18 | destination size (u32) |
//! | 0x20 | source: a storage file, or a memory address |
//! | 0x28 | file offset |
//! | 0x30 | source size (u32) |
//!
//! A failed request is remembered by the queue; `EnqueueStatus(status,
//! index)` hands the first failure since the last status to that entry,
//! which `GetHResult` answers.
//!
//! A paged request (run 85) fills a run of the title's 64 KiB physical
//! pages: page i's number is the table entry i after the one at +0x08.
//! Bits 1 to 4 are the BCPack mode (the PC's `DSTORAGE_REQUEST_OPTIONS`
//! `BcpackMode`: 1 BC1, 3 BC3, 4 BC4, 5 BC5, 7 BC7): the source is one
//! BCPack chunk, decoded to the destination's BCn blocks by
//! `anaconda_bcpack` (run 88's 126 failing reads were modes 1, 5 and 7).
//! BCPack after zlib, BC2 and BC6H are refused. The title fills some
//! page entries only after the enqueue, before it enqueues the status
//! (run 87: 61 requests found entry 0), so paged requests wait in the
//! queue until `EnqueueStatus` or `Submit`.
// shortcut: requests are served on the title's thread (paged ones at the
// status or Submit), not on a worker; move them to a worker when a run
// shows the title waiting on them.

use super::{unserved, Object, Vtable, E_NOINTERFACE, E_NOTIMPL, E_POINTER, IID_IUNKNOWN, S_OK};
use crate::title_time::{timed, Work};
use anaconda_bcpack::format::Mode;
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

/// The queue's `EnqueueRequest(request)`, `EnqueueStatus(status, index)`,
/// `Submit()` and `Close()`; a status array's `IsComplete(index)` and
/// `GetHResult(index)`, as on the PC.
const ENQUEUE_REQUEST: usize = 3;
const ENQUEUE_STATUS: usize = 4;
const SUBMIT: usize = 6;
const CLOSE: usize = 8;
const IS_COMPLETE: usize = 3;
const GET_HRESULT: usize = 4;

/// The console's request, in bytes.
const REQUEST_BYTES: usize = 0x48;
/// Options: the source is zlib-compressed; the source is title memory.
const ZLIB: u64 = 1;
const MEMORY_SOURCE: u64 = 0x40_0000;
/// Option: the destination is a run of the title's physical pages.
const PAGED: u64 = 0x20_0000;
/// Options: the BCPack mode field (bits 1 to 4).
const BCPACK: u64 = 0x1e;
/// The option bits runs 39 and 85 showed and this queue serves.
const KNOWN_OPTIONS: u64 = ZLIB | BCPACK | MEMORY_SOURCE | PAGED;

/// `E_INVALIDARG` and `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`.
const E_INVALIDARG: u32 = 0x8007_0057;
const E_INVALID_DATA: u32 = 0x8007_000d;

static QUEUE_NAMED: AtomicU64 = AtomicU64::new(0);
static STATUS_NAMED: AtomicU64 = AtomicU64::new(0);

/// A queue: the object, the first failure since the last status, and the
/// paged requests not yet served.
#[repr(C)]
struct Queue {
    object: Object,
    failure: AtomicU32,
    paged: Mutex<Vec<Request>>,
}

/// A status array: the object, then each entry's result.
#[repr(C)]
struct Status {
    object: Object,
    results: Box<[AtomicU32]>,
}

/// One console request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Request {
    options: u64,
    destination: u64,
    page_offset: u16,
    destination_size: u32,
    source: u64,
    offset: u64,
    source_size: u32,
}

impl Request {
    fn parse(b: &[u8; REQUEST_BYTES]) -> Request {
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Request {
            options: u64_at(0),
            destination: u64_at(8),
            page_offset: u16::from_le_bytes([b[0x10], b[0x11]]),
            destination_size: u32_at(0x18),
            source: u64_at(0x20),
            offset: u64_at(0x28),
            source_size: u32_at(0x30),
        }
    }
}

/// Serves `request` into `destination`, reading a file source with
/// `read_file(file, offset, buffer)`.
fn serve(
    request: &Request,
    destination: &mut [u8],
    read_file: impl FnOnce(u64, u64, &mut [u8]) -> Result<(), u32>,
) -> Result<(), u32> {
    if request.options & !KNOWN_OPTIONS != 0 || request.source == 0 {
        return Err(E_INVALIDARG);
    }
    let bcpack = match (request.options & BCPACK) >> 1 {
        0 => None,
        // shortcut: zlib then BCPack needs the PC's intermediate size, which
        // the console request's layout does not show; no run has asked for it.
        _ if request.options & ZLIB != 0 => return Err(E_INVALIDARG),
        field => Some(bcpack_mode(field).ok_or(E_INVALIDARG)?),
    };
    let mut owned;
    let source: &[u8] = if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: title memory the request names, `source_size` bytes.
        unsafe {
            std::slice::from_raw_parts(request.source as *const u8, request.source_size as usize)
        }
    } else {
        owned = vec![0; request.source_size as usize];
        read_file(request.source, request.offset, &mut owned)?;
        &owned
    };
    if let Some(mode) = bcpack {
        return unpack(mode, source, destination);
    }
    if request.options & ZLIB == 0 {
        let n = source.len().min(destination.len());
        destination[..n].copy_from_slice(&source[..n]);
        return Ok(());
    }
    use miniz_oxide::inflate::core::inflate_flags::{
        TINFL_FLAG_PARSE_ZLIB_HEADER, TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
    };
    use miniz_oxide::inflate::core::{decompress, DecompressorOxide};
    use miniz_oxide::inflate::TINFLStatus;
    let flags = TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    // Inflate reads its own output back (back-references, the checksum),
    // and a destination may be write-combined title memory, slow to read
    // (run 40: 3 ms a block against 0.1 ms): inflate into host memory, then
    // copy once.
    let mut inflated = vec![0u8; destination.len()];
    let (status, _, written) = decompress(
        &mut DecompressorOxide::new(),
        source,
        &mut inflated,
        0,
        flags,
    );
    match status {
        // A request may take only the start of a block (run 85).
        TINFLStatus::Done | TINFLStatus::HasMoreOutput => {
            destination[..written].copy_from_slice(&inflated[..written]);
            Ok(())
        }
        _ => Err(E_INVALID_DATA),
    }
}

/// The decoded BCPack mode of the options field; BC2 and BC6H are not.
fn bcpack_mode(field: u64) -> Option<Mode> {
    Some(match field {
        1 => Mode::Bc1,
        3 => Mode::Bc3,
        4 => Mode::Bc4,
        5 => Mode::Bc5,
        7 => Mode::Bc7,
        _ => return None,
    })
}

/// Switch: BC1 chunks read the measured best-guess preset window.
const WINDOW_GUESS_SWITCH: &str = "ANACONDA_BC1_WINDOW_GUESS";

/// Decodes one BCPack chunk into as many BCn blocks as fill `destination`.
fn unpack(mode: Mode, source: &[u8], destination: &mut [u8]) -> Result<(), u32> {
    use anaconda_bcpack::bc1;
    use std::sync::OnceLock;
    static BC1_TABLES: OnceLock<(bc1::Window, bc1::QuadTable, bool)> = OnceLock::new();
    let (window, quads, guess) = BC1_TABLES.get_or_init(|| {
        let guess = anaconda_switch::Switches::from_env()
            .is_ok_and(|switches| switches.flag(WINDOW_GUESS_SWITCH));
        let window = if guess {
            bc1::Window::from_json(bc1::MEASURED_WINDOW_JSON).expect("measured window table")
        } else {
            bc1::Window::default_table()
        };
        (window, bc1::QuadTable::default_table(), guess)
    });
    let blocks = destination.len() / mode.block_bytes();
    let chunk = anaconda_bcpack::decode_chunk(mode, source, blocks, window, quads)
        .map_err(|_| E_INVALID_DATA)?;
    if *guess && mode == Mode::Bc1 {
        with_run(|r| r.hatches.add(Hatch::Bc1WindowGuess));
    }
    if chunk.unfitted_blocks != 0 {
        with_run(|r| {
            for _ in 0..chunk.unfitted_blocks {
                r.hatches.add(Hatch::TextureBlocksUnfitted);
            }
        });
    }
    destination[..chunk.blocks.len()].copy_from_slice(&chunk.blocks);
    Ok(())
}

/// A storage file's bytes at `offset`, when `file` is one of ours.
fn read_file(file: u64, offset: u64, buffer: &mut [u8]) -> Result<(), u32> {
    #[cfg(windows)]
    {
        super::file::read_at(file, offset, buffer)
    }
    #[cfg(not(windows))]
    {
        let _ = (file, offset, buffer);
        Err(E_NOTIMPL)
    }
}

/// `QueryInterface`: `IUnknown` is answered with the object itself.
// shortcut: the made-for interface is not kept, so only IUnknown answers;
// keep it when a title asks for one.
extern "win64" fn query_interface(
    this: *const Object,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's IID, when not null.
    let ours = !iid.is_null() && unsafe { *iid } == IID_IUNKNOWN;
    // SAFETY: the title's out-pointer.
    unsafe { *out = if ours { this.cast() } else { std::ptr::null() } };
    if ours {
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "win64" fn enqueue_request(this: *const Queue, request: *const [u8; REQUEST_BYTES]) {
    // SAFETY: a queue made here.
    let queue = unsafe { &*this };
    // SAFETY: the title's request, when not null.
    let Some(bytes) = (unsafe { request.as_ref() }) else {
        return queue.fail(E_POINTER);
    };
    let request = Request::parse(bytes);
    if request.options & PAGED != 0 && request.destination != 0 {
        queue
            .paged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(request);
    } else {
        queue.run(&request);
    }
}

impl Queue {
    /// Serves `request` now, remembering a failure.
    fn run(&self, request: &Request) {
        let size = request.destination_size as usize;
        let served = timed(Work::StorageRequest, || {
            if request.destination == 0 {
                return Err(E_INVALIDARG);
            }
            if request.options & PAGED != 0 {
                let mut data = vec![0; size];
                return serve(request, &mut data, read_file).and_then(|()| {
                    let entries = request.destination as *const u64;
                    crate::physical::write_pages(entries, request.page_offset.into(), &data)
                        .then_some(())
                        .ok_or(E_INVALIDARG)
                });
            }
            // SAFETY: the title's destination, `destination_size` bytes.
            let destination =
                unsafe { std::slice::from_raw_parts_mut(request.destination as *mut u8, size) };
            serve(request, destination, read_file)
        });
        if let Err(e) = served {
            eprintln!("[api] storage request failed with {e:#x}: {request:x?}");
            self.fail(e);
        }
    }

    /// Remembers `e` when it is the first failure since the last status.
    fn fail(&self, e: u32) {
        with_run(|r| r.hatches.add(Hatch::StorageNotServed));
        let _ = self
            .failure
            .compare_exchange(S_OK, e, Ordering::AcqRel, Ordering::Relaxed);
    }

    /// Serves the waiting paged requests, in order.
    fn run_paged(&self) {
        let waiting = std::mem::take(&mut *self.paged.lock().unwrap_or_else(|e| e.into_inner()));
        for request in &waiting {
            self.run(request);
        }
    }
}

/// `EnqueueStatus(status, index)`: the waiting paged requests are served,
/// then the entry takes the first failure since the last status.
extern "win64" fn enqueue_status(this: *const Queue, status: *const Status, index: u32) {
    // SAFETY: a queue made here.
    let queue = unsafe { &*this };
    queue.run_paged();
    let failure = queue.failure.swap(S_OK, Ordering::AcqRel);
    // SAFETY: a status array made here, when not null.
    if let Some(entry) = unsafe { status.as_ref() }.and_then(|s| s.results.get(index as usize)) {
        entry.store(failure, Ordering::Release);
    }
}

/// `Submit()`: serves the paged requests still waiting.
extern "win64" fn submit(this: *const Queue) {
    // SAFETY: a queue made here.
    unsafe { &*this }.run_paged();
}

extern "win64" fn close(_this: *const Object) -> u32 {
    S_OK
}

extern "win64" fn is_complete(_this: *const Status, _index: u32) -> u32 {
    1
}

extern "win64" fn get_hresult(this: *const Status, index: u32) -> u32 {
    // SAFETY: a status array made here.
    let results = unsafe { &(*this).results };
    results
        .get(index as usize)
        .map_or(E_INVALIDARG, |r| r.load(Ordering::Acquire))
}

extern "win64" fn queue_method<const N: usize>(
    _: *const Object,
    a: usize,
    b: usize,
    c: usize,
) -> u32 {
    unserved("queue", &QUEUE_NAMED, N, [a, b, c], E_NOTIMPL)
}

extern "win64" fn status_method<const N: usize>(
    _: *const Object,
    a: usize,
    b: usize,
    c: usize,
) -> u32 {
    unserved("status array", &STATUS_NAMED, N, [a, b, c], E_NOTIMPL)
}

macro_rules! vtable {
    ($m:ident; $($n:literal)*) => {
        Vtable([
            query_interface as *const (),
            super::add_ref as *const (),
            super::release as *const (),
            $($m::<$n> as *const (),)*
        ])
    };
}

static QUEUE: Vtable = {
    let mut v = vtable!(queue_method; 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    v.0[ENQUEUE_REQUEST] = enqueue_request as *const ();
    v.0[ENQUEUE_STATUS] = enqueue_status as *const ();
    v.0[SUBMIT] = submit as *const ();
    v.0[CLOSE] = close as *const ();
    v
};

static STATUS: Vtable = {
    let mut v = vtable!(status_method; 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    v.0[IS_COMPLETE] = is_complete as *const ();
    v.0[GET_HRESULT] = get_hresult as *const ();
    v
};

/// Gives `object` through `out`, named on stderr.
// shortcut: objects live as long as the process.
fn give<T: 'static>(object: T, what: &str, detail: String, out: *mut *const c_void) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    eprintln!("[api] storage {what} made: {detail}");
    let object: &'static T = Box::leak(Box::new(object));
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (object as *const T).cast() };
    S_OK
}

/// The factory's `CreateQueue(desc, riid, out)`. The description's first
/// 32 bytes are named.
pub(super) extern "win64" fn create_queue(
    _this: *const Object,
    desc: *const [u8; 32],
    _iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    // SAFETY: the title's description, when not null.
    let desc = unsafe { desc.as_ref() }.copied();
    let queue = Queue {
        object: Object { vtable: &QUEUE },
        failure: AtomicU32::new(S_OK),
        paged: Mutex::new(Vec::new()),
    };
    give(queue, "queue", format!("description {desc:02x?}"), out)
}

/// The factory's `CreateStatusArray(capacity, name, riid, out)`.
pub(super) extern "win64" fn create_status_array(
    _this: *const Object,
    capacity: u32,
    _name: *const u8,
    _iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    let status = Status {
        object: Object { vtable: &STATUS },
        results: (0..capacity).map(|_| AtomicU32::new(S_OK)).collect(),
    };
    give(status, "status array", format!("capacity {capacity}"), out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::title_time::timed_so_far;

    fn slot(object: *const c_void, n: usize) -> *const () {
        // SAFETY: an object made here.
        unsafe { (*object.cast::<Object>()).vtable.0[n] }
    }

    fn request_bytes(r: &Request) -> [u8; REQUEST_BYTES] {
        let mut b = [0u8; REQUEST_BYTES];
        b[0..8].copy_from_slice(&r.options.to_le_bytes());
        b[8..16].copy_from_slice(&r.destination.to_le_bytes());
        b[0x18..0x1c].copy_from_slice(&r.destination_size.to_le_bytes());
        b[0x20..0x28].copy_from_slice(&r.source.to_le_bytes());
        b[0x28..0x30].copy_from_slice(&r.offset.to_le_bytes());
        b[0x30..0x34].copy_from_slice(&r.source_size.to_le_bytes());
        b
    }

    #[test]
    fn a_request_parses_at_run_39_s_offsets() {
        let r = Request {
            page_offset: 0,
            options: 1,
            destination: 0xc49e_d800,
            destination_size: 0x1_0000,
            source: 0xd50_1570,
            offset: 0x1057_d7c0,
            source_size: 0x4594,
        };
        assert_eq!(Request::parse(&request_bytes(&r)), r);
    }

    #[test]
    fn zlib_and_plain_sources_are_served_from_files_and_memory() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
        let mut out = vec![0u8; data.len()];
        // A zlib file range: the reader is asked for the source's bytes.
        let request = Request {
            page_offset: 0,
            options: ZLIB,
            destination: 1,
            destination_size: data.len() as u32,
            source: 7,
            offset: 40,
            source_size: packed.len() as u32,
        };
        serve(&request, &mut out, |file, offset, buffer| {
            assert_eq!((file, offset, buffer.len()), (7, 40, packed.len()));
            buffer.copy_from_slice(&packed);
            Ok(())
        })
        .unwrap();
        assert_eq!(out, data);
        // A plain memory source.
        let mut plain = vec![0u8; 16];
        let from_memory = Request {
            page_offset: 0,
            options: MEMORY_SOURCE,
            source: data.as_ptr() as u64,
            source_size: 16,
            ..request
        };
        serve(&from_memory, &mut plain, |_, _, _| unreachable!()).unwrap();
        assert_eq!(plain, data[..16]);
        // Bad data, a read failure and unknown options fail.
        let bad = Request {
            page_offset: 0,
            options: ZLIB | MEMORY_SOURCE,
            ..from_memory
        };
        assert_eq!(serve(&bad, &mut out, |_, _, _| Ok(())), Err(E_INVALID_DATA));
        assert_eq!(serve(&request, &mut out, |_, _, _| Err(5)), Err(5));
        let odd = Request {
            page_offset: 0,
            options: 0x20,
            ..request
        };
        assert_eq!(serve(&odd, &mut out, |_, _, _| Ok(())), Err(E_INVALIDARG));
        // Paged zlib is served; a paged block of a mode not decoded is not.
        let feed = |_: u64, _: u64, b: &mut [u8]| {
            b.copy_from_slice(&packed);
            Ok(())
        };
        let paged = Request {
            options: PAGED | ZLIB,
            ..request
        };
        assert_eq!(serve(&paged, &mut out, feed), Ok(()));
        for options in [PAGED | 0xc, PAGED | 0x4, PAGED | ZLIB | 0xa] {
            let codec = Request { options, ..request };
            assert_eq!(serve(&codec, &mut out, feed), Err(E_INVALIDARG));
        }
        // A request for only the start of a block gets that start (run 85).
        let mut start = vec![0u8; 1000];
        assert_eq!(serve(&paged, &mut start, feed), Ok(()));
        assert_eq!(start, data[..1000]);
    }

    #[test]
    fn bcpack_chunks_decode_to_the_destination_blocks() {
        let (window, quads) = (
            anaconda_bcpack::bc1::Window::default_table(),
            anaconda_bcpack::bc1::QuadTable::default_table(),
        );
        // Run 88's three modes, in a 64 KiB page: options 0x200002 (BC1),
        // 0x20000a (BC5) and 0x20000e (BC7).
        for (field, mode) in [(1u64, Mode::Bc1), (5, Mode::Bc5), (7, Mode::Bc7)] {
            let blocks = 0x1_0000 / mode.block_bytes();
            let chunk = if mode == Mode::Bc1 {
                anaconda_bcpack::encode::synthetic_bc1(3, blocks, 64).0
            } else {
                anaconda_bcpack::encode::synthetic(mode, 3, blocks, 64).0
            };
            let want = anaconda_bcpack::decode_chunk(mode, &chunk, blocks, &window, &quads)
                .unwrap()
                .blocks;
            let request = Request {
                page_offset: 0,
                options: PAGED | field << 1,
                destination: 1,
                destination_size: 0x1_0000,
                source: 7,
                offset: 0,
                source_size: chunk.len() as u32,
            };
            let mut out = vec![0u8; 0x1_0000];
            let feed = |_: u64, _: u64, b: &mut [u8]| {
                b.copy_from_slice(&chunk);
                Ok(())
            };
            assert_eq!(serve(&request, &mut out, feed), Ok(()), "{mode:?}");
            assert_eq!(out, want, "{mode:?}");
            // A chunk that does not decode fails as bad data.
            let junk = |_: u64, _: u64, b: &mut [u8]| {
                b.fill(0xff);
                Ok(())
            };
            assert_eq!(
                serve(&request, &mut out, junk),
                Err(E_INVALID_DATA),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn a_failed_request_reaches_the_next_status_entry_only() {
        let null: *const Object = std::ptr::null();
        let mut queue: *const c_void = std::ptr::null();
        assert_eq!(create_queue(null, &[0; 32], &[0; 16], &mut queue), S_OK);
        assert_eq!(
            create_queue(null, &[0; 32], &[0; 16], std::ptr::null_mut()),
            E_POINTER
        );
        let mut status: *const c_void = std::ptr::null();
        assert_eq!(
            create_status_array(null, 2, std::ptr::null(), &[0; 16], &mut status),
            S_OK
        );
        // SAFETY: the served slots' signatures.
        let enqueue: extern "win64" fn(*const c_void, *const [u8; REQUEST_BYTES]) =
            unsafe { std::mem::transmute(slot(queue, ENQUEUE_REQUEST)) };
        let mark: extern "win64" fn(*const c_void, *const c_void, u32) =
            unsafe { std::mem::transmute(slot(queue, ENQUEUE_STATUS)) };
        let submit: extern "win64" fn(*const c_void) =
            unsafe { std::mem::transmute(slot(queue, SUBMIT)) };
        let result: extern "win64" fn(*const c_void, u32) -> u32 =
            unsafe { std::mem::transmute(slot(status, GET_HRESULT)) };
        let done: extern "win64" fn(*const c_void, u32) -> u32 =
            unsafe { std::mem::transmute(slot(status, IS_COMPLETE)) };

        // A memory copy succeeds.
        let source = [9u8; 8];
        let mut destination = [0u8; 8];
        let good = Request {
            page_offset: 0,
            options: MEMORY_SOURCE,
            destination: destination.as_mut_ptr() as u64,
            destination_size: 8,
            source: source.as_ptr() as u64,
            offset: 0,
            source_size: 8,
        };
        let timed_before = timed_so_far(Work::StorageRequest);
        enqueue(queue, &request_bytes(&good));
        mark(queue, status, 0);
        submit(queue);
        assert_eq!(destination, source);
        assert!(timed_so_far(Work::StorageRequest) > timed_before);
        assert_eq!((done(status, 0), result(status, 0)), (1, S_OK));

        // Unknown options fail; the next status entry sees it.
        enqueue(
            queue,
            &request_bytes(&Request {
                options: 0x20,
                ..good
            }),
        );
        enqueue(queue, std::ptr::null());
        mark(queue, status, 1);
        assert_eq!(result(status, 1), E_INVALIDARG);
        assert_eq!(result(status, 2), E_INVALIDARG, "past the capacity");
        // And it is not carried to a later one.
        mark(queue, status, 0);
        assert_eq!(result(status, 0), S_OK);

        // A paged request waits for the status (run 87), and its failure
        // reaches that entry.
        let entries = [0u64; 1];
        let paged = Request {
            options: PAGED | 0xc,
            destination: entries.as_ptr() as u64,
            ..good
        };
        enqueue(queue, &request_bytes(&paged));
        // SAFETY: a queue made here.
        let waiting = unsafe { &*queue.cast::<Queue>() };
        assert_eq!(waiting.failure.load(Ordering::Acquire), S_OK);
        assert_eq!(waiting.paged.lock().unwrap().len(), 1);
        mark(queue, status, 1);
        assert_eq!(result(status, 1), E_INVALIDARG);
        assert!(waiting.paged.lock().unwrap().is_empty());

        let close: extern "win64" fn(*const c_void) -> u32 =
            unsafe { std::mem::transmute(slot(queue, CLOSE)) };
        assert_eq!(close(queue), S_OK);
        let other: extern "win64" fn(*const c_void, usize, usize, usize) -> u32 =
            unsafe { std::mem::transmute(slot(queue, 7)) };
        assert_eq!(other(queue, 0, 0, 0), E_NOTIMPL);
        let mut again: *const c_void = std::ptr::null();
        assert_eq!(
            query_interface(status.cast(), &IID_IUNKNOWN, &mut again),
            S_OK
        );
        assert_eq!(again, status);
        assert_eq!(
            query_interface(status.cast(), &[3; 16], &mut again),
            E_NOINTERFACE
        );
    }
}
