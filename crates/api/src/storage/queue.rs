//! The storage factory's queue and status array (§5 step 8), from run 38's
//! call sites, in the PC's shapes: `CreateQueue(desc, riid, out)` (factory
//! slot 10) and `CreateStatusArray(capacity, name, riid, out)` (slot 5).
//!
//! The queue takes every request, counts it and names the first few with
//! their bytes on stderr, as the console's request layout is not known yet
//! (its options and fields differ from the PC's). Nothing is read: a status
//! array answers each entry complete with `E_NOTIMPL`, so the title sees
//! the request failed rather than data that never came.
// shortcut: requests are only named, never read; serve them from the game
// folder once a run's named requests show the console's layout (step 8).

use super::{unserved, Object, Vtable, E_NOINTERFACE, E_NOTIMPL, E_POINTER, IID_IUNKNOWN, S_OK};
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The queue's `EnqueueRequest(request)`, `Close()`, and a status array's
/// `IsComplete(index)` and `GetHResult(index)`, as on the PC.
const ENQUEUE_REQUEST: usize = 3;
const CLOSE: usize = 8;
const IS_COMPLETE: usize = 3;
const GET_HRESULT: usize = 4;

/// The bytes of a request named on stderr: more than the PC's request.
const REQUEST_BYTES: usize = 0x60;
/// How many requests are named with their bytes.
const NAMED_REQUESTS: usize = 3;

static QUEUE_NAMED: AtomicU64 = AtomicU64::new(0);
static STATUS_NAMED: AtomicU64 = AtomicU64::new(0);
static REQUESTS: AtomicUsize = AtomicUsize::new(0);

/// `QueryInterface`: only `IUnknown` and the interface the object was made
/// for are answered, the object itself.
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

extern "win64" fn enqueue_request(_this: *const Object, request: *const [u8; REQUEST_BYTES]) {
    with_run(|r| r.hatches.add(Hatch::StorageNotServed));
    let n = REQUESTS.fetch_add(1, Ordering::Relaxed);
    if n < NAMED_REQUESTS {
        // SAFETY: the title's request, when not null.
        let bytes = unsafe { request.as_ref() }.copied();
        eprintln!("[api] storage request {n} taken, not read: {bytes:02x?}");
    }
}

extern "win64" fn close(_this: *const Object) -> u32 {
    S_OK
}

extern "win64" fn is_complete(_this: *const Object, _index: u32) -> u32 {
    1
}

extern "win64" fn get_hresult(_this: *const Object, _index: u32) -> u32 {
    with_run(|r| r.hatches.add(Hatch::StorageNotServed));
    E_NOTIMPL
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
    v.0[CLOSE] = close as *const ();
    v
};

static STATUS: Vtable = {
    let mut v = vtable!(status_method; 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    v.0[IS_COMPLETE] = is_complete as *const ();
    v.0[GET_HRESULT] = get_hresult as *const ();
    v
};

/// A new object with `vtable`, given through `out`, named on stderr.
// shortcut: objects live as long as the process.
fn made(vtable: &'static Vtable, what: &str, detail: String, out: *mut *const c_void) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    with_run(|r| r.hatches.add(Hatch::StorageNotServed));
    eprintln!("[api] storage {what} made: {detail}");
    let object: &'static Object = Box::leak(Box::new(Object { vtable }));
    // SAFETY: the title's out-pointer, not null.
    unsafe { *out = (object as *const Object).cast() };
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
    made(&QUEUE, "queue", format!("description {desc:02x?}"), out)
}

/// The factory's `CreateStatusArray(capacity, name, riid, out)`.
pub(super) extern "win64" fn create_status_array(
    _this: *const Object,
    capacity: u32,
    _name: *const u8,
    _iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    made(&STATUS, "status array", format!("capacity {capacity}"), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(object: *const c_void, n: usize) -> *const () {
        // SAFETY: an object made here.
        unsafe { (*object.cast::<Object>()).vtable.0[n] }
    }

    #[test]
    fn a_queue_takes_requests_and_a_status_array_answers_them_failed() {
        let null: *const Object = std::ptr::null();
        let mut queue: *const c_void = std::ptr::null();
        assert_eq!(create_queue(null, &[0; 32], &[0; 16], &mut queue), S_OK);
        assert_eq!(
            create_queue(null, &[0; 32], &[0; 16], std::ptr::null_mut()),
            E_POINTER
        );
        // SAFETY: the served slots' signatures.
        let enqueue: extern "win64" fn(*const Object, *const [u8; REQUEST_BYTES]) =
            unsafe { std::mem::transmute(slot(queue, ENQUEUE_REQUEST)) };
        enqueue(queue.cast(), &[1; REQUEST_BYTES]);
        enqueue(queue.cast(), std::ptr::null());
        let close: extern "win64" fn(*const Object) -> u32 =
            unsafe { std::mem::transmute(slot(queue, CLOSE)) };
        assert_eq!(close(queue.cast()), S_OK);
        let other: extern "win64" fn(*const Object, usize, usize, usize) -> u32 =
            unsafe { std::mem::transmute(slot(queue, 6)) };
        assert_eq!(other(queue.cast(), 0, 0, 0), E_NOTIMPL);

        let mut status: *const c_void = std::ptr::null();
        assert_eq!(
            create_status_array(null, 1, std::ptr::null(), &[0; 16], &mut status),
            S_OK
        );
        let index: extern "win64" fn(*const Object, u32) -> u32 =
            unsafe { std::mem::transmute(slot(status, IS_COMPLETE)) };
        assert_eq!(index(status.cast(), 0), 1);
        let index: extern "win64" fn(*const Object, u32) -> u32 =
            unsafe { std::mem::transmute(slot(status, GET_HRESULT)) };
        assert_eq!(index(status.cast(), 0), E_NOTIMPL);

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
