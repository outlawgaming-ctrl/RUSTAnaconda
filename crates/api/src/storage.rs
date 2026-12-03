//! The title's storage factory, served by the host (§5 step 1, host
//! functions): `DStorageGetFactory` gives one factory object so the
//! title's start-up gets the object it dereferences. Its file open is
//! served from the game folder (§5 step 8, `file`), and its queue and
//! status array are made (`queue`); its other methods are
//! not served yet: each call is counted and named once on stderr with its
//! first arguments, so a run shows which ones the title needs and how it
//! calls them.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
mod file;
mod queue;

const S_OK: u32 = 0;
const E_NOTIMPL: u32 = 0x8000_4001;
#[cfg(windows)]
const E_FAIL: u32 = 0x8000_4005;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_POINTER: u32 = 0x8000_4003;

/// `IID_IUnknown`, as its bytes in memory.
const IID_IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
/// The factory interface the title asks for,
/// {62959d11-d45f-4884-a0a3-f7862ea243ae}.
const IID_FACTORY: [u8; 16] = [
    0x11, 0x9d, 0x95, 0x62, 0x5f, 0xd4, 0x84, 0x48, 0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae,
];

/// How many methods the vtable holds past `IUnknown`'s three; more than
/// the interface has, so a call past its end still lands here.
const SLOTS: usize = 32;

/// The factory's file open, `OpenFile(path, riid, out)`, at this slot.
#[cfg(windows)]
const OPEN_FILE: usize = 4;

/// The factory's `CreateStatusArray(capacity, name, riid, out)` and
/// `CreateQueue(desc, riid, out)`, at these slots (run 38).
const CREATE_STATUS_ARRAY: usize = 5;
const CREATE_QUEUE: usize = 10;

/// The method whose single argument the title sets at start-up (32 MiB):
/// a buffer size, accepted.
// shortcut: taken as a size setter from its one call; check it against the
// interface when step 8 serves the factory.
const SIZE_SETTER: usize = 8;

/// The one object: a pointer to the vtable, as COM lays it out.
#[repr(C)]
struct Object {
    vtable: &'static Vtable,
}

#[repr(transparent)]
struct Vtable([*const (); SLOTS]);
// SAFETY: immutable, and it names only functions.
unsafe impl Sync for Vtable {}

static OBJECT: Object = Object { vtable: &VTABLE };

fn is_ours(iid: *const [u8; 16]) -> bool {
    // SAFETY: the title's IID, when not null.
    !iid.is_null() && matches!(unsafe { *iid }, IID_IUNKNOWN | IID_FACTORY)
}

extern "win64" fn query_interface(
    this: *const Object,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let ours = is_ours(iid);
    // SAFETY: the title's out-pointer.
    unsafe { *out = if ours { this.cast() } else { std::ptr::null() } };
    if ours {
        S_OK
    } else {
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

/// Which factory methods have been named on stderr, one bit each.
static NAMED: AtomicU64 = AtomicU64::new(0);

/// A call on `object`'s method `n`, with its first three arguments as the
/// raw register values: counted, named once with them on `named`'s bit,
/// and answered `answer`. The arguments are printed, never read through:
/// a method may take fewer.
pub(crate) fn unserved(
    object: &str,
    named: &AtomicU64,
    n: usize,
    args: [usize; 3],
    answer: u32,
) -> u32 {
    with_run(|r| r.hatches.add(Hatch::StorageNotServed));
    if named.fetch_or(1 << n, Ordering::Relaxed) & (1 << n) == 0 {
        let [a, b, c] = args;
        eprintln!(
            "[api] storage {object} method {n} (vtable +{:#x}) not served, answered \
             {answer:#x}; first call's arguments {a:#x} {b:#x} {c:#x}",
            n * 8
        );
    }
    answer
}

extern "win64" fn method<const N: usize>(
    _this: *const Object,
    a: usize,
    b: usize,
    c: usize,
) -> u32 {
    let answer = if N == SIZE_SETTER { S_OK } else { E_NOTIMPL };
    unserved("factory", &NAMED, N, [a, b, c], answer)
}

macro_rules! vtable {
    ($($n:literal)*) => {
        Vtable([
            query_interface as *const (),
            add_ref as *const (),
            release as *const (),
            $(method::<$n> as *const (),)*
        ])
    };
}

static VTABLE: Vtable = {
    let mut v =
        vtable!(3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    v.0[CREATE_STATUS_ARRAY] = queue::create_status_array as *const ();
    v.0[CREATE_QUEUE] = queue::create_queue as *const ();
    #[cfg(windows)]
    {
        v.0[OPEN_FILE] = file::open_file as *const ();
    }
    v
};

/// `DStorageGetFactory(riid, factory)`: the one factory, for its own
/// interface.
extern "win64" fn get_factory(iid: *const [u8; 16], out: *mut *const c_void) -> u32 {
    query_interface(&OBJECT, iid, out)
}

/// Serves `DStorageGetFactory`.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if slot
            .name
            .eq_ignore_ascii_case("xcrdapi.dll!DStorageGetFactory")
        {
            // SAFETY: the console function's signature, no stack arguments,
            // and it lives as long as the program.
            unsafe { table.insert(&slot.name, get_factory as *const ()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(object: *const c_void, n: usize) -> u32 {
        let object = object.cast::<Object>();
        // SAFETY: every unserved method takes `this` and three values.
        let f: extern "win64" fn(*const Object, usize, usize, usize) -> u32 =
            unsafe { std::mem::transmute((*object).vtable.0[n]) };
        f(object, 1, 2, 3)
    }

    #[test]
    fn the_factory_is_given_for_its_interface_only() {
        let mut out = std::ptr::null();
        assert_eq!(get_factory(&IID_FACTORY, &mut out), S_OK);
        assert_eq!(out, (&OBJECT as *const Object).cast());
        assert_eq!(get_factory(&[7; 16], &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(get_factory(&IID_FACTORY, std::ptr::null_mut()), E_POINTER);
    }

    #[test]
    fn its_methods_are_unserved_but_the_size_setter() {
        let object = (&OBJECT as *const Object).cast();
        assert_eq!(call(object, SIZE_SETTER), S_OK);
        assert_eq!(call(object, 3), E_NOTIMPL);
        assert_eq!(call(object, 6), E_NOTIMPL);
        assert_eq!(call(object, SLOTS - 1), E_NOTIMPL);
    }
}
