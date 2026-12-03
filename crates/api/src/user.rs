//! The console's user API (§5 step 11, "the rest, by frequency"), served
//! through the runtime's `QueryApiImpl`: one local user, signed in, always
//! there. Run 66: once a press bound the pad to player 1, the title waited
//! for a user from the add it started at load, which the runtime refused
//! (run 67 maps the family). The slots follow the order of the public
//! `XUser.h` functions, from `XUserDuplicateHandle` at slot 3.
//!
//! The user has no account: nothing online, no gamer picture, no token.
//! Those methods stay refused and counted.

use crate::runtime::{table, Interface, E_INVALIDARG, SLOTS, S_OK};
use crate::sound::guid;
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::sync::OnceLock;
use std::time::Duration;

/// `E_OUTOFMEMORY`: no thread for the routine.
const E_OUTOFMEMORY: i32 = 0x8007_000e_u32 as i32;

/// The user family's provider and interface: the same GUID.
pub(crate) const USER: ([u8; 16], [u8; 16]) = (
    guid("01ACD177-91F9-4763-A38E-CCBB55CE32E0"),
    guid("01ACD177-91F9-4763-A38E-CCBB55CE32E0"),
);
/// Its second interface, holding the gamertag call.
pub(crate) const GAMERTAG: ([u8; 16], [u8; 16]) = (
    guid("01ACD177-91F9-4763-A38E-CCBB55CE32E0"),
    guid("CEF4FAC0-7676-4A94-A119-4C43F9EB5B74"),
);

/// The one user's handle: only its address is used.
static USER_OBJECT: u8 = 0;

fn the_user() -> usize {
    std::ptr::addr_of!(USER_OBJECT) as usize
}

/// The user's local id, as the console numbers local users from 1.
const LOCAL_ID: u64 = 1;
/// The user's id: any non-zero value, the same every run.
const ID: u64 = 0x0009_0000_0000_0001;
/// What the title shows as the user's name.
const GAMERTAG_TEXT: &[u8] = b"Player\0";

/// Writes `value` to the title's out-pointer, if any.
fn put<T>(out: *mut T, value: T) {
    if !out.is_null() {
        // SAFETY: the title's out-pointer.
        unsafe { out.write_unaligned(value) };
    }
}

/// `XUserDuplicateHandle(user, out)` (slot 3): the same handle, as the
/// user never goes.
extern "win64" fn duplicate_handle(_: *const Interface, user: usize, out: *mut usize) -> i32 {
    put(out, user);
    S_OK
}

/// `XUserCloseHandle(user)` (slot 4): nothing to free.
extern "win64" fn close_handle(_: *const Interface, _user: usize) {}

/// `XUserCompare(a, b)` (slot 5): handles order by value.
extern "win64" fn compare(_: *const Interface, a: usize, b: usize) -> i32 {
    a.cmp(&b) as i32
}

/// `XAsyncBlock`: the queue, the context, then the completion routine.
#[repr(C)]
struct Block {
    queue: usize,
    context: usize,
    callback: Option<extern "win64" fn(*mut Block)>,
}

/// `XUserAddAsync(options, block)` (slot 7): accepted, and the block's
/// routine called on a new title thread, as the console's thread pool
/// would. The title gives a thread-pool queue (or none) and never pumps it
/// (run 67), and frees the block inside the routine, which takes title
/// locks that read the thread's TLS (run 69), so it runs as a title thread.
extern "win64" fn add_async(_: *const Interface, _options: u32, block: *mut Block) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    with_run(|r| r.hatches.add(Hatch::UserStandIn));
    // SAFETY: the title's block, valid until its routine has run.
    let Some(callback) = (unsafe { (*block).callback }) else {
        return S_OK;
    };
    let address = block as usize;
    // SAFETY: the title's own routine, run as a title thread.
    let title = with_run(|r| {
        unsafe { r.title_thread(callback as usize as u64, address as u64) }.zip(r.default_stack())
    })
    .flatten();
    let delay = || std::thread::sleep(Duration::from_millis(50));
    // The routine runs after the call returns, as it does on the console.
    let spawned = match title {
        Some((body, stack)) => std::thread::Builder::new()
            .stack_size(stack)
            .spawn(move || {
                delay();
                body();
            }),
        // No run (tests): the routine is host code.
        None => std::thread::Builder::new().spawn(move || {
            delay();
            callback(address as *mut Block);
        }),
    };
    if spawned.is_err() {
        return E_OUTOFMEMORY;
    }
    S_OK
}

/// `XUserAddResult(block, out)` (slot 8): the one user.
extern "win64" fn add_result(_: *const Interface, _block: *const Block, out: *mut usize) -> i32 {
    put(out, the_user());
    S_OK
}

/// `XUserGetLocalId(user, out)` (slot 9).
extern "win64" fn get_local_id(_: *const Interface, _user: usize, out: *mut u64) -> i32 {
    put(out, LOCAL_ID);
    S_OK
}

/// `XUserFindUserByLocalId` and `XUserFindUserById(id, out)` (slots 10,
/// 12): the one user, by either of its ids.
extern "win64" fn find_user(_: *const Interface, id: u64, out: *mut usize) -> i32 {
    if id != LOCAL_ID && id != ID {
        put(out, 0);
        return E_INVALIDARG;
    }
    put(out, the_user());
    S_OK
}

/// `XUserGetId(user, out)` (slot 11).
extern "win64" fn get_id(_: *const Interface, _user: usize, out: *mut u64) -> i32 {
    put(out, ID);
    S_OK
}

/// `XUserGetIsGuest(user, out)` (slot 13): not a guest.
extern "win64" fn get_is_guest(_: *const Interface, _user: usize, out: *mut u8) -> i32 {
    put(out, 0);
    S_OK
}

/// `XUserGetState(user, out)` (slot 14): signed in (0). The title drops a
/// player whose user fails this or reads signed out (2).
extern "win64" fn get_state(_: *const Interface, _user: usize, out: *mut u32) -> i32 {
    put(out, 0);
    S_OK
}

/// `XUserGetAgeGroup(user, out)` (slot 19): adult (3).
extern "win64" fn get_age_group(_: *const Interface, _user: usize, out: *mut u32) -> i32 {
    put(out, 3);
    S_OK
}

/// `XUserCheckPrivilege(user, options, privilege, has, reasons)` (slot
/// 20): every privilege held, no reason given.
extern "win64" fn check_privilege(
    _: *const Interface,
    _user: usize,
    _options: u32,
    _privilege: u32,
    has: *mut u8,
    reasons: *mut u32,
) -> i32 {
    put(has, 1);
    put(reasons, 0);
    S_OK
}

/// `XUserRegisterForChangeEvent(queue, context, callback, token)` (slot
/// 33): a token; the user never changes, so it is never called.
extern "win64" fn register_change(
    _: *const Interface,
    _queue: usize,
    _context: usize,
    _callback: usize,
    token: *mut u64,
) -> i32 {
    put(token, 1);
    S_OK
}

/// `XUserUnregisterForChangeEvent(token, wait)` (slot 34): done.
extern "win64" fn unregister_change(_: *const Interface, _token: u64, _wait: u8) -> u8 {
    1
}

/// `XUserGetGamertag(user, component, size, buffer, used)` (the second
/// interface's slot 3): the same name for every component.
extern "win64" fn gamertag(
    _: *const Interface,
    _user: usize,
    _component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> i32 {
    if buffer.is_null() || size < GAMERTAG_TEXT.len() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's buffer of `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(GAMERTAG_TEXT.as_ptr(), buffer, GAMERTAG_TEXT.len()) };
    put(used, GAMERTAG_TEXT.len());
    S_OK
}

/// The user interface.
pub(crate) fn interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| {
            table(&[
                (3, duplicate_handle as *const ()),
                (4, close_handle as *const ()),
                (5, compare as *const ()),
                (7, add_async as *const ()),
                (8, add_result as *const ()),
                (9, get_local_id as *const ()),
                (10, find_user as *const ()),
                (11, get_id as *const ()),
                (12, find_user as *const ()),
                (13, get_is_guest as *const ()),
                (14, get_state as *const ()),
                (19, get_age_group as *const ()),
                (20, check_privilege as *const ()),
                (33, register_change as *const ()),
                (34, unregister_change as *const ()),
            ])
        }),
    })
}

/// The gamertag interface.
pub(crate) fn gamertag_interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| table(&[(3, gamertag as *const ())])),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::mpsc;
    use std::sync::Mutex;

    /// Calls slot `i` of `object` as `F`.
    fn method<F: Copy>(object: &Interface, i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&object.methods[i]) }
    }

    static DONE: Mutex<Option<mpsc::Sender<(usize, usize)>>> = Mutex::new(None);

    /// The title's add routine, cut down: read the result, report it.
    extern "win64" fn routine(block: *mut Block) {
        let add_result: extern "win64" fn(*const Interface, *const Block, *mut usize) -> i32 =
            method(interface(), 8);
        let mut user = 0;
        assert_eq!(add_result(interface(), block, &mut user), S_OK);
        // SAFETY: the test's block.
        let context = unsafe { (*block).context };
        let done = DONE.lock().unwrap().clone().unwrap();
        done.send((context, user)).unwrap();
    }

    #[test]
    fn an_add_completes_on_another_thread_with_one_signed_in_user() {
        let (send, receive) = mpsc::channel();
        *DONE.lock().unwrap() = Some(send);
        let block = Box::leak(Box::new(Block {
            queue: 0,
            context: 0x5150,
            callback: Some(routine),
        }));
        let add: extern "win64" fn(*const Interface, u32, *mut Block) -> i32 =
            method(interface(), 7);
        assert_eq!(add(interface(), 1, block), S_OK);
        let (context, user) = receive.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!((context, user), (0x5150, the_user()));

        let state: extern "win64" fn(*const Interface, usize, *mut u32) -> i32 =
            method(interface(), 14);
        let mut s = 2;
        assert_eq!(state(interface(), user, &mut s), S_OK);
        assert_eq!(s, 0, "signed in");

        let find: extern "win64" fn(*const Interface, u64, *mut usize) -> i32 =
            method(interface(), 10);
        let mut found = 0;
        assert_eq!(find(interface(), LOCAL_ID, &mut found), S_OK);
        assert_eq!(found, user);
        assert_eq!(find(interface(), 99, &mut found), E_INVALIDARG);
        assert_eq!(found, 0);

        let compare: extern "win64" fn(*const Interface, usize, usize) -> i32 =
            method(interface(), 5);
        assert_eq!(compare(interface(), user, user), 0);
    }

    #[test]
    fn the_gamertag_fits_or_is_refused() {
        let tag: extern "win64" fn(
            *const Interface,
            usize,
            u32,
            usize,
            *mut u8,
            *mut usize,
        ) -> i32 = method(gamertag_interface(), 3);
        let (mut buffer, mut used) = ([0xffu8; 16], 0);
        assert_eq!(
            tag(
                gamertag_interface(),
                the_user(),
                0,
                16,
                buffer.as_mut_ptr(),
                &mut used
            ),
            S_OK
        );
        assert_eq!(&buffer[..used], b"Player\0");
        assert_eq!(
            tag(
                gamertag_interface(),
                the_user(),
                0,
                3,
                buffer.as_mut_ptr(),
                &mut used
            ),
            E_INVALIDARG
        );
    }

    #[test]
    fn the_runtime_hands_out_both_user_interfaces() {
        // SAFETY: `QueryApiImpl`'s own signature.
        let query: extern "win64" fn(*const [u8; 16], *const [u8; 16], *mut *const c_void) -> i32 =
            unsafe { std::mem::transmute(crate::runtime::proc("QueryApiImpl")) };
        let mut out: *const c_void = std::ptr::null();
        assert_eq!(query(&USER.0, &USER.1, &mut out), S_OK);
        assert_eq!(out, (interface() as *const Interface).cast());
        assert_eq!(query(&GAMERTAG.0, &GAMERTAG.1, &mut out), S_OK);
        assert_eq!(out, (gamertag_interface() as *const Interface).cast());
    }
}
