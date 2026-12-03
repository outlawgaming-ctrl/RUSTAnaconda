//! The console's game-save API (§5 step 11, "the rest, by frequency"),
//! served through the runtime's `QueryApiImpl`. Run 70: once its user was
//! set, the title's save manager opened its save provider, the runtime
//! refused the family, and the manager stayed failed for the run.
//!
//! The slots follow the order of the public `XGameSave.h` functions, from
//! `XGameSaveInitializeProvider` at slot 3; slots 4 to 6 fit the shapes run
//! 70 saw. Opening and closing the provider is served, and run 71's first
//! operation finds no containers: every other container, blob and update
//! call stays refused and counted, so the next run names the one the title
//! needs.

use crate::runtime::{table, Interface, E_INVALIDARG, SLOTS, S_OK};
use crate::sound::guid;
use crate::xasync::{self, Block};
use anaconda_measure::Hatch;
use anaconda_native::with_run;
use std::ffi::c_char;
use std::sync::OnceLock;

/// The save family's provider and interface.
pub(crate) const SAVE: ([u8; 16], [u8; 16]) = (
    guid("704C3F58-E629-4CC2-B197-30511B996FE2"),
    guid("1BFFF3AF-F14A-40A3-8E35-9ADA906593F9"),
);
/// The pair whose slot 3 gives the title its id, which the save manager
/// builds its configuration id from (run 70).
pub(crate) const TITLE_ID: ([u8; 16], [u8; 16]) = (
    guid("973A344E-24BF-4D0F-8457-56C534892B29"),
    guid("2549F142-6419-4A06-97B5-931AAB7C2F34"),
);

/// The title id the host reports.
///
/// shortcut: a fixed id, not the title's own; read it from the title's
/// package configuration when saves are kept on disk under it.
const ID: u32 = 0x4e41_4341;

/// The one provider's handle: only its address is used.
static PROVIDER: u8 = 0;

fn provider() -> usize {
    std::ptr::addr_of!(PROVIDER) as usize
}

/// `XGameGetXboxTitleId(id)` (slot 3).
extern "win64" fn title_id(_: *const Interface, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out-pointer.
    unsafe { out.write_unaligned(ID) };
    S_OK
}

/// `XGameSaveInitializeProviderAsync(user, configuration, sync_on_demand,
/// block)` (slot 4): accepted, the block completed as the console's thread
/// pool would. Counted: nothing saved through it is kept.
extern "win64" fn initialize_provider_async(
    _: *const Interface,
    _user: usize,
    _configuration: *const c_char,
    _sync_on_demand: u8,
    block: *mut Block,
) -> i32 {
    if block.is_null() {
        return E_INVALIDARG;
    }
    with_run(|r| r.hatches.add(Hatch::SaveNotKept));
    xasync::complete(block)
}

/// `XGameSaveInitializeProviderResult(block, provider)` (slot 5).
extern "win64" fn initialize_provider_result(
    _: *const Interface,
    _block: *const Block,
    out: *mut usize,
) -> i32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's out-pointer.
    unsafe { out.write_unaligned(provider()) };
    S_OK
}

/// `XGameSaveCloseProvider(provider)` (slot 6): nothing to free.
extern "win64" fn close_provider(_: *const Interface, _provider: usize) -> i32 {
    S_OK
}

/// Slot 13, `(provider, name, context, callback)`: run 71's first save
/// operation, through `XAsyncRun`. Its shape fits
/// `XGameSaveEnumerateContainerInfoByName`, a guess from the shape. No
/// container is kept, so none is found and the callback is never called.
/// Counted.
extern "win64" fn enumerate_by_name(
    _: *const Interface,
    _provider: usize,
    _name: *const c_char,
    _context: usize,
    _callback: usize,
) -> i32 {
    with_run(|r| r.hatches.add(Hatch::SaveNotKept));
    S_OK
}

/// The save interface.
pub(crate) fn interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| {
            table(&[
                (4, initialize_provider_async as *const ()),
                (5, initialize_provider_result as *const ()),
                (6, close_provider as *const ()),
                (13, enumerate_by_name as *const ()),
            ])
        }),
    })
}

/// The title-id interface.
pub(crate) fn title_id_interface() -> &'static Interface {
    static METHODS: OnceLock<[usize; SLOTS]> = OnceLock::new();
    static OBJECT: OnceLock<Interface> = OnceLock::new();
    OBJECT.get_or_init(|| Interface {
        methods: METHODS.get_or_init(|| table(&[(3, title_id as *const ())])),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::mpsc;
    use std::sync::Mutex;
    use std::time::Duration;

    /// Calls slot `i` of `object` as `F`.
    fn method<F: Copy>(object: &Interface, i: usize) -> F {
        // SAFETY: the test names the method's own signature.
        unsafe { std::mem::transmute_copy(&object.methods[i]) }
    }

    static DONE: Mutex<Option<mpsc::Sender<usize>>> = Mutex::new(None);

    /// The title's open routine, cut down: read the provider, report it.
    extern "win64" fn routine(block: *mut Block) {
        let result: extern "win64" fn(*const Interface, *const Block, *mut usize) -> i32 =
            method(interface(), 5);
        let mut p = 0;
        assert_eq!(result(interface(), block, &mut p), S_OK);
        DONE.lock().unwrap().clone().unwrap().send(p).unwrap();
    }

    #[test]
    fn the_provider_opens_on_another_thread_and_closes() {
        let (send, receive) = mpsc::channel();
        *DONE.lock().unwrap() = Some(send);
        let block = Box::leak(Box::new(Block {
            callback: Some(routine),
            ..Block::default()
        }));
        let open: extern "win64" fn(*const Interface, usize, *const c_char, u8, *mut Block) -> i32 =
            method(interface(), 4);
        assert_eq!(open(interface(), 1, c"x".as_ptr(), 0, block), S_OK);
        let p = receive.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(p, provider());
        let find: extern "win64" fn(*const Interface, usize, *const c_char, usize, usize) -> i32 =
            method(interface(), 13);
        assert_eq!(find(interface(), p, c"x".as_ptr(), 0, 0), S_OK);
        let close: extern "win64" fn(*const Interface, usize) -> i32 = method(interface(), 6);
        assert_eq!(close(interface(), p), S_OK);
    }

    #[test]
    fn the_runtime_hands_out_the_save_and_title_id_interfaces() {
        // SAFETY: `QueryApiImpl`'s own signature.
        let query: extern "win64" fn(*const [u8; 16], *const [u8; 16], *mut *const c_void) -> i32 =
            unsafe { std::mem::transmute(crate::runtime::proc("QueryApiImpl")) };
        let mut out: *const c_void = std::ptr::null();
        assert_eq!(query(&SAVE.0, &SAVE.1, &mut out), S_OK);
        assert_eq!(out, (interface() as *const Interface).cast());
        assert_eq!(query(&TITLE_ID.0, &TITLE_ID.1, &mut out), S_OK);
        let id: extern "win64" fn(*const Interface, *mut u32) -> i32 =
            method(title_id_interface(), 3);
        let mut v = 0;
        assert_eq!(id(title_id_interface(), &mut v), S_OK);
        assert_eq!(v, ID);
    }
}
