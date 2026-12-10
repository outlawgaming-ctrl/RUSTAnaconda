//! Page protection as a write watch (design §2.2; docs/shader-draw-form.md
//! §12.4 step 67.11): the OS watches no write to a section view, so pages
//! the host keeps a card-memory copy of are made read-only, and the first
//! CPU write to each faults once into a vectored handler that marks the
//! page and makes it writable again. This module is the OS's part only:
//! which pages are protected, and what a fault means, is the caller's.

use std::ffi::c_void;
use std::io;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READONLY, PAGE_READWRITE};

/// Ask to be called before handlers already registered.
const FIRST: u32 = 1;
/// An access violation's first parameter for a write.
const WRITE_ACCESS: usize = 1;

/// Makes the `len` bytes at `at`, whole pages of one view mapped
/// read-write, read-only (`writable` false) or read-write again. One call
/// cannot span two views: the caller splits by view.
pub fn protect(at: u64, len: u64, writable: bool) -> io::Result<()> {
    let protection = if writable {
        PAGE_READWRITE
    } else {
        PAGE_READONLY
    };
    let mut old = 0u32;
    // SAFETY: changes the protection of the caller's pages only; the OS
    // refuses addresses that are not one mapped view.
    let ok = unsafe {
        VirtualProtect(
            at as usize as *const c_void,
            len as usize,
            protection,
            &mut old,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// What the write-fault handler is asked of a fault at an address: `true`
/// when the fault was ours and its page is writable again, so the write is
/// made once more. It must not allocate, wait on anything but a short
/// lock, or write memory it protects.
pub type OnWrite = fn(address: u64) -> bool;

/// The handler's question, set once by [`install`].
// shortcut: a vectored handler has no context argument, so the one
// question is a static; one per process is all the host needs.
static ON_WRITE: OnceLock<OnWrite> = OnceLock::new();

/// Registers the write-fault handler, first, asking `on_write` of each
/// write access violation. Only the first call registers: later ones keep
/// its question and give its result. The handler stays for the process,
/// as the protection it answers for may outlive any owner.
pub fn install(on_write: OnWrite) -> io::Result<()> {
    static INSTALLED: OnceLock<Result<(), i32>> = OnceLock::new();
    let installed = INSTALLED.get_or_init(|| {
        let _ = ON_WRITE.set(on_write);
        // SAFETY: `handler` is a valid handler for the process's life.
        let handle = unsafe { AddVectoredExceptionHandler(FIRST, Some(handler)) };
        if handle.is_null() {
            Err(io::Error::last_os_error().raw_os_error().unwrap_or(0))
        } else {
            Ok(())
        }
    });
    installed.map_err(io::Error::from_raw_os_error)
}

/// Ends the process if a panic tries to unwind out of the handler.
struct AbortOnUnwind;

impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        std::process::abort();
    }
}

/// The vectored handler: a write access violation the question answers
/// for continues; any other exception goes on to the next handler as it
/// came.
unsafe extern "system" fn handler(pointers: *mut EXCEPTION_POINTERS) -> i32 {
    let guard = AbortOnUnwind;
    // SAFETY: the system passes a valid record.
    let record = unsafe { &*(*pointers).ExceptionRecord };
    let answer = match (record.ExceptionCode, ON_WRITE.get()) {
        (EXCEPTION_ACCESS_VIOLATION, Some(on_write))
            if record.NumberParameters >= 2 && record.ExceptionInformation[0] == WRITE_ACCESS =>
        {
            if on_write(record.ExceptionInformation[1] as u64) {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        _ => EXCEPTION_CONTINUE_SEARCH,
    };
    std::mem::forget(guard);
    answer
}
