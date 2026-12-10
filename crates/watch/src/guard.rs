//! Page protection as a write watch (design §2.2; docs/shader-draw-form.md
//! §12.4 step 67.11): the OS watches no write to a section view, so pages
//! the host keeps a card-memory copy of are made read-only, and the first
//! CPU write to each faults once into a vectored handler that marks the
//! page and makes it writable again. This module is the OS's part only:
//! which pages are protected, and what a fault means, is the caller's.
//!
//! The working-set trim and query ([`trim`], [`present`]) live here too,
//! shared by the pool touch census (step 67.9) and the pool's trim of
//! quiet twinned pages (step 67.12).

use crate::{query_working_set, Trim, WorkingSetPage, BLOCK_SIZE, PAGES_PER_BLOCK, PAGE_SIZE};
use std::ffi::c_void;
use std::io;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{GetLastError, ERROR_NOT_LOCKED, EXCEPTION_ACCESS_VIOLATION};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    VirtualProtect, VirtualQuery, VirtualUnlock, MEMORY_BASIC_INFORMATION, MEM_COMMIT,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY,
};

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

/// Whether the page at `address` is committed and writable now: a write
/// fault there was raised while another thread made it writable again
/// (a stale fault), so the write is to be made once more.
pub fn writable_now(address: u64) -> bool {
    const WRITABLE: u32 =
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    // SAFETY: all-zero is a valid MEMORY_BASIC_INFORMATION.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: asks about an address only; the OS fills `info` or fails.
    let filled = unsafe {
        VirtualQuery(
            address as usize as *const c_void,
            &mut info,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    filled != 0
        && info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && info.Protect & WRITABLE != 0
}

/// The most records one working-set query asks about.
const QUERY_PAGES: usize = 4096;

/// One mask of present 4 KiB pages per 64 KiB block of the `len` bytes at
/// `at` (whole blocks), in batches through `buffer`; `None` when a query
/// was refused. An address no longer mapped reads as not present.
pub fn present(at: u64, len: u64, buffer: &mut Vec<WorkingSetPage>) -> Option<Vec<u16>> {
    debug_assert_eq!(len % BLOCK_SIZE, 0, "whole 64 KiB blocks");
    let frames = len / PAGE_SIZE;
    let mut masks = vec![0u16; (len / BLOCK_SIZE) as usize];
    let mut first = 0;
    while first < frames {
        let n = (frames - first).min(QUERY_PAGES as u64);
        buffer.clear();
        buffer.extend((first..first + n).map(|f| WorkingSetPage::at(at + f * PAGE_SIZE)));
        if !query_working_set(buffer) {
            return None;
        }
        for (f, page) in (first..).zip(buffer.iter()) {
            if page.present() {
                masks[(f / PAGES_PER_BLOCK) as usize] |= 1 << (f % PAGES_PER_BLOCK);
            }
        }
        first += n;
    }
    Some(masks)
}

/// Takes the `len` bytes at `at` out of the working set, contents kept
/// (the OS answers `ERROR_NOT_LOCKED` when it did); a success means the
/// pages were locked and are now unlocked, not trimmed.
pub fn trim(at: u64, len: u64) -> Trim {
    // SAFETY: an address range only; nothing is read or written, and an
    // address no longer mapped is refused.
    let unlocked = unsafe { VirtualUnlock(at as usize as *const c_void, len as usize) };
    if unlocked != 0 {
        return Trim::Unlocked;
    }
    // SAFETY: reads this thread's last error.
    if unsafe { GetLastError() } == ERROR_NOT_LOCKED {
        Trim::Trimmed
    } else {
        Trim::Refused
    }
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
