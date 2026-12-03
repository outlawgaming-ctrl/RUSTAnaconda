//! The title's own threads, served by the host (§5 step 1, host functions).
//! `CreateThread` makes a host thread with the console's arguments and
//! flags (so `CREATE_SUSPENDED` holds and the handle is real), and runs the
//! title's start function on it as a title thread of the run: its own TLS
//! block and the TLS callbacks around it. The other thread functions work
//! on that handle and are forwarded.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use windows_sys::Win32::Foundation::{SetLastError, ERROR_NOT_SUPPORTED};
use windows_sys::Win32::System::Threading::{CreateThread, GetCurrentThreadId, GetThreadId};

/// A title thread's body, boxed to pass through the OS start parameter.
type Body = Box<dyn FnOnce() -> u32 + Send>;

unsafe extern "system" fn thread_start(body: *mut c_void) -> u32 {
    // SAFETY: `create_thread` passes a boxed body and gives it up.
    let body = unsafe { Box::from_raw(body.cast::<Body>()) };
    let code = body();
    // SAFETY: reads this thread's id.
    let id = unsafe { GetCurrentThreadId() };
    eprintln!("[threads] title thread {id} ended, exit code {code:#x}");
    code
}

/// `address` as an offset into the title image when it falls in it.
fn in_title(address: u64, base: u64) -> String {
    match address.checked_sub(base) {
        Some(rva) if base != 0 && rva < 1 << 32 => format!("title+{rva:#x}"),
        _ => format!("{address:#x}"),
    }
}

/// `CreateThread(attributes, stack, start, param, flags, id)`. Fails with
/// `ERROR_NOT_SUPPORTED` outside a run that starts threads.
extern "win64" fn create_thread(
    attributes: *const c_void,
    stack: usize,
    start: u64,
    param: u64,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    // SAFETY: the title's own start function, run as a title thread.
    let made =
        with_run(|r| unsafe { r.title_thread(start, param) }.zip(r.default_stack())).flatten();
    let Some((body, default_stack)) = made else {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_NOT_SUPPORTED) };
        return std::ptr::null_mut();
    };
    let body: *mut Body = Box::into_raw(Box::new(Box::new(body)));
    let stack = if stack == 0 { default_stack } else { stack };
    // SAFETY: the title's arguments, with our start routine; the body is
    // freed by the thread, or here when no thread was made.
    let handle = unsafe {
        CreateThread(
            attributes.cast(),
            stack,
            Some(thread_start),
            body.cast(),
            flags,
            id,
        )
    };
    if handle.is_null() {
        // SAFETY: no thread took it.
        drop(unsafe { Box::from_raw(body) });
    }
    let base = with_run(|r| r.base).unwrap_or(0);
    // SAFETY: reads the handle's thread id; 0 for a null handle.
    let tid = unsafe { GetThreadId(handle) };
    eprintln!(
        "[threads] title thread {tid} made: start {}, parameter {param:#x}, flags {flags:#x}",
        in_title(start, base)
    );
    handle
}

/// The host function for the import `name` (`dll!function`), if it is one
/// of these.
fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    let served = dll.starts_with("api-ms-win-core-processthreads-")
        || dll == "kernel32.dll"
        || dll == "kernelbase.dll";
    (served && function == "CreateThread").then_some(create_thread as *const ())
}

/// Serves each import of `dlls` that is one of these, replacing any
/// forward.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: an `extern "win64"` function with the Win32
            // function's signature; its stack arguments are read by the
            // trampoline as for any host function, and it lives as long as
            // the program.
            unsafe { table.insert(&slot.name, f) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_thread_starts_outside_a_run() {
        let h = create_thread(std::ptr::null(), 0, 0, 0, 0, std::ptr::null_mut());
        assert!(h.is_null());
    }

    #[test]
    fn only_create_thread_is_served_here() {
        assert!(own("api-ms-win-core-processthreads-l1-1-0.dll!CreateThread").is_some());
        assert!(own("KERNEL32.dll!CreateThread").is_some());
        assert_eq!(
            own("api-ms-win-core-processthreads-l1-1-0.dll!ResumeThread"),
            None
        );
        assert_eq!(own("other.dll!CreateThread"), None);
    }
}
