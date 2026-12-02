//! The title's module lookups, served by the host (§5 step 1, host
//! functions). `GetModuleHandle` answers with the title's own image for
//! no name and with the host DLL that serves a console DLL's imports;
//! `GetProcAddress` answers only with what the import table would: a
//! forwarded function. The host's own `GetProcAddress` would hand the
//! title any host export, past this crate's choices.

use crate::{forward, host_dll};
use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::{c_char, c_void, CStr};
use windows_sys::Win32::Foundation::{SetLastError, ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND};
use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetProcAddress, LoadLibraryW};

/// The module handle for a module `name` (a DLL name, `.dll` optional), or
/// null when the host serves no such module, counted.
fn module(name: &str) -> *mut c_void {
    let mut dll = name.to_ascii_lowercase();
    if !dll.contains('.') {
        dll.push_str(".dll");
    }
    let Some(host) = host_dll(&dll) else {
        with_run(|r| r.hatches.add(Hatch::ModuleNotServed));
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
        return std::ptr::null_mut();
    };
    let wide: Vec<u16> = host.encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated system DLL name; it stays loaded.
    unsafe { LoadLibraryW(wide.as_ptr()) }
}

/// The title's own image, for a null name.
fn own_image() -> *mut c_void {
    with_run(|r| r.base as *mut c_void).unwrap_or(std::ptr::null_mut())
}

extern "win64" fn get_module_handle_w(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return own_image();
    }
    // SAFETY: the title passes a NUL-terminated wide string.
    let name = unsafe {
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(name, len))
    };
    module(&name)
}

extern "win64" fn get_module_handle_a(name: *const c_char) -> *mut c_void {
    if name.is_null() {
        return own_image();
    }
    // SAFETY: the title passes a NUL-terminated string.
    module(&unsafe { CStr::from_ptr(name) }.to_string_lossy())
}

/// The lower-case file name of the host module `module`, if it is one.
fn module_file_name(module: *mut c_void) -> Option<String> {
    let mut path = [0u16; 260];
    // SAFETY: writes at most `path.len()` units into `path`.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let file = path.rsplit(['\\', '/']).next()?;
    (!file.is_empty()).then(|| file.to_ascii_lowercase())
}

extern "win64" fn get_proc_address(module: *mut c_void, name: *const c_char) -> *const c_void {
    let not_found = || {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_PROC_NOT_FOUND) };
        std::ptr::null()
    };
    // An ordinal (a name pointer below 64 KiB) or the title's own exports.
    if (name as usize) >> 16 == 0 || Some(module as u64) == with_run(|r| r.base) {
        return not_found();
    }
    // SAFETY: the title passes a NUL-terminated name.
    let function = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let Some(file) = module_file_name(module) else {
        return not_found();
    };
    let key = format!("{file}!{function}");
    let Some(f) = forward(&key) else {
        return not_found();
    };
    let Ok(name) = std::ffi::CString::new(f.function) else {
        return not_found();
    };
    // SAFETY: a module handle from `module`, and a NUL-terminated name.
    match unsafe { GetProcAddress(module, name.as_ptr().cast()) } {
        Some(address) => address as *const c_void,
        None => not_found(),
    }
}

/// The functions served here.
const OWN: &[(&str, *const ())] = &[
    ("GetModuleHandleA", get_module_handle_a as *const ()),
    ("GetModuleHandleW", get_module_handle_w as *const ()),
    ("GetProcAddress", get_proc_address as *const ()),
];

fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    let kernel = dll == "kernel32.dll"
        || dll == "kernelbase.dll"
        || dll.starts_with("api-ms-win-core-libraryloader-");
    kernel
        .then(|| OWN.iter().find(|(n, _)| *n == function).map(|&(_, f)| f))
        .flatten()
}

/// Serves each import of `dlls` that is one of these.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: each has the Win32 function's signature, takes no
            // stack arguments and lives as long as the program.
            unsafe { table.insert(&slot.name, f) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn a_console_api_set_gives_the_host_module_that_serves_it() {
        let h = get_module_handle_w(wide("api-ms-win-core-synch-l1-2-0.dll").as_ptr());
        assert!(!h.is_null());
        assert_eq!(module_file_name(h).as_deref(), Some("kernel32.dll"));
        let sleep = get_proc_address(h, c"SleepConditionVariableCS".as_ptr());
        assert!(!sleep.is_null());
        // A function the host does not forward is not found.
        assert!(get_proc_address(h, c"CreateFileW".as_ptr()).is_null());
        assert!(get_proc_address(h, 7 as *const c_char).is_null());
        assert_eq!(get_module_handle_a(c"kernel32".as_ptr()), h);
    }

    #[test]
    fn a_module_the_host_does_not_serve_is_not_found() {
        assert!(get_module_handle_w(wide("xmem.dll").as_ptr()).is_null());
        // Outside a run there is no image of the title's own.
        assert!(get_module_handle_w(std::ptr::null()).is_null());
    }

    #[test]
    fn only_kernel_imports_are_served() {
        assert!(own("api-ms-win-core-libraryloader-l1-2-0.dll!GetProcAddress").is_some());
        assert!(own("KERNEL32.dll!GetModuleHandleW").is_some());
        assert_eq!(
            own("api-ms-win-core-libraryloader-l1-2-0.dll!LoadLibraryW"),
            None
        );
        assert_eq!(own("other.dll!GetProcAddress"), None);
    }
}
