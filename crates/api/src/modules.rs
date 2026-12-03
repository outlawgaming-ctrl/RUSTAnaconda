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
use windows_sys::Win32::Foundation::{
    SetLastError, ERROR_INSUFFICIENT_BUFFER, ERROR_MOD_NOT_FOUND, ERROR_PROC_NOT_FOUND,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetProcAddress, LoadLibraryW};

/// The module handle for a module `name` (a DLL name, `.dll` optional), or
/// null when the host serves no such module, counted.
fn module(name: &str) -> *mut c_void {
    let mut dll = name.to_ascii_lowercase();
    if !dll.contains('.') {
        dll.push_str(".dll");
    }
    if dll == crate::runtime::NAME {
        return crate::runtime::handle();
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

/// `LoadLibraryW(name)`, `LoadLibraryExW(name, file, flags)`: as
/// `GetModuleHandleW`, as the host DLLs served are loaded already and a
/// console DLL the host does not serve cannot be loaded.
extern "win64" fn load_library_w(name: *const u16) -> *mut c_void {
    if name.is_null() {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
        return std::ptr::null_mut();
    }
    get_module_handle_w(name)
}

extern "win64" fn load_library_ex_w(
    name: *const u16,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    load_library_w(name)
}

/// `LoadLibraryA` and `LoadLibraryExA`, as the wide forms.
extern "win64" fn load_library_a(name: *const c_char) -> *mut c_void {
    if name.is_null() {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_MOD_NOT_FOUND) };
        return std::ptr::null_mut();
    }
    get_module_handle_a(name)
}

extern "win64" fn load_library_ex_a(
    name: *const c_char,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    load_library_a(name)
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
    // An ordinal is a name pointer below 64 KiB.
    let ordinal = (name as usize) >> 16 == 0;
    if module == crate::runtime::handle() {
        let function = if ordinal {
            format!("#{}", name as usize)
        } else {
            // SAFETY: the title passes a NUL-terminated name.
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        let f = crate::runtime::proc(&function);
        return if f.is_null() { not_found() } else { f };
    }
    // The title's own exports are not served.
    if ordinal || Some(module as u64) == with_run(|r| r.base) {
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

/// The title's own path: its `argv[0]` name beside the host program, so
/// it names a directory as the console's does.
fn own_path() -> String {
    let name = crate::startup::ARGV0.to_string_lossy();
    match std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(&*name)))
    {
        Some(path) => path.to_string_lossy().into_owned(),
        None => format!("C:\\{name}"),
    }
}

/// `GetModuleFileNameW(module, buffer, size)`: the title's own path for
/// null or its image, the host's answer for a host module.
extern "win64" fn get_module_file_name_w(module: *mut c_void, buffer: *mut u16, size: u32) -> u32 {
    if !module.is_null() && Some(module as u64) != with_run(|r| r.base) {
        // SAFETY: the title's buffer of `size` units.
        return unsafe { GetModuleFileNameW(module, buffer, size) };
    }
    if size == 0 || buffer.is_null() {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
        return 0;
    }
    let path: Vec<u16> = own_path().encode_utf16().collect();
    // As Windows: a path too long is cut to `size - 1` units, NUL-ended,
    // and `size` is returned with ERROR_INSUFFICIENT_BUFFER.
    let len = path.len().min(size as usize - 1);
    // SAFETY: the title's buffer holds `size` units; `len < size`.
    unsafe {
        std::ptr::copy_nonoverlapping(path.as_ptr(), buffer, len);
        *buffer.add(len) = 0;
    }
    if len < path.len() {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
        size
    } else {
        len as u32
    }
}

/// The functions served here.
const OWN: &[(&str, *const ())] = &[
    ("GetModuleHandleA", get_module_handle_a as *const ()),
    ("GetModuleHandleW", get_module_handle_w as *const ()),
    ("GetModuleFileNameW", get_module_file_name_w as *const ()),
    ("GetProcAddress", get_proc_address as *const ()),
    ("LoadLibraryA", load_library_a as *const ()),
    ("LoadLibraryExA", load_library_ex_a as *const ()),
    ("LoadLibraryExW", load_library_ex_w as *const ()),
    ("LoadLibraryW", load_library_w as *const ()),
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
    fn loading_a_library_gives_only_what_is_served() {
        let served = load_library_ex_w(
            wide("api-ms-win-core-synch-l1-2-0.dll").as_ptr(),
            std::ptr::null_mut(),
            0x800,
        );
        assert_eq!(module_file_name(served).as_deref(), Some("kernel32.dll"));
        assert_eq!(
            load_library_ex_a(c"kernel32.dll".as_ptr(), std::ptr::null_mut(), 0x800),
            served
        );
        assert!(load_library_w(wide("xboxservices.dll").as_ptr()).is_null());
        assert!(load_library_a(std::ptr::null()).is_null());
    }

    #[test]
    fn the_game_runtime_is_the_stand_in_and_gives_only_what_it_serves() {
        let runtime = load_library_a(c"XGameRuntime.dll".as_ptr());
        assert_eq!(runtime, crate::runtime::handle());
        assert_eq!(get_module_handle_a(c"xgameruntime".as_ptr()), runtime);
        assert!(!get_proc_address(runtime, c"XGameRuntimeInitialize".as_ptr()).is_null());
        assert!(get_proc_address(runtime, c"XGameGetXboxTitleId".as_ptr()).is_null());
        // An ordinal is named, not taken for a pointer.
        assert!(get_proc_address(runtime, 5 as *const c_char).is_null());
    }

    #[test]
    fn the_title_s_own_file_name_is_its_name_in_a_directory() {
        let mut buffer = [0u16; 260];
        let len = get_module_file_name_w(std::ptr::null_mut(), buffer.as_mut_ptr(), 260);
        let path = String::from_utf16(&buffer[..len as usize]).unwrap();
        assert!(path.ends_with("\\title.exe"), "{path}");
        assert_eq!(buffer[len as usize], 0);
        // Too short: cut, NUL-ended, and the size returned.
        let mut short = [0xffffu16; 4];
        assert_eq!(
            get_module_file_name_w(std::ptr::null_mut(), short.as_mut_ptr(), 4),
            4
        );
        assert_eq!(short[3], 0);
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
        assert!(own("api-ms-win-core-libraryloader-l1-2-0.dll!LoadLibraryW").is_some());
        assert_eq!(
            own("api-ms-win-core-libraryloader-l1-2-0.dll!FreeLibrary"),
            None
        );
        assert_eq!(own("other.dll!GetProcAddress"), None);
    }
}
