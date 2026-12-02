//! The title's file opens, answered by the host (§5 step 1, host
//! functions) until streaming serves the title's files (§5 step 8): no file
//! exists. The title then takes its not-found paths, where the console
//! would have opened its packaged files. Each answer is counted.
//!
//! Also the code-page conversions the title's paths go through, for UTF-8,
//! which behave the same on the host.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;
use windows_sys::Win32::Foundation::{
    SetLastError, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Globalization::{MultiByteToWideChar, WideCharToMultiByte};

/// `INVALID_FILE_ATTRIBUTES`.
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
/// `CP_UTF8`.
const CP_UTF8: u32 = 65001;

fn not_found() {
    with_run(|r| r.hatches.add(Hatch::FileNotServed));
    // SAFETY: sets this thread's last error only.
    unsafe { SetLastError(ERROR_FILE_NOT_FOUND) };
}

/// `CreateFileW(path, access, share, security, disposition, flags,
/// template)`: not found.
// shortcut: every open fails, creating files included; serve the title's
// files from ANACONDA_GAME_DIR in step 8.
extern "win64" fn create_file_w(
    _path: *const u16,
    _access: u32,
    _share: u32,
    _security: *const c_void,
    _disposition: u32,
    _flags: u32,
    _template: *mut c_void,
) -> *mut c_void {
    not_found();
    INVALID_HANDLE_VALUE
}

/// `GetFileAttributesW(path)`: not found.
extern "win64" fn get_file_attributes_w(_path: *const u16) -> u32 {
    not_found();
    INVALID_FILE_ATTRIBUTES
}

/// `MultiByteToWideChar`, for UTF-8 only: the console's other code pages
/// may not match the host's.
extern "win64" fn multi_byte_to_wide_char(
    page: u32,
    flags: u32,
    text: *const u8,
    len: i32,
    out: *mut u16,
    room: i32,
) -> i32 {
    if page != CP_UTF8 {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
        return 0;
    }
    // SAFETY: the title's buffers, as the console function takes them.
    unsafe { MultiByteToWideChar(page, flags, text, len, out, room) }
}

/// `WideCharToMultiByte`, for UTF-8 only, as above.
#[allow(clippy::too_many_arguments)]
extern "win64" fn wide_char_to_multi_byte(
    page: u32,
    flags: u32,
    text: *const u16,
    len: i32,
    out: *mut u8,
    room: i32,
    default: *const u8,
    used_default: *mut i32,
) -> i32 {
    if page != CP_UTF8 {
        // SAFETY: sets this thread's last error only.
        unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
        return 0;
    }
    // SAFETY: the title's buffers, as the console function takes them.
    unsafe { WideCharToMultiByte(page, flags, text, len, out, room, default, used_default) }
}

/// The functions served here.
const OWN: &[(&str, *const ())] = &[
    ("CreateFileW", create_file_w as *const ()),
    ("GetFileAttributesW", get_file_attributes_w as *const ()),
    ("MultiByteToWideChar", multi_byte_to_wide_char as *const ()),
    ("WideCharToMultiByte", wide_char_to_multi_byte as *const ()),
];

fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    let kernel = dll == "kernel32.dll"
        || dll == "kernelbase.dll"
        || dll.starts_with("api-ms-win-core-file-")
        || dll.starts_with("api-ms-win-core-string-");
    kernel
        .then(|| OWN.iter().find(|(n, _)| *n == function).map(|&(_, f)| f))
        .flatten()
}

/// Serves each import of `dlls` that is one of these.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: each has the Win32 function's signature; stack
            // arguments are copied by the trampoline, and each lives as long
            // as the program.
            unsafe { table.insert(&slot.name, f) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::GetLastError;

    #[test]
    fn no_file_exists_yet() {
        let path: Vec<u16> = "C:\\Windows\\notepad.exe\0".encode_utf16().collect();
        assert_eq!(
            get_file_attributes_w(path.as_ptr()),
            INVALID_FILE_ATTRIBUTES
        );
        // SAFETY: reads this thread's last error.
        assert_eq!(unsafe { GetLastError() }, ERROR_FILE_NOT_FOUND);
        let h = create_file_w(
            path.as_ptr(),
            0,
            0,
            std::ptr::null(),
            3,
            0,
            std::ptr::null_mut(),
        );
        assert_eq!(h, INVALID_HANDLE_VALUE);
    }

    #[test]
    fn utf8_converts_and_other_pages_are_refused() {
        let text = "dé\0".as_bytes();
        let mut wide = [0u16; 8];
        let n = multi_byte_to_wide_char(CP_UTF8, 0, text.as_ptr(), -1, wide.as_mut_ptr(), 8);
        assert_eq!(&wide[..n as usize], &[0x64, 0xe9, 0]);
        let mut back = [0u8; 8];
        let m = wide_char_to_multi_byte(
            CP_UTF8,
            0,
            wide.as_ptr(),
            -1,
            back.as_mut_ptr(),
            8,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        assert_eq!(&back[..m as usize], text);
        assert_eq!(
            multi_byte_to_wide_char(0, 0, text.as_ptr(), -1, wide.as_mut_ptr(), 8),
            0
        );
    }

    #[test]
    fn served_from_the_file_and_string_sets() {
        assert!(own("api-ms-win-core-file-l1-1-0.dll!CreateFileW").is_some());
        assert!(own("api-ms-win-core-string-l1-1-0.dll!WideCharToMultiByte").is_some());
        assert_eq!(own("api-ms-win-core-file-l1-1-0.dll!ReadFile"), None);
        assert_eq!(own("other.dll!CreateFileW"), None);
    }
}
