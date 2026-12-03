//! The title's file opens (§5 step 8). A read of its package drive is served
//! from the player's game folder (`ANACONDA_GAME_DIR`), by the host's own
//! file functions; the handle it gives then works with the host's
//! `ReadFile` and the rest. Any other path, and any write to the game
//! folder, is not served: the title gets "not found" or "access denied",
//! each counted.
//!
//! Also the code-page conversions the title's paths go through, for UTF-8,
//! which behave the same on the host.

use crate::paths::game_path;
use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable, RunContext};
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use windows_sys::Win32::Foundation::{
    SetLastError, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Globalization::{MultiByteToWideChar, WideCharToMultiByte};
use windows_sys::Win32::Storage::FileSystem::{CreateFileW, GetFileAttributesW};

/// `INVALID_FILE_ATTRIBUTES`.
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
/// `CP_UTF8`.
const CP_UTF8: u32 = 65001;

/// `OPEN_EXISTING`: the only disposition that never makes or changes a file.
const OPEN_EXISTING: u32 = 3;
/// The access rights that only read: `GENERIC_READ`, `GENERIC_EXECUTE`,
/// `SYNCHRONIZE`, `READ_CONTROL`, `FILE_READ_ATTRIBUTES`, `FILE_EXECUTE`,
/// `FILE_READ_EA` and `FILE_READ_DATA`.
const READ_ACCESS: u32 = 0x8000_0000 | 0x2000_0000 | 0x10_0000 | 0x2_0000 | 0x80 | 0x20 | 0x8 | 0x1;

/// Answers a path `run` does not serve: `error`, counted.
fn not_served(run: &RunContext, path: &str, error: u32) {
    eprintln!("[files] not served: {path}");
    run.hatches.add(Hatch::FileNotServed);
    // SAFETY: sets this thread's last error only.
    unsafe { SetLastError(error) };
}

/// The title's NUL-ended wide `path`, as text.
pub(crate) fn text(path: *const u16) -> String {
    if path.is_null() {
        return String::new();
    }
    // SAFETY: the title passes a NUL-ended string.
    let len = (0..).take_while(|&i| unsafe { *path.add(i) } != 0).count();
    // SAFETY: `len` units were just read.
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path, len) })
}

/// Where `run` serves `path` from, as a NUL-ended wide host path.
fn served(run: &RunContext, path: &str) -> Option<Vec<u16>> {
    let mapped = game_path(path, run.game_dir()?)?;
    let mut wide: Vec<u16> = mapped.as_os_str().encode_wide().collect();
    wide.push(0);
    Some(wide)
}

/// Opens `path` for `run`: a read of the package drive opens the game
/// folder's file; anything else is not served.
fn open(
    run: &RunContext,
    path: &str,
    access: u32,
    share: u32,
    disposition: u32,
    flags: u32,
) -> HANDLE {
    let Some(host) = served(run, path) else {
        not_served(run, path, ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    };
    // The game folder is the player's copy: never written through here.
    if access & !READ_ACCESS != 0 || disposition != OPEN_EXISTING {
        not_served(run, path, ERROR_ACCESS_DENIED);
        return INVALID_HANDLE_VALUE;
    }
    // SAFETY: a NUL-ended host path; no security or template, which a read
    // of an existing file does not use. The host sets the last error.
    unsafe {
        CreateFileW(
            host.as_ptr(),
            access,
            share,
            std::ptr::null(),
            OPEN_EXISTING,
            flags,
            std::ptr::null_mut(),
        )
    }
}

/// Opens `path` to read for `run`, shared with other readers, as the
/// storage factory's file open does; `INVALID_HANDLE_VALUE` and the last
/// error when it is not served or not there.
pub(crate) fn open_to_read(run: &RunContext, path: &str) -> HANDLE {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    open(run, path, GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, 0)
}

/// `path`'s attributes for `run`: the game folder's answer for the package
/// drive.
fn attributes(run: &RunContext, path: &str) -> u32 {
    match served(run, path) {
        // SAFETY: a NUL-ended host path; the host sets the last error.
        Some(host) => unsafe { GetFileAttributesW(host.as_ptr()) },
        None => {
            not_served(run, path, ERROR_FILE_NOT_FOUND);
            INVALID_FILE_ATTRIBUTES
        }
    }
}

/// Outside a run nothing is served.
fn no_run() {
    // SAFETY: sets this thread's last error only.
    unsafe { SetLastError(ERROR_FILE_NOT_FOUND) };
}

/// `CreateFileW(path, access, share, security, disposition, flags,
/// template)`.
extern "win64" fn create_file_w(
    path: *const u16,
    access: u32,
    share: u32,
    _security: *const c_void,
    disposition: u32,
    flags: u32,
    _template: *mut c_void,
) -> HANDLE {
    let path = text(path);
    with_run(|r| open(r, &path, access, share, disposition, flags)).unwrap_or_else(|| {
        no_run();
        INVALID_HANDLE_VALUE
    })
}

/// `GetFileAttributesW(path)`.
extern "win64" fn get_file_attributes_w(path: *const u16) -> u32 {
    let path = text(path);
    with_run(|r| attributes(r, &path)).unwrap_or_else(|| {
        no_run();
        INVALID_FILE_ATTRIBUTES
    })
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
    fn the_package_drive_reads_from_the_game_folder_and_nothing_else() {
        use anaconda_measure::HatchTally;
        use std::sync::Arc;
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError};
        const GENERIC_READ: u32 = 0x8000_0000;
        const GENERIC_WRITE: u32 = 0x4000_0000;
        const FILE_SHARE_READ: u32 = 1;
        let root = std::env::temp_dir().join(format!("anaconda-files-{}", std::process::id()));
        std::fs::create_dir_all(root.join("data")).unwrap();
        std::fs::write(root.join("data").join("a.bin"), b"abc").unwrap();
        let hatches = Arc::new(HatchTally::new());
        let run = RunContext::new(0, Arc::clone(&hatches), None).with_game_dir(&root);
        let read =
            |path, access, disposition| open(&run, path, access, FILE_SHARE_READ, disposition, 0);

        let h = read(r"G:\data\a.bin", GENERIC_READ, OPEN_EXISTING);
        assert_ne!(h, INVALID_HANDLE_VALUE);
        // SAFETY: the handle just opened.
        unsafe { CloseHandle(h) };
        assert_eq!(attributes(&run, r"G:\data") & 0x10, 0x10, "a folder");
        assert_eq!(hatches.get(Hatch::FileNotServed), 0);

        // A write, or a create, is refused and counted.
        assert_eq!(
            read(r"G:\data\a.bin", GENERIC_WRITE, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        // SAFETY: reads this thread's last error.
        assert_eq!(unsafe { GetLastError() }, ERROR_ACCESS_DENIED);
        assert_eq!(
            read(r"G:\data\new.bin", GENERIC_READ, 1),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(
            std::fs::read_dir(root.join("data")).unwrap().count(),
            1,
            "nothing made"
        );
        // Another drive is not served.
        assert_eq!(
            read(r"C:\Windows\notepad.exe", GENERIC_READ, OPEN_EXISTING),
            INVALID_HANDLE_VALUE
        );
        // SAFETY: reads this thread's last error.
        assert_eq!(unsafe { GetLastError() }, ERROR_FILE_NOT_FOUND);
        assert_eq!(hatches.get(Hatch::FileNotServed), 3);
        std::fs::remove_dir_all(&root).unwrap();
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
