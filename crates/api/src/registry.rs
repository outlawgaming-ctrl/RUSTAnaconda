//! The console's registry, as far as the title reads it (§5 step 1, host
//! functions): the key that names the device type. The host's own
//! registry is a PC's, which would make the title take its PC paths; every
//! other key is reported missing and counted.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, HostTable};
use std::ffi::c_void;

/// `HKEY_LOCAL_MACHINE`, as the handle a 64-bit caller passes.
const HKEY_LOCAL_MACHINE: u64 = 0xffff_ffff_8000_0002;
/// The one key served, under `HKEY_LOCAL_MACHINE`.
const OEM_KEY: &str = r"software\microsoft\windows nt\currentversion\oem";
/// Its handle: any value the title cannot mistake for another key.
const OEM_HANDLE: u64 = 0x0000_0000_0e30_0001;
/// The value under it naming the console model.
const CONSOLE_MODE: &str = "consolemode";
/// The model the host presents: the higher-spec next gen console.
const HIGH_MODEL: u32 = 0x64;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_MORE_DATA: u32 = 234;
const REG_DWORD: u32 = 4;
const DWORD_SIZE: u32 = 4;

/// A NUL-terminated wide string, lower-cased, or `None` for null.
///
/// # Safety
///
/// `s` is null or NUL-terminated.
unsafe fn lower(s: *const u16) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let len = (0..).take_while(|&i| *s.add(i) != 0).count();
    Some(String::from_utf16_lossy(std::slice::from_raw_parts(s, len)).to_lowercase())
}

extern "win64" fn reg_open_key_w(key: u64, sub_key: *const u16, result: *mut u64) -> u32 {
    // SAFETY: the title passes a NUL-terminated name or null.
    let sub = unsafe { lower(sub_key) };
    let path = sub.as_deref().map(|s| s.trim_matches('\\'));
    if key == HKEY_LOCAL_MACHINE && path == Some(OEM_KEY) && !result.is_null() {
        // SAFETY: the title passes where the handle goes.
        unsafe { *result = OEM_HANDLE };
        return ERROR_SUCCESS;
    }
    with_run(|r| r.hatches.add(Hatch::RegistryKeyNotServed));
    ERROR_FILE_NOT_FOUND
}

extern "win64" fn reg_query_value_ex_w(
    key: u64,
    name: *const u16,
    _reserved: *mut u32,
    kind: *mut u32,
    data: *mut u8,
    size: *mut u32,
) -> u32 {
    if key != OEM_HANDLE {
        return ERROR_INVALID_HANDLE;
    }
    // SAFETY: the title passes a NUL-terminated name or null.
    if unsafe { lower(name) }.as_deref() != Some(CONSOLE_MODE) {
        return ERROR_FILE_NOT_FOUND;
    }
    // SAFETY: each pointer is null or the title's, as the function takes.
    unsafe {
        if !kind.is_null() {
            *kind = REG_DWORD;
        }
        if size.is_null() {
            return if data.is_null() {
                ERROR_SUCCESS
            } else {
                ERROR_INVALID_HANDLE
            };
        }
        let room = *size;
        *size = DWORD_SIZE;
        if data.is_null() {
            return ERROR_SUCCESS;
        }
        if room < DWORD_SIZE {
            return ERROR_MORE_DATA;
        }
        data.cast::<u32>().write_unaligned(HIGH_MODEL);
    }
    ERROR_SUCCESS
}

extern "win64" fn reg_close_key(key: u64) -> u32 {
    if key == OEM_HANDLE {
        ERROR_SUCCESS
    } else {
        ERROR_INVALID_HANDLE
    }
}

const OWN: &[(&str, *const c_void)] = &[
    ("RegCloseKey", reg_close_key as *const c_void),
    ("RegOpenKeyW", reg_open_key_w as *const c_void),
    ("RegQueryValueExW", reg_query_value_ex_w as *const c_void),
];

fn own(name: &str) -> Option<*const c_void> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    (dll == "advapi32.dll" || dll.starts_with("api-ms-win-core-registry-"))
        .then(|| OWN.iter().find(|(n, _)| *n == function).map(|&(_, f)| f))
        .flatten()
}

/// Serves each import of `dlls` that is one of these.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: each has the Win32 function's signature, takes at most
            // two stack arguments and lives as long as the program.
            unsafe { table.insert(&slot.name, f.cast()) };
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
    fn the_console_model_is_read_as_the_title_reads_it() {
        let mut key = 0;
        let path = wide(r"Software\Microsoft\Windows NT\CurrentVersion\OEM");
        assert_eq!(
            reg_open_key_w(HKEY_LOCAL_MACHINE, path.as_ptr(), &mut key),
            0
        );
        let (mut kind, mut value, mut size) = (0, 0u32, 4);
        let name = wide("ConsoleMode");
        let got = reg_query_value_ex_w(
            key,
            name.as_ptr(),
            std::ptr::null_mut(),
            &mut kind,
            (&mut value as *mut u32).cast(),
            &mut size,
        );
        assert_eq!((got, kind, value, size), (0, REG_DWORD, HIGH_MODEL, 4));
        assert_eq!(reg_close_key(key), 0);
    }

    #[test]
    fn a_short_buffer_is_told_the_size() {
        let (mut value, mut size) = (0u16, 2);
        let got = reg_query_value_ex_w(
            OEM_HANDLE,
            wide("consolemode").as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            (&mut value as *mut u16).cast(),
            &mut size,
        );
        assert_eq!((got, value, size), (ERROR_MORE_DATA, 0, 4));
    }

    #[test]
    fn every_other_key_and_value_is_missing() {
        let mut key = 0;
        let other = wide(r"Software\Other");
        assert_eq!(
            reg_open_key_w(HKEY_LOCAL_MACHINE, other.as_ptr(), &mut key),
            ERROR_FILE_NOT_FOUND
        );
        assert_eq!(key, 0);
        let got = reg_query_value_ex_w(
            OEM_HANDLE,
            wide("Other").as_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(got, ERROR_FILE_NOT_FOUND);
        assert_eq!(reg_close_key(7), ERROR_INVALID_HANDLE);
        assert!(own("ADVAPI32.dll!RegOpenKeyW").is_some());
        assert_eq!(own("advapi32.dll!RegSetValueExW"), None);
    }
}
