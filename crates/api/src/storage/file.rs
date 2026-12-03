//! The storage factory's file open (§5 step 8): `OpenFile(path, riid, out)`
//! opens the game folder's file read-only, as the title's `CreateFileW`
//! does, and gives a file object that holds the handle. The object answers
//! `GetFileInformation` and `Close`; its other methods are named and
//! counted as the factory's are.

use super::{unserved, E_FAIL, E_NOINTERFACE, E_POINTER, IID_IUNKNOWN, S_OK};
use crate::files::{open_to_read, text};
use anaconda_measure::Hatch;
use anaconda_native::{with_run, RunContext};
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
};

/// The answer outside a run.
const NOT_FOUND: u32 = from_win32(ERROR_FILE_NOT_FOUND);

/// `HRESULT_FROM_WIN32(error)`; `E_FAIL` for a failure that set no error.
const fn from_win32(error: u32) -> u32 {
    if error == 0 {
        E_FAIL
    } else {
        0x8007_0000 | (error & 0xffff)
    }
}

/// Slots, `IUnknown`'s three included; more than the interface has.
const SLOTS: usize = 16;

#[repr(transparent)]
struct Vtable([*const (); SLOTS]);
// SAFETY: immutable, and it names only functions.
unsafe impl Sync for Vtable {}

/// One open file, as COM lays it out: the vtable first.
#[repr(C)]
pub(super) struct File {
    vtable: &'static Vtable,
    refs: AtomicU32,
    /// The host handle, null once closed.
    handle: AtomicPtr<c_void>,
    /// The interface the title opened it as, which `QueryInterface` also
    /// answers.
    iid: [u8; 16],
}

impl File {
    /// Closes the handle once; later calls do nothing.
    fn close(&self) {
        let h = self.handle.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !h.is_null() {
            // SAFETY: the handle this object owned, closed once.
            unsafe { CloseHandle(h) };
        }
    }
}

/// Which file methods have been named on stderr, one bit each.
static NAMED: AtomicU64 = AtomicU64::new(0);

/// Whether the interface id of the first file opened has been named.
static FIRST_IID: AtomicU64 = AtomicU64::new(0);

extern "win64" fn query_interface(
    this: *const File,
    iid: *const [u8; 16],
    out: *mut *const c_void,
) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's IID, when not null, and a live object.
    let ours = !iid.is_null() && unsafe { *iid == IID_IUNKNOWN || *iid == (*this).iid };
    if ours {
        add_ref(this);
    }
    // SAFETY: the title's out-pointer.
    unsafe { *out = if ours { this.cast() } else { std::ptr::null() } };
    if ours {
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "win64" fn add_ref(this: *const File) -> u32 {
    // SAFETY: a live object the title holds a reference to.
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "win64" fn release(this: *const File) -> u32 {
    // SAFETY: a live object the title holds a reference to.
    let left = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) } - 1;
    if left == 0 {
        // SAFETY: the last reference: made by `Box::into_raw` in `open`.
        let file = unsafe { Box::from_raw(this.cast_mut()) };
        file.close();
    }
    left
}

/// `Close()` (slot 3): the handle is closed; the object lives until released.
extern "win64" fn close(this: *const File) -> u32 {
    // SAFETY: a live object the title holds a reference to.
    unsafe { (*this).close() };
    S_OK
}

/// `GetFileInformation(info)` (slot 4): the host's answer for the handle.
extern "win64" fn get_file_information(
    this: *const File,
    info: *mut BY_HANDLE_FILE_INFORMATION,
) -> u32 {
    if info.is_null() {
        return E_POINTER;
    }
    // SAFETY: a live object the title holds a reference to.
    let h: HANDLE = unsafe { (*this).handle.load(Ordering::Acquire) };
    if h.is_null() {
        return from_win32(ERROR_INVALID_HANDLE); // closed
    }
    // SAFETY: an open handle and the title's out-structure.
    if unsafe { GetFileInformationByHandle(h, info) } != 0 {
        S_OK
    } else {
        // SAFETY: reads this thread's last error.
        from_win32(unsafe { GetLastError() })
    }
}

extern "win64" fn method<const N: usize>(_this: *const File, a: usize, b: usize, c: usize) -> u32 {
    unserved("file", &NAMED, N, [a, b, c], super::E_NOTIMPL)
}

macro_rules! vtable {
    ($($n:literal)*) => {
        Vtable([
            query_interface as *const (),
            add_ref as *const (),
            release as *const (),
            close as *const (),
            get_file_information as *const (),
            $(method::<$n> as *const (),)*
        ])
    };
}

static VTABLE: Vtable = vtable!(5 6 7 8 9 10 11 12 13 14 15);

/// `buffer.len()` bytes of storage file `file` at `offset`, when `file` is
/// a file object made here and still open (run 39's requests name one).
pub(super) fn read_at(file: u64, offset: u64, buffer: &mut [u8]) -> Result<(), u32> {
    use std::os::windows::fs::FileExt;
    use std::os::windows::io::FromRawHandle;
    let file = file as *const File;
    // SAFETY: a request's source, read as an object only when its vtable
    // is ours.
    if file.is_null() || !std::ptr::eq(unsafe { (*file).vtable }, &VTABLE) {
        return Err(from_win32(ERROR_INVALID_HANDLE));
    }
    // SAFETY: as above, a live file object.
    let h = unsafe { (*file).handle.load(Ordering::Acquire) };
    if h.is_null() {
        return Err(from_win32(ERROR_INVALID_HANDLE));
    }
    // SAFETY: the object's open handle, borrowed and never closed here.
    let host = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_handle(h) });
    let mut done = 0;
    while done < buffer.len() {
        match host.seek_read(&mut buffer[done..], offset + done as u64) {
            Ok(0) => return Err(from_win32(38)), // ERROR_HANDLE_EOF
            Ok(n) => done += n,
            Err(e) => return Err(from_win32(e.raw_os_error().unwrap_or(0) as u32)),
        }
    }
    Ok(())
}

/// Opens `path` for `run` as interface `iid`: a new file object with one
/// reference, or the failure as an `HRESULT`.
// shortcut: any interface id is taken as the file interface, as the
// console's file interface id is not known yet; each open is counted and the
// first id named on stderr to check it. Check the id when step 8 serves the
// queue.
fn open(run: &RunContext, path: &str, iid: [u8; 16]) -> Result<*mut File, u32> {
    let h = open_to_read(run, path);
    if h == INVALID_HANDLE_VALUE {
        // SAFETY: reads this thread's last error, set by the open.
        return Err(from_win32(unsafe { GetLastError() }));
    }
    run.hatches.add(Hatch::StorageNotServed); // interface id taken unchecked
    if FIRST_IID.swap(1, Ordering::Relaxed) == 0 {
        eprintln!("[api] storage files opened as interface {iid:02x?}");
    }
    Ok(Box::into_raw(Box::new(File {
        vtable: &VTABLE,
        refs: AtomicU32::new(1),
        handle: AtomicPtr::new(h),
        iid,
    })))
}

/// The factory's `OpenFile(path, riid, out)`.
pub(super) extern "win64" fn open_file(
    _this: *const c_void,
    path: *const u16,
    iid: *const [u8; 16],
    out: *mut *mut c_void,
) -> u32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's out-pointer and IID, not null.
    let iid = unsafe {
        *out = std::ptr::null_mut();
        *iid
    };
    let path = text(path);
    match with_run(|r| open(r, &path, iid)).unwrap_or(Err(NOT_FOUND)) {
        Ok(file) => {
            // SAFETY: as above.
            unsafe { *out = file.cast() };
            S_OK
        }
        Err(hr) => hr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_measure::HatchTally;
    use std::sync::Arc;

    #[test]
    fn a_package_file_opens_answers_and_closes() {
        let root = std::env::temp_dir().join(format!("anaconda-storage-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.bin"), b"abcde").unwrap();
        let hatches = Arc::new(HatchTally::new());
        let run = RunContext::new(0, Arc::clone(&hatches), None).with_game_dir(&root);
        let iid = [9; 16];

        let file = open(&run, r"G:\a.bin", iid).unwrap();
        assert_eq!(hatches.get(Hatch::StorageNotServed), 1);
        // SAFETY: zeroed plain data.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        assert_eq!(get_file_information(file, &mut info), S_OK);
        assert_eq!((info.nFileSizeHigh, info.nFileSizeLow), (0, 5));
        let mut two = [0u8; 2];
        assert_eq!(read_at(file as u64, 2, &mut two), Ok(()));
        assert_eq!(&two, b"cd");
        assert_eq!(read_at(file as u64, 4, &mut two), Err(from_win32(38)));
        assert!(read_at(0, 0, &mut two).is_err());

        // Asked again as its own interface, it is another reference.
        let mut again = std::ptr::null();
        assert_eq!(query_interface(file, &iid, &mut again), S_OK);
        assert_eq!(again, file.cast_const().cast());
        assert_eq!(query_interface(file, &[7; 16], &mut again), E_NOINTERFACE);
        assert!(again.is_null());
        assert_eq!(release(file), 1);

        assert_eq!(close(file), S_OK);
        assert_eq!(
            get_file_information(file, &mut info),
            from_win32(ERROR_INVALID_HANDLE)
        );
        assert_eq!(close(file), S_OK, "a second close does nothing");
        assert_eq!(release(file), 0);
        // Closed and released: the file can be removed.
        std::fs::remove_file(root.join("a.bin")).unwrap();

        // Not there, or not the package drive: the host's error, as an
        // HRESULT; the second is counted.
        assert_eq!(open(&run, r"G:\none.bin", iid).unwrap_err(), NOT_FOUND);
        assert_eq!(open(&run, r"C:\a.bin", iid).unwrap_err(), NOT_FOUND);
        assert_eq!(hatches.get(Hatch::FileNotServed), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn open_file_checks_its_pointers_and_needs_a_run() {
        let path: Vec<u16> = "G:\\a.bin\0".encode_utf16().collect();
        let mut out = 1 as *mut c_void;
        assert_eq!(
            open_file(std::ptr::null(), path.as_ptr(), &[0; 16], &mut out),
            NOT_FOUND
        );
        assert!(out.is_null());
        assert_eq!(
            open_file(std::ptr::null(), path.as_ptr(), std::ptr::null(), &mut out),
            E_POINTER
        );
        assert_eq!(
            open_file(
                std::ptr::null(),
                path.as_ptr(),
                &[0; 16],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
    }
}
