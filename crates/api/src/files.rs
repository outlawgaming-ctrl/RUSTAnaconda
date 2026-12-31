//! The title's file opens (§5 step 8). A read of its package drive is served
//! from the player's game folder (`ANACONDA_GAME_DIR`), by the host's own
//! file functions; the handle it gives then works with the host's
//! `ReadFile` and the rest. Any other path, and any write to the game
//! folder, is not served: the title gets "not found" or "access denied",
//! each counted.
//!
//! `ReadFile` is the host's, told to the run's GPU memory around the call:
//! the OS's write watch misses an overlapped or unbuffered read pending at
//! a watch reset, so the card-memory twins list each read's pages
//! themselves (docs/shader-draw-form.md §12.4 step 67.5b).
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
    GetLastError, SetLastError, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER,
    ERROR_IO_PENDING, ERROR_NOACCESS, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Globalization::{MultiByteToWideChar, WideCharToMultiByte};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FindClose, FindFirstFileW, FindNextFileW, GetFileAttributesExW,
    GetFileAttributesW, ReadFile, WIN32_FIND_DATAW,
};
use windows_sys::Win32::System::IO::OVERLAPPED;

extern "C" {
    /// The host C runtime's `_wstat64`, whose `struct _stat64` layout the
    /// console's C runtime shares (both x64 UCRT).
    fn _wstat64(path: *const u16, buffer: *mut c_void) -> i32;
    /// The host C runtime's `errno`, which the title's C runtime imports
    /// are forwarded to.
    fn _errno() -> *mut i32;
}

/// `ENOENT`.
const ENOENT: i32 = 2;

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
/// error when it is not served or not there. Synchronous and buffered (no
/// flags): the OS copies such a read on the calling thread by page writes
/// its watch lists, so the host's reads are not told to the twins (step
/// 67.5b). Any other flags would have to be.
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

/// The first match of `pattern` (which may end in a wildcard) for `run`,
/// with its find data in `data`: the game folder's answer for the package
/// drive.
fn find_first(run: &RunContext, pattern: &str, data: *mut WIN32_FIND_DATAW) -> HANDLE {
    match served(run, pattern) {
        // SAFETY: a NUL-ended host path and the title's find data; the host
        // sets the last error.
        Some(host) => unsafe { FindFirstFileW(host.as_ptr(), data) },
        None => {
            not_served(run, pattern, ERROR_FILE_NOT_FOUND);
            INVALID_HANDLE_VALUE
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

/// `ReadFile(file, buffer, bytes, read, overlapped)`: the host's, with
/// every argument unchanged. With a run whose GPU memory tracks reads, the
/// read's span is told before the call, so no watch reset falls between
/// the two unseen, and whether it is still pending after. The last error
/// is the host call's.
extern "win64" fn read_file(
    file: HANDLE,
    buffer: *mut u8,
    bytes: u32,
    read: *mut u32,
    overlapped: *mut OVERLAPPED,
) -> i32 {
    let issued = with_run(|r| {
        r.gpu()
            .and_then(|g| g.read_issued(buffer as u64, bytes.into(), overlapped as u64))
    })
    .flatten();
    // SAFETY: the title's handle, buffer, count and `OVERLAPPED`, as it
    // gave them to the console's function.
    let ok = unsafe { ReadFile(file, buffer, bytes, read, overlapped) };
    // SAFETY: this thread's last error, read at once.
    let error = unsafe { GetLastError() };
    if issued.is_some() || (ok == 0 && error == ERROR_NOACCESS) {
        with_run(|r| {
            if let Some(gpu) = r.gpu() {
                if let Some(id) = issued {
                    gpu.read_returned(id, ok == 0 && error == ERROR_IO_PENDING);
                }
                // A write-protected pool page the read was not pinned
                // over (step 67.11): the pool's twins leave.
                if ok == 0 && error == ERROR_NOACCESS {
                    gpu.read_refused();
                }
            }
        });
        // SAFETY: sets this thread's last error only, back to the call's.
        unsafe { SetLastError(error) };
    }
    ok
}

/// `GetFileAttributesW(path)`.
extern "win64" fn get_file_attributes_w(path: *const u16) -> u32 {
    let path = text(path);
    with_run(|r| attributes(r, &path)).unwrap_or_else(|| {
        no_run();
        INVALID_FILE_ATTRIBUTES
    })
}

/// `FindFirstFileW(pattern, data)`: never 0, which the title takes as a
/// match (run 51).
extern "win64" fn find_first_file_w(pattern: *const u16, data: *mut WIN32_FIND_DATAW) -> HANDLE {
    let pattern = text(pattern);
    with_run(|r| find_first(r, &pattern, data)).unwrap_or_else(|| {
        no_run();
        INVALID_HANDLE_VALUE
    })
}

/// `FindNextFileW(find, data)`: the host's, as every find handle the title
/// holds came from the host's `FindFirstFileW`.
extern "win64" fn find_next_file_w(find: HANDLE, data: *mut WIN32_FIND_DATAW) -> i32 {
    // SAFETY: the title's find handle and find data.
    unsafe { FindNextFileW(find, data) }
}

/// `FindClose(find)`: the host's, as above.
extern "win64" fn find_close(find: HANDLE) -> i32 {
    // SAFETY: the title's find handle.
    unsafe { FindClose(find) }
}

/// `GetFileAttributesExW(path, level, info)`: the game folder's answer for
/// the package drive.
extern "win64" fn get_file_attributes_ex_w(path: *const u16, level: i32, info: *mut c_void) -> i32 {
    let path = text(path);
    let host = with_run(|r| {
        served(r, &path).or_else(|| {
            not_served(r, &path, ERROR_FILE_NOT_FOUND);
            None
        })
    });
    match host {
        // SAFETY: a NUL-ended host path and the title's buffer for `level`;
        // the host sets the last error.
        Some(Some(host)) => unsafe { GetFileAttributesExW(host.as_ptr(), level, info) },
        Some(None) => 0,
        None => {
            no_run();
            0
        }
    }
}

/// `_wstat64(path, stat)`: the game folder's answer for the package drive,
/// otherwise -1 with `ENOENT`.
extern "win64" fn wstat64(path: *const u16, stat: *mut c_void) -> i32 {
    let path = text(path);
    let host = with_run(|r| {
        served(r, &path).or_else(|| {
            eprintln!("[files] not served: {path}");
            r.hatches.add(Hatch::FileNotServed);
            None
        })
    })
    .flatten();
    match host {
        // SAFETY: a NUL-ended host path and the title's `struct _stat64`.
        Some(host) => unsafe { _wstat64(host.as_ptr(), stat) },
        None => {
            // SAFETY: this thread's errno.
            unsafe { *_errno() = ENOENT };
            -1
        }
    }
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
    ("ReadFile", read_file as *const ()),
    ("GetFileAttributesW", get_file_attributes_w as *const ()),
    (
        "GetFileAttributesExW",
        get_file_attributes_ex_w as *const (),
    ),
    ("FindFirstFileW", find_first_file_w as *const ()),
    ("FindNextFileW", find_next_file_w as *const ()),
    ("FindClose", find_close as *const ()),
    ("MultiByteToWideChar", multi_byte_to_wide_char as *const ()),
    ("WideCharToMultiByte", wide_char_to_multi_byte as *const ()),
];

fn own(name: &str) -> Option<*const ()> {
    let (dll, function) = name.split_once('!')?;
    let dll = dll.to_ascii_lowercase();
    let crt = dll == "ucrtbase.dll" || dll.starts_with("api-ms-win-crt-filesystem-");
    if crt && function == "_wstat64" {
        return Some(wstat64 as *const ());
    }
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
        // A folder search finds its file, and the find handle is the host's.
        // SAFETY: find data is plain data, valid zeroed.
        let mut found: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
        let find = find_first(&run, r"G:\data\*.bin", &mut found);
        assert_ne!(find, INVALID_HANDLE_VALUE);
        assert_eq!(text(found.cFileName.as_ptr()), "a.bin");
        assert_eq!(find_next_file_w(find, &mut found), 0, "one file");
        assert_ne!(find_close(find), 0);
        assert_eq!(
            find_first(&run, r"G:\data\*.txt", &mut found),
            INVALID_HANDLE_VALUE,
            "no match is -1, never 0"
        );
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
        assert_eq!(
            find_first(&run, r"C:\Windows\*", &mut found),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(hatches.get(Hatch::FileNotServed), 4);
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

    /// What a read told the run's GPU memory.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Told {
        /// The span, the `OVERLAPPED`, and the buffer's first byte then.
        Issued(u64, u64, u64, u8),
        Returned(u64, bool),
        Unseen,
        Refused,
    }

    /// GPU memory that keeps what it is told of reads.
    #[derive(Debug, Default)]
    struct Reads(std::sync::Mutex<Vec<Told>>);

    /// The id every read gets.
    const READ_ID: u64 = 7;

    impl anaconda_memory::GpuMemory for Reads {
        fn commit(&self, _: u64, _: u64) -> Result<(), String> {
            Ok(())
        }

        fn release(&self, _: u64, _: u64, free: &mut dyn FnMut() -> bool) -> bool {
            free()
        }

        fn reads_unseen(&self) {
            self.0.lock().unwrap().push(Told::Unseen);
        }

        fn read_issued(&self, at: u64, bytes: u64, overlapped: u64) -> Option<u64> {
            // SAFETY: the tests read into live buffers of at least a byte.
            let first = unsafe { *(at as *const u8) };
            let told = Told::Issued(at, bytes, overlapped, first);
            self.0.lock().unwrap().push(told);
            Some(READ_ID)
        }

        fn read_returned(&self, id: u64, pending: bool) {
            self.0.lock().unwrap().push(Told::Returned(id, pending));
        }

        fn read_refused(&self) {
            self.0.lock().unwrap().push(Told::Refused);
        }
    }

    /// A run in `root` whose GPU memory is `reads`.
    fn run_with(reads: &std::sync::Arc<Reads>, root: &std::path::Path) -> RunContext {
        use anaconda_measure::HatchTally;
        let gpu: std::sync::Arc<dyn anaconda_memory::GpuMemory> = reads.clone();
        RunContext::new(0, std::sync::Arc::new(HatchTally::new()), Some(gpu)).with_game_dir(root)
    }

    /// A temporary folder, removed when dropped, also after a failed assert.
    struct Folder(std::path::PathBuf);

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A folder holding `data/a.bin`: two pages of `byte`.
    fn game_folder(name: &str, byte: u8) -> Folder {
        let root =
            std::env::temp_dir().join(format!("anaconda-reads-{name}-{}", std::process::id()));
        std::fs::create_dir_all(root.join("data")).unwrap();
        std::fs::write(root.join("data").join("a.bin"), [byte; 2 * PAGE]).unwrap();
        Folder(root)
    }

    /// A host page.
    const PAGE: usize = 4096;
    const GENERIC_READ: u32 = 0x8000_0000;
    /// `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`.
    const OVERLAPPED_UNBUFFERED: u32 = 0x4000_0000 | 0x2000_0000;

    #[test]
    fn a_read_is_told_before_the_call_and_ended_after() {
        use windows_sys::Win32::Foundation::CloseHandle;
        let reads = std::sync::Arc::new(Reads::default());
        let root = game_folder("buffered", 0x5a);
        let run = run_with(&reads, &root.0);
        let file = open(&run, r"G:\data\a.bin", GENERIC_READ, 1, OPEN_EXISTING, 0);
        assert_ne!(file, INVALID_HANDLE_VALUE);
        let mut buffer = [0u8; 100];
        let mut read = 0u32;
        let ok = anaconda_native::with_current(&run, || {
            read_file(
                file,
                buffer.as_mut_ptr(),
                100,
                &mut read,
                std::ptr::null_mut(),
            )
        });
        assert_ne!(ok, 0);
        assert_eq!(read, 100);
        assert_eq!(buffer, [0x5a; 100], "the bytes landed");
        assert_eq!(
            *reads.0.lock().unwrap(),
            [
                Told::Issued(buffer.as_ptr() as u64, 100, 0, 0),
                Told::Returned(READ_ID, false)
            ]
        );
        // SAFETY: the handle opened above.
        unsafe { CloseHandle(file) };
    }

    #[test]
    fn a_failed_read_keeps_its_last_error_and_is_told_ended() {
        use windows_sys::Win32::Foundation::ERROR_INVALID_HANDLE;
        let reads = std::sync::Arc::new(Reads::default());
        let run = run_with(&reads, &std::env::temp_dir());
        let mut buffer = [0u8; 8];
        let mut read = 0u32;
        let ok = anaconda_native::with_current(&run, || {
            read_file(
                INVALID_HANDLE_VALUE,
                buffer.as_mut_ptr(),
                8,
                &mut read,
                std::ptr::null_mut(),
            )
        });
        assert_eq!(ok, 0);
        // SAFETY: reads this thread's last error.
        assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_HANDLE);
        assert_eq!(
            reads.0.lock().unwrap().last(),
            Some(&Told::Returned(READ_ID, false))
        );
    }

    #[test]
    fn a_read_into_a_read_only_page_is_told_refused_and_keeps_its_error() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY,
        };
        let reads = std::sync::Arc::new(Reads::default());
        let root = game_folder("refused", 0x11);
        let run = run_with(&reads, &root.0);
        let file = open(&run, r"G:\data\a.bin", GENERIC_READ, 1, OPEN_EXISTING, 0);
        assert_ne!(file, INVALID_HANDLE_VALUE);
        // SAFETY: a fresh read-only allocation, freed below.
        let buffer = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READONLY,
            )
        }
        .cast::<u8>();
        assert!(!buffer.is_null());
        let mut read = 0u32;
        let ok = anaconda_native::with_current(&run, || {
            read_file(file, buffer, 16, &mut read, std::ptr::null_mut())
        });
        assert_eq!(ok, 0);
        // SAFETY: this thread's last error.
        assert_eq!(unsafe { GetLastError() }, ERROR_NOACCESS);
        assert_eq!(
            reads.0.lock().unwrap()[1..],
            [Told::Returned(READ_ID, false), Told::Refused]
        );
        // SAFETY: the handle and buffer made above.
        unsafe {
            CloseHandle(file);
            VirtualFree(buffer.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn an_overlapped_unbuffered_read_is_told_pending_as_the_call_returned() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        use windows_sys::Win32::System::IO::GetOverlappedResult;
        let reads = std::sync::Arc::new(Reads::default());
        let root = game_folder("overlapped", 0x3c);
        let run = run_with(&reads, &root.0);
        let file = open(
            &run,
            r"G:\data\a.bin",
            GENERIC_READ,
            1,
            OPEN_EXISTING,
            OVERLAPPED_UNBUFFERED,
        );
        assert_ne!(file, INVALID_HANDLE_VALUE);
        assert!(reads.0.lock().unwrap().is_empty(), "an open tells nothing");
        // Page-aligned, as an unbuffered read needs.
        // SAFETY: a fresh allocation, freed below.
        let buffer = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!buffer.is_null());
        // SAFETY: all zero is an overlapped read from offset 0.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        let ok = anaconda_native::with_current(&run, || {
            read_file(
                file,
                buffer,
                (2 * PAGE) as u32,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        });
        // SAFETY: this thread's last error, read at once.
        let pending = ok == 0 && unsafe { GetLastError() } == ERROR_IO_PENDING;
        assert!(ok != 0 || pending, "the read failed");
        let mut read = 0u32;
        // SAFETY: the read issued above; waits for its end.
        assert_ne!(
            unsafe { GetOverlappedResult(file, &overlapped, &mut read, 1) },
            0
        );
        assert_eq!(read as usize, 2 * PAGE);
        // SAFETY: inside the buffer, the read over.
        assert_eq!(unsafe { *buffer.add(PAGE) }, 0x3c);
        assert_eq!(
            *reads.0.lock().unwrap(),
            [
                Told::Issued(
                    buffer as u64,
                    (2 * PAGE) as u64,
                    &overlapped as *const OVERLAPPED as u64,
                    0
                ),
                Told::Returned(READ_ID, pending)
            ]
        );
        // SAFETY: the handle and buffer made above, the read over.
        unsafe {
            CloseHandle(file);
            VirtualFree(buffer.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn served_from_the_file_and_string_sets() {
        assert!(own("api-ms-win-core-file-l1-1-0.dll!CreateFileW").is_some());
        assert!(own("api-ms-win-core-string-l1-1-0.dll!WideCharToMultiByte").is_some());
        assert!(own("api-ms-win-core-file-l1-1-0.dll!ReadFile").is_some());
        assert_eq!(own("other.dll!CreateFileW"), None);
        assert!(own("api-ms-win-core-file-l1-1-0.dll!FindFirstFileW").is_some());
        assert!(own("api-ms-win-crt-filesystem-l1-1-0.dll!_wstat64").is_some());
        assert_eq!(own("api-ms-win-core-file-l1-1-0.dll!_wstat64"), None);
    }
}
