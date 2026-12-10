//! Page protection on section views and the write-fault handler
//! (`anaconda_watch::guard`, docs/shader-draw-form.md §12.4 step 67.11),
//! on Windows with no GPU. One test binary, one handler: the tests share
//! its list of watched spans behind a lock.

#![cfg(windows)]

use anaconda_watch::guard::{install, present, protect, trim, writable_now};
use anaconda_watch::Trim;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, DeleteFileW, ReadFile, WriteFile, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
    FILE_GENERIC_READ, FILE_GENERIC_WRITE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, VirtualLock, FILE_MAP_WRITE,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
};

/// One 64 KiB page, the view grain.
const PAGE: u64 = 0x1_0000;
/// `ERROR_NOACCESS`.
const NO_ACCESS: u32 = 998;

/// The spans the handler answers for, and how many faults it took.
static WATCHED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static FAULTS: AtomicU64 = AtomicU64::new(0);
/// The tests run one at a time: they share the handler's list.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The handler's question: a write in a watched span makes its page
/// writable again and is counted.
fn on_write(address: u64) -> bool {
    let watched = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&(at, _)) = watched
        .iter()
        .find(|&&(at, len)| (at..at + len).contains(&address))
    else {
        return false;
    };
    let page = at + (address - at) / PAGE * PAGE;
    FAULTS.fetch_add(1, Ordering::Relaxed);
    protect(page, PAGE, true).is_ok()
}

/// A page-file section of `pages` pages and two read-write views of it,
/// unmapped and closed on drop.
struct Section {
    handle: HANDLE,
    views: [u64; 2],
}

impl Section {
    fn new(pages: u64) -> Section {
        let len = pages * PAGE;
        // SAFETY: a new page-file section, no name.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null());
        // SAFETY: maps the whole live section.
        let view = || unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, len as usize) }.Value;
        let views = [view() as u64, view() as u64];
        assert!(views.iter().all(|&v| v != 0));
        Section { handle, views }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        for view in self.views {
            // SAFETY: views this value mapped, no longer used.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut c_void,
                })
            };
        }
        // SAFETY: the section's handle, no longer used.
        unsafe { CloseHandle(self.handle) };
    }
}

fn write(at: u64, value: u8) {
    // SAFETY: inside a live view of the test's.
    unsafe { (at as *mut u8).write_volatile(value) };
}

fn read(at: u64) -> u8 {
    // SAFETY: inside a live view of the test's.
    unsafe { (at as *const u8).read_volatile() }
}

#[test]
fn p1_a_section_view_goes_read_only_and_back() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let section = Section::new(2);
    let at = section.views[0];
    protect(at, 2 * PAGE, false).unwrap();
    protect(at, 2 * PAGE, true).unwrap();
    write(at + PAGE, 7);
    assert_eq!(read(section.views[1] + PAGE), 7);
    // One call cannot span two views.
    let (low, high) = (at.min(section.views[1]), at.max(section.views[1]));
    if high == low + 2 * PAGE {
        assert!(protect(low, 4 * PAGE, false).is_err());
    }
}

#[test]
fn p2_and_p3_a_write_to_a_protected_view_faults_once_lands_and_spares_the_other_view() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    install(on_write).unwrap();
    let section = Section::new(2);
    let [first, second] = section.views;
    WATCHED.lock().unwrap().push((first, 2 * PAGE));
    protect(first, 2 * PAGE, false).unwrap();
    let before = FAULTS.load(Ordering::Relaxed);
    // P3: the other view of the same pages stays writable, no fault.
    write(second + 5, 3);
    assert_eq!(FAULTS.load(Ordering::Relaxed), before);
    // P2: the protected view faults once, is restored, and the write lands.
    write(first + PAGE + 9, 4);
    write(first + PAGE + 10, 5);
    assert_eq!(FAULTS.load(Ordering::Relaxed), before + 1);
    assert_eq!((read(second + PAGE + 9), read(second + PAGE + 10)), (4, 5));
    assert_eq!(read(first + 5), 3);
    WATCHED.lock().unwrap().clear();
}

#[test]
fn p4_a_stale_fault_finds_its_page_writable_again() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let section = Section::new(1);
    let at = section.views[0];
    assert!(writable_now(at + 8));
    protect(at, PAGE, false).unwrap();
    assert!(!writable_now(at + 8), "protected: the fault is real");
    // Restored by another thread while the fault waited: made again.
    protect(at, PAGE, true).unwrap();
    assert!(writable_now(at + 8));
    assert!(!writable_now(0), "nothing mapped there");
}

#[test]
fn p5_a_file_read_into_a_protected_page_fails_and_reaches_no_handler() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    install(on_write).unwrap();
    let path: Vec<u16> = std::env::temp_dir()
        .join(format!("anaconda-guard-{}.bin", std::process::id()))
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: a new file of the test's.
    let file = unsafe {
        CreateFileW(
            path.as_ptr(),
            FILE_GENERIC_READ | FILE_GENERIC_WRITE,
            0,
            std::ptr::null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(file, INVALID_HANDLE_VALUE);
    let bytes = [9u8; 16];
    let mut done = 0u32;
    // SAFETY: the test's file and buffer.
    assert_ne!(
        unsafe { WriteFile(file, bytes.as_ptr(), 16, &mut done, std::ptr::null_mut()) },
        0
    );
    let section = Section::new(1);
    let at = section.views[0];
    WATCHED.lock().unwrap().push((at, PAGE));
    protect(at, PAGE, false).unwrap();
    let read_at = |file| {
        let mut done = 0u32;
        // SAFETY: the test's file; the buffer is the test's view.
        unsafe {
            windows_sys::Win32::Storage::FileSystem::SetFilePointer(
                file,
                0,
                std::ptr::null_mut(),
                0,
            );
            ReadFile(file, at as *mut u8, 16, &mut done, std::ptr::null_mut())
        }
    };
    let before = FAULTS.load(Ordering::Relaxed);
    assert_eq!(read_at(file), 0, "refused while protected");
    // SAFETY: this thread's last error.
    assert_eq!(unsafe { GetLastError() }, NO_ACCESS);
    assert_eq!(FAULTS.load(Ordering::Relaxed), before, "no handler call");
    // Pinned: made writable before the call, it lands.
    protect(at, PAGE, true).unwrap();
    assert_ne!(read_at(file), 0);
    assert_eq!(read(section.views[1] + 15), 9);
    WATCHED.lock().unwrap().clear();
    // SAFETY: the test's file, closed then deleted.
    unsafe {
        CloseHandle(file);
        DeleteFileW(path.as_ptr());
    }
}

/// Whether any 4 KiB page of the `len` bytes at `at` is in the working
/// set.
fn any_present(at: u64, len: u64) -> bool {
    present(at, len, &mut Vec::new())
        .expect("the query is answered")
        .iter()
        .any(|&mask| mask != 0)
}

#[test]
fn two_views_of_one_page_trimmed_together_leave_the_working_set_and_keep_their_bytes() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let section = Section::new(2);
    let [first, second] = section.views;
    write(first + PAGE + 3, 0x5e);
    assert!(any_present(first, 2 * PAGE), "written: present");
    for view in [first, second] {
        assert_eq!(trim(view, 2 * PAGE), Trim::Trimmed);
    }
    assert!(!any_present(first, 2 * PAGE), "out after the trim");
    assert!(!any_present(second, 2 * PAGE), "out after the trim");
    // The read brings the page back with its bytes, present again.
    assert_eq!(read(second + PAGE + 3), 0x5e);
    assert!(any_present(second + PAGE, PAGE), "in after a read");
}

#[test]
fn a_locked_page_answers_unlocked_not_trimmed() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let section = Section::new(1);
    let at = section.views[0];
    write(at, 1);
    // SAFETY: one page of the test's own view.
    assert_ne!(unsafe { VirtualLock(at as *const c_void, 4096) }, 0);
    assert_eq!(trim(at, 4096), Trim::Unlocked);
    assert_eq!(trim(at, 4096), Trim::Trimmed, "unlocked once");
}
