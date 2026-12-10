//! What the OS's write watch does with the memory the title's GPU reads,
//! pinned on Windows with no GPU (docs/design.md §2.2; docs/shader-draw-form.md
//! §12.4 step 67.5). The VRAM twins copy in only the pages these calls
//! list, so each fact a twin relies on is checked here: a write is listed,
//! the reset flag clears it, a kernel write (a file read into the memory,
//! buffered and not, and what the watch misses of one still pending when
//! it is reset), a section view refused, and a reserve made without the
//! flag refused.
#![cfg(windows)]

use anaconda_watch::MEM_WRITE_WATCH;
use std::ffi::c_void;
use std::io::{Read, Write};
use std::os::windows::io::AsRawHandle;
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_IO_PENDING, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::ReadFile;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, GetWriteWatch, MapViewOfFile3, ResetWriteWatch, UnmapViewOfFile,
    VirtualAlloc, VirtualFree, MEMORY_MAPPED_VIEW_ADDRESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess};
use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

/// `WRITE_WATCH_FLAG_RESET`: a watch read resets what it lists.
const WRITE_WATCH_FLAG_RESET: u32 = 1;
/// A host page.
const PAGE: usize = 4096;
/// Pages in each test's region.
const PAGES: usize = 16;
/// `FILE_FLAG_NO_BUFFERING`: the read goes from the device to the buffer
/// without the cache, as a title's streaming read may.
const NO_BUFFERING: u32 = 0x2000_0000;
/// `FILE_FLAG_OVERLAPPED`: the read may still run when the call returns.
const OVERLAPPED_FLAG: u32 = 0x4000_0000;
/// How often W7 reads, so some reads are still pending at the reset.
const PENDING_TRIES: usize = 32;

/// `PAGES` committed, read-write pages, write-watched when `watched`;
/// freed on drop.
struct Region {
    base: *mut u8,
}

impl Region {
    fn new(watched: bool) -> Region {
        let flag = if watched { MEM_WRITE_WATCH } else { 0 };
        // SAFETY: a fresh allocation, freed on drop.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | flag,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null(), "VirtualAlloc refused");
        Region { base: base.cast() }
    }

    fn write(&self, page: usize) {
        // SAFETY: inside the region, committed read-write.
        unsafe { self.base.add(page * PAGE).write_volatile(0x5a) };
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the whole region, committed, owned by this test.
        unsafe { std::slice::from_raw_parts_mut(self.base, PAGES * PAGE) }
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: the allocation made in `new`.
        unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
    }
}

/// The written pages of the `PAGES` pages at `base`, by index, read with
/// `flags` into an array of `room` entries; `None` when the call fails.
fn written(base: *const c_void, flags: u32, room: usize) -> Option<Vec<usize>> {
    let mut addresses = vec![std::ptr::null_mut::<c_void>(); room.max(1)];
    let mut count = room;
    let mut granularity = 0u32;
    // SAFETY: the array holds `count` entries; every pointer outlives the
    // call.
    let failed = unsafe {
        GetWriteWatch(
            flags,
            base,
            PAGES * PAGE,
            addresses.as_mut_ptr(),
            &mut count,
            &mut granularity,
        )
    };
    if failed != 0 {
        return None;
    }
    assert_eq!(granularity as usize, PAGE);
    Some(
        addresses[..count]
            .iter()
            .map(|&a| (a as usize - base as usize) / PAGE)
            .collect(),
    )
}

/// Resets the watch of the region at `base`.
fn reset(base: *const c_void) {
    // SAFETY: a watched region of `PAGES` pages.
    assert_eq!(unsafe { ResetWriteWatch(base, PAGES * PAGE) }, 0);
}

#[test]
fn w1_a_write_is_listed() {
    let region = Region::new(true);
    reset(region.base.cast());
    region.write(3);
    region.write(9);
    assert_eq!(written(region.base.cast(), 0, PAGES), Some(vec![3, 9]));
}

#[test]
fn w2_the_reset_flag_clears_what_it_lists() {
    let region = Region::new(true);
    reset(region.base.cast());
    region.write(5);
    let base = region.base.cast();
    assert_eq!(written(base, WRITE_WATCH_FLAG_RESET, PAGES), Some(vec![5]));
    assert_eq!(written(base, 0, PAGES), Some(vec![]), "cleared");
    region.write(5);
    assert_eq!(written(base, 0, PAGES), Some(vec![5]), "listed again");
}

/// A temporary file of `PAGES` pages of `byte`, opened with `flags`.
fn file_of(byte: u8, flags: u32, name: &str) -> (std::fs::File, std::path::PathBuf) {
    use std::os::windows::fs::OpenOptionsExt;
    let path = std::env::temp_dir().join(format!(
        "anaconda-write-watch-{name}-{}",
        std::process::id()
    ));
    std::fs::File::create(&path)
        .and_then(|mut f| f.write_all(&vec![byte; PAGES * PAGE]))
        .unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(&path)
        .unwrap();
    (file, path)
}

/// Reads two pages of a file opened with `flags` into pages 4 and 5 of a
/// watched region: the kernel writes them, not this thread.
fn a_file_read_is_listed(flags: u32, name: &str) {
    let mut region = Region::new(true);
    reset(region.base.cast());
    let (mut file, path) = file_of(0x3c, flags, name);
    file.read_exact(&mut region.bytes()[4 * PAGE..6 * PAGE])
        .unwrap();
    drop(file);
    let _ = std::fs::remove_file(path);
    assert_eq!(region.bytes()[4 * PAGE], 0x3c, "the read landed");
    assert_eq!(
        written(region.base.cast(), 0, PAGES),
        Some(vec![4, 5]),
        "a twin would miss a file read into title memory"
    );
}

#[test]
fn w4_a_buffered_file_read_into_a_watched_page_is_listed() {
    a_file_read_is_listed(0, "buffered");
}

#[test]
fn w4_an_unbuffered_file_read_into_a_watched_page_is_listed() {
    a_file_read_is_listed(NO_BUFFERING, "unbuffered");
}

#[test]
fn w7_a_read_pending_at_a_reset_is_missed_by_the_watch() {
    // An overlapped, unbuffered read the title makes while the copy job
    // runs: a copy that starts after the job's reset may read other bytes,
    // and Windows does not list the read's pages at the next watch read
    // either (seen on the Windows CI runner: the watch listed none). So the
    // watch alone cannot see such a read: the host serves `ReadFile` and
    // the twins' copy job marks each read's pages from its issue until it
    // sees the read end (step 67.5b; `PendingReads`). This pins the OS's
    // miss: it fails if the OS ever lists the pages of a read it missed,
    // which would let that tracking be looked at again.
    let mut pending = 0;
    let mut missed = 0;
    for try_number in 0..PENDING_TRIES {
        let mut region = Region::new(true);
        let byte = 0x40 + try_number as u8;
        let (file, path) = file_of(byte, NO_BUFFERING | OVERLAPPED_FLAG, "pending");
        reset(region.base.cast());
        // SAFETY: a new unnamed manual-reset event, closed below.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null(), "CreateEventW refused");
        // SAFETY: all zero is an overlapped read from offset 0.
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.hEvent = event;
        let into = region.bytes()[4 * PAGE..].as_mut_ptr();
        // SAFETY: two pages of the region, page-aligned as an unbuffered
        // read needs; the region and `overlapped` outlive the wait below.
        let issued = unsafe {
            ReadFile(
                file.as_raw_handle() as _,
                into,
                (2 * PAGE) as u32,
                std::ptr::null_mut(),
                &mut overlapped,
            )
        };
        // SAFETY: this thread's last error, read at once.
        let still = issued == 0 && unsafe { GetLastError() } == ERROR_IO_PENDING;
        assert!(issued != 0 || still, "the read failed");
        pending += usize::from(still);
        // The copy job's reset, then its copy.
        reset(region.base.cast());
        let copied = region.bytes()[4 * PAGE..6 * PAGE].to_vec();
        let mut read = 0u32;
        // SAFETY: the read issued above; waits for its end.
        let done =
            unsafe { GetOverlappedResult(file.as_raw_handle() as _, &overlapped, &mut read, 1) };
        assert!(done != 0, "the read did not end");
        assert_eq!(read as usize, 2 * PAGE);
        let listed = written(region.base.cast(), 0, PAGES).unwrap();
        // SAFETY: the event made above, no longer waited on.
        unsafe { CloseHandle(event) };
        drop(file);
        let _ = std::fs::remove_file(path);
        if copied.iter().all(|&b| b == byte) {
            continue;
        }
        missed += 1;
        assert!(
            listed.is_empty(),
            "the watch now lists {listed:?} of a read that was pending at its \
             reset: the twins' read tracking may be needed no longer"
        );
    }
    eprintln!(
        "w7: {pending} of {PENDING_TRIES} reads were pending at the reset; \
         the copy missed {missed}, and the watch listed none of them"
    );
    assert!(pending > 0, "no read was pending: the test saw nothing");
}

#[test]
fn w5_a_view_of_a_page_file_section_is_not_watched() {
    // SAFETY: a new unnamed section, closed below.
    let section = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (PAGES * PAGE) as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null(), "CreateFileMappingW refused");
    // SAFETY: the section just made, viewed whole, unmapped below.
    let view: MEMORY_MAPPED_VIEW_ADDRESS = unsafe {
        MapViewOfFile3(
            section,
            GetCurrentProcess(),
            std::ptr::null(),
            0,
            PAGES * PAGE,
            0,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    assert!(!view.Value.is_null(), "MapViewOfFile3 refused");
    // SAFETY: inside the view, read-write.
    unsafe { view.Value.cast::<u8>().write_volatile(1) };
    let listed = written(view.Value, 0, PAGES);
    // SAFETY: the view and section made above.
    unsafe {
        UnmapViewOfFile(view);
        CloseHandle(section);
    }
    assert_eq!(listed, None, "a section view is write-watched after all");
}

#[test]
fn w6_a_reserve_made_without_the_flag_is_not_watched() {
    let region = Region::new(false);
    region.write(0);
    assert_eq!(written(region.base.cast(), 0, 1), None);
}
