//! The OS's write watching on Windows: `GetWriteWatch` over memory
//! allocated with `MEM_WRITE_WATCH`.

use crate::{DirtyPages, WatchError, PAGE_SIZE};
use std::ffi::c_void;
use std::io;
use std::ops::Range;
use windows_sys::Win32::System::Memory::GetWriteWatch;
use windows_sys::Win32::System::SystemServices::WRITE_WATCH_FLAG_RESET;

const _: () =
    assert!(crate::MEM_WRITE_WATCH == windows_sys::Win32::System::SystemServices::MEM_WRITE_WATCH);

/// Whether the OS watches writes to the `len` bytes at `start`: whole pages
/// of one reserve made with `MEM_WRITE_WATCH`. A query only: it lists
/// nothing and resets nothing.
pub fn watched(start: u64, len: u64) -> bool {
    let mut one = [0usize; 1];
    let mut count = one.len();
    let mut granularity = 0u32;
    // SAFETY: `one` has room for `count` entries; the OS refuses memory it
    // does not watch and touches none of it.
    let failed = unsafe {
        GetWriteWatch(
            0,
            start as usize as *const c_void,
            len as usize,
            one.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    };
    failed == 0
}

/// Most pages one `GetWriteWatch` call covers (64 MiB), so the address
/// buffer stays small however large the watched range is.
const PAGES_PER_QUERY: u64 = 16 * 1024;

/// One range of memory the OS watches for writes, and its [`DirtyPages`].
#[derive(Debug)]
pub struct WriteWatch {
    dirty: DirtyPages,
    /// Room for one query's page addresses: one entry for every page it
    /// covers.
    addresses: Vec<usize>,
}

impl WriteWatch {
    /// Watches the `len` bytes at `start`, which must be whole pages of one
    /// allocation made with `MEM_WRITE_WATCH`, with every page dirty.
    pub fn new(start: u64, len: u64) -> Result<Self, WatchError> {
        let dirty = DirtyPages::new(start, len)?;
        let entries = (len / PAGE_SIZE).min(PAGES_PER_QUERY);
        Ok(Self {
            dirty,
            addresses: vec![0; entries as usize],
        })
    }

    /// Marks every page `range` touches dirty, clipped to the watched
    /// range, for the next [`WriteWatch::take`]: writes the OS does not
    /// list, such as a file read pending at a reset.
    pub fn mark(&mut self, range: Range<u64>) {
        self.dirty.mark_range(range);
    }

    /// Collects the pages written since the last call, clears the OS's
    /// record of them, and takes them with any still dirty, as
    /// [`DirtyPages::take`] does. When the OS refuses a query, the pages
    /// collected by the queries before it stay dirty for the next call.
    pub fn take(&mut self) -> Result<Vec<Range<u64>>, WatchError> {
        let Range { mut start, end } = self.dirty.range.clone();
        while start < end {
            let len = (end - start).min(PAGES_PER_QUERY * PAGE_SIZE);
            // Room for every page of the query: the OS does not say what
            // its reset does to written pages that do not fit.
            let mut count = (len / PAGE_SIZE) as usize;
            let mut granularity = 0u32;
            // The reset is part of the read, so a write made between the two
            // cannot be lost, as it could with a separate `ResetWriteWatch`.
            // SAFETY: `addresses` has room for `count` entries, each the size
            // of a pointer; the OS checks that the range is watched memory.
            let failed = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    start as usize as *const c_void,
                    len as usize,
                    self.addresses.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            };
            if failed != 0 {
                return Err(WatchError::Os {
                    what: "GetWriteWatch",
                    source: io::Error::last_os_error(),
                });
            }
            if u64::from(granularity) != PAGE_SIZE {
                return Err(WatchError::Granularity {
                    bytes: granularity.into(),
                });
            }
            for &address in &self.addresses[..count] {
                self.dirty.mark(address as u64)?;
            }
            start += len;
        }
        Ok(self.dirty.take())
    }
}

/// `STATUS_PENDING`: an `OVERLAPPED`'s `Internal` while its read is in
/// flight.
const STATUS_PENDING: u64 = 0x103;

/// Copies this process's memory at `at` into `bytes`, or gives `false` when
/// not all of it is readable. Through `ReadProcessMemory`, so memory freed
/// meanwhile cannot fault the host.
pub fn read_memory(at: u64, bytes: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut read = 0usize;
    // SAFETY: a copy into `bytes`, of its length; the OS checks that the
    // source is readable and fails the call when it is not.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as usize as *const c_void,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut read,
        )
    };
    ok != 0 && read == bytes.len()
}

/// Whether the overlapped read whose `OVERLAPPED` is at `overlapped` in
/// this process has ended: its `Internal` field no longer reads
/// `STATUS_PENDING`, as the SDK's `HasOverlappedIoCompleted` tests. The OS
/// sets the field after the bytes are in the buffer. `None` when the memory
/// cannot be read, which the caller takes as ended and counts: the title
/// lets go of an `OVERLAPPED` only once its read is over, and may free it.
pub fn overlapped_done(overlapped: u64) -> Option<bool> {
    let mut internal = [0; std::mem::size_of::<u64>()];
    read_memory(overlapped, &mut internal).then(|| u64::from_ne_bytes(internal) != STATUS_PENDING)
}

/// Fills each of `pages` from the working set of this process, one call
/// for them all; `false` when the OS refuses the query, the records then
/// unread. Touches none of the pages.
pub fn query_working_set(pages: &mut [crate::WorkingSetPage]) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Ok(bytes) = u32::try_from(std::mem::size_of_val(pages)) else {
        return false;
    };
    // SAFETY: `pages` is an array of the records the call fills, of `bytes`.
    unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), pages.as_mut_ptr().cast(), bytes) != 0 }
}

#[cfg(test)]
// The ranges taken are compared as a list of ranges, which one range is.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use crate::REGION_SIZE;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::SystemServices::MEM_WRITE_WATCH;

    /// Read-write memory, freed when dropped.
    struct Memory {
        start: *mut u8,
    }

    impl Memory {
        fn new(len: u64, watched: bool) -> Self {
            let kind = MEM_RESERVE | MEM_COMMIT | if watched { MEM_WRITE_WATCH } else { 0 };
            // SAFETY: a new allocation, which replaces nothing.
            let start =
                unsafe { VirtualAlloc(std::ptr::null(), len as usize, kind, PAGE_READWRITE) };
            assert!(!start.is_null(), "{}", io::Error::last_os_error());
            Self {
                start: start.cast(),
            }
        }

        fn address(&self) -> u64 {
            self.start as u64
        }

        fn write(&self, offset: u64) {
            // SAFETY: the tests write only inside the allocation.
            unsafe { self.start.add(offset as usize).write_volatile(1) };
        }
    }

    impl Drop for Memory {
        fn drop(&mut self) {
            // SAFETY: the allocation is no longer used.
            unsafe { VirtualFree(self.start.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn written_pages_come_back_once() {
        let len = 2 * REGION_SIZE;
        let memory = Memory::new(len, true);
        let start = memory.address();
        let mut watch = WriteWatch::new(start, len).unwrap();
        assert_eq!(watch.take().unwrap(), [start..start + len]);
        assert_eq!(watch.take().unwrap(), []);
        for offset in [5 * PAGE_SIZE + 0x10, 6 * PAGE_SIZE, REGION_SIZE + 0x7ff] {
            memory.write(offset);
        }
        assert_eq!(
            watch.take().unwrap(),
            [
                start + 5 * PAGE_SIZE..start + 7 * PAGE_SIZE,
                start + REGION_SIZE..start + REGION_SIZE + PAGE_SIZE,
            ]
        );
        assert_eq!(watch.take().unwrap(), []);
    }

    #[test]
    fn every_page_of_a_full_query_comes_back_joined_to_the_next() {
        // Every page of the first query, so its address buffer is full, and
        // the first page of the second.
        let boundary = PAGES_PER_QUERY * PAGE_SIZE;
        let len = boundary + 2 * PAGE_SIZE;
        let memory = Memory::new(len, true);
        let start = memory.address();
        let mut watch = WriteWatch::new(start, len).unwrap();
        watch.take().unwrap();
        for offset in (0..=boundary).step_by(PAGE_SIZE as usize) {
            memory.write(offset);
        }
        assert_eq!(watch.take().unwrap(), [start..start + boundary + PAGE_SIZE]);
        assert_eq!(watch.take().unwrap(), []);
    }

    #[test]
    fn only_memory_allocated_for_watching_is_watched() {
        let memory = Memory::new(REGION_SIZE, true);
        let start = memory.address();
        let mut watch = WriteWatch::new(start, REGION_SIZE).unwrap();
        watch.take().unwrap();
        memory.write(0);
        assert!(watched(start, REGION_SIZE));
        assert_eq!(
            watch.take().unwrap(),
            [start..start + PAGE_SIZE],
            "a query resets nothing"
        );
        let unwatched = Memory::new(REGION_SIZE, false);
        assert!(!watched(unwatched.address(), REGION_SIZE));
    }

    #[test]
    fn memory_not_allocated_for_watching_is_an_error() {
        let memory = Memory::new(REGION_SIZE, false);
        let mut watch = WriteWatch::new(memory.address(), REGION_SIZE).unwrap();
        assert!(matches!(
            watch.take(),
            Err(WatchError::Os {
                what: "GetWriteWatch",
                ..
            })
        ));
    }

    #[test]
    fn a_marked_range_is_taken_with_no_write_made() {
        let memory = Memory::new(REGION_SIZE, true);
        let start = memory.address();
        let mut watch = WriteWatch::new(start, REGION_SIZE).unwrap();
        watch.take().unwrap();
        watch.mark(start + PAGE_SIZE + 1..start + 3 * PAGE_SIZE);
        assert_eq!(
            watch.take().unwrap(),
            [start + PAGE_SIZE..start + 3 * PAGE_SIZE]
        );
        assert_eq!(watch.take().unwrap(), []);
    }

    #[test]
    fn an_overlapped_reads_ended_unless_its_internal_is_pending_or_unreadable() {
        // `Internal`, the first field of an `OVERLAPPED`, in memory of its
        // own, so it can be freed below.
        let memory = Memory::new(PAGE_SIZE, false);
        let at = memory.address();
        assert_eq!(overlapped_done(at), Some(true), "zeroed");
        // SAFETY: inside the allocation, 8-byte aligned.
        unsafe { (at as *mut u64).write(STATUS_PENDING) };
        assert_eq!(overlapped_done(at), Some(false), "pending");
        // SAFETY: as above.
        unsafe { (at as *mut u64).write(0) };
        assert_eq!(overlapped_done(at), Some(true), "ended");
        // SAFETY: as above.
        unsafe { (at as *mut u64).write(STATUS_PENDING) };
        drop(memory);
        assert_eq!(overlapped_done(at), None, "freed");
    }

    #[test]
    fn a_written_page_is_in_the_working_set_and_an_unwritten_one_is_not() {
        let memory = Memory::new(REGION_SIZE, false);
        let start = memory.address();
        memory.write(0);
        let mut pages = [
            crate::WorkingSetPage::at(start),
            crate::WorkingSetPage::at(start + REGION_SIZE - PAGE_SIZE),
        ];
        assert!(query_working_set(&mut pages));
        assert!(pages[0].present());
        assert!(!pages[1].present());
    }
}
