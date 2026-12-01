//! Memory counters: the bytes Rust code holds on the heap and the resident
//! memory of the whole process, so a run can tell Rust heap growth from
//! memory a driver or C library takes (coding rule 19).
//!
//! [`Counting`] only counts once a binary installs it, in its own `main.rs`:
//!
//! ```text
//! #[global_allocator]
//! static ALLOC: anaconda_measure::memory::Counting = anaconda_measure::memory::Counting;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The system allocator, counting the bytes it hands out and takes back.
pub struct Counting;

/// Bytes held through [`Counting`]. A global on purpose (coding rule 16): an
/// allocator gets no state passed to it, and every thread allocates.
/// Relaxed is enough because it is a statistic, read only for reports.
static RUST_HEAP: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to System with the same layouts; only adds
// counting, which neither allocates nor panics.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            RUST_HEAP.fetch_add(l.size(), Ordering::Relaxed);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            RUST_HEAP.fetch_add(l.size(), Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        RUST_HEAP.fetch_sub(l.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new_size) };
        if !q.is_null() {
            RUST_HEAP.fetch_add(new_size, Ordering::Relaxed);
            RUST_HEAP.fetch_sub(l.size(), Ordering::Relaxed);
        }
        q
    }
}

/// Bytes the Rust heap holds now. Zero in a binary that did not install
/// [`Counting`].
pub fn rust_heap() -> usize {
    RUST_HEAP.load(Ordering::Relaxed)
}

/// Resident memory of this process in bytes, when the system says.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn host_rss() -> Option<u64> {
    vm_rss(&std::fs::read_to_string("/proc/self/status").ok()?)
}

/// The `VmRSS` line of a `/proc/<pid>/status` text, in bytes. Read in kB
/// rather than pages from `statm`, so the page size does not matter.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn vm_rss(status: &str) -> Option<u64> {
    const BYTES_PER_KB: u64 = 1024;
    let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))?;
    let kb = line.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
    kb.checked_mul(BYTES_PER_KB)
}

/// Resident memory (working set) of this process in bytes.
#[cfg(windows)]
pub fn host_rss() -> Option<u64> {
    /// PROCESS_MEMORY_COUNTERS.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    // kernel32 exports K32GetProcessMemoryInfo, so no psapi link is needed.
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        ..Default::default()
    };
    // SAFETY: c is a correctly sized PROCESS_MEMORY_COUNTERS with cb set.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (ok != 0).then_some(c.working_set_size as u64)
}

/// Resident memory is not read on this system.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
pub fn host_rss() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // The unit test binary counts too, so `rust_heap` can be tested here.
    #[global_allocator]
    static ALLOC: Counting = Counting;

    const MIB: usize = 1 << 20;
    /// Large next to whatever other tests allocate at the same time.
    const BLOCK: usize = 32 * MIB;
    /// Room for other tests' allocations while this one measures.
    const NOISE: usize = 16 * MIB;
    /// Other tests allocate and free at the same time, so one clean try out
    /// of a few is enough.
    const TRIES: usize = 5;

    #[test]
    fn rust_heap_counts_allocations_resizes_and_frees() {
        let clean = (0..TRIES).any(|_| {
            let before = rust_heap();
            let mut v = std::hint::black_box(vec![1u8; BLOCK]);
            let grown = rust_heap() >= before + BLOCK;
            v.resize(2 * BLOCK, 0);
            std::hint::black_box(&mut v);
            let resized = rust_heap() >= before + 2 * BLOCK;
            drop(v);
            grown && resized && rust_heap() < before + NOISE
        });
        assert!(clean);
    }

    #[test]
    fn zeroed_allocations_count_too() {
        let clean = (0..TRIES).any(|_| {
            let before = rust_heap();
            // vec![0; n] takes the alloc_zeroed path.
            let v = std::hint::black_box(vec![0u8; BLOCK]);
            let grown = rust_heap() >= before + BLOCK;
            drop(v);
            grown && rust_heap() < before + NOISE
        });
        assert!(clean);
    }

    #[test]
    fn vm_rss_reads_the_status_line() {
        let status = "Name:\tx\nVmPeak:\t  9000 kB\nVmRSS:\t    1234 kB\nThreads:\t1\n";
        assert_eq!(vm_rss(status), Some(1234 * 1024));
        assert_eq!(vm_rss("Name:\tx\n"), None);
        assert_eq!(vm_rss("VmRSS:\t12 pages\n"), None);
        assert_eq!(vm_rss("VmRSS:\tlots kB\n"), None);
    }

    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn host_rss_is_known_and_covers_a_touched_block() {
        assert!(host_rss().expect("resident memory on this system") > 0);
        // Touched pages are resident; untouched ones from calloc may not be.
        // Other tests free memory meanwhile, so one clean try is enough.
        let clean = (0..TRIES).any(|_| {
            let before = host_rss().unwrap();
            let v = std::hint::black_box(vec![1u8; BLOCK]);
            let after = host_rss().unwrap();
            drop(v);
            after + NOISE as u64 >= before + BLOCK as u64
        });
        assert!(clean);
    }
}
