//! Memory counters: the bytes Rust code holds on the heap and the resident
//! memory of the whole process, so a run can tell Rust heap growth from
//! memory a driver or C library takes (coding rule 19). A [`MemoryLine`]
//! adds the bytes each large holder keeps, each a running total kept by its
//! holder, for the periodic `[measure] memory` line
//! (docs/shader-draw-form.md §12.4 step 66).
//!
//! [`Counting`] only counts once a binary installs it, in its own `main.rs`:
//!
//! ```text
//! #[global_allocator]
//! static ALLOC: anaconda_measure::memory::Counting = anaconda_measure::memory::Counting;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Bytes in a KiB and a MiB, for [`size_text`].
pub const BYTES_PER_KIB: u64 = 1 << 10;
/// Bytes in a MiB.
pub const BYTES_PER_MIB: u64 = 1 << 20;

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
    windows_counters().map(|(c, _)| c.working_set_size as u64)
}

/// `PROCESS_MEMORY_COUNTERS_EX2`, whose first fields are
/// `PROCESS_MEMORY_COUNTERS`.
#[cfg(windows)]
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
    private_usage: usize,
    private_working_set_size: usize,
    shared_commit_usage: u64,
}

/// This process's memory counters, and whether they are the whole
/// `PROCESS_MEMORY_COUNTERS_EX2`: a system older than Windows 10 22H2 with
/// the September 2023 update may refuse its size, and is then asked for the
/// first `PROCESS_MEMORY_COUNTERS` fields alone, or may take it and leave the
/// newer fields 0, which a running process's private working set never is.
#[cfg(windows)]
fn windows_counters() -> Option<(Counters, bool)> {
    /// Bytes of `PROCESS_MEMORY_COUNTERS`: up to `private_usage`.
    const BASIC: usize = std::mem::offset_of!(Counters, private_usage);
    // kernel32 exports K32GetProcessMemoryInfo, so no psapi link is needed.
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    [std::mem::size_of::<Counters>(), BASIC]
        .into_iter()
        .find_map(|size| {
            let mut c = Counters {
                cb: size as u32,
                ..Default::default()
            };
            // SAFETY: c is at least `size` bytes, its first `size` bytes the
            // counters structure of that size, with cb set.
            let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
            let whole = size != BASIC && c.private_working_set_size != 0;
            (ok != 0).then_some((c, whole))
        })
}

/// Resident memory split into what is the process's own and what is
/// shared, such as the page-file sections that back the title's memory,
/// and the commit of each: so title memory is told from the host's own
/// (Rust heap, driver, compiler) on the `[measure] memory` line
/// (docs/shader-draw-form.md §12.4 step 66).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentSplit {
    /// Resident bytes only this process maps (`PrivateWorkingSetSize`).
    pub private_resident: u64,
    /// Resident bytes of shared memory: the working set less its private
    /// part.
    pub shared_resident: u64,
    /// Private bytes committed: the commit charge (`PrivateUsage`).
    pub private_commit: u64,
    /// Shared bytes committed (`SharedCommitUsage`).
    pub shared_commit: u64,
}

impl ResidentSplit {
    /// Bytes committed, private and shared together: what the system's
    /// commit limit is charged for this process, the page pool's section
    /// with it, and what `ANACONDA_RAM_MIB` caps (§12.4 step 67.8).
    pub fn commit(&self) -> u64 {
        self.private_commit.saturating_add(self.shared_commit)
    }
}

/// What a check of the host's commit against its cap calls for
/// (`ANACONDA_RAM_MIB`, docs/shader-draw-form.md §12.4 step 67.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapStep {
    /// At or under the cap, or no cap.
    Under,
    /// At or under the cap but within an eighth of it after a shed: the
    /// shed stays the last, so the next overrun ends the run rather than
    /// shedding again, and a commit that hovers at the cap cannot shed
    /// without end.
    Near,
    /// Over it: drop what can be made again.
    Shed,
    /// Still over it at the check after a shed: end the run.
    Stop,
}

/// The step for `commit` bytes against a cap of `cap` bytes (0: none),
/// `shed_last` when the last shed has not yet been followed by a commit
/// an eighth under the cap.
pub fn cap_step(cap: u64, commit: u64, shed_last: bool) -> CapStep {
    if cap == 0 {
        CapStep::Under
    } else if commit <= cap {
        if shed_last && commit > cap - cap / 8 {
            CapStep::Near
        } else {
            CapStep::Under
        }
    } else if shed_last {
        CapStep::Stop
    } else {
        CapStep::Shed
    }
}

/// The `n` holders of `holders` that keep the most bytes, largest first,
/// ties in the order given; counts, and holders behind a lock, left out.
pub fn biggest(holders: &[(&'static str, Holder)], n: usize) -> Vec<(&'static str, u64)> {
    let mut sized: Vec<(&'static str, u64)> = holders
        .iter()
        .filter_map(|&(name, holder)| match holder {
            Holder::Bytes(bytes)
            | Holder::Objects { bytes, .. }
            | Holder::Views { covered: bytes, .. } => Some((name, bytes)),
            Holder::Count(_) | Holder::Busy => None,
        })
        .collect();
    sized.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    sized.truncate(n);
    sized
}

/// Why a run over its RAM cap of `cap` bytes was stopped: its commit from
/// `split`, the Rust heap's `heap` bytes and its `biggest` holders.
pub fn cap_stop_text(
    cap: u64,
    split: ResidentSplit,
    heap: u64,
    biggest: &[(&'static str, u64)],
) -> String {
    let commit = split.commit();
    let holders = biggest
        .iter()
        .map(|(name, bytes)| format!("{name} {}", size_text(*bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "host commit {commit} bytes ({}) is over the cap {cap} bytes ({} MiB, ANACONDA_RAM_MIB) \
         after dropping what can be made again: private commit {}, shared commit {}, \
         Rust heap {}; biggest holders: {holders}",
        size_text(commit),
        cap / BYTES_PER_MIB,
        size_text(split.private_commit),
        size_text(split.shared_commit),
        size_text(heap),
    )
}

/// This process's [`ResidentSplit`], when the system says: Windows 10 22H2
/// with the September 2023 update or later.
#[cfg(windows)]
pub fn host_resident_split() -> Option<ResidentSplit> {
    let (c, whole) = windows_counters()?;
    whole.then(|| ResidentSplit {
        private_resident: c.private_working_set_size as u64,
        shared_resident: (c
            .working_set_size
            .saturating_sub(c.private_working_set_size)) as u64,
        private_commit: c.private_usage as u64,
        shared_commit: c.shared_commit_usage,
    })
}

/// Not read off Windows.
#[cfg(not(windows))]
pub fn host_resident_split() -> Option<ResidentSplit> {
    None
}

/// Resident memory is not read on this system.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
pub fn host_rss() -> Option<u64> {
    None
}

/// A count of live blocks and their bytes, kept with no lock where they are
/// made and let go, for a [`Holder::Objects`] on the memory line.
#[derive(Debug, Default)]
pub struct LiveBytes {
    count: AtomicU64,
    bytes: AtomicU64,
}

impl LiveBytes {
    /// None live.
    pub const fn new() -> LiveBytes {
        LiveBytes {
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    /// One block of `bytes` made.
    pub fn add(&self, bytes: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// One block of `bytes` let go, which [`add`](Self::add) counted.
    pub fn remove(&self, bytes: u64) {
        let count = self.count.fetch_sub(1, Ordering::Relaxed);
        let before = self.bytes.fetch_sub(bytes, Ordering::Relaxed);
        debug_assert!(count >= 1 && before >= bytes, "a block let go twice");
    }

    /// The blocks live now and their bytes.
    pub fn holder(&self) -> Holder {
        Holder::Objects {
            count: self.count.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
        }
    }
}

/// Views of pages kept with no lock where they are mapped and unmapped,
/// for a [`Holder::Views`] on the memory line: the views and their bytes,
/// and the bytes of the distinct pages they cover, which the mapper counts
/// (a page once however many views alias it).
#[derive(Debug, Default)]
pub struct PageViews {
    views: LiveBytes,
    covered: AtomicU64,
}

impl PageViews {
    /// None mapped.
    pub const fn new() -> PageViews {
        PageViews {
            views: LiveBytes::new(),
            covered: AtomicU64::new(0),
        }
    }

    /// One view of `bytes` mapped, which first covered `newly` bytes of
    /// pages no other view did.
    pub fn add(&self, bytes: u64, newly: u64) {
        self.views.add(bytes);
        self.covered.fetch_add(newly, Ordering::Relaxed);
    }

    /// One view of `bytes` unmapped, which [`add`](Self::add) counted,
    /// leaving `dropped` bytes of pages no view covers now.
    pub fn remove(&self, bytes: u64, dropped: u64) {
        self.views.remove(bytes);
        let before = self.covered.fetch_sub(dropped, Ordering::Relaxed);
        debug_assert!(before >= dropped, "a page let go twice");
    }

    /// The views mapped now, the pages they cover and the bytes they map.
    pub fn holder(&self) -> Holder {
        Holder::Views {
            count: self.views.count.load(Ordering::Relaxed),
            covered: self.covered.load(Ordering::Relaxed),
            mapped: self.views.bytes.load(Ordering::Relaxed),
        }
    }
}

/// Views the host mapped of the title's physical-page sections into its
/// ranges (`XMemMapPhysicalPages`, and the queue's page mappings of step
/// 60b, which map one pool page at many addresses). A global, as the
/// title's calls carry no host state (coding rule 16), as the section
/// counts do.
pub static TITLE_PAGE_VIEWS: PageViews = PageViews::new();

/// Heaps the host GPU opened over title commits
/// (`OpenExistingHeapFromAddress`), global for the same reason.
pub static TITLE_HEAPS_OPENED: LiveBytes = LiveBytes::new();

/// `bytes` in KiB below 1 MiB and in MiB to a tenth above, so a small heap
/// and small growth still show.
pub fn size_text(bytes: u64) -> String {
    if bytes < BYTES_PER_MIB {
        format!("{} KiB", bytes / BYTES_PER_KIB)
    } else {
        format!("{:.1} MiB", bytes as f64 / BYTES_PER_MIB as f64)
    }
}

/// What one large holder of host memory keeps, for a [`MemoryLine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    /// Its bytes.
    Bytes(u64),
    /// Objects kept: how many, and their bytes.
    Objects { count: u64, bytes: u64 },
    /// Views of pages: how many, the bytes of the distinct pages they
    /// cover (an aliased page once) and the bytes they map (an aliased
    /// page once per view).
    Views {
        count: u64,
        covered: u64,
        mapped: u64,
    },
    /// A count of events, such as texts dropped for a bound.
    Count(u64),
    /// Behind a lock another thread held: the line never waits for one.
    Busy,
}

/// One `[measure] memory` line (docs/shader-draw-form.md §12.4 step 66):
/// resident memory, the Rust heap and the bytes each named holder keeps,
/// each figure a running total kept where the holder adds or removes, so
/// the line walks no map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryLine {
    /// The frame it was taken at; `None` for the line at the end of a run.
    pub frame: Option<u64>,
    /// Resident memory of the process, when the system says.
    pub resident: Option<u64>,
    /// Bytes the Rust heap holds ([`rust_heap`]).
    pub heap: u64,
    /// Each large holder by name.
    pub holders: Vec<(&'static str, Holder)>,
}

impl fmt::Display for MemoryLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[measure] memory: ")?;
        match self.frame {
            Some(frame) => write!(f, "frame {frame}")?,
            None => write!(f, "end")?,
        }
        let resident = self.resident.map_or("?".to_string(), size_text);
        write!(
            f,
            ", host {resident} resident, Rust heap {}",
            size_text(self.heap)
        )?;
        for (name, holder) in &self.holders {
            match holder {
                Holder::Bytes(bytes) => write!(f, ", {name} {}", size_text(*bytes))?,
                Holder::Objects { count, bytes } => {
                    write!(f, ", {name} {count} kept in {}", size_text(*bytes))?
                }
                Holder::Views {
                    count,
                    covered,
                    mapped,
                } => write!(
                    f,
                    ", {name} {count} over {} of pool pages ({} mapped)",
                    size_text(*covered),
                    size_text(*mapped)
                )?,
                Holder::Count(count) => write!(f, ", {name} {count}")?,
                Holder::Busy => write!(f, ", {name} busy")?,
            }
        }
        Ok(())
    }
}

/// One memory segment group of an adapter: what the OS lets the process
/// use of it, and what the process uses now (`DXGI_QUERY_VIDEO_MEMORY_INFO`,
/// design §2.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Segment {
    /// Bytes the OS lets the process use before it demotes memory.
    pub budget: u64,
    /// Bytes the process uses now.
    pub usage: u64,
}

/// An adapter's memory as the OS reports it: `local` is card memory (VRAM,
/// all of a UMA adapter's), `non_local` system memory the card reaches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoMemory {
    /// Card memory.
    pub local: Segment,
    /// System memory the card reaches.
    pub non_local: Segment,
}

impl fmt::Display for VideoMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let VideoMemory { local, non_local } = self;
        write!(
            f,
            "local budget {}, usage {}; non-local budget {}, usage {}",
            size_text(local.budget),
            size_text(local.usage),
            size_text(non_local.budget),
            size_text(non_local.usage)
        )
    }
}

/// Whether frame `frame` gets a memory line when one is taken every
/// `every` frames; never when `every` is 0.
pub fn due(frame: u64, every: u64) -> bool {
    every != 0 && frame % every == 0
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
    fn sizes_show_below_a_mib() {
        assert_eq!(size_text(0), "0 KiB");
        assert_eq!(size_text(BYTES_PER_MIB - 1), "1023 KiB");
        assert_eq!(size_text(BYTES_PER_MIB), "1.0 MiB");
        assert_eq!(size_text(BYTES_PER_MIB * 3 / 2), "1.5 MiB");
    }

    #[test]
    fn a_memory_line_names_its_frame_and_holders() {
        let line = MemoryLine {
            frame: Some(1200),
            resident: Some(3 * BYTES_PER_MIB),
            heap: 2 * BYTES_PER_MIB,
            holders: vec![
                ("committed resources", Holder::Bytes(BYTES_PER_MIB / 2)),
                (
                    "pipeline state",
                    Holder::Objects {
                        count: 3,
                        bytes: 3 * BYTES_PER_KIB,
                    },
                ),
                ("draw texts dropped", Holder::Count(7)),
                ("host text aside", Holder::Busy),
            ],
        };
        assert_eq!(
            line.to_string(),
            "[measure] memory: frame 1200, host 3.0 MiB resident, Rust heap 2.0 MiB, \
             committed resources 512 KiB, pipeline state 3 kept in 3 KiB, draw texts dropped 7, \
             host text aside busy"
        );
    }

    #[test]
    fn the_end_line_has_no_frame_and_may_have_no_holders() {
        let line = MemoryLine {
            heap: BYTES_PER_KIB,
            ..MemoryLine::default()
        };
        assert_eq!(
            line.to_string(),
            "[measure] memory: end, host ? resident, Rust heap 1 KiB"
        );
    }

    #[test]
    fn video_memory_names_both_segment_groups() {
        let video = VideoMemory {
            local: Segment {
                budget: 3 * BYTES_PER_MIB,
                usage: BYTES_PER_MIB / 2,
            },
            non_local: Segment {
                budget: 2 * BYTES_PER_MIB,
                usage: 0,
            },
        };
        assert_eq!(
            video.to_string(),
            "local budget 3.0 MiB, usage 512 KiB; non-local budget 2.0 MiB, usage 0 KiB"
        );
    }

    #[test]
    fn a_line_is_due_every_n_frames_and_never_at_zero() {
        assert!(!due(600, 0));
        assert!(!due(0, 0));
        assert!(due(1, 1) && due(2, 1));
        assert!(due(600, 600) && due(1200, 600));
        assert!(!due(599, 600) && !due(601, 600));
        assert!(due(0, 600));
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

    #[test]
    fn the_cap_sheds_once_over_then_stops_and_never_acts_at_zero() {
        const CAP: u64 = 100;
        assert_eq!(cap_step(0, u64::MAX, true), CapStep::Under);
        assert_eq!(cap_step(CAP, CAP, false), CapStep::Under);
        assert_eq!(cap_step(CAP, CAP + 1, false), CapStep::Shed);
        assert_eq!(cap_step(CAP, CAP + 1, true), CapStep::Stop);
        // After a shed, the cap re-arms only an eighth under it.
        assert_eq!(cap_step(CAP, CAP, true), CapStep::Near);
        assert_eq!(cap_step(CAP, CAP - CAP / 8 + 1, true), CapStep::Near);
        assert_eq!(cap_step(CAP, CAP - CAP / 8, true), CapStep::Under);
        let split = ResidentSplit {
            private_commit: u64::MAX,
            shared_commit: 1,
            ..ResidentSplit::default()
        };
        assert_eq!(split.commit(), u64::MAX, "saturated");
    }

    #[test]
    fn the_biggest_holders_come_largest_first_with_counts_left_out() {
        let holders = [
            ("a", Holder::Bytes(5)),
            ("b", Holder::Count(1000)),
            ("c", Holder::Objects { count: 2, bytes: 9 }),
            ("d", Holder::Busy),
            ("e", Holder::Bytes(5)),
            ("f", Holder::Bytes(1)),
        ];
        assert_eq!(biggest(&holders, 3), [("c", 9), ("a", 5), ("e", 5)]);
        assert!(biggest(&holders, 0).is_empty());
    }

    #[test]
    fn the_stop_text_names_the_cap_the_bytes_and_the_holders() {
        let split = ResidentSplit {
            private_commit: 3 * BYTES_PER_MIB,
            shared_commit: BYTES_PER_MIB,
            ..ResidentSplit::default()
        };
        let text = cap_stop_text(
            2 * BYTES_PER_MIB,
            split,
            BYTES_PER_MIB / 2,
            &[("draw text", BYTES_PER_MIB)],
        );
        assert_eq!(
            text,
            "host commit 4194304 bytes (4.0 MiB) is over the cap 2097152 bytes (2 MiB, \
             ANACONDA_RAM_MIB) after dropping what can be made again: private commit 3.0 MiB, \
             shared commit 1.0 MiB, Rust heap 512 KiB; biggest holders: draw text 1.0 MiB"
        );
    }

    #[test]
    fn live_bytes_count_blocks() {
        let live = LiveBytes::new();
        live.add(4096);
        live.add(8192);
        live.remove(4096);
        assert_eq!(
            live.holder(),
            Holder::Objects {
                count: 1,
                bytes: 8192
            }
        );
        live.remove(8192);
        assert_eq!(live.holder(), Holder::Objects { count: 0, bytes: 0 });
    }

    #[test]
    fn page_views_count_covered_pages_once() {
        let views = PageViews::new();
        // Two views of one page, then one of two pages sharing one of them.
        views.add(4096, 4096);
        views.add(4096, 0);
        views.add(8192, 4096);
        let held = views.holder();
        assert_eq!(
            held,
            Holder::Views {
                count: 3,
                covered: 8192,
                mapped: 16384
            }
        );
        let line = MemoryLine {
            holders: vec![("v", held)],
            ..MemoryLine::default()
        };
        assert!(
            line.to_string()
                .ends_with(", v 3 over 8 KiB of pool pages (16 KiB mapped)"),
            "{line}"
        );
        assert_eq!(biggest(&[("v", held)], 1), [("v", 8192)]);
        views.remove(4096, 0);
        views.remove(4096, 0);
        views.remove(8192, 8192);
        assert_eq!(
            views.holder(),
            Holder::Views {
                count: 0,
                covered: 0,
                mapped: 0
            }
        );
    }

    /// The split, where the system gives it, lies inside the working set.
    #[cfg(windows)]
    #[test]
    fn the_resident_split_lies_inside_the_working_set() {
        let Some(split) = host_resident_split() else {
            return;
        };
        let resident = host_rss().unwrap();
        // Read apart, so other tests' allocations meanwhile are allowed for.
        const NOISE: u64 = 64 << 20;
        assert!(split.private_resident <= resident + NOISE, "{split:?}");
        assert!(
            split.private_resident > 0 && split.private_commit > 0,
            "{split:?}"
        );
    }
}
