//! The pool touch census (docs/shader-draw-form.md §12.4 step 67.9;
//! docs/design.md §2.1, §2.5), behind `ANACONDA_POOL_TOUCH_CENSUS`: at each
//! memory line, which pool pages the CPU touched since the last one and
//! through which kind of view, whether a trimmed page under an opened heap
//! leaves the working set, and how much of the process's private commit is
//! the title's own.
//!
//! The table is copied without waiting and let go before any OS call, so
//! the line never waits on a title thread and nothing runs under the
//! table's lock. Each view is asked which of its 4 KiB pages the working
//! set holds, trimmed with `VirtualUnlock` (on memory not locked it takes
//! the pages out of the working set and keeps their contents, answering
//! `ERROR_NOT_LOCKED`), and asked again. A view unmapped meanwhile reads as
//! not present, and a trim of an address that holds something else by then
//! only trims it. No GPU call is made, no protection changed and no handler
//! installed.

use super::{Physical, PAGE, PHYSICAL};
use anaconda_measure::memory::size_text;
use anaconda_memory::touch::{Alias, Census, Rollup, ViewSample, COLD_AFTER, POOL_PAGE_BYTES};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, TryLockError};
use std::time::Instant;

/// The switch that turns the census on.
const CENSUS_SWITCH: &str = "ANACONDA_POOL_TOUCH_CENSUS";

const _: () = assert!(PAGE == POOL_PAGE_BYTES);

/// Whether [`CENSUS_SWITCH`] is set, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        anaconda_switch::Switches::from_env().is_ok_and(|switches| switches.flag(CENSUS_SWITCH))
    })
}

/// Pages the host wrote with no view (`write_pages`) since the last line,
/// counted only while the census is on.
static HOST_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Counts `pages` pages the host wrote with no view.
pub(super) fn host_wrote(pages: u64) {
    HOST_WRITTEN.fetch_add(pages, Ordering::Relaxed);
}

/// The census's memory between lines.
// shortcut: one census for the process, as the table it samples is one;
// move both into the run's context together.
static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// One view as the table has it when the census copies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    at: u64,
    len: u64,
    page: u64,
    alias: Alias,
}

/// The kind of view at `at`, in a range of `protection`: inside a range
/// the device registered, the pool; else GPU-visible, a GPU range; else a
/// CPU slot.
fn alias_of(p: &Physical, at: u64, protection: u32) -> Alias {
    let in_pool = p
        .pools
        .iter()
        .any(|&(start, pages)| start <= at && at - start < pages.saturating_mul(PAGE));
    if in_pool {
        Alias::Pool
    } else if super::super::xmem::gpu_visible(protection) {
        Alias::Gpu
    } else {
        Alias::Twin
    }
}

/// Every view in `p`, with its kind.
fn views_in(p: &Physical) -> Vec<Seen> {
    p.ranges
        .iter()
        .flat_map(|r| {
            r.views.iter().map(|(&at, v)| Seen {
                at,
                len: v.len,
                page: v.page,
                alias: alias_of(p, at, r.protection),
            })
        })
        .collect()
}

/// What one census found, for its line.
struct Found {
    rollup: Rollup,
    views: usize,
    /// Views whose query or trim the OS refused.
    refused: usize,
    host_written: u64,
    millis: u128,
}

/// Samples, trims and samples again each of `views`, and rolls the samples
/// up in `census`.
fn sample(census: &mut Census, views: &[Seen]) -> (Rollup, usize) {
    let mut refused = 0;
    let mut buffer = Vec::new();
    let samples: Vec<ViewSample> = views
        .iter()
        .map(|v| {
            let before = os::present(v.at, v.len, &mut buffer);
            let trimmed = os::trim(v.at, v.len);
            let after = os::present(v.at, v.len, &mut buffer);
            refused += usize::from(before.is_none() || after.is_none() || !trimmed);
            let pages = (v.len / PAGE) as usize;
            ViewSample {
                alias: v.alias,
                at: v.at,
                page: v.page,
                before: before.unwrap_or_else(|| vec![0; pages]),
                after: after.unwrap_or_else(|| vec![0; pages]),
            }
        })
        .collect();
    (census.sample(&samples), refused)
}

/// Runs one census, or `None` while another thread holds the table or the
/// census.
fn census() -> Option<Found> {
    let start = Instant::now();
    let views = anaconda_memory::if_free(&PHYSICAL, views_in)?;
    let mut held = match CENSUS.try_lock() {
        Ok(held) => held,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => return None,
    };
    let census = held.get_or_insert_with(Census::default);
    let (rollup, refused) = sample(census, &views);
    Some(Found {
        rollup,
        views: views.len(),
        refused,
        host_written: HOST_WRITTEN.swap(0, Ordering::Relaxed) * PAGE,
        millis: start.elapsed().as_millis(),
    })
}

/// The `[measure] pool touch` line for the memory line, with the
/// process's private commit from `private_commit` when the system reports
/// it; `None`, asking nothing, while the census is off.
pub fn pool_touch_line(private_commit: impl FnOnce() -> Option<u64>) -> Option<String> {
    on().then(|| {
        let found = census();
        let title = super::super::xmem::title_commit();
        line(found, title, private_commit())
    })
}

/// Bytes by kind of view, in [`Alias::ALL`] order.
fn by_kind(bytes: [u64; 3]) -> String {
    let names = ["pool range", "CPU slots", "GPU ranges"];
    let parts: Vec<String> = names
        .iter()
        .zip(bytes)
        .map(|(name, b)| format!("{name} {}", size_text(b)))
        .collect();
    parts.join(", ")
}

/// The line's text, from a census (`None`: busy), the title's private
/// commit and its allocations (`None`: busy) and the process's.
fn line(found: Option<Found>, title: Option<(u64, u64)>, private: Option<u64>) -> String {
    let mut out = String::from("[measure] pool touch: ");
    match found {
        None => out.push_str("busy"),
        Some(f) => {
            let r = f.rollup;
            let cold: Vec<String> = r.cold.iter().map(|&b| size_text(b)).collect();
            let after: Vec<String> = COLD_AFTER.iter().map(u32::to_string).collect();
            out.push_str(&format!(
                "sample {} of {} views in {} ms ({} refused), live {}, touched {} ({}), host wrote {}, present after trim: {}, cold for {} lines {}",
                r.sample,
                f.views,
                f.millis,
                f.refused,
                size_text(r.live),
                size_text(r.touched),
                by_kind(r.touched_by),
                size_text(f.host_written),
                by_kind(r.kept_by),
                after.join("/"),
                cold.join("/"),
            ));
        }
    }
    match title {
        None => out.push_str("; title private commit busy"),
        Some((bytes, count)) => {
            out.push_str(&format!(
                "; title private commit {} in {count} allocations",
                size_text(bytes)
            ));
            if let Some(private) = private {
                out.push_str(&format!(
                    ", the rest of private commit {}",
                    size_text(private.saturating_sub(bytes))
                ));
            }
        }
    }
    out
}

#[cfg(windows)]
mod os {
    use anaconda_memory::touch::{FRAME_BYTES, POOL_PAGE_BYTES};
    use anaconda_watch::{query_working_set, WorkingSetPage};
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_NOT_LOCKED};
    use windows_sys::Win32::System::Memory::VirtualUnlock;

    /// The most records one working-set query asks about.
    const QUERY_PAGES: usize = 4096;
    /// 4 KiB pages in a pool page.
    const FRAMES: u64 = POOL_PAGE_BYTES / FRAME_BYTES;

    /// One mask of present 4 KiB pages per 64 KiB page of the `len` bytes
    /// at `at`, in batches through `buffer`; `None` when a query was
    /// refused.
    pub(super) fn present(at: u64, len: u64, buffer: &mut Vec<WorkingSetPage>) -> Option<Vec<u16>> {
        let frames = len / FRAME_BYTES;
        let mut masks = vec![0u16; (len / POOL_PAGE_BYTES) as usize];
        let mut first = 0;
        while first < frames {
            let n = (frames - first).min(QUERY_PAGES as u64);
            buffer.clear();
            buffer.extend((first..first + n).map(|f| WorkingSetPage::at(at + f * FRAME_BYTES)));
            if !query_working_set(buffer) {
                return None;
            }
            for (f, page) in (first..).zip(buffer.iter()) {
                if page.present() {
                    masks[(f / FRAMES) as usize] |= 1 << (f % FRAMES);
                }
            }
            first += n;
        }
        Some(masks)
    }

    /// Takes the `len` bytes at `at` out of the working set, contents kept;
    /// whether the OS did (it answers `ERROR_NOT_LOCKED` when it did).
    pub(super) fn trim(at: u64, len: u64) -> bool {
        // SAFETY: an address range only; nothing is read or written, and an
        // address no longer mapped is refused.
        let unlocked = unsafe { VirtualUnlock(at as *const c_void, len as usize) };
        // SAFETY: reads this thread's last error.
        unlocked != 0 || unsafe { GetLastError() } == ERROR_NOT_LOCKED
    }
}

#[cfg(not(windows))]
mod os {
    /// Titles run only on Windows: no page is present.
    pub(super) fn present(_: u64, len: u64, _: &mut Vec<()>) -> Option<Vec<u16>> {
        Some(vec![0; (len / super::PAGE) as usize])
    }

    pub(super) fn trim(_: u64, _: u64) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Range, Section, View};
    use super::*;
    use std::collections::BTreeMap;

    const POOL: u64 = 0x50_0000_0000;
    const SLOTS: u64 = 0x60_0000_0000;
    const GPU: u64 = 0x70_0000_0000;
    /// `PAGE_READWRITE`, and with a console graphics protection bit.
    const CPU_ONLY: u32 = 0x04;
    const GPU_VISIBLE: u32 = 0x04 | 0x800;

    fn range(start: u64, protection: u32, views: &[(u64, u64, u64)]) -> Range {
        let views: BTreeMap<u64, View> = views
            .iter()
            .map(|&(at, pages, page)| {
                let len = pages * PAGE;
                let host = protection;
                (at, View { len, page, host })
            })
            .collect();
        Range {
            start,
            end: start + 16 * PAGE,
            protection,
            holes: Vec::new(),
            views,
        }
    }

    fn table() -> Physical {
        Physical {
            next: 9,
            sections: vec![Section {
                first: 1,
                count: 8,
                handle: 0,
            }],
            ranges: vec![
                range(POOL, CPU_ONLY, &[(POOL, 4, 1)]),
                range(SLOTS, CPU_ONLY, &[(SLOTS + PAGE, 1, 2)]),
                range(GPU, GPU_VISIBLE, &[(GPU, 2, 1), (GPU + 4 * PAGE, 1, 3)]),
            ],
            pools: vec![(POOL, 16)],
        }
    }

    #[test]
    fn each_view_is_named_by_the_range_it_lies_in() {
        let seen = views_in(&table());
        let kinds: Vec<(u64, Alias)> = seen.iter().map(|s| (s.at, s.alias)).collect();
        assert_eq!(
            kinds,
            [
                (POOL, Alias::Pool),
                (SLOTS + PAGE, Alias::Twin),
                (GPU, Alias::Gpu),
                (GPU + 4 * PAGE, Alias::Gpu),
            ]
        );
        assert_eq!(seen[0].len, 4 * PAGE);
        assert_eq!(seen[0].page, 1);
    }

    #[test]
    fn a_registered_range_is_the_pool_even_when_gpu_visible() {
        let mut p = table();
        p.pools.push((GPU, 1));
        assert_eq!(alias_of(&p, GPU, GPU_VISIBLE), Alias::Pool);
        assert_eq!(alias_of(&p, GPU + PAGE, GPU_VISIBLE), Alias::Gpu);
    }

    #[test]
    fn aliased_views_count_their_pages_once() {
        let mut census = Census::default();
        let (rollup, refused) = sample(&mut census, &views_in(&table()));
        // Pages 1 to 4 in the pool, 2 in a slot, 1 and 2 and 3 at GPU
        // addresses: four distinct pages.
        assert_eq!(rollup.live, 4 * PAGE);
        assert_eq!(refused, 0);
    }

    #[test]
    fn the_line_says_busy_and_the_rest_of_private_commit() {
        let text = line(None, Some((3 << 20, 2)), Some(10 << 20));
        assert_eq!(
            text,
            "[measure] pool touch: busy; title private commit 3.0 MiB in 2 allocations, the rest of private commit 7.0 MiB"
        );
        let found = Found {
            rollup: Rollup {
                sample: 2,
                live: 4 * PAGE,
                touched: PAGE,
                touched_by: [0, PAGE, 0],
                kept_by: [0, 0, 2 * PAGE],
                cold: [3 * PAGE, 0, 0, 0],
            },
            views: 4,
            refused: 1,
            host_written: PAGE,
            millis: 5,
        };
        let text = line(Some(found), None, Some(1));
        assert_eq!(
            text,
            "[measure] pool touch: sample 2 of 4 views in 5 ms (1 refused), live 256 KiB, touched 64 KiB (pool range 0 KiB, CPU slots 64 KiB, GPU ranges 0 KiB), host wrote 64 KiB, present after trim: pool range 0 KiB, CPU slots 0 KiB, GPU ranges 128 KiB, cold for 1/2/4/8 lines 192 KiB/0 KiB/0 KiB/0 KiB; title private commit busy"
        );
    }

    #[test]
    fn the_census_is_a_debug_switch_off_by_default() {
        use anaconda_switch::{Kind, Switches, REGISTRY};
        assert!(!Switches::defaults().flag(CENSUS_SWITCH));
        let switch = REGISTRY.iter().find(|s| s.name == CENSUS_SWITCH);
        assert_eq!(switch.map(|s| s.kind), Some(Kind::Debug));
    }

    #[test]
    fn the_census_is_busy_and_trims_nothing_while_the_table_is_held() {
        let held = super::super::physical();
        assert!(census().is_none());
        drop(held);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_write_through_one_view_is_named_by_that_kind_and_a_trim_keeps_the_bytes() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_WRITE,
            MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE, SEC_COMMIT,
        };
        // SAFETY: an unnamed page-file section of one pool page and two
        // views of it, unmapped and closed at the end of the test.
        let (section, first, second) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let first = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE as usize);
            let second = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE as usize);
            assert!(!first.Value.is_null() && !second.Value.is_null());
            (section, first.Value as u64, second.Value as u64)
        };
        let views = [
            Seen {
                at: first,
                len: PAGE,
                page: 1,
                alias: Alias::Pool,
            },
            Seen {
                at: second,
                len: PAGE,
                page: 1,
                alias: Alias::Gpu,
            },
        ];
        let mut census = Census::default();
        // The first sample trims both views.
        let (_, refused) = sample(&mut census, &views);
        assert_eq!(refused, 0);
        // SAFETY: the first view's read-write page.
        unsafe { (first as *mut u64).write_volatile(0x5eed) };
        let (rollup, refused) = sample(&mut census, &views);
        assert_eq!(refused, 0);
        assert_eq!(rollup.live, PAGE);
        assert_eq!(rollup.touched_by, [PAGE, 0, 0], "only the view written");
        assert_eq!(rollup.kept_by, [0, 0, 0], "both views trimmed");
        // SAFETY: both views' pages, read after the trim.
        let read = unsafe {
            [
                (first as *const u64).read_volatile(),
                (second as *const u64).read_volatile(),
            ]
        };
        assert_eq!(read, [0x5eed, 0x5eed]);
        // SAFETY: the views and section made above, no longer used.
        unsafe {
            for at in [first, second] {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut std::ffi::c_void,
                });
            }
            CloseHandle(section);
        }
    }
}
