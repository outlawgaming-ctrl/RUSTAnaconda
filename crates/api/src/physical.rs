//! The console's physical pages (§5 step 1, host functions). Run 28's
//! memory pool set-up reserves a placeholder, splits it, turns each part
//! into a physical-page range (`XMemVirtualAlloc` with `MEM_PHYSICAL |
//! MEM_REPLACE_PLACEHOLDER`), allocates 64 KiB physical pages with
//! `XMemAllocatePhysicalPages` and maps them into the ranges with
//! `XMemMapPhysicalPages`.
//!
//! The PC's own physical pages need a privilege a user does not hold, so
//! each allocation is a section of the page file: a page number names a
//! 64 KiB piece of one section, and a mapping maps views of the sections
//! into the range's placeholder, split to fit.

use anaconda_native::with_run;
use std::ffi::c_void;
use std::sync::Mutex;

/// The console's physical page: 64 KiB.
const PAGE: u64 = 1 << 16;
/// A page's number is its first 4 KiB frame's: the title keeps `number >>
/// 4` and gives back `(number >> 4) << 4` (run 43c), so numbers step by 16.
const FRAMES_PER_PAGE: u64 = PAGE >> 12;

/// One allocation: pages `first..first + count`, backed by one section.
struct Section {
    first: u64,
    count: u64,
    handle: usize,
}

/// A physical-page range, the parts of its placeholder not mapped yet,
/// and the one-page views a scatter mapped, which a scatter may unmap.
struct Range {
    start: u64,
    end: u64,
    protection: u32,
    holes: Vec<(u64, u64)>,
    single: Vec<u64>,
}

struct Physical {
    next: u64,
    sections: Vec<Section>,
    ranges: Vec<Range>,
}

/// The process's physical pages and ranges.
// shortcut: one table for the process, never freed (the title frees no
// pages yet); move it into the run's context when a second run in one
// process needs its own.
static PHYSICAL: Mutex<Physical> = Mutex::new(Physical {
    // Page 0 is never given: a scatter's page 0 unmaps its slot (run 45).
    next: 1,
    sections: Vec::new(),
    ranges: Vec::new(),
});

/// Runs of consecutive page numbers in `pages`: (first page, count).
fn runs(pages: &[u64]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &p in pages {
        match out.last_mut() {
            Some((first, n)) if *first + *n == p => *n += 1,
            _ => out.push((p, 1)),
        }
    }
    out
}

/// Takes `[at, at + len)` out of the placeholder `holes`: the splits to
/// make first, each `(address, length)` for `VirtualFree(.., MEM_RELEASE
/// | MEM_PRESERVE_PLACEHOLDER)`, or `None` when no hole holds it all.
fn carve(holes: &mut Vec<(u64, u64)>, at: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = at.checked_add(len)?;
    let i = holes.iter().position(|&(s, e)| s <= at && end <= e)?;
    let (s, e) = holes.swap_remove(i);
    let mut splits = Vec::new();
    if s < at {
        splits.push((s, at - s));
        holes.push((s, at));
    }
    if end < e {
        splits.push((at, len));
        holes.push((end, e));
    }
    Some(splits)
}

/// `XMemVirtualAlloc` with `MEM_PHYSICAL | MEM_REPLACE_PLACEHOLDER`: the
/// placeholder at `address` becomes a range for physical pages, mapped
/// later with `protection`.
pub(crate) fn reserve(address: *mut c_void, size: usize, protection: u32) -> *mut c_void {
    let start = address as u64;
    let Some(end) = start.checked_add(size as u64) else {
        return std::ptr::null_mut();
    };
    if start == 0 || size == 0 {
        return std::ptr::null_mut();
    }
    let mut p = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    p.ranges.push(Range {
        start,
        end,
        protection,
        holes: vec![(start, end)],
        single: Vec::new(),
    });
    address
}

/// `XMemAllocatePhysicalPages(attributes, count, pages)`: `*count` pages,
/// their numbers written to `pages`; `TRUE`, or `FALSE` with `*count` 0.
extern "win64" fn allocate(_attributes: u64, count: *mut u64, pages: *mut u64) -> i32 {
    // SAFETY: the title's in-out count, when not null.
    let Some(n) = (unsafe { count.as_ref() }).copied() else {
        return 0;
    };
    let handle = match n.checked_mul(PAGE) {
        Some(bytes) if n > 0 && !pages.is_null() => os::section(bytes),
        _ => None,
    };
    let Some(handle) = handle else {
        // SAFETY: as above, not null.
        unsafe { *count = 0 };
        return 0;
    };
    let mut p = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    let first = p.next;
    p.next += n;
    p.sections.push(Section {
        first,
        count: n,
        handle,
    });
    for i in 0..n {
        // SAFETY: the title's array of `*count` page numbers.
        unsafe { *pages.add(i as usize) = (first + i) * FRAMES_PER_PAGE };
    }
    1
}

/// `XMemMapPhysicalPages(address, count, pages)`: maps the pages, in order,
/// from `address` in a physical-page range; the address, or null.
// shortcut: a run of pages is mapped once into a range (only a scatter's
// one-page slots are unmapped and mapped again), and write-combining is
// dropped from the view; serve those when a title remaps a run or the
// pool's speed is measured.
extern "win64" fn map(address: *mut c_void, count: u64, pages: *const u64) -> *mut c_void {
    if address.is_null() || pages.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the title's array of `count` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, count as usize) };
    if numbers.iter().any(|n| n % FRAMES_PER_PAGE != 0) {
        return std::ptr::null_mut();
    }
    let pages: Vec<u64> = numbers.iter().map(|n| n / FRAMES_PER_PAGE).collect();
    let mut guard = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = &mut *guard;
    let mut at = address as u64;
    for (page, n) in runs(&pages) {
        let Some(section) = p
            .sections
            .iter()
            .find(|s| s.first <= page && page + n <= s.first + s.count)
        else {
            return std::ptr::null_mut();
        };
        let len = n * PAGE;
        let Some(range) = p
            .ranges
            .iter_mut()
            .find(|r| r.start <= at && at + len <= r.end)
        else {
            return std::ptr::null_mut();
        };
        let Some(splits) = carve(&mut range.holes, at, len) else {
            return std::ptr::null_mut();
        };
        let offset = (page - section.first) * PAGE;
        if !splits.iter().all(|&(a, l)| os::split(a, l))
            || !os::view(section.handle, at, offset, len, range.protection)
        {
            return std::ptr::null_mut();
        }
        if super::xmem::gpu_visible(range.protection) {
            with_run(|r| super::xmem::track(r, at, len));
        }
        at += len;
    }
    address
}

/// `XMemMapPhysicalPagesScatter(addresses, count, pages)`: maps page
/// `pages[i]` at `addresses[i]`, one page each (run 38), or unmaps the
/// slot where the page is 0 (run 45); every slot is tried, and `TRUE` when
/// every one is done.
// shortcut: a slot that fails stays as it was and the others are still
// done; undo them if a title retries a failed scatter.
extern "win64" fn map_scatter(addresses: *const u64, count: u64, pages: *const u64) -> i32 {
    if addresses.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: the title's two arrays of `count` entries.
    let (addresses, pages) = unsafe {
        (
            std::slice::from_raw_parts(addresses, count as usize),
            std::slice::from_raw_parts(pages, count as usize),
        )
    };
    let mut all = count > 0;
    for (&at, page) in addresses.iter().zip(pages) {
        let done = if *page == 0 {
            unmap(at)
        } else {
            let mapped = !map(at as *mut c_void, 1, page).is_null();
            if mapped {
                let mut p = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(r) = p.ranges.iter_mut().find(|r| r.start <= at && at < r.end) {
                    r.single.push(at);
                }
            }
            mapped
        };
        all &= done;
    }
    i32::from(all)
}

/// The pieces of `len` bytes from `offset` in a run of pages: (page index
/// in the run, offset in that page, the piece's range in the data).
fn pieces(offset: u64, len: u64) -> impl Iterator<Item = (u64, u64, std::ops::Range<u64>)> {
    let mut done = 0;
    std::iter::from_fn(move || {
        (done < len).then(|| {
            let at = offset + done;
            let n = (PAGE - at % PAGE).min(len - done);
            let piece = (at / PAGE, at % PAGE, done..done + n);
            done += n;
            piece
        })
    })
}

/// Writes `data` from `offset` into the run of pages whose numbers are at
/// `entries` (the title's table, read now, since the title may renumber a
/// page between requests: run 85). `false`, with the pieces before it
/// written, at a page no allocation holds.
pub(crate) fn write_pages(entries: *const u64, offset: u64, data: &[u8]) -> bool {
    let p = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    pieces(offset, data.len() as u64).all(|(i, at, range)| {
        // SAFETY: the title's page-number table, one entry per page the
        // request covers.
        let number = unsafe { entries.add(i as usize).read_unaligned() };
        let page = number / FRAMES_PER_PAGE;
        let section = p
            .sections
            .iter()
            .find(|s| number % FRAMES_PER_PAGE == 0 && s.first <= page && page < s.first + s.count);
        section.is_some_and(|s| {
            let bytes = &data[range.start as usize..range.end as usize];
            os::write(s.handle, (page - s.first) * PAGE, at, bytes)
        })
    })
}

/// Unmaps the one-page view a scatter mapped at `at`, its placeholder kept
/// for the next map; a slot already unmapped is done.
// shortcut: the freed page's placeholder is not joined to its neighbours,
// so only one-page maps fit it again, as scatters make; join holes when a
// run is mapped over unmapped slots.
fn unmap(at: u64) -> bool {
    let mut p = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(range) = p.ranges.iter_mut().find(|r| r.start <= at && at < r.end) else {
        return false;
    };
    if range.holes.iter().any(|&(s, e)| s <= at && at < e) {
        return true;
    }
    let Some(i) = range.single.iter().position(|&s| s == at) else {
        return false;
    };
    if super::xmem::gpu_visible(range.protection) {
        // The view is its own allocation: the GPU lets go of all of it.
        with_run(|r| super::xmem::release(r, at, PAGE));
    }
    if !os::unmap(at) {
        return false;
    }
    range.single.swap_remove(i);
    range.holes.push((at, at + PAGE));
    true
}

pub(crate) const OWN: &[(&str, *const c_void)] = &[
    (
        "xmem.dll!XMemAllocatePhysicalPages",
        allocate as *const c_void,
    ),
    ("xmem.dll!XMemMapPhysicalPages", map as *const c_void),
    (
        "xmem.dll!XMemMapPhysicalPagesScatter",
        map_scatter as *const c_void,
    ),
];

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile2, VirtualFree,
        MEMORY_MAPPED_VIEW_ADDRESS, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
        PAGE_READWRITE, SEC_COMMIT,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// A page-file section of `bytes`, as a handle value.
    pub(super) fn section(bytes: u64) -> Option<usize> {
        // SAFETY: an unnamed page-file section; the handle lives as long as
        // the process.
        let h = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                (bytes >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        };
        (!h.is_null()).then_some(h as usize)
    }

    /// Splits the placeholder at `at` so that `[at, at + len)` is its own.
    pub(super) fn split(at: u64, len: u64) -> bool {
        // SAFETY: a placeholder in a range the title reserved.
        unsafe {
            VirtualFree(
                at as *mut c_void,
                len as usize,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        }
    }

    /// Maps `len` bytes of the section at `offset` over the placeholder at
    /// `at`, with the base page protection of `protection`.
    pub(super) fn view(handle: usize, at: u64, offset: u64, len: u64, protection: u32) -> bool {
        // SAFETY: a section made here and a placeholder of exactly `len`
        // bytes at `at`, carved for this view.
        let view = unsafe {
            MapViewOfFile3(
                handle as _,
                GetCurrentProcess(),
                at as *const c_void,
                offset,
                len as usize,
                MEM_REPLACE_PLACEHOLDER,
                protection & 0xff,
                std::ptr::null_mut(),
                0,
            )
        };
        !view.Value.is_null()
    }

    /// Copies `bytes` to `at` in the section's page at `offset`, through
    /// a view of that page mapped for the copy.
    pub(super) fn write(handle: usize, offset: u64, at: u64, bytes: &[u8]) -> bool {
        // SAFETY: a section made here; `offset` is a page inside it.
        let view = unsafe {
            MapViewOfFile3(
                handle as _,
                GetCurrentProcess(),
                std::ptr::null(),
                offset,
                super::PAGE as usize,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        if view.Value.is_null() {
            return false;
        }
        // SAFETY: `at + bytes.len()` is inside the one-page view.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                view.Value.cast::<u8>().add(at as usize),
                bytes.len(),
            );
            UnmapViewOfFile2(GetCurrentProcess(), view, 0);
        }
        true
    }

    /// Unmaps the view at `at`, leaving its placeholder.
    pub(super) fn unmap(at: u64) -> bool {
        // SAFETY: a view mapped here at `at`.
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            ) != 0
        }
    }
}

#[cfg(not(windows))]
mod os {
    /// Titles run only on Windows.
    pub(super) fn section(_: u64) -> Option<usize> {
        None
    }
    pub(super) fn split(_: u64, _: u64) -> bool {
        false
    }
    pub(super) fn view(_: usize, _: u64, _: u64, _: u64, _: u32) -> bool {
        false
    }
    pub(super) fn unmap(_: u64) -> bool {
        false
    }
    pub(super) fn write(_: usize, _: u64, _: u64, _: &[u8]) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_is_cut_at_page_ends() {
        let got: Vec<_> = pieces(0xf000, 0x12000).collect();
        assert_eq!(
            got,
            [
                (0, 0xf000, 0..0x1000),
                (1, 0, 0x1000..0x11000),
                (2, 0, 0x11000..0x12000)
            ]
        );
        assert_eq!(pieces(0, 0).count(), 0);
        let missing = [0u64, 7];
        assert!(!write_pages(missing.as_ptr(), 0, &[1, 2, 3]));
    }

    #[test]
    fn page_numbers_are_grouped_into_consecutive_runs() {
        assert_eq!(runs(&[]), []);
        assert_eq!(runs(&[4, 5, 6, 9, 10, 2]), [(4, 3), (9, 2), (2, 1)]);
    }

    #[test]
    fn a_view_is_carved_out_of_its_placeholder() {
        let mut holes = vec![(0x10_0000, 0x50_0000)];
        // The front: one split, at its end.
        assert_eq!(
            carve(&mut holes, 0x10_0000, 0x10_0000),
            Some(vec![(0x10_0000, 0x10_0000)])
        );
        assert_eq!(holes, [(0x20_0000, 0x50_0000)]);
        // The middle: two splits.
        assert_eq!(
            carve(&mut holes, 0x30_0000, 0x10_0000),
            Some(vec![(0x20_0000, 0x10_0000), (0x30_0000, 0x10_0000)])
        );
        holes.sort();
        assert_eq!(holes, [(0x20_0000, 0x30_0000), (0x40_0000, 0x50_0000)]);
        // A whole hole: no split.
        assert_eq!(carve(&mut holes, 0x40_0000, 0x10_0000), Some(vec![]));
        assert_eq!(holes, [(0x20_0000, 0x30_0000)]);
        // Mapped already, or across holes: refused, holes kept.
        assert_eq!(carve(&mut holes, 0x30_0000, 0x10_0000), None);
        assert_eq!(carve(&mut holes, 0x2f_0000, 0x2_0000), None);
        assert_eq!(holes, [(0x20_0000, 0x30_0000)]);
    }

    #[test]
    fn bad_requests_are_refused() {
        assert!(reserve(std::ptr::null_mut(), 1 << 16, 4).is_null());
        assert!(reserve(0x1000 as *mut c_void, 0, 4).is_null());
        assert_eq!(
            allocate(0x280, std::ptr::null_mut(), std::ptr::null_mut()),
            0
        );
        let mut n = 2;
        assert_eq!(allocate(0x280, &mut n, std::ptr::null_mut()), 0);
        assert_eq!(n, 0);
        assert!(map(std::ptr::null_mut(), 1, [0].as_ptr()).is_null());
        assert_eq!(map_scatter(std::ptr::null(), 1, [0].as_ptr()), 0);
        assert_eq!(map_scatter([0u64].as_ptr(), 1, std::ptr::null()), 0);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_pages_map_into_a_split_placeholder_as_the_title_maps_them() {
        use windows_sys::Win32::System::Memory::{
            VirtualFree, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        };
        let x_alloc = |a: *mut c_void, size: usize, alloc: u32, prot: u32| {
            super::super::xmem::virtual_alloc_for_test(a, size, alloc, 0x27, prot)
        };
        // Reserve a 4-page placeholder and split it in two, as run 28 did.
        let base = x_alloc(std::ptr::null_mut(), 4 << 16, 0x4_2000, 1);
        assert!(!base.is_null());
        // SAFETY: the placeholder made above.
        assert_ne!(
            unsafe { VirtualFree(base, 1 << 16, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
            0
        );
        let second = (base as u64 + (1 << 16)) as *mut c_void;
        assert_eq!(x_alloc(base, 1 << 16, 0x2040_6000, 0x1004), base);
        assert_eq!(x_alloc(second, 3 << 16, 0x2040_6000, 0x404), second);

        let mut n = 4;
        let mut pages = [0u64; 4];
        assert_eq!(allocate(0x280, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 4);
        // Numbered as 4 KiB frames, 16 to a page (run 43c).
        assert_eq!(pages[0] % 16, 0);
        assert_eq!(pages[1..], [pages[0] + 16, pages[0] + 32, pages[0] + 48]);
        // The last page first, then the first two out of order: three views
        // in the second range.
        assert_eq!(map(base, 1, pages[3..].as_ptr()), base);
        let order = [pages[1], pages[2], pages[0]];
        assert_eq!(map(second, 3, order.as_ptr()), second);
        // SAFETY: four mapped read-write pages.
        unsafe {
            *(base as *mut u64) = 1;
            *(second as *mut u64) = 2;
            *((second as u64 + (2 << 16)) as *mut u64) = 3;
            assert_eq!(*(base as *const u64), 1);
            assert_eq!(*((second as u64 + (1 << 16)) as *const u64), 0);
        }
        // A page cannot be mapped twice over the same place.
        assert!(map(base, 1, pages[3..].as_ptr()).is_null());
        // A number inside a page names no page.
        assert!(map(base, 1, [pages[0] + 1].as_ptr()).is_null());
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_physical_reserve_without_a_placeholder_gets_one() {
        // MEM_LARGE_PAGES | MEM_PHYSICAL | MEM_RESERVE, no address (run 35).
        let at = super::super::xmem::virtual_alloc_for_test(
            std::ptr::null_mut(),
            2 << 16,
            0x2040_2000,
            0x23,
            0x2004,
        );
        assert!(!at.is_null());
        let mut n = 2;
        let mut pages = [0u64; 2];
        assert_eq!(allocate(0x380, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(map(at, 2, pages.as_ptr()), at);
        // SAFETY: two mapped read-write pages.
        unsafe {
            *((at as u64 + (1 << 16)) as *mut u64) = 7;
            assert_eq!(*((at as u64 + (1 << 16)) as *const u64), 7);
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_scattered_pages_map_one_at_a_time_and_may_repeat() {
        // Two pages through the title's own arithmetic, `(n >> 4) << 4`
        // (run 43c): each keeps its own memory.
        let two = super::super::xmem::virtual_alloc_for_test(
            std::ptr::null_mut(),
            2 << 16,
            0x2040_2000,
            0x23,
            0x2004,
        );
        assert!(!two.is_null());
        let mut n = 2;
        let mut got = [0u64; 2];
        assert_eq!(allocate(0x380, &mut n, got.as_mut_ptr()), 1);
        let kept = got.map(|p| (p >> 4) << 4);
        let places = [two as u64, two as u64 + (1 << 16)];
        assert_eq!(map_scatter(places.as_ptr(), 2, kept.as_ptr()), 1);
        // SAFETY: two mapped read-write pages.
        unsafe {
            *(places[0] as *mut u64) = 5;
            assert_eq!(*(places[1] as *const u64), 0);
        }

        let at = super::super::xmem::virtual_alloc_for_test(
            std::ptr::null_mut(),
            3 << 16,
            0x2040_2000,
            0x23,
            0x2004,
        );
        assert!(!at.is_null());
        let mut n = 1;
        let mut page = [0u64; 1];
        assert_eq!(allocate(0x380, &mut n, page.as_mut_ptr()), 1);
        // The same page at the third and first places (run 38 repeats one).
        let base = at as u64;
        let addresses = [base + (2 << 16), base];
        let pages = [page[0], page[0]];
        assert_eq!(map_scatter(addresses.as_ptr(), 2, pages.as_ptr()), 1);
        // SAFETY: two views of one read-write page.
        unsafe {
            *(base as *mut u64) = 9;
            assert_eq!(*((base + (2 << 16)) as *const u64), 9);
        }
        // Outside any range: refused.
        assert_eq!(map_scatter([0x10u64].as_ptr(), 1, page.as_ptr()), 0);
        // Page 0 unmaps a slot (run 45), and the slot maps again; a refused
        // slot does not stop the others.
        let unmap_both = [base + (2 << 16), base];
        assert_eq!(map_scatter(unmap_both.as_ptr(), 2, [0, 0].as_ptr()), 1);
        assert_eq!(map_scatter(unmap_both.as_ptr(), 2, [0, 0].as_ptr()), 1);
        let mixed = [0x10, base + (1 << 16)];
        assert_eq!(map_scatter(mixed.as_ptr(), 2, [page[0]; 2].as_ptr()), 0);
        // SAFETY: the page mapped again in the middle slot.
        unsafe { assert_eq!(*((base + (1 << 16)) as *const u64), 9) };
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_physical_commit_is_usable_memory() {
        // MEM_LARGE_PAGES | MEM_PHYSICAL | MEM_RESERVE | MEM_COMMIT, read-write
        // (run 36's static initialiser).
        let at = super::super::xmem::virtual_alloc_for_test(
            std::ptr::null_mut(),
            2 << 16,
            0x2040_3000,
            0x181,
            4,
        );
        assert!(!at.is_null());
        // SAFETY: two committed read-write pages.
        unsafe {
            *((at as u64 + 0x10) as *mut u32) = 7;
            assert_eq!(*((at as u64 + 0x10) as *const u32), 7);
        }
    }
}
