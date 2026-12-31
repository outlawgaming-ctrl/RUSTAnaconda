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
//!
//! Each view is kept by address with its first page, and each range the
//! device registers (device slot 74) is kept, so the queue's page
//! mappings (queue slot 31, docs/shader-draw-form.md §12.4 steps 60 and
//! 60b) can map the registered range's pages at a second address and
//! unmap them, through `Table`.

use anaconda_measure::memory::Holder;
use anaconda_memory::pool::{self, PoolView};
use anaconda_native::with_run;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::sync::{Mutex, MutexGuard};

mod census;
mod span;

pub(crate) use census::on as census_on;
pub use census::{available_ram, pool_touch_line};

/// The console's physical page: 64 KiB.
pub(crate) const PAGE: u64 = 1 << 16;
/// A page's number is its first 4 KiB frame's: the title keeps `number >>
/// 4` and gives back `(number >> 4) << 4` (run 43c), so numbers step by 16.
const FRAMES_PER_PAGE: u64 = PAGE >> 12;

/// One allocation: pages `first..first + count`, backed by one section.
struct Section {
    first: u64,
    count: u64,
    handle: usize,
}

/// A view mapped into a range: its length, its first page and the host
/// protection it was mapped with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct View {
    len: u64,
    page: u64,
    host: u32,
}

/// The base page protections (`PAGE_NOACCESS` to `PAGE_EXECUTE_WRITECOPY`)
/// in a protection value: what a host view keeps of it.
const BASE_PROTECTION: u32 = 0xff;
/// `PAGE_READWRITE`: the base protection of a view the CPU may write.
const READ_WRITE: u32 = 0x04;

/// A physical-page range, the parts of its placeholder not mapped yet
/// (each one placeholder; no two touch when the host joins them), and its
/// views by address.
struct Range {
    start: u64,
    end: u64,
    protection: u32,
    holes: Vec<(u64, u64)>,
    views: BTreeMap<u64, View>,
}

struct Physical {
    next: u64,
    sections: Vec<Section>,
    ranges: Vec<Range>,
    /// Each range the device registered: (address, pages), once each, at
    /// most [`POOLS_MAX`].
    pools: Vec<(u64, u64)>,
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
    pools: Vec::new(),
});

/// The table, a poisoned lock taken as it stands.
fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The views mapped in `p`, the bytes of the distinct pages they cover
/// (views alias: step 60b maps a pool page at many addresses, so a page
/// counts once, step 67.8) and the bytes they map. Worked out when the
/// memory line is written, so mapping and unmapping pay nothing for it.
fn page_views_in(p: &Physical) -> Holder {
    let mut runs: Vec<(u64, u64)> = p
        .ranges
        .iter()
        .flat_map(|r| r.views.values())
        .map(|v| (v.page, v.page + v.len / PAGE))
        .collect();
    runs.sort_unstable();
    let mut covered = 0;
    let mut end = 0;
    for &(first, last) in &runs {
        covered += last.saturating_sub(first.max(end));
        end = end.max(last);
    }
    Holder::Views {
        count: runs.len() as u64,
        covered: covered * PAGE,
        mapped: p
            .ranges
            .iter()
            .flat_map(|r| r.views.values())
            .map(|v| v.len)
            .sum(),
    }
}

/// The title's page views for the memory line: [`Holder::Busy`] while
/// another thread holds the table, as the line never waits.
pub fn page_views() -> Holder {
    anaconda_memory::if_free(&PHYSICAL, page_views_in).unwrap_or(Holder::Busy)
}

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
    let mut p = physical();
    p.ranges.push(Range {
        start,
        end,
        protection,
        holes: vec![(start, end)],
        views: BTreeMap::new(),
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
    let mut p = physical();
    let first = p.next;
    p.next += n;
    p.sections.push(Section {
        first,
        count: n,
        handle,
    });
    with_run(|r| {
        if let Some(gpu) = r.gpu() {
            gpu.pool_section(pool::Section {
                first,
                pages: n,
                handle,
            });
        }
    });
    for i in 0..n {
        // SAFETY: the title's array of `*count` page numbers.
        unsafe { *pages.add(i as usize) = (first + i) * FRAMES_PER_PAGE };
    }
    1
}

/// `XMemMapPhysicalPages(address, count, pages)`: maps the pages, in order,
/// from `address` in a physical-page range; the address, or null.
// shortcut: write-combining is dropped from the view; serve it when the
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
    let mut p = physical();
    let mut at = address as u64;
    for (page, n) in runs(&pages) {
        if view_run(&mut p, at, page, n, None).is_err() {
            return std::ptr::null_mut();
        }
        at += n * PAGE;
    }
    address
}

/// Maps the `n` pages from `page` (one section's) at `at`, inside one
/// physical-page range's holes, as one view with the host protection
/// `host`, or the range's own when `None`; a GPU-visible range's view is
/// handed to the run's GPU memory as a held commit. Whether the view gives
/// the CPU an access the range's protection does not, or why it was not
/// mapped.
fn view_run(
    p: &mut Physical,
    at: u64,
    page: u64,
    n: u64,
    host: Option<u32>,
) -> Result<bool, String> {
    let section = p
        .sections
        .iter()
        .find(|s| s.first <= page && page.checked_add(n).is_some_and(|e| e <= s.first + s.count))
        .ok_or_else(|| format!("pages {page:#x}+{n:#x} are not one section's"))?;
    let len = n * PAGE;
    let range = p
        .ranges
        .iter_mut()
        .find(|r| r.start <= at && at.checked_add(len).is_some_and(|e| e <= r.end))
        .ok_or_else(|| format!("{at:#x}+{len:#x} is not inside one physical-page range"))?;
    let splits = carve(&mut range.holes, at, len)
        .ok_or_else(|| format!("{at:#x}+{len:#x} is not inside one hole"))?;
    let offset = (page - section.first) * PAGE;
    let host = host.unwrap_or(range.protection);
    let made = splits.iter().take_while(|&&(a, l)| os::split(a, l)).count();
    let failed = if made < splits.len() {
        Some(format!("the placeholder at {at:#x} did not split"))
    } else if !os::view(section.handle, at, offset, len, host) {
        Some(format!("no view of {len:#x} bytes at {at:#x}"))
    } else {
        None
    };
    if let Some(why) = failed {
        // The span is a hole again, so later maps there are still tried.
        // With splits planned and none made, the hole carved is the
        // host's placeholder still whole: joined with no host call.
        // shortcut: when splits were made and the host refuses to join
        // them, the holes are kept apart as carved and may not match the
        // host's placeholders; track each split if a run shows it.
        let whole = made == 0 && !splits.is_empty();
        join(&mut range.holes, (at, at + len), |a, l| {
            whole || os::join(a, l)
        });
        return Err(why);
    }
    range.views.insert(at, View { len, page, host });
    let view = pool_view(at, View { len, page, host }, range.protection);
    with_run(|r| super::xmem::track_view(r, view));
    Ok(host & BASE_PROTECTION != range.protection & BASE_PROTECTION)
}

/// `view`, mapped at `at` in a range of protection `range`, as the run's
/// GPU memory is told of it (step 67.10).
fn pool_view(at: u64, view: View, range: u32) -> PoolView {
    PoolView {
        at,
        len: view.len,
        page: view.page,
        writable: view.host & BASE_PROTECTION == READ_WRITE,
        gpu_visible: super::xmem::gpu_visible(range),
    }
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
            !map(at as *mut c_void, 1, page).is_null()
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
    let p = physical();
    pieces(offset, data.len() as u64).all(|(i, at, range)| {
        // SAFETY: the title's page-number table, one entry per page the
        // request covers.
        let number = unsafe { entries.add(i as usize).read_unaligned() };
        let page = number / FRAMES_PER_PAGE;
        let section = p
            .sections
            .iter()
            .find(|s| number % FRAMES_PER_PAGE == 0 && s.first <= page && page < s.first + s.count);
        let wrote = section.is_some_and(|s| {
            let bytes = &data[range.start as usize..range.end as usize];
            os::write(s.handle, (page - s.first) * PAGE, at, bytes)
        });
        if wrote {
            // Only a piece written counts (step 67.9).
            if census::on() {
                census::host_wrote(1);
            }
            let len = range.end - range.start;
            with_run(|r| r.gpu().map(|gpu| gpu.pool_written(page, at, len)));
        }
        wrote
    })
}

/// Unmaps the one-page view at `at` (a scatter's slot); a slot already
/// unmapped is done.
fn unmap(at: u64) -> bool {
    let mut p = physical();
    let Some(range) = p.ranges.iter_mut().find(|r| r.start <= at && at < r.end) else {
        return false;
    };
    if range.holes.iter().any(|&(s, e)| s <= at && at < e) {
        return true;
    }
    if range.views.get(&at).map(|v| v.len) != Some(PAGE) {
        return false;
    }
    unview(range, at).is_some()
}

/// Unmaps the whole view at `at` in `range` through the run's GPU memory
/// (the view is its own allocation, so the GPU lets go of all of it), and
/// joins its placeholder to the holes beside it; the view, or `None` when
/// there is none or it stays.
fn unview(range: &mut Range, at: u64) -> Option<View> {
    let view = *range.views.get(&at)?;
    if !super::xmem::free(at, view.len, || os::unmap(at)) {
        return None;
    }
    range.views.remove(&at);
    join(&mut range.holes, (at, at + view.len), os::join);
    Some(view)
}

/// The hole `hole` and the holes in `holes` it touches, as one span.
fn joined(holes: &[(u64, u64)], (start, end): (u64, u64)) -> (u64, u64) {
    let left = holes.iter().find(|h| h.1 == start).map_or(start, |h| h.0);
    let right = holes.iter().find(|h| h.0 == end).map_or(end, |h| h.1);
    (left, right)
}

/// Adds `hole` to `holes`, joined to the holes it touches when `coalesce`
/// (the host's join of the placeholders over that span) succeeds: a run
/// longer than one freed slot then fits where slots were freed one by one.
fn join(holes: &mut Vec<(u64, u64)>, hole: (u64, u64), coalesce: impl FnOnce(u64, u64) -> bool) {
    let whole = joined(holes, hole);
    if whole != hole && coalesce(whole.0, whole.1 - whole.0) {
        holes.retain(|&(s, e)| e != hole.0 && s != hole.1);
        holes.push(whole);
    } else {
        holes.push(hole);
    }
}

/// What the host holds over a range the device registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Registered {
    /// The range's pages.
    pub(crate) pages: u64,
    /// Its pages inside physical-page ranges.
    pub(crate) in_ranges: u64,
    /// Its pages a view maps.
    pub(crate) mapped: u64,
}

impl fmt::Display for Registered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} of {} pages in physical-page ranges, {} mapped",
            self.in_ranges, self.pages, self.mapped
        )
    }
}

/// The end of `pages` pages from `address`, when the title's values make
/// a range: not null, 64 KiB aligned, at least one page, inside the
/// address space.
fn span(address: u64, pages: u64) -> Result<u64, String> {
    if address == 0 {
        return Err("the address is null".into());
    }
    if address % PAGE != 0 {
        return Err(format!("{address:#x} is not 64 KiB aligned"));
    }
    if pages == 0 {
        return Err("no pages".into());
    }
    pages
        .checked_mul(PAGE)
        .and_then(|bytes| address.checked_add(bytes))
        .ok_or_else(|| format!("{pages:#x} pages from {address:#x} pass the address space's end"))
}

/// The bytes `[start, end)` and `[a, b)` share.
fn overlap(start: u64, end: u64, a: u64, b: u64) -> u64 {
    end.min(b).saturating_sub(start.max(a))
}

/// What `p` holds over `[start, end)`.
fn registered_as(p: &Physical, start: u64, end: u64) -> Registered {
    let in_ranges = p.ranges.iter().map(|r| overlap(start, end, r.start, r.end));
    let mapped = p.ranges.iter().flat_map(|r| &r.views);
    let mapped = mapped.map(|(&at, v)| overlap(start, end, at, at + v.len));
    Registered {
        pages: (end - start) / PAGE,
        in_ranges: in_ranges.sum::<u64>() / PAGE,
        mapped: mapped.sum::<u64>() / PAGE,
    }
}

/// The most registrations kept: the title registers a few ranges, so only
/// a misread call or a runaway loop meets it, and the linear lookup stays
/// short.
const POOLS_MAX: usize = 64;

/// Keeps `pool` in `pools` once; refused, with why, when it is new and
/// [`POOLS_MAX`] are kept.
fn keep(pools: &mut Vec<(u64, u64)>, pool: (u64, u64)) -> Result<(), String> {
    if pools.contains(&pool) {
        return Ok(());
    }
    if pools.len() >= POOLS_MAX {
        return Err(format!("{POOLS_MAX} ranges are registered already"));
    }
    pools.push(pool);
    Ok(())
}

/// The device's registration of `pages` pages at `address` (device slot
/// 74): kept once, and what the host holds there; refused, with why,
/// when the values make no range or too many are kept.
pub(crate) fn register(address: u64, pages: u64) -> Result<Registered, String> {
    let end = span(address, pages)?;
    let mut p = physical();
    keep(&mut p.pools, (address, pages))?;
    Ok(registered_as(&p, address, end))
}

/// Whether the device registered `pages` pages at `address`.
pub(crate) fn registered(address: u64, pages: u64) -> bool {
    physical().pools.contains(&(address, pages))
}

/// What lies at an address of title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// In a physical-page range, no view there.
    Hole {
        start: u64,
        end: u64,
        protection: u32,
    },
    /// In a view: the title's number of the page there.
    View { number: u64 },
    /// In no physical-page range.
    NoRange,
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Place::Hole {
                start,
                end,
                protection,
            } => write!(
                f,
                "hole of physical-page range {start:#x}+{:#x}, protection {protection:#x}",
                end - start
            ),
            Place::View { number } => write!(f, "view of page {number:#x}"),
            Place::NoRange => write!(f, "no physical-page range"),
        }
    }
}

/// What `p` has at `at`.
fn place_in(p: &Physical, at: u64) -> Place {
    let Some(r) = p.ranges.iter().find(|r| r.start <= at && at < r.end) else {
        return Place::NoRange;
    };
    match r.views.range(..=at).next_back() {
        Some((&start, v)) if at - start < v.len => Place::View {
            number: (v.page + (at - start) / PAGE) * FRAMES_PER_PAGE,
        },
        _ => Place::Hole {
            start: r.start,
            end: r.end,
            protection: r.protection,
        },
    }
}

/// What lies at `at`.
pub(crate) fn place(at: u64) -> Place {
    place_in(&physical(), at)
}

/// Page `index` of a registered range, read as an index into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolPage {
    /// A view maps it: the title's number of the page there.
    Mapped(u64),
    /// Inside the range, no view there.
    NotMapped,
    /// At or past the range's end.
    PastThePool,
}

/// Page `index` of the `pages` pages at `pool`, in `p`.
fn pool_page_in(p: &Physical, pool: u64, pages: u64, index: u64) -> PoolPage {
    let at = index
        .checked_mul(PAGE)
        .and_then(|offset| pool.checked_add(offset));
    match at.filter(|_| index < pages).map(|at| place_in(p, at)) {
        None => PoolPage::PastThePool,
        Some(Place::View { number }) => PoolPage::Mapped(number),
        Some(_) => PoolPage::NotMapped,
    }
}

/// Why pages of a registered range cannot be mapped as one view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PoolRefusal {
    /// A page at or past the range's end.
    PastThePool,
    /// A page no view maps.
    NotMapped,
    /// The pages are not consecutive pages of one section.
    NotOneRun,
}

impl fmt::Display for PoolRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PoolRefusal::PastThePool => "a pool page is past the pool",
            PoolRefusal::NotMapped => "a pool page is not mapped",
            PoolRefusal::NotOneRun => "the pool pages are not one section's run",
        })
    }
}

/// The page that pages `first..first + count` of the `pool_pages` pages
/// at `pool` begin with, when they are consecutive pages of one section, so
/// one view maps them all.
fn pool_run_in(
    p: &Physical,
    pool: u64,
    pool_pages: u64,
    first: u64,
    count: u64,
) -> Result<u64, PoolRefusal> {
    let mut start = None;
    for i in 0..count {
        let index = first.checked_add(i).ok_or(PoolRefusal::PastThePool)?;
        let page = match pool_page_in(p, pool, pool_pages, index) {
            PoolPage::Mapped(number) => number / FRAMES_PER_PAGE,
            PoolPage::NotMapped => return Err(PoolRefusal::NotMapped),
            PoolPage::PastThePool => return Err(PoolRefusal::PastThePool),
        };
        let page0 = *start.get_or_insert(page);
        if page != page0 + i {
            return Err(PoolRefusal::NotOneRun);
        }
    }
    let page0 = start.ok_or(PoolRefusal::NotMapped)?;
    let one = p
        .sections
        .iter()
        .any(|s| s.first <= page0 && page0 + count <= s.first + s.count);
    one.then_some(page0).ok_or(PoolRefusal::NotOneRun)
}

/// The protection of the one physical-page range `[at, at + pages *
/// PAGE)` lies inside, or `None` when no one range holds it.
fn range_protection_in(p: &Physical, at: u64, pages: u64) -> Option<u32> {
    let end = pages
        .checked_mul(PAGE)
        .and_then(|len| at.checked_add(len))?;
    let range = p.ranges.iter().find(|r| r.start <= at && end <= r.end)?;
    Some(range.protection)
}

/// What an unmap of a span did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Unmapped {
    /// Views unmapped.
    pub(crate) views: u64,
    /// Pages of the span those views mapped.
    pub(crate) pages: u64,
    /// Views mapped again for the parts of a view outside the span.
    pub(crate) remade: u64,
    /// Of those, the views that give the CPU an access the range's
    /// protection does not.
    pub(crate) widened: u64,
}

/// Unmaps `pages` pages from `at`, inside one physical-page range: every
/// view there is unmapped whole and the parts of it outside the span are
/// mapped again; pages that are holes already are done. What was done,
/// also when a view did not unmap or a part was not mapped again (then
/// the views after it are not tried), and why it stopped.
fn unmap_span_in(p: &mut Physical, at: u64, pages: u64) -> (Unmapped, Result<(), String>) {
    if pages == 0 {
        return (Unmapped::default(), Ok(()));
    }
    let len = pages.checked_mul(PAGE);
    let end = len.and_then(|len| at.checked_add(len));
    let Some(i) = end.and_then(|end| p.ranges.iter().position(|r| r.start <= at && end <= r.end))
    else {
        let why = format!("{at:#x}+{pages:#x} pages is not inside one physical-page range");
        return (Unmapped::default(), Err(why));
    };
    let end = end.unwrap_or(at);
    let views = &p.ranges[i].views;
    // Views do not overlap: the one that may begin before `at`, then the
    // ones that begin inside the span.
    let before = views.range(..at).next_back();
    let before = before.filter(|&(&s, v)| s + v.len > at).map(|(&s, _)| s);
    let starts: Vec<u64> = before
        .into_iter()
        .chain(views.range(at..end).map(|(&s, _)| s))
        .collect();
    let mut out = Unmapped::default();
    for start in starts {
        let Some(view) = unview(&mut p.ranges[i], start) else {
            return (out, Err(format!("the view at {start:#x} did not unmap")));
        };
        out.views += 1;
        out.pages += overlap(at, end, start, start + view.len) / PAGE;
        for (a, e) in span::trimmed((start, start + view.len), (at, end))
            .into_iter()
            .flatten()
        {
            let page = view.page + (a - start) / PAGE;
            match view_run(p, a, page, (e - a) / PAGE, Some(view.host)) {
                Ok(widened) => out.widened += u64::from(widened),
                Err(why) => return (out, Err(why)),
            }
            out.remade += 1;
        }
    }
    (out, Ok(()))
}

/// The host protection of a view the queue's page mappings make:
/// `PAGE_READWRITE`, since a GPU heap opens only over readable pages.
const QUEUE_VIEW_PROTECTION: u32 = READ_WRITE;

/// The physical-page table, locked across one call of the queue's page
/// mappings (docs/shader-draw-form.md §12.4 step 60b), so its checks and
/// its views see one state.
pub(crate) struct Table(MutexGuard<'static, Physical>);

/// The physical-page table, locked.
pub(crate) fn lock() -> Table {
    Table(physical())
}

impl Table {
    /// The first page of the run pages `first..first + count` of the
    /// `pool_pages` pages at `pool` are, or why they are not one run.
    pub(crate) fn pool_run(
        &self,
        pool: u64,
        pool_pages: u64,
        first: u64,
        count: u64,
    ) -> Result<u64, PoolRefusal> {
        pool_run_in(&self.0, pool, pool_pages, first, count)
    }

    /// The protection of the one physical-page range `pages` pages from
    /// `at` lie inside, or `None`.
    pub(crate) fn range_protection(&self, at: u64, pages: u64) -> Option<u32> {
        range_protection_in(&self.0, at, pages)
    }

    /// Maps `pages` pages from `page` at `at` as one read-write view, over
    /// holes only; whether that gives the CPU an access the range's
    /// protection does not, or why it was not mapped.
    pub(crate) fn map_pages(&mut self, at: u64, page: u64, pages: u64) -> Result<bool, String> {
        view_run(&mut self.0, at, page, pages, Some(QUEUE_VIEW_PROTECTION))
    }

    /// Unmaps `pages` pages from `at` (see [`unmap_span_in`]).
    pub(crate) fn unmap_span(&mut self, at: u64, pages: u64) -> (Unmapped, Result<(), String>) {
        unmap_span_in(&mut self.0, at, pages)
    }
}

/// Puts a one-page view of page `page` at `at` in the table, as if mapped, so
/// a test off Windows has a view that does not unmap.
#[cfg(test)]
pub(crate) fn insert_view(at: u64, page: u64) {
    let mut p = physical();
    let range = p.ranges.iter_mut().find(|r| r.start <= at && at < r.end);
    let range = range.expect("a range");
    carve(&mut range.holes, at, PAGE).expect("a hole");
    let host = range.protection;
    range.views.insert(
        at,
        View {
            len: PAGE,
            page,
            host,
        },
    );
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

    /// `MEM_COALESCE_PLACEHOLDERS`: with `MEM_RELEASE`, joins side-by-side
    /// placeholders into one (`windows-sys` keeps it under a feature this
    /// crate does not need otherwise).
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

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
                protection & super::BASE_PROTECTION,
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

    /// Joins the placeholders that make up `[at, at + len)` into one.
    pub(super) fn join(at: u64, len: u64) -> bool {
        // SAFETY: placeholders of one range the title reserved, side by
        // side, with no view among them.
        unsafe {
            VirtualFree(
                at as *mut c_void,
                len as usize,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            ) != 0
        }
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
    pub(super) fn join(_: u64, _: u64) -> bool {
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
    fn a_freed_hole_is_joined_to_the_holes_it_touches() {
        let holes = || vec![(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000)];
        let joins = |hole| {
            let mut h = holes();
            let mut asked = None;
            join(&mut h, hole, |at, len| {
                asked = Some((at, len));
                true
            });
            h.sort();
            (h, asked)
        };
        // Neither side: kept alone, no join asked.
        let (h, asked) = joins((0x28_0000, 0x30_0000));
        assert_eq!(asked, None);
        assert_eq!(h[1], (0x28_0000, 0x30_0000));
        // The left, the right, both.
        let (h, asked) = joins((0x20_0000, 0x30_0000));
        assert_eq!(asked, Some((0x10_0000, 0x20_0000)));
        assert_eq!(h, [(0x10_0000, 0x30_0000), (0x40_0000, 0x50_0000)]);
        let (h, _) = joins((0x30_0000, 0x40_0000));
        assert_eq!(h, [(0x10_0000, 0x20_0000), (0x30_0000, 0x50_0000)]);
        let (h, asked) = joins((0x20_0000, 0x40_0000));
        assert_eq!(asked, Some((0x10_0000, 0x40_0000)));
        assert_eq!(h, [(0x10_0000, 0x50_0000)]);
        // The host refuses the join: the holes stay apart.
        let mut h = holes();
        join(&mut h, (0x20_0000, 0x40_0000), |_, _| false);
        h.sort();
        assert_eq!(h.len(), 3);
    }

    #[test]
    fn a_run_fits_over_slots_freed_one_by_one() {
        // Two one-page slots freed in turn, between two views.
        let mut holes = Vec::new();
        join(&mut holes, (0x10_0000, 0x11_0000), |_, _| true);
        join(&mut holes, (0x11_0000, 0x12_0000), |_, _| true);
        assert_eq!(
            carve(&mut holes, 0x10_0000, 0x2_0000),
            Some(vec![]),
            "one hole of two pages"
        );
    }

    /// A table with one section of pages 1 to 4 and one 4-page range at
    /// `START`: a 2-page view of pages 3 and 4 at its second page, the
    /// rest holes.
    const START: u64 = 0x50_0000_0000;
    fn table() -> Physical {
        let mut views = BTreeMap::new();
        views.insert(
            START + PAGE,
            View {
                len: 2 * PAGE,
                page: 3,
                host: 4,
            },
        );
        Physical {
            next: 5,
            sections: vec![Section {
                first: 1,
                count: 4,
                handle: 0,
            }],
            ranges: vec![Range {
                start: START,
                end: START + 4 * PAGE,
                protection: 4,
                holes: vec![(START, START + PAGE), (START + 3 * PAGE, START + 4 * PAGE)],
                views,
            }],
            pools: Vec::new(),
        }
    }

    #[test]
    fn aliased_views_cover_a_page_once() {
        let mut p = table();
        let views = |count, covered, mapped| Holder::Views {
            count,
            covered: covered * PAGE,
            mapped: mapped * PAGE,
        };
        // The table's one view, of pages 3 and 4.
        assert_eq!(page_views_in(&p), views(1, 2, 2));
        let at = |slot| START + slot * PAGE;
        let view = |page, n| View {
            len: n * PAGE,
            page,
            host: 4,
        };
        // Page 4 again at a second address: an alias.
        p.ranges[0].views.insert(at(0), view(4, 1));
        assert_eq!(page_views_in(&p), views(2, 2, 3));
        // Pages 2 to 4 over both, and page 1 apart.
        p.ranges[0].views.insert(at(3), view(2, 3));
        p.ranges[0].views.insert(at(6), view(1, 1));
        assert_eq!(page_views_in(&p), views(4, 4, 7));
        // The views over pages 3 and 4 unmapped: page 4 is still viewed.
        p.ranges[0].views.remove(&(START + PAGE));
        p.ranges[0].views.remove(&at(3));
        assert_eq!(page_views_in(&p), views(2, 2, 2));
        p.ranges[0].views.clear();
        assert_eq!(page_views_in(&p), views(0, 0, 0));
    }

    #[test]
    fn a_place_is_a_hole_a_view_or_no_range() {
        let p = table();
        let hole = Place::Hole {
            start: START,
            end: START + 4 * PAGE,
            protection: 4,
        };
        assert_eq!(place_in(&p, START), hole);
        // Each page of the view, in the title's numbering (16 to a page).
        assert_eq!(place_in(&p, START + PAGE), Place::View { number: 3 * 16 });
        assert_eq!(
            place_in(&p, START + 3 * PAGE - 1),
            Place::View { number: 4 * 16 }
        );
        assert_eq!(place_in(&p, START + 3 * PAGE), hole, "past the view");
        assert_eq!(place_in(&p, START + 4 * PAGE), Place::NoRange);
        assert_eq!(place_in(&p, START - 1), Place::NoRange);
        assert_eq!(
            hole.to_string(),
            "hole of physical-page range 0x5000000000+0x40000, protection 0x4"
        );
    }

    #[test]
    fn a_pool_page_is_mapped_unmapped_or_past_the_pool() {
        let p = table();
        assert_eq!(pool_page_in(&p, START, 4, 0), PoolPage::NotMapped);
        assert_eq!(pool_page_in(&p, START, 4, 2), PoolPage::Mapped(4 * 16));
        assert_eq!(pool_page_in(&p, START, 4, 4), PoolPage::PastThePool);
        assert_eq!(pool_page_in(&p, START, 2, 2), PoolPage::PastThePool);
        // An index whose address passes the address space's end.
        let far = u64::MAX / PAGE + 1;
        assert_eq!(
            pool_page_in(&p, START, u64::MAX, far),
            PoolPage::PastThePool
        );
        assert_eq!(
            pool_page_in(&p, !(PAGE - 1), u64::MAX, 1),
            PoolPage::PastThePool
        );
    }

    #[test]
    fn a_pool_run_is_consecutive_pages_of_one_section() {
        // The pool is the table's range: pool pages 1 and 2 are pages 3
        // and 4; pool pages 0 and 3 are holes.
        let p = table();
        assert_eq!(pool_run_in(&p, START, 4, 1, 2), Ok(3));
        assert_eq!(pool_run_in(&p, START, 4, 2, 1), Ok(4), "the last mapped");
        assert_eq!(
            pool_run_in(&p, START, 3, 2, 2),
            Err(PoolRefusal::PastThePool),
            "one past the pool's end"
        );
        assert_eq!(
            pool_run_in(&p, START, u64::MAX, u64::MAX / PAGE + 1, 1),
            Err(PoolRefusal::PastThePool),
            "index times page overflows"
        );
        assert_eq!(
            pool_run_in(&p, START, u64::MAX, u64::MAX, 2),
            Err(PoolRefusal::PastThePool),
            "the index overflows"
        );
        assert_eq!(pool_run_in(&p, START, 4, 0, 2), Err(PoolRefusal::NotMapped));
        assert_eq!(pool_run_in(&p, START, 4, 2, 2), Err(PoolRefusal::NotMapped));
        // Pool pages whose pages are not consecutive.
        let mut q = table();
        let view = View {
            len: PAGE,
            page: 1,
            host: 4,
        };
        q.ranges[0].views.insert(START + 3 * PAGE, view);
        q.ranges[0].views.insert(START, view);
        assert_eq!(
            pool_run_in(&q, START, 4, 0, 2),
            Err(PoolRefusal::NotOneRun),
            "pages 1 and 3"
        );
        assert_eq!(pool_run_in(&q, START, 4, 2, 2), Err(PoolRefusal::NotOneRun));
        // Consecutive pages across two sections.
        let mut r = table();
        r.sections[0].count = 3;
        r.sections.push(Section {
            first: 4,
            count: 1,
            handle: 0,
        });
        assert_eq!(pool_run_in(&r, START, 4, 1, 2), Err(PoolRefusal::NotOneRun));
        assert_eq!(pool_run_in(&r, START, 4, 2, 1), Ok(4));
    }

    #[test]
    fn a_span_lies_inside_one_range_or_is_refused() {
        let mut p = table();
        p.ranges.push(Range {
            start: START + 4 * PAGE,
            end: START + 8 * PAGE,
            protection: 4,
            holes: vec![(START + 4 * PAGE, START + 8 * PAGE)],
            views: BTreeMap::new(),
        });
        p.ranges[1].protection = 0x2004;
        assert_eq!(range_protection_in(&p, START, 4), Some(4));
        assert_eq!(range_protection_in(&p, START + 4 * PAGE, 4), Some(0x2004));
        assert_eq!(
            range_protection_in(&p, START + 3 * PAGE, 2),
            None,
            "across two"
        );
        assert_eq!(range_protection_in(&p, START, 9), None);
        assert_eq!(
            range_protection_in(&p, u64::MAX - PAGE, 2),
            None,
            "overflows"
        );
        let (done, refused) = unmap_span_in(&mut p, START + 3 * PAGE, 2);
        assert_eq!(done, Unmapped::default());
        assert!(refused.unwrap_err().contains("not inside one"));
    }

    #[test]
    fn an_unmap_over_holes_only_is_done() {
        let mut p = table();
        let nothing = (Unmapped::default(), Ok(()));
        assert_eq!(unmap_span_in(&mut p, START, 1), nothing);
        assert_eq!(unmap_span_in(&mut p, START + 3 * PAGE, 1), nothing);
        // No pages: nothing, not the view around the address.
        assert_eq!(unmap_span_in(&mut p, START + 2 * PAGE, 0), nothing);
        assert_eq!(p.ranges[0].views.len(), 1);
    }

    #[test]
    fn an_unmap_finds_the_view_it_starts_in_or_covers_and_stops_where_one_stays() {
        // Off Windows no view unmaps: the first view the span touches is
        // the one the unmap stops at, and nothing is counted done.
        let stopped = |at, pages| {
            let mut p = table();
            let (done, why) = unmap_span_in(&mut p, at, pages);
            assert_eq!(done, Unmapped::default());
            assert_eq!(p.ranges[0].views.len(), 1, "the view stays");
            why.unwrap_err()
        };
        let at_view = format!("the view at {:#x} did not unmap", START + PAGE);
        assert_eq!(
            stopped(START + 2 * PAGE, 1),
            at_view,
            "begun before the span"
        );
        assert_eq!(stopped(START, 4), at_view, "begun inside the span");
        assert_eq!(stopped(START + PAGE, 1), at_view, "begun at the span");
    }

    #[test]
    fn a_view_that_is_not_made_leaves_its_hole() {
        // Off Windows the host makes no split and no view.
        let mut p = table();
        let holes = |p: &Physical| {
            let mut h = p.ranges[0].holes.clone();
            h.sort_unstable();
            h
        };
        let before = holes(&p);
        let why = view_run(&mut p, START, 1, 1, None).unwrap_err();
        assert!(why.starts_with("no view"), "{why}");
        assert_eq!(holes(&p), before, "a hole needing no split");
        let again = view_run(&mut p, START, 1, 1, None).unwrap_err();
        assert!(again.starts_with("no view"), "still tried: {again}");
        // A hole that needs two splits, none made: whole again.
        p.ranges[0].views.clear();
        p.ranges[0].holes = vec![(START, START + 4 * PAGE)];
        let why = view_run(&mut p, START + PAGE, 1, 1, None).unwrap_err();
        assert!(why.contains("did not split"), "{why}");
        assert_eq!(holes(&p), [(START, START + 4 * PAGE)]);
        assert!(p.ranges[0].views.is_empty());
    }

    #[test]
    fn a_registered_range_says_what_the_host_holds_over_it() {
        let p = table();
        let whole = registered_as(&p, START, START + 4 * PAGE);
        assert_eq!(
            whole,
            Registered {
                pages: 4,
                in_ranges: 4,
                mapped: 2
            }
        );
        // Half over the range, starting on the view's second page.
        let half = registered_as(&p, START + 2 * PAGE, START + 6 * PAGE);
        assert_eq!((half.in_ranges, half.mapped), (2, 1));
        let none = registered_as(&p, 0x10_0000, 0x30_0000);
        assert_eq!((none.pages, none.in_ranges, none.mapped), (0x20, 0, 0));
        assert_eq!(
            whole.to_string(),
            "4 of 4 pages in physical-page ranges, 2 mapped"
        );
    }

    #[test]
    fn a_registration_that_makes_no_range_is_refused() {
        assert_eq!(span(0, 1), Err("the address is null".into()));
        assert!(span(START + 0x1000, 1).unwrap_err().contains("not 64 KiB"));
        assert_eq!(span(START, 0), Err("no pages".into()));
        assert!(span(START, u64::MAX / PAGE + 1).is_err(), "bytes overflow");
        let last = !(PAGE - 1);
        assert!(span(last, 1).is_err(), "the end overflows");
        assert_eq!(span(last - PAGE, 1), Ok(last));
        // A refused one is not kept.
        assert!(register(0, 1).is_err());
        assert!(!registered(0, 1));
    }

    #[test]
    fn a_registration_is_kept_once() {
        // An address no other test uses.
        const POOL: u64 = 0x61_0000_0000;
        assert!(!registered(POOL, 3));
        assert_eq!(register(POOL, 3).map(|r| r.pages), Ok(3));
        assert_eq!(register(POOL, 3).map(|r| r.pages), Ok(3));
        assert!(registered(POOL, 3));
        assert!(!registered(POOL, 4), "another size");
        let kept = physical().pools.iter().filter(|&&r| r == (POOL, 3)).count();
        assert_eq!(kept, 1);
    }

    #[test]
    fn registrations_are_kept_up_to_the_cap() {
        let mut pools = Vec::new();
        for i in 0..POOLS_MAX as u64 {
            assert_eq!(keep(&mut pools, (i * PAGE, 1)), Ok(()));
        }
        assert_eq!(keep(&mut pools, (0, 1)), Ok(()), "a kept one again");
        let refused = keep(&mut pools, (POOLS_MAX as u64 * PAGE, 1));
        assert_eq!(refused, Err("64 ranges are registered already".into()));
        assert_eq!(pools.len(), POOLS_MAX);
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
        // Each place names the title's number of the page mapped there.
        let at = |a: *mut c_void, pages: u64| a as u64 + pages * PAGE + 0x1000;
        assert_eq!(place(at(base, 0)), Place::View { number: pages[3] });
        let named = [pages[1], pages[2], pages[0]].map(|number| Place::View { number });
        assert_eq!([0, 1, 2].map(|i| place(at(second, i))), named);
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
    fn on_windows_a_run_maps_over_two_slots_unmapped_one_by_one() {
        // MEM_LARGE_PAGES | MEM_PHYSICAL | MEM_RESERVE: the host's own
        // placeholder over three pages.
        let at = super::super::xmem::virtual_alloc_for_test(
            std::ptr::null_mut(),
            3 << 16,
            0x2040_2000,
            0x23,
            0x4,
        );
        assert!(!at.is_null());
        let base = at as u64;
        let mut n = 2;
        let mut pages = [0u64; 2];
        assert_eq!(allocate(0x380, &mut n, pages.as_mut_ptr()), 1);
        let slots = [base, base + PAGE];
        assert_eq!(map_scatter(slots.as_ptr(), 2, pages.as_ptr()), 1);
        // SAFETY: two mapped read-write pages.
        unsafe {
            *(base as *mut u64) = 5;
            *((base + PAGE) as *mut u64) = 6;
        }
        assert_eq!(map_scatter(slots.as_ptr(), 1, [0].as_ptr()), 1);
        assert_eq!(map_scatter(slots[1..].as_ptr(), 1, [0].as_ptr()), 1);
        // One view over both freed slots: their holes were joined.
        assert_eq!(map(at, 2, pages.as_ptr()), at);
        // SAFETY: the two pages mapped again, in the same order.
        unsafe {
            assert_eq!(*(base as *const u64), 5);
            assert_eq!(*((base + PAGE) as *const u64), 6);
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_pool_pages_map_at_a_second_address_and_unmap_in_part() {
        // Two host placeholder ranges (MEM_LARGE_PAGES | MEM_PHYSICAL |
        // MEM_RESERVE): a read-write pool and a range the CPU may not touch.
        let reserve = |protection| {
            super::super::xmem::virtual_alloc_for_test(
                std::ptr::null_mut(),
                4 << 16,
                0x2040_2000,
                0x23,
                protection,
            ) as u64
        };
        let (pool, gpu) = (reserve(0x4), reserve(0x2001));
        assert!(pool != 0 && gpu != 0);
        let mut n = 4;
        let mut pages = [0u64; 4];
        assert_eq!(allocate(0x380, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(
            map(pool as *mut c_void, 4, pages.as_ptr()),
            pool as *mut c_void
        );
        let read = |at: u64| {
            // SAFETY: a mapped page, read by the test that mapped it.
            unsafe { *(at as *const u64) }
        };
        for i in 1..4 {
            // SAFETY: the pool's read-write pages.
            unsafe { *((pool + i * PAGE) as *mut u64) = 10 + i };
        }
        let mut table = lock();
        let first = table.pool_run(pool, 4, 1, 3).unwrap();
        assert_eq!(
            table.map_pages(gpu, first, 3),
            Ok(true),
            "read-write host view"
        );
        // The same memory at both addresses.
        assert_eq!([0, 1, 2].map(|i| read(gpu + i * PAGE)), [11, 12, 13]);
        // Its middle page unmapped: the rest mapped again, same bytes.
        let middle = table.unmap_span(gpu + PAGE, 1);
        assert_eq!(
            middle,
            (
                Unmapped {
                    views: 1,
                    pages: 1,
                    remade: 2,
                    widened: 2
                },
                Ok(())
            )
        );
        assert_eq!([read(gpu), read(gpu + 2 * PAGE)], [11, 13]);
        // All of it unmapped, then mapped again as one longer run over the
        // joined holes.
        let (all, made) = table.unmap_span(gpu, 4);
        assert_eq!((all.views, made), (2, Ok(())));
        assert_eq!(table.map_pages(gpu, first - 1, 4), Ok(true));
        assert_eq!([1, 2, 3].map(|i| read(gpu + i * PAGE)), [11, 12, 13]);
    }

    #[test]
    fn a_view_tells_its_page_and_whether_the_cpu_may_write_it() {
        let view = |host| View {
            len: 2 * PAGE,
            page: 9,
            host,
        };
        let told = pool_view(START, view(READ_WRITE), 0x404);
        assert_eq!(
            told,
            PoolView {
                at: START,
                len: 2 * PAGE,
                page: 9,
                writable: true,
                gpu_visible: false,
            }
        );
        // Only the base protection decides: write-combined read-write is
        // writable; read-only is not.
        assert!(pool_view(START, view(0x404), 0x404).writable);
        assert!(!pool_view(START, view(0x02), 0x404).writable);
        assert!(pool_view(START, view(0x02), 0x2_2004).gpu_visible);
    }

    /// Keeps what the host tells the GPU of its physical pages.
    #[cfg(windows)]
    #[derive(Debug, Default)]
    struct Told {
        sections: Mutex<Vec<pool::Section>>,
        views: Mutex<Vec<PoolView>>,
        written: Mutex<Vec<(u64, u64, u64)>>,
    }

    #[cfg(windows)]
    impl anaconda_memory::GpuMemory for Told {
        fn commit(&self, _: u64, _: u64) -> Result<(), String> {
            Ok(())
        }

        fn pool_section(&self, section: pool::Section) {
            self.sections.lock().unwrap().push(section);
        }

        fn pool_view(&self, view: PoolView) -> Result<(), String> {
            self.views.lock().unwrap().push(view);
            Ok(())
        }

        fn pool_written(&self, page: u64, offset: u64, len: u64) {
            self.written.lock().unwrap().push((page, offset, len));
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_sections_views_and_host_writes_are_told_to_the_gpu() {
        use anaconda_measure::HatchTally;
        use anaconda_native::{with_current, RunContext};
        use std::sync::Arc;
        let told = Arc::new(Told::default());
        let run = RunContext::new(0, Arc::new(HatchTally::new()), Some(told.clone()));
        with_current(&run, || {
            // A read-write pool range the GPU cannot see and a GPU-visible
            // one (MEM_LARGE_PAGES | MEM_PHYSICAL | MEM_RESERVE).
            let reserve = |protection| {
                super::super::xmem::virtual_alloc_for_test(
                    std::ptr::null_mut(),
                    2 << 16,
                    0x2040_2000,
                    0x23,
                    protection,
                ) as u64
            };
            let (cpu, gpu) = (reserve(READ_WRITE), reserve(0x2_2004));
            assert!(cpu != 0 && gpu != 0);
            let mut n = 2;
            let mut numbers = [0u64; 2];
            assert_eq!(allocate(0x380, &mut n, numbers.as_mut_ptr()), 1);
            let first = numbers[0] / FRAMES_PER_PAGE;
            let section = *told.sections.lock().unwrap().last().unwrap();
            assert_eq!((section.first, section.pages), (first, 2));
            assert_eq!(
                map(cpu as *mut c_void, 2, numbers.as_ptr()),
                cpu as *mut c_void
            );
            let mut table = lock();
            // Read-write over a read-write range: no access widened.
            assert_eq!(table.map_pages(gpu, first, 2), Ok(false));
            let view = |at, len, page, gpu_visible| PoolView {
                at,
                len,
                page,
                writable: true,
                gpu_visible,
            };
            assert_eq!(
                *told.views.lock().unwrap(),
                [
                    view(cpu, 2 * PAGE, first, false),
                    view(gpu, 2 * PAGE, first, true)
                ]
            );
            // The first page unmapped: the second, remade, is told again.
            let (unmapped, remade) = table.unmap_span(gpu, 1);
            assert_eq!((unmapped.remade, remade), (1, Ok(())));
            drop(table);
            assert_eq!(
                told.views.lock().unwrap().last(),
                Some(&view(gpu + PAGE, PAGE, first + 1, true))
            );
            // A host write tells each piece written, by page.
            assert!(write_pages(numbers.as_ptr(), PAGE - 1, &[1, 2, 3]));
            assert_eq!(
                *told.written.lock().unwrap(),
                [(first, PAGE - 1, 1), (first + 1, 0, 2)]
            );
            // A piece no allocation holds is not told.
            assert!(!write_pages([0u64, 7].as_ptr(), 0, &[1]));
            assert_eq!(told.written.lock().unwrap().len(), 2);
        });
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
