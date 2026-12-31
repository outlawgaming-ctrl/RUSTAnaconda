//! The console's virtual memory calls, served with the host's (§5 step 1,
//! host functions; step 2 makes the GPU's part real). The title reserves
//! its GPU address ranges and commits its memory pools at start-up:
//! `D3D12ConfigureVirtualMemoryX`, then `XMemVirtualAlloc`.
//!
//! The console's flags beyond the host's are dropped: large pages
//! (address space on the console, a privilege on the PC), physical memory
//! and the graphics protections. A commit the GPU sees goes to the run's
//! GPU memory (§2.1), which opens it in place; one it cannot take, or a
//! run with no GPU, is counted as `Hatch::GpuMemoryNotTracked`. The
//! kernel's `VirtualFree` is served here too, so that memory lets go of
//! what the title frees before the host frees it.

use anaconda_loader::imports::{slots, ImportDll};
use anaconda_measure::Hatch;
use anaconda_memory::homes::{
    wanted, HomeKept, Wanted, GRAPHICS_PROTECTION, MEM_COMMIT, MEM_PHYSICAL, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, PAGE_WRITECOMBINE,
};
use anaconda_memory::pool::PoolView;
use anaconda_memory::sections::{run_sections, Placed};
use anaconda_memory::GpuMemory;
use anaconda_native::{with_run, HostTable, RunContext};
use anaconda_watch::MEM_WRITE_WATCH;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Mutex;

/// With `MEM_PHYSICAL` (served by `physical`), the range takes the
/// title's placeholder; without it the host reserves one.
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// `MEM_RELEASE`: a free gives back a whole allocation.
const MEM_RELEASE: u32 = 0x8000;
/// `MEM_PRESERVE_PLACEHOLDER`: with `MEM_RELEASE`, a free only splits a
/// placeholder, and no pages go.
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
/// `MEM_COMMIT`, `MEM_RESERVE`, `MEM_RESERVE_PLACEHOLDER` and
/// `MEM_TOP_DOWN`: the allocation types the host takes as the console
/// means them.
const HOST_ALLOCATION: u32 = MEM_COMMIT | MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | 0x10_0000;
/// The base page protections (`PAGE_NOACCESS` to `PAGE_EXECUTE_WRITECOPY`)
/// and `PAGE_GUARD`, `PAGE_NOCACHE` and `PAGE_WRITECOMBINE`.
const HOST_PROTECTION: u32 = 0x7ff;

/// The host's allocation type and protection for the console's.
fn host_flags(allocation: u32, protection: u32) -> (u32, u32) {
    (allocation & HOST_ALLOCATION, protection & HOST_PROTECTION)
}

/// The host allocation type `allocation`, write-watched when `on` and it
/// reserves: not a placeholder, which `VirtualAlloc2` makes and the OS
/// does not watch.
// shortcut: every title reserve is watched while twins are on, whether
// or not the GPU reads it, as a reserve committed later with a graphics
// protection must have had the flag at the reserve; a region never read
// by a draw is never reset, so it costs nothing more. Narrow it if a run
// shows otherwise.
fn watched(allocation: u32, on: bool) -> u32 {
    let reserve = allocation & MEM_RESERVE != 0 && allocation & MEM_RESERVE_PLACEHOLDER == 0;
    if on && reserve {
        allocation | MEM_WRITE_WATCH
    } else {
        allocation
    }
}

/// Whether the run's GPU asks for write-watched reserves.
fn watches_writes() -> bool {
    with_run(|r| r.gpu().is_some_and(|gpu| gpu.watches_writes())).unwrap_or(false)
}

/// Whether memory with `protection` is GPU visible on the console.
pub(crate) fn gpu_visible(protection: u32) -> bool {
    protection & GRAPHICS_PROTECTION != 0
}

/// Whether a request is a GPU-visible reserve at no address (`unplaced`)
/// that commits nothing and is no placeholder: host-placed memory the
/// title commits later in parts.
fn host_reserve_only(unplaced: bool, allocation: u32, protection: u32) -> bool {
    unplaced
        && gpu_visible(protection)
        && allocation & MEM_RESERVE != 0
        && allocation & (MEM_COMMIT | MEM_RESERVE_PLACEHOLDER) == 0
}

/// `XMemVirtualAlloc(address, size, allocation, attributes, protection)`.
/// The attributes (the allocating component and its memory type) only
/// matter to step 2.
extern "win64" fn x_mem_virtual_alloc(
    address: *mut c_void,
    size: usize,
    allocation: u32,
    _attributes: u64,
    protection: u32,
) -> *mut c_void {
    // With MEM_COMMIT the console gives usable memory (run 36's static
    // initialiser): a plain commit below.
    if allocation & MEM_PHYSICAL != 0 && allocation & MEM_COMMIT == 0 {
        let at = if allocation & MEM_REPLACE_PLACEHOLDER != 0 {
            address
        } else {
            // PAGE_NOACCESS, as a placeholder must be.
            os::virtual_alloc(address, size, 0x2000 | MEM_RESERVE_PLACEHOLDER, 1)
        };
        return super::physical::reserve(at, size, protection);
    }
    let homed = with_run(|r| home(r, address as u64, size as u64, allocation, protection));
    if let Some(at) = homed.flatten() {
        return at as *mut c_void;
    }
    let gpu = gpu_visible(protection) && allocation & MEM_COMMIT != 0;
    let write_combined = protection & PAGE_WRITECOMBINE != 0;
    let host_reserve_only = host_reserve_only(address.is_null(), allocation, protection);
    let (allocation, protection) = host_flags(allocation, protection);
    let allocation = watched(
        allocation,
        allocation & MEM_RESERVE != 0 && watches_writes(),
    );
    let mut memory = os::virtual_alloc(address, size, allocation, protection);
    if memory.is_null() && allocation & MEM_WRITE_WATCH != 0 {
        // As the switch-off path would make it: its regions keep the
        // in-place path, counted when drawn.
        eprintln!(
            "[xmem] a write-watched reserve of {size:#x} bytes refused; made without the watch"
        );
        with_run(|r| r.hatches.add(Hatch::TwinReserveUnwatched));
        memory = os::virtual_alloc(address, size, allocation & !MEM_WRITE_WATCH, protection);
    }
    if gpu && !memory.is_null() {
        let placed = if address.is_null() {
            Placed::ByHost
        } else {
            Placed::ByTitle
        };
        run_sections().committed(memory as u64, size as u64, placed, write_combined);
        with_run(|r| track(r, memory as u64, size as u64));
    }
    if host_reserve_only && !memory.is_null() {
        run_sections().reserved_by_host(size as u64);
    }
    title_allocated(memory);
    memory
}

/// The answer to an `XMemVirtualAlloc` that `run`'s GPU serves from card
/// memory (docs/shader-draw-form.md §12.4 step 67.6), before any OS call:
/// a request inside a home (committed for its life, so a commit there
/// answers its address and anything else 0, as the OS answers for memory
/// it did not allocate), or a new home. `None` sends the request to the OS
/// as before; a wanted home refused is counted by its reason.
fn home(run: &RunContext, address: u64, len: u64, allocation: u32, protection: u32) -> Option<u64> {
    let gpu = run.gpu()?;
    if address != 0 && gpu.homed(address) {
        let inside = gpu.region(address).is_some_and(|(base, home_len)| {
            len != 0
                && address
                    .checked_add(len)
                    .is_some_and(|end| end <= base + home_len)
        });
        return Some(if inside && allocation & MEM_COMMIT != 0 {
            address
        } else {
            0
        });
    }
    match wanted(address, len, allocation, protection) {
        Wanted::No => None,
        Wanted::NotDeclared => {
            if gpu.homes_memory() {
                run.hatches.add(Hatch::UploadHomeNotDeclared);
            }
            None
        }
        Wanted::Home => match gpu.allocate(len)? {
            Ok(at) => {
                run_sections().committed(at, len, Placed::ByHost, true);
                Some(at)
            }
            Err(why) => {
                run.hatches.add(match why {
                    HomeKept::NotAvailable => Hatch::UploadHomeNotAvailable,
                    HomeKept::Spilled => Hatch::UploadHomeSpilled,
                });
                None
            }
        },
    }
}

/// `XMemAlloc(size, attributes)`: zeroed, committed read-write host memory,
/// or null as the console answers when it has none. The title checks for
/// null at one of its three call sites and writes straight in at the
/// others (run 50: the audio set-up's 0x60000 bytes, then 0x1e00000 or
/// 0xa00000, and 0x80).
// shortcut: whole 64 KiB-aligned host allocations, and the attributes
// (allocator id, memory type, alignment) dropped; decode them and pool
// small blocks once a run shows many small or GPU-visible requests.
extern "win64" fn x_mem_alloc(size: usize, attributes: u64) -> *mut c_void {
    // MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE.
    let memory = os::virtual_alloc(std::ptr::null_mut(), size.max(1), 0x3000, 0x04);
    if memory.is_null() {
        eprintln!("[xmem] XMemAlloc of {size:#x} bytes, attributes {attributes:#x}, refused");
    }
    title_allocated(memory);
    memory
}

/// `XMemFree(address, attributes)`: releases what `x_mem_alloc` gave.
extern "win64" fn x_mem_free(address: *mut c_void, _attributes: u64) {
    if !address.is_null() && os::virtual_free(address, 0, MEM_RELEASE) != 0 {
        title_released(address as u64);
    }
}

/// The kernel's `VirtualFree(address, size, free_type)`: the host's,
/// through the run's GPU memory (§2.1), so no heap stays open over freed
/// pages.
extern "win64" fn virtual_free(address: *mut c_void, size: usize, free_type: u32) -> i32 {
    let host = || os::virtual_free(address, size, free_type) != 0;
    // With MEM_PRESERVE_PLACEHOLDER a free only splits a placeholder: no
    // pages go.
    let freed = if free_type & MEM_PRESERVE_PLACEHOLDER != 0 {
        host()
    } else {
        let len = with_run(|r| home_free_len(r, address as u64, size as u64, free_type));
        match len.unwrap_or(Some(size as u64)) {
            Some(len) => free(address as u64, len, host),
            None => false,
        }
    };
    if freed && free_type & MEM_RELEASE != 0 && free_type & MEM_PRESERVE_PLACEHOLDER == 0 {
        title_released(address as u64);
    }
    i32::from(freed)
}

/// The length a `VirtualFree` of `size` bytes at `address` with
/// `free_type` frees, as `GpuMemory::release` takes it (0: a release of
/// the whole allocation), or `None` when the OS would refuse it. Only a
/// home needs this, as no host free sees it: a decommit of size 0 at its
/// base is of all of it, and a release names no size.
fn home_free_len(run: &RunContext, address: u64, size: u64, free_type: u32) -> Option<u64> {
    let Some(gpu) = run.gpu().filter(|g| g.homed(address)) else {
        return Some(size);
    };
    match (free_type & MEM_RELEASE != 0, size) {
        (true, 0) => Some(0),
        (true, _) => None,
        (false, 0) => gpu
            .region(address)
            .filter(|&(base, _)| base == address)
            .map(|(_, len)| len),
        (false, size) => Some(size),
    }
}

/// Addresses `XMemVirtualAlloc` and `XMemAlloc` gave the title, kept only
/// while the pool touch census is on (docs/shader-draw-form.md §12.4 step
/// 67.9), so its line can split the process's private commit into the
/// title's and the rest. An address inside an allocation stands for it.
/// A lower bound: the title's own calls to the kernel's `VirtualAlloc`
/// (not hooked), allocations served by a home, its C runtime heap and its
/// image are not here.
// shortcut: one set for the process, as the census is one.
static TITLE_ALLOCATIONS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

/// Keeps `memory`, an allocation the title was given, while the census is
/// on: one branch when it is off.
fn title_allocated(memory: *mut c_void) {
    if super::physical::census_on() && !memory.is_null() {
        let mut held = TITLE_ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
        held.insert(memory as u64);
    }
}

/// Forgets the allocation at `address`, which the title released, while
/// the census is on.
fn title_released(address: u64) {
    if super::physical::census_on() {
        let mut held = TITLE_ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
        held.remove(&address);
    }
}

/// The title's private commit: the committed private bytes of every live
/// allocation it was given, and how many there are; `None` while a title
/// thread holds the set. Addresses kept are folded into their allocation's
/// base, and ones no allocation holds any more are dropped; one the title
/// released meanwhile stays released.
pub(crate) fn title_commit() -> Option<(u64, u64)> {
    let kept = anaconda_memory::if_free(&TITLE_ALLOCATIONS, BTreeSet::clone)?;
    let found: Vec<(u64, Option<u64>)> =
        kept.iter().map(|&a| (a, os::allocation_base(a))).collect();
    let bases: BTreeSet<u64> = found.iter().filter_map(|&(_, base)| base).collect();
    let bytes = bases.iter().map(|&base| os::private_commit(base)).sum();
    if let Ok(mut held) = TITLE_ALLOCATIONS.try_lock() {
        fold(&mut held, &found);
    }
    Some((bytes, bases.len() as u64))
}

/// Replaces each address of `found` still in `held` by its allocation's
/// base, or drops it when it has none; an address no longer held was
/// released after it was read, so its base is not put back.
fn fold(held: &mut BTreeSet<u64>, found: &[(u64, Option<u64>)]) {
    for &(address, base) in found {
        if held.remove(&address) {
            held.extend(base);
        }
    }
}

/// Whether the import `name` (`dll!function`) is the kernel's
/// `VirtualFree`, from the kernel or one of its API sets.
fn is_virtual_free(name: &str) -> bool {
    name.split_once('!').is_some_and(|(dll, function)| {
        function == "VirtualFree" && super::host_dll(dll) == Some("kernel32.dll")
    })
}

/// Hands a GPU-visible commit to the run's GPU memory; counts it when the
/// run has none or it is refused.
pub(crate) fn track(run: &RunContext, address: u64, len: u64) {
    tell(run, address, len, |gpu| gpu.commit(address, len));
}

/// Hands a view of the title's physical pages to the run's GPU memory
/// (`GpuMemory::pool_view`, step 67.10); counts a GPU-visible one when the
/// run has no GPU memory, and any the GPU refuses.
pub(crate) fn track_view(run: &RunContext, view: PoolView) {
    if run.gpu().is_none() && !view.gpu_visible {
        return;
    }
    tell(run, view.at, view.len, |gpu| gpu.pool_view(view));
}

/// Tells the run's GPU memory of the `len` bytes at `address` with `told`;
/// counts it when the run has none or it is refused.
fn tell(
    run: &RunContext,
    address: u64,
    len: u64,
    told: impl FnOnce(&dyn GpuMemory) -> Result<(), String>,
) {
    let refused = match run.gpu() {
        None => return run.hatches.add(Hatch::GpuMemoryNotTracked),
        Some(gpu) => told(gpu),
    };
    if let Err(e) = refused {
        eprintln!("GPU memory: {len:#x} bytes at {address:#x} not tracked: {e}");
        run.hatches.add(Hatch::GpuMemoryNotTracked);
    }
}

/// Frees title memory with `host`, the host's free of the `len` bytes at
/// `address` (0: the whole allocation there), through this thread's run's
/// GPU memory if it has one, and says whether they were freed.
pub(crate) fn free(address: u64, len: u64, host: impl FnOnce() -> bool) -> bool {
    let mut host = Some(host);
    let mut once = || host.take().is_some_and(|f| f());
    with_run(|r| release(r, address, len, &mut once)).unwrap_or_else(once)
}

/// Frees title memory with `host` through `run`'s GPU memory, which lets
/// go of the pages around it (`GpuMemory::release`), or straight when the
/// run has none.
fn release(run: &RunContext, address: u64, len: u64, host: &mut dyn FnMut() -> bool) -> bool {
    match run.gpu() {
        Some(gpu) => {
            // A decommit of a home keeps its card memory, zeroed.
            let decommit = len != 0 && gpu.homed(address);
            let freed = gpu.release(address, len, host);
            if freed && decommit {
                run.hatches.add(Hatch::UploadHomeDecommitKept);
            }
            freed
        }
        None => host(),
    }
}

/// The GPU virtual memory layout: accepted with `S_OK`, as there is no GPU
/// address space to lay out yet; counted.
extern "win64" fn d3d12_configure_virtual_memory_x(_config: *const c_void) -> i32 {
    with_run(|r| r.hatches.add(Hatch::GpuMemoryNotTracked));
    0
}

#[cfg(windows)]
mod os {
    use super::MEM_RESERVE_PLACEHOLDER;
    use std::ffi::c_void;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION,
        MEM_COMMIT, MEM_FREE, MEM_PRIVATE, PAGE_PROTECTION_FLAGS,
    };

    /// The base of the allocation that holds `address`, or `None` when none
    /// does.
    pub(super) fn allocation_base(address: u64) -> Option<u64> {
        // SAFETY: zeroes are a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of_val(&info);
        // SAFETY: a query only, into a buffer of `size` bytes.
        let got = unsafe { VirtualQuery(address as *const c_void, &mut info, size) };
        (got != 0 && info.State != MEM_FREE).then_some(info.AllocationBase as u64)
    }

    /// The committed private bytes of the allocation at `base`, region by
    /// region.
    pub(super) fn private_commit(base: u64) -> u64 {
        let mut at = base;
        let mut bytes = 0;
        loop {
            // SAFETY: as in `allocation_base`.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of_val(&info);
            // SAFETY: as in `allocation_base`.
            let got = unsafe { VirtualQuery(at as *const c_void, &mut info, size) };
            if got == 0 || info.AllocationBase as u64 != base || info.RegionSize == 0 {
                return bytes;
            }
            if info.State == MEM_COMMIT && info.Type == MEM_PRIVATE {
                bytes += info.RegionSize as u64;
            }
            at = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
        }
    }

    /// The host's `VirtualFree`, as the title asks it.
    pub(super) fn virtual_free(address: *mut c_void, size: usize, free_type: u32) -> i32 {
        // SAFETY: the title's own request on its own memory; the host
        // refuses a bad one with `FALSE`, as the console does.
        unsafe { VirtualFree(address, size, free_type) }
    }

    pub(super) fn virtual_alloc(
        address: *mut c_void,
        size: usize,
        allocation: u32,
        protection: u32,
    ) -> *mut c_void {
        if allocation & MEM_RESERVE_PLACEHOLDER != 0 {
            // SAFETY: as below; only `VirtualAlloc2` makes placeholders.
            return unsafe {
                VirtualAlloc2(
                    std::ptr::null_mut(),
                    address,
                    size,
                    allocation,
                    protection,
                    std::ptr::null_mut(),
                    0,
                )
            };
        }
        // SAFETY: the title's own request, with only flags the host takes;
        // the host refuses a bad one by returning null, as the console does.
        unsafe {
            VirtualAlloc(
                address,
                size,
                allocation,
                protection as PAGE_PROTECTION_FLAGS,
            )
        }
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::c_void;

    /// Titles run only on Windows.
    pub(super) fn virtual_alloc(_: *mut c_void, _: usize, _: u32, _: u32) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn virtual_free(_: *mut c_void, _: usize, _: u32) -> i32 {
        0
    }

    pub(super) fn allocation_base(_: u64) -> Option<u64> {
        None
    }

    pub(super) fn private_commit(_: u64) -> u64 {
        0
    }
}

const OWN: &[(&str, *const c_void)] = &[
    ("xmem.dll!XMemAlloc", x_mem_alloc as *const c_void),
    ("xmem.dll!XMemFree", x_mem_free as *const c_void),
    (
        "xmem.dll!XMemVirtualAlloc",
        x_mem_virtual_alloc as *const c_void,
    ),
    (
        "d3d12_xs.dll!D3D12ConfigureVirtualMemoryX",
        d3d12_configure_virtual_memory_x as *const c_void,
    ),
];

/// The host function for the import `name` (`dll!function`), if it is one
/// of these.
fn own(name: &str) -> Option<*const c_void> {
    let listed = OWN.iter().chain(super::physical::OWN);
    let listed = listed
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, f)| f);
    listed.or_else(|| is_virtual_free(name).then_some(virtual_free as *const c_void))
}

/// Serves each import of `dlls` that is one of these.
pub(crate) fn serve<'a>(table: &mut HostTable, dlls: impl IntoIterator<Item = &'a ImportDll>) {
    for slot in slots(dlls) {
        if let Some(f) = own(&slot.name) {
            // SAFETY: each has the console function's signature, takes at
            // most one stack argument and lives as long as the program.
            unsafe { table.insert(&slot.name, f.cast()) };
        }
    }
}

/// `XMemVirtualAlloc`, for other modules' tests.
#[cfg(all(test, windows))]
pub(crate) fn virtual_alloc_for_test(
    address: *mut c_void,
    size: usize,
    allocation: u32,
    attributes: u64,
    protection: u32,
) -> *mut c_void {
    x_mem_virtual_alloc(address, size, allocation, attributes, protection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_measure::HatchTally;
    use anaconda_memory::GpuMemory;
    use std::sync::Arc;

    #[test]
    fn a_fold_puts_back_no_base_of_an_address_released_meanwhile() {
        let mut held = BTreeSet::from([0x10_1000, 0x20_0000]);
        // 0x30_0000 was released after the copy; 0x20_0000 is gone.
        let found = [
            (0x10_1000, Some(0x10_0000)),
            (0x20_0000, None),
            (0x30_0000, Some(0x30_0000)),
        ];
        fold(&mut held, &found);
        assert_eq!(held, BTreeSet::from([0x10_0000]));
    }

    #[test]
    fn the_title_s_start_up_requests_keep_only_host_flags() {
        // A physical, large-page reserve with no CPU or GPU access.
        assert_eq!(host_flags(0x2040_2000, 0x801), (0x2000, 0x01));
        // A large-page commit, read-write, GPU read-write and coherent.
        assert_eq!(host_flags(0x2000_3000, 0x2_2004), (0x3000, 0x04));
        // Write-combined stays, as the host honours it.
        assert_eq!(host_flags(0x2000_3000, 0x2404), (0x3000, 0x404));
        // A placeholder reserve keeps its placeholder flag.
        assert_eq!(host_flags(0x4_2000, 1), (0x4_2000, 1));
    }

    #[test]
    fn only_a_plain_reserve_is_write_watched_and_only_when_asked() {
        // A reserve and commit, read-write.
        assert_eq!(watched(0x3000, true), 0x20_3000);
        assert_eq!(watched(0x3000, false), 0x3000, "twins off");
        // A commit alone: the flag goes on the reserve only.
        assert_eq!(watched(0x1000, true), 0x1000);
        // A placeholder reserve, which the OS does not watch.
        assert_eq!(watched(0x4_2000, true), 0x4_2000);
    }

    #[test]
    fn only_a_gpu_visible_plain_reserve_at_no_address_counts_as_reserve_only() {
        assert!(host_reserve_only(true, 0x2000, 0x2_2004));
        assert!(!host_reserve_only(false, 0x2000, 0x2_2004), "placed");
        assert!(!host_reserve_only(true, 0x3000, 0x2_2004), "commits");
        assert!(!host_reserve_only(true, 0x1000, 0x2_2004), "commit only");
        assert!(!host_reserve_only(true, 0x4_2000, 0x2_2004), "placeholder");
        assert!(!host_reserve_only(true, 0x2000, 0x04), "not GPU-visible");
    }

    #[test]
    fn graphics_protection_marks_gpu_memory() {
        assert!(gpu_visible(0x801));
        assert!(gpu_visible(0x2_2004));
        assert!(!gpu_visible(0x404));
        assert_eq!(d3d12_configure_virtual_memory_x(std::ptr::null()), 0);
    }

    /// Takes commits below `limit`, refuses the rest, and keeps the
    /// releases it is told of.
    #[derive(Debug)]
    struct Below(
        u64,
        std::sync::Mutex<Vec<(u64, u64)>>,
        std::sync::Mutex<Vec<(u64, u64)>>,
    );

    impl GpuMemory for Below {
        fn commit(&self, address: u64, len: u64) -> Result<(), String> {
            if address >= self.0 {
                return Err("too high".into());
            }
            self.1.lock().unwrap().push((address, len));
            Ok(())
        }

        fn release(&self, address: u64, len: u64, free: &mut dyn FnMut() -> bool) -> bool {
            self.2.lock().unwrap().push((address, len));
            free()
        }
    }

    /// Homes memory as a fake card: hands out `next` while it holds
    /// fewer than `room` homes, then refuses with `refusal`.
    #[derive(Debug)]
    struct Homes {
        on: bool,
        room: usize,
        refusal: HomeKept,
        made: std::sync::Mutex<Vec<u64>>,
    }

    /// A fake home's address and its bytes.
    const HOME_AT: u64 = 0x7000_0000;
    const HOME_BYTES: u64 = 0x2_0000;
    /// A write-combined, GPU-visible protection and a coherent one.
    const WRITE_COMBINED: u32 = 0x2_0404;
    const COHERENT: u32 = 0x2_2004;

    impl Homes {
        fn new(on: bool, room: usize, refusal: HomeKept) -> Homes {
            Homes {
                on,
                room,
                refusal,
                made: Default::default(),
            }
        }
    }

    impl GpuMemory for Homes {
        fn commit(&self, _: u64, _: u64) -> Result<(), String> {
            Ok(())
        }

        fn allocate(&self, _: u64) -> Option<Result<u64, HomeKept>> {
            if !self.on {
                return None;
            }
            let mut made = self.made.lock().unwrap();
            if made.len() >= self.room {
                return Some(Err(self.refusal));
            }
            let at = HOME_AT + made.len() as u64 * HOME_BYTES;
            made.push(at);
            Some(Ok(at))
        }

        fn homes_memory(&self) -> bool {
            self.on
        }

        fn homed(&self, address: u64) -> bool {
            let made = self.made.lock().unwrap();
            made.iter()
                .any(|&at| (at..at + HOME_BYTES).contains(&address))
        }

        fn region(&self, address: u64) -> Option<(u64, u64)> {
            let made = self.made.lock().unwrap();
            made.iter()
                .find(|&&at| (at..at + HOME_BYTES).contains(&address))
                .map(|&at| (at, HOME_BYTES))
        }

        fn release(&self, _: u64, _: u64, _: &mut dyn FnMut() -> bool) -> bool {
            true
        }
    }

    #[test]
    fn a_wanted_home_is_made_by_the_gpu_or_counted_by_why_not() {
        let hatches = Arc::new(HatchTally::new());
        let gpu = Arc::new(Homes::new(true, 1, HomeKept::Spilled));
        let run = RunContext::new(0, Arc::clone(&hatches), Some(gpu.clone()));
        let before = run_sections().line(None);
        assert_eq!(home(&run, 0, 0x1000, 0x3000, WRITE_COMBINED), Some(HOME_AT));
        assert_ne!(run_sections().line(None), before, "counted host-placed");
        // The second: no room, so the OS's, counted once.
        assert_eq!(home(&run, 0, 0x1000, 0x3000, WRITE_COMBINED), None);
        assert_eq!(hatches.get(Hatch::UploadHomeSpilled), 1);
        // Not write-combined: kept in system RAM, counted.
        assert_eq!(home(&run, 0, 0x1000, 0x3000, COHERENT), None);
        assert_eq!(hatches.get(Hatch::UploadHomeNotDeclared), 1);
        // Not a home's shape: nothing asked, nothing counted.
        assert_eq!(home(&run, 0, 0x1000, 0x2000, WRITE_COMBINED), None);
        assert_eq!(gpu.made.lock().unwrap().len(), 1);
        // Inside a home: a commit answers its address, a reserve none.
        assert_eq!(
            home(&run, HOME_AT + 0x1000, 0x1000, 0x1000, COHERENT),
            Some(HOME_AT + 0x1000)
        );
        assert_eq!(home(&run, HOME_AT, 0x1000, 0x2000, COHERENT), Some(0));
        assert_eq!(
            home(&run, HOME_AT + 0x1000, HOME_BYTES, 0x1000, COHERENT),
            Some(0),
            "past the home's end"
        );
        // The free type: a decommit of size 0 at the base is of all of it;
        // inside it, or a release with a size, the OS refuses.
        assert_eq!(home_free_len(&run, HOME_AT, 0, 0x4000), Some(HOME_BYTES));
        assert_eq!(home_free_len(&run, HOME_AT + 0x1000, 0, 0x4000), None);
        assert_eq!(home_free_len(&run, HOME_AT, 0x1000, 0x4000), Some(0x1000));
        assert_eq!(home_free_len(&run, HOME_AT, 0, MEM_RELEASE), Some(0));
        assert_eq!(home_free_len(&run, HOME_AT, 0x1000, MEM_RELEASE), None);
        assert_eq!(
            home_free_len(&run, 0x10_0000, 0, 0x4000),
            Some(0),
            "not a home"
        );
        // A decommit of a home is counted; a release is not.
        assert!(release(&run, HOME_AT, 0x1000, &mut || false));
        assert!(release(&run, HOME_AT, 0, &mut || false));
        assert_eq!(hatches.get(Hatch::UploadHomeDecommitKept), 1);
        assert_eq!(hatches.get(Hatch::UploadHomeNotAvailable), 0);
    }

    #[test]
    fn a_gpu_that_homes_nothing_counts_nothing() {
        let hatches = Arc::new(HatchTally::new());
        let off = Arc::new(Homes::new(false, 1, HomeKept::Spilled));
        let run = RunContext::new(0, Arc::clone(&hatches), Some(off));
        assert_eq!(home(&run, 0, 0x1000, 0x3000, WRITE_COMBINED), None);
        assert_eq!(home(&run, 0, 0x1000, 0x3000, COHERENT), None);
        let unavailable = Arc::new(Homes::new(true, 0, HomeKept::NotAvailable));
        let refused = RunContext::new(0, Arc::clone(&hatches), Some(unavailable));
        assert_eq!(home(&refused, 0, 0x1000, 0x3000, WRITE_COMBINED), None);
        assert_eq!(hatches.get(Hatch::UploadHomeNotAvailable), 1);
        assert_eq!(
            hatches.get(Hatch::UploadHomeNotDeclared),
            0,
            "only while on"
        );
        let bare = RunContext::new(0, Arc::clone(&hatches), None);
        assert_eq!(home(&bare, 0, 0x1000, 0x3000, WRITE_COMBINED), None);
    }

    #[test]
    fn a_free_is_told_to_the_run_s_gpu() {
        let hatches = Arc::new(HatchTally::new());
        let gpu = Arc::new(Below(0x1000, Default::default(), Default::default()));
        let run = RunContext::new(0, Arc::clone(&hatches), Some(gpu.clone()));
        let mut frees = 0;
        assert!(release(&run, 0x800, 0, &mut || {
            frees += 1;
            true
        }));
        // The host's refusal is the answer.
        assert!(!release(&run, 0x2000, 0x1000, &mut || false));
        assert_eq!(*gpu.2.lock().unwrap(), [(0x800, 0), (0x2000, 0x1000)]);
        // A run with no GPU frees straight, with nothing to count.
        let bare = RunContext::new(0, Arc::clone(&hatches), None);
        assert!(release(&bare, 0x800, 0, &mut || {
            frees += 1;
            true
        }));
        assert_eq!(frees, 2);
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 0);
        // Outside a run, the host frees once.
        assert!(free(0x800, 0, || {
            frees += 1;
            true
        }));
        assert_eq!(frees, 3);
    }

    #[test]
    fn a_pool_view_is_told_to_the_run_s_gpu_and_only_a_visible_one_counted() {
        let view = |at, gpu_visible| PoolView {
            at,
            len: 0x1_0000,
            page: 3,
            writable: true,
            gpu_visible,
        };
        let hatches = Arc::new(HatchTally::new());
        let gpu = Arc::new(Below(0x1000, Default::default(), Default::default()));
        let run = RunContext::new(0, Arc::clone(&hatches), Some(gpu.clone()));
        // The default pool_view: a visible view is a commit, another none.
        track_view(&run, view(0x800, true));
        track_view(&run, view(0x900, false));
        assert_eq!(*gpu.1.lock().unwrap(), [(0x800, 0x1_0000)]);
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 0);
        // Refused by the GPU: counted.
        track_view(&run, view(0x2000, true));
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 1);
        // No GPU: only a view the GPU could use is counted.
        let bare = RunContext::new(0, Arc::clone(&hatches), None);
        track_view(&bare, view(0x800, false));
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 1);
        track_view(&bare, view(0x800, true));
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 2);
    }

    #[test]
    fn the_kernel_s_virtual_free_is_served_here_not_forwarded() {
        for name in [
            "api-ms-win-core-memory-l1-1-0.dll!VirtualFree",
            "KERNEL32.dll!VirtualFree",
            "kernelbase.dll!VirtualFree",
        ] {
            assert_eq!(own(name), Some(virtual_free as *const c_void), "{name}");
            assert_eq!(crate::forward(name), None, "{name}");
        }
        for name in [
            "api-ms-win-core-memory-l1-1-0.dll!VirtualAlloc",
            "xmem.dll!VirtualFree",
            "VirtualFree",
        ] {
            assert_eq!(own(name), None, "{name}");
        }
    }

    #[test]
    fn a_gpu_commit_goes_to_the_run_s_gpu_and_a_refusal_is_counted() {
        let hatches = Arc::new(HatchTally::new());
        let gpu = Arc::new(Below(0x1000, Default::default(), Default::default()));
        let run = RunContext::new(0, Arc::clone(&hatches), Some(gpu.clone()));
        track(&run, 0x800, 0x100);
        assert_eq!(*gpu.1.lock().unwrap(), [(0x800, 0x100)]);
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 0);
        track(&run, 0x2000, 0x100);
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 1);
        // A run with no GPU counts every GPU commit.
        let bare = RunContext::new(0, Arc::clone(&hatches), None);
        track(&bare, 0x800, 0x100);
        assert_eq!(hatches.get(Hatch::GpuMemoryNotTracked), 2);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_reserve_and_a_commit_are_served() {
        const GIB: usize = 1 << 30;
        let reserved =
            x_mem_virtual_alloc(std::ptr::null_mut(), 24 * GIB, 0x2040_2000, 0x21, 0x801);
        assert!(!reserved.is_null());
        let pool = x_mem_virtual_alloc(std::ptr::null_mut(), 1 << 20, 0x2000_3000, 0x183, 0x2_2004);
        assert!(!pool.is_null());
        // SAFETY: committed read-write memory of 1 MiB.
        unsafe {
            assert_eq!(*(pool as *const u64), 0);
            *(pool as *mut u64) = 7;
        }
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_x_mem_alloc_gives_zeroed_memory_and_takes_it_back() {
        for size in [0x60000, 0x80] {
            let block = x_mem_alloc(size, 0xf081_4000);
            assert!(!block.is_null());
            // SAFETY: committed read-write memory of `size` bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(block as *mut u8, size) };
            assert!(bytes.iter().all(|&b| b == 0));
            bytes[size - 1] = 7;
            x_mem_free(block, 0xf081_4000);
        }
        x_mem_free(std::ptr::null_mut(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_a_placeholder_reserve_splits_as_the_title_splits_it() {
        let size = 4 << 20;
        let reserved = x_mem_virtual_alloc(std::ptr::null_mut(), size, 0x4_2000, 7, 1);
        assert!(!reserved.is_null());
        // Split at 1 MiB, then released, through the served `VirtualFree`.
        assert_ne!(
            virtual_free(reserved, 1 << 20, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
            0
        );
        assert_ne!(virtual_free(reserved, 0, MEM_RELEASE), 0);
        // A free the host refuses is refused to the title too.
        assert_eq!(virtual_free(std::ptr::null_mut(), 0, MEM_RELEASE), 0);
    }
}
