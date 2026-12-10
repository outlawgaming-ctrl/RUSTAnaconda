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
use anaconda_memory::sections::{run_sections, Placed};
use anaconda_native::{with_run, HostTable, RunContext};
use anaconda_watch::MEM_WRITE_WATCH;
use std::ffi::c_void;

/// `MEM_COMMIT`: the request commits memory, not only address space.
const MEM_COMMIT: u32 = 0x1000;
/// `MEM_RESERVE_PLACEHOLDER`: a reserve the title later splits with
/// `VirtualFree(.., MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` (run 28).
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// `MEM_PHYSICAL`: a range for physical pages, served by `physical`. With
/// `MEM_REPLACE_PLACEHOLDER` (run 28) it takes the title's placeholder;
/// without (run 35) the host reserves one. A physical commit is ordinary
/// memory.
const MEM_PHYSICAL: u32 = 0x40_0000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// `MEM_RESERVE`: the request reserves address space.
const MEM_RESERVE: u32 = 0x2000;
/// `MEM_RELEASE`: a free gives back a whole allocation.
const MEM_RELEASE: u32 = 0x8000;
/// `MEM_PRESERVE_PLACEHOLDER`: with `MEM_RELEASE`, a free only splits a
/// placeholder, and no pages go.
const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
/// `MEM_COMMIT`, `MEM_RESERVE`, `MEM_RESERVE_PLACEHOLDER` and
/// `MEM_TOP_DOWN`: the allocation types the host takes as the console
/// means them.
const HOST_ALLOCATION: u32 = 0x1000 | 0x2000 | MEM_RESERVE_PLACEHOLDER | 0x10_0000;
/// The base page protections (`PAGE_NOACCESS` to `PAGE_EXECUTE_WRITECOPY`)
/// and `PAGE_GUARD`, `PAGE_NOCACHE` and `PAGE_WRITECOMBINE`.
const HOST_PROTECTION: u32 = 0x7ff;
/// The console's `PAGE_GRAPHICS_*` protections: the GPU sees the memory.
const GRAPHICS_PROTECTION: u32 = 0x7f_f800;
/// `PAGE_WRITECOMBINE`: the title declares that the CPU writes the memory
/// and reads little of it, the contract a GPU upload heap keeps.
const PAGE_WRITECOMBINE: u32 = 0x400;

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
    memory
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
    memory
}

/// `XMemFree(address, attributes)`: releases what `x_mem_alloc` gave.
extern "win64" fn x_mem_free(address: *mut c_void, _attributes: u64) {
    if !address.is_null() {
        os::virtual_free(address, 0, MEM_RELEASE);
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
        free(address as u64, size as u64, host)
    };
    i32::from(freed)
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
    let refused = match run.gpu() {
        None => return run.hatches.add(Hatch::GpuMemoryNotTracked),
        Some(gpu) => gpu.commit(address, len),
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
        Some(gpu) => gpu.release(address, len, host),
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
        VirtualAlloc, VirtualAlloc2, VirtualFree, PAGE_PROTECTION_FLAGS,
    };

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
