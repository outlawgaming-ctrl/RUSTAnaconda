//! Implicit TLS of a run (§5 step 1, TLS and threads): the run's slot,
//! each title thread's block, and the TLS callbacks.
//!
//! The patch plan rewrites every `gs:[0x58]` (`ThreadLocalStoragePointer`)
//! read to the TEB's inline `TlsSlots[i]` ([`TlsSlotRule::TEB_INLINE`]), so
//! slot `i` of each title thread holds what `ThreadLocalStoragePointer`
//! would: a pointer to a vector of TLS blocks, one per module with implicit
//! TLS. The executable is the only such module, so the vector has one entry
//! and the host writes index 0 into the executable's index slot. The block
//! is the template copied from the mapped (relocated) image, then
//! `zero_fill` zeros.
//!
//! On Windows the slot comes from `TlsAlloc` and is set with
//! `TlsSetValue`. Linux has no TEB: there each title thread gets a fake one
//! holding only `TlsSlots`, with gs pointed at it (glibc and Rust's own TLS
//! use fs, so gs is free), as the unix backend of [`crate::space`] stands in
//! for the Windows one in the bridge tests.

use crate::entry;
use crate::run_end::Stop;
use anaconda_loader::tls::Tls;
use anaconda_loader::LoadError;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_scan::plan::{TlsSlot, TlsSlotRule};

/// `DLL_PROCESS_DETACH`: the reason a TLS callback gets as the run ends.
pub const DLL_PROCESS_DETACH: u64 = 0;
/// `DLL_PROCESS_ATTACH`: the reason before the entry point runs.
pub const DLL_PROCESS_ATTACH: u64 = 1;
/// The executable is the only module with implicit TLS; Windows gives it 0.
const EXE_TLS_INDEX: u32 = 0;
/// A TLS block's alignment: what the OS heap gives the block it allocates.
/// The directory's alignment bits are not read.
const BLOCK_ALIGN: usize = 16;

/// Writes the executable's TLS index into its index slot in `image`.
pub(crate) fn write_index(image: &mut [u8], tls: &Tls) -> Result<(), LoadError> {
    let at = tls.index_rva as usize;
    let index = EXE_TLS_INDEX.to_le_bytes();
    image
        .get_mut(at..at + index.len())
        .ok_or_else(|| LoadError::Malformed {
            what: "TLS index",
            detail: format!("its slot {at:#x} is outside the image"),
        })?
        .copy_from_slice(&index);
    Ok(())
}

/// One aligned piece of a block.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Chunk([u8; BLOCK_ALIGN]);

/// One thread's TLS block: the template, then zeros. Never empty, so its
/// address is always a real one.
struct Block(Vec<Chunk>);

impl Block {
    fn new(template: &[u8], zero_fill: u32) -> Block {
        let len = template.len() + zero_fill as usize;
        let mut chunks = vec![Chunk([0; BLOCK_ALIGN]); len.div_ceil(BLOCK_ALIGN).max(1)];
        // SAFETY: the chunks are plain bytes, at least `len` of them.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(chunks.as_mut_ptr().cast::<u8>(), len.max(1)) };
        bytes[..template.len()].copy_from_slice(template);
        Block(chunks)
    }

    fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

/// The run's TLS slot: from `TlsAlloc` on Windows, freed on drop.
#[derive(Debug)]
pub struct RunSlot(TlsSlot);

impl RunSlot {
    /// The slot index.
    pub fn slot(&self) -> TlsSlot {
        self.0
    }
}

#[cfg(windows)]
impl RunSlot {
    /// Allocates the run's slot. One past the TEB's inline slots cannot be
    /// named by the rewrite: it is freed and refused.
    pub(crate) fn alloc() -> Result<RunSlot, crate::load::Error> {
        use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree, TLS_OUT_OF_INDEXES};
        // SAFETY: plain calls; the index is freed on every path that drops it.
        let index = unsafe { TlsAlloc() };
        if index == TLS_OUT_OF_INDEXES {
            return Err(crate::load::Error::Os {
                what: "allocating the run's TLS slot",
                source: std::io::Error::last_os_error(),
            });
        }
        TlsSlotRule::TEB_INLINE
            .slot(index)
            .map(RunSlot)
            .map_err(|e| {
                unsafe { TlsFree(index) };
                crate::load::Error::TlsSlot(e)
            })
    }
}

#[cfg(windows)]
impl Drop for RunSlot {
    fn drop(&mut self) {
        // SAFETY: the index came from TlsAlloc and is freed once.
        unsafe { windows_sys::Win32::System::Threading::TlsFree(self.0.index()) };
    }
}

#[cfg(unix)]
impl RunSlot {
    /// No OS allocator: each fake TEB owns all its slots. The last one, so
    /// code that ignores the index fails the tests.
    pub(crate) fn alloc() -> Result<RunSlot, crate::load::Error> {
        const LAST: u32 = 63;
        TlsSlotRule::TEB_INLINE
            .slot(LAST)
            .map(RunSlot)
            .map_err(crate::load::Error::TlsSlot)
    }
}

/// A title thread's TLS, installed in its slot until dropped. Must be
/// dropped on the thread that installed it.
pub(crate) struct ThreadTls {
    os: os::Installed,
    /// `ThreadLocalStoragePointer`'s stand-in (one block per module) and
    /// the block, when the image has TLS.
    _data: Option<(Box<[u64; 1]>, Block)>,
}

impl ThreadTls {
    /// Gives this thread a block copied from the image at `base` and puts
    /// its vector in `slot`. With no `tls` the slot holds null, as
    /// `ThreadLocalStoragePointer` does for an image without TLS.
    ///
    /// # Safety
    ///
    /// The image at `base` must hold `tls`'s template, mapped and readable.
    pub(crate) unsafe fn install(base: u64, tls: Option<&Tls>, slot: TlsSlot) -> ThreadTls {
        let data = tls.map(|tls| {
            let start = (base + u64::from(tls.template.start)) as *const u8;
            let template = std::slice::from_raw_parts(start, tls.template.len());
            let block = Block::new(template, tls.zero_fill);
            (Box::new([block.address()]), block)
        });
        let vector = data.as_ref().map_or(0, |(v, _)| v.as_ptr() as u64);
        ThreadTls {
            os: os::Installed::new(slot, vector),
            _data: data,
        }
    }
}

impl Drop for ThreadTls {
    fn drop(&mut self) {
        // Fields drop after this, so the slot is cleared before they go.
        self.os.clear();
    }
}

/// Calls each TLS callback of the image at `base`, in order, with `reason`
/// (`DllHandle` is the image base). Runs the list parsed at load; a
/// callback that changes the list in the image counts
/// [`Hatch::TlsCallbackListChanged`] in `hatches`.
///
/// # Safety
///
/// As [`entry::enter`], and the image at `base` must hold `tls`'s
/// callback list, mapped and readable.
pub(crate) unsafe fn run_callbacks(
    base: u64,
    tls: &Tls,
    reason: u64,
    hatches: &HatchTally,
) -> Result<(), Stop> {
    // The parsed entries and their terminator, as mapped (relocated).
    let live = || {
        tls.callback_list.map(|rva| {
            let at = (base + u64::from(rva)) as *const u64;
            std::slice::from_raw_parts(at, tls.callbacks.len() + 1).to_vec()
        })
    };
    let mut before = live();
    for rva in &tls.callbacks {
        entry::enter(base + u64::from(*rva), [base, reason, 0])?;
        let after = live();
        if after != before {
            hatches.add(Hatch::TlsCallbackListChanged);
            before = after;
        }
    }
    Ok(())
}

#[cfg(windows)]
mod os {
    use anaconda_scan::plan::TlsSlot;
    use std::ffi::c_void;
    use windows_sys::Win32::System::Threading::TlsSetValue;

    /// The slot set on this thread.
    pub(super) struct Installed(u32);

    impl Installed {
        pub(super) fn new(slot: TlsSlot, vector: u64) -> Installed {
            let index = slot.index();
            // SAFETY: the run's own slot, from TlsAlloc.
            let set = unsafe { TlsSetValue(index, vector as *const c_void) };
            assert!(set != 0, "TlsSetValue on the run's own slot failed");
            Installed(index)
        }

        pub(super) fn clear(&mut self) {
            // SAFETY: as above.
            unsafe { TlsSetValue(self.0, std::ptr::null()) };
        }
    }
}

#[cfg(unix)]
mod os {
    use anaconda_scan::plan::{TlsSlot, TlsSlotRule};
    use anaconda_scan::teb::offset::{TLS_SLOTS, TLS_SLOTS_SIZE};

    /// `arch_prctl` codes; libc does not name them.
    const ARCH_SET_GS: libc::c_int = 0x1001;
    const ARCH_GET_GS: libc::c_int = 0x1004;
    const WORD: usize = 8;

    /// This thread's fake TEB, with gs pointed at it.
    pub(super) struct Installed {
        teb: Box<[u64]>,
        old_gs: u64,
    }

    fn arch_prctl(code: libc::c_int, arg: u64) {
        // SAFETY: get and set of this thread's gs base only.
        let r = unsafe { libc::syscall(libc::SYS_arch_prctl, code, arg) };
        assert_eq!(r, 0, "arch_prctl({code:#x}) failed");
    }

    impl Installed {
        pub(super) fn new(slot: TlsSlot, vector: u64) -> Installed {
            let mut teb =
                vec![0u64; (TLS_SLOTS + TLS_SLOTS_SIZE) as usize / WORD].into_boxed_slice();
            teb[TlsSlotRule::TEB_INLINE.offset(slot) as usize / WORD] = vector;
            let mut old_gs = 0u64;
            arch_prctl(ARCH_GET_GS, std::ptr::addr_of_mut!(old_gs) as u64);
            arch_prctl(ARCH_SET_GS, teb.as_ptr() as u64);
            Installed { teb, old_gs }
        }

        pub(super) fn clear(&mut self) {
            arch_prctl(ARCH_SET_GS, self.old_gs);
            self.teb.fill(0);
        }
    }

    #[cfg(test)]
    pub(super) fn gs() -> u64 {
        let mut gs = 0u64;
        arch_prctl(ARCH_GET_GS, std::ptr::addr_of_mut!(gs) as u64);
        gs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tls(template: std::ops::Range<u32>, zero_fill: u32, index_rva: u32) -> Tls {
        Tls {
            template,
            zero_fill,
            index_rva,
            callbacks: Vec::new(),
            callback_list: None,
        }
    }

    #[test]
    fn a_block_is_the_template_then_zeros_aligned() {
        let template: Vec<u8> = (1..=17).collect();
        let block = Block::new(&template, 0x20);
        let len = template.len() + 0x20;
        // SAFETY: the block holds at least `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(block.address() as *const u8, len) };
        assert_eq!(bytes[..17], template[..]);
        assert!(bytes[17..].iter().all(|&b| b == 0));
        assert_eq!(block.address() as usize % BLOCK_ALIGN, 0);
        assert_ne!(Block::new(&[], 0).address(), 0);
    }

    #[test]
    fn the_index_slot_gets_zero_and_a_slot_outside_is_refused() {
        let mut image = vec![0xff; 0x40];
        write_index(&mut image, &tls(0..0, 0, 0x10)).unwrap();
        assert_eq!(image[0x10..0x14], [0; 4]);
        assert_eq!(image[0x14], 0xff);
        let e = write_index(&mut image, &tls(0..0, 0, 0x3e)).unwrap_err();
        assert!(e.to_string().contains("TLS index"), "{e}");
    }

    #[cfg(unix)]
    #[test]
    fn install_points_gs_at_the_vector_and_drop_restores_it() {
        let image: Vec<u8> = (0..0x20).collect();
        let base = image.as_ptr() as u64;
        let slot = RunSlot::alloc().unwrap().slot();
        let before = os::gs();
        let installed = unsafe { ThreadTls::install(base, Some(&tls(0x8..0x10, 4, 0)), slot) };
        let teb = os::gs();
        assert_ne!(teb, before);
        // SAFETY: gs points at this thread's fake TEB while installed.
        let vector =
            unsafe { *((teb + u64::from(TlsSlotRule::TEB_INLINE.offset(slot))) as *const u64) };
        let block = unsafe { *(vector as *const u64) };
        let bytes = unsafe { std::slice::from_raw_parts(block as *const u8, 12) };
        assert_eq!(bytes, [8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0]);
        drop(installed);
        assert_eq!(os::gs(), before);
    }

    #[cfg(windows)]
    #[test]
    fn install_sets_the_slot_and_drop_clears_it() {
        use windows_sys::Win32::System::Threading::TlsGetValue;
        let image = [7u8; 8];
        let run = RunSlot::alloc().unwrap();
        let index = run.slot().index();
        let installed = unsafe {
            ThreadTls::install(image.as_ptr() as u64, Some(&tls(0..8, 0, 0)), run.slot())
        };
        // SAFETY: the run's own slot.
        let vector = unsafe { TlsGetValue(index) } as *const u64;
        let block = unsafe { *vector } as *const u8;
        assert_eq!(unsafe { std::slice::from_raw_parts(block, 8) }, [7; 8]);
        drop(installed);
        assert!(unsafe { TlsGetValue(index) }.is_null());
    }
}
