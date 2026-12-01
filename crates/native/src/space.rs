//! The title's address space: one reservation holding the image and, right
//! after it, the trampoline arena, so later `jmp rel32` patches reach the
//! arena from anywhere in the image (both are well inside ±2 GiB). It is
//! committed read-write for mapping and binding, then each range gets its
//! final protection. Dropping the [`Space`] frees it.
//!
//! Backends: `VirtualAlloc` and `VirtualProtect` on Windows; `mmap` and
//! `mprotect` on unix, which exists only so the bridge can be tested on
//! Linux.

use crate::PAGE_SIZE;
use anaconda_loader::Protection;
use anaconda_switch::Switches;
use std::io;
use std::ops::Range;

/// Where the image goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// At its preferred base, or wherever the OS chooses when that is taken
    /// (the relocations make any base exact).
    Preferred,
    /// Wherever the OS chooses, to exercise the relocated path.
    Moved,
}

/// The switch that forces [`Placement::Moved`].
const IMAGE_BASE_SWITCH: &str = "ANACONDA_IMAGE_BASE";
/// Its value that does.
const MOVED: &str = "moved";

impl Placement {
    /// The placement `ANACONDA_IMAGE_BASE` asks for: `moved` forces the
    /// relocated path, `preferred` (the default) tries the preferred base.
    pub fn from_switches(switches: &Switches) -> Placement {
        if switches.choice(IMAGE_BASE_SWITCH) == MOVED {
            Placement::Moved
        } else {
            Placement::Preferred
        }
    }
}

/// Committed memory at a fixed address, freed on drop.
#[derive(Debug)]
pub struct Space {
    base: *mut u8,
    len: usize,
    /// True until the first [`Space::protect`]; after it some pages may be
    /// read-only, so [`Space::bytes_mut`] is refused.
    writable: bool,
}

impl Space {
    /// Commits `len` bytes (whole pages) of zeroed read-write memory, placed
    /// at `preferred` or elsewhere as `placement` says.
    pub fn reserve(preferred: u64, len: usize, placement: Placement) -> io::Result<Space> {
        if len == 0 || len % PAGE_SIZE != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a space is whole {PAGE_SIZE:#x}-byte pages, not {len:#x} bytes"),
            ));
        }
        let at_preferred = match placement {
            Placement::Preferred => os::reserve_at(preferred, len)?,
            Placement::Moved => None,
        };
        let base = match at_preferred {
            Some(base) => base,
            None => os::reserve_anywhere(len)?,
        };
        Ok(Space {
            base,
            len,
            writable: true,
        })
    }

    /// The address of the first byte.
    pub fn base(&self) -> u64 {
        self.base as u64
    }

    /// The whole space, for mapping and binding.
    ///
    /// # Panics
    ///
    /// After [`Self::protect`]: some pages may no longer be writable.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(
            self.writable,
            "the space is protected; it is no longer written"
        );
        // SAFETY: base..base+len is committed read-write memory this Space
        // owns, and the &mut self borrow keeps the slice unique.
        unsafe { std::slice::from_raw_parts_mut(self.base, self.len) }
    }

    /// Sets the protection of `range` (offsets from the base, whole pages).
    pub fn protect(&mut self, range: Range<usize>, protection: Protection) -> io::Result<()> {
        let aligned = range.start % PAGE_SIZE == 0 && range.end % PAGE_SIZE == 0;
        if !aligned || range.start > range.end || range.end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{:#x}..{:#x} is not whole pages inside the {:#x}-byte space",
                    range.start, range.end, self.len
                ),
            ));
        }
        self.writable = false;
        if range.is_empty() {
            return Ok(());
        }
        // SAFETY: the range was checked to be whole pages inside the space.
        unsafe { os::protect(self.base.add(range.start), range.len(), protection) }
    }

    /// Makes code written into the space visible to instruction fetch.
    pub fn flush_code(&self) -> io::Result<()> {
        os::flush_code(self.base, self.len)
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        // SAFETY: base and len are the reservation this Space owns; nothing
        // runs in it once its owner (a Loaded) is dropped.
        if let Err(e) = unsafe { os::release(self.base, self.len) } {
            eprintln!(
                "[native] freeing the title space at {:#x} ({:#x} bytes) failed: {e}",
                self.base as u64, self.len
            );
        }
    }
}

#[cfg(unix)]
mod os {
    use anaconda_loader::Protection;
    use std::io;
    use std::ptr;

    /// Read-write memory at exactly `at`, or `None` when that is taken. A
    /// plain `mmap` hint: the kernel uses it when the range is free and
    /// chooses elsewhere otherwise, which is the same test as
    /// `MAP_FIXED_NOREPLACE` and works on every unix.
    pub fn reserve_at(at: u64, len: usize) -> io::Result<Option<*mut u8>> {
        let got = map(at as *mut libc::c_void, len)?;
        if got as u64 == at {
            return Ok(Some(got));
        }
        // SAFETY: `got` is the mapping just made, unused.
        unsafe { release(got, len)? };
        Ok(None)
    }

    pub fn reserve_anywhere(len: usize) -> io::Result<*mut u8> {
        map(ptr::null_mut(), len)
    }

    fn map(hint: *mut libc::c_void, len: usize) -> io::Result<*mut u8> {
        // SAFETY: an anonymous private mapping with no fixed address cannot
        // replace any existing mapping.
        let got = unsafe {
            libc::mmap(
                hint,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if got == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(got.cast())
    }

    /// # Safety
    ///
    /// `at..at+len` must be whole pages of one reservation.
    pub unsafe fn protect(at: *mut u8, len: usize, protection: Protection) -> io::Result<()> {
        let prot = match protection {
            Protection::NoAccess => libc::PROT_NONE,
            Protection::ReadOnly => libc::PROT_READ,
            Protection::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
            Protection::ReadExecute => libc::PROT_READ | libc::PROT_EXEC,
        };
        if libc::mprotect(at.cast(), len, prot) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn flush_code(_at: *mut u8, _len: usize) -> io::Result<()> {
        // x86-64 keeps instruction fetch coherent with stores.
        Ok(())
    }

    /// # Safety
    ///
    /// `at..at+len` must be a whole reservation that nothing uses any more.
    pub unsafe fn release(at: *mut u8, len: usize) -> io::Result<()> {
        if libc::munmap(at.cast(), len) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(windows)]
mod os {
    use anaconda_loader::Protection;
    use std::ffi::c_void;
    use std::io;
    use std::ptr;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Read-write memory at exactly `at`, or `None` when that is taken.
    pub fn reserve_at(at: u64, len: usize) -> io::Result<Option<*mut u8>> {
        // SAFETY: VirtualAlloc never replaces an existing allocation.
        let got = unsafe {
            VirtualAlloc(
                at as *const c_void,
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        // A failure here means the range is not free; a real shortage shows
        // up as an error from reserve_anywhere next.
        Ok((!got.is_null()).then_some(got.cast()))
    }

    pub fn reserve_anywhere(len: usize) -> io::Result<*mut u8> {
        // SAFETY: as in reserve_at.
        let got =
            unsafe { VirtualAlloc(ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if got.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(got.cast())
    }

    /// # Safety
    ///
    /// `at..at+len` must be whole pages of one reservation.
    pub unsafe fn protect(at: *mut u8, len: usize, protection: Protection) -> io::Result<()> {
        let new = match protection {
            Protection::NoAccess => PAGE_NOACCESS,
            Protection::ReadOnly => PAGE_READONLY,
            Protection::ReadWrite => PAGE_READWRITE,
            Protection::ReadExecute => PAGE_EXECUTE_READ,
        };
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        if VirtualProtect(at as *const c_void, len, new, &mut old) == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn flush_code(at: *mut u8, len: usize) -> io::Result<()> {
        // SAFETY: flushing a range of this process's own memory.
        if unsafe { FlushInstructionCache(GetCurrentProcess(), at as *const c_void, len) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// # Safety
    ///
    /// `at` must be the base of a whole reservation that nothing uses any
    /// more.
    pub unsafe fn release(at: *mut u8, _len: usize) -> io::Result<()> {
        if VirtualFree(at.cast(), 0, MEM_RELEASE) == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A base far from where test binaries and their heaps live.
    const PREFERRED: u64 = 0x2_7000_0000;

    #[test]
    fn preferred_placement_takes_a_free_base_and_moves_off_a_taken_one() {
        let first = Space::reserve(PREFERRED, PAGE_SIZE, Placement::Preferred).unwrap();
        assert_eq!(first.base(), PREFERRED);
        let second = Space::reserve(PREFERRED, PAGE_SIZE, Placement::Preferred).unwrap();
        assert_ne!(second.base(), PREFERRED, "the base is taken by `first`");
    }

    #[test]
    fn moved_placement_goes_elsewhere() {
        let moved = Space::reserve(PREFERRED + 0x10_0000, PAGE_SIZE, Placement::Moved).unwrap();
        assert_ne!(moved.base(), PREFERRED + 0x10_0000);
    }

    #[test]
    fn space_is_zeroed_and_writable_until_protected() {
        let mut s = Space::reserve(PREFERRED + 0x20_0000, 2 * PAGE_SIZE, Placement::Moved).unwrap();
        assert!(s.bytes_mut().iter().all(|&b| b == 0));
        s.bytes_mut()[PAGE_SIZE] = 1;
        s.protect(0..PAGE_SIZE, Protection::ReadOnly).unwrap();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            s.bytes_mut();
        }))
        .is_err());
    }

    #[test]
    fn protect_takes_whole_pages_inside_the_space_only() {
        let mut s = Space::reserve(0, 2 * PAGE_SIZE, Placement::Moved).unwrap();
        for bad in [
            1..PAGE_SIZE,
            0..PAGE_SIZE + 1,
            0..3 * PAGE_SIZE,
            // Whole pages, inside, but inverted: not an empty range to skip.
            #[allow(clippy::reversed_empty_ranges)]
            (2 * PAGE_SIZE..PAGE_SIZE),
        ] {
            let e = s.protect(bad.clone(), Protection::ReadOnly).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{bad:?}");
        }
        s.protect(PAGE_SIZE..2 * PAGE_SIZE, Protection::ReadExecute)
            .unwrap();
    }

    #[test]
    fn the_image_base_switch_picks_the_placement() {
        let with = |vars: &[(&str, &str)]| {
            let vars = vars.iter().map(|(k, v)| (k.to_string(), v.to_string()));
            Placement::from_switches(&Switches::from_vars(anaconda_switch::REGISTRY, vars).unwrap())
        };
        assert_eq!(with(&[]), Placement::Preferred);
        assert_eq!(
            with(&[(IMAGE_BASE_SWITCH, "preferred")]),
            Placement::Preferred
        );
        assert_eq!(with(&[(IMAGE_BASE_SWITCH, MOVED)]), Placement::Moved);
        let vars = [(IMAGE_BASE_SWITCH.to_string(), "elsewhere".to_string())];
        assert!(Switches::from_vars(anaconda_switch::REGISTRY, vars).is_err());
    }

    #[test]
    fn a_space_is_whole_pages() {
        for len in [0, PAGE_SIZE + 1] {
            let e = Space::reserve(0, len, Placement::Moved).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
        }
    }
}
