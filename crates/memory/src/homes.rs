//! Title GPU memory homed in card memory the CPU writes straight into, a
//! GPU upload heap (docs/design.md §2.1, §2.5; docs/shader-draw-form.md
//! §12.4 step 67.6), as pure logic: which of the title's requests get a
//! home, how long it is, what a free of it does, and the running counts.
//!
//! A GPU upload heap's CPU address comes from `Map`, so it can be an
//! allocation's only home only where the host picks the address the title
//! gets and the title sees the memory at that one address: a reserve and
//! commit in one call at no address. Of those, only memory the title
//! declared `PAGE_WRITECOMBINE` is homed: write-combined pages are what an
//! upload heap gives the CPU (reads are slow), and a home cannot move back
//! to system RAM at the same address once the title holds it.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// `MEM_COMMIT`: the request commits memory, not only address space.
pub const MEM_COMMIT: u32 = 0x1000;
/// `MEM_RESERVE`: the request reserves address space.
pub const MEM_RESERVE: u32 = 0x2000;
/// `MEM_RESERVE_PLACEHOLDER`: a reserve the title later splits with
/// `VirtualFree(.., MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`.
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// `MEM_PHYSICAL`: a range for physical pages. With
/// `MEM_REPLACE_PLACEHOLDER` it takes the title's placeholder; without, the
/// host reserves one. A physical commit is ordinary memory.
pub const MEM_PHYSICAL: u32 = 0x40_0000;
/// The console's `PAGE_GRAPHICS_*` protections: the GPU sees the memory.
pub const GRAPHICS_PROTECTION: u32 = 0x7f_f800;
/// `PAGE_WRITECOMBINE`: the title declares that the CPU writes the memory
/// and reads little of it, the contract a GPU upload heap keeps.
pub const PAGE_WRITECOMBINE: u32 = 0x400;
/// A home's grain: what `VirtualAlloc` aligns and rounds an allocation to,
/// which the title may assume.
pub const HOME_ALIGNMENT: u64 = 64 << 10;
/// A host page: what a decommit zeroes at least.
const PAGE_BYTES: u64 = 4096;

/// What a title's `XMemVirtualAlloc` request is to the homes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    /// Homed in card memory, when the GPU can.
    Home,
    /// The one shape a home takes, but not declared write-combined: it
    /// keeps its system RAM home (design §2.1), counted
    /// `Hatch::UploadHomeNotDeclared`.
    NotDeclared,
    /// Not a shape a home can take: title-placed, committed in parts, a
    /// placeholder, physical, not GPU-visible or empty.
    No,
}

/// What a request at `address` (0 for none) of `len` bytes with the
/// console's `allocation` type and `protection` is to the homes.
pub fn wanted(address: u64, len: u64, allocation: u32, protection: u32) -> Wanted {
    let reserve_and_commit = MEM_RESERVE | MEM_COMMIT;
    let shape = address == 0
        && len != 0
        && allocation & reserve_and_commit == reserve_and_commit
        && allocation & (MEM_RESERVE_PLACEHOLDER | MEM_PHYSICAL) == 0
        && protection & GRAPHICS_PROTECTION != 0;
    match (shape, protection & PAGE_WRITECOMBINE != 0) {
        (true, true) => Wanted::Home,
        (true, false) => Wanted::NotDeclared,
        (false, _) => Wanted::No,
    }
}

/// `len` rounded up to [`HOME_ALIGNMENT`], as `VirtualAlloc` would hold
/// it; `None` for 0 or a length that would overflow.
pub fn rounded(len: u64) -> Option<u64> {
    if len == 0 {
        return None;
    }
    Some(len.checked_add(HOME_ALIGNMENT - 1)? & !(HOME_ALIGNMENT - 1))
}

/// Whether `address` is aligned as `VirtualAlloc` aligns an allocation.
pub fn aligned(address: u64) -> bool {
    address % HOME_ALIGNMENT == 0
}

/// The bytes of a GPU upload heap that holds a home of `len` bytes
/// wherever its map lands: one [`HOME_ALIGNMENT`] more, so an aligned
/// address with `len` bytes after it lies inside any mapping
/// ([`home_in`]); `None` on overflow. Asked only of a device that has
/// mapped an upload heap off the grain; the heaps remember that, so each
/// later home is one padded heap, not an exact one dropped first.
pub fn padded(len: u64) -> Option<u64> {
    len.checked_add(HOME_ALIGNMENT)
}

/// The home of `len` bytes in the `mapped_len` bytes the CPU maps at
/// `mapped`: the first aligned address there with `len` bytes after it
/// still inside, or `None` when there is none. A home must be aligned as
/// `VirtualAlloc` aligns an allocation, which the title may assume, but a
/// device may map an upload heap at any page (WARP, a UMA device, maps
/// 0x2000 past a 64 KiB boundary); the bytes before the home are the
/// heap's, never the title's.
pub fn home_in(mapped: u64, mapped_len: u64, len: u64) -> Option<u64> {
    let home = mapped.checked_add(HOME_ALIGNMENT - 1)? & !(HOME_ALIGNMENT - 1);
    let end = mapped.checked_add(mapped_len)?;
    (home.checked_add(len)? <= end).then_some(home)
}

/// Why a wanted home was not made: the allocation keeps its system RAM
/// home for its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeKept {
    /// The device has no card memory the CPU writes, or the start-up probe failed
    /// (`Hatch::UploadHomeNotAvailable`).
    NotAvailable,
    /// Past the card's budget or `ANACONDA_VRAM_MIB`, or the heap, its
    /// buffer or its map was refused (`Hatch::UploadHomeSpilled`).
    Spilled,
}

impl HomeKept {
    /// Every reason, in the line's order.
    pub const ALL: [HomeKept; 2] = [HomeKept::NotAvailable, HomeKept::Spilled];

    fn name(self) -> &'static str {
        match self {
            HomeKept::NotAvailable => "not available",
            HomeKept::Spilled => "spilled",
        }
    }
}

/// What a free of the `len` bytes at `address` (0: the whole allocation)
/// does to a home of `home_len` bytes at `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeFree {
    /// `address` is not in the home.
    NotHome,
    /// The whole home goes, without the host's free.
    Release,
    /// The OS would refuse it: answered `FALSE`.
    Refuse,
    /// A decommit: the pages from `offset`, `len` bytes, are zeroed so a
    /// later commit reads zero, and the memory is kept
    /// (`Hatch::UploadHomeDecommitKept`).
    Decommit { offset: u64, len: u64 },
}

/// What a free of the `len` bytes at `address` does to the home of
/// `home_len` bytes at `base`.
pub fn freed(base: u64, home_len: u64, address: u64, len: u64) -> HomeFree {
    let Some(offset) = address.checked_sub(base).filter(|&o| o < home_len) else {
        return HomeFree::NotHome;
    };
    if len == 0 {
        return if offset == 0 {
            HomeFree::Release
        } else {
            HomeFree::Refuse
        };
    }
    match offset.checked_add(len).filter(|&end| end <= home_len) {
        // The OS decommits whole pages: those the range touches.
        Some(end) => {
            let first = offset - offset % PAGE_BYTES;
            let last = end.div_ceil(PAGE_BYTES) * PAGE_BYTES;
            HomeFree::Decommit {
                offset: first,
                len: last.min(home_len) - first,
            }
        }
        None => HomeFree::Refuse,
    }
}

/// The homes' running totals: atomics, so the measure line never waits.
#[derive(Debug, Default)]
pub struct HomeCounts {
    homes: AtomicU64,
    home_bytes: AtomicU64,
    made: AtomicU64,
    create_nanos: AtomicU64,
    kept: [(AtomicU64, AtomicU64); HomeKept::ALL.len()],
    read_bytes: AtomicU64,
    decommits: AtomicU64,
}

impl HomeCounts {
    /// A home of `bytes` was made, taking `took`.
    pub fn made(&self, bytes: u64, took: Duration) {
        add(&self.homes, 1);
        add(&self.home_bytes, bytes);
        add(&self.made, 1);
        add(
            &self.create_nanos,
            u64::try_from(took.as_nanos()).unwrap_or(u64::MAX),
        );
    }

    /// A home of `bytes` was released.
    pub fn gone(&self, bytes: u64) {
        self.homes.fetch_sub(1, Ordering::Relaxed);
        self.home_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// A wanted home of `bytes` kept system RAM for `why`.
    pub fn kept(&self, why: HomeKept, bytes: u64) {
        let (count, sum) = &self.kept[why as usize];
        add(count, 1);
        add(sum, bytes);
    }

    /// The host's CPU read `bytes` of a home.
    pub fn read(&self, bytes: u64) {
        add(&self.read_bytes, bytes);
    }

    /// A decommit of a home was zeroed and kept.
    pub fn decommitted(&self) {
        add(&self.decommits, 1);
    }

    /// The bytes the homes hold now, for the card cap they share with the
    /// twins.
    pub fn bytes(&self) -> u64 {
        self.home_bytes.load(Ordering::Relaxed)
    }

    /// The totals now.
    pub fn seen(&self) -> HomesSeen {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        HomesSeen {
            homes: load(&self.homes),
            home_bytes: load(&self.home_bytes),
            made: load(&self.made),
            create: Duration::from_nanos(load(&self.create_nanos)),
            kept: self.kept.each_ref().map(|(n, b)| (load(n), load(b))),
            read_bytes: load(&self.read_bytes),
            decommits: load(&self.decommits),
        }
    }
}

/// Adds `n` to `counter`.
fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

/// [`HomeCounts`] as read for one line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HomesSeen {
    /// Homes now.
    pub homes: u64,
    /// Their bytes, in card memory.
    pub home_bytes: u64,
    /// Homes made in the run.
    pub made: u64,
    /// Their creation time.
    pub create: Duration,
    /// Wanted homes kept in system RAM and their bytes, by
    /// [`HomeKept::ALL`].
    pub kept: [(u64, u64); HomeKept::ALL.len()],
    /// Bytes of homes the host's CPU read through the resolver.
    pub read_bytes: u64,
    /// Decommits of homes zeroed and kept.
    pub decommits: u64,
}

impl fmt::Display for HomesSeen {
    /// The text the `[measure] sections` line ends with while homes are on.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            ", upload homes {} of {:#x} bytes (made {} in {} ms), kept in RAM",
            self.homes,
            self.home_bytes,
            self.made,
            self.create.as_millis()
        )?;
        for (why, (count, bytes)) in HomeKept::ALL.iter().zip(self.kept) {
            write!(f, " {} {count} of {bytes:#x} bytes", why.name())?;
        }
        write!(
            f,
            ", host CPU reads of homes {:#x} bytes, home decommits kept {}",
            self.read_bytes, self.decommits
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU-visible, write-combined protection.
    const WRITE_COMBINED: u32 = 0x2_0000 | PAGE_WRITECOMBINE | 0x04;
    /// A GPU-visible, read-write protection, not write-combined.
    const COHERENT: u32 = 0x2_2004;
    /// `MEM_RESERVE | MEM_COMMIT`.
    const BOTH: u32 = MEM_RESERVE | MEM_COMMIT;

    #[test]
    fn only_a_write_combined_reserve_and_commit_at_no_address_is_homed() {
        assert_eq!(wanted(0, 0x1000, BOTH, WRITE_COMBINED), Wanted::Home);
        assert_eq!(
            wanted(0, 0x1000, BOTH, COHERENT),
            Wanted::NotDeclared,
            "not write-combined"
        );
        let refused = [
            (0x10_0000, 0x1000, BOTH, "a fixed address"),
            (0, 0x1000, MEM_COMMIT, "a commit only"),
            (0, 0x1000, MEM_RESERVE, "a reserve only"),
            (0, 0x1000, BOTH | MEM_RESERVE_PLACEHOLDER, "a placeholder"),
            (0, 0x1000, BOTH | MEM_PHYSICAL, "physical"),
            (0, 0, BOTH, "no bytes"),
        ];
        for (address, len, allocation, what) in refused {
            assert_eq!(
                wanted(address, len, allocation, WRITE_COMBINED),
                Wanted::No,
                "{what}"
            );
        }
        assert_eq!(
            wanted(0, 0x1000, BOTH, PAGE_WRITECOMBINE | 0x04),
            Wanted::No,
            "not GPU-visible"
        );
    }

    #[test]
    fn a_home_is_rounded_to_whole_blocks_and_refuses_overflow() {
        assert_eq!(rounded(HOME_ALIGNMENT), Some(HOME_ALIGNMENT));
        assert_eq!(rounded(HOME_ALIGNMENT - 1), Some(HOME_ALIGNMENT));
        assert_eq!(rounded(HOME_ALIGNMENT + 1), Some(2 * HOME_ALIGNMENT));
        assert_eq!(rounded(1), Some(HOME_ALIGNMENT));
        assert_eq!(rounded(0), None);
        assert_eq!(rounded(u64::MAX), None);
        // The last length that rounds within the address space, and one past.
        let last = u64::MAX - (HOME_ALIGNMENT - 1);
        assert_eq!(rounded(last - (HOME_ALIGNMENT - 1)), Some(last));
        assert_eq!(rounded(last + 1), None);
    }

    #[test]
    fn a_home_must_be_aligned_as_an_allocation() {
        assert!(aligned(0));
        assert!(aligned(5 * HOME_ALIGNMENT));
        assert!(!aligned(PAGE_BYTES));
        assert!(!aligned(HOME_ALIGNMENT + PAGE_BYTES));
    }

    #[test]
    fn a_home_is_the_first_aligned_address_with_its_bytes_inside_the_map() {
        const LEN: u64 = 2 * HOME_ALIGNMENT;
        const MAPPED: u64 = 0x7_0000_0000;
        // An aligned map is the home itself, with no padding wanted.
        assert_eq!(home_in(MAPPED, LEN, LEN), Some(MAPPED));
        // A map one page past a boundary: the next boundary, inside the
        // padded heap, its bytes ending before the heap does.
        let skewed = MAPPED + 2 * PAGE_BYTES;
        let padded_len = padded(LEN).unwrap();
        assert_eq!(
            home_in(skewed, padded_len, LEN),
            Some(MAPPED + HOME_ALIGNMENT)
        );
        assert_eq!(home_in(skewed, LEN, LEN), None, "unpadded, it does not fit");
        // The worst skew still fits in the padded heap.
        let worst = MAPPED + HOME_ALIGNMENT - PAGE_BYTES;
        assert_eq!(
            home_in(worst, padded_len, LEN),
            Some(MAPPED + HOME_ALIGNMENT)
        );
        assert_eq!(
            home_in(u64::MAX - PAGE_BYTES, padded_len, LEN),
            None,
            "overflow"
        );
        assert_eq!(padded(u64::MAX), None);
    }

    #[test]
    fn a_free_of_a_home_releases_at_the_base_and_keeps_a_decommit() {
        const BASE: u64 = 0x10_0000;
        const LEN: u64 = 4 * HOME_ALIGNMENT;
        assert_eq!(freed(BASE, LEN, BASE, 0), HomeFree::Release);
        assert_eq!(freed(BASE, LEN, BASE + 8, 0), HomeFree::Refuse, "inside");
        assert_eq!(
            freed(BASE, LEN, BASE + PAGE_BYTES + 1, 2),
            HomeFree::Decommit {
                offset: PAGE_BYTES,
                len: PAGE_BYTES
            },
            "whole pages of a part"
        );
        assert_eq!(
            freed(BASE, LEN, BASE, LEN),
            HomeFree::Decommit {
                offset: 0,
                len: LEN
            },
            "all of it"
        );
        assert_eq!(
            freed(BASE, LEN, BASE, LEN + 1),
            HomeFree::Refuse,
            "past the end"
        );
        assert_eq!(freed(BASE, LEN, u64::MAX, u64::MAX), HomeFree::NotHome);
        assert_eq!(freed(BASE, LEN, BASE - 1, 0), HomeFree::NotHome, "before");
        assert_eq!(freed(BASE, LEN, BASE + LEN, 0), HomeFree::NotHome, "after");
    }

    #[test]
    fn the_counts_follow_homes_made_gone_and_kept_and_say_so_on_the_line() {
        let counts = HomeCounts::default();
        counts.made(2 * HOME_ALIGNMENT, Duration::from_millis(3));
        counts.made(HOME_ALIGNMENT, Duration::from_millis(4));
        counts.gone(HOME_ALIGNMENT);
        counts.kept(HomeKept::Spilled, 0x5000);
        counts.read(0x40);
        counts.decommitted();
        assert_eq!(counts.bytes(), 2 * HOME_ALIGNMENT);
        let seen = counts.seen();
        assert_eq!(seen.homes, 1);
        assert_eq!(seen.made, 2);
        assert_eq!(seen.kept, [(0, 0), (1, 0x5000)]);
        assert_eq!(
            seen.to_string(),
            ", upload homes 1 of 0x20000 bytes (made 2 in 7 ms), kept in RAM not available \
             0 of 0x0 bytes spilled 1 of 0x5000 bytes, host CPU reads of homes 0x40 bytes, \
             home decommits kept 1"
        );
    }
}
