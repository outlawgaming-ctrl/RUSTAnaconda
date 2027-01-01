//! `anaconda-watch`: write watching for shared CPU memory (§2.2, §5 step 7).
//!
//! Memory the CPU writes and the GPU reads (per-frame constants, ring
//! buffers, staging areas) keeps a GPU copy, and only the pages written since
//! the last copy need copying again. [`DirtyPages`] holds which pages of one
//! watched range are dirty, in three levels (2 MiB regions, 64 KiB blocks,
//! 4 KiB pages), so taking them walks only the regions that were written, and
//! hands them back as joined address ranges, ready to batch into a few large
//! transfers. On Windows, `WriteWatch` fills it from the OS's write watching
//! (`GetWriteWatch`).

use std::fmt;
use std::io;
use std::ops::Range;

#[cfg(windows)]
pub mod guard;
#[cfg(windows)]
mod os;
#[cfg(windows)]
pub use os::{overlapped_done, query_working_set, read_memory, watched, WriteWatch};

/// `MEM_WRITE_WATCH`: the allocation type flag that makes the OS keep which
/// pages of a reserve are written. It goes on the reserve, and the OS
/// watches no other memory (a section view, a placeholder). Named here on
/// every platform, so crates whose tests run anywhere share one name.
pub const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// One page's record in a working-set query (`QueryWorkingSetEx`'s
/// `PSAPI_WORKING_SET_EX_INFORMATION`): the address asked about, and the
/// flags the OS fills in. Shared by every caller, so the record's layout and
/// bits are written once.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkingSetPage {
    at: usize,
    flags: usize,
}

impl WorkingSetPage {
    /// The record that asks about the page holding `address`.
    pub fn at(address: u64) -> WorkingSetPage {
        WorkingSetPage {
            at: address as usize,
            flags: 0,
        }
    }

    /// Whether the page is in the working set (the record's Valid bit): it
    /// is then committed and its protection is read.
    pub fn present(&self) -> bool {
        self.flags & 1 != 0
    }

    /// The page's protection, the 11 bits from bit 4 (Win32Protection).
    pub fn protection(&self) -> u32 {
        ((self.flags >> 4) & 0x7ff) as u32
    }
}

/// What a working-set trim ([`guard::trim`]) did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// The pages were not locked: they left the working set, contents
    /// kept.
    Trimmed,
    /// The pages were locked: the call unlocked them, and trimmed nothing.
    Unlocked,
    /// The OS refused the call.
    Refused,
}

/// Bytes in a page, the unit writes are found in.
const PAGE_SIZE: u64 = 4 * 1024;
/// Bytes in a block, the middle level.
const BLOCK_SIZE: u64 = 64 * 1024;
/// Bytes in a region, the top level.
const REGION_SIZE: u64 = 2 * 1024 * 1024;

const PAGES_PER_BLOCK: u64 = BLOCK_SIZE / PAGE_SIZE;
const BLOCKS_PER_REGION: u64 = REGION_SIZE / BLOCK_SIZE;
const REGIONS_PER_WORD: u64 = u64::BITS as u64;

// One block's page bits fill a `u16`, and one region's block bits a `u32`.
const _: () = assert!(PAGES_PER_BLOCK == u16::BITS as u64);
const _: () = assert!(BLOCKS_PER_REGION == u32::BITS as u64);

/// Why a range cannot be watched, or its writes collected.
#[derive(Debug)]
pub enum WatchError {
    /// The range is empty, not whole pages, or runs past the end of the
    /// address space.
    BadRange { start: u64, len: u64 },
    /// A write was reported outside the watched range.
    Outside { address: u64, range: Range<u64> },
    /// The OS reports writes in pages of another size, so one report would
    /// stand for more bytes than one page.
    Granularity { bytes: u64 },
    /// The OS refused a step.
    Os {
        /// The step.
        what: &'static str,
        /// The OS error.
        source: io::Error,
    },
}

impl fmt::Display for WatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WatchError::BadRange { start, len } => write!(
                f,
                "{len:#x} bytes at {start:#x} are not whole pages of the address space"
            ),
            WatchError::Outside { address, range } => write!(
                f,
                "a write at {address:#x}, outside the watched {:#x}..{:#x}",
                range.start, range.end
            ),
            WatchError::Granularity { bytes } => write!(
                f,
                "the OS reports writes in {bytes:#x}-byte pages, not {PAGE_SIZE:#x}"
            ),
            WatchError::Os { what, source } => write!(f, "{what}: {source}"),
        }
    }
}

impl std::error::Error for WatchError {}

/// Which pages of one watched range were written since they were last taken.
/// A new range is all dirty: its GPU copy has no bytes yet.
#[derive(Debug)]
pub struct DirtyPages {
    /// The watched addresses.
    range: Range<u64>,
    /// One bit per region with a dirty block.
    regions: Vec<u64>,
    /// Per region, one bit per block with a dirty page.
    blocks: Vec<u32>,
    /// Per block, one bit per dirty page.
    pages: Vec<u16>,
}

impl DirtyPages {
    /// Watches the `len` bytes at `start`, which must be whole pages, with
    /// every page dirty.
    pub fn new(start: u64, len: u64) -> Result<Self, WatchError> {
        let end = start.checked_add(len);
        let whole_pages = len > 0 && start % PAGE_SIZE == 0 && len % PAGE_SIZE == 0;
        let (Some(end), true) = (end, whole_pages) else {
            return Err(WatchError::BadRange { start, len });
        };
        let page_count = len / PAGE_SIZE;
        let block_count = page_count.div_ceil(PAGES_PER_BLOCK);
        let region_count = block_count.div_ceil(BLOCKS_PER_REGION);
        let mut dirty = Self {
            range: start..end,
            regions: vec![0; region_count.div_ceil(REGIONS_PER_WORD) as usize],
            blocks: vec![0; region_count as usize],
            pages: vec![0; block_count as usize],
        };
        for page in 0..page_count {
            dirty.mark_page(page);
        }
        Ok(dirty)
    }

    /// Marks the page that holds `address` dirty.
    pub fn mark(&mut self, address: u64) -> Result<(), WatchError> {
        if !self.range.contains(&address) {
            return Err(WatchError::Outside {
                address,
                range: self.range.clone(),
            });
        }
        self.mark_page((address - self.range.start) / PAGE_SIZE);
        Ok(())
    }

    /// Marks every page `range` touches dirty, clipped to the watched
    /// range: what lies outside it is not this range's to copy.
    pub fn mark_range(&mut self, range: Range<u64>) {
        let start = range.start.max(self.range.start);
        let end = range.end.min(self.range.end);
        if start >= end {
            return;
        }
        let first = (start - self.range.start) / PAGE_SIZE;
        let last = (end - 1 - self.range.start) / PAGE_SIZE;
        for page in first..=last {
            self.mark_page(page);
        }
    }

    /// Takes the dirty pages as address ranges, in address order, with
    /// adjacent pages joined into one range, and leaves every page clean.
    pub fn take(&mut self) -> Vec<Range<u64>> {
        let Self {
            range,
            regions,
            blocks,
            pages,
        } = self;
        let mut runs: Vec<Range<u64>> = Vec::new();
        for (word_index, word) in (0u64..).zip(regions.iter_mut()) {
            for region in set_bits(std::mem::take(word)) {
                let region = word_index * REGIONS_PER_WORD + region;
                for block in set_bits(std::mem::take(&mut blocks[region as usize]).into()) {
                    let block = region * BLOCKS_PER_REGION + block;
                    for page in set_bits(std::mem::take(&mut pages[block as usize]).into()) {
                        let start = range.start + (block * PAGES_PER_BLOCK + page) * PAGE_SIZE;
                        match runs.last_mut() {
                            Some(run) if run.end == start => run.end += PAGE_SIZE,
                            _ => runs.push(start..start + PAGE_SIZE),
                        }
                    }
                }
            }
        }
        runs
    }

    /// Marks page number `page` of the range dirty, at every level.
    fn mark_page(&mut self, page: u64) {
        let block = page / PAGES_PER_BLOCK;
        let region = block / BLOCKS_PER_REGION;
        self.pages[block as usize] |= 1 << (page % PAGES_PER_BLOCK);
        self.blocks[region as usize] |= 1 << (block % BLOCKS_PER_REGION);
        self.regions[(region / REGIONS_PER_WORD) as usize] |= 1 << (region % REGIONS_PER_WORD);
    }
}

/// The numbers of the bits set in `word`, lowest first.
fn set_bits(mut word: u64) -> impl Iterator<Item = u64> {
    std::iter::from_fn(move || {
        (word != 0).then(|| {
            let bit = word.trailing_zeros();
            word &= word - 1;
            u64::from(bit)
        })
    })
}

// An expected list of dirty ranges often holds one range.
#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_working_set_record_reads_its_valid_bit_and_protection() {
        let mut page = WorkingSetPage::at(0x1000);
        assert!(!page.present());
        // Valid, PAGE_READWRITE (0x04) in bits 4 to 14, shared bit above.
        page.flags = 1 | (0x04 << 4) | (1 << 15);
        assert!(page.present());
        assert_eq!(page.protection(), 0x04);
    }

    /// A watched range's start: page-aligned, not region-aligned.
    const START: u64 = 0x7_0000_3000;

    fn page(n: u64) -> u64 {
        START + n * PAGE_SIZE
    }

    fn pages(n: Range<u64>) -> Range<u64> {
        page(n.start)..page(n.end)
    }

    /// Whether no bit is set at any level, so the next take walks nothing.
    fn all_clean(dirty: &DirtyPages) -> bool {
        dirty.regions.iter().all(|&w| w == 0)
            && dirty.blocks.iter().all(|&w| w == 0)
            && dirty.pages.iter().all(|&w| w == 0)
    }

    #[test]
    fn a_new_range_is_all_dirty_once() {
        // Three regions and a part of a fourth, so the last block is short.
        let len = 3 * REGION_SIZE + 5 * PAGE_SIZE;
        let mut dirty = DirtyPages::new(START, len).unwrap();
        assert_eq!(dirty.take(), [START..START + len]);
        assert!(all_clean(&dirty));
        assert_eq!(dirty.take(), []);
    }

    #[test]
    fn marked_pages_come_back_once_in_address_order_joined() {
        let per_region = REGION_SIZE / PAGE_SIZE;
        let mut dirty = DirtyPages::new(START, 3 * REGION_SIZE).unwrap();
        dirty.take();
        // Out of order, twice over, and from inside a page as well as its
        // start; joined across a block and a region boundary.
        for n in [
            per_region,
            2,
            PAGES_PER_BLOCK,
            per_region - 1,
            PAGES_PER_BLOCK - 1,
            3 * per_region - 1,
            2,
        ] {
            dirty.mark(page(n) + 0x123).unwrap();
            dirty.mark(page(n)).unwrap();
        }
        assert_eq!(
            dirty.take(),
            [
                pages(2..3),
                pages(PAGES_PER_BLOCK - 1..PAGES_PER_BLOCK + 1),
                pages(per_region - 1..per_region + 1),
                pages(3 * per_region - 1..3 * per_region),
            ]
        );
        assert!(all_clean(&dirty));
        assert_eq!(dirty.take(), []);
    }

    #[test]
    fn regions_past_the_first_word_are_found() {
        let per_region = REGION_SIZE / PAGE_SIZE;
        let first_of_second_word = REGIONS_PER_WORD * per_region;
        let mut dirty = DirtyPages::new(START, (REGIONS_PER_WORD + 1) * REGION_SIZE).unwrap();
        dirty.take();
        dirty.mark(page(first_of_second_word - 1)).unwrap();
        dirty.mark(page(first_of_second_word)).unwrap();
        assert_eq!(
            dirty.take(),
            [pages(first_of_second_word - 1..first_of_second_word + 1)]
        );
    }

    #[test]
    fn writes_outside_the_range_are_refused() {
        let mut dirty = DirtyPages::new(START, 2 * PAGE_SIZE).unwrap();
        dirty.take();
        for address in [START - 1, page(2), u64::MAX] {
            assert!(
                matches!(
                    dirty.mark(address),
                    Err(WatchError::Outside { address: a, .. }) if a == address
                ),
                "{address:#x}"
            );
        }
        dirty.mark(page(2) - 1).unwrap();
        assert_eq!(dirty.take(), [pages(1..2)]);
    }

    #[test]
    fn a_marked_range_is_clipped_and_taken_once_joined() {
        let mut dirty = DirtyPages::new(START, 8 * PAGE_SIZE).unwrap();
        dirty.take();
        // From before the range into page 1, the inside of page 3, and from
        // page 7 past the end.
        dirty.mark_range(START - 4 * PAGE_SIZE..page(1) + 1);
        dirty.mark_range(page(3) + 1..page(3) + 2);
        dirty.mark_range(page(7) + 0x10..u64::MAX);
        dirty.mark_range(page(5)..page(5));
        assert_eq!(dirty.take(), [pages(0..2), pages(3..4), pages(7..8)]);
        assert_eq!(dirty.take(), []);
        dirty.mark_range(0..START);
        dirty.mark_range(page(8)..u64::MAX);
        assert_eq!(dirty.take(), [], "outside");
    }

    #[test]
    fn ranges_that_are_not_whole_pages_are_refused() {
        for (start, len) in [
            (START, 0),
            (START + 1, PAGE_SIZE),
            (START, PAGE_SIZE + 1),
            (u64::MAX - PAGE_SIZE + 1, PAGE_SIZE),
        ] {
            assert!(
                matches!(
                    DirtyPages::new(start, len),
                    Err(WatchError::BadRange { start: s, len: l }) if s == start && l == len
                ),
                "{start:#x}+{len:#x}"
            );
        }
    }
}
