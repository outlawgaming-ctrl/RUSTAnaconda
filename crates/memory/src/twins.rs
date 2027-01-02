//! Card-memory twins of title memory that the GPU only reads, as pure logic
//! (docs/design.md §2.2, §2.5; docs/shader-draw-form.md §12.4 step 67.5).
//!
//! A held region the GPU only reads may get a twin: a buffer in card
//! memory that its readers bind in place of the buffer over the title's
//! pages: draws, and dispatches whose tables of learned commits hold it
//! (§12.4 step 123).
//! The title's pages stay the truth. Before each execute, the pages the
//! CPU wrote since the last copy (the OS's write watch lists them) are
//! copied into the twin on the GPU.
//!
//! Here: what a use of a region does to its twin ([`Twin::bind`]), how
//! the written pages (`anaconda_watch` finds and joins them) become a few
//! large copies ([`coalesce`]), whether a
//! twin fits the card's budget ([`fits`]), and the counts the
//! `[measure]` lines say ([`TwinCounts`]).

use crate::sections::SECTION_BYTES;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Written runs whose gap is at most this many bytes are copied as one:
/// at most one console page (64 KiB) more copied for one copy fewer.
pub const MERGE_GAP_BYTES: u64 = 64 << 10;

/// The block the middle level of the dirty hierarchy counts and widens
/// runs to: 64 KiB.
pub const BLOCK_BYTES: u64 = 64 << 10;

/// The most copies one region gets at one execute before its runs are
/// widened to [`BLOCK_BYTES`], then to [`SECTION_BYTES`].
pub const RUNS_MOST: usize = 64;

/// The page the OS's write watch lists writes in: 4 KiB.
pub const PAGE_BYTES: u64 = 4 << 10;

/// Card memory kept free of twins, for the resolver's targets, pipelines
/// and the swap chain: 1 GiB.
pub const TWIN_RESERVE_BYTES: u64 = 1 << 30;

/// How a region is used by GPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// A draw reads it (memory, second region or index buffer), or a
    /// dispatch by its table of learned commits.
    Read,
    /// A dispatch, or a draw whose vertices store, is given it as a region
    /// to write, or a value write names it.
    Write,
}

/// Why a region keeps the in-place path, in system RAM, for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// The GPU writes it: a twin would need the tracked readback of §2.3
    /// (`Hatch::TwinGpuWritten`).
    GpuWritten,
    /// The OS does not watch its writes: a section view, a placeholder, a
    /// reserve made without the flag (`Hatch::TwinNotWatched`).
    NotWatched,
    /// It did not fit the card's budget, or its buffer was refused
    /// (`Hatch::TwinSpilled`). Tried again once its heap is opened again.
    Spilled,
    /// Its copy-in failed: the watch read, the copy list or its send
    /// (`Hatch::TwinCopyFailed`).
    CopyFailed,
    /// More file reads were in flight than the host tracks
    /// ([`crate::reads::READS_MOST`]), so a read the OS writes past the
    /// watch could be missed and every twin left (`Hatch::TwinUnseenReads`).
    UnseenReads,
}

impl Kept {
    /// Every reason, in the order [`TwinCounts`] keeps them.
    pub const ALL: [Kept; 5] = [
        Kept::GpuWritten,
        Kept::NotWatched,
        Kept::Spilled,
        Kept::CopyFailed,
        Kept::UnseenReads,
    ];

    /// The reason's position in [`Self::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// The reason as the sections line says it.
    pub fn name(self) -> &'static str {
        match self {
            Kept::GpuWritten => "GPU-written",
            Kept::NotWatched => "not watched",
            Kept::Spilled => "spilled",
            Kept::CopyFailed => "copy failed",
            Kept::UnseenReads => "unseen reads",
        }
    }
}

/// A region's twin, `T` its buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Twin<T> {
    /// Nothing has read it ([`Use::Read`]) since it was opened.
    #[default]
    None,
    /// It was read: the next execute makes its twin.
    Wanted,
    /// Its readers bind this twin.
    Made(T),
    /// The GPU writes it and nothing has read it: not counted until
    /// something does, as only a region that is read is a twin's to keep.
    Written,
    /// It keeps the in-place path while it is held.
    Never(Kept),
}

/// What one use did to a region's twin ([`Twin::bind`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound<T> {
    /// The twin to bind in place of the in-place buffer, if any.
    pub twin: Option<T>,
    /// The region became wanted: the next execute makes its twin.
    pub wanted: bool,
    /// The region left the twins for good at this use.
    pub kept: Option<Kept>,
    /// The twin made before, which lists in flight may still read: let go
    /// of once the GPU has settled.
    pub retired: Option<T>,
}

impl<T> Bound<T> {
    fn nothing() -> Bound<T> {
        Bound {
            twin: None,
            wanted: false,
            kept: None,
            retired: None,
        }
    }
}

impl<T: Clone> Twin<T> {
    /// A use of the region: a read answers the twin when there is one and
    /// wants one when there is none; a write keeps the region in RAM for
    /// good and retires its twin.
    pub fn bind(&mut self, used: Use) -> Bound<T> {
        match (used, &*self) {
            (Use::Write, _) => self.keep(Kept::GpuWritten),
            (Use::Read, Twin::Written) => {
                *self = Twin::Never(Kept::GpuWritten);
                Bound {
                    kept: Some(Kept::GpuWritten),
                    ..Bound::nothing()
                }
            }
            (Use::Read, Twin::None) => {
                *self = Twin::Wanted;
                Bound {
                    wanted: true,
                    ..Bound::nothing()
                }
            }
            (Use::Read, Twin::Made(twin)) => Bound {
                twin: Some(twin.clone()),
                ..Bound::nothing()
            },
            (Use::Read, Twin::Wanted | Twin::Never(_)) => Bound::nothing(),
        }
    }

    /// Keeps the region in RAM for `why`, retiring its twin. A region kept
    /// already keeps its first reason, and is not said again. A GPU write
    /// of a region nothing read is only remembered ([`Twin::Written`]).
    pub fn keep(&mut self, why: Kept) -> Bound<T> {
        match (why, &*self) {
            (_, Twin::Never(_)) => return Bound::nothing(),
            (Kept::GpuWritten, Twin::None | Twin::Written) => {
                *self = Twin::Written;
                return Bound::nothing();
            }
            _ => {}
        }
        let retired = match std::mem::replace(self, Twin::Never(why)) {
            Twin::Made(twin) => Some(twin),
            _ => None,
        };
        Bound {
            kept: Some(why),
            retired,
            ..Bound::nothing()
        }
    }

    /// The region's heap was closed (new pages committed in it, or a free
    /// touched it): a twin made goes, and the next read wants one again,
    /// copied whole. A region spilled tries again then, as the budget may
    /// have room; one kept in RAM for another reason stays so.
    pub fn closed(&mut self) -> Option<T> {
        match std::mem::take(self) {
            Twin::Made(twin) => Some(twin),
            Twin::Never(Kept::Spilled) | Twin::None | Twin::Wanted => None,
            kept @ (Twin::Never(_) | Twin::Written) => {
                *self = kept;
                None
            }
        }
    }
}

/// A run of a region's bytes to copy: `bytes` from `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// The first byte, from the region's base.
    pub offset: u64,
    /// Bytes in the run.
    pub bytes: u64,
}

impl Run {
    fn end(&self) -> u64 {
        self.offset + self.bytes
    }
}

/// A region's written pages as copies ([`coalesce`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dirty {
    /// The copies, ascending, none overlapping.
    pub runs: Vec<Run>,
    /// Written pages.
    pub pages: u64,
    /// 64 KiB blocks with a written page.
    pub blocks: u64,
    /// 2 MiB sections with a written page.
    pub sections: u64,
}

impl Dirty {
    /// The bytes the copies move.
    pub fn bytes(&self) -> u64 {
        self.runs.iter().map(|r| r.bytes).sum()
    }
}

/// The copies that bring every written page of a region of `region_len`
/// bytes into its twin: `written` are the written ranges' offsets from the
/// region's base, in whole [`PAGE_BYTES`] pages, ascending and apart, as
/// `anaconda_watch` takes them. Runs at most [`MERGE_GAP_BYTES`] apart
/// join; past [`RUNS_MOST`] runs they are widened to [`BLOCK_BYTES`], then
/// to [`SECTION_BYTES`]. The last run is cut to the region. A range out of
/// order or outside the region is an error: the caller then copies the
/// region whole.
pub fn coalesce(written: &[Range<u64>], region_len: u64) -> Result<Dirty, String> {
    let mut end = 0;
    for range in written {
        if range.start < end || range.end <= range.start || range.end > region_len {
            return Err(format!(
                "a written range {:#x}..{:#x} is out of order or outside the {region_len:#x}-byte region",
                range.start, range.end
            ));
        }
        end = range.end;
    }
    let as_run = |r: &Range<u64>| Run {
        offset: r.start,
        bytes: r.end - r.start,
    };
    let mut runs = joined(written.iter().map(as_run), MERGE_GAP_BYTES);
    for grain in [BLOCK_BYTES, SECTION_BYTES] {
        if runs.len() <= RUNS_MOST {
            break;
        }
        runs = joined(runs.into_iter().map(|r| widened(r, grain)), 0);
    }
    for run in &mut runs {
        run.bytes = run.end().min(region_len) - run.offset;
    }
    Ok(Dirty {
        runs,
        pages: written
            .iter()
            .map(|r| (r.end - r.start).div_ceil(PAGE_BYTES))
            .sum(),
        blocks: distinct(written, BLOCK_BYTES),
        sections: distinct(written, SECTION_BYTES),
    })
}

/// How many `grain`s ascending, apart `ranges` touch.
fn distinct(ranges: &[Range<u64>], grain: u64) -> u64 {
    let mut count = 0;
    let mut last: Option<u64> = None;
    for range in ranges {
        let first = range.start / grain;
        let end = (range.end - 1) / grain;
        let from = match last {
            Some(last) if last >= first => last + 1,
            _ => first,
        };
        count += (end + 1).saturating_sub(from);
        last = Some(end.max(last.unwrap_or(0)));
    }
    count
}

/// `run` grown out to whole `grain`s.
fn widened(run: Run, grain: u64) -> Run {
    let offset = run.offset / grain * grain;
    let end = run.end().div_ceil(grain) * grain;
    Run {
        offset,
        bytes: end - offset,
    }
}

/// Ascending `runs`, each joined with the next when at most `gap` bytes
/// lie between them.
fn joined(runs: impl Iterator<Item = Run>, gap: u64) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.offset <= last.end().saturating_add(gap) => {
                last.bytes = last.end().max(run.end()) - last.offset;
            }
            _ => out.push(run),
        }
    }
    out
}

/// Whether a twin of `bytes` fits the card's `budget`, which the process
/// uses `usage` of, with `pending` bytes of twins wanted at the same
/// execute and [`TWIN_RESERVE_BYTES`] kept free (design §2.5).
pub fn fits(budget: u64, usage: u64, bytes: u64, pending: u64) -> bool {
    usage
        .saturating_add(pending)
        .saturating_add(bytes)
        .saturating_add(TWIN_RESERVE_BYTES)
        <= budget
}

/// Whether a twin of `bytes` keeps all twins within `cap` bytes
/// (`ANACONDA_VRAM_MIB`), with `held` bytes of twins made and `pending`
/// wanted at the same execute. A cap of 0 sets no cap: the card's budget
/// ([`fits`]) still holds.
pub fn within_cap(cap: u64, held: u64, bytes: u64, pending: u64) -> bool {
    cap == 0 || held.saturating_add(pending).saturating_add(bytes) <= cap
}

/// The twins' running totals, shared by `Arc` between the heaps and the
/// copy job: atomics, so the measure line never waits for either.
#[derive(Debug, Default)]
pub struct TwinCounts {
    twins: AtomicU64,
    twin_bytes: AtomicU64,
    made: AtomicU64,
    copied_bytes: AtomicU64,
    copies: AtomicU64,
    most_in_execute: AtomicU64,
    pages: AtomicU64,
    blocks: AtomicU64,
    sections: AtomicU64,
    whole_copies: AtomicU64,
    whole_bytes: AtomicU64,
    kept: [(AtomicU64, AtomicU64); Kept::ALL.len()],
    job_nanos: AtomicU64,
    create_nanos: AtomicU64,
    reads: AtomicU64,
    most_reads_in_flight: AtomicU64,
    read_marked_bytes: AtomicU64,
}

/// Adds `n` to `counter`.
fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

/// `d` in nanoseconds, saturating.
fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

impl TwinCounts {
    /// A twin of `bytes` was made, taking `took`.
    pub fn made(&self, bytes: u64, took: Duration) {
        add(&self.twins, 1);
        add(&self.twin_bytes, bytes);
        add(&self.made, 1);
        add(&self.create_nanos, nanos(took));
    }

    /// A twin of `bytes` was let go of.
    pub fn gone(&self, bytes: u64) {
        self.twins.fetch_sub(1, Ordering::Relaxed);
        self.twin_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// A region of `bytes` keeps the in-place path for `why`.
    pub fn kept(&self, why: Kept, bytes: u64) {
        let (count, sum) = &self.kept[why.index()];
        add(count, 1);
        add(sum, bytes);
    }

    /// A region's written pages were copied in as `dirty`.
    pub fn copied(&self, dirty: &Dirty) {
        add(&self.copied_bytes, dirty.bytes());
        add(&self.copies, dirty.runs.len() as u64);
        add(&self.pages, dirty.pages);
        add(&self.blocks, dirty.blocks);
        add(&self.sections, dirty.sections);
    }

    /// A region of `bytes` was copied in whole: a new twin, a watch read
    /// that failed or came back full.
    pub fn copied_whole(&self, bytes: u64) {
        add(&self.copied_bytes, bytes);
        add(&self.copies, 1);
        add(&self.whole_copies, 1);
        add(&self.whole_bytes, bytes);
    }

    /// One execute's copy job moved `bytes` and took `took`.
    pub fn job(&self, bytes: u64, took: Duration) {
        self.most_in_execute.fetch_max(bytes, Ordering::Relaxed);
        add(&self.job_nanos, nanos(took));
    }

    /// A file read was tracked, with `in_flight` reads then in flight
    /// ([`crate::reads::PendingReads`]).
    pub fn read_tracked(&self, in_flight: u64) {
        add(&self.reads, 1);
        self.most_reads_in_flight
            .fetch_max(in_flight, Ordering::Relaxed);
    }

    /// A copy job marked `bytes` of a twin dirty for file reads.
    pub fn read_marked(&self, bytes: u64) {
        add(&self.read_marked_bytes, bytes);
    }

    /// The totals now.
    pub fn seen(&self) -> TwinsSeen {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        TwinsSeen {
            twins: load(&self.twins),
            twin_bytes: load(&self.twin_bytes),
            made: load(&self.made),
            copied_bytes: load(&self.copied_bytes),
            copies: load(&self.copies),
            most_in_execute: load(&self.most_in_execute),
            pages: load(&self.pages),
            blocks: load(&self.blocks),
            sections: load(&self.sections),
            whole_copies: load(&self.whole_copies),
            whole_bytes: load(&self.whole_bytes),
            kept: self.kept.each_ref().map(|(n, b)| (load(n), load(b))),
            job: Duration::from_nanos(load(&self.job_nanos)),
            create: Duration::from_nanos(load(&self.create_nanos)),
            reads: load(&self.reads),
            most_reads_in_flight: load(&self.most_reads_in_flight),
            read_marked_bytes: load(&self.read_marked_bytes),
        }
    }
}

/// [`TwinCounts`] as read for one line: running totals, so the copies of
/// a frame are the difference of two lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TwinsSeen {
    /// Twins now.
    pub twins: u64,
    /// Their bytes, in card memory.
    pub twin_bytes: u64,
    /// Twins made in the run.
    pub made: u64,
    /// Bytes copied in.
    pub copied_bytes: u64,
    /// Copies made.
    pub copies: u64,
    /// The most bytes one execute's job copied.
    pub most_in_execute: u64,
    /// Written 4 KiB pages copied.
    pub pages: u64,
    /// 64 KiB blocks they were in.
    pub blocks: u64,
    /// 2 MiB sections they were in.
    pub sections: u64,
    /// Regions copied whole.
    pub whole_copies: u64,
    /// Their bytes.
    pub whole_bytes: u64,
    /// Regions kept in RAM and their bytes, by [`Kept::ALL`].
    pub kept: [(u64, u64); Kept::ALL.len()],
    /// The copy jobs' time.
    pub job: Duration,
    /// The twins' creation time.
    pub create: Duration,
    /// File reads tracked for the twins.
    pub reads: u64,
    /// The most of them in flight at once.
    pub most_reads_in_flight: u64,
    /// Twin bytes the copy jobs marked dirty for them.
    pub read_marked_bytes: u64,
}

impl fmt::Display for TwinsSeen {
    /// The text the `[measure] sections` line ends with: sizes and counts
    /// only, as running totals.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            ", twins {} of {:#x} bytes (made {}), copied in {:#x} bytes in {} copies \
             (most {:#x} in one execute), dirty pages {} in {} blocks and {} sections, \
             whole copies {} of {:#x} bytes",
            self.twins,
            self.twin_bytes,
            self.made,
            self.copied_bytes,
            self.copies,
            self.most_in_execute,
            self.pages,
            self.blocks,
            self.sections,
            self.whole_copies,
            self.whole_bytes,
        )?;
        write!(f, ", kept in RAM")?;
        for (i, (why, (count, bytes))) in Kept::ALL.iter().zip(self.kept).enumerate() {
            let lead = if i == 0 { ":" } else { "," };
            write!(f, "{lead} {} {count} of {bytes:#x} bytes", why.name())?;
        }
        write!(
            f,
            ", file reads {} (most {} in flight) marking {:#x} bytes",
            self.reads, self.most_reads_in_flight, self.read_marked_bytes
        )?;
        write!(
            f,
            ", copy jobs {} ms, twins made in {} ms",
            self.job.as_millis(),
            self.create.as_millis()
        )
    }
}

// A written range list often holds one range.
#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = PAGE_BYTES;
    const REGION: u64 = 64 << 20;

    /// The ranges of `pages`, ascending page offsets, joined where they
    /// touch, as `anaconda_watch` takes them.
    fn ranges(pages: &[u64]) -> Vec<Range<u64>> {
        let mut out: Vec<Range<u64>> = Vec::new();
        for &page in pages {
            match out.last_mut() {
                Some(last) if last.end == page => last.end += PAGE,
                _ => out.push(page..page + PAGE),
            }
        }
        out
    }

    fn dirty(pages: &[u64], region: u64) -> Dirty {
        coalesce(&ranges(pages), region).unwrap()
    }

    fn runs(pages: &[u64], region: u64) -> Vec<(u64, u64)> {
        dirty(pages, region)
            .runs
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect()
    }

    #[test]
    fn no_pages_give_no_copy() {
        assert_eq!(coalesce(&[], REGION).unwrap(), Dirty::default());
    }

    #[test]
    fn one_page_is_one_copy() {
        assert_eq!(runs(&[0x3000], REGION), [(0x3000, PAGE)]);
    }

    #[test]
    fn a_joined_range_is_one_copy() {
        assert_eq!(runs(&[0x1000, 0x2000, 0x3000], REGION), [(0x1000, 0x3000)]);
        assert_eq!(dirty(&[0x1000, 0x2000, 0x3000], REGION).pages, 3);
    }

    #[test]
    fn a_gap_at_the_bound_joins_and_one_page_more_does_not() {
        let at_bound = PAGE + MERGE_GAP_BYTES;
        assert_eq!(runs(&[0, at_bound], REGION), [(0, at_bound + PAGE)]);
        let past = at_bound + PAGE;
        assert_eq!(runs(&[0, past], REGION), [(0, PAGE), (past, PAGE)]);
    }

    #[test]
    fn the_last_run_is_cut_to_the_region() {
        // Runs widened to sections past a region that ends inside its last
        // section: the copy stops at the region's end.
        let pages = spread(RUNS_MOST as u64 + 1, 2 * BLOCK_BYTES);
        let region = pages.last().unwrap() + PAGE;
        let last = *dirty(&pages, region).runs.last().unwrap();
        assert_eq!(last.end(), region);
        assert!(region % SECTION_BYTES != 0);
    }

    #[test]
    fn a_range_outside_the_region_or_out_of_order_is_refused() {
        let e = coalesce(&[0x2000..0x3000], 0x2000).unwrap_err();
        assert!(e.contains("outside"), "{e}");
        assert!(coalesce(&[0x1000..0x3000], 0x2000).is_err(), "runs past");
        assert!(coalesce(&[0x2000..0x3000, 0..0x1000], REGION).is_err());
        assert!(coalesce(&[0..0x2000, 0x1000..0x3000], REGION).is_err());
        assert!(coalesce(&[0x1000..0x1000], REGION).is_err(), "empty");
    }

    /// `n` pages, each further apart than the merge gap.
    fn spread(n: u64, step: u64) -> Vec<u64> {
        (0..n).map(|i| i * step).collect()
    }

    #[test]
    fn past_the_most_runs_they_widen_to_blocks_then_sections() {
        let apart = MERGE_GAP_BYTES + 2 * PAGE;
        let most = RUNS_MOST as u64;
        let under = dirty(&spread(most, apart), REGION);
        assert_eq!(under.runs.len(), RUNS_MOST, "at the bound: page runs");
        assert!(under.runs.iter().all(|r| r.bytes == PAGE));

        // One block apart each, one run more: blocks join only neighbours,
        // so with a block between each they stay apart and go to sections.
        let over = dirty(&spread(most + 1, 2 * BLOCK_BYTES), REGION);
        assert!(over.runs.len() <= RUNS_MOST, "{}", over.runs.len());
        assert!(over.runs.iter().all(|r| r.offset % SECTION_BYTES == 0));

        // Pages in neighbouring blocks: widened to blocks, they join.
        let blocks = dirty(&spread(most + 1, apart), REGION);
        assert!(blocks.runs.len() <= RUNS_MOST);
        assert!(blocks
            .runs
            .iter()
            .all(|r| r.offset % BLOCK_BYTES == 0 && r.bytes % BLOCK_BYTES == 0));
        assert!(blocks
            .runs
            .iter()
            .any(|r| r.offset % SECTION_BYTES != 0 || r.bytes % SECTION_BYTES != 0));
    }

    #[test]
    fn the_levels_are_counted() {
        let found = dirty(&[0, PAGE, BLOCK_BYTES, SECTION_BYTES], REGION);
        assert_eq!((found.pages, found.blocks, found.sections), (4, 3, 2));
        // One range across a block and a section boundary, and one more
        // in its last block.
        let across = [
            BLOCK_BYTES - PAGE..SECTION_BYTES + PAGE,
            SECTION_BYTES + 2 * PAGE..SECTION_BYTES + 3 * PAGE,
        ];
        let found = coalesce(&across, REGION).unwrap();
        let blocks = SECTION_BYTES / BLOCK_BYTES + 1;
        assert_eq!(
            (found.pages, found.blocks, found.sections),
            (499, blocks, 2)
        );
    }

    #[test]
    fn every_written_page_lies_in_a_copy() {
        let step = 3 * PAGE + 0x1000 * 7;
        for count in [1, 5, 63, 64, 65, 200, 3000] {
            let mut pages: Vec<u64> = (0..count)
                .map(|i| (i * step * 13) % REGION / PAGE * PAGE)
                .collect();
            pages.sort_unstable();
            pages.dedup();
            let found = dirty(&pages, REGION);
            for page in pages {
                assert!(
                    found
                        .runs
                        .iter()
                        .any(|r| r.offset <= page && page + PAGE <= r.end()),
                    "page {page:#x} of {count} not copied"
                );
            }
            assert!(found.runs.windows(2).all(|w| w[0].end() <= w[1].offset));
        }
    }

    #[test]
    fn a_twin_fits_up_to_the_budget_less_the_reserve() {
        let budget = 4 * TWIN_RESERVE_BYTES;
        let room = budget - TWIN_RESERVE_BYTES - 100;
        assert!(fits(budget, 100, room, 0), "at the bound");
        assert!(!fits(budget, 100, room + 1, 0), "one byte over");
        assert!(!fits(budget, 100, room, 1), "pending added");
        assert!(!fits(budget, u64::MAX, 1, 0), "saturates");
        assert!(!fits(0, 0, 1, 0), "budget 0");
    }

    #[test]
    fn twins_stay_within_the_cap_and_a_cap_of_0_sets_none() {
        let cap = 10 * PAGE_BYTES;
        assert!(
            within_cap(cap, 4 * PAGE_BYTES, 5 * PAGE_BYTES, PAGE_BYTES),
            "at the cap"
        );
        assert!(
            !within_cap(cap, 4 * PAGE_BYTES, 5 * PAGE_BYTES, PAGE_BYTES + 1),
            "one byte over"
        );
        assert!(!within_cap(cap, u64::MAX, 1, 0), "saturates");
        assert!(within_cap(0, u64::MAX, u64::MAX, u64::MAX), "no cap");
    }

    #[test]
    fn a_read_wants_a_twin_then_binds_it() {
        let mut twin: Twin<u32> = Twin::None;
        let first = twin.bind(Use::Read);
        assert!(first.wanted && first.twin.is_none());
        assert_eq!(twin, Twin::Wanted);
        assert_eq!(twin.bind(Use::Read), Bound::nothing(), "wanted once");
        twin = Twin::Made(7);
        assert_eq!(twin.bind(Use::Read).twin, Some(7));
    }

    #[test]
    fn a_write_keeps_the_region_in_ram_once_and_retires_its_twin() {
        for (before, retired) in [(Twin::Wanted, None), (Twin::Made(7), Some(7))] {
            let mut twin: Twin<u32> = before.clone();
            let bound = twin.bind(Use::Write);
            assert_eq!(bound.kept, Some(Kept::GpuWritten), "{before:?}");
            assert_eq!(bound.retired, retired, "{before:?}");
            assert!(bound.twin.is_none());
            assert_eq!(twin, Twin::Never(Kept::GpuWritten));
            assert_eq!(twin.bind(Use::Write), Bound::nothing(), "counted once");
            assert_eq!(twin.bind(Use::Read), Bound::nothing(), "in place for good");
        }
        let mut spilled: Twin<u32> = Twin::Never(Kept::Spilled);
        assert_eq!(spilled.bind(Use::Write), Bound::nothing());
        assert_eq!(spilled, Twin::Never(Kept::Spilled), "first reason kept");
    }

    #[test]
    fn a_write_of_a_region_no_draw_read_is_counted_at_its_first_read() {
        for write in [
            |t: &mut Twin<u32>| t.bind(Use::Write),
            |t: &mut Twin<u32>| t.keep(Kept::GpuWritten),
        ] {
            let mut twin: Twin<u32> = Twin::None;
            assert_eq!(write(&mut twin), Bound::nothing(), "not counted");
            assert_eq!(twin, Twin::Written);
            assert_eq!(write(&mut twin), Bound::nothing());
            assert_eq!(twin.closed(), None);
            assert_eq!(twin, Twin::Written, "still GPU-written after a close");
            let read = twin.bind(Use::Read);
            assert_eq!(read.kept, Some(Kept::GpuWritten));
            assert!(read.twin.is_none() && !read.wanted);
            assert_eq!(twin.bind(Use::Read), Bound::nothing(), "counted once");
        }
    }

    #[test]
    fn a_close_lets_a_twin_go_and_keeps_a_region_in_ram() {
        let mut made: Twin<u32> = Twin::Made(7);
        assert_eq!(made.closed(), Some(7));
        assert_eq!(made, Twin::None, "wanted again at the next read");
        let mut wanted: Twin<u32> = Twin::Wanted;
        assert_eq!(wanted.closed(), None);
        assert_eq!(wanted, Twin::None);
        for why in [
            Kept::GpuWritten,
            Kept::NotWatched,
            Kept::CopyFailed,
            Kept::UnseenReads,
        ] {
            let mut kept: Twin<u32> = Twin::Never(why);
            assert_eq!(kept.closed(), None);
            assert_eq!(kept, Twin::Never(why));
        }
        let mut spilled: Twin<u32> = Twin::Never(Kept::Spilled);
        assert_eq!(spilled.closed(), None);
        assert_eq!(spilled, Twin::None, "tried again at the next open");
    }

    #[test]
    fn the_counts_read_as_running_totals() {
        let counts = TwinCounts::default();
        counts.made(0x10000, Duration::from_millis(2));
        counts.made(0x20000, Duration::ZERO);
        counts.gone(0x10000);
        counts.copied_whole(0x20000);
        counts.copied(&dirty(&[0, PAGE], REGION));
        counts.job(0x2000, Duration::from_millis(1));
        counts.job(0x1000, Duration::from_millis(1));
        counts.kept(Kept::GpuWritten, 0x4000);
        counts.kept(Kept::Spilled, 0x8000);
        counts.read_tracked(3);
        counts.read_tracked(1);
        counts.read_marked(0x3000);
        let seen = counts.seen();
        assert_eq!((seen.twins, seen.twin_bytes, seen.made), (1, 0x20000, 2));
        assert_eq!((seen.copied_bytes, seen.copies), (0x22000, 2));
        assert_eq!(seen.most_in_execute, 0x2000);
        assert_eq!((seen.whole_copies, seen.whole_bytes), (1, 0x20000));
        assert_eq!(
            seen.to_string(),
            ", twins 1 of 0x20000 bytes (made 2), copied in 0x22000 bytes in 2 copies \
             (most 0x2000 in one execute), dirty pages 2 in 1 blocks and 1 sections, \
             whole copies 1 of 0x20000 bytes, kept in RAM: GPU-written 1 of 0x4000 bytes, \
             not watched 0 of 0x0 bytes, spilled 1 of 0x8000 bytes, \
             copy failed 0 of 0x0 bytes, unseen reads 0 of 0x0 bytes, \
             file reads 2 (most 3 in flight) marking 0x3000 bytes, copy jobs 2 ms, twins made in 2 ms"
        );
    }
}
