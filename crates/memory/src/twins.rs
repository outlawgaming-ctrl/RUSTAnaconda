//! Card-memory twins of title memory that only draws read, as pure logic
//! (docs/design.md §2.2, §2.5; docs/shader-draw-form.md §12.4 step 67.5).
//!
//! A held region the GPU only reads may get a twin: a buffer in card
//! memory that draws bind in place of the buffer over the title's pages.
//! The title's pages stay the truth. Before each execute, the pages the
//! CPU wrote since the last copy (the OS's write watch lists them) are
//! copied into the twin on the GPU.
//!
//! Here: what a use of a region does to its twin ([`Twin::bind`]), how
//! the written pages become a few large copies ([`coalesce`]), whether a
//! twin fits the card's budget ([`fits`]), and the counts the
//! `[measure]` lines say ([`TwinCounts`]).

use crate::sections::SECTION_BYTES;
use std::fmt;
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

/// Card memory kept free of twins, for the resolver's targets, pipelines
/// and the swap chain: 1 GiB.
pub const TWIN_RESERVE_BYTES: u64 = 1 << 30;

/// How a region is used by GPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// A draw reads it (memory, second region or index buffer).
    Read,
    /// A dispatch is given it, or a value write names it.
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
    /// (`Hatch::TwinSpilled`).
    Spilled,
    /// A watch read failed: it was copied whole and left the twins
    /// (`Hatch::TwinWatchFailed`).
    WatchFailed,
}

impl Kept {
    /// Every reason, in the order [`TwinCounts`] keeps them.
    pub const ALL: [Kept; 4] = [
        Kept::GpuWritten,
        Kept::NotWatched,
        Kept::Spilled,
        Kept::WatchFailed,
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
            Kept::WatchFailed => "watch failed",
        }
    }
}

/// A region's twin, `T` its buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Twin<T> {
    /// No draw has read it since it was opened.
    #[default]
    None,
    /// A draw read it: the next execute makes its twin.
    Wanted,
    /// Draws bind this twin.
    Made(T),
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
    /// already keeps its first reason, and is not said again.
    pub fn keep(&mut self, why: Kept) -> Bound<T> {
        if matches!(self, Twin::Never(_)) {
            return Bound::nothing();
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
    /// copied whole. A region kept in RAM stays so.
    pub fn closed(&mut self) -> Option<T> {
        match std::mem::take(self) {
            Twin::Made(twin) => Some(twin),
            Twin::Never(why) => {
                *self = Twin::Never(why);
                None
            }
            Twin::None | Twin::Wanted => None,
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
/// bytes into its twin: `pages` are the written pages' offsets from the
/// region's base, each `page_bytes` long, in any order. Neighbours join,
/// then runs at most [`MERGE_GAP_BYTES`] apart; past [`RUNS_MOST`] runs
/// they are widened to [`BLOCK_BYTES`], then to [`SECTION_BYTES`]. The
/// last run is cut to the region. A page outside the region, or a page
/// size of 0, is an error: the caller then copies the region whole.
pub fn coalesce(mut pages: Vec<u64>, page_bytes: u64, region_len: u64) -> Result<Dirty, String> {
    if page_bytes == 0 {
        return Err("a page size of 0".into());
    }
    pages.sort_unstable();
    pages.dedup();
    if let Some(&outside) = pages.iter().find(|&&p| p >= region_len) {
        return Err(format!(
            "a written page at {outside:#x} lies outside the {region_len:#x}-byte region"
        ));
    }
    let distinct = |grain: u64| {
        let mut grains: Vec<u64> = pages.iter().map(|p| p / grain).collect();
        grains.dedup();
        grains.len() as u64
    };
    let pages_run = pages.iter().map(|&offset| Run {
        offset,
        bytes: page_bytes,
    });
    let mut runs = joined(pages_run, MERGE_GAP_BYTES);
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
        pages: pages.len() as u64,
        blocks: distinct(BLOCK_BYTES),
        sections: distinct(SECTION_BYTES),
    })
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
            ", copy jobs {} ms, twins made in {} ms",
            self.job.as_millis(),
            self.create.as_millis()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 4096;
    const REGION: u64 = 64 << 20;

    fn runs(pages: &[u64], region: u64) -> Vec<(u64, u64)> {
        coalesce(pages.to_vec(), PAGE, region)
            .unwrap()
            .runs
            .iter()
            .map(|r| (r.offset, r.bytes))
            .collect()
    }

    #[test]
    fn no_pages_give_no_copy() {
        assert_eq!(
            coalesce(Vec::new(), PAGE, REGION).unwrap(),
            Dirty::default()
        );
    }

    #[test]
    fn one_page_is_one_copy() {
        assert_eq!(runs(&[0x3000], REGION), [(0x3000, PAGE)]);
    }

    #[test]
    fn neighbours_join() {
        assert_eq!(runs(&[0x1000, 0x2000, 0x3000], REGION), [(0x1000, 0x3000)]);
    }

    #[test]
    fn a_gap_at_the_bound_joins_and_one_page_more_does_not() {
        let at_bound = PAGE + MERGE_GAP_BYTES;
        assert_eq!(runs(&[0, at_bound], REGION), [(0, at_bound + PAGE)]);
        let past = at_bound + PAGE;
        assert_eq!(runs(&[0, past], REGION), [(0, PAGE), (past, PAGE)]);
    }

    #[test]
    fn unsorted_and_repeated_pages_are_taken() {
        assert_eq!(
            runs(&[0x3000, 0x1000, 0x3000, 0x2000], REGION),
            [(0x1000, 0x3000)]
        );
        let dirty = coalesce(vec![0x3000, 0x3000], PAGE, REGION).unwrap();
        assert_eq!(dirty.pages, 1);
    }

    #[test]
    fn the_last_run_is_cut_to_the_region() {
        // A region whose last page is short: the copy stops at its end.
        assert_eq!(runs(&[0x1000], 0x1800), [(0x1000, 0x800)]);
    }

    #[test]
    fn a_page_outside_the_region_is_refused() {
        let e = coalesce(vec![0x2000], PAGE, 0x2000).unwrap_err();
        assert!(e.contains("outside"), "{e}");
        assert!(coalesce(vec![0], 0, 0x2000).is_err(), "page size 0");
    }

    /// `n` pages, each further apart than the merge gap.
    fn spread(n: u64, step: u64) -> Vec<u64> {
        (0..n).map(|i| i * step).collect()
    }

    #[test]
    fn past_the_most_runs_they_widen_to_blocks_then_sections() {
        let apart = MERGE_GAP_BYTES + 2 * PAGE;
        let most = RUNS_MOST as u64;
        let under = coalesce(spread(most, apart), PAGE, REGION).unwrap();
        assert_eq!(under.runs.len(), RUNS_MOST, "at the bound: page runs");
        assert!(under.runs.iter().all(|r| r.bytes == PAGE));

        // One block apart each, one run more: blocks join only neighbours,
        // so with a block between each they stay apart and go to sections.
        let over = coalesce(spread(most + 1, 2 * BLOCK_BYTES), PAGE, REGION).unwrap();
        assert!(over.runs.len() <= RUNS_MOST, "{}", over.runs.len());
        assert!(over.runs.iter().all(|r| r.offset % SECTION_BYTES == 0));

        // Pages in neighbouring blocks: widened to blocks, they join.
        let blocks = coalesce(spread(most + 1, apart), PAGE, REGION).unwrap();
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
        let pages = vec![0, PAGE, BLOCK_BYTES, SECTION_BYTES];
        let dirty = coalesce(pages, PAGE, REGION).unwrap();
        assert_eq!((dirty.pages, dirty.blocks, dirty.sections), (4, 3, 2));
    }

    #[test]
    fn every_written_page_lies_in_a_copy() {
        let step = 3 * PAGE + 0x1000 * 7;
        for count in [1, 5, 63, 64, 65, 200, 3000] {
            let pages: Vec<u64> = (0..count)
                .map(|i| (i * step * 13) % REGION / PAGE * PAGE)
                .collect();
            let dirty = coalesce(pages.clone(), PAGE, REGION).unwrap();
            for page in pages {
                assert!(
                    dirty
                        .runs
                        .iter()
                        .any(|r| r.offset <= page && page + PAGE <= r.end()),
                    "page {page:#x} of {count} not copied"
                );
            }
            assert!(dirty.runs.windows(2).all(|w| w[0].end() <= w[1].offset));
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
        for (before, retired) in [
            (Twin::None, None),
            (Twin::Wanted, None),
            (Twin::Made(7), Some(7)),
        ] {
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
    fn a_close_lets_a_twin_go_and_keeps_a_region_in_ram() {
        let mut made: Twin<u32> = Twin::Made(7);
        assert_eq!(made.closed(), Some(7));
        assert_eq!(made, Twin::None, "wanted again at the next read");
        let mut wanted: Twin<u32> = Twin::Wanted;
        assert_eq!(wanted.closed(), None);
        assert_eq!(wanted, Twin::None);
        let mut kept: Twin<u32> = Twin::Never(Kept::NotWatched);
        assert_eq!(kept.closed(), None);
        assert_eq!(kept, Twin::Never(Kept::NotWatched));
    }

    #[test]
    fn the_counts_read_as_running_totals() {
        let counts = TwinCounts::default();
        counts.made(0x10000, Duration::from_millis(2));
        counts.made(0x20000, Duration::ZERO);
        counts.gone(0x10000);
        counts.copied_whole(0x20000);
        let dirty = coalesce(vec![0, PAGE], PAGE, REGION).unwrap();
        counts.copied(&dirty);
        counts.job(0x2000, Duration::from_millis(1));
        counts.job(0x1000, Duration::from_millis(1));
        counts.kept(Kept::GpuWritten, 0x4000);
        counts.kept(Kept::Spilled, 0x8000);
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
             watch failed 0 of 0x0 bytes, copy jobs 2 ms, twins made in 2 ms"
        );
    }
}
