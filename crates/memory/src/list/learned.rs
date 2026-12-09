//! The held commits a compute program's stops named
//! (docs/shader-draw-form.md §12.4 step 56). A wide compute entry reports
//! the last address its stopped waves' loads were not given; the host maps
//! it to the held commit there and keeps up to [`LEARNED_COMMITS_MOST`] of
//! them a program ([`LearnedCommits`]), and the program's later dispatches
//! are given them ([`learned_regions`]) after their named buffers' regions
//! and before a heap record's walk: a learned commit is one a wave is
//! known to have needed, the walk a guess. Pure logic, tested headless.

use super::resolve::{give_commit, CommitGiven, GivenRegion, OpenedFor};
use std::collections::HashMap;
use std::fmt;

/// The most held commits kept a program: a few, so a dispatch's regions
/// are not all taken by learned ones, and the list is walked at every
/// dispatch of the program.
pub const LEARNED_COMMITS_MOST: usize = 4;

/// The bytes whose address bits a dword-aligned address has clear.
const DWORD_ALIGN: u64 = 4;

/// What a reported address taught its program ([`LearnedCommits::missed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// In this held commit (base and bytes), now kept for the program.
    Learned((u64, u64)),
    /// In this held commit, already kept.
    Known((u64, u64)),
    /// In this held commit, kept in place of the program's oldest.
    Replaced((u64, u64)),
    /// In no held commit: nothing the host can give.
    Unheld,
    /// Its high half is 0: the wave widens such an address against each
    /// region's base, so no one commit is named.
    LowHalf,
    /// Not dword-aligned: the load's other stop.
    Unaligned,
    /// Inside this region the dispatch was given: not a missing region.
    InGiven(usize),
}

impl Miss {
    /// Whether it changed the program's commits: learned or replaced
    /// (`Hatch::RegionLearnedFromStop`).
    pub fn taught(self) -> bool {
        matches!(self, Miss::Learned(_) | Miss::Replaced(_))
    }
}

/// Up to [`LEARNED_COMMITS_MOST`] held commit bases a program, oldest
/// first, each one its stops named.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnedCommits {
    by_program: HashMap<usize, Vec<u64>>,
}

impl LearnedCommits {
    /// None yet.
    pub fn new() -> LearnedCommits {
        LearnedCommits::default()
    }

    /// What `address`, reported by a stopped dispatch of `program` given
    /// the regions `given` (base and bytes each), teaches it: not
    /// dword-aligned, a high half of 0, inside a given region, or in no
    /// held commit (`commit_of`, asked at most once) teaches nothing; else
    /// the held commit there is kept for the program, the oldest replaced
    /// past [`LEARNED_COMMITS_MOST`].
    pub fn missed(
        &mut self,
        program: usize,
        address: u64,
        given: &[(u64, u64)],
        commit_of: impl FnOnce(u64) -> Option<(u64, u64)>,
    ) -> Miss {
        if address % DWORD_ALIGN != 0 {
            return Miss::Unaligned;
        }
        if address >> u32::BITS == 0 {
            return Miss::LowHalf;
        }
        if let Some(region) = given
            .iter()
            .position(|&(base, len)| address >= base && address - base < len)
        {
            return Miss::InGiven(region);
        }
        let Some(commit) = commit_of(address) else {
            return Miss::Unheld;
        };
        let kept = self.by_program.entry(program).or_default();
        if kept.contains(&commit.0) {
            return Miss::Known(commit);
        }
        let full = kept.len() >= LEARNED_COMMITS_MOST;
        if full {
            kept.remove(0);
        }
        kept.push(commit.0);
        if full {
            Miss::Replaced(commit)
        } else {
            Miss::Learned(commit)
        }
    }

    /// The commit bases kept for `program`, oldest first.
    pub fn of(&self, program: usize) -> &[u64] {
        self.by_program.get(&program).map_or(&[], Vec::as_slice)
    }

    /// Drops `base` from `program`'s commits: a later dispatch found it in
    /// no held commit (the title freed it).
    pub fn forget(&mut self, program: usize, base: u64) {
        if let Some(kept) = self.by_program.get_mut(&program) {
            kept.retain(|&b| b != base);
        }
    }
}

/// What [`learned_regions`] gave a dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedGiven<R> {
    /// Every region given, those before first, in order.
    pub given: Vec<GivenRegion<R>>,
    /// The regions opened for learned commits.
    pub regions: usize,
    /// The learned bases in no held commit now: to forget.
    pub forgotten: Vec<u64>,
    /// Whether a learned commit did not fit in `most` regions: a wider
    /// entry would give it.
    pub wants_more: bool,
}

/// The regions a dispatch is given for its program's `learned` commit
/// bases ([`LearnedCommits::of`]), after `given`, its table's, view
/// heap's and named buffers', at most `most` in all: each base a given
/// region does not hold, in a held commit (`held`), gets the region `open`
/// gives there ([`OpenedFor::Learned`]). Never refused: one in no held
/// commit is to forget, one past `most` sets `wants_more`, one not opened
/// is left out. At most one `held` lookup and one `open` a base.
pub fn learned_regions<R, E>(
    mut given: Vec<GivenRegion<R>>,
    learned: &[u64],
    most: usize,
    held: impl Fn(u64) -> bool,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> LearnedGiven<R> {
    let (mut regions, mut forgotten, mut wants_more) = (0, Vec::new(), false);
    for &base in learned {
        let opened_for = OpenedFor::Learned;
        match give_commit(&mut given, base, most, &held, &mut open, &span, opened_for) {
            CommitGiven::Opened(_) => regions += 1,
            CommitGiven::Unheld => forgotten.push(base),
            CommitGiven::Full => wants_more = true,
            CommitGiven::Held(_) | CommitGiven::NotOpened => {}
        }
    }
    LearnedGiven {
        given,
        regions,
        forgotten,
        wants_more,
    }
}

/// The once-a-program-and-outcome line on a reported `address` and what
/// it taught ([`Miss`]); `kept` is the program's commits after it.
pub fn miss_line(address: u64, miss: Miss, kept: usize) -> String {
    let what = match miss {
        Miss::Learned((base, len)) => {
            format!("in held commit {base:#x}+{len:#x}, learned ({kept} of {LEARNED_COMMITS_MOST})")
        }
        Miss::Known((base, len)) => format!("in held commit {base:#x}+{len:#x}, known"),
        Miss::Replaced((base, len)) => {
            format!("in held commit {base:#x}+{len:#x}, replaced the oldest")
        }
        Miss::Unheld => "in no held commit".to_string(),
        Miss::LowHalf => "high half 0".to_string(),
        Miss::Unaligned => "not dword-aligned".to_string(),
        Miss::InGiven(region) => format!("inside region {region} given"),
    };
    format!("a wave was not given {address:#x}: {what}")
}

/// A run's learned regions so far (docs/shader-draw-form.md §12.4 step
/// 56), for its totals line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LearnedCounts {
    /// Regions made dispatches were given for learned commits.
    pub given: u64,
    /// Reports that taught a program a commit, the list not full.
    pub learned: u64,
    /// Reports that taught a program a commit in place of its oldest.
    pub replaced: u64,
    /// Reports that taught nothing: in no held commit, a high half of 0,
    /// not dword-aligned, or inside a region given.
    pub not_learnable: u64,
    /// Made dispatches on a default entry that reached a stop for a load
    /// not given: what widening a program to learn would serve.
    pub default_stopped: u64,
}

impl LearnedCounts {
    /// Counts what one report taught.
    pub fn add(&mut self, miss: Miss) {
        match miss {
            Miss::Learned(_) => self.learned += 1,
            Miss::Replaced(_) => self.replaced += 1,
            Miss::Known(_) => {}
            Miss::Unheld | Miss::LowHalf | Miss::Unaligned | Miss::InGiven(_) => {
                self.not_learnable += 1
            }
        }
    }

    /// Every count, summed: whether the totals line is due.
    pub fn total(&self) -> u64 {
        self.given + self.learned + self.replaced + self.not_learnable + self.default_stopped
    }
}

impl fmt::Display for LearnedCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "learned regions so far: given {}, learned {}, replaced {}, not learnable {}; \
             default-entry dispatches stopped for memory not given {}",
            self.given, self.learned, self.replaced, self.not_learnable, self.default_stopped
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic held commit, above 4 GiB.
    const COMMIT: (u64, u64) = (0x2_0000_0000, 0x10_0000);
    /// A region a dispatch was given, apart from [`COMMIT`].
    const GIVEN: (u64, u64) = (0x3_0000_0000, 0x1000);

    fn commit_at(at: u64) -> Option<(u64, u64)> {
        (at >= COMMIT.0 && at < COMMIT.0 + COMMIT.1).then_some(COMMIT)
    }

    #[test]
    fn an_address_in_a_held_commit_teaches_it_once() {
        let mut learned = LearnedCommits::new();
        let at = COMMIT.0 + 0x40;
        assert_eq!(
            learned.missed(7, at, &[GIVEN], commit_at),
            Miss::Learned(COMMIT)
        );
        assert_eq!(learned.of(7), [COMMIT.0]);
        assert_eq!(
            learned.missed(7, at + 4, &[GIVEN], commit_at),
            Miss::Known(COMMIT)
        );
        assert_eq!(learned.of(7), [COMMIT.0]);
        assert!(learned.of(8).is_empty(), "kept a program");
        assert!(Miss::Learned(COMMIT).taught() && !Miss::Known(COMMIT).taught());
    }

    #[test]
    fn an_address_that_names_no_one_commit_teaches_nothing_and_asks_no_lookup() {
        let mut learned = LearnedCommits::new();
        let never = |_| -> Option<(u64, u64)> { panic!("no lookup") };
        assert_eq!(learned.missed(1, COMMIT.0 + 2, &[], never), Miss::Unaligned);
        assert_eq!(learned.missed(1, 0x40, &[], never), Miss::LowHalf);
        assert_eq!(
            learned.missed(1, GIVEN.0 + GIVEN.1 - 4, &[COMMIT, GIVEN], never),
            Miss::InGiven(1)
        );
        assert_eq!(
            learned.missed(1, GIVEN.0 + GIVEN.1, &[GIVEN], |_| None),
            Miss::Unheld,
            "one past a given region is not inside it"
        );
        assert!(learned.of(1).is_empty());
        for miss in [
            Miss::Unaligned,
            Miss::LowHalf,
            Miss::InGiven(0),
            Miss::Unheld,
        ] {
            assert!(!miss.taught(), "{miss:?}");
        }
    }

    #[test]
    fn past_the_most_the_oldest_commit_is_replaced() {
        let mut learned = LearnedCommits::new();
        let commit = |n: u64| (COMMIT.0 + n * COMMIT.1, COMMIT.1);
        for n in 0..LEARNED_COMMITS_MOST as u64 {
            let miss = learned.missed(3, commit(n).0, &[], |_| Some(commit(n)));
            assert_eq!(miss, Miss::Learned(commit(n)));
        }
        let last = LEARNED_COMMITS_MOST as u64;
        let miss = learned.missed(3, commit(last).0, &[], |_| Some(commit(last)));
        assert_eq!(miss, Miss::Replaced(commit(last)));
        let kept: Vec<u64> = (1..=last).map(|n| commit(n).0).collect();
        assert_eq!(learned.of(3), kept, "the oldest out, the newest last");
        learned.forget(3, commit(2).0);
        learned.forget(9, commit(2).0);
        assert_eq!(learned.of(3).len(), LEARNED_COMMITS_MOST - 1);
        assert!(!learned.of(3).contains(&commit(2).0));
    }

    /// A region's span: the test's regions are their spans.
    fn span(region: &(u64, u64)) -> (u64, u64) {
        *region
    }

    fn table() -> Vec<GivenRegion<(u64, u64)>> {
        vec![GivenRegion {
            region: GIVEN,
            opened_for: OpenedFor::Table,
        }]
    }

    #[test]
    fn learned_commits_are_given_once_each_up_to_the_most_and_unheld_ones_forgotten() {
        let second = (COMMIT.0 + COMMIT.1, COMMIT.1);
        let gone = 0x5_0000_0000;
        let held = |at: u64| at != gone;
        let opens = std::cell::Cell::new(0);
        let open = |at: u64| -> Result<(u64, u64), ()> {
            opens.set(opens.get() + 1);
            Ok(if at < second.0 { COMMIT } else { second })
        };
        // The commit's base twice, a base the first opened region holds,
        // and one freed.
        let learned = [COMMIT.0, gone, COMMIT.0 + 8, second.0];
        let got = learned_regions(table(), &learned, 8, held, open, span);
        let spans: Vec<_> = got.given.iter().map(|g| (g.region, g.opened_for)).collect();
        assert_eq!(
            spans,
            [
                (GIVEN, OpenedFor::Table),
                (COMMIT, OpenedFor::Learned),
                (second, OpenedFor::Learned)
            ]
        );
        assert_eq!((got.regions, opens.get()), (2, 2));
        assert_eq!(got.forgotten, [gone]);
        assert!(!got.wants_more);
        // Two regions at most: the second does not fit.
        let got = learned_regions(table(), &learned, 2, held, open, span);
        assert_eq!((got.given.len(), got.regions, got.wants_more), (2, 1, true));
        // One not opened is left out, never refused.
        let got = learned_regions(
            table(),
            &[COMMIT.0],
            8,
            held,
            |_| Err::<(u64, u64), _>(()),
            span,
        );
        assert_eq!(
            (got.given.len(), got.regions, got.wants_more),
            (1, 0, false)
        );
    }

    #[test]
    fn the_lines_say_what_each_report_taught() {
        let at = COMMIT.0 + 0x40;
        assert_eq!(
            miss_line(at, Miss::Learned(COMMIT), 2),
            "a wave was not given 0x200000040: in held commit 0x200000000+0x100000, learned (2 of 4)"
        );
        assert_eq!(
            miss_line(at, Miss::Replaced(COMMIT), 4),
            "a wave was not given 0x200000040: in held commit 0x200000000+0x100000, replaced the oldest"
        );
        assert_eq!(
            miss_line(at, Miss::InGiven(3), 0),
            "a wave was not given 0x200000040: inside region 3 given"
        );
        let mut counts = LearnedCounts {
            given: 5,
            default_stopped: 2,
            ..LearnedCounts::default()
        };
        for miss in [
            Miss::Learned(COMMIT),
            Miss::Known(COMMIT),
            Miss::Replaced(COMMIT),
            Miss::Unheld,
            Miss::LowHalf,
        ] {
            counts.add(miss);
        }
        assert_eq!(counts.total(), 5 + 1 + 1 + 2 + 2);
        assert_eq!(
            counts.to_string(),
            "learned regions so far: given 5, learned 1, replaced 1, not learnable 2; \
             default-entry dispatches stopped for memory not given 2"
        );
    }
}
