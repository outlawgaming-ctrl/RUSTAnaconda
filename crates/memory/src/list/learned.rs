//! The held commits that stops named (docs/shader-draw-form.md §12.4 steps
//! 56, 123 and 134). An entry that learns, a wide compute program's or a
//! draw's, reports the first address a stopped wave's load was not given;
//! the host maps it to the held commit there and keeps a bounded number of
//! them for each [`Learner`] ([`LearnedCommits`]). Its later dispatches or
//! draws read them through a table of views after their regions
//! ([`learned_table`], [`draws_views`]), so they take no region of the eight.
//! In a compute program one the table cannot hold, and each of an entry with
//! no table, is given a region, as before step 123 ([`learned_regions`]),
//! after the named buffers' and before a heap record's walk: a learned commit
//! is one a wave is known to have needed, the walk a guess. Pure logic, tested
//! headless.

use super::resolve::{give_commit, region_holds, CommitGiven, GivenRegion, OpenedFor};
use crate::StageTime;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

/// The most held commits kept for a compute program, and the views of its wide
/// entry's table of them.
// shortcut: 1.6 times the 164 heaps run 330 had open at its end, not a
// measured need; raise it when `replaced` grows in a run.
pub const LEARNED_COMMITS_MOST: usize = 256;

/// The most kept a program whose wide entry has no table, as FXC compiled
/// it: each takes a region of the eight, so a few, as before step 123.
const LEARNED_REGIONS_MOST: usize = 4;

/// The most kept for draws, and the views of the table they share.
// shortcut: several times the heaps a run had open, as the title's main
// buffer alone takes nine views; raise it when `replaced` or the commits left
// out grow in a run.
pub const DRAWS_LEARNED_MOST: usize = 1024;

/// The bytes from which a commit takes a region of a dispatch and no view: a
/// view of a buffer holds at most 2^27 dwords (D3D12's
/// `REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP`).
const VIEW_BYTES_LIMIT: u64 = 4 << 27;

/// The most bytes of one view of the table draws share ([`draws_views`]):
/// half of what one holds, so that a test has a commit of two views in half
/// the memory.
const DRAWS_VIEW_BYTES: u64 = VIEW_BYTES_LIMIT / 2;

/// The bytes whose address bits a dword-aligned address has clear.
const DWORD_ALIGN: u64 = 4;

/// A held commit: its title address and bytes, and the pool pages it is a
/// view of, empty for an allocation of its own. The title maps one page at
/// many addresses, and each such view is a commit of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldCommit {
    /// Its first byte's title address.
    pub base: u64,
    /// Its bytes.
    pub len: u64,
    /// The numbers of its pool pages.
    pub pages: Range<u64>,
}

impl HeldCommit {
    /// Its base and bytes.
    pub fn span(&self) -> (u64, u64) {
        (self.base, self.len)
    }

    /// Whether a pool page lies under both.
    fn shares_pages(&self, other: &HeldCommit) -> bool {
        self.pages.start < other.pages.end && other.pages.start < self.pages.end
    }

    /// Whether one view of a buffer holds it ([`VIEW_BYTES_LIMIT`]).
    fn fits_view(&self) -> bool {
        self.len < VIEW_BYTES_LIMIT
    }
}

/// What a dispatch on a wide entry, or a draw on one that learns, was
/// given, base and bytes each, which the address its waves report is judged
/// against.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Given {
    /// Its regions.
    pub regions: Vec<(u64, u64)>,
    /// The learned commits of its table, which an execute's draws share;
    /// `None` on an entry with no table.
    pub table: Option<Arc<[(u64, u64)]>>,
}

impl Given {
    /// The most commits kept for `learner`, which was given this.
    pub fn most_kept(&self, learner: Learner) -> usize {
        match (learner, &self.table) {
            (Learner::Draws, _) => DRAWS_LEARNED_MOST,
            (Learner::Program(_), Some(_)) => LEARNED_COMMITS_MOST,
            (Learner::Program(_), None) => LEARNED_REGIONS_MOST,
        }
    }
}

/// Whose stops name the commits kept together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Learner {
    /// The compute program with this number: each learns its own.
    Program(usize),
    /// Every draw: some hundred descriptions read the same meshes' memory,
    /// so each would stop once for what another had learned (step 134).
    Draws,
}

/// What a reported address taught its learner ([`LearnedCommits::missed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Miss {
    /// In this held commit (base and bytes), now kept for the learner.
    Learned((u64, u64)),
    /// In this held commit, already kept.
    Known((u64, u64)),
    /// In this held commit, kept in place of the learner's oldest.
    Replaced((u64, u64)),
    /// In no held commit: nothing the host can give.
    Unheld,
    /// Its high half is 0: the wave widens such an address against each
    /// region's base, so no one commit is named.
    LowHalf,
    /// Not dword-aligned: the load's other stop.
    Unaligned,
    /// Inside this region its dispatch or draw was given: not a missing one.
    InGiven(usize),
    /// Inside this learned commit its table held: not a missing one.
    InTable((u64, u64)),
}

impl Miss {
    /// Whether it changed the learner's commits: learned or replaced
    /// (`Hatch::RegionLearnedFromStop`).
    pub fn taught(self) -> bool {
        matches!(self, Miss::Learned(_) | Miss::Replaced(_))
    }
}

/// Up to [`Given::most_kept`] held commit bases for each learner, oldest
/// first, each one its stops named.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnedCommits {
    kept: HashMap<Learner, Vec<u64>>,
}

impl LearnedCommits {
    /// None yet.
    pub fn new() -> LearnedCommits {
        LearnedCommits::default()
    }

    /// What `address`, reported by a stopped dispatch or draw of `learner`
    /// that was `given` this, teaches it: not dword-aligned, a high half of 0,
    /// inside a region or a learned commit given, or in no held commit
    /// (`commit_of`, asked at most once) teaches nothing; else the held
    /// commit there is kept for the learner, the oldest replaced past
    /// [`Given::most_kept`].
    pub fn missed(
        &mut self,
        learner: Learner,
        address: u64,
        given: &Given,
        commit_of: impl FnOnce(u64) -> Option<(u64, u64)>,
    ) -> Miss {
        if address % DWORD_ALIGN != 0 {
            return Miss::Unaligned;
        }
        if address >> u32::BITS == 0 {
            return Miss::LowHalf;
        }
        let holds = |&span: &(u64, u64)| region_holds(span, address, 1);
        if let Some(region) = given.regions.iter().position(holds) {
            return Miss::InGiven(region);
        }
        if let Some(&commit) = given
            .table
            .iter()
            .flat_map(|table| &table[..])
            .find(|span| holds(span))
        {
            return Miss::InTable(commit);
        }
        let Some(commit) = commit_of(address) else {
            return Miss::Unheld;
        };
        let kept = self.kept.entry(learner).or_default();
        if kept.contains(&commit.0) {
            return Miss::Known(commit);
        }
        let full = kept.len() >= given.most_kept(learner);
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

    /// The commit bases kept for `learner`, oldest first.
    pub fn of(&self, learner: Learner) -> &[u64] {
        self.kept.get(&learner).map_or(&[], Vec::as_slice)
    }

    /// Drops `base` from `learner`'s commits: a later dispatch or draw found
    /// it in no held commit (the title freed it).
    pub fn forget(&mut self, learner: Learner, base: u64) {
        if let Some(kept) = self.kept.get_mut(&learner) {
            kept.retain(|&b| b != base);
        }
    }
}

/// The commits `held` gives now at a learner's `learned` bases
/// ([`LearnedCommits::of`]), each once and sorted by base, as a wave
/// searches its table of them; and the bases in no held commit now: to
/// forget.
pub fn held_commits(
    learned: &[u64],
    held: impl Fn(u64) -> Option<HeldCommit>,
) -> (Vec<HeldCommit>, Vec<u64>) {
    let (mut commits, mut forgotten) = (Vec::new(), Vec::new());
    for &base in learned {
        match held(base) {
            Some(commit) => commits.push(commit),
            None => forgotten.push(base),
        }
    }
    commits.sort_by_key(|commit| commit.base);
    commits.dedup();
    (commits, forgotten)
}

/// What [`learned_regions`] gave a dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnedGiven<R> {
    /// Every region given, those before first, in order.
    pub given: Vec<GivenRegion<R>>,
    /// The regions opened for learned commits.
    pub regions: usize,
    /// Whether a learned commit did not fit in `most` regions: a wider
    /// entry would give it.
    pub wants_more: bool,
}

/// The regions a dispatch is given for its program's learned `commits`
/// ([`held_commits`]), after `given`, its tables', view heap's and named
/// buffers', at most `most` in all: for every one where its entry has no
/// `table`, else for those the table cannot hold: one too large for a view,
/// and one that shares a pool page with a region of `given`, which the
/// waves may write while the table is bound for reading alone. Each that no
/// given region holds gets the region `open` gives there
/// ([`OpenedFor::Learned`]). Never refused: one past `most` sets
/// `wants_more`, one not opened is left out. `held` gives the commit at an
/// address; at most one `open` a commit. Asked again after the heap
/// records' walk, for those that share a page with a region the walk gave.
pub fn learned_regions<R, E>(
    mut given: Vec<GivenRegion<R>>,
    commits: &[HeldCommit],
    table: bool,
    most: usize,
    held: impl Fn(u64) -> Option<HeldCommit>,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> LearnedGiven<R> {
    let (mut regions, mut wants_more) = (0, false);
    let named: Vec<_> = given
        .iter()
        .filter_map(|g| held(span(&g.region).0))
        .collect();
    let to_region = |commit: &&HeldCommit| {
        !table || !commit.fits_view() || named.iter().any(|region| region.shares_pages(commit))
    };
    for commit in commits.iter().filter(to_region) {
        let (held, opened_for) = (|at| held(at).is_some(), OpenedFor::Learned);
        let base = commit.base;
        match give_commit(&mut given, base, most, &held, &mut open, &span, opened_for) {
            CommitGiven::Opened(_) => regions += 1,
            CommitGiven::Full => wants_more = true,
            CommitGiven::Unheld | CommitGiven::Held(_) | CommitGiven::NotOpened => {}
        }
    }
    LearnedGiven {
        given,
        regions,
        wants_more,
    }
}

/// The learned commits of a dispatch's table ([`learned_table`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LearnedTable {
    /// Its commits, sorted by base.
    pub commits: Vec<HeldCommit>,
    /// Those left out, and not given, as each shares a pool page with a
    /// region given.
    pub aliased: Vec<HeldCommit>,
}

/// The table of a dispatch given the regions over the commits `given`,
/// the last of them by its heap records' walk: each of `commits`
/// ([`held_commits`]) a region neither holds nor shares a pool page with,
/// and a view can hold. So no byte of it is written by the dispatch that
/// reads it there.
pub fn learned_table(commits: Vec<HeldCommit>, given: &[HeldCommit]) -> LearnedTable {
    let held = |commit: &HeldCommit| {
        let mut regions = given.iter();
        regions.any(|region| region_holds(region.span(), commit.base, 1))
    };
    let free = commits
        .into_iter()
        .filter(|commit| commit.fits_view() && !held(commit));
    let (aliased, commits) =
        free.partition(|commit| given.iter().any(|region| region.shares_pages(commit)));
    LearnedTable { commits, aliased }
}

/// The views draws read learned commits through ([`draws_views`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawsViews {
    /// Each view's commit, by its place among the commits, and the base and
    /// bytes the view holds; by base.
    pub views: Vec<(usize, (u64, u64))>,
    /// The commits with no view, as `most` were taken.
    pub left_out: usize,
}

/// The views, at most `most`, through which the draws of an execute read the
/// learned `commits` (base and bytes, by base): of one past
/// [`DRAWS_VIEW_BYTES`] several, one after another. Draws share the table, so
/// unlike a dispatch's ([`learned_table`]) it also holds what one of them is
/// given as a region, and a draw has no region for a commit past a view.
pub fn draws_views(commits: &[(u64, u64)], most: usize) -> DrawsViews {
    let mut made = DrawsViews::default();
    for (n, &(base, len)) in commits.iter().enumerate() {
        if made.views.len() as u64 + len.div_ceil(DRAWS_VIEW_BYTES) > most as u64 {
            made.left_out += 1;
            continue;
        }
        let starts = (0..len).step_by(DRAWS_VIEW_BYTES as usize);
        let view = |at| (n, (base + at, DRAWS_VIEW_BYTES.min(len - at)));
        made.views.extend(starts.map(view));
    }
    made
}

/// The line, once for each subject and outcome, on a reported `address` and
/// what it taught ([`Miss`]); `kept` is the learner's commits after it, of at
/// most `most`.
pub fn miss_line(address: u64, miss: Miss, kept: usize, most: usize) -> String {
    let what = match miss {
        Miss::Learned((base, len)) => {
            format!("in held commit {base:#x}+{len:#x}, learned ({kept} of {most})")
        }
        Miss::Known((base, len)) => format!("in held commit {base:#x}+{len:#x}, known"),
        Miss::Replaced((base, len)) => {
            format!("in held commit {base:#x}+{len:#x}, replaced the oldest")
        }
        Miss::Unheld => "in no held commit".to_string(),
        Miss::LowHalf => "high half 0".to_string(),
        Miss::Unaligned => "not dword-aligned".to_string(),
        Miss::InGiven(region) => format!("inside region {region} given"),
        Miss::InTable((base, len)) => format!("inside learned commit {base:#x}+{len:#x} given"),
    };
    format!("a wave was not given {address:#x}: {what}")
}

/// A run's learned commits so far, its dispatches' or its draws'
/// (docs/shader-draw-form.md §12.4 steps 56, 123 and 134), for the totals
/// line of each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LearnedCounts {
    /// Regions made dispatches were given for learned commits; no draw is
    /// given one.
    pub given: u64,
    /// The tables of learned commits made dispatches or draws were given,
    /// and the CPU time each took to make.
    pub tables: StageTime,
    /// The views in those tables.
    pub views: u64,
    /// The time the same dispatches' walks took, beside the tables'; none
    /// of a draw's, whose table many draws read.
    pub walks: Duration,
    /// Reports that taught a commit, the list not full.
    pub learned: u64,
    /// Reports that taught a commit in place of the oldest.
    pub replaced: u64,
    /// Reports that taught nothing: in no held commit, a high half of 0,
    /// not dword-aligned, or inside a region or learned commit given.
    pub not_learnable: u64,
    /// Made dispatches on a default entry that reached a stop for a load
    /// not given: what widening a program to learn would serve.
    pub default_stopped: u64,
    /// The commits kept for draws that a table of theirs left out: not
    /// opened, or past its views.
    pub left_out: u64,
}

impl LearnedCounts {
    /// Counts what one report taught.
    pub fn add(&mut self, miss: Miss) {
        match miss {
            Miss::Learned(_) => self.learned += 1,
            Miss::Replaced(_) => self.replaced += 1,
            Miss::Known(_) => {}
            Miss::Unheld
            | Miss::LowHalf
            | Miss::Unaligned
            | Miss::InGiven(_)
            | Miss::InTable(_) => self.not_learnable += 1,
        }
    }

    /// Counts a table of `views`, made in `took` by a dispatch whose walk
    /// took `walked`.
    pub fn table(&mut self, views: usize, took: Duration, walked: Duration) {
        self.tables.add(took);
        self.views += views as u64;
        self.walks += walked;
    }

    /// Every count but the views, summed: whether the totals line is due.
    pub fn total(&self) -> u64 {
        self.given
            + self.tables.count
            + self.learned
            + self.replaced
            + self.not_learnable
            + self.default_stopped
            + self.left_out
    }

    /// The totals line of draws' commits, which have no region and share
    /// their tables.
    pub fn draws_line(&self) -> String {
        format!(
            "learned commits of draws so far: learned {}, replaced {}, not learnable {}; \
             tables {} of {} views, {} commits left out, made in {} us, longest {} us",
            self.learned,
            self.replaced,
            self.not_learnable,
            self.tables.count,
            self.views,
            self.left_out,
            self.tables.total.as_micros(),
            self.tables.longest.as_micros(),
        )
    }
}

impl fmt::Display for LearnedCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "learned regions so far: given {}, learned {}, replaced {}, not learnable {}; \
             default-entry dispatches stopped for memory not given {}; \
             tables {} of {} views, made in {} us, longest {} us, beside walks of {} us",
            self.given,
            self.learned,
            self.replaced,
            self.not_learnable,
            self.default_stopped,
            self.tables.count,
            self.views,
            self.tables.total.as_micros(),
            self.tables.longest.as_micros(),
            self.walks.as_micros()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::touch::POOL_PAGE_BYTES;

    /// A synthetic held commit, above 4 GiB.
    const COMMIT: (u64, u64) = (0x2_0000_0000, 0x10_0000);
    /// A region a dispatch was given, apart from [`COMMIT`].
    const GIVEN: (u64, u64) = (0x3_0000_0000, 0x1000);

    fn commit_at(at: u64) -> Option<(u64, u64)> {
        (at >= COMMIT.0 && at < COMMIT.0 + COMMIT.1).then_some(COMMIT)
    }

    /// A dispatch given `regions` and, in its table, `table`.
    fn given(regions: &[(u64, u64)], table: &[(u64, u64)]) -> Given {
        Given {
            regions: regions.to_vec(),
            table: Some(Arc::from(table)),
        }
    }

    #[test]
    fn an_address_in_a_held_commit_teaches_it_once() {
        let mut learned = LearnedCommits::new();
        let at = COMMIT.0 + 0x40;
        assert_eq!(
            learned.missed(Learner::Program(7), at, &given(&[GIVEN], &[]), commit_at),
            Miss::Learned(COMMIT)
        );
        assert_eq!(learned.of(Learner::Program(7)), [COMMIT.0]);
        assert_eq!(
            learned.missed(
                Learner::Program(7),
                at + 4,
                &given(&[GIVEN], &[]),
                commit_at
            ),
            Miss::Known(COMMIT)
        );
        assert_eq!(learned.of(Learner::Program(7)), [COMMIT.0]);
        for other in [Learner::Program(8), Learner::Draws] {
            assert!(learned.of(other).is_empty(), "kept for its learner alone");
        }
        assert!(Miss::Learned(COMMIT).taught() && !Miss::Known(COMMIT).taught());
    }

    #[test]
    fn an_address_that_names_no_one_commit_teaches_nothing_and_asks_no_lookup() {
        let mut learned = LearnedCommits::new();
        let never = |_| -> Option<(u64, u64)> { panic!("no lookup") };
        let none = Given::default();
        let unaligned = learned.missed(Learner::Program(1), COMMIT.0 + 2, &none, never);
        assert_eq!(unaligned, Miss::Unaligned);
        assert_eq!(
            learned.missed(Learner::Program(1), 0x40, &none, never),
            Miss::LowHalf
        );
        let last = GIVEN.0 + GIVEN.1 - 4;
        let in_region = learned.missed(
            Learner::Program(1),
            last,
            &given(&[COMMIT, GIVEN], &[]),
            never,
        );
        assert_eq!(in_region, Miss::InGiven(1));
        // In a commit its table held: our fault, not one to learn.
        let in_table = learned.missed(
            Learner::Program(1),
            last,
            &given(&[COMMIT], &[GIVEN]),
            never,
        );
        assert_eq!(in_table, Miss::InTable(GIVEN));
        for past in [given(&[GIVEN], &[]), given(&[], &[GIVEN])] {
            assert_eq!(
                learned.missed(Learner::Program(1), last + 4, &past, |_| None),
                Miss::Unheld,
                "one past what was given is not inside it"
            );
        }
        assert!(learned.of(Learner::Program(1)).is_empty());
        for miss in [
            Miss::Unaligned,
            Miss::LowHalf,
            Miss::InGiven(0),
            Miss::InTable(GIVEN),
            Miss::Unheld,
        ] {
            assert!(!miss.taught(), "{miss:?}");
        }
    }

    #[test]
    fn past_the_most_the_oldest_commit_is_replaced() {
        let commit = |n: u64| (COMMIT.0 + n * COMMIT.1, COMMIT.1);
        // Four where each takes a region, as before step 123.
        let program = Learner::Program(3);
        // And as many for draws whether or not their table holds one yet.
        let cases = [
            (program, given(&[], &[]), 256),
            (program, Given::default(), 4),
            (Learner::Draws, given(&[], &[]), 1024),
            (Learner::Draws, Given::default(), 1024),
        ];
        for (learner, given, most) in cases {
            assert_eq!(given.most_kept(learner), most);
            let mut learned = LearnedCommits::new();
            for n in 0..most as u64 {
                let miss = learned.missed(learner, commit(n).0, &given, |_| Some(commit(n)));
                assert_eq!(miss, Miss::Learned(commit(n)));
            }
            let last = most as u64;
            let miss = learned.missed(learner, commit(last).0, &given, |_| Some(commit(last)));
            assert_eq!(miss, Miss::Replaced(commit(last)));
            let kept: Vec<u64> = (1..=last).map(|n| commit(n).0).collect();
            assert_eq!(learned.of(learner), kept, "the oldest out, the newest last");
            learned.forget(learner, commit(2).0);
            learned.forget(Learner::Program(9), commit(2).0);
            assert_eq!(learned.of(learner).len(), most - 1);
            assert!(!learned.of(learner).contains(&commit(2).0));
        }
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

    /// An allocation of its own over `commit`.
    fn own((base, len): (u64, u64)) -> HeldCommit {
        let pages = 0..0;
        HeldCommit { base, len, pages }
    }

    /// The view of the `count` pool pages from `first` at `base`.
    fn view(base: u64, first: u64, count: u64) -> HeldCommit {
        let (len, pages) = (count * POOL_PAGE_BYTES, first..first + count);
        HeldCommit { base, len, pages }
    }

    /// The commit of `commits` that holds an address.
    fn among(commits: &[HeldCommit]) -> impl Fn(u64) -> Option<HeldCommit> + '_ {
        |at| {
            let mut commits = commits.iter();
            commits.find(|c| region_holds(c.span(), at, 1)).cloned()
        }
    }

    #[test]
    fn held_commits_are_each_given_once_by_base_and_the_others_forgotten() {
        let second = (COMMIT.0 + COMMIT.1, COMMIT.1);
        let held = [own(COMMIT), own(second)];
        let gone = 0x5_0000_0000;
        // Out of order, one freed, and two bases in one commit: the title
        // freed the second's commit and mapped a longer one over it.
        let learned = [second.0, gone, COMMIT.0 + 0x1000, COMMIT.0];
        let (commits, forgotten) = held_commits(&learned, among(&held));
        assert_eq!(commits, held);
        assert_eq!(forgotten, [gone]);
    }

    #[test]
    fn only_a_commit_too_large_for_a_view_takes_a_region() {
        let (large, most) = (VIEW_BYTES_LIMIT, 2);
        assert_eq!(large / DWORD_ALIGN, 1 << 27);
        let held = [
            own(COMMIT),
            own((0x6_0000_0000, large - DWORD_ALIGN)),
            own((0x7_0000_0000, large)),
            own((0x8_0000_0000, large)),
            own(GIVEN),
        ];
        let learned = &held[..4];
        let open = |at| among(&held)(at).map(|c| c.span()).ok_or(());
        let got = learned_regions(table(), learned, true, 8, among(&held), open, span);
        let spans: Vec<_> = got.given.iter().map(|g| (g.region, g.opened_for)).collect();
        assert_eq!(
            spans,
            [
                (GIVEN, OpenedFor::Table),
                (held[2].span(), OpenedFor::Learned),
                (held[3].span(), OpenedFor::Learned),
            ]
        );
        assert_eq!((got.regions, got.wants_more), (2, false));
        // The table then holds the two others.
        let given = [own(GIVEN), held[2].clone(), held[3].clone()];
        let made = learned_table(learned.to_vec(), &given);
        assert_eq!(made.commits, held[..2]);
        assert!(made.aliased.is_empty());
        // Two regions at most: the second large one does not fit, and no
        // view can hold it.
        let got = learned_regions(table(), learned, true, most, among(&held), open, span);
        assert_eq!((got.given.len(), got.regions, got.wants_more), (2, 1, true));
        let made = learned_table(learned.to_vec(), &given[..2]);
        assert_eq!(made.commits, held[..2]);
        // One not opened is left out, never refused.
        let shut = |_| Err::<(u64, u64), _>(());
        let got = learned_regions(table(), learned, true, 8, among(&held), shut, span);
        assert_eq!(
            (got.given.len(), got.regions, got.wants_more),
            (1, 0, false)
        );
        // An entry with no table is given each as a region.
        let got = learned_regions(table(), learned, false, 8, among(&held), open, span);
        let spans = got.given.iter().map(|g| g.region);
        assert!(spans.skip(1).eq(learned.iter().map(HeldCommit::span)));
        assert_eq!((got.regions, got.wants_more), (4, false));
    }

    #[test]
    fn a_table_holds_no_commit_a_region_holds() {
        let commit = |n: u64| own((COMMIT.0 + n * COMMIT.1, COMMIT.1));
        let commits: Vec<_> = (0..4).map(commit).collect();
        // The table's region, and one the heap records' walk gave last.
        let given = [own(GIVEN), commit(2)];
        let made = learned_table(commits, &given);
        assert_eq!(made.commits, [commit(0), commit(1), commit(3)]);
        assert!(made.aliased.is_empty(), "no page of the pool is shared");
    }

    #[test]
    fn a_commit_over_a_regions_pool_page_takes_a_region_and_never_a_view() {
        // Pages 4 to 7 named by a table's slot, 7 and 8 learned at another
        // address, and 8 and 9 apart from the region.
        let named = view(GIVEN.0, 4, 4);
        let alias = view(COMMIT.0, 7, 2);
        let apart = view(COMMIT.0 + COMMIT.1, 8, 2);
        let held = [named.clone(), alias.clone(), apart.clone()];
        let given = vec![GivenRegion {
            region: named.span(),
            opened_for: OpenedFor::Table,
        }];
        let open = |at| among(&held)(at).map(|c| c.span()).ok_or(());
        let learned = &held[1..];
        let got = learned_regions(given.clone(), learned, true, 8, among(&held), open, span);
        let last = got.given.last().unwrap();
        assert_eq!(
            (got.regions, last.region, last.opened_for),
            (1, alias.span(), OpenedFor::Learned)
        );
        // No region free for it: not in the table either, as the dispatch
        // may write its page by the region's name.
        let got = learned_regions(given, learned, true, 1, among(&held), open, span);
        assert!(got.regions == 0 && got.wants_more);
        let made = learned_table(learned.to_vec(), &[named]);
        assert_eq!((made.commits, made.aliased), (vec![apart], vec![alias]));
    }

    #[test]
    fn draws_read_a_commit_past_one_view_through_several() {
        let large = (0x6_0000_0000, 2 * DRAWS_VIEW_BYTES + 0x1_0000);
        let commits = [COMMIT, GIVEN, large];
        let views = [
            (0, COMMIT),
            (1, GIVEN),
            (2, (large.0, DRAWS_VIEW_BYTES)),
            (2, (large.0 + DRAWS_VIEW_BYTES, DRAWS_VIEW_BYTES)),
            (2, (large.0 + 2 * DRAWS_VIEW_BYTES, 0x1_0000)),
        ];
        let made = draws_views(&commits, 5);
        assert_eq!((&made.views[..], made.left_out), (&views[..], 0));
        // One that does not fit whole takes no view, and a smaller one after
        // it still does.
        let made = draws_views(&[COMMIT, large, (0x7_0000_0000, 4)], 3);
        let last = (2, (0x7_0000_0000, 4));
        assert_eq!((made.views, made.left_out), (vec![views[0], last], 1));
        // One of a view's very bytes takes one.
        let whole = (large.0, DRAWS_VIEW_BYTES);
        assert_eq!(draws_views(&[whole], 1).views, [(0, whole)]);
        assert_eq!(draws_views(&[], 0), DrawsViews::default());
    }

    #[test]
    fn the_lines_say_what_each_report_taught() {
        let at = COMMIT.0 + 0x40;
        assert_eq!(
            miss_line(at, Miss::Learned(COMMIT), 2, LEARNED_COMMITS_MOST),
            "a wave was not given 0x200000040: in held commit 0x200000000+0x100000, learned (2 of 256)"
        );
        assert_eq!(
            miss_line(at, Miss::Replaced(COMMIT), 4, 4),
            "a wave was not given 0x200000040: in held commit 0x200000000+0x100000, replaced the oldest"
        );
        assert_eq!(
            miss_line(at, Miss::InGiven(3), 0, 4),
            "a wave was not given 0x200000040: inside region 3 given"
        );
        assert_eq!(
            miss_line(at, Miss::InTable(COMMIT), 1, LEARNED_COMMITS_MOST),
            "a wave was not given 0x200000040: inside learned commit 0x200000000+0x100000 given"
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
            Miss::InTable(COMMIT),
        ] {
            counts.add(miss);
        }
        let us = Duration::from_micros;
        counts.table(3, us(40), us(70));
        counts.table(100, us(160), us(30));
        assert_eq!(counts.total(), 5 + 1 + 1 + 2 + 2 + 2, "no view counts");
        assert_eq!(
            counts.to_string(),
            "learned regions so far: given 5, learned 1, replaced 1, not learnable 2; \
             default-entry dispatches stopped for memory not given 2; \
             tables 2 of 103 views, made in 200 us, longest 160 us, beside walks of 100 us"
        );
        counts.left_out = 4;
        assert_eq!(counts.total(), 13 + 4, "nor a draw refused for them");
        assert_eq!(
            counts.draws_line(),
            "learned commits of draws so far: learned 1, replaced 1, not learnable 2; \
             tables 2 of 103 views, 4 commits left out, made in 200 us, longest 160 us"
        );
    }
}
