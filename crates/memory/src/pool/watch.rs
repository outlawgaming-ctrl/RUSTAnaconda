//! Which pool pages the CPU wrote since their card-memory twin last took
//! them, found by page protection (design §2.2; docs/shader-draw-form.md
//! §12.4 step 67.11), as pure logic.
//!
//! [`Watch`] keeps every view of the pool's pages ([`Alias`], CPU slots
//! included) and, for each chunk with a twin, which of its pages are fed
//! (the twin holds them) and dirty (written since). A fed page that is
//! clean and under no pin is read-only in every writable alias, so the
//! first write through any of them faults ([`Watch::fault`]), marks it
//! dirty and makes that alias's page writable again. The OS calls are the
//! caller's: each method answers the title spans to protect or restore,
//! one span inside one alias, as one OS call cannot span two views.
//!
//! Step 67.12 adds the trim policy (design §2.5): a fed page left clean
//! for [`COLD_SAMPLES`] samples is listed to leave the working set
//! ([`Watch::trim_sample`]), and a page out of it that is present again is
//! listed to check, so it counts as come back ([`Watch::came_back`]).
//! A page that came back [`RETURNS_MOST`] times is kept, until its
//! returns decay (step 67.16).
//!
//! Step 67.15: where twins are filled by GPU copies through a staging
//! ring, a page taken waits for a copy on the queue's thread to read it;
//! it is never trimmed meanwhile ([`Watch::copy_queued`],
//! [`Watch::copied`]).
//!
//! Step 67.16 trims by age the pages of chunks with no twin
//! ([`Watch::trim_by_age`]): a chunk with an alias, no twin and no heap
//! opened over any alias ([`Watch::heap_opening`]) has each of its pages
//! listed to trim once it has been present [`COLD_SAMPLES`] samples since
//! it joined or last came back. Such a page is not protected, so nothing
//! says whether the CPU uses it: its age is all the watch knows, and a
//! page in use costs a fault each time it comes back, at most
//! [`RETURNS_MOST`] times before it is kept. A kept page is tried again
//! after [`RETURNS_DECAY_SAMPLES`] samples, so a page the title stopped
//! using does not stay in RAM for the run. A sample walks the chunks in
//! batches of [`SAMPLE_BATCH_CHUNKS`] ([`Watch::trim_batch`]), and the
//! caller trims and checks what a batch lists [`HOLD_MOST_SPANS`] OS calls
//! at a time ([`Watch::to_trim`], [`Watch::to_check`]), so a title thread
//! waits on the watch for one such piece at most, never for a walk of
//! every chunk. With the age trim on, a sample checks at most
//! [`CHECK_MOST_PAGES`] out pages, the next sample going on from where it
//! stopped. With it off, the trim is as before step 67.16: no decay, at
//! most [`TRIM_MOST_PAGES_TWINS_ONLY`] pages a sample, every out page
//! checked.

use super::{ChunkKey, Section, CHUNK_PAGES};
use crate::touch::POOL_PAGE_BYTES;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{Bound, Range};
use std::time::Duration;

/// Jobs of the last [`HOT_WINDOW`] that found a chunk dirty before it
/// leaves the twin path (`Hatch::PoolTwinHot`): a chunk the CPU writes
/// every frame costs a fault and a copy per page per frame, more than its
/// RAM. Counted in a window, not in a row, so a chunk written once a frame
/// is found with several executes a frame, and a short burst (a load over
/// a few executes) is not.
// shortcut: a guess, as is the window; the 67.12 counts of a PC run
// (faults, bytes copied, chunks hot) say whether to move them.
pub const HOT_JOBS: u32 = 16;

/// The copy jobs a chunk's dirty history spans, one bit each.
pub const HOT_WINDOW: u32 = u64::BITS;

/// Most pages one trim sample lists to trim with the age trim on
/// (128 MiB), so the first samples do not send gigabytes to the page file
/// at once. With a sample
/// at least every [`TRIM_PERIOD`], that is 128 MiB a second: about three
/// times the fastest growth of the pool's resident pages measured so far
/// (2.8 GB in 70 s, 40 MB a second), so the trim keeps up with it and
/// still works down what was left before (step 67.16).
// shortcut: sized from one measured growth; the age trim's counts of a
// PC run (pages out against shared resident) say whether to move it.
pub const TRIM_MOST_PAGES: u32 = 2048;

/// Most pages one trim sample lists to trim with the age trim off
/// (64 MiB): the bound of step 67.12, kept so the switch at 0 compares
/// against the trim as it was.
pub const TRIM_MOST_PAGES_TWINS_ONLY: u32 = 1024;

/// Most out pages one trim sample lists to check with the age trim on
/// (128 MiB): each is asked through every view of it, so with gigabytes
/// out an unbounded check would cost more OS calls a second than the trim
/// itself. As many as a sample may trim, so the checks keep pace with the
/// trims; the next sample goes on after the last chunk checked.
// shortcut: sized as the trim's bound; the longest hold and the samples'
// total hold on the sections line say whether to move it.
pub const CHECK_MOST_PAGES: u32 = TRIM_MOST_PAGES;

/// Most OS calls (spans) one hold of the watch's lock makes to trim or
/// check a chunk's pages: a `VirtualUnlock` may stop other cores to flush
/// their address caches, and title threads wait on the lock meanwhile. A
/// chunk's pages are cut into pieces of at most this many spans; a page
/// with more views than this still goes whole in one hold, as its views
/// are trimmed or checked together.
// shortcut: a guess; the longest hold on the sections line says whether
// to move it.
pub const HOLD_MOST_SPANS: usize = 32;

/// The longest the trim thread sleeps between two samples, also with no
/// copy job to wake it: chunks with no twin age with no job at all
/// (step 67.16). A timed wait on a condition variable, never a spin.
pub const TRIM_PERIOD: Duration = Duration::from_secs(1);

/// Chunks one hold of the watch's lock visits in a trim sample: title
/// threads take the same lock to map, free and fault, so a sample is cut
/// into batches of at most this many chunks of 32 pages each.
pub const SAMPLE_BATCH_CHUNKS: usize = 64;

/// Samples a kept page stays quiet before its returns count drops by one,
/// so it may be trimmed again: about a minute at [`TRIM_PERIOD`], long
/// past a page in use, short of a run (step 67.16).
// shortcut: a guess; the kept pages on the sections line say whether to
// move it.
pub const RETURNS_DECAY_SAMPLES: u8 = 64;

/// Trim samples in a row that found a fed page clean before it is listed
/// to leave the working set.
// shortcut: a guess, as are the two below; the 67.12 counts of a PC run
// (pages that came back, pages kept) say whether to move them.
pub const COLD_SAMPLES: u8 = 8;

/// Times a trimmed page may come back before it is kept in the working
/// set, until [`RETURNS_DECAY_SAMPLES`] quiet samples: a page the CPU keeps
/// using costs a fault each time.
pub const RETURNS_MOST: u8 = 2;

/// Copy jobs between two trim samples.
pub const TRIM_EVERY_JOBS: u32 = 64;

/// One view of the pool's pages, at a title address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alias {
    /// Its bytes.
    pub len: u64,
    /// The number of its first pool page.
    pub page: u64,
    /// Whether the host mapped it read-write: only such a view is ever
    /// protected or restored, so no view gets an access it was not given.
    pub writable: bool,
}

impl Alias {
    /// Its pool pages.
    fn pages(&self) -> Range<u64> {
        self.page..self.page + self.len.div_ceil(POOL_PAGE_BYTES)
    }
}

/// A twinned chunk's pages, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pages {
    /// The twin holds them.
    fed: u32,
    /// Written since the twin last took them: to copy again.
    dirty: u32,
    /// Per job of the last [`HOT_WINDOW`], newest in bit 0: whether it
    /// found any page dirty.
    history: u64,
    /// Out of the working set by a trim, not seen back since.
    out: u32,
    /// Taken for a copy through the staging ring that has not read them
    /// yet (step 67.15): never trimmed, as the copy would fault them back.
    copying: u32,
    /// Per page, trim samples in a row that found it clean.
    quiet: [u8; CHUNK_PAGES as usize],
    /// Per page, times it came back after a trim.
    returns: [u8; CHUNK_PAGES as usize],
    /// The address of the chunk's read-only host view, which maps
    /// its pages too; 0 for none.
    host: u64,
    /// The twin's number ([`Watch::copy_queued`]), from 1.
    twin: u64,
}

impl Pages {
    /// Zeroes the quiet samples of the pages `bits`.
    fn stir(&mut self, bits: u32) {
        for page in set_bits(bits) {
            self.quiet[page] = 0;
        }
    }

    /// The pages kept in the working set, until their returns decay.
    fn kept(&self) -> u32 {
        (0..CHUNK_PAGES as usize)
            .filter(|&page| self.returns[page] >= RETURNS_MOST)
            .fold(0, |bits, page| bits | 1 << page)
    }

    /// One more quiet sample for the pages `fit`: those quiet for
    /// [`COLD_SAMPLES`] and not kept, to trim. With `decay`, a kept page
    /// quiet for [`RETURNS_DECAY_SAMPLES`] has one return fewer and starts
    /// again; without, it is kept for the run, as before step 67.16.
    fn age(&mut self, fit: u32, decay: bool) -> u32 {
        let mut cold = 0u32;
        for page in set_bits(fit) {
            self.quiet[page] = self.quiet[page].saturating_add(1);
            if self.returns[page] >= RETURNS_MOST {
                if decay && self.quiet[page] >= RETURNS_DECAY_SAMPLES {
                    self.returns[page] -= 1;
                    self.quiet[page] = 0;
                }
            } else if self.quiet[page] >= COLD_SAMPLES {
                cold |= 1 << page;
            }
        }
        cold
    }

    /// The pages fit to trim now: held (fed), clean, not out, not waiting
    /// for a copy, not kept.
    fn fit(&self) -> u32 {
        self.fed & !self.dirty & !self.out & !self.copying & !self.kept()
    }

    /// The pages quiet for [`COLD_SAMPLES`] samples now.
    fn cold(&self) -> u32 {
        (0..CHUNK_PAGES as usize)
            .filter(|&page| self.quiet[page] >= COLD_SAMPLES)
            .fold(0, |bits, page| bits | 1 << page)
    }
}

/// The numbers of the bits set in `bits`, lowest first.
fn set_bits(bits: u32) -> impl Iterator<Item = usize> {
    (0..u32::BITS as usize).filter(move |&page| bits & 1 << page != 0)
}

/// What a trim sample lists, per chunk: page bits, never empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrimSample {
    /// Pages out of the working set: to ask whether they came back.
    pub check: Vec<(ChunkKey, u32)>,
    /// Pages clean for [`COLD_SAMPLES`] samples: to trim.
    pub trim: Vec<(ChunkKey, u32)>,
}

/// Where a trim sample stands between two batches ([`Watch::trim_batch`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleCursor {
    /// Every twinned chunk was visited: the chunks with no twin are next.
    twinned_done: bool,
    /// The last chunk visited in the map being walked.
    after: Option<ChunkKey>,
    /// Pages listed to trim so far in this sample.
    listed: u32,
    /// Out pages listed to check so far in this sample.
    checked: u32,
    /// Where the checks stopped at [`CHECK_MOST_PAGES`]: the next sample
    /// checks from there.
    check_stop: Option<WalkAt>,
}

/// A chunk's place in a sample's walk: twinned chunks (`false`) first,
/// then those trimmed by age, each map in key order.
type WalkAt = (bool, ChunkKey);

/// What the age trim holds now and did so far (step 67.16), for the
/// sections line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AgeSeen {
    /// Chunks with no twin trimmed by age now.
    pub chunks: u64,
    /// Their pages out of the working set now.
    pub out_pages: u64,
    /// Their pages trimmed, came back, and kept, so far.
    pub trimmed: u64,
    pub came_back: u64,
    pub kept: u64,
    /// Chunks with a heap opened over an alias now: never trimmed.
    pub heaped_chunks: u64,
    /// Views of the pool the watch was told of, now.
    pub aliases: u64,
    /// Heaps opened so far over a pool view the watch was never told of:
    /// its chunks stay in the age trim, so a trim may find their pages
    /// locked ([`Watch::heap_opening`]).
    pub untold_heaps: u64,
}

/// One run of a chunk's pages in one mapping (an alias or the host view):
/// `pages` pool pages at address `at`, the first being the chunk's
/// page `first`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSpan {
    pub at: u64,
    pub pages: u32,
    pub first: u32,
}

impl PageSpan {
    /// Its bytes.
    pub fn len(&self) -> u64 {
        u64::from(self.pages) * POOL_PAGE_BYTES
    }

    /// Whether it holds no page.
    pub fn is_empty(&self) -> bool {
        self.pages == 0
    }
}

/// What a write fault is to the watch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// In a writable alias: make this span (its page in the alias)
    /// writable again and run the write once more. A fed page was marked
    /// dirty; any other was restored by another thread meanwhile.
    Restore(Range<u64>),
    /// In no writable alias: not a fault the watch made.
    NotOurs,
}

/// What a job takes of one twinned chunk ([`Watch::clean`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cleaned {
    /// The pages to copy into the twin, one bit each.
    pub pages: u32,
    /// The spans to make read-only first.
    pub protect: Vec<Range<u64>>,
    /// The chunk was dirty in [`HOT_JOBS`] of the last [`HOT_WINDOW`]
    /// jobs.
    pub hot: bool,
}

/// The pool's views and its twinned chunks' pages.
#[derive(Debug, Default)]
pub struct Watch {
    sections: Vec<Section>,
    aliases: BTreeMap<u64, Alias>,
    /// The title addresses of the aliases over each chunk.
    by_chunk: HashMap<ChunkKey, Vec<u64>>,
    chunks: BTreeMap<ChunkKey, Pages>,
    /// Title spans a kernel call may write now: never protected.
    pins: Vec<Range<u64>>,
    faults: u64,
    /// Pages out of the working set by the trim, over every chunk.
    out: u64,
    /// Twins made so far: each chunk's twin is numbered, so a late copy
    /// of a twin that left never touches a newer twin of its chunk.
    twins_made: u64,
    /// Whether chunks with no twin are trimmed by age (step 67.16).
    age_trim: bool,
    /// Chunks with an alias, no twin and no heap opened over an alias,
    /// trimmed by age: `fed` is the pages their aliases cover; never
    /// dirty, never copied, no host view.
    untwinned: BTreeMap<ChunkKey, Pages>,
    /// The aliases a heap is opened over, by title address.
    heaped: BTreeSet<u64>,
    /// Per chunk, its aliases in `heaped`.
    heaps: HashMap<ChunkKey, u32>,
    /// The age trim's counts ([`AgeSeen`]): the out pages are also in
    /// `out`.
    age: AgeSeen,
    /// Where the next sample's checks start ([`CHECK_MOST_PAGES`]).
    check_from: Option<WalkAt>,
}

impl Watch {
    /// The title allocated `section`. Kept in page order, so a page's
    /// section is found by a binary search.
    pub fn section(&mut self, section: Section) {
        let at = self.sections.partition_point(|s| s.first < section.first);
        self.sections.insert(at, section);
    }

    /// The chunk of pool page `page`, its bit in it, and the page after
    /// the chunk's last in its section.
    fn chunk_span_of(&self, page: u64) -> Option<(ChunkKey, u32, u64)> {
        let at = self.sections.partition_point(|s| s.first <= page);
        let section = self.sections[..at].last()?;
        let offset = page - section.first;
        if offset >= section.pages {
            return None;
        }
        let key = ChunkKey {
            section_first: section.first,
            index: offset / CHUNK_PAGES,
        };
        let end = (page - offset % CHUNK_PAGES + CHUNK_PAGES).min(section.first + section.pages);
        Some((key, 1 << (offset % CHUNK_PAGES), end))
    }

    /// The chunk of pool page `page` and the page's bit in it.
    fn chunk_of(&self, page: u64) -> Option<(ChunkKey, u32)> {
        self.chunk_span_of(page).map(|(key, bit, _)| (key, bit))
    }

    /// The pages of chunk `key`, as pool page numbers.
    fn chunk_pages(&self, key: ChunkKey) -> Range<u64> {
        let first = key.section_first + key.index * CHUNK_PAGES;
        first..first + CHUNK_PAGES
    }

    /// The chunks `alias` covers, each once, found a chunk at a time.
    fn alias_chunks(&self, alias: &Alias) -> Vec<ChunkKey> {
        let pages = alias.pages();
        let mut keys = Vec::new();
        let mut page = pages.start;
        while page < pages.end {
            match self.chunk_span_of(page) {
                Some((key, _, end)) => {
                    keys.push(key);
                    page = end;
                }
                None => page += 1,
            }
        }
        keys
    }

    /// The host mapped `alias` at `at`: the spans of its fed clean pages
    /// under no pin, to make read-only now, as in every other writable
    /// alias, so a remap costs no copy. Its pinned fed pages are dirty, as
    /// a feed leaves them. Should the OS refuse the protection, the caller
    /// restores the spans and calls [`Watch::dirty_alias`].
    /// A heap still counted open at `at` stays counted over the new alias.
    pub fn add_alias(&mut self, at: u64, alias: Alias) -> Vec<Range<u64>> {
        let heaped = self.heaped.contains(&at);
        self.remove_alias(at);
        self.aliases.insert(at, alias);
        let mut protect = Vec::new();
        for key in self.alias_chunks(&alias) {
            self.by_chunk.entry(key).or_default().push(at);
            self.reage(key);
            let bits = self.alias_bits(&alias, key);
            let pinned = self.pinned(key);
            let Some(pages) = self.chunks.get_mut(&key) else {
                continue;
            };
            let fed = pages.fed & bits;
            pages.dirty |= fed & pinned;
            let clean = fed & !pages.dirty;
            protect.extend(self.alias_spans(at, &alias, key, clean));
        }
        if heaped {
            self.heap_opening(at, true);
        }
        protect
    }

    /// The fed pages of the alias at `at` are dirty: it was writable with
    /// no watch (a protection refused, or an unmap refused after its pages
    /// were restored), so a write may have missed the twin.
    pub fn dirty_alias(&mut self, at: u64) {
        let Some(alias) = self.alias(at) else {
            return;
        };
        for key in self.alias_chunks(&alias) {
            let bits = self.alias_bits(&alias, key);
            if let Some(pages) = self.chunks.get_mut(&key) {
                pages.dirty |= pages.fed & bits;
            }
        }
    }

    /// The alias at `at`, if one is.
    pub fn alias(&self, at: u64) -> Option<Alias> {
        self.aliases.get(&at).copied()
    }

    /// The view at `at` is about to be unmapped: forgotten, and the spans
    /// to restore first, so no later protect names an address that is
    /// gone.
    pub fn remove_alias(&mut self, at: u64) -> Vec<Range<u64>> {
        let Some(alias) = self.aliases.remove(&at) else {
            return Vec::new();
        };
        // A free closes its heaps first; an alias that goes with one
        // still counted open takes it with it.
        let heaped = self.heaped.remove(&at);
        let mut restore = Vec::new();
        for key in self.alias_chunks(&alias) {
            if let Some(ats) = self.by_chunk.get_mut(&key) {
                ats.retain(|&a| a != at);
                if ats.is_empty() {
                    self.by_chunk.remove(&key);
                }
            }
            if heaped {
                self.unheap(key);
            }
            self.reage(key);
            if let Some(pages) = self.chunks.get(&key) {
                restore.extend(self.alias_spans(at, &alias, key, pages.fed));
            }
        }
        restore
    }

    /// Whether chunks with no twin are trimmed by age (step 67.16): set
    /// before the first view, as a chunk joins at its views' maps. Off,
    /// every such chunk is forgotten, its out pages with it.
    pub fn trim_by_age(&mut self, on: bool) {
        self.age_trim = on;
        if !on {
            let keys: Vec<ChunkKey> = self.untwinned.keys().copied().collect();
            for key in keys {
                self.reage(key);
            }
        }
    }

    /// A heap is about to open over the alias at `at`: its chunks are
    /// never trimmed by age while it is open, as the driver keeps an
    /// opened heap resident, and their out pages are forgotten, as the
    /// open makes them resident. Called under the watch's lock before the
    /// open, so no trim of those pages runs or starts once it returns.
    /// A `pool_view` the watch was never told of is counted
    /// ([`AgeSeen::untold_heaps`]): its pages' chunks stay in the age trim.
    // shortcut: an untold view is only counted; should a run count one,
    // find its chunks by its pages instead.
    pub fn heap_opening(&mut self, at: u64, pool_view: bool) {
        let Some(alias) = self.alias(at) else {
            if pool_view {
                self.age.untold_heaps += 1;
            }
            return;
        };
        if !self.heaped.insert(at) {
            return;
        }
        for key in self.alias_chunks(&alias) {
            *self.heaps.entry(key).or_default() += 1;
            self.reage(key);
        }
    }

    /// The heap over the alias at `at` closed, or its open failed: a chunk
    /// with no heap left joins the age trim again.
    pub fn heap_closed(&mut self, at: u64) {
        if !self.heaped.remove(&at) {
            return;
        }
        let Some(alias) = self.alias(at) else {
            return;
        };
        for key in self.alias_chunks(&alias) {
            self.unheap(key);
            self.reage(key);
        }
    }

    /// One heap fewer over an alias of chunk `key`.
    fn unheap(&mut self, key: ChunkKey) {
        if let Some(count) = self.heaps.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                self.heaps.remove(&key);
            }
        }
    }

    /// The pages of chunk `key` its aliases cover.
    fn covered(&self, key: ChunkKey) -> u32 {
        let ats = self.by_chunk.get(&key).map_or(&[][..], Vec::as_slice);
        ats.iter()
            .fold(0, |bits, at| bits | self.alias_bits(&self.aliases[at], key))
    }

    /// Puts chunk `key` among the chunks trimmed by age, or takes it out,
    /// as it now stands: in while the age trim is on and it has an alias,
    /// no twin and no heap open. Its pages no alias covers any more leave
    /// the out count, as no view keeps them.
    fn reage(&mut self, key: ChunkKey) {
        let covered = self.covered(key);
        let fit = self.age_trim
            && covered != 0
            && !self.chunks.contains_key(&key)
            && !self.heaps.contains_key(&key);
        let gone = match self.untwinned.get_mut(&key) {
            Some(pages) if fit => {
                let gone = pages.out & !covered;
                pages.out &= covered;
                pages.fed = covered;
                gone
            }
            Some(_) => self.untwinned.remove(&key).map_or(0, |pages| pages.out),
            None if fit => {
                let pages = Pages {
                    fed: covered,
                    ..Pages::default()
                };
                self.untwinned.insert(key, pages);
                0
            }
            None => 0,
        };
        self.out -= u64::from(gone.count_ones());
        self.age.out_pages -= u64::from(gone.count_ones());
    }

    /// The pages of chunk `key`, twinned or trimmed by age, and whether it
    /// has a twin.
    fn pages(&self, key: ChunkKey) -> Option<(&Pages, bool)> {
        match self.chunks.get(&key) {
            Some(pages) => Some((pages, true)),
            None => self.untwinned.get(&key).map(|pages| (pages, false)),
        }
    }

    /// As [`Self::pages`], to change.
    fn pages_mut(&mut self, key: ChunkKey) -> Option<(&mut Pages, bool)> {
        match self.chunks.get_mut(&key) {
            Some(pages) => Some((pages, true)),
            None => self.untwinned.get_mut(&key).map(|pages| (pages, false)),
        }
    }

    /// The bits of chunk `key` that `alias` covers.
    fn alias_bits(&self, alias: &Alias, key: ChunkKey) -> u32 {
        let chunk = self.chunk_pages(key);
        let pages = alias.pages();
        (pages.start.max(chunk.start)..pages.end.min(chunk.end))
            .fold(0, |bits, page| bits | 1 << (page - chunk.start))
    }

    /// The spans of the pages `bits` of chunk `key` in the alias at `at`,
    /// joined where they touch; none for a read-only alias.
    fn alias_spans(&self, at: u64, alias: &Alias, key: ChunkKey, bits: u32) -> Vec<Range<u64>> {
        if !alias.writable {
            return Vec::new();
        }
        let chunk = self.chunk_pages(key);
        let pages = alias.pages();
        let mut spans: Vec<Range<u64>> = Vec::new();
        // Only the pages the alias and the chunk share: a large CPU view
        // spans many chunks.
        for page in pages.start.max(chunk.start)..pages.end.min(chunk.end) {
            if bits & 1 << (page - chunk.start) == 0 {
                continue;
            }
            let start = at + (page - alias.page) * POOL_PAGE_BYTES;
            let end = (start + POOL_PAGE_BYTES).min(at + alias.len);
            match spans.last_mut() {
                Some(last) if last.end == start => last.end = end,
                _ => spans.push(start..end),
            }
        }
        spans
    }

    /// The spans of the pages `bits` of chunk `key` in every writable
    /// alias.
    fn spans(&self, key: ChunkKey, bits: u32) -> Vec<Range<u64>> {
        let Some(ats) = self.by_chunk.get(&key) else {
            return Vec::new();
        };
        ats.iter()
            .flat_map(|at| self.alias_spans(*at, &self.aliases[at], key, bits))
            .collect()
    }

    /// The bits of chunk `key` under a pin, in any alias.
    fn pinned(&self, key: ChunkKey) -> u32 {
        let Some(ats) = self.by_chunk.get(&key).filter(|_| !self.pins.is_empty()) else {
            return 0;
        };
        let chunk = self.chunk_pages(key);
        let mut bits = 0;
        for at in ats {
            let alias = &self.aliases[at];
            for pin in &self.pins {
                let start = pin.start.max(*at);
                let end = pin.end.min(at + alias.len);
                if start >= end {
                    continue;
                }
                let first = alias.page + (start - at) / POOL_PAGE_BYTES;
                let last = alias.page + (end - 1 - at) / POOL_PAGE_BYTES;
                for page in first.max(chunk.start)..=last.min(chunk.end - 1) {
                    bits |= 1 << (page - chunk.start);
                }
            }
        }
        bits
    }

    /// Chunk `key` has a twin now, holding nothing yet, fed from the host
    /// view at `host` (0 for none).
    /// A chunk trimmed by age keeps its pages out, and their returns: the
    /// feed's read of the host view brings them back, counted as any
    /// return, so a page trimmed and used again still ends up kept.
    pub fn twin(&mut self, key: ChunkKey, host: u64) {
        let aged = self.untwinned.remove(&key);
        if let Some(aged) = &aged {
            self.age.out_pages -= u64::from(aged.out.count_ones());
        }
        let made = &mut self.twins_made;
        let pages = self.chunks.entry(key).or_insert_with(|| {
            *made += 1;
            let (out, returns) =
                aged.map_or((0, [0; CHUNK_PAGES as usize]), |a| (a.out, a.returns));
            Pages {
                twin: *made,
                out,
                returns,
                ..Pages::default()
            }
        });
        pages.host = host;
    }

    /// The pages of `bits` the twin of chunk `key` does not hold; `None`
    /// for a chunk the watch has no twin of, which must leave: its twin
    /// would be bound unfed.
    pub fn unfed(&self, key: ChunkKey, bits: u32) -> Option<u32> {
        self.chunks.get(&key).map(|pages| bits & !pages.fed)
    }

    /// The twin of chunk `key` takes the pages `bits` it does not hold:
    /// the pages it takes, and the spans to make read-only before they are
    /// copied, so a write meanwhile faults and is copied again. A pinned
    /// page is taken, left writable and dirty. `None` for a chunk with no
    /// twin, which must leave.
    pub fn feed(&mut self, key: ChunkKey, bits: u32) -> Option<(u32, Vec<Range<u64>>)> {
        let pinned = self.pinned(key);
        let pages = self.chunks.get_mut(&key)?;
        let taken = bits & !pages.fed;
        pages.fed |= taken;
        // An unfed page is never dirty: only a pinned one becomes so.
        pages.dirty |= taken & pinned;
        Some((taken, self.spans(key, taken & !pinned)))
    }

    /// A job's take of chunk `key`: its dirty pages under no pin, made
    /// clean, and the spans to make read-only before they are copied. The
    /// chunk is hot once [`HOT_JOBS`] of the last [`HOT_WINDOW`] jobs found
    /// it dirty.
    pub fn clean(&mut self, key: ChunkKey) -> Cleaned {
        // Most chunks are clean at most jobs: no alias is walked for them.
        let dirty = self.chunks.get(&key).map_or(0, |pages| pages.dirty);
        let pinned = if dirty != 0 { self.pinned(key) } else { 0 };
        let Some(pages) = self.chunks.get_mut(&key) else {
            return Cleaned::default();
        };
        let taken = pages.dirty & !pinned;
        pages.dirty &= !taken;
        pages.stir(taken);
        pages.history = pages.history << 1 | u64::from(taken != 0);
        let hot = pages.history.count_ones() >= HOT_JOBS;
        let protect = if taken != 0 {
            self.spans(key, taken)
        } else {
            Vec::new()
        };
        Cleaned {
            pages: taken,
            protect,
            hot,
        }
    }

    /// The pages `bits` of chunk `key`, just taken by a feed or a clean,
    /// wait for a copy that reads them later, on another thread (step
    /// 67.15): not trimmed until [`Watch::copied`]. The twin's number,
    /// to give [`Watch::copied`]; 0 for a chunk with no twin.
    pub fn copy_queued(&mut self, key: ChunkKey, bits: u32) -> u64 {
        self.chunks.get_mut(&key).map_or(0, |pages| {
            pages.copying |= bits;
            pages.twin
        })
    }

    /// The copy of the pages `bits` of chunk `key` read them: they may be
    /// trimmed again once quiet for [`COLD_SAMPLES`] samples more. Nothing
    /// for a chunk that left, nor for a newer twin of it than `twin`, the
    /// number [`Watch::copy_queued`] gave.
    pub fn copied(&mut self, key: ChunkKey, twin: u64, bits: u32) {
        if let Some(pages) = self.chunks.get_mut(&key).filter(|p| p.twin == twin) {
            pages.copying &= !bits;
            pages.stir(bits);
        }
    }

    /// A write fault at `address`.
    pub fn fault(&mut self, address: u64) -> Fault {
        let Some((&at, &alias)) = self.aliases.range(..=address).next_back() else {
            return Fault::NotOurs;
        };
        if address >= at + alias.len || !alias.writable {
            return Fault::NotOurs;
        }
        let index = (address - at) / POOL_PAGE_BYTES;
        if let Some((key, bit)) = self.chunk_of(alias.page + index) {
            if let Some(pages) = self.chunks.get_mut(&key) {
                if pages.fed & bit != 0 {
                    pages.dirty |= bit;
                    self.faults += 1;
                }
            }
        }
        let start = at + index * POOL_PAGE_BYTES;
        Fault::Restore(start..(start + POOL_PAGE_BYTES).min(at + alias.len))
    }

    /// The write faults the watch made so far.
    pub fn faults(&self) -> u64 {
        self.faults
    }

    /// The host wrote pool page `page` with no view: dirty if fed; in a
    /// chunk trimmed by age, young again.
    pub fn written(&mut self, page: u64) {
        if let Some((key, bit)) = self.chunk_of(page) {
            if let Some(pages) = self.chunks.get_mut(&key) {
                pages.dirty |= pages.fed & bit;
            } else if let Some(pages) = self.untwinned.get_mut(&key) {
                pages.stir(bit);
            }
        }
    }

    /// A kernel call is about to write `span`: it stays writable until the
    /// pins are next set without it. Its fed pages are dirty; the spans to
    /// restore, each inside one writable alias.
    pub fn pin(&mut self, span: Range<u64>) -> Vec<Range<u64>> {
        let mut restore: Vec<Range<u64>> = Vec::new();
        let overlapping: Vec<(u64, Alias)> = self
            .aliases
            .range(..span.end)
            .rev()
            // Aliases never overlap: the first that ends before the span
            // ends after every one before it.
            .take_while(|(&at, alias)| at + alias.len > span.start)
            .map(|(&at, &alias)| (at, alias))
            .collect();
        for (at, alias) in overlapping {
            let start = span.start.max(at);
            let end = span.end.min(at + alias.len);
            let first = alias.page + (start - at) / POOL_PAGE_BYTES;
            let last = alias.page + (end - 1 - at) / POOL_PAGE_BYTES;
            for page in first..=last {
                let Some((key, bit)) = self.chunk_of(page) else {
                    continue;
                };
                let Some(pages) = self.chunks.get_mut(&key) else {
                    continue;
                };
                pages.dirty |= pages.fed & bit;
                if alias.writable && pages.fed & bit != 0 {
                    let start = at + (page - alias.page) * POOL_PAGE_BYTES;
                    let end = (start + POOL_PAGE_BYTES).min(at + alias.len);
                    // Joined where they touch: one OS call per run.
                    match restore.last_mut() {
                        Some(last) if last.end == start => last.end = end,
                        _ => restore.push(start..end),
                    }
                }
            }
        }
        self.pins.push(span);
        restore
    }

    /// The pins are now `spans`, the reads still in flight: taken under
    /// the watch's lock, so a pin added after it is never lost.
    pub fn set_pins(&mut self, spans: Vec<Range<u64>>) {
        self.pins = spans;
    }

    /// The chunk and page bit of title address `address`, in any alias.
    pub fn chunk_at(&self, address: u64) -> Option<(ChunkKey, u32)> {
        let (&at, alias) = self.aliases.range(..=address).next_back()?;
        if address >= at + alias.len {
            return None;
        }
        self.chunk_of(alias.page + (address - at) / POOL_PAGE_BYTES)
    }

    /// Chunk `key` leaves the twin path: forgotten, and the spans to
    /// restore in every writable alias.
    /// With the age trim on, it is trimmed by age from then on, until a
    /// heap opens over an alias.
    pub fn leave(&mut self, key: ChunkKey) -> Vec<Range<u64>> {
        match self.chunks.remove(&key) {
            Some(pages) => {
                self.out -= u64::from(pages.out.count_ones());
                self.reage(key);
                self.spans(key, pages.fed)
            }
            None => Vec::new(),
        }
    }

    /// One whole trim sample, batch after batch ([`Self::trim_batch`]).
    pub fn trim_sample(&mut self) -> TrimSample {
        let mut cursor = SampleCursor::default();
        let mut sample = TrimSample::default();
        loop {
            let (batch, more) = self.trim_batch(&mut cursor);
            sample.check.extend(batch.check);
            sample.trim.extend(batch.trim);
            if !more {
                return sample;
            }
        }
    }

    /// The next batch of a trim sample from `cursor`: at most
    /// [`SAMPLE_BATCH_CHUNKS`] chunks, twinned ones first, then those
    /// trimmed by age; whether chunks remain. Each visited page fit to
    /// trim counts one more quiet sample (a dirty one none: the clean that
    /// takes it zeroes its count; a pinned one none); lists the pages out
    /// of the working set to check, about [`CHECK_MOST_PAGES`] at most a
    /// sample with the age trim on, and those quiet for [`COLD_SAMPLES`] to
    /// trim, about [`Self::trim_most_pages`] at most a sample: the rest
    /// stay cold for the next.
    pub fn trim_batch(&mut self, cursor: &mut SampleCursor) -> (TrimSample, bool) {
        let mut sample = TrimSample::default();
        let mut visited = 0;
        while visited < SAMPLE_BATCH_CHUNKS {
            let map = match cursor.twinned_done {
                false => &self.chunks,
                true => &self.untwinned,
            };
            let from = cursor.after.map_or(Bound::Unbounded, Bound::Excluded);
            let keys: Vec<ChunkKey> = map
                .range((from, Bound::Unbounded))
                .take(SAMPLE_BATCH_CHUNKS - visited)
                .map(|(&key, _)| key)
                .collect();
            for &key in &keys {
                self.sample_chunk(key, cursor, &mut sample);
            }
            visited += keys.len();
            cursor.after = keys.last().copied().or(cursor.after);
            if visited < SAMPLE_BATCH_CHUNKS {
                // This map is done.
                if cursor.twinned_done {
                    self.check_from = cursor.check_stop;
                    return (sample, false);
                }
                cursor.twinned_done = true;
                cursor.after = None;
            }
        }
        let more = match cursor.twinned_done {
            false => true,
            true => {
                let from = cursor.after.map_or(Bound::Unbounded, Bound::Excluded);
                self.untwinned
                    .range((from, Bound::Unbounded))
                    .next()
                    .is_some()
            }
        };
        (sample, more)
    }

    /// [`Self::trim_batch`]'s work on chunk `key`.
    fn sample_chunk(&mut self, key: ChunkKey, cursor: &mut SampleCursor, sample: &mut TrimSample) {
        // A twinned chunk's pinned fed pages are dirty already.
        let pinned = match cursor.twinned_done {
            true => self.pinned(key),
            false => 0,
        };
        let decay = self.age_trim;
        let most = self.trim_most_pages();
        let check = self.check_due(key, cursor);
        let Some((pages, _)) = self.pages_mut(key) else {
            return;
        };
        if pages.out != 0 && check {
            cursor.checked += pages.out.count_ones();
            sample.check.push((key, pages.out));
        }
        let fit = pages.fed & !pages.dirty & !pages.out & !pages.copying & !pinned;
        let cold = pages.age(fit, decay);
        if cold != 0 && cursor.listed < most {
            cursor.listed += cold.count_ones();
            sample.trim.push((key, cold));
        }
    }

    /// Most pages a sample lists to trim: [`TRIM_MOST_PAGES`] with the age
    /// trim on, else [`TRIM_MOST_PAGES_TWINS_ONLY`], as before step 67.16.
    fn trim_most_pages(&self) -> u32 {
        match self.age_trim {
            true => TRIM_MOST_PAGES,
            false => TRIM_MOST_PAGES_TWINS_ONLY,
        }
    }

    /// Whether chunk `key`'s out pages are listed to check at this point of
    /// the sample at `cursor`: always with the age trim off, as before step
    /// 67.16; with it on, from where the last sample stopped, until
    /// [`CHECK_MOST_PAGES`] pages are listed.
    fn check_due(&self, key: ChunkKey, cursor: &mut SampleCursor) -> bool {
        if !self.age_trim {
            return true;
        }
        let at = (cursor.twinned_done, key);
        if self.check_from.is_some_and(|from| at < from) || cursor.check_stop.is_some() {
            return false;
        }
        if cursor.checked >= CHECK_MOST_PAGES {
            cursor.check_stop = Some(at);
            return false;
        }
        true
    }

    /// Of the pages `bits` of chunk `key`, the first still fit to trim
    /// (fed, clean, not out, not being copied, not kept, not pinned; with
    /// no twin, also still cold, as a host write since the sample makes a
    /// page young), as many as [`HOLD_MOST_SPANS`] spans take, and their
    /// runs in every alias and the host view; none once the chunk left.
    /// The caller asks again for the rest.
    pub fn to_trim(&self, key: ChunkKey, bits: u32) -> (u32, Vec<PageSpan>) {
        let Some((pages, twinned)) = self.pages(key) else {
            return (0, Vec::new());
        };
        // A twinned page written since is dirty; one with no twin has only
        // its age to say so.
        let young = if twinned { 0 } else { !pages.cold() };
        let bits = bits & pages.fit() & !young & !self.pinned(key);
        self.within_hold(key, pages.host, bits)
    }

    /// Of the pages `bits` of chunk `key`, the first still out, as many as
    /// [`HOLD_MOST_SPANS`] spans take, and their runs in every alias and
    /// the host view. The caller asks again for the rest.
    pub fn to_check(&self, key: ChunkKey, bits: u32) -> (u32, Vec<PageSpan>) {
        let Some((pages, _)) = self.pages(key) else {
            return (0, Vec::new());
        };
        self.within_hold(key, pages.host, bits & pages.out)
    }

    /// The first pages of `bits`, lowest first, whose runs in every view of
    /// chunk `key` (and the host view at `host`) are at most
    /// [`HOLD_MOST_SPANS`], and those runs; at least one page, whatever its
    /// views, so the caller always moves on.
    fn within_hold(&self, key: ChunkKey, host: u64, bits: u32) -> (u32, Vec<PageSpan>) {
        let all = self.page_spans(key, host, bits);
        if all.len() <= HOLD_MOST_SPANS {
            return (bits, all);
        }
        let mut taken = 0u32;
        let mut spans = Vec::new();
        for page in set_bits(bits) {
            let more = taken | 1 << page;
            let with = self.page_spans(key, host, more);
            if taken != 0 && with.len() > HOLD_MOST_SPANS {
                break;
            }
            (taken, spans) = (more, with);
        }
        (taken, spans)
    }

    /// The trim took the pages `bits` of chunk `key` out of the working
    /// set: the pages newly out.
    pub fn trimmed(&mut self, key: ChunkKey, bits: u32) -> u32 {
        let Some((pages, twinned)) = self.pages_mut(key) else {
            return 0;
        };
        let new = bits & pages.fed & !pages.out;
        pages.out |= new;
        let new_pages = u64::from(new.count_ones());
        self.out += new_pages;
        if !twinned {
            self.age.out_pages += new_pages;
            self.age.trimmed += new_pages;
        }
        new
    }

    /// The OS refused to trim the pages `bits` of chunk `key` through some
    /// view: they wait [`COLD_SAMPLES`] samples more before the next try,
    /// so a refusal is not tried and counted at every sample.
    pub fn trim_refused(&mut self, key: ChunkKey, bits: u32) {
        if let Some((pages, _)) = self.pages_mut(key) {
            pages.stir(bits);
        }
    }

    /// The pages `bits` of chunk `key` are in the working set again: the
    /// pages that came back, and of those the pages now kept.
    pub fn came_back(&mut self, key: ChunkKey, bits: u32) -> (u32, u32) {
        let Some((pages, twinned)) = self.pages_mut(key) else {
            return (0, 0);
        };
        let back = bits & pages.out;
        pages.out &= !back;
        pages.stir(back);
        let mut kept = 0u32;
        for page in set_bits(back) {
            pages.returns[page] = pages.returns[page].saturating_add(1);
            if pages.returns[page] == RETURNS_MOST {
                kept |= 1 << page;
            }
        }
        let back_pages = u64::from(back.count_ones());
        self.out -= back_pages;
        if !twinned {
            self.age.out_pages -= back_pages;
            self.age.came_back += back_pages;
            self.age.kept += u64::from(kept.count_ones());
        }
        (back, kept)
    }

    /// What the age trim holds now and did so far.
    pub fn age_seen(&self) -> AgeSeen {
        AgeSeen {
            chunks: self.untwinned.len() as u64,
            heaped_chunks: self.heaps.len() as u64,
            aliases: self.aliases.len() as u64,
            ..self.age
        }
    }

    /// Pool pages out of the working set by the trim now, each once
    /// however many views alias it.
    pub fn out_pages(&self) -> u64 {
        self.out
    }

    /// The runs of the pages `bits` of chunk `key` in every alias, read-only
    /// ones too, and in the host view at `host` (0 for none).
    fn page_spans(&self, key: ChunkKey, host: u64, bits: u32) -> Vec<PageSpan> {
        let chunk = self.chunk_pages(key);
        let mut spans: Vec<PageSpan> = Vec::new();
        let mut push = |at: u64, bit: u32| match spans.last_mut() {
            Some(s) if s.at + s.len() == at && s.first + s.pages == bit => s.pages += 1,
            _ => spans.push(PageSpan {
                at,
                pages: 1,
                first: bit,
            }),
        };
        let ats = self.by_chunk.get(&key).map_or(&[][..], Vec::as_slice);
        for at in ats {
            let alias = &self.aliases[at];
            let pages = alias.pages();
            for page in pages.start.max(chunk.start)..pages.end.min(chunk.end) {
                let bit = (page - chunk.start) as u32;
                if bits & 1 << bit != 0 {
                    push(at + (page - alias.page) * POOL_PAGE_BYTES, bit);
                }
            }
        }
        if host != 0 {
            for bit in set_bits(bits) {
                push(host + bit as u64 * POOL_PAGE_BYTES, bit as u32);
            }
        }
        spans
    }

    /// Every chunk with a twin.
    pub fn twinned(&self) -> Vec<ChunkKey> {
        self.chunks.keys().copied().collect()
    }
}

// Span lists are compared as lists, which one span is.
#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = POOL_PAGE_BYTES;
    /// The chunk's host view.
    const HOST: u64 = 0x900_0000;
    /// Every page of a chunk.
    const KEY_ALL: u32 = u32::MAX;
    /// Chunk 0 of the section from page 1.
    const KEY: ChunkKey = ChunkKey {
        section_first: 1,
        index: 0,
    };

    /// A watch of one 40-page section from page 1, with two aliases of
    /// pages 1 and 2 (writable at 0x100_0000 and 0x200_0000) and a
    /// read-only one at 0x300_0000.
    fn watch() -> Watch {
        let mut w = Watch::default();
        w.section(Section {
            first: 1,
            pages: 40,
            handle: 0,
        });
        for (at, writable) in [(0x100_0000, true), (0x200_0000, true), (0x300_0000, false)] {
            w.add_alias(
                at,
                Alias {
                    len: 2 * PAGE,
                    page: 1,
                    writable,
                },
            );
        }
        w
    }

    #[test]
    fn a_feed_protects_every_writable_alias_of_the_pages_it_takes() {
        let mut w = watch();
        assert_eq!(w.feed(KEY, 0b11), None, "no twin yet: to leave");
        assert_eq!(w.unfed(KEY, 0b11), None, "no twin yet: to leave");
        w.twin(KEY, HOST);
        assert_eq!(w.unfed(KEY, 0b11), Some(0b11));
        let (taken, protect) = w.feed(KEY, 0b01).unwrap();
        assert_eq!(taken, 0b01);
        assert_eq!(
            protect,
            [0x100_0000..0x100_0000 + PAGE, 0x200_0000..0x200_0000 + PAGE]
        );
        assert_eq!(w.unfed(KEY, 0b11), Some(0b10));
        assert_eq!(w.feed(KEY, 0b01), Some((0, vec![])), "fed once");
    }

    #[test]
    fn a_fault_in_a_writable_alias_of_a_fed_page_marks_it_and_answers_its_span() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        assert_eq!(
            w.fault(0x200_0010),
            Fault::Restore(0x200_0000..0x200_0000 + PAGE)
        );
        assert_eq!(w.faults(), 1);
        let cleaned = w.clean(KEY);
        assert_eq!(cleaned.pages, 0b01);
        assert_eq!(cleaned.protect.len(), 2, "every writable alias again");
        assert_eq!(w.clean(KEY).pages, 0, "taken once");
    }

    #[test]
    fn a_fault_on_an_unfed_page_restores_and_marks_nothing() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        assert_eq!(
            w.fault(0x100_0000 + PAGE + 4),
            Fault::Restore(0x100_0000 + PAGE..0x100_0000 + 2 * PAGE)
        );
        assert_eq!(w.faults(), 0);
        assert_eq!(w.clean(KEY).pages, 0);
    }

    #[test]
    fn a_fault_in_a_read_only_alias_or_in_none_is_not_ours() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        assert_eq!(w.fault(0x300_0000), Fault::NotOurs, "read-only");
        assert_eq!(w.fault(0x100_0000 + 2 * PAGE), Fault::NotOurs, "past it");
        assert_eq!(w.fault(0x10), Fault::NotOurs, "before every alias");
        assert_eq!(w.faults(), 0);
    }

    #[test]
    fn a_new_alias_of_a_fed_clean_page_is_protected_not_dirtied() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        let alias = Alias {
            len: PAGE,
            page: 2,
            writable: true,
        };
        assert_eq!(
            w.add_alias(0x400_0000, alias),
            [0x400_0000..0x400_0000 + PAGE]
        );
        assert_eq!(w.clean(KEY).pages, 0, "no copy for a remap");
        assert_eq!(
            w.fault(0x400_0000),
            Fault::Restore(0x400_0000..0x400_0000 + PAGE)
        );
        assert_eq!(w.clean(KEY).pages, 0b10, "a write through it is seen");
        let read_only = Alias {
            writable: false,
            ..alias
        };
        assert_eq!(w.add_alias(0x500_0000, read_only), [], "never protected");
    }

    #[test]
    fn a_new_alias_of_a_dirty_or_pinned_page_stays_writable_and_dirty() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        w.written(1);
        w.set_pins(vec![0x400_0000 + PAGE..0x400_0000 + PAGE + 8]);
        let alias = Alias {
            len: 2 * PAGE,
            page: 1,
            writable: true,
        };
        assert_eq!(w.add_alias(0x400_0000, alias), []);
        w.set_pins(Vec::new());
        assert_eq!(w.clean(KEY).pages, 0b11);
    }

    #[test]
    fn a_dirtied_alias_marks_its_fed_pages() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        w.dirty_alias(0x300_0000);
        assert_eq!(w.clean(KEY).pages, 0b01);
        w.dirty_alias(0x900_0000);
        assert_eq!(w.clean(KEY).pages, 0, "no alias there");
    }

    #[test]
    fn a_removed_alias_is_restored_and_never_protected_again() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        assert_eq!(
            w.remove_alias(0x100_0000),
            [0x100_0000..0x100_0000 + 2 * PAGE]
        );
        assert_eq!(w.remove_alias(0x300_0000), [], "read-only: nothing");
        w.written(1);
        let cleaned = w.clean(KEY);
        assert_eq!(cleaned.protect, [0x200_0000..0x200_0000 + PAGE]);
        assert_eq!(w.fault(0x100_0000), Fault::NotOurs);
    }

    #[test]
    fn a_pinned_page_is_restored_kept_dirty_and_not_cleaned_until_unpinned() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        let restore = w.pin(0x100_0000 + 8..0x100_0000 + PAGE + 8);
        assert_eq!(restore, [0x100_0000..0x100_0000 + PAGE], "fed page only");
        assert_eq!(w.clean(KEY).pages, 0, "pinned");
        // A feed of a pinned page leaves it writable and dirty.
        assert_eq!(w.feed(KEY, 0b10), Some((0b10, vec![])));
        w.set_pins(Vec::new());
        assert_eq!(w.clean(KEY).pages, 0b11);
    }

    #[test]
    fn a_pin_added_after_the_pins_are_set_survives_them() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        w.set_pins(vec![0x200_0000..0x200_0000 + 8]);
        w.pin(0x100_0000..0x100_0000 + 8);
        assert_eq!(w.clean(KEY).pages, 0, "both pins hold the page");
    }

    #[test]
    fn hot_counts_dirty_jobs_in_a_window_not_in_a_row() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        // Dirty one job in three, as a chunk written once a frame with
        // three executes a frame.
        let mut jobs = 0;
        let mut dirty = 0;
        while dirty < HOT_JOBS {
            let written = jobs % 3 == 0;
            if written {
                w.written(1);
                dirty += 1;
            }
            jobs += 1;
            assert_eq!(w.clean(KEY).hot, dirty >= HOT_JOBS, "job {jobs}");
        }
        assert!(jobs <= HOT_WINDOW);
        // The window passes with no write: no longer hot.
        for _ in 0..HOT_WINDOW {
            w.clean(KEY);
        }
        assert!(!w.clean(KEY).hot);
    }

    #[test]
    fn a_short_burst_of_dirty_jobs_is_not_hot() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        for _ in 1..HOT_JOBS {
            w.written(1);
            assert!(!w.clean(KEY).hot);
        }
        for _ in 0..HOT_WINDOW {
            assert!(!w.clean(KEY).hot);
        }
    }

    #[test]
    fn a_pin_restores_its_pages_joined_in_one_span() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        assert_eq!(
            w.pin(0x100_0000..0x100_0000 + 2 * PAGE),
            [0x100_0000..0x100_0000 + 2 * PAGE]
        );
    }

    #[test]
    fn leave_lists_every_writable_alias_to_restore_and_forgets_the_chunk() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b10);
        assert_eq!(
            w.leave(KEY),
            [
                0x100_0000 + PAGE..0x100_0000 + 2 * PAGE,
                0x200_0000 + PAGE..0x200_0000 + 2 * PAGE
            ]
        );
        assert_eq!(w.twinned(), []);
        assert_eq!(w.fault(0x100_0000 + PAGE), {
            Fault::Restore(0x100_0000 + PAGE..0x100_0000 + 2 * PAGE)
        });
        assert_eq!(w.faults(), 0, "no longer marked");
    }

    #[test]
    fn an_alias_over_a_short_last_chunk_and_the_next_section_names_both() {
        let mut w = Watch::default();
        // Added out of order: kept in page order.
        w.section(Section {
            first: 41,
            pages: 4,
            handle: 0,
        });
        w.section(Section {
            first: 1,
            pages: 40,
            handle: 0,
        });
        let alias = Alias {
            len: 4 * PAGE,
            page: 39,
            writable: true,
        };
        let short = ChunkKey {
            section_first: 1,
            index: 1,
        };
        let next = ChunkKey {
            section_first: 41,
            index: 0,
        };
        assert_eq!(w.alias_chunks(&alias), [short, next]);
        assert_eq!(w.chunk_of(40), Some((short, 1 << 7)));
        assert_eq!(w.chunk_of(41), Some((next, 1)));
        assert_eq!(w.chunk_of(45), None);
        assert_eq!(w.chunk_of(0), None);
    }

    #[test]
    fn host_writes_and_addresses_find_their_chunk() {
        let mut w = watch();
        assert_eq!(w.chunk_at(0x200_0000 + PAGE), Some((KEY, 0b10)));
        assert_eq!(w.chunk_at(0x200_0000 + 2 * PAGE), None);
        w.twin(KEY, HOST);
        w.written(2);
        assert_eq!(w.clean(KEY).pages, 0, "unfed: nothing to copy");
        w.feed(KEY, 0b10);
        w.written(2);
        assert_eq!(w.clean(KEY).pages, 0b10);
    }

    /// Runs `n` trim samples; the last one's lists.
    fn samples(w: &mut Watch, n: u8) -> TrimSample {
        (0..n).map(|_| w.trim_sample()).last().unwrap_or_default()
    }

    #[test]
    fn a_fed_page_is_listed_to_trim_after_its_quiet_samples_not_before() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        // Unfed pages of the chunk are never listed.
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1), TrimSample::default());
        assert_eq!(w.trim_sample().trim, [(KEY, 0b11)]);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b11)], "until trimmed");
    }

    #[test]
    fn a_dirty_mark_a_clean_or_a_pin_starts_the_quiet_count_again() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        samples(&mut w, COLD_SAMPLES - 1);
        // Written and cleaned between two samples.
        w.written(1);
        w.clean(KEY);
        // Pinned: dirty while the pin holds.
        w.pin(0x200_0000 + PAGE..0x200_0000 + PAGE + 1);
        assert_eq!(w.trim_sample().trim, [], "both pages stirred");
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1).trim, [(KEY, 0b01)]);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b01)], "the pinned one waits");
        w.set_pins(Vec::new());
        w.clean(KEY);
        assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)]);
    }

    #[test]
    fn a_trimmed_page_is_listed_to_check_not_to_trim_and_counted_once() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        samples(&mut w, COLD_SAMPLES);
        let (bits, _) = w.to_trim(KEY, 0b11);
        assert_eq!(w.trimmed(KEY, bits), 0b11);
        assert_eq!(w.trimmed(KEY, bits), 0, "once");
        assert_eq!(w.out_pages(), 2);
        let sample = w.trim_sample();
        assert_eq!((sample.check, sample.trim), (vec![(KEY, 0b11)], vec![]));
        assert_eq!(w.to_trim(KEY, 0b11).0, 0, "out: not trimmed again");
        assert_eq!(w.came_back(KEY, 0b01), (0b01, 0));
        assert_eq!(w.came_back(KEY, 0b01), (0, 0), "back once");
        assert_eq!(w.out_pages(), 1);
        assert_eq!(w.to_check(KEY, 0b11).0, 0b10);
    }

    #[test]
    fn a_page_that_came_back_its_most_is_kept_and_never_listed_again() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b01);
        for round in 1..=RETURNS_MOST {
            assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b01)]);
            w.trimmed(KEY, 0b01);
            let kept = if round == RETURNS_MOST { 0b01 } else { 0 };
            assert_eq!(w.came_back(KEY, 0b01), (0b01, kept));
        }
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES), TrimSample::default());
        assert_eq!(w.to_trim(KEY, 0b01).0, 0);
    }

    #[test]
    fn a_page_of_a_chunk_that_left_is_dropped_from_every_list() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b01);
        w.leave(KEY);
        assert_eq!(w.out_pages(), 0, "its out pages leave the count");
        assert_eq!(w.trim_sample(), TrimSample::default());
        assert_eq!(w.to_trim(KEY, 0b11), (0, vec![]));
        assert_eq!(w.to_check(KEY, 0b11), (0, vec![]));
        assert_eq!(w.trimmed(KEY, 0b10), 0);
        assert_eq!(w.came_back(KEY, 0b01), (0, 0));
    }

    #[test]
    fn a_sample_lists_about_its_most_pages_to_trim_and_the_rest_next() {
        let chunks = u64::from(TRIM_MOST_PAGES_TWINS_ONLY) / CHUNK_PAGES + 2;
        let mut w = Watch::default();
        w.section(Section {
            first: 1,
            pages: chunks * CHUNK_PAGES,
            handle: 0,
        });
        for index in 0..chunks {
            let key = ChunkKey {
                section_first: 1,
                index,
            };
            w.twin(key, 0);
            w.feed(key, u32::MAX);
        }
        let pages = |sample: &TrimSample| -> u32 {
            sample.trim.iter().map(|(_, bits)| bits.count_ones()).sum()
        };
        let first = samples(&mut w, COLD_SAMPLES);
        assert!(
            (TRIM_MOST_PAGES_TWINS_ONLY..TRIM_MOST_PAGES_TWINS_ONLY + u32::BITS)
                .contains(&pages(&first))
        );
        for (key, bits) in &first.trim {
            w.trimmed(*key, *bits);
        }
        let next = w.trim_sample();
        assert_eq!(
            u64::from(pages(&first) + pages(&next)),
            chunks * CHUNK_PAGES,
            "the rest at the next"
        );
    }

    #[test]
    fn a_refused_trim_waits_its_quiet_samples_again() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)]);
        w.trim_refused(KEY, 0b01);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b10)]);
        assert_eq!(samples(&mut w, COLD_SAMPLES - 2).trim, [(KEY, 0b10)]);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b11)]);
    }

    #[test]
    fn a_page_dirtied_after_the_sample_is_not_trimmed() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        let listed = samples(&mut w, COLD_SAMPLES).trim;
        w.written(2);
        assert_eq!(w.to_trim(KEY, listed[0].1).0, 0b01);
    }

    #[test]
    fn a_page_with_no_twin_written_after_the_sample_is_not_trimmed() {
        let mut w = aged();
        let listed = samples(&mut w, COLD_SAMPLES).trim;
        assert_eq!(listed, [(KEY, 0b11)]);
        w.written(2);
        assert_eq!(w.to_trim(KEY, listed[0].1).0, 0b01);
    }

    #[test]
    fn a_page_waiting_for_its_copy_is_never_trimmed_and_waits_its_quiet_samples_after() {
        let mut w = watch();
        w.twin(KEY, HOST);
        let (taken, _) = w.feed(KEY, 0b11).unwrap();
        let twin = w.copy_queued(KEY, taken);
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES).trim, []);
        assert_eq!(w.to_trim(KEY, 0b11).0, 0, "not even listed before");
        w.copied(KEY, twin, 0b01);
        assert_eq!(w.to_trim(KEY, 0b11).0, 0b01, "copied: fit to trim");
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1).trim, []);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b01)], "the other still waits");
        w.copied(KEY, twin, 0b10);
        assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)]);
    }

    #[test]
    fn a_copy_of_a_chunk_that_left_changes_nothing() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        let twin = w.copy_queued(KEY, 0b11);
        w.leave(KEY);
        w.copied(KEY, twin, 0b11);
        assert_eq!(w.copy_queued(KEY, 0b11), 0);
        assert_eq!(w.trim_sample(), TrimSample::default());
        assert_eq!(w.to_trim(KEY, 0b11), (0, vec![]));
    }

    #[test]
    fn a_late_copy_of_a_twin_that_left_leaves_a_newer_twin_waiting() {
        let mut w = watch();
        w.twin(KEY, HOST);
        let (taken, _) = w.feed(KEY, 0b01).unwrap();
        let old = w.copy_queued(KEY, taken);
        w.leave(KEY);
        w.twin(KEY, HOST);
        let (taken, _) = w.feed(KEY, 0b01).unwrap();
        let new = w.copy_queued(KEY, taken);
        assert_ne!(old, new);
        w.copied(KEY, old, 0b01);
        assert_eq!(w.to_trim(KEY, 0b01).0, 0, "still waits for its own copy");
        w.copied(KEY, new, 0b01);
        assert_eq!(w.to_trim(KEY, 0b01).0, 0b01);
    }

    #[test]
    fn page_spans_cover_every_alias_and_the_host_view_joined_by_page() {
        let mut w = watch();
        w.twin(KEY, HOST);
        w.feed(KEY, 0b11);
        let (_, spans) = w.to_trim(KEY, 0b11);
        let span = |at, pages, first| PageSpan { at, pages, first };
        assert_eq!(
            spans,
            [
                span(0x100_0000, 2, 0),
                span(0x200_0000, 2, 0),
                span(0x300_0000, 2, 0),
                span(HOST, 2, 0),
            ]
        );
        // Two aliases side by side in the title's addresses but of pages
        // apart are two runs.
        let mut w = Watch::default();
        w.section(Section {
            first: 1,
            pages: 40,
            handle: 0,
        });
        for (at, page) in [(0x100_0000, 1), (0x100_0000 + PAGE, 5)] {
            w.add_alias(
                at,
                Alias {
                    len: PAGE,
                    page,
                    writable: true,
                },
            );
        }
        w.twin(KEY, 0);
        w.feed(KEY, 0b1_0001);
        assert_eq!(
            w.to_trim(KEY, 0b1_0001).1,
            [span(0x100_0000, 1, 0), span(0x100_0000 + PAGE, 1, 4)]
        );
    }

    /// [`watch`], trimming chunks with no twin by age.
    fn aged() -> Watch {
        let mut w = Watch::default();
        w.trim_by_age(true);
        w.section(Section {
            first: 1,
            pages: 40,
            handle: 0,
        });
        for (at, writable) in [(0x100_0000, true), (0x200_0000, true), (0x300_0000, false)] {
            w.add_alias(
                at,
                Alias {
                    len: 2 * PAGE,
                    page: 1,
                    writable,
                },
            );
        }
        w
    }

    #[test]
    fn a_chunk_with_no_twin_is_listed_after_its_samples_and_trimmed_with_no_twin_anywhere() {
        let mut w = aged();
        assert_eq!(w.twinned(), [], "no twin at all");
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1), TrimSample::default());
        assert_eq!(w.trim_sample().trim, [(KEY, 0b11)]);
        let (bits, spans) = w.to_trim(KEY, 0b11);
        assert_eq!(bits, 0b11);
        // Every alias, the read-only one too; no host view.
        let at: Vec<u64> = spans.iter().map(|s| s.at).collect();
        assert_eq!(at, [0x100_0000, 0x200_0000, 0x300_0000]);
        assert_eq!(w.trimmed(KEY, bits), 0b11);
        assert_eq!(w.out_pages(), 2);
        let seen = w.age_seen();
        assert_eq!((seen.chunks, seen.out_pages, seen.trimmed), (1, 2, 2));
        assert_eq!(seen.aliases, 3);
        assert_eq!(w.trim_sample().check, [(KEY, 0b11)]);
    }

    #[test]
    fn with_the_age_trim_off_a_chunk_with_no_twin_is_never_listed() {
        let mut w = watch();
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES), TrimSample::default());
        assert_eq!(w.to_trim(KEY, 0b11).0, 0);
        let mut w = aged();
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b01);
        w.trim_by_age(false);
        assert_eq!(w.out_pages(), 0, "forgotten with its out pages");
        assert_eq!(w.age_seen().chunks, 0);
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES), TrimSample::default());
    }

    #[test]
    fn an_aged_page_that_came_back_starts_again_is_kept_at_its_most_and_decays() {
        let mut w = aged();
        for round in 1..=RETURNS_MOST {
            assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)]);
            w.trimmed(KEY, 0b01);
            let kept = if round == RETURNS_MOST { 0b01 } else { 0 };
            assert_eq!(w.came_back(KEY, 0b01), (0b01, kept));
            // The other page was never trimmed: it stays listed, not kept.
            w.trim_refused(KEY, 0b10);
        }
        let seen = w.age_seen();
        assert_eq!((seen.came_back, seen.kept, seen.out_pages), (2, 1, 0));
        // Kept: not listed, until its quiet samples decay one return.
        for _ in 1..RETURNS_DECAY_SAMPLES {
            assert!(w
                .trim_sample()
                .trim
                .iter()
                .all(|&(_, bits)| bits & 0b01 == 0));
        }
        assert_eq!(w.to_trim(KEY, 0b01).0, 0, "still kept");
        w.trim_sample();
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1).trim, [(KEY, 0b10)]);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b11)], "tried again");
    }

    #[test]
    fn a_host_write_makes_an_aged_page_young_again() {
        let mut w = aged();
        samples(&mut w, COLD_SAMPLES - 1);
        w.written(1);
        assert_eq!(w.trim_sample().trim, [(KEY, 0b10)]);
    }

    #[test]
    fn a_chunk_under_an_opened_heap_is_never_listed_and_rejoins_once_closed() {
        let mut w = aged();
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b01);
        w.heap_opening(0x200_0000, true);
        w.heap_opening(0x200_0000, true);
        assert_eq!(w.out_pages(), 0, "the open makes its pages resident");
        let seen = w.age_seen();
        assert_eq!((seen.chunks, seen.out_pages, seen.heaped_chunks), (0, 0, 1));
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES), TrimSample::default());
        assert_eq!(w.to_trim(KEY, 0b11).0, 0);
        assert_eq!(w.to_check(KEY, 0b11).0, 0);
        w.heap_opening(0x100_0000, true);
        w.heap_closed(0x200_0000);
        assert_eq!(
            samples(&mut w, 2 * COLD_SAMPLES),
            TrimSample::default(),
            "one heap left"
        );
        w.heap_closed(0x100_0000);
        w.heap_closed(0x100_0000);
        assert_eq!(w.age_seen().heaped_chunks, 0);
        assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)], "afresh");
        // A heap over an address the watch never heard of changes nothing
        // but, for a pool view, its count.
        w.heap_opening(0x700_0000, false);
        assert_eq!(w.age_seen().untold_heaps, 0, "no pool view");
        w.heap_opening(0x700_0000, true);
        let seen = w.age_seen();
        assert_eq!((seen.heaped_chunks, seen.untold_heaps), (0, 1));
    }

    #[test]
    fn an_alias_mapped_again_under_a_counted_heap_keeps_it() {
        let mut w = aged();
        w.heap_opening(0x200_0000, true);
        let alias = w.alias(0x200_0000).unwrap();
        w.add_alias(0x200_0000, alias);
        assert_eq!(w.age_seen().heaped_chunks, 1);
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES), TrimSample::default());
        w.heap_closed(0x200_0000);
        assert_eq!(w.age_seen().heaped_chunks, 0);
    }

    #[test]
    fn a_freed_alias_takes_its_open_heap_count_with_it() {
        let mut w = aged();
        w.heap_opening(0x200_0000, true);
        w.remove_alias(0x200_0000);
        assert_eq!(w.age_seen().heaped_chunks, 0);
        assert_eq!(samples(&mut w, COLD_SAMPLES).trim, [(KEY, 0b11)]);
        // The same address mapped again starts with no heap.
        w.add_alias(
            0x200_0000,
            Alias {
                len: PAGE,
                page: 1,
                writable: true,
            },
        );
        w.heap_closed(0x200_0000);
        assert_eq!(w.age_seen().heaped_chunks, 0);
    }

    #[test]
    fn a_pinned_aged_page_is_never_listed_nor_trimmed() {
        let mut w = aged();
        w.set_pins(vec![0x100_0000 + PAGE..0x100_0000 + PAGE + 8]);
        assert_eq!(samples(&mut w, 2 * COLD_SAMPLES).trim, [(KEY, 0b01)]);
        assert_eq!(w.to_trim(KEY, 0b11).0, 0b01);
        w.set_pins(Vec::new());
        assert_eq!(w.to_trim(KEY, 0b11).0, 0b01, "the other is not cold yet");
        assert_eq!(
            w.trim_sample().trim,
            [(KEY, 0b01)],
            "its age starts at the pin's end"
        );
        assert_eq!(samples(&mut w, COLD_SAMPLES - 1).trim, [(KEY, 0b11)]);
    }

    #[test]
    fn an_aged_chunk_that_gets_a_twin_keeps_its_out_pages_and_their_returns() {
        let mut w = aged();
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b01);
        w.came_back(KEY, 0b01);
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b01);
        w.twin(KEY, HOST);
        assert_eq!(w.twinned(), [KEY]);
        assert_eq!(w.out_pages(), 1, "still out");
        assert_eq!(w.age_seen().out_pages, 0, "no longer the age trim's");
        assert_eq!(w.age_seen().chunks, 0);
        // The feed's read of the host view brings it back: its last return.
        assert_eq!(w.to_check(KEY, 0b01).0, 0b01);
        assert_eq!(w.came_back(KEY, 0b01), (0b01, 0b01));
        assert_eq!(w.out_pages(), 0);
        // Left again, it is trimmed by age again.
        w.leave(KEY);
        assert_eq!(w.age_seen().chunks, 1);
    }

    #[test]
    fn the_last_alias_gone_drops_an_aged_chunk_and_its_out_pages() {
        let mut w = aged();
        samples(&mut w, COLD_SAMPLES);
        w.trimmed(KEY, 0b11);
        w.remove_alias(0x100_0000);
        w.remove_alias(0x300_0000);
        assert_eq!(w.out_pages(), 2, "one alias still maps both pages");
        w.remove_alias(0x200_0000);
        assert_eq!(w.out_pages(), 0);
        assert_eq!(
            w.age_seen(),
            AgeSeen {
                trimmed: 2,
                ..AgeSeen::default()
            }
        );
        assert_eq!(w.trim_sample(), TrimSample::default());
        assert_eq!(w.came_back(KEY, 0b11), (0, 0));
    }

    #[test]
    fn a_page_no_alias_covers_any_more_leaves_the_out_count() {
        let mut w = aged();
        w.add_alias(
            0x400_0000,
            Alias {
                len: PAGE,
                page: 3,
                writable: true,
            },
        );
        samples(&mut w, COLD_SAMPLES);
        assert_eq!(w.trimmed(KEY, 0b111), 0b111);
        w.remove_alias(0x400_0000);
        assert_eq!(w.out_pages(), 2);
        assert_eq!(w.to_trim(KEY, 0b100).0, 0, "no view of it left");
    }

    #[test]
    fn an_aged_chunk_is_never_protected_nor_marked_by_a_fault() {
        let mut w = aged();
        let alias = Alias {
            len: 2 * PAGE,
            page: 1,
            writable: true,
        };
        assert_eq!(w.add_alias(0x400_0000, alias), []);
        assert_eq!(
            w.fault(0x100_0000),
            Fault::Restore(0x100_0000..0x100_0000 + PAGE)
        );
        assert_eq!(w.faults(), 0);
        assert_eq!(w.clean(KEY), Cleaned::default());
        assert_eq!(w.feed(KEY, 0b11), None, "no twin: to leave");
        assert_eq!(w.pin(0x100_0000..0x100_0000 + 8), []);
    }

    #[test]
    fn twinned_and_aged_pages_share_the_most_a_sample_lists() {
        let chunks = u64::from(TRIM_MOST_PAGES) / CHUNK_PAGES + 2;
        let mut w = Watch::default();
        w.trim_by_age(true);
        w.section(Section {
            first: 1,
            pages: 2 * chunks * CHUNK_PAGES,
            handle: 0,
        });
        w.add_alias(
            0x1_0000_0000,
            Alias {
                len: 2 * chunks * CHUNK_PAGES * PAGE,
                page: 1,
                writable: false,
            },
        );
        for index in 0..chunks {
            let key = ChunkKey {
                section_first: 1,
                index,
            };
            w.twin(key, 0);
            w.feed(key, u32::MAX);
        }
        let pages = |sample: &TrimSample| -> u32 {
            sample.trim.iter().map(|(_, bits)| bits.count_ones()).sum()
        };
        let first = samples(&mut w, COLD_SAMPLES);
        assert!((TRIM_MOST_PAGES..TRIM_MOST_PAGES + u32::BITS).contains(&pages(&first)));
        assert!(
            first.trim.iter().all(|(key, _)| key.index < chunks),
            "twinned first"
        );
    }

    #[test]
    fn one_batch_visits_at_most_its_chunks_and_the_sample_goes_on_after_them() {
        let chunks = SAMPLE_BATCH_CHUNKS as u64 * 2 + 3;
        let mut w = Watch::default();
        w.trim_by_age(true);
        w.section(Section {
            first: 1,
            pages: chunks * CHUNK_PAGES,
            handle: 0,
        });
        w.add_alias(
            0x1_0000_0000,
            Alias {
                len: chunks * CHUNK_PAGES * PAGE,
                page: 1,
                writable: true,
            },
        );
        // Two twinned chunks first, then the aged ones.
        for index in 0..2 {
            let key = ChunkKey {
                section_first: 1,
                index,
            };
            w.twin(key, 0);
            w.feed(key, u32::MAX);
        }
        // A page of each chunk out, so a batch lists to check each chunk
        // it visits (far fewer pages than a sample checks at most).
        samples(&mut w, COLD_SAMPLES);
        for index in 0..chunks {
            let key = ChunkKey {
                section_first: 1,
                index,
            };
            assert_eq!(w.trimmed(key, 1), 1);
        }
        let mut cursor = SampleCursor::default();
        let mut batches = 0;
        let mut visited = Vec::new();
        loop {
            let (batch, more) = w.trim_batch(&mut cursor);
            assert!(batch.check.len() <= SAMPLE_BATCH_CHUNKS, "batch {batches}");
            visited.extend(batch.check.iter().map(|&(key, _)| key.index));
            batches += 1;
            if !more {
                break;
            }
        }
        assert_eq!(batches, 3);
        assert_eq!(
            visited,
            (0..chunks).collect::<Vec<_>>(),
            "each chunk once, twinned first"
        );
    }

    /// A watch with the age trim `on`, of `chunks` chunks of one section
    /// from page 1, each twinned and fed whole, under one read-only alias,
    /// every page out.
    fn all_out(chunks: u64, on: bool) -> Watch {
        let mut w = Watch::default();
        w.trim_by_age(on);
        w.section(Section {
            first: 1,
            pages: chunks * CHUNK_PAGES,
            handle: 0,
        });
        w.add_alias(
            0x1_0000_0000,
            Alias {
                len: chunks * CHUNK_PAGES * PAGE,
                page: 1,
                writable: false,
            },
        );
        for index in 0..chunks {
            let key = ChunkKey {
                section_first: 1,
                index,
            };
            w.twin(key, 0);
            w.feed(key, u32::MAX);
            w.trimmed(key, u32::MAX);
        }
        w
    }

    #[test]
    fn a_sample_checks_at_most_its_pages_and_the_next_goes_on_from_there() {
        let chunks = u64::from(CHECK_MOST_PAGES) / CHUNK_PAGES + 3;
        let mut w = all_out(chunks, true);
        let indexes = |sample: &TrimSample| -> Vec<u64> {
            sample.check.iter().map(|(key, _)| key.index).collect()
        };
        let first = indexes(&w.trim_sample());
        let most = u64::from(CHECK_MOST_PAGES) / CHUNK_PAGES;
        assert_eq!(first, (0..most).collect::<Vec<_>>());
        let second = indexes(&w.trim_sample());
        assert_eq!(second, (most..chunks).collect::<Vec<_>>(), "from there");
        let third = indexes(&w.trim_sample());
        assert_eq!(third, first, "then from the start again");
        // Off, as before step 67.16: every out page at every sample.
        let mut w = all_out(chunks, false);
        assert_eq!(indexes(&w.trim_sample()), (0..chunks).collect::<Vec<_>>());
    }

    #[test]
    fn with_the_age_trim_off_a_kept_twinned_page_is_kept_for_the_run() {
        for on in [false, true] {
            let mut w = watch();
            w.trim_by_age(on);
            w.twin(KEY, HOST);
            w.feed(KEY, 0b01);
            for _ in 0..RETURNS_MOST {
                samples(&mut w, COLD_SAMPLES);
                w.trimmed(KEY, 0b01);
                w.came_back(KEY, 0b01);
            }
            let listed = samples(&mut w, RETURNS_DECAY_SAMPLES + COLD_SAMPLES).trim;
            let expected: &[(ChunkKey, u32)] = if on { &[(KEY, 0b01)] } else { &[] };
            assert_eq!(listed, expected, "age trim {on}");
        }
    }

    #[test]
    fn one_hold_trims_or_checks_at_most_its_spans_and_the_rest_after() {
        // Every page of the chunk in its own one-page alias, so each page
        // is one span per alias: two views of each page, writable and not.
        let mut w = Watch::default();
        w.trim_by_age(true);
        w.section(Section {
            first: 1,
            pages: CHUNK_PAGES,
            handle: 0,
        });
        for page in 0..CHUNK_PAGES {
            for (view, writable) in [(0, true), (1, false)] {
                let at = 0x1_0000_0000 + (2 * page + view) * 2 * PAGE;
                let alias = Alias {
                    len: PAGE,
                    page: 1 + page,
                    writable,
                };
                w.add_alias(at, alias);
            }
        }
        samples(&mut w, COLD_SAMPLES);
        let all = KEY_ALL;
        let mut left = all;
        let mut holds = 0;
        while left != 0 {
            let (bits, spans) = w.to_trim(KEY, left);
            assert!(bits != 0, "each hold moves on");
            assert!(spans.len() <= HOLD_MOST_SPANS, "hold {holds}");
            assert_eq!(spans.len() as u32, 2 * bits.count_ones());
            w.trimmed(KEY, bits);
            left &= !bits;
            holds += 1;
        }
        assert_eq!(holds, 2 * CHUNK_PAGES as usize / HOLD_MOST_SPANS);
        let (bits, spans) = w.to_check(KEY, all);
        assert!(spans.len() <= HOLD_MOST_SPANS);
        assert_eq!(bits.count_ones() as usize, HOLD_MOST_SPANS / 2);
    }

    #[test]
    fn a_page_with_more_views_than_a_hold_takes_still_goes_whole() {
        let mut w = Watch::default();
        w.trim_by_age(true);
        w.section(Section {
            first: 1,
            pages: CHUNK_PAGES,
            handle: 0,
        });
        let views = HOLD_MOST_SPANS as u64 + 1;
        for view in 0..views {
            let alias = Alias {
                len: PAGE,
                page: 1,
                writable: false,
            };
            w.add_alias(0x1_0000_0000 + view * 2 * PAGE, alias);
        }
        samples(&mut w, COLD_SAMPLES);
        let (bits, spans) = w.to_trim(KEY, 0b1);
        assert_eq!((bits, spans.len() as u64), (0b1, views));
    }
}
