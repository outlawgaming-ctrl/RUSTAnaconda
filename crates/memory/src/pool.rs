//! The title's physical pool pages keyed by chunk (docs/shader-draw-form.md
//! §12.4 step 67.10; design §2.1), as pure logic.
//!
//! The console maps one physical page at many addresses, and each mapping
//! is a view of its own on the host. Truth is keyed by the page, not the
//! address: a page number names one 64 KiB piece of one allocation
//! ([`Section`]), and the pages of a section are grouped into fixed chunks
//! ([`CHUNK_PAGES`]), the grain a later step keeps in card memory. A view
//! is keyed by the chunks it covers ([`PoolAt`]), so every alias of a page
//! names the same chunk.
//!
//! In step 67.10 the keys only count: which chunks the GPU used, so how
//! much card memory a chunk twin of each would take, how many views cross
//! a chunk, and which chunks the GPU writes ([`PoolCounts`]). Nothing the
//! GPU sees changes.

use crate::touch::POOL_PAGE_BYTES;
use crate::twins::Use;
use std::collections::BTreeSet;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Microseconds in a millisecond, for the staging waits on the line.
const MICROS_PER_MILLI: u64 = 1000;

mod watch;
pub use watch::{
    AgeSeen, Alias, Cleaned, Fault, PageSpan, SampleCursor, TrimSample, Watch, CHECK_MOST_PAGES,
    COLD_SAMPLES, HOLD_MOST_SPANS, HOT_JOBS, HOT_WINDOW, RETURNS_DECAY_SAMPLES, RETURNS_MOST,
    SAMPLE_BATCH_CHUNKS, TRIM_EVERY_JOBS, TRIM_MOST_PAGES, TRIM_MOST_PAGES_TWINS_ONLY, TRIM_PERIOD,
};

/// The bytes of the staging ring that pool twins in plain VRAM are
/// filled through (step 67.15).
// shortcut: a guess; a run's staging waits on the sections line say
// whether the first frames' feeds need more.
pub const POOL_STAGING_BYTES: u64 = 32 << 20;

/// The pages in one chunk: 2 MiB, the grain of [`crate::sections`].
// shortcut: a guess; the step 67.10 counts of a run say what card memory
// it costs, and a smaller chunk is one constant away.
pub const CHUNK_PAGES: u64 = 32;
/// The bytes in one whole chunk.
pub const CHUNK_BYTES: u64 = CHUNK_PAGES * POOL_PAGE_BYTES;

/// One allocation of the title's physical pages: pages `first..first +
/// pages`, backed by one page-file section whose handle is `handle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    pub first: u64,
    pub pages: u64,
    pub handle: usize,
}

impl Section {
    /// Whether the `pages` pages from `page` all lie in this section.
    fn holds(&self, page: u64, pages: u64) -> bool {
        let end = page.checked_add(pages);
        let own_end = self.first.checked_add(self.pages);
        match (end, own_end) {
            (Some(end), Some(own_end)) => self.first <= page && end <= own_end,
            _ => false,
        }
    }

    /// The bytes of chunk `index` of this section: [`CHUNK_BYTES`], or
    /// fewer for a short last chunk; 0 past the end.
    pub fn chunk_bytes(&self, index: u64) -> u64 {
        let start = index.saturating_mul(CHUNK_PAGES);
        self.pages.saturating_sub(start).min(CHUNK_PAGES) * POOL_PAGE_BYTES
    }
}

/// One chunk: the section it lies in, by its first page, and its index in
/// that section. A chunk never spans two sections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkKey {
    pub section_first: u64,
    pub index: u64,
}

/// The chunks a view covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSpan {
    /// All of it lies in one chunk.
    One(ChunkKey),
    /// It runs from the first chunk to the last, both of one section.
    Crosses(ChunkKey, ChunkKey),
}

impl ChunkSpan {
    /// Every chunk the span covers, in order.
    pub fn keys(self) -> impl Iterator<Item = ChunkKey> {
        let (first, last) = match self {
            ChunkSpan::One(key) => (key, key),
            ChunkSpan::Crosses(first, last) => (first, last),
        };
        (first.index..=last.index).map(move |index| ChunkKey {
            section_first: first.section_first,
            index,
        })
    }
}

/// Where a view lies in the pool: the chunks it covers and the offset of
/// its first byte in the first of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolAt {
    pub chunks: ChunkSpan,
    pub offset: u64,
}

/// The chunks the `pages` pages from `page` cover, or `None` when they are
/// no pages, or not all one of `sections`' (arithmetic past `u64` included).
pub fn chunk_span(sections: &[Section], page: u64, pages: u64) -> Option<PoolAt> {
    if pages == 0 {
        return None;
    }
    let section = sections.iter().find(|s| s.holds(page, pages))?;
    let first_page = page - section.first;
    let last_page = first_page + (pages - 1);
    let key = |index| ChunkKey {
        section_first: section.first,
        index,
    };
    let (first, last) = (first_page / CHUNK_PAGES, last_page / CHUNK_PAGES);
    let chunks = if first == last {
        ChunkSpan::One(key(first))
    } else {
        ChunkSpan::Crosses(key(first), key(last))
    };
    Some(PoolAt {
        chunks,
        offset: (first_page % CHUNK_PAGES) * POOL_PAGE_BYTES,
    })
}

/// The bits of the pages of its chunk a view of `len` bytes from byte
/// `offset` of the chunk covers (step 67.11).
pub fn page_bits(offset: u64, len: u64) -> u32 {
    let first = offset / POOL_PAGE_BYTES;
    let end = offset
        .saturating_add(len)
        .div_ceil(POOL_PAGE_BYTES)
        .min(CHUNK_PAGES);
    (first..end).fold(0, |bits, page| bits | 1 << page)
}

/// The runs of set bits of a chunk's `pages`, as page ranges in it.
pub fn page_runs(pages: u32) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::new();
    for page in (0..CHUNK_PAGES).filter(|p| pages & 1 << p != 0) {
        match out.last_mut() {
            Some(last) if last.end == page => last.end += 1,
            _ => out.push(page..page + 1),
        }
    }
    out
}

/// A view of the title's physical pages, as the host mapped it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolView {
    /// The view's title address and bytes.
    pub at: u64,
    pub len: u64,
    /// The number of its first pool page (not the title's frame number).
    pub page: u64,
    /// Whether the host mapped it read-write.
    pub writable: bool,
    /// Whether it lies in a GPU-visible range, so the GPU may use it.
    pub gpu_visible: bool,
}

/// A GPU-visible view keyed by chunk, and whether the GPU has used it so
/// far: each view adds its chunks to the counts once, so a use costs a
/// branch after the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Keyed {
    pub at: PoolAt,
    used: bool,
    written: bool,
}

/// The pool as keyed for the GPU: its sections, the chunks the GPU used
/// and wrote, and the counts the measure line reads.
#[derive(Debug, Default)]
pub struct Pool {
    sections: Vec<Section>,
    used: BTreeSet<ChunkKey>,
    written: BTreeSet<ChunkKey>,
    counts: Arc<PoolCounts>,
}

impl Pool {
    /// The counts, shared with the measure line.
    pub fn counts(&self) -> &Arc<PoolCounts> {
        &self.counts
    }

    /// The title allocated `section`.
    pub fn section(&mut self, section: Section) {
        self.sections.push(section);
    }

    /// The section whose first page is `first`.
    pub fn section_of(&self, first: u64) -> Option<Section> {
        self.sections.iter().find(|s| s.first == first).copied()
    }

    /// `view` keyed by chunk, counted; `None` when its pages are not one
    /// known section's, counted too.
    pub fn key(&self, view: &PoolView) -> Option<Keyed> {
        let pages = view.len.div_ceil(POOL_PAGE_BYTES);
        let Some(at) = chunk_span(&self.sections, view.page, pages) else {
            add(&self.counts.no_section, 1);
            return None;
        };
        add(&self.counts.keyed, 1);
        if matches!(at.chunks, ChunkSpan::Crosses(..)) {
            add(&self.counts.crossing, 1);
        }
        Some(Keyed {
            at,
            used: false,
            written: false,
        })
    }

    /// The GPU uses `keyed` as `used`: its chunks join the used (and for a
    /// write, the written) chunks, the first time only.
    pub fn used(&mut self, keyed: &mut Keyed, used: Use) {
        if !keyed.used {
            keyed.used = true;
            let bytes = self.join(keyed.at.chunks, Joined::Used);
            add(&self.counts.used_bytes, bytes);
        }
        if used == Use::Write && !keyed.written {
            keyed.written = true;
            add(&self.counts.written_views, 1);
            let bytes = self.join(keyed.at.chunks, Joined::Written);
            add(&self.counts.written_bytes, bytes);
        }
    }

    /// Adds `span`'s chunks to `to`, and gives the bytes of those new to it.
    fn join(&mut self, span: ChunkSpan, to: Joined) -> u64 {
        let mut bytes = 0;
        for key in span.keys() {
            let set = match to {
                Joined::Used => &mut self.used,
                Joined::Written => &mut self.written,
            };
            if !set.insert(key) {
                continue;
            }
            let counter = match to {
                Joined::Used => &self.counts.used_chunks,
                Joined::Written => &self.counts.written_chunks,
            };
            add(counter, 1);
            bytes += self
                .sections
                .iter()
                .find(|s| s.first == key.section_first)
                .map_or(0, |s| s.chunk_bytes(key.index));
        }
        bytes
    }
}

/// Which chunk set [`Pool::join`] adds to.
#[derive(Clone, Copy)]
enum Joined {
    Used,
    Written,
}

/// Why a pool chunk keeps the per-view path in system RAM for the run, in
/// place of a card-memory twin (step 67.11). Each is one hatch, which the
/// host's execute counts (`anaconda_api`'s table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PoolKept {
    /// The switch is on and the path cannot run: no card memory the CPU
    /// writes with `ANACONDA_POOL_TWIN_COPY` off, no copier for twins in
    /// plain VRAM (step 67.15), an integrated adapter, heaps opened at
    /// commit, or no fault handler.
    /// Once a run (`Hatch::PoolVramUnavailable`).
    Unavailable,
    /// A view the GPU used lies across two chunks: each keeps RAM
    /// (`Hatch::PoolChunkCrossed`). Once a chunk.
    Crossed,
    /// A GPU-visible view of pages of no section the GPU was told
    /// (`Hatch::PoolChunkNoSection`). Once a view.
    NoSection,
    /// A dispatch, a draw whose vertices store or a value write names the chunk
    /// (`Hatch::TwinGpuWritten`). Once a chunk.
    GpuWritten,
    /// Its twin is past the card's budget or `ANACONDA_VRAM_MIB`, or a
    /// buffer or host view was refused (`Hatch::TwinSpilled`). Once a
    /// chunk.
    Spilled,
    /// Dirty in [`HOT_JOBS`] of the last [`HOT_WINDOW`] jobs
    /// (`Hatch::PoolTwinHot`). Once a
    /// chunk.
    Hot,
    /// The OS refused a protection change (`Hatch::PoolProtectRefused`).
    /// Once a chunk.
    ProtectRefused,
    /// More file reads were in flight than the host tracks: every chunk
    /// leaves for the run (`Hatch::TwinUnseenReads`). Once a run.
    UnseenReads,
    /// A served file read was refused over a pool page: every chunk
    /// leaves for the run (`Hatch::PoolReadRefused`). Once a run.
    ReadRefused,
    /// The copy job could not be sent, so the twins would be stale: every
    /// chunk leaves (`Hatch::TwinCopyFailed`). Once a chunk.
    CopyFailed,
}

impl PoolKept {
    /// Every reason, in [`Self::index`] order.
    pub const ALL: [PoolKept; 10] = [
        PoolKept::Unavailable,
        PoolKept::Crossed,
        PoolKept::NoSection,
        PoolKept::GpuWritten,
        PoolKept::Spilled,
        PoolKept::Hot,
        PoolKept::ProtectRefused,
        PoolKept::UnseenReads,
        PoolKept::ReadRefused,
        PoolKept::CopyFailed,
    ];

    /// Its position in [`Self::ALL`].
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// The pool's running totals: atomics, so the measure line never waits for
/// the held lock.
#[derive(Debug, Default)]
pub struct PoolCounts {
    keyed: AtomicU64,
    crossing: AtomicU64,
    no_section: AtomicU64,
    used_chunks: AtomicU64,
    used_bytes: AtomicU64,
    written_views: AtomicU64,
    written_chunks: AtomicU64,
    written_bytes: AtomicU64,
    twin_chunks: AtomicU64,
    twin_bytes: AtomicU64,
    fed_bytes: AtomicU64,
    copied_bytes: AtomicU64,
    jobs: AtomicU64,
    faults: AtomicU64,
    trimmed_bytes: AtomicU64,
    came_back: AtomicU64,
    kept_pages: AtomicU64,
    trim_refused: AtomicU64,
    trim_unlocked: AtomicU64,
    staging_waits: AtomicU64,
    staging_wait_micros: AtomicU64,
    /// The age trim as of the last sample (step 67.16): [`AgeSeen`]'s
    /// fields, in its order.
    age: [AtomicU64; AGE_FIELDS],
    /// Trim samples run, the longest the trim held the watch's lock once,
    /// and the longest it held it in all over one sample.
    trim_samples: AtomicU64,
    longest_hold_micros: AtomicU64,
    longest_sample_hold_micros: AtomicU64,
    /// The process's hard faults as the trim thread last read them, plus
    /// one; 0 while never read.
    hard_faults_plus_one: AtomicU64,
    /// The trim's refusals and stop, not yet taken for the hatches.
    trim_new: [AtomicU64; 2],
    /// Chunks kept by reason, running.
    kept: [AtomicU64; PoolKept::ALL.len()],
    /// The same, not yet taken for the hatches.
    kept_new: [AtomicU64; PoolKept::ALL.len()],
}

/// The fields of [`AgeSeen`], as [`PoolCounts`] keeps them.
const AGE_FIELDS: usize = 8;

/// [`AgeSeen`]'s fields in order, and back.
fn age_fields(seen: &AgeSeen) -> [u64; AGE_FIELDS] {
    [
        seen.chunks,
        seen.out_pages,
        seen.trimmed,
        seen.came_back,
        seen.kept,
        seen.heaped_chunks,
        seen.aliases,
        seen.untold_heaps,
    ]
}

/// The [`AgeSeen`] of `fields`, in [`age_fields`]'s order.
fn age_of(fields: [u64; AGE_FIELDS]) -> AgeSeen {
    let [chunks, out_pages, trimmed, came_back, kept, heaped_chunks, aliases, untold_heaps] =
        fields;
    AgeSeen {
        chunks,
        out_pages,
        trimmed,
        came_back,
        kept,
        heaped_chunks,
        aliases,
        untold_heaps,
    }
}

/// `took` in whole microseconds, at most `u64::MAX`.
fn micros(took: Duration) -> u64 {
    u64::try_from(took.as_micros()).unwrap_or(u64::MAX)
}

/// Adds `n` to `counter`.
fn add(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

impl PoolCounts {
    /// A chunk twin of `bytes` was made.
    pub fn twin_made(&self, bytes: u64) {
        add(&self.twin_chunks, 1);
        add(&self.twin_bytes, bytes);
    }

    /// A chunk twin of `bytes` was let go of.
    pub fn twin_gone(&self, bytes: u64) {
        self.twin_chunks.fetch_sub(1, Ordering::Relaxed);
        self.twin_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// The card bytes the chunk twins hold now.
    pub fn twin_bytes(&self) -> u64 {
        self.twin_bytes.load(Ordering::Relaxed)
    }

    /// A feed copied `bytes` into a twin.
    pub fn fed(&self, bytes: u64) {
        add(&self.fed_bytes, bytes);
    }

    /// A job copied `bytes` into the twins.
    pub fn job(&self, bytes: u64) {
        add(&self.jobs, 1);
        add(&self.copied_bytes, bytes);
    }

    /// The watch's write faults are `faults` in all.
    pub fn faults(&self, faults: u64) {
        self.faults.fetch_max(faults, Ordering::Relaxed);
    }

    /// A chunk (or for a run-wide reason, the pool) keeps RAM for `why`.
    pub fn kept(&self, why: PoolKept) {
        add(&self.kept[why.index()], 1);
        add(&self.kept_new[why.index()], 1);
    }

    /// The trim's sample left `pages` pool pages out of the working set,
    /// each once however many views alias it.
    pub fn trimmed(&self, pages: u64) {
        self.trimmed_bytes
            .store(pages.saturating_mul(POOL_PAGE_BYTES), Ordering::Relaxed);
    }

    /// `back` trimmed pages came back, `kept` of them now kept for the run.
    pub fn came_back(&self, back: u32, kept: u32) {
        add(&self.came_back, back.into());
        add(&self.kept_pages, kept.into());
    }

    /// The OS refused a trim or a query of one chunk's pages.
    pub fn trim_refused(&self) {
        add(&self.trim_refused, 1);
        add(&self.trim_new[0], 1);
    }

    /// A trim unlocked locked pages: trimming stops for the run.
    pub fn trim_unlocked(&self) {
        add(&self.trim_unlocked, 1);
        add(&self.trim_new[1], 1);
    }

    /// A copy into the twins waited `took` for room in the staging ring
    /// (step 67.15).
    pub fn staging_waited(&self, took: Duration) {
        add(&self.staging_waits, 1);
        add(&self.staging_wait_micros, micros(took));
    }

    /// A trim sample ended, the watch's age trim then `seen` (step 67.16).
    pub fn sampled(&self, seen: AgeSeen) {
        add(&self.trim_samples, 1);
        for (field, value) in self.age.iter().zip(age_fields(&seen)) {
            field.store(value, Ordering::Relaxed);
        }
    }

    /// The trim held the watch's lock for `took` once.
    pub fn held(&self, took: Duration) {
        self.longest_hold_micros
            .fetch_max(micros(took), Ordering::Relaxed);
    }

    /// The trim held the watch's lock for `took` in all over one sample.
    pub fn sample_held(&self, took: Duration) {
        self.longest_sample_hold_micros
            .fetch_max(micros(took), Ordering::Relaxed);
    }

    /// The process's hard faults read now, `None` when the system did not
    /// say: read on the trim thread, never a title thread (step 67.16).
    pub fn hard_faults(&self, read: Option<u64>) {
        let plus_one = read.map_or(0, |n| n.saturating_add(1));
        self.hard_faults_plus_one.store(plus_one, Ordering::Relaxed);
    }

    /// The trim's refusals and stops since the last call, for the
    /// execute's hatches.
    pub fn take_trim(&self) -> [u64; 2] {
        std::array::from_fn(|i| self.trim_new[i].swap(0, Ordering::Relaxed))
    }

    /// The kept counts since the last call, by [`PoolKept::ALL`], for the
    /// execute's hatches.
    pub fn take_kept(&self) -> [u64; PoolKept::ALL.len()] {
        std::array::from_fn(|i| self.kept_new[i].swap(0, Ordering::Relaxed))
    }

    /// The totals now.
    pub fn seen(&self) -> PoolSeen {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        PoolSeen {
            keyed: load(&self.keyed),
            crossing: load(&self.crossing),
            no_section: load(&self.no_section),
            used_chunks: load(&self.used_chunks),
            used_bytes: load(&self.used_bytes),
            written_views: load(&self.written_views),
            written_chunks: load(&self.written_chunks),
            written_bytes: load(&self.written_bytes),
            twin_chunks: load(&self.twin_chunks),
            twin_bytes: load(&self.twin_bytes),
            fed_bytes: load(&self.fed_bytes),
            copied_bytes: load(&self.copied_bytes),
            jobs: load(&self.jobs),
            faults: load(&self.faults),
            trimmed_bytes: load(&self.trimmed_bytes),
            came_back: load(&self.came_back),
            kept_pages: load(&self.kept_pages),
            trim_refused: load(&self.trim_refused),
            trim_unlocked: load(&self.trim_unlocked),
            staging_waits: load(&self.staging_waits),
            staging_wait_micros: load(&self.staging_wait_micros),
            age: age_of(std::array::from_fn(|i| load(&self.age[i]))),
            trim_samples: load(&self.trim_samples),
            longest_hold_micros: load(&self.longest_hold_micros),
            longest_sample_hold_micros: load(&self.longest_sample_hold_micros),
            hard_faults: load(&self.hard_faults_plus_one).checked_sub(1),
            kept: std::array::from_fn(|i| load(&self.kept[i])),
        }
    }
}

/// [`PoolCounts`] as read for one line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolSeen {
    /// GPU-visible views keyed by chunk in the run.
    pub keyed: u64,
    /// Of those, views across two chunks or more.
    pub crossing: u64,
    /// GPU-visible views whose pages are no known section's.
    pub no_section: u64,
    /// Distinct chunks the GPU used, and their bytes: the card memory a
    /// twin of each would take.
    pub used_chunks: u64,
    pub used_bytes: u64,
    /// Views the GPU wrote, and the distinct chunks they cover with their
    /// bytes: what a chunk twin could not hold.
    pub written_views: u64,
    pub written_chunks: u64,
    pub written_bytes: u64,
    /// Chunks with a card-memory twin now, and their bytes (step 67.11).
    pub twin_chunks: u64,
    pub twin_bytes: u64,
    /// Bytes copied into twins at a first use, and by the jobs, with the
    /// jobs run and the write faults taken.
    pub fed_bytes: u64,
    pub copied_bytes: u64,
    pub jobs: u64,
    pub faults: u64,
    /// Bytes of pool pages out of the working set by the trim at its last
    /// sample (step 67.12), the pages that came back after a trim and
    /// those kept for the run, and the trims refused and stopped.
    pub trimmed_bytes: u64,
    pub came_back: u64,
    pub kept_pages: u64,
    pub trim_refused: u64,
    pub trim_unlocked: u64,
    /// The copies into twins filled through the staging ring that waited
    /// for room in it, and their time in all (step 67.15).
    pub staging_waits: u64,
    pub staging_wait_micros: u64,
    /// The age trim as of the last sample (step 67.16), the samples run,
    /// and the longest the trim held the watch's lock, which title threads
    /// wait on, once and in all over one sample.
    pub age: AgeSeen,
    pub trim_samples: u64,
    pub longest_hold_micros: u64,
    pub longest_sample_hold_micros: u64,
    /// The process's hard faults as the trim thread last read them;
    /// `None` while never read.
    pub hard_faults: Option<u64>,
    /// Chunks kept in RAM by reason, by [`PoolKept::ALL`].
    pub kept: [u64; PoolKept::ALL.len()],
}

impl fmt::Display for PoolSeen {
    /// The text the `[measure] sections` line ends with while the pool is
    /// keyed: running totals only.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            ", pool views keyed {} (across a chunk {}, of no section {}), \
             pool chunks GPU-used {} of {:#x} bytes, GPU-written {} of {:#x} bytes \
             by {} views",
            self.keyed,
            self.crossing,
            self.no_section,
            self.used_chunks,
            self.used_bytes,
            self.written_chunks,
            self.written_bytes,
            self.written_views
        )?;
        let [unavailable, crossed, no_section, gpu_written, spilled, hot, protect, unseen, read, copy] =
            self.kept;
        write!(
            f,
            ", pool twins {} of {:#x} bytes, fed {:#x}, copied {:#x} in {} jobs, \
             write faults {}, kept: unavailable {unavailable}, crossed {crossed}, \
             no section {no_section}, GPU-written {gpu_written}, spilled {spilled}, hot {hot}, \
             protect refused {protect}, unseen reads {unseen}, read refused {read}, \
             copy failed {copy}",
            self.twin_chunks,
            self.twin_bytes,
            self.fed_bytes,
            self.copied_bytes,
            self.jobs,
            self.faults
        )?;
        write!(
            f,
            ", pool trimmed from RAM {:#x} bytes, came back {} pages, kept {} pages, \
             trims refused {}, trim stopped {}, staging waits {} ({} ms)",
            self.trimmed_bytes,
            self.came_back,
            self.kept_pages,
            self.trim_refused,
            self.trim_unlocked,
            self.staging_waits,
            self.staging_wait_micros / MICROS_PER_MILLI
        )?;
        let age = &self.age;
        write!(
            f,
            ", age trim: chunks {}, pages out {} ({:#x} bytes), trimmed {} pages, came back {}, \
             kept {}, chunks under opened heaps {}, trim samples {}, longest hold of the watch \
             {} us, longest sample's holds {} us, views told to the watch {}, heaps opened over \
             views never told {}",
            age.chunks,
            age.out_pages,
            age.out_pages.saturating_mul(POOL_PAGE_BYTES),
            age.trimmed,
            age.came_back,
            age.kept,
            age.heaped_chunks,
            self.trim_samples,
            self.longest_hold_micros,
            self.longest_sample_hold_micros,
            age.aliases,
            age.untold_heaps
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two sections: 40 pages from page 1 (one whole chunk and a short one
    /// of 8 pages), and 4 pages from page 41.
    fn sections() -> Vec<Section> {
        vec![
            Section {
                first: 1,
                pages: 40,
                handle: 7,
            },
            Section {
                first: 41,
                pages: 4,
                handle: 8,
            },
        ]
    }

    fn key(section_first: u64, index: u64) -> ChunkKey {
        ChunkKey {
            section_first,
            index,
        }
    }

    #[test]
    fn a_page_maps_to_its_section_and_chunk() {
        let s = sections();
        let at = |page| chunk_span(&s, page, 1).map(|at| (at.chunks, at.offset));
        assert_eq!(at(1), Some((ChunkSpan::One(key(1, 0)), 0)));
        assert_eq!(
            at(32),
            Some((ChunkSpan::One(key(1, 0)), 31 * POOL_PAGE_BYTES))
        );
        assert_eq!(at(33), Some((ChunkSpan::One(key(1, 1)), 0)));
        assert_eq!(
            at(41),
            Some((ChunkSpan::One(key(41, 0)), 0)),
            "next section"
        );
        assert_eq!(at(0), None, "page 0 is never given");
        assert_eq!(at(45), None, "past every section");
    }

    #[test]
    fn a_sections_last_chunk_may_be_short() {
        let s = sections();
        assert_eq!(s[0].chunk_bytes(0), CHUNK_BYTES);
        assert_eq!(s[0].chunk_bytes(1), 8 * POOL_PAGE_BYTES);
        assert_eq!(s[0].chunk_bytes(2), 0);
        assert_eq!(s[1].chunk_bytes(0), 4 * POOL_PAGE_BYTES);
        assert_eq!(s[1].chunk_bytes(u64::MAX), 0);
    }

    #[test]
    fn a_view_lies_in_one_chunk_or_crosses() {
        let s = sections();
        let inside = chunk_span(&s, 2, 31).unwrap();
        assert_eq!(inside.chunks, ChunkSpan::One(key(1, 0)));
        assert_eq!(inside.offset, POOL_PAGE_BYTES);
        let across = chunk_span(&s, 30, 10).unwrap();
        assert_eq!(across.chunks, ChunkSpan::Crosses(key(1, 0), key(1, 1)));
        assert_eq!(across.offset, 29 * POOL_PAGE_BYTES);
        assert_eq!(
            across.chunks.keys().collect::<Vec<_>>(),
            [key(1, 0), key(1, 1)]
        );
    }

    #[test]
    fn a_view_of_no_one_section_is_not_keyed() {
        let s = sections();
        assert_eq!(chunk_span(&s, 40, 2), None, "across two sections");
        assert_eq!(chunk_span(&s, 50, 1), None, "an unknown section");
        assert_eq!(chunk_span(&s, 1, 0), None, "no pages");
        assert_eq!(chunk_span(&[], 1, 1), None, "no sections");
    }

    #[test]
    fn arithmetic_past_u64_is_refused() {
        let high = [Section {
            first: u64::MAX - 1,
            pages: 2,
            handle: 0,
        }];
        assert_eq!(
            chunk_span(&high, u64::MAX - 1, 2),
            None,
            "the end overflows"
        );
        assert_eq!(chunk_span(&high, u64::MAX, 1), None);
        assert_eq!(chunk_span(&sections(), u64::MAX, 2), None);
    }

    fn view(page: u64, pages: u64) -> PoolView {
        PoolView {
            at: 0x1000_0000 + page * POOL_PAGE_BYTES,
            len: pages * POOL_PAGE_BYTES,
            page,
            writable: true,
            gpu_visible: true,
        }
    }

    fn pool() -> Pool {
        let mut pool = Pool::default();
        for s in sections() {
            pool.section(s);
        }
        pool
    }

    #[test]
    fn three_aliases_of_one_page_use_one_chunk() {
        let mut pool = pool();
        for _ in 0..3 {
            let mut keyed = pool.key(&view(5, 1)).unwrap();
            pool.used(&mut keyed, Use::Read);
        }
        let seen = pool.counts().seen();
        assert_eq!(seen.keyed, 3);
        assert_eq!((seen.used_chunks, seen.used_bytes), (1, CHUNK_BYTES));
        assert_eq!(seen.written_views, 0);
    }

    #[test]
    fn a_view_adds_its_chunks_once_and_a_write_once_more() {
        let mut pool = pool();
        let mut keyed = pool.key(&view(30, 10)).unwrap();
        pool.used(&mut keyed, Use::Read);
        pool.used(&mut keyed, Use::Read);
        let both = CHUNK_BYTES + 8 * POOL_PAGE_BYTES;
        assert_eq!(pool.counts().seen().used_bytes, both);
        pool.used(&mut keyed, Use::Write);
        pool.used(&mut keyed, Use::Write);
        let seen = pool.counts().seen();
        assert_eq!((seen.used_chunks, seen.used_bytes), (2, both));
        assert_eq!(seen.written_views, 1);
        assert_eq!((seen.written_chunks, seen.written_bytes), (2, both));
        assert_eq!(seen.crossing, 1);
    }

    #[test]
    fn a_view_of_an_unknown_section_is_counted_not_keyed() {
        let pool = pool();
        assert_eq!(pool.key(&view(50, 1)), None);
        let seen = pool.counts().seen();
        assert_eq!((seen.keyed, seen.no_section), (0, 1));
    }

    #[test]
    fn the_line_names_every_count() {
        let seen = PoolSeen {
            keyed: 3,
            crossing: 1,
            no_section: 2,
            used_chunks: 4,
            used_bytes: 0x80_0000,
            written_views: 5,
            written_chunks: 6,
            written_bytes: 0x20_0000,
            twin_chunks: 2,
            twin_bytes: 0x40_0000,
            fed_bytes: 0x2_0000,
            copied_bytes: 0x1_0000,
            jobs: 7,
            faults: 9,
            trimmed_bytes: 0x3_0000,
            came_back: 11,
            kept_pages: 12,
            trim_refused: 13,
            trim_unlocked: 1,
            staging_waits: 14,
            staging_wait_micros: 15_000,
            age: AgeSeen {
                chunks: 16,
                out_pages: 2,
                trimmed: 17,
                came_back: 18,
                kept: 19,
                heaped_chunks: 20,
                aliases: 21,
                untold_heaps: 25,
            },
            trim_samples: 22,
            longest_hold_micros: 23,
            longest_sample_hold_micros: 24,
            hard_faults: Some(26),
            kept: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        };
        assert_eq!(
            seen.to_string(),
            ", pool views keyed 3 (across a chunk 1, of no section 2), pool chunks GPU-used 4 \
             of 0x800000 bytes, GPU-written 6 of 0x200000 bytes by 5 views, pool twins 2 of \
             0x400000 bytes, fed 0x20000, copied 0x10000 in 7 jobs, write faults 9, kept: \
             unavailable 1, crossed 2, no section 3, GPU-written 4, spilled 5, hot 6, protect \
             refused 7, unseen reads 8, read refused 9, copy failed 10, pool trimmed from RAM \
             0x30000 bytes, came back 11 pages, kept 12 pages, trims refused 13, trim stopped 1, \
             staging waits 14 (15 ms), age trim: chunks 16, pages out 2 (0x20000 bytes), trimmed \
             17 pages, came back 18, kept 19, chunks under opened heaps 20, trim samples 22, \
             longest hold of the watch 23 us, longest sample's holds 24 us, views told to the \
             watch 21, heaps opened over views never told 25"
        );
    }

    #[test]
    fn staging_waits_are_counted_with_their_time() {
        let counts = PoolCounts::default();
        counts.staging_waited(Duration::from_millis(3));
        counts.staging_waited(Duration::from_micros(500));
        let seen = counts.seen();
        assert_eq!((seen.staging_waits, seen.staging_wait_micros), (2, 3500));
    }

    #[test]
    fn kept_counts_run_and_are_taken_once_for_the_hatches() {
        let counts = PoolCounts::default();
        counts.kept(PoolKept::Hot);
        counts.kept(PoolKept::Hot);
        counts.kept(PoolKept::Unavailable);
        let taken = counts.take_kept();
        assert_eq!(taken[PoolKept::Hot.index()], 2);
        assert_eq!(taken[PoolKept::Unavailable.index()], 1);
        assert_eq!(counts.take_kept(), [0; PoolKept::ALL.len()]);
        assert_eq!(counts.seen().kept[PoolKept::Hot.index()], 2, "running");
        counts.twin_made(0x20_0000);
        counts.twin_made(0x1_0000);
        counts.twin_gone(0x20_0000);
        assert_eq!(
            (counts.seen().twin_chunks, counts.twin_bytes()),
            (1, 0x1_0000)
        );
    }

    #[test]
    fn trim_counts_run_and_their_hatches_are_taken_once() {
        let counts = PoolCounts::default();
        counts.trimmed(3);
        counts.trimmed(2);
        counts.came_back(4, 1);
        counts.trim_refused();
        counts.trim_refused();
        counts.trim_unlocked();
        assert_eq!(counts.take_trim(), [2, 1]);
        assert_eq!(counts.take_trim(), [0, 0]);
        let age = AgeSeen {
            chunks: 1,
            out_pages: 2,
            trimmed: 3,
            came_back: 4,
            kept: 5,
            heaped_chunks: 6,
            aliases: 7,
            untold_heaps: 8,
        };
        assert_eq!(counts.seen().hard_faults, None, "never read");
        counts.sampled(AgeSeen::default());
        counts.sampled(age);
        counts.held(Duration::from_micros(40));
        counts.held(Duration::from_micros(30));
        counts.sample_held(Duration::from_micros(90));
        counts.sample_held(Duration::from_micros(70));
        counts.hard_faults(Some(0));
        let seen = counts.seen();
        assert_eq!(seen.age, age, "the last sample's");
        assert_eq!((seen.trim_samples, seen.longest_hold_micros), (2, 40));
        assert_eq!(seen.longest_sample_hold_micros, 90);
        assert_eq!(seen.hard_faults, Some(0), "read, none yet");
        counts.hard_faults(None);
        assert_eq!(counts.seen().hard_faults, None, "the last read's");
        assert_eq!(seen.trimmed_bytes, 2 * POOL_PAGE_BYTES, "the last sample's");
        assert_eq!((seen.came_back, seen.kept_pages), (4, 1));
        assert_eq!((seen.trim_refused, seen.trim_unlocked), (2, 1), "running");
    }

    #[test]
    fn a_view_covers_the_pages_its_bytes_touch_and_bits_join_into_runs() {
        assert_eq!(page_bits(0, POOL_PAGE_BYTES), 0b1);
        assert_eq!(page_bits(POOL_PAGE_BYTES, 2 * POOL_PAGE_BYTES), 0b110);
        assert_eq!(page_bits(POOL_PAGE_BYTES, 1), 0b10);
        assert_eq!(page_bits(0, CHUNK_BYTES), u32::MAX, "a whole chunk");
        assert_eq!(page_bits(0, u64::MAX), u32::MAX, "clipped");
        assert_eq!(page_runs(0), []);
        assert_eq!(page_runs(0b1011), [0..2, 3..4]);
        assert_eq!(page_runs(u32::MAX), vec![0..CHUNK_PAGES; 1]);
    }

    #[test]
    fn every_reason_sits_at_its_index() {
        for (i, why) in PoolKept::ALL.iter().enumerate() {
            assert_eq!(why.index(), i);
        }
    }
}
