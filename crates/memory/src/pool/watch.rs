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

use super::{ChunkKey, Section, CHUNK_PAGES};
use crate::touch::POOL_PAGE_BYTES;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// Jobs in a row that found a chunk dirty before it leaves the twin path
/// (`Hatch::PoolTwinHot`): a chunk the CPU writes every frame costs a
/// fault and a copy per page per frame, more than its RAM.
pub const HOT_JOBS: u8 = 8;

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
    /// Jobs in a row that found any page dirty.
    hot: u8,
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
    /// The chunk has been dirty for [`HOT_JOBS`] jobs in a row.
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

    /// The host mapped `alias` at `at`. Its pages the twin holds are
    /// dirty: the new view is writable, unwatched until the next clean.
    pub fn add_alias(&mut self, at: u64, alias: Alias) {
        self.remove_alias(at);
        for key in self.alias_chunks(&alias) {
            self.by_chunk.entry(key).or_default().push(at);
            let bits = self.alias_bits(&alias, key);
            if let Some(pages) = self.chunks.get_mut(&key) {
                pages.dirty |= pages.fed & bits;
            }
        }
        self.aliases.insert(at, alias);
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
        let mut restore = Vec::new();
        for key in self.alias_chunks(&alias) {
            if let Some(ats) = self.by_chunk.get_mut(&key) {
                ats.retain(|&a| a != at);
                if ats.is_empty() {
                    self.by_chunk.remove(&key);
                }
            }
            if let Some(pages) = self.chunks.get(&key) {
                restore.extend(self.alias_spans(at, &alias, key, pages.fed));
            }
        }
        restore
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

    /// Chunk `key` has a twin now, holding nothing yet.
    pub fn twin(&mut self, key: ChunkKey) {
        self.chunks.entry(key).or_default();
    }

    /// The pages of `bits` the twin of chunk `key` does not hold; none for
    /// a chunk with no twin.
    pub fn unfed(&self, key: ChunkKey, bits: u32) -> u32 {
        self.chunks.get(&key).map_or(0, |pages| bits & !pages.fed)
    }

    /// The twin of chunk `key` takes the pages `bits` it does not hold:
    /// the pages it takes, and the spans to make read-only before they are
    /// copied, so a write meanwhile faults and is copied again. A pinned
    /// page is taken, left writable and dirty.
    pub fn feed(&mut self, key: ChunkKey, bits: u32) -> (u32, Vec<Range<u64>>) {
        let pinned = self.pinned(key);
        let Some(pages) = self.chunks.get_mut(&key) else {
            return (0, Vec::new());
        };
        let taken = bits & !pages.fed;
        pages.fed |= taken;
        // An unfed page is never dirty: only a pinned one becomes so.
        pages.dirty |= taken & pinned;
        (taken, self.spans(key, taken & !pinned))
    }

    /// A job's take of chunk `key`: its dirty pages under no pin, made
    /// clean, and the spans to make read-only before they are copied. The
    /// chunk is hot after [`HOT_JOBS`] dirty jobs in a row.
    pub fn clean(&mut self, key: ChunkKey) -> Cleaned {
        // Most chunks are clean at most jobs: no alias is walked for them.
        let dirty = self.chunks.get(&key).map_or(0, |pages| pages.dirty);
        let pinned = if dirty != 0 { self.pinned(key) } else { 0 };
        let Some(pages) = self.chunks.get_mut(&key) else {
            return Cleaned::default();
        };
        let taken = pages.dirty & !pinned;
        pages.dirty &= !taken;
        pages.hot = if taken != 0 {
            pages.hot.saturating_add(1)
        } else {
            0
        };
        let hot = pages.hot >= HOT_JOBS;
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

    /// The host wrote pool page `page` with no view: dirty if fed.
    pub fn written(&mut self, page: u64) {
        if let Some((key, bit)) = self.chunk_of(page) {
            if let Some(pages) = self.chunks.get_mut(&key) {
                pages.dirty |= pages.fed & bit;
            }
        }
    }

    /// A kernel call is about to write `span`: it stays writable until the
    /// pins are next set without it. Its fed pages are dirty; the spans to
    /// restore, each inside one writable alias.
    pub fn pin(&mut self, span: Range<u64>) -> Vec<Range<u64>> {
        let mut restore = Vec::new();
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
                    restore.push(start..(start + POOL_PAGE_BYTES).min(at + alias.len));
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
    pub fn leave(&mut self, key: ChunkKey) -> Vec<Range<u64>> {
        match self.chunks.remove(&key) {
            Some(pages) => self.spans(key, pages.fed),
            None => Vec::new(),
        }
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
        assert_eq!(w.feed(KEY, 0b11), (0, vec![]), "no twin yet");
        w.twin(KEY);
        assert_eq!(w.unfed(KEY, 0b11), 0b11);
        let (taken, protect) = w.feed(KEY, 0b01);
        assert_eq!(taken, 0b01);
        assert_eq!(
            protect,
            [0x100_0000..0x100_0000 + PAGE, 0x200_0000..0x200_0000 + PAGE]
        );
        assert_eq!(w.unfed(KEY, 0b11), 0b10);
        assert_eq!(w.feed(KEY, 0b01), (0, vec![]), "fed once");
    }

    #[test]
    fn a_fault_in_a_writable_alias_of_a_fed_page_marks_it_and_answers_its_span() {
        let mut w = watch();
        w.twin(KEY);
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
        w.twin(KEY);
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
        w.twin(KEY);
        w.feed(KEY, 0b11);
        assert_eq!(w.fault(0x300_0000), Fault::NotOurs, "read-only");
        assert_eq!(w.fault(0x100_0000 + 2 * PAGE), Fault::NotOurs, "past it");
        assert_eq!(w.fault(0x10), Fault::NotOurs, "before every alias");
        assert_eq!(w.faults(), 0);
    }

    #[test]
    fn a_new_alias_of_a_fed_page_marks_it_dirty() {
        let mut w = watch();
        w.twin(KEY);
        w.feed(KEY, 0b11);
        w.add_alias(
            0x400_0000,
            Alias {
                len: PAGE,
                page: 2,
                writable: true,
            },
        );
        let cleaned = w.clean(KEY);
        assert_eq!(cleaned.pages, 0b10);
        assert!(cleaned.protect.contains(&(0x400_0000..0x400_0000 + PAGE)));
    }

    #[test]
    fn a_removed_alias_is_restored_and_never_protected_again() {
        let mut w = watch();
        w.twin(KEY);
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
        w.twin(KEY);
        w.feed(KEY, 0b01);
        let restore = w.pin(0x100_0000 + 8..0x100_0000 + PAGE + 8);
        assert_eq!(restore, [0x100_0000..0x100_0000 + PAGE], "fed page only");
        assert_eq!(w.clean(KEY).pages, 0, "pinned");
        // A feed of a pinned page leaves it writable and dirty.
        let (taken, protect) = w.feed(KEY, 0b10);
        assert_eq!((taken, protect), (0b10, vec![]));
        w.set_pins(Vec::new());
        assert_eq!(w.clean(KEY).pages, 0b11);
    }

    #[test]
    fn a_pin_added_after_the_pins_are_set_survives_them() {
        let mut w = watch();
        w.twin(KEY);
        w.feed(KEY, 0b01);
        w.set_pins(vec![0x200_0000..0x200_0000 + 8]);
        w.pin(0x100_0000..0x100_0000 + 8);
        assert_eq!(w.clean(KEY).pages, 0, "both pins hold the page");
    }

    #[test]
    fn hot_rises_only_on_dirty_jobs_in_a_row() {
        let mut w = watch();
        w.twin(KEY);
        w.feed(KEY, 0b01);
        for _ in 1..HOT_JOBS {
            w.written(1);
            assert!(!w.clean(KEY).hot);
        }
        assert!(!w.clean(KEY).hot, "a clean job resets it");
        for _ in 1..HOT_JOBS {
            w.written(1);
            assert!(!w.clean(KEY).hot);
        }
        w.written(1);
        assert!(w.clean(KEY).hot);
    }

    #[test]
    fn leave_lists_every_writable_alias_to_restore_and_forgets_the_chunk() {
        let mut w = watch();
        w.twin(KEY);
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
        w.twin(KEY);
        w.written(2);
        assert_eq!(w.clean(KEY).pages, 0, "unfed: nothing to copy");
        w.feed(KEY, 0b10);
        w.written(2);
        assert_eq!(w.clean(KEY).pages, 0b10);
    }
}
