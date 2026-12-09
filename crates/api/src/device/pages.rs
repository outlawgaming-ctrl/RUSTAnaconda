//! The queue's page mappings, queue slot 31 (docs/shader-draw-form.md
//! §12.4 step 60): the title maps title GPU ranges to pages of a range
//! the device registered (device slot 74).
//!
//! What logged calls show, as `method` logs the words: word 0 (low
//! dword) is the batch count, word 1 points at the batches, word 2 is the
//! registered range's address and word 3 (low dword) its page count;
//! word 4 (low dword) was 0 in every call, meaning not known. A batch is
//! 24 bytes: a 64 KiB aligned title GPU address, a range count (the
//! dword after it padding) and a pointer to that many 12-byte range
//! records. What a record's three dwords mean is not known, so nothing is
//! mapped: every call is read, checked, logged and refused by a named
//! reason, its answer still `unserved`'s. Each call counts
//! `Hatch::PageMappingNotServed`. Step 60b maps once a run's lines show
//! the record's layout.

use super::list;
use super::trace;
use crate::physical::{self, PoolRefusal, PAGE};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::list::{u32_at, u64_at};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, PoisonError};

/// The queue's page-mapping method.
pub(super) const QUEUE_PAGE_MAPPINGS: usize = 31;

/// A batch: title GPU address, range count (and a padding dword), and
/// the pointer to its range records.
const BATCH_BYTES: usize = 24;
const BATCH_ADDRESS_AT: usize = 0;
const BATCH_RANGE_COUNT_AT: usize = 8;
const BATCH_RANGES_AT: usize = 16;

/// A range record: three dwords whose roles are not known yet.
const RANGE_BYTES: usize = 12;
const RANGE_WORDS: usize = RANGE_BYTES / 4;

/// The most batches a call, and ranges a batch, that are read. The
/// title's list of commands has no bound of its own, so the batch cap
/// only stops a misread call: a call copies at most 65,536 * 24 bytes of
/// batches. The record cap is well above any count a logged batch passed.
const BATCHES_MAX: u32 = 1 << 16;
const RANGES_MAX: u32 = 256;

/// A record's kind: map pool pages at the batch's cursor, or unmap pages
/// there (its pool page word then unused).
const KIND_MAP: u32 = 1;
const KIND_UNMAP: u32 = 2;

/// The most pages one batch maps or unmaps: well above what one command
/// of the title covers, so only a misread batch meets it, and the per-page
/// pool lookups of a batch stay bounded.
const BATCH_PAGES_MAX: u64 = 1 << 12;

/// The calls whose batches and ranges are printed, and how many of each a
/// call and a batch: the rest are counted only.
const CALLS_LOGGED: u64 = 16;
const BATCHES_LOGGED: usize = 8;
const RANGES_LOGGED: usize = 16;

/// The words a queue method is passed after `this`.
type Words = [usize; trace::ARGS];

/// A call's arguments; the u32 ones are their words' low dwords (a high
/// half was leftover stack in a logged call).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Call {
    batches: u32,
    at: u64,
    pool: u64,
    pool_pages: u32,
    fifth: u32,
}

impl Call {
    fn from_words(words: Words) -> Call {
        Call {
            batches: words[0] as u32,
            at: words[1] as u64,
            pool: words[2] as u64,
            pool_pages: words[3] as u32,
            fifth: words[4] as u32,
        }
    }
}

/// One batch: a title GPU address and its range records, or why they
/// were not read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Batch {
    address: u64,
    count: u32,
    at: u64,
    ranges: Vec<[u32; RANGE_WORDS]>,
    refused: Option<Refusal>,
}

impl Batch {
    /// The batch in `bytes` (one [`BATCH_BYTES`] record), its ranges not
    /// read yet.
    fn from_bytes(bytes: &[u8]) -> Batch {
        Batch {
            address: u64_at(bytes, BATCH_ADDRESS_AT),
            count: u32_at(bytes, BATCH_RANGE_COUNT_AT),
            at: u64_at(bytes, BATCH_RANGES_AT),
            ranges: Vec::new(),
            refused: None,
        }
    }
}

/// Why a call was not served: the first check it failed, or, for a call
/// that passed them all, that the record layout is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Refusal {
    NoBatches,
    TooManyBatches,
    BatchesUnreadable,
    AddressUnaligned,
    NoRanges,
    TooManyRanges,
    RangesUnreadable,
    PoolNotRegistered,
    FifthWordNotZero,
    RangeLayoutNotKnown,
    KindNotKnown(u32),
    NoPages,
    TooManyPages,
    NotInOneRange,
    Pool(PoolRefusal),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Refusal::NoBatches => "no batches",
            Refusal::TooManyBatches => "more batches than are read",
            Refusal::BatchesUnreadable => "the batches are not readable",
            Refusal::AddressUnaligned => "a batch's address is not 64 KiB aligned",
            Refusal::NoRanges => "a batch has no ranges",
            Refusal::TooManyRanges => "a batch has more ranges than are read",
            Refusal::RangesUnreadable => "a batch's ranges are not readable",
            Refusal::PoolNotRegistered => "the pool is not a registered range",
            Refusal::FifthWordNotZero => "the fifth word is not 0",
            Refusal::RangeLayoutNotKnown => "the range layout is not known",
            Refusal::KindNotKnown(kind) => {
                return write!(
                    f,
                    "a record's kind {kind:#x} is not {KIND_MAP} or {KIND_UNMAP}"
                )
            }
            Refusal::NoPages => "a record has no pages",
            Refusal::TooManyPages => "a batch has more pages than are served",
            Refusal::NotInOneRange => "a batch's span is not inside one physical-page range",
            Refusal::Pool(why) => return why.fmt(f),
        })
    }
}

/// The call's batches when they are readable and within the bound, each
/// with its records or why they were not read: a refused batch is kept,
/// so its line shows what the title passed.
fn read(call: &Call) -> Result<Vec<Batch>, Refusal> {
    if call.batches == 0 {
        return Err(Refusal::NoBatches);
    }
    if call.batches > BATCHES_MAX {
        return Err(Refusal::TooManyBatches);
    }
    let bytes = list::counted(call.batches, BATCHES_MAX, BATCH_BYTES, call.at)
        .ok_or(Refusal::BatchesUnreadable)?;
    let batches = bytes.chunks_exact(BATCH_BYTES).map(Batch::from_bytes);
    let read = |mut batch: Batch| {
        match ranges(&batch) {
            Ok(ranges) => batch.ranges = ranges,
            Err(refusal) => batch.refused = Some(refusal),
        }
        batch
    };
    Ok(batches.map(read).collect())
}

/// The range records of `batch`.
fn ranges(batch: &Batch) -> Result<Vec<[u32; RANGE_WORDS]>, Refusal> {
    if batch.address % PAGE != 0 {
        return Err(Refusal::AddressUnaligned);
    }
    if batch.count == 0 {
        return Err(Refusal::NoRanges);
    }
    if batch.count > RANGES_MAX {
        return Err(Refusal::TooManyRanges);
    }
    let bytes = list::counted(batch.count, RANGES_MAX, RANGE_BYTES, batch.at)
        .ok_or(Refusal::RangesUnreadable)?;
    let words = |r: &[u8]| [u32_at(r, 0), u32_at(r, 4), u32_at(r, 8)];
    Ok(bytes.chunks_exact(RANGE_BYTES).map(words).collect())
}

/// The call's batches as read (none when they could not be) and why it
/// is refused: the first batch's refusal, if any; `registered` says
/// whether its pool is a registered range.
fn check(call: &Call, registered: bool) -> (Vec<Batch>, Refusal) {
    let batches = match read(call) {
        Ok(batches) => batches,
        Err(refusal) => return (Vec::new(), refusal),
    };
    let refusal = if let Some(refusal) = batches.iter().find_map(|b| b.refused) {
        refusal
    } else if !registered {
        Refusal::PoolNotRegistered
    } else if call.fifth != 0 {
        Refusal::FifthWordNotZero
    } else {
        Refusal::RangeLayoutNotKnown
    };
    (batches, refusal)
}

/// The calls so far: batches and ranges read, and each refusal.
#[derive(Debug, Default)]
struct Totals {
    calls: u64,
    batches: u64,
    ranges: u64,
    refused: BTreeMap<Refusal, u64>,
}

impl Totals {
    /// Adds a call; its number, from 1.
    fn add(&mut self, batches: &[Batch], refusal: Refusal) -> u64 {
        self.calls += 1;
        self.batches += batches.len() as u64;
        self.ranges += batches.iter().map(|b| b.ranges.len() as u64).sum::<u64>();
        *self.refused.entry(refusal).or_default() += 1;
        self.calls
    }
}

impl fmt::Display for Totals {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "calls {}, batches {}, ranges {}, refused {{",
            self.calls, self.batches, self.ranges
        )?;
        for (n, (refusal, count)) in self.refused.iter().enumerate() {
            let comma = if n == 0 { "" } else { ", " };
            write!(f, "{comma}{refusal}: {count}")?;
        }
        f.write_str("}")
    }
}

/// The calls so far.
// shortcut: one tally for the process, as `physical`'s table; move it
// into the run's context when a second run in one process needs its own.
static TOTALS: Mutex<Totals> = Mutex::new(Totals {
    calls: 0,
    batches: 0,
    ranges: 0,
    refused: BTreeMap::new(),
});

/// The lines that print call `number` of frame `frame`: the call, its
/// first [`BATCHES_LOGGED`] batches and each one's first
/// [`RANGES_LOGGED`] ranges, with what lies at each batch's address and
/// what each record's words name as page numbers and as pages of the
/// pool.
fn lines(
    frame: u64,
    number: u64,
    call: &Call,
    registered: bool,
    batches: &[Batch],
    refusal: Refusal,
) -> Vec<String> {
    let kept = if registered {
        "registered"
    } else {
        "not registered"
    };
    let mut out = vec![format!(
        "frame {frame}: queue page mappings, call {number}: {} batches at {:#x}, pool {:#x}+{:#x} pages ({kept}), fifth word {:#x}: refused: {refusal}",
        call.batches, call.at, call.pool, call.pool_pages, call.fifth
    )];
    for (i, batch) in batches.iter().enumerate().take(BATCHES_LOGGED) {
        let refused = batch
            .refused
            .map_or(String::new(), |r| format!(": refused: {r}"));
        out.push(format!(
            "  batch {i}: {:#x}: {}, {} ranges at {:#x}{refused}",
            batch.address,
            physical::place(batch.address),
            batch.count,
            batch.at
        ));
        for (j, words) in batch.ranges.iter().enumerate().take(RANGES_LOGGED) {
            out.push(range_line(j, words, call));
        }
        if let Some(more) = batch.ranges.len().checked_sub(RANGES_LOGGED + 1) {
            out.push(format!("    {} more ranges", more + 1));
        }
    }
    if let Some(more) = batches.len().checked_sub(BATCHES_LOGGED + 1) {
        out.push(format!("  {} more batches", more + 1));
    }
    out
}

/// Range record `j`: its words, whether each is the title's number of an
/// allocated page, and what each names as a page index of the pool.
fn range_line(j: usize, words: &[u32; RANGE_WORDS], call: &Call) -> String {
    let named = words.map(|w| {
        if physical::page_named(w.into()) {
            "y"
        } else {
            "n"
        }
    });
    let pages = u64::from(call.pool_pages);
    let pool = words.map(|w| physical::pool_page(call.pool, pages, w.into()).to_string());
    format!(
        "    range {j}: [{:#x} {:#x} {:#x}]; as a page number: [{}]; as a pool page: [{}]",
        words[0],
        words[1],
        words[2],
        named.join(" "),
        pool.join(", ")
    )
}

/// Takes a call of the queue's page mappings: reads and checks it, counts
/// it in `hatches` and the totals, and prints the first calls and the
/// totals at calls 1, 2, 4, 8, ... in one print, so calls on other threads
/// do not interleave with its lines. The call is not served: why.
pub(super) fn take(hatches: &HatchTally, words: Words) -> Refusal {
    hatches.add(Hatch::PageMappingNotServed);
    let call = Call::from_words(words);
    let registered = physical::registered(call.pool, call.pool_pages.into());
    let (batches, refusal) = check(&call, registered);
    let (number, totals) = {
        let mut totals = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let number = totals.add(&batches, refusal);
        (number, number.is_power_of_two().then(|| totals.to_string()))
    };
    let mut out = Vec::new();
    if number <= CALLS_LOGGED {
        out = lines(trace::frame(), number, &call, registered, &batches, refusal);
    }
    if let Some(totals) = totals {
        out.push(format!("queue page mappings so far: {totals}"));
    }
    if !out.is_empty() {
        eprintln!("[graphics] {}", out.join("\n[graphics] "));
    }
    refusal
}

/// What a range record asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Map,
    Unmap,
}

/// A range record, `[kind, first pool page, page count]`: map `count`
/// pages of the registered pool from page index `first`, or unmap `count`
/// pages, at the batch's cursor, which then moves on `count` pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    kind: Kind,
    first: u32,
    count: u32,
}

impl Record {
    /// The record the words make, or why they make none.
    fn from_words([kind, first, count]: [u32; RANGE_WORDS]) -> Result<Record, Refusal> {
        let kind = match kind {
            KIND_MAP => Kind::Map,
            KIND_UNMAP => Kind::Unmap,
            other => return Err(Refusal::KindNotKnown(other)),
        };
        if count == 0 {
            return Err(Refusal::NoPages);
        }
        Ok(Record { kind, first, count })
    }
}

/// A run of pages to map (consecutive pages `page..` of one section, at
/// `at`) or to unmap (from `at`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    Map { at: u64, page: u64, pages: u64 },
    Unmap { at: u64, pages: u64 },
}

/// A batch's runs, its records in order from `address`, or why the batch
/// is refused, checked whole before anything is mapped: each record's
/// kind and count, its pages against [`BATCH_PAGES_MAX`], the span
/// inside one physical-page range (`in_range(at, pages)`), and each map's
/// pool pages one run (`pool_run(first, count)` gives its first page).
fn batch_runs(
    address: u64,
    words: &[[u32; RANGE_WORDS]],
    pool_run: impl Fn(u64, u64) -> Result<u64, PoolRefusal>,
    in_range: impl Fn(u64, u64) -> bool,
) -> Result<Vec<Run>, Refusal> {
    let records = words
        .iter()
        .map(|&w| Record::from_words(w))
        .collect::<Result<Vec<_>, _>>()?;
    let pages: u64 = records.iter().map(|r| u64::from(r.count)).sum();
    if pages > BATCH_PAGES_MAX {
        return Err(Refusal::TooManyPages);
    }
    if !in_range(address, pages) {
        return Err(Refusal::NotInOneRange);
    }
    let mut at = address;
    let mut runs = Vec::with_capacity(records.len());
    for record in records {
        let pages = u64::from(record.count);
        runs.push(match record.kind {
            Kind::Map => {
                let page = pool_run(record.first.into(), pages).map_err(Refusal::Pool)?;
                Run::Map { at, page, pages }
            }
            Kind::Unmap => Run::Unmap { at, pages },
        });
        // Inside the range `in_range` checked: no overflow.
        at += pages * PAGE;
    }
    Ok(runs)
}

/// `runs` with each joined to the run before it when it follows on: a map
/// in address and in pages, an unmap in address; and the maps that follow
/// on in address only, each a split of one title GPU range into views.
fn merged(runs: impl IntoIterator<Item = Run>) -> (Vec<Run>, u64) {
    let mut out: Vec<Run> = Vec::new();
    let mut splits = 0;
    for run in runs {
        match (out.last_mut(), run) {
            (
                Some(Run::Map { at, page, pages }),
                Run::Map {
                    at: next,
                    page: next_page,
                    pages: more,
                },
            ) if *at + *pages * PAGE == next => {
                if *page + *pages == next_page {
                    *pages += more;
                } else {
                    splits += 1;
                    out.push(run);
                }
            }
            (
                Some(Run::Unmap { at, pages }),
                Run::Unmap {
                    at: next,
                    pages: more,
                },
            ) if *at + *pages * PAGE == next => {
                *pages += more;
            }
            _ => out.push(run),
        }
    }
    (out, splits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch's 24 bytes: `address`, `count`, a padding dword, `at`.
    fn batch(address: u64, count: u32, padding: u32, at: u64) -> [u8; BATCH_BYTES] {
        let mut b = [0u8; BATCH_BYTES];
        b[BATCH_ADDRESS_AT..8].copy_from_slice(&address.to_le_bytes());
        b[BATCH_RANGE_COUNT_AT..12].copy_from_slice(&count.to_le_bytes());
        b[12..BATCH_RANGES_AT].copy_from_slice(&padding.to_le_bytes());
        b[BATCH_RANGES_AT..].copy_from_slice(&at.to_le_bytes());
        b
    }

    /// `n` range records, record `i` holding `[i, i + 1, i + 2]`.
    fn records(n: u32) -> Vec<u8> {
        (0..n)
            .flat_map(|i| [i, i + 1, i + 2])
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    fn call(batches: u32, at: u64) -> Call {
        Call {
            batches,
            at,
            pool: 0x40_0000_0000,
            pool_pages: 4,
            fifth: 0,
        }
    }

    // Synthetic, 64 KiB aligned title GPU addresses.
    const GPU: u64 = 0x80_0000_0000;

    #[test]
    fn a_call_s_u32_arguments_are_their_words_low_dwords() {
        let words = [
            0xdead_0000_0002,
            0x1000,
            0x40_0000_0000,
            0xbeef_0000_0004,
            0xffff_0000_0000,
            7,
            8,
            9,
        ];
        assert_eq!(
            Call::from_words(words),
            Call {
                batches: 2,
                at: 0x1000,
                pool: 0x40_0000_0000,
                pool_pages: 4,
                fifth: 0,
            }
        );
    }

    #[test]
    fn batches_and_their_records_are_read_the_padding_ignored() {
        let one = records(1);
        let three = records(3);
        let mut bytes = Vec::new();
        bytes.extend(batch(GPU, 1, 0xcccc_cccc, one.as_ptr() as u64));
        bytes.extend(batch(GPU + PAGE, 3, 0, three.as_ptr() as u64));
        let (batches, refusal) = check(&call(2, bytes.as_ptr() as u64), true);
        assert_eq!(refusal, Refusal::RangeLayoutNotKnown);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].address, GPU);
        assert_eq!(batches[0].ranges, [[0, 1, 2]]);
        assert_eq!(batches[1].count, 3);
        assert_eq!(batches[1].ranges, [[0, 1, 2], [1, 2, 3], [2, 3, 4]]);
        // The first only.
        let (batches, _) = check(&call(1, bytes.as_ptr() as u64), true);
        assert_eq!(batches.len(), 1);
    }

    #[test]
    fn each_refusal_is_reached() {
        let one = records(1);
        let good = batch(GPU, 1, 0, one.as_ptr() as u64);
        let at = |b: &[u8; BATCH_BYTES]| b.as_ptr() as u64;
        let refused = |c: Call, registered: bool| check(&c, registered).1;
        assert_eq!(refused(call(0, at(&good)), true), Refusal::NoBatches);
        assert_eq!(
            refused(call(BATCHES_MAX + 1, at(&good)), true),
            Refusal::TooManyBatches
        );
        assert_eq!(refused(call(1, 0), true), Refusal::BatchesUnreadable);
        let unaligned = batch(GPU + 0x1000, 1, 0, one.as_ptr() as u64);
        assert_eq!(
            refused(call(1, at(&unaligned)), true),
            Refusal::AddressUnaligned
        );
        let empty = batch(GPU, 0, 0, one.as_ptr() as u64);
        assert_eq!(refused(call(1, at(&empty)), true), Refusal::NoRanges);
        let many = batch(GPU, RANGES_MAX + 1, 0, one.as_ptr() as u64);
        assert_eq!(refused(call(1, at(&many)), true), Refusal::TooManyRanges);
        let lost = batch(GPU, 1, 0, 0);
        assert_eq!(refused(call(1, at(&lost)), true), Refusal::RangesUnreadable);
        assert_eq!(
            refused(call(1, at(&good)), false),
            Refusal::PoolNotRegistered
        );
        let fifth = Call {
            fifth: 1,
            ..call(1, at(&good))
        };
        assert_eq!(refused(fifth, true), Refusal::FifthWordNotZero);
        assert_eq!(
            refused(call(1, at(&good)), true),
            Refusal::RangeLayoutNotKnown
        );
        // A refused call read keeps no batches.
        assert!(check(&call(1, 0), true).0.is_empty());
    }

    #[test]
    fn a_refused_batch_is_kept_with_its_reason_and_the_first_names_the_call() {
        let one = records(1);
        let mut bytes = Vec::new();
        bytes.extend(batch(GPU, 1, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU + 0x1000, 1, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU + PAGE, 0, 0, one.as_ptr() as u64));
        let c = call(3, bytes.as_ptr() as u64);
        let (batches, refusal) = check(&c, false);
        assert_eq!(refusal, Refusal::AddressUnaligned);
        let refused: Vec<_> = batches.iter().map(|b| b.refused).collect();
        let reasons = [Refusal::AddressUnaligned, Refusal::NoRanges];
        assert_eq!(refused, [None, Some(reasons[0]), Some(reasons[1])]);
        assert_eq!(batches[0].ranges, [[0, 1, 2]]);
        assert!(batches[1].ranges.is_empty());
        let out = lines(1, 1, &c, false, &batches, refusal);
        assert!(!out[1].contains("refused"), "{}", out[1]);
        let unaligned = format!(
            "  batch 1: {:#x}: no physical-page range, 1 ranges at {:#x}: refused: {}",
            GPU + 0x1000,
            one.as_ptr() as u64,
            reasons[0]
        );
        assert_eq!(out[3], unaligned);
        assert!(
            out[4].ends_with(": refused: a batch has no ranges"),
            "{}",
            out[4]
        );
        let mut totals = Totals::default();
        totals.add(&batches, refusal);
        assert!(totals
            .to_string()
            .starts_with("calls 1, batches 3, ranges 1,"));
    }

    #[test]
    fn the_bounds_are_inclusive() {
        let all = records(RANGES_MAX);
        let full = batch(GPU, RANGES_MAX, 0, all.as_ptr() as u64);
        let (batches, refusal) = check(&call(1, full.as_ptr() as u64), true);
        assert_eq!(refusal, Refusal::RangeLayoutNotKnown);
        assert_eq!(batches[0].ranges.len(), RANGES_MAX as usize);
        let one = records(1);
        let bytes: Vec<u8> = (0..BATCHES_MAX)
            .flat_map(|_| batch(GPU, 1, 0, one.as_ptr() as u64))
            .collect();
        let (batches, _) = check(&call(BATCHES_MAX, bytes.as_ptr() as u64), true);
        assert_eq!(batches.len(), BATCHES_MAX as usize);
    }

    #[test]
    fn only_the_first_batches_and_ranges_are_printed() {
        let many = records(RANGES_LOGGED as u32 + 2);
        let bytes: Vec<u8> = (0..BATCHES_LOGGED as u64 + 3)
            .flat_map(|i| {
                batch(
                    GPU + i * PAGE,
                    many.len() as u32 / 12,
                    0,
                    many.as_ptr() as u64,
                )
            })
            .collect();
        let c = call(BATCHES_LOGGED as u32 + 3, bytes.as_ptr() as u64);
        let (batches, refusal) = check(&c, false);
        assert_eq!(batches.len(), BATCHES_LOGGED + 3, "all read and counted");
        let out = lines(5, 1, &c, false, &batches, refusal);
        let count = |prefix: &str| out.iter().filter(|l| l.starts_with(prefix)).count();
        assert_eq!(count("  batch "), BATCHES_LOGGED);
        assert_eq!(count("    range "), BATCHES_LOGGED * RANGES_LOGGED);
        assert_eq!(count("    2 more ranges"), BATCHES_LOGGED);
        assert_eq!(out.last().unwrap(), "  3 more batches");
        assert!(
            out[0].starts_with(&format!(
                "frame 5: queue page mappings, call 1: 11 batches at {:#x}, pool 0x4000000000+0x4 pages (not registered), fifth word 0x0: refused: the pool is not a registered range",
                c.at
            )),
            "{}",
            out[0]
        );
        assert_eq!(
            out[1],
            format!(
                "  batch 0: {GPU:#x}: no physical-page range, 18 ranges at {:#x}",
                many.as_ptr() as u64
            )
        );
        // Record 1's words, 1 to 3: no section names them, and each is
        // inside the 4-page pool, which no range holds.
        assert_eq!(
            out[3],
            "    range 1: [0x1 0x2 0x3]; as a page number: [n n n]; as a pool page: [not mapped, not mapped, not mapped]"
        );
    }

    #[test]
    fn a_word_past_the_pool_says_so() {
        let c = call(1, 0);
        let line = range_line(0, &[3, 4, u32::MAX], &c);
        assert!(
            line.ends_with("[not mapped, past the pool, past the pool]"),
            "{line}"
        );
    }

    #[test]
    fn totals_count_each_call_batch_range_and_reason() {
        let mut totals = Totals::default();
        let b = Batch {
            address: GPU,
            count: 2,
            at: 0,
            ranges: vec![[0; 3]; 2],
            refused: None,
        };
        assert_eq!(totals.add(&[b.clone(), b], Refusal::RangeLayoutNotKnown), 1);
        assert_eq!(totals.add(&[], Refusal::NoBatches), 2);
        assert_eq!(totals.add(&[], Refusal::NoBatches), 3);
        assert_eq!(
            totals.to_string(),
            "calls 3, batches 2, ranges 4, refused {no batches: 2, the range layout is not known: 1}"
        );
    }

    #[test]
    fn each_call_counts_the_hatch_once() {
        let hatches = HatchTally::new();
        let one = records(1);
        let good = batch(GPU, 1, 0, one.as_ptr() as u64);
        let words = [1, good.as_ptr() as usize, 0x40_0000_0000, 4, 0, 0, 0, 0];
        assert_eq!(take(&hatches, words), Refusal::PoolNotRegistered);
        assert_eq!(take(&hatches, [0; trace::ARGS]), Refusal::NoBatches);
        assert_eq!(hatches.get(Hatch::PageMappingNotServed), 2);
        assert_eq!(
            hatches.get(Hatch::GraphicsNotServed),
            0,
            "unserved counts it"
        );
    }

    #[test]
    fn a_call_on_a_registered_pool_ends_in_the_unknown_layout() {
        // A pool no other test registers.
        const POOL: u64 = 0x42_0000_0000;
        physical::register(POOL, 4).unwrap();
        let hatches = HatchTally::new();
        let one = records(1);
        let good = batch(GPU, 1, 0, one.as_ptr() as u64);
        let words = [1, good.as_ptr() as usize, POOL as usize, 4, 0, 0, 0, 0];
        assert_eq!(take(&hatches, words), Refusal::RangeLayoutNotKnown);
    }

    /// A record's words.
    fn rec(kind: u32, first: u32, count: u32) -> [u32; RANGE_WORDS] {
        [kind, first, count]
    }

    /// Pool page `i` is page `0x100 + i`, for a pool of `POOL_PAGES`.
    const POOL_PAGES: u64 = 8;
    fn pool_run(first: u64, count: u64) -> Result<u64, PoolRefusal> {
        match first.checked_add(count) {
            Some(end) if end <= POOL_PAGES => Ok(0x100 + first),
            _ => Err(PoolRefusal::PastThePool),
        }
    }
    fn anywhere(_: u64, _: u64) -> bool {
        true
    }
    fn runs_of(address: u64, words: &[[u32; RANGE_WORDS]]) -> Result<Vec<Run>, Refusal> {
        batch_runs(address, words, pool_run, anywhere)
    }

    #[test]
    fn a_record_maps_pool_pages_at_the_cursor_or_unmaps_there() {
        assert_eq!(
            runs_of(GPU, &[rec(1, 3, 1)]),
            Ok(vec![Run::Map {
                at: GPU,
                page: 0x103,
                pages: 1
            }])
        );
        // Mixed kinds move the cursor by each record's count.
        let mixed = [rec(2, 0, 3), rec(1, 5, 1), rec(1, 0, 2)];
        assert_eq!(
            runs_of(GPU, &mixed),
            Ok(vec![
                Run::Unmap { at: GPU, pages: 3 },
                Run::Map {
                    at: GPU + 3 * PAGE,
                    page: 0x105,
                    pages: 1
                },
                Run::Map {
                    at: GPU + 4 * PAGE,
                    page: 0x100,
                    pages: 2
                },
            ])
        );
    }

    #[test]
    fn a_batch_is_refused_whole_by_its_first_bad_record() {
        let refused = |words: &[[u32; RANGE_WORDS]]| runs_of(GPU, words).unwrap_err();
        assert_eq!(
            refused(&[rec(1, 0, 1), rec(0, 0, 1)]),
            Refusal::KindNotKnown(0)
        );
        assert_eq!(refused(&[rec(3, 0, 1)]), Refusal::KindNotKnown(3));
        assert_eq!(refused(&[rec(2, 0, 0)]), Refusal::NoPages);
        assert_eq!(
            refused(&[rec(1, 7, 1), rec(1, 7, 2)]),
            Refusal::Pool(PoolRefusal::PastThePool),
            "the pool's last page, then past it"
        );
        assert_eq!(
            refused(&[rec(0, 0, 1)]).to_string(),
            "a record's kind 0x0 is not 1 or 2",
            "printed by value"
        );
        // The page cap, at and past it.
        let max = BATCH_PAGES_MAX as u32;
        assert!(runs_of(GPU, &[rec(2, 0, max)]).is_ok());
        assert_eq!(
            refused(&[rec(2, 0, max), rec(2, 0, 1)]),
            Refusal::TooManyPages
        );
        // The span outside a range.
        let nowhere = batch_runs(GPU, &[rec(2, 0, 1)], pool_run, |_, _| false);
        assert_eq!(nowhere, Err(Refusal::NotInOneRange));
    }

    #[test]
    fn adjacent_runs_merge_and_a_pool_gap_splits() {
        let map = |at, page, pages| Run::Map { at, page, pages };
        // A batch of consecutive records, then a batch that follows on.
        let one = runs_of(GPU, &[rec(1, 0, 1), rec(1, 1, 1), rec(1, 2, 1)]).unwrap();
        let two = runs_of(GPU + 3 * PAGE, &[rec(1, 3, 1)]).unwrap();
        assert_eq!(
            merged(one.into_iter().chain(two)),
            (vec![map(GPU, 0x100, 4)], 0)
        );
        // Following on in address, not in pool pages: two views, one split.
        let gap = runs_of(GPU, &[rec(1, 0, 1), rec(1, 5, 1)]).unwrap();
        assert_eq!(
            merged(gap),
            (vec![map(GPU, 0x100, 1), map(GPU + PAGE, 0x105, 1)], 1)
        );
        // Not following on in address: no split.
        let apart = [map(GPU, 0x100, 1), map(GPU + 2 * PAGE, 0x101, 1)];
        assert_eq!(merged(apart), (apart.to_vec(), 0));
        // Unmaps that follow on join; an unmap of n pages stays one.
        let unmaps = [
            Run::Unmap { at: GPU, pages: 2 },
            Run::Unmap {
                at: GPU + 2 * PAGE,
                pages: 3,
            },
        ];
        assert_eq!(merged(unmaps), (vec![Run::Unmap { at: GPU, pages: 5 }], 0));
    }

    #[test]
    fn map_unmap_map_of_one_address_keeps_its_order() {
        let calls = [
            runs_of(GPU, &[rec(1, 0, 1)]).unwrap(),
            runs_of(GPU, &[rec(2, 0, 1)]).unwrap(),
            runs_of(GPU, &[rec(1, 4, 1)]).unwrap(),
        ];
        let (runs, splits) = merged(calls.into_iter().flatten());
        assert_eq!(splits, 0);
        assert_eq!(
            runs,
            [
                Run::Map {
                    at: GPU,
                    page: 0x100,
                    pages: 1
                },
                Run::Unmap { at: GPU, pages: 1 },
                Run::Map {
                    at: GPU,
                    page: 0x104,
                    pages: 1
                },
            ]
        );
    }
}
