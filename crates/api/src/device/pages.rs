//! The queue's page mappings, queue slot 31 (docs/shader-draw-form.md
//! §12.4 steps 60 and 60b): the title maps title GPU ranges to pages of
//! a range the device registered (device slot 74), and unmaps them.
//!
//! A call: word 0 (low dword) is the batch count, word 1 points at the
//! batches, word 2 is the registered range's (the pool's) address and
//! word 3 (low dword) its page count; word 4 (low dword) is 0. A batch is
//! 24 bytes: a 64 KiB aligned title GPU address, a record count (the
//! dword after it padding) and a pointer to that many 12-byte records,
//! `[kind, first pool page, page count]` ([`Record`]).
//!
//! A mapped run is a view of the pool's own pages at the title GPU
//! address (`physical::Table`), a held commit as any `XMemMapPhysicalPages`
//! view of a GPU-visible range; an unmap goes through the run's GPU memory,
//! which lets the GPU settle first. A batch is served only in a
//! GPU-visible range and off the pool. Each batch is one independent command
//! of the title, which does not read the answer, so a batch that fails a
//! check is skipped, logged and counted (`Hatch::PageMappingNotServed`)
//! and the others are served.

use super::list;
use super::trace;
use crate::physical::{self, PoolRefusal, PAGE};
use crate::xmem;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::list::{u32_at, u64_at};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};

/// The queue's page-mapping method.
pub(super) const QUEUE_PAGE_MAPPINGS: usize = 31;

/// A batch: title GPU address, record count (and a padding dword), and
/// the pointer to its records.
const BATCH_BYTES: usize = 24;
const BATCH_ADDRESS_AT: usize = 0;
const BATCH_RECORD_COUNT_AT: usize = 8;
const BATCH_RECORDS_AT: usize = 16;

/// A record: three dwords, `[kind, first pool page, page count]`
/// ([`Record`]).
const RECORD_BYTES: usize = 12;
const RECORD_WORDS: usize = RECORD_BYTES / 4;

/// The most batches a call, and records a batch, that are read. The
/// title's list of commands has no bound of its own, so the batch cap
/// only stops a misread call: a call copies at most 65,536 * 24 bytes of
/// batches. Each record has at least one page, so a batch with more
/// records than [`BATCH_PAGES_MAX`] would be refused for its pages anyway.
const BATCHES_MAX: u32 = 1 << 16;
const RECORDS_MAX: u32 = BATCH_PAGES_MAX as u32;

/// A record's kind: map pool pages at the batch's cursor, or unmap pages
/// there (its pool page word then unused).
const KIND_MAP: u32 = 1;
const KIND_UNMAP: u32 = 2;

/// The most pages one batch maps or unmaps: well above what one command
/// of the title covers, so only a misread batch meets it, and the per-page
/// pool lookups of a batch stay bounded.
const BATCH_PAGES_MAX: u64 = 1 << 12;

/// The calls whose batches are printed (the first ones, and as many
/// again of those with a refusal), and how many batches a call: the rest
/// are counted only.
const CALLS_LOGGED: u64 = 16;
const BATCHES_LOGGED: usize = 8;

/// Switch that maps nothing and refuses every call, as before
/// docs/shader-draw-form.md §12.4 step 60b.
const REFUSED_SWITCH: &str = "ANACONDA_QUEUE_PAGE_MAPPINGS_REFUSED";

/// Switch that asks for tile mappings instead of views (§12.4 step 67.3).
/// Until the tile path is built, a call it asks for is served as views and
/// counted `Hatch::PageMappingNotTiled`.
const TILES_SWITCH: &str = "ANACONDA_QUEUE_TILE_MAPPINGS";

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

/// One batch: a title GPU address and its records, or why they
/// were not read.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Batch {
    address: u64,
    count: u32,
    at: u64,
    records: Vec<[u32; RECORD_WORDS]>,
    refused: Option<Refusal>,
}

impl Batch {
    /// The batch in `bytes` (one [`BATCH_BYTES`] entry), its records not
    /// read yet.
    fn from_bytes(bytes: &[u8]) -> Batch {
        Batch {
            address: u64_at(bytes, BATCH_ADDRESS_AT),
            count: u32_at(bytes, BATCH_RECORD_COUNT_AT),
            at: u64_at(bytes, BATCH_RECORDS_AT),
            records: Vec::new(),
            refused: None,
        }
    }
}

/// Why a call or a batch was not served: the first check it failed, or
/// the view that was not made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Refusal {
    NoBatches,
    TooManyBatches,
    BatchesUnreadable,
    AddressUnaligned,
    NoRecords,
    TooManyRecords,
    RecordsUnreadable,
    PoolNotRegistered,
    FifthWordNotZero,
    RefusedBySwitch,
    KindNotKnown(u32),
    NoPages,
    TooManyPages,
    NotInOneRange,
    NotGpuVisible,
    OverThePool,
    Pool(PoolRefusal),
    NotMade,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Refusal::NoBatches => "no batches",
            Refusal::TooManyBatches => "more batches than are read",
            Refusal::BatchesUnreadable => "the batches are not readable",
            Refusal::AddressUnaligned => "a batch's address is not 64 KiB aligned",
            Refusal::NoRecords => "a batch has no records",
            Refusal::TooManyRecords => "a batch has more records than are read",
            Refusal::RecordsUnreadable => "a batch's records are not readable",
            Refusal::PoolNotRegistered => "the pool is not a registered range",
            Refusal::FifthWordNotZero => "the fifth word is not 0",
            Refusal::RefusedBySwitch => "refused by the switch",
            Refusal::KindNotKnown(kind) => {
                return write!(
                    f,
                    "a record's kind {kind:#x} is not {KIND_MAP} or {KIND_UNMAP}"
                )
            }
            Refusal::NoPages => "a record has no pages",
            Refusal::TooManyPages => "a batch has more pages than are served",
            Refusal::NotInOneRange => "a batch's span is not inside one physical-page range",
            Refusal::NotGpuVisible => "a batch's range is not GPU-visible",
            Refusal::OverThePool => "a batch's span overlaps the pool",
            Refusal::Pool(why) => return why.fmt(f),
            Refusal::NotMade => "a view was not made or unmade",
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
        match read_records(&batch) {
            Ok(records) => batch.records = records,
            Err(refusal) => batch.refused = Some(refusal),
        }
        batch
    };
    Ok(batches.map(read).collect())
}

/// The records of `batch`.
fn read_records(batch: &Batch) -> Result<Vec<[u32; RECORD_WORDS]>, Refusal> {
    if batch.address % PAGE != 0 {
        return Err(Refusal::AddressUnaligned);
    }
    if batch.count == 0 {
        return Err(Refusal::NoRecords);
    }
    if batch.count > RECORDS_MAX {
        return Err(Refusal::TooManyRecords);
    }
    let bytes = list::counted(batch.count, RECORDS_MAX, RECORD_BYTES, batch.at)
        .ok_or(Refusal::RecordsUnreadable)?;
    let words = |r: &[u8]| [u32_at(r, 0), u32_at(r, 4), u32_at(r, 8)];
    Ok(bytes.chunks_exact(RECORD_BYTES).map(words).collect())
}

/// The call's batches as read, or why the call is refused whole; a
/// batch refused for its address or records is kept with its reason.
/// `registered` says whether its pool is a registered range.
fn check(call: &Call, registered: bool) -> Result<Vec<Batch>, Refusal> {
    let batches = read(call)?;
    if !registered {
        return Err(Refusal::PoolNotRegistered);
    }
    if call.fifth != 0 {
        return Err(Refusal::FifthWordNotZero);
    }
    Ok(batches)
}

/// What a call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Done {
    views_mapped: u64,
    views_unmapped: u64,
    /// Views mapped again for the pages of an unmapped view outside the
    /// span (`Hatch::PageMappingRemade`).
    remade: u64,
    /// Maps over a span that held views, unmapped first.
    remapped: u64,
    pages_mapped: u64,
    pages_unmapped: u64,
    /// Views that give the CPU an access the range does not.
    widened: u64,
    splits: u64,
    /// The lowest and highest address mapped.
    lowest: Option<u64>,
    highest: Option<u64>,
}

impl Done {
    /// Counts the views `unmapped` unmapped and remade.
    fn unmapped(&mut self, unmapped: physical::Unmapped) {
        self.views_unmapped += unmapped.views;
        self.pages_unmapped += unmapped.pages;
        self.remade += unmapped.remade;
        self.widened += unmapped.widened;
    }

    /// Counts a view of `pages` pages mapped at `at`.
    fn mapped(&mut self, at: u64, pages: u64, widened: bool) {
        self.views_mapped += 1;
        self.pages_mapped += pages;
        self.widened += u64::from(widened);
        let last = at + (pages - 1) * PAGE;
        self.lowest = Some(self.lowest.map_or(at, |l| l.min(at)));
        self.highest = Some(self.highest.map_or(last, |h| h.max(last)));
    }
}

/// Why a call stopped: the view that was not made or unmade, and the
/// runs not done (that one and the ones after it).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Stopped {
    why: String,
    runs: u64,
}

/// Serves `batches` of `call` in `table`: each batch's runs, checked whole
/// (a refused one keeps its reason and gives none), merged across the
/// call, then mapped and unmapped in order. What was done, and where it
/// stopped: the runs after a view that failed are not tried, the views
/// before it stay.
fn serve(
    table: &mut physical::Table,
    call: &Call,
    batches: &mut [Batch],
) -> (Done, Option<Stopped>) {
    let pool_pages = u64::from(call.pool_pages);
    let mut runs = Vec::new();
    for batch in batches.iter_mut().filter(|b| b.refused.is_none()) {
        let pool_run = |first, count| table.pool_run(call.pool, pool_pages, first, count);
        let span = |at, pages| span_refusal(table, call, at, pages);
        match batch_runs(batch.address, &batch.records, pool_run, span) {
            Ok(batch_runs) => runs.extend(batch_runs),
            Err(refusal) => batch.refused = Some(refusal),
        }
    }
    let (runs, splits) = merged(runs);
    let mut done = Done {
        splits,
        ..Done::default()
    };
    let count = runs.len() as u64;
    for (n, run) in (0..).zip(runs) {
        if let Err(why) = apply(table, run, &mut done) {
            let runs = count - n;
            return (done, Some(Stopped { why, runs }));
        }
    }
    (done, None)
}

/// Why `pages` pages from `at` may not be mapped or unmapped by `call`,
/// or `None`: the span must lie inside one GPU-visible physical-page range
/// and off the pool, so a misread batch cannot unmap memory the title uses
/// through the CPU, nor the pool views other batches' runs were read from.
fn span_refusal(table: &physical::Table, call: &Call, at: u64, pages: u64) -> Option<Refusal> {
    let Some(protection) = table.range_protection(at, pages) else {
        return Some(Refusal::NotInOneRange);
    };
    if !xmem::gpu_visible(protection) {
        return Some(Refusal::NotGpuVisible);
    }
    // Inside one range: no overflow. The pool is a registered range,
    // checked when registered.
    let end = at + pages * PAGE;
    let pool_end = call.pool + u64::from(call.pool_pages) * PAGE;
    (at < pool_end && call.pool < end).then_some(Refusal::OverThePool)
}

/// Maps or unmaps `run` in `table`, counted in `done` also when a view
/// fails; a map over views unmaps them first, as the console's mapping
/// overwrites.
fn apply(table: &mut physical::Table, run: Run, done: &mut Done) -> Result<(), String> {
    match run {
        Run::Map { at, page, pages } => {
            let (over, made) = table.unmap_span(at, pages);
            done.remapped += u64::from(over.views > 0);
            done.unmapped(over);
            made?;
            let widened = table.map_pages(at, page, pages)?;
            done.mapped(at, pages, widened);
        }
        Run::Unmap { at, pages } => {
            let (unmapped, made) = table.unmap_span(at, pages);
            done.unmapped(unmapped);
            made?;
        }
    }
    Ok(())
}

/// The calls so far.
#[derive(Debug, Default)]
struct Totals {
    calls: u64,
    batches: u64,
    records: u64,
    done: Done,
    /// Calls with a refusal: refused whole, or a batch or view not served.
    refused_calls: u64,
    refused: BTreeMap<Refusal, u64>,
}

impl Totals {
    /// Adds a call and its refusals; its number, from 1.
    fn add(&mut self, batches: &[Batch], done: &Done, refusals: &[Refusal]) -> u64 {
        self.calls += 1;
        self.batches += batches.len() as u64;
        self.records += batches.iter().map(|b| b.records.len() as u64).sum::<u64>();
        let t = &mut self.done;
        t.views_mapped += done.views_mapped;
        t.views_unmapped += done.views_unmapped;
        t.remade += done.remade;
        t.remapped += done.remapped;
        t.pages_mapped += done.pages_mapped;
        t.pages_unmapped += done.pages_unmapped;
        t.widened += done.widened;
        t.splits += done.splits;
        t.lowest = match (t.lowest, done.lowest) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        t.highest = t.highest.max(done.highest);
        self.refused_calls += u64::from(!refusals.is_empty());
        for &refusal in refusals {
            *self.refused.entry(refusal).or_default() += 1;
        }
        self.calls
    }
}

impl fmt::Display for Totals {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let d = &self.done;
        write!(
            f,
            "calls {}, batches {}, records {}, views mapped {}, views unmapped {}, remade {}, remapped {}, pages mapped now {}, splits {}, mapped ",
            self.calls,
            self.batches,
            self.records,
            d.views_mapped,
            d.views_unmapped,
            d.remade,
            d.remapped,
            d.pages_mapped.saturating_sub(d.pages_unmapped),
            d.splits,
        )?;
        match (d.lowest, d.highest) {
            (Some(low), Some(high)) => write!(f, "{low:#x} to {high:#x}")?,
            _ => f.write_str("nowhere")?,
        }
        f.write_str(", refused {")?;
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
    records: 0,
    done: Done {
        views_mapped: 0,
        views_unmapped: 0,
        remade: 0,
        remapped: 0,
        pages_mapped: 0,
        pages_unmapped: 0,
        widened: 0,
        splits: 0,
        lowest: None,
        highest: None,
    },
    refused_calls: 0,
    refused: BTreeMap::new(),
});

/// What a call came to, as its line says it.
fn outcome(
    refused: Option<Refusal>,
    done: &Done,
    batches: &[Batch],
    stopped: Option<&Stopped>,
) -> String {
    if let Some(refusal) = refused {
        return format!("refused: {refusal}");
    }
    let skipped = batches.iter().filter(|b| b.refused.is_some()).count();
    let mut out = format!(
        "views mapped {}, unmapped {}, remade {}, splits {}, batches refused {skipped}",
        done.views_mapped, done.views_unmapped, done.remade, done.splits
    );
    if let Some(Stopped { why, runs }) = stopped {
        out.push_str(&format!("; stopped, {runs} runs not done: {why}"));
    }
    out
}

/// The lines that print call `number` of frame `frame`: the call and its
/// first [`BATCHES_LOGGED`] batches, each with what lies at its address
/// now, its record count, its first record and its pages.
fn lines(
    frame: u64,
    number: u64,
    call: &Call,
    registered: bool,
    batches: &[Batch],
    outcome: &str,
) -> Vec<String> {
    let kept = if registered {
        "registered"
    } else {
        "not registered"
    };
    let mut out = vec![format!(
        "frame {frame}: queue page mappings, call {number}: {} batches at {:#x}, pool {:#x}+{:#x} pages ({kept}), fifth word {:#x}: {outcome}",
        call.batches, call.at, call.pool, call.pool_pages, call.fifth
    )];
    for (i, batch) in batches.iter().enumerate().take(BATCHES_LOGGED) {
        let refused = batch
            .refused
            .map_or(String::new(), |r| format!(": refused: {r}"));
        let first = batch.records.first().map_or(String::new(), |w| {
            format!(", first [{:#x} {:#x} {:#x}]", w[0], w[1], w[2])
        });
        let pages: u64 = batch.records.iter().map(|w| u64::from(w[2])).sum();
        out.push(format!(
            "  batch {i}: {:#x}: {}, {} records at {:#x}{first}, {pages} pages{refused}",
            batch.address,
            physical::place(batch.address),
            batch.count,
            batch.at
        ));
    }
    if let Some(more) = batches.len().checked_sub(BATCHES_LOGGED + 1) {
        out.push(format!("  {} more batches", more + 1));
    }
    out
}

/// Whether [`REFUSED_SWITCH`] is set, read once.
fn refused_by_switch() -> bool {
    static REFUSED: OnceLock<bool> = OnceLock::new();
    *REFUSED.get_or_init(|| {
        anaconda_switch::Switches::from_env().is_ok_and(|switches| switches.flag(REFUSED_SWITCH))
    })
}

/// Whether [`TILES_SWITCH`] is set, read once.
fn tiles_asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        anaconda_switch::Switches::from_env().is_ok_and(|switches| switches.flag(TILES_SWITCH))
    })
}

/// Takes a call of the queue's page mappings: reads and checks it, serves
/// each batch that passes, counts the hatches and the totals, and prints
/// the first calls (and as many with a refusal) and the totals at calls 1,
/// 2, 4, 8, ... in one print, so calls on other threads do not interleave
/// with its lines. Whether every batch was served.
pub(super) fn take(hatches: &HatchTally, words: Words) -> bool {
    take_as(hatches, words, refused_by_switch(), tiles_asked())
}

/// [`take`], refusing every call when `switched`, and counting a call
/// served as views when `tiles` asks for tile mappings.
fn take_as(hatches: &HatchTally, words: Words, switched: bool, tiles: bool) -> bool {
    let call = Call::from_words(words);
    let registered = physical::registered(call.pool, call.pool_pages.into());
    let checked = if switched {
        Err(Refusal::RefusedBySwitch)
    } else {
        check(&call, registered)
    };
    let (mut batches, refused) = match checked {
        Ok(batches) => (batches, None),
        Err(refusal) => (Vec::new(), Some(refusal)),
    };
    let (done, stopped) = if refused.is_none() {
        serve(&mut physical::lock(), &call, &mut batches)
    } else {
        (Done::default(), None)
    };
    let mut refusals: Vec<Refusal> = refused.into_iter().collect();
    refusals.extend(batches.iter().filter_map(|b| b.refused));
    let not_done = stopped.as_ref().map_or(0, |s| s.runs);
    refusals.extend((0..not_done).map(|_| Refusal::NotMade));
    count_hatches(hatches, &refusals, &done);
    if tiles && refused.is_none() {
        hatches.add(Hatch::PageMappingNotTiled);
    }
    let (number, logged, totals) = {
        let mut totals = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
        let number = totals.add(&batches, &done, &refusals);
        let logged = number <= CALLS_LOGGED
            || (!refusals.is_empty() && totals.refused_calls <= CALLS_LOGGED);
        (
            number,
            logged,
            number.is_power_of_two().then(|| totals.to_string()),
        )
    };
    let mut out = Vec::new();
    if logged {
        let outcome = outcome(refused, &done, &batches, stopped.as_ref());
        out = lines(
            trace::frame(),
            number,
            &call,
            registered,
            &batches,
            &outcome,
        );
    }
    if let Some(totals) = totals {
        out.push(format!("queue page mappings so far: {totals}"));
    }
    if !out.is_empty() {
        eprintln!("[graphics] {}", out.join("\n[graphics] "));
    }
    refusals.is_empty()
}

/// Counts in `hatches` what a call skipped or approximated: each of its
/// `refusals`, and the views `done` made read-write, made again or split.
fn count_hatches(hatches: &HatchTally, refusals: &[Refusal], done: &Done) {
    let counts = [
        (Hatch::PageMappingNotServed, refusals.len() as u64),
        (Hatch::PageMappingCpuVisible, done.widened),
        (Hatch::PageMappingRemade, done.remade),
        (Hatch::PageMappingSplit, done.splits),
    ];
    for (hatch, count) in counts {
        for _ in 0..count {
            hatches.add(hatch);
        }
    }
}

/// What a record asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Map,
    Unmap,
}

/// A record, `[kind, first pool page, page count]`: map `count`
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
    fn from_words([kind, first, count]: [u32; RECORD_WORDS]) -> Result<Record, Refusal> {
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
/// (`span(at, pages)` says why it is refused, if it is), and each map's
/// pool pages one run (`pool_run(first, count)` gives its first page).
fn batch_runs(
    address: u64,
    words: &[[u32; RECORD_WORDS]],
    pool_run: impl Fn(u64, u64) -> Result<u64, PoolRefusal>,
    span: impl Fn(u64, u64) -> Option<Refusal>,
) -> Result<Vec<Run>, Refusal> {
    let records = words
        .iter()
        .map(|&w| Record::from_words(w))
        .collect::<Result<Vec<_>, _>>()?;
    let pages: u64 = records.iter().map(|r| u64::from(r.count)).sum();
    if pages > BATCH_PAGES_MAX {
        return Err(Refusal::TooManyPages);
    }
    if let Some(refusal) = span(address, pages) {
        return Err(refusal);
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
        // Inside the range `span` checked: no overflow.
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
        b[BATCH_RECORD_COUNT_AT..12].copy_from_slice(&count.to_le_bytes());
        b[12..BATCH_RECORDS_AT].copy_from_slice(&padding.to_le_bytes());
        b[BATCH_RECORDS_AT..].copy_from_slice(&at.to_le_bytes());
        b
    }

    /// `n` records, record `i` holding `[i, i + 1, i + 2]`.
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
        let batches = check(&call(2, bytes.as_ptr() as u64), true).unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].address, GPU);
        assert_eq!(batches[0].records, [[0, 1, 2]]);
        assert_eq!(batches[1].count, 3);
        assert_eq!(batches[1].records, [[0, 1, 2], [1, 2, 3], [2, 3, 4]]);
        // The first only.
        let batches = check(&call(1, bytes.as_ptr() as u64), true).unwrap();
        assert_eq!(batches.len(), 1);
    }

    #[test]
    fn each_call_refusal_is_reached() {
        let one = records(1);
        let good = batch(GPU, 1, 0, one.as_ptr() as u64);
        let at = |b: &[u8; BATCH_BYTES]| b.as_ptr() as u64;
        let refused = |c: Call, registered: bool| check(&c, registered).unwrap_err();
        assert_eq!(refused(call(0, at(&good)), true), Refusal::NoBatches);
        assert_eq!(
            refused(call(BATCHES_MAX + 1, at(&good)), true),
            Refusal::TooManyBatches
        );
        assert_eq!(refused(call(1, 0), true), Refusal::BatchesUnreadable);
        assert_eq!(
            refused(call(1, at(&good)), false),
            Refusal::PoolNotRegistered
        );
        let fifth = Call {
            fifth: 1,
            ..call(1, at(&good))
        };
        assert_eq!(refused(fifth, true), Refusal::FifthWordNotZero);
        assert!(check(&call(1, at(&good)), true).is_ok());
    }

    #[test]
    fn a_refused_batch_is_kept_with_its_reason_and_the_rest_are_read() {
        let one = records(1);
        let mut bytes = Vec::new();
        bytes.extend(batch(GPU, 1, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU + 0x1000, 1, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU + PAGE, 0, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU, RECORDS_MAX + 1, 0, one.as_ptr() as u64));
        bytes.extend(batch(GPU, 1, 0, 0));
        let c = call(5, bytes.as_ptr() as u64);
        let batches = check(&c, true).unwrap();
        let refused: Vec<_> = batches.iter().map(|b| b.refused).collect();
        let reasons = [
            Refusal::AddressUnaligned,
            Refusal::NoRecords,
            Refusal::TooManyRecords,
            Refusal::RecordsUnreadable,
        ];
        assert_eq!(refused[0], None);
        assert_eq!(refused[1..], reasons.map(Some));
        assert_eq!(batches[0].records, [[0, 1, 2]]);
        assert!(batches[1].records.is_empty());
        let out = lines(1, 1, &c, true, &batches, "served");
        assert!(!out[1].contains("refused"), "{}", out[1]);
        let unaligned = format!(
            "  batch 1: {:#x}: no physical-page range, 1 records at {:#x}, 0 pages: refused: {}",
            GPU + 0x1000,
            one.as_ptr() as u64,
            reasons[0]
        );
        assert_eq!(out[2], unaligned);
        assert!(
            out[3].ends_with(": refused: a batch has no records"),
            "{}",
            out[3]
        );
    }

    #[test]
    fn the_bounds_are_inclusive() {
        let all = records(RECORDS_MAX);
        let full = batch(GPU, RECORDS_MAX, 0, all.as_ptr() as u64);
        let batches = check(&call(1, full.as_ptr() as u64), true).unwrap();
        assert_eq!(batches[0].refused, None);
        assert_eq!(batches[0].records.len(), RECORDS_MAX as usize);
        let one = records(1);
        let bytes: Vec<u8> = (0..BATCHES_MAX)
            .flat_map(|_| batch(GPU, 1, 0, one.as_ptr() as u64))
            .collect();
        let batches = check(&call(BATCHES_MAX, bytes.as_ptr() as u64), true).unwrap();
        assert_eq!(batches.len(), BATCHES_MAX as usize);
    }

    #[test]
    fn only_the_first_batches_are_printed_one_line_each() {
        let many = records(3);
        let bytes: Vec<u8> = (0..BATCHES_LOGGED as u64 + 3)
            .flat_map(|i| batch(GPU + i * PAGE, 3, 0, many.as_ptr() as u64))
            .collect();
        let c = call(BATCHES_LOGGED as u32 + 3, bytes.as_ptr() as u64);
        let batches = check(&c, true).unwrap();
        assert_eq!(batches.len(), BATCHES_LOGGED + 3, "all read and counted");
        let out = lines(5, 1, &c, false, &batches, "refused: x");
        let count = |prefix: &str| out.iter().filter(|l| l.starts_with(prefix)).count();
        assert_eq!(count("  batch "), BATCHES_LOGGED);
        assert_eq!(out.last().unwrap(), "  3 more batches");
        assert_eq!(
            out[0],
            format!(
                "frame 5: queue page mappings, call 1: 11 batches at {:#x}, pool 0x4000000000+0x4 pages (not registered), fifth word 0x0: refused: x",
                c.at
            )
        );
        // Records [0 1 2], [1 2 3], [2 3 4]: 2 + 3 + 4 pages.
        assert_eq!(
            out[1],
            format!(
                "  batch 0: {GPU:#x}: no physical-page range, 3 records at {:#x}, first [0x0 0x1 0x2], 9 pages",
                many.as_ptr() as u64
            )
        );
    }

    #[test]
    fn totals_count_each_call_batch_record_view_and_reason() {
        let mut totals = Totals::default();
        let b = Batch {
            address: GPU,
            count: 2,
            at: 0,
            records: vec![[0; 3]; 2],
            refused: None,
        };
        let mut done = Done::default();
        done.mapped(GPU + PAGE, 2, true);
        done.mapped(GPU, 1, true);
        done.unmapped(physical::Unmapped {
            views: 1,
            pages: 1,
            remade: 1,
            widened: 1,
        });
        done.remapped = 1;
        done.splits = 1;
        assert_eq!(totals.add(&[b.clone(), b], &done, &[]), 1);
        let none = Done::default();
        assert_eq!(totals.add(&[], &none, &[Refusal::NoBatches]), 2);
        let two = [Refusal::NoBatches, Refusal::KindNotKnown(3)];
        assert_eq!(totals.add(&[], &none, &two), 3);
        assert_eq!(totals.refused_calls, 2);
        assert_eq!(totals.done.widened, 3);
        assert_eq!(
            totals.to_string(),
            format!(
                "calls 3, batches 2, records 4, views mapped 2, views unmapped 1, remade 1, remapped 1, pages mapped now 2, splits 1, mapped {GPU:#x} to {:#x}, refused {{no batches: 2, a record's kind 0x3 is not 1 or 2: 1}}",
                GPU + 2 * PAGE
            )
        );
        assert!(Totals::default().to_string().contains("mapped nowhere"));
    }

    #[test]
    fn a_refused_call_counts_the_hatch_once_and_the_switch_refuses_all() {
        let hatches = HatchTally::new();
        let one = records(1);
        let good = batch(GPU, 1, 0, one.as_ptr() as u64);
        let words = [1, good.as_ptr() as usize, 0x40_0000_0000, 4, 0, 0, 0, 0];
        assert!(
            !take_as(&hatches, words, false, false),
            "pool not registered"
        );
        assert!(
            !take_as(&hatches, [0; trace::ARGS], false, false),
            "no batches"
        );
        assert_eq!(hatches.get(Hatch::PageMappingNotServed), 2);
        assert_eq!(
            hatches.get(Hatch::GraphicsNotServed),
            0,
            "unserved counts it"
        );
        // A call that would be served: refused by the switch, nothing
        // planned.
        const POOL: u64 = 0x43_0000_0000;
        physical::register(POOL, 4).unwrap();
        let unmap = [KIND_UNMAP, 0, 1];
        const AT: u64 = 0x46_0000_0000;
        let at = AT as *mut std::ffi::c_void;
        assert_eq!(physical::reserve(at, 1 << 16, 0x2001), at);
        let one_unmap = batch(AT, 1, 0, unmap.as_ptr() as u64);
        let words = [1, one_unmap.as_ptr() as usize, POOL as usize, 4, 0, 0, 0, 0];
        let switched = HatchTally::new();
        assert!(!take_as(&switched, words, true, false));
        assert_eq!(switched.get(Hatch::PageMappingNotServed), 1);
        assert!(take_as(&switched, words, false, false), "served without it");
        assert_eq!(switched.get(Hatch::PageMappingNotServed), 1);
        assert_eq!(switched.get(Hatch::PageMappingNotTiled), 0, "not asked");
        // Asked for tiles: still served as views, counted once a call; a
        // call refused whole is not counted again.
        assert!(take_as(&switched, words, false, true));
        assert_eq!(switched.get(Hatch::PageMappingNotTiled), 1);
        assert!(!take_as(&switched, words, true, true));
        assert_eq!(switched.get(Hatch::PageMappingNotTiled), 1);
        assert!(!defaults_flag(TILES_SWITCH), "tiles off by default");
        let defaults = anaconda_switch::Switches::defaults();
        assert!(!defaults.flag(REFUSED_SWITCH), "off by default");
    }

    #[test]
    fn each_refusal_and_each_view_made_wide_again_or_split_is_counted() {
        let hatches = HatchTally::new();
        let done = Done {
            widened: 2,
            remade: 1,
            splits: 3,
            ..Done::default()
        };
        count_hatches(&hatches, &[Refusal::NoBatches, Refusal::NotMade], &done);
        let counts = [
            Hatch::PageMappingNotServed,
            Hatch::PageMappingCpuVisible,
            Hatch::PageMappingRemade,
            Hatch::PageMappingSplit,
        ]
        .map(|h| hatches.get(h));
        assert_eq!(counts, [2, 2, 1, 3]);
    }

    #[test]
    fn a_span_is_served_only_in_a_gpu_visible_range_off_the_pool() {
        // A GPU-visible range whose last two pages are the pool, and a
        // range the GPU does not see; no other test reserves these.
        const GPU_RANGE: u64 = 0x47_0000_0000;
        const CPU_RANGE: u64 = 0x48_0000_0000;
        for (at, protection) in [(GPU_RANGE, 0x2001), (CPU_RANGE, 0x4)] {
            let at = at as *mut std::ffi::c_void;
            assert_eq!(physical::reserve(at, 4 << 16, protection), at);
        }
        let c = Call {
            pool: GPU_RANGE + 2 * PAGE,
            pool_pages: 2,
            ..call(1, 0)
        };
        let table = physical::lock();
        let refusal = |at, pages| span_refusal(&table, &c, at, pages);
        assert_eq!(refusal(GPU_RANGE, 2), None, "up to the pool");
        assert_eq!(refusal(GPU_RANGE, 3), Some(Refusal::OverThePool));
        assert_eq!(refusal(GPU_RANGE + 3 * PAGE, 1), Some(Refusal::OverThePool));
        assert_eq!(refusal(CPU_RANGE, 1), Some(Refusal::NotGpuVisible));
        assert_eq!(
            refusal(CPU_RANGE + 4 * PAGE, 1),
            Some(Refusal::NotInOneRange)
        );
    }

    #[test]
    fn a_view_that_stays_stops_the_call_and_counts_each_run_not_done() {
        // Off Windows no view unmaps: an unmap over a view stops the call
        // there; it and the run after it are not done.
        const POOL: u64 = 0x49_0000_0000;
        const AT: u64 = 0x4a_0000_0000;
        physical::register(POOL, 4).unwrap();
        let at = AT as *mut std::ffi::c_void;
        assert_eq!(physical::reserve(at, 4 << 16, 0x2001), at);
        physical::insert_view(AT + PAGE, 1);
        let unmap = [KIND_UNMAP, 0, 1];
        let bytes: Vec<u8> = [
            batch(AT + PAGE, 1, 0, unmap.as_ptr() as u64),
            batch(AT + 3 * PAGE, 1, 0, unmap.as_ptr() as u64),
        ]
        .concat();
        let c = Call {
            pool: POOL,
            ..call(2, bytes.as_ptr() as u64)
        };
        let mut batches = check(&c, true).unwrap();
        let (done, stopped) = serve(&mut physical::lock(), &c, &mut batches);
        assert_eq!(done, Done::default());
        let stopped = stopped.unwrap();
        assert_eq!(stopped.runs, 2);
        let line = outcome(None, &done, &batches, Some(&stopped));
        assert!(
            line.ends_with(&format!(
                "; stopped, 2 runs not done: the view at {:#x} did not unmap",
                AT + PAGE
            )),
            "{line}"
        );
        let words = [2, bytes.as_ptr() as usize, POOL as usize, 4, 0, 0, 0, 0];
        let hatches = HatchTally::new();
        assert!(!take_as(&hatches, words, false, false));
        assert_eq!(hatches.get(Hatch::PageMappingNotServed), 2);
    }

    fn defaults_flag(name: &str) -> bool {
        anaconda_switch::Switches::defaults().flag(name)
    }

    #[test]
    fn the_compare_switches_are_registered_with_their_deletion_steps() {
        use anaconda_switch::{Kind, REGISTRY};
        let kind = |name| REGISTRY.iter().find(|s| s.name == name).map(|s| s.kind);
        assert_eq!(
            kind(REFUSED_SWITCH),
            Some(Kind::Compare { delete_in_step: 5 })
        );
        assert_eq!(
            kind(TILES_SWITCH),
            Some(Kind::Compare { delete_in_step: 9 })
        );
        assert_eq!(
            kind("ANACONDA_VRAM_TWINS"),
            Some(Kind::Compare { delete_in_step: 9 }),
            "stage 67.5's twins, deleted with the tiles' switch"
        );
    }

    #[test]
    fn batches_are_served_or_refused_one_by_one() {
        // A pool no other test registers, no view over it, and a range of
        // four pages at `AT`, all holes: an unmap there is done, a map of
        // the pool's pages is refused (no view maps them), and a batch
        // outside the range is refused; each batch on its own.
        const POOL: u64 = 0x44_0000_0000;
        const AT: u64 = 0x45_0000_0000;
        physical::register(POOL, 4).unwrap();
        let at = AT as *mut std::ffi::c_void;
        assert_eq!(physical::reserve(at, 4 << 16, 0x2001), at);
        let unmap = [KIND_UNMAP, 0, 4];
        let map = [KIND_MAP, 0, 1];
        let bytes: Vec<u8> = [
            batch(AT, 1, 0, unmap.as_ptr() as u64),
            batch(AT, 1, 0, map.as_ptr() as u64),
            batch(AT + PAGE, 1, 0, unmap.as_ptr() as u64),
        ]
        .concat();
        let c = call(3, bytes.as_ptr() as u64);
        let mut batches = check(&c, true).unwrap();
        let c = Call { pool: POOL, ..c };
        let (done, failed) = serve(&mut physical::lock(), &c, &mut batches);
        assert_eq!((done, failed), (Done::default(), None));
        let refused: Vec<_> = batches.iter().map(|b| b.refused).collect();
        let pool = Refusal::Pool(PoolRefusal::NotMapped);
        assert_eq!(refused, [None, Some(pool), Some(Refusal::NotInOneRange)]);
        // Through the call: two batches refused, two hatches.
        let words = [3, bytes.as_ptr() as usize, POOL as usize, 4, 0, 0, 0, 0];
        let hatches = HatchTally::new();
        assert!(!take_as(&hatches, words, false, false));
        assert_eq!(hatches.get(Hatch::PageMappingNotServed), 2);
        // The unmap alone is served.
        let words = [1, bytes.as_ptr() as usize, POOL as usize, 4, 0, 0, 0, 0];
        assert!(take_as(&hatches, words, false, false));
        assert_eq!(hatches.get(Hatch::PageMappingNotServed), 2);
    }

    /// A record's words.
    fn rec(kind: u32, first: u32, count: u32) -> [u32; RECORD_WORDS] {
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
    fn anywhere(_: u64, _: u64) -> Option<Refusal> {
        None
    }
    fn runs_of(address: u64, words: &[[u32; RECORD_WORDS]]) -> Result<Vec<Run>, Refusal> {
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
        let refused = |words: &[[u32; RECORD_WORDS]]| runs_of(GPU, words).unwrap_err();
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
        let nowhere = |_, _| Some(Refusal::NotInOneRange);
        let nowhere = batch_runs(GPU, &[rec(2, 0, 1)], pool_run, nowhere);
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
