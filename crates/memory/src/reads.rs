//! The title's file reads, for the card-memory twins, as pure logic
//! (docs/design.md §2.2, §2.5; docs/shader-draw-form.md §12.4 step 67.5b).
//!
//! The OS's write watch misses a read that the kernel writes into title
//! memory while a watch reset falls between the read's issue and its end
//! (an overlapped or unbuffered read: the write-watch test W7). So the host
//! keeps each read's destination span from before the read is issued
//! until a copy job has seen it end, and the job marks those pages dirty
//! in each twin's watch before the reset. [`PendingReads`] keeps the
//! spans; it makes no OS call: whether an overlapped read has ended is a
//! closure its caller gives, which answers `Some(ended)`, or `None` when
//! the `OVERLAPPED` cannot be read (taken as ended and counted,
//! `Hatch::TwinOverlappedUnreadable`).

use crate::twins::{TwinCounts, PAGE_BYTES};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The most reads kept in flight at once. Past it, with none found ended,
/// the reads are no longer tracked and every twin leaves
/// (`Hatch::TwinUnseenReads`).
pub const READS_MOST: usize = 1024;

/// The most ended spans kept between two copy jobs. Past it, once joined,
/// every twin is copied whole at the next job
/// (`Hatch::TwinReadsCollapsed`).
pub const ENDED_MOST: usize = 4096;

/// The bytes of a title's `OVERLAPPED` (x64), which the kernel writes at
/// a read's end.
pub const OVERLAPPED_BYTES: u64 = 32;

/// What [`PendingReads::issue`] did with a read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Issued {
    /// Kept under this id, for [`PendingReads::returned`].
    Tracked(u64),
    /// Nothing to keep: no bytes, no buffer, or tracking has stopped.
    Nothing,
    /// [`READS_MOST`] reads are in flight and none has ended: tracking
    /// stops for the run, and the caller lets every twin go.
    Full,
}

/// What one copy job lists for the twins ([`PendingReads::sweep`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Swept {
    /// The ended-span list overflowed since the last job: every twin is
    /// copied whole once.
    pub all: bool,
    /// The spans of reads in flight or ended since the last job: whole
    /// pages, ascending, joined where they touch.
    pub spans: Vec<Range<u64>>,
}

impl Swept {
    /// The parts of the swept spans inside `range`, ascending: all of it
    /// with [`Swept::all`].
    pub fn within(&self, range: Range<u64>) -> Vec<Range<u64>> {
        if self.all {
            return vec![range];
        }
        let first = self.spans.partition_point(|s| s.end <= range.start);
        self.spans[first..]
            .iter()
            .take_while(|s| s.start < range.end)
            .map(|s| s.start.max(range.start)..s.end.min(range.end))
            .collect()
    }
}

/// One read in flight.
#[derive(Debug)]
struct Read {
    id: u64,
    span: Range<u64>,
    /// The title's `OVERLAPPED`, 0 for none.
    overlapped: u64,
    /// The read call has returned (pending): its `OVERLAPPED` may now be
    /// polled. Before the call it holds whatever the title left there.
    returned: bool,
}

#[derive(Debug, Default)]
struct State {
    in_flight: Vec<Read>,
    /// Spans of reads ended since the last sweep.
    ended: Vec<Range<u64>>,
    /// `ended` overflowed: the next sweep lists everything.
    all: bool,
    /// A twin's watch exists or is about to: before that, an ended read
    /// needs no listing, as every new twin is copied whole.
    watching: bool,
    /// Tracking stopped for the run ([`Issued::Full`]).
    off: bool,
    next_id: u64,
}

/// The title's file reads from their issue until a copy job has seen them
/// end. Shared by `Arc` between the title threads that read and the copy
/// job; its lock is a leaf: nothing else is locked under it.
#[derive(Debug)]
pub struct PendingReads {
    state: Mutex<State>,
    counts: Arc<TwinCounts>,
    /// Collapses not yet counted as hatches ([`PendingReads::take_collapses`]).
    collapses: AtomicU64,
    /// Unreadable `OVERLAPPED`s taken as ended, not yet counted as hatches
    /// ([`PendingReads::take_unreadable`]).
    unreadable: AtomicU64,
}

/// `bytes` at `at` grown out to whole [`PAGE_BYTES`] pages, saturating at
/// the top of the address space.
fn span(at: u64, bytes: u64) -> Range<u64> {
    let start = at - at % PAGE_BYTES;
    let end = at.saturating_add(bytes);
    start..end.checked_next_multiple_of(PAGE_BYTES).unwrap_or(u64::MAX)
}

/// `spans` sorted and joined where they overlap or touch.
fn join(spans: &mut Vec<Range<u64>>) {
    spans.sort_unstable_by_key(|s| s.start);
    let mut out: Vec<Range<u64>> = Vec::with_capacity(spans.len());
    for s in spans.drain(..) {
        match out.last_mut() {
            Some(last) if s.start <= last.end => last.end = last.end.max(s.end),
            _ => out.push(s),
        }
    }
    *spans = out;
}

impl PendingReads {
    /// No read yet, counting into `counts`.
    pub fn new(counts: Arc<TwinCounts>) -> PendingReads {
        PendingReads {
            state: Mutex::default(),
            counts,
            collapses: AtomicU64::new(0),
            unreadable: AtomicU64::new(0),
        }
    }

    /// The lock, also after a panic poisoned it: the lists stay whole.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A read of `bytes` into `at` with the title's `overlapped` (0 for
    /// none) is about to be issued: told before the OS call, so no watch
    /// reset can fall between the call and the tracking. A read issued with
    /// an `OVERLAPPED` ends the reads before it on that `OVERLAPPED`: the
    /// title reuses one only once its last read is over. `done` says
    /// whether an `OVERLAPPED` reads ended; used before any twin's watch,
    /// so no ended read is kept for a job that may not come, and when the
    /// in-flight list is full, to find reads that ended.
    pub fn issue(
        &self,
        at: u64,
        bytes: u64,
        overlapped: u64,
        done: impl Fn(u64) -> Option<bool>,
    ) -> Issued {
        if at == 0 || bytes == 0 {
            return Issued::Nothing;
        }
        let mut state = self.lock();
        if state.off {
            return Issued::Nothing;
        }
        if overlapped != 0 {
            self.end_where(&mut state, |r| r.returned && r.overlapped == overlapped);
        }
        if !state.watching || state.in_flight.len() >= READS_MOST {
            self.settle(&mut state, &done);
        }
        if state.in_flight.len() >= READS_MOST {
            state.off = true;
            return Issued::Full;
        }
        let id = state.next_id;
        state.next_id += 1;
        state.in_flight.push(Read {
            id,
            span: span(at, bytes),
            overlapped,
            returned: false,
        });
        self.counts.read_tracked(state.in_flight.len() as u64);
        Issued::Tracked(id)
    }

    /// The read call of `id` returned: still `pending` (overlapped, to be
    /// polled from now on), or ended. An unknown id is ignored.
    pub fn returned(&self, id: u64, pending: bool) {
        let mut state = self.lock();
        let Some(at) = state.in_flight.iter().position(|r| r.id == id) else {
            return;
        };
        if pending {
            state.in_flight[at].returned = true;
        } else {
            let read = state.in_flight.swap_remove(at);
            self.end(&mut state, read.span);
        }
    }

    /// A twin's watch is about to be made: from now on, ended reads are
    /// listed until a job sweeps them.
    pub fn watch_from_now(&self) {
        self.lock().watching = true;
    }

    /// What a copy job marks dirty, swept before its watch resets: every
    /// span ended since the last sweep and every span still in flight,
    /// after the reads `done` says ended are moved to the ended. A span
    /// thus leaves only at a sweep that saw its read end. Once tracking
    /// has stopped ([`Issued::Full`]) every sweep is [`Swept::all`], so a
    /// job sent before the twins leave copies them whole.
    pub fn sweep(&self, done: impl Fn(u64) -> Option<bool>) -> Swept {
        let (mut spans, all) = {
            let mut state = self.lock();
            if state.off {
                return Swept {
                    all: true,
                    spans: Vec::new(),
                };
            }
            self.settle(&mut state, &done);
            let mut spans = std::mem::take(&mut state.ended);
            spans.extend(state.in_flight.iter().map(|r| r.span.clone()));
            (spans, std::mem::take(&mut state.all))
        };
        // Joined unlocked: the title's reads do not wait on the sort.
        join(&mut spans);
        Swept { all, spans }
    }

    /// The spans of the reads in flight now, after the reads `done` says
    /// ended are moved to the ended (still listed for the twins' next
    /// sweep): what a kernel call may still write, so no page of them is
    /// write-protected (docs/shader-draw-form.md §12.4 step 67.11), the
    /// `OVERLAPPED` of each too, as the kernel writes its status there.
    /// `None` once tracking has stopped. Takes nothing a sweep would list.
    pub fn in_flight(&self, done: impl Fn(u64) -> Option<bool>) -> Option<Vec<Range<u64>>> {
        let mut state = self.lock();
        if state.off {
            return None;
        }
        self.settle(&mut state, &done);
        let overlapped = |r: &Read| {
            (r.overlapped != 0).then(|| r.overlapped..r.overlapped.saturating_add(OVERLAPPED_BYTES))
        };
        Some(
            state
                .in_flight
                .iter()
                .flat_map(|r| std::iter::once(r.span.clone()).chain(overlapped(r)))
                .collect(),
        )
    }

    /// The ended-list collapses since the last call, for
    /// `Hatch::TwinReadsCollapsed`.
    pub fn take_collapses(&self) -> u64 {
        self.collapses.swap(0, Ordering::Relaxed)
    }

    /// The unreadable `OVERLAPPED`s taken as ended since the last call,
    /// for `Hatch::TwinOverlappedUnreadable`.
    pub fn take_unreadable(&self) -> u64 {
        self.unreadable.swap(0, Ordering::Relaxed)
    }

    /// Moves every returned read that `done` says ended to the ended. A
    /// read whose call has not returned is never polled.
    fn settle(&self, state: &mut State, done: &impl Fn(u64) -> Option<bool>) {
        self.end_where(state, |r| {
            r.returned
                && done(r.overlapped).unwrap_or_else(|| {
                    self.unreadable.fetch_add(1, Ordering::Relaxed);
                    true
                })
        });
    }

    /// Moves every read `ended` picks to the ended.
    fn end_where(&self, state: &mut State, mut ended: impl FnMut(&Read) -> bool) {
        let mut at = 0;
        while at < state.in_flight.len() {
            if ended(&state.in_flight[at]) {
                let read = state.in_flight.swap_remove(at);
                self.end(state, read.span);
            } else {
                at += 1;
            }
        }
    }

    /// Keeps the span of a read that ended, for the next sweep.
    fn end(&self, state: &mut State, span: Range<u64>) {
        if !state.watching || state.all {
            return;
        }
        state.ended.push(span);
        if state.ended.len() < ENDED_MOST {
            return;
        }
        join(&mut state.ended);
        // Collapsed while still over half full, so a join runs at most once
        // per half the cap of pushes.
        if state.ended.len() > ENDED_MOST / 2 {
            state.ended.clear();
            state.all = true;
            self.collapses.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// A swept span list often holds one span.
#[allow(clippy::single_range_in_vec_init)]
#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = PAGE_BYTES;

    #[test]
    fn the_reads_in_flight_are_listed_without_taking_what_a_sweep_lists() {
        let reads = PendingReads::new(Arc::default());
        reads.watch_from_now();
        let Issued::Tracked(a) = reads.issue(PAGE, 8, 0, |_| Some(false)) else {
            panic!("tracked");
        };
        let Issued::Tracked(b) = reads.issue(4 * PAGE, 8, 0x40, |_| Some(false)) else {
            panic!("tracked");
        };
        reads.returned(a, false);
        reads.returned(b, true);
        assert_eq!(
            reads.in_flight(|_| Some(false)),
            Some(vec![4 * PAGE..5 * PAGE, 0x40..0x40 + OVERLAPPED_BYTES]),
            "its OVERLAPPED too"
        );
        // Ended now: no longer in flight, still swept once.
        assert_eq!(reads.in_flight(|_| Some(true)), Some(vec![]));
        assert_eq!(
            reads.sweep(|_| Some(true)).spans,
            [PAGE..2 * PAGE, 4 * PAGE..5 * PAGE]
        );
    }
    /// A synthetic buffer address.
    const AT: u64 = 0x10_0000;
    /// A synthetic `OVERLAPPED` address.
    const OVERLAPPED: u64 = 0x20_0000;

    fn reads() -> PendingReads {
        let reads = PendingReads::new(Arc::default());
        reads.watch_from_now();
        reads
    }

    fn never(_: u64) -> Option<bool> {
        Some(false)
    }

    fn always(_: u64) -> Option<bool> {
        Some(true)
    }

    fn untouched(_: u64) -> Option<bool> {
        panic!("a read whose call has not returned is polled")
    }

    fn tracked(issued: Issued) -> u64 {
        match issued {
            Issued::Tracked(id) => id,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_span_is_grown_to_whole_pages_and_saturates() {
        assert_eq!(span(AT + 0x10, 0x20), AT..AT + PAGE);
        assert_eq!(span(AT + PAGE - 1, 2), AT..AT + 2 * PAGE);
        assert_eq!(
            span(u64::MAX - 0x10, 0x100),
            u64::MAX - (PAGE - 1)..u64::MAX
        );
        let reads = reads();
        assert_eq!(reads.issue(AT, 0, 0, never), Issued::Nothing);
        assert_eq!(reads.issue(0, PAGE, 0, never), Issued::Nothing);
    }

    #[test]
    fn a_read_that_returns_ended_is_swept_once() {
        let reads = reads();
        let id = tracked(reads.issue(AT + 8, PAGE, 0, never));
        reads.returned(id, false);
        assert_eq!(reads.sweep(untouched).spans, [AT..AT + 2 * PAGE]);
        assert_eq!(reads.sweep(untouched), Swept::default());
    }

    #[test]
    fn a_pending_read_is_swept_until_a_sweep_sees_it_end() {
        let reads = reads();
        let id = tracked(reads.issue(AT, 2 * PAGE, OVERLAPPED, never));
        reads.returned(id, true);
        for _ in 0..3 {
            assert_eq!(reads.sweep(never).spans, [AT..AT + 2 * PAGE]);
        }
        let asked = |overlapped| {
            assert_eq!(overlapped, OVERLAPPED);
            Some(true)
        };
        assert_eq!(reads.sweep(asked).spans, [AT..AT + 2 * PAGE], "once more");
        assert_eq!(reads.sweep(always), Swept::default());
    }

    #[test]
    fn a_read_whose_call_has_not_returned_is_listed_and_not_polled() {
        let reads = reads();
        let id = tracked(reads.issue(AT, PAGE, OVERLAPPED, never));
        assert_eq!(reads.sweep(untouched).spans, [AT..AT + PAGE]);
        assert_eq!(reads.sweep(untouched).spans, [AT..AT + PAGE]);
        reads.returned(id, true);
        assert_eq!(reads.sweep(always).spans, [AT..AT + PAGE]);
        assert_eq!(reads.sweep(always), Swept::default());
    }

    #[test]
    fn before_a_watch_an_ended_read_is_dropped_and_one_in_flight_kept() {
        let reads = PendingReads::new(Arc::default());
        let ended = tracked(reads.issue(AT, PAGE, 0, never));
        let flying = tracked(reads.issue(AT + 8 * PAGE, PAGE, OVERLAPPED, never));
        reads.returned(ended, false);
        reads.returned(flying, true);
        reads.watch_from_now();
        assert_eq!(reads.sweep(always).spans, [AT + 8 * PAGE..AT + 9 * PAGE]);
        assert_eq!(reads.sweep(always), Swept::default());
    }

    #[test]
    fn ended_spans_join_and_past_the_cap_collapse_once() {
        let reads = reads();
        for page in [0, 1, 3] {
            let id = tracked(reads.issue(AT + page * PAGE, PAGE, 0, never));
            reads.returned(id, false);
        }
        assert_eq!(
            reads.sweep(never).spans,
            [AT..AT + 2 * PAGE, AT + 3 * PAGE..AT + 4 * PAGE]
        );
        // Every other page, so no two join.
        for n in 0..ENDED_MOST as u64 {
            let id = tracked(reads.issue(AT + 2 * n * PAGE, PAGE, 0, never));
            reads.returned(id, false);
        }
        let swept = reads.sweep(never);
        assert!(swept.all);
        assert!(swept.spans.len() < ENDED_MOST / 2, "{}", swept.spans.len());
        assert_eq!(reads.take_collapses(), 1);
        assert_eq!(reads.take_collapses(), 0, "taken once");
        assert!(!reads.sweep(never).all, "said once");
    }

    #[test]
    fn spans_that_join_below_the_cap_do_not_collapse() {
        let reads = reads();
        for n in 0..2 * ENDED_MOST as u64 {
            let id = tracked(reads.issue(AT + n * PAGE, PAGE, 0, never));
            reads.returned(id, false);
        }
        let swept = reads.sweep(never);
        assert!(!swept.all);
        assert_eq!(swept.spans, [AT..AT + 2 * ENDED_MOST as u64 * PAGE]);
        assert_eq!(reads.take_collapses(), 0);
    }

    #[test]
    fn at_the_cap_an_issue_settles_ended_reads_or_is_full() {
        let reads = reads();
        let ids: Vec<u64> = (0..READS_MOST as u64)
            .map(|n| tracked(reads.issue(AT + n * PAGE, PAGE, OVERLAPPED + n, never)))
            .collect();
        for &id in &ids {
            reads.returned(id, true);
        }
        let first = OVERLAPPED;
        tracked(reads.issue(AT, PAGE, 0, |o| Some(o == first)));
        assert_eq!(reads.issue(AT, PAGE, 0, never), Issued::Full);
        assert_eq!(reads.issue(AT, PAGE, 0, always), Issued::Nothing, "off");
    }

    #[test]
    fn reads_chained_on_one_overlapped_never_fill_the_list() {
        let counts = Arc::new(TwinCounts::default());
        let reads = PendingReads::new(counts.clone());
        reads.watch_from_now();
        for n in 0..2 * READS_MOST as u64 {
            let id = tracked(reads.issue(AT + n * PAGE, PAGE, OVERLAPPED, never));
            reads.returned(id, true);
        }
        assert_eq!(counts.seen().most_reads_in_flight, 1);
        let last = AT + (2 * READS_MOST as u64 - 1) * PAGE;
        let swept = reads.sweep(never);
        assert_eq!(swept.spans.len(), 1, "the chain's ended spans, joined");
        assert_eq!(swept.spans[0], AT..last + PAGE);
        assert_eq!(reads.sweep(never).spans, [last..last + PAGE], "in flight");
    }

    #[test]
    fn before_a_watch_ended_reads_leave_at_each_issue() {
        let counts = Arc::new(TwinCounts::default());
        let reads = PendingReads::new(counts.clone());
        for n in 0..2 * READS_MOST as u64 {
            let id = tracked(reads.issue(AT, PAGE, OVERLAPPED + 8 * n, always));
            reads.returned(id, true);
        }
        assert_eq!(counts.seen().most_reads_in_flight, 1);
    }

    #[test]
    fn once_full_every_sweep_lists_everything() {
        let reads = reads();
        for n in 0..READS_MOST as u64 {
            let id = tracked(reads.issue(AT, PAGE, OVERLAPPED + 8 * n, never));
            reads.returned(id, true);
        }
        assert_eq!(reads.issue(AT, PAGE, 0, never), Issued::Full);
        for _ in 0..2 {
            assert_eq!(
                reads.sweep(never),
                Swept {
                    all: true,
                    spans: Vec::new()
                }
            );
        }
    }

    #[test]
    fn an_unreadable_overlapped_is_ended_and_counted() {
        let reads = reads();
        let id = tracked(reads.issue(AT, PAGE, OVERLAPPED, never));
        reads.returned(id, true);
        assert_eq!(reads.sweep(|_| None).spans, [AT..AT + PAGE]);
        assert_eq!(reads.sweep(never), Swept::default());
        assert_eq!(reads.take_unreadable(), 1);
        assert_eq!(reads.take_unreadable(), 0, "taken once");
    }

    #[test]
    fn an_unknown_id_changes_nothing_and_a_shared_overlapped_ends_both() {
        let reads = reads();
        let a = tracked(reads.issue(AT, PAGE, OVERLAPPED, never));
        let b = tracked(reads.issue(AT + 4 * PAGE, PAGE, OVERLAPPED, never));
        reads.returned(a, true);
        reads.returned(b, true);
        reads.returned(b + 100, false);
        let spans = [AT..AT + PAGE, AT + 4 * PAGE..AT + 5 * PAGE];
        assert_eq!(reads.sweep(never).spans, spans);
        assert_eq!(reads.sweep(always).spans, spans);
        assert_eq!(reads.sweep(always), Swept::default());
    }

    #[test]
    fn the_part_of_the_spans_in_a_range_is_clipped() {
        let swept = Swept {
            all: false,
            spans: vec![
                AT..AT + 2 * PAGE,
                AT + 4 * PAGE..AT + 6 * PAGE,
                AT + 9 * PAGE..AT + 10 * PAGE,
            ],
        };
        assert_eq!(
            swept.within(AT + PAGE..AT + 5 * PAGE),
            [AT + PAGE..AT + 2 * PAGE, AT + 4 * PAGE..AT + 5 * PAGE]
        );
        assert_eq!(swept.within(AT + 2 * PAGE..AT + 4 * PAGE), []);
        let all = Swept {
            all: true,
            ..Swept::default()
        };
        assert_eq!(all.within(AT..AT + PAGE), [AT..AT + PAGE]);
    }

    #[test]
    fn issued_reads_are_counted_with_the_most_in_flight() {
        let counts = Arc::new(TwinCounts::default());
        let reads = PendingReads::new(counts.clone());
        let a = tracked(reads.issue(AT, PAGE, 0, never));
        tracked(reads.issue(AT, PAGE, 0, never));
        reads.returned(a, false);
        tracked(reads.issue(AT, PAGE, 0, never));
        let seen = counts.seen();
        assert_eq!((seen.reads, seen.most_reads_in_flight), (3, 2));
    }
}
