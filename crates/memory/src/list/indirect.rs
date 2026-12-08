//! Indirect dispatch arguments, read in command order (compute replay plan
//! §3.3, §4, steps C6 and C7).
//!
//! An indirect mesh or compute dispatch (slot 61) takes its group counts
//! x, y, z from the title's memory. When its list is executed the queue
//! finds where they lie and what marked their buffer as one the title's
//! GPU may write ([`Argument`]); replay reads them when it reaches the
//! dispatch, after the work before it, through the host.
//!
//! Whether those bytes are the ones the title's GPU would read is
//! [`Written`]'s rule. Replay follows the buffer barrier records in
//! command order: a buffer is open while its last record gives it
//! unordered access. A dispatch replay refuses while a buffer is open
//! leaves that buffer stale (its writes, if any, never landed) until a
//! record opens it again, and so does a list call replay never saw (the
//! list's mark), or a made dispatch a wave of which stopped (plan §3.3:
//! its writes are cut short) for each open buffer it may write, by the
//! refused dispatch's rule below, once the host has read its stops; a made
//! dispatch with no stop leaves it fresh, and the host
//! waits for it before the read. A buffer no record opened, or one marked
//! by a list copy (which the queue makes on the CPU before replay, out of
//! order), is not ordered at all.
//!
//! A refused dispatch stales only what it may write ([`Writes`],
//! docs/shader-draw-form.md §12.4 step 18): the open buffers its root
//! tables' writable views name when its tables were read and its program
//! reaches no descriptor past them, every open buffer otherwise (a mark,
//! tables not read, a heap record past those read). A
//! group-shared program's refused dispatch (its waves share LDS: a cull
//! pass that writes part of what it names) stales nothing: each later
//! read of a buffer it named while open is [`Freshness::Partial`], counted
//! `Hatch::ComputePartialWriter` until the group form is replayed (compute
//! replay plan C8). That is [`Writes::Partly`], for a program the owner
//! named a partial writer whose writes its tables name. One the owner
//! named whose writes nothing names is [`Writes::Skipped`] (§12.4 step
//! 28): taken to have written nothing, each such dispatch counted
//! `Hatch::GroupSharedPassSkipped`.

use super::barrier::{BufferEntry, ACCESS_UNORDERED_ACCESS};
use super::replay::Unresolved;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

/// What had marked an indirect argument's buffer as one the title's GPU
/// may write when its list was executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writer {
    /// Nothing: no buffer barrier gave it unordered access and no copy from
    /// such a buffer landed in it. Its bytes are the CPU's.
    Cpu,
    /// Only buffer barrier records that gave it unordered access.
    Barrier,
    /// A list copy from a GPU-written buffer, with or without a barrier.
    Copy,
    /// Only buffer barrier records, but no writable view read from a
    /// dispatch's root table overlaps the argument's bytes
    /// (docs/shader-draw-form.md §12.4 steps 18 and 19): read as the CPU's
    /// whatever replay saw of its buffer (`Hatch::ComputeIndirectAssumed`,
    /// `Hatch::MeshIndirectAssumed`). Work whose writes are not known
    /// stales the buffer but is not taken to reach these bytes; such a read
    /// is counted again (`Hatch::IndirectUnseenPastUnknown`,
    /// [`Written::unseen_past_unknown`]).
    Unseen,
}

/// Where an indirect dispatch's three group counts lie, as the queue found
/// them when its list was executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Argument {
    /// The title address of the x count; y and z follow.
    pub at: u64,
    /// The title address of the arguments buffer: the address its buffer
    /// barrier records name ([`BufferEntry::address`]).
    pub buffer: u64,
    /// What had marked the buffer GPU-written.
    pub writer: Writer,
}

/// Whether replay may read an [`Argument`]'s bytes, and when.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freshness {
    /// The CPU writes it: read it now.
    Cpu,
    /// Every dispatch replayed while its buffer was open was made: read it
    /// once the host's work so far has run.
    Fresh,
    /// As [`Freshness::Fresh`], but a refused dispatch of a group-shared
    /// program named it while it was open: read it as a fresh one, and
    /// count the read `Hatch::ComputePartialWriter`.
    Partial,
    /// A dispatch replay refused while its buffer was open: what it would
    /// have written never landed.
    Stale,
    /// Its writes are not ordered with replay: a copy marked it, or no
    /// buffer barrier replay followed opened it.
    Unordered,
}

/// The buffers open when a dispatch ran, each with its opening.
type Openings = Vec<(u64, u64)>;

/// A made dispatch whose stops the host has not read yet.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Unchecked {
    /// Its compute program.
    program: Option<usize>,
    /// The open buffers it may have written, each with its opening.
    open: Openings,
    /// Its writes are not known ([`Writes::Unknown`]): a stop leaves what
    /// it kept stale by unknown work.
    unknown: bool,
}

/// What replay knows of one buffer from its barrier records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Opened {
    /// Its last record gives it unordered access.
    open: bool,
    /// A dispatch was refused while it was open, since it was last opened.
    stale: bool,
    /// Work whose writes are not known left it stale, since it was last
    /// opened: a mark, a refused dispatch of [`Writes::Unknown`], a made
    /// dispatch of unknown writes whose wave stopped, or work before its
    /// first record. Kept only to count the reads of
    /// [`Written::unseen_past_unknown`].
    unknown_stale: bool,
    /// A refused dispatch of a group-shared program named it while it was
    /// open, since it was last opened ([`Writes::Partly`]).
    partial: bool,
    /// The work that first left it stale since it was last opened, kept
    /// with `stale` and cleared with it (docs/shader-draw-form.md §12.4
    /// step 34): what to serve first so a read of it is fresh.
    first_staler: Option<Staler>,
    /// How many times a record opened it: a made dispatch's stops, read
    /// later, reach only the opening it ran in.
    opening: u64,
}

impl Opened {
    /// Left stale by `staler`: its first staler unless one is kept.
    fn mark_stale(&mut self, staler: Staler) {
        self.stale = true;
        self.first_staler.get_or_insert(staler);
    }
}

/// The buffers the title's GPU has opened for unordered access, as replay
/// follows them, and which of them a refused dispatch left stale. One is
/// kept per replayer, across its executes: a buffer's bytes outlast the
/// list that wrote them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Written {
    /// Each buffer a barrier record named, by title address.
    buffers: BTreeMap<u64, Opened>,
    /// The addresses of the buffers in `buffers` that are open, so a
    /// dispatch visits only those, not every buffer named this run.
    open: BTreeSet<u64>,
    /// The addresses in `open` of the buffers that work whose writes are
    /// not known has not left stale since they were last opened: all that
    /// a refusal of [`Writes::Unknown`] changes, so it visits only those,
    /// not every open buffer (§12.4 step 20).
    open_not_unknown_stale: BTreeSet<u64>,
    /// A barrier call was not recorded, or its records not kept: which
    /// buffers it opened is unknown for the rest of the run.
    lost: bool,
    /// Each made dispatch whose stops the host has not read yet, in order.
    unchecked: Vec<Unchecked>,
    /// The most buffers open at once so far.
    open_most: usize,
    /// Refusals of [`Writes::Unknown`] so far.
    refused_unknown: u64,
    /// Refusals of [`Writes::Named`] or [`Writes::Partly`] so far.
    refused_named: u64,
}

/// What [`Written`] follows, for the run's measure line
/// (docs/shader-draw-form.md §12.4 step 20): each a running total or a
/// set's length, so reading them walks nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WrittenCounts {
    /// Buffers open now.
    pub open: usize,
    /// The most buffers open at once so far.
    pub open_most: usize,
    /// Refused dispatches and unrecorded list calls whose writes were not
    /// known ([`Writes::Unknown`]).
    pub refused_unknown: u64,
    /// Refused dispatches whose writes their tables named, whole or in
    /// part ([`Writes::Named`], [`Writes::Partly`]).
    pub refused_named: u64,
}

impl fmt::Display for WrittenCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "buffers open {} (most {}), refusals of unknown writes {} of named writes {}",
            self.open, self.open_most, self.refused_unknown, self.refused_named
        )
    }
}

impl Written {
    /// Follows one buffer barrier record. A record that gives unordered
    /// access after it opens its buffer, unless it was open already; one
    /// that does not closes it, and its staleness stays. A buffer first
    /// seen open before the record may have been written by work replay
    /// did not follow, so it is stale.
    pub fn barrier(&mut self, entry: BufferEntry) {
        let [before, after] = entry.access.map(|a| a & ACCESS_UNORDERED_ACCESS != 0);
        let known = self.buffers.get(&entry.address).copied();
        let state = match (known, after) {
            (None, after) => Opened {
                open: after,
                stale: before,
                unknown_stale: before,
                partial: false,
                first_staler: before.then_some((None, StaledBy::BeforeFirstRecord)),
                opening: 0,
            },
            (Some(was), true) if was.open => was,
            (Some(was), true) => Opened {
                open: true,
                stale: false,
                unknown_stale: false,
                partial: false,
                first_staler: None,
                opening: was.opening + 1,
            },
            (Some(was), false) => Opened { open: false, ..was },
        };
        match state.open {
            true => self.open.insert(entry.address),
            false => self.open.remove(&entry.address),
        };
        self.open_most = self.open_most.max(self.open.len());
        match state.open && !state.unknown_stale {
            true => self.open_not_unknown_stale.insert(entry.address),
            false => self.open_not_unknown_stale.remove(&entry.address),
        };
        self.buffers.insert(entry.address, state);
    }

    /// What it follows so far, for the run's measure line.
    pub fn counts(&self) -> WrittenCounts {
        WrittenCounts {
            open: self.open.len(),
            open_most: self.open_most,
            refused_unknown: self.refused_unknown,
            refused_named: self.refused_named,
        }
    }

    /// Whether a buffer is open: whether a refusal of unknown writes
    /// stales anything.
    pub fn any_open(&self) -> bool {
        !self.open.is_empty()
    }

    /// A barrier call that was not recorded, or whose records were not
    /// kept: every buffer is unordered for the rest of the run.
    pub fn lose(&mut self) {
        self.lost = true;
    }

    /// One dispatch of `program` was made, and may write `writes`: it is
    /// kept, with the open buffers it may write, until its stops are read
    /// ([`Self::stops_read`]). A stopped wave writes part of what its
    /// program may, so the rule of a refused dispatch holds (§12.4 step
    /// 29): [`Writes::Named`] keeps only the open buffers it names, and
    /// [`Writes::Unknown`] every open buffer. [`Writes::Partly`] and
    /// [`Writes::Skipped`] are a group-shared program's, which is never
    /// made; they are kept as unknown.
    pub fn made(&mut self, program: Option<usize>, writes: &Writes) {
        let named = match writes {
            Writes::Named(named) => Some(named),
            Writes::Unknown | Writes::Partly(_) | Writes::Skipped => None,
        };
        let buffers = &self.buffers;
        let open = self.open.iter();
        let open = open.filter(|address| named.map_or(true, |named| named.contains(address)));
        let open = open.filter_map(|&address| Some((address, buffers.get(&address)?.opening)));
        self.unchecked.push(Unchecked {
            program,
            open: open.collect(),
            unknown: named.is_none(),
        });
    }

    /// One dispatch, or a list call replay never saw, was refused, and may
    /// have written `writes`: each open buffer it may have written whole is
    /// left stale, with `staler` (its program and reason) its first staler
    /// unless one is kept already, and each it named in part is marked
    /// partial. Returns,
    /// lowest first, each open buffer [`Writes::Named`] names, whether it
    /// was stale already or not, so a host can name each writer of a
    /// buffer; for [`Writes::Unknown`], only each open buffer it newly left
    /// stale by work whose writes are not known: one it left so already is
    /// not visited, for marking it again changes nothing.
    pub fn refused(&mut self, writes: &Writes, staler: Staler) -> Vec<u64> {
        match writes {
            Writes::Unknown => self.refused_unknown += 1,
            Writes::Named(_) | Writes::Partly(_) => self.refused_named += 1,
            Writes::Skipped => {}
        }
        match writes {
            Writes::Unknown => self.stale_unknown(staler),
            Writes::Named(named) => self.stale_named(named, staler),
            Writes::Partly(named) => {
                for address in named.iter().filter(|address| self.open.contains(address)) {
                    if let Some(opened) = self.buffers.get_mut(address) {
                        opened.partial = true;
                    }
                }
                Vec::new()
            }
            Writes::Skipped => Vec::new(),
        }
    }

    /// [`Self::refused`] for [`Writes::Unknown`]: every open buffer is
    /// stale, and each not already so by unknown work is returned. Only
    /// tests read the list; replay drops it, and it holds only the buffers
    /// newly staled, not every open one.
    fn stale_unknown(&mut self, staler: Staler) -> Vec<u64> {
        let newly = std::mem::take(&mut self.open_not_unknown_stale);
        for address in &newly {
            if let Some(opened) = self.buffers.get_mut(address) {
                opened.mark_stale(staler);
                opened.unknown_stale = true;
            }
        }
        newly.into_iter().collect()
    }

    /// [`Self::refused`] for [`Writes::Named`]: each open buffer `named`
    /// holds is stale.
    fn stale_named(&mut self, named: &[u64], staler: Staler) -> Vec<u64> {
        let mut whole: Vec<u64> = named
            .iter()
            .copied()
            .filter(|address| self.open.contains(address))
            .collect();
        whole.retain(|address| {
            let Some(opened) = self.buffers.get_mut(address) else {
                return false;
            };
            opened.mark_stale(staler);
            true
        });
        whole.sort_unstable();
        whole.dedup();
        whole
    }

    /// The host has read the stops of every dispatch made since it last
    /// read them: `stopped` says, in the order they were made, whether a
    /// wave of each stopped. A stopped one leaves each open buffer it was
    /// kept with ([`Self::made`]) stale, unless a record has opened it
    /// again since; by unknown work only when its writes are not known. A
    /// dispatch `stopped` does not reach is taken to have stopped: its
    /// stops are unknown. Returns each buffer a stopped one left stale,
    /// with its program and whether it was kept as unknown, in the order
    /// they were made.
    pub fn stops_read(&mut self, stopped: &[bool]) -> Vec<(u64, Staler)> {
        let mut staled = Vec::new();
        let unchecked = std::mem::take(&mut self.unchecked);
        for (n, dispatch) in unchecked.into_iter().enumerate() {
            if !stopped.get(n).copied().unwrap_or(true) {
                continue;
            }
            for (address, opening) in dispatch.open {
                let opened = self.buffers.get_mut(&address);
                if let Some(opened) = opened.filter(|opened| opened.opening == opening) {
                    let by = StaledBy::Stopped {
                        writes_unknown: dispatch.unknown,
                    };
                    opened.mark_stale((dispatch.program, by));
                    if dispatch.unknown {
                        opened.unknown_stale = true;
                        self.open_not_unknown_stale.remove(&address);
                    }
                    staled.push((address, (dispatch.program, by)));
                }
            }
        }
        staled
    }

    /// Whether `argument`'s bytes may be read, and when.
    pub fn freshness(&self, argument: &Argument) -> Freshness {
        match argument.writer {
            Writer::Cpu => Freshness::Cpu,
            Writer::Copy => Freshness::Unordered,
            Writer::Barrier | Writer::Unseen if self.lost => Freshness::Unordered,
            Writer::Unseen => Freshness::Cpu,
            Writer::Barrier => match self.buffers.get(&argument.buffer) {
                None => Freshness::Unordered,
                Some(opened) if opened.stale => Freshness::Stale,
                Some(opened) if opened.partial => Freshness::Partial,
                Some(_) => Freshness::Fresh,
            },
        }
    }

    /// The work that first left the buffer at title address `buffer` stale
    /// since it was last opened, `None` while it is not stale
    /// (docs/shader-draw-form.md §12.4 step 34).
    pub fn first_staler(&self, buffer: u64) -> Option<Staler> {
        self.buffers
            .get(&buffer)
            .and_then(|opened| opened.first_staler)
    }

    /// Whether `argument` is read as the CPU's ([`Writer::Unseen`]) from a
    /// buffer that work whose writes are not known left stale since it was
    /// last opened: that work may have written it through a view the host
    /// never read (a mark, heap records a program reaches past those read,
    /// tables not read). Such a read is counted, not refused (§12.4 step 19).
    pub fn unseen_past_unknown(&self, argument: &Argument) -> bool {
        argument.writer == Writer::Unseen
            && !self.lost
            && self
                .buffers
                .get(&argument.buffer)
                .is_some_and(|opened| opened.unknown_stale)
    }
}

/// What a refused dispatch may have written (docs/shader-draw-form.md
/// §12.4 step 18).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Writes {
    /// Not known: it came after a mark, its tables were not read whole, or
    /// its program may reach a descriptor the queue does not read. Every
    /// open buffer may have been written.
    Unknown,
    /// Only the buffers at these title addresses, which the writable views
    /// in its root tables overlap.
    Named(Vec<u64>),
    /// Part of the buffers at these title addresses: its program is
    /// group-shared (its waves share LDS), a cull pass that writes only
    /// some of what it names. They are not left stale; each read of one
    /// is [`Freshness::Partial`].
    Partly(Vec<u64>),
    /// Not known, but its program is group-shared and the owner named it a
    /// partial writer: taken to have written nothing, so it stales and
    /// marks nothing (docs/shader-draw-form.md §12.4 step 28). Replay
    /// counts each such dispatch `Hatch::GroupSharedPassSkipped`.
    Skipped,
}

/// How many distinct writers a run each buffer is logged as left stale
/// by: enough to name every writer of a buffer across a few frames, few
/// enough that no frame's work floods the log.
pub const STALINGS_LOGGED_EACH_BUFFER: usize = 32;

/// What left a buffer stale: the compute program bound (`None`: none, or
/// a list call replay never saw), and how its dispatch did ([`StaledBy`]).
pub type Staler = (Option<usize>, StaledBy);

/// How a dispatch that left a buffer stale did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaledBy {
    /// It was refused for this reason.
    Refused(Unresolved),
    /// It was made, and a wave of it stopped; `writes_unknown` when it was
    /// kept as unknown ([`Written::made`]), so it staled every open
    /// buffer, not only those its writes name. A run's log tells the two
    /// apart (docs/shader-draw-form.md §12.4 step 33).
    Stopped { writes_unknown: bool },
    /// Work replay did not follow, before the buffer's first record, which
    /// found it open already ([`Written::barrier`]).
    BeforeFirstRecord,
}

impl StaledBy {
    /// How many kinds [`Self::kind`] numbers.
    pub const KINDS: usize = Unresolved::COUNT + 3;

    /// Its kind's number, below [`Self::KINDS`]: a refusal's reason, then
    /// a stop of named writes, of unknown writes, and work before the
    /// first record, so a run's counts can be kept in an array.
    pub fn kind(self) -> usize {
        match self {
            Self::Refused(why) => why as usize,
            Self::Stopped {
                writes_unknown: false,
            } => Unresolved::COUNT,
            Self::Stopped {
                writes_unknown: true,
            } => Unresolved::COUNT + 1,
            Self::BeforeFirstRecord => Unresolved::COUNT + 2,
        }
    }

    /// Every kind, in [`Self::kind`]'s order.
    pub fn all() -> impl Iterator<Item = StaledBy> {
        let stops = [false, true].map(|writes_unknown| Self::Stopped { writes_unknown });
        Unresolved::ALL
            .into_iter()
            .map(Self::Refused)
            .chain(stops)
            .chain([Self::BeforeFirstRecord])
    }
}

impl fmt::Display for StaledBy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(why) => write!(f, "{why:?}"),
            Self::Stopped {
                writes_unknown: false,
            } => write!(f, "stopped"),
            Self::Stopped {
                writes_unknown: true,
            } => write!(f, "stopped, writes unknown"),
            Self::BeforeFirstRecord => write!(f, "before its first record"),
        }
    }
}

/// The writers each buffer was logged as left stale by, so that a host
/// logs each buffer's first [`STALINGS_LOGGED_EACH_BUFFER`] distinct
/// writers, each once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstStalings(BTreeMap<u64, Vec<Staler>>);

impl FirstStalings {
    /// Takes a log slot for `buffer` left stale by `staler`: `true` the
    /// first time that writer stales it, while its first
    /// [`STALINGS_LOGGED_EACH_BUFFER`] are not all taken.
    pub fn take(&mut self, buffer: u64, staler: Staler) -> bool {
        let logged = self.0.entry(buffer).or_default();
        let first = logged.len() < STALINGS_LOGGED_EACH_BUFFER && !logged.contains(&staler);
        if first {
            logged.push(staler);
        }
        first
    }
}

/// How many distinct writers whose writes are not known a run logs as
/// staling every open buffer: each (program, reason) pair is one. A bound
/// so that new programs late in a run cannot flood the log.
pub const UNKNOWN_WRITERS_LOGGED: usize = 256;

/// The writers of unknown writes logged as staling every open buffer, so
/// that a host logs each of its first [`UNKNOWN_WRITERS_LOGGED`] once
/// (docs/shader-draw-form.md §12.4 step 20). A set, not a list: it is
/// asked once per such refusal, thousands of times a frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstUnknownWriters(HashSet<(Option<usize>, Unresolved)>);

impl FirstUnknownWriters {
    /// Takes a log slot for compute `program` refused as `why` with
    /// unknown writes: `true` the first time, while the first
    /// [`UNKNOWN_WRITERS_LOGGED`] are not all taken.
    pub fn take(&mut self, program: Option<usize>, why: Unresolved) -> bool {
        self.0.len() < UNKNOWN_WRITERS_LOGGED && self.0.insert((program, why))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The program and reason the tests' refusals are made under.
    const REFUSER: Staler = (Some(9), StaledBy::Refused(Unresolved::ComputeUndescribed));
    /// A stop of a dispatch kept with the buffers its writes name.
    const NAMED: StaledBy = StaledBy::Stopped {
        writes_unknown: false,
    };
    /// A stop of a dispatch kept as unknown.
    const UNKNOWN: StaledBy = StaledBy::Stopped {
        writes_unknown: true,
    };

    #[test]
    fn a_stop_says_whether_its_writes_were_unknown() {
        assert_eq!(NAMED.to_string(), "stopped");
        assert_eq!(UNKNOWN.to_string(), "stopped, writes unknown");
        let refused = StaledBy::Refused(Unresolved::ComputeUndescribed);
        assert_eq!(refused.to_string(), "ComputeUndescribed");
        let before = StaledBy::BeforeFirstRecord;
        assert_eq!(before.to_string(), "before its first record");
    }

    #[test]
    fn each_kind_of_staler_has_its_own_number_in_order() {
        let kinds: Vec<usize> = StaledBy::all().map(StaledBy::kind).collect();
        assert_eq!(kinds, (0..StaledBy::KINDS).collect::<Vec<_>>());
        assert_eq!(
            StaledBy::Refused(Unresolved::Marked).kind(),
            Unresolved::Marked as usize
        );
    }

    #[test]
    fn a_buffer_keeps_the_first_work_that_left_it_stale_until_it_is_opened_again() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert_eq!(written.first_staler(BUFFER), None, "fresh");
        // A refusal of unknown writes is the first staler of each open
        // buffer.
        let unknown = (None, StaledBy::Refused(Unresolved::Marked));
        written.refused(&Writes::Unknown, unknown);
        assert_eq!(written.first_staler(BUFFER), Some(unknown));
        assert_eq!(written.first_staler(OTHER), Some(unknown));
        // A later named refusal, or a stop, does not replace it.
        written.refused(&Writes::Named(vec![BUFFER]), REFUSER);
        written.made(Some(3), &Writes::Named(vec![BUFFER]));
        written.stops_read(&[true]);
        assert_eq!(written.first_staler(BUFFER), Some(unknown));
        // Closed, it is kept; opened again, it is cleared, and the next
        // staler is kept.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(written.first_staler(BUFFER), Some(unknown));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(written.first_staler(BUFFER), None);
        written.refused(&Writes::Named(vec![BUFFER]), REFUSER);
        assert_eq!(written.first_staler(BUFFER), Some(REFUSER));
        // A stop of unknown writes, first after a reopening.
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.barrier(record(OTHER, INDIRECT, UAV));
        written.made(Some(3), &Writes::Unknown);
        written.stops_read(&[true]);
        assert_eq!(written.first_staler(OTHER), Some((Some(3), UNKNOWN)));
        // First seen open: work before its first record.
        written.barrier(record(0x10, UAV, UAV));
        let before = (None, StaledBy::BeforeFirstRecord);
        assert_eq!(written.first_staler(0x10), Some(before));
        assert_eq!(written.first_staler(0x20), None, "never seen");
    }

    const BUFFER: u64 = 0xd659_c000;
    const OTHER: u64 = 0xd659_d000;
    /// The indirect argument access the title closes a buffer to (the
    /// public enum's value, recalled).
    const INDIRECT: u32 = 0x200;
    const UAV: u32 = ACCESS_UNORDERED_ACCESS;

    fn record(address: u64, before: u32, after: u32) -> BufferEntry {
        BufferEntry {
            address,
            access: [before, after],
        }
    }

    fn argument(buffer: u64, writer: Writer) -> Argument {
        Argument {
            at: buffer + 0x20,
            buffer,
            writer,
        }
    }

    fn of(written: &Written, buffer: u64) -> Freshness {
        written.freshness(&argument(buffer, Writer::Barrier))
    }

    #[test]
    fn the_writer_decides_first() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(
            written.freshness(&argument(BUFFER, Writer::Cpu)),
            Freshness::Cpu,
            "an unmarked buffer is the CPU's, whatever replay saw"
        );
        written.barrier(record(OTHER, 0, UAV));
        assert_eq!(
            written.freshness(&argument(OTHER, Writer::Copy)),
            Freshness::Unordered,
            "a copy landed out of order"
        );
        assert_eq!(of(&Written::default(), BUFFER), Freshness::Unordered);
    }

    #[test]
    fn a_buffer_is_fresh_while_every_dispatch_in_its_opening_was_made() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh, "nothing ran yet");
        written.made(None, &Writes::Unknown);
        written.barrier(record(BUFFER, UAV, UAV));
        written.made(None, &Writes::Unknown);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Closed, a refused dispatch writes nothing there.
        written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn a_refused_dispatch_leaves_every_open_buffer_stale_until_reopened() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, INDIRECT));
        written.made(None, &Writes::Unknown);
        written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Fresh, "it was closed");
        // An unordered access barrier between writes does not reopen it.
        written.barrier(record(BUFFER, UAV, UAV));
        written.made(None, &Writes::Unknown);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Stale, "closing keeps it");
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh, "opened again");
    }

    #[test]
    fn a_made_dispatch_that_stopped_leaves_the_buffers_open_for_it_stale() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        written.made(None, &Writes::Unknown);
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.made(None, &Writes::Unknown);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh, "not read yet");
        // Only the second stopped: OTHER was closed by then.
        written.stops_read(&[false, true]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        // Read once: a later read reaches no earlier dispatch.
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.stops_read(&[true]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh, "opened again");
        // Opened again after the dispatch ran: its stop is the old
        // opening's.
        written.made(None, &Writes::Unknown);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.stops_read(&[true]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Stops not given are unknown: taken as stopped.
        written.made(None, &Writes::Unknown);
        written.stops_read(&[]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
    }

    #[test]
    fn a_stopped_made_dispatch_stales_only_the_open_buffers_it_may_write() {
        let both_open = || {
            let mut written = Written::default();
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, UAV));
            written
        };
        // Its writes named: only the open buffer named, and not by
        // unknown work.
        let mut written = both_open();
        written.made(Some(1), &Writes::Named(vec![OTHER, 0x10]));
        assert_eq!(written.stops_read(&[true]), [(OTHER, (Some(1), NAMED))]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
        assert!(!written.unseen_past_unknown(&argument(OTHER, Writer::Unseen)));
        assert_eq!(written.refused(&Writes::Unknown, REFUSER), [BUFFER, OTHER]);
        // Naming no buffer: nothing.
        let mut written = both_open();
        written.made(Some(1), &Writes::Named(Vec::new()));
        assert!(written.stops_read(&[true]).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        // Its stops not given: taken as stopped, still only what it names.
        let mut written = both_open();
        written.made(Some(1), &Writes::Named(vec![OTHER]));
        assert_eq!(written.stops_read(&[]), [(OTHER, (Some(1), NAMED))]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Its writes not known, or a group-shared program's: every open
        // buffer, by unknown work.
        for writes in [
            Writes::Unknown,
            Writes::Partly(vec![OTHER]),
            Writes::Skipped,
        ] {
            let mut written = both_open();
            written.made(Some(1), &writes);
            let staled = [(BUFFER, (Some(1), UNKNOWN)), (OTHER, (Some(1), UNKNOWN))];
            assert_eq!(written.stops_read(&[true]), staled, "{writes:?}");
            assert!(written.unseen_past_unknown(&argument(OTHER, Writer::Unseen)));
            assert!(
                written.refused(&Writes::Unknown, REFUSER).is_empty(),
                "{writes:?}"
            );
        }
    }

    #[test]
    fn a_buffer_first_seen_open_is_stale() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        let mut written = Written::default();
        written.barrier(record(BUFFER, UAV, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
    }

    #[test]
    fn a_lost_barrier_call_leaves_every_marked_buffer_unordered() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.lose();
        assert_eq!(of(&written, BUFFER), Freshness::Unordered);
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Unordered, "for good");
        assert_eq!(
            written.freshness(&argument(BUFFER, Writer::Cpu)),
            Freshness::Cpu
        );
    }

    #[test]
    fn a_refused_dispatch_naming_one_buffer_leaves_another_open_one_fresh() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        let staled = written.refused(&Writes::Named(vec![OTHER]), REFUSER);
        assert_eq!(staled, [OTHER]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
        // Named again: already stale, still shown, so each writer is.
        assert_eq!(
            written.refused(&Writes::Named(vec![OTHER, OTHER]), REFUSER),
            [OTHER]
        );
        // A closed buffer it names is not written.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert!(written
            .refused(&Writes::Named(vec![BUFFER]), REFUSER)
            .is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // A buffer no record named is not followed at all.
        assert!(written
            .refused(&Writes::Named(vec![0x10]), REFUSER)
            .is_empty());
    }

    #[test]
    fn a_refused_dispatch_whose_writes_are_unknown_stales_every_open_buffer() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        let staled = written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(staled, [BUFFER, OTHER]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
    }

    #[test]
    fn a_skipped_pass_leaves_every_open_buffer_fresh_and_counts_no_refusal() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert!(written.refused(&Writes::Skipped, REFUSER).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        let counts = written.counts();
        assert_eq!((counts.refused_unknown, counts.refused_named), (0, 0));
    }

    #[test]
    fn a_partial_writer_leaves_its_buffer_read_as_partial_until_reopened() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert!(written
            .refused(&Writes::Partly(vec![BUFFER]), REFUSER)
            .is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Partial);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        // Closing keeps it; opening again forgets it.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Partial);
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Stale wins over partial.
        written.refused(&Writes::Partly(vec![BUFFER]), REFUSER);
        written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        // Named while closed: nothing.
        let mut closed = Written::default();
        closed.barrier(record(BUFFER, 0, INDIRECT));
        closed.refused(&Writes::Partly(vec![BUFFER]), REFUSER);
        assert_eq!(of(&closed, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn each_buffer_s_distinct_writers_are_taken_once_under_its_cap() {
        let mut first = FirstStalings::default();
        let refused = StaledBy::Refused(Unresolved::Marked);
        assert!(first.take(BUFFER, (None, refused)));
        assert!(!first.take(BUFFER, (None, refused)), "the same writer");
        assert!(first.take(BUFFER, (Some(0), NAMED)), "a stopped one");
        assert!(first.take(BUFFER, (Some(0), UNKNOWN)), "stopped, unknown");
        for program in 1..STALINGS_LOGGED_EACH_BUFFER - 2 {
            assert!(first.take(BUFFER, (Some(program), refused)));
        }
        let past = (Some(STALINGS_LOGGED_EACH_BUFFER), refused);
        assert!(!first.take(BUFFER, past), "past the cap");
        assert!(first.take(OTHER, past), "another buffer has its own");
    }

    #[test]
    fn an_argument_no_view_reached_is_the_cpu_s_whatever_staled_its_buffer() {
        let unseen = |written: &Written| written.freshness(&argument(BUFFER, Writer::Unseen));
        // Whether that read is counted as past work whose writes are not known.
        let risked =
            |written: &Written| written.unseen_past_unknown(&argument(BUFFER, Writer::Unseen));
        let mut written = Written::default();
        assert_eq!(unseen(&written), Freshness::Cpu, "never opened");
        assert!(!risked(&written));
        written.barrier(record(BUFFER, 0, UAV));
        assert_eq!(unseen(&written), Freshness::Cpu);
        // A writer whose writes are named stales the buffer: still the CPU's.
        written.refused(&Writes::Named(vec![BUFFER]), REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(unseen(&written), Freshness::Cpu);
        assert!(!risked(&written), "named writes miss these bytes");
        // One whose writes are not known: still the CPU's, for no view
        // read reaches its bytes, but counted.
        written.refused(&Writes::Unknown, REFUSER);
        assert_eq!(unseen(&written), Freshness::Cpu);
        assert!(risked(&written));
        // An argument a view reaches is refused, not counted here.
        assert!(!written.unseen_past_unknown(&argument(BUFFER, Writer::Barrier)));
        // Opening it again forgets it.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert!(!risked(&written));
        // A made dispatch whose wave stopped is work not known too.
        written.made(Some(7), &Writes::Unknown);
        assert_eq!(written.stops_read(&[true]), [(BUFFER, (Some(7), UNKNOWN))]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(unseen(&written), Freshness::Cpu);
        assert!(risked(&written));
        // Seen open before its first record, and partly written: the same.
        let mut first_open = Written::default();
        first_open.barrier(record(BUFFER, UAV, UAV));
        first_open.refused(&Writes::Partly(vec![BUFFER]), REFUSER);
        assert_eq!(unseen(&first_open), Freshness::Cpu);
        assert!(risked(&first_open), "work before its first record");
        // A lost barrier call: unordered, as a barrier's mark is.
        let mut lost = Written::default();
        lost.lose();
        assert_eq!(unseen(&lost), Freshness::Unordered);
        assert!(!risked(&lost), "refused, not read");
    }

    #[test]
    fn an_argument_a_writable_view_reached_stays_stale_after_unknown_work() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(&Writes::Unknown, REFUSER);
        let seen = argument(BUFFER, Writer::Barrier);
        assert_eq!(written.freshness(&seen), Freshness::Stale);
        let unseen = argument(BUFFER, Writer::Unseen);
        assert_eq!(written.freshness(&unseen), Freshness::Cpu);
    }

    #[test]
    fn a_second_unknown_refusal_visits_no_buffer_and_changes_nothing() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert_eq!(written.refused(&Writes::Unknown, REFUSER), [BUFFER, OTHER]);
        let after_first = written.clone();
        assert!(written.refused(&Writes::Unknown, REFUSER).is_empty());
        assert_eq!(
            written.buffers, after_first.buffers,
            "marking again changes nothing"
        );
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
    }

    #[test]
    fn a_reopened_buffer_is_staled_again_by_the_next_unknown_refusal() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        written.refused(&Writes::Unknown, REFUSER);
        // Closed and opened again: fresh, and visited again.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert!(
            written.refused(&Writes::Unknown, REFUSER).is_empty(),
            "closed"
        );
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(written.refused(&Writes::Unknown, REFUSER), [BUFFER]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        // An unordered access barrier between writes is no reopening.
        written.barrier(record(BUFFER, UAV, UAV));
        assert!(written.refused(&Writes::Unknown, REFUSER).is_empty());
    }

    #[test]
    fn a_buffer_staled_by_named_or_stopped_work_is_or_is_not_visited_again() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        // Named writes leave it stale, but not by unknown work.
        written.refused(&Writes::Named(vec![BUFFER]), REFUSER);
        written.refused(&Writes::Partly(vec![OTHER]), REFUSER);
        assert_eq!(written.refused(&Writes::Unknown, REFUSER), [BUFFER, OTHER]);
        // A stopped wave is unknown work: not visited again.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.made(None, &Writes::Unknown);
        written.stops_read(&[true]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert!(written.refused(&Writes::Unknown, REFUSER).is_empty());
        // First seen open: stale by work replay did not follow.
        let mut first_open = Written::default();
        first_open.barrier(record(BUFFER, UAV, UAV));
        assert!(first_open.refused(&Writes::Unknown, REFUSER).is_empty());
    }

    /// The old [`Written::refused`], which walked every open buffer on an
    /// unknown refusal: the rule the set of buffers not yet unknown-stale
    /// must keep, first stalers among it. Returns what it left stale, as
    /// the old one did.
    fn refused_by_walk(written: &mut Written, writes: &Writes) -> Vec<u64> {
        let Written { buffers, open, .. } = written;
        let unknown = *writes == Writes::Unknown;
        let mut whole: Vec<u64> = match writes {
            Writes::Unknown => open.iter().copied().collect(),
            Writes::Named(named) => named.iter().copied().filter(|a| open.contains(a)).collect(),
            Writes::Partly(named) => {
                for address in named.iter().filter(|address| open.contains(address)) {
                    if let Some(opened) = buffers.get_mut(address) {
                        opened.partial = true;
                    }
                }
                Vec::new()
            }
            Writes::Skipped => Vec::new(),
        };
        whole.retain(|address| {
            let Some(opened) = buffers.get_mut(address) else {
                return false;
            };
            opened.mark_stale(REFUSER);
            opened.unknown_stale |= unknown;
            true
        });
        whole.sort_unstable();
        whole.dedup();
        whole
    }

    /// A small linear congruential generator (Knuth's MMIX constants):
    /// a fixed, repeatable sequence with no dependency.
    struct Steps(u64);

    impl Steps {
        const MULTIPLIER: u64 = 6_364_136_223_846_793_005;
        const INCREMENT: u64 = 1_442_695_040_888_963_407;

        fn below(&mut self, bound: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(Self::MULTIPLIER)
                .wrapping_add(Self::INCREMENT);
            (self.0 >> 33) % bound
        }
    }

    #[test]
    fn replay_state_is_exactly_the_walk_s_over_mixed_sequences() {
        const SEEDS: u64 = 64;
        const STEPS_EACH: usize = 400;
        /// Addresses a step picks from.
        const ADDRESSES: [u64; 5] = [BUFFER, OTHER, 0x1000_0000, 0x2000_0000, 0x10];
        const ACCESSES: [u32; 3] = [0, UAV, INDIRECT];
        for seed in 0..SEEDS {
            let mut steps = Steps(seed);
            let (mut new, mut old) = (Written::default(), Written::default());
            for _ in 0..STEPS_EACH {
                let pick = |steps: &mut Steps| ADDRESSES[steps.below(5) as usize];
                let before = old.clone();
                match steps.below(6) {
                    0 | 1 => {
                        let address = pick(&mut steps);
                        let access = [0, 0].map(|_| ACCESSES[steps.below(3) as usize]);
                        new.barrier(record(address, access[0], access[1]));
                        old.barrier(record(address, access[0], access[1]));
                    }
                    2 => {
                        let writes = match steps.below(2) {
                            0 => Writes::Unknown,
                            _ => Writes::Named(vec![pick(&mut steps)]),
                        };
                        new.made(None, &writes);
                        old.made(None, &writes);
                    }
                    3 => {
                        let stopped: Vec<bool> =
                            (0..steps.below(3)).map(|_| steps.below(2) == 0).collect();
                        assert_eq!(new.stops_read(&stopped), old.stops_read(&stopped));
                    }
                    _ => {
                        let named: Vec<u64> =
                            (0..steps.below(3)).map(|_| pick(&mut steps)).collect();
                        let writes = match steps.below(4) {
                            0 => Writes::Unknown,
                            1 => Writes::Named(named),
                            2 => Writes::Skipped,
                            _ => Writes::Partly(named),
                        };
                        let shown = new.refused(&writes, REFUSER);
                        let walked = refused_by_walk(&mut old, &writes);
                        let newly_unknown = |address: &u64| {
                            writes != Writes::Unknown || !before.buffers[address].unknown_stale
                        };
                        let expected: Vec<u64> = walked.into_iter().filter(newly_unknown).collect();
                        assert_eq!(shown, expected, "seed {seed}: {writes:?}");
                    }
                }
                assert_eq!(new.buffers, old.buffers, "seed {seed}");
                assert_eq!(new.open, old.open, "seed {seed}");
                let not_unknown_stale: BTreeSet<u64> = new
                    .open
                    .iter()
                    .copied()
                    .filter(|address| !new.buffers[address].unknown_stale)
                    .collect();
                assert_eq!(new.open_not_unknown_stale, not_unknown_stale, "seed {seed}");
            }
        }
    }

    #[test]
    fn its_counts_are_running_totals() {
        let mut written = Written::default();
        assert_eq!(written.counts(), WrittenCounts::default());
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.refused(&Writes::Unknown, REFUSER);
        written.refused(&Writes::Unknown, REFUSER);
        written.refused(&Writes::Named(vec![BUFFER]), REFUSER);
        written.refused(&Writes::Partly(vec![0x10]), REFUSER);
        let counts = WrittenCounts {
            open: 1,
            open_most: 2,
            refused_unknown: 2,
            refused_named: 2,
        };
        assert_eq!(written.counts(), counts);
        assert_eq!(
            counts.to_string(),
            "buffers open 1 (most 2), refusals of unknown writes 2 of named writes 2"
        );
    }

    #[test]
    fn each_unknown_writer_is_taken_once_under_its_cap() {
        let mut first = FirstUnknownWriters::default();
        assert!(first.take(None, Unresolved::Marked));
        assert!(!first.take(None, Unresolved::Marked), "the same writer");
        assert!(first.take(Some(1), Unresolved::Marked), "another program");
        assert!(
            first.take(Some(1), Unresolved::ComputeDescriptor),
            "another reason"
        );
        for program in 2..UNKNOWN_WRITERS_LOGGED - 1 {
            assert!(first.take(Some(program), Unresolved::Marked));
        }
        assert!(
            !first.take(Some(UNKNOWN_WRITERS_LOGGED), Unresolved::Marked),
            "past the cap"
        );
    }
}
