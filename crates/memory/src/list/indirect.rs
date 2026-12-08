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
//! its writes are cut short), once the host has read its stops; a made
//! dispatch with no stop leaves it fresh, and the host
//! waits for it before the read. A buffer no record opened, or one marked
//! by a list copy (which the queue makes on the CPU before replay, out of
//! order), is not ordered at all.
//!
//! A refused dispatch stales only what it may write ([`Writes`],
//! docs/shader-draw-form.md §12.4 step 16): the open buffers its root
//! tables' writable views name when its tables were read and its program
//! reaches no descriptor past them, every open buffer otherwise (a mark,
//! tables not read, a row kind that reaches the whole view heap). A
//! group-shared program's refused dispatch (its waves share LDS: a cull
//! pass that writes part of what it names) stales nothing: each later
//! read of a buffer it named while open is [`Freshness::Partial`], counted
//! `Hatch::ComputePartialWriter` until the group form is replayed (compute
//! replay plan C8).

use super::barrier::{BufferEntry, ACCESS_UNORDERED_ACCESS};
use std::collections::{BTreeMap, BTreeSet};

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

/// What replay knows of one buffer from its barrier records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Opened {
    /// Its last record gives it unordered access.
    open: bool,
    /// A dispatch was refused while it was open, since it was last opened.
    stale: bool,
    /// A refused dispatch of a group-shared program named it while it was
    /// open, since it was last opened ([`Writes::Partly`]).
    partial: bool,
    /// How many times a record opened it: a made dispatch's stops, read
    /// later, reach only the opening it ran in.
    opening: u64,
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
    /// A barrier call was not recorded, or its records not kept: which
    /// buffers it opened is unknown for the rest of the run.
    lost: bool,
    /// Each made dispatch whose stops the host has not read yet, in order:
    /// the buffers open when it ran, each with its opening.
    unchecked: Vec<Vec<(u64, u64)>>,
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
                partial: false,
                opening: 0,
            },
            (Some(was), true) if was.open => was,
            (Some(was), true) => Opened {
                open: true,
                stale: false,
                partial: false,
                opening: was.opening + 1,
            },
            (Some(was), false) => Opened { open: false, ..was },
        };
        match state.open {
            true => self.open.insert(entry.address),
            false => self.open.remove(&entry.address),
        };
        self.buffers.insert(entry.address, state);
    }

    /// A barrier call that was not recorded, or whose records were not
    /// kept: every buffer is unordered for the rest of the run.
    pub fn lose(&mut self) {
        self.lost = true;
    }

    /// One dispatch was made: it is kept until its stops are read
    /// ([`Self::stops_read`]).
    pub fn made(&mut self) {
        let buffers = &self.buffers;
        let open = self.open.iter();
        let open = open.filter_map(|&address| Some((address, buffers.get(&address)?.opening)));
        self.unchecked.push(open.collect());
    }

    /// One dispatch, or a list call replay never saw, was refused, and may
    /// have written `writes`: each open buffer it may have written whole is
    /// left stale, and each it named in part is marked partial. Returns
    /// the buffers it left stale that were not already, lowest first.
    pub fn refused(&mut self, writes: &Writes) -> Vec<u64> {
        let Written { buffers, open, .. } = self;
        let mut staled = Vec::new();
        let mut stale = |address: &u64| {
            if let Some(opened) = buffers.get_mut(address) {
                if !opened.stale {
                    staled.push(*address);
                }
                opened.stale = true;
            }
        };
        match writes {
            Writes::Unknown => open.iter().for_each(&mut stale),
            Writes::Named(named) => named
                .iter()
                .filter(|address| open.contains(address))
                .for_each(&mut stale),
            Writes::Partly(named) => {
                for address in named.iter().filter(|address| open.contains(address)) {
                    if let Some(opened) = buffers.get_mut(address) {
                        opened.partial = true;
                    }
                }
            }
        }
        staled.sort_unstable();
        staled
    }

    /// The host has read the stops of every dispatch made since it last
    /// read them: `stopped` says, in the order they were made, whether a
    /// wave of each stopped. A stopped one leaves each buffer open when it
    /// ran stale, unless a record has opened it again since. A dispatch
    /// `stopped` does not reach is taken to have stopped: its stops are
    /// unknown.
    pub fn stops_read(&mut self, stopped: &[bool]) {
        for (n, open) in std::mem::take(&mut self.unchecked).into_iter().enumerate() {
            if !stopped.get(n).copied().unwrap_or(true) {
                continue;
            }
            for (address, opening) in open {
                if let Some(opened) = self.buffers.get_mut(&address) {
                    opened.stale |= opened.opening == opening;
                }
            }
        }
    }

    /// Whether `argument`'s bytes may be read, and when.
    pub fn freshness(&self, argument: &Argument) -> Freshness {
        match argument.writer {
            Writer::Cpu => Freshness::Cpu,
            Writer::Copy => Freshness::Unordered,
            Writer::Barrier if self.lost => Freshness::Unordered,
            Writer::Barrier => match self.buffers.get(&argument.buffer) {
                None => Freshness::Unordered,
                Some(opened) if opened.stale => Freshness::Stale,
                Some(opened) if opened.partial => Freshness::Partial,
                Some(_) => Freshness::Fresh,
            },
        }
    }
}

/// What a refused dispatch may have written (docs/shader-draw-form.md
/// §12.4 step 16).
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
}

/// How many times a run each buffer is logged as going stale, with the
/// dispatch that left it so: enough to name every writer of a buffer
/// across a few frames, few enough that no frame's work floods the log.
pub const STALINGS_LOGGED_EACH_BUFFER: u32 = 32;

/// How many times each buffer was logged as left stale, so that a host
/// logs each buffer's first [`STALINGS_LOGGED_EACH_BUFFER`] and no more.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstStalings(BTreeMap<u64, u32>);

impl FirstStalings {
    /// Takes a log slot for `buffer`'s staling: `true` while its first
    /// [`STALINGS_LOGGED_EACH_BUFFER`] are not all taken.
    pub fn take(&mut self, buffer: u64) -> bool {
        let logged = self.0.entry(buffer).or_default();
        let first = *logged < STALINGS_LOGGED_EACH_BUFFER;
        *logged += u32::from(first);
        first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        written.refused(&Writes::Unknown);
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
        written.made();
        written.barrier(record(BUFFER, UAV, UAV));
        written.made();
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Closed, a refused dispatch writes nothing there.
        written.refused(&Writes::Unknown);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn a_refused_dispatch_leaves_every_open_buffer_stale_until_reopened() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, INDIRECT));
        written.made();
        written.refused(&Writes::Unknown);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Fresh, "it was closed");
        // An unordered access barrier between writes does not reopen it.
        written.barrier(record(BUFFER, UAV, UAV));
        written.made();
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
        written.made();
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.made();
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
        written.made();
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.stops_read(&[true]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Stops not given are unknown: taken as stopped.
        written.made();
        written.stops_read(&[]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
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
        let staled = written.refused(&Writes::Named(vec![OTHER]));
        assert_eq!(staled, [OTHER]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
        // Named again: already stale, so not shown again.
        assert!(written.refused(&Writes::Named(vec![OTHER])).is_empty());
        // A closed buffer it names is not written.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert!(written.refused(&Writes::Named(vec![BUFFER])).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // A buffer no record named is not followed at all.
        assert!(written.refused(&Writes::Named(vec![0x10])).is_empty());
    }

    #[test]
    fn a_refused_dispatch_whose_writes_are_unknown_stales_every_open_buffer() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        let staled = written.refused(&Writes::Unknown);
        assert_eq!(staled, [BUFFER, OTHER]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
    }

    #[test]
    fn a_partial_writer_leaves_its_buffer_read_as_partial_until_reopened() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert!(written.refused(&Writes::Partly(vec![BUFFER])).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Partial);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        // Closing keeps it; opening again forgets it.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Partial);
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Stale wins over partial.
        written.refused(&Writes::Partly(vec![BUFFER]));
        written.refused(&Writes::Unknown);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        // Named while closed: nothing.
        let mut closed = Written::default();
        closed.barrier(record(BUFFER, 0, INDIRECT));
        closed.refused(&Writes::Partly(vec![BUFFER]));
        assert_eq!(of(&closed, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn each_buffer_s_stalings_are_taken_under_its_cap() {
        let mut first = FirstStalings::default();
        for _ in 0..STALINGS_LOGGED_EACH_BUFFER {
            assert!(first.take(BUFFER));
        }
        assert!(!first.take(BUFFER), "past the cap");
        assert!(!first.take(BUFFER), "and stays past it");
        assert!(first.take(OTHER), "another buffer has its own");
    }
}
