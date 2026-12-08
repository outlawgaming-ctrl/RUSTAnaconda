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
                opening: 0,
            },
            (Some(was), true) if was.open => was,
            (Some(was), true) => Opened {
                open: true,
                stale: false,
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

    /// One dispatch was replayed, `made` or refused: a refused one leaves
    /// every open buffer stale, and a made one is kept until its stops
    /// are read ([`Self::stops_read`]).
    pub fn dispatched(&mut self, made: bool) {
        let buffers = &mut self.buffers;
        if made {
            let open = self.open.iter();
            let open = open.filter_map(|&address| Some((address, buffers.get(&address)?.opening)));
            self.unchecked.push(open.collect());
            return;
        }
        for address in &self.open {
            if let Some(opened) = buffers.get_mut(address) {
                opened.stale = true;
            }
        }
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
                Some(_) => Freshness::Fresh,
            },
        }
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
        written.dispatched(false);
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
        written.dispatched(true);
        written.barrier(record(BUFFER, UAV, UAV));
        written.dispatched(true);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Closed, a refused dispatch writes nothing there.
        written.dispatched(false);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn a_refused_dispatch_leaves_every_open_buffer_stale_until_reopened() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, INDIRECT));
        written.dispatched(true);
        written.dispatched(false);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Fresh, "it was closed");
        // An unordered access barrier between writes does not reopen it.
        written.barrier(record(BUFFER, UAV, UAV));
        written.dispatched(true);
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
        written.dispatched(true);
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.dispatched(true);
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
        written.dispatched(true);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.stops_read(&[true]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Stops not given are unknown: taken as stopped.
        written.dispatched(true);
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
}
