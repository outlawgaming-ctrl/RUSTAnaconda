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
//! order) or by a query resolve (which it writes once the GPU has run), is
//! not ordered at all.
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
//!
//! Staleness of named writes is by bytes, not by buffer (§12.4 step 47):
//! one barrier buffer can be a per-frame ring that holds tables, views
//! and indirect arguments, and a refused writer of one view in it must not
//! stale every argument there. A refused or stopped dispatch of
//! [`Writes::Named`] leaves only the bytes of the views it names stale
//! ([`ViewWrite`]), each with the work that first left it so, and an
//! argument is stale when one of its twelve bytes is. A buffer holds at
//! most a capped number of stale ranges; past it the buffer is stale whole
//! until it is opened again, which refuses more, never less, and is
//! counted on the measure line ([`WrittenCounts::ranges_overflowed`]).
//! [`Writes::Partly`] stays a mark on the whole buffer.
//!
//! Work whose writes are not known ([`Writes::Unknown`]: a mark, a refused
//! dispatch of unknown writes, a made one of unknown writes whose wave
//! stopped, work before a buffer's first record) is taken to write only
//! through the writable views its own tables showed the queue: those
//! bytes become stale as named ones do, and every open buffer keeps only a
//! mark that such work ran. An argument a writable view reaches
//! ([`Writer::Barrier`]) none of whose bytes is stale is read past that
//! mark, and each such read is counted `Hatch::IndirectSeenPastUnknown`
//! ([`Written::seen_past_unknown`]). The rule is wrong when the argument's
//! producer is such work and wrote it through a view no table read showed
//! (one refused after a mark, whose tables are not read): the read then
//! takes what an earlier frame left there. `ANACONDA_UNKNOWN_STALES_ARGUMENTS`
//! selects the old rule, under which such an argument is stale while the
//! mark is set ([`Written::with_unknown_stales`]).

use super::barrier::{BufferEntry, ACCESS_UNORDERED_ACCESS};
use super::replay::Unresolved;
use super::stale_bytes::{Full, StaleBytes};
use super::MESH_ARGUMENT_BYTES;
use std::collections::btree_map::Entry;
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
    /// A list copy from a GPU-written buffer or a query resolve (list slot
    /// 30), with or without a barrier.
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
    /// Its writes are not ordered with replay: a copy or a query resolve
    /// marked it, or no buffer barrier replay followed opened it.
    Unordered,
}

/// The buffers open when a dispatch ran, each with its opening.
type Openings = Vec<(u64, u64)>;

/// The bytes a writable view spans, in one buffer a barrier record names
/// (docs/shader-draw-form.md §12.4 step 47). The range is the view's, not
/// clipped to the buffer: an argument lies inside its buffer, so bytes of
/// the view outside it never match. A view over two marked buffers is one
/// of these for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ViewWrite {
    /// The buffer's barrier address ([`BufferEntry::address`]).
    pub buffer: u64,
    /// The title address of the view's first byte.
    pub at: u64,
    /// The view's bytes.
    pub bytes: u64,
}

/// A made dispatch whose stops the host has not read yet.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Unchecked {
    /// Its compute program.
    program: Option<usize>,
    /// Each view it may write in a buffer open when it ran, with that
    /// buffer's opening.
    views: Vec<(ViewWrite, u64)>,
    /// Its writes are not known: the buffers open when it ran, each with
    /// its opening. Empty when they are named.
    unknown: Openings,
}

/// What replay knows of one buffer from its barrier records.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Opened {
    /// Its last record gives it unordered access.
    open: bool,
    /// The bytes work whose writes are named left stale since it was last
    /// opened, each with the work that first left it so
    /// (docs/shader-draw-form.md §12.4 steps 34 and 47): what to serve
    /// first so a read of them is fresh.
    stale: StaleBytes,
    /// The whole buffer is stale: its ranges passed
    /// [`super::stale_bytes::STALE_RANGES_EACH_BUFFER`]. Holds the staler whose range did not
    /// fit; the ranges are dropped, so bytes an earlier staler left stale
    /// now name this one as their first staler.
    whole: Option<Staler>,
    /// The first work whose writes are not known since it was last opened:
    /// a mark, a refused dispatch of [`Writes::Unknown`], a made dispatch
    /// of unknown writes whose wave stopped, or work before its first
    /// record.
    unknown: Option<Staler>,
    /// A refused dispatch of a group-shared program named it while it was
    /// open, since it was last opened ([`Writes::Partly`]).
    partial: bool,
    /// How many times a record opened it: a made dispatch's stops, read
    /// later, reach only the opening it ran in.
    opening: u64,
}

impl Opened {
    /// Opened again: what made it stale or partial is forgotten.
    fn reopen(&mut self) {
        self.stale.clear();
        self.whole = None;
        self.unknown = None;
        self.partial = false;
        self.opening += 1;
    }

    /// The work that left the bytes of `argument` stale, if any: that of
    /// the lowest stale byte among them, else the staler that left the
    /// whole buffer stale, else, when `unknown_stales`, the first work of
    /// unknown writes.
    fn staler_of(&self, argument: &Argument, unknown_stales: bool) -> Option<Staler> {
        self.stale
            .first_overlapping(argument.at, MESH_ARGUMENT_BYTES)
            .or(self.whole)
            .or(self.unknown.filter(|_| unknown_stales))
    }
}

/// The buffers the title's GPU has opened for unordered access, as replay
/// follows them, and which of their bytes a refused dispatch left stale.
/// One is kept per replayer, across its executes: a buffer's bytes outlast
/// the list that wrote them.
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
    /// Stale ranges held now, over every buffer.
    stale_ranges: usize,
    /// The most stale ranges held at once so far.
    stale_ranges_most: usize,
    /// Times a buffer's ranges passed [`super::stale_bytes::STALE_RANGES_EACH_BUFFER`].
    ranges_overflowed: u64,
    /// Times a record opened a buffer again.
    reopenings: u64,
    /// The old rule (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`): an argument a
    /// writable view reaches is stale while work whose writes are not known
    /// marks its buffer.
    unknown_stales: bool,
    /// What made dispatches wrote, to size GPU-written memory's move to
    /// card memory (docs/shader-draw-form.md §12.4 step 67.16).
    region_writes: RegionWrites,
    /// The buffers the views of made dispatches of unknown writes showed.
    unnamed_buffers: BTreeSet<u64>,
    /// The buffers made dispatches that write part of them named.
    partly_buffers: BTreeSet<u64>,
}

/// What made dispatches wrote (docs/shader-draw-form.md §12.4 step
/// 67.16), in every buffer, pool views and twinned ones too: the bytes of
/// the views named writes name, a view once per dispatch, so a bound on
/// what copying them back would move; the dispatches whose writes are not
/// named, and the distinct buffers their tables' views showed, which no
/// copy of named bytes could serve; the dispatches that write part of the
/// buffers they name ([`Writes::Partly`]), and those buffers; and the
/// dispatches taken to write nothing ([`Writes::Skipped`]).
// shortcut: counts every buffer, not only host regions with no pool
// view; split by region at resolve if step 67.17 needs that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegionWrites {
    pub named_bytes: u64,
    pub named_views: u64,
    pub named_dispatches: u64,
    pub unnamed_dispatches: u64,
    pub unnamed_buffers: usize,
    pub partly_dispatches: u64,
    pub partly_buffers: usize,
    pub skipped_dispatches: u64,
}

/// What [`Written`] follows, for the run's measure line
/// (docs/shader-draw-form.md §12.4 steps 20 and 47): each a running total
/// or a set's length, so reading them walks nothing.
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
    /// Stale byte ranges held now, over every buffer.
    pub stale_ranges: usize,
    /// The most stale byte ranges held at once so far.
    pub stale_ranges_most: usize,
    /// Times a buffer's stale ranges passed their cap, leaving it stale
    /// whole until it was opened again.
    pub ranges_overflowed: u64,
    /// Times a record opened a buffer again, dropping its stale ranges: a
    /// ring never reopened keeps an earlier frame's ranges, which a cap hit
    /// alone does not tell apart from too many views in one opening.
    pub reopenings: u64,
    /// What made dispatches wrote (step 67.16).
    pub region_writes: RegionWrites,
}

impl fmt::Display for WrittenCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "buffers open {} (most {}), refusals of unknown writes {} of named writes {}, \
             stale ranges {} (most {}), range caps hit {}, reopenings {}",
            self.open,
            self.open_most,
            self.refused_unknown,
            self.refused_named,
            self.stale_ranges,
            self.stale_ranges_most,
            self.ranges_overflowed,
            self.reopenings
        )?;
        let w = &self.region_writes;
        write!(
            f,
            ", dispatch writes in all buffers: named {:#x} bytes in {} views by {} dispatches, \
             unnamed by {} dispatches in {} buffers, partly by {} dispatches in {} buffers, \
             skipped {} dispatches",
            w.named_bytes,
            w.named_views,
            w.named_dispatches,
            w.unnamed_dispatches,
            w.unnamed_buffers,
            w.partly_dispatches,
            w.partly_buffers,
            w.skipped_dispatches
        )
    }
}

impl Written {
    /// None followed yet, under the old rule for work whose writes are not
    /// known when `unknown_stales` (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`).
    pub fn with_unknown_stales(unknown_stales: bool) -> Written {
        Written {
            unknown_stales,
            ..Written::default()
        }
    }

    /// Follows one buffer barrier record. A record that gives unordered
    /// access after it opens its buffer, unless it was open already; one
    /// that does not closes it, and its staleness stays. A buffer first
    /// seen open before the record may have been written by work replay
    /// did not follow: work whose writes are not known.
    pub fn barrier(&mut self, entry: BufferEntry) {
        let [before, after] = entry.access.map(|a| a & ACCESS_UNORDERED_ACCESS != 0);
        let opened = match self.buffers.entry(entry.address) {
            Entry::Vacant(vacant) => vacant.insert(Opened {
                unknown: before.then_some((None, StaledBy::BeforeFirstRecord)),
                ..Opened::default()
            }),
            Entry::Occupied(occupied) => {
                let opened = occupied.into_mut();
                if after && !opened.open {
                    self.stale_ranges -= opened.stale.len();
                    self.reopenings += 1;
                    opened.reopen();
                }
                opened
            }
        };
        opened.open = after;
        match after {
            true => self.open.insert(entry.address),
            false => self.open.remove(&entry.address),
        };
        self.open_most = self.open_most.max(self.open.len());
        match after && opened.unknown.is_none() {
            true => self.open_not_unknown_stale.insert(entry.address),
            false => self.open_not_unknown_stale.remove(&entry.address),
        };
    }

    /// Forgets the buffer at `address`, which the title released for good
    /// (docs/shader-draw-form.md §12.4 step 66): a buffer made later at the
    /// same address starts as one never named. The high-water marks stay.
    pub fn released(&mut self, address: u64) {
        if let Some(opened) = self.buffers.remove(&address) {
            self.stale_ranges -= opened.stale.len();
        }
        self.open.remove(&address);
        self.open_not_unknown_stale.remove(&address);
    }

    /// What it follows so far, for the run's measure line.
    pub fn counts(&self) -> WrittenCounts {
        WrittenCounts {
            open: self.open.len(),
            open_most: self.open_most,
            refused_unknown: self.refused_unknown,
            refused_named: self.refused_named,
            stale_ranges: self.stale_ranges,
            stale_ranges_most: self.stale_ranges_most,
            ranges_overflowed: self.ranges_overflowed,
            reopenings: self.reopenings,
            region_writes: RegionWrites {
                unnamed_buffers: self.unnamed_buffers.len(),
                partly_buffers: self.partly_buffers.len(),
                ..self.region_writes
            },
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
    /// kept, with what it may write in the open buffers, until its stops
    /// are read ([`Self::stops_read`]). A stopped wave writes part of what
    /// its program may, so the rule of a refused dispatch holds (§12.4
    /// steps 29 and 47): [`Writes::Named`] keeps only the views it names
    /// in open buffers, and [`Writes::Unknown`] the views its tables
    /// showed and every open buffer. [`Writes::Partly`] and
    /// [`Writes::Skipped`] are a group-shared program's, which is never
    /// made; they are kept as unknown, with no views.
    pub fn made(&mut self, program: Option<usize>, writes: &Writes) {
        let (views, unknown): (&[ViewWrite], bool) = match writes {
            Writes::Named(views) => (views, false),
            Writes::Unknown(seen) => (seen, true),
            Writes::Partly(_) | Writes::Skipped => (&[], true),
        };
        self.count_region_writes(writes);
        let opening = |buffer: &u64| Some(self.buffers.get(buffer)?.opening);
        let views = views
            .iter()
            .filter(|view| self.open.contains(&view.buffer))
            .filter_map(|&view| Some((view, opening(&view.buffer)?)))
            .collect();
        let unknown = match unknown {
            true => self
                .open
                .iter()
                .filter_map(|buffer| Some((*buffer, opening(buffer)?)))
                .collect(),
            false => Vec::new(),
        };
        self.unchecked.push(Unchecked {
            program,
            views,
            unknown,
        });
    }

    /// Counts a made dispatch that may write `writes` ([`RegionWrites`]).
    fn count_region_writes(&mut self, writes: &Writes) {
        let counts = &mut self.region_writes;
        match writes {
            Writes::Named(views) => {
                counts.named_dispatches += 1;
                counts.named_views += views.len() as u64;
                counts.named_bytes += views.iter().map(|view| view.bytes).sum::<u64>();
            }
            Writes::Unknown(seen) => {
                counts.unnamed_dispatches += 1;
                self.unnamed_buffers
                    .extend(seen.iter().map(|view| view.buffer));
            }
            Writes::Partly(buffers) => {
                counts.partly_dispatches += 1;
                self.partly_buffers.extend(buffers.iter().copied());
            }
            Writes::Skipped => counts.skipped_dispatches += 1,
        }
    }

    /// One dispatch, or a list call replay never saw, was refused, and may
    /// have written `writes`: the bytes of each view it names in an open
    /// buffer are left stale, with `staler` (its program and reason) their
    /// first staler where they are not stale already; work of unknown
    /// writes leaves the views its tables showed so too, and marks each
    /// open buffer as run past by it; and each open buffer it
    /// named in part is marked partial. Returns, lowest first, each open
    /// buffer [`Writes::Named`] names, whether it was stale already or
    /// not, so a host can name each writer of a buffer; for
    /// [`Writes::Unknown`], only each open buffer it newly left stale by
    /// work whose writes are not known: one it left so already is not
    /// visited, for marking it again changes nothing.
    pub fn refused(&mut self, writes: &Writes, staler: Staler) -> Vec<u64> {
        match writes {
            Writes::Unknown(_) => self.refused_unknown += 1,
            Writes::Named(_) | Writes::Partly(_) => self.refused_named += 1,
            Writes::Skipped => {}
        }
        match writes {
            Writes::Unknown(seen) => {
                for view in seen {
                    if self.open.contains(&view.buffer) {
                        self.stale_view(view, staler);
                    }
                }
                self.stale_unknown(staler)
            }
            Writes::Named(views) => self.stale_named(views, staler),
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
    /// marked by unknown work, and each not already so is returned. Only
    /// tests read the list; replay drops it, and it holds only the buffers
    /// newly staled, not every open one.
    fn stale_unknown(&mut self, staler: Staler) -> Vec<u64> {
        let newly = std::mem::take(&mut self.open_not_unknown_stale);
        for address in &newly {
            if let Some(opened) = self.buffers.get_mut(address) {
                opened.unknown.get_or_insert(staler);
            }
        }
        newly.into_iter().collect()
    }

    /// [`Self::refused`] for [`Writes::Named`]: the bytes of each view
    /// `views` holds in an open buffer are stale.
    fn stale_named(&mut self, views: &[ViewWrite], staler: Staler) -> Vec<u64> {
        let mut named = Vec::new();
        for view in views {
            if self.open.contains(&view.buffer) && self.stale_view(view, staler) {
                named.push(view.buffer);
            }
        }
        named.sort_unstable();
        named.dedup();
        named
    }

    /// Leaves the bytes of `view` stale by `staler` where they are not
    /// already, in its buffer's current opening; past the buffer's cap the
    /// whole buffer, counted. `false` when no record named its buffer.
    fn stale_view(&mut self, view: &ViewWrite, staler: Staler) -> bool {
        let Some(opened) = self.buffers.get_mut(&view.buffer) else {
            return false;
        };
        if opened.whole.is_some() {
            return true;
        }
        match opened.stale.insert(view.at, view.bytes, staler) {
            Ok(added) => {
                self.stale_ranges = self.stale_ranges.saturating_add_signed(added);
                self.stale_ranges_most = self.stale_ranges_most.max(self.stale_ranges);
            }
            // More refusals, never fewer: a counter, not a hatch.
            Err(Full) => {
                self.stale_ranges -= opened.stale.len();
                opened.stale.clear();
                opened.whole = Some(staler);
                self.ranges_overflowed += 1;
            }
        }
        true
    }

    /// The host has read the stops of every dispatch made since it last
    /// read them: `stopped` says, in the order they were made, whether a
    /// wave of each stopped. A stopped one leaves the bytes of each view it
    /// was kept with ([`Self::made`]) stale, and each buffer it was kept
    /// with as unknown stale by unknown work, unless a record has opened
    /// that buffer again since. A dispatch `stopped` does not reach is
    /// taken to have stopped: its stops are unknown. Returns each buffer a
    /// stopped one left stale, once for each dispatch, with its program and
    /// whether it was kept as unknown, in the order they were made.
    pub fn stops_read(&mut self, stopped: &[bool]) -> Vec<(u64, Staler)> {
        let mut staled = Vec::new();
        let unchecked = std::mem::take(&mut self.unchecked);
        for (n, dispatch) in unchecked.into_iter().enumerate() {
            if !stopped.get(n).copied().unwrap_or(true) {
                continue;
            }
            let by = StaledBy::Stopped {
                writes_unknown: !dispatch.unknown.is_empty(),
            };
            let staler = (dispatch.program, by);
            let mut buffers = BTreeSet::new();
            for (view, opening) in &dispatch.views {
                if self.opening_is(view.buffer, *opening) && self.stale_view(view, staler) {
                    buffers.insert(view.buffer);
                }
            }
            for &(address, opening) in &dispatch.unknown {
                if !self.opening_is(address, opening) {
                    continue;
                }
                if let Some(opened) = self.buffers.get_mut(&address) {
                    opened.unknown.get_or_insert(staler);
                    self.open_not_unknown_stale.remove(&address);
                    buffers.insert(address);
                }
            }
            staled.extend(buffers.into_iter().map(|buffer| (buffer, staler)));
        }
        staled
    }

    /// Whether the buffer at `address` is still in its `opening`.
    fn opening_is(&self, address: u64, opening: u64) -> bool {
        self.buffers
            .get(&address)
            .is_some_and(|opened| opened.opening == opening)
    }

    /// Whether `argument`'s bytes may be read, and when: a
    /// [`Writer::Barrier`] argument is [`Freshness::Stale`] when one of its
    /// bytes is stale or its buffer is stale whole, and, under the old rule
    /// ([`Self::with_unknown_stales`]), when work whose writes are not
    /// known ran while its buffer was open.
    pub fn freshness(&self, argument: &Argument) -> Freshness {
        match argument.writer {
            Writer::Cpu => Freshness::Cpu,
            Writer::Copy => Freshness::Unordered,
            Writer::Barrier | Writer::Unseen if self.lost => Freshness::Unordered,
            Writer::Unseen => Freshness::Cpu,
            Writer::Barrier => match self.buffers.get(&argument.buffer) {
                None => Freshness::Unordered,
                Some(opened) if opened.staler_of(argument, self.unknown_stales).is_some() => {
                    Freshness::Stale
                }
                Some(opened) if opened.partial => Freshness::Partial,
                Some(_) => Freshness::Fresh,
            },
        }
    }

    /// The work that first left `argument`'s bytes stale since its buffer
    /// was last opened (docs/shader-draw-form.md §12.4 steps 34 and 47):
    /// that of its lowest stale byte, else that which left its buffer stale
    /// whole, else, under the old rule, the first work of unknown writes.
    /// `None` while it is not [`Freshness::Stale`].
    pub fn first_staler(&self, argument: &Argument) -> Option<Staler> {
        if self.freshness(argument) != Freshness::Stale {
            return None;
        }
        let opened = self.buffers.get(&argument.buffer)?;
        opened.staler_of(argument, self.unknown_stales)
    }

    /// Whether `argument`, which a writable view reaches
    /// ([`Writer::Barrier`]), is read though work whose writes are not
    /// known ran while its buffer was open since it was last opened: none
    /// of its bytes is stale, so that work is taken not to have written it
    /// (§12.4 step 47). Such a read is counted
    /// (`Hatch::IndirectSeenPastUnknown`); never under the old rule, which
    /// refuses it as stale.
    pub fn seen_past_unknown(&self, argument: &Argument) -> bool {
        argument.writer == Writer::Barrier
            && !self.lost
            && matches!(
                self.freshness(argument),
                Freshness::Fresh | Freshness::Partial
            )
            && self
                .buffers
                .get(&argument.buffer)
                .is_some_and(|opened| opened.unknown.is_some())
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
                .is_some_and(|opened| opened.unknown.is_some())
    }
}

/// What a refused dispatch may have written (docs/shader-draw-form.md
/// §12.4 step 18).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Writes {
    /// Not known: it came after a mark, its tables were not read whole, or
    /// its program may reach a descriptor the queue does not read. Holds
    /// the writable views its tables showed the queue, in every slot read
    /// (none after a mark or with its tables unread): it is taken to write
    /// only through those, and every open buffer is marked as run past by
    /// it (§12.4 step 47).
    Unknown(Vec<ViewWrite>),
    /// Only the bytes of these writable views in its root tables, each in
    /// a buffer marked GPU-written it overlaps (§12.4 step 47).
    Named(Vec<ViewWrite>),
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
/// so that new programs late in a run cannot flood the log, and past what
/// a scene has: run 334 used 256 up early in its scene, with half of
/// the programs it refused still to come (docs/shader-draw-form.md §12.4
/// step 129).
pub const UNKNOWN_WRITERS_LOGGED: usize = 1024;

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
    use super::super::fixtures::Steps;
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
    fn a_released_buffer_is_forgotten_and_another_kept() {
        let mut written = old_rule();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        let unknown = (None, StaledBy::Refused(Unresolved::Marked));
        written.refused(&Writes::Unknown(Vec::new()), unknown);
        assert_eq!(written.counts().open, 2);
        written.released(BUFFER);
        assert_eq!(written.counts().open, 1);
        assert_eq!(written.counts().open_most, 2, "a high-water mark stays");
        assert_eq!(staler(&written, BUFFER), None, "as never named");
        assert_eq!(staler(&written, OTHER), Some(unknown));
        // A buffer made again there starts afresh.
        written.barrier(record(BUFFER, 0, UAV));
        assert_eq!(staler(&written, BUFFER), None);
        // Releasing one never named changes nothing.
        let before = written.clone();
        written.released(0x5000_0000);
        assert_eq!(written, before);
    }

    #[test]
    fn a_buffer_keeps_the_first_work_that_left_it_stale_until_it_is_opened_again() {
        // Work of unknown writes is a staler only under the old rule.
        let mut written = old_rule();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        assert_eq!(staler(&written, BUFFER), None, "fresh");
        // A refusal of unknown writes is the first staler of each open
        // buffer.
        let unknown = (None, StaledBy::Refused(Unresolved::Marked));
        written.refused(&Writes::Unknown(Vec::new()), unknown);
        assert_eq!(staler(&written, BUFFER), Some(unknown));
        assert_eq!(staler(&written, OTHER), Some(unknown));
        // A later refusal naming the argument's bytes is their staler: the
        // work that reached them comes before work of unknown writes. A
        // stop over the same bytes does not replace it.
        written.refused(&named(&[BUFFER]), REFUSER);
        written.made(Some(3), &named(&[BUFFER]));
        written.stops_read(&[true]);
        assert_eq!(staler(&written, BUFFER), Some(REFUSER));
        assert_eq!(staler(&written, OTHER), Some(unknown));
        // Closed, it is kept; opened again, it is cleared, and the next
        // staler is kept.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(staler(&written, BUFFER), Some(REFUSER));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert_eq!(staler(&written, BUFFER), None);
        written.refused(&named(&[BUFFER]), REFUSER);
        assert_eq!(staler(&written, BUFFER), Some(REFUSER));
        // A stop of unknown writes, first after a reopening.
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.barrier(record(OTHER, INDIRECT, UAV));
        written.made(Some(3), &Writes::Unknown(Vec::new()));
        written.stops_read(&[true]);
        assert_eq!(staler(&written, OTHER), Some((Some(3), UNKNOWN)));
        // First seen open: work before its first record.
        written.barrier(record(0x10, UAV, UAV));
        let before = (None, StaledBy::BeforeFirstRecord);
        assert_eq!(staler(&written, 0x10), Some(before));
        assert_eq!(staler(&written, 0x20), None, "never seen");
    }

    const BUFFER: u64 = 0x4000_0000;
    const OTHER: u64 = 0x4000_1000;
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

    /// The freshness of an argument a view reaches in `buffer`.
    fn of(written: &Written, buffer: u64) -> Freshness {
        written.freshness(&argument(buffer, Writer::Barrier))
    }

    /// [`of`], and whether that argument is read past work whose writes
    /// are not known ([`Written::seen_past_unknown`], counted).
    fn past(written: &Written, buffer: u64) -> (Freshness, bool) {
        let argument = argument(buffer, Writer::Barrier);
        (
            written.freshness(&argument),
            written.seen_past_unknown(&argument),
        )
    }

    /// Each rule for work whose writes are not known, none followed yet,
    /// with what [`past`] gives for an argument such work ran over, none
    /// of whose bytes is stale: refused stale under the old rule, read
    /// and counted under the default.
    fn rules() -> [(Written, (Freshness, bool)); 2] {
        [
            (old_rule(), (Freshness::Stale, false)),
            (Written::default(), (Freshness::Fresh, true)),
        ]
    }

    /// No buffer followed yet, under the old rule for work whose writes
    /// are not known (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`).
    fn old_rule() -> Written {
        Written::with_unknown_stales(true)
    }

    /// The first staler of the argument [`of`] reads.
    fn staler(written: &Written, buffer: u64) -> Option<Staler> {
        written.first_staler(&argument(buffer, Writer::Barrier))
    }

    /// The bytes of the views [`named`] names from each buffer's first
    /// byte: past the arguments [`argument`] places.
    const VIEW_BYTES: u64 = 0x100;

    /// A view of `bytes` at `at` in `buffer`.
    fn view(buffer: u64, at: u64, bytes: u64) -> ViewWrite {
        ViewWrite { buffer, at, bytes }
    }

    /// Named writes of a view of [`VIEW_BYTES`] at each of `buffers`.
    fn named(buffers: &[u64]) -> Writes {
        let views = buffers.iter().map(|&b| view(b, b, VIEW_BYTES));
        Writes::Named(views.collect())
    }

    #[test]
    fn the_writer_decides_first() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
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
        written.made(None, &Writes::Unknown(Vec::new()));
        written.barrier(record(BUFFER, UAV, UAV));
        written.made(None, &Writes::Unknown(Vec::new()));
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Closed, a refused dispatch writes nothing there.
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
    }

    #[test]
    fn a_refused_dispatch_leaves_every_open_buffer_stale_until_reopened() {
        for (mut written, unknown) in rules() {
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, INDIRECT));
            written.made(None, &Writes::Unknown(Vec::new()));
            written.refused(&Writes::Unknown(Vec::new()), REFUSER);
            assert_eq!(past(&written, BUFFER), unknown);
            let fresh = (Freshness::Fresh, false);
            assert_eq!(past(&written, OTHER), fresh, "it was closed");
            // An unordered access barrier between writes does not reopen it.
            written.barrier(record(BUFFER, UAV, UAV));
            written.made(None, &Writes::Unknown(Vec::new()));
            assert_eq!(past(&written, BUFFER), unknown);
            written.barrier(record(BUFFER, UAV, INDIRECT));
            assert_eq!(past(&written, BUFFER), unknown, "closing keeps it");
            written.barrier(record(BUFFER, INDIRECT, UAV));
            assert_eq!(past(&written, BUFFER), fresh, "opened again");
        }
    }

    #[test]
    fn a_made_dispatch_that_stopped_leaves_the_buffers_open_for_it_stale() {
        let fresh = (Freshness::Fresh, false);
        for (mut written, unknown) in rules() {
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, UAV));
            written.made(None, &Writes::Unknown(Vec::new()));
            written.barrier(record(OTHER, UAV, INDIRECT));
            written.made(None, &Writes::Unknown(Vec::new()));
            written.barrier(record(BUFFER, UAV, INDIRECT));
            assert_eq!(past(&written, BUFFER), fresh, "not read yet");
            // Only the second stopped: OTHER was closed by then.
            written.stops_read(&[false, true]);
            assert_eq!(past(&written, BUFFER), unknown);
            assert_eq!(past(&written, OTHER), fresh);
            // Read once: a later read reaches no earlier dispatch.
            written.barrier(record(BUFFER, INDIRECT, UAV));
            written.stops_read(&[true]);
            assert_eq!(past(&written, BUFFER), fresh, "opened again");
            // Opened again after the dispatch ran: its stop is the old
            // opening's.
            written.made(None, &Writes::Unknown(Vec::new()));
            written.barrier(record(BUFFER, UAV, INDIRECT));
            written.barrier(record(BUFFER, INDIRECT, UAV));
            written.stops_read(&[true]);
            assert_eq!(past(&written, BUFFER), fresh);
            // Stops not given are unknown: taken as stopped.
            written.made(None, &Writes::Unknown(Vec::new()));
            written.stops_read(&[]);
            assert_eq!(past(&written, BUFFER), unknown);
        }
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
        written.made(Some(1), &named(&[OTHER, 0x10]));
        assert_eq!(written.stops_read(&[true]), [(OTHER, (Some(1), NAMED))]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
        assert!(!written.unseen_past_unknown(&argument(OTHER, Writer::Unseen)));
        assert_eq!(
            written.refused(&Writes::Unknown(Vec::new()), REFUSER),
            [BUFFER, OTHER]
        );
        // Naming no buffer: nothing.
        let mut written = both_open();
        written.made(Some(1), &named(&[]));
        assert!(written.stops_read(&[true]).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        // Its stops not given: taken as stopped, still only what it names.
        let mut written = both_open();
        written.made(Some(1), &named(&[OTHER]));
        assert_eq!(written.stops_read(&[]), [(OTHER, (Some(1), NAMED))]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // Its writes not known, or a group-shared program's: every open
        // buffer, by unknown work.
        for writes in [
            Writes::Unknown(Vec::new()),
            Writes::Partly(vec![OTHER]),
            Writes::Skipped,
        ] {
            let mut written = both_open();
            written.made(Some(1), &writes);
            let staled = [(BUFFER, (Some(1), UNKNOWN)), (OTHER, (Some(1), UNKNOWN))];
            assert_eq!(written.stops_read(&[true]), staled, "{writes:?}");
            assert!(written.unseen_past_unknown(&argument(OTHER, Writer::Unseen)));
            assert!(
                written
                    .refused(&Writes::Unknown(Vec::new()), REFUSER)
                    .is_empty(),
                "{writes:?}"
            );
        }
    }

    #[test]
    fn a_buffer_first_seen_open_is_stale() {
        for (rule, unknown) in rules() {
            for after in [INDIRECT, UAV] {
                let mut written = rule.clone();
                written.barrier(record(BUFFER, UAV, after));
                assert_eq!(past(&written, BUFFER), unknown);
            }
        }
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
        let staled = written.refused(&named(&[OTHER]), REFUSER);
        assert_eq!(staled, [OTHER]);
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        assert_eq!(of(&written, OTHER), Freshness::Stale);
        // Named again: already stale, still shown, so each writer is.
        assert_eq!(written.refused(&named(&[OTHER, OTHER]), REFUSER), [OTHER]);
        // A closed buffer it names is not written.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        assert!(written.refused(&named(&[BUFFER]), REFUSER).is_empty());
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        // A buffer no record named is not followed at all.
        assert!(written.refused(&named(&[0x10]), REFUSER).is_empty());
    }

    #[test]
    fn a_refused_dispatch_whose_writes_are_unknown_stales_every_open_buffer() {
        for (mut written, unknown) in rules() {
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, UAV));
            let staled = written.refused(&Writes::Unknown(Vec::new()), REFUSER);
            assert_eq!(staled, [BUFFER, OTHER]);
            assert_eq!(past(&written, BUFFER), unknown);
            assert_eq!(past(&written, OTHER), unknown);
        }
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
        // Stale wins over partial, under the old rule; the default reads
        // it partial, past the unknown work.
        written.refused(&Writes::Partly(vec![BUFFER]), REFUSER);
        let mut old = written.clone();
        old.unknown_stales = true;
        for (mut written, read) in [
            (old, (Freshness::Stale, false)),
            (written, (Freshness::Partial, true)),
        ] {
            written.refused(&Writes::Unknown(Vec::new()), REFUSER);
            assert_eq!(past(&written, BUFFER), read);
        }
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
        written.refused(&named(&[BUFFER]), REFUSER);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(unseen(&written), Freshness::Cpu);
        assert!(!risked(&written), "named writes miss these bytes");
        // One whose writes are not known: still the CPU's, for no view
        // read reaches its bytes, but counted.
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
        assert_eq!(unseen(&written), Freshness::Cpu);
        assert!(risked(&written));
        // An argument a view reaches is refused, not counted here.
        assert!(!written.unseen_past_unknown(&argument(BUFFER, Writer::Barrier)));
        // Opening it again forgets it.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        assert!(!risked(&written));
        // A made dispatch whose wave stopped is work not known too.
        written.made(Some(7), &Writes::Unknown(Vec::new()));
        assert_eq!(written.stops_read(&[true]), [(BUFFER, (Some(7), UNKNOWN))]);
        // Read past and counted under the default rule.
        assert_eq!(past(&written, BUFFER), (Freshness::Fresh, true));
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
        // Under the old rule only; the default reads it and counts it.
        for (mut written, stale) in [(old_rule(), true), (Written::default(), false)] {
            written.barrier(record(BUFFER, 0, UAV));
            written.refused(&Writes::Unknown(Vec::new()), REFUSER);
            let seen = argument(BUFFER, Writer::Barrier);
            let freshness = written.freshness(&seen);
            assert_eq!(freshness == Freshness::Stale, stale);
            assert_eq!(written.seen_past_unknown(&seen), !stale);
            let unseen = argument(BUFFER, Writer::Unseen);
            assert_eq!(written.freshness(&unseen), Freshness::Cpu);
        }
    }

    #[test]
    fn unknown_work_stales_only_the_views_its_tables_showed() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, INDIRECT));
        // Its tables showed a view over the argument's bytes in BUFFER,
        // and one in OTHER, which is closed.
        let seen = vec![view(BUFFER, BUFFER + 0x20, 4), view(OTHER, OTHER, 0x40)];
        assert_eq!(written.refused(&Writes::Unknown(seen), REFUSER), [BUFFER]);
        let over = argument(BUFFER, Writer::Barrier);
        assert_eq!(written.freshness(&over), Freshness::Stale);
        assert_eq!(written.first_staler(&over), Some(REFUSER));
        assert!(!written.seen_past_unknown(&over), "refused, not read");
        let beside = argument_at(BUFFER, BUFFER + 0x40);
        assert_eq!(written.freshness(&beside), Freshness::Fresh);
        assert!(written.seen_past_unknown(&beside));
        let closed = argument_at(OTHER, OTHER);
        assert_eq!(written.freshness(&closed), Freshness::Fresh);
        assert!(!written.seen_past_unknown(&closed), "closed: not run past");
        // A made dispatch of unknown writes whose wave stopped: the same.
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        let seen = vec![view(BUFFER, BUFFER + 0x20, 4)];
        written.made(Some(4), &Writes::Unknown(seen));
        assert_eq!(written.stops_read(&[true]), [(BUFFER, (Some(4), UNKNOWN))]);
        assert_eq!(written.freshness(&over), Freshness::Stale);
        assert_eq!(written.first_staler(&over), Some((Some(4), UNKNOWN)));
        assert!(written.seen_past_unknown(&beside));
    }

    #[test]
    fn a_seen_argument_past_unknown_work_is_fresh_and_counted() {
        let seen = argument(BUFFER, Writer::Barrier);
        // A mark, a stop of unknown writes, and work before the first
        // record each leave it read and counted.
        let mut marked = Written::default();
        marked.barrier(record(BUFFER, 0, UAV));
        assert!(!marked.seen_past_unknown(&seen), "nothing ran yet");
        let mark = (None, StaledBy::Refused(Unresolved::Marked));
        marked.refused(&Writes::Unknown(Vec::new()), mark);
        let mut stopped = Written::default();
        stopped.barrier(record(BUFFER, 0, UAV));
        stopped.made(None, &Writes::Unknown(Vec::new()));
        stopped.stops_read(&[true]);
        let mut first_open = Written::default();
        first_open.barrier(record(BUFFER, UAV, INDIRECT));
        for written in [&marked, &stopped, &first_open] {
            assert_eq!(written.freshness(&seen), Freshness::Fresh);
            assert!(written.seen_past_unknown(&seen));
            assert_eq!(written.first_staler(&seen), None);
        }
        // Partly written too: read as partial, and counted.
        marked.refused(&Writes::Partly(vec![BUFFER]), REFUSER);
        assert_eq!(marked.freshness(&seen), Freshness::Partial);
        assert!(marked.seen_past_unknown(&seen));
        // Opened again: no longer past it.
        marked.barrier(record(BUFFER, UAV, INDIRECT));
        marked.barrier(record(BUFFER, INDIRECT, UAV));
        assert!(!marked.seen_past_unknown(&seen));
        // An argument no view reaches is counted by its own rule.
        let unseen = argument(BUFFER, Writer::Unseen);
        assert!(!stopped.seen_past_unknown(&unseen));
        assert!(stopped.unseen_past_unknown(&unseen));
        // A lost barrier call: unordered, not read.
        stopped.lose();
        assert!(!stopped.seen_past_unknown(&seen));
    }

    #[test]
    fn the_old_rule_switch_leaves_a_seen_argument_stale_after_unknown_work() {
        let seen = argument(BUFFER, Writer::Barrier);
        let mut written = old_rule();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
        assert_eq!(written.freshness(&seen), Freshness::Stale);
        assert_eq!(written.first_staler(&seen), Some(REFUSER));
        assert!(!written.seen_past_unknown(&seen), "refused, not counted");
        // A stale range still names its own staler first.
        let named = (Some(2), StaledBy::Refused(Unresolved::Memory));
        written.refused(&Writes::Named(vec![view(BUFFER, BUFFER, 0x40)]), named);
        assert_eq!(written.first_staler(&seen), Some(named));
    }

    #[test]
    fn a_second_unknown_refusal_visits_no_buffer_and_changes_nothing() {
        for (mut written, unknown) in rules() {
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, UAV));
            assert_eq!(
                written.refused(&Writes::Unknown(Vec::new()), REFUSER),
                [BUFFER, OTHER]
            );
            let after_first = written.clone();
            assert!(written
                .refused(&Writes::Unknown(Vec::new()), REFUSER)
                .is_empty());
            assert_eq!(
                written.buffers, after_first.buffers,
                "marking again changes nothing"
            );
            assert_eq!(past(&written, BUFFER), unknown);
            assert_eq!(past(&written, OTHER), unknown);
        }
    }

    #[test]
    fn a_reopened_buffer_is_staled_again_by_the_next_unknown_refusal() {
        for (mut written, unknown) in rules() {
            written.barrier(record(BUFFER, 0, UAV));
            written.barrier(record(OTHER, 0, UAV));
            written.refused(&Writes::Unknown(Vec::new()), REFUSER);
            // Closed and opened again: fresh, and visited again.
            written.barrier(record(BUFFER, UAV, INDIRECT));
            assert!(
                written
                    .refused(&Writes::Unknown(Vec::new()), REFUSER)
                    .is_empty(),
                "closed"
            );
            written.barrier(record(BUFFER, INDIRECT, UAV));
            assert_eq!(past(&written, BUFFER), (Freshness::Fresh, false));
            assert_eq!(
                written.refused(&Writes::Unknown(Vec::new()), REFUSER),
                [BUFFER]
            );
            assert_eq!(past(&written, BUFFER), unknown);
            // An unordered access barrier between writes is no reopening.
            written.barrier(record(BUFFER, UAV, UAV));
            assert!(written
                .refused(&Writes::Unknown(Vec::new()), REFUSER)
                .is_empty());
        }
    }

    #[test]
    fn a_buffer_staled_by_named_or_stopped_work_is_or_is_not_visited_again() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        // Named writes leave it stale, but not by unknown work.
        written.refused(&named(&[BUFFER]), REFUSER);
        written.refused(&Writes::Partly(vec![OTHER]), REFUSER);
        assert_eq!(
            written.refused(&Writes::Unknown(Vec::new()), REFUSER),
            [BUFFER, OTHER]
        );
        // A stopped wave is unknown work: not visited again.
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        written.made(None, &Writes::Unknown(Vec::new()));
        written.stops_read(&[true]);
        // The default reads past it, counted; the old rule refuses it.
        assert_eq!(past(&written, BUFFER), (Freshness::Fresh, true));
        let mut old = written.clone();
        old.unknown_stales = true;
        assert_eq!(past(&old, BUFFER), (Freshness::Stale, false));
        assert!(written
            .refused(&Writes::Unknown(Vec::new()), REFUSER)
            .is_empty());
        // First seen open: stale by work replay did not follow.
        let mut first_open = Written::default();
        first_open.barrier(record(BUFFER, UAV, UAV));
        assert!(first_open
            .refused(&Writes::Unknown(Vec::new()), REFUSER)
            .is_empty());
    }

    /// The old [`Written::refused`], which walked every open buffer on an
    /// unknown refusal: the rule the set of buffers not yet unknown-stale
    /// must keep, first stalers among it. Returns what it left stale, as
    /// the old one did.
    fn refused_by_walk(written: &mut Written, writes: &Writes) -> Vec<u64> {
        let open: Vec<u64> = written.open.iter().copied().collect();
        let mut walked = match writes {
            Writes::Unknown(seen) => {
                for view in seen.iter().filter(|view| open.contains(&view.buffer)) {
                    written.stale_view(view, REFUSER);
                }
                for address in &open {
                    let opened = written.buffers.get_mut(address).expect("open is named");
                    opened.unknown.get_or_insert(REFUSER);
                }
                open
            }
            Writes::Named(views) => {
                let views = views.iter().filter(|view| open.contains(&view.buffer));
                views
                    .filter(|view| written.stale_view(view, REFUSER))
                    .map(|view| view.buffer)
                    .collect()
            }
            Writes::Partly(named) => {
                for address in named.iter().filter(|address| open.contains(address)) {
                    written.buffers.get_mut(address).expect("open").partial = true;
                }
                Vec::new()
            }
            Writes::Skipped => Vec::new(),
        };
        walked.sort_unstable();
        walked.dedup();
        walked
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
            // The same steps under the old rule for unknown work.
            let mut rule = old_rule();
            for _ in 0..STEPS_EACH {
                let pick = |steps: &mut Steps| ADDRESSES[steps.below(5) as usize];
                // A view at one of a few offsets in a picked buffer, of one
                // of a few lengths, none included.
                let pick_view = |steps: &mut Steps| {
                    let buffer = pick(steps);
                    let at = buffer + [0, 0x18, 0x40][steps.below(3) as usize];
                    view(buffer, at, [0, 0x10, 0x40][steps.below(3) as usize])
                };
                let before = old.clone();
                match steps.below(6) {
                    0 | 1 => {
                        let address = pick(&mut steps);
                        let access = [0, 0].map(|_| ACCESSES[steps.below(3) as usize]);
                        new.barrier(record(address, access[0], access[1]));
                        old.barrier(record(address, access[0], access[1]));
                        rule.barrier(record(address, access[0], access[1]));
                    }
                    2 => {
                        let writes = match steps.below(2) {
                            0 => Writes::Unknown(vec![pick_view(&mut steps)]),
                            _ => Writes::Named(vec![pick_view(&mut steps)]),
                        };
                        new.made(None, &writes);
                        old.made(None, &writes);
                        rule.made(None, &writes);
                    }
                    3 => {
                        let stopped: Vec<bool> =
                            (0..steps.below(3)).map(|_| steps.below(2) == 0).collect();
                        assert_eq!(new.stops_read(&stopped), old.stops_read(&stopped));
                        rule.stops_read(&stopped);
                    }
                    _ => {
                        let count = steps.below(3);
                        let views: Vec<ViewWrite> =
                            (0..count).map(|_| pick_view(&mut steps)).collect();
                        let named = views.iter().map(|view| view.buffer).collect();
                        let writes = match steps.below(4) {
                            0 => Writes::Unknown(views),
                            1 => Writes::Named(views),
                            2 => Writes::Skipped,
                            _ => Writes::Partly(named),
                        };
                        let shown = new.refused(&writes, REFUSER);
                        rule.refused(&writes, REFUSER);
                        let walked = refused_by_walk(&mut old, &writes);
                        let newly_unknown = |address: &u64| {
                            !matches!(writes, Writes::Unknown(_))
                                || before.buffers[address].unknown.is_none()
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
                    .filter(|address| new.buffers[address].unknown.is_none())
                    .collect();
                assert_eq!(new.open_not_unknown_stale, not_unknown_stale, "seed {seed}");
                // The old rule refuses exactly what the default refuses or
                // reads past unknown work.
                for &address in &ADDRESSES {
                    for offset in [0, 0x18, 0x40, 0x48] {
                        let argument = argument_at(address, address + offset);
                        let stale = rule.freshness(&argument) == Freshness::Stale;
                        let past = new.freshness(&argument) == Freshness::Stale
                            || new.seen_past_unknown(&argument);
                        assert_eq!(stale, past, "seed {seed} at {:#x}", argument.at);
                    }
                }
            }
        }
    }

    /// An argument of [`Writer::Barrier`] at `at` in `buffer`.
    fn argument_at(buffer: u64, at: u64) -> Argument {
        Argument {
            at,
            buffer,
            writer: Writer::Barrier,
        }
    }

    #[test]
    fn a_refused_writer_stales_only_the_bytes_its_views_name() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        let views = vec![view(BUFFER, BUFFER + 0x100, 0x100)];
        assert_eq!(written.refused(&Writes::Named(views), REFUSER), [BUFFER]);
        let inside = argument_at(BUFFER, BUFFER + 0x1c0);
        assert_eq!(written.freshness(&inside), Freshness::Stale);
        // Elsewhere in the same buffer: fresh, before and after the view.
        assert_eq!(of(&written, BUFFER), Freshness::Fresh);
        let after = argument_at(BUFFER, BUFFER + 0x200);
        assert_eq!(written.freshness(&after), Freshness::Fresh);
        assert_eq!(staler(&written, BUFFER), None);
    }

    #[test]
    fn an_argument_straddling_a_stale_range_s_edge_is_stale() {
        const START: u64 = BUFFER + 0x100;
        const END: u64 = START + 0x40;
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(
            &Writes::Named(vec![view(BUFFER, START, END - START)]),
            REFUSER,
        );
        let at = |at| written.freshness(&argument_at(BUFFER, at));
        assert_eq!(
            at(START - MESH_ARGUMENT_BYTES),
            Freshness::Fresh,
            "ends at it"
        );
        assert_eq!(
            at(START - MESH_ARGUMENT_BYTES + 1),
            Freshness::Stale,
            "last byte in"
        );
        assert_eq!(at(START), Freshness::Stale);
        assert_eq!(at(END - 1), Freshness::Stale, "first byte in");
        assert_eq!(at(END), Freshness::Fresh, "starts after it");
    }

    #[test]
    fn a_view_in_two_buffers_stales_each_open_one() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        // One view over the end of one buffer and the start of the next.
        let across = |buffer| view(buffer, OTHER - 0x10, 0x40);
        let writes = Writes::Named(vec![across(BUFFER), across(OTHER)]);
        assert_eq!(written.refused(&writes, REFUSER), [BUFFER, OTHER]);
        let stale = |at| written.freshness(&argument_at(BUFFER, at));
        assert_eq!(stale(OTHER - 0x10), Freshness::Stale);
        assert_eq!(
            written.freshness(&argument_at(OTHER, OTHER + 0x20)),
            Freshness::Stale
        );
        // Only an open one.
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, INDIRECT));
        assert_eq!(written.refused(&writes, REFUSER), [BUFFER]);
        let other = argument_at(OTHER, OTHER + 0x20);
        assert_eq!(written.freshness(&other), Freshness::Fresh);
    }

    #[test]
    fn a_buffer_past_its_range_cap_is_stale_whole_and_counted() {
        use super::super::stale_bytes::STALE_RANGES_EACH_BUFFER;
        /// Apart, so no two ranges touch.
        const STRIDE: u64 = 2;
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        let far = BUFFER + 0x10_0000;
        for n in 0..STALE_RANGES_EACH_BUFFER as u64 {
            written.refused(
                &Writes::Named(vec![view(BUFFER, far + n * STRIDE, 1)]),
                REFUSER,
            );
        }
        assert_eq!(
            of(&written, BUFFER),
            Freshness::Fresh,
            "its bytes not named"
        );
        assert_eq!(written.counts().ranges_overflowed, 0);
        let past = (Some(2), StaledBy::Refused(Unresolved::Marked));
        let next = far + STALE_RANGES_EACH_BUFFER as u64 * STRIDE;
        written.refused(&Writes::Named(vec![view(BUFFER, next, 1)]), past);
        assert_eq!(of(&written, BUFFER), Freshness::Stale, "stale whole");
        assert_eq!(staler(&written, BUFFER), Some(past));
        let counts = written.counts();
        assert_eq!((counts.ranges_overflowed, counts.stale_ranges), (1, 0));
        assert_eq!(counts.stale_ranges_most, STALE_RANGES_EACH_BUFFER);
        // Later inserts change nothing.
        written.refused(&named(&[BUFFER]), REFUSER);
        assert_eq!(written.counts().stale_ranges, 0);
        assert_eq!(staler(&written, BUFFER), Some(past));
    }

    #[test]
    fn opening_a_buffer_again_forgets_its_stale_ranges_and_its_whole_mark() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.refused(&named(&[BUFFER]), REFUSER);
        let mut whole = written.clone();
        whole.buffers.get_mut(&BUFFER).unwrap().whole = Some(REFUSER);
        for mut written in [written, whole] {
            // An unordered access barrier between writes is no reopening;
            // closing keeps it.
            written.barrier(record(BUFFER, UAV, UAV));
            assert_eq!(of(&written, BUFFER), Freshness::Stale);
            written.barrier(record(BUFFER, UAV, INDIRECT));
            assert_eq!(of(&written, BUFFER), Freshness::Stale);
            written.barrier(record(BUFFER, INDIRECT, UAV));
            assert_eq!(of(&written, BUFFER), Freshness::Fresh);
            assert_eq!(written.counts().stale_ranges, 0);
        }
    }

    #[test]
    fn the_first_staler_is_that_of_the_argument_s_own_bytes() {
        let first = (Some(1), StaledBy::Refused(Unresolved::Memory));
        let second = (Some(2), StaledBy::Refused(Unresolved::PipelineCompiling));
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        // The first refusal reaches other bytes of the buffer; the second
        // the argument's.
        written.refused(&Writes::Named(vec![view(BUFFER, BUFFER + 0x80, 4)]), first);
        written.refused(&Writes::Named(vec![view(BUFFER, BUFFER, 0x40)]), second);
        assert_eq!(staler(&written, BUFFER), Some(second));
        let at_first = argument_at(BUFFER, BUFFER + 0x7c);
        assert_eq!(
            written.first_staler(&at_first),
            Some(first),
            "lowest byte's"
        );
        // Not stale: none.
        let fresh = argument_at(BUFFER, BUFFER + 0x90);
        assert_eq!(written.first_staler(&fresh), None);
    }

    #[test]
    fn a_stopped_dispatch_stales_the_views_kept_with_it_in_their_opening() {
        let mut written = Written::default();
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        let views = vec![view(BUFFER, BUFFER, 0x40), view(OTHER, OTHER, 0x40)];
        written.made(Some(5), &Writes::Named(views));
        // OTHER is opened again before the stops are read: only BUFFER.
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.barrier(record(OTHER, INDIRECT, UAV));
        assert_eq!(written.stops_read(&[true]), [(BUFFER, (Some(5), NAMED))]);
        assert_eq!(of(&written, BUFFER), Freshness::Stale);
        assert_eq!(of(&written, OTHER), Freshness::Fresh);
        let far = argument_at(BUFFER, BUFFER + 0x40);
        assert_eq!(written.freshness(&far), Freshness::Fresh, "past its view");
    }

    #[test]
    fn its_counts_are_running_totals() {
        let mut written = Written::default();
        assert_eq!(written.counts(), WrittenCounts::default());
        written.barrier(record(BUFFER, 0, UAV));
        written.barrier(record(OTHER, 0, UAV));
        written.barrier(record(OTHER, UAV, INDIRECT));
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
        written.refused(&Writes::Unknown(Vec::new()), REFUSER);
        written.refused(&named(&[BUFFER]), REFUSER);
        written.refused(&Writes::Partly(vec![0x10]), REFUSER);
        // A second range in it, then a reopening that drops both.
        let far = Writes::Named(vec![view(BUFFER, BUFFER + 0x200, 0x10)]);
        written.refused(&far, REFUSER);
        assert_eq!(written.counts().stale_ranges, 2);
        written.barrier(record(BUFFER, UAV, INDIRECT));
        written.barrier(record(BUFFER, INDIRECT, UAV));
        let counts = WrittenCounts {
            open: 1,
            open_most: 2,
            refused_unknown: 2,
            refused_named: 3,
            stale_ranges: 0,
            stale_ranges_most: 2,
            ranges_overflowed: 0,
            reopenings: 1,
            region_writes: RegionWrites::default(),
        };
        assert_eq!(written.counts(), counts);
        assert_eq!(
            counts.to_string(),
            "buffers open 1 (most 2), refusals of unknown writes 2 of named writes 3, \
             stale ranges 0 (most 2), range caps hit 0, reopenings 1, dispatch writes in all \
             buffers: named 0x0 bytes in 0 views by 0 dispatches, unnamed by 0 dispatches in 0 \
             buffers, partly by 0 dispatches in 0 buffers, skipped 0 dispatches"
        );
    }

    #[test]
    fn made_dispatches_count_named_unnamed_partly_and_skipped_writers_apart() {
        let mut written = Written::default();
        let views = vec![view(BUFFER, BUFFER, 0x40), view(OTHER, OTHER, 0x10)];
        written.made(Some(1), &Writes::Named(views.clone()));
        written.made(Some(1), &Writes::Named(views[..1].to_vec()));
        written.made(Some(2), &Writes::Unknown(views.clone()));
        written.made(Some(2), &Writes::Unknown(views[..1].to_vec()));
        written.made(Some(3), &Writes::Skipped);
        written.made(Some(4), &Writes::Partly(vec![BUFFER, OTHER]));
        written.made(Some(4), &Writes::Partly(vec![BUFFER]));
        assert_eq!(
            written.counts().region_writes,
            RegionWrites {
                named_bytes: 0x90,
                named_views: 3,
                named_dispatches: 2,
                unnamed_dispatches: 2,
                unnamed_buffers: 2,
                partly_dispatches: 2,
                partly_buffers: 2,
                skipped_dispatches: 1,
            }
        );
        // A refused dispatch writes nothing.
        written.refused(&Writes::Named(views), REFUSER);
        assert_eq!(written.counts().region_writes.named_dispatches, 2);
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
