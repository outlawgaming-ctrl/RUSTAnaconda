//! Compute root tables read at the execute, as pure logic: evidence of
//! which buffers a refused compute dispatch may write
//! (docs/shader-draw-form.md §12.4 step 7).
//!
//! A root table's handle is a title address, and the table holds the
//! console's 32-byte descriptors there ([`DESCRIPTOR_BYTES`]). The queue
//! reads each table a logged dispatch binds when its list is executed, as
//! it reads an indirect mesh count, every slot its program's launch rows
//! name and at least the first [`DESCRIPTORS_READ`] ([`descriptors_wanted`],
//! docs/shader-draw-form.md §12.4 step 41),
//! and keeps them on the recording ([`super::Recording::dispatch_tables`])
//! for the dispatch's log line, each with its eight raw dwords (compute
//! replay plan E: some slots hold small numbers, not V#s, and one program
//! reads a slot as eight dwords). Each descriptor's first four dwords are
//! also read as a buffer descriptor (V#), as a scalar load reads one
//! ([`anaconda_wave::memory::scalar_descriptor`]); anything else is not a
//! buffer. A buffer whose bytes overlap a buffer marked GPU-written, or an
//! indirect mesh arguments buffer seen this run ([`WriteTargets`]), is a
//! candidate for the pass that writes them. The read is unordered with the
//! title's own writes: evidence only, never a dispatch's input.
//!
//! The tables of every dispatch, direct or indirect, under a program that
//! has an entry are read the same way ([`WantedTables::made`]): a host-made
//! view's record in a slot the program names is where the dispatch's
//! buffers are found (compute replay plan D). Those reads are a
//! dispatch's input: the title wrote its tables when it recorded the list,
//! before the execute.
//!
//! The tables of every other dispatch not after a mark are read too
//! ([`WantedTables::writers`]): a refused dispatch whose tables were read
//! may write only the bytes of the host's writable records in them, in the
//! buffers those overlap ([`TableRead::writes_through`]), so replay leaves
//! only those bytes stale (docs/shader-draw-form.md §12.4 steps 18 and
//! 47), and of those only the records in the slots its program stores
//! through (step 33). Each
//! writable record read is kept in [`WriteTargets`] for the run: an
//! indirect argument no such view overlaps is read as the CPU's.
//!
//! A dispatch whose program's launch names the view heap's base (a kind 5
//! row) has the bound view heap's first records read the same way, as one
//! more table at [`VIEW_HEAP_INDEX`] ([`dispatch_tables`]): what it may
//! write through them is named as a table's is (docs/shader-draw-form.md
//! §12.4 step 21).

use super::indirect::{Argument, ViewWrite, Writer};
use super::replay::{groups_in_all, may_be_shown, FirstDispatches, FirstMeshIndirects};
use super::view::{descriptor_bytes, BufferView, DESCRIPTOR_BYTES};
use super::{
    u32_at, Bound, Command, ComputeForm, ProgramSlots, ProgramWrites, Recording,
    MESH_ARGUMENT_BYTES, WORD_BYTES,
};
use anaconda_pipeline::launch::SlotMask;
use anaconda_wave::memory::scalar_descriptor;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Descriptors read at the start of each table by default: run 223/224
/// saw a compute program load its store target from slot 4 and read slot 2
/// as eight dwords (compute replay plan §13.1), so eight, past both. The
/// view heap's first records, a graphics table, and a table of a program
/// whose rows name fewer slots or were not read are read this far
/// ([`descriptors_wanted`]).
pub const DESCRIPTORS_READ: usize = 8;

/// The bytes read of each table by default.
pub const TABLE_READ_BYTES: u64 = (DESCRIPTORS_READ * DESCRIPTOR_BYTES) as u64;

/// The most descriptors read of one table, 16 KiB: a program whose rows
/// name a slot past them has that slot left unread, logged once a program
/// (docs/shader-draw-form.md §12.4 steps 41 and 135). The highest slot seen
/// named is 260; a table is read only as far as its program names.
pub const SLOTS_READ_MOST: usize = 512;

/// How many descriptors the queue reads of the table at root parameter
/// `index` for a dispatch whose program kept `slots` on its recording:
/// every slot its launch rows name ([`ProgramSlots::slots_named`]), at
/// least [`DESCRIPTORS_READ`] and at most [`SLOTS_READ_MOST`]; the view
/// heap's, or a program with no entry, keep [`DESCRIPTORS_READ`].
pub fn descriptors_wanted(slots: Option<&ProgramSlots>, index: u32) -> usize {
    let named = slots
        .zip(usize::try_from(index).ok())
        .and_then(|(slots, index)| slots.slots_named.get(index))
        .map_or(0, |&count| usize::from(count));
    named.clamp(DESCRIPTORS_READ, SLOTS_READ_MOST)
}

// A slot mask ([`SlotMask`]) holds a bit for each descriptor read by
// default.
const _: () = assert!(DESCRIPTORS_READ <= SlotMask::SLOTS as usize);

/// The root parameter index the view heap's read is kept under among a
/// dispatch's table reads: past every root parameter D3D12 has, so no
/// slot a program's rows name finds it.
pub const VIEW_HEAP_INDEX: u32 = u32::MAX;

/// The tables the queue reads for a dispatch with the state `bound`
/// holds, by root parameter index: its compute root tables, and the
/// bound view heap's start at [`VIEW_HEAP_INDEX`] when
/// [`view_heap_read`] gives one.
// shortcut: only the heap's first records are read, as a table's; read the
// records a program reaches when one loads past them at fixed offsets.
pub fn dispatch_tables(bound: &Bound) -> BTreeMap<u32, u64> {
    let mut tables = bound.compute_tables.clone();
    if let Some(start) = view_heap_read(bound) {
        tables.insert(VIEW_HEAP_INDEX, start);
    }
    tables
}

/// The bound view heap's start, when the queue reads its first records
/// for a dispatch with the state `bound` holds: its program's launch
/// names the heap ([`super::ComputePipeline::view_heap`]) and its writes
/// may be named by them. A program whose writes are not known (a partial
/// writer's among them, [`ProgramWrites::PartlyUnknown`]) gets no
/// heap read: it could name nothing, and the heap's first records are
/// not records it is shown to use, so their writable views are kept out
/// of [`WriteTargets`].
pub fn view_heap_read(bound: &Bound) -> Option<u64> {
    let names_heap = bound.compute.is_some_and(|c| {
        c.view_heap && matches!(c.writes, ProgramWrites::Named | ProgramWrites::Partly)
    });
    bound
        .view_heap
        .filter(|_| names_heap)
        .map(|heap| heap.start)
}

/// Dwords of a buffer descriptor (V#), at the start of a descriptor.
const V_DWORDS: usize = 4;

/// Dwords of one descriptor, all logged raw.
pub const DESCRIPTOR_DWORDS: usize = DESCRIPTOR_BYTES / WORD_BYTES;

/// Buffers seen this run that a compute pass may write: those marked
/// GPU-written, and the indirect mesh arguments buffers, each by its title
/// address and width; the writable views read from a dispatch's root
/// tables, each by its first byte and width; the descriptors whose last
/// unordered-access view creation the host did not serve; and those whose
/// last buffer or shader-resource view creation it did not serve.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteTargets {
    gpu_written: Ranges,
    mesh_arguments: Ranges,
    writable_views: Ranges,
    unserved_views: BTreeSet<u64>,
    unserved_reads: BTreeSet<u64>,
}

/// Ranges of title memory by first byte, each with its width, and the
/// widest ever held: a range that ends past a byte starts no more than
/// that before it, so a lookup scans only those.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Ranges {
    widths: BTreeMap<u64, u64>,
    widest: u64,
}

impl Ranges {
    const fn new() -> Ranges {
        Ranges {
            widths: BTreeMap::new(),
            widest: 0,
        }
    }

    /// Holds `bytes` at `at`: in place of what it held there, or, when
    /// `keep_wider`, the wider of the two.
    fn insert(&mut self, at: u64, bytes: u64, keep_wider: bool) {
        let width = self.widths.entry(at).or_default();
        *width = if keep_wider {
            (*width).max(bytes)
        } else {
            bytes
        };
        self.widest = self.widest.max(bytes);
    }

    /// Forgets every range that starts among the `bytes` at `base`. The
    /// widest ever held stays: it only bounds a lookup's scan.
    fn remove_within(&mut self, base: u64, bytes: u64) {
        let starts: Vec<u64> = self
            .widths
            .range(base..base.saturating_add(bytes.max(1)))
            .map(|(&at, _)| at)
            .collect();
        for at in starts {
            self.widths.remove(&at);
        }
    }

    /// How many it holds, and the widest ever held.
    fn counts(&self) -> RangeCounts {
        RangeCounts {
            entries: self.widths.len(),
            widest: self.widest,
        }
    }

    /// The first bytes of the ranges that the `bytes` at `base` overlap,
    /// lowest first: none when `bytes` is 0.
    fn overlapping(&self, base: u64, bytes: u64) -> impl Iterator<Item = u64> + '_ {
        let from = base.saturating_sub(self.widest);
        let end = base.saturating_add(bytes).max(from);
        self.widths
            .range(from..end)
            .filter(move |&(&at, &len)| bytes != 0 && base < at.saturating_add(len))
            .map(|(&at, _)| at)
    }
}

/// How many ranges of one kind [`WriteTargets`] holds, and the widest
/// ever held, in bytes: a lookup scans back that far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RangeCounts {
    /// Ranges held, one per first byte.
    pub entries: usize,
    /// The widest range ever held, in bytes.
    pub widest: u64,
}

/// What [`WriteTargets`] holds, for the run's measure line
/// (docs/shader-draw-form.md §12.4 step 20): read off its maps' lengths
/// and running maxima, so reading it walks nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TargetCounts {
    /// The writable views read from root tables.
    pub writable_views: RangeCounts,
    /// The buffers marked GPU-written.
    pub gpu_written: RangeCounts,
}

impl fmt::Display for TargetCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [views, written] = [self.writable_views, self.gpu_written];
        write!(
            f,
            "writable views {} widest {} bytes, GPU-written buffers {} widest {} bytes",
            views.entries, views.widest, written.entries, written.widest
        )
    }
}

/// Which kinds of [`WriteTargets`] a range overlaps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overlaps {
    pub gpu_written: bool,
    pub mesh_arguments: bool,
}

impl WriteTargets {
    /// None yet.
    pub const fn new() -> WriteTargets {
        WriteTargets {
            gpu_written: Ranges::new(),
            mesh_arguments: Ranges::new(),
            writable_views: Ranges::new(),
            unserved_views: BTreeSet::new(),
            unserved_reads: BTreeSet::new(),
        }
    }

    /// How many writable views and GPU-written buffers it holds, and the
    /// widest of each.
    pub fn counts(&self) -> TargetCounts {
        TargetCounts {
            writable_views: self.writable_views.counts(),
            gpu_written: self.gpu_written.counts(),
        }
    }

    /// Notes the buffer of `bytes` at `address` as marked GPU-written.
    pub fn add_gpu_written(&mut self, address: u64, bytes: u64) {
        self.gpu_written.insert(address, bytes, false);
    }

    /// Notes the buffer of `bytes` at `address` as an indirect mesh
    /// arguments buffer.
    pub fn add_mesh_arguments(&mut self, address: u64, bytes: u64) {
        self.mesh_arguments.insert(address, bytes, false);
    }

    /// Forgets the buffer of `bytes` at `address`, which the title released
    /// for good (docs/shader-draw-form.md §12.4 step 66), and the writable
    /// views read inside it: a buffer made later at the same address starts
    /// as one never marked. Every range starting there goes, so a buffer of
    /// no width is forgotten too.
    pub fn released(&mut self, address: u64, bytes: u64) {
        for ranges in [
            &mut self.gpu_written,
            &mut self.mesh_arguments,
            &mut self.writable_views,
        ] {
            ranges.remove_within(address, bytes);
        }
    }

    /// Keeps each writable view `read` holds, for the rest of the run.
    /// A view read again at the same first byte keeps the wider width.
    pub fn add_writable_views(&mut self, read: &TableRead) {
        for view in read.writable_views() {
            self.writable_views.insert(view.address, view.bytes(), true);
        }
    }

    /// Notes an unordered-access view creation into the descriptor at
    /// title address `descriptor`, `served` or not: an unserved one leaves
    /// bytes there (a handle number, zeros, an older record) that do not
    /// name the buffer the title's GPU writes through it. A texture's view
    /// is noted as not served too, though its T# is written: the T# does
    /// not say that it is written (docs/shader-draw-form.md §12.4 step 83).
    /// "Not served" below holds both. A served one takes away the note of
    /// either kind, as [`Self::read_view_created`]'s does: only the last view
    /// created there is in the descriptor (step 122).
    // Every unserved descriptor copy notes its destinations here too, so
    // a copy of an unserved descriptor is unserved where it lands
    // (§12.4 step 40). shortcut: a copy into no heap the device made
    // notes only its first destination; upgrade when copies are served.
    pub fn view_created(&mut self, descriptor: u64, served: bool) {
        if served {
            self.served(descriptor);
        } else {
            self.unserved_views.insert(descriptor);
        }
    }

    /// Takes away what was noted of each view that began in the bytes the
    /// one now made at `descriptor` fills: memory used again may have held
    /// descriptors at other offsets, and a slot is found by any note in it.
    fn served(&mut self, descriptor: u64) {
        let filled = descriptor..descriptor.saturating_add(DESCRIPTOR_BYTES as u64);
        for noted in [&mut self.unserved_views, &mut self.unserved_reads] {
            while let Some(&at) = noted.range(filled.clone()).next() {
                noted.remove(&at);
            }
        }
    }

    /// Notes a buffer or shader-resource view creation into the
    /// descriptor at title address `descriptor`, `served` or not: an
    /// unserved one leaves bytes there (zeros, an older record) that do
    /// not name the view the title's GPU reads through it. Kept apart
    /// from [`Self::view_created`]'s, as the title's GPU writes nothing
    /// through such a view (docs/shader-draw-form.md §12.4 step 38).
    // An unserved constant buffer view is noted here too (§12.4 step 40);
    // copies are noted through view_created.
    pub fn read_view_created(&mut self, descriptor: u64, served: bool) {
        if served {
            self.served(descriptor);
        } else {
            self.unserved_reads.insert(descriptor);
        }
    }

    /// Whether an unordered-access view creation the host did not serve
    /// last named a descriptor among the `bytes` at `base`.
    fn unserved_in(&self, base: u64, bytes: u64) -> bool {
        let end = base.saturating_add(bytes);
        self.unserved_views.range(base..end).next().is_some()
    }

    /// Whether the last view made or copied into the descriptor at title
    /// address `descriptor` is one the host did not serve.
    pub fn unserved(&self, descriptor: u64) -> bool {
        self.unserved_views.contains(&descriptor) || self.unserved_reads.contains(&descriptor)
    }

    /// Whether a writable view read from a table so far overlaps the
    /// `bytes` at `base`: whether the title's GPU is seen to be able to
    /// write them. Overlap, not cover: a view that reaches one of the
    /// bytes may write it.
    pub fn writable(&self, base: u64, bytes: u64) -> bool {
        self.writable_views
            .overlapping(base, bytes)
            .next()
            .is_some()
    }

    /// Which kinds of buffer the `bytes` at `base` overlap: none when
    /// `bytes` is 0.
    pub fn overlaps(&self, base: u64, bytes: u64) -> Overlaps {
        let any = |ranges: &Ranges| ranges.overlapping(base, bytes).next().is_some();
        Overlaps {
            gpu_written: any(&self.gpu_written),
            mesh_arguments: any(&self.mesh_arguments),
        }
    }

    /// An indirect compute or mesh dispatch's `argument` as the title's GPU
    /// is seen to write it (docs/shader-draw-form.md §12.4 steps 18 and
    /// 19): a buffer barrier's mark holds only where a writable view read
    /// so far overlaps its three counts; elsewhere it is
    /// [`Writer::Unseen`], the CPU's whatever stales its buffer
    /// (`Hatch::ComputeIndirectAssumed`, `Hatch::MeshIndirectAssumed`). The
    /// views are this run's so far, so an argument whose writer's tables
    /// are first read in a later execute is the CPU's until then and
    /// GPU-written after; nothing logs that change. A copy's mark is kept: the copy landed out of order either way. Both
    /// kinds take three u32 counts, so one width serves them.
    pub fn seen_argument(&self, argument: Argument) -> Argument {
        // Only a barrier's mark is tested: the lookup is skipped for the rest.
        match argument.writer {
            Writer::Barrier if !self.writable(argument.at, MESH_ARGUMENT_BYTES) => Argument {
                writer: Writer::Unseen,
                ..argument
            },
            _ => argument,
        }
    }

    /// The title addresses of the buffers marked GPU-written that the
    /// `bytes` at `base` overlap, lowest first.
    pub fn gpu_written_in(&self, base: u64, bytes: u64) -> Vec<u64> {
        self.gpu_written.overlapping(base, bytes).collect()
    }
}

/// One descriptor read from a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableDescriptor {
    /// A buffer descriptor: its base address, the bytes it bounds, and
    /// which [`WriteTargets`] those overlap; `None` when the read was not
    /// checked against them, which its line says.
    Buffer {
        base: u64,
        bytes: u64,
        overlaps: Option<Overlaps>,
    },
    /// Not a buffer descriptor (an image's, or a swizzled buffer).
    NotBuffer,
}

impl fmt::Display for TableDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::Buffer {
            base,
            bytes,
            overlaps,
        } = *self
        else {
            return write!(f, "not a buffer");
        };
        write!(f, "{base:#x}+{bytes:#x}")?;
        // Unchecked is not "no candidate": the line says which it is.
        let Some(overlaps) = overlaps else {
            return write!(f, " writes unchecked");
        };
        let kinds: Vec<_> = [
            (overlaps.gpu_written, "GPU-written"),
            (overlaps.mesh_arguments, "mesh arguments"),
        ]
        .into_iter()
        .filter_map(|(on, kind)| on.then_some(kind))
        .collect();
        if !kinds.is_empty() {
            write!(f, " writes candidate ({})", kinds.join(", "))?;
        }
        Ok(())
    }
}

/// One descriptor read from a table: its raw dwords, and what they decode
/// to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadDescriptor {
    /// All its dwords, as they were read.
    pub raw: [u32; DESCRIPTOR_DWORDS],
    /// Its first dwords read as a buffer descriptor.
    pub decoded: TableDescriptor,
}

impl ReadDescriptor {
    /// The descriptor of the dwords `raw`, its buffer checked against
    /// `checked` when there are any to check it against.
    pub(super) fn of(
        raw: [u32; DESCRIPTOR_DWORDS],
        checked: Option<&WriteTargets>,
    ) -> ReadDescriptor {
        let v_sharp = std::array::from_fn::<_, V_DWORDS, _>(|i| raw[i]);
        let decoded = match scalar_descriptor(v_sharp) {
            Ok(buffer) => {
                let bytes = buffer.bound.map_or(u64::from(u32::MAX), u64::from);
                TableDescriptor::Buffer {
                    base: buffer.base,
                    bytes,
                    overlaps: checked.map(|t| t.overlaps(buffer.base, bytes)),
                }
            }
            Err(_) => TableDescriptor::NotBuffer,
        };
        ReadDescriptor { raw, decoded }
    }

    /// The view the host's record in it says
    /// ([`BufferView::from_descriptor`]), or `None` for bytes the host did
    /// not write.
    pub(super) fn recorded(&self) -> Option<BufferView> {
        // On the stack: it is asked more than once for each descriptor of
        // every dispatch whose tables are read.
        BufferView::from_descriptor(&descriptor_bytes(self.raw))
    }

    /// The writable view the host's record in it says (dword 4 holds
    /// [`super::view::WRITABLE_TAG`]), or `None` for a read-only record or
    /// bytes the host did not write.
    pub fn writable_view(&self) -> Option<BufferView> {
        self.recorded().filter(|view| view.writable)
    }

    /// Whether its first dwords are a buffer descriptor of `num_records`
    /// 0, which names no bytes: by the RDNA 2 range checks
    /// (`anaconda_wave::memory`'s), every index and offset is out of range
    /// of 0 records under each `OOB_SELECT`, stride or none (0 and 1 check
    /// the index against `num_records`, 3 the offset, and 2 is out when
    /// `num_records` is 0), so every load through it reads 0 and every
    /// store and atomic is dropped, whatever its base. Eight zero dwords
    /// are one (docs/shader-draw-form.md §12.4 steps 38 and 40).
    pub fn names_no_bytes(&self) -> bool {
        matches!(self.decoded, TableDescriptor::Buffer { bytes: 0, .. })
    }

    /// Whether what a dispatch may write through it is known: it holds a
    /// host's record, a buffer of no bytes ([`Self::names_no_bytes`]), or
    /// no buffer descriptor (an image's). Any
    /// other buffer descriptor (a V# of some records the title wrote
    /// itself, or a handle number read as one) may name a buffer the
    /// title's GPU writes that no record shows.
    // An image descriptor of a shader resource view writes nothing. One of
    // an unordered-access view has the same form, so its creation is noted
    // as not served ([`WriteTargets::view_created`]).
    // shortcut: the title's own copy of one is not found by that note and
    // counts as writing nothing. What a dispatch stores through it stays in
    // the host's texture (docs/shader-draw-form.md §11.10, Limits), so that
    // holds until those texels reach the title's memory.
    fn writes_known(&self) -> bool {
        self.names_no_bytes()
            || self.decoded == TableDescriptor::NotBuffer
            || self.recorded().is_some()
    }
}

impl fmt::Display for ReadDescriptor {
    /// The decode, then the raw dwords in hex without a prefix.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let raw: Vec<_> = self.raw.iter().map(|d| format!("{d:x}")).collect();
        write!(f, "{} raw [{}]", self.decoded, raw.join(" "))
    }
}

/// What the queue read of one root table a logged dispatch binds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableRead {
    /// The root parameter index.
    pub index: u32,
    /// The table's handle: its title address.
    pub handle: u64,
    /// Its descriptors read ([`descriptors_wanted`], or fewer where its
    /// readable bytes end), `None` when not one could be read.
    pub descriptors: Option<Vec<ReadDescriptor>>,
    /// The slots, a bit for each, through which what a dispatch may write
    /// is not known: each holds a buffer descriptor the host did not
    /// write ([`ReadDescriptor::writes_known`]), an unordered-access view
    /// creation the host did not serve last named it, or it was not read
    /// (every slot when the table's bytes could not be read, and every bit
    /// at or past the descriptors read: the view heap's eight, a table read
    /// as a prefix, a table whose rows name fewer slots than a store
    /// reaches).
    pub unknown_slots: SlotMask,
    /// Each slot with a bit in a [`SlotMask`] holding a writable view, with
    /// the view's bytes in each buffer marked GPU-written it overlaps, in
    /// slot order: what a dispatch may write through that slot.
    pub slot_writes: Vec<(u16, ViewWrite)>,
    /// The slots read that a view creation of any kind the host did not
    /// serve last named, lowest first: what they hold, zeros included, is
    /// not the view the title's GPU uses there
    /// (docs/shader-draw-form.md §12.4 step 38). A list, not a mask: any
    /// slot read may be named, past a mask's bits too.
    pub unserved_slots: Vec<u16>,
}

impl TableRead {
    /// The read of table `index` at `handle` from `bytes`, each whole
    /// descriptor of them when they could be read, each buffer checked
    /// against `targets` when `logged`, and what a dispatch may write
    /// through it named from `targets` always. Only a logged read is
    /// checked: the check is for its line, and walks the targets below
    /// each buffer.
    pub fn of(
        index: u32,
        handle: u64,
        bytes: Option<&[u8]>,
        targets: &WriteTargets,
        logged: bool,
    ) -> TableRead {
        let checked = logged.then_some(targets);
        let descriptors = bytes.map(|bytes| {
            bytes
                .chunks_exact(DESCRIPTOR_BYTES)
                .map(|d| {
                    let raw = std::array::from_fn(|i| u32_at(d, i * WORD_BYTES));
                    ReadDescriptor::of(raw, checked)
                })
                .collect::<Vec<_>>()
        });
        let (unknown_slots, slot_writes) = match descriptors.as_deref() {
            Some(read) => slots_written(handle, read, targets),
            None => (SlotMask::ALL, Vec::new()),
        };
        let read = descriptors.as_ref().map_or(0, Vec::len);
        TableRead {
            index,
            handle,
            descriptors,
            unknown_slots,
            slot_writes,
            unserved_slots: slots_unserved(handle, read, targets),
        }
    }

    /// Whether a view creation the host did not serve last named `slot`
    /// ([`Self::unserved_slots`]); never for a slot past those read.
    pub fn slot_unserved(&self, slot: u16) -> bool {
        self.unserved_slots.binary_search(&slot).is_ok()
    }

    /// The writable views in the slots of `slots`, a bit for each, each in
    /// every buffer marked GPU-written it overlaps, lowest first, once
    /// each: what a dispatch that stores only through those slots may
    /// write through the table (§12.4 step 47). `None` when that is not
    /// known: the table was not read, or one of those slots is unknown
    /// ([`Self::unknown_slots`]). Other slots are neither tested nor
    /// named (docs/shader-draw-form.md §12.4 step 33).
    pub fn writes_through(&self, slots: SlotMask) -> Option<Vec<ViewWrite>> {
        if self.descriptors.is_none() || self.unknown_slots.meets(slots) {
            return None;
        }
        let mut writes: Vec<ViewWrite> = self
            .slot_writes
            .iter()
            .filter(|&&(slot, _)| slots.contains(slot))
            .map(|&(_, view)| view)
            .collect();
        writes.sort_unstable();
        writes.dedup();
        Some(writes)
    }

    /// The first of `slots` that holds a view the host made read only: a
    /// store through it would land, as a wave reads no tag, and be named by
    /// nothing above (docs/shader-draw-form.md §12.4 step 118).
    pub fn read_only_in(&self, slots: SlotMask) -> Option<u16> {
        let descriptors = self.descriptors.as_deref().unwrap_or_default();
        let read_only = |d: &ReadDescriptor| d.recorded().is_some_and(|view| !view.writable);
        (0..SlotMask::SLOTS)
            .zip(descriptors)
            .find(|&(slot, descriptor)| slots.contains(slot) && read_only(descriptor))
            .map(|(slot, _)| slot)
    }

    /// Every writable view in its slots, each in every buffer marked
    /// GPU-written it overlaps, whatever slots a program stores through:
    /// what a dispatch whose writes are not known is taken to write
    /// (docs/shader-draw-form.md §12.4 step 47). A slot unknown, or past a
    /// [`SlotMask`]'s bits, shows none.
    pub fn writes_seen(&self) -> impl Iterator<Item = ViewWrite> + '_ {
        self.slot_writes.iter().map(|&(_, view)| view)
    }

    /// The writable views among its descriptors, in slot order: none when
    /// they were not read.
    pub fn writable_views(&self) -> impl Iterator<Item = BufferView> + '_ {
        let descriptors = self.descriptors.as_deref().unwrap_or_default();
        descriptors.iter().filter_map(ReadDescriptor::writable_view)
    }
}

/// The bytes of the views [`TableRead::naming`] names from each buffer's
/// first byte: past where the replay tests place their arguments.
#[cfg(test)]
pub(crate) const NAMED_VIEW_BYTES: u64 = 0x100;

/// The view of [`NAMED_VIEW_BYTES`] from the first byte of `buffer`.
#[cfg(test)]
pub(crate) fn named_view(buffer: u64) -> ViewWrite {
    ViewWrite {
        buffer,
        at: buffer,
        bytes: NAMED_VIEW_BYTES,
    }
}

#[cfg(test)]
impl TableRead {
    /// A read of table `index` at `handle` whose slot 0 names a view of
    /// [`NAMED_VIEW_BYTES`] from the first byte of each buffer of
    /// `writes`, every slot known; unread when `None`.
    pub(crate) fn naming(index: u32, handle: u64, writes: Option<Vec<u64>>) -> TableRead {
        let views = writes.map(|buffers| buffers.into_iter().map(named_view).collect());
        Self::naming_views(index, handle, views)
    }

    /// A read of table `index` at `handle` whose slot 0 names `views`,
    /// every slot known; unread when `None`.
    pub(crate) fn naming_views(
        index: u32,
        handle: u64,
        views: Option<Vec<ViewWrite>>,
    ) -> TableRead {
        TableRead {
            index,
            handle,
            descriptors: views.as_ref().map(|_| Vec::new()),
            unknown_slots: if views.is_some() {
                SlotMask::NONE
            } else {
                SlotMask::ALL
            },
            slot_writes: views
                .unwrap_or_default()
                .into_iter()
                .map(|view| (0, view))
                .collect(),
            unserved_slots: Vec::new(),
        }
    }
}

/// [`TableRead::unserved_slots`] of the `read` descriptors of the table
/// at `handle`, by `targets`: the slot of each unserved creation among
/// their bytes, so the walk is over the unserved descriptors, not the
/// slots.
fn slots_unserved(handle: u64, read: usize, targets: &WriteTargets) -> Vec<u16> {
    let slot_bytes = DESCRIPTOR_BYTES as u64;
    let end = handle.saturating_add(read as u64 * slot_bytes);
    let unserved = targets.unserved_views.range(handle..end);
    let mut slots: Vec<u16> = unserved
        .chain(targets.unserved_reads.range(handle..end))
        .filter_map(|&at| u16::try_from((at - handle) / slot_bytes).ok())
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// [`TableRead::unknown_slots`] and [`TableRead::slot_writes`] of the
/// `descriptors` read from the table at `handle`, by `targets`, for each
/// slot a [`SlotMask`] has a bit for. A slot past those read is unknown,
/// and its writes are not listed.
fn slots_written(
    handle: u64,
    descriptors: &[ReadDescriptor],
    targets: &WriteTargets,
) -> (SlotMask, Vec<(u16, ViewWrite)>) {
    let slot_bytes = DESCRIPTOR_BYTES as u64;
    // Each slot is looked up only when one of them is unserved.
    let any_unserved = targets.unserved_in(handle, u64::from(SlotMask::SLOTS) * slot_bytes);
    let read = descriptors.len().min(usize::from(SlotMask::SLOTS));
    // Every slot past those read is unknown, in one mask.
    let mut unknown = SlotMask(u64::MAX.checked_shl(read as u32).unwrap_or(0));
    let mut writes = Vec::new();
    for (slot, descriptor) in (0..SlotMask::SLOTS).zip(&descriptors[..read]) {
        let bit = SlotMask::bit(slot).expect("a slot below the mask's bits");
        let at = handle.saturating_add(u64::from(slot) * slot_bytes);
        if !descriptor.writes_known() || any_unserved && targets.unserved_in(at, slot_bytes) {
            unknown = unknown.union(bit);
            // An unknown slot's writes are never named: no walk for them.
            continue;
        }
        if let Some(view) = descriptor.writable_view() {
            let (at, bytes) = (view.address, view.bytes());
            let buffers = targets.gpu_written_in(at, bytes);
            let views = buffers
                .into_iter()
                .map(|buffer| ViewWrite { buffer, at, bytes });
            writes.extend(views.map(|view| (slot, view)));
        }
    }
    (unknown, writes)
}

impl TableRead {
    /// Its line: its first [`DESCRIPTORS_READ`] descriptors, then each of
    /// the `named` slots read past them as `slot N: ...`, then how many
    /// more were read, so a table of 200 slots stays a short line.
    fn said(&self, named: &[u16]) -> String {
        let head = if self.index == VIEW_HEAP_INDEX {
            format!("view heap at {:#x}: ", self.handle)
        } else {
            format!("{} at {:#x}: ", self.index, self.handle)
        };
        let Some(descriptors) = &self.descriptors else {
            return format!("{head}unread");
        };
        let (first, past) = descriptors.split_at(descriptors.len().min(DESCRIPTORS_READ));
        let mut shown: Vec<_> = first.iter().map(ToString::to_string).collect();
        let named_past = named.iter().filter_map(|&slot| {
            let at = usize::from(slot).checked_sub(DESCRIPTORS_READ)?;
            Some(format!("slot {slot}: {}", past.get(at)?))
        });
        shown.extend(named_past);
        if !past.is_empty() {
            shown.push(format!("{} more read", past.len()));
        }
        format!("{head}[{}]", shown.join(", "))
    }
}

impl fmt::Display for TableRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.said(&[]))
    }
}

/// `, tables read at the execute {...}`: each of `reads` with its
/// descriptors' decodes and raw dwords, as a logged dispatch's line ends
/// and a program's first made dispatch's line does
/// (docs/shader-draw-form.md §12.4 step 34): the first
/// [`DESCRIPTORS_READ`] of each, then only the slots of `named` (root
/// parameter and slot, as the launch rows give them) past those.
pub fn tables_said(reads: &[TableRead], named: &[(u8, u16)]) -> String {
    let said: Vec<_> = reads
        .iter()
        .map(|read| {
            let mut slots: Vec<u16> = named
                .iter()
                .filter(|&&(parameter, _)| u32::from(parameter) == read.index)
                .map(|&(_, slot)| slot)
                .collect();
            // Each slot said once, however often the rows name it.
            slots.sort_unstable();
            slots.dedup();
            read.said(&slots)
        })
        .collect();
    format!(", tables read at the execute {{{}}}", said.join("; "))
}

/// A dispatch the replayer logs, with what its list bound for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoggedDispatch {
    /// Its command index.
    pub index: usize,
    /// The compute program bound, as [`Bound::compute_program`].
    pub program: Option<usize>,
    /// The compute root signature bound.
    pub root_signature: Option<u64>,
    /// The compute root tables bound, by root parameter index.
    pub tables: BTreeMap<u32, u64>,
    /// An indirect dispatch's arguments buffer object and offset.
    pub indirect: Option<(u64, u64)>,
}

/// The commands of one list whose root tables the queue reads at an
/// execute, each with the tables bound for it, found in one fold of the
/// list ([`wanted_tables`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WantedTables {
    /// The dispatches the replayer logs, as [`FirstDispatches`] takes them.
    pub logged: Vec<LoggedDispatch>,
    /// The indirect mesh dispatches replay may show refused for their
    /// count that [`FirstMeshIndirects`] takes, by command index, with the
    /// graphics root tables bound.
    pub meshes: Vec<(usize, BTreeMap<u32, u64>)>,
    /// The dispatches whose program has an entry and that replay may
    /// make ([`may_be_made`]), by command index, with the compute root
    /// tables bound.
    pub made: Vec<(usize, BTreeMap<u32, u64>)>,
    /// Every other dispatch not after a mark, by command index, with the
    /// compute root tables bound: replay refuses it, and leaves stale only
    /// the buffers its tables' writable views name (docs/shader-draw-form.md
    /// §12.4 step 18).
    pub writers: Vec<(usize, BTreeMap<u32, u64>)>,
    /// The descriptors to read at each compute table handle taken above:
    /// the most any dispatch of the list wants of it
    /// ([`descriptors_wanted`], §12.4 step 41). A handle not here is read
    /// [`DESCRIPTORS_READ`] far.
    pub descriptors: BTreeMap<u64, usize>,
}

/// Indirect mesh dispatches of each description whose tables the queue
/// reads for the line of the first that replay refuses: the ones before it
/// may be read fresh and made.
const MESH_TABLES_READ_EACH: usize = 4;

/// Each command of `recording` whose root tables the queue reads, in one
/// fold of its binds:
///
/// - each dispatch, direct or indirect, that `first` takes for the log;
/// - each indirect mesh dispatch that replay may show to the host as
///   refused for its count ([`may_be_shown`], not after a mark) and that
///   `first_meshes` takes: the first [`MESH_TABLES_READ_EACH`] of each
///   description. The replayer logs the first refused one of each, so a
///   line has no tables when it is a later one (compute replay plan E).
///   Read after the queue has kept where the counts lie;
/// - each dispatch under a compute program that has an entry
///   ([`ComputeForm::Waves`]) that replay may make ([`may_be_made`]): the
///   host finds the buffers its program's slots name in its tables
///   (compute replay plan D). An indirect one may be made once its counts
///   are read (compute replay plan C7), so its tables are read too;
/// - each other dispatch not after a mark: replay refuses it, and what it
///   may write is named by its tables (docs/shader-draw-form.md §12.4
///   step 18).
pub fn wanted_tables(
    recording: &Recording,
    first: &mut FirstDispatches,
    first_meshes: &mut FirstMeshIndirects,
) -> WantedTables {
    let mut bound = Bound::default();
    let mut wanted = WantedTables::default();
    for (index, &command) in recording.commands().iter().enumerate() {
        let made = may_be_made(recording, index, command);
        let marked = recording.marked_before(index).is_some();
        let slots = bound
            .compute
            .and_then(|compute| recording.program_slots(compute.program));
        let at = (index, made, marked);
        match command {
            Command::Dispatch { .. } => wanted.dispatch(at, (&bound, slots), None, first),
            Command::DispatchIndirect { arguments, offset } => {
                let indirect = Some((arguments, offset));
                wanted.dispatch(at, (&bound, slots), indirect, first)
            }
            Command::DispatchMeshIndirect { .. } => {
                let shown = !marked && may_be_shown(recording.argument(index));
                let description = bound.pipeline.map(|p| p.description);
                if shown && first_meshes.take(description, MESH_TABLES_READ_EACH) {
                    wanted.meshes.push((index, bound.graphics_tables.clone()));
                }
            }
            _ => {}
        }
        bound.apply(command);
    }
    wanted
}

/// Whether replay may make the dispatch `command` at `index` of
/// `recording`, as far as the queue can tell before replay: not after a
/// mark, a direct one of no more groups in all than are made, an indirect
/// one whose argument was found in a buffer no copy marked. Replay refuses
/// every other one before its tables are used: as marked, for its groups
/// ([`super::replay::Unresolved::ComputeGroups`]), or for its argument
/// (not read, or unordered: [`super::indirect::Written::freshness`]
/// takes a copy's mark as never ordered).
fn may_be_made(recording: &Recording, index: usize, command: Command) -> bool {
    if recording.marked_before(index).is_some() {
        return false;
    }
    match command {
        Command::Dispatch { x, y, z } => groups_in_all([x, y, z]).is_some(),
        Command::DispatchIndirect { .. } => recording
            .argument(index)
            .is_some_and(|argument| argument.writer != Writer::Copy),
        _ => false,
    }
}

/// The root tables of one command to read at an execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TablesToRead {
    /// The tables bound for it, by root parameter index.
    pub tables: BTreeMap<u32, u64>,
    /// Whether its read is logged, so its buffers are checked against the
    /// [`WriteTargets`]: a logged dispatch or mesh dispatch, not one only
    /// taken for making or for what it may write. The replayer counts its
    /// own first dispatches, refused ones only, so it may log a dispatch
    /// read only for making: its buffers then say they were not checked.
    pub logged: bool,
}

impl WantedTables {
    /// Each command whose tables are read, by command index, once: a
    /// dispatch both logged and taken for making or for what it may write
    /// is read once, logged.
    pub fn by_command(self) -> BTreeMap<usize, TablesToRead> {
        let logged = |(index, tables)| {
            (
                index,
                TablesToRead {
                    tables,
                    logged: true,
                },
            )
        };
        let made = self.made.into_iter().chain(self.writers);
        let made = made.map(|(index, tables)| {
            let read = TablesToRead {
                tables,
                logged: false,
            };
            (index, read)
        });
        // Later entries win: the logged ones go last.
        made.chain(self.meshes.into_iter().map(logged))
            .chain(self.logged.into_iter().map(|d| logged((d.index, d.tables))))
            .collect()
    }

    /// Takes the dispatch at command `index`, with what `bound` holds for
    /// it and an indirect one's arguments buffer object and offset, for
    /// the log when `first` takes it, for making when its program's entry
    /// was made and replay `may_be_made` it, and else, when not `marked`,
    /// for what it may write; each table taken is read as far as its
    /// program's `slots` want.
    fn dispatch(
        &mut self,
        (index, may_be_made, marked): (usize, bool, bool),
        (bound, slots): (&Bound, Option<&ProgramSlots>),
        indirect: Option<(u64, u64)>,
        first: &mut FirstDispatches,
    ) {
        let program = bound.compute_program();
        let tables = dispatch_tables(bound);
        let logged = first.take_program(program);
        if logged {
            self.logged.push(LoggedDispatch {
                index,
                program,
                root_signature: bound.compute_root_signature,
                tables: tables.clone(),
                indirect,
            });
        }
        let waves = bound.compute.is_some_and(|c| c.form == ComputeForm::Waves);
        if waves && may_be_made {
            self.made.push((index, tables.clone()));
        } else if !marked {
            self.writers.push((index, tables.clone()));
        } else if !logged {
            return;
        }
        self.want(&tables, slots);
    }

    /// Keeps, for each of `tables`, the descriptors a program with `slots`
    /// wants read, when more than any dispatch before wanted.
    fn want(&mut self, tables: &BTreeMap<u32, u64>, slots: Option<&ProgramSlots>) {
        for (&index, &handle) in tables {
            let wanted = self.descriptors.entry(handle).or_default();
            *wanted = (*wanted).max(descriptors_wanted(slots, index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::fixtures::{compute, mesh_pipeline};
    use crate::list::replay::DISPATCHES_LOGGED_EACH;
    use crate::list::shader_view::Shape;
    use crate::list::view::NullView;
    use anaconda_pipeline::launch::{NO_SLOTS_NAMED, ROOT_PARAMETERS, WRITE_SLOT_TABLES};
    use anaconda_pipeline::TOPOLOGY_TRIANGLE;
    use anaconda_wave::memory::RAW_BOUNDED;

    /// A raw bounded V# of `bytes` at `base`, padded to a descriptor.
    fn v_sharp(base: u64, bytes: u32) -> Vec<u8> {
        let words = [base as u32, (base >> 32) as u32, bytes, RAW_BOUNDED];
        let mut d: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.resize(DESCRIPTOR_BYTES, 0);
        d
    }

    /// An image's descriptor: its type bits set where a V#'s are 0.
    fn image_descriptor() -> Vec<u8> {
        let mut image = vec![0u8; DESCRIPTOR_BYTES];
        image[12..16].copy_from_slice(&(2u32 << 30).to_le_bytes());
        image
    }

    #[test]
    fn a_range_overlaps_a_target_only_where_their_bytes_meet() {
        let mut targets = WriteTargets::default();
        targets.add_gpu_written(0x1000, 0x100);
        targets.add_mesh_arguments(0xd659c4000, 0x400);
        let none = Overlaps::default();
        assert!(targets.overlaps(0x1000, 0x100).gpu_written);
        assert!(targets.overlaps(0x10ff, 1).gpu_written, "last byte");
        assert_eq!(targets.overlaps(0x1100, 0x10), none, "just after");
        assert_eq!(targets.overlaps(0xf00, 0x100), none, "just before");
        assert!(targets.overlaps(0xf00, 0x101).gpu_written);
        assert_eq!(targets.overlaps(0x1000, 0), none, "no bytes");
        assert_eq!(targets.overlaps(0x1050, 0), none, "no bytes inside");
        let both = targets.overlaps(0, u64::MAX);
        assert!(both.gpu_written && both.mesh_arguments);
        let mesh = targets.overlaps(0xd659c4020, 0xc);
        assert_eq!(
            mesh,
            Overlaps {
                gpu_written: false,
                mesh_arguments: true
            }
        );
        // A wide range far before the bytes: the lookup reaches back the
        // widest width held.
        targets.add_gpu_written(0x100_0000, 0x100_0000);
        assert!(targets.overlaps(0x1ff_fff0, 4).gpu_written);
        assert!(!targets.overlaps(0x200_0000, 4).gpu_written);
        assert_eq!(targets.gpu_written_in(0x80_0000, 0x200_0000), [0x100_0000]);
    }

    #[test]
    fn a_released_buffer_is_no_target_and_its_neighbours_stay() {
        let mut targets = WriteTargets::new();
        targets.add_gpu_written(0x1000, 0x100);
        targets.add_mesh_arguments(0x1000, 0x100);
        targets.add_gpu_written(0x2000, 0x100);
        targets.add_mesh_arguments(0x0f00, 0x100);
        targets.released(0x1000, 0x100);
        let none = Overlaps::default();
        assert_eq!(
            targets.overlaps(0x1000, 0x100),
            none,
            "a buffer made there anew"
        );
        assert!(targets.overlaps(0x2000, 1).gpu_written, "after it");
        assert!(targets.overlaps(0x0fff, 1).mesh_arguments, "before it");
        assert_eq!(
            targets.counts().gpu_written.widest,
            0x100,
            "the widest stays"
        );
        // A buffer of no width is forgotten too.
        targets.add_gpu_written(0x3000, 0);
        targets.released(0x3000, 0);
        assert_eq!(targets.counts().gpu_written.entries, 1);
    }

    #[test]
    fn its_counts_are_the_entries_held_and_the_widest_ever() {
        let mut targets = WriteTargets::default();
        assert_eq!(targets.counts(), TargetCounts::default());
        targets.add_gpu_written(0x1000, 0x100);
        targets.add_gpu_written(0x2000, 0x40);
        // Narrowed in place: still one entry, and the widest ever stays.
        targets.add_gpu_written(0x1000, 0x10);
        targets.writable_views.insert(0x3000, 0x20, true);
        targets.add_mesh_arguments(0x4000, 0x1000);
        let counts = TargetCounts {
            writable_views: RangeCounts {
                entries: 1,
                widest: 0x20,
            },
            gpu_written: RangeCounts {
                entries: 2,
                widest: 0x100,
            },
        };
        assert_eq!(targets.counts(), counts);
        assert_eq!(
            counts.to_string(),
            "writable views 1 widest 32 bytes, GPU-written buffers 2 widest 256 bytes"
        );
    }

    #[test]
    fn a_table_reads_its_first_descriptors_as_buffers_and_marks_candidates() {
        let mut targets = WriteTargets::default();
        targets.add_mesh_arguments(0xd659c4000, 0x400);
        let image = image_descriptor();
        // A small number with no size, as run 223/224 read, and a slot
        // whose last four dwords are set, read raw past the V#.
        let mut number = vec![0u8; DESCRIPTOR_BYTES];
        number[..4].copy_from_slice(&0x98u32.to_le_bytes());
        let mut tail = v_sharp(0x4000, 0x10);
        tail[16..].copy_from_slice(&[0x11, 0, 0, 0, 0x22, 0, 0, 0, 0x33, 0, 0, 0, 0x44, 0, 0, 0]);
        let empty = vec![0; DESCRIPTOR_BYTES];
        let bytes = [
            v_sharp(0xd659c4000, 0x400),
            image,
            v_sharp(0x2000, 0x40),
            empty.clone(),
            number,
            tail,
            empty.clone(),
            empty,
            v_sharp(0x3000, 0x40),
        ]
        .concat();
        let read = TableRead::of(2, 0xabc0, Some(&bytes), &targets, true);
        let descriptors = read.descriptors.as_ref().unwrap();
        assert_eq!(descriptors.len(), 9, "every whole descriptor given");
        assert_eq!(descriptors[1].decoded, TableDescriptor::NotBuffer);
        assert_eq!(
            descriptors[5].raw,
            [0x4000, 0, 0x10, RAW_BOUNDED, 0x11, 0x22, 0x33, 0x44]
        );
        let zero = "0x0+0x0 raw [0 0 0 0 0 0 0 0]";
        assert_eq!(
            read.to_string(),
            format!(
                "2 at 0xabc0: [0xd659c4000+0x400 writes candidate (mesh arguments) \
                 raw [659c4000 d 400 {raw:x} 0 0 0 0], \
                 not a buffer raw [0 0 0 80000000 0 0 0 0], \
                 0x2000+0x40 raw [2000 0 40 {raw:x} 0 0 0 0], {zero}, \
                 0x98+0x0 raw [98 0 0 0 0 0 0 0], \
                 0x4000+0x10 raw [4000 0 10 {raw:x} 11 22 33 44], {zero}, {zero}, \
                 1 more read]",
                raw = RAW_BOUNDED
            )
        );
        // Slot 8 named, twice: said once by its slot, past the first eight.
        let named = [(2, 8), (0, 8), (2, 1), (2, 8)];
        let said = tables_said(std::slice::from_ref(&read), &named);
        let slot_8 = format!("slot 8: 0x3000+0x40 raw [3000 0 40 {RAW_BOUNDED:x} 0 0 0 0]");
        assert!(
            said.ends_with(&format!("{zero}, {slot_8}, 1 more read]}}")),
            "{said}"
        );
        let unread = TableRead::of(0, 0x10, None, &targets, true);
        assert_eq!(unread.to_string(), "0 at 0x10: unread");
        // A line's tail: each read whole, one after another.
        assert_eq!(
            tables_said(&[read.clone(), unread.clone()], &[]),
            format!(", tables read at the execute {{{read}; {unread}}}")
        );
        assert_eq!(tables_said(&[], &[]), ", tables read at the execute {}");
        // Unchecked, the same bytes decode the same, and each buffer says
        // it was not checked rather than read as one with no candidate.
        let unchecked = TableRead::of(2, 0xabc0, Some(&bytes), &targets, false);
        let line = unchecked.to_string();
        let descriptors = unchecked.descriptors.unwrap();
        assert_eq!(
            descriptors[0].decoded,
            TableDescriptor::Buffer {
                base: 0xd659c4000,
                bytes: 0x400,
                overlaps: None
            }
        );
        assert_eq!(descriptors[1].decoded, TableDescriptor::NotBuffer);
        let checked = read.descriptors.unwrap();
        for (unchecked, checked) in descriptors.iter().zip(&checked) {
            assert_eq!(unchecked.raw, checked.raw);
        }
        assert!(
            line.starts_with("2 at 0xabc0: [0xd659c4000+0x400 writes unchecked raw ["),
            "{line}"
        );
        assert!(line.contains("0x2000+0x40 writes unchecked raw"), "{line}");
        assert!(!line.contains("writes candidate"), "{line}");
    }

    #[test]
    fn only_a_logged_read_is_checked_and_each_command_is_read_once() {
        let tables = |handle| BTreeMap::from([(0, handle)]);
        let logged = |index| LoggedDispatch {
            index,
            program: Some(3),
            root_signature: None,
            tables: tables(0x100),
            indirect: None,
        };
        let wanted = WantedTables {
            logged: vec![logged(1), logged(4)],
            meshes: vec![(2, tables(0x200))],
            made: vec![(1, tables(0x100)), (3, tables(0x300))],
            writers: vec![(4, tables(0x100)), (5, tables(0x500))],
            descriptors: BTreeMap::new(),
        };
        let read = |tables, logged| TablesToRead { tables, logged };
        assert_eq!(
            wanted.by_command(),
            BTreeMap::from([
                (1, read(tables(0x100), true)),
                (2, read(tables(0x200), true)),
                (3, read(tables(0x300), false)),
                (4, read(tables(0x100), true)),
                (5, read(tables(0x500), false)),
            ])
        );
    }

    /// The host's record of a structured view of `elements` dwords at
    /// `address`, writable or read-only.
    fn record(address: u64, elements: u32, writable: bool) -> Vec<u8> {
        let view = BufferView {
            address,
            elements,
            stride: 4,
            format_code: 0,
            writable,
        };
        view.descriptor().to_vec()
    }

    /// The bytes of a [`record`] of four elements.
    const RECORD_BYTES: u64 = 0x10;

    /// The writes of [`record`]s of four elements, each as its buffer and
    /// first byte.
    fn record_writes(list: &[(u64, u64)]) -> Option<Vec<ViewWrite>> {
        let view = |&(buffer, at)| ViewWrite {
            buffer,
            at,
            bytes: RECORD_BYTES,
        };
        Some(list.iter().map(view).collect())
    }

    /// Every slot of a table read, for a dispatch that may store through
    /// any.
    const ALL_SLOTS: SlotMask = SlotMask(u8::MAX as u64);

    /// `descriptors`, then zeros to [`TABLE_READ_BYTES`].
    fn table_bytes(descriptors: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = descriptors.concat();
        bytes.resize(TABLE_READ_BYTES as usize, 0);
        bytes
    }

    /// `bytes` with `descriptor` in `slot`.
    fn with_slot(bytes: &[u8], slot: usize, descriptor: &[u8]) -> Vec<u8> {
        let mut with = bytes.to_vec();
        with[slot * DESCRIPTOR_BYTES..][..DESCRIPTOR_BYTES].copy_from_slice(descriptor);
        with
    }

    #[test]
    fn only_a_writable_record_names_what_a_dispatch_may_write() {
        let mut targets = WriteTargets::default();
        targets.add_gpu_written(0x10_0000, 0x1000);
        targets.add_gpu_written(0x20_0000, 0x1000);
        targets.add_gpu_written(0x30_0000, 0x1000);
        let bytes = table_bytes(&[
            // Read-only: dword 4 holds the read-only tag.
            record(0x10_0000, 4, false),
            // Writable, up to the end of one buffer.
            record(0x20_0ff0, 4, true),
            // Nothing, and an image's descriptor: no buffer.
            vec![0; DESCRIPTOR_BYTES],
            image_descriptor(),
        ]);
        let read = TableRead::of(0, 0xabc0, Some(&bytes), &targets, true);
        let descriptors = read.descriptors.as_ref().unwrap();
        assert_eq!(descriptors[0].writable_view(), None, "read-only");
        // The dwords read back in order: the record it was made from.
        let writable = BufferView::from_descriptor(&record(0x20_0ff0, 4, true));
        assert!(writable.is_some());
        assert_eq!(descriptors[1].writable_view(), writable);
        assert_eq!(
            read.writes_through(ALL_SLOTS),
            record_writes(&[(0x20_0000, 0x20_0ff0)])
        );
        // Not logged, its buffers are not checked, but its writes are named.
        let unlogged = TableRead::of(0, 0xabc0, Some(&bytes), &targets, false);
        assert_eq!(
            unlogged.writes_through(ALL_SLOTS),
            record_writes(&[(0x20_0000, 0x20_0ff0)])
        );
        // A V# the title wrote itself, or a handle number read as one of
        // some records: not the host's record, so what is written through
        // it is not known.
        for unrecorded in [v_sharp(0x30_0000, 0x10), v_sharp(0x98, 1)] {
            let with = with_slot(&bytes, 4, &unrecorded);
            let read = TableRead::of(0, 0xabc0, Some(&with), &targets, true);
            assert_eq!(read.descriptors.as_ref().unwrap()[4].writable_view(), None);
            assert_eq!(read.writes_through(ALL_SLOTS), None, "not the host's");
        }
        // Read as one of no records, every store through it is dropped:
        // known, writing nothing (docs/shader-draw-form.md §12.4 step 40).
        let no_records = with_slot(&bytes, 4, &v_sharp(0x98, 0));
        let read = TableRead::of(0, 0xabc0, Some(&no_records), &targets, true);
        assert_eq!(
            read.writes_through(ALL_SLOTS),
            record_writes(&[(0x20_0000, 0x20_0ff0)])
        );
        // An unordered-access view the host did not make named one of its
        // descriptors: its bytes may be an older record.
        targets.view_created(0xabc0 + 0xe0, false);
        let writes = |handle| {
            TableRead::of(0, handle, Some(&bytes), &targets, true).writes_through(ALL_SLOTS)
        };
        assert_eq!(writes(0xabc0), None);
        assert!(writes(0xabc0 + 0x100).is_some());
        targets.view_created(0xabc0 + 0xe0, true);
        assert!(TableRead::of(0, 0xabc0, Some(&bytes), &targets, true)
            .writes_through(ALL_SLOTS)
            .is_some());
        let views: Vec<_> = read
            .writable_views()
            .map(|v| (v.address, v.bytes()))
            .collect();
        assert_eq!(views, [(0x20_0ff0, 0x10)]);
        // Overlapping two marked buffers: both, once each.
        let across = table_bytes(&[record(0x20_0ff8, 4, true), record(0x20_0ff8, 4, true)]);
        targets.add_gpu_written(0x20_1000, 0x1000);
        let read = TableRead::of(0, 0xabc0, Some(&across), &targets, true);
        assert_eq!(
            read.writes_through(ALL_SLOTS),
            record_writes(&[(0x20_0000, 0x20_0ff8), (0x20_1000, 0x20_0ff8)])
        );
        let unread = TableRead::of(0, 0xabc0, None, &targets, true);
        assert_eq!(unread.writable_views().count(), 0);
        assert_eq!(unread.writes_through(ALL_SLOTS), None);
    }

    #[test]
    fn only_the_slots_a_program_stores_through_are_tested_and_named() {
        const SLOT_1: SlotMask = SlotMask(1 << 1);
        const SLOT_4: SlotMask = SlotMask(1 << 4);
        let mut targets = WriteTargets::default();
        targets.add_gpu_written(0x10_0000, 0x1000);
        targets.add_gpu_written(0x20_0000, 0x1000);
        // A writable record in slot 1 and one in slot 4.
        let bytes = table_bytes(&[
            vec![0; DESCRIPTOR_BYTES],
            record(0x10_0000, 4, true),
            vec![0; DESCRIPTOR_BYTES],
            vec![0; DESCRIPTOR_BYTES],
            record(0x20_0000, 4, true),
        ]);
        let read = |bytes: &[u8], targets: &WriteTargets| {
            TableRead::of(0, 0xabc0, Some(bytes), targets, false)
        };
        let named = read(&bytes, &targets);
        // A writable record outside the mask is not named.
        assert_eq!(
            named.writes_through(SLOT_4),
            record_writes(&[(0x20_0000, 0x20_0000)])
        );
        assert_eq!(
            named.writes_through(SLOT_1),
            record_writes(&[(0x10_0000, 0x10_0000)])
        );
        assert_eq!(
            named.writes_through(SLOT_1.union(SLOT_4)),
            record_writes(&[(0x10_0000, 0x10_0000), (0x20_0000, 0x20_0000)])
        );
        // Mask 0: a program that stores through no slot writes nothing.
        assert_eq!(named.writes_through(SlotMask::NONE), Some(Vec::new()));
        // A title-written V# in a slot outside the mask no longer hides
        // the writes; in a write slot it still does.
        let title_written = with_slot(&bytes, 2, &v_sharp(0x30_0000, 0x10));
        let read_title = read(&title_written, &targets);
        // Bits past the eight read are unknown too.
        let past_read = SlotMask(!0xff);
        assert_eq!(read_title.unknown_slots, SlotMask(1 << 2).union(past_read));
        assert_eq!(
            read_title.writes_through(SLOT_4),
            record_writes(&[(0x20_0000, 0x20_0000)])
        );
        assert_eq!(
            read_title.writes_through(SLOT_4.union(SlotMask(1 << 2))),
            None
        );
        let over_store = with_slot(&bytes, 4, &v_sharp(0x30_0000, 0x10));
        assert_eq!(read(&over_store, &targets).writes_through(SLOT_4), None);
        // A V# of no records in a write slot writes nothing, whatever its
        // base, stride, OOB_SELECT or last four dwords: known, and naming
        // nothing (docs/shader-draw-form.md §12.4 step 40). With a record
        // it is a title-written V# again.
        let no_records = |words: [u32; 4], tail: u32| {
            let mut d: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            d.resize(DESCRIPTOR_BYTES, 0);
            d[DESCRIPTOR_BYTES - WORD_BYTES..].copy_from_slice(&tail.to_le_bytes());
            with_slot(&bytes, 4, &d)
        };
        use anaconda_wave::memory::{OOB_SELECT_SHIFT, STRIDE_SHIFT};
        // OOB_SELECT 2, which the wave refuses but the hardware reads as
        // out of range at num_records 0.
        const OOB_SELECT_2: u32 = 2 << OOB_SELECT_SHIFT;
        for (words, tail) in [
            ([0x124, 0, 0, 0], 0),
            ([0x124, 0, 0, 0], 0x63),
            ([0x30_0000, 0x10 << STRIDE_SHIFT, 0, 0], 0),
            ([0x30_0000, 0, 0, RAW_BOUNDED], 0),
            ([0x124, 0, 0, OOB_SELECT_2], 0),
        ] {
            let slot = read(&no_records(words, tail), &targets);
            assert!(slot.descriptors.as_ref().unwrap()[4].names_no_bytes());
            assert_eq!(slot.unknown_slots, past_read, "{words:x?}");
            assert_eq!(slot.writes_through(SLOT_4), Some(Vec::new()), "{words:x?}");
        }
        // So do the views of no resource the host makes, which no record
        // stands for: a buffer's, and a texture's, whose T# is no buffer's
        // descriptor (§12.4 step 122).
        for (null, no_bytes) in [
            (NullView::Buffer, true),
            (NullView::Image(Shape::Plane), false),
        ] {
            let slot = read(&with_slot(&bytes, 4, &null.descriptor()), &targets);
            let held = &slot.descriptors.as_ref().unwrap()[4];
            assert_eq!(held.names_no_bytes(), no_bytes, "{null:?}");
            assert_eq!(held.recorded(), None, "{null:?}");
            assert_eq!(slot.unknown_slots, past_read, "{null:?}");
            assert_eq!(slot.writes_through(SLOT_4), Some(Vec::new()), "{null:?}");
            assert_eq!(slot.read_only_in(SLOT_4), None, "{null:?}");
        }
        let one_record = read(&no_records([0x124, 0, 1, 0], 0), &targets);
        assert!(!one_record.descriptors.as_ref().unwrap()[4].names_no_bytes());
        assert_eq!(one_record.writes_through(SLOT_4), None);
        // An unserved creation in a write slot: not known; in another
        // slot it is not tested.
        let mut unserved = targets.clone();
        unserved.view_created(0xabc0 + 4 * DESCRIPTOR_BYTES as u64, false);
        assert_eq!(read(&bytes, &unserved).writes_through(SLOT_4), None);
        assert_eq!(
            read(&bytes, &unserved).writes_through(SLOT_1),
            record_writes(&[(0x10_0000, 0x10_0000)])
        );
        assert_eq!(read(&bytes, &unserved).unserved_slots, [4]);
        // An unserved buffer or shader-resource view creation names a slot
        // unserved, and leaves what is written through the table known:
        // the title's GPU writes nothing through such a view.
        let mut unserved_read = targets.clone();
        unserved_read.read_view_created(0xabc0 + DESCRIPTOR_BYTES as u64, false);
        let read_unserved = read(&bytes, &unserved_read);
        assert_eq!(read_unserved.unserved_slots, [1]);
        assert!(read_unserved.slot_unserved(1) && !read_unserved.slot_unserved(4));
        assert!(!read_unserved.slot_unserved(DESCRIPTORS_READ as u16));
        assert_eq!(read_unserved.unknown_slots, past_read);
        assert_eq!(
            read_unserved.writes_through(SLOT_1),
            record_writes(&[(0x10_0000, 0x10_0000)])
        );
        // A slot past those read is not known.
        let short = read(&bytes[..2 * DESCRIPTOR_BYTES], &targets);
        assert_eq!(
            short.writes_through(SLOT_1),
            record_writes(&[(0x10_0000, 0x10_0000)])
        );
        assert_eq!(short.writes_through(SLOT_4), None);
        // An unread table is not known for any mask.
        let unread = TableRead::of(0, 0xabc0, None, &targets, false);
        for mask in [SlotMask::NONE, SLOT_1, SLOT_4, ALL_SLOTS] {
            assert_eq!(unread.writes_through(mask), None, "{mask:#x}");
        }
    }

    #[test]
    fn writes_seen_lists_every_writable_view_whatever_the_mask() {
        let mut targets = WriteTargets::default();
        targets.add_gpu_written(0x10_0000, 0x1000);
        targets.add_gpu_written(0x20_0000, 0x1000);
        // Slot 1 over one buffer, slot 2 a title-written V#, slot 4 over
        // the end of one buffer and the start of the next.
        let bytes = table_bytes(&[
            vec![0; DESCRIPTOR_BYTES],
            record(0x10_0000, 4, true),
            v_sharp(0x30_0000, 0x10),
            vec![0; DESCRIPTOR_BYTES],
            record(0x10_0ff8, 4, true),
        ]);
        targets.add_gpu_written(0x10_1000, 0x1000);
        let read = TableRead::of(0, 0xabc0, Some(&bytes), &targets, false);
        assert!(read.unknown_slots.contains(2));
        let seen: Vec<ViewWrite> = read.writes_seen().collect();
        let expected = record_writes(&[
            (0x10_0000, 0x10_0000),
            (0x10_0000, 0x10_0ff8),
            (0x10_1000, 0x10_0ff8),
        ]);
        assert_eq!(Some(seen), expected);
        // Unread: none.
        let unread = TableRead::of(0, 0xabc0, None, &targets, false);
        assert_eq!(unread.writes_seen().count(), 0);
    }

    #[test]
    fn an_argument_is_writable_only_where_a_view_read_overlaps_its_bytes() {
        const ARGUMENT_BYTES: u64 = 12;
        let mut targets = WriteTargets::default();
        assert!(!targets.writable(0x20_0100, ARGUMENT_BYTES), "none read");
        let bytes = [record(0x20_0100, 4, true), record(0x20_0400, 4, false)].concat();
        let read = TableRead::of(0, 0xabc0, Some(&bytes), &targets, true);
        targets.add_writable_views(&read);
        assert!(targets.writable(0x20_0100, ARGUMENT_BYTES));
        assert!(
            targets.writable(0x20_00f8, ARGUMENT_BYTES),
            "its first bytes"
        );
        assert!(
            targets.writable(0x20_010c, ARGUMENT_BYTES),
            "its last bytes"
        );
        assert!(!targets.writable(0x20_00f4, ARGUMENT_BYTES), "just before");
        assert!(!targets.writable(0x20_0110, ARGUMENT_BYTES), "just after");
        assert!(!targets.writable(0x20_0400, ARGUMENT_BYTES), "read-only");
        assert!(!targets.writable(0x20_0100, 0), "no bytes");
        // A wider view at the same first byte widens it; a narrower one
        // does not narrow it.
        let wider = record(0x20_0100, 8, true);
        let read = TableRead::of(0, 0xabc0, Some(&wider), &targets, true);
        targets.add_writable_views(&read);
        let narrower = record(0x20_0100, 1, true);
        let read = TableRead::of(0, 0xabc0, Some(&narrower), &targets, true);
        targets.add_writable_views(&read);
        assert!(targets.writable(0x20_0118, ARGUMENT_BYTES));
    }

    #[test]
    fn a_barrier_s_mark_holds_only_for_an_argument_a_writable_view_reaches() {
        let mut targets = WriteTargets::default();
        let bytes = record(0x20_0100, 4, true);
        targets.add_writable_views(&TableRead::of(0, 0xabc0, Some(&bytes), &targets, true));
        let at = |at, writer| Argument {
            at,
            buffer: 0x20_0000,
            writer,
        };
        let inside = at(0x20_0104, Writer::Barrier);
        assert_eq!(targets.seen_argument(inside), inside);
        let outside = at(0x20_0200, Writer::Barrier);
        assert_eq!(
            targets.seen_argument(outside),
            at(0x20_0200, Writer::Unseen),
            "outside every writable view: unseen"
        );
        for writer in [Writer::Cpu, Writer::Copy] {
            let kept = at(0x20_0200, writer);
            assert_eq!(targets.seen_argument(kept), kept);
        }
    }

    #[test]
    fn every_dispatch_not_after_a_mark_is_taken_for_what_it_may_write() {
        use crate::list::{ComputeForm, ComputePipeline};
        let under = |form| {
            Command::ComputePipeline(ComputePipeline {
                program: 3,
                form,
                writes: crate::list::ProgramWrites::Named,
                view_heap: false,
            })
        };
        let table = Command::ComputeRootTable {
            index: 0,
            handle: 0x100,
        };
        let direct = Command::Dispatch { x: 1, y: 1, z: 1 };
        let max = crate::list::DISPATCH_GROUPS_MAX;
        let most = Command::Dispatch {
            x: max,
            y: max,
            z: max,
        };
        let mut r = recorded(&[
            under(ComputeForm::GroupShared),
            table,
            direct, // 2: refused, a writer
            under(ComputeForm::Waves),
            direct, // 4: made
            most,   // 5: refused, a writer
        ]);
        r.mark(0x29);
        r.push(direct); // 6: marked: its writes are unknown anyway
        let (first, meshes) = (&mut FirstDispatches::new(), &mut FirstMeshIndirects::new());
        let wanted = wanted_tables(&r, first, meshes);
        let tables = BTreeMap::from([(0, 0x100)]);
        assert_eq!(wanted.made, [(4, tables.clone())]);
        assert_eq!(wanted.writers, [(2, tables.clone()), (5, tables)]);
    }

    #[test]
    fn a_view_heap_program_has_the_bound_heap_read_as_one_more_table() {
        use crate::list::{ComputeForm, ComputePipeline};
        const HEAP_START: u64 = 0x7000_0000;
        let under_writing = |writes, view_heap| {
            Command::ComputePipeline(ComputePipeline {
                program: 3,
                form: ComputeForm::Undescribed,
                writes,
                view_heap,
            })
        };
        let under = |view_heap| under_writing(ProgramWrites::Named, view_heap);
        let heaps = |view_heap| Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap,
        };
        let table = Command::ComputeRootTable {
            index: 0,
            handle: 0x100,
        };
        let direct = Command::Dispatch { x: 1, y: 1, z: 1 };
        let r = recorded(&[
            under(true),
            table,
            direct, // 2: no heap bound
            heaps(Some(crate::list::ViewHeap {
                start: HEAP_START,
                bytes: 0x1000,
            })),
            direct, // 4: the heap read too
            under(false),
            direct, // 6: a program that does not name it
            under_writing(ProgramWrites::Unknown, true),
            direct, // 8: its writes cannot be named by the heap's records
            under_writing(ProgramWrites::PartlyUnknown, true),
            direct, // 10: nor a partial writer's whose writes are not known
        ]);
        let (first, meshes) = (&mut FirstDispatches::new(), &mut FirstMeshIndirects::new());
        let wanted = wanted_tables(&r, first, meshes);
        let tables = BTreeMap::from([(0, 0x100)]);
        let with_heap = BTreeMap::from([(0, 0x100), (VIEW_HEAP_INDEX, HEAP_START)]);
        assert_eq!(
            wanted.writers,
            [
                (2, tables.clone()),
                (4, with_heap.clone()),
                (6, tables.clone()),
                (8, tables.clone()),
                (10, tables)
            ]
        );
        assert_eq!(wanted.logged[0].tables, BTreeMap::from([(0, 0x100)]));
        // The heap's read says it is the heap's.
        let read = TableRead::of(
            VIEW_HEAP_INDEX,
            HEAP_START,
            None,
            &WriteTargets::new(),
            false,
        );
        assert_eq!(read.to_string(), "view heap at 0x70000000: unread");
        assert_eq!(
            read.writes_through(ALL_SLOTS),
            None,
            "unread: its writes are not known"
        );
    }

    #[test]
    fn every_slot_given_is_read_and_a_prefix_leaves_later_slots_unread() {
        // 40 descriptors, a writable record over a marked buffer in slot 33.
        const SLOT_33: u16 = 33;
        let mut targets = WriteTargets::default();
        targets.add_gpu_written(0x10_0000, 0x1000);
        let mut bytes = vec![0; 40 * DESCRIPTOR_BYTES];
        let at = usize::from(SLOT_33) * DESCRIPTOR_BYTES;
        bytes[at..at + DESCRIPTOR_BYTES].copy_from_slice(&record(0x10_0000, 4, true));
        let read = TableRead::of(0, 0xabc0, Some(&bytes), &targets, false);
        assert_eq!(read.descriptors.as_ref().map(Vec::len), Some(40), "whole");
        let slot_33 = SlotMask::bit(SLOT_33).unwrap();
        assert_eq!(
            read.writes_through(slot_33),
            record_writes(&[(0x10_0000, 0x10_0000)])
        );
        // Slots 40 to 63 were not read: a store through one is not known.
        assert!(!read.unknown_slots.contains(39) && read.unknown_slots.contains(40));
        assert_eq!(read.writes_through(SlotMask::bit(40).unwrap()), None);
        // A mask has no bit at 64: no store slot can name it.
        assert_eq!(SlotMask::bit(64), None);
        // A prefix of ten: slot 33 is past it, and unknown.
        let prefix = TableRead::of(
            0,
            0xabc0,
            Some(&bytes[..10 * DESCRIPTOR_BYTES]),
            &targets,
            false,
        );
        assert_eq!(prefix.descriptors.as_ref().map(Vec::len), Some(10));
        assert!(prefix.descriptors.as_ref().unwrap().get(33).is_none());
        assert_eq!(prefix.writes_through(slot_33), None);
        // A part of a descriptor at the end is not one.
        let part = TableRead::of(
            0,
            0xabc0,
            Some(&bytes[..DESCRIPTOR_BYTES + 8]),
            &targets,
            false,
        );
        assert_eq!(part.descriptors.as_ref().map(Vec::len), Some(1));
    }

    /// What this proves: a view made over a slot takes away the note of the
    /// one the slot held before, of either kind, so a view of no resource over
    /// a texture's unordered one is no slot unserved and hides no write, and
    /// the texture's over it is one again.
    #[test]
    fn a_served_view_takes_away_the_note_of_the_one_before_it() {
        type Created = fn(&mut WriteTargets, u64, bool);
        let (unordered, read): (Created, Created) =
            (WriteTargets::view_created, WriteTargets::read_view_created);
        let null = table_bytes(&[NullView::Image(Shape::Plane).descriptor().to_vec()]);
        for before in [unordered, read] {
            for after in [unordered, read] {
                let mut targets = WriteTargets::default();
                before(&mut targets, 0xabc0, false);
                let noted = |targets: &WriteTargets| {
                    let table = TableRead::of(0, 0xabc0, Some(&null), targets, false);
                    (table.slot_unserved(0), table.writes_through(SlotMask(1)))
                };
                assert!(noted(&targets).0 && targets.unserved(0xabc0));
                after(&mut targets, 0xabc0, true);
                assert_eq!(noted(&targets), (false, Some(Vec::new())));
                assert!(!targets.unserved(0xabc0));
                // And a slot beside it keeps its own.
                before(&mut targets, 0xabc0, false);
                after(&mut targets, 0xabc0 + DESCRIPTOR_BYTES as u64, true);
                assert!(noted(&targets).0);
            }
        }
    }

    #[test]
    fn an_unserved_slot_is_found_past_the_first_eight() {
        const HANDLE: u64 = 0x10_0000;
        let mut targets = WriteTargets::default();
        let slot_at = |slot: u64| HANDLE + slot * DESCRIPTOR_BYTES as u64;
        targets.read_view_created(slot_at(185), false);
        targets.view_created(slot_at(86) + 8, false);
        // Past the table's bytes read: not one of its slots.
        targets.view_created(slot_at(197), false);
        let bytes = vec![0; 197 * DESCRIPTOR_BYTES];
        let read = TableRead::of(0, HANDLE, Some(&bytes), &targets, false);
        assert_eq!(read.unserved_slots, [86, 185]);
        assert!(read.slot_unserved(185) && read.slot_unserved(86));
        assert!(!read.slot_unserved(184) && !read.slot_unserved(197));
        // Read as eight, neither is a slot read.
        let eight = TableRead::of(
            0,
            HANDLE,
            Some(&bytes[..TABLE_READ_BYTES as usize]),
            &targets,
            false,
        );
        assert!(eight.unserved_slots.is_empty());
    }

    /// What this proves: a served view, of either kind, takes away the notes
    /// of every descriptor that began in the bytes it fills, and no other.
    /// Memory used again may have held them at other offsets.
    #[test]
    fn a_served_view_takes_away_each_note_in_the_bytes_it_fills() {
        const AT: u64 = 0x10_0000;
        const NEXT: u64 = AT + DESCRIPTOR_BYTES as u64;
        let unserved = |targets: &WriteTargets, at| {
            let zeros = [0; DESCRIPTOR_BYTES];
            TableRead::of(0, at, Some(&zeros), targets, false).slot_unserved(0)
        };
        for serve in [WriteTargets::view_created, WriteTargets::read_view_created] {
            for note in [WriteTargets::view_created, WriteTargets::read_view_created] {
                let mut targets = WriteTargets::new();
                for at in [AT - 1, AT, AT + 24, NEXT - 1, NEXT] {
                    note(&mut targets, at, false);
                }
                assert!(unserved(&targets, AT));
                serve(&mut targets, AT, true);
                assert!(!unserved(&targets, AT), "its bytes are the view's");
                assert!(targets.unserved(AT - 1) && targets.unserved(NEXT));
            }
        }
    }

    #[test]
    fn a_table_is_read_as_far_as_the_most_any_dispatch_s_rows_name() {
        use crate::list::{ComputeForm, ComputePipeline};
        let under = |program| {
            Command::ComputePipeline(ComputePipeline {
                program,
                form: ComputeForm::Undescribed,
                writes: ProgramWrites::Named,
                view_heap: true,
            })
        };
        let table = |index, handle| Command::ComputeRootTable { index, handle };
        let direct = Command::Dispatch { x: 1, y: 1, z: 1 };
        let mut r = recorded(&[
            Command::DescriptorHeaps {
                ids: [Some(1), None],
                view_heap: Some(crate::list::ViewHeap {
                    start: 0x7000_0000,
                    bytes: 0x1000,
                }),
            },
            under(1),
            table(0, 0x100),
            table(1, 0x200),
            direct,
            under(2),
            direct,
            under(3),
            table(0, 0x400),
            direct,
        ]);
        let mut named = NO_SLOTS_NAMED;
        named[0] = 26;
        named[1] = 10;
        let slots = |slots_named| ProgramSlots {
            slots_named,
            ..Default::default()
        };
        r.set_program_slots(1, slots(named));
        // Program 2 names less of table 1 at the same handle, later.
        named[1] = 3;
        r.set_program_slots(2, slots(named));
        // Program 3 names a slot past the most read.
        named[0] = SLOTS_READ_MOST as u16 + 1;
        r.set_program_slots(3, slots(named));
        let (first, meshes) = (&mut FirstDispatches::new(), &mut FirstMeshIndirects::new());
        let wanted = wanted_tables(&r, first, meshes);
        assert_eq!(
            wanted.descriptors,
            BTreeMap::from([
                (0x100, 26),
                (0x200, 10),
                (0x400, SLOTS_READ_MOST),
                // The heap keeps its eight.
                (0x7000_0000, DESCRIPTORS_READ),
            ])
        );
        // The highest slot seen named is read (step 135).
        let high = slots([261; ROOT_PARAMETERS]);
        assert_eq!(descriptors_wanted(Some(&high), 0), 261);
        // No entry, or a parameter past any root signature's: eight.
        assert_eq!(descriptors_wanted(None, 0), DESCRIPTORS_READ);
        let all = slots([SLOTS_READ_MOST as u16; ROOT_PARAMETERS]);
        assert_eq!(
            descriptors_wanted(Some(&all), ROOT_PARAMETERS as u32),
            DESCRIPTORS_READ
        );
        // A parameter past the write-slot tables is read as far as named.
        assert_eq!(
            descriptors_wanted(Some(&all), WRITE_SLOT_TABLES as u32),
            SLOTS_READ_MOST
        );
        assert_eq!(
            descriptors_wanted(Some(&all), VIEW_HEAP_INDEX),
            DESCRIPTORS_READ
        );
        assert_eq!(descriptors_wanted(Some(&all), 6), SLOTS_READ_MOST);
    }

    /// A recording of `commands`.
    fn recorded(commands: &[Command]) -> Recording {
        let mut r = Recording::new();
        for &command in commands {
            r.push(command);
        }
        r
    }

    /// The dispatches of `commands` that `first` takes for the log.
    fn logged(commands: &[Command], first: &mut FirstDispatches) -> Vec<LoggedDispatch> {
        let meshes = &mut FirstMeshIndirects::new();
        wanted_tables(&recorded(commands), first, meshes).logged
    }

    /// The indirect mesh dispatches of `r` that `first` takes for the log.
    fn logged_meshes(
        r: &Recording,
        first: &mut FirstMeshIndirects,
    ) -> Vec<(usize, BTreeMap<u32, u64>)> {
        wanted_tables(r, &mut FirstDispatches::new(), first).meshes
    }

    /// The dispatches of `r` under a made program that replay may make.
    fn made(r: &Recording) -> Vec<(usize, BTreeMap<u32, u64>)> {
        let (first, meshes) = (&mut FirstDispatches::new(), &mut FirstMeshIndirects::new());
        wanted_tables(r, first, meshes).made
    }

    /// An indirect argument found at `at`, marked by `writer`.
    fn found(at: u64, writer: Writer) -> crate::list::indirect::Argument {
        crate::list::indirect::Argument {
            at,
            buffer: at,
            writer,
        }
    }

    #[test]
    fn logged_dispatches_take_their_binds_under_the_program_cap() {
        let mut first = FirstDispatches::default();
        let mut commands = vec![
            compute(4),
            Command::ComputeRootSignature(0xf00),
            Command::ComputeRootTable {
                index: 1,
                handle: 0xabc0,
            },
        ];
        let dispatches = DISPATCHES_LOGGED_EACH as usize + 1;
        commands.extend(std::iter::repeat_n(
            Command::Dispatch { x: 1, y: 1, z: 1 },
            dispatches,
        ));
        let taken = logged(&commands, &mut first);
        let expected: Vec<_> = (3..3 + DISPATCHES_LOGGED_EACH as usize)
            .map(|index| LoggedDispatch {
                index,
                program: Some(4),
                root_signature: Some(0xf00),
                tables: BTreeMap::from([(1, 0xabc0)]),
                indirect: None,
            })
            .collect();
        assert_eq!(taken, expected, "the first of program 4 only");
        assert!(
            logged(&commands, &mut first).is_empty(),
            "nothing more of a program past its cap"
        );
        // A dispatch under no program has a cap of its own.
        let bare = [Command::DispatchIndirect {
            arguments: 0x10,
            offset: 0x20,
        }];
        assert_eq!(
            logged(&bare, &mut first),
            [LoggedDispatch {
                index: 0,
                program: None,
                root_signature: None,
                tables: BTreeMap::new(),
                indirect: Some((0x10, 0x20)),
            }]
        );
    }

    #[test]
    fn logged_mesh_indirects_are_the_ones_replay_shows_under_its_caps() {
        use crate::list::indirect::{Argument, Writer};
        use crate::list::replay::MESH_INDIRECTS_LOGGED;
        let mesh = Command::DispatchMeshIndirect {
            arguments: 0x10,
            offset: 0,
            buffer: 0x1000,
        };
        let table = |handle| Command::GraphicsRootTable { index: 2, handle };
        let mut r = Recording::new();
        r.push(table(0xa0));
        r.push(mesh); // 1: not found: shown
        r.push(mesh); // 2: the same pipeline
        r.push(mesh_pipeline(7, TOPOLOGY_TRIANGLE));
        r.push(table(0xb0));
        r.push(mesh); // 5: the CPU's: read, not shown
        r.push(mesh); // 6: copied into: may be shown
        r.push(mesh_pipeline(8, TOPOLOGY_TRIANGLE));
        r.push(mesh); // 8: GPU-written: may be shown
        r.push(mesh_pipeline(9, TOPOLOGY_TRIANGLE));
        r.mark(0x29);
        r.push(mesh); // 10: after the mark: refused as marked
        let found = |writer| Argument {
            at: 0x1000,
            buffer: 0x1000,
            writer,
        };
        r.set_arguments(vec![
            (5, found(Writer::Cpu)),
            (6, found(Writer::Copy)),
            (8, found(Writer::Barrier)),
        ]);
        let mut first = FirstMeshIndirects::new();
        let at = |handle| BTreeMap::from([(2, handle)]);
        assert_eq!(
            logged_meshes(&r, &mut first),
            [(1, at(0xa0)), (2, at(0xa0)), (6, at(0xb0)), (8, at(0xb0))]
        );
        // Four of each description: two of none a list, one of 7 and of 8.
        let more = [(); 4].map(|()| logged_meshes(&r, &mut first).len());
        assert_eq!(more, [4, 2, 2, 0]);
        // Past the run's cap, nothing of a new description.
        let mut first = FirstMeshIndirects::new();
        for description in 0..MESH_INDIRECTS_LOGGED {
            assert!(first.take(Some(100 + description), 1));
        }
        assert!(logged_meshes(&r, &mut first).is_empty());
    }

    #[test]
    fn a_dispatch_is_logged_only_while_its_bound_program_has_room() {
        let mut first = FirstDispatches::default();
        for _ in 0..DISPATCHES_LOGGED_EACH {
            first.take_program(Some(4));
        }
        let full = first.clone();
        let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
        let under_4 = [crate::list::fixtures::compute(4), dispatch];
        assert!(
            logged(&under_4, &mut first).is_empty(),
            "program 4 is full, though no-program dispatches are not"
        );
        assert_eq!(first, full, "a full program's dispatch takes nothing");
        assert_eq!(logged(&[dispatch], &mut first).len(), 1, "no program");
        let unbound = [
            crate::list::fixtures::compute(4),
            Command::NoPipeline,
            dispatch,
        ];
        assert_eq!(logged(&unbound, &mut first).len(), 1, "an unbind unbinds");
        let under_5 = [crate::list::fixtures::compute(5)];
        assert!(logged(&under_5, &mut first).is_empty(), "no dispatch");
    }

    #[test]
    fn one_fold_finds_the_logged_the_mesh_and_the_made_together() {
        use crate::list::{ComputeForm, ComputePipeline};
        let waves = Command::ComputePipeline(ComputePipeline {
            program: 3,
            form: ComputeForm::Waves,
            writes: crate::list::ProgramWrites::Unknown,
            view_heap: false,
        });
        let compute_table = Command::ComputeRootTable {
            index: 0,
            handle: 0x100,
        };
        let graphics_table = Command::GraphicsRootTable {
            index: 2,
            handle: 0x200,
        };
        let mesh = Command::DispatchMeshIndirect {
            arguments: 0x10,
            offset: 0,
            buffer: 0x1000,
        };
        let r = recorded(&[
            waves,
            compute_table,
            graphics_table,
            Command::Dispatch { x: 1, y: 1, z: 1 },
            mesh,
        ]);
        let (first, meshes) = (&mut FirstDispatches::new(), &mut FirstMeshIndirects::new());
        let wanted = wanted_tables(&r, first, meshes);
        let compute_tables = BTreeMap::from([(0, 0x100)]);
        assert_eq!(wanted.logged.len(), 1);
        assert_eq!(wanted.logged[0].index, 3);
        assert_eq!(wanted.made, [(3, compute_tables)]);
        assert_eq!(wanted.meshes, [(4, BTreeMap::from([(2, 0x200)]))]);
    }

    #[test]
    fn the_tables_of_each_dispatch_of_a_made_program_are_taken() {
        use crate::list::{ComputeForm, ComputePipeline};
        let under = |form| {
            Command::ComputePipeline(ComputePipeline {
                program: 3,
                form,
                writes: crate::list::ProgramWrites::Unknown,
                view_heap: false,
            })
        };
        let table = Command::ComputeRootTable {
            index: 0,
            handle: 0x2_0000_0100,
        };
        let direct = Command::Dispatch { x: 1, y: 1, z: 1 };
        let indirect = Command::DispatchIndirect {
            arguments: 0x50,
            offset: 0,
        };
        let commands = [
            direct,
            under(ComputeForm::Undescribed),
            table,
            direct,
            indirect,
            under(ComputeForm::Waves),
            direct,
            indirect,
            under(ComputeForm::GroupShared),
            direct,
            indirect,
        ];
        // An indirect one is taken as a direct one is: its counts are read
        // later, and it may be made (compute replay plan C7).
        let mut r = recorded(&commands);
        let barrier = found(0x50, Writer::Barrier);
        r.set_arguments(vec![(4, barrier), (7, barrier), (10, barrier)]);
        let tables = BTreeMap::from([(0, 0x2_0000_0100)]);
        assert_eq!(made(&r), [(6, tables.clone()), (7, tables)]);
        assert_eq!(made(&Recording::new()), []);
    }

    #[test]
    fn a_dispatch_replay_must_refuse_is_not_taken_for_making() {
        use crate::list::{ComputeForm, ComputePipeline};
        let waves = Command::ComputePipeline(ComputePipeline {
            program: 3,
            form: ComputeForm::Waves,
            writes: crate::list::ProgramWrites::Unknown,
            view_heap: false,
        });
        let indirect = Command::DispatchIndirect {
            arguments: 0x50,
            offset: 0,
        };
        let max = crate::list::DISPATCH_GROUPS_MAX;
        let most = Command::Dispatch {
            x: max,
            y: max,
            z: max,
        };
        let mut r = recorded(&[
            waves,
            Command::Dispatch { x: 4, y: 1, z: 1 }, // 1: made
            Command::Dispatch { x: 1, y: 2, z: 2 }, // 2: in y and z: made
            most,                                   // 3: too many in all
            indirect,                               // 4: the CPU's: made
            indirect,                               // 5: a barrier's: made
            indirect,                               // 6: a copy's: unordered
            indirect,                               // 7: not found
        ]);
        r.set_arguments(vec![
            (4, found(0x50, Writer::Cpu)),
            (5, found(0x50, Writer::Barrier)),
            (6, found(0x50, Writer::Copy)),
        ]);
        let taken: Vec<_> = made(&r).into_iter().map(|(index, _)| index).collect();
        assert_eq!(taken, [1, 2, 4, 5]);
        // After a mark nothing is made, though the log still takes it.
        r.mark(0x29);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let taken: Vec<_> = made(&r).into_iter().map(|(index, _)| index).collect();
        assert_eq!(taken, [1, 2, 4, 5]);
        let logged = logged(r.commands(), &mut FirstDispatches::new());
        assert_eq!(logged.last().map(|d| d.index), Some(8));
    }
}
