//! Resolve log lines said once each, keyed on what they are about rather
//! than on their text, so a draw or dispatch refused or made again does
//! not format its line only to find it said (docs/shader-draw-form.md
//! §12.4). Pure logic, tested headless; the resolver that logs is in the
//! D3D12 code.

use anaconda_shader::ImageUse;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

/// What a made draw's or dispatch's lines name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Subject {
    /// A draw of the api's pipeline description with this number.
    Description(usize),
    /// A dispatch of the compute program with this number.
    Program(usize),
}

impl fmt::Display for Subject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Subject::Description(n) => write!(f, "description {n}"),
            Subject::Program(n) => write!(f, "compute program {n}"),
        }
    }
}

/// A title memory range of `bytes` at `base`, as a refusal names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    /// Its first byte's title address.
    pub base: u64,
    /// Its length in bytes.
    pub bytes: u64,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}+{:#x}", self.base, self.bytes)
    }
}

/// Why a dispatch is given no writable region for its memory, or a mesh
/// draw none to read for its waves' (docs/shader-draw-form.md §12.4 step
/// 86).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegionRefusal {
    /// No root table its launch rows name is bound.
    NoTable,
    /// No region holds the address.
    NotHeld(u64),
    /// The region could not be opened, and the device's reason.
    NotOpened(String),
    /// The region is placed without unordered access, and why: the
    /// region's own reason, shared, not copied a refusal.
    Unordered(Span, Arc<str>),
    /// The region is over 4 GiB.
    Over4GiB(Span),
    /// A named buffer does not lie whole in the regions given, which are
    /// already the most the entry holds: for a program three
    /// (`anaconda_shader::COMPUTE_REGIONS_FIRST`) until its wide entry is
    /// made, then `anaconda_shader::COMPUTE_REGIONS`, as for a wide draw.
    PastMost {
        /// The buffer, its root table and slot.
        buffer: Span,
        parameter: u8,
        slot: u16,
        /// The regions given, the table's first.
        regions: Vec<Span>,
    },
    /// A named buffer runs on past the regions given for it, and none could
    /// be opened where they end (§12.4 step 127).
    Straddles {
        /// The buffer, its root table and slot.
        buffer: Span,
        parameter: u8,
        slot: u16,
        /// Its first byte in no region.
        at: u64,
        /// Why no region was opened there.
        why: Box<RegionRefusal>,
    },
    /// A named buffer based below 4 GiB, read by its low half, lands in
    /// a region given before the one that holds it (§12.4 step 43).
    BufferShadowed {
        /// The buffer, its root table and slot.
        buffer: Span,
        parameter: u8,
        slot: u16,
        /// The earlier region.
        region: Span,
    },
    /// The view heap's region could not be opened, and why
    /// (docs/shader-draw-form.md §12.4 step 43).
    Heap {
        /// The heap's span.
        heap: Span,
        /// Why no region was opened at its start.
        why: Box<RegionRefusal>,
    },
    /// The view heap, read by its low half, would be served bytes of a
    /// region at addresses not their own (§12.4 steps 43 and 80).
    Shadowed {
        /// The heap's span.
        heap: Span,
        /// That region: one given before the heap's or a table's.
        region: Span,
    },
    /// The view heap starts at or above 4 GiB and its low half plus its
    /// bytes cross 4 GiB, so the wave's sum carries into the wrong high
    /// half (§12.4 step 43).
    HeapCarries(Span),
    /// A named table is given no region (§12.4 step 80).
    Table {
        /// The table, as far as its slots are named, and its root
        /// parameter.
        table: Span,
        parameter: u8,
        /// Why not.
        why: TableRefusal,
    },
    /// One of several vertex buffers a draw fetches from is not given whole
    /// (§12.4 step 141).
    VertexBuffer {
        /// The buffer, and the slot it is bound at.
        buffer: Span,
        slot: u32,
        /// Why not.
        why: TableRefusal,
    },
}

/// Why a named table ([`RegionRefusal::Table`]) or a vertex buffer
/// ([`RegionRefusal::VertexBuffer`]) is given no region.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TableRefusal {
    /// None could be opened at it, and why.
    NotOpened(Box<RegionRefusal>),
    /// It does not lie whole in these regions, already the most the entry
    /// holds.
    PastMost(Vec<Span>),
    /// Read by its low half, it lands in this region, given before the one
    /// that holds it.
    Shadowed(Span),
    /// It starts at or above 4 GiB and its low half plus its bytes cross
    /// 4 GiB, as a view heap's do ([`RegionRefusal::HeapCarries`]).
    Carries,
}

impl fmt::Display for RegionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegionRefusal::NoTable => write!(f, "no bound table names a region"),
            RegionRefusal::NotHeld(address) => write!(f, "no region holds {address:#x}"),
            RegionRefusal::NotOpened(why) => write!(f, "{why}"),
            RegionRefusal::Unordered(region, why) => write!(
                f,
                "the region {region} is placed without unordered access, so no dispatch is given it: {why}"
            ),
            RegionRefusal::Over4GiB(region) => write!(f, "the region {region} is over 4 GiB"),
            RegionRefusal::PastMost {
                buffer,
                parameter,
                slot,
                regions,
            } => {
                write!(
                    f,
                    "the buffer {buffer} of root table {parameter} slot {slot} "
                )?;
                not_whole(f, regions)
            }
            RegionRefusal::Straddles {
                buffer,
                parameter,
                slot,
                at,
                why,
            } => write!(
                f,
                "the buffer {buffer} of root table {parameter} slot {slot} runs on past the regions given for it at {at:#x}: {why}"
            ),
            RegionRefusal::BufferShadowed {
                buffer,
                parameter,
                slot,
                region,
            } => write!(
                f,
                "the buffer {buffer} of root table {parameter} slot {slot}, read by its low half, lands in the earlier region {region}"
            ),
            RegionRefusal::Heap { heap, why } => write!(f, "the view heap {heap}: {why}"),
            RegionRefusal::Shadowed { heap, region } => write!(
                f,
                "the view heap {heap}, read by its low half, lands in the region {region}"
            ),
            RegionRefusal::HeapCarries(heap) => write!(f, "the view heap {heap} {CARRIES}"),
            RegionRefusal::Table {
                table,
                parameter,
                why,
            } => write!(f, "root table {parameter} at {table}{why}"),
            RegionRefusal::VertexBuffer { buffer, slot, why } => {
                write!(f, "the vertex buffer {buffer} at slot {slot}{why}")
            }
        }
    }
}

impl TableRefusal {
    /// How many regions it does not lie whole in, when that is why.
    fn regions(&self) -> usize {
        match self {
            TableRefusal::PastMost(regions) => regions.len(),
            _ => 0,
        }
    }
}

impl fmt::Display for TableRefusal {
    /// As it goes on from what is refused.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TableRefusal::NotOpened(why) => write!(f, ": {why}"),
            TableRefusal::PastMost(regions) => {
                f.write_str(" ")?;
                not_whole(f, regions)
            }
            TableRefusal::Shadowed(region) => write!(
                f,
                ", read by its low half, lands in the earlier region {region}"
            ),
            TableRefusal::Carries => write!(f, " {CARRIES}"),
        }
    }
}

/// The end of a line on a table or heap whose low half carries.
const CARRIES: &str = "starts at or above 4 GiB and its low half plus its bytes cross 4 GiB";

/// The end of a line on what is past the most `regions` a dispatch's waves
/// or a wide draw's entries are given, naming them.
fn not_whole(f: &mut fmt::Formatter<'_>, regions: &[Span]) -> fmt::Result {
    write!(
        f,
        "is not whole in the {} regions its waves are given:",
        regions.len()
    )?;
    regions.iter().try_for_each(|region| write!(f, " {region}"))
}

/// Which check refused a made draw's or dispatch's arguments
/// (`Unresolved::Arguments`), as its line names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgumentsRefusal {
    /// A pass's waves, its groups times each group's, past `u64`.
    WaveCount,
    /// The bytes of a pass's wave states past `u64`.
    WavesBytes,
    /// The waves buffer for a pass's wave states could not be made: the
    /// device's error is its own line.
    WavesBuffer,
    /// No room in the launch ring for a draw's or a mesh pass's launch
    /// block, or in the dispatches' for all those of a dispatch's passes.
    LaunchRing,
    /// No room in the image heap for the table of its images' views.
    ImageHeap,
    /// No room in the stops ring for the stop slots.
    StopsRing,
}

impl fmt::Display for ArgumentsRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ArgumentsRefusal::WaveCount => "a pass's waves count past 64 bits",
            ArgumentsRefusal::WavesBytes => "a pass's wave states are past 64 bits of bytes",
            ArgumentsRefusal::WavesBuffer => "the waves buffer could not be made",
            ArgumentsRefusal::LaunchRing => "the launch ring has no room for its blocks",
            ArgumentsRefusal::ImageHeap => "the image heap has no room for its views",
            ArgumentsRefusal::StopsRing => "the stops ring has no room for the stop slots",
        })
    }
}

/// What a resolve line said once is about.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Said {
    /// A compute program refused for a slot that holds no host view.
    Descriptor(usize),
    /// A compute program's first made dispatch.
    Made(usize),
    /// A compute program refused for its group number's SGPR, past the
    /// file.
    GroupSgpr(usize),
    /// A compute program whose launch SGPRs a dispatch could not fill:
    /// its first such dispatch only, as for a descriptor.
    LaunchSgprs(usize),
    /// A compute program whose launch names the view heap's base and a
    /// dispatch of it had no view heap bound: its first such dispatch
    /// only.
    ViewHeapUnbound(usize),
    /// A description whose second memory region was not given: its first
    /// table handle only.
    SecondRegion(usize),
    /// A description whose draw's memory address lies in no held commit
    /// (docs/shader-draw-form.md §12.4 step 58): its first such draw only.
    NoRegion(usize),
    /// A description whose descriptor table's low half names a dword of
    /// its first memory region: its first such draw only.
    TableShadowed(usize),
    /// A dispatch or wide draw refused for its memory, and why.
    Memory(Subject, RegionRefusal),
    /// A dispatch or wide draw refused for the table of this root
    /// parameter, by kind and by how many regions it does not lie whole in:
    /// its program's or description's first such table only, as a title's ring
    /// gives nearly every one another ([`SaidOnce::memory_refused`]).
    Table(Subject, u8, std::mem::Discriminant<TableRefusal>, usize),
    /// A wide draw refused for the vertex buffer bound at this slot, as
    /// [`Said::Table`]: a title's ring gives nearly every draw another.
    VertexBuffer(Subject, u32, std::mem::Discriminant<TableRefusal>, usize),
    /// A dispatch or wide draw refused for the view heap, which a region
    /// would serve at another address: its program's or description's first
    /// such region only, as a title's root views lie in a great many.
    HeapShadowed(Subject),
    /// A dispatch or wide draw refused for the buffer named at this table
    /// and slot, by kind and by how many regions it does not lie whole in:
    /// its program's or description's first such buffer only, as
    /// [`Said::Table`].
    Buffer(
        Subject,
        u8,
        u16,
        std::mem::Discriminant<RegionRefusal>,
        usize,
    ),
    /// A dumped compute program's evidence of what its tables want
    /// (docs/shader-draw-form.md §12.4 step 41): its first dispatch the
    /// host takes, made or refused.
    TablesWanted(usize),
    /// A compute program whose named slots in no held commit were passed
    /// over (docs/shader-draw-form.md §12.4 step 48): its first made
    /// dispatch that passed one over.
    UnheldSlots(usize),
    /// A compute program whose dispatch found a host record at a root
    /// constant's heap index (docs/shader-draw-form.md §12.4 step 52): its
    /// first made such dispatch.
    HeapRecords(usize),
    /// A held commit at this base that a heap record's walk could not
    /// open, and why (docs/shader-draw-form.md §12.4 step 52): its first
    /// failure only.
    HeapRecordCommit(u64),
    /// A held commit at this base that the walk over the buffers a wide
    /// draw's slots name could not open, and why (docs/shader-draw-form.md
    /// §12.4 steps 86 and 93): its first failure only.
    SlotCommit(u64),
    /// A held commit at this base that a wide compute entry's table of
    /// learned commits, or the one draws share, could not be given, and why
    /// (docs/shader-draw-form.md §12.4 steps 123 and 134): its first failure
    /// only.
    LearnedCommit(u64),
    /// An entry of a compute program or a description reported an address
    /// its loads were not given, and what it taught, by kind
    /// (docs/shader-draw-form.md §12.4 steps 56 and 134): its first such
    /// report only.
    Miss(
        Subject,
        std::mem::Discriminant<anaconda_memory::list::learned::Miss>,
    ),
    /// A made draw or dispatch that reached no stop.
    Unreached(Subject),
    /// A draw or dispatch whose arguments were refused, and which check
    /// refused them (docs/shader-draw-form.md §12.4 step 38).
    Arguments(Subject, ArgumentsRefusal),
    /// A description whose vertices or pixels store to a region of title
    /// memory the draw could not be given to write (docs/shader-draw-form.md
    /// §12.4 steps 130 and 138): its first such draw only.
    WrittenNotGiven(usize),
    /// An image a draw's or dispatch's program names and was not given
    /// (docs/shader-draw-form.md §12.4 step 87), once for each such image.
    ImageNotGiven(Subject, ImageUse),
    /// A read of a texture at this address, where both the host and the title
    /// may have put texels (docs/shader-draw-form.md §12.4 step 139): the
    /// first given the bytes `loaded` from title memory, and the first given
    /// the host's texture.
    ImageDoubted {
        /// The title address.
        address: u64,
        /// Whether it was given the bytes loaded from there.
        loaded: bool,
    },
}

impl fmt::Display for Said {
    /// The text the line was once keyed on: for a refusal for memory and
    /// a stop not reached, the line itself.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Said::Descriptor(program) => write!(f, "descriptor {program}"),
            Said::Made(program) => write!(f, "made {}", Subject::Program(*program)),
            Said::GroupSgpr(program) => write!(f, "group SGPR {program}"),
            Said::LaunchSgprs(program) => write!(f, "launch SGPRs {program}"),
            Said::ViewHeapUnbound(program) => write!(f, "view heap unbound {program}"),
            Said::SecondRegion(description) => write!(f, "second region {description}"),
            Said::NoRegion(description) => write!(f, "no region {description}"),
            Said::TableShadowed(description) => write!(f, "table shadowed {description}"),
            Said::Memory(subject, why) => write!(f, "{subject}: memory: {why}"),
            Said::Table(subject, parameter, why, regions) => {
                write!(f, "table {subject} {parameter} {why:?} {regions}")
            }
            Said::VertexBuffer(subject, slot, why, regions) => {
                write!(f, "vertex buffer {subject} {slot} {why:?} {regions}")
            }
            Said::HeapShadowed(subject) => write!(f, "heap shadowed {subject}"),
            Said::Buffer(subject, parameter, slot, why, regions) => {
                write!(f, "buffer {subject} {parameter} {slot} {why:?} {regions}")
            }
            Said::TablesWanted(program) => write!(f, "tables wanted {program}"),
            Said::UnheldSlots(program) => write!(f, "unheld slots {program}"),
            Said::HeapRecords(program) => write!(f, "heap records {program}"),
            Said::HeapRecordCommit(base) => write!(f, "heap record commit {base:#x}"),
            Said::SlotCommit(base) => write!(f, "mesh slot commit {base:#x}"),
            Said::LearnedCommit(base) => write!(f, "learned commit {base:#x}"),
            Said::Miss(subject, kind) => write!(f, "miss {subject} {kind:?}"),
            Said::Unreached(subject) => write!(f, "{subject}: no stop reached"),
            Said::WrittenNotGiven(description) => write!(f, "written region {description}"),
            Said::ImageNotGiven(subject, image) => write!(f, "{subject}: {image:?} not given"),
            Said::ImageDoubted { address, loaded } => {
                write!(f, "doubted image {address:#x}, loaded {loaded}")
            }
            Said::Arguments(subject, why) => write!(f, "{subject}: arguments refused: {why}"),
        }
    }
}

/// Where a draw's memory address was taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryFrom {
    /// The root view bound at this root parameter index.
    RootView(u32),
    /// The vertex buffer its entry fetches from, with no root view named.
    FetchedVertexBuffer,
}

/// What title memory holds at an address no held commit covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unheld {
    /// The address is 0.
    Null,
    /// Committed and readable by the CPU, but in no graphics commit the
    /// host holds.
    NoGraphicsCommit,
    /// Not committed, or not readable by the CPU.
    NotCommitted,
}

/// The line said once a description when a draw of `description` is
/// refused `Memory` because its memory `address`, taken `from`, lies in
/// no held commit, and what title memory holds there (`unheld`).
pub fn no_region_line(
    description: usize,
    from: MemoryFrom,
    address: u64,
    unheld: Unheld,
) -> String {
    let from = match from {
        MemoryFrom::RootView(index) => format!("the root view at parameter {index}"),
        MemoryFrom::FetchedVertexBuffer => "the fetched vertex buffer".to_string(),
    };
    let unheld = match unheld {
        Unheld::Null => "null",
        Unheld::NoGraphicsCommit => "committed title memory in no graphics commit",
        Unheld::NotCommitted => "not committed",
    };
    format!(
        "{}: memory: no held commit holds {address:#x}, from {from}: {unheld}",
        Subject::Description(description)
    )
}

/// The keys said so far in a run.
#[derive(Debug, Default)]
pub struct SaidOnce {
    said: HashSet<Said>,
}

impl SaidOnce {
    /// The line `line` makes of `key` the first time `key` is said; None
    /// after, with `line` not called.
    pub fn first(&mut self, key: Said, line: impl FnOnce(&Said) -> String) -> Option<String> {
        if self.said.contains(&key) {
            return None;
        }
        let made = line(&key);
        self.said.insert(key);
        Some(made)
    }

    /// The line on a dispatch or wide draw of `subject` refused for its
    /// memory for `why`, the first time it is refused for that reason; a
    /// table's, a vertex buffer's, a named buffer's, or a region the view
    /// heap would be read in, is the same reason at another address
    /// ([`Said::Table`], [`Said::VertexBuffer`], [`Said::Buffer`],
    /// [`Said::HeapShadowed`]).
    pub fn memory_refused(&mut self, subject: Subject, why: RegionRefusal) -> Option<String> {
        let key = match &why {
            RegionRefusal::Table { parameter, why, .. } => Said::Table(
                subject,
                *parameter,
                std::mem::discriminant(why),
                why.regions(),
            ),
            RegionRefusal::VertexBuffer { slot, why, .. } => {
                Said::VertexBuffer(subject, *slot, std::mem::discriminant(why), why.regions())
            }
            RegionRefusal::PastMost {
                parameter, slot, ..
            }
            | RegionRefusal::Straddles {
                parameter, slot, ..
            }
            | RegionRefusal::BufferShadowed {
                parameter, slot, ..
            } => {
                let regions = match &why {
                    RegionRefusal::PastMost { regions, .. } => regions.len(),
                    _ => 0,
                };
                let kind = std::mem::discriminant(&why);
                Said::Buffer(subject, *parameter, *slot, kind, regions)
            }
            RegionRefusal::Shadowed { .. } => Said::HeapShadowed(subject),
            _ => return self.first(Said::Memory(subject, why), Said::to_string),
        };
        self.first(key, |_| Said::Memory(subject, why).to_string())
    }

    /// Whether `key` is said now for the first time, for a line made from
    /// more than the key.
    pub fn first_time(&mut self, key: Said) -> bool {
        self.said.insert(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusing_twice_formats_once() {
        let mut said = SaidOnce::default();
        let mut formatted = 0;
        let mut refuse = |why: RegionRefusal| {
            said.first(Said::Memory(Subject::Program(3), why), |key| {
                formatted += 1;
                format!("{key:?}")
            })
        };
        assert!(refuse(RegionRefusal::NotHeld(0x1000)).is_some());
        assert!(refuse(RegionRefusal::NotHeld(0x1000)).is_none());
        assert!(refuse(RegionRefusal::NotHeld(0x2000)).is_some(), "another");
        assert_eq!(formatted, 2);
        // Another program, or another kind of line, is its own key.
        assert!(said
            .first(
                Said::Memory(Subject::Program(4), RegionRefusal::NoTable),
                |_| String::new()
            )
            .is_some());
        assert!(said.first(Said::Descriptor(3), |_| String::new()).is_some());
        assert!(said
            .first(Said::Descriptor(3), |_| unreachable!())
            .is_none());
        assert!(said.first_time(Said::Made(3)));
        assert!(!said.first_time(Said::Made(3)), "said once only");
        assert!(said.first_time(Said::LaunchSgprs(3)), "its own key");
        assert!(said.first_time(Said::ViewHeapUnbound(3)), "its own key");
        assert!(said.first_time(Said::UnheldSlots(3)), "its own key");
        assert!(!said.first_time(Said::UnheldSlots(3)), "said once only");
    }

    #[test]
    fn a_region_refused_is_said_once_a_subject_place_and_kind_whatever_its_address() {
        let mut said = SaidOnce::default();
        let past = |regions| TableRefusal::PastMost(vec![Span { base: 0, bytes: 1 }; regions]);
        let mut refuse = |program, parameter, base, why| {
            let table = Span { base, bytes: 0x20 };
            let why = RegionRefusal::Table {
                table,
                parameter,
                why,
            };
            said.memory_refused(program, why)
        };
        let of = Subject::Program;
        assert_eq!(
            refuse(of(3), 1, 0x5000, past(3)).as_deref(),
            Some(
                "compute program 3: memory: root table 1 at 0x5000+0x20 is not whole in the 3 \
                 regions its waves are given: 0x0+0x1 0x0+0x1 0x0+0x1"
            )
        );
        assert_eq!(refuse(of(3), 1, 0x6000, past(3)), None, "another handle");
        // A mesh draw's description of the same number is another subject.
        let line = refuse(Subject::Description(3), 1, 0x5000, past(3)).unwrap();
        let start = "description 3: memory: root table 1 at 0x5000+0x20 is not whole";
        assert!(line.starts_with(start), "{line}");
        for (program, parameter, why) in [
            (of(3), 1, TableRefusal::Carries),
            (of(3), 1, TableRefusal::Shadowed(Span { base: 0, bytes: 1 })),
            (of(3), 1, past(8)),
            (of(3), 2, past(3)),
            (of(4), 1, past(3)),
        ] {
            assert!(refuse(program, parameter, 0x5000, why).is_some());
        }
        // A vertex buffer, by its slot.
        let mut vertices = |base, slot, why| {
            let buffer = Span { base, bytes: 0x20 };
            said.memory_refused(of(3), RegionRefusal::VertexBuffer { buffer, slot, why })
        };
        assert!(vertices(0x5000, 1, past(8)).is_some());
        assert_eq!(vertices(0x6000, 1, past(8)), None, "another address");
        assert!(vertices(0x5000, 2, past(8)).is_some(), "another slot");
        let why = TableRefusal::NotOpened(Box::new(RegionRefusal::NotHeld(0x5000)));
        assert!(vertices(0x5000, 1, why).is_some(), "another reason");
        // A buffer past the most regions, by its slot.
        let mut past = |base, slot, regions| {
            let why = RegionRefusal::PastMost {
                buffer: Span { base, bytes: 4 },
                parameter: 1,
                slot,
                regions: vec![Span { base: 0, bytes: 1 }; regions],
            };
            said.memory_refused(of(3), why)
        };
        assert!(past(0x5000, 2, 3).is_some());
        assert_eq!(past(0x6000, 2, 3), None, "another address");
        assert!(past(0x5000, 3, 3).is_some(), "another slot");
        assert!(past(0x5000, 2, 8).is_some(), "on the wide entry");
        let (parameter, slot) = (1, 2);
        let [near, far, region] = [0x5000, 0x6000, 0].map(|base| Span { base, bytes: 1 });
        let straddles = |buffer| RegionRefusal::Straddles {
            buffer,
            parameter,
            slot,
            at: 0x7000,
            why: Box::new(RegionRefusal::NotHeld(0x7000)),
        };
        let shadowed = |buffer| RegionRefusal::BufferShadowed {
            buffer,
            parameter,
            slot,
            region,
        };
        assert!(said.memory_refused(of(3), straddles(near)).is_some());
        assert_eq!(said.memory_refused(of(3), straddles(far)), None);
        assert!(said.memory_refused(of(3), shadowed(near)).is_some());
        assert_eq!(said.memory_refused(of(3), shadowed(far)), None);
        // The view heap in a region at another address, of a mesh draw.
        let mut heap_in = |subject, base| {
            let heap = Span {
                base: 0x2_0000_5000,
                bytes: 0x2000,
            };
            let region = Span { base, bytes: 1 };
            said.memory_refused(subject, RegionRefusal::Shadowed { heap, region })
        };
        let draw = Subject::Description(3);
        assert!(heap_in(draw, 0x5000).is_some());
        assert_eq!(heap_in(draw, 0x6000), None, "another region");
        assert!(heap_in(Subject::Description(4), 0x6000).is_some());
        // Any other refusal is its own, as its addresses say it.
        assert!(said
            .memory_refused(of(3), RegionRefusal::NotHeld(0x1000))
            .is_some());
        assert!(said
            .memory_refused(of(3), RegionRefusal::NotHeld(0x1000))
            .is_none());
        assert!(said
            .memory_refused(of(3), RegionRefusal::NotHeld(0x2000))
            .is_some());
    }

    #[test]
    fn an_arguments_refusal_is_said_once_a_subject_and_cause_naming_the_cause() {
        let mut said = SaidOnce::default();
        let program = Subject::Program(3);
        let key = |what, why| Said::Arguments(what, why);
        let line = said.first(key(program, ArgumentsRefusal::LaunchRing), Said::to_string);
        assert_eq!(
            line.as_deref(),
            Some(
                "compute program 3: arguments refused: the launch ring has no room for its blocks"
            )
        );
        assert!(said
            .first(
                key(program, ArgumentsRefusal::LaunchRing),
                |_| unreachable!()
            )
            .is_none());
        // Another cause, or another subject, is its own line.
        assert!(said.first_time(key(program, ArgumentsRefusal::StopsRing)));
        assert!(said.first_time(key(Subject::Description(3), ArgumentsRefusal::LaunchRing)));
        let texts = [
            (
                ArgumentsRefusal::WaveCount,
                "a pass's waves count past 64 bits",
            ),
            (
                ArgumentsRefusal::WavesBytes,
                "a pass's wave states are past 64 bits of bytes",
            ),
            (
                ArgumentsRefusal::WavesBuffer,
                "the waves buffer could not be made",
            ),
            (
                ArgumentsRefusal::StopsRing,
                "the stops ring has no room for the stop slots",
            ),
        ];
        for (why, text) in texts {
            assert_eq!(why.to_string(), text);
        }
    }

    #[test]
    fn refusals_and_subjects_read_as_their_lines_did() {
        let span = |base, bytes| Span { base, bytes };
        let table = |why| RegionRefusal::Table {
            table: span(0x5000, 0x40),
            parameter: 1,
            why,
        };
        let said = [
            (RegionRefusal::NoTable, "no bound table names a region"),
            (RegionRefusal::NotHeld(0x40), "no region holds 0x40"),
            (RegionRefusal::NotOpened("no heap".into()), "no heap"),
            (
                RegionRefusal::Unordered(span(0x1000, 0x200), "a render target".into()),
                "the region 0x1000+0x200 is placed without unordered access, so no dispatch \
                 is given it: a render target",
            ),
            (
                RegionRefusal::Over4GiB(span(0x1000, 1 << 33)),
                "the region 0x1000+0x200000000 is over 4 GiB",
            ),
            (
                RegionRefusal::PastMost {
                    buffer: span(0x9000, 0x10),
                    parameter: 2,
                    slot: 4,
                    regions: vec![
                        span(0x1000, 0x100),
                        span(0x5000, 0x100),
                        span(0x7000, 0x100),
                    ],
                },
                "the buffer 0x9000+0x10 of root table 2 slot 4 is not whole in the 3 regions its \
                 waves are given: 0x1000+0x100 0x5000+0x100 0x7000+0x100",
            ),
            (
                RegionRefusal::Straddles {
                    buffer: span(0x50f0, 0x20),
                    parameter: 2,
                    slot: 1,
                    at: 0x5100,
                    why: Box::new(RegionRefusal::NotHeld(0x5100)),
                },
                "the buffer 0x50f0+0x20 of root table 2 slot 1 runs on past the regions \
                 given for it at 0x5100: no region holds 0x5100",
            ),
            (
                RegionRefusal::BufferShadowed {
                    buffer: span(0x9000, 0x20),
                    parameter: 0,
                    slot: 3,
                    region: span(0x1_0000_8000, 0x2000),
                },
                "the buffer 0x9000+0x20 of root table 0 slot 3, read by its low half, lands in \
                 the earlier region 0x100008000+0x2000",
            ),
            (
                RegionRefusal::Heap {
                    heap: span(0x2_0000_8000, 0x300),
                    why: Box::new(RegionRefusal::NotHeld(0x2_0000_8000)),
                },
                "the view heap 0x200008000+0x300: no region holds 0x200008000",
            ),
            (
                RegionRefusal::HeapCarries(span(0x1_ffff_ff00, 0x300)),
                "the view heap 0x1ffffff00+0x300 starts at or above 4 GiB and its low half plus \
                 its bytes cross 4 GiB",
            ),
            (
                RegionRefusal::Shadowed {
                    heap: span(0x1_0000_8000, 0x300),
                    region: span(0x8000, 0x200),
                },
                "the view heap 0x100008000+0x300, read by its low half, lands in the region \
                 0x8000+0x200",
            ),
            (
                table(TableRefusal::NotOpened(Box::new(RegionRefusal::NotHeld(
                    0x5000,
                )))),
                "root table 1 at 0x5000+0x40: no region holds 0x5000",
            ),
            (
                table(TableRefusal::PastMost(vec![
                    span(0x1000, 0x100),
                    span(0x7000, 0x100),
                ])),
                "root table 1 at 0x5000+0x40 is not whole in the 2 regions its waves are given: \
                 0x1000+0x100 0x7000+0x100",
            ),
            (
                table(TableRefusal::Shadowed(span(0x1_0000_5000, 0x100))),
                "root table 1 at 0x5000+0x40, read by its low half, lands in the earlier \
                 region 0x100005000+0x100",
            ),
            (
                table(TableRefusal::Carries),
                "root table 1 at 0x5000+0x40 starts at or above 4 GiB and its low half plus \
                 its bytes cross 4 GiB",
            ),
            (
                RegionRefusal::VertexBuffer {
                    buffer: span(0x9000, 0x40),
                    slot: 1,
                    why: TableRefusal::PastMost(vec![span(0x1000, 0x100)]),
                },
                "the vertex buffer 0x9000+0x40 at slot 1 is not whole in the 1 regions its \
                 waves are given: 0x1000+0x100",
            ),
        ];
        for (refusal, line) in said {
            assert_eq!(refusal.to_string(), line);
        }
        assert_eq!(Subject::Description(7).to_string(), "description 7");
        assert_eq!(Subject::Program(3).to_string(), "compute program 3");
        let lines = [
            (Said::Descriptor(3), "descriptor 3"),
            (Said::Made(3), "made compute program 3"),
            (
                Said::Memory(Subject::Program(3), RegionRefusal::NotHeld(0x40)),
                "compute program 3: memory: no region holds 0x40",
            ),
            (
                Said::Unreached(Subject::Description(7)),
                "description 7: no stop reached",
            ),
        ];
        for (said, line) in lines {
            assert_eq!(said.to_string(), line);
        }
    }

    #[test]
    fn a_draw_address_in_no_held_commit_says_where_it_came_from_and_what_is_there() {
        let line = |from, address, unheld| no_region_line(7, from, address, unheld);
        assert_eq!(
            line(MemoryFrom::RootView(2), 0, Unheld::Null),
            "description 7: memory: no held commit holds 0x0, from the root view at parameter 2: null"
        );
        assert_eq!(
            line(MemoryFrom::RootView(0), 0x5000, Unheld::NoGraphicsCommit),
            "description 7: memory: no held commit holds 0x5000, from the root view at parameter 0: committed title memory in no graphics commit"
        );
        assert_eq!(
            line(MemoryFrom::FetchedVertexBuffer, 0x6000, Unheld::NotCommitted),
            "description 7: memory: no held commit holds 0x6000, from the fetched vertex buffer: not committed"
        );
        let mut said = SaidOnce::default();
        assert!(said.first_time(Said::NoRegion(7)));
        assert!(!said.first_time(Said::NoRegion(7)), "once a description");
        assert!(said.first_time(Said::TableShadowed(7)), "its own key");
    }

    #[test]
    fn a_programs_heap_records_are_said_once() {
        let mut said = SaidOnce::default();
        assert!(said.first_time(Said::HeapRecords(3)));
        assert!(!said.first_time(Said::HeapRecords(3)));
        assert!(said.first_time(Said::HeapRecords(4)), "another program");
        assert_eq!(Said::HeapRecords(3).to_string(), "heap records 3");
        assert!(said.first_time(Said::HeapRecordCommit(0x1000)));
        assert!(!said.first_time(Said::HeapRecordCommit(0x1000)));
        assert_eq!(
            Said::HeapRecordCommit(0x1000).to_string(),
            "heap record commit 0x1000"
        );
        assert!(said.first_time(Said::SlotCommit(0x1000)), "its own key");
        assert_eq!(
            Said::SlotCommit(0x1000).to_string(),
            "mesh slot commit 0x1000"
        );
        assert!(said.first_time(Said::LearnedCommit(0x1000)), "its own key");
        assert_eq!(
            Said::LearnedCommit(0x1000).to_string(),
            "learned commit 0x1000"
        );
    }
}
