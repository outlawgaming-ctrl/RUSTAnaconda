//! Compute root tables read at the execute, as pure logic: evidence of
//! which buffers a refused compute dispatch may write
//! (docs/shader-draw-form.md §12.4 step 7).
//!
//! A root table's handle is a title address, and the table holds the
//! console's 32-byte descriptors there ([`DESCRIPTOR_BYTES`]). The queue
//! reads the first [`DESCRIPTORS_READ`] of each table a logged dispatch
//! binds when its list is executed, as it reads an indirect mesh count,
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
//! The tables of every dispatch, direct or indirect, under a program whose
//! entry was made are read the same way ([`made_dispatches`]): a host-made
//! view's record in a slot the program names is where the dispatch's
//! buffers are found (compute replay plan D). Those reads are a
//! dispatch's input: the title wrote its tables when it recorded the list,
//! before the execute.

use super::replay::{may_be_shown, FirstDispatches, FirstMeshIndirects};
use super::view::DESCRIPTOR_BYTES;
use super::{u32_at, Bound, Command, ComputeForm, Recording, WORD_BYTES};
use anaconda_wave::memory::scalar_descriptor;
use std::collections::BTreeMap;
use std::fmt;

/// Descriptors read at the start of each table: run 223/224 saw a compute
/// program load its store target from slot 4 and read slot 2 as eight
/// dwords (compute replay plan §13.1), so eight, past both.
pub const DESCRIPTORS_READ: usize = 8;

/// The bytes read of each table.
pub const TABLE_READ_BYTES: u64 = (DESCRIPTORS_READ * DESCRIPTOR_BYTES) as u64;

/// Dwords of a buffer descriptor (V#), at the start of a descriptor.
const V_DWORDS: usize = 4;

/// Dwords of one descriptor, all logged raw.
pub const DESCRIPTOR_DWORDS: usize = DESCRIPTOR_BYTES / WORD_BYTES;

/// Buffers seen this run that a compute pass may write: those marked
/// GPU-written, and the indirect mesh arguments buffers, each by its title
/// address and width.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteTargets {
    gpu_written: BTreeMap<u64, u64>,
    mesh_arguments: BTreeMap<u64, u64>,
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
            gpu_written: BTreeMap::new(),
            mesh_arguments: BTreeMap::new(),
        }
    }

    /// Notes the buffer of `bytes` at `address` as marked GPU-written.
    pub fn add_gpu_written(&mut self, address: u64, bytes: u64) {
        self.gpu_written.insert(address, bytes);
    }

    /// Notes the buffer of `bytes` at `address` as an indirect mesh
    /// arguments buffer.
    pub fn add_mesh_arguments(&mut self, address: u64, bytes: u64) {
        self.mesh_arguments.insert(address, bytes);
    }

    /// Which kinds of buffer the `bytes` at `base` overlap: none when
    /// `bytes` is 0.
    pub fn overlaps(&self, base: u64, bytes: u64) -> Overlaps {
        if bytes == 0 {
            return Overlaps::default();
        }
        let end = base.saturating_add(bytes);
        let any = |buffers: &BTreeMap<u64, u64>| {
            buffers
                .range(..end)
                .any(|(&at, &len)| base < at.saturating_add(len))
        };
        Overlaps {
            gpu_written: any(&self.gpu_written),
            mesh_arguments: any(&self.mesh_arguments),
        }
    }
}

/// One descriptor read from a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableDescriptor {
    /// A buffer descriptor: its base address, the bytes it bounds, and
    /// which [`WriteTargets`] those overlap.
    Buffer {
        base: u64,
        bytes: u64,
        overlaps: Overlaps,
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
    /// Its first [`DESCRIPTORS_READ`] descriptors, `None` when its bytes
    /// could not be read.
    pub descriptors: Option<Vec<ReadDescriptor>>,
}

impl TableRead {
    /// The read of table `index` at `handle` from `bytes`, its first
    /// [`TABLE_READ_BYTES`] when they could be read, each buffer checked
    /// against `targets`.
    pub fn of(index: u32, handle: u64, bytes: Option<&[u8]>, targets: &WriteTargets) -> TableRead {
        let descriptors = bytes.map(|bytes| {
            bytes
                .chunks_exact(DESCRIPTOR_BYTES)
                .take(DESCRIPTORS_READ)
                .map(|d| {
                    let raw = std::array::from_fn(|i| u32_at(d, i * WORD_BYTES));
                    let v_sharp = std::array::from_fn::<_, V_DWORDS, _>(|i| raw[i]);
                    let decoded = match scalar_descriptor(v_sharp) {
                        Ok(buffer) => {
                            let bytes = buffer.bound.map_or(u64::from(u32::MAX), u64::from);
                            TableDescriptor::Buffer {
                                base: buffer.base,
                                bytes,
                                overlaps: targets.overlaps(buffer.base, bytes),
                            }
                        }
                        Err(_) => TableDescriptor::NotBuffer,
                    };
                    ReadDescriptor { raw, decoded }
                })
                .collect()
        });
        TableRead {
            index,
            handle,
            descriptors,
        }
    }
}

impl fmt::Display for TableRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at {:#x}: ", self.index, self.handle)?;
        match &self.descriptors {
            None => write!(f, "unread"),
            Some(descriptors) => {
                let shown: Vec<_> = descriptors.iter().map(|d| d.to_string()).collect();
                write!(f, "[{}]", shown.join(", "))
            }
        }
    }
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

/// Each dispatch in `commands` that `first` takes for the log, with what
/// its list bound for it. A list in which no dispatch can be taken is not
/// folded.
pub fn logged_dispatches(commands: &[Command], first: &mut FirstDispatches) -> Vec<LoggedDispatch> {
    if !any_dispatch_wanted(commands, first) {
        return Vec::new();
    }
    let mut bound = Bound::default();
    let mut taken = Vec::new();
    for (index, &command) in commands.iter().enumerate() {
        let indirect = match command {
            Command::Dispatch { .. } => Some(None),
            Command::DispatchIndirect { arguments, offset } => Some(Some((arguments, offset))),
            _ => None,
        };
        if let Some(indirect) = indirect {
            let program = bound.compute_program();
            if first.take_program(program) {
                taken.push(LoggedDispatch {
                    index,
                    program,
                    root_signature: bound.compute_root_signature,
                    tables: bound.compute_tables.clone(),
                    indirect,
                });
            }
        }
        bound.apply(command);
    }
    taken
}

/// Each dispatch in `commands`, direct or indirect, under a compute program
/// whose entry was made ([`ComputeForm::Waves`]), by command index, with
/// the compute root tables bound for it: the host finds the buffers its
/// program's slots name in them (compute replay plan D). An indirect one
/// may be made once its counts are read (compute replay plan C7), so its
/// tables are read too.
pub fn made_dispatches(commands: &[Command]) -> Vec<(usize, BTreeMap<u32, u64>)> {
    let mut bound = Bound::default();
    let mut taken = Vec::new();
    for (index, &command) in commands.iter().enumerate() {
        let made = bound.compute.is_some_and(|c| c.form == ComputeForm::Waves);
        let dispatch = matches!(
            command,
            Command::Dispatch { .. } | Command::DispatchIndirect { .. }
        );
        if made && dispatch {
            taken.push((index, bound.compute_tables.clone()));
        }
        bound.apply(command);
    }
    taken
}

/// Each indirect mesh dispatch in `recording` that replay may show to the
/// host as refused for its count ([`may_be_shown`], not after a mark) and
/// that `first` takes for the log, by command index, with the graphics
/// root tables bound for it: the replayer takes a slot under the same caps
/// for the same ones, whatever replay makes of them, and logs those it
/// refuses ([`crate::list::replay::Host::unshown_mesh_indirect`], compute
/// replay plan E). Read after the queue has kept where the counts lie.
/// Once `first` is full no list is folded.
pub fn logged_mesh_indirects(
    recording: &Recording,
    first: &mut FirstMeshIndirects,
) -> Vec<(usize, BTreeMap<u32, u64>)> {
    let mesh = |c: &Command| matches!(c, Command::DispatchMeshIndirect { .. });
    if first.full() || !recording.commands().iter().any(mesh) {
        return Vec::new();
    }
    let mut bound = Bound::default();
    let mut taken = Vec::new();
    for (index, &command) in recording.commands().iter().enumerate() {
        if let Command::DispatchMeshIndirect { buffer, .. } = command {
            let shown =
                recording.marked_before(index).is_none() && may_be_shown(recording.argument(index));
            if shown && first.take_buffer(buffer) {
                taken.push((index, bound.graphics_tables.clone()));
            }
        }
        bound.apply(command);
    }
    taken
}

/// Whether any dispatch in `commands` is under a compute program, bound as
/// [`Bound`] binds it, whose first dispatches `first` has not all taken.
fn any_dispatch_wanted(commands: &[Command], first: &FirstDispatches) -> bool {
    let mut bound = Bound::default();
    commands.iter().any(|&command| {
        let wanted = matches!(
            command,
            Command::Dispatch { .. } | Command::DispatchIndirect { .. }
        ) && !first.full(bound.compute_program());
        bound.apply(command);
        wanted
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::fixtures::compute;
    use crate::list::replay::DISPATCHES_LOGGED_EACH;
    use anaconda_wave::memory::RAW_BOUNDED;

    /// A raw bounded V# of `bytes` at `base`, padded to a descriptor.
    fn v_sharp(base: u64, bytes: u32) -> Vec<u8> {
        let words = [base as u32, (base >> 32) as u32, bytes, RAW_BOUNDED];
        let mut d: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.resize(DESCRIPTOR_BYTES, 0);
        d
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
    }

    #[test]
    fn a_table_reads_its_first_descriptors_as_buffers_and_marks_candidates() {
        let mut targets = WriteTargets::default();
        targets.add_mesh_arguments(0xd659c4000, 0x400);
        let mut image = vec![0u8; DESCRIPTOR_BYTES];
        image[12..16].copy_from_slice(&(2u32 << 30).to_le_bytes());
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
        let read = TableRead::of(2, 0xabc0, Some(&bytes), &targets);
        let descriptors = read.descriptors.as_ref().unwrap();
        assert_eq!(descriptors.len(), DESCRIPTORS_READ, "the first eight only");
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
                 0x4000+0x10 raw [4000 0 10 {raw:x} 11 22 33 44], {zero}, {zero}]",
                raw = RAW_BOUNDED
            )
        );
        let unread = TableRead::of(0, 0x10, None, &targets);
        assert_eq!(unread.to_string(), "0 at 0x10: unread");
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
        let taken = logged_dispatches(&commands, &mut first);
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
            logged_dispatches(&commands, &mut first).is_empty(),
            "nothing more of a program past its cap"
        );
        // A dispatch under no program has a cap of its own.
        let bare = [Command::DispatchIndirect {
            arguments: 0x10,
            offset: 0x20,
        }];
        assert_eq!(
            logged_dispatches(&bare, &mut first),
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
        use crate::list::replay::MESH_INDIRECTS_LOGGED_EACH_BUFFER;
        let mesh = |buffer| Command::DispatchMeshIndirect {
            arguments: 0x10,
            offset: 0,
            buffer,
        };
        let table = |handle| Command::GraphicsRootTable { index: 2, handle };
        let mut r = Recording::new();
        r.push(table(0xa0));
        r.push(mesh(0x1000)); // 1: not found: shown
        r.push(mesh(0x1000)); // 2: GPU-written: may be shown
        r.push(table(0xb0));
        r.push(mesh(0x1000)); // 4: the CPU's: read, not shown
        r.push(mesh(0x2000)); // 5: copied into: may be shown
        r.mark(0x29);
        r.push(mesh(0x3000)); // 6: after the mark: refused as marked
        let found = |writer| Argument {
            at: 0x1000,
            buffer: 0x1000,
            writer,
        };
        r.set_arguments(vec![
            (2, found(Writer::Barrier)),
            (4, found(Writer::Cpu)),
            (5, found(Writer::Copy)),
        ]);
        let mut first = FirstMeshIndirects::new();
        let at = |handle| BTreeMap::from([(2, handle)]);
        assert_eq!(
            logged_mesh_indirects(&r, &mut first),
            [(1, at(0xa0)), (2, at(0xa0)), (5, at(0xb0))]
        );
        // The buffer's cap, then the run's: nothing more is folded.
        let more = MESH_INDIRECTS_LOGGED_EACH_BUFFER as usize - 2;
        assert_eq!(logged_mesh_indirects(&r, &mut first).len(), more + 1);
        let mut buffer = 1 << 32;
        while !first.full() {
            first.take_buffer(buffer);
            buffer += 1 << 32;
        }
        assert!(logged_mesh_indirects(&r, &mut first).is_empty());
    }

    #[test]
    fn a_list_is_folded_only_while_a_bound_program_has_dispatches_to_log() {
        let mut first = FirstDispatches::default();
        for _ in 0..DISPATCHES_LOGGED_EACH {
            first.take_program(Some(4));
        }
        let dispatch = Command::Dispatch { x: 1, y: 1, z: 1 };
        let under_4 = [crate::list::fixtures::compute(4), dispatch];
        assert!(
            !any_dispatch_wanted(&under_4, &first),
            "program 4 is full, though no-program dispatches are not"
        );
        assert!(any_dispatch_wanted(&[dispatch], &first), "no program");
        let unbound = [
            crate::list::fixtures::compute(4),
            Command::NoPipeline,
            dispatch,
        ];
        assert!(any_dispatch_wanted(&unbound, &first), "an unbind unbinds");
        let under_5 = [crate::list::fixtures::compute(5)];
        assert!(!any_dispatch_wanted(&under_5, &first), "no dispatch");
    }

    #[test]
    fn the_tables_of_each_dispatch_of_a_made_program_are_taken() {
        use crate::list::{ComputeForm, ComputePipeline};
        let under = |form| Command::ComputePipeline(ComputePipeline { program: 3, form });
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
        let tables = BTreeMap::from([(0, 0x2_0000_0100)]);
        let taken = made_dispatches(&commands);
        assert_eq!(taken, [(6, tables.clone()), (7, tables)]);
        assert_eq!(made_dispatches(&[]), []);
    }
}
