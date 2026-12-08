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
//! entry was made are read the same way ([`WantedTables::made`]): a host-made
//! view's record in a slot the program names is where the dispatch's
//! buffers are found (compute replay plan D). Those reads are a
//! dispatch's input: the title wrote its tables when it recorded the list,
//! before the execute.

use super::indirect::Writer;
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
    /// against `targets` when given. Only a logged read is checked: the
    /// check is for its line, and walks the targets below each buffer.
    pub fn of(
        index: u32,
        handle: u64,
        bytes: Option<&[u8]>,
        targets: Option<&WriteTargets>,
    ) -> TableRead {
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
                                overlaps: targets.map(|t| t.overlaps(buffer.base, bytes)),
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
    /// The dispatches whose program's entry was made and that replay may
    /// make ([`may_be_made`]), by command index, with the compute root
    /// tables bound.
    pub made: Vec<(usize, BTreeMap<u32, u64>)>,
}

/// Each command of `recording` whose root tables the queue reads, in one
/// fold of its binds:
///
/// - each dispatch, direct or indirect, that `first` takes for the log;
/// - each indirect mesh dispatch that replay may show to the host as
///   refused for its count ([`may_be_shown`], not after a mark) and that
///   `first_meshes` takes, while it is not full at the start: the replayer
///   takes a slot under the same caps for the same ones, whatever replay
///   makes of them, and logs those it refuses
///   ([`crate::list::replay::Host::unshown_mesh_indirect`], compute replay
///   plan E). Read after the queue has kept where the counts lie;
/// - each dispatch under a compute program whose entry was made
///   ([`ComputeForm::Waves`]) that replay may make ([`may_be_made`]): the
///   host finds the buffers its program's slots name in its tables
///   (compute replay plan D). An indirect one may be made once its counts
///   are read (compute replay plan C7), so its tables are read too.
pub fn wanted_tables(
    recording: &Recording,
    first: &mut FirstDispatches,
    first_meshes: &mut FirstMeshIndirects,
) -> WantedTables {
    let meshes_open = !first_meshes.full();
    let mut bound = Bound::default();
    let mut wanted = WantedTables::default();
    for (index, &command) in recording.commands().iter().enumerate() {
        let made = may_be_made(recording, index, command);
        match command {
            Command::Dispatch { .. } => wanted.dispatch((index, made), &bound, None, first),
            Command::DispatchIndirect { arguments, offset } => {
                let indirect = Some((arguments, offset));
                wanted.dispatch((index, made), &bound, indirect, first)
            }
            Command::DispatchMeshIndirect { buffer, .. } if meshes_open => {
                let shown = recording.marked_before(index).is_none()
                    && may_be_shown(recording.argument(index));
                if shown && first_meshes.take_buffer(buffer) {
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
/// mark, a direct one of one group in y and z, an indirect one whose
/// argument was found in a buffer no copy marked. Replay refuses every
/// other one before its tables are used: as marked, for its groups
/// ([`super::replay::Unresolved::ComputeGroups`]), or for its argument
/// (not read, or unordered: [`super::indirect::Written::freshness`]
/// takes a copy's mark as never ordered).
fn may_be_made(recording: &Recording, index: usize, command: Command) -> bool {
    if recording.marked_before(index).is_some() {
        return false;
    }
    match command {
        Command::Dispatch { y, z, .. } => y == 1 && z == 1,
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
    /// taken for making. The replayer counts its own first dispatches,
    /// refused ones only, so it may log a dispatch read only for making:
    /// its buffers then say they were not checked.
    pub logged: bool,
}

impl WantedTables {
    /// Each command whose tables are read, by command index, once: a
    /// dispatch both logged and taken for making is read once, logged.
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
        let made = self.made.into_iter().map(|(index, tables)| {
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
    /// the log when `first` takes it and for making when its program's
    /// entry was made and replay `may_be_made` it.
    fn dispatch(
        &mut self,
        (index, may_be_made): (usize, bool),
        bound: &Bound,
        indirect: Option<(u64, u64)>,
        first: &mut FirstDispatches,
    ) {
        let program = bound.compute_program();
        if first.take_program(program) {
            self.logged.push(LoggedDispatch {
                index,
                program,
                root_signature: bound.compute_root_signature,
                tables: bound.compute_tables.clone(),
                indirect,
            });
        }
        let waves = bound.compute.is_some_and(|c| c.form == ComputeForm::Waves);
        if waves && may_be_made {
            self.made.push((index, bound.compute_tables.clone()));
        }
    }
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
        let read = TableRead::of(2, 0xabc0, Some(&bytes), Some(&targets));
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
        let unread = TableRead::of(0, 0x10, None, Some(&targets));
        assert_eq!(unread.to_string(), "0 at 0x10: unread");
        // Unchecked, the same bytes decode the same, and each buffer says
        // it was not checked rather than read as one with no candidate.
        let unchecked = TableRead::of(2, 0xabc0, Some(&bytes), None);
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
        };
        let read = |tables, logged| TablesToRead { tables, logged };
        assert_eq!(
            wanted.by_command(),
            BTreeMap::from([
                (1, read(tables(0x100), true)),
                (2, read(tables(0x200), true)),
                (3, read(tables(0x300), false)),
                (4, read(tables(0x100), true)),
            ])
        );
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
            logged_meshes(&r, &mut first),
            [(1, at(0xa0)), (2, at(0xa0)), (5, at(0xb0))]
        );
        // The buffer's cap, then the run's: nothing more is folded.
        let more = MESH_INDIRECTS_LOGGED_EACH_BUFFER as usize - 2;
        assert_eq!(logged_meshes(&r, &mut first).len(), more + 1);
        let mut buffer = 1 << 32;
        while !first.full() {
            first.take_buffer(buffer);
            buffer += 1 << 32;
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
        });
        let indirect = Command::DispatchIndirect {
            arguments: 0x50,
            offset: 0,
        };
        let mut r = recorded(&[
            waves,
            Command::Dispatch { x: 4, y: 1, z: 1 }, // 1: made
            Command::Dispatch { x: 1, y: 2, z: 1 }, // 2: groups in y
            Command::Dispatch { x: 1, y: 1, z: 2 }, // 3: groups in z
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
        assert_eq!(taken, [1, 4, 5]);
        // After a mark nothing is made, though the log still takes it.
        r.mark(0x29);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let taken: Vec<_> = made(&r).into_iter().map(|(index, _)| index).collect();
        assert_eq!(taken, [1, 4, 5]);
        let logged = logged(r.commands(), &mut FirstDispatches::new());
        assert_eq!(logged.last().map(|d| d.index), Some(8));
    }
}
