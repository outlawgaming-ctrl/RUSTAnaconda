//! Compute root tables read at the execute, as pure logic: evidence of
//! which buffers a refused compute dispatch may write
//! (docs/shader-draw-form.md §12.4 step 7).
//!
//! A root table's handle is a title address, and the table holds the
//! console's 32-byte descriptors there ([`DESCRIPTOR_BYTES`]). The queue
//! reads the first [`DESCRIPTORS_READ`] of each table a logged dispatch
//! binds when its list is executed, as it reads an indirect mesh count,
//! and keeps them on the recording ([`super::Recording::dispatch_tables`])
//! for the dispatch's log line. Each descriptor's first four dwords are
//! read as a buffer descriptor (V#), as a scalar load reads one
//! ([`anaconda_wave::memory::scalar_descriptor`]); anything else is not a
//! buffer. A buffer whose bytes overlap a buffer marked GPU-written, or an
//! indirect mesh arguments buffer seen this run ([`WriteTargets`]), is a
//! candidate for the pass that writes them. The read is unordered with the
//! title's own writes: evidence only, never a dispatch's input.

use super::replay::FirstDispatches;
use super::view::DESCRIPTOR_BYTES;
use super::{u32_at, Bound, Command, WORD_BYTES};
use anaconda_wave::memory::scalar_descriptor;
use std::collections::BTreeMap;
use std::fmt;

/// Descriptors read at the start of each table: as many as the draw
/// tables' log reads (`TABLE_LOGGED_DWORDS` in anaconda-d3d12), enough for
/// the first shaders' loads (run 122).
pub const DESCRIPTORS_READ: usize = 4;

/// The bytes read of each table.
pub const TABLE_READ_BYTES: u64 = (DESCRIPTORS_READ * DESCRIPTOR_BYTES) as u64;

/// Dwords of a buffer descriptor (V#), at the start of a descriptor.
const V_DWORDS: usize = 4;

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

/// What the queue read of one compute root table a logged dispatch binds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableRead {
    /// The root parameter index.
    pub index: u32,
    /// The table's handle: its title address.
    pub handle: u64,
    /// Its first [`DESCRIPTORS_READ`] descriptors, `None` when its bytes
    /// could not be read.
    pub descriptors: Option<Vec<TableDescriptor>>,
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
                    let words =
                        std::array::from_fn::<_, V_DWORDS, _>(|i| u32_at(d, i * WORD_BYTES));
                    match scalar_descriptor(words) {
                        Ok(buffer) => {
                            let bytes = buffer.bound.map_or(u64::from(u32::MAX), u64::from);
                            TableDescriptor::Buffer {
                                base: buffer.base,
                                bytes,
                                overlaps: targets.overlaps(buffer.base, bytes),
                            }
                        }
                        Err(_) => TableDescriptor::NotBuffer,
                    }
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

/// Each dispatch in `commands` that `first` takes for the log, by command
/// index, with the compute root tables bound for it. A list in which no
/// dispatch can be taken is not folded.
pub fn logged_dispatch_tables(
    commands: &[Command],
    first: &mut FirstDispatches,
) -> Vec<(usize, BTreeMap<u32, u64>)> {
    if !any_dispatch_wanted(commands, first) {
        return Vec::new();
    }
    let mut bound = Bound::default();
    let mut taken = Vec::new();
    for (index, &command) in commands.iter().enumerate() {
        let dispatch = matches!(
            command,
            Command::Dispatch { .. } | Command::DispatchIndirect { .. }
        );
        if dispatch && first.take_program(bound.compute_program()) {
            taken.push((index, bound.compute_tables.clone()));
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
        let bytes = [
            v_sharp(0xd659c4000, 0x400),
            image,
            v_sharp(0x2000, 0x40),
            vec![0; DESCRIPTOR_BYTES],
            v_sharp(0x3000, 0x40),
        ]
        .concat();
        let read = TableRead::of(2, 0xabc0, Some(&bytes), &targets);
        let descriptors = read.descriptors.as_ref().unwrap();
        assert_eq!(descriptors.len(), DESCRIPTORS_READ, "the first four only");
        assert_eq!(descriptors[1], TableDescriptor::NotBuffer);
        assert_eq!(
            read.to_string(),
            "2 at 0xabc0: [0xd659c4000+0x400 writes candidate (mesh arguments), not a buffer, \
             0x2000+0x40, 0x0+0x0]"
        );
        let unread = TableRead::of(0, 0x10, None, &targets);
        assert_eq!(unread.to_string(), "0 at 0x10: unread");
    }

    #[test]
    fn logged_dispatches_take_their_tables_under_the_program_cap() {
        let mut first = FirstDispatches::default();
        let mut commands = vec![
            compute(4),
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
        let taken = logged_dispatch_tables(&commands, &mut first);
        let tables = BTreeMap::from([(1, 0xabc0)]);
        let expected: Vec<_> = (2..2 + DISPATCHES_LOGGED_EACH as usize)
            .map(|index| (index, tables.clone()))
            .collect();
        assert_eq!(taken, expected, "the first of program 4 only");
        assert!(
            logged_dispatch_tables(&commands, &mut first).is_empty(),
            "nothing more of a program past its cap"
        );
        // A dispatch under no program has a cap of its own.
        let bare = [Command::DispatchIndirect {
            arguments: 0x10,
            offset: 0,
        }];
        assert_eq!(
            logged_dispatch_tables(&bare, &mut first),
            [(0, BTreeMap::new())]
        );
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
}
