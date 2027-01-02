//! List slot 146's barriers, as pure logic (docs/shader-draw-form.md §9.2,
//! §9.9 step 11, first-draw PR F).
//!
//! The slot reads as the enhanced `Barrier(u32 group count, *const
//! D3D12_BARRIER_GROUP)`. The shape of a group and of a texture barrier
//! record is named here, once: the api side checks a call with
//! [`BarrierGroup::of`] and [`TextureBarrier::of_record`], and replay
//! decodes the copied records with the same function, so the check is not
//! written twice. `anaconda-d3d12` asserts every offset and value below
//! against the Windows SDK's at build time.
//!
//! Run 88 read the record shape at the call site, and the logged records
//! (run 86 and run 88) match it. Two twin flush functions make the call
//! with the group count and the group array and never test the result; the
//! caller skips a count of 0. Every logged call passes one group. Texture
//! groups hold 1 or 2 records 0x40 apart, each with flags 0 and every
//! subresource. One buffer group of 8 records 0x28 apart was logged, and
//! no global group: the title writes none. Layout 0x1f appears only on the
//! frame target, with sync NONE and access NO_ACCESS on its side, and reads
//! as a present-like layout (an inference). Six of the resources are marked
//! as host-made and three are unproven. Layout 0x1f stays refused and
//! counted until a later PR; a buffer group is served as nothing
//! ([`BUFFER_GROUP`]). The flush clears the count
//! but not the array, so only the counted groups are read.
//!
//! Run 96 logged texture records on part of a resource's subresources,
//! most on one. A record's range is kept as read, and the api writes the
//! texture's counts of mips, slices and planes beside it
//! ([`PartCounts`]), so replay knows which subresources it names
//! ([`Parts::of_range`], §12.4 step 125).
//!
//! List slot 26's older barrier record is named here too, in the one form
//! the call sites read pass ([`unordered_on_all`], §12.4 step 71).

use super::{u32_at, u64_at};
use anaconda_texture::Description;

/// The bytes of one `D3D12_BARRIER_GROUP`: a u32 type, a u32 barrier count,
/// then the pointer to its records.
pub const GROUP_BYTES: usize = 16;

/// Where a group holds its type.
pub const GROUP_KIND_AT: usize = 0;

/// Where a group holds its barrier count.
pub const GROUP_COUNT_AT: usize = 4;

/// Where a group holds the pointer to its records.
pub const GROUP_RECORDS_AT: usize = 8;

/// The bytes of one `D3D12_TEXTURE_BARRIER`: 0x3c of fields, padded to the
/// pointer's alignment. Run 86's records lie 64 bytes apart.
pub const TEXTURE_BARRIER_BYTES: usize = 64;

/// `D3D12_BARRIER_TYPE_TEXTURE`, the only group type served. Type 0
/// (global) and type 2 (buffer) are refused until a run shows them served:
/// run 86 logged no global group and one buffer group, and run 88 found
/// that the title writes no global group.
pub const TEXTURE_GROUP: u32 = 1;

/// `D3D12_BARRIER_TYPE_BUFFER`. Run 143 logged one at frame 300 (eight
/// records): its call went unserved and put every resource out of step
/// for the rest of the run. A buffer has no layout, and the host keeps no
/// state for title buffers (a draw reads them from title memory), so a
/// buffer group is checked and applied as nothing
/// (`Hatch::BufferBarrierSkipped`).
pub const BUFFER_GROUP: u32 = 2;

/// The bytes of one `D3D12_BUFFER_BARRIER`: sync, access, the resource
/// pointer, offset and size. Run 86's records lie 0x28 apart.
pub const BUFFER_BARRIER_BYTES: usize = 0x28;

/// Where a buffer record holds its resource pointer.
pub const BUFFER_RESOURCE_AT: usize = 0x10;

/// The most buffer barriers one served group holds. It bounds the copy;
/// run 86 and run 143 logged eight, run 182 up to 85.
pub const BUFFER_BARRIERS_MAX: u32 = 128;

/// The resource a buffer barrier record names, when the
/// [`BUFFER_BARRIER_BYTES`] of `bytes` hold one that is not null.
pub fn buffer_resource(bytes: &[u8]) -> Option<u64> {
    (bytes.len() == BUFFER_BARRIER_BYTES)
        .then(|| u64_at(bytes, BUFFER_RESOURCE_AT))
        .filter(|&r| r != 0)
}

/// `D3D12_BARRIER_ACCESS_UNORDERED_ACCESS`, the PC's bit, as every layout
/// here is the PC's. A buffer record that gives this access before or
/// after shows that the title's GPU may write the buffer
/// (docs/shader-draw-form.md §12.4 step 6).
pub const ACCESS_UNORDERED_ACCESS: u32 = 0x10;

/// Whether the buffer barrier record `bytes` gives its buffer unordered
/// access before or after: the title's GPU may write it. A buffer record
/// holds its access at [`ACCESS_AT`], as a texture record does.
pub fn buffer_gpu_written(bytes: &[u8]) -> bool {
    let access = |at| u32_at(bytes, at) & ACCESS_UNORDERED_ACCESS != 0;
    bytes.len() == BUFFER_BARRIER_BYTES && (access(ACCESS_AT) || access(ACCESS_AT + FIELD_BYTES))
}

/// The bytes of one `D3D12_RESOURCE_BARRIER`: a u32 type, u32 flags, then
/// a 24-byte union whose first 8 bytes, for the unordered access type,
/// are the resource pointer.
pub const RESOURCE_BARRIER_BYTES: usize = 32;

/// Where a resource barrier holds its type.
pub const RESOURCE_BARRIER_KIND_AT: usize = 0;

/// `D3D12_RESOURCE_BARRIER_TYPE_UAV`.
pub const RESOURCE_BARRIER_UAV: u32 = 2;

/// Whether `bytes` are one `D3D12_RESOURCE_BARRIER` that orders unordered
/// access to every resource: the unordered access type, then zeros (no
/// flag, a null resource). Each slot 26 call site read builds this record
/// and no other (§12.4 step 71).
pub fn unordered_on_all(bytes: &[u8]) -> bool {
    bytes.len() == RESOURCE_BARRIER_BYTES
        && u32_at(bytes, RESOURCE_BARRIER_KIND_AT) == RESOURCE_BARRIER_UAV
        && bytes[FIELD_BYTES..].iter().all(|&b| b == 0)
}

/// What a recording keeps of one buffer barrier record: its buffer's title
/// address and its access before and after. Evidence of which buffers the
/// title's GPU opens for writes between its dispatches
/// (docs/shader-draw-form.md §12.4 step 7); replay applies nothing of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferEntry {
    /// The buffer's address in title memory.
    pub address: u64,
    /// The record's access bits before and after, the PC's.
    pub access: [u32; 2],
}

/// The bytes of one [`BufferEntry`] in a recording's arena.
pub const BUFFER_ENTRY_BYTES: usize = 16;

impl BufferEntry {
    /// The entry for the buffer barrier record `record` on the buffer at
    /// `address`, when `record` is one record's bytes.
    pub fn of_record(address: u64, record: &[u8]) -> Option<BufferEntry> {
        (record.len() == BUFFER_BARRIER_BYTES).then(|| BufferEntry {
            address,
            access: [
                u32_at(record, ACCESS_AT),
                u32_at(record, ACCESS_AT + FIELD_BYTES),
            ],
        })
    }

    /// Its bytes in the arena: the address, then the two accesses.
    pub fn to_bytes(self) -> [u8; BUFFER_ENTRY_BYTES] {
        let mut bytes = [0; BUFFER_ENTRY_BYTES];
        bytes[..8].copy_from_slice(&self.address.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.access[0].to_le_bytes());
        bytes[12..].copy_from_slice(&self.access[1].to_le_bytes());
        bytes
    }

    /// The entry `bytes` hold, when they are one entry's.
    pub fn of_bytes(bytes: &[u8]) -> Option<BufferEntry> {
        (bytes.len() == BUFFER_ENTRY_BYTES).then(|| BufferEntry {
            address: u64_at(bytes, 0),
            access: [u32_at(bytes, 8), u32_at(bytes, 12)],
        })
    }
}

/// The most groups one served call passes. Run 86 and run 88 logged one
/// a call; run 157 logged calls of two (a buffer group, then a texture
/// group), unserved then, which put every resource out of step. Run 182
/// logged calls of up to ten, texture and buffer groups in turn, and run
/// 183 (with that cap at 16) calls of up to 54 from frame 945.
pub const GROUPS_MAX: u32 = 64;

/// The most texture barriers one served group holds. It bounds the copy;
/// each record is checked on its own, so the cap adds no new form. Run 86
/// logged one or two; run 153 logged up to 31 at frames 780-781, run 182
/// up to 86 from frame 537, and run 183 (with that cap at 128) a group of
/// 1024 records, one a subresource, from frame 945.
pub const TEXTURE_BARRIERS_MAX: u32 = 2048;

/// Where a record holds its sync before and after, one u32 each.
pub const SYNC_AT: usize = 0;

/// Where a record holds its access before and after, one u32 each.
pub const ACCESS_AT: usize = 8;

/// Where a record holds its layout before and after, one u32 each.
pub const LAYOUT_AT: usize = 0x10;

/// Where a record holds its resource pointer.
pub const RESOURCE_AT: usize = 0x18;

/// Where a record holds its subresource range: six u32.
pub const SUBRESOURCES_AT: usize = 0x20;

/// Where a record holds its flags.
pub const FLAGS_AT: usize = 0x38;

/// Where a copied record holds its texture's [`PartCounts`]: the record's
/// padding, which Direct3D reads nothing of.
const COUNTS_AT: usize = 0x3c;

/// The bytes of one u32 field.
const FIELD_BYTES: usize = 4;

/// `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`: the index that names every
/// subresource.
pub const EVERY_SUBRESOURCE: u32 = u32::MAX;

/// A subresource range that names every subresource, as the title's fixed
/// record has it.
pub const ALL_SUBRESOURCES: [u32; 6] = [EVERY_SUBRESOURCE, 0, 0, 0, 0, 0];

/// `D3D12_TEXTURE_BARRIER_FLAG_DISCARD`: the resource's contents need
/// not be kept. Run 153 logged it on records from
/// [`LAYOUT_UNDEFINED`], a placed texture's first use.
pub const FLAG_DISCARD: u32 = 1;

/// `D3D12_BARRIER_LAYOUT_UNDEFINED`: the contents are not kept, so the
/// host may leave whatever state it holds the resource in.
pub const LAYOUT_UNDEFINED: u32 = u32::MAX;
/// `D3D12_BARRIER_LAYOUT_RENDER_TARGET`.
pub const LAYOUT_RENDER_TARGET: u32 = 2;
/// `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS`.
pub const LAYOUT_UNORDERED_ACCESS: u32 = 3;
/// `D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE`.
pub const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
/// `D3D12_BARRIER_LAYOUT_SHADER_RESOURCE`.
pub const LAYOUT_SHADER_RESOURCE: u32 = 6;
/// `D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ`.
pub const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
/// `D3D12_BARRIER_LAYOUT_COPY_SOURCE`.
pub const LAYOUT_COPY_SOURCE: u32 = 7;
/// `D3D12_BARRIER_LAYOUT_COPY_DEST`.
pub const LAYOUT_COPY_DEST: u32 = 8;
/// `D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ`.
pub const LAYOUT_DIRECT_QUEUE_GENERIC_READ: u32 = 0x13;

/// `D3D12_RESOURCE_STATE_RENDER_TARGET`.
pub const STATE_RENDER_TARGET: u32 = 0x4;
/// `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
pub const STATE_UNORDERED_ACCESS: u32 = 0x8;
/// `D3D12_RESOURCE_STATE_DEPTH_WRITE`.
pub const STATE_DEPTH_WRITE: u32 = 0x10;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state the texture
/// of an image a vertex, mesh or compute program reads must be in.
pub const STATE_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
/// `D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE`: the state the texture of
/// an image a pixel program reads must be in.
pub const STATE_PIXEL_SHADER_RESOURCE: u32 = 0x80;
/// `D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE`.
pub const STATE_ALL_SHADER_RESOURCE: u32 = 0xc0;
/// `D3D12_RESOURCE_STATE_DEPTH_READ`.
pub const STATE_DEPTH_READ: u32 = 0x20;
/// `D3D12_RESOURCE_STATE_COPY_DEST`.
pub const STATE_COPY_DEST: u32 = 0x400;
/// `D3D12_RESOURCE_STATE_COPY_SOURCE`.
pub const STATE_COPY_SOURCE: u32 = 0x800;
/// The states of [`LAYOUT_DIRECT_QUEUE_GENERIC_READ`]: every read of a
/// texture the host makes. Only a depth texture may be in the depth read
/// one, so whoever knows the texture leaves it out for the others.
pub const STATE_TEXTURE_READ: u32 =
    STATE_ALL_SHADER_RESOURCE | STATE_COPY_SOURCE | STATE_DEPTH_READ;

/// One barrier group as the title passes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierGroup {
    /// The group's type (`D3D12_BARRIER_TYPE`).
    pub kind: u32,
    /// How many records it holds.
    pub count: u32,
    /// The title's pointer to its records.
    pub records: u64,
}

impl BarrierGroup {
    /// The group the [`GROUP_BYTES`] of `bytes` hold.
    pub fn of(bytes: &[u8]) -> Option<BarrierGroup> {
        (bytes.len() == GROUP_BYTES).then(|| BarrierGroup {
            kind: u32_at(bytes, GROUP_KIND_AT),
            count: u32_at(bytes, GROUP_COUNT_AT),
            records: u64_at(bytes, GROUP_RECORDS_AT),
        })
    }
}

/// How many mips, slices and planes a texture has: none of them 0, and each
/// small enough for the record's padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartCounts {
    mips: u8,
    planes: u8,
    slices: u16,
}

impl PartCounts {
    /// Those of the texture `desc` describes, or `None` for more mips than
    /// any texture of Direct3D's has.
    pub fn of(desc: &Description) -> Option<PartCounts> {
        PartCounts::new([desc.mip_count(), desc.slice_count(), desc.plane_count()])
    }

    /// The `mips`, `slices` and `planes`, unless one of them is 0 or too
    /// many.
    pub(super) fn new([mips, slices, planes]: [u32; 3]) -> Option<PartCounts> {
        (![mips, slices, planes].contains(&0)).then_some(())?;
        Some(PartCounts {
            mips: mips.try_into().ok()?,
            planes: planes.try_into().ok()?,
            slices: slices.try_into().ok()?,
        })
    }

    /// The mips, slices and planes.
    fn counts(&self) -> [u32; 3] {
        [self.mips.into(), self.slices.into(), self.planes.into()]
    }

    /// Direct3D's number of the subresource of `mip` and `slice` in `plane`.
    pub fn number(&self, [mip, slice, plane]: [u32; 3]) -> u32 {
        let [mips, slices, _] = self.counts();
        mip + slice * mips + plane * mips * slices
    }
}

impl std::fmt::Display for PartCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [mips, slices, planes] = self.counts();
        write!(f, "{mips} mips, {slices} slices, {planes} planes")
    }
}

/// Some subresources of a texture, one at least: those of a run of its
/// mips, in a run of its slices, in a run of its planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parts {
    counts: PartCounts,
    /// The first mip, slice and plane.
    first: [u32; 3],
    /// How many of each.
    count: [u32; 3],
}

impl Parts {
    /// Every subresource of a texture of `counts`.
    pub fn all(counts: PartCounts) -> Parts {
        Parts {
            counts,
            first: [0; 3],
            count: counts.counts(),
        }
    }

    /// The `count` mips, slices and planes from `first` on of a texture of
    /// `counts`, or `None` when that is none, or past its end.
    pub fn of(counts: PartCounts, first: [u32; 3], count: [u32; 3]) -> Option<Parts> {
        let ends = first.into_iter().zip(count).zip(counts.counts());
        let inside = ends.into_iter().all(|((first, count), most)| {
            count != 0 && first.checked_add(count).is_some_and(|end| end <= most)
        });
        inside.then_some(Parts {
            counts,
            first,
            count,
        })
    }

    /// What a record's `range`, a `D3D12_BARRIER_SUBRESOURCE_RANGE`, names of
    /// a texture of `counts`. Of no mips its first word is a subresource's
    /// number, or [`EVERY_SUBRESOURCE`], and the other four words mean
    /// nothing. `None` for a range with no slice or plane, or one past the
    /// texture's end.
    pub fn of_range(counts: PartCounts, range: [u32; 6]) -> Option<Parts> {
        match range {
            [EVERY_SUBRESOURCE, 0, ..] => Some(Parts::all(counts)),
            [number, 0, ..] => {
                let [mips, slices, _] = counts.counts();
                let (mip, slice) = (number % mips, number / mips % slices);
                Parts::of(counts, [mip, slice, number / (mips * slices)], [1; 3])
            }
            [mip, mips, slice, slices, plane, planes] => {
                Parts::of(counts, [mip, slice, plane], [mips, slices, planes])
            }
        }
    }

    /// The texture's counts.
    pub fn counts(&self) -> PartCounts {
        self.counts
    }

    /// Whether they are every subresource of the texture.
    pub fn whole(&self) -> bool {
        self.count == self.counts.counts()
    }

    /// Their numbers, lowest first.
    pub fn numbers(self) -> impl Iterator<Item = u32> {
        let run = move |n: usize| self.first[n]..self.first[n] + self.count[n];
        let at = move |mip, slice, plane| self.counts.number([mip, slice, plane]);
        run(2).flat_map(move |plane| {
            run(1).flat_map(move |slice| run(0).map(move |mip| at(mip, slice, plane)))
        })
    }
}

/// The host's barriers that move each of `parts` from the first state of
/// its one of `moves` to the second, as they number them: the subresource a
/// transition is of, or [`EVERY_SUBRESOURCE`], and its two states. One that
/// does not move needs none, but one that stays in unordered access, where
/// the stores before must be seen after: that barrier, of two equal states,
/// names the resource and no subresource. A transition of all of them is
/// Direct3D's only while they are all in its one state.
pub fn transitions(parts: Parts, moves: &[[u32; 2]]) -> Vec<(u32, [u32; 2])> {
    const STORED: [u32; 2] = [STATE_UNORDERED_ACCESS; 2];
    let agree = parts.whole() && moves.windows(2).all(|pair| pair[0] == pair[1]);
    let numbered = (agree.then_some(EVERY_SUBRESOURCE).into_iter())
        .chain(parts.numbers().filter(|_| !agree))
        .zip(moves.iter().copied());
    let mut barriers: Vec<_> = numbered
        .filter(|(_, [before, after])| before != after)
        .collect();
    if moves.contains(&STORED) {
        barriers.push((EVERY_SUBRESOURCE, STORED));
    }
    barriers
}

/// One texture barrier record, with the fields replay uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureBarrier {
    /// The title's `pResource`: a host resource object's address.
    pub resource: u64,
    /// The sync before and after.
    pub sync: [u32; 2],
    /// The access before and after.
    pub access: [u32; 2],
    /// The layout before and after.
    pub layout: [u32; 2],
    /// The subresource range, six u32 as the record holds them: what it
    /// names [`Parts::of_range`] says.
    pub range: [u32; 6],
    /// The texture's counts, which the api writes into a record it copies:
    /// the title's own padding holds none.
    pub counts: Option<PartCounts>,
}

impl TextureBarrier {
    /// The record the [`TEXTURE_BARRIER_BYTES`] of `bytes` hold, when its
    /// flags are 0 or [`FLAG_DISCARD`] and its resource is not null. The
    /// range is kept as read, and what the padding holds as counts: the
    /// title's own record has none, or any, that mean nothing.
    pub fn of_record(bytes: &[u8]) -> Option<TextureBarrier> {
        if bytes.len() != TEXTURE_BARRIER_BYTES || u32_at(bytes, FLAGS_AT) & !FLAG_DISCARD != 0 {
            return None;
        }
        let range: [u32; 6] =
            std::array::from_fn(|i| u32_at(bytes, SUBRESOURCES_AT + i * FIELD_BYTES));
        let resource = u64_at(bytes, RESOURCE_AT);
        if resource == 0 {
            return None;
        }
        let pair = |at: usize| [u32_at(bytes, at), u32_at(bytes, at + FIELD_BYTES)];
        let [mips, planes, slices @ ..] = u32_at(bytes, COUNTS_AT).to_le_bytes();
        let slices = u16::from_le_bytes(slices);
        Some(TextureBarrier {
            resource,
            sync: pair(SYNC_AT),
            access: pair(ACCESS_AT),
            layout: pair(LAYOUT_AT),
            range,
            counts: PartCounts::new([mips.into(), slices.into(), planes.into()]),
        })
    }

    /// This record's bytes in the PC layout, with flags 0 and its counts in
    /// the padding: what [`TextureBarrier::of_record`] reads back.
    pub fn to_record(&self) -> [u8; TEXTURE_BARRIER_BYTES] {
        let mut r = [0; TEXTURE_BARRIER_BYTES];
        let mut put = |at: usize, words: &[u32]| {
            for (i, word) in words.iter().enumerate() {
                let at = at + i * FIELD_BYTES;
                r[at..at + FIELD_BYTES].copy_from_slice(&word.to_le_bytes());
            }
        };
        put(SYNC_AT, &self.sync);
        put(ACCESS_AT, &self.access);
        put(LAYOUT_AT, &self.layout);
        put(SUBRESOURCES_AT, &self.range);
        r[RESOURCE_AT..RESOURCE_AT + 8].copy_from_slice(&self.resource.to_le_bytes());
        if let Some(PartCounts {
            mips,
            planes,
            slices,
        }) = self.counts
        {
            let [low, high] = slices.to_le_bytes();
            r[COUNTS_AT..].copy_from_slice(&[mips, planes, low, high]);
        }
        r
    }
}

/// What a texture barrier becomes on the host, which uses legacy barriers.
/// Its sync and access are not translated: a legacy barrier waits for all
/// prior work on the resource, more than any sync the title asks for, so
/// nothing is approximated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostBarrier {
    /// A transition from one `D3D12_RESOURCE_STATES` value to another.
    Transition { before: u32, after: u32 },
    /// An unordered access barrier: unordered access before and after.
    Unordered,
    /// From whatever state the host holds each subresource in to `after`: a
    /// record from [`LAYOUT_UNDEFINED`], or one on subresources the host
    /// holds out of step with the title's barriers
    /// (docs/shader-draw-form.md §12.4 steps 57 and 125).
    Discard { after: u32 },
}

impl HostBarrier {
    /// The `D3D12_RESOURCE_STATES` value the barrier leaves its subresources
    /// in.
    pub fn after(self) -> u32 {
        match self {
            HostBarrier::Transition { after, .. } | HostBarrier::Discard { after } => after,
            HostBarrier::Unordered => STATE_UNORDERED_ACCESS,
        }
    }
}

/// The legacy `D3D12_RESOURCE_STATES` value the named layout `layout`
/// maps to, or `None` for one with no host state (see [`host_barrier`]).
pub fn layout_state(layout: u32) -> Option<u32> {
    match layout {
        LAYOUT_RENDER_TARGET => Some(STATE_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS => Some(STATE_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => Some(STATE_DEPTH_WRITE),
        LAYOUT_SHADER_RESOURCE => Some(STATE_ALL_SHADER_RESOURCE),
        LAYOUT_DEPTH_STENCIL_READ => Some(STATE_DEPTH_READ),
        LAYOUT_COPY_SOURCE => Some(STATE_COPY_SOURCE),
        LAYOUT_COPY_DEST => Some(STATE_COPY_DEST),
        LAYOUT_DIRECT_QUEUE_GENERIC_READ => Some(STATE_TEXTURE_READ),
        _ => None,
    }
}

/// The host barrier for `barrier`, or `None` when its layouts have no host
/// state: common, to undefined (replay asks the host nothing for one), a
/// layout the PC does not number (run 86 logs 0x1f) and any other not named
/// above. An unchanged layout is a barrier only for unordered access.
pub fn host_barrier(barrier: &TextureBarrier) -> Option<HostBarrier> {
    match barrier.layout {
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS] => Some(HostBarrier::Unordered),
        [before, after] if before == after => None,
        [LAYOUT_UNDEFINED, after] => Some(HostBarrier::Discard {
            after: layout_state(after)?,
        }),
        [before, after] => Some(HostBarrier::Transition {
            before: layout_state(before)?,
            after: layout_state(after)?,
        }),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn a_buffer_entry_keeps_the_address_and_both_accesses() {
        let mut record = [0u8; BUFFER_BARRIER_BYTES];
        record[ACCESS_AT..ACCESS_AT + 4].copy_from_slice(&0x8u32.to_le_bytes());
        record[ACCESS_AT + 4..ACCESS_AT + 8].copy_from_slice(&0x10u32.to_le_bytes());
        let entry = BufferEntry::of_record(0xd659c4000, &record).unwrap();
        assert_eq!(entry.access, [0x8, 0x10]);
        assert_eq!(BufferEntry::of_bytes(&entry.to_bytes()), Some(entry));
        assert_eq!(BufferEntry::of_record(0, &record[1..]), None);
        assert_eq!(BufferEntry::of_bytes(&[0; BUFFER_ENTRY_BYTES - 1]), None);
    }

    /// A record's bytes on `resource` from `layout[0]` to `layout[1]`,
    /// with synthetic sync and access.
    pub fn record(resource: u64, layout: [u32; 2]) -> Vec<u8> {
        TextureBarrier {
            resource,
            sync: [0x1000, 0x40],
            access: [0x80, 0x8],
            layout,
            range: ALL_SUBRESOURCES,
            counts: PartCounts::new([1; 3]),
        }
        .to_record()
        .to_vec()
    }

    /// A buffer record on `resource` with `access` before and after.
    fn buffer_record(resource: u64, access: [u32; 2]) -> Vec<u8> {
        let mut record = vec![0; BUFFER_BARRIER_BYTES];
        record[ACCESS_AT..ACCESS_AT + 4].copy_from_slice(&access[0].to_le_bytes());
        record[ACCESS_AT + 4..ACCESS_AT + 8].copy_from_slice(&access[1].to_le_bytes());
        record[BUFFER_RESOURCE_AT..BUFFER_RESOURCE_AT + 8].copy_from_slice(&resource.to_le_bytes());
        record
    }

    #[test]
    fn only_the_null_unordered_access_record_orders_every_resource() {
        let with = |at: usize, value: u8| {
            let mut record = vec![0; RESOURCE_BARRIER_BYTES];
            record[0] = RESOURCE_BARRIER_UAV as u8;
            record[at] = value;
            record
        };
        let good = with(0, RESOURCE_BARRIER_UAV as u8);
        assert!(unordered_on_all(&good));
        for (at, value, why) in [
            (0, 0, "a transition"),
            (0, 1, "an aliasing barrier"),
            (4, 1, "a split barrier's flag"),
            (8, 1, "one resource"),
            (RESOURCE_BARRIER_BYTES - 1, 1, "its last byte set"),
        ] {
            assert!(!unordered_on_all(&with(at, value)), "{why}");
        }
        assert!(!unordered_on_all(&good[1..]), "short");
        assert!(!unordered_on_all(&[]), "empty");
        assert!(!unordered_on_all(&[&good[..], &[0]].concat()), "long");
    }

    #[test]
    fn unordered_access_before_or_after_marks_a_buffer_gpu_written() {
        let uav = ACCESS_UNORDERED_ACCESS;
        // Another access bit beside it, as a real record may hold.
        assert!(buffer_gpu_written(&buffer_record(1, [uav | 0x8, 0x8])));
        assert!(buffer_gpu_written(&buffer_record(1, [0x8, uav])));
        assert!(!buffer_gpu_written(&buffer_record(1, [0x8, 0x1])));
        let mut long = buffer_record(1, [uav, uav]);
        long.push(0);
        assert!(!buffer_gpu_written(&long), "not one record");
        assert!(!buffer_gpu_written(&long[..ACCESS_AT + 8]), "short");
    }

    #[test]
    fn a_discard_from_undefined_is_taken() {
        // Run 153's first unserved record: undefined to render target, with
        // the discard flag.
        let mut bytes = record(0x5000, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        bytes[FLAGS_AT] = FLAG_DISCARD as u8;
        let barrier = TextureBarrier::of_record(&bytes).unwrap();
        assert_eq!(
            host_barrier(&barrier),
            Some(HostBarrier::Discard {
                after: STATE_RENDER_TARGET
            })
        );
        // Any other flag is refused.
        bytes[FLAGS_AT] = 2;
        assert_eq!(TextureBarrier::of_record(&bytes), None);
        // Copy and depth-read layouts map; an undefined after does not, as
        // replay asks the host nothing for one.
        let to = |layout| TextureBarrier::of_record(&record(1, layout)).unwrap();
        assert_eq!(
            host_barrier(&to([LAYOUT_COPY_SOURCE, LAYOUT_COPY_DEST])),
            Some(HostBarrier::Transition {
                before: STATE_COPY_SOURCE,
                after: STATE_COPY_DEST
            })
        );
        assert_eq!(
            host_barrier(&to([LAYOUT_DEPTH_STENCIL_READ, LAYOUT_SHADER_RESOURCE]))
                .map(|b| b.after()),
            Some(STATE_ALL_SHADER_RESOURCE)
        );
        assert_eq!(
            host_barrier(&to([LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED])),
            None
        );
    }

    #[test]
    fn a_record_round_trips() {
        let bytes = record(0x5000, [6, 2]);
        assert_eq!(
            TextureBarrier::of_record(&bytes),
            Some(TextureBarrier {
                resource: 0x5000,
                sync: [0x1000, 0x40],
                access: [0x80, 0x8],
                layout: [6, 2],
                range: ALL_SUBRESOURCES,
                counts: PartCounts::new([1; 3]),
            })
        );
        // Part of the resource: one subresource, by index or by range.
        for range in [[5, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 1]] {
            let part = TextureBarrier {
                range,
                ..TextureBarrier::of_record(&bytes).unwrap()
            };
            let back = TextureBarrier::of_record(&part.to_record()).unwrap();
            assert_eq!(back, part);
        }
    }

    #[test]
    fn a_record_is_taken_with_no_counts_and_gives_back_those_written_to_it() {
        let mut bytes = record(0x5000, [6, 2]);
        bytes[COUNTS_AT..].fill(0);
        let title = TextureBarrier::of_record(&bytes).unwrap();
        assert_eq!(title.counts, None, "the title's padding");
        let most = [u32::from(u8::MAX), u32::from(u16::MAX), 2];
        for counts in [[12, 6, 2], [1; 3], most] {
            let counts = PartCounts::new(counts);
            assert!(counts.is_some());
            let written = TextureBarrier { counts, ..title };
            assert_eq!(
                TextureBarrier::of_record(&written.to_record()),
                Some(written)
            );
        }
        for none in [
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [0x100, 1, 1],
            [1, 0x1_0000, 1],
        ] {
            assert_eq!(PartCounts::new(none), None, "{none:?}");
        }
    }

    #[test]
    fn a_texture_s_counts_are_its_descriptions() {
        let desc = |dimension: u8, mips: u8, format: u8| {
            let mut bytes = [0; anaconda_texture::DESCRIPTION_BYTES];
            bytes[0] = dimension;
            // 16 texels across, 6 slices or as deep.
            bytes[16] = 16;
            bytes[28] = 6;
            bytes[30] = mips;
            bytes[32] = format;
            PartCounts::of(&Description::from_bytes(&bytes)).unwrap()
        };
        assert_eq!(desc(3, 2, 28).counts(), [2, 6, 1]);
        assert_eq!(desc(3, 0, 28).counts(), [5, 6, 1], "the full chain");
        assert_eq!(desc(3, 1, 0x13).counts(), [1, 6, 2], "depth and stencil");
        assert_eq!(desc(4, 2, 28).counts(), [2, 1, 1], "a 3D texture");
        assert_eq!(desc(3, 2, 0x13).to_string(), "2 mips, 6 slices, 2 planes");
    }

    /// The numbers of the subresources `range` names of a texture of
    /// `counts` mips, slices and planes.
    fn named(counts: [u32; 3], range: [u32; 6]) -> Option<Vec<u32>> {
        let parts = Parts::of_range(PartCounts::new(counts).unwrap(), range)?;
        Some(parts.numbers().collect())
    }

    #[test]
    fn a_mip_count_of_zero_makes_the_first_word_a_subresource_s_number() {
        let counts = [3, 4, 2];
        for (number, [mip, slice, plane]) in [
            (0, [0, 0, 0]),
            (2, [2, 0, 0]),
            (3, [0, 1, 0]),
            (11, [2, 3, 0]),
            (12, [0, 0, 1]),
            (23, [2, 3, 1]),
        ] {
            let by_place = [mip, 1, slice, 1, plane, 1];
            assert_eq!(named(counts, by_place), Some(vec![number]));
            // The other four words mean nothing then.
            for rest in [[0; 4], [9, 0, 9, 9], [0, 1, 0, 1]] {
                let [a, b, c, d] = rest;
                let by_number = [number, 0, a, b, c, d];
                assert_eq!(named(counts, by_number), Some(vec![number]), "{rest:?}");
            }
        }
    }

    #[test]
    fn the_all_index_names_every_part_whatever_follows_it() {
        for rest in [[0; 4], [0, 1, 0, 1], [7, 0, 7, 0]] {
            let [a, b, c, d] = rest;
            let range = [EVERY_SUBRESOURCE, 0, a, b, c, d];
            assert_eq!(named([2, 3, 2], range), Some((0..12).collect()), "{rest:?}");
        }
    }

    #[test]
    fn a_range_names_the_box_of_its_mips_slices_and_planes() {
        for (counts, range, numbers) in [
            ([12, 1, 1], [3, 2, 0, 1, 0, 1], vec![3, 4]),
            ([1, 6, 1], [0, 1, 2, 3, 0, 1], vec![2, 3, 4]),
            // mip + slice x 9, as Direct3D's text has it.
            ([9, 64, 1], [7, 2, 62, 2, 0, 1], vec![565, 566, 574, 575]),
            ([1, 1, 2], [0, 1, 0, 1, 1, 1], vec![1]),
            // mip + slice x 2 + plane x 2 x 3.
            ([2, 3, 2], [1, 1, 1, 2, 0, 2], vec![3, 5, 9, 11]),
        ] {
            assert_eq!(named(counts, range), Some(numbers), "{range:?}");
        }
    }

    #[test]
    fn a_range_past_the_texture_or_of_no_part_is_none() {
        let counts = [3, 4, 2];
        assert!(named(counts, [0, 3, 0, 4, 0, 2]).is_some());
        for range in [
            [1, 3, 0, 4, 0, 2],
            [0, 3, 1, 4, 0, 2],
            [0, 3, 0, 4, 1, 2],
            [0, 3, 0, 0, 0, 2],
            [0, 3, 0, 4, 0, 0],
            // Sums past a u32.
            [2, u32::MAX, 0, 4, 0, 2],
            [0, 3, u32::MAX, 2, 0, 2],
            // One subresource past the last.
            [24, 0, 0, 0, 0, 0],
            [u32::MAX - 1, 0, 0, 0, 0, 0],
        ] {
            assert_eq!(named(counts, range), None, "{range:?}");
        }
    }

    #[test]
    fn a_range_that_covers_every_part_is_whole() {
        let whole = |counts, range| {
            let parts = Parts::of_range(PartCounts::new(counts).unwrap(), range);
            parts.unwrap().whole()
        };
        assert!(whole([3, 4, 2], [0, 3, 0, 4, 0, 2]));
        for part in [
            [0, 2, 0, 4, 0, 2],
            [0, 3, 1, 3, 0, 2],
            [0, 3, 0, 4, 0, 1],
            [5, 0, 0, 0, 0, 0],
        ] {
            assert!(!whole([3, 4, 2], part), "{part:?}");
        }
        assert!(whole([1; 3], [0, 0, 0, 0, 0, 0]), "its one");
    }

    #[test]
    fn parts_that_agree_move_by_one_barrier_and_others_by_one_each() {
        let counts = PartCounts::new([3, 1, 1]).unwrap();
        let all = Parts::all(counts);
        let pair = Parts::of(counts, [1, 0, 0], [2, 1, 1]).unwrap();
        let (to_read, to_draw) = ([0x8, 0xc0], [0x8, 0x4]);
        let (still, stored) = ([0xc0; 2], [STATE_UNORDERED_ACCESS; 2]);
        let of_all = |states| vec![(EVERY_SUBRESOURCE, states)];
        for (parts, moves, barriers) in [
            (all, vec![to_read; 3], of_all(to_read)),
            (pair, vec![to_read; 2], vec![(1, to_read), (2, to_read)]),
            (
                all,
                vec![to_read, to_read, to_draw],
                vec![(0, to_read), (1, to_read), (2, to_draw)],
            ),
            (
                all,
                vec![to_read, still, to_read],
                vec![(0, to_read), (2, to_read)],
            ),
            (all, vec![still; 3], vec![]),
            // What stays in unordered access is waited for, once, beside
            // what moves there.
            (all, vec![stored; 3], of_all(stored)),
            (
                all,
                vec![stored, [0xc0, 0x8], stored],
                vec![(1, [0xc0, 0x8]), (EVERY_SUBRESOURCE, stored)],
            ),
        ] {
            assert_eq!(transitions(parts, &moves), barriers, "{moves:x?}");
        }
    }

    #[test]
    fn a_record_outside_the_logged_form_is_refused() {
        let good = record(0x5000, [6, 2]);
        let with = |at: usize, value: u32| {
            let mut r = good.clone();
            r[at..at + FIELD_BYTES].copy_from_slice(&value.to_le_bytes());
            r
        };
        assert_eq!(TextureBarrier::of_record(&with(FLAGS_AT, 2)), None, "flags");
        assert_eq!(TextureBarrier::of_record(&record(0, [6, 2])), None, "null");
        assert_eq!(TextureBarrier::of_record(&good[..63]), None, "short");
        let long = [good.clone(), vec![0]].concat();
        assert_eq!(TextureBarrier::of_record(&long), None, "long");
        // The padding after the flags is not checked.
        let mut padded = good.clone();
        padded[TEXTURE_BARRIER_BYTES - 1] = 0xff;
        assert!(TextureBarrier::of_record(&padded).is_some());
    }

    #[test]
    fn a_group_round_trips() {
        let mut bytes = 1u32.to_le_bytes().to_vec();
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(0x6000u64.to_le_bytes());
        assert_eq!(
            BarrierGroup::of(&bytes),
            Some(BarrierGroup {
                kind: 1,
                count: 2,
                records: 0x6000,
            })
        );
        assert_eq!(BarrierGroup::of(&bytes[..15]), None);
    }

    fn mapped(layout: [u32; 2]) -> Option<HostBarrier> {
        host_barrier(&TextureBarrier::of_record(&record(0x5000, layout)).unwrap())
    }

    #[test]
    fn each_named_layout_maps_to_its_state_and_the_rest_are_refused() {
        let transition = |before, after| Some(HostBarrier::Transition { before, after });
        assert_eq!(mapped([3, 2]), transition(0x8, 0x4));
        assert_eq!(mapped([6, 2]), transition(0xc0, 0x4));
        assert_eq!(mapped([6, 4]), transition(0xc0, 0x10));
        assert_eq!(mapped([2, 6]), transition(0x4, 0xc0));
        assert_eq!(mapped([4, 3]), transition(0x10, 0x8));
        assert_eq!(mapped([3, 3]), Some(HostBarrier::Unordered));
        // The direct queue's generic read: pixel and other shader resource,
        // copy source and depth read.
        assert_eq!(mapped([4, 0x13]), transition(0x10, 0x8e0));
        assert_eq!(mapped([0x13, 2]), transition(0x8e0, 0x4));
        for layout in [
            [2, 2],
            [6, 6],
            [0x13, 0x13],
            // The layouts either side of it: direct queue common and
            // unordered access.
            [2, 0x12],
            [2, 0x14],
            [0, 2],
            [2, 0],
            [2, u32::MAX],
            [2, 0x1f],
            [0x1f, 2],
            [9, 2],
            [2, 9],
        ] {
            assert_eq!(mapped(layout), None, "{layout:?}");
        }
    }

    #[test]
    fn a_host_barrier_leaves_its_after_state() {
        assert_eq!(mapped([6, 2]).map(HostBarrier::after), Some(0x4));
        assert_eq!(mapped([2, 6]).map(HostBarrier::after), Some(0xc0));
        assert_eq!(mapped([3, 3]).map(HostBarrier::after), Some(0x8));
    }
}
