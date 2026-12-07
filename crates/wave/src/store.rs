//! Lane buffer writes: `buffer_store_dword` to `x4`, the typed stores
//! `buffer_store_format_x` to `xyzw` and `tbuffer_store_format_x` to
//! `xyzw`, and the 32-bit `buffer_atomic_*` a compute pass needs (compute
//! replay plan C1 and S; design §5 step 5).
//!
//! A write takes the loads' address forms and one more, the plain form
//! with neither `offen` nor `idxen`, whose lanes all address the
//! instruction's offset; and an SGPR offset (`soffset`) every lane adds.
//! Whether the range check reads that offset is not established, so a
//! place it would change is refused
//! ([`SOFFSET_RANGE`](crate::memory::SOFFSET_RANGE)). The loads still
//! refuse both.
//!
//! A typed store writes one element a lane in the format its descriptor
//! names, or an MTBUF store's own: the formats a typed load reads
//! ([`TYPED_FORMATS`](crate::memory::TYPED_FORMATS)), its channels from
//! its first data VGPRs, each made the bits a typed load reads back as
//! that dword ([`Typed::stored`]). Its width is the format's: a store with
//! more data VGPRs writes the format's channels alone, one with fewer is
//! refused ([`STORE_CHANNELS`]). The element is placed and range-checked
//! whole as a typed load's, and one out of range is not written (the
//! guide's §8.1.5.1, note 2). Refused by name: a format not read,
//! channel selects other than the format's channels in order
//! ([`STORE_SELECT`]), a value no bits hold exactly
//! ([`STORE_VALUE`](crate::memory::STORE_VALUE)), and the typed loads'
//! element refusals.
//!
//! A write runs only in a wave given writable memory (`Wave64::writable`,
//! a compute wave's); any other wave refuses it ([`READ_ONLY`]), so a
//! draw's or a mesh wave's program, and the shaders lowered from it, stay
//! as they were. A wave that may write refuses `s_barrier`
//! ([`SHARED_BARRIER`]): it runs as nothing only while no wave of a group
//! can see what another wrote (`scalar::Control::of`).
//!
//! Each lane's dwords are placed exactly as a load's are, by the same
//! operands ([`LanePlace`]), descriptor shapes ([`descriptor`],
//! [`indexed`]) and range checks (`Indexed::dword`). An out-of-range
//! dword of an indexed write is not written, which the RDNA 1.0 ISA guide
//! gives (§8.1.5.1 "Range Checking", note 2; the module text of
//! [`memory`](crate::memory) names the guide); past a raw descriptor's
//! bound, or outside the memory given, a write is refused as a load is
//! ([`NOT_GIVEN`]). What an out-of-range atomic returns is not stated
//! there, so one with `glc` is refused ([`ATOMIC_RETURN`]).
//!
//! The atomics are the guide's MUBUF opcode entries (§12.14): each reads
//! the dword, writes its result and, with `glc` (§8.1.10.1), returns the
//! dword as it was to the first data VGPR. `cmpswap` takes the new value
//! from its first data VGPR and the compare value from its second.
//!
//! Lanes write in ascending order, lane 0 first, and each lane's atomic
//! sees the dwords the lanes before it wrote. The guide gives no order
//! between the lanes of one instruction: this is one the hardware may
//! take, not one measured (CREDITS.md). Where it decides a result, two
//! lanes writing one dword, the wave counts the instruction in
//! [`Wave64::lane_order_chosen`], and the shaders lowered from it will
//! count `Hatch::ShaderApproximate`.
//!
//! Every lane's places are checked before any dword is written, so a
//! refused write writes nothing.

use crate::memory::{
    descriptor, indexed, selects, soffset_place, typed_descriptor, widened, LanePlace, Typed,
    TypedFrom, DWORD_BYTES, FORMAT_BITS, FORMAT_SHIFT, NOT_GIVEN, SELECT_X, UNALIGNED,
};
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Modifiers};
use std::collections::BTreeSet;

/// What the interpreter gives a store or atomic in a wave whose memory is
/// read-only: every wave but a compute wave's.
pub const READ_ONLY: Refusal =
    Refusal::Unestablished("a store or atomic in a wave whose memory is read-only");

/// What it gives an atomic with `glc` whose dword is out of range: the
/// guide drops the write but does not say what it returns.
pub const ATOMIC_RETURN: Refusal =
    Refusal::Unestablished("the value an out-of-range atomic returns");

/// What it gives `s_barrier` in a wave that may write memory: the other
/// waves of its group would see its writes, and they are not run.
pub const SHARED_BARRIER: Refusal =
    Refusal::Unestablished("a barrier in a wave that may write memory its group reads");

/// What it gives a typed store whose format has more channels than it has
/// data VGPRs: what the console writes to the others is not established.
pub const STORE_CHANNELS: Refusal =
    Refusal::Unestablished("a typed store with fewer data dwords than its format has channels");

/// What it gives a typed store through a descriptor whose channel selects
/// are not its format's channels in order: whether a store reads them is
/// not established.
pub const STORE_SELECT: Refusal =
    Refusal::Unestablished("a typed store whose channel selects are not x, y, z, w in order");

/// The stores and the dwords each writes.
const STORES: [(&str, u8); 4] = [
    ("buffer_store_dword", 1),
    ("buffer_store_dwordx2", 2),
    ("buffer_store_dwordx3", 3),
    ("buffer_store_dwordx4", 4),
];

/// The typed stores, MUBUF and MTBUF, and the data VGPRs each reads.
const TYPED_STORES: [(&str, u8); 8] = [
    ("buffer_store_format_x", 1),
    ("buffer_store_format_xy", 2),
    ("buffer_store_format_xyz", 3),
    ("buffer_store_format_xyzw", 4),
    ("tbuffer_store_format_x", 1),
    ("tbuffer_store_format_xy", 2),
    ("tbuffer_store_format_xyz", 3),
    ("tbuffer_store_format_xyzw", 4),
];

/// A 32-bit buffer atomic: what it writes from the dword it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Atomic {
    /// The data.
    Swap,
    /// The first data dword when the dword equals the second.
    CmpSwap,
    /// The sum, wrapping.
    Add,
    /// The dword less the data, wrapping.
    Sub,
    /// The smaller, signed.
    Smin,
    /// The smaller, unsigned.
    Umin,
    /// The larger, signed.
    Smax,
    /// The larger, unsigned.
    Umax,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
}

/// The atomics run, by mnemonic.
const ATOMICS: [(&str, Atomic); 11] = [
    ("buffer_atomic_swap", Atomic::Swap),
    ("buffer_atomic_cmpswap", Atomic::CmpSwap),
    ("buffer_atomic_add", Atomic::Add),
    ("buffer_atomic_sub", Atomic::Sub),
    ("buffer_atomic_smin", Atomic::Smin),
    ("buffer_atomic_umin", Atomic::Umin),
    ("buffer_atomic_smax", Atomic::Smax),
    ("buffer_atomic_umax", Atomic::Umax),
    ("buffer_atomic_and", Atomic::And),
    ("buffer_atomic_or", Atomic::Or),
    ("buffer_atomic_xor", Atomic::Xor),
];

/// Which of `cmpswap`'s data VGPRs holds the compare value: the one after
/// the new value.
pub const CMPSWAP_COMPARE: u8 = 1;

impl Atomic {
    /// Data VGPRs it reads: `cmpswap`'s value and compare value, else one.
    pub fn data_dwords(self) -> u8 {
        match self.compare_dword() {
            Some(compare) => compare + 1,
            None => 1,
        }
    }

    /// Which data VGPR, counted from the first, holds the compare value:
    /// [`CMPSWAP_COMPARE`] for `cmpswap`, `None` for the others.
    pub fn compare_dword(self) -> Option<u8> {
        (self == Atomic::CmpSwap).then_some(CMPSWAP_COMPARE)
    }

    /// The dword written in place of `old` from a lane's `data` (its
    /// second dword read only by `cmpswap`).
    pub fn apply(self, old: u32, data: [u32; 2]) -> u32 {
        let [value, compare] = data;
        match self {
            Atomic::Swap => value,
            Atomic::CmpSwap if old == compare => value,
            Atomic::CmpSwap => old,
            Atomic::Add => old.wrapping_add(value),
            Atomic::Sub => old.wrapping_sub(value),
            Atomic::Smin => (old as i32).min(value as i32) as u32,
            Atomic::Umin => old.min(value),
            Atomic::Smax => (old as i32).max(value as i32) as u32,
            Atomic::Umax => old.max(value),
            Atomic::And => old & value,
            Atomic::Or => old | value,
            Atomic::Xor => old ^ value,
        }
    }
}

/// What a lane write does to each dword it places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteOp {
    /// Writes its data dwords.
    Store,
    /// Runs the atomic on one dword.
    Atomic(Atomic),
    /// Writes one element of the format named here, its channels made
    /// from its first data VGPRs ([`Typed::stored`]).
    Typed(TypedFrom),
}

/// A `buffer_store_dword` to `x4`, a typed store or a buffer atomic, with
/// `offen`, `idxen`, both, or neither (the plain form).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneWrite {
    /// Its data VGPRs and what each lane addresses.
    pub place: LanePlace,
    /// Data VGPRs it reads.
    pub data_dwords: u8,
    /// What it does.
    pub op: WriteOp,
    /// Whether an atomic returns the dword as it was (`glc`).
    pub returns: bool,
}

impl LaneWrite {
    /// The write of MUBUF or MTBUF instruction `inst`, named `name`, or
    /// why it is not run: [`Refusal::Opcode`] for any other opcode (the
    /// loads among them, and the byte, short, half-float and 64-bit
    /// writes), then what [`LanePlace::of`] refuses, `glc` only on an
    /// atomic, then an MTBUF format not read ([`FORMAT`]).
    ///
    /// [`FORMAT`]: crate::memory::FORMAT
    pub fn of(inst: &Instruction, name: &str) -> Result<LaneWrite, Refusal> {
        let named = |table: &[(&str, u8)]| table.iter().find(|(n, _)| *n == name).map(|e| e.1);
        let atomic = ATOMICS.iter().find(|(n, _)| *n == name);
        let (data_dwords, typed) = match (named(&STORES), named(&TYPED_STORES), atomic) {
            (Some(dwords), _, _) => (dwords, false),
            (None, Some(dwords), _) => (dwords, true),
            (None, None, Some((_, atomic))) => (atomic.data_dwords(), false),
            (None, None, None) => return Err(Refusal::Opcode),
        };
        let Modifiers::Buffer(m) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let is_atomic = atomic.is_some();
        let place = LanePlace::of(inst, &m, data_dwords, is_atomic)?;
        let op = match (atomic, typed, m.format) {
            (Some((_, atomic)), _, _) => WriteOp::Atomic(*atomic),
            (None, false, _) => WriteOp::Store,
            (None, true, None) => WriteOp::Typed(TypedFrom::Descriptor),
            (None, true, Some(format)) => {
                WriteOp::Typed(TypedFrom::Instruction(Typed::of(u32::from(format))?))
            }
        };
        Ok(LaneWrite {
            place,
            data_dwords,
            op,
            returns: is_atomic && m.glc,
        })
    }

    /// Dwords of memory each lane writes: a store's data, one for an
    /// atomic. A typed store writes its format's element, at most its
    /// data's dwords; this gives its data's.
    pub fn memory_dwords(&self) -> u8 {
        match self.op {
            WriteOp::Store | WriteOp::Typed(_) => self.data_dwords,
            WriteOp::Atomic(_) => 1,
        }
    }
}

/// Where a lane's dword lands: its lane, its number in the lane's write,
/// and its address, `None` when out of range and so not written.
type Target = (usize, u8, Option<u64>);

impl Wave64 {
    /// A store or atomic: [`READ_ONLY`] unless the wave is writable,
    /// whatever EXEC holds; with no lane active nothing more is read.
    /// Every active lane's dwords are placed before any is written, then
    /// the lanes write in ascending order, then an atomic's returns are
    /// written.
    pub(crate) fn lane_write(&mut self, write: &LaneWrite) -> Result<(), Refusal> {
        if !self.writable {
            return Err(READ_ONLY);
        }
        if self.exec == 0 {
            return Ok(());
        }
        if let WriteOp::Typed(from) = write.op {
            return self.typed_write(write, from);
        }
        let targets = self.write_targets(write)?;
        let data = write.place.data;
        let mut written = BTreeSet::new();
        let mut chosen = false;
        let mut returned = Vec::new();
        for (lane, i, address) in targets {
            let Some(address) = address else {
                continue;
            };
            // A 32-bit address and its full form are one dword.
            chosen |= !written.insert(widened(address, self.memory.base));
            // Every address was found given in `write_targets`.
            let old = self.memory.dword(address).ok_or(NOT_GIVEN)?;
            let value = match write.op {
                // A typed store wrote above, in `typed_write`.
                WriteOp::Store | WriteOp::Typed(_) => self.vgpr(data + i, lane),
                WriteOp::Atomic(atomic) => {
                    let compare = atomic
                        .compare_dword()
                        .map_or(0, |i| self.vgpr(data + i, lane));
                    returned.push((lane, old));
                    atomic.apply(old, [self.vgpr(data, lane), compare])
                }
            };
            self.memory.set_dword(address, value).ok_or(NOT_GIVEN)?;
        }
        if write.returns {
            for (lane, old) in returned {
                self.set_vgpr(data, lane, old);
            }
        }
        self.lane_order_chosen += u64::from(chosen);
        Ok(())
    }

    /// Where each active lane's dwords land, lane by lane, or the first
    /// refusal: the descriptor's, then lane by lane the range's
    /// (`Indexed::dword`, [`NOT_GIVEN`] past a raw bound), the
    /// memory's ([`NOT_GIVEN`]) and [`ATOMIC_RETURN`].
    fn write_targets(&self, write: &LaneWrite) -> Result<Vec<Target>, Refusal> {
        let place = write.place;
        let words = std::array::from_fn(|i| self.sgprs[place.descriptor + i]);
        let buffer = match place.index_vgpr {
            Some(vgpr) => Ok((vgpr, indexed(words)?)),
            None => Err(descriptor(words)?),
        };
        let soffset = self.soffset(&place);
        let mut targets = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let at = self.lane_offset(place.offset_vgpr, place.offset, lane);
            for i in 0..write.memory_dwords() {
                let offset = at + u64::from(i) * DWORD_BYTES;
                let address = soffset_place(soffset, offset, |offset| match buffer {
                    Ok((vgpr, buffer)) => buffer.dword(self.vgpr(vgpr, lane), offset),
                    Err(buffer) => buffer.dword_at(offset).map(Some),
                })?;
                match address {
                    Some(address) => {
                        self.memory.dword(address).ok_or(NOT_GIVEN)?;
                    }
                    None if write.returns => return Err(ATOMIC_RETURN),
                    None => {}
                }
                targets.push((lane, i, address));
            }
        }
        Ok(targets)
    }

    /// The byte offset the SGPR of `place` adds, 0 with none.
    fn soffset(&self, place: &LanePlace) -> u32 {
        place.soffset.map_or(0, |sgpr| self.sgprs[sgpr])
    }

    /// A typed store: each active lane's channels are found and made
    /// ([`Wave64::typed_targets`]) before any is written; then the lanes
    /// write in ascending order, each channel's bytes alone in its dword.
    fn typed_write(&mut self, write: &LaneWrite, from: TypedFrom) -> Result<(), Refusal> {
        let channels = self.typed_targets(write, from)?;
        let mut written = BTreeSet::new();
        let mut chosen = false;
        for (address, bytes, bits) in channels {
            // Channels of one format, aligned to their size, meet only
            // where they start at one byte.
            chosen |= !written.insert(widened(address, self.memory.base));
            let at = address & !(DWORD_BYTES - 1);
            // Every dword was found given in `typed_targets`.
            let old = self.memory.dword(at).ok_or(NOT_GIVEN)?;
            let shift = (address % DWORD_BYTES) as u32 * u8::BITS;
            let mask = (u32::MAX >> (u32::BITS - u32::from(bytes) * u8::BITS)) << shift;
            let value = old & !mask | bits << shift & mask;
            self.memory.set_dword(at, value).ok_or(NOT_GIVEN)?;
        }
        self.lane_order_chosen += u64::from(chosen);
        Ok(())
    }

    /// Each active lane's typed channels, as (address, bytes, bits), lane
    /// by lane, or the first refusal: the descriptor's, the format's
    /// ([`FORMAT`](crate::memory::FORMAT)), [`STORE_CHANNELS`] and
    /// [`STORE_SELECT`]; then lane by lane the element's range, placed as
    /// a typed load's (`Indexed::element`, [`NOT_GIVEN`] past a raw bound,
    /// [`SOFFSET_RANGE`](crate::memory::SOFFSET_RANGE)), [`UNALIGNED`],
    /// and channel by channel [`NOT_GIVEN`] and
    /// [`STORE_VALUE`](crate::memory::STORE_VALUE). An element out of
    /// range is not written (the guide's §8.1.5.1, note 2: an
    /// out-of-range write writes nothing).
    fn typed_targets(
        &self,
        write: &LaneWrite,
        from: TypedFrom,
    ) -> Result<Vec<(u64, u8, u32)>, Refusal> {
        let place = write.place;
        let words: [u32; 4] = std::array::from_fn(|i| self.sgprs[place.descriptor + i]);
        let buffer = match place.index_vgpr {
            Some(vgpr) => Ok((vgpr, indexed(words)?)),
            None => Err(typed_descriptor(words)?),
        };
        let format = words[3];
        let typed = match from {
            TypedFrom::Descriptor => Typed::of(format >> FORMAT_SHIFT & FORMAT_BITS)?,
            TypedFrom::Instruction(typed) => typed,
        };
        if write.data_dwords < typed.channels {
            return Err(STORE_CHANNELS);
        }
        if !selects(format, typed.channels).eq(SELECT_X..SELECT_X + u32::from(typed.channels)) {
            return Err(STORE_SELECT);
        }
        let (bytes, size) = (typed.element_bytes(), u64::from(typed.bytes));
        let soffset = self.soffset(&place);
        let mut channels = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let at = self.lane_offset(place.offset_vgpr, place.offset, lane);
            let element = soffset_place(soffset, at, |at| match buffer {
                Ok((vgpr, buffer)) => buffer.element(self.vgpr(vgpr, lane), at, bytes),
                Err(buffer) => buffer.bytes_at(at, bytes).map(Some),
            })?;
            let Some(element) = element else {
                continue;
            };
            if element % size != 0 {
                return Err(UNALIGNED);
            }
            for c in 0..typed.channels {
                let address = element + u64::from(c) * size;
                self.memory
                    .dword(address & !(DWORD_BYTES - 1))
                    .ok_or(NOT_GIVEN)?;
                let bits = typed.stored(self.vgpr(place.data + c, lane))?;
                channels.push((address, typed.bytes, bits));
            }
        }
        Ok(channels)
    }
}
