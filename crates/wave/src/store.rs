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
//! that dword ([`Typed::stored`]). Its width is the format's: a store given
//! more values writes the format's channels alone, one given fewer is
//! refused ([`STORE_CHANNELS`]). The element is placed and range-checked
//! whole as a typed load's, and one out of range is not written (the
//! guide's §8.1.5.1, note 2). Refused by name: a format not read,
//! channel selects other than the format's channels in order
//! ([`STORE_SELECT`]), a value no bits hold exactly
//! ([`STORE_VALUE`](crate::memory::STORE_VALUE)), and the typed loads'
//! element refusals. The `d16` forms take their channels from 16 bits
//! each, two to a VGPR, the first in its low half, and store the dwords
//! they stand for ([`Typed::widened`]) by the same rules. So a format of
//! 16- or 32-bit integers or floats takes nearly every value, but a
//! normalized one only the few half floats that are its quotients, 0 and 1
//! among them.
//! A packed or scaled format is stored by the same rule, which asks for no
//! rounding of it: a dword takes each channel's own bits, and a float of 11
//! or 10 bits no value below 0 (docs/shader-draw-form.md §12.4 step 119).
//! A half NaN is widened as `v_cvt_f32_f16` widens it, its payload kept,
//! which is assumed; every store is counted approximate in a lowered
//! shader, so that is too.
//!
//! A write runs only in a wave given writable memory (`Wave64::writable`,
//! a compute wave's); any other wave refuses it ([`READ_ONLY`]), but for a
//! pixel's image writes ([`crate::image`]) and the buffer writes of a wave
//! that may store (`Wave64::stores`): of a vertex's the stores of whole
//! dwords, its others refused ([`VERTEX_WRITE`]), and of a pixel's all but
//! an atomic that returns ([`PIXEL_RETURN`]), for the pixels the draw covers
//! ([`HELPER_STORE`]). A wave given writable memory refuses `s_barrier`
//! ([`SHARED_BARRIER`]): it runs as nothing only while no wave of a group
//! can see what another wrote, or, for a draw's wave that stores, where what
//! one sees of another's is assumed and counted (`scalar::Control::of`).
//!
//! Each lane's dwords are placed exactly as a load's are, by the same
//! operands ([`LanePlace`]), descriptor shapes ([`lane_buffer`]: a raw
//! shape, or else a structured buffer's record, record 0 without `idxen`)
//! and range checks (`Indexed::dword`). An out-of-range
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

use crate::launch::HELPER_STORE;
use crate::memory::{
    descriptor, lane_buffer, registers, selects, soffset_place, typed_descriptor, typed_named,
    widened, ChannelPlace, LanePlace, Typed, TypedFrom, D16_VALUES, DWORD_BYTES, FORMAT_BITS,
    FORMAT_SHIFT, NOT_GIVEN, SELECT_X, UNALIGNED,
};
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Modifiers};
use std::collections::BTreeSet;

/// What the interpreter gives a store or atomic in a wave whose memory is
/// read-only: every wave but a compute wave's, and a vertex's or a pixel's
/// that stores (`Wave64::stores`). A pixel's image writes run.
pub const READ_ONLY: Refusal =
    Refusal::Unestablished("a store or atomic in a wave whose memory is read-only");

/// What it gives a buffer atomic or a typed store in a vertex's wave that
/// stores: a host may run one vertex again, beside others, which an atomic
/// counts and a store of some of a dword's bits, made in two steps, shows.
pub const VERTEX_WRITE: Refusal = Refusal::Unestablished(
    "an atomic or a typed store in a vertex program, which a host may run more often",
);

/// What it gives an atomic that returns in a pixel's wave: the pixels of a
/// draw reach a texel or a dword in an order the host does not keep.
pub const PIXEL_RETURN: Refusal = Refusal::Unestablished("the value an atomic returns to a pixel");

/// What it gives an atomic with `glc` whose dword is out of range: the
/// guide drops the write but does not say what it returns.
pub const ATOMIC_RETURN: Refusal =
    Refusal::Unestablished("the value an out-of-range atomic returns");

/// What it gives `s_barrier` in a wave given writable memory: the other
/// waves of its group would see its writes, and they are not run.
pub const SHARED_BARRIER: Refusal =
    Refusal::Unestablished("a barrier in a wave that may write memory its group reads");

/// What it gives a typed store whose format has more channels than it is
/// given values: what the console writes to the others is not established.
pub const STORE_CHANNELS: Refusal =
    Refusal::Unestablished("a typed store with fewer values than its format has channels");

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

/// The typed stores, MUBUF and MTBUF, and the values each is given, with
/// `_d16` in the name ([`typed_named`]) of 16 bits.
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

/// A 32-bit atomic, of a buffer, the LDS ([`lds`](crate::lds)) or an image
/// ([`image`](crate::image)): what it writes from the dword it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Atomic {
    /// The data.
    Swap,
    /// The new value when the dword equals the compare value.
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

    /// Whether the order its lanes run in shows where two meet at a dword:
    /// when it `returns`, or does not commute.
    pub fn ordered(self, returns: bool) -> bool {
        returns || matches!(self, Atomic::Swap | Atomic::CmpSwap)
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
    /// The values each lane gives it, a data VGPR each; with `d16`,
    /// [`D16_VALUES`] to a VGPR.
    pub values: u8,
    /// Whether it is a typed store's `d16` form.
    pub d16: bool,
    /// What it does.
    pub op: WriteOp,
    /// Whether an atomic returns the dword as it was (`glc`).
    pub returns: bool,
}

impl LaneWrite {
    /// The write of MUBUF or MTBUF instruction `inst`, named `name`, or
    /// why it is not run: [`Refusal::Opcode`] for any other opcode (the
    /// loads among them, and the byte, short and 64-bit writes), then what
    /// [`LanePlace::of`] refuses, `glc` only on an atomic, then an MTBUF
    /// format not read ([`FORMAT`]).
    ///
    /// [`FORMAT`]: crate::memory::FORMAT
    pub fn of(inst: &Instruction, name: &str) -> Result<LaneWrite, Refusal> {
        let store = STORES.iter().find(|(n, _)| *n == name);
        let atomic = ATOMICS.iter().find(|(n, _)| *n == name);
        let typed = typed_named(&TYPED_STORES, name);
        let (values, d16) = typed
            .or(store.map(|(_, dwords)| (*dwords, false)))
            .or(atomic.map(|(_, atomic)| (atomic.data_dwords(), false)))
            .ok_or(Refusal::Opcode)?;
        let Modifiers::Buffer(m) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let is_atomic = atomic.is_some();
        let place = LanePlace::of(inst, &m, registers(values, d16), is_atomic)?;
        let op = match (atomic, typed, m.format) {
            (Some((_, atomic)), _, _) => WriteOp::Atomic(*atomic),
            (None, None, _) => WriteOp::Store,
            (None, Some(_), None) => WriteOp::Typed(TypedFrom::Descriptor),
            (None, Some(_), Some(format)) => {
                WriteOp::Typed(TypedFrom::Instruction(Typed::of(u32::from(format))?))
            }
        };
        Ok(LaneWrite {
            place,
            values,
            d16,
            op,
            returns: is_atomic && m.glc,
        })
    }

    /// Why a vertex's or a pixel's wave that stores does not run it.
    pub(crate) fn drawn_refusal(&self, pixel: bool) -> Option<Refusal> {
        match pixel {
            true => self.returns.then_some(PIXEL_RETURN),
            false => (self.op != WriteOp::Store).then_some(VERTEX_WRITE),
        }
    }

    /// Dwords of memory each lane writes: a store's data, one for an
    /// atomic. A typed store writes its format's element, at most a dword
    /// for each value it is given; this gives that many.
    pub fn memory_dwords(&self) -> u8 {
        match self.op {
            WriteOp::Store | WriteOp::Typed(_) => self.values,
            WriteOp::Atomic(_) => 1,
        }
    }
}

/// Where a lane's dword lands: its lane, its number in the lane's write,
/// and its address, `None` when out of range and so not written.
type Target = (usize, u8, Option<u64>);

impl Wave64 {
    /// A store or atomic: [`READ_ONLY`] unless the wave is writable or one
    /// that stores, whose own refusals are [`LaneWrite::drawn_refusal`]'s,
    /// whatever EXEC holds; with no lane active nothing more is read. A
    /// pixel's with a lane active that the draw does not cover is then
    /// [`HELPER_STORE`]: no pixel is there to write for it.
    /// Every active lane's dwords are placed before any is written, then
    /// the lanes write in ascending order, then an atomic's returns are
    /// written.
    pub(crate) fn lane_write(&mut self, write: &LaneWrite) -> Result<(), Refusal> {
        if !self.writable {
            let refusal = match self.stores {
                true => write.drawn_refusal(self.pixel_quads),
                false => Some(READ_ONLY),
            };
            refusal.map_or(Ok(()), Err)?;
        }
        if self.exec == 0 {
            return Ok(());
        }
        if self.pixel_quads && self.exec & !self.covered != 0 {
            return Err(HELPER_STORE);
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
        let buffer = lane_buffer(words, place.index_vgpr.is_some(), descriptor)?;
        let soffset = self.soffset(&place);
        let mut targets = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let at = self.lane_offset(place.offset_vgpr, place.offset, lane);
            let index = self.lane_index(place.index_vgpr, lane);
            for i in 0..write.memory_dwords() {
                let offset = at + u64::from(i) * DWORD_BYTES;
                let address = soffset_place(soffset, offset, |offset| buffer.dword(index, offset))?;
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
    /// write in ascending order, each channel's bits alone in its dword.
    fn typed_write(&mut self, write: &LaneWrite, from: TypedFrom) -> Result<(), Refusal> {
        let channels = self.typed_targets(write, from)?;
        let mut written = BTreeSet::new();
        let mut chosen = false;
        for ((at, shift, mask), bits) in channels {
            // Channels of one format, in elements aligned to their size,
            // meet only where they start at one bit.
            chosen |= !written.insert((widened(at, self.memory.base), shift));
            // Every dword was found given in `typed_targets`.
            let old = self.memory.dword(at).ok_or(NOT_GIVEN)?;
            let value = old & !(mask << shift) | bits << shift;
            self.memory.set_dword(at, value).ok_or(NOT_GIVEN)?;
        }
        self.lane_order_chosen += u64::from(chosen);
        Ok(())
    }

    /// Each active lane's typed channels, as their place ([`Typed::place`])
    /// and their bits, lane by lane, or the first refusal: the descriptor's,
    /// the format's ([`FORMAT`](crate::memory::FORMAT)), [`STORE_CHANNELS`]
    /// and [`STORE_SELECT`]; then lane by lane the element's range, placed as
    /// a typed load's (`Indexed::element`, [`NOT_GIVEN`] past a raw bound,
    /// [`SOFFSET_RANGE`](crate::memory::SOFFSET_RANGE)), [`UNALIGNED`], and
    /// channel by channel [`NOT_GIVEN`] and
    /// [`STORE_VALUE`](crate::memory::STORE_VALUE). An element out of range is
    /// not written (the guide's §8.1.5.1, note 2: an out-of-range write writes
    /// nothing).
    fn typed_targets(
        &self,
        write: &LaneWrite,
        from: TypedFrom,
    ) -> Result<Vec<(ChannelPlace, u32)>, Refusal> {
        let place = write.place;
        let words: [u32; 4] = std::array::from_fn(|i| self.sgprs[place.descriptor + i]);
        let buffer = lane_buffer(words, place.index_vgpr.is_some(), typed_descriptor)?;
        let format = words[3];
        let typed = match from {
            TypedFrom::Descriptor => Typed::of(format >> FORMAT_SHIFT & FORMAT_BITS)?,
            TypedFrom::Instruction(typed) => typed,
        };
        if write.values < typed.channels {
            return Err(STORE_CHANNELS);
        }
        if !selects(format, typed.channels).eq(SELECT_X..SELECT_X + u32::from(typed.channels)) {
            return Err(STORE_SELECT);
        }
        let bytes = typed.element_bytes();
        let soffset = self.soffset(&place);
        let mut channels = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let at = self.lane_offset(place.offset_vgpr, place.offset, lane);
            let index = self.lane_index(place.index_vgpr, lane);
            let element = soffset_place(soffset, at, |at| buffer.element(index, at, bytes))?;
            let Some(element) = element else {
                continue;
            };
            if element % u64::from(typed.bytes) != 0 {
                return Err(UNALIGNED);
            }
            for c in 0..typed.channels {
                let at = typed.place(element, usize::from(c));
                self.memory.dword(at.0).ok_or(NOT_GIVEN)?;
                let value = if write.d16 {
                    let pair = self.vgpr(place.data + c / D16_VALUES, lane);
                    let shift = u32::from(c % D16_VALUES) * u16::BITS;
                    typed.widened(pair >> shift & u32::from(u16::MAX))
                } else {
                    self.vgpr(place.data + c, lane)
                };
                channels.push((at, typed.stored(usize::from(c), value)?));
            }
        }
        Ok(channels)
    }
}
