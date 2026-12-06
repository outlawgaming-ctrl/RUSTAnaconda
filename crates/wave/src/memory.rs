//! Memory a wave reads, and the buffer descriptors it reads it through.
//!
//! A buffer load names a four-dword descriptor in SGPRs. Its fields, by
//! the register layout AMD published for gfx10.3 (`SQ_BUF_RSRC_WORD0..3`,
//! as Mesa's `src/amd/registers/gfx10-rsrc.json` gives it): word 0 the
//! base address's low dword; word 1 the base's high 16 bits (bits 15:0),
//! the stride (29:16), cache swizzle (30) and swizzle enable (31); word 2
//! the number of records; word 3 the channel selects (11:0), the format
//! (18:12), the index stride (22:21), add-thread-id (23), the resource
//! level (24), the bounds-check mode (29:28) and the type (31:30).
//!
//! Two descriptor shapes are read, both 32-bit unsigned dwords with the
//! channels in order: the one the first real shaders build (a stride of
//! 1, no bound, every record) and the one the host writes for a title's
//! buffer view (a stride of 0 and a bound of `num_records` bytes, checked
//! on the byte offset alone, `OOB_SELECT_RAW`, as Mesa's RADV writes a
//! storage buffer for gfx10). A read past the bound is refused, not read
//! as 0: what the console returns there is not established. How the
//! hardware reads through any other shape is not established here, so it
//! is refused.
//!
//! A lane load with `idxen` reads record `index` of a structured buffer:
//! byte `index * stride + offset` from the base, where the offset is the
//! instruction's plus, with `offen`, the lane's second address VGPR (the
//! RDNA 1.0 ISA guide's MUBUF addressing, §8.1.3 "Address VGPRs" and
//! §8.1.5.2 with the swizzle off; the RDNA 2 guide could not be fetched,
//! so check these against it: gpuopen.com/download/
//! RDNA_Shader_ISA_25September2020.pdf). Its descriptor is read whatever
//! its format, as a dword load takes its format from the opcode (the
//! guide's "VGPR Usage"). A dword out of range by its `OOB_SELECT` reads 0,
//! each dword checked on its own (the guide's §8.1.5.1 "Range Checking";
//! the gfx10 rules are Mesa's, `src/amd/common/ac_descriptors.c`): 0
//! checks the index against `num_records` and the offset against the
//! stride, 1 the index alone, and 3 the offset against `num_records`
//! bytes. Mode 3 is read only with a stride of 0, where the index adds
//! nothing. For mode 3 the two sources disagree on a dword that straddles
//! `num_records` (the guide: out when `offset + 4 > num_records`; Mesa:
//! out when `offset >= num_records`), so that dword is refused by name.
//! Mode 2, a swizzled buffer, an added thread id and an out-of-range
//! dword whose channel select is 1 (which reads 1, not 0) are refused by
//! name.
//!
//! A scalar load reads through either such a descriptor
//! (`s_buffer_load_dword` to `s_buffer_load_dwordx16`) or a pointer in an SGPR pair (`s_load_dword`
//! to `s_load_dwordx16`). Only a canonical pointer is read: its upper 16
//! bits clear, as the descriptor's base has them, and dword-aligned.
//! Every dword is read before any is written, so a refused load writes
//! nothing.

use crate::access::{first_sgpr, Register};
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Instruction, Modifiers, Operand, Special, Value};

/// Bytes in a dword.
pub const DWORD_BYTES: u64 = 4;
/// Word 1's base-address bits, the base's bits 47:32.
pub const BASE_HIGH: u32 = 0xffff;
/// Where word 1's stride starts; above it are the swizzle bits.
pub const STRIDE_SHIFT: u32 = 16;
/// Word 1 above the base: a stride of 1, no swizzle.
pub const STRIDE_ONE: u32 = 1;
/// Word 1's stride bits, above [`STRIDE_SHIFT`].
pub const STRIDE_BITS: u32 = 0x3fff;
/// Word 1's swizzle enable bit.
pub const SWIZZLE_ENABLE: u32 = 1 << 31;
/// Word 3's type bits: 0 for a buffer.
pub const TYPE_BITS: u32 = 3 << 30;
/// Word 2 of a buffer with no bound.
pub const NO_BOUND: u32 = u32::MAX;

/// Word 3's fields.
const SELECT_X: u32 = 4;
const SELECT_Y: u32 = 5;
const SELECT_Z: u32 = 6;
const SELECT_W: u32 = 7;
/// Bits of each channel select (`DST_SEL_*`), from bit 0.
pub const SELECT_BITS: u32 = 3;
const FORMAT_SHIFT: u32 = 12;
/// `GFX10_FORMAT_32_UINT`.
const FORMAT_32_UINT: u32 = 20;
const RESOURCE_LEVEL: u32 = 1 << 24;
/// Where word 3's out-of-bounds select starts.
pub const OOB_SELECT_SHIFT: u32 = 28;
/// `OOB_SELECT_STRUCTURED`: only the index is bounds-checked.
pub const OOB_SELECT_STRUCTURED: u32 = 1;
/// `OOB_SELECT_RAW`: the byte offset is checked against `num_records`.
pub const OOB_SELECT_RAW: u32 = 3;
/// Word 3's out-of-bounds select bits.
pub const OOB_SELECT_BITS: u32 = 3 << OOB_SELECT_SHIFT;
/// `OOB_SELECT_STRUCTURED_WITH_OFFSET`: the index and the offset against
/// the stride are checked.
pub const OOB_SELECT_WITH_OFFSET: u32 = 0;
/// Word 3's add-thread-id bit (`ADD_TID_ENABLE`).
pub const ADD_TID_ENABLE: u32 = 1 << 23;
/// A channel select (`DST_SEL_*`) of constant 1.
pub const SELECT_ONE: u32 = 1;
/// A channel select's mask.
pub const SELECT_MASK: u32 = (1 << SELECT_BITS) - 1;

/// Word 3 of a buffer of raw dwords: each channel its own, 32-bit unsigned,
/// bounds-checked by index only (`0x11014fac`).
pub const RAW_DWORDS: u32 = SELECT_X
    | SELECT_Y << SELECT_BITS
    | SELECT_Z << (2 * SELECT_BITS)
    | SELECT_W << (3 * SELECT_BITS)
    | FORMAT_32_UINT << FORMAT_SHIFT
    | RESOURCE_LEVEL
    | OOB_SELECT_STRUCTURED << OOB_SELECT_SHIFT;

/// Word 3 of a host-written view: raw dwords as [`RAW_DWORDS`], the byte
/// offset bounds-checked (`0x31014fac`).
pub const RAW_BOUNDED: u32 = RAW_DWORDS & !OOB_SELECT_BITS | OOB_SELECT_RAW << OOB_SELECT_SHIFT;

/// What the interpreter gives a load through another descriptor.
pub const DESCRIPTOR: Refusal =
    Refusal::Unestablished("a buffer descriptor other than raw dwords with no bound");
/// What it gives a load from memory the wave was not given, or from an
/// address that is not dword-aligned.
pub const NOT_GIVEN: Refusal =
    Refusal::Unestablished("a load from memory the wave was not given, or not dword-aligned");

/// What it gives an indexed load through a swizzled buffer.
pub const SWIZZLED: Refusal = Refusal::Unestablished("an indexed load from a swizzled buffer");
/// What it gives an indexed load through a descriptor that adds the
/// thread id to the index.
pub const ADD_TID: Refusal = Refusal::Unestablished("an indexed load that adds the thread id");
/// What it gives an indexed load through `OOB_SELECT` 2, or 3 with a
/// stride.
pub const OOB_MODE: Refusal =
    Refusal::Unestablished("an indexed load range-checked by OOB_SELECT 2, or 3 with a stride");
/// What it gives an indexed load of an out-of-range dword whose channel
/// select is 1.
pub const SELECTS_ONE: Refusal =
    Refusal::Unestablished("an out-of-range dword whose channel select is 1");
/// What it gives an indexed load, range-checked by `OOB_SELECT` 3, of a
/// dword that straddles `num_records` bytes: the ISA guide reads it as
/// out of range, Mesa's gfx10 rule as in range.
pub const STRADDLES: Refusal =
    Refusal::Unestablished("an OOB_SELECT 3 dword that straddles num_records");

/// What it gives a pointer load whose base pair is not a canonical
/// address: upper 16 bits set or not dword-aligned. How the hardware reads
/// through one is not established here.
pub const LOAD_POINTER: Refusal = Refusal::Operand;

/// SGPRs a buffer descriptor takes.
const DESCRIPTOR_SGPRS: u8 = 4;
/// The buffer loads and the dwords each reads.
const BUFFER_LOADS: [(&str, u8); 5] = [
    ("s_buffer_load_dword", 1),
    ("s_buffer_load_dwordx2", 2),
    ("s_buffer_load_dwordx4", 4),
    ("s_buffer_load_dwordx8", 8),
    ("s_buffer_load_dwordx16", 16),
];
/// SGPRs a pointer takes.
const POINTER_SGPRS: u8 = 2;
/// The pointer loads and the dwords each reads.
const POINTER_LOADS: [(&str, u8); 5] = [
    ("s_load_dword", 1),
    ("s_load_dwordx2", 2),
    ("s_load_dwordx4", 4),
    ("s_load_dwordx8", 8),
    ("s_load_dwordx16", 16),
];

/// The memory a wave is given: one run of dwords from `base`.
// shortcut: one run, grow to a list when a program reads two far-apart
// ranges. A lowered draw is also given a second region (a descriptor
// table's, `memory1` in anaconda-shader's prelude) that the interpreter
// does not model; grow this to two runs when an interpreter-vs-shader
// comparison needs a wave that reads both.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// The address of the first dword; a multiple of 4.
    pub base: u64,
    /// The dwords.
    pub dwords: Vec<u32>,
}

impl Memory {
    /// The dword at `address`, when it is dword-aligned and given. A
    /// 32-bit address (high half 0) is read as [`widened`] from the base.
    pub fn dword(&self, address: u64) -> Option<u32> {
        let offset = widened(address, self.base).checked_sub(self.base)?;
        if offset % DWORD_BYTES != 0 {
            return None;
        }
        let index = usize::try_from(offset / DWORD_BYTES).ok()?;
        self.dwords.get(index).copied()
    }
}

/// The full address a 32-bit `address` (high half 0) names in memory that
/// starts at `base`: the first at or after `base` with that low half, so
/// memory that crosses a 4 GiB line reads each low half once (run 164: a
/// region from 0xbfff0000 to 0x1093f0000). The title's shaders pair a
/// launch SGPR with a high half of 0 (run 108), while the descriptors the
/// title writes hold full bases (run 123), and both name the same bytes.
/// An address with a high half is its own.
pub fn widened(address: u64, base: u64) -> u64 {
    match address >> u32::BITS {
        0 => base.wrapping_add(u64::from((address as u32).wrapping_sub(base as u32))),
        _ => address,
    }
}

/// A buffer descriptor read: its base address and its bound in bytes,
/// `None` for no bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    /// The address of byte 0.
    pub base: u64,
    /// The bytes a read must end within, or `None`.
    pub bound: Option<u32>,
}

impl Buffer {
    /// The address of the dword at byte `at` of the buffer, or
    /// [`NOT_GIVEN`] when it does not lie wholly within the bound.
    pub fn dword_at(&self, at: u64) -> Result<u64, Refusal> {
        let inside = match self.bound {
            None => true,
            Some(bound) => at
                .checked_add(DWORD_BYTES)
                .is_some_and(|end| end <= u64::from(bound)),
        };
        if inside {
            Ok(self.base + at)
        } else {
            Err(NOT_GIVEN)
        }
    }
}

/// The buffer a scalar load reads through the descriptor `words`, or
/// [`DESCRIPTOR`] when it is not a buffer, swizzles, or bounds more than a
/// dword of bytes. A scalar load reads raw dwords whatever the format and
/// channel selects say, bounded by `num_records` bytes with a stride of 0
/// and `num_records` times the stride with one (the RDNA 2 ISA guide's
/// scalar memory reads; run 123's title-written descriptor, stride 16 and
/// 30 records, is read at 0x160 to 0x1a0).
pub fn scalar_descriptor(words: [u32; 4]) -> Result<Buffer, Refusal> {
    let [low, high, records, format] = words;
    let stride = high >> STRIDE_SHIFT & STRIDE_BITS;
    if high & SWIZZLE_ENABLE != 0 || format & TYPE_BITS != 0 {
        return Err(DESCRIPTOR);
    }
    let bound = match stride {
        0 => records,
        stride => records.checked_mul(stride).ok_or(DESCRIPTOR)?,
    };
    let base = u64::from(low) | u64::from(high & BASE_HIGH) << u32::BITS;
    Ok(Buffer {
        base,
        bound: Some(bound),
    })
}

/// The buffer the descriptor `words` names for a lane load, or
/// [`DESCRIPTOR`] when it is not one of the two shapes read.
pub fn descriptor(words: [u32; 4]) -> Result<Buffer, Refusal> {
    let [low, high, records, format] = words;
    let bound = match (high >> STRIDE_SHIFT, format) {
        (STRIDE_ONE, RAW_DWORDS) if records == NO_BOUND => None,
        (0, RAW_BOUNDED) => Some(records),
        _ => return Err(DESCRIPTOR),
    };
    let base = u64::from(low) | u64::from(high & BASE_HIGH) << u32::BITS;
    Ok(Buffer { base, bound })
}

/// How an indexed load's dwords are range-checked: `OOB_SELECT` 0, 1, and
/// 3 with a stride of 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeCheck {
    /// The index against `num_records` and the offset against the stride.
    IndexAndOffset,
    /// The index against `num_records`.
    Index,
    /// The offset's dword against `num_records` bytes.
    Bytes,
}

/// The structured buffer an indexed lane load reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexed {
    /// The address of record 0.
    pub base: u64,
    /// Bytes from one record to the next.
    pub stride: u32,
    /// `num_records`.
    pub records: u32,
    /// How a dword is range-checked.
    pub check: RangeCheck,
    /// Word 3, whose channel selects an out-of-range dword reads by.
    pub selects: u32,
}

impl Indexed {
    /// Whether the dword at byte `offset` of record `index` is out of
    /// range.
    pub fn out_of_range(&self, index: u32, offset: u64) -> bool {
        match self.check {
            RangeCheck::IndexAndOffset => index >= self.records || offset >= u64::from(self.stride),
            RangeCheck::Index => index >= self.records,
            RangeCheck::Bytes => offset + DWORD_BYTES > u64::from(self.records),
        }
    }

    /// The address of byte `offset` of record `index`.
    pub fn address(&self, index: u32, offset: u64) -> u64 {
        self.base + u64::from(index) * u64::from(self.stride) + offset
    }

    /// What an out-of-range dword `i`, at byte `offset`, reads: 0,
    /// [`STRADDLES`] when it starts below `num_records` bytes (mode 3), or
    /// else [`SELECTS_ONE`] when its channel select is 1.
    pub fn out_of_range_dword(&self, offset: u64, i: u8) -> Result<u32, Refusal> {
        if self.check == RangeCheck::Bytes && offset < u64::from(self.records) {
            return Err(STRADDLES);
        }
        match self.selects >> (u32::from(i) * SELECT_BITS) & SELECT_MASK {
            SELECT_ONE => Err(SELECTS_ONE),
            _ => Ok(0),
        }
    }
}

/// The structured buffer the descriptor `words` names for an indexed lane
/// load, or why not: [`DESCRIPTOR`] when it is not a buffer, then
/// [`SWIZZLED`], [`ADD_TID`] and [`OOB_MODE`].
pub fn indexed(words: [u32; 4]) -> Result<Indexed, Refusal> {
    let [low, high, records, format] = words;
    let stride = high >> STRIDE_SHIFT & STRIDE_BITS;
    if format & TYPE_BITS != 0 {
        return Err(DESCRIPTOR);
    }
    if high & SWIZZLE_ENABLE != 0 {
        return Err(SWIZZLED);
    }
    if format & ADD_TID_ENABLE != 0 {
        return Err(ADD_TID);
    }
    let check = match ((format & OOB_SELECT_BITS) >> OOB_SELECT_SHIFT, stride) {
        (OOB_SELECT_WITH_OFFSET, _) => RangeCheck::IndexAndOffset,
        (OOB_SELECT_STRUCTURED, _) => RangeCheck::Index,
        (OOB_SELECT_RAW, 0) => RangeCheck::Bytes,
        _ => return Err(OOB_MODE),
    };
    Ok(Indexed {
        base: u64::from(low) | u64::from(high & BASE_HIGH) << u32::BITS,
        stride,
        records,
        check,
        selects: format,
    })
}

/// The address of pointer pair `low`, `high`, or [`LOAD_POINTER`] when it
/// is not canonical.
pub fn pointer_base(low: u32, high: u32) -> Result<u64, Refusal> {
    if high > BASE_HIGH || u64::from(low) % DWORD_BYTES != 0 {
        return Err(LOAD_POINTER);
    }
    Ok(u64::from(low) | u64::from(high) << u32::BITS)
}

/// Where a scalar load's base address is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarBase {
    /// `s_buffer_load_dword`: the buffer descriptor from this SGPR.
    Descriptor(usize),
    /// `s_load_dword*`: the pointer pair from this SGPR.
    Pointer(usize),
}

/// An `s_buffer_load_dword` or `s_load_dword*`: what it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarLoad {
    /// The register written; for a pointer load, the first of `count`
    /// SGPRs.
    pub dst: Register,
    /// Dwords read: 1, 2, 4, 8 or 16.
    pub count: u8,
    /// Where the base address is.
    pub base: ScalarBase,
    /// The byte offset from the base.
    pub offset: u32,
    /// The SGPR whose value is added to `offset`, its two low bits
    /// dropped as the hardware drops them; `None` for `null`.
    pub soffset: Option<usize>,
}

impl ScalarLoad {
    /// The load of SMEM instruction `inst`, named `name`, or why it is not
    /// run: other scalar memory opcodes, `glc` and `dlc`, an offset
    /// register other than one SGPR, and a negative offset; for a pointer load also an offset that is not a
    /// multiple of 4, and a destination that is not `count` SGPRs.
    pub fn of(inst: &Instruction, name: &str) -> Result<ScalarLoad, Refusal> {
        let pointer = POINTER_LOADS.iter().find(|(n, _)| *n == name);
        let buffer = BUFFER_LOADS.iter().find(|(n, _)| *n == name);
        let (count, base_sgprs) = match (pointer, buffer) {
            (Some((_, count)), _) => (*count, POINTER_SGPRS),
            (None, Some((_, count))) => (*count, DESCRIPTOR_SGPRS),
            (None, None) => return Err(Refusal::Opcode),
        };
        let Modifiers::Smem { glc, dlc, offset } = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        for (set, name) in [(glc, "glc"), (dlc, "dlc")] {
            if set {
                return Err(Refusal::Modifier(name));
            }
        }
        let offset = u32::try_from(offset).map_err(|_| Refusal::Operand)?;
        let [dst, base, soffset] = inst.operands.as_slice() else {
            return Err(Refusal::Operand);
        };
        let null = Value::Special {
            reg: Special::Null,
            count: 1,
        };
        let soffset = match &soffset.value {
            value if *value == null => None,
            Value::Sgpr {
                first,
                count: 1,
                misaligned: false,
            } => Some(usize::from(*first)),
            _ => return Err(Refusal::Operand),
        };
        let Value::Sgpr {
            first,
            count: sgprs,
            misaligned,
        } = base.value
        else {
            return Err(Refusal::Operand);
        };
        if sgprs != base_sgprs {
            return Err(Refusal::Operand);
        }
        let first = first_sgpr(first, misaligned)?;
        let (dst, base) = if pointer.is_some() {
            if u64::from(offset) % DWORD_BYTES != 0 {
                return Err(Refusal::Operand);
            }
            (sgprs_written(dst, count)?, ScalarBase::Pointer(first))
        } else if count > 1 {
            (sgprs_written(dst, count)?, ScalarBase::Descriptor(first))
        } else {
            let (dst, wide) = Register::written(inst, dst)?;
            if wide {
                return Err(Refusal::Operand);
            }
            (dst, ScalarBase::Descriptor(first))
        };
        Ok(ScalarLoad {
            dst,
            count,
            base,
            offset,
            soffset,
        })
    }

    /// The byte offset from the base when the wave's SGPRs are `sgprs`.
    pub fn offset_in(&self, sgprs: &[u32]) -> u64 {
        let register = self
            .soffset
            .map_or(0, |s| sgprs[s] & !(DWORD_BYTES as u32 - 1));
        u64::from(self.offset) + u64::from(register)
    }

    /// The first of the SGPRs the load writes as a run: a pointer load's
    /// and a wide buffer load's. `None` when it writes its one dword
    /// through its operand, as `s_buffer_load_dword` does.
    pub fn run(&self) -> Option<usize> {
        match (self.base, self.dst) {
            (ScalarBase::Descriptor(_), _) if self.count == 1 => None,
            (_, Register::Sgpr(first)) => Some(first),
            _ => None,
        }
    }
}

/// The first of the `count` SGPRs `op` names, or why not: another register
/// or another number of them.
fn sgprs_written(op: &Operand, count: u8) -> Result<Register, Refusal> {
    match op.value {
        Value::Sgpr {
            first,
            count: named,
            misaligned,
        } if named == count => Ok(Register::Sgpr(first_sgpr(first, misaligned)?)),
        _ => Err(Refusal::Operand),
    }
}

/// The lane loads and the dwords each reads.
const LANE_LOADS: [(&str, u8); 4] = [
    ("buffer_load_dword", 1),
    ("buffer_load_dwordx2", 2),
    ("buffer_load_dwordx3", 3),
    ("buffer_load_dwordx4", 4),
];

/// A `buffer_load_dword` to `x4` with `offen`, `idxen` or both: what each
/// active lane reads and where it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneLoad {
    /// The first VGPR written.
    pub dst: u8,
    /// Dwords each lane reads, into `dst..dst + dwords`.
    pub dwords: u8,
    /// The VGPR holding each lane's record index (`idxen`).
    pub index_vgpr: Option<u8>,
    /// The VGPR holding each lane's byte offset (`offen`).
    pub offset_vgpr: Option<u8>,
    /// The descriptor's first SGPR.
    pub descriptor: usize,
    /// The instruction's own byte offset, added to each lane's.
    pub offset: u32,
}

impl LaneLoad {
    /// The load of MUBUF instruction `inst`, named `name`, or why it is not
    /// run: other opcodes (stores, bytes, shorts, formats), neither `offen`
    /// nor an index (`idxen`), the cache and LDS modifiers, and an SGPR
    /// offset (`soffset` other than 0).
    pub fn of(inst: &Instruction, name: &str) -> Result<LaneLoad, Refusal> {
        let Some((_, dwords)) = LANE_LOADS.iter().find(|(n, _)| *n == name) else {
            return Err(Refusal::Opcode);
        };
        let Modifiers::Buffer(m) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        for (set, name) in [
            (!m.offen && !m.idxen, "offen"),
            (m.glc, "glc"),
            (m.slc, "slc"),
            (m.dlc, "dlc"),
            (m.lds, "lds"),
            (m.tfe, "tfe"),
        ] {
            if set {
                return Err(Refusal::Modifier(name));
            }
        }
        let [data, address, base, soffset] = inst.operands.as_slice() else {
            return Err(Refusal::Operand);
        };
        let Value::Vgpr { first: dst, count } = data.value else {
            return Err(Refusal::Operand);
        };
        if count != *dwords || soffset.value != Value::InlineInt(0) {
            return Err(Refusal::Operand);
        }
        let Value::Sgpr {
            first,
            count: 4,
            misaligned,
        } = base.value
        else {
            return Err(Refusal::Operand);
        };
        // The index is in the first address VGPR and the offset in the
        // last (the RDNA ISA guide's "Address VGPRs").
        let Value::Vgpr {
            first: vaddr,
            count: vaddrs,
        } = address.value
        else {
            return Err(Refusal::Operand);
        };
        if vaddrs != u8::from(m.offen) + u8::from(m.idxen) {
            return Err(Refusal::Operand);
        }
        Ok(LaneLoad {
            dst,
            dwords: *dwords,
            index_vgpr: m.idxen.then_some(vaddr),
            offset_vgpr: m.offen.then_some(vaddr + u8::from(m.idxen)),
            descriptor: first_sgpr(first, misaligned)?,
            offset: u32::from(m.offset),
        })
    }
}

impl Wave64 {
    /// A MUBUF instruction. With no lane active nothing is read, the
    /// descriptor included; otherwise every active lane's dwords must be
    /// given before any is written, so a refused load writes nothing.
    pub(crate) fn lane_memory(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let load = LaneLoad::of(inst, name)?;
        if self.exec == 0 {
            return Ok(());
        }
        let words = std::array::from_fn(|i| self.sgprs[load.descriptor + i]);
        let exec = self.exec;
        let mut read = Vec::new();
        let at = |wave: &Wave64, lane| {
            let offset = load.offset_vgpr.map_or(0, |reg| wave.vgpr(reg, lane));
            u64::from(offset) + u64::from(load.offset)
        };
        if let Some(index_vgpr) = load.index_vgpr {
            let buffer = indexed(words)?;
            for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                let index = self.vgpr(index_vgpr, lane);
                for i in 0..load.dwords {
                    let offset = at(self, lane) + u64::from(i) * DWORD_BYTES;
                    let value = if buffer.out_of_range(index, offset) {
                        buffer.out_of_range_dword(offset, i)?
                    } else {
                        let address = buffer.address(index, offset);
                        self.memory.dword(address).ok_or(NOT_GIVEN)?
                    };
                    read.push((load.dst + i, lane, value));
                }
            }
        } else {
            let buffer = descriptor(words)?;
            for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                for i in 0..load.dwords {
                    let address = buffer.dword_at(at(self, lane) + u64::from(i) * DWORD_BYTES)?;
                    let value = self.memory.dword(address).ok_or(NOT_GIVEN)?;
                    read.push((load.dst + i, lane, value));
                }
            }
        }
        for (reg, lane, value) in read {
            self.set_vgpr(reg, lane, value);
        }
        Ok(())
    }

    /// An SMEM instruction: every dword is read before any is written, so
    /// a refused load writes nothing. EXEC is not looked at.
    pub(crate) fn scalar_memory(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let load = ScalarLoad::of(inst, name)?;
        let buffer = match load.base {
            ScalarBase::Descriptor(first) => {
                scalar_descriptor(std::array::from_fn(|i| self.sgprs[first + i]))?
            }
            ScalarBase::Pointer(first) => Buffer {
                base: pointer_base(self.sgprs[first], self.sgprs[first + 1])?,
                bound: None,
            },
        };
        let offset = load.offset_in(&self.sgprs);
        let read = (0..u64::from(load.count))
            .map(|i| {
                let address = buffer.dword_at(offset + i * DWORD_BYTES)?;
                self.memory.dword(address).ok_or(NOT_GIVEN)
            })
            .collect::<Result<Vec<u32>, Refusal>>()?;
        match load.run() {
            Some(first) => self.store_sgprs(first, &read),
            None => {
                let [dst, ..] = inst.operands.as_slice() else {
                    return Err(Refusal::Operand);
                };
                self.write(inst, dst, u64::from(read[0]))?;
            }
        }
        Ok(())
    }
}
