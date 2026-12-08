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
//! storage buffer for gfx10). A lane read past the bound is refused, not
//! read as 0: what the console returns there is not established (a scalar
//! load's is read as 0, below). How the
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
//! name. A lane load in the plain form (neither `offen` nor `idxen`)
//! reads no address VGPR: every active lane reads at the instruction's own
//! offset, range-checked as any load without `idxen`, as the writes place
//! it ([`store`](crate::store)). A lane load refuses an SGPR offset, which
//! the writes run ([`soffset_place`]).
//!
//! A lane access without `idxen` through a descriptor of neither raw shape
//! (a host view's structured or typed record, which has a stride and its
//! elements as the records) reads record 0 by the same rules: with `idxen`
//! off the hardware's index is 0, so the address is the base plus the
//! offset, range-checked by the descriptor's `OOB_SELECT` ([`lane_buffer`]).
//! Under `OOB_SELECT` 1 that is record 0 against `num_records` alone,
//! whatever the offset.
//!
//! A typed load (`buffer_load_format_x` to `xyzw`, and the MTBUF
//! `tbuffer_load_format_x` to `xyzw`) reads one element a lane in the
//! format word 3 names, or for MTBUF the instruction's own format field
//! (the machine-readable ISA specification's descriptions of the two), by
//! the gfx10 unified numbering llvm-mc prints for gfx1030
//! ([`TYPED_FORMATS`]): 8-, 16- and 32-bit channels, one to four, as
//! UNORM, SNORM, UINT, SINT or FLOAT. Each channel is made a dword by the
//! Direct3D 11.3 functional specification's integer conversions (§3.2.3,
//! which asks for the exact quotient) and its float16 widening (§3.1.5,
//! §3.2.2: a subnormal half float becomes a normal single float); a
//! 32-bit channel is kept as it is (recalled, not read: the format names
//! no conversion). The descriptor's channel selects (`DST_SEL_X..W`) then
//! give each result dword: 0, 1 (1.0 for a float or normalized format) or
//! one of the element's channels. The descriptor shapes, the range checks
//! and their refusals are those of the dword loads, applied to the whole
//! element. Refused by name: another format ([`FORMAT`]); a select that is
//! reserved or names a channel the format lacks ([`SELECT`]); an element
//! not aligned to its channel size ([`UNALIGNED`]), or that straddles the
//! stride or `num_records` it is checked against ([`ELEMENT_STRADDLES`]);
//! and a 16-bit float NaN, whose widened payload is not established
//! ([`HALF_NAN`]).
//!
//! A scalar load reads through either such a descriptor
//! (`s_buffer_load_dword` to `s_buffer_load_dwordx16`) or a pointer in an SGPR pair (`s_load_dword`
//! to `s_load_dwordx16`). Only a canonical pointer is read: its upper 16
//! bits clear, as the descriptor's base has them, and dword-aligned.
//! Every dword is read before any is written, so a refused load writes
//! nothing. A dword of a load through a descriptor that lies wholly at or
//! past the bound reads 0, and no address is formed for it: the RDNA 2
//! ISA guide's §7.5 says only that the read "is not performed" for such
//! a dword, checked per dword; the RDNA3 and RDNA4 guides' §8.4.1 say an
//! out-of-range dword returns zero (docs/shader-draw-form.md §12.4 step
//! 32). Each such dword is counted ([`Wave64::past_bound_zeroed`]). A
//! scalar load names each cause of a dword not read on its own, so that
//! a stop says which: one that straddles its descriptor's bound or lies
//! past 4 GiB ([`SCALAR_PAST_BOUND`]), at an address that is not
//! dword-aligned ([`SCALAR_UNALIGNED`]), or in no memory the wave was
//! given ([`NOT_GIVEN`]). Each dword is checked in order, the bound first.

use crate::access::{first_sgpr, Register};
use crate::store::LaneWrite;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{Buffer as BufferModifiers, Instruction, Modifiers, Operand, Special, Value};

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

/// Word 3's fields. A channel select (`DST_SEL_*`) of the element's
/// first channel; the next three name the others.
pub const SELECT_X: u32 = 4;
const SELECT_Y: u32 = 5;
const SELECT_Z: u32 = 6;
const SELECT_W: u32 = 7;
/// Bits of each channel select (`DST_SEL_*`), from bit 0.
pub const SELECT_BITS: u32 = 3;
/// Where word 3's format (`FORMAT`, bits 18:12) starts.
pub const FORMAT_SHIFT: u32 = 12;
/// Word 3's format bits, above [`FORMAT_SHIFT`]; also the MTBUF field's.
pub const FORMAT_BITS: u32 = 0x7f;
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
/// A channel select (`DST_SEL_*`) of constant 0.
pub const SELECT_ZERO: u32 = 0;
/// Channels a descriptor selects.
const SELECTS: u32 = 4;
/// Word 3's bits a typed load reads as its own rather than as the
/// descriptor's shape: the channel selects and the format.
pub const TYPED_FIELDS: u32 = ((1 << (SELECTS * SELECT_BITS)) - 1) | (FORMAT_BITS << FORMAT_SHIFT);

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

/// What it gives a scalar load through a descriptor of a dword that
/// straddles the descriptor's bound, or lies at or past 4 GiB of offset.
/// Told apart from [`NOT_GIVEN`] so that a stop says which. A dword wholly
/// past the bound reads 0 (docs/shader-draw-form.md §12.4 step 32); for
/// one that straddles a bound not a multiple of 4 the guides disagree,
/// and whether the console wraps a 32-bit offset sum is not stated.
pub const SCALAR_PAST_BOUND: Refusal = Refusal::Unestablished(
    "a scalar load of a dword that straddles its descriptor's bound or lies past 4 GiB",
);
/// What it gives a scalar load from an address that is not dword-aligned:
/// [`NOT_GIVEN`]'s other cause, told apart for a scalar load.
pub const SCALAR_UNALIGNED: Refusal =
    Refusal::Unestablished("a scalar load from an address that is not dword-aligned");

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

/// What it gives a typed load of a format it does not read: scaled,
/// packed, invalid or past the table.
pub const FORMAT: Refusal = Refusal::Unestablished(
    "a typed buffer format other than 8-, 16- or 32-bit UNORM, SNORM, UINT, SINT or FLOAT channels",
);
/// What it gives a typed load whose channel select is reserved (2 or 3) or
/// names a channel its format lacks, for a dword it writes.
pub const SELECT: Refusal = Refusal::Unestablished(
    "a typed load's channel select that is reserved or names a missing channel",
);
/// What it gives a typed element whose address is not a multiple of its
/// channel size.
pub const UNALIGNED: Refusal =
    Refusal::Unestablished("a typed element not aligned to its channel size");
/// What it gives an indexed typed element that starts inside the stride
/// (`OOB_SELECT` 0) or below `num_records` bytes (3) and ends past it.
pub const ELEMENT_STRADDLES: Refusal =
    Refusal::Unestablished("a typed element that straddles its stride or num_records");
/// What it gives a 16-bit float channel that is a NaN: the specification
/// asks for a NaN, not which.
pub const HALF_NAN: Refusal = Refusal::Unestablished("a 16-bit float NaN widened by a typed load");
/// What it gives a typed store of a dword its format does not hold
/// exactly: one a typed load of no channel bits gives back. How the
/// console rounds, clamps or wraps such a value is not established.
pub const STORE_VALUE: Refusal =
    Refusal::Unestablished("a typed store of a value its format does not hold exactly");

/// How a typed load makes a channel's bits a dword (D3D11.3 §3.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    /// `c / (2^n - 1)`, as a single float.
    Unorm,
    /// `c / (2^(n-1) - 1)`, as a single float; the most negative `-1.0`.
    Snorm,
    /// Zero-extended.
    Uint,
    /// Sign-extended.
    Sint,
    /// A single float: a 32-bit channel as it is, a 16-bit one widened.
    Float,
}

/// A format a typed load reads: `channels` channels of `bytes` each, the
/// first at the element's first byte, each read as `number`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Typed {
    /// Bytes of a channel: 1, 2 or 4.
    pub bytes: u8,
    /// Channels of an element: 1 to 4.
    pub channels: u8,
    /// How each is made a dword.
    pub number: Number,
}

const fn typed(bytes: u8, channels: u8, number: Number) -> Typed {
    Typed {
        bytes,
        channels,
        number,
    }
}

/// The formats a typed load reads, by their gfx10 unified number (the
/// `BUF_FMT_*` names llvm-mc prints for gfx1030, `anaconda_rdna`'s table;
/// 1 is `8_UNORM`, which llvm-mc leaves unprinted as MTBUF's default).
pub const TYPED_FORMATS: [(u32, Typed); 39] = [
    (1, typed(1, 1, Number::Unorm)),
    (2, typed(1, 1, Number::Snorm)),
    (5, typed(1, 1, Number::Uint)),
    (6, typed(1, 1, Number::Sint)),
    (7, typed(2, 1, Number::Unorm)),
    (8, typed(2, 1, Number::Snorm)),
    (11, typed(2, 1, Number::Uint)),
    (12, typed(2, 1, Number::Sint)),
    (13, typed(2, 1, Number::Float)),
    (14, typed(1, 2, Number::Unorm)),
    (15, typed(1, 2, Number::Snorm)),
    (18, typed(1, 2, Number::Uint)),
    (19, typed(1, 2, Number::Sint)),
    (20, typed(4, 1, Number::Uint)),
    (21, typed(4, 1, Number::Sint)),
    (22, typed(4, 1, Number::Float)),
    (23, typed(2, 2, Number::Unorm)),
    (24, typed(2, 2, Number::Snorm)),
    (27, typed(2, 2, Number::Uint)),
    (28, typed(2, 2, Number::Sint)),
    (29, typed(2, 2, Number::Float)),
    (56, typed(1, 4, Number::Unorm)),
    (57, typed(1, 4, Number::Snorm)),
    (60, typed(1, 4, Number::Uint)),
    (61, typed(1, 4, Number::Sint)),
    (62, typed(4, 2, Number::Uint)),
    (63, typed(4, 2, Number::Sint)),
    (64, typed(4, 2, Number::Float)),
    (65, typed(2, 4, Number::Unorm)),
    (66, typed(2, 4, Number::Snorm)),
    (69, typed(2, 4, Number::Uint)),
    (70, typed(2, 4, Number::Sint)),
    (71, typed(2, 4, Number::Float)),
    (72, typed(4, 3, Number::Uint)),
    (73, typed(4, 3, Number::Sint)),
    (74, typed(4, 3, Number::Float)),
    (75, typed(4, 4, Number::Uint)),
    (76, typed(4, 4, Number::Sint)),
    (77, typed(4, 4, Number::Float)),
];

/// A half float's sign bit.
const HALF_SIGN: u32 = 0x8000;
/// A half float's fraction bits.
const HALF_FRACTION_BITS: u32 = 10;
/// A half float's exponent field, all ones for an infinity or NaN.
const HALF_EXPONENT: u32 = 0x1f;
/// A half float's exponent bias plus its fraction bits: a normal half
/// float is its significand times 2 to its exponent field less this.
const HALF_SCALE: i32 = 25;
/// The power of 2 a subnormal half float's fraction counts.
const HALF_SUBNORMAL_SCALE: i32 = -24;

impl Typed {
    /// The format numbered `format`, or [`FORMAT`].
    pub fn of(format: u32) -> Result<Typed, Refusal> {
        TYPED_FORMATS
            .iter()
            .find(|(number, _)| *number == format)
            .map(|(_, typed)| *typed)
            .ok_or(FORMAT)
    }

    /// Bytes of an element.
    pub fn element_bytes(&self) -> u64 {
        u64::from(self.bytes) * u64::from(self.channels)
    }

    /// What a channel select of 1 gives: 1.0 for a float or normalized
    /// format, else 1.
    pub fn one(&self) -> u32 {
        match self.number {
            Number::Uint | Number::Sint => 1,
            Number::Unorm | Number::Snorm | Number::Float => 1.0f32.to_bits(),
        }
    }

    /// The dword channel bits `raw` (its low `bytes` bytes) give, or
    /// [`HALF_NAN`].
    pub fn channel(&self, raw: u32) -> Result<u32, Refusal> {
        let bits = u32::from(self.bytes) * u8::BITS;
        let sign = 1u32 << (bits - 1);
        let signed = (raw ^ sign).wrapping_sub(sign);
        Ok(match self.number {
            Number::Uint => raw,
            Number::Sint => signed,
            Number::Float if bits == u32::BITS => raw,
            Number::Float => widened_half(raw)?,
            Number::Unorm => quotient(f64::from(raw), u32::MAX >> (u32::BITS - bits)),
            Number::Snorm => quotient(f64::from(signed as i32), sign - 1),
        })
    }

    /// The channel bits a typed store writes for dword `value`: the bits
    /// whose [`channel`](Typed::channel) is `value`, or [`STORE_VALUE`]
    /// when no bits are. A value the format holds exactly is the nearest
    /// bits' by any rounding, and the only one taken; which is written
    /// for any other is not established. A normalized format's -0.0 is
    /// refused, as its bits read +0.0.
    pub fn stored(&self, value: u32) -> Result<u32, Refusal> {
        let bits = u32::from(self.bytes) * u8::BITS;
        let mask = u32::MAX >> (u32::BITS - bits);
        let float = f64::from(f32::from_bits(value));
        let candidate = match self.number {
            _ if bits == u32::BITS => value,
            Number::Uint | Number::Sint => value & mask,
            Number::Unorm => nearest(float, mask, 0.0),
            Number::Snorm => nearest(float, mask >> 1, -1.0) & mask,
            Number::Float => half_candidate(value),
        };
        match self.channel(candidate) {
            Ok(read) if read == value => Ok(candidate),
            _ => Err(STORE_VALUE),
        }
    }

    /// Checks the channel selects of word 3 `format` for the first `count`
    /// dwords a load writes: [`SELECT`] for a reserved one or one past the
    /// format's channels.
    pub fn check_selects(&self, format: u32, count: u8) -> Result<(), Refusal> {
        for select in selects(format, count) {
            let named = select.checked_sub(SELECT_X);
            match select {
                SELECT_ZERO | SELECT_ONE => {}
                _ if named.is_some_and(|c| c < u32::from(self.channels)) => {}
                _ => return Err(SELECT),
            }
        }
        Ok(())
    }

    /// What checked channel select `select` gives of the element's
    /// `channels`.
    pub fn selected(&self, select: u32, channels: &[u32; 4]) -> u32 {
        match select {
            SELECT_ZERO => 0,
            SELECT_ONE => self.one(),
            _ => channels[(select - SELECT_X) as usize],
        }
    }
}

/// The channel selects of word 3 `format` for the first `count` dwords.
pub fn selects(format: u32, count: u8) -> impl Iterator<Item = u32> {
    (0..u32::from(count)).map(move |j| format >> (j * SELECT_BITS) & SELECT_MASK)
}

/// `c / max` as a single float's bits, -1.0 at the least: the exact
/// quotient rounded once. Its binary digits repeat with a period of at
/// most 16, so its double never lies on a single float's tie and the
/// second rounding gives the first's.
fn quotient(c: f64, max: u32) -> u32 {
    ((c / f64::from(max)).max(-1.0) as f32).to_bits()
}

/// The integer nearest `float * max`, at least `low * max` and at most
/// `max`, as a dword's bits (0 for a NaN).
fn nearest(float: f64, max: u32, low: f64) -> u32 {
    let max = f64::from(max);
    (float * max).round().clamp(low * max, max) as i32 as u32
}

/// A single float's fraction bits.
const SINGLE_FRACTION_BITS: u32 = 23;
/// A single float's exponent field.
const SINGLE_EXPONENT: u32 = 0xff;
/// A single float's exponent field less a half float's, for one value.
const HALF_TO_SINGLE_BIAS: u32 = 112;

/// The half float whose bits [`widened_half`] makes single float `value`,
/// when one does: the fraction cut to a half's, a magnitude past the
/// largest half an infinity, and one below the smallest normal half the
/// subnormal its magnitude times 2^24 cuts to. [`Typed::stored`] keeps it
/// only when it widens back to `value`.
fn half_candidate(value: u32) -> u32 {
    let sign = value >> HALF_DWORD_BITS & HALF_SIGN;
    let field =
        (value >> SINGLE_FRACTION_BITS & SINGLE_EXPONENT).saturating_sub(HALF_TO_SINGLE_BIAS);
    let magnitude = f32::from_bits(value).abs();
    sign | match field {
        0 => (magnitude * 2f32.powi(-HALF_SUBNORMAL_SCALE)) as u32,
        field if field >= HALF_EXPONENT => HALF_EXPONENT << HALF_FRACTION_BITS,
        field => {
            let fraction = (value & ((1 << SINGLE_FRACTION_BITS) - 1))
                >> (SINGLE_FRACTION_BITS - HALF_FRACTION_BITS);
            field << HALF_FRACTION_BITS | fraction
        }
    }
}

/// Bits in half a dword.
const HALF_DWORD_BITS: u32 = 16;

/// The single float of half float `raw`, or [`HALF_NAN`]. Every half float
/// is a single float, so each product is exact.
fn widened_half(raw: u32) -> Result<u32, Refusal> {
    let exponent = raw >> HALF_FRACTION_BITS & HALF_EXPONENT;
    let fraction = raw & ((1 << HALF_FRACTION_BITS) - 1);
    let magnitude = match exponent {
        HALF_EXPONENT if fraction != 0 => return Err(HALF_NAN),
        HALF_EXPONENT => f32::INFINITY,
        0 => fraction as f32 * 2f32.powi(HALF_SUBNORMAL_SCALE),
        _ => (fraction | 1 << HALF_FRACTION_BITS) as f32 * 2f32.powi(exponent as i32 - HALF_SCALE),
    };
    let value = if raw & HALF_SIGN != 0 {
        -magnitude
    } else {
        magnitude
    };
    Ok(value.to_bits())
}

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
        self.dwords.get(self.index(address)?).copied()
    }

    /// Writes `value` to the dword at `address`, read as [`dword`]
    /// reads it; `None`, writing nothing, when that dword is not given.
    /// Whether a wave may write is the wave's (`Wave64::writable`).
    ///
    /// [`dword`]: Memory::dword
    pub fn set_dword(&mut self, address: u64, value: u32) -> Option<()> {
        let index = self.index(address)?;
        *self.dwords.get_mut(index)? = value;
        Some(())
    }

    /// The number of the dword at `address`, when it is dword-aligned and
    /// at or after the base.
    fn index(&self, address: u64) -> Option<usize> {
        let offset = widened(address, self.base).checked_sub(self.base)?;
        if offset % DWORD_BYTES != 0 {
            return None;
        }
        usize::try_from(offset / DWORD_BYTES).ok()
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
        self.bytes_at(at, DWORD_BYTES)
    }

    /// The address of the `bytes` bytes at byte `at` of the buffer, or
    /// [`NOT_GIVEN`] when they do not lie wholly within the bound.
    pub fn bytes_at(&self, at: u64, bytes: u64) -> Result<u64, Refusal> {
        let inside = match self.bound {
            None => true,
            Some(bound) => at
                .checked_add(bytes)
                .is_some_and(|end| end <= u64::from(bound)),
        };
        if inside {
            Ok(self.base + at)
        } else {
            Err(NOT_GIVEN)
        }
    }

    /// The address of the dword at byte `at` a scalar load reads, or
    /// `None` when the dword lies wholly at or past the bound: it reads 0
    /// and no address is formed (§12.4 step 32). A dword that straddles
    /// the bound, or one at or past 4 GiB, is [`SCALAR_PAST_BOUND`].
    pub fn scalar_dword_at(&self, at: u64) -> Result<Option<u64>, Refusal> {
        match self.bound {
            None => Ok(Some(self.base + at)),
            // Whether the console wraps a 32-bit offset sum is not stated.
            Some(_) if at > u64::from(u32::MAX) => Err(SCALAR_PAST_BOUND),
            Some(bound) if at >= u64::from(bound) => Ok(None),
            Some(_) => self.dword_at(at).map(Some).map_err(|_| SCALAR_PAST_BOUND),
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

/// The buffer the descriptor `words` names for a typed lane load: as
/// [`descriptor`], whatever its channel selects and format.
pub fn typed_descriptor(words: [u32; 4]) -> Result<Buffer, Refusal> {
    let [low, high, records, format] = words;
    descriptor([
        low,
        high,
        records,
        format & !TYPED_FIELDS | RAW_DWORDS & TYPED_FIELDS,
    ])
}

/// What a lane access reaches through a descriptor: one of the two raw
/// shapes ([`descriptor`], [`typed_descriptor`]), or a structured buffer
/// ([`indexed`]) whose record each lane names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneBuffer {
    /// A raw shape, read without `idxen`: bytes from the base.
    Raw(Buffer),
    /// A structured buffer: with `idxen` each lane's record, without it
    /// record 0.
    Record(Indexed),
}

/// What a lane access with `idxen` (`indexed_access`) or without reaches
/// through the descriptor `words`, or why not. Without `idxen` a raw shape
/// (`raw`: [`descriptor`] or [`typed_descriptor`]) is read as before; any
/// other descriptor is read as [`indexed`] reads it, at record 0, as the
/// hardware reads one: with `idxen` off the index is 0, so the address is
/// the base plus the offset and the range check is the descriptor's
/// `OOB_SELECT`'s (the RDNA 1.0 ISA guide's §8.1.3 and §8.1.5.1). So
/// `OOB_SELECT` 1 checks only record 0 against `num_records`, 0 also the
/// offset against the stride, and 3 with a stride stays refused
/// ([`OOB_MODE`]).
pub fn lane_buffer(
    words: [u32; 4],
    indexed_access: bool,
    raw: fn([u32; 4]) -> Result<Buffer, Refusal>,
) -> Result<LaneBuffer, Refusal> {
    match raw(words) {
        Ok(buffer) if !indexed_access => Ok(LaneBuffer::Raw(buffer)),
        _ => Ok(LaneBuffer::Record(indexed(words)?)),
    }
}

impl LaneBuffer {
    /// Where the dword at byte `offset` of record `index` lands: a raw
    /// shape's ([`Buffer::dword_at`], whatever the index) or
    /// [`Indexed::dword`].
    pub fn dword(&self, index: u32, offset: u64) -> Result<Option<u64>, Refusal> {
        match self {
            LaneBuffer::Raw(buffer) => buffer.dword_at(offset).map(Some),
            LaneBuffer::Record(buffer) => buffer.dword(index, offset),
        }
    }

    /// Where the typed element of `bytes` at byte `offset` of record
    /// `index` lands: a raw shape's ([`Buffer::bytes_at`]) or
    /// [`Indexed::element`].
    pub fn element(&self, index: u32, offset: u64, bytes: u64) -> Result<Option<u64>, Refusal> {
        match self {
            LaneBuffer::Raw(buffer) => buffer.bytes_at(offset, bytes).map(Some),
            LaneBuffer::Record(buffer) => buffer.element(index, offset, bytes),
        }
    }

    /// What out-of-range dword `i` of a load reads
    /// ([`Indexed::out_of_range_dword`]); a raw shape refuses a dword
    /// past its bound instead ([`NOT_GIVEN`]), so it has none.
    pub fn out_of_range_dword(&self, i: u8) -> Result<u32, Refusal> {
        match self {
            LaneBuffer::Raw(_) => Err(NOT_GIVEN),
            LaneBuffer::Record(buffer) => buffer.out_of_range_dword(i),
        }
    }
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
    /// Whether the `bytes` bytes at byte `offset` of record `index` are
    /// out of range.
    pub fn out_of_range(&self, index: u32, offset: u64, bytes: u64) -> bool {
        match self.check {
            RangeCheck::IndexAndOffset => index >= self.records || offset >= u64::from(self.stride),
            RangeCheck::Index => index >= self.records,
            RangeCheck::Bytes => offset + bytes > u64::from(self.records),
        }
    }

    /// The address of a typed element of `bytes` at byte `offset` of
    /// record `index`, `None` when it is out of range, or
    /// [`ELEMENT_STRADDLES`] when it starts in range by the bound its mode
    /// checks and ends past it.
    pub fn element(&self, index: u32, offset: u64, bytes: u64) -> Result<Option<u64>, Refusal> {
        let out = self.out_of_range(index, offset, bytes);
        let straddles = match self.check {
            RangeCheck::IndexAndOffset => !out && offset + bytes > u64::from(self.stride),
            RangeCheck::Index => false,
            RangeCheck::Bytes => out && offset < u64::from(self.records),
        };
        if straddles {
            return Err(ELEMENT_STRADDLES);
        }
        Ok((!out).then(|| self.address(index, offset)))
    }

    /// The address of byte `offset` of record `index`.
    pub fn address(&self, index: u32, offset: u64) -> u64 {
        self.base + u64::from(index) * u64::from(self.stride) + offset
    }

    /// The address of the dword at byte `offset` of record `index`, `None`
    /// when it is out of range, or [`STRADDLES`] when it is out of range
    /// but starts below `num_records` bytes (mode 3). A load and a write
    /// both place a dword by this.
    pub fn dword(&self, index: u32, offset: u64) -> Result<Option<u64>, Refusal> {
        if !self.out_of_range(index, offset, DWORD_BYTES) {
            return Ok(Some(self.address(index, offset)));
        }
        if self.check == RangeCheck::Bytes && offset < u64::from(self.records) {
            return Err(STRADDLES);
        }
        Ok(None)
    }

    /// What out-of-range dword `i` of a load reads: 0, or
    /// [`SELECTS_ONE`] when its channel select is 1.
    pub fn out_of_range_dword(&self, i: u8) -> Result<u32, Refusal> {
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

/// What it gives a lane access with an SGPR offset whose place depends on
/// whether the range check counts that offset. The ISA guide's MUBUF
/// address is the base plus the SGPR offset plus the buffer offset
/// (instruction, offset VGPR, index times stride); whether its range
/// checking (§8.1.5.1) reads the SGPR offset is recalled from the guides
/// both ways, not read, so a place where it matters is refused.
pub const SOFFSET_RANGE: Refusal =
    Refusal::Unestablished("a range check that depends on whether it counts the SGPR offset");

/// Where `place` puts the bytes at byte `at` with the SGPR offset
/// `soffset` added: `place(at + soffset)`, when `place(at)` moved by
/// `soffset` gives the same (both in range, both out, or both refused
/// alike), else [`SOFFSET_RANGE`]. The address the offset adds to is the
/// guide's whichever check is right; only the range decides.
pub fn soffset_place(
    soffset: u32,
    at: u64,
    place: impl Fn(u64) -> Result<Option<u64>, Refusal>,
) -> Result<Option<u64>, Refusal> {
    let soffset = u64::from(soffset);
    let counted = place(at + soffset);
    let uncounted = place(at).map(|address| address.map(|a| a + soffset));
    if soffset != 0 && uncounted != counted {
        return Err(SOFFSET_RANGE);
    }
    counted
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
/// The typed lane loads, MUBUF and MTBUF, and the dwords each writes.
const TYPED_LOADS: [(&str, u8); 8] = [
    ("buffer_load_format_x", 1),
    ("buffer_load_format_xy", 2),
    ("buffer_load_format_xyz", 3),
    ("buffer_load_format_xyzw", 4),
    ("tbuffer_load_format_x", 1),
    ("tbuffer_load_format_xy", 2),
    ("tbuffer_load_format_xyz", 3),
    ("tbuffer_load_format_xyzw", 4),
];

/// Where a typed load's format comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedFrom {
    /// `buffer_load_format_*`: word 3 of the descriptor.
    Descriptor,
    /// `tbuffer_load_format_*`: the instruction's field, which overrides
    /// the descriptor's.
    Instruction(Typed),
}

/// A `buffer_load_dword` to `x4`, or a typed load, with `offen`, `idxen`,
/// both or neither: what each active lane reads and where it goes.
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
    /// For a typed load, where its format comes from; `None` for a dword
    /// load.
    pub typed: Option<TypedFrom>,
}

impl LaneLoad {
    /// The load of MUBUF or MTBUF instruction `inst`, named `name`, or why
    /// it is not run: other opcodes (stores, bytes, shorts, half-float
    /// results), the cache and LDS modifiers, an SGPR offset (`soffset`
    /// other than 0), and an MTBUF format not read ([`FORMAT`]). With
    /// neither `offen` nor `idxen` no address VGPR is read: each lane's
    /// offset is the instruction's and its index 0.
    pub fn of(inst: &Instruction, name: &str) -> Result<LaneLoad, Refusal> {
        let named = |loads: &[(&str, u8)]| loads.iter().find(|(n, _)| *n == name).map(|(_, d)| *d);
        let (dwords, typed) = match (named(&LANE_LOADS), named(&TYPED_LOADS)) {
            (Some(dwords), _) => (dwords, false),
            (None, Some(dwords)) => (dwords, true),
            (None, None) => return Err(Refusal::Opcode),
        };
        let Modifiers::Buffer(m) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let place = LanePlace::of(inst, &m, dwords, false)?;
        // An SGPR offset is run for writes only (`store`); its range rule
        // for a load is not established.
        if place.soffset.is_some() {
            return Err(Refusal::Operand);
        }
        let typed = match (typed, m.format) {
            (false, _) => None,
            (true, None) => Some(TypedFrom::Descriptor),
            (true, Some(format)) => Some(TypedFrom::Instruction(Typed::of(u32::from(format))?)),
        };
        Ok(LaneLoad {
            dst: place.data,
            dwords,
            index_vgpr: place.index_vgpr,
            offset_vgpr: place.offset_vgpr,
            descriptor: place.descriptor,
            offset: place.offset,
            typed,
        })
    }
}

/// What a lane buffer instruction's operands name: its data VGPRs and
/// what each lane addresses. The loads and the writes
/// ([`store`](crate::store)) both read it, so the two cannot differ on
/// where an address lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePlace {
    /// The first data VGPR: what a load writes, a store or an atomic
    /// reads, and an atomic returns to.
    pub data: u8,
    /// The VGPR holding each lane's record index (`idxen`).
    pub index_vgpr: Option<u8>,
    /// The VGPR holding each lane's byte offset (`offen`).
    pub offset_vgpr: Option<u8>,
    /// The descriptor's first SGPR.
    pub descriptor: usize,
    /// The instruction's own byte offset, added to each lane's.
    pub offset: u32,
    /// The SGPR whose byte offset every lane adds (`soffset`), `None` for
    /// the constant 0.
    pub soffset: Option<usize>,
}

impl LanePlace {
    /// The place of MUBUF or MTBUF instruction `inst`, with modifiers `m`
    /// and `dwords` data VGPRs, or why it is not run: `glc` unless
    /// `takes_glc` (an atomic's return), the other cache and LDS
    /// modifiers, an offset (`soffset`) other than one SGPR or 0, and data
    /// that is not `dwords` VGPRs. With neither `offen` nor `idxen` (the
    /// plain form) no address VGPR is read: a lane's offset is the
    /// instruction's alone.
    pub fn of(
        inst: &Instruction,
        m: &BufferModifiers,
        dwords: u8,
        takes_glc: bool,
    ) -> Result<LanePlace, Refusal> {
        for (set, name) in [
            (m.glc && !takes_glc, "glc"),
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
        let Value::Vgpr { first: data, count } = data.value else {
            return Err(Refusal::Operand);
        };
        if count != dwords {
            return Err(Refusal::Operand);
        }
        let soffset = match soffset.value {
            Value::InlineInt(0) => None,
            Value::Sgpr {
                first,
                count: 1,
                misaligned,
            } => Some(first_sgpr(first, misaligned)?),
            _ => return Err(Refusal::Operand),
        };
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
        let (vaddr, vaddrs) = match address.value {
            Value::Vgpr { first, count } => (first, count),
            Value::Off => (0, 0),
            _ => return Err(Refusal::Operand),
        };
        if vaddrs != u8::from(m.offen) + u8::from(m.idxen) {
            return Err(Refusal::Operand);
        }
        Ok(LanePlace {
            data,
            index_vgpr: m.idxen.then_some(vaddr),
            offset_vgpr: m.offen.then_some(vaddr + u8::from(m.idxen)),
            descriptor: first_sgpr(first, misaligned)?,
            offset: u32::from(m.offset),
            soffset,
        })
    }
}

impl Wave64 {
    /// A MUBUF or MTBUF instruction: a write ([`store`](crate::store)), or a
    /// load. With no lane active a load reads nothing,
    /// the descriptor included; otherwise every active lane's dwords must
    /// be given before any is written, so a refused load writes nothing.
    pub(crate) fn lane_memory(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        match LaneWrite::of(inst, name) {
            Ok(write) => return self.lane_write(&write),
            Err(Refusal::Opcode) => {}
            Err(refusal) => return Err(refusal),
        }
        let load = LaneLoad::of(inst, name)?;
        if self.exec == 0 {
            return Ok(());
        }
        let words = std::array::from_fn(|i| self.sgprs[load.descriptor + i]);
        let exec = self.exec;
        let mut read = Vec::new();
        let at = |wave: &Wave64, lane| wave.lane_offset(load.offset_vgpr, load.offset, lane);
        if let Some(from) = load.typed {
            read = self.typed_read(&load, from, words)?;
        } else {
            let buffer = lane_buffer(words, load.index_vgpr.is_some(), descriptor)?;
            for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                let index = self.lane_index(load.index_vgpr, lane);
                for i in 0..load.dwords {
                    let offset = at(self, lane) + u64::from(i) * DWORD_BYTES;
                    let value = match buffer.dword(index, offset)? {
                        None => buffer.out_of_range_dword(i)?,
                        Some(address) => self.memory.dword(address).ok_or(NOT_GIVEN)?,
                    };
                    read.push((load.dst + i, lane, value));
                }
            }
        }
        for (reg, lane, value) in read {
            self.set_vgpr(reg, lane, value);
        }
        Ok(())
    }

    /// Lane `lane`'s byte offset: offset VGPR `vgpr`'s, if any, plus the
    /// instruction's `offset`.
    pub(crate) fn lane_offset(&self, vgpr: Option<u8>, offset: u32, lane: usize) -> u64 {
        let lanes = vgpr.map_or(0, |reg| self.vgpr(reg, lane));
        u64::from(lanes) + u64::from(offset)
    }

    /// Lane `lane`'s record index: index VGPR `vgpr`'s, or 0 without one
    /// (no `idxen`).
    pub(crate) fn lane_index(&self, vgpr: Option<u8>, lane: usize) -> u32 {
        vgpr.map_or(0, |reg| self.vgpr(reg, lane))
    }

    /// What a typed load writes, as (VGPR, lane, dword), for each active
    /// lane, or the first refusal: the descriptor's, the format's
    /// ([`FORMAT`]) and its selects' ([`SELECT`]), then lane by lane the
    /// element's range ([`NOT_GIVEN`] past a raw bound,
    /// [`ELEMENT_STRADDLES`], or [`SELECTS_ONE`] for an out-of-range
    /// element) and its channels' ([`Wave64::typed_element`]). An
    /// out-of-range element writes 0.
    fn typed_read(
        &self,
        load: &LaneLoad,
        from: TypedFrom,
        words: [u32; 4],
    ) -> Result<Vec<(u8, usize, u32)>, Refusal> {
        let buffer = lane_buffer(words, load.index_vgpr.is_some(), typed_descriptor)?;
        let format = words[3];
        let typed = match from {
            TypedFrom::Descriptor => Typed::of(format >> FORMAT_SHIFT & FORMAT_BITS)?,
            TypedFrom::Instruction(typed) => typed,
        };
        typed.check_selects(format, load.dwords)?;
        let bytes = typed.element_bytes();
        let mut read = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let at = self.lane_offset(load.offset_vgpr, load.offset, lane);
            let index = self.lane_index(load.index_vgpr, lane);
            let address = buffer.element(index, at, bytes)?;
            let channels = match address {
                Some(address) => Some(self.typed_element(typed, address)?),
                None if selects(format, load.dwords).any(|s| s == SELECT_ONE) => {
                    return Err(SELECTS_ONE)
                }
                None => None,
            };
            for (j, select) in (0..).zip(selects(format, load.dwords)) {
                let value = channels.map_or(0, |channels| typed.selected(select, &channels));
                read.push((load.dst + j, lane, value));
            }
        }
        Ok(read)
    }

    /// The channels of the `typed` element at `address`, each made a
    /// dword, or the first refusal: [`UNALIGNED`], then channel by channel
    /// [`NOT_GIVEN`] and [`HALF_NAN`]. Aligned to its size, a channel lies
    /// in one dword.
    fn typed_element(&self, typed: Typed, address: u64) -> Result<[u32; 4], Refusal> {
        let bytes = u64::from(typed.bytes);
        if address % bytes != 0 {
            return Err(UNALIGNED);
        }
        let mask = u32::MAX >> (u32::BITS - u32::from(typed.bytes) * u8::BITS);
        let mut channels = [0; 4];
        for (c, channel) in (0..u64::from(typed.channels)).zip(&mut channels) {
            let at = address + c * bytes;
            let dword = self
                .memory
                .dword(at & !(DWORD_BYTES - 1))
                .ok_or(NOT_GIVEN)?;
            let shift = at % DWORD_BYTES * u64::from(u8::BITS);
            *channel = typed.channel(dword >> shift & mask)?;
        }
        Ok(channels)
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
        // Each dword's reason by name, the bound's first, so that a stop
        // says which (§12.4 step 29). A dword wholly past the bound reads
        // 0 (§12.4 step 32).
        let mut zeroed = 0;
        let read = (0..u64::from(load.count))
            .map(|i| {
                let Some(address) = buffer.scalar_dword_at(offset + i * DWORD_BYTES)? else {
                    zeroed += 1;
                    return Ok(0);
                };
                self.memory
                    .dword(address)
                    .ok_or(match address % DWORD_BYTES {
                        0 => NOT_GIVEN,
                        _ => SCALAR_UNALIGNED,
                    })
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
        // Counted only once the load has written.
        self.past_bound_zeroed += zeroed;
        Ok(())
    }
}
