//! The vector ALU, run as two wave32 halves: each half computes its 32
//! lanes from the state before the instruction, then both halves' results
//! are written.
//!
//! Lane masks a vector instruction writes (compare results, carries, EXEC
//! for `v_cmpx`) have 0 for every lane it does not run, so an inactive half
//! writes zeros.

use crate::access::{vgpr, vgpr_pair, LanePair, Register, DWORD_BITS};
use crate::export::half_to_single;
use crate::float::{self, Third};
use crate::lanes::one_destination;
use crate::sdwa::SubDword;
use crate::{base_name, double, half, lane_set, mix, Half, Refusal, Wave64, HALF_LANES, HALVES};
use anaconda_rdna::table::{Field, Mods};
use anaconda_rdna::{Dpp16, DppCtrl, InputMods, Instruction, Modifiers, Operand, Special, Value};

/// What the interpreter gives a lane-mask write when DPP disables the write
/// of an active lane: what that lane's bit is on the hardware is not
/// established.
pub const MASK_BIT_OF_DISABLED_LANE: Refusal =
    Refusal::Unestablished("the lane-mask bit of an active lane whose write DPP disables");

/// What it gives a move through an index while a lane is active and M0
/// reaches a VGPR past those the program is given
/// ([`Wave64::vgpr_count`]): the hardware then reads v0 or writes nothing,
/// and no program is compiled to rest on that.
pub const PAST_THE_VGPRS: Refusal =
    Refusal::Unestablished("an index in M0 past the program's VGPRs");

/// The move from the VGPR its source and M0 name, and the one to the VGPR
/// its destination and M0 name.
pub const INDEXED_SOURCE: &str = "v_movrels_b32";
/// See [`INDEXED_SOURCE`].
pub const INDEXED_DESTINATION: &str = "v_movreld_b32";

/// The exchange of two VGPRs, its source written as well.
pub const SWAP: &str = "v_swap_b32";

/// The shift of two dwords by a count of bytes, and what it is refused for:
/// its count, but a constant of the four bytes of a dword, which the guide
/// takes from five bits and other tables from two.
const ALIGN_BYTES: &str = "v_alignbyte_b32";
pub(crate) const BYTE_COUNT: Refusal =
    Refusal::Unestablished("a v_alignbyte_b32 count other than a constant 0 to 3");

/// What it gives DPP on an opcode it does not run with it.
pub(crate) const DPP_REFUSES: Refusal = Refusal::Modifier("DPP on this opcode");

/// The source that holds a carry-in or select mask, or an opcode's third
/// value: the third.
pub const MASK_SOURCE: usize = 2;

/// What a vector instruction computes in one lane from source 0, source 1
/// and, for opcodes that read one, the lane's bit of a mask or a third
/// value.
#[derive(Clone, Copy)]
pub enum Lanewise {
    /// D = f(S0, S1); S1 is 0 for one-source opcodes.
    Value(fn(u32, u32) -> u32),
    /// D = f(S0, S1, S2): the third source is a lane's value, not a mask.
    Three(fn(u32, u32, u32) -> u32),
    /// D = f(wave lane number, S0, S1).
    Numbered(fn(u32, u32, u32) -> u32),
    /// D = f(S0, S1) where the hardware's result is established, and the
    /// refusal for the other values. DPP is refused on these, so a lane
    /// has one reason to stop.
    Checked(fn(u32, u32) -> Option<u32>, Refusal),
    /// A lane-mask bit = f(S0, S1); no VGPR is written.
    Compare(Compare),
    /// As [`Lanewise::Compare`], of two sources of 64 bits.
    WideCompare(WideCompare),
    /// D and a carry-out bit = f(S0, S1).
    CarryOut(fn(u32, u32) -> (u32, bool)),
    /// D and a carry-out bit = f(S0, S1, carry-in bit).
    CarryIn(fn(u32, u32, bool) -> (u32, bool)),
    /// D = the mask bit ? S1 : S0.
    Select,
    /// D = a single-float result of up to three values, or the refusal
    /// for the values outside what is established ([`float`]).
    Float(float::Op),
    /// A lane-mask bit: whether S0 has one of these relations to S1 as
    /// single floats ([`float::compare`]), or the refusal.
    FloatCompare(u8),
    /// As [`Lanewise::FloatCompare`], of two half floats, each in its
    /// source's low word.
    HalfCompare(u8),
    /// Half floats of up to three sources' words ([`crate::half`]).
    Half(float::Op),
    /// D's low word = the half float of S0, rounded as the wave's mode says
    /// ([`half_rounded`]); its high word is kept.
    ToHalf,
    /// D = the single float of the half float in S0's low word
    /// ([`widened`]).
    OfHalf,
    /// D's low word = the low word of f(S0's low word, S1's low word); its
    /// high word is kept.
    Words(fn(u32, u32) -> u32),
    /// A lane-mask bit: whether S0, a single float, is of a class S1 names
    /// ([`float::of_class`]), or the refusal.
    Class,
}

impl Lanewise {
    /// The lane's VGPR result and lane-mask bit, where the opcode has them.
    fn apply(
        self,
        lane: usize,
        [a, b, c]: [u32; 3],
        mask_bit: bool,
    ) -> Result<(Option<u32>, Option<bool>), Refusal> {
        Ok(match self {
            Lanewise::Float(op) => (Some((op.run)([a, b, c])?), None),
            Lanewise::FloatCompare(relations) => (None, Some(float::compare(relations, a, b)?)),
            Lanewise::HalfCompare(relations) => {
                let met = float::compare(relations, widened(a), widened(b))?;
                (None, Some(met))
            }
            // Run by `Wave64::mix` and `Wave64::compare_wide`.
            Lanewise::Half(_) | Lanewise::WideCompare(_) => return Err(Refusal::Opcode),
            Lanewise::Class => (None, Some(float::of_class(a, b)?)),
            Lanewise::Value(f) | Lanewise::Words(f) => (Some(f(a, b)), None),
            Lanewise::Three(f) => (Some(f(a, b, c)), None),
            Lanewise::Checked(f, refusal) => (Some(f(a, b).ok_or(refusal)?), None),
            Lanewise::Numbered(f) => (Some(f(lane as u32, a, b)), None),
            Lanewise::Compare(f) => (None, Some(f(a, b))),
            Lanewise::CarryOut(f) => {
                let (d, carry) = f(a, b);
                (Some(d), Some(carry))
            }
            Lanewise::CarryIn(f) => {
                let (d, carry) = f(a, b, mask_bit);
                (Some(d), Some(carry))
            }
            Lanewise::Select => (Some(if mask_bit { b } else { a }), None),
            // C is whether the wave's mode rounds half floats toward zero.
            Lanewise::ToHalf => (Some(half_rounded(a, c != 0)), None),
            Lanewise::OfHalf => (Some(widened(a)), None),
        })
    }

    /// Where the third value of a float opcode, or of an opcode of three
    /// sources, comes from; `None` for the other kinds, whose third source
    /// is a lane mask.
    pub fn third(self) -> Option<Third> {
        match self {
            Lanewise::Float(op) | Lanewise::Half(op) => Some(op.third),
            Lanewise::FloatCompare(_) | Lanewise::HalfCompare(_) | Lanewise::Class => {
                Some(Third::None)
            }
            Lanewise::Three(_) => Some(Third::Source),
            _ => None,
        }
    }

    /// The operand a lane's third value is read from: the opcode's third
    /// source, or a float opcode's destination as it was.
    pub fn third_value<'a>(
        self,
        destination: Option<&'a Operand>,
        sources: &'a [Operand],
    ) -> Option<&'a Operand> {
        match self.third()? {
            Third::None => None,
            Third::Source => sources.get(MASK_SOURCE),
            Third::Destination => destination,
        }
    }
}

/// Wave lanes below `lane`, as a wave lane mask (`v_mbcnt`).
fn lanes_below(lane: u32) -> u64 {
    (1u64 << lane) - 1
}

/// The high dword of the 64-bit product of two unsigned dwords
/// (`v_mul_hi_u32`).
fn product_high(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> DWORD_BITS) as u32
}

/// As [`product_high`], of two signed dwords (`v_mul_hi_i32`).
pub(crate) fn signed_product_high(a: u32, b: u32) -> u32 {
    ((i64::from(a as i32) * i64::from(b as i32)) >> DWORD_BITS) as u32
}

fn add_with_carry(a: u32, b: u32, carry: bool) -> (u32, bool) {
    let (sum, first) = a.overflowing_add(b);
    let (sum, second) = sum.overflowing_add(u32::from(carry));
    (sum, first || second)
}

fn subtract_with_borrow(a: u32, b: u32, borrow: bool) -> (u32, bool) {
    let (difference, first) = a.overflowing_sub(b);
    let (difference, second) = difference.overflowing_sub(u32::from(borrow));
    (difference, first || second)
}

/// The bits of a 24-bit multiply's sources that it reads (`v_mul_u32_u24`,
/// `v_mad_u32_u24`, `v_mad_i32_i24`, `v_mul_i32_i24`, `v_mul_hi_i32_i24`):
/// 23:0.
const MULTIPLY_24_BITS: u32 = 24;

/// Source `a`'s low 24 bits, as an unsigned number.
fn low_24(a: u32) -> u32 {
    a & ((1 << MULTIPLY_24_BITS) - 1)
}

/// Source `a`'s low 24 bits, as a signed number.
fn low_24_signed(a: u32) -> u32 {
    let unused = u32::BITS - MULTIPLY_24_BITS;
    ((a << unused) as i32 >> unused) as u32
}

/// The bits of a field's offset and width that `v_bfe_u32` and
/// `v_bfe_i32` read from sources 1 and 2: 4:0, so a width of 0 (or 32)
/// gives 0.
const VECTOR_FIELD_BITS: u32 = DWORD_BITS - 1;

/// `v_bfe_u32`: the `c[4:0]` bits of `a` from bit `b[4:0]`; bits past
/// bit 31 are 0.
fn field_unsigned(a: u32, b: u32, c: u32) -> u32 {
    let width = c & VECTOR_FIELD_BITS;
    (a >> (b & VECTOR_FIELD_BITS)) & ((1 << width) - 1)
}

/// `v_bfe_i32`: as [`field_unsigned`], with the field's top bit copied
/// above it; bits past bit 31 are copies of bit 31.
fn field_signed(a: u32, b: u32, c: u32) -> u32 {
    let width = c & VECTOR_FIELD_BITS;
    if width == 0 {
        return 0;
    }
    let shifted = (a as i32) >> (b & VECTOR_FIELD_BITS);
    let above = u32::BITS - width;
    (shifted << above >> above) as u32
}

/// `v_bfm_b32` and `s_bfm_b32`: as many ones as `a[4:0]` says, from bit
/// `b[4:0]`.
pub(crate) fn field_mask(a: u32, b: u32) -> u32 {
    ((1 << (a & VECTOR_FIELD_BITS)) - 1) << (b & VECTOR_FIELD_BITS)
}

/// The bits of a 16-bit shift's count that it reads: 3:0.
const WORD_SHIFT_BITS: u32 = u16::BITS - 1;

/// The low word of `f` of two low words, beside it that of their high ones.
fn each_word(a: u32, b: u32, f: fn(u32, u32) -> u32) -> u32 {
    let word = |bits: u32, at: u32| bits >> at & u32::from(u16::MAX);
    let [low, high] = [0, u16::BITS].map(|at| word(f(word(a, at), word(b, at)), 0));
    low | high << u16::BITS
}

/// A `v_perm_b32` selector byte that gives a zero byte.
const PERM_ZERO: u32 = 0x0c;
/// The first of the `v_perm_b32` selectors that give 0xff; every selector
/// from it up does.
const PERM_ONES: u32 = 0x0d;
/// The first of the `v_perm_b32` selectors that give a byte of copies of
/// a sign bit: 8 to 11 copy bit 7 of bytes 1, 3, 5 and 7.
const PERM_SIGNS: u32 = 8;

/// `v_perm_b32`: each byte of `c` selects a byte of the eight of `b`
/// (bytes 0 to 3) and `a` (bytes 4 to 7), a copy of the sign of one of
/// the odd ones, or a constant.
fn permute_bytes(a: u32, b: u32, c: u32) -> u32 {
    let bytes = u64::from(a) << DWORD_BITS | u64::from(b);
    let byte = |selector: u32| -> u32 {
        match selector {
            PERM_ONES.. => u8::MAX.into(),
            PERM_ZERO => 0,
            PERM_SIGNS.. => {
                let odd = (selector - PERM_SIGNS) * 2 + 1;
                let sign = (bytes >> (odd * u8::BITS + u8::BITS - 1)) & 1;
                sign as u32 * u32::from(u8::MAX)
            }
            _ => (bytes >> (selector * u8::BITS)) as u32 & u32::from(u8::MAX),
        }
    };
    (0..u32::BITS / u8::BITS).fold(0, |d, place| {
        let shift = place * u8::BITS;
        d | byte(c >> shift & u32::from(u8::MAX)) << shift
    })
}

/// A count of bits, or [`NOT_FOUND`](crate::scalar::NOT_FOUND) for all
/// 32 (`v_ffbh_u32`, `v_ffbl_b32`, `v_ffbh_i32`).
fn found(count: u32) -> u32 {
    if count == u32::BITS {
        crate::scalar::NOT_FOUND as u32
    } else {
        count
    }
}

/// Bits of a single float's fraction, and of a half float's.
const SINGLE_FRACTION_BITS: u32 = 23;
const HALF_FRACTION_BITS: u32 = 10;
/// The exponent field of an infinity or a NaN, single and half.
const SINGLE_EXPONENT_MAX: u32 = 0xff;
const HALF_EXPONENT_MAX: u32 = 0x1f;
/// A single float's exponent field less the half float's of the same
/// power of two: the biases' difference, 127 - 15.
const EXPONENT_REBIAS: u32 = 112;
/// A half float's sign bit.
const HALF_SIGN: u32 = 1 << (u16::BITS - 1);
/// A half NaN's quiet bit, the top of its fraction.
const HALF_QUIET: u32 = 1 << (HALF_FRACTION_BITS - 1);
/// A normal single float's hidden leading bit, above its fraction.
const SINGLE_HIDDEN: u32 = 1 << SINGLE_FRACTION_BITS;

/// The half float of single float `bits`, rounded toward zero or to nearest
/// even. A finite value past the largest half float gives that largest one
/// toward zero, and to nearest the infinity from halfway to the next on.
///
/// Two cases rest on an inference, not a read (run 176: 7,190 pixel waves
/// of the first scene draws stopped here when they were refused). A value
/// below the smallest normal half float gives a half denormal: of the
/// float mode's half- and double-float denormal field only what a title's
/// write sets is known, not what a launch does, but an input it makes zero
/// instead is less than 2^-14 away. A single denormal is below the smallest
/// half denormal, so it gives a zero either way. A NaN gives a quiet half
/// NaN with its sign and the top of its payload, as a narrowing conversion
/// keeps them. The draws that run this are counted as
/// `Hatch::ShaderApproximate` ([`rests_on_half_mode`]).
pub(crate) fn half_rounded(bits: u32, toward_zero: bool) -> u32 {
    let sign = bits >> u16::BITS & HALF_SIGN;
    let exponent = bits >> SINGLE_FRACTION_BITS & SINGLE_EXPONENT_MAX;
    let fraction = bits & (SINGLE_HIDDEN - 1);
    let dropped = SINGLE_FRACTION_BITS - HALF_FRACTION_BITS;
    let infinity = HALF_EXPONENT_MAX << HALF_FRACTION_BITS;
    // The exponent field of 2^-14.
    let normal = EXPONENT_REBIAS + 1;
    let magnitude = match exponent {
        SINGLE_EXPONENT_MAX if fraction != 0 => infinity | HALF_QUIET | fraction >> dropped,
        SINGLE_EXPONENT_MAX => infinity,
        e if e >= EXPONENT_REBIAS + HALF_EXPONENT_MAX => infinity - u32::from(toward_zero),
        0 => 0,
        e => {
            // The hidden bit adds one to the exponent field of a normal; a
            // half denormal is the significand alone, in units of 2^-24.
            // Two bits past the significand leave less than half a unit.
            let significand = SINGLE_HIDDEN | fraction;
            let shift = (dropped + normal.saturating_sub(e)).min(SINGLE_FRACTION_BITS + 2);
            let kept = significand >> shift;
            let tie = 1 << (shift - 1);
            let rest = significand & (2 * tie - 1);
            let up = rest > tie || rest == tie && kept & 1 == 1;
            let field = e.saturating_sub(normal) << HALF_FRACTION_BITS;
            // Out of the largest fraction this is the next exponent's first.
            field + kept + u32::from(up && !toward_zero)
        }
    };
    sign | magnitude
}

/// The single float of the half float in `bits`' low word, exactly. A half
/// denormal is read as the value it is and a NaN gives a quiet NaN with its
/// sign and payload: the same two inferences as [`half_rounded`]'s, counted
/// as they are.
pub(crate) fn widened(bits: u32) -> u32 {
    let single = half_to_single(bits as u16);
    if float::is_nan(single) {
        single | float::QUIET
    } else {
        single
    }
}

/// Whether the result of the vector opcode named `name` rests on fields of
/// the float mode that are not carried, those of half floats and doubles, or on
/// what the hardware makes of a half NaN ([`half_rounded`]): a shader that
/// holds one is counted approximate.
pub fn rests_on_half_mode(name: &str) -> bool {
    [PACK_HALVES, PACK_WORDS].contains(&name)
        || double::op(name).is_some()
        || matches!(
            lanewise(name),
            Some((
                Lanewise::ToHalf | Lanewise::OfHalf | Lanewise::Half(_) | Lanewise::HalfCompare(_),
                _
            ))
        )
}

/// The pack of two single floats into half floats.
const PACK_HALVES: &str = "v_cvt_pkrtz_f16_f32";

/// `v_cvt_pkrtz_f16_f32`: the half floats of S0, in the low word, and S1.
fn pack_halves(a: u32, b: u32) -> u32 {
    half_rounded(a, true) | half_rounded(b, true) << u16::BITS
}

/// The pack of two half floats, S0's in the low word: the word its op_sel
/// bit names of each source ([`SubDword::of`]), as it is. That a half
/// denormal and a half NaN pass unchanged is an inference, as
/// [`half_rounded`]'s is: the vendor's guide calls both words floats, and
/// LLVM's table gives the opcode a float's modifiers, which are not run.
pub const PACK_WORDS: &str = "v_pack_b32_f16";

/// The op_sel bits of [`PACK_WORDS`]: one a source.
const PACK_WORDS_OP_SEL: u8 = 0b11;

/// The median of `a`, `b` and `c`.
fn median<T: Ord + Copy>(a: T, b: T, c: T) -> T {
    a.min(b).max(a.max(b).min(c))
}

/// The vector opcodes computed lane by lane, by name without `_e32`/`_e64`.
pub const LANEWISE: &[(&str, Lanewise)] = &[
    ("v_mov_b32", Lanewise::Value(|a, _| a)),
    ("v_not_b32", Lanewise::Value(|a, _| !a)),
    // S0 with its 32 bits in reverse order, as `s_brev_b32`.
    ("v_bfrev_b32", Lanewise::Value(|a, _| a.reverse_bits())),
    ("v_add_nc_u32", Lanewise::Value(u32::wrapping_add)),
    ("v_sub_nc_u32", Lanewise::Value(u32::wrapping_sub)),
    ("v_subrev_nc_u32", Lanewise::Value(|a, b| b.wrapping_sub(a))),
    ("v_mul_lo_u32", Lanewise::Value(u32::wrapping_mul)),
    ("v_mul_hi_u32", Lanewise::Value(product_high)),
    ("v_mul_hi_i32", Lanewise::Value(signed_product_high)),
    ("v_and_b32", Lanewise::Value(|a, b| a & b)),
    ("v_or_b32", Lanewise::Value(|a, b| a | b)),
    ("v_xor_b32", Lanewise::Value(|a, b| a ^ b)),
    ("v_xnor_b32", Lanewise::Value(|a, b| !(a ^ b))),
    // `wrapping_shl` and `wrapping_shr` read the low 5 bits of the shift
    // amount, as the hardware does: the vendor's reference guide gives
    // each of these shifts, and `v_lshl_add_u32`'s, `v_lshl_or_b32`'s and
    // `v_add_lshl_u32`'s, a count of bits 4:0
    // (CREDITS.md).
    ("v_lshlrev_b32", Lanewise::Value(|a, b| b.wrapping_shl(a))),
    ("v_lshrrev_b32", Lanewise::Value(|a, b| b.wrapping_shr(a))),
    (
        "v_ashrrev_i32",
        Lanewise::Value(|a, b| (b as i32).wrapping_shr(a) as u32),
    ),
    (
        "v_lshl_add_u32",
        Lanewise::Three(|a, b, c| a.wrapping_shl(b).wrapping_add(c)),
    ),
    (
        "v_lshl_or_b32",
        Lanewise::Three(|a, b, c| a.wrapping_shl(b) | c),
    ),
    (
        "v_add_lshl_u32",
        Lanewise::Three(|a, b, c| a.wrapping_add(b).wrapping_shl(c)),
    ),
    (
        "v_xad_u32",
        Lanewise::Three(|a, b, c| (a ^ b).wrapping_add(c)),
    ),
    ("v_or3_b32", Lanewise::Three(|a, b, c| a | b | c)),
    ("v_and_or_b32", Lanewise::Three(|a, b, c| a & b | c)),
    ("v_bfi_b32", Lanewise::Three(|a, b, c| a & b | !a & c)),
    (
        "v_add3_u32",
        Lanewise::Three(|a, b, c| a.wrapping_add(b).wrapping_add(c)),
    ),
    (
        "v_mul_u32_u24",
        Lanewise::Value(|a, b| low_24(a).wrapping_mul(low_24(b))),
    ),
    (
        "v_mad_u32_u24",
        Lanewise::Three(|a, b, c| low_24(a).wrapping_mul(low_24(b)).wrapping_add(c)),
    ),
    (
        "v_mul_i32_i24",
        Lanewise::Value(|a, b| low_24_signed(a).wrapping_mul(low_24_signed(b))),
    ),
    (
        "v_mul_hi_i32_i24",
        Lanewise::Value(|a, b| signed_product_high(low_24_signed(a), low_24_signed(b))),
    ),
    (
        "v_mad_i32_i24",
        Lanewise::Three(|a, b, c| {
            low_24_signed(a)
                .wrapping_mul(low_24_signed(b))
                .wrapping_add(c)
        }),
    ),
    // The low dword of S0 and S1, S0 the high one, shifted right.
    (
        "v_alignbit_b32",
        Lanewise::Three(|a, b, c| {
            let both = u64::from(a) << DWORD_BITS | u64::from(b);
            (both >> (c & VECTOR_FIELD_BITS)) as u32
        }),
    ),
    // The same by bytes ([`BYTE_COUNT`]).
    (
        ALIGN_BYTES,
        Lanewise::Three(|a, b, c| {
            let both = u64::from(a) << DWORD_BITS | u64::from(b);
            (both >> (c * u8::BITS)) as u32
        }),
    ),
    ("v_bfm_b32", Lanewise::Value(field_mask)),
    // A count of bits 3:0, and the low words alone.
    (
        "v_lshlrev_b16",
        Lanewise::Words(|a, b| b << (a & WORD_SHIFT_BITS)),
    ),
    (
        "v_lshrrev_b16",
        Lanewise::Words(|a, b| b >> (a & WORD_SHIFT_BITS)),
    ),
    (
        "v_ashrrev_i16",
        Lanewise::Words(|a, b| (b as i16 >> (a & WORD_SHIFT_BITS)) as u32),
    ),
    ("v_add_nc_u16", Lanewise::Words(u32::wrapping_add)),
    // The shifts of each word, by a count in the other source's.
    (
        "v_pk_lshlrev_b16",
        Lanewise::Value(|a, b| each_word(a, b, |a, b| b << (a & WORD_SHIFT_BITS))),
    ),
    (
        "v_pk_lshrrev_b16",
        Lanewise::Value(|a, b| each_word(a, b, |a, b| b >> (a & WORD_SHIFT_BITS))),
    ),
    ("v_bfe_u32", Lanewise::Three(field_unsigned)),
    ("v_bfe_i32", Lanewise::Three(field_signed)),
    ("v_perm_b32", Lanewise::Three(permute_bytes)),
    ("v_min_u32", Lanewise::Value(u32::min)),
    ("v_max_u32", Lanewise::Value(u32::max)),
    (
        "v_min_i32",
        Lanewise::Value(|a, b| (a as i32).min(b as i32) as u32),
    ),
    (
        "v_max_i32",
        Lanewise::Value(|a, b| (a as i32).max(b as i32) as u32),
    ),
    ("v_min3_u32", Lanewise::Three(|a, b, c| a.min(b).min(c))),
    ("v_max3_u32", Lanewise::Three(|a, b, c| a.max(b).max(c))),
    (
        "v_min3_i32",
        Lanewise::Three(|a, b, c| (a as i32).min(b as i32).min(c as i32) as u32),
    ),
    (
        "v_max3_i32",
        Lanewise::Three(|a, b, c| (a as i32).max(b as i32).max(c as i32) as u32),
    ),
    ("v_med3_u32", Lanewise::Three(median)),
    (
        "v_med3_i32",
        Lanewise::Three(|a, b, c| median(a as i32, b as i32, c as i32) as u32),
    ),
    // The bits above the highest set bit, below the lowest set bit, and
    // from bit 31 down to the highest bit unlike bit 31.
    (
        "v_ffbh_u32",
        Lanewise::Value(|a, _| found(a.leading_zeros())),
    ),
    (
        "v_ffbl_b32",
        Lanewise::Value(|a, _| found(a.trailing_zeros())),
    ),
    (
        "v_ffbh_i32",
        Lanewise::Value(|a, _| found((a ^ ((a as i32) >> (u32::BITS - 1)) as u32).leading_zeros())),
    ),
    (
        "v_mbcnt_lo_u32_b32",
        Lanewise::Numbered(|lane, a, b| {
            (a & lanes_below(lane) as u32).count_ones().wrapping_add(b)
        }),
    ),
    (
        "v_mbcnt_hi_u32_b32",
        Lanewise::Numbered(|lane, a, b| {
            (a & (lanes_below(lane) >> DWORD_BITS) as u32)
                .count_ones()
                .wrapping_add(b)
        }),
    ),
    // The set bits of source 0, plus source 1 (`v_bcnt_u32_b32`).
    (
        "v_bcnt_u32_b32",
        Lanewise::Value(|a, b| a.count_ones().wrapping_add(b)),
    ),
    ("v_add_co_u32", Lanewise::CarryOut(u32::overflowing_add)),
    ("v_sub_co_u32", Lanewise::CarryOut(u32::overflowing_sub)),
    (
        "v_subrev_co_u32",
        Lanewise::CarryOut(|a, b| b.overflowing_sub(a)),
    ),
    ("v_add_co_ci_u32", Lanewise::CarryIn(add_with_carry)),
    ("v_sub_co_ci_u32", Lanewise::CarryIn(subtract_with_borrow)),
    (
        "v_subrev_co_ci_u32",
        Lanewise::CarryIn(|a, b, borrow| subtract_with_borrow(b, a, borrow)),
    ),
    ("v_cndmask_b32", Lanewise::Select),
    (PACK_HALVES, Lanewise::Value(pack_halves)),
    (PACK_WORDS, Lanewise::Value(|a, b| a | b << u16::BITS)),
    ("v_cvt_f16_f32", Lanewise::ToHalf),
    ("v_cvt_f32_f16", Lanewise::OfHalf),
];

/// A lane's compare result from source 0 and source 1.
pub type Compare = fn(u32, u32) -> bool;

/// The integer compares of 32 bits, and those of the low 16 bits of each
/// source, by name after `v_cmp_`/`v_cmpx_`.
pub const COMPARES: &[(&str, Compare)] = &[
    ("f_i32", |_, _| false),
    ("lt_i32", |a, b| (a as i32) < (b as i32)),
    ("eq_i32", |a, b| a == b),
    ("le_i32", |a, b| (a as i32) <= (b as i32)),
    ("gt_i32", |a, b| (a as i32) > (b as i32)),
    ("ne_i32", |a, b| a != b),
    ("ge_i32", |a, b| (a as i32) >= (b as i32)),
    ("t_i32", |_, _| true),
    ("f_u32", |_, _| false),
    ("lt_u32", |a, b| a < b),
    ("eq_u32", |a, b| a == b),
    ("le_u32", |a, b| a <= b),
    ("gt_u32", |a, b| a > b),
    ("ne_u32", |a, b| a != b),
    ("ge_u32", |a, b| a >= b),
    ("t_u32", |_, _| true),
    ("lt_i16", |a, b| (a as i16) < (b as i16)),
    ("eq_i16", |a, b| (a as i16) == (b as i16)),
    ("le_i16", |a, b| (a as i16) <= (b as i16)),
    ("gt_i16", |a, b| (a as i16) > (b as i16)),
    ("ne_i16", |a, b| (a as i16) != (b as i16)),
    ("ge_i16", |a, b| (a as i16) >= (b as i16)),
    ("lt_u16", |a, b| (a as u16) < (b as u16)),
    ("eq_u16", |a, b| (a as u16) == (b as u16)),
    ("le_u16", |a, b| (a as u16) <= (b as u16)),
    ("gt_u16", |a, b| (a as u16) > (b as u16)),
    ("ne_u16", |a, b| (a as u16) != (b as u16)),
    ("ge_u16", |a, b| (a as u16) >= (b as u16)),
];

/// A lane's compare result from two sources of 64 bits.
pub type WideCompare = fn(u64, u64) -> bool;

/// The [`WideCompare`]s, by name after `v_cmp_`/`v_cmpx_`.
pub const WIDE_COMPARES: &[(&str, WideCompare)] = &[
    ("f_i64", |_, _| false),
    ("lt_i64", |a, b| (a as i64) < (b as i64)),
    ("eq_i64", |a, b| a == b),
    ("le_i64", |a, b| (a as i64) <= (b as i64)),
    ("gt_i64", |a, b| (a as i64) > (b as i64)),
    ("ne_i64", |a, b| a != b),
    ("ge_i64", |a, b| (a as i64) >= (b as i64)),
    ("t_i64", |_, _| true),
    ("f_u64", |_, _| false),
    ("lt_u64", |a, b| a < b),
    ("eq_u64", |a, b| a == b),
    ("le_u64", |a, b| a <= b),
    ("gt_u64", |a, b| a > b),
    ("ne_u64", |a, b| a != b),
    ("ge_u64", |a, b| a >= b),
    ("t_u64", |_, _| true),
];

/// The test of a single float's class, by name after `v_cmp_`/`v_cmpx_`.
const CLASS: &str = "class_f32";

/// A shift of a 64-bit value: from the value and the count, of which it reads
/// bits 5:0.
pub type WideShift = fn(u64, u32) -> u64;

/// The [`WideShift`]s, by name.
pub const WIDE_SHIFTS: &[(&str, WideShift)] = &[
    ("v_lshlrev_b64", u64::wrapping_shl),
    ("v_lshrrev_b64", u64::wrapping_shr),
    ("v_ashrrev_i64", |value, count| {
        (value as i64).wrapping_shr(count) as u64
    }),
];

/// A lane-wise opcode by name (see [`base_name`](crate::base_name)), and
/// whether it writes EXEC (`v_cmpx`).
pub fn lanewise(name: &str) -> Option<(Lanewise, bool)> {
    if let Some((_, op)) = LANEWISE.iter().find(|(n, _)| *n == name) {
        return Some((*op, false));
    }
    if let Some((_, op)) = float::OPS.iter().find(|(n, _)| *n == name) {
        return Some((Lanewise::Float(*op), false));
    }
    if let Some((_, op)) = half::op(name) {
        return Some((Lanewise::Half(op), false));
    }
    let (condition, writes_exec) = match name.strip_prefix("v_cmpx_") {
        Some(condition) => (condition, true),
        None => (name.strip_prefix("v_cmp_")?, false),
    };
    if condition == CLASS {
        return Some((Lanewise::Class, writes_exec));
    }
    let relations = |suffix: &str| {
        let condition = condition.strip_suffix(suffix)?;
        let mut compares = float::COMPARES.iter();
        compares.position(|n| n.strip_suffix("_f32") == Some(condition))
    };
    if let Some(relations) = relations("_f32") {
        return Some((Lanewise::FloatCompare(relations as u8), writes_exec));
    }
    if let Some(relations) = relations("_f16") {
        return Some((Lanewise::HalfCompare(relations as u8), writes_exec));
    }
    if let Some((_, compare)) = WIDE_COMPARES.iter().find(|(n, _)| *n == condition) {
        return Some((Lanewise::WideCompare(*compare), writes_exec));
    }
    let (_, compare) = COMPARES.iter().find(|(n, _)| *n == condition)?;
    Some((Lanewise::Compare(*compare), writes_exec))
}

/// One half's results of a lane-wise instruction.
#[derive(Clone, Copy, Default)]
struct HalfResult {
    /// The destination's new value in each lane written.
    values: [u32; HALF_LANES],
    /// The lanes whose destination is written.
    written: u32,
    /// The half's lane-mask bits.
    mask: u32,
}

impl Wave64 {
    /// A VOP1, VOP2, VOPC, VOP3 or VOP3P instruction.
    pub(crate) fn vector(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        match name {
            "v_nop" => Ok(()),
            "v_readlane_b32" => self.read_lane(inst),
            "v_readfirstlane_b32" => self.read_first_lane(inst),
            "v_writelane_b32" => self.write_lane(inst),
            INDEXED_SOURCE => self.move_indexed(inst, true),
            INDEXED_DESTINATION => self.move_indexed(inst, false),
            "v_permlane16_b32" => self.permute_rows(inst, false),
            "v_permlanex16_b32" => self.permute_rows(inst, true),
            SWAP => self.swap(inst),
            _ if mix::result(name).is_some() => self.mix(inst, name),
            _ if double::op(name).is_some() => self.double(inst, name),
            _ => match WIDE_SHIFTS.iter().find(|(n, _)| *n == name) {
                Some((_, shift)) => self.shift_wide(inst, *shift),
                None => {
                    let (op, writes_exec) = lanewise(name).ok_or(Refusal::Opcode)?;
                    match op {
                        Lanewise::Half(_) => self.mix(inst, name),
                        Lanewise::WideCompare(compare) => {
                            self.compare_wide(inst, compare, writes_exec)
                        }
                        _ => self.lanewise(inst, op, writes_exec),
                    }
                }
            },
        }
    }

    /// A shift of a 64-bit value ([`WIDE_SHIFTS`]): each active lane's two
    /// dwords, read before either is written.
    fn shift_wide(&mut self, inst: &Instruction, shift: WideShift) -> Result<(), Refusal> {
        plain(inst, 0)?;
        let (dst, [count, value]) = one_destination(inst)?;
        let dst = vgpr_pair(dst)?;
        let value = LanePair::of(inst, value)?;
        // Refuses a count it does not read before any lane is written.
        self.lane_value(inst, count, Half::Low, 0)?;
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let count = self.lane_value(inst, count, half, lane)?;
                let result = shift(self.pair_value(value, half, lane), count);
                self.set_vgpr_in(half, dst[0], lane, result as u32);
                self.set_vgpr_in(half, dst[1], lane, (result >> DWORD_BITS) as u32);
            }
        }
        Ok(())
    }

    /// An exchange of two VGPRs in each active lane.
    fn swap(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        plain(inst, 0)?;
        let (dst, [src]) = one_destination(inst)?;
        let regs = [vgpr(dst)?, vgpr(src)?];
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let [to, from] = regs.map(|reg| self.vgpr_in(half, reg, lane));
                self.set_vgpr_in(half, regs[0], lane, from);
                self.set_vgpr_in(half, regs[1], lane, to);
            }
        }
        Ok(())
    }

    /// Arithmetic of doubles ([`double`]): every active lane computes before
    /// any writes.
    fn double(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let op = double::op(name).ok_or(Refusal::Opcode)?;
        modifiers(inst, 0, Some(false))?;
        let (_, sources) = split(inst);
        let sources = sources
            .iter()
            .map(|source| Ok((LanePair::of(inst, source)?, source.input)))
            .collect::<Result<Vec<_>, Refusal>>()?;
        let dst = double::written(inst)?;
        let mut results = Vec::new();
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let values = [0, 1].map(|place| match sources.get(place) {
                    Some((pair, input)) => {
                        let bits = self.pair_value(*pair, half, lane);
                        f64::from_bits(float::modified_double(bits, *input))
                    }
                    None => 0.0,
                });
                results.push((half, lane, op(values, self.half_toward_zero)?));
            }
        }
        for (half, lane, result) in results {
            for (place, reg) in dst.iter().enumerate() {
                let dword = result >> (place as u32 * DWORD_BITS);
                self.set_vgpr_in(half, *reg, lane, dword as u32);
            }
        }
        Ok(())
    }

    /// A move in each active lane, M0 added to the VGPR number of its
    /// source, or else of its destination.
    fn move_indexed(&mut self, inst: &Instruction, source: bool) -> Result<(), Refusal> {
        plain(inst, 0)?;
        if matches!(inst.modifiers, Modifiers::Dpp16(_) | Modifiers::Dpp8(_)) {
            return Err(DPP_REFUSES);
        }
        let (dst, [src]) = one_destination(inst)?;
        let dst = vgpr(dst)?;
        let first = if source { vgpr(src)? } else { dst };
        // Refuses a source it does not read before any lane is written.
        self.lane_value(inst, src, Half::Low, 0)?;
        if self.exec == 0 {
            return Ok(());
        }
        let named = usize::from(first).checked_add(self.m0 as usize);
        let named = named.filter(|reg| *reg < self.vgpr_count);
        let named = u8::try_from(named.ok_or(PAST_THE_VGPRS)?).map_err(|_| PAST_THE_VGPRS)?;
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let (to, value) = match source {
                    true => (dst, self.vgpr_in(half, named, lane)),
                    false => (named, self.lane_value(inst, src, half, lane)?),
                };
                self.set_vgpr_in(half, to, lane, value);
            }
        }
        Ok(())
    }

    /// The 64 bits `pair` gives lane `lane` of `half`.
    fn pair_value(&self, pair: LanePair, half: Half, lane: usize) -> u64 {
        match pair {
            LanePair::Vgprs(regs) => {
                let [low, high] = regs.map(|reg| u64::from(self.vgpr_in(half, reg, lane)));
                low | high << DWORD_BITS
            }
            LanePair::Scalar(source) => self.value(source, true),
        }
    }

    /// A compare of two sources of 64 bits ([`WIDE_COMPARES`]): a lane that
    /// is not active has a 0 in the mask written.
    fn compare_wide(
        &mut self,
        inst: &Instruction,
        compare: WideCompare,
        writes_exec: bool,
    ) -> Result<(), Refusal> {
        plain(inst, 0)?;
        if writes_exec {
            refuse_cmpx_destination_field(inst)?;
        }
        let (destinations, sources) = split(inst);
        let [a, b] = sources else {
            return Err(Refusal::Operand);
        };
        let (a, b) = (LanePair::of(inst, a)?, LanePair::of(inst, b)?);
        let mask = Half::join(Half::BOTH.map(|half| {
            let exec = half.bits(self.exec);
            (0..HALF_LANES)
                .filter(|l| lane_set(exec, *l))
                .filter(|l| compare(self.pair_value(a, half, *l), self.pair_value(b, half, *l)))
                .fold(0, |mask, lane| mask | 1 << lane)
        }));
        if let Some(dst) = destinations.first() {
            self.write(inst, dst, mask)?;
        }
        if writes_exec {
            self.exec = mask;
        }
        Ok(())
    }

    /// A lane-wise instruction: each half computes its lanes, then the mask
    /// destination, the VGPR destination and EXEC are written, in that
    /// order (the scalar write is the only one that can be refused).
    fn lanewise(
        &mut self,
        inst: &Instruction,
        op: Lanewise,
        writes_exec: bool,
    ) -> Result<(), Refusal> {
        let sub_dword = SubDword::of(inst, op)?;
        if !matches!(inst.modifiers, Modifiers::Sdwa(_)) {
            let op_sel = match base_name(inst.info.name) {
                PACK_WORDS => PACK_WORDS_OP_SEL,
                _ => 0,
            };
            modifiers(inst, op_sel, modified_sources(op))?;
        }
        let dpp = matches!(inst.modifiers, Modifiers::Dpp16(_) | Modifiers::Dpp8(_));
        // No float compare's table entry has DPP today: named so that one
        // given it is refused too. The lowering numbers the refusals of
        // float arithmetic after DPP's own, and no other's.
        let refuses_values = matches!(
            op,
            Lanewise::Checked(..)
                | Lanewise::FloatCompare(_)
                | Lanewise::HalfCompare(_)
                | Lanewise::Class
        );
        if dpp && refuses_values {
            return Err(DPP_REFUSES);
        }
        if base_name(inst.info.name) == ALIGN_BYTES {
            let count = inst.operands.last().map(|count| &count.value);
            if !matches!(count, Some(Value::InlineInt(0..=3))) {
                return Err(BYTE_COUNT);
            }
        }
        if writes_exec {
            refuse_cmpx_destination_field(inst)?;
        }
        let (destinations, sources) = split(inst);
        let vector_dst = destinations
            .iter()
            .find(|o| matches!(o.value, Value::Vgpr { .. }));
        let third = op.third_value(vector_dst, sources);
        let vector_dst = vector_dst.map(vgpr).transpose()?;
        // A part of a dword written keeps or replaces its other bits.
        let held = (sub_dword, vector_dst);
        let mask_dst = destinations
            .iter()
            .find(|o| !matches!(o.value, Value::Vgpr { .. }));
        // A third value is a lane's, not a mask.
        let mask_in = match sources.get(MASK_SOURCE) {
            Some(mask) if op.third().is_none() => self.read(inst, mask)?,
            _ => 0,
        };
        let writes_mask = mask_dst.is_some() || writes_exec;
        // What the sources and the mask destination name is checked before
        // any lane runs, so a refusal for it does not depend on EXEC.
        self.check_sources(inst, sources, third)?;
        if let Some(dst) = mask_dst {
            Register::written(inst, dst)?;
        }
        let mut results = [HalfResult::default(); HALVES];
        for half in Half::BOTH {
            results[half.index()] = self.lanewise_half(
                inst,
                op,
                (sources, third),
                (mask_in, writes_mask),
                held,
                half,
            )?;
        }
        let mask = Half::join(results.map(|r| r.mask));
        if let Some(dst) = mask_dst {
            self.write(inst, dst, mask)?;
        }
        if let Some(reg) = vector_dst {
            for half in Half::BOTH {
                let result = &results[half.index()];
                for lane in (0..HALF_LANES).filter(|l| lane_set(result.written, *l)) {
                    self.set_vgpr_in(half, reg, lane, result.values[lane]);
                }
            }
        }
        if writes_exec {
            self.exec = mask;
        }
        Ok(())
    }

    /// One half of a lane-wise instruction, from the state before it:
    /// `held` is its SDWA fields and its VGPR destination.
    fn lanewise_half(
        &self,
        inst: &Instruction,
        op: Lanewise,
        (sources, third): (&[Operand], Option<&Operand>),
        (mask_in, writes_mask): (u64, bool),
        (sub_dword, destination): (Option<SubDword>, Option<u8>),
        half: Half,
    ) -> Result<HalfResult, Refusal> {
        let output = float::Output::of(inst);
        let exec = half.bits(self.exec);
        let mask_in = half.bits(mask_in);
        let src0 = sources.first().ok_or(Refusal::Operand)?;
        let mut out = HalfResult::default();
        for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
            let Some(a) = self.source0(inst, src0, half, lane)? else {
                if writes_mask {
                    return Err(MASK_BIT_OF_DISABLED_LANE);
                }
                continue;
            };
            let rest = [sources.get(1), third].map(|source| match source {
                Some(op) => self.lane_value(inst, op, half, lane),
                None => Ok(0),
            });
            let mut values = [a, rest[0]?, rest[1]?];
            if let Some(sub) = sub_dword {
                values[0] = sub.source(0, values[0]);
                values[1] = sub.source(1, values[1]);
            }
            if matches!(op, Lanewise::ToHalf) {
                values[2] = self.half_toward_zero.into();
            }
            let (value, bit) = op.apply(half.wave_lane(lane), values, lane_set(mask_in, lane))?;
            let value = match (sub_dword, value, destination) {
                (Some(sub), Some(value), Some(reg)) => {
                    Some(sub.place(value, self.vgpr_in(half, reg, lane)))
                }
                (_, value, _) => value,
            };
            // Only a float result has one (`modifiers`).
            let value = value.map(|value| output.apply(value)).transpose()?;
            if let Some(value) = value {
                out.values[lane] = value;
                out.written |= 1 << lane;
            }
            if bit == Some(true) {
                out.mask |= 1 << lane;
            }
        }
        Ok(out)
    }

    /// Refuses what the sources name, as running a lane would.
    fn check_sources(
        &self,
        inst: &Instruction,
        sources: &[Operand],
        third: Option<&Operand>,
    ) -> Result<(), Refusal> {
        let src0 = sources.first().ok_or(Refusal::Operand)?;
        match &inst.modifiers {
            Modifiers::Dpp16(dpp) => {
                dpp16_ctrl(dpp)?;
                vgpr(src0)?;
            }
            Modifiers::Dpp8(_) => {
                vgpr(src0)?;
            }
            _ => {
                self.lane_value(inst, src0, Half::Low, 0)?;
            }
        }
        for source in sources.get(1).into_iter().chain(third) {
            self.lane_value(inst, source, Half::Low, 0)?;
        }
        Ok(())
    }

    /// Source 0 of `lane`, moved across lanes by DPP16 or DPP8; `None`
    /// where DPP disables the lane's write.
    pub(crate) fn source0(
        &self,
        inst: &Instruction,
        src0: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<Option<u32>, Refusal> {
        match &inst.modifiers {
            Modifiers::Dpp16(dpp) => self.dpp16(dpp, src0, half, lane),
            Modifiers::Dpp8(dpp) => self.dpp8(dpp, src0, half, lane).map(Some),
            _ => self.lane_value(inst, src0, half, lane).map(Some),
        }
    }
}

/// The lane-movement control of a DPP16 instruction; a reserved control is
/// refused.
pub fn dpp16_ctrl(dpp: &Dpp16) -> Result<DppCtrl, Refusal> {
    DppCtrl::from_bits(dpp.ctrl).ok_or(Refusal::Modifier("dpp_ctrl"))
}

/// Refuses a `v_cmpx_e64` whose destination field is not `exec_lo`: llvm-mc
/// encodes `exec_lo` there and ignores the field when decoding, but what
/// the hardware does with another value is not established.
fn refuse_cmpx_destination_field(inst: &Instruction) -> Result<(), Refusal> {
    let exec_lo = Value::Special {
        reg: Special::ExecLo,
        count: 1,
    };
    match inst.modifiers {
        Modifiers::Vop3 {
            unused_dst: Some(code),
            ..
        } if Value::from_code(u16::from(code), 1, 0) != Ok(exec_lo) => Err(Refusal::Unestablished(
            "a v_cmpx_e64 destination field other than exec_lo",
        )),
        _ => Ok(()),
    }
}

/// The destinations of a vector or DS instruction (the operands llvm-mc
/// prints before its first source), and its sources.
pub fn split(inst: &Instruction) -> (&[Operand], &[Operand]) {
    let first_source = inst
        .operands
        .iter()
        .position(|o| !matches!(o.field, Field::Vdst | Field::Sdst | Field::Vcc))
        .unwrap_or(inst.operands.len());
    inst.operands.split_at(first_source)
}

/// Whether `op`'s sources take abs and neg, and then whether its result is
/// a float whose output modifier and clamp are run. A float opcode's do, as
/// do the half-float conversions', whose two are not run, and so do
/// `v_cndmask_b32`'s: LLVM gives its VOP3 form the float source modifiers
/// and folds a float negation or absolute value of either choice into
/// them, so they act on the sign bit as a float's do.
fn modified_sources(op: Lanewise) -> Option<bool> {
    match op {
        Lanewise::Float(op) | Lanewise::Half(op) => Some(op.clamps),
        Lanewise::FloatCompare(_)
        | Lanewise::HalfCompare(_)
        | Lanewise::Class
        | Lanewise::Select
        | Lanewise::ToHalf
        | Lanewise::OfHalf => Some(false),
        _ => None,
    }
}

/// The VOP3 abs and neg bits the sources of `inst` report: one bit a
/// source, where the opcode's table entry has the modifier.
fn source_bits(inst: &Instruction) -> (u8, u8) {
    let (_, sources) = split(inst);
    let bits = |set: fn(&InputMods) -> bool| {
        let sources = sources.iter().enumerate();
        sources.fold(0, |bits, (i, op)| bits | u8::from(set(&op.input)) << i)
    };
    (bits(|input| input.abs), bits(|input| input.neg))
}

/// Refuses the modifiers the interpreter does not apply: SDWA, source
/// modifiers (DPP16's too, which integer opcodes do not report), and any
/// VOP3 clamp, omod, abs or neg bit, or op_sel bit outside `op_sel_used`.
pub(crate) fn plain(inst: &Instruction, op_sel_used: u8) -> Result<(), Refusal> {
    modifiers(inst, op_sel_used, None)
}

/// As [`plain`], but for an opcode whose sources take abs and neg
/// (`float_result`: whether its result is a float, see
/// [`modified_sources`]): there the abs and neg of a source are applied
/// where the opcode's table entry has them, and so are the output modifier
/// and the clamp of a float result.
/// A bit set where the entry has none is still refused, and so is sext.
pub(crate) fn modifiers(
    inst: &Instruction,
    op_sel_used: u8,
    float_result: Option<bool>,
) -> Result<(), Refusal> {
    let (abs_applied, neg_applied) = match float_result {
        Some(_) => source_bits(inst),
        None => (0, 0),
    };
    // Every float result's table entry has both today: checked so that one
    // without has the bit refused, as abs and neg are.
    let applied = |modifier| float_result == Some(true) && inst.info.mods.contains(modifier);
    match inst.modifiers {
        Modifiers::Sdwa(_) => return Err(Refusal::Modifier("sdwa")),
        Modifiers::Dpp16(Dpp16 {
            source_mods: true, ..
        }) => return Err(Refusal::Modifier("DPP16 source neg or abs")),
        _ => {}
    }
    if let Modifiers::Vop3 {
        clamp,
        omod,
        op_sel,
        abs,
        neg,
        high,
        ..
    } = inst.modifiers
    {
        let unused = [
            (clamp && !applied(Mods::CLAMP), "clamp"),
            (omod != 0 && !applied(Mods::OMOD), "omod"),
            (op_sel & !op_sel_used != 0, "op_sel"),
            (abs != abs_applied, "abs"),
            (neg != neg_applied, "neg"),
            (high, "high"),
        ];
        if let Some((_, name)) = unused.iter().find(|(set, _)| *set) {
            return Err(Refusal::Modifier(name));
        }
    }
    let refused = |input: &InputMods| match float_result {
        // No float opcode's table entry has sext outside SDWA today.
        Some(_) => input.sext,
        None => *input != InputMods::default(),
    };
    if inst.operands.iter().any(|o| refused(&o.input)) {
        return Err(Refusal::Modifier("source abs, neg or sext"));
    }
    Ok(())
}
