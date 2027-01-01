//! Single-float arithmetic, one lane.
//!
//! The results are IEEE binary32 results, computed by the host's own
//! float operations in the default float environment Rust assumes (round to
//! nearest even, denormals kept), inside a domain where they depend on
//! neither a NaN's payload nor the console's float mode. That mode (rounding, denormals,
//! the IEEE and clamp bits) is part of the program resource register the
//! title writes with a draw's state (LLVM's `SIDefines.h` names its
//! fields `FLOAT_MODE`, `IEEE_MODE` and `DX10_CLAMP`), which no launch
//! carries yet, and `s_setreg_imm32_b32` runs only when it keeps single
//! floats rounding to nearest even ([`crate::scalar::set_mode`]), so no
//! write changes what the float work assumes of the mode: nearest-even
//! rounding, and denormals refused by value whichever way it sets them.
//! Outside the domain a lane refuses by value:
//! [`NAN`], [`DENORMAL`], [`SIGNED_ZERO`], [`FRACT_ONE`] and
//! [`OUT_OF_RANGE`]. They are lifted when the register reaches the launch.
//!
//! Two classes of result are not established and are counted as
//! `Hatch::ShaderApproximate` by the shader that holds one ([`Basis`]):
//! those that round, which assume the mode rounds to nearest even, and the
//! reciprocal and roots, which the console gives to about one unit in the
//! last place and which run here as a stand-in: the reciprocal and the
//! square root correctly rounded, and `v_rsq_f32` as the reciprocal of
//! that root, so rounded twice. Over every single float that is never
//! more than one unit in the last place from the correctly rounded value,
//! and under 1.5 from the true one. The power of two and the base-two
//! logarithm, which the console also gives to about one unit, run as the
//! stand-ins of [`power`], in integers, within 0.51 units of the true
//! value, and so do the sine and the cosine ([`turn`]), for which no
//! reference says how near the console's are.
//!
//! Each opcode checks a lane's inputs for a NaN, then for a denormal, then
//! its result, so a lane has one reason to stop.

use crate::Refusal;
use anaconda_rdna::InputMods;
use std::cmp::Ordering;

/// What the interpreter gives a NaN read by float arithmetic, or a NaN
/// result (infinity less infinity, zero times infinity, the root of a
/// negative): which NaN the hardware gives, and whether it quiets a
/// signalling one, depends on the float mode.
pub const NAN: Refusal = Refusal::Unestablished("a NaN in or out of float arithmetic");

/// What it gives a denormal read by float arithmetic, and a result that is
/// not an exact zero and whose magnitude is at or below the smallest
/// normal: the float mode says whether denormals are kept. The smallest
/// normal itself is refused as a result so that one rule covers a result
/// that rounds up to it; the rule has no exception among sums, products,
/// fractions, reciprocals and roots, so the smallest normal plus zero is
/// refused too. A minimum, maximum or median is not such a result: it is
/// one of its inputs as it was, the smallest normal included.
pub const DENORMAL: Refusal = Refusal::Unestablished(
    "a denormal in, or a result at or below the smallest normal out of, float arithmetic",
);

/// What it gives a minimum, maximum or median of zeros of both signs, and
/// a clamp of -0: how the hardware orders -0 and +0 is not established.
pub const SIGNED_ZERO: Refusal = Refusal::Unestablished(
    "zeros of both signs in a float minimum, maximum or median, or a clamp of -0",
);

/// What it gives `v_fract_f32` of a value whose fraction rounds to 1.0.
/// LLVM folds `min(x - floor(x), the float below 1.0)` into the opcode
/// (`AMDGPUCodeGenPrepare.cpp`), which says the hardware stays below 1.0;
/// until that is ruled on, the case is refused rather than clamped.
pub const FRACT_ONE: Refusal =
    Refusal::Unestablished("v_fract_f32 of a value whose fraction rounds to 1.0");

/// What it gives a float converted to an integer it does not fit, and
/// every infinity: that the hardware saturates is not established here.
pub const OUT_OF_RANGE: Refusal =
    Refusal::Unestablished("a float past the range of the integer it is converted to");

/// The refusals of float arithmetic with the names a lowered shader knows
/// them by; a refusal's number there is its place here, from 1.
pub const REFUSALS: [(&str, Refusal); 5] = [
    ("FLOAT_NAN", NAN),
    ("FLOAT_DENORMAL", DENORMAL),
    ("FLOAT_SIGNED_ZERO", SIGNED_ZERO),
    ("FLOAT_FRACT_ONE", FRACT_ONE),
    ("FLOAT_OUT_OF_RANGE", OUT_OF_RANGE),
];

/// The sign bit.
pub(crate) const SIGN: u32 = 1 << 31;
/// The bits of an infinity's magnitude.
pub const INFINITY: u32 = 0x7f80_0000;
/// The smallest normal's magnitude.
const MIN_NORMAL: u32 = 0x0080_0000;
/// 1.0.
const ONE: u32 = 0x3f80_0000;
/// 2^31 and 2^32, the first floats past the 32-bit integers.
const I32_END: f32 = 2_147_483_648.0;
const U32_END: f32 = 4_294_967_296.0;

/// How far a float opcode's result is established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// The result is the hardware's whatever its float mode.
    Exact,
    /// The result rounds, and is the hardware's while its mode rounds to
    /// nearest even: what compilers program for shaders, but not read
    /// from the title's draw state yet.
    NearestEven,
    /// The hardware's result is approximate and no reference gives it: a
    /// stand-in runs, correctly rounded but for `v_rsq_f32`, which rounds
    /// twice, and `v_exp_f32`, `v_log_f32`, `v_sin_f32` and `v_cos_f32`,
    /// within 0.51 units ([`power`], [`turn`]; the module's text).
    StandIn,
}

/// Where a float opcode's third value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Third {
    /// It has none.
    None,
    /// Its third source.
    Source,
    /// Its destination's value before the instruction (`v_fmac_f32`).
    Destination,
}

/// A float opcode: one lane's result from up to three values.
#[derive(Clone, Copy)]
pub struct Op {
    /// The result, or why the lane has none. Values the opcode does not
    /// read are ignored.
    pub run: fn([u32; 3]) -> Result<u32, Refusal>,
    /// Where the third value comes from.
    pub third: Third,
    /// Whether a VOP3 clamp applies to the result: a float result's, but
    /// for a byte made a float, which takes no modifier.
    pub clamps: bool,
    /// The refusals `run` can give, in the order it checks them.
    pub refusals: &'static [Refusal],
    /// How far the result is established.
    pub basis: Basis,
}

impl Op {
    /// The refusals a lane can stop for, in the order they are checked:
    /// the opcode's own, then a clamp's.
    pub fn stops(&self, clamped: bool) -> Vec<Refusal> {
        let mut stops = self.refusals.to_vec();
        if clamped && !stops.contains(&SIGNED_ZERO) {
            stops.push(SIGNED_ZERO);
        }
        stops
    }
}

fn float(bits: u32) -> f32 {
    f32::from_bits(bits)
}

/// Whether a float's bits are a NaN, of either sign.
pub fn is_nan(bits: u32) -> bool {
    bits & !SIGN > INFINITY
}

fn is_zero(bits: u32) -> bool {
    bits & !SIGN == 0
}

fn is_denormal(bits: u32) -> bool {
    !is_zero(bits) && bits & !SIGN < MIN_NORMAL
}

/// Refuses inputs outside the domain: a NaN first, then a denormal.
fn admit(inputs: &[u32]) -> Result<(), Refusal> {
    if inputs.iter().any(|bits| is_nan(*bits)) {
        Err(NAN)
    } else if inputs.iter().any(|bits| is_denormal(*bits)) {
        Err(DENORMAL)
    } else {
        Ok(())
    }
}

/// The bits of a result inside the domain. `zero_is_exact`: a zero result
/// is the exact one rather than a value too small to hold.
fn settle(result: f32, zero_is_exact: bool) -> Result<u32, Refusal> {
    let bits = result.to_bits();
    let magnitude = bits & !SIGN;
    if result.is_nan() {
        Err(NAN)
    } else if magnitude == 0 && !zero_is_exact || magnitude != 0 && magnitude <= MIN_NORMAL {
        Err(DENORMAL)
    } else {
        Ok(bits)
    }
}

/// `a + b`. A zero sum of floats is always exact.
fn add(a: u32, b: u32) -> Result<u32, Refusal> {
    admit(&[a, b])?;
    settle(float(a) + float(b), true)
}

fn multiply(a: u32, b: u32) -> Result<u32, Refusal> {
    admit(&[a, b])?;
    settle(float(a) * float(b), is_zero(a) || is_zero(b))
}

/// `a * b` by the legacy rule: a zero times anything, a NaN, an infinity
/// or a denormal included, is +0 (the RDNA 2 ISA guide's
/// `V_MUL_LEGACY_F32`, "DX9 rules"; LLVM folds it to +0). Otherwise a
/// product as [`multiply`] gives it.
fn legacy_multiply(a: u32, b: u32) -> Result<u32, Refusal> {
    if is_zero(a) || is_zero(b) {
        return Ok(0);
    }
    multiply(a, b)
}

/// `a * b + c`, rounded once.
fn fused([a, b, c]: [u32; 3]) -> Result<u32, Refusal> {
    admit(&[a, b, c])?;
    // The product of two singles is exact as a double.
    let exact_zero = f64::from(float(a)) * f64::from(float(b)) == -f64::from(float(c));
    settle(float(a).mul_add(float(b), float(c)), exact_zero)
}

/// Refuses what a minimum, maximum or median has no established order
/// for: a NaN, a denormal, zeros of both signs.
fn ordered(inputs: &[u32]) -> Result<(), Refusal> {
    admit(inputs)?;
    let mut zeros = inputs.iter().filter(|bits| is_zero(**bits));
    let first = zeros.next();
    if zeros.any(|zero| Some(zero) != first) {
        return Err(SIGNED_ZERO);
    }
    Ok(())
}

// Equal values have equal bits once `ordered` has passed, so which of two
// equal operands these give does not matter.
fn lesser(a: u32, b: u32) -> u32 {
    if float(b) < float(a) {
        b
    } else {
        a
    }
}

fn greater(a: u32, b: u32) -> u32 {
    if float(a) < float(b) {
        b
    } else {
        a
    }
}

/// A rounding to a whole number; the sign of a zero result is the
/// input's.
fn whole(a: u32, round: fn(f32) -> f32) -> Result<u32, Refusal> {
    admit(&[a])?;
    Ok(round(float(a)).to_bits())
}

/// `a - floor(a)`, rounded.
fn fraction(a: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    let value = float(a);
    let bits = settle(value - value.floor(), true)?;
    if bits == ONE {
        return Err(FRACT_ONE);
    }
    Ok(bits)
}

/// `a` toward zero as an integer of the range `first..end`. A denormal
/// gives 0 whether the mode keeps denormals or not.
fn to_integer(a: u32, first: f32, end: f32) -> Result<f32, Refusal> {
    let value = float(a).trunc();
    if value.is_nan() {
        Err(NAN)
    } else if value < first || value >= end {
        Err(OUT_OF_RANGE)
    } else {
        Ok(value)
    }
}

/// Byte `index` of `a`, from the low byte, as a float: a whole number up
/// to 255, so exact whatever the float mode (`v_cvt_f32_ubyte0`..`3`; the
/// vendor's reference guide gives byte `n` as bits `8n + 7` to `8n`,
/// CREDITS.md).
fn byte(a: u32, index: u32) -> Result<u32, Refusal> {
    Ok(f32::from((a >> (index * u8::BITS)) as u8).to_bits())
}

fn reciprocal(a: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    // A zero quotient is exact: only an infinity gives one.
    settle(1.0 / float(a), true)
}

fn square_root(a: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    settle(float(a).sqrt(), true)
}

/// `v_fma_f32`: `a * b + c`, rounded once; `v_fma_mix_f32` runs it too.
pub const FUSED: Op = Op {
    third: Third::Source,
    ..rounded(fused)
};

/// The refusals of arithmetic that reads floats and gives one.
const ARITHMETIC: &[Refusal] = &[NAN, DENORMAL];
/// Those of the opcodes that order their operands.
const ORDERING: &[Refusal] = &[NAN, DENORMAL, SIGNED_ZERO];

/// An opcode whose float result is the hardware's whatever its mode.
const fn exact(run: fn([u32; 3]) -> Result<u32, Refusal>, refusals: &'static [Refusal]) -> Op {
    Op {
        run,
        third: Third::None,
        clamps: true,
        refusals,
        basis: Basis::Exact,
    }
}

/// An opcode whose float result rounds.
const fn rounded(run: fn([u32; 3]) -> Result<u32, Refusal>) -> Op {
    Op {
        basis: Basis::NearestEven,
        ..exact(run, ARITHMETIC)
    }
}

/// An opcode that runs as a stand-in for the hardware's result.
const fn stand_in(run: fn([u32; 3]) -> Result<u32, Refusal>) -> Op {
    Op {
        basis: Basis::StandIn,
        ..exact(run, ARITHMETIC)
    }
}

/// A byte made a float: nothing is refused by value, and a clamp of the
/// result is not applied (the modifier is refused).
const fn of_byte(run: fn([u32; 3]) -> Result<u32, Refusal>) -> Op {
    Op {
        clamps: false,
        ..exact(run, &[])
    }
}

/// The single-float opcodes, by name without `_e32`/`_e64`. Deleting a
/// row refuses its opcode again.
pub const OPS: &[(&str, Op)] = &[
    ("v_add_f32", rounded(|[a, b, _]| add(a, b))),
    ("v_sub_f32", rounded(|[a, b, _]| add(a, b ^ SIGN))),
    ("v_subrev_f32", rounded(|[a, b, _]| add(b, a ^ SIGN))),
    ("v_mul_f32", rounded(|[a, b, _]| multiply(a, b))),
    (
        "v_mul_legacy_f32",
        rounded(|[a, b, _]| legacy_multiply(a, b)),
    ),
    ("v_fma_f32", FUSED),
    (
        "v_fmac_f32",
        Op {
            third: Third::Destination,
            ..rounded(fused)
        },
    ),
    (
        "v_min_f32",
        exact(
            |[a, b, _]| ordered(&[a, b]).map(|()| lesser(a, b)),
            ORDERING,
        ),
    ),
    (
        "v_max_f32",
        exact(
            |[a, b, _]| ordered(&[a, b]).map(|()| greater(a, b)),
            ORDERING,
        ),
    ),
    (
        "v_min3_f32",
        Op {
            third: Third::Source,
            ..exact(
                |[a, b, c]| ordered(&[a, b, c]).map(|()| lesser(lesser(a, b), c)),
                ORDERING,
            )
        },
    ),
    (
        "v_max3_f32",
        Op {
            third: Third::Source,
            ..exact(
                |[a, b, c]| ordered(&[a, b, c]).map(|()| greater(greater(a, b), c)),
                ORDERING,
            )
        },
    ),
    (
        "v_med3_f32",
        Op {
            third: Third::Source,
            ..exact(
                |[a, b, c]| {
                    ordered(&[a, b, c]).map(|()| greater(lesser(a, b), lesser(greater(a, b), c)))
                },
                ORDERING,
            )
        },
    ),
    (
        "v_trunc_f32",
        exact(|[a, _, _]| whole(a, f32::trunc), ARITHMETIC),
    ),
    (
        "v_floor_f32",
        exact(|[a, _, _]| whole(a, f32::floor), ARITHMETIC),
    ),
    (
        "v_ceil_f32",
        exact(|[a, _, _]| whole(a, f32::ceil), ARITHMETIC),
    ),
    (
        "v_rndne_f32",
        exact(|[a, _, _]| whole(a, f32::round_ties_even), ARITHMETIC),
    ),
    (
        "v_fract_f32",
        Op {
            refusals: &[NAN, DENORMAL, FRACT_ONE],
            ..rounded(|[a, _, _]| fraction(a))
        },
    ),
    (
        "v_cvt_f32_i32",
        Op {
            refusals: &[],
            ..rounded(|[a, _, _]| Ok((a as i32 as f32).to_bits()))
        },
    ),
    (
        "v_cvt_f32_u32",
        Op {
            refusals: &[],
            ..rounded(|[a, _, _]| Ok((a as f32).to_bits()))
        },
    ),
    ("v_cvt_f32_ubyte0", of_byte(|[a, _, _]| byte(a, 0))),
    ("v_cvt_f32_ubyte1", of_byte(|[a, _, _]| byte(a, 1))),
    ("v_cvt_f32_ubyte2", of_byte(|[a, _, _]| byte(a, 2))),
    ("v_cvt_f32_ubyte3", of_byte(|[a, _, _]| byte(a, 3))),
    (
        "v_cvt_i32_f32",
        Op {
            clamps: false,
            ..exact(
                |[a, _, _]| to_integer(a, -I32_END, I32_END).map(|value| value as i32 as u32),
                &[NAN, OUT_OF_RANGE],
            )
        },
    ),
    (
        "v_cvt_u32_f32",
        Op {
            clamps: false,
            ..exact(
                |[a, _, _]| to_integer(a, 0.0, U32_END).map(|value| value as u32),
                &[NAN, OUT_OF_RANGE],
            )
        },
    ),
    ("v_rcp_f32", stand_in(|[a, _, _]| reciprocal(a))),
    ("v_rcp_iflag_f32", stand_in(|[a, _, _]| reciprocal(a))),
    (
        "v_rsq_f32",
        stand_in(|[a, _, _]| square_root(a).and_then(reciprocal)),
    ),
    ("v_sqrt_f32", stand_in(|[a, _, _]| square_root(a))),
    ("v_exp_f32", stand_in(|[a, _, _]| power::exp(a))),
    ("v_log_f32", stand_in(|[a, _, _]| power::log(a))),
    ("v_sin_f32", stand_in(|[a, _, _]| turn::sine(a))),
    ("v_cos_f32", stand_in(|[a, _, _]| turn::cosine(a))),
];

/// The relations of two floats, as the bits of a compare's condition.
pub const LESS: u8 = 1 << 0;
/// Source 0 equals source 1; -0 equals +0.
pub const EQUAL: u8 = 1 << 1;
/// Source 0 is the greater.
pub const GREATER: u8 = 1 << 2;
/// One of them is a NaN.
pub const UNORDERED: u8 = 1 << 3;
/// Every relation: the condition of `tru`.
pub const ANY_RELATION: u8 = LESS | EQUAL | GREATER | UNORDERED;

/// The single-float compares, by name after `v_cmp_`/`v_cmpx_`. A
/// condition's place is its opcode number and the relations it holds for:
/// [`LESS`], [`EQUAL`], [`GREATER`] and [`UNORDERED`].
pub const COMPARES: [&str; 16] = [
    "f_f32", "lt_f32", "eq_f32", "le_f32", "gt_f32", "lg_f32", "ge_f32", "o_f32", "u_f32",
    "nge_f32", "nlg_f32", "ngt_f32", "nle_f32", "neq_f32", "nlt_f32", "tru_f32",
];

/// Which of the four relations `a` has to `b`.
pub fn relation(a: u32, b: u32) -> u8 {
    match float(a).partial_cmp(&float(b)) {
        Some(Ordering::Less) => LESS,
        Some(Ordering::Equal) => EQUAL,
        Some(Ordering::Greater) => GREATER,
        None => UNORDERED,
    }
}

/// The refusals of the compare with condition `relations`: a denormal,
/// which the float mode may read as zero. `f` and `tru` read nothing. A
/// NaN is unordered whatever the mode, so it is compared.
pub fn compare_refusals(relations: u8) -> &'static [Refusal] {
    if relations == 0 || relations == ANY_RELATION {
        &[]
    } else {
        &[DENORMAL]
    }
}

/// Whether `a` has one of `relations` to `b`.
pub fn compare(relations: u8, a: u32, b: u32) -> Result<bool, Refusal> {
    if !compare_refusals(relations).is_empty() && (is_denormal(a) || is_denormal(b)) {
        return Err(DENORMAL);
    }
    Ok(relations & relation(a, b) != 0)
}

/// A half float's fraction bits, its exponent field of an infinity or a
/// NaN, and a single float's exponent field less a half float's of the
/// same power of two (127 - 15).
const HALF_FRACTION_BITS: u32 = 10;
const HALF_EXPONENT_MAX: u32 = 0x1f;
const HALF_REBIAS: u32 = 112;
/// Bits of a single float's fraction.
const SINGLE_FRACTION_BITS: u32 = 23;
/// A quiet single NaN's magnitude.
const QUIET_NAN: u32 = 0x7fc0_0000;

/// Half float `half` (its low word) as a single float: exact for a zero,
/// a normal and an infinity. A half denormal gives the smallest single
/// denormal of its sign and a half NaN a quiet NaN of its sign, so either
/// is refused as float arithmetic refuses a single one.
pub fn of_half(half: u32) -> u32 {
    let sign = (half >> (u16::BITS - 1) & 1) << (u32::BITS - 1);
    let exponent = half >> HALF_FRACTION_BITS & HALF_EXPONENT_MAX;
    let fraction = half & ((1 << HALF_FRACTION_BITS) - 1);
    let magnitude = match (exponent, fraction) {
        (0, 0) => 0,
        (0, _) => 1,
        (HALF_EXPONENT_MAX, 0) => INFINITY,
        (HALF_EXPONENT_MAX, _) => QUIET_NAN,
        _ => {
            (exponent + HALF_REBIAS) << SINGLE_FRACTION_BITS
                | fraction << (SINGLE_FRACTION_BITS - HALF_FRACTION_BITS)
        }
    };
    sign | magnitude
}

/// `bits` as a source with `input`'s modifiers reads them: the absolute
/// value first, then the negation.
pub fn modified(bits: u32, input: InputMods) -> u32 {
    modified_at(SIGN, bits, input)
}

/// [`modified`], of the half float in `bits`' low word.
pub fn modified_half(bits: u32, input: InputMods) -> u32 {
    modified_at(1 << (u16::BITS - 1), bits, input)
}

fn modified_at(sign: u32, bits: u32, input: InputMods) -> u32 {
    let bits = if input.abs { bits & !sign } else { bits };
    if input.neg {
        bits ^ sign
    } else {
        bits
    }
}

/// A float result clamped to 0..1. No NaN reaches a clamp: every opcode
/// with a float result refuses one.
pub fn clamped(bits: u32) -> Result<u32, Refusal> {
    if bits == SIGN {
        Err(SIGNED_ZERO)
    } else if bits & SIGN != 0 {
        Ok(0)
    } else {
        Ok(bits.min(ONE))
    }
}

pub mod power;
pub mod turn;

#[cfg(test)]
mod tests;
