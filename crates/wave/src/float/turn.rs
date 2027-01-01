//! The stand-ins for `v_sin_f32` and `v_cos_f32`, the sine and cosine of a
//! single float that counts turns.
//!
//! The RDNA 2 ISA guide gives the unit (the sine is of the value times two
//! pi) and five results of each, and does not say how near the console's
//! others are to the true value. So these run as the power and the
//! logarithm do ([`super::power`]), in integers up to the last rounding, and
//! the lowered shader (`float.hlsl`) follows them step for step: a reduction
//! that drops nothing, a short series and one rounding to nearest even. Over every reduced value the
//! result is within 0.508 units in the last place of the true one. A shader
//! that holds either is counted as approximate (`Basis::StandIn`).
//!
//! The guide's results hold: an infinity gives a NaN, refused; the sine
//! keeps a zero's sign; a quarter turn gives 1 and 0; and the lowest finite
//! float, a whole number of turns, gives +0 and 1. From that last one it is
//! taken that every whole number of turns does, whatever its sign, and that
//! a half turn's sine and three quarters' cosine are +0 too.

use super::power::{pack, FRACTION_BITS, HIDDEN};
use super::{admit, Refusal, INFINITY, NAN, ONE, SIGN};

/// A float of exponent field `f` is a whole multiple of `2^(f - 150)`.
const WHOLE_FIELD: u32 = 150;
/// The exponent field of 1/8, whose last fraction bit is `2^-26`.
const EIGHTH_FIELD: u32 = 124;
/// Bits of a turn, a quarter and an eighth of one in units of `2^-26`.
const TURN_BITS: u32 = 26;
const QUARTER_BITS: u32 = 24;
const EIGHTH_BITS: u32 = 23;

/// A rest of field `f` is a multiple of `2^(f - 150)`, so 64 times its
/// square is one of `2^(2f - 294)`: shifted right by this less `2f`, of
/// `2^-31`.
const SQUARE_SHIFT: u32 = 263;
/// Bits of that square: 1.0, an eighth of a turn's, is `2^31`.
const SQUARE_BITS: u32 = 31;
/// Bits of the square times a series, whose 1.0 is `2^32`.
const PRODUCT_BITS: u32 = 63;
/// Bits of the sine over the rest: 1.0 is `2^37`, so that a significand
/// times the largest, two pi, fits 64 bits.
const SLOPE_BITS: u32 = 37;

/// Two pi as a multiple of `2^-37`, rounded to nearest; with the series,
/// worked out to 80 digits apart from this crate.
pub const TWO_PI: u64 = 0x00c9_0fda_a221;

/// `(2 pi)^(2k + 1) / (2k + 1)! / 64^k` for `k` 1 to 5, as multiples of
/// `2^-32`, rounded to nearest: the terms of `sin(2 pi r) / r` past the
/// first, in 64 times `r` squared. They alternate in sign.
pub const SINE_SERIES: [u32; 5] = [
    0xa55d_e731,
    0x0519_af1a,
    0x0013_2d2d,
    0x0000_2a0f,
    0x0000_003c,
];

/// `(2 pi)^(2k) / (2k)! / 64^k` for `k` 1 to 5, the same way: the terms of
/// `cos(2 pi r)` past the first.
pub const COSINE_SERIES: [u32; 5] = [
    0x4ef4_f327,
    0x040f_07c2,
    0x0015_5d3c,
    0x0000_3c3f,
    0x0000_006a,
];

/// The sine of `a` turns.
pub fn sine(a: u32) -> Result<u32, Refusal> {
    turned(a, 0)
}

/// The cosine of `a` turns: the sine a quarter further, of either sign.
pub fn cosine(a: u32) -> Result<u32, Refusal> {
    turned(a & !SIGN, 1)
}

/// The sine of `a` turns and `quarter` quarters.
fn turned(a: u32, mut quarter: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    let magnitude = a & !SIGN;
    if magnitude == 0 {
        return Ok(if quarter == 0 { a } else { ONE });
    }
    if magnitude == INFINITY {
        return Err(NAN);
    }
    // |a| less the nearest quarter turn, at most an eighth: `rest` times
    // 2^(field - 150), exact.
    let mut field = magnitude >> FRACTION_BITS;
    let mut rest = magnitude & (HIDDEN - 1) | HIDDEN;
    let mut below = false;
    if field >= EIGHTH_FIELD {
        // In units of 2^-26, whole turns dropped.
        let shift = field - EIGHTH_FIELD;
        let turn = if shift < TURN_BITS {
            (rest << shift) & ((1 << TURN_BITS) - 1)
        } else {
            0
        };
        let nearest = (turn + (1 << EIGHTH_BITS)) >> QUARTER_BITS;
        let centre = nearest << QUARTER_BITS;
        below = turn < centre;
        rest = turn.abs_diff(centre);
        quarter += nearest;
        field = EIGHTH_FIELD;
    }
    let shift = (SQUARE_SHIFT - 2 * field).min(u64::BITS - 1);
    let square = ((u64::from(rest) * u64::from(rest)) >> shift) as u32;
    let odd = quarter & 1 != 0;
    let terms = if odd { &COSINE_SERIES } else { &SINE_SERIES };
    // Horner's rule, every partial sum positive.
    let mut series = terms[4];
    for term in terms[..4].iter().rev() {
        series = term - ((u64::from(square) * u64::from(series)) >> SQUARE_BITS) as u32;
    }
    let product = u64::from(square) * u64::from(series);
    let sign = if quarter & 2 != 0 { a ^ SIGN } else { a } & SIGN;
    if odd {
        return pack(sign, (1 << PRODUCT_BITS) - product, -(PRODUCT_BITS as i32));
    }
    if rest == 0 {
        return Ok(0);
    }
    let sign = if below { sign ^ SIGN } else { sign };
    let slope = TWO_PI - (product >> (PRODUCT_BITS - SLOPE_BITS));
    pack(
        sign,
        u64::from(rest) * slope,
        field as i32 - (WHOLE_FIELD + SLOPE_BITS) as i32,
    )
}

#[cfg(test)]
mod tests;
