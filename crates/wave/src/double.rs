//! Arithmetic of doubles, one lane: the sum (`v_add_f64`) and the conversion
//! to a single float (`v_cvt_f32_f64`).
//!
//! The results are IEEE 754's, by the host's own operations, as
//! [`float`](crate::float)'s are, and refused by value where those are: a NaN
//! in or out, a denormal in, and a result at or below the smallest normal that
//! is not an exact zero. Neither rests then on a mode no launch carries.
//!
//! A sum is rounded as the mode says of half floats and doubles, to nearest
//! even or toward zero ([`Wave64::half_toward_zero`](crate::Wave64)). By
//! which field a conversion is rounded is not established: LLVM sets that one
//! for it, Mesa the one of single floats (CREDITS.md). Both hold nearest even
//! but where doubles round toward zero, so there a value a single float does
//! not hold is refused ([`NARROWED`]).
//!
//! What a launch leaves in the mode is assumed, so a shader that holds one of
//! these is counted as `Hatch::ShaderApproximate`
//! ([`rests_on_half_mode`](crate::vector::rests_on_half_mode)).

use crate::access::{vgpr, vgpr_pair};
use crate::float::{DENORMAL, NAN};
use crate::vector::split;
use crate::Refusal;
use anaconda_rdna::Instruction;

/// What a conversion gives of a double that a single float does not hold
/// while doubles round toward zero (see the [module text](self)).
pub const NARROWED: Refusal =
    Refusal::Unestablished("a double rounded to a single float while doubles round toward zero");

/// The refusals of these opcodes, by which a lowered shader numbers them from
/// 1. The first two are [`float::REFUSALS`](crate::float::REFUSALS)'s.
pub const REFUSALS: [Refusal; 3] = [NAN, DENORMAL, NARROWED];

/// An opcode's result from its sources, a source it has not got a zero, and
/// whether doubles round toward zero. That of one dword is in the low one.
pub type Op = fn([f64; 2], bool) -> Result<u64, Refusal>;

/// The opcodes, by name.
pub const OPS: &[(&str, Op)] = &[("v_add_f64", add), ("v_cvt_f32_f64", narrowed)];

/// What opcode `name` computes, if it is one of these.
pub fn op(name: &str) -> Option<Op> {
    OPS.iter().find(|(n, _)| *n == name).map(|(_, op)| *op)
}

/// The VGPRs `inst` writes its result to, the low dword's first.
pub fn written(inst: &Instruction) -> Result<Vec<u8>, Refusal> {
    let (destinations, _) = split(inst);
    let dst = destinations.first().ok_or(Refusal::Operand)?;
    vgpr_pair(dst)
        .map(Vec::from)
        .or_else(|_| vgpr(dst).map(|reg| vec![reg]))
}

/// Refuses inputs outside the domain: a NaN first, then a denormal.
fn admit(inputs: [f64; 2]) -> Result<(), Refusal> {
    if inputs.iter().any(|a| a.is_nan()) {
        Err(NAN)
    } else if inputs.iter().any(|a| a.is_subnormal()) {
        Err(DENORMAL)
    } else {
        Ok(())
    }
}

fn add([a, b]: [f64; 2], toward_zero: bool) -> Result<u64, Refusal> {
    admit([a, b])?;
    let sum = a + b;
    if sum.is_nan() {
        return Err(NAN);
    }
    let sum = if toward_zero { cut([a, b], sum) } else { sum };
    // A zero sum is always exact.
    if sum != 0.0 && sum.abs() <= f64::MIN_POSITIVE {
        return Err(DENORMAL);
    }
    Ok(sum.to_bits())
}

/// `a + b` rounded toward zero, `sum` being it rounded to nearest.
fn cut([a, b]: [f64; 2], sum: f64) -> f64 {
    let (more, less) = if a.abs() < b.abs() { (b, a) } else { (a, b) };
    if more.is_infinite() {
        return sum;
    }
    // What rounding took from the sum (Dekker's two-sum): of one rounded to an
    // infinity one of the other sign, and the double below it is the largest.
    let lost = less - (sum - more);
    if lost != 0.0 && (lost > 0.0) != (sum > 0.0) {
        f64::from_bits(sum.to_bits() - 1)
    } else {
        sum
    }
}

fn narrowed([a, _]: [f64; 2], toward_zero: bool) -> Result<u64, Refusal> {
    admit([a, 0.0])?;
    let single = a as f32;
    if a != 0.0 && single.abs() <= f32::MIN_POSITIVE {
        return Err(DENORMAL);
    }
    if toward_zero && f64::from(single) != a {
        return Err(NARROWED);
    }
    Ok(single.to_bits().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_refusals_are_numbered_as_a_single_floats() {
        let [nan, denormal, ..] = crate::float::REFUSALS.map(|(_, refusal)| refusal);
        assert_eq!(REFUSALS[..2], [nan, denormal]);
    }

    /// The bits of a double's significand.
    const PLACES: u32 = f64::MANTISSA_DIGITS;

    /// `exact` rounded once to the 53 bits of a double.
    fn rounded(exact: i128, toward_zero: bool) -> f64 {
        let magnitude = exact.unsigned_abs();
        let drop = (u128::BITS - magnitude.leading_zeros()).saturating_sub(PLACES);
        let (kept, place) = ((magnitude >> drop) as u64, 1 << drop);
        // Twice what is dropped, against the place it is dropped from.
        let over = (2 * (magnitude % place)).cmp(&place);
        let up = !toward_zero && (over.is_gt() || over.is_eq() && kept % 2 == 1);
        // Both factors are whole numbers a double holds, and so is the product.
        let value = (kept + u64::from(up)) as f64 * place as f64;
        if exact < 0 {
            -value
        } else {
            value
        }
    }

    /// What this proves: a sum is the one of the numbers themselves, rounded
    /// once, each way, ties and cancelled terms among them.
    #[test]
    fn a_sum_is_the_exact_one_rounded_once() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bits: u32| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state.rotate_right((state >> 59) as u32) >> 1 & ((1 << bits) - 1)
        };
        for _ in 0..50_000 {
            // Whole numbers of 53 bits, some of them zeros at the end, up to
            // 63 places apart.
            let [a, b] = [(); 2].map(|()| {
                let bits = next(PLACES - 1) | 1 << (PLACES - 1);
                let zeros = (next(6) as u32).min(PLACES - 1);
                let whole = i128::from(bits >> zeros << zeros) << next(6);
                if next(1) == 1 {
                    -whole
                } else {
                    whole
                }
            });
            for toward_zero in [false, true] {
                let want = rounded(a + b, toward_zero).to_bits();
                let got = add([a as f64, b as f64], toward_zero);
                assert_eq!(got, Ok(want), "{a:#x} + {b:#x}, {toward_zero}");
            }
        }
    }
}
