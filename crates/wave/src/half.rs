//! Half-float arithmetic, of one value (`v_add_f16`) or of each word of a
//! dword (`v_pk_add_f16`).
//!
//! A single float holds every half float exactly, so each source is widened
//! to one, the operation runs there, and its result is rounded to a half
//! float as the wave's mode says ([`crate::mix::Plan`]). For a product, which
//! a single float holds whole, and for a minimum, a maximum and a whole
//! number that is the one rounding the vendor's guide gives (CREDITS.md).
//! Two roundings of a sum would not be, so a sum is first rounded to odd
//! ([`fused`]), after which a rounding to at least two bits fewer gives what
//! it gives of the sum itself (CREDITS.md). The reciprocal, the root, the
//! power of two, the sine and the cosine are the single floats' stand-ins,
//! rounded: the guide gives the console's 0.51 units in the last place for
//! the first three and nothing for the others.
//!
//! A half denormal is read and given as the value it is, as
//! [`half_rounded`](crate::vector) says, so a shader that holds one of these
//! opcodes, or a compare of half floats, is counted as
//! `Hatch::ShaderApproximate`. Nothing else is refused by value than by the
//! single-float opcode: a NaN, and zeros of both signs where values are
//! ordered.
//!
//! Without SDWA a source is its operand's low word, or the word op_sel names,
//! and the result is written to the low word, or the one op_sel names; the
//! other word is kept. SDWA names words by its selects. A packed opcode reads
//! op_sel's words for the low result and op_sel_hi's for the high one.
//!
//! Refused by name: a byte as a half float, a modifier bit the opcode does
//! not take, a clamp given by SDWA, an output modifier, whose effect rests on
//! a field of the mode that is not carried, the abs and neg of a source DPP16
//! moves, and the high word of an inline constant
//! ([`INLINE_HIGH_WORD`](crate::access::INLINE_HIGH_WORD)).

use crate::access::has_high_word;
use crate::float::{self, Basis, Op, Output, Third, INFINITY, NAN, ONE, SIGN};
use crate::mix::{whole, Part, Plan, Value};
use crate::sdwa::{Field, SubDword};
use crate::vector::{modifiers, split};
use crate::Refusal;
use anaconda_rdna::table::Mods;
use anaconda_rdna::{InputMods, Instruction, Modifiers, Operand};

/// The table's op_sel modifiers and each one's bit: the sources' three, then
/// the result's.
const OP_SELS: [(Mods, u8); 4] = [
    (Mods::OPSEL0, 1 << 0),
    (Mods::OPSEL1, 1 << 1),
    (Mods::OPSEL2, 1 << 2),
    (Mods::OPSEL3, 1 << 3),
];

/// A sum of half floats as a single float, rounded to odd.
const fn sum(run: fn([u32; 3]) -> Result<u32, Refusal>, third: Third) -> Op {
    Op {
        run,
        third,
        clamps: true,
        refusals: &[NAN],
        basis: Basis::NearestEven,
    }
}

/// The operations on widened half floats that no single-float opcode gives,
/// by the name the lowering has for each.
pub const OPS: &[(&str, Op)] = &[
    (
        "v_add_f16",
        sum(|[a, b, _]| fused([a, ONE, b]), Third::None),
    ),
    (
        "v_sub_f16",
        sum(|[a, b, _]| fused([a, ONE, b ^ SIGN]), Third::None),
    ),
    ("v_fma_f16", sum(fused, Third::Source)),
    (
        "v_exp_f16",
        Op {
            basis: Basis::StandIn,
            ..sum(|[a, _, _]| power(a), Third::None)
        },
    ),
];

/// The half-float opcode that adds to its destination.
const ACCUMULATES: &str = "v_fmac_f16";

/// Each half-float opcode and the operation it runs: one of [`OPS`] or of
/// [`float::OPS`]. Deleting a row refuses its opcode again.
pub const RUN_AS: &[(&str, &str)] = &[
    ("v_add_f16", "v_add_f16"),
    ("v_pk_add_f16", "v_add_f16"),
    ("v_sub_f16", "v_sub_f16"),
    ("v_mul_f16", "v_mul_f32"),
    ("v_pk_mul_f16", "v_mul_f32"),
    ("v_fma_f16", "v_fma_f16"),
    (ACCUMULATES, "v_fma_f16"),
    ("v_pk_fma_f16", "v_fma_f16"),
    ("v_min_f16", "v_min_f32"),
    ("v_pk_min_f16", "v_min_f32"),
    ("v_max_f16", "v_max_f32"),
    ("v_pk_max_f16", "v_max_f32"),
    ("v_trunc_f16", "v_trunc_f32"),
    ("v_rcp_f16", "v_rcp_f32"),
    ("v_sqrt_f16", "v_sqrt_f32"),
    ("v_exp_f16", "v_exp_f16"),
    ("v_sin_f16", "v_sin_f32"),
    ("v_cos_f16", "v_cos_f32"),
];

/// What half-float opcode `name` runs, and the name of it.
pub fn op(name: &str) -> Option<(&'static str, Op)> {
    let (_, called) = RUN_AS.iter().find(|(n, _)| *n == name)?;
    let mut ops = OPS.iter().chain(float::OPS);
    let (_, op) = ops.find(|(n, _)| n == called)?;
    let third = if name == ACCUMULATES {
        Third::Destination
    } else {
        op.third
    };
    Some((called, Op { third, ..*op }))
}

/// `a * b + c` of widened half floats as a single float, rounded to odd: the
/// sum itself where a single float holds it, else the one of the two around
/// it whose last bit is set.
fn fused(values: [u32; 3]) -> Result<u32, Refusal> {
    let [a, b, c] = values.map(f32::from_bits);
    // Exact: two significands of 11 bits.
    let product = a * b;
    let sum = product + c;
    if sum.is_nan() {
        return Err(NAN);
    }
    let bits = sum.to_bits();
    if sum.is_infinite() {
        return Ok(bits);
    }
    // What rounding to nearest took from the sum (Knuth's two-sum).
    let rest = sum - product;
    let lost = (product - (sum - rest)) + (c - rest);
    Ok(if lost == 0.0 || bits & 1 == 1 {
        bits
    } else if (lost > 0.0) == (sum > 0.0) {
        bits + 1
    } else {
        bits - 1
    })
}

/// 64.0. Two to its power, and to its opposite's, is past every half float.
const MOST_POWER: u32 = 0x4280_0000;

/// Two to the power `a`, a widened half float: of a finite one past
/// [`MOST_POWER`] as of that, which gives the same half float and stays clear
/// of the single floats' ends.
fn power(a: u32) -> Result<u32, Refusal> {
    let magnitude = a & !SIGN;
    float::power::exp(if (MOST_POWER..INFINITY).contains(&magnitude) {
        a & SIGN | MOST_POWER
    } else {
        a
    })
}

/// `word` of 16-bit `source`, or the byte of it, where what it holds is
/// established.
pub(crate) fn read_word(source: &Operand, word: Field) -> Result<Field, Refusal> {
    if word.shift >= u16::BITS {
        has_high_word(source)?;
    }
    Ok(word)
}

/// The word of half-float `source` SDWA select `code` names: a whole dword's
/// is its low one.
pub(crate) fn selected(source: &Operand, code: u8) -> Result<Field, Refusal> {
    match Field::of(code)? {
        field if field.whole() => Ok(Field::LOW_WORD),
        field if field.width == u16::BITS => read_word(source, field),
        _ => Err(Refusal::Modifier("sdwa byte of a half float")),
    }
}

/// The words `inst` writes its results to, in order.
fn written(inst: &Instruction) -> Result<Vec<SubDword>, Refusal> {
    let low = SubDword::half_result(Field::LOW_WORD);
    Ok(match &inst.modifiers {
        Modifiers::Vop3p {
            op_sel,
            neg_lo,
            neg_hi,
            ..
        } => {
            // A bit of a source the opcode has not got.
            let (_, sources) = split(inst);
            for (bits, name) in [(*op_sel, "op_sel"), (neg_lo | neg_hi, "neg")] {
                if bits >> sources.len() != 0 {
                    return Err(Refusal::Modifier(name));
                }
            }
            vec![low, SubDword::half_result(Field::HIGH_WORD)]
        }
        Modifiers::Sdwa(sdwa) => vec![SubDword::written(sdwa, true)?],
        Modifiers::Dpp16(_) | Modifiers::Dpp8(_) => {
            modifiers(inst, 0, Some(true))?;
            vec![low]
        }
        Modifiers::Vop3 { op_sel, .. } => {
            let taken = OP_SELS
                .iter()
                .filter(|(taken, _)| inst.info.mods.contains(*taken));
            let selects = taken.fold(0, |bits, (_, bit)| bits | bit);
            modifiers(inst, selects, Some(true))?;
            if Output::of(inst).omod != 0 {
                return Err(Refusal::Modifier("omod"));
            }
            let (_, result) = OP_SELS[OP_SELS.len() - 1];
            vec![SubDword::half_result(Field::word(op_sel & result != 0))]
        }
        _ => vec![low],
    })
}

/// What half-float arithmetic `inst`, named `name`, computes.
pub fn plan(inst: &Instruction, name: &str) -> Result<Plan, Refusal> {
    let (called, op) = op(name).ok_or(Refusal::Opcode)?;
    let (destinations, sources) = split(inst);
    let read = |value: usize, place: usize, source: &Operand| {
        let bit = |bits: u8| bits >> place & 1 == 1;
        let (word, input) = match inst.modifiers {
            Modifiers::Vop3p {
                op_sel,
                op_sel_hi,
                neg_lo,
                neg_hi,
                ..
            } => (
                Field::word(bit([op_sel, op_sel_hi][value])),
                InputMods {
                    neg: bit([neg_lo, neg_hi][value]),
                    ..InputMods::default()
                },
            ),
            Modifiers::Vop3 { op_sel, .. } => (Field::word(bit(op_sel)), source.input),
            Modifiers::Sdwa(sdwa) => (
                selected(source, [sdwa.src0_sel, sdwa.src1_sel][place])?,
                source.input,
            ),
            _ => (Field::LOW_WORD, source.input),
        };
        let part = match read_word(source, word)? {
            Field::HIGH_WORD => Part::HighHalf,
            _ => Part::LowHalf,
        };
        Ok((part, input))
    };
    let added = match op.third {
        Third::Destination => Some(destinations.first().ok_or(Refusal::Operand)?),
        _ => None,
    };
    let values = written(inst)?.into_iter().enumerate();
    let values = values.map(|(value, word)| {
        let reads = sources.iter().enumerate();
        let reads = reads.map(|(place, source)| read(value, place, source));
        let added = added.map(|_| Ok((Part::LowHalf, InputMods::default())));
        Ok(Value {
            reads: reads.chain(added).collect::<Result<_, Refusal>>()?,
            written: Some(word),
        })
    });
    Ok(Plan {
        called,
        op,
        values: values.collect::<Result<_, Refusal>>()?,
        sources: sources
            .iter()
            .chain(added)
            .map(|source| whole(source, Part::LowHalf))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::{half_rounded, widened};

    /// Fraction bits a half float keeps, and its infinity.
    const FRACTION_BITS: u32 = 10;
    const HALF_INFINITY: u32 = 0x7c00;
    /// A half float is a whole number of 2^-24, a product of two of 2^-48.
    const UNIT_BITS: u32 = 24;

    /// The finite half float `bits` in units of 2^-24.
    fn units(bits: u32) -> i128 {
        let (field, fraction) = (bits >> FRACTION_BITS & 0x1f, i128::from(bits & 0x3ff));
        let magnitude = match field {
            0 => fraction,
            _ => (fraction | 1 << FRACTION_BITS) << (field - 1),
        };
        match bits >> 15 & 1 {
            1 => -magnitude,
            _ => magnitude,
        }
    }

    /// `exact` units of 2^-48 as a half float, rounded once: to nearest even
    /// or toward zero. Worked in whole numbers, by no code of the crate's.
    fn rounded_once(exact: i128, toward_zero: bool) -> u32 {
        let magnitude = exact.unsigned_abs();
        let digits = u128::BITS - magnitude.leading_zeros();
        // The last place kept: a half denormal's at the least.
        let last = digits.saturating_sub(FRACTION_BITS + 1).max(UNIT_BITS);
        let (kept, rest) = (magnitude >> last, magnitude & ((1 << last) - 1));
        let tie = 1u128 << (last - 1);
        let up = !toward_zero && (rest > tie || rest == tie && kept & 1 == 1);
        // A normal's leading one adds one to the exponent, as a carry does.
        let bits = ((last - UNIT_BITS) << FRACTION_BITS) + kept as u32 + u32::from(up);
        let most = HALF_INFINITY - u32::from(toward_zero);
        bits.min(most) | u32::from(exact < 0) << 15
    }

    #[test]
    fn a_sum_or_a_product_of_half_floats_is_rounded_once_in_each_mode() {
        let run = |name: &str, [a, b, c]: [u32; 3], toward_zero| {
            let (_, op) = op(name).unwrap();
            half_rounded((op.run)([a, b, c].map(widened)).unwrap(), toward_zero) & 0xffff
        };
        // Every exponent, with the fractions at and beside a tie, by pairs;
        // the third from a walk over every half float.
        let fractions = [0, 1, 2, 0x155, 0x1ff, 0x200, 0x201, 0x3fe, 0x3ff];
        let values: Vec<u32> = (0..0x1f)
            .flat_map(|field| fractions.map(|fraction| field << FRACTION_BITS | fraction))
            .flat_map(|bits| [bits, bits | 0x8000])
            .collect();
        let mut walk = 0u32;
        let mut differ = 0;
        for a in &values {
            for b in &values {
                walk = (walk + 0x5a35) & 0xffff;
                let c = match walk & HALF_INFINITY {
                    HALF_INFINITY => walk & 0x83ff,
                    _ => walk,
                };
                let [x, y, z] = [*a, *b, c].map(units);
                let one = 1i128 << UNIT_BITS;
                for (name, exact) in [
                    ("v_add_f16", (x + y) * one),
                    ("v_sub_f16", (x - y) * one),
                    ("v_mul_f16", x * y),
                    ("v_fma_f16", x * y + z * one),
                ] {
                    for toward_zero in [false, true] {
                        let got = run(name, [*a, *b, c], toward_zero);
                        // The sign of a zero sum is the single floats' rule.
                        let sign = if exact == 0 { 0x8000 } else { 0 };
                        let want = rounded_once(exact, toward_zero);
                        let at = format!("{name} of {a:#x}, {b:#x}, {c:#x}: {toward_zero}");
                        assert_eq!(got | sign, want | sign, "{at}");
                    }
                }
                let twice = (float::FUSED.run)([*a, *b, c].map(widened)).unwrap();
                differ += u32::from(
                    half_rounded(twice, false) & 0xffff != run("v_fma_f16", [*a, *b, c], false),
                );
            }
        }
        // The single floats' fused multiply-add, rounded again, is another.
        assert!(differ > 0);
    }

    #[test]
    fn two_to_a_power_past_64_is_as_of_64() {
        for (power, want) in [
            (0x7bff, HALF_INFINITY),
            (0x5400, HALF_INFINITY),
            (0xfbff, 0),
            (0xd400, 0),
            (0x7c00, HALF_INFINITY),
            (0xfc00, 0),
            // 2^-24 and 2^15.
            (0xce00, 1),
            (0x4b80, 0x7800),
        ] {
            let (_, op) = op("v_exp_f16").unwrap();
            let single = (op.run)([widened(power), 0, 0]).unwrap();
            assert_eq!(half_rounded(single, false), want, "{power:#x}");
        }
    }

    #[test]
    fn every_half_float_opcode_runs_an_operation_there_is() {
        for (name, _) in RUN_AS {
            assert!(op(name).is_some(), "{name}");
        }
        for (called, _) in OPS {
            assert!(RUN_AS.iter().any(|(_, c)| c == called), "{called}");
        }
    }
}
