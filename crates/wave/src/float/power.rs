//! The stand-ins for `v_exp_f32` and `v_log_f32`, two to the power of a
//! single float and its base-two logarithm.
//!
//! The RDNA 2 ISA guide gives both as approximate (about one unit in the
//! last place, denormals flushed), so no reference gives the console's
//! bits. These run in integers alone, so that the lowered shader's
//! software floats (`float.hlsl`) follow them step for step and give the
//! same bits: a table and a short series, then one rounding to nearest
//! even. Over every input the module's tests sweep, the result is within
//! 0.51 units in the last place of the true value. A shader that holds
//! either is counted as approximate (`Basis::StandIn`).
//!
//! The special values are the guide's: `2^-inf` is +0, `2^±0` is 1,
//! `2^+inf` is +inf; `log2(±0)` is -inf, `log2(+inf)` is +inf, and the
//! logarithm of a value below zero is a NaN, refused. As everywhere in
//! this module, a NaN or a denormal read is refused, and so is a result at
//! or below the smallest normal (`2^x` for `x` at or below -126).

use super::{admit, Refusal, DENORMAL, INFINITY, NAN, ONE, SIGN};

/// Bits of a single float's fraction.
pub(super) const FRACTION_BITS: u32 = 23;
/// A normal float's hidden leading one.
pub(super) const HIDDEN: u32 = 1 << FRACTION_BITS;
/// The exponent field of 1.0.
const BIAS: i32 = 127;
/// Bits of a dword.
const DWORD_BITS: u32 = 32;

/// The logarithm's table has one entry for each 1/64 of a significand
/// from 1 to 2, both ends included: entry `i` is nearest the significands
/// within 1/128 of `1 + i/64`.
pub const LOG_STEPS: usize = 65;
/// Fraction bits below the table's index: 23 less its 6.
const LOG_INDEX_SHIFT: u32 = 17;
/// Bits of the reciprocals the significand is multiplied by.
const RECIPROCAL_BITS: u32 = 15;
/// Bits of the significand times a reciprocal: 1.0 there is `2^38`.
const REDUCED_BITS: u32 = FRACTION_BITS + RECIPROCAL_BITS;
/// Bits of the logarithm's sum: 1.0 there is `2^54`.
const LOG_SUM_BITS: u32 = 54;
/// Bits of the series' value and coefficients: 1.0 there is `2^31`.
const SERIES_BITS: u32 = 31;

/// The reciprocal of `1 + i/64`, the centre of entry `i`, as a multiple of
/// `2^-15`, rounded half up: 1 and 1/2 exactly at the ends.
pub fn log_reciprocal(i: u32) -> u32 {
    const TWICE_ONE_OVER_64: u32 = 1 << (RECIPROCAL_BITS + 7);
    (TWICE_ONE_OVER_64 / (64 + i)).div_ceil(2)
}

/// `-log2` of each reciprocal ([`log_reciprocal`]) as a multiple of
/// `2^-54`, rounded to nearest; worked out to 80 digits apart from this
/// crate.
#[rustfmt::skip]
pub const LOG_OFFSETS: [u64; LOG_STEPS] = [
    0x0000_0000_0000_0000, 0x0001_6e62_5317_aaa0, 0x0002_d760_3403_e726, 0x0004_3aa2_e00c_ef0c,
    0x0005_995a_13fe_0421, 0x0006_f1ae_75f0_1adc, 0x0008_466b_c107_6551, 0x0009_95bd_13d7_a0bd,
    0x000a_e024_3248_3319, 0x000c_262c_fd61_c9ae, 0x000d_6798_0195_f3c7, 0x000e_a4fc_eb6b_342d,
    0x000f_de22_71cb_7bda, 0x0011_12ce_25b2_9721, 0x0012_43a5_90d2_b727, 0x0013_7158_be94_0d0b,
    0x0014_9ad4_a118_dae7, 0x0015_bfe3_6782_8cbb, 0x0016_e227_92ef_1454, 0x0018_008b_6b29_7160,
    0x0019_1bd1_9e69_5ede, 0x001a_33d2_5fcb_1fac, 0x001b_4865_273e_dd5b, 0x001c_5960_ba6e_19da,
    0x001d_6799_2023_118f, 0x001e_71eb_ad35_f089, 0x001f_7a34_9e74_7d37, 0x0020_7f52_fcf3_e2ec,
    0x0021_822c_a19e_0b0c, 0x0022_8199_ba95_d1fd, 0x0023_7e84_dd1d_35db, 0x0024_78d1_9040_22e2,
    0x0025_7062_e3ca_b4fe, 0x0026_651b_755a_cf0d, 0x0027_56dd_75fb_c322, 0x0028_47c5_fa80_6a83,
    0x0029_3466_1855_b76a, 0x002a_2000_6e2c_b82b, 0x002b_0960_a27c_f9c3, 0x002b_ef46_75f2_bea9,
    0x002c_d3ea_074a_8f15, 0x002d_b60d_525f_ccb1, 0x002e_96ca_2cb0_4dd6, 0x002f_73a7_7325_861c,
    0x0030_502a_c0c7_28bb, 0x0031_29d7_80c9_5c93, 0x0032_01d1_f152_0d0f, 0x0032_d809_52a2_2534,
    0x0033_ab29_7b5b_a1bb, 0x0034_7da4_9f40_7763, 0x0035_4e29_004a_717c, 0x0036_1ca4_ed6b_2697,
    0x0036_e906_7ec5_cbee, 0x0037_b48d_2eec_f211, 0x0038_7dda_db44_67d5, 0x0039_44dd_0142_68bb,
    0x003a_0adb_2f97_d089, 0x003a_ce6e_0b45_5fc9, 0x003b_90e2_8c29_6141, 0x003c_522e_216e_09f6,
    0x003d_10e0_47cf_aaf2, 0x003d_cfb6_cb59_25f2, 0x003e_8bd8_2ce8_5480, 0x003f_469f_0598_7c97,
    0x0040_0000_0000_0000,
];

/// `1 / ((k + 1) ln 2)` for `k` 0 to 5, as multiples of `2^-31`, rounded
/// to nearest: the series of `log2(1 + r) / r`, whose terms alternate in
/// sign as `(-r)^k`.
pub const LOG_SERIES: [u32; 6] = [
    0xb8aa_3b29,
    0x5c55_1d95,
    0x3d8e_13b8,
    0x2e2a_8eca,
    0x24ee_d8a2,
    0x1ec7_09dc,
];

/// The base-two logarithm of `a`.
pub fn log(a: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    let magnitude = a & !SIGN;
    if magnitude == 0 {
        return Ok(INFINITY | SIGN);
    }
    if a & SIGN != 0 {
        return Err(NAN);
    }
    if a == INFINITY {
        return Ok(INFINITY);
    }
    let exponent = (a >> FRACTION_BITS) as i32 - BIAS;
    let fraction = a & (HIDDEN - 1);
    let step = (fraction + (1 << (LOG_INDEX_SHIFT - 1))) >> LOG_INDEX_SHIFT;
    // r = significand * reciprocal - 1, exact: under 2^-7 + 2^-15 in
    // magnitude, so its multiple of 2^-38 fits a dword.
    let reduced =
        i64::from(fraction | HIDDEN) * i64::from(log_reciprocal(step)) - (1 << REDUCED_BITS);
    let below_one = reduced < 0;
    let r = reduced.unsigned_abs() as u32;
    // log2(1 + r) / r by Horner's rule, every partial sum positive.
    let mut series = LOG_SERIES[5];
    for coefficient in LOG_SERIES[..5].iter().rev() {
        let term = ((u64::from(r) * u64::from(series)) >> REDUCED_BITS) as u32;
        series = if below_one {
            coefficient + term
        } else {
            coefficient - term
        };
    }
    // log2(1 + r), cut to a multiple of 2^-54: even next to 1.0, where
    // it is about 2^-23.5 at the least, 30 bits are kept.
    let product = u64::from(r) * u64::from(series);
    let fraction_part = (product >> (REDUCED_BITS + SERIES_BITS - LOG_SUM_BITS)) as i64;
    let sum = (i64::from(exponent) << LOG_SUM_BITS)
        + LOG_OFFSETS[step as usize] as i64
        + if below_one {
            -fraction_part
        } else {
            fraction_part
        };
    // Only log2(1) is 0.
    if sum == 0 {
        return Ok(0);
    }
    let sign = if sum < 0 { SIGN } else { 0 };
    pack(sign, sum.unsigned_abs(), -(LOG_SUM_BITS as i32))
}

/// Entries of the power's table: one each 1/64.
pub const EXP_STEPS: usize = 64;
/// Bits of a value's fraction, below its whole part: 1.0 is `2^32`.
const EXP_FRACTION_BITS: u32 = 32;
/// Bits of the fraction below the table's index: 32 less its 6.
const EXP_INDEX_SHIFT: u32 = 26;
/// The exponent field the value's significand is moved to bit 32 from:
/// 150 - 32.
const EXP_UNIT_FIELD: i32 = 118;
/// The bits of 128.0, from which the power is infinite, and of -126.0,
/// from which it is at or below the smallest normal.
const EXP_OVERFLOW: u32 = 0x4300_0000;
const EXP_UNDERFLOW: u32 = 0x42fc_0000;

/// `2^(j/64)` for `j` 0 to 63, as multiples of `2^-31`, rounded to
/// nearest; worked out to 80 digits apart from this crate.
#[rustfmt::skip]
pub const EXP_OFFSETS: [u32; EXP_STEPS] = [
    0x8000_0000, 0x8164_d1f4, 0x82cd_8699, 0x843a_28c4, 0x85aa_c368, 0x871f_6197,
    0x8898_0e81, 0x8a14_d575, 0x8b95_c1e4, 0x8d1a_df5b, 0x8ea4_398b, 0x9031_dc43,
    0x91c3_d374, 0x935a_2b2f, 0x94f4_efa9, 0x9694_2d37, 0x9837_f052, 0x99e0_4593,
    0x9b8d_39ba, 0x9d3e_d9a7, 0x9ef5_3261, 0xa0b0_5110, 0xa270_4303, 0xa435_15ae,
    0xa5fe_d6aa, 0xa7cd_93b5, 0xa9a1_5ab5, 0xab7a_39b6, 0xad58_3eea, 0xaf3b_78ad,
    0xb123_f582, 0xb311_c413, 0xb504_f334, 0xb6fd_91e3, 0xb8fb_af47, 0xbaff_5ab2,
    0xbd08_a39f, 0xbf17_99b6, 0xc12c_4cca, 0xc346_ccda, 0xc567_2a11, 0xc78d_74c9,
    0xc9b9_bd86, 0xcbec_14ff, 0xce24_8c15, 0xd063_33db, 0xd2a8_1d92, 0xd4f3_5aac,
    0xd744_fccb, 0xd99d_15c2, 0xdbfb_b798, 0xde60_f482, 0xe0cc_deec, 0xe33f_8973,
    0xe5b9_06e7, 0xe839_6a50, 0xeac0_c6e8, 0xed4f_301f, 0xefe4_b99c, 0xf281_773c,
    0xf525_7d15, 0xf7d0_df73, 0xfa83_b2db, 0xfd3e_0c0d,
];

/// `ln(2)^k / k!` for `k` 1 to 4, as multiples of `2^-31`, rounded to
/// nearest: the series of `2^d - 1` over `d`.
pub const EXP_SERIES: [u32; 4] = [0x58b9_0bfc, 0x1ebf_be00, 0x071a_c236, 0x013b_2ab7];

/// Two to the power of `a`.
pub fn exp(a: u32) -> Result<u32, Refusal> {
    admit(&[a])?;
    let magnitude = a & !SIGN;
    let negative = a & SIGN != 0;
    match magnitude {
        0 => return Ok(ONE),
        INFINITY if negative => return Ok(0),
        _ if !negative && magnitude >= EXP_OVERFLOW => return Ok(INFINITY),
        _ if negative && magnitude >= EXP_UNDERFLOW => return Err(DENORMAL),
        _ => {}
    }
    // The value as a multiple of 2^-32, toward zero: under 2^39.
    let significand = u64::from(a & (HIDDEN - 1) | HIDDEN);
    let shift = (magnitude >> FRACTION_BITS) as i32 - EXP_UNIT_FIELD;
    let units = if shift >= 0 {
        significand << shift
    } else {
        significand >> (-shift).min(63)
    };
    let units = if negative {
        units.wrapping_neg()
    } else {
        units
    };
    // Its floor and the fraction above it.
    let whole = (units >> EXP_FRACTION_BITS) as u32 as i32;
    let fraction = units as u32;
    let step = (fraction >> EXP_INDEX_SHIFT) as usize;
    let d = fraction & ((1 << EXP_INDEX_SHIFT) - 1);
    // 2^d by Horner's rule, d under 2^-6.
    let mut series = EXP_SERIES[3];
    for coefficient in EXP_SERIES[..3].iter().rev() {
        series = coefficient + ((u64::from(d) * u64::from(series)) >> DWORD_BITS) as u32;
    }
    let power = (1 << SERIES_BITS) + ((u64::from(d) * u64::from(series)) >> DWORD_BITS) as u32;
    let product = u64::from(EXP_OFFSETS[step]) * u64::from(power);
    pack(0, product, whole - 2 * SERIES_BITS as i32)
}

/// The float nearest `sign` and `magnitude * 2^scale`, ties to even:
/// the magnitude, not zero, is cut to 32 bits with its lower bits as one
/// sticky bit, then rounded once. A result at or below the smallest
/// normal is refused.
pub(super) fn pack(sign: u32, magnitude: u64, scale: i32) -> Result<u32, Refusal> {
    let zeros = magnitude.leading_zeros();
    let (significand, scale) = if zeros >= DWORD_BITS {
        (magnitude as u32, scale)
    } else {
        let top = magnitude << zeros;
        let sticky = u32::from(top as u32 != 0);
        (
            (top >> DWORD_BITS) as u32 | sticky,
            scale + (DWORD_BITS - zeros) as i32,
        )
    };
    // Exact as a double: 32 bits, and a scale far inside its range. The
    // cast to a single rounds to nearest even once.
    const DOUBLE_BIAS: i32 = 1023;
    const DOUBLE_FRACTION_BITS: u32 = 52;
    let power = f64::from_bits(((DOUBLE_BIAS + scale) as u64) << DOUBLE_FRACTION_BITS);
    let value = (f64::from(significand) * power) as f32;
    let bits = value.to_bits();
    if bits & !SIGN <= super::MIN_NORMAL {
        return Err(DENORMAL);
    }
    Ok(bits | sign)
}

#[cfg(test)]
mod tests;
