//! The stand-ins against the guide's special values, results worked out
//! apart (correctly rounded, from 60-digit logarithms and powers), and the
//! host's double-precision `log2` and `exp2` over a sweep of inputs.

use super::*;

const MINUS: u32 = SIGN;
const QUIET: u32 = 0x7fc0_0000;
const LARGEST_DENORMAL: u32 = 0x007f_ffff;
/// The smallest normal, and the largest finite float.
const MIN_NORMAL: u32 = 0x0080_0000;
const MAX: u32 = 0x7f7f_ffff;

/// `(input, result)` of [`log`], each result correctly rounded.
const LOGS: [(u32, Result<u32, Refusal>); 18] = [
    // Powers of two are exact: 8, 1/2, 1, the smallest normal, 2^127.
    (0x4100_0000, Ok(0x4040_0000)),
    (0x3f00_0000, Ok(0xbf80_0000)),
    (ONE, Ok(0)),
    (MIN_NORMAL, Ok(0xc2fc_0000)),
    (0x7f00_0000, Ok(0x42fe_0000)),
    // 3, 0.75, pi, the largest float, and either side of 1.
    (0x4040_0000, Ok(0x3fca_e00d)),
    (0x3f40_0000, Ok(0xbed4_7fcc)),
    (0x4049_0fdb, Ok(0x3fd3_643a)),
    (MAX, Ok(0x4300_0000)),
    (0x3f80_0001, Ok(0x3438_aa3a)),
    (0x3f7f_ffff, Ok(0xb3b8_aa3c)),
    // The special values.
    (0, Ok(INFINITY | MINUS)),
    (MINUS, Ok(INFINITY | MINUS)),
    (INFINITY, Ok(INFINITY)),
    (ONE | MINUS, Err(NAN)),
    (INFINITY | MINUS, Err(NAN)),
    (QUIET, Err(NAN)),
    (LARGEST_DENORMAL, Err(DENORMAL)),
];

/// `(input, result)` of [`exp`], each result correctly rounded.
const EXPS: [(u32, Result<u32, Refusal>); 18] = [
    // Whole powers are exact: 2^3, 2^-1, 2^127, 2^-125.
    (0x4040_0000, Ok(0x4100_0000)),
    (0xbf80_0000, Ok(0x3f00_0000)),
    (0x42fe_0000, Ok(0x7f00_0000)),
    (0xc2fa_0000, Ok(0x0100_0000)),
    // 2^0.5, 2^1.5, 2^-0.5, 2^0.1, 2^-125.5, and the last float below 128.
    (0x3f00_0000, Ok(0x3fb5_04f3)),
    (0x3fc0_0000, Ok(0x4035_04f3)),
    (0xbf00_0000, Ok(0x3f35_04f3)),
    (0x3dcc_cccd, Ok(0x3f89_2fdf)),
    (0xc2fb_0000, Ok(0x00b5_04f3)),
    (0x42ff_fffe, Ok(0x7f7f_ff4f)),
    // The special values, 128 and the smallest normal's -126.
    (0, Ok(ONE)),
    (MINUS, Ok(ONE)),
    (INFINITY, Ok(INFINITY)),
    (INFINITY | MINUS, Ok(0)),
    (0x4300_0000, Ok(INFINITY)),
    (0xc2fc_0000, Err(DENORMAL)),
    (QUIET, Err(NAN)),
    (LARGEST_DENORMAL | MINUS, Err(DENORMAL)),
];

#[test]
fn the_special_values_and_worked_results_are_given() {
    for (input, want) in LOGS {
        assert_eq!(log(input), want, "log2 {input:#010x}");
    }
    for (input, want) in EXPS {
        assert_eq!(exp(input), want, "exp2 {input:#010x}");
    }
}

/// How far `got` is from `want`, in units in the last place of a single
/// float of `want`'s exponent.
fn units_off(got: u32, want: f64) -> f64 {
    let unit = 2f64.powi(want.abs().log2().floor() as i32 - FRACTION_BITS as i32);
    (f64::from(f32::from_bits(got)) - want).abs() / unit
}

/// The bound every swept result keeps: the rounding's half a unit, and
/// what the tables and series leave (0.507 was the most seen).
const UNITS_OFF: f64 = 0.51;

#[test]
fn a_value_this_close_to_one_keeps_every_bit() {
    // log2(1 + k 2^-23) and log2(1 - k 2^-24): one rounding of a value
    // near k 2^-23 / ln 2, which a sum in fixed point would not keep.
    for k in 1..=64u32 {
        for bits in [ONE + k, ONE - k] {
            let want = f64::from(f32::from_bits(bits)).log2();
            let off = units_off(log(bits).unwrap(), want);
            assert!(off < UNITS_OFF, "log2 {bits:#010x}: {off} units");
        }
    }
}

/// Inputs from `first` to `end`, one in `stride`.
fn sweep(first: u32, end: u32, stride: usize) -> impl Iterator<Item = u32> {
    (first..end).step_by(stride)
}

#[test]
fn every_swept_result_is_within_half_a_unit_and_a_hundredth() {
    // Every positive normal float, and either side of 1 closer.
    let near_one = sweep(ONE - 0x10_0000, ONE + 0x10_0000, 61);
    for bits in sweep(MIN_NORMAL, INFINITY, 7919).chain(near_one) {
        let want = f64::from(f32::from_bits(bits)).log2();
        let off = units_off(log(bits).unwrap(), want);
        assert!(off < UNITS_OFF, "log2 {bits:#010x}: {off} units");
    }
    // Every float from -126 to 128 that gives a normal power.
    let positive = sweep(MIN_NORMAL, EXP_OVERFLOW, 997);
    let negative = sweep(MIN_NORMAL, EXP_UNDERFLOW, 997).map(|bits| bits | MINUS);
    for bits in positive.chain(negative) {
        let want = f64::from(f32::from_bits(bits)).exp2();
        match exp(bits) {
            Ok(got) => {
                let off = units_off(got, want);
                assert!(off < UNITS_OFF, "exp2 {bits:#010x}: {off} units");
            }
            // Only a power that rounds to the smallest normal.
            Err(why) => assert!(why == DENORMAL && want < 1.000_001 * 2f64.powi(-126)),
        }
    }
}

#[test]
fn the_tables_are_the_values_they_name() {
    assert_eq!(log_reciprocal(0), 1 << RECIPROCAL_BITS);
    let last = LOG_STEPS as u32 - 1;
    assert_eq!(log_reciprocal(last), 1 << (RECIPROCAL_BITS - 1));
    for (i, offset) in LOG_OFFSETS.iter().enumerate() {
        let reciprocal = f64::from(log_reciprocal(i as u32)) / f64::from(1 << RECIPROCAL_BITS);
        let want = -reciprocal.log2();
        let got = *offset as f64 / 2f64.powi(LOG_SUM_BITS as i32);
        assert!((got - want).abs() < 2f64.powi(-50), "log offset {i}");
        // A significand within 1/128 of 1 + i/64 times the reciprocal is
        // within 2^-7 + 2^-15 of 1, which r's dword holds.
        let centre = 1.0 + i as f64 / 64.0;
        assert!((centre * reciprocal - 1.0).abs() < 2f64.powi(-15), "{i}");
    }
    for (j, offset) in EXP_OFFSETS.iter().enumerate() {
        let want = (j as f64 / EXP_STEPS as f64).exp2() * 2f64.powi(SERIES_BITS as i32);
        assert!((f64::from(*offset) - want).abs() <= 0.5, "exp offset {j}");
    }
    let unit = 2f64.powi(SERIES_BITS as i32);
    let ln_2 = std::f64::consts::LN_2;
    for (k, coefficient) in LOG_SERIES.iter().enumerate() {
        let want = unit / ((k + 1) as f64 * ln_2);
        assert!(
            (f64::from(*coefficient) - want).abs() <= 0.5,
            "log series {k}"
        );
    }
    let mut factorial = 1.0;
    for (k, coefficient) in (1..).zip(EXP_SERIES) {
        factorial *= f64::from(k);
        let want = unit * ln_2.powi(k) / factorial;
        assert!(
            (f64::from(coefficient) - want).abs() <= 0.5,
            "exp series {k}"
        );
    }
}
