//! The stand-ins against the guide's results, others worked out apart
//! (correctly rounded, from 80-digit series), and the host's
//! double-precision sine and cosine over a sweep of inputs.

use super::super::{tests::units_off, DENORMAL, MIN_NORMAL};
use super::*;
use std::f64::consts::TAU;

const MINUS: u32 = SIGN;
const QUIET: u32 = 0x7fc0_0000;
const LARGEST_DENORMAL: u32 = 0x007f_ffff;
const MAX: u32 = 0x7f7f_ffff;
/// A quarter, a half and three quarters of a turn, and the first float
/// with no fraction.
const QUARTER: u32 = 0x3e80_0000;
const HALF: u32 = 0x3f00_0000;
const THREE_QUARTERS: u32 = 0x3f40_0000;
const FIRST_WHOLE: u32 = 0x4b00_0000;

/// `(input, sine, cosine)`.
type Case = (u32, Result<u32, Refusal>, Result<u32, Refusal>);

const CASES: [Case; 27] = [
    // The guide's.
    (INFINITY | MINUS, Err(NAN), Err(NAN)),
    (MAX | MINUS, Ok(0), Ok(ONE)),
    (MINUS, Ok(MINUS), Ok(ONE)),
    (QUARTER, Ok(ONE), Ok(0)),
    (INFINITY, Err(NAN), Err(NAN)),
    // What is taken from them.
    (0, Ok(0), Ok(ONE)),
    (QUARTER | MINUS, Ok(ONE | MINUS), Ok(0)),
    (HALF, Ok(0), Ok(ONE | MINUS)),
    (HALF | MINUS, Ok(0), Ok(ONE | MINUS)),
    (THREE_QUARTERS, Ok(ONE | MINUS), Ok(0)),
    (ONE, Ok(0), Ok(ONE)),
    (FIRST_WHOLE, Ok(0), Ok(ONE)),
    (FIRST_WHOLE - 1, Ok(0), Ok(ONE | MINUS)),
    // 0.1, 1/8 and the float below it, those around a quarter, 0.3, -0.6,
    // 0.9, the float below 1, 100.1, -4194303.25, 2^-20 and the smallest
    // normal.
    (0x3dcc_cccd, Ok(0x3f16_7918), Ok(0x3f4f_1bbd)),
    (0x3e00_0000, Ok(0x3f35_04f3), Ok(0x3f35_04f3)),
    (0x3dff_ffff, Ok(0x3f35_04f3), Ok(0x3f35_04f4)),
    (0x3e7f_ffff, Ok(ONE), Ok(0x33c9_0fdb)),
    (0x3e80_0001, Ok(ONE), Ok(0xb449_0fdb)),
    (0x3e99_999a, Ok(0x3f73_7870), Ok(0xbe9e_377c)),
    (0xbf19_999a, Ok(0x3f16_791a), Ok(0xbf4f_1bbb)),
    (0x3f66_6666, Ok(0xbf16_791a), Ok(0x3f4f_1bbb)),
    (0x3f7f_ffff, Ok(0xb4c9_0fdb), Ok(ONE)),
    (0x42c8_3333, Ok(0x3f16_7896), Ok(0x3f4f_1c1b)),
    (0xca7f_fffd, Ok(ONE | MINUS), Ok(0)),
    (0x3580_0000, Ok(0x36c9_0fdb), Ok(ONE)),
    (MIN_NORMAL, Ok(0x01c9_0fdb), Ok(ONE)),
    // What float arithmetic refuses.
    (QUIET, Err(NAN), Err(NAN)),
];

#[test]
fn the_guides_results_and_worked_ones_are_given() {
    for (input, want_sine, want_cosine) in CASES {
        assert_eq!(sine(input), want_sine, "sine {input:#010x}");
        assert_eq!(cosine(input), want_cosine, "cosine {input:#010x}");
    }
    for denormal in [1, LARGEST_DENORMAL, LARGEST_DENORMAL | MINUS] {
        assert_eq!(sine(denormal), Err(DENORMAL), "{denormal:#010x}");
        assert_eq!(cosine(denormal), Err(DENORMAL), "{denormal:#010x}");
    }
}

/// The sine and the cosine of `bits` turns as doubles: the nearest quarter
/// turn is taken off first, which is exact, so that a result near zero
/// keeps its own digits.
fn in_doubles(bits: u32) -> (f64, f64) {
    let turn = f64::from(f32::from_bits(bits)) % 1.0;
    let quarters = (turn * 4.0).round();
    let (sine, cosine) = (TAU * (turn - quarters / 4.0)).sin_cos();
    match (quarters as i32).rem_euclid(4) {
        0 => (sine, cosine),
        1 => (cosine, -sine),
        2 => (-sine, -cosine),
        _ => (-cosine, sine),
    }
}

/// The bound every swept result keeps: the rounding's half a unit, and what
/// the series leave (0.5071 was the most over every reduced value).
const UNITS_OFF: f64 = 0.508;

#[test]
fn every_swept_result_is_within_half_a_unit_and_a_hundredth() {
    // Every normal float, and closer where the whole of a turn is kept.
    let all = (MIN_NORMAL..INFINITY).step_by(7919);
    let turns = (0x3c00_0000..FIRST_WHOLE).step_by(499);
    for bits in all.chain(turns) {
        for bits in [bits, bits | MINUS] {
            let (want_sine, want_cosine) = in_doubles(bits);
            let off = units_off(sine(bits).unwrap(), want_sine);
            assert!(off < UNITS_OFF, "sine {bits:#010x}: {off} units");
            let off = units_off(cosine(bits).unwrap(), want_cosine);
            assert!(off < UNITS_OFF, "cosine {bits:#010x}: {off} units");
        }
    }
}

#[test]
fn the_series_are_the_terms_they_name() {
    let unit = 2f64.powi(SLOPE_BITS as i32);
    assert!((TWO_PI as f64 - TAU * unit).abs() <= 0.5);
    for (terms, first) in [(SINE_SERIES, 1), (COSINE_SERIES, 0)] {
        for (k, term) in (1..).zip(terms) {
            let power = 2 * k + first;
            let factorial: f64 = (1..=power).map(f64::from).product();
            let want = TAU.powi(power) / factorial / 64f64.powi(k) * 2f64.powi(32);
            assert!((f64::from(term) - want).abs() <= 0.5, "{power}");
        }
    }
}
