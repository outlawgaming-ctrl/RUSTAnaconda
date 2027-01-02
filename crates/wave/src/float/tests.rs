//! Each float opcode against results worked out by hand, on the bits.

use super::*;

const ZERO: u32 = 0;
const MINUS_ZERO: u32 = SIGN;
const MINUS_ONE: u32 = ONE | SIGN;
const TWO: u32 = 0x4000_0000;
const INF: u32 = INFINITY;
const MINUS_INF: u32 = INFINITY | SIGN;
/// The largest finite float.
const MAX: u32 = 0x7f7f_ffff;
/// A quiet NaN and a signalling one.
const QUIET: u32 = 0x7fc0_0000;
const SIGNALLING: u32 = 0x7f80_0001;
/// The smallest and the largest denormal.
const TINIEST: u32 = 0x0000_0001;
const LARGEST_DENORMAL: u32 = 0x007f_ffff;

/// What opcode `name` gives a lane.
fn run(name: &str, values: [u32; 3]) -> Result<u32, Refusal> {
    let (_, op) = OPS.iter().find(|(n, _)| *n == name).expect(name);
    (op.run)(values)
}

/// Checks `name` on each `(a, b, c)` against its result.
fn check(name: &str, cases: &[([u32; 3], Result<u32, Refusal>)]) {
    for (values, want) in cases {
        let got = run(name, *values);
        assert!(
            got == *want,
            "{name} {values:#010x?}: {got:#010x?}, not {want:#010x?}"
        );
    }
}

#[test]
fn sums_round_to_nearest_even() {
    check(
        "v_add_f32",
        &[
            // 1.5 + 2.5 = 4.
            ([0x3fc0_0000, 0x4020_0000, 0], Ok(0x4080_0000)),
            ([0x3f80_0001, 0x3f80_0001, 0], Ok(0x4000_0001)),
            // 1 + 2^-24 is a tie: down to the even 1.
            ([ONE, 0x3380_0000, 0], Ok(ONE)),
            // From an odd significand the tie goes up.
            ([0x3f80_0001, 0x3380_0000, 0], Ok(0x3f80_0002)),
            // Just above and just below the tie.
            ([ONE, 0x3380_0001, 0], Ok(0x3f80_0001)),
            ([ONE, 0x337f_ffff, 0], Ok(ONE)),
            // The rounding carries into the exponent: 2 - 2^-23 + 2^-24.
            ([0x3fff_ffff, 0x3380_0000, 0], Ok(TWO)),
            // An addend far below the last place changes nothing.
            ([ONE, 0x1e80_0000, 0], Ok(ONE)),
            ([ONE, 0x9e80_0000, 0], Ok(ONE)),
            // 1 - 2^-25 is a tie between 1 - 2^-24 and 1.
            ([ONE, 0xb300_0000, 0], Ok(ONE)),
            // Cancellation: (1 + 2^-23) - 1, and 2 - (2 - 2^-23).
            ([0x3f80_0001, MINUS_ONE, 0], Ok(0x3400_0000)),
            ([TWO, 0xbfff_ffff, 0], Ok(0x3400_0000)),
            // Zeros: only two negative zeros give -0, and x - x is +0.
            ([ZERO, MINUS_ZERO, 0], Ok(ZERO)),
            ([MINUS_ZERO, MINUS_ZERO, 0], Ok(MINUS_ZERO)),
            ([0x4049_0fdb, 0xc049_0fdb, 0], Ok(ZERO)),
            ([MINUS_ZERO, 0x4049_0fdb, 0], Ok(0x4049_0fdb)),
            // Infinities.
            ([INF, ONE, 0], Ok(INF)),
            ([MINUS_INF, MINUS_INF, 0], Ok(MINUS_INF)),
            ([INF, MINUS_INF, 0], Err(NAN)),
            // Overflow, the tie at the largest float, and just below it.
            ([MAX, MAX, 0], Ok(INF)),
            ([MAX, 0x7300_0000, 0], Ok(INF)),
            ([MAX, 0x72ff_ffff, 0], Ok(MAX)),
            // Results at the smallest normal: 3 * 2^-126 runs, the
            // smallest normal itself and a denormal are refused.
            ([0x0180_0000, 0x8080_0000, 0], Ok(0x0140_0000)),
            ([0x0100_0000, 0x8080_0000, 0], Err(DENORMAL)),
            ([0x0080_0001, 0x8080_0000, 0], Err(DENORMAL)),
            // The rule has no exception for a sum with zero.
            ([MIN_NORMAL, ZERO, 0], Err(DENORMAL)),
            ([MINUS_ZERO, MIN_NORMAL | SIGN, 0], Err(DENORMAL)),
            ([0x0080_0001, ZERO, 0], Ok(0x0080_0001)),
            // Inputs: a NaN before a denormal.
            ([QUIET, ONE, 0], Err(NAN)),
            ([ONE, SIGNALLING, 0], Err(NAN)),
            ([TINIEST, QUIET | SIGN, 0], Err(NAN)),
            ([TINIEST, ONE, 0], Err(DENORMAL)),
            ([ONE, LARGEST_DENORMAL | SIGN, 0], Err(DENORMAL)),
            // The third value is not read.
            ([ONE, ONE, QUIET], Ok(TWO)),
        ],
    );
    check(
        "v_sub_f32",
        &[
            // 4 - 1.5 = 2.5.
            ([0x4080_0000, 0x3fc0_0000, 0], Ok(0x4020_0000)),
            ([ONE, ONE, 0], Ok(ZERO)),
            ([MINUS_ZERO, ZERO, 0], Ok(MINUS_ZERO)),
            ([ZERO, ZERO, 0], Ok(ZERO)),
            ([INF, INF, 0], Err(NAN)),
        ],
    );
    // Source 1 less source 0.
    check(
        "v_subrev_f32",
        &[
            ([0x3fc0_0000, 0x4080_0000, 0], Ok(0x4020_0000)),
            ([ZERO, MINUS_ZERO, 0], Ok(MINUS_ZERO)),
        ],
    );
}

#[test]
fn products_round_once_and_refuse_what_is_too_small() {
    check(
        "v_mul_f32",
        &[
            // 1.5 * 2.5 = 3.75 and 3 * 5 = 15.
            ([0x3fc0_0000, 0x4020_0000, 0], Ok(0x4070_0000)),
            ([0x4040_0000, 0x40a0_0000, 0], Ok(0x4170_0000)),
            // (1 + 2^-23)^2 = 1 + 2^-22 + 2^-46.
            ([0x3f80_0001, 0x3f80_0001, 0], Ok(0x3f80_0002)),
            // 1.5 (1 + 2^-23) and 1.5 (1 + 3 * 2^-23) are ties.
            ([0x3f80_0001, 0x3fc0_0000, 0], Ok(0x3fc0_0002)),
            ([0x3f80_0003, 0x3fc0_0000, 0], Ok(0x3fc0_0004)),
            ([0xc000_0000, 0x4040_0000, 0], Ok(0xc0c0_0000)),
            // A zero product has the sign of the product.
            ([ZERO, 0xc0a0_0000, 0], Ok(MINUS_ZERO)),
            ([MINUS_ZERO, MINUS_ZERO, 0], Ok(ZERO)),
            ([INF, ZERO, 0], Err(NAN)),
            ([INF, MINUS_ONE, 0], Ok(MINUS_INF)),
            ([MAX, TWO, 0], Ok(INF)),
            // 2^-126 * 0.5, 2^-126 * 1 and 2^-100 * 2^-100 are too small;
            // one unit above the smallest normal runs.
            ([MIN_NORMAL, 0x3f00_0000, 0], Err(DENORMAL)),
            ([MIN_NORMAL, ONE, 0], Err(DENORMAL)),
            ([0x0d80_0000, 0x0d80_0000, 0], Err(DENORMAL)),
            ([0x0080_0001, ONE, 0], Ok(0x0080_0001)),
            ([ONE, QUIET, 0], Err(NAN)),
            ([LARGEST_DENORMAL, ZERO, 0], Err(DENORMAL)),
        ],
    );
}

/// A product and an addend whose sum, rounded once, is not what rounding
/// the sum as a double and then as a single gives: 2^-24 - 2^-54 added to
/// 1 + 2^-23 is just below a tie, and the double is the tie.
const TWICE_ROUNDED: [u32; 3] = [0x3980_0100, 0x397f_fe00, 0x3f80_0001];

#[test]
fn a_fused_multiply_add_rounds_once() {
    for name in ["v_fma_f32", "v_fmac_f32"] {
        check(
            name,
            &[
                // 2 * 3 + 1 = 7.
                ([TWO, 0x4040_0000, ONE], Ok(0x40e0_0000)),
                // (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46: a product rounded
                // first gives 0.
                ([0x3f80_0001, 0x3f80_0001, 0xbf80_0002], Ok(0x2880_0000)),
                (TWICE_ROUNDED, Ok(0x3f80_0001)),
                // The product is past the largest float, the sum is not:
                // 2^127 * 2 - 2^127.
                ([0x7f00_0000, TWO, 0xff00_0000], Ok(0x7f00_0000)),
                // 1.5 * 2 - 3 is +0.
                ([0x3fc0_0000, TWO, 0xc040_0000], Ok(ZERO)),
                ([ZERO, 0x40a0_0000, MINUS_ZERO], Ok(ZERO)),
                ([MINUS_ZERO, 0x40a0_0000, MINUS_ZERO], Ok(MINUS_ZERO)),
                ([ZERO, 0x40a0_0000, 0x4040_0000], Ok(0x4040_0000)),
                ([ZERO, 0x40a0_0000, MIN_NORMAL], Err(DENORMAL)),
                ([INF, ZERO, ONE], Err(NAN)),
                ([INF, ONE, MINUS_INF], Err(NAN)),
                ([ONE, ONE, INF], Ok(INF)),
                ([MINUS_ONE, INF, ONE], Ok(MINUS_INF)),
                // 2^-200 alone is too small; under 1 it is rounded away,
                // and so is 2^-48.
                ([0x0d80_0000, 0x0d80_0000, ZERO], Err(DENORMAL)),
                ([0x0d80_0000, 0x0d80_0000, ONE], Ok(ONE)),
                ([0x3380_0000, 0x3380_0000, ONE], Ok(ONE)),
                // 15 + 2^-24 and 15 - 2^-24.
                ([0x4040_0000, 0x40a0_0000, 0x3380_0000], Ok(0x4170_0000)),
                ([0x4040_0000, 0x40a0_0000, 0xb380_0000], Ok(0x4170_0000)),
                ([ONE, ONE, QUIET], Err(NAN)),
                ([ONE, TINIEST, ONE], Err(DENORMAL)),
            ],
        );
    }
    // The vector tells one rounding from two.
    let [a, b, c] = TWICE_ROUNDED.map(|bits| f64::from(float(bits)));
    assert_eq!(((a * b + c) as f32).to_bits(), 0x3f80_0002);
}

#[test]
fn minimum_maximum_and_median_order_by_value() {
    let (three, five) = (0x4040_0000, 0x40a0_0000);
    check(
        "v_min_f32",
        &[
            ([ONE, TWO, 0], Ok(ONE)),
            ([MINUS_ONE, 0xc000_0000, 0], Ok(0xc000_0000)),
            ([INF, MINUS_INF, 0], Ok(MINUS_INF)),
            ([MINUS_ZERO, MINUS_ZERO, 0], Ok(MINUS_ZERO)),
            ([MINUS_ZERO, ONE, 0], Ok(MINUS_ZERO)),
            ([ZERO, MINUS_ZERO, 0], Err(SIGNED_ZERO)),
            ([MINUS_ZERO, ZERO, 0], Err(SIGNED_ZERO)),
            ([QUIET, ZERO, 0], Err(NAN)),
            ([ONE, TINIEST, 0], Err(DENORMAL)),
            // The third value is not read.
            ([ZERO, ZERO, MINUS_ZERO], Ok(ZERO)),
        ],
    );
    check(
        "v_max_f32",
        &[
            ([ONE, TWO, 0], Ok(TWO)),
            ([MINUS_ONE, 0xc000_0000, 0], Ok(MINUS_ONE)),
            ([INF, MAX, 0], Ok(INF)),
            ([ZERO, ZERO, 0], Ok(ZERO)),
            ([ZERO, MINUS_ZERO, 0], Err(SIGNED_ZERO)),
        ],
    );
    // Every order of 3, 1 and 5.
    let orders = [
        [three, ONE, five],
        [three, five, ONE],
        [ONE, three, five],
        [ONE, five, three],
        [five, ONE, three],
        [five, three, ONE],
    ];
    for order in orders {
        check("v_min3_f32", &[(order, Ok(ONE))]);
        check("v_max3_f32", &[(order, Ok(five))]);
        check("v_med3_f32", &[(order, Ok(three))]);
    }
    check(
        "v_med3_f32",
        &[
            // A clamp to 0..1, as compilers write it.
            ([0x3f00_0000, ZERO, ONE], Ok(0x3f00_0000)),
            ([0xc000_0000, ZERO, ONE], Ok(ZERO)),
            ([0x40e0_0000, ZERO, ONE], Ok(ONE)),
            ([MINUS_INF, ZERO, ONE], Ok(ZERO)),
            ([MINUS_ZERO, ZERO, ONE], Err(SIGNED_ZERO)),
            ([ONE, MINUS_ZERO, ZERO], Err(SIGNED_ZERO)),
            ([ONE, ONE, QUIET], Err(NAN)),
            ([ONE, ONE, TINIEST], Err(DENORMAL)),
        ],
    );
    check("v_min3_f32", &[([ONE, ZERO, MINUS_ZERO], Err(SIGNED_ZERO))]);
    check("v_max3_f32", &[([MINUS_ZERO, ONE, ZERO], Err(SIGNED_ZERO))]);
}

#[test]
fn roundings_to_a_whole_number_keep_the_sign_of_zero() {
    /// 8388607.5, the last float with a half, and the whole numbers
    /// below and above it.
    const LAST_HALF: u32 = 0x4aff_ffff;
    const BELOW: u32 = 0x4aff_fffe;
    const ABOVE: u32 = 0x4b00_0000;
    /// 1.5, -1.5, 0.5, -0.5, 8388607.5 and -8388607.5.
    const INPUTS: [u32; 6] = [
        0x3fc0_0000,
        0xbfc0_0000,
        0x3f00_0000,
        0xbf00_0000,
        LAST_HALF,
        LAST_HALF | SIGN,
    ];
    let minus_two = TWO | SIGN;
    let rounded = [
        (
            "v_trunc_f32",
            [ONE, MINUS_ONE, ZERO, MINUS_ZERO, BELOW, BELOW | SIGN],
        ),
        (
            "v_floor_f32",
            [ONE, minus_two, ZERO, MINUS_ONE, BELOW, ABOVE | SIGN],
        ),
        (
            "v_ceil_f32",
            [TWO, MINUS_ONE, ONE, MINUS_ZERO, ABOVE, BELOW | SIGN],
        ),
        // Ties go to the even whole number.
        (
            "v_rndne_f32",
            [TWO, minus_two, ZERO, MINUS_ZERO, ABOVE, ABOVE | SIGN],
        ),
    ];
    for (name, results) in rounded {
        for (input, result) in INPUTS.into_iter().zip(results) {
            check(name, &[([input, 0, 0], Ok(result))]);
        }
        check(
            name,
            &[
                // Whole already, zero and infinite.
                ([0x4b80_0000, 0, 0], Ok(0x4b80_0000)),
                ([0x4b00_0001, 0, 0], Ok(0x4b00_0001)),
                ([MINUS_ZERO, 0, 0], Ok(MINUS_ZERO)),
                ([ZERO, 0, 0], Ok(ZERO)),
                ([MINUS_INF, 0, 0], Ok(MINUS_INF)),
                ([QUIET, 0, 0], Err(NAN)),
                ([TINIEST, 0, 0], Err(DENORMAL)),
            ],
        );
    }
    check(
        "v_rndne_f32",
        &[
            // 8388606.5 and 2.5 go down to the even, 3.5 up; just above
            // and just below 0.5.
            ([0x4aff_fffd, 0, 0], Ok(0x4aff_fffc)),
            ([0x4020_0000, 0, 0], Ok(TWO)),
            ([0x4060_0000, 0, 0], Ok(0x4080_0000)),
            ([0x3f00_0001, 0, 0], Ok(ONE)),
            ([0x3eff_ffff, 0, 0], Ok(ZERO)),
        ],
    );
}

#[test]
fn a_fraction_is_the_value_less_its_floor_and_never_one() {
    check(
        "v_fract_f32",
        &[
            ([0x3fc0_0000, 0, 0], Ok(0x3f00_0000)),
            ([0xbfc0_0000, 0, 0], Ok(0x3f00_0000)),
            ([0x3f40_0000, 0, 0], Ok(0x3f40_0000)),
            // -0.25 gives 0.75.
            ([0xbe80_0000, 0, 0], Ok(0x3f40_0000)),
            ([TWO, 0, 0], Ok(ZERO)),
            ([MINUS_ZERO, 0, 0], Ok(ZERO)),
            ([0x4b80_0000, 0, 0], Ok(ZERO)),
            // -2^-24 gives the float below 1; -2^-25 is a tie that rounds
            // to 1, and -2^-30 rounds to 1.
            ([0xb380_0000, 0, 0], Ok(0x3f7f_ffff)),
            ([0xb300_0000, 0, 0], Err(FRACT_ONE)),
            ([0xb180_0000, 0, 0], Err(FRACT_ONE)),
            ([INF, 0, 0], Err(NAN)),
            ([SIGNALLING, 0, 0], Err(NAN)),
            ([LARGEST_DENORMAL, 0, 0], Err(DENORMAL)),
            // The smallest normal is its own fraction, and refused as a
            // result; one unit above it runs.
            ([MIN_NORMAL, 0, 0], Err(DENORMAL)),
            ([0x0080_0001, 0, 0], Ok(0x0080_0001)),
        ],
    );
}

#[test]
fn integers_convert_to_the_nearest_float() {
    check(
        "v_cvt_f32_i32",
        &[
            ([0, 0, 0], Ok(ZERO)),
            ([1, 0, 0], Ok(ONE)),
            ([u32::MAX, 0, 0], Ok(MINUS_ONE)),
            // 2^24, and 2^24 + 1 and 2^24 + 3, which are ties.
            ([0x0100_0000, 0, 0], Ok(0x4b80_0000)),
            ([0x0100_0001, 0, 0], Ok(0x4b80_0000)),
            ([0x0100_0003, 0, 0], Ok(0x4b80_0002)),
            ([0xfeff_ffff, 0, 0], Ok(0xcb80_0000)),
            // 2^31 - 1 rounds to 2^31; -2^31 is exact.
            ([0x7fff_ffff, 0, 0], Ok(0x4f00_0000)),
            ([0x8000_0000, 0, 0], Ok(0xcf00_0000)),
        ],
    );
    check(
        "v_cvt_f32_u32",
        &[
            ([0, 0, 0], Ok(ZERO)),
            ([0x0100_0001, 0, 0], Ok(0x4b80_0000)),
            ([0x8000_0000, 0, 0], Ok(0x4f00_0000)),
            // 2^32 - 1 rounds to 2^32.
            ([u32::MAX, 0, 0], Ok(0x4f80_0000)),
            ([0xffff_ff7f, 0, 0], Ok(0x4f7f_ffff)),
        ],
    );
}

#[test]
fn floats_convert_toward_zero_and_refuse_what_does_not_fit() {
    check(
        "v_cvt_i32_f32",
        &[
            ([0x3fc0_0000, 0, 0], Ok(1)),
            ([0xbfc0_0000, 0, 0], Ok(u32::MAX)),
            ([0x3f7f_ffff, 0, 0], Ok(0)),
            ([MINUS_ZERO, 0, 0], Ok(0)),
            ([LARGEST_DENORMAL | SIGN, 0, 0], Ok(0)),
            // The largest float below 2^31, 2^31, -2^31 and the float
            // below it.
            ([0x4eff_ffff, 0, 0], Ok(0x7fff_ff80)),
            ([0x4f00_0000, 0, 0], Err(OUT_OF_RANGE)),
            ([0xcf00_0000, 0, 0], Ok(0x8000_0000)),
            ([0xcf00_0001, 0, 0], Err(OUT_OF_RANGE)),
            ([INF, 0, 0], Err(OUT_OF_RANGE)),
            ([MINUS_INF, 0, 0], Err(OUT_OF_RANGE)),
            ([QUIET, 0, 0], Err(NAN)),
        ],
    );
    check(
        "v_cvt_u32_f32",
        &[
            ([0x3fc0_0000, 0, 0], Ok(1)),
            ([0xbf00_0000, 0, 0], Ok(0)),
            ([0xbf7f_ffff, 0, 0], Ok(0)),
            ([MINUS_ONE, 0, 0], Err(OUT_OF_RANGE)),
            ([TINIEST, 0, 0], Ok(0)),
            ([0x4f00_0000, 0, 0], Ok(0x8000_0000)),
            // The largest float below 2^32, and 2^32.
            ([0x4f7f_ffff, 0, 0], Ok(0xffff_ff00)),
            ([0x4f80_0000, 0, 0], Err(OUT_OF_RANGE)),
            ([INF, 0, 0], Err(OUT_OF_RANGE)),
            ([SIGNALLING, 0, 0], Err(NAN)),
        ],
    );
}

#[test]
fn the_reciprocal_and_the_roots_are_the_stand_ins() {
    for name in ["v_rcp_f32", "v_rcp_iflag_f32"] {
        check(
            name,
            &[
                ([TWO, 0, 0], Ok(0x3f00_0000)),
                ([0xc000_0000, 0, 0], Ok(0xbf00_0000)),
                // 1/3.
                ([0x4040_0000, 0, 0], Ok(0x3eaa_aaab)),
                ([ZERO, 0, 0], Ok(INF)),
                ([MINUS_ZERO, 0, 0], Ok(MINUS_INF)),
                ([INF, 0, 0], Ok(ZERO)),
                ([MINUS_INF, 0, 0], Ok(MINUS_ZERO)),
                // 1 / 2^126 is the smallest normal, refused; the float
                // below 2^126 gives one unit more.
                ([MAX, 0, 0], Err(DENORMAL)),
                ([0x7e80_0000, 0, 0], Err(DENORMAL)),
                ([0x7e7f_ffff, 0, 0], Ok(0x0080_0001)),
                ([QUIET, 0, 0], Err(NAN)),
                ([TINIEST, 0, 0], Err(DENORMAL)),
            ],
        );
    }
    check(
        "v_sqrt_f32",
        &[
            ([0x4080_0000, 0, 0], Ok(TWO)),
            ([0x3e80_0000, 0, 0], Ok(0x3f00_0000)),
            ([TWO, 0, 0], Ok(0x3fb5_04f3)),
            ([ZERO, 0, 0], Ok(ZERO)),
            ([MINUS_ZERO, 0, 0], Ok(MINUS_ZERO)),
            ([INF, 0, 0], Ok(INF)),
            ([MINUS_ONE, 0, 0], Err(NAN)),
            ([MINUS_INF, 0, 0], Err(NAN)),
            ([SIGNALLING, 0, 0], Err(NAN)),
            ([LARGEST_DENORMAL, 0, 0], Err(DENORMAL)),
        ],
    );
    // The reciprocal of the rounded root: two roundings.
    check(
        "v_rsq_f32",
        &[
            // One unit above the correctly rounded 0x3f7ffff9.
            ([0x3f80_0007, 0, 0], Ok(0x3f7f_fffa)),
            ([0x4080_0000, 0, 0], Ok(0x3f00_0000)),
            ([TWO, 0, 0], Ok(0x3f35_04f3)),
            ([ZERO, 0, 0], Ok(INF)),
            ([MINUS_ZERO, 0, 0], Ok(MINUS_INF)),
            ([INF, 0, 0], Ok(ZERO)),
            ([0xc080_0000, 0, 0], Err(NAN)),
            ([QUIET, 0, 0], Err(NAN)),
            ([TINIEST, 0, 0], Err(DENORMAL)),
        ],
    );
}

#[test]
fn each_condition_holds_for_the_relations_of_its_number() {
    // Pairs with each relation, worked out by hand.
    let pairs = [
        (ONE, TWO, LESS),
        (MINUS_INF, MAX, LESS),
        (0xc000_0000, MINUS_ONE, LESS),
        (TWO, TWO, EQUAL),
        (ZERO, MINUS_ZERO, EQUAL),
        (INF, INF, EQUAL),
        (TWO, ONE, GREATER),
        (ZERO, MINUS_ONE, GREATER),
        (QUIET, ONE, UNORDERED),
        (ONE, SIGNALLING, UNORDERED),
        (QUIET, QUIET, UNORDERED),
    ];
    for (relations, name) in (0..).zip(COMPARES) {
        for (a, b, relation) in pairs {
            assert_eq!(
                compare(relations, a, b),
                Ok(relations & relation != 0),
                "{name} {a:#x} {b:#x}"
            );
        }
        // A denormal is refused by every condition that reads.
        let reads = name != "f_f32" && name != "tru_f32";
        for (a, b) in [(TINIEST, ONE), (ONE, LARGEST_DENORMAL | SIGN)] {
            let want = if reads {
                Err(DENORMAL)
            } else {
                Ok(name == "tru_f32")
            };
            assert_eq!(compare(relations, a, b), want, "{name} {a:#x} {b:#x}");
        }
        assert_eq!(compare_refusals(relations).is_empty(), !reads, "{name}");
    }
    // The names say the same: `lt` is less, `nge` is not greater or equal.
    let named = |name: &str| COMPARES.iter().position(|n| *n == name).unwrap() as u8;
    assert_eq!(named("lt_f32"), LESS);
    assert_eq!(named("eq_f32"), EQUAL);
    assert_eq!(named("le_f32"), LESS | EQUAL);
    assert_eq!(named("gt_f32"), GREATER);
    assert_eq!(named("lg_f32"), LESS | GREATER);
    assert_eq!(named("ge_f32"), GREATER | EQUAL);
    assert_eq!(named("o_f32"), LESS | EQUAL | GREATER);
    assert_eq!(named("u_f32"), UNORDERED);
    assert_eq!(named("nge_f32"), UNORDERED | LESS);
    assert_eq!(named("nlg_f32"), UNORDERED | EQUAL);
    assert_eq!(named("ngt_f32"), UNORDERED | LESS | EQUAL);
    assert_eq!(named("nle_f32"), UNORDERED | GREATER);
    assert_eq!(named("neq_f32"), UNORDERED | LESS | GREATER);
    assert_eq!(named("nlt_f32"), UNORDERED | GREATER | EQUAL);
    assert_eq!(named("tru_f32"), ANY_RELATION);
}

#[test]
fn source_modifiers_and_the_clamp_work_on_the_bits() {
    let mods = |abs, neg| InputMods {
        abs,
        neg,
        sext: false,
    };
    for bits in [ONE, MINUS_ONE, ZERO, MINUS_ZERO, QUIET | SIGN] {
        assert_eq!(modified(bits, mods(false, false)), bits);
        assert_eq!(modified(bits, mods(true, false)), bits & !SIGN);
        assert_eq!(modified(bits, mods(false, true)), bits ^ SIGN);
        // The absolute value first: always negative.
        assert_eq!(modified(bits, mods(true, true)), bits | SIGN);
    }
    let clamps = [
        (MINUS_ONE, Ok(ZERO)),
        (MINUS_INF, Ok(ZERO)),
        (0x8080_0001, Ok(ZERO)),
        (MINUS_ZERO, Err(SIGNED_ZERO)),
        (ZERO, Ok(ZERO)),
        (0x3f00_0000, Ok(0x3f00_0000)),
        (0x3f7f_ffff, Ok(0x3f7f_ffff)),
        (ONE, Ok(ONE)),
        (0x3f80_0001, Ok(ONE)),
        (INF, Ok(ONE)),
    ];
    for (bits, want) in clamps {
        assert_eq!(clamped(bits), want, "{bits:#x}");
    }
}

/// Values of every class an opcode tells apart.
const GRID: [u32; 22] = [
    ZERO,
    MINUS_ZERO,
    ONE,
    MINUS_ONE,
    TWO,
    0x3f00_0000,
    0xb180_0000,
    0x4040_0000,
    INF,
    MINUS_INF,
    MAX,
    MAX | SIGN,
    MIN_NORMAL,
    MIN_NORMAL | SIGN,
    0x4f00_0000,
    0x4f80_0000,
    QUIET,
    SIGNALLING | SIGN,
    TINIEST,
    LARGEST_DENORMAL | SIGN,
    0x0d80_0000,
    0x7300_0000,
];

#[test]
fn an_opcode_gives_exactly_the_refusals_it_lists() {
    for (name, op) in OPS {
        let mut given = Vec::new();
        for a in GRID {
            for b in GRID {
                for c in GRID {
                    if let Err(refusal) = (op.run)([a, b, c]) {
                        if !given.contains(&refusal) {
                            given.push(refusal);
                        }
                    }
                }
            }
        }
        for refusal in &given {
            assert!(
                op.refusals.contains(refusal),
                "{name}: {refusal} not listed"
            );
        }
        for refusal in op.refusals {
            assert!(given.contains(refusal), "{name}: {refusal} never given");
        }
        // Each is one the shader has a number for.
        for refusal in op.refusals {
            assert!(REFUSALS.iter().any(|(_, known)| known == refusal), "{name}");
        }
        // What an output modifier and a clamp do adds its own, each once:
        // what the grid's values, taken as results, give.
        for (omod, clamp) in (0..4).flat_map(|omod| [(omod, false), (omod, true)]) {
            let output = Output { omod, clamp };
            let stops = op.stops(output);
            let (own, added) = stops.split_at(op.refusals.len());
            assert_eq!(own, op.refusals, "{name}");
            let mut given: Vec<Refusal> = Vec::new();
            let results = GRID
                .iter()
                .filter(|bits| !is_nan(**bits) && !is_denormal(**bits));
            for refusal in results.filter_map(|bits| output.apply(*bits).err()) {
                if !own.contains(&refusal) && !given.contains(&refusal) {
                    given.push(refusal);
                }
            }
            assert!(
                added.iter().all(|stop| given.contains(stop)),
                "{name}: {added:?}"
            );
            assert_eq!(added.len(), given.len(), "{name}: {output:?}");
        }
    }
}

#[test]
fn an_output_modifier_moves_the_exponent_and_clears_a_zeros_sign() {
    for (omod, steps) in [(0, 0), (1, 1), (2, 2), (3, -1)] {
        let output = Output { omod, clamp: false };
        for sign in [0, SIGN] {
            let of = |bits: u32| output.apply(bits | sign);
            let zero = if omod == 0 { sign } else { 0 };
            assert_eq!(of(0), Ok(zero), "{omod}");
            for exponent in 1..=254 {
                for fraction in [0, 1, 0x55_5555, 0x7f_ffff] {
                    let bits = (exponent as u32) << 23 | fraction;
                    let want = match (exponent + steps, fraction) {
                        (255.., _) => Ok(INFINITY | sign),
                        (..=0, _) | (1, 0) if steps < 0 => Err(DENORMAL),
                        (moved, _) => Ok((moved as u32) << 23 | fraction | sign),
                    };
                    assert_eq!(of(bits), want, "{omod} of {bits:#x}");
                }
            }
            let infinite = match omod {
                3 => Err(HALVED_INFINITY),
                _ => Ok(INFINITY | sign),
            };
            assert_eq!(of(INFINITY), infinite, "{omod}");
        }
    }
    // The clamp comes after: 0.75 twice is more than 1, and a zero has no
    // sign left to refuse.
    let twice = Output {
        omod: 1,
        clamp: true,
    };
    assert_eq!(twice.apply(0x3f40_0000), Ok(ONE));
    assert_eq!(twice.apply(MINUS_ZERO), Ok(0));
    assert_eq!(twice.apply(MAX), Ok(ONE));
}

#[test]
fn the_opcodes_that_round_or_stand_in_are_the_ones_named() {
    let of = |basis| -> Vec<&str> {
        let ops = OPS.iter().filter(|(_, op)| op.basis == basis);
        ops.map(|(name, _)| *name).collect()
    };
    assert_eq!(
        of(Basis::NearestEven),
        [
            "v_add_f32",
            "v_sub_f32",
            "v_subrev_f32",
            "v_mul_f32",
            "v_mul_legacy_f32",
            "v_fma_f32",
            "v_fmaak_f32",
            "v_fmamk_f32",
            "v_fma_legacy_f32",
            "v_fmac_f32",
            "v_cubema_f32",
            "v_fract_f32",
            "v_cvt_f32_i32",
            "v_cvt_f32_u32",
        ]
    );
    assert_eq!(
        of(Basis::StandIn),
        [
            "v_cvt_pk_u8_f32",
            "v_rcp_f32",
            "v_rcp_iflag_f32",
            "v_rsq_f32",
            "v_sqrt_f32",
            "v_exp_f32",
            "v_log_f32",
            "v_sin_f32",
            "v_cos_f32"
        ]
    );
    // Only a float result is clamped: not the conversions to integers.
    // A byte made a float takes no modifier, so its clamp is refused too.
    let unclamped = OPS.iter().filter(|(_, op)| !op.clamps);
    let unclamped: Vec<&str> = unclamped.map(|(name, _)| *name).collect();
    assert_eq!(
        unclamped,
        [
            "v_cvt_pk_u8_f32",
            "v_cvt_f32_ubyte0",
            "v_cvt_f32_ubyte1",
            "v_cvt_f32_ubyte2",
            "v_cvt_f32_ubyte3",
            "v_cvt_i32_f32",
            "v_cvt_u32_f32",
        ]
    );
    // The bytes are exact, so a shader of them is not approximate.
    let exact = OPS.iter().filter(|(name, _)| name.contains("ubyte"));
    assert!(
        exact.clone().count() == 4 && exact.into_iter().all(|(_, op)| op.basis == Basis::Exact)
    );
}

/// How far `got` is from `want`, in units in the last place of a single
/// float of `want`'s exponent; for a `want` of 0, `got`'s own size.
pub(super) fn units_off(got: u32, want: f64) -> f64 {
    let got = f64::from(f32::from_bits(got));
    if want == 0.0 {
        return got.abs();
    }
    let unit = 2f64.powi(want.abs().log2().floor() as i32 - (f32::MANTISSA_DIGITS - 1) as i32);
    (got - want).abs() / unit
}
