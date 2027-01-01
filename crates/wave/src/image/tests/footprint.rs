//! The levels of detail and the anisotropic taps an `image_sample` takes for
//! its footprint, and the levels an `image_sample_b` and an `image_sample_l`
//! take by the number they are given: [`Reads::chosen`],
//! [`Reads::at_level`], [`Filter::taps`] and the samples of a wave. What is
//! expected is worked by hand from the D3D11.3 functional spec's §7.18.10
//! and §7.18.11: levels in 256ths, rounded to the nearest.

use super::*;
use std::f32::consts::SQRT_2;

/// The base level [`asked`] is about, its sides unlike so that a mix-up of
/// the two shows; 8 by 2, then 4 by 1, 2 by 1 and 1 by 1.
const SIZE: [u32; 3] = [8, 2, 1];
/// Its last level, and that in 256ths.
const LAST: u32 = 3;
const LAST_LOD: u32 = 3 * 256;
/// The largest `MAX_LOD`, and no `MIN_LOD`.
const NO_LIMITS: u32 = 0xfff << 12;

/// An S# of `MAX_ANISO_RATIO` `ratio` and the filters that ask for it, with
/// `bias` in `LOD_BIAS` and a linear mip filter.
fn sampler(ratio: u32, bias: i32) -> Sampler {
    let filters = 3 << 20 | 3 << 22 | 2 << 26;
    Sampler::of([ratio << 9, NO_LIMITS, bias as u32 & 0x3fff | filters, 0])
}

/// What `sampler` reads for the derivatives `x` and `y`, in texels.
fn chosen(sampler: &Sampler, x: [f32; 2], y: [f32; 2]) -> Option<Reads> {
    let coords = |[u, v]: [f32; 2]| [u / 8.0, v / 2.0, 0.0];
    Reads::chosen(sampler, [coords(x), coords(y)], SIZE, LAST, 0)
}

/// As [`chosen`], the level in 256ths and the number of taps.
fn asked(sampler: &Sampler, x: [f32; 2], y: [f32; 2]) -> (u32, u32) {
    let reads = chosen(sampler, x, y).expect("a footprint to measure");
    let part = (reads.weight * 256.0) as u32;
    let [first, second] = reads.levels;
    assert_eq!(second, first + u32::from(part != 0), "{reads:?}");
    (first * 256 + part, reads.taps)
}

#[test]
fn a_logarithm_is_in_1024ths_rounded_down() {
    for power in -126..=127 {
        assert_eq!(log2(2f32.powi(power)), power * 1024, "2^{power}");
    }
    for (value, want) in [
        // log2 3 is 1.5849625, log2 10 3.3219281, and that of a tenth its
        // negative, rounded down too.
        (3.0, 1623),
        (10.0, 3401),
        (0.1, -3402),
        // Just under 2, and the largest float.
        (f32::from_bits(2f32.to_bits() - 1), 1023),
        (f32::MAX, 128 * 1024 - 1),
        (0.0, LOG_OF_ZERO),
        (f32::from_bits(1), LOG_OF_ZERO),
        (f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1), LOG_OF_ZERO),
    ] {
        assert_eq!(log2(value), want, "{value:e}");
    }
}

#[test]
fn a_square_footprint_asks_for_the_level_where_its_side_is_a_texel() {
    for ratio in 0..=MOST_ANISO_RATIO {
        for (side, want) in [
            (1.0, 0),
            (2.0, 256),
            (4.0, 512),
            (8.0, LAST_LOD),
            // Between two levels: 2^(1/4), 2^(1/2), 2^(3/4) and 2^(3/2).
            (SQRT_2.sqrt(), 64),
            (SQRT_2, 128),
            (SQRT_2 * SQRT_2.sqrt(), 192),
            (2.0 * SQRT_2, 256 + 128),
            // Magnified, and past the last level.
            (0.99, 0),
            (0.25, 0),
            (4.0 * SQRT_2, 512 + 128),
            (8.0 * SQRT_2, LAST_LOD),
            (1e6, LAST_LOD),
        ] {
            let got = asked(&sampler(ratio, 0), [side, 0.0], [0.0, side]);
            assert_eq!(got, (want, 1), "side {side}, ratio {ratio}");
        }
    }
    let reads = chosen(&sampler(2, 0), [SQRT_2, 0.0], [0.0, SQRT_2]);
    let want = Reads {
        levels: [0, 1],
        weight: 0.5,
        taps: 1,
        line: [0.0, SQRT_2 / 2.0],
    };
    assert_eq!(reads, Some(want));
}

#[test]
fn without_anisotropy_the_longer_side_gives_the_level() {
    let plain = sampler(0, 0);
    for (x, y, want) in [
        ([4.0, 0.0], [0.0, 1.0], 512),
        ([1.0, 0.0], [0.0, 4.0], 512),
        ([8.0, 0.0], [0.0, 0.0], LAST_LOD),
        // Not at right angles: lengths 4 and the root of 10.
        ([4.0, 0.0], [1.0, 3.0], 512),
        // A length of 5 that no one coordinate has: log2 5 is 2.3219281.
        ([3.0, 4.0], [0.0, 1.0], 594),
    ] {
        assert_eq!(asked(&plain, x, y), (want, 1), "{x:?} {y:?}");
    }
}

#[test]
fn an_anisotropic_footprint_takes_taps_by_its_ratio_and_its_level_by_its_shorter_side() {
    // MAX_ANISO_RATIO, the longer side and the shorter, then the level and
    // the taps.
    for (ratio, long, short, want) in [
        (2, 2.0, 1.0, (0, 2)),
        (2, 3.0, 1.0, (0, 3)),
        (2, 4.0, 1.0, (0, 4)),
        (2, 4.0, 2.0, (256, 2)),
        (2, 5.0, 2.0, (256, 3)),
        (2, 6.0, 2.0, (256, 3)),
        // Longer than the S# allows: the longer side over 4 gives the
        // level, 2, 7/4 (log2 0.8073549) and 4.
        (2, 8.0, 1.0, (256, 4)),
        (2, 7.0, 1.0, (207, 4)),
        (2, 16.0, 2.0, (512, 4)),
        (1, 4.0, 1.0, (256, 2)),
        (3, 8.0, 1.0, (0, 8)),
        (3, 16.0, 1.0, (256, 8)),
        (4, 16.0, 1.0, (0, 16)),
        (4, 32.0, 1.0, (256, 16)),
        // The guide's table ends at 16x.
        (5, 32.0, 1.0, (256, 16)),
        (7, 32.0, 1.0, (256, 16)),
    ] {
        let s = sampler(ratio, 0);
        let case = format!("{long} by {short}, ratio {ratio}");
        assert_eq!(asked(&s, [long, 0.0], [0.0, short]), want, "{case}");
        assert_eq!(asked(&s, [short, 0.0], [0.0, long]), want, "{case}, down");
    }
}

#[test]
fn a_shorter_side_under_a_texel_leaves_the_longer_ones_texels_for_taps() {
    let s = sampler(2, 0);
    for (long, short, want) in [
        (0.5, 0.1, (0, 1)),
        (1.0, 0.25, (0, 1)),
        (1.5, 0.9, (0, 2)),
        (2.0, 0.5, (0, 2)),
        (2.5, 0.25, (0, 3)),
        (3.0, 0.5, (0, 3)),
        (4.0, 0.5, (0, 4)),
        // 6/4 of a texel, so the ratio is not cut: log2 1.5 is 0.5849625.
        (6.0, 0.5, (150, 4)),
    ] {
        let got = asked(&s, [0.0, long], [short, 0.0]);
        assert_eq!(got, want, "{long} by {short}");
    }
    // The level itself is not cut at 0 before the bias: -1, then 2 more.
    let got = asked(&sampler(2, 512), [2.0, 0.0], [0.0, 0.5]);
    assert_eq!(got, (256, 2));
}

#[test]
fn a_skewed_footprint_is_measured_by_its_area() {
    let s = sampler(2, 0);
    // Squared lengths 16 and 10 and an area of 12: a ratio of 4/3, and a
    // shorter side of 12/4, log2 3 being 1.5849625.
    for (x, y) in [
        ([4.0, 0.0], [1.0, 3.0]),
        ([1.0, 3.0], [4.0, 0.0]),
        ([4.0, 0.0], [-1.0, -3.0]),
    ] {
        assert_eq!(asked(&s, x, y), (406, 2), "{x:?} {y:?}");
    }
    // A square turned, its side 5: log2 5 is 2.3219281.
    assert_eq!(asked(&s, [3.0, 4.0], [-4.0, 3.0]), (594, 1));
}

#[test]
fn a_footprint_without_area_runs() {
    // None at all, whatever the bias: nothing is smaller.
    for ratio in [0, 2] {
        for bias in [0, 0x1fff] {
            let got = asked(&sampler(ratio, bias), [0.0; 2], [0.0; 2]);
            assert_eq!(got, (0, 1), "ratio {ratio}, bias {bias}");
        }
    }
    // A line: as many taps as the S# allows, or as it is texels long.
    let s = sampler(2, 0);
    for (x, y, want) in [
        ([0.5, 0.0], [0.0, 0.0], (0, 1)),
        ([3.0, 0.0], [0.0, 0.0], (0, 3)),
        ([8.0, 0.0], [0.0, 0.0], (256, 4)),
        ([0.0, 0.0], [0.0, 8.0], (256, 4)),
        ([8.0, 0.0], [8.0, 0.0], (256, 4)),
        // The root of 32, over 4.
        ([4.0, 4.0], [4.0, 4.0], (128, 4)),
    ] {
        assert_eq!(asked(&s, x, y), want, "{x:?} {y:?}");
    }
}

#[test]
fn the_taps_lie_along_the_longer_derivative_in_texels() {
    let s = sampler(2, 0);
    let line = |x, y| chosen(&s, x, y).unwrap().line;
    // In the coordinates' units, 8 and 2 texels long: along x is the
    // shorter there.
    assert_eq!(line([4.0, 0.5], [0.0, 2.0]), [0.5, 0.25]);
    assert_eq!(line([2.0, 0.0], [1.0, 3.0]), [0.125, 1.5]);
    assert_eq!(line([2.0, 0.0], [0.0, 2.0]), [0.0, 1.0], "equal: along y");
}

#[test]
fn a_footprint_not_finite_or_too_long_to_square_is_refused() {
    for ratio in [0, 2] {
        let s = sampler(ratio, 0);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20] {
            for at in 0..4 {
                let mut d = [1.0, 0.0, 0.0, 1.0];
                d[at] = bad;
                let got = chosen(&s, [d[0], d[1]], [d[2], d[3]]);
                assert_eq!(got, None, "{bad} at {at}, ratio {ratio}");
            }
        }
        // 1e19 can be squared.
        assert_eq!(asked(&s, [1e19, 0.0], [0.0, 1e19]), (LAST_LOD, 1));
    }
}

#[test]
fn the_level_is_biased_then_held_to_the_samplers_limits() {
    // The footprint asks for level 1: 256.
    for (min, max, bias, want) in [
        (0, 0xfff, 0, 256),
        (0, 0xfff, 64, 320),
        (0, 0xfff, -64, 192),
        (0, 0xfff, -256, 0),
        (0, 0xfff, -0x2000, 0),
        (0, 0xfff, 0x1fff, LAST_LOD),
        (320, 0xfff, 0, 320),
        (0, 100, 0, 100),
        (320, 100, 0, 320),
        (0, 300, 512, 300),
        (200, 0xfff, -256, 200),
        (0xfff, 0xfff, 0, LAST_LOD),
    ] {
        let s = Sampler {
            min_lod: min,
            max_lod: max,
            ..sampler(0, bias)
        };
        let got = asked(&s, [2.0, 0.0], [0.0, 2.0]);
        assert_eq!(got, (want, 1), "min {min}, max {max}, bias {bias}");
        // A level that is given is held so too, and takes one tap.
        let reads = Reads::at_level(&s, 256, LAST);
        let same = chosen(&s, [2.0, 0.0], [0.0, 2.0]).unwrap();
        assert_eq!((reads.levels, reads.weight), (same.levels, same.weight));
        assert_eq!((reads.taps, reads.line), (1, Reads::ONE.line));
    }
}

#[test]
fn a_given_bias_is_added_to_the_samplers() {
    // Two taps and the level of the shorter side, 1.
    let (x, y) = ([4.0, 0.0], [0.0, 2.0]);
    let by = [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for (samplers, given) in [(0, 0), (0, 300), (64, 236), (-256, 556), (0x1fff, -0x1e00)] {
        let biased = Reads::chosen(&sampler(2, samplers), by, SIZE, LAST, given);
        let whole = chosen(&sampler(2, samplers + given), x, y);
        assert_eq!(biased, whole, "{samplers} and {given}");
        assert_eq!(whole.unwrap().taps, 2);
    }
}

#[test]
fn a_given_level_is_held_then_rounded_to_a_256th() {
    for most in [MOST_LEVEL, MOST_BIAS] {
        let edge = most as i32 * 256;
        for (value, want) in [
            (0.0, 0),
            (-0.0, 0),
            (1e-40, 0),
            (1.0, 256),
            (-1.5, -384),
            // Half way goes to the even one, and past it to the nearest.
            (0.5 / 256.0, 0),
            (1.5 / 256.0, 2),
            (-2.5 / 256.0, -2),
            (0.501 / 256.0, 1),
            (2.499 / 256.0, 2),
            (most, edge),
            (-most, -edge),
            (most * 1.01, edge),
            (-most * 1.01, -edge),
            (f32::MAX, edge),
            (f32::INFINITY, edge),
            (f32::NEG_INFINITY, -edge),
        ] {
            let got = given_level(value.to_bits(), most);
            assert_eq!(got, Ok(want), "{value:e} held to {most}");
        }
        for nan in [0x7f80_0001, 0x7fc0_0000, 0xffff_ffff] {
            assert_eq!(given_level(nan, most), Err(float::NAN), "{nan:#x}");
        }
    }
}

#[test]
fn the_mip_filter_picks_the_base_level_the_nearest_or_the_two_nearest() {
    let levels = |mip_filter, side, bias| {
        let s = Sampler {
            mip_filter,
            ..sampler(0, bias)
        };
        let reads = chosen(&s, [side, 0.0], [0.0, side]).unwrap();
        (reads.levels, reads.weight)
    };
    for (side, bias) in [(1.0, 0), (4.0, 0), (1.0, 512)] {
        assert_eq!(levels(0, side, bias), ([0, 0], 0.0), "none, {side} {bias}");
    }
    // Half way is the next level.
    for (bias, want) in [
        (-300, 0),
        (0, 0),
        (127, 0),
        (128, 1),
        (383, 1),
        (384, 2),
        (0x1fff, LAST),
    ] {
        let got = levels(MIP_FILTER_POINT, 1.0, bias);
        assert_eq!(got, ([want; 2], 0.0), "point, {bias}");
    }
    for (bias, want) in [
        (127, ([0, 1], 127.0 / 256.0)),
        (256, ([1, 1], 0.0)),
        (257, ([1, 2], 1.0 / 256.0)),
        (767, ([2, 3], 255.0 / 256.0)),
        (768, ([3, 3], 0.0)),
        (769, ([3, 3], 0.0)),
    ] {
        assert_eq!(levels(MIP_FILTER_LINEAR, 1.0, bias), want, "linear, {bias}");
    }
}

#[test]
fn a_ratio_is_of_the_anisotropic_filter_alone() {
    // 8 texels by 1: 4 taps of level 1 through the filter that asks for
    // them, one of level 3 through the plain ones.
    for (xy, want) in [(3, (256, 4)), (1, (LAST_LOD, 1)), (0, (LAST_LOD, 1))] {
        let s = Sampler {
            mag_filter: xy,
            min_filter: xy,
            ..sampler(2, 0)
        };
        assert_eq!(asked(&s, [8.0, 0.0], [0.0, 1.0]), want, "filter {xy}");
    }
    // One of each, both bilinear: alike at a ratio of 1x, and by the
    // footprint above it.
    for (mag, min) in [(1, 3), (3, 1)] {
        let of = |ratio| Sampler {
            mag_filter: mag,
            min_filter: min,
            ..sampler(ratio, 0)
        };
        assert_eq!(
            of(0).check(ImageOp::Sample, Shape::Plane),
            Ok(Filter::Bilinear)
        );
        let refused = Err(launch::LOD_FROM_QUAD);
        assert_eq!(
            of(1).check(ImageOp::Sample, Shape::Plane),
            refused,
            "{mag}, {min}"
        );
        assert_eq!(
            of(1).check(ImageOp::SampleZero, Shape::Plane),
            Ok(Filter::Bilinear)
        );
    }
}

#[test]
fn a_ratio_a_1024th_over_a_whole_number_takes_no_more_taps() {
    let taps = |short: f32, long: f32| asked(&sampler(2, 0), [short, 0.0], [0.0, long]).1;
    let over = |power| 1.0 + 2f32.powi(power);
    assert_eq!(taps(2.0, 2.0 * over(-11)), 1);
    assert_eq!(taps(2.0, 2.0 * over(-10)), 1);
    assert_eq!(taps(2.0, 2.0 * over(-9)), 2);
    assert_eq!(taps(2.0, 4.0 * over(-11)), 2);
    assert_eq!(taps(2.0, 4.0 * over(-9)), 3);
    // A square one texel wide, the longer side by the rounding alone.
    assert_eq!(taps(1.0, over(-11)), 1);
    // As long, and by the rounding above the texels that cut the ratio.
    assert_eq!(taps(0.5, over(-11)), 1);
    assert_eq!(taps(0.5, over(-9)), 2);
}

#[test]
fn a_footprint_of_denormals_is_none() {
    let none = (0, 1);
    for side in [f32::from_bits(1), 1e-40, 1e-20] {
        let got = asked(&sampler(2, 0x1fff), [side, 0.0], [0.0, side]);
        assert_eq!(got, none, "{side:e}");
    }
}

/// An image of `levels`, the base one `width` by `height`.
fn of(width: u32, height: u32, levels: &[&dyn Fn(u32, u32) -> f32]) -> Image {
    let sizes = (0..).map(|level| ((width >> level).max(1), (height >> level).max(1)));
    let texels = sizes.zip(levels).flat_map(|((w, h), value)| {
        let places = (0..h).flat_map(move |y| (0..w).map(move |x| (x, y)));
        places.map(|(x, y)| [value(x, y).to_bits(); CHANNELS])
    });
    Image {
        t: [0; 8],
        width,
        height,
        depth: 1,
        texels: texels.collect(),
    }
}

const WRAP: [u32; 3] = [TEX_WRAP; 3];

/// Channel x of what `reads` gives of `image` at `u` and `v`.
fn tapped(filter: Filter, image: &Image, [u, v]: [f32; 2], reads: &Reads) -> Result<f32, Refusal> {
    let texel = filter.taps(image, [u.to_bits(), v.to_bits(), 0], WRAP, reads)?;
    assert_eq!(texel, [texel[0]; CHANNELS]);
    Ok(f32::from_bits(texel[0]))
}

#[test]
fn the_taps_are_evenly_spaced_along_the_line_and_weigh_the_same() {
    // A line of 60 texels across and 60 up, its middle that of texel
    // (32, 32): tap i of n is 60i / (n + 1) - 30 along it.
    let taps: [&[i32]; 4] = [&[0], &[-10, 10], &[-15, 0, 15], &[-18, -6, 6, 18]];
    for along in taps {
        let n = along.len();
        let reads = Reads {
            taps: n as u32,
            line: [60.0 / 64.0, -60.0 / 64.0],
            ..Reads::ONE
        };
        for by in along {
            let place = ((32 + by) as u32, (32 - by) as u32);
            let image = of(64, 64, &[&|x, y| f32::from((x, y) == place) * 12.0]);
            let got = tapped(Filter::Point, &image, [32.5 / 64.0; 2], &reads);
            assert_eq!(got, Ok(12.0 / n as f32), "{by} of {n}");
        }
    }
}

/// What this proves: a tap's coordinate is flushed as D3D flushes it, which
/// next to 0 is the difference between the first texel and the last.
#[test]
fn a_taps_denormal_place_is_flushed() {
    let least = f32::MIN_POSITIVE;
    let image = of(4, 1, &[&|x, _| x as f32]);
    for (u, line, want) in [
        // At 1/6 of the line before and after: the line's part is a normal
        // number, and the coordinate before it a denormal below 0.
        (least / 2.0, 7.0 * least, 1.5),
        // The line's part is a denormal, so both are where the sample is.
        (-least, 1.5 * least, 3.0),
    ] {
        let reads = Reads {
            taps: 2,
            line: [line, 0.0],
            ..Reads::ONE
        };
        let got = tapped(Filter::Point, &image, [u, 0.0], &reads);
        assert_eq!(got, Ok(want), "{u:e} along {line:e}");
    }
}

#[test]
fn an_image_of_one_value_gives_it_whatever_the_taps_and_levels() {
    for value in [1.0f32 / 3.0, 0.1, -12345.678] {
        let image = of(4, 2, &[&|_, _| value, &|_, _| value]);
        for taps in 1..=MOST_TAPS as u32 {
            let reads = Reads {
                levels: [0, 1],
                weight: 77.0 / 256.0,
                taps,
                line: [0.37, 0.91],
            };
            let got = tapped(Filter::Bilinear, &image, [0.3, 0.6], &reads);
            assert_eq!(got, Ok(value), "{taps} taps");
        }
    }
}

#[test]
fn each_tap_blends_its_two_levels() {
    let image = of(4, 2, &[&|_, _| 1.0, &|x, _| 2.0 + x as f32, &|_, _| 6.0]);
    let reads = Reads {
        levels: [1, 2],
        weight: 0.25,
        ..Reads::ONE
    };
    // Texel 1 of level 1, which is 3, and level 2's 6.
    let at = [0.75, 0.5];
    assert_eq!(tapped(Filter::Point, &image, at, &reads), Ok(3.75));
    // Two taps, a third of the way round each way: level 1's texels 0 and
    // 1, so 2 and 3, each a quarter of the way to 6.
    let two = Reads {
        taps: 2,
        line: [1.0, 0.0],
        ..reads
    };
    assert_eq!(tapped(Filter::Point, &image, [0.5, 0.5], &two), Ok(3.375));
    // One level alone is not blended with itself, which would make a NaN
    // of an infinity.
    let image = of(4, 2, &[&|_, _| 1.0, &|_, _| f32::INFINITY]);
    let one = Reads {
        levels: [1, 1],
        ..Reads::ONE
    };
    let got = tapped(Filter::Point, &image, at, &one);
    assert_eq!(got, Ok(f32::INFINITY));
}

#[test]
fn a_coordinate_any_tap_cannot_snap_is_refused() {
    let image = of(4, 2, &[&|_, _| 1.0]);
    let two = |line: [f32; 2]| Reads {
        taps: 2,
        line,
        ..Reads::ONE
    };
    let along_u = two([6.0, 0.0]);
    for filter in [Filter::Point, Filter::Bilinear] {
        for at in [[f32::NAN, 0.5], [0.5, f32::NAN]] {
            for reads in [Reads::ONE, along_u] {
                let got = tapped(filter, &image, at, &reads);
                assert_eq!(got, Err(float::NAN), "{at:?}");
            }
        }
    }
    // The ends of the fixed point along the 4 texels across, as in
    // `bilinear_taps_at_centres_half_texels_and_edges`: one tap is inside
    // them, and of two, 1 to each side, the last or the first is not.
    for u in [2_097_152.0, 0.25 - 2_097_152.0] {
        let at = |reads: &Reads| tapped(Filter::Bilinear, &image, [u, 0.5], reads);
        assert_eq!(at(&Reads::ONE), Ok(1.0), "{u}");
        assert_eq!(at(&two([0.0, 6.0])), Ok(1.0), "{u}, along v");
        assert_eq!(at(&along_u), Err(float::NAN), "{u}");
    }
}

/// A T# of the test image's size whose levels are 0 to `last`.
fn levels_t(last: u32) -> [u32; 8] {
    t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, last), 9)
}

/// The place of lane `lane`: lane 0's of [`one_to_one`], and `texels` texels
/// of the base level from it to the next pixel each way.
fn spread(texels: f32) -> impl Fn(usize) -> (f32, f32) {
    move |lane| {
        let (x, y) = ((lane % 2) as f32, (lane % 4 / 2) as f32);
        (
            (0.75 + texels * x) / WIDTH as f32,
            (0.25 + texels * y) / HEIGHT as f32,
        )
    }
}

/// A pixel's wave of whole quads, lane 0 active, each `texels` texels a
/// pixel ([`spread`]), through S# `s` and T# `t` of `levels` levels.
fn spread_wave(t: [u32; 8], levels: u32, s: [u32; 4], texels: f32) -> Wave64 {
    let wave = pixel_wave(LANES, 1, s, spread(texels));
    given(wave, image_of_levels(t, levels))
}

/// What lane 0's place gives of level 1, channel `c`, worked by hand: u is
/// 3/8 of a texel in, so 7/8 of texel 0 and by wrapping 1/8 of texel 1;
/// there is one row.
fn level_1_want(c: u32) -> f32 {
    1000.0 + 100.0 * c as f32 + 0.125
}

/// v4..v7 of lane `lane`.
fn sampled(wave: &Wave64, lane: usize) -> [f32; CHANNELS] {
    std::array::from_fn(|c| f32::from_bits(wave.vgpr(4 + c as u8, lane)))
}

/// Lane 0's v4 after `wave` runs `line`.
fn first_of(line: Line, mut wave: Wave64) -> f32 {
    run(&mut wave, line).unwrap();
    sampled(&wave, 0)[0]
}

/// The same of [`SAMPLE`].
fn first(wave: Wave64) -> f32 {
    first_of(SAMPLE, wave)
}

#[test]
fn each_lane_reads_the_level_its_own_quad_asks_for() {
    // A quad is 1, 2 or 4 texels a pixel, in turn.
    let at = |lane: usize| spread([1.0, 2.0, 4.0][lane / 4 % 3])(lane);
    let exec = 1 | 1 << 4 | 1 << 8 | 1 << 31 | 1 << 63;
    let wave = pixel_wave(LANES, exec, TITLE_S, at);
    for mut wave in in_both_sizes(given(wave, image_of_levels(levels_t(2), 3))) {
        run(&mut wave, SAMPLE).unwrap();
        for lane in 0..LANES {
            let want = |c: u32| match lane {
                0 => one_to_one_want(0, c),
                4 => level_1_want(c).to_bits(),
                8 => (2000.0 + 100.0 * c as f32).to_bits(),
                // Two texels right of lane 4's place, so in texel 1 of
                // level 1 as that is in texel 0.
                31 => (level_1_want(c) + 0.75).to_bits(),
                63 if wave.wave == Wave::Wave64 => one_to_one_want(3, c),
                _ => UNTOUCHED,
            };
            let want = std::array::from_fn(|c| f32::from_bits(want(c as u32)));
            assert_eq!(sampled(&wave, lane), want, "{:?} lane {lane}", wave.wave);
        }
    }
}

#[test]
fn the_titles_sampler_runs_on_two_levels() {
    let t = levels_t(1);
    let level_0 = f32::from_bits(one_to_one_want(0, 0));
    for (texels, want) in [
        (0.5, level_0),
        (1.0, level_0),
        (2.0, level_1_want(0)),
        // Level 2, past the last.
        (4.0, level_1_want(0)),
    ] {
        let got = first(spread_wave(t, 2, TITLE_S, texels));
        assert_eq!(got, want, "{texels} texels a pixel");
    }
    // Half a level on by the S#'s bias: half of each.
    let mut s = TITLE_S;
    s[2] |= 128;
    let got = first(spread_wave(t, 2, s, 1.0));
    assert_eq!(got, (level_0 + level_1_want(0)) / 2.0);
}

/// `wave` with `number` in v2 of every lane.
fn numbered(mut wave: Wave64, number: f32) -> Wave64 {
    (0..LANES).for_each(|lane| wave.set_vgpr(2, lane, number.to_bits()));
    wave
}

#[test]
fn a_sample_at_a_given_level_reads_it_and_asks_no_quad() {
    let level_0 = f32::from_bits(one_to_one_want(0, 0));
    let level_1 = level_1_want(0);
    // In a wave of no quads, whatever the S#'s anisotropy and the footprint.
    let at = |t, levels, s, level| {
        let mut wave = spread_wave(t, levels, s, 4.0);
        wave.pixel_quads = false;
        in_both_sizes(numbered(wave, level)).map(|wave| first_of(SAMPLE_L, wave))
    };
    let biased = |by: u32| {
        let mut s = TITLE_S;
        s[2] |= by;
        s
    };
    for (s, level, want) in [
        (TITLE_S, 0.0, level_0),
        (TITLE_S, -3.0, level_0),
        (TITLE_S, 0.5, (level_0 + level_1) / 2.0),
        (TITLE_S, 1.0, level_1),
        (TITLE_S, 9.0, level_1),
        (biased(128), 0.0, (level_0 + level_1) / 2.0),
        // The lowest bias an S# holds, -32.
        (biased(1 << 13), 32.0, level_0),
        (biased(1 << 13), 33.0, level_1),
    ] {
        assert_eq!(at(levels_t(1), 2, s, level), [want; 2], "{level}, {s:x?}");
    }
    // Of one level none is looked at.
    for level in [1.0, f32::NAN] {
        assert_eq!(at(plain_t(), 1, TITLE_S, level), [level_0; 2], "{level}");
    }
}

#[test]
fn each_lane_gives_its_own_level_or_bias() {
    // Lane 8 is lane 0 of its quad, as lanes 0 and 4 are, at their place.
    let exec = 1 | 1 << 4 | 1 << 8;
    for (line, footprint) in [(SAMPLE_L, 4.0), (SAMPLE_B, 1.0)] {
        let wave = pixel_wave(LANES, exec, TITLE_S, spread(footprint));
        let mut wave = given(wave, image_of_levels(levels_t(2), 3));
        for (lane, number) in [(0, 2.0f32), (4, 1.0), (8, 0.0), (1, f32::NAN)] {
            wave.set_vgpr(2, lane, number.to_bits());
        }
        for mut wave in in_both_sizes(wave) {
            run(&mut wave, line).unwrap();
            let got = [0, 4, 8].map(|lane| sampled(&wave, lane)[0]);
            let level_0 = f32::from_bits(one_to_one_want(0, 0));
            assert_eq!(got, [2000.0, level_1_want(0), level_0], "{}", line.0);
            assert_eq!(wave.vgpr(4, 1), UNTOUCHED);
        }
    }
}

#[test]
fn a_bias_moves_the_level_its_footprint_asks_for() {
    let level_0 = f32::from_bits(one_to_one_want(0, 0));
    let level_1 = level_1_want(0);
    for (texels, bias, want) in [
        (1.0, 0.0, level_0),
        (1.0, 0.5, (level_0 + level_1) / 2.0),
        (2.0, 0.0, level_1),
        (2.0, -1.0, level_0),
        (2.0, -9.0, level_0),
        // Held to 16, which leaves level 17 at 1 and takes 16 to 0.
        (2f32.powi(17), -17.0, level_1),
        (2f32.powi(16), -17.0, level_0),
    ] {
        let wave = spread_wave(levels_t(1), 2, TITLE_S, texels);
        let got = first_of(SAMPLE_B, numbered(wave, bias));
        assert_eq!(got, want, "{texels} texels a pixel, {bias}");
    }
    // Its bias comes before the coordinates in a run too: it is in v0, and
    // the place in v1 and v2.
    let in_a_run: Line = (
        "image_sample_b v[4:7], v[0:2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
        &[0xf0940f08, 0x00820400],
    );
    let mut wave = spread_wave(levels_t(1), 2, TITLE_S, 2.0);
    for lane in 0..LANES {
        let [u, v] = [0, 1].map(|reg| wave.vgpr(reg, lane));
        for (reg, value) in [(0, (-1f32).to_bits()), (1, u), (2, v)] {
            wave.set_vgpr(reg, lane, value);
        }
    }
    assert_eq!(first_of(in_a_run, wave), level_0);
}

#[test]
fn a_number_given_is_refused_where_it_is_a_nan_and_looked_at() {
    let nan = |t, levels, s| numbered(spread_wave(t, levels, s, 1.0), f32::NAN);
    for line in [SAMPLE_L, SAMPLE_B] {
        refused(nan(levels_t(1), 2, TITLE_S), line, float::NAN, line.0);
    }
    // A tap to choose asks for the footprint, and so the bias.
    refused(
        nan(plain_t(), 1, TITLE_S),
        SAMPLE_B,
        float::NAN,
        "one level",
    );
    let mut plain = TITLE_S;
    plain[0] &= !(7 << 9);
    let level_0 = one_to_one_want(0, 0);
    assert_eq!(
        first_of(SAMPLE_B, nan(plain_t(), 1, plain)).to_bits(),
        level_0
    );
    // With no footprint either, that is what is named.
    for bias in [0.0, f32::NAN] {
        let mut alone = numbered(spread_wave(levels_t(1), 2, TITLE_S, 1.0), bias);
        alone.pixel_quads = false;
        refused(alone, SAMPLE_B, launch::LOD_FROM_QUAD, "no quads");
    }
}

#[test]
fn levels_count_from_the_base_level_and_a_footprint_is_measured_on_it() {
    // Level 1 of an 8 by 4 image is the test image's size.
    let t = t_words(2 * WIDTH, 2 * HEIGHT, [4, 5, 6, 7], (1, 2), 9);
    let level_0 = f32::from_bits(one_to_one_want(0, 0));
    for (texels, want) in [(1.0, level_0), (2.0, level_1_want(0))] {
        let got = first(spread_wave(t, 2, TITLE_S, texels));
        assert_eq!(got, want, "{texels} texels a pixel");
    }
}

#[test]
fn an_interpolation_gives_the_level_too() {
    let program = interpolated_sample([P1_X, P2_X, P1_Y, P2_Y], &[]);
    let level_0 = f32::from_bits(one_to_one_want(0, 0));
    for (texels, want) in [(1.0, level_0), (2.0, level_1_want(0))] {
        let wave = interpolating_wave(Some(ONE_TEXEL.map(|d| d * texels)));
        for mut wave in in_both_sizes(given(wave, image_of_levels(levels_t(1), 2))) {
            wave.run(&program, STEP_LIMIT).unwrap();
            assert_eq!(sampled(&wave, 0)[0], want, "{texels} texels a pixel");
        }
    }
    let mut wave = given(interpolating_wave(None), image_of_levels(levels_t(1), 2));
    let got = refusal(wave.run(&program, STEP_LIMIT));
    assert_eq!(got, launch::LOD_FROM_QUAD, "no derivatives given");
}

#[test]
fn a_sample_of_several_levels_needs_a_footprint_to_measure() {
    // Whatever the S#'s anisotropy.
    let mut plain = TITLE_S;
    plain[0] &= !(7 << 9);
    for s in [TITLE_S, plain] {
        for whole in in_both_sizes(spread_wave(levels_t(1), 2, s, 1.0)) {
            run(&mut whole.clone(), SAMPLE).unwrap();
            let with = |change: &dyn Fn(&mut Wave64)| {
                let mut wave = whole.clone();
                change(&mut wave);
                wave
            };
            let u_of_lane_1 = |u: f32| with(&|wave| wave.set_vgpr(0, 1, u.to_bits()));
            for (case, wave) in [
                ("helpers not held", with(&|wave| wave.launched = 1)),
                ("no pixel's wave", with(&|wave| wave.pixel_quads = false)),
                ("a neighbour's NaN", u_of_lane_1(f32::NAN)),
                ("an infinite one", u_of_lane_1(f32::INFINITY)),
                ("one too far", u_of_lane_1(1e20)),
            ] {
                refused(wave, SAMPLE, launch::LOD_FROM_QUAD, case);
            }
        }
        // The base level alone is not enough.
        let base = spread_wave(levels_t(1), 1, s, 1.0);
        refused(base, SAMPLE, NOT_GIVEN, "the base level alone");
    }
}

#[test]
fn what_else_moves_the_level_is_refused_for_several_levels_alone() {
    let with = |bits: u32| [TITLE_S[0], TITLE_S[1], TITLE_S[2] | bits, 0];
    // MIP_FILTER 3, then the least and the largest of LOD_BIAS_SEC.
    for bits in [3 << 26, 1 << 14, 1 << 19] {
        let case = format!("{bits:#x}");
        let one = first(spread_wave(plain_t(), 1, with(bits), 1.0));
        assert_eq!(one.to_bits(), one_to_one_want(0, 0), "{case}");
        let several = spread_wave(levels_t(1), 2, with(bits), 1.0);
        for line in [SAMPLE, SAMPLE_B, SAMPLE_L] {
            refused(several.clone(), line, SAMPLER_FORM, &case);
        }
        // Before the footprint is looked for.
        let mut alone = several;
        alone.pixel_quads = false;
        refused(alone, SAMPLE, SAMPLER_FORM, &case);
    }
    // A bilinear magnification and a point minification, whatever the
    // footprint.
    let mixed = [TITLE_S[0], TITLE_S[1], 1 << 20 | 2 << 26, 0];
    for last in [0, 1] {
        let wave = spread_wave(levels_t(last), last + 1, mixed, 1.0);
        for (line, why) in [
            (SAMPLE, launch::LOD_FROM_QUAD),
            (SAMPLE_B, launch::LOD_FROM_QUAD),
            // No footprint says which of the two a given level takes.
            (SAMPLE_L, SAMPLER_FORM),
        ] {
            refused(wave.clone(), line, why, "mixed filters");
        }
    }
}

#[test]
fn aniso_override_takes_one_tap_of_an_image_of_one_level_alone() {
    let mut s = TITLE_S;
    s[2] |= 1 << 29;
    // Lane 1 two texels away: a footprint of 2 by 1, and two taps.
    let stretched = |lane: usize| {
        let (u, v) = spread(1.0)(lane);
        (if lane == 1 { u + 0.25 } else { u }, v)
    };
    let of = |s, last| {
        let wave = pixel_wave(LANES, 1, s, stretched);
        first(given(wave, image_of_levels(levels_t(last), last + 1)))
    };
    assert_eq!(of(TITLE_S, 0), STRETCHED_ALONG_U);
    assert_eq!(of(s, 0).to_bits(), one_to_one_want(0, 0));
    assert_eq!(of(s, 1), STRETCHED_ALONG_U);
    // Nor is the footprint looked at.
    let mut alone = spread_wave(plain_t(), 1, s, 1.0);
    alone.pixel_quads = false;
    assert_eq!(first(alone).to_bits(), one_to_one_want(0, 0));
}
