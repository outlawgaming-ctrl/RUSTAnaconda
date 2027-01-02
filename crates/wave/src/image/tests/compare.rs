//! The level-zero sample of a depth compare (`image_sample_c_lz`).

use super::*;

/// The reference in v0, before the coordinates.
const COMPARE: Line = (
    "image_sample_c_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf0bc0108, 0x00820400],
);
const COMPARE_NSA: Line = (
    "image_sample_c_lz v4, [v2, v0, v1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf0bc010a, 0x00820402, 0x00000100],
);
const COMPARE_ARRAY: Line = (
    "image_sample_c_lz v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf0bc0128, 0x00820400],
);
const COMPARE_D16: Line = (
    "image_sample_c_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D d16",
    &[0xf0bc0108, 0x80820400],
);

/// `SQ_TEX_DEPTH_COMPARE_*`, in order.
const NEVER: u32 = 0;
const LESS: u32 = 1;
const EQUAL: u32 = 2;
const LESSEQUAL: u32 = 3;
const GREATER: u32 = 4;
const NOTEQUAL: u32 = 5;
const GREATEREQUAL: u32 = 6;
const ALWAYS: u32 = 7;

const SINGLE: u32 = 22;
const UNORM_16: u32 = 7;

/// A clamped S# of compare `func` (bits 14:12), of bilinear filters or point
/// ones.
fn comparing(func: u32, blends: bool) -> [u32; 4] {
    let filter = u32::from(blends);
    [0o22 | func << 12, 0, filter << 20 | filter << 22, 0]
}

/// The red channel of texel (`x`, `y`) of layer `layer` of the test image.
fn depth(x: u32, y: u32, layer: u32) -> f32 {
    (x + 4 * y + 8 * layer) as f32 / 64.0
}

/// A wave of [`SOME_LANES`] with an image of [`depth`]s in `format`, of two
/// layers if `layered`, every channel but red far from them, and `s`; lane
/// `l`'s VGPRs from v0 on hold `address(l)`.
fn shadow<const N: usize>(
    format: u32,
    layered: bool,
    s: [u32; 4],
    address: impl Fn(usize) -> [f32; N],
) -> Wave64 {
    let depths = 1 + u32::from(layered);
    let t = Texture {
        base: BASE,
        format,
        width: WIDTH,
        height: HEIGHT,
        depth: depths,
        base_layer: 0,
        dst_sel: [SEL_X, SEL_0, SEL_0, SEL_1],
        base_level: 0,
        last_level: 0,
        sw_mode: 0,
        kind: if layered { 13 } else { IMG_2D },
    };
    let places = (0..WIDTH * HEIGHT * depths).map(|n| [n % 4, n / 4 % 2, n / 8]);
    let held = |value: f32| match format {
        UNORM_16 => UNORM16.stored(value.to_bits()),
        _ => value.to_bits(),
    };
    let texels = places.map(|[x, y, z]| {
        let far = 9.0f32.to_bits();
        [held(depth(x, y, z)), far, far, far]
    });
    let image = Image {
        t: t.words(),
        width: WIDTH,
        height: HEIGHT,
        depth: depths,
        texels: texels.collect(),
    };
    let mut wave = given(wave(plain_t(), s, |_| (0.0, 0.0)), image);
    for lane in 0..LANES {
        for (reg, value) in (0..).zip(address(lane)) {
            wave.set_vgpr(reg, lane, value.to_bits());
        }
    }
    wave
}

/// The coordinates of the middle of texel (`x`, `y`), moved by `by` of one.
fn middle(x: u32, y: u32, by: f32) -> [f32; 2] {
    [(x, WIDTH), (y, HEIGHT)].map(|(at, size)| (at as f32 + 0.5 + by) / size as f32)
}

/// What `line` leaves in lane 0's v4, as a float.
fn sampled(mut wave: Wave64, line: Line) -> Result<f32, Refusal> {
    match run(&mut wave, line) {
        Ok(_) => Ok(f32::from_bits(wave.vgpr(4, 0))),
        Err(error) => Err(refusal(Err(error))),
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 131): a compare of
/// cubes is that of the array of their faces, whose places it names its own
/// way, and stops off them.
#[test]
fn a_cube_maps_compare_is_that_of_the_array_of_its_faces() {
    let image = super::shape::cubes();
    let t = Texture {
        format: SINGLE,
        ..Texture::of(image.t)
    };
    let left = |t: Texture, place: fn(usize) -> [f32; 3]| {
        let image = Image {
            t: t.words(),
            ..image.clone()
        };
        let s = comparing(LESS, true);
        let mut wave = given(wave(plain_t(), s, |_| (0.0, 0.0)), image);
        wave.exec = u64::MAX;
        for lane in 0..LANES {
            // Among the faces' own depths, 100 apart.
            let reference = (lane * 37 % 1200) as f32 - 0.5;
            let [x, y, third] = place(lane);
            for (reg, value) in (0..).zip([reference, x, y, third]) {
                wave.set_vgpr(reg, lane, value.to_bits());
            }
        }
        run(&mut wave, COMPARE_ARRAY)?;
        let left: Vec<u32> = (0..LANES).map(|lane| wave.vgpr(4, lane)).collect();
        Ok(left)
    };
    let of_cubes = left(t, |lane| {
        let [x, y] = [lane % 9, lane * 5 % 9].map(|at| 1.0 + at as f32 / 8.0);
        [x, y, (lane / 6 % 2 * 8 + lane % 6) as f32]
    });
    let of_faces = left(Texture { kind: 13, ..t }, |lane| {
        let [x, y] = [lane % 9, lane * 5 % 9].map(|at| at as f32 / 8.0);
        [x, y, (lane % 12) as f32]
    });
    let (of_cubes, of_faces) = (of_cubes.unwrap(), of_faces.unwrap());
    assert_eq!(of_cubes, of_faces);
    let [fails, passes] = [0.0f32, 1.0].map(f32::to_bits);
    assert!(of_cubes.contains(&fails) && of_cubes.contains(&passes));
    let off = left(t, |_| [1.5, 1.5, 6.0]);
    assert_eq!(refusal(off.map(|_| 0)), crate::image::CUBE_COORDINATE);
}

#[test]
fn a_compare_is_of_the_reference_with_the_texel_by_each_function() {
    let single = |func, reference: f32, texel: f32| {
        f32::from_bits(compared(func, SINGLE, reference.to_bits(), texel.to_bits()))
    };
    let nan = f32::NAN;
    // Below the least normal number, so 0.
    let denormal = f32::MIN_POSITIVE / 2.0;
    let funcs = [
        NEVER,
        LESS,
        EQUAL,
        LESSEQUAL,
        GREATER,
        NOTEQUAL,
        GREATEREQUAL,
        ALWAYS,
    ];
    let less = [LESS, LESSEQUAL, NOTEQUAL, ALWAYS];
    let equal = [EQUAL, LESSEQUAL, GREATEREQUAL, ALWAYS];
    let greater = [GREATER, NOTEQUAL, GREATEREQUAL, ALWAYS];
    for (reference, texel, passes) in [
        (0.25, 0.5, &less[..]),
        (-0.5, 0.25, &less),
        (-0.5, -0.25, &less),
        (f32::NEG_INFINITY, f32::MIN, &less),
        // No clamp to 0..=1 of a float format.
        (1.0, 2.0, &less),
        (0.5, 0.5, &equal),
        (0.0, -0.0, &equal),
        (denormal, 0.0, &equal),
        (-denormal, denormal, &equal),
        (0.0, denormal, &equal),
        (f32::INFINITY, f32::INFINITY, &equal),
        (0.5, 0.25, &greater),
        (f32::MIN_POSITIVE, 0.0, &greater),
        (2.0, 1.0, &greater),
        (nan, 0.5, &[NOTEQUAL, ALWAYS]),
        (0.5, nan, &[NOTEQUAL, ALWAYS]),
        (nan, nan, &[NOTEQUAL, ALWAYS]),
    ] {
        for func in funcs {
            let want = if passes.contains(&func) { 1.0 } else { 0.0 };
            let got = single(func, reference, texel);
            assert_eq!(got, want, "{reference:e} {func} {texel:e}");
        }
    }
}

#[test]
fn a_reference_is_rounded_to_the_steps_of_a_16_bit_depth() {
    const STEPS: f32 = 65535.0;
    for (reference, step, passes) in [
        // Within half a step, either way.
        (100.4, 100.0, EQUAL),
        (99.6, 100.0, EQUAL),
        (100.6, 100.0, GREATER),
        (99.4, 100.0, LESS),
        // Held to 0..=1.
        (-65535.0, 0.0, EQUAL),
        (3.0 * STEPS, STEPS, EQUAL),
        (f32::INFINITY, STEPS, EQUAL),
        // A NaN is stored as 0.
        (f32::NAN, 0.0, EQUAL),
        (f32::NAN, 1.0, LESS),
    ] {
        let [reference, texel] = [reference, step].map(|steps: f32| (steps / STEPS).to_bits());
        for func in [LESS, EQUAL, GREATER] {
            let want = f32::from(u8::from(func == passes));
            let got = f32::from_bits(compared(func, UNORM_16, reference, texel));
            assert_eq!(got, want, "step {step}: {func}");
        }
    }
}

#[test]
fn a_sample_compares_each_texel_before_it_blends_them() {
    // Texels (1, 0) and (2, 0) are 1/64 and 2/64, (1, 1) and (2, 1) 5/64 and
    // 6/64; a quarter of a texel past the middle of the first, each way.
    let [u, v] = middle(1, 0, 0.25);
    for format in [SINGLE, UNORM_16] {
        for (func, sixty_fourths, want) in [
            // How much of the four the reference is less than.
            (LESS, 0.5, 1.0),
            (LESS, 1.5, 0.25 * 0.75 + 0.25),
            (LESS, 3.0, 0.25),
            (LESS, 5.5, 0.25 * 0.25),
            (LESS, 7.0, 0.0),
            (GREATER, 1.5, 0.75 * 0.75),
            (EQUAL, 2.0, 0.25 * 0.75),
            (ALWAYS, 3.0, 1.0),
            (NEVER, 3.0, 0.0),
        ] {
            let reference = sixty_fourths / 64.0;
            let s = comparing(func, true);
            let run = shadow(format, false, s, |_| [reference, u, v]);
            assert_eq!(
                sampled(run.clone(), COMPARE),
                Ok(want),
                "{func} {sixty_fourths}"
            );
            // The reference stays the first in registers of their own.
            let nsa = shadow(format, false, s, |_| [u, v, reference]);
            assert_eq!(sampled(nsa, COMPARE_NSA), Ok(want));
            // A point filter takes the one texel the coordinates are in.
            let mut point = run;
            point.sgprs[S_SGPR + 2] = 0;
            let passes = f32::from(u8::from(
                compared(func, SINGLE, reference.to_bits(), depth(1, 0, 0).to_bits()) != 0,
            ));
            assert_eq!(sampled(point, COMPARE), Ok(passes));
        }
    }
}

#[test]
fn a_lane_compares_its_own_reference_and_an_array_its_own_layer() {
    // Lane 63's is above its texel of layer 0 and below that of layer 1.
    let references = |lane: usize| (lane as f32 / 8.0 + 0.5) / 64.0;
    let [u, v] = middle(3, 1, 0.0);
    let mut plane = shadow(SINGLE, false, comparing(LESS, true), |lane| {
        [references(lane), u, v]
    });
    run(&mut plane, COMPARE).unwrap();
    let mut layers = shadow(SINGLE, true, comparing(LESS, true), |lane| {
        [references(lane), u, v, (lane % 2) as f32]
    });
    run(&mut layers, COMPARE_ARRAY).unwrap();
    for lane in (0..LANES).filter(|lane| SOME_LANES >> lane & 1 == 1) {
        let passes = |layer| f32::from(u8::from(references(lane) < depth(3, 1, layer)));
        let left = |wave: &Wave64| f32::from_bits(wave.vgpr(4, lane));
        assert_eq!(left(&plane), passes(0), "lane {lane}");
        assert_eq!(left(&layers), passes(lane as u32 % 2), "lane {lane}");
    }
    assert_eq!(plane.vgpr(4, 1), UNTOUCHED, "a lane not active");
    assert_eq!(plane.vgpr(5, 0), UNTOUCHED, "one channel is written");
}

#[test]
fn each_compare_refusal_is_at_its_edge() {
    let [u, v] = middle(1, 0, 0.0);
    let wave = || shadow(SINGLE, false, comparing(LESS, true), |_| [0.5, u, v]);
    let through = |change: &dyn Fn(&mut Texture)| {
        let mut wave = wave();
        let mut t = Texture::of(wave.images[0].t);
        change(&mut t);
        let image = Image {
            t: t.words(),
            ..wave.images[0].clone()
        };
        wave = given(wave, image);
        sampled(wave, COMPARE)
    };
    for format in KNOWN_FORMATS {
        let want = match format {
            SINGLE | UNORM_16 => Ok(0.0),
            _ => Err(TEXTURE_FORM),
        };
        assert_eq!(through(&|t| t.format = format), want, "format {format}");
    }
    for sel in [SEL_0, SEL_1, SEL_X + 1] {
        assert_eq!(through(&|t| t.dst_sel[0] = sel), Err(TEXTURE_FORM));
    }
    assert_eq!(through(&|t| t.kind = 13), Err(TEXTURE_FORM));

    // The rest of the S# is looked at as a level-zero sample's is.
    let with = |(word, bits): (usize, u32)| {
        let mut wave = wave();
        wave.sgprs[S_SGPR + word] ^= bits;
        wave
    };
    for (case, bits) in [
        ("truncated", (0, 1 << 27)),
        ("a clamp not run", (0, 1)),
        ("one filter of each kind", (2, 1 << 20)),
        ("a min reduction", (0, 1 << 29)),
    ] {
        assert_eq!(sampled(with(bits), COMPARE), Err(SAMPLER_FORM), "{case}");
    }
    // A level moved is only of one of several.
    let moved = with((LOD_BIAS.0, 1));
    assert!(sampled(moved.clone(), COMPARE).is_ok());
    let mut several = Texture::of(moved.images[0].t);
    several.last_level = 2;
    let image = Image {
        t: several.words(),
        ..moved.images[0].clone()
    };
    assert_eq!(
        sampled(given(moved, image.clone()), COMPARE),
        Err(SAMPLER_FORM)
    );
    assert!(sampled(given(wave(), image), COMPARE).is_ok());

    // No other sample runs through a compare.
    for line in [SAMPLE, SAMPLE_B, SAMPLE_L] {
        let want = Err(SAMPLER_FORM);
        assert_eq!(sampled(wave(), line), want, "{}", line.0);
    }
    let mut nan = wave();
    nan.set_vgpr(1, 0, f32::NAN.to_bits());
    assert_eq!(sampled(nan, COMPARE), Err(float::NAN));
    // A reference may be one.
    let mut nan = wave();
    nan.set_vgpr(0, 0, f32::NAN.to_bits());
    assert_eq!(sampled(nan, COMPARE), Ok(0.0));
}

#[test]
fn a_blend_of_compares_of_16_bits_is_rounded_as_its_format_is() {
    // The reference is less than three of the four texels, whose weight is
    // 1 - (179 / 256)^2: 1046.7 of the 2048ths a half float holds there.
    let [u, v] = middle(1, 0, 0.3);
    for (format, want) in [(SINGLE, 0x3816), (UNORM_16, 0x3817)] {
        let mut wave = shadow(format, false, comparing(LESS, true), |_| [1.5 / 64.0, u, v]);
        run(&mut wave, COMPARE_D16).unwrap();
        let kept = UNTOUCHED & 0xffff_0000;
        assert_eq!(wave.vgpr(4, 0), want | kept, "{format}");
    }
}
