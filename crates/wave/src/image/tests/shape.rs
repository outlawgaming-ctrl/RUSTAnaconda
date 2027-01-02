//! Images of other shapes than 2D: 1D, 3D, 2D arrays and the faces of cubes.

use super::*;

const LOADS: [(Shape, Line); 5] = [
    (
        Shape::Line,
        (
            "image_load v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm",
            &[0xf0001100, 0x00020400],
        ),
    ),
    (
        Shape::Volume,
        (
            "image_load v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm",
            &[0xf0001110, 0x00020400],
        ),
    ),
    (Shape::Volume, LOAD_YXZ_NSA),
    (
        Shape::Layers,
        (
            "image_load v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm",
            &[0xf0001128, 0x00020400],
        ),
    ),
    (Shape::Layers, LOAD_ZXY_NSA),
];
const LOAD_YXZ_NSA: Line = (
    "image_load v4, [v1, v0, v2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm",
    &[0xf0001112, 0x00020401, 0x00000200],
);
const LOAD_ZXY_NSA: Line = (
    "image_load v4, [v2, v0, v1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm",
    &[0xf000112a, 0x00020402, 0x00000100],
);
const STORES: [(Shape, Line); 3] = [
    (
        Shape::Line,
        (
            "image_store v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm",
            &[0xf0201100, 0x00020400],
        ),
    ),
    (
        Shape::Volume,
        (
            "image_store v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm",
            &[0xf0201110, 0x00020400],
        ),
    ),
    (
        Shape::Layers,
        (
            "image_store v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm",
            &[0xf0201128, 0x00020400],
        ),
    ),
];
const ZERO_1D: Line = (
    "image_sample_lz v4, v0, s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
    &[0xf09c0100, 0x00820400],
);
const ZERO_3D: Line = (
    "image_sample_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
    &[0xf09c0110, 0x00820400],
);
const ZERO_ARRAY: Line = (
    "image_sample_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf09c0128, 0x00820400],
);
const ZERO_2D: Line = (
    "image_sample_lz v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf09c0108, 0x00820400],
);
/// A sample at a given level of each shape.
const LEVELS: [(Shape, Line); 3] = [
    (
        Shape::Line,
        (
            "image_sample_l v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
            &[0xf0900100, 0x00820400],
        ),
    ),
    (
        Shape::Volume,
        (
            "image_sample_l v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
            &[0xf0900110, 0x00820400],
        ),
    ),
    (
        Shape::Layers,
        (
            "image_sample_l v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
            &[0xf0900128, 0x00820400],
        ),
    ),
];
const SAMPLE_ARRAY: Line = (
    "image_sample v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf0800128, 0x00820400],
);
const SAMPLE_B_ARRAY: Line = (
    "image_sample_b v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf0940128, 0x00820400],
);

/// An S# of bilinear filters, clamped to the last texel along x, y and z,
/// with a nearest mip filter and no limit of level.
pub(super) const CLAMPED: [u32; 4] = [0o222, 0xfff << 12, 1 << 20 | 1 << 22 | 1 << 26, 0];

/// The sides of level 0 of the test image of each shape: 4 texels, with 4
/// along z, or 3 layers.
pub(super) fn sides(shape: Shape) -> [u32; 3] {
    match shape {
        Shape::Line => [4, 1, 1],
        Shape::Plane => [4, 4, 1],
        Shape::Volume => [4, 4, 4],
        Shape::Layers => [4, 4, 3],
    }
}

/// The value of the texel at (`x`, `y`, `z`) of level `level`.
pub(super) fn value(level: u32, [x, y, z]: [u32; 3]) -> f32 {
    (1000 * level + 100 * z + 10 * y + x) as f32
}

/// The test image of `shape`, of two levels, the layers 2 to 4 of an array.
pub(super) fn image_of(shape: Shape) -> Image {
    let [width, height, depth] = sides(shape);
    let layered = shape == Shape::Layers;
    let base_layer = if layered { 2 } else { 0 };
    let t = Texture {
        base: BASE,
        format: 56,
        width,
        height,
        depth: depth + base_layer,
        base_layer,
        dst_sel: [4, 5, 6, 7],
        base_level: 0,
        last_level: 1,
        sw_mode: 0,
        kind: match shape {
            Shape::Line => 8,
            Shape::Plane => 9,
            Shape::Volume => 10,
            Shape::Layers => 13,
        },
    };
    let halves = |level: u32| {
        let half = |size: u32| (size >> level).max(1);
        let depth = if layered { depth } else { half(depth) };
        [half(width), half(height), depth]
    };
    let texels = (0..2).flat_map(|level| {
        let [w, h, d] = halves(level);
        let places = (0..w * h * d).map(move |n| [n % w, n / w % h, n / w / h]);
        places.map(move |place| [value(level, place).to_bits(); CHANNELS])
    });
    Image {
        t: t.words(),
        width,
        height,
        depth,
        texels: texels.collect(),
    }
}

/// A wave of [`SOME_LANES`] with the test image of `shape` and `s`, lane
/// `l`'s VGPRs from v0 on holding `address(l)`.
pub(super) fn wave_of<const N: usize>(
    shape: Shape,
    s: [u32; 4],
    address: impl Fn(usize) -> [u32; N],
) -> Wave64 {
    let mut wave = given(wave(plain_t(), s, |_| (0.0, 0.0)), image_of(shape));
    wave.writable = true;
    for lane in 0..LANES {
        for (reg, held) in (0..).zip(address(lane)) {
            wave.set_vgpr(reg, lane, held);
        }
    }
    wave
}

/// What `line` leaves in v4 of lane `lane`, as a float.
fn left(wave: &Wave64, lane: usize) -> f32 {
    f32::from_bits(wave.vgpr(4, lane))
}

/// The one value `line` gives every lane of `wave` at `address`.
fn sampled<const N: usize>(
    shape: Shape,
    s: [u32; 4],
    line: Line,
    address: [f32; N],
) -> Result<f32, Refusal> {
    let mut wave = wave_of(shape, s, |_| address.map(f32::to_bits));
    match run(&mut wave, line) {
        Ok(_) => Ok(left(&wave, 0)),
        Err(error) => Err(refusal(Err(error))),
    }
}

#[test]
fn a_load_names_a_texel_along_each_axis_of_the_shape_and_zero_past_any_edge() {
    for (shape, line) in LOADS {
        // Each of 0 to 4 along each of three axes, a lane each: 4 is past
        // every edge, and so is 3 in an array's layers.
        for block in 0..2 {
            let place = |lane: usize| {
                let n = (block * LANES + lane) as u32;
                [n % 5, n / 5 % 5, n / 25 % 5]
            };
            let named = move |lane: usize| {
                let [a, b, c] = place(lane);
                match line {
                    LOAD_YXZ_NSA => [b, a, c],
                    LOAD_ZXY_NSA => [c, a, b],
                    _ if shape == Shape::Line => [a, 0, 0],
                    _ => [a, b, c],
                }
            };
            let mut wave = wave_of(shape, CLAMPED, place);
            wave.exec = u64::MAX;
            run(&mut wave, line).unwrap();
            for lane in 0..LANES {
                let at = named(lane);
                let inside = at.iter().zip(sides(shape)).all(|(at, size)| *at < size);
                let want = if inside { value(0, at) } else { 0.0 };
                assert_eq!(left(&wave, lane), want, "{} at {at:?}", line.0);
            }
        }
    }
}

#[test]
fn a_store_writes_the_texel_its_shape_names_and_none_past_any_edge() {
    for (shape, line) in STORES {
        // Past each edge alone too; the layers of an array end before 3.
        let place = |lane: usize| [0, 2, 4].map(|shift| [0, 2, 3, 4][lane >> shift & 3]);
        let mut wave = wave_of(shape, CLAMPED, place);
        // One level, as a store takes.
        let mut image = image_of(shape);
        let texture = Texture {
            last_level: 0,
            ..Texture::of(image.t)
        };
        image.t = texture.words();
        let [width, height, depth] = sides(shape);
        image.texels = image.texels[..(width * height * depth) as usize].into();
        let mut want = image.texels.to_vec();
        wave = given(wave, image);
        wave.exec = u64::MAX;
        for lane in 0..LANES {
            wave.set_vgpr(4, lane, f32::to_bits(lane as f32 / 255.0));
            let mut at = place(lane);
            if shape == Shape::Line {
                at = [at[0], 0, 0];
            }
            if at.iter().zip(sides(shape)).all(|(at, size)| *at < size) {
                let n = (at[2] * height + at[1]) * width + at[0];
                want[n as usize] = [f32::to_bits(lane as f32 / 255.0), 0, 0, 0];
            }
        }
        run(&mut wave, line).unwrap();
        assert_eq!(wave.images[0].texels.to_vec(), want, "{}", line.0);
        // Lanes meet at a texel of a 1D image alone: y and z tell the others
        // apart.
        assert_eq!(wave.lane_order_chosen, u64::from(shape == Shape::Line));
    }
}

#[test]
fn a_1d_sample_blends_along_x_alone() {
    let at = |u| sampled(Shape::Line, CLAMPED, ZERO_1D, [u]);
    // A quarter of the way from texel 1 to 2.
    assert_eq!(at((1.5 + 0.25) / 4.0), Ok(1.25));
    assert_eq!(at(0.0), Ok(0.0));
    assert_eq!(at(1.0), Ok(3.0));

    // Of an infinite texel a blend of two rows of it would be a NaN.
    let u = ((1.5 + 0.25) / 4.0f32).to_bits();
    let mut wave = wave_of(Shape::Line, CLAMPED, |_| [u]);
    let mut texels = wave.images[0].texels.to_vec();
    texels[2] = [f32::INFINITY.to_bits(); CHANNELS];
    wave.images[0].texels = texels.into();
    run(&mut wave, ZERO_1D).unwrap();
    assert_eq!(left(&wave, 0), f32::INFINITY);
}

#[test]
fn a_3d_sample_blends_along_x_then_y_then_z() {
    const PAST: f32 = 77.0 / 256.0;
    // Some way past the middle of each texel with a next one along every
    // axis, a lane each: of numbers a blend in another order, or from the
    // other end, rounds another way.
    let first = |lane: usize| [lane % 3, lane / 3 % 3, lane / 9 % 3];
    let at = |texel: usize| (texel as f32 + 0.5 + PAST) / 4.0;
    let mut wave = wave_of(Shape::Volume, CLAMPED, |lane| {
        first(lane).map(|texel| at(texel).to_bits())
    });
    wave.exec = u64::MAX;
    let number = |n: usize| 1.0 / (n * 37 % 64 + 1) as f32;
    let texels = (0..wave.images[0].texels.len()).map(|n| [number(n).to_bits(); CHANNELS]);
    wave.images[0].texels = texels.collect();
    run(&mut wave, ZERO_3D).unwrap();
    let blend = |a: f32, b: f32| a + (b - a) * PAST;
    for lane in 0..LANES {
        let [x, y, z] = first(lane);
        let row = |y: usize, z: usize| {
            let first = (z * 4 + y) * 4 + x;
            blend(number(first), number(first + 1))
        };
        let slice = |z| blend(row(y, z), row(y + 1, z));
        assert_eq!(left(&wave, lane), blend(slice(z), slice(z + 1)), "{lane}");
    }
}

#[test]
fn z_is_addressed_and_filtered_as_its_own_fields_say() {
    let middle = 0.5 / 4.0;
    let at = |s, w| sampled(Shape::Volume, s, ZERO_3D, [middle, middle, w]);
    let wrapped_in_z = [CLAMPED[0] & 0o77, CLAMPED[1], CLAMPED[2], 0];
    assert_eq!(at(CLAMPED, -0.1), Ok(0.0));
    // A tenth of a texel before the first slice's middle: 0.9 of the way from
    // slice 3 to 0, in 256ths.
    let between = 300.0 + (0.0 - 300.0) * (230.0 / 256.0);
    assert_eq!(at(wrapped_in_z, 0.4 / 4.0), Ok(between));
    assert_eq!(at(CLAMPED, 1.5), Ok(300.0));

    let points = [CLAMPED[0], CLAMPED[1], 1 << 26, 0];
    assert_eq!(at(points, 2.9 / 4.0), Ok(200.0));
    let points_wrapped_in_z = [wrapped_in_z[0], points[1], points[2], 0];
    assert_eq!(at(points_wrapped_in_z, 5.1 / 4.0), Ok(100.0));
    let z = |filter: u32, s: [u32; 4]| [s[0], s[1], s[2] | filter << 24, 0];
    for (s, filter, want) in [
        (points, 1, Ok(200.0)),
        (points, 2, Err(SAMPLER_FORM)),
        (points, 3, Err(SAMPLER_FORM)),
        (CLAMPED, 1, Err(SAMPLER_FORM)),
        (CLAMPED, 2, Ok(240.0)),
        (CLAMPED, 3, Err(SAMPLER_FORM)),
    ] {
        let got = at(z(filter, s), 2.9 / 4.0);
        // 0.4 of a texel in 256ths.
        let want = want.map(|want: f32| {
            if want == 240.0 {
                200.0 + 100.0 * (102.0 / 256.0)
            } else {
                want
            }
        });
        assert_eq!(got, want, "z filter {filter}");
        // No other shape has a z to filter.
        assert!(sampled(Shape::Layers, z(filter, s), ZERO_ARRAY, [middle; 3]).is_ok());
    }
    // Mirrored along z, then along y.
    let mirrored = |shift: u32| {
        [
            CLAMPED[0] & !(7 << shift) | 1 << shift,
            CLAMPED[1],
            CLAMPED[2],
            0,
        ]
    };
    assert_eq!(at(mirrored(6), middle), Err(SAMPLER_FORM));
    assert!(sampled(Shape::Layers, mirrored(6), ZERO_ARRAY, [middle; 3]).is_ok());
    for (shape, line) in [(Shape::Line, ZERO_1D), (Shape::Layers, ZERO_ARRAY)] {
        assert_eq!(
            sampled(shape, mirrored(3), line, [middle; 3]),
            Err(SAMPLER_FORM)
        );
    }
}

#[test]
fn an_arrays_layer_is_the_nearest_a_tie_to_the_even_one_and_inside_it() {
    let middle = 0.5 / 4.0;
    for (w, layer) in [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.75, 1.0),
        (1.5, 2.0),
        (2.49, 2.0),
        (-0.75, 0.0),
        (-7.0, 0.0),
        (3.0, 2.0),
        (1.0e10, 2.0),
        (f32::INFINITY, 2.0),
        (f32::NEG_INFINITY, 0.0),
    ] {
        let got = sampled(Shape::Layers, CLAMPED, ZERO_ARRAY, [middle, middle, w]);
        assert_eq!(got, Ok(100.0 * layer), "{w}");
    }
    let nan = sampled(
        Shape::Layers,
        CLAMPED,
        ZERO_ARRAY,
        [middle, middle, f32::NAN],
    );
    assert_eq!(nan, Err(float::NAN));
}

#[test]
fn a_given_level_comes_after_the_coordinates_and_halves_a_3d_images_depth_alone() {
    // The last texel of level 1 along each axis.
    let last = 0.99;
    for (shape, line) in LEVELS {
        let got = match shape {
            Shape::Line => sampled(shape, CLAMPED, line, [last, 1.0]),
            Shape::Volume => sampled(shape, CLAMPED, line, [last, last, last, 1.0]),
            _ => sampled(shape, CLAMPED, line, [last, last, 2.0, 1.0]),
        };
        let want = match shape {
            Shape::Line => [1, 0, 0],
            Shape::Volume => [1, 1, 1],
            _ => [1, 1, 2],
        };
        assert_eq!(got, Ok(value(1, want)), "{}", line.0);
    }
}

#[test]
fn an_arrays_sample_takes_its_footprint_from_u_and_v_and_a_bias_first() {
    // Each quad's lanes two texels apart, which is level 1, in layer
    // `lane % 3` of their own.
    let along = |lane: usize| {
        let (x, y) = ((lane % 2) as f32, (lane / 2 % 2) as f32);
        [0.25 + 0.5 * x, 0.25 + 0.5 * y, (lane % 3) as f32]
    };
    let quads = |mut wave: Wave64| {
        (wave.exec, wave.launched, wave.pixel_quads) = (u64::MAX, LANES, true);
        wave
    };
    let mut wave = quads(wave_of(Shape::Layers, CLAMPED, |lane| {
        along(lane).map(f32::to_bits)
    }));
    run(&mut wave, SAMPLE_ARRAY).unwrap();
    let at = |lane: usize| [lane as u32 % 2, lane as u32 / 2 % 2, lane as u32 % 3];
    for lane in 0..LANES {
        assert_eq!(left(&wave, lane), value(1, at(lane)), "lane {lane}");
    }

    // A bias of -1 takes the base level back: its texels 0 and 2, blended
    // half with the next, in each of u and v.
    let mut wave = quads(wave_of(Shape::Layers, CLAMPED, |lane| {
        let [u, v, layer] = along(lane);
        [-1.0, u, v, layer].map(f32::to_bits)
    }));
    run(&mut wave, SAMPLE_B_ARRAY).unwrap();
    for lane in 0..LANES {
        let [x, y, z] = at(lane).map(|n| n as f32);
        let want = 100.0 * z + 10.0 * (0.5 + 2.0 * y) + 0.5 + 2.0 * x;
        assert_eq!(left(&wave, lane), want, "lane {lane}");
    }
}

#[test]
fn an_image_is_read_only_as_the_shape_its_descriptor_has() {
    let shapes = [
        (Shape::Line, ZERO_1D),
        (Shape::Plane, ZERO_2D),
        (Shape::Volume, ZERO_3D),
        (Shape::Layers, ZERO_ARRAY),
    ];
    for (held, _) in shapes {
        for (named, line) in shapes {
            let got = sampled(held, CLAMPED, line, [0.1; 3]);
            let want = (held != named).then_some(TEXTURE_FORM);
            assert_eq!(got.err(), want, "{held:?} as {named:?}");
        }
    }
    // A cube map's is an array's alone.
    for (_, line) in shapes.into_iter().filter(|(of, _)| *of != Shape::Layers) {
        refused(
            of_cubes(CLAMPED, |_| [1.5, 1.5, 0.0]),
            line,
            TEXTURE_FORM,
            line.0,
        );
    }
}

/// Two cubes of [`image_of`]'s faces, the layers 2 to 13 of an array.
pub(super) fn cubes() -> Image {
    let array = image_of(Shape::Layers);
    let t = Texture {
        depth: 2 + 12,
        kind: 11,
        ..Texture::of(array.t)
    };
    let texels = [4, 2].into_iter().zip(0..).flat_map(|(side, level)| {
        let places =
            (0..side * side * 12).map(move |n| [n % side, n / side % side, n / side / side]);
        places.map(move |place| [value(level, place).to_bits(); CHANNELS])
    });
    Image {
        t: t.words(),
        depth: 12,
        texels: texels.collect(),
        ..array
    }
}

/// A wave of [`cubes`] and `s`, lane `l`'s VGPRs from v0 on holding
/// `address(l)`.
fn of_cubes<const N: usize>(s: [u32; 4], address: impl Fn(usize) -> [f32; N]) -> Wave64 {
    let address = |lane| address(lane).map(f32::to_bits);
    given(wave_of(Shape::Layers, s, address), cubes())
}

#[test]
fn a_cube_maps_sample_is_that_of_the_array_of_its_faces_held_to_each() {
    let gather: Line = (
        "image_gather4_lz v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
        &[0xf11c0128, 0x00820400],
    );
    // Each face of each cube at its first and last place and some between.
    let on_face = |lane: usize| {
        let (cube, face) = (lane / 6 % 2, lane % 6);
        let across = [0, 1, 7, 32, 40, 63, 64].map(|at| at as f32 / 64.0);
        let [x, y] = [across[lane % 7], across[lane / 7 % 7]];
        ([x, y], cube, face)
    };
    // A wrapped S# wraps no sample round a face, and one of point filters.
    let mut wrapped = CLAMPED;
    wrapped[0] = 0;
    let mut points = wrapped;
    points[2] = 1 << 26;
    for s in [CLAMPED, wrapped, points] {
        for (line, of, level) in [(ZERO_ARRAY, 1, 0), (LEVELS[2].1, 1, 1), (gather, 4, 0)] {
            let mut cube = of_cubes(s, |lane| {
                let ([x, y], cube, face) = on_face(lane);
                // The third is rounded, and the level is of `LEVELS` alone.
                let aside = [0.0, 0.25, -0.25][lane % 3];
                [x + 1.0, y + 1.0, (8 * cube + face) as f32 + aside, 1.0]
            });
            let clamped = [CLAMPED[0], s[1], s[2], s[3]];
            let mut array = of_cubes(clamped, |lane| {
                let ([x, y], cube, face) = on_face(lane);
                [x, y, (6 * cube + face) as f32, 1.0]
            });
            let t = Texture {
                kind: 13,
                ..Texture::of(cubes().t)
            };
            array.images[0].t = t.words();
            array.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t.words());
            for wave in [&mut cube, &mut array] {
                wave.exec = u64::MAX;
                run(wave, line).unwrap();
            }
            let of = (4..4 + of).flat_map(|reg| (0..LANES).map(move |lane| (reg, lane)));
            for (reg, lane) in of {
                let [got, want] = [&cube, &array].map(|wave| f32::from_bits(wave.vgpr(reg, lane)));
                assert_eq!(got, want, "{}, v{reg}, lane {lane}, {s:x?}", line.0);
                let (_, cube, face) = on_face(lane);
                let layer = (want - value(level, [0; 3])) as usize / 100;
                assert_eq!(layer, 6 * cube + face, "{}, lane {lane}", line.0);
            }
        }
    }
}

#[test]
fn a_cube_maps_sample_off_its_faces_stops_by_name_and_a_load_names_a_face_by_six_a_cube() {
    let past = f32::from_bits(0x4000_0001);
    let before = f32::from_bits(0x3f7f_ffff);
    let middle = 1.625;
    for (place, face) in [
        ([1.0, 1.0, 0.0], Some([0.0, 0.0, 0.0])),
        ([2.0, 2.0, 13.0], Some([3.0, 3.0, 11.0])),
        ([middle, middle, -0.5], Some([2.0, 2.0, 0.0])),
        ([middle, middle, 5.5], None),
        ([middle, middle, 6.0], None),
        ([middle, middle, 7.5], Some([2.0, 2.0, 6.0])),
        ([middle, middle, 15.0], None),
        // One cube past the last, and one before the first.
        ([middle, middle, 16.0], None),
        ([middle, middle, -0.75], None),
        ([middle, middle, f32::INFINITY], None),
        ([middle, middle, f32::NAN], None),
        ([before, middle, 0.0], None),
        ([middle, before, 0.0], None),
        ([past, middle, 0.0], None),
        ([middle, past, 0.0], None),
        ([f32::NAN, middle, 0.0], None),
        ([middle, f32::NAN, 0.0], None),
        ([-middle, middle, 0.0], None),
    ] {
        let mut wave = of_cubes(CLAMPED, |_| place);
        let Some([x, y, layer]) = face else {
            refused(wave, ZERO_ARRAY, CUBE_COORDINATE, &format!("{place:?}"));
            continue;
        };
        run(&mut wave, ZERO_ARRAY).unwrap();
        assert_eq!(left(&wave, 0), 100.0 * layer + 10.0 * y + x, "{place:?}");
    }
    let (_, load) = LOADS[3];
    for (layer, want) in [(0, 21.0), (5, 521.0), (6, 621.0), (11, 1121.0), (12, 0.0)] {
        let mut wave = of_cubes(CLAMPED, |_| [1, 2, layer].map(f32::from_bits));
        run(&mut wave, load).unwrap();
        assert_eq!(left(&wave, 0), want, "layer {layer}");
    }
    // Neither a footprint nor a store.
    let (_, store) = STORES[2];
    for line in [SAMPLE_ARRAY, SAMPLE_B_ARRAY, store] {
        let wave = of_cubes(CLAMPED, |_| [1.5, 1.5, 0.0, 0.0]);
        refused(wave, line, TEXTURE_FORM, line.0);
    }
}

#[test]
fn an_image_of_another_depth_than_its_descriptors_is_not_given() {
    for (shape, line) in [(Shape::Volume, ZERO_3D), (Shape::Layers, ZERO_ARRAY)] {
        let mut wave = wave_of(shape, CLAMPED, |_| [0; 3]);
        // With the texels of its own depth, so only the depth is wrong.
        let image = &mut wave.images[0];
        image.depth -= 1;
        image.texels = image.texels[..image.texels_of(1) as usize].into();
        refused(wave, line, NOT_GIVEN, line.0);
    }
    // No layer: the first comes after the last.
    let mut image = image_of(Shape::Layers);
    image.t[4] = 1 | 2 << 16;
    let wave = given(wave_of(Shape::Layers, CLAMPED, |_| [0; 3]), image);
    refused(wave, ZERO_ARRAY, TEXTURE_FORM, "no layer");
    // The bits of a 2D image's dword 4 are its pitch, and no depth.
    let mut wave = wave_of(Shape::Plane, CLAMPED, |_| [0; 2]);
    wave.images[0].t[4] = 0x1f;
    wave.sgprs[T_SGPR + 4] = 0x1f;
    run(&mut wave, ZERO_2D).unwrap();
}

#[test]
fn a_base_level_past_the_first_halves_a_3d_images_depth_and_no_arrays_layers() {
    let of = |shape: Shape| Texture {
        height: 6,
        depth: 7,
        base_layer: 2,
        base_level: 1,
        kind: shape.kind(),
        ..Texture::of(image_of(shape).t)
    };
    for (shape, size) in [
        (Shape::Line, [2, 1, 1]),
        (Shape::Plane, [2, 3, 1]),
        (Shape::Volume, [2, 3, 3]),
        (Shape::Layers, [2, 3, 5]),
    ] {
        assert_eq!(of(shape).level_size(), size, "{shape:?}");
    }
}
