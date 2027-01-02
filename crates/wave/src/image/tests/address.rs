//! What step 110 added to an access's address (docs/shader-draw-form.md
//! §12.4): 16-bit coordinates, the level of an `image_load_mip`, the
//! footprints of a 1D and a 3D image; and the size an `image_get_resinfo`
//! reads from the T#.

use super::shape::{image_of, sides, value, wave_of, CLAMPED};
use super::*;

const LOADS: [(Shape, Line); 4] = [
    (
        Shape::Line,
        (
            "image_load v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm a16",
            &[0xf0001100, 0x40020400],
        ),
    ),
    (
        Shape::Plane,
        (
            "image_load v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16",
            &[0xf0001108, 0x40020400],
        ),
    ),
    (
        Shape::Volume,
        (
            "image_load v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm a16",
            &[0xf0001110, 0x40020400],
        ),
    ),
    (
        Shape::Layers,
        (
            "image_load v4, [v0, v3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm a16",
            &[0xf000112a, 0x40020400, 0x00000003],
        ),
    ),
];
const STORE: Line = (
    "image_store v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16",
    &[0xf0201108, 0x40020400],
);
const ZERO_ARRAY: Line = (
    "image_sample_lz v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY a16",
    &[0xf09c0128, 0x40820400],
);
const SAMPLE_2D: Line = (
    "image_sample v4, v0, s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D a16",
    &[0xf0800108, 0x40820400],
);
const SAMPLE_ARRAY: Line = (
    "image_sample v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY a16",
    &[0xf0800128, 0x40820400],
);
/// A load of a level, each with the register of that level.
const LEVELS: [(Shape, u8, Line); 4] = [
    (
        Shape::Line,
        1,
        (
            "image_load_mip v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm",
            &[0xf0041100, 0x00020400],
        ),
    ),
    (
        Shape::Plane,
        3,
        (
            "image_load_mip v4, [v0, v1, v3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf004110a, 0x00020400, 0x00000301],
        ),
    ),
    (
        Shape::Volume,
        3,
        (
            "image_load_mip v4, v[0:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm",
            &[0xf0041110, 0x00020400],
        ),
    ),
    (
        Shape::Layers,
        3,
        (
            "image_load_mip v4, v[0:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm",
            &[0xf0041128, 0x00020400],
        ),
    ),
];
const SAMPLE_1D: Line = (
    "image_sample v4, v0, s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
    &[0xf0800100, 0x00820400],
);
const SAMPLE_B_1D: Line = (
    "image_sample_b v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
    &[0xf0940100, 0x00820400],
);
const SAMPLE_3D: Line = (
    "image_sample v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
    &[0xf0800110, 0x00820400],
);
pub(super) const SIZE: Line = (
    "image_get_resinfo v[4:6], v0, s[8:15] dmask:0xb dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0381b08, 0x00020400],
);
/// The number of levels alone, over the level asked about.
const LEVEL_COUNT: Line = (
    "image_get_resinfo v4, v4, s[8:15] dmask:0x8 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0381808, 0x00020404],
);

/// Two halves, the first low.
fn pair(low: u32, high: u32) -> u32 {
    low | high << 16
}

/// The halves of 0.125, 0.375, 0.625, 0.875, 0.25 and 0.75, and the
/// numbers 1 and 2.
const EIGHTHS: [u32; 4] = [0x3000, 0x3600, 0x3900, 0x3b00];
const QUARTERS: [u32; 2] = [0x3400, 0x3a00];
const ONE_HALF: u32 = 0x3c00;
const TWO_HALF: u32 = 0x4000;

/// As a whole pixel's wave.
pub(super) fn quads(mut wave: Wave64) -> Wave64 {
    (wave.exec, wave.launched, wave.pixel_quads) = (u64::MAX, LANES, true);
    wave
}

#[test]
fn a_load_takes_two_16_bit_coordinates_a_register_the_first_in_its_low_half() {
    for (shape, line) in LOADS {
        // 0 to 4 along the first two axes and 0 to 2 along the third; what is
        // in the half no coordinate is in is not read.
        let at = |lane: usize| [lane % 5, lane / 5 % 5, lane % 3].map(|n| n as u32);
        let [second, unread] = match shape {
            Shape::Layers => [3, 1],
            _ => [1, 3],
        };
        let mut wave = wave_of(shape, CLAMPED, |lane| {
            let [x, y, z] = at(lane);
            let high = if shape == Shape::Line { 0xffff } else { y };
            let mut held = [pair(x, high), 0, 0, 0];
            held[second] = pair(z, 0xffff);
            held[unread] = u32::MAX;
            held
        });
        wave.exec = u64::MAX;
        run(&mut wave, line).unwrap();
        for lane in 0..LANES {
            let [x, y, z] = at(lane);
            let named = match shape {
                Shape::Line => [x, 0, 0],
                Shape::Plane => [x, y, 0],
                _ => [x, y, z],
            };
            let inside = named.iter().zip(sides(shape)).all(|(at, size)| *at < size);
            let want = if inside { value(0, named) } else { 0.0 };
            let got = f32::from_bits(wave.vgpr(4, lane));
            assert_eq!(got, want, "{} at {named:?}", line.0);
        }
    }
}

#[test]
fn a_store_takes_16_bit_coordinates_as_a_load_does() {
    let t = t_words(4, 4, [4, 5, 6, 7], (0, 0), 9);
    let mut wave = given(
        wave_of(Shape::Plane, CLAMPED, |lane| {
            [pair(lane as u32 % 4, lane as u32 / 32)]
        }),
        image(t, 4, 4),
    );
    wave.writable = true;
    for lane in 0..LANES {
        wave.set_vgpr(4, lane, 0);
    }
    wave.exec = 1 << 2 | 1 << 33;
    run(&mut wave, STORE).unwrap();
    let texels = &wave.images[0].texels;
    for (n, texel) in texels.iter().enumerate() {
        let stored = n == 2 || n == 4 + 1;
        assert_eq!(*texel == [0; CHANNELS], stored, "texel {n}");
    }
}

#[test]
fn a_samples_16_bit_coordinates_are_half_floats_its_layer_too() {
    // The middle of each texel, in layer 1 or 2.
    let mut wave = wave_of(Shape::Layers, CLAMPED, |lane| {
        let layer = [ONE_HALF, TWO_HALF][lane / 16 % 2];
        [
            pair(EIGHTHS[lane % 4], EIGHTHS[lane / 4 % 4]),
            pair(layer, 0x7e00),
        ]
    });
    wave.exec = u64::MAX;
    run(&mut wave, ZERO_ARRAY).unwrap();
    for lane in 0..LANES {
        let at = [lane % 4, lane / 4 % 4, 1 + lane / 16 % 2].map(|n| n as u32);
        assert_eq!(f32::from_bits(wave.vgpr(4, lane)), value(0, at), "{at:?}");
    }
    // A wrap of -0.375 and of -0.125: each keeps its sign.
    let wrapped = [CLAMPED[0] & !0o777, CLAMPED[1], CLAMPED[2], CLAMPED[3]];
    let mut negative = wave_of(Shape::Layers, wrapped, |_| [pair(0xb600, 0xb000), 0]);
    run(&mut negative, ZERO_ARRAY).unwrap();
    assert_eq!(f32::from_bits(negative.vgpr(4, 0)), value(0, [2, 3, 0]));
    let nan = wave_of(Shape::Layers, CLAMPED, |_| [pair(0, 0x7e00), 0]);
    refused(nan, ZERO_ARRAY, float::NAN, "a NaN v");
}

#[test]
fn half_floats_give_a_footprint_from_their_quad_and_none_by_their_interpolation() {
    // Lanes two texels apart each way: level 1, whose texels lie at a quarter
    // and three.
    let uv = |lane: usize| pair(QUARTERS[lane % 2], QUARTERS[lane / 2 % 2]);
    for (shape, line) in [(Shape::Plane, SAMPLE_2D), (Shape::Layers, SAMPLE_ARRAY)] {
        // A layer of each lane's own changes no footprint.
        let layer = |lane: usize| [0, ONE_HALF, TWO_HALF][lane % 3];
        let wave = quads(wave_of(shape, CLAMPED, |lane| [uv(lane), layer(lane)]));
        let mut whole = wave.clone();
        run(&mut whole, line).unwrap();
        for lane in 0..LANES {
            let z = if shape == Shape::Layers { lane % 3 } else { 0 };
            let at = [lane % 2, lane / 2 % 2, z].map(|n| n as u32);
            assert_eq!(f32::from_bits(whole.vgpr(4, lane)), value(1, at), "{at:?}");
        }
        refused(wave.alone(0), line, launch::LOD_FROM_QUAD, line.0);
    }

    // The register of u and v is the result of an interpolation, whose
    // gradient is of a whole float.
    let interpolated: [Line; 2] = [
        ("v_interp_p1_f32_e32 v2, v0, attr0.x", &[0xc8080000]),
        ("v_interp_p2_f32_e32 v2, v1, attr0.x", &[0xc8090001]),
    ];
    let sample: Line = (
        "image_sample v[4:7], v2, s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D a16",
        &[0xf0800f08, 0x40820402],
    );
    let lines = program(&[interpolated[0], interpolated[1], sample, ENDPGM]);
    let mut wave = interpolating_wave(Some(ONE_TEXEL));
    assert_eq!(refusal(wave.run(&lines, STEP_LIMIT)), launch::LOD_FROM_QUAD);
}

#[test]
fn a_load_of_a_level_names_a_texel_of_it_and_zero_past_its_edges_or_the_last_level() {
    for (shape, reg, line) in LEVELS {
        let at = |lane: usize| [lane % 4, lane / 4 % 4, lane / 16 % 2].map(|n| n as u32);
        for level in [0, 1, 2, 3, 16, u32::MAX] {
            let mut wave = wave_of(shape, CLAMPED, at);
            wave.exec = u64::MAX;
            for lane in 0..LANES {
                wave.set_vgpr(reg, lane, level);
            }
            run(&mut wave, line).unwrap();
            for lane in 0..LANES {
                let [x, y, z] = at(lane);
                let named = match shape {
                    Shape::Line => [x, 0, 0],
                    Shape::Plane => [x, y, 0],
                    _ => [x, y, z],
                };
                let halved = |axis: usize, size: u32| match (shape, axis) {
                    (Shape::Layers, 2) => size,
                    _ => (size >> level.min(1)).max(1),
                };
                let size = sides(shape);
                let inside = (0..3).all(|axis| named[axis] < halved(axis, size[axis]));
                let want = match level <= 1 && inside {
                    true => value(level, named),
                    false => 0.0,
                };
                let got = f32::from_bits(wave.vgpr(4, lane));
                assert_eq!(got, want, "{} at {named:?} of {level}", line.0);
            }
        }
        // Every level of the T# is needed, whichever is named.
        let mut wave = wave_of(shape, CLAMPED, |_| [0]);
        let base = wave.images[0].texels_of(1) as usize;
        wave.images[0].texels = wave.images[0].texels[..base].into();
        refused(wave, line, NOT_GIVEN, line.0);
    }
}

#[test]
fn a_level_is_counted_from_the_descriptors_base_level() {
    let (_, reg, line) = LEVELS[1];
    // The same levels as 2 and 3 of a larger image.
    let image = image_of(Shape::Plane);
    let t = Texture {
        width: 16,
        height: 16,
        base_level: 2,
        last_level: 3,
        ..Texture::of(image.t)
    };
    let image = Image {
        t: t.words(),
        ..image
    };
    for (level, want) in [
        (0, value(0, [1; 3]) - 100.0),
        (1, value(1, [1; 3]) - 100.0),
        (2, 0.0),
    ] {
        let mut wave = given(wave_of(Shape::Plane, CLAMPED, |_| [1, 1]), image.clone());
        for lane in 0..LANES {
            wave.set_vgpr(reg, lane, level);
        }
        run(&mut wave, line).unwrap();
        assert_eq!(f32::from_bits(wave.vgpr(4, 0)), want, "level {level}");
    }
}

#[test]
fn a_1d_and_a_3d_sample_take_their_level_from_each_of_their_axes() {
    // Two texels to the next pixel along one axis of the image, whichever way
    // on the screen: level 1.
    for (shape, line) in [(Shape::Line, SAMPLE_1D), (Shape::Volume, SAMPLE_3D)] {
        for axis in 0..shape.axes() {
            for screen in [1, 2] {
                let second = |lane: usize| lane / screen % 2;
                let mut wave = quads(wave_of(shape, CLAMPED, |lane| {
                    let mut at = [0.25f32; 3];
                    at[axis] = 0.25 + 0.5 * second(lane) as f32;
                    at.map(f32::to_bits)
                }));
                run(&mut wave, line).unwrap();
                for lane in 0..LANES {
                    let mut at = [0; 3];
                    at[axis] = second(lane) as u32;
                    let got = f32::from_bits(wave.vgpr(4, lane));
                    assert_eq!(got, value(1, at), "{}, axis {axis}", line.0);
                }
                refused(wave.alone(0), line, launch::LOD_FROM_QUAD, line.0);
            }
        }
    }
    // A bias comes first: of -1 it takes the base level back, blended half
    // with the next texel.
    let mut wave = quads(wave_of(Shape::Line, CLAMPED, |lane| {
        [-1.0, 0.25 + 0.5 * (lane % 2) as f32].map(f32::to_bits)
    }));
    run(&mut wave, SAMPLE_B_1D).unwrap();
    assert_eq!(f32::from_bits(wave.vgpr(4, 1)), 2.5);
}

#[test]
fn a_1d_and_a_3d_sample_alone_take_their_footprint_from_their_interpolation() {
    const P1_Z: Line = ("v_interp_p1_f32_e32 v4, v0, attr0.z", &[0xc810_0200]);
    const P2_Z: Line = ("v_interp_p2_f32_e32 v4, v1, attr0.z", &[0xc811_0201]);
    let chain = [P1_X, P2_X, P1_Y, P2_Y, P1_Z, P2_Z];
    let samples: [(Shape, Line); 2] = [
        (
            Shape::Line,
            (
                "image_sample v4, v2, s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
                &[0xf0800100, 0x00820402],
            ),
        ),
        (
            Shape::Volume,
            (
                "image_sample v4, v[2:4], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
                &[0xf0800110, 0x00820402],
            ),
        ),
    ];
    // Each coordinate is its P0 where I and J are 0. Its P10 and P20 and the
    // four derivatives, each of I or J, give it a gradient no other has.
    let edges = [[0.25f32, 0.5, 1.0], [0.25, 2.0, 4.0], [0.25, 8.0, 16.0]];
    let [di_dx, dj_dx, di_dy, dj_dy] = [1.0f32, 0.125, 0.25, 2.0];
    for (shape, line) in samples {
        let mut wave = wave_of(shape, CLAMPED, |_| [0, 0]);
        (wave.exec, wave.launched) = (1, 1);
        for (chan, held) in edges.iter().enumerate() {
            for (param, value) in [Param::P0, Param::P10, Param::P20].into_iter().zip(held) {
                wave.set_attribute_param(0, chan as u8, param, 0, value.to_bits());
            }
        }
        let given = [di_dx, dj_dx, di_dy, dj_dy].map(f32::to_bits);
        wave.give_barycentric_derivatives(0, [given; LANES]);
        let mut lines = chain.to_vec();
        lines.push(ENDPGM);
        let mut before = wave.clone();
        before.run(&program(&lines), STEP_LIMIT).unwrap();
        let (inst, _) = anaconda_rdna::decode(line.1, 0).unwrap();
        let access = ImageAccess::of(&inst, crate::base_name(inst.info.name)).unwrap();
        let want = [[di_dx, dj_dx], [di_dy, dj_dy]].map(|[di, dj]| {
            std::array::from_fn(|axis| match axis < shape.axes() {
                true => edges[axis][1] * di + edges[axis][2] * dj,
                false => 0.0,
            })
        });
        assert_eq!(
            before.analytic_footprint(&access, 0),
            Some(want),
            "{}",
            line.0
        );

        // Far past one texel: the last level, at its first one.
        *lines.last_mut().unwrap() = line;
        lines.push(ENDPGM);
        wave.run(&program(&lines), STEP_LIMIT).unwrap();
        assert_eq!(
            f32::from_bits(wave.vgpr(4, 0)),
            value(1, [0; 3]),
            "{}",
            line.0
        );
    }
}

#[test]
fn a_3d_footprint_is_as_long_as_its_three_axes_together() {
    // 2/3 of a texel along u and v and 1 1/3 along w, 1.633 in all: 0.7075 of
    // a level. Without w it is under a texel.
    let s = Sampler::of([0o222, 0xfff << 12, 1 << 20 | 1 << 22 | 2 << 26, 0]);
    let size = [4, 8, 16];
    let along = |texels: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|axis| texels[axis] / size[axis] as f32)
    };
    let third = 1.0 / 3.0;
    let longer = along([2.0 * third, 2.0 * third, 4.0 * third]);
    for by in [[longer, [0.0; 3]], [along([third; 3]), longer]] {
        let reads = Reads::chosen(&s, by, size, 2, 0).unwrap();
        assert_eq!((reads.levels, reads.taps), ([0, 1], 1));
        assert_eq!((reads.weight * 256.0).round(), (0.7075f32 * 256.0).round());
    }
}

#[test]
fn an_anisotropic_sample_of_a_1d_or_3d_image_by_its_footprint_is_refused() {
    let s = [CLAMPED[0] | 2 << 9, CLAMPED[1], 3 << 20 | 3 << 22, 0];
    for (shape, line, runs) in [
        (Shape::Line, SAMPLE_1D, false),
        (Shape::Volume, SAMPLE_3D, false),
        (Shape::Plane, SAMPLE, true),
    ] {
        let wave = quads(wave_of(shape, s, |_| [0; 3]));
        if runs {
            run(&mut wave.clone(), line).unwrap();
        } else {
            refused(wave, line, SAMPLER_FORM, line.0);
        }
    }
    // At a level that is given there is no footprint to take taps along.
    assert!(Sampler::of(s)
        .check(ImageOp::SampleZero, Shape::Volume)
        .is_ok());
}

#[test]
fn a_size_is_read_from_the_descriptor_alone_halved_each_level_and_0_past_the_last() {
    // 21 by 5 at level 0, of which levels 1 to 4 are viewed; of a format no
    // access runs.
    let t = t_words(21, 5, [4, 5, 6, 7], (1, 4), 9);
    let sizes = [[10, 2], [5, 1], [2, 1], [1, 1], [0, 0], [0, 0]];
    let levels = [0, 1, 2, 3, 4, u32::MAX];
    let mut wave = wave(t, s_words(TEX_WRAP), |_| (0.0, 0.0));
    wave.images.clear();
    for lane in 0..LANES {
        wave.set_vgpr(0, lane, levels[lane % levels.len()]);
    }
    run(&mut wave, SIZE).unwrap();
    for lane in 0..LANES {
        let want = match SOME_LANES >> lane & 1 {
            1 => [
                sizes[lane % sizes.len()][0],
                sizes[lane % sizes.len()][1],
                4,
            ],
            _ => [UNTOUCHED; 3],
        };
        let got = [4, 5, 6].map(|reg| wave.vgpr(reg, lane));
        assert_eq!(got, want, "lane {lane}");
    }
    assert_eq!(wave.vgpr(7, 0), UNTOUCHED);

    for lane in 0..LANES {
        wave.set_vgpr(4, lane, 9);
    }
    run(&mut wave, LEVEL_COUNT).unwrap();
    assert_eq!(wave.vgpr(4, 0), 4);

    // The last VGPR may hold the last channel. Three levels from the second.
    let end: Line = (
        "image_get_resinfo v[253:255], v0, s[8:15] dmask:0xb dim:SQ_RSRC_IMG_2D unorm",
        &[0xf0381b08, 0x0002fd00],
    );
    let t = t_words(21, 5, [4, 5, 6, 7], (2, 4), 9);
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
    run(&mut wave, end).unwrap();
    assert_eq!([253, 254, 255].map(|reg| wave.vgpr(reg, 0)), [5, 1, 3]);

    // Another type, and no level.
    for (case, words) in [
        ("an array", t_words(21, 5, [4; 4], (1, 4), 13)),
        ("nothing", [0; 8]),
        (
            "its last level before its first",
            t_words(21, 5, [4; 4], (2, 1), 9),
        ),
    ] {
        let mut wave = wave.clone();
        wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&words);
        refused(wave.clone(), SIZE, TEXTURE_FORM, case);
        // With no lane active it is not read.
        wave.exec = 0;
        run(&mut wave, SIZE).unwrap();
    }
}
