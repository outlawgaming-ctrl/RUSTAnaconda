//! The image accesses of other addresses (docs/shader-draw-form.md §12.4
//! steps 110 and 120): of 16-bit coordinates, of a given level, of a footprint
//! along one or three coordinates, of texels moved by an offset, and of an
//! image's size; and those of 16-bit results. They run as [`super::SHAPED`]'s
//! do.

use super::*;
use anaconda_wave::image::{SINGLE_FORMATS, TEXTURE_FORM};

/// The accesses, each of the coordinates in v0, v1 and v2 that its shape has
/// and the level, bias or offset in v3. Of 16-bit ones the first two are in v0
/// and the third in v3's low half.
pub(super) const ADDRESSED: [(Shape, Access); 33] = [
    (
        Shape::Plane,
        Access {
            name: "image_load v[4:7], v0 dmask:0xf unorm a16",
            words: &[0xf000_1f08, 0x4002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_load v[4:7], [v0, v3] dmask:0xf 3D unorm a16",
            words: &[0xf000_1f12, 0x4002_0400, 0x0000_0003],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_store v[4:7], v0 dmask:0xf unorm a16",
            words: &[0xf020_1f08, 0x4002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample v[4:7], v0 dmask:0xf a16",
            words: &[0xf080_0f08, 0x4082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample v[4:5], [v0, v3] dmask:0x6 2D_ARRAY a16",
            words: &[0xf080_062a, 0x4082_0400, 0x0000_0003],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample_lz v[4:7], v0 dmask:0xf a16",
            words: &[0xf09c_0f08, 0x4082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample_lz v[4:5], [v0, v3] dmask:0x6 2D_ARRAY a16",
            words: &[0xf09c_062a, 0x4082_0400, 0x0000_0003],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_gather4_lz v[4:7], v0 dmask:0x1 a16",
            words: &[0xf11c_0108, 0x4082_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_load_mip v[4:7], [v0, v3] dmask:0xf 1D unorm",
            words: &[0xf004_1f02, 0x0002_0400, 0x0000_0003],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_load_mip v[4:7], [v0, v1, v3] dmask:0xf unorm",
            words: &[0xf004_1f0a, 0x0002_0400, 0x0000_0301],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_load_mip v[4:7], v[0:3] dmask:0xf 3D unorm",
            words: &[0xf004_1f10, 0x0002_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_load_mip v[4:5], v[0:3] dmask:0x9 2D_ARRAY unorm",
            words: &[0xf004_1928, 0x0002_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_sample v[4:7], v0 dmask:0xf 1D",
            words: &[0xf080_0f00, 0x0082_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_sample_b v[4:5], [v3, v0] dmask:0x6 1D",
            words: &[0xf094_0602, 0x0082_0403, 0x0000_0000],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_sample v[4:7], v[0:2] dmask:0xf 3D",
            words: &[0xf080_0f10, 0x0082_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_sample_b v[4:5], [v3, v0, v1, v2] dmask:0x6 3D",
            words: &[0xf094_0612, 0x0082_0403, 0x0002_0100],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_gather4_lz_o v[4:7], [v3, v0, v1] dmask:0x1",
            words: &[0xf15c_010a, 0x0082_0403, 0x0000_0100],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_gather4_lz_o v[4:7], [v3, v0] dmask:0x4 a16",
            words: &[0xf15c_040a, 0x4082_0403, 0x0000_0000],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_gather4_lz_o v[4:7], [v3, v0, v1, v2] dmask:0x2 2D_ARRAY",
            words: &[0xf15c_022a, 0x0082_0403, 0x0002_0100],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_gather4_lz v[4:7], v[0:2] dmask:0x2 2D_ARRAY",
            words: &[0xf11c_0228, 0x0082_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_gather4_lz v[4:5], v[0:1] dmask:0x1 d16",
            words: &[0xf11c_0108, 0x8082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_gather4_lz v[4:5], v[0:2] dmask:0x2 2D_ARRAY d16",
            words: &[0xf11c_0228, 0x8082_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_gather4_lz_o v[4:5], [v3, v0, v1] dmask:0x1 d16",
            words: &[0xf15c_010a, 0x8082_0403, 0x0000_0100],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_gather4_lz_o v[4:5], [v3, v0, v1, v2] dmask:0x2 2D_ARRAY d16",
            words: &[0xf15c_022a, 0x8082_0403, 0x0002_0100],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_load v[4:5], v[0:1] dmask:0xf unorm d16",
            words: &[0xf000_1f08, 0x8002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_load v[4:5], v[0:1] dmask:0xd unorm d16",
            words: &[0xf000_1d08, 0x8002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample_lz v4, v[0:1] dmask:0x1 d16",
            words: &[0xf09c_0108, 0x8082_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample_l v[4:5], [v0, v1, v3] dmask:0xf d16",
            words: &[0xf090_0f0a, 0x8082_0400, 0x0000_0301],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample v[4:5], v[0:1] dmask:0xf d16",
            words: &[0xf080_0f08, 0x8082_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample_b v[4:5], [v3, v0, v1] dmask:0xf d16",
            words: &[0xf094_0f0a, 0x8082_0403, 0x0000_0100],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_load_mip v[4:5], [v0, v1, v3] dmask:0xf unorm d16",
            words: &[0xf004_1f0a, 0x8002_0400, 0x0000_0301],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_load v[4:5], v[0:2] dmask:0xf 2D_ARRAY unorm d16",
            words: &[0xf000_1f28, 0x8002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_sample_lz v[4:5], v[0:2] dmask:0xf 3D d16",
            words: &[0xf09c_0f10, 0x8082_0400],
        },
    ),
];

/// The size of the 2D image whose T# is in s[8:15], of the level in v3.
pub(super) const SIZES: [Access; 3] = [
    Access {
        name: "image_get_resinfo v[4:6], v3 dmask:0xb unorm",
        words: &[0xf038_1b08, 0x0002_0403],
    },
    Access {
        name: "image_get_resinfo v[4:5], v3 dmask:0x3 unorm",
        words: &[0xf038_1308, 0x0002_0403],
    },
    Access {
        name: "image_get_resinfo v4, v3 dmask:0x8 unorm",
        words: &[0xf038_1808, 0x0002_0403],
    },
];

/// The S#s the samples run through, by name; the last, anisotropic, no image
/// of one or three coordinates is sampled by the footprint of.
pub(super) const THROUGH: [(&str, [u32; 4]); 4] = [
    ("wrapped across", SAMPLERS[0].1),
    ("levels blended", blended(BILINEAR, 0)),
    ("point, its levels too", {
        let [clamps, limits, filters, last] = along_z([XY_FILTER_POINT; 2], Z_FILTER_POINT);
        let filters = filters | MIP_FILTER_POINT << 26;
        [clamps, limits | 0xfff << 12, filters, last]
    }),
    (
        ANISOTROPIC,
        blended([XY_FILTER_ANISO_BILINEAR; 2], ANISO_16),
    ),
];
const ANISOTROPIC: &str = "anisotropic";

/// A clamped S# that blends along each axis and between levels, of filters
/// `filters` and the bits `more` of its first dword.
const fn blended(filters: [u32; 2], more: u32) -> [u32; 4] {
    let [clamps, limits, filters, last] = along_z(filters, Z_FILTER_LINEAR);
    let filters = filters | MIP_FILTER_LINEAR << 26;
    [clamps | more, limits | 0xfff << 12, filters, last]
}

/// The half float nearest `value`, which is no more than the largest one, or
/// the infinity or a NaN.
fn half(value: f32) -> u32 {
    let bits = value.to_bits();
    let magnitude = match value.is_nan() {
        true => 0x7e00,
        false => (((bits & 0x7fff_ffff) + 0x1000) >> 13)
            .saturating_sub(112 << 10)
            .min(0x7c00),
    };
    bits >> 16 & 0x8000 | magnitude
}

/// Offsets across and down: the ends of their range, those about 0, and some
/// past an image's side. The bits beside them in each byte, and the third
/// byte's, are of no use.
fn over(lane: usize) -> u32 {
    let over = |at: usize| [-32i32, -7, -2, -1, 0, 1, 3, 31][at % 8] as u32 & 0x3f;
    over(lane) | over(lane / 8 + 3 * lane) << 8 | ((lane as u32 & 3) * 0x8040) | 0xa5 << 16
}

/// `world` over `image` through the S# `s`, with the coordinates and then the
/// level or bias `at(l)` where `access` reads lane `l`'s, or [`over`]'s offsets
/// in its place.
pub(super) fn addressed(
    access: &Access,
    image: &Image,
    s: [u32; 4],
    at: impl Fn(usize) -> [u32; 4],
) -> Wave64 {
    let moved = access.name.starts_with("image_gather4_lz_o ");
    shaped_world(image, s, |lane| {
        let mut place = at(lane);
        if moved {
            place[3] = over(lane);
        }
        if !access.name.ends_with("a16") {
            return place;
        }
        let [x, y, z, _] = place.map(|bits| match access.samples() {
            true => half(f32::from_bits(bits)),
            false => bits & 0xffff,
        });
        // A NaN above the third one, as beside it is nothing it reads.
        let third = if moved { place[3] } else { z | 0x7fff << 16 };
        [x | y << 16, !0, !0, third]
    })
}

/// Coordinates of a sample and its bias, the neighbours along x and along y
/// far enough apart for more than one level.
pub(super) fn apart(lane: usize) -> [u32; 4] {
    let [u, v] = between(lane * 5 % LANES);
    let w = (lane * 29 % 24) as f32 * 0.25 - 1.0;
    let bias = (lane * 5 % 16) as f32 * 0.25 - 0.5;
    [u, v, w.to_bits(), bias.to_bits()]
}

/// Coordinates whose third alone changes in a quad, by half the image: to the
/// pixel on the right in every other quad, to the one below in the rest.
fn along_z_alone(lane: usize) -> [u32; 4] {
    let far = lane >> (lane / 4 % 2) & 1;
    [0.25, 0.25, 0.25 + 0.5 * far as f32, 0.0].map(f32::to_bits)
}

/// A texel of `t` and its level: each level, the two past the last one and
/// the largest; and along each axis of it a texel inside, the last one, one
/// past the edge, and the largest. Of no given level, the base level's.
pub(super) fn of_levels(t: Texture, given: bool) -> impl Fn(usize) -> [u32; 4] {
    move |lane| {
        let level = [0, 1, 2, 3, u32::MAX][lane % 5];
        let held = given && level <= t.last_level - t.base_level;
        let base_level = t.base_level + if held { level } else { 0 };
        let sides = Texture { base_level, ..t }.level_size();
        let along = |axis: usize| {
            let size = sides[axis];
            [size / 2, size - 1, size, u32::MAX][(lane / 5 + lane * axis) >> axis & 3]
        };
        [along(0), along(1), along(2), level]
    }
}

/// The names of the worlds that stop.
pub(super) const NO_IMAGE: &str = "no image";
const NAN_AT: &str = "a NaN in coordinate";
const OTHER_TYPE: &str = "a T# of another type";
const NO_LEVEL: &str = "a T# of no level";

/// The runs [`check_addresses`] makes: each access of [`ADDRESSED`] on images
/// of one level and, but for a store, of three, and each of [`SIZES`].
fn runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let mut runs = Vec::new();
    for ((shape, access), levels) in ADDRESSED
        .iter()
        .flat_map(|access| [(access, 1), (access, 3)])
    {
        if levels > 1 && access.name.contains("store") {
            continue;
        }
        let image = shaped_image(*shape, levels);
        let mut run = |name: String, world| {
            let name = format!("{}, {levels} levels, {name}", access.name);
            runs.push((access.program(), name, world));
        };
        if !access.samples() {
            let given = access.name.contains("image_load_mip ");
            let at = of_levels(Texture::of(image.t), given);
            run("edges".into(), addressed(access, &image, THROUGH[0].1, &at));
            if levels == 1 && access.name.ends_with(" d16") {
                // No texel but a 0 or a 1 is a half float: read as steps of
                // eight bits they are rounded, as single floats cut.
                let t = Texture {
                    format: SINGLE_FORMATS[2],
                    ..Texture::of(image.t)
                };
                let t = t.words();
                let single = Image { t, ..image };
                let world = addressed(access, &single, THROUGH[0].1, &at);
                run("single floats".into(), world);
            }
            continue;
        }
        let nan_in = |axis: usize| {
            move |lane| {
                let mut place = apart(lane);
                if lane == LANES - 1 {
                    place[axis] = f32::NAN.to_bits();
                }
                place
            }
        };
        for (sampler, s) in THROUGH {
            let between = addressed(access, &image, s, apart);
            let mut none = between.clone();
            none.images.clear();
            run(format!("{sampler}, between"), between);
            if access.derives() && *shape == Shape::Volume {
                let along = addressed(access, &image, s, along_z_alone);
                run(format!("{sampler}, along z"), along);
            }
            run(format!("{sampler}, {NO_IMAGE}"), none);
            for axis in 0..shape.coordinates() {
                let nan = addressed(access, &image, s, nan_in(axis));
                run(format!("{sampler}, {NAN_AT} {axis}"), nan);
            }
        }
    }

    // A width in both of its fields; no image is bound.
    let of = |levels| Texture {
        width: 9000,
        height: 37,
        ..Texture::of(shaped_image(Shape::Plane, levels).t)
    };
    let other = Texture {
        kind: Shape::Layers.kind(),
        ..of(3)
    };
    let none = Texture {
        base_level: 4,
        ..of(3)
    };
    let sized = [
        ("1 level", of(1), !0),
        ("3 levels", of(3), !0),
        // Its last level has no whole row left.
        ("3 levels of 3 rows", Texture { height: 3, ..of(3) }, !0),
        (OTHER_TYPE, other, !0),
        (NO_LEVEL, none, !0),
        ("no level and no lane", none, 0),
    ];
    for (access, (name, t, exec)) in SIZES.iter().flat_map(|size| sized.map(|t| (size, t))) {
        let mut world = world(exec, |_| [!0; 2]);
        world.images.clear();
        world.memory.dwords[..8].copy_from_slice(&t.words());
        for lane in 0..LANES {
            let level = [0, 1, 2, 3, 31, 32, 1 << 31, u32::MAX][lane % 8];
            world.set_vgpr(3, lane, level);
        }
        runs.push((access.program(), format!("{}, {name}", access.name), world));
    }
    runs
}

/// Whether the access of [`ADDRESSED`] that begins with `name` gives 16-bit
/// results.
fn halves(name: &str) -> bool {
    name.contains(" d16,")
}

/// As [`check_images`], of the other addresses ([`runs`]), but for those of
/// 16-bit results.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_addresses(wave: Wave, run: &mut Run) {
    let whole = runs().into_iter().filter(|(_, name, _)| !halves(name));
    check_runs(whole.collect(), wave, run);
}

/// As [`check_addresses`], of 16-bit results. A test of its own: in one, WARP
/// would come near CI's limit per test.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_halves(wave: Wave, run: &mut Run) {
    let halved = runs().into_iter().filter(|(_, name, _)| halves(name));
    check_runs(halved.collect(), wave, run);
}

#[test]
fn an_access_of_another_address_runs_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    let (mut ran, mut halved) = (0, 0);
    for (program, name, world) in runs() {
        halved += u32::from(halves(&name));
        let footprint = derives(&name);
        let anisotropic = footprint && name.contains(ANISOTROPIC);
        for size in [Wave::Wave64, Wave::Wave32] {
            let ends = outcomes(std::slice::from_ref(&program), &waves_of(&world, size));
            let ended: Result<(), Refusal> = ends.into_iter().collect();
            let want = if anisotropic && (name.contains("1D") || name.contains("3D")) {
                Err(SAMPLER_FORM)
            } else if name.ends_with(NO_IMAGE) {
                Err(NOT_GIVEN)
            } else if anisotropic || footprint && name.contains("3 levels") {
                Err(LOD_FROM_QUAD)
            } else if name.contains(NAN_AT) {
                Err(NAN)
            } else if name.ends_with(OTHER_TYPE) || name.ends_with(NO_LEVEL) {
                Err(TEXTURE_FORM)
            } else {
                ran += 1;
                Ok(())
            };
            assert_eq!(ended, want, "{name}, {size:?}");
        }
    }
    assert!(ran > 80, "{ran}");
    assert!(halved > 80, "{halved}");
}

#[test]
fn the_footprints_checked_choose_among_the_levels() {
    // Not the base level, as the same S# with no `MAX_LOD` keeps.
    let (_, s) = THROUGH[1];
    let kept = [s[0], 0, s[2], s[3]];
    let derive = ADDRESSED.iter().filter(|(_, access)| access.derives());
    for (shape, access) in derive {
        let image = shaped_image(*shape, 3);
        let sampled = [s, kept].map(|s| {
            let world = addressed(access, &image, s, apart);
            assert!(
                samples_by_quad(&access.program(), &world),
                "{}",
                access.name
            );
            quad::of(&world).map(|mut quad| {
                interpreted(&mut quad, &access.program(), None).unwrap();
                quad.vgpr(4, 0)
            })
        });
        assert_ne!(sampled[0], sampled[1], "{}", access.name);
    }
}
