//! The accesses of images of whole numbers (docs/shader-draw-form.md §12.4
//! step 114): loads, stores and atomics. They run as [`super::SHAPED`]'s do.

use super::address::{addressed, of_levels, NO_IMAGE};
use super::*;
use anaconda_wave::image::{
    FORMAT_32_UINT, FORMAT_8_8_8_8_UINT, INTEGER_FORMATS, STORED_FORMATS, TEXTURE_FORM,
};
use anaconda_wave::store::ATOMIC_RETURN;

/// The accesses, each of the coordinates in v0, v1 and v2 that its shape has,
/// but where its name says otherwise, a level in v3, its data from v4 on. Of
/// 16-bit coordinates the first two are in v0 and the third in v3's low half.
pub(super) const ACCESSED: [(Shape, Access); 28] = [
    (
        Shape::Plane,
        Access {
            name: "image_load v[4:7], v[0:1] dmask:0xf unorm",
            words: &[0xf000_1f08, 0x0002_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_load v4, v0 dmask:0x1 1D unorm",
            words: &[0xf000_1100, 0x0002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_load v[4:5], v[0:2] dmask:0x9 3D unorm",
            words: &[0xf000_1910, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_load_mip v4, [v0, v1, v3] dmask:0x1 unorm",
            words: &[0xf004_110a, 0x0002_0400, 0x0000_0301],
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
            name: "image_store v4, v[0:1] dmask:0x1 unorm",
            words: &[0xf020_1108, 0x0002_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_store v[4:7], v[0:2] dmask:0xf 2D_ARRAY unorm",
            words: &[0xf020_1f28, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_swap v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf03c_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_cmpswap v[4:5], v[0:1] dmask:0x3 unorm glc",
            words: &[0xf040_3308, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_add v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf044_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_sub v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf048_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_umin v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf054_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_umax v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf05c_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_and v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf060_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_or v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf064_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_xor v4, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf068_3108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_umax v4, v[0:1] dmask:0x1 unorm",
            words: &[0xf05c_1108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_cmpswap v[4:5], v[0:1] dmask:0x3 unorm",
            words: &[0xf040_1308, 0x0002_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_atomic_umax v4, v0 dmask:0x1 1D unorm glc",
            words: &[0xf05c_3100, 0x0002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_atomic_cmpswap v[4:5], [v0, v1, v3] dmask:0x3 3D unorm glc",
            words: &[0xf040_3312, 0x0002_0400, 0x0000_0301],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_atomic_umax v4, v[0:2] dmask:0x1 2D_ARRAY unorm",
            words: &[0xf05c_1128, 0x0002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_atomic_or v4, [v0, v3] dmask:0x1 3D unorm glc a16",
            words: &[0xf064_3112, 0x4002_0400, 0x0000_0003],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_atomic_add v4, v[0:2] dmask:0x1 3D unorm",
            words: &[0xf044_1110, 0x0002_0400],
        },
    ),
    // One image a store and an atomic name.
    (
        Shape::Plane,
        Access {
            name: "image_store v4, image_atomic_add v5, v[0:1] dmask:0x1 unorm glc",
            words: &[0xf020_1108, 0x0002_0400, 0xf044_3108, 0x0002_0500],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_atomic_add v5, image_store v4, v[0:1] dmask:0x1 unorm",
            words: &[0xf044_1108, 0x0002_0500, 0xf020_1108, 0x0002_0400],
        },
    ),
    // Two accesses of one image, of which the format may be the one's alone.
    (
        Shape::Plane,
        Access {
            name: "image_load v4, image_sample_lz v[8:11], v[0:1] dmask:0x1, 0xf unorm",
            words: &[0xf000_1108, 0x0002_0400, 0xf09c_0f08, 0x0082_0800],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "s_cbranch_execnz, image_sample_lz v[8:11], image_load v4, v[0:1] dmask:0xf, 0x1 unorm",
            words: &[PAST, 0xf09c_0f08, 0x0082_0800, 0xf000_1108, 0x0002_0400],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "s_cbranch_execnz, image_atomic_add v5, image_store v4, v[0:1] dmask:0x1 unorm",
            words: &[PAST, 0xf044_1108, 0x0002_0500, 0xf020_1108, 0x0002_0400],
        },
    ),
];

/// `s_cbranch_execnz` past the next access: no lane runs it.
const PAST: u32 = 0xbf89_0002;

/// Numbers on each side of what each format holds and of an int's sign, and
/// the bits of floats.
const NUMBERS: [u32; 13] = [
    0,
    1,
    0xfe,
    0xff,
    0x100,
    0xffff,
    0x1_0000,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    0xffff_ffff,
    0x3f80_0000,
    0x7fc0_0001,
];

/// The image of `shape` in the integer format `format`, of `levels` levels: a
/// texel [`NUMBERS`]' in turn, as many of it as the format holds, and others of
/// them in a second to a fourth channel where it has those.
fn whole_image(shape: Shape, format: u32, levels: u32) -> Image {
    let image = shaped_image(shape, levels);
    let (channels, dst_sel) = match format {
        FORMAT_8_8_8_8_UINT => (CHANNELS, [0, 1, 2, 3].map(|c| SEL_X + c)),
        _ => (1, [SEL_X, SEL_0, SEL_0, SEL_1]),
    };
    let t = Texture {
        format,
        dst_sel,
        ..Texture::of(image.t)
    };
    let most = [u8::MAX.into(), u16::MAX.into(), u32::MAX, u8::MAX.into()];
    let most = INTEGER_FORMATS.into_iter().zip(most);
    let (_, most) = most.into_iter().find(|(of, _)| *of == format).unwrap();
    let number = |n: usize, c: usize| match c < channels {
        true => NUMBERS[(n * 5 + c * 3) % 13].min(most),
        false => 0,
    };
    let texels = (0..image.texels.len()).map(|n| std::array::from_fn(|c| number(n, c)));
    Image {
        t: t.words(),
        texels: texels.collect(),
        ..image
    }
}

/// The runs [`check_integers`] makes: each access of [`ACCESSED`] on an image
/// of each format, one that writes of each a store runs to, with lanes that
/// meet at a texel, lanes past each edge, no image, and no lane; a load of three
/// levels too.
pub(super) fn runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let mut runs = Vec::new();
    for (shape, access) in &ACCESSED {
        let reads = access.name.contains("load");
        let levels = match reads {
            true => &[1, 3][..],
            false => &[1],
        };
        let formats = INTEGER_FORMATS
            .into_iter()
            .filter(|format| reads || STORED_FORMATS.iter().any(|(stored, _)| stored == format));
        for (format, &levels) in formats.flat_map(|f| levels.iter().map(move |l| (f, l))) {
            let image = whole_image(*shape, format, levels);
            let t = Texture::of(image.t);
            let [width, height, depth] = t.level_size();
            let given = access.name.contains("image_load_mip ");
            let last = if given { levels } else { depth };
            let inside = |lane: usize| {
                let [x, y, z, w] = [1, 3, 7, 11].map(|step| lane as u32 / step);
                [x % width, y % height, z % depth, w % last]
            };
            let world = |at: &dyn Fn(usize) -> [u32; 4]| {
                let mut world = addressed(access, &image, SAMPLERS[0].1, at);
                for lane in 0..LANES {
                    world.set_vgpr(4, lane, NUMBERS[lane * 3 % 13]);
                    world.set_vgpr(5, lane, NUMBERS[lane * 7 % 13]);
                }
                world
            };
            let mut none = world(&inside);
            none.images.clear();
            let mut idle = world(&of_levels(t, given));
            idle.exec = 0;
            for (name, world) in [
                ("inside", world(&inside)),
                ("one texel", world(&|_| [1, 0, 0, 0])),
                (EDGES, world(&of_levels(t, given))),
                (NO_IMAGE, none),
                (NO_LANE, idle),
            ] {
                let name = format!("{}, format {format}, {levels} levels, {name}", access.name);
                runs.push((access.program(), name, world));
            }
        }
    }
    runs
}

/// The name of a world with lanes past each edge, where an atomic that
/// returns stops.
pub(super) const EDGES: &str = "edges";
/// The name of a world with no lane active.
const NO_LANE: &str = "no lane";

/// As [`check_images`], of images of whole numbers ([`runs`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_integers(wave: Wave, run: &mut Run) {
    check_runs(runs(), wave, run);
}

#[test]
fn an_access_of_whole_numbers_runs_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    for (program, name, world) in runs() {
        for size in [Wave::Wave64, Wave::Wave32] {
            let ends = outcomes(std::slice::from_ref(&program), &waves_of(&world, size));
            let ended: Result<(), Refusal> = ends.into_iter().collect();
            let counts =
                name.contains("atomic") && !name.contains(&format!("format {FORMAT_32_UINT},"));
            let other_format = name.contains("sample") || counts;
            let want = if name.ends_with(NO_IMAGE) {
                Err(NOT_GIVEN)
            } else if other_format && !name.starts_with("s_cbranch") && !name.ends_with(NO_LANE) {
                Err(TEXTURE_FORM)
            } else if name.ends_with(EDGES) && name.contains(" glc") {
                Err(ATOMIC_RETURN)
            } else {
                Ok(())
            };
            assert_eq!(ended, want, "{name}, {size:?}");
        }
    }
}
