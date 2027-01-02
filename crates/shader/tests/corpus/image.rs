//! Image accesses (docs/shader-draw-form.md §11.10): each loads its T#
//! and its S# from the worlds' memory and runs over the images the world
//! is given, textures on the GPU, in waves of 64 lanes and of 32.
//! Encodings by llvm-mc (gfx1030, the same for both).

use super::{check, interpreted, memory, outcomes, quad, ALONE, ENDPGM, QUADS_LAUNCH, STEP_LIMIT};
use anaconda_memory::list::resolve::image_address;
use anaconda_rdna::Wave;
use anaconda_shader::{
    lower_compute_sized, lower_lane_with, lower_quad, memory_image, LaneLaunch, Lowered, Region,
    COMPUTE_REGIONS_FIRST,
};
use anaconda_wave::fetch::unorm8;
use anaconda_wave::float::NAN;
use anaconda_wave::image::{
    Image, ImageSite, Shape, Texture, CHANNELS, COMPARED_FORMATS, CUBE_COORDINATE,
    DEPTH_COMPARE_EQUAL, DEPTH_COMPARE_LESS, FORM, FORMAT_16_UNORM, FORMAT_8_8_8_8_UNORM, IMG_2D,
    IMG_CUBE, INTEGER_FORMATS, MIP_FILTER_LINEAR, MIP_FILTER_POINT, NOT_GIVEN, SAMPLER_FORM, SEL_0,
    SEL_1, SEL_X, TEXTURE_FORM, TEXTURE_SGPRS, TEX_CLAMP_LAST_TEXEL, TEX_WRAP,
    XY_FILTER_ANISO_BILINEAR, XY_FILTER_BILINEAR, XY_FILTER_POINT, Z_FILTER_LINEAR, Z_FILTER_POINT,
};
use anaconda_wave::launch::LOD_FROM_QUAD;
use anaconda_wave::{Error, Refusal, Wave64, LANES, QUAD_LANES};

use address::{addressed, ADDRESSED};

pub mod address;
pub mod integer;
pub mod null;
pub mod pixel;

/// The image's size in texels: no side is the other's, nor a power of two
/// both ways.
const WIDTH: u32 = 5;
const HEIGHT: u32 = 3;

/// An S# of clamps `x` and `y`, filters `mag` and `min`, and the bits
/// `more` of its first dword.
const fn sampler([x, y]: [u32; 2], [mag, min]: [u32; 2], more: u32) -> [u32; 4] {
    [x | y << 3 | more, 0, mag << 20 | min << 22, 0]
}

const CLAMPED: [u32; 2] = [TEX_CLAMP_LAST_TEXEL; 2];
const WRAPPED: [u32; 2] = [TEX_WRAP; 2];
const BILINEAR: [u32; 2] = [XY_FILTER_BILINEAR; 2];
/// `MAX_ANISO_RATIO` 4, 16 taps at most.
const ANISO_16: u32 = 4 << 9;

/// The S#s each access with one is given, by name.
pub const SAMPLERS: [(&str, [u32; 4]); 11] = [
    (
        "wrapped across",
        sampler([TEX_WRAP, TEX_CLAMP_LAST_TEXEL], BILINEAR, 0),
    ),
    ("clamped", sampler(CLAMPED, BILINEAR, 0)),
    (
        "wrapped, anisotropic",
        sampler(WRAPPED, [XY_FILTER_ANISO_BILINEAR; 2], ANISO_16),
    ),
    (
        "point, wrapped down",
        sampler([TEX_CLAMP_LAST_TEXEL, TEX_WRAP], [XY_FILTER_POINT; 2], 0),
    ),
    (
        "point, wrapped across",
        sampler([TEX_WRAP, TEX_CLAMP_LAST_TEXEL], [XY_FILTER_POINT; 2], 0),
    ),
    (
        "clamped, one filter of each kind",
        sampler(CLAMPED, [XY_FILTER_BILINEAR, XY_FILTER_POINT], 0),
    ),
    (
        "a filter not run",
        // `SQ_TEX_XY_FILTER_ANISO_POINT`.
        sampler(CLAMPED, [XY_FILTER_BILINEAR, 2], 0),
    ),
    (
        "a filter not run, magnified",
        sampler(CLAMPED, [2, XY_FILTER_POINT], 0),
    ),
    ("a clamp not run", sampler([TEX_WRAP, 1], BILINEAR, 0)),
    (
        "a clamp not run across",
        sampler([1, TEX_WRAP], BILINEAR, 0),
    ),
    // `TRUNC_COORD`.
    ("a field not run", sampler(CLAMPED, BILINEAR, 1 << 27)),
];

/// An access by name.
pub struct Access {
    pub name: &'static str,
    words: &'static [u32],
}

/// The accesses, in the plain form and with each address in a VGPR of its
/// own (the coordinates in [v0, v2], or a bias in v2 before them in
/// [v0, v1]). Each reads its T# in s[8:15] and, if any, its S# in s[16:19].
pub const ACCESSES: [Access; 11] = [
    Access {
        name: "image_load v[4:7], v[0:1] dmask:0xf unorm",
        words: &[0xf000_1f08, 0x0002_0400],
    },
    Access {
        name: "image_load v[4:5], [v0, v2] dmask:0x5 unorm",
        words: &[0xf000_150a, 0x0002_0400, 0x0000_0002],
    },
    Access {
        name: "image_store v[4:7], v[0:1] dmask:0xf unorm",
        words: &[0xf020_1f08, 0x0002_0400],
    },
    Access {
        name: "image_store v[4:5], [v0, v2] dmask:0x9 unorm",
        words: &[0xf020_190a, 0x0002_0400, 0x0000_0002],
    },
    Access {
        name: "image_sample v[4:7], [v0, v2] dmask:0xf",
        words: &[0xf080_0f0a, 0x0082_0400, 0x0000_0002],
    },
    Access {
        name: "image_sample_b v[4:5], [v2, v0, v1] dmask:0x6",
        words: &[0xf094_060a, 0x0082_0402, 0x0000_0100],
    },
    Access {
        name: "image_sample_l v[4:7], v[0:2] dmask:0xf",
        words: &[0xf090_0f08, 0x0082_0400],
    },
    Access {
        name: "image_sample_lz v[4:5], [v0, v2] dmask:0x6",
        words: &[0xf09c_060a, 0x0082_0400, 0x0000_0002],
    },
    Access {
        name: "image_gather4_lz v[4:7], v[0:1] dmask:0x1",
        words: &[0xf11c_0108, 0x0082_0400],
    },
    Access {
        name: "image_gather4_lz v[4:7], [v0, v2] dmask:0x4",
        words: &[0xf11c_040a, 0x0082_0400, 0x0000_0002],
    },
    Access {
        name: "image_load v[4:7], v[0:1] dmask:0xf without unorm",
        words: &[0xf000_0f08, 0x0002_0400],
    },
];

/// Whether the lanes' footprint of an access called `name` chooses its levels
/// and taps.
fn derives(name: &str) -> bool {
    name.contains("image_sample ") || name.contains("image_sample_b ")
}

impl Access {
    /// Whether it reads an S#.
    pub fn samples(&self) -> bool {
        self.name.contains("sample") || self.name.contains("gather")
    }

    /// Whether its lanes' footprint chooses its levels and taps.
    pub fn derives(&self) -> bool {
        derives(self.name)
    }

    /// Whether v2 gives it a level of detail or a bias.
    fn gives_level(&self) -> bool {
        self.name.contains("image_sample_l ") || self.name.contains("image_sample_b ")
    }

    /// The S#s it is run through; one it does not read for one with none.
    pub fn samplers(&self) -> &'static [(&'static str, [u32; 4])] {
        &SAMPLERS[..if self.samples() { SAMPLERS.len() } else { 1 }]
    }

    /// The access as a compute program: `s_load_dwordx8 s[8:15], s[0:1],
    /// 0x0` (the T#), `s_load_dwordx4 s[16:19], s[0:1], 0x20` (the S#),
    /// `s_waitcnt lgkmcnt(0)`, the access, `s_endpgm`.
    pub fn program(&self) -> Vec<u32> {
        let mut program = vec![0xf40c_0200, 0xfa00_0000];
        program.extend([0xf408_0400, 0xfa00_0020, 0xbf8c_c07f]);
        program.extend(self.words);
        program.push(ENDPGM);
        program
    }
}

/// The image's T#: one level, the identity selects.
fn t_sharp() -> [u32; 8] {
    Texture {
        base: 0x40_0000_0000,
        format: FORMAT_8_8_8_8_UNORM,
        width: WIDTH,
        height: HEIGHT,
        depth: 1,
        base_layer: 0,
        dst_sel: [0, 1, 2, 3].map(|c| SEL_X + c),
        base_level: 0,
        last_level: 0,
        sw_mode: 0,
        kind: IMG_2D,
    }
    .words()
}

/// The image: each channel of each texel a step of its format no other
/// holds.
fn image() -> Image {
    let texels: Vec<[u32; CHANNELS]> = (0..WIDTH * HEIGHT)
        .map(|at| std::array::from_fn(|c| unorm8(7 + 4 * at as u8 + c as u8)))
        .collect();
    Image {
        t: t_sharp(),
        width: WIDTH,
        height: HEIGHT,
        depth: 1,
        texels: texels.into(),
    }
}

/// What a store is given to round: both zeros, past each end, each side of
/// a step's middle, the middle, and no number.
const DATA: [f32; 16] = [
    0.0,
    -0.0,
    1.0,
    0.5,
    -3.0,
    7.5,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    1e-40,
    100.499 / 255.0,
    100.501 / 255.0,
    0.25,
    0.999,
    254.5 / 255.0,
    1.0 / 3.0,
];

/// A wave of `exec` with writable memory holding the T# and then an S# at
/// its start, that address in s[0:1], the image, `at(l)` in lane `l`'s v0
/// and v1, v1's in v2 too but for a shift to another place, and [`DATA`] in
/// v4 to v7.
fn world(exec: u64, at: impl Fn(usize) -> [u32; 2]) -> Wave64 {
    let mut wave = Wave64::new();
    wave.writable = true;
    wave.exec = exec;
    wave.memory = memory();
    wave.memory.dwords[..8].copy_from_slice(&t_sharp());
    wave.memory.dwords[8..12].copy_from_slice(&SAMPLERS[0].1);
    wave.sgprs[0] = wave.memory.base as u32;
    wave.sgprs[1] = (wave.memory.base >> 32) as u32;
    wave.images = vec![image()];
    for lane in 0..LANES {
        let [x, y] = at(lane);
        wave.set_vgpr(0, lane, x);
        wave.set_vgpr(1, lane, y);
        // The next lane's row, so an access through v2 that reads v1 goes
        // wrong.
        wave.set_vgpr(2, lane, at((lane + 11) % LANES)[1]);
        for channel in 0..4 {
            let value = DATA[(lane + 5 * channel) % DATA.len()];
            wave.set_vgpr(4 + channel as u8, lane, value.to_bits());
        }
    }
    wave
}

/// Integer coordinates from one texel before the image to two past it
/// each way.
fn texels(lane: usize) -> [u32; 2] {
    let (across, down) = (WIDTH as usize + 3, HEIGHT as usize + 3);
    let [x, y] = [lane % across, lane / across % down];
    [x, y].map(|place| (place as u32).wrapping_sub(1))
}

/// Coordinates from one image before the image to one past it, whose taps
/// are on both sides of an edge in some lanes and at each texel's middle,
/// edge and between in others.
fn between(lane: usize) -> [u32; 2] {
    let u = lane as f32 * 3.0 / LANES as f32 - 1.0;
    let v = (lane * 13 % LANES) as f32 * 3.0 / LANES as f32 - 1.0;
    [u, v].map(f32::to_bits)
}

/// `world`, whose every lane is launched, in waves of size `wave`: itself,
/// or each half of its lanes as a wave of 32 (docs/shader-draw-form.md
/// §12.4 step 88).
pub fn waves_of(world: &Wave64, wave: Wave) -> Vec<Wave64> {
    let firsts = (0..LANES).step_by(wave.lanes());
    let waves = firsts.map(|first| {
        let mut part = world.clone();
        (part.wave, part.launched) = (wave, wave.lanes());
        part.exec = world.exec >> first & u64::MAX >> (LANES - wave.lanes());
        for reg in 0..=u8::MAX {
            for lane in 0..wave.lanes() {
                part.set_vgpr(reg, lane, world.vgpr(reg, first + lane));
            }
        }
        part
    });
    waves.collect()
}

/// The waves each access is run on, by name, its S# `sampler`.
pub fn worlds(sampler: [u32; 4]) -> Vec<(&'static str, Wave64)> {
    const SOME: u64 = 0x8001_0000_0420_0021;
    let nan_last = |lane: usize| match lane {
        63 => [0.5f32.to_bits(), f32::NAN.to_bits()],
        _ => between(lane),
    };
    let huge = |lane: usize| match lane {
        3 => [1e9f32.to_bits(), 0],
        _ => between(lane),
    };
    // Negative, a denormal is 0 and not just below it.
    let denormal = |lane: usize| match lane {
        5 => [(-1e-40f32).to_bits(), 1],
        _ => between(lane),
    };
    let mut none = world(!0, between);
    none.images.clear();
    // As the host's entry for an image it cannot give is.
    none.memory.dwords[..8].fill(0);
    let mut other = world(!0, texels);
    other.memory.dwords[7] ^= 1;
    let mut worlds = vec![
        ("texels", world(!0, texels)),
        ("some lanes' texels", world(SOME, texels)),
        ("one texel", world(!0, |_| [3, 2])),
        ("between texels", world(!0, between)),
        ("some lanes between", world(SOME, between)),
        ("no lane", world(0, nan_last)),
        ("a NaN coordinate", world(!0, nan_last)),
        ("one past the snap", world(!0, huge)),
        ("a denormal coordinate", world(!0, denormal)),
        ("no image", none),
        ("another image's T#", other),
    ];
    for (_, wave) in &mut worlds {
        wave.memory.dwords[8..12].copy_from_slice(&sampler);
    }
    worlds
}

/// The image of `world` with an infinity in each channel, which a blend
/// makes no number of and a point sample gives as it is.
#[cfg_attr(not(windows), allow(dead_code))]
fn infinite(mut world: Wave64) -> Wave64 {
    let image = &mut world.images[0];
    image.texels = vec![[f32::INFINITY.to_bits(); CHANNELS]; image.texels.len()].into();
    world
}

/// `world` with levels and biases in v2 that are far outside an image's, or
/// halfway between two of the 256 steps a level has.
fn far_levels(mut world: Wave64) -> Wave64 {
    const STEP: f32 = 1.0 / 256.0;
    let levels = [
        1e30,
        -1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0 + 0.5 * STEP,
        1.0 + 1.5 * STEP,
        -0.5 * STEP,
        17.0,
    ];
    for lane in 0..LANES {
        // Each level in each place of a quad.
        let level: f32 = levels[(lane + lane / levels.len()) % levels.len()];
        world.set_vgpr(2, lane, level.to_bits());
    }
    world
}

/// The name of a [`nan_level`] world.
const NAN_LEVEL: &str = "a NaN level";

/// `world` with a NaN in lane 63's v2, which the access reads as a level or
/// a bias.
fn nan_level(mut world: Wave64) -> Wave64 {
    world.set_vgpr(2, LANES - 1, f32::NAN.to_bits());
    world
}

/// The S#s each access with one is given through a T# of several levels, by
/// name.
const LEVEL_SAMPLERS: [(&str, [u32; 4]); 8] = [
    ("the level kept", SAMPLERS[0].1),
    // The largest `MAX_LOD` and a linear `MIP_FILTER`.
    ("the footprint's levels", {
        let [clamps, _, filters, last] = SAMPLERS[0].1;
        [clamps, 0xfff << 12, filters | MIP_FILTER_LINEAR << 26, last]
    }),
    // Those, and a `LOD_BIAS` of half a level.
    ("half a level up", {
        let [clamps, _, filters, last] = SAMPLERS[0].1;
        let filters = filters | MIP_FILTER_LINEAR << 26 | 0x80;
        [clamps, 0xfff << 12, filters, last]
    }),
    ("a clamp not run", SAMPLERS[8].1),
    // Those, and the `LOD_BIAS` of 32 levels down: a level or a bias a lane
    // gives is held to a limit first, which this shows.
    ("a bias", {
        let [clamps, _, filters, last] = SAMPLERS[0].1;
        let filters = filters | MIP_FILTER_LINEAR << 26 | 1 << 13;
        [clamps, 0xfff << 12, filters, last]
    }),
    // `MIN_LOD` and `LOD_BIAS_SEC`.
    ("a least level", moving(1, 1)),
    ("a second bias", moving(2, 1 << 14)),
    // `MIP_FILTER` 3.
    ("a mip filter not run", moving(2, 3 << 26)),
];

/// The first S# of [`SAMPLERS`] with `bits` of dword `word` set.
const fn moving(word: usize, bits: u32) -> [u32; 4] {
    let mut s = SAMPLERS[0].1;
    s[word] |= bits;
    s
}

/// The waves each access but a store is run on through a T# of levels 1 to
/// 3, by S# and name: [`image`] is its level 1, and each texel of the others
/// a step no other holds. A store is not, as the host gives it no image of
/// several.
pub fn level_worlds(access: &Access) -> Vec<(&'static str, &'static str, Wave64)> {
    let t = Texture {
        width: 2 * WIDTH + 1,
        height: 2 * HEIGHT + 1,
        base_level: 1,
        last_level: 3,
        ..Texture::of(t_sharp())
    };
    let after: u32 = (t.base_level + 1..=t.last_level)
        .map(|base_level| Texture { base_level, ..t }.level_size())
        .map(|sides| sides.iter().product::<u32>())
        .sum();
    let mut levels = image().texels.to_vec();
    levels.extend((0..after).map(|at| [unorm8(200 + at as u8); CHANNELS]));
    let image = Image {
        t: t.words(),
        texels: levels.into(),
        ..image()
    };
    let samplers = match (access.name.contains("store"), access.samples()) {
        (true, _) => &[],
        (false, samples) => &LEVEL_SAMPLERS[..if samples { LEVEL_SAMPLERS.len() } else { 1 }],
    };
    let of = |(sampler, words): &(&'static str, [u32; 4])| {
        let through = |at: fn(usize) -> [u32; 2]| {
            let mut wave = world(!0, at);
            wave.memory.dwords[..8].copy_from_slice(&image.t);
            wave.memory.dwords[8..12].copy_from_slice(words);
            wave.images = vec![image.clone()];
            wave
        };
        let mut none = through(between);
        none.images.clear();
        let mut given = vec![
            ("texels", through(texels)),
            ("between texels", through(between)),
            ("no image", none),
        ];
        if access.gives_level() {
            given.push(("levels far out", far_levels(through(between))));
            given.push((NAN_LEVEL, nan_level(through(between))));
        }
        given
            .into_iter()
            .map(|(name, wave)| (*sampler, name, wave))
            .collect::<Vec<_>>()
    };
    samplers.iter().flat_map(of).collect()
}

/// A compute program of several images: it loads from that of the T# at
/// 0x0, samples and gathers from that at 0x20, stores to that at 0x40, then
/// what it loaded to that at 0x60; its S# is at 0x80.
#[rustfmt::skip]
pub const SEVERAL: &[u32] = &[
    0xf40c_0200, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0x0
    0xf40c_0500, 0xfa00_0020, // s_load_dwordx8 s[20:27], s[0:1], 0x20
    0xf40c_0700, 0xfa00_0040, // s_load_dwordx8 s[28:35], s[0:1], 0x40
    0xf40c_0900, 0xfa00_0060, // s_load_dwordx8 s[36:43], s[0:1], 0x60
    0xf408_0400, 0xfa00_0080, // s_load_dwordx4 s[16:19], s[0:1], 0x80
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf000_1f08, 0x0002_0800, // image_load v[8:11], v[0:1], s[8:15] dmask:0xf unorm
    0xf09c_0f08, 0x0085_0c14, // image_sample_lz v[12:15], v[20:21], s[20:27], s[16:19] dmask:0xf
    0xf11c_0208, 0x0085_1014, // image_gather4_lz v[16:19], v[20:21], s[20:27], s[16:19] dmask:0x2
    0xf020_1f08, 0x0007_0400, // image_store v[4:7], v[0:1], s[28:35] dmask:0xf unorm
    0xf020_1f08, 0x0009_0800, // image_store v[8:11], v[0:1], s[36:43] dmask:0xf unorm
    ENDPGM,
];

/// The waves [`SEVERAL`] is run on, by name: each of its images of another
/// size, all given, or one not.
pub fn several_worlds() -> Vec<(&'static str, Wave64)> {
    let mut all = world(!0, texels);
    all.images = (0..4)
        .map(|n| {
            let (width, height) = (WIDTH + n, HEIGHT + 2 * n);
            let t = Texture {
                base: 0x40_0000_0000 + (u64::from(n) << 16),
                width,
                height,
                ..Texture::of(t_sharp())
            };
            let texel = |at| std::array::from_fn(|c| unorm8((at + 40 * n + 5 * c as u32) as u8));
            Image {
                t: t.words(),
                width,
                height,
                depth: 1,
                texels: (0..width * height).map(texel).collect(),
            }
        })
        .collect();
    for (words, image) in all.memory.dwords.chunks_mut(8).zip(&all.images) {
        words.copy_from_slice(&image.t);
    }
    all.memory.dwords[32..36].copy_from_slice(&SAMPLERS[1].1);
    for lane in 0..LANES {
        let [u, v] = between(lane);
        all.set_vgpr(20, lane, u);
        all.set_vgpr(21, lane, v);
    }
    let names = ["no loaded", "no sampled", "no stored", "no image copied to"];
    let lacking = names.into_iter().enumerate().map(|(n, name)| {
        let mut wave = all.clone();
        wave.images.remove(n);
        (name, wave)
    });
    let mut worlds = vec![("all given", all.clone())];
    worlds.extend(lacking);
    worlds
}

/// The bytes of the T# a program of [`FOLLOWED`] loads in
/// [`followed_world`], from the start of its memory: the first image's, and
/// the second's at an index of 21 T#s.
pub const T_BYTES: [u32; 2] = [0, 0x2a0];

/// The scalar instructions of programs that work out where the T# is that
/// they load into s[8:15], by name, and which of [`T_BYTES`] that is in
/// [`followed_world`], or `None` when the wave stops on the way.
#[rustfmt::skip]
pub const FOLLOWED: [(&str, &[u32], Option<usize>); 14] = [
    ("an index in a block", &[
        0xf408_0100, 0xfa00_0040, // s_load_dwordx4 s[4:7], s[0:1], 0x40
        0x8f10_8402, // s_lshl_b32 s16, s2, 4
        0xf420_0402, 0x2000_0004, // s_buffer_load_dword s16, s[4:7], s16 offset:0x4
        0x8f10_8510, // s_lshl_b32 s16, s16, 5
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(1)),
    ("an index past the block's bound", &[
        0xf408_0100, 0xfa00_0040, // s_load_dwordx4 s[4:7], s[0:1], 0x40
        0xf420_0402, 0xfa00_0044, // s_buffer_load_dword s16, s[4:7], 0x44
        0x8f10_8510, // s_lshl_b32 s16, s16, 5
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(0)),
    ("the first of a select", &[
        0xbf06_8302, // s_cmp_eq_u32 s2, 3
        0x8510_80ff, 0x0000_02a0, // s_cselect_b32 s16, 0x2a0, 0
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(1)),
    ("the second of a select", &[
        0xbf06_8402, // s_cmp_eq_u32 s2, 4
        0x8510_80ff, 0x0000_02a0, // s_cselect_b32 s16, 0x2a0, 0
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(0)),
    ("a field times a stride", &[
        0xf400_0400, 0xfa00_0050, // s_load_dword s16, s[0:1], 0x50
        0x9390_ff10, 0x0007_0007, // s_bfe_u32 s16, s16, 0x70007
        0xb810_0020, // s_mulk_i32 s16, 0x20
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(1)),
    ("a field wider than a dword", &[
        0xf400_0400, 0xfa00_0050, // s_load_dword s16, s[0:1], 0x50
        0x8f11_9402, // s_lshl_b32 s17, s2, 20
        0x9390_1110, // s_bfe_u32 s16, s16, s17
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], None),
    ("two negative factors", &[
        0xbe90_03ff, 0xffff_ffeb, // s_mov_b32 s16, 0xffffffeb
        0xb810_ffe0, // s_mulk_i32 s16, 0xffe0
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(1)),
    ("a sum of two dwords with its carry", &[
        0x8004_ff00, 0x0000_02a0, // s_add_u32 s4, s0, 0x2a0
        0x8205_8001, // s_addc_u32 s5, s1, 0
        0xf40c_0202, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    ], Some(1)),
    ("operations on two dwords", &[
        0x9084_8300, // s_lshr_b64 s[4:5], s[0:1], 3
        0x8f84_8304, // s_lshl_b64 s[4:5], s[4:5], 3
        0x8784_c404, // s_and_b64 s[4:5], s[4:5], -4
        0x8584_8004, // s_cselect_b64 s[4:5], s[4:5], 0
        0xf40c_0202, 0xfa00_02a0, // s_load_dwordx8 s[8:15], s[4:5], 0x2a0
    ], Some(1)),
    ("a pointer in memory", &[
        0xf404_0100, 0xfa00_0058, // s_load_dwordx2 s[4:5], s[0:1], 0x58
        0xf40c_0202, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    ], Some(1)),
    ("a high half of 0", &[
        0xbe84_0300, // s_mov_b32 s4, s0
        0xbe85_0380, // s_mov_b32 s5, 0
        0xf40c_0202, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    ], Some(0)),
    ("an offset register off a dword", &[
        0x8010_02ff, 0x0000_02a0, // s_add_u32 s16, 0x2a0, s2
        0xf40c_0200, 0x2000_0000, // s_load_dwordx8 s[8:15], s[0:1], s16
    ], Some(1)),
    ("part of a wider load", &[
        0xf410_0100, 0xfa00_0290, // s_load_dwordx16 s[4:19], s[0:1], 0x290
    ], Some(1)),
    ("a pointer off a dword", &[
        0x8004_0200, // s_add_u32 s4, s0, s2
        0xbe85_0301, // s_mov_b32 s5, s1
        0xf40c_0202, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
    ], None),
];

/// The program that ends with an image load through the T# the instructions
/// `words`, of [`FOLLOWED`], load.
pub fn followed_program(words: &[u32]) -> Vec<u32> {
    let mut program = words.to_vec();
    // s_waitcnt lgkmcnt(0), then image_load v[4:7], v[0:1], s[8:15]
    // dmask:0xf unorm of a 2D image.
    program.extend([0xbf8c_c07f, 0xf000_1f08, 0x0002_0400, ENDPGM]);
    program
}

/// The wave [`FOLLOWED`]'s programs run on: 3 in s2, two images, their T#s at
/// [`T_BYTES`], and in memory what the T#s' addresses are worked out from: at
/// 0x40 the descriptor of a block of four entries of four dwords at 0x60,
/// whose entry 3 holds the second T#'s index at its second dword; that index
/// in bits 7 to 13 of the dword at 0x50, every other bit set; and the second
/// T#'s address at 0x58.
pub fn followed_world() -> Wave64 {
    let (_, mut world) = several_worlds().swap_remove(0);
    world.images.truncate(T_BYTES.len());
    let base = world.memory.base;
    world.memory.dwords = memory().dwords;
    world.sgprs[2] = 3;
    let mut write = |at: u32, words: &[u32]| {
        let at = at as usize / 4;
        world.memory.dwords[at..at + words.len()].copy_from_slice(words);
    };
    let [_, second] = T_BYTES;
    let index = second / 32;
    let halves = |address: u64| [address as u32, (address >> 32) as u32];
    let [low, high] = halves(base + 0x60);
    write(0x40, &[low, high, 0x40, 0]);
    write(0x50, &[index << 7 | !(0x7f << 7)]);
    write(0x58, &halves(base + u64::from(second)));
    write(0x60 + 3 * 16 + 4, &[index]);
    for (at, image) in T_BYTES.into_iter().zip(&world.images) {
        write(at, &image.t);
    }
    world
}

/// The title address of the T# at `site` and its words for `wave`, as the
/// host works them out from the wave's SGPRs and memory, or why it finds
/// none.
pub fn followed(site: &ImageSite, wave: &Wave64) -> Result<(u64, Vec<u32>), String> {
    let memory = &wave.memory;
    let sgprs: Vec<(u8, u32)> = (0..).zip(wave.sgprs).collect();
    let regions = [(memory.base, 4 * memory.dwords.len() as u64)];
    let read = |at: u64, count: usize| {
        let from = (at - memory.base) as usize / 4;
        Ok(memory.dwords[from..from + count].to_vec())
    };
    let at = image_address(&sgprs, site, regions.into_iter(), regions.len(), read)?;
    Ok((at, read(at, TEXTURE_SGPRS.into())?))
}

/// Of each image `lowered`'s accesses name, in order, the one `wave` is
/// given for the T# the host finds in the wave's memory; with none, the one
/// in its turn, whose words the access then finds to be others.
pub fn named<'a>(lowered: &Lowered, wave: &'a Wave64) -> Vec<Option<&'a Image>> {
    let places = lowered.images().iter().enumerate();
    let image = places.map(|(n, image)| {
        let words = followed(&image.site, wave).map(|(_, words)| words);
        let given = |image: &&Image| words.as_ref().is_ok_and(|words| image.t[..] == words[..]);
        wave.images.iter().find(given).or(wave.images.get(n))
    });
    image.collect()
}

/// Each access, S# and world whose waves of size `wave` the interpreter
/// refuses, or one of them.
pub fn refused(wave: Wave) -> Vec<[&'static str; 3]> {
    let mut refused = Vec::new();
    for access in &ACCESSES {
        for (sampler, words) in access.samplers() {
            for (name, world) in worlds(*words) {
                let refuses =
                    |mut wave: Wave64| match interpreted(&mut wave, &access.program(), None) {
                        Ok(_) => false,
                        Err(Error::Refused { .. }) => true,
                        Err(other) => panic!("{other}"),
                    };
                if waves_of(&world, wave).into_iter().any(refuses) {
                    refused.push([access.name, sampler, name]);
                }
            }
        }
    }
    refused
}

/// The runs [`check_images`] makes: each access through each S# on each
/// world, those of [`level_worlds`] too, and [`SEVERAL`] and [`FOLLOWED`] on
/// their own.
fn runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let mut runs: Vec<(Vec<u32>, String, Wave64)> = Vec::new();
    for access in &ACCESSES {
        for (sampler, words) in access.samplers() {
            let named = |name| format!("{}, {sampler}, {name}", access.name);
            let worlds = worlds(*words).into_iter();
            runs.extend(worlds.map(|(name, world)| (access.program(), named(name), world)));
        }
        let worlds = level_worlds(access).into_iter();
        runs.extend(worlds.map(|(sampler, name, world)| {
            let name = format!("{}, {sampler}, several levels, {name}", access.name);
            (access.program(), name, world)
        }));
    }
    let (_, point) = SAMPLERS[3];
    for access in ACCESSES.iter().filter(|access| access.samples()) {
        let (_, mut world) = worlds(point).swap_remove(3);
        world = infinite(world);
        runs.push((
            access.program(),
            format!("{}, infinities", access.name),
            world,
        ));
    }
    let (_, clamped) = SAMPLERS[1];
    for access in ACCESSES.iter().filter(|access| access.gives_level()) {
        let (_, world) = worlds(clamped).swap_remove(3);
        runs.push((
            access.program(),
            format!("{}, {NAN_LEVEL} of one level", access.name),
            nan_level(world),
        ));
    }
    let several = several_worlds().into_iter();
    runs.extend(several.map(|(name, world)| (SEVERAL.to_vec(), name.to_string(), world)));
    let followed = FOLLOWED.iter().flat_map(|(name, words, which)| {
        // Not the image whose T# is there but the other: what the wave meets
        // when that changed after the host read it.
        let mut other = followed_world();
        other.images.remove(which.unwrap_or(0));
        [("", followed_world()), (", another image given", other)]
            .map(|(given, world)| (followed_program(words), format!("{name}{given}"), world))
    });
    runs.extend(followed);
    runs
}

/// The accesses of the shapes other than 2D, as [`ACCESSES`]: with a third
/// coordinate in v2 and a level or a bias in v3, but where the name says
/// otherwise.
const SHAPED: [(Shape, Access); 14] = [
    (
        Shape::Line,
        Access {
            name: "image_load v[4:7], v0 dmask:0xf 1D unorm",
            words: &[0xf000_1f00, 0x0002_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_store v[4:7], v0 dmask:0xf 1D unorm",
            words: &[0xf020_1f00, 0x0002_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_sample_lz v[4:7], v0 dmask:0xf 1D",
            words: &[0xf09c_0f00, 0x0082_0400],
        },
    ),
    (
        Shape::Line,
        Access {
            name: "image_sample_l v[4:5], v[0:1] dmask:0x6 1D",
            words: &[0xf090_0600, 0x0082_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_load v[4:7], v[0:2] dmask:0xf 3D unorm",
            words: &[0xf000_1f10, 0x0002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_store v[4:7], v[0:2] dmask:0xf 3D unorm",
            words: &[0xf020_1f10, 0x0002_0400],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_sample_lz v[4:7], [v0, v2, v1] dmask:0xf 3D",
            words: &[0xf09c_0f12, 0x0082_0400, 0x0000_0102],
        },
    ),
    (
        Shape::Volume,
        Access {
            name: "image_sample_l v[4:5], v[0:3] dmask:0x6 3D",
            words: &[0xf090_0610, 0x0082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_load v[4:7], v[0:2] dmask:0xf 2D_ARRAY unorm",
            words: &[0xf000_1f28, 0x0002_0400],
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
        Shape::Layers,
        Access {
            name: "image_sample v[4:7], v[0:2] dmask:0xf 2D_ARRAY",
            words: &[0xf080_0f28, 0x0082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample_b v[4:5], [v3, v0, v1, v2] dmask:0x6 2D_ARRAY",
            words: &[0xf094_062a, 0x0082_0403, 0x0002_0100],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample_lz v[4:7], v[0:2] dmask:0xf 2D_ARRAY",
            words: &[0xf09c_0f28, 0x0082_0400],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample_l v[4:5], [v1, v0, v2, v3] dmask:0x6 2D_ARRAY",
            words: &[0xf090_062a, 0x0082_0401, 0x0003_0200],
        },
    ),
];

/// `CLAMP_Z` of clamp-to-last-texel, and a `CLAMP_Z` that is not run.
const Z_CLAMPED: u32 = TEX_CLAMP_LAST_TEXEL << 6;
const Z_NOT_RUN: u32 = 1 << 6;

/// The S#s the accesses of [`SHAPED`] with one are given, by name: three
/// that run, then one a 3D image, which alone has a z to filter, is refused
/// through, then others like these for it.
const SHAPED_SAMPLERS: [(&str, [u32; 4]); 8] = [
    ("wrapped across", SAMPLERS[0].1),
    ("clamped, levels blended", {
        let [clamps, _, filters, last] = sampler(CLAMPED, BILINEAR, Z_CLAMPED);
        [clamps, 0xfff << 12, filters | MIP_FILTER_LINEAR << 26, last]
    }),
    ("point, its levels too", {
        let wraps = [TEX_CLAMP_LAST_TEXEL, TEX_WRAP];
        let [clamps, _, filters, last] = sampler(wraps, [XY_FILTER_POINT; 2], Z_CLAMPED);
        let filters = filters | Z_FILTER_POINT << 24 | MIP_FILTER_POINT << 26;
        [clamps, 0xfff << 12, filters, last]
    }),
    (Z_REFUSED[0], sampler(CLAMPED, BILINEAR, Z_NOT_RUN)),
    (Z_REFUSED[1], along_z(BILINEAR, Z_FILTER_POINT)),
    (Z_REFUSED[2], along_z([XY_FILTER_POINT; 2], Z_FILTER_LINEAR)),
    (Z_REFUSED[3], along_z(BILINEAR, 3)),
    ("z blended", along_z(BILINEAR, Z_FILTER_LINEAR)),
];
/// The names of those a 3D image is refused through.
const Z_REFUSED: [&str; 4] = [
    "a clamp of z not run",
    "z of no blend",
    "z alone blended",
    "a filter of z not run",
];

/// A clamped S# of filters `filters` and the `Z_FILTER` `z`.
const fn along_z(filters: [u32; 2], z: u32) -> [u32; 4] {
    let [clamps, limits, filters, last] = sampler(CLAMPED, filters, Z_CLAMPED);
    [clamps, limits, filters | z << 24, last]
}

/// The image of `shape` and `levels` levels, its base level [`WIDTH`] by
/// [`HEIGHT`] texels where it has both sides, and 4 slices or layers. Of
/// several levels the first is its level 1; an array's first layer is its
/// third.
fn shaped_image(shape: Shape, levels: u32) -> Image {
    let base_level = u32::from(levels > 1);
    let level_0 = |side: u32| (side << base_level) + base_level;
    let t = Texture {
        width: level_0(WIDTH),
        height: match shape {
            Shape::Line => 1,
            _ => level_0(HEIGHT),
        },
        depth: match shape {
            Shape::Line | Shape::Plane => 1,
            Shape::Volume => level_0(4),
            Shape::Layers => 6,
        },
        base_layer: if shape == Shape::Layers { 2 } else { 0 },
        base_level,
        last_level: base_level + levels - 1,
        kind: shape.kind(),
        ..Texture::of(t_sharp())
    };
    filled(t)
}

/// The image T# `t` names, of other numbers in each texel's channels.
fn filled(t: Texture) -> Image {
    let sides = |base_level| Texture { base_level, ..t }.level_size();
    let count = (t.base_level..=t.last_level).map(|level| sides(level).iter().product::<u32>());
    let [width, height, depth] = t.level_size();
    Image {
        t: t.words(),
        width,
        height,
        depth,
        texels: (0..count.sum())
            .map(|at| std::array::from_fn(|c| unorm8((37 * at + 64 * c as u32) as u8)))
            .collect(),
    }
}

/// `world` over `image` through the S# `s`, `at(l)` in lane `l`'s v0 to v3.
fn shaped_world(image: &Image, s: [u32; 4], at: impl Fn(usize) -> [u32; 4]) -> Wave64 {
    let mut wave = world(!0, |_| [0; 2]);
    wave.memory.dwords[..8].copy_from_slice(&image.t);
    wave.memory.dwords[8..12].copy_from_slice(&s);
    wave.images = vec![image.clone()];
    for lane in 0..LANES {
        for (reg, held) in (0..).zip(at(lane)) {
            wave.set_vgpr(reg, lane, held);
        }
    }
    wave
}

/// The runs [`check_shapes`] makes: each access of [`SHAPED`] on images of
/// one level and, but for a store, of three.
fn shaped_runs() -> Vec<(Vec<u32>, String, Wave64)> {
    // A texel inside, the last one, and one past each edge, in each of 64
    // ways.
    let edges = |sides: [u32; 3]| {
        move |lane: usize| {
            let along = |axis: usize| {
                let size = sides[axis];
                [size / 2, size - 1, size, u32::MAX][lane >> (2 * axis) & 3]
            };
            [along(0), along(1), along(2), 0]
        }
    };
    let filtered = |shape| {
        move |lane: usize| {
            let [u, v] = between(lane);
            // Layers from before the first to past the last, each halfway
            // between two among them.
            let w = match shape {
                Shape::Layers => (lane * 29 % 24) as f32 * 0.25 - 1.0,
                _ => (lane * 29 % LANES) as f32 * 3.0 / LANES as f32 - 1.0,
            };
            let level = (lane * 5 % 16) as f32 * 0.25 - 0.5;
            [u, v, w.to_bits(), level.to_bits()]
        }
    };
    let mut runs = Vec::new();
    for (shape, access) in &SHAPED {
        let mut run = |sampler: &str, levels: u32, name: &str, world| {
            let name = format!("{}, {sampler}, {levels} levels, {name}", access.name);
            runs.push((access.program(), name, world));
        };
        let samplers = match (access.samples(), shape) {
            (false, _) => &SHAPED_SAMPLERS[..1],
            (true, Shape::Volume) => &SHAPED_SAMPLERS[..],
            (true, _) => &SHAPED_SAMPLERS[..4],
        };
        for &(sampler, s) in samplers {
            for levels in [1, 3] {
                let stores = access.name.contains("store");
                if levels > 1 && (stores || Z_REFUSED.contains(&sampler)) {
                    continue;
                }
                let image = shaped_image(*shape, levels);
                if !access.samples() {
                    let sides = [image.width, image.height, image.depth];
                    run(
                        sampler,
                        levels,
                        "edges",
                        shaped_world(&image, s, edges(sides)),
                    );
                    if stores {
                        let row = |lane| [lane as u32 % image.width, 0, 0, 0];
                        run(sampler, levels, ROW, shaped_world(&image, s, row));
                    }
                    continue;
                }
                let between = shaped_world(&image, s, filtered(*shape));
                run(sampler, levels, "between", between.clone());
                let mut none = between.clone();
                none.images.clear();
                run(sampler, levels, "no image", none);
                // Whichever coordinate each is.
                for reg in 0..shape.coordinates() as u8 {
                    let mut nan = between.clone();
                    nan.set_vgpr(reg, LANES - 1, f32::NAN.to_bits());
                    run(sampler, levels, &format!("{NAN_IN}{reg}"), nan);
                }
            }
        }
    }
    // One texel of an infinity: blended with the one before it along x alone,
    // which a blend with a second row would make no number, and with no blend
    // in a 3D image, where one with the next slice would.
    for (n, sampler) in [(2, 1), (6, 2)] {
        let (shape, access) = &SHAPED[n];
        let (sampler, s) = SHAPED_SAMPLERS[sampler];
        let mut image = shaped_image(*shape, 1);
        let mut texels = image.texels.to_vec();
        texels[2] = [f32::INFINITY.to_bits(); CHANNELS];
        image.texels = texels.into();
        let u = (2.25 / WIDTH as f32).to_bits();
        let world = shaped_world(&image, s, |_| [u, 0, 0, 0]);
        let name = format!("{}, {sampler}, an infinity", access.name);
        runs.push((access.program(), name, world));
    }
    runs
}

/// What the names of the worlds of [`cube_runs`] have, and of those in which a
/// lane samples off the cubes' faces.
const CUBES: &str = "two cubes";
const OFF_FACES: &str = "off their faces";

/// The runs [`check_cubes`] makes: each read of an array through the T# of two
/// cubes, of one level and of three, by lanes all over their faces, and with
/// one lane past each edge of them.
fn cube_runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let accesses = SHAPED.iter().chain(&ADDRESSED).chain(&COMPARES);
    let of_layers = accesses.filter(|(shape, _)| *shape == Shape::Layers);
    let mut runs = Vec::new();
    for (_, access) in of_layers.filter(|(_, access)| !access.name.contains("store")) {
        let compares = access.name.contains("_c_");
        let mut run = |levels: u32, name: &str, world| {
            let name = format!("{}, {CUBES}, {levels} levels, {name}", access.name);
            runs.push((access.program(), name, world));
        };
        for levels in [1, 3] {
            let t = Texture {
                depth: 2 + 12,
                kind: IMG_CUBE,
                ..Texture::of(shaped_image(Shape::Layers, levels).t)
            };
            let image = filled(Texture {
                format: if compares {
                    COMPARED_FORMATS[1]
                } else {
                    t.format
                },
                ..t
            });
            if !access.samples() {
                // The last is a level, of a load that reads one.
                let at = |lane| [lane % 5, lane / 5 % 3, lane % 13, lane % 4].map(|n| n as u32);
                run(levels, "loaded", addressed(access, &image, [0; 4], at));
                continue;
            }
            // Both ends of a face among them, and a third a little off a whole
            // number; then a level or a reference.
            let on_faces = |lane: usize| {
                let across = |step: usize| 1.0 + (lane * step % 65) as f32 / 64.0;
                let face = (lane / 6 % 2 * 8 + lane % 6) as f32 + (lane % 3) as f32 * 0.25 - 0.25;
                [across(37), across(23), face, (lane * 5 % 8) as f32 * 0.25]
            };
            for (sampler, [clamps, limits, filters, last]) in &SHAPED_SAMPLERS[..3] {
                let less = DEPTH_COMPARE_LESS << 12;
                let clamps = clamps | if compares { less } else { 0 };
                let s = [clamps, *limits, *filters, *last];
                let world = |place: &dyn Fn(usize) -> [f32; 4]| {
                    addressed(access, &image, s, |lane| place(lane).map(f32::to_bits))
                };
                run(levels, sampler, world(&on_faces));
                if levels > 1 || access.derives() || *sampler != SHAPED_SAMPLERS[0].0 {
                    continue;
                }
                // The nearest to each end, of a single float or of a half one.
                let [before, past] = match access.name.ends_with(" a16") {
                    true => [0x3f7f_e000, 0x4000_2000],
                    false => [0x3f7f_ffff, 0x4000_0001],
                };
                for (axis, off) in [
                    (0, f32::from_bits(before)),
                    (1, f32::from_bits(past)),
                    (0, -1.5),
                    (1, f32::NAN),
                    (2, 6.0),
                    (2, 15.0),
                    (2, 16.0),
                    (2, -0.75),
                    (2, f32::INFINITY),
                    (2, f32::NAN),
                ] {
                    let one_off = |lane| {
                        let mut place = on_faces(lane);
                        if lane == LANES - 1 {
                            place[axis] = off;
                        }
                        place
                    };
                    run(
                        levels,
                        &format!("{sampler}, {OFF_FACES}: {off} in coordinate {axis}"),
                        world(&one_off),
                    );
                }
            }
        }
    }
    runs
}

/// The name of a store's world in which each quad's lanes are at texels of
/// their own, inside the image.
const ROW: &str = "a row";

/// What the names of the worlds of a sample with a NaN in a coordinate have,
/// before its VGPR.
const NAN_IN: &str = "a NaN in v";

/// As [`check_images`], of the shapes other than 2D ([`shaped_runs`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_shapes(wave: Wave, run: &mut Run) {
    check_runs(shaped_runs(), wave, run);
}

/// As [`check_images`], of the reads of cubes ([`cube_runs`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_cubes(wave: Wave, run: &mut Run) {
    check_runs(cube_runs(), wave, run);
}

/// The depth compares, as [`SHAPED`]: each with its reference in v3.
pub const COMPARES: [(Shape, Access); 3] = [
    (
        Shape::Plane,
        Access {
            name: "image_sample_c_lz v4, [v3, v0, v1] dmask:0x1",
            words: &[0xf0bc_010a, 0x0082_0403, 0x0000_0100],
        },
    ),
    (
        Shape::Layers,
        Access {
            name: "image_sample_c_lz v4, [v3, v0, v1, v2] dmask:0x1 2D_ARRAY",
            words: &[0xf0bc_012a, 0x0082_0403, 0x0002_0100],
        },
    ),
    (
        Shape::Plane,
        Access {
            name: "image_sample_c_lz v4, [v3, v0, v1] dmask:0x1 d16",
            words: &[0xf0bc_010a, 0x8082_0403, 0x0000_0100],
        },
    ),
];

/// Eight depths an image of `format` holds, and eight references: for the
/// float format the same numbers of every kind, and for 16_UNORM steps, with
/// numbers beside them, past each end and none.
fn depths(format: u32) -> [[f32; 8]; 2] {
    if format != FORMAT_16_UNORM {
        let inf = f32::INFINITY;
        return [[0.25, 0.5, -0.0, 1e-40, f32::NAN, inf, 1.5, -2.0]; 2];
    }
    let steps = |of: [f32; 8]| of.map(|step| step / f32::from(u16::MAX));
    let held = [0.0, 1.0, 100.0, 101.0, 32768.0, 40000.0, 65534.0, 65535.0];
    let beside = [-7.0, 0.4, 99.6, 100.5, 32768.4, f32::NAN, 65534.4, 131070.0];
    [steps(held), steps(beside)]
}

/// What the name of each of [`compare_runs`] that is refused ends with.
pub const REFUSED: &str = "refused";

/// The runs [`check_compares`] makes: each access of [`COMPARES`] on images of
/// each format, through each compare, with each of the depths against each
/// reference and blends of them; then, through one, what is refused.
pub fn compare_runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let mut runs = Vec::new();
    for ((shape, access), format) in COMPARES
        .iter()
        .flat_map(|access| COMPARED_FORMATS.map(|format| (access, format)))
    {
        let [held, references] = depths(format).map(|of| of.map(f32::to_bits));
        // Every channel but the one compared holds a number past them.
        let image = |levels| {
            let image = shaped_image(*shape, levels);
            let t = Texture {
                format,
                dst_sel: [SEL_X, SEL_0, SEL_0, SEL_1],
                ..Texture::of(image.t)
            };
            let far = 9.0f32.to_bits();
            let texels = (0..image.texels.len()).map(|n| [held[n % held.len()], far, far, far]);
            Image {
                t: t.words(),
                texels: texels.collect(),
                ..image
            }
        };
        let mut run = |name: &str, world| {
            let name = format!("{}, format {format}, {name}", access.name);
            runs.push((access.program(), name, world));
        };
        // Each depth with each reference, a lane each, in the second layer.
        let pairs = |lane: usize| {
            let (texel, reference) = (lane as u32 % 8, references[lane / 8]);
            let middle = |at: u32, size: u32| ((at as f32 + 0.5) / size as f32).to_bits();
            let [u, v] = [middle(texel % WIDTH, WIDTH), middle(texel / WIDTH, HEIGHT)];
            [u, v, 1.0f32.to_bits(), reference]
        };
        let blends = |lane: usize| {
            let [u, v] = between(lane);
            let w = (lane * 29 % 24) as f32 * 0.25 - 1.0;
            [u, v, w.to_bits(), references[lane * 5 % 8]]
        };
        let s = |func: u32| sampler([TEX_WRAP, TEX_CLAMP_LAST_TEXEL], BILINEAR, func << 12);
        for func in 0..8 {
            let point = sampler(CLAMPED, [XY_FILTER_POINT; 2], func << 12);
            let world = shaped_world(&image(1), point, pairs);
            run(&format!("compare {func}, each pair"), world);
            let world = shaped_world(&image(1), s(func), blends);
            run(&format!("compare {func}, blends"), world);
        }

        let less_equal = s(DEPTH_COMPARE_LESS | DEPTH_COMPARE_EQUAL);
        let several = shaped_world(&image(3), less_equal, blends);
        run("several levels", several.clone());
        let mut refused = |name: &str, world| run(&format!("{name}, {REFUSED}"), world);
        let mut moved = several;
        moved.memory.dwords[9] |= 1;
        refused("a least level", moved);
        let world = shaped_world(&image(1), less_equal, blends);
        for (name, bits) in [("a clamp not run", 1), ("a field not run", 1 << 27)] {
            let mut world = world.clone();
            world.memory.dwords[8] |= bits;
            refused(name, world);
        }
        let mut none = world.clone();
        none.images.clear();
        refused("no image", none);
        for (name, reg) in [("a NaN coordinate", 1), ("a NaN layer", 2)] {
            if reg == 1 || *shape == Shape::Layers {
                let mut nan = world.clone();
                nan.set_vgpr(reg, LANES - 1, f32::NAN.to_bits());
                refused(name, nan);
            }
        }
        let other = |change: &dyn Fn(&mut Texture)| {
            let mut image = image(1);
            let mut t = Texture::of(image.t);
            change(&mut t);
            image.t = t.words();
            shaped_world(&image, less_equal, blends)
        };
        let color = other(&|t| t.format = FORMAT_8_8_8_8_UNORM);
        refused("a format not compared", color);
        refused("another first select", other(&|t| t.dst_sel[0] = SEL_X + 1));
    }
    runs
}

/// As [`check_images`], of the depth compares ([`compare_runs`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_compares(wave: Wave, run: &mut Run) {
    check_runs(compare_runs(), wave, run);
}

/// Whether `program` samples in some quad of `world` ([`quad::of`]) for the
/// quad's footprint, which its lanes alone do not have.
fn samples_by_quad(program: &[u32], world: &Wave64) -> bool {
    let stops = |mut wave: Wave64| {
        let ran = interpreted(&mut wave, program, None);
        matches!(ran, Err(Error::Refused { refusal, .. }) if refusal == LOD_FROM_QUAD)
    };
    quad::of(world).into_iter().any(|quad| {
        let alone = (0..QUAD_LANES).any(|lane| stops(quad.alone(lane)));
        alone && !stops(quad)
    })
}

/// What runs a lowered shader for [`check_runs`]: on the states of some waves
/// with the memory, the launch block and the images of [`named`]. It gives
/// the states back and the texels of each image stored to.
#[cfg_attr(not(windows), allow(dead_code))]
pub type Run<'a> = dyn FnMut(
        &Lowered,
        &[u32],
        &[u32],
        &[u32],
        usize,
        &[Option<&Image>],
    ) -> (Vec<u32>, Vec<Vec<[u32; CHANNELS]>>)
    + 'a;

/// Checks each of [`runs`] as [`check_runs`] does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_images(wave: Wave, run: &mut Run) {
    check_runs(runs(), wave, run);
}

/// Checks each of `runs` through `run` in waves of size `wave`, and on some of
/// its world's lanes each alone in a wave with no writable memory, as a
/// pixel's or vertex's is, and, for a sample that asks for a footprint or is
/// given a NaN level, on some of its quads.
#[cfg_attr(not(windows), allow(dead_code))]
fn check_runs(runs: Vec<(Vec<u32>, String, Wave64)>, wave: Wave, run: &mut Run) {
    let waves = runs.into_iter().flat_map(|(program, name, world)| {
        let waves = waves_of(&world, wave).into_iter().enumerate();
        waves.map(move |(n, wave)| (program.clone(), format!("{name}, wave {n}"), wave))
    });
    let lane = LaneLaunch {
        wave,
        ..LaneLaunch::default()
    };
    for (program, name, world) in waves {
        let mut compare =
            |lowered: &Lowered, waves: &[Wave64]| compared(lowered, &program, waves, run);
        let whole = lower_compute_sized(&program, wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        let left = compare(&whole, std::slice::from_ref(&world));
        let want = texels_left(&whole, &program, &world);
        assert_eq!(left, want, "{name}: the images");

        let mut lanes = ALONE.map(|lane| world.alone(lane));
        lanes.iter_mut().for_each(|wave| wave.writable = false);
        compare(&lower_lane_with(&program, STEP_LIMIT, lane), &lanes);
        if samples_by_quad(&program, &world) || name.contains(NAN_LEVEL) {
            let launch = LaneLaunch {
                wave,
                ..QUADS_LAUNCH
            };
            let quad_form = lower_quad(&program, STEP_LIMIT, launch);
            compare(&quad_form, &quad::of(&world));
        }
    }
}

/// Checks `program`, `lowered` for them, through `run` on `waves`, which are
/// of one world, and gives the texels it left in each image stored to.
#[cfg_attr(not(windows), allow(dead_code))]
fn compared(
    lowered: &Lowered,
    program: &[u32],
    waves: &[Wave64],
    run: &mut Run,
) -> Vec<Vec<[u32; CHANNELS]>> {
    let images = named(lowered, &waves[0]);
    let mut left = Vec::new();
    let mut given = |lowered: &Lowered, before: &[u32], memory: &[u32], launch: &[u32], waves| {
        let (states, texels) = run(lowered, before, memory, launch, waves, &images);
        left = texels;
        states
    };
    let memory = &waves[0].memory;
    let (dwords, region) = (memory_image(memory), Region::of(memory));
    check(lowered, program, waves, &dwords, region, None, &mut given);
    left
}

/// The texels `program` leaves on the interpreter's `wave` in each image
/// `lowered` stores to, as [`compared`] gives them.
#[cfg_attr(not(windows), allow(dead_code))]
fn texels_left(lowered: &Lowered, program: &[u32], wave: &Wave64) -> Vec<Vec<[u32; CHANNELS]>> {
    let mut expected = wave.clone();
    let _ = interpreted(&mut expected, program, None);
    let stored = lowered.images().iter().zip(named(lowered, wave));
    let stored = stored.filter_map(|(image, given)| given.filter(|_| image.stored));
    let left = stored.map(|given| {
        let image = expected.images.iter().find(|image| image.t == given.t);
        image.expect("as given").texels.to_vec()
    });
    left.collect()
}

/// The side of [`square`]'s image, a texel for each lane of four waves.
#[cfg_attr(not(windows), allow(dead_code))]
const SIDE: u32 = 16;

/// An image of `texels`, for `t` at [`SIDE`] by [`SIDE`], and the waves
/// whose lanes each name one of them in turn.
#[cfg_attr(not(windows), allow(dead_code))]
fn square(t: Texture, texels: Vec<[u32; CHANNELS]>) -> (Image, Vec<Wave64>) {
    let t = Texture {
        width: SIDE,
        height: SIDE,
        ..t
    }
    .words();
    let image = Image {
        t,
        width: SIDE,
        height: SIDE,
        depth: 1,
        texels: texels.into(),
    };
    let waves = (0..4).map(|w| {
        let mut wave = world(!0, |lane| {
            let n = (w * LANES + lane) as u32;
            [n % SIDE, n / SIDE]
        });
        wave.memory.dwords[..8].copy_from_slice(&t);
        wave.images = vec![image.clone()];
        wave
    });
    let waves = waves.collect();
    (image, waves)
}

/// Every step of an 8-bit UNORM channel, each texel `(n, 255 - n, n ^ 85,
/// 255)`, and the waves that load them, a texel a lane.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn every_step() -> (Image, Vec<Wave64>) {
    let texels = (0..=u8::MAX).map(|n| [n, 255 - n, n ^ 85, 255].map(unorm8));
    square(Texture::of(t_sharp()), texels.collect())
}

/// An image of zeros in `format`, one of `channels` channels, and the waves
/// that store to each of its texels: numbers on each side of what each
/// format holds, both its ends, and no numbers.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn every_store(format: u32, channels: usize) -> (Image, Vec<Wave64>) {
    let dst_sel = std::array::from_fn(|c| match c {
        _ if c < channels => SEL_X + c as u32,
        3 => SEL_1,
        _ => SEL_0,
    });
    let t = Texture {
        format,
        dst_sel,
        ..Texture::of(t_sharp())
    };
    let (image, mut waves) = square(t, vec![[0; CHANNELS]; (SIDE * SIDE) as usize]);
    let given = |n: u32| match n {
        // Whole numbers of each length up to 32 bits.
        _ if INTEGER_FORMATS.contains(&format) => n.wrapping_mul(0x0101_0101) >> (n % 4 * 8),
        0..16 => DATA[n as usize].to_bits(),
        // Each power of two from 2^-27 to 2^20, and a little above it.
        16..112 => ((100 + (n - 16) / 2) << 23) | ((n & 1) * 0x2_9a51),
        // The largest small floats and what is past them.
        112..120 => [
            0x477f_dfff,
            0x477f_e000,
            0x477f_ffff,
            0x4780_0000,
            0x477b_ffff,
            0x477d_ffff,
            0x7f7f_ffff,
            0x3880_0000,
        ][n as usize - 112],
        // Numbers of all kinds below 2.
        _ => (n.wrapping_mul(0x9e37_79b9) >> 2) | (n & 2) << 30,
    };
    for (w, wave) in waves.iter_mut().enumerate() {
        for (lane, channel) in (0..LANES).flat_map(|lane| (0..4).map(move |c| (lane, c))) {
            let n = (w * LANES + lane) as u32;
            // Another number in each channel, all in each.
            let value = given((n + 67 * channel) % (SIDE * SIDE));
            wave.set_vgpr(4 + channel as u8, lane, value);
        }
    }
    (image, waves)
}

/// The byte offset the drawn pixels load their T# at from the address in s0;
/// their S# is after it.
pub const T_OFFSET: u32 = 0x20;
/// The base level in texels of the image the drawn pixels sample.
pub const IMAGE_SIZE: (u32, u32) = (64, 32);
/// The last level of that image of several, a texel each way.
pub const LAST_LEVEL: u32 = 6;
/// The T# they load: a 2D image of levels 0 to `last_level`, the
/// identity selects. Only its words matter to the draw: the host checked the
/// image it binds against them.
pub fn sampled_t(last_level: u32) -> Texture {
    Texture {
        base: 0x40_0000_0000,
        format: FORMAT_8_8_8_8_UNORM,
        width: IMAGE_SIZE.0,
        height: IMAGE_SIZE.1,
        depth: 1,
        base_layer: 0,
        dst_sel: [0, 1, 2, 3].map(|c| SEL_X + c),
        base_level: 0,
        last_level,
        sw_mode: 0,
        kind: IMG_2D,
    }
}

/// The texels of each level of `t`, row by row: numbers of 24 bits, no two
/// near ones alike, so a blend rounds at each step and a wrong texel shows.
pub fn sampled_texels(t: &Texture) -> Vec<Vec<[u32; CHANNELS]>> {
    let mut n = 0u32;
    let mut number = || {
        n += 1;
        ((n.wrapping_mul(0x9e37_79b9) >> 8) as f32).to_bits()
    };
    (0..=t.last_level)
        .map(|base_level| Texture { base_level, ..*t }.level_size())
        .map(|[width, height, _]| {
            let texels = 0..width * height;
            texels.map(|_| std::array::from_fn(|_| number())).collect()
        })
        .collect()
}

/// The title's S#: 4 taps at most, aniso bilinear, its levels blended.
pub const TITLE_SAMPLER: [u32; 4] = [0x400, 0x00c0_0000, 0x18f0_0000, 0];

/// The image of T# `t` whose levels are `texels` ([`sampled_texels`]).
pub fn sampled_image(t: &Texture, texels: &[Vec<[u32; CHANNELS]>]) -> Image {
    let [width, height, depth] = t.level_size();
    Image {
        t: t.words(),
        width,
        height,
        depth,
        texels: texels.concat().into(),
    }
}

#[test]
fn an_access_of_several_levels_reads_the_base_level_or_stops() {
    // What the WARP check compares.
    let sizes = [Wave::Wave64, Wave::Wave32];
    let accesses = ACCESSES.iter();
    for (access, size) in accesses.flat_map(|access| sizes.map(|size| (access, size))) {
        for (sampler, name, world) in level_worlds(access) {
            let at = format!("{}, {sampler}, {name}, {size:?}", access.name);
            let ends = outcomes(&[access.program()], &waves_of(&world, size));
            let ended: Result<(), Refusal> = ends.into_iter().collect();
            let not_run = match access.derives() || access.gives_level() {
                true => ["a second bias", "a mip filter not run"].as_slice(),
                false => &[
                    "half a level up",
                    "a least level",
                    "a bias",
                    "a second bias",
                ],
            };
            let want = if access.name.contains("without unorm") {
                Err(FORM)
            } else if sampler == "a clamp not run" {
                Err(SAMPLER_FORM)
            } else if name == "no image" {
                Err(NOT_GIVEN)
            } else if not_run.contains(&sampler) {
                Err(SAMPLER_FORM)
            } else if access.derives() {
                Err(LOD_FROM_QUAD)
            } else if access.samples() && name == "texels" || name == NAN_LEVEL {
                // The integer -1 is a NaN as a float.
                Err(NAN)
            } else {
                Ok(())
            };
            assert_eq!(ended, want, "{at}");
        }
    }
}

#[test]
fn the_samples_checked_in_a_quad_are_those_that_ask_for_its_footprint() {
    let runs = runs().into_iter();
    let by_quad = runs.filter(|(program, _, world)| samples_by_quad(program, world));
    let names: Vec<String> = by_quad.map(|(_, name, _)| name).collect();
    let derives: Vec<_> = ACCESSES.iter().filter(|access| access.derives()).collect();
    assert_eq!(derives.len(), 2);
    for name in &names {
        let of = |sample: &&Access| name.starts_with(sample.name);
        assert!(derives.iter().any(of), "{name}");
    }
    for sample in derives {
        for through in [
            "anisotropic, between texels",
            "anisotropic, some lanes between",
        ] {
            let of = |name: &String| name.starts_with(sample.name) && name.ends_with(through);
            assert!(names.iter().any(of), "{names:#?}");
        }
        // The levels are those the footprint asks for, where the S# lets them
        // be.
        let sampled = |through: &str| {
            let worlds = level_worlds(sample).into_iter();
            let mut of = worlds.filter(|(s, name, _)| (*s, *name) == (through, "between texels"));
            let (.., world) = of.next().expect(through);
            assert!(samples_by_quad(&sample.program(), &world), "{through}");
            quad::of(&world).map(|mut quad| {
                interpreted(&mut quad, &sample.program(), None).unwrap();
                quad.vgpr(4, 0)
            })
        };
        assert_ne!(sampled("the level kept"), sampled("the footprint's levels"));
    }
}

#[test]
fn an_access_of_another_shape_runs_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    let mut ran = 0;
    for (program, name, world) in shaped_runs() {
        for size in [Wave::Wave64, Wave::Wave32] {
            let ends = outcomes(std::slice::from_ref(&program), &waves_of(&world, size));
            let ended: Result<(), Refusal> = ends.into_iter().collect();
            let refused_for_z =
                name.contains("3D") && Z_REFUSED.iter().any(|sampler| name.contains(sampler));
            let want = if refused_for_z {
                Err(SAMPLER_FORM)
            } else if name.ends_with("no image") {
                Err(NOT_GIVEN)
            } else if derives(&name) && name.contains("3 levels") {
                Err(LOD_FROM_QUAD)
            } else if name.contains(NAN_IN) {
                Err(NAN)
            } else {
                ran += 1;
                Ok(())
            };
            assert_eq!(ended, want, "{name}, {size:?}");
        }
    }
    assert!(ran > 100, "{ran}");
}

#[test]
fn a_read_of_cubes_runs_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    let mut ran = 0;
    for (program, name, world) in cube_runs() {
        for size in [Wave::Wave64, Wave::Wave32] {
            let ends = outcomes(std::slice::from_ref(&program), &waves_of(&world, size));
            let ended: Result<(), Refusal> = ends.into_iter().collect();
            let want = if derives(&name) {
                Err(TEXTURE_FORM)
            } else if name.contains(OFF_FACES) {
                Err(CUBE_COORDINATE)
            } else {
                ran += 1;
                Ok(())
            };
            assert_eq!(ended, want, "{name}, {size:?}");
        }
    }
    assert!(ran >= 52, "{ran}");
}
