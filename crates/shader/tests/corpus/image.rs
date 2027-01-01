//! Image accesses (docs/shader-draw-form.md §11.10): each loads its T#
//! and its S# from the worlds' memory and runs over the images the world
//! is given, textures on the GPU, in waves of 64 lanes and of 32.
//! Encodings by llvm-mc (gfx1030, the same for both).

use super::{check, interpreted, memory, quad, ALONE, ENDPGM, QUADS_LAUNCH, STEP_LIMIT};
use anaconda_rdna::Wave;
use anaconda_shader::{
    lower_compute_sized, lower_lane_with, lower_quad, memory_image, LaneLaunch, Lowered, Region,
    COMPUTE_REGIONS_FIRST,
};
use anaconda_wave::fetch::unorm8;
use anaconda_wave::float::NAN;
use anaconda_wave::image::{
    Image, Texture, CHANNELS, FORM, FORMAT_8_8_8_8_UNORM, IMG_2D, MIP_FILTER_LINEAR, NOT_GIVEN,
    SAMPLER_FORM, SEL_0, SEL_1, SEL_X, TEX_CLAMP_LAST_TEXEL, TEX_WRAP, XY_FILTER_ANISO_BILINEAR,
    XY_FILTER_BILINEAR, XY_FILTER_POINT,
};
use anaconda_wave::launch::LOD_FROM_QUAD;
use anaconda_wave::{Error, Wave64, LANES, QUAD_LANES};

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

impl Access {
    /// Whether it reads an S#.
    pub fn samples(&self) -> bool {
        self.name.contains("sample") || self.name.contains("gather")
    }

    /// Whether its lanes' footprint chooses its levels and taps.
    pub fn derives(&self) -> bool {
        self.name.contains("image_sample ") || self.name.contains("image_sample_b ")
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
        .map(|(width, height)| width * height)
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

/// Of each image `lowered`'s accesses name, in order, the one `wave` is
/// given for the T# at its place in the wave's memory; with none, the one
/// in its turn, whose words the access then finds to be others.
pub fn named<'a>(lowered: &Lowered, wave: &'a Wave64) -> Vec<Option<&'a Image>> {
    let places = lowered.images().iter().enumerate();
    let image = places.map(|(n, image)| {
        let site = image.site;
        let sgpr = usize::from(site.sgpr);
        let high = if site.paired { wave.sgprs[sgpr + 1] } else { 0 };
        let table = u64::from(wave.sgprs[sgpr]) | u64::from(high) << 32;
        let at = (table + u64::from(site.offset) - wave.memory.base) as usize / 4;
        let words = &wave.memory.dwords[at..at + 8];
        let given = wave.images.iter().find(|image| image.t == words);
        given.or(wave.images.get(n))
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
/// world, those of [`level_worlds`] too, and [`SEVERAL`] on its own.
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
    runs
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

/// Checks each of [`runs`] in waves of size `wave`, and on some of its
/// world's lanes each alone in a wave with no writable memory, as a pixel's
/// or vertex's is, and, for a sample that asks for a footprint or is given a
/// NaN level, on some of its quads: `run` runs the lowered shader on the states of some waves with
/// the memory, the launch block and the images of [`named`], and gives the
/// states back and the texels of each image stored to.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_images(
    wave: Wave,
    mut run: impl FnMut(
        &Lowered,
        &[u32],
        &[u32],
        &[u32],
        usize,
        &[Option<&Image>],
    ) -> (Vec<u32>, Vec<Vec<[u32; CHANNELS]>>),
) {
    let waves = runs().into_iter().flat_map(|(program, name, world)| {
        let waves = waves_of(&world, wave).into_iter().enumerate();
        waves.map(move |(n, wave)| (program.clone(), format!("{name}, wave {n}"), wave))
    });
    let lane = LaneLaunch {
        wave,
        ..LaneLaunch::default()
    };
    for (program, name, world) in waves {
        let mut compare = |lowered: &Lowered, waves: &[Wave64]| {
            let images = named(lowered, &world);
            let mut left = Vec::new();
            let mut given =
                |lowered: &Lowered, before: &[u32], memory: &[u32], launch: &[u32], waves| {
                    let (states, texels) = run(lowered, before, memory, launch, waves, &images);
                    left = texels;
                    states
                };
            check(
                lowered,
                &program,
                waves,
                &memory_image(&world.memory),
                Region::of(&world.memory),
                None,
                &mut given,
            );
            left
        };
        let whole = lower_compute_sized(&program, wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        let left = compare(&whole, std::slice::from_ref(&world));
        let mut expected = world.clone();
        let _ = interpreted(&mut expected, &program, None);
        let stored = whole.images().iter().zip(named(&whole, &world));
        let stored = stored.filter_map(|(image, given)| given.filter(|_| image.stored));
        let want: Vec<&[[u32; CHANNELS]]> = stored
            .map(|given| {
                let image = expected.images.iter().find(|image| image.t == given.t);
                &image.expect("as given").texels[..]
            })
            .collect();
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
        .map(|(width, height)| {
            let texels = 0..width * height;
            texels.map(|_| std::array::from_fn(|_| number())).collect()
        })
        .collect()
}

/// The title's S#: 4 taps at most, aniso bilinear, its levels blended.
pub const TITLE_SAMPLER: [u32; 4] = [0x400, 0x00c0_0000, 0x18f0_0000, 0];

/// The image of T# `t` whose levels are `texels` ([`sampled_texels`]).
pub fn sampled_image(t: &Texture, texels: &[Vec<[u32; CHANNELS]>]) -> Image {
    let (width, height) = t.level_size();
    Image {
        t: t.words(),
        width,
        height,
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
            let run = |mut wave| match interpreted(&mut wave, &access.program(), None) {
                Ok(_) => Ok(()),
                Err(Error::Refused { refusal, .. }) => Err(refusal),
                Err(other) => panic!("{at}: {other}"),
            };
            let ended = waves_of(&world, size).into_iter().try_for_each(run);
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
