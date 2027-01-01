//! Image accesses (docs/shader-draw-form.md §11.10): each loads its T#
//! from the worlds' memory and runs over the image the world is given,
//! a texture on the GPU. Encodings by llvm-mc (gfx1030, wave64).

use super::{check, interpreted, memory, ALONE, ENDPGM, STEP_LIMIT};
use anaconda_shader::{lower_compute, lower_lane, memory_image, Lowered, Region};
use anaconda_wave::fetch::unorm8;
use anaconda_wave::image::{
    Image, Texture, CHANNELS, FORMAT_8_8_8_8_UNORM, IMG_2D, SEL_0, SEL_1, SEL_X,
    TEX_CLAMP_LAST_TEXEL, TEX_WRAP, XY_FILTER_ANISO_BILINEAR,
};
use anaconda_wave::{Error, Refusal, Wave64, LANES};
use std::sync::Arc;

/// The image's size in texels: no side is the other's, nor a power of two
/// both ways.
const WIDTH: u32 = 5;
const HEIGHT: u32 = 3;

/// `SQ_TEX_XY_FILTER_BILINEAR`, in the magnified and minified fields of an
/// S#'s word 2.
const BILINEAR: u32 = 1 << 20 | 1 << 22;
const ANISO_BILINEAR: u32 = XY_FILTER_ANISO_BILINEAR << 20 | XY_FILTER_ANISO_BILINEAR << 22;
/// An S#'s word 0 for clamps `x` and `y`.
const fn clamps(x: u32, y: u32) -> u32 {
    x | y << 3
}
/// `MAX_ANISO_RATIO` 4, 16 taps at most.
const ANISO_16: u32 = 4 << 9;

/// An access and the S# words 0 and 2 it is given.
pub struct Access {
    pub name: &'static str,
    words: &'static [u32],
    sampler: [u32; 2],
}

/// The accesses, in the plain form and with each address in a VGPR of its
/// own ([v0, v2]). Each reads its T# in s[8:15] and, if any, its S# in
/// s[16:19].
pub const ACCESSES: [Access; 11] = [
    Access {
        name: "image_load v[4:7], v[0:1] dmask:0xf unorm",
        words: &[0xf000_1f08, 0x0002_0400],
        sampler: [0, 0],
    },
    Access {
        name: "image_load v[4:5], [v0, v2] dmask:0x5 unorm",
        words: &[0xf000_150a, 0x0002_0400, 0x0000_0002],
        sampler: [0, 0],
    },
    Access {
        name: "image_store v[4:7], v[0:1] dmask:0xf unorm",
        words: &[0xf020_1f08, 0x0002_0400],
        sampler: [0, 0],
    },
    Access {
        name: "image_store v[4:5], [v0, v2] dmask:0x9 unorm",
        words: &[0xf020_190a, 0x0002_0400, 0x0000_0002],
        sampler: [0, 0],
    },
    Access {
        name: "image_sample v[4:7], [v0, v2] dmask:0xf",
        words: &[0xf080_0f0a, 0x0082_0400, 0x0000_0002],
        sampler: [clamps(TEX_WRAP, TEX_CLAMP_LAST_TEXEL), BILINEAR],
    },
    Access {
        name: "image_sample_lz v[4:7], v[0:1] dmask:0xf, clamped",
        words: &[0xf09c_0f08, 0x0082_0400],
        sampler: [clamps(TEX_CLAMP_LAST_TEXEL, TEX_CLAMP_LAST_TEXEL), BILINEAR],
    },
    Access {
        name: "image_sample_lz v[4:5], [v0, v2] dmask:0x6, wrapped, anisotropic",
        words: &[0xf09c_060a, 0x0082_0400, 0x0000_0002],
        sampler: [clamps(TEX_WRAP, TEX_WRAP) | ANISO_16, ANISO_BILINEAR],
    },
    Access {
        name: "image_gather4_lz v[4:7], v[0:1] dmask:0x1, clamped",
        words: &[0xf11c_0108, 0x0082_0400],
        sampler: [clamps(TEX_CLAMP_LAST_TEXEL, TEX_CLAMP_LAST_TEXEL), BILINEAR],
    },
    Access {
        name: "image_gather4_lz v[4:7], [v0, v2] dmask:0x4, wrapped down, one filter of each kind",
        words: &[0xf11c_040a, 0x0082_0400, 0x0000_0002],
        sampler: [
            clamps(TEX_CLAMP_LAST_TEXEL, TEX_WRAP) | ANISO_16,
            XY_FILTER_ANISO_BILINEAR << 20,
        ],
    },
    Access {
        name: "image_sample_lz v[4:7], v[0:1] dmask:0xf, a clamp not run",
        words: &[0xf09c_0f08, 0x0082_0400],
        sampler: [clamps(1, TEX_WRAP), BILINEAR],
    },
    Access {
        name: "image_load v[4:7], v[0:1] dmask:0xf without unorm",
        words: &[0xf000_0f08, 0x0002_0400],
        sampler: [0, 0],
    },
];

impl Access {
    /// Whether its S# wraps the first coordinate.
    pub fn wraps_across(&self) -> bool {
        self.sampler[0] & 7 == TEX_WRAP
    }

    /// The access as a compute program: `s_load_dwordx8 s[8:15], s[0:1],
    /// 0x0` (the T#), the S# into s[16:19], `s_waitcnt lgkmcnt(0)`, the
    /// access, `s_endpgm`.
    pub fn program(&self) -> Vec<u32> {
        let mut program = vec![0xf40c_0200, 0xfa00_0000];
        program.extend([0xbe90_03ff, self.sampler[0], 0xbe91_0380]);
        program.extend([0xbe92_03ff, self.sampler[1], 0xbe93_0380]);
        program.push(0xbf8c_c07f);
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

/// A wave of `exec` with writable memory holding the T# at its start, that
/// address in s[0:1], the image, `at(l)` in lane `l`'s v0 and v1, v1's in
/// v2 too but for a shift to another place, and [`DATA`] in v4 to v7.
fn world(exec: u64, at: impl Fn(usize) -> [u32; 2]) -> Wave64 {
    let mut wave = Wave64::new();
    wave.writable = true;
    wave.exec = exec;
    wave.memory = memory();
    wave.memory.dwords[..8].copy_from_slice(&t_sharp());
    wave.sgprs[0] = wave.memory.base as u32;
    wave.sgprs[1] = (wave.memory.base >> 32) as u32;
    wave.image = Some(image());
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

/// The waves each access is run on, by name.
pub fn worlds() -> Vec<(&'static str, Wave64)> {
    const SOME: u64 = 0x8001_0000_0420_0021;
    let nan_last = |lane: usize| match lane {
        63 => [0.5f32.to_bits(), f32::NAN.to_bits()],
        _ => between(lane),
    };
    let huge = |lane: usize| match lane {
        3 => [1e9f32.to_bits(), 0],
        _ => between(lane),
    };
    let mut none = world(!0, between);
    none.image = None;
    let mut other = world(!0, texels);
    other.memory.dwords[7] ^= 1;
    vec![
        ("texels", world(!0, texels)),
        ("some lanes' texels", world(SOME, texels)),
        ("one texel", world(!0, |_| [3, 2])),
        ("between texels", world(!0, between)),
        ("some lanes between", world(SOME, between)),
        ("no lane", world(0, nan_last)),
        ("a NaN coordinate", world(!0, nan_last)),
        ("one past the snap", world(!0, huge)),
        ("no image", none),
        ("another image's T#", other),
    ]
}

/// How the interpreter ends each access on each world.
pub fn outcomes() -> Vec<(&'static str, &'static str, Result<(), Refusal>)> {
    let mut outcomes = Vec::new();
    for access in &ACCESSES {
        for (name, mut wave) in worlds() {
            let ended = match interpreted(&mut wave, &access.program(), None) {
                Ok(_) => Ok(()),
                Err(Error::Refused { refusal, .. }) => Err(refusal),
                Err(other) => panic!("{other}"),
            };
            outcomes.push((access.name, name, ended));
        }
    }
    outcomes
}

/// Checks each access on each world, and on some of its lanes each alone in
/// a wave with no writable memory, as a pixel's or vertex's is: `run` runs
/// the lowered shader on the states of some waves with the memory, the
/// launch block and the image given, and gives the states and the image's
/// texels back.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_images(
    mut run: impl FnMut(
        &Lowered,
        &[u32],
        &[u32],
        &[u32],
        usize,
        &Image,
    ) -> (Vec<u32>, Vec<[u32; CHANNELS]>),
) {
    for access in &ACCESSES {
        let program = access.program();
        let whole = lower_compute(&program, STEP_LIMIT);
        let lane_form = lower_lane(&program, STEP_LIMIT);
        for (name, world) in worlds() {
            let bound = world.image.clone().unwrap_or_else(image);
            let mut compare = |lowered: &Lowered, waves: &[Wave64]| {
                let mut left = Arc::clone(&bound.texels);
                let mut given =
                    |lowered: &Lowered, before: &[u32], memory: &[u32], launch: &[u32], waves| {
                        let (states, texels) = run(lowered, before, memory, launch, waves, &bound);
                        left = texels.into();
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
            let left = compare(&whole, std::slice::from_ref(&world));
            let mut expected = world.clone();
            let _ = interpreted(&mut expected, &program, None);
            let want = expected
                .image
                .map_or_else(|| image().texels, |image| image.texels);
            assert_eq!(left, want, "{}, {name}: the image", access.name);

            let mut lanes = ALONE.map(|lane| world.alone(lane));
            lanes.iter_mut().for_each(|wave| wave.writable = false);
            compare(&lane_form, &lanes);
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
        wave.image = Some(image.clone());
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
