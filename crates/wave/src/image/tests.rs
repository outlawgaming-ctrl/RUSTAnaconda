//! Image samples, hand-assembled as in `crate::tests` (llvm-mc, gfx1030,
//! wave64), with T# and S# words built field by field from the bit
//! positions in Mesa's `gfx10-rsrc.json` written out here, so a wrong
//! field constant in the module fails. No game bytes.

use super::*;
use crate::tests::{decoded, program, refusal, Line, ENDPGM, STEP_LIMIT, UNTOUCHED};
use crate::HALF_LANES;
use anaconda_rdna::Wave;

const SAMPLE: Line = (
    "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0800f08, 0x00820400],
);
const SAMPLE_XZ: Line = (
    "image_sample v[4:5], v[0:1], s[8:15], s[16:19] dmask:0x5 dim:SQ_RSRC_IMG_2D",
    &[0xf0800508, 0x00820400],
);

/// The level in v2.
const SAMPLE_L: Line = (
    "image_sample_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0900f08, 0x00820400],
);
/// The bias in v2 as well, where a wave's own coordinates stay in v0 and v1.
const SAMPLE_B: Line = (
    "image_sample_b v[4:7], [v2, v0, v1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0940f0a, 0x00820402, 0x00000100],
);

/// The SGPRs the lines name: T# at s8, S# at s16.
const T_SGPR: usize = 8;
const S_SGPR: usize = 16;
/// The lanes the tests run.
const SOME_LANES: u64 = 1 | 1 << 5 | 1 << 32 | 1 << 63;
/// The test image: 4 by 2 texels.
const WIDTH: u32 = 4;
const HEIGHT: u32 = 2;
/// The T#'s base address.
const BASE: u64 = 0x12_3456_7800;

/// T# words: `BASE`, 8_8_8_8_UNORM (56), `width` by `height`, the given
/// selects (3 bits each from bit 0 of word 3), levels `base`..=`last`
/// (bits 12 and 16 of word 3), 2D (9 at bit 28).
fn t_words(width: u32, height: u32, sel: [u32; 4], levels: (u32, u32), kind: u32) -> [u32; 8] {
    let (w, h) = (width - 1, height - 1);
    let sels = sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9;
    [
        (BASE >> 8) as u32,
        (BASE >> 40) as u32 | 56 << 20 | (w & 3) << 30,
        w >> 2 | h << 14,
        sels | levels.0 << 12 | levels.1 << 16 | kind << 28,
        0,
        0,
        0,
        0,
    ]
}

/// The T# of the test image: selects x, y, z, w; one level.
fn plain_t() -> [u32; 8] {
    t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, 0), 9)
}

/// S# words: `clamp` for x and y (bits 0 and 3), point filters.
fn s_words(clamp: u32) -> [u32; 4] {
    [clamp | clamp << 3, 0, 0, 0]
}

/// Channel `c` of texel (`x`, `y`): 100c + 10y + x, as a float.
fn texel(x: u32, y: u32, c: u32) -> u32 {
    ((100 * c + 10 * y + x) as f32).to_bits()
}

fn image(t: [u32; 8], width: u32, height: u32) -> Image {
    let texels = (0..height)
        .flat_map(|y| (0..width).map(move |x| std::array::from_fn(|c| texel(x, y, c as u32))))
        .collect();
    Image {
        t,
        width,
        height,
        depth: 1,
        texels,
    }
}

/// The test image as the base level of `levels` levels bound for `t`: each
/// texel of the `l`th after it is 1000l more than [`texel`].
fn image_of_levels(t: [u32; 8], levels: u32) -> Image {
    let sizes = [(WIDTH, HEIGHT), (2, 1), (1, 1), (1, 1)];
    let each = sizes
        .into_iter()
        .zip(0..levels)
        .flat_map(|((w, h), level)| {
            let above = move |bits| (f32::from_bits(bits) + 1000.0 * level as f32).to_bits();
            let texels = image(t, w, h).texels;
            texels.iter().map(|t| t.map(above)).collect::<Vec<_>>()
        });
    Image {
        texels: each.collect(),
        ..image(t, WIDTH, HEIGHT)
    }
}

/// `wave` with `image` its one image, and the T# it is bound for.
fn given(mut wave: Wave64, image: Image) -> Wave64 {
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&image.t);
    wave.images = vec![image];
    wave
}

/// A wave of [`SOME_LANES`] with the test image bound for `t`, `t` and
/// `s` in the SGPRs, v4..v7 [`UNTOUCHED`], and lane `l` sampling at
/// `coords(l)`.
fn wave(t: [u32; 8], s: [u32; 4], coords: impl Fn(usize) -> (f32, f32)) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = SOME_LANES;
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
    wave.sgprs[S_SGPR..S_SGPR + 4].copy_from_slice(&s);
    wave.images = vec![image(t, WIDTH, HEIGHT)];
    for lane in 0..LANES {
        let (u, v) = coords(lane);
        wave.set_vgpr(0, lane, u.to_bits());
        wave.set_vgpr(1, lane, v.to_bits());
        for reg in 4..8 {
            wave.set_vgpr(reg, lane, UNTOUCHED);
        }
    }
    wave
}

fn run(wave: &mut Wave64, line: Line) -> Result<u64, crate::Error> {
    wave.run(&program(&[line, ENDPGM]), STEP_LIMIT)
}

/// v4..v7 of every lane.
fn results(wave: &Wave64) -> Vec<u32> {
    (4..8)
        .flat_map(|reg| (0..LANES).map(move |l| wave.vgpr(reg, l)))
        .collect()
}

/// Runs `wave` and checks it is refused with `want` and writes nothing.
fn refused(mut wave: Wave64, line: Line, want: Refusal, case: &str) {
    let before = results(&wave);
    assert_eq!(refusal(run(&mut wave, line)), want, "{case}");
    assert!(results(&wave) == before, "{case}: a refused sample wrote");
}

#[test]
fn texture_fields_decode_at_mesas_bit_positions() {
    // Width less one 0x1006: low 2 bits (2) at word 1 bits 31:30, the rest
    // (0x401) at word 2 bits 11:0. Height less one 0x2abc at word 2 bits
    // 27:14. Depth less one 0x1234 at word 4 bits 12:0, the base layer at
    // bits 28:16.
    let words = [
        0x89ab_cdef,
        0xa5 | 77 << 20 | 2 << 30,
        0x401 | 0x2abc << 14,
        1 | 4 << 3 | 7 << 6 | 6 << 9 | 3 << 12 | 9 << 16 | 0x15 << 20 | 13 << 28,
        0x1234 | 0x1567 << 16,
        0,
        0,
        0,
    ];
    assert_eq!(
        Texture::of(words),
        Texture {
            base: 0xa5_89ab_cdef << 8,
            format: 77,
            width: 0x1007,
            height: 0x2abd,
            depth: 0x1235,
            base_layer: 0x1567,
            dst_sel: [1, 4, 7, 6],
            base_level: 3,
            last_level: 9,
            sw_mode: 0x15,
            kind: 13,
        }
    );
    // No field reads another's bits.
    assert_eq!(
        Texture::of([
            0,
            !(0xff | 0x1ff << 20 | 3 << 30),
            0xf000_3000,
            7 << 25,
            0xe000_e000,
            0,
            0,
            0
        ]),
        Texture {
            base: 0,
            format: 0,
            width: 1,
            height: 1,
            depth: 1,
            base_layer: 0,
            dst_sel: [0; 4],
            base_level: 0,
            last_level: 0,
            sw_mode: 0,
            kind: 0,
        }
    );
    assert_eq!(Texture::of(plain_t()).base, BASE);
    assert_eq!(Texture::of(plain_t()).level_size(), [WIDTH, HEIGHT, 1]);
    let level_2 = Texture::of(t_words(16, 2, [4, 5, 6, 7], (2, 2), 9));
    assert_eq!(level_2.level_size(), [4, 1, 1]);
}

#[test]
fn sampler_fields_decode_at_mesas_bit_positions() {
    let words = [
        3 | 5 << 3
            | 7 << 6
            | 4 << 9
            | 6 << 12
            | 1 << 15
            | 5 << 16
            | 1 << 19
            | 1 << 20
            | 0x2a << 21
            | 1 << 27
            | 2 << 29,
        0x123 | 0xabc << 12,
        0x0102 | 0x15 << 14 | 1 << 20 | 2 << 22 | 1 << 24 | 3 << 26 | 1 << 29,
        2 << 30,
    ];
    assert_eq!(
        Sampler::of(words),
        Sampler {
            clamp: [3, 5, 7],
            mag_filter: 1,
            min_filter: 2,
            z_filter: 1,
            mip_filter: 3,
            max_aniso_ratio: 4,
            aniso_override: true,
            aniso_threshold: 5,
            aniso_bias: 0x2a,
            depth_compare: 6,
            force_unnormalized: true,
            mc_coord_trunc: true,
            trunc_coord: true,
            force_degamma: true,
            filter_mode: 2,
            border_color_type: 2,
            min_lod: 0x123,
            max_lod: 0xabc,
            lod_bias: 0x0102,
            lod_bias_sec: 0x15,
            level_moved: true,
        }
    );
    // LOD_BIAS has a sign, in its top bit, and no other field has.
    for (bits, want) in [
        (1, 1),
        (0x1fff, 8191),
        (0x2000, -8192),
        (0x3f00, -256),
        (0x3fff, -1),
    ] {
        assert_eq!(Sampler::of([0, 0, bits, 0]).lod_bias, want, "{bits:#x}");
    }
    let most = Sampler::of([0, u32::MAX, 0x3f << 14, 0]);
    assert_eq!((most.min_lod, most.max_lod), (0xfff, 0xfff));
    assert_eq!((most.lod_bias, most.lod_bias_sec), (0, 0x3f));
    // The bits between the fields read as none of them.
    let between = [
        !(0x1ff | 7 << 9 | 7 << 12 | 1 << 15 | 7 << 16 | 3 << 19 | 0x3f << 21 | 1 << 27 | 3 << 29),
        !0xff_ffff,
        !(0x3fff | 0x3f << 14 | 0xff << 20 | 1 << 29),
        !(3 << 30),
    ];
    assert_eq!(Sampler::of(between), Sampler::of([0; 4]));
    // MIN_LOD, LOD_BIAS and LOD_BIAS_SEC, each bit of them.
    for (word, bits) in [(1, 0..12), (2, 0..14), (2, 14..20)] {
        for bit in bits {
            let mut words = [0; 4];
            words[word] = 1 << bit;
            assert!(Sampler::of(words).level_moved, "word {word} bit {bit}");
        }
    }
}

#[test]
fn each_texture_refusal_is_at_its_edge() {
    let cases = [
        (
            "1D",
            t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, 0), 8),
            TEXTURE_FORM,
        ),
        (
            "3D",
            t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, 0), 10),
            TEXTURE_FORM,
        ),
        (
            "reserved select 2",
            t_words(WIDTH, HEIGHT, [4, 2, 6, 7], (0, 0), 9),
            TEXTURE_FORM,
        ),
        (
            "reserved select 3",
            t_words(WIDTH, HEIGHT, [4, 5, 6, 3], (0, 0), 9),
            TEXTURE_FORM,
        ),
        (
            "levels 1 to 0",
            t_words(WIDTH * 2, HEIGHT * 2, [4, 5, 6, 7], (1, 0), 9),
            TEXTURE_FORM,
        ),
    ];
    for (case, t, want) in cases {
        refused(
            wave(t, s_words(TEX_WRAP), |_| (0.5, 0.5)),
            SAMPLE,
            want,
            case,
        );
    }
    // Format 57, next to the known 56.
    let mut t = plain_t();
    t[1] = t[1] & !(0x1ff << 20) | 57 << 20;
    refused(
        wave(t, s_words(TEX_WRAP), |_| (0.5, 0.5)),
        SAMPLE,
        TEXTURE_FORM,
        "format 57",
    );

    // One level other than 0 runs, at its size.
    let t = t_words(WIDTH * 2, HEIGHT * 2, [4, 5, 6, 7], (1, 1), 9);
    let mut ok = wave(t, s_words(TEX_WRAP), |_| (0.5, 0.5));
    run(&mut ok, SAMPLE).unwrap();
    assert_eq!(ok.vgpr(4, 0), texel(2, 1, 0));
}

#[test]
fn each_sampler_refusal_is_at_its_edge() {
    let base = s_words(TEX_CLAMP_LAST_TEXEL);
    let with = |word: usize, bits: u32| {
        let mut s = base;
        s[word] |= bits;
        s
    };
    let cases = [
        // Not a pixel's wave: no quads to measure the footprint on.
        (
            "aniso 1",
            [base[0] | 1 << 9, 0, 3 << 20 | 3 << 22, 0],
            launch::LOD_FROM_QUAD,
        ),
        ("mag bilinear", with(2, 1 << 20), launch::LOD_FROM_QUAD),
        ("min bilinear", with(2, 1 << 22), launch::LOD_FROM_QUAD),
        (
            "mag aniso bilinear",
            with(2, 3 << 20),
            launch::LOD_FROM_QUAD,
        ),
        ("mag aniso point", with(2, 2 << 20 | 2 << 22), SAMPLER_FORM),
        ("min aniso point", with(2, 2 << 22), SAMPLER_FORM),
        ("aniso threshold", with(0, 1 << 16), SAMPLER_FORM),
        ("aniso bias", with(0, 1 << 21), SAMPLER_FORM),
        ("unnormalized", with(0, 1 << 15), SAMPLER_FORM),
        ("depth compare less", with(0, 1 << 12), SAMPLER_FORM),
        ("min reduction", with(0, 1 << 29), SAMPLER_FORM),
        ("trunc coord", with(0, 1 << 27), SAMPLER_FORM),
        ("mc coord trunc", with(0, 1 << 19), SAMPLER_FORM),
        ("force degamma", with(0, 1 << 20), SAMPLER_FORM),
        ("clamp x mirror", [1 | 2 << 3, 0, 0, 0], SAMPLER_FORM),
        ("clamp y mirror once", [2 | 3 << 3, 0, 0, 0], SAMPLER_FORM),
    ];
    for (case, s, want) in cases {
        refused(wave(plain_t(), s, |_| (0.5, 0.5)), SAMPLE, want, case);
    }
    // The edges that run: wrap, clamp to the last texel, each axis apart,
    // and the fields a one-level point sample does not look at, a ratio
    // without the filters that ask for it among them.
    for s in [
        s_words(TEX_WRAP),
        base,
        [TEX_WRAP | TEX_CLAMP_LAST_TEXEL << 3, 0, 0, 0],
        with(2, 1 << 26),
        with(0, 1 << 9),
        with(3, 3 << 30),
        with(2, 1 << 20 | 1 << 22),
        with(2, 1 << 20 | 3 << 22),
        with(2, 3 << 20 | 3 << 22 | 3 << 26),
    ] {
        let mut ok = wave(plain_t(), s, |_| (0.5, 0.5));
        run(&mut ok, SAMPLE).unwrap_or_else(|e| panic!("{s:x?}: {e}"));
    }
}

#[test]
fn a_sample_of_an_image_not_given_is_refused() {
    let s = s_words(TEX_WRAP);
    let mut none = wave(plain_t(), s, |_| (0.5, 0.5));
    none.images.clear();
    refused(none, SAMPLE, NOT_GIVEN, "no image");

    // Bound for other T# words: each word compared, the last unread one too.
    for word in [0, 7] {
        let mut other = wave(plain_t(), s, |_| (0.5, 0.5));
        other.images[0].t[word] ^= 1;
        refused(other, SAMPLE, NOT_GIVEN, &format!("word {word} differs"));
    }

    // Not the T#'s size, or texels missing.
    let mut wide = wave(plain_t(), s, |_| (0.5, 0.5));
    wide.images = vec![image(plain_t(), WIDTH + 1, HEIGHT)];
    refused(wide, SAMPLE, NOT_GIVEN, "wider");
    let mut short = wave(plain_t(), s, |_| (0.5, 0.5));
    let texels = &mut short.images[0].texels;
    *texels = texels[1..].into();
    refused(short, SAMPLE, NOT_GIVEN, "a texel short");
}

/// The texel index each `u` gives along the 4-texel width.
fn x_of(clamp: u32, u: f32) -> Result<u32, Refusal> {
    point(u.to_bits(), WIDTH, clamp)
}

#[test]
fn point_clamps_to_the_last_texel() {
    let c = TEX_CLAMP_LAST_TEXEL;
    for x in 0..WIDTH {
        let centre = (x as f32 + 0.5) / WIDTH as f32;
        let left = x as f32 / WIDTH as f32;
        assert_eq!(x_of(c, centre), Ok(x), "centre of {x}");
        assert_eq!(x_of(c, left), Ok(x), "left edge of {x}");
        if x > 0 {
            let below = f32::from_bits(left.to_bits() - 1);
            assert_eq!(x_of(c, below), Ok(x - 1), "just left of {x}");
        }
    }
    for (u, want) in [
        (1.0, 3),
        (1.25, 3),
        (-0.1, 0),
        (-0.0, 0),
        (f32::INFINITY, 3),
        (f32::NEG_INFINITY, 0),
    ] {
        assert_eq!(x_of(c, u), Ok(want), "u {u}");
    }
}

#[test]
fn point_wraps() {
    let w = TEX_WRAP;
    for x in 0..WIDTH {
        let centre = (x as f32 + 0.5) / WIDTH as f32;
        assert_eq!(x_of(w, centre), Ok(x), "centre of {x}");
        assert_eq!(x_of(w, centre + 1.0), Ok(x), "centre of {x}, once round");
        assert_eq!(x_of(w, centre - 2.0), Ok(x), "centre of {x}, twice back");
    }
    for (u, want) in [
        (1.0, 0),
        (-0.125, 3),
        (-0.25, 3),
        (-1e-30, 3),
        (-0.0, 0),
        (2.6, 2),
    ] {
        assert_eq!(x_of(w, u), Ok(want), "u {u}");
    }
    // 2^31 texels and more are refused, as a bilinear sample's are; a
    // denormal is 0, not just below it.
    for u in [f32::INFINITY, f32::NEG_INFINITY, SNAP_LIMIT / 4.0] {
        assert_eq!(x_of(w, u), Err(float::NAN), "u {u}");
    }
    assert_eq!(
        x_of(w, f32::from_bits(SNAP_LIMIT.to_bits() - 1) / 4.0),
        Ok(0)
    );
    assert_eq!(x_of(w, -1e-40), Ok(0));
}

#[test]
fn an_s_sharp_with_any_bit_not_run_is_refused() {
    for bit in (0..u32::BITS).filter(|bit| CLAMP.iter().all(|f| f.1.mask() >> bit & 1 == 0)) {
        let refused = Sampler::of([1 << bit, 0, 0, 0])
            .check(ImageOp::SampleZero, Shape::Plane)
            .is_err();
        assert_eq!(refused, SAMPLER_NOT_RUN >> bit & 1 == 1, "bit {bit}");
    }
}

#[test]
fn an_access_takes_the_image_its_t_sharp_names() {
    // Two images alike but for the address: the second's texels are its own.
    let mut other = image(plain_t(), WIDTH, HEIGHT);
    other.t[0] += 1;
    other.texels = vec![[7; CHANNELS]; other.texels.len()].into();
    let sampled = |t: [u32; 8]| {
        let mut wave = wave(t, s_words(TEX_WRAP), |_| (0.0, 0.0));
        wave.images = vec![image(plain_t(), WIDTH, HEIGHT), other.clone()];
        run(&mut wave, SAMPLE).unwrap();
        wave.vgpr(5, 0)
    };
    assert_eq!(sampled(plain_t()), texel(0, 0, 1));
    assert_eq!(sampled(other.t), 7);
}

#[test]
fn a_sample_writes_each_active_lanes_texel() {
    // Lane l samples texel (l % 4, l / 4 % 2), y wrapping and x clamped.
    let coords = |lane: usize| {
        let (x, y) = (lane % 4, lane / 4 % 2);
        ((x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 2.0 + 3.0)
    };
    let s = [TEX_CLAMP_LAST_TEXEL | TEX_WRAP << 3, 0, 0, 0];
    let mut wave = wave(plain_t(), s, coords);
    let before = wave.clone();
    run(&mut wave, SAMPLE).unwrap();
    for lane in 0..LANES {
        let (x, y) = ((lane % 4) as u32, (lane / 4 % 2) as u32);
        for c in 0..4 {
            let want = if SOME_LANES >> lane & 1 == 1 {
                texel(x, y, c)
            } else {
                UNTOUCHED
            };
            assert_eq!(wave.vgpr(4 + c as u8, lane), want, "lane {lane} v{}", 4 + c);
        }
    }
    // A lane run alone samples the same image.
    let mut alone = before.alone(63);
    run(&mut alone, SAMPLE).unwrap();
    assert_eq!(alone.vgpr(7, 0), wave.vgpr(7, 63));
}

#[test]
fn the_selects_then_dmask_pick_the_channels_written() {
    // x from w, y 0, z 1, w from x.
    let t = t_words(WIDTH, HEIGHT, [7, 0, 1, 4], (0, 0), 9);
    let at = |_| (0.6, 0.6);
    let mut all = wave(t, s_words(TEX_WRAP), at);
    run(&mut all, SAMPLE).unwrap();
    let got: Vec<u32> = (4..8).map(|reg| all.vgpr(reg, 5)).collect();
    assert_eq!(got, [texel(2, 1, 3), 0, 1.0f32.to_bits(), texel(2, 1, 0)]);

    // dmask 0x5: channels x and z, into v4 and v5; v6 and v7 kept.
    let mut xz = wave(t, s_words(TEX_WRAP), at);
    run(&mut xz, SAMPLE_XZ).unwrap();
    let got: Vec<u32> = (4..8).map(|reg| xz.vgpr(reg, 5)).collect();
    assert_eq!(
        got,
        [texel(2, 1, 3), 1.0f32.to_bits(), UNTOUCHED, UNTOUCHED]
    );
}

#[test]
fn data_registers_may_end_at_v255() {
    let line: Line = (
        "image_sample v[252:255], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
        &[0xf0800f08, 0x0082fc00],
    );
    let mut wave = wave(plain_t(), s_words(TEX_WRAP), |_| (0.6, 0.6));
    run(&mut wave, line).unwrap();
    let got: Vec<u32> = (252..=255).map(|reg| wave.vgpr(reg, 5)).collect();
    assert_eq!(got, (0..4).map(|c| texel(2, 1, c)).collect::<Vec<_>>());
}

#[test]
fn with_no_lane_active_nothing_is_read() {
    // No image, a refused S# and a NaN coordinate: none is looked at.
    let mut wave = wave(plain_t(), [1, 0, 0, 0], |_| (f32::NAN, 0.5));
    wave.images.clear();
    wave.exec = 0;
    let before = results(&wave);
    run(&mut wave, SAMPLE).unwrap();
    assert!(results(&wave) == before, "no lane active, and it wrote");
}

#[test]
fn a_nan_coordinate_of_an_active_lane_is_refused() {
    let s = s_words(TEX_CLAMP_LAST_TEXEL);
    let nan_at = |lane: usize, which: usize| {
        move |l: usize| {
            let nan = if l == lane { f32::NAN } else { 0.5 };
            if which == 0 {
                (nan, 0.5)
            } else {
                (0.5, nan)
            }
        }
    };
    refused(wave(plain_t(), s, nan_at(63, 0)), SAMPLE, float::NAN, "u");
    refused(wave(plain_t(), s, nan_at(32, 1)), SAMPLE, float::NAN, "v");
    // An inactive lane's NaN is not read.
    let mut ok = wave(plain_t(), s, nan_at(2, 0));
    run(&mut ok, SAMPLE).unwrap();
}

#[test]
fn image_forms_not_run_are_refused_whatever_the_wave_holds() {
    let forms: [Line; 50] = [
        // Two addresses, as a 2D sample has.
        (
            "image_sample v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D_ARRAY",
            &[0xf0800120, 0x00820400],
        ),
        (
            "image_sample_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_CUBE",
            &[0xf09c0118, 0x00820400],
        ),
        // A compare: another shape, another channel than the one it gives,
        // a footprint, a status dword.
        (
            "image_sample_c_lz v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
            &[0xf0bc0100, 0x00820400],
        ),
        (
            "image_sample_c_lz v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
            &[0xf0bc0110, 0x00820400],
        ),
        (
            "image_sample_c_lz v4, v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_CUBE",
            &[0xf0bc0118, 0x00820400],
        ),
        (
            "image_sample_c_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D",
            &[0xf0bc0208, 0x00820400],
        ),
        (
            "image_sample_c_lz v[4:5], v[0:2], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D",
            &[0xf0bc0308, 0x00820400],
        ),
        (
            "image_sample_c v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            &[0xf0a00108, 0x00820400],
        ),
        (
            "image_sample_c_lz v[4:5], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D tfe",
            &[0xf0bd0108, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0801f08, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D glc",
            &[0xf0802f08, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D slc",
            &[0xf2800f08, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D dlc",
            &[0xf0800f88, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D r128",
            &[0xf0808f08, 0x00820400],
        ),
        (
            "image_sample v[4:8], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D tfe",
            &[0xf0810f08, 0x00820400],
        ),
        (
            "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D lwe",
            &[0xf0820f08, 0x00820400],
        ),
        (
            "image_sample_d v[4:7], v[0:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf0880f08, 0x00820400],
        ),
        // Three addresses, as a 2D sample of two and a level has.
        (
            "image_sample_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY",
            &[0xf0900f20, 0x00820400],
        ),
        // llvm-mc refuses an empty dmask; these words only disassemble, and
        // print with no dmask.
        (
            "image_sample v4, v[0:1], s[8:15], s[16:19] dim:SQ_RSRC_IMG_2D",
            &[0xf0800008, 0x00820400],
        ),
        // A load or store: normalized coordinates, a flag, another
        // dimension, 16-bit data to write, a status dword, another opcode.
        (
            "image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf0000f08, 0x00020400],
        ),
        (
            "image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0003f08, 0x00020400],
        ),
        (
            "image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY unorm",
            &[0xf0001f20, 0x00020400],
        ),
        (
            "image_load v[4:7], v[0:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE unorm",
            &[0xf0001f18, 0x00020400],
        ),
        (
            "image_load v[4:8], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm tfe",
            &[0xf0011f08, 0x00020400],
        ),
        (
            "image_store v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf0200f08, 0x00020400],
        ),
        (
            "image_store v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0203f08, 0x00020400],
        ),
        (
            "image_store v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm d16",
            &[0xf0201108, 0x80020400],
        ),
        (
            "image_store_mip v[4:7], v[0:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0241f08, 0x00020400],
        ),
        // An atomic: a signed one, one that wraps, one of floats, data of
        // another size than its own, normalized coordinates, a flag.
        (
            "image_atomic_smax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0581108, 0x00020400],
        ),
        (
            "image_atomic_smin v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0501108, 0x00020400],
        ),
        (
            "image_atomic_inc v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf06c1108, 0x00020400],
        ),
        (
            "image_atomic_dec v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0701108, 0x00020400],
        ),
        (
            "image_atomic_fmin v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0781108, 0x00020400],
        ),
        (
            "image_atomic_umax v[4:5], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf05c1308, 0x00020400],
        ),
        (
            "image_atomic_cmpswap v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0401f08, 0x00020400],
        ),
        (
            "image_atomic_umax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            &[0xf05c0108, 0x00020400],
        ),
        (
            "image_atomic_umax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm slc",
            &[0xf25c1108, 0x00020400],
        ),
        (
            "image_atomic_umax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm dlc",
            &[0xf05c1188, 0x00020400],
        ),
        // 16-bit coordinates with a level, a bias or a reference beside them.
        (
            "image_sample_l v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D a16",
            &[0xf0900f08, 0x40820400],
        ),
        (
            "image_sample_b v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D a16",
            &[0xf0940f08, 0x40820400],
        ),
        (
            "image_sample_c_lz v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D a16",
            &[0xf0bc0108, 0x40820400],
        ),
        (
            "image_load_mip v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm a16",
            &[0xf0041f08, 0x40020400],
        ),
        // Three addresses, as a load of a 2D image's level has.
        (
            "image_load_mip v[4:7], v[0:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY unorm",
            &[0xf0041f20, 0x00020400],
        ),
        // The size of an image: normalized coordinates, of another shape, its
        // depth, a 16-bit level, a flag, a status dword.
        (
            "image_get_resinfo v[4:5], v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D",
            &[0xf0380308, 0x00020400],
        ),
        (
            "image_get_resinfo v[4:5], v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_3D unorm",
            &[0xf0381310, 0x00020400],
        ),
        (
            "image_get_resinfo v4, v0, s[8:15] dmask:0x4 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf0381408, 0x00020400],
        ),
        (
            "image_get_resinfo v[4:5], v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm a16",
            &[0xf0381308, 0x40020400],
        ),
        (
            "image_get_resinfo v[4:5], v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0383308, 0x00020400],
        ),
        (
            "image_get_resinfo v[4:6], v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm tfe",
            &[0xf0391308, 0x00020400],
        ),
        // A status dword past the last VGPR, which llvm-mc has no text for:
        // these words decode to the operands of a load without one.
        (
            "image_load v255, v0, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_1D unorm tfe d16",
            &[0xf0011300, 0x8002ff00],
        ),
    ];
    for line in &forms {
        let mut wave = wave(plain_t(), s_words(TEX_WRAP), |_| (0.5, 0.5));
        wave.writable = true;
        refused(wave, *line, FORM, line.0);
        assert_eq!(Wave64::refusal(&decoded(*line)), Some(FORM), "{}", line.0);
        // Refused with no lane active too: the form is the instruction's.
        let mut idle = Wave64::new();
        assert_eq!(refusal(run(&mut idle, *line)), FORM, "{} idle", line.0);
    }
    assert_eq!(Wave64::refusal(&decoded(SAMPLE)), None);
    assert_eq!(Wave64::refusal(&decoded(SAMPLE_XZ)), None);
}

#[test]
fn a_textures_words_read_back_as_the_texture() {
    let t = Texture {
        base: 0xa5_89ab_cdef << 8,
        format: 77,
        width: 0x1007,
        height: 0x2abd,
        depth: 0x1235,
        base_layer: 0x1567,
        dst_sel: [1, 4, 7, 6],
        base_level: 3,
        last_level: 9,
        sw_mode: 0x15,
        kind: 13,
    };
    let words = t.words();
    assert_eq!(Texture::of(words), t);
    assert_eq!(words[2] >> 31, 1, "RESOURCE_LEVEL, as gfx10.3 sets it");
    assert_eq!(words[5..], [0; 3]);
    // The decode test's words, but for RESOURCE_LEVEL, which the read
    // ignores: one table of positions both ways.
    let mut want = [
        0x89ab_cdef,
        0xa5 | 77 << 20 | 2 << 30,
        0x401 | 0x2abc << 14,
        1 | 4 << 3 | 7 << 6 | 6 << 9 | 3 << 12 | 9 << 16 | 0x15 << 20 | 13 << 28,
        0x1234 | 0x1567 << 16,
        0,
        0,
        0,
    ];
    want[2] |= 1 << 31;
    assert_eq!(words, want);
    let plain = Texture::of(plain_t());
    assert_eq!(Texture::of(plain.words()), plain);
    // A field too wide is cut, so the words read back as another texture.
    let wide = Texture {
        width: 1 << 14 | 1,
        ..t
    };
    assert_ne!(Texture::of(wide.words()), wide);
    let unaligned = Texture {
        base: t.base | 1,
        ..t
    };
    assert_ne!(Texture::of(unaligned.words()), unaligned);
}

/// The title's S#: wrap on x and y, anisotropic bilinear magnification
/// and minification, linear mip filter, anisotropy up to 4x
/// (`MAX_ANISO_RATIO` 2), no compare.
const TITLE_S: [u32; 4] = [0x400, 0xc0_0000, 0x18f0_0000, 0];

#[test]
fn the_titles_sampler_decodes_as_aniso_bilinear_with_wrap() {
    let s = Sampler::of(TITLE_S);
    assert_eq!(s.clamp, [TEX_WRAP; 3]);
    assert_eq!((s.mag_filter, s.min_filter), (3, 3));
    assert_eq!((s.mip_filter, s.max_aniso_ratio), (2, 2));
    assert_eq!(s.check(ImageOp::Sample, Shape::Plane), Ok(Filter::Bilinear));
    assert_eq!(s.aniso_ratio(), 2);
}

/// A pixel's wave launched with lanes 0..`launched`, `exec` active, and
/// the rest as [`wave`]: lane `l` at `coords(l)`, every lane given one.
fn pixel_wave(
    launched: usize,
    exec: u64,
    s: [u32; 4],
    coords: impl Fn(usize) -> (f32, f32),
) -> Wave64 {
    let mut wave = wave(plain_t(), s, coords);
    wave.launched = launched;
    wave.pixel_quads = true;
    wave.exec = exec;
    wave
}

/// `wave`, and it as a wave of 32 lanes: of its first 32, those it was
/// launched with and has active.
fn in_both_sizes(wave: Wave64) -> [Wave64; 2] {
    let mut narrow = wave.clone();
    narrow.wave = Wave::Wave32;
    narrow.launched = wave.launched.min(HALF_LANES);
    narrow.exec &= u64::MAX >> HALF_LANES;
    [wave, narrow]
}

/// Lane `l` of quad `q` is pixel (2q + l % 2, l / 2), at a quarter texel
/// right of and a quarter texel above its texel's centre: one texel per
/// pixel along each axis of the 4 by 2 image, an isotropic footprint.
fn one_to_one(lane: usize) -> (f32, f32) {
    let (quad, at) = (lane / 4, lane % 4);
    let x = (2 * quad + at % 2) as f32;
    let y = (at / 2) as f32;
    ((x + 0.75) / WIDTH as f32, (y + 0.25) / HEIGHT as f32)
}

/// What a bilinear sample at [`one_to_one`] gives lane `lane`, channel
/// `c`, worked by hand: the texel `100c + 10y + x` is a sum of an x part
/// and a y part, so each blends apart. Along x the weight of the right
/// texel is 1/4, and x 3 wraps to 0; along y the sample is a quarter
/// texel above the centre, weight 3/4 of its own row and 1/4 of the one
/// above, y 0's being row 1 by wrapping.
fn one_to_one_want(lane: usize, c: u32) -> u32 {
    let (x, y) = ((2 * (lane / 4) + lane % 2) % 4, lane % 4 / 2);
    let along_x = if x == 3 { 2.25 } else { x as f32 + 0.25 };
    let along_y = if y == 0 { 2.5 } else { 7.5 };
    (100.0 * c as f32 + along_y + along_x).to_bits()
}

/// Channel x of lane 0 at [`one_to_one`], its footprint two texels along u
/// and one along v, worked by hand: two taps a third of a texel left and
/// right of its place, 1/4 past texel 0's centre. They are 1/12 before and
/// 7/12 past that centre, in 256ths (to the nearest) 21 before and 149
/// past: 21/256 of texel 3, which is 3, by wrapping, and 149/256 of texel
/// 1, which is 1. Along v each has [`one_to_one_want`]'s 2.5.
const STRETCHED_ALONG_U: f32 = 2.5 + (3.0 * 21.0 / 256.0 + 149.0 / 256.0) / 2.0;
/// As [`STRETCHED_ALONG_U`], the footprint two texels along v and one along
/// u: taps a third of a texel above and below its place, 1/4 above row 0's
/// centre, so 7/12 above and 1/12 below it: 149/256 and 21/256 of row 1,
/// which is 10. Along u each has [`one_to_one_want`]'s 0.25.
const STRETCHED_ALONG_V: f32 = 0.25 + 10.0 * (149.0 / 256.0 + 21.0 / 256.0) / 2.0;

#[test]
fn the_titles_sampler_on_a_one_to_one_footprint_runs_bilinear() {
    let launched = LANES;
    let waves = [SOME_LANES, u64::MAX].map(|exec| pixel_wave(launched, exec, TITLE_S, one_to_one));
    for mut wave in waves.into_iter().flat_map(in_both_sizes) {
        run(&mut wave, SAMPLE).unwrap();
        for lane in 0..LANES {
            for c in 0..4 {
                let want = if wave.exec >> lane & 1 == 1 {
                    one_to_one_want(lane, c)
                } else {
                    UNTOUCHED
                };
                assert_eq!(wave.vgpr(4 + c as u8, lane), want, "lane {lane} c {c}");
            }
        }
    }
}

#[test]
fn the_footprint_is_read_from_lanes_outside_exec() {
    // Only lane 0 active: lanes 1 and 2 hold its quad's coordinates, as
    // the console's helpers do, and are read though inactive.
    let mut ok = pixel_wave(LANES, 1, TITLE_S, one_to_one);
    run(&mut ok, SAMPLE).unwrap();
    assert_eq!(ok.vgpr(4, 0), one_to_one_want(0, 0));
    assert_eq!(ok.vgpr(4, 1), UNTOUCHED);

    // Lane 1 (along x) two texels away, then lane 2 (along y): the
    // footprint stretches to 2 by 1, and the sample takes two taps.
    for (lane, axis, want) in [(1, 0, STRETCHED_ALONG_U), (2, 1, STRETCHED_ALONG_V)] {
        let stretched = move |l: usize| {
            let (u, v) = one_to_one(l);
            match (l == lane, axis) {
                (true, 0) => (u + 0.25, v),
                (true, _) => (u, v + 0.5),
                _ => (u, v),
            }
        };
        for mut wave in in_both_sizes(pixel_wave(LANES, 1, TITLE_S, stretched)) {
            run(&mut wave, SAMPLE).unwrap();
            let size = wave.wave;
            assert_eq!(wave.vgpr(4, 0), want.to_bits(), "lane {lane}, {size:?}");
        }
    }
    // Lane 3 is not read: coarse derivatives take lanes 0, 1 and 2.
    let far_corner = |l: usize| if l == 3 { (9.0, 9.0) } else { one_to_one(l) };
    let mut ok = pixel_wave(LANES, 1, TITLE_S, far_corner);
    run(&mut ok, SAMPLE).unwrap();
    assert_eq!(ok.vgpr(4, 0), one_to_one_want(0, 0));
}

#[test]
fn a_footprint_needs_the_quads_lanes_held() {
    // Launched with lane 0 only: lanes 1 and 2 are helpers the wave does
    // not hold.
    refused(
        pixel_wave(1, 1, TITLE_S, one_to_one),
        SAMPLE,
        launch::LOD_FROM_QUAD,
        "lane 0 launched",
    );
    // Lane 2 not held.
    refused(
        pixel_wave(2, 1, TITLE_S, one_to_one),
        SAMPLE,
        launch::LOD_FROM_QUAD,
        "lanes 0 and 1 launched",
    );
    // Lanes 0 to 2 held: lane 3, the helper, is not needed.
    let mut ok = pixel_wave(3, 1, TITLE_S, one_to_one);
    run(&mut ok, SAMPLE).unwrap();
    assert_eq!(ok.vgpr(4, 0), one_to_one_want(0, 0));
    // Only quads with an active lane are measured: quad 1 is not held
    // and lane 4 is not active.
    let mut ok = pixel_wave(5, 1, TITLE_S, one_to_one);
    run(&mut ok, SAMPLE).unwrap();
    let last = HALF_LANES - QUAD_LANES;
    for (quad, launched) in [(4, 5), (last, last + 1)] {
        for wave in in_both_sizes(pixel_wave(launched, 1 | 1 << quad, TITLE_S, one_to_one)) {
            let case = format!("lane {quad} alone of its quad, {:?}", wave.wave);
            refused(wave, SAMPLE, launch::LOD_FROM_QUAD, &case);
        }
    }
    // A wave not a pixel's has no quads.
    let mut whole = pixel_wave(LANES, 1, TITLE_S, one_to_one);
    whole.pixel_quads = false;
    refused(whole, SAMPLE, launch::LOD_FROM_QUAD, "not a pixel's wave");
    // With anisotropy off no quad is read.
    let mut s = TITLE_S;
    s[0] &= !(7 << 9);
    let mut ok = pixel_wave(1, 1, s, one_to_one);
    run(&mut ok, SAMPLE).unwrap();
    assert_eq!(ok.vgpr(4, 0), one_to_one_want(0, 0));
}

#[test]
fn a_quad_alone_takes_the_footprint_of_computed_coordinates_from_its_lanes() {
    let computed = program(&[
        ("v_add_f32_e32 v0, v0, v0", &[0x0600_0100]),
        ("v_add_f32_e32 v1, v1, v1", &[0x0602_0301]),
        // The quad's lanes past the first are read, not active.
        ("s_mov_b64 exec, 1", &[0xbefe_0481]),
        SAMPLE,
        ENDPGM,
    ]);
    // Lane 1 of each quad two texels from lane 0, not one.
    let stretched = |lane: usize| {
        let (u, v) = one_to_one(lane);
        (u + if lane % 4 == 1 { 0.25 } else { 0.0 }, v)
    };
    for (coords, want) in [
        (one_to_one as fn(usize) -> _, one_to_one_want(0, 0)),
        (stretched, STRETCHED_ALONG_U.to_bits()),
    ] {
        let halved = |lane: usize| {
            let (u, v) = coords(lane);
            (u / 2.0, v / 2.0)
        };
        let whole = pixel_wave(LANES, u64::MAX, TITLE_S, halved);
        let mut quad = whole.quad(0);
        quad.run(&computed, STEP_LIMIT).unwrap();
        assert_eq!(quad.vgpr(4, 0), want);
        let stopped = refusal(whole.alone(0).run(&computed, STEP_LIMIT));
        assert_eq!(stopped, launch::LOD_FROM_QUAD);
    }
}

#[test]
fn floats_are_flushed_as_d3d_does() {
    let denormal = f32::from_bits(1);
    assert_eq!(derivative(1e-20, 0.0, 1e-20, 0.0), 0.0);
    assert_eq!(derivative(denormal, 1.0, 1.0, 0.5), 0.5);
    assert_eq!(ftz(-denormal).to_bits(), (-0.0f32).to_bits());
    assert_eq!(ftz(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
}

/// The taps and weight along the 4-texel width for `u`.
fn taps(clamp: u32, u: f32) -> Result<([u32; 2], f32), Refusal> {
    bilinear_taps(u.to_bits(), WIDTH, clamp, 0)
}

#[test]
fn bilinear_taps_at_centres_half_texels_and_edges() {
    for clamp in [TEX_WRAP, TEX_CLAMP_LAST_TEXEL] {
        for x in 0..WIDTH - 1 {
            let centre = (x as f32 + 0.5) / WIDTH as f32;
            assert_eq!(taps(clamp, centre), Ok(([x, x + 1], 0.0)), "centre {x}");
            let edge = (x + 1) as f32 / WIDTH as f32;
            assert_eq!(taps(clamp, edge), Ok(([x, x + 1], 0.5)), "edge {x}");
        }
    }
    let (w, c) = (TEX_WRAP, TEX_CLAMP_LAST_TEXEL);
    for (clamp, u, want) in [
        (w, 0.0, ([3, 0], 0.5)),
        (c, 0.0, ([0, 0], 0.5)),
        (w, 7.0 / 8.0, ([3, 0], 0.0)),
        (c, 7.0 / 8.0, ([3, 3], 0.0)),
        (w, 1.0, ([3, 0], 0.5)),
        (c, 1.0, ([3, 3], 0.5)),
        (w, -0.25, ([2, 3], 0.5)),
        (c, -0.25, ([0, 0], 0.0)),
        (w, 2.0 + 3.0 / 8.0, ([1, 2], 0.0)),
        (c, f32::INFINITY, ([3, 3], 0.0)),
        (c, f32::NEG_INFINITY, ([0, 0], 0.0)),
    ] {
        assert_eq!(taps(clamp, u), Ok(want), "clamp {clamp} u {u}");
    }
    // The fixed point must stay under 2^31: 2^21 * 4 - 0.5 snaps to
    // 2^31 - 128, and 2^21 + 1/4 to 2^31 itself (8388608.5 to even).
    assert!(taps(w, 2_097_152.0).is_ok());
    assert_eq!(taps(w, 2_097_152.0 + 0.25), Err(float::NAN));
    assert_eq!(taps(w, -2_097_152.0), Err(float::NAN), "-2^31 - 128");
    // f32::MAX / 8 * 4 is finite but overflows when snapped to 256ths.
    for (clamp, u) in [
        (w, f32::INFINITY),
        (w, f32::MAX),
        (w, f32::MAX / 8.0),
        (w, -f32::MAX / 8.0),
        (w, f32::NAN),
        (c, f32::NAN),
    ] {
        assert_eq!(taps(clamp, u), Err(float::NAN), "clamp {clamp} u {u}");
    }
}

#[test]
fn bilinear_weights_snap_to_a_256th_of_a_texel() {
    // u * 4 - 0.5 = 1 + f: f is snapped to the nearest 256th, ties to even.
    let at = |f: f32| taps(TEX_WRAP, (1.5 + f) / WIDTH as f32).unwrap();
    assert_eq!(at(0.25), ([1, 2], 0.25));
    assert_eq!(at(1.0 / 512.0), ([1, 2], 0.0), "half a step, to even 0");
    assert_eq!(
        at(3.0 / 512.0),
        ([1, 2], 2.0 / 256.0),
        "half a step, to even 2"
    );
    assert_eq!(at(1.0 / 1024.0), ([1, 2], 0.0));
    assert_eq!(at(3.0 / 1024.0), ([1, 2], 1.0 / 256.0));
    // Just below the next texel rounds up into it.
    assert_eq!(at(1.0 - 1.0 / 1024.0), ([2, 3], 0.0));
}

#[test]
fn an_offset_moves_the_taps_before_an_edge_holds_or_wraps_them() {
    let size = i64::from(WIDTH);
    for over in -32..32 {
        for at in -400..400 {
            let u = at as f32 / 32.0;
            // In 256ths of a texel, by no clamp: u is a 32nd of an image.
            let fixed = i64::from(at) * 32 - 128;
            let first = fixed.div_euclid(256) + i64::from(over);
            for (clamp, place) in [
                (TEX_WRAP, [0, 1].map(|i| (first + i).rem_euclid(size))),
                (
                    TEX_CLAMP_LAST_TEXEL,
                    [0, 1].map(|i| (first + i).clamp(0, size - 1)),
                ),
            ] {
                let (taps, _) = bilinear_taps(u.to_bits(), WIDTH, clamp, over).unwrap();
                assert_eq!(taps.map(i64::from), place, "{u} over {over}, {clamp}");
            }
        }
        for (u, edge) in [(f32::NEG_INFINITY, 0), (f32::INFINITY, WIDTH - 1)] {
            let taps = bilinear_taps(u.to_bits(), WIDTH, TEX_CLAMP_LAST_TEXEL, over);
            assert_eq!(taps.unwrap().0, [edge; 2], "{u} over {over}");
        }
    }
}

#[test]
fn bilinear_blends_x_then_y() {
    let texel = |v: f32| [v.to_bits(), 1.0f32.to_bits(), 0, (-v).to_bits()];
    let texels = [[texel(0.0), texel(1.0)], [texel(2.0), texel(4.0)]];
    let got = bilinear(texels, 0.25, 0.5);
    // Top 0.25, bottom 2.5; then half way.
    assert_eq!(got, texel(1.375));
    // A constant image gives its value exactly, whatever the weights.
    let one_third = texel(1.0 / 3.0);
    let constant = [[one_third, one_third], [one_third, one_third]];
    for w in [0.0, 1.0 / 256.0, 0.3, 255.0 / 256.0] {
        assert_eq!(bilinear(constant, w, 1.0 - w), one_third, "w {w}");
    }
}

/// The title's pixel, for one channel pair: v2 and v3 interpolated from
/// attr0.x and attr0.y on I in v0 and J in v1, then sampled.
const P1_X: Line = ("v_interp_p1_f32_e32 v2, v0, attr0.x", &[0xc808_0000]);
const P2_X: Line = ("v_interp_p2_f32_e32 v2, v1, attr0.x", &[0xc809_0001]);
const P1_Y: Line = ("v_interp_p1_f32_e32 v3, v0, attr0.y", &[0xc80c_0100]);
const P2_Y: Line = ("v_interp_p2_f32_e32 v3, v1, attr0.y", &[0xc80d_0101]);
const SAMPLE_V2: Line = (
    "image_sample v[4:7], v[2:3], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0800f08, 0x00820402],
);

/// As [`SAMPLE_V2`], with v in v5: what reads v3 for it goes wrong.
const SAMPLE_V2_V5: Line = (
    "image_sample v[4:7], [v2, v5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0800f0a, 0x00820402, 0x00000005],
);

#[test]
fn a_footprint_is_of_the_registers_named() {
    // From the quad: u in v2, v in v5, and v3 stretched.
    let mut wave = pixel_wave(LANES, u64::MAX, TITLE_S, one_to_one);
    for lane in 0..LANES {
        let (u, v) = one_to_one(lane);
        for (reg, value) in [(2, u), (3, 9.0 * v), (5, v)] {
            wave.set_vgpr(reg, lane, value.to_bits());
        }
    }
    run(&mut wave, SAMPLE_V2_V5).unwrap();
    assert_eq!(wave.vgpr(4, 0), one_to_one_want(0, 0));

    // From the interpolation: v3 is never interpolated.
    let lines = [
        P1_X,
        P2_X,
        ("v_interp_p1_f32_e32 v5, v0, attr0.y", &[0xc814_0100]),
        ("v_interp_p2_f32_e32 v5, v1, attr0.y", &[0xc815_0101]),
        SAMPLE_V2_V5,
        ENDPGM,
    ];
    let mut wave = interpolating_wave(Some(ONE_TEXEL));
    wave.run(&program(&lines), STEP_LIMIT).unwrap();
    assert_eq!(wave.vgpr(4, 0), one_to_one_want(0, 0));
}

/// The barycentric derivatives [`interpolating_wave`] gives every lane by
/// default: dI/dx 1/8, dJ/dy 1/8, the others 0, so with the attributes it
/// sets each pixel steps one texel along each axis of the 4 by 2 image.
const ONE_TEXEL: [f32; DERIVATIVES] = [0.125, 0.0, 0.0, 0.125];

/// A pixel's wave launched with lane 0 alone, I 1/16 and J 0, attr0.x
/// `u = 2I + 1/16` (P10 2, P20 0) and attr0.y `v = 4J + 1/8`: lane 0 of
/// [`one_to_one`]. Given `derivatives` when there are some.
fn interpolating_wave(derivatives: Option<[f32; DERIVATIVES]>) -> Wave64 {
    let mut wave = Wave64::launched_pixel(1);
    wave.exec = 1;
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&plain_t());
    wave.sgprs[S_SGPR..S_SGPR + 4].copy_from_slice(&TITLE_S);
    wave.images = vec![image(plain_t(), WIDTH, HEIGHT)];
    wave.set_vgpr(0, 0, (1.0f32 / 16.0).to_bits());
    wave.set_vgpr(1, 0, 0.0f32.to_bits());
    for (chan, [p0, p10, p20]) in [(0, [0.0625f32, 2.0, 0.0]), (1, [0.125, 0.0, 4.0])] {
        for (param, value) in [(Param::P0, p0), (Param::P10, p10), (Param::P20, p20)] {
            wave.set_attribute_param(0, chan, param, 0, value.to_bits());
        }
    }
    if let Some(d) = derivatives {
        wave.give_barycentric_derivatives(0, [d.map(f32::to_bits); LANES]);
    }
    wave
}

/// The interpolations and the sample, with `extra` before the sample.
fn interpolated_sample(chain: [Line; 4], extra: &[Line]) -> Vec<u32> {
    let mut lines = chain.to_vec();
    lines.extend_from_slice(extra);
    lines.extend([SAMPLE_V2, ENDPGM]);
    program(&lines)
}

#[test]
fn a_one_lane_pixel_takes_its_footprint_from_its_interpolation() {
    let chain = [P1_X, P2_X, P1_Y, P2_Y];
    for mut wave in in_both_sizes(interpolating_wave(Some(ONE_TEXEL))) {
        wave.run(&interpolated_sample(chain, &[]), STEP_LIMIT)
            .unwrap();
        for c in 0..4 {
            assert_eq!(wave.vgpr(4 + c as u8, 0), one_to_one_want(0, c), "c {c}");
        }
    }
    // The lane alone carries its derivatives and marks.
    let mut alone = interpolating_wave(Some(ONE_TEXEL)).alone(0);
    alone
        .run(&interpolated_sample(chain, &[]), STEP_LIMIT)
        .unwrap();
    assert_eq!(alone.vgpr(4, 0), one_to_one_want(0, 0));
}

#[test]
fn an_interpolated_footprint_needs_each_link_of_the_chain() {
    let chain = [P1_X, P2_X, P1_Y, P2_Y];
    let lod = launch::LOD_FROM_QUAD;
    let refused_with = |wave: Wave64, program: Vec<u32>, case: &str| {
        let mut wave = wave;
        let got = refusal(wave.run(&program, STEP_LIMIT));
        assert_eq!(got, lod, "{case}");
    };
    refused_with(
        interpolating_wave(None),
        interpolated_sample(chain, &[]),
        "no derivatives given",
    );
    // A write after p2, even of the same value, ends the chain.
    let rewrite: Line = ("v_mov_b32_e32 v2, v2", &[0x7e04_0302]);
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        interpolated_sample(chain, &[rewrite]),
        "v2 written after p2",
    );
    // The chain in half floats, which the register holds and a sample does
    // not read.
    let p1_half: Line = (
        "v_interp_p1ll_f16 v2, v0, attr0.x",
        &[0xd742_0002, 0x0002_0000],
    );
    let p2_half: Line = (
        "v_interp_p2_f16 v2, v1, attr0.x, v2",
        &[0xd75a_0002, 0x040a_0200],
    );
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        interpolated_sample(chain, &[p1_half, p2_half]),
        "u a half float",
    );
    // One link alone a half float, the other as it was.
    for (mixed, case) in [
        ([p1_half, P2_X, P1_Y, P2_Y], "u's p1 a half float"),
        ([P1_X, p2_half, P1_Y, P2_Y], "u's p2 a half float"),
    ] {
        refused_with(
            interpolating_wave(Some(ONE_TEXEL)),
            interpolated_sample(mixed, &[]),
            case,
        );
    }
    // p1 of J, not I.
    let p1_of_j: Line = ("v_interp_p1_f32_e32 v2, v1, attr0.x", &[0xc808_0001]);
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        interpolated_sample([p1_of_j, P2_X, P1_Y, P2_Y], &[]),
        "p1 on J",
    );
    // p2 of I, not J.
    let p2_of_i: Line = ("v_interp_p2_f32_e32 v2, v0, attr0.x", &[0xc809_0000]);
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        interpolated_sample([P1_X, p2_of_i, P1_Y, P2_Y], &[]),
        "p2 on I",
    );
    // p2 of attr0.x onto p1 of attr0.y.
    let p1_y_in_v2: Line = ("v_interp_p1_f32_e32 v2, v0, attr0.y", &[0xc808_0100]);
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        interpolated_sample([p1_y_in_v2, P2_X, P1_Y, P2_Y], &[]),
        "p2 onto another channel's p1",
    );
    // I written after it was given.
    let rewrite_i: Line = ("v_mov_b32_e32 v0, v0", &[0x7e00_0300]);
    let mut lines = vec![rewrite_i];
    lines.extend(chain);
    lines.extend([SAMPLE_V2, ENDPGM]);
    refused_with(
        interpolating_wave(Some(ONE_TEXEL)),
        program(&lines),
        "I written",
    );
    // An anisotropic gradient runs: v steps two texels a pixel along y.
    let mut wave = interpolating_wave(Some([0.125, 0.0, 0.0, 0.25]));
    wave.run(&interpolated_sample(chain, &[]), STEP_LIMIT)
        .unwrap();
    assert_eq!(wave.vgpr(4, 0), STRETCHED_ALONG_V.to_bits());
}

// Gathers: the two forms run, x only, through the same T# and S# SGPRs as
// the samples; the address VGPRs hold u, v and the level, after the
// packed offset for `_o`.
const GATHER_L: Line = (
    "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf1100108, 0x00820400],
);
const GATHER_L_O: Line = (
    "image_gather4_l_o v[4:7], v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf1500108, 0x00820400],
);

/// A wave of [`SOME_LANES`] given `assumed` for its gathers, with T#
/// words that name no image, `s` in the S#'s SGPRs, v0..v3 holding a NaN
/// u, a v, a level and an offset no gather reads, and v4..v7
/// [`UNTOUCHED`].
fn gather_wave(assumed: Option<u32>, s: [u32; 4]) -> Wave64 {
    let mut wave = wave([u32::MAX; 8], s, |_| (f32::NAN, 0.25));
    wave.images.clear();
    wave.gather_assumed = assumed;
    for lane in 0..LANES {
        wave.set_vgpr(2, lane, 3.5f32.to_bits());
        wave.set_vgpr(3, lane, 0x202);
    }
    wave
}

/// An assumed gather result other than [`FAR_DEPTH`], so a test sees the
/// value given is the one written.
const ASSUMED: u32 = 0x3f00_0000;

#[test]
fn a_gather_writes_the_assumed_value_to_its_four_texels_in_active_lanes() {
    for line in [GATHER_L, GATHER_L_O] {
        for value in [FAR_DEPTH, ASSUMED] {
            let mut wave = gather_wave(Some(value), s_words(TEX_WRAP));
            run(&mut wave, line).unwrap();
            for lane in 0..LANES {
                let want = if SOME_LANES >> lane & 1 == 1 {
                    value
                } else {
                    UNTOUCHED
                };
                for reg in 4..8 {
                    assert_eq!(wave.vgpr(reg, lane), want, "{} v{reg} lane {lane}", line.0);
                }
            }
        }
    }
}

#[test]
fn a_gather_with_no_lane_active_reads_nothing() {
    // No value given and a depth compare: neither is looked at.
    let mut wave = gather_wave(None, [1 << 12, 0, 0, 0]);
    wave.exec = 0;
    let before = results(&wave);
    run(&mut wave, GATHER_L).unwrap();
    assert!(results(&wave) == before, "no lane active, and it wrote");
}

#[test]
fn a_gather_in_a_wave_given_no_value_is_refused() {
    for line in [GATHER_L, GATHER_L_O] {
        refused(
            gather_wave(None, s_words(TEX_WRAP)),
            line,
            GATHER_NOT_GIVEN,
            line.0,
        );
    }
}

#[test]
fn a_gather_through_a_depth_compare_is_refused_first() {
    // Each compare function other than never, given a value or not.
    for compare in 1..8 {
        let s = [compare << 12, 0, 0, 0];
        for assumed in [Some(FAR_DEPTH), None] {
            refused(gather_wave(assumed, s), GATHER_L, SAMPLER_FORM, "compare");
        }
    }
    // The S#'s other fields are not looked at: a clamp-to-border S#, which
    // a sample refuses.
    let border = [6 | 6 << 3 | 6 << 6, 0, 0, 0];
    let mut wave = gather_wave(Some(FAR_DEPTH), border);
    run(&mut wave, GATHER_L_O).unwrap();
}

#[test]
fn gather_data_registers_may_end_at_v255() {
    let line: Line = (
        "image_gather4_l v[252:255], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        &[0xf1100108, 0x0082fc00],
    );
    let mut wave = gather_wave(Some(ASSUMED), s_words(TEX_WRAP));
    run(&mut wave, line).unwrap();
    for reg in 252..=255 {
        assert_eq!(wave.vgpr(reg, 5), ASSUMED, "v{reg}");
    }
}

#[test]
fn gather_forms_not_run_are_refused_whatever_the_wave_holds() {
    let forms: [Line; 19] = [
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D",
            &[0xf1100208, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D",
            &[0xf1100308, 0x00820400],
        ),
        (
            "image_gather4 v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            &[0xf1000108, 0x00820400],
        ),
        (
            "image_gather4_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf11c1108, 0x00820400],
        ),
        // llvm-mc refuses a gather of two channels; these words only
        // disassemble.
        (
            "image_gather4_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D",
            &[0xf11c0308, 0x00820400],
        ),
        (
            "image_gather4_lz v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
            &[0xf11c0110, 0x00820400],
        ),
        (
            "image_gather4_lz_o v[4:7], v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_3D",
            &[0xf15c0110, 0x00820400],
        ),
        // Four addresses, as a gather at an offset has.
        (
            "image_gather4_l v[4:7], v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY",
            &[0xf1100128, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D_ARRAY",
            &[0xf1100120, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
            &[0xf1101108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D glc",
            &[0xf1102108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D slc",
            &[0xf3100108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D dlc",
            &[0xf1100188, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D r128",
            &[0xf1108108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D lwe",
            &[0xf1120108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:8], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D tfe",
            &[0xf1110108, 0x00820400],
        ),
        (
            "image_gather4_l v[4:5], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D d16",
            &[0xf1100108, 0x80820400],
        ),
        (
            "image_gather4_l v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D a16",
            &[0xf1100108, 0x40820400],
        ),
        (
            "image_gather4_l v[4:7], [v0, v2, v3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
            &[0xf110010a, 0x00820400, 0x00000302],
        ),
    ];
    for line in &forms {
        refused(
            gather_wave(Some(FAR_DEPTH), s_words(TEX_WRAP)),
            *line,
            FORM,
            line.0,
        );
        assert_eq!(Wave64::refusal(&decoded(*line)), Some(FORM), "{}", line.0);
        let mut idle = Wave64::new();
        idle.gather_assumed = Some(FAR_DEPTH);
        assert_eq!(refusal(run(&mut idle, *line)), FORM, "{} idle", line.0);
    }
    for line in [GATHER_L, GATHER_L_O] {
        assert_eq!(Wave64::refusal(&decoded(line)), None, "{}", line.0);
        assert_eq!(Wave64::writable_refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn a_compute_wave_is_given_the_far_depth_and_others_none() {
    assert_eq!(Wave64::new().gather_assumed, None);
    let launched = crate::compute::launch(&Wave64::new(), 5, 0, 17);
    assert_eq!(launched.gather_assumed, Some(FAR_DEPTH));
    assert_eq!(launched.alone(3).gather_assumed, Some(FAR_DEPTH));
    assert_eq!(Wave64::new().alone(3).gather_assumed, None);
    assert_eq!(f32::from_bits(FAR_DEPTH), 0.0);
    assert!(f32::from_bits(FAR_DEPTH).is_sign_positive());
}

mod access;
mod address;
mod compare;
mod footprint;
mod integer;
mod narrow;
mod null;
mod pixel;
mod shape;
