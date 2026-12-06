//! Image samples, hand-assembled as in `crate::tests` (llvm-mc, gfx1030,
//! wave64), with T# and S# words built field by field from the bit
//! positions in Mesa's `gfx10-rsrc.json` written out here, so a wrong
//! field constant in the module fails. No game bytes.

use super::*;
use crate::tests::{decoded, program, refusal, Line, ENDPGM, STEP_LIMIT, UNTOUCHED};

const SAMPLE: Line = (
    "image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0800f08, 0x00820400],
);
const SAMPLE_XZ: Line = (
    "image_sample v[4:5], v[0:1], s[8:15], s[16:19] dmask:0x5 dim:SQ_RSRC_IMG_2D",
    &[0xf0800508, 0x00820400],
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
        texels,
    }
}

/// A wave of [`SOME_LANES`] with the test image bound for `t`, `t` and
/// `s` in the SGPRs, v4..v7 [`UNTOUCHED`], and lane `l` sampling at
/// `coords(l)`.
fn wave(t: [u32; 8], s: [u32; 4], coords: impl Fn(usize) -> (f32, f32)) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = SOME_LANES;
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
    wave.sgprs[S_SGPR..S_SGPR + 4].copy_from_slice(&s);
    wave.image = Some(image(t, WIDTH, HEIGHT));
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
    // 27:14.
    let words = [
        0x89ab_cdef,
        0xa5 | 77 << 20 | 2 << 30,
        0x401 | 0x2abc << 14,
        1 | 4 << 3 | 7 << 6 | 6 << 9 | 3 << 12 | 9 << 16 | 0x15 << 20 | 13 << 28,
        0,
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
            0,
            0,
            0,
            0
        ]),
        Texture {
            base: 0,
            format: 0,
            width: 1,
            height: 1,
            dst_sel: [0; 4],
            base_level: 0,
            last_level: 0,
            sw_mode: 0,
            kind: 0,
        }
    );
    assert_eq!(Texture::of(plain_t()).base, BASE);
    assert_eq!(Texture::of(plain_t()).level_size(), (WIDTH, HEIGHT));
    let level_2 = Texture::of(t_words(16, 2, [4, 5, 6, 7], (2, 2), 9));
    assert_eq!(level_2.level_size(), (4, 1));
}

#[test]
fn sampler_fields_decode_at_mesas_bit_positions() {
    let words = [
        3 | 5 << 3 | 4 << 9 | 6 << 12 | 1 << 15 | 1 << 19 | 1 << 20 | 1 << 27 | 2 << 29,
        0,
        1 << 20 | 2 << 22 | 3 << 26,
        2 << 30,
    ];
    assert_eq!(
        Sampler::of(words),
        Sampler {
            clamp: [3, 5],
            mag_filter: 1,
            min_filter: 2,
            mip_filter: 3,
            max_aniso_ratio: 4,
            depth_compare: 6,
            force_unnormalized: true,
            mc_coord_trunc: true,
            trunc_coord: true,
            force_degamma: true,
            filter_mode: 2,
            border_color_type: 2,
        }
    );
    // The bits between the fields read as none of them.
    let between = [
        !(0x3f | 7 << 9 | 7 << 12 | 1 << 15 | 3 << 19 | 1 << 27 | 3 << 29),
        u32::MAX,
        !(0xf << 20 | 3 << 26),
        !(3 << 30),
    ];
    assert_eq!(Sampler::of(between), Sampler::of([0; 4]));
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
            "two levels",
            t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, 1), 9),
            launch::LOD_FROM_QUAD,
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
        ("aniso 1", with(0, 1 << 9), launch::LOD_FROM_QUAD),
        ("mag bilinear", with(2, 1 << 20), launch::LOD_FROM_QUAD),
        ("min bilinear", with(2, 1 << 22), launch::LOD_FROM_QUAD),
        ("both bilinear", with(2, 1 << 20 | 1 << 22), SAMPLER_FORM),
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
    // and the fields a one-level point sample does not look at.
    for s in [
        s_words(TEX_WRAP),
        base,
        [TEX_WRAP | TEX_CLAMP_LAST_TEXEL << 3, 0, 0, 0],
        with(2, 1 << 26),
        with(3, 3 << 30),
    ] {
        let mut ok = wave(plain_t(), s, |_| (0.5, 0.5));
        run(&mut ok, SAMPLE).unwrap_or_else(|e| panic!("{s:x?}: {e}"));
    }
}

#[test]
fn a_sample_of_an_image_not_given_is_refused() {
    let s = s_words(TEX_WRAP);
    let mut none = wave(plain_t(), s, |_| (0.5, 0.5));
    none.image = None;
    refused(none, SAMPLE, NOT_GIVEN, "no image");

    // Bound for other T# words: each word compared, the last unread one too.
    for word in [0, 7] {
        let mut other = wave(plain_t(), s, |_| (0.5, 0.5));
        other.image.as_mut().unwrap().t[word] ^= 1;
        refused(other, SAMPLE, NOT_GIVEN, &format!("word {word} differs"));
    }

    // Not the T#'s size, or texels missing.
    let mut wide = wave(plain_t(), s, |_| (0.5, 0.5));
    wide.image = Some(image(plain_t(), WIDTH + 1, HEIGHT));
    refused(wide, SAMPLE, NOT_GIVEN, "wider");
    let mut short = wave(plain_t(), s, |_| (0.5, 0.5));
    let texels = &mut short.image.as_mut().unwrap().texels;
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
    for u in [f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(x_of(w, u), Err(float::NAN), "u {u}");
    }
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
    wave.image = None;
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
    let forms: [Line; 16] = [
        // Two addresses, as a 2D sample has.
        (
            "image_sample v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D_ARRAY",
            &[0xf0800120, 0x00820400],
        ),
        // One data VGPR, as dmask 0x1 asks without d16.
        (
            "image_sample v4, v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D d16",
            &[0xf0800108, 0x80820400],
        ),
        (
            "image_sample v4, v0, s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D",
            &[0xf0800100, 0x00820400],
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
            "image_sample v[4:7], v0, s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D a16",
            &[0xf0800f08, 0x40820400],
        ),
        (
            "image_sample v[4:5], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D d16",
            &[0xf0800f08, 0x80820400],
        ),
        (
            "image_sample v[4:7], [v0, v2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf0800f0a, 0x00820400, 0x00000002],
        ),
        (
            "image_sample_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf0900f08, 0x00820400],
        ),
        (
            "image_sample_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
            &[0xf09c0f08, 0x00820400],
        ),
        // llvm-mc refuses an empty dmask; these words only disassemble, and
        // print with no dmask.
        (
            "image_sample v4, v[0:1], s[8:15], s[16:19] dim:SQ_RSRC_IMG_2D",
            &[0xf0800008, 0x00820400],
        ),
    ];
    for line in &forms {
        let wave = wave(plain_t(), s_words(TEX_WRAP), |_| (0.5, 0.5));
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
        dst_sel: [1, 4, 7, 6],
        base_level: 3,
        last_level: 9,
        sw_mode: 0x15,
        kind: 13,
    };
    let words = t.words();
    assert_eq!(Texture::of(words), t);
    assert_eq!(words[2] >> 31, 1, "RESOURCE_LEVEL, as gfx10.3 sets it");
    assert_eq!(words[4..], [0; 4]);
    // The decode test's words, but for RESOURCE_LEVEL, which the read
    // ignores: one table of positions both ways.
    let mut want = [
        0x89ab_cdef,
        0xa5 | 77 << 20 | 2 << 30,
        0x401 | 0x2abc << 14,
        1 | 4 << 3 | 7 << 6 | 6 << 9 | 3 << 12 | 9 << 16 | 0x15 << 20 | 13 << 28,
        0,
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
