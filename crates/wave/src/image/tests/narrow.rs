//! Results of 16 bits (docs/shader-draw-form.md §12.4 step 120).

use super::access::{active, data, placed};
use super::shape::{wave_of, CLAMPED};
use super::*;

const LOAD_ALL: Line = (
    "image_load v[4:5], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm d16",
    &[0xf0001f08, 0x80020400],
);
const LOAD_THREE: Line = (
    "image_load v[4:5], v[0:1], s[8:15] dmask:0xd dim:SQ_RSRC_IMG_2D unorm d16",
    &[0xf0001d08, 0x80020400],
);
const LOAD_ONE: Line = (
    "image_load v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm d16",
    &[0xf0001108, 0x80020400],
);
const LOAD_LEVEL: Line = (
    "image_load_mip v[4:5], [v0, v1, v3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm d16",
    &[0xf0041f0a, 0x80020400, 0x00000301],
);
const SAMPLE: Line = (
    "image_sample v[4:5], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D d16",
    &[0xf0800f08, 0x80820400],
);
const SAMPLE_BIASED: Line = (
    "image_sample_b v[4:5], [v3, v0, v1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D d16",
    &[0xf0940f0a, 0x80820403, 0x00000100],
);
const SAMPLE_THREE: Line = (
    "image_sample_lz v[4:5], v[0:1], s[8:15], s[16:19] dmask:0xe dim:SQ_RSRC_IMG_2D d16",
    &[0xf09c0e08, 0x80820400],
);
const SAMPLE_LEVEL: Line = (
    "image_sample_l v[4:5], [v0, v1, v3], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D d16",
    &[0xf0900f0a, 0x80820400, 0x00000301],
);
const GATHER: Line = (
    "image_gather4_lz v[4:5], v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D d16",
    &[0xf11c0108, 0x80820400],
);

/// A wave whose lanes are at texel (1, 1) of level 0 of an image of one texel
/// `channels` everywhere, in `format`.
fn at(channels: [u32; CHANNELS], format: u32) -> Wave64 {
    let t = Texture {
        format,
        ..Texture::of(plain_t())
    };
    let mut image = image(t.words(), WIDTH, HEIGHT);
    image.texels = vec![channels; (WIDTH * HEIGHT) as usize].into();
    let mut wave = given(placed(|_| (1, 1)), image);
    for lane in 0..LANES {
        wave.set_vgpr(3, lane, 0);
    }
    wave
}

#[test]
fn two_results_share_a_register_and_a_high_half_with_none_is_kept() {
    let channels = [1.0, -2.0, 0.5, 65504.0].map(f32::to_bits);
    let [x, y, z, w] = [0x3c00, 0xc000, 0x3800, 0x7bff];
    let kept = UNTOUCHED & 0xffff_0000;
    assert_ne!(kept, 0);
    let (v4, v5) = (x | y << 16, z | w << 16);
    for (line, want) in [
        (LOAD_ALL, [v4, v5]),
        (LOAD_THREE, [x | z << 16, w | kept]),
        (LOAD_ONE, [x | kept, UNTOUCHED]),
        (LOAD_LEVEL, [v4, v5]),
        (SAMPLE, [v4, v5]),
        (SAMPLE_BIASED, [v4, v5]),
        (SAMPLE_THREE, [y | z << 16, w | kept]),
        (SAMPLE_LEVEL, [v4, v5]),
        (GATHER, [x | x << 16; 2]),
    ] {
        let mut wave = at(channels, FORMAT_8_8_8_8_UNORM);
        run(&mut wave, line).unwrap();
        for lane in 0..LANES {
            let want = match active().any(|l| l == lane) {
                true => want,
                false => [UNTOUCHED; 2],
            };
            assert_eq!(data(&wave, lane, 2), want, "{} lane {lane}", line.0);
            assert_eq!(wave.vgpr(6, lane), UNTOUCHED, "{}", line.0);
        }
    }
}

#[test]
fn a_float_is_rounded_by_its_format_and_a_number_held_to_16_bits() {
    // 1 and a half of a half float's last place; just above it; the next one's
    // half; and just below the first.
    let floats = [0x3f80_1000, 0x3f80_1001, 0x3f80_3000, 0x3f80_0fff];
    let halves = |format| {
        let mut wave = at(floats, format);
        run(&mut wave, LOAD_ALL).unwrap();
        let [low, high] = data(&wave, 0, 2)[..] else {
            unreachable!("two asked for")
        };
        [low & 0xffff, low >> 16, high & 0xffff, high >> 16]
    };
    for format in KNOWN_FORMATS {
        let want = match matches!(format, 22 | 64 | 77) {
            // Toward zero.
            true => [0x3c00, 0x3c00, 0x3c01, 0x3c00],
            // To the nearest, to even between two.
            false => [0x3c00, 0x3c01, 0x3c02, 0x3c00],
        };
        assert_eq!(halves(format), want, "{format}");
    }
    // Two texels of 16_UNORM whose single float is halfway between two half
    // floats, and the texel below it: a typed buffer load gives one less.
    for (texel, want) in [(65455.0, 0x3bfe), (65519.0, 0x3c00)] {
        let mut wave = at([(texel / 65535.0f32).to_bits(); CHANNELS], FORMAT_16_UNORM);
        run(&mut wave, LOAD_ALL).unwrap();
        assert_eq!(wave.vgpr(4, 0), want * 0x1_0001, "{texel}");
    }
    for (number, want) in [
        (0xffff, 0xffff),
        (0x1_0000, 0xffff),
        (u32::MAX, 0xffff),
        // Not the half float of these bits.
        (0x3f80_0000, 0xffff),
        (0x1234, 0x1234),
    ] {
        let mut wave = at([number, 0, 0, 0], FORMAT_32_UINT);
        run(&mut wave, LOAD_ONE).unwrap();
        let kept = UNTOUCHED & 0xffff_0000;
        assert_eq!(wave.vgpr(4, 0), want | kept, "{number:#x}");
    }
}

#[test]
fn a_blend_is_made_and_then_rounded() {
    // A quarter of the way from texel 0 to 1 and from row 0 to 1: 2.75.
    let quarter = (0.75f32 / 4.0).to_bits();
    let mut wave = wave_of(Shape::Plane, CLAMPED, |_| [quarter, quarter, 0, 0]);
    run(&mut wave, SAMPLE_LEVEL).unwrap();
    assert_eq!(data(&wave, 0, 2), [0x4180_4180; 2]);
}
