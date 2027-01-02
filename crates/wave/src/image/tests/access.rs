//! The loads, stores and level-zero samples and gathers, and addresses
//! each in a VGPR of its own.

use super::shape::{value, wave_of, CLAMPED};
use super::*;
use std::collections::BTreeSet;

pub(super) const LOAD: Line = (
    "image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0001f08, 0x00020400],
);
const LOAD_XZ_NSA: Line = (
    "image_load v[4:5], [v0, v2], s[8:15] dmask:0x5 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf000150a, 0x00020400, 0x00000002],
);
pub(super) const STORE: Line = (
    "image_store v[4:7], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0201f08, 0x00020400],
);
const STORE_XW_NSA: Line = (
    "image_store v[4:5], [v0, v2], s[8:15] dmask:0x9 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf020190a, 0x00020400, 0x00000002],
);
const SAMPLE_LZ: Line = (
    "image_sample_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf09c0f08, 0x00820400],
);
const SAMPLE_LZ_YZ_NSA: Line = (
    "image_sample_lz v[4:5], [v0, v2], s[8:15], s[16:19] dmask:0x6 dim:SQ_RSRC_IMG_2D",
    &[0xf09c060a, 0x00820400, 0x00000002],
);
const SAMPLE_NSA: Line = (
    "image_sample v[4:7], [v0, v2], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
    &[0xf0800f0a, 0x00820400, 0x00000002],
);
const GATHER_LZ: Line = (
    "image_gather4_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf11c0108, 0x00820400],
);
const GATHER_LZ_Z_NSA: Line = (
    "image_gather4_lz v[4:7], [v0, v2], s[8:15], s[16:19] dmask:0x4 dim:SQ_RSRC_IMG_2D",
    &[0xf11c040a, 0x00820400, 0x00000002],
);
const GATHER_O: Line = (
    "image_gather4_lz_o v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
    &[0xf15c0108, 0x00820400],
);
const GATHER_O_Z_A16: Line = (
    "image_gather4_lz_o v[4:7], [v3, v0], s[8:15], s[16:19] dmask:0x4 dim:SQ_RSRC_IMG_2D a16",
    &[0xf15c040a, 0x40820403, 0x00000000],
);
const GATHER_O_ARRAY: Line = (
    "image_gather4_lz_o v[4:7], [v3, v0, v1, v2], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf15c022a, 0x00820403, 0x00020100],
);
const GATHER_ARRAY: Line = (
    "image_gather4_lz v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D_ARRAY",
    &[0xf11c0228, 0x00820400],
);
/// The accesses, each in one form.
const ALL: [Line; 7] = [
    SAMPLE, SAMPLE_B, SAMPLE_L, SAMPLE_LZ, GATHER_LZ, LOAD, STORE,
];

/// A bilinear S#, clamped to the last texel.
const BILINEAR: [u32; 4] = [
    TEX_CLAMP_LAST_TEXEL | TEX_CLAMP_LAST_TEXEL << 3,
    0,
    1 << 20 | 1 << 22,
    0,
];

/// A wave as [`wave`]'s with a bilinear S#, given writable memory, lane `l`
/// at the integer coordinates `at(l)`, and v1's in v2 too, where the NSA
/// lines look.
pub(super) fn placed(at: impl Fn(usize) -> (u32, u32)) -> Wave64 {
    let mut wave = wave(plain_t(), BILINEAR, |_| (0.0, 0.0));
    wave.writable = true;
    for lane in 0..LANES {
        let (x, y) = at(lane);
        for (reg, value) in [(0, x), (1, y), (2, y)] {
            wave.set_vgpr(reg, lane, value);
        }
    }
    wave
}

/// As [`placed`], at the coordinates whose bilinear taps are texels `x` and
/// `x + 1` across and `y` and `y + 1` down, a quarter of the way along
/// each, for (`x`, `y`) of `at(l)`.
fn between(at: impl Fn(usize) -> (f32, f32)) -> Wave64 {
    placed(|lane| {
        let (x, y) = at(lane);
        let along = |texel: f32, size: u32| ((texel + 0.75) / size as f32).to_bits();
        (along(x, WIDTH), along(y, HEIGHT))
    })
}

pub(super) fn active() -> impl Iterator<Item = usize> {
    (0..LANES).filter(|lane| SOME_LANES >> lane & 1 == 1)
}

/// The data VGPRs `line` leaves in lane `lane`, `count` of them.
pub(super) fn data(wave: &Wave64, lane: usize, count: u8) -> Vec<u32> {
    (4..4 + count).map(|reg| wave.vgpr(reg, lane)).collect()
}

/// Moves each lane's v1 away, so an NSA line that reads the run instead of
/// its named VGPR goes wrong.
fn decoyed(mut wave: Wave64) -> Wave64 {
    for lane in 0..LANES {
        wave.set_vgpr(1, lane, 0.999f32.to_bits());
    }
    wave
}

#[test]
fn a_load_gives_the_texel_its_integers_name_and_zero_past_an_edge() {
    let places = [(3, 1), (0, 0), (WIDTH, 0), (u32::MAX, 1)];
    let at = |lane: usize| {
        let nth = active().position(|l| l == lane);
        places[nth.unwrap_or(0)]
    };
    let mut whole = placed(at);
    run(&mut whole, LOAD).unwrap();
    for (lane, (x, y)) in active().zip(places) {
        let inside = x < WIDTH && y < HEIGHT;
        let want: Vec<u32> = (0..4)
            .map(|c| if inside { texel(x, y, c) } else { 0 })
            .collect();
        assert_eq!(data(&whole, lane, 4), want, "({x}, {y})");
    }
    assert_eq!(data(&whole, 1, 4), [UNTOUCHED; 4], "a lane not active");
    // Past the lower edge alone, which a read by the row's place alone
    // would take for no texel at all.
    let mut below = placed(|_| (1, HEIGHT));
    run(&mut below, LOAD).unwrap();
    assert_eq!(data(&below, 0, 4), [0; 4]);

    let mut nsa = decoyed(placed(|_| (2, 1)));
    run(&mut nsa, LOAD_XZ_NSA).unwrap();
    assert_eq!(data(&nsa, 0, 2), [texel(2, 1, 0), texel(2, 1, 2)]);
    assert_eq!(nsa.vgpr(6, 0), UNTOUCHED, "two channels are written");
}

#[test]
fn a_load_takes_the_selects_past_an_edge_too() {
    // z, 1, 0, x.
    let t = t_words(WIDTH, HEIGHT, [6, 1, 0, 4], (0, 0), 9);
    let mut wave = placed(|lane| (if lane == 0 { 1 } else { WIDTH }, 1));
    wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
    wave.images = vec![image(t, WIDTH, HEIGHT)];
    run(&mut wave, LOAD).unwrap();
    let one = 1.0f32.to_bits();
    assert_eq!(data(&wave, 0, 4), [texel(1, 1, 2), one, 0, texel(1, 1, 0)]);
    assert_eq!(data(&wave, 5, 4), [0, one, 0, 0], "past the edge");
}

#[test]
fn a_stored_step_is_the_nearest() {
    for steps in [255u16, 65535] {
        let n = f32::from(steps);
        let step = |k: u16| (f32::from(k) / n).to_bits();
        let stored = |value: f32| Kept::Step(n).stored(value.to_bits());
        for (value, want) in [
            (0.0, 0),
            (-0.0, 0),
            (-1.5, 0),
            (f32::NEG_INFINITY, 0),
            (f32::NAN, 0),
            (1e-40, 0),
            (1.0, steps),
            (7.25, steps),
            (f32::INFINITY, steps),
            (0.5, steps / 2 + 1),
            (0.25, steps / 4 + 1),
            (100.4 / n, 100),
            (100.6 / n, 101),
        ] {
            assert_eq!(stored(value), step(want), "{value} of {steps}");
        }
        // Each step is stored as itself.
        for k in 0..=steps {
            assert_eq!(stored(f32::from(k) / n), step(k), "{k} of {steps}");
        }
    }
}

#[test]
fn a_stored_small_float_is_rounded_towards_zero() {
    let half = |value: f32| f32::from_bits(HALF.stored(value.to_bits()));
    let tiny = 2f32.powi(-24);
    for (value, want) in [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.5, -1.5),
        (1.0 + 2f32.powi(-10) * 1.99, 1.0 + 2f32.powi(-10)),
        (-65504.0, -65504.0),
        (65535.9, 65504.0),
        (65536.0, 65504.0),
        (-1e9, -65504.0),
        (f32::MAX, 65504.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
        // Below 2^-14, in steps of 2^-24.
        (2f32.powi(-14), 2f32.powi(-14)),
        (tiny * 1023.9, tiny * 1023.0),
        (tiny * -1.9, -tiny),
        (tiny * 0.99, 0.0),
        (1e-40, 0.0),
    ] {
        assert_eq!(half(value), want, "{value}");
    }
    assert_eq!(HALF.stored(1 << 31), 1 << 31, "-0.0 keeps its sign");

    let small = |kept: Kept, value: f32| f32::from_bits(kept.stored(value.to_bits()));
    for (kept, step, top) in [
        (SMALL11, 1.0 / 64.0, 65024.0),
        (SMALL10, 1.0 / 32.0, 64512.0),
    ] {
        for (value, want) in [
            (1.0 + step * 1.99, 1.0 + step),
            (1e9, top),
            (f32::INFINITY, f32::INFINITY),
            (2f32.powi(-14) * step * 2.9, 2f32.powi(-14) * step * 2.0),
            (-1.0, 0.0),
            (f32::NEG_INFINITY, 0.0),
        ] {
            assert_eq!(small(kept, value), want, "{kept:?} {value}");
        }
        assert_eq!(kept.stored(1 << 31), 0, "no -0.0");
    }
    for kept in [HALF, SMALL11, SMALL10] {
        for nan in [0x7f80_0001, 0xffc0_0000] {
            assert_eq!(kept.stored(nan), STORED_NAN);
        }
    }
    assert_eq!(Kept::Single.stored(0xff80_0001), 0xff80_0001);
}

/// The image of `wave` after a run.
pub(super) fn texels(wave: &Wave64) -> &[[u32; CHANNELS]] {
    &wave.images[0].texels
}

#[test]
fn a_store_writes_whole_texels_inside_the_image() {
    // Lane 5 stores past the right edge, lane 32 past the lower one.
    let at = |lane: usize| match lane {
        0 => (1, 0),
        5 => (WIDTH, 0),
        32 => (0, HEIGHT),
        _ => (3, 1),
    };
    let steps = |lane: usize, c: u8| (lane as u32 + 10 * u32::from(c)) as f32 / 255.0;
    let filled = |mut wave: Wave64| {
        for lane in 0..LANES {
            for c in 0..4 {
                wave.set_vgpr(4 + c, lane, steps(lane, c).to_bits());
            }
        }
        wave
    };
    let mut whole = filled(placed(at));
    let before = whole.clone();
    run(&mut whole, STORE).unwrap();
    for (i, (got, was)) in texels(&whole).iter().zip(texels(&before)).enumerate() {
        let want = match i as u32 {
            1 => std::array::from_fn(|c| steps(0, c as u8).to_bits()),
            i if i == WIDTH + 3 => std::array::from_fn(|c| steps(63, c as u8).to_bits()),
            _ => *was,
        };
        assert_eq!(*got, want, "texel {i}");
    }
    assert!(results(&whole) == results(&before), "no VGPR is written");
    assert_eq!(whole.lane_order_chosen, 0, "no two lanes met");

    // The channels the dmask names, from VGPRs in a row; 0 in the others.
    let mut two = filled(decoyed(placed(|lane| (lane as u32 % 2, 1))));
    two.exec = 1;
    run(&mut two, STORE_XW_NSA).unwrap();
    let want = [steps(0, 0).to_bits(), 0, 0, steps(0, 1).to_bits()];
    assert_eq!(texels(&two)[WIDTH as usize], want);
}

#[test]
fn a_stores_data_may_end_at_v255() {
    const LINE: Line = (
        "image_store v[254:255], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
        &[0xf0201308, 0x0002fe00],
    );
    let mut wave = placed(|_| (0, 0));
    wave.exec = 1;
    wave.set_vgpr(255, 0, 1.0f32.to_bits());
    run(&mut wave, LINE).unwrap();
    assert_eq!(texels(&wave)[0], [0, 1.0f32.to_bits(), 0, 0]);
}

#[test]
fn lanes_storing_to_one_texel_write_in_ascending_order_and_are_counted() {
    let mut wave = placed(|_| (2, 1));
    for lane in 0..LANES {
        wave.set_vgpr(4, lane, (lane as f32 / 255.0).to_bits());
    }
    run(&mut wave, STORE).unwrap();
    let last = (63.0f32 / 255.0).to_bits();
    assert_eq!(texels(&wave)[WIDTH as usize + 2][0], last);
    assert_eq!(wave.lane_order_chosen, 1);
    // Lanes that meet past the edge write nothing, so nothing was chosen.
    let mut past = placed(|_| (WIDTH, 1));
    run(&mut past, STORE).unwrap();
    assert_eq!(past.lane_order_chosen, 0);
}

#[test]
fn a_store_is_refused_in_a_read_only_wave_and_through_other_selects() {
    let mut read_only = placed(|_| (0, 0));
    read_only.writable = false;
    let before = read_only.images.clone();
    assert_eq!(refusal(run(&mut read_only, STORE)), store::READ_ONLY);
    assert!(read_only.images == before);
    // Whatever EXEC holds: it is the wave's rule.
    read_only.exec = 0;
    assert_eq!(refusal(run(&mut read_only, STORE)), store::READ_ONLY);
    // A vertex's wave that stores to buffers writes no image either.
    read_only.stores = true;
    assert_eq!(refusal(run(&mut read_only, STORE)), store::READ_ONLY);
    let storing = |inst: &_| Wave64::storing_refusal(inst, false);
    for refusal in [Wave64::refusal, storing] {
        assert_eq!(refusal(&decoded(STORE)), Some(store::READ_ONLY));
    }
    assert_eq!(Wave64::writable_refusal(&decoded(STORE)), None);

    for sel in [[6, 5, 4, 7], [4, 5, 6, 1], [4, 4, 4, 4]] {
        let t = t_words(WIDTH, HEIGHT, sel, (0, 0), 9);
        let mut wave = placed(|_| (0, 0));
        wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
        wave.images = vec![image(t, WIDTH, HEIGHT)];
        let before = wave.images.clone();
        assert_eq!(
            refusal(run(&mut wave, STORE)),
            store::STORE_SELECT,
            "{sel:?}"
        );
        assert!(wave.images == before, "{sel:?}");
    }
}

#[test]
fn a_blend_flushes_denormals_as_the_host_does() {
    let blend = |a: f32, b: f32, w: f32| {
        let [a, b] = [a, b].map(|value| [value.to_bits(); CHANNELS]);
        let down = bilinear([[a, a], [b, b]], 0.0, w);
        let across = bilinear([[a, b]; 2], w, 0.0);
        [across, down].map(|texel| f32::from_bits(texel[0]))
    };
    let least = f32::MIN_POSITIVE;
    for (a, b, w, want) in [
        (0.5 * least, 2.5 * least, 0.5, 1.25 * least),
        (2.5 * least, 0.5 * least, 0.5, 1.25 * least),
        (least, 0.0, 0.5, least),
        (2.5 * least, -1.5 * least, 0.5, 0.0),
    ] {
        assert_eq!(blend(a, b, w), [want; 2], "{a:e} {b:e} {w}");
    }
}

#[test]
fn a_store_keeps_the_channels_its_format_holds() {
    // 10_11_11_FLOAT through a view that gives 1 for the alpha it lacks.
    let t = Texture {
        format: 36,
        ..Texture::of(t_words(WIDTH, HEIGHT, [4, 5, 6, 1], (0, 0), 9))
    };
    let given = |t: Texture| {
        let mut wave = placed(|_| (0, 0));
        wave.exec = 1;
        wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t.words());
        wave.images = vec![image(t.words(), WIDTH, HEIGHT)];
        for channel in 0..4 {
            wave.set_vgpr(4 + channel, 0, (1.0f32 + 1.0 / 32.0 + 1.0 / 64.0).to_bits());
        }
        wave
    };
    let mut wave = given(t);
    run(&mut wave, STORE).unwrap();
    let [eleven, ten] = [1.0f32 + 3.0 / 64.0, 1.0 + 1.0 / 32.0].map(f32::to_bits);
    assert_eq!(texels(&wave)[0], [eleven, eleven, ten, 0]);

    // A channel it holds is not that channel's select, and no view of it
    // can be written.
    for (format, sel, why) in [
        (36, [4, 5, 0, 1], store::STORE_SELECT),
        (1, [0, 0, 0, 4], store::STORE_SELECT),
        (130, [4, 5, 6, 7], TEXTURE_FORM),
    ] {
        let mut wave = given(Texture {
            format,
            dst_sel: sel,
            ..t
        });
        let before = wave.images.clone();
        assert_eq!(refusal(run(&mut wave, STORE)), why, "{format}");
        let named = Texture::of(wave.images[0].t);
        assert_eq!(named.check_op(ImageOp::Store, Shape::Plane), Err(why));
        assert!(wave.images == before);
    }
    // All but the last, of four channels.
    let one_channel = &INTEGER_FORMATS[..INTEGER_FORMATS.len() - 1];
    let (floats, integers) = STORED_FORMATS.split_at(STORED_FORMATS.len() - one_channel.len());
    for (format, _) in floats {
        assert!(KNOWN_FORMATS.contains(format), "{format}");
    }
    assert!(integers.iter().map(|(format, _)| format).eq(one_channel));
    // The known formats no store runs to: 8_8_8_8_SRGB, 5_9_9_9_FLOAT and the
    // blocks.
    let read_only = [130, 132, 169, 170, 173, 174, 175, 176, 177, 178, 181, 182];
    assert_eq!(KNOWN_FORMATS.len(), floats.len() + read_only.len());
    for format in read_only {
        let t = Texture { format, ..t };
        for op in [ImageOp::Sample, ImageOp::SampleZero, ImageOp::Load] {
            assert_eq!(t.check_op(op, Shape::Plane), Ok(()), "{format} {op:?}");
        }
        assert_eq!(
            t.check_op(ImageOp::Store, Shape::Plane),
            Err(TEXTURE_FORM),
            "{format}"
        );
    }
}

#[test]
fn a_level_zero_sample_filters_as_a_sample_does_whatever_the_footprint() {
    let at = |lane: usize| ((lane % 3) as f32, 0.0);
    let mut plain = between(at);
    let mut zero = plain.clone();
    run(&mut plain, SAMPLE).unwrap();
    run(&mut zero, SAMPLE_LZ).unwrap();
    assert!(results(&zero) == results(&plain));
    // Texels (0, 0), (1, 0), (0, 1) and (1, 1) are 0, 1, 10 and 11: a
    // quarter along each way is 0.25 + 2.5.
    assert_eq!(zero.vgpr(4, 0), 2.75f32.to_bits());

    // An anisotropic S#, which an image_sample refuses in a wave with no
    // quads, takes its one tap.
    let mut aniso = between(at);
    aniso.sgprs[S_SGPR] |= 4 << 9;
    aniso.sgprs[S_SGPR + 2] = 3 << 20 | 3 << 22;
    refused(aniso.clone(), SAMPLE, launch::LOD_FROM_QUAD, "image_sample");
    run(&mut aniso, SAMPLE_LZ).unwrap();
    assert!(results(&aniso) == results(&plain));

    // Which of two kinds of filter level 0 takes is not established; an
    // image_sample would ask its quad.
    let mut mixed = between(at);
    mixed.sgprs[S_SGPR + 2] = 1 << 20;
    refused(mixed.clone(), SAMPLE, launch::LOD_FROM_QUAD, "image_sample");
    refused(mixed, SAMPLE_LZ, SAMPLER_FORM, "image_sample_lz");

    let mut nsa = decoyed(between(at));
    run(&mut nsa, SAMPLE_LZ_YZ_NSA).unwrap();
    assert_eq!(data(&nsa, 0, 2), [plain.vgpr(5, 0), plain.vgpr(6, 0)]);
    let mut nsa = decoyed(between(at));
    run(&mut nsa, SAMPLE_NSA).unwrap();
    assert!(results(&nsa) == results(&plain));
}

#[test]
fn a_gather_gives_one_channel_of_four_texels_from_the_lower_left_round() {
    let at = |lane: usize| ((lane % 3) as f32, 0.0);
    let round =
        |x: u32, c: u32| [(x, 1), (x + 1, 1), (x + 1, 0), (x, 0)].map(|(x, y)| texel(x, y, c));
    let mut wave = between(at);
    run(&mut wave, GATHER_LZ).unwrap();
    for lane in active() {
        assert_eq!(
            data(&wave, lane, 4),
            round(lane as u32 % 3, 0),
            "lane {lane}"
        );
    }
    assert_eq!(data(&wave, 1, 4), [UNTOUCHED; 4], "a lane not active");
    // The channel the dmask names, after the selects: z reads y's.
    let t = t_words(WIDTH, HEIGHT, [4, 5, 5, 7], (0, 0), 9);
    let mut nsa = decoyed(between(at));
    nsa.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
    nsa.images = vec![image(t, WIDTH, HEIGHT)];
    run(&mut nsa, GATHER_LZ_Z_NSA).unwrap();
    assert_eq!(data(&nsa, 5, 4), round(2, 1));
    // The filters are not looked at (point, one of each kind, anisotropic
    // point), nor is the anisotropy ratio; the addressing is.
    let edge = between(|_| (3.0, 0.0));
    for (filters, ratio) in [
        (0, 0),
        (1 << 20, 0),
        (1 << 22, 4 << 9),
        (2 << 20 | 2 << 22, 0),
    ] {
        let mut any = edge.clone();
        any.sgprs[S_SGPR] |= ratio;
        any.sgprs[S_SGPR + 2] = filters;
        run(&mut any, GATHER_LZ).unwrap();
        assert_eq!(
            data(&any, 0, 4),
            [(3, 1), (3, 1), (3, 0), (3, 0)].map(|(x, y)| texel(x, y, 0)),
            "filters {filters:#x}, ratio {ratio:#x}"
        );
    }
    let mut wrapped = edge;
    wrapped.sgprs[S_SGPR] = TEX_WRAP | TEX_CLAMP_LAST_TEXEL << 3;
    run(&mut wrapped, GATHER_LZ).unwrap();
    assert_eq!(
        data(&wrapped, 0, 4),
        [(3, 1), (0, 1), (0, 0), (3, 0)].map(|(x, y)| texel(x, y, 0))
    );
    // A gather's assumed result is for the gathers of a pyramid only.
    let mut assumed = between(at);
    assumed.gather_assumed = Some(FAR_DEPTH);
    run(&mut assumed, GATHER_LZ).unwrap();
    assert!(results(&assumed) == results(&wave));
}

#[test]
fn a_gathers_offsets_move_its_texels_across_and_down() {
    // The taps of (0, 0) moved: signed, each of six bits, those beside them
    // and the third byte of no use.
    let held = |x: i32, y: i32| (x as u32 & 0x3f) | (y as u32 & 0x3f) << 8 | 0xff00_c0c0;
    for (x, y) in [
        (0, 0),
        (1, 0),
        (2, -1),
        (-1, 1),
        (3, 0),
        (31, 31),
        (-32, -32),
    ] {
        let mut wave = between(|_| (0.0, 0.0));
        for lane in 0..LANES {
            let [u, v] = [0, 1].map(|reg| wave.vgpr(reg, lane));
            for (reg, of) in (0..).zip([held(x, y) | 0x3f << 16, u, v]) {
                wave.set_vgpr(reg, lane, of);
            }
        }
        run(&mut wave, GATHER_O).unwrap();
        let inside = |at: i32, size: u32| at.clamp(0, size as i32 - 1) as u32;
        let want = [(0, 1), (1, 1), (1, 0), (0, 0)]
            .map(|(i, j)| texel(inside(x + i, WIDTH), inside(y + j, HEIGHT), 0));
        for lane in active() {
            assert_eq!(data(&wave, lane, 4), want, "({x}, {y})");
        }
        assert_eq!(data(&wave, 1, 4), [UNTOUCHED; 4], "a lane not active");
    }
    // Beside 16-bit coordinates, both 0.5: between texels 1 and 2 across.
    let mut halves = between(|_| (0.0, 0.0));
    for lane in 0..LANES {
        halves.set_vgpr(0, lane, 0x3800_3800);
        halves.set_vgpr(3, lane, held(1, 0));
    }
    run(&mut halves, GATHER_O_Z_A16).unwrap();
    let want = [(2, 1), (3, 1), (3, 0), (2, 0)].map(|(x, y)| texel(x, y, 2));
    assert_eq!(data(&halves, 0, 4), want);
}

#[test]
fn a_gather_of_an_array_is_of_the_layer_its_third_coordinate_names() {
    let middle = 0.5f32.to_bits();
    for (layer, named) in [(-1.0f32, 0), (0.0, 0), (1.2, 1), (2.5, 2), (9.0, 2)] {
        let moved = 1 | 0x3f << 8;
        let mut wave = wave_of(Shape::Layers, CLAMPED, |_| {
            [middle, middle, layer.to_bits(), moved]
        });
        let mut over = wave.clone();
        run(&mut wave, GATHER_ARRAY).unwrap();
        run(&mut over, GATHER_O_ARRAY).unwrap();
        let round = |x: u32, y: u32| {
            [(x, y + 1), (x + 1, y + 1), (x + 1, y), (x, y)]
                .map(|(x, y)| value(0, [x, y, named]).to_bits())
        };
        for lane in active() {
            assert_eq!(data(&wave, lane, 4), round(1, 1), "layer {layer}");
            assert_eq!(data(&over, lane, 4), round(2, 0), "layer {layer}, moved");
        }
    }
    let nan = wave_of(Shape::Layers, CLAMPED, |_| {
        [middle, middle, f32::NAN.to_bits()]
    });
    refused(nan, GATHER_ARRAY, float::NAN, "a NaN layer");
}

#[test]
fn each_access_is_refused_by_name_and_writes_nothing() {
    let backwards = t_words(2 * WIDTH, 2 * HEIGHT, [4, 5, 6, 7], (1, 0), 9);
    let array = t_words(WIDTH, HEIGHT, [4, 5, 6, 7], (0, 0), 13);
    let mut named = BTreeSet::new();
    for line in ALL {
        let mut access = |case: &str, want: Refusal, change: &dyn Fn(&mut Wave64)| {
            let mut wave = between(|_| (0.0, 0.0));
            change(&mut wave);
            let before = wave.images.clone();
            let vgprs = results(&wave);
            assert_eq!(refusal(run(&mut wave, line)), want, "{}: {case}", line.0);
            assert!(wave.images == before && results(&wave) == vgprs, "{case}");
            named.insert(case.to_string());
        };
        let through = |t: [u32; 8]| {
            move |wave: &mut Wave64| {
                wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
                wave.images = vec![image(t, WIDTH, HEIGHT)];
            }
        };
        access("no image", NOT_GIVEN, &|wave| wave.images.clear());
        access("another T#", NOT_GIVEN, &|wave| wave.sgprs[T_SGPR + 7] ^= 1);
        access("an array", TEXTURE_FORM, &through(array));
        access("levels out of order", TEXTURE_FORM, &through(backwards));
        if line != LOAD && line != STORE {
            access("a depth compare", SAMPLER_FORM, &|wave| {
                wave.sgprs[S_SGPR] |= 1 << 12
            });
            // One lane of several, so the others' results are held back.
            access("a NaN", float::NAN, &|wave| {
                wave.set_vgpr(1, 32, f32::NAN.to_bits())
            });
        }
        // With no lane active nothing is read, so nothing is refused.
        let mut idle = Wave64::new();
        idle.writable = true;
        run(&mut idle, line).unwrap();
    }
    assert_eq!(named.len(), 6);
}

/// `wave` with its image given for a T# of levels 1 to 3 instead: the test
/// image's size is level 1's alone, each of its sides rounded down.
fn of_several_levels(wave: Wave64) -> Wave64 {
    let t = t_words(2 * WIDTH + 1, 2 * HEIGHT + 1, [4, 5, 6, 7], (1, 3), 9);
    given(wave, image(t, WIDTH, HEIGHT))
}

/// Where `line` reads a texel inside the image, or stores one.
fn inside(line: Line) -> Wave64 {
    match line == LOAD || line == STORE {
        true => placed(|lane| (lane as u32 % WIDTH, 1)),
        false => between(|lane| ((lane % 3) as f32, 0.0)),
    }
}

#[test]
fn a_load_and_the_level_zero_reads_take_the_base_level_of_several() {
    for line in [LOAD, SAMPLE_LZ, GATHER_LZ] {
        let mut one = inside(line);
        let mut several = of_several_levels(one.clone());
        run(&mut one, line).unwrap();
        run(&mut several, line).unwrap();
        assert!(results(&several) == results(&one), "{}", line.0);
        assert_ne!(one.vgpr(4, 5), UNTOUCHED, "{}", line.0);

        // All three levels given: 4 by 2, 2 by 1 and 1 by 1 texels.
        let t = several.images[0].t;
        let mut all = given(inside(line), image_of_levels(t, 3));
        run(&mut all, line).unwrap();
        assert!(results(&all) == results(&one), "{}", line.0);
        // Neither the base level alone nor all of them.
        for levels in [2, 4] {
            let some = given(inside(line), image_of_levels(t, levels));
            refused(some, line, NOT_GIVEN, line.0);
        }

        // An image of level 0's size is not the one read.
        let mut wrong = several;
        let t = wrong.images[0].t;
        wrong.images = vec![image(t, 2 * WIDTH + 1, 2 * HEIGHT + 1)];
        refused(wrong, line, NOT_GIVEN, line.0);
    }
    // The levels a sample may pick are all asked for.
    for (line, why) in [
        (SAMPLE, NOT_GIVEN),
        (SAMPLE_B, NOT_GIVEN),
        (SAMPLE_L, NOT_GIVEN),
        (STORE, LEVELS),
    ] {
        let wave = of_several_levels(inside(line));
        let before = wave.images.clone();
        let mut ran = wave.clone();
        assert_eq!(refusal(run(&mut ran, line)), why, "{}", line.0);
        assert!(ran.images == before);
        refused(wave, line, why, line.0);
    }
}

#[test]
fn an_s_sharp_that_moves_the_level_is_refused_for_several_levels_alone() {
    let with = |mut wave: Wave64, (word, bits): (usize, u32)| {
        wave.sgprs[S_SGPR + word] |= bits;
        wave
    };
    for line in [SAMPLE_LZ, GATHER_LZ] {
        let mut plain = inside(line);
        run(&mut plain, line).unwrap();
        // The least and the largest of MIN_LOD, LOD_BIAS and LOD_BIAS_SEC.
        for moved in [
            (1, 1),
            (1, 1 << 11),
            (2, 1),
            (2, 1 << 13),
            (2, 1 << 14),
            (2, 1 << 19),
        ] {
            let case = format!("{}, {moved:x?}", line.0);
            let wave = with(inside(line), moved);
            let mut one = wave.clone();
            run(&mut one, line).unwrap();
            assert!(results(&one) == results(&plain), "{case}");

            let several = of_several_levels(wave);
            refused(several.clone(), line, SAMPLER_FORM, &case);
            // After the image is looked for, before the coordinates are.
            let mut none = several.clone();
            none.images.clear();
            refused(none, line, NOT_GIVEN, &case);
            let mut nan = several;
            nan.set_vgpr(1, 0, f32::NAN.to_bits());
            refused(nan, line, SAMPLER_FORM, &case);
        }
        // What does not move level 0: MAX_LOD, PERF_MIP and PERF_Z, each mip
        // filter and MIP_POINT_PRECLAMP.
        for still in [
            (1, 0xfff << 12),
            (1, 0xff << 24),
            (2, 1 << 26),
            (2, 2 << 26),
            (2, 1 << 28),
        ] {
            let mut wave = of_several_levels(with(inside(line), still));
            run(&mut wave, line).unwrap();
            assert!(results(&wave) == results(&plain), "{}, {still:x?}", line.0);
        }
    }
}
