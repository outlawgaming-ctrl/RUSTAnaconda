//! Images of whole numbers: loads, stores and the atomics.

use super::access::{active, data, placed, texels, LOAD, STORE};
use super::*;
use crate::store;
use crate::store::{ATOMIC_RETURN, READ_ONLY, STORE_SELECT};

/// Each atomic run, returning its texel as it was, and what it leaves of a
/// texel of `old` for data of `value` and, for the compare, `compare`.
type After = fn(old: u32, value: u32, compare: u32) -> u32;
const ATOMICS: [(Line, After); 9] = [
    (SWAP_GLC, |_, value, _| value),
    (CMPSWAP_GLC, |old, value, compare| match old == compare {
        true => value,
        false => old,
    }),
    (
        (
            "image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0443108, 0x00020400],
        ),
        |old, value, _| old.wrapping_add(value),
    ),
    (
        (
            "image_atomic_sub v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0483108, 0x00020400],
        ),
        |old, value, _| old.wrapping_sub(value),
    ),
    (
        (
            "image_atomic_umin v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0543108, 0x00020400],
        ),
        |old, value, _| old.min(value),
    ),
    (UMAX_GLC, |old, value, _| old.max(value)),
    (
        (
            "image_atomic_and v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0603108, 0x00020400],
        ),
        |old, value, _| old & value,
    ),
    (
        (
            "image_atomic_or v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0643108, 0x00020400],
        ),
        |old, value, _| old | value,
    ),
    (
        (
            "image_atomic_xor v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf0683108, 0x00020400],
        ),
        |old, value, _| old ^ value,
    ),
];
const SWAP_GLC: Line = (
    "image_atomic_swap v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
    &[0xf03c3108, 0x00020400],
);
const CMPSWAP_GLC: Line = (
    "image_atomic_cmpswap v[4:5], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
    &[0xf0403308, 0x00020400],
);
pub(super) const UMAX_GLC: Line = (
    "image_atomic_umax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
    &[0xf05c3108, 0x00020400],
);
const SWAP: Line = (
    "image_atomic_swap v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf03c1108, 0x00020400],
);
const CMPSWAP: Line = (
    "image_atomic_cmpswap v[4:5], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf0401308, 0x00020400],
);
pub(super) const UMAX: Line = (
    "image_atomic_umax v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
    &[0xf05c1108, 0x00020400],
);

/// The texels of an image of whole numbers here, whose first is past the
/// largest an int holds: 10y + x + 0x8000_0000.
fn number(x: u32, y: u32) -> u32 {
    0x8000_0000 + 10 * y + x
}

/// The T# of the test image, of `format`, giving its one number, then 0, 0
/// and 1.
fn integer_t(format: u32) -> Texture {
    Texture {
        format,
        ..Texture::of(t_words(WIDTH, HEIGHT, [4, 0, 0, 1], (0, 0), 9))
    }
}

/// `wave` with an image of [`number`]s bound for `t`.
fn of_numbers(wave: Wave64, t: Texture) -> Wave64 {
    let [width, height, depth] = [t.width, t.height, t.depth];
    let texels = (0..depth)
        .flat_map(|_| (0..height).flat_map(|y| (0..width).map(move |x| number(x, y))))
        .map(|first| [first, 0, 0, 0]);
    let image = Image {
        t: t.words(),
        width,
        height,
        depth,
        texels: texels.collect(),
    };
    given(wave, image)
}

/// [`placed`] on an image of 32_UINT, v4 the lane's `value`, v5 `compare`.
pub(super) fn counting(at: impl Fn(usize) -> (u32, u32), value: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = of_numbers(placed(at), integer_t(FORMAT_32_UINT));
    for lane in 0..LANES {
        wave.set_vgpr(4, lane, value(lane));
        wave.set_vgpr(5, lane, number(2, 1));
    }
    wave
}

/// What this proves: a load gives a texel's number as it is, 1 for the
/// select of 1, and zeros past an edge; and a sample, a gather and a compare
/// are refused an integer image by name.
#[test]
fn a_load_gives_whole_numbers_and_no_sample_reads_them() {
    for format in INTEGER_FORMATS {
        let mut wave = of_numbers(placed(|lane| (lane as u32 % 32, 1)), integer_t(format));
        run(&mut wave, LOAD).unwrap();
        for lane in active() {
            let x = lane as u32 % 32;
            let first = if x < WIDTH { number(x, 1) } else { 0 };
            assert_eq!(data(&wave, lane, 4), [first, 0, 0, 1], "{format}, {x}");
        }
        let t = integer_t(format);
        for (_, op) in OPS {
            let sampled = op.samples();
            assert_eq!(
                t.check_op(op, Shape::Plane) == Err(TEXTURE_FORM),
                sampled
                    || matches!(op, ImageOp::Atomic(_)) && format != FORMAT_32_UINT
                    || op == ImageOp::Store && format == FORMAT_8_8_8_8_UINT,
                "{format} {op:?}"
            );
        }
        let wave = of_numbers(placed(|_| (0, 0)), t);
        refused(wave, SAMPLE, TEXTURE_FORM, "an integer image sampled");
    }
}

/// What this proves: a load gives each of a texel's four numbers by the T#'s
/// select of it.
#[test]
fn a_load_gives_the_four_whole_numbers_of_a_texel() {
    for (dst_sel, want) in [
        ([4, 5, 6, 7], [0, 1, 0xfe, 0xff]),
        ([6, 7, 1, 0], [0xfe, 0xff, 1, 0]),
    ] {
        let t = Texture {
            dst_sel,
            ..integer_t(FORMAT_8_8_8_8_UINT)
        };
        let mut wave = of_numbers(placed(|_| (1, 1)), t);
        wave.images[0].texels = vec![[0, 1, 0xfe, 0xff]; texels(&wave).len()].into();
        run(&mut wave, LOAD).unwrap();
        assert_eq!(data(&wave, 0, 4), want, "{dst_sel:?}");
    }
}

/// What this proves: a store writes the number, the largest of the format
/// for one past it, whatever bits a float would have there.
#[test]
fn a_store_writes_the_nearest_number_the_format_holds() {
    for (format, most) in [(5, 0xff), (11, 0xffff), (20, u32::MAX)] {
        for value in [0, 1, 0xfe, 0xff, 0x100, 0xffff, 0x1_0000, 0x7fc0_0001, !0] {
            let mut wave = of_numbers(placed(|_| (1, 1)), integer_t(format));
            wave.exec = 1;
            wave.set_vgpr(4, 0, value);
            run(&mut wave, STORE).unwrap();
            let want = [value.min(most), 0, 0, 0];
            assert_eq!(
                texels(&wave)[WIDTH as usize + 1],
                want,
                "{format} {value:#x}"
            );
            assert_eq!(texels(&wave)[0][0], number(0, 0));
        }
    }
}

/// What this proves: each atomic leaves its result in the texel and gives
/// the lane the number as it was, in the lanes of EXEC and no other texel.
#[test]
fn an_atomic_runs_on_its_lanes_texel_and_gives_it_as_it_was() {
    let at = |lane: usize| (lane as u32 % 4, lane as u32 / 32);
    for (line, after) in ATOMICS {
        for value in [0, 3, 0x8000_0005, u32::MAX] {
            let mut wave = counting(at, |_| value);
            wave.exec = 1 | 1 << 2 | 1 << 34 | 1 << 37;
            let before = texels(&wave).to_vec();
            run(&mut wave, line).unwrap();
            let mut want = before.clone();
            for lane in [0, 2, 34, 37] {
                let (x, y) = at(lane);
                let old = number(x, y);
                want[(WIDTH * y + x) as usize][0] = after(old, value, number(2, 1));
                assert_eq!(wave.vgpr(4, lane), old, "{} lane {lane}", line.0);
            }
            assert_eq!(texels(&wave), want, "{} of {value:#x}", line.0);
            assert_eq!(wave.vgpr(4, 1), value, "{}: a lane not active", line.0);
            assert_eq!(wave.vgpr(5, 0), number(2, 1), "{}: the compare", line.0);
            assert_eq!(wave.lane_order_chosen, 0, "{}", line.0);
        }
    }
}

/// What this proves: lanes at one texel run lowest first, each from what the
/// one before left; that order is counted where it shows alone; and without
/// `glc` no VGPR is written.
#[test]
fn lanes_at_one_texel_run_in_ascending_order_counted_where_it_shows() {
    let value = |lane: usize| number(2, 1) + lane as u32;
    for (line, counted, last) in [
        (UMAX_GLC, 1, value(63)),
        (SWAP_GLC, 1, value(63)),
        // The first lane writes what it compares with.
        (CMPSWAP_GLC, 1, value(5)),
        (UMAX, 0, value(63)),
        (SWAP, 1, value(63)),
        (CMPSWAP, 1, value(5)),
    ] {
        let mut wave = counting(|_| (2, 1), value);
        run(&mut wave, line).unwrap();
        assert_eq!(texels(&wave)[WIDTH as usize + 2][0], last, "{}", line.0);
        assert_eq!(wave.lane_order_chosen, counted, "{}", line.0);
        let got: Vec<u32> = active().map(|lane| wave.vgpr(4, lane)).collect();
        let first = number(2, 1);
        let want = match line.0.contains(" glc") {
            false => [0, 5, 32, 63].map(value),
            true if line == CMPSWAP_GLC => [first, first, value(5), value(5)],
            true => [first, value(0), value(5), value(32)],
        };
        assert_eq!(got, want, "{}", line.0);
    }
}

/// What this proves: an atomic past an edge writes nothing, and one that
/// returns is refused there before any lane writes.
#[test]
fn an_atomic_past_an_edge_writes_nothing_and_returns_nothing() {
    for past in [(WIDTH, 0), (0, HEIGHT), (u32::MAX, 1)] {
        let at = |lane: usize| if lane == 32 { past } else { (0, 0) };
        let mut wave = counting(at, |_| u32::MAX);
        run(&mut wave, UMAX).unwrap();
        let written = texels(&wave).iter().filter(|t| t[0] == u32::MAX).count();
        assert_eq!(written, 1, "{past:?}");
        let mut wave = counting(at, |_| u32::MAX);
        let images = wave.images.clone();
        refused(wave.clone(), UMAX_GLC, ATOMIC_RETURN, "past an edge");
        assert!(run(&mut wave, UMAX_GLC).is_err() && wave.images == images);
        // A lane past the edge that is not active is not looked at.
        let mut wave = counting(at, |_| u32::MAX);
        wave.exec = 1;
        run(&mut wave, UMAX_GLC).unwrap();
    }
}

/// What this proves: an atomic finds its texel in each shape, by half
/// numbers, and by VGPRs named one by one.
#[test]
fn an_atomic_runs_in_each_shape_and_by_each_kind_of_address() {
    let named = |line: Line, t: Texture, xyz: [u32; 3], want: usize| {
        let mut wave = of_numbers(placed(|_| (0, 0)), t);
        wave.exec = 1;
        for (reg, value) in (0..).zip(xyz) {
            wave.set_vgpr(reg, 0, value);
        }
        wave.set_vgpr(4, 0, u32::MAX);
        wave.set_vgpr(
            5,
            0,
            number(want as u32 % WIDTH, want as u32 / WIDTH % HEIGHT),
        );
        run(&mut wave, line).unwrap();
        let written = texels(&wave).iter().position(|t| t[0] == u32::MAX);
        assert_eq!(written, Some(want), "{}", line.0);
    };
    let plane = integer_t(FORMAT_32_UINT);
    let of = |kind, height, depth| Texture {
        kind,
        height,
        depth,
        ..plane
    };
    named(
        (
            "image_atomic_umax v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm glc",
            &[0xf05c3100, 0x00020400],
        ),
        of(8, 1, 1),
        [3, 9, 9],
        3,
    );
    named(
        (
            "image_atomic_umax v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_3D unorm glc",
            &[0xf05c3110, 0x00020400],
        ),
        of(10, HEIGHT, 3),
        [1, 0, 2],
        17,
    );
    named(
        (
            "image_atomic_umax v4, v[0:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_ARRAY unorm glc",
            &[0xf05c3128, 0x00020400],
        ),
        of(13, HEIGHT, 3),
        [2, 1, 1],
        14,
    );
    named(
        (
            "image_atomic_umax v4, [v0, v2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
            &[0xf05c310a, 0x00020400, 0x00000002],
        ),
        plane,
        [3, 9, 1],
        7,
    );
    named(
        (
            "image_atomic_umax v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm a16",
            &[0xf05c1108, 0x40020400],
        ),
        plane,
        [1 << 16 | 2, 9, 9],
        6,
    );
    named(
        (
            "image_atomic_cmpswap v[4:5], [v0, v2, v1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_3D unorm glc",
            &[0xf0403312, 0x00020400, 0x00000102],
        ),
        of(10, HEIGHT, 3),
        [1, 2, 1],
        21,
    );
    // Its two data VGPRs may end at v255.
    let mut wave = counting(|_| (2, 1), |_| 0);
    wave.exec = 1;
    wave.set_vgpr(254, 0, 7);
    wave.set_vgpr(255, 0, number(2, 1));
    let line = (
        "image_atomic_cmpswap v[254:255], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
        &[0xf0403308, 0x0002fe00][..],
    );
    run(&mut wave, line).unwrap();
    assert_eq!(texels(&wave)[WIDTH as usize + 2][0], 7);
    assert_eq!(wave.vgpr(254, 0), number(2, 1));
}

/// What this proves: an atomic is refused by name through another format than
/// 32_UINT, several levels, or another first select than x, and in a wave
/// that may not write.
#[test]
fn an_atomic_is_refused_through_what_it_is_not_run_for() {
    let t = integer_t(FORMAT_32_UINT);
    for (case, t, why) in [
        ("8_UINT", integer_t(5), TEXTURE_FORM),
        ("16_UINT", integer_t(11), TEXTURE_FORM),
        ("32_FLOAT", integer_t(22), TEXTURE_FORM),
        ("levels", Texture { last_level: 1, ..t }, LEVELS),
        (
            "select",
            Texture {
                dst_sel: [0, 4, 0, 1],
                ..t
            },
            STORE_SELECT,
        ),
    ] {
        for line in [UMAX, UMAX_GLC] {
            let wave = of_numbers(placed(|_| (0, 0)), t);
            refused(wave, line, why, case);
        }
    }
    let mut read_only = counting(|_| (0, 0), |_| 1);
    read_only.writable = false;
    refused(read_only, UMAX, READ_ONLY, "read-only");
    assert_eq!(Wave64::refusal(&decoded(UMAX)), Some(store::READ_ONLY));
    for (line, _) in ATOMICS {
        assert_eq!(Wave64::writable_refusal(&decoded(line)), None, "{}", line.0);
    }
}
