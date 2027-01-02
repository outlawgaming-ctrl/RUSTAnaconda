//! Views of no resource (docs/shader-draw-form.md §12.4 step 122).

use super::access::{placed, LOAD, STORE};
use super::address::{quads, SIZE};
use super::*;

/// The T# of each shape's null view, as the host writes it: one texel of
/// 8_8_8_8_UNORM at address 0 with the selects x, y, z and w, its type, and
/// `ANUL` in the dword of its compression data's address.
const WORDS: [(Shape, [u32; 8]); 4] = [
    (Shape::Line, of_type(8)),
    (Shape::Plane, of_type(9)),
    (Shape::Volume, of_type(10)),
    (Shape::Layers, of_type(13)),
];

const fn of_type(kind: u32) -> [u32; 8] {
    let selects = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    // `RESOURCE_LEVEL` is bit 31 of word 2.
    let level = 1 << 31;
    let mark = u32::from_le_bytes(*b"ANUL");
    [0, 56 << 20, level, selects | kind << 28, 0, 0, 0, mark]
}

/// Runs `line` with the dim field of `shape`, its addresses in v0 and on.
fn run_shaped(wave: &mut Wave64, line: Line, shape: Shape) {
    let dim = [0, 1, 2, 5][shape as usize];
    let words = [line.1[0] & !(7 << 3) | dim << 3, line.1[1], ENDPGM.1[0]];
    let ran = wave.run(&words, STEP_LIMIT);
    ran.unwrap_or_else(|stop| panic!("{shape:?}, {}: {stop}", line.0));
}

/// A wave of every lane with the null view of `shape`, given as the one texel
/// of zeros its T# is over; `at(l)` in lane `l`'s v0 to v3.
fn over_null(shape: Shape, at: impl Fn(usize) -> u32) -> Wave64 {
    let null = Image {
        t: shape.null(),
        width: 1,
        height: 1,
        depth: 1,
        texels: [[0; CHANNELS]].into(),
    };
    let mut wave = quads(given(placed(|_| (0, 0)), null));
    for lane in 0..LANES {
        for reg in 0..4 {
            wave.set_vgpr(reg, lane, at(lane));
        }
    }
    wave
}

/// What this proves: each shape's null view has one T#, which reads as an
/// image an access of that shape runs over, and no other T# is taken for it:
/// not eight zero dwords, not the same image at address 0 without the mark,
/// and not one of another bit anywhere.
#[test]
fn a_null_view_is_told_by_every_bit_of_its_descriptor() {
    for (shape, words) in WORDS {
        assert_eq!(shape.null(), words, "{shape:?}");
        assert_eq!(null_shape(words), Some(shape));
        let texture = Texture::of(words);
        assert_eq!((texture.base, texture.level_size()), (0, [1; 3]));
        for op in [ImageOp::Load, ImageOp::Sample, ImageOp::Store] {
            assert_eq!(texture.check_op(op, shape), Ok(()), "{shape:?} {op:?}");
        }
        assert_eq!(null_shape(texture.words()), None, "{shape:?} unmarked");
        for bit in 0..256 {
            let mut other = words;
            other[bit / 32] ^= 1 << (bit % 32);
            assert_ne!(null_shape(other), Some(shape), "{shape:?}, bit {bit}");
        }
    }
    assert_eq!(null_shape([0; 8]), None);
    assert_eq!(null_shape(plain_t()), None);
}

/// What this proves: every load, sample and gather through a null view gives
/// 0 in each channel, at its one texel and past it, and a store through it is
/// not there for a later load, nor counted as lanes meeting at a texel.
#[test]
fn a_null_view_reads_0_and_keeps_no_store() {
    const LOAD_LEVEL: Line = ("image_load_mip", &[0xf0041f08, 0x00020400]);
    const SAMPLE_LZ: Line = ("image_sample_lz", &[0xf09c0f08, 0x00820400]);
    const GATHER_LZ: Line = ("image_gather4_lz", &[0xf11c0108, 0x00820400]);
    const SAMPLE_B: Line = ("image_sample_b", &[0xf0940f08, 0x00820400]);
    let reads = [
        LOAD, LOAD_LEVEL, SAMPLE, SAMPLE_B, SAMPLE_L, SAMPLE_LZ, GATHER_LZ,
    ];
    let places = [0, 1, f32::to_bits(0.5), f32::to_bits(7.0)];
    for (shape, _) in WORDS {
        for line in reads {
            if line.0 == GATHER_LZ.0 && !matches!(shape, Shape::Plane | Shape::Layers) {
                continue;
            }
            let mut wave = over_null(shape, |lane| places[lane / 4 % places.len()]);
            run_shaped(&mut wave, line, shape);
            let left = results(&wave);
            assert!(left.iter().all(|&held| held == 0), "{shape:?}: {}", line.0);
        }
        // Every lane at the one texel.
        let mut wave = over_null(shape, |_| 0);
        let before = wave.images.clone();
        for lane in 0..LANES {
            for reg in 4..8 {
                wave.set_vgpr(reg, lane, f32::to_bits(1.0));
            }
        }
        run_shaped(&mut wave, STORE, shape);
        assert_eq!(wave.images, before, "{shape:?}: a store kept");
        assert_eq!(wave.lane_order_chosen, 0, "{shape:?}");
        run_shaped(&mut wave, LOAD, shape);
        assert!(results(&wave).iter().all(|&held| held == 0), "{shape:?}");
    }
}

/// What this proves: a null view has no side and no level, its first asked
/// about included; the same T# without the mark, a title's own at address 0,
/// keeps the size it says.
#[test]
fn a_null_view_has_no_size_and_an_image_at_address_0_keeps_its_own() {
    let asked = |t: [u32; 8]| {
        let mut wave = over_null(Shape::Plane, |lane| lane as u32);
        wave.sgprs[T_SGPR..T_SGPR + 8].copy_from_slice(&t);
        run(&mut wave, SIZE).unwrap();
        [0, 1].map(|lane| [4, 5, 6].map(|reg| wave.vgpr(reg, lane)))
    };
    let null = Shape::Plane.null();
    assert_eq!(asked(null), [[0; 3]; 2]);
    let unmarked = Texture::of(null).words();
    assert_eq!(asked(unmarked), [[1, 1, 1], [0, 0, 1]]);
}

/// What this proves: an atomic, whether it returns a value, for which Direct3D
/// has no rule, or none, whose write it discards, and a compare, which it gives
/// 0, are refused through a null view by name, and so is an access of another
/// shape.
#[test]
fn an_atomic_a_compare_and_another_shape_are_refused_through_a_null_view() {
    const ADD: Line = (
        "image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
        &[0xf0441108, 0x00020400],
    );
    const ADD_GLC: Line = (
        "image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm glc",
        &[0xf0443108, 0x00020400],
    );
    const COMPARE: Line = (
        "image_sample_c_lz v4, v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        &[0xf0bc0108, 0x00820400],
    );
    let mut wave = over_null(Shape::Plane, |_| 0);
    // A compute wave's: a pixel's gets no atomic's value.
    wave.pixel_quads = false;
    for line in [ADD, ADD_GLC] {
        refused(wave.clone(), line, TEXTURE_FORM, line.0);
    }
    // `SQ_TEX_DEPTH_COMPARE_LESS`.
    wave.sgprs[S_SGPR] |= 1 << 12;
    refused(wave, COMPARE, TEXTURE_FORM, COMPARE.0);
    let wave = over_null(Shape::Volume, |_| 0);
    refused(wave, LOAD, TEXTURE_FORM, "a 2D load of a 3D null view");
}
