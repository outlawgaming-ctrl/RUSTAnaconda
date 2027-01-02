use super::*;
use crate::container::PIXEL_LAUNCH;
use crate::{
    lower, lower_compute, lower_lane, lower_lane_with, lower_quad, LaneLaunch, Launch, Lowered,
    Slot, Stop,
};
use anaconda_wave::float;
use anaconda_wave::image::{
    ImageSite, Load, LoadBase, Shape, Texels, Word, TEXTURE_FORM, TEXTURE_SGPRS,
};
use anaconda_wave::input::Param;
use anaconda_wave::launch::{HELPER_STORE, LOD_FROM_QUAD};
use anaconda_wave::store::{ATOMIC_RETURN, PIXEL_RETURN, READ_ONLY};
use anaconda_wave::Error;
use std::sync::Arc;

/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// Enough steps for each program here.
const STEPS: u32 = 64;

/// `s_mov_b64 s[12:13], exec`, `s_wqm_b64 exec, exec`.
const SAVE_AND_WIDEN: [u32; 2] = [0xbe8c_047e, 0xbefe_0a7e];
/// `s_load_dwordx8 s[4:11], s[0:1], 0x20`: the T#, through launch SGPR 0
/// with a high half the program sets to 0 (below).
const LOAD_T: [u32; 2] = [0xf40c_0100, 0xfa00_0020];
/// `s_mov_b32 s1, 0`.
const HIGH_ZERO: u32 = 0xbe81_0380;
/// `v_interp_p1_f32 v2, v0, attr0.x`, `v_interp_p2_f32 v2, v1, attr0.x`.
const U: [u32; 2] = [0xc808_0000, 0xc809_0001];
/// `v_interp_p1_f32 v3, v0, attr0.y`, `v_interp_p2_f32 v3, v1, attr0.y`.
const V: [u32; 2] = [0xc80c_0100, 0xc80d_0101];
/// `s_and_b64 exec, exec, s[12:13]`.
const NARROW: u32 = 0x87fe_0c7e;
/// `s_mov_b32 s16..s19`, the title's S#: aniso bilinear, wrap.
const SAMPLER: [u32; 7] = [
    0xbe90_03ff,
    0x400,
    0xbe91_03ff,
    0x00c0_0000,
    0xbe92_03ff,
    0x18f0_0000,
    0xbe93_0380,
];
/// `s_waitcnt lgkmcnt(0)`.
const WAIT: u32 = 0xbf8c_c07f;
/// `image_sample v[11:12], v[2:3], s[4:11], s[16:19] dmask:0x3`, 2D.
const SAMPLE: [u32; 2] = [0xf080_0308, 0x0081_0b02];
/// `image_sample_b v[11:12], [v4, v2, v3], s[4:11], s[16:19] dmask:0x3`: the
/// bias is in v4.
const SAMPLE_B: [u32; 3] = [0xf094_030a, 0x0081_0b04, 0x0000_0302];
/// `exp mrt0 v0, v1, v11, v12 done vm`.
const EXPORT: [u32; 2] = [0xf800_180f, 0x0c0b_0100];

/// A program shaped as the title's sampling pixel: the T# from a table,
/// both coordinates interpolated, the title's S#, then the sample, with
/// `before` in front of the sample.
fn title_shaped(before: &[u32]) -> Vec<u32> {
    title_shaped_by(before, &SAMPLE)
}

/// [`title_shaped`] with `sample` in the sample's place.
fn title_shaped_by(before: &[u32], sample: &[u32]) -> Vec<u32> {
    let mut p = Vec::new();
    p.extend(SAVE_AND_WIDEN);
    p.push(HIGH_ZERO);
    p.extend(LOAD_T);
    p.extend(U);
    p.extend(V);
    p.push(NARROW);
    p.extend(SAMPLER);
    p.push(WAIT);
    p.extend(before);
    p.extend(sample);
    p.extend(EXPORT);
    p.push(ENDPGM);
    p
}

/// `program` lowered as the pixel entry lowers it: quads, I and J in v0
/// and v1.
fn pixel(program: &[u32]) -> Lowered {
    pixel_of(program, Wave::Wave64)
}

/// [`PIXEL_LAUNCH`] of a wave of `wave`.
fn launch_of(wave: Wave) -> LaneLaunch {
    LaneLaunch {
        wave,
        ..PIXEL_LAUNCH
    }
}

/// [`pixel`] of a wave of `wave`.
fn pixel_of(program: &[u32], wave: Wave) -> Lowered {
    lower_lane_with(program, STEPS, launch_of(wave))
}

/// `program`, its EXEC operations those of a wave of 32 lanes: each of the
/// one dword EXEC has there, and s12 alone the mask kept of it.
fn narrowed(mut program: Vec<u32>) -> Vec<u32> {
    for word in &mut program {
        *word = match *word {
            0xbe8c_047e => 0xbe8c_037e,
            0xbefe_0a7e => 0xbefe_097e,
            0xbefe_040c => 0xbefe_030c,
            NARROW => 0x877e_0c7e,
            0x88fe_0c7e => 0x887e_0c7e,
            0x87fe_0c0c => 0x877e_0c0c,
            0x85fe_0c7e => 0x857e_0c7e,
            word => word,
        };
    }
    program
}

/// The refusals `lowered` can stop with.
fn refusals(lowered: &Lowered) -> Vec<Refusal> {
    lowered
        .stops()
        .iter()
        .filter_map(|stop| match stop {
            Stop::Program(Error::Refused { refusal, .. }) => Some(*refusal),
            _ => None,
        })
        .collect()
}

/// An image loaded from through the T# at byte `offset` off launch SGPR 0, its
/// high half the next when `paired`.
fn read(paired: bool, offset: u32) -> ImageUse {
    ImageUse {
        site: ImageSite::through(0, paired, offset),
        shape: Shape::Plane,
        stored: false,
        texels: Texels::Either,
        sampled: false,
        levels: false,
    }
}

/// [`read`]'s image through a high half of 0, read by a sample that picks no
/// level.
fn filtered(offset: u32) -> ImageUse {
    ImageUse {
        texels: Texels::Floats,
        ..read(false, offset)
    }
}

/// [`read`]'s image, read by an `image_sample`.
fn sampled(paired: bool, offset: u32) -> ImageUse {
    ImageUse {
        texels: Texels::Floats,
        sampled: true,
        levels: true,
        ..read(paired, offset)
    }
}

/// [`read`]'s image through a high half of 0, stored to.
fn stored(offset: u32) -> ImageUse {
    ImageUse {
        stored: true,
        ..read(false, offset)
    }
}

/// [`stored`]'s image, named by an atomic.
fn counted(offset: u32) -> ImageUse {
    ImageUse {
        texels: Texels::Counted,
        ..stored(offset)
    }
}

/// Whether `lowered` reads the barycentrics' derivatives: its sample's
/// footprint is formed from the interpolation, not refused outright.
fn analytic(lowered: &Lowered) -> bool {
    lowered
        .layout
        .slots()
        .iter()
        .any(|slot| matches!(slot, Slot::Derivative(_)))
}

#[test]
fn the_title_shaped_sample_lowers_to_loads_of_its_image() {
    for lowered in [
        pixel(&title_shaped(&[])),
        pixel_of(&narrowed(title_shaped(&[])), Wave::Wave32),
    ] {
        is_title_shaped(&lowered);
    }
}

/// Checks `lowered` is [`title_shaped`]'s lowering, its sample's footprint
/// its interpolation's.
fn is_title_shaped(lowered: &Lowered) {
    let own = &lowered.program;
    assert_eq!(own.matches("image_filtered(image0").count(), 1, "{own}");
    assert!(!own.contains("Sample"), "no host sampler: {own}");
    assert!(own.contains("Texture2D<float4> image0 : register(t7);"));
    assert!(lowered.approximations().contains(&"image_sample"));
    assert_eq!(lowered.images(), [sampled(false, 0x20)]);
    assert!(analytic(lowered));
    assert!(!refusals(lowered).contains(&DESCRIPTOR_NOT_TRACED));
}

#[test]
fn a_t_sharp_through_a_launch_pair_names_both_halves() {
    let mut program = title_shaped(&[]);
    program.retain(|&w| w != HIGH_ZERO);
    let lowered = pixel(&program);
    assert_eq!(lowered.images(), [sampled(true, 0x20)]);
}

#[test]
fn a_program_that_samples_nothing_declares_no_image() {
    let lowered = pixel(&[U[0], U[1], ENDPGM]);
    assert!(lowered.images().is_empty());
    assert!(!lowered.program.contains("image0"));
    assert!(!lowered.program.contains("IMAGE_SNAP_LIMIT"));
    assert!(!analytic(&lowered));
}

#[test]
fn a_footprint_is_of_the_registers_named() {
    // v interpolated into v5, v3 never, and `image_sample v[11:12],
    // [v2, v5], s[4:11], s[16:19] dmask:0x3`.
    const V5: [u32; 2] = [0xc814_0100, 0xc815_0101];
    const SAMPLE_V5: [u32; 3] = [0xf080_030a, 0x0081_0b02, 5];
    let apart = |before: &[u32]| {
        let mut p = title_shaped(before);
        let v = p.iter().position(|&w| w == V[0]).unwrap();
        p[v..v + 2].copy_from_slice(&V5);
        let sample = p.iter().position(|&w| w == SAMPLE[0]).unwrap();
        p.splice(sample..sample + 2, SAMPLE_V5);
        pixel(&p)
    };
    // v_mov_b32 v3, v4, then v_mov_b32 v5, v4, before the sample.
    assert!(analytic(&apart(&[])) && analytic(&apart(&[0x7e06_0304])));
    let rewritten = apart(&[0x7e0a_0304]);
    assert!(!analytic(&rewritten) && refusals(&rewritten).contains(&LOD_FROM_QUAD));
}

#[test]
fn a_t_sharp_at_an_address_of_any_launch_sgprs_is_followed() {
    let with = |words: &[u32], word: u32| {
        let mut program = title_shaped(&[]);
        let at = program.iter().position(|&w| w == words[0]).unwrap();
        program[at + words.len() - 1] = word;
        pixel(&program)
    };
    let site = |base: [Word; 2], register| ImageSite {
        steps: Arc::new([]),
        load: Load {
            base: LoadBase::Pointer(base),
            offset: 0x20,
            register,
            count: TEXTURE_SGPRS,
        },
    };
    let zero = Word::Constant(0);
    // s_mov_b32 s1, s2: the high half another launch SGPR than the next.
    let lowered = with(&[HIGH_ZERO], 0xbe81_0302);
    let found = &lowered.images()[0].site;
    assert_eq!(*found, site([Word::Launch(0), Word::Launch(2)], zero));
    // s_load_dwordx8 s[4:11], s[0:1], s20 offset:0x20.
    let lowered = with(&LOAD_T, 0x2800_0020);
    let found = &lowered.images()[0].site;
    assert_eq!(*found, site([Word::Launch(0), zero], Word::Launch(20)));
}

#[test]
fn an_image_access_stops_with_what_its_t_sharp_rests_on() {
    let high = |word: u32| {
        let mut program = title_shaped(&[]);
        let at = program.iter().position(|&w| w == HIGH_ZERO).unwrap();
        program[at] = word;
        pixel(&program)
    };
    // v_readfirstlane_b32 s1, v4, and s_mov_b32 s1, vcc_lo.
    for (word, leaf) in [(0x7e02_0504, Leaf::Vector), (0xbe81_036a, Leaf::Vcc)] {
        let lowered = high(word);
        assert!(lowered.images().is_empty());
        assert!(refusals(&lowered).contains(&leaf.refusal()));
        let name = format!("image_sample ({})", leaf.refusal());
        assert!(lowered.stops_by_name().contains_key(&name), "{name}");
    }
    // s_mov_b32 s5, 0: a dword of the T# that is no load's.
    let lowered = pixel(&title_shaped(&[0xbe85_0380]));
    assert!(refusals(&lowered).contains(&DESCRIPTOR_NOT_TRACED));
}

#[test]
fn each_link_of_the_interpolation_chain_is_needed_for_its_footprint() {
    assert!(analytic(&pixel(&title_shaped(&[]))));
    // Each breaks one clause of `coordinates`' rule; the sample still
    // lowers, its footprint refused (LOD_FROM_QUAD) for every lane.
    let between_u = |inst: u32| {
        let mut p = title_shaped(&[]);
        let at = p.iter().position(|&w| w == U[1]).unwrap();
        p.insert(at, inst);
        p
    };
    let in_place_of = |word: u32, with: &[u32]| {
        let mut p = title_shaped(&[]);
        let at = p.iter().position(|&w| w == word).unwrap();
        p.splice(at..=at, with.iter().copied());
        p
    };
    // v_interp_p1ll_f16 v2, v0, attr0.x, and v_interp_p2_f16 v2, v1,
    // attr0.x, v2: u's two links in half floats.
    const HALF_P1: [u32; 2] = [0xd742_0002, 0x0002_0000];
    const HALF_P2: [u32; 2] = [0xd75a_0002, 0x040a_0200];
    let broken: [(&str, Vec<u32>); 19] = [
        // v_mov_b32 v1, v4 between u's p1 and p2: J is not as given.
        ("J rewritten before p2", between_u(0x7e02_0304)),
        // s_mov_b64 exec, s[12:13] between u's p1 and p2.
        ("exec set inside the chain", between_u(0xbefe_040c)),
        // s_cbranch_scc0 over an s_nop: the sample is past a join.
        ("past a join", title_shaped(&[0xbf84_0001, 0xbf80_0000])),
        ("jumped into", {
            // s_cbranch_scc0 back to the s_waitcnt, after the export.
            let mut p = title_shaped(&[]);
            let wait = p.iter().position(|&w| w == WAIT).unwrap();
            let branch = p.len() - 1;
            let back = wait as i32 - (branch as i32 + 1);
            p.insert(branch, 0xbf84_0000 | (back as u32 & 0xffff));
            p
        }),
        // v_mov_b32 v2, v4: the last write to u is not the p2.
        ("u rewritten", title_shaped(&[0x7e04_0304])),
        // v_swap_b32 v9, v2: it writes its source as well.
        ("u exchanged", title_shaped(&[0x7e12_cb02])),
        // v_movreld_b32 v9, v4: M0 may name any register.
        ("any rewritten", title_shaped(&[0x7e12_8504])),
        ("I rewritten before p1", {
            let mut p = title_shaped(&[]);
            let at = p.iter().position(|&w| w == U[0]).unwrap();
            // v_mov_b32 v0, v4.
            p.insert(at, 0x7e00_0304);
            p
        }),
        // s_mov_b64 exec, s[12:13]: EXEC widened before the sample.
        ("exec set", title_shaped(&[0xbefe_040c])),
        // s_or_b64 exec, exec, s[12:13]: the lanes an `if` left out again.
        ("exec widened", title_shaped(&[0x88fe_0c7e])),
        // s_and_b64 exec, s[12:13], s[12:13]: of no mask that is EXEC.
        ("exec replaced", title_shaped(&[0x87fe_0c0c])),
        // s_cselect_b64 exec, exec, s[12:13]: one of two masks.
        ("exec selected", title_shaped(&[0x85fe_0c7e])),
        // The chain again, of half floats.
        ("u a half float", title_shaped(&[HALF_P1, HALF_P2].concat())),
        ("a half over u", title_shaped(&HALF_P2)),
        // One link alone a half float, the other as it was.
        ("u's p1 a half float", in_place_of(U[0], &HALF_P1)),
        ("u's p2 a half float", in_place_of(U[1], &HALF_P2)),
        ("p1 on J", in_place_of(U[0], &[0xc808_0001])),
        ("p2 on I", in_place_of(U[1], &[0xc809_0000])),
        // v_interp_p1_f32 v3, v0, attr0.x: p2 then reads attr0.y.
        ("channels differ", in_place_of(V[0], &[0xc80c_0000])),
    ];
    for (why, program) in broken {
        let narrow = pixel_of(&narrowed(program.clone()), Wave::Wave32);
        for (size, lowered) in [(64, pixel(&program)), (32, narrow)] {
            let case = format!("{why}, {size} lanes");
            assert_eq!(lowered.images().len(), 1, "{case}");
            assert!(!analytic(&lowered), "{case}");
            assert!(refusals(&lowered).contains(&LOD_FROM_QUAD), "{case}");
            assert!(lowered.needs_quad(), "{case}");
        }
    }
    // With no barycentrics launched there is nothing to form it from.
    let flat = lower_lane_with(
        &title_shaped(&[]),
        STEPS,
        LaneLaunch {
            pixel_quads: true,
            barycentrics: None,
            ..LaneLaunch::default()
        },
    );
    assert!(!analytic(&flat));
}

/// `v_mov_b32 v2, v4`: u is then computed, not interpolated.
const U_COMPUTED: u32 = 0x7e04_0304;

#[test]
fn a_lane_needs_its_quad_for_a_sample_of_computed_coordinates_only() {
    assert!(!pixel(&title_shaped(&[])).needs_quad());
    let computed = title_shaped(&[U_COMPUTED]);
    assert!(pixel(&computed).needs_quad());
    // A biased one is as a plain one.
    assert!(!pixel(&title_shaped_by(&[], &SAMPLE_B)).needs_quad());
    assert!(pixel(&title_shaped_by(&[U_COMPUTED], &SAMPLE_B)).needs_quad());
    // Half coordinates, `v2.xy`, need it too: none is traced to what
    // interpolates it.
    assert!(pixel(&title_shaped_by(&[], &[SAMPLE[0], SAMPLE[1] | 1 << 30])).needs_quad());
    // A sample at level zero or at a given level looks at no footprint:
    // `image_sample_lz` and `image_sample_l` of the same data and place.
    for (word, image) in [
        (0xf09c_0308, filtered(0x20)),
        (0xf090_0308, sampled(false, 0x20)),
    ] {
        let one = pixel(&title_shaped_by(&[U_COMPUTED], &[word, SAMPLE[1]]));
        assert_eq!(one.images(), [image], "{word:#x}");
        assert!(!one.needs_quad(), "{word:#x}");
    }
    // One whose T# is not traced stops in the quad form too.
    let mut untraced = computed;
    untraced.retain(|&w| !LOAD_T.contains(&w));
    let untraced = pixel(&untraced);
    assert!(refusals(&untraced).contains(&DESCRIPTOR_NOT_TRACED));
    assert!(!untraced.needs_quad());
}

/// What this proves: a biased sample takes its footprint from the two
/// coordinates and its bias from the address VGPR before them, and looks at
/// a NaN there only where it has a level or taps to choose; a given level
/// comes from the one after them.
#[test]
fn a_bias_is_the_first_address_and_a_level_the_last() {
    let biased = pixel(&title_shaped_by(&[], &SAMPLE_B));
    assert!(analytic(&biased) && refusals(&biased).contains(&float::NAN));
    assert_eq!(biased.images(), [sampled(false, 0x20)]);
    let of = |lowered: &Lowered, vgpr| lowered.layout.first(Slot::Vgpr(vgpr)).unwrap();
    let hlsl = biased.hlsl();
    for line in [
        format!(
            "bool biased = image_given_level(ld({}u + lane), 16.0f, bias) || !image_chooses(16u, last);",
            of(&biased, 4)
        ),
        "uint3(dims, 1u), last, bias, reads))".to_string(),
        "dims, s, blends, reads, bits) && biased))".to_string(),
    ] {
        assert_eq!(hlsl.matches(&line).count(), 1, "{line}");
    }
    let place = |lowered: &Lowered| {
        let [u, v] = [2, 3].map(|vgpr| of(lowered, vgpr));
        format!("image_filtered(image0, uint2(ld({u}u + lane), ld({v}u + lane)), dims")
    };
    assert!(hlsl.contains(&place(&biased)));

    let given = accessing(&SAMPLE_L);
    let hlsl = given.hlsl();
    let level = format!(
        "bool level_given = image_given_level(ld({}u + lane), 64.0f, lod) || last == 0u;",
        of(&given, 4)
    );
    for line in [level, place(&given)] {
        assert_eq!(hlsl.matches(&line).count(), 1, "{line}");
    }
}

#[test]
fn a_held_quads_footprint_is_the_difference_of_its_lanes_coordinates() {
    // Of interpolated coordinates too, as the interpreter takes it.
    for (wave, program) in [
        (Wave::Wave64, title_shaped(&[])),
        (Wave::Wave64, title_shaped(&[U_COMPUTED])),
        (Wave::Wave32, narrowed(title_shaped(&[]))),
        (Wave::Wave32, narrowed(title_shaped(&[U_COMPUTED]))),
    ] {
        let quad = lower_quad(&program, STEPS, launch_of(wave));
        let hlsl = quad.hlsl();
        let [u, v] = [2, 3].map(|reg| quad.layout.first(Slot::Vgpr(reg)).unwrap());
        let of = |to: &str| format!("asfloat(uint3(ld({u}u + left{to}), ld({v}u + left{to}), 0u))");
        for line in [
            "uint left = lane - lane % QUAD_LANES;".to_string(),
            format!("float3 at_left = {};", of("")),
            format!("precise float3 along_x = {} - at_left;", of(" + 1u")),
            format!("precise float3 along_y = {} - at_left;", of(" + 2u")),
        ] {
            assert_eq!(hlsl.matches(&line).count(), 1, "{line}");
        }
        assert!(!analytic(&quad));
        // One reason stands for both: the filters', and a footprint that is
        // not finite. None is for want of one.
        assert!(!hlsl.contains("&& image_chooses("), "{hlsl}");
    }
    assert!(pixel(&title_shaped(&[U_COMPUTED]))
        .hlsl()
        .contains("&& image_chooses("));
}

/// Every entry binds the images of its program, each finding its own list
/// in the launch block.
#[test]
fn each_entry_declares_its_images_and_finds_its_own_list() {
    let own_list = "images_at = LAUNCH_IMAGES + 1u;";
    let pixel = pixel(&title_shaped(&[]));
    let vertex = pixel.vertex(&Launch::default()).unwrap();
    let launch = crate::PixelLaunch {
        barycentrics: Some(0),
    };
    let linkage = crate::Linkage {
        parameters: vec![0],
        handed_on: None,
    };
    let pixel = pixel.pixel(&linkage, &[], &launch).unwrap();
    let mesh = crate::lower_mesh(&title_shaped(&[]), STEPS);
    let mesh = mesh.mesh_waves().unwrap();
    // The waves' third region is past every register an image may have.
    assert!(mesh.contains("memory2 : register(t71);"));
    let compute = accessing(&LOAD).compute_waves(64).unwrap();
    for (entry, hlsl, of_pixel) in [
        ("vertex", vertex, false),
        ("pixel", pixel, true),
        ("mesh", mesh, false),
        ("compute", compute, false),
    ] {
        let declared = "Texture2D<float4> image0 : register(t7);";
        assert!(hlsl.contains(declared), "{entry}");
        assert_eq!(hlsl.contains(own_list), of_pixel, "{entry}");
    }
}

/// `image_load v[4:7], v[2:3], s[4:11] dmask:0xf unorm`, 2D as all here.
const LOAD: [u32; 2] = [0xf000_1f08, 0x0001_0402];
/// `image_store v[4:7], v[2:3], s[4:11] dmask:0xf unorm`.
const STORE: [u32; 2] = [0xf020_1f08, 0x0001_0402];
/// `image_atomic_umax v4, v[2:3], s[4:11] dmask:0x1 unorm`, and with `glc`.
const UMAX: [u32; 2] = [0xf05c_1108, 0x0001_0402];
const UMAX_GLC: [u32; 2] = [0xf05c_3108, 0x0001_0402];
/// `image_sample_lz v[4:7], v[2:3], s[4:11], s[16:19] dmask:0xf`.
const SAMPLE_LZ: [u32; 2] = [0xf09c_0f08, 0x0081_0402];
/// `image_sample_l v[4:7], v[2:4], s[4:11], s[16:19] dmask:0xf`.
const SAMPLE_L: [u32; 2] = [0xf090_0f08, 0x0081_0402];
/// `image_gather4_lz v[4:7], v[2:3], s[4:11], s[16:19] dmask:0x1`.
const GATHER_LZ: [u32; 2] = [0xf11c_0108, 0x0081_0402];
/// `image_gather4_lz_o v[4:7], v[2:4], s[4:11], s[16:19] dmask:0x1`: the
/// offsets are in v2.
const GATHER_LZ_O: [u32; 2] = [0xf15c_0108, 0x0081_0402];
/// `image_sample_c_lz v4, v[2:4], s[4:11], s[16:19] dmask:0x1`: the reference
/// is in v2.
const COMPARE_LZ: [u32; 2] = [0xf0bc_0108, 0x0081_0402];
/// `image_load_mip v[4:7], v[2:4], s[4:11] dmask:0xf unorm`: the level is in
/// v4.
const LOAD_MIP: [u32; 2] = [0xf004_1f08, 0x0001_0402];
/// `image_get_resinfo v[4:6], v2, s[4:11] dmask:0xb unorm`.
const GET_SIZE: [u32; 2] = [0xf038_1b08, 0x0001_0402];

/// The title-shaped T# and S# loads, then `accesses`, as a compute program.
fn accessing(accesses: &[u32]) -> Lowered {
    let mut p = vec![HIGH_ZERO];
    p.extend(LOAD_T);
    p.extend(SAMPLER);
    p.push(WAIT);
    p.extend(accesses);
    p.push(ENDPGM);
    lower_compute(&p, STEPS)
}

#[test]
fn each_access_declares_its_image_read_or_stored_to_and_is_counted() {
    let as_sampled = &["Texture2D<float4> image0 : register(t7);"][..];
    let as_read = &[
        as_sampled[0],
        "Texture2D<uint4> image0_integers : register(t77);",
    ][..];
    let as_stored = &[
        "RWTexture2D<float4> stored0 : register(u10);",
        "RWTexture2D<uint> stored0_integers : register(u26);",
    ][..];
    // Of any level, and of no footprint to assume.
    let of_a_level = ImageUse {
        levels: true,
        ..read(false, 0x20)
    };
    for (access, name, image, named) in [
        (LOAD, "image_load", as_read, read(false, 0x20)),
        (STORE, "image_store", as_stored, stored(0x20)),
        (UMAX, "image_atomic_umax", as_stored, counted(0x20)),
        (SAMPLE_LZ, "image_sample_lz", as_sampled, filtered(0x20)),
        (SAMPLE_L, "image_sample_l", as_sampled, sampled(false, 0x20)),
        (GATHER_LZ, "image_gather4_lz", as_sampled, filtered(0x20)),
        (COMPARE_LZ, "image_sample_c_lz", as_sampled, filtered(0x20)),
        (LOAD_MIP, "image_load_mip", as_read, of_a_level),
    ] {
        let lowered = accessing(&access);
        assert_eq!(lowered.images(), [named], "{name}");
        let own = lowered.hlsl();
        let declared: Vec<&str> = own
            .lines()
            .filter(|l| l.contains("image0") || l.contains("stored0"))
            .filter(|l| l.contains(" : register("))
            .collect();
        assert_eq!(declared, image, "{name}");
        assert_eq!(lowered.approximations(), [name]);
        // A load picks the declaration by its T#'s format: a software adapter
        // reads the same bits through either, so no graphics test shows it.
        let mut lines = own.lines().map(str::trim);
        let asks = lines.any(|line| line == "[branch] if (image_integers(4u))");
        let of_numbers = lines
            .nth(1)
            .is_some_and(|line| line.starts_with("bits = image0_integers.Load("));
        assert_eq!(asks && of_numbers, image == as_read, "{name}");
        assert!(!own.contains("Sample") && !own.contains("Gather"), "{own}");
        // No footprint is looked at, whatever the S#.
        assert!(!analytic(&lowered) && !refusals(&lowered).contains(&LOD_FROM_QUAD));
    }
    // In the same words, an image_sample does look at it, biased too.
    for access in [&SAMPLE[..], &SAMPLE_B] {
        assert!(refusals(&accessing(access)).contains(&LOD_FROM_QUAD));
    }
}

/// What this proves (§12.4 step 120): a read of 16 bits a result takes its
/// rounding from its T#, packs two to a VGPR and brings its helper once, and
/// no other read does; and the offsets of a gather are the signed six bits of
/// each of its first address's two low bytes, which go to its taps.
#[test]
fn a_read_of_16_bits_rounds_by_its_format_and_a_gather_moves_by_its_offsets() {
    let helper = "uint image_narrowed(uint at, uint value)";
    for (access, registers) in [(LOAD, 2), (SAMPLE_LZ, 2), (GATHER_LZ, 2), (COMPARE_LZ, 1)] {
        let whole = accessing(&access);
        assert!(!whole.hlsl().contains(helper));
        let narrow = [access[0], access[1] | 1 << 31];
        let text = accessing(&in_turn(&[(0x20, narrow), (0x40, narrow)])).program;
        assert_eq!(text.matches(helper).count(), 1);
        let written = |reg: u32| {
            text.contains(&format!(
                "lane_loaded[{}u + lane] = image_narrowed(4u, bits.",
                reg * 64
            ))
        };
        assert_eq!(
            (0..4).filter(|reg| written(*reg)).count(),
            registers,
            "{text}"
        );
    }
    // v2 holds the offsets, v3 and v4 the coordinates.
    let text = accessing(&GATHER_LZ_O).program;
    assert!(text.contains("<< 26u) >> 26u, int(") && text.contains("<< 18u) >> 26u)"));
}

/// What this proves: the size of an image is its T#'s alone, so no image is
/// bound; and it is counted approximate, as what the console gives for a level
/// past the last is assumed. A null view, told by every dword of its T#, has
/// no level (docs/shader-draw-form.md §12.4 step 122).
#[test]
fn the_size_of_an_image_binds_none() {
    let lowered = accessing(&GET_SIZE);
    assert!(lowered.images().is_empty());
    assert_eq!(lowered.approximations(), ["image_get_resinfo"]);
    assert!(refusals(&lowered).contains(&TEXTURE_FORM));
    let own = lowered.hlsl();
    assert!(!own.contains("image0"));
    let null = (4..).zip(Shape::Plane.null());
    let null: Vec<String> = null
        .map(|(sgpr, word)| format!("ld({sgpr}u) == {word}u"))
        .collect();
    assert!(own.contains(&format!("bool null_view = {};", null.join(" && "))));
    assert!(own.contains("uint count = null_view ? 0u : "));
}

/// What this proves: a sample of an image of one or three coordinates takes
/// its footprint of those, each traced to the channel it is interpolated
/// from, and no S# with anisotropic taps.
#[test]
fn a_footprint_is_of_each_coordinate_its_shape_has() {
    // `v_interp_p1_f32 v4, v0, attr0.z`, `v_interp_p2_f32 v4, v1, attr0.z`.
    const W: [u32; 2] = [0xc810_0200, 0xc811_0201];
    let sample = |dim: u32| [SAMPLE[0] & !(7 << 3) | dim << 3, SAMPLE[1]];
    for (dim, name, before, axes) in [(0, "1D", &[][..], 1), (2, "3D", &W, 3)] {
        let lowered = pixel(&title_shaped_by(before, &sample(dim)));
        assert!(analytic(&lowered) && !lowered.needs_quad(), "{name}");
        let held = |param| -> String {
            let one = |chan| match chan < axes {
                true => {
                    let slot = Slot::Attribute(0, chan, param);
                    format!("ld({}u + lane)", lowered.layout.first(slot).unwrap())
                }
                false => "0u".to_string(),
            };
            [0, 1, 2].map(one).join(", ")
        };
        let own = lowered.hlsl();
        for line in [
            format!("float3 p10 = asfloat(uint3({}));", held(Param::P10)),
            format!("float3 p20 = asfloat(uint3({}));", held(Param::P20)),
            " || image_aniso_ratio(16u) != 0u)".to_string(),
        ] {
            assert_eq!(own.matches(&line).count(), 1, "{name}: {line}");
        }
    }
    // The third coordinate is computed.
    assert!(pixel(&title_shaped_by(&[], &sample(2))).needs_quad());
    let plane = pixel(&title_shaped(&[])).hlsl();
    assert!(!plane.contains("|| image_aniso_ratio("));
}

/// What this proves: an access declares a texture of its instruction's shape,
/// and brings the filter helpers of no other; and one T# read as two shapes is
/// two images, as a declaration is of one.
#[test]
fn an_access_declares_a_texture_of_its_shape() {
    let shapes = [
        (Shape::Line, 0, "1D"),
        (Shape::Plane, 1, "2D"),
        (Shape::Volume, 2, "3D"),
        (Shape::Layers, 5, "2DArray"),
    ];
    // `dim` is bits 5:3 of the first dword.
    let of = |access: [u32; 2], dim: u32| [access[0] & !(7 << 3) | dim << 3, access[1]];
    for (shape, dim, name) in shapes {
        let lowered = accessing(&of(SAMPLE_LZ, dim));
        let image = ImageUse {
            shape,
            ..filtered(0x20)
        };
        assert_eq!(lowered.images(), [image]);
        let own = lowered.hlsl();
        let declared = format!("\nTexture{name}<float4> image0 : register(t7);");
        assert!(own.contains(&declared), "{own}");
        for (other, _, filtered) in shapes {
            let filter = format!("bool image_filtered(Texture{filtered}<float4> image, ");
            assert_eq!(own.contains(&filter), other == shape, "{name}: {filter}");
        }
        let own = accessing(&of(STORE, dim)).hlsl();
        let declared = format!("\nRWTexture{name}<float4> stored0 : register(u10);");
        assert!(own.contains(&declared), "{own}");
    }

    let accesses = [(0x20, of(LOAD, 2)), (0x20, LOAD), (0x20, of(LOAD, 2))];
    let volume = ImageUse {
        shape: Shape::Volume,
        ..read(false, 0x20)
    };
    let lowered = accessing(&in_turn(&accesses));
    assert_eq!(lowered.images(), [volume, read(false, 0x20)]);
}

#[test]
fn an_access_with_a_sampler_asks_whether_its_t_sharp_has_several_levels() {
    // The T# is in s[4:11]; of the S# in s[16:19], MIN_LOD and the two biases
    // move a level-zero read's level, and a second bias or the mip filter no
    // name has stops a sample that picks among them.
    let last = "uint last = image_field(4u, LAST_LEVEL) - image_field(4u, BASE_LEVEL);\n";
    let moved = "((ld(17u) & 4095u) | (ld(18u) & 1048575u)) != 0u";
    let unnamed =
        "image_field(16u, LOD_BIAS_SEC) != 0u || image_field(16u, MIP_FILTER) > MIP_LINEAR";
    for (access, not_run) in [
        (&SAMPLE[..], unnamed),
        (&SAMPLE_B, unnamed),
        (&SAMPLE_L, unnamed),
        (&SAMPLE_LZ, moved),
        (&GATHER_LZ, moved),
        (&COMPARE_LZ, moved),
    ] {
        let own = accessing(access).program;
        let stop =
            format!("if (refused == 0u && last != 0u && ({not_run}))\n{{\nrefused = 1u;\n}}\n");
        // After whether its image is given.
        let given = own.find("image_given(0u, 4u, dims)").expect("asked");
        assert!(own[given..].contains(&format!("{last}{stop}")), "{own}");
    }
    for access in [LOAD, STORE] {
        assert!(!accessing(&access)
            .program
            .contains("uint last = image_field"));
    }
}

/// What this proves: a depth compare alone runs through an S# of any compare,
/// stops by name at a T# it is not run for, and brings the helpers of its own
/// shapes; and every other program's text is without them.
#[test]
fn a_depth_compare_asks_its_t_sharp_and_brings_its_helpers_alone() {
    let blend = |name| format!("uint4 image_compared(Texture{name}<float4> image, ");
    let of_array = [COMPARE_LZ[0] | 4 << 3, COMPARE_LZ[1]];
    for (access, own, other) in [(COMPARE_LZ, "2D", "2DArray"), (of_array, "2DArray", "2D")] {
        let lowered = accessing(&access);
        assert!(refusals(&lowered).contains(&TEXTURE_FORM));
        let text = lowered.program;
        // The S#'s bits 14:12 are its compare.
        assert!(text.contains("if (!image_sampler_run(s & 4294938623u) || !run)"));
        let given = text.find("image_given(0u, 4u, dims)").expect("asked");
        let asked = text.find("if (refused == 0u && !image_compares(4u))");
        let last = text.find("uint last = image_field(4u, LAST_LEVEL)");
        assert!(Some(given) < asked && asked < last, "{text}");
        assert!(text.contains(&blend(own)) && !text.contains(&blend(other)));
    }
    let both = accessing(&in_turn(&[(0x20, COMPARE_LZ), (0x40, of_array)]));
    assert!(both.program.contains(&blend("2D")) && both.program.contains(&blend("2DArray")));

    for access in [LOAD, SAMPLE_LZ, SAMPLE_L, GATHER_LZ] {
        let lowered = accessing(&access);
        assert!(!refusals(&lowered).contains(&TEXTURE_FORM));
        let text = lowered.program;
        assert!(!text.contains("image_passed") && !text.contains("image_compares"));
        assert!(access == LOAD || text.contains("if (!image_sampler_run(s) || !run)"));
    }
}

/// What this proves: a sample whose footprint cannot be formed stops where it
/// has levels or taps to choose from, and reads one tap of the base level
/// where it has not; and a level-zero read does so whatever its coordinates.
#[test]
fn a_sample_with_no_footprint_stops_where_it_would_choose_by_it() {
    let chooses = "if (refused == 0u && image_chooses(16u, last))\n{\nrefused = 2u;\n}\n";
    let has = |lowered: Lowered| {
        [
            chooses,
            "image_blended(image0, 0u, corners, w, blends)",
            "image_filtered(image0, ",
        ]
        .map(|text| lowered.program.contains(text))
    };
    assert_eq!(has(accessing(&SAMPLE)), [true, true, false]);
    let mut interpolated = title_shaped(&[]);
    assert_eq!(has(pixel(&interpolated)), [false, false, true]);
    let sample = interpolated.iter().position(|&w| w == SAMPLE[0]).unwrap();
    interpolated[sample..sample + 2].copy_from_slice(&SAMPLE_LZ);
    assert_eq!(has(pixel(&interpolated)), [false, true, false]);
}

/// `s_load_dwordx8 s[4:11], s[0:1], offset`.
fn load_t(offset: u32) -> [u32; 2] {
    [LOAD_T[0], 0xfa00_0000 | offset]
}

/// Accesses of the T#s at `offsets`, in turn.
fn in_turn(accesses: &[(u32, [u32; 2])]) -> Vec<u32> {
    let one = |&(offset, access)| [load_t(offset), access].concat();
    accesses.iter().flat_map(one).collect()
}

/// What this proves: an image is `sampled` when any access of it picks among
/// its levels, and one of floats alone when samples alone name it, in either
/// order; and a sample asks for floats where the image may be of numbers.
#[test]
fn an_image_is_sampled_whatever_else_reads_it_too() {
    let lowered = accessing(&in_turn(&[
        (0x20, SAMPLE),
        (0x40, SAMPLE),
        (0x40, LOAD),
        (0x60, SAMPLE_LZ),
        (0x60, SAMPLE),
        (0x80, SAMPLE_LZ),
        (0x80, LOAD),
        (0xa0, LOAD),
        (0xa0, SAMPLE_LZ),
        (0xc0, LOAD),
    ]));
    let images = [
        sampled(false, 0x20),
        ImageUse {
            texels: Texels::Either,
            ..sampled(false, 0x40)
        },
        sampled(false, 0x60),
        read(false, 0x80),
        read(false, 0xa0),
        read(false, 0xc0),
    ];
    assert_eq!(lowered.images(), images);
    let refused = refusals(&lowered);
    let asked = refused.iter().filter(|r| **r == TEXTURE_FORM).count();
    assert_eq!(asked, 3, "{refused:?}");
}

/// What this proves: an image an atomic names is read by it, in either order
/// with a store of it, and no other is; each runs on the image of numbers, of
/// the one format it asks for; and an atomic with `glc` alone asks whether each
/// lane is inside its image.
#[test]
fn an_image_an_atomic_names_is_stored_to_as_any_other() {
    let lowered = accessing(&in_turn(&[
        (0x20, STORE),
        (0x20, UMAX),
        (0x40, UMAX),
        (0x40, STORE),
        (0x60, STORE),
    ]));
    assert_eq!(
        lowered.images(),
        [counted(0x20), counted(0x40), stored(0x60)]
    );
    let own = lowered.hlsl();
    for (named, times) in [
        ("InterlockedMax(stored0_integers[", 1),
        ("InterlockedMax(stored1_integers[", 1),
        ("InterlockedMax(", 2),
        ("stored0_integers[", 2),
        ("stored1_integers[", 2),
        ("stored2_integers[", 1),
    ] {
        assert_eq!(own.matches(named).count(), times, "{named}\n{own}");
    }
    let refused = refusals(&lowered);
    let asked = refused.iter().filter(|r| **r == TEXTURE_FORM).count();
    assert_eq!(asked, 2, "{refused:?}");
    assert!(!refused.contains(&ATOMIC_RETURN));
    let lowered = accessing(&UMAX_GLC);
    assert_eq!(lowered.images(), [counted(0x20)]);
    assert!(refusals(&lowered).contains(&ATOMIC_RETURN));
}

#[test]
fn each_image_is_bound_once_those_read_before_those_stored_to() {
    let lowered = accessing(&in_turn(&[
        (0x40, STORE),
        (0x60, SAMPLE_LZ),
        (0x80, STORE),
        (0x20, LOAD),
        (0x60, LOAD),
        (0x40, STORE),
    ]));
    let images = [
        read(false, 0x60),
        read(false, 0x20),
        stored(0x40),
        stored(0x80),
    ];
    assert_eq!(lowered.images(), images);
    let own = lowered.hlsl();
    // Each access names its own image, by its place in the block's list too.
    for (named, times) in [
        ("image_blended(image0, ", 1),
        ("image0.Load(", 1),
        ("image1.Load(", 1),
        ("image1_integers.Load(", 1),
        ("stored0[", 2),
        ("stored1[", 1),
        ("image_given(0u, 4u, dims)", 2),
        ("image_given(1u, 4u, dims)", 1),
        ("image_given(2u, 4u, dims)", 2),
        ("image_given(3u, 4u, dims)", 1),
        ("image1 : register(t8)", 1),
        ("stored1 : register(u11)", 1),
    ] {
        assert_eq!(own.matches(named).count(), times, "{named}\n{own}");
    }
}

#[test]
fn an_image_both_read_and_stored_to_is_refused_by_name() {
    for both in [
        [(0x40, LOAD), (0x40, STORE)],
        [(0x40, STORE), (0x40, LOAD)],
        [(0x40, UMAX), (0x40, LOAD)],
    ] {
        let lowered = accessing(&in_turn(&both));
        let refused = refusals(&lowered);
        let times = refused.iter().filter(|r| **r == READ_AND_STORED).count();
        assert_eq!(times, 2, "{refused:?}");
        assert!(lowered.images().is_empty(), "the host binds and notes none");
    }
    let apart = accessing(&in_turn(&[(0x40, LOAD), (0x60, STORE)]));
    assert!(!refusals(&apart).contains(&READ_AND_STORED));
}

#[test]
fn an_image_past_the_most_bound_is_refused_by_name() {
    for (access, most) in [(LOAD, IMAGES_READ), (STORE, IMAGES_STORED)] {
        let of = |count: usize| {
            let images: Vec<_> = (1..=count as u32).map(|n| (0x20 * n, access)).collect();
            let lowered = lower_compute(&naming(&images), STEPS);
            let refused = refusals(&lowered).contains(&TOO_MANY_IMAGES);
            // Direct3D has no register left for the later ones read again as
            // whole numbers.
            for (n, image) in lowered.images().iter().enumerate() {
                let either = image.stored || n < INTEGER_IMAGES_READ;
                assert_eq!(image.texels == Texels::Either, either, "{n}");
            }
            (lowered.images().len(), refused)
        };
        assert_eq!(of(most), (most, false));
        assert_eq!(of(most + 1), (most, true));
    }
}

#[test]
fn a_store_in_a_wave_without_writable_memory_is_refused_by_name() {
    for access in [STORE, UMAX, UMAX_GLC] {
        let program = naming(&[(0x60, LOAD), (0x40, access)]);
        // A vertex's lane, and a mesh wave.
        for lowered in [lower_lane(&program, STEPS), lower(&program, STEPS)] {
            assert!(refusals(&lowered).contains(&READ_ONLY));
            assert_eq!(lowered.images(), [read(false, 0x60)]);
        }
    }
}

/// A program of `accesses` of the T#s at their offsets, in turn.
fn naming(accesses: &[(u32, [u32; 2])]) -> Vec<u32> {
    [&[HIGH_ZERO][..], &in_turn(accesses), &[ENDPGM]].concat()
}

/// The two forms a pixel's program runs in: a lane, and a quad.
fn forms(program: &[u32]) -> [Lowered; 2] {
    [pixel(program), lower_quad(program, STEPS, PIXEL_LAUNCH)]
}

/// What this proves (§12.4 step 124): a pixel stores to images and counts in
/// them as a compute wave does, in both its forms, and an atomic that returns
/// stops by name there and asks for no image.
#[test]
fn a_pixels_stores_and_atomics_name_their_images() {
    for lowered in forms(&naming(&[(0x40, STORE), (0x60, UMAX), (0x80, LOAD)])) {
        let images = [read(false, 0x80), stored(0x40), counted(0x60)];
        assert_eq!(lowered.images(), images);
        let refused = refusals(&lowered);
        for never in [READ_ONLY, PIXEL_RETURN, ATOMIC_RETURN] {
            assert!(!refused.contains(&never), "{refused:?}");
        }
    }
    for lowered in forms(&naming(&[(0x40, UMAX_GLC)])) {
        assert!(refusals(&lowered).contains(&PIXEL_RETURN));
        assert!(lowered.images().is_empty());
    }
}

#[test]
fn a_pixel_that_reads_and_stores_to_one_image_keeps_its_reads() {
    for lowered in forms(&naming(&[(0x40, LOAD), (0x40, STORE), (0x60, STORE)])) {
        assert_eq!(lowered.images(), [read(false, 0x40), stored(0x60)]);
        let refused = refusals(&lowered);
        let times = refused.iter().filter(|r| **r == READ_AND_STORED).count();
        assert_eq!(times, 1, "{refused:?}");
    }
}

/// The run of a quad's wave for one of its pixels writes that pixel's lane
/// alone, and only such a wave's text says so.
#[test]
fn a_quads_wave_writes_for_the_pixel_that_runs_it() {
    const OWN: &str = "exec.x &= own_lanes;";
    const SET: &str = "own_lanes = 1u << own_lane;";
    const COVERED: &str = "covered = ld(EXEC);";
    let linkage = crate::Linkage {
        parameters: vec![0],
        handed_on: None,
    };
    let launch = crate::PixelLaunch {
        barycentrics: Some(0),
    };
    for (accesses, by_quad) in [
        (&[(0x40, STORE), (0x60, UMAX)][..], 2),
        (&[(0x40, LOAD)], 0),
    ] {
        let [lane, quad] = forms(&naming(accesses));
        for (lowered, writes) in [(lane, 0), (quad, by_quad)] {
            let entry = lowered.pixel(&linkage, &[], &launch).unwrap();
            let some = usize::from(writes != 0);
            for (text, times) in [(OWN, writes), (SET, some), (COVERED, some)] {
                assert_eq!(entry.matches(text).count(), times, "{text}\n{entry}");
            }
            let stops = refusals(&lowered).contains(&HELPER_STORE);
            assert_eq!(stops, accesses[0].1 == STORE);
        }
    }
}

#[test]
fn a_pixel_of_waves_of_32_lanes_samples_by_its_one_dword_of_exec() {
    let narrow = |before: &[u32]| narrowed(title_shaped(before));
    // s_and_b32 exec_lo, exec_lo, s12.
    const NARROW_LOW: u32 = 0x877e_0c7e;
    let shaped = pixel_of(&narrow(&[]), Wave::Wave32);
    assert_eq!(shaped.images(), pixel(&title_shaped(&[])).images());
    assert!(analytic(&shaped));
    for (why, before) in [
        ("s_or_saveexec_b32 s20, -1", 0xbe94_3dc1),
        ("s_or_b32 exec_lo, exec_lo, s12", 0x887e_0c7e),
        ("s_and_b32 exec_lo, s12, s12", 0x877e_0c0c),
    ] {
        // Each may give it lanes back before the sample.
        let widened = pixel_of(&narrow(&[before]), Wave::Wave32);
        assert!(!widened.images().is_empty(), "{why}");
        assert!(!analytic(&widened), "{why}");
        assert!(refusals(&widened).contains(&LOD_FROM_QUAD), "{why}");
    }
    // In a wave of 64 lanes that dword is half of EXEC.
    let half = pixel(&title_shaped(&[NARROW_LOW]));
    assert!(!half.images().is_empty());
    assert!(!analytic(&half));
}
