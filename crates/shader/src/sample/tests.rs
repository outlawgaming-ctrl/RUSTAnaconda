use super::*;
use crate::{lower_lane_with, DrawError, LaneLaunch, Launch, Lowered, Slot, Stop};
use anaconda_wave::launch::LOD_FROM_QUAD;
use anaconda_wave::Error;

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
/// `exp mrt0 v0, v1, v11, v12 done vm`.
const EXPORT: [u32; 2] = [0xf800_180f, 0x0c0b_0100];

/// A program shaped as the title's sampling pixel: the T# from a table,
/// both coordinates interpolated, the title's S#, then the sample, with
/// `before` in front of the sample.
fn title_shaped(before: &[u32]) -> Vec<u32> {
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
    p.extend(SAMPLE);
    p.extend(EXPORT);
    p.push(ENDPGM);
    p
}

/// `program` lowered as the pixel entry lowers it: quads, I and J in v0
/// and v1.
fn pixel(program: &[u32]) -> Lowered {
    pixel_of(program, Wave::Wave64)
}

/// [`pixel`] of a wave of `wave`.
fn pixel_of(program: &[u32], wave: Wave) -> Lowered {
    let launch = LaneLaunch {
        wave,
        pixel_quads: true,
        barycentrics: Some(0),
    };
    lower_lane_with(program, STEPS, launch)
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
fn the_title_shaped_sample_lowers_to_four_loads_of_the_image() {
    let lowered = pixel(&title_shaped(&[]));
    let own = &lowered.program;
    assert_eq!(own.matches(".Load(").count(), 4, "{own}");
    assert!(!own.contains("Sample"), "no host sampler: {own}");
    assert!(own.contains("register(t2)"));
    assert!(lowered.approximations().contains(&"image_sample"));
    assert_eq!(
        lowered.image(),
        Some(ImageSite {
            sgpr: 0,
            paired: false,
            offset: 0x20,
        })
    );
    assert!(analytic(&lowered));
    // A vertex entry binds no image.
    assert_eq!(
        lowered.vertex(&Launch::default()),
        Err(DrawError::VertexImage)
    );
    let refused = refusals(&lowered);
    for named in [SAMPLER_SOURCE, DESCRIPTOR_NOT_TRACED, FILTER_NOT_LOWERED] {
        assert!(!refused.contains(&named), "{named:?}: {refused:?}");
    }
}

#[test]
fn a_t_sharp_through_a_launch_pair_names_both_halves() {
    let mut program = title_shaped(&[]);
    program.retain(|&w| w != HIGH_ZERO);
    let lowered = pixel(&program);
    assert_eq!(
        lowered.image(),
        Some(ImageSite {
            sgpr: 0,
            paired: true,
            offset: 0x20,
        })
    );
}

#[test]
fn a_program_that_samples_nothing_declares_no_image() {
    let lowered = pixel(&[U[0], U[1], ENDPGM]);
    assert_eq!(lowered.image(), None);
    assert!(!lowered.program.contains("image0"));
    assert!(!lowered.program.contains("IMAGE_SNAP_LIMIT"));
    assert!(!analytic(&lowered));
}

#[test]
fn a_second_sample_from_the_same_site_is_refused_by_name() {
    let lowered = pixel(&title_shaped(&SAMPLE));
    let own = &lowered.program;
    assert!(refusals(&lowered).contains(&SECOND_SITE));
    // One sample lowered: one call of each sample helper.
    assert_eq!(own.matches(".Load(").count(), 4, "{own}");
    assert_eq!(own.matches("image_isotropic(").count(), 2, "{own}");
}

#[test]
fn a_sampler_not_made_of_constants_is_refused_by_name() {
    let mut program = title_shaped(&[]);
    // s_mov_b32 s16, s20: a launch SGPR, not a constant.
    let at = program.iter().position(|&w| w == SAMPLER[0]).unwrap();
    program.splice(at..at + 2, [0xbe90_0314]);
    let lowered = pixel(&program);
    assert!(refusals(&lowered).contains(&SAMPLER_SOURCE));
    assert_eq!(lowered.image(), None);
}

#[test]
fn a_t_sharp_not_loaded_through_a_launch_address_is_refused_by_name() {
    // s_mov_b32 s1, s2: the high half another launch SGPR than the next.
    let mut program = title_shaped(&[]);
    let at = program.iter().position(|&w| w == HIGH_ZERO).unwrap();
    program[at] = 0xbe81_0302;
    let lowered = pixel(&program);
    assert!(refusals(&lowered).contains(&DESCRIPTOR_NOT_TRACED));
    assert_eq!(lowered.image(), None);
    // s_load_dwordx8 s[4:11], s[0:1], s20 offset:0x20: an offset register
    // the site would not hold (the load itself is refused).
    let mut program = title_shaped(&[]);
    let at = program.iter().position(|&w| w == LOAD_T[0]).unwrap();
    program[at + 1] = 0x2800_0020;
    assert_eq!(pixel(&program).image(), None);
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
    let broken: [(&str, Vec<u32>); 12] = [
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
        ("p1 on J", {
            let mut p = title_shaped(&[]);
            let at = p.iter().position(|&w| w == U[0]).unwrap();
            p[at] = 0xc808_0001;
            p
        }),
        ("p2 on I", {
            let mut p = title_shaped(&[]);
            let at = p.iter().position(|&w| w == U[1]).unwrap();
            p[at] = 0xc809_0000;
            p
        }),
        ("channels differ", {
            let mut p = title_shaped(&[]);
            let at = p.iter().position(|&w| w == V[0]).unwrap();
            // v_interp_p1_f32 v3, v0, attr0.x: p2 then reads attr0.y.
            p[at] = 0xc80c_0000;
            p
        }),
    ];
    for (why, program) in &broken {
        let lowered = pixel(program);
        assert!(lowered.image().is_some(), "{why}");
        assert!(!analytic(&lowered), "{why}");
        assert!(refusals(&lowered).contains(&LOD_FROM_QUAD), "{why}");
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

#[test]
fn a_pixel_of_waves_of_32_lanes_samples_by_its_one_dword_of_exec() {
    // s_mov_b32 s12, exec_lo; s_wqm_b32 exec_lo, exec_lo;
    // s_and_b32 exec_lo, exec_lo, s12.
    let narrow = |before: &[u32]| -> Vec<u32> {
        let narrowed = |word| match word {
            0xbe8c_047e => 0xbe8c_037e,
            0xbefe_0a7e => 0xbefe_097e,
            NARROW => NARROW_LOW,
            word => word,
        };
        title_shaped(before).into_iter().map(narrowed).collect()
    };
    const NARROW_LOW: u32 = 0x877e_0c7e;
    let shaped = pixel_of(&narrow(&[]), Wave::Wave32);
    assert_eq!(shaped.image(), pixel(&title_shaped(&[])).image());
    assert!(analytic(&shaped));
    for (why, before) in [
        ("s_or_saveexec_b32 s20, -1", 0xbe94_3dc1),
        ("s_or_b32 exec_lo, exec_lo, s12", 0x887e_0c7e),
        ("s_and_b32 exec_lo, s12, s12", 0x877e_0c0c),
    ] {
        // Each may give it lanes back before the sample.
        let widened = pixel_of(&narrow(&[before]), Wave::Wave32);
        assert!(widened.image().is_some(), "{why}");
        assert!(!analytic(&widened), "{why}");
        assert!(refusals(&widened).contains(&LOD_FROM_QUAD), "{why}");
    }
    // In a wave of 64 lanes that dword is half of EXEC.
    let half = pixel(&title_shaped(&[NARROW_LOW]));
    assert!(half.image().is_some());
    assert!(!analytic(&half));
}

#[test]
fn a_mesh_program_that_samples_has_no_compute_entry() {
    let lowered = crate::lower(&title_shaped(&[]), STEPS);
    assert!(lowered.image().is_some());
    assert_eq!(lowered.mesh_waves(), Err(DrawError::VertexImage));
}
