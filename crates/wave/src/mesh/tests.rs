//! A group's launch and meaning, on waves built by hand for each rule and
//! on a small mesh-shaped program run through the interpreter.

use super::*;
use crate::export::INACTIVE;
use crate::tests::{program, Line, ENDPGM, STEP_LIMIT};
use crate::Error;
use anaconda_rdna::Export;

/// `param2`, the parameter the hand-built groups export.
const PARAM2: u8 = EXP_PARAM_FIRST + 2;

/// The M0 of a request for `vertices` and `primitives`.
fn request(vertices: u32, primitives: u32) -> u32 {
    primitives << ALLOC_PRIMITIVES_SHIFT | vertices
}

/// Three vertex numbers packed as a primitive export holds them.
fn packed(corners: [u32; 3]) -> u32 {
    corners
        .iter()
        .zip(CORNER_SHIFTS)
        .fold(0, |all, (v, shift)| all | v << shift)
}

/// An export to `target` of the channels `enable`, done, active in every
/// lane, lane `l` holding `values(l)`.
fn made(target: u8, enable: u8, values: impl Fn(usize) -> [u32; SOURCES]) -> Exported {
    let by_lane: [[u32; SOURCES]; LANES] = std::array::from_fn(values);
    Exported {
        how: Export {
            target,
            enable,
            compr: false,
            done: true,
            vm: false,
        },
        lanes: LAUNCH_EXEC,
        values: std::array::from_fn(|s| std::array::from_fn(|l| by_lane[l][s])),
    }
}

/// The triangle thread `t` builds in a group of `vertices`: `t` and the
/// two after it, wrapping.
fn fan(t: u32, vertices: u32) -> [u32; 3] {
    [t, t + 1, t + 2].map(|v| v % vertices)
}

/// A group asking for `vertices` and `primitives` whose every thread `t`
/// exports primitive [`fan`], `pos0` as `t, t+1, t+2, t+3` and `param2`'s
/// x as `t + 1000`.
fn group(vertices: u32, primitives: u32) -> [Wave64; GROUP_WAVES] {
    let mut waves: [Wave64; GROUP_WAVES] = std::array::from_fn(|w| {
        let thread = move |lane: usize| (w * LANES + lane) as u32;
        let mut wave = Wave64::new();
        let prim = made(EXP_PRIM, 1, |l| [packed(fan(thread(l), vertices)), 0, 0, 0]);
        let pos0 = made(EXP_POS_FIRST, 0xf, |l| {
            let t = thread(l);
            [t, t + 1, t + 2, t + 3]
        });
        let param2 = made(PARAM2, 1, |l| [thread(l) + 1000, 7, 7, 7]);
        for exported in [prim, pos0, param2] {
            wave.exports.insert(exported.how.target, exported);
        }
        wave
    });
    waves[0].alloc = Some(request(vertices, primitives));
    waves
}

/// What [`group`] hands on for vertex `v`.
fn shaded(v: u32) -> Vertex {
    Vertex {
        position: [v, v + 1, v + 2, v + 3],
        parameters: BTreeMap::from([(2, [v + 1000, 0, 0, 0])]),
    }
}

#[test]
fn a_group_hands_on_each_primitive_and_each_vertex_a_triangle_names() {
    for (vertices, primitives) in [(1, 0), (3, 1), (64, 64), (65, 65), (128, 128), (128, 2)] {
        let meshlet = assemble(&group(vertices, primitives)).unwrap();
        let at = format!("{vertices} vertices, {primitives} primitives");
        let triangles: Vec<_> = (0..primitives).map(|t| Some(fan(t, vertices))).collect();
        assert_eq!(meshlet.triangles, triangles, "{at}");
        assert_eq!(meshlet.vertices.len(), vertices as usize, "{at}");
        for (v, vertex) in (0..).zip(&meshlet.vertices) {
            let named = triangles.iter().flatten().flatten().any(|&n| n == v);
            assert_eq!(vertex.clone(), named.then(|| shaded(v)), "{at}: vertex {v}");
        }
    }
}

#[test]
fn a_request_comes_from_the_first_wave_and_asks_for_at_most_128_of_each() {
    let mut waves = group(3, 1);
    waves[0].alloc = None;
    assert_eq!(assemble(&waves), Err(NO_ALLOC));
    waves[1].alloc = Some(request(3, 1));
    assert_eq!(assemble(&waves), Err(ALLOC_NOT_FIRST));
    waves[0].alloc = Some(request(3, 1));
    assert_eq!(assemble(&waves), Err(ALLOC_NOT_FIRST), "from both");
    for (vertices, primitives) in [(129, 1), (3, 129), (ALLOC_VERTICES_MASK, 0)] {
        let waves = group(vertices, primitives);
        assert_eq!(
            assemble(&waves),
            Err(COUNTS),
            "{vertices} vertices, {primitives} primitives"
        );
    }
}

#[test]
fn the_invalid_meshlet_shape_is_one_null_primitive_and_no_vertex_read() {
    // One vertex and one primitive: a null primitive, and a pos0 with no
    // channel, which is never read.
    let mut waves = group(1, 1);
    for wave in &mut waves {
        wave.exports
            .insert(EXP_PRIM, made(EXP_PRIM, 1, |_| [NULL_PRIMITIVE, 0, 0, 0]));
        wave.exports
            .insert(EXP_POS_FIRST, made(EXP_POS_FIRST, 0, |_| [0; SOURCES]));
    }
    let meshlet = assemble(&waves).unwrap();
    assert_eq!(meshlet.triangles, [None]);
    assert_eq!(meshlet.vertices, [None]);
}

#[test]
fn a_primitive_must_be_exported_by_its_thread() {
    // Wave 1 holds primitives 64 and up: with no lane left at its export,
    // or no export at all, only a count of 64 or fewer is met.
    let mut waves = group(128, 65);
    waves[1].exports.get_mut(&EXP_PRIM).unwrap().lanes = 0;
    assert_eq!(assemble(&waves), Err(PRIM_NOT_EXPORTED));
    waves[1].exports.remove(&EXP_PRIM);
    assert_eq!(assemble(&waves), Err(PRIM_NOT_EXPORTED));
    waves[0].alloc = Some(request(128, 64));
    assert_eq!(assemble(&waves).unwrap().triangles.len(), 64);
    // Lane 3 inactive in wave 0.
    let mut waves = group(128, 4);
    waves[0].exports.get_mut(&EXP_PRIM).unwrap().lanes = !(1 << 3);
    assert_eq!(assemble(&waves), Err(PRIM_NOT_EXPORTED));
}

#[test]
fn a_primitive_with_an_edge_flag_or_bit_30_is_refused_unless_null() {
    for bit in [9, 19, 29, 30] {
        let mut waves = group(3, 1);
        let value = packed([0, 1, 2]) | 1 << bit;
        waves[0]
            .exports
            .insert(EXP_PRIM, made(EXP_PRIM, 1, |_| [value, 0, 0, 0]));
        assert_eq!(assemble(&waves), Err(PRIM_FIELDS), "bit {bit}");
        let null = value | NULL_PRIMITIVE;
        waves[0]
            .exports
            .insert(EXP_PRIM, made(EXP_PRIM, 1, |_| [null, 0, 0, 0]));
        assert_eq!(assemble(&waves).unwrap().triangles, [None], "bit {bit}");
    }
}

#[test]
fn a_triangle_names_only_vertices_below_the_count_that_were_exported() {
    // Primitive 0 of a group of 3 names vertex 3.
    let mut waves = group(3, 1);
    let past = packed([0, 1, 3]);
    waves[0]
        .exports
        .insert(EXP_PRIM, made(EXP_PRIM, 1, |_| [past, 0, 0, 0]));
    assert_eq!(assemble(&waves), Err(VERTEX_NOT_EXPORTED));
    // Vertex 66 (wave 1, lane 2) not active at pos0.
    let mut waves = group(67, 65);
    waves[1].exports.get_mut(&EXP_POS_FIRST).unwrap().lanes = !(1 << 2);
    assert_eq!(assemble(&waves), Err(VERTEX_NOT_EXPORTED));
    waves[1].exports.remove(&EXP_POS_FIRST);
    assert_eq!(assemble(&waves), Err(VERTEX_NOT_EXPORTED));
}

#[test]
fn only_prim_pos0_and_parameters_are_handed_on() {
    for target in [EXP_POS_FIRST + 1, EXP_POS_FIRST + 3, 0] {
        let mut waves = group(3, 1);
        waves[1]
            .exports
            .insert(target, made(target, 0xf, |_| [0; SOURCES]));
        assert_eq!(assemble(&waves), Err(FIELDS), "target {target}");
    }
}

#[test]
fn a_parameter_one_wave_did_not_export_is_zero_and_an_inactive_lane_refused() {
    let mut waves = group(67, 65);
    waves[1].exports.remove(&PARAM2);
    let meshlet = assemble(&waves).unwrap();
    assert_eq!(meshlet.vertices[0], Some(shaded(0)));
    let wave_1 = meshlet.vertices[66].as_ref().unwrap();
    assert_eq!(wave_1.parameters, BTreeMap::from([(2, [0; SOURCES])]));
    // A parameter exported with the vertex's lane inactive.
    let mut waves = group(3, 1);
    waves[0].exports.get_mut(&PARAM2).unwrap().lanes = !(1 << 1);
    assert_eq!(assemble(&waves), Err(INACTIVE));
}

#[test]
fn a_wave_is_launched_with_its_number_every_lane_and_its_thread_numbers() {
    let mut head = Wave64::new();
    head.sgprs[WAVE_SGPR] = 0xffff_ffff;
    head.sgprs[4] = 0x1234;
    for (group, wave) in [(0, 0), (0, 1), (7, 1)] {
        let launched = launch(&head, group, wave);
        assert_eq!(
            launched.sgprs[WAVE_SGPR],
            0xf0ff_ffff | (wave as u32) << WAVE_SHIFT,
            "the other bits are the head's"
        );
        assert_eq!(launched.sgprs[4], 0x1234);
        assert_eq!(launched.exec, LAUNCH_EXEC);
        for lane in [0, 31, 32, 63] {
            let thread = group * GROUP_THREADS as u32 + (wave * LANES + lane) as u32;
            assert_eq!(launched.vgpr(THREAD_VGPR, lane), thread);
        }
    }
}

#[test]
#[should_panic(expected = "a group has 2 waves")]
fn a_group_has_two_waves() {
    launch(&Wave64::new(), 0, GROUP_WAVES);
}

#[test]
#[should_panic(expected = "a group's thread numbers fit 32 bits")]
fn a_groups_thread_numbers_fit_32_bits() {
    let last = u32::MAX / GROUP_THREADS as u32;
    let wave = launch(&Wave64::new(), last, 1);
    assert_eq!(wave.vgpr(THREAD_VGPR, LANES - 1), u32::MAX, "the last fits");
    launch(&Wave64::new(), last + 1, 0);
}

/// A mesh shader's shape: thread `t` (the wave's number in s3 bits
/// 24..27 times 64, plus the lane) builds primitive `t, t+1, t+2` and
/// exports vertex `t` at `t` in all four channels, with `param0`'s x from
/// v5; wave 0 asks for the counts the launch gives in s4.
const MESH_SHAPE: [Line; 19] = [
    ("v_mbcnt_lo_u32_b32 v0, -1, 0", &[0xd7650000, 0x000100c1]),
    ("v_mbcnt_hi_u32_b32 v0, -1, v0", &[0xd7660000, 0x000200c1]),
    ("s_bfe_u32 s0, s3, 0x40018", &[0x9380ff03, 0x00040018]),
    ("s_lshl_b32 s1, s0, 6", &[0x8f018600]),
    ("v_add_nc_u32_e32 v0, s1, v0", &[0x4a000001]),
    ("s_cmp_lg_u32 s0, 0", &[0xbf078000]),
    ("s_cbranch_scc1 2", &[0xbf850002]),
    ("s_mov_b32 m0, s4", &[0xbefc0304]),
    ("s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)", &[0xbf900009]),
    ("s_barrier", &[0xbf8a0000]),
    ("v_add_nc_u32_e32 v2, 1, v0", &[0x4a040081]),
    ("v_lshlrev_b32_e32 v2, 10, v2", &[0x3404048a]),
    ("v_add_nc_u32_e32 v3, 2, v0", &[0x4a060082]),
    ("v_lshlrev_b32_e32 v3, 20, v3", &[0x34060694]),
    ("v_or_b32_e32 v1, v0, v2", &[0x38020500]),
    ("v_or_b32_e32 v1, v1, v3", &[0x38020701]),
    ("exp prim v1, off, off, off done", &[0xf8000941, 0x00000001]),
    ("exp pos0 v0, v0, v0, v0 done", &[0xf80008cf, 0x00000000]),
    ("exp param0 v5, off, off, off", &[0xf8000201, 0x00000005]),
];

/// Runs `lines` as both waves of group `group`, the head's s4 holding
/// `request`, and gives each wave and how its run ended.
fn run_group(lines: &[Line], group: u32, request: u32) -> ([Wave64; 2], [Result<u64, Error>; 2]) {
    let code = program(&[lines, &[ENDPGM]].concat());
    let mut head = Wave64::new();
    head.sgprs[4] = request;
    let mut waves = [0, 1].map(|wave| launch(&head, group, wave));
    let ran = [0, 1].map(|wave| waves[wave].run(&code, STEP_LIMIT));
    (waves, ran)
}

#[test]
fn a_mesh_shaped_program_run_as_a_group_hands_on_its_fan() {
    const GROUP: u32 = 3;
    let (vertices, primitives) = (67, 65);
    let (waves, ran) = run_group(&MESH_SHAPE, GROUP, request(vertices, primitives));
    assert!(ran.iter().all(Result::is_ok), "{ran:?}");
    assert_eq!(waves[1].alloc, None, "wave 1 branches past the request");
    let meshlet = assemble(&waves).unwrap();
    let triangles: Vec<_> = (0..primitives).map(|t| Some([t, t + 1, t + 2])).collect();
    assert_eq!(meshlet.triangles, triangles);
    for v in 0..vertices {
        let thread = GROUP * GROUP_THREADS as u32 + v;
        let want = Vertex {
            position: [v; SOURCES],
            parameters: BTreeMap::from([(0, [thread, 0, 0, 0])]),
        };
        assert_eq!(meshlet.vertices[v as usize], Some(want), "vertex {v}");
    }
}

#[test]
fn a_group_whose_second_wave_stops_before_its_exports_hands_on_no_meshlet() {
    // Wave 1 alone reaches a refused instruction before the shape.
    let stop_in_wave_1: [Line; 4] = [
        ("s_bfe_u32 s0, s3, 0x40018", &[0x9380ff03, 0x00040018]),
        ("s_cmp_lg_u32 s0, 0", &[0xbf078000]),
        ("s_cbranch_scc0 1", &[0xbf840001]),
        ("v_frexp_mant_f16_e32 v0, v1", &[0x7e00b301]),
    ];
    let lines = [&stop_in_wave_1[..], &MESH_SHAPE].concat();
    let (waves, ran) = run_group(&lines, 0, request(67, 65));
    assert!(ran[0].is_ok(), "{:?}", ran[0]);
    assert!(
        matches!(ran[1], Err(Error::Refused { offset: 4, .. })),
        "{:?}",
        ran[1]
    );
    assert_eq!(assemble(&waves), Err(PRIM_NOT_EXPORTED));
}
