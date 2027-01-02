//! A pixel's wave of its whole quad (docs/shader-draw-form.md §11.7): the
//! programs run in one, the waves they start from, and a pixel program to
//! draw. Encodings by llvm-mc (gfx1030, wave64); in waves of 32 lanes as
//! [`program_of`] has them.

use super::image::T_OFFSET;
use super::{check_pixels, has, helper_programs, program_of, worlds_of, Run, ENDPGM, STEP_LIMIT};
use anaconda_rdna::Wave;
use anaconda_shader::lower_quad;
use anaconda_wave::export::{meaning, ColourFormat, Output};
use anaconda_wave::image::{Image, CHANNELS};
use anaconda_wave::input::{setup, Param};
use anaconda_wave::launch::stays_in_quad;
use anaconda_wave::memory::Memory;
use anaconda_wave::{Refusal, Wave64, QUAD_LANES};

/// What a quad's pixels do with each other over several instructions, and
/// what is refused in a wave of one quad as in a wave of one lane.
#[rustfmt::skip]
pub const QUAD_PROGRAMS: [&[u32]; 3] = [
    // Each way a quad's lanes write a mask or read a neighbour, each on what
    // the one before gave, then EXEC as launched and an export.
    &[
        0xbe84_047e, // s_mov_b64 s[4:5], exec
        0xbefe_0a7e, // s_wqm_b64 exec, exec
        0x7d82_0500, // v_cmp_lt_u32_e32 vcc, v0, v2
        0x0206_0500, // v_cndmask_b32_e32 v3, v0, v2, vcc
        0x7e08_02fa, 0xff00_f503, // v_mov_b32_dpp v4, v3 quad_perm:[1,1,3,3] row_mask:0xf bank_mask:0xf
        0xd8d4_80ee, 0x0500_0003, // ds_swizzle_b32 v5, v3 offset:swizzle(QUAD_PERM,2,3,2,3)
        0x4c0c_0704, // v_sub_nc_u32_e32 v6, v4, v3
        0xd70f_6a07, 0x0002_0705, // v_add_co_u32 v7, vcc, v5, v3
        0x5010_0506, // v_add_co_ci_u32_e32 v8, vcc, v6, v2, vcc
        0x7daa_0f06, // v_cmpx_ne_u32_e32 v6, v7
        0x7e0c_0507, // v_readfirstlane_b32 s6, v7
        0x87fe_047e, // s_and_b64 exec, exec, s[4:5]
        0xf800_180f, 0x0408_0706, // exp mrt0 v6, v7, v8, v4 done vm
        ENDPGM,
    ],
    // s_wqm_b64 exec, exec; ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,4):
    // from the next quad.
    &[0xbefe_0a7e, 0xd8d4_101f, 0x0100_0000, ENDPGM],
    // s_bcnt1_i32_b64 s0, exec.
    &[0xbe80_107e, ENDPGM],
];

/// The programs run in a quad of a wave of `wave`: those of the
/// interpreter's tests that move a value inside each quad, a pixel's helper
/// programs, whose helpers the wave then holds, and [`QUAD_PROGRAMS`]. The
/// rest run there as in the one-lane and the whole waves.
pub fn programs(wave: Wave) -> Vec<Vec<u32>> {
    let moves = super::programs().into_iter();
    let moves = moves.filter(|program| has(program, stays_in_quad));
    let own = QUAD_PROGRAMS.map(|program| program_of(program, wave));
    moves.chain(helper_programs(wave)).chain(own).collect()
}

/// The quads of each world that are also run alone: in some worlds all
/// their lanes are active, in others some or none. Those past a wave of 32
/// lanes are taken from its start again.
pub const QUADS: [usize; 3] = [1, 10, 15];
/// EXEC as each of [`of`]'s quads is launched where a program writes: all its
/// pixels covered, those of its left half, and none.
pub const COVERED: [u64; QUADS.len()] = [0b1111, 0b0101, 0];

/// Each of [`QUADS`] of `world` as a pixel's wave of its own.
pub fn of(world: &Wave64) -> [Wave64; QUADS.len()] {
    let mut world = world.clone();
    (world.pixel_quads, world.writable) = (true, false);
    QUADS.map(|quad| world.quad(quad % (world.wave.lanes() / QUAD_LANES)))
}

/// The quads of every world of waves of `wave`.
pub fn worlds(wave: Wave) -> Vec<Wave64> {
    worlds_of(wave).iter().flat_map(of).collect()
}

/// Runs each of [`programs`] on every quad, on the interpreter and lowered
/// for a quad ([`lower_quad`]), and compares them as
/// [`check_all`](super::check_all) does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_quads(wave: Wave, run: impl Run) {
    check_pixels(&programs(wave), lower_quad, &worlds(wave), run);
}

/// A pixel program that needs its quad in each way one does, drawn by the
/// WARP test. v20 is 1.0 in the lanes active at launch and still the 0 of
/// the test's wave in the quad's others. It loads its T# and S# as those of
/// [`image`](super::image) do, takes u and v from attr0.x and attr0.y, and
/// under `s_wqm` works out new coordinates no interpolation gives (u * v and
/// 2 v), a choice by a compare, how the choice differs across the quad, and
/// each other lane's v20, I and J, by each kind of move. Then it samples,
/// puts EXEC back as launched, reads the lane across once more, which leaves
/// v15 at 2.0 where that one is not active, and exports ([`Drawn`]).
#[rustfmt::skip]
pub const PIXEL: &[u32] = &[
    0xbe94_047e, // s_mov_b64 s[20:21], exec
    0x7e28_02f2, // v_mov_b32_e32 v20, 1.0
    0xbefe_0a7e, // s_wqm_b64 exec, exec
    0x7e1e_02f4, // v_mov_b32_e32 v15, 2.0
    0xbe81_0380, // s_mov_b32 s1, 0
    0xf40c_0100, 0xfa00_0020, // s_load_dwordx8 s[4:11], s[0:1], 0x20
    0xf408_0400, 0xfa00_0040, // s_load_dwordx4 s[16:19], s[0:1], 0x40
    0xc808_0000, // v_interp_p1_f32_e32 v2, v0, attr0.x
    0xc809_0001, // v_interp_p2_f32_e32 v2, v1, attr0.x
    0xc80c_0100, // v_interp_p1_f32_e32 v3, v0, attr0.y
    0xc80d_0101, // v_interp_p2_f32_e32 v3, v1, attr0.y
    0x1008_0702, // v_mul_f32_e32 v4, v2, v3
    0x100a_06f4, // v_mul_f32_e32 v5, 2.0, v3
    0x7c08_0704, // v_cmp_gt_f32_e32 vcc, v4, v3
    0x020c_0b02, // v_cndmask_b32_e32 v6, v2, v5, vcc
    0xd8d4_80b1, 0x0700_0006, // ds_swizzle_b32 v7, v6 offset:swizzle(QUAD_PERM,1,0,3,2)
    0x080e_0d07, // v_sub_f32_e32 v7, v7, v6
    0x7e10_02fa, 0xff00_b114, // v_mov_b32_dpp v8, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0x7e2a_02fa, 0xff00_b100, // v_mov_b32_dpp v21, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0x7e2c_02fa, 0xff00_b101, // v_mov_b32_dpp v22, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0xd8d4_804e, 0x0900_0014, // ds_swizzle_b32 v9, v20 offset:swizzle(QUAD_PERM,2,3,0,1)
    0xd8d4_804e, 0x1700_0000, // ds_swizzle_b32 v23, v0 offset:swizzle(QUAD_PERM,2,3,0,1)
    0xd8d4_804e, 0x1800_0001, // ds_swizzle_b32 v24, v1 offset:swizzle(QUAD_PERM,2,3,0,1)
    0x7e14_02e9, 0x9770_5314, // v_mov_b32_dpp v10, v20 dpp8:[3,2,1,0,7,6,5,4]
    0x7e32_02e9, 0x9770_5300, // v_mov_b32_dpp v25, v0 dpp8:[3,2,1,0,7,6,5,4]
    0x7e34_02e9, 0x9770_5301, // v_mov_b32_dpp v26, v1 dpp8:[3,2,1,0,7,6,5,4]
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf080_0f08, 0x0081_0b04, // image_sample v[11:14], v[4:5], s[4:11], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0x87fe_147e, // s_and_b64 exec, exec, s[20:21]
    0x7e1e_02fa, 0xff00_b114, // v_mov_b32_dpp v15, v20 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    0xf800_100f, 0x0504_0100, // exp mrt0 v0, v1, v4, v5 vm
    0xf800_101f, 0x1817_1615, // exp mrt1 v21, v22, v23, v24 vm
    0xf800_102f, 0x0706_1a19, // exp mrt2 v25, v26, v6, v7 vm
    0xf800_103f, 0x0e0d_0c0b, // exp mrt3 v11, v12, v13, v14 vm
    0xf800_184f, 0x0f0a_0908, // exp mrt4 v8, v9, v10, v15 done vm
    ENDPGM,
];

/// The targets [`PIXEL`] exports to.
pub const TARGETS: usize = 5;
/// The dwords one pixel of [`PIXEL`] exports, target by target.
pub type Drawn = [[u32; CHANNELS]; TARGETS];

/// Attribute 0 of a triangle's vertices. Over the target u * v and 2 v step
/// 1 to 15 texels a pixel, never alike along x and y, so each quad asks for
/// levels and taps of its own; and the compare splits some quads.
pub const PARAMETERS: [[u32; CHANNELS]; 3] = [
    [0x3e80_0000, 0x3f00_0000, 0, 0], // 0.25, 0.5
    [0x3f40_0000, 0x3fa0_0000, 0, 0], // 0.75, 1.25
    [0x3fc0_0000, 0x3f20_0000, 0, 0], // 1.5, 0.625
];

/// I and J of each lane of its quad as the pixel of lane `lane` exported
/// them: its own, and the others' as it read them.
pub fn barycentrics(lane: usize, drawn: &Drawn) -> [[u32; 2]; QUAD_LANES] {
    let [[i, j, ..], [i_across, j_across, i_down, j_down], [i_far, j_far, ..], ..] = *drawn;
    let read = [
        [i, j],
        [i_across, j_across],
        [i_down, j_down],
        [i_far, j_far],
    ];
    std::array::from_fn(|of| read[lane ^ of])
}

/// A pixel's wave of `size` launched with a lane for each of `barycentrics`,
/// `covered` of them active, [`PARAMETERS`] set up and `image` given, its T#
/// at the start of `memory`; `prim_mask` is the primitive mask and M0.
pub fn launched(
    size: Wave,
    memory: &Memory,
    prim_mask: u32,
    barycentrics: &[[u32; 2]],
    covered: u64,
    image: &Image,
) -> Wave64 {
    let given = (PARAMETERS, std::slice::from_ref(image));
    launched_with(size, memory, prim_mask, barycentrics, covered, given)
}

/// As [`launched`], attribute 0 set up from the vertices' `parameters` and
/// `images` given, whose first T# is at the start of `memory`.
pub fn launched_with(
    size: Wave,
    memory: &Memory,
    prim_mask: u32,
    barycentrics: &[[u32; 2]],
    covered: u64,
    (parameters, images): ([[u32; CHANNELS]; 3], &[Image]),
) -> Wave64 {
    let mut wave = Wave64::launched_pixel(barycentrics.len());
    (wave.wave, wave.exec) = (size, covered);
    (wave.m0, wave.prim_mask) = (prim_mask, prim_mask);
    wave.memory = memory.clone();
    wave.sgprs[0] = (memory.base as u32).wrapping_sub(T_OFFSET);
    wave.images = images.to_vec();
    for (lane, [i, j]) in barycentrics.iter().enumerate() {
        wave.set_vgpr(0, lane, *i);
        wave.set_vgpr(1, lane, *j);
        set_up(&mut wave, (0, lane), parameters, setup);
    }
    wave
}

/// Gives lane `lane` attribute `attr` as `set_up` has it from the three
/// vertices' `parameters`, a channel each.
pub fn set_up(
    wave: &mut Wave64,
    (attr, lane): (u8, usize),
    parameters: [[u32; CHANNELS]; 3],
    set_up: fn([u32; 3]) -> Result<[u32; 3], Refusal>,
) {
    for chan in 0..CHANNELS {
        let values = parameters.map(|parameter| parameter[chan]);
        let params = set_up(values).unwrap_or_else(|why| panic!("{values:x?}: {why:?}"));
        for (param, value) in [Param::P0, Param::P10, Param::P20].into_iter().zip(params) {
            wave.set_attribute_param(attr, chan as u8, param, lane, value);
        }
    }
}

/// What [`PIXEL`] hands on in each launched lane of `wave` on the
/// interpreter; `None` where the lane was not active at either export, as
/// the pixel is then discarded.
pub fn handed_on(mut wave: Wave64) -> Vec<Option<Drawn>> {
    let program = program_of(PIXEL, wave.wave);
    wave.run(&program, u64::from(STEP_LIMIT)).unwrap();
    let lane = |lane| {
        let mut drawn = Drawn::default();
        for (target, colour) in (0..).zip(&mut drawn) {
            match meaning(&wave.exports[&target], lane, ColourFormat::Abgr32) {
                Ok(Output::Colour(all)) => *colour = all.map(|c| c.expect("every channel")),
                Ok(Output::Discard) => return None,
                other => panic!("lane {lane}, target {target}: {other:?}"),
            }
        }
        Some(drawn)
    };
    (0..wave.launched).map(lane).collect()
}
