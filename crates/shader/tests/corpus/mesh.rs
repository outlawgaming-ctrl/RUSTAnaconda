//! A mesh-shaped program (docs/shader-draw-form.md §12.4 step 3), written
//! for these tests, and the memory a pass of two of its groups reads: what
//! the mesh entries are checked with against `anaconda_wave::mesh`.

use anaconda_wave::memory::{Memory, DWORD_BYTES};
use anaconda_wave::mesh::{
    launch, ALLOC_PRIMITIVES_SHIFT, CORNER_SHIFTS, GROUP_THREADS, GROUP_WAVES, NULL_PRIMITIVE,
};
use anaconda_wave::{Error, Wave64};

/// Thread `t` of a group (`s3` bits 24..27 times 64, plus the lane) and
/// the group's number (`v_readfirstlane` of v5, shifted right by 7);
/// wave 0 loads the group's counts from memory dword `group` (s[0:1] the
/// memory's address) and asks for them, then all meet at `s_barrier`.
/// Each thread reads its record, record `v5 & 0xff`, from byte 64 on
/// through a descriptor of s[0:1] (stride 1, offen): its position, its
/// `param0` and its primitive, and exports them. Encoded with llvm-mc
/// (gfx1030).
pub const MESH_GROUP: &[u32] = &[
    0xd765_0000, // v_mbcnt_lo_u32_b32 v0, -1, 0
    0x0001_00c1,
    0xd766_0000, // v_mbcnt_hi_u32_b32 v0, -1, v0
    0x0002_00c1,
    0x938a_ff03, // s_bfe_u32 s10, s3, 0x40018
    0x0004_0018,
    0x8f0b_860a, // s_lshl_b32 s11, s10, 6
    0x4a00_000b, // v_add_nc_u32_e32 v0, s11, v0
    0x7e18_0505, // v_readfirstlane_b32 s12, v5
    0x900c_870c, // s_lshr_b32 s12, s12, 7
    0x8f0d_820c, // s_lshl_b32 s13, s12, 2
    0xf400_0380, // s_load_dword s14, s[0:1], s13
    0x1a00_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xbf07_800a, // s_cmp_lg_u32 s10, 0
    0xbf85_0002, // s_cbranch_scc1 2
    0xbefc_030e, // s_mov_b32 m0, s14
    0xbf90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    0xbf8a_0000, // s_barrier
    0xbe84_0300, // s_mov_b32 s4, s0
    0x8805_ff01, // s_or_b32 s5, s1, 0x10000
    0x0001_0000,
    0xbe86_03c1, // s_mov_b32 s6, -1
    0xbe87_03ff, // s_mov_b32 s7, 0x11014fac
    0x1101_4fac,
    0x3602_0aff, // v_and_b32_e32 v1, 0xff, v5
    0x0000_00ff,
    0x3402_0286, // v_lshlrev_b32_e32 v1, 6, v1
    0xe038_1040, // buffer_load_dwordx4 v[6:9], v1, s[4:7], 0 offen offset:64
    0x8001_0601,
    0xe038_1050, // buffer_load_dwordx4 v[10:13], v1, s[4:7], 0 offen offset:80
    0x8001_0a01,
    0xe030_1060, // buffer_load_dword v14, v1, s[4:7], 0 offen offset:96
    0x8001_0e01,
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xf800_0941, // exp prim v14, off, off, off done
    0x0000_000e,
    0xf800_08cf, // exp pos0 v6, v7, v8, v9 done
    0x0908_0706,
    0xf800_020f, // exp param0 v10, v11, v12, v13
    0x0d0c_0b0a,
    0xbf81_0000, // s_endpgm
];

/// Additions enough for [`mesh_group_past_sharing`]'s cases to hold
/// `anaconda_shader::COMPUTE_SHARE_LEAST_BYTES`, its tables under
/// `FXC_SHAPE_ENTRIES`: about 1.5 KB and eleven entries each.
const SHARING_ADDITIONS: u32 = 200;
/// The first of the 32 VGPRs they change: none [`MESH_GROUP`] reads.
const ADDITIONS_FIRST: u32 = 40;

/// Steps enough for [`mesh_group_past_sharing`].
pub const SHARING_STEP_LIMIT: u32 = 1000;

/// Exports alike but for their numbers: param0's again, then pos0's.
const ALIKE_EXPORTS: [u32; 4] = [
    0xf800_021f, // exp param1 v10, v11, v12, v13
    0x0d0c_0b0a,
    0xf800_022f, // exp param2 v6, v7, v8, v9
    0x0908_0706,
];

/// [`MESH_GROUP`] after additions to registers it does not read and with
/// [`ALIKE_EXPORTS`] at its end: the same triangles, from an entry whose
/// cases, exports among them, share functions
/// (docs/shader-draw-form.md §12.4 step 77).
pub fn mesh_group_past_sharing() -> Vec<u32> {
    let mut program = super::compute::additions(SHARING_ADDITIONS, ADDITIONS_FIRST);
    let (end, group) = MESH_GROUP.split_last().unwrap();
    program.extend(group);
    program.extend(ALIKE_EXPORTS);
    program.push(*end);
    program
}

/// The SGPR [`mesh_group_of_table`] takes its table's low half from; the
/// next must be launched with 0.
pub const MESH_TABLE_SGPR: u8 = 8;

/// [`MESH_GROUP`] with the memory's address loaded from the buffer
/// descriptor in slot 0 of a table: the same triangles, from a buffer a
/// draw names by a table alone (docs/shader-draw-form.md §12.4 step 86).
pub fn mesh_group_of_table() -> Vec<u32> {
    let mut program = vec![
        0xf404_0004, // s_load_dwordx2 s[0:1], s[8:9], 0x0
        0xfa00_0000,
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    ];
    program.extend(MESH_GROUP);
    program
}

/// `memory` cut into `count` adjacent memories, as adjacent commits hold a
/// title's buffer.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn pieces(memory: &Memory, count: usize) -> Vec<Memory> {
    let dwords = memory.dwords.len().div_ceil(count);
    let cut = memory.dwords.chunks(dwords).enumerate();
    cut.map(|(n, piece)| Memory {
        base: memory.base + (n * dwords) as u64 * DWORD_BYTES,
        dwords: piece.to_vec(),
    })
    .collect()
}

/// The first group of the pass: odd, so its records are the second 128
/// ([`MESH_GROUP`] reads record `v5 & 0xff`).
pub const FIRST_GROUP: u32 = 5;
/// Groups in the pass.
pub const GROUPS: u32 = 2;
/// The memory's address: in s[0:1] at launch.
pub const MESH_BASE: u64 = 0x2_0000_1000;
/// Where the records start: [`MESH_GROUP`]'s `offset:64`, in dwords.
const RECORDS_AT: usize = 64 / DWORD_BYTES as usize;
/// Dwords of a record: [`MESH_GROUP`] shifts its number left by 6.
const RECORD_DWORDS: usize = 64 / DWORD_BYTES as usize;
/// Where a record keeps its parameter and its primitive; its position is
/// first.
const PARAMETER_AT: usize = 4;
const PRIMITIVE_AT: usize = 8;
/// Records: one for each of `v5 & 0xff`.
const RECORDS: usize = 256;
/// A vertex's depth and w.
const DEPTH: f32 = 0.5;
const W: f32 = 1.0;

/// Vertices and primitives of the first group: one triangle and a null
/// primitive.
const FIRST_COUNTS: (u32, u32) = (3, 2);
/// The second's: 65 primitives, the last of them, in the second wave, a
/// triangle of two vertices of the second wave and one of the first. The
/// rest are null.
const SECOND_COUNTS: (u32, u32) = (66, 65);
/// The second group's one triangle.
const SECOND_TRIANGLE: (u32, [u32; 3]) = (64, [64, 65, 0]);
/// Each group's triangle's corners in clip space, apart, left and right.
const CORNERS: [[(f32, f32); 3]; 2] = [
    [(-0.875, -0.875), (-0.125, -0.625), (-0.625, 0.875)],
    [(0.125, -0.875), (0.875, -0.625), (0.375, 0.875)],
];
/// The parameter of each triangle's first corner: what the pixel shape
/// draws it with.
const PARAMETERS: [[f32; 4]; 2] = [[1.0, 0.5, 0.25, 0.75], [0.125, 0.375, 0.625, 0.875]];

/// The request M0 holds for `counts`, vertices and primitives.
pub fn request((vertices, primitives): (u32, u32)) -> u32 {
    primitives << ALLOC_PRIMITIVES_SHIFT | vertices
}

/// A primitive's export dword of three vertex numbers.
fn packed(corners: [u32; 3]) -> u32 {
    corners
        .iter()
        .zip(CORNER_SHIFTS)
        .fold(0, |all, (v, shift)| all | v << shift)
}

/// The memory of the pass: each group's counts, then its threads'
/// records. With `first_request`, the first group asks for that in place
/// of its counts.
pub fn memory(first_request: Option<u32>) -> Memory {
    let mut dwords = vec![0; RECORDS_AT + RECORDS * RECORD_DWORDS];
    let groups = [FIRST_GROUP, FIRST_GROUP + 1];
    dwords[groups[0] as usize] = first_request.unwrap_or(request(FIRST_COUNTS));
    dwords[groups[1] as usize] = request(SECOND_COUNTS);
    let record = |group: u32, t: u32| {
        let r = (group as usize * GROUP_THREADS + t as usize) % RECORDS;
        RECORDS_AT + r * RECORD_DWORDS
    };
    let triangles = [(0, [0, 1, 2]), SECOND_TRIANGLE];
    for (k, &group) in groups.iter().enumerate() {
        for t in 0..GROUP_THREADS as u32 {
            dwords[record(group, t) + PRIMITIVE_AT] = NULL_PRIMITIVE;
        }
        let (p, corners) = triangles[k];
        dwords[record(group, p) + PRIMITIVE_AT] = packed(corners);
        for (v, (x, y)) in corners.iter().zip(CORNERS[k]) {
            let at = record(group, *v);
            let position = [x, y, DEPTH, W].map(f32::to_bits);
            dwords[at..at + PARAMETER_AT].copy_from_slice(&position);
        }
        let at = record(group, corners[0]) + PARAMETER_AT;
        dwords[at..at + PARAMETERS[k].len()].copy_from_slice(&PARAMETERS[k].map(f32::to_bits));
    }
    Memory {
        base: MESH_BASE,
        dwords,
    }
}

/// What every wave of the pass is launched with before its place in its
/// group: the memory's address in s[0:1], and the memory.
pub fn head(memory: &Memory) -> Wave64 {
    let mut head = Wave64::new();
    head.sgprs[0] = memory.base as u32;
    head.sgprs[1] = (memory.base >> u32::BITS) as u32;
    head.memory = memory.clone();
    head
}

/// The pass's waves of `program` on the interpreter, in thread order (wave
/// `x % 2` of group `FIRST_GROUP + x / 2`): each as `mesh::launch`
/// launches it, and as it ran, with how its run ended.
pub fn interpreted(
    program: &[u32],
    memory: &Memory,
    step_limit: u32,
) -> Vec<(Wave64, Wave64, Result<u64, Error>)> {
    let head = head(memory);
    (0..GROUPS)
        .flat_map(|k| (0..GROUP_WAVES).map(move |w| (FIRST_GROUP + k, w)))
        .map(|(group, wave)| {
            let launched = launch(&head, group, wave);
            let mut ran = launched.clone();
            let ended = ran.run(program, u64::from(step_limit));
            (launched, ran, ended)
        })
        .collect()
}
