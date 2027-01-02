//! A compute program's pass (compute replay plan C2): groups launched as
//! `anaconda_wave::compute::launch` launches them, each writing the
//! worlds' memory where no other group writes, so the pass's result does
//! not depend on the order its groups run in.

use super::{memory, ENDPGM, STEP_LIMIT};
use anaconda_rdna::Wave;
use anaconda_shader::{DrawStop, Region, Stop, COMPUTE_REGIONS, LDS_ASSUMED_BYTES};
use anaconda_wave::compute::{launch, GroupForm, GROUP_THREADS};
use anaconda_wave::group::Group as GroupWaves;
use anaconda_wave::memory::{Memory, DWORD_BYTES};
use anaconda_wave::{Error, Wave64, VGPRS};
use std::collections::BTreeMap;

/// Groups in the pass: each writes its own 256 bytes of the memory's
/// 1024.
pub const GROUPS: u32 = 4;
/// The SGPR the groups take their number in: the one after the four the
/// program builds its descriptor in.
pub const GROUP_SGPR: u8 = 4;

/// Builds the raw descriptor of the worlds' memory in s[0:3] (as
/// `READ_MEMORY`), stores each lane's thread number v0 at byte
/// `group * 256 + 4 * v0` (s_lshl_b32 s5, s4, 8; v_lshlrev_b32 v1, 2, v0;
/// v_add_nc_u32 v1, s5, v1; buffer_store_dword v0, v1 offen), then adds
/// it to dword `v0 & 3` of the group's bytes, returning the dword before
/// (v_and_b32 v3, 3, v0; v_lshl_add_u32 v3, v3, 2, s5;
/// buffer_atomic_add v0, v3 offen glc): 16 lanes meet at each of four
/// dwords, in lane order.
pub const GROUP_WRITES: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x8f05_8804,
    0x3402_0082,
    0x4a02_0205,
    0xe070_1000,
    0x8000_0001,
    0x3606_0083,
    0xd746_0003,
    0x0015_0503,
    0xe0c8_5000,
    0x8000_0003,
    0xbf81_0000,
];

/// The byte of the count [`GROUP_APPENDS`] adds to.
pub const APPEND_COUNT_BYTE: u32 = 0x200;
/// Entries of [`GROUP_APPENDS`]' list, 16 bits each, from byte 0: one for
/// each thread of the pass.
pub const APPEND_ENTRIES: u32 = GROUPS * 64;

/// Appends each thread's number in the pass to a list, as a culling pass
/// appends what it keeps (compute replay plan S, 13.5's append test):
/// every lane adds 1 to the count at [`APPEND_COUNT_BYTE`] in the plain
/// form, its SGPR offset s5 (v_mov_b32 v1, 1; buffer_atomic_add v1, off,
/// s[0:3], s5 glc), then writes `group * 64 + v0` (s_lshl_b32 s6, s4, 6;
/// v_add_nc_u32 v2, s6, v0) to the list entry its returned count names,
/// modulo [`APPEND_ENTRIES`] as the count starts at the memory's value
/// (v_and_b32 v1, 0xff, v1): a 16_UINT typed store, idxen, through a
/// structured descriptor of stride 2 in s[8:11]. Whatever order the groups
/// run in, the count ends [`APPEND_ENTRIES`] higher and the list holds
/// each number once, the entries a dword packs written apart.
pub const GROUP_APPENDS: &[u32] = &[
    0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
    0xffff_ff00,
    0xbe81_03ff, // s_mov_b32 s1, 0x10001
    0x0001_0001,
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
    0x1101_4fac,
    0xbe85_03ff, // s_mov_b32 s5, 0x200
    0x0000_0200,
    0x7e02_0281, // v_mov_b32 v1, 1
    0xe0c8_4000, // buffer_atomic_add v1, off, s[0:3], s5 glc
    0x0500_0100,
    0xbe88_03ff, // s_mov_b32 s8, 0xffffff00
    0xffff_ff00,
    0xbe89_03ff, // s_mov_b32 s9, 0x20001
    0x0002_0001,
    0xbe8a_03ff, // s_mov_b32 s10, 0x100
    0x0000_0100,
    0xbe8b_03ff, // s_mov_b32 s11, 0x1100bfac
    0x1100_bfac,
    0x3602_02ff, // v_and_b32 v1, 0xff, v1
    0x0000_00ff,
    0x8f06_8604, // s_lshl_b32 s6, s4, 6
    0x4a04_0006, // v_add_nc_u32 v2, s6, v0
    0xe010_2000, // buffer_store_format_x v2, v1, s[8:11], 0 idxen
    0x8002_0201,
    0xbf81_0000, // s_endpgm
];

/// The count and the list's entries, sorted, of `dwords`, the memory
/// after a pass of [`GROUP_APPENDS`]: what any order of its groups gives
/// alike.
pub fn appended(dwords: &[u32]) -> (u32, Vec<u32>) {
    let list = &dwords[..(APPEND_ENTRIES / 2) as usize];
    let mut entries: Vec<u32> = list
        .iter()
        .flat_map(|dword| [dword & 0xffff, dword >> 16])
        .collect();
    entries.sort_unstable();
    let count = dwords[(APPEND_COUNT_BYTE / DWORD_BYTES as u32) as usize];
    (count, entries)
}

/// A cull program's occlusion test against an assumed depth pyramid
/// (docs/shader-draw-form.md §12.4 step 24): v4 to v11 set to -1 in the
/// active lanes, a box depth of 0.5 in v12, an `image_gather4_l` into
/// v[4:7] and an `image_gather4_l_o` into v[8:11], each through the T# at
/// s8 and the S# at s16, which no group sets (no depth compare), then the
/// box counted visible where its depth is at or above the first texel
/// gathered, in VCC. A compute wave's gathers read
/// `anaconda_wave::image::FAR_DEPTH`, so every active lane is visible.
pub const GROUP_GATHERS: &[u32] = &[
    0x7e08_02c1, // v_mov_b32 v4, -1
    0x7e0a_02c1, // v_mov_b32 v5, -1
    0x7e0c_02c1, // v_mov_b32 v6, -1
    0x7e0e_02c1, // v_mov_b32 v7, -1
    0x7e10_02c1, // v_mov_b32 v8, -1
    0x7e12_02c1, // v_mov_b32 v9, -1
    0x7e14_02c1, // v_mov_b32 v10, -1
    0x7e16_02c1, // v_mov_b32 v11, -1
    0x7e18_02f0, // v_mov_b32 v12, 0.5
    0xf110_0108, // image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
    0x0082_0400,
    0xf150_0108, // image_gather4_l_o v[8:11], v[0:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
    0x0082_0800,
    0x7c0c_090c, // v_cmp_ge_f32 vcc, v12, v4
    0xbf81_0000, // s_endpgm
];

/// `v_frexp_mant_f16 v0, v1`: refused whatever the wave holds.
pub const REFUSED_OPCODE: u32 = 0x7e00_b301;

/// `v_frexp_mant_f16 v0, v1`, then `s_endpgm`: every group's wave stops.
pub const GROUP_STOPS: &[u32] = &[REFUSED_OPCODE, 0xbf81_0000];

/// A group-shared program (docs/shader-draw-form.md §12.4 step 35):
/// builds [`GROUP_WRITES`]' descriptor in s[0:3] and the group's bytes'
/// base in s5; each thread writes its number to LDS dword `t`
/// (v_lshlrev_b32 v1, 2, v0; ds_write_b32 v1, v0), waits at a barrier,
/// reads thread `t ^ 64`'s dword (v_xor_b32 v2, 0x100, v1;
/// ds_read_b32 v3, v2) and stores it at the group's dword `t % 64`
/// (v_and_b32 v4, 0xfc, v1; v_add_nc_u32 v4, s5, v4;
/// buffer_store_dword v3, v4 offen). In a group of one wave, or past the
/// threads of a partial one, a thread's partner never wrote: its wave
/// stops (`anaconda_wave::lds::UNWRITTEN`). Two waves store at each
/// dword, in the order the group's schedule runs them.
pub const GROUP_EXCHANGE: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x8f05_8804,
    0x3402_0082,
    0xd834_0000,
    0x0000_0001,
    0xbf8a_0000,
    0x3a04_02ff,
    0x0000_0100,
    0xd8d8_0000,
    0x0300_0002,
    0x3608_02ff,
    0x0000_00fc,
    0x4a08_0805,
    0xe070_1000,
    0x8000_0304,
    0xbf81_0000,
];

/// A group-shared program of the flag pattern: every lane writes 0 to
/// LDS dword 0 (v_mov_b32 v4, 0; v_mov_b32 v6, 1; ds_write_b32 v4, v4),
/// waits, ors in bit `t >> 4` (v_lshrrev_b32 v9, 4, v0;
/// v_lshlrev_b32 v5, v9, v6; ds_or_b32 v4, v5), waits, and reads the
/// union back (ds_read_b32 v7, v4).
pub const GROUP_FLAGS: &[u32] = &[
    0x7e08_0280,
    0x7e0c_0281,
    0xd834_0000,
    0x0000_0404,
    0xbf8a_0000,
    0x2c12_0084,
    0x340a_0d09,
    0xd828_0000,
    0x0000_0504,
    0xbf8a_0000,
    0xd8d8_0000,
    0x0700_0004,
    0xbf81_0000,
];

/// A group-shared program of the two-offset forms: each thread `t` writes
/// `t` to LDS dword `t` and `4t` to dword `t + 1`
/// (v_lshlrev_b32 v1, 2, v0; ds_write2_b32 v1, v0, v1 offset1:1), so the
/// lanes' order decides each dword; waits; reads dwords `t % 64` and
/// `t % 64 + 64` (v_and_b32 v5, 0xfc, v1;
/// ds_read2st64_b32 v[3:4], v5 offset1:1); then reads at byte -4 plus 4,
/// which carries past 32 bits (v_mov_b32 v7, -4;
/// ds_read_b32 v8, v7 offset:4): every wave that gets there stops
/// (`anaconda_wave::lds::PAST_SIZE`). In a group of one wave, lane 1's
/// dword 65 was never written: the wave stops at the read
/// (`anaconda_wave::lds::UNWRITTEN`).
pub const GROUP_PAIRS: &[u32] = &[
    0x3402_0082,
    0xd838_0100,
    0x0001_0001,
    0xbf8a_0000,
    0x360a_02ff,
    0x0000_00fc,
    0xd8e0_0100,
    0x0300_0005,
    0x7e0e_02c4,
    0xd8d8_0004,
    0x0800_0007,
    0xbf81_0000,
];

/// A group-shared program of the LDS atomics (§12.4 step 103): each thread
/// writes a dword of its own, waits, then runs each atomic with a return,
/// and four without, on one of 16 dwords at four offsets, where lanes of
/// each wave meet; waits; and reads the dwords back. Its last atomic, at
/// no multiple of 4, stops every wave (`anaconda_wave::lds::UNALIGNED`).
pub const GROUP_ATOMICS: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xd569_0003, // v_mul_lo_u32 v3, v0, 0x9e3779b9
    0x0001_ff00,
    0x9e37_79b9,
    0x3a08_06c1, // v_xor_b32_e32 v4, -1, v3
    0xd834_0000, // ds_write_b32 v1, v4
    0x0000_0401,
    0xbf8a_0000, // s_barrier
    0x360a_02bc, // v_and_b32_e32 v5, 60, v1
    0xd880_0000, // ds_add_rtn_u32 v10, v5, v3
    0x0a00_0305,
    0xd884_0000, // ds_sub_rtn_u32 v11, v5, v4
    0x0b00_0405,
    0xd894_0000, // ds_min_rtn_i32 v12, v5, v3
    0x0c00_0305,
    0xd898_0000, // ds_max_rtn_i32 v13, v5, v3
    0x0d00_0305,
    0xd89c_0000, // ds_min_rtn_u32 v14, v5, v3
    0x0e00_0305,
    0xd8a0_0000, // ds_max_rtn_u32 v15, v5, v3
    0x0f00_0305,
    0xd8a4_0000, // ds_and_rtn_b32 v16, v5, v4
    0x1000_0405,
    0xd8a8_0000, // ds_or_rtn_b32 v17, v5, v3
    0x1100_0305,
    0xd8ac_0000, // ds_xor_rtn_b32 v18, v5, v3
    0x1200_0305,
    0xd8b4_0000, // ds_wrxchg_rtn_b32 v19, v5, v3
    0x1300_0305,
    0xd8c0_0000, // ds_cmpst_rtn_b32 v20, v5, v3, v4
    0x1404_0305,
    0xd840_0040, // ds_cmpst_b32 v5, v4, v3 offset:64
    0x0003_0405,
    0xd800_0040, // ds_add_u32 v5, v3 offset:64
    0x0000_0305,
    0xd818_0080, // ds_max_i32 v5, v3 offset:128
    0x0000_0305,
    0xd81c_00c0, // ds_min_u32 v5, v3 offset:192
    0x0000_0305,
    0xd884_0000, // ds_sub_rtn_u32 v25, v5, v3
    0x1900_0305,
    0xbf8a_0000, // s_barrier
    0xd8dc_2010, // ds_read2_b32 v[21:22], v5 offset0:16 offset1:32
    0x1500_0005,
    0xd8d8_00c0, // ds_read_b32 v23, v5 offset:192
    0x1700_0005,
    0xd880_0041, // ds_add_rtn_u32 v24, v5, v3 offset:65
    0x1800_0305,
    0xbf81_0000, // s_endpgm
];

/// A group-shared program of the 16-bit accesses (§12.4 step 117): each
/// thread `t` writes the low word of v3 to LDS word `t` and its high word to
/// word `t + 256`, and lanes of each wave meet at words 512 to 515; waits;
/// reads thread `t ^ 1`'s words, one of them into the high word of a copy of
/// v3, then whole dwords; and reads at an odd byte, which stops every wave
/// that gets there (`anaconda_wave::lds::UNALIGNED_WORD`). The last of 9
/// lanes alone in their wave has no partner: that wave stops at the first
/// read (`anaconda_wave::lds::UNWRITTEN`).
pub const GROUP_WORDS: &[u32] = &[
    0xd569_0003, // v_mul_lo_u32 v3, v0, 0x9e3779b9
    0x0001_ff00,
    0x9e37_79b9,
    0x3402_0081, // v_lshlrev_b32_e32 v1, 1, v0
    0xd87c_0000, // ds_write_b16 v1, v3
    0x0000_0301,
    0xda84_0200, // ds_write_b16_d16_hi v1, v3 offset:512
    0x0000_0301,
    0x3614_0086, // v_and_b32_e32 v10, 6, v0
    0xd87c_0400, // ds_write_b16 v10, v3 offset:1024
    0x0000_030a,
    0xbf8a_0000, // s_barrier
    0x3a04_0282, // v_xor_b32_e32 v2, 2, v1
    0xd8f0_0000, // ds_read_u16 v5, v2
    0x0500_0002,
    0x7e0c_0303, // v_mov_b32_e32 v6, v3
    0xda9c_0200, // ds_read_u16_d16_hi v6, v2 offset:512
    0x0600_0002,
    0x3608_02ff, // v_and_b32_e32 v4, 0xfc, v1
    0x0000_00fc,
    0xd8d8_0200, // ds_read_b32 v7, v4 offset:512
    0x0700_0004,
    0x3616_0084, // v_and_b32_e32 v11, 4, v0
    0xd8d8_0400, // ds_read_b32 v12, v11 offset:1024
    0x0c00_000b,
    0xd8f0_0201, // ds_read_u16 v9, v4 offset:513
    0x0900_0004,
    0xbf81_0000, // s_endpgm
];

/// A group-shared program in which each thread writes the low word alone of a
/// dword of its own, then reads the dword, whose other word no wave wrote
/// (`anaconda_wave::lds::UNWRITTEN`).
pub const GROUP_HALF_WRITTEN: &[u32] = &[
    0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
    0xd87c_0000, // ds_write_b16 v1, v0
    0x0000_0001,
    0xd8d8_0000, // ds_read_b32 v2, v1
    0x0200_0001,
    0xbf81_0000, // s_endpgm
];

/// The step limit [`GROUP_WAITS`] is also run with: wave 0 meets it as it
/// goes on from the barrier, after wave 1 has stopped.
pub const GROUP_WAITS_STEP_LIMIT: u32 = 5;

/// A group-shared program in which only wave 0 waits
/// (v_mov_b32 v1, 0; v_readfirstlane_b32 s0, v0; s_cmp_eq_u32 s0, 0; s_cbranch_scc0 2;
/// s_barrier; v_mov_b32 v1, 1), then every wave reads LDS byte v1
/// (ds_read_b32 v2, v1): wave 0 at byte 1 stops
/// (`anaconda_wave::lds::UNALIGNED`), the others, at byte 0, which no wave
/// wrote, stop too (`anaconda_wave::lds::UNWRITTEN`), while wave 0 waits.
pub const GROUP_WAITS: &[u32] = &[
    0x7e02_0280,
    0x7e00_0500,
    0xbf06_8000,
    0xbf84_0002,
    0xbf8a_0000,
    0x7e02_0281,
    0xd8d8_0000,
    0x0200_0001,
    0xbf81_0000,
];

/// What a program for waves of 32 lanes keeps beside its lane masks
/// (docs/shader-draw-form.md §12.4 step 88): builds [`GROUP_WRITES`]'
/// descriptor in s[0:3], puts 0x100 in s9 and 0x200 in vcc_hi, compares
/// to s8 and to the odd s11, adds under each mask, branches on a VCC whose
/// own lanes are set, then not, and stores [`narrow_mask_value`] at the
/// thread's dword of its group's 256 bytes.
pub const NARROW_MASKS: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x8f05_8804, // s_lshl_b32 s5, s4, 8
    0x3408_0082, // v_lshlrev_b32_e32 v4, 2, v0
    0x4a08_0805, // v_add_nc_u32_e32 v4, s5, v4
    0xb009_0100, // s_movk_i32 s9, 0x100
    0xb06b_0200, // s_movk_i32 vcc_hi, 0x200
    0xd4c4_0008, // v_cmp_gt_u32_e64 s8, 16, v0
    0x0002_0090,
    0xd501_0001, // v_cndmask_b32_e64 v1, 1, 2, s8
    0x0021_0481,
    0xd4c1_000b, // v_cmp_lt_u32_e64 s11, 7, v0
    0x0002_0087,
    0xbe8a_3c0b, // s_and_saveexec_b32 s10, s11
    0x4a02_0288, // v_add_nc_u32_e32 v1, 8, v1
    0xbefe_030a, // s_mov_b32 exec_lo, s10
    0x7d88_00ff, // v_cmp_gt_u32_e32 vcc_lo, 0x200, v0
    0x0000_0200,
    0xbf86_0001, // s_cbranch_vccz 1
    0x4a02_0290, // v_add_nc_u32_e32 v1, 16, v1
    0x7d82_00ff, // v_cmp_lt_u32_e32 vcc_lo, 0x200, v0
    0x0000_0200,
    0xbf87_0001, // s_cbranch_vccnz 1
    0x4a02_02a0, // v_add_nc_u32_e32 v1, 32, v1
    0xbf86_0001, // s_cbranch_vccz 1
    0x4a02_02c0, // v_add_nc_u32_e32 v1, 64, v1
    0x4a02_0209, // v_add_nc_u32_e32 v1, s9, v1
    0x4a02_026b, // v_add_nc_u32_e32 v1, vcc_hi, v1
    0xe070_1000, // buffer_store_dword v1, v4, s[0:3], 0 offen
    0x8000_0104,
    0xbf81_0000, // s_endpgm
];
/// The dwords of [`NARROW_MASKS`] that add under the mask in s11. Without
/// them a wave of 64 lanes runs the program to its end, and stores what
/// its two pairs wrote over.
pub const NARROW_MASKS_ODD: std::ops::Range<usize> = 16..21;

/// What thread `thread` of a group of [`NARROW_MASKS`] stores.
pub fn narrow_mask_value(thread: u32) -> u32 {
    let (below_16, above_7) = (thread < 16, thread > 7);
    1 + u32::from(below_16) + 8 * u32::from(above_7) + 16 + 32 + 0x300
}

/// A group of `threads` threads in x run as waves of 32 lanes.
pub fn narrow(threads: usize) -> GroupForm {
    GroupForm {
        wave: Wave::Wave32,
        ..threads.into()
    }
}

/// Passes of groups in waves of 32 lanes: a partial wave, one and two, a
/// partial third and eight, and two pairs of waves that exchange through
/// their group's LDS; and groups of the most threads, 1,024, that exchange so
/// in waves of each size (step 133).
pub fn narrow_passes() -> [(&'static [u32], GroupForm, [u32; 3]); 8] {
    [
        (NARROW_MASKS, narrow(17), [GROUPS, 1, 1]),
        (NARROW_MASKS, narrow(32), [GROUPS, 1, 1]),
        (NARROW_MASKS, narrow(64), [GROUPS, 1, 1]),
        (NARROW_MASKS, narrow(72), [1; 3]),
        (NARROW_MASKS, narrow(256), [1; 3]),
        (GROUP_EXCHANGE, narrow(128), [GROUPS, 1, 1]),
        (GROUP_EXCHANGE, narrow(1024), [1; 3]),
        (GROUP_EXCHANGE, 1024.into(), [1; 3]),
    ]
}

/// Dispatches whose threads each store at a dword of their own in the
/// worlds' memory (docs/shader-draw-form.md §12.4 step 82): the form of a
/// group, then the groups in x, y and z. Threads of a partial wave, of one
/// wave and of two over every dimension; threads in x alone in groups of
/// y; groups in z of a program not given their number in z, each of
/// which stores what the others do; and, in waves of 32 lanes (step 88),
/// threads of a partial wave and of eight.
pub const GRIDS: [(GroupForm, [u32; 3]); 7] = [
    (grid(Wave::Wave64, [4, 2, 2], [true; 3]), [2, 4, 2]),
    (
        grid(Wave::Wave64, [8, 8, 1], [true, true, false]),
        [2, 2, 1],
    ),
    (grid(Wave::Wave64, [8, 4, 4], [true; 3]), [1, 2, 1]),
    (
        grid(Wave::Wave64, [64, 1, 1], [true, true, false]),
        [1, 4, 1],
    ),
    (
        grid(Wave::Wave64, [4, 8, 1], [true, true, false]),
        [2, 2, 3],
    ),
    (grid(Wave::Wave32, [4, 2, 2], [true; 3]), [2, 4, 2]),
    (grid(Wave::Wave32, [8, 8, 4], [true; 3]), [1, 1, 1]),
];

/// Groups of `threads` threads run as waves of size `wave`, given all of a
/// thread's numbers and the `group_numbers`.
const fn grid(wave: Wave, threads: [usize; 3], group_numbers: [bool; 3]) -> GroupForm {
    GroupForm {
        wave,
        threads,
        thread_numbers: 3,
        group_numbers,
        vgprs: VGPRS,
    }
}

/// `v_lshl_add_u32 v<dst>, <src0>, <shift>, v<src2>`.
pub fn lshl_add(dst: u32, src0: u32, shift: u32, src2: u32) -> [u32; 2] {
    const INLINE_ZERO: u32 = 128;
    [
        0xd746_0000 | dst,
        src0 | (INLINE_ZERO + shift) << 9 | (VGPR_SOURCE + src2) << 18,
    ]
}

/// The program of one of the [`GRIDS`]: builds [`GROUP_WRITES`]'
/// descriptor in s[0:3], adds to each thread's numbers in v0 to v2 those
/// of its group, from s4, times the threads of a group (v3 to v5), waits
/// at a barrier, which runs a group's waves together, and stores the three
/// in one dword (v7) at the dword of the thread's place in the dispatch,
/// counted along x, then y, then z (v6). Every count is a power of two.
pub fn grid_program(form: GroupForm, groups: [u32; 3]) -> Vec<u32> {
    let threads = form.threads.map(|n| n as u32);
    let [wide, high, _] = [0, 1, 2].map(|axis| threads[axis] * groups[axis]);
    let mut program = GROUP_WRITES[..7].to_vec();
    let mut sgpr = u32::from(GROUP_SGPR);
    for axis in 0..3 {
        let (number, thread) = (3 + axis as u32, axis as u32);
        if form.group_numbers[axis] {
            program.extend(lshl_add(number, sgpr, threads[axis].ilog2(), thread));
            sgpr += 1;
        } else {
            program.push(vop2(V_ADD_NC_U32, number, 128, thread));
        }
    }
    let (x, y, z) = (3, VGPR_SOURCE + 4, VGPR_SOURCE + 5);
    program.extend(lshl_add(6, y, wide.ilog2(), x));
    program.extend(lshl_add(6, z, (wide * high).ilog2(), 6));
    program.push(0x340c_0c82); // v_lshlrev_b32 v6, 2, v6
    program.extend(lshl_add(7, y, 8, x));
    program.extend(lshl_add(7, z, 16, 7));
    program.push(0xbf8a_0000); // s_barrier
    program.extend([0xe070_1000, 0x8000_0706]); // buffer_store_dword v7, v6, s[0:3], 0 offen
    program.push(ENDPGM);
    program
}

/// What one of the [`GRIDS`] leaves in the memory's first dwords: each
/// thread's numbers in the dispatch, x in the low byte, then y, then z.
pub fn grid_stored(form: GroupForm, groups: [u32; 3]) -> Vec<u32> {
    let size = [0, 1, 2].map(|axis| {
        let groups = if form.group_numbers[axis] {
            groups[axis]
        } else {
            1
        };
        form.threads[axis] as u32 * groups
    });
    let mut stored = Vec::new();
    for z in 0..size[2] {
        for y in 0..size[1] {
            stored.extend((0..size[0]).map(|x| x | y << 8 | z << 16));
        }
    }
    stored
}

/// The VOP2 opcode field's shift.
const VOP2_OP_SHIFT: u32 = 25;
/// The VOP2 destination field's shift.
const VOP2_DST_SHIFT: u32 = 17;
/// The VOP2 VGPR source 1 field's shift.
const VOP2_SRC1_SHIFT: u32 = 9;
/// `v_add_f32`'s VOP2 opcode.
const V_ADD_F32: u32 = 3;
/// `v_add_nc_u32`'s VOP2 opcode.
const V_ADD_NC_U32: u32 = 0x25;
/// The first VGPR as a VOP2 source 0.
const VGPR_SOURCE: u32 = 256;
/// The float inline constants 0.5, 1.0, 2.0 and 4.0 as a source 0.
const FLOAT_CONSTANTS: [u32; 4] = [240, 242, 244, 246];
/// VGPRs each kind of addition of [`many_instances`] cycles through.
const CYCLED: u32 = 16;
/// The first VGPR the float additions write, past v0, the thread number,
/// whose small integers are denormal floats.
const FIRST_FLOAT: u32 = 1;

/// `v_<op> v<dst>, <src0>, v<src1>` in the VOP2 encoding.
fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << VOP2_OP_SHIFT | dst << VOP2_DST_SHIFT | src1 << VOP2_SRC1_SHIFT | src0
}

/// `count` float additions of a constant (v_add_f32), each followed by an
/// integer addition (v_add_nc_u32), and every third by a second, each pair
/// of registers its own among 16, then `last`, if any, and `s_endpgm`:
/// many cases of one float shape and of one lane shape
/// (docs/shader-draw-form.md §12.4 step 31). The extra integer additions,
/// which do not stop, move the float additions' dwords against their stop
/// numbers, so those and the next dword come from the argument table. The
/// floats stay small sums of the constants from 0: exact, never denormal.
pub fn many_instances(count: u32, last: Option<u32>) -> Vec<u32> {
    let mut program = additions(count, FIRST_FLOAT);
    program.extend(last);
    program.push(ENDPGM);
    program
}

/// The additions of [`many_instances`], of the 32 VGPRs from `first`.
pub fn additions(count: u32, first: u32) -> Vec<u32> {
    let mut program = Vec::new();
    for i in 0..count {
        let (dst, src) = (first + i % CYCLED, first + (i + 5) % CYCLED);
        let constant = FLOAT_CONSTANTS[i as usize % FLOAT_CONSTANTS.len()];
        program.push(vop2(V_ADD_F32, dst, constant, src));
        let int = |reg| reg + CYCLED;
        let sum = vop2(V_ADD_NC_U32, int(dst), VGPR_SOURCE + src, int(src));
        program.push(sum);
        if i % 3 == 0 {
            program.push(sum);
        }
    }
    program
}

/// The wave every group of the pass is launched from: no register set,
/// given the worlds' memory.
pub fn head() -> Wave64 {
    let mut head = Wave64::new();
    head.memory = memory();
    head
}

/// A group's wave as launched, as run, and how its run ended.
pub type Group = (Wave64, Wave64, Result<u64, Error>);

/// Each [`Group`] of a pass of `program`, the groups run in order on one
/// memory; and that memory after them.
pub fn interpreted(program: &[u32]) -> (Vec<Group>, Memory) {
    interpreted_threads(program, GROUP_THREADS)
}

/// As [`interpreted`], for groups of `threads` threads: a partial wave
/// when fewer than [`GROUP_THREADS`].
pub fn interpreted_threads(program: &[u32], threads: usize) -> (Vec<Group>, Memory) {
    interpreted_within(program, threads, STEP_LIMIT)
}

/// As [`interpreted_threads`], each wave stopped after `step_limit`
/// steps.
pub fn interpreted_within(
    program: &[u32],
    threads: usize,
    step_limit: u32,
) -> (Vec<Group>, Memory) {
    let mut memory = memory();
    let mut waves = Vec::new();
    for group in 0..GROUPS {
        let mut from = head();
        from.memory = memory.clone();
        let launched = launch(&from, GROUP_SGPR.into(), group, threads);
        let mut ran = launched.clone();
        let ended = ran.run(program, u64::from(step_limit));
        memory = ran.memory.clone();
        waves.push((launched, ran, ended));
    }
    (waves, memory)
}

/// Each group of a pass of `program` in groups of `threads` threads in x,
/// run as [`interpreted_grid`] runs them.
pub fn interpreted_groups(
    program: &[u32],
    threads: usize,
    step_limit: u32,
) -> (Vec<Group>, Memory) {
    interpreted_grid(program, threads.into(), [GROUPS, 1, 1], step_limit)
}

/// Each group of a dispatch of `program` of `groups` groups of the form
/// `form`, run as `anaconda_wave::group::Group` runs one, the groups in
/// order, along x, then y, then z, on one memory, each wave stopped after
/// `step_limit` steps: each wave as launched, as run and how its run
/// ended, in the order of their states in the pass (group by group, wave
/// by wave); and the memory after.
pub fn interpreted_grid(
    program: &[u32],
    form: GroupForm,
    [groups_x, groups_y, groups_z]: [u32; 3],
    step_limit: u32,
) -> (Vec<Group>, Memory) {
    let lds_dwords = (LDS_ASSUMED_BYTES / DWORD_BYTES as u32) as usize;
    let mut memory = memory();
    let mut waves = Vec::new();
    let along_x = |y, z| (0..groups_x).map(move |x| [x, y, z]);
    let numbers = (0..groups_z).flat_map(|z| (0..groups_y).flat_map(move |y| along_x(y, z)));
    for group in numbers {
        let mut from = head();
        from.memory = memory.clone();
        let mut ran = GroupWaves::launch(&from, GROUP_SGPR.into(), group, form, lds_dwords);
        let launched = ran.waves.clone();
        let ended = ran.run(program, u64::from(step_limit));
        memory = ran.waves[0].memory.clone();
        waves.extend(zipped(launched, ran.waves, ended));
    }
    (waves, memory)
}

/// The three lists of [`interpreted_groups`]' waves, zipped.
fn zipped(
    launched: Vec<Wave64>,
    ran: Vec<Wave64>,
    ended: Vec<Result<u64, Error>>,
) -> impl Iterator<Item = Group> {
    launched
        .into_iter()
        .zip(ran)
        .zip(ended)
        .map(|((launched, ran), ended)| (launched, ran, ended))
}

/// How a compute entry's `stops` buffer counts a wave the interpreter
/// stopped with `stop`: the step limit in its own slot, where it leaves
/// no place (each wave's outcome gives it), every other stop as the
/// program's reason.
fn counted_as(stop: &Error) -> DrawStop {
    match stop {
        Error::StepLimit { .. } => DrawStop::StepLimit,
        stop => DrawStop::Program(Stop::Program(stop.clone())),
    }
}

/// The waves of `ended` that stopped, by what the `stops` buffer counts
/// them as ([`counted_as`]), each as it prints, as
/// [`counted_by_reason`] gives the buffer's counts.
pub fn stopped_by_reason<'a>(
    ended: impl IntoIterator<Item = &'a Result<u64, Error>>,
) -> BTreeMap<String, u32> {
    let mut stopped = BTreeMap::new();
    for stop in ended.into_iter().filter_map(|ended| ended.as_ref().err()) {
        *stopped
            .entry(format!("{:?}", counted_as(stop)))
            .or_default() += 1;
    }
    stopped
}

/// `counted`, as `Lowered::draw_outcome` reads a `stops` buffer, keyed as
/// [`stopped_by_reason`] keys the interpreter's stops.
pub fn counted_by_reason(counted: Vec<(DrawStop, u32)>) -> BTreeMap<String, u32> {
    counted
        .into_iter()
        .map(|(stop, count)| (format!("{stop:?}"), count))
        .collect()
}

/// As many regions as a compute program's waves are given
/// ([`COMPUTE_REGIONS`]), each in its own 4 GiB span, region `n`'s low
/// halves from `n` times [`REGION_LOW`], so the 32-bit addresses of no two
/// overlap and each address [`THREE_REGION_WRITES`] and
/// [`LAST_REGION_COPY`] write or read is given by one region only.
pub const REGIONS: [Region; COMPUTE_REGIONS] = {
    let mut regions = [Region::NONE; COMPUTE_REGIONS];
    let mut n = 0;
    while n < COMPUTE_REGIONS {
        regions[n] = Region {
            base: ((n as u64 + 1) << 32) + (n * REGION_LOW) as u64,
            dwords: REGION_DWORDS as u32,
        };
        n += 1;
    }
    regions
};
/// Dwords in each of [`REGIONS`].
const REGION_DWORDS: usize = 8;
/// How far apart the regions' low halves are.
const REGION_LOW: usize = 0x100;
/// The value lane 0's VGPR n is given is this plus n.
const VGPR_VALUES: u32 = 0xa0;

/// Builds a raw descriptor with a base of 0 in s[0:3] (as
/// [`GROUP_WRITES`] does, so each address is a 32-bit one widened against
/// the region's base), then from lane 0 alone, at its offset v1 of 0,
/// writes the second region (a store of v4 at 260 and an atomic add of
/// v5 at 264, without glc), the first (a store of v6 at 8) and the third
/// (a store of v7 at 516).
pub const THREE_REGION_WRITES: &[u32] = &[
    0xbe80_0380, // s_mov_b32 s0, 0
    0xbe81_03ff, // s_mov_b32 s1, 0x10000
    0x0001_0000,
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
    0x1101_4fac,
    0xe070_1104, // buffer_store_dword v4, v1, s[0:3], 0 offen offset:260
    0x8000_0401,
    0xe0c8_1108, // buffer_atomic_add v5, v1, s[0:3], 0 offen offset:264
    0x8000_0501,
    0xe070_1008, // buffer_store_dword v6, v1, s[0:3], 0 offen offset:8
    0x8000_0601,
    0xe070_1204, // buffer_store_dword v7, v1, s[0:3], 0 offen offset:516
    0x8000_0701,
    0xbf81_0000, // s_endpgm
];

/// As [`THREE_REGION_WRITES`], with the same descriptor, from lane 0
/// alone: reads the eighth region, the last, at 0x704 (its dword 1) into
/// v8, stores it to the first at 12 (its dword 3), and stores v7 to the
/// eighth at 0x708 (its dword 2).
pub const LAST_REGION_COPY: &[u32] = &[
    0xbe80_0380, // s_mov_b32 s0, 0
    0xbe81_03ff, // s_mov_b32 s1, 0x10000
    0x0001_0000,
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
    0x1101_4fac,
    0xe030_1704, // buffer_load_dword v8, v1, s[0:3], 0 offen offset:1796
    0x8000_0801,
    0xbf8c_3f70, // s_waitcnt vmcnt(0)
    0xe070_100c, // buffer_store_dword v8, v1, s[0:3], 0 offen offset:12
    0x8000_0801,
    0xe070_1708, // buffer_store_dword v7, v1, s[0:3], 0 offen offset:1800
    0x8000_0701,
    0xbf81_0000, // s_endpgm
];

/// Each of [`REGIONS`]' dwords before the program runs: region `n`'s
/// count up from `(n + 1) * 0x100`.
pub fn region_images() -> [Vec<u32>; COMPUTE_REGIONS] {
    std::array::from_fn(|n| {
        let from = (n as u32 + 1) * 0x100;
        (from..).take(REGION_DWORDS).collect()
    })
}

/// The wave [`THREE_REGION_WRITES`] and [`LAST_REGION_COPY`] run on: lane
/// 0 alone, with v4 to v7 set, its memory writable.
pub fn region_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 1;
    wave.writable = true;
    for reg in 4..=7 {
        wave.set_vgpr(reg, 0, VGPR_VALUES + u32::from(reg));
    }
    wave
}

/// [`region_wave`] as the interpreter runs `program` on it, how the run
/// ended, and each region's dwords after. The interpreter holds one run
/// of memory, so it is given one from the first region's base over the
/// regions' low halves, and each region is read back from where its low
/// half falls in it.
pub fn regions_interpreted(
    program: &[u32],
) -> (Wave64, Result<u64, Error>, [Vec<u32>; COMPUTE_REGIONS]) {
    regions_interpreted_within(program, STEP_LIMIT)
}

/// As [`regions_interpreted`], the wave stopped after `step_limit` steps.
pub fn regions_interpreted_within(
    program: &[u32],
    step_limit: u32,
) -> (Wave64, Result<u64, Error>, [Vec<u32>; COMPUTE_REGIONS]) {
    let at: [usize; COMPUTE_REGIONS] =
        std::array::from_fn(|n| n * REGION_LOW / DWORD_BYTES as usize);
    let mut dwords = vec![0; at[COMPUTE_REGIONS - 1] + REGION_DWORDS];
    for (from, image) in at.iter().zip(region_images()) {
        dwords[*from..from + REGION_DWORDS].copy_from_slice(&image);
    }
    let mut wave = region_wave();
    wave.memory = Memory {
        base: REGIONS[0].base,
        dwords,
    };
    let ended = wave.run(program, u64::from(step_limit));
    let after = &wave.memory.dwords;
    let regions = at.map(|from| after[from..from + REGION_DWORDS].to_vec());
    (wave, ended, regions)
}

/// A program of the smallest title compute program's shape (compute
/// replay plan D): its table's low half in s4, one root constant in s5,
/// the group's number in s6 ([`TABLE_STORES_USER_SGPRS`]) and the thread's
/// in v0. It copies the constant out (s_mov_b32 s7, s5), makes s[4:5] the
/// table's address (s_mov_b32 s5, 0), loads slot 0's buffer descriptor
/// (s_load_dwordx4 s[8:11], s[4:5], 0x0; s_waitcnt lgkmcnt(0)), and each
/// thread stores [`TABLE_STORES_RECORD`] at `constant * (group * 64 +
/// thread)` through it (s_lshl_b32 s12, s6, 6; v_add_nc_u32 v1, s12, v0;
/// v_mul_lo_u32 v1, v1, s7; four v_mov_b32; buffer_store_dwordx4 v[2:5],
/// v1, s[8:11], 0 offen).
pub const TABLE_STORES: &[u32] = &[
    0xbe87_0305, // s_mov_b32 s7, s5
    0xbe85_0380, // s_mov_b32 s5, 0
    0xf408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xfa00_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x8f0c_8606, // s_lshl_b32 s12, s6, 6
    0x4a02_000c, // v_add_nc_u32 v1, s12, v0
    0xd569_0001, // v_mul_lo_u32 v1, v1, s7
    0x0000_0f01,
    0x7e04_0280, // v_mov_b32 v2, 0
    0x7e06_0281, // v_mov_b32 v3, 1
    0x7e08_0281, // v_mov_b32 v4, 1
    0x7e0a_0280, // v_mov_b32 v5, 0
    0xe078_1000, // buffer_store_dwordx4 v[2:5], v1, s[8:11], 0 offen
    0x8002_0201,
    0xbf81_0000, // s_endpgm
];
/// [`TABLE_STORES`]' user SGPRs: the table in s4 and the constant in s5;
/// the group's number goes in the next.
pub const TABLE_STORES_USER_SGPRS: u16 = 6;
/// The SGPRs [`TABLE_STORES`] reads its table's low half and its constant
/// from.
pub const TABLE_STORES_TABLE_SGPR: u8 = 4;
pub const TABLE_STORES_CONSTANT_SGPR: u8 = 5;
/// The four dwords each thread of [`TABLE_STORES`] stores.
pub const TABLE_STORES_RECORD: [u32; 4] = [0, 1, 1, 0];

/// [`TABLE_STORES`] storing through the buffer descriptor at each of
/// `offsets`, bytes into its table, in turn (§12.4 step 46): its moves,
/// the thread's byte and the record (`s_mov_b32` to `v_mov_b32 v5, 0`),
/// then for each offset the descriptor's load with that offset and its
/// wait, and the store through it; `s_endpgm`. Each store reads
/// s[8:11] before the next load writes them.
pub fn table_stores_through(offsets: &[u32]) -> Vec<u32> {
    use std::ops::Range;
    const MOVES: Range<usize> = 0..2;
    const LOAD: Range<usize> = 2..5;
    const LOAD_OFFSET: usize = 1;
    const RECORD: Range<usize> = 5..13;
    const STORE: Range<usize> = 13..15;
    const END: Range<usize> = 15..16;
    assert_eq!(
        TABLE_STORES[LOAD][LOAD_OFFSET], 0xfa00_0000,
        "s_load_dwordx4's offset"
    );
    let mut program = [&TABLE_STORES[MOVES], &TABLE_STORES[RECORD]].concat();
    for offset in offsets {
        let mut load = TABLE_STORES[LOAD].to_vec();
        load[LOAD_OFFSET] |= offset;
        program.extend(load);
        program.extend_from_slice(&TABLE_STORES[STORE]);
    }
    program.extend_from_slice(&TABLE_STORES[END]);
    program
}

/// A program that reads a view heap record at a run-time index (§12.4
/// step 43): its table's low half in s4, the view heap's low half in s5
/// and the record's index, a root constant, in s6; the group's number
/// goes in s7 ([`HEAP_LOADS_USER_SGPRS`]). It makes s[12:13] the heap's
/// address (s_mov_b32 s12, s5; s_mov_b32 s13, 0) and s[4:5] the table's
/// (s_mov_b32 s5, 0), takes the record's offset (s_lshl_b32 s6, s6, 5),
/// loads the record off the heap with the offset in a register
/// (s_load_dwordx4 s[16:19], s[12:13], s6) and slot 0's buffer
/// descriptor (s_load_dwordx4 s[8:11], s[4:5], 0x0), loads the first
/// dword of the record's buffer (s_buffer_load_dword s20, s[16:19], 0x0)
/// and every thread stores it at the start of slot 0's buffer
/// (v_mov_b32 v1, s20; buffer_store_dword v1, off, s[8:11], 0).
pub const HEAP_LOADS: &[u32] = &[
    0xbe8c_0305, // s_mov_b32 s12, s5
    0xbe8d_0380, // s_mov_b32 s13, 0
    0xbe85_0380, // s_mov_b32 s5, 0
    0x8f06_8506, // s_lshl_b32 s6, s6, 5
    0xf408_0406, // s_load_dwordx4 s[16:19], s[12:13], s6
    0x0c00_0000,
    0xf408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0x0
    0xfa00_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xf420_0508, // s_buffer_load_dword s20, s[16:19], 0x0
    0xfa00_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x7e02_0214, // v_mov_b32 v1, s20
    0xe070_0000, // buffer_store_dword v1, off, s[8:11], 0
    0x8002_0100,
    0xbf81_0000, // s_endpgm
];
/// [`HEAP_LOADS`]' user SGPRs: the table in s4, the heap in s5 and the
/// record's index in s6; the group's number goes in the next.
pub const HEAP_LOADS_USER_SGPRS: u16 = 7;
/// The SGPRs [`HEAP_LOADS`] reads its table's low half, the heap's low
/// half and the record's index from.
pub const HEAP_LOADS_TABLE_SGPR: u8 = 4;
pub const HEAP_LOADS_HEAP_SGPR: u8 = 5;
pub const HEAP_LOADS_INDEX_SGPR: u8 = 6;
/// The heap record [`HEAP_LOADS`] is given: past the eight the queue reads
/// on the CPU, so only the wave reads it.
pub const HEAP_LOADS_INDEX: u32 = 0x11;
