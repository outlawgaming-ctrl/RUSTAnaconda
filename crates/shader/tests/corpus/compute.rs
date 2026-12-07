//! A compute program's pass (compute replay plan C2): groups launched as
//! `anaconda_wave::compute::launch` launches them, each writing the
//! worlds' memory where no other group writes, so the pass's result does
//! not depend on the order its groups run in.

use super::{memory, STEP_LIMIT};
use anaconda_shader::Region;
use anaconda_wave::compute::launch;
use anaconda_wave::memory::{Memory, DWORD_BYTES};
use anaconda_wave::{Error, Wave64};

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

/// `s_barrier`, then `s_endpgm`: every group's wave stops, given writable
/// memory.
pub const GROUP_BARRIER: &[u32] = &[0xbf8a_0000, 0xbf81_0000];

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
    let mut memory = memory();
    let mut waves = Vec::new();
    for group in 0..GROUPS {
        let mut from = head();
        from.memory = memory.clone();
        let launched = launch(&from, GROUP_SGPR.into(), group);
        let mut ran = launched.clone();
        let ended = ran.run(program, u64::from(STEP_LIMIT));
        memory = ran.memory.clone();
        waves.push((launched, ran, ended));
    }
    (waves, memory)
}

/// Two regions in different 4 GiB spans whose 32-bit addresses do not
/// overlap: the first's low halves run from 0, the second's from
/// [`SECOND_LOW`], so each address of [`TWO_REGION_WRITES`] is given by
/// one region only.
pub const TWO_REGIONS: [Region; 2] = [
    Region {
        base: 0x1_0000_0000,
        dwords: REGION_DWORDS as u32,
    },
    Region {
        base: 0x2_0000_0000 + SECOND_LOW as u64,
        dwords: REGION_DWORDS as u32,
    },
];
/// Dwords in each of [`TWO_REGIONS`].
const REGION_DWORDS: usize = 8;
/// The low half of the second region's base.
const SECOND_LOW: usize = 0x100;
/// Where the second region's dwords start in the one run of memory the
/// interpreter is given.
const SECOND_AT: usize = SECOND_LOW / DWORD_BYTES as usize;
/// The value lane 0's VGPR n is given is this plus n.
const VGPR_VALUES: u32 = 0xa0;

/// Builds a raw descriptor with a base of 0 in s[0:3] (as
/// [`GROUP_WRITES`] does, so each address is a 32-bit one widened against
/// the region's base), then from lane 0 alone, at its offset v1 of 0,
/// writes the second region (a store of v4 at 260 and an atomic add of
/// v5 at 264, without glc) and the first (a store of v6 at 8).
pub const TWO_REGION_WRITES: &[u32] = &[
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
    0xbf81_0000, // s_endpgm
];

/// Each of [`TWO_REGIONS`]' dwords before the program runs.
pub fn two_region_images() -> [Vec<u32>; 2] {
    let image = |from: u32| (from..).take(REGION_DWORDS).collect();
    [image(0x100), image(0x200)]
}

/// The wave [`TWO_REGION_WRITES`] runs on: lane 0 alone, with v4 to v6
/// set, its memory writable.
pub fn two_region_wave() -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = 1;
    wave.writable = true;
    for reg in 4..=6 {
        wave.set_vgpr(reg, 0, VGPR_VALUES + u32::from(reg));
    }
    wave
}

/// [`two_region_wave`] as the interpreter runs [`TWO_REGION_WRITES`] on
/// it, how the run ended, and each region's dwords after. The
/// interpreter holds one run of memory, so it is given one from the first
/// region's base over both regions' low halves, and each region is read
/// back from where its low half falls in it.
pub fn two_regions_interpreted() -> (Wave64, Result<u64, Error>, [Vec<u32>; 2]) {
    let [first, second] = two_region_images();
    let mut dwords = vec![0; SECOND_AT + REGION_DWORDS];
    dwords[..REGION_DWORDS].copy_from_slice(&first);
    dwords[SECOND_AT..].copy_from_slice(&second);
    let mut wave = two_region_wave();
    wave.memory = Memory {
        base: TWO_REGIONS[0].base,
        dwords,
    };
    let ended = wave.run(TWO_REGION_WRITES, u64::from(STEP_LIMIT));
    let after = &wave.memory.dwords;
    let regions = [after[..REGION_DWORDS].to_vec(), after[SECOND_AT..].to_vec()];
    (wave, ended, regions)
}
