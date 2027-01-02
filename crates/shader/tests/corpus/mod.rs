//! The programs and waves the lowered shaders are checked with, and the
//! check: a shader must leave every wave as `anaconda-wave` leaves it.
//!
//! The instructions are the ones the interpreter's own tests run, read
//! from that file's source so the two stay one list: every opcode the
//! interpreter runs, every modifier, and every word it refuses.

pub mod compute;
pub mod image;
pub mod mesh;
pub mod pixel_store;
pub mod quad;

use anaconda_measure::{Hatch, HatchTally};
use anaconda_rdna::{decode_wave, Instruction, Wave};
use anaconda_shader::{
    give_images, give_written, lower, lower_compute_sized, lower_fetching, lower_lane,
    lower_lane_fetching, lower_lane_with, lower_sized, memory_image, LaneLaunch, Lowered, Region,
    Stop, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST,
};
use anaconda_wave::fetch::{Buffer, Fetch, Fetching, Format, Input, FLOAT_BYTES};
use anaconda_wave::input::Param;
use anaconda_wave::jump::Code;
use anaconda_wave::memory::{Memory, DWORD_BYTES};
use anaconda_wave::{Error, Refusal, Wave64, HALF_LANES, LANES, SGPRS, VGPRS};

/// The interpreter's tests: each `&[0x...]` in them is one instruction.
const INTERPRETER_TESTS: &str = include_str!("../../../wave/src/tests.rs");
/// Its tests of a wave of 32 lanes, read the same.
const NARROW_TESTS: &str = include_str!("../../../wave/src/tests/narrow.rs");
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// More steps than any program here takes, but the one that never ends.
pub const STEP_LIMIT: u32 = 100;

/// Half-float arithmetic of the wave's own values, cleared of NaNs and
/// infinities first: packed opcodes, whose two values share the float unit
/// with the one of those between them, words by op_sel and SDWA, and a sum
/// into its own source.
const HALF_SUMS: [u32; 23] = [
    0x3600_00ff, // v_and_b32_e32 v0, 0xbfffbfff, v0
    0xbfff_bfff,
    0x3604_04ff, // v_and_b32_e32 v2, 0xbfffbfff, v2
    0xbfff_bfff,
    0x3606_06ff, // v_and_b32_e32 v3, 0xbfffbfff, v3
    0xbfff_bfff,
    0xcc0f_4904, // v_pk_add_f16 v4, v0, v2 op_sel:[1,0] op_sel_hi:[0,1]
    0x5002_0500, // neg_lo:[0,1] neg_hi:[1,0]
    0xcc0e_4005, // v_pk_fma_f16 v5, v0, v2, v3
    0x1c0e_0500,
    0x7e0e_1700, // v_cvt_f32_f16_e32 v7, v0
    0x060e_0f07, // v_add_f32_e32 v7, v7, v7
    0xcc10_4006, // v_pk_mul_f16 v6, v4, v2
    0x1802_0504,
    0xd74b_6c08, // v_fma_f16 v8, v0, -v2, |v3| op_sel:[1,0,1,1]
    0x440e_0500,
    0x6c06_0500, // v_fmac_f16_e32 v3, v0, v2
    0x7e02_b100, // v_exp_f16_e32 v1, v0
    0x7d92_0500, // v_cmp_lt_f16_e32 vcc, v0, v2
    0x660a_06f9, // v_sub_f16_sdwa v5, v0, v3 dst_sel:WORD_0
    0x0505_1400, // dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_1
    0x660a_0705, // v_sub_f16_e32 v5, v5, v3
    ENDPGM,
];

/// Half-float sums that only one rounding of the sum itself gives: a product
/// beside the middle of two half floats, and 2048 less the least denormal,
/// which a single float takes for the middle and for 2048; and 1 plus a
/// little over half its last place, cut to the half by a single float.
const HALF_ROUNDS: [u32; 21] = [
    0x7e00_02ff, // v_mov_b32_e32 v0, 0x68001001
    0x6800_1001,
    0x7e04_02ff, // v_mov_b32_e32 v2, 0x3c003bfe
    0x3c00_3bfe,
    0x7e06_02ff, // v_mov_b32_e32 v3, 0x80013c01
    0x8001_3c01,
    0xcc0e_4001, // v_pk_fma_f16 v1, v0, v2, v3
    0x1c0e_0500,
    0xcc0f_5804, // v_pk_add_f16 v4, v0, v3 op_sel:[1,1]
    0x1802_0700,
    0xd74b_0006, // v_fma_f16 v6, v0, v2, v3
    0x040e_0500,
    0x660a_06f9, // v_sub_f16_sdwa v5, v0, v3 dst_sel:WORD_0
    0x0505_1400, // dst_unused:UNUSED_PRESERVE src0_sel:WORD_1 src1_sel:WORD_1
    0x7e00_02ff, // v_mov_b32_e32 v0, 0x2784
    0x0000_2784,
    0x7e04_02ff, // v_mov_b32_e32 v2, 0x2442
    0x0000_2442,
    0xd74b_0007, // v_fma_f16 v7, v0, v2, 1.0
    0x03ca_0500,
    ENDPGM,
];

/// Sums of doubles of the wave's own values, their exponents first put within
/// 64 of each other: of any bits, of a term of few bits, whose ties a carry
/// makes, and of one of half the last place of the other, each way; then
/// conversions of what a single float holds, of ties and of a sum.
const DOUBLE_SUMS: [u32; 37] = [
    0x3602_02ff, // v_and_b32_e32 v1, 0x83ffffff, v1
    0x83ff_ffff,
    0x3802_02ff, // v_or_b32_e32 v1, 0x3c000000, v1
    0x3c00_0000,
    0x3606_06ff, // v_and_b32_e32 v3, 0x83ffffff, v3
    0x83ff_ffff,
    0x3806_06ff, // v_or_b32_e32 v3, 0x3c000000, v3
    0x3c00_0000,
    0xd564_0004, // v_add_f64 v[4:5], v[0:1], v[2:3]
    0x0002_0500,
    0xd564_0006, // v_add_f64 v[6:7], v[0:1], -v[2:3]
    0x4002_0500,
    0x3606_06ff, // v_and_b32_e32 v3, 0xfffc0000, v3
    0xfffc_0000,
    0x7e04_0280, // v_mov_b32_e32 v2, 0
    0xd564_0008, // v_add_f64 v[8:9], v[0:1], v[2:3]
    0x0002_0500,
    0x3606_02ff, // v_and_b32_e32 v3, 0xfff00000, v1
    0xfff0_0000,
    0x4a06_06ff, // v_add_nc_u32_e32 v3, 0xfcb00000, v3
    0xfcb0_0000,
    0xd564_000a, // v_add_f64 v[10:11], v[0:1], v[2:3]
    0x0002_0500,
    0xd564_000c, // v_add_f64 v[12:13], v[0:1], -v[2:3]
    0x4002_0500,
    0xd564_010e, // v_add_f64 v[14:15], |v[2:3]|, v[0:1]
    0x0002_0102,
    0x3600_00ff, // v_and_b32_e32 v0, 0xe0000000, v0
    0xe000_0000,
    0x7e20_1f00, // v_cvt_f32_f64_e32 v16, v[0:1]
    0x3800_00ff, // v_or_b32_e32 v0, 0x10000000, v0
    0x1000_0000,
    0x7e22_1f00, // v_cvt_f32_f64_e32 v17, v[0:1]
    0x7e24_1f06, // v_cvt_f32_f64_e32 v18, v[6:7]
    0x7e26_cb12, // v_swap_b32 v19, v18
    0x7e26_cb13, // v_swap_b32 v19, v19
    ENDPGM,
];

/// 1, infinity, the largest and the smallest normal double, 2 to the -1000
/// and a sign, as bits.
const ONE: u64 = 1023 << 52;
const INFINITE: u64 = 2047 << 52;
const LARGEST: u64 = INFINITE - 1;
const SMALLEST: u64 = 1 << 52;
const TINY: u64 = 23 << 52;
const MINUS: u64 = 1 << 63;

/// Pairs of doubles at the edges of a sum, which no world's values reach,
/// two to a program: the time FXC takes grows with the square of the sums in
/// one, and all in one took a test of CI past its limit.
const EDGE_PAIRS: [[[u64; 2]; 2]; 7] = [
    [[ONE + 1, ONE | MINUS], [ONE, ONE | MINUS]],
    [[ONE, TINY | MINUS], [TINY, ONE | MINUS]],
    [[ONE, TINY], [MINUS, MINUS]],
    [[MINUS, 0], [MINUS, ONE + 1]],
    // 2 to the 970 is half the largest's last place.
    [[LARGEST, LARGEST], [LARGEST | MINUS, (1993 << 52) | MINUS]],
    [[LARGEST, 1992 << 52], [ONE, INFINITE | MINUS]],
    [[INFINITE, INFINITE], [(2 << 52) + 1, SMALLEST | MINUS]],
];

/// The sum of each of `pairs`, in v[4:5] and on.
const fn sums<const PAIRS: usize, const WORDS: usize>(pairs: &[[u64; 2]; PAIRS]) -> [u32; WORDS] {
    let mut words = [ENDPGM; WORDS];
    let mut pair = 0;
    while pair < PAIRS {
        let [a, b] = pairs[pair];
        let dwords = [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32];
        let mut reg = 0;
        while reg < dwords.len() {
            // v_mov_b32_e32 v0, 0x0 and on.
            words[10 * pair + 2 * reg] = 0x7e00_02ff | (reg as u32) << 17;
            words[10 * pair + 2 * reg + 1] = dwords[reg];
            reg += 1;
        }
        // v_add_f64 v[4:5], v[0:1], v[2:3] and on.
        words[10 * pair + 8] = 0xd564_0004 + 2 * pair as u32;
        words[10 * pair + 9] = 0x0002_0500;
        pair += 1;
    }
    words
}

/// Doubles at the edges of a single float that it holds: a zero, an infinity,
/// the largest, and the smallest past the smallest normal.
const EDGE_SINGLES: [u64; 4] = [
    MINUS,
    INFINITE | MINUS,
    0x47ef_ffff_e000_0000,
    0x3810_0000_2000_0000,
];

/// Such that it does not hold: 1/3, just past half a last place and just past
/// a number, half the last place past the largest, 2 to the 128, the largest
/// double, and what rounds up to the smallest that runs.
const EDGE_ROUNDED: [u64; 7] = [
    0x3fd5_5555_5555_5555,
    0x3ff0_0000_1000_0001,
    ONE + 1,
    0x47ef_ffff_f000_0000,
    0x47f0_0000_0000_0000,
    LARGEST | MINUS,
    0x3810_0000_1fff_ffff,
];

/// The single float of each of `doubles`, in v4 and on.
const fn singles<const DOUBLES: usize, const WORDS: usize>(
    doubles: &[u64; DOUBLES],
) -> [u32; WORDS] {
    let mut words = [ENDPGM; WORDS];
    let mut at = 0;
    while at < DOUBLES {
        words[5 * at] = 0x7e00_02ff; // v_mov_b32_e32 v0, 0x0
        words[5 * at + 1] = doubles[at] as u32;
        words[5 * at + 2] = 0x7e02_02ff; // v_mov_b32_e32 v1, 0x0
        words[5 * at + 3] = (doubles[at] >> 32) as u32;
        // v_cvt_f32_f64_e32 v4, v[0:1] and on.
        words[5 * at + 4] = 0x7e08_1f00 + ((at as u32) << 17);
        at += 1;
    }
    words
}

/// `program` with its half-float and double results rounded toward zero.
const fn toward_zero<const N: usize, const WITH_MODE: usize>(
    program: &[u32; N],
) -> [u32; WITH_MODE] {
    let mut words = [0; WITH_MODE];
    words[0] = 0xba80_0881; // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3
    words[1] = 0x0000_0003;
    let mut at = 0;
    while at < N {
        words[at + 2] = program[at];
        at += 1;
    }
    words
}

/// Moves through an index each world makes for itself: from the register
/// one names, into the one it names, of a scalar, and into its own source.
const INDEXED: &[u32] = &[
    0x7e0a_0500, // v_readfirstlane_b32 s5, v0
    0x877c_8305, // s_and_b32 m0, s5, 3
    0x7e0a_8701, // v_movrels_b32 v5, v1
    0x7e0a_8501, // v_movreld_b32 v5, v1
    0x7e0c_8405, // v_movreld_b32 v6, s5
    0x7e04_8702, // v_movrels_b32 v2, v2
    ENDPGM,
];

/// `s_getpc_b64 s[0:1]`: the address of the dword after it.
const READ_OWN: u32 = 0xbe80_1f00;
/// The first dword of `s_load_dword s6, s[0:1]`, its offset in the second.
const LOAD_OWN: u32 = 0xf400_0180;
/// Reads the four dwords after its end by its own address, each way a
/// program may: a scalar load, one from the address in each lane, and one of
/// a buffer and of its elements (see [`FLOWS`]).
pub const OWN_DATA: &[u32] = &[
    READ_OWN,
    0x8000_ff00, // s_add_u32 s0, s0, 0x54
    0x0000_0054,
    0x8201_8001, // s_addc_u32 s1, s1, 0
    0xf404_0100, // s_load_dwordx2 s[4:5], s[0:1], 0x0
    0xfa00_0000,
    LOAD_OWN, // s_load_dword s6, s[0:1], 0xc
    0xfa00_000c,
    0x3604_0084, // v_and_b32 v2, 4, v0
    0xdc30_8000, // global_load_dword v3, v2, s[0:1]
    0x0300_0002,
    0x3600_0081, // v_and_b32 v0, 1, v0
    0x8801_ff01, // s_or_b32 s1, s1, 0x40000, a stride of 4
    0x0004_0000,
    0xbe82_0382, // s_mov_b32 s2, 2, its records
    0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
    0x1101_4fac,
    0xe000_2000, // buffer_load_format_x v4, v0, s[0:3], 0 idxen
    0x8000_0400,
    0xe030_2000, // buffer_load_dword v1, v0, s[0:3], 0 idxen
    0x8000_0100,
    ENDPGM,
    0x1111_1111,
    0x2222_2222,
    0x3333_3333,
    0x4444_4444,
];

/// Reads its own data by a scalar load and in each lane, then stores the sum
/// of the two in the worlds' memory, each lane in a dword of its own: a
/// program of the compute form ([`writing_programs`]).
pub const OWN_DATA_STORED: &[u32] = &[
    READ_OWN,
    LOAD_OWN, // s_load_dword s6, s[0:1], 0x54
    0xfa00_0054,
    0xd765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0x0001_00c1,
    0xd766_0001, // v_mbcnt_hi_u32_b32 v1, -1, v1
    0x0002_02c1,
    0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    0x3604_0284, // v_and_b32 v2, 4, v1
    0xdc30_8054, // global_load_dword v3, v2, s[0:1] offset:0x54
    0x0300_0002,
    0x4a06_0606, // v_add_nc_u32 v3, s6, v3
    0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
    0xffff_ff00,
    0xbe81_03ff, // s_mov_b32 s1, 0x10001
    0x0001_0001,
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
    0x1101_4fac,
    0xe070_1000, // buffer_store_dword v3, v1, s[0:3], 0 offen
    0x8000_0301,
    ENDPGM,
    0x1111_1111,
    0x2222_2222,
];

/// Builds a descriptor of the worlds' memory and reads three dwords
/// through it (see [`FLOWS`]).
pub const READ_MEMORY: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0xf420_0100,
    0xfa00_0100,
    0xf420_0140,
    0xfa00_03fc,
    0xf420_0000,
    0xfa00_0000,
    ENDPGM,
];

/// Builds the worlds' raw descriptor in s[0:3], then reads with a plain
/// lane load (neither `offen` nor `idxen`): buffer_load_dwordx4 v[4:7],
/// off, s[0:3], 0 offset:16, every active lane dwords 4 to 7 (see
/// [`FLOWS`]).
pub const PLAIN_LOAD: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0xe038_0010,
    0x8000_0400,
    ENDPGM,
];

/// Writes and lane loads through a descriptor of no records whose base
/// lies outside the memory (s[0:3] = [0x124, 0, 0, 0]: num_records 0,
/// OOB_SELECT 0), as a table slot holding a link gives
/// (docs/shader-draw-form.md §12.4 step 40): every store is dropped,
/// every dword reads 0 and no address is formed. Index and offset
/// v_and_b32 v1, 0x3f, v0 and v2 the same; then buffer_store_dwordx2
/// v[4:5], v[1:2] idxen offen offset:4, buffer_store_dword v4, v1
/// offen, buffer_atomic_add v6, v1 idxen, buffer_store_dwordx4 v[4:7],
/// off offset:16, then the lane loads of the all-zero descriptor's flow
/// (see [`FLOWS`]).
pub const NO_RECORDS: &[u32] = &[
    0xbe80_03ff,
    0x0000_0124,
    0xbe81_0380,
    0xbe82_0380,
    0xbe83_0380,
    0x3602_00ff,
    0x0000_003f,
    0x3604_00ff,
    0x0000_003f,
    0xe074_3004,
    0x8000_0401,
    0xe070_1000,
    0x8000_0401,
    0xe0c8_2000,
    0x8000_0601,
    0xe078_0010,
    0x8000_0400,
    0xe038_2000,
    0x8000_0401,
    0xe034_3004,
    0x8000_0801,
    0xe038_1000,
    0x8000_0a01,
    ENDPGM,
];

/// Stores, an atomic and loads of each kind through the buffer descriptor of
/// a view of no resource (docs/shader-draw-form.md §12.4 step 122;
/// `list::view`'s `NullView::Buffer`): no write lands, every channel reads 0,
/// and so do the scalar load's dwords (see [`FLOWS`]).
pub const NULL_BUFFER: &[u32] = &[
    0xbe80_0380, // s_mov_b32 s0, 0
    0xbe81_0380, // s_mov_b32 s1, 0
    0xbe82_0380, // s_mov_b32 s2, 0
    0xbe83_03ff, // s_mov_b32 s3, 0x11014004
    0x1101_4004,
    0x3602_00bf, // v_and_b32 v1, 63, v0
    0xe010_2000, // buffer_store_format_x v4, v1, s[0:3], 0 idxen
    0x8000_0401,
    0xe070_1000, // buffer_store_dword v4, v1, s[0:3], 0 offen
    0x8000_0401,
    0xe0c8_2000, // buffer_atomic_add v6, v1, s[0:3], 0 idxen
    0x8000_0601,
    0xe00c_2000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 idxen
    0x8000_0401,
    0xe038_1000, // buffer_load_dwordx4 v[8:11], v1, s[0:3], 0 offen
    0x8000_0801,
    0xe8a1_2000, // tbuffer_load_format_xy v[12:13], v1, s[0:3], 0 format:[BUF_FMT_32_UINT] idxen
    0x8000_0c01,
    0xf428_0200, // s_buffer_load_dwordx4 s[8:11], s[0:3], 0x0
    0xfa00_0000,
    ENDPGM,
];

/// A bounded descriptor of 12 bytes whose base is 0x200 bytes below the
/// worlds' memory, then s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8: the
/// first dword is in bound and outside the memory, a later one is past the
/// bound, and the first dword's reason is the stop (see [`FLOWS`]).
pub const SCALAR_BELOW_THEN_PAST: &[u32] = &[
    0xbe80_03ff,
    0xffff_fd00,
    0xbe81_0381,
    0xbe82_038c,
    0xbe83_03ff,
    0x3101_4fac,
    0xf428_0200,
    0xfa00_0008,
    ENDPGM,
];

/// A bounded descriptor of 0 bytes at the worlds' memory's base plus one,
/// then the load of [`SCALAR_BELOW_THEN_PAST`]: every dword is past the
/// bound, so each reads 0 and no address is formed, unaligned as it would
/// be (§12.4 step 32, see [`FLOWS`]).
pub const SCALAR_UNALIGNED_PAST: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff01,
    0xbe81_0381,
    0xbe82_0380,
    0xbe83_03ff,
    0x3101_4fac,
    0xf428_0200,
    0xfa00_0008,
    ENDPGM,
];

/// The worlds' memory as a bounded descriptor of 16 bytes, then
/// s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8: two dwords inside the
/// bound, two past it, which read 0 (§12.4 step 32, see [`FLOWS`]).
pub const SCALAR_PARTLY_PAST: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_0381,
    0xbe82_0390,
    0xbe83_03ff,
    0x3101_4fac,
    0xf428_0200,
    0xfa00_0008,
    ENDPGM,
];

/// The worlds' memory as a bounded descriptor of 24 bytes, s12 =
/// 0xffffffe0, then s_buffer_load_dwordx2 s[4:5], s[0:3], s12
/// offset:0x10: both dwords far past the bound, below 4 GiB, read 0
/// (§12.4 step 32, see [`FLOWS`]).
pub const SCALAR_SGPR_PAST: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_0381,
    0xbe82_0398,
    0xbe83_03ff,
    0x3101_4fac,
    0xbe8c_03ff,
    0xffff_ffe0,
    0xf424_0100,
    0x1800_0010,
    ENDPGM,
];

/// As [`SCALAR_SGPR_PAST`] with s12 = 0xffffffec: the first dword is past
/// the bound and would read 0, but the second's offset sum reaches 4 GiB,
/// which stays refused, so the load stops at that dword's reason (see
/// [`FLOWS`]).
pub const SCALAR_PAST_4_GIB: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_0381,
    0xbe82_0398,
    0xbe83_03ff,
    0x3101_4fac,
    0xbe8c_03ff,
    0xffff_ffec,
    0xf424_0100,
    0x1800_0010,
    ENDPGM,
];

/// The worlds' memory as a bounded descriptor of 16 bytes, then
/// s_buffer_load_dword s4, s[0:3], 0x100: one dword past the bound, which
/// reads 0 through the load's operand (§12.4 step 32, see [`FLOWS`]).
pub const SCALAR_ONE_PAST: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_0381,
    0xbe82_0390,
    0xbe83_03ff,
    0x3101_4fac,
    0xf420_0100,
    0xfa00_0100,
    ENDPGM,
];

/// The worlds' memory as a bounded descriptor of 23 bytes, then
/// s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8: the last dword straddles
/// the bound, which stays refused (see [`FLOWS`]).
pub const SCALAR_STRADDLE: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_0381,
    0xbe82_0397,
    0xbe83_03ff,
    0x3101_4fac,
    0xf428_0200,
    0xfa00_0008,
    ENDPGM,
];

/// Puts the worlds' memory's address in s[2:3] as a pointer, reads 16
/// dwords from 0xf8 (across the low dword's carry) into s[4:19], then the
/// last two over the pointer itself (see [`FLOWS`]).
pub const READ_POINTER: &[u32] = &[
    0xbe82_03ff,
    0xffff_ff00,
    0xbe83_0381,
    0xf410_0101,
    0xfa00_00f8,
    0xf404_0081,
    0xfa00_03f8,
    ENDPGM,
];

/// A vertex shader's shape: builds the descriptor of [`READ_MEMORY`],
/// takes each lane's byte offset from v0 (`v_and_b32 v1, 0x3f0, v0`, so
/// every lane reads inside the memory), loads four dwords into v[4:7] and
/// three over the offset into v[1:3], sets v0 to 1.0, waits, and exports
/// the position and one parameter.
pub const VERTEX_SHAPE: &[u32] = &[
    0xbe80_03ff,
    0xffff_ff00,
    0xbe81_03ff,
    0x0001_0001,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x3602_00ff,
    0x0000_03f0,
    0xe038_1000,
    0x8000_0401,
    0xe03c_1000,
    0x8000_0101,
    0x7e00_02f2,
    0xbf8c_3f70,
    0xf800_08cf,
    0x0003_0201,
    0xf800_020f,
    0x0706_0504,
    ENDPGM,
];

/// [`VERTEX_SHAPE`] with its descriptor's base taken from the launch
/// SGPRs, as a console vertex shader takes a root view's address
/// (docs/shader-draw-form.md §4, "Launch map"): `s_mov_b32 s0, s8` and
/// `s_or_b32 s1, s9, 0x10000` (stride 1) in place of its two literal
/// moves. Each vertex reads its own four dwords, `v_lshlrev_b32 v1, 4,
/// v0` in place of the mask, so a draw of vertices 0, 1 and 2 with no
/// index buffer is a triangle. Synthetic encodings.
pub const VERTEX_FROM_SGPRS: &[u32] = &[
    0xbe80_0308,
    0x8801_ff09,
    0x0001_0000,
    0xbe82_03c1,
    0xbe83_03ff,
    0x1101_4fac,
    0x3402_0084,
    0xe038_1000,
    0x8000_0401,
    0xe03c_1000,
    0x8000_0101,
    0x7e00_02f2,
    0xbf8c_3f70,
    0xf800_08cf,
    0x0003_0201,
    0xf800_020f,
    0x0706_0504,
    ENDPGM,
];

/// A pixel shader's shape, after it has copied its primitive mask to M0
/// (the worlds give M0 already): two attribute channels packed into half
/// floats and exported as a colour. exp mrt0 v0, v0, off, off done compr
/// vm.
pub const PIXEL_SHAPE: &[u32] = &[
    0xc80a_0002,
    0xc80e_0102,
    0x5e00_0702,
    0xf800_1c03,
    0x0000_0000,
    ENDPGM,
];

/// Programs the interpreter's tests have no line for: what a wave does
/// next over several instructions, and forms of operands and modifiers
/// that complete on some world where the interpreter's own line is always
/// refused or changes nothing.
pub const FLOWS: &[&[u32]] = &[
    // No instruction at all.
    &[],
    // s_nop 0, then off the end.
    &[0xbf80_0000],
    // s0 = 5; do { s1 += 2; s0 -= 1 } while (s0 != 0).
    &[
        0xbe80_0385,
        0x8001_8201,
        0x8080_8100,
        0xbf07_8000,
        0xbf85_fffc,
        ENDPGM,
    ],
    // if (20 < v0) v1 = 1 else v1 = 2, by saveexec; then v2 = v1 + 10.
    &[
        0x7d82_0094,
        0xbe80_246a,
        0x7e02_0281,
        0xbe82_2700,
        0x7e02_0282,
        0xbefe_0400,
        0x4a04_028a,
        ENDPGM,
    ],
    // v_cmpx narrows EXEC; s_cbranch_execz skips the body.
    &[0x7da8_00a0, 0xbf88_0001, 0x7e02_0287, ENDPGM],
    // s_cbranch_vccz and s_cbranch_vccnz each skip a move; then src_vccz
    // and src_execz are read.
    &[
        0xbf86_0001,
        0xbe82_0381,
        0xbf87_0001,
        0xbe80_03c1,
        0xbe80_03fb,
        0xbe81_03fc,
        ENDPGM,
    ],
    // A branch into the second dword of a two-dword instruction: the
    // program goes on from whatever that dword decodes to.
    &[0xbf82_0001, 0xd765_0000, 0x0001_00c1, ENDPGM],
    // do { s1 += 2 } forever: the step limit stops it after a counted
    // number of additions.
    &[0x8001_8201, 0xbf82_fffe],
    // Each half of VCC and EXEC, and M0, written and read by itself:
    // vcc_hi = s3; exec_hi = s4; s5 = vcc_hi; s6 = exec_hi; vcc_lo = s7;
    // exec_lo = s8; m0 = s9; s10 = m0.
    &[
        0xbeeb_0303,
        0xbeff_0304,
        0xbe85_036b,
        0xbe86_037f,
        0xbeea_0307,
        0xbefe_0308,
        0xbefc_0309,
        0xbe8a_037c,
        ENDPGM,
    ],
    // ds_permute_b32, v_cmpx to leave fewer lanes, and the permute again:
    // a lane sent to only the first time gets 0 the second.
    &[
        0xdac8_0000,
        0x0100_0002,
        0x7da8_00a0,
        0xdac8_0000,
        0x0100_0002,
        ENDPGM,
    ],
    // s_cbranch_execnz, s_cbranch_scc0 and s_cbranch_scc1 each skip a
    // move.
    &[
        0xbf89_0001,
        0xbe82_0381,
        0xbf84_0001,
        0xbe83_0381,
        0xbf85_0001,
        0xbe84_0381,
        ENDPGM,
    ],
    // v_add_co_ci_u32_dpp v1, vcc, v0, v2, vcc with row_shr:1 and
    // bound_ctrl:1, then with quad_perm:[1,0,3,2]: every lane has a
    // source, so the carries and the sums are written.
    &[0x5002_04fa, 0xff09_1100, ENDPGM],
    &[0x5002_04fa, 0xff00_b100, ENDPGM],
    // v_mov_b32_dpp v1, v0 row_shr:1 fi:1 without bound_ctrl.
    &[0x7e02_02fa, 0xff05_1100, ENDPGM],
    // s4 = -1; s_bitset0_b32 s4, s2: a bit that is set to clear.
    &[0xbe84_03c1, 0xbe84_1b02, ENDPGM],
    // s0 = src_scc; s0 = null; s_add_u32 null, s1, s2.
    &[0xbe80_03fd, ENDPGM],
    &[0xbe80_037d, 0x807d_0201, ENDPGM],
    // v_writelane_b32 v1, s3, s10: a lane select of 64 or more.
    &[0xd761_0001, 0x0000_1403, ENDPGM],
    // v_permlanex16_b32 with op_sel [1,0] and [0,1]; v_permlane16_b32 with
    // [1,1].
    &[0xd778_0801, 0x0004_0100, ENDPGM],
    &[0xd778_1001, 0x0004_0100, ENDPGM],
    &[0xd777_1801, 0x0004_0100, ENDPGM],
    // v_permlanex16_b32 with [1,0] and [1,1], and op_sel bit 3 beside each.
    &[0xd778_4801, 0x0004_0100, ENDPGM],
    &[0xd778_5801, 0x0004_0100, ENDPGM],
    // Cross-lane moves onto their own source, v0: ds_swizzle_b32,
    // ds_bpermute_b32, ds_permute_b32, DPP8 and v_permlane16_b32.
    &[0xd8d4_401f, 0x0000_0000, ENDPGM],
    &[0xdacc_0000, 0x0000_0002, ENDPGM],
    &[0xdac8_0000, 0x0000_0002, ENDPGM],
    &[0x7e00_02ea, 0x0539_7700, ENDPGM],
    &[0xd777_0000, 0x0004_0100, ENDPGM],
    PIXEL_SHAPE,
    // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8) of 0xd0, which keeps
    // single floats nearest even, then v_add_f32_e32 v1, v0, v2, which
    // rounds; then of 0xf3, toward zero, which stops before the sum.
    &[0xba80_3801, 0x0000_00d0, 0x0602_0500, ENDPGM],
    &[0xba80_3801, 0x0000_00f3, 0x0602_0500, ENDPGM],
    // The same write of 0x00, which flushes denormals, then
    // v_cvt_pkrtz_f16_f32_e32 v1, v0, v2.
    &[0xba80_3801, 0x0000_0000, 0x5e02_0500, ENDPGM],
    // Half floats rounded by the mode a write sets: s_setreg_imm32_b32
    // hwreg(HW_REG_MODE, 2, 2) of 3, toward zero, v_cvt_f16_f32_e32 v1, v0,
    // then of 0, to nearest, and v_cvt_f16_f32_sdwa v1, v0
    // dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD.
    &[
        0xba80_0881,
        0x0000_0003,
        0x7e02_1500,
        0xba80_0881,
        0x0000_0000,
        0x7e02_14f9,
        0x0006_1500,
        ENDPGM,
    ],
    // An attribute of half floats: the same write of 3, then
    // v_interp_p1ll_f16 v2, v0, attr0.x and v_interp_p2_f16 v3, v1,
    // attr0.x, v2; then both with `high`, the second into v3's high word
    // by op_sel, to nearest.
    &[
        0xba80_0881,
        0x0000_0003,
        0xd742_0002,
        0x0002_0000,
        0xd75a_0003,
        0x040a_0200,
        0xba80_0881,
        0x0000_0000,
        0xd742_0002,
        0x0002_0100,
        0xd75a_4003,
        0x040a_0300,
        ENDPGM,
    ],
    // Half floats as results: v5 = 0x3f801800, between two half floats,
    // v6 = v0's low byte as a float; the same write of 3, v_fma_mixlo_f16
    // v1, v6, v5, 1.0, the write of 0, and v_fma_mixhi_f16 of the same. So
    // v1 holds one sum rounded both ways. Then its halves change places,
    // v_pack_b32_f16 v7, v1, v1 op_sel:[1,0,0], and v_fma_mix_f32 v8, v1,
    // v7, v1 op_sel:[1,0,0] op_sel_hi:[1,1,1] reads them.
    &[
        0x7e0a_02ff,
        0x3f80_1800,
        0x7e0c_2300,
        0xba80_0881,
        0x0000_0003,
        0xcc21_0001,
        0x03ca_0b06,
        0xba80_0881,
        0x0000_0000,
        0xcc22_0001,
        0x03ca_0b06,
        0xd711_0807,
        0x0002_0301,
        0xcc20_4808,
        0x1c06_0f01,
        ENDPGM,
    ],
    // A choice by a compare with a constant, s_cmpk_lt_i32 s0, 0xfffe
    // (below -2) and s_cselect_b32 s4, s1, s2; and a branch by one,
    // s_cmpk_lt_u32 s0, 0xfffe (below 65534) and s_cbranch_scc1 over
    // s_mov_b32 s5, 1.
    &[
        0xb380_fffe,
        0x8504_0201,
        0xb680_fffe,
        0xbf85_0001,
        0xbe85_0381,
        ENDPGM,
    ],
    // s_mov_b64 exec, -1, then a lane instruction: v_mov_b32 v1, 7, and
    // one the interpreter refuses whatever a wave holds (v_frexp_mant_f16 v0,
    // v1). A wave launched with one lane stops at either for the lanes
    // that were not launched.
    &[0xbefe_04c1, 0x7e02_0287, ENDPGM],
    &[0xbefe_04c1, 0x7e00_b301, ENDPGM],
    // A target exported twice, and a position after the done one: exp
    // param0 v4, v5, v6, v7 twice; exp pos0 v1, v2, v3, v0 done then exp
    // pos1 v0, v0, v0, v0 done.
    &[0xf800_020f, 0x0706_0504, 0xf800_020f, 0x0706_0504, ENDPGM],
    &[0xf800_08cf, 0x0003_0201, 0xf800_08df, 0x0000_0000, ENDPGM],
    // v_cmpx narrows EXEC, then exp pos0: the lanes left export.
    &[0x7da8_00a0, 0xf800_08cf, 0x0003_0201, ENDPGM],
    // A bounded descriptor as the host writes for a view (s0 =
    // 0xffffff00, s1 = 1: no stride, s2 = 24 bytes, s3 = 0x31014fac),
    // then s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8: inside it; then
    // the same with a bound of 23 bytes, one short.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_0381,
        0xbe82_0398,
        0xbe83_03ff,
        0x3101_4fac,
        0xf428_0200,
        0xfa00_0008,
        ENDPGM,
    ],
    SCALAR_STRADDLE,
    // A scalar load's two causes in one load: the first dword's wins,
    // the bound before the address. Dwords wholly past the bound read 0
    // (§12.4 step 32), but past 4 GiB of offset.
    SCALAR_BELOW_THEN_PAST,
    SCALAR_UNALIGNED_PAST,
    SCALAR_PARTLY_PAST,
    SCALAR_SGPR_PAST,
    SCALAR_PAST_4_GIB,
    SCALAR_ONE_PAST,
    // A descriptor as the title writes one (run 123): s0 = 0xffffff00,
    // s1 = 0x100001 (stride 16), s2 = 30 records, s3 = 0x2403c (another
    // format and channel selects, which a scalar load does not look at),
    // then s_buffer_load_dwordx4 s[8:11], s[0:3], 0x8.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_039e,
        0xbe83_03ff,
        0x0002_403c,
        0xf428_0200,
        0xfa00_0008,
        ENDPGM,
    ],
    // A 32-bit pointer, read in the memory's window: s2 = 0xffffff00,
    // s3 = 0, then s_load_dword s4, s[2:3], 0x0.
    &[
        0xbe82_03ff,
        0xffff_ff00,
        0xbe83_0380,
        0xf400_0101,
        0xfa00_0000,
        ENDPGM,
    ],
    // The same pointer with an offset register: s5 = 19, then
    // s_load_dword s4, s[2:3], s5 offset:0x8 (bytes 0x10 + 0x8: the
    // register's two low bits dropped).
    &[
        0xbe82_03ff,
        0xffff_ff00,
        0xbe83_0380,
        0xbe85_0393,
        0xf400_0101,
        0x0a00_0008,
        ENDPGM,
    ],
    // The worlds' buffer descriptor in s[0:3], s5 = 19, then
    // s_buffer_load_dword s4, s[0:3], s5.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0xbe85_0393,
        0xf420_0100,
        0x0a00_0000,
        ENDPGM,
    ],
    // A buffer descriptor for the worlds' memory in s[0:3] (s0 =
    // 0xffffff00, s1 = 0x10001, s2 = -1, s3 = 0x11014fac), then
    // s_buffer_load_dword s4 at 0x100 (past the low dword's carry), s5 at
    // 0x3fc (the last dword) and s0 at 0 (over the descriptor's own first
    // dword); then a load one past the end, one unaligned, and one through
    // the descriptor with s3 changed.
    READ_MEMORY,
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0xf420_0100,
        0xfa00_0400,
        ENDPGM,
    ],
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0xf420_0100,
        0xfa00_0001,
        ENDPGM,
    ],
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fad,
        0xf420_0100,
        0xfa00_0100,
        ENDPGM,
    ],
    // The pointer loads of the worlds' memory, then s_load_dwordx16 one
    // dword past its end, and s_load_dwordx2 through a pointer with bit 48
    // set (s_mov_b32 s3, 0x10001).
    READ_POINTER,
    &[
        0xbe82_03ff,
        0xffff_ff00,
        0xbe83_0381,
        0xf410_0101,
        0xfa00_03c4,
        ENDPGM,
    ],
    &[
        0xbe82_03ff,
        0xffff_ff00,
        0xbe83_03ff,
        0x0001_0001,
        0xf404_0101,
        0xfa00_0010,
        ENDPGM,
    ],
    // A lane load in a vertex shader's shape, then with each lane's offset
    // moved 16 bytes on (lanes at 0x3f0 read past the end), unaligned
    // (v_and_b32 v1, 0x3f2, v0), and through the descriptor with s3
    // changed (no raw shape, so read at record 0).
    VERTEX_SHAPE,
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_03f0,
        0xe038_1010,
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_03f2,
        0xe038_1000,
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fad,
        0x3602_00ff,
        0x0000_03f0,
        0xe038_1000,
        0x8000_0401,
        ENDPGM,
    ],
    // A plain lane load, then the same at offset:0x3fc, past the end.
    PLAIN_LOAD,
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0xe038_03fc,
        0x8000_0400,
        ENDPGM,
    ],
    // Indexed lane loads through a structured descriptor of the worlds'
    // memory: s1 = 0x100001 (stride 16), s2 = 48 records and s3 =
    // 0x1014fac (OOB_SELECT 0). Each lane's index is v_and_b32 v1, 0x3f,
    // v0 (records 48 to 63 out of range) and its offset v_and_b32 v2,
    // 0x1c, v0 (bytes past the stride out of range); then
    // buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 idxen and
    // buffer_load_dwordx2 v[8:9], v[1:2], s[0:3], 0 idxen offen offset:4.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_03b0,
        0xbe83_03ff,
        0x0101_4fac,
        0x3602_00ff,
        0x0000_003f,
        0x3604_00ff,
        0x0000_001c,
        0xe038_2000,
        0x8000_0401,
        0xe034_3004,
        0x8000_0801,
        ENDPGM,
    ],
    // Lane loads through an all-zero descriptor (s[0:3] = 0: base 0,
    // num_records 0, OOB_SELECT 0), as a table slot of zeros gives
    // (docs/shader-draw-form.md §12.4 step 38): every dword reads 0 and no
    // address is formed. Each lane's index and offset is v_and_b32 v1,
    // 0x3f, v0; then buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 idxen,
    // buffer_load_dwordx2 v[8:9], v[1:2], s[0:3], 0 idxen offen offset:4
    // and buffer_load_dwordx4 v[10:13], v1, s[0:3], 0 offen.
    &[
        0xbe80_0380,
        0xbe81_0380,
        0xbe82_0380,
        0xbe83_0380,
        0x3602_00ff,
        0x0000_003f,
        0x3604_00ff,
        0x0000_003f,
        0xe038_2000,
        0x8000_0401,
        0xe034_3004,
        0x8000_0801,
        0xe038_1000,
        0x8000_0a01,
        ENDPGM,
    ],
    NULL_BUFFER,
    NO_RECORDS,
    // The same through OOB_SELECT 1 (s3 = 0x11014fac) and 64 records, so
    // only the index is checked and the last records' dwords lie past the
    // memory.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_03c0,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_003f,
        0x3604_00ff,
        0x0000_001c,
        0xe038_2000,
        0x8000_0401,
        0xe034_3004,
        0x8000_0801,
        ENDPGM,
    ],
    // 64-bit results onto their own sources: s_and_b64 s[4:5], s[4:5],
    // s[6:7]; s_lshl_b64 s[6:7], s[6:7], s2; s_not_b64 s[8:9], s[8:9].
    &[0x8784_0604, 0x8f86_0206, 0xbe88_0808, ENDPGM],
    // A mesh group's request: s_mov_b32 m0, 0x3005; s_barrier;
    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ); then a second request, which
    // stops.
    &[
        0xbefc_03ff,
        0x0000_3005,
        0xbf8a_0000,
        0xbf90_0009,
        0xbf90_0009,
        ENDPGM,
    ],
    // A mesh shader's shape (`anaconda_wave::mesh`'s tests): thread t =
    // s3 bits 24..27 times 64 plus the lane; the wave numbered 0 asks for
    // the counts in s4 (s_mov_b32 m0, s4; s_sendmsg), then s_barrier,
    // then exp prim of t | t+1 << 10 | t+2 << 20, exp pos0 of t and exp
    // param0 of v5. A world whose s3 names another wave skips the request.
    &[
        0xd765_0000,
        0x0001_00c1,
        0xd766_0000,
        0x0002_00c1,
        0x9380_ff03,
        0x0004_0018,
        0x8f01_8600,
        0x4a00_0001,
        0xbf07_8000,
        0xbf85_0002,
        0xbefc_0304,
        0xbf90_0009,
        0xbf8a_0000,
        0x4a04_0081,
        0x3404_048a,
        0x4a06_0082,
        0x3406_0694,
        0x3802_0500,
        0x3802_0701,
        0xf800_0941,
        0x0000_0001,
        0xf800_08cf,
        0x0000_0000,
        0xf800_0201,
        0x0000_0005,
        ENDPGM,
    ],
    // Writes through a raw descriptor of the worlds' memory (that of
    // READ_MEMORY), which stop in every form but a compute program's
    // (compute replay plan C2): buffer_store_dwordx4 v[4:7] at
    // v_and_b32 v1, 0x3f0, v0; then at v_and_b32 v1, 60, v2, so lanes
    // meet at 16 dwords and their order decides, buffer_atomic_add v4
    // glc, buffer_atomic_smax v5 offset:64 glc, buffer_load_dword v7
    // offset:128 then buffer_atomic_cmpswap v[6:7] offset:128 glc (the
    // first lane at a dword swaps), buffer_atomic_xor v8 offset:192.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_03f0,
        0xe078_1000,
        0x8000_0401,
        0x3602_04bc,
        0xe0c8_5000,
        0x8000_0401,
        0xe0dc_5040,
        0x8000_0501,
        0xe030_1080,
        0x8000_0701,
        0xe0c4_5080,
        0x8000_0601,
        0xe0ec_10c0,
        0x8000_0801,
        ENDPGM,
    ],
    // The other atomics through it, each returning, at v_and_b32 v1,
    // 0x7c, v0: sub v2, umin v3 offset:128, umax v4 offset:256, smin v5
    // offset:384, and v6 offset:512, or v7 offset:640, swap v8
    // offset:768.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0001_0001,
        0xbe82_03c1,
        0xbe83_03ff,
        0x1101_4fac,
        0x3602_00ff,
        0x0000_007c,
        0xe0cc_5000,
        0x8000_0201,
        0xe0d8_5080,
        0x8000_0301,
        0xe0e0_5100,
        0x8000_0401,
        0xe0d4_5180,
        0x8000_0501,
        0xe0e4_5200,
        0x8000_0601,
        0xe0e8_5280,
        0x8000_0701,
        0xe0c0_5300,
        0x8000_0801,
        ENDPGM,
    ],
    // Indexed writes through the structured descriptor of the indexed
    // loads' flow (stride 16, 48 records, OOB_SELECT 0), index v_and_b32
    // v1, 63, v0 and offset v_and_b32 v2, 28, v0: out-of-range dwords
    // are dropped by buffer_store_dwordx2 v[4:5], v[1:2] idxen offen
    // offset:4 and buffer_atomic_add v6, v1 idxen, and refused by
    // buffer_atomic_add v7, v1 idxen glc; then buffer_store_dword v4, v1
    // idxen through stride 32, 64 records, OOB_SELECT 1, whose records
    // from 32 lie past the memory.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_03ff,
        0x0010_0001,
        0xbe82_03b0,
        0xbe83_03ff,
        0x0101_4fac,
        0x3602_00bf,
        0x3604_009c,
        0xe074_3004,
        0x8000_0401,
        0xe0c8_2000,
        0x8000_0601,
        0xe0c8_6000,
        0x8000_0701,
        0xbe81_03ff,
        0x0020_0001,
        0xbe82_03c0,
        0xbe83_03ff,
        0x1101_4fac,
        0xe070_2000,
        0x8000_0401,
        ENDPGM,
    ],
    // Raw writes through OOB_SELECT 3 (stride 0, 0x102 bytes): at
    // v_and_b32 v2, 0x3fc, v0, a dword at 0x100 straddles the bound and
    // is refused, those past it are dropped: buffer_store_dword v4 and
    // buffer_atomic_or v5, v[1:2] idxen offen.
    &[
        0xbe80_03ff,
        0xffff_ff00,
        0xbe81_0381,
        0xbe82_03ff,
        0x0000_0102,
        0xbe83_03ff,
        0x3101_4fac,
        0x3604_00ff,
        0x0000_03fc,
        0xe070_3000,
        0x8000_0401,
        0xe0e8_3000,
        0x8000_0501,
        ENDPGM,
    ],
    // The plain form and an SGPR offset (compute replay plan S), through
    // the raw descriptor of the worlds' memory, s4 the world's & 0x1f0:
    // every lane writes the same four dwords, then adds to one, returning;
    // then at v_and_b32 v1, 60, v0 a store and a returning umax with
    // offen, and a store with idxen (index-only range check).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x8704_ff04, // s_and_b32 s4, s4, 0x1f0
        0x0000_01f0,
        0xe078_0010, // buffer_store_dwordx4 v[4:7], off, s[0:3], s4 offset:16
        0x0400_0400,
        0xe0c8_4000, // buffer_atomic_add v5, off, s[0:3], s4 glc
        0x0400_0500,
        0x3602_00bc, // v_and_b32 v1, 60, v0
        0xe070_1000, // buffer_store_dword v6, v1, s[0:3], s4 offen
        0x0400_0601,
        0xe0e0_5040, // buffer_atomic_umax v7, v1, s[0:3], s4 offen offset:64 glc
        0x0400_0701,
        0xe070_2000, // buffer_store_dword v8, v1, s[0:3], s4 idxen
        0x0400_0801,
        ENDPGM,
    ],
    // An SGPR offset the range check would decide: OOB_SELECT 3 with a
    // bound of 0x102 bytes, offset:248. With s4 = 4 the dword at 252 is in
    // range counted or not, and written; with s4 = 8 it is past the bound
    // only if counted (SOFFSET_RANGE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_03ff, // s_mov_b32 s2, 0x102
        0x0000_0102,
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0xbe84_0384, // s_mov_b32 s4, 4
        0xe070_00f8, // buffer_store_dword v4, off, s[0:3], s4 offset:248
        0x0400_0400,
        0xbe84_0388, // s_mov_b32 s4, 8
        0xe070_00f8, // buffer_store_dword v4, off, s[0:3], s4 offset:248
        0x0400_0400,
        ENDPGM,
    ],
    // The last dword in a bound of 16 bytes, which a lane loads, and the one
    // past it, which a raw descriptor does not give; a record's out-of-range
    // dword would read 0.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_0390, // s_mov_b32 s2, 16
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0xe030_000c, // buffer_load_dword v2, off, s[0:3], 0 offset:12
        0x8000_0200,
        0xe030_0010, // buffer_load_dword v3, off, s[0:3], 0 offset:16
        0x8000_0300,
        ENDPGM,
    ],
    // The same of a store, which a record would drop past the bound.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_0390, // s_mov_b32 s2, 16
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0xe070_000c, // buffer_store_dword v4, off, s[0:3], 0 offset:12
        0x8000_0400,
        0xe070_0010, // buffer_store_dword v5, off, s[0:3], 0 offset:16
        0x8000_0500,
        ENDPGM,
    ],
    // Byte offsets through a host view's structured record (stride 16,
    // OOB_SELECT 1, compute replay plan D): without idxen the index is 0,
    // so with one record every load reads at its offset, past the stride
    // too, and with none every load reads 0.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_0381, // s_mov_b32 s2, 1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe030_1000, // buffer_load_dword v2, v1, s[0:3], 0 offen
        0x8000_0201,
        0xe000_1000, // buffer_load_format_x v3, v1, s[0:3], 0 offen
        0x8000_0301,
        0xbe82_0380, // s_mov_b32 s2, 0
        0xe030_1000, // buffer_load_dword v4, v1, s[0:3], 0 offen
        0x8000_0401,
        0xe000_1000, // buffer_load_format_x v5, v1, s[0:3], 0 offen
        0x8000_0501,
        ENDPGM,
    ],
    // The writes through it: with one record they land at their offsets,
    // the plain atomic at s4's.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_0381, // s_mov_b32 s2, 1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0x8704_ff04, // s_and_b32 s4, s4, 0x1f0
        0x0000_01f0,
        0xe0c8_4000, // buffer_atomic_add v5, off, s[0:3], s4 glc
        0x0400_0500,
        0xe070_1000, // buffer_store_dword v6, v1, s[0:3], 0 offen
        0x8000_0601,
        0xe010_1000, // buffer_store_format_x v9, v1, s[0:3], 0 offen
        0x8000_0901,
        ENDPGM,
    ],
    // With none they are dropped: a program of its own, as FXC took minutes
    // over both in one.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_0380, // s_mov_b32 s2, 0
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0x8704_ff04, // s_and_b32 s4, s4, 0x1f0
        0x0000_01f0,
        0xe0c8_0000, // buffer_atomic_add v8, off, s[0:3], s4
        0x0400_0800,
        0xe070_1000, // buffer_store_dword v6, v1, s[0:3], 0 offen
        0x8000_0601,
        0xe010_1000, // buffer_store_format_x v9, v1, s[0:3], 0 offen
        0x8000_0901,
        ENDPGM,
    ],
    // Typed stores through a structured descriptor (stride 16, 48
    // records, OOB_SELECT 0, 32_32_32_32_UINT) at index v_and_b32 v1, 63,
    // v0, records from 48 dropped whole; then the instruction's 32_UINT,
    // one dword a record, from v8.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_03b0, // s_mov_b32 s2, 48
        0xbe83_03ff, // s_mov_b32 s3, 0x104bfac
        0x0104_bfac,
        0x3602_00bf, // v_and_b32 v1, 63, v0
        0xe01c_2000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 idxen
        0x8000_0401,
        0xe8a7_2000, // tbuffer_store_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_32_UINT] idxen
        0x8000_0801,
        ENDPGM,
    ],
    // Byte channels merged into their dwords: 8_8_8_8_UINT of v4-v7 cut
    // to bytes at v_and_b32 v1, 0x3fc, v0; the instruction's 8_UINT of
    // v4 at v_and_b32 v2, 0x3ff, v0, where lanes meet at a byte or share
    // a dword; then of v8 as it is, which 8 bits hold in few worlds
    // (STORE_VALUE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103cfac
        0x1103_cfac,
        0x3608_08ff, // v_and_b32 v4, 0xff, v4
        0x0000_00ff,
        0x360a_0aff, // v_and_b32 v5, 0xff, v5
        0x0000_00ff,
        0x360c_0cff, // v_and_b32 v6, 0xff, v6
        0x0000_00ff,
        0x360e_0eff, // v_and_b32 v7, 0xff, v7
        0x0000_00ff,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        0x3604_00ff, // v_and_b32 v2, 0x3ff, v0
        0x0000_03ff,
        0xe82c_1000, // tbuffer_store_format_x v4, v2, s[0:3], 0 format:[BUF_FMT_8_UINT] offen
        0x8000_0402,
        0xe82c_1000, // tbuffer_store_format_x v8, v2, s[0:3], 0 format:[BUF_FMT_8_UINT] offen
        0x8000_0802,
        ENDPGM,
    ],
    // Half floats in the plain form: 16_16_FLOAT of v4 and v5 cut to 11
    // bits and made floats (each a half exactly), at s4 the world's &
    // 0x1fc plus 2, so x ends one dword and y starts the next.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1101dfac
        0x1101_dfac,
        0x3608_08ff, // v_and_b32 v4, 0x7ff, v4
        0x0000_07ff,
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x360a_0aff, // v_and_b32 v5, 0x7ff, v5
        0x0000_07ff,
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x8704_ff04, // s_and_b32 s4, s4, 0x1fc
        0x0000_01fc,
        0xe014_0002, // buffer_store_format_xy v[4:5], off, s[0:3], s4 offset:2
        0x0400_0400,
        ENDPGM,
    ],
    // Normalized bytes: the instruction's 8_8_UNORM of 0.0 or 1.0 at
    // v_and_b32 v1, 0x3fe, v0, whatever the descriptor's format.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3608_0881, // v_and_b32 v4, 1, v4
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x360a_0081, // v_and_b32 v5, 1, v0
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x3602_00ff, // v_and_b32 v1, 0x3fe, v0
        0x0000_03fe,
        0xe875_1000, // tbuffer_store_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_8_8_UNORM] offen
        0x8000_0401,
        ENDPGM,
    ],
    // d16 loads, two results a VGPR, odd counts keeping the last high half:
    // the descriptor's 8_8_8_8_UNORM, then the instruction's formats, a
    // single float cut toward zero among them.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11038fac
        0x1103_8fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe20c_1000, // buffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 offen
        0x8000_0401,
        0xe8b0_1000, // tbuffer_load_format_d16_x v6, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen
        0x8020_0601,
        0xe8c1_1000, // tbuffer_load_format_d16_xy v7, v1, s[0:3], 0 format:[BUF_FMT_16_16_SNORM] offen
        0x8020_0701,
        ENDPGM,
    ],
    // Integers that fit 16 bits, then two single floats.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11038fac
        0x1103_8fac,
        0x3604_00ff, // v_and_b32 v2, 0x3f8, v0
        0x0000_03f8,
        0xe9e2_1000, // tbuffer_load_format_d16_xyz v[8:9], v2, s[0:3], 0 format:[BUF_FMT_8_8_8_8_UINT] offen
        0x8020_0802,
        0xea33_1000, // tbuffer_load_format_d16_xyzw v[10:11], v2, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SINT] offen
        0x8020_0a02,
        0xea01_1000, // tbuffer_load_format_d16_xy v12, v2, s[0:3], 0 format:[BUF_FMT_32_32_FLOAT] offen
        0x8020_0c02,
        ENDPGM,
    ],
    // 16-bit quotients, then integers clamped to 16 bits.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11038fac
        0x1103_8fac,
        0x3604_00ff, // v_and_b32 v2, 0x3f8, v0
        0x0000_03f8,
        0xea0a_1000, // tbuffer_load_format_d16_xyz v[13:14], v2, s[0:3], 0 format:[BUF_FMT_16_16_16_16_UNORM] offen
        0x8020_0d02,
        0xe9f1_1000, // tbuffer_load_format_d16_xy v15, v2, s[0:3], 0 format:[BUF_FMT_32_32_UINT] offen
        0x8020_0f02,
        0xe9f9_1000, // tbuffer_load_format_d16_xy v16, v2, s[0:3], 0 format:[BUF_FMT_32_32_SINT] offen
        0x8020_1002,
        ENDPGM,
    ],
    // The four 16-bit quotients a d16 load rounds right only from a unit
    // below (Typed::narrowed), stored, then loaded as 16_16_UNORM and _SNORM.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11038fac
        0x1103_8fac,
        0x7e08_02ff, // v_mov_b32 v4, 0xffefffaf
        0xffef_ffaf,
        0x7e0a_02ff, // v_mov_b32 v5, 0x80097ff7
        0x8009_7ff7,
        0xe9f5_0000, // tbuffer_store_format_xy v[4:5], off, s[0:3], 0 format:[BUF_FMT_32_32_UINT]
        0x8000_0400,
        0xe8b9_0000, // tbuffer_load_format_d16_xy v6, off, s[0:3], 0 format:[BUF_FMT_16_16_UNORM]
        0x8020_0600,
        0xe8c1_0004, // tbuffer_load_format_d16_xy v7, off, s[0:3], 0 format:[BUF_FMT_16_16_SNORM] offset:4
        0x8020_0700,
        ENDPGM,
    ],
    // d16 stores: 16-bit integers as they are, zero-extended to dwords,
    // a half float widened to a single one (NaNs too) and two with bit 14
    // clear to half floats, bytes, then halves 8 bits hold in few worlds
    // (STORE_VALUE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103cfac
        0x1103_cfac,
        0x3602_00ff, // v_and_b32 v1, 0x3f8, v0
        0x0000_03f8,
        0xea37_1000, // tbuffer_store_format_d16_xyzw v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SINT] offen
        0x8020_0401,
        0x3604_00ff, // v_and_b32 v2, 0x1fc, v0
        0x0000_01fc,
        0xea46_1000, // tbuffer_store_format_d16_xyz v[6:7], v2, s[0:3], 0 format:[BUF_FMT_32_32_32_UINT] offen
        0x8020_0602,
        0xe8b4_1004, // tbuffer_store_format_d16_x v8, v1, s[0:3], 0 format:[BUF_FMT_32_FLOAT] offen offset:4
        0x8020_0801,
        0x3612_12ff, // v_and_b32 v9, 0xbfffbfff, v9
        0xbfff_bfff,
        0xe8ed_1200, // tbuffer_store_format_d16_xy v9, v2, s[0:3], 0 format:[BUF_FMT_16_16_FLOAT] offen offset:512
        0x8020_0902,
        0x3614_14ff, // v_and_b32 v10, 0xff00ff, v10
        0x00ff_00ff,
        0x3616_16ff, // v_and_b32 v11, 0xff00ff, v11
        0x00ff_00ff,
        0xe21c_1100, // buffer_store_format_d16_xyzw v[10:11], v2, s[0:3], 0 offen offset:256
        0x8000_0a02,
        0xe21c_1000, // buffer_store_format_d16_xyzw v[11:12], v2, s[0:3], 0 offen
        0x8000_0b02,
        ENDPGM,
    ],
    // Global loads at v_and_b32 v1, 0x1fc, v0 from an SGPR pair: one with
    // the memory's full address, whose sums carry into its high dword, and
    // one of a 32-bit address; then at a VGPR pair's, with offsets down and
    // up, over the pair itself; then at v0, past the memory or unaligned
    // in most worlds (NOT_GIVEN).
    &[
        0xbe82_03ff, // s_mov_b32 s2, 0xffffff00
        0xffff_ff00,
        0xbe83_0381, // s_mov_b32 s3, 1
        0xbe86_03ff, // s_mov_b32 s6, 0xffffff08
        0xffff_ff08,
        0xbe87_0380, // s_mov_b32 s7, 0
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0xdc30_8000, // global_load_dword v4, v1, s[2:3]
        0x0402_0001,
        0xdc34_8200, // global_load_dwordx2 v[5:6], v1, s[2:3] offset:512
        0x0502_0001,
        0xdc38_8010, // global_load_dwordx4 v[10:13], v1, s[2:3] offset:16
        0x0a02_0001,
        0x3602_02ff, // v_and_b32 v1, 0xfc, v1
        0x0000_00fc,
        0xdc3c_8ff8, // global_load_dwordx3 v[7:9], v1, s[6:7] offset:-8
        0x0706_0001,
        0x7e06_0281, // v_mov_b32 v3, 1
        0x7e04_02ff, // v_mov_b32 v2, 0xffffffc0
        0xffff_ffc0,
        0xdc38_8fc0, // global_load_dwordx4 v[14:17], v[2:3], off offset:-64
        0x0e7d_0002,
        0xdc38_803c, // global_load_dwordx4 v[2:5], v[2:3], off offset:60
        0x027d_0002,
        0xdc30_8000, // global_load_dword v4, v0, s[2:3]
        0x0402_0000,
        ENDPGM,
    ],
    // And of 16 bits: at v_and_b32 v1, 0x1fe, v0, either half of a dword;
    // then at v0, past the memory or odd in most worlds.
    &[
        0xbe82_03ff, // s_mov_b32 s2, 0xffffff00
        0xffff_ff00,
        0xbe83_0381, // s_mov_b32 s3, 1
        0x3602_00ff, // v_and_b32 v1, 0x1fe, v0
        0x0000_01fe,
        0xdc28_8000, // global_load_ushort v4, v1, s[2:3]
        0x0402_0001,
        0xdc28_8202, // global_load_ushort v5, v1, s[2:3] offset:514
        0x0502_0001,
        0xdc28_8000, // global_load_ushort v6, v0, s[2:3]
        0x0602_0000,
        ENDPGM,
    ],
    // A typed store refused by its descriptor: buffer_store_format_x v4,
    // v1 offen through 32_32_32_32_UINT (STORE_CHANNELS), through
    // 32_UINT with x selecting y (STORE_SELECT), and through 8_USCALED
    // (FORMAT); then 16_FLOAT at offset:1 in the plain form (UNALIGNED).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1104bfac
        0x1104_bfac,
        0xe010_1000, // buffer_store_format_x v4, v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fad
        0x1101_4fad,
        0xe010_1000, // buffer_store_format_x v4, v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11003fac
        0x1100_3fac,
        0xe010_1000, // buffer_store_format_x v4, v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1100dfac
        0x1100_dfac,
        0xe010_0001, // buffer_store_format_x v4, off, s[0:3], 0 offset:1
        0x8000_0400,
        ENDPGM,
    ],
    // Compute replay plan I's batch in one program: two stand-ins and a
    // mixed-precision sum in one float unit, each feeding the next, then
    // a negated choice, a bit count and an SDWA write into its own source.
    &[
        0x7e02_4f00, // v_log_f32_e32 v1, v0
        0xd5a5_0003, // v_exp_f32_e64 v3, -v1
        0x2000_0101,
        0xcc20_1004, // v_fma_mix_f32 v4, v3, v2, v1 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        0x1406_0503,
        0xd501_0005, // v_cndmask_b32_e64 v5, v4, -v4, vcc
        0x41aa_0904,
        0xd764_0006, // v_bcnt_u32_b32 v6, v5, v2
        0x0002_0505,
        0x360a_0af9, // v_and_b32_sdwa v5, v6, v5 dst_sel:WORD_1
        0x0501_1506, // dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1 src1_sel:WORD_1
        ENDPGM,
    ],
    &HALF_SUMS,
    &toward_zero::<23, 25>(&HALF_SUMS),
    &HALF_ROUNDS,
    &toward_zero::<21, 23>(&HALF_ROUNDS),
    &DOUBLE_SUMS,
    &toward_zero::<37, 39>(&DOUBLE_SUMS),
    &singles::<4, 21>(&EDGE_SINGLES),
    &toward_zero::<21, 23>(&singles::<4, 21>(&EDGE_SINGLES)),
    &singles::<7, 36>(&EDGE_ROUNDED),
    &toward_zero::<6, 8>(&singles::<1, 6>(&[0x47f0_0000_0000_0000])),
    &toward_zero::<6, 8>(&singles::<1, 6>(&[ONE + 1])),
    &toward_zero::<6, 8>(&singles::<1, 6>(&[0x380f_ffff_ffff_ffff])),
    // Sums that are refused: of a NaN on each side, the least of them, two
    // infinities apart, a denormal and a NaN, a denormal, and two that leave
    // the smallest normal and half of it.
    &sums::<1, 11>(&[[INFINITE | 1 << 51, ONE]]),
    &sums::<1, 11>(&[[ONE, INFINITE | 1 << 51 | MINUS]]),
    &sums::<1, 11>(&[[INFINITE + 1, ONE]]),
    &sums::<1, 11>(&[[INFINITE, INFINITE | MINUS]]),
    &sums::<1, 11>(&[[SMALLEST - 1, INFINITE | 1 << 51]]),
    &sums::<1, 11>(&[[SMALLEST - 1, ONE]]),
    &sums::<1, 11>(&[[ONE, 1]]),
    &sums::<1, 11>(&[[2 << 52, SMALLEST | MINUS]]),
    &sums::<1, 11>(&[[SMALLEST | 1 << 51, SMALLEST | MINUS]]),
    // Conversions that are: of a NaN, of a denormal, and to the smallest
    // normal, from it and from just below it, and to less.
    &singles::<1, 6>(&[INFINITE | 1 << 51]),
    &singles::<1, 6>(&[SMALLEST - 1]),
    &singles::<1, 6>(&[0x3810_0000_0000_0000]),
    &singles::<1, 6>(&[0x380f_ffff_ffff_ffff]),
    &singles::<1, 6>(&[SMALLEST | MINUS]),
    INDEXED,
    &[
        0xbefc_03ff, // s_mov_b32 m0, 0xfd
        0x0000_00fd,
        0x7e06_8701, // v_movrels_b32 v3, v1
        0x7e06_8702, // v_movrels_b32 v3, v2
        0xbefe_0480, // s_mov_b64 exec, 0
        0x7e06_8703, // v_movrels_b32 v3, v3, of no lane
        0x7e06_8503, // v_movreld_b32 v3, v3
        ENDPGM,
    ],
    // The first past v255, each way.
    &[0xbefc_03ff, 0x0000_00fd, 0x7e06_8703, ENDPGM],
    &[0xbefc_03ff, 0x0000_00fd, 0x7e06_8503, ENDPGM],
    OWN_DATA,
    OWN_DATA_STORED,
    // One dword of it at each of its edges: the last, past it, the program's
    // end before it, one not aligned, and one of a program that has none.
    &[READ_OWN, LOAD_OWN, 0xfa00_000c, ENDPGM, 0x1111_1111],
    &[READ_OWN, LOAD_OWN, 0xfa00_0010, ENDPGM, 0x1111_1111],
    &[READ_OWN, LOAD_OWN, 0xfa00_0008, ENDPGM, 0x1111_1111],
    &[READ_OWN, LOAD_OWN, 0xfa00_000d, ENDPGM, 0x1111_1111],
    &[READ_OWN, LOAD_OWN, 0xfa00_000c, ENDPGM],
    // A dword of the worlds' memory and one of its own.
    &[
        READ_OWN,
        0xbe84_03ff, // s_mov_b32 s4, 0xffffff00
        0xffff_ff00,
        0xbe85_0381, // s_mov_b32 s5, 1
        0xf400_01c2, // s_load_dword s7, s[4:5], 0x0
        0xfa00_0000,
        LOAD_OWN,
        0xfa00_0020,
        ENDPGM,
        0x1111_1111,
    ],
    // An address whose low half alone is its data's: s_add_u32 s1, s1, 1.
    &[
        READ_OWN,
        0x8001_8101,
        LOAD_OWN,
        0xfa00_0010,
        ENDPGM,
        0x1111_1111,
    ],
    // A lane's address a byte past it: v_mov_b32 v2, 1, then
    // global_load_dword v3, v2, s[0:1] offset:0x10.
    &[
        READ_OWN,
        0x7e04_0281,
        0xdc30_8010,
        0x0300_0002,
        ENDPGM,
        0x1111_1111,
    ],
    // A store to it, which is refused.
    &[
        READ_OWN,
        0x8000_a800, // s_add_u32 s0, s0, 40
        0x8801_ff01, // s_or_b32 s1, s1, 0x40000
        0x0004_0000,
        0xbe82_0382, // s_mov_b32 s2, 2
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3600_0081, // v_and_b32 v0, 1, v0
        0xe070_2000, // buffer_store_dword v0, v0, s[0:3], 0 idxen
        0x8000_0000,
        ENDPGM,
        0x1111_1111,
        0x2222_2222,
    ],
    // Packed normalized channels, each a program of few loads, as the host's
    // compiler takes longer on a load the more there are: 2_10_10_10_UNORM by
    // the descriptor.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11032fac
        0x1103_2fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe00c_1000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 2_10_10_10_SNORM by the descriptor.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11033fac
        0x1103_3fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe00c_1000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 10_10_10_2_UNORM and _SNORM by the instruction.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe963_1000, // tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_UNORM] offen
        0x8000_0401,
        0xe96b_1000, // tbuffer_load_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen
        0x8000_0801,
        ENDPGM,
    ],
    // Packed integers, as floats and as they are: the descriptor's
    // 2_10_10_10_USCALED, or, where s4 is odd, _SSCALED, which select w, 1
    // (1.0 of both), y and 0.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103414f
        0x1103_414f,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8c04, // s_lshl_b32 s4, s4, 12
        0x8803_0403, // s_or_b32 s3, s3, s4
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe00c_1000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 2_10_10_10_UINT, or, where s4 is odd, _SINT, with the same selects,
    // whose 1 is 1.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103614f
        0x1103_614f,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8c04, // s_lshl_b32 s4, s4, 12
        0x8803_0403, // s_or_b32 s3, s3, s4
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe00c_1000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 16_16_16_16_UINT at the first dword given or, where s4 is odd, at the one
    // before it: the refusal of its first two channels (NOT_GIVEN) stands,
    // though the others are given.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8204, // s_lshl_b32 s4, s4, 2
        0x8080_0400, // s_sub_u32 s0, s0, s4
        0xea2b_0000, // tbuffer_load_format_xyzw v[4:7], off, s[0:3], 0 format:[BUF_FMT_16_16_16_16_UINT]
        0x8000_0400,
        ENDPGM,
    ],
    // 8_UINT at byte 16 or, where s4 is odd, at 4 GiB, -16 and 16, where none is
    // given (NOT_GIVEN).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8505_80d0, // s_cselect_b32 s5, -16, 0
        0x7e02_0205, // v_mov_b32 v1, s5
        0xe828_1010, // tbuffer_load_format_x v4, v1, s[0:3], 0 format:[BUF_FMT_8_UINT] offen offset:16
        0x8000_0401,
        ENDPGM,
    ],
    // 16_16_16_16_UINT in the second half of a record of 16 bytes (OOB_SELECT 0)
    // or, where s4 is odd, from its last dword on, past its end
    // (ELEMENT_STRADDLES).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_03c0, // s_mov_b32 s2, 64
        0xbe83_03ff, // s_mov_b32 s3, 0x1014fac
        0x0101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8204, // s_lshl_b32 s4, s4, 2
        0x3602_00bf, // v_and_b32 v1, 63, v0
        0x7e04_0204, // v_mov_b32 v2, s4
        0xea2b_3008, // tbuffer_load_format_xyzw v[4:7], v[1:2], s[0:3], 0 format:[BUF_FMT_16_16_16_16_UINT] idxen offen offset:8
        0x8000_0401,
        ENDPGM,
    ],
    // Through a bound of 0x102 bytes (OOB_SELECT 3): 16_UINT with an index
    // past it gives 0; then 16_16_UINT without one, of the last whole element
    // within it or, where s4 is odd, the one 5 bytes on: past the bound
    // (NOT_GIVEN, though its memory is given) before it is UNALIGNED.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_03ff, // s_mov_b32 s2, 0x102
        0x0000_0102,
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x9304_8504, // s_mul_i32 s4, s4, 5
        0x7e02_0204, // v_mov_b32 v1, s4
        0xe858_2104, // tbuffer_load_format_x v6, v1, s[0:3], 0 format:[BUF_FMT_16_UINT] idxen offset:260
        0x8000_0601,
        0xe8d9_10fc, // tbuffer_load_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_UINT] offen offset:252
        0x8000_0401,
        ENDPGM,
    ],
    // The same 16_16_UINT with an index: where s4 is odd it starts within the
    // bound and ends past it (ELEMENT_STRADDLES) before it is UNALIGNED.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_03ff, // s_mov_b32 s2, 0x102
        0x0000_0102,
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x9304_8504, // s_mul_i32 s4, s4, 5
        0x7e04_0204, // v_mov_b32 v2, s4
        0xe8d9_30fc, // tbuffer_load_format_xy v[4:5], v[1:2], s[0:3], 0 format:[BUF_FMT_16_16_UINT] idxen offen offset:252
        0x8000_0401,
        ENDPGM,
    ],
    // 32_UINT at byte 4 GiB, -16 and 16, of record 0: out of range, so 0, by a
    // stride of 16 (OOB_SELECT 0) and then by a bound of 64 bytes (OOB_SELECT 3).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_03c0, // s_mov_b32 s2, 64
        0xbe83_03ff, // s_mov_b32 s3, 0x1014fac
        0x0101_4fac,
        0x7e02_0280, // v_mov_b32 v1, 0
        0x7e04_02d0, // v_mov_b32 v2, -16
        0xe8a0_3010, // tbuffer_load_format_x v4, v[1:2], s[0:3], 0 format:[BUF_FMT_32_UINT] idxen offen offset:16
        0x8000_0401,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0xe8a0_3010, // tbuffer_load_format_x v5, v[1:2], s[0:3], 0 format:[BUF_FMT_32_UINT] idxen offen offset:16
        0x8000_0501,
        ENDPGM,
    ],
    // The instruction's formats of the same channels, in order.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe9a3_1000, // tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_USCALED] offen
        0x8000_0401,
        0xe9bb_1000, // tbuffer_load_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SINT] offen
        0x8000_0801,
        ENDPGM,
    ],
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe983_1000, // tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_UINT] offen
        0x8000_0401,
        0xe98b_1000, // tbuffer_load_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SINT] offen
        0x8000_0801,
        ENDPGM,
    ],
    // Whole channels as floats: 8_8_8_8_SSCALED by the descriptor, then the
    // scaled formats of one byte.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103bfac
        0x1103_bfac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe00c_1000, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        0xe818_1000, // tbuffer_load_format_x v8, v1, s[0:3], 0 format:[BUF_FMT_8_USCALED] offen
        0x8000_0801,
        0xe820_1001, // tbuffer_load_format_x v9, v1, s[0:3], 0 format:[BUF_FMT_8_SSCALED] offen offset:1
        0x8000_0901,
        ENDPGM,
    ],
    // The scaled formats of two bytes and of one half.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe881_1000, // tbuffer_load_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_8_8_USCALED] offen
        0x8000_0401,
        0xe889_1001, // tbuffer_load_format_xy v[6:7], v1, s[0:3], 0 format:[BUF_FMT_8_8_SSCALED] offen offset:1
        0x8000_0601,
        0xe848_1000, // tbuffer_load_format_x v8, v1, s[0:3], 0 format:[BUF_FMT_16_USCALED] offen
        0x8000_0801,
        0xe850_1002, // tbuffer_load_format_x v9, v1, s[0:3], 0 format:[BUF_FMT_16_SSCALED] offen offset:2
        0x8000_0901,
        ENDPGM,
    ],
    // The scaled formats of two halves and of four bytes.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe8c9_1000, // tbuffer_load_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_USCALED] offen
        0x8000_0401,
        0xe8d1_1000, // tbuffer_load_format_xy v[6:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_SSCALED] offen
        0x8000_0601,
        0xe9d3_1000, // tbuffer_load_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_8_8_8_8_USCALED] offen
        0x8000_0801,
        ENDPGM,
    ],
    // The scaled formats of four halves.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3f8, v0
        0x0000_03f8,
        0xea1b_1000, // tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_USCALED] offen
        0x8000_0401,
        0xea23_1000, // tbuffer_load_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SSCALED] offen
        0x8000_0801,
        ENDPGM,
    ],
    // Floats of 11 and 10 bits: 10_11_11_FLOAT by the descriptor, its fourth
    // result 1.0, and the instruction's 11_11_10_FLOAT, from dwords 132 to
    // 147, which hold subnormal ones and no NaN.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x110243ac
        0x1102_43ac,
        0x3602_00bc, // v_and_b32 v1, 0x3c, v0
        0xe00c_1210, // buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen offset:528
        0x8000_0401,
        0xe95a_1210, // tbuffer_load_format_xyz v[8:10], v1, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT] offen offset:528
        0x8000_0801,
        ENDPGM,
    ],
    // The same from every dword: a NaN among them stops the wave (HALF_NAN).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11024fac
        0x1102_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe008_1000, // buffer_load_format_xyz v[4:6], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // A packed element is aligned to its dword (UNALIGNED).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11032fac
        0x1103_2fac,
        0x3602_00ff, // v_and_b32 v1, 0x3ff, v0
        0x0000_03ff,
        0xe004_1000, // buffer_load_format_xy v[4:5], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // Packed elements of records: s1 = 0x100001 (stride 16), s2 = 48 records,
    // 2_10_10_10_SNORM through OOB_SELECT 0; v1 = v0 & 63 (records from 48 out
    // of range), v2 = v0 & 28 (bytes past the stride out of range).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_03b0, // s_mov_b32 s2, 48
        0xbe83_03ff, // s_mov_b32 s3, 0x1033fac
        0x0103_3fac,
        0x3602_00bf, // v_and_b32 v1, 63, v0
        0x3604_009c, // v_and_b32 v2, 28, v0
        0xe00c_3000, // buffer_load_format_xyzw v[4:7], v[1:2], s[0:3], 0 idxen offen
        0x8000_0401,
        ENDPGM,
    ],
    // d16 loads of packed and scaled channels: the descriptor's
    // 2_10_10_10_UNORM.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11032fac
        0x1103_2fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe20c_1000, // buffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // The descriptor's 2_10_10_10_SSCALED.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11035fac
        0x1103_5fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe20c_1000, // buffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // The instruction's 2_10_10_10_SNORM and 8_8_8_8_SSCALED.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x3fc, v0
        0x0000_03fc,
        0xe99b_1000, // tbuffer_load_format_d16_xyzw v[4:5], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SNORM] offen
        0x8020_0401,
        0xe9db_1000, // tbuffer_load_format_d16_xyzw v[6:7], v1, s[0:3], 0 format:[BUF_FMT_8_8_8_8_SSCALED] offen
        0x8020_0601,
        ENDPGM,
    ],
    // And its 10_11_11_FLOAT, from dwords 132 to 147.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00bc, // v_and_b32 v1, 0x3c, v0
        0xe922_1210, // tbuffer_load_format_d16_xyz v[4:5], v1, s[0:3], 0 format:[BUF_FMT_10_11_11_FLOAT] offen offset:528
        0x8020_0401,
        ENDPGM,
    ],
    // A d16 load by the descriptor's 16_USCALED, which is refused (FORMAT),
    // or, where s4 is odd, 16_UINT.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11009fac
        0x1100_9fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8d04, // s_lshl_b32 s4, s4, 13
        0x8803_0403, // s_or_b32 s3, s3, s4
        0x3602_00ff, // v_and_b32 v1, 0x3fe, v0
        0x0000_03fe,
        0xe200_1000, // buffer_load_format_d16_x v4, v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // The ends of each float, stored as dwords and then loaded: infinities, the
    // least and the greatest subnormals and the greatest numbers, as
    // 10_11_11_FLOAT.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0xf7c00fc0
        0xf7c0_0fc0,
        0x7e0a_02ff, // v_mov_b32 v5, 0xf83df83f
        0xf83d_f83f,
        0xe9f5_0000, // tbuffer_store_format_xy v[4:5], off, s[0:3], 0 format:[BUF_FMT_32_32_UINT]
        0x8000_0400,
        0xe922_0000, // tbuffer_load_format_xyz v[6:8], off, s[0:3], 0 format:[BUF_FMT_10_11_11_FLOAT]
        0x8000_0600,
        0xe922_0004, // tbuffer_load_format_xyz v[9:11], off, s[0:3], 0 format:[BUF_FMT_10_11_11_FLOAT] offset:4
        0x8000_0900,
        ENDPGM,
    ],
    // And the floats they are, stored.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0x7f800000
        0x7f80_0000,
        0x7e0a_02ff, // v_mov_b32 v5, 0x35800000
        0x3580_0000,
        0x7e0c_02ff, // v_mov_b32 v6, 0x477c0000
        0x477c_0000,
        0x7e0e_02ff, // v_mov_b32 v7, 0x387c0000
        0x387c_0000,
        0x7e10_02ff, // v_mov_b32 v8, 0x477e0000
        0x477e_0000,
        0x7e12_02ff, // v_mov_b32 v9, 0x7f800000
        0x7f80_0000,
        0xe926_0000, // tbuffer_store_format_xyz v[4:6], off, s[0:3], 0 format:[BUF_FMT_10_11_11_FLOAT]
        0x8000_0400,
        0xe926_0004, // tbuffer_store_format_xyz v[7:9], off, s[0:3], 0 format:[BUF_FMT_10_11_11_FLOAT] offset:4
        0x8000_0700,
        ENDPGM,
    ],
    // The ends of 11_11_10_FLOAT.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0x2103e0
        0x0021_03e0,
        0x7e0a_02ff, // v_mov_b32 v5, 0x7ff001f
        0x07ff_001f,
        0xe9f5_0000, // tbuffer_store_format_xy v[4:5], off, s[0:3], 0 format:[BUF_FMT_32_32_UINT]
        0x8000_0400,
        0xe95a_0000, // tbuffer_load_format_xyz v[6:8], off, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT]
        0x8000_0600,
        0xe95a_0004, // tbuffer_load_format_xyz v[9:11], off, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT] offset:4
        0x8000_0900,
        ENDPGM,
    ],
    // And the floats they are.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0x7f800000
        0x7f80_0000,
        0x7e0a_02ff, // v_mov_b32 v5, 0x38800000
        0x3880_0000,
        0x7e0c_02ff, // v_mov_b32 v6, 0x35800000
        0x3580_0000,
        0x7e0e_02ff, // v_mov_b32 v7, 0x38780000
        0x3878_0000,
        0x7e10_02ff, // v_mov_b32 v8, 0x7f800000
        0x7f80_0000,
        0x7e12_02ff, // v_mov_b32 v9, 0x387c0000
        0x387c_0000,
        0xe95e_0000, // tbuffer_store_format_xyz v[4:6], off, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT]
        0x8000_0400,
        0xe95e_0004, // tbuffer_store_format_xyz v[7:9], off, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT] offset:4
        0x8000_0700,
        ENDPGM,
    ],
    // The ends of each signed channel, stored as dwords and then loaded: -512,
    // 511, -511 and -2, then 1, -1, 0 and -1, as 2_10_10_10_SNORM.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0xa017fe00
        0xa017_fe00,
        0x7e0a_02ff, // v_mov_b32 v5, 0xc00ffc01
        0xc00f_fc01,
        0xe9f5_0000, // tbuffer_store_format_xy v[4:5], off, s[0:3], 0 format:[BUF_FMT_32_32_UINT]
        0x8000_0400,
        0xe99b_0000, // tbuffer_load_format_xyzw v[6:9], off, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SNORM]
        0x8000_0600,
        0xe99b_0004, // tbuffer_load_format_xyzw v[10:13], off, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SNORM] offset:4
        0x8000_0a00,
        ENDPGM,
    ],
    // The first of them as 2_10_10_10_SSCALED.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e08_02ff, // v_mov_b32 v4, 0xa017fe00
        0xa017_fe00,
        0xe8a4_0000, // tbuffer_store_format_x v4, off, s[0:3], 0 format:[BUF_FMT_32_UINT]
        0x8000_0400,
        0xe9ab_0000, // tbuffer_load_format_xyzw v[5:8], off, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SSCALED]
        0x8000_0500,
        ENDPGM,
    ],
    // Packed integers stored: 2_10_10_10_UINT of v4 to v7 cut to their bits, by
    // the descriptor.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11036fac
        0x1103_6fac,
        0x3608_08ff, // v_and_b32 v4, 0x3ff, v4
        0x0000_03ff,
        0x360a_0aff, // v_and_b32 v5, 0x3ff, v5
        0x0000_03ff,
        0x360c_0cff, // v_and_b32 v6, 0x3ff, v6
        0x0000_03ff,
        0x360e_0e83, // v_and_b32 v7, 3, v7
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 2_10_10_10_USCALED of the same as floats.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11034fac
        0x1103_4fac,
        0x3608_08ff, // v_and_b32 v4, 0x3ff, v4
        0x0000_03ff,
        0x360a_0aff, // v_and_b32 v5, 0x3ff, v5
        0x0000_03ff,
        0x360c_0cff, // v_and_b32 v6, 0x3ff, v6
        0x0000_03ff,
        0x360e_0e83, // v_and_b32 v7, 3, v7
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x7e0c_0d06, // v_cvt_f32_u32 v6, v6
        0x7e0e_0d07, // v_cvt_f32_u32 v7, v7
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // By the instruction: 10_10_10_2_SINT of the channels less their greatest
    // halves, which -2 to 1 and -512 to 511 are, then 2_10_10_10_SSCALED of
    // floats of them, each where its channel of 2 bits is 0.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1f8, v0
        0x0000_01f8,
        0x3608_0883, // v_and_b32 v4, 3, v4
        0x4a08_08c2, // v_add_nc_u32 v4, -2, v4
        0x360a_0aff, // v_and_b32 v5, 0x3ff, v5
        0x0000_03ff,
        0x360c_0cff, // v_and_b32 v6, 0x3ff, v6
        0x0000_03ff,
        0x360e_0eff, // v_and_b32 v7, 0x3ff, v7
        0x0000_03ff,
        0x4a0a_0aff, // v_add_nc_u32 v5, 0xfffffe00, v5
        0xffff_fe00,
        0x4a0c_0cff, // v_add_nc_u32 v6, 0xfffffe00, v6
        0xffff_fe00,
        0x4a0e_0eff, // v_add_nc_u32 v7, 0xfffffe00, v7
        0xffff_fe00,
        0xe98f_1000, // tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SINT] offen
        0x8000_0401,
        0x7e08_0b04, // v_cvt_f32_i32 v4, v4
        0x7e0a_0b05, // v_cvt_f32_i32 v5, v5
        0x7e0c_0b06, // v_cvt_f32_i32 v6, v6
        0x7e0e_0b07, // v_cvt_f32_i32 v7, v7
        0x7e10_0304, // v_mov_b32 v8, v4
        0xe9af_1004, // tbuffer_store_format_xyzw v[5:8], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_SSCALED] offen offset:4
        0x8000_0501,
        ENDPGM,
    ],
    // Packed floats stored: 0.0 to 63.0 as 10_11_11_FLOAT by the descriptor,
    // which takes nothing of v7.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11024fac
        0x1102_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0x3608_08bf, // v_and_b32 v4, 63, v4
        0x360a_0abf, // v_and_b32 v5, 63, v5
        0x360c_0cbf, // v_and_b32 v6, 63, v6
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x7e0c_0d06, // v_cvt_f32_u32 v6, v6
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // The same as 11_11_10_FLOAT, whose 10 bits hold 6 of a number.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0x3608_08bf, // v_and_b32 v4, 63, v4
        0x360a_0abf, // v_and_b32 v5, 63, v5
        0x360c_0cbf, // v_and_b32 v6, 63, v6
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x7e0c_0d06, // v_cvt_f32_u32 v6, v6
        0xe95e_1000, // tbuffer_store_format_xyz v[4:6], v1, s[0:3], 0 format:[BUF_FMT_11_11_10_FLOAT] offen
        0x8000_0401,
        ENDPGM,
    ],
    // Packed quotients stored: 0.0 and 1.0 as 2_10_10_10_UNORM by the
    // descriptor.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11032fac
        0x1103_2fac,
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0x3608_0881, // v_and_b32 v4, 1, v4
        0x360a_0a81, // v_and_b32 v5, 1, v5
        0x360c_0c81, // v_and_b32 v6, 1, v6
        0x360e_0e81, // v_and_b32 v7, 1, v7
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x7e0c_0d06, // v_cvt_f32_u32 v6, v6
        0x7e0e_0d07, // v_cvt_f32_u32 v7, v7
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // -1.0 and 0.0 as 10_10_10_2_SNORM.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0x3608_0881, // v_and_b32 v4, 1, v4
        0x360a_0a81, // v_and_b32 v5, 1, v5
        0x360c_0c81, // v_and_b32 v6, 1, v6
        0x360e_0e81, // v_and_b32 v7, 1, v7
        0x4a08_08c1, // v_add_nc_u32 v4, -1, v4
        0x4a0a_0ac1, // v_add_nc_u32 v5, -1, v5
        0x4a0c_0cc1, // v_add_nc_u32 v6, -1, v6
        0x4a0e_0ec1, // v_add_nc_u32 v7, -1, v7
        0x7e08_0b04, // v_cvt_f32_i32 v4, v4
        0x7e0a_0b05, // v_cvt_f32_i32 v5, v5
        0x7e0c_0b06, // v_cvt_f32_i32 v6, v6
        0x7e0e_0b07, // v_cvt_f32_i32 v7, v7
        0xe96f_1000, // tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_SNORM] offen
        0x8000_0401,
        ENDPGM,
    ],
    // d16 halves of 10_10_10_2_UINT, then v8 cut to 10 bits and v9 to v11 as
    // they are, which 2_10_10_10_UINT holds in no world (STORE_VALUE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1f8, v0
        0x0000_01f8,
        0x3618_10ff, // v_and_b32 v12, 0x3ff0003, v8
        0x03ff_0003,
        0x361a_12ff, // v_and_b32 v13, 0x3ff03ff, v9
        0x03ff_03ff,
        0x3610_10ff, // v_and_b32 v8, 0x3ff, v8
        0x0000_03ff,
        0xe987_1000, // tbuffer_store_format_d16_xyzw v[12:13], v1, s[0:3], 0 format:[BUF_FMT_10_10_10_2_UINT] offen
        0x8020_0c01,
        0xe9b7_1004, // tbuffer_store_format_xyzw v[8:11], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_UINT] offen offset:4
        0x8000_0801,
        ENDPGM,
    ],
    // Scaled bytes stored: 8_8_8_8_USCALED by the descriptor.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x1103afac
        0x1103_afac,
        0x3602_00ff, // v_and_b32 v1, 0x1fc, v0
        0x0000_01fc,
        0x3608_08ff, // v_and_b32 v4, 0xff, v4
        0x0000_00ff,
        0x360a_0aff, // v_and_b32 v5, 0xff, v5
        0x0000_00ff,
        0x360c_0cff, // v_and_b32 v6, 0xff, v6
        0x0000_00ff,
        0x360e_0eff, // v_and_b32 v7, 0xff, v7
        0x0000_00ff,
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0x7e0c_0d06, // v_cvt_f32_u32 v6, v6
        0x7e0e_0d07, // v_cvt_f32_u32 v7, v7
        0xe01c_1000, // buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 offen
        0x8000_0401,
        ENDPGM,
    ],
    // 8_SSCALED of bytes less 128 and 16_16_SSCALED of bytes as floats, then
    // the floats v8 and v9 are, which 16_16_USCALED holds in no world
    // (STORE_VALUE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x3602_00ff, // v_and_b32 v1, 0x1f0, v0
        0x0000_01f0,
        0x3608_08ff, // v_and_b32 v4, 0xff, v4
        0x0000_00ff,
        0x360a_0aff, // v_and_b32 v5, 0xff, v5
        0x0000_00ff,
        0x4a14_08ff, // v_add_nc_u32 v10, 0xffffff80, v4
        0xffff_ff80,
        0x7e14_0b0a, // v_cvt_f32_i32 v10, v10
        0x7e08_0d04, // v_cvt_f32_u32 v4, v4
        0x7e0a_0d05, // v_cvt_f32_u32 v5, v5
        0xe824_1001, // tbuffer_store_format_x v10, v1, s[0:3], 0 format:[BUF_FMT_8_SSCALED] offen offset:1
        0x8000_0a01,
        0xe8d5_1004, // tbuffer_store_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_SSCALED] offen offset:4
        0x8000_0401,
        0xe8cd_1008, // tbuffer_store_format_xy v[8:9], v1, s[0:3], 0 format:[BUF_FMT_16_16_USCALED] offen offset:8
        0x8000_0801,
        ENDPGM,
    ],
    // 16_16_16_16_SSCALED at the last dword given, so that its last two
    // channels are at none: of 0.0, 1.0 and v6 and v7 that is the refusal
    // (NOT_GIVEN), but a value the first two do not hold, -0.0 or, where s4 is
    // odd, 0.5, comes before it (STORE_VALUE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e02_02ff, // v_mov_b32 v1, 0x3fc
        0x0000_03fc,
        0x7e08_0280, // v_mov_b32 v4, 0
        0x7e0a_02f2, // v_mov_b32 v5, 1.0
        0xea27_1000, // tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SSCALED] offen
        0x8000_0401,
        ENDPGM,
    ],
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x7e02_02ff, // v_mov_b32 v1, 0x3fc
        0x0000_03fc,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8505_fff0, // s_cselect_b32 s5, 0.5, 0x80000000
        0x8000_0000,
        0x7e08_0280, // v_mov_b32 v4, 0
        0x7e0a_0205, // v_mov_b32 v5, s5
        0xea27_1000, // tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_SSCALED] offen
        0x8000_0401,
        ENDPGM,
    ],
    // -2.0 and -0.0 stored by 16_16_FLOAT, then 16_16_16_16_FLOAT loaded from
    // there or, where s4 is odd, from the last dword given, a NaN then: the NaN
    // (HALF_NAN) comes before the last two channels, at none (NOT_GIVEN).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x10001
        0x0001_0001,
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, // s_mov_b32 s3, 0x11014fac
        0x1101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8505_80ff, // s_cselect_b32 s5, 0x7e00, 0
        0x0000_7e00,
        0x8f04_8204, // s_lshl_b32 s4, s4, 2
        0x7e02_0204, // v_mov_b32 v1, s4
        0x7e08_02f5, // v_mov_b32 v4, -2.0
        0x7e0a_02ff, // v_mov_b32 v5, 0x80000000
        0x8000_0000,
        0x7e0c_0205, // v_mov_b32 v6, s5
        0xe8ed_13f8, // tbuffer_store_format_xy v[4:5], v1, s[0:3], 0 format:[BUF_FMT_16_16_FLOAT] offen offset:1016
        0x8000_0401,
        0xe070_03fc, // buffer_store_dword v6, off, s[0:3], 0 offset:1020
        0x8000_0600,
        0xea3b_13f8, // tbuffer_load_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_16_16_16_16_FLOAT] offen offset:1016
        0x8000_0401,
        ENDPGM,
    ],
    // 32_UINT stored at the last whole element within a bound of 0x102 bytes
    // (OOB_SELECT 3) or, where s4 is odd, at the one after, which the SGPR
    // offset alone moves past the bound (SOFFSET_RANGE).
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_0381, // s_mov_b32 s1, 1
        0xbe82_03ff, // s_mov_b32 s2, 0x102
        0x0000_0102,
        0xbe83_03ff, // s_mov_b32 s3, 0x31014fac
        0x3101_4fac,
        0x8704_8104, // s_and_b32 s4, s4, 1
        0x8f04_8204, // s_lshl_b32 s4, s4, 2
        0xe8a4_00fc, // tbuffer_store_format_x v4, off, s[0:3], s4 format:[BUF_FMT_32_UINT] offset:252
        0x0400_0400,
        ENDPGM,
    ],
    // A packed element out of range stores nothing, whatever it is given: v4 to
    // v7 as they are through 2_10_10_10_UINT and a stride of 16, of no records.
    &[
        0xbe80_03ff, // s_mov_b32 s0, 0xffffff00
        0xffff_ff00,
        0xbe81_03ff, // s_mov_b32 s1, 0x100001
        0x0010_0001,
        0xbe82_0380, // s_mov_b32 s2, 0
        0xbe83_03ff, // s_mov_b32 s3, 0x1014fac
        0x0101_4fac,
        0xe9b7_2000, // tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0 format:[BUF_FMT_2_10_10_10_UINT] idxen
        0x8000_0401,
        ENDPGM,
    ],
];

/// Every program: each instruction of the interpreter's tests followed by
/// `s_endpgm`, then [`FLOWS`], then the sums of [`EDGE_PAIRS`].
pub fn programs() -> Vec<Vec<u32>> {
    let mut programs = instructions_of(INTERPRETER_TESTS);
    programs.extend(FLOWS.iter().map(|flow| flow.to_vec()));
    for pairs in &EDGE_PAIRS {
        let sums = sums::<2, 21>(pairs);
        programs.extend([sums.to_vec(), toward_zero::<21, 23>(&sums).to_vec()]);
    }
    programs
}

/// The branches on VCC in both senses, each over a write of 1, and the
/// operand that reads the same: s_cbranch_vccz 1; s_mov_b32 s0, 1;
/// s_cbranch_vccnz 1; s_mov_b32 s1, 1; s_mov_b32 s2, src_vccz.
const VCC_BRANCHES: [u32; 6] = [
    0xbf86_0001,
    0xbe80_0381,
    0xbf87_0001,
    0xbe81_0381,
    0xbe82_03fb,
    ENDPGM,
];

/// The programs run in waves of 32 lanes as well: each of [`programs`]
/// with an instruction that is another in such a wave ([`sized`]), and of
/// the interpreter's own tests of one.
pub fn narrow_programs() -> Vec<Vec<u32>> {
    let mut narrow = programs();
    narrow.retain(|program| sized(program));
    narrow.extend(instructions_of(NARROW_TESTS));
    narrow.push(VCC_BRANCHES.to_vec());
    narrow.sort();
    narrow.dedup();
    narrow
}

/// Whether an instruction of `program`, run from dword 0 until a word does
/// not decode, is not the same in waves of 32 lanes and of 64
/// (docs/shader-draw-form.md §12.4 step 88): it decodes in one alone, it
/// has other operands, it is refused otherwise, or what it does is by the
/// wave's lanes.
pub fn sized(program: &[u32]) -> bool {
    const BY_LANES: [&str; 5] = [
        "vccz",
        "vccnz",
        "v_readlane",
        "v_writelane",
        "permute_b32", // ds_permute_b32 and ds_bpermute_b32
    ];
    let differ = |wide: &Instruction, narrow: &Instruction| {
        wide.operands != narrow.operands
            || Wave64::refusal(wide) != Wave64::refusal(narrow)
            || BY_LANES.iter().any(|name| wide.to_string().contains(name))
    };
    let mut at = 0;
    loop {
        let read = |wave| decode_wave(program, at, wave);
        match (read(Wave::Wave64), read(Wave::Wave32)) {
            (Ok((wide, dwords)), Ok((narrow, _))) if !differ(&wide, &narrow) => at += dwords,
            (Err(_), Err(_)) => return false,
            _ => return true,
        }
    }
}

/// Each instruction a file of the interpreter's tests lists, followed by
/// `s_endpgm`.
fn instructions_of(tests: &str) -> Vec<Vec<u32>> {
    let mut programs: Vec<Vec<u32>> = tests
        .split("&[")
        .skip(1)
        .filter_map(|rest| {
            let (words, _) = rest.split_once(']')?;
            let mut program = words
                .split(',')
                .map(str::trim)
                .filter(|word| !word.is_empty())
                .map(|word| {
                    u32::from_str_radix(&word.strip_prefix("0x")?.replace('_', ""), 16).ok()
                })
                .collect::<Option<Vec<u32>>>()?;
            program.push(ENDPGM);
            Some(program)
        })
        .filter(|program| program.len() > 1)
        .collect();
    programs.sort();
    programs.dedup();
    programs
}

/// Values at the edges of what the opcodes tell apart: zero, the sign bit,
/// carries, and shift amounts and lane numbers around 32 and 64.
const EDGES: [u32; 12] = [
    0,
    1,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    31,
    32,
    33,
    63,
    64,
    0xffff_fffe,
    0x0001_0000,
];

/// Single floats at the edges of the half floats, and no NaN: exact
/// values, values between two half floats, the largest half float and
/// values past it, the infinities, both zeros, and values around the
/// smallest normal half float.
const FLOATS: [u32; 17] = [
    0x3f80_0000,
    0xc000_0000,
    0x3dcc_cccd,
    0x3f80_3fff,
    0x477f_e000,
    0x477f_f000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x0000_0000,
    0x8000_0000,
    0x3880_0000,
    0x387f_ffff,
    0x3380_0000,
    0xb37f_ffff,
    0x337f_ffff,
];

/// Source 0, source 1 and third value of float opcodes, inside what the
/// interpreter runs for sums, products and fused sums: the cases that
/// tell a soft float's rounding, alignment and cancellation apart.
pub const FLOAT_TRIPLES: [[u32; 3]; 36] = [
    // 1.5, 2.5 and 0.5.
    [0x3fc0_0000, 0x4020_0000, 0x3f00_0000],
    // (1 + 2^-23)^2 - (1 + 2^-22): 2^-46 only when rounded once.
    [0x3f80_0001, 0x3f80_0001, 0xbf80_0002],
    // Ties: 1 + 2^-24 goes down to the even, from an odd significand up.
    [0x3f80_0000, 0x3380_0000, 0x3f80_0000],
    [0x3f80_0001, 0x3380_0000, 0x3f80_0001],
    // Just above and just below a tie.
    [0x3f80_0000, 0x3380_0001, 0xbf80_0000],
    [0x3f80_0000, 0x337f_ffff, 0x4000_0000],
    // A rounding that carries into the exponent.
    [0x3fff_ffff, 0x3380_0000, 0x3fff_ffff],
    // Overflow, the tie at the largest float, and just below it.
    [0x7f7f_ffff, 0x7f7f_ffff, 0x7f7f_ffff],
    [0x7f7f_ffff, 0x7300_0000, 0x3f80_0000],
    [0x7f7f_ffff, 0x72ff_ffff, 0xbf80_0000],
    // Cancellation, to 2^-23, to an exact zero, and across an exponent.
    [0x3f80_0001, 0xbf80_0000, 0x3400_0000],
    [0x4049_0fdb, 0xc049_0fdb, 0x4049_0fdb],
    [0x4000_0000, 0xbfff_ffff, 0x4080_0000],
    // Exponents 1, 23, 24, 25, 31, 32, 33 and 66 apart.
    [0x3fc0_0000, 0x3f40_0001, 0xbf90_0000],
    [0x3f80_0000, 0x3400_0001, 0x3400_0001],
    [0x3f80_0001, 0xb380_0000, 0xb380_0000],
    [0x3f80_0000, 0xb300_0000, 0x3300_0000],
    [0x3f80_0000, 0xb000_0000, 0x3000_0000],
    [0x3f80_0000, 0xaf80_0000, 0x2f80_0000],
    [0x3f80_0000, 0xaf00_0000, 0x2f00_0000],
    [0x3f80_0000, 0x9e80_0000, 0x1e80_0000],
    // A product over a small addend, and a small product under an addend.
    [0x4040_0000, 0x40a0_0000, 0x3380_0000],
    [0x3380_0000, 0x3380_0000, 0x3f80_0000],
    // A product its addend cancels: 1.5 * 2 - 3, 1 * 1 - 1, 2^126 - 2^126.
    [0x3fc0_0000, 0x4000_0000, 0xc040_0000],
    [0x3f80_0000, 0x3f80_0000, 0xbf80_0000],
    [0x5f00_0000, 0x5f00_0000, 0xfe80_0000],
    // A sum just below a tie that a double would round onto it.
    [0x3980_0100, 0x397f_fe00, 0x3f80_0001],
    // A product past the largest float with a finite sum.
    [0x7f00_0000, 0x4000_0000, 0xff00_0000],
    // A product that is a tie.
    [0x3f80_0003, 0x3fc0_0000, 0x3f80_0000],
    // One unit above the smallest normal.
    [0x0080_0001, 0x3f80_0000, 0x0080_0001],
    // 2^24 + 1 and 2^24 + 3, ties of whole numbers.
    [0x4b80_0000, 0x3f80_0000, 0x3f00_0000],
    [0x4b80_0001, 0x3f80_0000, 0xbf80_0000],
    // -10 * 10 + 100, and 3 * (1/3) - 1.
    [0xc120_0000, 0x4120_0000, 0x42c8_0000],
    [0x3eaa_aaab, 0x4040_0000, 0xbf80_0000],
    // A product whose last bits decide a tie of the sum.
    [0x3f80_0001, 0x3f80_0001, 0x4b80_0000],
    // (1 - 2^-24)^2 - (1 - 2^-23) = 2^-48.
    [0x3f7f_ffff, 0x3f7f_ffff, 0xbf7f_fffe],
];

/// Triples at the edges of what the interpreter runs, and their
/// neighbours: each is refused by some opcode, so a whole wave of them
/// stops, and each is a lane run alone ([`float_edge`]).
pub const FLOAT_EDGES: [[u32; 3]; 63] = [
    // Zeros of each sign.
    [0x0000_0000, 0x0000_0000, 0x0000_0000],
    [0x8000_0000, 0x8000_0000, 0x8000_0000],
    [0x0000_0000, 0x8000_0000, 0x0000_0000],
    [0x8000_0000, 0x0000_0000, 0x3f80_0000],
    [0x3f80_0000, 0x0000_0000, 0x8000_0000],
    [0x0000_0000, 0x40a0_0000, 0x8000_0000],
    [0x8000_0000, 0x40a0_0000, 0x8000_0000],
    // Infinities: kept, cancelled, times zero.
    [0x7f80_0000, 0x3f80_0000, 0x3f80_0000],
    [0xff80_0000, 0x7f80_0000, 0x3f80_0000],
    [0x7f80_0000, 0x7f80_0000, 0xff80_0000],
    [0x7f80_0000, 0x0000_0000, 0x3f80_0000],
    [0x3f80_0000, 0x3f80_0000, 0x7f80_0000],
    // A NaN and a denormal in each place, and both.
    [0x7fc0_0000, 0x3f80_0000, 0x3f80_0000],
    [0x3f80_0000, 0xff80_0001, 0x3f80_0000],
    [0x3f80_0000, 0x3f80_0000, 0x7fc0_0000],
    [0x0000_0001, 0x3f80_0000, 0x3f80_0000],
    [0x3f80_0000, 0x807f_ffff, 0x3f80_0000],
    [0x3f80_0000, 0x3f80_0000, 0x0040_0000],
    [0x0000_0001, 0x7fc0_0000, 0x3f80_0000],
    // Results around the smallest normal: products, sums, and a product an
    // addend lifts.
    [0x0080_0000, 0x3f00_0000, 0x0000_0000],
    [0x0080_0000, 0x3f80_0000, 0x8080_0000],
    [0x0100_0000, 0x8080_0000, 0x0000_0000],
    [0x0080_0001, 0x8080_0000, 0x0000_0000],
    [0x0180_0000, 0x8080_0000, 0x0000_0000],
    [0x0d80_0000, 0x0d80_0000, 0x0000_0000],
    [0x0d80_0000, 0x0d80_0000, 0x3f80_0000],
    // Fractions that round to 1, and the last that does not.
    [0xb180_0000, 0x4000_0000, 0x3f00_0000],
    [0xb300_0000, 0x4000_0000, 0x3f00_0000],
    [0xb380_0000, 0x4000_0000, 0x3f00_0000],
    // Halves: 0.5, -0.5, 1.5, 2.5, 8388607.5, -8388607.5, 8388606.5, and
    // each side of 0.5.
    [0x3f00_0000, 0x4000_0000, 0x3f00_0000],
    [0xbf00_0000, 0x4000_0000, 0x3f00_0000],
    [0x3fc0_0000, 0xc000_0000, 0x3f00_0000],
    [0x4020_0000, 0xc000_0000, 0x3f00_0000],
    [0x4aff_ffff, 0x4000_0000, 0xbf00_0000],
    [0xcaff_ffff, 0x4000_0000, 0xbf00_0000],
    [0x4aff_fffd, 0x4000_0000, 0xbf00_0000],
    [0x3f00_0001, 0x4000_0000, 0xbf00_0000],
    [0x3eff_ffff, 0x4000_0000, 0xbf00_0000],
    // Integers that are ties as floats, and the ends of their range.
    [0x0100_0001, 0x4000_0000, 0x3f00_0000],
    [0x0100_0003, 0x4000_0000, 0x3f00_0000],
    [0x7fff_ffff, 0x4000_0000, 0x3f00_0000],
    [0xffff_ffff, 0x4000_0000, 0x3f00_0000],
    [0x8000_0000, 0x4000_0000, 0x3f00_0000],
    // Floats at the ends of the integers: 2^31, -2^31, 2^32 and their
    // neighbours, -1 and its.
    [0x4f00_0000, 0x4000_0000, 0x3f00_0000],
    [0xcf00_0000, 0x4000_0000, 0x3f00_0000],
    [0xcf00_0001, 0x4000_0000, 0x3f00_0000],
    [0x4eff_ffff, 0x4000_0000, 0x3f00_0000],
    [0x4f7f_ffff, 0x4000_0000, 0x3f00_0000],
    [0x4f80_0000, 0x4000_0000, 0x3f00_0000],
    [0xbf80_0000, 0x4000_0000, 0x3f00_0000],
    [0xbf7f_ffff, 0x4000_0000, 0x3f00_0000],
    [0x3f7f_ffff, 0x4000_0000, 0x3f00_0000],
    // Reciprocals at the smallest normal, and plain ones and roots.
    [0x7f7f_ffff, 0x3f80_0000, 0x3f80_0000],
    [0x7e80_0000, 0x3f80_0000, 0x3f80_0000],
    [0x7e7f_ffff, 0x3f80_0000, 0x3f80_0000],
    [0x4040_0000, 0x3f80_0000, 0x3f80_0000],
    [0x4000_0000, 0x3f80_0000, 0x3f80_0000],
    [0x0080_0000, 0x3f80_0000, 0x3f80_0000],
    // The smallest normal kept: plus zero, and a zero product plus it.
    [0x0080_0000, 0x0000_0000, 0x0080_0000],
    // Results a clamp meets: below 0, inside, 1 and just above.
    [0xbfc0_0000, 0xc020_0000, 0xbf00_0000],
    [0x3e80_0000, 0x3e80_0000, 0x3e80_0000],
    [0x3f00_0000, 0x3f00_0000, 0x0000_0000],
    [0x3f00_0000, 0x3f00_0001, 0x0000_0000],
];

/// Worlds of [`FLOAT_EDGES`]: each holds as many edges as lanes run
/// alone.
const EDGE_WORLDS: usize = FLOAT_EDGES.len() / ALONE.len();

/// Which value of a triple a register holds, as the interpreter's float
/// lines read them: v0 the first, v2 the second, v3 and v1 (which
/// `v_fmac_f32` reads) the third, and so on by fours.
fn triple_value(triple: [u32; 3], reg: usize) -> u32 {
    triple[[0, 2, 1, 2][reg % 4]]
}

fn float_triple(reg: usize, lane: usize) -> u32 {
    triple_value(FLOAT_TRIPLES[lane % FLOAT_TRIPLES.len()], reg)
}

/// Edge world `world`: its lanes run alone hold the edges from
/// `world * ALONE.len()`, one each, and the other lanes any.
fn float_edge(world: usize, reg: usize, lane: usize) -> u32 {
    let index = match ALONE.iter().position(|alone| *alone == lane) {
        Some(place) => world * ALONE.len() + place,
        None => world + lane,
    };
    triple_value(FLOAT_EDGES[index % FLOAT_EDGES.len()], reg)
}

/// A normal float with no pattern, from a fixed seed: its exponent within
/// `spread` of 1.0's, and positive in the registers of a triple's first
/// value, so that roots and reciprocals run.
fn float_noise(spread: u32, reg: usize, lane: usize) -> u32 {
    const ONE_EXPONENT: u32 = 127;
    let bits = scrambled((reg * LANES + lane) as u32 ^ spread << 16);
    let exponent = ONE_EXPONENT - spread / 2 + (bits >> 23) % (spread + 1);
    let sign = if reg % 4 == 0 { 0 } else { bits & 0x8000_0000 };
    sign | exponent << 23 | bits & 0x007f_ffff
}

/// A value with no pattern, from `seed`.
fn scrambled(seed: u32) -> u32 {
    let mixed = (seed ^ 0x9e37_79b9).wrapping_mul(0x85eb_ca6b);
    (mixed ^ mixed >> 13).wrapping_mul(0xc2b2_ae35) ^ mixed >> 16
}

/// A lane's address, as `ds_permute_b32` reads it, of another lane of its
/// own half.
fn address_in_half(reg: usize, lane: usize) -> u32 {
    let half = lane - lane % HALF_LANES;
    ((half + (lane * 7 + reg) % HALF_LANES) * 4) as u32
}

/// v2 names the first lane of the lane's half, so every active lane of a
/// half sends there (`ds_permute_b32 v1, v2, v0`); other registers count.
fn one_receiver(reg: usize, lane: usize) -> u32 {
    if reg == 2 {
        address_in_half(0, lane - lane % HALF_LANES)
    } else {
        (100 * reg + lane) as u32
    }
}

/// What a world's registers hold: a value for SGPR or VGPR `reg` (and
/// `lane`).
type Fill = fn(usize, usize) -> u32;

/// The waves each program starts from: EXEC, VCC, SCC and a fill. They
/// cover no lane, one half, every lane and scattered lanes, with small
/// counted values, the edges, in-half lane addresses, noise, many senders
/// to one lane, floats at the edges of the half floats, and the triples
/// float arithmetic is checked on.
const WORLDS: &[(u64, u64, bool, Fill)] = &[
    (u64::MAX, 0xaaaa_aaaa_5555_5555, false, |reg, lane| {
        (100 * reg + lane) as u32
    }),
    (0, 0, true, |reg, lane| (100 * reg + lane) as u32),
    (0x0000_0000_ffff_ffff, u64::MAX, true, |reg, lane| {
        EDGES[(reg + lane) % EDGES.len()]
    }),
    (
        0xaaaa_5555_0f0f_3c3c,
        0x0123_4567_89ab_cdef,
        false,
        |reg, lane| EDGES[(reg * 5 + lane * 7) % EDGES.len()],
    ),
    (u64::MAX, 0, true, address_in_half),
    (0x8000_0001_f00f_0180, 1 << 40, false, address_in_half),
    (
        0xffff_ffff_0000_0000,
        0xdead_beef_0bad_f00d,
        false,
        |reg, lane| scrambled((reg * LANES + lane) as u32),
    ),
    (u64::MAX, 0x0f0f_0f0f_f0f0_f0f0, true, |reg, lane| {
        scrambled(!((reg * LANES + lane) as u32))
    }),
    (0xaaaa_5555_0f0f_3c3c, 0, false, one_receiver),
    (u64::MAX, 0, false, |reg, lane| {
        FLOATS[(reg * 5 + lane * 7) % FLOATS.len()]
    }),
    // Float triples: the cases every sum and product runs, then normals
    // from a seed with exponents apart, close together, anywhere, and
    // inside the normal half floats. The second and the last are pixel
    // worlds whose attributes pack whole.
    (u64::MAX, 0, true, float_triple),
    (u64::MAX, 0x5555_5555_aaaa_aaaa, false, |reg, lane| {
        float_noise(40, reg, lane)
    }),
    (u64::MAX, 0, false, |reg, lane| float_noise(2, reg, lane)),
    (0xffff_0000_ffff_ffff, 0, true, |reg, lane| {
        float_noise(253, reg, lane)
    }),
    (u64::MAX, 0, false, |reg, lane| float_noise(20, reg, lane)),
    // The float edges, seven a world.
    (u64::MAX, 0, false, |reg, lane| float_edge(0, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(1, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(2, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(3, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(4, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(5, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(6, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(7, reg, lane)),
    (u64::MAX, 0, false, |reg, lane| float_edge(8, reg, lane)),
];

/// The first world of float triples, and of float edges.
pub const TRIPLES_WORLD: usize = 10;
pub const FIRST_EDGE_WORLD: usize = WORLDS.len() - EDGE_WORLDS;

/// The memory every world is given: 256 dwords from an address whose low
/// dword carries 0x100 bytes in, as the descriptor programs of [`FLOWS`]
/// name it.
pub fn memory() -> Memory {
    Memory {
        base: 0x1_ffff_ff00,
        dwords: (0..256).map(scrambled).collect(),
    }
}

/// The attribute channels the worlds give values: the ones the
/// interpreter's tests read but attr0.y, which reads as never set.
const ATTRIBUTES: [(u8, u8); 2] = [(0, 0), (1, 1)];
/// The fill registers a parameter's channels take, past the VGPRs'.
const ATTRIBUTE_REGS: usize = 8;

/// The waves of [`WORLDS`].
pub fn worlds() -> Vec<Wave64> {
    WORLDS
        .iter()
        .enumerate()
        .map(|(index, (exec, vcc, scc, fill))| {
            let mut wave = Wave64::new();
            (wave.exec, wave.vcc, wave.scc) = (*exec, *vcc, *scc);
            wave.m0 = fill(SGPRS, 0);
            // Every other world is a pixel shader's wave that has copied
            // its primitive mask to M0; the rest have another mask there.
            wave.prim_mask = wave.m0 ^ (index % 2) as u32;
            wave.memory = memory();
            // Each parameter of a channel its own value: P0, then the
            // differences P10 and P20 the interpolations read.
            for (attr, chan) in ATTRIBUTES {
                for (place, param) in [Param::P0, Param::P10, Param::P20].into_iter().enumerate() {
                    let reg = VGPRS + usize::from(attr * 4 + chan) + place * ATTRIBUTE_REGS;
                    for lane in 0..LANES {
                        wave.set_attribute_param(attr, chan, param, lane, fill(reg, lane));
                    }
                }
            }
            for (reg, sgpr) in wave.sgprs.iter_mut().enumerate() {
                // No lane of its own: an SGPR takes the value of a lane
                // that differs by register.
                *sgpr = fill(reg, reg % LANES);
            }
            for reg in 0..VGPRS {
                for lane in 0..LANES {
                    wave.set_vgpr(reg as u8, lane, fill(reg, lane));
                }
            }
            wave
        })
        .collect()
}

/// The [`worlds`] as waves of size `wave`: those of 32 lanes launch the low
/// half of each, and keep both halves of its VCC, whose upper one is then
/// a register of its own.
pub fn worlds_of(wave: Wave) -> Vec<Wave64> {
    let mut worlds = worlds();
    for world in &mut worlds {
        (world.wave, world.launched) = (wave, wave.lanes());
        world.exec &= u64::MAX >> (LANES - wave.lanes());
    }
    worlds
}

/// The lanes of each world that are also run alone, as a draw runs a
/// vertex or a pixel: the ends of both halves and lanes between, active in
/// some worlds and not in others.
pub const ALONE: [usize; 7] = [0, 2, 9, 31, 32, 47, 63];

/// Each lane of [`ALONE`] of each world as a wave of its own.
pub fn lone_worlds() -> Vec<Wave64> {
    lone_worlds_of(Wave::Wave64)
}

/// [`lone_worlds`] of the worlds in waves of `wave`: a lane past such a
/// wave is one not active.
pub fn lone_worlds_of(wave: Wave) -> Vec<Wave64> {
    let worlds = worlds_of(wave);
    let lanes = worlds
        .iter()
        .flat_map(|world| ALONE.map(|lane| world.alone(lane)));
    lanes.collect()
}

/// Whether `program`, run from dword 0 until a word does not decode, has
/// an instruction that `is`.
fn has(program: &[u32], is: impl Fn(&Instruction) -> bool) -> bool {
    let mut at = 0;
    while let Ok((inst, dwords)) = decode_wave(program, at, Wave::Wave64) {
        if is(&inst) {
            return true;
        }
        at += dwords;
    }
    false
}

/// Whether `program` has an instruction a wave given writable memory runs
/// or refuses otherwise than one whose memory is read-only: a store, an
/// atomic, `s_barrier`.
fn writes(program: &[u32]) -> bool {
    has(program, |inst| {
        Wave64::writable_refusal(inst) != Wave64::refusal(inst)
    })
}

/// The programs of [`programs`] a compute program's lowering
/// ([`lower_compute_sized`]) runs otherwise than the other forms.
pub fn writing_programs() -> Vec<Vec<u32>> {
    programs().into_iter().filter(|p| writes(p)).collect()
}

/// The worlds as a compute program's waves of size `wave`:
/// [`worlds_of`] given writable memory.
pub fn writable_worlds(wave: Wave) -> Vec<Wave64> {
    let mut worlds = worlds_of(wave);
    for world in &mut worlds {
        world.writable = true;
    }
    worlds
}

/// How the interpreter ends each of [`writing_programs`] on each writable
/// world: at the end, or the refusal it stops for; and how many runs had
/// the lane order decide a result. What the check compares the shader
/// with.
pub fn writing_outcomes() -> (Vec<Result<(), Refusal>>, u64) {
    let mut outcomes = Vec::new();
    let mut chosen = 0;
    for program in writing_programs() {
        for mut wave in writable_worlds(Wave::Wave64) {
            outcomes.push(match interpreted(&mut wave, &program, None) {
                Ok(_) => Ok(()),
                Err(Error::Refused { refusal, .. }) => Err(refusal),
                Err(other) => panic!("{other}"),
            });
            chosen += u64::from(wave.lane_order_chosen != 0);
        }
    }
    (outcomes, chosen)
}

/// A writing shader runner: runs a shader on one wave's state, with the
/// memory image and the launch block given, the image bound writable,
/// and gives the state and the image back.
#[cfg_attr(not(windows), allow(dead_code))]
pub trait RunWriting: FnMut(&Lowered, &[u32], &[u32], &[u32]) -> (Vec<u32>, Vec<u32>) {}
impl<F: FnMut(&Lowered, &[u32], &[u32], &[u32]) -> (Vec<u32>, Vec<u32>)> RunWriting for F {}

/// Runs each of `programs` lowered as a compute program of waves of size
/// `wave` ([`lower_compute_sized`]) on each writable world, as
/// [`check_written`] does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_writing(programs: &[Vec<u32>], wave: Wave, mut run: impl RunWriting) {
    for program in programs {
        let lowered = lower_compute_sized(program, wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        let name = format!("{program:#x?}");
        check_written(&lowered, program, writable_worlds(wave), &name, &mut run);
    }
}

/// Runs `lowered` on each of `worlds` alone with its own copy of the memory,
/// and compares the wave as [`check_all`] does and the memory dword for dword
/// with the interpreter's after `program`, called `name`.
fn check_written(
    lowered: &Lowered,
    program: &[u32],
    worlds: Vec<Wave64>,
    name: &str,
    run: &mut impl RunWriting,
) {
    let memory = memory();
    let (image, region) = (memory_image(&memory), Region::of(&memory));
    for (index, world) in worlds.into_iter().enumerate() {
        let mut written = Vec::new();
        let mut alone = |lowered: &Lowered, before: &[u32], image: &[u32], launch: &[u32], _| {
            let (states, memory) = run(lowered, before, image, launch);
            written = memory;
            states
        };
        let given = std::slice::from_ref(&world);
        check(lowered, program, given, &image, region, None, &mut alone);
        let mut expected = world;
        let _ = interpreted(&mut expected, program, None);
        let want = expected.memory.dwords;
        assert_eq!(written, want, "{name}, world {index}: memory");
    }
}

/// `s_swappc_b64 s[4:5], s[4:5]`: the call a fetching vertex program
/// starts with.
const CALL: u32 = 0xbe84_2104;
/// `v_mov_b32_e32 v20, v4`: a read of the first input behind the call.
const READ_V4: u32 = 0x7e28_0304;
/// The fetching programs: the call alone, and the call with a read behind
/// it, which the lowering reaches only past the fetch.
pub const FETCH_PROGRAMS: [&[u32]; 2] = [&[CALL, ENDPGM], &[CALL, READ_V4, ENDPGM]];

/// The vertex the launch map gives the index of (docs/shader-draw-form.md
/// §4), which the lowered fetch reads.
const VERTEX_INDEX: u8 = 0;
/// The test vertex: three floats at 0 to v4-v6, four normalised (or
/// unsigned) bytes at 12 to v8-v11, and two floats at 16 to v12-v13 or four
/// half floats there to v12-v15: each way the fetch reads a component
/// (design vertex-fetch.md F5).
const STRIDE: u32 = 24;
/// The vertices of each test buffer.
const VERTICES: u32 = 8;
/// Vertices of the second buffer inside the memory: those past are not
/// given.
const GIVEN_VERTICES: u64 = 2;
/// The stride of a second buffer: of it, the colour alone, at [`COLOUR1`].
const STRIDE1: u32 = 12;
const COLOUR1: u32 = 8;

/// The fetches: every component used, and some unused; the bytes normalised
/// and the last input floats in the first, the bytes unsigned and the last
/// input half floats in the second; and the first with its colour in a second
/// buffer.
pub fn fetches() -> Vec<Fetch> {
    let input = |first_vgpr, used, format, offset| Input {
        first_vgpr,
        used,
        format,
        offset,
        buffer: 0,
    };
    let fetch = |position, colour, coordinate, coordinates| Fetch {
        inputs: vec![
            input(4, position, Format::Float32 { components: 3 }, 0),
            input(8, 0b1111, colour, 3 * FLOAT_BYTES),
            input(12, coordinate, coordinates, 4 * FLOAT_BYTES),
        ],
        vertex_id: true,
        instance_id: false,
    };
    // Few fetches: each is compiled and run on WARP for every program,
    // buffer and form, which is most of the Windows CI time.
    let floats = Format::Float32 { components: 2 };
    let of_one = fetch(0b111, Format::Unorm8x4, 0b11, floats);
    let mut of_two = of_one.clone();
    (of_two.inputs[1].offset, of_two.inputs[1].buffer) = (COLOUR1, 1);
    vec![
        of_one,
        fetch(0b101, Format::Uint8x4, 0b1101, Format::Float16x4),
        of_two,
    ]
}

/// What each run of `fetch` reads: one of [`buffers`], and for a fetch of two
/// the first beside another that has as many vertices, one that has fewer and
/// one that is not all given, and a shorter one beside the whole second.
fn fetched(fetch: &Fetch) -> Vec<Vec<Buffer>> {
    let [across, past] = buffers();
    if fetch.buffers() == 1 {
        return vec![vec![across], vec![past]];
    }
    let of =
        |at: u64, vertices, stride| Buffer::checked(at, vertices * stride, stride, stride).unwrap();
    let memory = memory();
    let end = memory.base + memory.dwords.len() as u64 * DWORD_BYTES;
    let given = |vertices| of(memory.base, vertices, STRIDE1);
    let part = of(end - GIVEN_VERTICES * u64::from(STRIDE1), VERTICES, STRIDE1);
    let short = of(across.address(), VERTICES - 1, STRIDE);
    vec![
        vec![across, given(VERTICES)],
        vec![across, given(VERTICES - 1)],
        vec![across, part],
        vec![short, given(VERTICES)],
    ]
}

/// The buffers: one inside the memory whose vertex 2 starts at the 32-bit
/// carry of the address (the memory's 0x100th byte), and one whose
/// vertices from [`GIVEN_VERTICES`] on are past the memory.
fn buffers() -> [Buffer; 2] {
    const CARRY: u64 = 0x100;
    let memory = memory();
    let (base, stride) = (memory.base, u64::from(STRIDE));
    let end = base + memory.dwords.len() as u64 * DWORD_BYTES;
    let size = VERTICES * STRIDE;
    let across = base + CARRY - 2 * stride;
    let past = end - GIVEN_VERTICES * stride;
    [across, past].map(|address| Buffer::checked(address, size, STRIDE, STRIDE).unwrap())
}

/// The worlds as fetching vertex waves: each lane's v0 its vertex index,
/// all in range or, in the second set, some past the last vertex.
fn fetch_worlds() -> Vec<Wave64> {
    let mut waves = Vec::new();
    for spread in [VERTICES, VERTICES + 1] {
        for mut wave in worlds() {
            for lane in 0..LANES {
                wave.set_vgpr(VERTEX_INDEX, lane, lane as u32 % spread);
            }
            waves.push(wave);
        }
    }
    waves
}

/// The interpreter's run of `program` on `wave`, with `fetching` when the
/// wave is given a fetch: the buffers and each lane's v0 as its vertex
/// index.
pub fn interpreted(
    wave: &mut Wave64,
    program: &[u32],
    fetching: Option<(&Fetch, &[Buffer])>,
) -> Result<u64, Error> {
    let Some((fetch, buffers)) = fetching else {
        return wave.run(program, u64::from(STEP_LIMIT));
    };
    let vertex_indices = std::array::from_fn(|lane| wave.vgpr(VERTEX_INDEX, lane));
    let fetching = Fetching {
        fetch,
        buffers,
        vertex_indices,
    };
    let code = Code::new(program, Vec::new(), Some(fetching)).unwrap();
    wave.run_code(&code, u64::from(STEP_LIMIT))
}

/// How the interpreter ends each fetching program with each fetch and
/// its buffers on each fetching world, whole: at the end, or the refusal it
/// stops for. What the check compares the shader with.
pub fn fetch_outcomes() -> Vec<Result<(), Refusal>> {
    let mut outcomes = Vec::new();
    for program in FETCH_PROGRAMS {
        for fetch in &fetches() {
            for buffers in fetched(fetch) {
                for mut wave in fetch_worlds() {
                    outcomes.push(
                        match interpreted(&mut wave, program, Some((fetch, &buffers))) {
                            Ok(_) => Ok(()),
                            Err(Error::Refused { refusal, .. }) => Err(refusal),
                            Err(other) => panic!("{other}"),
                        },
                    );
                }
            }
        }
    }
    outcomes
}

/// `s_wqm_b64 exec, exec`: a pixel's wave widened to its lanes' quads.
const WQM: u32 = 0xbefe_0a7e;
/// `v_mov_b32_e32 v1, 7`.
const MOV_V1_7: u32 = 0x7e02_0287;

/// The programs of a pixel's helper lanes (docs/shader-draw-form.md
/// §11.8 steps 2 and 5), each run in a pixel's wave of one lane
/// ([`pixel_worlds`]).
pub const HELPER_PROGRAMS: [&[u32]; 10] = [
    // s_wqm, then a lane instruction: it runs on the held lane only.
    &[WQM, MOV_V1_7, ENDPGM],
    // s_mov_b64 exec, -1, then one: LANE_NOT_LAUNCHED.
    &[0xbefe_04c1, MOV_V1_7, ENDPGM],
    // v_cmp_lt_u32_e32 vcc, 3, v0 under helpers: HELPER_MASK.
    &[WQM, 0x7d82_0083, ENDPGM],
    // v_add_co_u32 v4, vcc, v0, v2 under helpers: HELPER_MASK.
    &[WQM, 0xd70f_6a04, 0x0002_0500, ENDPGM],
    // s_mov_b64 exec, 2 (a helper alone), v_readfirstlane_b32 s2, v0:
    // HELPER_FIRST.
    &[0xbefe_0482, 0x7e04_0500, ENDPGM],
    // v_readfirstlane_b32 exec_lo, v0 from the held lane under helpers:
    // HELPER_MASK, as the helpers put back would overwrite its write.
    &[WQM, 0x7efc_0500, ENDPGM],
    // buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 offen: HELPER_STORE.
    &[WQM, 0xe078_1000, 0x8000_0401, ENDPGM],
    // exp pos0 v1, v2, v3, v0 done: the held lane's export.
    &[WQM, 0xf800_08cf, 0x0003_0201, ENDPGM],
    // A DPP move: still CROSSES_UNLAUNCHED.
    &[WQM, 0x7e02_02fa, 0xff00_1b00, ENDPGM],
    // A pixel's shape: s_mov_b64 s[4:5], exec; s_wqm; s_mov_b32 m0, s2;
    // v_interp_mov_f32_e32 v2, p0, attr0.x; s_and_b64 exec, exec,
    // s[4:5]; exp mrt1 v1, off, v2, off.
    &[
        0xbe84_047e,
        WQM,
        0xbefc_0302,
        0xc80a_0002,
        0x87fe_047e,
        0xf800_0015,
        0x0002_0001,
        ENDPGM,
    ],
];

/// Each scalar instruction of [`HELPER_PROGRAMS`], of the programs of
/// [`quad`] and of a draw's pixels that takes the whole of EXEC or a mask,
/// and the one of waves of 32 lanes that does.
const NARROWED: [(u32, u32); 8] = [
    (WQM, 0xbefe_097e),         // s_wqm_b32 exec_lo, exec_lo
    (0xbefe_04c1, 0xbefe_03c1), // s_mov_b32 exec_lo, -1
    (0xbefe_0482, 0xbefe_0382), // s_mov_b32 exec_lo, 2
    (0xbe84_047e, 0xbe84_037e), // s_mov_b32 s4, exec_lo
    (0xbe94_047e, 0xbe94_037e), // s_mov_b32 s20, exec_lo
    (0x87fe_047e, 0x877e_047e), // s_and_b32 exec_lo, exec_lo, s4
    (0x87fe_147e, 0x877e_147e), // s_and_b32 exec_lo, exec_lo, s20
    (0xbe80_107e, 0xbe80_0f7e), // s_bcnt1_i32_b32 s0, exec_lo
];

/// `program`, of waves of 64 lanes, as one of waves of `wave`
/// ([`NARROWED`]).
pub fn program_of(program: &[u32], wave: Wave) -> Vec<u32> {
    let narrowed = |word: &u32| {
        let pair = NARROWED.iter().find(|(wide, _)| wide == word);
        pair.map_or(*word, |(_, narrow)| *narrow)
    };
    match wave {
        Wave::Wave32 => program.iter().map(narrowed).collect(),
        Wave::Wave64 => program.to_vec(),
    }
}

/// [`HELPER_PROGRAMS`] as programs of waves of `wave`.
pub fn helper_programs(wave: Wave) -> Vec<Vec<u32>> {
    let programs = HELPER_PROGRAMS.iter();
    programs.map(|program| program_of(program, wave)).collect()
}

/// Each lane of [`ALONE`] of each world of waves of `wave` as a pixel's
/// wave of its own (`Wave64::pixel_quads`), with helper lanes in its quad.
pub fn pixel_worlds(wave: Wave) -> Vec<Wave64> {
    let worlds = worlds_of(wave).into_iter().map(|mut world| {
        world.pixel_quads = true;
        world
    });
    worlds
        .flat_map(|world| ALONE.map(|lane| world.alone(lane)))
        .collect()
}

/// How a pixel's lane, and its quad, are lowered, in a wave of 64 lanes.
pub const QUADS_LAUNCH: LaneLaunch = LaneLaunch {
    wave: Wave::Wave64,
    pixel_quads: true,
    barycentrics: None,
    wide: false,
    learns: false,
    stores: false,
    vgprs: VGPRS,
};

/// How each of `programs` ends on each of `worlds` on the interpreter: run
/// whole, or the refusal it stops with.
pub fn outcomes(programs: &[Vec<u32>], worlds: &[Wave64]) -> Vec<Result<(), Refusal>> {
    let mut outcomes = Vec::new();
    for program in programs {
        for world in worlds {
            outcomes.push(match interpreted(&mut world.clone(), program, None) {
                Ok(_) => Ok(()),
                Err(Error::Refused { refusal, .. }) => Err(refusal),
                Err(other) => panic!("{other}"),
            });
        }
    }
    outcomes
}

/// Runs each of [`helper_programs`] on every pixel world, on the
/// interpreter and lowered for a pixel's lane
/// ([`lower_lane_with`]), and compares them as [`check_all`] does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_helpers(wave: Wave, run: impl Run) {
    let programs = helper_programs(wave);
    check_pixels(&programs, lower_lane_with, &pixel_worlds(wave), run);
}

/// How a program is lowered for a pixel: its lane, or its quad.
type LowerPixel = fn(&[u32], u32, LaneLaunch) -> Lowered;

/// Runs each of `programs` on the pixel `worlds`, all waves of one size, on
/// the interpreter and lowered by `lower`, and compares them as
/// [`check_all`] does.
#[cfg_attr(not(windows), allow(dead_code))]
fn check_pixels(programs: &[Vec<u32>], lower: LowerPixel, worlds: &[Wave64], mut run: impl Run) {
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    let launch = LaneLaunch {
        wave: worlds[0].wave,
        ..QUADS_LAUNCH
    };
    for program in programs {
        let lowered = lower(program, STEP_LIMIT, launch);
        check(&lowered, program, worlds, &image, region, None, &mut run);
    }
}

/// `v_sin_f32_e32 v1, v0` and `v_cos_f32_e32 v2, v0`.
#[cfg_attr(not(windows), allow(dead_code))]
const SINE_AND_COSINE: [u32; 3] = [0x7e02_6b00, 0x7e04_6d00, ENDPGM];

/// Values in turns, whose sine and cosine no lane stops at: each eighth of
/// the first four turns and of the 64th, and the floats beside it (the last
/// is where whole turns kept would wrap a dword), then two scrambled
/// fractions of each normal exponent, and sixteen of those from `2^-27` to
/// `2^25`, all of both signs.
#[cfg_attr(not(windows), allow(dead_code))]
fn turns() -> Vec<u32> {
    let eighths = (1..=32u16).chain(504..=512).flat_map(|eighth| {
        let bits = (f32::from(eighth) / 8.0).to_bits();
        [bits - 1, bits, bits + 1]
    });
    let scattered = (1..=254u32).flat_map(|field| {
        let count = if (100..=152).contains(&field) { 16 } else { 2 };
        (0..count).map(move |i| field << 23 | scrambled(field * 16 + i) >> 9)
    });
    let values = eighths.chain(scattered);
    values.flat_map(|bits| [bits, bits | 1 << 31]).collect()
}

/// Values the sine and the cosine give a fixed result, or stop at: both
/// zeros, both infinities, a NaN and a denormal.
#[cfg_attr(not(windows), allow(dead_code))]
const SPECIAL_TURNS: [u32; 6] = [0, 1 << 31, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 1];

/// Runs the sine and the cosine of [`turns`], a lane each, and of each of
/// [`SPECIAL_TURNS`], a wave each, on the interpreter and as a lowered
/// shader, and compares them as [`check_all`] does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_turns(mut run: impl Run) {
    let program = &SINE_AND_COSINE;
    let wave = |values: &[u32]| {
        let mut wave = Wave64::new();
        wave.exec = u64::MAX >> (LANES - values.len());
        wave.memory = memory();
        for (lane, value) in values.iter().enumerate() {
            wave.set_vgpr(0, lane, *value);
        }
        wave
    };
    let mut waves: Vec<Wave64> = turns().chunks(LANES).map(wave).collect();
    for wave in &waves {
        assert!(wave.clone().run(program, u64::from(STEP_LIMIT)).is_ok());
    }
    waves.extend(SPECIAL_TURNS.map(|value| wave(&[value])));
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    let whole = lower(program, STEP_LIMIT);
    check(&whole, program, &waves, &image, region, None, &mut run);
}

/// A shader runner: runs a shader on the waves whose states are given end
/// to end, one thread a wave, with the memory image and the launch block
/// given, and gives the states back.
// Only the WARP test has something to run a shader on.
#[cfg_attr(not(windows), allow(dead_code))]
pub trait Run: FnMut(&Lowered, &[u32], &[u32], &[u32], usize) -> Vec<u32> {}
impl<F: FnMut(&Lowered, &[u32], &[u32], &[u32], usize) -> Vec<u32>> Run for F {}

/// Runs each of `programs` on every world, on the interpreter and as a
/// lowered shader, and compares all a wave holds and how its run ended: the
/// whole waves in the wave form, then lanes alone in the form of one lane.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_all(programs: &[Vec<u32>], mut run: impl Run) {
    let (whole, alone) = (worlds(), lone_worlds());
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    for program in programs {
        let wave_form = lower(program, STEP_LIMIT);
        check(&wave_form, program, &whole, &image, region, None, &mut run);
        let lane_form = lower_lane(program, STEP_LIMIT);
        check(&lane_form, program, &alone, &image, region, None, &mut run);
    }
}

/// As [`check_all`], of waves of 32 lanes ([`worlds_of`]), and lanes
/// alone of them.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_narrow(programs: &[Vec<u32>], mut run: impl Run) {
    let whole = worlds_of(Wave::Wave32);
    let alone = lone_worlds_of(Wave::Wave32);
    let lane = LaneLaunch {
        wave: Wave::Wave32,
        ..LaneLaunch::default()
    };
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    for program in programs {
        let wave_form = lower_sized(program, Wave::Wave32, STEP_LIMIT);
        check(&wave_form, program, &whole, &image, region, None, &mut run);
        let lane_form = lower_lane_with(program, STEP_LIMIT, lane);
        check(&lane_form, program, &alone, &image, region, None, &mut run);
    }
}

/// Runs every fetching program with every fetch and its buffers on every
/// fetching world, on the interpreter and as a lowered shader, and
/// compares them as [`check_all`] does: the lowered fetch must be
/// bit-equal to the interpreter's (vertex fetch 6b).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_fetching(mut run: impl Run) {
    let whole = fetch_worlds();
    // With each lane alone, one with lane 1 active too, which it was not
    // launched with: the fetch refuses it as a lane instruction does.
    let alone: Vec<Wave64> = whole
        .iter()
        .flat_map(|world| {
            let mut wide = world.alone(0);
            wide.exec |= 1 << 1;
            ALONE
                .map(|lane| world.alone(lane))
                .into_iter()
                .chain([wide])
        })
        .collect();
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    for program in FETCH_PROGRAMS {
        for fetch in &fetches() {
            for buffers in fetched(fetch) {
                let fetching = Some((fetch, &buffers[..]));
                let wave_form = lower_fetching(program, STEP_LIMIT, fetch);
                check(
                    &wave_form, program, &whole, &image, region, fetching, &mut run,
                );
                let lane_form = lower_lane_fetching(program, STEP_LIMIT, fetch, false);
                check(
                    &lane_form, program, &alone, &image, region, fetching, &mut run,
                );
            }
        }
    }
}

/// Runs `program`, lowered as `lowered`, on `worlds` both ways and
/// compares them; with `fetching`, its fetch from those buffers. The worlds
/// are given the first's images, and wide ones, which store or fetch from
/// several, their memory to write.
#[cfg_attr(not(windows), allow(dead_code))]
fn check(
    lowered: &Lowered,
    program: &[u32],
    worlds: &[Wave64],
    image: &[u32],
    region: Region,
    fetching: Option<(&Fetch, &[Buffer])>,
    run: &mut impl Run,
) {
    let before: Vec<u32> = worlds
        .iter()
        .flat_map(|world| lowered.layout.store(world))
        .collect();
    // The compute entry reads only the block's tail: the region's header,
    // the buffers' and the images'.
    let buffers = fetching.map_or(&[][..], |(_, buffers)| buffers);
    let regions = [region, Region::NONE];
    let (layout, head) = (&lowered.layout, Wave64::new());
    let mut launch = layout.launch(&head, regions, buffers.first());
    if lowered.memory_regions() == COMPUTE_REGIONS {
        launch = layout.wide_launch(&head, &[region], 1, buffers, 0);
        give_written(&mut launch, 0);
    }
    let images = image::named(lowered, &worlds[0]);
    let images: Vec<_> = images.iter().map(|image| image.map(|i| i.t)).collect();
    give_images(&mut launch, 1, &images, &[]);
    let after = run(lowered, &before, image, &launch, worlds.len());
    assert_eq!(after.len(), before.len(), "{program:#x?}: states back");

    let tally = HatchTally::new();
    let mut stopped = 0;
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    for (index, (world, state)) in worlds.iter().zip(states).enumerate() {
        let mut expected = world.clone();
        let ran = interpreted(&mut expected, program, fetching).map_err(Stop::Program);
        stopped += u64::from(ran.is_err());
        let mut shader = world.clone();
        lowered.layout.load(state, &mut shader);
        let held = lowered.layout.lanes();
        let at = format!("{program:#x?}, {held} lanes, world {index}");
        assert_eq!(lowered.outcome(state, &tally), ran, "{at}: outcome");
        assert_eq!(shader.sgprs, expected.sgprs, "{at}: SGPRs");
        assert_eq!(shader.vcc, expected.vcc, "{at}: VCC");
        assert_eq!(shader.exec, expected.exec, "{at}: EXEC");
        assert_eq!(shader.m0, expected.m0, "{at}: M0");
        assert_eq!(shader.alloc, expected.alloc, "{at}: allocation request");
        assert_eq!(shader.scc, expected.scc, "{at}: SCC");
        assert_eq!(
            shader.half_toward_zero, expected.half_toward_zero,
            "{at}: half-float rounding"
        );
        assert_eq!(shader.exports, expected.exports, "{at}: exports");
        for reg in 0..=u8::MAX {
            for lane in 0..LANES {
                assert_eq!(
                    shader.vgpr(reg, lane),
                    expected.vgpr(reg, lane),
                    "{at}: v{reg} lane {lane}"
                );
            }
        }
    }
    assert_eq!(
        tally.get(Hatch::ShaderStopped),
        stopped,
        "{program:#x?}: every stopped wave is counted"
    );
    let approximate = if lowered.approximations().is_empty() {
        0
    } else {
        worlds.len() as u64
    };
    assert_eq!(
        tally.get(Hatch::ShaderApproximate),
        approximate,
        "{program:#x?}: every wave of a shader that rounds or stands in is counted"
    );
}
