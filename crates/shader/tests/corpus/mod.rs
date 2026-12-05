//! The programs and waves the lowered shaders are checked with, and the
//! check: a shader must leave every wave as `anaconda-wave` leaves it.
//!
//! The instructions are the ones the interpreter's own tests run, read
//! from that file's source so the two stay one list: every opcode the
//! interpreter runs, every modifier, and every word it refuses.

use anaconda_measure::{Hatch, HatchTally};
use anaconda_shader::{lower, lower_lane, memory_image, Lowered, Region, Stop};
use anaconda_wave::memory::Memory;
use anaconda_wave::{Wave64, HALF_LANES, LANES, SGPRS, VGPRS};

/// The interpreter's tests: each `&[0x...]` in them is one instruction.
const INTERPRETER_TESTS: &str = include_str!("../../../wave/src/tests.rs");
/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// More steps than any program here takes, but the one that never ends.
pub const STEP_LIMIT: u32 = 100;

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
    // Cross-lane moves onto their own source, v0: ds_swizzle_b32,
    // ds_bpermute_b32, ds_permute_b32, DPP8 and v_permlane16_b32.
    &[0xd8d4_401f, 0x0000_0000, ENDPGM],
    &[0xdacc_0000, 0x0000_0002, ENDPGM],
    &[0xdac8_0000, 0x0000_0002, ENDPGM],
    &[0x7e00_02ea, 0x0539_7700, ENDPGM],
    &[0xd777_0000, 0x0004_0100, ENDPGM],
    PIXEL_SHAPE,
    // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8) of 0xf0, which keeps
    // single floats nearest even, then v_add_f32_e32 v1, v0, v2, which
    // rounds; then of 0xf3, toward zero, which stops before the sum.
    &[0xba80_3801, 0x0000_00f0, 0x0602_0500, ENDPGM],
    &[0xba80_3801, 0x0000_00f3, 0x0602_0500, ENDPGM],
    // The same write of 0x00, which flushes denormals, then
    // v_cvt_pkrtz_f16_f32_e32 v1, v0, v2, which stops on a value not
    // zero below the smallest normal half float, as without the write.
    &[0xba80_3801, 0x0000_0000, 0x5e02_0500, ENDPGM],
    // s_mov_b64 exec, -1, then a lane instruction: v_mov_b32 v1, 7, and
    // one the interpreter refuses whatever a wave holds (v_exp_f32 v0,
    // v1). A wave launched with one lane stops at either for the lanes
    // that were not launched.
    &[0xbefe_04c1, 0x7e02_0287, ENDPGM],
    &[0xbefe_04c1, 0x7e00_4b01, ENDPGM],
    // A target exported twice, and a position after the done one: exp
    // param0 v4, v5, v6, v7 twice; exp pos0 v1, v2, v3, v0 done then exp
    // pos1 v0, v0, v0, v0 done.
    &[0xf800_020f, 0x0706_0504, 0xf800_020f, 0x0706_0504, ENDPGM],
    &[0xf800_08cf, 0x0003_0201, 0xf800_08df, 0x0000_0000, ENDPGM],
    // v_cmpx narrows EXEC, then exp pos0: the lanes left export.
    &[0x7da8_00a0, 0xf800_08cf, 0x0003_0201, ENDPGM],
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
    // changed.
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
    // 64-bit results onto their own sources: s_and_b64 s[4:5], s[4:5],
    // s[6:7]; s_lshl_b64 s[6:7], s[6:7], s2; s_not_b64 s[8:9], s[8:9].
    &[0x8784_0604, 0x8f86_0206, 0xbe88_0808, ENDPGM],
];

/// Every program: each instruction of the interpreter's tests followed by
/// `s_endpgm`, then [`FLOWS`].
pub fn programs() -> Vec<Vec<u32>> {
    let mut programs: Vec<Vec<u32>> = INTERPRETER_TESTS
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
    programs.extend(FLOWS.iter().map(|flow| flow.to_vec()));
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
/// smallest normal half float, which below it stop a pack.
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
fn memory() -> Memory {
    Memory {
        base: 0x1_ffff_ff00,
        dwords: (0..256).map(scrambled).collect(),
    }
}

/// The attribute channels the worlds give values: the ones the
/// interpreter's tests read but attr0.y, which reads as never set.
const ATTRIBUTES: [(u8, u8); 2] = [(0, 0), (1, 1)];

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
            for (attr, chan) in ATTRIBUTES {
                for lane in 0..LANES {
                    let value = fill(VGPRS + usize::from(attr * 4 + chan), lane);
                    wave.set_attribute(attr, chan, lane, value);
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

/// The lanes of each world that are also run alone, as a draw runs a
/// vertex or a pixel: the ends of both halves and lanes between, active in
/// some worlds and not in others.
pub const ALONE: [usize; 7] = [0, 2, 9, 31, 32, 47, 63];

/// Each lane of [`ALONE`] of each world as a wave of its own.
pub fn lone_worlds() -> Vec<Wave64> {
    let worlds = worlds();
    let lanes = worlds
        .iter()
        .flat_map(|world| ALONE.map(|lane| world.alone(lane)));
    lanes.collect()
}

/// A shader runner: runs a shader on the waves whose states are given end
/// to end, one thread a wave, with the memory image and the launch block
/// given, and gives the states back.
// Only the WARP test has something to run a shader on.
#[cfg_attr(not(windows), allow(dead_code))]
pub trait Run: FnMut(&Lowered, &[u32], &[u32], &[u32], usize) -> Vec<u32> {}
impl<F: FnMut(&Lowered, &[u32], &[u32], &[u32], usize) -> Vec<u32>> Run for F {}

/// Runs every program on every world, on the interpreter and as a lowered
/// shader, and compares all a wave holds and how its run ended: the whole
/// waves in the wave form, then lanes alone in the form of one lane.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_all(mut run: impl Run) {
    let (whole, alone) = (worlds(), lone_worlds());
    let memory = memory();
    let image = memory_image(&memory);
    let region = Region::of(&memory);
    for program in programs() {
        let wave_form = lower(&program, STEP_LIMIT);
        check(&wave_form, &program, &whole, &image, region, &mut run);
        let lane_form = lower_lane(&program, STEP_LIMIT);
        check(&lane_form, &program, &alone, &image, region, &mut run);
    }
}

/// Runs `program`, lowered as `lowered`, on `worlds` both ways and
/// compares them.
#[cfg_attr(not(windows), allow(dead_code))]
fn check(
    lowered: &Lowered,
    program: &[u32],
    worlds: &[Wave64],
    image: &[u32],
    region: Region,
    run: &mut impl Run,
) {
    let before: Vec<u32> = worlds
        .iter()
        .flat_map(|world| lowered.layout.store(world))
        .collect();
    // The compute entry reads only the block's tail, the region's header.
    let launch = lowered.layout.launch(&Wave64::new(), region);
    let after = run(lowered, &before, image, &launch, worlds.len());
    assert_eq!(after.len(), before.len(), "{program:#x?}: states back");

    let tally = HatchTally::new();
    let mut stopped = 0;
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    for (index, (world, state)) in worlds.iter().zip(states).enumerate() {
        let mut expected = world.clone();
        let ran = expected
            .run(program, u64::from(STEP_LIMIT))
            .map_err(Stop::Program);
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
        assert_eq!(shader.scc, expected.scc, "{at}: SCC");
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
