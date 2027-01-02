//! Scalar instructions (SOP1, SOP2, SOPC, SOPK) and program control (SOPP).
//! Scalar state belongs to the wave, so these see a whole lane mask: 64
//! bits, or 32 in a wave of 32 lanes.

use crate::access::{Register, DWORD_BITS, LOW_DWORD};
use crate::vector::{field_mask, signed_product_high};
use crate::{base_name, mesh, store, Flow, Refusal, Wave64, LANES, QUAD_LANES};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Hwreg, Instruction, Operand, Special, Value, Wave, MSG_GS_ALLOC_REQ};

/// What `s_ff*` and `s_flbit*` give when no bit is found: -1.
pub const NOT_FOUND: u64 = LOW_DWORD;

/// The barrier among the waves of a group.
const BARRIER: &str = "s_barrier";

/// One quad's bits in a lane mask.
const QUAD_BITS: u64 = (1 << QUAD_LANES) - 1;

/// What the interpreter gives `s_bfe_u32` of a field 32 or more bits
/// wide: the vendor's reference guide makes the field's mask from a one
/// shifted left by the width, and does not say what a shift of 32 or more
/// leaves (CREDITS.md).
pub const FIELD_WIDTH: Refusal =
    Refusal::Unestablished("a bit field of 32 or more bits extracted from a dword");

/// What the interpreter gives `s_bfe_i32` of a field that runs past bit
/// 31: the vendor's ISA XML says only that the field is sign-extended, so
/// whether its top bit is the field's or bit 31 is not established
/// (CREDITS.md).
pub const SIGNED_FIELD_END: Refusal =
    Refusal::Unestablished("a signed bit field that runs past bit 31");

/// The opcode that multiplies its destination by its immediate, and so
/// reads the destination.
pub const MULTIPLY_CONSTANT: &str = "s_mulk_i32";
/// The opcode that adds its sign-extended immediate to its destination,
/// and so reads the destination; SCC is the sum's signed overflow.
pub const ADD_CONSTANT: &str = "s_addk_i32";
/// The opcode that writes its sign-extended immediate.
pub const MOVE_CONSTANT: &str = "s_movk_i32";
/// How the names of the compares with their immediate start. They read the
/// destination field and write SCC alone.
pub const COMPARE_CONSTANT: &str = "s_cmpk_";
/// The bit field extracts the interpreter runs: unsigned and signed.
pub const EXTRACT_FIELD: &str = "s_bfe_u32";
/// See [`EXTRACT_FIELD`].
pub const EXTRACT_SIGNED_FIELD: &str = "s_bfe_i32";
/// The moves made when SCC is set, of a dword and of two.
pub const CONDITIONAL_MOVE: &str = "s_cmov_b32";
/// See [`CONDITIONAL_MOVE`].
pub const CONDITIONAL_MOVE_64: &str = "s_cmov_b64";
/// The opcodes that clear one bit of their destination, and so read it.
pub const CLEAR_BIT: &str = "s_bitset0_b32";
/// See [`CLEAR_BIT`].
pub const CLEAR_BIT_64: &str = "s_bitset0_b64";
/// The opcodes that set one bit of their destination, and so read it.
pub const SET_BIT: &str = "s_bitset1_b32";
/// See [`SET_BIT`].
pub const SET_BIT_64: &str = "s_bitset1_b64";

/// The bits of `s_bfe_u32`'s second source that hold the field's first
/// bit: 4:0, as the opcode's own entry in the vendor's guide has it. Bit 5
/// is no part of it (CREDITS.md).
pub const FIELD_OFFSET: u32 = DWORD_BITS - 1;
/// Where that source holds the field's width, and the width's bits there.
pub const FIELD_WIDTH_SHIFT: u32 = 16;
/// See [`FIELD_WIDTH_SHIFT`].
pub const FIELD_WIDTH_BITS: u32 = 0x7f;

/// The width of the field `s_bfe_u32`'s second source `field` names.
pub fn field_width(field: u32) -> u32 {
    field >> FIELD_WIDTH_SHIFT & FIELD_WIDTH_BITS
}

/// The field of `data` that `field` names, from bit `field[4:0]` and
/// `field[22:16]` bits wide; `None` for a width of 32 or more
/// ([`FIELD_WIDTH`]). A field that reaches past bit 31 ends there.
pub fn extracted(data: u32, field: u32) -> Option<u32> {
    let mask = 1u32.checked_shl(field_width(field))? - 1;
    Some(data >> (field & FIELD_OFFSET) & mask)
}

/// The field of `data` that `field` names, as [`extracted`] reads it,
/// with its top bit copied above it; a width of 0 gives 0.
/// [`FIELD_WIDTH`] for a width of 32 or more, and [`SIGNED_FIELD_END`] for
/// a field that runs past bit 31.
pub fn extracted_signed(data: u32, field: u32) -> Result<u32, Refusal> {
    let width = field_width(field);
    if width >= DWORD_BITS {
        return Err(FIELD_WIDTH);
    }
    let offset = field & FIELD_OFFSET;
    if offset + width > DWORD_BITS {
        return Err(SIGNED_FIELD_END);
    }
    if width == 0 {
        return Ok(0);
    }
    // The field's top bit to bit 31, then back down copying it.
    let top = data << (DWORD_BITS - offset - width);
    Ok(((top as i32) >> (DWORD_BITS - width)) as u32)
}

/// The write of a literal to hardware register bits.
pub const SET_REGISTER: &str = "s_setreg_imm32_b32";
/// The number an `s_setreg` immediate names MODE by (ISA XML: the
/// `HW_REG_MODE` value of the SIMM16 ID field).
pub const MODE_REGISTER: u16 = 1;
/// MODE's bits 7:0: the round mode in 3:0 and the denormal mode in 7:4
/// (the vendor's guide, CREDITS.md). What the bits above them do is not
/// established from an open source.
pub const MODE_FIELD_BITS: u16 = 8;
/// The numbers `HW_REG_FLAT_SCR_LO` and `HW_REG_FLAT_SCR_HI` (ISA XML):
/// the flat scratch base. Only flat, global and scratch instructions read
/// it, and the interpreter runs none of them, so a write to them changes
/// nothing it runs. Run 171: 2,913 of the title's programs open with
/// `hwreg(HW_REG_FLAT_SCR_LO), 0` and `hwreg(HW_REG_FLAT_SCR_HI), 0x400`.
pub const FLAT_SCRATCH_REGISTERS: [u16; 2] = [20, 21];
/// MODE's single-float round mode, bits 1:0; 0 rounds to nearest even.
const SINGLE_ROUND: u8 = 0b11;
/// MODE's half- and double-float round mode, bits 3:2: both clear rounds
/// to nearest even, both set toward zero.
const HALF_ROUND: u8 = 0b1100;
/// MODE's bit that keeps single-float denormals in results: the high one of
/// their two, bits 5:4.
const SINGLE_DENORMALS_KEPT: u8 = 1 << 5;

/// What the interpreter gives a write of hardware register bits other than
/// MODE's round and denormal fields and the flat scratch base: another
/// register, MODE's bits above 7, or a range reaching past them.
pub const REGISTER_BITS: Refusal =
    Refusal::Unestablished("a write of hardware register bits other than MODE bits 7:0");

/// What it gives a write that sets the single-float round mode to other
/// than nearest even: the float arithmetic that rounds runs nearest even
/// only ([`float::Basis::NearestEven`](crate::float::Basis)).
pub const MODE_ROUND: Refusal =
    Refusal::Unestablished("a single-float round mode other than nearest even");

/// What it gives a write that leaves the half- and double-float round mode
/// neither nearest even nor toward zero, or that writes one of its bits
/// alone. No program surveyed has one (run 82).
pub const MODE_HALF_ROUND: Refusal = Refusal::Unestablished(
    "a half-float round mode other than nearest even or toward zero, or half a write of it",
);

/// What it gives a write that keeps single-float denormals in results: the
/// output modifier is ignored then (the vendor's reference guide,
/// CREDITS.md), and is run as if none were kept
/// ([`float::Output`](crate::float::Output)). No program surveyed has one
/// (run 82).
pub const MODE_DENORMALS_KEPT: Refusal =
    Refusal::Unestablished("a float mode that keeps single-float denormals in results");

/// The hardware register bits an `s_setreg` or `s_getreg` immediate
/// names; none for an immediate wider than the field.
pub fn hardware_register(inst: &Instruction) -> Option<Hwreg> {
    match inst.operand(Field::Imm).map(|operand| &operand.value) {
        Some(Value::Imm(bits)) => Some(Hwreg::of(u16::try_from(*bits).ok()?)),
        _ => None,
    }
}

/// The bits an `s_setreg_imm32_b32` writes, and its literal; none for any
/// other instruction.
pub fn register_write(inst: &Instruction) -> Option<(Hwreg, u32)> {
    if base_name(inst.info.name) != SET_REGISTER {
        return None;
    }
    match inst.operand(Field::Literal).map(|operand| &operand.value) {
        Some(Value::Literal(literal)) => Some((hardware_register(inst)?, *literal)),
        _ => None,
    }
}

/// What a write of `literal` to `bits` does to MODE bits 7:0: the bits it
/// covers, and their new values, the literal's low bits (ISA XML);
/// [`REGISTER_BITS`] for a write of any other bits.
pub fn mode_write(bits: Hwreg, literal: u32) -> Result<(u8, u8), Refusal> {
    if bits.id != MODE_REGISTER || bits.offset + bits.size > MODE_FIELD_BITS {
        return Err(REGISTER_BITS);
    }
    // At most 8 bits from bit 0, so neither shift passes bit 31.
    let covered = (((1u32 << bits.size) - 1) << bits.offset) as u8;
    Ok((covered, (literal << bits.offset) as u8 & covered))
}

/// What an `s_setreg_imm32_b32` the interpreter runs leaves for what runs
/// after it: whether half floats and doubles then round toward zero
/// ([`Wave64::half_toward_zero`]), or `None` when it does not write their
/// round mode.
///
/// Of MODE bits 7:0 the interpreter keeps that field alone. Its single-float
/// arithmetic assumes nearest even, so a write that sets another
/// single-float mode is refused ([`MODE_ROUND`]), as is one that sets a half-float
/// mode it does not round by ([`MODE_HALF_ROUND`]) or keeps single-float
/// denormals in results ([`MODE_DENORMALS_KEPT`]). The rest of the denormal
/// fields it does not read: it refuses a single-float denormal in or out of
/// float arithmetic by value ([`float::DENORMAL`](crate::float::DENORMAL)),
/// and takes half denormals as kept whatever a write sets: a flushing mode
/// differs by at most 2^-14, under the draw's `Hatch::ShaderApproximate`.
/// A write of any other bits is refused ([`REGISTER_BITS`]).
pub fn set_mode(inst: &Instruction) -> Result<Option<bool>, Refusal> {
    let (bits, literal) = register_write(inst).ok_or(Refusal::Operand)?;
    if FLAT_SCRATCH_REGISTERS.contains(&bits.id) {
        return Ok(None);
    }
    let (covered, written) = mode_write(bits, literal)?;
    if written & SINGLE_ROUND != 0 {
        return Err(MODE_ROUND);
    }
    if written & SINGLE_DENORMALS_KEPT != 0 {
        return Err(MODE_DENORMALS_KEPT);
    }
    match (covered & HALF_ROUND, written & HALF_ROUND) {
        (0, _) => Ok(None),
        (HALF_ROUND, 0) => Ok(Some(false)),
        (HALF_ROUND, HALF_ROUND) => Ok(Some(true)),
        _ => Err(MODE_HALF_ROUND),
    }
}

/// A scalar operation: its result and new SCC (`None`: unchanged) from
/// source 0, source 1 and SCC. Sources are zero-extended to 64 bits; a
/// 32-bit result keeps to the low dword.
pub type Pure = fn(u64, u64, bool) -> (u64, Option<bool>);

/// A result that sets SCC when it is not zero.
fn nonzero(result: u64) -> (u64, Option<bool>) {
    (result, Some(result != 0))
}

/// A result that leaves SCC alone.
fn keep(result: u64) -> (u64, Option<bool>) {
    (result, None)
}

/// A compare: no result, SCC set to `condition`.
fn test(condition: bool) -> (u64, Option<bool>) {
    (0, Some(condition))
}

/// A 32-bit unsigned sum or difference, with SCC its carry or borrow.
fn carry(wide: u64, carried: bool) -> (u64, Option<bool>) {
    (wide & LOW_DWORD, Some(carried))
}

/// A minimum or maximum: source 0 when `first`, else source 1, with SCC
/// set when source 0 is the one chosen (ISA XML). On equal sources a
/// minimum chooses source 1 and a maximum source 0 (CREDITS.md).
fn chosen(first: bool, a: u64, b: u64) -> (u64, Option<bool>) {
    (if first { a } else { b }, Some(first))
}

/// A 32-bit signed sum or difference, with SCC its overflow.
fn overflow(exact: i64) -> (u64, Option<bool>) {
    let wrapped = exact as i32;
    (u64::from(wrapped as u32), Some(i64::from(wrapped) != exact))
}

fn signed(value: u64) -> i64 {
    i64::from(value as u32 as i32)
}

fn first_set(bits: u64) -> u64 {
    if bits == 0 {
        NOT_FOUND
    } else {
        u64::from(bits.trailing_zeros())
    }
}

/// Zero bits above the highest set bit of a `width`-bit value.
fn leading_zeros(bits: u64, width: u32) -> u64 {
    if bits == 0 {
        NOT_FOUND
    } else {
        u64::from(bits.leading_zeros() - (u64::BITS - width))
    }
}

/// The first lane of each quad with an active lane.
fn active_quads(mask: u64) -> impl Iterator<Item = usize> {
    (0..LANES)
        .step_by(QUAD_LANES)
        .filter(move |first| mask >> first & QUAD_BITS != 0)
}

/// Every lane of each quad with an active lane (`s_wqm`).
fn whole_quads(mask: u64) -> u64 {
    active_quads(mask).fold(0, |whole, first| whole | QUAD_BITS << first)
}

/// One bit per quad with an active lane (`s_quadmask`).
fn quad_mask(mask: u64) -> u64 {
    active_quads(mask).fold(0, |quads, first| quads | 1 << (first / QUAD_LANES))
}

/// The scalar operations that are a function of their sources and SCC.
pub const PURE: &[(&str, Pure)] = &[
    // SOP1
    ("s_mov_b32", |a, _, _| keep(a)),
    ("s_mov_b64", |a, _, _| keep(a)),
    ("s_not_b32", |a, _, _| nonzero(!a & LOW_DWORD)),
    ("s_not_b64", |a, _, _| nonzero(!a)),
    ("s_bcnt0_i32_b32", |a, _, _| {
        nonzero(u64::from((!a & LOW_DWORD).count_ones()))
    }),
    ("s_bcnt0_i32_b64", |a, _, _| {
        nonzero(u64::from(a.count_zeros()))
    }),
    ("s_bcnt1_i32_b32", |a, _, _| {
        nonzero(u64::from(a.count_ones()))
    }),
    ("s_bcnt1_i32_b64", |a, _, _| {
        nonzero(u64::from(a.count_ones()))
    }),
    ("s_ff0_i32_b32", |a, _, _| keep(first_set(!a & LOW_DWORD))),
    ("s_ff0_i32_b64", |a, _, _| keep(first_set(!a))),
    ("s_ff1_i32_b32", |a, _, _| keep(first_set(a))),
    ("s_ff1_i32_b64", |a, _, _| keep(first_set(a))),
    ("s_flbit_i32_b32", |a, _, _| {
        keep(leading_zeros(a, DWORD_BITS))
    }),
    ("s_flbit_i32_b64", |a, _, _| {
        keep(leading_zeros(a, u64::BITS))
    }),
    ("s_wqm_b32", |a, _, _| nonzero(whole_quads(a))),
    ("s_wqm_b64", |a, _, _| nonzero(whole_quads(a))),
    ("s_quadmask_b32", |a, _, _| nonzero(quad_mask(a))),
    ("s_quadmask_b64", |a, _, _| nonzero(quad_mask(a))),
    ("s_brev_b32", |a, _, _| {
        keep(u64::from((a as u32).reverse_bits()))
    }),
    // The smallest integer is its own.
    ("s_abs_i32", |a, _, _| {
        nonzero(u64::from((a as i32).wrapping_abs() as u32))
    }),
    // SOP2
    ("s_bfm_b32", |a, b, _| {
        keep(u64::from(field_mask(a as u32, b as u32)))
    }),
    ("s_add_u32", |a, b, _| carry(a + b, a + b > LOW_DWORD)),
    ("s_sub_u32", |a, b, _| carry(a.wrapping_sub(b), b > a)),
    ("s_addc_u32", |a, b, c| {
        let sum = a + b + u64::from(c);
        carry(sum, sum > LOW_DWORD)
    }),
    ("s_subb_u32", |a, b, c| {
        let taken = b + u64::from(c);
        carry(a.wrapping_sub(taken), taken > a)
    }),
    ("s_add_i32", |a, b, _| overflow(signed(a) + signed(b))),
    ("s_sub_i32", |a, b, _| overflow(signed(a) - signed(b))),
    ("s_mul_i32", |a, b, _| {
        keep(u64::from((a as u32).wrapping_mul(b as u32)))
    }),
    ("s_mul_hi_u32", |a, b, _| {
        keep(((a & LOW_DWORD) * (b & LOW_DWORD)) >> DWORD_BITS)
    }),
    ("s_mul_hi_i32", |a, b, _| {
        keep(signed_product_high(a as u32, b as u32).into())
    }),
    ("s_min_u32", |a, b, _| chosen(a < b, a, b)),
    ("s_max_u32", |a, b, _| chosen(a >= b, a, b)),
    ("s_min_i32", |a, b, _| chosen(signed(a) < signed(b), a, b)),
    ("s_max_i32", |a, b, _| chosen(signed(a) >= signed(b), a, b)),
    ("s_and_b32", |a, b, _| nonzero(a & b)),
    ("s_and_b64", |a, b, _| nonzero(a & b)),
    ("s_or_b32", |a, b, _| nonzero(a | b)),
    ("s_or_b64", |a, b, _| nonzero(a | b)),
    ("s_xor_b32", |a, b, _| nonzero(a ^ b)),
    ("s_xor_b64", |a, b, _| nonzero(a ^ b)),
    ("s_andn2_b32", |a, b, _| nonzero(a & !b & LOW_DWORD)),
    ("s_andn2_b64", |a, b, _| nonzero(a & !b)),
    ("s_orn2_b32", |a, b, _| nonzero((a | !b) & LOW_DWORD)),
    ("s_orn2_b64", |a, b, _| nonzero(a | !b)),
    ("s_nand_b32", |a, b, _| nonzero(!(a & b) & LOW_DWORD)),
    ("s_nand_b64", |a, b, _| nonzero(!(a & b))),
    ("s_nor_b32", |a, b, _| nonzero(!(a | b) & LOW_DWORD)),
    ("s_nor_b64", |a, b, _| nonzero(!(a | b))),
    ("s_xnor_b32", |a, b, _| nonzero(!(a ^ b) & LOW_DWORD)),
    ("s_xnor_b64", |a, b, _| nonzero(!(a ^ b))),
    // `wrapping_shl` and `wrapping_shr` read the low 5 (32-bit) or 6
    // (64-bit) bits of the shift amount, as the hardware does.
    ("s_lshl_b32", |a, b, _| {
        nonzero(u64::from((a as u32).wrapping_shl(b as u32)))
    }),
    ("s_lshl_b64", |a, b, _| nonzero(a.wrapping_shl(b as u32))),
    ("s_lshr_b32", |a, b, _| {
        nonzero(u64::from((a as u32).wrapping_shr(b as u32)))
    }),
    ("s_lshr_b64", |a, b, _| nonzero(a.wrapping_shr(b as u32))),
    ("s_ashr_i32", |a, b, _| {
        nonzero(u64::from((a as i32).wrapping_shr(b as u32) as u32))
    }),
    ("s_ashr_i64", |a, b, _| {
        nonzero((a as i64).wrapping_shr(b as u32) as u64)
    }),
    ("s_cselect_b32", |a, b, scc| keep(if scc { a } else { b })),
    ("s_cselect_b64", |a, b, scc| keep(if scc { a } else { b })),
    // SOPC
    ("s_cmp_eq_i32", |a, b, _| test(a == b)),
    ("s_cmp_lg_i32", |a, b, _| test(a != b)),
    ("s_cmp_gt_i32", |a, b, _| test(signed(a) > signed(b))),
    ("s_cmp_ge_i32", |a, b, _| test(signed(a) >= signed(b))),
    ("s_cmp_lt_i32", |a, b, _| test(signed(a) < signed(b))),
    ("s_cmp_le_i32", |a, b, _| test(signed(a) <= signed(b))),
    ("s_cmp_eq_u32", |a, b, _| test(a == b)),
    ("s_cmp_lg_u32", |a, b, _| test(a != b)),
    ("s_cmp_gt_u32", |a, b, _| test(a > b)),
    ("s_cmp_ge_u32", |a, b, _| test(a >= b)),
    ("s_cmp_lt_u32", |a, b, _| test(a < b)),
    ("s_cmp_le_u32", |a, b, _| test(a <= b)),
    ("s_cmp_eq_u64", |a, b, _| test(a == b)),
    ("s_cmp_lg_u64", |a, b, _| test(a != b)),
    ("s_bitcmp0_b32", |a, b, _| {
        test((a as u32).wrapping_shr(b as u32) & 1 == 0)
    }),
    ("s_bitcmp1_b32", |a, b, _| {
        test((a as u32).wrapping_shr(b as u32) & 1 == 1)
    }),
    ("s_bitcmp0_b64", |a, b, _| {
        test(a.wrapping_shr(b as u32) & 1 == 0)
    }),
    ("s_bitcmp1_b64", |a, b, _| {
        test(a.wrapping_shr(b as u32) & 1 == 1)
    }),
];

/// Which EXEC an EXEC operation leaves in its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    /// EXEC from before (`s_*_saveexec_b64`).
    Before,
    /// The new EXEC (`s_*_wrexec_b64`).
    After,
}

/// The new EXEC from source 0 and EXEC.
pub type ExecOp = fn(u64, u64) -> u64;

/// The suffixes of the operations on lane masks of a wave of 32 lanes and of
/// 64.
const EXEC_OP_SIZES: [&str; 2] = ["_b32", "_b64"];

/// The EXEC operations, by their names in a wave of 64 lanes: the new EXEC
/// from source 0 and EXEC. Each sets SCC when the new EXEC is not zero.
/// [`exec_op`] finds the one an instruction is.
pub const EXEC_OPS: &[(&str, ExecOp, Saved)] = &[
    ("s_and_saveexec_b64", |s, e| s & e, Saved::Before),
    ("s_or_saveexec_b64", |s, e| s | e, Saved::Before),
    ("s_xor_saveexec_b64", |s, e| s ^ e, Saved::Before),
    ("s_andn2_saveexec_b64", |s, e| s & !e, Saved::Before),
    ("s_orn2_saveexec_b64", |s, e| s | !e, Saved::Before),
    ("s_nand_saveexec_b64", |s, e| !(s & e), Saved::Before),
    ("s_nor_saveexec_b64", |s, e| !(s | e), Saved::Before),
    ("s_xnor_saveexec_b64", |s, e| !(s ^ e), Saved::Before),
    ("s_andn1_saveexec_b64", |s, e| !s & e, Saved::Before),
    ("s_orn1_saveexec_b64", |s, e| !s | e, Saved::Before),
    ("s_andn1_wrexec_b64", |s, e| !s & e, Saved::After),
    ("s_andn2_wrexec_b64", |s, e| s & !e, Saved::After),
];

/// `inst`'s mnemonic less the `_b32` or `_b64` of its wave's lane masks;
/// `None` without one.
pub fn mask_operation(inst: &Instruction) -> Option<&'static str> {
    let [narrow, wide] = EXEC_OP_SIZES;
    base_name(inst.info.name).strip_suffix(match inst.wave {
        Wave::Wave32 => narrow,
        Wave::Wave64 => wide,
    })
}

/// The entry of [`EXEC_OPS`] `inst` runs as, if it is an EXEC operation of
/// its wave's size. One of the other size is none: what it leaves in the
/// half of EXEC it does not write, or in the one the wave does not have, is
/// not established, so it is refused as an opcode not run.
pub fn exec_op(inst: &Instruction) -> Option<&'static (&'static str, ExecOp, Saved)> {
    let [_, wide] = EXEC_OP_SIZES;
    let operation = mask_operation(inst)?;
    EXEC_OPS
        .iter()
        .find(|(name, _, _)| name.strip_suffix(wide) == Some(operation))
}

/// The entry of [`PURE`] that the compare with a constant named `name`
/// runs as: that of the same relation between two registers.
pub fn compare_constant(name: &str) -> Option<&'static (&'static str, Pure)> {
    let relation = name.strip_prefix(COMPARE_CONSTANT)?;
    PURE.iter()
        .find(|(n, _)| n.strip_prefix("s_cmp_") == Some(relation))
}

/// The constant of `inst`, a compare with one: its 16-bit immediate,
/// sign-extended for a signed relation and zero-extended for an unsigned
/// one (the vendor's reference guide, CREDITS.md).
pub fn compared_constant(inst: &Instruction) -> Result<u32, Refusal> {
    let constant = immediate(inst)?;
    Ok(if inst.info.name.ends_with("_i32") {
        i32::from(constant) as u32
    } else {
        u32::from(constant as u16)
    })
}

impl Wave64 {
    /// A SOP1, SOP2, SOPC or SOPK instruction.
    pub(crate) fn scalar(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        if let Some((_, op, saved)) = exec_op(inst) {
            return self.exec_op(inst, *op, *saved);
        }
        if let Some((_, op)) = compare_constant(name) {
            let constant = compared_constant(inst)?.into();
            let (_, scc) = op(self.read(inst, destination(inst)?)?, constant, self.scc);
            self.scc = scc == Some(true);
            return Ok(());
        }
        match name {
            MOVE_CONSTANT => return self.move_constant(inst),
            MULTIPLY_CONSTANT => return self.multiply_constant(inst),
            ADD_CONSTANT => return self.add_constant(inst),
            EXTRACT_FIELD => {
                return self.extract_field(inst, |data, field| {
                    extracted(data, field).ok_or(FIELD_WIDTH)
                })
            }
            EXTRACT_SIGNED_FIELD => return self.extract_field(inst, extracted_signed),
            _ if COUNTER_WAITS.contains(&name) => return Ok(()),
            CONDITIONAL_MOVE | CONDITIONAL_MOVE_64 => return self.conditional_move(inst),
            CLEAR_BIT | CLEAR_BIT_64 => return self.set_bit(inst, false),
            SET_BIT | SET_BIT_64 => return self.set_bit(inst, true),
            SET_REGISTER => {
                self.half_toward_zero = set_mode(inst)?.unwrap_or(self.half_toward_zero);
                return Ok(());
            }
            _ => {}
        }
        let (_, op) = PURE
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or(Refusal::Opcode)?;
        let a = self.source(inst, Field::Ssrc0)?;
        let b = self.source(inst, Field::Ssrc1)?;
        let (result, scc) = op(a, b, self.scc);
        if let Some(dst) = inst.operand(Field::Sdst) {
            self.write(inst, dst, result)?;
        }
        if let Some(scc) = scc {
            self.scc = scc;
        }
        Ok(())
    }

    /// The value of source `field`, 0 when the opcode has none.
    fn source(&self, inst: &Instruction, field: Field) -> Result<u64, Refusal> {
        inst.operand(field).map_or(Ok(0), |op| self.read(inst, op))
    }

    fn exec_op(&mut self, inst: &Instruction, op: ExecOp, saved: Saved) -> Result<(), Refusal> {
        let dst = destination(inst)?;
        let before = self.exec;
        // The operations that invert set bits past a wave of 32 lanes' mask.
        let lanes = u64::MAX >> (LANES - inst.wave.lanes());
        let after = op(self.source(inst, Field::Ssrc0)?, before) & lanes;
        let kept = match saved {
            Saved::Before if is_exec(dst) => return Err(SAVEEXEC_TO_EXEC),
            Saved::Before => before,
            Saved::After => after,
        };
        self.write(inst, dst, kept)?;
        self.exec = after;
        self.scc = after != 0;
        Ok(())
    }

    /// `s_movk_i32`: the sign-extended 16-bit immediate.
    fn move_constant(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let imm = immediate(inst)?;
        self.write(inst, destination(inst)?, u64::from(i32::from(imm) as u32))
    }

    /// `s_mulk_i32`: the destination times the sign-extended 16-bit
    /// immediate, the product's low dword. SCC is left alone.
    fn multiply_constant(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let dst = destination(inst)?;
        let factor = i32::from(immediate(inst)?) as u32;
        let product = (self.read(inst, dst)? as u32).wrapping_mul(factor);
        self.write(inst, dst, u64::from(product))
    }

    /// `s_addk_i32`: the destination plus the sign-extended 16-bit
    /// immediate, and SCC its signed overflow, as `s_add_i32`'s.
    fn add_constant(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let dst = destination(inst)?;
        let addend = i64::from(immediate(inst)?);
        let (sum, scc) = overflow(signed(self.read(inst, dst)?) + addend);
        self.write(inst, dst, sum)?;
        self.scc = scc == Some(true);
        Ok(())
    }

    /// `s_bfe_u32` and `s_bfe_i32`: the field of source 0 that source 1
    /// names, by `extract` ([`extracted`], [`extracted_signed`]), and SCC
    /// set when it is not zero. A destination the interpreter does not
    /// write is refused whatever the field.
    fn extract_field(
        &mut self,
        inst: &Instruction,
        extract: fn(u32, u32) -> Result<u32, Refusal>,
    ) -> Result<(), Refusal> {
        let data = self.source(inst, Field::Ssrc0)? as u32;
        let field = self.source(inst, Field::Ssrc1)? as u32;
        let dst = destination(inst)?;
        Register::written(inst, dst)?;
        let result = extract(data, field)?;
        self.write(inst, dst, u64::from(result))?;
        self.scc = result != 0;
        Ok(())
    }

    /// `s_cmov`: a move when SCC is set. A destination the interpreter
    /// does not write is refused whatever SCC holds.
    fn conditional_move(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let value = self.source(inst, Field::Ssrc0)?;
        let dst = destination(inst)?;
        Register::written(inst, dst)?;
        if self.scc {
            self.write(inst, dst, value)?;
        }
        Ok(())
    }

    /// `s_bitset0`/`s_bitset1`: one bit of the destination, numbered by
    /// source 0.
    fn set_bit(&mut self, inst: &Instruction, set: bool) -> Result<(), Refusal> {
        let dst = destination(inst)?;
        let old = self.read(inst, dst)?;
        let width = if is_64(inst) { u64::BITS } else { DWORD_BITS };
        let bit = 1 << (self.source(inst, Field::Ssrc0)? % u64::from(width));
        self.write(inst, dst, if set { old | bit } else { old & !bit })
    }

    /// An SOPP instruction.
    pub(crate) fn program_control(
        &mut self,
        inst: &Instruction,
        name: &str,
    ) -> Result<Flow, Refusal> {
        // A wave of a group waits there for the group's other waves
        // (`crate::group`). Any other wave that may write is one whose
        // group could see its writes across the barrier (`Control::of`).
        if name == BARRIER && self.lds.is_some() {
            return Ok(Flow::Barrier);
        }
        if name == BARRIER && self.writable {
            return Err(store::SHARED_BARRIER);
        }
        Ok(match Control::of(inst, name)? {
            Control::End => Flow::End,
            Control::Next => Flow::Next,
            Control::Alloc if self.alloc.is_some() => return Err(mesh::SECOND_ALLOC),
            Control::Alloc => {
                self.alloc = Some(self.m0);
                Flow::Next
            }
            Control::Branch { when, dwords } if self.meets(when, inst.wave) => Flow::Branch(dwords),
            Control::Branch { .. } => Flow::Next,
        })
    }

    /// Whether the wave, of size `wave`, meets a branch's condition.
    fn meets(&self, when: Condition, wave: Wave) -> bool {
        match when {
            Condition::Always => true,
            Condition::Scc(set) => self.scc == set,
            Condition::VccZero(zero) => self.vcc_zero(wave) == zero,
            Condition::ExecZero(zero) => (self.exec == 0) == zero,
        }
    }
}

/// When a branch is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Condition {
    /// `s_branch`.
    Always,
    /// When SCC is this (`s_cbranch_scc0`, `s_cbranch_scc1`).
    Scc(bool),
    /// When "VCC is zero" is this (`s_cbranch_vccz`, `s_cbranch_vccnz`),
    /// as [`Source::Vccz`](crate::access::Source::Vccz) reads it.
    VccZero(bool),
    /// When "EXEC is zero" is this (`s_cbranch_execz`, `s_cbranch_execnz`).
    ExecZero(bool),
}

/// The SOPK waits for one counter each, which the interpreter runs as the
/// next instruction, as it runs the SOPP `s_waitcnt` (see [`Control::of`]).
///
/// That is exact because nothing is ever outstanding: every memory access
/// the interpreter runs (scalar and buffer loads, buffer stores and
/// atomics, image samples, exports) has its whole effect in the
/// instruction that makes it, and every LDS access is refused. So each
/// counter is 0 whenever a
/// wait is reached, and a wait for any level its SDST operand and
/// immediate name is met at once. The SDST operand is read, not written
/// (ISA XML), so the wait changes no register.
pub const COUNTER_WAITS: [&str; 4] = [
    "s_waitcnt_vmcnt",
    "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt",
    "s_waitcnt_vscnt",
];

/// What an SOPP instruction does to the program counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// The next instruction.
    Next,
    /// `s_endpgm`.
    End,
    /// `s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)`: M0 becomes the wave's
    /// allocation request (see [`mesh`]), then the next instruction.
    Alloc,
    /// When `when` is met, the instruction `dwords` after the next one.
    Branch {
        /// The branch's condition.
        when: Condition,
        /// Its offset from the next instruction, in dwords.
        dwords: i16,
    },
}

impl Control {
    /// What SOPP instruction `inst`, named `name` (see
    /// [`base_name`](crate::base_name)), does.
    ///
    /// `s_barrier` goes on to the next instruction. That is exact only
    /// because a wave shares nothing with the other waves of its group:
    /// every LDS read and write is refused, and so is every memory store
    /// and atomic but in a wave given writable memory, which refuses the
    /// barrier instead ([`store::SHARED_BARRIER`]). So no wave can see
    /// what another did before or after the barrier. A draw's wave that
    /// stores runs it as nothing too: what one vertex or pixel sees of
    /// another's stores is assumed, and counted (`Hatch::DrawStoreAssumed`).
    /// A wave of a compute group, which shares its LDS and writes, waits at a real one
    /// (`Wave64::program_control`, [`crate::group`]).
    pub fn of(inst: &Instruction, name: &str) -> Result<Control, Refusal> {
        let when = match name {
            "s_endpgm" => return Ok(Control::End),
            // Nothing is ever outstanding: each instruction completes
            // before the next starts.
            // A prefetch is a hint about the code that follows: it changes
            // no register.
            // A barrier waits for nothing a wave can see (see above).
            "s_nop" | "s_waitcnt" | "s_inst_prefetch" | BARRIER => return Ok(Control::Next),
            "s_sendmsg" if immediate(inst)? as u16 == MSG_GS_ALLOC_REQ => {
                return Ok(Control::Alloc)
            }
            "s_sendmsg" => return Err(mesh::MESSAGE),
            "s_branch" => Condition::Always,
            "s_cbranch_scc0" => Condition::Scc(false),
            "s_cbranch_scc1" => Condition::Scc(true),
            "s_cbranch_vccz" => Condition::VccZero(true),
            "s_cbranch_vccnz" => Condition::VccZero(false),
            "s_cbranch_execz" => Condition::ExecZero(true),
            "s_cbranch_execnz" => Condition::ExecZero(false),
            _ => return Err(Refusal::Opcode),
        };
        Ok(Control::Branch {
            when,
            dwords: immediate(inst)?,
        })
    }
}

/// What the interpreter gives a `saveexec` whose destination is EXEC.
/// AMD's descriptions write the old EXEC to the destination and the new one
/// to EXEC, in no stated order, so which write lands is not established.
const SAVEEXEC_TO_EXEC: Refusal = Refusal::Unestablished("a saveexec whose destination is EXEC");

/// The scalar destination.
pub fn destination(inst: &Instruction) -> Result<&Operand, Refusal> {
    inst.operand(Field::Sdst).ok_or(Refusal::Operand)
}

/// Whether `op` is EXEC.
fn is_exec(op: &Operand) -> bool {
    matches!(
        op.value,
        Value::Special {
            reg: Special::ExecLo | Special::ExecHi,
            ..
        }
    )
}

/// Whether a scalar opcode works on 64-bit values (its name ends `_b64`).
pub fn is_64(inst: &Instruction) -> bool {
    inst.info.name.ends_with("_b64")
}

/// The signed 16-bit immediate of an SOPK or SOPP instruction.
pub fn immediate(inst: &Instruction) -> Result<i16, Refusal> {
    match inst.operand(Field::Imm).map(|op| &op.value) {
        Some(Value::Imm(bits)) => Ok(*bits as u16 as i16),
        _ => Err(Refusal::Operand),
    }
}
