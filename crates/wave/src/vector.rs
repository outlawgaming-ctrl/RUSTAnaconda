//! The vector ALU, run as two wave32 halves: each half computes its 32
//! lanes from the state before the instruction, then both halves' results
//! are written.
//!
//! Lane masks a vector instruction writes (compare results, carries, EXEC
//! for `v_cmpx`) have 0 for every lane it does not run, so an inactive half
//! writes zeros.

use crate::access::{vgpr, Register, DWORD_BITS};
use crate::float::{self, Third};
use crate::{lane_set, Half, Refusal, Wave64, HALF_LANES, HALVES};
use anaconda_rdna::table::{Field, Mods};
use anaconda_rdna::{Dpp16, DppCtrl, InputMods, Instruction, Modifiers, Operand, Special, Value};

/// What the interpreter gives a lane-mask write when DPP disables the write
/// of an active lane: what that lane's bit is on the hardware is not
/// established.
pub const MASK_BIT_OF_DISABLED_LANE: Refusal =
    Refusal::Unestablished("the lane-mask bit of an active lane whose write DPP disables");

/// What the interpreter gives `v_cvt_pkrtz_f16_f32` of a NaN in an active
/// lane, or of a value not zero below the smallest normal half float
/// (2^-14): which half-float NaN the hardware packs is not established,
/// and whether a single denormal read or a half denormal made is kept is
/// the float mode's denormal field (MODE bits 7:4), which no launch
/// carries yet and an accepted mode write may set to flush
/// ([`crate::scalar::set_mode`]). Below 2^-14 the rule has no exception,
/// as [`float::DENORMAL`]'s has none, so a value that packs to a zero
/// either way is refused too.
pub const PACKED_HALF: Refusal = Refusal::Unestablished(
    "a NaN, or a value not zero below the smallest normal half float, packed to a half float",
);

/// The source that holds a carry-in or select mask, or an opcode's third
/// value: the third.
pub const MASK_SOURCE: usize = 2;

/// What a vector instruction computes in one lane from source 0, source 1
/// and, for opcodes that read one, the lane's bit of a mask or a third
/// value.
#[derive(Clone, Copy)]
pub enum Lanewise {
    /// D = f(S0, S1); S1 is 0 for one-source opcodes.
    Value(fn(u32, u32) -> u32),
    /// D = f(S0, S1, S2): the third source is a lane's value, not a mask.
    Three(fn(u32, u32, u32) -> u32),
    /// D = f(wave lane number, S0, S1).
    Numbered(fn(u32, u32, u32) -> u32),
    /// D = f(S0, S1) where the hardware's result is established, and the
    /// refusal for the other values. DPP is refused on these, so a lane
    /// has one reason to stop.
    Checked(fn(u32, u32) -> Option<u32>, Refusal),
    /// A lane-mask bit = f(S0, S1); no VGPR is written.
    Compare(Compare),
    /// D and a carry-out bit = f(S0, S1).
    CarryOut(fn(u32, u32) -> (u32, bool)),
    /// D and a carry-out bit = f(S0, S1, carry-in bit).
    CarryIn(fn(u32, u32, bool) -> (u32, bool)),
    /// D = the mask bit ? S1 : S0.
    Select,
    /// D = a single-float result of up to three values, or the refusal
    /// for the values outside what is established ([`float`]). DPP is
    /// refused on these too.
    Float(float::Op),
    /// A lane-mask bit: whether S0 has one of these relations to S1 as
    /// single floats ([`float::compare`]), or the refusal.
    FloatCompare(u8),
}

impl Lanewise {
    /// The lane's VGPR result and lane-mask bit, where the opcode has them.
    fn apply(
        self,
        lane: usize,
        [a, b, c]: [u32; 3],
        mask_bit: bool,
    ) -> Result<(Option<u32>, Option<bool>), Refusal> {
        Ok(match self {
            Lanewise::Float(op) => (Some((op.run)([a, b, c])?), None),
            Lanewise::FloatCompare(relations) => (None, Some(float::compare(relations, a, b)?)),
            Lanewise::Value(f) => (Some(f(a, b)), None),
            Lanewise::Three(f) => (Some(f(a, b, c)), None),
            Lanewise::Checked(f, refusal) => (Some(f(a, b).ok_or(refusal)?), None),
            Lanewise::Numbered(f) => (Some(f(lane as u32, a, b)), None),
            Lanewise::Compare(f) => (None, Some(f(a, b))),
            Lanewise::CarryOut(f) => {
                let (d, carry) = f(a, b);
                (Some(d), Some(carry))
            }
            Lanewise::CarryIn(f) => {
                let (d, carry) = f(a, b, mask_bit);
                (Some(d), Some(carry))
            }
            Lanewise::Select => (Some(if mask_bit { b } else { a }), None),
        })
    }

    /// Where the third value of a float opcode, or of an opcode of three
    /// sources, comes from; `None` for the other kinds, whose third source
    /// is a lane mask.
    pub fn third(self) -> Option<Third> {
        match self {
            Lanewise::Float(op) => Some(op.third),
            Lanewise::FloatCompare(_) => Some(Third::None),
            Lanewise::Three(_) => Some(Third::Source),
            _ => None,
        }
    }

    /// The operand a lane's third value is read from: the opcode's third
    /// source, or a float opcode's destination as it was.
    pub fn third_value<'a>(
        self,
        destination: Option<&'a Operand>,
        sources: &'a [Operand],
    ) -> Option<&'a Operand> {
        match self.third()? {
            Third::None => None,
            Third::Source => sources.get(MASK_SOURCE),
            Third::Destination => destination,
        }
    }
}

/// Wave lanes below `lane`, as a wave lane mask (`v_mbcnt`).
fn lanes_below(lane: u32) -> u64 {
    (1u64 << lane) - 1
}

/// The high dword of the 64-bit product of two unsigned dwords
/// (`v_mul_hi_u32`).
fn product_high(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> DWORD_BITS) as u32
}

fn add_with_carry(a: u32, b: u32, carry: bool) -> (u32, bool) {
    let (sum, first) = a.overflowing_add(b);
    let (sum, second) = sum.overflowing_add(u32::from(carry));
    (sum, first || second)
}

fn subtract_with_borrow(a: u32, b: u32, borrow: bool) -> (u32, bool) {
    let (difference, first) = a.overflowing_sub(b);
    let (difference, second) = difference.overflowing_sub(u32::from(borrow));
    (difference, first || second)
}

/// Bits of a single float's fraction, and of a half float's.
const SINGLE_FRACTION_BITS: u32 = 23;
const HALF_FRACTION_BITS: u32 = 10;
/// The exponent field of an infinity or a NaN, single and half.
const SINGLE_EXPONENT_MAX: u32 = 0xff;
const HALF_EXPONENT_MAX: u32 = 0x1f;
/// A single float's exponent field less the half float's of the same
/// power of two: the biases' difference, 127 - 15.
const EXPONENT_REBIAS: u32 = 112;
/// A half float's sign bit.
const HALF_SIGN: u32 = 1 << (u16::BITS - 1);
/// A single float's bits but its sign.
const SINGLE_MAGNITUDE: u32 = u32::MAX >> 1;
/// The single float 2^-14, the smallest normal half float.
const SMALLEST_NORMAL_HALF: u32 = (EXPONENT_REBIAS + 1) << SINGLE_FRACTION_BITS;

/// The half float nearest single float `bits` on the side of zero, or
/// `None` for a NaN and a value not zero below the smallest normal half
/// float ([`PACKED_HALF`]). A finite value past the largest half float
/// gives that largest one, as rounding toward zero does.
fn half_toward_zero(bits: u32) -> Option<u32> {
    if (1..SMALLEST_NORMAL_HALF).contains(&(bits & SINGLE_MAGNITUDE)) {
        return None;
    }
    let sign = bits >> u16::BITS & HALF_SIGN;
    let exponent = bits >> SINGLE_FRACTION_BITS & SINGLE_EXPONENT_MAX;
    let fraction = bits & ((1 << SINGLE_FRACTION_BITS) - 1);
    let dropped = SINGLE_FRACTION_BITS - HALF_FRACTION_BITS;
    let infinity = HALF_EXPONENT_MAX << HALF_FRACTION_BITS;
    let magnitude = match exponent {
        SINGLE_EXPONENT_MAX if fraction != 0 => return None,
        SINGLE_EXPONENT_MAX => infinity,
        e if e >= EXPONENT_REBIAS + HALF_EXPONENT_MAX => infinity - 1,
        e if e > EXPONENT_REBIAS => {
            (e - EXPONENT_REBIAS) << HALF_FRACTION_BITS | fraction >> dropped
        }
        // Only a zero is left.
        _ => 0,
    };
    Some(sign | magnitude)
}

/// `v_cvt_pkrtz_f16_f32`: the half floats of S0, in the low word, and S1.
fn pack_halves(a: u32, b: u32) -> Option<u32> {
    Some(half_toward_zero(a)? | half_toward_zero(b)? << u16::BITS)
}

/// The vector opcodes computed lane by lane, by name without `_e32`/`_e64`.
pub const LANEWISE: &[(&str, Lanewise)] = &[
    ("v_mov_b32", Lanewise::Value(|a, _| a)),
    ("v_not_b32", Lanewise::Value(|a, _| !a)),
    ("v_add_nc_u32", Lanewise::Value(u32::wrapping_add)),
    ("v_sub_nc_u32", Lanewise::Value(u32::wrapping_sub)),
    ("v_subrev_nc_u32", Lanewise::Value(|a, b| b.wrapping_sub(a))),
    ("v_mul_lo_u32", Lanewise::Value(u32::wrapping_mul)),
    ("v_mul_hi_u32", Lanewise::Value(product_high)),
    ("v_and_b32", Lanewise::Value(|a, b| a & b)),
    ("v_or_b32", Lanewise::Value(|a, b| a | b)),
    ("v_xor_b32", Lanewise::Value(|a, b| a ^ b)),
    ("v_xnor_b32", Lanewise::Value(|a, b| !(a ^ b))),
    // `wrapping_shl` and `wrapping_shr` read the low 5 bits of the shift
    // amount, as the hardware does: the vendor's reference guide gives
    // each of these shifts, and `v_lshl_add_u32`'s, a count of bits 4:0
    // (CREDITS.md).
    ("v_lshlrev_b32", Lanewise::Value(|a, b| b.wrapping_shl(a))),
    ("v_lshrrev_b32", Lanewise::Value(|a, b| b.wrapping_shr(a))),
    (
        "v_ashrrev_i32",
        Lanewise::Value(|a, b| (b as i32).wrapping_shr(a) as u32),
    ),
    (
        "v_lshl_add_u32",
        Lanewise::Three(|a, b, c| a.wrapping_shl(b).wrapping_add(c)),
    ),
    (
        "v_mbcnt_lo_u32_b32",
        Lanewise::Numbered(|lane, a, b| {
            (a & lanes_below(lane) as u32).count_ones().wrapping_add(b)
        }),
    ),
    (
        "v_mbcnt_hi_u32_b32",
        Lanewise::Numbered(|lane, a, b| {
            (a & (lanes_below(lane) >> DWORD_BITS) as u32)
                .count_ones()
                .wrapping_add(b)
        }),
    ),
    ("v_add_co_u32", Lanewise::CarryOut(u32::overflowing_add)),
    ("v_sub_co_u32", Lanewise::CarryOut(u32::overflowing_sub)),
    (
        "v_subrev_co_u32",
        Lanewise::CarryOut(|a, b| b.overflowing_sub(a)),
    ),
    ("v_add_co_ci_u32", Lanewise::CarryIn(add_with_carry)),
    ("v_sub_co_ci_u32", Lanewise::CarryIn(subtract_with_borrow)),
    (
        "v_subrev_co_ci_u32",
        Lanewise::CarryIn(|a, b, borrow| subtract_with_borrow(b, a, borrow)),
    ),
    ("v_cndmask_b32", Lanewise::Select),
    (
        "v_cvt_pkrtz_f16_f32",
        Lanewise::Checked(pack_halves, PACKED_HALF),
    ),
];

/// A lane's compare result from source 0 and source 1.
pub type Compare = fn(u32, u32) -> bool;

/// The 32-bit integer compares, by name after `v_cmp_`/`v_cmpx_`.
pub const COMPARES: &[(&str, Compare)] = &[
    ("f_i32", |_, _| false),
    ("lt_i32", |a, b| (a as i32) < (b as i32)),
    ("eq_i32", |a, b| a == b),
    ("le_i32", |a, b| (a as i32) <= (b as i32)),
    ("gt_i32", |a, b| (a as i32) > (b as i32)),
    ("ne_i32", |a, b| a != b),
    ("ge_i32", |a, b| (a as i32) >= (b as i32)),
    ("t_i32", |_, _| true),
    ("f_u32", |_, _| false),
    ("lt_u32", |a, b| a < b),
    ("eq_u32", |a, b| a == b),
    ("le_u32", |a, b| a <= b),
    ("gt_u32", |a, b| a > b),
    ("ne_u32", |a, b| a != b),
    ("ge_u32", |a, b| a >= b),
    ("t_u32", |_, _| true),
];

/// A lane-wise opcode by name (see [`base_name`](crate::base_name)), and
/// whether it writes EXEC (`v_cmpx`).
pub fn lanewise(name: &str) -> Option<(Lanewise, bool)> {
    if let Some((_, op)) = LANEWISE.iter().find(|(n, _)| *n == name) {
        return Some((*op, false));
    }
    if let Some((_, op)) = float::OPS.iter().find(|(n, _)| *n == name) {
        return Some((Lanewise::Float(*op), false));
    }
    let (condition, writes_exec) = match name.strip_prefix("v_cmpx_") {
        Some(condition) => (condition, true),
        None => (name.strip_prefix("v_cmp_")?, false),
    };
    if let Some(relations) = float::COMPARES.iter().position(|n| *n == condition) {
        return Some((Lanewise::FloatCompare(relations as u8), writes_exec));
    }
    let (_, compare) = COMPARES.iter().find(|(n, _)| *n == condition)?;
    Some((Lanewise::Compare(*compare), writes_exec))
}

/// One half's results of a lane-wise instruction.
#[derive(Clone, Copy, Default)]
struct HalfResult {
    /// The destination's new value in each lane written.
    values: [u32; HALF_LANES],
    /// The lanes whose destination is written.
    written: u32,
    /// The half's lane-mask bits.
    mask: u32,
}

impl Wave64 {
    /// A VOP1, VOP2, VOPC or VOP3 instruction.
    pub(crate) fn vector(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        match name {
            "v_nop" => Ok(()),
            "v_readlane_b32" => self.read_lane(inst),
            "v_readfirstlane_b32" => self.read_first_lane(inst),
            "v_writelane_b32" => self.write_lane(inst),
            "v_permlane16_b32" => self.permute_rows(inst, false),
            "v_permlanex16_b32" => self.permute_rows(inst, true),
            _ => {
                let (op, writes_exec) = lanewise(name).ok_or(Refusal::Opcode)?;
                self.lanewise(inst, op, writes_exec)
            }
        }
    }

    /// A lane-wise instruction: each half computes its lanes, then the mask
    /// destination, the VGPR destination and EXEC are written, in that
    /// order (the scalar write is the only one that can be refused).
    fn lanewise(
        &mut self,
        inst: &Instruction,
        op: Lanewise,
        writes_exec: bool,
    ) -> Result<(), Refusal> {
        modifiers(inst, 0, float_result(op))?;
        let dpp = matches!(inst.modifiers, Modifiers::Dpp16(_) | Modifiers::Dpp8(_));
        // No float compare's table entry has DPP today: named so that one
        // given it is refused too.
        let refuses_values = matches!(
            op,
            Lanewise::Checked(..) | Lanewise::Float(_) | Lanewise::FloatCompare(_)
        );
        if dpp && refuses_values {
            return Err(Refusal::Modifier("DPP on an opcode that refuses a value"));
        }
        if writes_exec {
            refuse_cmpx_destination_field(inst)?;
        }
        let (destinations, sources) = split(inst);
        let vector_dst = destinations
            .iter()
            .find(|o| matches!(o.value, Value::Vgpr { .. }));
        let third = op.third_value(vector_dst, sources);
        let vector_dst = vector_dst.map(vgpr).transpose()?;
        let mask_dst = destinations
            .iter()
            .find(|o| !matches!(o.value, Value::Vgpr { .. }));
        // A third value is a lane's, not a mask.
        let mask_in = match sources.get(MASK_SOURCE) {
            Some(mask) if op.third().is_none() => self.read(inst, mask)?,
            _ => 0,
        };
        let writes_mask = mask_dst.is_some() || writes_exec;
        // What the sources and the mask destination name is checked before
        // any lane runs, so a refusal for it does not depend on EXEC.
        self.check_sources(inst, sources, third)?;
        if let Some(dst) = mask_dst {
            Register::written(inst, dst)?;
        }
        let mut results = [HalfResult::default(); HALVES];
        for half in Half::BOTH {
            results[half.index()] =
                self.lanewise_half(inst, op, (sources, third), mask_in, half, writes_mask)?;
        }
        let mask = Half::join(results.map(|r| r.mask));
        if let Some(dst) = mask_dst {
            self.write(inst, dst, mask)?;
        }
        if let Some(reg) = vector_dst {
            for half in Half::BOTH {
                let result = &results[half.index()];
                for lane in (0..HALF_LANES).filter(|l| lane_set(result.written, *l)) {
                    self.set_vgpr_in(half, reg, lane, result.values[lane]);
                }
            }
        }
        if writes_exec {
            self.exec = mask;
        }
        Ok(())
    }

    /// One half of a lane-wise instruction, from the state before it.
    fn lanewise_half(
        &self,
        inst: &Instruction,
        op: Lanewise,
        (sources, third): (&[Operand], Option<&Operand>),
        mask_in: u64,
        half: Half,
        writes_mask: bool,
    ) -> Result<HalfResult, Refusal> {
        let clamp = clamps(inst);
        let exec = half.bits(self.exec);
        let mask_in = half.bits(mask_in);
        let src0 = sources.first().ok_or(Refusal::Operand)?;
        let mut out = HalfResult::default();
        for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
            let Some(a) = self.source0(inst, src0, half, lane)? else {
                if writes_mask {
                    return Err(MASK_BIT_OF_DISABLED_LANE);
                }
                continue;
            };
            let rest = [sources.get(1), third].map(|source| match source {
                Some(op) => self.lane_value(inst, op, half, lane),
                None => Ok(0),
            });
            let values = [a, rest[0]?, rest[1]?];
            let (value, bit) = op.apply(half.wave_lane(lane), values, lane_set(mask_in, lane))?;
            // Only a float result is clamped (`modifiers`).
            let value = match value {
                Some(value) if clamp => Some(float::clamped(value)?),
                value => value,
            };
            if let Some(value) = value {
                out.values[lane] = value;
                out.written |= 1 << lane;
            }
            if bit == Some(true) {
                out.mask |= 1 << lane;
            }
        }
        Ok(out)
    }

    /// Refuses what the sources name, as running a lane would.
    fn check_sources(
        &self,
        inst: &Instruction,
        sources: &[Operand],
        third: Option<&Operand>,
    ) -> Result<(), Refusal> {
        let src0 = sources.first().ok_or(Refusal::Operand)?;
        match &inst.modifiers {
            Modifiers::Dpp16(dpp) => {
                dpp16_ctrl(dpp)?;
                vgpr(src0)?;
            }
            Modifiers::Dpp8(_) => {
                vgpr(src0)?;
            }
            _ => {
                self.lane_value(inst, src0, Half::Low, 0)?;
            }
        }
        for source in sources.get(1).into_iter().chain(third) {
            self.lane_value(inst, source, Half::Low, 0)?;
        }
        Ok(())
    }

    /// Source 0 of `lane`, moved across lanes by DPP16 or DPP8; `None`
    /// where DPP disables the lane's write.
    fn source0(
        &self,
        inst: &Instruction,
        src0: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<Option<u32>, Refusal> {
        match &inst.modifiers {
            Modifiers::Dpp16(dpp) => self.dpp16(dpp, src0, half, lane),
            Modifiers::Dpp8(dpp) => self.dpp8(dpp, src0, half, lane).map(Some),
            _ => self.lane_value(inst, src0, half, lane).map(Some),
        }
    }
}

/// The lane-movement control of a DPP16 instruction; a reserved control is
/// refused.
pub fn dpp16_ctrl(dpp: &Dpp16) -> Result<DppCtrl, Refusal> {
    DppCtrl::from_bits(dpp.ctrl).ok_or(Refusal::Modifier("dpp_ctrl"))
}

/// Refuses a `v_cmpx_e64` whose destination field is not `exec_lo`: llvm-mc
/// encodes `exec_lo` there and ignores the field when decoding, but what
/// the hardware does with another value is not established.
fn refuse_cmpx_destination_field(inst: &Instruction) -> Result<(), Refusal> {
    let exec_lo = Value::Special {
        reg: Special::ExecLo,
        count: 1,
    };
    match inst.modifiers {
        Modifiers::Vop3 {
            unused_dst: Some(code),
            ..
        } if Value::from_code(u16::from(code), 1, 0) != Ok(exec_lo) => Err(Refusal::Unestablished(
            "a v_cmpx_e64 destination field other than exec_lo",
        )),
        _ => Ok(()),
    }
}

/// The destinations of a vector or DS instruction (the operands llvm-mc
/// prints before its first source), and its sources.
pub fn split(inst: &Instruction) -> (&[Operand], &[Operand]) {
    let first_source = inst
        .operands
        .iter()
        .position(|o| !matches!(o.field, Field::Vdst | Field::Sdst | Field::Vcc))
        .unwrap_or(inst.operands.len());
    inst.operands.split_at(first_source)
}

/// Whether `inst` clamps its result to 0..1: a VOP3 clamp bit. Only read
/// once [`Wave64::refusal`] has passed, which leaves the bit to float
/// results.
pub fn clamps(inst: &Instruction) -> bool {
    matches!(inst.modifiers, Modifiers::Vop3 { clamp: true, .. })
}

/// Whether `op` is a float opcode, and then whether its result is a float.
fn float_result(op: Lanewise) -> Option<bool> {
    match op {
        Lanewise::Float(op) => Some(op.clamps),
        Lanewise::FloatCompare(_) => Some(false),
        _ => None,
    }
}

/// The VOP3 abs and neg bits the sources of `inst` report: one bit a
/// source, where the opcode's table entry has the modifier.
fn source_bits(inst: &Instruction) -> (u8, u8) {
    let (_, sources) = split(inst);
    let bits = |set: fn(&InputMods) -> bool| {
        let sources = sources.iter().enumerate();
        sources.fold(0, |bits, (i, op)| bits | u8::from(set(&op.input)) << i)
    };
    (bits(|input| input.abs), bits(|input| input.neg))
}

/// Refuses the modifiers the interpreter does not apply: SDWA, source
/// modifiers (DPP16's too, which integer opcodes do not report), and any
/// VOP3 clamp, omod, abs or neg bit, or op_sel bit outside `op_sel_used`.
pub(crate) fn plain(inst: &Instruction, op_sel_used: u8) -> Result<(), Refusal> {
    modifiers(inst, op_sel_used, None)
}

/// As [`plain`], but for a float opcode (`float_result`: whether its
/// result is a float): there the abs and neg of a source are applied where
/// the opcode's table entry has them, and so is a clamp of a float result.
/// A bit set where the entry has none is still refused, and so are omod,
/// which the hardware ignores under one float mode, and sext.
fn modifiers(
    inst: &Instruction,
    op_sel_used: u8,
    float_result: Option<bool>,
) -> Result<(), Refusal> {
    let (abs_applied, neg_applied) = match float_result {
        Some(_) => source_bits(inst),
        None => (0, 0),
    };
    // Every float result's table entry has the clamp today: checked so
    // that one without it has the bit refused, as abs and neg are.
    let clamp_applied = float_result == Some(true) && inst.info.mods.contains(Mods::CLAMP);
    match inst.modifiers {
        Modifiers::Sdwa(_) => return Err(Refusal::Modifier("sdwa")),
        Modifiers::Dpp16(Dpp16 {
            source_mods: true, ..
        }) => return Err(Refusal::Modifier("DPP16 source neg or abs")),
        _ => {}
    }
    if let Modifiers::Vop3 {
        clamp,
        omod,
        op_sel,
        abs,
        neg,
        high,
        ..
    } = inst.modifiers
    {
        let unused = [
            (clamp && !clamp_applied, "clamp"),
            (omod != 0, "omod"),
            (op_sel & !op_sel_used != 0, "op_sel"),
            (abs != abs_applied, "abs"),
            (neg != neg_applied, "neg"),
            (high, "high"),
        ];
        if let Some((_, name)) = unused.iter().find(|(set, _)| *set) {
            return Err(Refusal::Modifier(name));
        }
    }
    let refused = |input: &InputMods| match float_result {
        // No float opcode's table entry has sext outside SDWA today.
        Some(_) => input.sext,
        None => *input != InputMods::default(),
    };
    if inst.operands.iter().any(|o| refused(&o.input)) {
        return Err(Refusal::Modifier("source abs, neg or sext"));
    }
    Ok(())
}
