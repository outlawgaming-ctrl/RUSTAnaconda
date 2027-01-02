//! Reading and writing operands: scalar values (registers, special
//! registers, constants) and the 32-bit value an operand gives each lane.
//!
//! What an operand names is worked out apart from the wave ([`Source`],
//! [`Register`], [`LaneSource`]), so the translator resolves operands, and
//! refuses them, by the same rules.

use crate::{float, Half, Refusal, Wave64};
use anaconda_rdna::table::LiteralClass;
use anaconda_rdna::{Instruction, Operand, Special, Value};

/// Bits in a dword.
pub const DWORD_BITS: u32 = 32;
/// The low dword of a 64-bit value.
pub(crate) const LOW_DWORD: u64 = 0xffff_ffff;
/// The sign bit of a dword.
const DWORD_SIGN: u32 = 1 << 31;
/// Dwords in a 64-bit operand.
const PAIR: u8 = 2;

/// A scalar register the interpreter reads and writes. An operand of two
/// dwords names the register and the dword after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    /// SGPR `n`.
    Sgpr(usize),
    /// VCC's low dword.
    VccLo,
    /// VCC's high dword.
    VccHi,
    /// EXEC's low dword.
    ExecLo,
    /// EXEC's high dword.
    ExecHi,
    /// M0.
    M0,
    /// `null`: reads 0, and a write to it is dropped.
    Null,
}

impl Register {
    /// The register scalar destination `op` of `inst` names, and whether
    /// the operand is two dwords (a 64-bit operand or a lane mask).
    pub fn written(inst: &Instruction, op: &Operand) -> Result<(Register, bool), Refusal> {
        let wide = wide(inst, op)?;
        match named(&op.value)? {
            Some(Source::Register(register)) => Ok((register, wide)),
            _ => Err(Refusal::Operand),
        }
    }
}

/// What a scalar source reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A register.
    Register(Register),
    /// 1 when VCC is zero.
    Vccz,
    /// 1 when EXEC is zero.
    Execz,
    /// SCC.
    Scc,
    /// An inline or literal constant, at the operand's width.
    Constant(u64),
}

impl Source {
    /// What scalar operand `op` of `inst` reads, and whether the operand is
    /// two dwords (a 64-bit operand or a lane mask).
    pub fn of(inst: &Instruction, op: &Operand) -> Result<(Source, bool), Refusal> {
        let wide = wide(inst, op)?;
        let source = match (named(&op.value)?, &op.value) {
            (Some(source), _) => source,
            (None, Value::InlineInt(n)) if wide => Source::Constant(i64::from(*n) as u64),
            (None, Value::InlineInt(n)) => Source::Constant(i64::from(*n) as u64 & LOW_DWORD),
            (None, Value::InlineFloat(c)) if wide => Source::Constant(c.double_bits()),
            (None, Value::InlineFloat(c)) if op.consts.literal == LiteralClass::F16 => {
                Source::Constant(c.half_bits().into())
            }
            (None, Value::InlineFloat(c)) => Source::Constant(u64::from(c.single_bits())),
            (None, Value::Literal(bits)) => {
                Source::Constant(literal(*bits, wide, op.consts.literal)?)
            }
            _ => return Err(Refusal::Operand),
        };
        Ok((source, wide))
    }
}

/// The register or special value `value` names; `None` for anything else.
fn named(value: &Value) -> Result<Option<Source>, Refusal> {
    Ok(Some(match *value {
        Value::Sgpr {
            first, misaligned, ..
        } => Source::Register(Register::Sgpr(first_sgpr(first, misaligned)?)),
        Value::Special { reg, .. } => special(reg)?,
        _ => return Ok(None),
    }))
}

/// What a special register reads.
fn special(reg: Special) -> Result<Source, Refusal> {
    Ok(match reg {
        Special::VccLo => Source::Register(Register::VccLo),
        Special::VccHi => Source::Register(Register::VccHi),
        Special::ExecLo => Source::Register(Register::ExecLo),
        Special::ExecHi => Source::Register(Register::ExecHi),
        Special::M0 => Source::Register(Register::M0),
        Special::Null => Source::Register(Register::Null),
        Special::Vccz => Source::Vccz,
        Special::Execz => Source::Execz,
        Special::Scc => Source::Scc,
        _ => return Err(Refusal::Operand),
    })
}

/// What a vector source gives a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneSource {
    /// The lane's own value of this VGPR.
    Vgpr(u8),
    /// The low dword of a scalar source, the same for every lane.
    Scalar(Source),
}

impl LaneSource {
    /// What 32-bit operand `op` of `inst` gives each lane.
    pub fn of(inst: &Instruction, op: &Operand) -> Result<LaneSource, Refusal> {
        if wide(inst, op)? {
            return Err(Refusal::Operand);
        }
        match op.value {
            Value::Vgpr { .. } => vgpr(op).map(LaneSource::Vgpr),
            _ => Source::of(inst, op).map(|(source, _)| LaneSource::Scalar(source)),
        }
    }
}

impl Wave64 {
    /// The value of scalar operand `op` of `inst`: one dword, or two for a
    /// 64-bit or lane-mask operand, zero-extended.
    pub(crate) fn read(&self, inst: &Instruction, op: &Operand) -> Result<u64, Refusal> {
        let (source, wide) = Source::of(inst, op)?;
        Ok(self.value(source, wide))
    }

    /// The value of `source`: its low dword, or two dwords when `wide`.
    fn value(&self, source: Source, wide: bool) -> u64 {
        let value = match source {
            Source::Register(Register::Sgpr(first)) if wide => {
                u64::from(self.sgprs[first]) | u64::from(self.sgprs[first + 1]) << DWORD_BITS
            }
            Source::Register(Register::Sgpr(first)) => u64::from(self.sgprs[first]),
            Source::Register(Register::VccLo) => self.vcc,
            Source::Register(Register::VccHi) => self.vcc >> DWORD_BITS,
            Source::Register(Register::ExecLo) => self.exec,
            Source::Register(Register::ExecHi) => self.exec >> DWORD_BITS,
            Source::Register(Register::M0) => u64::from(self.m0),
            Source::Register(Register::Null) => 0,
            Source::Vccz => u64::from(self.vcc == 0),
            Source::Execz => u64::from(self.exec == 0),
            Source::Scc => u64::from(self.scc),
            Source::Constant(value) => value,
        };
        if wide {
            value
        } else {
            value & LOW_DWORD
        }
    }

    /// Writes `value` to scalar destination `op` of `inst`: its low dword,
    /// or both for a 64-bit or lane-mask operand. `null` drops it.
    pub(crate) fn write(
        &mut self,
        inst: &Instruction,
        op: &Operand,
        value: u64,
    ) -> Result<(), Refusal> {
        let (register, wide) = Register::written(inst, op)?;
        match register {
            Register::Sgpr(first) => {
                self.sgprs[first] = value as u32;
                if wide {
                    self.sgprs[first + 1] = (value >> DWORD_BITS) as u32;
                }
            }
            Register::VccLo => set_low(&mut self.vcc, value, wide),
            Register::VccHi => set_high(&mut self.vcc, value),
            Register::ExecLo => set_low(&mut self.exec, value, wide),
            Register::ExecHi => set_high(&mut self.exec, value),
            Register::M0 => self.m0 = value as u32,
            Register::Null => {}
        }
        Ok(())
    }

    /// Writes `values` to the SGPRs from `first` on: the destination of a
    /// pointer load, which may be wider than [`Register::written`] allows.
    pub(crate) fn store_sgprs(&mut self, first: usize, values: &[u32]) {
        self.sgprs[first..first + values.len()].copy_from_slice(values);
    }

    /// The 32-bit value `op` gives lane `lane` of `half`: its VGPR there,
    /// or the scalar value every lane reads, with the operand's abs and
    /// neg. Only a float opcode gets this far with either set.
    pub(crate) fn lane_value(
        &self,
        inst: &Instruction,
        op: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<u32, Refusal> {
        let bits = match LaneSource::of(inst, op)? {
            LaneSource::Vgpr(reg) => self.vgpr_in(half, reg, lane),
            LaneSource::Scalar(source) => self.value(source, false) as u32,
        };
        Ok(if op.consts.literal == LiteralClass::F16 {
            float::modified_half(bits, op.input)
        } else {
            float::modified(bits, op.input)
        })
    }
}

/// The first SGPR of a tuple. A misaligned tuple is refused: llvm-mc
/// prints it as the aligned tuple, but what the hardware reads or writes
/// for it is not established.
pub(crate) fn first_sgpr(first: u8, misaligned: bool) -> Result<usize, Refusal> {
    if misaligned {
        return Err(Refusal::Unestablished("a misaligned SGPR tuple"));
    }
    Ok(usize::from(first))
}

/// The VGPR a 32-bit operand names; VGPR tuples are not modelled.
pub fn vgpr(op: &Operand) -> Result<u8, Refusal> {
    match op.value {
        Value::Vgpr { first, count: 1 } => Ok(first),
        _ => Err(Refusal::Operand),
    }
}

/// Whether `op` holds two dwords in a wave of 64: a 64-bit operand or a
/// lane mask. Wider scalar tuples are not modelled.
fn wide(inst: &Instruction, op: &Operand) -> Result<bool, Refusal> {
    let Some(slot) = inst.info.slot(op.field) else {
        return Ok(false);
    };
    match slot.dwords {
        _ if slot.lane_mask => Ok(true),
        0 | 1 => Ok(false),
        PAIR => Ok(true),
        _ => Err(Refusal::Operand),
    }
}

/// A 32-bit literal as a source of `class`: a 64-bit float's high dword, or
/// an integer zero-extended. Bit 31 of a literal in a 64-bit integer operand
/// is refused: whether the hardware sign- or zero-extends it is not
/// established.
fn literal(bits: u32, wide: bool, class: LiteralClass) -> Result<u64, Refusal> {
    match class {
        _ if !wide => Ok(u64::from(bits)),
        LiteralClass::F64 => Ok(u64::from(bits) << DWORD_BITS),
        _ if bits & DWORD_SIGN == 0 => Ok(u64::from(bits)),
        _ => Err(Refusal::Unestablished(
            "a literal with bit 31 set in a 64-bit integer operand",
        )),
    }
}

/// Sets the low dword of a 64-bit register, or all of it when `wide`.
fn set_low(reg: &mut u64, value: u64, wide: bool) {
    *reg = if wide {
        value
    } else {
        *reg & !LOW_DWORD | value & LOW_DWORD
    };
}

/// Sets the high dword of a 64-bit register.
fn set_high(reg: &mut u64, value: u64) {
    *reg = *reg & LOW_DWORD | (value & LOW_DWORD) << DWORD_BITS;
}
