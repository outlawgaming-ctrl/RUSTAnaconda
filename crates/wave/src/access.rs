//! Reading and writing operands: scalar values (registers, special
//! registers, constants) and the 32-bit value an operand gives each lane.

use crate::{Half, Refusal, Wave64};
use anaconda_rdna::table::LiteralClass;
use anaconda_rdna::{Instruction, Operand, Special, Value};

/// Bits in a dword.
pub(crate) const DWORD_BITS: u32 = 32;
/// The low dword of a 64-bit value.
pub(crate) const LOW_DWORD: u64 = 0xffff_ffff;
/// The sign bit of a dword.
const DWORD_SIGN: u32 = 1 << 31;
/// Dwords in a 64-bit operand.
const PAIR: u8 = 2;

impl Wave64 {
    /// The value of scalar operand `op` of `inst`: one dword, or two for a
    /// 64-bit or lane-mask operand, zero-extended.
    pub(crate) fn read(&self, inst: &Instruction, op: &Operand) -> Result<u64, Refusal> {
        let wide = wide(inst, op)?;
        let narrow = |value: u64| if wide { value } else { value & LOW_DWORD };
        Ok(match op.value {
            Value::Sgpr {
                first, misaligned, ..
            } => {
                let first = first_sgpr(first, misaligned)?;
                let low = u64::from(self.sgprs[first]);
                if wide {
                    low | u64::from(self.sgprs[first + 1]) << DWORD_BITS
                } else {
                    low
                }
            }
            Value::Special { reg, .. } => narrow(self.special(reg)?),
            Value::InlineInt(n) => narrow(i64::from(n) as u64),
            Value::InlineFloat(c) if wide => c.double_bits(),
            Value::InlineFloat(c) => u64::from(c.single_bits()),
            Value::Literal(bits) => literal(bits, wide, op.consts.literal)?,
            _ => return Err(Refusal::Operand),
        })
    }

    /// A special register's value, 64 bits for VCC and EXEC.
    fn special(&self, reg: Special) -> Result<u64, Refusal> {
        Ok(match reg {
            Special::VccLo => self.vcc,
            Special::VccHi => self.vcc >> DWORD_BITS,
            Special::ExecLo => self.exec,
            Special::ExecHi => self.exec >> DWORD_BITS,
            Special::M0 => u64::from(self.m0),
            Special::Null => 0,
            Special::Vccz => u64::from(self.vcc == 0),
            Special::Execz => u64::from(self.exec == 0),
            Special::Scc => u64::from(self.scc),
            _ => return Err(Refusal::Operand),
        })
    }

    /// Writes `value` to scalar destination `op` of `inst`: its low dword,
    /// or both for a 64-bit or lane-mask operand. `null` drops it.
    pub(crate) fn write(
        &mut self,
        inst: &Instruction,
        op: &Operand,
        value: u64,
    ) -> Result<(), Refusal> {
        let wide = wide(inst, op)?;
        match op.value {
            Value::Sgpr {
                first, misaligned, ..
            } => {
                let first = first_sgpr(first, misaligned)?;
                self.sgprs[first] = value as u32;
                if wide {
                    self.sgprs[first + 1] = (value >> DWORD_BITS) as u32;
                }
            }
            Value::Special { reg, .. } => match reg {
                Special::VccLo => set_low(&mut self.vcc, value, wide),
                Special::VccHi => set_high(&mut self.vcc, value),
                Special::ExecLo => set_low(&mut self.exec, value, wide),
                Special::ExecHi => set_high(&mut self.exec, value),
                Special::M0 => self.m0 = value as u32,
                Special::Null => {}
                _ => return Err(Refusal::Operand),
            },
            _ => return Err(Refusal::Operand),
        }
        Ok(())
    }

    /// The 32-bit value `op` gives lane `lane` of `half`: its VGPR there,
    /// or the scalar value every lane reads.
    pub(crate) fn lane_value(
        &self,
        inst: &Instruction,
        op: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<u32, Refusal> {
        if wide(inst, op)? {
            return Err(Refusal::Operand);
        }
        match op.value {
            Value::Vgpr { .. } => Ok(self.vgpr_in(half, vgpr(op)?, lane)),
            _ => Ok(self.read(inst, op)? as u32),
        }
    }
}

/// The first SGPR of a tuple. A misaligned tuple is refused: llvm-mc
/// prints it as the aligned tuple, but what the hardware reads or writes
/// for it is not established.
fn first_sgpr(first: u8, misaligned: bool) -> Result<usize, Refusal> {
    if misaligned {
        return Err(Refusal::Unestablished("a misaligned SGPR tuple"));
    }
    Ok(usize::from(first))
}

/// The VGPR a 32-bit operand names; VGPR tuples are not modelled.
pub(crate) fn vgpr(op: &Operand) -> Result<u8, Refusal> {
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
