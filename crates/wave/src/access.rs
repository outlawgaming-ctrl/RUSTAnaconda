//! Reading and writing operands: scalar values (registers, special
//! registers, constants) and the 32-bit value an operand gives each lane.
//!
//! What an operand names is worked out apart from the wave ([`Source`],
//! [`Register`], [`LaneSource`]), so the translator resolves operands, and
//! refuses them, by the same rules.

use crate::{base_name, float, Half, Refusal, Wave64};
use anaconda_rdna::table::LiteralClass;
use anaconda_rdna::{Instruction, Operand, Special, Value, Wave};

/// Bits in a dword.
pub const DWORD_BITS: u32 = 32;
/// The low dword of a 64-bit value.
pub(crate) const LOW_DWORD: u64 = 0xffff_ffff;
/// The sign bit of a dword.
const DWORD_SIGN: u32 = 1 << 31;
/// Dwords in a 64-bit operand.
const PAIR: u8 = 2;

/// What the interpreter gives an instruction of a wave of 32 lanes that
/// names EXEC's upper half: the vendor's guide says such a wave ignores it
/// (CREDITS.md), and not what a read of it gives. VCC's upper half is an
/// ordinary register there, which the guide keeps in the SGPR file.
pub const EXEC_UPPER: Refusal = Refusal::Unestablished("EXEC's upper half in a wave of 32 lanes");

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
    /// the operand is two dwords (a 64-bit operand, or a lane mask in a
    /// wave of 64 lanes).
    pub fn written(inst: &Instruction, op: &Operand) -> Result<(Register, bool), Refusal> {
        let wide = wide(inst, op)?;
        match named(inst, &op.value, wide)? {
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
    /// 1 when VCC is zero, in a wave of this size: a wave of 32 lanes
    /// looks at its low half alone.
    Vccz(Wave),
    /// 1 when EXEC is zero.
    Execz,
    /// SCC.
    Scc,
    /// An inline or literal constant, at the operand's width.
    Constant(u64),
}

impl Source {
    /// What scalar operand `op` of `inst` reads, and whether the operand is
    /// two dwords (a 64-bit operand, or a lane mask in a wave of 64 lanes).
    pub fn of(inst: &Instruction, op: &Operand) -> Result<(Source, bool), Refusal> {
        let wide = wide(inst, op)?;
        let source = match (named(inst, &op.value, wide)?, &op.value) {
            (Some(source), _) => source,
            (None, Value::InlineInt(n)) if wide => Source::Constant(i64::from(*n) as u64),
            (None, Value::InlineInt(n)) => Source::Constant(i64::from(*n) as u64 & LOW_DWORD),
            (None, Value::InlineFloat(c)) if wide => Source::Constant(c.double_bits()),
            (None, Value::InlineFloat(c))
                if matches!(op.consts.literal, LiteralClass::F16 | LiteralClass::V2F16) =>
            {
                Source::Constant(c.half_bits().into())
            }
            (None, Value::InlineFloat(c)) => Source::Constant(u64::from(c.single_bits())),
            (None, Value::Literal(bits)) => {
                let name = base_name(inst.info.name);
                Source::Constant(literal(*bits, wide, op.consts.literal, name)?)
            }
            _ => return Err(Refusal::Operand),
        };
        Ok((source, wide))
    }
}

/// The register or special value operand value `value` of `inst`, two
/// dwords when `wide`, names; `None` for anything else.
fn named(inst: &Instruction, value: &Value, wide: bool) -> Result<Option<Source>, Refusal> {
    Ok(Some(match *value {
        Value::Sgpr {
            first, misaligned, ..
        } => Source::Register(Register::Sgpr(first_sgpr(first, misaligned)?)),
        Value::Special { reg, .. } => {
            let upper = reg == Special::ExecHi || reg == Special::ExecLo && wide;
            if upper && inst.wave == Wave::Wave32 {
                return Err(EXEC_UPPER);
            }
            special(reg, inst.wave)?
        }
        _ => return Ok(None),
    }))
}

/// What a special register reads in a wave of size `wave`.
fn special(reg: Special, wave: Wave) -> Result<Source, Refusal> {
    Ok(match reg {
        Special::VccLo => Source::Register(Register::VccLo),
        Special::VccHi => Source::Register(Register::VccHi),
        Special::ExecLo => Source::Register(Register::ExecLo),
        Special::ExecHi => Source::Register(Register::ExecHi),
        Special::M0 => Source::Register(Register::M0),
        Special::Null => Source::Register(Register::Null),
        Special::Vccz => Source::Vccz(wave),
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
    /// wide operand ([`Source::of`]), zero-extended.
    pub(crate) fn read(&self, inst: &Instruction, op: &Operand) -> Result<u64, Refusal> {
        let (source, wide) = Source::of(inst, op)?;
        Ok(self.value(source, wide))
    }

    /// The value of `source`: its low dword, or two dwords when `wide`.
    pub(crate) fn value(&self, source: Source, wide: bool) -> u64 {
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
            Source::Vccz(wave) => u64::from(self.vcc_zero(wave)),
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

    /// Whether the VCC of a wave of size `wave` is zero: in one of 32 lanes
    /// its low half alone.
    pub(crate) fn vcc_zero(&self, wave: Wave) -> bool {
        match wave {
            Wave::Wave32 => self.vcc as u32 == 0,
            Wave::Wave64 => self.vcc == 0,
        }
    }

    /// Writes `value` to scalar destination `op` of `inst`: its low dword,
    /// or both for a wide operand ([`Register::written`]). `null` drops it.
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

/// What a source that is the high word of an inline constant gives: a half
/// float one has its value in the low word, and this generation's guide does
/// not say what the other then holds (the next one's says zeros, CREDITS.md).
pub const INLINE_HIGH_WORD: Refusal =
    Refusal::Unestablished("the high word of an inline constant other than 0");

/// Refuses `source` as a half float from its high word where that is an
/// inline constant's ([`INLINE_HIGH_WORD`]). A literal has both words.
pub(crate) fn has_high_word(source: &Operand) -> Result<(), Refusal> {
    match source.value {
        Value::InlineInt(0) => Ok(()),
        Value::InlineInt(_) | Value::InlineFloat(_) => Err(INLINE_HIGH_WORD),
        _ => Ok(()),
    }
}

/// The two VGPRs a 64-bit operand names, its low dword's first.
pub fn vgpr_pair(op: &Operand) -> Result<[u8; PAIR as usize], Refusal> {
    match op.value {
        Value::Vgpr { first, count: PAIR } => {
            let second = first.checked_add(1).ok_or(Refusal::Operand)?;
            Ok([first, second])
        }
        _ => Err(Refusal::Operand),
    }
}

/// What a vector source of two dwords gives a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LanePair {
    /// The lane's own values of these VGPRs, the low dword's first.
    Vgprs([u8; PAIR as usize]),
    /// A scalar source, the same for every lane.
    Scalar(Source),
}

impl LanePair {
    /// What 64-bit operand `op` of `inst` gives each lane.
    pub fn of(inst: &Instruction, op: &Operand) -> Result<LanePair, Refusal> {
        match op.value {
            Value::Vgpr { .. } => vgpr_pair(op).map(LanePair::Vgprs),
            _ => match Source::of(inst, op)? {
                (source, true) => Ok(LanePair::Scalar(source)),
                _ => Err(Refusal::Operand),
            },
        }
    }
}

/// The VGPR a 32-bit operand names.
pub fn vgpr(op: &Operand) -> Result<u8, Refusal> {
    match op.value {
        Value::Vgpr { first, count: 1 } => Ok(first),
        _ => Err(Refusal::Operand),
    }
}

/// Whether `op` holds two dwords: a 64-bit operand, or a lane mask in a
/// wave of 64 lanes. Wider scalar tuples are not modelled.
fn wide(inst: &Instruction, op: &Operand) -> Result<bool, Refusal> {
    let Some(slot) = inst.info.slot(op.field) else {
        return Ok(false);
    };
    match slot.dwords {
        _ if slot.lane_mask => Ok(inst.wave.mask_dwords() == PAIR),
        0 | 1 => Ok(false),
        PAIR => Ok(true),
        _ => Err(Refusal::Operand),
    }
}

/// A 32-bit literal as a source of `class` of opcode `name`: a 64-bit float's
/// high dword, or an integer. In a 64-bit integer operand of a vector opcode
/// its sign is extended as the opcode's type says (the guide's §6.2.1). With
/// bit 31 set it is refused where the type is neither (`b64`) or the opcode a
/// scalar one, of which the guide says nothing.
fn literal(bits: u32, wide: bool, class: LiteralClass, name: &str) -> Result<u64, Refusal> {
    match class {
        _ if !wide => Ok(u64::from(bits)),
        LiteralClass::F64 => Ok(u64::from(bits) << DWORD_BITS),
        _ if bits & DWORD_SIGN == 0 => Ok(u64::from(bits)),
        _ if name.starts_with("v_") && name.ends_with("_i64") => Ok(i64::from(bits as i32) as u64),
        _ if name.starts_with("v_") && name.ends_with("_u64") => Ok(u64::from(bits)),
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
