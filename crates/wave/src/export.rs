//! What a vertex or pixel shader's wave hands on: its exports.
//!
//! `exp` sends up to four dwords per lane to a target: a colour (`mrt0`
//! ..`mrt7`), a position (`pos0`..`pos3`) or a parameter the pixel shaders
//! interpolate (`param0`..`param31`). What the hardware makes of the
//! dwords (two half floats each with `compr`, the valid mask with `vm`) is
//! the consumer's to establish, so an export is recorded as the
//! instruction gives it: its fields, the lanes active and each source's
//! dword in each of those lanes.

use crate::access::vgpr;
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{
    Export, Instruction, Modifiers, Value, EXP_MRT_LAST, EXP_PARAM_FIRST, EXP_PARAM_LAST,
    EXP_POS_FIRST,
};

/// Sources of an export.
pub const SOURCES: usize = 4;
/// Position targets: `pos0`..`pos3`.
const POSITIONS: u8 = 4;

/// What the interpreter gives an export to a target already exported, or
/// one after the `done` export of its kind: what the hardware does then
/// is not established.
pub const REPEATED: Refusal = Refusal::Unestablished(
    "a second export to one target, or one after the done export of its kind",
);

/// The kinds of export target; `done` ends the exports of one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `mrt0`..`mrt7`.
    Colour,
    /// `pos0`..`pos3`.
    Position,
    /// `param0`..`param31`.
    Parameter,
}

impl Kind {
    /// The kind of export target `target`; `None` for the targets not
    /// modelled (`mrtz`, `null`, `pos4`, `prim` and those with no name).
    pub fn of(target: u8) -> Option<Kind> {
        match target {
            0..=EXP_MRT_LAST => Some(Kind::Colour),
            t if (EXP_POS_FIRST..EXP_POS_FIRST + POSITIONS).contains(&t) => Some(Kind::Position),
            EXP_PARAM_FIRST..=EXP_PARAM_LAST => Some(Kind::Parameter),
            _ => None,
        }
    }
}

/// An `exp` instruction: its fields, its target's kind, and the VGPR each
/// source reads (`None` for `off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The instruction's fields.
    pub how: Export,
    /// Its target's kind.
    pub kind: Kind,
    /// The VGPR of each source, as the decoder gives them: with `compr`,
    /// sources 0 and 1 name one register and 2 and 3 another.
    pub sources: [Option<u8>; SOURCES],
}

impl Plan {
    /// The plan of EXP instruction `inst`, or why it is not run.
    pub fn of(inst: &Instruction) -> Result<Plan, Refusal> {
        let Modifiers::Export(how) = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let kind = Kind::of(how.target).ok_or(Refusal::Operand)?;
        if inst.operands.len() != SOURCES {
            return Err(Refusal::Operand);
        }
        let mut sources = [None; SOURCES];
        for (source, op) in sources.iter_mut().zip(&inst.operands) {
            *source = match op.value {
                Value::Off => None,
                _ => Some(vgpr(op)?),
            };
        }
        Ok(Plan { how, kind, sources })
    }
}

/// An export as the program made it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exported {
    /// The instruction's fields.
    pub how: Export,
    /// EXEC when it ran.
    pub lanes: u64,
    /// Each source's dword by lane: 0 in a lane not active and for `off`.
    pub values: [[u32; LANES]; SOURCES],
}

impl Wave64 {
    /// An EXP instruction.
    pub(crate) fn export(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let plan = Plan::of(inst)?;
        let done = |e: &Exported| e.how.done && Kind::of(e.how.target) == Some(plan.kind);
        if self.exports.contains_key(&plan.how.target) || self.exports.values().any(done) {
            return Err(REPEATED);
        }
        let mut values = [[0; LANES]; SOURCES];
        for (column, source) in values.iter_mut().zip(plan.sources) {
            let Some(reg) = source else { continue };
            for (lane, value) in column.iter_mut().enumerate() {
                if self.exec >> lane & 1 == 1 {
                    *value = self.vgpr(reg, lane);
                }
            }
        }
        let exported = Exported {
            how: plan.how,
            lanes: self.exec,
            values,
        };
        self.exports.insert(plan.how.target, exported);
        Ok(())
    }
}
