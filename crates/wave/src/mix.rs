//! `v_fma_mix_f32` ([`NAME`]), the fused multiply-add of mixed precision: each source
//! is a single float, or a half float from its low or high word widened to
//! one, then takes its abs and neg, and the three run as `v_fma_f32` does
//! ([`float`]), clamp included.
//!
//! The selects are LLVM's reading of the VOP3P fields for this opcode:
//! `op_sel_hi` bit `i` set reads source `i` as a half float, from its high
//! word when `op_sel` bit `i` is set too, and `neg_lo` and `neg_hi` are each
//! source's neg and abs (as the decoder reports them). The widening is
//! exact; a half NaN is a NaN and a half denormal a denormal, refused as
//! the fused multiply-add refuses them (a NaN read first, then a
//! denormal), whatever the half-float denormal mode keeps.
//!
//! Refused by name: an `op_sel` bit on a single-float source, which LLVM
//! never sets, and a constant other than 0, whose bits as a half or a
//! single float are not established here.

use crate::access::vgpr;
use crate::float;
use crate::vector::split;
use crate::{lane_set, Half, Refusal, Wave64, HALF_LANES, HALVES};
use anaconda_rdna::{InputMods, Instruction, Modifiers, Operand, Value};

/// The opcode.
pub const NAME: &str = "v_fma_mix_f32";

/// What a source of a constant other than 0 gives.
pub const MIXED_CONSTANT: Refusal =
    Refusal::Unestablished("a constant other than 0 in a mixed-precision source");

/// Sources of the opcode.
const SOURCES: usize = 3;

/// Where one source of `v_fma_mix_f32` is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The dword, a single float.
    Single,
    /// The low word, a half float.
    LowHalf,
    /// The high word, a half float.
    HighHalf,
}

/// Each source's part of one `v_fma_mix_f32`.
pub fn parts(inst: &Instruction) -> Result<[Part; SOURCES], Refusal> {
    let Modifiers::Vop3p {
        op_sel, op_sel_hi, ..
    } = inst.modifiers
    else {
        return Err(Refusal::Opcode);
    };
    let (_, sources) = split(inst);
    if sources.len() != SOURCES {
        return Err(Refusal::Operand);
    }
    for source in sources {
        match source.value {
            Value::InlineInt(0) => {}
            Value::InlineInt(_) | Value::InlineFloat(_) | Value::Literal(_) => {
                return Err(MIXED_CONSTANT)
            }
            _ => {}
        }
    }
    let mut parts = [Part::Single; SOURCES];
    for (place, part) in parts.iter_mut().enumerate() {
        let (half, high) = (op_sel_hi >> place & 1 == 1, op_sel >> place & 1 == 1);
        *part = match (half, high) {
            (false, true) => return Err(Refusal::Modifier("op_sel")),
            (false, false) => Part::Single,
            (true, false) => Part::LowHalf,
            (true, true) => Part::HighHalf,
        };
    }
    Ok(parts)
}

/// Source `bits` as `part` reads it, with its abs and neg.
pub fn read(part: Part, bits: u32, input: InputMods) -> u32 {
    let single = match part {
        Part::Single => bits,
        Part::LowHalf => float::of_half(bits & u32::from(u16::MAX)),
        Part::HighHalf => float::of_half(bits >> u16::BITS),
    };
    float::modified(single, input)
}

impl Wave64 {
    /// `v_fma_mix_f32`: each half computes its lanes from the state
    /// before the instruction, then the destination is written.
    pub(crate) fn mix(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        let parts = parts(inst)?;
        let clamp = matches!(inst.modifiers, Modifiers::Vop3p { clamp: true, .. });
        let (destinations, sources) = split(inst);
        let dst = vgpr(destinations.first().ok_or(Refusal::Operand)?)?;
        // The sources' bits as they are: the parts are read first.
        let raw: Vec<Operand> = sources
            .iter()
            .map(|op| Operand {
                input: InputMods::default(),
                ..op.clone()
            })
            .collect();
        for source in &raw {
            self.lane_value(inst, source, Half::Low, 0)?;
        }
        let op = float::FUSED;
        let mut results = [[None; HALF_LANES]; HALVES];
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let mut values = [0; SOURCES];
                for (place, value) in values.iter_mut().enumerate() {
                    let bits = self.lane_value(inst, &raw[place], half, lane)?;
                    *value = read(parts[place], bits, sources[place].input);
                }
                let value = (op.run)(values)?;
                let value = if clamp { float::clamped(value)? } else { value };
                results[half.index()][lane] = Some(value);
            }
        }
        for half in Half::BOTH {
            for (lane, value) in results[half.index()].iter().enumerate() {
                if let Some(value) = value {
                    self.set_vgpr_in(half, dst, lane, *value);
                }
            }
        }
        Ok(())
    }
}
