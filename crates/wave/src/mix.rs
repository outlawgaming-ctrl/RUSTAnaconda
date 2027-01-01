//! The fused multiply-adds of mixed precision: each source is a single
//! float, or a half float from its low or high word widened to one, then
//! takes its abs and neg, and the three run as `v_fma_f32` does
//! ([`float`]), clamp included. `v_fma_mix_f32` ([`NAME`]) writes that
//! single float; `v_fma_mixlo_f16` and `v_fma_mixhi_f16` round it once more
//! to a half float, as the wave's mode says, into the low or the high word
//! of the destination and keep the other word ([`result`]).
//!
//! The selects are LLVM's reading of the VOP3P fields for these opcodes,
//! and the vendor's reference guide's (CREDITS.md): `op_sel_hi` bit `i` set
//! reads source `i` as a half float, from its high word when `op_sel` bit
//! `i` is set too, and `neg_lo` and `neg_hi` are each source's neg and abs
//! (as the decoder reports them). The two roundings of a half result are
//! the guide's for the next generation (`f32_to_f16(fma(...))`); this
//! generation's gives the sum alone. The clamp is of the single float:
//! rounding keeps an order and 0 and 1 are half floats, so clamping the
//! half float gives the same.
//!
//! Widening and rounding half floats rest on what
//! [`half_rounded`](crate::vector) says of half denormals and half NaNs, so
//! a half denormal is read as the value it is; the fused multiply-add
//! refuses a NaN read first, then a single denormal. A shader that holds
//! one of these is counted as `Hatch::ShaderApproximate`.
//!
//! A constant is read as its source is (the next generation's guide's
//! `Src[31:0] as FP32`, and Mesa, CREDITS.md): a single float's 32 bits, an inline constant as a
//! half float in the low word, or the word of a literal, which so holds two
//! half floats.
//!
//! Refused by name: an `op_sel` bit on a single-float source, which LLVM
//! never sets, and the high word of an inline constant
//! ([`INLINE_HIGH_WORD`](crate::access::INLINE_HIGH_WORD)).

use crate::access::{has_high_word, vgpr};
use crate::float;
use crate::sdwa::{Field, SubDword};
use crate::vector::{half_rounded, split, widened};
use crate::{lane_set, Half, Refusal, Wave64, HALF_LANES, HALVES};
use anaconda_rdna::{Consts, InputMods, Instruction, Modifiers, Operand};

/// The opcode that gives a single float.
pub const NAME: &str = "v_fma_mix_f32";

/// Sources of the opcodes.
const SOURCES: usize = 3;

/// Where a source of one of these opcodes is read from, or its result
/// written to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The dword, a single float.
    Single,
    /// The low word, a half float.
    LowHalf,
    /// The high word, a half float.
    HighHalf,
}

impl Part {
    /// What a half-float result writes of its destination; `None` for a
    /// single float, which fills it.
    pub fn written(self) -> Option<SubDword> {
        match self {
            Part::Single => None,
            Part::LowHalf => Some(SubDword::half_result(Field::LOW_WORD)),
            Part::HighHalf => Some(SubDword::half_result(Field::HIGH_WORD)),
        }
    }
}

/// What the opcode named `name` writes of its destination; `None` for any
/// other opcode.
pub fn result(name: &str) -> Option<Part> {
    match name {
        NAME => Some(Part::Single),
        "v_fma_mixlo_f16" => Some(Part::LowHalf),
        "v_fma_mixhi_f16" => Some(Part::HighHalf),
        _ => None,
    }
}

/// Each source's part of one of these instructions.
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
    let mut parts = [Part::Single; SOURCES];
    for (place, (part, source)) in parts.iter_mut().zip(sources).enumerate() {
        let (half, high) = (op_sel_hi >> place & 1 == 1, op_sel >> place & 1 == 1);
        *part = match (half, high) {
            (false, true) => return Err(Refusal::Modifier("op_sel")),
            (false, false) => Part::Single,
            (true, false) => Part::LowHalf,
            (true, true) => {
                has_high_word(source)?;
                Part::HighHalf
            }
        };
    }
    Ok(parts)
}

/// `source` whole, before `part` of it is read: without its abs and neg,
/// and a constant as the float `part` is.
pub fn whole(source: &Operand, part: Part) -> Operand {
    Operand {
        input: InputMods::default(),
        consts: match part {
            Part::Single => Consts::PLAIN,
            Part::LowHalf | Part::HighHalf => source.consts,
        },
        ..source.clone()
    }
}

/// Source `bits` as `part` reads it, with its abs and neg.
pub fn read(part: Part, bits: u32, input: InputMods) -> u32 {
    let single = match part {
        Part::Single => bits,
        Part::LowHalf => widened(bits),
        Part::HighHalf => widened(bits >> u16::BITS),
    };
    float::modified(single, input)
}

impl Wave64 {
    /// A fused multiply-add of mixed precision: each half computes its lanes
    /// from the state before the instruction, then the destination is
    /// written.
    pub(crate) fn mix(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let written = result(name).ok_or(Refusal::Opcode)?.written();
        let parts = parts(inst)?;
        let clamp = matches!(inst.modifiers, Modifiers::Vop3p { clamp: true, .. });
        let (destinations, sources) = split(inst);
        let dst = vgpr(destinations.first().ok_or(Refusal::Operand)?)?;
        // The sources' bits as they are: the parts are read first.
        let raw = sources.iter().zip(parts).map(|(s, part)| whole(s, part));
        let raw: Vec<Operand> = raw.collect();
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
                let value = written.map_or(value, |word| {
                    let rounded = half_rounded(value, self.half_toward_zero);
                    word.place(rounded, self.vgpr_in(half, dst, lane))
                });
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
