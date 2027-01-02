//! SDWA, sub-dword addressing, on the lane-wise integer opcodes
//! ([`Lanewise::Value`]): each source is read from a byte, a word or the
//! dword of its value, zero- or sign-extended, and the result is written
//! to a byte, a word or the dword of the destination, its other bits zero,
//! copies of the written field's top bit above it, or as they were.
//!
//! The selects are the RDNA 2 ISA guide's SDWA fields, as LLVM names them:
//! `BYTE_0` to `BYTE_3` (0 to 3), `WORD_0`, `WORD_1` and `DWORD` (4 to 6);
//! `dst_unused` 0 pads with zeros, 1 (`UNUSED_SEXT`) sign-extends the
//! written field upward and zeros the bits below it, and 2
//! (`UNUSED_PRESERVE`) keeps the destination's other bits.
//!
//! The conversions of an integer, or of the low byte of one, to a single
//! float ([`INTEGER_SOURCE_FLOATS`]) take SDWA too: their source is an
//! integer, so its field is read as an integer opcode's is (LLVM gives
//! their SDWA form `sext`, not abs and neg), and the float result is placed
//! as an integer result is. That of a single float to an integer
//! ([`INTEGER_RESULT`]) reads the whole dword and places its result so. So
//! do the conversions between half and single floats, which pack and unpack
//! the two words of a dword by it; the one to a half float writes a word,
//! never the whole dword. An integer compare's sources are fields as well;
//! it has no destination select, as it writes a whole lane mask. So are a
//! half-float compare's, each a word; the arithmetic of half floats takes
//! its words here too, by its own plan, with abs and neg ([`half`]). Every
//! other float opcode, a single-float compare and every other kind with SDWA
//! stay refused, as do a reserved select, an SDWA clamp or output modifier,
//! and a source abs or neg, also on an opcode that takes neither.
//!
//! Two parts of the conversions' SDWA rest on the ISA guide's field
//! definitions, which are the same for every opcode, and not on a check
//! on hardware: a sign-extended field read by the unsigned conversion,
//! and a float result written to part of a dword. The integer opcodes'
//! placement rests on the same definitions.
//!
//! The sources of `v_pack_b32_f16` are words too, named by op_sel and not
//! by SDWA; and a 16-bit shift's sources and destination are low words. The
//! packed shifts read a word for each of their two, by op_sel and op_sel_hi.

use crate::access::{has_high_word, DWORD_BITS};
use crate::vector::{split, Lanewise, PACK_WORDS};
use crate::{base_name, half, Refusal};
use anaconda_rdna::table::Field as Operands;
use anaconda_rdna::{Instruction, Modifiers, Operand, Sdwa, Value};

/// The select of a whole dword.
const DWORD_SELECT: u8 = 6;
/// The selects of the low and the high word.
const WORD_0: u8 = 4;
const WORD_1: u8 = 5;

/// The float opcodes whose source is an integer, which SDWA reads as it
/// reads a lane-wise integer opcode's: the conversions to a single float.
// shortcut: of the four of a byte the lowest alone; the title's shaders have
// SDWA on no other.
pub const INTEGER_SOURCE_FLOATS: [&str; 3] = ["v_cvt_f32_u32", "v_cvt_f32_i32", "v_cvt_f32_ubyte0"];
/// The float opcode whose result is an integer, which SDWA places as it
/// places a lane-wise integer opcode's.
pub const INTEGER_RESULT: &str = "v_cvt_u32_f32";

/// What an SDWA select names: the bits from `shift`, `width` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// The field's lowest bit.
    pub shift: u32,
    /// Its bits: 8, 16 or 32.
    pub width: u32,
}

impl Field {
    /// The whole dword.
    pub const DWORD: Field = Field {
        shift: 0,
        width: DWORD_BITS,
    };
    /// The low word.
    pub const LOW_WORD: Field = Field {
        shift: 0,
        width: u16::BITS,
    };
    /// The high word.
    pub const HIGH_WORD: Field = Field {
        shift: u16::BITS,
        width: u16::BITS,
    };

    /// The high word, or the low one.
    pub const fn word(high: bool) -> Field {
        if high {
            Field::HIGH_WORD
        } else {
            Field::LOW_WORD
        }
    }

    /// The field select `code` names; a reserved code is refused.
    pub fn of(code: u8) -> Result<Field, Refusal> {
        let (shift, width) = match code {
            0..=3 => (u32::from(code) * u8::BITS, u8::BITS),
            WORD_0 => return Ok(Field::LOW_WORD),
            WORD_1 => return Ok(Field::HIGH_WORD),
            DWORD_SELECT => return Ok(Field::DWORD),
            _ => return Err(Refusal::Modifier("sdwa select")),
        };
        Ok(Field { shift, width })
    }

    /// Whether it is the whole dword, which no select changes.
    pub fn whole(self) -> bool {
        self.width == DWORD_BITS
    }

    /// The field's bits where they are in a dword.
    pub fn mask(self) -> u32 {
        (u32::MAX >> (DWORD_BITS - self.width)) << self.shift
    }

    /// The field of `value` as a dword: zero-extended, or sign-extended
    /// when `sext`.
    pub fn read(self, value: u32, sext: bool) -> u32 {
        if self.whole() {
            return value;
        }
        let above = DWORD_BITS - self.width;
        // The field's top bit to bit 31, then back down.
        let top = value << (above - self.shift);
        if sext {
            ((top as i32) >> above) as u32
        } else {
            top >> above
        }
    }
}

/// What a destination's bits outside the written field become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unused {
    /// Zeros (`UNUSED_PAD`).
    Pad,
    /// Copies of the field's top bit above it, zeros below
    /// (`UNUSED_SEXT`).
    SignExtend,
    /// The destination's bits as they were (`UNUSED_PRESERVE`).
    Preserve,
}

/// The parts of dwords one instruction reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubDword {
    /// Each source's field, and whether it is sign-extended.
    pub sources: [(Field, bool); 2],
    /// The words of the sources a packed opcode reads for its high result,
    /// the fields above being those for its low one.
    pub high: Option<[Field; 2]>,
    /// The destination's field.
    pub destination: Field,
    /// What the destination's other bits become.
    pub unused: Unused,
}

impl SubDword {
    /// A half-float result without SDWA, in `word` of its destination: the
    /// other word is kept, as by every 16-bit result of this generation
    /// (CREDITS.md: Mesa, LLVM).
    pub const fn half_result(word: Field) -> SubDword {
        SubDword {
            sources: [(Field::DWORD, false); 2],
            high: None,
            destination: word,
            unused: Unused::Preserve,
        }
    }

    /// The words op_sel names of the two sources of `inst`, a
    /// [`PACK_WORDS`], which writes its destination whole.
    fn packed(inst: &Instruction) -> Result<SubDword, Refusal> {
        let op_sel = match inst.modifiers {
            Modifiers::Vop3 { op_sel, .. } => op_sel,
            _ => 0,
        };
        let (_, sources) = split(inst);
        let mut words = [(Field::LOW_WORD, false); 2];
        for (place, source) in sources.iter().enumerate().take(words.len()) {
            if op_sel >> place & 1 == 1 {
                has_high_word(source)?;
                words[place].0 = Field::HIGH_WORD;
            }
        }
        Ok(SubDword {
            sources: words,
            high: None,
            destination: Field::DWORD,
            unused: Unused::Pad,
        })
    }

    /// The words packed integer opcode `inst` reads of each source, for its
    /// low result by op_sel and for its high one by op_sel_hi. It writes its
    /// destination whole.
    fn pairs(inst: &Instruction) -> Result<SubDword, Refusal> {
        let Modifiers::Vop3p {
            clamp,
            op_sel,
            op_sel_hi,
            neg_lo,
            neg_hi,
        } = inst.modifiers
        else {
            return Err(Refusal::Opcode);
        };
        SubDword::no_inline_float(inst)?;
        let (_, sources) = split(inst);
        for (set, name) in [
            (clamp, "clamp"),
            (neg_lo | neg_hi != 0, "neg"),
            // A bit of a source the opcode has not got.
            (op_sel >> sources.len() != 0, "op_sel"),
        ] {
            if set {
                return Err(Refusal::Modifier(name));
            }
        }
        let mut words = [[Field::LOW_WORD; 2]; 2];
        for (selects, words) in [op_sel, op_sel_hi].into_iter().zip(&mut words) {
            for (place, (source, word)) in sources.iter().zip(words).enumerate() {
                *word = half::read_word(source, Field::word(selects >> place & 1 == 1))?;
            }
        }
        let [low, high] = words;
        Ok(SubDword {
            sources: low.map(|word| (word, false)),
            high: Some(high),
            destination: Field::DWORD,
            unused: Unused::Pad,
        })
    }

    /// Refuses an inline float as a source of `inst`, a 16-bit integer
    /// opcode: which format's bits it gets of one is not established.
    fn no_inline_float(inst: &Instruction) -> Result<(), Refusal> {
        let (_, sources) = split(inst);
        let float = |o: &Operand| matches!(o.value, Value::InlineFloat(_));
        match sources.iter().any(float) {
            true => Err(Refusal::Operand),
            false => Ok(()),
        }
    }

    /// The low words a 16-bit integer opcode reads, and the one it writes:
    /// the other is kept, as by every 16-bit result
    /// ([`SubDword::half_result`]).
    fn words(inst: &Instruction) -> Result<SubDword, Refusal> {
        SubDword::no_inline_float(inst)?;
        Ok(SubDword {
            sources: [(Field::LOW_WORD, false); 2],
            ..SubDword::half_result(Field::LOW_WORD)
        })
    }

    /// The SDWA fields of `inst`, run as opcode kind `op`, or what it reads
    /// and writes of a dword without them; `None` when it reads and writes
    /// dwords.
    /// What the interpreter does not run is refused.
    pub fn of(inst: &Instruction, op: Lanewise) -> Result<Option<SubDword>, Refusal> {
        let name = base_name(inst.info.name);
        if name == PACK_WORDS {
            return SubDword::packed(inst).map(Some);
        }
        if matches!(op, Lanewise::Words(_)) {
            return SubDword::words(inst).map(Some);
        }
        if matches!(inst.modifiers, Modifiers::Vop3p { .. }) {
            return SubDword::pairs(inst).map(Some);
        }
        let compares_words = matches!(op, Lanewise::Compare(_))
            && (name.ends_with("_i16") || name.ends_with("_u16"));
        if compares_words {
            SubDword::no_inline_float(inst)?;
        }
        let reads_words = compares_words || matches!(op, Lanewise::OfHalf);
        let half_result = matches!(op, Lanewise::ToHalf);
        let Modifiers::Sdwa(sdwa) = inst.modifiers else {
            return Ok(half_result.then(|| SubDword::half_result(Field::LOW_WORD)));
        };
        let takes_fields = match op {
            Lanewise::Value(_) | Lanewise::ToHalf | Lanewise::OfHalf => true,
            // A mask's destination in place of the fields of one, and none
            // for a `v_cmpx`.
            Lanewise::Compare(_) | Lanewise::HalfCompare(_) => {
                sdwa.sdst.is_none() || inst.operand(Operands::Vcc).is_some()
            }
            Lanewise::Float(_) => name == INTEGER_RESULT || INTEGER_SOURCE_FLOATS.contains(&name),
            _ => false,
        };
        if !takes_fields {
            return Err(Refusal::Modifier("sdwa"));
        }
        if sdwa.source_mods {
            return Err(Refusal::Modifier("source abs, neg or sext"));
        }
        let written = SubDword::written(&sdwa, half_result)?;
        let (_, sources) = split(inst);
        let field = |place: usize, select: u8| match (op, sources.get(place)) {
            (Lanewise::HalfCompare(_), Some(source)) => half::selected(source, select),
            (_, Some(source)) if reads_words => half::read_word(source, Field::of(select)?),
            _ => Field::of(select),
        };
        let source = field(0, sdwa.src0_sel)?;
        if name == INTEGER_RESULT && !source.whole() {
            return Err(Refusal::Modifier("sdwa part of a single float"));
        }
        let sext = |place: usize| sources.get(place).is_some_and(|o| o.input.sext);
        Ok(Some(SubDword {
            sources: [(source, sext(0)), (field(1, sdwa.src1_sel)?, sext(1))],
            ..written
        }))
    }

    /// What `sdwa` writes of its destination, of sources read whole, with no
    /// modifier set that its opcode does not take. A
    /// half-float result's field is a word: what its dword then gets is not
    /// established.
    pub(crate) fn written(sdwa: &Sdwa, half_result: bool) -> Result<SubDword, Refusal> {
        if sdwa.stray_mods {
            return Err(Refusal::Modifier("source abs, neg or sext"));
        }
        if sdwa.clamp {
            return Err(Refusal::Modifier("clamp"));
        }
        if sdwa.omod != 0 {
            return Err(Refusal::Modifier("omod"));
        }
        let destination = Field::of(sdwa.dst_sel)?;
        if half_result && destination.width != u16::BITS {
            return Err(Refusal::Modifier("sdwa dst_sel not a word of a half float"));
        }
        let unused = match sdwa.dst_unused {
            0 => Unused::Pad,
            1 => Unused::SignExtend,
            2 => Unused::Preserve,
            _ => return Err(Refusal::Modifier("sdwa dst_unused")),
        };
        Ok(SubDword {
            sources: [(Field::DWORD, false); 2],
            high: None,
            destination,
            unused,
        })
    }

    /// Source `place`'s value as the opcode reads it.
    pub fn source(&self, place: usize, value: u32) -> u32 {
        let (field, sext) = self.sources[place];
        let high = self.high.map_or(0, |high| high[place].read(value, false));
        field.read(value, sext) | high << u16::BITS
    }

    /// The destination's new value: `result` written to its field, `old`
    /// the value before the instruction.
    pub fn place(&self, result: u32, old: u32) -> u32 {
        let field = self.destination;
        if field.whole() {
            return result;
        }
        let placed = (result << field.shift) & field.mask();
        match self.unused {
            Unused::Pad => placed,
            // The field's top bit to bit 31, then down to its place: the
            // bits above it copy it, the bits below are zeros.
            Unused::SignExtend => {
                let above = DWORD_BITS - field.width;
                (((result << above) as i32) >> (above - field.shift)) as u32
            }
            Unused::Preserve => old & !field.mask() | placed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_select_reads_and_writes_its_bits() {
        let value = 0xf1e2_d3c4;
        let reads = [
            (0, 0xc4, 0xffff_ffc4),
            (1, 0xd3, 0xffff_ffd3),
            (2, 0xe2, 0xffff_ffe2),
            (3, 0xf1, 0xffff_fff1),
            (4, 0xd3c4, 0xffff_d3c4),
            (5, 0xf1e2, 0xffff_f1e2),
            (6, value, value),
        ];
        for (code, zero, sign) in reads {
            let field = Field::of(code).unwrap();
            assert_eq!(field.read(value, false), zero, "{code}");
            assert_eq!(field.read(value, true), sign, "{code}");
        }
        assert_eq!(Field::of(1).unwrap().read(0x0000_7f00, true), 0x7f);
        assert_eq!(Field::of(7), Err(Refusal::Modifier("sdwa select")));

        // A result of 0x1234_56a5 written to each field: padded, signed
        // and over 0x9999_9999.
        let writes = [
            (0, 0xa5, 0xffff_ffa5, 0x9999_99a5),
            (1, 0xa500, 0xffff_a500, 0x9999_a599),
            (2, 0x00a5_0000, 0xffa5_0000, 0x99a5_9999),
            (3, 0xa500_0000, 0xa500_0000, 0xa599_9999),
            (4, 0x56a5, 0x56a5, 0x9999_56a5),
            (5, 0x56a5_0000, 0x56a5_0000, 0x56a5_9999),
            (6, 0x1234_56a5, 0x1234_56a5, 0x1234_56a5),
        ];
        for (code, pad, sign, kept) in writes {
            let destination = Field::of(code).unwrap();
            let fields = |unused| SubDword {
                sources: [(destination, false); 2],
                high: None,
                destination,
                unused,
            };
            let (result, old) = (0x1234_56a5, 0x9999_9999);
            assert_eq!(fields(Unused::Pad).place(result, old), pad, "{code}");
            assert_eq!(
                fields(Unused::SignExtend).place(result, old),
                sign,
                "{code}"
            );
            assert_eq!(fields(Unused::Preserve).place(result, old), kept, "{code}");
        }
    }
}
