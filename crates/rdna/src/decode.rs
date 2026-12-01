//! Decoding: from words to an [`Instruction`] with exact operands.
//!
//! The field positions of each encoding were worked out by hand from
//! llvm-mc's assembler output (`-show-encoding`); they are not generated, and
//! the llvm-mc cross-check tests check them.

use crate::error::{DecodeError, ErrorKind};
use crate::instruction::{
    Buffer, Dpp16, Dpp8, Encoding, Export, Flat, Image, Instruction, Modifiers, Sdwa, Wave,
};
use crate::operand::{self, Consts, InputMods, Operand, OperandClass, Special, Value};
use crate::special;
use crate::table::{self, Field, ImageShape, ImmFormat, Mods, OpInfo, RegFile, Slot};

/// The export instruction has no opcode field; this is its table entry.
pub(crate) const EXP_INFO: OpInfo = OpInfo {
    op: 0,
    name: "exp",
    slots: &[],
    mods: Mods::NONE,
    imm: ImmFormat::None,
};

/// Bits `shift..shift+width` of `word`.
fn bits(word: u32, shift: u32, width: u32) -> u32 {
    (word >> shift) & ((1u32 << width) - 1)
}

fn bit(word: u32, shift: u32) -> bool {
    bits(word, shift, 1) == 1
}

/// [`bits`] for fields of at most 16 bits.
fn field(word: u32, shift: u32, width: u32) -> u16 {
    debug_assert!(width <= u16::BITS);
    bits(word, shift, width) as u16
}

/// [`bits`] for fields of at most 8 bits.
fn byte(word: u32, shift: u32, width: u32) -> u8 {
    debug_assert!(width <= u8::BITS);
    bits(word, shift, width) as u8
}

// Encoding prefixes.
const TOP_BIT: u32 = 31;
const VOP1_PREFIX: u32 = 0x3f;
const VOPC_PREFIX: u32 = 0x3e;
const VOP_PREFIX_SHIFT: u32 = 25;
const VOP_PREFIX_BITS: u32 = 7;
const SCALAR_PREFIX: u32 = 0b10;
const SOP_PREFIX_SHIFT: u32 = 23;
const SOP_PREFIX_BITS: u32 = 9;
const SOP1_PREFIX: u32 = 0x17d;
const SOPC_PREFIX: u32 = 0x17e;
const SOPP_PREFIX: u32 = 0x17f;
const SOPK_PREFIX: u32 = 0b1011;
const SOPK_PREFIX_SHIFT: u32 = 28;
const VOP3P_PREFIX: u32 = 0xcc;
const VOP3P_PREFIX_SHIFT: u32 = 24;
const WIDE_PREFIX_SHIFT: u32 = 26;
const WIDE_PREFIX_BITS: u32 = 6;
const VOP3_PREFIX: u32 = 0b110101;
const VINTRP_PREFIX: u32 = 0b110010;
const DS_PREFIX: u32 = 0b110110;
const FLAT_PREFIX: u32 = 0b110111;
const MUBUF_PREFIX: u32 = 0b111000;
const MTBUF_PREFIX: u32 = 0b111010;
const MIMG_PREFIX: u32 = 0b111100;
const EXP_PREFIX: u32 = 0b111110;
const SMEM_PREFIX: u32 = 0b111101;
const FLAT_SEG_SHIFT: u32 = 14;
const FLAT_SEG_FLAT: u32 = 0;
const FLAT_SEG_SCRATCH: u32 = 1;
const FLAT_SEG_GLOBAL: u32 = 2;

/// Scalar code of the null register, which some fields use for "none".
const SGPR_NULL: u16 = 125;
/// SMEM's base counts SGPR pairs; resources and samplers count quads.
const SGPR_PAIR: u16 = 2;
const SGPR_QUAD: u16 = 4;

/// The encoding a first word belongs to.
pub fn identify(word: u32) -> Option<Encoding> {
    if !bit(word, TOP_BIT) {
        return Some(match bits(word, VOP_PREFIX_SHIFT, VOP_PREFIX_BITS) {
            VOP1_PREFIX => Encoding::Vop1,
            VOPC_PREFIX => Encoding::Vopc,
            _ => Encoding::Vop2,
        });
    }
    if bits(word, 30, 2) == SCALAR_PREFIX {
        return Some(match bits(word, SOP_PREFIX_SHIFT, SOP_PREFIX_BITS) {
            SOP1_PREFIX => Encoding::Sop1,
            SOPC_PREFIX => Encoding::Sopc,
            SOPP_PREFIX => Encoding::Sopp,
            _ if bits(word, SOPK_PREFIX_SHIFT, 4) == SOPK_PREFIX => Encoding::Sopk,
            _ => Encoding::Sop2,
        });
    }
    if bits(word, VOP3P_PREFIX_SHIFT, 8) == VOP3P_PREFIX {
        return Some(Encoding::Vop3p);
    }
    Some(match bits(word, WIDE_PREFIX_SHIFT, WIDE_PREFIX_BITS) {
        VOP3_PREFIX => Encoding::Vop3,
        VINTRP_PREFIX => Encoding::Vintrp,
        DS_PREFIX => Encoding::Ds,
        FLAT_PREFIX => match bits(word, FLAT_SEG_SHIFT, 2) {
            FLAT_SEG_FLAT => Encoding::Flat,
            FLAT_SEG_SCRATCH => Encoding::Scratch,
            FLAT_SEG_GLOBAL => Encoding::Global,
            _ => return None,
        },
        MUBUF_PREFIX => Encoding::Mubuf,
        MTBUF_PREFIX => Encoding::Mtbuf,
        MIMG_PREFIX => Encoding::Mimg,
        EXP_PREFIX => Encoding::Exp,
        SMEM_PREFIX => Encoding::Smem,
        _ => return None,
    })
}

/// Reading position: the program, the instruction's offset and the wave.
struct Cursor<'a> {
    words: &'a [u32],
    at: usize,
    wave: Wave,
    /// Dwords of the instruction before any literal.
    base: usize,
    literal_used: bool,
}

impl Cursor<'_> {
    fn error(&self, kind: ErrorKind) -> DecodeError {
        DecodeError {
            offset: self.at,
            word: self.words[self.at],
            kind,
        }
    }

    /// Word `i` of the instruction.
    fn word(&self, i: usize) -> Result<u32, DecodeError> {
        self.words.get(self.at + i).copied().ok_or_else(|| {
            self.error(ErrorKind::Truncated {
                needed: i + 1,
                available: self.words.len() - self.at,
            })
        })
    }

    /// The literal dword after the instruction's fixed words.
    fn literal(&mut self) -> Result<u32, DecodeError> {
        let value = self.word(self.base)?;
        self.literal_used = true;
        Ok(value)
    }

    fn dwords(&self) -> usize {
        self.base + usize::from(self.literal_used)
    }

    fn lookup(&self, encoding: Encoding, opcode: u16) -> Result<&'static OpInfo, DecodeError> {
        table::find(table::opcodes(encoding), opcode)
            .ok_or_else(|| self.error(ErrorKind::UnknownOpcode { encoding, opcode }))
    }

    fn bad(&self, field: Field, code: u16) -> DecodeError {
        self.error(ErrorKind::BadOperand { field, code })
    }

    fn bad_modifier(&self, modifier: &'static str, value: u32) -> DecodeError {
        self.error(ErrorKind::BadModifier { modifier, value })
    }

    /// Refuses a scalar or source `code` of a class `slot` does not take.
    fn accept(&self, slot: &Slot, code: u16) -> Result<(), DecodeError> {
        match OperandClass::of(code) {
            Some(class) if slot.accepts.contains(class) => Ok(()),
            _ => Err(self.bad(slot.field, code)),
        }
    }

    /// VGPRs `first..first+count` of `field`, refused past v255.
    fn vgprs(&self, field: Field, first: u8, count: u8) -> Result<Value, DecodeError> {
        Value::vgprs(first, count).map_err(|e| self.bad(field, e.0))
    }

    /// The operand a scalar or source code names, `count` dwords wide.
    fn code(&mut self, field: Field, code: u16, count: u8) -> Result<Value, DecodeError> {
        let literal = if code == operand::LITERAL {
            self.literal()?
        } else {
            0
        };
        Value::from_code(code, count, literal).map_err(|_| self.bad(field, code))
    }

    /// The value of `slot` whose field holds `raw`.
    fn slot_value(&mut self, slot: &Slot, raw: u16) -> Result<Value, DecodeError> {
        let count = if slot.lane_mask {
            self.wave.mask_dwords()
        } else {
            slot.dwords
        };
        match slot.file {
            RegFile::V => {
                let first = u8::try_from(raw).map_err(|_| self.bad(slot.field, raw))?;
                self.vgprs(slot.field, first, count)
            }
            RegFile::S | RegFile::Src => {
                self.accept(slot, raw)?;
                self.code(slot.field, raw, count)
            }
            RegFile::None => match slot.field {
                Field::Vcc => Ok(Value::Special {
                    reg: Special::VccLo,
                    count,
                }),
                Field::Literal => Ok(Value::Literal(self.literal()?)),
                _ => Ok(Value::Imm(u32::from(raw))),
            },
        }
    }

    /// Operands for every slot of `info`, each field read by `raw`.
    fn operands(
        &mut self,
        info: &'static OpInfo,
        raw: impl Fn(Field) -> u16,
    ) -> Result<Vec<Operand>, DecodeError> {
        let mut out = Vec::with_capacity(info.slots.len());
        for slot in info.slots {
            let value = self.slot_value(slot, raw(slot.field))?;
            out.push(plain(slot, value));
        }
        Ok(out)
    }

    fn finish(
        &self,
        encoding: Encoding,
        info: &'static OpInfo,
        operands: Vec<Operand>,
        modifiers: Modifiers,
    ) -> Instruction {
        Instruction {
            encoding,
            info,
            operands,
            modifiers,
            dwords: self.dwords(),
            wave: self.wave,
        }
    }
}

fn plain(slot: &Slot, value: Value) -> Operand {
    Operand {
        field: slot.field,
        value,
        consts: Consts {
            inline: slot.inline,
            literal: slot.literal,
        },
        input: InputMods::default(),
    }
}

/// Decodes the instruction at dword `at` of `words` for a wave of `wave`.
pub fn decode_wave(
    words: &[u32],
    at: usize,
    wave: Wave,
) -> Result<(Instruction, usize), DecodeError> {
    let first = *words.get(at).ok_or(DecodeError {
        offset: at,
        word: 0,
        kind: ErrorKind::OutOfRange,
    })?;
    let mut c = Cursor {
        words,
        at,
        wave,
        base: 1,
        literal_used: false,
    };
    let encoding = identify(first).ok_or_else(|| c.error(ErrorKind::UnknownEncoding))?;
    let inst = match encoding {
        Encoding::Sop2 => scalar(&mut c, encoding, field(first, 23, 7))?,
        Encoding::Sopk => scalar(&mut c, encoding, field(first, 23, 5))?,
        Encoding::Sop1 => scalar(&mut c, encoding, field(first, 8, 8))?,
        Encoding::Sopc => scalar(&mut c, encoding, field(first, 16, 7))?,
        Encoding::Sopp => sopp(&mut c, first)?,
        Encoding::Smem => smem(&mut c, first)?,
        Encoding::Vop2 => vop12c(&mut c, encoding, field(first, 25, 6))?,
        Encoding::Vop1 => vop12c(&mut c, encoding, field(first, 9, 8))?,
        Encoding::Vopc => vop12c(&mut c, encoding, field(first, 17, 8))?,
        Encoding::Vop3 => vop3(&mut c, first)?,
        Encoding::Vop3p => vop3p(&mut c, first)?,
        Encoding::Vintrp => vintrp(&mut c, first)?,
        Encoding::Ds => ds(&mut c, first)?,
        Encoding::Mubuf | Encoding::Mtbuf => buffer(&mut c, encoding, first)?,
        Encoding::Mimg => mimg(&mut c, first)?,
        Encoding::Exp => export(&mut c, first)?,
        Encoding::Flat | Encoding::Scratch | Encoding::Global => flat(&mut c, encoding, first)?,
    };
    let len = inst.dwords;
    Ok((inst, len))
}

// --- Scalar ALU -------------------------------------------------------------

/// SOP2, SOPK, SOP1 and SOPC: register fields at fixed places.
fn scalar(c: &mut Cursor, encoding: Encoding, opcode: u16) -> Result<Instruction, DecodeError> {
    let w = c.word(0)?;
    let info = c.lookup(encoding, opcode)?;
    let operands = c.operands(info, |f| match f {
        Field::Sdst => field(w, 16, 7),
        Field::Ssrc0 => field(w, 0, 8),
        Field::Ssrc1 => field(w, 8, 8),
        _ => field(w, 0, 16),
    })?;
    Ok(c.finish(encoding, info, operands, Modifiers::None))
}

fn sopp(c: &mut Cursor, w: u32) -> Result<Instruction, DecodeError> {
    let info = c.lookup(Encoding::Sopp, field(w, 16, 7))?;
    let imm = field(w, 0, 16);
    let mut operands = c.operands(info, |_| imm)?;
    // Opcodes llvm-mc prints bare when the immediate is zero (s_endpgm)
    // still carry it when it is not.
    if info.slots.is_empty() && info.imm != ImmFormat::None && imm != 0 {
        operands.push(Operand {
            field: Field::Imm,
            value: Value::Imm(u32::from(imm)),
            consts: Consts::PLAIN,
            input: InputMods::default(),
        });
    }
    Ok(c.finish(Encoding::Sopp, info, operands, Modifiers::None))
}

// --- Scalar memory ----------------------------------------------------------

const SMEM_OFFSET_BITS: u32 = 21;

fn smem(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let info = c.lookup(Encoding::Smem, field(w0, 18, 8))?;
    let operands = c.operands(info, |f| match f {
        Field::Sbase => field(w0, 0, 6) * SGPR_PAIR,
        Field::Soffset => field(w1, 25, 7),
        _ => field(w0, 6, 7),
    })?;
    let modifiers = Modifiers::Smem {
        glc: bit(w0, 16),
        dlc: bit(w0, 14),
        offset: sign_extend(bits(w1, 0, SMEM_OFFSET_BITS), SMEM_OFFSET_BITS),
    };
    Ok(c.finish(Encoding::Smem, info, operands, modifiers))
}

fn sign_extend(value: u32, width: u32) -> i32 {
    let shift = u32::BITS - width;
    ((value << shift) as i32) >> shift
}

// --- VOP1, VOP2, VOPC with SDWA and DPP --------------------------------------

/// The extension dword a VOP1/VOP2/VOPC src0 code asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Extension {
    None,
    Sdwa,
    Dpp16,
    Dpp8 { fi: bool },
}

/// The opcode flag that allows `ext`, and the extension's name.
fn extension_flag(ext: Extension) -> Option<(Mods, &'static str)> {
    match ext {
        Extension::None => None,
        Extension::Sdwa => Some((Mods::SDWA, "sdwa")),
        Extension::Dpp16 => Some((Mods::DPP16, "dpp16")),
        Extension::Dpp8 { .. } => Some((Mods::DPP8, "dpp8")),
    }
}

fn extension(src0: u16) -> Extension {
    match src0 {
        operand::SDWA => Extension::Sdwa,
        operand::DPP16 => Extension::Dpp16,
        operand::DPP8 => Extension::Dpp8 { fi: false },
        operand::DPP8_FI => Extension::Dpp8 { fi: true },
        _ => Extension::None,
    }
}

/// SDWA bits an opcode without operands may have set (the destination
/// selects, which it does not print).
const BARE_SDWA_BITS: u32 = 0x1f << 8 | 1 << 22 | 1 << 30;
/// DPP16 source modifier bits, which an opcode without operands cannot have.
const DPP16_SOURCE_MOD_BITS: u32 = 0xf << 20;

/// Whether an opcode without operands takes extension dword `e`: llvm-mc
/// wants no source register and no bits for fields it lacks.
fn bare_extension_fits(ext: Extension, e: u32) -> bool {
    byte(e, 0, 8) == 0
        && match ext {
            Extension::None | Extension::Dpp8 { .. } => true,
            Extension::Sdwa => e & !BARE_SDWA_BITS == 0,
            Extension::Dpp16 => e & DPP16_SOURCE_MOD_BITS == 0,
        }
}

fn vop12c(c: &mut Cursor, encoding: Encoding, opcode: u16) -> Result<Instruction, DecodeError> {
    let w = c.word(0)?;
    let info = c.lookup(encoding, opcode)?;
    let src0 = field(w, 0, 9);
    // An opcode without src0 reads its src0 field as nothing at all, unless
    // it keeps its extensions.
    let has_src0 = info.slot(Field::Src0).is_some();
    let mut ext = if has_src0 || info.mods.contains(Mods::BARE_EXTENSIONS) {
        extension(src0)
    } else {
        Extension::None
    };
    let mut ext_word = match ext {
        Extension::None => 0,
        // An opcode without operands is whole without its extension.
        _ if !has_src0 => c.word(1).unwrap_or(0),
        _ => c.word(1)?,
    };
    if !has_src0 && (!bare_extension_fits(ext, ext_word) || c.word(1).is_err()) {
        // llvm-mc then decodes the plain dword alone.
        ext = Extension::None;
        ext_word = 0;
    }
    if let Some((flag, name)) = extension_flag(ext) {
        if !info.mods.contains(flag) {
            return Err(c.error(ErrorKind::UnsupportedExtension {
                encoding,
                opcode,
                extension: name,
            }));
        }
    }
    if ext != Extension::None {
        c.base = 2;
    }
    let mut operands = c.operands(info, |f| match f {
        Field::Vdst => field(w, 17, 8),
        Field::Vsrc1 => field(w, 9, 8),
        // An extension's src0 is a VGPR named by the extension dword.
        Field::Src0 if ext != Extension::None => operand::VGPR_FIRST + field(ext_word, 0, 8),
        _ => src0,
    })?;
    let modifiers = match ext {
        Extension::None => Modifiers::None,
        Extension::Sdwa => sdwa(c, encoding, info, ext_word, &mut operands)?,
        Extension::Dpp16 => {
            dpp_input_mods(info, ext_word, &mut operands);
            let ctrl = field(ext_word, 8, 9);
            if special::dpp_ctrl(ctrl).is_none() {
                return Err(c.bad_modifier("dpp_ctrl", u32::from(ctrl)));
            }
            Modifiers::Dpp16(Dpp16 {
                ctrl,
                fi: bit(ext_word, 18),
                bound_ctrl: bit(ext_word, 19),
                bank_mask: byte(ext_word, 24, 4),
                row_mask: byte(ext_word, 28, 4),
            })
        }
        Extension::Dpp8 { fi } => {
            const LANE_BITS: u32 = 3;
            let mut lanes = [0u8; 8];
            for (i, lane) in (0u32..).zip(lanes.iter_mut()) {
                *lane = byte(ext_word, 8 + i * LANE_BITS, LANE_BITS);
            }
            Modifiers::Dpp8(Dpp8 { lanes, fi })
        }
    };
    Ok(c.finish(encoding, info, operands, modifiers))
}

/// SDWA: sub-dword selects, source modifiers and scalar sources.
fn sdwa(
    c: &mut Cursor,
    encoding: Encoding,
    info: &OpInfo,
    e: u32,
    operands: &mut [Operand],
) -> Result<Modifiers, DecodeError> {
    let vopc = encoding == Encoding::Vopc;
    for op in operands.iter_mut() {
        let (shift, scalar_bit) = match op.field {
            Field::Src0 => (19, 23),
            Field::Vsrc1 => (27, 31),
            _ => continue,
        };
        if bit(e, scalar_bit) {
            let code = match op.value {
                Value::Vgpr { first, .. } => u16::from(first),
                _ => continue,
            };
            op.value = c.code(op.field, code, 1)?;
        }
        let [sext, neg, abs] = extension_flags(op.field).unwrap_or([Mods::NONE; 3]);
        op.input = InputMods {
            sext: info.mods.contains(sext) && bit(e, shift),
            neg: info.mods.contains(neg) && bit(e, shift + 1),
            abs: info.mods.contains(abs) && bit(e, shift + 2),
        };
    }
    let sdst = (vopc && bit(e, 15)).then(|| byte(e, 8, 7));
    if let Some(code) = sdst {
        for op in operands.iter_mut().filter(|o| o.field == Field::Vcc) {
            let count = c.wave.mask_dwords();
            op.value = c.code(Field::Sdst, u16::from(code), count)?;
        }
    }
    Ok(Modifiers::Sdwa(Sdwa {
        dst_sel: if vopc { 0 } else { byte(e, 8, 3) },
        dst_unused: if vopc { 0 } else { byte(e, 11, 2) },
        clamp: info.mods.contains(Mods::CLAMP) && bit(e, 13),
        omod: if vopc || !info.mods.contains(Mods::OMOD) {
            0
        } else {
            byte(e, 14, 2)
        },
        src0_sel: byte(e, 16, 3),
        src1_sel: byte(e, 24, 3),
        sdst,
    }))
}

/// The modifier flags that let source `field`'s DPP/SDWA modifiers print:
/// (sext, neg, abs).
fn extension_flags(field: Field) -> Option<[Mods; 3]> {
    match field {
        Field::Src0 => Some([Mods::SEXT0, Mods::NEG0, Mods::ABS0]),
        Field::Vsrc1 => Some([Mods::SEXT1, Mods::NEG1, Mods::ABS1]),
        _ => None,
    }
}

fn dpp_input_mods(info: &OpInfo, e: u32, operands: &mut [Operand]) {
    for op in operands.iter_mut() {
        let (shift, sext) = match op.field {
            Field::Src0 => (20, Mods::DPP_SEXT0),
            Field::Vsrc1 => (22, Mods::DPP_SEXT1),
            _ => continue,
        };
        let [_, neg, abs] = extension_flags(op.field).unwrap_or([Mods::NONE; 3]);
        op.input.neg = info.mods.contains(neg) && bit(e, shift);
        op.input.sext = info.mods.contains(sext) && bit(e, shift);
        op.input.abs = info.mods.contains(abs) && bit(e, shift + 1);
    }
}

// --- VOP3 and VOP3P ---------------------------------------------------------

const SRC_FIELDS: [Field; 3] = [Field::Src0, Field::Src1, Field::Src2];
const ABS_FLAGS: [Mods; 3] = [Mods::ABS0, Mods::ABS1, Mods::ABS2];
const NEG_FLAGS: [Mods; 3] = [Mods::NEG0, Mods::NEG1, Mods::NEG2];
const SEXT_FLAGS: [Mods; 3] = [Mods::SEXT0, Mods::SEXT1, Mods::SEXT2];
/// VOP3 interpolation packs the attribute into src0.
const INTERP_ATTR_BITS: u32 = 6;
const INTERP_CHAN_SHIFT: u32 = 6;
const INTERP_HIGH_BIT: u32 = 8;

fn vop3_sources(w1: u32) -> [u16; 3] {
    [field(w1, 0, 9), field(w1, 9, 9), field(w1, 18, 9)]
}

fn vop3(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let info = c.lookup(Encoding::Vop3, field(w0, 16, 10))?;
    let srcs = vop3_sources(w1);
    let mut operands = Vec::with_capacity(info.slots.len());
    for slot in info.slots {
        let value = match slot.field {
            Field::Attr => Value::Attr {
                attr: byte(u32::from(srcs[0]), 0, INTERP_ATTR_BITS),
                chan: byte(u32::from(srcs[0]), INTERP_CHAN_SHIFT, 2),
            },
            Field::InterpParam => Value::InterpParam(srcs[1]),
            Field::Vdst => c.slot_value(slot, field(w0, 0, 8))?,
            Field::Sdst => c.slot_value(slot, field(w0, 8, 7))?,
            f => {
                let i = src_index(f);
                c.slot_value(slot, srcs[i])?
            }
        };
        operands.push(plain(slot, value));
    }
    // VOP3b keeps a scalar destination where VOP3a has abs and op_sel.
    let vop3b = info.slot(Field::Sdst).is_some();
    let abs = if vop3b { 0 } else { byte(w0, 8, 3) };
    let neg = byte(w1, 29, 3);
    for op in operands.iter_mut() {
        if let Some(i) = SRC_FIELDS.iter().position(|f| *f == op.field) {
            op.input.abs = info.mods.contains(ABS_FLAGS[i]) && abs & (1 << i) != 0;
            op.input.neg = info.mods.contains(NEG_FLAGS[i]) && neg & (1 << i) != 0;
            op.input.sext = info.mods.contains(SEXT_FLAGS[i]) && neg & (1 << i) != 0;
        }
    }
    let has_attr = info.slot(Field::Attr).is_some();
    let high = has_attr && bit(u32::from(srcs[0]), INTERP_HIGH_BIT);
    if high && !info.mods.contains(Mods::INTERP_HIGH) {
        return Err(c.bad_modifier("high", 1));
    }
    let modifiers = Modifiers::Vop3 {
        clamp: bit(w0, 15),
        omod: byte(w1, 27, 2),
        op_sel: if vop3b { 0 } else { byte(w0, 11, 4) },
        abs,
        neg,
        high,
    };
    Ok(c.finish(Encoding::Vop3, info, operands, modifiers))
}

fn src_index(f: Field) -> usize {
    SRC_FIELDS.iter().position(|s| *s == f).unwrap_or(0)
}

fn vop3p(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let info = c.lookup(Encoding::Vop3p, field(w0, 16, 7))?;
    let srcs = vop3_sources(w1);
    let mut operands = c.operands(info, |f| match f {
        Field::Vdst => field(w0, 0, 8),
        f => srcs[src_index(f)],
    })?;
    let neg_lo = byte(w1, 29, 3);
    let neg_hi = byte(w0, 8, 3);
    let op_sel_hi = byte(w1, 27, 2) | byte(w0, 14, 1) << 2;
    // Mixed-precision FMAs (op_sel_hi defaulting to zero) show neg_lo and
    // neg_hi as each source's negate and absolute value.
    if !info.mods.contains(Mods::OPSELHI_ONE) {
        for op in operands.iter_mut() {
            if let Some(i) = SRC_FIELDS.iter().position(|f| *f == op.field) {
                op.input.neg = neg_lo & (1 << i) != 0;
                op.input.abs = neg_hi & (1 << i) != 0;
            }
        }
    }
    let modifiers = Modifiers::Vop3p {
        clamp: bit(w0, 15),
        op_sel: byte(w0, 11, 3),
        op_sel_hi,
        neg_lo,
        neg_hi,
    };
    Ok(c.finish(Encoding::Vop3p, info, operands, modifiers))
}

// --- Interpolation and export -------------------------------------------------

fn vintrp(c: &mut Cursor, w: u32) -> Result<Instruction, DecodeError> {
    let info = c.lookup(Encoding::Vintrp, field(w, 16, 2))?;
    let mut operands = Vec::with_capacity(info.slots.len());
    for slot in info.slots {
        let value = match slot.field {
            Field::Attr => Value::Attr {
                attr: byte(w, 10, 6),
                chan: byte(w, 8, 2),
            },
            Field::InterpParam => Value::InterpParam(field(w, 0, 8)),
            Field::Vdst => c.slot_value(slot, field(w, 18, 8))?,
            _ => c.slot_value(slot, field(w, 0, 8))?,
        };
        operands.push(plain(slot, value));
    }
    Ok(c.finish(Encoding::Vintrp, info, operands, Modifiers::None))
}

const EXPORT_SOURCES: u32 = 4;

fn export(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let enable = byte(w0, 0, 4);
    let compr = bit(w0, 10);
    let mut operands = Vec::with_capacity(EXPORT_SOURCES as usize);
    for i in 0..EXPORT_SOURCES {
        // Compressed exports pack two halves per register: sources 0 and 1
        // read vsrc0, 2 and 3 read vsrc1.
        let reg = if compr { i / 2 } else { i };
        let value = if bit(u32::from(enable), i) {
            Value::Vgpr {
                first: byte(w1, reg * 8, 8),
                count: 1,
            }
        } else {
            Value::Off
        };
        operands.push(Operand {
            field: Field::Data,
            value,
            consts: Consts::PLAIN,
            input: InputMods::default(),
        });
    }
    let modifiers = Modifiers::Export(Export {
        target: byte(w0, 4, 6),
        enable,
        compr,
        done: bit(w0, 11),
        vm: bit(w0, 12),
    });
    Ok(c.finish(Encoding::Exp, &EXP_INFO, operands, modifiers))
}

// --- Memory -------------------------------------------------------------------

fn ds(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let info = c.lookup(Encoding::Ds, field(w0, 18, 8))?;
    let operands = c.operands(info, |f| match f {
        Field::Vdst => field(w1, 24, 8),
        Field::Data1 => field(w1, 16, 8),
        Field::Data0 => field(w1, 8, 8),
        _ => field(w1, 0, 8),
    })?;
    let (offset0, offset1, gds) = (byte(w0, 0, 8), byte(w0, 8, 8), bit(w0, 17));
    if gds && info.mods.contains(Mods::DS_NO_GDS)
        || !gds && info.mods.contains(Mods::DS_GDS_REQUIRED)
    {
        return Err(c.bad_modifier("gds", u32::from(gds)));
    }
    if (offset0 | offset1) != 0 && info.mods.contains(Mods::DS_NO_OFFSET) {
        return Err(c.bad_modifier("offset", u32::from(offset0) | u32::from(offset1) << 8));
    }
    let modifiers = Modifiers::Ds {
        offset0,
        offset1,
        gds,
    };
    Ok(c.finish(Encoding::Ds, info, operands, modifiers))
}

const MTBUF_OP_HIGH_SHIFT: u32 = 21;
const MTBUF_OP_LOW_BITS: u32 = 3;

fn buffer(c: &mut Cursor, encoding: Encoding, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let (opcode, format) = if encoding == Encoding::Mtbuf {
        let op = field(w0, 16, MTBUF_OP_LOW_BITS)
            | field(w1, MTBUF_OP_HIGH_SHIFT, 1) << MTBUF_OP_LOW_BITS;
        (op, Some(byte(w0, 19, 7)))
    } else {
        (field(w0, 18, 8), None)
    };
    let info = c.lookup(encoding, opcode)?;
    let lds = info.mods.contains(Mods::LDS) && bit(w0, 16);
    let tfe = info.mods.contains(Mods::TFE) && bit(w1, 23);
    // A load to LDS returns no status dword.
    if lds && tfe {
        return Err(c.bad_modifier("tfe", 1));
    }
    let m = Buffer {
        offset: field(w0, 0, 12),
        offen: bit(w0, 12),
        idxen: bit(w0, 13),
        glc: bit(w0, 14),
        dlc: bit(w0, 15),
        lds,
        slc: bit(w1, 22),
        tfe,
        format,
    };
    let mut operands = Vec::with_capacity(info.slots.len());
    for slot in info.slots {
        // A load to LDS has no data register.
        if m.lds && slot.field == Field::Vdata {
            continue;
        }
        let value = match slot.field {
            Field::Vaddr => {
                let count = u8::from(m.offen) + u8::from(m.idxen);
                if count == 0 {
                    Value::Off
                } else {
                    c.vgprs(slot.field, byte(w1, 0, 8), count)?
                }
            }
            Field::Vdata => c.vgprs(slot.field, byte(w1, 8, 8), slot.dwords + u8::from(m.tfe))?,
            Field::Srsrc => c.slot_value(slot, field(w1, 16, 5) * SGPR_QUAD)?,
            _ => c.slot_value(slot, field(w1, 24, 8))?,
        };
        operands.push(plain(slot, value));
    }
    Ok(c.finish(encoding, info, operands, Modifiers::Buffer(m)))
}

const MIMG_OP_HIGH_SHIFT: u32 = 7;
const NSA_ADDRESSES_PER_DWORD: usize = 4;
const VGPR_COUNT: usize = 256;

fn mimg(c: &mut Cursor, w0: u32) -> Result<Instruction, DecodeError> {
    let nsa_dwords = byte(w0, 1, 2);
    c.base = 2 + usize::from(nsa_dwords);
    let w1 = c.word(1)?;
    let opcode = field(w0, 18, 7) | field(w0, 0, 1) << MIMG_OP_HIGH_SHIFT;
    let info = c.lookup(Encoding::Mimg, opcode)?;
    let m = Image {
        dmask: byte(w0, 8, 4),
        dim: byte(w0, 3, 3),
        unorm: bit(w0, 12),
        glc: bit(w0, 13),
        slc: bit(w0, 25),
        dlc: bit(w0, 7),
        r128: bit(w0, 15),
        tfe: bit(w0, 16),
        lwe: bit(w0, 17),
        a16: bit(w1, 30),
        d16: bit(w1, 31),
        nsa_dwords,
    };
    let shape = table::image_shape(opcode).ok_or_else(|| {
        c.error(ErrorKind::UnknownOpcode {
            encoding: Encoding::Mimg,
            opcode,
        })
    })?;
    if m.d16 && !shape.d16 {
        return Err(c.bad_modifier("d16", 1));
    }
    let flags = [m.unorm, m.glc, m.slc, m.dlc, m.r128, m.tfe, m.lwe, m.a16];
    for (i, (on, name)) in flags.iter().zip(ImageShape::FLAGS).enumerate() {
        let wrong = if *on { shape.forbidden } else { shape.required };
        if wrong & (1 << i) != 0 {
            return Err(c.bad_modifier(name, u32::from(*on)));
        }
    }
    let (data, addresses) = image_sizes(c, info, shape, &m, [byte(w1, 8, 8), byte(w1, 0, 8)])?;
    let mut operands = Vec::with_capacity(info.slots.len());
    for slot in info.slots {
        let value = match slot.field {
            Field::Vdata => c.vgprs(slot.field, byte(w1, 8, 8), data)?,
            Field::Vaddr => image_address(c, &m, byte(w1, 0, 8), addresses)?,
            _ => {
                let code = match slot.field {
                    Field::Srsrc => field(w1, 16, 5),
                    _ => field(w1, 21, 5),
                };
                c.slot_value(slot, code * SGPR_QUAD)?
            }
        };
        operands.push(plain(slot, value));
    }
    Ok(c.finish(Encoding::Mimg, info, operands, Modifiers::Image(m)))
}

/// Data dwords the fields ask for: one per dmask bit (four for gathers and
/// ray tests), halved and rounded up with d16, plus one for tfe.
fn image_data_dwords(info: &OpInfo, m: &Image) -> u8 {
    const FIXED_COMPONENTS: u8 = 4;
    let components = if info.mods.contains(Mods::DATA4) {
        FIXED_COMPONENTS
    } else {
        (m.dmask.count_ones() as u8).max(1)
    };
    let dwords = if m.d16 {
        components.div_ceil(2)
    } else {
        components
    };
    dwords + u8::from(m.tfe)
}

/// (data dwords, address count) as llvm-mc prints them; see [`ImageShape`].
/// `first` holds the first data and address VGPRs: a form whose registers
/// would run past the last VGPR is not picked either.
fn image_sizes(
    c: &Cursor,
    info: &OpInfo,
    shape: &ImageShape,
    m: &Image,
    first: [u8; 2],
) -> Result<(u8, u8), DecodeError> {
    let fits = |first: u8, count: u8| usize::from(first) + usize::from(count) <= VGPR_COUNT;
    /// An NSA form has at least two addresses.
    const NSA_MIN_ADDRESSES: u8 = 2;
    let wanted_addresses = shape.address[usize::from(m.a16)][usize::from(m.dim)];
    if wanted_addresses == 0 {
        return Err(c.error(ErrorKind::BadModifier {
            modifier: "dim",
            value: u32::from(m.dim),
        }));
    }
    let cap = match m.nsa_dwords {
        0 => None,
        n => match shape.nsa_caps[usize::from(n - 1)] {
            0 => {
                return Err(c.error(ErrorKind::BadModifier {
                    modifier: "nsa",
                    value: u32::from(n),
                }))
            }
            cap => Some(cap),
        },
    };
    let wanted_data = image_data_dwords(info, m);
    let data_ok = shape.data_sizes & (1 << wanted_data) != 0 && fits(first[0], wanted_data);
    let address_ok = match cap {
        None => wanted_addresses != ImageShape::TOO_MANY && fits(first[1], wanted_addresses),
        Some(cap) => (NSA_MIN_ADDRESSES..=cap).contains(&wanted_addresses),
    };
    if data_ok && address_ok {
        Ok((wanted_data, wanted_addresses))
    } else if shape.has_fallback {
        Ok((shape.data_fallback, cap.unwrap_or(shape.address_fallback)))
    } else if !data_ok {
        Err(c.bad_modifier("dmask", u32::from(m.dmask)))
    } else {
        Err(c.bad_modifier("nsa", u32::from(m.nsa_dwords)))
    }
}

fn image_address(c: &mut Cursor, m: &Image, first: u8, count: u8) -> Result<Value, DecodeError> {
    if m.nsa_dwords == 0 {
        return c.vgprs(Field::Vaddr, first, count);
    }
    let mut regs = Vec::with_capacity(usize::from(count));
    regs.push(first);
    for i in 1..usize::from(count) {
        let k = i - 1;
        let word = c.word(2 + k / NSA_ADDRESSES_PER_DWORD)?;
        regs.push(byte(word, (k % NSA_ADDRESSES_PER_DWORD) as u32 * 8, 8));
    }
    Ok(Value::VgprList(regs))
}

const FLAT_OFFSET_BITS: u32 = 12;
const FLAT_LDS_BIT: u32 = 13;
/// The scratch saddr code for "no address at all".
const SCRATCH_NO_ADDRESS: u16 = 0x7f;
const FLAT_ADDRESS_DWORDS: u8 = 2;
const SCRATCH_SADDR_DWORDS: u8 = 1;
const GLOBAL_SADDR_DWORDS: u8 = 2;

fn flat(c: &mut Cursor, encoding: Encoding, w0: u32) -> Result<Instruction, DecodeError> {
    c.base = 2;
    let w1 = c.word(1)?;
    let info = c.lookup(encoding, field(w0, 18, 7))?;
    let raw_offset = bits(w0, 0, FLAT_OFFSET_BITS);
    let m = Flat {
        offset: if encoding == Encoding::Flat {
            raw_offset as i16
        } else {
            sign_extend(raw_offset, FLAT_OFFSET_BITS) as i16
        },
        glc: bit(w0, 16),
        slc: bit(w0, 17),
        dlc: bit(w0, 12),
        lds: bit(w0, FLAT_LDS_BIT),
    };
    // Only some GLOBAL and SCRATCH loads can write LDS.
    if m.lds && !info.mods.contains(Mods::LDS) {
        return Err(c.bad_modifier("lds", 1));
    }
    let saddr = field(w1, 16, 7);
    // Scratch with saddr 0x7f has neither a VGPR nor an SGPR address.
    let no_address = encoding == Encoding::Scratch && saddr == SCRATCH_NO_ADDRESS;
    let saddr_used = encoding != Encoding::Flat && saddr != SGPR_NULL && !no_address;
    let mut operands = Vec::with_capacity(info.slots.len());
    for (i, slot) in info.slots.iter().enumerate() {
        if i == 0 && info.mods.contains(Mods::GLC_RETURNS) && !m.glc {
            continue;
        }
        // A load to LDS writes no VGPR.
        if slot.field == Field::Vdst && m.lds {
            continue;
        }
        let value = match slot.field {
            Field::Vdst => c.slot_value(slot, field(w1, 24, 8))?,
            Field::Data => c.slot_value(slot, field(w1, 8, 8))?,
            Field::Addr => {
                let first = byte(w1, 0, 8);
                match encoding {
                    Encoding::Flat => c.vgprs(slot.field, first, FLAT_ADDRESS_DWORDS)?,
                    Encoding::Scratch if saddr_used || no_address => Value::Off,
                    Encoding::Scratch => c.vgprs(slot.field, first, 1)?,
                    _ => {
                        let count = if saddr_used { 1 } else { FLAT_ADDRESS_DWORDS };
                        c.vgprs(slot.field, first, count)?
                    }
                }
            }
            _ if !saddr_used => Value::Off,
            _ => {
                let count = if encoding == Encoding::Scratch {
                    SCRATCH_SADDR_DWORDS
                } else {
                    GLOBAL_SADDR_DWORDS
                };
                c.code(Field::Saddr, saddr, count)?
            }
        };
        operands.push(plain(slot, value));
    }
    Ok(c.finish(encoding, info, operands, Modifiers::Flat(m)))
}
