//! Operand values: registers, special registers, constants and immediates,
//! and how llvm-mc prints each.

use crate::table::{Field, InlineStyle, LiteralClass};
use std::fmt;

/// Highest SGPR number (s0..s105).
pub const SGPR_LAST: u16 = 105;
/// Trap-handler SGPRs: ttmp0..ttmp15.
const TTMP_COUNT: u16 = 16;
/// VGPRs: v0..v255.
pub const VGPR_COUNT: u16 = 256;
const VCC_LO: u16 = 106;
const VCC_HI: u16 = 107;
const TTMP_FIRST: u16 = 108;
const TTMP_LAST: u16 = 123;
const M0: u16 = 124;
const NULL: u16 = 125;
const EXEC_LO: u16 = 126;
const EXEC_HI: u16 = 127;
const INLINE_ZERO: u16 = 128;
const INLINE_POSITIVE_LAST: u16 = 192;
const INLINE_NEGATIVE_FIRST: u16 = 193;
const INLINE_NEGATIVE_LAST: u16 = 208;
const SHARED_BASE: u16 = 235;
const SHARED_LIMIT: u16 = 236;
const PRIVATE_BASE: u16 = 237;
const PRIVATE_LIMIT: u16 = 238;
const POPS_EXITING_WAVE_ID: u16 = 239;
const FLOAT_FIRST: u16 = 240;
const FLOAT_LAST: u16 = 248;
const VCCZ: u16 = 251;
const EXECZ: u16 = 252;
const SCC: u16 = 253;
const LDS_DIRECT: u16 = 254;
/// Source code meaning "a 32-bit literal follows the instruction".
pub const LITERAL: u16 = 255;
/// Source code of SDWA in VOP1/VOP2/VOPC's src0.
pub const SDWA: u16 = 249;
/// Source code of DPP16 in VOP1/VOP2/VOPC's src0.
pub const DPP16: u16 = 250;
/// Source code of DPP8 in VOP1/VOP2/VOPC's src0.
pub const DPP8: u16 = 233;
/// Source code of DPP8 with fetch-inactive in VOP1/VOP2/VOPC's src0.
pub const DPP8_FI: u16 = 234;
/// Source codes from here on are VGPRs.
pub const VGPR_FIRST: u16 = 256;

/// The kind of operand a scalar or source code names, as far as which
/// operands an instruction field accepts goes (see `table::Accepts`).
///
/// The order is the generator's (`OPERAND_CLASS_NAMES` in `tables.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandClass {
    /// s0..s105.
    Sgpr,
    /// `vcc_lo` (or `vcc` as a pair).
    VccLo,
    /// `vcc_hi`.
    VccHi,
    /// ttmp0..ttmp15.
    Ttmp,
    /// `m0`.
    M0,
    /// `null`.
    Null,
    /// `exec_lo` (or `exec` as a pair).
    ExecLo,
    /// `exec_hi`.
    ExecHi,
    /// Inline integers -16..64.
    InlineInt,
    /// `src_shared_base`, `src_shared_limit`, `src_private_base`,
    /// `src_private_limit`.
    Aperture,
    /// `src_pops_exiting_wave_id`.
    PopsExitingWaveId,
    /// Inline floating-point constants.
    InlineFloat,
    /// `src_vccz`.
    Vccz,
    /// `src_execz`.
    Execz,
    /// `src_scc`.
    Scc,
    /// `src_lds_direct`.
    LdsDirect,
    /// A literal constant.
    Literal,
    /// A VGPR.
    Vgpr,
}

impl OperandClass {
    /// Every class, in bit order.
    pub const ALL: [OperandClass; 18] = [
        OperandClass::Sgpr,
        OperandClass::VccLo,
        OperandClass::VccHi,
        OperandClass::Ttmp,
        OperandClass::M0,
        OperandClass::Null,
        OperandClass::ExecLo,
        OperandClass::ExecHi,
        OperandClass::InlineInt,
        OperandClass::Aperture,
        OperandClass::PopsExitingWaveId,
        OperandClass::InlineFloat,
        OperandClass::Vccz,
        OperandClass::Execz,
        OperandClass::Scc,
        OperandClass::LdsDirect,
        OperandClass::Literal,
        OperandClass::Vgpr,
    ];

    /// The class of a scalar or source `code`; `None` for reserved codes.
    pub fn of(code: u16) -> Option<OperandClass> {
        Some(match code {
            0..=SGPR_LAST => OperandClass::Sgpr,
            VCC_LO => OperandClass::VccLo,
            VCC_HI => OperandClass::VccHi,
            TTMP_FIRST..=TTMP_LAST => OperandClass::Ttmp,
            M0 => OperandClass::M0,
            NULL => OperandClass::Null,
            EXEC_LO => OperandClass::ExecLo,
            EXEC_HI => OperandClass::ExecHi,
            INLINE_ZERO..=INLINE_NEGATIVE_LAST => OperandClass::InlineInt,
            SHARED_BASE..=PRIVATE_LIMIT => OperandClass::Aperture,
            POPS_EXITING_WAVE_ID => OperandClass::PopsExitingWaveId,
            FLOAT_FIRST..=FLOAT_LAST => OperandClass::InlineFloat,
            VCCZ => OperandClass::Vccz,
            EXECZ => OperandClass::Execz,
            SCC => OperandClass::Scc,
            LDS_DIRECT => OperandClass::LdsDirect,
            LITERAL => OperandClass::Literal,
            VGPR_FIRST.. => OperandClass::Vgpr,
            _ => return None,
        })
    }
}

/// A special scalar register or read-only value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    /// `vcc_lo`, or `vcc` as a pair.
    VccLo,
    /// `vcc_hi`.
    VccHi,
    /// `m0`.
    M0,
    /// `null`.
    Null,
    /// `exec_lo`, or `exec` as a pair.
    ExecLo,
    /// `exec_hi`.
    ExecHi,
    /// `src_shared_base`.
    SharedBase,
    /// `src_shared_limit`.
    SharedLimit,
    /// `src_private_base`.
    PrivateBase,
    /// `src_private_limit`.
    PrivateLimit,
    /// `src_pops_exiting_wave_id`.
    PopsExitingWaveId,
    /// `src_vccz`.
    Vccz,
    /// `src_execz`.
    Execz,
    /// `src_scc`.
    Scc,
    /// `src_lds_direct`.
    LdsDirect,
}

impl Special {
    fn name(self, count: u8) -> &'static str {
        match (self, count) {
            (Special::VccLo, 2) => "vcc",
            (Special::ExecLo, 2) => "exec",
            (Special::VccLo, _) => "vcc_lo",
            (Special::VccHi, _) => "vcc_hi",
            (Special::M0, _) => "m0",
            (Special::Null, _) => "null",
            (Special::ExecLo, _) => "exec_lo",
            (Special::ExecHi, _) => "exec_hi",
            (Special::SharedBase, _) => "src_shared_base",
            (Special::SharedLimit, _) => "src_shared_limit",
            (Special::PrivateBase, _) => "src_private_base",
            (Special::PrivateLimit, _) => "src_private_limit",
            (Special::PopsExitingWaveId, _) => "src_pops_exiting_wave_id",
            (Special::Vccz, _) => "src_vccz",
            (Special::Execz, _) => "src_execz",
            (Special::Scc, _) => "src_scc",
            (Special::LdsDirect, _) => "src_lds_direct",
        }
    }
}

/// An inline floating-point constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineFloat {
    /// 0.5.
    Half,
    /// -0.5.
    NegHalf,
    /// 1.0.
    One,
    /// -1.0.
    NegOne,
    /// 2.0.
    Two,
    /// -2.0.
    NegTwo,
    /// 4.0.
    Four,
    /// -4.0.
    NegFour,
    /// 1 / (2 * pi).
    InvTwoPi,
}

/// The inline floats in source-code order (codes 240 to 248).
const INLINE_FLOATS: [InlineFloat; 9] = [
    InlineFloat::Half,
    InlineFloat::NegHalf,
    InlineFloat::One,
    InlineFloat::NegOne,
    InlineFloat::Two,
    InlineFloat::NegTwo,
    InlineFloat::Four,
    InlineFloat::NegFour,
    InlineFloat::InvTwoPi,
];

impl InlineFloat {
    fn short(self) -> &'static str {
        match self {
            InlineFloat::Half => "0.5",
            InlineFloat::NegHalf => "-0.5",
            InlineFloat::One => "1.0",
            InlineFloat::NegOne => "-1.0",
            InlineFloat::Two => "2.0",
            InlineFloat::NegTwo => "-2.0",
            InlineFloat::Four => "4.0",
            InlineFloat::NegFour => "-4.0",
            InlineFloat::InvTwoPi => "0.15915494",
        }
    }

    fn text(self, style: InlineStyle) -> String {
        match (style, self) {
            (InlineStyle::Long, InlineFloat::InvTwoPi) => "0.15915494309189532".to_string(),
            (InlineStyle::Half, f) => format!("0x{:x}", f.half_bits()),
            (_, f) => f.short().to_string(),
        }
    }

    /// The IEEE half-precision bits of the constant: what a half-float
    /// operand reads.
    pub fn half_bits(self) -> u16 {
        match self {
            InlineFloat::Half => 0x3800,
            InlineFloat::NegHalf => 0xb800,
            InlineFloat::One => 0x3c00,
            InlineFloat::NegOne => 0xbc00,
            InlineFloat::Two => 0x4000,
            InlineFloat::NegTwo => 0xc000,
            InlineFloat::Four => 0x4400,
            InlineFloat::NegFour => 0xc400,
            InlineFloat::InvTwoPi => 0x3118,
        }
    }

    /// The constant's value.
    fn value(self) -> f64 {
        match self {
            InlineFloat::Half => 0.5,
            InlineFloat::NegHalf => -0.5,
            InlineFloat::One => 1.0,
            InlineFloat::NegOne => -1.0,
            InlineFloat::Two => 2.0,
            InlineFloat::NegTwo => -2.0,
            InlineFloat::Four => 4.0,
            InlineFloat::NegFour => -4.0,
            InlineFloat::InvTwoPi => 1.0 / (2.0 * std::f64::consts::PI),
        }
    }

    /// The IEEE single-precision bits of the constant: what a 32-bit
    /// operand reads.
    pub fn single_bits(self) -> u32 {
        (self.value() as f32).to_bits()
    }

    /// The IEEE double-precision bits of the constant: what a 64-bit
    /// operand reads.
    pub fn double_bits(self) -> u64 {
        /// The hardware's 1/(2*pi) is one below the correctly rounded
        /// double that `value()` computes.
        const INV_TWO_PI_BITS: u64 = 0x3fc4_5f30_6dc9_c882;
        match self {
            InlineFloat::InvTwoPi => INV_TWO_PI_BITS,
            other => other.value().to_bits(),
        }
    }

    /// The high dword of the IEEE double-precision constant.
    fn double_high_bits(self) -> u32 {
        const HIGH_DWORD_SHIFT: u32 = 32;
        (self.double_bits() >> HIGH_DWORD_SHIFT) as u32
    }
}

/// What an operand holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// SGPRs `first..first+count`.
    Sgpr {
        /// The first SGPR.
        first: u8,
        /// How many.
        count: u8,
        /// The encoding named a register this tuple cannot start on; `first`
        /// is that number with its low bits cleared, as llvm-mc prints it.
        misaligned: bool,
    },
    /// Trap-handler SGPRs `ttmp[first..first+count]`.
    Ttmp {
        /// The first TTMP.
        first: u8,
        /// How many.
        count: u8,
        /// As for [`Value::Sgpr`].
        misaligned: bool,
    },
    /// VGPRs `first..first+count`.
    Vgpr {
        /// The first VGPR.
        first: u8,
        /// How many.
        count: u8,
    },
    /// Separate VGPRs, one per address dword (MIMG non-sequential address).
    VgprList(Vec<u8>),
    /// A special register; `count` 2 for the VCC and EXEC pairs.
    Special {
        /// The register.
        reg: Special,
        /// Its size in dwords.
        count: u8,
    },
    /// An inline integer constant (-16 to 64).
    InlineInt(i8),
    /// An inline floating-point constant.
    InlineFloat(InlineFloat),
    /// A 32-bit literal constant that followed the instruction.
    Literal(u32),
    /// An immediate field (SOPK/SOPP simm16, SMEM probe mask).
    Imm(u32),
    /// Interpolation attribute and channel (0..3 for x, y, z, w).
    Attr {
        /// Attribute number.
        attr: u8,
        /// Channel.
        chan: u8,
    },
    /// Interpolation parameter of `v_interp_mov_f32` (0 p10, 1 p20, 2 p0).
    InterpParam(u16),
    /// An address or base that is not used (`off`).
    Off,
}

/// Why a field's code does not name an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadCode(pub u16);

impl Value {
    /// Whether this is an inline or literal constant rather than a register.
    pub fn is_constant(&self) -> bool {
        matches!(
            self,
            Value::InlineInt(_) | Value::InlineFloat(_) | Value::Literal(_)
        )
    }

    /// The operand named by a scalar or 9-bit source `code`, `count` dwords
    /// wide. A literal code takes `literal`.
    ///
    /// Refused, as llvm-mc refuses them: a register tuple that runs past the
    /// last SGPR, TTMP or VGPR, and a tuple that starts on a register with
    /// no tuple form (`vcc_hi`, `m0`, `exec_hi`, `src_lds_direct`; `vcc_lo`
    /// and `exec_lo` only as pairs).
    pub fn from_code(code: u16, count: u8, literal: u32) -> Result<Value, BadCode> {
        let narrow = |c: u16| u8::try_from(c).map_err(|_| BadCode(code));
        let fits = |first: u16, file_size: u16| {
            if first + u16::from(count.max(1)) <= file_size {
                Ok(())
            } else {
                Err(BadCode(code))
            }
        };
        const PAIR: u8 = 2;
        let single_only = matches!(code, VCC_HI | M0 | EXEC_HI | LDS_DIRECT);
        let pair_at_most = matches!(code, VCC_LO | EXEC_LO);
        if (single_only && count > 1) || (pair_at_most && count > PAIR) {
            return Err(BadCode(code));
        }
        Ok(match code {
            0..=SGPR_LAST => {
                let first = align(code, count);
                fits(first, SGPR_LAST + 1)?;
                Value::Sgpr {
                    first: narrow(first)?,
                    count,
                    misaligned: first != code,
                }
            }
            VCC_LO => special(Special::VccLo, count),
            VCC_HI => special(Special::VccHi, count),
            TTMP_FIRST..=TTMP_LAST => {
                let number = code - TTMP_FIRST;
                let first = align(number, count);
                fits(first, TTMP_COUNT)?;
                Value::Ttmp {
                    first: narrow(first)?,
                    count,
                    misaligned: first != number,
                }
            }
            M0 => special(Special::M0, count),
            NULL => special(Special::Null, count),
            EXEC_LO => special(Special::ExecLo, count),
            EXEC_HI => special(Special::ExecHi, count),
            INLINE_ZERO..=INLINE_POSITIVE_LAST => {
                Value::InlineInt(i8::try_from(code - INLINE_ZERO).map_err(|_| BadCode(code))?)
            }
            INLINE_NEGATIVE_FIRST..=INLINE_NEGATIVE_LAST => Value::InlineInt(
                -i8::try_from(code - INLINE_POSITIVE_LAST).map_err(|_| BadCode(code))?,
            ),
            SHARED_BASE => special(Special::SharedBase, count),
            SHARED_LIMIT => special(Special::SharedLimit, count),
            PRIVATE_BASE => special(Special::PrivateBase, count),
            PRIVATE_LIMIT => special(Special::PrivateLimit, count),
            POPS_EXITING_WAVE_ID => special(Special::PopsExitingWaveId, count),
            FLOAT_FIRST..=FLOAT_LAST => {
                Value::InlineFloat(INLINE_FLOATS[usize::from(code - FLOAT_FIRST)])
            }
            VCCZ => special(Special::Vccz, count),
            EXECZ => special(Special::Execz, count),
            SCC => special(Special::Scc, count),
            LDS_DIRECT => special(Special::LdsDirect, count),
            LITERAL => Value::Literal(literal),
            VGPR_FIRST.. => {
                fits(code - VGPR_FIRST, VGPR_COUNT)?;
                Value::Vgpr {
                    first: narrow(code - VGPR_FIRST)?,
                    count,
                }
            }
            _ => return Err(BadCode(code)),
        })
    }

    /// VGPRs `first..first+count`; refused when they run past v255.
    pub fn vgprs(first: u8, count: u8) -> Result<Value, BadCode> {
        if u16::from(first) + u16::from(count.max(1)) <= VGPR_COUNT {
            Ok(Value::Vgpr { first, count })
        } else {
            Err(BadCode(VGPR_FIRST + u16::from(first)))
        }
    }

    /// Prints the value, constants in `style`.
    pub fn write(&self, f: &mut fmt::Formatter<'_>, consts: Consts) -> fmt::Result {
        match self {
            Value::Sgpr { first, count, .. } => range(f, "s", *first, *count),
            Value::Ttmp { first, count, .. } => range(f, "ttmp", *first, *count),
            Value::Vgpr { first, count } => range(f, "v", *first, *count),
            Value::VgprList(regs) => {
                f.write_str("[")?;
                for (i, r) in regs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "v{r}")?;
                }
                f.write_str("]")
            }
            Value::Special { reg, count } => f.write_str(reg.name(*count)),
            Value::InlineInt(n) => write!(f, "{n}"),
            Value::InlineFloat(c) => f.write_str(&c.text(consts.inline)),
            Value::Literal(bits) => f.write_str(&literal_text(*bits, consts.literal)),
            Value::Imm(n) => write!(f, "{n}"),
            Value::Attr { attr, chan } => {
                const CHANNELS: [char; 4] = ['x', 'y', 'z', 'w'];
                write!(f, "attr{attr}.{}", CHANNELS[usize::from(*chan)])
            }
            Value::InterpParam(p) => {
                const PARAMS: [&str; 3] = ["p10", "p20", "p0"];
                match PARAMS.get(usize::from(*p)) {
                    Some(name) => f.write_str(name),
                    None => write!(f, "invalid_param_{p}"),
                }
            }
            Value::Off => f.write_str("off"),
        }
    }
}

/// Scalar register tuples are aligned: pairs to an even register, larger
/// tuples to a multiple of four. The low bits of a misaligned number are
/// cleared, as llvm-mc's decoder prints it; the operand records that they
/// were set.
fn align(number: u16, count: u8) -> u16 {
    const QUAD: u8 = 4;
    let alignment = match count {
        0..=1 => 1,
        2..=3 => 2,
        _ => u16::from(QUAD),
    };
    number & !(alignment - 1)
}

fn special(reg: Special, count: u8) -> Value {
    Value::Special { reg, count }
}

fn range(f: &mut fmt::Formatter<'_>, prefix: &str, first: u8, count: u8) -> fmt::Result {
    if count <= 1 {
        write!(f, "{prefix}{first}")
    } else {
        let last = u16::from(first) + u16::from(count) - 1;
        write!(f, "{prefix}[{first}:{last}]")
    }
}

/// How an operand prints its constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Consts {
    /// How the 1/(2*pi) inline constant prints.
    pub inline: InlineStyle,
    /// How a literal prints.
    pub literal: LiteralClass,
}

impl Consts {
    /// 32-bit style, for operands that hold no constants.
    pub const PLAIN: Consts = Consts {
        inline: InlineStyle::Short,
        literal: LiteralClass::I32F32,
    };
}

/// The integers llvm-mc prints in decimal: the inline integer range.
fn small_int(value: i64) -> bool {
    const FIRST: i64 = -16;
    const LAST: i64 = 64;
    (FIRST..=LAST).contains(&value)
}

/// A literal as llvm-mc prints it for an operand of `class`.
fn literal_text(bits: u32, class: LiteralClass) -> String {
    const LOW_HALF: u32 = 0xffff;
    let half = bits & LOW_HALF;
    let as_i32 = i64::from(bits as i32);
    let as_i16 = i64::from(half as u16 as i16);
    let named = |matches: &dyn Fn(InlineFloat) -> bool, exact_only: bool| {
        INLINE_FLOATS
            .iter()
            .filter(|c| !(exact_only && **c == InlineFloat::InvTwoPi))
            .find(|c| matches(**c))
            .map(|c| c.short().to_string())
    };
    match class {
        LiteralClass::I32F32 if small_int(as_i32) => as_i32.to_string(),
        LiteralClass::I32F32 => {
            named(&|c| c.single_bits() == bits, false).unwrap_or_else(|| format!("0x{bits:x}"))
        }
        LiteralClass::F16 if small_int(as_i16) => as_i16.to_string(),
        LiteralClass::F16 => named(&|c| u32::from(c.half_bits()) == half, false)
            .unwrap_or_else(|| format!("0x{half:x}")),
        LiteralClass::I16 if small_int(as_i16) => as_i16.to_string(),
        LiteralClass::I16 => format!("0x{half:x}"),
        LiteralClass::V2F16 if small_int(as_i32) => as_i32.to_string(),
        LiteralClass::V2F16 => named(&|c| u32::from(c.half_bits()) == bits, false)
            .unwrap_or_else(|| format!("0x{bits:x}")),
        LiteralClass::F64 if bits == 0 => "0".to_string(),
        // 1/(2*pi) has low bits a 32-bit literal cannot hold.
        LiteralClass::F64 => {
            named(&|c| c.double_high_bits() == bits, true).unwrap_or_else(|| format!("0x{bits:x}"))
        }
        LiteralClass::I64 if small_int(i64::from(bits)) => bits.to_string(),
        LiteralClass::I64 | LiteralClass::Hex => format!("0x{bits:x}"),
    }
}

/// One operand of a decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operand {
    /// The field it was read from.
    pub field: Field,
    /// What it holds.
    pub value: Value,
    /// How its constants print.
    pub consts: Consts,
    /// Input modifiers (VOP3, SDWA and DPP sources).
    pub input: InputMods,
}

/// Source input modifiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputMods {
    /// Negate (floating point) or, for SDWA integer sources, sign extend.
    pub neg: bool,
    /// Absolute value.
    pub abs: bool,
    /// SDWA sign extension.
    pub sext: bool,
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let InputMods { neg, abs, sext } = self.input;
        if sext {
            f.write_str("sext(")?;
        }
        // llvm-mc writes a bare negated constant as `neg(..)`, so that a
        // negative constant does not read as a double minus.
        let neg_call = neg && !abs && self.value.is_constant();
        if neg_call {
            f.write_str("neg(")?;
        } else if neg {
            f.write_str("-")?;
        }
        if abs {
            f.write_str("|")?;
        }
        self.value.write(f, self.consts)?;
        if abs {
            f.write_str("|")?;
        }
        if neg_call {
            f.write_str(")")?;
        }
        if sext {
            f.write_str(")")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Show<'a>(&'a Value, Consts);

    impl fmt::Display for Show<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.0.write(f, self.1)
        }
    }

    fn text(code: u16, count: u8) -> String {
        let value = Value::from_code(code, count, 0x1234_5678).unwrap();
        Show(&value, Consts::PLAIN).to_string()
    }

    fn consts(inline: InlineStyle, literal: LiteralClass) -> Consts {
        Consts { inline, literal }
    }

    #[test]
    fn scalar_codes_name_registers() {
        assert_eq!(text(0, 1), "s0");
        assert_eq!(text(4, 2), "s[4:5]");
        assert_eq!(text(105, 1), "s105");
        assert_eq!(text(106, 1), "vcc_lo");
        assert_eq!(text(106, 2), "vcc");
        assert_eq!(text(107, 1), "vcc_hi");
        assert_eq!(text(108, 1), "ttmp0");
        assert_eq!(text(112, 4), "ttmp[4:7]");
        assert_eq!(text(124, 1), "m0");
        assert_eq!(text(125, 1), "null");
        assert_eq!(text(126, 1), "exec_lo");
        assert_eq!(text(126, 2), "exec");
        assert_eq!(text(127, 1), "exec_hi");
    }

    #[test]
    fn scalar_tuples_are_aligned() {
        assert_eq!(text(5, 2), "s[4:5]");
        assert_eq!(text(6, 4), "s[4:7]");
        assert_eq!(text(7, 8), "s[4:11]");
        assert_eq!(text(109, 2), "ttmp[0:1]");
        assert_eq!(text(5, 1), "s5");
    }

    #[test]
    fn misaligned_tuples_say_so() {
        let sgpr = |code, count| match Value::from_code(code, count, 0) {
            Ok(Value::Sgpr { misaligned, .. }) => misaligned,
            other => panic!("{code}: {other:?}"),
        };
        assert!(sgpr(5, 2));
        assert!(sgpr(6, 4));
        assert!(!sgpr(4, 2));
        assert!(!sgpr(8, 4));
        assert!(!sgpr(5, 1));
        let ttmp = |code, count| match Value::from_code(code, count, 0) {
            Ok(Value::Ttmp { misaligned, .. }) => misaligned,
            other => panic!("{code}: {other:?}"),
        };
        assert!(ttmp(TTMP_FIRST + 1, 2));
        assert!(!ttmp(TTMP_FIRST + 2, 2));
    }

    #[test]
    fn constant_codes_name_constants() {
        assert_eq!(text(128, 1), "0");
        assert_eq!(text(192, 1), "64");
        assert_eq!(text(193, 1), "-1");
        assert_eq!(text(208, 1), "-16");
        assert_eq!(text(240, 1), "0.5");
        assert_eq!(text(248, 1), "0.15915494");
        assert_eq!(text(255, 1), "0x12345678");
        assert_eq!(text(256, 1), "v0");
        assert_eq!(text(511, 1), "v255");
        assert_eq!(text(258, 3), "v[2:4]");
        assert_eq!(text(235, 1), "src_shared_base");
        assert_eq!(text(254, 1), "src_lds_direct");
    }

    /// llvm-mc refuses each of these (s_mov_b64 sources, s_load sdata,
    /// buffer resources, VOP3 64-bit sources), and so do we.
    #[test]
    fn tuples_need_a_register_with_a_tuple_form() {
        for code in [VCC_HI, M0, EXEC_HI, LDS_DIRECT] {
            assert!(Value::from_code(code, 1, 0).is_ok(), "{code} as one dword");
            assert_eq!(Value::from_code(code, 2, 0), Err(BadCode(code)));
        }
        for code in [VCC_LO, EXEC_LO] {
            assert!(Value::from_code(code, 2, 0).is_ok(), "{code} as a pair");
            assert_eq!(Value::from_code(code, 4, 0), Err(BadCode(code)));
        }
        // null and constants have every width.
        assert!(Value::from_code(NULL, 16, 0).is_ok());
        assert!(Value::from_code(INLINE_ZERO, 2, 0).is_ok());
    }

    #[test]
    fn tuples_stay_inside_their_register_file() {
        // s[104:107] runs past s105; s[100:103] does not.
        assert_eq!(Value::from_code(104, 4, 0), Err(BadCode(104)));
        assert_eq!(text(100, 4), "s[100:103]");
        assert_eq!(text(105, 1), "s105");
        // ttmp[12:19] runs past ttmp15.
        assert_eq!(Value::from_code(TTMP_FIRST + 12, 8, 0), Err(BadCode(120)));
        assert_eq!(text(TTMP_FIRST + 12, 4), "ttmp[12:15]");
        // v[255:256] runs past v255.
        assert_eq!(Value::from_code(511, 2, 0), Err(BadCode(511)));
        assert_eq!(text(510, 2), "v[254:255]");
        assert_eq!(Value::vgprs(254, 4), Err(BadCode(510)));
        assert_eq!(
            Value::vgprs(252, 4),
            Ok(Value::Vgpr {
                first: 252,
                count: 4
            })
        );
    }

    #[test]
    fn every_code_has_its_class() {
        let cases = [
            (0, OperandClass::Sgpr),
            (SGPR_LAST, OperandClass::Sgpr),
            (VCC_LO, OperandClass::VccLo),
            (TTMP_LAST, OperandClass::Ttmp),
            (INLINE_NEGATIVE_LAST, OperandClass::InlineInt),
            (PRIVATE_LIMIT, OperandClass::Aperture),
            (FLOAT_LAST, OperandClass::InlineFloat),
            (LDS_DIRECT, OperandClass::LdsDirect),
            (LITERAL, OperandClass::Literal),
            (VGPR_FIRST, OperandClass::Vgpr),
        ];
        for (code, class) in cases {
            assert_eq!(OperandClass::of(code), Some(class), "{code}");
        }
        assert_eq!(OperandClass::of(INLINE_NEGATIVE_LAST + 1), None);
        assert_eq!(OperandClass::of(SDWA), None);
    }

    #[test]
    fn reserved_codes_are_refused() {
        for code in [209, 220, 232] {
            assert_eq!(Value::from_code(code, 1, 0), Err(BadCode(code)));
        }
    }

    #[test]
    fn inline_floats_have_the_hardware_bits() {
        assert_eq!(InlineFloat::One.single_bits(), 0x3f80_0000);
        assert_eq!(InlineFloat::NegHalf.double_bits(), 0xbfe0_0000_0000_0000);
        assert_eq!(InlineFloat::InvTwoPi.single_bits(), 0x3e22_f983);
        // llvm-mc encodes only this double as the inline constant.
        assert_eq!(InlineFloat::InvTwoPi.double_bits(), 0x3fc4_5f30_6dc9_c882);
    }

    #[test]
    fn inline_floats_follow_the_operand_style() {
        let inv = Value::InlineFloat(InlineFloat::InvTwoPi);
        let long = consts(InlineStyle::Long, LiteralClass::F64);
        let half = consts(InlineStyle::Half, LiteralClass::I16);
        assert_eq!(Show(&inv, long).to_string(), "0.15915494309189532");
        assert_eq!(Show(&inv, half).to_string(), "0x3118");
        assert_eq!(Show(&inv, Consts::PLAIN).to_string(), "0.15915494");
    }

    /// Each class against values whose llvm-mc text was recorded with
    /// tools/rdna-tables (LITERAL_PROBES).
    #[test]
    fn literals_print_by_class() {
        use LiteralClass::*;
        let cases: &[(LiteralClass, u32, &str)] = &[
            (I32F32, 0xffff_fff0, "-16"),
            (I32F32, 0xffff_ffef, "0xffffffef"),
            (I32F32, 0xbf80_0000, "-1.0"),
            (I32F32, 0x3c00, "0x3c00"),
            (F16, 0x3f80_0000, "0"),
            (F16, 0xffff_3c00, "1.0"),
            (F16, 0x3e22_f983, "0xf983"),
            (F16, 0xfff0, "-16"),
            (I16, 0x3c00, "0x3c00"),
            (I16, 0xffff_ffef, "0xffef"),
            (V2F16, 0x3c00, "1.0"),
            (V2F16, 0xffff_3c00, "0xffff3c00"),
            (V2F16, 0xfff0, "0xfff0"),
            (F64, 0, "0"),
            (F64, 5, "0x5"),
            (F64, 0xbff0_0000, "-1.0"),
            (F64, 0x3fc4_5f30, "0x3fc45f30"),
            (I64, 64, "64"),
            (I64, 0xffff_fff0, "0xfffffff0"),
            (Hex, 0, "0x0"),
        ];
        for (class, bits, want) in cases {
            assert_eq!(literal_text(*bits, *class), *want, "{class:?} {bits:#x}");
        }
    }
}
