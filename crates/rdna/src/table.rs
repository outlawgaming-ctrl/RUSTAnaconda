//! The shape of the generated opcode tables in `tables.rs`.
//!
//! Each valid opcode of an encoding has an [`OpInfo`]: its mnemonic as
//! llvm-mc prints it and the operands it prints, in order, as [`Slot`]s. A
//! slot names the instruction field it comes from and its size in dwords.

use crate::instruction::Encoding;
use crate::tables;

/// The instruction field an operand is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    /// Scalar destination.
    Sdst,
    /// First scalar source.
    Ssrc0,
    /// Second scalar source.
    Ssrc1,
    /// Scalar memory data register.
    Sdata,
    /// Scalar memory base address.
    Sbase,
    /// Offset register of a scalar or buffer memory access.
    Soffset,
    /// Vector (or, for some opcodes, scalar) destination.
    Vdst,
    /// Second source of VOP2 and VOPC: always a VGPR.
    Vsrc1,
    /// First source: any register, constant or literal.
    Src0,
    /// Second source of VOP3 and VOP3P.
    Src1,
    /// Third source of VOP3 and VOP3P.
    Src2,
    /// Source of VINTRP.
    Vsrc,
    /// Address of DS, FLAT, GLOBAL and SCRATCH accesses.
    Addr,
    /// First data operand of DS.
    Data0,
    /// Second data operand of DS.
    Data1,
    /// Data of buffer and image accesses.
    Vdata,
    /// Buffer or image resource descriptor.
    Srsrc,
    /// Image sampler descriptor.
    Ssamp,
    /// Address of buffer and image accesses.
    Vaddr,
    /// Data of FLAT, GLOBAL and SCRATCH stores and atomics.
    Data,
    /// Scalar base address of GLOBAL and SCRATCH accesses.
    Saddr,
    /// The implicit VCC operand (a lane mask).
    Vcc,
    /// Interpolation parameter of `v_interp_mov_f32` (`p10`, `p20`, `p0`).
    InterpParam,
    /// Attribute and channel of interpolation.
    Attr,
    /// A literal constant that is always present (`v_fmaak_f32`'s K).
    Literal,
    /// The 16-bit immediate of SOPK and SOPP, or the SMEM probe mask.
    Imm,
}

/// Which register file a slot's field names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegFile {
    /// A VGPR number.
    V,
    /// A scalar operand code (SGPRs, VCC, EXEC, M0, null, TTMPs, ...).
    S,
    /// A 9-bit source code: scalar code, inline constant, literal or VGPR.
    Src,
    /// Not a register (immediates, attributes).
    None,
}

/// How a source prints the inline constant 1/(2*pi), as llvm-mc does for
/// its type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineStyle {
    /// `0.15915494` (32-bit and half-precision floats).
    Short,
    /// `0.15915494309189532` (64-bit operands).
    Long,
    /// `0x3118`, the half-precision bits (16-bit integers).
    Half,
}

/// How a source prints a literal constant, as llvm-mc does for its type.
/// Each class is a function of the literal's 32 bits; see
/// `operand::literal_text`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiteralClass {
    /// 32-bit: small integers in decimal, single-precision inline values by
    /// name, else hex.
    I32F32,
    /// Half precision: the low 16 bits, small integers in decimal, inline
    /// values by name, else hex.
    F16,
    /// 16-bit integer: the low 16 bits, small integers in decimal, else hex.
    I16,
    /// Packed halves: small integers in decimal, half-precision inline values
    /// (upper half zero) by name, else hex.
    V2F16,
    /// Double precision: the literal is the high dword; double-precision
    /// inline values by name, else hex.
    F64,
    /// 64-bit integer: zero-extended; 0 to 64 in decimal, else hex.
    I64,
    /// Always hex (the K constant of `v_fmamk`/`v_fmaak`).
    Hex,
}

/// How SOPP and SOPK print their 16-bit immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmFormat {
    /// Not printed (or not an SOPP/SOPK opcode).
    None,
    /// Decimal.
    Unsigned,
    /// Hexadecimal.
    Hex,
    /// Decimal up to the largest inline integer, hexadecimal above.
    Small,
    /// A branch offset in dwords, printed as an unsigned decimal.
    Branch,
    /// `s_waitcnt` counters.
    Waitcnt,
    /// `sendmsg(...)`.
    Sendmsg,
    /// `hwreg(...)`.
    Hwreg,
    /// `s_waitcnt_depctr` counters.
    Depctr,
}

/// Modifier support and shape flags of an opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mods(u32);

impl Mods {
    pub const NONE: Mods = Mods(0);
    /// VOP3/VOP3P (and SDWA for VOP1/VOP2/VOPC): clamp prints.
    pub const CLAMP: Mods = Mods(1 << 0);
    /// VOP3 (and SDWA): output modifier prints.
    pub const OMOD: Mods = Mods(1 << 1);
    // Source modifiers: VOP3, and DPP/SDWA for VOP1/VOP2/VOPC.
    pub const ABS0: Mods = Mods(1 << 2);
    pub const ABS1: Mods = Mods(1 << 3);
    pub const ABS2: Mods = Mods(1 << 4);
    pub const NEG0: Mods = Mods(1 << 5);
    pub const NEG1: Mods = Mods(1 << 6);
    pub const NEG2: Mods = Mods(1 << 7);
    pub const OPSEL0: Mods = Mods(1 << 8);
    pub const OPSEL1: Mods = Mods(1 << 9);
    pub const OPSEL2: Mods = Mods(1 << 10);
    pub const OPSEL3: Mods = Mods(1 << 11);
    /// VOP3P: `neg_hi` prints.
    pub const NEGHI0: Mods = Mods(1 << 12);
    /// VOP3P: `op_sel_hi` prints.
    pub const OPSELHI0: Mods = Mods(1 << 13);
    /// A literal constant always follows (`v_fmaak_f32`, `s_setreg_imm32_b32`).
    pub const LITERAL_K: Mods = Mods(1 << 14);
    /// FLAT atomics: with glc set the old value is returned to a vdst.
    pub const GLC_RETURNS: Mods = Mods(1 << 15);
    /// MIMG: four data dwords whatever the dmask.
    pub const DATA4: Mods = Mods(1 << 16);
    /// MIMG ray intersection: no dmask or dim is printed.
    pub const RAY: Mods = Mods(1 << 17);
    /// DS: two 8-bit offsets (`offset0`, `offset1`) instead of one 16-bit.
    pub const DS_TWO_OFFSETS: Mods = Mods(1 << 18);
    /// DS: the offset is a swizzle pattern.
    pub const DS_SWIZZLE: Mods = Mods(1 << 19);
    /// VOP3P: `op_sel_hi` defaults to all ones.
    pub const OPSELHI_ONE: Mods = Mods(1 << 20);
    /// SDWA: src0 sign extension prints; VOP3: src0's negate bit prints as
    /// sign extension (an integer source).
    pub const SEXT0: Mods = Mods(1 << 21);
    /// As `SEXT0`, for src1.
    pub const SEXT1: Mods = Mods(1 << 22);
    /// VOP3: src2's negate bit prints as sign extension.
    pub const SEXT2: Mods = Mods(1 << 23);
    /// DPP: src0's negate bit prints as sign extension (an integer source).
    pub const DPP_SEXT0: Mods = Mods(1 << 26);
    /// As `DPP_SEXT0`, for src1.
    pub const DPP_SEXT1: Mods = Mods(1 << 27);
    /// VOP1/VOP2/VOPC without operands: an extension source code still
    /// takes an extension dword (`v_nop`). Other such opcodes ignore it.
    pub const BARE_EXTENSIONS: Mods = Mods(1 << 28);
    /// MUBUF: `tfe` prints and adds a data dword.
    pub const TFE: Mods = Mods(1 << 24);
    /// MUBUF: `lds` prints, and the data goes to LDS instead of `vdata`.
    pub const LDS: Mods = Mods(1 << 25);

    /// True when every flag of `other` is set.
    pub const fn contains(self, other: Mods) -> bool {
        self.0 & other.0 == other.0
    }
}

impl Mods {
    /// All of `flags` together (a `const` union, for the generated tables).
    pub const fn of(flags: &[Mods]) -> Mods {
        let mut bits = 0;
        let mut i = 0;
        while i < flags.len() {
            bits |= flags[i].0;
            i += 1;
        }
        Mods(bits)
    }
}

/// One printed operand of an opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    /// The field it is read from.
    pub field: Field,
    /// The register file of that field.
    pub file: RegFile,
    /// Size in dwords in wave32 (0 when not a register).
    pub dwords: u8,
    /// A lane mask: one dword in wave32, two in wave64.
    pub lane_mask: bool,
    /// How the 1/(2*pi) inline constant prints.
    pub inline: InlineStyle,
    /// How a literal prints.
    pub literal: LiteralClass,
}

/// Builds a [`Slot`]; short, so the generated table stays readable.
pub(crate) const fn s(
    field: Field,
    file: RegFile,
    dwords: u8,
    lane_mask: bool,
    inline: InlineStyle,
    literal: LiteralClass,
) -> Slot {
    Slot {
        field,
        file,
        dwords,
        lane_mask,
        inline,
        literal,
    }
}

/// One valid opcode of an encoding.
#[derive(Debug, PartialEq, Eq)]
pub struct OpInfo {
    /// The opcode field's value.
    pub op: u16,
    /// The mnemonic as llvm-mc prints it (with `_e32`/`_e64` where it does).
    pub name: &'static str,
    /// Printed operands, in order.
    pub slots: &'static [Slot],
    /// Modifier support and shape flags.
    pub mods: Mods,
    /// How SOPP and SOPK print their immediate.
    pub imm: ImmFormat,
}

impl OpInfo {
    /// The slot reading `field`, if the opcode prints it.
    pub fn slot(&self, field: Field) -> Option<&'static Slot> {
        self.slots.iter().find(|s| s.field == field)
    }
}

/// Every valid opcode of `encoding`, sorted by opcode.
/// The opcode table of `encoding`, sorted by opcode.
pub fn opcodes(encoding: Encoding) -> &'static [OpInfo] {
    match encoding {
        Encoding::Sop2 => tables::SOP2,
        Encoding::Sopk => tables::SOPK,
        Encoding::Sop1 => tables::SOP1,
        Encoding::Sopc => tables::SOPC,
        Encoding::Sopp => tables::SOPP,
        Encoding::Smem => tables::SMEM,
        Encoding::Vop2 => tables::VOP2,
        Encoding::Vop1 => tables::VOP1,
        Encoding::Vopc => tables::VOPC,
        Encoding::Vop3 => tables::VOP3,
        Encoding::Vop3p => tables::VOP3P,
        Encoding::Vintrp => tables::VINTRP,
        Encoding::Ds => tables::DS,
        Encoding::Mubuf => tables::MUBUF,
        Encoding::Mtbuf => tables::MTBUF,
        Encoding::Mimg => tables::MIMG,
        Encoding::Exp => std::slice::from_ref(&crate::decode::EXP_INFO),
        Encoding::Flat => tables::FLAT,
        Encoding::Scratch => tables::SCRATCH,
        Encoding::Global => tables::GLOBAL,
    }
}

/// Looks `op` up in a table sorted by opcode.
pub(crate) fn find(table: &'static [OpInfo], op: u16) -> Option<&'static OpInfo> {
    table
        .binary_search_by_key(&op, |info| info.op)
        .ok()
        .map(|i| &table[i])
}

/// How an image opcode's data and address sizes follow its fields.
///
/// llvm-mc decodes an image instruction as a default form and then looks
/// for the form with the data and address sizes the fields ask for. When
/// there is none, the default form is printed: `data_fallback` data dwords
/// and `address_fallback` addresses (an NSA encoding: its cap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageShape {
    pub op: u16,
    /// Addresses by `[a16][dim]`: 0 where llvm-mc refuses the dim,
    /// [`ImageShape::TOO_MANY`] where no form holds them.
    pub address: [[u8; 8]; 2],
    /// Bit `n` set: a form with `n` data dwords exists.
    pub data_sizes: u8,
    pub data_fallback: u8,
    pub address_fallback: u8,
    /// Whether d16 decodes.
    pub d16: bool,
    /// By NSA dword count 1-3: the most addresses an NSA form holds, 0 when
    /// that count does not decode.
    pub nsa_caps: [u8; 3],
}

impl ImageShape {
    /// An address count no form of the opcode holds.
    pub const TOO_MANY: u8 = 0xFF;
}

/// The shape of image opcode `op`.
pub(crate) fn image_shape(op: u16) -> Option<&'static ImageShape> {
    tables::MIMG_SHAPES
        .binary_search_by_key(&op, |s| s.op)
        .ok()
        .map(|i| &tables::MIMG_SHAPES[i])
}

/// Looks up a name in a `(number, name)` table.
pub(crate) fn name_of<K: PartialEq + Copy>(
    table: &[(K, &'static str)],
    key: K,
) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, n)| *n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every generated table must be sorted for [`find`]'s binary search.
    #[test]
    fn opcode_tables_are_sorted_and_unique() {
        for encoding in Encoding::ALL {
            let table = opcodes(encoding);
            assert!(
                table.windows(2).all(|w| w[0].op < w[1].op),
                "{encoding} is not sorted by opcode"
            );
        }
        assert!(
            tables::MIMG_SHAPES.windows(2).all(|w| w[0].op < w[1].op),
            "MIMG_SHAPES is not sorted by opcode"
        );
    }

    #[test]
    fn find_returns_the_entry_or_none() {
        let info = find(tables::SOP1, 0x03).expect("s_mov_b32");
        assert_eq!(info.name, "s_mov_b32");
        assert!(find(tables::SOP1, 0xff).is_none());
    }
}
