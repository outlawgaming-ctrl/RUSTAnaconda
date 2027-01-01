//! A decoded instruction: its encoding, opcode, operands and modifiers.

use crate::operand::Operand;
use crate::table::{Field, OpInfo};
use std::fmt;

/// The instruction encodings of RDNA2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Encoding {
    /// Scalar ALU, two sources.
    Sop2,
    /// Scalar ALU with a 16-bit immediate.
    Sopk,
    /// Scalar ALU, one source.
    Sop1,
    /// Scalar compare.
    Sopc,
    /// Scalar program control.
    Sopp,
    /// Scalar memory.
    Smem,
    /// Vector ALU, two sources.
    Vop2,
    /// Vector ALU, one source.
    Vop1,
    /// Vector compare.
    Vopc,
    /// Vector ALU, three sources (and the VOP3 forms of VOP1, VOP2 and VOPC).
    Vop3,
    /// Packed vector ALU.
    Vop3p,
    /// Parameter interpolation.
    Vintrp,
    /// LDS and GDS.
    Ds,
    /// Untyped buffer memory.
    Mubuf,
    /// Typed buffer memory.
    Mtbuf,
    /// Image memory.
    Mimg,
    /// Export.
    Exp,
    /// Flat memory.
    Flat,
    /// Scratch (private) memory.
    Scratch,
    /// Global memory.
    Global,
}

impl Encoding {
    /// Every encoding.
    pub const ALL: [Encoding; 20] = [
        Encoding::Sop2,
        Encoding::Sopk,
        Encoding::Sop1,
        Encoding::Sopc,
        Encoding::Sopp,
        Encoding::Smem,
        Encoding::Vop2,
        Encoding::Vop1,
        Encoding::Vopc,
        Encoding::Vop3,
        Encoding::Vop3p,
        Encoding::Vintrp,
        Encoding::Ds,
        Encoding::Mubuf,
        Encoding::Mtbuf,
        Encoding::Mimg,
        Encoding::Exp,
        Encoding::Flat,
        Encoding::Scratch,
        Encoding::Global,
    ];
}

impl fmt::Display for Encoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Encoding::Sop2 => "SOP2",
            Encoding::Sopk => "SOPK",
            Encoding::Sop1 => "SOP1",
            Encoding::Sopc => "SOPC",
            Encoding::Sopp => "SOPP",
            Encoding::Smem => "SMEM",
            Encoding::Vop2 => "VOP2",
            Encoding::Vop1 => "VOP1",
            Encoding::Vopc => "VOPC",
            Encoding::Vop3 => "VOP3",
            Encoding::Vop3p => "VOP3P",
            Encoding::Vintrp => "VINTRP",
            Encoding::Ds => "DS",
            Encoding::Mubuf => "MUBUF",
            Encoding::Mtbuf => "MTBUF",
            Encoding::Mimg => "MIMG",
            Encoding::Exp => "EXP",
            Encoding::Flat => "FLAT",
            Encoding::Scratch => "SCRATCH",
            Encoding::Global => "GLOBAL",
        };
        f.write_str(name)
    }
}

/// The wave size a program runs at. Lane masks (VCC, EXEC, compare
/// results, carries) are one SGPR in wave32 and an SGPR pair in wave64.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Wave {
    /// 32 lanes.
    #[default]
    Wave32,
    /// 64 lanes.
    Wave64,
}

impl Wave {
    /// Dwords in a lane mask.
    pub fn mask_dwords(self) -> u8 {
        match self {
            Wave::Wave32 => 1,
            Wave::Wave64 => 2,
        }
    }

    /// Lanes in a wave.
    pub fn lanes(self) -> usize {
        match self {
            Wave::Wave32 => 32,
            Wave::Wave64 => 64,
        }
    }
}

/// SDWA (sub-dword addressing) fields of a VOP1, VOP2 or VOPC instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sdwa {
    /// Destination select (VOP1/VOP2).
    pub dst_sel: u8,
    /// What happens to the destination bits not written (VOP1/VOP2).
    pub dst_unused: u8,
    /// Clamp the result.
    pub clamp: bool,
    /// Output modifier: 0 none, 1 `mul:2`, 2 `mul:4`, 3 `div:2`.
    pub omod: u8,
    /// Which part of src0 is read.
    pub src0_sel: u8,
    /// Which part of src1 is read.
    pub src1_sel: u8,
    /// Whether any source neg or abs bit is set, as [`Dpp16::source_mods`].
    pub source_mods: bool,
    /// Whether a source sext, neg or abs bit is set that the opcode does not
    /// take: no operand reports it, llvm-mc refuses it, the decoder takes it.
    pub stray_mods: bool,
    /// VOPC: the scalar destination code when not VCC.
    pub sdst: Option<u8>,
}

/// DPP16 fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dpp16 {
    /// The lane-movement control.
    pub ctrl: u16,
    /// Whether any source neg or abs bit is set. The operands report them
    /// only on opcodes that take them; on the rest they are stray bits,
    /// which llvm-mc refuses and the decoder takes.
    pub source_mods: bool,
    /// Rows written.
    pub row_mask: u8,
    /// Banks written.
    pub bank_mask: u8,
    /// Read zero where the source lane is out of bounds.
    pub bound_ctrl: bool,
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// DPP8 fields: the source lane for each lane of a group of eight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dpp8 {
    /// The source lane of each lane.
    pub lanes: [u8; 8],
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// Buffer (MUBUF and MTBUF) fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    /// The 12-bit byte offset.
    pub offset: u16,
    /// An offset VGPR is used.
    pub offen: bool,
    /// An index VGPR is used.
    pub idxen: bool,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// Device-coherent.
    pub dlc: bool,
    /// The load writes LDS instead of a VGPR.
    pub lds: bool,
    /// A status dword follows the data.
    pub tfe: bool,
    /// MTBUF unified format.
    pub format: Option<u8>,
}

/// Image (MIMG) fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    /// Components read or written.
    pub dmask: u8,
    /// The dimension (`SQ_RSRC_IMG_*`).
    pub dim: u8,
    /// Unnormalized coordinates.
    pub unorm: bool,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// Device-coherent.
    pub dlc: bool,
    /// 128-bit resource.
    pub r128: bool,
    /// A status dword follows the data.
    pub tfe: bool,
    /// LOD warning.
    pub lwe: bool,
    /// 16-bit addresses.
    pub a16: bool,
    /// 16-bit data.
    pub d16: bool,
    /// Extra dwords of non-sequential addresses (0 when not NSA).
    pub nsa_dwords: u8,
}

/// FLAT, GLOBAL and SCRATCH fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flat {
    /// The byte offset (signed for GLOBAL and SCRATCH).
    pub offset: i16,
    /// Globally coherent.
    pub glc: bool,
    /// System-level coherent.
    pub slc: bool,
    /// Device-coherent.
    pub dlc: bool,
    /// GLOBAL/SCRATCH: the load writes LDS instead of a VGPR.
    pub lds: bool,
}

/// Export fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Export {
    /// The target (`mrt0`, `pos0`, `param0`, ...).
    pub target: u8,
    /// Which of the four sources are written.
    pub enable: u8,
    /// Two 16-bit values per register.
    pub compr: bool,
    /// The last export of its kind.
    pub done: bool,
    /// Valid mask.
    pub vm: bool,
}

/// The modifiers of an instruction, by encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modifiers {
    /// An encoding without modifiers.
    None,
    /// SMEM.
    Smem {
        /// Globally coherent.
        glc: bool,
        /// Device-coherent.
        dlc: bool,
        /// The 21-bit signed immediate offset.
        offset: i32,
    },
    /// VOP3.
    Vop3 {
        /// Clamp the result.
        clamp: bool,
        /// Output modifier: 0 none, 1 `mul:2`, 2 `mul:4`, 3 `div:2`.
        omod: u8,
        /// Half selects: one bit per source, then the destination.
        op_sel: u8,
        /// Absolute value, one bit per source.
        abs: u8,
        /// Negate, one bit per source.
        neg: u8,
        /// Interpolation from the high half (src0 bit 8 of VOP3 interp).
        high: bool,
        /// The destination field of an opcode with no destination operand
        /// (`v_cmpx`, `v_nop` ...), which llvm-mc neither prints nor checks;
        /// `None` when the opcode has a destination.
        unused_dst: Option<u8>,
    },
    /// VOP3P.
    Vop3p {
        /// Clamp the result.
        clamp: bool,
        /// High-half selects for the low result, one bit per source.
        op_sel: u8,
        /// High-half selects for the high result, one bit per source.
        op_sel_hi: u8,
        /// Negate the low halves, one bit per source.
        neg_lo: u8,
        /// Negate the high halves, one bit per source.
        neg_hi: u8,
    },
    /// VOP1, VOP2 or VOPC with an SDWA dword.
    Sdwa(Sdwa),
    /// VOP1, VOP2 or VOPC with a DPP16 dword.
    Dpp16(Dpp16),
    /// VOP1, VOP2 or VOPC with a DPP8 dword.
    Dpp8(Dpp8),
    /// DS.
    Ds {
        /// The first offset byte.
        offset0: u8,
        /// The second offset byte.
        offset1: u8,
        /// GDS rather than LDS.
        gds: bool,
    },
    /// MUBUF or MTBUF.
    Buffer(Buffer),
    /// MIMG.
    Image(Image),
    /// FLAT, GLOBAL or SCRATCH.
    Flat(Flat),
    /// EXP.
    Export(Export),
}

impl Modifiers {
    /// The 16-bit offset of a DS instruction that has one (`offset1` is its
    /// high byte); `None` for other encodings.
    pub fn ds_offset(&self) -> Option<u16> {
        match *self {
            Modifiers::Ds {
                offset0, offset1, ..
            } => Some(u16::from_le_bytes([offset0, offset1])),
            _ => None,
        }
    }
}

/// One decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    /// Its encoding.
    pub encoding: Encoding,
    /// Its opcode, mnemonic and operand shape.
    pub info: &'static OpInfo,
    /// Operands in the order llvm-mc prints them.
    pub operands: Vec<Operand>,
    /// Encoding-specific modifiers.
    pub modifiers: Modifiers,
    /// Size in dwords, literal and extension dwords included.
    pub dwords: usize,
    /// The wave size the operands were sized for.
    pub wave: Wave,
}

impl Instruction {
    /// The operand read from `field`, if any.
    pub fn operand(&self, field: Field) -> Option<&Operand> {
        self.operands.iter().find(|o| o.field == field)
    }
}
