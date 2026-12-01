//! A decoded instruction: its encoding, opcode, operands and modifiers.

use crate::operand::Operand;
use crate::table::{Field, OpInfo};
use std::fmt;

/// The instruction encodings of RDNA2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Encoding {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Exp,
    Flat,
    Scratch,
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
    #[default]
    Wave32,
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
}

/// SDWA (sub-dword addressing) fields of a VOP1, VOP2 or VOPC instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sdwa {
    /// Destination select (VOP1/VOP2).
    pub dst_sel: u8,
    /// What happens to the destination bits not written (VOP1/VOP2).
    pub dst_unused: u8,
    pub clamp: bool,
    pub omod: u8,
    pub src0_sel: u8,
    pub src1_sel: u8,
    /// VOPC: the scalar destination code when not VCC.
    pub sdst: Option<u8>,
}

/// DPP16 fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dpp16 {
    pub ctrl: u16,
    pub row_mask: u8,
    pub bank_mask: u8,
    pub bound_ctrl: bool,
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// DPP8 fields: the source lane for each lane of a group of eight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dpp8 {
    pub lanes: [u8; 8],
    /// Fetch inactive lanes.
    pub fi: bool,
}

/// Buffer (MUBUF and MTBUF) fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub offset: u16,
    pub offen: bool,
    pub idxen: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub lds: bool,
    pub tfe: bool,
    /// MTBUF unified format.
    pub format: Option<u8>,
}

/// Image (MIMG) fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub dmask: u8,
    pub dim: u8,
    pub unorm: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub r128: bool,
    pub tfe: bool,
    pub lwe: bool,
    pub a16: bool,
    pub d16: bool,
    /// Extra dwords of non-sequential addresses (0 when not NSA).
    pub nsa_dwords: u8,
}

/// FLAT, GLOBAL and SCRATCH fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flat {
    pub offset: i16,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    /// GLOBAL/SCRATCH: the load writes LDS instead of a VGPR.
    pub lds: bool,
}

/// Export fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Export {
    pub target: u8,
    /// Which of the four sources are written.
    pub enable: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
}

/// The modifiers of an instruction, by encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modifiers {
    None,
    Smem {
        glc: bool,
        dlc: bool,
        /// The 21-bit signed immediate offset.
        offset: i32,
    },
    Vop3 {
        clamp: bool,
        omod: u8,
        op_sel: u8,
        abs: u8,
        neg: u8,
        /// Interpolation from the high half (src0 bit 8 of VOP3 interp).
        high: bool,
    },
    Vop3p {
        clamp: bool,
        op_sel: u8,
        op_sel_hi: u8,
        neg_lo: u8,
        neg_hi: u8,
    },
    Sdwa(Sdwa),
    Dpp16(Dpp16),
    Dpp8(Dpp8),
    Ds {
        offset0: u8,
        offset1: u8,
        gds: bool,
    },
    Buffer(Buffer),
    Image(Image),
    Flat(Flat),
    Export(Export),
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
