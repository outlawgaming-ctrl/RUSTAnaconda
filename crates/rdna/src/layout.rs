//! Where each encoding keeps its fields: the one list the decoder reads
//! words with and the tests build words with.
//!
//! The positions were worked out by hand from llvm-mc's assembler output
//! (`-show-encoding`); they are not generated, and the llvm-mc cross-check
//! tests check them. A module per encoding lists its prefix, opcode and
//! operand fields; fields of the second dword say so.

use crate::operand;

/// Bits `shift..shift + width` of a dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bits {
    /// The lowest bit.
    pub shift: u32,
    /// How many bits, 1 to 32.
    pub width: u32,
}

impl Bits {
    /// Bits `shift..shift + width`.
    pub const fn at(shift: u32, width: u32) -> Bits {
        Bits { shift, width }
    }

    /// The single bit `shift`.
    pub const fn bit(shift: u32) -> Bits {
        Bits { shift, width: 1 }
    }

    /// The field's bits, in place.
    pub const fn mask(self) -> u32 {
        (u32::MAX >> (u32::BITS - self.width)) << self.shift
    }

    /// The field's value in `word`.
    pub const fn get(self, word: u32) -> u32 {
        (word & self.mask()) >> self.shift
    }

    /// Whether a one-bit field is set in `word`.
    pub const fn is_set(self, word: u32) -> bool {
        self.get(word) != 0
    }

    /// `word` with the field set to `value`, cut to the field's width.
    pub const fn put(self, word: u32, value: u32) -> u32 {
        (word & !self.mask()) | ((value << self.shift) & self.mask())
    }
}

/// A fixed value in fixed bits that names an encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefix {
    /// Where the prefix is.
    pub bits: Bits,
    /// What it holds.
    pub value: u32,
}

impl Prefix {
    const fn new(shift: u32, width: u32, value: u32) -> Prefix {
        Prefix {
            bits: Bits::at(shift, width),
            value,
        }
    }

    /// Whether `word` carries the prefix.
    pub const fn matches(self, word: u32) -> bool {
        self.bits.get(word) == self.value
    }

    /// `word` with the prefix written in.
    pub const fn put(self, word: u32) -> u32 {
        self.bits.put(word, self.value)
    }
}

/// Dwords of the 64-bit encodings (SMEM, VOP3, VOP3P, DS, MUBUF, MTBUF,
/// MIMG before its NSA dwords, EXP and FLAT), and of a VOP1, VOP2 or VOPC
/// with its extension dword.
pub const LONG_DWORDS: usize = 2;

/// Prefixes the decoder tells encodings apart by before the narrow ones.
pub mod class {
    use super::Prefix;

    /// VOP1, VOP2 and VOPC: bit 31 clear.
    pub const VECTOR_ALU: Prefix = Prefix::new(31, 1, 0);
    /// SOP1, SOP2, SOPK, SOPC and SOPP.
    pub const SCALAR_ALU: Prefix = Prefix::new(30, 2, 0b10);
    /// The six-bit prefix of the 64-bit encodings.
    pub const WIDE: super::Bits = super::Bits::at(26, 6);
}

/// Operand fields every SOP encoding keeps in the same place.
pub mod sop {
    use super::Bits;

    /// Scalar destination.
    pub const SDST: Bits = Bits::at(16, 7);
    /// First scalar source.
    pub const SSRC0: Bits = Bits::at(0, 8);
    /// Second scalar source.
    pub const SSRC1: Bits = Bits::at(8, 8);
    /// The 16-bit immediate of SOPK and SOPP.
    pub const SIMM16: Bits = Bits::at(0, 16);
}

/// SOP2: two scalar sources.
pub mod sop2 {
    use super::Bits;

    /// The opcode; [`class::SCALAR_ALU`](super::class::SCALAR_ALU) is the
    /// prefix, and an opcode that reaches a narrower prefix is that
    /// encoding instead.
    pub const OPCODE: Bits = Bits::at(23, 7);
}

/// SOPK: a destination and a 16-bit immediate.
pub mod sopk {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(28, 4, 0b1011);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(23, 5);
}

/// The nine-bit prefix of SOP1, SOPC and SOPP.
const SOP_PREFIX: (u32, u32) = (23, 9);

/// SOP1: one scalar source.
pub mod sop1 {
    use super::{Bits, Prefix, SOP_PREFIX};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(SOP_PREFIX.0, SOP_PREFIX.1, 0x17d);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(8, 8);
}

/// SOPC: scalar compares.
pub mod sopc {
    use super::{Bits, Prefix, SOP_PREFIX};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(SOP_PREFIX.0, SOP_PREFIX.1, 0x17e);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(16, 7);
}

/// SOPP: program control with a 16-bit immediate.
pub mod sopp {
    use super::{Bits, Prefix, SOP_PREFIX};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(SOP_PREFIX.0, SOP_PREFIX.1, 0x17f);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(16, 7);
}

/// SMEM: scalar memory.
pub mod smem {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b111101);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(18, 8);
    /// The base address, in SGPR pairs.
    pub const SBASE: Bits = Bits::at(0, 6);
    /// The data register.
    pub const SDATA: Bits = Bits::at(6, 7);
    /// Device-coherent.
    pub const DLC: Bits = Bits::bit(14);
    /// Globally coherent.
    pub const GLC: Bits = Bits::bit(16);
    /// Second dword: the signed byte offset.
    pub const OFFSET: Bits = Bits::at(0, 21);
    /// Second dword: the SGPR offset.
    pub const SOFFSET: Bits = Bits::at(25, 7);
}

/// Fields VOP1, VOP2 and VOPC share, and the src0 codes that ask for an
/// extension dword.
pub mod vop {
    use super::Bits;
    use crate::operand;

    /// The first source, a 9-bit source code.
    pub const SRC0: Bits = Bits::at(0, 9);
    /// The second source, a VGPR.
    pub const VSRC1: Bits = Bits::at(9, 8);
    /// The destination VGPR (VOP1 and VOP2).
    pub const VDST: Bits = Bits::at(17, 8);
    /// The src0 code that asks for an SDWA dword.
    pub const SRC0_SDWA: u16 = operand::SDWA;
    /// The src0 code that asks for a DPP16 dword.
    pub const SRC0_DPP16: u16 = operand::DPP16;
    /// The src0 code that asks for a DPP8 dword.
    pub const SRC0_DPP8: u16 = operand::DPP8;
    /// The src0 code that asks for a DPP8 dword with fetch-inactive.
    pub const SRC0_DPP8_FI: u16 = operand::DPP8_FI;
}

/// VOP1: one source.
pub mod vop1 {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(25, 7, 0x3f);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(9, 8);
}

/// VOP2: two sources; any VECTOR_ALU word that is not VOP1 or VOPC.
pub mod vop2 {
    use super::Bits;

    /// The opcode; values that reach the VOP1 and VOPC prefixes are those
    /// encodings instead.
    pub const OPCODE: Bits = Bits::at(25, 6);
}

/// VOPC: vector compares.
pub mod vopc {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(25, 7, 0x3e);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(17, 8);
}

/// The SDWA extension dword.
pub mod sdwa {
    use super::Bits;
    use crate::table::Mods;

    /// The src0 VGPR.
    pub const SRC0: Bits = Bits::at(0, 8);
    /// The destination select (VOP1 and VOP2).
    pub const DST_SEL: Bits = Bits::at(8, 3);
    /// What happens to the unselected destination bits.
    pub const DST_UNUSED: Bits = Bits::at(11, 2);
    /// Clamp.
    pub const CLAMP: Bits = Bits::bit(13);
    /// Output modifier.
    pub const OMOD: Bits = Bits::at(14, 2);
    /// VOPC: the scalar destination, in place of the destination fields.
    pub const SDST: Bits = Bits::at(8, 7);
    /// VOPC: [`SDST`] is used rather than VCC.
    pub const SDST_ENABLE: Bits = Bits::bit(15);
    /// The src0 select.
    pub const SRC0_SEL: Bits = Bits::at(16, 3);
    /// Sign-extend src0.
    pub const SRC0_SEXT: Bits = Bits::bit(19);
    /// Negate src0.
    pub const SRC0_NEG: Bits = Bits::bit(20);
    /// Absolute value of src0.
    pub const SRC0_ABS: Bits = Bits::bit(21);
    /// A bit llvm-mc ignores.
    pub const SRC0_SPARE: Bits = Bits::bit(22);
    /// src0 is a scalar source code, not a VGPR.
    pub const SRC0_SCALAR: Bits = Bits::bit(23);
    /// The src1 select.
    pub const SRC1_SEL: Bits = Bits::at(24, 3);
    /// Sign-extend src1.
    pub const SRC1_SEXT: Bits = Bits::bit(27);
    /// Negate src1.
    pub const SRC1_NEG: Bits = Bits::bit(28);
    /// Absolute value of src1.
    pub const SRC1_ABS: Bits = Bits::bit(29);
    /// A bit llvm-mc ignores.
    pub const SRC1_SPARE: Bits = Bits::bit(30);
    /// src1 is a scalar source code, not a VGPR.
    pub const SRC1_SCALAR: Bits = Bits::bit(31);
    /// Every source modifier bit: neg and abs of src0 and src1.
    pub const SOURCE_MODS: u32 =
        SRC0_NEG.mask() | SRC0_ABS.mask() | SRC1_NEG.mask() | SRC1_ABS.mask();
    /// Each source modifier bit, and what an opcode that takes it has.
    pub const MODS: [(Bits, Mods); 6] = [
        (SRC0_SEXT, Mods::SEXT0),
        (SRC0_NEG, Mods::NEG0),
        (SRC0_ABS, Mods::ABS0),
        (SRC1_SEXT, Mods::SEXT1),
        (SRC1_NEG, Mods::NEG1),
        (SRC1_ABS, Mods::ABS1),
    ];
}

/// The DPP16 extension dword.
pub mod dpp16 {
    use super::Bits;

    /// The src0 VGPR.
    pub const SRC0: Bits = Bits::at(0, 8);
    /// The lane-movement control.
    pub const CTRL: Bits = Bits::at(8, 9);
    /// Fetch inactive lanes.
    pub const FI: Bits = Bits::bit(18);
    /// Write zero where the source lane is out of bounds.
    pub const BOUND_CTRL: Bits = Bits::bit(19);
    /// Negate src0, or sign-extend it for integer opcodes.
    pub const SRC0_NEG: Bits = Bits::bit(20);
    /// Absolute value of src0.
    pub const SRC0_ABS: Bits = Bits::bit(21);
    /// Negate src1, or sign-extend it for integer opcodes.
    pub const SRC1_NEG: Bits = Bits::bit(22);
    /// Absolute value of src1.
    pub const SRC1_ABS: Bits = Bits::bit(23);
    /// Every source modifier bit: neg and abs of src0 and src1.
    pub const SOURCE_MODS: u32 =
        SRC0_NEG.mask() | SRC0_ABS.mask() | SRC1_NEG.mask() | SRC1_ABS.mask();
    /// Banks written.
    pub const BANK_MASK: Bits = Bits::at(24, 4);
    /// Rows written.
    pub const ROW_MASK: Bits = Bits::at(28, 4);
}

/// The DPP8 extension dword.
pub mod dpp8 {
    use super::Bits;

    /// The src0 VGPR.
    pub const SRC0: Bits = Bits::at(0, 8);
    /// Lanes in a group, each with a selector.
    pub const LANES: u32 = 8;
    const LANE_SHIFT: u32 = 8;
    const LANE_BITS: u32 = 3;

    /// The source-lane selector of lane `i` (below [`LANES`]).
    pub const fn lane(i: u32) -> Bits {
        Bits::at(LANE_SHIFT + i * LANE_BITS, LANE_BITS)
    }
}

/// Source fields VOP3 and VOP3P share in their second dword.
pub mod vop3_sources {
    use super::Bits;

    /// The three 9-bit source codes, src0 first.
    pub const SRC: [Bits; 3] = [Bits::at(0, 9), Bits::at(9, 9), Bits::at(18, 9)];
}

/// VOP3: three sources, with VOP3a and VOP3b forms.
pub mod vop3 {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b110101);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(16, 10);
    /// The destination.
    pub const VDST: Bits = Bits::at(0, 8);
    /// VOP3a: absolute value, one bit per source.
    pub const ABS: Bits = Bits::at(8, 3);
    /// VOP3b: the scalar destination, where VOP3a has abs and op_sel.
    pub const SDST: Bits = Bits::at(8, 7);
    /// VOP3a: op_sel, one bit per source then the destination.
    pub const OP_SEL: Bits = Bits::at(11, 4);
    /// Clamp.
    pub const CLAMP: Bits = Bits::bit(15);
    /// Second dword: output modifier.
    pub const OMOD: Bits = Bits::at(27, 2);
    /// Second dword: negate, one bit per source.
    pub const NEG: Bits = Bits::at(29, 3);
    /// Interpolation: the attribute in src0.
    pub const INTERP_ATTR: Bits = Bits::at(0, 6);
    /// Interpolation: the channel in src0.
    pub const INTERP_CHAN: Bits = Bits::at(6, 2);
    /// Interpolation: the high-half bit in src0.
    pub const INTERP_HIGH: Bits = Bits::bit(8);
}

/// VOP3P: packed math.
pub mod vop3p {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(24, 8, 0xcc);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(16, 7);
    /// The destination.
    pub const VDST: Bits = Bits::at(0, 8);
    /// Negate the high halves, one bit per source.
    pub const NEG_HI: Bits = Bits::at(8, 3);
    /// Select the high half for the low result, one bit per source.
    pub const OP_SEL: Bits = Bits::at(11, 3);
    /// op_sel_hi of src2.
    pub const OP_SEL_HI2: Bits = Bits::bit(14);
    /// Clamp.
    pub const CLAMP: Bits = Bits::bit(15);
    /// Second dword: op_sel_hi of src0 and src1.
    pub const OP_SEL_HI: Bits = Bits::at(27, 2);
    /// Second dword: negate the low halves, one bit per source.
    pub const NEG_LO: Bits = Bits::at(29, 3);
}

/// VINTRP: parameter interpolation.
pub mod vintrp {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b110010);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(16, 2);
    /// The source VGPR, or the parameter of `v_interp_mov_f32`.
    pub const VSRC: Bits = Bits::at(0, 8);
    /// The channel.
    pub const CHAN: Bits = Bits::at(8, 2);
    /// The attribute.
    pub const ATTR: Bits = Bits::at(10, 6);
    /// The destination.
    pub const VDST: Bits = Bits::at(18, 8);
}

/// EXP: exports.
pub mod exp {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b111110);
    /// Which sources are exported.
    pub const ENABLE: Bits = Bits::at(0, 4);
    /// The target.
    pub const TARGET: Bits = Bits::at(4, 6);
    /// Two halves per register.
    pub const COMPR: Bits = Bits::bit(10);
    /// The last export.
    pub const DONE: Bits = Bits::bit(11);
    /// Valid mask.
    pub const VM: Bits = Bits::bit(12);
    /// Sources (registers) an export names.
    pub const SOURCES: u32 = 4;
    const VSRC_BITS: u32 = 8;

    /// Second dword: the VGPR of source `i` (below [`SOURCES`]).
    pub const fn vsrc(i: u32) -> Bits {
        Bits::at(i * VSRC_BITS, VSRC_BITS)
    }
}

/// DS: LDS and GDS.
pub mod ds {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b110110);
    /// The first offset byte.
    pub const OFFSET0: Bits = Bits::at(0, 8);
    /// The second offset byte.
    pub const OFFSET1: Bits = Bits::at(8, 8);
    /// GDS rather than LDS.
    pub const GDS: Bits = Bits::bit(17);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(18, 8);
    /// Second dword: the address.
    pub const ADDR: Bits = Bits::at(0, 8);
    /// Second dword: the first data register.
    pub const DATA0: Bits = Bits::at(8, 8);
    /// Second dword: the second data register.
    pub const DATA1: Bits = Bits::at(16, 8);
    /// Second dword: the destination.
    pub const VDST: Bits = Bits::at(24, 8);
}

/// Fields MUBUF and MTBUF share.
pub mod buffer {
    use super::Bits;

    /// The byte offset.
    pub const OFFSET: Bits = Bits::at(0, 12);
    /// An offset VGPR is used.
    pub const OFFEN: Bits = Bits::bit(12);
    /// An index VGPR is used.
    pub const IDXEN: Bits = Bits::bit(13);
    /// Globally coherent.
    pub const GLC: Bits = Bits::bit(14);
    /// Device-coherent.
    pub const DLC: Bits = Bits::bit(15);
    /// Second dword: the address VGPRs.
    pub const VADDR: Bits = Bits::at(0, 8);
    /// Second dword: the data VGPRs.
    pub const VDATA: Bits = Bits::at(8, 8);
    /// Second dword: the resource, in SGPR quads.
    pub const SRSRC: Bits = Bits::at(16, 5);
    /// Second dword: system-level coherent.
    pub const SLC: Bits = Bits::bit(22);
    /// Second dword: a status dword follows the data.
    pub const TFE: Bits = Bits::bit(23);
    /// Second dword: the SGPR offset.
    pub const SOFFSET: Bits = Bits::at(24, 8);
}

/// MUBUF: untyped buffers.
pub mod mubuf {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b111000);
    /// The load writes LDS.
    pub const LDS: Bits = Bits::bit(16);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(18, 8);
}

/// MTBUF: typed buffers.
pub mod mtbuf {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b111010);
    /// The opcode's low bits.
    pub const OPCODE_LOW: Bits = Bits::at(16, 3);
    /// The data format.
    pub const FORMAT: Bits = Bits::at(19, 7);
    /// Second dword: the opcode's high bit, above [`OPCODE_LOW`].
    pub const OPCODE_HIGH: Bits = Bits::bit(21);
}

/// MIMG: images.
pub mod mimg {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b111100);
    /// The opcode's high bit, above [`OPCODE`].
    pub const OPCODE_HIGH: Bits = Bits::bit(0);
    /// NSA dwords after the second dword.
    pub const NSA: Bits = Bits::at(1, 2);
    /// The dimension.
    pub const DIM: Bits = Bits::at(3, 3);
    /// Device-coherent.
    pub const DLC: Bits = Bits::bit(7);
    /// Components read or written.
    pub const DMASK: Bits = Bits::at(8, 4);
    /// Unnormalized coordinates.
    pub const UNORM: Bits = Bits::bit(12);
    /// Globally coherent.
    pub const GLC: Bits = Bits::bit(13);
    /// 128-bit resource.
    pub const R128: Bits = Bits::bit(15);
    /// A status dword follows the data.
    pub const TFE: Bits = Bits::bit(16);
    /// LOD warning.
    pub const LWE: Bits = Bits::bit(17);
    /// The opcode's low bits.
    pub const OPCODE: Bits = Bits::at(18, 7);
    /// System-level coherent.
    pub const SLC: Bits = Bits::bit(25);
    /// Second dword: the first address VGPR.
    pub const VADDR: Bits = Bits::at(0, 8);
    /// Second dword: the data VGPRs.
    pub const VDATA: Bits = Bits::at(8, 8);
    /// Second dword: the resource, in SGPR quads.
    pub const SRSRC: Bits = Bits::at(16, 5);
    /// Second dword: the sampler, in SGPR quads.
    pub const SSAMP: Bits = Bits::at(21, 5);
    /// Second dword: 16-bit addresses.
    pub const A16: Bits = Bits::bit(30);
    /// Second dword: 16-bit data.
    pub const D16: Bits = Bits::bit(31);
    /// Addresses per NSA dword.
    pub const NSA_ADDRESSES_PER_DWORD: usize = 4;
    const NSA_ADDRESS_BITS: u32 = 8;

    /// The NSA address `k` (counted from the second address) within its
    /// NSA dword.
    pub const fn nsa_address(k: usize) -> Bits {
        Bits::at(
            (k % NSA_ADDRESSES_PER_DWORD) as u32 * NSA_ADDRESS_BITS,
            NSA_ADDRESS_BITS,
        )
    }
}

/// FLAT, SCRATCH and GLOBAL.
pub mod flat {
    use super::{Bits, Prefix};

    /// The prefix.
    pub const PREFIX: Prefix = Prefix::new(26, 6, 0b110111);
    /// The byte offset (signed for SCRATCH and GLOBAL).
    pub const OFFSET: Bits = Bits::at(0, 12);
    /// Device-coherent.
    pub const DLC: Bits = Bits::bit(12);
    /// The load writes LDS.
    pub const LDS: Bits = Bits::bit(13);
    /// The segment: [`SEG_FLAT`], [`SEG_SCRATCH`] or [`SEG_GLOBAL`].
    pub const SEG: Bits = Bits::at(14, 2);
    /// [`SEG`] of FLAT.
    pub const SEG_FLAT: u32 = 0;
    /// [`SEG`] of SCRATCH.
    pub const SEG_SCRATCH: u32 = 1;
    /// [`SEG`] of GLOBAL.
    pub const SEG_GLOBAL: u32 = 2;
    /// Globally coherent.
    pub const GLC: Bits = Bits::bit(16);
    /// System-level coherent.
    pub const SLC: Bits = Bits::bit(17);
    /// The opcode.
    pub const OPCODE: Bits = Bits::at(18, 7);
    /// Second dword: the address VGPRs.
    pub const ADDR: Bits = Bits::at(0, 8);
    /// Second dword: the data VGPRs.
    pub const DATA: Bits = Bits::at(8, 8);
    /// Second dword: the scalar address.
    pub const SADDR: Bits = Bits::at(16, 7);
    /// Second dword: the destination.
    pub const VDST: Bits = Bits::at(24, 8);
}

/// The source code of a literal constant.
pub const LITERAL: u16 = operand::LITERAL;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_reads_and_writes_only_its_bits() {
        let f = Bits::at(4, 3);
        assert_eq!(f.mask(), 0x70);
        assert_eq!(f.get(0xffff_ffff), 7);
        assert_eq!(f.put(0, 0xf), 0x70);
        assert_eq!(f.put(0xffff_ffff, 0), 0xffff_ff8f);
        assert_eq!(Bits::at(0, 32).mask(), u32::MAX);
        assert!(Bits::bit(31).is_set(1 << 31));
    }

    #[test]
    fn a_prefix_matches_the_words_it_writes() {
        assert!(sopp::PREFIX.matches(sopp::PREFIX.put(0)));
        assert!(!sopp::PREFIX.matches(sop1::PREFIX.put(0)));
    }
}
