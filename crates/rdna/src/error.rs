//! Decode errors. Every word that cannot be decoded is an error with its
//! offset and value; nothing is skipped.

use crate::instruction::Encoding;
use crate::table::Field;
use std::fmt;

/// Why a word could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `at` is past the end of the program.
    OutOfRange,
    /// The instruction needs more dwords than the program has left.
    Truncated {
        /// Dwords the instruction needs.
        needed: usize,
        /// Dwords left from its offset.
        available: usize,
    },
    /// The high bits match no encoding.
    UnknownEncoding,
    /// The encoding is known but this opcode is not valid on gfx1030.
    UnknownOpcode {
        /// The encoding.
        encoding: Encoding,
        /// The opcode field's value.
        opcode: u16,
    },
    /// A field holds a code that names no operand the opcode takes there.
    BadOperand {
        /// The field.
        field: Field,
        /// The code it holds.
        code: u16,
    },
    /// A modifier field holds a value the opcode cannot take, such as an
    /// image dim with no address form.
    BadModifier {
        /// The modifier's name as llvm-mc prints it.
        modifier: &'static str,
        /// The value it holds.
        value: u32,
    },
    /// The src0 code asks for an extension (DPP16, DPP8 or SDWA) that this
    /// opcode does not have.
    UnsupportedExtension {
        /// The opcode's encoding.
        encoding: Encoding,
        /// The opcode.
        opcode: u16,
        /// `dpp16`, `dpp8` or `sdwa`.
        extension: &'static str,
    },
}

/// A decode failure at a dword offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// Dword offset of the instruction's first word.
    pub offset: usize,
    /// The instruction's first word (0 when `offset` is out of range).
    pub word: u32,
    /// What was wrong.
    pub kind: ErrorKind,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "dword {} (0x{:08x}): {}",
            self.offset, self.word, self.kind
        )
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ErrorKind::OutOfRange => f.write_str("offset is past the end of the program"),
            ErrorKind::Truncated { needed, available } => write!(
                f,
                "instruction needs {needed} dwords but only {available} remain"
            ),
            ErrorKind::UnknownEncoding => f.write_str("no RDNA2 encoding has these high bits"),
            ErrorKind::UnknownOpcode { encoding, opcode } => {
                write!(f, "{encoding} opcode {opcode:#x} is not valid on gfx1030")
            }
            ErrorKind::BadOperand { field, code } => {
                write!(f, "{field:?} holds {code}, which names no operand")
            }
            ErrorKind::BadModifier { modifier, value } => {
                write!(f, "{modifier} {value} is not valid for this opcode")
            }
            ErrorKind::UnsupportedExtension {
                encoding,
                opcode,
                extension,
            } => write!(
                f,
                "{encoding} opcode {opcode:#x} has no {extension} form on gfx1030"
            ),
        }
    }
}

impl std::error::Error for DecodeError {}
