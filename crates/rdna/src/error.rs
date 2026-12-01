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
    Truncated { needed: usize, available: usize },
    /// The high bits match no encoding.
    UnknownEncoding,
    /// The encoding is known but this opcode is not valid on gfx1030.
    UnknownOpcode { encoding: Encoding, opcode: u16 },
    /// A field holds a code that names no operand.
    BadOperand { field: Field, code: u16 },
    /// A modifier field holds a value the opcode cannot take, such as an
    /// image dim with no address form.
    BadModifier { modifier: &'static str, value: u32 },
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
        write!(f, "dword {} (0x{:08x}): ", self.offset, self.word)?;
        match self.kind {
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
        }
    }
}

impl std::error::Error for DecodeError {}
