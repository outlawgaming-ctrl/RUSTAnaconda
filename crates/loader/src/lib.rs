//! `anaconda-loader`: the console executable loader (step 1 of
//! `docs/design.md`).
//!
//! The console runs x86-64 PE32+ executables, the same format as Windows.
//! [`Executable::parse`] reads one: headers, sections, the import and
//! delay-import tables, base relocations and the TLS directory, with every
//! read bounds-checked. [`Executable::map`] lays it out at an address of our
//! choosing and applies its relocations. [`imports::bind`] splits the imports
//! into those the host implements and those that become loud stubs, which is
//! the import census that orders later work.
//!
//! The executable is the player's own file and is never stored (DATA-RULES.md).
//! Tests build small PE files by hand (`testpe`).

mod bytes;
pub mod imports;
pub mod map;
pub mod pe;
pub mod reloc;
#[cfg(test)]
pub(crate) mod testpe;
pub mod tls;

pub use imports::{Import, ImportDll, Symbol};
pub use pe::{Executable, Section};

use std::fmt;

/// Why an executable could not be loaded. Each variant names the structure
/// being read, so the message says where the file is wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// A read past the end of the file or of the mapped image.
    Truncated { what: &'static str, offset: usize },
    /// A structure whose contents break the format's rules.
    Malformed { what: &'static str, detail: String },
    /// A valid file of a kind we do not load (not x86-64, not PE32+).
    Unsupported { what: &'static str, detail: String },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Truncated { what, offset } => {
                write!(f, "{what}: file ends before offset {offset:#x}")
            }
            LoadError::Malformed { what, detail } => write!(f, "{what}: {detail}"),
            LoadError::Unsupported { what, detail } => write!(f, "{what}: unsupported: {detail}"),
        }
    }
}

impl std::error::Error for LoadError {}
