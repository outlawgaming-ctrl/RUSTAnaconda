//! `anaconda-loader`: the console executable loader (step 1 of
//! `docs/design.md`).
//!
//! The console runs x86-64 PE32+ executables, the same format as Windows.
//! [`Executable::parse`] reads one: headers, sections, the import and
//! delay-import tables, base relocations, the TLS directory, the exception
//! table (`pdata`) and the load configuration (`loadcfg`), with every read
//! bounds-checked. [`unwind`] parses the unwind info the exception table
//! points at, for the census. [`Executable::map`] lays it out at an address of our
//! choosing and applies its relocations. [`imports::bind`] splits the imports
//! into those the host implements and those that become loud stubs, which is
//! the import census that orders later work.
//!
//! The executable is the player's own file and is never stored (DATA-RULES.md).
//! Tests build small PE files by hand (`testpe`; other crates' tests turn it
//! on with the `testpe` cargo feature).

#![deny(missing_docs)]

mod bytes;
pub mod imports;
pub mod loadcfg;
pub mod map;
pub mod pdata;
pub mod pe;
pub mod reloc;
#[cfg(any(test, feature = "testpe"))]
pub mod testpe;
pub mod tls;
pub mod unwind;

pub use imports::{Import, ImportDll, Symbol};
pub use pe::{Executable, Protection, Section};

use std::fmt;

/// Why an executable could not be loaded. Each variant names the structure
/// being read, so the message says where the file is wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// A read of `len` bytes at `offset` that runs past the end of the file.
    Truncated {
        /// The structure being read.
        what: &'static str,
        /// File offset of the read.
        offset: usize,
        /// Bytes the read needed.
        len: usize,
    },
    /// A structure whose contents break the format's rules.
    Malformed {
        /// The structure being read.
        what: &'static str,
        /// What is wrong with it.
        detail: String,
    },
    /// A valid file of a kind we do not load (not x86-64, not PE32+).
    Unsupported {
        /// The structure being read.
        what: &'static str,
        /// The feature we do not support.
        detail: String,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Truncated { what, offset, len } => write!(
                f,
                "{what}: needs {len:#x} bytes at offset {offset:#x}, past the end of the file"
            ),
            LoadError::Malformed { what, detail } => write!(f, "{what}: {detail}"),
            LoadError::Unsupported { what, detail } => write!(f, "{what}: unsupported: {detail}"),
        }
    }
}

impl LoadError {
    /// The error with `context` (which entry of a table was being read) put
    /// before its detail. A truncation names a file offset, which says where
    /// already, so it is returned unchanged.
    pub(crate) fn in_context(self, context: impl fmt::Display) -> LoadError {
        match self {
            LoadError::Malformed { what, detail } => LoadError::Malformed {
                what,
                detail: format!("{context}: {detail}"),
            },
            LoadError::Unsupported { what, detail } => LoadError::Unsupported {
                what,
                detail: format!("{context}: {detail}"),
            },
            truncated @ LoadError::Truncated { .. } => truncated,
        }
    }
}

impl std::error::Error for LoadError {}
