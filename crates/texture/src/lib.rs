//! `anaconda-texture`: the console's texture layouts, as pure logic (§2.3,
//! §5 step 6).
//!
//! The console keeps a texture's elements (texels, or 4x4 blocks) in tiled
//! order: memory is cut into blocks, and inside a block each bit of an
//! element's byte offset is the XOR of some bits of its coordinates. A PC
//! GPU takes rows. This crate is the one place that converts between the
//! two: [`Description`] reads what the title asked for, [`format`] sizes its
//! elements, [`Layout`] names the order it asked for, and [`Tiling`] copies
//! tiled elements out as rows.
//!
//! The bit patterns of the console's own modes are not here yet: until they
//! are checked against a real texture, [`Tiling`] takes its [`Equation`]
//! from the caller.

mod description;
pub mod format;
mod layout;
mod tiling;

pub use description::{Description, DESCRIPTION_BYTES};
pub use layout::{Layout, UnknownLayout};
pub use tiling::{AddressBit, Equation, Tiling, TilingError};
