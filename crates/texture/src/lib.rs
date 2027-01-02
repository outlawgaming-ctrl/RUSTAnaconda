//! `anaconda-texture`: the console's texture layouts, as pure logic (§2.3,
//! §5 step 6).
//!
//! The console keeps a texture's elements (texels, or 4x4 blocks) in tiled
//! order: memory is cut into blocks, and inside a block each bit of an
//! element's byte offset is the XOR of some bits of its coordinates. A PC
//! GPU takes rows. This crate is the one place that converts between the
//! two: [`Description`] reads what the title asked for, [`format`] sizes its
//! elements, [`Layout`] names the order it asked for, [`Tiling`] copies
//! tiled elements out as rows, [`Rows`] says where each subresource lies in
//! those rows, and [`Tiles`] which 64 KiB tiles each level of a tiled
//! texture takes. [`Order`] puts them together: where one level of one slice
//! of a description lies in the console's memory, and its copy out as rows.
//!
//! Of the console's own modes [`Order`] knows mode 10 (64 KiB blocks), for
//! elements of 1, 2, 4, 8 and 16 bytes, and mode 0 (rows), which it takes as
//! the packed rows the host's texture computer tells the title to write, not
//! as the console would pad them. It refuses the rest by name.

mod description;
pub mod format;
mod layout;
mod order;
mod rows;
mod tiles;
mod tiling;

pub use description::{Description, DESCRIPTION_BYTES};
pub use layout::{Layout, UnknownLayout, ROWS_MODE, TILES_64K_MODE};
pub use order::{Order, OrderRefusal};
pub use rows::{CopyError, Rows, Subresource};
pub use tiles::{PackedMips, SubresourceTiles, TileShape, Tiles, PACKED_TILE};
pub use tiling::{AddressBit, Equation, Tiling, TilingError};
