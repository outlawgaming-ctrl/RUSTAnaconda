//! Where the elements of one mip level of one slice lie in a texture's
//! console memory, and the copy of them out into rows.
//!
//! The tiled orders are the vendor's public address library's (MIT), as Mesa
//! ships it: the bit tables of `ADDR_SW_64KB_D` (mode 10, no pipe XOR), and
//! the places of the levels that share the mip tail. Rows lie where the host's
//! own answers have the title write them ([`Rows`]).

use crate::format::{self, Texel};
use crate::tiles::TILE_LOG2;
use crate::tiling::row_slices;
use crate::{
    AddressBit, Description, Equation, Layout, Rows, Tiles, Tiling, TilingError, ROWS_MODE,
    TILES_64K_MODE,
};
use std::fmt;

/// `D3D12_RESOURCE_DIMENSION_TEXTURE2D`.
const TEXTURE_2D: u32 = 3;

/// Where the levels in the mip tail start, from the tail's first byte: the
/// tail's first level takes the first of these whatever its size, and each
/// smaller one the next.
const TAIL_SLOTS: [u64; 12] = [
    0x8000, 0x4000, 0x2000, 0x1000, 0x800, 0x600, 0x500, 0x400, 0x300, 0x200, 0x100, 0,
];

/// Offset bits in a 64 KiB block.
type BlockBits = [AddressBit; TILE_LOG2 as usize];

/// An offset bit that is bit `bit` of x, counted in bytes.
const fn x(bit: u32) -> AddressBit {
    AddressBit {
        x: 1 << bit,
        y: 0,
        z: 0,
    }
}

/// An offset bit that is bit `bit` of the element's row.
const fn y(bit: u32) -> AddressBit {
    AddressBit {
        x: 0,
        y: 1 << bit,
        z: 0,
    }
}

/// The bits of a block of 1-byte elements, lowest first.
#[rustfmt::skip]
const ELEMENTS_OF_1: BlockBits = [
    x(0), x(1), x(2), y(1), y(0), y(2), x(3), y(3),
    y(4), x(4), y(5), x(5), y(6), x(6), y(7), x(7),
];
/// The bits of a block of 2-byte elements, lowest first.
#[rustfmt::skip]
const ELEMENTS_OF_2: BlockBits = [
    x(0), x(1), x(2), x(3), y(0), y(1), y(2), x(4),
    y(3), x(5), y(4), x(6), y(5), x(7), y(6), x(8),
];
/// The bits of a block of 4-byte elements, lowest first. The one size the
/// chip's variants order in two ways; this is the later's, whose
/// instructions the title's shaders use (`v_fma_legacy_f32`).
#[rustfmt::skip]
const ELEMENTS_OF_4: BlockBits = [
    x(0), x(1), x(2), x(3), y(0), y(1), x(4), y(2),
    y(3), x(5), y(4), x(6), y(5), x(7), y(6), x(8),
];
/// The bits of a block of 8-byte elements, lowest first.
#[rustfmt::skip]
const ELEMENTS_OF_8: BlockBits = [
    x(0), x(1), x(2), x(3), y(0), x(4), x(5), y(1),
    y(2), x(6), y(3), x(7), y(4), x(8), y(5), x(9),
];
/// The bits of a block of 16-byte elements, lowest first.
#[rustfmt::skip]
const ELEMENTS_OF_16: BlockBits = [
    x(0), x(1), x(2), x(3), x(4), y(0), x(5), y(1),
    y(2), x(6), y(3), x(7), y(4), x(8), y(5), x(9),
];

/// Where the elements of one mip level of one slice lie in a texture's
/// console memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    start: u64,
    bytes: u64,
    element_bytes: u32,
    row_bytes: u32,
    row_count: u32,
    /// How the level's bytes are tiled, or `None` when they are its rows,
    /// one straight after another.
    tiling: Option<Tiling>,
}

/// Why a level's place is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderRefusal {
    /// Not a 2D texture: its `D3D12_RESOURCE_DIMENSION`.
    Dimension(u32),
    /// This many samples a texel.
    Samples(u32),
    /// A `DXGI_FORMAT` whose texel size is not known.
    Format(u32),
    /// A `DXGI_FORMAT` of depth with stencil, which are stored apart.
    Planes(u32),
    /// The texture has no such level.
    Level { level: u32, levels: u32 },
    /// The texture has no such slice.
    Slice { slice: u32, slices: u16 },
    /// A layout field whose element order is not known.
    Layout(u32),
    /// Tiled elements of a size the order has no table for.
    ElementBytes(u32),
    /// Several tiled levels of sides that are not powers of two: a side that
    /// does not halve evenly the console rounds up, D3D12 and [`Tiles`] down.
    OddSides { width: u64, height: u32 },
    /// More levels than such sides have, or sizes past the answer's fields.
    Size {
        width: u64,
        height: u32,
        levels: u32,
    },
}

impl OrderRefusal {
    /// The sizes of `desc`, refused.
    fn size(desc: &Description) -> Self {
        Self::Size {
            width: desc.width,
            height: desc.height,
            levels: desc.mip_count(),
        }
    }
}

impl fmt::Display for OrderRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Dimension(dimension) => {
                write!(f, "a resource of dimension {dimension}, not a 2D texture")
            }
            Self::Samples(samples) => write!(f, "a texture of {samples} samples a texel, not 1"),
            Self::Format(format) => write!(f, "format {format}'s texel size is not known"),
            Self::Planes(format) => {
                write!(f, "format {format} keeps its depth and stencil apart")
            }
            Self::Level { level, levels } => {
                write!(f, "level {level} of a texture of {levels} levels")
            }
            Self::Slice { slice, slices } => {
                write!(f, "slice {slice} of a texture of {slices} slices")
            }
            Self::Layout(field) => {
                write!(f, "texture layout {field:#x}'s element order is not known")
            }
            Self::ElementBytes(bytes) => {
                write!(f, "the tiled order of {bytes}-byte elements is not known")
            }
            Self::OddSides { width, height } => write!(
                f,
                "several tiled levels of {width} x {height} texels: the sides must be powers \
                 of two"
            ),
            Self::Size {
                width,
                height,
                levels,
            } => write!(
                f,
                "{levels} levels of {width} x {height} texels: too many levels, or too large"
            ),
        }
    }
}

impl std::error::Error for OrderRefusal {}

impl Order {
    /// Where level `level` of slice `slice` of the texture `desc` describes
    /// lies. Each slice is a whole chain of levels, one straight after
    /// another.
    pub fn of(desc: &Description, level: u32, slice: u32) -> Result<Self, OrderRefusal> {
        if desc.dimension != TEXTURE_2D {
            return Err(OrderRefusal::Dimension(desc.dimension));
        }
        if desc.samples != 1 {
            return Err(OrderRefusal::Samples(desc.samples));
        }
        if desc.plane_count() != 1 {
            return Err(OrderRefusal::Planes(desc.format));
        }
        let texel = format::texel(desc.format).ok_or(OrderRefusal::Format(desc.format))?;
        let (levels, slices) = (desc.mip_count(), desc.depth_or_array);
        if level >= levels {
            return Err(OrderRefusal::Level { level, levels });
        }
        if slice >= slices.into() {
            return Err(OrderRefusal::Slice { slice, slices });
        }
        let subresource = level + slice * levels;
        let all_rows = Rows::new(desc, texel);
        let rows = all_rows.subresource(subresource).expect("one it has");
        let (Ok(row_bytes), Ok(row_count)) =
            (u32::try_from(rows.row_bytes), u32::try_from(rows.rows))
        else {
            return Err(OrderRefusal::size(desc));
        };
        // `Rows` holds a size past a `u64` at its largest value. The host's
        // own software adapter makes a texture of too many levels, no error.
        let full_chain = Description { mips: 0, ..*desc }.mip_count();
        if all_rows.size() == u64::MAX || levels > full_chain {
            return Err(OrderRefusal::size(desc));
        }
        let order = Self {
            start: rows.offset,
            bytes: rows.size(),
            element_bytes: texel.element_bytes(),
            row_bytes,
            row_count,
            tiling: None,
        };
        match Layout::from_field(desc.layout) {
            // The title writes both where the host's texture computer tells
            // it to. The console would pad the second's rows and put its
            // smallest level first.
            Ok(Layout::Unspecified | Layout::Mode(ROWS_MODE)) => Ok(order),
            Ok(Layout::Mode(TILES_64K_MODE)) => order.tiled(desc, texel, [level, slice]),
            _ => Err(OrderRefusal::Layout(desc.layout)),
        }
    }

    /// The place of this level, `desc`'s level `level` of slice `slice`, when
    /// that is in 64 KiB blocks.
    fn tiled(
        self,
        desc: &Description,
        texel: Texel,
        [level, slice]: [u32; 2],
    ) -> Result<Self, OrderRefusal> {
        let block = match self.element_bytes {
            1 => ELEMENTS_OF_1,
            2 => ELEMENTS_OF_2,
            4 => ELEMENTS_OF_4,
            8 => ELEMENTS_OF_8,
            16 => ELEMENTS_OF_16,
            bytes => return Err(OrderRefusal::ElementBytes(bytes)),
        };
        let halves = desc.width.is_power_of_two() && desc.height.is_power_of_two();
        if desc.mip_count() > 1 && !halves {
            return Err(OrderRefusal::OddSides {
                width: desc.width,
                height: desc.height,
            });
        }
        // Every slice takes as many tiles as the first, in the same order.
        let one = Description {
            depth_or_array: 1,
            ..*desc
        };
        let tiles = Tiles::new(&one, texel)
            .filter(|one| one.count.checked_mul(desc.depth_or_array.into()).is_some())
            .ok_or(OrderRefusal::size(desc))?;
        let place = tiles.subresources[level as usize];
        let elements = |texels: u32| texel.elements(texels.into()) as u32;
        let tiling = Equation::new(block.to_vec())
            .and_then(|equation| {
                Tiling::new(
                    equation,
                    self.element_bytes.trailing_zeros(),
                    elements(tiles.shape.width),
                    elements(tiles.shape.height),
                    // A level in the tail has no tiles of its own: it lies
                    // inside one.
                    place.width.max(1),
                )
            })
            .expect("each table orders a whole 64 KiB block");
        let (tile, inside, bytes) = match level.checked_sub(tiles.packed.standard.into()) {
            None => (
                place.start,
                0,
                (u64::from(place.width) * u64::from(place.height)) << TILE_LOG2,
            ),
            Some(slot) => {
                // The sides are powers of two here, so the last element has
                // every coordinate bit in use set: none lies further.
                let (width, height) = (self.row_bytes / self.element_bytes, self.row_count);
                let last = tiling.offset(width - 1, height - 1, 0);
                (
                    tiles.packed.start,
                    TAIL_SLOTS[slot as usize],
                    last + u64::from(self.element_bytes),
                )
            }
        };
        let start = (u64::from(slice * tiles.count + tile) << TILE_LOG2) + inside;
        Ok(Self {
            start,
            bytes,
            tiling: Some(tiling),
            ..self
        })
    }

    /// The first byte to read, from the texture's start.
    pub fn start(&self) -> u64 {
        self.start
    }

    /// The bytes to read from [`Self::start`].
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The bytes of one row of the level's elements.
    pub fn row_bytes(&self) -> u32 {
        self.row_bytes
    }

    /// The level's rows of elements.
    pub fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Copies the level out of `tiled`, its [`Self::bytes`] bytes from
    /// [`Self::start`], into `rows`: row `n` at `n * row_pitch`. The bytes
    /// between rows are left as they are; `rows` ends with the last row's
    /// bytes or later.
    pub fn to_rows(
        &self,
        tiled: &[u8],
        rows: &mut [u8],
        row_pitch: usize,
    ) -> Result<(), TilingError> {
        let width = self.row_bytes / self.element_bytes;
        if let Some(tiling) = &self.tiling {
            return tiling.to_rows(tiled, 0, width, self.row_count, rows, row_pitch);
        }
        let row_bytes = self.row_bytes as usize;
        let rows = row_slices(rows, row_pitch, self.row_bytes.into(), self.row_count)?;
        for (y, row) in rows {
            let start = y as usize * row_bytes;
            let end = start + row_bytes;
            let from = tiled.get(start..end).ok_or(TilingError::PastEnd {
                x: width - 1,
                y,
                end: end as u64,
                len: tiled.len(),
            })?;
            row.copy_from_slice(from);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TILE: usize = 1 << TILE_LOG2;

    /// An element size: a format that has it, its block's elements across
    /// and down, and the library's offset bits, lowest first, x counted in
    /// bytes.
    struct Elements {
        format: u32,
        block: (usize, usize),
        bits: &'static str,
    }
    const R8: Elements = Elements {
        format: 61,
        block: (256, 256),
        bits: "x0 x1 x2 y1 y0 y2 x3 y3 y4 x4 y5 x5 y6 x6 y7 x7",
    };
    const RG8: Elements = Elements {
        format: 49,
        block: (256, 128),
        bits: "x0 x1 x2 x3 y0 y1 y2 x4 y3 x5 y4 x6 y5 x7 y6 x8",
    };
    const RGBA8: Elements = Elements {
        format: 28,
        block: (128, 128),
        bits: "x0 x1 x2 x3 y0 y1 x4 y2 y3 x5 y4 x6 y5 x7 y6 x8",
    };
    const BC1: Elements = Elements {
        format: 71,
        block: (128, 64),
        bits: "x0 x1 x2 x3 y0 x4 x5 y1 y2 x6 y3 x7 y4 x8 y5 x9",
    };
    const BC7: Elements = Elements {
        format: 98,
        block: (64, 64),
        bits: "x0 x1 x2 x3 x4 y0 x5 y1 y2 x6 y3 x7 y4 x8 y5 x9",
    };

    impl Elements {
        fn texel(&self) -> Texel {
            format::texel(self.format).unwrap()
        }

        fn bytes(&self) -> usize {
            self.texel().element_bytes() as usize
        }

        /// The texels of `elements` elements.
        fn texels(&self, elements: usize) -> usize {
            elements * if self.texel().block { 4 } else { 1 }
        }

        /// The offset in its block of element (`x`, `y`), from the text.
        fn offset(&self, x: usize, y: usize) -> usize {
            self.bits
                .split(' ')
                .enumerate()
                .fold(0, |offset, (i, bit)| {
                    let (axis, n) = bit.split_at(1);
                    let side = if axis == "x" { x * self.bytes() } else { y };
                    offset | (side >> n.parse::<u32>().unwrap() & 1) << i
                })
        }

        /// A 64 KiB tiled texture of these elements.
        fn desc(&self, width: usize, height: usize, mips: u16) -> Description {
            Description {
                dimension: TEXTURE_2D,
                alignment: 0,
                width: width as u64,
                height: height as u32,
                depth_or_array: 1,
                mips,
                format: self.format,
                samples: 1,
                layout: 0x10a,
            }
        }
    }

    /// An element's bytes, mixed from its place so that a wrong place shows.
    fn element(level: usize, x: usize, y: usize) -> [u8; 16] {
        let place = (level << 48 | y << 24 | x) as u128 + 1;
        place
            .wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835)
            .to_be_bytes()
    }

    /// The offsets, from the level's first byte, of its tiled elements.
    fn offsets(order: &Order) -> Vec<u64> {
        let tiling = order.tiling.as_ref().unwrap();
        let width = order.row_bytes / order.element_bytes;
        (0..order.row_count)
            .flat_map(|y| (0..width).map(move |x| tiling.offset(x, y, 0)))
            .collect()
    }

    /// Tiles every level of a texture of `tiles` tiles from the library's
    /// text, its levels at `places` (first byte, blocks to a row), and
    /// reads each back through its [`Order`].
    fn round_trip(
        elements: &Elements,
        (width, height): (usize, usize),
        tiles: usize,
        places: &[(usize, usize)],
    ) {
        let desc = elements.desc(width, height, places.len() as u16);
        let (size, texel) = (elements.bytes(), elements.texel());
        let (block_width, block_height) = elements.block;
        let side =
            |texels: usize, level: usize| texel.elements((texels >> level).max(1) as u64) as usize;
        let mut memory = vec![None; tiles * TILE];
        for (level, &(start, pitch)) in places.iter().enumerate() {
            for y in 0..side(height, level) {
                for x in 0..side(width, level) {
                    let block = y / block_height * pitch + x / block_width;
                    let at =
                        start + block * TILE + elements.offset(x % block_width, y % block_height);
                    for (to, value) in memory[at..].iter_mut().zip(&element(level, x, y)[..size]) {
                        let old = to.replace(*value);
                        assert_eq!(old, None, "level {level} ({x}, {y}) lies on another");
                    }
                }
            }
        }
        let memory: Vec<u8> = memory.into_iter().map(|b| b.unwrap_or(0xee)).collect();

        for (level, &(start, _)) in places.iter().enumerate() {
            let order = Order::of(&desc, level as u32, 0).unwrap();
            let (across, down) = (side(width, level), side(height, level));
            let row_bytes = across * size;
            assert_eq!(
                (order.start(), order.row_bytes(), order.row_count()),
                (start as u64, row_bytes as u32, down as u32),
                "level {level}"
            );
            // Rows further apart than they are long.
            let pitch = row_bytes + 24;
            let mut rows = vec![0x77; down * pitch];
            let bytes = &memory[start..start + order.bytes() as usize];
            order.to_rows(bytes, &mut rows, pitch).unwrap();
            for (y, row) in rows.chunks(pitch).enumerate() {
                let expected: Vec<u8> = (0..across)
                    .flat_map(|x| element(level, x, y).into_iter().take(size))
                    .collect();
                assert_eq!(row[..row_bytes], expected, "level {level} row {y}");
                assert_eq!(row[row_bytes..], [0x77; 24]);
            }
        }
    }

    #[test]
    fn an_element_s_offset_is_the_library_s() {
        // (1, 0), (0, 1), (0, 2) and (5, 3), worked out by hand.
        for (elements, expected) in [
            (R8, [0x1, 0x10, 0x8, 0x1d]),
            (RG8, [0x2, 0x10, 0x20, 0x3a]),
            // The chip's earlier variant has the last at 0xb4.
            (RGBA8, [0x4, 0x10, 0x20, 0x74]),
            (BC1, [0x8, 0x10, 0x80, 0xd8]),
            (BC7, [0x10, 0x20, 0x80, 0x2b0]),
        ] {
            let order = Order::of(&elements.desc(64, 64, 1), 0, 0).unwrap();
            let tiling = order.tiling.unwrap();
            assert_eq!(
                [(1, 0), (0, 1), (0, 2), (5, 3)].map(|(x, y)| tiling.offset(x, y, 0)),
                expected,
                "format {}",
                elements.format
            );
        }
    }

    #[test]
    fn a_block_s_elements_fill_it_each_in_a_place_of_its_own() {
        for elements in [R8, RG8, RGBA8, BC1, BC7] {
            let (across, down) = elements.block;
            let one_block = elements.desc(elements.texels(across), elements.texels(down), 1);
            let order = Order::of(&one_block, 0, 0).unwrap();
            assert_eq!((order.start(), order.bytes()), (0, TILE as u64));
            let mut offsets = offsets(&order);
            offsets.sort_unstable();
            assert!(
                offsets
                    .into_iter()
                    .eq((0..TILE as u64).step_by(elements.bytes())),
                "format {}",
                elements.format
            );
        }
    }

    #[test]
    fn every_level_of_a_chain_comes_out_as_its_rows() {
        // BC7: 128, 64, 32 ... blocks a side, in tiles of 64 x 64. The tail
        // (at most 32 x 64) is tile 0, then level 1, then level 0's 2 x 2.
        round_trip(
            &BC7,
            (512, 512),
            6,
            &[
                (2 * TILE, 2),
                (TILE, 1),
                (0x8000, 1),
                (0x4000, 1),
                (0x2000, 1),
                (0x1000, 1),
                (0x800, 1),
                (0x600, 1),
                (0x500, 1),
                (0x400, 1),
            ],
        );
        // BC1: tiles of 128 x 64 blocks, so the tail starts at level 1.
        round_trip(
            &BC1,
            (512, 512),
            3,
            &[
                (TILE, 1),
                (0x8000, 1),
                (0x4000, 1),
                (0x2000, 1),
                (0x1000, 1),
                (0x800, 1),
                (0x600, 1),
                (0x500, 1),
                (0x400, 1),
                (0x300, 1),
            ],
        );
    }

    #[test]
    fn wide_and_tall_textures_and_small_elements_come_out_as_rows() {
        // BC7, 256 x 1 blocks: 4, 2 and 1 tiles, then the tail from 32 x 1.
        round_trip(
            &BC7,
            (1024, 4),
            8,
            &[(4 * TILE, 4), (2 * TILE, 2), (TILE, 1), (0x8000, 1)],
        );
        // 2-byte texels, 4 x 1024 in tiles of 256 x 128: 8, 4 and 2 tiles
        // down, then the tail from 1 x 128.
        round_trip(
            &RG8,
            (4, 1024),
            15,
            &[(7 * TILE, 1), (3 * TILE, 1), (TILE, 1), (0x8000, 1)],
        );
        // One level, sides not powers of two: 4 x 2 tiles of 1-byte texels,
        // 3 x 3 of 8-byte blocks.
        round_trip(&R8, (1000, 300), 8, &[(0, 4)]);
        round_trip(&BC1, (1030, 515), 9, &[(0, 3)]);
        // 4-byte texels: 2 x 2 tiles of 128 x 128, one, then the tail.
        round_trip(
            &RGBA8,
            (256, 256),
            6,
            &[(2 * TILE, 2), (TILE, 1), (0x8000, 1), (0x4000, 1)],
        );
        // 1-byte texels with a tail from 128 x 128.
        round_trip(&R8, (256, 256), 2, &[(TILE, 1), (0x8000, 1), (0x4000, 1)]);
    }

    #[test]
    fn the_tail_s_first_level_takes_its_first_slot_however_small_it_is() {
        // gfx10addrlib.cpp, Gfx10Lib::ComputeSurfaceInfoMacroTiled: level i
        // of a tail starts at 16 << m, or m * 256 for m up to 6, where m is
        // the most levels a tail holds (GetMaxNumMipsInTail: 12 for 64 KiB)
        // less 1 less (i - firstMipInTail). No size comes into it.
        let library = |slot: u64| match 12 - 1 - slot {
            m @ 0..=6 => m * 256,
            m => 16 << m,
        };
        assert_eq!(std::array::from_fn(|slot| library(slot as u64)), TAIL_SLOTS);
        // A tail from level 0 of 1 x 1 blocks, from 2 x 1 texels, and from
        // level 3 of 32 x 1 blocks after three levels with whole tiles.
        for (elements, width, height, first) in [(BC7, 4, 4, 0), (R8, 2, 1, 0), (BC7, 1024, 4, 3)] {
            let desc = elements.desc(width, height, 0);
            for level in first..desc.mip_count() {
                let order = Order::of(&desc, level, 0).unwrap();
                assert_eq!(order.start(), library((level - first).into()));
            }
        }
    }

    #[test]
    fn the_tail_s_levels_keep_apart_and_inside_their_tile() {
        for elements in [R8, RG8, RGBA8, BC1, BC7] {
            let (across, down) = elements.block;
            // Every size a tail can start with: half a block by a block.
            for (width, height) in (0..=(across / 2).ilog2())
                .flat_map(|w| (0..=down.ilog2()).map(move |h| (1 << w, 1 << h)))
            {
                let desc = elements.desc(elements.texels(width), elements.texels(height), 0);
                if desc.mip_count() == 1 {
                    continue;
                }
                let mut taken = vec![false; TILE / elements.bytes()];
                for level in 0..desc.mip_count() {
                    let order = Order::of(&desc, level, 0).unwrap();
                    let offsets = offsets(&order);
                    let last = offsets.iter().max().unwrap() + elements.bytes() as u64;
                    assert_eq!(order.bytes(), last, "{desc:?} level {level}");
                    for offset in offsets {
                        let at = (order.start() + offset) as usize / elements.bytes();
                        let old = std::mem::replace(&mut taken[at], true);
                        assert!(!old, "{desc:?} level {level} lies on another");
                    }
                }
            }
        }
    }

    #[test]
    fn a_rows_layout_s_levels_are_its_packed_rows() {
        // 10 x 6 BC1, 3 levels: 3 x 2, 2 x 1 and 1 x 1 blocks of 8 bytes.
        let of = |layout| Description {
            layout,
            ..BC1.desc(10, 6, 3)
        };
        let desc = of(0);
        for level in 0..3 {
            let order = Order::of(&of(0x100), level, 0);
            assert_eq!(order, Order::of(&desc, level, 0), "{level}");
            assert!(order.unwrap().tiling.is_none());
        }
        let bytes: Vec<u8> = (0..72).collect();
        for (level, start, row_bytes, row_count) in [(0, 0, 24, 2), (1, 48, 16, 1), (2, 64, 8, 1)] {
            let order = Order::of(&desc, level, 0).unwrap();
            assert_eq!(
                (order.start(), order.bytes()),
                (start, u64::from(row_bytes * row_count))
            );
            assert_eq!(
                (order.row_bytes(), order.row_count()),
                (row_bytes, row_count)
            );
        }
        let order = Order::of(&desc, 0, 0).unwrap();
        let mut rows = [0x77; 60];
        order.to_rows(&bytes, &mut rows, 32).unwrap();
        assert_eq!(rows[..24], bytes[..24]);
        assert_eq!(rows[24..32], [0x77; 8]);
        assert_eq!(rows[32..56], bytes[24..48]);
        assert_eq!(rows[56..], [0x77; 4]);
        // The level's bytes end early, in its last block.
        assert_eq!(
            order.to_rows(&bytes[..47], &mut rows, 32),
            Err(TilingError::PastEnd {
                x: 2,
                y: 1,
                end: 48,
                len: 47
            })
        );
        assert_eq!(
            order.to_rows(&bytes, &mut rows, 23),
            Err(TilingError::RowPitch {
                row_bytes: 24,
                row_pitch: 23
            })
        );
        assert_eq!(
            order.to_rows(&bytes, &mut rows[..55], 32),
            Err(TilingError::RowsLength {
                needed: 56,
                len: 55
            })
        );
    }

    #[test]
    fn each_slice_is_a_whole_chain_after_the_one_before_it() {
        let linear = |layout, desc| Description { layout, ..desc };
        for (desc, slice_bytes) in [
            // 3 x 2, 2 x 1 and 1 x 1 blocks of 8 bytes.
            (linear(0, BC1.desc(10, 6, 3)), 72),
            (linear(0, BC7.desc(4, 4, 1)), 16),
            (linear(0x100, BC1.desc(10, 6, 3)), 72),
            // The tail's tile, level 1's and level 0's four.
            (BC7.desc(512, 512, 0), 6 * TILE),
            // A tail alone, and no tail.
            (BC7.desc(64, 64, 0), TILE),
            (BC7.desc(512, 256, 1), 2 * TILE),
        ] {
            let array = Description {
                depth_or_array: 3,
                ..desc
            };
            for (slice, level) in (0..3).flat_map(|s| (0..desc.mip_count()).map(move |l| (s, l))) {
                let first = Order::of(&desc, level, 0).unwrap();
                let want = Order {
                    start: first.start + u64::from(slice) * slice_bytes as u64,
                    ..first
                };
                let order = Order::of(&array, level, slice);
                assert_eq!(order, Ok(want), "{desc:?} level {level} slice {slice}");
            }
        }
    }

    #[test]
    fn what_has_no_known_order_is_refused_by_name() {
        let good = BC7.desc(64, 64, 2);
        assert!(Order::of(&good, 1, 0).is_ok());
        let refusal = |desc: Description, level| {
            let refusal = Order::of(&desc, level, 0).unwrap_err();
            (refusal, refusal.to_string())
        };
        let check = |desc, level, expected, text: &str| {
            assert_eq!(refusal(desc, level), (expected, text.to_string()));
        };
        for dimension in [0, 1, 2, 4] {
            check(
                Description { dimension, ..good },
                0,
                OrderRefusal::Dimension(dimension),
                &format!("a resource of dimension {dimension}, not a 2D texture"),
            );
        }
        check(
            Description { samples: 4, ..good },
            0,
            OrderRefusal::Samples(4),
            "a texture of 4 samples a texel, not 1",
        );
        check(
            Description {
                format: 0x1000,
                ..good
            },
            0,
            OrderRefusal::Format(0x1000),
            "format 4096's texel size is not known",
        );
        // Each side of the three families is another format.
        for format in [19, 20, 21, 22, 44, 45, 46, 47, 118, 119, 120] {
            check(
                Description { format, ..good },
                0,
                OrderRefusal::Planes(format),
                &format!("format {format} keeps its depth and stencil apart"),
            );
        }
        for format in [18, 23, 43, 48, 117, 121] {
            let order = Order::of(&Description { format, ..good }, 0, 0);
            assert!(!matches!(order, Err(OrderRefusal::Planes(_))), "{format}");
        }
        check(
            good,
            2,
            OrderRefusal::Level {
                level: 2,
                levels: 2,
            },
            "level 2 of a texture of 2 levels",
        );
        // Not the next slice's first level, nor one past the last slice.
        let of_6 = Description {
            depth_or_array: 6,
            ..good
        };
        let past = OrderRefusal::Level {
            level: 2,
            levels: 2,
        };
        assert_eq!(Order::of(&of_6, 2, 0), Err(past));
        let past = Order::of(&of_6, 0, 6).unwrap_err();
        let want = OrderRefusal::Slice {
            slice: 6,
            slices: 6,
        };
        assert_eq!(past, want);
        assert_eq!(past.to_string(), "slice 6 of a texture of 6 slices");
        for layout in [1, 0x102, 0x105, 0x109, 0x10b] {
            check(
                Description { layout, ..good },
                0,
                OrderRefusal::Layout(layout),
                &format!("texture layout {layout:#x}'s element order is not known"),
            );
        }
        // R32G32B32.
        check(
            Description { format: 6, ..good },
            0,
            OrderRefusal::ElementBytes(12),
            "the tiled order of 12-byte elements is not known",
        );
        // One side is enough, and a multiple of a block is not.
        for (width, height) in [(96, 64), (64, 96)] {
            check(
                BC7.desc(width, height, 2),
                0,
                OrderRefusal::OddSides {
                    width: width as u64,
                    height: height as u32,
                },
                &format!(
                    "several tiled levels of {width} x {height} texels: the sides must be \
                     powers of two"
                ),
            );
            assert!(Order::of(&BC7.desc(width, height, 1), 0, 0).is_ok());
        }
        // 64 x 64 has 7 levels, in tiles and in rows.
        for layout in [0x10a, 0] {
            check(
                Description {
                    layout,
                    ..BC7.desc(64, 64, 8)
                },
                0,
                OrderRefusal::Size {
                    width: 64,
                    height: 64,
                    levels: 8,
                },
                "8 levels of 64 x 64 texels: too many levels, or too large",
            );
        }
    }

    #[test]
    fn sizes_past_the_answer_are_refused() {
        // 2^32 one-byte texels are a row past a u32; level 40 of 2^63
        // sixteen-byte ones is not, but its place is past a u64.
        for (elements, width, level) in [(R8, 1 << 32, 0), (BC7, 1 << 63, 40)] {
            for layout in [0, 0x10a] {
                let desc = Description {
                    layout,
                    ..elements.desc(width, 64, 0)
                };
                assert_eq!(Order::of(&desc, level, 0), Err(OrderRefusal::size(&desc)));
            }
        }
        // 2^17 tiles in each slice: 2^15 slices are 2^32 in all.
        for (depth_or_array, taken) in [((1 << 15) - 1, true), (1 << 15, false)] {
            let desc = Description {
                layout: 0x10a,
                depth_or_array,
                ..BC7.desc(1 << 24, 512, 1)
            };
            assert_eq!(Order::of(&desc, 0, 1).is_ok(), taken);
        }
    }
}
