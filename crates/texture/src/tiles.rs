//! A texture's 64 KiB tiles, as a tiled-resource query answers them: the
//! tile's shape, which mips get whole tiles, which share the mip tail, and
//! where each starts.
//!
//! The rules are the GPU family's thin 64 KiB block layout (block shape,
//! mip tail size and placement), from the vendor's public address library
//! (MIT). The mip tail sits in the first block and larger mips follow,
//! smallest first, so mip 0's tiles are the last. An array's slices
//! follow one another, each a whole chain with its own tail.
// shortcut: the tile order (tail first) is the GPU's memory order, which
// `Order` finds a level's elements by; that the console's query reports this
// order is a lead, not checked. Check it against a streamed texture's tile
// mappings once a run shows one.

use crate::format::Texel;
use crate::Description;

/// A tile's bytes, as a power of two.
pub(crate) const TILE_LOG2: u32 = 16;
/// `D3D12_PACKED_TILE`: the start of a mip that has no whole tiles.
pub const PACKED_TILE: u32 = u32::MAX;

/// A tile's size in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileShape {
    /// Texels across.
    pub width: u32,
    /// Texels down.
    pub height: u32,
    /// Texels deep.
    pub depth: u32,
}

/// The mips that share the tail (`D3D12_PACKED_MIP_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMips {
    /// Mips with whole tiles of their own.
    pub standard: u8,
    /// Mips in the tail.
    pub packed: u8,
    /// The tail's tiles: 1 when there is a tail, else 0.
    pub tiles: u32,
    /// The tail's first tile.
    pub start: u32,
}

/// One mip's tiles (`D3D12_SUBRESOURCE_TILING`); a mip in the tail has
/// none and starts at [`PACKED_TILE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceTiles {
    /// Tiles across (not texels).
    pub width: u32,
    /// Tiles down.
    pub height: u16,
    /// Tiles deep.
    pub depth: u16,
    /// The mip's first tile, or [`PACKED_TILE`] for a mip in the tail.
    pub start: u32,
}

/// A texture's tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiles {
    /// Every tile of the texture.
    pub count: u32,
    /// The mips in each slice's tail; `start` is slice 0's.
    pub packed: PackedMips,
    /// One tile's size in texels.
    pub shape: TileShape,
    /// One per subresource, in D3D12's order: slice 0's mips, mip 0
    /// first, then slice 1's.
    pub subresources: Vec<SubresourceTiles>,
}

impl Tiles {
    /// The tiles of `desc` in the thin 64 KiB layout, its elements sized by
    /// `texel`. `None` for what the layout is not known for here: anything
    /// but a 2D texture or array of one sample, an element that is not a
    /// power of two bytes, more mips than the full chain, or counts past
    /// the answer's fields.
    pub fn new(desc: &Description, texel: Texel) -> Option<Self> {
        let is_2d = !desc.is_buffer() && !desc.is_3d();
        let element = texel.element_bytes();
        let mip_count = desc.mip_count();
        let full_chain = Description { mips: 0, ..*desc }.mip_count();
        if !is_2d || desc.samples != 1 || !element.is_power_of_two() || mip_count > full_chain {
            return None;
        }
        // The block's elements: as square as it gets, wider when not.
        let elements_log2 = TILE_LOG2 - element.trailing_zeros();
        let (block_width, block_height) = (
            1u64 << elements_log2.div_ceil(2),
            1u64 << (elements_log2 / 2),
        );
        // The tail holds a mip no wider than half a block and no taller
        // than a block, and only a texture with more than one mip has one.
        // (The layout also caps the tail at 12 mips; a 2D
        // chain whose first mip fits has at most 9 left, so it never binds.)
        let (tail_width, tail_height) = (block_width / 2, block_height);
        let mut sizes = Vec::new();
        let mut first_in_tail = mip_count;
        for mip in 0..mip_count {
            let width = texel.elements((desc.width >> mip).max(1));
            let height = texel.elements((u64::from(desc.height) >> mip).max(1));
            if mip_count > 1 && width <= tail_width && height <= tail_height {
                first_in_tail = mip;
                break;
            }
            sizes.push((width.div_ceil(block_width), height.div_ceil(block_height)));
        }
        let tail_tiles = u32::from(first_in_tail < mip_count);
        // The tail first, then the mips with whole tiles, smallest first.
        let mut next = u64::from(tail_tiles);
        let mut starts = vec![0; sizes.len()];
        for (start, &(across, down)) in starts.iter_mut().zip(&sizes).rev() {
            *start = next;
            next = next.checked_add(across.checked_mul(down)?)?;
        }
        let slice_tiles = next;
        let slices = u64::from(desc.depth_or_array);
        let count = u32::try_from(slice_tiles.checked_mul(slices)?).ok()?;
        let in_tail = SubresourceTiles {
            width: 0,
            height: 0,
            depth: 0,
            start: PACKED_TILE,
        };
        let mut subresources = Vec::new();
        for slice in 0..slices {
            for (&(across, down), &start) in sizes.iter().zip(&starts) {
                subresources.push(SubresourceTiles {
                    width: u32::try_from(across).ok()?,
                    height: u16::try_from(down).ok()?,
                    depth: 1,
                    start: u32::try_from(slice * slice_tiles + start).ok()?,
                });
            }
            subresources.extend((sizes.len() as u32..mip_count).map(|_| in_tail));
        }
        let block_texels = |elements: u64| if texel.block { elements * 4 } else { elements };
        Some(Self {
            count,
            packed: PackedMips {
                standard: u8::try_from(first_in_tail).ok()?,
                packed: u8::try_from(mip_count - first_in_tail).ok()?,
                tiles: tail_tiles,
                start: 0,
            },
            shape: TileShape {
                width: u32::try_from(block_texels(block_width)).ok()?,
                height: u32::try_from(block_texels(block_height)).ok()?,
                depth: 1,
            },
            subresources,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::texel;
    use crate::DESCRIPTION_BYTES;

    fn tiles(width: u16, height: u16, mips: u8, format: u8) -> Option<Tiles> {
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        bytes[0] = 3;
        bytes[16..18].copy_from_slice(&width.to_le_bytes());
        bytes[24..26].copy_from_slice(&height.to_le_bytes());
        (bytes[28], bytes[30], bytes[32], bytes[36]) = (1, mips, format, 1);
        Tiles::new(&Description::from_bytes(&bytes), texel(format.into())?)
    }

    fn whole(width: u32, height: u16, start: u32) -> SubresourceTiles {
        SubresourceTiles {
            width,
            height,
            depth: 1,
            start,
        }
    }

    #[test]
    fn a_tile_is_64_kib_of_elements_as_square_as_it_gets() {
        // RGBA8 (28): 128 x 128 texels. BC1 (71), 8-byte blocks: 128 x 64
        // blocks. BC7 (98), 16-byte blocks: 64 x 64 blocks.
        let shape = |format| tiles(1024, 1024, 1, format).unwrap().shape;
        let square = |side| TileShape {
            width: side,
            height: side,
            depth: 1,
        };
        assert_eq!(shape(28), square(128));
        assert_eq!(
            shape(71),
            TileShape {
                width: 512,
                height: 256,
                depth: 1
            }
        );
        assert_eq!(shape(98), square(256));
        // R8 (61): 256 x 256.
        assert_eq!(shape(61), square(256));
    }

    #[test]
    fn small_mips_share_the_tail_in_the_first_tile_and_mip_0_comes_last() {
        // 1024 x 1024 BC7, full chain (11 mips): 256, 128, 64, 32 ... 1
        // blocks a side. Blocks are 64 x 64, the tail at most 32 x 64, so
        // mips 0 to 2 have 16, 4 and 1 tiles and mips 3 to 10 are packed.
        let t = tiles(1024, 1024, 0, 98).unwrap();
        assert_eq!(
            t.packed,
            PackedMips {
                standard: 3,
                packed: 8,
                tiles: 1,
                start: 0
            }
        );
        assert_eq!(
            t.subresources[..3],
            [whole(4, 4, 6), whole(2, 2, 2), whole(1, 1, 1)]
        );
        assert!(t.subresources[3..]
            .iter()
            .all(|m| m.start == PACKED_TILE && m.width == 0));
        assert_eq!((t.subresources.len(), t.count), (11, 1 + 1 + 4 + 16));
    }

    #[test]
    fn one_mip_has_no_tail() {
        // 128 x 128 RGBA8, one mip: exactly one block, too wide for a tail.
        let t = tiles(128, 128, 1, 28).unwrap();
        assert_eq!(
            t.packed,
            PackedMips {
                standard: 1,
                packed: 0,
                tiles: 0,
                start: 0
            }
        );
        assert_eq!((t.subresources, t.count), (vec![whole(1, 1, 0)], 1));
        // 64 x 128 would fit a tail, but a lone mip gets a tile of its own.
        let t = tiles(64, 128, 1, 28).unwrap();
        assert_eq!(
            t.packed,
            PackedMips {
                standard: 1,
                packed: 0,
                tiles: 0,
                start: 0
            }
        );
        assert_eq!((t.subresources, t.count), (vec![whole(1, 1, 0)], 1));
        assert_eq!(
            tiles(128, 128, 1, 98).unwrap().subresources,
            [whole(1, 1, 0)]
        );
        // 300 x 200 BC1 (75 x 50 blocks): 1 x 1 tiles, rounded up.
        assert_eq!(
            tiles(300, 200, 1, 71).unwrap().subresources,
            [whole(1, 1, 0)]
        );
    }

    #[test]
    fn the_tail_starts_at_the_first_mip_that_fits_both_ways() {
        // 4096 x 2 RGBA8 (blocks 128 x 128, tail 64 x 128), 13 mips: mip 6
        // (64 x 1) is the first narrow enough.
        assert_eq!(tiles(4096, 2, 0, 28).unwrap().packed.standard, 6);
        // 32 x 4096: narrow from the start, short enough at mip 5 (1 x 128).
        assert_eq!(tiles(32, 4096, 0, 28).unwrap().packed.standard, 5);
    }

    #[test]
    fn an_array_s_slices_follow_one_another_each_with_its_tail() {
        // 256 x 256 BC7 (98), 3 slices, 4 mips: 64, 32, 16, 8 blocks a side.
        // Mip 0 has 1 tile; mips 1 to 3 fit the tail (32 x 64 blocks). A
        // slice is 2 tiles: its tail, then mip 0.
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        (
            bytes[0], bytes[17], bytes[25], bytes[28], bytes[30], bytes[32],
        ) = (3, 1, 1, 3, 4, 98);
        let t = Tiles::new(&Description::from_bytes(&bytes), texel(98).unwrap()).unwrap();
        assert_eq!(t.count, 6);
        assert_eq!(
            t.packed,
            PackedMips {
                standard: 1,
                packed: 3,
                tiles: 1,
                start: 0
            }
        );
        assert_eq!(t.subresources.len(), 12);
        let starts: Vec<u32> = t.subresources.iter().map(|s| s.start).collect();
        let p = PACKED_TILE;
        assert_eq!(starts, [1, p, p, p, 3, p, p, p, 5, p, p, p]);
        assert_eq!(t.subresources[8], whole(1, 1, 5));
        // Slices whose tiles pass a u32 are refused, before any is listed:
        // 65536 x 65536 BC7, one mip, is 256 x 256 tiles a slice, and 65535
        // such slices fit; 131072 texels across makes 2^17 a slice, too many.
        bytes[16..24].copy_from_slice(&(1u64 << 16).to_le_bytes());
        bytes[24..28].copy_from_slice(&(1u32 << 16).to_le_bytes());
        bytes[28..30].copy_from_slice(&u16::MAX.to_le_bytes());
        bytes[30] = 1;
        let t = Tiles::new(&Description::from_bytes(&bytes), texel(98).unwrap()).unwrap();
        assert_eq!(t.count, 0xffff_0000);
        bytes[16..24].copy_from_slice(&(1u64 << 17).to_le_bytes());
        assert_eq!(
            Tiles::new(&Description::from_bytes(&bytes), texel(98).unwrap()),
            None
        );
    }

    #[test]
    fn what_the_layout_is_not_known_for_is_refused() {
        let mut bytes = [0u8; DESCRIPTION_BYTES];
        (
            bytes[0], bytes[16], bytes[24], bytes[28], bytes[30], bytes[36],
        ) = (3, 64, 64, 2, 1, 1);
        let rgba = texel(28).unwrap();
        // A 3D texture, a buffer, 4 samples.
        for (at, value) in [(0, 4), (0, 1), (36, 4)] {
            let mut other = bytes;
            (other[28], other[at]) = (1, value);
            assert_eq!(Tiles::new(&Description::from_bytes(&other), rgba), None);
        }
        // Counts past the answer's fields: BC7 tiles are 256 texels down,
        // so 0xff_ff00 texels is 0xffff tiles, fine; 0x100_0000 is 0x1_0000,
        // past a u16. A
        // texture whose tiles pass a u64 is refused too.
        let mut tall = bytes;
        (tall[28], tall[32]) = (1, 98);
        tall[24..28].copy_from_slice(&0xff_ff00u32.to_le_bytes());
        let bc7 = texel(98).unwrap();
        assert!(Tiles::new(&Description::from_bytes(&tall), bc7).is_some());
        tall[24..28].copy_from_slice(&0x100_0000u32.to_le_bytes());
        assert_eq!(Tiles::new(&Description::from_bytes(&tall), bc7), None);
        tall[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        tall[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            Tiles::new(&Description::from_bytes(&tall), texel(61).unwrap()),
            None
        );
        // More mips than the full chain (64 x 64 has 7).
        bytes[28] = 1;
        bytes[30] = 8;
        assert_eq!(Tiles::new(&Description::from_bytes(&bytes), rgba), None);
        bytes[30] = 7;
        // 12-byte texels (R32G32B32, 6) are not a power of two.
        bytes[28] = 1;
        assert_eq!(
            Tiles::new(&Description::from_bytes(&bytes), texel(6).unwrap()),
            None
        );
        assert!(Tiles::new(&Description::from_bytes(&bytes), rgba).is_some());
    }
}
