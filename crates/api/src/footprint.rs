//! How many bytes a resource needs, from its `D3D12_RESOURCE_DESC`, as the
//! device's `GetResourceAllocationInfo` and committed resources answer it
//! (§5 step 3, run 34).
//!
//! A 2D texture in the console's 64 KiB tiles is sized by them. The other
//! sizes are the PC's packed footprint: each mip of each slice, its texels
//! at the format's bits (block formats in 4x4 blocks).
// shortcut: the console's other tiled modes pad textures differently, so a
// console size can be larger; the translator takes sizes from the console's
// layout rules (step 3) and these become a host-side lower bound.

use anaconda_memory::tiles::TILE_BYTES;
use anaconda_texture::format::{texel, Texel};
use anaconda_texture::{Description, Layout, Rows, Tiles, DESCRIPTION_BYTES, TILES_64K_MODE};

/// A `D3D12_RESOURCE_DESC`'s bytes: the description, then its flags.
pub(crate) const DESC_BYTES: usize = 56;

/// 64 KiB, the default placement alignment, and the small and MSAA ones.
const DEFAULT_ALIGNMENT: u64 = 0x1_0000;
const SMALL_ALIGNMENT: u64 = 0x1000;
const MSAA_ALIGNMENT: u64 = 0x40_0000;

/// The size an unknown format is given: 16 bytes a texel, the most any
/// format takes.
const LARGEST_TEXEL: Texel = Texel {
    bits: 128,
    block: false,
};

/// A resource's size in bytes, its alignment, and whether its format is
/// one the format table knows (when not, it is sized at 16 bytes a texel
/// and the caller counts it).
pub(crate) fn footprint(desc: &[u8; DESC_BYTES]) -> (u64, u64, bool) {
    let description: &[u8; DESCRIPTION_BYTES] = desc[..DESCRIPTION_BYTES].try_into().unwrap();
    let d = Description::from_bytes(description);
    let samples = u64::from(d.samples);
    let format = texel(d.format);
    // The title streams such a texture's file into it as tiles, and whole
    // tiles can take more than its rows do: at a row size the last of them
    // would lie past the memory it was told to allocate.
    let tiles = match (Layout::from_field(d.layout), format) {
        (Ok(Layout::Mode(TILES_64K_MODE)), Some(texel)) => Tiles::new(&d, texel),
        _ => None,
    };
    let size = tiles.map_or_else(
        || Rows::new(&d, format.unwrap_or(LARGEST_TEXEL)).size(),
        |tiles| u64::from(tiles.count) * TILE_BYTES,
    );
    let alignment = match d.alignment {
        SMALL_ALIGNMENT if samples == 1 && size <= DEFAULT_ALIGNMENT => SMALL_ALIGNMENT,
        DEFAULT_ALIGNMENT if samples > 1 && size <= MSAA_ALIGNMENT => DEFAULT_ALIGNMENT,
        _ if samples > 1 => MSAA_ALIGNMENT,
        _ => DEFAULT_ALIGNMENT,
    };
    (
        // A size the title made up may not round; the largest never fits.
        size.max(1)
            .checked_next_multiple_of(alignment)
            .unwrap_or(u64::MAX),
        alignment,
        format.is_some(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUFFER: u32 = 1;
    const TEXTURE_3D: u32 = 4;

    fn desc(
        dimension: u32,
        width: u64,
        height: u32,
        depth: u16,
        mips: u16,
        format: u32,
    ) -> [u8; DESC_BYTES] {
        let mut d = [0u8; DESC_BYTES];
        d[0..4].copy_from_slice(&dimension.to_le_bytes());
        d[16..24].copy_from_slice(&width.to_le_bytes());
        d[24..28].copy_from_slice(&height.to_le_bytes());
        d[28..30].copy_from_slice(&depth.to_le_bytes());
        d[30..32].copy_from_slice(&mips.to_le_bytes());
        d[32..36].copy_from_slice(&format.to_le_bytes());
        d[36..40].copy_from_slice(&1u32.to_le_bytes());
        d
    }

    #[test]
    fn a_buffer_is_its_width_rounded_to_64_kib() {
        assert_eq!(
            footprint(&desc(BUFFER, 100, 1, 1, 1, 0)),
            (0x1_0000, 0x1_0000, false)
        );
    }

    #[test]
    fn a_depth_target_is_its_texels_at_the_format_s_bits() {
        // 2580 x 1460, D32_FLOAT (40), one mip.
        let (size, alignment, known) = footprint(&desc(3, 2580, 1460, 1, 1, 40));
        assert!(known);
        assert_eq!(alignment, 0x1_0000);
        assert_eq!(size, (2580u64 * 1460 * 4).next_multiple_of(0x1_0000));
    }

    #[test]
    fn mips_slices_and_blocks_add_up() {
        // 8 x 8 RGBA8 (28), full chain: 64 + 16 + 4 + 1 texels, 2 slices.
        let (size, _, _) = footprint(&desc(3, 8, 8, 2, 0, 28));
        assert_eq!(size, 0x1_0000);
        let mut small = desc(3, 8, 8, 2, 0, 28);
        small[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(footprint(&small), (0x1000, 0x1000, true));
        // A 2 x 2 BC1 (71) texture still takes one 8-byte block.
        let mut bc = desc(3, 2, 2, 1, 1, 71);
        bc[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(footprint(&bc), (0x1000, 0x1000, true));
        // 3D: depth halves with each mip, 4x4x4 then 2x2x2 then 1 R8 texels.
        let mut volume = desc(TEXTURE_3D, 4, 4, 4, 0, 61);
        volume[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        assert_eq!(footprint(&volume), (0x1000, 0x1000, true));
        // A 3D texture's full chain follows its longest side, depth too:
        // 1 x 1 x 300 R8 is 300 + 150 + 75 + ... + 1 = 596 bytes; were
        // the chain one mip long it would be 300.
        let deep = desc(TEXTURE_3D, 1, 1, 300, 0, 61);
        let mut one = deep;
        one[30] = 1;
        assert_eq!(
            Description::from_bytes(deep[..48].try_into().unwrap()).mip_count(),
            9
        );
        assert_eq!(footprint(&deep).0, footprint(&one).0);
    }

    #[test]
    fn a_texture_in_64_kib_tiles_is_sized_by_its_tiles() {
        let sized = |layout: u32, desc: [u8; DESC_BYTES]| {
            let mut d = desc;
            d[44..48].copy_from_slice(&layout.to_le_bytes());
            footprint(&d)
        };
        let (rows, tiled) = (0x100, 0x10a);
        // 1024 x 512 BC7 (98), 256 x 128 blocks: 8 tiles, and as many bytes
        // of rows.
        let one_level = desc(3, 1024, 512, 1, 1, 98);
        for layout in [0, rows, tiled] {
            let known = (8 * 0x1_0000, 0x1_0000, true);
            assert_eq!(sized(layout, one_level), known, "{layout:#x}");
        }
        // Its full chain: 8, 2 and 1 tiles, then the tail's; its rows are
        // 699,088 bytes, 11 times 64 KiB.
        let chain = desc(3, 1024, 512, 1, 0, 98);
        for (layout, blocks) in [(0, 11), (rows, 11), (0x109, 11), (tiled, 12)] {
            assert_eq!(sized(layout, chain).0, blocks * 0x1_0000, "{layout:#x}");
        }
        // Two slices, each of its own tiles.
        let slices = desc(3, 1024, 512, 2, 0, 98);
        assert_eq!(sized(tiled, slices).0, 24 * 0x1_0000);
        // The small alignment stays one a tile may have.
        let mut small = desc(3, 4, 4, 1, 1, 98);
        small[8..16].copy_from_slice(&SMALL_ALIGNMENT.to_le_bytes());
        assert_eq!(sized(rows, small), (0x1000, 0x1000, true));
        assert_eq!(sized(tiled, small), (0x1_0000, 0x1000, true));
        // What the tiles are not known for is sized as rows: a 3D texture,
        // and a format not in the table.
        for other in [
            desc(TEXTURE_3D, 1024, 512, 1, 0, 98),
            desc(3, 1024, 512, 1, 0, 0),
        ] {
            assert_eq!(sized(tiled, other), sized(rows, other));
        }
    }

    #[test]
    fn a_size_past_a_u64_is_the_largest_not_a_panic() {
        let (size, _, _) = footprint(&desc(3, u64::MAX, u32::MAX, 1, 1, 2));
        assert_eq!(size, u64::MAX);
    }

    #[test]
    fn an_unknown_format_is_flagged_and_sized_at_16_bytes_a_texel() {
        let (size, _, known) = footprint(&desc(3, 256, 256, 1, 1, 0));
        assert!(!known);
        assert_eq!(size, 256 * 256 * 16);
    }
}
