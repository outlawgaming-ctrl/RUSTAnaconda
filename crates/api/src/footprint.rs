//! How many bytes a resource needs, from its `D3D12_RESOURCE_DESC`, as the
//! device's `GetResourceAllocationInfo` and committed resources answer it
//! (§5 step 3, run 34).
//!
//! The sizes are the PC's packed footprint: each mip of each slice, its
//! texels at the format's bits (block formats in 4x4 blocks).
// shortcut: the console tiles textures and pads them differently, so a
// console size can be larger; the translator takes sizes from the console's
// layout rules (step 3) and these become a host-side lower bound.

use anaconda_texture::format::{texel, Texel};
use anaconda_texture::{Description, DESCRIPTION_BYTES};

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
    let (height, depth_or_array) = (u64::from(d.height), u64::from(d.depth_or_array));
    let samples = u64::from(d.samples);

    let format = texel(d.format);
    let sized = format.unwrap_or(LARGEST_TEXEL);
    let size = if d.is_buffer() {
        d.width
    } else {
        let (slices, mut depth) = if d.is_3d() {
            (1, depth_or_array)
        } else {
            (depth_or_array, 1)
        };
        let (mut w, mut h, mut total) = (d.width.max(1), height, 0u64);
        for _ in 0..d.mip_count() {
            let elements = sized.elements(w) * sized.elements(h);
            total += elements * u64::from(sized.element_bytes()) * depth;
            (w, h, depth) = ((w / 2).max(1), (h / 2).max(1), (depth / 2).max(1));
        }
        total * slices * samples
    };
    let alignment = match d.alignment {
        SMALL_ALIGNMENT if samples == 1 && size <= DEFAULT_ALIGNMENT => SMALL_ALIGNMENT,
        DEFAULT_ALIGNMENT if samples > 1 && size <= MSAA_ALIGNMENT => DEFAULT_ALIGNMENT,
        _ if samples > 1 => MSAA_ALIGNMENT,
        _ => DEFAULT_ALIGNMENT,
    };
    (
        size.max(1).next_multiple_of(alignment),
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
    fn an_unknown_format_is_flagged_and_sized_at_16_bytes_a_texel() {
        let (size, _, known) = footprint(&desc(3, 256, 256, 1, 1, 0));
        assert!(!known);
        assert_eq!(size, 256 * 256 * 16);
    }
}
