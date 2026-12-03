//! How many bytes a resource needs, from its `D3D12_RESOURCE_DESC`, as the
//! device's `GetResourceAllocationInfo` and committed resources answer it
//! (§5 step 3, run 34).
//!
//! The sizes are the PC's packed footprint: each mip of each slice, its
//! texels at the format's bits (block formats in 4x4 blocks).
// shortcut: the console tiles textures and pads them differently, so a
// console size can be larger; the translator takes sizes from the console's
// layout rules (step 3) and these become a host-side lower bound.

/// The description's fields, at their `D3D12_RESOURCE_DESC` offsets.
pub(crate) const DESC_BYTES: usize = 56;

/// `D3D12_RESOURCE_DIMENSION_BUFFER` and `_TEXTURE3D`.
const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// 64 KiB, the default placement alignment, and the small and MSAA ones.
const DEFAULT_ALIGNMENT: u64 = 0x1_0000;
const SMALL_ALIGNMENT: u64 = 0x1000;
const MSAA_ALIGNMENT: u64 = 0x40_0000;

/// A resource's size in bytes, its alignment, and whether its format is
/// one this table knows (when not, it is sized at 16 bytes a texel, the
/// most any format takes, and the caller counts it).
pub(crate) fn footprint(desc: &[u8; DESC_BYTES]) -> (u64, u64, bool) {
    let u32_at = |o: usize| u32::from_le_bytes(desc[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(desc[o..o + 8].try_into().unwrap());
    let u16_at = |o: usize| u64::from(u16::from_le_bytes([desc[o], desc[o + 1]]));
    let (dimension, asked) = (u32_at(0), u64_at(8));
    let (width, height) = (u64_at(16), u64::from(u32_at(24)).max(1));
    let (depth_or_array, mips) = (u16_at(28).max(1), u16_at(30));
    let samples = u64::from(u32_at(36)).max(1);

    let (bits, block, known) = match format_bits(u32_at(32)) {
        Some((bits, block)) => (bits, block, true),
        None => (128, false, false),
    };
    let size = if dimension == BUFFER {
        width
    } else {
        let full_chain = 64 - width.max(height).max(1).leading_zeros() as u64;
        let mips = if mips == 0 { full_chain } else { mips };
        let (slices, mut depth) = if dimension == TEXTURE_3D {
            (1, depth_or_array)
        } else {
            (depth_or_array, 1)
        };
        let (mut w, mut h, mut total) = (width.max(1), height, 0u64);
        for _ in 0..mips {
            let (bw, bh) = if block {
                (w.div_ceil(4) * 4, h.div_ceil(4) * 4)
            } else {
                (w, h)
            };
            total += (bw * bh * bits).div_ceil(8) * depth;
            (w, h, depth) = ((w / 2).max(1), (h / 2).max(1), (depth / 2).max(1));
        }
        total * slices * samples
    };
    let alignment = match asked {
        SMALL_ALIGNMENT if samples == 1 && size <= DEFAULT_ALIGNMENT => SMALL_ALIGNMENT,
        DEFAULT_ALIGNMENT if samples > 1 && size <= MSAA_ALIGNMENT => DEFAULT_ALIGNMENT,
        _ if samples > 1 => MSAA_ALIGNMENT,
        _ => DEFAULT_ALIGNMENT,
    };
    (size.max(1).next_multiple_of(alignment), alignment, known)
}

/// A `DXGI_FORMAT`'s bits a texel and whether it is a 4x4 block format.
fn format_bits(format: u32) -> Option<(u64, bool)> {
    Some(match format {
        1..=4 => (128, false),
        5..=8 => (96, false),
        9..=22 => (64, false),
        23..=47 | 67..=69 | 87..=93 => (32, false),
        48..=59 | 85 | 86 | 115 => (16, false),
        60..=65 => (8, false),
        // BC1 and BC4: 8 bytes a block; BC2, 3, 5, 6H and 7: 16.
        70..=72 | 79..=81 => (4, true),
        73..=78 | 82..=84 | 94..=99 => (8, true),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    #[test]
    fn an_unknown_format_is_flagged_and_sized_at_16_bytes_a_texel() {
        let (size, _, known) = footprint(&desc(3, 256, 256, 1, 1, 0));
        assert!(!known);
        assert_eq!(size, 256 * 256 * 16);
    }
}
