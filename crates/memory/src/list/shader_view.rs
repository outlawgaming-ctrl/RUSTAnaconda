//! Shader resource views the title makes over a resource (console device
//! method 18, the PC's `CreateShaderResourceView`; docs/shader-draw-form.md
//! §9.2), as pure logic: the checks on the description the title passes
//! against the resource's own, and the image descriptor (T#) the host
//! writes into the title's descriptor.
//!
//! Unlike a buffer view or a target view, the descriptor holds no host
//! record: the title copies it into its root tables itself, and a pixel
//! shader then loads its eight dwords as a T#. So the host writes a real
//! gfx10.3 T# ([`Texture::words`]), which a resolver decodes with
//! [`Texture::of`] and matches to the host's texture by its base address.
//!
//! Run 132 logged 256 calls from one call site. Only the form it showed
//! for a host-made render target is taken: a 2D texture view of the whole
//! one-level resource, identity component mapping, in a format of
//! [`FORMATS`]. Every other form is refused.

use super::target::RESOURCE_TEXTURE2D;
use super::u32_at;
use super::view::{DEFAULT_COMPONENT_MAPPING, DESCRIPTOR_BYTES, RESOURCE_DESC_BYTES};
use anaconda_texture::{Description, DESCRIPTION_BYTES};
use anaconda_wave::image::{Texture, FORMAT_8_8_8_8_UNORM, IMG_2D, SEL_X};

/// The bytes of the view description the title passes: a
/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, its union at 0x10 (8-aligned for
/// the buffer form's u64) and six dwords long.
pub const VIEW_DESC_BYTES: usize = 0x28;

/// `D3D12_SRV_DIMENSION_TEXTURE2D`.
pub const SRV_TEXTURE2D: u32 = 4;

/// The one mip level a taken view and its resource have. A `MipLevels`
/// of -1 (all levels from the most detailed one) is refused: no logged
/// call passes it.
const ONE_LEVEL: u32 = 1;

/// `ADDR_SW_LINEAR`, the T#'s `SW_MODE`. The host never lays a texture's
/// texels out in title memory: they live in its own D3D12 texture, whose
/// layout is opaque, and a resolver finds that by the T#'s base address.
/// So the T# claims no console tiling; linear is the mode that claims
/// none.
pub const SW_LINEAR: u32 = 0;

/// `DXGI_FORMAT_R8G8B8A8_TYPELESS`.
const R8G8B8A8_TYPELESS: u32 = 0x1b;
/// `DXGI_FORMAT_R8G8B8A8_UNORM`.
pub const R8G8B8A8_UNORM: u32 = 0x1c;

/// The view formats served, as `(view, resource, IMG_FORMAT)`: the view's
/// DXGI format, a resource format it may view (its own, or its typeless
/// family's), and the T#'s `GFX10_FORMAT_*` (Mesa's `gfx10-rsrc.json`).
// shortcut: run 132's sampled render target's format only; add a format
// with its Mesa value when a run shows a view of it is sampled.
const FORMATS: [(u32, u32, u32); 2] = [
    (R8G8B8A8_UNORM, R8G8B8A8_UNORM, FORMAT_8_8_8_8_UNORM),
    (R8G8B8A8_UNORM, R8G8B8A8_TYPELESS, FORMAT_8_8_8_8_UNORM),
];

/// Field offsets in the view description.
mod in_srv {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const COMPONENT_MAPPING: usize = 0x08;
    pub const MOST_DETAILED_MIP: usize = 0x10;
    pub const MIP_LEVELS: usize = 0x14;
    pub const PLANE: usize = 0x18;
    /// `ResourceMinLODClamp`, an f32.
    pub const MIN_LOD_CLAMP: usize = 0x1c;
    /// The union's two dwords a 2D texture view does not use, zero at the
    /// site.
    pub const UNUSED: usize = 0x20;
}

/// A shader resource view over a resource the host made, in the taken
/// form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureView {
    /// The resource object, by its address.
    pub resource: u64,
    /// The view's DXGI format.
    pub format: u32,
    /// The T# the host writes.
    pub texture: Texture,
}

impl TextureView {
    /// The view `view` (the description, [`VIEW_DESC_BYTES`] long) makes
    /// over `resource`, whose description is `resource_desc` and whose
    /// memory starts at `address`, or `None` when the form is not taken,
    /// does not fit the resource, or the T# cannot hold it.
    pub fn checked(
        resource: u64,
        address: u64,
        view: &[u8],
        resource_desc: &[u8],
    ) -> Option<TextureView> {
        if view.len() != VIEW_DESC_BYTES || resource_desc.len() != RESOURCE_DESC_BYTES {
            return None;
        }
        let taken = u32_at(view, in_srv::DIMENSION) == SRV_TEXTURE2D
            && u32_at(view, in_srv::COMPONENT_MAPPING) == DEFAULT_COMPONENT_MAPPING
            && u32_at(view, in_srv::MOST_DETAILED_MIP) == 0
            && u32_at(view, in_srv::MIP_LEVELS) == ONE_LEVEL
            && u32_at(view, in_srv::PLANE) == 0
            // 0.0 exactly: -0.0 is not a logged value.
            && u32_at(view, in_srv::MIN_LOD_CLAMP) == 0
            && view[in_srv::UNUSED..VIEW_DESC_BYTES].iter().all(|&b| b == 0);
        if !taken || resource == 0 || address == 0 {
            return None;
        }
        let format = u32_at(view, in_srv::FORMAT);
        let d = Description::from_bytes(resource_desc[..DESCRIPTION_BYTES].try_into().ok()?);
        let (_, _, img_format) = *FORMATS
            .iter()
            .find(|&&(v, r, _)| v == format && r == d.format)?;
        image(address, img_format, &d).map(|texture| TextureView {
            resource,
            format,
            texture,
        })
    }

    /// The T# as the descriptor's bytes.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        for (to, word) in bytes.chunks_exact_mut(4).zip(self.texture.words()) {
            to.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// The view as logged after `handle`: `handle -> resource, format, T#
    /// base and size`.
    pub fn line(&self, handle: u64) -> String {
        let t = &self.texture;
        format!(
            "{handle:#x} -> {:#x}, format {:#x}, image at {:#x}, {}x{}",
            self.resource, self.format, t.base, t.width, t.height
        )
    }
}

/// The T# the host writes for a view in `img_format` of the resource
/// described by `d` at `address`, or `None` when the resource is not one
/// the taken form views or the T# cannot hold it.
fn image(address: u64, img_format: u32, d: &Description) -> Option<Texture> {
    let fits = d.dimension == RESOURCE_TEXTURE2D
        && d.samples == 1
        && d.depth_or_array == 1
        && d.mip_count() == ONE_LEVEL;
    if !fits {
        return None;
    }
    let texture = Texture {
        base: address,
        format: img_format,
        width: u32::try_from(d.width).ok()?,
        height: d.height,
        dst_sel: [0, 1, 2, 3].map(|c| SEL_X + c),
        base_level: 0,
        last_level: 0,
        sw_mode: SW_LINEAR,
        kind: IMG_2D,
    };
    // A base not 256-aligned or past 48 bits, or a size past the T#'s
    // 14-bit fields, would be cut: the words would name another image.
    (Texture::of(texture.words()) == texture).then_some(texture)
}

/// Why a T# a draw's sample loads is not a view of the target found at
/// its base address ([`sampled`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMismatch {
    /// No served view format reads the resource's format as the T#'s.
    Format,
    /// The words are not the T# the host writes for a view of it: another
    /// size, swizzle, level range, tiling or type.
    Texture,
}

impl std::fmt::Display for SampleMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SampleMismatch::Format => "no served view format matches the T# and the resource",
            SampleMismatch::Texture => "the T# is not the one the host writes for the resource",
        })
    }
}

/// The base address the T# `words` names: the title address of the
/// resource a host-written one views, by which a resolver finds the target
/// ([`super::target::Target::address`]) to check it against ([`sampled`]).
pub fn image_base(words: [u32; 8]) -> u64 {
    Texture::of(words).base
}

/// The DXGI view format a host shader resource view of the resource
/// described by `d`, over title memory at `address`, takes for the T#
/// `words` a sample loads, or why the words are not a T# the host wrote
/// for it. Checked at each draw: the title may have copied a stale or
/// foreign descriptor into its table.
pub fn sampled(words: [u32; 8], address: u64, d: &Description) -> Result<u32, SampleMismatch> {
    let t = Texture::of(words);
    let (format, _, _) = *FORMATS
        .iter()
        .find(|&&(_, r, img)| r == d.format && img == t.format)
        .ok_or(SampleMismatch::Format)?;
    match image(address, t.format, d) {
        Some(want) if want.words() == words => Ok(format),
        _ => Err(SampleMismatch::Texture),
    }
}

/// Descriptions as the call site builds them, for this crate's tests and
/// the api's.
#[doc(hidden)]
pub mod fixture {
    use super::super::view::fixture::put;
    use super::{in_srv, SRV_TEXTURE2D, VIEW_DESC_BYTES};
    use crate::list::view::DEFAULT_COMPONENT_MAPPING;

    pub use super::in_srv::{
        COMPONENT_MAPPING, DIMENSION, MIN_LOD_CLAMP, MIP_LEVELS, MOST_DETAILED_MIP, PLANE, UNUSED,
    };

    /// A 2D texture view description in `format` as method 18's site
    /// builds it: mip 0, one level, plane 0, the rest zero.
    pub fn texture_view_desc(format: u32) -> Vec<u8> {
        let mut b = vec![0; VIEW_DESC_BYTES];
        for (at, value) in [
            (in_srv::FORMAT, format),
            (in_srv::DIMENSION, SRV_TEXTURE2D),
            (in_srv::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING),
            (in_srv::MIP_LEVELS, 1),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::super::target::fixture::{texture_desc, with, SIDE};
    use super::fixture::*;
    use super::*;

    const RESOURCE: u64 = 0x7000_2000;
    const ADDRESS: u64 = 0xd_5f06_0000;

    fn checked(view: &[u8], desc: &[u8]) -> Option<TextureView> {
        TextureView::checked(RESOURCE, ADDRESS, view, desc)
    }

    fn plain() -> (Vec<u8>, Vec<u8>) {
        (
            texture_view_desc(R8G8B8A8_UNORM),
            texture_desc(R8G8B8A8_UNORM, 1, 1),
        )
    }

    #[test]
    fn the_taken_form_writes_a_t_sharp_the_wave_reads_back() {
        let (view, desc) = plain();
        let made = checked(&view, &desc).expect("the taken form");
        assert_eq!((made.resource, made.format), (RESOURCE, R8G8B8A8_UNORM));
        let bytes = made.descriptor();
        let words: [u32; 8] = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        // Base 0xd5f060000 >> 8; format 56 at word 1 bits 28:20, width less
        // one 63 split as 3 at bits 31:30 and 15 in word 2; height less one
        // 63 at word 2 bits 27:14 with RESOURCE_LEVEL; DST_SEL xyzw, type
        // 2D (9), linear.
        assert_eq!(
            words,
            [
                0x0d5f_0600,
                56 << 20 | 3 << 30,
                15 | 63 << 14 | 1 << 31,
                4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28,
                0,
                0,
                0,
                0
            ]
        );
        let t = Texture::of(words);
        assert_eq!(t, made.texture);
        assert_eq!((t.base, t.width, t.height), (ADDRESS, SIDE, SIDE));
        assert_eq!(t.check(), Ok(()), "the wave runs a sample through it");
        // A typed view of the format's typeless family.
        let typeless = texture_desc(R8G8B8A8_TYPELESS, 1, 1);
        assert_eq!(checked(&view, &typeless).map(|v| v.texture), Some(t));
    }

    #[test]
    fn each_refused_form_is_refused() {
        let (view, desc) = plain();
        assert!(checked(&view, &desc).is_some());
        let refused_views = [
            with(view.clone(), DIMENSION, 1),
            with(view.clone(), DIMENSION, 5),
            with(view.clone(), COMPONENT_MAPPING, 0x1689),
            with(view.clone(), MOST_DETAILED_MIP, 1),
            with(view.clone(), MIP_LEVELS, 0),
            with(view.clone(), MIP_LEVELS, 2),
            with(view.clone(), MIP_LEVELS, u32::MAX),
            with(view.clone(), PLANE, 1),
            with(view.clone(), MIN_LOD_CLAMP, 0x8000_0000),
            with(view.clone(), MIN_LOD_CLAMP, 1.0f32.to_bits()),
            with(view.clone(), UNUSED, 1),
            with(view.clone(), UNUSED + 4, 1),
            // View formats not in the table's view column (TYPELESS is a
            // resource format only).
            texture_view_desc(0x1a),
            texture_view_desc(R8G8B8A8_TYPELESS),
            view[..VIEW_DESC_BYTES - 1].to_vec(),
        ];
        for (n, v) in refused_views.iter().enumerate() {
            assert_eq!(checked(v, &desc), None, "view {n}");
        }
        use super::super::view::in_resource;
        let refused_resources = [
            texture_desc(R8G8B8A8_UNORM, 2, 1),
            texture_desc(R8G8B8A8_UNORM, 1, 2),
            // A count of 0 is the full chain: 7 levels at 64 texels.
            texture_desc(R8G8B8A8_UNORM, 1, 0),
            // A resource format the view's does not match.
            texture_desc(0x1a, 1, 1),
            with(desc.clone(), in_resource::DIMENSION, 4),
            with(desc.clone(), in_resource::SAMPLE_COUNT, 4),
            // Wider than the T#'s 14 bits hold.
            with(desc.clone(), in_resource::WIDTH, 1 << 14 | 1),
            with(desc.clone(), in_resource::HEIGHT_DEPTH_MIPS, 1 << 14 | 1),
            desc[..RESOURCE_DESC_BYTES - 1].to_vec(),
        ];
        for (n, d) in refused_resources.iter().enumerate() {
            assert_eq!(checked(&view, d), None, "resource {n}");
        }
        // No resource object, no address, and an address the T# cannot
        // hold: not 256-aligned, or past 48 bits.
        assert_eq!(TextureView::checked(0, ADDRESS, &view, &desc), None);
        for address in [0, ADDRESS + 0x80, 1 << 48] {
            assert_eq!(TextureView::checked(RESOURCE, address, &view, &desc), None);
        }
        // The T#'s limits themselves are served.
        let side = with(desc.clone(), in_resource::WIDTH, 1 << 14);
        let side = with(side, in_resource::HEIGHT_DEPTH_MIPS, 1 << 14);
        let made = TextureView::checked(RESOURCE, (1 << 48) - 0x100, &view, &side);
        assert_eq!(made.map(|v| v.texture.width), Some(1 << 14));
    }

    #[test]
    fn a_sampled_t_sharp_must_be_the_one_the_host_wrote() {
        let (view, desc) = plain();
        let words = checked(&view, &desc).unwrap().texture.words();
        let d = Description::from_bytes(desc[..DESCRIPTION_BYTES].try_into().unwrap());
        assert_eq!(sampled(words, ADDRESS, &d), Ok(R8G8B8A8_UNORM));
        assert_eq!(image_base(words), ADDRESS);
        let typeless = texture_desc(R8G8B8A8_TYPELESS, 1, 1);
        let t = Description::from_bytes(typeless[..DESCRIPTION_BYTES].try_into().unwrap());
        assert_eq!(sampled(words, ADDRESS, &t), Ok(R8G8B8A8_UNORM));
        // A resource of another format.
        let other = texture_desc(0x1a, 1, 1);
        let o = Description::from_bytes(other[..DESCRIPTION_BYTES].try_into().unwrap());
        assert_eq!(sampled(words, ADDRESS, &o), Err(SampleMismatch::Format));
        // Another address, any changed bit, or a resource of two levels.
        assert_eq!(
            sampled(words, ADDRESS + 0x100, &d),
            Err(SampleMismatch::Texture)
        );
        for word in 0..8 {
            for bit in [0, 13, 31] {
                let mut changed = words;
                changed[word] ^= 1 << bit;
                assert!(
                    sampled(changed, ADDRESS, &d).is_err(),
                    "word {word} bit {bit}"
                );
            }
        }
        let levels = texture_desc(R8G8B8A8_UNORM, 1, 2);
        let l = Description::from_bytes(levels[..DESCRIPTION_BYTES].try_into().unwrap());
        assert_eq!(sampled(words, ADDRESS, &l), Err(SampleMismatch::Texture));
    }
}
