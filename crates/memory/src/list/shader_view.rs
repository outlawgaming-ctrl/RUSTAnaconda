//! Shader resource and unordered-access views of a texture the title makes
//! over a resource (console device methods 18 and 19, the PC's
//! `CreateShaderResourceView` and `CreateUnorderedAccessView`;
//! docs/shader-draw-form.md §9.2), or at an address with no resource object
//! (method 70, which a streamed texture is viewed by; §12.4 step 89), as
//! pure logic: the checks on the description the title passes against the
//! resource's own, and the image descriptor (T#) the host writes into the
//! title's descriptor.
//!
//! Unlike a buffer view or a target view, the descriptor holds no host
//! record: the title copies it into its root tables itself, and a shader
//! then loads its eight dwords as a T#. So the host writes a real
//! gfx10.3 T# ([`Texture::words`]), which a resolver decodes with
//! [`Texture::of`] and matches to the host's texture by its base address.
//!
//! One form is taken, a 2D texture view of a one-sample, one-slice
//! resource: any run of its mip levels, the identity component mapping, in
//! a format of [`FORMATS`] (§12.4 step 83; before it, the whole one-level
//! RGBA8 resource run 132 showed, and no unordered-access view). Every
//! other form is refused.

use super::target::{
    allows, TargetKind, ALLOW_DEPTH_STENCIL, ALLOW_UNORDERED_ACCESS, RESOURCE_TEXTURE2D,
};
use super::view::{
    self, DEFAULT_COMPONENT_MAPPING, DESCRIPTOR_BYTES, RESOURCE_DESC_BYTES, UNORDERED_DESC_BYTES,
};
use super::{u32_at, u64_at};
use anaconda_texture::{Description, DESCRIPTION_BYTES};
use anaconda_wave::image::{
    ImageOp, Texture, CHANNELS, IMG_2D, KNOWN_FORMATS, SEL_0, SEL_1, SEL_X,
};
use std::ops::Range;

/// The bytes of the view description the title passes: a
/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, its union at 0x10 (8-aligned for
/// the buffer form's u64) and six dwords long.
pub const VIEW_DESC_BYTES: usize = 0x28;

/// `D3D12_SRV_DIMENSION_TEXTURE2D`.
pub const SRV_TEXTURE2D: u32 = 4;

/// `D3D12_UAV_DIMENSION_TEXTURE2D`.
pub const UAV_TEXTURE2D: u32 = 4;

/// `ADDR_SW_LINEAR`, the T#'s `SW_MODE`. The host never lays a texture's
/// texels out in title memory: they live in its own D3D12 texture, whose
/// layout is opaque, and a resolver finds that by the T#'s base address.
/// So the T# claims no console tiling; linear is the mode that claims
/// none.
pub const SW_LINEAR: u32 = 0;

/// `DXGI_FORMAT_R8G8B8A8_UNORM`.
pub const R8G8B8A8_UNORM: u32 = 0x1c;
/// `DXGI_FORMAT_X32_TYPELESS_G8X24_UINT`, the stencil of a 32-bit depth
/// texture: the one served format on plane 1.
const X32_TYPELESS_G8X24_UINT: u32 = 0x16;

const SEL_Y: u32 = SEL_X + 1;
const SEL_Z: u32 = SEL_X + 2;
const SEL_W: u32 = SEL_X + 3;

// A format's own channels, then Direct3D's defaults for the ones it lacks
// (0, 0, 1).
const X001: [u32; CHANNELS] = [SEL_X, SEL_0, SEL_0, SEL_1];
const XY01: [u32; CHANNELS] = [SEL_X, SEL_Y, SEL_0, SEL_1];
const XYZ1: [u32; CHANNELS] = [SEL_X, SEL_Y, SEL_Z, SEL_1];
const XYZW: [u32; CHANNELS] = [SEL_X, SEL_Y, SEL_Z, SEL_W];

/// A view format served.
struct Format {
    /// The view's DXGI format. A resource of it may be viewed in it.
    view: u32,
    /// Its family's typeless format, which may be too; itself with none.
    typeless: u32,
    /// The T#'s `GFX10_FORMAT_*` (Mesa's `gfx10-rsrc.json`). No two
    /// formats of one resource format share it, so the T# and the
    /// resource name the view's format ([`sampled`]).
    image: u32,
    /// The T# select (`SQ_SEL_*`) of the view's red, green, blue and alpha.
    channels: [u32; CHANNELS],
}

const fn format(view: u32, typeless: u32, image: u32, channels: [u32; CHANNELS]) -> Format {
    Format {
        view,
        typeless,
        image,
        channels,
    }
}

/// The view formats served: those of the 2D texture views run 334 logged
/// (its log of them was cut off at 251 calls), R16_UNORM, in which a
/// 16-bit depth texture is read, and the block formats of streamed
/// textures.
// shortcut: no BC2 (74, 75) and no BC6H (95, 96); add them once a run's
// refused view names one.
const FORMATS: [Format; 30] = [
    // R32G32B32A32_FLOAT: 32_32_32_32_FLOAT.
    format(2, 1, 77, XYZW),
    // R16G16B16A16_FLOAT: 16_16_16_16_FLOAT.
    format(10, 9, 71, XYZW),
    // R32G32_FLOAT: 32_32_FLOAT.
    format(16, 15, 64, XY01),
    // R32_FLOAT_X8X24_TYPELESS, the depth of R32G8X24: 32_FLOAT.
    format(21, 19, 22, X001),
    // The stencil of R32G8X24, which Direct3D gives in green: 8_UINT.
    format(X32_TYPELESS_G8X24_UINT, 19, 5, [SEL_0, SEL_X, SEL_0, SEL_1]),
    // R11G11B10_FLOAT: 10_11_11_FLOAT.
    format(26, 26, 36, XYZ1),
    // R8G8B8A8_UNORM and _UNORM_SRGB: 8_8_8_8_UNORM and _SRGB.
    format(R8G8B8A8_UNORM, 27, 56, XYZW),
    format(29, 27, 130, XYZW),
    // R16G16_FLOAT and _UNORM: 16_16_FLOAT and _UNORM.
    format(34, 33, 29, XY01),
    format(35, 33, 23, XY01),
    // R32_FLOAT and _UINT: 32_FLOAT and _UINT.
    format(41, 39, 22, X001),
    format(42, 39, 20, X001),
    // R8G8_UNORM: 8_8_UNORM.
    format(49, 48, 14, XY01),
    // R16_FLOAT, _UNORM and _UINT: 16_FLOAT, _UNORM and _UINT.
    format(54, 53, 13, X001),
    format(56, 53, 7, X001),
    format(57, 53, 11, X001),
    // R8_UNORM and _UINT: 8_UNORM and _UINT.
    format(61, 60, 1, X001),
    format(62, 60, 5, X001),
    // A8_UNORM: 8_UNORM, its channel in alpha.
    format(65, 65, 1, [SEL_0, SEL_0, SEL_0, SEL_X]),
    // BC1_UNORM and _UNORM_SRGB, then BC3's.
    format(71, 70, 169, XYZW),
    format(72, 70, 170, XYZW),
    format(77, 76, 173, XYZW),
    format(78, 76, 174, XYZW),
    // BC4_UNORM and _SNORM, then BC5's.
    format(80, 79, 175, X001),
    format(81, 79, 176, X001),
    format(83, 82, 177, XY01),
    format(84, 82, 178, XY01),
    // B8G8R8A8_UNORM: 8_8_8_8_UNORM, blue in the first byte.
    format(87, 90, 56, [SEL_Z, SEL_Y, SEL_X, SEL_W]),
    // BC7_UNORM and _UNORM_SRGB.
    format(98, 97, 181, XYZW),
    format(99, 97, 182, XYZW),
];

impl Format {
    /// Whether a resource in DXGI `format` may be viewed in this one.
    fn views(&self, format: u32) -> bool {
        format == self.view || format == self.typeless
    }
}

/// Field offsets in the shader resource view description. A 2D texture view
/// does not use the union's last two dwords.
mod in_srv {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const COMPONENT_MAPPING: usize = 0x08;
    pub const MOST_DETAILED_MIP: usize = 0x10;
    pub const MIP_LEVELS: usize = 0x14;
    pub const PLANE: usize = 0x18;
    /// `ResourceMinLODClamp`, an f32.
    pub const MIN_LOD_CLAMP: usize = 0x1c;
}

/// Field offsets in method 70's view description past those of [`in_srv`].
/// The dword at 0x0c is padding, as in the buffer form.
mod in_at_address {
    use super::Range;

    /// The union's last two dwords (a buffer's flags and padding). A 2D view
    /// does not use them, and the texture call sites clear the whole
    /// description before they fill it.
    pub const UNUSED: Range<usize> = 0x20..0x28;
    /// Console field: the address of the texture's first byte.
    pub const ADDRESS: usize = 0x28;
    /// Console fields the texture call sites leave zero.
    pub const ZEROS: Range<usize> = 0x30..LAST_DWORD;
    /// Console field: [`super::PLAIN_LAST_DWORD`] or
    /// [`super::OTHER_LAST_DWORD`].
    pub const LAST_DWORD: usize = 0x3c;
}

/// One of the two last dwords the title's texture calls of method 70 pass.
/// What they mean is not known.
const PLAIN_LAST_DWORD: u32 = 3;
/// The other one, which the view's line names ([`TextureView::line`]).
const OTHER_LAST_DWORD: u32 = -4i32 as u32;

/// Field offsets in the unordered-access view description.
mod in_uav {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const MIP: usize = 0x08;
    pub const PLANE: usize = 0x0c;
}

/// A shader resource or unordered-access view of a texture, over a resource
/// the host made or at an address, in the taken form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureView {
    /// The resource object, by its address; 0 for none, a view at an
    /// address ([`TextureView::at_address`]).
    pub resource: u64,
    /// The last dword of a view at an address's description, kept for the
    /// log alone; 0 for a view over a resource.
    pub last_dword: u32,
    /// The view's DXGI format.
    pub format: u32,
    /// The T# the host writes.
    pub texture: Texture,
}

impl TextureView {
    /// The shader resource view `view` (the description,
    /// [`VIEW_DESC_BYTES`] long) makes over `resource`, whose description
    /// is `resource_desc` and whose memory starts at `address`, or `None`
    /// when the form is not taken, does not fit the resource, or the T#
    /// cannot hold it.
    pub fn checked(
        resource: u64,
        address: u64,
        view: &[u8],
        resource_desc: &[u8],
    ) -> Option<TextureView> {
        if view.len() != VIEW_DESC_BYTES || resource == 0 {
            return None;
        }
        Self::read(resource, address, view, resource_desc)
    }

    /// The shader resource view a method 70 call makes of the texture
    /// `resource_desc` describes, with no resource object: `view`
    /// ([`view::VIEW_DESC_BYTES`] long) is the description
    /// [`TextureView::checked`] takes, then the texture's address among the
    /// console's fields. `None` as there, or when a console field is not
    /// what the title's texture calls hold.
    pub fn at_address(resource_desc: &[u8], view: &[u8]) -> Option<TextureView> {
        if view.len() != view::VIEW_DESC_BYTES {
            return None;
        }
        let zero = |fields: Range<usize>| view[fields].iter().all(|&byte| byte == 0);
        let last_dword = u32_at(view, in_at_address::LAST_DWORD);
        if !zero(in_at_address::UNUSED)
            || !zero(in_at_address::ZEROS)
            || !matches!(last_dword, PLAIN_LAST_DWORD | OTHER_LAST_DWORD)
        {
            return None;
        }
        let address = u64_at(view, in_at_address::ADDRESS);
        let made = Self::read(0, address, view, resource_desc)?;
        Some(TextureView { last_dword, ..made })
    }

    /// The view the fields of [`in_srv`] in `view` name.
    fn read(resource: u64, address: u64, view: &[u8], resource_desc: &[u8]) -> Option<TextureView> {
        if u32_at(view, in_srv::DIMENSION) != SRV_TEXTURE2D
            || u32_at(view, in_srv::COMPONENT_MAPPING) != DEFAULT_COMPONENT_MAPPING
            // 0.0 exactly: -0.0 is not a logged value.
            || u32_at(view, in_srv::MIN_LOD_CLAMP) != 0
        {
            return None;
        }
        Self::made(
            (resource, address),
            resource_desc,
            [in_srv::FORMAT, in_srv::PLANE].map(|at| u32_at(view, at)),
            [in_srv::MOST_DETAILED_MIP, in_srv::MIP_LEVELS].map(|at| u32_at(view, at)),
        )
    }

    /// The unordered-access view `view` ([`UNORDERED_DESC_BYTES`] long)
    /// makes of a texture, as [`TextureView::checked`]: of one mip level.
    /// The bytes past the plane are the call site's stack (run 334).
    pub fn unordered(
        resource: u64,
        address: u64,
        view: &[u8],
        resource_desc: &[u8],
    ) -> Option<TextureView> {
        if view.len() != UNORDERED_DESC_BYTES
            || u32_at(view, in_uav::DIMENSION) != UAV_TEXTURE2D
            || resource == 0
        {
            return None;
        }
        Self::made(
            (resource, address),
            resource_desc,
            [in_uav::FORMAT, in_uav::PLANE].map(|at| u32_at(view, at)),
            [u32_at(view, in_uav::MIP), 1],
        )
    }

    /// The view in `format` of `plane`, of the `count` mip levels from
    /// `first` on. A `resource` of 0 is none: the callers over a resource
    /// refuse it.
    fn made(
        (resource, address): (u64, u64),
        resource_desc: &[u8],
        [format, plane]: [u32; 2],
        [first, count]: [u32; 2],
    ) -> Option<TextureView> {
        if resource_desc.len() != RESOURCE_DESC_BYTES || address == 0 {
            return None;
        }
        let d = Description::from_bytes(resource_desc[..DESCRIPTION_BYTES].try_into().ok()?);
        let served = FORMATS
            .iter()
            .find(|f| f.view == format && f.views(d.format))
            .filter(|_| plane == u32::from(format == X32_TYPELESS_G8X24_UINT))?;
        // A count of -1 (every level) is refused: no logged call passes it.
        let last = first.checked_add(count)?.checked_sub(1)?;
        let texture = image(address, &d, served, [first, last])?;
        Some(TextureView {
            resource,
            last_dword: 0,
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
    /// base and size, levels`, and the last dword of a view at an address
    /// when it is not [`PLAIN_LAST_DWORD`].
    pub fn line(&self, handle: u64) -> String {
        let t = &self.texture;
        let of = match self.resource {
            0 => "no resource".into(),
            resource => format!("{resource:#x}"),
        };
        let last_dword = match self.last_dword {
            OTHER_LAST_DWORD => format!(", last dword {OTHER_LAST_DWORD:#x}"),
            _ => String::new(),
        };
        format!(
            "{handle:#x} -> {of}, format {:#x}, image at {:#x}, {}x{}, levels {} to {}{last_dword}",
            self.format, t.base, t.width, t.height, t.base_level, t.last_level
        )
    }
}

/// The texture a [`TextureView`] is of, as the title's device call tells
/// the GPU side: what a T# naming its address may mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Viewed {
    /// The resource object, by its address; 0 for none, a texture viewed at
    /// an address ([`Viewed::at_address`]).
    pub resource: u64,
    /// The title address of its memory.
    pub address: u64,
    /// Its `D3D12_RESOURCE_DESC`.
    pub desc: [u8; RESOURCE_DESC_BYTES],
}

impl Viewed {
    /// Whether the title viewed it at an address (method 70), so that no
    /// resource object names it: `address` and `desc` alone do, its release
    /// is never told, and its texels are the title's bytes at `address`.
    pub fn at_address(&self) -> bool {
        self.resource == 0
    }

    /// The kind of target the title may bind it as: a depth one where its
    /// description allows that, which D3D12 allows no other target.
    pub fn kind(&self) -> TargetKind {
        if allows(&self.desc, ALLOW_DEPTH_STENCIL) {
            TargetKind::Depth
        } else {
            TargetKind::RenderTarget
        }
    }

    /// Whether the title may put it in unordered access.
    pub fn allows_unordered_access(&self) -> bool {
        allows(&self.desc, ALLOW_UNORDERED_ACCESS)
    }
}

/// The T# the host writes for a view in `format` of the mip levels `first`
/// to `last` of the resource described by `d` at `address`, or `None` when
/// the resource is not one the taken form views or the T# cannot hold it.
fn image(
    address: u64,
    d: &Description,
    format: &Format,
    [first, last]: [u32; 2],
) -> Option<Texture> {
    let fits = d.dimension == RESOURCE_TEXTURE2D
        && d.samples == 1
        && d.depth_or_array == 1
        && first <= last
        && last < d.mip_count();
    if !fits {
        return None;
    }
    let texture = Texture {
        base: address,
        format: format.image,
        width: u32::try_from(d.width).ok()?,
        height: d.height,
        dst_sel: format.channels,
        base_level: first,
        last_level: last,
        sw_mode: SW_LINEAR,
        kind: IMG_2D,
    };
    // A base not 256-aligned or past 48 bits, or a size past the T#'s
    // 14-bit fields, would be cut: the words would name another image.
    (Texture::of(texture.words()) == texture).then_some(texture)
}

/// Why a T# a shader loads is not a view of the texture found at its base
/// address ([`sampled`], [`stored`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMismatch {
    /// No served view format reads the resource's format as the T#'s, or a
    /// sample is not run through it ([`KNOWN_FORMATS`]).
    Format,
    /// The T# names several mip levels, and a store writes one
    /// ([`stored`]).
    Levels,
    /// No `image_store` runs through the T#: one into its format, or with
    /// its channel selects ([`stored`]).
    Stored,
    /// The words are not a T# the host writes for a view of it: another
    /// size, channel select, tiling or type, or a level it lacks.
    Texture,
}

impl std::fmt::Display for SampleMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SampleMismatch::Format => "no served view format matches the T# and the resource",
            SampleMismatch::Levels => "the T# names several mip levels",
            SampleMismatch::Stored => "no store runs through the T#'s format or selects",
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

/// What a host shader resource view reads for a T# ([`sampled`]), through
/// the identity component mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostView {
    /// The DXGI view format.
    pub format: u32,
    /// The one mip level: the T#'s base level, where it names several.
    pub mip: u32,
}

/// The host shader resource view of the resource described by `d`, over
/// title memory at `address`, that reads what the T# `words` a sample loads
/// names, or why the words are not a T# the host wrote for it. Checked at
/// each draw: the title may have copied a stale or foreign descriptor into
/// its table. Of a T# of several levels it reads the base one alone, so a
/// caller whose sample may choose another asks [`several_levels`].
pub fn sampled(words: [u32; 8], address: u64, d: &Description) -> Result<HostView, SampleMismatch> {
    let t = Texture::of(words);
    let served = FORMATS
        .iter()
        .find(|f| f.image == t.format && f.views(d.format))
        .filter(|f| KNOWN_FORMATS.contains(&f.image))
        .ok_or(SampleMismatch::Format)?;
    match image(address, d, served, [t.base_level, t.last_level]) {
        Some(want) if want.words() == words => Ok(HostView {
            format: served.view,
            mip: t.base_level,
        }),
        _ => Err(SampleMismatch::Texture),
    }
}

/// Whether the T# `words` names several mip levels.
pub fn several_levels(words: [u32; 8]) -> bool {
    Texture::of(words).several_levels()
}

/// As [`sampled`], the host unordered access view of a T# a store writes
/// through: one a wave's `image_store` runs
/// (`anaconda_wave::image::Texture::check_op`), so its format is one a host
/// stores to, and it names one level.
pub fn stored(words: [u32; 8], address: u64, d: &Description) -> Result<HostView, SampleMismatch> {
    let view = sampled(words, address, d)?;
    let t = Texture::of(words);
    if t.several_levels() {
        return Err(SampleMismatch::Levels);
    }
    let checked = t.check_op(ImageOp::Store);
    checked.map(|()| view).map_err(|_| SampleMismatch::Stored)
}

/// Descriptions as the call site builds them, for this crate's tests and
/// the api's.
#[doc(hidden)]
pub mod fixture {
    use super::super::target::fixture::{texture_desc, with};
    use super::super::view::{fixture::put, in_resource};
    use super::{
        in_at_address, in_srv, in_uav, PLAIN_LAST_DWORD, SRV_TEXTURE2D, UAV_TEXTURE2D,
        VIEW_DESC_BYTES,
    };
    use crate::list::view::{self, DEFAULT_COMPONENT_MAPPING, UNORDERED_DESC_BYTES};

    pub use super::in_srv::{
        COMPONENT_MAPPING, DIMENSION, MIN_LOD_CLAMP, MIP_LEVELS, MOST_DETAILED_MIP, PLANE,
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

    /// The console's mode of 64 KiB tiles, as a streamed texture's
    /// description names it.
    const TILED_LAYOUT: u32 = 0x10a;

    /// The description of a streamed texture in `format`, `side` texels
    /// across and down and of `mips` levels, in the console's 64 KiB tiles.
    pub fn streamed_desc(format: u32, side: u32, mips: u16) -> Vec<u8> {
        let sized = with(texture_desc(format, 1, mips), in_resource::WIDTH, side);
        let sized = with(sized, in_resource::HEIGHT_DEPTH_MIPS, side);
        with(sized, in_resource::LAYOUT, TILED_LAYOUT)
    }

    /// [`texture_view_desc`] as method 70's texture calls build it: of the
    /// texture at `address`, the rest of the console's fields zero.
    pub fn texture_view_desc_at(format: u32, address: u64) -> Vec<u8> {
        let mut b = texture_view_desc(format);
        b.resize(view::VIEW_DESC_BYTES, 0);
        put(&mut b, in_at_address::ADDRESS, &address.to_le_bytes());
        let last_dword = PLAIN_LAST_DWORD.to_le_bytes();
        put(&mut b, in_at_address::LAST_DWORD, &last_dword);
        b
    }

    /// A 2D texture unordered-access view description in `format` of mip
    /// `mip` as method 19's site builds it: plane 0, the rest its stack.
    pub fn unordered_texture_desc(format: u32, mip: u32) -> Vec<u8> {
        let mut b = vec![0xcc; UNORDERED_DESC_BYTES];
        for (at, value) in [
            (in_uav::FORMAT, format),
            (in_uav::DIMENSION, UAV_TEXTURE2D),
            (in_uav::MIP, mip),
            (in_uav::PLANE, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::super::target::fixture::{texture_desc, with, with_flags, SIDE};
    use super::super::view::in_resource;
    use super::fixture::*;
    use super::*;

    const RESOURCE: u64 = 0x7000_2000;
    const ADDRESS: u64 = 0xd_5f06_0000;
    /// `DXGI_FORMAT_R8G8B8A8_TYPELESS`.
    const R8G8B8A8_TYPELESS: u32 = 0x1b;

    fn description(desc: &[u8]) -> Description {
        Description::from_bytes(desc[..DESCRIPTION_BYTES].try_into().unwrap())
    }

    /// The T# of a view in `format` of the whole of a one-level resource
    /// in `resource`, and what a host view reads for it.
    fn written(format: u32, resource: u32) -> Option<(Texture, Result<HostView, SampleMismatch>)> {
        let desc = texture_desc(resource, 1, 1);
        // The stencil of R32G8X24 is the one view of plane 1.
        let view = with(texture_view_desc(format), PLANE, u32::from(format == 22));
        let t = checked(&view, &desc)?.texture;
        Some((t, sampled(t.words(), ADDRESS, &description(&desc))))
    }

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
            // A buffer, a texture array and a 3D texture.
            with(view.clone(), DIMENSION, 1),
            with(view.clone(), DIMENSION, 5),
            with(view.clone(), DIMENSION, 8),
            with(view.clone(), COMPONENT_MAPPING, 0x1689),
            with(view.clone(), MOST_DETAILED_MIP, 1),
            with(view.clone(), MIP_LEVELS, 0),
            with(view.clone(), MIP_LEVELS, 2),
            with(view.clone(), MIP_LEVELS, u32::MAX),
            with(view.clone(), PLANE, 1),
            with(view.clone(), MIN_LOD_CLAMP, 0x8000_0000),
            with(view.clone(), MIN_LOD_CLAMP, 1.0f32.to_bits()),
            // View formats not in the table's view column (TYPELESS is a
            // resource format only).
            texture_view_desc(0x1a),
            texture_view_desc(R8G8B8A8_TYPELESS),
            view[..VIEW_DESC_BYTES - 1].to_vec(),
        ];
        for (n, v) in refused_views.iter().enumerate() {
            assert_eq!(checked(v, &desc), None, "view {n}");
        }
        let refused_resources = [
            texture_desc(R8G8B8A8_UNORM, 2, 1),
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
        let unordered = unordered_texture_desc(R8G8B8A8_UNORM, 0);
        let made = |resource| TextureView::unordered(resource, ADDRESS, &unordered, &desc);
        assert!(made(RESOURCE).is_some() && made(0).is_none());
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
    fn each_served_format_has_its_gfx10_number_and_channel_selects() {
        // The view and its typeless family, then `GFX10_FORMAT_*` (Mesa)
        // and DST_SEL_W to _X as octal digits: 4 to 7 select x to w, 0 and
        // 1 the constants.
        let forms = [
            (2, 1, 77, 0o7654),
            (10, 9, 71, 0o7654),
            (16, 15, 64, 0o1054),
            (21, 19, 22, 0o1004),
            (22, 19, 5, 0o1040),
            (26, 26, 36, 0o1654),
            (28, 27, 56, 0o7654),
            (29, 27, 130, 0o7654),
            (34, 33, 29, 0o1054),
            (35, 33, 23, 0o1054),
            (41, 39, 22, 0o1004),
            (42, 39, 20, 0o1004),
            (49, 48, 14, 0o1054),
            (54, 53, 13, 0o1004),
            (56, 53, 7, 0o1004),
            (57, 53, 11, 0o1004),
            (61, 60, 1, 0o1004),
            (62, 60, 5, 0o1004),
            (65, 65, 1, 0o4000),
            (71, 70, 169, 0o7654),
            (72, 70, 170, 0o7654),
            (77, 76, 173, 0o7654),
            (78, 76, 174, 0o7654),
            (80, 79, 175, 0o1004),
            (81, 79, 176, 0o1004),
            (83, 82, 177, 0o1054),
            (84, 82, 178, 0o1054),
            (87, 90, 56, 0o7456),
            (98, 97, 181, 0o7654),
            (99, 97, 182, 0o7654),
        ];
        // An integer texture is not one of floats, so no sample reads it.
        let integers = [5, 11, 20];
        // What a store runs through: no sRGB, no stencil, no blocks, and the
        // selects in turn, which A8 and B8G8R8A8 are not.
        let stores = [2, 10, 16, 21, 26, 28, 34, 35, 41, 49, 54, 56, 61];
        for (view, typeless, image, selects) in forms {
            for resource in [view, typeless] {
                let (t, read) = written(view, resource).expect("a served format");
                let word_3 = t.words()[3];
                assert_eq!((t.format, word_3 & 0o7777), (image, selects), "{view}");
                let host = HostView {
                    format: view,
                    mip: 0,
                };
                let want = if integers.contains(&image) {
                    Err(SampleMismatch::Format)
                } else {
                    Ok(host)
                };
                assert_eq!(read, want, "{view} over {resource}");
                assert_eq!(t.check().is_ok(), want.is_ok(), "the wave agrees on {view}");
                let d = description(&texture_desc(resource, 1, 1));
                let want = match want {
                    Ok(_) if !stores.contains(&view) => Err(SampleMismatch::Stored),
                    other => other,
                };
                assert_eq!(stored(t.words(), ADDRESS, &d), want, "{view} stored");
            }
            assert!(written(typeless, typeless).is_none() || typeless == view);
        }
        assert_eq!(FORMATS.len(), forms.len(), "every format is here");
        // Another family's resource, and the depth of R32G8X24 as plain
        // R32_FLOAT.
        assert!(written(41, 27).is_none());
        // R10G10B10A2_UNORM, not in the table.
        assert!(written(24, 24).is_none());
        assert!(written(41, 19).is_none());
    }

    #[test]
    fn the_dwords_past_a_2d_view_are_not_read() {
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 1);
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let stale = with(with(view.clone(), 0x20, 0xcccc_cccc), 0x24, 1);
        assert!(checked(&view, &desc).is_some());
        assert_eq!(checked(&stale, &desc), checked(&view, &desc));
    }

    #[test]
    fn only_the_stencil_view_is_of_plane_one() {
        let depth = texture_desc(19, 1, 1);
        for (format, plane, taken) in [(21, 0, true), (21, 1, false), (22, 0, false)] {
            let view = with(texture_view_desc(format), PLANE, plane);
            assert_eq!(checked(&view, &depth).is_some(), taken, "{format} {plane}");
        }
    }

    #[test]
    fn a_view_names_its_mip_levels() {
        // Seven levels at 64 texels: a count of 0 is the full chain.
        for mips in [0, 7] {
            let desc = texture_desc(R8G8B8A8_UNORM, 1, mips);
            let view = |first, count| {
                let view = with(texture_view_desc(R8G8B8A8_UNORM), MOST_DETAILED_MIP, first);
                checked(&with(view, MIP_LEVELS, count), &desc).map(|v| v.texture)
            };
            let t = view(2, 3).expect("three levels of seven");
            assert_eq!((t.base_level, t.last_level), (2, 4));
            assert_eq!(t.words()[3] >> 12 & 0xff, 4 << 4 | 2, "LAST, BASE_LEVEL");
            assert_eq!((t.width, t.height), (SIDE, SIDE), "level 0's size");
            let d = description(&desc);
            let read = |t: Texture| sampled(t.words(), ADDRESS, &d);
            let host = |mip| HostView {
                format: R8G8B8A8_UNORM,
                mip,
            };
            assert_eq!(read(t), Ok(host(2)), "the base level");
            let store = |t: Texture| stored(t.words(), ADDRESS, &d);
            assert_eq!(store(t), Err(SampleMismatch::Levels));
            let last = view(6, 1).expect("the last level");
            assert_eq!(read(last), Ok(host(6)));
            assert_eq!(store(last), Ok(host(6)));
            let past = Texture {
                base_level: 7,
                last_level: 7,
                ..last
            };
            assert_eq!(read(past), Err(SampleMismatch::Texture));
            let past = Texture { last_level: 7, ..t };
            assert_eq!(read(past), Err(SampleMismatch::Texture));
            for (first, count) in [(7, 1), (6, 2), (0, 8), (3, 0), (0, u32::MAX), (1, u32::MAX)] {
                assert_eq!(view(first, count), None, "{first} {count}");
            }
        }
    }

    #[test]
    fn an_unordered_texture_view_is_the_t_sharp_of_one_level() {
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 3);
        let unordered =
            |view: &[u8], desc: &[u8]| TextureView::unordered(RESOURCE, ADDRESS, view, desc);
        for mip in 0..3 {
            let view = with(texture_view_desc(R8G8B8A8_UNORM), MOST_DETAILED_MIP, mip);
            let made = unordered(&unordered_texture_desc(R8G8B8A8_UNORM, mip), &desc);
            assert!(made.is_some());
            assert_eq!(made, checked(&view, &desc), "as a view of that level");
        }
        let good = unordered_texture_desc(R8G8B8A8_UNORM, 0);
        for refused in [
            unordered_texture_desc(R8G8B8A8_UNORM, 3),
            unordered_texture_desc(0x1a, 0),
            // A buffer, a texture array and a 3D texture; plane 1.
            with(good.clone(), in_uav::DIMENSION, 1),
            with(good.clone(), in_uav::DIMENSION, 5),
            with(good.clone(), in_uav::DIMENSION, 8),
            with(good.clone(), in_uav::PLANE, 1),
            good[..UNORDERED_DESC_BYTES - 1].to_vec(),
        ] {
            assert_eq!(unordered(&refused, &desc), None, "{refused:x?}");
        }
        assert_eq!(unordered(&good, &texture_desc(R8G8B8A8_UNORM, 2, 1)), None);
    }

    /// A streamed texture of `mips` levels: BC7_UNORM, 64 KiB tiles.
    fn streamed(mips: u16) -> Vec<u8> {
        streamed_desc(98, SIDE, mips)
    }

    #[test]
    fn a_view_at_an_address_is_taken_as_the_title_passes_it() {
        // BC7_UNORM, a 2D texture, the default mapping, padding; level 1 on,
        // six of them, plane 0, no clamp; the union's rest; the address, its
        // low dword first; zeros; then the last dword.
        let pattern = |last: u32| -> Vec<u8> {
            [
                [98, 4, 0x1688, 0],
                [1, 6, 0, 0],
                [0, 0, 0x5f06_0000, 0xd],
                [0, 0, 0, last],
            ]
            .concat()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
        };
        let desc = streamed(7);
        for (last, said) in [(3, ""), (0xffff_fffc, ", last dword 0xfffffffc")] {
            let made = TextureView::at_address(&desc, &pattern(last)).expect("the title's call");
            assert_eq!((made.resource, made.format, made.last_dword), (0, 98, last));
            // The T# method 18 gives a resource object there.
            let view = with(texture_view_desc(98), MOST_DETAILED_MIP, 1);
            let over = checked(&with(view, MIP_LEVELS, 6), &desc).unwrap();
            assert_eq!(made.texture, over.texture);
            let t = made.texture;
            assert_eq!((t.base, t.width, t.height), (ADDRESS, SIDE, SIDE));
            assert_eq!((t.base_level, t.last_level), (1, 6));
            assert_eq!(
                made.line(0x1000),
                format!(
                    "0x1000 -> no resource, format 0x62, image at 0xd5f060000, 64x64, \
                     levels 1 to 6{said}"
                )
            );
            assert!(over
                .line(0x1000)
                .starts_with("0x1000 -> 0x70002000, format"));
        }
        for last in [0, 2, 4, 0xffff_fffb, 0xffff_fffd, u32::MAX] {
            let refused = TextureView::at_address(&desc, &pattern(last));
            assert_eq!(refused, None, "last dword {last:#x}");
        }
    }

    #[test]
    fn each_field_of_a_view_at_an_address_is_checked() {
        let (desc, view) = (streamed(7), texture_view_desc_at(98, ADDRESS));
        let made = |view: &[u8], desc: &[u8]| TextureView::at_address(desc, view);
        assert!(made(&view, &desc).is_some());
        for (at, value) in [
            // A format the resource's does not match, and one not served.
            (in_srv::FORMAT, R8G8B8A8_UNORM),
            (in_srv::FORMAT, 95),
            // A buffer, a texture array, a 3D texture and a cube.
            (DIMENSION, 1),
            (DIMENSION, 5),
            (DIMENSION, 8),
            (DIMENSION, 9),
            (COMPONENT_MAPPING, 0x1689),
            (MOST_DETAILED_MIP, 7),
            (MIP_LEVELS, 0),
            (MIP_LEVELS, 8),
            (MIP_LEVELS, u32::MAX),
            (PLANE, 1),
            (MIN_LOD_CLAMP, 1.0f32.to_bits()),
            (MIN_LOD_CLAMP, 0x8000_0000),
            (0x20, 1),
            (0x24, 1),
            // Not 256-aligned, and past 48 bits.
            (0x28, 0x5f06_0080),
            (0x2c, 1 << 16),
            (0x30, 1),
            (0x34, 1),
            (0x38, 1),
        ] {
            let changed = with(view.clone(), at, value);
            assert_eq!(made(&changed, &desc), None, "+{at:#x}={value:#x}");
        }
        // The dword after the mapping is padding, which the buffer form's
        // call sites do not write.
        let padding = with(view.clone(), 0x0c, 0xcccc_cccc);
        assert_eq!(made(&padding, &desc), made(&view, &desc));
        assert_eq!(made(&texture_view_desc_at(98, 0), &desc), None);
        let long = [&view[..], &[0]].concat();
        for bytes in [&view[..VIEW_DESC_BYTES], &view[..0x3c], &long, &[]] {
            assert_eq!(made(bytes, &desc), None, "{} bytes", bytes.len());
        }
        for (at, value) in [
            (in_resource::DIMENSION, 4),
            (in_resource::ARRAY, 2 | 7 << 16),
            (in_resource::SAMPLE_COUNT, 4),
            (in_resource::FORMAT, 95),
            (in_resource::WIDTH, 1 << 14 | 1),
        ] {
            let changed = with(desc.clone(), at, value);
            assert_eq!(made(&view, &changed), None, "+{at:#x}={value:#x}");
        }
        assert_eq!(made(&view, &desc[..RESOURCE_DESC_BYTES - 1]), None);
    }

    #[test]
    fn only_a_texture_of_no_resource_object_is_viewed_at_an_address() {
        for (resource, at_address) in [(0, true), (RESOURCE, false)] {
            let viewed = Viewed {
                resource,
                address: ADDRESS,
                desc: streamed(7).try_into().unwrap(),
            };
            assert_eq!(viewed.at_address(), at_address);
        }
    }

    #[test]
    fn a_viewed_resource_s_flags_say_what_target_it_may_be() {
        for (flags, kind, unordered) in [
            (0, TargetKind::RenderTarget, false),
            (0x30_0001, TargetKind::RenderTarget, false),
            (0x30_0004, TargetKind::RenderTarget, true),
            (0x100_0002, TargetKind::Depth, false),
            (0x100_0006, TargetKind::Depth, true),
        ] {
            let desc = with_flags(texture_desc(R8G8B8A8_UNORM, 1, 1), flags);
            let viewed = Viewed {
                resource: RESOURCE,
                address: ADDRESS,
                desc: desc.try_into().unwrap(),
            };
            let said = (viewed.kind(), viewed.allows_unordered_access());
            assert_eq!(said, (kind, unordered), "{flags:#x}");
        }
    }

    #[test]
    fn a_sampled_t_sharp_must_be_the_one_the_host_wrote() {
        let (view, desc) = plain();
        let words = checked(&view, &desc).unwrap().texture.words();
        let d = description(&desc);
        let host = HostView {
            format: R8G8B8A8_UNORM,
            mip: 0,
        };
        assert_eq!(sampled(words, ADDRESS, &d), Ok(host));
        assert_eq!(image_base(words), ADDRESS);
        // A resource of another format.
        let other = description(&texture_desc(0x1a, 1, 1));
        assert_eq!(sampled(words, ADDRESS, &other), Err(SampleMismatch::Format));
        // Another address or any changed bit.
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
    }
}
