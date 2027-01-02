//! Shader resource and unordered-access views of a texture the title makes
//! over a resource (console device methods 18 and 19, the PC's
//! `CreateShaderResourceView` and `CreateUnorderedAccessView`;
//! docs/shader-draw-form.md §9.2), or at an address with no resource object
//! (method 70, which a streamed texture is viewed by; §12.4 steps 89 and
//! 139), as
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
//! Of a resource with one sample a texel, the views taken are of a 1D, a 2D
//! and a 3D texture, of a 2D texture array and of cubes, which are six slices
//! of one each ([`DIMENSIONS`], [`CUBE`]): any run of its mip levels, and of an
//! array any run of its slices, with the identity component mapping, in a
//! format of [`FORMATS`] (§12.4 steps 83, 102 and 131; before them, a 2D view
//! of the whole one-level RGBA8 resource run 132 showed). Every other form is
//! refused: a 1D array, a multisampled texture, part of a 3D texture's depth,
//! and at an address a 1D and a 3D texture, as neither is loaded from title
//! memory.

use super::target::{
    allows, TargetKind, ALLOW_DEPTH_STENCIL, ALLOW_UNORDERED_ACCESS, RESOURCE_TEXTURE1D,
    RESOURCE_TEXTURE2D, RESOURCE_TEXTURE3D,
};
use super::view::{
    self, DEFAULT_COMPONENT_MAPPING, DESCRIPTOR_BYTES, RESOURCE_DESC_BYTES, UNORDERED_DESC_BYTES,
};
use super::{u32_at, u64_at};
use anaconda_texture::{Description, DESCRIPTION_BYTES};
pub use anaconda_wave::image::{null_shape, Shape, Texels};
use anaconda_wave::image::{
    ImageOp, Texture, CHANNELS, CUBE_FACES, IMG_CUBE, INTEGER_FORMATS, KNOWN_FORMATS, SEL_0, SEL_1,
    SEL_X,
};
use std::ops::Range;

/// The bytes of the view description the title passes: a
/// `D3D12_SHADER_RESOURCE_VIEW_DESC`, its union at 0x10 (8-aligned for
/// the buffer form's u64) and six dwords long.
pub const VIEW_DESC_BYTES: usize = 0x28;

/// Each view dimension taken, which `D3D12_SRV_DIMENSION` and
/// `D3D12_UAV_DIMENSION` number alike, the shape of its image, and the
/// dimension of the resource it is over.
const DIMENSIONS: [(u32, Shape, u32); 4] = [
    // TEXTURE1D, TEXTURE2D, TEXTURE2DARRAY and TEXTURE3D.
    (2, Shape::Line, RESOURCE_TEXTURE1D),
    (4, Shape::Plane, RESOURCE_TEXTURE2D),
    (5, Shape::Layers, RESOURCE_TEXTURE2D),
    (8, Shape::Volume, RESOURCE_TEXTURE3D),
];

/// The shape of the image a view of dimension `dimension` is of.
pub(super) fn shape_of(dimension: u32) -> Option<Shape> {
    let taken = DIMENSIONS.iter().find(|(view, ..)| *view == dimension);
    taken.map(|(_, shape, _)| *shape)
}

/// `TEXTURECUBE` and `TEXTURECUBEARRAY`, dimensions a shader resource view
/// alone may have.
const CUBE: u32 = 9;
const CUBE_ARRAY: u32 = 10;

/// [`shape_of`] of a shader resource view's dimension: a cube's is the array
/// of its faces.
pub(super) fn shape_viewed(dimension: u32) -> Option<Shape> {
    match dimension {
        CUBE | CUBE_ARRAY => Some(Shape::Layers),
        _ => shape_of(dimension),
    }
}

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
/// 16-bit depth texture is read, the block formats of streamed textures, and
/// R9G9B9E5 and R8G8B8A8_UINT, which run 339 refused at an address.
// shortcut: no BC2 (74, 75) and no BC6H (95, 96); add them once a run's
// refused view names one.
const FORMATS: [Format; 32] = [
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
    // R8G8B8A8_UINT: 8_8_8_8_UINT.
    format(30, 27, 60, XYZW),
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
    // R9G9B9E5_SHAREDEXP: 5_9_9_9_FLOAT.
    format(67, 67, 132, XYZ1),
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

/// The T# format of a view in DXGI format `view`, if one is served.
pub(super) fn image_format(view: u32) -> Option<u32> {
    let format = FORMATS.iter().find(|format| format.view == view)?;
    Some(format.image)
}

/// The family of DXGI `format`, whose formats D3D12 copies between texel by
/// texel: its typeless one, or itself for a format that is not served.
pub(super) fn family(format: u32) -> u32 {
    let served = FORMATS.iter().find(|served| served.view == format);
    served.map_or(format, |served| served.typeless)
}

/// Field offsets in the shader resource view description. The fields from
/// 0x18 on are those of a 2D texture view, which does not use the union's
/// last two dwords; the other dimensions' follow.
mod in_srv {
    pub const FORMAT: usize = 0x00;
    pub const DIMENSION: usize = 0x04;
    pub const COMPONENT_MAPPING: usize = 0x08;
    pub const MOST_DETAILED_MIP: usize = 0x10;
    pub const MIP_LEVELS: usize = 0x14;
    pub const PLANE: usize = 0x18;
    /// `ResourceMinLODClamp`, an f32.
    pub const MIN_LOD_CLAMP: usize = 0x1c;

    /// The clamp of a 1D, 3D or cube texture view, which has no plane.
    pub const NO_PLANE_MIN_LOD_CLAMP: usize = 0x18;

    /// Those of a 2D texture array view, which uses the whole union. A view
    /// of an array of cubes counts cubes, not slices, and has no plane.
    pub const ARRAY_FIRST_SLICE: usize = 0x18;
    pub const ARRAY_SLICES: usize = 0x1c;
    pub const CUBES_MIN_LOD_CLAMP: usize = 0x20;
    pub const ARRAY_PLANE: usize = 0x20;
    pub const ARRAY_MIN_LOD_CLAMP: usize = 0x24;
}

/// Field offsets in method 70's view description past those of [`in_srv`].
/// The dword at 0x0c is padding, as in the buffer form.
mod in_at_address {
    use super::Range;

    /// The union's last two dwords (a buffer's flags and padding). Only an
    /// array's view uses them, for a plane and a clamp, and the texture call
    /// sites clear the whole description before they fill it: both are 0
    /// here, so none is of an array's stencil.
    pub const UNION_END: Range<usize> = 0x20..0x28;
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
    /// A 2D texture view's.
    pub const PLANE: usize = 0x0c;

    /// Those of a 2D texture array view; of a 3D one the first slices along
    /// z, and how many.
    pub const FIRST_SLICE: usize = 0x0c;
    pub const SLICES: usize = 0x10;
    pub const ARRAY_PLANE: usize = 0x14;
}

/// What a view description names of its resource.
struct Named {
    /// The view's DXGI format.
    format: u32,
    shape: Shape,
    plane: u32,
    /// The first mip level, and how many.
    levels: [u32; 2],
    /// The first slice of an array, and how many; [`ONE_LAYER`] of the
    /// other shapes.
    layers: [u32; 2],
}

/// The layers of an image that is no array.
const ONE_LAYER: [u32; 2] = [0, 1];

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
    /// console's fields. `None` as there, when a console field is not what
    /// the title's texture calls hold, or for a 1D or a 3D view, whose texels
    /// are not loaded.
    pub fn at_address(resource_desc: &[u8], view: &[u8]) -> Option<TextureView> {
        if view.len() != view::VIEW_DESC_BYTES {
            return None;
        }
        let zero = |fields: Range<usize>| view[fields].iter().all(|&byte| byte == 0);
        let last_dword = u32_at(view, in_at_address::LAST_DWORD);
        if !zero(in_at_address::UNION_END)
            || !zero(in_at_address::ZEROS)
            || !matches!(last_dword, PLAIN_LAST_DWORD | OTHER_LAST_DWORD)
            || !matches!(
                shape_viewed(u32_at(view, in_srv::DIMENSION))?,
                Shape::Plane | Shape::Layers
            )
        {
            return None;
        }
        let address = u64_at(view, in_at_address::ADDRESS);
        let made = Self::read(0, address, view, resource_desc)?;
        Some(TextureView { last_dword, ..made })
    }

    /// The view the fields of [`in_srv`] in `view` name.
    fn read(resource: u64, address: u64, view: &[u8], resource_desc: &[u8]) -> Option<TextureView> {
        let field = |at| u32_at(view, at);
        let dimension = field(in_srv::DIMENSION);
        let shape = shape_viewed(dimension)?;
        let slices = [in_srv::ARRAY_FIRST_SLICE, in_srv::ARRAY_SLICES].map(field);
        let (layers, plane, min_lod_clamp) = match (dimension, shape) {
            (CUBE, _) => ([0, CUBE_FACES], 0, in_srv::NO_PLANE_MIN_LOD_CLAMP),
            (CUBE_ARRAY, _) => {
                let [first, cubes] = slices;
                let faces = cubes.checked_mul(CUBE_FACES)?;
                ([first, faces], 0, in_srv::CUBES_MIN_LOD_CLAMP)
            }
            (_, Shape::Line | Shape::Volume) => (ONE_LAYER, 0, in_srv::NO_PLANE_MIN_LOD_CLAMP),
            (_, Shape::Plane) => (ONE_LAYER, field(in_srv::PLANE), in_srv::MIN_LOD_CLAMP),
            (_, Shape::Layers) => (
                slices,
                field(in_srv::ARRAY_PLANE),
                in_srv::ARRAY_MIN_LOD_CLAMP,
            ),
        };
        if field(in_srv::COMPONENT_MAPPING) != DEFAULT_COMPONENT_MAPPING
            // 0.0 exactly: -0.0 is not a logged value.
            || field(min_lod_clamp) != 0
        {
            return None;
        }
        let named = Named {
            format: field(in_srv::FORMAT),
            shape,
            plane,
            levels: [in_srv::MOST_DETAILED_MIP, in_srv::MIP_LEVELS].map(field),
            layers,
        };
        let mut made = Self::made((resource, address), resource_desc, named)?;
        if matches!(dimension, CUBE | CUBE_ARRAY) {
            made.texture = cubes(made.texture)?;
        }
        Some(made)
    }

    /// The unordered-access view `view` ([`UNORDERED_DESC_BYTES`] long)
    /// makes of a texture, as [`TextureView::checked`]: of one mip level,
    /// and of a 3D texture of that level's whole depth, as a T# names no part
    /// of it. The bytes past the fields of its dimension are the call site's
    /// stack (run 334).
    pub fn unordered(
        resource: u64,
        address: u64,
        view: &[u8],
        resource_desc: &[u8],
    ) -> Option<TextureView> {
        if view.len() != UNORDERED_DESC_BYTES || resource == 0 {
            return None;
        }
        let field = |at| u32_at(view, at);
        let shape = shape_of(field(in_uav::DIMENSION))?;
        let slices = [in_uav::FIRST_SLICE, in_uav::SLICES].map(field);
        let (layers, plane) = match shape {
            Shape::Line | Shape::Volume => (ONE_LAYER, 0),
            Shape::Plane => (ONE_LAYER, field(in_uav::PLANE)),
            Shape::Layers => (slices, field(in_uav::ARRAY_PLANE)),
        };
        let named = Named {
            format: field(in_uav::FORMAT),
            shape,
            plane,
            levels: [field(in_uav::MIP), 1],
            layers,
        };
        let made = Self::made((resource, address), resource_desc, named)?;
        let [.., depth] = made.texture.level_size();
        (shape != Shape::Volume || slices == [0, depth]).then_some(made)
    }

    /// The view of what `named` says. A `resource` of 0 is none: the callers
    /// over a resource refuse it.
    fn made(
        (resource, address): (u64, u64),
        resource_desc: &[u8],
        named: Named,
    ) -> Option<TextureView> {
        let d = described(resource_desc).filter(|_| address != 0)?;
        let Named { format, shape, .. } = named;
        let served = FORMATS
            .iter()
            .find(|f| f.view == format && f.views(d.format))
            .filter(|_| named.plane == u32::from(format == X32_TYPELESS_G8X24_UINT))?;
        // A count of -1 (every level or slice) is refused: no logged call
        // passes it.
        let [levels, layers] = [named.levels, named.layers].map(|[first, count]| {
            let end = first.checked_add(count);
            end.map(|end| first..end)
        });
        let texture = image(address, &d, served, shape, levels?, layers?)?;
        Some(TextureView {
            resource,
            last_dword: 0,
            format,
            texture,
        })
    }

    /// The T# as the descriptor's bytes.
    pub fn descriptor(&self) -> [u8; DESCRIPTOR_BYTES] {
        view::descriptor_bytes(self.texture.words())
    }

    /// The view as logged after `handle`: `handle -> resource, format, T#
    /// base and size, levels`, the shape and slices of one that is not 2D,
    /// and the last dword of a view at an address when it is not
    /// [`PLAIN_LAST_DWORD`].
    pub fn line(&self, handle: u64) -> String {
        let t = &self.texture;
        let of = match self.resource {
            0 => "no resource".into(),
            resource => format!("{resource:#x}"),
        };
        let shape = match t.shape() {
            _ if t.kind == IMG_CUBE => {
                format!(", cube, faces {} to {}", t.base_layer, t.depth - 1)
            }
            Some(Shape::Line) => ", 1D".into(),
            Some(Shape::Volume) => format!(", 3D of {} slices", t.depth),
            Some(Shape::Layers) => format!(", array slices {} to {}", t.base_layer, t.depth - 1),
            Some(Shape::Plane) | None => String::new(),
        };
        let last_dword = match self.last_dword {
            OTHER_LAST_DWORD => format!(", last dword {OTHER_LAST_DWORD:#x}"),
            _ => String::new(),
        };
        format!(
            "{handle:#x} -> {of}, format {:#x}, image at {:#x}, {}x{}, levels {} to {}{shape}{last_dword}",
            self.format, t.base, t.width, t.height, t.base_level, t.last_level
        )
    }
}

/// The texture a [`TextureView`] is of, as the title's device call tells
/// the GPU side: what a T# naming its address may mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

/// The fields of a resource description, when it is as long as one.
fn described(resource_desc: &[u8]) -> Option<Description> {
    let whole = resource_desc.len() == RESOURCE_DESC_BYTES;
    let fields = resource_desc.get(..DESCRIPTION_BYTES).filter(|_| whole)?;
    Some(Description::from_bytes(fields.try_into().ok()?))
}

/// The T# the host writes for a view in `format` of the image of `shape` the
/// resource described by `d` at `address` holds: of its mip levels `levels`,
/// and of an array its slices `layers`. `None` when the resource is not one a
/// view of that shape is taken of, or the T# cannot hold it.
fn image(
    address: u64,
    d: &Description,
    format: &Format,
    shape: Shape,
    levels: Range<u32>,
    layers: Range<u32>,
) -> Option<Texture> {
    let slices = u32::from(d.depth_or_array);
    let (_, _, dimension) = DIMENSIONS.iter().find(|(_, of, _)| *of == shape)?;
    // The layers the T# names. A 2D view of an array is of its first slice,
    // and says nothing of the others.
    let (base_layer, depth) = match shape {
        Shape::Line | Shape::Plane => (0, 1),
        Shape::Volume => (0, slices),
        Shape::Layers => (layers.start, layers.end),
    };
    let fits = d.dimension == *dimension
        && d.samples == 1
        && !levels.is_empty()
        && levels.end <= d.mip_count()
        && base_layer < depth
        && depth <= slices
        && (shape != Shape::Line || d.height == 1 && slices == 1);
    if !fits {
        return None;
    }
    let texture = Texture {
        base: address,
        format: format.image,
        width: u32::try_from(d.width).ok()?,
        height: d.height,
        depth,
        base_layer,
        dst_sel: format.channels,
        base_level: levels.start,
        last_level: levels.end - 1,
        sw_mode: SW_LINEAR,
        kind: shape.kind(),
    };
    // A base not 256-aligned or past 48 bits, or a size past the T#'s
    // fields, would be cut: the words would name another image.
    (Texture::of(texture.words()) == texture).then_some(texture)
}

/// The T# of the cubes whose faces are the slices of the array `of`, which is
/// that one but for its type: whole cubes, of square faces.
fn cubes(of: Texture) -> Option<Texture> {
    let whole = (of.depth - of.base_layer) % CUBE_FACES == 0 && of.width == of.height;
    let kind = IMG_CUBE;
    whole.then_some(Texture { kind, ..of })
}

/// Why a T# a shader loads is not a view of the texture found at its base
/// address ([`sampled`], [`stored`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMismatch {
    /// No served view format reads the resource's format as the T#'s, or the
    /// program's accesses are not run through it ([`Texels`]).
    Format,
    /// The T# names several mip levels, and a store writes one
    /// ([`stored`]).
    Levels,
    /// No `image_store` runs through the T#: one into its format, or with
    /// its channel selects ([`stored`]).
    Stored,
    /// The words are not a T# the host writes for a view of it: another
    /// size, channel select, tiling or type, or a level or slice it lacks.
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

/// What a host view of a T# reads ([`sampled`]) or writes ([`stored`]),
/// through the identity component mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostView {
    /// The DXGI view format.
    pub format: u32,
    /// The first mip level: the T#'s base level.
    pub mip: u32,
    /// The mip levels from it on: all the T# names, one for a store.
    pub levels: u32,
    /// The image's shape, which the view's dimension must be: a cube's is
    /// viewed as the array of its faces.
    pub shape: Shape,
    /// The first slice of an array; 0 of the others.
    pub first_slice: u32,
    /// The slices from it on: an array's, a 3D image's at the first level,
    /// and 1 of the others.
    pub slices: u32,
}

/// The host shader resource view of the resource described by `d`, over
/// title memory at `address`, that reads what the T# `words` a sample loads
/// names, every mip level and slice of it, or why the words are not a T# the
/// host wrote for it. Its texels are of `texels`, as a host's program declares
/// what an image holds. Checked at each draw: the title may have copied a stale
/// or foreign descriptor into its table.
// shortcut: no stencil ([`X32_TYPELESS_G8X24_UINT`]), whole numbers of a
// depth texture's second plane; view that plane once a program loads one.
pub fn sampled(
    words: [u32; 8],
    address: u64,
    d: &Description,
    texels: Texels,
) -> Result<HostView, SampleMismatch> {
    let t = Texture::of(words);
    let held = |f: &&Format| {
        let floats = KNOWN_FORMATS.contains(&f.image);
        match texels {
            Texels::Floats => floats,
            Texels::Either | Texels::Counted => {
                let whole = INTEGER_FORMATS.contains(&f.image);
                floats || whole && f.view != X32_TYPELESS_G8X24_UINT
            }
        }
    };
    let served = FORMATS
        .iter()
        .find(|f| f.image == t.format && f.views(d.format))
        .filter(held)
        .ok_or(SampleMismatch::Format)?;
    let shape = t.shape().ok_or(SampleMismatch::Texture)?;
    let (levels, layers) = (t.base_level..t.last_level + 1, t.base_layer..t.depth);
    let want = image(address, d, served, shape, levels, layers);
    let want = match t.kind {
        IMG_CUBE => want.and_then(cubes),
        _ => want,
    };
    match want {
        Some(want) if want.words() == words => Ok(HostView {
            format: served.view,
            mip: t.base_level,
            levels: t.last_level - t.base_level + 1,
            shape,
            first_slice: t.base_layer,
            slices: t.level_size()[2],
        }),
        _ => Err(SampleMismatch::Texture),
    }
}

/// As [`sampled`], the host unordered access view of a T# a store or an atomic
/// writes through: one a wave's `image_store` runs
/// (`anaconda_wave::image::Texture::check_op`), so its format is one a host
/// stores to, and it names one level.
pub fn stored(
    words: [u32; 8],
    address: u64,
    d: &Description,
    texels: Texels,
) -> Result<HostView, SampleMismatch> {
    let view = sampled(words, address, d, texels)?;
    let t = Texture::of(words);
    if t.several_levels() {
        return Err(SampleMismatch::Levels);
    }
    let checked = t.check_op(ImageOp::Store, view.shape);
    checked.map(|()| view).map_err(|_| SampleMismatch::Stored)
}

/// Descriptions as the call site builds them, for this crate's tests and
/// the api's.
#[doc(hidden)]
pub mod fixture {
    use super::super::target::fixture::{texture_desc, with};
    use super::super::view::{fixture::put, in_resource};
    use super::Shape;
    use super::{in_at_address, in_srv, in_uav, DIMENSIONS, PLAIN_LAST_DWORD, VIEW_DESC_BYTES};
    use crate::list::view::{self, DEFAULT_COMPONENT_MAPPING, UNORDERED_DESC_BYTES};

    pub use super::in_srv::{
        COMPONENT_MAPPING, DIMENSION, MIN_LOD_CLAMP, MIP_LEVELS, MOST_DETAILED_MIP, PLANE,
    };

    /// A 2D texture view description in `format` as method 18's site
    /// builds it: mip 0, one level, plane 0, the rest zero.
    pub fn texture_view_desc(format: u32) -> Vec<u8> {
        let mut b = vec![0; VIEW_DESC_BYTES];
        let (dimension, _) = dimensions(Shape::Plane);
        for (at, value) in [
            (in_srv::FORMAT, format),
            (in_srv::DIMENSION, dimension),
            (in_srv::COMPONENT_MAPPING, DEFAULT_COMPONENT_MAPPING),
            (in_srv::MIP_LEVELS, 1),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }

    /// The dimension of a view of the shape `shape`, and of its resource.
    fn dimensions(shape: Shape) -> (u32, u32) {
        let taken = DIMENSIONS.iter().find(|(_, of, _)| *of == shape);
        taken.map(|&(view, _, resource)| (view, resource)).unwrap()
    }

    /// [`texture_view_desc`] of the shape `shape`: of the mip levels `levels`
    /// (the first, and how many), and of an array the slices `layers`.
    pub fn shaped_view_desc(
        format: u32,
        shape: Shape,
        levels: [u32; 2],
        layers: [u32; 2],
    ) -> Vec<u8> {
        let mut b = texture_view_desc(format);
        let mut set = |at, value: u32| put(&mut b, at, &value.to_le_bytes());
        set(in_srv::DIMENSION, dimensions(shape).0);
        set(in_srv::MOST_DETAILED_MIP, levels[0]);
        set(in_srv::MIP_LEVELS, levels[1]);
        if shape == Shape::Layers {
            set(in_srv::ARRAY_FIRST_SLICE, layers[0]);
            set(in_srv::ARRAY_SLICES, layers[1]);
        }
        b
    }

    /// The description of a texture a view of the shape `shape` is over: in
    /// `format`, [`SIDE`](super::super::target::fixture::SIDE) texels across
    /// and, but for a 1D one, down, of `slices` slices, or as deep, and of
    /// `mips` levels.
    pub fn shaped_desc(format: u32, shape: Shape, slices: u16, mips: u16) -> Vec<u8> {
        let desc = texture_desc(format, slices, mips);
        let desc = with(desc, in_resource::DIMENSION, dimensions(shape).1);
        match shape {
            Shape::Line => with(desc, in_resource::HEIGHT_DEPTH_MIPS, 1),
            _ => desc,
        }
    }

    /// The console's mode of 64 KiB tiles, as a streamed texture's
    /// description names it.
    const TILED_LAYOUT: u32 = 0x10a;

    /// The description of a streamed texture in `format`, `side` texels
    /// across and down and of `mips` levels, in the console's 64 KiB tiles.
    pub fn streamed_desc(format: u32, side: u32, mips: u16) -> Vec<u8> {
        laid_out_desc(texture_desc(format, 1, mips), [side; 2], TILED_LAYOUT)
    }

    /// The description `desc` of a texture of `width` by `height` texels and
    /// of the layout field `layout`.
    pub fn laid_out_desc(desc: Vec<u8>, [width, height]: [u32; 2], layout: u32) -> Vec<u8> {
        let sized = with(desc, in_resource::WIDTH, width);
        let sized = with(sized, in_resource::HEIGHT_DEPTH_MIPS, height);
        with(sized, in_resource::LAYOUT, layout)
    }

    /// [`texture_view_desc`] as method 70's texture calls build it
    /// ([`at_address`]).
    pub fn texture_view_desc_at(format: u32, address: u64) -> Vec<u8> {
        at_address(texture_view_desc(format), address)
    }

    /// The description `view` of method 18 as method 70's texture calls build
    /// it: of the texture at `address`, the rest of the console's fields zero.
    pub fn at_address(view: Vec<u8>, address: u64) -> Vec<u8> {
        let mut b = view;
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
            (in_uav::DIMENSION, dimensions(Shape::Plane).0),
            (in_uav::MIP, mip),
            (in_uav::PLANE, 0),
        ] {
            put(&mut b, at, &value.to_le_bytes());
        }
        b
    }

    /// [`unordered_texture_desc`] of the shape `shape`: of an array the
    /// slices `slices` (the first, and how many), of a 3D texture those along
    /// z.
    pub fn shaped_unordered_desc(format: u32, shape: Shape, mip: u32, slices: [u32; 2]) -> Vec<u8> {
        let b = unordered_texture_desc(format, mip);
        let b = with(b, in_uav::DIMENSION, dimensions(shape).0);
        let of_slices = |b| {
            let b = with(b, in_uav::FIRST_SLICE, slices[0]);
            with(b, in_uav::SLICES, slices[1])
        };
        match shape {
            // It has no field past its mip level: the rest is stack.
            Shape::Line => with(b, in_uav::PLANE, 0xcccc_cccc),
            Shape::Plane => b,
            Shape::Volume => of_slices(b),
            Shape::Layers => with(of_slices(b), in_uav::ARRAY_PLANE, 0),
        }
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

    /// [`super::sampled`] of an image a sample reads.
    fn sampled(words: [u32; 8], address: u64, d: &Description) -> Result<HostView, SampleMismatch> {
        super::sampled(words, address, d, Texels::Floats)
    }

    /// [`super::stored`] of an image stores alone name.
    fn stored(words: [u32; 8], address: u64, d: &Description) -> Result<HostView, SampleMismatch> {
        super::stored(words, address, d, Texels::Either)
    }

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

    /// What a host view of a 2D texture's mip levels reads: `levels` from
    /// `mip` on.
    fn of_plane(format: u32, mip: u32, levels: u32) -> HostView {
        HostView {
            format,
            mip,
            levels,
            shape: Shape::Plane,
            first_slice: 0,
            slices: 1,
        }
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
            // A buffer, a cube and an array of one of this one slice, a
            // multisampled texture, and a 3D view of this 2D one.
            with(view.clone(), DIMENSION, 1),
            with(view.clone(), DIMENSION, 9),
            with(
                shaped_view_desc(R8G8B8A8_UNORM, Shape::Layers, [0, 1], [0, 1]),
                DIMENSION,
                10,
            ),
            with(view.clone(), DIMENSION, 6),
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
            (30, 27, 60, 0o7654),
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
            (67, 67, 132, 0o1654),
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
        let integers = [5, 11, 20, 60];
        // The view of a stencil, integers on a plane of their own.
        let stencil = 22;
        // What a store runs through: no sRGB, no shared exponent, no four
        // whole numbers, no stencil, no blocks, and the selects in turn,
        // which A8 and B8G8R8A8 are not.
        let stores = [
            2, 10, 16, 21, 26, 28, 34, 35, 41, 42, 49, 54, 56, 57, 61, 62,
        ];
        for (view, typeless, image, selects) in forms {
            for resource in [view, typeless] {
                let (t, read) = written(view, resource).expect("a served format");
                let word_3 = t.words()[3];
                assert_eq!((t.format, word_3 & 0o7777), (image, selects), "{view}");
                let host = of_plane(view, 0, 1);
                let want = if integers.contains(&image) {
                    Err(SampleMismatch::Format)
                } else {
                    Ok(host)
                };
                assert_eq!(read, want, "{view} over {resource}");
                assert_eq!(t.check().is_ok(), want.is_ok(), "the wave agrees on {view}");
                let d = description(&texture_desc(resource, 1, 1));
                // A load reads floats and whole numbers.
                let want = (view != stencil).then_some(host);
                let want = want.ok_or(SampleMismatch::Format);
                let loaded = super::sampled(t.words(), ADDRESS, &d, Texels::Either);
                assert_eq!(loaded, want, "{view} loaded");
                let want = match want {
                    Ok(_) if !stores.contains(&view) => Err(SampleMismatch::Stored),
                    other => other,
                };
                for texels in [Texels::Either, Texels::Counted] {
                    let stored = super::stored(t.words(), ADDRESS, &d, texels);
                    assert_eq!(stored, want, "{view} stored");
                }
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
            let host = |mip, levels| of_plane(R8G8B8A8_UNORM, mip, levels);
            assert_eq!(read(t), Ok(host(2, 3)), "every level it names");
            let store = |t: Texture| stored(t.words(), ADDRESS, &d);
            assert_eq!(store(t), Err(SampleMismatch::Levels));
            let last = view(6, 1).expect("the last level");
            assert_eq!(read(last), Ok(host(6, 1)));
            assert_eq!(store(last), Ok(host(6, 1)));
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
            // A buffer, a 1D array and a multisampled texture; plane 1.
            with(good.clone(), in_uav::DIMENSION, 1),
            with(good.clone(), in_uav::DIMENSION, 3),
            with(good.clone(), in_uav::DIMENSION, 6),
            with(good.clone(), in_uav::PLANE, 1),
            good[..UNORDERED_DESC_BYTES - 1].to_vec(),
        ] {
            assert_eq!(unordered(&refused, &desc), None, "{refused:x?}");
        }
    }

    /// A view form with more in its T# than a 2D one's: the description's
    /// shape, the mip levels and slices it names, and the slices and levels
    /// of its resource.
    type Form = (Shape, [u32; 2], [u32; 2], (u16, u16));

    /// The T# of the view `form` makes, with its resource's description.
    fn shaped((shape, levels, layers, (slices, mips)): Form) -> (Option<TextureView>, Vec<u8>) {
        let desc = match shape {
            // A 2D view may be of an array too.
            Shape::Plane => texture_desc(R8G8B8A8_UNORM, slices, mips),
            shape => shaped_desc(R8G8B8A8_UNORM, shape, slices, mips),
        };
        let view = shaped_view_desc(R8G8B8A8_UNORM, shape, levels, layers);
        (checked(&view, &desc), desc)
    }

    #[test]
    fn a_view_of_each_shape_writes_its_t_sharp() {
        let host = |shape, [mip, levels]: [u32; 2], [first_slice, slices]: [u32; 2]| HostView {
            shape,
            first_slice,
            slices,
            ..of_plane(R8G8B8A8_UNORM, mip, levels)
        };
        // The form; the T#'s type, its height and its word 4 (the last slice,
        // and from bit 16 the first); what the host view reads; and how its
        // line ends.
        let forms: [(Form, [u32; 3], HostView, &str); 6] = [
            (
                (Shape::Line, [1, 2], [0, 1], (1, 7)),
                [8, 1, 0],
                host(Shape::Line, [1, 2], [0, 1]),
                "64x1, levels 1 to 2, 1D",
            ),
            (
                (Shape::Volume, [2, 3], [0, 1], (16, 0)),
                [10, SIDE, 15],
                // Its depth is halved each level, as its other sides.
                host(Shape::Volume, [2, 3], [0, 4]),
                "64x64, levels 2 to 4, 3D of 16 slices",
            ),
            (
                (Shape::Layers, [0, 3], [2, 3], (6, 3)),
                [13, SIDE, 4 | 2 << 16],
                host(Shape::Layers, [0, 3], [2, 3]),
                "64x64, levels 0 to 2, array slices 2 to 4",
            ),
            (
                (Shape::Layers, [1, 1], [0, 6], (6, 3)),
                [13, SIDE, 5],
                host(Shape::Layers, [1, 1], [0, 6]),
                "64x64, levels 1 to 1, array slices 0 to 5",
            ),
            (
                (Shape::Layers, [0, 1], [0, 1], (1, 1)),
                [13, SIDE, 0],
                host(Shape::Layers, [0, 1], [0, 1]),
                "64x64, levels 0 to 0, array slices 0 to 0",
            ),
            // A 2D view of an array is of its first slice, and logs as one of
            // a 2D texture.
            (
                (Shape::Plane, [0, 1], [0, 1], (6, 1)),
                [9, SIDE, 0],
                of_plane(R8G8B8A8_UNORM, 0, 1),
                "64x64, levels 0 to 0",
            ),
        ];
        for (form, [kind, height, depth], read, said) in forms {
            let (made, desc) = shaped(form);
            let made = made.expect("a taken form");
            let words = made.texture.words();
            assert_eq!([words[3] >> 28, words[4]], [kind, depth], "{form:?}");
            assert_eq!(words[2] >> 14 & 0x3fff, height - 1, "{form:?}");
            assert_eq!(Texture::of(words), made.texture);
            assert_eq!(made.texture.check(), Ok(()), "the wave reads {form:?}");
            assert_eq!(sampled(words, ADDRESS, &description(&desc)), Ok(read));
            let line = made.line(0x1000);
            assert!(line.ends_with(&format!(" {said}")), "{line}");
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 131): a cube's
    /// view writes the T# of the array of its faces but for the type, whole
    /// cubes of square faces alone, and a shader that loads it is given that
    /// array to read and none to store to.
    #[test]
    fn a_cubes_view_is_that_of_the_array_of_its_faces_but_for_its_type() {
        let of = |dimension, levels, faces, desc: &[u8]| {
            let view = shaped_view_desc(R8G8B8A8_UNORM, Shape::Layers, levels, faces);
            checked(&with(view, DIMENSION, dimension), desc)
        };
        let twelve = texture_desc(R8G8B8A8_UNORM, 12, 3);
        // The view's dimension and its dwords at 0x18; its first face and how
        // many; and how its line ends.
        for (dimension, named, faces, said) in [
            // A cube's view has its clamp there, and nothing after it.
            (
                CUBE,
                [0, 0xcccc_cccc],
                [0, 6],
                "levels 1 to 2, cube, faces 0 to 5",
            ),
            (
                CUBE_ARRAY,
                [0, 2],
                [0, 12],
                "levels 1 to 2, cube, faces 0 to 11",
            ),
            (
                CUBE_ARRAY,
                [3, 1],
                [3, 6],
                "levels 1 to 2, cube, faces 3 to 8",
            ),
        ] {
            let made = of(dimension, [1, 2], named, &twelve).expect("whole cubes");
            let array = of(5, [1, 2], faces, &twelve).unwrap();
            let (words, mut want) = (made.texture.words(), array.texture.words());
            want[3] = want[3] & !(0xf << 28) | 11 << 28;
            assert_eq!(words, want, "{said}");
            assert_eq!(words[4], (faces[0] + faces[1] - 1) | faces[0] << 16);
            let of = description(&twelve);
            let [read, as_array] =
                [words, array.texture.words()].map(|words| sampled(words, ADDRESS, &of));
            assert_eq!(read, as_array);
            assert!(read.is_ok());
            // Of a face fewer, as no view of cubes is.
            let fewer = Texture {
                depth: made.texture.depth - 1,
                ..made.texture
            };
            let fewer = sampled(fewer.words(), ADDRESS, &of);
            assert_eq!(fewer, Err(SampleMismatch::Texture));
            let one_level = Texture {
                last_level: 1,
                ..made.texture
            };
            let stored = stored(one_level.words(), ADDRESS, &of);
            assert_eq!(stored, Err(SampleMismatch::Stored));
            let line = made.line(0x1000);
            assert!(line.ends_with(said), "{line}");
        }
        let deep = shaped_desc(R8G8B8A8_UNORM, Shape::Volume, 12, 3);
        let oblong = with(twelve.clone(), in_resource::HEIGHT_DEPTH_MIPS, SIDE / 2);
        for (case, dimension, named, desc) in [
            (
                "five slices",
                CUBE,
                [0, 0],
                &texture_desc(R8G8B8A8_UNORM, 5, 3),
            ),
            ("a 3D texture", CUBE, [0, 0], &deep),
            ("faces not square", CUBE, [0, 0], &oblong),
            ("the clamp of a cube", CUBE, [0x3f80_0000, 0], &twelve),
            ("no cube", CUBE_ARRAY, [0, 0], &twelve),
            ("a cube past", CUBE_ARRAY, [7, 1], &twelve),
            // Six times as many are 6 in 32 bits.
            (
                "cubes past the numbers",
                CUBE_ARRAY,
                [0, 0x8000_0001],
                &twelve,
            ),
        ] {
            assert_eq!(of(dimension, [1, 2], named, desc), None, "{case}");
        }
        let cubes = shaped_view_desc(R8G8B8A8_UNORM, Shape::Layers, [0, 1], [0, 1]);
        let clamped = with(with(cubes, DIMENSION, CUBE_ARRAY), 0x20, 0x3f80_0000);
        assert_eq!(
            checked(&clamped, &twelve),
            None,
            "the clamp of an array of cubes"
        );
        // No unordered view is of a cube.
        let stored = shaped_unordered_desc(R8G8B8A8_UNORM, Shape::Layers, 0, [0, 6]);
        for dimension in [CUBE, CUBE_ARRAY] {
            let stored = with(stored.clone(), DIMENSION, dimension);
            assert_eq!(
                TextureView::unordered(RESOURCE, ADDRESS, &stored, &twelve),
                None
            );
        }
    }

    #[test]
    fn a_view_reads_the_fields_of_its_own_dimension() {
        // D3D12's numbers, and none of a buffer, a 1D array, a cube or a
        // multisampled texture.
        let taken: Vec<_> = (0..16).filter_map(|n| Some((n, shape_of(n)?))).collect();
        let [line, plane] = [(2, Shape::Line), (4, Shape::Plane)];
        let want = [line, plane, (5, Shape::Layers), (8, Shape::Volume)];
        assert_eq!(taken, want);
        let of = |shape, slices| shaped_desc(R8G8B8A8_UNORM, shape, slices, 3);
        let view = |shape| shaped_view_desc(R8G8B8A8_UNORM, shape, [0, 3], [0, 2]);
        for (shape, slices, refused) in [
            // The clamp of a 1D or 3D view lies where a 2D one's plane does.
            (Shape::Line, 1, &[(0x18, 0x3f80_0000)][..]),
            (Shape::Volume, 4, &[(0x18, 0x3f80_0000)]),
            // An array's plane and clamp, past its slices.
            (Shape::Layers, 2, &[(0x20, 1), (0x24, 0x3f80_0000)]),
        ] {
            let desc = of(shape, slices);
            let taken = checked(&view(shape), &desc);
            assert!(taken.is_some(), "{shape:?}");
            for &(at, value) in refused {
                let changed = with(view(shape), at, value);
                assert_eq!(checked(&changed, &desc), None, "{shape:?} +{at:#x}");
            }
            // What its dimension does not use is not read.
            if shape != Shape::Layers {
                let stale = (0x1c..0x28).step_by(4);
                let stale = stale.fold(view(shape), |view, at| with(view, at, 0xcccc_cccc));
                assert_eq!(checked(&stale, &desc), taken, "{shape:?}");
            }
        }
        // The stencil of R32G8X24 is plane 1 of an array too.
        let depth = texture_desc(19, 2, 1);
        for (format, plane, taken) in [(21, 0, true), (21, 1, false), (22, 0, false), (22, 1, true)]
        {
            let view = shaped_view_desc(format, Shape::Layers, [0, 1], [0, 2]);
            let view = with(view, in_srv::ARRAY_PLANE, plane);
            assert_eq!(checked(&view, &depth).is_some(), taken, "{format} {plane}");
        }
    }

    #[test]
    fn a_view_of_another_shape_than_its_resource_s_or_past_it_is_refused() {
        let shapes = [Shape::Line, Shape::Plane, Shape::Volume, Shape::Layers];
        for resource in shapes {
            let desc = shaped_desc(R8G8B8A8_UNORM, resource, 1, 1);
            for view in shapes {
                // A 2D texture is an array of one slice, and the other way.
                let flat = [resource, view].map(|s| matches!(s, Shape::Plane | Shape::Layers));
                let taken = resource == view || flat == [true, true];
                let read = shaped_view_desc(R8G8B8A8_UNORM, view, [0, 1], [0, 1]);
                let written = shaped_unordered_desc(R8G8B8A8_UNORM, view, 0, [0, 1]);
                let written = TextureView::unordered(RESOURCE, ADDRESS, &written, &desc);
                let made = [checked(&read, &desc), written].map(|made| made.is_some());
                assert_eq!(made, [taken; 2], "a {view:?} view of a {resource:?}");
            }
        }
        for (case, form) in [
            ("a 1D array", (Shape::Line, [0, 1], [0, 1], (2, 1))),
            ("no slice", (Shape::Layers, [0, 1], [1, 0], (4, 1))),
            ("a slice past", (Shape::Layers, [0, 1], [2, 3], (4, 1))),
            (
                "slices past the numbers",
                (Shape::Layers, [0, 1], [1, u32::MAX], (4, 1)),
            ),
            (
                "every slice",
                (Shape::Layers, [0, 1], [0, u32::MAX], (4, 1)),
            ),
            ("a level past", (Shape::Volume, [7, 1], [0, 1], (16, 0))),
            ("no level", (Shape::Volume, [0, 0], [0, 1], (16, 0))),
            // Past the T#'s 13 bits.
            ("too deep", (Shape::Volume, [0, 1], [0, 1], (0x2001, 1))),
            (
                "a slice too far",
                (Shape::Layers, [0, 1], [0x2000, 1], (0x2001, 1)),
            ),
        ] {
            assert_eq!(shaped(form).0, None, "{case}");
        }
        for form in [
            (Shape::Volume, [0, 1], [0, 1], (0x2000, 1)),
            (Shape::Layers, [0, 1], [0x1fff, 1], (0x2001, 1)),
        ] {
            assert!(shaped(form).0.is_some(), "{form:?} fits the T#");
        }
        // A 1D texture is one texel high, and no shape is multisampled.
        let line = shaped_desc(R8G8B8A8_UNORM, Shape::Line, 1, 1);
        let view = shaped_view_desc(R8G8B8A8_UNORM, Shape::Line, [0, 1], [0, 1]);
        let high = with(line, in_resource::HEIGHT_DEPTH_MIPS, 2);
        assert_eq!(checked(&view, &high), None);
        let samples = with(
            texture_desc(R8G8B8A8_UNORM, 2, 1),
            in_resource::SAMPLE_COUNT,
            4,
        );
        let view = shaped_view_desc(R8G8B8A8_UNORM, Shape::Layers, [0, 1], [0, 2]);
        assert_eq!(checked(&view, &samples), None);
    }

    #[test]
    fn an_unordered_view_of_each_shape_is_of_one_level_and_its_slices() {
        let unordered = |shape, mip, slices, of| {
            let view = shaped_unordered_desc(R8G8B8A8_UNORM, shape, mip, slices);
            let desc = shaped_desc(R8G8B8A8_UNORM, shape, of, 3);
            TextureView::unordered(RESOURCE, ADDRESS, &view, &desc)
        };
        for (shape, mip, slices, of) in [
            (Shape::Line, 2, [0, 1], 1),
            (Shape::Volume, 1, [0, 8], 16),
            // Halved past one slice, a level is one deep.
            (Shape::Volume, 2, [0, 1], 2),
            (Shape::Layers, 1, [2, 3], 6),
        ] {
            let made = unordered(shape, mip, slices, of).expect("a taken form");
            let (read, desc) = shaped((shape, [mip, 1], slices, (of, 3)));
            assert_eq!(Some(made), read, "as a view of that level");
            let host = HostView {
                shape,
                first_slice: slices[0],
                slices: slices[1],
                ..of_plane(R8G8B8A8_UNORM, mip, 1)
            };
            let d = description(&desc);
            assert_eq!(stored(made.texture.words(), ADDRESS, &d), Ok(host));
            let (two, _) = shaped((shape, [0, 2], [0, 1], (of, 3)));
            let two = stored(two.unwrap().texture.words(), ADDRESS, &d);
            assert_eq!(two, Err(SampleMismatch::Levels), "{shape:?}");
        }
        for (case, refused) in [
            // A T# names no part of a 3D texture's depth; the depth is the
            // level's own.
            ("z 1 on", unordered(Shape::Volume, 1, [1, 7], 16)),
            ("z 1, too many", unordered(Shape::Volume, 1, [1, 8], 16)),
            ("fewer", unordered(Shape::Volume, 1, [0, 7], 16)),
            ("level 0's", unordered(Shape::Volume, 1, [0, 16], 16)),
            ("all", unordered(Shape::Volume, 1, [0, u32::MAX], 16)),
            ("no slice", unordered(Shape::Layers, 0, [0, 0], 6)),
            ("past", unordered(Shape::Layers, 0, [4, 3], 6)),
            ("every", unordered(Shape::Layers, 0, [0, u32::MAX], 6)),
            ("a level past", unordered(Shape::Layers, 3, [0, 6], 6)),
        ] {
            assert_eq!(refused, None, "{case}");
        }
        // An array's plane lies past its slices.
        let desc = texture_desc(R8G8B8A8_UNORM, 6, 1);
        let view = shaped_unordered_desc(R8G8B8A8_UNORM, Shape::Layers, 0, [0, 6]);
        let of_plane_1 = with(view, 0x14, 1);
        let made = TextureView::unordered(RESOURCE, ADDRESS, &of_plane_1, &desc);
        assert_eq!(made, None);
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
            // A buffer, an array of no slices, a 3D texture, and a cube and
            // an array of none over one slice.
            (DIMENSION, 1),
            (DIMENSION, 5),
            (DIMENSION, 8),
            (DIMENSION, 9),
            (DIMENSION, 10),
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
            (in_resource::SAMPLE_COUNT, 4),
            (in_resource::FORMAT, 95),
            (in_resource::WIDTH, 1 << 14 | 1),
        ] {
            let changed = with(desc.clone(), at, value);
            assert_eq!(made(&view, &changed), None, "+{at:#x}={value:#x}");
        }
        assert_eq!(made(&view, &desc[..RESOURCE_DESC_BYTES - 1]), None);
        // The other shapes a resource object may be viewed as.
        for shape in [Shape::Line, Shape::Volume] {
            let desc = shaped_desc(R8G8B8A8_UNORM, shape, 1, 1);
            let over = shaped_view_desc(R8G8B8A8_UNORM, shape, [0, 1], [0, 1]);
            assert!(checked(&over, &desc).is_some(), "{shape:?}");
            assert_eq!(
                made(&at_address(over.clone(), ADDRESS), &desc),
                None,
                "{shape:?}"
            );
        }
    }

    #[test]
    fn slices_and_cubes_are_viewed_at_an_address_as_over_a_resource() {
        let array = texture_desc(R8G8B8A8_UNORM, 12, 2);
        let slices = |dimension, first, count| {
            let view = shaped_view_desc(R8G8B8A8_UNORM, Shape::Layers, [0, 2], [first, count]);
            with(view, DIMENSION, dimension)
        };
        for (over, layers, cube) in [
            // A 2D view of an array is of its first slice.
            (texture_view_desc(R8G8B8A8_UNORM), (0, 1), false),
            (slices(5, 0, 12), (0, 12), false),
            (slices(5, 3, 2), (3, 5), false),
            (slices(9, 0, 0), (0, 6), true),
            (slices(10, 6, 1), (6, 12), true),
        ] {
            let made =
                TextureView::at_address(&array, &at_address(over.clone(), ADDRESS)).expect("taken");
            let t = made.texture;
            assert_eq!((t.base_layer, t.depth), layers);
            assert_eq!(t.kind == IMG_CUBE, cube);
            assert_eq!(Some(t), checked(&over, &array).map(|over| over.texture));
        }
        // Past the last slice; and a plane and a clamp, an array's in the
        // union's last two dwords.
        let whole = slices(5, 0, 12);
        for over in [
            slices(5, 0, 13),
            slices(10, 1, 2),
            with(whole.clone(), 0x20, 1),
            with(whole, 0x24, 1.0f32.to_bits()),
        ] {
            assert_eq!(
                TextureView::at_address(&array, &at_address(over.clone(), ADDRESS)),
                None
            );
        }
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
    fn a_t_sharp_of_another_shape_or_past_the_slices_is_not_one_of_the_texture() {
        let (array, of_array) = shaped((Shape::Layers, [0, 1], [1, 2], (4, 1)));
        let (volume, of_volume) = shaped((Shape::Volume, [0, 1], [0, 1], (4, 1)));
        let [array, volume] = [array, volume].map(|made| made.unwrap().texture);
        let [of_array, of_volume] = [of_array, of_volume].map(|desc| description(&desc));
        let read = |t: Texture, d: &Description| sampled(t.words(), ADDRESS, d);
        assert!(read(array, &of_array).is_ok() && read(volume, &of_volume).is_ok());
        let wrong = Err(SampleMismatch::Texture);
        // The T# of the one texture over the other.
        assert_eq!(read(array, &of_volume), wrong);
        assert_eq!(read(volume, &of_array), wrong);
        let layers = |base_layer, depth| Texture {
            base_layer,
            depth,
            ..array
        };
        let plane = |base_layer, depth| Texture {
            kind: Shape::Plane.kind(),
            ..layers(base_layer, depth)
        };
        // A slice past the array, and a first slice past the last.
        assert_eq!(read(layers(1, 5), &of_array), wrong);
        assert_eq!(read(layers(3, 3), &of_array), wrong);
        assert!(read(layers(3, 4), &of_array).is_ok(), "the last slice");
        // A 3D T# names its texture's whole depth, and a 2D one no slice: the
        // host writes no such words for either.
        for t in [
            Texture { depth: 3, ..volume },
            Texture {
                base_layer: 1,
                ..volume
            },
            plane(0, 2),
            plane(1, 1),
        ] {
            let of = [&of_array, &of_volume].map(|d| read(t, d));
            assert_eq!(of, [wrong; 2], "{t:?}");
        }
        assert!(read(plane(0, 1), &of_array).is_ok());
        // A type the host writes none of: a 1D array.
        let lines = Texture { kind: 12, ..array };
        assert_eq!(read(lines, &of_array), wrong);
    }

    #[test]
    fn a_sampled_t_sharp_must_be_the_one_the_host_wrote() {
        let (view, desc) = plain();
        let words = checked(&view, &desc).unwrap().texture.words();
        let d = description(&desc);
        let host = of_plane(R8G8B8A8_UNORM, 0, 1);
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
