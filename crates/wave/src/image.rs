//! Image accesses: `image_sample`, `image_sample_b`, `image_sample_l`,
//! `image_sample_lz`, `image_sample_c_lz`, `image_gather4_lz`,
//! `image_gather4_lz_o`, `image_load`, `image_load_mip`, `image_store` and nine
//! `image_atomic_*` (the image sample plan's PR 2 and its second amendment;
//! docs/shader-draw-form.md §12.4 steps 84, 98, 102, 107, 110, 114 and 120),
//! their address VGPRs in a run or each named (NSA). The image is a 2D one or a
//! 2D array; every access but the compare and the gathers runs for a 1D and a
//! 3D image too ([`Shape`]). The size query, `image_get_resinfo`, is of a 2D
//! one alone.
//!
//! An image sample names an eight-dword image descriptor (T#) and a
//! four-dword sampler (S#) in SGPRs. Their fields, by the register layout
//! AMD published for gfx10.3 (`SQ_IMG_RSRC_WORD0..7` and
//! `SQ_IMG_SAMP_WORD0..3`, as Mesa's `src/amd/registers/gfx10-rsrc.json`
//! gives them; the values they take as Mesa's `gfx9.json` names them for
//! the same registers): see [`Texture`] and [`Sampler`]. The T#'s width,
//! height and depth hold the size less one, an array's depth its last layer,
//! and its base address the address shifted right by 8, as Mesa's RADV
//! writes them.
//!
//! The wave does not read texels from memory: it is given each image
//! level the host binds ([`Image`]), its texels already as single floats,
//! for exactly the T# words it was bound for, and an access finds its own
//! by those. So no tiling or texel format is modelled; a format only has to
//! be one the table knows ([`KNOWN_FORMATS`]).
//!
//! An `image_sample` takes its level of detail and its anisotropic taps
//! from the screen derivatives of its lane's coordinates, its footprint, by
//! the D3D11.3 functional spec's rules (§7.18.10 and §7.18.11;
//! [`Reads::chosen`]). Through a T# of one level (`BASE_LEVEL ==
//! LAST_LEVEL`) and an S# of anisotropy ratio 1x ([`Sampler::aniso_ratio`]),
//! or one that takes its anisotropy off for one level (`ANISO_OVERRIDE`, by
//! the RDNA 2 ISA guide's S# table), neither has anything to choose, so no
//! footprint is looked at: with one level any mip blend mixes its result
//! with itself. The magnification and the minification filter must be of one
//! kind, point or bilinear (`SQ_TEX_XY_FILTER_BILINEAR` and
//! `_ANISO_BILINEAR` are both bilinear taps), and with a ratio above 1x both
//! or neither anisotropic. D3D leaves a host room in all of this and the
//! console's own rules are not established: how it rounds a level, how many
//! taps it takes and where, and what the S#'s `PERF_MIP` and
//! `MIP_POINT_PRECLAMP` change, which are not looked at. So a draw or
//! dispatch given an image an `image_sample` reads is counted
//! (`Hatch::SampleFootprintAssumed`).
//!
//! The footprint comes from the quad's lanes where the wave holds them all
//! (coarse differences, helper lanes included); else, where the wave was
//! given its barycentrics' screen derivatives
//! ([`Wave64::give_barycentric_derivatives`]) and each coordinate is the
//! result of a `v_interp_p1_f32` then `v_interp_p2_f32` of one attribute
//! channel on those barycentrics ([`crate::input::Tag`]), from the analytic
//! gradient `P10 * dI + P20 * dJ` ([`derivative`]): a coordinate linear in
//! I and J has exactly that gradient, which the console's quad differences
//! measure up to the rounding of the values differenced. Anything else
//! would take the level of detail from the quad's other lanes
//! ([`launch::LOD_FROM_QUAD`]).
//!
//! Wrap or clamp-to-last-texel addressing. Point: texel
//! `x = clamp(floor(u * width), 0, width - 1)`, or with wrap
//! `floor(u * width)` modulo the width, in single floats; `y` likewise.
//! Bilinear: [`bilinear_taps`] along each axis, then [`bilinear`]. Those
//! are the one filter definition the lowering writes too. A 1D image has x
//! alone. A 3D one has z too, filtered as x and y are: two slices by
//! [`bilinear_taps`], each blended across first; the S#'s `PERF_Z`, which has
//! a z close to a slice snap to it, is not looked at. An array's layer is the
//! third coordinate itself, rounded, and never blended ([`layer`]): D3D's
//! rule, not checked on the console. How the console snaps a coordinate to
//! its sub-texel grid and rounds its weights is not established, so a
//! shader holding a sample is counted as approximate by the lowering.
//!
//! A cube map's T# ([`IMG_CUBE`]) is read as the 2D array of its faces, by an
//! instruction that names an array: a load by the layer `6 * cube + face`, a
//! sample by `8 * cube + face` and an x and a y from 1.0 to 2.0 across the face
//! ([`on_face`]; the RDNA 2 ISA guide's tables 42 and 43 and AMD's article on
//! cubes, CREDITS.md). That a cube's T# is read so by an instruction of that
//! shape is in no document, so a sample at anything else is refused
//! ([`CUBE_COORDINATE`]). Past a face's edge the texel at the edge is taken,
//! as the S#'s `DISABLE_CUBE_WRAP` asks for; without it the console blends with
//! the next face, which the count of the access as approximate covers.
//!
//! `image_load`, `image_sample_lz` and `image_gather4_lz` read the T#'s
//! base level, however many follow it: the RDNA 2 ISA guide has a load
//! read the largest level of the view, which its T# table names the base
//! level, and `_LZ` force level 0, which its S# table counts from the base
//! level. Of several levels an S# may still have level 0 be another: it is
//! raised to `MIN_LOD`, and D3D biases a given level too (the spec's
//! §7.18.11), so an S# with one of [`LEVEL_MOVED`] set is then refused.
//! Nothing else of it moves the level: `MAX_LOD` has no sign, so it never
//! lowers one of 0, and at 0 exactly each mip filter takes the base level
//! alone (none always does, point rounds to it, linear gives the next level
//! no weight: §7.18.10). The T#'s own `MIN_LOD` is 0 in every T# the host
//! gives an image for.
//!
//! `image_sample_lz` samples at level of detail 0. An anisotropic S# then
//! takes one tap, as one at a given level does (the D3D11.3 spec's
//! §7.18.11), so no footprint is looked at.
//!
//! `image_sample_l` samples at the level of detail its last address VGPR
//! gives, one tap too, and `image_sample_b` as `image_sample` with the bias
//! its first one gives added to the level (the RDNA 2 ISA guide's §8.2.4 and
//! §8.2.5 place them). The S#'s own bias and limits hold for both, and its
//! mip filter picks the levels ([`Reads::at_level`]). Of an image of one
//! level neither is looked at. A level or a bias is rounded to the steps a
//! level has ([`given_level`]), which is not established either, so both
//! count as an `image_sample` does.
//!
//! `image_sample_c_lz` samples as `image_sample_lz` does, but of each texel it
//! takes 1.0 or 0.0: whether the S#'s `DEPTH_COMPARE_FUNC` holds of its first
//! address VGPR, the reference, and the texel's red channel ([`compared`]). It
//! gives that one channel. The compare is D3D's (the D3D11.3 spec's §22.4.19):
//! of the reference as the image's format would hold it, so it runs for the
//! formats of a depth buffer alone ([`COMPARED_FORMATS`]). That the console
//! rounds the reference so is not checked on hardware.
//!
//! `image_gather4_lz` gives one channel, the one its dmask names after the
//! T#'s selects, of the four texels [`bilinear_taps`] names, unblended: to
//! its data VGPRs the lower left, lower right, upper right, then upper left
//! one (the spec's §22.4.2; v grows downwards). The S#'s filter is not
//! looked at. `image_gather4_lz_o` takes the texels so many over that its first
//! address VGPR names ([`offsets`]), each then wrapped or held to the edge: D3D
//! adds an offset before its address modes (the spec's §22.4.15).
//!
//! `image_load` and `image_store` take their coordinates as unsigned texel
//! numbers, and no S#. Past the image's edge, or its last layer, a load reads
//! 0 in every channel, before the T#'s selects, and a store writes nothing (the spec's
//! §22.4.6 and §22.4.9). The RDNA 2 ISA guide gives neither; that the
//! console does what D3D asks is assumed, not checked on hardware. A store
//! writes a whole texel: the channels its dmask names from its data VGPRs
//! in turn and 0 to the others (the guide's table 41), each made what the
//! format holds of it ([`Kept::stored`]). Like a buffer store it runs in
//! a wave given writable memory ([`store::READ_ONLY`]), and in a pixel's for
//! the pixels the draw covers ([`launch::HELPER_STORE`]); its lanes write in
//! ascending order, and an instruction whose lanes meet at a texel is
//! counted in [`Wave64::lane_order_chosen`]. Only the image the wave was
//! given for the T# changes, not the memory it may lie in.
//!
//! A texel of an integer format ([`INTEGER_FORMATS`]) is loaded, and one of a
//! single channel stored, as the whole numbers it holds, `SQ_SEL_1` giving 1
//! of it, and is not sampled, which D3D has no rule for. A number past what the format holds is stored
//! as the largest it does (the spec's §3.2.3.13).
//!
//! An `image_atomic_*` works on the one number of a 32_UINT texel, the
//! format D3D asks for, as the buffer atomic of its name does on a dword
//! ([`store::Atomic`]), lane by lane in ascending order; with `glc` its data
//! VGPR gets the number as it was. Past the image's edge it writes nothing
//! (the spec's §22.17.19 on), and one that returns is refused there
//! ([`store::ATOMIC_RETURN`]): D3D leaves what it gives undefined. In a
//! pixel's wave one that returns is refused wherever it lands
//! ([`store::PIXEL_RETURN`]).
//!
//! `image_load_mip` loads from the level its last address VGPR gives (the
//! guide's table 42), counted from the T#'s base level as Mesa has it do
//! (CREDITS.md), and 0 from one past the last as from past an edge.
//!
//! Coordinates may be of 16 bits, two to a VGPR (`A16`, the guide's table
//! 41): unsigned texel numbers of a load or a store, half floats of a sample,
//! each the single float it is. Its footprint is the difference of those.
//!
//! The footprint of a 1D image is of u alone and that of a 3D one of u, v and
//! w, by the same isotropic rule (the D3D11.3 spec's §7.18.11); through an
//! anisotropic S# neither is run.
//!
//! A read may give results of 16 bits, two to a VGPR, the first in its low half
//! (`D16`, the guide's table 41). Each is what the one of 32 bits gives, a
//! texel of single floats rounded toward zero, another format's to the nearest
//! half float, and a whole number held to 16 bits, as Mesa has a texture read
//! do (CREDITS.md). The guide says none of the three, and the count of the
//! access as approximate covers them. The typed buffer loads (the `memory`
//! module) differ for two values of a 16-bit normalized channel, 65455 and
//! 65519: there the half float of 32 bits' result is one above that of the
//! texel.
//!
//! `image_get_resinfo` reads no image, only the T# ([`ImageSize`]).
//!
//! A view of no resource, a null descriptor of Direct3D's, is a T# the host
//! makes ([`Shape::null`]) over one texel of zeros, so a load, a sample and a
//! gather of each texel it may name are the 0 the D3D11.3 spec asks for in
//! every channel (§22.4.6, §22.4.15 to §22.4.18 and §7.18.17). A store
//! through it writes nothing, as Microsoft's `CreateUnorderedAccessView` page
//! has it, and its size is 0, its levels too (§22.4.14). An atomic through it
//! is refused, its format not being 32_UINT. The spec has no rule for the
//! value one returns; refusing one that returns none is stricter than that
//! page, which has its write discarded. So is refusing a compare, for its
//! format too: the spec gives 0, and no program is seen to do one.
//!
//! Assumed gathers: `image_gather4_l` and `image_gather4_l_o` of a 2D image,
//! channel x only (dmask 0x1), run in a wave given an assumed result
//! ([`Wave64::gather_assumed`]): each of the four texels gathered is that
//! value, and no image is read ([`ImageGather`]). A cull program gathers
//! from a depth pyramid this way; with no pyramid replayed yet, a compute
//! wave is given [`FAR_DEPTH`], as if the pyramid hid nothing.

use crate::access::first_sgpr;
use crate::export::half_to_single;
use crate::fetch::UNORM8_MAX;
use crate::input::{Param, Tag};
use crate::memory::{registers, D16_VALUES};
use crate::store::Atomic;
use crate::vector::half_rounded;
use crate::{float, launch, store, Refusal, Wave64, LANES, QUAD_LANES};
use anaconda_rdna::layout::Bits;
use anaconda_rdna::{Instruction, Modifiers, Operand, Value};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

/// What the interpreter gives an image instruction it does not run: another
/// opcode than [`ImageOp`]'s, [`ImageSize`]'s and the two assumed gathers', a
/// shape [`ImageAccess::of`] or [`ImageSize::of`] does not run it for, an
/// empty dmask, a gather's dmask of several channels, 16-bit addresses with a
/// level, a bias or a reference beside them, 16-bit data to write, a status
/// dword, unnormalized coordinates with a sampler or normalized ones without,
/// a 128-bit resource, a cache modifier, or operands of another shape.
pub const FORM: Refusal = Refusal::Unestablished(
    "an image instruction other than a sample (biased, at a given level or at level zero too), a level-zero compare or gather, a load (of a given level too), a store, an atomic or a size query, or a shape, channels or a flag that one is not run with",
);
/// What it gives an access through a T# that is not an image of the shape the
/// instruction names and of a known format, whose channel selects name a
/// reserved select, or whose last level or layer comes before its first; a
/// sample through one of an integer format; a compare through one of another
/// format than [`COMPARED_FORMATS`], or whose first select is not x; and an
/// atomic through one of another than [`FORMAT_32_UINT`].
pub const TEXTURE_FORM: Refusal = Refusal::Unestablished(
    "an image descriptor other than an image of the instruction's shape and a known format with named channel selects and its levels and layers in order",
);
/// What it gives a sample through an S# other than point or bilinear
/// filtering with wrap or clamp-to-last-texel addressing: unnormalized
/// coordinates, a depth compare but for an `image_sample_c_lz`, a min or max
/// reduction, truncated
/// coordinates, degamma, an anisotropy threshold or bias, another clamp
/// or another filter, or of a 3D image one along z that is not that of x and
/// y; an anisotropic one for a sample by the footprint of a 1D or 3D image;
/// and a level-zero read of several levels through one
/// that moves the level ([`LEVEL_MOVED`]), or a sample that picks among
/// several ([`ImageOp::samples_levels`]) through one with a second bias or an
/// unnamed mip filter.
pub const SAMPLER_FORM: Refusal = Refusal::Unestablished(
    "a sampler other than point or bilinear filtering with wrap or clamp-to-last-texel addressing, or one whose choice among several levels is not run",
);
/// What it gives an `image_store` or an atomic through a T# of more than one
/// level.
// shortcut: one level, as every image the host binds to store to has; store
// to the base level of several (`image_store`'s entry in the ISA guide) when
// a program is seen to.
pub const LEVELS: Refusal =
    Refusal::Unestablished("an image store or atomic to an image of more than one level");
/// What it gives a sample, a compare or a gather through a cube map's T# at
/// coordinates that are on no face of it ([`on_face`]).
pub const CUBE_COORDINATE: Refusal =
    Refusal::Unestablished("a sample of a cube map at coordinates on none of its faces");
/// What it gives an access with a lane active when the wave holds no
/// image for the T# words named, or one whose sides are not those of the
/// T#'s level.
pub const NOT_GIVEN: Refusal =
    Refusal::Unestablished("an image access to an image the wave was not given");
/// What it gives an image gather with a lane active in a wave given no
/// assumed result ([`Wave64::gather_assumed`]): a draw's or a mesh
/// pass's wave.
pub const GATHER_NOT_GIVEN: Refusal =
    Refusal::Unestablished("an image gather in a wave given no assumed result");

/// The bits of +0.0: the far plane of a reversed depth range (near 1.0,
/// far 0.0), what a cleared reversed depth target holds and what the
/// border of a clamp-to-border sampler gives. Every texel a compute
/// wave's gather reads is assumed to hold it, as if the depth pyramid a
/// cull program tests against hid nothing: a box is then culled only by
/// the program's own rules. +0.0, not -0.0: a min of zeros of both signs
/// is refused (`float::SIGNED_ZERO`), and a cull program folds the
/// gathered texels with the +0.0 and 1.0 it already holds.
pub const FAR_DEPTH: u32 = 0;
/// The texels a gather writes, one VGPR each: the 2 by 2 footprint.
pub const GATHER_TEXELS: u8 = 4;

/// What an image access does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageOp {
    /// `image_sample`: filters at the level of detail its lanes' footprint
    /// asks for.
    Sample,
    /// `image_sample_b`: the same, with a bias added to that level.
    SampleBias,
    /// `image_sample_l`: filters at the level of detail each lane gives.
    SampleLevel,
    /// `image_sample_lz`: filters at level 0.
    SampleZero,
    /// `image_sample_c_lz`: the same, of each texel's depth compare.
    CompareZero,
    /// `image_gather4_lz`, `image_gather4_lz_o`: one channel of the four
    /// texels round the coordinates.
    GatherZero,
    /// `image_load`: the texel the integer coordinates name.
    Load,
    /// `image_load_mip`: the same, of the level each lane gives.
    LoadLevel,
    /// `image_store`: writes that texel.
    Store,
    /// An `image_atomic_*`: runs the atomic on that texel.
    Atomic(Atomic),
}

impl ImageOp {
    /// Whether it reads through an S#, at normalized coordinates.
    pub fn samples(self) -> bool {
        !self.writes() && !matches!(self, ImageOp::Load | ImageOp::LoadLevel)
    }

    /// Whether it writes its image.
    pub fn writes(self) -> bool {
        matches!(self, ImageOp::Store | ImageOp::Atomic(_))
    }

    /// Whether its lanes' footprint chooses its level of detail and taps.
    pub fn derives(self) -> bool {
        matches!(self, ImageOp::Sample | ImageOp::SampleBias)
    }

    /// Whether it is a sample that picks among the levels of an image of
    /// several.
    pub fn samples_levels(self) -> bool {
        self.derives() || self == ImageOp::SampleLevel
    }

    /// Whether it may read any level of an image of several, which the others
    /// read the base level of.
    pub fn takes_levels(self) -> bool {
        self.samples_levels() || self == ImageOp::LoadLevel
    }
}

/// The accesses run.
// shortcut: no signed minimum or maximum, which D3D runs on an image declared
// of signed numbers, and no count up or down; add them when a shader has one.
const OPS: [(&str, ImageOp); 19] = [
    ("image_sample", ImageOp::Sample),
    ("image_sample_b", ImageOp::SampleBias),
    ("image_sample_l", ImageOp::SampleLevel),
    ("image_sample_lz", ImageOp::SampleZero),
    ("image_sample_c_lz", ImageOp::CompareZero),
    ("image_gather4_lz", ImageOp::GatherZero),
    (GATHER_OFFSET, ImageOp::GatherZero),
    ("image_load", ImageOp::Load),
    ("image_load_mip", ImageOp::LoadLevel),
    ("image_store", ImageOp::Store),
    ("image_atomic_swap", ImageOp::Atomic(Atomic::Swap)),
    ("image_atomic_cmpswap", ImageOp::Atomic(Atomic::CmpSwap)),
    ("image_atomic_add", ImageOp::Atomic(Atomic::Add)),
    ("image_atomic_sub", ImageOp::Atomic(Atomic::Sub)),
    ("image_atomic_umin", ImageOp::Atomic(Atomic::Umin)),
    ("image_atomic_umax", ImageOp::Atomic(Atomic::Umax)),
    ("image_atomic_and", ImageOp::Atomic(Atomic::And)),
    ("image_atomic_or", ImageOp::Atomic(Atomic::Or)),
    ("image_atomic_xor", ImageOp::Atomic(Atomic::Xor)),
];
/// The one access run whose texels an offset moves.
const GATHER_OFFSET: &str = "image_gather4_lz_o";
/// The gathers run, each with its address VGPRs: u, v and the level;
/// the packed offset, then those.
const GATHERS: [(&str, u8); 2] = [("image_gather4_l", 3), ("image_gather4_l_o", 4)];
/// The one channel a gather is run for: x.
const GATHER_DMASK: u8 = 1;
/// The one channel a compare gives.
const COMPARE_DMASK: u8 = 1;

/// How an image's texels are placed, and so the coordinates an access names
/// one by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Shape {
    /// 1D: x.
    Line,
    /// 2D: x and y.
    #[default]
    Plane,
    /// 3D: x, y and z. Its depth is halved each level, as its other sides.
    Volume,
    /// A 2D array: x, y and the layer. Each level has every layer.
    Layers,
}

impl Shape {
    /// Each shape run, by the instruction's dim field (`SQ_RSRC_IMG_*` in its
    /// 3 bits) and the T#'s type (the same in 4).
    const ALL: [(Shape, u8, u32); 4] = [
        (Shape::Line, 0, 8),
        (Shape::Plane, 1, IMG_2D),
        (Shape::Volume, 2, 10),
        (Shape::Layers, 5, 13),
    ];

    /// The shape an instruction's dim field `dim` names.
    pub fn of_dim(dim: u8) -> Option<Shape> {
        let named = Shape::ALL.iter().find(|(_, of, _)| *of == dim);
        named.map(|(shape, ..)| *shape)
    }

    /// The shape a T# of type `kind` has.
    pub fn of_kind(kind: u32) -> Option<Shape> {
        let named = Shape::ALL.iter().find(|(.., of)| *of == kind);
        named.map(|(shape, ..)| *shape)
    }

    /// The type of a T# of this shape.
    pub fn kind(self) -> u32 {
        Shape::ALL[self as usize].2
    }

    /// The T# the host makes for a view of no resource of this shape: one
    /// texel at address 0, its channels as they are, and [`NULL_MARK`], so
    /// that no T# of a title's is it, one at address 0 included.
    pub fn null(self) -> [u32; 8] {
        let mut words = Texture {
            base: 0,
            format: FORMAT_8_8_8_8_UNORM,
            width: 1,
            height: 1,
            depth: 1,
            base_layer: 0,
            dst_sel: [SEL_X, SEL_X + 1, SEL_X + 2, SEL_W],
            base_level: 0,
            last_level: 0,
            sw_mode: 0,
            kind: self.kind(),
        }
        .words();
        let [.., mark] = &mut words;
        *mark = NULL_MARK;
        words
    }

    /// How many coordinates an access names a texel by.
    pub fn coordinates(self) -> usize {
        match self {
            Shape::Line => 1,
            Shape::Plane => 2,
            Shape::Volume | Shape::Layers => 3,
        }
    }

    /// How many of those a footprint is of: all but an array's layer.
    pub fn axes(self) -> usize {
        match self {
            Shape::Layers => 2,
            _ => self.coordinates(),
        }
    }
}

/// The last dword of each [`Shape::null`]: the address of compression data,
/// which a T# that says it has none gives no meaning to.
const NULL_MARK: u32 = u32::from_le_bytes(*b"ANUL");

/// The shape of the view of no resource that T# `words` are of
/// ([`Shape::null`]), told by all of them; `None` for every other T#.
pub fn null_shape(words: [u32; 8]) -> Option<Shape> {
    let shape = Texture::of(words).shape();
    shape.filter(|shape| shape.null() == words)
}

/// SGPRs a T# takes.
pub const TEXTURE_SGPRS: u8 = 8;
/// SGPRs an S# takes.
const SAMPLER_SGPRS: u8 = 4;
/// The axes of a slice: across, then down.
const PLANE_AXES: usize = 2;
/// Most coordinates an access names a texel by.
pub const MOST_COORDINATES: usize = 3;
/// Channels of a texel and of a result.
pub const CHANNELS: usize = 4;

/// A descriptor field: its dword and its bits there.
pub type Field = (usize, Bits);

/// The value of `field` in descriptor `words`.
fn get(words: &[u32], (word, bits): Field) -> u32 {
    bits.get(words[word])
}

// The T# fields (`SQ_IMG_RSRC_WORD*`, gfx10.3).
/// `BASE_ADDRESS`: the address's bits 39:8.
const BASE_ADDRESS: Field = (0, Bits::at(0, 32));
/// `BASE_ADDRESS_HI`: the address's bits 47:40.
const BASE_ADDRESS_HI: Field = (1, Bits::at(0, 8));
/// The bits `BASE_ADDRESS` drops from the address.
const BASE_ADDRESS_SHIFT: u32 = 8;
/// `FORMAT`; the lowering of a load and a store reads it too.
pub const FORMAT: Field = (1, Bits::at(20, 9));
/// The low bits of the width less one; the lowering of an image's size reads
/// these, [`WIDTH_HI`], [`HEIGHT`] and [`TYPE`] too.
pub const WIDTH_LO: Field = (1, Bits::at(30, 2));
/// The high bits of the width less one, above [`WIDTH_LO`].
pub const WIDTH_HI: Field = (2, Bits::at(0, 12));
/// The height less one.
pub const HEIGHT: Field = (2, Bits::at(14, 14));
/// `DST_SEL_X`, `_Y`, `_Z` and `_W`; the lowering of a compare reads the
/// first.
pub const DST_SEL: [Field; CHANNELS] = [
    (3, Bits::at(0, 3)),
    (3, Bits::at(3, 3)),
    (3, Bits::at(6, 3)),
    (3, Bits::at(9, 3)),
];
/// `BASE_LEVEL`; the lowering reads it and [`LAST_LEVEL`] too.
pub const BASE_LEVEL: Field = (3, Bits::at(12, 4));
/// `LAST_LEVEL`, in the dword [`BASE_LEVEL`] is in.
pub const LAST_LEVEL: Field = (BASE_LEVEL.0, Bits::at(16, 4));
const SW_MODE: Field = (3, Bits::at(20, 5));
/// `TYPE` (`SQ_RSRC_IMG_*`).
pub const TYPE: Field = (3, Bits::at(28, 4));
/// `DEPTH`: the slices of level 0 of a 3D image less one, or the last layer
/// of an array.
pub const DEPTH: Field = (4, Bits::at(0, 13));
/// `BASE_ARRAY`: the first layer of an array.
pub const BASE_ARRAY: Field = (4, Bits::at(16, 13));

// The S# fields (`SQ_IMG_SAMP_WORD*`, gfx10.3). The lowering tests the
// public ones too.
/// `CLAMP_X`, `CLAMP_Y` and `CLAMP_Z`.
pub const CLAMP: [Field; MOST_COORDINATES] = [
    (0, Bits::at(0, 3)),
    (0, Bits::at(3, 3)),
    (0, Bits::at(6, 3)),
];
/// `MAX_ANISO_RATIO`.
pub const MAX_ANISO_RATIO: Field = (0, Bits::at(9, 3));
/// `DEPTH_COMPARE_FUNC`.
pub const DEPTH_COMPARE_FUNC: Field = (0, Bits::at(12, 3));
const FORCE_UNNORMALIZED: Field = (0, Bits::bit(15));
const ANISO_THRESHOLD: Field = (0, Bits::at(16, 3));
const MC_COORD_TRUNC: Field = (0, Bits::bit(19));
const FORCE_DEGAMMA: Field = (0, Bits::bit(20));
const ANISO_BIAS: Field = (0, Bits::at(21, 6));
const TRUNC_COORD: Field = (0, Bits::bit(27));
const FILTER_MODE: Field = (0, Bits::at(29, 2));
/// `MIN_LOD`, in 256ths of a level.
pub const MIN_LOD: Field = (1, Bits::at(0, 12));
/// `MAX_LOD`, as [`MIN_LOD`].
pub const MAX_LOD: Field = (1, Bits::at(12, 12));
/// `LOD_BIAS`, in signed 256ths of a level.
pub const LOD_BIAS: Field = (2, Bits::at(0, 14));
/// `LOD_BIAS_SEC`.
pub const LOD_BIAS_SEC: Field = (2, Bits::at(14, 6));
/// `XY_MAG_FILTER`.
pub const XY_MAG_FILTER: Field = (2, Bits::at(20, 2));
/// `XY_MIN_FILTER`.
pub const XY_MIN_FILTER: Field = (2, Bits::at(22, 2));
/// `Z_FILTER`: the filter along z of a 3D image.
pub const Z_FILTER: Field = (2, Bits::at(24, 2));
/// `MIP_FILTER`.
pub const MIP_FILTER: Field = (2, Bits::at(26, 2));
/// `ANISO_OVERRIDE`: no anisotropy through a T# of one level.
pub const ANISO_OVERRIDE: Field = (2, Bits::bit(29));
const BORDER_COLOR_TYPE: Field = (3, Bits::at(30, 2));
/// The bits of an S#'s first dword no sample is run with any of set
/// ([`Sampler::check`]), but for `DEPTH_COMPARE_FUNC`'s, which are an
/// `image_sample_c_lz`'s compare.
pub const SAMPLER_NOT_RUN: u32 = FORCE_UNNORMALIZED.1.mask()
    | DEPTH_COMPARE_FUNC.1.mask()
    | FILTER_MODE.1.mask()
    | TRUNC_COORD.1.mask()
    | MC_COORD_TRUNC.1.mask()
    | FORCE_DEGAMMA.1.mask()
    | ANISO_THRESHOLD.1.mask()
    | ANISO_BIAS.1.mask();
/// The dwords of an S#, each with its bits, that may have level of detail 0
/// be another level than the base level: `MIN_LOD`, `LOD_BIAS` and
/// `LOD_BIAS_SEC`.
pub const LEVEL_MOVED: [(usize, u32); 2] = [
    (MIN_LOD.0, MIN_LOD.1.mask()),
    (LOD_BIAS.0, LOD_BIAS.1.mask() | LOD_BIAS_SEC.1.mask()),
];

/// `SQ_RSRC_IMG_2D`.
pub const IMG_2D: u32 = 9;
/// `SQ_RSRC_IMG_CUBE`, the type of a cube map's T#: its layers are its faces.
pub const IMG_CUBE: u32 = 11;
/// The faces of a cube.
pub const CUBE_FACES: u32 = 6;
/// What a sample names the faces of one cube by: its place among them times
/// this, and the face.
pub const CUBE_STEP: u32 = 8;
/// `SQ_SEL_0`.
pub const SEL_0: u32 = 0;
/// `SQ_SEL_1`.
pub const SEL_1: u32 = 1;
/// `SQ_SEL_X`; `SQ_SEL_Y`, `_Z` and `_W` follow it.
pub const SEL_X: u32 = 4;
/// `SQ_SEL_W`.
const SEL_W: u32 = 7;
/// What `SQ_SEL_1` gives of a float or normalized format: 1.0.
const ONE: u32 = 0x3f80_0000;
/// `GFX10_FORMAT_8_8_8_8_UNORM`.
pub const FORMAT_8_8_8_8_UNORM: u32 = 56;
/// `GFX10_FORMAT_16_UNORM`.
pub const FORMAT_16_UNORM: u32 = 7;
/// The formats a depth compare is run through: those of a depth buffer's
/// views, 16_UNORM and 32_FLOAT.
pub const COMPARED_FORMATS: [u32; 2] = [FORMAT_16_UNORM, 22];
/// The image formats a sample is run through: the float and normalized
/// ones of the views served (`anaconda-memory`'s `list::shader_view`,
/// docs/shader-draw-form.md §12.4 step 83), by Mesa's `GFX10_FORMAT_*`
/// values. No store runs to the sRGB, the shared exponent and the block
/// ones ([`STORED_FORMATS`]).
pub const KNOWN_FORMATS: [u32; 24] = [
    1, // 8_UNORM
    FORMAT_16_UNORM,
    13, // 16_FLOAT
    14, // 8_8_UNORM
    22, // 32_FLOAT
    23, // 16_16_UNORM
    29, // 16_16_FLOAT
    36, // 10_11_11_FLOAT
    FORMAT_8_8_8_8_UNORM,
    64,  // 32_32_FLOAT
    71,  // 16_16_16_16_FLOAT
    77,  // 32_32_32_32_FLOAT
    130, // 8_8_8_8_SRGB
    132, // 5_9_9_9_FLOAT
    169, // BC1_UNORM
    170, // BC1_SRGB
    173, // BC3_UNORM
    174, // BC3_SRGB
    175, // BC4_UNORM
    176, // BC4_SNORM
    177, // BC5_UNORM
    178, // BC5_SNORM
    181, // BC7_UNORM
    182, // BC7_SRGB
];
/// `GFX10_FORMAT_32_UINT`, the one format an atomic is run through.
pub const FORMAT_32_UINT: u32 = 20;
/// `GFX10_FORMAT_8_8_8_8_UINT`.
pub const FORMAT_8_8_8_8_UINT: u32 = 60;
/// The integer formats a load is run through, those of the views served:
/// 8_UINT, 16_UINT and 32_UINT, each of one channel, which a store runs to
/// too, and one of four channels.
pub const INTEGER_FORMATS: [u32; 4] = [5, 11, FORMAT_32_UINT, FORMAT_8_8_8_8_UINT];
/// The formats of single floats among [`KNOWN_FORMATS`].
pub const SINGLE_FORMATS: [u32; 3] = [22, 64, 77];
/// `SQ_TEX_WRAP`.
pub const TEX_WRAP: u32 = 0;
/// `SQ_TEX_CLAMP_LAST_TEXEL`.
pub const TEX_CLAMP_LAST_TEXEL: u32 = 2;
/// `SQ_TEX_XY_FILTER_POINT`.
pub const XY_FILTER_POINT: u32 = 0;
/// `SQ_TEX_XY_FILTER_BILINEAR`.
pub const XY_FILTER_BILINEAR: u32 = 1;
/// `SQ_TEX_XY_FILTER_ANISO_BILINEAR`: bilinear taps, as many as the
/// footprint's anisotropy asks for, up to `MAX_ANISO_RATIO`.
pub const XY_FILTER_ANISO_BILINEAR: u32 = 3;
/// `SQ_TEX_Z_FILTER_POINT`: the slice z falls in. 0 is the filter of x and y.
pub const Z_FILTER_POINT: u32 = 1;
/// `SQ_TEX_Z_FILTER_LINEAR`: the two slices round it, blended.
pub const Z_FILTER_LINEAR: u32 = 2;
/// `SQ_TEX_MIP_FILTER_POINT`: the nearest level. 0 takes the base level
/// alone.
pub const MIP_FILTER_POINT: u32 = 1;
/// `SQ_TEX_MIP_FILTER_LINEAR`: the two nearest levels, blended.
pub const MIP_FILTER_LINEAR: u32 = 2;
/// The largest `MAX_ANISO_RATIO`, 16x.
pub const MOST_ANISO_RATIO: u32 = 4;
/// `SQ_TEX_DEPTH_COMPARE_NEVER`: no compare.
pub const DEPTH_COMPARE_NEVER: u32 = 0;
/// The bits of a `SQ_TEX_DEPTH_COMPARE_*`: each way the reference may stand to
/// the texel that passes. So `LESSEQUAL` is two of them, and `ALWAYS` all.
pub const DEPTH_COMPARE_LESS: u32 = 1;
/// The bit of an equal one.
pub const DEPTH_COMPARE_EQUAL: u32 = 2;
/// The bit of a greater one.
pub const DEPTH_COMPARE_GREATER: u32 = 4;
/// `SQ_IMG_FILTER_MODE_BLEND`: no min or max reduction.
const FILTER_MODE_BLEND: u32 = 0;

/// The image an access reads: the levels the host binds for the T# `t`, the
/// base level `width` by `height` texels and `depth` slices, each slice in
/// rows from the top, each texel's channels as single-float bits, or of one of
/// [`INTEGER_FORMATS`] as numbers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// The T# words it is bound for.
    pub t: [u32; 8],
    /// Texels in a row of the base level.
    pub width: u32,
    /// Its rows.
    pub height: u32,
    /// Its slices: along z of a 3D image, an array's layers, and 1 of the
    /// others.
    pub depth: u32,
    /// The texels, slice by slice and row by row: x, y, z and w channels.
    /// The base level's, then those of each level after it that the T# names,
    /// which only a sample that picks among them needs
    /// ([`ImageOp::takes_levels`]).
    /// Shared, so a wave cloned per lane does not copy them.
    pub texels: std::sync::Arc<[[u32; CHANNELS]]>,
}

/// A side of `size` texels `level` levels on: halved each level, and at
/// least 1.
fn side(size: u32, level: u32) -> u32 {
    (size >> level).max(1)
}

/// One level of an [`Image`].
struct Level<'a> {
    size: [u32; 3],
    texels: &'a [[u32; CHANNELS]],
    /// The depth compare to give in place of each texel's red channel.
    compare: Option<Compare>,
}

/// What [`compared`] compares a texel with, and how.
#[derive(Clone, Copy)]
struct Compare {
    func: u32,
    format: u32,
    reference: u32,
}

impl Level<'_> {
    /// The texel at `place`, inside the level.
    fn texel(&self, place: Place) -> [u32; CHANNELS] {
        let texel = self.texels[at(place, self.size)];
        match self.compare {
            Some(of) => [
                compared(of.func, of.format, of.reference, texel[0]),
                0,
                0,
                0,
            ],
            None => texel,
        }
    }
}

/// A texel's place in an image: x, y, and z or the layer, each 0 where the
/// image has none; or the single-float bits of a sample's coordinates.
type Place = [u32; MOST_COORDINATES];

/// The number of the texel at `place`, inside a level of `size` texels.
fn at([x, y, z]: Place, [width, height, _]: [u32; 3]) -> usize {
    ((z * height + y) * width + x) as usize
}

/// Whether `place` is inside a level of `size` texels.
fn inside(place: Place, size: [u32; 3]) -> bool {
    place.iter().zip(size).all(|(at, size)| *at < size)
}

impl Image {
    /// Its shape, by its T#.
    fn shape(&self) -> Shape {
        // Of a type not run no access gets as far as its texels.
        Texture::of(self.t).shape().unwrap_or_default()
    }

    /// The size of its level `level`, counted from the base level.
    fn size(&self, level: u32) -> [u32; 3] {
        let depth = match self.shape() {
            Shape::Volume => side(self.depth, level),
            _ => self.depth,
        };
        [side(self.width, level), side(self.height, level), depth]
    }

    /// The texels of its first `levels` levels.
    fn texels_of(&self, levels: u32) -> u64 {
        let texels = |level| self.size(level).map(u64::from).iter().product::<u64>();
        (0..levels).map(texels).sum()
    }

    /// Its level `level`, counted from the base level, which it holds.
    fn level(&self, level: u32) -> Level<'_> {
        Level {
            size: self.size(level),
            texels: &self.texels[self.texels_of(level) as usize..],
            compare: None,
        }
    }

    /// The texel a load at `place` of its level `level` reads, `last` the
    /// last it has: 0 in every channel past an edge, and of a level past that
    /// one (D3D's rule of both, the D3D11.3 spec's §22.4.6).
    fn loaded(&self, place: Place, level: u32, last: u32) -> [u32; CHANNELS] {
        if level <= last && inside(place, self.size(level)) {
            self.level(level).texel(place)
        } else {
            [0; CHANNELS]
        }
    }

    /// The four texels a gather at coordinates `place` (single-float bits)
    /// gives by addressing `clamp`, `over` texels across and down from them, in
    /// its result's order: lower left, lower right, upper right, upper left.
    fn gathered(
        &self,
        [u, v, w]: Place,
        clamp: [u32; MOST_COORDINATES],
        over: [i32; PLANE_AXES],
    ) -> Result<[[u32; CHANNELS]; GATHER_TEXELS as usize], Refusal> {
        let ([left, right], _) = bilinear_taps(u, self.width, clamp[0], over[0])?;
        let ([upper, lower], _) = bilinear_taps(v, self.height, clamp[1], over[1])?;
        let slice = match self.shape() {
            Shape::Layers => layer(w, self.depth)?,
            _ => 0,
        };
        let base = self.level(0);
        Ok(
            [[left, lower], [right, lower], [right, upper], [left, upper]]
                .map(|[x, y]| base.texel([x, y, slice])),
        )
    }
}

/// A T# read: the fields an access looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texture {
    /// The address of the image's first byte.
    pub base: u64,
    /// `IMG_FORMAT` (a `GFX10_FORMAT_*`).
    pub format: u32,
    /// Level 0's width in texels.
    pub width: u32,
    /// Level 0's height in texels. Of a 1D image it says nothing.
    pub height: u32,
    /// Level 0's depth in texels of a 3D image, or the layers of an array up
    /// to the last one viewed. Of the others it says nothing.
    pub depth: u32,
    /// The first layer viewed of an array.
    pub base_layer: u32,
    /// The select of each result channel (`SQ_SEL_*`).
    pub dst_sel: [u32; CHANNELS],
    /// The first level sampled.
    pub base_level: u32,
    /// The last level sampled.
    pub last_level: u32,
    /// The tiling (swizzle) mode.
    pub sw_mode: u32,
    /// The type (`SQ_RSRC_IMG_*`).
    pub kind: u32,
}

impl Texture {
    /// The fields of T# `words`.
    pub fn of(words: [u32; 8]) -> Texture {
        let base = u64::from(get(&words, BASE_ADDRESS))
            | u64::from(get(&words, BASE_ADDRESS_HI)) << u32::BITS;
        let width_less_one = get(&words, WIDTH_LO) | get(&words, WIDTH_HI) << WIDTH_LO.1.width;
        Texture {
            base: base << BASE_ADDRESS_SHIFT,
            format: get(&words, FORMAT),
            width: width_less_one + 1,
            height: get(&words, HEIGHT) + 1,
            depth: get(&words, DEPTH) + 1,
            base_layer: get(&words, BASE_ARRAY),
            dst_sel: DST_SEL.map(|field| get(&words, field)),
            base_level: get(&words, BASE_LEVEL),
            last_level: get(&words, LAST_LEVEL),
            sw_mode: get(&words, SW_MODE),
            kind: get(&words, TYPE),
        }
    }

    /// Its shape, a cube map's the array of its faces; `None` for a type that
    /// is not run.
    pub fn shape(&self) -> Option<Shape> {
        match self.kind {
            IMG_CUBE => Some(Shape::Layers),
            kind => Shape::of_kind(kind),
        }
    }

    /// The width, height and depth of the base level, each halved per level
    /// and at least 1, which an axis its shape has none of is; an array's
    /// depth is the layers viewed, at every level.
    pub fn level_size(&self) -> [u32; 3] {
        let at_level = |size| side(size, self.base_level);
        let height = match self.shape() {
            Some(Shape::Line) => 1,
            _ => at_level(self.height),
        };
        let depth = match self.shape() {
            Some(Shape::Volume) => at_level(self.depth),
            Some(Shape::Layers) => self.depth.saturating_sub(self.base_layer),
            _ => 1,
        };
        [at_level(self.width), height, depth]
    }

    /// Why an `image_sample` of its shape through this T# is not run:
    /// [`TEXTURE_FORM`].
    pub fn check(&self) -> Result<(), Refusal> {
        self.check_op(ImageOp::Sample, self.shape().ok_or(TEXTURE_FORM)?)
    }

    /// Whether it names more than one level.
    pub fn several_levels(&self) -> bool {
        self.last_level != self.base_level
    }

    /// Why `op` of an image of shape `shape` through this T# is not run:
    /// [`TEXTURE_FORM`], for a T# of another shape too, and for a sample one
    /// of an integer format; for a store, an atomic or a sample by a footprint
    /// also for a cube map's; for a store or an atomic also
    /// [`LEVELS`] for more than one level, [`TEXTURE_FORM`] for a format of
    /// none of [`STORED_FORMATS`], or for an atomic another than
    /// [`FORMAT_32_UINT`], and [`store::STORE_SELECT`] unless the
    /// select of each channel the format holds is that channel; for a compare
    /// [`TEXTURE_FORM`] for a format of none of [`COMPARED_FORMATS`] or
    /// another first select than x.
    pub fn check_op(&self, op: ImageOp, shape: Shape) -> Result<(), Refusal> {
        let named = |sel: &u32| matches!(*sel, SEL_0 | SEL_1 | SEL_X..=SEL_W);
        let read = KNOWN_FORMATS.contains(&self.format) || self.integers() && !op.samples();
        if self.shape() != Some(shape)
            || shape == Shape::Layers && self.base_layer >= self.depth
            || !read
            || !self.dst_sel.iter().all(named)
            || self.last_level < self.base_level
            // shortcut: no footprint, which a quad over two faces has none of,
            // and no write, which D3D has no view of a cube for; run either
            // when a program is seen to stop here.
            || self.kind == IMG_CUBE && (op.derives() || op.writes())
        {
            return Err(TEXTURE_FORM);
        }
        let compares = COMPARED_FORMATS.contains(&self.format) && self.dst_sel[0] == SEL_X;
        if op == ImageOp::CompareZero && !compares {
            return Err(TEXTURE_FORM);
        }
        if op.writes() {
            if self.several_levels() {
                return Err(LEVELS);
            }
            if op != ImageOp::Store && self.format != FORMAT_32_UINT {
                return Err(TEXTURE_FORM);
            }
            let held = stored_channels(self.format)?.len();
            let in_turn = (SEL_X..).zip(self.dst_sel).take(held);
            if !in_turn.into_iter().all(|(c, sel)| c == sel) {
                return Err(store::STORE_SELECT);
            }
        }
        Ok(())
    }

    /// The 16 bits a read of them makes of `value`, one of 32 bits (see the
    /// [module text](self)).
    fn narrowed(&self, value: u32) -> u32 {
        match self.integers() {
            true => value.min(u16::MAX.into()),
            false => half_rounded(value, SINGLE_FORMATS.contains(&self.format)),
        }
    }

    /// Whether its texels are whole numbers, and not floats.
    pub fn integers(&self) -> bool {
        INTEGER_FORMATS.contains(&self.format)
    }

    /// Channel `channel` of the result for `texel`, by its select.
    fn select(&self, texel: &[u32; CHANNELS], channel: usize) -> u32 {
        match self.dst_sel[channel] {
            SEL_0 => 0,
            SEL_1 if self.integers() => 1,
            SEL_1 => ONE,
            sel => texel[(sel - SEL_X) as usize],
        }
    }
}

/// An S# read: the fields a sample looks at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampler {
    /// `CLAMP_X`, `CLAMP_Y` and `CLAMP_Z` (`SQ_TEX_*`).
    pub clamp: [u32; MOST_COORDINATES],
    /// `XY_MAG_FILTER` (`SQ_TEX_XY_FILTER_*`).
    pub mag_filter: u32,
    /// `XY_MIN_FILTER`.
    pub min_filter: u32,
    /// `Z_FILTER`: 0 for the filter of x and y, else `SQ_TEX_Z_FILTER_*`.
    pub z_filter: u32,
    /// `MIP_FILTER`.
    pub mip_filter: u32,
    /// `MAX_ANISO_RATIO`: 0 for none (1x), else 2 to the value.
    pub max_aniso_ratio: u32,
    /// `ANISO_OVERRIDE`.
    pub aniso_override: bool,
    /// `ANISO_THRESHOLD`.
    pub aniso_threshold: u32,
    /// `ANISO_BIAS`.
    pub aniso_bias: u32,
    /// `DEPTH_COMPARE_FUNC`.
    pub depth_compare: u32,
    /// `FORCE_UNNORMALIZED`.
    pub force_unnormalized: bool,
    /// `MC_COORD_TRUNC`.
    pub mc_coord_trunc: bool,
    /// `TRUNC_COORD`.
    pub trunc_coord: bool,
    /// `FORCE_DEGAMMA`.
    pub force_degamma: bool,
    /// `FILTER_MODE`: blend, or a min or max reduction.
    pub filter_mode: u32,
    /// `BORDER_COLOR_TYPE`.
    pub border_color_type: u32,
    /// `MIN_LOD`, in 256ths of a level.
    pub min_lod: i32,
    /// `MAX_LOD`, as [`Sampler::min_lod`].
    pub max_lod: i32,
    /// `LOD_BIAS`, as [`Sampler::min_lod`].
    pub lod_bias: i32,
    /// `LOD_BIAS_SEC`.
    pub lod_bias_sec: u32,
    /// Whether any of [`LEVEL_MOVED`] is set.
    pub level_moved: bool,
}

/// The value of a signed field of `bits`, read as `value`.
fn signed(value: u32, bits: Bits) -> i32 {
    let above = u32::BITS - bits.width;
    (value << above) as i32 >> above
}

impl Sampler {
    /// The fields of S# `words`.
    pub fn of(words: [u32; 4]) -> Sampler {
        let set = |field| get(&words, field) != 0;
        Sampler {
            clamp: CLAMP.map(|field| get(&words, field)),
            mag_filter: get(&words, XY_MAG_FILTER),
            min_filter: get(&words, XY_MIN_FILTER),
            z_filter: get(&words, Z_FILTER),
            mip_filter: get(&words, MIP_FILTER),
            max_aniso_ratio: get(&words, MAX_ANISO_RATIO),
            aniso_override: set(ANISO_OVERRIDE),
            aniso_threshold: get(&words, ANISO_THRESHOLD),
            aniso_bias: get(&words, ANISO_BIAS),
            depth_compare: get(&words, DEPTH_COMPARE_FUNC),
            force_unnormalized: set(FORCE_UNNORMALIZED),
            mc_coord_trunc: set(MC_COORD_TRUNC),
            trunc_coord: set(TRUNC_COORD),
            force_degamma: set(FORCE_DEGAMMA),
            filter_mode: get(&words, FILTER_MODE),
            border_color_type: get(&words, BORDER_COLOR_TYPE),
            min_lod: get(&words, MIN_LOD) as i32,
            max_lod: get(&words, MAX_LOD) as i32,
            lod_bias: signed(get(&words, LOD_BIAS), LOD_BIAS.1),
            lod_bias_sec: get(&words, LOD_BIAS_SEC),
            level_moved: LEVEL_MOVED.iter().any(|&(at, bits)| words[at] & bits != 0),
        }
    }

    /// The filter `op` of an image of shape `shape` through this S# runs on a
    /// level, or why it is not run: [`SAMPLER_FORM`], for a 3D image also
    /// where z has another filter than x and y, or for one whose footprint
    /// chooses [`launch::LOD_FROM_QUAD`] for a magnification filter that
    /// takes other texels than the minification one. A gather takes a
    /// bilinear sample's texels whatever the filters. How many taps and which
    /// levels an `image_sample` takes is asked of its footprint
    /// ([`Reads::chosen`]).
    pub fn check(&self, op: ImageOp, shape: Shape) -> Result<Filter, Refusal> {
        let clamp_run = |clamp: &u32| matches!(*clamp, TEX_WRAP | TEX_CLAMP_LAST_TEXEL);
        // y's is looked at for a 1D image too, which has no use for it.
        let clamps = match shape {
            Shape::Volume => &self.clamp[..],
            _ => &self.clamp[..PLANE_AXES],
        };
        // The threshold and bias change how many taps an anisotropic
        // footprint takes, by rules not established: refused, not guessed.
        let not_run = [
            self.force_unnormalized,
            op != ImageOp::CompareZero && self.depth_compare != DEPTH_COMPARE_NEVER,
            self.filter_mode != FILTER_MODE_BLEND,
            self.trunc_coord,
            self.mc_coord_trunc,
            self.force_degamma,
            self.aniso_threshold != 0,
            self.aniso_bias != 0,
            !clamps.iter().all(clamp_run),
            shape == Shape::Volume && !self.z_follows(),
            // shortcut: no anisotropy along one axis or in three. D3D reads
            // such an image by the isotropic rule (§7.18.11), which the console
            // is not known to do; run it when a program is seen to stop here.
            op.derives() && shape.axes() != PLANE_AXES && self.aniso_ratio() != 0,
        ];
        if not_run.contains(&true) {
            return Err(SAMPLER_FORM);
        }
        if op == ImageOp::GatherZero {
            return Ok(Filter::Bilinear);
        }
        let mag = Filter::of(self.mag_filter).ok_or(SAMPLER_FORM)?;
        let min = Filter::of(self.min_filter).ok_or(SAMPLER_FORM)?;
        let taps_differ = self.max_aniso_ratio != 0 && self.mag_filter != self.min_filter;
        match op {
            _ if op.derives() && (mag != min || taps_differ) => Err(launch::LOD_FROM_QUAD),
            _ if mag == min => Ok(mag),
            // Which of the two a given level or level 0 takes is not
            // established.
            _ => Err(SAMPLER_FORM),
        }
    }

    /// Whether z is filtered as x and y are.
    fn z_follows(&self) -> bool {
        match self.z_filter {
            0 => true,
            Z_FILTER_POINT => Filter::of(self.min_filter) == Some(Filter::Point),
            Z_FILTER_LINEAR => Filter::of(self.min_filter) == Some(Filter::Bilinear),
            _ => false,
        }
    }

    /// The base-2 logarithm of the most taps an `image_sample` takes: of
    /// `MAX_ANISO_RATIO`, 16x at most, through the filters that ask for it,
    /// and 0 through the plain ones, whose ratio neither D3D (§7.18.11) nor
    /// the RDNA 2 ISA guide's table of filters has looked at.
    pub fn aniso_ratio(&self) -> u32 {
        match self.min_filter {
            XY_FILTER_ANISO_BILINEAR => self.max_aniso_ratio.min(MOST_ANISO_RATIO),
            _ => 0,
        }
    }

    /// Whether `op` runs through this S# and a T# of several levels: a
    /// level-zero read when nothing moves level 0 ([`LEVEL_MOVED`]), a
    /// sample that picks among them with a mip filter named here and no
    /// second bias, which the RDNA 2 ISA guide has a field of the T# scale.
    fn levels_run(&self, op: ImageOp) -> bool {
        if op.takes_levels() {
            self.lod_bias_sec == 0 && self.mip_filter <= MIP_FILTER_LINEAR
        } else {
            !self.level_moved
        }
    }
}

/// The steps of `log2` in a whole one, as a power of two.
pub const LOG_BITS: u32 = 10;
/// What [`log2`] gives for 0: below that of any number, and far enough from
/// the ends of an `i32` for [`Reads::chosen`]'s sums.
const LOG_OF_ZERO: i32 = -(1 << 20);
/// The steps of a level of detail: the 8 bits of fraction the D3D11.3
/// functional spec asks for (§7.18.16.1), as the S#'s own fields have.
pub const LOD_BITS: u32 = 8;
/// The most taps an anisotropic sample takes.
const MOST_TAPS: usize = 1 << MOST_ANISO_RATIO;
/// 1 over each number of taps and the next; the lowering writes them out, as
/// D3D lets a host's own division be off.
pub const RECIPROCALS: [f32; MOST_TAPS + 2] = {
    let mut of = [0.0; MOST_TAPS + 2];
    let mut n = 1;
    while n < of.len() {
        of[n] = 1.0 / n as f32;
        n += 1;
    }
    of
};

/// The largest level of detail a lane gives, either way: past it no bias of
/// an S# (at most 32) brings it back between an S#'s limits (0 to 16).
pub const MOST_LEVEL: f32 = 64.0;
/// The largest bias a lane gives, either way: about the end of D3D's range
/// (-16.0 to 15.99, the D3D11.3 spec's §22.4.16), past which it defines no
/// result.
pub const MOST_BIAS: f32 = 16.0;

/// Level of detail or bias `bits`, a single float a lane gives, in steps of
/// `2^-`[`LOD_BITS`]: held to `most` either way, then rounded to the nearest,
/// to the even one from a tie. A NaN is [`float::NAN`].
fn given_level(bits: u32, most: f32) -> Result<i32, Refusal> {
    if float::is_nan(bits) {
        return Err(float::NAN);
    }
    let steps = f32::from_bits(bits).clamp(-most, most) * (1 << LOD_BITS) as f32;
    Ok(steps.round_ties_even() as i32)
}

/// The base-2 logarithm of `value`, finite and not negative, in steps of
/// `2^-`[`LOG_BITS`], rounded down, or one step off for the few values
/// whose logarithm is next to a whole step; [`LOG_OF_ZERO`] for 0 or a
/// denormal. Its whole part is the float's exponent, and squaring what is
/// left gives its fraction a bit at a time: D3D gives a host's `log2` room
/// to be off, and its single-float multiplication none.
fn log2(value: f32) -> i32 {
    if ftz(value) == 0.0 {
        return LOG_OF_ZERO;
    }
    let bits = value.to_bits();
    let one = 1.0f32.to_bits();
    let fraction = u32::MAX >> (u32::BITS - (f32::MANTISSA_DIGITS - 1));
    let mut log = (bits >> fraction.count_ones()) as i32 - (f32::MAX_EXP - 1);
    let mut rest = f32::from_bits(bits & fraction | one);
    for _ in 0..LOG_BITS {
        rest *= rest;
        let over = rest >= 2.0;
        log = log * 2 + i32::from(over);
        if over {
            rest *= 0.5;
        }
    }
    log
}

/// A footprint: the derivatives of the coordinates u, v and w along the
/// screen's x, then along its y, in the coordinates' own units; 0 of an axis
/// its image has not and of an array's layer.
pub type Footprint = [[f32; MOST_COORDINATES]; 2];

/// What a sample reads for its footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reads {
    /// Its two levels, counted from the base level; one twice when it takes
    /// one.
    pub levels: [u32; 2],
    /// The weight of the second.
    pub weight: f32,
    /// How many taps it takes along `line`.
    pub taps: u32,
    /// The longer derivative of the footprint, whose middle is the sample's
    /// coordinates.
    pub line: [f32; 2],
}

impl Reads {
    /// One tap of the base level: what a sample of one level reads when its
    /// S# allows no more, whatever its footprint.
    const ONE: Reads = Reads {
        levels: [0; 2],
        weight: 0.0,
        taps: 1,
        line: [0.0; 2],
    };

    /// What an `image_sample` through `sampler` reads, for `footprint`, of
    /// an image whose base level is `size` texels and whose last level comes
    /// `last` after it, with `bias` added to its level of detail; `None` for
    /// a footprint with a NaN or too long to square.
    ///
    /// The level of detail and the anisotropic ratio are the D3D11.3
    /// functional spec's (§7.18.11), worked so that every host gives the
    /// same: no division, root or logarithm of its own. With `major` the
    /// larger squared length of the two derivatives in texels and `det`
    /// their determinant, its ratio is `major / det`, at most the S#'s, and
    /// the level the logarithm of the minor length,
    /// `det / sqrt(major)`, or `sqrt(major)` over the S#'s ratio where that
    /// cuts the ratio off, which is where it is the larger of the two. With
    /// a ratio of 1x that is the spec's isotropic rule. Where the minor
    /// length is under a texel the spec takes the major one for the ratio.
    /// The taps are the ratio rounded up, [`RATIO_ALLOWANCE`] allowed for.
    /// The spec lets a host leave out its turning of the two derivatives
    /// into the ellipse's axes, as is done here. The level then picks its
    /// levels as a given one does ([`Reads::at_level`]). `det` is of u and v
    /// alone: a 1D or 3D image has a ratio of 1x ([`Sampler::check`]), where
    /// it is never the larger of the two.
    pub fn chosen(
        sampler: &Sampler,
        footprint: Footprint,
        size: [u32; 3],
        last: u32,
        bias: i32,
    ) -> Option<Reads> {
        let scaled = |d: f32, texels: u32| ftz(ftz(d) * texels as f32);
        let [along_x, along_y]: Footprint =
            footprint.map(|d| std::array::from_fn(|axis| scaled(d[axis], size[axis])));
        let mul = |a: f32, b: f32| ftz(a * b);
        let squared = |[u, v, w]: [f32; 3]| ftz(ftz(mul(u, u) + mul(v, v)) + mul(w, w));
        let [x, y] = [squared(along_x), squared(along_y)];
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let major = x.max(y);
        let det = ftz(mul(along_x[0], along_y[1]) - mul(along_x[1], along_y[0])).abs();

        let most = sampler.aniso_ratio();
        let short = |taps: &u32| {
            let taps = *taps as f32 * RATIO_ALLOWANCE;
            mul(taps, det) < major && taps * taps < major
        };
        let taps = 1 + (1..1 << most).filter(short).count() as u32;

        let (major, det) = (log2(major), log2(det));
        // Twice the level, as the lengths are squared.
        let twice = (major - (2 * most as i32) * (1 << LOG_BITS)).max(2 * det - major);
        let drop = LOG_BITS + 1 - LOD_BITS;
        let lod = (twice + (1 << (drop - 1))) >> drop;
        let [u, v, _] = if x > y { footprint[0] } else { footprint[1] };
        Some(Reads {
            taps,
            line: [u, v],
            ..Reads::at_level(sampler, lod + bias, last)
        })
    }

    /// One tap of the levels a sample through `sampler` reads at level of
    /// detail `lod`, in steps of `2^-`[`LOD_BITS`], of an image whose last
    /// level comes `last` after its base level. The level is biased, clamped
    /// to the S#'s limits, and then picks the base level alone, the nearest
    /// level or the two nearest, by the mip filter (the D3D11.3 spec's
    /// §7.18.10).
    fn at_level(sampler: &Sampler, lod: i32, last: u32) -> Reads {
        let lod = (lod + sampler.lod_bias).min(sampler.max_lod);
        // Never below the base level, as MIN_LOD has no sign.
        let one = 1 << LOD_BITS;
        let lod = lod.max(sampler.min_lod).min(last as i32 * one);
        let (level, part) = match sampler.mip_filter {
            MIP_FILTER_POINT => ((lod + one / 2) / one, 0),
            MIP_FILTER_LINEAR => (lod / one, lod % one),
            _ => (0, 0),
        };
        Reads {
            levels: [level, level + i32::from(part != 0)].map(|level| level as u32),
            weight: part as f32 / one as f32,
            ..Reads::ONE
        }
    }
}

/// What a tap of a sample takes of a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// The texel the coordinate falls in ([`point`]).
    Point,
    /// The four texels round it, weighted ([`bilinear`]).
    Bilinear,
}

impl Filter {
    /// The filter of `XY_MAG_FILTER` or `XY_MIN_FILTER` value `xy`; `None`
    /// for the anisotropic point filter, which is not run.
    fn of(xy: u32) -> Option<Filter> {
        match xy {
            XY_FILTER_POINT => Some(Filter::Point),
            XY_FILTER_BILINEAR | XY_FILTER_ANISO_BILINEAR => Some(Filter::Bilinear),
            _ => None,
        }
    }

    /// The channels of `image` this filter gives at coordinates `place`
    /// (single-float bits), by addressing `clamp`, for what `reads` says:
    /// each tap the blend of its levels, and the mean of the taps.
    ///
    /// The places of the taps are those Khronos' extension for anisotropic
    /// filtering gives, `n` of them: `i / (n + 1) - 1/2` of the line, `i`
    /// from 1 (CREDITS.md). Each is blended into the mean of those before it,
    /// so an image of one value gives that value exactly.
    fn taps(
        self,
        image: &Image,
        [u, v, w]: Place,
        clamp: [u32; MOST_COORDINATES],
        reads: &Reads,
    ) -> Result<[u32; CHANNELS], Refusal> {
        let shape = image.shape();
        let mut mean = [0; CHANNELS];
        for tap in 1..=reads.taps {
            let place = tap as f32 * RECIPROCALS[reads.taps as usize + 1] - 0.5;
            let moved = |coord: u32, line: f32| {
                let by = ftz(ftz(line) * place);
                ftz(ftz(f32::from_bits(coord)) + by).to_bits()
            };
            let place = [moved(u, reads.line[0]), moved(v, reads.line[1]), w];
            let [first, second] = reads.levels;
            let mut texel = self.sample(shape, &image.level(first), place, clamp)?;
            if second != first {
                let next = self.sample(shape, &image.level(second), place, clamp)?;
                texel = blend(texel, next, reads.weight);
            }
            mean = match tap {
                1 => texel,
                _ => blend(mean, texel, RECIPROCALS[tap as usize]),
            };
        }
        Ok(mean)
    }

    /// The channels `level` of an image of `shape` gives by this filter at
    /// coordinates `place` (single-float bits), by addressing `clamp`:
    /// blended along each axis of its shape, x first, then y, then z, which
    /// no filter of the others goes along.
    fn sample(
        self,
        shape: Shape,
        level: &Level,
        [u, v, w]: Place,
        clamp: [u32; MOST_COORDINATES],
    ) -> Result<[u32; CHANNELS], Refusal> {
        let [width, height, depth] = level.size;
        let slice = |z| match self {
            Filter::Point => {
                let (x, y) = (point(u, width, clamp[0])?, point(v, height, clamp[1])?);
                Ok(level.texel([x, y, z]))
            }
            Filter::Bilinear => {
                let (x, wx) = bilinear_taps(u, width, clamp[0], 0)?;
                let (y, wy) = bilinear_taps(v, height, clamp[1], 0)?;
                let texels = y.map(|y| x.map(|x| level.texel([x, y, z])));
                Ok(match shape {
                    Shape::Line => blend(texels[0][0], texels[0][1], wx),
                    _ => bilinear(texels, wx, wy),
                })
            }
        };
        match (shape, self) {
            (Shape::Volume, Filter::Point) => slice(point(w, depth, clamp[2])?),
            (Shape::Volume, Filter::Bilinear) => {
                let ([near, far], wz) = bilinear_taps(w, depth, clamp[2], 0)?;
                Ok(blend(slice(near)?, slice(far)?, wz))
            }
            (Shape::Layers, _) => slice(layer(w, depth)?),
            _ => slice(0),
        }
    }
}

/// What a format keeps of a value stored to one of its channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kept {
    /// The nearest step of one part in this many, from 0 to 1.
    Step(f32),
    /// A float of 5 exponent bits.
    Small {
        /// Its fraction bits.
        fraction: u32,
        /// Whether it has a sign bit.
        signed: bool,
    },
    /// The single float.
    Single,
    /// The whole number, this at most.
    Whole(u32),
}

const UNORM8: Kept = Kept::Step(UNORM8_MAX);
const UNORM16: Kept = Kept::Step(u16::MAX as f32);
const HALF: Kept = Kept::Small {
    fraction: 10,
    signed: true,
};
/// An 11-bit and a 10-bit float.
const SMALL11: Kept = Kept::Small {
    fraction: 6,
    signed: false,
};
const SMALL10: Kept = Kept::Small {
    fraction: 5,
    signed: false,
};

/// The formats an image store is run to, each with its channels: those of
/// [`KNOWN_FORMATS`] Direct3D has an unordered-access view in, which leaves
/// out the sRGB one, the shared exponent one and the blocks, then
/// those of [`INTEGER_FORMATS`] of one channel.
// shortcut: no 8_8_8_8_UINT, as a host's program writes one channel of a whole
// number; declare four there once a run's refused store names it.
pub const STORED_FORMATS: [(u32, &[Kept]); 15] = [
    (1, &[UNORM8]),
    (FORMAT_16_UNORM, &[UNORM16]),
    (13, &[HALF]),
    (14, &[UNORM8; 2]),
    (22, &[Kept::Single]),
    (23, &[UNORM16; 2]),
    (29, &[HALF; 2]),
    (36, &[SMALL11, SMALL11, SMALL10]),
    (FORMAT_8_8_8_8_UNORM, &[UNORM8; 4]),
    (64, &[Kept::Single; 2]),
    (71, &[HALF; 4]),
    (77, &[Kept::Single; 4]),
    (5, &[Kept::Whole(u8::MAX as u32)]),
    (11, &[Kept::Whole(u16::MAX as u32)]),
    (FORMAT_32_UINT, &[Kept::Whole(u32::MAX)]),
];

/// The channels of image format `format` a store writes, or
/// [`TEXTURE_FORM`] for one it is not run to ([`STORED_FORMATS`]).
fn stored_channels(format: u32) -> Result<&'static [Kept], Refusal> {
    let found = STORED_FORMATS.iter().find(|(f, _)| *f == format);
    found.map_or(Err(TEXTURE_FORM), |(_, channels)| Ok(*channels))
}

/// The exponent field of 2^-14, the smallest normal number of a float of 5
/// exponent bits, as single-float bits.
const SMALL_NORMAL: u32 = 0x3880_0000;
/// 2^16, past its largest number, as single-float bits.
const SMALL_LIMIT: u32 = 0x4780_0000;
/// The NaN a store leaves, whichever it is given. D3D keeps that it is a
/// NaN, not its bits, and hosts differ in them.
const STORED_NAN: u32 = 0x7fc0_0000;
const INFINITE: u32 = 0x7f80_0000;

impl Kept {
    /// The single float (bits), or whole number, a load gives back once
    /// `value` is stored.
    ///
    /// The conversions are the D3D11.3 spec's, in single floats, unfused.
    /// A step (§3.2.3.6): a NaN is 0, the value is clamped to 0..=1, scaled
    /// by the steps, 0.5 added and the fraction dropped. The spec lets
    /// hardware be 0.6 of a step off. A small float (§3.2.2): rounded
    /// towards zero, so a number past the largest is the largest, an
    /// infinity and a NaN kept, and with no sign every number below zero 0
    /// (§3.1.6). A whole number past the largest is the largest (§3.2.3.13).
    /// What the console does is not established: the lowering counts a store as
    /// approximate.
    pub fn stored(self, value: u32) -> u32 {
        let magnitude = value & !float::SIGN;
        match self {
            Kept::Step(steps) => {
                let value = f32::from_bits(value);
                let clamped = if value.is_nan() {
                    0.0
                } else {
                    value.clamp(0.0, 1.0)
                };
                ((clamped * steps + 0.5).floor() / steps).to_bits()
            }
            Kept::Small { .. } if magnitude > INFINITE => STORED_NAN,
            Kept::Small { signed: false, .. } if value != magnitude => 0,
            Kept::Small { fraction, .. } => {
                let dropped = (1 << (f32::MANTISSA_DIGITS - 1 - fraction)) - 1;
                let kept = if magnitude == INFINITE {
                    magnitude
                } else if magnitude >= SMALL_LIMIT {
                    SMALL_LIMIT - 1 - dropped
                } else if magnitude >= SMALL_NORMAL {
                    magnitude & !dropped
                } else {
                    // Below it the numbers are evenly spaced.
                    let steps = f32::from_bits(SMALL_NORMAL).recip() * (1 << fraction) as f32;
                    ((f32::from_bits(magnitude) * steps).floor() / steps).to_bits()
                };
                value & float::SIGN | kept
            }
            Kept::Single => value,
            Kept::Whole(most) => value.min(most),
        }
    }
}

/// 1.0 if `reference` stands to `texel`, both as single-float bits, as
/// `SQ_TEX_DEPTH_COMPARE_*` `func` asks, else 0.0: what a depth compare gives
/// of one texel of an image of format `format`.
///
/// The D3D11.3 spec's `sample_c` (§22.4.19): `reference func texel`, the
/// reference first made what the format holds of it, as a depth is stored.
/// Of the float format that is the number itself, compared as any float: a
/// denormal is 0, and a NaN is not equal to anything.
pub fn compared(func: u32, format: u32, reference: u32, texel: u32) -> u32 {
    let held = |bits| match format {
        FORMAT_16_UNORM => UNORM16.stored(bits),
        _ => bits,
    };
    let [reference, texel] = [reference, texel].map(|bits| ftz(f32::from_bits(held(bits))));
    let stands = match reference.partial_cmp(&texel) {
        Some(Ordering::Less) => DEPTH_COMPARE_LESS,
        Some(Ordering::Equal) => DEPTH_COMPARE_EQUAL,
        Some(Ordering::Greater) => DEPTH_COMPARE_GREATER,
        // D3D has a NaN pass "not equal", which is both of these.
        None => DEPTH_COMPARE_LESS | DEPTH_COMPARE_GREATER,
    };
    match func & stands == stands {
        true => ONE,
        false => 0,
    }
}

/// The texel index along one axis of `size` texels for coordinate
/// `coord` (single-float bits), by addressing `clamp`; [`float::NAN`]
/// for a NaN coordinate, or a wrapped one of [`SNAP_LIMIT`] texels or
/// more, which [`bilinear_taps`] refuses too.
pub fn point(coord: u32, size: u32, clamp: u32) -> Result<u32, Refusal> {
    let size = size as f32;
    let texel = (ftz(f32::from_bits(coord)) * size).floor();
    let wraps = clamp == TEX_WRAP;
    if texel.is_nan() || wraps && texel.abs() >= SNAP_LIMIT {
        return Err(float::NAN);
    }
    Ok(if wraps {
        texel.rem_euclid(size) as u32
    } else {
        texel.clamp(0.0, size - 1.0) as u32
    })
}

/// The layer of an array of `layers` a sample's third coordinate `coord`
/// (single-float bits) names: the nearest, a tie to the even one, and inside
/// the array (the D3D11.3 spec's §5.3.6.1 and §22.4.15); [`float::NAN`] for a
/// NaN. Which one the console's hardware gives a tie is not established:
/// Mesa's driver rounds the number itself before it samples.
pub fn layer(coord: u32, layers: u32) -> Result<u32, Refusal> {
    let named = f32::from_bits(coord).round_ties_even();
    if named.is_nan() {
        return Err(float::NAN);
    }
    Ok(named.clamp(0.0, (layers - 1) as f32) as u32)
}

/// Where in the array of its `faces` a sample of a cube map at `place` reads:
/// x and y from 0.0 to 1.0 across the face, and its layer; or
/// [`CUBE_COORDINATE`]. The third is rounded as [`layer`] rounds one.
pub fn on_face(place: Place, faces: u32) -> Result<Place, Refusal> {
    let [x, y, named] = place.map(f32::from_bits);
    let named = named.round_ties_even();
    let most = (faces / CUBE_FACES * CUBE_STEP) as f32;
    // A NaN is in no range.
    if !([x, y].iter().all(|at| (1.0..=2.0).contains(at)) && (0.0..most).contains(&named)) {
        return Err(CUBE_COORDINATE);
    }
    let (cube, face) = (named as u32 / CUBE_STEP, named as u32 % CUBE_STEP);
    if face >= CUBE_FACES {
        return Err(CUBE_COORDINATE);
    }
    let layer = cube * CUBE_FACES + face;
    Ok([x - 1.0, y - 1.0, layer as f32].map(f32::to_bits))
}

/// The bits of fraction a bilinear weight is snapped to: those the D3D11.3
/// functional spec asks of texel addressing (§7.18.16.1,
/// `D3D11_SUBTEXEL_FRACTIONAL_BIT_COUNT`).
pub const SUBTEXEL_BITS: u32 = 8;
/// The sub-texel steps per texel that gives.
const SUBTEXEL_STEPS: f32 = (1 << SUBTEXEL_BITS) as f32;

/// The two texel indices along one axis of `size` texels a bilinear
/// sample at coordinate `coord` (single-float bits) reads, by addressing
/// `clamp`, and the weight of the second; [`float::NAN`] for a NaN
/// coordinate, or a wrapped one too large to snap: a fixed point of
/// magnitude [`SNAP_LIMIT`] or more (infinite included).
///
/// The D3D11.3 functional spec's linear sample addressing (§7.18.8), in
/// this order of single-float operations, none fused: `s = u * size`,
/// then `s - 0.5`; that converted to fixed point with 8 bits of fraction
/// rounding to nearest even (§3.2.4.1's reference conversion),
/// `q = round_ties_even(s * 256)`; the first texel `floor(q / 256)` and
/// the weight `(q - first * 256) / 256`, each step exact. The weight is
/// snapped to 1/256 because the spec's fixed point is what hardware
/// filters with; whether the console keeps more fraction bits is not
/// established. Each index is then moved by `over`, a number [`offsets`]
/// gives, and wrapped modulo `size` or clamped to `0..size`. With clamping, `s`
/// is first clamped to `-1 - over..=size - over`: beyond that both texels are
/// the same edge texel whatever the weight, and an infinite coordinate stays
/// finite.
pub fn bilinear_taps(
    coord: u32,
    size: u32,
    clamp: u32,
    over: i32,
) -> Result<([u32; 2], f32), Refusal> {
    let over = over as f32;
    let size_f = size as f32;
    let mut scaled = ftz(f32::from_bits(coord)) * size_f - 0.5;
    if clamp != TEX_WRAP {
        // A NaN stays NaN through the clamp.
        scaled = scaled.clamp(-1.0 - over, size_f - over);
    }
    let fixed = (scaled * SUBTEXEL_STEPS).round_ties_even();
    // Checked after the multiply: a huge wrapped coordinate overflows it.
    // The limit keeps the fixed point a 32-bit integer, so the lowering
    // can snap it in integers.
    if fixed.is_nan() || fixed.abs() >= SNAP_LIMIT {
        return Err(float::NAN);
    }
    let first = (fixed / SUBTEXEL_STEPS).floor();
    let weight = (fixed - first * SUBTEXEL_STEPS) / SUBTEXEL_STEPS;
    let taps = match clamp {
        TEX_WRAP => {
            // Of two whole numbers a single float holds.
            let x = (first.rem_euclid(size_f) + over).rem_euclid(size_f) as u32;
            [x, (x + 1) % size]
        }
        _ => [first, first + 1.0].map(|t| (t + over).clamp(0.0, size_f - 1.0) as u32),
    };
    Ok((taps, weight))
}

/// The bits of an offset along one axis, signed, and from one axis to the
/// next.
pub const OFFSET: (Bits, u32) = (Bits::at(0, 6), 8);

/// The texels across and down an address VGPR's offsets `held` name (the
/// guide's §8.2.5).
fn offsets(held: u32) -> [i32; PLANE_AXES] {
    let (bits, next) = OFFSET;
    std::array::from_fn(|axis| signed(bits.get(held >> (axis as u32 * next)), bits))
}

/// The blend of texels `a` and `b` (channels as single-float bits) by weight
/// `w` of `b`: per channel `a + (b - a) * w` in single floats, unfused, a
/// denormal flushed from each ([`ftz`]; a denormal difference gives a
/// denormal product whatever the weight). That form gives two equal finite
/// values' own value exactly (two infinite ones give NaN: `inf - inf`), as
/// the spec's invariants ask (§7.18.16.3); the spec's own sum of weighted
/// texels need not.
fn blend(a: [u32; CHANNELS], b: [u32; CHANNELS], w: f32) -> [u32; CHANNELS] {
    std::array::from_fn(|c| {
        let [a, b] = [a[c], b[c]].map(|bits| ftz(f32::from_bits(bits)));
        ftz(a + ftz((b - a) * w)).to_bits()
    })
}

/// The bilinear blend of `texels` (rows top then bottom, each left then
/// right, channels as single-float bits) by weights `wx` of the right
/// and `wy` of the bottom: [`blend`] along x in each row, then of the rows.
pub fn bilinear(texels: [[[u32; CHANNELS]; 2]; 2], wx: f32, wy: f32) -> [u32; CHANNELS] {
    let [top, bottom] = texels.map(|[left, right]| blend(left, right, wx));
    blend(top, bottom, wy)
}

/// How far a footprint's ratio may be above a whole number and still take
/// that many taps: 2^-10 of it, as this factor. It covers the single-float
/// rounding of the coordinates the derivatives are differences of (about
/// 2^-13 of a derivative for a 2048-texel image), so a square footprint
/// takes one tap, and is well inside the 8 bits of fraction the spec asks of
/// a level of detail (§7.18.16.1).
pub const RATIO_ALLOWANCE: f32 = 1.0 + 1.0 / 1024.0;

/// The magnitude a bilinear sample's fixed-point coordinate must stay
/// below ([`bilinear_taps`]): 2^31, so it is a 32-bit signed integer.
pub const SNAP_LIMIT: f32 = 2_147_483_648.0;

/// Screen derivatives a wave is given per lane for its barycentrics
/// ([`Wave64::give_barycentric_derivatives`]), in this order: dI/dx,
/// dJ/dx, dI/dy, dJ/dy.
pub const DERIVATIVES: usize = 4;

/// `value` with a denormal flushed to a zero of its sign: what D3D's
/// single-float arithmetic does to every input and result (D3D11.3
/// functional spec §3.1.3.1), so a footprint computed here is the one the
/// lowering's host floats compute.
pub fn ftz(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

/// The screen derivative of a coordinate `I * P10 + J * P20 + P0` (a
/// `v_interp_p1_f32` then `v_interp_p2_f32` of one attribute channel)
/// from the barycentrics' derivatives `di` and `dj` along the same
/// screen axis: `P10 * di + P20 * dj`, in single floats, unfused, each
/// input and result flushed ([`ftz`]). The lowering computes it in this
/// order too.
pub fn derivative(p10: f32, p20: f32, di: f32, dj: f32) -> f32 {
    let mul = |a: f32, b: f32| ftz(ftz(a) * ftz(b));
    ftz(mul(p10, di) + mul(p20, dj))
}

/// A dword of a program's that is the same for a whole draw or dispatch,
/// and known before it: where a [`Step`] or a [`Load`] takes it from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Word {
    /// The launch SGPR of this number.
    Launch(u8),
    /// A constant.
    Constant(u32),
    /// What the step of the first number gives, its dword of the second.
    Of(u8, u8),
    /// The SCC the step of this number leaves, 1 or 0.
    Scc(u8),
}

/// Where a scalar load's base address is held, as
/// [`ScalarBase`](crate::memory::ScalarBase) says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoadBase {
    /// The pointer in these two dwords.
    Pointer([Word; 2]),
    /// The buffer descriptor in these four.
    Descriptor([Word; 4]),
}

/// A scalar load, whole, as [`ScalarLoad`](crate::memory::ScalarLoad) reads
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Load {
    /// Where its base address is held.
    pub base: LoadBase,
    /// The byte offset from the base.
    pub offset: u32,
    /// What its offset register holds, a constant 0 for `null`.
    pub register: Word,
    /// Dwords read.
    pub count: u8,
}

/// One instruction of those that make a T#'s address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// A scalar load.
    Load(Load),
    /// A scalar operation, by its name in
    /// [`PURE`](crate::scalar::PURE) or
    /// [`EXTRACT_FIELD`](crate::scalar::EXTRACT_FIELD).
    Operation {
        /// Its name.
        name: &'static str,
        /// Its two sources, each low dword first, a dword it does not have
        /// a constant 0.
        sources: [[Word; 2]; 2],
        /// The SCC it reads, a constant 0 when it reads none.
        scc: Word,
    },
}

/// Where an image access's T# is loaded from, when that is the same for a
/// whole draw or dispatch: the scalar load that gives its eight dwords and
/// the steps that make the load's address.
///
/// The steps are a flat list and not a tree, each naming only steps before
/// it: a value used twice is worked out once, so a list costs what its
/// length says. Nothing in them says where in the program they stand, so
/// two accesses whose T#s are loaded alike name one image.
/// The lowering finds them (`anaconda-shader`), and the draw's resolver runs
/// them and reads the T# to bind the image.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImageSite {
    /// The steps before the load, in the order they run.
    pub steps: Arc<[Step]>,
    /// The load of the T#, its [`TEXTURE_SGPRS`] dwords alone.
    pub load: Load,
}

impl ImageSite {
    /// The site of a T# at byte `offset` from the address in launch SGPR
    /// `sgpr` and, when `paired`, the next one, else with a high half of 0:
    /// one load and no step before it.
    pub fn through(sgpr: u8, paired: bool, offset: u32) -> ImageSite {
        let high = match paired {
            true => Word::Launch(sgpr + 1),
            false => Word::Constant(0),
        };
        ImageSite {
            steps: Arc::new([]),
            load: Load {
                base: LoadBase::Pointer([Word::Launch(sgpr), high]),
                offset,
                register: Word::Constant(0),
                count: TEXTURE_SGPRS,
            },
        }
    }
}

/// Where the V# of a buffer a program writes holds its base from, when that
/// is the same for a whole draw: an [`ImageSite`]'s steps, and its first two
/// dwords by them, whose other bits are not the base's
/// (`anaconda_wave::memory::BASE_HIGH`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferSite {
    /// The steps that make the two dwords, in the order they run.
    pub steps: Arc<[Step]>,
    /// The two dwords.
    pub base: [Word; 2],
}

/// One image a program's accesses name: where its T# is loaded from, and
/// how it is bound.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImageUse {
    /// Where the T# is loaded from.
    pub site: ImageSite,
    /// The shape its accesses name; the host gives it no image of another.
    pub shape: Shape,
    /// Whether the program writes it, by a store or an atomic, never reads it.
    pub stored: bool,
    /// What its texels may be to those accesses.
    pub texels: Texels,
    /// Whether a sample reads it that picks among all its levels
    /// ([`ImageOp::samples_levels`]).
    pub sampled: bool,
    /// Whether an access may read any of its levels
    /// ([`ImageOp::takes_levels`]), that sample or a load; the others read the
    /// base level alone.
    pub levels: bool,
}

/// What the texels of an image may be to a program, which the host gives it no
/// others of. An access of it that does not run on them stops its wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Texels {
    /// Floats: samples alone name it.
    Floats,
    /// Floats or whole numbers: a load or a store names it.
    Either,
    /// As `Either`, and an atomic reads the texels it writes.
    Counted,
}

/// An image access the interpreter runs: what it does, and where it reads
/// and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageAccess {
    /// What it does.
    pub op: ImageOp,
    /// The shape of image it names.
    pub shape: Shape,
    /// The first data VGPR: written, or read by a store or an atomic.
    pub vdata: u8,
    /// Whether an atomic writes its data VGPR the texel as it was (`glc`).
    pub returns: bool,
    /// The channels read or written, in order, from `vdata` on: bit `c` for
    /// channel `c`. A gather's one bit names the channel gathered, and an
    /// atomic's bits count its data VGPRs.
    pub dmask: u8,
    /// The VGPRs holding its coordinates, a sample's or the texel's numbers:
    /// along x, y and z, or the layer as the last; `None` for one its shape
    /// has not.
    pub address: [Option<u8>; MOST_COORDINATES],
    /// Whether those are of 16 bits, two to a VGPR, the first in its low half
    /// (`a16`): half floats of a sample, numbers of the others.
    pub halves: bool,
    /// The VGPR holding the offsets its texels are moved by ([`offsets`]).
    pub offset: Option<u8>,
    /// Whether the results are of 16 bits, two to a VGPR as well (`d16`).
    pub narrow: bool,
    /// The VGPR holding the level of detail of an `image_sample_l`, the level
    /// of an `image_load_mip`, the bias of an `image_sample_b`, or the
    /// reference of an `image_sample_c_lz`.
    pub given: Option<u8>,
    /// The T#'s first SGPR.
    pub texture: usize,
    /// The S#'s first SGPR, for an access that samples.
    pub sampler: Option<usize>,
}

impl ImageAccess {
    /// The access of MIMG instruction `inst`, named `name`, or [`FORM`]
    /// when it is not one of an image of a [`Shape`] it runs for with a dmask
    /// it takes, with no flag set but, for a load, a store or an atomic,
    /// `unorm` (the ISA guide's table 41 has it set for them), for a read,
    /// `d16` and, for an atomic, `glc`.
    ///
    /// An empty dmask decodes to operands of another shape than one data VGPR
    /// per channel, or per two of 16 bits, and an address VGPR per coordinate,
    /// or per two of 16 bits (one more with an offset, a level, a bias or a
    /// reference), so the operand checks refuse it.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageAccess, Refusal> {
        let (_, op) = *OPS.iter().find(|(run, _)| *run == name).ok_or(FORM)?;
        let m = plain(inst, !op.samples(), matches!(op, ImageOp::Atomic(_)))?;
        let shape = Shape::of_dim(m.dim).ok_or(FORM)?;
        // shortcut: a compare and a gather in those shapes alone, and no 16-bit
        // data to write; model the others when a program is seen to stop at one.
        let of_planes = matches!(op, ImageOp::GatherZero | ImageOp::CompareZero);
        if of_planes && !matches!(shape, Shape::Plane | Shape::Layers) || m.d16 && op.writes() {
            return Err(FORM);
        }
        let (data, address, texture, sampler) = match inst.operands.as_slice() {
            [data, address, texture] if !op.samples() => (data, address, texture, None),
            [data, address, texture, sampler] if op.samples() => {
                (data, address, texture, Some(sgprs(sampler, SAMPLER_SGPRS)?))
            }
            _ => return Err(FORM),
        };
        let channels = m.dmask.count_ones() as u8;
        let data_vgprs = match op {
            ImageOp::GatherZero if channels == 1 => GATHER_TEXELS,
            ImageOp::GatherZero => return Err(FORM),
            // It gives one value.
            ImageOp::CompareZero if m.dmask != COMPARE_DMASK => return Err(FORM),
            // The guide's §8.2.5: a bit for each of them, and no other mask.
            ImageOp::Atomic(atomic) if m.dmask != (1 << atomic.data_dwords()) - 1 => {
                return Err(FORM)
            }
            _ => channels,
        };
        // The offsets come first, then the bias or reference, the coordinates
        // and a level.
        let moved = name == GATHER_OFFSET;
        let coordinates = shape.coordinates();
        let first = matches!(op, ImageOp::SampleBias | ImageOp::CompareZero);
        let after = matches!(op, ImageOp::SampleLevel | ImageOp::LoadLevel);
        // shortcut: 16-bit coordinates alone, with nothing given beside them;
        // place the others when a program is seen to stop here.
        if m.a16 && (first || after) {
            return Err(FORM);
        }
        let a_reg = if m.a16 { HALVES } else { 1 };
        let held = coordinates.div_ceil(a_reg);
        let beside = usize::from(moved) + usize::from(first || after);
        let mut regs = addresses(address, held + beside)?;
        let offset = moved.then(|| regs.remove(0));
        let given = match op {
            _ if first => Some(regs.remove(0)),
            _ if after => regs.pop(),
            _ => None,
        };
        let address = std::array::from_fn(|i| (i < coordinates).then(|| regs[i / a_reg]));
        Ok(ImageAccess {
            op,
            shape,
            vdata: vgprs(data, registers(data_vgprs, m.d16))?,
            returns: m.glc,
            dmask: m.dmask,
            address,
            halves: m.a16,
            offset,
            narrow: m.d16,
            given,
            texture: sgprs(texture, TEXTURE_SGPRS)?,
            sampler,
        })
    }

    /// The VGPRs holding the coordinates a footprint is of, a whole one each,
    /// or `None` for 16-bit ones.
    // shortcut: a half float interpolated by `v_interp_p2_f16` is not traced, so
    // its sample needs its quad; trace it when the quads are seen to cost.
    pub fn derived(&self) -> Option<Vec<u8>> {
        let regs = self.address.into_iter().flatten();
        (!self.halves).then(|| regs.take(self.shape.axes()).collect())
    }

    /// The channels its dmask names, in order: the i-th is the i-th result,
    /// but for a gather, whose four results are of the one.
    pub fn channels(&self) -> impl Iterator<Item = usize> {
        let dmask = self.dmask;
        (0..CHANNELS).filter(move |c| dmask >> c & 1 == 1)
    }
}

/// The modifiers of MIMG instruction `inst`, or [`FORM`] unless it has
/// unnormalized coordinates as `unorm` says and no other flag set: a status
/// dword, an LOD warning, a 128-bit resource or a cache modifier, but `glc`
/// where it `returns`. 16-bit coordinates and data are left to the caller.
fn plain(inst: &Instruction, unorm: bool, returns: bool) -> Result<anaconda_rdna::Image, Refusal> {
    let Modifiers::Image(m) = inst.modifiers else {
        return Err(FORM);
    };
    let flags = [m.tfe, m.lwe, m.r128, m.glc && !returns, m.slc, m.dlc];
    if m.unorm != unorm || flags.contains(&true) {
        return Err(FORM);
    }
    Ok(m)
}

/// The `count` VGPRs address operand `op` names, in a run or one by one
/// (NSA), else [`FORM`].
fn addresses(op: &Operand, count: usize) -> Result<Vec<u8>, Refusal> {
    match &op.value {
        Value::VgprList(regs) if regs.len() == count => Ok(regs.to_vec()),
        _ => {
            // The decoder refuses a run past v255.
            let first = vgprs(op, count as u8)?;
            Ok((0..count as u8).map(|i| first + i).collect())
        }
    }
}

/// The first VGPR of operand `op` when it names `want` in a run, else
/// [`FORM`].
fn vgprs(op: &Operand, want: u8) -> Result<u8, Refusal> {
    match op.value {
        Value::Vgpr { first, count } if count == want => Ok(first),
        _ => Err(FORM),
    }
}

/// The first SGPR of operand `op` when it names `want`, else [`FORM`]
/// (or the alignment's refusal).
fn sgprs(op: &Operand, want: u8) -> Result<usize, Refusal> {
    match op.value {
        Value::Sgpr {
            first,
            count,
            misaligned,
        } if count == want => first_sgpr(first, misaligned),
        _ => Err(FORM),
    }
}

/// The coordinates of 16 bits a VGPR holds.
const HALVES: usize = 2;

/// An `image_get_resinfo` the interpreter runs, of a 2D image: the sides of
/// one of its levels and how many it has, read from its T# alone, so the host
/// is asked for no image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSize {
    /// The first data VGPR written.
    pub vdata: u8,
    /// Which of the width, the height, nothing and the number of levels are
    /// written, in that order from `vdata` on.
    pub dmask: u8,
    /// The VGPR holding the level, counted from the base level.
    pub level: u8,
    /// The T#'s first SGPR.
    pub texture: usize,
}

impl ImageSize {
    /// The query of MIMG instruction `inst`, named `name`, or [`FORM`] when
    /// it is not one of a 2D image that asks for none of its depth, with no
    /// flag set but `unorm`.
    // shortcut: a 2D image alone, whose depth D3D has be 0 but the console may
    // not; run the others when a program is seen to stop at one.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageSize, Refusal> {
        let m = plain(inst, true, false)?;
        let plane = Shape::of_dim(m.dim) == Some(Shape::Plane);
        if name != "image_get_resinfo" || m.a16 || m.dmask & 0b0100 != 0 || !plane {
            return Err(FORM);
        }
        let [data, level, texture] = inst.operands.as_slice() else {
            return Err(FORM);
        };
        Ok(ImageSize {
            vdata: vgprs(data, m.dmask.count_ones() as u8)?,
            dmask: m.dmask,
            level: vgprs(level, 1)?,
            texture: sgprs(texture, TEXTURE_SGPRS)?,
        })
    }
}

/// An image gather the interpreter runs in a wave given an assumed
/// result: `image_gather4_l` or `image_gather4_l_o` of a 2D image, x
/// only. Only where it writes and its S# are kept: the T#, the
/// coordinates, the level and the offset are not read.
// shortcut: the texels are assumed (`Wave64::gather_assumed`), so the
// gather's texel order, level, offset and border are not modelled; model
// them when the depth pyramid's pass is replayed and its image bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGather {
    /// The first of the [`GATHER_TEXELS`] VGPRs written.
    pub vdata: u8,
    /// The S#'s first SGPR.
    pub sampler: usize,
}

impl ImageGather {
    /// The gather of MIMG instruction `inst`, named `name`, or [`FORM`]
    /// when it is not one of the two run, of a 2D image, with dmask 0x1,
    /// no flag set, four data VGPRs and its address VGPRs in a run. NSA
    /// addresses, and addresses or data of 16 bits, decode to operands of
    /// another shape, so the operand checks refuse them.
    pub fn of(inst: &Instruction, name: &str) -> Result<ImageGather, Refusal> {
        let m = plain(inst, false, false)?;
        let Some(&(_, addresses)) = GATHERS.iter().find(|(gather, _)| *gather == name) else {
            return Err(FORM);
        };
        if m.dmask != GATHER_DMASK || Shape::of_dim(m.dim) != Some(Shape::Plane) {
            return Err(FORM);
        }
        let [data, address, texture, sampler] = inst.operands.as_slice() else {
            return Err(FORM);
        };
        vgprs(address, addresses)?;
        sgprs(texture, TEXTURE_SGPRS)?;
        Ok(ImageGather {
            vdata: vgprs(data, GATHER_TEXELS)?,
            sampler: sgprs(sampler, SAMPLER_SGPRS)?,
        })
    }
}

impl Wave64 {
    /// A MIMG instruction: an assumed gather ([`Wave64::image_gather`]), the
    /// size of an image ([`Wave64::image_size`]), else an access. A store or an
    /// atomic in a wave whose memory is read-only is [`store::READ_ONLY`], but
    /// in a pixel's, where an atomic that returns is [`store::PIXEL_RETURN`].
    /// With no lane active nothing is read, the descriptors included. A
    /// pixel's store or atomic with a lane active that the draw does not cover
    /// is then [`launch::HELPER_STORE`]: no pixel is there to write for it.
    /// Otherwise the S# is checked, if the access has one, then that the wave holds the image for the T#, then the T#, then
    /// the S#'s level of detail if the T# has several levels; every active
    /// lane's result is found before any is written, so a refused access
    /// writes nothing.
    pub(crate) fn image_access(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        if let Ok(gather) = ImageGather::of(inst, name) {
            return self.image_gather(&gather);
        }
        if let Ok(size) = ImageSize::of(inst, name) {
            return self.image_size(&size);
        }
        let access = ImageAccess::of(inst, name)?;
        let by_pixels = access.op.writes() && self.pixel_quads;
        if by_pixels && access.returns {
            return Err(store::PIXEL_RETURN);
        }
        if access.op.writes() && !self.writable && !by_pixels {
            return Err(store::READ_ONLY);
        }
        if self.exec == 0 {
            return Ok(());
        }
        if by_pixels && self.exec & !self.covered != 0 {
            return Err(launch::HELPER_STORE);
        }
        let mut sampling = match access.sampler {
            None => None,
            Some(at) => {
                let sampler = Sampler::of(std::array::from_fn(|i| self.sgprs[at + i]));
                Some((sampler, sampler.check(access.op, access.shape)?))
            }
        };
        let t: [u32; 8] = std::array::from_fn(|i| self.sgprs[access.texture + i]);
        let given = self.images.iter().position(|image| image.t == t);
        let given = given.ok_or(NOT_GIVEN)?;
        let image = &self.images[given];
        let texture = Texture::of(t);
        texture.check_op(access.op, access.shape)?;
        let several = texture.several_levels();
        if several && sampling.is_some_and(|(sampler, _)| !sampler.levels_run(access.op)) {
            return Err(SAMPLER_FORM);
        }
        let size = image.size(0);
        let of_faces = texture.kind == IMG_CUBE && access.op.samples();
        if let (true, Some((sampler, _))) = (of_faces, &mut sampling) {
            sampler.clamp = [TEX_CLAMP_LAST_TEXEL; MOST_COORDINATES];
        }
        let last = texture.last_level - texture.base_level;
        let held = image.texels.len() as u64;
        let base_alone = !access.op.takes_levels() && held == image.texels_of(1);
        if size != texture.level_size() || !(base_alone || held == image.texels_of(last + 1)) {
            return Err(NOT_GIVEN);
        }
        match access.op {
            ImageOp::Store => return self.image_store(&access, given, texture.format),
            ImageOp::Atomic(atomic) => return self.image_atomic(&access, given, atomic),
            _ => {}
        }
        let mut written = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let mut place = self.place(&access, lane);
            if of_faces {
                place = on_face(place, size[2])?;
            }
            let results: Vec<u32> = match sampling {
                Some((sampler, _)) if access.op == ImageOp::GatherZero => {
                    let over = access.offset.map(|reg| offsets(self.vgpr(reg, lane)));
                    let texels = image.gathered(place, sampler.clamp, over.unwrap_or_default())?;
                    let channel = access.channels().next().expect("one channel gathered");
                    let gathered = texels.iter().map(|texel| texture.select(texel, channel));
                    gathered.collect()
                }
                _ => {
                    let texel = match sampling {
                        Some((sampler, filter)) if access.op == ImageOp::CompareZero => {
                            let level = Level {
                                compare: access.given.map(|reg| Compare {
                                    func: sampler.depth_compare,
                                    format: texture.format,
                                    reference: self.vgpr(reg, lane),
                                }),
                                ..image.level(0)
                            };
                            filter.sample(access.shape, &level, place, sampler.clamp)?
                        }
                        Some((sampler, filter)) => {
                            let chooses =
                                several || sampler.aniso_ratio() != 0 && !sampler.aniso_override;
                            let given = |most| match access.given {
                                Some(reg) => given_level(self.vgpr(reg, lane), most),
                                None => Ok(0),
                            };
                            let reads = if access.op.derives() && chooses {
                                let bias = given(MOST_BIAS);
                                let chosen = self.footprint(&access, lane).and_then(|by| {
                                    Reads::chosen(&sampler, by, size, last, bias.unwrap_or(0))
                                });
                                let chosen = chosen.ok_or(launch::LOD_FROM_QUAD)?;
                                bias?;
                                chosen
                            } else if access.op == ImageOp::SampleLevel && several {
                                Reads::at_level(&sampler, given(MOST_LEVEL)?, last)
                            } else {
                                Reads::ONE
                            };
                            filter.taps(image, place, sampler.clamp, &reads)?
                        }
                        None => {
                            let level = access.given.map_or(0, |reg| self.vgpr(reg, lane));
                            image.loaded(place, level, last)
                        }
                    };
                    let channels = access.channels();
                    channels.map(|c| texture.select(&texel, c)).collect()
                }
            };
            let regs = access.vdata..=u8::MAX;
            if access.narrow {
                let half = |value: u32| texture.narrowed(value);
                for (reg, pair) in regs.zip(results.chunks(usize::from(D16_VALUES))) {
                    let high = match pair {
                        [_, high] => half(*high) << u16::BITS,
                        _ => self.vgpr(reg, lane) & !u32::from(u16::MAX),
                    };
                    written.push((reg, lane, half(pair[0]) | high));
                }
            } else {
                written.extend(regs.zip(results).map(|(reg, r)| (reg, lane, r)));
            }
        }
        for (reg, lane, value) in written {
            self.set_vgpr(reg, lane, value);
        }
        Ok(())
    }

    /// What lane `lane`'s address VGPRs hold of `access`; of a sample's half
    /// floats the single floats they are.
    fn place(&self, access: &ImageAccess, lane: usize) -> Place {
        std::array::from_fn(|i| {
            let held = access.address[i].map_or(0, |reg| self.vgpr(reg, lane));
            if !access.halves {
                return held;
            }
            let half = (held >> (i % HALVES * u16::BITS as usize)) as u16;
            match access.op.samples() {
                true => half_to_single(half),
                false => u32::from(half),
            }
        })
    }

    /// The size of an image, `size`: with no lane active nothing is read. Of
    /// a T# of another type than a 2D image's, or whose last level comes
    /// before its base level, [`TEXTURE_FORM`]. Each active lane gets its
    /// level's sides, or 0 for both past the last level, and the number of
    /// levels either way, of which a null view ([`null_shape`]) has none (the
    /// D3D11.3 spec's §22.4.14; the fields of the T# as Mesa reads them,
    /// CREDITS.md).
    fn image_size(&mut self, size: &ImageSize) -> Result<(), Refusal> {
        if self.exec == 0 {
            return Ok(());
        }
        let t = std::array::from_fn(|i| self.sgprs[size.texture + i]);
        let texture = Texture::of(t);
        if texture.shape() != Some(Shape::Plane) || texture.last_level < texture.base_level {
            return Err(TEXTURE_FORM);
        }
        let levels = match null_shape(t) {
            Some(_) => 0,
            None => texture.last_level + 1 - texture.base_level,
        };
        let exec = self.exec;
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            let level = self.vgpr(size.level, lane);
            let [width, height] = match level < levels {
                true => [texture.width, texture.height]
                    .map(|sides| side(sides, texture.base_level + level)),
                false => [0; 2],
            };
            let asked = (0..CHANNELS).filter(|c| size.dmask >> c & 1 == 1);
            for (i, c) in (0..).zip(asked) {
                self.set_vgpr(size.vdata + i, lane, [width, height, 0, levels][c]);
            }
        }
        Ok(())
    }

    /// An `image_store`, `access`, to the wave's image number `given`, its
    /// texels in `format`: every active lane's texel, its channels from the
    /// data VGPRs and 0 where the dmask names none, each as the format holds
    /// it ([`Kept::stored`]), 0 in a channel it lacks; then those inside the
    /// image are written, lane 0's first, and none of a null view's
    /// ([`null_shape`]).
    fn image_store(
        &mut self,
        access: &ImageAccess,
        given: usize,
        format: u32,
    ) -> Result<(), Refusal> {
        let held = stored_channels(format)?;
        if null_shape(self.images[given].t).is_some() {
            return Ok(());
        }
        let size = self.images[given].size(0);
        let mut writes: Vec<(Place, [u32; CHANNELS])> = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let mut texel = [0; CHANNELS];
            for (i, channel) in access.channels().enumerate() {
                texel[channel] = self.vgpr(access.vdata + i as u8, lane);
            }
            for (value, kept) in texel.iter_mut().zip(held) {
                *value = kept.stored(*value);
            }
            texel[held.len()..].fill(0);
            let place = self.place(access, lane);
            if inside(place, size) {
                writes.push((place, texel));
            }
        }
        let places: BTreeSet<Place> = writes.iter().map(|(place, _)| *place).collect();
        self.lane_order_chosen += u64::from(places.len() < writes.len());
        let texels = std::sync::Arc::make_mut(&mut self.images[given].texels);
        for (place, texel) in writes {
            texels[at(place, size)] = texel;
        }
        Ok(())
    }

    /// An image atomic, `atomic` by `access`, on the wave's image number
    /// `given`: [`store::ATOMIC_RETURN`] for one that returns with an active
    /// lane past an edge; else those inside the image run it, lane 0 first,
    /// then get what each found if it returns.
    fn image_atomic(
        &mut self,
        access: &ImageAccess,
        given: usize,
        atomic: Atomic,
    ) -> Result<(), Refusal> {
        let size = self.images[given].size(0);
        let mut lanes = Vec::new();
        for lane in (0..LANES).filter(|lane| self.exec >> lane & 1 == 1) {
            let place = self.place(access, lane);
            if inside(place, size) {
                let compare = atomic.compare_dword();
                let compare = compare.map_or(0, |i| self.vgpr(access.vdata + i, lane));
                lanes.push((lane, place, [self.vgpr(access.vdata, lane), compare]));
            } else if access.returns {
                return Err(store::ATOMIC_RETURN);
            }
        }
        let places: BTreeSet<Place> = lanes.iter().map(|(_, place, _)| *place).collect();
        let met = places.len() < lanes.len() && atomic.ordered(access.returns);
        self.lane_order_chosen += u64::from(met);
        let texels = std::sync::Arc::make_mut(&mut self.images[given].texels);
        let found = lanes.into_iter().map(|(lane, place, data)| {
            let [texel, ..] = &mut texels[at(place, size)];
            let old = *texel;
            *texel = atomic.apply(old, data);
            (lane, old)
        });
        let found: Vec<(usize, u32)> = found.collect();
        for (lane, old) in found.into_iter().filter(|_| access.returns) {
            self.set_vgpr(access.vdata, lane, old);
        }
        Ok(())
    }

    /// An image gather: with no lane active nothing is read. Otherwise an
    /// S# with a depth compare is [`SAMPLER_FORM`] (such a gather gives
    /// each texel's compare result, not the texel), then a wave given no
    /// assumed result is [`GATHER_NOT_GIVEN`]; else each active lane's
    /// four data VGPRs are set to that result. The T#, the coordinates
    /// (a NaN included), the level and the offset are not read.
    fn image_gather(&mut self, gather: &ImageGather) -> Result<(), Refusal> {
        if self.exec == 0 {
            return Ok(());
        }
        let (word, bits) = DEPTH_COMPARE_FUNC;
        if bits.get(self.sgprs[gather.sampler + word]) != DEPTH_COMPARE_NEVER {
            return Err(SAMPLER_FORM);
        }
        let value = self.gather_assumed.ok_or(GATHER_NOT_GIVEN)?;
        let exec = self.exec;
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            for texel in 0..GATHER_TEXELS {
                self.set_vgpr(gather.vdata + texel, lane, value);
            }
        }
        Ok(())
    }
}

impl Wave64 {
    /// The footprint of lane `lane`'s coordinates of `access`: measured from
    /// the lane's quad where the wave holds its lanes, else from the analytic
    /// gradient
    /// ([`Wave64::analytic_footprint`]); `None` where neither can be.
    ///
    /// A quad's derivatives are coarse, as Mesa's `ac_build_ddxy` forms
    /// them for the same hardware: along x lane 1 less lane 0, along y
    /// lane 2 less lane 0 (lanes 0, 1, 2 and 3 of a quad are its top
    /// left, top right, bottom left and bottom right pixels), in single
    /// floats. Those lanes are read whether active or not, as the console
    /// reads its helper lanes. The wave must hold them: a pixel's wave holds
    /// the lanes it was launched with, not its helpers, and a wave that is
    /// not a pixel's has no quads. A held lane outside EXEC holds what the
    /// console's would, since the wave runs its lanes' instructions as the
    /// console does; shortcut: a VGPR never written reads 0 here while the
    /// console's start value is unknown, upgrade by tracking written
    /// lanes if a shader is seen to derive from one.
    fn footprint(&self, access: &ImageAccess, lane: usize) -> Option<Footprint> {
        let held = if self.pixel_quads {
            self.launched_mask()
        } else {
            0
        };
        let left = lane - lane % QUAD_LANES;
        let [right, below] = [left + 1, left + 2];
        if ![left, right, below]
            .iter()
            .all(|lane| held >> lane & 1 == 1)
        {
            return self.analytic_footprint(access, lane);
        }
        let coords = |lane| {
            self.place(access, lane)
                .map(|held| ftz(f32::from_bits(held)))
        };
        let from = coords(left);
        Some([right, below].map(|to| {
            let mut by = coords(to);
            for (to, from) in by.iter_mut().zip(from) {
                *to = ftz(*to - from);
            }
            by[access.shape.axes()..].fill(0.0);
            by
        }))
    }

    /// The footprint of lane `lane`'s coordinates of `access` from their
    /// analytic gradients ([`derivative`]): `None` unless the wave was given
    /// its barycentrics' derivatives and each of their registers holds, in
    /// that lane, a p2 result of the p1 chain [`Tag::P2`] names, which a
    /// 16-bit coordinate is none of.
    fn analytic_footprint(&self, access: &ImageAccess, lane: usize) -> Option<Footprint> {
        let given = self.barycentric_derivatives.as_ref()?[lane].map(f32::from_bits);
        let [di_dx, dj_dx, di_dy, dj_dy] = given;
        let gradient = |reg: u8| {
            let Some(Tag::P2 { attr, chan }) = self.tag(reg, lane) else {
                return None;
            };
            let param = |p| f32::from_bits(self.attribute_param(attr, chan, p, lane));
            let (p10, p20) = (param(Param::P10), param(Param::P20));
            Some((
                derivative(p10, p20, di_dx, dj_dx),
                derivative(p10, p20, di_dy, dj_dy),
            ))
        };
        let mut by = Footprint::default();
        for (axis, reg) in access.derived()?.into_iter().enumerate() {
            (by[0][axis], by[1][axis]) = gradient(reg)?;
        }
        Some(by)
    }
}

#[cfg(test)]
mod tests;

/// `RESOURCE_LEVEL` (`SQ_IMG_RSRC_WORD2`), which Mesa sets to 1 for
/// gfx10 and gfx10.3 (`has_desc_resource_level`). The read ignores it.
const RESOURCE_LEVEL: Field = (2, Bits::bit(31));

impl Texture {
    /// The T# words of these fields, at Mesa's gfx10.3 field positions:
    /// [`Texture::of`]'s fields, `RESOURCE_LEVEL` 1, the rest 0 (no
    /// metadata; tuning fields such as `PERF_MOD`, which RADV sets to 4,
    /// left 0, as no hardware reads this T#). A value too wide for its field
    /// is cut, so the words read back as other fields; a caller that must
    /// not write such a T# compares `Texture::of(t.words())` with `t`.
    pub fn words(&self) -> [u32; 8] {
        let mut words = [0; 8];
        let mut put = |(word, bits): Field, value: u32| words[word] = bits.put(words[word], value);
        let base = self.base >> BASE_ADDRESS_SHIFT;
        let width_less_one = self.width.wrapping_sub(1);
        put(BASE_ADDRESS, base as u32);
        put(BASE_ADDRESS_HI, (base >> u32::BITS) as u32);
        put(FORMAT, self.format);
        put(WIDTH_LO, width_less_one);
        put(WIDTH_HI, width_less_one >> WIDTH_LO.1.width);
        put(HEIGHT, self.height.wrapping_sub(1));
        put(DEPTH, self.depth.wrapping_sub(1));
        put(BASE_ARRAY, self.base_layer);
        put(RESOURCE_LEVEL, 1);
        for (field, sel) in DST_SEL.into_iter().zip(self.dst_sel) {
            put(field, sel);
        }
        put(BASE_LEVEL, self.base_level);
        put(LAST_LEVEL, self.last_level);
        put(SW_MODE, self.sw_mode);
        put(TYPE, self.kind);
        words
    }
}
