//! What lowering an image access needs to know before it writes one
//! (docs/shader-draw-form.md §11.10; the image sample plan's PR 4 and its
//! second amendment): where the T# is loaded from, and whether each
//! coordinate comes straight from an interpolation, so a wave of one lane
//! can form its screen gradient from the barycentrics' derivatives. A
//! pixel's wave of its whole quad (§11.7) needs no such rule: it takes each
//! gradient from its lanes' coordinates.
//!
//! The lowered access (`emit.rs`) runs exactly as `anaconda_wave::image`
//! does, for the image the launch block names for its T#'s place: it
//! compares the T# the program loaded with the words the host checked that
//! image against ([`state::give_images`](crate::state::give_images)), reads
//! the S# from the SGPRs as the wave holds it, takes from an
//! `image_sample`'s footprint, or the level of detail an `image_sample_l`
//! gives, its levels and taps as [`anaconda_wave::image::Reads`] does, then
//! filters with the texture's `Load`, in host single floats in the
//! interpreter's order of operations ([`image_text`]). A load, a store and
//! the level-zero sample and gather do the same without either; a store
//! writes the image as an `RWTexture2D`, or the type of its shape, and an
//! atomic one declared of whole numbers. Direct3D has a program declare
//! whether a texture is of floats or of whole numbers, and which one a T#
//! names is known only as it runs, so an image loads or stores alone name is
//! declared as both, over the one view the host binds: the program asks the
//! T#'s format which to go through ([`INTEGER_IMAGE_REGISTER`]). A depth
//! compare filters its texels' compares in their place ([`compare_text`]).
//! The image bound is a view of every level the T# names, its base level
//! the view's first: a load of no level and the level-zero sample and gather
//! read that one, and a store is given no image of several. Where the lowering
//! cannot know what the interpreter does, it stops by name: the refusals
//! below are the lowering's own, as `emit::NO_CALLEE` is.
//!
//! The rule for the coordinates ([`coordinates`]) is the interpreter's
//! ([`anaconda_wave::input::Tag`]) made static, and stricter: it holds
//! only in the program's entry block, so a sample past a branch or a join
//! stops a wave of one lane here with `launch::LOD_FROM_QUAD` where the
//! interpreter's per-lane marks may still let it run.

use crate::compute::WRITABLE_MEMORY_REGISTERS;
use crate::emit::Reached;
use crate::mesh::READ_MEMORY_REGISTERS;
use crate::provenance::{destinations, ImageSources, Leaf};
use crate::state::{COMPUTE_REGIONS, IMAGE_DWORDS, LAUNCH_IMAGES, T_DWORDS};
use anaconda_rdna::table::Field;
use anaconda_rdna::{Instruction, Value, Wave};
use anaconda_wave::access::{Register, Source};
use anaconda_wave::image::{
    ImageAccess, ImageOp, ImageUse, Kept, Shape, Texels, ANISO_OVERRIDE, BASE_ARRAY, BASE_LEVEL,
    CLAMP, COMPARED_FORMATS, CUBE_FACES, CUBE_STEP, DEPTH, DEPTH_COMPARE_EQUAL, DEPTH_COMPARE_FUNC,
    DEPTH_COMPARE_GREATER, DEPTH_COMPARE_LESS, DST_SEL, FORMAT, FORMAT_16_UNORM, IMG_CUBE,
    INTEGER_FORMATS, LAST_LEVEL, LOD_BIAS, LOD_BIAS_SEC, LOD_BITS, LOG_BITS, MAX_ANISO_RATIO,
    MAX_LOD, MIN_LOD, MIP_FILTER, MIP_FILTER_LINEAR, MIP_FILTER_POINT, MOST_ANISO_RATIO,
    RATIO_ALLOWANCE, RECIPROCALS, SAMPLER_NOT_RUN, SEL_X, SINGLE_FORMATS, SNAP_LIMIT,
    STORED_FORMATS, SUBTEXEL_BITS, TEX_CLAMP_LAST_TEXEL, TEX_WRAP, TYPE, XY_FILTER_ANISO_BILINEAR,
    XY_FILTER_BILINEAR, XY_FILTER_POINT, XY_MAG_FILTER, XY_MIN_FILTER, Z_FILTER, Z_FILTER_LINEAR,
    Z_FILTER_POINT,
};
use anaconda_wave::input::{Interpolated, Read};
use anaconda_wave::scalar::exec_op;
use anaconda_wave::vector::INDEXED_DESTINATION;
use anaconda_wave::{base_name, Refusal};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// What the lowering stops an image access with when its T# is not one
/// scalar load's run of eight dwords: the host would not know where to read
/// it. One loaded so at an address the host cannot work out stops with what
/// that rests on ([`Leaf::refusal`](crate::provenance::Leaf::refusal)).
pub(crate) const DESCRIPTOR_NOT_TRACED: Refusal =
    Refusal::Unestablished("an image access whose T# is not the dwords of one scalar load");
/// What it stops each access with of an image a program both reads and
/// writes, which the host would have to bind twice: of a pixel program the
/// writes alone.
pub(crate) const READ_AND_STORED: Refusal =
    Refusal::Unestablished("an image one program both reads and stores to");
/// What it stops the accesses with of each image past the
/// [`IMAGES_READ`] and [`IMAGES_STORED`] a program is bound.
pub(crate) const TOO_MANY_IMAGES: Refusal =
    Refusal::Unestablished("more images than a program is bound");

/// What the lowering knows of one image access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Traced {
    /// Its image, as a place in [`ImageFacts::uses`].
    pub(crate) image: usize,
    /// The attribute and channel each coordinate its footprint is of, u
    /// first, is interpolated from, when [`coordinates`]' rule holds.
    pub(crate) coordinates: Option<Vec<(u8, u8)>>,
}

/// What the lowering knows of a program's image accesses.
#[derive(Clone, Debug, Default)]
pub(crate) struct ImageFacts {
    /// The images it names, each once: those it reads, in the order of
    /// their first accesses, then those it writes
    /// ([`Lowered::images`](crate::Lowered::images)).
    pub(crate) uses: Vec<ImageUse>,
    /// The shapes of image it makes a depth compare in.
    pub(crate) compared: BTreeSet<Shape>,
    /// Each access by dword, or the refusal it stops with.
    pub(crate) accesses: BTreeMap<usize, Result<Traced, Refusal>>,
}

/// What the lowering knows of the image accesses of `cases`, a first
/// lowering's; the barycentrics are launched in VGPR `barycentrics` and the
/// next, if at all. An access every wave is refused, as a store where no
/// image is written, does not count. Of an image a program both reads and
/// writes none does, but in `pixels`' waves the reads do, which their
/// programs ran before their writes did.
pub(crate) fn facts(
    cases: &BTreeMap<usize, Reached>,
    barycentrics: Option<u8>,
    pixels: bool,
) -> ImageFacts {
    let sources = ImageSources::of(cases);
    let mut named = Vec::new();
    for (&at, reached) in cases {
        let Some(inst) = &reached.case.inst else {
            continue;
        };
        let Ok(access) = ImageAccess::of(inst, base_name(inst.info.name)) else {
            continue;
        };
        if !reached.case.always {
            let site = sources.site(at, access.texture);
            named.push((
                at,
                access,
                site.map_err(Leaf::refusal).map(|site| ImageUse {
                    site,
                    shape: access.shape,
                    stored: access.op.writes(),
                    texels: Texels::Either,
                    sampled: false,
                    levels: false,
                }),
            ));
        }
    }
    // Its accesses are refused, so the host is not asked for it either.
    let refused_both_ways = |image: &ImageUse| {
        let other = ImageUse {
            stored: !image.stored,
            ..image.clone()
        };
        (image.stored || !pixels) && named.iter().any(|(.., image)| image.as_ref() == Ok(&other))
    };
    let mut uses: Vec<ImageUse> = Vec::new();
    for (stored, most) in [(false, IMAGES_READ), (true, IMAGES_STORED)] {
        let first = uses.len();
        for image in named.iter().filter_map(|(.., image)| image.as_ref().ok()) {
            let new = image.stored == stored && !uses.contains(image) && !refused_both_ways(image);
            if new && uses.len() - first < most {
                uses.push(image.clone());
            }
        }
    }
    let traced = |at, access: &ImageAccess, image: &ImageUse| {
        if refused_both_ways(image) {
            return Err(READ_AND_STORED);
        }
        let image = uses.iter().position(|used| used == image);
        Ok(Traced {
            image: image.ok_or(TOO_MANY_IMAGES)?,
            coordinates: access
                .derived()
                .and_then(|address| coordinates(cases, at, &address, barycentrics)),
        })
    };
    let accesses = named
        .iter()
        .map(|(at, access, image)| {
            let image = image.as_ref().map_err(|refusal| *refusal);
            (*at, image.and_then(|image| traced(*at, access, image)))
        })
        .collect();
    for (n, image) in uses.iter_mut().enumerate() {
        let of_it = named
            .iter()
            .filter(|(.., named)| named.as_ref() == Ok(image));
        let (mut sampled, mut levels) = (false, false);
        let mut texels = Texels::Floats;
        for (_, access, _) in of_it {
            sampled |= access.op.samples_levels();
            levels |= access.op.takes_levels();
            texels = match access.op {
                ImageOp::Atomic(_) => Texels::Counted,
                // A read past the registers of whole numbers is of floats alone.
                op if op.samples() || !image.stored && n >= INTEGER_IMAGES_READ => texels,
                _ if texels == Texels::Floats => Texels::Either,
                _ => texels,
            };
        }
        (image.sampled, image.levels, image.texels) = (sampled, levels, texels);
    }
    let compares = named.iter().map(|(_, access, _)| access);
    let compares = compares.filter(|access| access.op == ImageOp::CompareZero);
    ImageFacts {
        uses,
        compared: compares.map(|access| access.shape).collect(),
        accesses,
    }
}

/// The attribute and channel each of the coordinates in VGPRs `address`
/// is interpolated from at the image sample at dword `at`, when
/// the interpreter's marks ([`anaconda_wave::input::Tag::P2`]) are sure to
/// hold for every lane the sample runs: `None` unless
///
/// - the sample is in the entry block: every case from dword 0 to it has
///   one successor and no other case goes into that run;
/// - the last write to each coordinate register there is a
///   `v_interp_p2_f32` on J (`barycentrics + 1`) of one attribute channel,
///   and the register's write before that a `v_interp_p1_f32` of the same
///   channel on I (`barycentrics`), with I unwritten before the p1 and J
///   before the p2;
/// - EXEC is not written between the p1 and the p2, and between the p2 and
///   the sample only narrowed (`s_and_b64 exec, exec, s[n:n+1]`, or
///   `s_and_b32 exec_lo, exec_lo, sn` in a wave of 32 lanes), so a lane
///   active at the sample ran both.
pub(crate) fn coordinates(
    cases: &BTreeMap<usize, Reached>,
    at: usize,
    address: &[u8],
    barycentrics: Option<u8>,
) -> Option<Vec<(u8, u8)>> {
    let i = barycentrics?;
    let j = i.checked_add(1)?;
    let path = entry_path(cases, at)?;
    let insts: Vec<&Instruction> = path
        .iter()
        .map(|dword| cases.get(dword)?.case.inst.as_ref())
        .collect::<Option<_>>()?;
    let interpolated = |inst: &Instruction| Interpolated::of(inst, base_name(inst.info.name)).ok();
    let channel = |reg: u8| -> Option<(u8, u8)> {
        let p2_at = insts.iter().rposition(|inst| writes_vgpr(inst, reg))?;
        let p2 = interpolated(insts[p2_at])?;
        let p1_at = insts[..p2_at]
            .iter()
            .rposition(|inst| writes_vgpr(inst, reg))?;
        let p1 = interpolated(insts[p1_at])?;
        let chained = matches!(p1.read, Read::P1 { i: from } if from == i)
            && matches!(p2.read, Read::P2 { j: from } if from == j)
            && (p1.attr, p1.chan) == (p2.attr, p2.chan);
        let given = !insts[..p1_at].iter().any(|inst| writes_vgpr(inst, i))
            && !insts[..p2_at].iter().any(|inst| writes_vgpr(inst, j));
        let steady = !insts[p1_at + 1..p2_at].iter().any(|inst| writes_exec(inst))
            && insts[p2_at + 1..]
                .iter()
                .all(|inst| !writes_exec(inst) || narrows_exec(inst));
        (chained && given && steady).then_some((p2.attr, p2.chan))
    };
    address.iter().map(|reg| channel(*reg)).collect()
}

/// The dwords from dword 0 up to, not including, `at`, when they are one
/// run every wave takes to `at` and no other case of `cases` goes into
/// that run or to `at`.
fn entry_path(cases: &BTreeMap<usize, Reached>, at: usize) -> Option<Vec<usize>> {
    let mut path = Vec::new();
    let mut here = 0;
    while here != at {
        if path.len() > cases.len() {
            return None;
        }
        let [next] = cases.get(&here)?.successors.as_slice() else {
            return None;
        };
        path.push(here);
        here = *next;
    }
    // Each dword of the run, and `at`, with the one case that may go to it.
    let mut before: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    let mut last = None;
    for &dword in path.iter().chain([&at]) {
        before.insert(dword, last);
        last = Some(dword);
    }
    let joins = cases.iter().any(|(&from, reached)| {
        let edges = reached.successors.iter().chain(&reached.called);
        edges
            .into_iter()
            .any(|to| before.get(to).is_some_and(|allowed| *allowed != Some(from)))
    });
    (!joins).then_some(path)
}

/// Whether `inst` may write VGPR `reg`: as a destination, as the one an
/// index in M0 names, or as a memory instruction's data (a store's data
/// counts too, which errs on the safe side).
fn writes_vgpr(inst: &Instruction, reg: u8) -> bool {
    let any = base_name(inst.info.name) == INDEXED_DESTINATION;
    let written = destinations(inst)
        .into_iter()
        .chain(inst.operand(Field::Vdata));
    any || written.into_iter().any(|op| {
        matches!(op.value, Value::Vgpr { first, count }
            if (u16::from(first)..u16::from(first) + u16::from(count)).contains(&u16::from(reg)))
    })
}

/// Whether `inst` may write EXEC: a destination naming it, an EXEC
/// operation (`s_and_saveexec_b64` and the others), or a `v_cmpx`.
pub(crate) fn writes_exec(inst: &Instruction) -> bool {
    let name = base_name(inst.info.name);
    let named = destinations(inst).into_iter().any(|op| {
        Register::written(inst, op)
            .is_ok_and(|(register, _)| matches!(register, Register::ExecLo | Register::ExecHi))
    });
    named || name.starts_with("v_cmpx") || exec_op(inst).is_some()
}

/// Whether `inst` is `s_and_b64 exec, exec, s` (either order), or in a
/// wave of 32 lanes `s_and_b32` of its one dword of EXEC: EXEC narrowed,
/// never widened.
fn narrows_exec(inst: &Instruction) -> bool {
    let whole = inst.wave == Wave::Wave64;
    let is_exec = |op| {
        matches!(
            Source::of(inst, op),
            Ok((Source::Register(Register::ExecLo), wide)) if wide == whole
        )
    };
    let [dst, a, b] = inst.operands.as_slice() else {
        return false;
    };
    let to_exec = matches!(
        Register::written(inst, dst),
        Ok((Register::ExecLo, wide)) if wide == whole
    );
    let name = base_name(inst.info.name);
    matches!(name, "s_and_b32" | "s_and_b64") && to_exec && (is_exec(a) || is_exec(b))
}

/// The SRV register of the first image a program reads (`image0`), each
/// other at the next: after every other SRV an entry declares but a mesh
/// shader's waves' later regions
/// ([`READ_MEMORY_REGISTERS`](crate::READ_MEMORY_REGISTERS)), so the host
/// binds them as one range of a descriptor table.
pub const IMAGE_REGISTER: u8 = crate::SHAPE_ARGS_REGISTER + 1;
/// The UAV register of the first image a compute or pixel program stores to
/// (`stored0`), each other at the next: after the last of
/// [`WRITABLE_MEMORY_REGISTERS`].
pub const WRITABLE_IMAGE_REGISTER: u8 = 1 + WRITABLE_MEMORY_REGISTERS[COMPUTE_REGIONS - 1];
/// The SRV register an image a program reads is at again, as one of whole
/// numbers: image `n`'s is `n` past it, after every other an entry declares.
/// The host gives both registers the same view.
pub const INTEGER_IMAGE_REGISTER: u8 = 1 + READ_MEMORY_REGISTERS[COMPUTE_REGIONS - 1];
/// The images at such a register: as many as Direct3D's 128 leave room for.
// shortcut: an image past them may be one of floats alone, and no scene's
// program reads as many.
pub const INTEGER_IMAGES_READ: usize = 128 - INTEGER_IMAGE_REGISTER as usize;
/// The UAV register an image a compute or pixel program stores to is at again, as
/// [`INTEGER_IMAGE_REGISTER`] is for one it reads.
pub const WRITABLE_INTEGER_IMAGE_REGISTER: u8 = WRITABLE_IMAGE_REGISTER + IMAGES_STORED as u8;
/// The images a program is bound to read at most. The most a scene's
/// program reads is 41.
pub const IMAGES_READ: usize = 64;
/// The images a program is bound to store to at most. The most a scene's
/// program stores to is 11.
pub const IMAGES_STORED: usize = 16;

/// The name of image `n` of `uses` in the text.
pub(crate) fn image_name(uses: &[ImageUse], n: usize) -> String {
    match uses[n].stored {
        false => format!("image{n}"),
        true => format!("stored{}", n - images_read(uses)),
    }
}

/// The name image `name` has as one of whole numbers, where it is declared
/// as both.
pub(crate) fn integers_name(name: &str) -> String {
    format!("{name}_integers")
}

/// How many of `uses` are read: the first of them.
pub fn images_read(uses: &[ImageUse]) -> usize {
    uses.iter().filter(|image| !image.stored).count()
}

/// A constant of each field's dword, shift and bits, as `image_field` reads
/// one.
fn fields_text(fields: &[(&str, anaconda_wave::image::Field)]) -> String {
    let mut text = String::new();
    for (name, (word, bits)) in fields {
        let (shift, mask) = (bits.shift, bits.mask() >> bits.shift);
        let _ = writeln!(
            text,
            "static const uint3 {name} = uint3({word}u, {shift}u, {mask}u);"
        );
    }
    text
}

/// The declarations and helpers a program of these `facts` adds after the
/// prelude: each image, what the launch block says of it, the filters and what
/// a footprint chooses, for a depth compare its own ([`compare_text`]), for
/// one that may be of whole numbers whether it is ([`integers_text`]), and for
/// a store what the format holds ([`stored_text`]).
pub(crate) fn image_text(facts: &ImageFacts) -> String {
    let uses = &facts.uses;
    let mut text = String::new();
    for (n, image) in uses.iter().enumerate() {
        let (name, dimension) = (image_name(uses, n), dimension(image.shape));
        let (texture, [register, integers], n) = match image.stored {
            false => (
                "Texture",
                [IMAGE_REGISTER, INTEGER_IMAGE_REGISTER].map(|r| ('t', r)),
                n,
            ),
            true => (
                "RWTexture",
                [WRITABLE_IMAGE_REGISTER, WRITABLE_INTEGER_IMAGE_REGISTER].map(|r| ('u', r)),
                n - images_read(uses),
            ),
        };
        let mut declare = |texel: &str, name: &str, (class, first): (char, u8)| {
            let at = usize::from(first) + n;
            let _ = writeln!(
                text,
                "{texture}{dimension}<{texel}> {name} : register({class}{at});"
            );
        };
        declare("float4", &name, register);
        if image.texels != Texels::Floats {
            // One channel where it is written: an atomic runs on no other,
            // and the integer formats of `STORED_FORMATS` hold no more.
            let texel = if image.stored { "uint" } else { "uint4" };
            declare(texel, &integers_name(&name), integers);
        }
    }
    let field = |(_, bits): anaconda_wave::image::Field| bits;
    for (name, value) in [
        ("LAUNCH_IMAGES", LAUNCH_IMAGES as u32),
        ("IMAGE_DWORDS", IMAGE_DWORDS as u32),
        ("T_DWORDS", T_DWORDS as u32),
        ("SAMPLER_NOT_RUN", SAMPLER_NOT_RUN),
        ("CLAMP_X_SHIFT", field(CLAMP[0]).shift),
        ("CLAMP_Y_SHIFT", field(CLAMP[1]).shift),
        ("CLAMP_Z_SHIFT", field(CLAMP[2]).shift),
        (
            "CLAMP_BITS",
            field(CLAMP[0]).mask() >> field(CLAMP[0]).shift,
        ),
        ("TEX_WRAP", TEX_WRAP),
        ("TEX_CLAMP_LAST_TEXEL", TEX_CLAMP_LAST_TEXEL),
        ("XY_POINT", XY_FILTER_POINT),
        ("XY_BILINEAR", XY_FILTER_BILINEAR),
        ("XY_ANISO_BILINEAR", XY_FILTER_ANISO_BILINEAR),
        ("Z_POINT", Z_FILTER_POINT),
        ("Z_LINEAR", Z_FILTER_LINEAR),
        // A wrapped coordinate at least this large stops the lane.
        ("IMAGE_SNAP_LIMIT", SNAP_LIMIT.to_bits()),
        ("IMAGE_RATIO_ALLOWANCE", RATIO_ALLOWANCE.to_bits()),
        ("SUBTEXEL_BITS", SUBTEXEL_BITS),
        ("SUBTEXEL_STEPS", 1 << SUBTEXEL_BITS),
        ("MIP_POINT", MIP_FILTER_POINT),
        ("MIP_LINEAR", MIP_FILTER_LINEAR),
        ("MOST_ANISO_RATIO", MOST_ANISO_RATIO),
        ("IMAGE_LOG_BITS", LOG_BITS),
        ("IMAGE_LOD_BITS", LOD_BITS),
        ("IMAGE_LOD_STEP", (1.0 / (1 << LOD_BITS) as f32).to_bits()),
    ] {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    text += &fields_text(&[
        ("IMAGE_FORMAT", FORMAT),
        ("BASE_LEVEL", BASE_LEVEL),
        ("LAST_LEVEL", LAST_LEVEL),
        ("DEPTH", DEPTH),
        ("BASE_ARRAY", BASE_ARRAY),
        ("MAX_ANISO_RATIO", MAX_ANISO_RATIO),
        ("ANISO_OVERRIDE", ANISO_OVERRIDE),
        ("MIN_LOD", MIN_LOD),
        ("MAX_LOD", MAX_LOD),
        ("LOD_BIAS", LOD_BIAS),
        ("LOD_BIAS_SEC", LOD_BIAS_SEC),
        ("XY_MAG_FILTER", XY_MAG_FILTER),
        ("XY_MIN_FILTER", XY_MIN_FILTER),
        ("MIP_FILTER", MIP_FILTER),
        ("Z_FILTER", Z_FILTER),
    ]);
    // By their bits: a compiler may read a decimal another way.
    let reciprocals = RECIPROCALS.map(|of| format!("{}u", of.to_bits()));
    let _ = writeln!(
        text,
        "static const uint RECIPROCALS[{}] = {{{}}};",
        reciprocals.len(),
        reciprocals.join(", ")
    );
    text += IMAGE_HELPERS;
    let mut shapes: Vec<Shape> = uses
        .iter()
        .filter(|image| !image.stored)
        .map(|image| image.shape)
        .collect();
    shapes.sort();
    shapes.dedup();
    text.extend(shapes.into_iter().map(filters));
    if !facts.compared.is_empty() {
        text += &compare_text(&facts.compared);
    }
    if uses.iter().any(|image| image.texels != Texels::Floats) {
        text += &integers_text();
    }
    if images_read(uses) < uses.len() {
        text += &stored_text();
    }
    text
}

/// Whether the HLSL local `format` is one of `formats`.
fn of_formats(formats: &[u32]) -> String {
    let each: Vec<_> = formats.iter().map(|f| format!("format == {f}u")).collect();
    each.join(" || ")
}

/// The helper `image_integers`: whether the T# at a state dword names an image
/// of whole numbers.
fn integers_text() -> String {
    format!(
        "
// Whether the T# at state dword `at` names an image of whole numbers.
bool image_integers(uint at)
{{
    uint format = image_field(at, IMAGE_FORMAT);
    return {};
}}
",
        of_formats(&INTEGER_FORMATS)
    )
}

/// The helper `image_narrowed`, for a program that reads an image as 16 bits
/// a result (`anaconda_wave::image::Texture::narrowed`).
pub(crate) fn narrowed_text() -> String {
    format!(
        "
// The 16 bits a read of the image whose T# is at state dword `at` makes of
// `value`, a result of 32 bits.
uint image_narrowed(uint at, uint value)
{{
    uint format = image_field(at, IMAGE_FORMAT);
    bool whole = {};
    bool single = {};
    return whole ? min(value, {}u) : half_rounded(value, single);
}}
",
        of_formats(&INTEGER_FORMATS),
        of_formats(&SINGLE_FORMATS),
        u16::MAX
    )
}

/// What HLSL calls a texture of `shape`, after `Texture` or `RWTexture`.
fn dimension(shape: Shape) -> &'static str {
    match shape {
        Shape::Line => "1D",
        Shape::Plane => "2D",
        Shape::Volume => "3D",
        Shape::Layers => "2DArray",
    }
}

/// The helper that blends texels of an image of `shape`, overloaded by its
/// type: `image_blended`, or for one that `compares` `image_compared`, which
/// blends what each texel's depth compare gives.
fn blended(shape: Shape, compares: bool) -> String {
    let texture = format!("Texture{}<float4>", dimension(shape));
    let slice = match shape {
        Shape::Line | Shape::Plane => "",
        Shape::Volume | Shape::Layers => "uint slice, ",
    };
    // Where the texel of a column and a row of `corners` is.
    let texel = |at: &str| match shape {
        Shape::Line => format!("int2(corners.{}, level)", &at[..1]),
        Shape::Plane => format!("int3(corners.{at}, level)"),
        Shape::Volume | Shape::Layers => format!("int4(corners.{at}, slice, level)"),
    };
    let load = |name: &str, at| {
        let bits = format!("asuint(image.Load({}))", texel(at));
        match compares {
            true => format!("    uint4 {name} = image_passed({bits}, compare);\n"),
            false => format!("    uint4 {name} = {bits};\n"),
        }
    };
    let row = load("t00", "xz") + &load("t10", "yz");
    let blend = match shape {
        // No blend along y: of one row with itself it is a NaN at an infinity.
        Shape::Line => format!("{row}    return blends ? image_mixed(t00, t10, w.x) : t00;\n"),
        _ => format!(
            "{row}{}{}    uint4 top = image_mixed(t00, t10, w.x);
    uint4 bottom = image_mixed(t01, t11, w.x);
    return blends ? image_mixed(top, bottom, w.y) : t00;
",
            load("t01", "xw"),
            load("t11", "yw"),
        ),
    };
    let (name, compare) = match compares {
        true => ("image_compared", ", uint3 compare"),
        false => ("image_blended", ""),
    };
    format!(
        "
// The blend of the texels at `corners` of level `level`
// (anaconda_wave::image::bilinear); with no blend the first, its bits as
// they are.
uint4 {name}({texture} image, uint level, {slice}uint4 corners, float2 w, bool blends{compare})
{{
{blend}}}
"
    )
}

/// The helper `image_gathered` for an image of `shape`, overloaded by its type;
/// none for one no gather is run of.
fn gathered(shape: Shape) -> String {
    let (slice, at) = match shape {
        Shape::Plane => ("", "int3(corners.xx, 0)"),
        Shape::Layers => ("uint slice, ", "int4(corners.xx, slice, 0)"),
        Shape::Line | Shape::Volume => return String::new(),
    };
    let texels = ["xw", "yw", "yz", "xz"]
        .map(|corner| format!("        image.Load({})[c]", at.replace("xx", corner)));
    format!(
        "
// Channel `c` of the texels at `corners` of the base level in a gather's
// order: lower left, lower right, upper right, upper left.
uint4 image_gathered(Texture{}<float4> image, {slice}uint4 corners, uint c)
{{
    float4 texels = float4(
{});
    return asuint(texels);
}}
",
        dimension(shape),
        texels.join(",\n")
    )
}

/// The helpers that read an image of `shape`, overloaded by its type: the
/// third coordinate of one that has it comes after the first two, and its
/// depth after its sides.
fn filters(shape: Shape) -> String {
    let texture = format!("Texture{}<float4>", dimension(shape));
    let (size, plane) = match shape {
        Shape::Line | Shape::Plane => ("uint2", ""),
        Shape::Volume | Shape::Layers => ("uint3", ".xy"),
    };
    let layer = match shape {
        Shape::Layers => {
            "    uint slice;\n    lost += image_layer(coord.z, dims.z, slice) ? 0u : 1u;\n"
        }
        _ => "",
    };
    let next = match shape {
        Shape::Line | Shape::Plane => "            uint4 next = image_blended(image, level, corners, w, blends);\n",
        Shape::Layers => "            uint4 next = image_blended(image, level, slice, corners, w, blends);\n",
        Shape::Volume => "            uint2 slices;
            float wz;
            lost += image_taps(coord.z, max(dims.z >> level, 1u), (s >> CLAMP_Z_SHIFT) & CLAMP_BITS, blends, 0, slices, wz) ? 0u : 1u;
            uint4 next = image_blended(image, level, slices.x, corners, w, blends);
            uint4 behind = image_blended(image, level, slices.y, corners, w, blends);
            next = blends ? image_mixed(next, behind, wz) : next;
",
    };
    let helpers = format!(
        "
// The channels a filter gives at the single-float bits `coord` for what
// `reads` says (anaconda_wave::image::Filter::taps), of an image whose base
// level is `dims` texels: each tap the blend of its levels, and blended into
// the mean of those before it. False as image_taps is.
bool image_filtered({texture} image, {size} coord, {size} dims, uint s, bool blends, ImageReads reads, out uint4 mean)
{{
    // Counted, as FXC takes a bool kept through a loop of one pass for true.
    uint lost = 0u;
{layer}    mean = uint4(0u, 0u, 0u, 0u);
    uint levels = reads.levels.x == reads.levels.y ? 1u : 2u;
    [loop] for (uint tap = 1u; tap <= reads.taps; tap++)
    {{
        precise float place = float(tap) * asfloat(RECIPROCALS[reads.taps + 1u]) - 0.5f;
        precise float2 moved = asfloat(coord{plane}) + reads.across * place;
        uint4 texel = uint4(0u, 0u, 0u, 0u);
        [loop] for (uint i = 0u; i < levels; i++)
        {{
            uint level = reads.levels[i];
            uint4 corners;
            float2 w;
            lost += image_corners(asuint(moved), max(dims{plane} >> level, 1u), s, blends, int2(0, 0), corners, w) ? 0u : 1u;
{next}            texel = i == 0u ? next : image_mixed(texel, next, reads.weight);
        }}
        mean = tap == 1u ? texel : image_mixed(mean, texel, asfloat(RECIPROCALS[tap]));
    }}
    return lost == 0u;
}}
"
    );
    let faces = match shape {
        Shape::Layers => faces_text(),
        _ => String::new(),
    };
    blended(shape, false) + &helpers + &gathered(shape) + &faces
}

/// The helpers of a read of an array that may be a cube map's faces.
fn faces_text() -> String {
    format!(
        "{}
// Whether the T# at state dword `at` is a cube map's.
bool image_cube(uint at)
{{
    return image_field(at, IMAGE_TYPE) == {IMG_CUBE}u;
}}

// The first dword of an S# that holds x and y to the image's edges.
static const uint IMAGE_HELD = TEX_CLAMP_LAST_TEXEL << CLAMP_X_SHIFT | TEX_CLAMP_LAST_TEXEL << CLAMP_Y_SHIFT;

// Makes `at`, the coordinates of a sample, those in the array of its `faces` if
// it is of a cube map (anaconda_wave::image::on_face). False for some on no
// face, found by their bits, as a compiler may drop a NaN.
bool image_on_face(bool cube, uint faces, inout uint3 at)
{{
    float named = round(asfloat(at.z));
    bool on = !is_nan(at.z) && named >= 0.0f && named < float(faces / {CUBE_FACES}u * {CUBE_STEP}u);
    uint n = on ? uint(named) : 0u;
    on = on && n % {CUBE_STEP}u < {CUBE_FACES}u && all(at.xy - FLOAT_ONE <= {}u);
    precise float2 across = asfloat(at.xy) - 1.0f;
    uint3 layered = uint3(asuint(across), asuint(float(n / {CUBE_STEP}u * {CUBE_FACES}u + n % {CUBE_STEP}u)));
    at = cube ? layered : at;
    return !cube || on;
}}
",
        fields_text(&[("IMAGE_TYPE", TYPE)]),
        2f32.to_bits() - 1f32.to_bits(),
    )
}

/// The helpers of an `image_sample_c_lz` of an image of one of `shapes`:
/// whether it runs through a T#, the depth compare of one texel
/// ([`anaconda_wave::image::compared`]) and the blend of those. Floats are
/// compared as the integers that stand in their order, as a compiler may
/// take a compare of a NaN either way and a driver may keep a denormal.
fn compare_text(shapes: &BTreeSet<Shape>) -> String {
    let mut text = fields_text(&[
        ("IMAGE_SEL_X", DST_SEL[0]),
        ("DEPTH_COMPARE_FUNC", DEPTH_COMPARE_FUNC),
    ]);
    let run = COMPARED_FORMATS.map(|format| format!("format == {format}u"));
    let _ = write!(
        text,
        "
// Whether a depth compare runs through the T# at state dword `at`.
bool image_compares(uint at)
{{
    uint format = image_field(at, IMAGE_FORMAT);
    return ({}) && image_field(at, IMAGE_SEL_X) == {SEL_X}u;
}}

// The single-float bits `value` as a depth of format `format`, by its place
// among them: of 16_UNORM the step it is stored as, else the float's, a
// denormal a zero and both zeros one.
int image_depth(uint value, uint format)
{{
    precise float nearest = floor(saturate(asfloat(value)) * {:?}f + 0.5f);
    uint magnitude = (value & 0x7f800000u) == 0u ? 0u : value & 0x7fffffffu;
    int single = value >> 31u != 0u ? -int(magnitude) : int(magnitude);
    return format == {FORMAT_16_UNORM}u ? int(nearest) : single;
}}

// 1.0 in the red channel if `compare` holds of `texel`'s, else 0: its
// DEPTH_COMPARE_FUNC, the image's format and the reference
// (anaconda_wave::image::compared).
uint4 image_passed(uint4 texel, uint3 compare)
{{
    int reference = image_depth(compare.z, compare.y);
    int depth = image_depth(texel.x, compare.y);
    uint stands = reference < depth ? {DEPTH_COMPARE_LESS}u : reference == depth ? {DEPTH_COMPARE_EQUAL}u : {DEPTH_COMPARE_GREATER}u;
    if (compare.y != {FORMAT_16_UNORM}u && (is_nan(compare.z) || is_nan(texel.x)))
    {{
        stands = {}u;
    }}
    return uint4((compare.x & stands) == stands ? FLOAT_ONE : 0u, 0u, 0u, 0u);
}}
",
        run.join(" || "),
        f32::from(u16::MAX),
        DEPTH_COMPARE_LESS | DEPTH_COMPARE_GREATER,
    );
    text.extend(shapes.iter().map(|shape| blended(*shape, true)));
    text
}

/// The helper `image_stored`: `value` as a store writes it to an image of
/// the format a T#'s dword `word` names. A normalized channel is made the
/// step it is nearest here, in [`Kept::stored`]'s order of single-float
/// operations, as Direct3D lets a host's own conversion be 0.6 of a step
/// off; a host must round to a small float as that rule does. And
/// `image_integers_stored`, the same for an image of whole numbers.
fn stored_text() -> String {
    let steps = STORED_FORMATS
        .iter()
        .filter_map(|(format, channels)| match channels[0] {
            Kept::Step(steps) => Some(format!("format == {format}u ? {steps:?}f : ")),
            _ => None,
        });
    let most = STORED_FORMATS
        .iter()
        .filter_map(|(format, channels)| match channels[0] {
            Kept::Whole(most) => Some(format!("format == {format}u ? {most}u : ")),
            _ => None,
        });
    format!(
        "
// A texel stored through a T# with this second dword: each channel of a
// normalized format the step of it nearest (sample.rs).
float4 image_stored(uint word, uint4 value)
{{
    uint format = (word >> {}u) & {:#x}u;
    float steps = {}0.0f;
    precise float4 nearest = floor(saturate(asfloat(value)) * steps + 0.5f) / max(steps, 1.0f);
    return steps != 0.0f ? nearest : asfloat(value);
}}

// The same of an image of whole numbers, through the T# at state dword `at`:
// not past the most its format holds.
uint image_integers_stored(uint at, uint value)
{{
    uint format = image_field(at, IMAGE_FORMAT);
    uint most = {}0u;
    return min(value, most);
}}
",
        FORMAT.1.shift,
        FORMAT.1.mask() >> FORMAT.1.shift,
        steps.collect::<String>(),
        most.collect::<String>(),
    )
}

/// What every image access is made of (`emit.rs`). Single floats,
/// `precise` so FXC fuses nothing; D3D flushes every denormal input and
/// result, as the interpreter's `ftz` does.
const IMAGE_HELPERS: &str = "
// Where the launch block keeps the place of the entry's list of images
// (state::give_images): a pixel entry's main sets its own.
static uint images_at = LAUNCH_IMAGES;

// Whether the host gave image `n` of the entry for the T# at state dword
// `t`, and its size.
bool image_given(uint n, uint t, out uint2 dims)
{
    dims = uint2(0u, 0u);
    bool same = true;
    uint list = launch[images_at];
    // With no list the block has no header to read.
    [branch] if (list != 0u)
    {
        uint at = list + n * IMAGE_DWORDS;
        dims = uint2(launch[at + T_DWORDS], launch[at + T_DWORDS + 1u]);
        // Written out: DXC goes over the whole entry again for each loop it
        // unrolls.
        uint4 low = uint4(launch[at], launch[at + 1u], launch[at + 2u], launch[at + 3u])
            ^ uint4(ld(t), ld(t + 1u), ld(t + 2u), ld(t + 3u));
        uint4 high = uint4(launch[at + 4u], launch[at + 5u], launch[at + 6u], launch[at + 7u])
            ^ uint4(ld(t + 4u), ld(t + 5u), ld(t + 6u), ld(t + 7u));
        same = !any(low | high);
    }
    return same && dims.x != 0u;
}

// A field of the T# or S# at state dword `at`: its dword, shift and bits.
uint image_field(uint at, uint3 field)
{
    return (ld(at + field.x) >> field.y) & field.z;
}

// Whether an access runs through an S# of first dword `s`, its filters
// aside (`check` of anaconda_wave::image).
bool image_sampler_run(uint s)
{
    uint x = (s >> CLAMP_X_SHIFT) & CLAMP_BITS;
    uint y = (s >> CLAMP_Y_SHIFT) & CLAMP_BITS;
    bool x_run = x == TEX_WRAP || x == TEX_CLAMP_LAST_TEXEL;
    bool y_run = y == TEX_WRAP || y == TEX_CLAMP_LAST_TEXEL;
    return (s & SAMPLER_NOT_RUN) == 0u && x_run && y_run;
}

// Whether a sample of a 3D image runs through the S# at state dword `at`:
// z is addressed as x and y may be, and filtered as they are.
bool image_z_run(uint at)
{
    uint how = (ld(at) >> CLAMP_Z_SHIFT) & CLAMP_BITS;
    uint z = image_field(at, Z_FILTER);
    bool points = image_field(at, XY_MIN_FILTER) == XY_POINT;
    bool follows = z == 0u || (points ? z == Z_POINT : z == Z_LINEAR);
    return (how == TEX_WRAP || how == TEX_CLAMP_LAST_TEXEL) && follows;
}

// The filter of a sample through the S# at state dword `at`: IMAGE_POINT,
// IMAGE_BLENDS, IMAGE_MIXED for one of each, which the level of detail
// chooses between, or IMAGE_NOT_RUN.
static const uint IMAGE_POINT = 0u;
static const uint IMAGE_BLENDS = 1u;
static const uint IMAGE_MIXED = 2u;
static const uint IMAGE_NOT_RUN = 3u;
uint image_filter(uint at)
{
    uint mag = image_field(at, XY_MAG_FILTER);
    uint min_ = image_field(at, XY_MIN_FILTER);
    bool mag_blends = mag == XY_BILINEAR || mag == XY_ANISO_BILINEAR;
    bool min_blends = min_ == XY_BILINEAR || min_ == XY_ANISO_BILINEAR;
    bool run = (mag_blends || mag == XY_POINT) && (min_blends || min_ == XY_POINT);
    uint same = mag_blends ? IMAGE_BLENDS : IMAGE_POINT;
    return !run ? IMAGE_NOT_RUN : (mag_blends == min_blends ? same : IMAGE_MIXED);
}

// Texel `texel` along an axis of `size` texels, by addressing `how`.
uint image_index(int texel, uint size, uint how)
{
    uint wrapped = texel >= 0 ? uint(texel) % size : size - 1u - uint(-1 - texel) % size;
    return how == TEX_WRAP ? wrapped : uint(clamp(texel, 0, int(size) - 1));
}

// The two texels a sample at single-float bits `coord` reads along an axis
// and the weight of the second, as anaconda_wave::image::bilinear_taps
// gives them in its order of operations, `over` texels on; or with no blend
// the one texel of its point. False for a NaN coordinate or one too large to
// snap. A NaN is found by its bits: clamps and compares may drop it. The snap
// to a step is done in integers, which is exact below IMAGE_SNAP_LIMIT.
bool image_taps(uint coord, uint size, uint how, bool blends, int over, out uint2 taps, out float weight)
{
    // By its bits, as a shader model 6 driver may keep a denormal.
    if ((coord & 0x7f800000u) == 0u)
    {
        coord &= 0x80000000u;
    }
    precise float scaled = asfloat(coord) * float(size);
    if (blends)
    {
        scaled = scaled - 0.5f;
    }
    bool nan = (asuint(scaled) & 0x7fffffffu) > 0x7f800000u;
    if (how != TEX_WRAP)
    {
        scaled = clamp(scaled, float(-1 - over), float(int(size) - over));
    }
    precise float fixed = blends ? round(scaled * float(SUBTEXEL_STEPS)) : floor(scaled);
    int q = int(fixed);
    int first = blends ? q >> SUBTEXEL_BITS : q;
    taps = uint2(image_index(first + over, size, how), image_index(first + over + 1, size, how));
    weight = blends ? float(uint(q) & (SUBTEXEL_STEPS - 1u)) / float(SUBTEXEL_STEPS) : 0.0f;
    return !nan && abs(fixed) < asfloat(IMAGE_SNAP_LIMIT);
}

// The layer the single-float bits `coord` name in an array of `layers`: the
// nearest, a tie to the even one (anaconda_wave::image::layer). False for a
// NaN.
bool image_layer(uint coord, uint layers, out uint layer)
{
    layer = uint(clamp(round(asfloat(coord)), 0.0f, float(layers - 1u)));
    return !is_nan(coord);
}

// The columns (xy) and rows (zw) of the texels `over` from those round the
// single-float bits `coord`, and the weights of the second of each, through an
// S# of first dword `s`; false as image_taps is.
bool image_corners(uint2 coord, uint2 dims, uint s, bool blends, int2 over, out uint4 corners, out float2 w)
{
    uint2 columns;
    uint2 rows;
    bool x = image_taps(coord.x, dims.x, (s >> CLAMP_X_SHIFT) & CLAMP_BITS, blends, over.x, columns, w.x);
    bool y = image_taps(coord.y, dims.y, (s >> CLAMP_Y_SHIFT) & CLAMP_BITS, blends, over.y, rows, w.y);
    corners = uint4(columns, rows);
    return x && y;
}

// Texels `a` and `b` blended by weight `w` of `b`, as
// anaconda_wave::image::blend does in its order of operations.
uint4 image_mixed(uint4 a, uint4 b, float w)
{
    precise float4 mixed = asfloat(a) + (asfloat(b) - asfloat(a)) * w;
    return asuint(mixed);
}

// The base-2 logarithm of `value`'s magnitude in steps of
// 2^-IMAGE_LOG_BITS, as anaconda_wave::image::log2 works it: by squaring, as
// a host's own may be off. Of 0 or a denormal that of its exponent field, not
// LOG_OF_ZERO: a level of detail from either is below 0 with the largest
// biases added.
int image_log2(float value)
{
    uint bits = asuint(value);
    int steps = int(float_exponent(bits)) - int(FLOAT_BIAS);
    precise float rest = asfloat((bits & FLOAT_FRACTION) | FLOAT_ONE);
    [loop] for (uint i = 0u; i < IMAGE_LOG_BITS; i++)
    {
        rest = rest * rest;
        bool over = rest >= 2.0f;
        steps = steps * 2 + int(over);
        rest = over ? rest * 0.5f : rest;
    }
    return steps;
}

// What a sample reads for its footprint (anaconda_wave::image::Reads);
// IMAGE_ONE is one tap of the base level.
struct ImageReads
{
    uint2 levels;
    float weight;
    uint taps;
    float2 across;
};
static const ImageReads IMAGE_ONE = { uint2(0u, 0u), 0.0f, 1u, float2(0.0f, 0.0f) };

// Whether the two filters of the S# at state dword `at` take other texels in
// an image_sample or image_sample_b (`check` of anaconda_wave::image),
// `filter` what image_filter gives.
bool image_filters_differ(uint at, uint filter)
{
    bool differ = image_field(at, XY_MAG_FILTER) != image_field(at, XY_MIN_FILTER);
    return filter == IMAGE_MIXED || (differ && image_field(at, MAX_ANISO_RATIO) != 0u);
}

// The base-2 logarithm of the most taps an image_sample through the S# at
// state dword `at` takes (`aniso_ratio` of anaconda_wave::image).
uint image_aniso_ratio(uint at)
{
    uint ratio = min(image_field(at, MAX_ANISO_RATIO), MOST_ANISO_RATIO);
    return image_field(at, XY_MIN_FILTER) == XY_ANISO_BILINEAR ? ratio : 0u;
}

// Whether an image_sample or image_sample_b through the S# at state dword
// `at` has levels or taps to choose, of an image of `last` levels after its
// base level.
bool image_chooses(uint at, uint last)
{
    return last != 0u || (image_aniso_ratio(at) != 0u && image_field(at, ANISO_OVERRIDE) == 0u);
}

// The level of detail or bias of single-float bits `bits`, in steps of
// 2^-IMAGE_LOD_BITS and held to `most` either way
// (anaconda_wave::image::given_level). False for a NaN.
bool image_given_level(uint bits, float most, out int level)
{
    precise float steps = clamp(asfloat(bits), -most, most) * float(1u << IMAGE_LOD_BITS);
    level = int(round(steps));
    return !is_nan(bits);
}

// Sets the levels of `reads` and the weight of the second to those a sample
// through the S# at state dword `at` takes at level of detail `lod`, as
// anaconda_wave::image::Reads::at_level has it, of an image of `last` levels
// after its base level.
void image_levels(uint at, int lod, uint last, inout ImageReads reads)
{
    uint sign_bit = (LOD_BIAS.z >> 1u) + 1u;
    lod += int((image_field(at, LOD_BIAS) ^ sign_bit) - sign_bit);
    lod = max(min(lod, int(image_field(at, MAX_LOD))), int(image_field(at, MIN_LOD)));

    uint one = 1u << IMAGE_LOD_BITS;
    uint mip = image_field(at, MIP_FILTER);
    lod = clamp(mip == MIP_POINT ? lod + int(one / 2u) : lod, 0, int(last * one));
    uint chosen = mip == MIP_POINT || mip == MIP_LINEAR ? uint(lod) : 0u;
    uint part = mip == MIP_LINEAR ? chosen & (one - 1u) : 0u;
    uint level = chosen >> IMAGE_LOD_BITS;
    reads.levels = uint2(level, level + uint(part != 0u));
    reads.weight = float(part) * asfloat(IMAGE_LOD_STEP);
}

// What an image_sample reads through the S# at state dword `at`, of an image
// of `dims` texels and `last` levels after that one, where the coordinates
// change by along_x and along_y to the next pixel, with `bias` added to its
// level of detail: as anaconda_wave::image::Reads::chosen has it, in its
// order of operations. False for a footprint that has no finite square, which
// is not looked at where there is nothing to choose.
bool image_reads(uint at, float3 along_x, float3 along_y, uint3 dims, uint last, int bias, out ImageReads reads)
{
    reads = IMAGE_ONE;
    if (!image_chooses(at, last))
    {
        return true;
    }
    uint most = image_aniso_ratio(at);
    precise float3 x = along_x * float3(dims);
    precise float3 y = along_y * float3(dims);
    precise float2 squared = float2(x.x * x.x + x.y * x.y + x.z * x.z, y.x * y.x + y.y * y.y + y.z * y.z);
    bool x_longer = squared.x > squared.y;
    float major = x_longer ? squared.x : squared.y;
    precise float det = x.x * y.y - x.y * y.x;

    [loop] for (uint less = 1u; less < (1u << most); less++)
    {
        precise float taps = float(less) * asfloat(IMAGE_RATIO_ALLOWANCE);
        precise float2 reached = taps * float2(abs(det), taps);
        reads.taps += uint(reached.x < major && reached.y < major);
    }

    int major_log = image_log2(major);
    int twice = max(major_log - int((2u * most) << IMAGE_LOG_BITS), 2 * image_log2(det) - major_log);
    uint drop = IMAGE_LOG_BITS + 1u - IMAGE_LOD_BITS;
    image_levels(at, ((twice + int(1u << (drop - 1u))) >> drop) + bias, last, reads);
    reads.across = x_longer ? along_x.xy : along_y.xy;
    return float_exponent(asuint(squared.x)) != FLOAT_EXPONENT_MAX
        && float_exponent(asuint(squared.y)) != FLOAT_EXPONENT_MAX;
}
";

#[cfg(test)]
mod tests;
