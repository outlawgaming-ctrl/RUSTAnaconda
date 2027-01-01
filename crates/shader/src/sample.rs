//! What lowering an image access needs to know before it writes one
//! (docs/shader-draw-form.md §11.10; the image sample plan's PR 4 and its
//! second amendment): where the T# is loaded from, the S# words, and
//! whether each coordinate comes straight from an interpolation, so its
//! screen gradient can be formed from the barycentrics' derivatives.
//!
//! The lowered sample (`emit.rs`) runs exactly as `anaconda_wave::image`
//! does, for the one image the launch block names: it compares the T# the
//! program loaded with the words the host checked its image against
//! ([`state::LAUNCH_IMAGE`](crate::state)), gates an anisotropic S# on the
//! footprint by [`anaconda_wave::image::isotropic`], then filters
//! bilinearly with `Texture2D.Load`, in host single floats in the
//! interpreter's order of operations ([`image_text`]). A load, a store and
//! the level-zero sample and gather do the same without the footprint; a
//! store writes the image as an `RWTexture2D`. Where the lowering
//! cannot know what the interpreter does, it stops by name: the refusals
//! below are the lowering's own, as `emit::NO_CALLEE` is.
//!
//! The rule for the coordinates ([`coordinates`]) is the interpreter's
//! ([`anaconda_wave::input::Tag`]) made static, and stricter: it holds
//! only in the program's entry block, so a sample past a branch or a join
//! stops here with `launch::LOD_FROM_QUAD` where the interpreter's
//! per-lane marks may still let it run.

use crate::compute::WRITABLE_MEMORY_REGISTERS;
use crate::emit::Reached;
use crate::provenance::{destinations, image_sources};
use crate::state::COMPUTE_REGIONS;
use anaconda_rdna::table::Field;
use anaconda_rdna::{Instruction, Value};
use anaconda_wave::access::{Register, Source};
use anaconda_wave::image::{
    ImageAccess, ImageSite, Kept, Sampler, FORMAT, ISOTROPY_LIMIT, SNAP_LIMIT, STORED_FORMATS,
};
use anaconda_wave::input::{Interpolated, Read};
use anaconda_wave::scalar::EXEC_OPS;
use anaconda_wave::{base_name, Refusal};
use std::collections::BTreeMap;
use std::fmt::Write;

/// What the lowering stops an image access with when its T# is not one
/// scalar load's run of eight dwords through a launch SGPR pair at a
/// constant offset: the host would not know where to read it.
pub(crate) const DESCRIPTOR_NOT_TRACED: Refusal = Refusal::Unestablished(
    "an image access whose T# is not one scalar load through a launch address",
);
/// What it stops a sample with whose S# dwords are not all constants.
pub(crate) const SAMPLER_SOURCE: Refusal =
    Refusal::Unestablished("an image sample whose S# is not constant");
/// What it stops a sample with whose S# runs the point filter.
// shortcut: bilinear only, as the title's S# is aniso bilinear; lower the
// point filter when a sampled S# runs it.
pub(crate) const FILTER_NOT_LOWERED: Refusal =
    Refusal::Unestablished("an image sample with a filter the lowering has no form for");
/// What it stops every image access after a program's first with, so
/// each sample helper has one call site.
// shortcut: one access a program, its image bound at t2, or u10 for a
// store; upgrade in step 87 (several images a program).
pub(crate) const SECOND_SITE: Refusal =
    Refusal::Unestablished("a second image access in one program");

/// Dwords of a T#.
pub(crate) const T_DWORDS: usize = 8;
/// Dwords of an S#.
pub(crate) const S_DWORDS: usize = 4;

/// What the lowering knows of one image access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Traced {
    /// Where its T# is loaded from.
    pub(crate) site: ImageSite,
    /// Its S#, if it reads one.
    pub(crate) sampler: Option<Sampler>,
    /// The attribute and channel each coordinate, u then v, is
    /// interpolated from, when [`coordinates`]' rule holds.
    pub(crate) coordinates: Option<[(u8, u8); 2]>,
}

/// What the lowering knows of each image access of `cases`, a first
/// lowering's, by dword, or the refusal it stops with; the barycentrics
/// are launched in VGPR `barycentrics` and the next, if at all. Only the
/// first access, in dword order, is lowered ([`SECOND_SITE`]).
pub(crate) fn facts(
    cases: &BTreeMap<usize, Reached>,
    barycentrics: Option<u8>,
) -> BTreeMap<usize, Result<Traced, Refusal>> {
    let mut found = BTreeMap::new();
    let mut first = None;
    for (&at, reached) in cases {
        let Some(inst) = &reached.case.inst else {
            continue;
        };
        let Ok(access) = ImageAccess::of(inst, base_name(inst.info.name)) else {
            continue;
        };
        if *first.get_or_insert(at) != at {
            found.insert(at, Err(SECOND_SITE));
            continue;
        }
        let traced =
            image_sources(cases, at, access.texture, access.sampler).map(|(site, words)| Traced {
                site,
                sampler: words.map(Sampler::of),
                coordinates: coordinates(cases, at, access.address, barycentrics),
            });
        found.insert(at, traced);
    }
    found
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
///   the sample only narrowed (`s_and_b64 exec, exec, s[n:n+1]`), so a
///   lane active at the sample ran both.
pub(crate) fn coordinates(
    cases: &BTreeMap<usize, Reached>,
    at: usize,
    address: [u8; 2],
    barycentrics: Option<u8>,
) -> Option<[(u8, u8); 2]> {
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
    Some([channel(address[0])?, channel(address[1])?])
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

/// Whether `inst` may write VGPR `reg`: as a destination, or as a memory
/// instruction's data (a store's data counts too, which errs on the safe
/// side).
fn writes_vgpr(inst: &Instruction, reg: u8) -> bool {
    inst.operands.iter().any(|op| {
        matches!(op.field, Field::Vdst | Field::Vdata)
            && matches!(op.value, Value::Vgpr { first, count }
                if (u16::from(first)..u16::from(first) + u16::from(count)).contains(&u16::from(reg)))
    })
}

/// Whether `inst` may write EXEC: a destination naming it, an EXEC
/// operation (`s_and_saveexec_b64` and the others), or a `v_cmpx`.
fn writes_exec(inst: &Instruction) -> bool {
    let name = base_name(inst.info.name);
    let named = destinations(inst).into_iter().any(|op| {
        Register::written(inst, op)
            .is_ok_and(|(register, _)| matches!(register, Register::ExecLo | Register::ExecHi))
    });
    named || name.starts_with("v_cmpx") || EXEC_OPS.iter().any(|(op, _, _)| *op == name)
}

/// Whether `inst` is `s_and_b64 exec, exec, s` (either order): EXEC
/// narrowed, never widened.
fn narrows_exec(inst: &Instruction) -> bool {
    let is_exec = |op| {
        matches!(
            Source::of(inst, op),
            Ok((Source::Register(Register::ExecLo), true))
        )
    };
    let [dst, a, b] = inst.operands.as_slice() else {
        return false;
    };
    let to_exec = matches!(Register::written(inst, dst), Ok((Register::ExecLo, true)));
    base_name(inst.info.name) == "s_and_b64" && to_exec && (is_exec(a) || is_exec(b))
}

/// The SRV register of the image a pixel entry reads (`image0`): after
/// `memory` (t0) and `launch` (t1). The host binds it through a
/// descriptor table.
pub const IMAGE_REGISTER: u8 = 2;
/// The UAV register of the image a compute program stores to (`image0`):
/// after the last of [`WRITABLE_MEMORY_REGISTERS`].
pub const WRITABLE_IMAGE_REGISTER: u8 = 1 + WRITABLE_MEMORY_REGISTERS[COMPUTE_REGIONS - 1];

/// The declarations and helpers a program with a lowered image access
/// adds after the prelude: the image (`image0`, t2, or for one `written`
/// u10), the launch block's image header, the footprint gate, and for a
/// store what the format holds ([`stored_text`]).
pub(crate) fn image_text(written: bool) -> String {
    let mut text = String::new();
    for (name, value) in [
        ("LAUNCH_IMAGE", crate::state::LAUNCH_IMAGE),
        ("LAUNCH_IMAGE_WORDS", crate::state::LAUNCH_IMAGE_WORDS),
        ("LAUNCH_IMAGE_SIZE", crate::state::LAUNCH_IMAGE_SIZE),
    ] {
        let _ = writeln!(text, "static const uint {name} = {value}u;");
    }
    text += &IMAGE_HELPERS
        .replace(
            "ISOTROPY_LIMIT_BITS",
            &format!("{:#x}u", ISOTROPY_LIMIT.to_bits()),
        )
        .replace("SNAP_LIMIT_BITS", &format!("{:#x}u", SNAP_LIMIT.to_bits()))
        .replace(
            "IMAGE_BINDING",
            &if written {
                format!("RWTexture2D<float4> image0 : register(u{WRITABLE_IMAGE_REGISTER})")
            } else {
                format!("Texture2D<float4> image0 : register(t{IMAGE_REGISTER})")
            },
        );
    if written {
        text += &stored_text();
    }
    text
}

/// The helper `image_stored`: `value` as a store writes it to an image of
/// the format a T#'s dword `word` names. A normalized channel is made the
/// step it is nearest here, in [`Kept::stored`]'s order of single-float
/// operations, as Direct3D lets a host's own conversion be 0.6 of a step
/// off; a host must round to a small float as that rule does.
fn stored_text() -> String {
    let steps = STORED_FORMATS
        .iter()
        .filter_map(|(format, channels)| match channels[0] {
            Kept::Step(steps) => Some(format!("format == {format}u ? {steps:?}f : ")),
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
",
        FORMAT.1.shift,
        FORMAT.1.mask() >> FORMAT.1.shift,
        steps.collect::<String>(),
    )
}

/// The image binding and the footprint gate, as text with the limits'
/// bits to fill in. Single floats, `precise` so FXC fuses nothing; D3D
/// flushes every denormal input and result, as the interpreter's `ftz`
/// does.
const IMAGE_HELPERS: &str = "
// The one image a program reads or writes (see sample.rs): the level the
// host checked against the T# words in the launch block's image header.
IMAGE_BINDING;
// A wrapped fixed-point coordinate at least this large stops the lane.
static const uint IMAGE_SNAP_LIMIT = SNAP_LIMIT_BITS;

// Whether the footprint with texel-space derivatives along_x and along_y
// is isotropic, as anaconda_wave::image::isotropic decides it. A NaN is
// found by its bits: min, max and compares may drop it.
bool image_isotropic(float2 along_x, float2 along_y)
{
    uint4 magnitude = asuint(float4(along_x, along_y)) & 0x7fffffffu;
    bool nan = any(magnitude > 0x7f800000u);
    precise float major = max(along_x.x * along_x.x + along_x.y * along_x.y,
        along_y.x * along_y.x + along_y.y * along_y.y);
    precise float det = abs(along_x.x * along_y.y - along_x.y * along_y.x);
    precise float limit = det * asfloat(ISOTROPY_LIMIT_BITS);
    bool finite = (asuint(major) & 0x7f800000u) != 0x7f800000u;
    return !nan && det > 0.0f && finite && major <= limit;
}
";

#[cfg(test)]
mod tests;
