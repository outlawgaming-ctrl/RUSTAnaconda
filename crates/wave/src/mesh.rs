//! A mesh shader's group (docs/shader-draw-form.md §12): two waves of 64
//! lanes that together shade up to 128 vertices and build up to 128
//! primitives. Thread `t` of the group is lane `t % 64` of wave `t / 64`;
//! it shades vertex `t` and builds primitive `t`.
//!
//! One wave asks for the group's vertices and primitives with
//! `s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)`, their counts in M0; the wave
//! records M0 as its [`alloc`](crate::Wave64::alloc). Every other message,
//! and a second request in one wave, is refused by name ([`MESSAGE`],
//! [`SECOND_ALLOC`]).
//!
//! [`launch`] makes a wave of a group as the host launches it, and
//! [`assemble`] reads what the group's two waves hand on: its vertices
//! and triangles ([`Meshlet`]), or a refusal by name.

use crate::export::{meaning, ColourFormat, Exported, Kind, Output, FIELDS, SOURCES};
use crate::{Refusal, Wave64, LANES};
use anaconda_rdna::{EXP_PARAM_FIRST, EXP_POS_FIRST, EXP_PRIM};
use std::collections::{BTreeMap, BTreeSet};

/// What the interpreter gives `s_sendmsg` of any message but
/// `MSG_GS_ALLOC_REQ` with no operation or stream.
pub const MESSAGE: Refusal =
    Refusal::Unestablished("a message other than the mesh group's allocation request");

/// What it gives a second allocation request in one wave.
pub const SECOND_ALLOC: Refusal = Refusal::Unestablished("a second allocation request in one wave");

/// Waves in a group.
pub const GROUP_WAVES: usize = 2;
/// Threads in a group.
pub const GROUP_THREADS: usize = GROUP_WAVES * LANES;

/// The SGPR that holds the wave's number in its group, at
/// [`WAVE_SHIFT`].
pub const WAVE_SGPR: usize = 3;
/// The first bit of the wave's number in [`WAVE_SGPR`].
pub const WAVE_SHIFT: u32 = 24;
/// Bits of the wave's number in [`WAVE_SGPR`].
pub const WAVE_BITS: u32 = 4;
/// The VGPR that holds each lane's thread number in the dispatch:
/// `group * GROUP_THREADS + t`.
pub const THREAD_VGPR: u8 = 5;
/// EXEC at launch: every lane.
pub const LAUNCH_EXEC: u64 = u64::MAX;

/// The most vertices a group may ask for.
pub const MAX_VERTICES: u32 = GROUP_THREADS as u32;
/// The most primitives a group may ask for.
pub const MAX_PRIMITIVES: u32 = GROUP_THREADS as u32;
/// Where the request's primitive count starts in M0; the vertex count is
/// the bits below it.
pub const ALLOC_PRIMITIVES_SHIFT: u32 = 12;
/// The request's vertex count bits.
pub const ALLOC_VERTICES_MASK: u32 = (1 << ALLOC_PRIMITIVES_SHIFT) - 1;

/// A primitive export's bit that makes it a null primitive.
pub const NULL_PRIMITIVE: u32 = 1 << 31;
/// Where each of a primitive's three vertex numbers starts.
pub const CORNER_SHIFTS: [u32; 3] = [0, 10, 20];
/// Bits of a vertex number.
pub const CORNER_BITS: u32 = 9;
/// The bits between and above the vertex numbers (the edge flags at 9,
/// 19 and 29, and bit 30), refused until a shader is seen to set them.
pub const UNSEEN_PRIMITIVE_BITS: u32 = 1 << 9 | 1 << 19 | 1 << 29 | 1 << 30;

/// What [`assemble`] gives a group whose first wave made no allocation
/// request.
pub const NO_ALLOC: Refusal =
    Refusal::Unestablished("a mesh group whose first wave asks for no vertices");
/// What it gives a group whose second wave made an allocation request.
pub const ALLOC_NOT_FIRST: Refusal =
    Refusal::Unestablished("an allocation request from a mesh group's second wave");
/// What it gives a request for more than [`MAX_VERTICES`] vertices or
/// [`MAX_PRIMITIVES`] primitives.
pub const COUNTS: Refusal =
    Refusal::Unestablished("a mesh group asking for more than 128 vertices or primitives");
/// What it gives a primitive below the count whose thread was not active
/// at its wave's `exp prim`, or whose wave made none.
pub const PRIM_NOT_EXPORTED: Refusal =
    Refusal::Unestablished("a primitive of the group's count that no thread exported");
/// What it gives a primitive that is not null and sets an edge flag or
/// bit 30.
pub const PRIM_FIELDS: Refusal =
    Refusal::Unestablished("a primitive with an edge flag or bit 30 set");
/// What it gives a primitive that names a vertex not below the group's
/// vertex count, or one whose thread was not active at its wave's
/// `exp pos0`.
pub const VERTEX_NOT_EXPORTED: Refusal =
    Refusal::Unestablished("a primitive naming a vertex the group did not export");

/// The colour format [`meaning`] is given: it reads it for colours
/// only, and a mesh wave's colour export is refused first.
const NO_COLOUR: ColourFormat = ColourFormat::Abgr32;

/// One vertex a group hands on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vertex {
    /// Its `pos0`: x, y, z, w as single floats.
    pub position: [u32; SOURCES],
    /// Each parameter either wave exported, by number (`param n`): its
    /// dwords, 0 in a channel not enabled and in all four where the
    /// vertex's wave did not export it, as in the vertex entry.
    pub parameters: BTreeMap<u8, [u32; SOURCES]>,
}

/// What a group hands on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meshlet {
    /// Its vertices, by number, as many as it asked for; `None` for one
    /// that no triangle names, whose exports are not read.
    pub vertices: Vec<Option<Vertex>>,
    /// Its primitives, by number, as many as it asked for: three vertex
    /// numbers, or `None` for a null primitive.
    pub triangles: Vec<Option<[u32; 3]>>,
}

/// Wave `wave` (0 or 1) of group `group`, as the host launches it: `head`'s
/// registers, with [`WAVE_SHIFT`].. of [`WAVE_SGPR`] set to `wave`, EXEC
/// [`LAUNCH_EXEC`], and [`THREAD_VGPR`] of lane `l` set to
/// `group * GROUP_THREADS + wave * LANES + l`.
///
/// These three launch facts are read off the shaders' code (what they
/// read and how), not seen on the console: only what the shaders are seen
/// to read is set, and the host pass counts each draw that relies on them
/// as an assumed launch. `head` is a wave launched whole.
///
/// Panics when `wave` is not 0 or 1, or a thread number does not fit 32
/// bits.
pub fn launch(head: &Wave64, group: u32, wave: usize) -> Wave64 {
    assert!(
        wave < GROUP_WAVES,
        "a group has {GROUP_WAVES} waves, not wave {wave}"
    );
    let mut launched = head.clone();
    launched.exec = LAUNCH_EXEC;
    let field = ((1 << WAVE_BITS) - 1) << WAVE_SHIFT;
    let numbered = launched.sgprs[WAVE_SGPR] & !field;
    launched.sgprs[WAVE_SGPR] = numbered | (wave as u32) << WAVE_SHIFT;
    let first = group
        .checked_mul(GROUP_THREADS as u32)
        .and_then(|t| t.checked_add((wave * LANES) as u32))
        .filter(|t| t.checked_add(LANES as u32 - 1).is_some())
        .expect("a group's thread numbers fit 32 bits");
    for lane in 0..LANES {
        launched.set_vgpr(THREAD_VGPR, lane, first + lane as u32);
    }
    launched
}

/// What a group's two waves hand on, after each ran to `s_endpgm`: a
/// wave that stopped is not a group's meaning, so the caller refuses it
/// first. Each rule is a refusal by name:
///
/// - the allocation request comes from wave 0 ([`NO_ALLOC`],
///   [`ALLOC_NOT_FIRST`]): `vertices` in its bits below 12, `primitives`
///   above, each at most 128 ([`COUNTS`]);
/// - a wave exports only `prim`, `pos0` and parameters: `pos1`..`pos3`
///   (until their meaning is known), a colour and any other target are
///   [`FIELDS`];
/// - primitive `p` is the `exp prim` dword of its thread, which must be
///   active there ([`PRIM_NOT_EXPORTED`]). Bit 31 makes it null;
///   otherwise it is three 9-bit vertex numbers at bits 0, 10 and 20, and
///   an edge flag (bits 9, 19, 29) or bit 30 is [`PRIM_FIELDS`];
/// - each vertex a triangle names is below `vertices` and its thread was
///   active at its wave's `exp pos0` ([`VERTEX_NOT_EXPORTED`]); its
///   position and parameters are what [`meaning`] gives.
pub fn assemble(waves: &[Wave64; GROUP_WAVES]) -> Result<Meshlet, Refusal> {
    if waves[1].alloc.is_some() {
        return Err(ALLOC_NOT_FIRST);
    }
    let request = waves[0].alloc.ok_or(NO_ALLOC)?;
    let vertices = request & ALLOC_VERTICES_MASK;
    let primitives = request >> ALLOC_PRIMITIVES_SHIFT;
    if vertices > MAX_VERTICES || primitives > MAX_PRIMITIVES {
        return Err(COUNTS);
    }
    for exported in waves.iter().flat_map(|wave| wave.exports.values()) {
        let target = exported.how.target;
        match Kind::of(target) {
            Some(Kind::Primitive | Kind::Parameter) => {}
            Some(Kind::Position) if target == EXP_POS_FIRST => {}
            _ => return Err(FIELDS),
        }
    }
    let triangles = (0..primitives)
        .map(|p| triangle(waves, p, vertices))
        .collect::<Result<Vec<_>, _>>()?;
    let parameters: BTreeSet<u8> = waves
        .iter()
        .flat_map(|wave| wave.exports.keys())
        .filter(|target| Kind::of(**target) == Some(Kind::Parameter))
        .map(|target| target - EXP_PARAM_FIRST)
        .collect();
    let mut shaded = vec![None; vertices as usize];
    for &v in triangles.iter().flatten().flatten() {
        if shaded[v as usize].is_none() {
            shaded[v as usize] = Some(vertex(waves, v, &parameters)?);
        }
    }
    Ok(Meshlet {
        vertices: shaded,
        triangles,
    })
}

/// The export of thread `thread` to `target`, and the thread's lane, if
/// its wave made one with that lane active.
fn exported_by(
    waves: &[Wave64; GROUP_WAVES],
    thread: u32,
    target: u8,
) -> Option<(&Exported, usize)> {
    let (wave, lane) = (thread as usize / LANES, thread as usize % LANES);
    let exported = waves[wave].exports.get(&target)?;
    (exported.lanes >> lane & 1 == 1).then_some((exported, lane))
}

/// Primitive `p` of a group of `vertices` vertices.
fn triangle(
    waves: &[Wave64; GROUP_WAVES],
    p: u32,
    vertices: u32,
) -> Result<Option<[u32; 3]>, Refusal> {
    let (prim, lane) = exported_by(waves, p, EXP_PRIM).ok_or(PRIM_NOT_EXPORTED)?;
    let value = prim.values[0][lane];
    if value & NULL_PRIMITIVE != 0 {
        return Ok(None);
    }
    if value & UNSEEN_PRIMITIVE_BITS != 0 {
        return Err(PRIM_FIELDS);
    }
    let corners = CORNER_SHIFTS.map(|shift| value >> shift & ((1 << CORNER_BITS) - 1));
    if corners.iter().any(|&v| v >= vertices) {
        return Err(VERTEX_NOT_EXPORTED);
    }
    Ok(Some(corners))
}

/// Vertex `v`, with each of `parameters`.
fn vertex(
    waves: &[Wave64; GROUP_WAVES],
    v: u32,
    parameters: &BTreeSet<u8>,
) -> Result<Vertex, Refusal> {
    let (pos0, lane) = exported_by(waves, v, EXP_POS_FIRST).ok_or(VERTEX_NOT_EXPORTED)?;
    let Output::Position(position) = meaning(pos0, lane, NO_COLOUR)? else {
        return Err(FIELDS);
    };
    let wave = &waves[v as usize / LANES];
    let mut by_number = BTreeMap::new();
    for &n in parameters {
        let dwords = match wave.exports.get(&(EXP_PARAM_FIRST + n)) {
            None => [0; SOURCES],
            Some(param) => match meaning(param, lane, NO_COLOUR)? {
                Output::Parameter(channels) => channels.map(|c| c.unwrap_or(0)),
                _ => return Err(FIELDS),
            },
        };
        by_number.insert(n, dwords);
    }
    Ok(Vertex {
        position,
        parameters: by_number,
    })
}

#[cfg(test)]
mod tests;
