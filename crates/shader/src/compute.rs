//! A title compute program's waves on the host (compute replay plan C2,
//! sections 2.1 and 2.3): [`lower_compute`] lowers the program for waves
//! given writable memory, and [`Lowered::compute_waves`] runs a pass of
//! its groups, one host thread a group.
//!
//! A group is one wave (`anaconda_wave::compute`), so a host thread runs
//! the whole group. That is exact while the waves of a group share
//! nothing, which the lowering keeps: a wave given writable memory stops
//! at `s_barrier` (`anaconda_wave::store::SHARED_BARRIER`), and LDS is not
//! lowered. Groups of more waves share LDS and wait at barriers, and need
//! the group form of the plan's section 2.2 (its step C8).
//!
//! The memory regions are raw views of title memory
//! (`RWByteAddressBuffer`), whose atomics take a signed or an unsigned
//! value, so `buffer_atomic_smin` and `umin` are each one atomic. Waves of
//! one pass write the same memory in no order, as the console's groups
//! do; within a wave the lanes write in ascending order, as the
//! interpreter's do (`anaconda_wave::store`).

use crate::draw::{COUNT_STOP, FIRST_REASON_SLOT, STEP_LIMIT_SLOT};
use crate::emit::{Emitter, WRITTEN_REGIONS};
use crate::state::{Slot, LAUNCH_FIRST_GROUP, LAUNCH_GROUP_SGPR, SLOTS};
use crate::{indented, lowered, DrawError, Lowered};
use anaconda_wave::access::DWORD_BITS;
use anaconda_wave::compute::{launch_exec, GROUP_THREADS, THREAD_VGPR};
use anaconda_wave::{LANES, SGPRS};
use std::fmt::Write;

/// The UAV register (`u1`) of `memory` in a program lowered with writable
/// memory; u0 is `waves`.
pub const WRITABLE_MEMORY_REGISTER: u8 = 1;
/// The UAV register (`u2`) of `memory1` in such a program.
pub const WRITABLE_MEMORY1_REGISTER: u8 = 2;
/// The UAV register (`u3`) of the compute entry's `stops`
/// ([`Lowered::compute_waves`]).
pub const COMPUTE_STOPS: u8 = 3;
/// The UAV register (`u4`) of `memory2`, the third region
/// ([`COMPUTE_REGIONS`](crate::COMPUTE_REGIONS)) of such a program; after
/// `stops`, so the registers before it did not move.
pub const WRITABLE_MEMORY2_REGISTER: u8 = 4;

/// As [`lower`](crate::lower), for the waves of a compute program, which
/// are given writable memory (`Wave64::writable`): its stores and atomics
/// are lowered where the other forms stop at them, and `s_barrier` stops
/// (`Wave64::writable_refusal`). Its shader ([`Lowered::hlsl`]) binds the
/// three regions as UAVs; its only other entry is
/// [`compute_waves`](Lowered::compute_waves). Every store and atomic is
/// among its [`approximations`](Lowered::approximations): the lanes'
/// order is the interpreter's choice. Its waves are given
/// `anaconda_wave::image::FAR_DEPTH` as every texel an image gather reads,
/// as `anaconda_wave::compute::launch` gives it
/// ([`depth_assumed`](Lowered::depth_assumed)).
pub fn lower_compute(program: &[u32], step_limit: u32) -> Lowered {
    lowered(compute_emitter(program, false), step_limit)
}

/// As [`lower_compute`], with cases alike in all but their literals
/// sharing a function however small the program: what a program of
/// [`SHARE_LEAST_BYTES`](crate::SHARE_LEAST_BYTES) and more is lowered
/// to, for tests of that form on small programs.
#[doc(hidden)]
pub fn lower_compute_shared(program: &[u32], step_limit: u32) -> Lowered {
    lowered(compute_emitter(program, true), step_limit)
}

/// An emitter for `program` as a compute program's, sharing functions
/// whatever its size when `share_always`.
fn compute_emitter(program: &[u32], share_always: bool) -> Emitter<'_> {
    let mut emitter = Emitter::new(program, LANES);
    emitter.writable = true;
    emitter.gather_assumed = Some(anaconda_wave::image::FAR_DEPTH);
    emitter.share_always = share_always;
    emitter
}

/// The writable memory regions' declarations, before the program: the
/// three regions ([`COMPUTE_REGIONS`](crate::COMPUTE_REGIONS)), their
/// dword readers, as [`READ_MEMORY`](crate::READ_MEMORY)'s, and
/// `memory_store`, which writes a dword where `mem_place` (prelude.hlsl)
/// put it, and `memory_merge`, which writes some of its bits (a typed
/// store's channel, store.hlsl). The atomics are the emitter's
/// (`Emitter::atomic_function`).
// shortcut: a dword's byte offset is its index times 4 in 32 bits, so a
// region of 4 GiB or more wraps; such a region is past what a D3D12 view
// of a buffer reaches today. Split the region when one is seen.
pub(crate) fn written_memory() -> String {
    let regions = crate::COMPUTE_REGIONS;
    let store = region_branches(false, |buffer| {
        format!("{buffer}.Store(place.x * DWORD_BYTES, value);\n")
    });
    let merge = region_branches(true, |buffer| {
        format!(
            "{buffer}.InterlockedAnd(place.x * DWORD_BYTES, ~mask, old);\n\
             {buffer}.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);\n"
        )
    });
    format!(
        "
// The memory regions a wave is given.
static const uint MEMORY_REGIONS = {regions}u;
// The dwords of the three memory regions, raw, read and written in place.
RWByteAddressBuffer memory : register(u{WRITABLE_MEMORY_REGISTER});
RWByteAddressBuffer memory1 : register(u{WRITABLE_MEMORY1_REGISTER});
RWByteAddressBuffer memory2 : register(u{WRITABLE_MEMORY2_REGISTER});

uint memory_load(uint index)
{{
return memory.Load(index * DWORD_BYTES);
}}

uint memory1_load(uint index)
{{
return memory1.Load(index * DWORD_BYTES);
}}

uint memory2_load(uint index)
{{
return memory2.Load(index * DWORD_BYTES);
}}

// Writes `value` to the dword at `place` (mem_place's form); nothing where
// it names no region.
void memory_store(uint2 place, uint value)
{{
{store}}}

// Writes the bits of `value` that `mask` holds to the dword at `place`
// (mem_place's form), keeping its others; nothing where it names no
// region. Two atomics, so a wave of another group that writes other bytes
// of the dword keeps them; a whole dword is a plain store, as
// memory_store's. Not a compare-exchange retried in a loop: FXC refuses
// that loop inside the program's lane loops (X3531, can't unroll loops
// marked with loop attribute).
// shortcut: between the two atomics the written bytes read 0, so a group
// reading or writing the same bytes at that moment can see a value no
// serial order gives; revisit if a title races on one byte.
void memory_merge(uint2 place, uint value, uint mask)
{{
uint old;
if (mask == 0xffffffffu)
{{
memory_store(place, value);
}}
{merge}}}
"
    )
}

/// One branch for each region a write may name ([`WRITTEN_REGIONS`]), in
/// its order, each running `statement` of its buffer's name; the first is
/// an `else if` when `after_if`, as each other is.
fn region_branches(after_if: bool, statement: impl Fn(&str) -> String) -> String {
    let mut text = String::new();
    for (n, (place, buffer)) in WRITTEN_REGIONS.into_iter().enumerate() {
        let other = if n == 0 && !after_if { "" } else { "else " };
        text += &format!(
            "{other}if (place.y == {place})\n{{\n{}}}\n",
            statement(buffer)
        );
    }
    text
}

impl Lowered {
    /// The compute entry of a compute program's waves, from a program
    /// lowered with writable memory ([`lower_compute`]): HLSL for
    /// [`PROFILE`](crate::PROFILE), entry point [`ENTRY`](crate::ENTRY).
    /// Thread `x` of a pass runs group `first + x`, `first` and the SGPR
    /// of the group's number at the launch block's
    /// [`compute_launch`](crate::Layout::compute_launch) tail. It starts
    /// the wave's state from the block's scalar head, every other dword
    /// zero, launches it as `anaconda_wave::compute::launch` does for a
    /// group of `threads` threads (EXEC its first `threads` lanes, so the
    /// others load, store and write nothing; the group's number in its
    /// SGPR; each lane's thread number in v0) and runs it.
    ///
    /// Its bindings are [`Lowered::hlsl`]'s (`waves` holds the pass's
    /// states, which it fills), and `RWStructuredBuffer<uint> stops` at
    /// UAV register [`COMPUTE_STOPS`], of
    /// [`draw_stop_slots`](Lowered::draw_stop_slots) zeroed dwords: each
    /// wave that stops is counted there by its status, as a draw entry
    /// counts a lane, and [`draw_outcome`](Lowered::draw_outcome) reads
    /// them (the slot of an export with no meaning stays 0).
    ///
    /// Refused for a program lowered with read-only memory
    /// ([`DrawError::ReadOnly`]), and for one that samples
    /// ([`DrawError::ComputeImage`]): the image is bound for the pixel
    /// stage only. A gather reads no image, so it is not refused here.
    /// Refused for a group of no threads or of more than one
    /// wave's ([`DrawError::GroupThreads`]).
    pub fn compute_waves(&self, threads: usize) -> Result<String, DrawError> {
        if !self.writable {
            return Err(DrawError::ReadOnly);
        }
        if self.image().is_some() {
            return Err(DrawError::ComputeImage);
        }
        if !(1..=GROUP_THREADS).contains(&threads) {
            return Err(DrawError::GroupThreads(threads));
        }
        let exec = launch_exec(threads);
        let mut text = self.head.clone();
        for (name, value) in [
            ("LAUNCH_DWORDS", SLOTS as u32),
            ("LAUNCH_FIRST_GROUP", LAUNCH_FIRST_GROUP as u32),
            ("LAUNCH_GROUP_SGPR", LAUNCH_GROUP_SGPR as u32),
            ("SGPRS", SGPRS as u32),
            ("LAUNCH_EXEC_LOW", exec as u32),
            ("LAUNCH_EXEC_HIGH", (exec >> DWORD_BITS) as u32),
            ("STOP_STEP_LIMIT", STEP_LIMIT_SLOT as u32),
            ("STOP_NO_MEANING", crate::draw::NO_MEANING_SLOT as u32),
            ("STOP_FIRST_REASON", FIRST_REASON_SLOT as u32),
        ] {
            let _ = writeln!(text, "static const uint {name} = {value}u;");
        }
        text += crate::COMPUTE_STATE;
        text += &written_memory();
        let _ = writeln!(
            text,
            "RWStructuredBuffer<uint> stops : register(u{COMPUTE_STOPS});"
        );
        text += &self.program;
        text += COUNT_STOP;
        text += "
[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
wave_base = wave.x * WAVE_DWORDS;
// Two loops: both arms of a ?: are read, and the launch block ends at
// LAUNCH_DWORDS.
for (uint i = 0u; i < LAUNCH_DWORDS; i++)
{
st(i, launch[i]);
}
for (uint j = LAUNCH_DWORDS; j < WAVE_DWORDS; j++)
{
st(j, 0u);
}
st(EXEC, LAUNCH_EXEC_LOW);
st(EXEC + 1u, LAUNCH_EXEC_HIGH);
// The host gives an SGPR (Layout::compute_launch); one past them would
// write the state's other dwords.
uint group_sgpr = launch[LAUNCH_GROUP_SGPR];
if (group_sgpr < SGPRS)
{
st(group_sgpr, launch[LAUNCH_FIRST_GROUP] + wave.x);
}
";
        // Only a VGPR the program names has state.
        if let Some(first) = self.layout.first(Slot::Vgpr(THREAD_VGPR)) {
            let _ = write!(
                text,
                "for (uint lane = 0u; lane < LANES; lane++)
{{
st({first}u + lane, lane);
}}
"
            );
        }
        text += "run();\nif (ld(STATUS) != ENDED)\n{\ncount_stop();\n}\n}\n";
        Ok(indented(&text))
    }
}

#[cfg(test)]
mod tests;
