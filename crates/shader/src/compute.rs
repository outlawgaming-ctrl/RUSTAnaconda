//! A title compute program's waves on the host (compute replay plan C2,
//! sections 2.1 and 2.3): [`lower_compute`] lowers the program for waves
//! given writable memory, and [`Lowered::compute_waves`] runs a pass of
//! its groups, one host thread a group.
//!
//! A host thread runs a whole guest group. A group of one wave whose
//! program has no LDS instruction and no barrier runs as it always did.
//! Any other group's waves run in turn in that thread, from barrier to
//! barrier, as `anaconda_wave::group` runs them, and share the group's
//! LDS in a `groupshared` array, which no other host thread sees with one
//! thread a host group (docs/shader-draw-form.md §12.4 step 35). Its
//! size is not read from the container yet: it is assumed
//! ([`LDS_ASSUMED_BYTES`], `Hatch::LdsSizeAssumed`).
//!
//! The memory regions are raw views of title memory
//! (`RWByteAddressBuffer`), whose atomics take a signed or an unsigned
//! value, so `buffer_atomic_smin` and `umin` are each one atomic. Waves of
//! one pass write the same memory in no order, as the console's groups
//! do; within a wave the lanes write in ascending order, as the
//! interpreter's do (`anaconda_wave::store`).

use crate::draw::{COUNT_STOP, FIRST_REASON_SLOT, STEP_LIMIT_SLOT};
use crate::emit::{written_regions, Emitter};
use crate::state::{launch_region, Slot, LAUNCH_FIRST_GROUP, LAUNCH_GROUP_SGPR, SLOTS};
use crate::{indented, lowered, DrawError, Lowered, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST};
use anaconda_rdna::Wave;
use anaconda_wave::access::DWORD_BITS;
use anaconda_wave::compute::{launch_exec, GroupForm, GROUP_THREADS, THREAD_VGPR};
use anaconda_wave::memory::DWORD_BYTES;
use anaconda_wave::SGPRS;
use std::fmt::Write;

/// The most waves of 64 lanes a group of a compute entry, which is twice
/// as many waves of 32: groups of more threads are refused by name
/// (`ComputeNotMade::GroupShared`). They are 1,024 threads, the most a D3D
/// compute shader may have in a group.
// shortcut: one host thread runs them all in turn, so a long program in such
// groups may take the card longer than its driver waits; give each wave of a
// group that shares nothing a thread of its own once a run shows one.
pub const COMPUTE_GROUP_WAVES: usize = 16;

/// The bytes of a compute group's LDS: the most a D3D compute shader may
/// declare `groupshared`. No container field giving the program's own size
/// is known yet, so it is assumed, and each made dispatch of a program
/// that uses its LDS counts `Hatch::LdsSizeAssumed`: exact for a program
/// that stays within its own allocation, not known otherwise. Deleted when
/// the size is read (§12.4 step 35, the evidence step L0).
pub const LDS_ASSUMED_BYTES: u32 = 32768;

/// The UAV register (`u1`) of `memory` in a program lowered with writable
/// memory; u0 is `waves`.
pub const WRITABLE_MEMORY_REGISTER: u8 = 1;
/// The UAV register (`u2`) of `memory1` in such a program.
pub const WRITABLE_MEMORY1_REGISTER: u8 = 2;
/// The UAV register (`u3`) of the compute entry's `stops`
/// ([`Lowered::compute_waves`]).
pub const COMPUTE_STOPS: u8 = 3;
/// The UAV register (`u4`) of `memory2`, the third region
/// ([`COMPUTE_REGIONS`]) of such a program; after `stops`, so the
/// registers before it did not move.
pub const WRITABLE_MEMORY2_REGISTER: u8 = 4;
/// The UAV register of each region's buffer of such a program, in region
/// order: `memory` and `memory1` at [`WRITABLE_MEMORY_REGISTER`] and
/// [`WRITABLE_MEMORY1_REGISTER`], then `memory2` and each after it in turn
/// from [`WRITABLE_MEMORY2_REGISTER`].
pub const WRITABLE_MEMORY_REGISTERS: [u8; COMPUTE_REGIONS] = {
    let mut registers = [0; COMPUTE_REGIONS];
    let mut n = 0;
    while n < COMPUTE_REGIONS {
        registers[n] = match n {
            0 => WRITABLE_MEMORY_REGISTER,
            1 => WRITABLE_MEMORY1_REGISTER,
            n => WRITABLE_MEMORY2_REGISTER + (n - 2) as u8,
        };
        n += 1;
    }
    registers
};

/// As [`lower`](crate::lower), for the waves of a compute program, which
/// are given writable memory (`Wave64::writable`): its stores and atomics
/// are lowered where the other forms stop at them
/// (`Wave64::group_refusal`). Its shader ([`Lowered::hlsl`]) binds
/// [`COMPUTE_REGIONS_FIRST`] regions as UAVs; its only other entry is
/// [`compute_waves`](Lowered::compute_waves). Every store and atomic to
/// memory, and every LDS access whose result can hang on the lanes' order
/// (`anaconda_wave::lds::Access::ordered`), is among its
/// [`approximations`](Lowered::approximations): that order is the
/// interpreter's choice. Its waves are given
/// `anaconda_wave::image::FAR_DEPTH` as every texel an image gather reads,
/// as `anaconda_wave::compute::launch` gives it
/// ([`depth_assumed`](Lowered::depth_assumed)). Its waves are a compute
/// group's (`anaconda_wave::group`): the LDS instructions are lowered on
/// an LDS of [`LDS_ASSUMED_BYTES`] ([`lds_assumed`](Lowered::lds_assumed))
/// and `s_barrier` pauses the wave for its group
/// ([`shares_group`](Lowered::shares_group)); a program with neither
/// lowers as it always did.
pub fn lower_compute(program: &[u32], step_limit: u32) -> Lowered {
    lower_compute_sized(program, Wave::Wave64, COMPUTE_REGIONS_FIRST, step_limit)
}

/// As [`lower_compute`], given [`COMPUTE_REGIONS`] regions: the wide
/// entry of a program a dispatch of which wants more than
/// [`COMPUTE_REGIONS_FIRST`] (docs/shader-draw-form.md §12.4 step 46). Its
/// regions after the third are bound at the later
/// [`WRITABLE_MEMORY_REGISTERS`], their headers follow the third's in the
/// launch block (`Layout::compute_launch`). It agrees with
/// [`lower_compute`]'s on everything else a dispatch shares: the stops, the
/// layout, the shape tables and what it assumes.
pub fn lower_compute_wide(program: &[u32], step_limit: u32) -> Lowered {
    lower_compute_sized(program, Wave::Wave64, COMPUTE_REGIONS, step_limit)
}

/// As [`lower_compute`], or as [`lower_compute_wide`] when `regions` is
/// [`COMPUTE_REGIONS`], for a program whose groups are of the form `group`:
/// compiled for waves of its size, which its container names
/// (`Evidence::marked_wave`, docs/shader-draw-form.md §12.4 step 88), and
/// given its VGPRs.
pub fn lower_compute_sized(
    program: &[u32],
    group: impl Into<GroupForm>,
    regions: usize,
    step_limit: u32,
) -> Lowered {
    let group = group.into();
    let mut emitter = compute_emitter(program, group.wave, false, regions);
    emitter.vgprs = group.vgprs;
    lowered(emitter, step_limit)
}

/// As [`lower_compute`], with cases alike in all but their literals
/// sharing a function however small the program: what a program of
/// [`COMPUTE_SHARE_LEAST_BYTES`](crate::COMPUTE_SHARE_LEAST_BYTES) and
/// more is lowered to, for tests of that form on small programs.
#[doc(hidden)]
pub fn lower_compute_shared(program: &[u32], step_limit: u32) -> Lowered {
    lowered(
        compute_emitter(program, Wave::Wave64, true, COMPUTE_REGIONS_FIRST),
        step_limit,
    )
}

/// An emitter for `program` as a compute program's, run as waves of size
/// `wave` given `regions` memory regions, sharing functions whatever its
/// size when `share_always`, its shape tables read from buffers when large
/// (`crate::STATIC_SHAPE_BYTES`).
fn compute_emitter(program: &[u32], wave: Wave, share_always: bool, regions: usize) -> Emitter<'_> {
    let mut emitter = Emitter::whole(program, wave);
    emitter.writable = true;
    emitter.regions = regions;
    emitter.learns = true;
    emitter.gather_assumed = Some(anaconda_wave::image::FAR_DEPTH);
    emitter.share_always = share_always;
    emitter.lds_dwords = Some(LDS_ASSUMED_BYTES / DWORD_BYTES as u32);
    emitter.table_buffers = true;
    emitter
}

/// The writable memory regions' declarations, before the program: the
/// first `regions` regions, each at its register
/// ([`WRITABLE_MEMORY_REGISTERS`]), their dword readers, as
/// [`READ_MEMORY`](crate::READ_MEMORY)'s, and what writes them
/// ([`memory_store`], [`memory_merge`]). The atomics
/// are the emitter's (`Emitter::atomic_function`).
// shortcut: a dword's byte offset is its index times 4 in 32 bits, so a
// region of 4 GiB or more wraps; such a region is past what a D3D12 view
// of a buffer reaches today. Split the region when one is seen.
pub(crate) fn written_memory(regions: usize) -> String {
    let written = written_regions(regions, false);
    let (store, merge) = (memory_store(&written), memory_merge(&written));
    let mut declarations = String::new();
    let mut loads = String::new();
    for ((_, buffer), register) in written.iter().zip(WRITABLE_MEMORY_REGISTERS) {
        let _ = writeln!(
            declarations,
            "RWByteAddressBuffer {buffer} : register(u{register});"
        );
        let _ = write!(
            loads,
            "\nuint {buffer}_load(uint index)\n{{\nreturn {buffer}.Load(index * DWORD_BYTES);\n}}\n"
        );
    }
    format!(
        "
// The memory regions a wave is given.
static const uint MEMORY_REGIONS = {regions}u;
// The dwords of the memory regions, raw, read and written in place.
{declarations}{loads}
{store}{merge}"
    )
}

/// `memory_store`, which writes a dword where `mem_place` (regions.hlsl) put
/// it, to one of the regions `written` (`emit::written_regions`).
pub(crate) fn memory_store(written: &[(String, String)]) -> String {
    let store = region_branches(written, false, |buffer| {
        format!("{buffer}.Store(place.x * DWORD_BYTES, value);\n")
    });
    format!(
        "// Writes `value` to the dword at `place` (mem_place's form); nothing where
// it names no region.
void memory_store(uint2 place, uint value)
{{
{store}}}
"
    )
}

/// `memory_merge`, which writes some bits of a dword (a typed store's channel,
/// store.hlsl), as [`memory_store`] writes it whole. What the text says of
/// another group holds in a draw's entry of another pixel, which
/// `Hatch::DrawStoreAssumed` counts.
pub(crate) fn memory_merge(written: &[(String, String)]) -> String {
    let merge = region_branches(written, true, |buffer| {
        format!(
            "{buffer}.InterlockedAnd(place.x * DWORD_BYTES, ~mask, old);\n\
             {buffer}.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);\n"
        )
    });
    format!(
        "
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

/// One branch for each of the regions a write may name, `written`
/// (`emit::written_regions`), in their order, each running `statement` of its
/// buffer's name; the first is an `else if` when `after_if`, as each other is.
pub(crate) fn region_branches(
    written: &[(String, String)],
    after_if: bool,
    statement: impl Fn(&str) -> String,
) -> String {
    let mut text = String::new();
    for (n, (place, buffer)) in written.iter().enumerate() {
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
    /// Thread `x` of a pass runs group `first + x` of its dispatch's,
    /// counted along x, then y, then z: `first`, the SGPR the group's
    /// numbers start at and the dispatch's groups in x and in y are in the
    /// launch block's [`compute_launch`](crate::Layout::compute_launch)
    /// tail. It starts the wave's state from the block's scalar head,
    /// every other dword zero, launches it as
    /// `anaconda_wave::compute::launch_wave` does for a group of the form
    /// `form` (EXEC the lanes of its threads, so the others load, store
    /// and write nothing; the group's numbers the form gives, each in the
    /// SGPR after the one before; each lane's thread numbers from v0) and
    /// runs it.
    ///
    /// Its bindings are [`Lowered::hlsl`]'s (`waves` holds the pass's
    /// states, which it fills), and `RWStructuredBuffer<uint> stops` at
    /// UAV register [`COMPUTE_STOPS`], of
    /// [`draw_stop_slots`](Lowered::draw_stop_slots) and
    /// [`miss_dwords`](Lowered::miss_dwords) zeroed dwords: each
    /// wave that stops is counted there by its status, as a draw entry
    /// counts a lane, and [`draw_outcome`](Lowered::draw_outcome) reads
    /// them (the slot of an export with no meaning stays 0).
    ///
    /// A group of more than one wave, or one whose program shares its
    /// group ([`shares_group`](Lowered::shares_group)), runs its waves in
    /// thread `x` as `anaconda_wave::group::Group` runs them: each
    /// launched as `anaconda_wave::compute::launch_wave` launches it, at
    /// state `x * waves + w`, then run in turn from barrier to barrier
    /// until none is left running, then each stop counted. Its LDS's
    /// written bits are zeroed first. Its `waves` buffer holds `waves`
    /// states a group.
    ///
    /// Refused for a program lowered with read-only memory
    /// ([`DrawError::ReadOnly`]), for a group of no threads or of more
    /// than [`COMPUTE_GROUP_WAVES`] waves' ([`DrawError::GroupThreads`]),
    /// and for a form of waves of another size than the program was lowered
    /// for ([`DrawError::WaveSize`]).
    pub fn compute_waves(&self, form: impl Into<GroupForm>) -> Result<String, DrawError> {
        let form = form.into();
        let threads = form.threads_in_all();
        if !self.writable {
            return Err(DrawError::ReadOnly);
        }
        if !(1..=COMPUTE_GROUP_WAVES * GROUP_THREADS).contains(&threads) {
            return Err(DrawError::GroupThreads(threads));
        }
        let lanes = self.layout.lanes();
        if form.wave.lanes() != lanes {
            return Err(DrawError::WaveSize(lanes));
        }
        let waves = form.waves();
        let grouped = waves > 1 || self.shares_group;
        // The last wave's lanes: every other wave's are whole.
        let exec = launch_exec(threads - (waves - 1) * lanes);
        let mut text = self.head.clone();
        for (name, value) in [
            ("LAUNCH_DWORDS", SLOTS as u32),
            ("LAUNCH_FIRST_GROUP", LAUNCH_FIRST_GROUP as u32),
            ("LAUNCH_GROUP_SGPR", LAUNCH_GROUP_SGPR as u32),
            ("LAUNCH_GROUPS", launch_region(self.regions) as u32),
            ("SGPRS", SGPRS as u32),
            ("LAUNCH_EXEC_LOW", exec as u32),
            ("LAUNCH_EXEC_HIGH", (exec >> DWORD_BITS) as u32),
            ("STOP_STEP_LIMIT", STEP_LIMIT_SLOT as u32),
            ("STOP_NO_MEANING", crate::draw::NO_MEANING_SLOT as u32),
            ("STOP_FIRST_REASON", FIRST_REASON_SLOT as u32),
        ] {
            let _ = writeln!(text, "static const uint {name} = {value}u;");
        }
        if grouped {
            for (name, value) in [("GROUP_WAVES", waves as u32), ("WHOLE_EXEC", u32::MAX)] {
                let _ = writeln!(text, "static const uint {name} = {value}u;");
            }
        }
        text += crate::COMPUTE_STATE;
        text += &written_memory(self.regions);
        let _ = writeln!(
            text,
            "RWStructuredBuffer<uint> stops : register(u{COMPUTE_STOPS});"
        );
        text += &self.program;
        text += COUNT_STOP;
        text += &self.report_miss(self.draw_stop_slots());
        if grouped {
            text += &self.group_main(&form);
        } else {
            text += "
[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
wave_base = wave.x * WAVE_DWORDS;
";
            text += &self.launch_statements(
                &form,
                "wave.x",
                ["LAUNCH_EXEC_LOW", "LAUNCH_EXEC_HIGH"],
                "lane",
            );
            text += "run();\nif (ld(STATUS) != ENDED)\n{\n";
            text += self.stopped_calls();
            text += "}\n}\n";
        }
        Ok(indented(&text))
    }

    /// The statements that launch the wave at `wave_base` of a group of
    /// the form `form`: the launch block's scalar head, every other dword
    /// zero, EXEC `exec`, the numbers the form gives of the dispatch's
    /// group `first + group`, and those of each lane's thread `thread`, as
    /// [`GroupForm::thread`] gives them.
    fn launch_statements(
        &self,
        form: &GroupForm,
        group: &str,
        exec: [&str; 2],
        thread: &str,
    ) -> String {
        let [low, high] = exec;
        let mut text = format!(
            "// Two loops: both arms of a ?: are read, and the launch block ends at
// LAUNCH_DWORDS.
for (uint i = 0u; i < LAUNCH_DWORDS; i++)
{{
st(i, launch[i]);
}}
for (uint j = LAUNCH_DWORDS; j < WAVE_DWORDS; j++)
{{
st(j, 0u);
}}
st(EXEC, {low});
st(EXEC + 1u, {high});
"
        );
        let numbers = [
            "group % groups_x",
            "group / groups_x % groups_y",
            "group / groups_x / groups_y",
        ];
        let given = numbers.iter().zip(form.group_numbers);
        let stores: String = given
            .filter(|(_, given)| *given)
            .enumerate()
            .map(|(n, (number, _))| format!("st(group_sgpr + {n}u, {number});\n"))
            .collect();
        let _ = write!(
            text,
            "uint group = launch[LAUNCH_FIRST_GROUP] + {group};
uint groups_x = launch[LAUNCH_GROUPS];
uint groups_y = launch[LAUNCH_GROUPS + 1u];
// The host gives SGPRs (Layout::compute_launch); one past them would
// write the state's other dwords.
uint group_sgpr = launch[LAUNCH_GROUP_SGPR];
if (group_sgpr + {}u <= SGPRS)
{{
{stores}}}
",
            stores.lines().count()
        );
        let [x, y, z] = form.threads;
        let in_x = match y * z {
            1 => thread.to_string(),
            _ => format!("({thread}) % {x}u"),
        };
        let numbers = [
            in_x,
            format!("({thread}) / {x}u % {y}u"),
            format!("({thread}) / {}u % {z}u", x * y),
        ];
        // Only a VGPR the program names has state, and the number in a
        // dimension of one thread is the 0 that state starts as.
        let stores: String = (THREAD_VGPR..)
            .zip(numbers.iter().zip(form.threads))
            .take(form.thread_numbers)
            .filter(|(vgpr, (_, threads))| *vgpr == THREAD_VGPR || *threads > 1)
            .filter_map(|(vgpr, (number, _))| {
                let first = self.layout.first(Slot::Vgpr(vgpr))?;
                Some(format!("st({first}u + lane, {number});\n"))
            })
            .collect();
        if !stores.is_empty() {
            let _ = write!(
                text,
                "for (uint lane = 0u; lane < LANES; lane++)
{{
{stores}}}
"
            );
        }
        text
    }

    /// The entry of a group's waves run together (§12.4 step 35), as
    /// [`compute_waves`](Lowered::compute_waves) gives it. The loops over
    /// the waves are `[fastopt]`, as `run()`'s is, so `run()`, called
    /// once, is not unrolled into copies.
    fn group_main(&self, form: &GroupForm) -> String {
        // The high dword of a wave of 32 lanes is 0 in every wave.
        let exec_high = match form.wave {
            Wave::Wave32 => "LAUNCH_EXEC_HIGH",
            Wave::Wave64 => "last ? LAUNCH_EXEC_HIGH : WHOLE_EXEC",
        };
        let mut text = String::from(
            "
// Launches wave `w` of the pass's group `group_x` at its state.
void launch_wave(uint group_x, uint w)
{
wave_base = (group_x * GROUP_WAVES + w) * WAVE_DWORDS;
bool last = w + 1u == GROUP_WAVES;
",
        );
        text += &self.launch_statements(
            form,
            "group_x",
            ["last ? LAUNCH_EXEC_LOW : WHOLE_EXEC", exec_high],
            "w * LANES + lane",
        );
        text += "st(STATUS, RUNNING);
}

[numthreads(1, 1, 1)]
void main(uint3 wave : SV_DispatchThreadID)
{
";
        if self.lds {
            text += "for (uint b = 0u; b < LDS_WRITTEN_DWORDS; b++)
{
lds_written[b] = 0u;
}
";
        }
        // A wave goes on from a barrier once every wave still running is
        // at one; a wave that ended or stopped is not waited for.
        let release = if !self.barriers.is_empty() {
            "if (ld(STATUS) == AT_BARRIER)\n{\nst(STATUS, RUNNING);\nlive++;\n}\n"
        } else {
            ""
        };
        // A wide entry's miss is one static for all the group's waves:
        // reported right after the run that stopped, so a later wave's miss
        // does not overwrite it (§12.4 step 56).
        let report = if self.learns { "report_miss();\n" } else { "" };
        text += &format!(
            "[fastopt] for (uint w = 0u; w < GROUP_WAVES; w++)
{{
launch_wave(wave.x, w);
}}
uint live = GROUP_WAVES;
[fastopt] while (live != 0u)
{{
live = 0u;
[fastopt] for (uint v = 0u; v < GROUP_WAVES; v++)
{{
wave_base = (wave.x * GROUP_WAVES + v) * WAVE_DWORDS;
if (ld(STATUS) == RUNNING)
{{
run();
{report}}}
{release}}}
}}
[fastopt] for (uint e = 0u; e < GROUP_WAVES; e++)
{{
wave_base = (wave.x * GROUP_WAVES + e) * WAVE_DWORDS;
if (ld(STATUS) != ENDED)
{{
{stopped}}}
}}
}}
",
            stopped = "count_stop();\n"
        );
        text
    }

    /// What the one-wave compute entry calls for a wave that stopped; the
    /// grouped entry reports its miss after the run that stopped.
    fn stopped_calls(&self) -> &'static str {
        if self.learns {
            "count_stop();\nreport_miss();\n"
        } else {
            "count_stop();\n"
        }
    }

    /// Dwords the entry's `stops` buffer has after its
    /// [`draw_stop_slots`](Lowered::draw_stop_slots), or a mesh shader's
    /// after its [`mesh_stop_names`](crate::mesh_stop_names)': [`MISS_DWORDS`]
    /// for one that learns ([`Lowered::learns`]), which reports an address
    /// there, else none.
    pub fn miss_dwords(&self) -> usize {
        if self.learns {
            MISS_DWORDS
        } else {
            0
        }
    }
}

/// Dwords the `stops` buffer of an entry that learns ([`Lowered::learns`])
/// holds after its stop slots (docs/shader-draw-form.md §12.4 steps 56 and
/// 134): a flag, then the low and high halves of the address a stopped
/// wave's load was not given, written whole by the first such wave of the
/// dispatch or draw.
pub const MISS_DWORDS: usize = 3;

impl Lowered {
    /// An entry's report of the address a load was not given (`missed`,
    /// learned.hlsl), once a dispatch or a stage of a draw, for a `stops`
    /// buffer of `slots` slots before its [`MISS_DWORDS`]: the first wave
    /// that stopped for that takes the flag and writes it, so its two halves
    /// are one wave's. Nothing for an entry that does not learn.
    pub(crate) fn report_miss(&self, slots: usize) -> String {
        if !self.learns {
            return String::new();
        }
        let statuses: String = crate::not_given_stop_slots(self.stops())
            .iter()
            .map(|slot| format!("case {}u:\nbreak;\n", slot - FIRST_REASON_SLOT + 1))
            .collect();
        // A draw's report does nothing but teach, so an entry FXC compiled,
        // which has no table, makes none; and it has one a stage, which an
        // address that could name no commit would take from a wave whose
        // address does. A dispatch's is logged and names a region too (§12.4
        // steps 56 and 86).
        let [only, teaches, end] = match self.writable {
            true => [""; 3],
            false => [
                "#if __SHADER_TARGET_MAJOR >= 6\n",
                " && missed.y != 0u && (missed.x & 3u) == 0u",
                "#endif\n",
            ],
        };
        format!(
            "static const uint STOP_MISS_FLAG = {slots}u;

// Reports what this wave was not given, if that stopped it, once a dispatch
// or a stage of a draw, after the stop slots.
void report_miss()
{{
{only}uint not_given = 1u;
switch (ld(STATUS))
{{
default:
not_given = 0u;
break;
{statuses}}}
if (not_given != 0u && missed_set != 0u{teaches})
{{
uint was;
InterlockedCompareExchange(stops[STOP_MISS_FLAG], 0u, 1u, was);
if (was == 0u)
{{
stops[STOP_MISS_FLAG + 1u] = missed.x;
stops[STOP_MISS_FLAG + 2u] = missed.y;
}}
}}
{end}}}
"
        )
    }
}

#[cfg(test)]
pub(crate) mod tests;
