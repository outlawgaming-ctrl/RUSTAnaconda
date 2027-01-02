//! The queue's execute (docs/shader-draw-form.md §9.6, §9.9 step 11): the
//! title hands the queue its closed lists, and the host hands their
//! recordings to the GPU's replayer.
//!
//! Run 78 read the call site that submits a frame's lists, and its form is
//! the only one served: 1 to [`LISTS_MAX`] lists made here, none twice, a
//! frame token the device handed out, and that site's flags. Any other
//! call, and every call while lists are not recorded, goes to `unserved`
//! as before. The title does not read the result.
//!
//! Each draw and dispatch the replayer does not make counts
//! `Hatch::DrawDropped` here, at execute time, and each barrier record
//! (list slot 146) it does not apply counts `Hatch::BarrierNotApplied`, as
//! each texture copy (slots 85 and 86) it does not make counts
//! `Hatch::CopySkipped` (§12.4 step 128). Which hatch counts a
//! refused clear is the owner's decision (§9.9 step 11), so none does.
//! Each made draw counts `Hatch::ShaderApproximate` when its launch SGPRs
//! come from an assumed map, `Hatch::VertexFetchAssumed` when its vertex
//! entry fetches, `Hatch::InterpolationAssumed` when its pixel entry
//! interpolates, runs its pixel's whole quad or is marked for waves of 32
//! lanes, `Hatch::RectangleCullAssumed` when its pipeline asks to cull a
//! rectangle list, and `Hatch::PlaceholderTexture` when its targets' earlier
//! contents are not carried; each made mesh draw counts
//! `Hatch::MeshLaunchAssumed` (docs/shader-draw-form.md §12.4 step 4);
//! and each stop reason a made draw reached counts
//! `Hatch::ShaderStopped` (first-draw PR K item 7).
//!
//! Each value write (list slot 71), timestamp and signal (slot 72) the
//! lists hold is made on the CPU once the host GPU has run every list
//! handed to it so far, in list order and call order, after the writes of
//! every execute before (`GpuMemory::after_work`, docs/shader-draw-form.md
//! §12.4 step 23), so the title never sees a value before the work it
//! follows has run. Each write and timestamp counts
//! `Hatch::GraphicsNotServed`, made or not: its effect is not yet shown
//! by a run, and a made write lands once all the host's work so far has
//! run, not when the host GPU reaches it in its list. A destination not
//! writable as it stands is not written. An execute first waits for the
//! work and the writes of the executes before it, so what it reads of
//! title memory is as when each execute blocked to its end.
//!
//! The results of each query resolve (list slot 30) are written with them,
//! from the host queries that counted the title's (docs/shader-draw-form.md
//! §12.4 step 126); one the host does not know, as when a draw of its query
//! reached a shader stop (step 136), is written as the title's own "not
//! known" and counts `Hatch::QueryResultUnknown`.
//!
//! Each buffer copy (list slot 15) the lists hold is made on the CPU
//! before the replay, in list order and call order, counted
//! `Hatch::BufferCopyOnCpu`, made or not: it lands before any of the
//! lists' draws runs, not in order with them.
//!
//! Where the group counts of each indirect dispatch (list slot 61) the
//! lists hold lie, and what marked their buffer as one the title's GPU may
//! write, is found after those copies and kept with the recording; replay
//! reads the counts in command order, after the host's work before them
//! when a made dispatch, or a made draw's vertices, may have written them
//! (docs/shader-draw-form.md §12.4 steps 6 and 130, compute replay plan C6). Each draw made from one counts
//! `Hatch::MeshIndirectAssumed`: the argument's layout is assumed, and
//! nothing shows that the title's GPU does not write an unmarked buffer.
//! Each wait the host took to read one counts `Hatch::IndirectFlush`.
//! An indirect compute dispatch's argument in a buffer a barrier marked is
//! taken as GPU-written only where a writable view read from a dispatch's
//! root table so far overlaps its counts; elsewhere it is the CPU's,
//! counted `Hatch::ComputeIndirectAssumed` when made
//! (docs/shader-draw-form.md §12.4 step 18). An indirect mesh dispatch's
//! argument follows the same rule, counted `Hatch::MeshIndirectAssumed`
//! (step 19); one read so from a buffer that work whose writes are not
//! known left stale also counts `Hatch::IndirectUnseenPastUnknown`. An
//! argument a writable view reaches, none of whose bytes is stale, read
//! past such work counts `Hatch::IndirectSeenPastUnknown`
//! (docs/shader-draw-form.md §12.4 step 47). Each
//! argument a writable view reaches, read from a buffer a refused
//! group-shared dispatch named while open, counts
//! `Hatch::ComputePartialWriter`.
//!
//! The mark for list calls that were not recorded is built
//! (`Unresolved::Marked`), and so are host pipelines by description
//! number and the first real resolver, behind `ANACONDA_DRAW_RESOLVE`
//! (first-draw PR K). Not built yet: queue waits that hold work.

use super::list::{self, List, POINTER_BYTES, VALUE_BYTES};
use super::pages;
use super::view::host_resource;
use super::{
    is_kind, trace, unserved, Object, EXECUTE_COMMAND_LISTS, LIST_KIND, QUEUE_KIND, S_OK, TOKENS,
};
use crate::shaders::{title_bytes, title_write, TitlePages};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::list::query::{Count, ReadSamples, Resolve, Unknown};
use anaconda_memory::list::replay::{
    passed_log_mark, Executed, FirstDispatches, FirstMeshIndirects, Unresolved,
};
use anaconda_memory::list::table::{
    wanted_tables, TableRead, TablesToRead, WriteTargets, DESCRIPTORS_READ,
};
use anaconda_memory::list::view::DESCRIPTOR_BYTES;
use anaconda_memory::list::{Command, Recording};
use anaconda_memory::pool::PoolKept;
use anaconda_memory::GpuMemory;
use anaconda_native::{with_run, RunContext};
use anaconda_pipeline::root_signature::RootLayout;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// The most lists one call submits: the call site sends its batch when it
/// holds this many.
const LISTS_MAX: u32 = 256;

/// The flags of the call site that submits a frame's lists. The queue's
/// other call site passes 0 with a list no served method records; it stays
/// unserved. What the flags mean is not known.
const FRAME_LISTS_FLAGS: u32 = 3;

/// The words a queue method is passed after `this`, as `method` logs them.
type Words = [usize; trace::ARGS];

/// Slot 35, the console queue's execute: `(u32 count, *const *list, u64
/// frame token, u32 flags)`, the flags a dword on the stack (run 78).
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn execute_command_lists(
    this: *const Object,
    a: usize,
    b: usize,
    c: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    let words = [a, b, c, s0, s1, s2, s3, s4];
    let last_token = TOKENS.load(Ordering::Relaxed);
    let executed = with_run(|run| executed(run, this, words, last_token));
    match executed.flatten() {
        Some(()) => {
            trace::mark(
                QUEUE_KIND,
                EXECUTE_COMMAND_LISTS,
                this as usize,
                &words[..4],
            );
            S_OK
        }
        None => unserved(QUEUE_KIND, EXECUTE_COMMAND_LISTS, this as usize, words),
    }
}

/// Slot 31, the console queue's page mappings (docs/shader-draw-form.md
/// §12.4 steps 60 and 60b): served in a run, `S_OK` when every batch
/// was; otherwise (no run, a refusal, or the compare switch) answered as
/// any unserved method.
#[allow(clippy::too_many_arguments)]
pub(super) extern "win64" fn queue_page_mappings(
    this: *const Object,
    a: usize,
    b: usize,
    c: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    s4: usize,
) -> u32 {
    let words = [a, b, c, s0, s1, s2, s3, s4];
    if with_run(|run| pages::take(&run.hatches, words)) == Some(true) {
        return S_OK;
    }
    unserved(QUEUE_KIND, pages::QUEUE_PAGE_MAPPINGS, this as usize, words)
}

/// Hands the lists the call submits to the GPU of `run`, when that GPU
/// replays lists and every argument passes (`submitted`), and counts each
/// draw and dispatch it did not make. `None` when nothing was handed over.
fn executed(run: &RunContext, this: *const Object, words: Words, last_token: u64) -> Option<()> {
    let gpu = run.gpu().filter(|gpu| gpu.replays_lists())?;
    let lists = submitted(this, words, last_token)?;
    let executed = hand_over(gpu, &lists, &run.hatches);
    count_hatches(&run.hatches, &executed);
    Some(())
}

/// Counts in `hatches` what `executed` skipped or approximated: each draw
/// and dispatch not made (`DrawDropped`), each barrier record not applied
/// (`BarrierNotApplied`), each made draw whose launch
/// SGPRs come from an assumed map and each made dispatch of a program that
/// holds an instruction whose result is not established
/// (`ShaderApproximate`), each made draw whose vertex entry fetches (`VertexFetchAssumed`), whose pixel entry interpolates,
/// runs its pixel's whole quad or is marked for waves of 32 lanes
/// (`InterpolationAssumed`), whose pipeline asks to cull a rectangle list
/// (`RectangleCullAssumed`), or whose targets' earlier contents are not
/// carried (`PlaceholderTexture`), each made mesh draw (`MeshLaunchAssumed`), each made dispatch
/// (`ComputeLaunchAssumed`), each stop reason a made draw or dispatch
/// reached (`ShaderStopped`), each wait to read an indirect argument
/// (`IndirectFlush`), each made indirect dispatch
/// (`ComputeIndirectAssumed`), each argument a writable view reaches read
/// past a refused group-shared writer (`ComputePartialWriter`), each
/// one no view reaches read past work whose writes are not known
/// (`IndirectUnseenPastUnknown`), and each one a view reaches so read
/// (`IndirectSeenPastUnknown`), each made dispatch of a program that
/// gathers from an assumed depth pyramid (`DepthPyramidAssumed`), and each
/// refused dispatch of an accepted group-shared pass taken to have
/// written nothing (`GroupSharedPassSkipped`), and each made dispatch of a
/// program that reads 0 for a scalar dword past its bound
/// (`ScalarLoadPastBoundZero`), and each made dispatch of a program on an
/// LDS of the assumed size (`LdsSizeAssumed`), and each named slot a made
/// dispatch passed over in no held commit, or a made mesh draw or draw of
/// several tables was not given whole (`SlotInNoCommitPassedOver`),
/// and each heap record of a made dispatch whose buffer was given regions
/// for part of its span or none of it (`HeapRecordPartlyGiven`), and each
/// made dispatch or stage of a made draw whose stop taught a held commit
/// (`RegionLearnedFromStop`), and each barrier record applied from the
/// host's state (`BarrierFromHostState`), and each mesh draw the fault
/// guard refused (`MeshDrawFaultGuarded`, docs/shader-draw-form.md §12.4
/// step 64), which is also a draw not made, and each made draw or dispatch
/// that reads a texture loaded from title memory (`TextureLoadAssumed`), and
/// each that reads an image by a sample that picks its levels
/// (`SampleFootprintAssumed`), and each made draw whose pixels store to an
/// image under a test that may reject them (`PixelStoreDepthAssumed`), and
/// each whose vertices were given a region of title memory to store to
/// (`VertexStoreAssumed`), each query result not known
/// (`QueryResultUnknown`), and each texture copy not made (`CopySkipped`).
fn count_hatches(hatches: &HatchTally, executed: &Executed) {
    list::count_dropped(hatches, not_made(executed));
    list::count_unapplied(hatches, executed.barriers_refused.total());
    list::count(
        hatches,
        Hatch::ShaderApproximate,
        executed.draws_approximate + executed.dispatches_approximate,
    );
    list::count(
        hatches,
        Hatch::VertexFetchAssumed,
        executed.draws_fetch_assumed,
    );
    list::count(
        hatches,
        Hatch::InterpolationAssumed,
        executed.draws_interpolation_assumed,
    );
    list::count(
        hatches,
        Hatch::RectangleCullAssumed,
        executed.draws_rectangle_cull_assumed,
    );
    list::count(
        hatches,
        Hatch::PlaceholderTexture,
        executed.draws_placeholder + executed.dispatches_placeholder,
    );
    list::count(
        hatches,
        Hatch::TextureLoadAssumed,
        executed.draws_loaded + executed.dispatches_loaded,
    );
    list::count(
        hatches,
        Hatch::SampleFootprintAssumed,
        executed.draws_footprint_assumed + executed.dispatches_footprint_assumed,
    );
    list::count(
        hatches,
        Hatch::PixelStoreDepthAssumed,
        executed.draws_store_depth_assumed,
    );
    list::count(
        hatches,
        Hatch::VertexStoreAssumed,
        executed.draws_vertex_store_assumed,
    );
    list::count(
        hatches,
        Hatch::QueryResultUnknown,
        executed.query_results_unknown,
    );
    list::count(hatches, Hatch::CopySkipped, executed.copies_refused.total());
    list::count(
        hatches,
        Hatch::MeshLaunchAssumed,
        executed.draws_mesh_launch_assumed,
    );
    // An indirect count of 0 read at once (from a buffer nothing marked,
    // or bytes no writable view reaches) rests on the same assumption as a
    // made one's.
    list::count(
        hatches,
        Hatch::MeshIndirectAssumed,
        executed.draws_mesh_indirect_assumed + executed.mesh_indirect_empty_assumed,
    );
    // Every made dispatch is launched by the assumed launch facts.
    list::count(
        hatches,
        Hatch::ComputeLaunchAssumed,
        executed.dispatches_made,
    );
    list::count(hatches, Hatch::ShaderStopped, executed.stops_reached);
    list::count(hatches, Hatch::GpuStepLimitHit, executed.step_limits_hit);
    list::count(hatches, Hatch::IndirectFlush, executed.indirect_flushes);
    list::count(
        hatches,
        Hatch::ComputeIndirectAssumed,
        executed.dispatches_indirect_assumed + executed.dispatches_indirect_empty_assumed,
    );
    list::count(
        hatches,
        Hatch::ComputePartialWriter,
        executed.partial_writer_reads,
    );
    list::count(
        hatches,
        Hatch::IndirectUnseenPastUnknown,
        executed.unseen_past_unknown_reads,
    );
    list::count(
        hatches,
        Hatch::IndirectSeenPastUnknown,
        executed.seen_past_unknown_reads,
    );
    list::count(
        hatches,
        Hatch::DepthPyramidAssumed,
        executed.dispatches_depth_assumed,
    );
    list::count(
        hatches,
        Hatch::GroupSharedPassSkipped,
        executed.group_shared_skipped,
    );
    list::count(
        hatches,
        Hatch::ScalarLoadPastBoundZero,
        executed.dispatches_past_bound_zero,
    );
    list::count(
        hatches,
        Hatch::LdsSizeAssumed,
        executed.dispatches_lds_assumed,
    );
    list::count(
        hatches,
        Hatch::SlotInNoCommitPassedOver,
        executed.slots_in_no_commit,
    );
    list::count(
        hatches,
        Hatch::HeapRecordPartlyGiven,
        executed.heap_records_partly,
    );
    list::count(
        hatches,
        Hatch::RegionLearnedFromStop,
        executed.regions_learned_from_stop,
    );
    list::count(
        hatches,
        Hatch::BarrierFromHostState,
        executed.barriers_from_host_state,
    );
    list::count(hatches, Hatch::TwinSpilled, executed.twins_spilled);
    list::count(hatches, Hatch::TwinNotWatched, executed.twins_not_watched);
    list::count(hatches, Hatch::TwinGpuWritten, executed.twins_gpu_written);
    list::count(hatches, Hatch::TwinCopyFailed, executed.twins_copy_failed);
    list::count(hatches, Hatch::TwinUnseenReads, executed.twins_unseen_reads);
    list::count(
        hatches,
        Hatch::TwinReadsCollapsed,
        executed.twins_reads_collapsed,
    );
    list::count(
        hatches,
        Hatch::TwinOverlappedUnreadable,
        executed.twins_overlapped_unreadable,
    );
    for (why, &n) in PoolKept::ALL.iter().zip(&executed.pool_kept) {
        list::count(hatches, pool_hatch(*why), n);
    }
    list::count(hatches, Hatch::PoolTrimRefused, executed.pool_trim_refused);
    list::count(
        hatches,
        Hatch::PoolTrimUnlocked,
        executed.pool_trim_unlocked,
    );
    list::count(
        hatches,
        Hatch::MeshDrawFaultGuarded,
        executed.draws_refused.of(Unresolved::MeshFaultGuard),
    );
}

/// The hatch a pool chunk kept in system RAM for `why` counts
/// (docs/shader-draw-form.md §12.4 step 67.11): the twins' own where the
/// reason is theirs.
fn pool_hatch(why: PoolKept) -> Hatch {
    match why {
        PoolKept::Unavailable => Hatch::PoolVramUnavailable,
        PoolKept::Crossed => Hatch::PoolChunkCrossed,
        PoolKept::NoSection => Hatch::PoolChunkNoSection,
        PoolKept::GpuWritten => Hatch::TwinGpuWritten,
        PoolKept::Spilled => Hatch::TwinSpilled,
        PoolKept::Hot => Hatch::PoolTwinHot,
        PoolKept::ProtectRefused => Hatch::PoolProtectRefused,
        PoolKept::UnseenReads => Hatch::TwinUnseenReads,
        PoolKept::ReadRefused => Hatch::PoolReadRefused,
        PoolKept::CopyFailed => Hatch::TwinCopyFailed,
    }
}

/// The lists a call on the queue `this` submits, in the title's order,
/// when every argument is what the frame's call site passes: `last_token`
/// is the newest frame token the device handed out.
fn submitted(this: *const Object, words: Words, last_token: u64) -> Option<Vec<&'static List>> {
    // The call site writes 32 bits of the count and of the flags, the
    // flags to a stack slot whose high half is stale.
    let (count, at, token, flags) = (
        words[0] as u32,
        words[1] as u64,
        words[2] as u64,
        words[3] as u32,
    );
    // A token is 1 or more and never ahead of the device's count. A batch
    // sent when no frame is open carries none; that was never logged.
    let token_handed_out = (1..=last_token).contains(&token);
    if !is_kind(this.cast(), QUEUE_KIND) || flags != FRAME_LISTS_FLAGS || !token_handed_out {
        return None;
    }
    let entries = list::counted(count, LISTS_MAX, POINTER_BYTES, at)?;
    let mut lists: Vec<&'static List> = Vec::with_capacity(count as usize);
    for entry in entries.chunks_exact(POINTER_BYTES) {
        let id = u64::from_le_bytes(entry.try_into().ok()?);
        let p = id as *const c_void;
        // A list twice in one call is not what the call site builds, and
        // locking it twice would never return.
        if !list::host_object(id, LIST_KIND) || lists.iter().any(|l| std::ptr::eq(*l, p.cast())) {
            return None;
        }
        // SAFETY: a list this module made, alive for the process.
        lists.push(unsafe { &*p.cast::<List>() });
    }
    Some(lists)
}

/// Hands the recordings of `lists` to `gpu`, in order, with every list
/// locked until the GPU has answered, has it make their query results,
/// value writes, timestamps and signals once it has run them
/// ([`TitleWrites`]), and notes on each list that an execute took it. Each
/// write and timestamp, made or not, is counted in `hatches`.
///
/// It first waits for the GPU to finish the executes before
/// ([`GpuMemory::finish_work`]): the copies made on the CPU, the reads of
/// title memory below and the check of the lists' waits then see title
/// memory, the earlier executes' signals included, as they did when an
/// execute blocked to its end (docs/shader-draw-form.md §12.4 step 23).
fn hand_over(gpu: &dyn GpuMemory, lists: &[&List], hatches: &HatchTally) -> Executed {
    // The title has more than one queue, and the GPU gives the query
    // results of its last execute: a second one must not come between.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    list::count_stops(hatches, gpu.finish_work());
    let mut locked: Vec<_> = lists.iter().map(|list| list.recording()).collect();
    // shortcut: each copy lands before any of the lists' draws runs, not
    // in order with them; replay it on the host GPU in order (step 3).
    for copy in locked.iter().flat_map(|r| r.copies()) {
        // Counted made or not: a made copy lands early (the shortcut above).
        if let Some(bytes) = title_bytes(copy.src, copy.bytes) {
            title_write(copy.dst, &bytes);
        }
        hatches.add(Hatch::BufferCopyOnCpu);
    }
    // After the copies, which may mark a buffer.
    for recorded in &mut locked {
        find_arguments(recorded);
    }
    // After the arguments, whose buffers the tables are checked against.
    for recorded in &mut locked {
        read_dispatch_tables(recorded);
    }
    // After the tables, whose writable views it is checked against.
    let targets = super::write_targets();
    for recorded in &mut locked {
        seen_written(recorded, &targets);
    }
    drop(targets);
    let dispatch_indirects = locked
        .iter()
        .flat_map(|r| r.commands())
        .filter_map(|c| match *c {
            Command::DispatchIndirect { arguments, offset } => Some((arguments, offset)),
            _ => None,
        });
    for (arguments, offset) in dispatch_indirects {
        list::log_dispatch_argument(arguments, offset);
    }
    let recordings: Vec<&Recording> = locked.iter().map(|recorded| &***recorded).collect();
    // shortcut: lists run on the CPU's view in submit order and cannot
    // block, so an unmet wait only counts; order it on the host queue with
    // a host fence (step 3).
    for (address, value) in recordings.iter().flat_map(|r| r.waits()) {
        let held = title_bytes(address, VALUE64_BYTES).and_then(|b| b.try_into().ok());
        if held.map_or(true, |held| u64::from_le_bytes(held) < value) {
            hatches.add(Hatch::GraphicsNotServed);
        }
    }
    let executed = gpu.execute(&recordings);
    list::note_dispatches_made(executed.dispatches_made);
    let writes = TitleWrites::of(&recordings);
    // Each write and timestamp is counted, made or not: what the call does
    // is a reading of its call site that no run has shown, and a made one
    // lands once all the host's work so far has run, not when the host GPU
    // reaches it in its list (the shortcut on `TitleWrites`).
    for _ in 0..writes.values.len() + writes.timestamps.len() {
        hatches.add(Hatch::GraphicsNotServed);
    }
    let mut reads = gpu.query_results().into_iter();
    let resolves = recordings.iter().flat_map(|r| r.resolves());
    // A buffer the title released since may be the host's memory again, and
    // its object another resource's.
    let held = |r: &Resolve| {
        host_resource(r.buffer)
            .is_some_and(|to| to.address <= r.at && r.at + r.bytes() <= to.address + to.width())
    };
    let results: Vec<(Resolve, Option<ReadSamples>)> = resolves
        .map(|resolve| (resolve, reads.next()))
        .filter(|(resolve, _)| held(resolve))
        .collect();
    let mut spans = writes.spans();
    spans.extend(results.iter().map(|(r, _)| (r.at, r.bytes())));
    // The results before the signals that say they are there.
    let made = move || {
        for (resolve, read) in results {
            write_results(&resolve, read);
        }
        writes.make();
    };
    gpu.after_work(spans, Box::new(made));
    for recorded in &mut locked {
        recorded.mark_executed();
    }
    executed
}

/// The value writes (list slot 71), timestamps and signals (slot 72) of an
/// execute's lists, in list order and call order, to be made once the host
/// GPU has run the work handed to it so far ([`GpuMemory::after_work`]).
// shortcut: made once all the host's work so far has run, not when the
// host GPU reaches each in its list, and the timestamps are the host's
// clock then; write them on the host queue's timeline (step 3).
#[derive(Debug, Default, PartialEq, Eq)]
struct TitleWrites {
    values: Vec<(u64, u32)>,
    timestamps: Vec<u64>,
    signals: Vec<(u64, u64)>,
}

impl TitleWrites {
    /// The writes `recordings` hold.
    fn of(recordings: &[&Recording]) -> TitleWrites {
        TitleWrites {
            values: recordings.iter().flat_map(|r| r.writes()).collect(),
            timestamps: recordings.iter().flat_map(|r| r.timestamps()).collect(),
            signals: recordings.iter().flat_map(|r| r.signals()).collect(),
        }
    }

    /// The title bytes they write, as (address, bytes): a free of other
    /// pages need not wait for them (docs/shader-draw-form.md §12.4 step
    /// 62).
    fn spans(&self) -> Vec<(u64, u64)> {
        let values = self.values.iter().map(|&(at, _)| (at, VALUE_BYTES));
        let timestamps = self.timestamps.iter().map(|&at| (at, VALUE64_BYTES));
        let signals = self.signals.iter().map(|&(at, _)| (at, VALUE64_BYTES));
        values.chain(timestamps).chain(signals).collect()
    }

    /// Makes them: the values, then the timestamps, in ticks of the
    /// frequency the queue reports, then the signals, the order an execute
    /// made them in when it blocked to its end. A destination not writable
    /// as it stands is not written.
    fn make(self) {
        for (address, value) in self.values {
            let bytes = value.to_le_bytes();
            debug_assert_eq!(bytes.len() as u64, VALUE_BYTES);
            title_write(address, &bytes);
        }
        for address in self.timestamps {
            title_write(address, &host_ticks().to_le_bytes());
        }
        for (address, value) in self.signals {
            title_write(address, &value.to_le_bytes());
        }
    }
}

/// Resolves written so far in the run, for the log.
static RESOLVES_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Writes what `resolve` names, as `read` reads it: nothing known without
/// one. Now and then over the run ([`passed_log_mark`]) the samples are
/// logged, as what the title shows may rest on them.
fn write_results(resolve: &Resolve, read: Option<ReadSamples>) {
    let counts = read.map_or(Vec::new(), |read| read());
    let written = title_write(resolve.at, &resolve.results(&counts));
    let before = RESOLVES_WRITTEN.fetch_add(1, Ordering::Relaxed);
    if passed_log_mark(before, before + 1) {
        eprintln!(
            "[graphics] frame {}: query resolve {}: {} results at {:#x}, {}, written {written}",
            trace::frame(),
            before + 1,
            resolve.count,
            resolve.at,
            counted(&counts),
        );
    }
}

/// What the line of a resolve says of its `counts`.
fn counted(counts: &[Count]) -> String {
    let of = |want: fn(&&Count) -> bool| counts.iter().filter(want).count();
    format!(
        "{} counted, {} of them 0, the most samples {}, {} not known for a shader stop",
        of(|c| c.is_ok()),
        of(|c| **c == Ok(0)),
        counts.iter().flatten().max().unwrap_or(&0),
        of(|c| **c == Err(Unknown::Stopped)),
    )
}

/// Finds where each indirect dispatch `recording` holds takes its group
/// counts, with what marked their buffer, and keeps them for this
/// execute's replay to read in command order (compute replay plan C6). One
/// whose counts pass its buffer, or whose buffer is no resource this
/// module made, is left out: replay refuses it as not read.
fn find_arguments(recording: &mut Recording) {
    let mut found = Vec::new();
    for (index, arguments, offset) in recording.indirects() {
        let argument = match recording.commands()[index] {
            Command::DispatchMeshIndirect { .. } => list::mesh_argument(arguments, offset),
            _ => list::indirect_argument(arguments, offset).map(|(argument, _)| argument),
        };
        found.extend(argument.map(|argument| (index, argument)));
    }
    recording.set_arguments(found);
}

/// Takes each indirect compute and mesh dispatch's argument in
/// `recording` as `targets` shows its GPU writes it
/// ([`WriteTargets::seen_argument`], docs/shader-draw-form.md §12.4 steps
/// 18 and 19): a barrier's mark only where a writable view read so far
/// overlaps its counts. An argument read before its writer's tables were
/// read is taken as the CPU's; the assumed hatches of both kinds count
/// that risk.
fn seen_written(recording: &mut Recording, targets: &WriteTargets) {
    let found = recording.indirects().filter_map(|(index, _, _)| {
        let argument = recording.argument(index)?;
        Some((index, targets.seen_argument(argument)))
    });
    let found = found.collect();
    recording.set_arguments(found);
}

/// How many dispatches of each compute program had their tables read for
/// the lines of the ones the replayer refuses ([`FirstDispatches`]). The
/// queue cannot tell the reasons, so a line of a later reason has no tables
/// when its dispatch came after a mark. The tables of every other are read,
/// but the line may say that their buffers were not checked.
static TABLES_READ: Mutex<FirstDispatches> = Mutex::new(FirstDispatches::new());

/// How many indirect mesh dispatches of each description had their graphics
/// tables read, for the line of the first the replayer refuses
/// ([`FirstMeshIndirects`]).
static MESH_TABLES_READ: Mutex<FirstMeshIndirects> = Mutex::new(FirstMeshIndirects::new());

/// Compute root signatures already described for a logged dispatch.
static ROOT_SIGNATURES_SAID: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

/// Reads, from title memory now, the first descriptors of each compute
/// root table of the dispatches `recording` holds that are logged, and of
/// each graphics root table of the first indirect mesh dispatches of each
/// description that may be refused, and keeps them for this execute's
/// replay to log (docs/shader-draw-form.md §12.4 step 7, compute replay
/// plan E). For each logged dispatch it also logs its compute root
/// signature's parameters, once a root signature, and an indirect one's
/// argument with its program. Evidence only: the bytes are read unordered
/// with the title's GPU work. Read after the mesh counts, which decide
/// which mesh dispatches may be refused.
///
/// The tables of every dispatch, direct or indirect, of a program that has
/// an entry are read too, once each with the logged ones: the host
/// binds the buffers its program's slots name from them (compute replay
/// plan D). So are those of every other dispatch not after a mark: what a
/// refused one may write is named by its tables' writable views, each
/// kept in the write targets for the run (docs/shader-draw-form.md §12.4
/// step 18). A table read for several dispatches of the execute's list is
/// read from title memory once, as far as the most any of them wants
/// (`WantedTables::descriptors`, §12.4 step 41), up to where its readable
/// bytes end.
fn read_dispatch_tables(recording: &mut Recording) {
    let mut wanted = {
        let mut first = TABLES_READ.lock().unwrap_or_else(PoisonError::into_inner);
        let mut first_meshes = MESH_TABLES_READ
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        wanted_tables(recording, &mut first, &mut first_meshes)
    };
    for dispatch in &wanted.logged {
        if let Some(signature) = dispatch.root_signature {
            log_root_signature_once(signature);
        }
        if let Some((arguments, offset)) = dispatch.indirect {
            list::log_program_dispatch_argument(dispatch.program, arguments, offset);
        }
    }
    let descriptor = DESCRIPTOR_BYTES as u64;
    let descriptors = std::mem::take(&mut wanted.descriptors);
    let want = |handle| {
        let count = descriptors
            .get(&handle)
            .copied()
            .unwrap_or(DESCRIPTORS_READ);
        count as u64 * descriptor
    };
    let mut pages = TitlePages::default();
    let mut read_at = |handle| pages.read_prefix(handle, want(handle), descriptor);
    let wanted = wanted.by_command();
    // Each distinct table's bytes, copied once through `pages` before the
    // write targets are locked: other threads mark buffers while title
    // memory is read.
    let bytes: BTreeMap<u64, Option<TableBytes>> = wanted
        .values()
        .flat_map(|wanted| wanted.tables.values())
        .map(|&handle| (handle, read_at(handle)))
        .collect();
    let mut targets = super::write_targets();
    let mut held = BTreeMap::new();
    let read: Vec<_> = wanted
        .into_iter()
        .map(|(index, wanted)| (index, read_tables(wanted, &bytes, &mut held, &targets)))
        .collect();
    held.values()
        .for_each(|table| targets.add_writable_views(table));
    drop(targets);
    recording.set_dispatch_tables(read);
}

/// A root table's bytes, as the queue reads them: whole descriptors.
type TableBytes = Vec<u8>;

/// Each of `wanted`'s tables, by root parameter index and handle, from the
/// `bytes` copied of its handle, unless `held` holds it from an earlier
/// dispatch of the same list; each read is kept in `held`. Checked against
/// `targets` when the read is logged, and what a dispatch may write
/// through it named from them always. A table on a page not readable is
/// unread.
// shortcut: each dispatch gets its own copy of its tables' reads; share
// them (an index into the list's reads) if a measure shows the copies
// cost.
fn read_tables(
    wanted: TablesToRead,
    bytes: &BTreeMap<u64, Option<TableBytes>>,
    held: &mut BTreeMap<(u32, u64, bool), TableRead>,
    targets: &WriteTargets,
) -> Vec<TableRead> {
    let logged = wanted.logged;
    let read = wanted.tables.into_iter().map(|(table, handle)| {
        let read = held.entry((table, handle, logged)).or_insert_with(|| {
            let bytes = bytes.get(&handle).and_then(Option::as_ref);
            TableRead::of(table, handle, bytes.map(|b| &b[..]), targets, logged)
        });
        read.clone()
    });
    read.collect()
}

/// Logs the parameters of the compute root signature `id`, the first time
/// a logged dispatch binds it (compute replay plan E).
fn log_root_signature_once(id: u64) {
    let first = ROOT_SIGNATURES_SAID
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(id);
    if first {
        eprintln!(
            "[graphics] frame {}: {}",
            super::trace::frame(),
            root_signature_line(id, super::root_layout_of(id))
        );
    }
}

/// The line on compute root signature `id` of a logged dispatch, with its
/// `layout` (parameters: kind, register, space, table ranges) when read.
fn root_signature_line(id: u64, layout: Option<&RootLayout>) -> String {
    let said = layout.map_or("layout not read".to_string(), ToString::to_string);
    format!("compute root signature {id:#x} of a logged dispatch: {said}")
}

/// The bytes a slot 74 wait reads and a slot 72 signal writes.
const VALUE64_BYTES: u64 = 8;

/// The host's clock in ticks of `GetTimestampFrequency`'s rate since the
/// first call: a timestamp that only goes up.
fn host_ticks() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
    const NANOS: u128 = 1_000_000_000;
    (elapsed.as_nanos() * u128::from(super::TIMESTAMP_FREQUENCY) / NANOS) as u64
}

/// How many draws and dispatches `executed` says were not made.
fn not_made(executed: &Executed) -> u64 {
    executed.draws_refused.total() + executed.dispatches_refused.total()
}

#[cfg(test)]
mod tests {
    use super::super::{E_NOTIMPL, HEAP_KIND, VTABLES};
    use super::*;
    use anaconda_memory::list::barrier::TEXTURE_BARRIER_BYTES;
    use anaconda_memory::list::indirect::{Argument, Writer};
    use anaconda_memory::list::replay::refuse_all;
    use anaconda_memory::list::{Command, ComputeForm, ComputePipeline, MESH_ARGUMENT_BYTES};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    const LAST_TOKEN: u64 = 5;
    const DRAW: Command = Command::Draw {
        vertices: 3,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    };

    fn object(kind: usize) -> usize {
        Box::leak(Box::new(Object::new(&VTABLES[kind]))) as *const Object as usize
    }

    /// A list as the creator makes it, holding `commands`.
    fn list(commands: &[Command]) -> &'static List {
        let list = Box::leak(Box::new(List::new(Object::new(&VTABLES[LIST_KIND]))));
        for &command in commands {
            list.recording().push(command);
        }
        list
    }

    fn address(list: &List) -> usize {
        list as *const List as usize
    }

    /// The words of a frame's call for the `lists` at `at`.
    fn words(lists: &[usize], token: u64, flags: usize) -> Words {
        let at = lists.as_ptr() as usize;
        [lists.len(), at, token as usize, flags, 0, 0, 0, 0]
    }

    /// A GPU that says it replays, refuses everything as the default does,
    /// and keeps the command count of each recording it was handed and
    /// where each indirect dispatch's counts were found.
    #[derive(Debug, Default)]
    struct Fake {
        handed: Mutex<Vec<usize>>,
        arguments: Mutex<Vec<Option<Argument>>>,
        /// What the execute read of each dispatch's tables, by its place
        /// among the dispatches.
        dispatch_tables: Mutex<Vec<Option<Vec<TableRead>>>>,
    }

    impl GpuMemory for Fake {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn replays_lists(&self) -> bool {
            true
        }

        fn execute(&self, lists: &[&Recording]) -> Executed {
            let counts = lists.iter().map(|r| r.commands().len());
            self.handed.lock().unwrap().extend(counts);
            let mut held = self.arguments.lock().unwrap();
            for r in lists {
                held.extend(r.indirects().map(|(index, ..)| r.argument(index)));
            }
            let mut tables = self.dispatch_tables.lock().unwrap();
            for r in lists {
                let dispatches = r.commands().iter().enumerate().filter(|(_, c)| {
                    matches!(
                        c,
                        Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                    )
                });
                tables.extend(dispatches.map(|(i, _)| r.dispatch_tables(i).map(<[_]>::to_vec)));
            }
            refuse_all(lists)
        }
    }

    #[test]
    fn the_frames_form_gives_its_lists_in_order() {
        let queue = object(QUEUE_KIND) as *const Object;
        let (a, b) = (list(&[]), list(&[]));
        let entries = [address(b), address(a)];
        // The stack slot's high half is stale, and the token may be older
        // than the last.
        let stale_high = 0xdead_beef_0000_0000 | FRAME_LISTS_FLAGS as usize;
        for (token, flags) in [(LAST_TOKEN, FRAME_LISTS_FLAGS as usize), (1, stale_high)] {
            let got = submitted(queue, words(&entries, token, flags), LAST_TOKEN).unwrap();
            assert!(std::ptr::eq(got[0], b) && std::ptr::eq(got[1], a));
            assert_eq!(got.len(), 2);
        }
        let most = vec![0usize; LISTS_MAX as usize]
            .iter()
            .map(|_| address(list(&[])))
            .collect::<Vec<_>>();
        let got = submitted(queue, words(&most, 2, 3), LAST_TOKEN).unwrap();
        assert_eq!(got.len(), LISTS_MAX as usize);
    }

    #[test]
    fn any_other_call_gives_no_lists() {
        let queue = object(QUEUE_KIND) as *const Object;
        let (a, b) = (list(&[]), list(&[]));
        let good = [address(a), address(b)];
        let flags = FRAME_LISTS_FLAGS as usize;
        assert!(submitted(queue, words(&good, LAST_TOKEN, flags), LAST_TOKEN).is_some());
        let refused = |words: Words, why: &str| {
            assert!(submitted(queue, words, LAST_TOKEN).is_none(), "{why}");
        };
        // The other call site's flags, and flags never seen.
        refused(words(&good, LAST_TOKEN, 0), "flags 0");
        refused(words(&good, LAST_TOKEN, 1), "flags 1");
        refused(words(&good, LAST_TOKEN, 7), "flags 7");
        // No frame open, and a token the device has not handed out.
        refused(words(&good, 0, flags), "token 0");
        refused(words(&good, LAST_TOKEN + 1, flags), "a token ahead");
        // The count and the array.
        let mut none = words(&good, LAST_TOKEN, flags);
        none[0] = 0;
        refused(none, "no lists");
        let past: Vec<usize> = (0..=LISTS_MAX).map(|_| address(list(&[]))).collect();
        let mut over = words(&past, LAST_TOKEN, flags);
        over[0] = LISTS_MAX as usize + 1;
        refused(over, "more lists than a batch holds");
        let mut null = words(&good, LAST_TOKEN, flags);
        null[1] = 0;
        refused(null, "no array");
        // Each entry: a list made here, once.
        let heap = object(HEAP_KIND);
        for (entries, why) in [
            ([address(a), 0], "a null entry"),
            ([address(a), heap], "an entry that is no list"),
            ([address(a), address(a)], "a list twice"),
        ] {
            refused(words(&entries, LAST_TOKEN, flags), why);
        }
        // The object itself.
        let not_queue = object(HEAP_KIND) as *const Object;
        let words = words(&good, LAST_TOKEN, flags);
        assert!(submitted(not_queue, words, LAST_TOKEN).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn an_entry_that_cannot_be_read_gives_no_lists() {
        // Without the read through the system, looking at the entry's
        // kind would fault.
        let queue = object(QUEUE_KIND) as *const Object;
        let entries = [super::super::tests::reserved_page()];
        let words = words(&entries, LAST_TOKEN, FRAME_LISTS_FLAGS as usize);
        assert!(submitted(queue, words, LAST_TOKEN).is_none());
    }

    #[test]
    fn the_recordings_are_handed_over_in_order_and_what_is_not_made_counted() {
        let dispatch = Command::Dispatch { x: 2, y: 2, z: 1 };
        let first = list(&[DRAW, dispatch, DRAW]);
        let second = list(&[Command::NoPipeline]);
        let third = list(&[DRAW]);
        let gpu = Fake::default();
        let executed = hand_over(&gpu, &[first, second, third], &HatchTally::new());
        assert_eq!(*gpu.handed.lock().unwrap(), [3, 1, 1]);
        // Nothing is bound, so each draw is refused for its state, and the
        // dispatch for its program.
        assert_eq!(executed.draws_refused.of(Unresolved::State), 3);
        assert_eq!(
            executed.dispatches_refused.of(Unresolved::ComputeNotBound),
            1
        );
        assert_eq!(not_made(&executed), 4);
        let hatches = HatchTally::new();
        list::count_dropped(&hatches, not_made(&executed));
        assert_eq!(hatches.get(Hatch::DrawDropped), 4);

        // The execute counted them, so the lists' resets count none; the
        // locks were released, or these calls would never return. A list
        // no execute took still counts its work at its reset, and a taken
        // list the work recorded after the execute.
        let untaken = list(&[DRAW, dispatch]);
        third.recording().push(DRAW);
        assert_eq!(
            hand_over(&gpu, &[], &HatchTally::new())
                .draws_refused
                .total(),
            0
        );
        for (list, never_executed) in [(first, 0), (second, 0), (third, 1), (untaken, 2)] {
            assert_eq!(list.reset(), never_executed);
            assert!(list.recording().commands().is_empty());
        }
    }

    #[test]
    fn an_execute_writes_each_value_in_list_order() {
        let mut slots = [0u32; 2];
        let [at, next] = [0, 1].map(|i| &mut slots[i] as *mut u32 as u64);
        let write = |address, value| Command::WriteValue { address, value };
        let first = list(&[write(at, 1), DRAW, write(next, 7)]);
        let second = list(&[write(at, 2)]);
        let hatches = HatchTally::new();
        hand_over(&Fake::default(), &[first, second], &hatches);
        assert_eq!(slots, [2, 7], "the later list's write wins");
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 3, "each made write");
    }

    #[test]
    fn an_execute_copies_each_buffer_range_in_list_order() {
        let src = [1u8, 2, 3, 4];
        let mut dst = [0u8; 4];
        let at = |b: &[u8]| b.as_ptr() as u64;
        let copy = |dst, src, bytes| {
            Command::CopyBuffer(anaconda_memory::list::copy::BufferCopy { dst, src, bytes })
        };
        let to = dst.as_mut_ptr() as u64;
        let first = list(&[copy(to, at(&src), 4), DRAW]);
        let second = list(&[copy(to + 2, at(&src), 2)]);
        let hatches = HatchTally::new();
        hand_over(&Fake::default(), &[first, second], &hatches);
        assert_eq!(dst, [1, 2, 1, 2], "the later list's copy wins");
        assert_eq!(hatches.get(Hatch::BufferCopyOnCpu), 2, "each copy");
    }

    /// A buffer resource object over the `MESH_ARGUMENT_BYTES` at `at`.
    fn argument_buffer(at: u64) -> u64 {
        buffer_over(at, MESH_ARGUMENT_BYTES, true)
    }

    /// A buffer resource object over the `bytes` at `at`, which are title
    /// memory when `title`.
    fn buffer_over(at: u64, bytes: u64, title: bool) -> u64 {
        let mut desc = vec![0u8; super::super::RESOURCE_DESC_BYTES];
        desc[..4].copy_from_slice(&1u32.to_le_bytes());
        desc[0x10..0x18].copy_from_slice(&bytes.to_le_bytes());
        super::super::view::tests::resource_over(desc, at, title) as u64
    }

    #[test]
    fn an_execute_finds_each_indirect_argument_with_its_buffer_s_mark() {
        // Leaked: the run-wide write targets keep a view over it, so no
        // other test may be handed its address.
        let held: &'static [u32; 3] = Box::leak(Box::new([5, 1, 1]));
        let at = held.as_ptr() as u64;
        let arguments = argument_buffer(at);
        let mesh = |offset| Command::DispatchMeshIndirect {
            arguments,
            offset,
            buffer: at,
        };
        let compute = Command::DispatchIndirect {
            arguments,
            offset: 0,
        };
        let l = list(&[DRAW, mesh(0), compute, mesh(4)]);
        let gpu = Fake::default();
        hand_over(&gpu, &[l], &HatchTally::new());
        let found = |writer| {
            Some(Argument {
                at,
                buffer: at,
                writer,
            })
        };
        // The last one's counts pass the buffer: it is not found.
        let first = [found(Writer::Cpu), found(Writer::Cpu), None];
        assert_eq!(*gpu.arguments.lock().unwrap(), first);
        // Marked since: the next execute finds it with its mark.
        super::super::view::host_resource(arguments)
            .unwrap()
            .mark_gpu_written(super::super::WrittenBy::Barrier);
        let gpu = Fake::default();
        hand_over(&gpu, &[l], &HatchTally::new());
        let marked = [found(Writer::Unseen), found(Writer::Unseen), None];
        assert_eq!(
            *gpu.arguments.lock().unwrap(),
            marked,
            "mesh and compute alike: no writable view read reaches them"
        );
        // A writable view over its counts, read from a table: the mark
        // holds for it too.
        let view = anaconda_memory::list::view::BufferView {
            address: at,
            elements: 3,
            stride: 4,
            format_code: 0,
            writable: true,
        };
        let mut targets = super::super::write_targets();
        let read = TableRead::of(0, 0, Some(&view.descriptor()), &targets, true);
        targets.add_writable_views(&read);
        drop(targets);
        let gpu = Fake::default();
        hand_over(&gpu, &[l], &HatchTally::new());
        let seen = [found(Writer::Barrier), found(Writer::Barrier), None];
        assert_eq!(*gpu.arguments.lock().unwrap(), seen);
    }

    #[test]
    fn an_execute_reads_a_logged_dispatch_s_tables_against_the_mesh_arguments() {
        // A mesh arguments buffer, read in the same execute.
        let mut held = [0u32; 3];
        let at = held.as_mut_ptr() as u64;
        let mesh = Command::DispatchMeshIndirect {
            arguments: argument_buffer(at),
            offset: 0,
            buffer: at,
        };
        // A table whose first descriptor is a raw V# over that buffer, and
        // whose second is another buffer, as a scalar load reads them.
        let v_sharp = |base: u64, bytes: u32| {
            let mut words = [0u32; 8];
            words[..4].copy_from_slice(&[
                base as u32,
                (base >> 32) as u32,
                bytes,
                // A buffer's type (0), no swizzle: a scalar load reads it.
                0,
            ]);
            words
        };
        let mut table = [[0; 8]; anaconda_memory::list::table::DESCRIPTORS_READ];
        table[0] = v_sharp(at, 12);
        table[1] = v_sharp(0x10, 4);
        let handle = table.as_mut_ptr() as u64;
        // A program number no other test logs, so the cap is this test's.
        let program = usize::MAX - 0xc0b;
        let commands = [
            Command::ComputePipeline(ComputePipeline {
                program,
                form: ComputeForm::Waves,
                writes: anaconda_memory::list::ProgramWrites::Unknown,
                view_heap: false,
            }),
            Command::ComputeRootTable { index: 2, handle },
            Command::Dispatch { x: 1, y: 1, z: 1 },
            mesh,
        ];
        let gpu = Fake::default();
        hand_over(&gpu, &[list(&commands)], &HatchTally::new());
        let read = gpu.dispatch_tables.lock().unwrap()[0].clone().unwrap();
        assert_eq!(read.len(), 1);
        let zero = ", 0x0+0x0 raw [0 0 0 0 0 0 0 0]";
        assert_eq!(
            read[0].to_string(),
            format!(
                "2 at {handle:#x}: [{at:#x}+0xc writes candidate (mesh arguments) raw [{:x} {:x} c 0 \
                 0 0 0 0], 0x10+0x4 raw [10 0 4 0 0 0 0 0]{}]",
                at as u32,
                at >> 32,
                zero.repeat(6)
            )
        );
        // Past the program's cap a dispatch of a program that has an entry
        // is still read, for the buffers its slots name; one of a program
        // that has none is too, for what it may write; one after a mark is
        // not.
        for _ in 1..anaconda_memory::list::replay::DISPATCHES_LOGGED_EACH {
            hand_over(&Fake::default(), &[list(&commands)], &HatchTally::new());
        }
        let gpu = Fake::default();
        hand_over(&gpu, &[list(&commands)], &HatchTally::new());
        let unlogged = gpu.dispatch_tables.lock().unwrap()[0].clone().unwrap();
        // Not logged, so not checked against the write targets: the same
        // bytes, said unchecked, never as checked with no candidate.
        let raw = |r: &[TableRead]| {
            let descriptors = r[0].descriptors.clone().unwrap();
            descriptors.iter().map(|d| d.raw).collect::<Vec<_>>()
        };
        assert_eq!(raw(&unlogged), raw(&read));
        let line = unlogged[0].to_string();
        assert!(
            line.contains(&format!("[{at:#x}+0xc writes unchecked raw")),
            "{line}"
        );
        assert!(!line.contains("writes candidate"), "{line}");
        let mut unmade = commands;
        unmade[0] = Command::ComputePipeline(ComputePipeline {
            program,
            form: ComputeForm::Undescribed,
            writes: anaconda_memory::list::ProgramWrites::Unknown,
            view_heap: false,
        });
        let gpu = Fake::default();
        hand_over(&gpu, &[list(&unmade)], &HatchTally::new());
        assert_eq!(gpu.dispatch_tables.lock().unwrap()[0], Some(unlogged));
        let marked = list(&[]);
        marked.recording().mark(0x1a);
        for command in unmade {
            marked.recording().push(command);
        }
        let gpu = Fake::default();
        hand_over(&gpu, &[marked], &HatchTally::new());
        assert_eq!(*gpu.dispatch_tables.lock().unwrap(), [None]);
    }

    #[test]
    fn an_execute_reads_a_table_as_far_as_its_program_s_rows_name() {
        // A program number no other test logs, so the cap is this test's.
        let program = usize::MAX - 0xc0e;
        // 26 descriptors, the last a raw V# a read of eight would miss.
        let mut table = vec![[0u32; 8]; 26];
        table[25][..3].copy_from_slice(&[0x2500, 0, 4]);
        let handle = table.as_mut_ptr() as u64;
        let commands = [
            Command::ComputePipeline(ComputePipeline {
                program,
                form: ComputeForm::Waves,
                writes: anaconda_memory::list::ProgramWrites::Unknown,
                view_heap: false,
            }),
            Command::ComputeRootTable { index: 2, handle },
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ];
        let read_of = |named: Option<u16>| {
            let l = list(&commands);
            if let Some(named) = named {
                let mut slots = anaconda_memory::list::ProgramSlots::default();
                slots.slots_named[2] = named;
                l.recording().set_program_slots(program, slots);
            }
            let gpu = Fake::default();
            hand_over(&gpu, &[l], &HatchTally::new());
            let read = gpu.dispatch_tables.lock().unwrap()[0].clone().unwrap();
            read[0].descriptors.clone().unwrap()
        };
        let named = read_of(Some(26));
        assert_eq!(named.len(), 26, "every slot the rows name");
        assert_eq!(named[25].raw[..3], [0x2500, 0, 4]);
        let unnamed = read_of(None);
        assert_eq!(
            unnamed.len(),
            anaconda_memory::list::table::DESCRIPTORS_READ,
            "no entry: the default read"
        );
    }

    #[test]
    fn a_table_on_an_unmapped_page_is_unread_not_a_fault() {
        // A program number no other test logs, so the cap is this test's.
        let program = usize::MAX - 0xc0c;
        // In the first page, which no system maps.
        let handle = 0x10;
        let commands = [
            Command::ComputePipeline(ComputePipeline {
                program,
                form: ComputeForm::Waves,
                writes: anaconda_memory::list::ProgramWrites::Unknown,
                view_heap: false,
            }),
            Command::ComputeRootTable { index: 1, handle },
            Command::Dispatch { x: 1, y: 1, z: 1 },
        ];
        let gpu = Fake::default();
        hand_over(&gpu, &[list(&commands)], &HatchTally::new());
        let read = gpu.dispatch_tables.lock().unwrap()[0].clone().unwrap();
        assert_eq!(
            read,
            [TableRead::of(1, handle, None, &WriteTargets::new(), false)]
        );
        assert_eq!(read[0].to_string(), "1 at 0x10: unread");
    }

    #[test]
    fn a_logged_dispatch_s_root_signature_line_says_its_layout_or_not() {
        assert_eq!(
            root_signature_line(0xf00, None),
            "compute root signature 0xf00 of a logged dispatch: layout not read"
        );
        let part: Vec<u8> = [1u32, 0, 24, 0, 24, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let layout = anaconda_pipeline::root_signature::parse(&part).unwrap();
        assert_eq!(
            root_signature_line(0xf00, Some(&layout)),
            "compute root signature 0xf00 of a logged dispatch: root signature 1.0 flags 0x0, \
             0 parameters: 0 static samplers:"
        );
    }

    #[test]
    fn an_execute_reads_a_logged_mesh_dispatch_s_graphics_tables() {
        let mut table = [[0u32; 8]; anaconda_memory::list::table::DESCRIPTORS_READ];
        table[0][0] = 0x98;
        let handle = table.as_mut_ptr() as u64;
        // A buffer marked GPU-written, so replay shows the dispatch, under a
        // description no other test names, so its one read is this test's.
        let held = [0u32; 3];
        let arguments = argument_buffer(held.as_ptr() as u64);
        // SAFETY: a resource object `argument_buffer` made.
        let resource = unsafe { &*(arguments as *const super::super::Resource) };
        resource.mark_gpu_written(super::super::WrittenBy::Barrier);
        let mesh = Command::DispatchMeshIndirect {
            arguments,
            offset: 0,
            buffer: 0,
        };
        let pipeline = Command::Pipeline(anaconda_memory::list::Pipeline {
            description: usize::MAX - 0xe0,
            state_carried: true,
            topology_type: anaconda_pipeline::TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: true,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        });
        let commands = [
            pipeline,
            Command::GraphicsRootTable { index: 3, handle },
            mesh,
        ];
        let l = list(&commands);
        hand_over(&Fake::default(), &[l], &HatchTally::new());
        let recording = l.recording();
        let read = recording.dispatch_tables(2).unwrap();
        assert_eq!(read.len(), 1);
        assert!(
            read[0].to_string().starts_with(&format!(
                "3 at {handle:#x}: [0x98+0x0 raw [98 0 0 0 0 0 0 0], "
            )),
            "{}",
            read[0]
        );
    }

    #[test]
    fn a_signal_meets_a_later_execute_s_wait_and_an_unmet_wait_counts() {
        let mut slot = 0u64;
        let at = &mut slot as *mut u64 as u64;
        let wait = list(&[Command::Wait {
            address: at,
            value: 0x254,
        }]);
        let hatches = HatchTally::new();
        hand_over(&Fake::default(), &[wait], &hatches);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1, "unmet");
        let signal = list(&[Command::Signal {
            address: at,
            value: 0x254,
        }]);
        hand_over(&Fake::default(), &[signal], &hatches);
        // SAFETY: the slot outlives the test; the execute wrote it.
        assert_eq!(unsafe { std::ptr::read_volatile(at as *const u64) }, 0x254);
        hand_over(&Fake::default(), &[wait], &hatches);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1, "now met");
    }

    /// A GPU whose work is still running when an execute returns: what
    /// waits for it is held until `finish_work`.
    #[derive(Default)]
    struct Running {
        held: Mutex<Vec<Box<dyn FnOnce() + Send>>>,
    }

    impl std::fmt::Debug for Running {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Running")
        }
    }

    impl GpuMemory for Running {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn after_work(&self, _writes: Vec<(u64, u64)>, action: Box<dyn FnOnce() + Send>) {
            self.held.lock().unwrap().push(action);
        }

        fn finish_work(&self) -> anaconda_memory::list::resolve::StopsRead {
            let held = std::mem::take(&mut *self.held.lock().unwrap());
            held.into_iter().for_each(|action| action());
            anaconda_memory::list::resolve::StopsRead::default()
        }
    }

    /// A GPU that answers each resolve of an execute with the next of
    /// `samples`, notes the spans each action writes and makes it only at
    /// `finish_work`.
    #[derive(Default)]
    struct Counts {
        running: Running,
        samples: Mutex<Vec<Vec<Count>>>,
        spans: Mutex<Vec<(u64, u64)>>,
    }

    impl std::fmt::Debug for Counts {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Counts")
        }
    }

    impl GpuMemory for Counts {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn query_results(&self) -> Vec<ReadSamples> {
            let samples = std::mem::take(&mut *self.samples.lock().unwrap());
            let read = |s| Box::new(move || s) as ReadSamples;
            samples.into_iter().map(read).collect()
        }

        fn after_work(&self, writes: Vec<(u64, u64)>, action: Box<dyn FnOnce() + Send>) {
            self.spans.lock().unwrap().extend(writes);
            self.running.after_work(Vec::new(), action);
        }

        fn finish_work(&self) -> anaconda_memory::list::resolve::StopsRead {
            self.running.finish_work()
        }
    }

    /// The resolve of the first `count` queries of a heap to the start of
    /// the buffer object `buffer` over `at`.
    fn resolved(count: u32, buffer: u64, at: u64) -> Command {
        Command::ResolveQueries(Resolve {
            first: anaconda_memory::list::query::Query {
                heap: 0x5000,
                index: 0,
            },
            count,
            buffer,
            at,
        })
    }

    #[test]
    fn query_results_land_after_the_work_and_before_the_signal_that_follows() {
        let mut slots = [0u64; 4];
        let at = slots.as_mut_ptr() as u64;
        let read = |n: u64| {
            // SAFETY: the slots outlive the test; only an execute writes them.
            unsafe { std::ptr::read_volatile((at as *const u64).add(n as usize)) }
        };
        let buffer = buffer_over(at, 32, false);
        // The signal over the last result shows which of them came last.
        let signal = Command::Signal {
            address: at + 16,
            value: 9,
        };
        let lists = [
            list(&[signal, resolved(3, buffer, at)]),
            list(&[resolved(1, buffer, at + 24)]),
        ];
        let gpu = Counts::default();
        *gpu.samples.lock().unwrap() = vec![vec![Ok(5), Err(Unknown::Stopped), Ok(6)]];
        let hatches = HatchTally::new();
        hand_over(&gpu, &lists, &hatches);
        assert_eq!([read(0), read(1)], [0, 0], "the work may still run");
        assert_eq!(
            *gpu.spans.lock().unwrap(),
            [(at + 16, VALUE64_BYTES), (at, 24), (at + 24, 8)]
        );
        gpu.finish_work();
        // The second resolve is one the GPU gave nothing for.
        let unknown = u64::from(u32::MAX);
        assert_eq!([0, 1, 2, 3].map(read), [5, unknown, 9, unknown]);
        // The default GPU refuses every list: no result is known.
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 0);
        count_hatches(&hatches, &gpu.execute(&[&lists[0].recording()]));
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 3);
    }

    #[test]
    fn a_resolves_line_says_how_many_results_a_shader_stop_left_not_known() {
        let stopped = Err(Unknown::Stopped);
        let counts = [Ok(0), stopped, Ok(7), Err(Unknown::NotCounted), stopped];
        assert_eq!(
            counted(&counts),
            "2 counted, 1 of them 0, the most samples 7, 2 not known for a shader stop"
        );
    }

    #[test]
    fn nothing_is_written_to_a_buffer_the_title_released() {
        let mut slots = [0u64; 4];
        let at = slots.as_mut_ptr() as u64;
        let released = buffer_over(at, 8, false);
        let live = buffer_over(at + 16, 8, false);
        // Recorded for a buffer whose object is now the live one's.
        let taken = [at + 8, at + 24].map(|at| resolved(1, live, at));
        let recorded = list(&[
            resolved(1, released, at),
            taken[0],
            taken[1],
            resolved(1, live, at + 16),
        ]);
        let gpu = Counts::default();
        *gpu.samples.lock().unwrap() = [5, 6, 7, 8].map(|n| vec![Ok(n)]).into();
        assert_eq!(super::super::resource_release(released as *const _), 0);
        hand_over(&gpu, &[recorded], &HatchTally::new());
        gpu.finish_work();
        // SAFETY: the slots outlive the test.
        let wrote = unsafe { std::ptr::read_volatile(at as *const [u64; 4]) };
        assert_eq!(wrote, [0, 0, 8, 0], "the live one's, its own result");
        assert_eq!(*gpu.spans.lock().unwrap(), [(at + 16, 8)]);
    }

    /// A GPU that gives the results of its last execute, as the replayer
    /// does: the address its first resolve names. An execute returns once
    /// another has taken its place, or none has for a moment.
    #[derive(Debug, Default)]
    struct LastExecute {
        last: Mutex<Option<u64>>,
        executed: Condvar,
    }

    impl GpuMemory for LastExecute {
        fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
            Ok(())
        }

        fn execute(&self, lists: &[&Recording]) -> Executed {
            let own = lists[0].resolves().next().map(|r| r.at);
            let mut last = self.last.lock().unwrap();
            *last = own;
            self.executed.notify_all();
            let moment = Duration::from_millis(200);
            let waited = self
                .executed
                .wait_timeout_while(last, moment, |last| *last == own);
            drop(waited.unwrap());
            Executed::default()
        }

        fn query_results(&self) -> Vec<ReadSamples> {
            let last = self.last.lock().unwrap().take();
            let read = |at| Box::new(move || vec![Ok(at)]) as ReadSamples;
            last.into_iter().map(read).collect()
        }
    }

    #[test]
    fn executes_of_two_threads_each_write_their_own_results() {
        let mut slots = [0u64; 2];
        let at = slots.as_mut_ptr() as u64;
        let buffer = buffer_over(at, 16, false);
        let gpu = LastExecute::default();
        std::thread::scope(|threads| {
            for at in [at, at + 8] {
                let gpu = &gpu;
                threads.spawn(move || {
                    let recorded = list(&[resolved(1, buffer, at)]);
                    hand_over(gpu, &[recorded], &HatchTally::new());
                });
            }
        });
        // SAFETY: the slots outlive the test.
        let wrote = unsafe { std::ptr::read_volatile(at as *const [u64; 2]) };
        assert_eq!(wrote, [at, at + 8]);
    }

    #[test]
    fn title_writes_name_the_bytes_each_writes() {
        let writes = TitleWrites {
            values: vec![(0x100, 7)],
            timestamps: vec![0x200],
            signals: vec![(0x300, 9)],
        };
        assert_eq!(
            writes.spans(),
            [
                (0x100, VALUE_BYTES),
                (0x200, VALUE64_BYTES),
                (0x300, VALUE64_BYTES)
            ]
        );
        assert!(TitleWrites::default().spans().is_empty());
    }

    #[test]
    fn writes_and_signals_wait_for_the_work_and_the_next_execute_waits_for_them() {
        let mut slots = [0u64; 2];
        let [value_at, signal_at] = [0, 1].map(|i| &mut slots[i] as *mut u64 as u64);
        let read = |at: u64| {
            // SAFETY: the slots outlive the test; only an execute writes them.
            unsafe { std::ptr::read_volatile(at as *const u64) }
        };
        let signal = list(&[
            Command::WriteValue {
                address: value_at,
                value: 3,
            },
            DRAW,
            Command::Signal {
                address: signal_at,
                value: 0x254,
            },
        ]);
        let gpu = Running::default();
        let hatches = HatchTally::new();
        hand_over(&gpu, &[signal], &hatches);
        assert_eq!(
            [read(value_at), read(signal_at)],
            [0, 0],
            "nothing is seen while the work may run"
        );
        assert_eq!(
            hatches.get(Hatch::GraphicsNotServed),
            1,
            "the write is counted"
        );
        let wait = list(&[Command::Wait {
            address: signal_at,
            value: 0x254,
        }]);
        hand_over(&gpu, &[wait], &hatches);
        assert_eq!([read(value_at), read(signal_at)], [3, 0x254]);
        assert_eq!(
            hatches.get(Hatch::GraphicsNotServed),
            1,
            "the next execute saw the signal: its wait is met"
        );
    }

    #[test]
    fn an_unwritable_value_is_counted() {
        let unwritable = list(&[Command::WriteValue {
            address: 0,
            value: 1,
        }]);
        let hatches = HatchTally::new();
        hand_over(&Fake::default(), &[unwritable], &hatches);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 1);
    }

    #[test]
    fn an_execute_in_a_run_counts_what_its_gpu_does_not_make() {
        use super::super::tests::{run, Replays};
        let queue = object(QUEUE_KIND) as *const Object;
        let flags = FRAME_LISTS_FLAGS as usize;
        let dispatch = Command::Dispatch { x: 2, y: 2, z: 1 };
        let taken = list(&[DRAW, dispatch]);
        let entries = [address(taken)];
        let good = words(&entries, LAST_TOKEN, flags);

        // A GPU that replays no lists, and no GPU: nothing is handed over.
        for gpu in [Some(Replays(false)), None] {
            let (off, hatches) = run(gpu);
            assert_eq!(executed(&off, queue, good, LAST_TOKEN), None);
            assert_eq!(hatches.get(Hatch::DrawDropped), 0);
        }
        // A failed check hands nothing over either.
        let (on, hatches) = run(Some(Replays(true)));
        let other_flags = words(&entries, LAST_TOKEN, 0);
        assert_eq!(executed(&on, queue, other_flags, LAST_TOKEN), None);
        assert_eq!(executed(&on, queue, good, LAST_TOKEN - 1), None);
        assert_eq!(hatches.get(Hatch::DrawDropped), 0);
        assert_eq!(taken.reset(), 2, "no execute took the list");

        // The frame's call: the GPU refuses the draw and the dispatch.
        let taken = list(&[DRAW, dispatch]);
        let entries = [address(taken)];
        let good = words(&entries, LAST_TOKEN, flags);
        assert_eq!(executed(&on, queue, good, LAST_TOKEN), Some(()));
        assert_eq!(hatches.get(Hatch::DrawDropped), 2);
        assert_eq!(taken.reset(), 0, "the execute counted them");

        // An indirect draw is dropped work, counted once, not a call the
        // host does not serve.
        let taken = list(&[Command::DrawIndirect {
            arguments: 0x1000,
            offset: 0,
            indexed: true,
        }]);
        let entries = [address(taken)];
        let good = words(&entries, LAST_TOKEN, flags);
        assert_eq!(executed(&on, queue, good, LAST_TOKEN), Some(()));
        assert_eq!(hatches.get(Hatch::DrawDropped), 3);
        assert_eq!(hatches.get(Hatch::GraphicsNotServed), 0);
        assert_eq!(taken.reset(), 0);

        // Each barrier record the GPU does not apply is counted once, at
        // the execute and not again at the reset.
        let barred = list(&[]);
        let records = barred
            .recording()
            .copy(&[0; 2 * TEXTURE_BARRIER_BYTES])
            .unwrap();
        barred.recording().push(Command::Barrier(records));
        let entries = [address(barred)];
        let good = words(&entries, LAST_TOKEN, flags);
        assert_eq!(executed(&on, queue, good, LAST_TOKEN), Some(()));
        assert_eq!(hatches.get(Hatch::BarrierNotApplied), 2);
        let after = HatchTally::new();
        list::cleared(&after, barred);
        assert_eq!(after.get(Hatch::BarrierNotApplied), 0);
    }

    #[test]
    fn made_work_is_not_counted_dropped() {
        let mut executed = Executed {
            draws_made: 5,
            clears_made: 2,
            ..Executed::default()
        };
        assert_eq!(not_made(&executed), 0);
        executed.draws_refused.add(Unresolved::Topology);
        executed
            .draws_refused
            .add(Unresolved::RectangleTopologyType);
        executed.dispatches_refused.add(Unresolved::Compute);
        // A refused clear has no hatch yet.
        executed.clears_refused.add(Unresolved::Targets);
        assert_eq!(not_made(&executed), 3);
    }

    #[test]
    fn made_draws_count_their_approximations_placeholders_and_stops() {
        let mut executed = Executed {
            draws_made: 4,
            draws_approximate: 4,
            draws_fetch_assumed: 2,
            draws_interpolation_assumed: 1,
            draws_rectangle_cull_assumed: 2,
            draws_placeholder: 3,
            draws_mesh_launch_assumed: 1,
            draws_mesh_indirect_assumed: 1,
            dispatches_made: 3,
            dispatches_indirect_assumed: 1,
            dispatches_depth_assumed: 2,
            stops_reached: 2,
            step_limits_hit: 3,
            indirect_flushes: 2,
            indirect_empty: 5,
            mesh_indirect_empty_assumed: 2,
            dispatches_indirect_empty_assumed: 3,
            partial_writer_reads: 4,
            unseen_past_unknown_reads: 6,
            seen_past_unknown_reads: 5,
            group_shared_skipped: 7,
            dispatches_past_bound_zero: 1,
            dispatches_approximate: 5,
            dispatches_lds_assumed: 4,
            dispatches_placeholder: 2,
            draws_loaded: 4,
            dispatches_loaded: 3,
            draws_footprint_assumed: 2,
            dispatches_footprint_assumed: 3,
            draws_store_depth_assumed: 7,
            draws_vertex_store_assumed: 8,
            slots_in_no_commit: 5,
            heap_records_partly: 3,
            regions_learned_from_stop: 2,
            barriers_from_host_state: 6,
            twins_spilled: 1,
            twins_not_watched: 2,
            twins_gpu_written: 3,
            twins_copy_failed: 4,
            twins_unseen_reads: 5,
            twins_reads_collapsed: 6,
            twins_overlapped_unreadable: 7,
            pool_kept: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            pool_trim_refused: 11,
            pool_trim_unlocked: 1,
            ..Executed::default()
        };
        executed.draws_refused.add(Unresolved::Memory);
        let hatches = HatchTally::default();
        count_hatches(&hatches, &executed);
        assert_eq!(hatches.get(Hatch::ShaderApproximate), 4 + 5);
        assert_eq!(hatches.get(Hatch::VertexFetchAssumed), 2);
        assert_eq!(hatches.get(Hatch::InterpolationAssumed), 1);
        assert_eq!(hatches.get(Hatch::RectangleCullAssumed), 2);
        assert_eq!(hatches.get(Hatch::PlaceholderTexture), 3 + 2);
        assert_eq!(hatches.get(Hatch::TextureLoadAssumed), 4 + 3);
        assert_eq!(hatches.get(Hatch::SampleFootprintAssumed), 2 + 3);
        assert_eq!(hatches.get(Hatch::PixelStoreDepthAssumed), 7);
        assert_eq!(hatches.get(Hatch::VertexStoreAssumed), 8);
        assert_eq!(hatches.get(Hatch::MeshLaunchAssumed), 1);
        assert_eq!(hatches.get(Hatch::MeshIndirectAssumed), 1 + 2);
        assert_eq!(hatches.get(Hatch::ComputeLaunchAssumed), 3);
        assert_eq!(hatches.get(Hatch::ShaderStopped), 2);
        assert_eq!(hatches.get(Hatch::GpuStepLimitHit), 3);
        assert_eq!(hatches.get(Hatch::IndirectFlush), 2);
        assert_eq!(hatches.get(Hatch::ComputeIndirectAssumed), 1 + 3);
        assert_eq!(hatches.get(Hatch::ComputePartialWriter), 4);
        assert_eq!(hatches.get(Hatch::IndirectUnseenPastUnknown), 6);
        assert_eq!(hatches.get(Hatch::IndirectSeenPastUnknown), 5);
        assert_eq!(hatches.get(Hatch::DepthPyramidAssumed), 2);
        assert_eq!(hatches.get(Hatch::GroupSharedPassSkipped), 7);
        assert_eq!(hatches.get(Hatch::ScalarLoadPastBoundZero), 1);
        assert_eq!(hatches.get(Hatch::LdsSizeAssumed), 4);
        assert_eq!(hatches.get(Hatch::SlotInNoCommitPassedOver), 5);
        assert_eq!(hatches.get(Hatch::HeapRecordPartlyGiven), 3);
        assert_eq!(hatches.get(Hatch::RegionLearnedFromStop), 2);
        assert_eq!(hatches.get(Hatch::BarrierFromHostState), 6);
        // The pool's own reasons add to the twins' where they share one.
        assert_eq!(hatches.get(Hatch::TwinSpilled), 1 + 5);
        assert_eq!(hatches.get(Hatch::TwinNotWatched), 2);
        assert_eq!(hatches.get(Hatch::TwinGpuWritten), 3 + 4);
        assert_eq!(hatches.get(Hatch::TwinCopyFailed), 4 + 10);
        assert_eq!(hatches.get(Hatch::TwinUnseenReads), 5 + 8);
        assert_eq!(hatches.get(Hatch::PoolVramUnavailable), 1);
        assert_eq!(hatches.get(Hatch::PoolChunkCrossed), 2);
        assert_eq!(hatches.get(Hatch::PoolChunkNoSection), 3);
        assert_eq!(hatches.get(Hatch::PoolTwinHot), 6);
        assert_eq!(hatches.get(Hatch::PoolProtectRefused), 7);
        assert_eq!(hatches.get(Hatch::PoolReadRefused), 9);
        assert_eq!(hatches.get(Hatch::PoolTrimRefused), 11);
        assert_eq!(hatches.get(Hatch::PoolTrimUnlocked), 1);
        assert_eq!(hatches.get(Hatch::TwinReadsCollapsed), 6);
        assert_eq!(hatches.get(Hatch::TwinOverlappedUnreadable), 7);
        assert_eq!(hatches.get(Hatch::MeshDrawFaultGuarded), 0);
        assert_eq!(
            hatches.get(Hatch::DrawDropped),
            1,
            "the refused draw only, not the empty ones"
        );
    }

    #[test]
    fn each_mesh_draw_the_fault_guard_refused_counts_its_hatch_and_a_drop() {
        let mut executed = Executed::default();
        executed.draws_refused.add(Unresolved::MeshFaultGuard);
        executed.draws_refused.add(Unresolved::MeshFaultGuard);
        executed.draws_refused.add(Unresolved::TargetFormat);
        let hatches = HatchTally::default();
        count_hatches(&hatches, &executed);
        assert_eq!(hatches.get(Hatch::MeshDrawFaultGuarded), 2);
        assert_eq!(hatches.get(Hatch::DrawDropped), 3);
    }

    #[test]
    fn each_texture_copy_not_made_counts_its_hatch_alone() {
        let mut executed = Executed {
            copies_made: 4,
            ..Executed::default()
        };
        executed.copies_refused.add(Unresolved::CopyForm);
        executed.copies_refused.add(Unresolved::Barrier);
        let hatches = HatchTally::default();
        count_hatches(&hatches, &executed);
        assert_eq!(hatches.get(Hatch::CopySkipped), 2);
        assert_eq!(hatches.get(Hatch::DrawDropped), 0);
        assert_eq!(hatches.get(Hatch::BarrierNotApplied), 0);
    }

    #[test]
    fn settled_stops_count_their_reasons_and_their_stages_at_the_step_limit() {
        use anaconda_memory::list::resolve::{StopsRead, STEP_LIMIT_SLOT};
        let hatches = HatchTally::default();
        let stops = StopsRead {
            reached: 4,
            step_limits_hit: 2,
            query_results: 3,
        };
        list::count_stops(&hatches, stops);
        assert_eq!(hatches.get(Hatch::ShaderStopped), 4);
        assert_eq!(hatches.get(Hatch::GpuStepLimitHit), 2);
        assert_eq!(hatches.get(Hatch::QueryResultUnknown), 3);
        // The host reads the step limit where the shader counts it, in
        // every stage that runs a program.
        let limit = "the step limit";
        assert_eq!(
            anaconda_shader::draw_stop_names(&[])[STEP_LIMIT_SLOT],
            limit
        );
        assert_eq!(
            anaconda_shader::mesh_stop_names(&[])[STEP_LIMIT_SLOT],
            limit
        );
    }

    #[test]
    fn with_no_replaying_gpu_the_call_is_unserved_and_counted() {
        // No run is current in a test, as in a run without
        // `ANACONDA_DRAW_REPLAY`.
        let queue = object(QUEUE_KIND) as *const Object;
        let taken = list(&[DRAW]);
        let entries = [address(taken)];
        let [a, b, c, s0, ..] = words(&entries, 1, FRAME_LISTS_FLAGS as usize);
        let calls = || super::super::tests::calls(QUEUE_KIND, EXECUTE_COMMAND_LISTS);
        let before = calls();
        assert_eq!(
            execute_command_lists(queue, a, b, c, s0, 0, 0, 0, 0),
            E_NOTIMPL
        );
        assert!(calls() > before);
        assert_eq!(taken.recording().work(), 1, "the recording is untouched");
        assert_eq!(
            VTABLES[QUEUE_KIND].0[EXECUTE_COMMAND_LISTS],
            execute_command_lists as *const ()
        );
    }

    #[test]
    fn slot_31_takes_the_page_mappings_and_still_answers_not_implemented() {
        // No run is current in a test: the call is answered as before.
        let queue = object(QUEUE_KIND) as *const Object;
        let calls = || super::super::tests::calls(QUEUE_KIND, pages::QUEUE_PAGE_MAPPINGS);
        let before = calls();
        assert_eq!(
            queue_page_mappings(queue, 0, 0, 0, 0, 0, 0, 0, 0),
            E_NOTIMPL
        );
        assert!(calls() > before, "counted as an unserved call");
        assert_eq!(
            VTABLES[QUEUE_KIND].0[pages::QUEUE_PAGE_MAPPINGS],
            queue_page_mappings as *const ()
        );
        // The frame end next to it is not taken.
        assert_eq!(
            VTABLES[QUEUE_KIND].0[trace::PRESENT_LIKE],
            super::super::kind_vtable::<QUEUE_KIND>().0[trace::PRESENT_LIKE],
            "still the plain unserved method"
        );
    }
}
