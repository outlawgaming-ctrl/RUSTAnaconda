//! A compute program's pass on WARP (compute replay plan C2): the
//! corpus's group program run for a pass of four groups through its
//! compute entry (`Lowered::compute_waves`), each wave compared with
//! `anaconda_wave::compute::launch` and the interpreter, and the memory
//! with the interpreter's after every group; a pass whose groups append
//! to one list (compute replay plan S), compared in what any order of its
//! groups gives alike; then a program whose every wave stops, counted in
//! the entry's `stops`; and writes to each of three regions, each bound
//! to its own view. The group and append passes run again with groups of one
//! thread (a partial wave): each group writes one element, and its other
//! lanes nothing. A pass whose gathers read the assumed far depth runs
//! as the interpreter runs it, whole and partial.
//! The group pass compiled by DXC leaves what FXC's and the interpreter's
//! do (docs/shader-draw-form.md §12.4 step 30); it skips without DXC.

use super::{compile, root_signature, run_writing, turn};
use crate::corpus::compute::{
    appended, head, interpreted_threads, three_region_images, three_region_wave,
    three_regions_interpreted, APPEND_ENTRIES, GROUPS, GROUP_APPENDS, GROUP_BARRIER, GROUP_GATHERS,
    GROUP_SGPR, GROUP_WRITES, THREE_REGIONS, THREE_REGION_WRITES,
};
use crate::corpus::{memory, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::blob_bytes;
use anaconda_d3d12::gpu::dxc;
use anaconda_d3d12::shader_compiler::dxc_profile;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_dxc, require_gpu};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_shader::{
    lower_compute, memory_image, DrawStop, Lowered, Region, Stop, ENTRY, PROFILE,
};
use anaconda_wave::compute::GROUP_THREADS;
use anaconda_wave::{Wave64, LANES};

/// `lowered`'s compute entry for groups of `threads` threads, compiled
/// by FXC.
fn fxc_code(lowered: &Lowered, threads: usize) -> Vec<u8> {
    let code = compile(&lowered.compute_waves(threads).unwrap(), PROFILE).unwrap();
    blob_bytes(&code).to_vec()
}

/// The states, memory and stops a pass of `lowered`'s compute entry, as
/// compiled to `code` for groups of some number of threads
/// ([`fxc_code`]), leaves on WARP over the worlds' memory, one host
/// thread a group, from a launch block whose first group is 0 and whose
/// group SGPR is [`GROUP_SGPR`]. The states it starts from are zero: the
/// entry fills each itself.
fn pass(gpu: &GpuContext, lowered: &Lowered, code: &[u8]) -> [Vec<u32>; 3] {
    let root = root_signature(gpu);
    let memory = memory();
    let regions = [Region::of(&memory), Region::NONE, Region::NONE];
    let launch = lowered
        .layout
        .compute_launch(&head(), regions, 0, GROUP_SGPR);
    let groups = GROUPS as usize;
    let before = vec![0; groups * lowered.layout.wave_dwords()];
    let image = memory_image(&memory);
    let stops = lowered.draw_stop_slots();
    // The launch block's second and third headers give no dwords: one is
    // bound at each, as a root view needs a buffer.
    let no_region = memory_image(&Default::default());
    let images = [image.as_slice(), &no_region, &no_region];
    let [states, memory, _, _, stops] =
        run_writing(gpu, &root, code, &before, images, &launch, groups, stops);
    [states, memory, stops]
}

#[test]
fn a_compute_pass_leaves_each_wave_and_the_memory_as_launch_and_the_interpreter_do() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    pass_as_interpreted(&gpu, GROUP_WRITES, GROUP_THREADS);
}

#[test]
fn a_one_thread_pass_stores_one_element_a_group_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // The interpreter's memory is checked to differ by one dword a group
    // (`a_one_thread_group_writes_one_element_and_its_other_lanes_nothing`).
    pass_as_interpreted(&gpu, GROUP_WRITES, 1);
}

#[test]
fn a_pass_of_a_partial_high_dword_stores_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // 33 threads: EXEC's low dword whole, its high dword lane 32 alone.
    pass_as_interpreted(&gpu, GROUP_WRITES, 33);
}

#[test]
fn a_gather_pass_reads_the_far_depth_as_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // A whole wave, then a partial one, as the differential test checks.
    pass_as_interpreted(&gpu, GROUP_GATHERS, GROUP_THREADS);
    pass_as_interpreted(&gpu, GROUP_GATHERS, 17);
}

/// Checks a WARP pass of `program` in groups of `threads` threads
/// against the interpreter: each wave's registers and outcome, and the
/// memory after; no wave stops.
fn pass_as_interpreted(gpu: &GpuContext, program: &[u32], threads: usize) {
    let lowered = lower_compute(program, STEP_LIMIT);
    let code = fxc_code(&lowered, threads);
    pass_of_as_interpreted(gpu, program, &lowered, threads, &code);
}

/// [`pass_as_interpreted`] of `lowered`, `program` lowered, compiled to
/// `code`; gives what the pass left.
fn pass_of_as_interpreted(
    gpu: &GpuContext,
    program: &[u32],
    lowered: &Lowered,
    threads: usize,
    code: &[u8],
) -> [Vec<u32>; 3] {
    let passed = pass(gpu, lowered, code);
    let [after, memory, stops] = &passed;
    let (expected, written) = interpreted_threads(program, threads);
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    assert_eq!(states.len(), expected.len());
    let tally = HatchTally::new();
    for (group, ((launched, ran, ended), state)) in expected.iter().zip(states).enumerate() {
        let at = format!("group {group} of the pass");
        assert!(ended.is_ok(), "{at}: {ended:?}");
        let outcome = lowered.outcome(state, &tally);
        assert_eq!(outcome, ended.clone().map_err(Stop::Program), "{at}");
        let mut shader = launched.clone();
        lowered.layout.load(state, &mut shader);
        assert_eq!(shader.sgprs, ran.sgprs, "{at}: SGPRs");
        assert_eq!(shader.vcc, ran.vcc, "{at}: VCC");
        assert_eq!(shader.exec, ran.exec, "{at}: EXEC");
        assert_eq!(shader.scc, ran.scc, "{at}: SCC");
        for reg in 0..=u8::MAX {
            for lane in 0..LANES {
                let (got, want) = (shader.vgpr(reg, lane), ran.vgpr(reg, lane));
                assert_eq!(got, want, "{at}: v{reg} lane {lane}");
            }
        }
    }
    assert_eq!(*memory, written.dwords, "the memory after the pass");
    assert!(stops.iter().all(|count| *count == 0), "{stops:?}");
    assert_eq!(tally.get(Hatch::ShaderStopped), 0);
    passed
}

#[test]
fn a_pass_compiled_by_dxc_leaves_what_fxc_and_the_interpreter_do() {
    // The lowered entry is the `[forcecase]` dispatcher over block
    // functions that DXC compiles in place of FXC when it is large
    // (docs/shader-draw-form.md §12.4 step 30).
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let dxc = require_dxc!(dxc::loaded());
    let lowered = lower_compute(GROUP_WRITES, STEP_LIMIT);
    let hlsl = lowered.compute_waves(GROUP_THREADS).unwrap();
    let target = dxc_profile(PROFILE).unwrap();
    let by_dxc = dxc.compile(&hlsl, ENTRY, target).unwrap();
    let by_fxc = fxc_code(&lowered, GROUP_THREADS);
    let dxc_left = pass_of_as_interpreted(&gpu, GROUP_WRITES, &lowered, GROUP_THREADS, &by_dxc);
    let fxc_left = pass(&gpu, &lowered, &by_fxc);
    assert_eq!(
        dxc_left, fxc_left,
        "the waves, memory and stops by DXC and by FXC"
    );
}

#[test]
fn an_append_pass_counts_every_thread_and_lists_each_once_in_any_order() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    appends_as_interpreted(&gpu, GROUP_THREADS);
}

#[test]
fn a_one_thread_append_pass_stores_one_typed_entry_a_group() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    appends_as_interpreted(&gpu, 1);
}

/// Checks a WARP pass of [`GROUP_APPENDS`] in groups of `threads`
/// threads against the interpreter, in what any order of its groups gives
/// alike.
fn appends_as_interpreted(gpu: &GpuContext, threads: usize) {
    let lowered = lower_compute(GROUP_APPENDS, STEP_LIMIT);
    let [after, memory, stops] = pass(gpu, &lowered, &fxc_code(&lowered, threads));
    let (expected, written) = interpreted_threads(GROUP_APPENDS, threads);
    let tally = HatchTally::new();
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    for (group, ((_, _, ended), state)) in expected.iter().zip(states).enumerate() {
        let outcome = lowered.outcome(state, &tally);
        assert_eq!(
            outcome,
            ended.clone().map_err(Stop::Program),
            "group {group}"
        );
    }
    assert!(stops.iter().all(|count| *count == 0), "{stops:?}");
    // The groups ran on host threads in no order: the count and the set
    // of entries are the interpreter's, each entry's place need not be.
    assert_eq!(appended(&memory), appended(&written.dwords));
    let list = (APPEND_ENTRIES / 2) as usize;
    assert_eq!(memory[list..], written.dwords[list..], "past the list");
}

#[test]
fn a_compute_pass_counts_each_stopped_wave_by_its_reason() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let lowered = lower_compute(GROUP_BARRIER, STEP_LIMIT);
    let [_, memory, stops] = pass(&gpu, &lowered, &fxc_code(&lowered, GROUP_THREADS));
    let tally = HatchTally::new();
    let reached = lowered.draw_outcome(&stops, &tally);
    let barrier = DrawStop::Program(lowered.stops()[0].clone());
    assert_eq!(reached, [(barrier, GROUPS)]);
    assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    assert_eq!(memory, crate::corpus::memory().dwords, "nothing written");
}

/// Dwords bound after the first region, which no write may reach.
const PAST_FIRST: [u32; 4] = [0x5e47_1001; 4];

#[test]
fn writes_reach_the_region_that_gives_their_address_each_through_its_own_view() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let root = root_signature(&gpu);
    let lowered = lower_compute(THREE_REGION_WRITES, STEP_LIMIT);
    let code = compile(&lowered.hlsl, PROFILE).unwrap();
    let code = blob_bytes(&code);
    let wave = three_region_wave();
    let before = lowered.layout.store(&wave);
    // The state entry reads only the block's tail: its regions' headers.
    let launch = lowered
        .layout
        .compute_launch(&Wave64::new(), THREE_REGIONS, 0, GROUP_SGPR);
    let [first, second, third] = three_region_images();
    let first = [first.as_slice(), &PAST_FIRST].concat();
    let images = [first.as_slice(), &second, &third];
    let [after, written, written1, written2, _] =
        run_writing(&gpu, &root, code, &before, images, &launch, 1, 1);
    let (ran, ended, [want, want1, want2]) = three_regions_interpreted();
    let tally = HatchTally::new();
    assert_eq!(
        lowered.outcome(&after, &tally),
        ended.map_err(Stop::Program)
    );
    let mut shader = wave.clone();
    lowered.layout.load(&after, &mut shader);
    assert_eq!(shader.sgprs, ran.sgprs, "SGPRs");
    assert_eq!(
        written,
        [want.as_slice(), &PAST_FIRST].concat(),
        "the first region"
    );
    assert_eq!(written1, want1, "the second region");
    assert_eq!(written2, want2, "the third region");
}
