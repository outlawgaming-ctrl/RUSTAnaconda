//! A compute program's pass on WARP (compute replay plan C2): the
//! corpus's group program run for a pass of four groups through its
//! compute entry (`Lowered::compute_waves`), each wave compared with
//! `anaconda_wave::compute::launch` and the interpreter, and the memory
//! with the interpreter's after every group; a pass whose groups append
//! to one list (compute replay plan S), compared in what any order of its
//! groups gives alike; then a program whose every wave stops, counted in
//! the entry's `stops`; and writes to each of three regions, and a read
//! and a write of the last of all the regions, each bound to its own view. The group and append passes run again with groups of one
//! thread (a partial wave): each group writes one element, and its other
//! lanes nothing. A pass whose gathers read the assumed far depth runs
//! as the interpreter runs it, whole and partial.
//! The group pass compiled by DXC leaves what FXC's and the interpreter's
//! do (docs/shader-draw-form.md §12.4 step 30); it skips without DXC.
//! A program of many cases of one float shape and of one lane shape, with
//! the largest shape tables FXC is given, runs as the interpreter runs it
//! by both compilers, ending or stopped by a refusal; one past those
//! tables, by DXC (§12.4 step 31).
//! The group-shared programs, whose waves share an LDS and wait at
//! barriers, run in groups of one, two and two and a partial third wave
//! as `anaconda_wave::group::Group` runs them, in both lowerings, by FXC
//! and by DXC (§12.4 step 35).
//! Dispatches of groups in x, y and z, of threads in one to three
//! dimensions, launch and run each thread as the interpreter does
//! (§12.4 step 82).
//! Passes of groups of one to eight waves of 32 lanes, by FXC and by DXC,
//! leave what the interpreter does (§12.4 step 88), and so do groups of 1,024
//! threads in waves of each size (step 133).

use super::{compile, run_writing, turn, wide_root_signature};
use crate::corpus::compute::{
    appended, counted_by_reason, grid_program, head, interpreted_grid, interpreted_groups,
    interpreted_threads, interpreted_within, many_instances, narrow_passes, region_images,
    region_wave, regions_interpreted_within, stopped_by_reason, Group, APPEND_ENTRIES, GRIDS,
    GROUPS, GROUP_APPENDS, GROUP_ATOMICS, GROUP_EXCHANGE, GROUP_FLAGS, GROUP_GATHERS,
    GROUP_HALF_WRITTEN, GROUP_PAIRS, GROUP_SGPR, GROUP_STOPS, GROUP_WAITS, GROUP_WAITS_STEP_LIMIT,
    GROUP_WORDS, GROUP_WRITES, LAST_REGION_COPY, REFUSED_OPCODE, REGIONS, THREE_REGION_WRITES,
};
use crate::corpus::{memory, STEP_LIMIT};
use anaconda_d3d12::gpu::blit::blob_bytes;
use anaconda_d3d12::gpu::dxc;
use anaconda_d3d12::shader_compiler::dxc_profile;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_dxc, require_gpu};
use anaconda_measure::{Hatch, HatchTally};
use anaconda_shader::{
    lower_compute, lower_compute_shared, lower_compute_sized, lower_compute_wide, memory_image,
    shape_table_entries, DrawStop, GroupForm, Lowered, Region, Stop, COMPUTE_REGIONS,
    COMPUTE_REGIONS_FIRST, ENTRY, FXC_SHAPE_ENTRIES, PROFILE, STATIC_SHAPE_BYTES,
};
use anaconda_wave::compute::GROUP_THREADS;
use anaconda_wave::memory::Memory;
use anaconda_wave::{Wave64, LANES};

/// `lowered`'s compute entry for groups of the form `group`, compiled by
/// FXC.
fn fxc_code(lowered: &Lowered, group: impl Into<GroupForm>) -> Vec<u8> {
    let code = compile(&lowered.compute_waves(group).unwrap(), PROFILE).unwrap();
    blob_bytes(&code).to_vec()
}

/// The states, memory and stops a pass of `lowered`'s compute entry, as
/// compiled to `code` for groups of some number of threads
/// ([`fxc_code`]), leaves on WARP over the worlds' memory, one host
/// thread a group, from a launch block whose first group is 0 and whose
/// group SGPR is [`GROUP_SGPR`]. The states it starts from are zero: the
/// entry fills each itself.
fn pass(gpu: &GpuContext, lowered: &Lowered, code: &[u8]) -> [Vec<u32>; 3] {
    group_pass(gpu, lowered, code, 1, [GROUPS, 1, 1])
}

/// As [`pass`], of a dispatch of `dispatched` groups in x, y and z of a
/// group entry whose groups are `waves` waves: the `waves` buffer holds as
/// many states a group (§12.4 step 35).
fn group_pass(
    gpu: &GpuContext,
    lowered: &Lowered,
    code: &[u8],
    waves: usize,
    dispatched: [u32; 3],
) -> [Vec<u32>; 3] {
    let given = lowered.memory_regions();
    let root = wide_root_signature(gpu, given);
    let memory = memory();
    let mut regions = [Region::NONE; COMPUTE_REGIONS];
    regions[0] = Region::of(&memory);
    let launch =
        lowered
            .layout
            .compute_launch(&head(), &regions[..given], 0, GROUP_SGPR, dispatched, &[]);
    let groups = dispatched.iter().product::<u32>() as usize;
    let before = vec![0; groups * waves * lowered.layout.wave_dwords()];
    let image = memory_image(&memory);
    // A wide entry reports a missed address after its stop slots (§12.4
    // step 56).
    let stops = lowered.draw_stop_slots() + lowered.miss_dwords();
    run_writing(
        gpu,
        (&root, lowered.memory_regions()),
        code,
        &before,
        &[&image],
        lowered.shape_image(),
        &launch,
        groups,
        stops,
        None,
    )
    .try_into()
    .unwrap()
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
    let passed = left_as_interpreted(gpu, program, lowered, threads, code, STEP_LIMIT);
    let [_, _, stops] = &passed;
    assert!(stops.iter().all(|count| *count == 0), "{stops:?}");
    passed
}

/// Checks a WARP pass of `lowered`, `program` lowered with `step_limit`,
/// compiled to `code`, in groups of `threads` threads against the
/// interpreter: each wave's registers and outcome (its steps or its
/// stop), the memory after, and the stops counted by reason. Gives what
/// the pass left.
fn left_as_interpreted(
    gpu: &GpuContext,
    program: &[u32],
    lowered: &Lowered,
    threads: usize,
    code: &[u8],
    step_limit: u32,
) -> [Vec<u32>; 3] {
    let passed = pass(gpu, lowered, code);
    let interpreted = interpreted_within(program, threads, step_limit);
    compared(lowered, &passed, interpreted);
    passed
}

/// Checks `passed`, what a WARP pass of `lowered` left, against
/// `interpreted`, each of its waves (in the order of their states) and
/// the memory after: each wave's registers and outcome (its steps or its
/// stop), the memory, and the stops counted by reason.
fn compared(lowered: &Lowered, passed: &[Vec<u32>; 3], interpreted: (Vec<Group>, Memory)) {
    let [after, memory, stops] = passed;
    let (expected, written) = interpreted;
    let states = after.chunks_exact(lowered.layout.wave_dwords());
    assert_eq!(states.len(), expected.len());
    let tally = HatchTally::new();
    for (wave, ((launched, ran, ended), state)) in expected.iter().zip(states).enumerate() {
        let at = format!("wave {wave} of the pass");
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
    let stopped = stopped_by_reason(expected.iter().map(|(_, _, ended)| ended));
    let waves_stopped: u32 = stopped.values().sum();
    assert_eq!(tally.get(Hatch::ShaderStopped), u64::from(waves_stopped));
    let counted = counted_by_reason(lowered.draw_outcome(stops, &HatchTally::new()));
    assert_eq!(counted, stopped, "the stops counted by reason");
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
    let lowered = lower_compute(GROUP_STOPS, STEP_LIMIT);
    let [_, memory, stops] = pass(&gpu, &lowered, &fxc_code(&lowered, GROUP_THREADS));
    let tally = HatchTally::new();
    let reached = lowered.draw_outcome(&stops, &tally);
    let refused = DrawStop::Program(lowered.stops()[0].clone());
    assert_eq!(reached, [(refused, GROUPS)]);
    assert_eq!(tally.get(Hatch::ShaderStopped), 1);
    assert_eq!(memory, crate::corpus::memory().dwords, "nothing written");
}

/// Dwords bound after the first region, which no write may reach.
const PAST_FIRST: [u32; 4] = [0x5e47_1001; 4];

/// `program` lowered by `lowering` and run on WARP from [`region_wave`]
/// over as many of [`REGIONS`] as its entry is given, each bound to its
/// own view, the first followed by [`PAST_FIRST`], compared with the
/// interpreter's run over all of them ([`regions_interpreted_within`]):
/// the outcome within `step_limit` steps, the registers and every bound
/// region's dwords after.
fn regions_as_interpreted(program: &[u32], lowering: fn(&[u32], u32) -> Lowered, step_limit: u32) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let lowered = lowering(program, step_limit);
    let regions = lowered.memory_regions();
    let root = wide_root_signature(&gpu, regions);
    let code = compile(&lowered.hlsl(), PROFILE).unwrap();
    let code = blob_bytes(&code);
    let wave = region_wave();
    let before = lowered.layout.store(&wave);
    // The state entry reads only the block's tail: its regions' headers.
    let launch = lowered.layout.compute_launch(
        &Wave64::new(),
        &REGIONS[..regions],
        0,
        GROUP_SGPR,
        [1; 3],
        &[],
    );
    let mut images = region_images();
    images[0].extend(PAST_FIRST);
    let bound: Vec<&[u32]> = images[..regions].iter().map(Vec::as_slice).collect();
    let mut written = run_writing(
        &gpu,
        (&root, regions),
        code,
        &before,
        &bound,
        lowered.shape_image(),
        &launch,
        1,
        1,
        None,
    );
    let (ran, ended, mut want) = regions_interpreted_within(program, step_limit);
    want[0].extend(PAST_FIRST);
    let tally = HatchTally::new();
    assert_eq!(
        lowered.outcome(&written[0], &tally),
        ended.map_err(Stop::Program)
    );
    let mut shader = wave.clone();
    lowered.layout.load(&written[0], &mut shader);
    assert_eq!(shader.sgprs, ran.sgprs, "SGPRs");
    for reg in 0..=u8::MAX {
        for lane in 0..LANES {
            let (got, want) = (shader.vgpr(reg, lane), ran.vgpr(reg, lane));
            assert_eq!(got, want, "v{reg} lane {lane}");
        }
    }
    written.pop();
    assert_eq!(written.len(), 1 + regions);
    for (n, (written, want)) in written[1..].iter().zip(&want).enumerate() {
        assert_eq!(written, want, "region {n}");
    }
}

#[test]
fn writes_reach_the_region_that_gives_their_address_each_through_its_own_view() {
    regions_as_interpreted(THREE_REGION_WRITES, lower_compute, STEP_LIMIT);
    // The wide entry's loops: still the first region that gives an
    // address wins (§12.4 step 46).
    regions_as_interpreted(THREE_REGION_WRITES, lower_compute_wide, STEP_LIMIT);
}

#[test]
fn a_wave_reads_the_last_region_and_writes_it_and_the_first_in_place() {
    regions_as_interpreted(LAST_REGION_COPY, lower_compute_wide, STEP_LIMIT);
}

/// What this proves (§12.4 step 73): typed stores enough for their
/// functions to be shared each store their own register at their own
/// offset.
#[test]
fn typed_stores_that_share_a_function_write_as_the_interpreter() {
    // buffer_store_format_x v<4 + n % 4>, v1, s[0:3], 0 offen offset:<4n>.
    shares_and_runs_as_interpreted(|n| [0xe010_1000 | (4 * n), 0x8000_0001 | ((4 + n % 4) << 8)]);
}

/// What this proves (§12.4 step 119): the same of typed loads.
#[test]
fn typed_loads_that_share_a_function_read_as_the_interpreter() {
    // buffer_load_format_x v<4 + n>, v1, s[0:3], 0 offen offset:<4n>.
    shares_and_runs_as_interpreted(|n| [0xe000_1000 | (4 * n), 0x8000_0001 | ((4 + n) << 8)]);
}

/// Checks that eight of `access`, which names a typed access in the
/// descriptor's format, one unsigned dword, share a function and run on
/// WARP as the interpreter runs them.
fn shares_and_runs_as_interpreted(access: fn(u32) -> [u32; 2]) {
    let (descriptor, _) = LAST_REGION_COPY.split_at(6);
    let accesses: Vec<u32> = (0..8).flat_map(access).collect();
    let program = [descriptor, &accesses, &[0xbf81_0000]].concat();
    let lowered = lower_compute(&program, MANY_STEP_LIMIT);
    assert!(lowered.hlsl().contains("shape_args["), "shared functions");
    let (_, ended, _) = regions_interpreted_within(&program, MANY_STEP_LIMIT);
    assert!(ended.is_ok(), "every access runs: {ended:?}");
    regions_as_interpreted(&program, lower_compute, MANY_STEP_LIMIT);
}

/// What this proves (§12.4 step 73): a wide entry past
/// `COMPUTE_SHARE_LEAST_BYTES`, whose cases share functions, still reaches
/// the last region and ends as the interpreter does.
#[test]
fn a_wide_entry_whose_cases_share_functions_runs_as_the_interpreter() {
    let (_, copy) = LAST_REGION_COPY.split_last().unwrap();
    // v_mov_b32 v4 to v8, 0: what the copy leaves there is denormal as a
    // float, which the additions refuse.
    let zeroed: [u32; 5] = std::array::from_fn(|n| 0x7e00_0280 | ((n as u32 + 4) << 17));
    let program = [copy, &zeroed, &many_instances(200, None)].concat();
    let (_, ended, _) = regions_interpreted_within(&program, MANY_STEP_LIMIT);
    assert!(ended.is_ok(), "every addition runs: {ended:?}");
    let lowered = lower_compute_wide(&program, MANY_STEP_LIMIT);
    assert!(lowered.hlsl().contains("shape_args["), "shared functions");
    regions_as_interpreted(&program, lower_compute_wide, MANY_STEP_LIMIT);
}

/// Steps enough for every [`many_instances`] program here.
const MANY_STEP_LIMIT: u32 = 10_000;

/// The most float and integer additions [`many_instances`] holds,
/// followed by `last`, whose lowering's shape tables FXC is given
/// ([`FXC_SHAPE_ENTRIES`]), found by halving: the tables grow with each
/// addition (checked in the differential tests).
fn most_fxc_takes(last: Option<u32>) -> u32 {
    let entries = |count| {
        let lowered = lower_compute_shared(&many_instances(count, last), MANY_STEP_LIMIT);
        shape_table_entries(&lowered.hlsl())
    };
    // Each addition adds two rows or more: the tables are past FXC's by
    // then.
    let (mut taken, mut past) = (1, FXC_SHAPE_ENTRIES as u32 / 2);
    assert!(entries(taken) <= FXC_SHAPE_ENTRIES);
    assert!(entries(past) > FXC_SHAPE_ENTRIES);
    while past - taken > 1 {
        let middle = (taken + past) / 2;
        if entries(middle) <= FXC_SHAPE_ENTRIES {
            taken = middle;
        } else {
            past = middle;
        }
    }
    taken
}

/// Checks [`many_instances`] of `count` additions then `last` on WARP
/// against the interpreter, compiled by FXC when `by_fxc` and by DXC, and
/// that both leave the same.
fn many_instances_as_interpreted(gpu: &GpuContext, count: u32, last: Option<u32>, by_fxc: bool) {
    let program = many_instances(count, last);
    let lowered = lower_compute_shared(&program, MANY_STEP_LIMIT);
    let fxc_takes = shape_table_entries(&lowered.hlsl()) <= FXC_SHAPE_ENTRIES;
    assert_eq!(fxc_takes, by_fxc, "the route by the shape tables");
    let check = |code: &[u8]| {
        left_as_interpreted(
            gpu,
            &program,
            &lowered,
            GROUP_THREADS,
            code,
            MANY_STEP_LIMIT,
        )
    };
    let fxc_left = by_fxc.then(|| check(&fxc_code(&lowered, GROUP_THREADS)));
    let dxc = require_dxc!(dxc::loaded());
    let hlsl = lowered.compute_waves(GROUP_THREADS).unwrap();
    let target = dxc_profile(PROFILE).unwrap();
    let dxc_left = check(&dxc.compile(&hlsl, ENTRY, target).unwrap());
    if let Some(fxc_left) = fxc_left {
        assert_eq!(
            dxc_left, fxc_left,
            "the waves, memory and stops by DXC and by FXC"
        );
    }
}

#[test]
fn many_cases_of_a_shape_at_the_largest_fxc_tables_run_as_the_interpreter_by_both() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // Every wave stops at the refusal after the additions; without it,
    // the program ends and its steps are compared.
    let most = most_fxc_takes(Some(REFUSED_OPCODE));
    many_instances_as_interpreted(&gpu, most, Some(REFUSED_OPCODE), true);
    many_instances_as_interpreted(&gpu, most, None, true);
}

/// What this proves (§12.4 step 36): an entry whose shape tables are
/// past [`STATIC_SHAPE_BYTES`] reads them from buffers, bound by the
/// helper as the recorder binds them, and its waves, memory and stops are
/// the interpreter's.
#[test]
fn many_cases_of_a_shape_past_the_static_tables_run_as_the_interpreter_from_buffers() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    // Two rows an addition or more: past the static tables.
    let count = (STATIC_SHAPE_BYTES / 16) as u32;
    let lowered = lower_compute_shared(
        &many_instances(count, Some(REFUSED_OPCODE)),
        MANY_STEP_LIMIT,
    );
    assert!(!lowered.shape_image().0.is_empty(), "the tables in buffers");
    many_instances_as_interpreted(&gpu, count, Some(REFUSED_OPCODE), false);
}

#[test]
fn many_cases_of_a_shape_past_the_fxc_tables_run_as_the_interpreter_by_dxc() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let past = most_fxc_takes(Some(REFUSED_OPCODE)) + 1;
    many_instances_as_interpreted(&gpu, past, Some(REFUSED_OPCODE), false);
}

/// The threads a group of the group passes: one wave, two, and three of
/// which the last is partial.
const GROUP_PASS_THREADS: [usize; 3] = [LANES, 2 * LANES, 2 * LANES + 9];

/// The group-shared programs of the corpus, each with its step limit, but
/// for those of 16-bit accesses, which have a test of their own.
const GROUP_PASSES: [(&[u32], u32); 6] = [
    (GROUP_EXCHANGE, STEP_LIMIT),
    (GROUP_FLAGS, STEP_LIMIT),
    (GROUP_PAIRS, STEP_LIMIT),
    (GROUP_ATOMICS, STEP_LIMIT),
    (GROUP_WAITS, STEP_LIMIT),
    (GROUP_WAITS, GROUP_WAITS_STEP_LIMIT),
];

/// Checks WARP passes of each group-shared program of `programs`, in the
/// lowering and the shared-function lowering, in groups of each of
/// [`GROUP_PASS_THREADS`], each at its step limit, against
/// `anaconda_wave::group::Group`'s runs
/// (§12.4 step 35), each entry compiled by `compile`.
fn group_passes_as_interpreted(
    gpu: &GpuContext,
    programs: &[(&[u32], u32)],
    compile: impl Fn(&str) -> Vec<u8>,
) {
    for &(program, step_limit) in programs {
        for lowered in [
            lower_compute(program, step_limit),
            lower_compute_shared(program, step_limit),
        ] {
            assert!(lowered.shares_group() && lowered.lds_assumed());
            for threads in GROUP_PASS_THREADS {
                let code = compile(&lowered.compute_waves(threads).unwrap());
                let waves = threads.div_ceil(LANES);
                let passed = group_pass(gpu, &lowered, &code, waves, [GROUPS, 1, 1]);
                let interpreted = interpreted_groups(program, threads, step_limit);
                compared(&lowered, &passed, interpreted);
            }
        }
    }
}

#[test]
fn a_group_pass_of_16_bit_accesses_leaves_what_the_group_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let programs = [GROUP_WORDS, GROUP_HALF_WRITTEN].map(|program| (program, STEP_LIMIT));
    group_passes_as_interpreted(&gpu, &programs, |hlsl| {
        blob_bytes(&compile(hlsl, PROFILE).unwrap()).to_vec()
    });
}

#[test]
fn a_group_pass_compiled_by_fxc_leaves_what_the_group_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    group_passes_as_interpreted(&gpu, &GROUP_PASSES, |hlsl| {
        blob_bytes(&compile(hlsl, PROFILE).unwrap()).to_vec()
    });
}

#[test]
fn a_group_pass_compiled_by_dxc_leaves_what_the_group_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let dxc = require_dxc!(dxc::loaded());
    let target = dxc_profile(PROFILE).unwrap();
    group_passes_as_interpreted(&gpu, &GROUP_PASSES, |hlsl| {
        dxc.compile(hlsl, ENTRY, target).unwrap()
    });
}

/// Checks WARP passes of groups in waves of 32 lanes, and of the most threads
/// ([`narrow_passes`]), against the interpreter's (§12.4 steps 88 and 133),
/// each entry compiled by `compile`.
fn narrow_passes_as_interpreted(gpu: &GpuContext, compile: impl Fn(&str) -> Vec<u8>) {
    for (program, form, groups) in narrow_passes() {
        let lowered = lower_compute_sized(program, form.wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        let code = compile(&lowered.compute_waves(form).unwrap());
        let passed = group_pass(gpu, &lowered, &code, form.waves(), groups);
        let interpreted = interpreted_grid(program, form, groups, STEP_LIMIT);
        compared(&lowered, &passed, interpreted);
    }
}

#[test]
fn a_pass_of_waves_of_32_lanes_compiled_by_fxc_leaves_what_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    narrow_passes_as_interpreted(&gpu, |hlsl| {
        blob_bytes(&compile(hlsl, PROFILE).unwrap()).to_vec()
    });
}

#[test]
fn a_pass_of_waves_of_32_lanes_compiled_by_dxc_leaves_what_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let dxc = require_dxc!(dxc::loaded());
    let target = dxc_profile(PROFILE).unwrap();
    narrow_passes_as_interpreted(&gpu, |hlsl| dxc.compile(hlsl, ENTRY, target).unwrap());
}

/// What this proves (§12.4 step 82): each thread of a dispatch of groups
/// in x, y and z is launched with the numbers the interpreter gives it,
/// and stores where the interpreter's does, by FXC, in both wave sizes.
#[test]
fn a_pass_of_groups_in_y_and_z_leaves_what_the_interpreter_does() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    for (form, groups) in GRIDS {
        let program = grid_program(form, groups);
        let lowered = lower_compute_sized(&program, form.wave, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
        let code = fxc_code(&lowered, form);
        let passed = group_pass(&gpu, &lowered, &code, form.waves(), groups);
        let interpreted = interpreted_grid(&program, form, groups, STEP_LIMIT);
        compared(&lowered, &passed, interpreted);
    }
}
