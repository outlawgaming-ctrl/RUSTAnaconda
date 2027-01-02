use super::*;
use crate::emit::typed_constants;
use crate::{
    lower, lower_lane, Launch, Stop, COMPUTE_LEARNED, COMPUTE_REGIONS, COMPUTE_REGIONS_FIRST,
};
use anaconda_rdna::{decode_wave, Wave};
use anaconda_wave::memory::ADD_TID;
use anaconda_wave::memory::{DESCRIPTOR, NOT_GIVEN, OOB_MODE, STRADDLES, SWIZZLED};
use anaconda_wave::store::{ATOMIC_RETURN, READ_ONLY, SHARED_BARRIER};
use anaconda_wave::{Error, Refusal, Wave64, VGPRS};

/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
const STEP_LIMIT: u32 = 4;
/// `buffer_store_dwordx2 v[4:5], v1, s[0:3], 0 offen`.
const STORE_X2: [u32; 2] = [0xe074_1000, 0x8000_0401];
/// `buffer_store_dwordx4 v[4:7], v1, s[0:3], 0 idxen`.
const STORE_IDX_X4: [u32; 2] = [0xe078_2000, 0x8000_0401];
/// `buffer_atomic_add v4, v1, s[0:3], 0 offen glc`.
const ADD_GLC: [u32; 2] = [0xe0c8_5000, 0x8000_0401];
/// `buffer_atomic_add v4, v1, s[0:3], 0 idxen glc` and without `glc`.
const ADD_IDX_GLC: [u32; 2] = [0xe0c8_6000, 0x8000_0401];
const ADD_IDX: [u32; 2] = [0xe0c8_2000, 0x8000_0401];
/// `buffer_atomic_smin v4, v1, s[0:3], 0 offen glc`.
const SMIN_GLC: [u32; 2] = [0xe0d4_5000, 0x8000_0401];
/// `buffer_atomic_cmpswap v[4:5], v1, s[0:3], 0 offen glc`.
const CMPSWAP_GLC: [u32; 2] = [0xe0c4_5000, 0x8000_0401];
/// `s_barrier`.
const BARRIER: u32 = 0xbf8a_0000;

/// One instruction, then `s_endpgm`.
fn program(words: &[u32]) -> Vec<u32> {
    [words, &[ENDPGM]].concat()
}

/// `lowered`'s own text: its program less the prelude.
fn own_text(lowered: &Lowered) -> &str {
    lowered.program.strip_prefix(crate::PRELUDE).unwrap()
}

/// The refusals among `lowered`'s stops, in order.
fn refusals(lowered: &Lowered) -> Vec<Refusal> {
    let refused = lowered.stops().iter().filter_map(|stop| match stop {
        Stop::Program(Error::Refused { refusal, .. }) => Some(*refusal),
        _ => None,
    });
    refused.collect()
}

#[test]
fn a_write_is_lowered_in_a_compute_program_and_stops_in_every_read_only_form() {
    for words in [STORE_X2, STORE_IDX_X4, ADD_GLC, SMIN_GLC, CMPSWAP_GLC] {
        let program = program(&words);
        let compute = lower_compute(&program, STEP_LIMIT);
        assert!(!refusals(&compute).contains(&READ_ONLY), "{words:#x?}");
        assert_eq!(compute.approximations().len(), 1, "the lane order");
        // The wave form, a draw form not lowered to store and a mesh wave
        // stop by name, as the
        // interpreter refuses a write in a wave whose memory is read-only.
        let wave = lower(&program, STEP_LIMIT);
        let lane = lower_lane(&program, STEP_LIMIT);
        for read_only in [&wave, &lane] {
            // The lane form also refuses a lane it was not launched with.
            assert_eq!(refusals(read_only)[0], READ_ONLY, "{words:#x?}");
            assert!(read_only.approximations().is_empty());
        }
        assert!(wave.mesh_waves().is_ok());
        assert!(lane.vertex(&Launch::default()).is_ok());
        assert_eq!(wave.compute_waves(GROUP_THREADS), Err(DrawError::ReadOnly));
        // A compute program has the compute entries alone.
        assert_eq!(compute.mesh_waves(), Err(DrawError::Writable));
        assert_eq!(crate::assembly(&compute), Err(DrawError::Writable));
        assert!(compute.compute_waves(GROUP_THREADS).is_ok());
    }
}

#[test]
fn a_writes_refusals_are_the_interpreters_in_its_order() {
    // Without idxen a descriptor of no raw shape is read at record 0, so
    // the refusals are the indexed ones (compute replay plan D).
    let indexed = [
        DESCRIPTOR, SWIZZLED, ADD_TID, OOB_MODE, NOT_GIVEN, STRADDLES,
    ];
    let raw = lower_compute(&program(&STORE_X2), STEP_LIMIT);
    assert_eq!(refusals(&raw), indexed);
    let store = lower_compute(&program(&STORE_IDX_X4), STEP_LIMIT);
    assert_eq!(refusals(&store), indexed);
    // Only an atomic that returns refuses an out-of-range dword.
    let dropped = lower_compute(&program(&ADD_IDX), STEP_LIMIT);
    assert_eq!(refusals(&dropped), indexed);
    let returned = lower_compute(&program(&ADD_IDX_GLC), STEP_LIMIT);
    assert_eq!(
        refusals(&returned),
        [&indexed[..], &[ATOMIC_RETURN]].concat()
    );
    let own = own_text(&returned);
    assert!(own.contains("place.y == PLACE_DROPPED ? 7u : 0u"), "{own}");
    assert!(own_text(&dropped).contains("place.y == PLACE_DROPPED ? 0u : 0u"));
}

#[test]
fn a_store_writes_each_lanes_dwords_from_its_data_registers_after_every_check() {
    let lowered = lower_compute(&program(&STORE_X2), STEP_LIMIT);
    let layout = &lowered.layout;
    let (v1, v4, v5) = (
        layout.first(Slot::Vgpr(1)),
        layout.first(Slot::Vgpr(4)),
        layout.first(Slot::Vgpr(5)),
    );
    let (v1, v4, v5) = (v1.unwrap(), v4.unwrap(), v5.unwrap());
    let own = own_text(&lowered);
    assert!(own.contains(&format!(
        "uint2 offset = add_pair(uint2(ld({v1}u + lane), 0u), 0u);"
    )));
    assert!(
        own.contains(&format!("uint data = i == 0u ? {v4}u : {v5}u;")),
        "{own}"
    );
    assert!(own.contains(
        "memory_store((base.z != 0u ? buffer_place(base, at) : indexed_place(0u, 0u, at)), ld(data + lane));"
    ));
    assert!(
        own.contains("uint why = nonzero(exec) ? (base.z != 0u ? 0u : indexed_refusal(0u)) : 0u;")
    );
    // The checks come first, in compute; the writes in the commit.
    let checks = own.find("uint refuse = ").unwrap();
    let writes = own.find("memory_store(").unwrap();
    assert!(checks < writes);
    assert!(!own.contains("write_lanes("), "a store writes no register");
    // The regions are UAVs, written in place.
    let hlsl = &lowered.hlsl();
    for line in [
        format!("RWByteAddressBuffer memory : register(u{WRITABLE_MEMORY_REGISTER});"),
        format!("RWByteAddressBuffer memory1 : register(u{WRITABLE_MEMORY1_REGISTER});"),
        format!("RWByteAddressBuffer memory2 : register(u{WRITABLE_MEMORY2_REGISTER});"),
        format!("static const uint MEMORY_REGIONS = {COMPUTE_REGIONS_FIRST}u;"),
        "return memory.Load(index * DWORD_BYTES);".to_string(),
        "return memory2.Load(index * DWORD_BYTES);".to_string(),
        "memory1.Store(place.x * DWORD_BYTES, value);".to_string(),
        "else if (place.y == PLACE_THIRD)".to_string(),
        "memory2.Store(place.x * DWORD_BYTES, value);".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}");
    }
    assert!(!hlsl.contains("StructuredBuffer<uint> memory "));
}

#[test]
fn a_wide_entry_declares_and_reaches_the_eighth_region_and_the_default_none_past_the_third() {
    let words = [&STORE_X2[..], &ADD_GLC].concat();
    let wide = lower_compute_wide(&program(&words), STEP_LIMIT);
    let hlsl = &wide.hlsl();
    for line in [
        format!("static const uint MEMORY_REGIONS = {COMPUTE_REGIONS}u;"),
        "RWByteAddressBuffer memory2 : register(u4);".to_string(),
        "else if (place.y == PLACE_THIRD)".to_string(),
        // The eighth region, the last: u9, after stops and memory2 to
        // memory6.
        "RWByteAddressBuffer memory7 : register(u9);".to_string(),
        "return memory7.Load(index * DWORD_BYTES);".to_string(),
        "static const uint PLACE_REGION3 = 6u;".to_string(),
        "static const uint PLACE_REGION7 = 10u;".to_string(),
        "else if (place.y == PLACE_REGION7)".to_string(),
        "memory7.Store(place.x * DWORD_BYTES, value);".to_string(),
        "n == 7u ? LAUNCH_REGION2 + 15u : LAUNCH_REGION;".to_string(),
        "n == 7u ? PLACE_REGION7 : PLACE_FIRST;".to_string(),
        "n == 7u ? memory7_load(n == 7u ? index : 0u) : memory_load(n == 0u ? index : 0u);"
            .to_string(),
        "[unroll] for (uint n = MEMORY_REGIONS; n > 0u; n--)".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}");
    }
    // The atomic's function reaches the eighth region last.
    assert!(wide.program.contains(
        "else if (place.y == PLACE_REGION7)\n{\nmemory7.InterlockedAdd(place.x * DWORD_BYTES, value, old);\n}\nreturn old;"
    ));
    assert_eq!(COMPUTE_REGIONS, 8);
    assert_eq!(WRITABLE_MEMORY_REGISTERS, [1, 2, 4, 5, 6, 7, 8, 9]);
    assert!(!hlsl.contains("memory8"), "no ninth region");
    assert!(
        !hlsl.contains("third_index"),
        "the default's reads are not kept"
    );
    let prelude = crate::PRELUDE_WIDE.strip_suffix(crate::PRELUDE_REST);
    assert!(wide.program.starts_with(prelude.unwrap()));
    let entry = wide.compute_waves(GROUP_THREADS).unwrap();
    assert!(entry.contains("RWByteAddressBuffer memory7 : register(u9);"));
    assert_eq!(wide.memory_regions(), COMPUTE_REGIONS);
    // The default entry of the same program: three regions, and none of
    // the wide entry's region text.
    let default = lower_compute(&program(&words), STEP_LIMIT);
    assert_eq!(default.memory_regions(), COMPUTE_REGIONS_FIRST);
    assert_eq!(lower(&program(&words), STEP_LIMIT).memory_regions(), 2);
    let entry = default.compute_waves(GROUP_THREADS).unwrap();
    for text in [&default.hlsl(), &entry] {
        for wide_only in [
            "n == 2u",
            "region_load",
            "region_header",
            "PLACE_REGION3",
            "memory3",
            "[unroll] for (uint n = MEMORY_REGIONS",
        ] {
            assert!(!text.contains(wide_only), "{wide_only}");
        }
    }
}

#[test]
fn the_wide_and_default_entries_agree_on_what_a_dispatch_shares() {
    // A store and an atomic, a gather, an LDS read with a barrier, and a
    // compare-swap: what `ComputeFacts` keeps of the default entry serves
    // the wide one's dispatches too. The last is past
    // `COMPUTE_SHARE_LEAST_BYTES`: both entries share its functions, so
    // they read the same shape tables (§12.4 step 73).
    let programs = [
        [&STORE_X2[..], &ADD_GLC].concat(),
        program(&GATHER_L),
        [&LDS_WRITE_READ2[..], &[BARRIER, ENDPGM]].concat(),
        program(&CMPSWAP_GLC),
        crate::corpus::compute::many_instances(200, None),
    ];
    let shape_tables = |lowered: &Lowered| {
        let (_, tables) = lowered.program.split_once("shape_rows[").unwrap();
        let (tables, _) = tables.split_once("\nuint2 shape_").unwrap();
        tables.to_string()
    };
    // The form is chosen by the bytes of the cases, so they are the same.
    let cases = |lowered: &Lowered| {
        let (_, cases) = lowered.program.split_once("\nuint2 shape_").unwrap();
        let (cases, _) = cases.split_once(crate::RUN_HEAD).unwrap();
        cases.to_string()
    };
    for (n, words) in programs.iter().enumerate() {
        let default = lower_compute(words, STEP_LIMIT);
        let wide = lower_compute_wide(words, STEP_LIMIT);
        let tables = shape_tables(&default);
        assert_eq!(tables, shape_tables(&wide), "{words:#x?}");
        assert_eq!(cases(&wide), cases(&default), "{words:#x?}");
        assert_eq!(tables.contains("shape_args["), n == programs.len() - 1);
        assert_eq!(wide.stops(), default.stops(), "{words:#x?}");
        assert_eq!(wide.layout.wave_dwords(), default.layout.wave_dwords());
        assert_eq!(wide.shape_image(), default.shape_image());
        assert_eq!(wide.depth_assumed(), default.depth_assumed());
        assert_eq!(wide.past_bound_zero(), default.past_bound_zero());
        assert_eq!(wide.lds_assumed(), default.lds_assumed());
        assert_eq!(wide.shares_group(), default.shares_group());
        assert_eq!(
            wide.compute_waves(GROUP_THREADS).is_ok(),
            default.compute_waves(GROUP_THREADS).is_ok()
        );
    }
}

#[test]
fn each_atomic_runs_its_own_function_once_and_returns_with_glc() {
    let mut words = Vec::new();
    for atomic in [ADD_GLC, ADD_GLC, SMIN_GLC, CMPSWAP_GLC, ADD_IDX] {
        words.extend(atomic);
    }
    let lowered = lower_compute(&program(&words), STEP_LIMIT);
    let own = own_text(&lowered);
    for (function, call) in [
        (
            "memory_add",
            "memory.InterlockedAdd(place.x * DWORD_BYTES, value, old);",
        ),
        (
            "memory_smin",
            "memory.InterlockedMin(place.x * DWORD_BYTES, int(value), signed_old);",
        ),
        (
            "memory_cmpswap",
            "memory1.InterlockedCompareExchange(place.x * DWORD_BYTES, compare, value, old);",
        ),
    ] {
        let declared = format!("uint {function}(uint2 place, uint value, uint compare)");
        assert_eq!(own.matches(&declared).count(), 1, "{function}");
        assert!(own.contains(call), "{call}");
    }
    // Each atomic reaches each of the three regions.
    assert!(own.contains(
        "else if (place.y == PLACE_THIRD)\n{\nmemory2.InterlockedAdd(place.x * DWORD_BYTES, value, old);"
    ));
    assert!(own.contains("return asuint(signed_old);"));
    let layout = &lowered.layout;
    let (v4, v5) = (
        layout.first(Slot::Vgpr(4)).unwrap(),
        layout.first(Slot::Vgpr(5)).unwrap(),
    );
    assert!(own.contains(&format!(
        "lane_result[lane] = memory_cmpswap((base.z != 0u ? buffer_place(base, at) : indexed_place(0u, 0u, at)), ld({v4}u + lane), ld({v5}u + lane));"
    )));
    // Four return to v4; the last, without glc, does not.
    assert_eq!(
        own.matches(&format!("write_lanes({v4}u, exec);")).count(),
        4
    );
    assert_eq!(lowered.approximations().len(), 5);
}

#[test]
fn a_compute_programs_barrier_pauses_the_wave_and_the_others_go_on() {
    let program = [BARRIER, ENDPGM];
    let compute = lower_compute(&program, STEP_LIMIT);
    assert!(refusals(&compute).is_empty(), "no SHARED_BARRIER");
    assert!(compute.shares_group() && !compute.lds_assumed());
    assert!(own_text(&compute).contains("go = 1u;\nstop = AT_BARRIER;\n"));
    assert!(compute
        .program
        .contains("uint pc = ld(AT);\nuint steps = ld(STEPS);\n"));
    assert!(refusals(&lower(&program, STEP_LIMIT)).is_empty());
    // A wave not of a group stops there, as the interpreter's does.
    assert_eq!(
        Wave64::writable_refusal(&decode_wave(&program, 0, Wave::Wave64).unwrap().0),
        Some(SHARED_BARRIER)
    );
}

/// `ds_write_b32 v1, v0`, then `ds_read2_b32 v[2:3], v1 offset1:1`.
const LDS_WRITE_READ2: [u32; 4] = [0xd834_0000, 0x0000_0001, 0xd8dc_0100, 0x0200_0001];
/// `ds_write2_b32 v1, v0, v0 offset0:1 offset1:1`: refused whatever the
/// wave holds.
const LDS_SAME_OFFSETS: [u32; 2] = [0xd838_0101, 0x0000_0001];

#[test]
fn an_lds_program_declares_its_groupshared_lds_once_and_counts_the_size_assumed() {
    let lowered = lower_compute(&program(&LDS_WRITE_READ2), STEP_LIMIT);
    let text = own_text(&lowered);
    assert_eq!(text.matches("groupshared uint lds[LDS_DWORDS];").count(), 1);
    let dwords = LDS_ASSUMED_BYTES / 4;
    assert!(text.contains(&format!("static const uint LDS_DWORDS = {dwords}u;")));
    assert!(lowered.lds_assumed() && lowered.shares_group());
    assert_eq!(lowered.approximations(), ["ds_write_b32"], "the lane order");
    // Its place refusals are the interpreter's, in its order: a write's
    // two, then a read's three.
    use anaconda_wave::lds::{PAST_SIZE, UNALIGNED, UNWRITTEN};
    let places = [UNALIGNED, PAST_SIZE, UNALIGNED, PAST_SIZE, UNWRITTEN];
    assert_eq!(refusals(&lowered), places);
    let shared = lower_compute_shared(&program(&LDS_WRITE_READ2), STEP_LIMIT);
    assert_eq!(refusals(&shared), places);
    // A program of neither runs as it always did.
    let plain = lower_compute(&program(&STORE_X2), STEP_LIMIT);
    assert!(!plain.shares_group() && !plain.lds_assumed());
    assert!(!plain.program.contains("groupshared"));
    // The wave form, of no group, stops at LDS by name.
    let wave = lower(&program(&LDS_WRITE_READ2), STEP_LIMIT);
    assert_eq!(
        refusals(&wave),
        [Refusal::Opcode],
        "the first stops every wave"
    );
    assert!(!wave.program.contains("groupshared"));
}

#[test]
fn an_lds_atomic_adds_its_function_once_and_counts_where_the_lane_order_shows() {
    use anaconda_wave::lds::{PAST_SIZE, UNALIGNED, UNWRITTEN};
    // (words, whether what it leaves hangs on the order of the lanes)
    let atomics: [(&str, [u32; 2], bool); 6] = [
        ("ds_add_u32", [0xd800_0000, 0x0000_0401], false),
        ("ds_add_u32", [0xd800_0000, 0x0000_0401], false),
        ("ds_add_rtn_u32", [0xd880_0000, 0x0500_0401], true),
        ("ds_max_u32", [0xd820_0004, 0x0000_0401], false),
        ("ds_wrxchg_rtn_b32", [0xd8b4_0000, 0x0600_0401], true),
        ("ds_cmpst_b32", [0xd840_0000, 0x0005_0401], true),
    ];
    let words: Vec<u32> = atomics.iter().flat_map(|(_, words, _)| *words).collect();
    let lowered = lower_compute(&program(&words), STEP_LIMIT);
    let own = own_text(&lowered);
    for name in ["add", "umax", "swap", "cmpswap"] {
        let declared = format!("uint lds_{name}(uint index, uint value, uint compare)");
        assert_eq!(own.matches(&declared).count(), 1, "{name}");
    }
    let ordered = atomics.iter().filter(|(.., ordered)| *ordered);
    let names: Vec<&str> = ordered.map(|(name, ..)| *name).collect();
    assert_eq!(lowered.approximations(), names);
    assert_eq!(
        refusals(&lowered),
        [UNALIGNED, PAST_SIZE, UNWRITTEN].repeat(atomics.len())
    );
    // FXC does not finish a program that calls one function both with its
    // result and without (found on a software adapter).
    let kept = own.matches("lane_result[lane] = lds_").count();
    assert_eq!(kept, atomics.len(), "{own}");
    // One host thread runs the group's waves in turn, so plain code does.
    assert!(!own.contains("Interlocked"));
}

#[test]
fn an_lds_access_refused_whatever_the_wave_holds_stops_every_wave() {
    let lowered = lower_compute(&program(&LDS_SAME_OFFSETS), STEP_LIMIT);
    assert_eq!(refusals(&lowered), [anaconda_wave::lds::SAME_OFFSETS]);
    assert!(!lowered.lds_assumed(), "nothing lowered on the LDS");
}

#[test]
fn a_compute_entry_without_lds_or_barrier_is_what_it_was() {
    // A store, an atomic, a gather and v0 named: their entries for a
    // partial and a whole wave, pinned as they were before groups
    // (§12.4 step 35).
    let programs = [
        program(&STORE_X2),
        program(&ADD_GLC),
        program(&GATHER_L),
        vec![0x7e18_0500, ENDPGM],
    ];
    let mut all = String::new();
    for program in &programs {
        let lowered = lower_compute(program, STEP_LIMIT);
        for threads in [17, GROUP_THREADS] {
            all += &lowered.compute_waves(threads).unwrap();
        }
    }
    assert_eq!(crate::tests::digest(&all), PINNED_ENTRIES, "{all}");
}

/// [`a_compute_entry_without_lds_or_barrier_is_what_it_was`]'s digest,
/// moved only by the prelude's 24-bit multiply (step 37) and by the group's
/// number taken from its place in the dispatch (step 82), which changes
/// those lines of the launch alone; step 61's launch test is the draw
/// entries' alone. A default entry is given three regions, as before step
/// 46; only a wide one ([`lower_compute_wide`]) is given more. Then moved
/// by the launch block's offsets after its images (step 87), by step 85's
/// half floats (the prelude's helpers and the half rounding's dword, which
/// moves each state offset after it), by the sine and the cosine in the
/// prelude and their constants (step 92), by the prelude's small opcodes of
/// step 95, by its output modifier and that one's constant (step 97) and by
/// its opcodes of steps 101, 113, 115, 117 and 121, the texts diffed to differ
/// in those lines alone.
const PINNED_ENTRIES: u64 = 2_498_126_514_990_469_039;

#[test]
fn a_group_entry_launches_each_wave_and_runs_them_from_barrier_to_barrier() {
    let barrier = lower_compute(&[0x7e18_0500, BARRIER, ENDPGM], STEP_LIMIT);
    let hlsl = barrier.compute_waves(GROUP_THREADS + 3).unwrap();
    for line in [
        "static const uint GROUP_WAVES = 2u;",
        "static const uint LAUNCH_EXEC_LOW = 7u;",
        "static const uint LAUNCH_EXEC_HIGH = 0u;",
        "st(EXEC, last ? LAUNCH_EXEC_LOW : WHOLE_EXEC);",
        "uint group = launch[LAUNCH_FIRST_GROUP] + group_x;",
        "+ lane, w * LANES + lane);",
        "if (ld(STATUS) == AT_BARRIER)",
        "count_stop();",
    ] {
        assert!(hlsl.contains(line), "{line}\n{hlsl}");
    }
    assert!(!hlsl.contains("lds_written[b] = 0u;"), "no LDS to clear");
    // A program of neither in a group of two waves runs each once.
    let plain = lower_compute(&[ENDPGM], STEP_LIMIT);
    let two = plain.compute_waves(GROUP_THREADS + 1).unwrap();
    assert!(two.contains("launch_wave(wave.x, w);"));
    assert!(!two.contains("AT_BARRIER"));
    // An LDS program's entry clears the written bits first.
    let lds = lower_compute(&program(&LDS_WRITE_READ2), STEP_LIMIT);
    let one = lds.compute_waves(1).unwrap();
    assert!(one.contains("lds_written[b] = 0u;") && one.contains("GROUP_WAVES = 1u;"));
}

#[test]
fn the_compute_entry_launches_each_group_as_compute_launch_does() {
    // v_readfirstlane_b32 s12, v0: the program names v0.
    let lowered = lower_compute(&[0x7e18_0500, ENDPGM], STEP_LIMIT);
    let hlsl = lowered.compute_waves(GROUP_THREADS).unwrap();
    let constant = |name: &str, value: usize| format!("static const uint {name} = {value}u;");
    for line in [
        constant("LAUNCH_DWORDS", SLOTS),
        constant("LAUNCH_FIRST_GROUP", LAUNCH_FIRST_GROUP),
        constant("LAUNCH_GROUP_SGPR", LAUNCH_GROUP_SGPR),
        constant("SGPRS", SGPRS),
        constant("LAUNCH_EXEC_LOW", u32::MAX as usize),
        constant("LAUNCH_EXEC_HIGH", u32::MAX as usize),
        constant("STOP_STEP_LIMIT", STEP_LIMIT_SLOT),
        constant("STOP_FIRST_REASON", FIRST_REASON_SLOT),
        format!("RWStructuredBuffer<uint> stops : register(u{COMPUTE_STOPS});"),
        format!("RWByteAddressBuffer memory : register(u{WRITABLE_MEMORY_REGISTER});"),
        constant("LAUNCH_GROUPS", launch_region(COMPUTE_REGIONS_FIRST)),
        "uint group = launch[LAUNCH_FIRST_GROUP] + wave.x;".to_string(),
        "if (group_sgpr + 1u <= SGPRS)".to_string(),
        "st(group_sgpr + 0u, group % groups_x);".to_string(),
        format!(
            "st({}u + lane, lane);",
            lowered.layout.first(Slot::Vgpr(THREAD_VGPR)).unwrap()
        ),
        "count_stop();".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}\n{hlsl}");
    }
    // A program that does not name v0 has no state for it.
    let unnamed = lower_compute(&[ENDPGM], STEP_LIMIT)
        .compute_waves(GROUP_THREADS)
        .unwrap();
    assert!(!unnamed.contains("+ lane, lane);"));
}

#[test]
fn the_compute_entry_gives_the_numbers_the_form_asks_for() {
    // v_mov_b32 v1, v2: the program names v1 and v2, not v0.
    let program = [0x7e02_0302, ENDPGM];
    let form = |threads, thread_numbers, group_numbers| GroupForm {
        wave: Wave::Wave64,
        threads,
        thread_numbers,
        group_numbers,
        vgprs: VGPRS,
    };
    let lowered = lower_compute(&program, STEP_LIMIT);
    let vgpr = |n| lowered.layout.first(Slot::Vgpr(n)).unwrap();
    let launch = |form: GroupForm| {
        let hlsl = lowered.compute_waves(form).unwrap();
        let lines = hlsl.lines().map(str::trim);
        let launched = lines.skip_while(|line| !line.starts_with("uint group = "));
        let launched = launched.take_while(|line| *line != "run();");
        let launched = launched.filter(|line| line.starts_with("st("));
        launched.map(str::to_string).collect::<Vec<_>>()
    };
    assert_eq!(
        launch(form([4, 4, 4], 3, [true; 3])),
        [
            "st(group_sgpr + 0u, group % groups_x);".to_string(),
            "st(group_sgpr + 1u, group / groups_x % groups_y);".into(),
            "st(group_sgpr + 2u, group / groups_x / groups_y);".into(),
            format!("st({}u + lane, (lane) / 4u % 4u);", vgpr(1)),
            format!("st({}u + lane, (lane) / 16u % 4u);", vgpr(2)),
        ]
    );
    // A number not asked for takes no SGPR and is not stored, nor is one
    // in a dimension of one thread.
    assert_eq!(
        launch(form([8, 8, 1], 3, [true, false, true])),
        [
            "st(group_sgpr + 0u, group % groups_x);".to_string(),
            "st(group_sgpr + 1u, group / groups_x / groups_y);".into(),
            format!("st({}u + lane, (lane) / 8u % 8u);", vgpr(1)),
        ]
    );
    assert_eq!(launch(form([8, 8, 1], 1, [false; 3])), [""; 0]);
    // A wide entry's groups follow its eighth region.
    let wide = lower_compute_wide(&program, STEP_LIMIT);
    let at = launch_region(COMPUTE_REGIONS);
    let constant = format!("static const uint LAUNCH_GROUPS = {at}u;");
    assert!(wide.compute_waves(1).unwrap().contains(&constant));
}

#[test]
fn the_compute_entry_launches_a_partial_groups_lanes_only() {
    let lowered = lower_compute(&[ENDPGM], STEP_LIMIT);
    let exec_constants = |threads: usize| {
        let hlsl = lowered.compute_waves(threads).unwrap();
        let constant = |name: &str| {
            let start = format!("static const uint {name} = ");
            let line = hlsl.lines().find_map(|l| l.trim().strip_prefix(&start));
            line.and_then(|v| v.strip_suffix("u;")).unwrap().to_string()
        };
        [constant("LAUNCH_EXEC_LOW"), constant("LAUNCH_EXEC_HIGH")]
    };
    assert_eq!(exec_constants(1), ["1", "0"]);
    assert_eq!(
        exec_constants(17),
        [((1u32 << 17) - 1).to_string(), "0".into()]
    );
    assert_eq!(exec_constants(33), [u32::MAX.to_string(), "1".to_string()]);
    for threads in [0, COMPUTE_GROUP_WAVES * GROUP_THREADS + 1] {
        assert_eq!(
            lowered.compute_waves(threads),
            Err(DrawError::GroupThreads(threads))
        );
    }
}

/// What this proves (§12.4 step 88): an entry of waves of 32 lanes holds
/// and launches 32 lanes a wave, as many waves a group as its threads
/// take, and is made for no other size.
#[test]
fn an_entry_of_waves_of_32_lanes_holds_and_launches_32_lanes_a_wave() {
    // v_mov_b32 v1, v0, then v_readlane_b32 s5, v0, 33: a lane instruction
    // and one that reads across lanes, both of which a wave not launched
    // whole tests or refuses.
    let program = [0x7e02_0300, 0xd760_0005, 0x0001_4300, ENDPGM];
    let lowered = lower_compute_sized(&program, Wave::Wave32, COMPUTE_REGIONS_FIRST, STEP_LIMIT);
    assert_eq!(lowered.stops(), []);
    assert_eq!(lowered.layout.lanes(), 32);
    assert_eq!(lowered.layout.wave_dwords(), SLOTS + 2 * 32, "v0 and v1");
    let form = |threads: usize| GroupForm {
        wave: Wave::Wave32,
        ..threads.into()
    };
    let entry = |threads| lowered.compute_waves(form(threads)).unwrap();
    for constant in ["LANES = 32u", "HELD = 32u", "LAUNCHED_HIGH = 0u"] {
        assert!(entry(1).contains(&format!("static const uint {constant};")));
    }
    assert!(!entry(1).contains("if (outside_launched())"));
    for (threads, waves, exec) in [
        (1, 1, 1),
        (32, 1, u32::MAX),
        (33, 2, 1),
        (72, 3, 0xff),
        (256, 8, u32::MAX),
        (1024, 32, u32::MAX),
    ] {
        let hlsl = entry(threads);
        let has = |name: &str, value: u32| {
            hlsl.contains(&format!("static const uint {name} = {value}u;"))
        };
        assert!(has("LAUNCH_EXEC_LOW", exec) && has("LAUNCH_EXEC_HIGH", 0));
        assert_eq!(has("GROUP_WAVES", waves), waves > 1, "{threads} threads");
        // No wave before the last has an upper half either.
        assert!(hlsl.contains("st(EXEC + 1u, LAUNCH_EXEC_HIGH);"), "{hlsl}");
    }
    assert_eq!(
        lowered.compute_waves(form(1025)),
        Err(DrawError::GroupThreads(1025))
    );
    assert_eq!(lowered.compute_waves(32), Err(DrawError::WaveSize(32)));
    let wide = lower_compute(&program, STEP_LIMIT);
    assert_eq!(wide.compute_waves(form(32)), Err(DrawError::WaveSize(64)));
}

/// `buffer_store_dword v4, off, s[0:3], s4 offset:8`: the plain form.
const STORE_PLAIN_S4: [u32; 2] = [0xe070_0008, 0x0400_0400];
/// `buffer_atomic_add v4, off, s[0:3], s4 glc`.
const ADD_PLAIN_S4_GLC: [u32; 2] = [0xe0c8_4000, 0x0400_0400];
/// `buffer_store_dword v4, v1, s[0:3], s4 idxen`.
const STORE_IDX_S4: [u32; 2] = [0xe070_2000, 0x0400_0401];
/// `buffer_store_format_xyzw v[4:7], v1, s[0:3], 0 idxen`.
const STORE_FORMAT_IDX: [u32; 2] = [0xe01c_2000, 0x8000_0401];
/// `buffer_store_format_x v4, off, s[0:3], s4`.
const STORE_FORMAT_PLAIN_S4: [u32; 2] = [0xe010_0000, 0x0400_0400];
/// `tbuffer_store_format_xy v[4:5], v1, s[0:3], 0
/// format:[BUF_FMT_8_8_UNORM] offen`.
const TSTORE_8_8_UNORM: [u32; 2] = [0xe875_1000, 0x8000_0401];

#[test]
fn an_sgpr_offset_is_added_and_its_range_agreement_checked_last() {
    use anaconda_wave::memory::SOFFSET_RANGE;
    let indexed = [
        DESCRIPTOR, SWIZZLED, ADD_TID, OOB_MODE, NOT_GIVEN, STRADDLES,
    ];
    let raw = lower_compute(&program(&STORE_PLAIN_S4), STEP_LIMIT);
    assert_eq!(refusals(&raw), [&indexed[..], &[SOFFSET_RANGE]].concat());
    let own = own_text(&raw);
    // No address VGPR: the offset is the instruction's, then s4's.
    for line in [
        "uint2 offset = add_pair(uint2(0u, 0u), 8u);",
        "offset = add_pair(offset, ld(4u));",
        "(base.z != 0u ? buffer_holds(base, at, DWORD_BYTES) == buffer_holds(base, unshifted, DWORD_BYTES) : indexed_at(0u, 0u, at).z == indexed_at(0u, 0u, unshifted).z)",
        "refuse = 7u;",
    ] {
        assert!(own.contains(line), "{line}\n{own}");
    }
    let store = lower_compute(&program(&STORE_IDX_S4), STEP_LIMIT);
    assert_eq!(refusals(&store), refusals(&raw));
    assert!(own_text(&store).contains(").z == indexed_at(0u, ld("));
    // An atomic's return is refused before the offset's agreement.
    let returned = lower_compute(&program(&ADD_PLAIN_S4_GLC), STEP_LIMIT);
    assert_eq!(
        refusals(&returned),
        [&indexed[..], &[ATOMIC_RETURN, SOFFSET_RANGE]].concat()
    );
    assert!(own_text(&returned).contains("uint2 at = offset;\nlane_result[lane] = memory_add("));
    // With no SGPR offset the text is as it was.
    let plain = lower_compute(&program(&STORE_X2), STEP_LIMIT);
    assert!(!own_text(&plain).contains("unshifted"));
}

#[test]
fn a_few_typed_accesses_share_their_functions_by_what_they_compile_to() {
    let shares = |words: &[u32], count: usize| {
        let lowered = lower_compute(&program(&words.repeat(count)), STEP_LIMIT);
        let own = own_text(&lowered);
        assert!(own.len() < crate::COMPUTE_SHARE_LEAST_BYTES, "small text");
        own.contains("shape_args[")
    };
    // A store of the descriptor's format compiles to more than twice one of
    // the instruction's (§12.4 step 119).
    for (words, least) in [
        (STORE_FORMAT_IDX, 4),
        (TSTORE_8_8_UNORM, 8),
        (LOAD_FORMAT, 8),
    ] {
        assert!(shares(&words, least), "{words:x?}");
        assert!(!shares(&words, least - 1), "{words:x?}");
    }
    // A load of the instruction's format counts as its text.
    assert!(!shares(&TLOAD_8_8_UNORM, 8) && !shares(&TLOAD_PACKED, 8));
}

#[test]
fn a_typed_store_checks_every_lane_before_it_writes_and_adds_its_helpers_once() {
    use crate::emit::typed_facts;
    use anaconda_wave::memory::{
        Typed, ELEMENT_STRADDLES, FORMAT, HALF_NAN, SELECTS_ONE, SOFFSET_RANGE, STORE_VALUE,
        UNALIGNED,
    };
    use anaconda_wave::store::{STORE_CHANNELS, STORE_SELECT};
    let lanes = [
        UNALIGNED,
        NOT_GIVEN,
        HALF_NAN,
        SELECTS_ONE,
        ELEMENT_STRADDLES,
        SOFFSET_RANGE,
        STORE_VALUE,
    ];
    let words = [STORE_FORMAT_IDX, STORE_FORMAT_IDX, STORE_FORMAT_PLAIN_S4].concat();
    let lowered = lower_compute(&program(&words), STEP_LIMIT);
    let indexed = [DESCRIPTOR, SWIZZLED, ADD_TID, OOB_MODE];
    let checks = [FORMAT, STORE_CHANNELS, STORE_SELECT];
    // The plain form's descriptor refuses as an indexed one: a descriptor
    // of no raw shape is read at record 0 (compute replay plan D).
    let indexed = [&indexed[..], &checks, &lanes].concat();
    assert_eq!(
        refusals(&lowered),
        [&indexed[..], &indexed, &indexed].concat()
    );
    let own = own_text(&lowered);
    assert_eq!(own.matches("uint typed_store(").count(), 1, "{own}");
    // Its lanes' codes follow the select refusal, 7.
    assert!(own.contains("refused = 7u + got;"), "{own}");
    assert!(!own.contains("refused = 4u + got;"));
    assert!(own.contains("count > 4u ? 6u : in_order ? 0u : 7u"));
    assert!(own.contains("(typed_base(0u).z != 0u ? 0u : indexed_refusal(0u))"));
    assert!(own.contains("packed_typed_store(0u, facts, (typed_base(0u).z == 0u), 0u, "));
    // The selects in order, x y z w from the lowest field, as whole
    // fields against whole patterns.
    assert!(own.contains("count == 3u ? 0x1ffu : 0xfffu)) == (count == 1u ? 0x4u : count == 2u ? 0x2cu : count == 3u ? 0x1acu : 0xfacu)"));
    assert!(own.contains("count > 1u ? 6u : in_order ? 0u : 7u"));
    // The checks run first, the writes after, each lane through the same
    // function; the writes are typed_write's, apart from it.
    let checking = own.find("uint got = packed_typed_store(").unwrap();
    let writing = own
        .find("if (got == 0u)\n{\ntyped_write(places, values, masks);\n}")
        .unwrap();
    assert!(checking < writing);
    assert_eq!(own.matches("void typed_write(").count(), 1);
    assert!(own.contains("add_pair(uint2(0u, 0u), 0u), ld(4u), uint4("));
    assert_eq!(lowered.approximations().len(), 3, "the lane order");
    // The MTBUF format is the instruction's, a constant.
    let mtbuf = lower_compute(&program(&TSTORE_8_8_UNORM), STEP_LIMIT);
    let facts = typed_facts(Typed::of(14).unwrap());
    assert!(own_text(&mtbuf).contains(&format!("uint facts = {facts}u;")));
    // The bytes merge into their dword where the regions are written.
    assert!(lowered
        .hlsl()
        .contains("void memory_merge(uint2 place, uint value, uint mask)"));
    // A part of a dword is an and then an or, never a compare-exchange
    // loop (FXC refuses one inside the lane loops); a whole dword is a
    // plain store.
    let merge = &lowered.hlsl()[lowered.hlsl().find("void memory_merge").unwrap()..];
    let merge = &merge[..merge.find("\n}\n").unwrap()];
    for line in [
        "if (mask == 0xffffffffu)",
        "memory_store(place, value);",
        "memory.InterlockedAnd(place.x * DWORD_BYTES, ~mask, old);",
        "memory.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);",
        "memory1.InterlockedAnd(place.x * DWORD_BYTES, ~mask, old);",
        "memory1.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);",
        "memory2.InterlockedAnd(place.x * DWORD_BYTES, ~mask, old);",
        "memory2.InterlockedOr(place.x * DWORD_BYTES, value & mask, old);",
    ] {
        assert!(merge.contains(line), "{line}");
    }
    assert!(!merge.contains("while"));
    // Every other form stops at it.
    let wave = lower(&program(&STORE_FORMAT_IDX), STEP_LIMIT);
    assert_eq!(refusals(&wave)[0], READ_ONLY);
    assert!(!own_text(&wave).contains("typed_store("));
}

/// `buffer_load_format_xyzw v[4:7], v1, s[0:3], 0 offen`, and the same by
/// `tbuffer_load_format_xy` in `BUF_FMT_8_8_UNORM`, `_xyzw` in
/// `BUF_FMT_10_10_10_2_UNORM` and `_x` in `BUF_FMT_8_SSCALED`.
const LOAD_FORMAT: [u32; 2] = [0xe00c_1000, 0x8000_0401];
const TLOAD_8_8_UNORM: [u32; 2] = [0xe871_1000, 0x8000_0401];
const TLOAD_PACKED: [u32; 2] = [0xe963_1000, 0x8000_0401];
const TLOAD_SCALED: [u32; 2] = [0xe820_1000, 0x8000_0401];
/// `tbuffer_store_format_xyzw v[4:7], v1, s[0:3], 0
/// format:[BUF_FMT_2_10_10_10_UINT] offen`.
const TSTORE_PACKED: [u32; 2] = [0xe9b7_1000, 0x8000_0401];

/// The texts of typed accesses in formats the prelude reads itself are as
/// they were (§12.4 step 119): only an access that may meet a packed or a
/// scaled format adds the helpers, and the formats to the table, once.
#[test]
fn only_a_typed_access_that_may_meet_a_packed_format_holds_its_helpers() {
    let plain = typed_constants(false);
    let loads: [(&[u32], bool); 4] = [
        (&LOAD_FORMAT, true),
        (&TLOAD_8_8_UNORM, false),
        (&TLOAD_PACKED, true),
        (&TLOAD_SCALED, true),
    ];
    let stores: [(&[u32], bool); 3] = [
        (&STORE_FORMAT_IDX, true),
        (&TSTORE_8_8_UNORM, false),
        (&TSTORE_PACKED, true),
    ];
    let all = loads.map(|(words, packed)| (words, packed, false));
    let all = all
        .into_iter()
        .chain(stores.map(|(words, packed)| (words, packed, true)));
    for (words, packed, stores) in all {
        let lowered = lower_compute(&program(&words.repeat(2)), STEP_LIMIT);
        let own = own_text(&lowered);
        let count = |text: &str| own.matches(text).count();
        let once = usize::from(packed);
        assert_eq!(count("uint packed_lane("), once, "{words:x?}");
        let of_store = usize::from(packed && stores);
        assert_eq!(count("uint packed_typed_store("), of_store, "{words:x?}");
        let called = [
            ("uint got = packed_lane(", packed && !stores),
            ("uint got = typed_lane(", !packed && !stores),
            ("uint got = packed_typed_store(", packed && stores),
            ("uint got = typed_store(", !packed && stores),
        ];
        for (call, is) in called {
            assert_eq!(count(call) > 0, is, "{words:x?}: {call}");
        }
        assert_eq!(lowered.head.contains(&plain), !packed, "{words:x?}");
        let constants = typed_constants(packed);
        assert!(lowered.head.contains(&constants), "{words:x?}");
    }
    // A program of no typed access at all holds the table too, as it was.
    let none = lower_compute(&program(&[]), STEP_LIMIT);
    assert!(none.head.contains(&plain));
}

/// `buffer_load_format_d16_xyz v[4:5], v1, s[0:3], 0 offen`.
const LOAD_D16_XYZ: [u32; 2] = [0xe208_1000, 0x8000_0401];
/// `buffer_store_format_d16_xyz v[4:5], v1, s[0:3], 0 offen`.
const STORE_D16_XYZ: [u32; 2] = [0xe218_1000, 0x8000_0401];

#[test]
fn a_d16_form_packs_its_halves_and_adds_its_helpers_once() {
    let declared = ["uint typed_narrowed(", "uint typed_widened("];
    let once = |text: &str| declared.map(|helper| text.matches(helper).count()) == [1, 1];
    let loads = lower_compute(&program(&LOAD_D16_XYZ.repeat(2)), STEP_LIMIT);
    let own = own_text(&loads);
    assert!(once(own), "{own}");
    let [x, y, z] = [0, 1, 2].map(|j| format!("typed_narrowed(typed_dwords[{j}], facts)"));
    let first = format!("lane_loaded[0u * HELD + lane] = {x} | ({y} << 16u);");
    assert_eq!(own.matches(&first).count(), 2, "{own}");
    // The third result takes v5's low half, and its high half is v5's own.
    let second = format!("lane_loaded[1u * HELD + lane] = {z} | (ld(");
    assert_eq!(own.matches(&second).count(), 2, "{own}");
    assert_eq!(own.matches("u + lane) & 0xffff0000u);").count(), 2);
    assert!(!own.contains("lane_loaded[2u * HELD + lane] = "));
    assert_eq!(loads.approximations(), ["buffer_load_format_d16_xyz"; 2]);
    // 16-bit scaled channels have no facts for it (§12.4 step 119).
    let facts = "d16_loaded(TYPED_FACTS[(word3 >> FORMAT_SHIFT) & FORMAT_BITS])";
    assert!(own.contains(&format!("uint facts = {facts};")), "{own}");

    let stores = lower_compute(&program(&STORE_D16_XYZ.repeat(2)), STEP_LIMIT);
    let own = own_text(&stores);
    assert!(once(own), "{own}");
    for shift in ["0u) & 0xffffu), facts)", "16u) & 0xffffu), facts)"] {
        assert!(own.contains(&format!("u + lane) >> {shift}")), "{own}");
    }
    // The 32-bit forms are as they were.
    let wide = lower_compute(&program(&STORE_FORMAT_IDX), STEP_LIMIT);
    assert!(!own_text(&wide).contains("typed_widened"));
}

/// `global_load_dwordx2 v[4:5], v1, s[2:3] offset:-8` and
/// `global_load_dword v4, v[1:2], off offset:16`.
const GLOBAL_X2_BACK: [u32; 2] = [0xdc34_8ff8, 0x0402_0001];
const GLOBAL_PAIR: [u32; 2] = [0xdc30_8010, 0x047d_0001];

#[test]
fn a_global_load_adds_its_signed_offset_as_one_64_bit_number() {
    let words = [GLOBAL_X2_BACK, GLOBAL_PAIR].concat();
    let program = program(&words);
    for lowered in [
        lower_compute(&program, STEP_LIMIT),
        lower(&program, STEP_LIMIT),
    ] {
        assert_eq!(refusals(&lowered), [NOT_GIVEN; 2]);
        assert!(lowered.approximations().is_empty());
        let own = own_text(&lowered);
        assert!(
            own.contains("uint2 offset = add_pair(add_pair(pair(2u), ld("),
            "{own}"
        );
        assert!(
            own.contains("+ lane)), 4294967288u) + uint2(0u, 4294967295u);"),
            "{own}"
        );
        assert!(own.contains("+ lane)), 16u) + uint2(0u, 0u);"), "{own}");
    }
}

/// `image_gather4_l v[4:7], v[0:2], s[8:15], s[16:19] dmask:0x1
/// dim:SQ_RSRC_IMG_2D` and its `_l_o` form with the offset first.
const GATHER_L: [u32; 2] = [0xf110_0108, 0x0082_0400];
const GATHER_L_O: [u32; 2] = [0xf150_0108, 0x0082_0400];

#[test]
fn a_gather_is_lowered_with_the_far_depth_in_a_compute_program_alone() {
    use anaconda_wave::image::{GATHER_NOT_GIVEN, SAMPLER_FORM};
    for words in [GATHER_L, GATHER_L_O] {
        let program = program(&words);
        let compute = lower_compute(&program, STEP_LIMIT);
        assert!(
            !compute
                .stops()
                .iter()
                .any(|stop| matches!(stop, Stop::NotLowered { .. })),
            "{words:#x?}"
        );
        assert_eq!(refusals(&compute), [SAMPLER_FORM]);
        assert!(compute.depth_assumed());
        assert!(compute.images().is_empty());
        assert!(compute.approximations().is_empty(), "no sample");
        let entry = compute.compute_waves(GROUP_THREADS).unwrap();
        assert!(!entry.contains("image0") && !entry.contains("LAUNCH_IMAGE"));
        // The S# is s[16:19]: its word 0's depth compare field, bits 14:12.
        let compare = "if (((ld(16u) >> 12u) & 7u) != 0u)";
        let text = own_text(&compute);
        assert!(text.contains(compare), "{text}");
        // The value itself is checked by the differential and WARP tests:
        // the far depth's bits are those of the unused placeholder.
        assert!(!text.contains("refused = 2u;"));
        // Every other form's waves are given no value, and stop there.
        for read_only in [
            lower(&program, STEP_LIMIT),
            lower_lane(&program, STEP_LIMIT),
        ] {
            let found = refusals(&read_only);
            // The lane form then refuses a lane it was not launched with.
            assert!(
                found.starts_with(&[SAMPLER_FORM, GATHER_NOT_GIVEN]),
                "{found:?}"
            );
            assert!(!read_only.depth_assumed());
            let text = own_text(&read_only);
            assert!(text.contains(compare) && text.contains("refused = 2u;"));
        }
    }
    assert!(!lower_compute(&program(&[]), STEP_LIMIT).depth_assumed());
}

/// `s_buffer_load_dwordx2 s[4:5], s[0:3], 0x8`.
const SCALAR_X2: [u32; 2] = [0xf424_0100, 0xfa00_0008];
/// `s_buffer_load_dword s4, s[0:3], 0x8`.
const SCALAR_ONE: [u32; 2] = [0xf420_0100, 0xfa00_0008];
/// `s_load_dword s4, s[2:3], 0x0`.
const POINTER_ONE: [u32; 2] = [0xf400_0101, 0xfa00_0000];

#[test]
fn a_scalar_load_through_a_descriptor_reads_0_wholly_past_its_bound_and_says_so() {
    for words in [SCALAR_X2, SCALAR_ONE] {
        for lowered in [
            lower(&program(&words), STEP_LIMIT),
            lower_compute(&program(&words), STEP_LIMIT),
        ] {
            let text = own_text(&lowered);
            assert!(
                text.contains("bool zeroed = buffer_past(base, at);")
                    && text.contains("loaded[i] = zeroed ? 0u : d.x;")
                    // FXC refuses a path that hangs on a value not set.
                    && text.contains("] = (uint[")
                    && text.contains("uint reason = zeroed ? 0u : !buffer_holds("),
                "{words:#x?}: {text}"
            );
            assert!(lowered.past_bound_zero(), "{words:#x?}");
        }
    }
    // The one-dword form commits the dword the loop read, so a zero is
    // what is written.
    let one = lower(&program(&SCALAR_ONE), STEP_LIMIT);
    assert!(own_text(&one).contains("uint2(loaded[0], 0u)"));
    assert!(!own_text(&one).contains("buffer_dword(base, start)"));
    // A pointer load has no bound.
    assert!(!lower(&program(&POINTER_ONE), STEP_LIMIT).past_bound_zero());
}

#[test]
fn a_draw_entry_and_a_mesh_entry_are_what_they_were_before_wide_entries() {
    // A load, read through mem_dword: the whole entries, prelude and
    // memory declarations included.
    let words = program(&[0xe030_1000, 0x8000_0801]);
    let draw = lower_lane(&words, STEP_LIMIT)
        .vertex(&Launch::default())
        .unwrap();
    let mesh = lower(&words, STEP_LIMIT).mesh_waves().unwrap();
    let all = draw + &mesh;
    assert_eq!(crate::tests::digest(&all), PINNED_DRAW_ENTRIES, "{all}");
}

#[test]
fn a_wide_entry_is_what_it_was_before_wide_mesh_waves() {
    // A store, an atomic and a load: a whole wide entry, prelude and memory
    // declarations included, pinned before step 86 so that no compiled wide
    // entry is compiled again for it. Moved only by step 87: the launch
    // block's offsets after its images and the zeroed array of the load,
    // and by steps 85, 92, 95, 97, 101, 113, 115, 117 and 121 as
    // [`PINNED_ENTRIES`], the texts diffed to differ in those lines alone;
    // and by step 123: its three constants, the table of learned commits
    // with its search and call, and the comments beside them. With those
    // taken out again the text had the digest before. Step 134 moved that
    // table's lines again, which draws share, and has the address reported
    // forgotten at each step and at any other stop; no run was between.
    let words = program(&[&STORE_X2[..], &ADD_GLC, &SCALAR_X2].concat());
    let wide = lower_compute_wide(&words, STEP_LIMIT);
    let entry = wide.compute_waves(GROUP_THREADS).unwrap();
    assert_eq!(
        crate::tests::digest(&entry),
        14_087_624_019_674_563_976,
        "{entry}"
    );
}

/// [`a_draw_entry_and_a_mesh_entry_are_what_they_were_before_wide_entries`]'s
/// digest, computed on the text before step 46: no draw or mesh entry
/// changed with the wide compute entries. Moved only by the draw entry's
/// launch test of step 61 (`RUN_UNLESS_LIMITED` in place of `run();`),
/// and as [`PINNED_ENTRIES`] by steps 87, 85, 92, 95, 97, 101, 113, 115, 117
/// and 121, the text diffed each time to differ in that alone.
const PINNED_DRAW_ENTRIES: u64 = 16_150_145_201_500_477_747;

#[test]
fn a_wide_entry_reports_the_address_it_missed_after_the_stop_slots_and_a_default_one_none() {
    // Step 56: one program alone and one whose group runs together (a
    // barrier), each in its wide and default entry.
    let alone = [&STORE_X2[..], &ADD_GLC].concat();
    let together = [&LDS_WRITE_READ2[..], &[BARRIER, ENDPGM]].concat();
    for (words, grouped) in [(program(&alone), false), (together, true)] {
        let wide = lower_compute_wide(&words, STEP_LIMIT);
        let entry = wide.compute_waves(GROUP_THREADS).unwrap();
        let flag = format!(
            "static const uint STOP_MISS_FLAG = {}u;",
            wide.draw_stop_slots()
        );
        for line in [
            flag.as_str(),
            "static uint2 missed = uint2(0u, 0u);",
            "void report_miss()",
            "InterlockedCompareExchange(stops[STOP_MISS_FLAG], 0u, 1u, was);",
            "stops[STOP_MISS_FLAG + 2u] = missed.y;",
        ] {
            assert!(entry.contains(line), "{line}");
        }
        // Declared once and called once.
        assert_eq!(entry.matches("report_miss()").count(), 2);
        let called = entry.rfind("report_miss();").unwrap();
        if grouped {
            // The group's waves share the static: reported right after the
            // run that stopped, before a later wave's run clears it.
            let ran = entry.rfind("run();").unwrap();
            assert!(ran < called, "{entry}");
        } else {
            // After the wave's stop is counted.
            assert!(entry.rfind("count_stop();").unwrap() < called, "{entry}");
        }
        reports_what_stopped_it(&entry, wide.stops());
        assert_eq!(wide.miss_dwords(), MISS_DWORDS);
        let default = lower_compute(&words, STEP_LIMIT);
        let entry = default.compute_waves(GROUP_THREADS).unwrap();
        for wide_only in ["missed", "report_miss", "STOP_MISS_FLAG"] {
            assert!(!entry.contains(wide_only), "{wide_only}");
        }
        assert_eq!(default.miss_dwords(), 0);
    }
    assert_eq!(MISS_DWORDS, 3, "a flag, then the address's two halves");
}

/// That `fxc`, what FXC reads of an entry that learns, holds neither the table
/// nor its list: of them only the function that asks, which finds nothing
/// there, and its one call.
pub(crate) fn holds_no_table(fxc: &str) {
    let code = fxc.lines().filter(|line| !line.starts_with("//"));
    let named: Vec<_> = code.filter(|line| line.contains("learned")).collect();
    assert_eq!(named.len(), 2, "{named:?}");
    assert!(named.iter().all(|line| line.contains("learned_or_missed(")));
}

/// The lines of `text` that only shader model 6 reads, and the others, a line
/// each with no space before it.
pub(crate) fn guarded(text: &str) -> (String, String) {
    let (mut guarded, mut fxc) = (String::new(), String::new());
    let mut inside = false;
    for line in text.lines() {
        match line.trim() {
            "#if __SHADER_TARGET_MAJOR >= 6" => inside = true,
            "#endif" => inside = false,
            line => {
                let to = if inside { &mut guarded } else { &mut fxc };
                to.extend([line, "\n"]);
            }
        }
    }
    assert!(!inside);
    (guarded, fxc)
}

/// Step 134: that `entry`, one that learns whose stop table is `stops`,
/// reports the address that stopped its wave: each step clears the one
/// before's, only the first in it is kept, one past a buffer's bound is not,
/// and a stop for anything but [`NOT_GIVEN`] reports none.
pub(crate) fn reports_what_stopped_it(entry: &str, stops: &[Stop]) {
    let lines: Vec<_> = entry.lines().map(str::trim).collect();
    let at = |line: &str| lines.iter().position(|&l| l == line).unwrap();
    let run = at("[fastopt] while (stop == RUNNING)");
    assert_eq!(lines[run + 1..run + 3], ["{", "missed_set = 0u;"]);
    let missed = at("missed = address;");
    assert_eq!(
        lines[missed - 2],
        "if (dword.y == 0u && missed_set == 0u)",
        "and no other line sets it"
    );
    assert_eq!(entry.matches("missed = address;").count(), 1);
    for within in [
        "mem_dword_in(byte_address(buffer.xy, at), buffer_holds(buffer, at, DWORD_BYTES));",
        "mem_dword_in(at.xy, at.z == RANGE_IN);",
        "missed_set = within ? missed_set : before;",
    ] {
        assert_eq!(entry.matches(within).count(), 1, "{within}");
    }
    let report = &lines[at("void report_miss()")..];
    let report = &report[..report.iter().position(|&l| l == "}").unwrap()];
    let cases = report.iter().filter_map(|line| line.strip_prefix("case "));
    let statuses: Vec<usize> = cases
        .map(|status| status.trim_end_matches("u:").parse().unwrap())
        .collect();
    let slots: Vec<_> = statuses.iter().map(|n| FIRST_REASON_SLOT + n - 1).collect();
    assert_eq!(slots, crate::not_given_stop_slots(stops));
}

#[test]
fn a_wide_entrys_learned_commits_and_their_call_stand_where_fxc_does_not_read_them() {
    // Step 123: FXC refuses an array of buffers indexed by a lane's value,
    // so the declaration, the search and its one call are for shader model
    // 6 alone; what stays names neither.
    let words = program(&[&STORE_X2[..], &ADD_GLC].concat());
    let entry = |lowered: Lowered| lowered.compute_waves(GROUP_THREADS).unwrap();
    let text = entry(lower_compute_wide(&words, STEP_LIMIT));
    assert!(text.contains(&format!(
        "static const uint LAUNCH_LEARNED = {}u;",
        launch_region(COMPUTE_REGIONS) + 2
    )));
    assert!(text.contains(&format!(
        "static const uint LEARNED_MOST = {COMPUTE_LEARNED}u;"
    )));
    let (guarded, fxc) = guarded(&text);
    for line in [
        "ByteAddressBuffer learned[LEARNED_MOST] : register(t0, space1);",
        "uint2 learned_dword(uint2 address)",
        "[loop] for (uint by = LEARNED_MOST / 2u; by > 0u; by >>= 1u)",
        // A header past the count is read from the list's start.
        "return launch[LAUNCH_LEARNED + at];",
        "uint header = at < count ? 1u + at * REGION_DWORDS : 0u;",
        "uint found = count != 0u ? 1u + last * REGION_DWORDS : 0u;",
        "learned[NonUniformResourceIndex(last)].Load(index * DWORD_BYTES);",
        "dword = learned_dword(address);",
    ] {
        assert!(guarded.contains(line), "{line}");
    }
    holds_no_table(&fxc);
    let default = entry(lower_compute(&words, STEP_LIMIT));
    assert!(!default.contains("learned") && !default.contains("#if"));
    assert!(!default.contains("LEARNED"));
}

#[test]
fn the_not_given_stop_slots_are_those_of_a_load_not_given_in_either_entry() {
    let words = program(&STORE_X2);
    let default = lower_compute(&words, STEP_LIMIT);
    let expected: Vec<usize> = (FIRST_REASON_SLOT..)
        .zip(refusals(&default))
        .filter(|(_, refusal)| *refusal == NOT_GIVEN)
        .map(|(slot, _)| slot)
        .collect();
    assert_eq!(expected.len(), 1, "{:?}", refusals(&default));
    let slots = crate::not_given_stop_slots(default.stops());
    assert_eq!(slots, expected);
    assert!(slots.iter().all(|&slot| slot < default.draw_stop_slots()));
    let wide = lower_compute_wide(&words, STEP_LIMIT);
    assert_eq!(crate::not_given_stop_slots(wide.stops()), slots);
    // A program that loads nothing has none.
    let nothing = lower_compute(&program(&[]), STEP_LIMIT);
    assert!(crate::not_given_stop_slots(nothing.stops()).is_empty());
}

#[test]
fn no_compute_entry_skips_a_wave_for_another_waves_step_limit() {
    // Step 61: each wave stops at its own limit; the launch test is the
    // draw entries' alone, since a group pass's later groups would be left
    // unrun where the group interpreter runs them.
    let alone = program(&STORE_X2);
    let together = [&LDS_WRITE_READ2[..], &[BARRIER, ENDPGM]].concat();
    for words in [alone, together] {
        for lowered in [
            lower_compute(&words, STEP_LIMIT),
            lower_compute_wide(&words, STEP_LIMIT),
        ] {
            let entry = lowered.compute_waves(GROUP_THREADS).unwrap();
            assert!(!entry.contains("run_unless_limited"), "{entry}");
        }
    }
    let mesh = lower(&program(&STORE_X2), STEP_LIMIT).mesh_waves().unwrap();
    assert!(!mesh.contains("run_unless_limited"));
}
