use super::*;
use crate::{lower, lower_lane, Launch, Stop};
use anaconda_wave::memory::ADD_TID;
use anaconda_wave::memory::{DESCRIPTOR, NOT_GIVEN, OOB_MODE, STRADDLES, SWIZZLED};
use anaconda_wave::store::{ATOMIC_RETURN, READ_ONLY, SHARED_BARRIER};
use anaconda_wave::{Error, Refusal};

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
fn a_write_is_lowered_in_a_compute_program_and_stops_in_every_other_form() {
    for words in [STORE_X2, STORE_IDX_X4, ADD_GLC, SMIN_GLC, CMPSWAP_GLC] {
        let program = program(&words);
        let compute = lower_compute(&program, STEP_LIMIT);
        assert!(!refusals(&compute).contains(&READ_ONLY), "{words:#x?}");
        assert_eq!(compute.approximations().len(), 1, "the lane order");
        // The wave and draw forms and a mesh wave stop by name, as the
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
        assert_eq!(wave.compute_waves(), Err(DrawError::ReadOnly));
        // A compute program has the compute entries alone.
        assert_eq!(compute.mesh_waves(), Err(DrawError::Writable));
        assert_eq!(crate::assembly(&compute), Err(DrawError::Writable));
        assert!(compute.compute_waves().is_ok());
    }
}

#[test]
fn a_writes_refusals_are_the_interpreters_in_its_order() {
    let raw = lower_compute(&program(&STORE_X2), STEP_LIMIT);
    assert_eq!(refusals(&raw), [DESCRIPTOR, NOT_GIVEN]);
    let indexed = [
        DESCRIPTOR, SWIZZLED, ADD_TID, OOB_MODE, NOT_GIVEN, STRADDLES,
    ];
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
    assert!(own.contains("memory_store(buffer_place(base, at), ld(data + lane));"));
    // The checks come first, in compute; the writes in the commit.
    let checks = own.find("uint refuse = ").unwrap();
    let writes = own.find("memory_store(").unwrap();
    assert!(checks < writes);
    assert!(!own.contains("write_lanes("), "a store writes no register");
    // The regions are UAVs, written in place.
    let hlsl = &lowered.hlsl;
    for line in [
        format!("RWByteAddressBuffer memory : register(u{WRITABLE_MEMORY_REGISTER});"),
        format!("RWByteAddressBuffer memory1 : register(u{WRITABLE_MEMORY1_REGISTER});"),
        "return memory.Load(index * DWORD_BYTES);".to_string(),
        "memory1.Store(place.x * DWORD_BYTES, value);".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}");
    }
    assert!(!hlsl.contains("StructuredBuffer<uint> memory "));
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
    assert!(own.contains("return asuint(signed_old);"));
    let layout = &lowered.layout;
    let (v4, v5) = (
        layout.first(Slot::Vgpr(4)).unwrap(),
        layout.first(Slot::Vgpr(5)).unwrap(),
    );
    assert!(own.contains(&format!(
        "lane_result[lane] = memory_cmpswap(buffer_place(base, at), ld({v4}u + lane), ld({v5}u + lane));"
    )));
    // Four return to v4; the last, without glc, does not.
    assert_eq!(
        own.matches(&format!("write_lanes({v4}u, exec);")).count(),
        4
    );
    assert_eq!(lowered.approximations().len(), 5);
}

#[test]
fn a_compute_program_stops_at_a_barrier_and_the_others_go_on() {
    let program = [BARRIER, ENDPGM];
    assert_eq!(
        refusals(&lower_compute(&program, STEP_LIMIT)),
        [SHARED_BARRIER]
    );
    assert!(refusals(&lower(&program, STEP_LIMIT)).is_empty());
}

#[test]
fn the_compute_entry_launches_each_group_as_compute_launch_does() {
    // v_readfirstlane_b32 s12, v0: the program names v0.
    let lowered = lower_compute(&[0x7e18_0500, ENDPGM], STEP_LIMIT);
    let hlsl = lowered.compute_waves().unwrap();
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
        "if (group_sgpr < SGPRS)".to_string(),
        "st(group_sgpr, launch[LAUNCH_FIRST_GROUP] + wave.x);".to_string(),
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
        .compute_waves()
        .unwrap();
    assert!(!unnamed.contains("+ lane, lane);"));
}
