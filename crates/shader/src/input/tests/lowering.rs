//! The plan lowered in place of the call (vertex fetch 6b, F5 and F6):
//! what the lowering emits and when. That the lowered fetch leaves every
//! lane as the interpreter's does runs on WARP (`tests/warp`, the fetch
//! corpus); here is what needs no GPU.

use super::*;
use crate::container::testcontainer::fetching_vertex;
use crate::container::{
    vertex_entry, vertex_lowering, InputLayout, StepLimits, VertexInputs, VERTEX_INDEX,
};
use crate::emit::NO_CALLEE;
use crate::state::{launch_buffer, BUFFER_STRIDE, BUFFER_VERTICES, LAUNCH_BUFFER};
use crate::{
    lower_lane, lower_lane_fetching, DrawError, LaneLaunch, Launch, Lowered, Slot, Stop,
    COMPUTE_REGIONS, READ_MEMORY_REGISTERS,
};
use anaconda_wave::fetch::{Format, FETCH_RANGE};
use anaconda_wave::jump::{link, LINK_DESTINATION};
use anaconda_wave::launch::LANE_NOT_LAUNCHED;
use anaconda_wave::memory::NOT_GIVEN;
use anaconda_wave::{Error, Refusal};

/// The step limit of the test lowerings.
const STEP_LIMIT: u32 = 16;
/// A program that calls, then reads an input's VGPR.
const CALL_THEN_READ_V4: [u32; 3] = [CALL, copy_to_v20(4), ENDPGM];
/// `s_swappc_b64 vcc, s[4:5]`: a link the lowering does not write.
const CALL_TO_VCC: u32 = 0xbeea_2104;
/// `s_swappc_b64 s[4:5], s[8:9]`: a call from a pair the program keeps.
const CALL_FROM_S8: u32 = 0xbe84_2108;
/// `v_mov_b32_e32 v0, 0`: a write of the vertex index.
const ZERO_V0: u32 = 0x7e00_0280;
/// `s_branch` from dword 2 back to dword 0.
const BACK_TO_0: u32 = 0xbf82_fffd;

/// The plan of [`three`] fed by [`three_layout`]: position xyz at 0 to
/// v4-v6, colour bytes at 12 to v8-v11, a coordinate xy at 16 to v12-v13.
fn three_fetch() -> anaconda_wave::fetch::Fetch {
    plan_of(&three_layout())
        .unwrap()
        .executable(&three_record())
}

/// The refusals of `lowered`'s stops, in order, with their dwords.
fn refusals(lowered: &Lowered) -> Vec<(usize, Refusal)> {
    let stops = lowered.stops().iter().map(|stop| match stop {
        Stop::Program(Error::Refused {
            offset, refusal, ..
        }) => (*offset, *refusal),
        other => panic!("{other}"),
    });
    stops.collect()
}

/// The stops of [`CALL_THEN_READ_V4`] lowered with a fetch: the fetch's,
/// with a lane active that was not launched last, then the read's.
const FETCHED_STOPS: [(usize, Refusal); 4] = [
    (0, FETCH_RANGE),
    (0, NOT_GIVEN),
    (0, LANE_NOT_LAUNCHED),
    (1, LANE_NOT_LAUNCHED),
];

/// The text of `lowered`'s fetch, the case of the call, unindented.
fn fetch_text(lowered: &Lowered) -> String {
    // The call is at dword 0: the first shape.
    let hlsl = lowered.hlsl();
    let start = hlsl.find("uint2 shape_1(").unwrap();
    let end = start + hlsl[start..].find("return uint2(go, stop);").unwrap();
    let lines = hlsl[start..end].lines().map(str::trim);
    lines.collect::<Vec<_>>().join("\n")
}

#[test]
fn the_plan_becomes_what_the_interpreter_runs() {
    let fetch = three_fetch();
    let formats: Vec<_> = fetch
        .inputs
        .iter()
        .map(|i| (i.first_vgpr, i.used, i.format, i.offset))
        .collect();
    assert_eq!(
        formats,
        [
            (4, XYZ, Format::Float32 { components: 3 }, 0),
            (8, XYZW, Format::Unorm8x4, 12),
            (12, XY, Format::Float32 { components: 2 }, 16),
        ]
    );
    assert!(!fetch.vertex_id && !fetch.instance_id);
    let instanced = InputRecord {
        vertex_id: true,
        instance_id: true,
        ..three_record()
    };
    let fetch = plan_of(&three_layout()).unwrap().executable(&instanced);
    assert!(fetch.vertex_id && fetch.instance_id);
}

#[test]
fn the_fetch_is_lowered_in_place_of_the_call_and_the_layout_holds_what_follows() {
    let fetch = three_fetch();
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    // Not a stop for every wave: dword 1 is reached, and the layout holds
    // the vertex index, every input VGPR and what follows reads.
    assert_eq!(refusals(&lowered), FETCHED_STOPS);
    let held = [0, 4, 5, 6, 8, 9, 10, 11, 12, 13, 20];
    for reg in held {
        assert!(lowered.layout.first(Slot::Vgpr(reg)).is_some(), "v{reg}");
    }
    for gap in [1, 2, 3, 7, 14] {
        assert!(lowered.layout.first(Slot::Vgpr(gap)).is_none(), "v{gap}");
    }
    assert!(lowered.hlsl().contains("// at 1:"));
    // The link is written to the call's pair, s[4:5], as a call's.
    let token = link(0, 1);
    let pair = format!(
        "store_pair(4u, uint2({:#x}u, {:#x}u));",
        token as u32,
        token >> 32
    );
    assert!(lowered.hlsl().contains(&pair), "{pair}");
    let text = fetch_text(&lowered);
    assert!(text.contains("uint vertices = launch[LAUNCH_BUFFER_VERTICES];"));
    assert_eq!(
        text.matches("[loop]").count(),
        4,
        "a check with its dword loop, then the writes with theirs"
    );
    // Nothing is staged in an array indexed at run time.
    assert!(!lowered.hlsl().contains("fetch_staged"));
}

#[test]
fn unsigned_bytes_are_written_as_they_are_without_the_table() {
    let mut fetch = three_fetch();
    fetch.inputs[1].format = Format::Uint8x4;
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    let text = fetch_text(&lowered);
    let v = |reg| lowered.layout.first(Slot::Vgpr(reg)).unwrap();
    let to: Vec<String> = [4, 5, 6, 8, 9, 10, 11, 12, 13]
        .iter()
        .map(|&r| format!("{}u", v(r)))
        .collect();
    let to = format!("static const uint FETCH_TO[9] = {{ {} }};", to.join(", "));
    assert!(lowered.hlsl().contains(&to), "{to}");
    assert!(lowered
        .hlsl()
        .contains("static const uint FETCH_KIND[9] = { 0u, 0u, 0u, 2u, 2u, 2u, 2u, 0u, 0u };"));
    assert!(text.contains("st(FETCH_TO[k] + lane, FETCH_KIND[k] == 0u ? word : byte);"));
    assert!(!lowered.hlsl().contains("UNORM8"));
}

/// Half floats alone, and beside each other kind: one read a dword, the word
/// by its shift, widened by the function of `v_cvt_f32_f16`.
#[test]
fn half_floats_are_widened_from_the_words_of_two_dwords() {
    let mut fetch = three_fetch();
    fetch.inputs[2].format = Format::Float16x4;
    fetch.inputs[2].used = XYZW;
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    let hlsl = lowered.hlsl();
    for declared in [
        "static const uint FETCH_OFFSETS[6] = { 0u, 4u, 8u, 12u, 16u, 20u };",
        "static const uint FETCH_AT[11] = { 0u, 4u, 8u, 12u, 12u, 12u, 12u, 16u, 16u, 20u, 20u };",
        "static const uint FETCH_SHIFT[11] = { 0u, 0u, 0u, 0u, 8u, 16u, 24u, 0u, 16u, 0u, 16u };",
        "static const uint FETCH_KIND[11] = { 0u, 0u, 0u, 1u, 1u, 1u, 1u, 3u, 3u, 3u, 3u };",
    ] {
        assert!(hlsl.contains(declared), "{declared}");
    }
    let float = "FETCH_KIND[k] == 0u ? word : ";
    let bytes = "FETCH_KIND[k] == 1u ? UNORM8[byte] : ";
    let half = "widened_half(word >> FETCH_SHIFT[k])";
    let written = |fetch: &_, value: String| {
        let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, fetch, false);
        let text = fetch_text(&lowered);
        let store = format!("st(FETCH_TO[k] + lane, {value});");
        assert!(text.contains(&store), "{store}\n{text}");
    };
    written(&fetch, format!("{float}{bytes}{half}"));
    fetch.inputs[0].format = Format::Uint8x4;
    let unsigned = "FETCH_KIND[k] == 2u ? byte : ";
    written(&fetch, format!("{float}{bytes}{unsigned}{half}"));
    fetch.inputs.drain(..2);
    written(&fetch, format!("{float}{half}"));
}

#[test]
fn the_fetch_reads_each_used_component_by_its_format() {
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &three_fetch(), false);
    let text = fetch_text(&lowered);
    let v = |reg| lowered.layout.first(Slot::Vgpr(reg)).unwrap();
    assert!(text.contains(&format!("uint n = ld({}u + lane);", v(VERTEX_INDEX))));
    assert!(text.contains("if (n >= vertices)\n{\nrefused = 1u;"));
    // One dword a used float component, one for a normalised input:
    // position x, y, z, the colour, then the coordinate's u, v.
    assert!(lowered
        .hlsl()
        .contains("static const uint FETCH_OFFSETS[6] = { 0u, 4u, 8u, 12u, 16u, 20u };"));
    assert!(text.contains("[loop] for (uint d = 0u; d < 6u; d++)"));
    assert!(text.contains(
        "if (fetch_dword(vertex_base, at_vertex + FETCH_OFFSETS[d]).y == 0u)\n{\nrefused = 2u;"
    ));
    // Each used component: its dword, VGPR, shift and kind (float, then
    // the colour's normalised bytes through the table, then u, v).
    let to: Vec<String> = [4, 5, 6, 8, 9, 10, 11, 12, 13]
        .iter()
        .map(|&r| format!("{}u", v(r)))
        .collect();
    for declared in [
        "static const uint FETCH_AT[9] = { 0u, 4u, 8u, 12u, 12u, 12u, 12u, 16u, 20u };".to_string(),
        format!("static const uint FETCH_TO[9] = {{ {} }};", to.join(", ")),
        "static const uint FETCH_SHIFT[9] = { 0u, 0u, 0u, 0u, 8u, 16u, 24u, 0u, 0u };".to_string(),
        "static const uint FETCH_KIND[9] = { 0u, 0u, 0u, 1u, 1u, 1u, 1u, 0u, 0u };".to_string(),
    ] {
        assert!(lowered.hlsl().contains(&declared), "{declared}");
    }
    assert!(text.contains(&format!(
        "uint at_vertex = ld({}u + lane) * stride;",
        v(VERTEX_INDEX)
    )));
    assert!(text.contains("uint word = fetch_dword(vertex_base, at_vertex + FETCH_AT[k]).x;"));
    assert!(text.contains("uint byte = (word >> FETCH_SHIFT[k]) & 255u;"));
    assert!(text.contains("st(FETCH_TO[k] + lane, FETCH_KIND[k] == 0u ? word : UNORM8[byte]);"));
    // The table is the interpreter's, bit for bit.
    let table = anaconda_wave::fetch::unorm8_table();
    let bits: Vec<String> = table.iter().map(|b| format!("{b:#x}u")).collect();
    let declared = format!("static const uint UNORM8[256] = {{ {} }};", bits.join(", "));
    assert!(lowered.hlsl().contains(&declared));
    // The buffer header's places are the launch block's.
    for (name, at) in [
        ("LAUNCH_BUFFER", LAUNCH_BUFFER),
        ("LAUNCH_BUFFER_STRIDE", LAUNCH_BUFFER + BUFFER_STRIDE),
        ("LAUNCH_BUFFER_VERTICES", LAUNCH_BUFFER + BUFFER_VERTICES),
    ] {
        assert!(lowered
            .hlsl()
            .contains(&format!("static const uint {name} = {at}u;")));
    }
    // A sum past the top of the address space is not given.
    assert!(lowered
        .hlsl()
        .contains("return mem_dword_in(address, address.y >= base.y);"));
}

#[test]
fn unused_components_and_floats_alone_read_and_declare_nothing_more() {
    let mut fetch = three_fetch();
    fetch.inputs[0].used = 0b101;
    fetch.inputs.remove(1);
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    assert!(fetch_text(&lowered).contains("d < 4u"));
    // x and z: y is not used.
    assert!(lowered
        .hlsl()
        .contains("static const uint FETCH_OFFSETS[4] = { 0u, 8u, 16u, 20u };"));
    assert!(lowered.layout.first(Slot::Vgpr(5)).is_none());
    assert!(!lowered.hlsl().contains("UNORM8"), "no normalised input");
    // Normalised bytes none of which is used: no dword is read.
    let mut fetch = three_fetch();
    fetch.inputs[1].used = 0;
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    assert!(lowered
        .hlsl()
        .contains("static const uint FETCH_OFFSETS[5] = { 0u, 4u, 8u, 16u, 20u };"));
    assert!(!lowered.hlsl().contains("UNORM8"), "no byte used");
}

#[test]
fn a_call_with_no_plan_or_not_at_dword_0_still_stops_with_no_callee() {
    let unfetched = lower_lane(&CALL_THEN_READ_V4, STEP_LIMIT);
    assert_eq!(refusals(&unfetched), [(0, NO_CALLEE)]);
    assert!(unfetched.layout.first(Slot::Vgpr(4)).is_none());
    assert!(!unfetched.hlsl().contains("fetch("));
    // A call past dword 0 is not the fetch's.
    let later = [NOP, CALL, ENDPGM];
    let lowered = lower_lane_fetching(&later, STEP_LIMIT, &three_fetch(), false);
    assert_eq!(refusals(&lowered), [(1, NO_CALLEE)]);
    assert!(!lowered.hlsl().contains("fetch("));
    // Nor is any other instruction at dword 0.
    let lowered = lower_lane_fetching(&[NOP, ENDPGM], STEP_LIMIT, &three_fetch(), false);
    assert!(lowered.stops().is_empty());
    assert!(!lowered.hlsl().contains("fetch("));
}

#[test]
fn v0_holds_the_vertex_index_with_and_without_sv_vertex_id() {
    let launch = Launch {
        vertex_index: Some(VERTEX_INDEX),
    };
    for vertex_id in [false, true] {
        let fetch = anaconda_wave::fetch::Fetch {
            vertex_id,
            ..three_fetch()
        };
        let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
        let v0 = lowered.layout.first(Slot::Vgpr(VERTEX_INDEX)).unwrap();
        let text = lowered.vertex(&launch).unwrap();
        assert!(text.contains(&format!("st({v0}u, vertex);")), "{vertex_id}");
        // The fetch reads v0 as launched: a launch that puts the index
        // elsewhere is refused.
        for elsewhere in [None, Some(3)] {
            let refused = Err(DrawError::FetchIndex(elsewhere));
            let launch = Launch {
                vertex_index: elsewhere,
            };
            assert_eq!(lowered.vertex(&launch), refused);
        }
    }
    // Without a fetch the launch may give the index anywhere.
    let unfetched = lower_lane(&CALL_THEN_READ_V4, STEP_LIMIT);
    assert!(unfetched.vertex(&Launch::default()).is_ok());
}

/// The inputs of [`three`] with [`three_elements`].
fn three_inputs() -> Result<Option<VertexInputs>, InputRefusal> {
    Ok(Some((three_record(), three_elements())))
}

#[test]
fn an_image_access_behind_the_fetch_is_in_the_vertex_entry() {
    // `s_load_dwordx8 s[8:15], s[8:9], 0x0`, then each into v20 on, which
    // nothing wrote before, at v[4:5].
    const LOAD_T: [u32; 2] = [0xf40c_0204, 0xfa00_0000];
    let layout: InputLayout = Ok(three_layout());
    for (name, access) in [
        ("image_load", [0xf000_1f08, 0x0002_1404]),
        ("image_sample_lz", [0xf09c_0f08, 0x0082_1404]),
        ("image_gather4_lz", [0xf11c_0108, 0x0082_1404]),
    ] {
        // s_mov_b32 s16..s19: wrapped, bilinear.
        let sampler = [
            0xbe90_0380,
            0xbe91_0380,
            0xbe92_03ff,
            0x0050_0000,
            0xbe93_0380,
        ];
        let program = [&[CALL][..], &LOAD_T, &sampler, &access, &[ENDPGM]].concat();
        let (lowered, fetch) = vertex_lowering(
            &program,
            &three_inputs(),
            Some(&layout),
            STEP_LIMIT,
            LaneLaunch::default(),
        );
        assert_eq!(fetch, Some(plan_of(&three_layout())), "{name}");
        assert_eq!(lowered.images().len(), 1, "{name}");
        let launch = Launch {
            vertex_index: Some(0),
        };
        let vertex = lowered.vertex(&launch).unwrap();
        assert!(vertex.contains("Texture2D<float4> image0 :"), "{name}");
    }
}

/// What this proves (§12.4 step 130): a store behind the fetch is lowered in
/// the entry once the fetch gives what it stores, and a VGPR it stores that
/// the record leaves out refuses the plan by name.
#[test]
fn a_buffer_store_behind_the_fetch_is_lowered_when_the_fetch_gives_its_data() {
    let layout: InputLayout = Ok(three_layout());
    let launch = LaneLaunch {
        wide: true,
        stores: true,
        ..LaneLaunch::default()
    };
    let lowered = |store: [u32; 2]| {
        let program = [&[CALL][..], &store, &[ENDPGM]].concat();
        let layout = Some(&layout);
        vertex_lowering(&program, &three_inputs(), layout, STEP_LIMIT, launch)
    };
    // Of v6, which the record names, and of v7, its gap.
    let (given, fetch) = lowered([STORE_V7[0], STORE_V7[1] - 0x100]);
    assert_eq!(fetch, Some(plan_of(&three_layout())));
    assert!(
        given.written().is_some_and(Result::is_ok),
        "{:?}",
        given.written()
    );
    assert!(given.hlsl().contains("memory_store("));
    let (_, fetch) = lowered(STORE_V7);
    let registers = vec!["v7".to_string()];
    assert_eq!(fetch, Some(Err(InputRefusal::FetchReads { registers })));
    // So the whole entry stores by its plan, or keeps the plan of the form
    // that stops at its store, whose scan ends there, and says why.
    let entry = |store: [u32; 2]| {
        let program = [&[CALL][..], &store, &[ENDPGM]].concat();
        let mut record = record(&three());
        put(&mut record, VGPRS_AT as usize, VGPRS.into());
        let vertex = fetching_vertex(&program, &record, &[], &isg1(&three_elements()));
        let (entry, _) = vertex_entry(&vertex, Some(&layout), StepLimits::BUILT_IN);
        entry.unwrap()
    };
    let stores = entry([STORE_V7[0], STORE_V7[1] - 0x100]);
    assert!(
        matches!(stores.written, Some(Ok(_))),
        "{:?}",
        stores.written
    );
    assert_eq!(stores.fetch, Some(plan_of(&three_layout())));
    assert!(stores.hlsl.contains("stores_to"));
    let stops = entry(STORE_V7);
    let why = "its fetch is refused: FetchReads".to_string();
    assert_eq!(stops.written, Some(Err(why)));
    assert_eq!(stops.fetch, Some(plan_of(&three_layout())));
    assert!(!stops.hlsl.contains("stores_to"));
}

#[test]
fn a_draw_entry_is_lowered_with_its_plan_once_the_scan_passes() {
    let layout: InputLayout = Ok(three_layout());
    let (lowered, fetch) = vertex_lowering(
        &CALL_THEN_READ_V4,
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, Some(plan_of(&three_layout())));
    assert_eq!(refusals(&lowered), FETCHED_STOPS);
    // The scan refuses: lowered as today, with the refusal.
    let (lowered, fetch) = vertex_lowering(
        &[CALL, READ_S4, ENDPGM],
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    let link_read = InputRefusal::LinkRead {
        at: 1,
        mnemonic: "s_mov_b32",
    };
    assert_eq!(fetch, Some(Err(link_read)));
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
    let reads_v7 = [CALL, copy_to_v20(7), ENDPGM];
    let (_, fetch) = vertex_lowering(
        &reads_v7,
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    let registers = vec!["v7".to_string()];
    assert_eq!(fetch, Some(Err(InputRefusal::FetchReads { registers })));
    // A record with no call at dword 0.
    let (lowered, fetch) = vertex_lowering(
        &[ENDPGM],
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, Some(Err(InputRefusal::NoCall)));
    assert!(lowered.stops().is_empty());
    // The plan refuses.
    let unread: InputLayout = Err("not read".to_string());
    let (lowered, fetch) = vertex_lowering(
        &CALL_THEN_READ_V4,
        &three_inputs(),
        Some(&unread),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, Some(Err(InputRefusal::Layout)));
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
    // Refused inputs: the refusal is said in `inputs` alone.
    let refused_inputs = Err(InputRefusal::Count(9));
    let (lowered, fetch) = vertex_lowering(
        &CALL_THEN_READ_V4,
        &refused_inputs,
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, None);
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
    // A call whose link the lowering refuses: the fetch is not lowered.
    let to_vcc = [CALL_TO_VCC, copy_to_v20(4), ENDPGM];
    let (lowered, fetch) = vertex_lowering(
        &to_vcc,
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, Some(Err(InputRefusal::NoCall)));
    assert_eq!(refusals(&lowered), [(0, LINK_DESTINATION)]);
    // A way back to the call would fetch again from v0 as it is then.
    let again = [CALL_FROM_S8, ZERO_V0, BACK_TO_0];
    let (lowered, fetch) = vertex_lowering(
        &again,
        &three_inputs(),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    let link_read = InputRefusal::LinkRead {
        at: 0,
        mnemonic: "s_swappc_b64",
    };
    assert_eq!(fetch, Some(Err(link_read)));
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
}

/// What this proves (§12.4 step 93): a vertex entry asked for wide is so
/// whether its fetch is taken, refused or not tried, and stops where the
/// narrow one does; and a fetch taken is the narrow one's, half floats among
/// its inputs (step 96).
#[test]
fn a_wide_vertex_entry_declares_every_region_fetching_or_not() {
    let layout: InputLayout = Ok(three_layout());
    let halves: InputLayout = Ok(changed(2, |e| e.format = R16G16B16A16_FLOAT));
    for (program, layout) in [
        (CALL_THEN_READ_V4, Some(&halves)),
        (CALL_THEN_READ_V4, Some(&layout)),
        ([CALL, READ_S4, ENDPGM], Some(&layout)),
        (CALL_THEN_READ_V4, None),
    ] {
        let made = |wide| {
            let lane = LaneLaunch {
                wide,
                ..LaneLaunch::default()
            };
            vertex_lowering(&program, &three_inputs(), layout, STEP_LIMIT, lane)
        };
        let ((narrow, tried), (wide, wide_tried)) = (made(false), made(true));
        assert_eq!(tried, wide_tried);
        assert_eq!(refusals(&narrow), refusals(&wide));
        if let Some(Ok(_)) = tried {
            let text = fetch_text(&wide);
            assert_eq!(text, fetch_text(&narrow));
            assert_eq!(text.contains("widened_half("), layout == Some(&halves));
        }
        let regions = |lowered: &Lowered| {
            let launch = Launch {
                vertex_index: Some(VERTEX_INDEX),
            };
            let text = lowered.vertex(&launch).unwrap();
            let declared = |register: &u8| text.contains(&format!("register(t{register})"));
            READ_MEMORY_REGISTERS.iter().filter(|r| declared(r)).count()
        };
        assert_eq!((regions(&narrow), regions(&wide)), (2, COMPUTE_REGIONS));
    }
}

/// [`three_layout`] with the colour on slot 1, at 4.
fn two_slots() -> Vec<InputElement> {
    changed(1, |e| {
        e.slot = 1;
        e.offset = 4;
    })
}

/// What this proves (§12.4 step 141): each buffer of a fetch has its own
/// header, offsets and loops, one index past any buffer's last vertex stops
/// the lane before a dword is read, and such an entry is given every region
/// however its lane is launched.
#[test]
fn a_fetch_from_two_buffers_reads_each_by_its_own_header() {
    let fetch = plan_of(&two_slots()).unwrap();
    let fetch = fetch.executable(&three_record());
    let lowered = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &fetch, false);
    assert_eq!(refusals(&lowered), FETCHED_STOPS);
    assert_eq!(lowered.memory_regions(), COMPUTE_REGIONS);
    let (hlsl, text) = (lowered.hlsl(), fetch_text(&lowered));
    let second = launch_buffer(1);
    for declared in [
        format!("static const uint LAUNCH_BUFFER = {LAUNCH_BUFFER}u;"),
        format!("static const uint LAUNCH_BUFFER1 = {second}u;"),
        format!(
            "static const uint LAUNCH_BUFFER1_STRIDE = {}u;",
            second + BUFFER_STRIDE
        ),
        format!(
            "static const uint LAUNCH_BUFFER1_VERTICES = {}u;",
            second + BUFFER_VERTICES
        ),
        "static const uint FETCH_OFFSETS[5] = { 0u, 4u, 8u, 16u, 20u };".to_string(),
        "static const uint FETCH_OFFSETS1[1] = { 4u };".to_string(),
        "static const uint FETCH_KIND1[4] = { 1u, 1u, 1u, 1u };".to_string(),
    ] {
        assert!(hlsl.contains(&declared), "{declared}");
    }
    let past = text.find("if (n >= vertices || n >= vertices1)").unwrap();
    let reads = text.find("fetch_dword(vertex_base1, at_vertex1").unwrap();
    assert!(past < reads);
    assert!(text.contains("uint at_vertex1 = n * stride1;"));
    assert!(text.contains("* stride1;\n[loop] for (uint k = 0u; k < 4u; k++)"));
    // A check with a loop a buffer, then each one's writes with theirs.
    assert_eq!(text.matches("[loop]").count(), 7);
}

/// What this proves (§12.4 step 141): a vertex entry whose inputs lie on two
/// slots keeps its plan and names its tables' slots, as a wide one does, and
/// one whose inputs lie on one slot names none.
#[test]
fn a_vertex_entry_that_fetches_from_two_slots_is_wide() {
    let mut record = record(&three());
    put(&mut record, VGPRS_AT as usize, VGPRS.into());
    // The second slot of root parameter 0's table, in s8.
    let rows = [[3, 8, 1, 0, 8]];
    let vertex = fetching_vertex(&CALL_THEN_READ_V4, &record, &rows, &isg1(&three_elements()));
    for (elements, regions, slots) in [
        (three_layout(), 2, &[][..]),
        (two_slots(), COMPUTE_REGIONS, &[(0, 1)]),
    ] {
        let layout: InputLayout = Ok(elements.clone());
        let (entry, _) = vertex_entry(&vertex, Some(&layout), StepLimits::BUILT_IN);
        let entry = entry.unwrap();
        assert_eq!(entry.fetch, Some(plan_of(&elements)));
        assert_eq!(entry.table_slots, slots);
        let read = |register: &&u8| entry.hlsl.contains(&format!("register(t{register})"));
        assert_eq!(READ_MEMORY_REGISTERS.iter().filter(read).count(), regions);
    }
}

#[test]
fn a_program_lowered_without_a_fetch_is_not_changed() {
    for program in [&[NOP, ENDPGM][..], &[NOP, CALL, ENDPGM]] {
        let unfetched = lower_lane(program, STEP_LIMIT);
        let fetching = lower_lane_fetching(program, STEP_LIMIT, &three_fetch(), false);
        assert_eq!(unfetched.hlsl(), fetching.hlsl());
        assert!(!unfetched.hlsl().contains("LAUNCH_BUFFER"));
        assert!(!unfetched.hlsl().contains("fetch_dword"));
    }
}

#[test]
fn a_wave_launched_whole_has_no_launch_check_in_its_fetch() {
    let whole = crate::lower_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &three_fetch());
    assert!(!fetch_text(&whole).contains("outside_launched"));
    assert_eq!(refusals(&whole), [(0, FETCH_RANGE), (0, NOT_GIVEN)]);
    let lane = lower_lane_fetching(&CALL_THEN_READ_V4, STEP_LIMIT, &three_fetch(), false);
    assert!(fetch_text(&lane).contains("refused = outside_launched() ? 3u : 0u;"));
}

#[test]
fn with_no_layout_or_no_record_no_fetch_is_tried() {
    let (lowered, fetch) = vertex_lowering(
        &CALL_THEN_READ_V4,
        &three_inputs(),
        None,
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, None);
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
    let layout: InputLayout = Ok(three_layout());
    let (lowered, fetch) = vertex_lowering(
        &CALL_THEN_READ_V4,
        &Ok(None),
        Some(&layout),
        STEP_LIMIT,
        LaneLaunch::default(),
    );
    assert_eq!(fetch, None);
    assert_eq!(refusals(&lowered), [(0, NO_CALLEE)]);
}
