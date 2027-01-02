use super::*;
use crate::draw::{declared_parameters, Linkage, PixelLaunch};
use crate::{lower, lower_lane};
use anaconda_rdna::EXP_MRT_LAST;

/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// `s_branch 5`: in a program of one dword, a branch outside it.
const BRANCH_5: u32 = 0xbf82_0005;
const STEP_LIMIT: u32 = 4;
/// A parameter the tests export.
const PARAM3: u8 = EXP_PARAM_FIRST + 3;

/// A whole-wave lowering of `program` whose state also holds `slots`, as
/// a program naming them would.
fn naming(program: &[u32], slots: &[Slot]) -> Lowered {
    let mut lowered = lower(program, STEP_LIMIT);
    for slot in slots {
        lowered.layout.slot(*slot);
    }
    lowered
}

/// A lowering that exports `prim`, `pos0`, `param3` and `pos1`.
fn exporting() -> Lowered {
    let targets = [EXP_PRIM, EXP_POS_FIRST, PARAM3, EXP_POS_FIRST + 1];
    naming(&[BRANCH_5], &targets.map(Slot::Export))
}

fn constant(name: &str, value: impl std::fmt::Display) -> String {
    format!("static const uint {name} = {value}u;")
}

#[test]
fn a_mesh_shaders_entries_run_whole_waves() {
    let lane = lower_lane(&[ENDPGM], STEP_LIMIT);
    assert_eq!(lane.mesh_waves(), Err(DrawError::NotWholeWave(1)));
    assert_eq!(assembly(&lane), Err(DrawError::NotWholeWave(1)));
    let error = DrawError::NotWholeWave(1).to_string();
    assert_eq!(error, "a mesh group runs waves of 64 lanes, not 1");
}

#[test]
fn the_wave_entry_launches_each_wave_as_mesh_launch_does() {
    // v_readfirstlane_b32 s12, v5: the program names v5.
    let lowered = lower(&[0x7e18_0505, ENDPGM], STEP_LIMIT);
    let hlsl = lowered.mesh_waves().unwrap();
    for line in [
        constant("LAUNCH_DWORDS", SLOTS),
        constant("LAUNCH_FIRST_GROUP", LAUNCH_FIRST_GROUP),
        constant("GROUP_WAVES", GROUP_WAVES),
        constant("GROUP_THREADS", GROUP_THREADS),
        constant("WAVE_SGPR", WAVE_SGPR),
        constant("WAVE_SHIFT", WAVE_SHIFT),
        constant("WAVE_FIELD", 0xf << WAVE_SHIFT),
        constant("LAUNCH_EXEC_LOW", u32::MAX),
        constant("LAUNCH_EXEC_HIGH", u32::MAX),
        constant("WAVE_DWORDS", lowered.layout.wave_dwords()),
        "RWStructuredBuffer<uint> waves : register(u0);".to_string(),
        "[numthreads(1, 1, 1)]".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}");
    }
    assert!(hlsl.contains("void run()"), "the same run");
    let thread = lowered.layout.first(Slot::Vgpr(THREAD_VGPR)).unwrap();
    // In this order: the state, then the launch facts, then the run.
    let steps = [
        "wave_base = wave.x * WAVE_DWORDS;".to_string(),
        "st(i, launch[i]);".to_string(),
        "for (uint j = LAUNCH_DWORDS; j < WAVE_DWORDS; j++)".to_string(),
        "st(j, 0u);".to_string(),
        "uint group = launch[LAUNCH_FIRST_GROUP] + wave.x / GROUP_WAVES;".to_string(),
        "uint in_group = wave.x % GROUP_WAVES;".to_string(),
        "st(EXEC, LAUNCH_EXEC_LOW);".to_string(),
        "st(EXEC + 1u, LAUNCH_EXEC_HIGH);".to_string(),
        "st(WAVE_SGPR, (ld(WAVE_SGPR) & ~WAVE_FIELD) | in_group << WAVE_SHIFT);".to_string(),
        "uint thread = group * GROUP_THREADS + in_group * LANES;".to_string(),
        format!("st({thread}u + lane, thread + lane);"),
        "run();".to_string(),
    ];
    let (_, main) = hlsl.split_once("void main(").unwrap();
    let mut from = 0;
    for step in &steps {
        let at = main[from..]
            .find(step.as_str())
            .unwrap_or_else(|| panic!("{step}"));
        from += at + step.len();
    }
    // A program that never names v5 has no state for it to fill.
    let unnamed = lower(&[ENDPGM], STEP_LIMIT).mesh_waves().unwrap();
    assert!(!unnamed.contains("uint thread"), "{unnamed}");
    assert!(unnamed.contains("run();"));
}

#[test]
fn a_mesh_lowerings_waves_read_eight_regions_and_agree_with_lower_on_the_rest() {
    // buffer_load_dword v8, v1, s[0:3], 0 offen; buffer_store_dwordx2
    // v[4:5], v1, s[0:3], 0 offen, which stops by name in both.
    let program = [0xe030_1000, 0x8000_0801, 0xe074_1000, 0x8000_0401, ENDPGM];
    let (two, eight) = (
        lower(&program, STEP_LIMIT),
        lower_mesh(&program, STEP_LIMIT),
    );
    assert_eq!((two.memory_regions(), eight.memory_regions()), (2, 8));
    assert_eq!(eight.stops(), two.stops());
    assert!(!two.stops().is_empty(), "the load's and the store's");
    assert_eq!(eight.layout, two.layout);
    assert_eq!(eight.cost, two.cost);
    assert_eq!(assembly(&eight), assembly(&two));
    assert_eq!(eight.miss_dwords(), 0, "only a compute entry reports one");
    let waves = eight.mesh_waves().unwrap();
    for (n, register) in [0, 3, 71, 72, 73, 74, 75, 76].into_iter().enumerate() {
        let buffer = region_buffer(n);
        for line in [
            format!("StructuredBuffer<uint> {buffer} : register(t{register});"),
            format!("return {buffer}[index];"),
        ] {
            assert_eq!(waves.matches(&line).count(), 1, "{line}");
        }
    }
    assert!(!waves.contains("RWByteAddressBuffer"), "read only");
    assert!(!waves.contains("memory8") && !waves.contains("missed"));
    // `launch`, the shared functions' tables and every image.
    let images = usize::from(crate::IMAGE_REGISTER);
    let images = images..images + crate::IMAGES_READ;
    let other = [1, crate::SHAPE_ROWS_REGISTER, crate::SHAPE_ARGS_REGISTER];
    assert!(READ_MEMORY_REGISTERS
        .iter()
        .all(|r| !other.contains(r) && !images.contains(&usize::from(*r))));
}

#[test]
fn only_the_low_regions_of_a_mesh_lowering_answer_a_32_bit_address() {
    let waves = lower_mesh(&[ENDPGM], STEP_LIMIT).mesh_waves().unwrap();
    // The count is where `wide_launch` puts it, after the last header.
    for line in [
        constant("MEMORY_REGIONS", COMPUTE_REGIONS),
        constant("LAUNCH_LOW_REGIONS", launch_region(COMPUTE_REGIONS)),
        "uint answering = address.y == 0u ? launch[LAUNCH_LOW_REGIONS] : MEMORY_REGIONS;"
            .to_string(),
    ] {
        assert!(waves.contains(&line), "{line}");
    }
    // Each region is tried once, the last first, so that the first one
    // that gives an address has the last word.
    let steps = waves.lines().map(str::trim);
    let steps = steps.skip_while(|line| *line != "uint2 at;").skip(1);
    let headers = [
        "LAUNCH_REGION",
        "LAUNCH_REGION1",
        "LAUNCH_REGION2",
        "LAUNCH_REGION2 + 3u",
        "LAUNCH_REGION2 + 6u",
        "LAUNCH_REGION2 + 9u",
        "LAUNCH_REGION2 + 12u",
        "LAUNCH_REGION2 + 15u",
    ];
    let expected = (0..COMPUTE_REGIONS).rev().flat_map(|n| {
        [
            format!("at = region_index({}, address);", headers[n]),
            format!("at = {n}u < answering ? at : uint2(0u, 0u);"),
            format!(
                "value = at.y != 0u ? {}_load(at.x) : value;",
                region_buffer(n)
            ),
            "given |= at.y;".to_string(),
        ]
    });
    let last = "return given != 0u ? uint2(value, 1u) : uint2(0u, 0u);";
    let expected: Vec<_> = expected.chain([last.to_string()]).collect();
    assert_eq!(steps.take(expected.len()).collect::<Vec<_>>(), expected);
    let regions = [crate::Region::NONE; 2];
    let block = crate::wide_draw_launch(&[], None, &regions, 2, None, 0);
    assert_eq!(block.len(), launch_region(COMPUTE_REGIONS) + 1);
    assert_eq!(block.last(), Some(&2));
}

#[test]
fn a_storing_vertexs_dwords_are_found_by_region_and_written_through_one_buffer() {
    let launch = crate::LaneLaunch {
        wide: true,
        stores: true,
        ..crate::LaneLaunch::default()
    };
    let lowered = crate::lower_lane_with(&[ENDPGM], STEP_LIMIT, launch);
    let given = crate::Launch {
        vertex_index: Some(0),
    };
    let entry = lowered.vertex(&given).unwrap();
    // Where `give_written` puts it, past the count of low regions.
    for line in [
        constant("LAUNCH_LOW_REGIONS", launch_region(COMPUTE_REGIONS)),
        constant("LAUNCH_WRITTEN_REGION", launch_region(COMPUTE_REGIONS) + 1),
        "RWByteAddressBuffer stores_to : register(u1);".to_string(),
        "stores_to.Store(place.x * DWORD_BYTES, value);".to_string(),
    ] {
        assert_eq!(entry.matches(&line).count(), 1, "{line}");
    }
    let steps = entry.lines().map(str::trim);
    let steps = steps.skip_while(|line| *line != "uint2 at;").skip(1);
    let expected = (0..COMPUTE_REGIONS).rev().flat_map(|n| {
        let (header, buffer) = (region_header(n), region_buffer(n));
        [
            format!("at = region_index({header}, address);"),
            format!("at = {n}u < answering ? at : uint2(0u, 0u);"),
            format!(
                "found = at.y != 0u ? uint3({buffer}_load(at.x), at.x, {}u) : found;",
                n + 1
            ),
        ]
    });
    let expected: Vec<_> = expected.chain(["return found;".to_string()]).collect();
    assert_eq!(steps.take(expected.len()).collect::<Vec<_>>(), expected);
    // A wide lane that only reads is as it was.
    let reading = crate::LaneLaunch {
        stores: false,
        ..launch
    };
    let reading = crate::lower_lane_with(&[ENDPGM], STEP_LIMIT, reading);
    let reading = reading.vertex(&given).unwrap();
    for gone in ["LAUNCH_WRITTEN_REGION", "RWByteAddressBuffer", "mem_found"] {
        assert!(!reading.contains(gone), "{gone}");
    }
}

#[test]
fn the_assembly_entry_reads_the_waves_by_the_crates_constants() {
    let lowered = exporting();
    let hlsl = assembly(&lowered).unwrap();
    let reasons = lowered.stops().len();
    assert_eq!(reasons, 1);
    for line in [
        constant("WAVE_DWORDS", lowered.layout.wave_dwords()),
        constant("LANES", LANES),
        constant("GROUP_WAVES", GROUP_WAVES),
        constant("STATUS", STATUS),
        constant("ENDED", Status::ENDED),
        constant("STEP_LIMITED", Status::STEP_LIMIT),
        constant("REASONS", reasons),
        constant("ALLOC_SENT", ALLOC_SENT),
        constant("ALLOC", ALLOC),
        constant("ALLOC_PRIMITIVES_SHIFT", 12),
        constant("ALLOC_VERTICES_MASK", 0xfff),
        constant("MAX_VERTICES", 128),
        constant("MAX_PRIMITIVES", 128),
        constant("NULL_PRIMITIVE", 1u32 << 31),
        constant("UNSEEN_PRIMITIVE_BITS", UNSEEN_PRIMITIVE_BITS),
        constant("CORNER_MASK", 0x1ff),
        constant("EXPORT_VALUES_AT", ExportSlot::VALUES_AT),
        constant("STOP_STEP_LIMIT", 0),
        constant("STOP_FIRST_REASON", 2),
        "static const uint CORNER_SHIFTS[CORNERS] = { 0u, 10u, 20u };".to_string(),
        format!("StructuredBuffer<uint> waves : register(t{WAVES_REGISTER});"),
        format!("RWStructuredBuffer<uint> stops : register(u{VERTEX_STOPS});"),
        "nointerpolation uint4 param3 : PARAM3;".to_string(),
        "Vertex main(uint vertex : SV_VertexID, uint group : SV_InstanceID)".to_string(),
    ] {
        assert!(hlsl.contains(&line), "{line}");
    }
    // The group's slots follow the vertex entry's, the program's one
    // reason last of those.
    for (slot, (name, _)) in (3..).zip(GROUP_STOPS) {
        assert!(hlsl.contains(&constant(name, slot)), "{name}");
    }
    assert_eq!(GROUP_VERTICES, 384);
}

#[test]
fn the_assembly_entry_refuses_a_group_by_each_rule_in_assembles_order() {
    let lowered = exporting();
    let hlsl = assembly(&lowered).unwrap();
    // Every way a group is refused is counted by its own slot.
    for (name, _) in GROUP_STOPS {
        assert!(hlsl.contains(&format!("return {name};")), "{name}");
    }
    let at = |slot| lowered.layout.first(Slot::Export(slot)).unwrap();
    let (prim, pos0, param3, pos1) = (
        at(EXP_PRIM),
        at(EXP_POS_FIRST),
        at(PARAM3),
        at(EXP_POS_FIRST + 1),
    );
    let (_, group) = hlsl.split_once("uint group_refusal(").unwrap();
    let (group, _) = group.split_once("Vertex main(").unwrap();
    let rules = [
        "if (waves[second + ALLOC_SENT] != 0u)".to_string(),
        "return STOP_ALLOC_NOT_FIRST;".to_string(),
        "if (waves[first + ALLOC_SENT] == 0u)".to_string(),
        "return STOP_NO_ALLOC;".to_string(),
        "if (vertices > MAX_VERTICES || primitives > MAX_PRIMITIVES)".to_string(),
        "return STOP_COUNTS;".to_string(),
        format!("if (written(first, {pos1}u) || written(second, {pos1}u))"),
        "return STOP_FIELDS;".to_string(),
        "if (!primitive(group, p, value))".to_string(),
        "return STOP_PRIM_NOT_EXPORTED;".to_string(),
        "if ((value & UNSEEN_PRIMITIVE_BITS) != 0u)".to_string(),
        "return STOP_PRIM_FIELDS;".to_string(),
        "if (corner(value, c) >= vertices)".to_string(),
        "return STOP_VERTEX_NOT_EXPORTED;".to_string(),
        "uint why = vertex_refusal(group, corner(named, k));".to_string(),
        "return STOP_NONE;".to_string(),
    ];
    let mut from = 0;
    for rule in &rules {
        let found = group[from..].find(rule.as_str());
        from += found.unwrap_or_else(|| panic!("{rule} in order")) + rule.len();
    }
    for meant in [prim, pos0, param3] {
        let unmeant = format!("written(first, {meant}u) || written(second, {meant}u)");
        assert!(!group.contains(&unmeant), "{meant}");
    }
    let (_, vertex) = hlsl.split_once("uint vertex_refusal(").unwrap();
    let (vertex, _) = vertex.split_once("uint group_refusal(").unwrap();
    let rules = [
        format!("if (!active(base, {pos0}u, lane))"),
        "return STOP_VERTEX_NOT_EXPORTED;".to_string(),
        format!("if (compressed(base, {pos0}u) || enabled(base, {pos0}u) != ALL_ENABLED)"),
        "return STOP_FIELDS;".to_string(),
        format!("if (written(base, {param3}u))"),
        format!("if (!active(base, {param3}u, lane))"),
        "return STOP_INACTIVE;".to_string(),
        format!("if (compressed(base, {param3}u))"),
        "return STOP_FIELDS;".to_string(),
        "return STOP_NONE;".to_string(),
    ];
    let mut from = 0;
    for rule in &rules {
        let found = vertex[from..].find(rule.as_str());
        from += found.unwrap_or_else(|| panic!("{rule} in order")) + rule.len();
    }
    assert!(hlsl.contains(&format!("value = source(base, {prim}u, 0u, lane);")));
    assert!(hlsl.contains(&format!("return active(base, {prim}u, lane);")));
}

#[test]
fn the_assembly_entry_draws_a_counted_primitive_and_counts_a_stopped_group() {
    let lowered = exporting();
    let hlsl = assembly(&lowered).unwrap();
    let pos0 = lowered.layout.first(Slot::Export(EXP_POS_FIRST)).unwrap();
    let param3 = lowered.layout.first(Slot::Export(PARAM3)).unwrap();
    let (_, main) = hlsl.split_once("Vertex main(").unwrap();
    let steps = [
        "result.param3 = uint4(0u, 0u, 0u, 0u);".to_string(),
        "uint4 position = uint4(DROPPED, DROPPED, DROPPED, DROPPED);".to_string(),
        "if (waves[first + STATUS] != ENDED)".to_string(),
        "stop = status_slot(waves[first + STATUS]);".to_string(),
        "else if (waves[second + STATUS] != ENDED)".to_string(),
        "stop = status_slot(waves[second + STATUS]);".to_string(),
        "stop = group_refusal(group);".to_string(),
        "uint p = vertex / CORNERS;".to_string(),
        "InterlockedAdd(stops[stop], 1u);".to_string(),
        "else if (p < (waves[first + ALLOC] >> ALLOC_PRIMITIVES_SHIFT))".to_string(),
        "primitive(group, p, value);".to_string(),
        "if ((value & NULL_PRIMITIVE) == 0u)".to_string(),
        "uint v = corner(value, vertex % CORNERS);".to_string(),
        format!("source(base, {pos0}u, 3u, lane)"),
        format!("result.param3 = sources(base, {param3}u, lane);"),
        "result.position = asfloat(position);".to_string(),
    ];
    let mut from = 0;
    for step in &steps {
        let found = main[from..].find(step.as_str());
        from += found.unwrap_or_else(|| panic!("{step} in order")) + step.len();
    }
    assert!(hlsl.contains(&constant("DROPPED", 0x7fc0_0000)));
    // A stopped wave is counted as a vertex entry counts a stopped lane;
    // a status that is no reason of the program's, as not run.
    let (_, status) = hlsl.split_once("uint status_slot(").unwrap();
    for line in [
        "if (status == STEP_LIMITED)",
        "return STOP_STEP_LIMIT;",
        "if (status > REASONS)",
        "return STOP_NOT_RUN;",
        "return STOP_FIRST_REASON + status - 1u;",
    ] {
        assert!(status.contains(line), "{line}");
    }
}

#[test]
fn the_assembly_entry_and_its_pixel_declare_parameters_exported_out_of_order_alike() {
    // Slots placed in visit order, not parameter order.
    let targets = [
        EXP_PRIM,
        EXP_POS_FIRST,
        EXP_PARAM_FIRST + 7,
        EXP_PARAM_FIRST + 2,
    ];
    let lowered = naming(&[BRANCH_5], &targets.map(Slot::Export));
    let text = assembly(&lowered).unwrap();
    let linkage = Linkage {
        parameters: Vec::new(),
        handed_on: Some(lowered.handed_on()),
    };
    let pixel = lower_lane(&[ENDPGM], STEP_LIMIT)
        .pixel(&linkage, &[], &PixelLaunch::default())
        .unwrap();
    assert_eq!(declared_parameters(&pixel, "Linked"), [2, 7]);
    assert_eq!(declared_parameters(&text, "Vertex"), [2, 7]);
}

#[test]
fn without_prim_or_pos0_every_primitive_is_refused() {
    let lowered = naming(&[ENDPGM], &[]);
    let hlsl = assembly(&lowered).unwrap();
    let (_, primitive) = hlsl.split_once("bool primitive(").unwrap();
    let (primitive, _) = primitive.split_once("uint vertex_refusal(").unwrap();
    assert!(
        primitive.contains("value = 0u;\n    return false;"),
        "{primitive}"
    );
    let (_, vertex) = hlsl.split_once("uint vertex_refusal(").unwrap();
    let (vertex, _) = vertex.split_once("uint group_refusal(").unwrap();
    assert!(
        vertex.contains("return STOP_VERTEX_NOT_EXPORTED;"),
        "{vertex}"
    );
    assert!(!hlsl.contains("uint v = corner("), "nothing to draw from");
}

#[test]
fn a_colour_export_is_refused_and_too_many_parameters_are_not_made() {
    let lowered = naming(&[ENDPGM], &[Slot::Export(EXP_MRT_LAST)]);
    let hlsl = assembly(&lowered).unwrap();
    let mrt = lowered.layout.first(Slot::Export(EXP_MRT_LAST)).unwrap();
    assert!(hlsl.contains(&format!(
        "if (written(first, {mrt}u) || written(second, {mrt}u))"
    )));
    let all: Vec<Slot> = (0..=PARAMETERS_OUT as u8)
        .map(|n| Slot::Export(EXP_PARAM_FIRST + n))
        .collect();
    let lowered = naming(&[ENDPGM], &all);
    let made = assembly(&lowered);
    assert_eq!(made, Err(DrawError::TooManyParameters(PARAMETERS_OUT + 1)));
}

#[test]
fn the_stop_names_are_a_vertex_entrys_then_the_groups() {
    let lowered = lower(&[BRANCH_5], STEP_LIMIT);
    let names = mesh_stop_names(lowered.stops());
    let drawn = draw_stop_names(lowered.stops());
    assert_eq!(names.len(), stop_slots(lowered.stops().len()));
    assert_eq!(names[..drawn.len()], drawn[..]);
    let group: Vec<String> = [
        Stop::NotRun.to_string(),
        NO_ALLOC.to_string(),
        ALLOC_NOT_FIRST.to_string(),
        COUNTS.to_string(),
        FIELDS.to_string(),
        PRIM_NOT_EXPORTED.to_string(),
        PRIM_FIELDS.to_string(),
        VERTEX_NOT_EXPORTED.to_string(),
        INACTIVE.to_string(),
    ]
    .into();
    assert_eq!(names[drawn.len()..], group[..]);
}
