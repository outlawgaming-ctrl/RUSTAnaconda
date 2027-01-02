use super::*;
use crate::emit::{reach, Emitter};
use crate::{
    fxc_takes, lower, lower_compute, lower_compute_shared, lower_lane, lower_mesh, lower_sized,
    shape_table_entries, tables_in_buffers, COMPUTE_SHARE_LEAST_BYTES, FXC_SHAPE_ENTRIES, LANES,
    LANE_SHARE_LEAST_BYTES, ROW_LANES, SHARE_LEAST_BYTES, STATIC_ARRAY_BYTES, STATIC_SHAPE_BYTES,
};
use anaconda_rdna::Wave;
use anaconda_wave::image::FAR_DEPTH;
use std::collections::BTreeMap;

/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;

/// The corpus's program of `count` float and integer additions.
fn many_instances(count: u32) -> Vec<u32> {
    crate::corpus::compute::many_instances(count, None)
}

/// The cases `emitter` reaches, by dword, as [`shaped`] takes them.
fn cases(mut emitter: Emitter<'_>) -> Vec<(usize, String)> {
    let reached = reach(&mut emitter);
    reached
        .into_iter()
        .map(|(at, r)| (at, r.case.text))
        .collect()
}

/// An emitter for `program` as [`lower_compute`] makes it.
fn compute_emitter(program: &[u32]) -> Emitter<'_> {
    let mut emitter = Emitter::new(program, LANES);
    emitter.writable = true;
    emitter.gather_assumed = Some(FAR_DEPTH);
    emitter
}

/// [`shaped`] of `cases`.
fn shaped_of(cases: &[(usize, String)]) -> Shaped {
    shaped(
        cases.iter().map(|(at, text)| (*at, text.as_str())),
        true,
        None,
    )
}

/// Each row of `shaped`'s `shape_rows`, read back from its text.
fn rows_of(shaped: &Shaped) -> Vec<[u32; 2]> {
    let (_, rows) = shaped.tables.split_once("] = {\n").unwrap();
    let (rows, _) = rows.split_once("};").unwrap();
    rows.lines()
        .map(|line| {
            let inner = line.strip_prefix("uint2(").unwrap();
            let (shape, rest) = inner.split_once("u, ").unwrap();
            let (first, _) = rest.split_once("u)").unwrap();
            [shape.parse().unwrap(), first.parse().unwrap()]
        })
        .collect()
}

/// `shaped`'s `shape_args`, read back from its text.
fn args_of(shaped: &Shaped) -> Vec<u32> {
    let Some((_, args)) = shaped.tables.split_once("shape_args[") else {
        return Vec::new();
    };
    let (_, args) = args.split_once("{ ").unwrap();
    let (args, _) = args.split_once(" }").unwrap();
    args.split(", ")
        .map(|v| v.strip_suffix('u').unwrap().parse().unwrap())
        .collect()
}

/// Each shape function's body in `shaped`, by number from 1.
fn functions_of(shaped: &Shaped) -> Vec<&str> {
    let mut bodies = Vec::new();
    for (number, function) in (1..).zip(shaped.functions.split("\nuint2 shape_").skip(1)) {
        let signature = format!("{number}(uint shape_pc, uint shape_first)\n{{\n");
        let body = function.strip_prefix(&signature).unwrap();
        bodies.push(body.strip_suffix("}\n").unwrap());
    }
    bodies
}

/// The number that ends at the first `u` of `text`, and the text after.
fn number(text: &str) -> (u32, &str) {
    let (n, rest) = text.split_once('u').unwrap();
    (n.parse().unwrap(), rest)
}

/// `skeleton` as the case at `at` whose arguments start at `first` of
/// `args`: each written hole put back as a literal.
fn filled(skeleton: &str, at: u32, first: u32, args: &[u32]) -> String {
    let mut text = String::new();
    let mut rest = skeleton;
    while let Some(start) = rest.find("shape_") {
        let offset = ["shape_pc + ", "shape_pc - "]
            .iter()
            .any(|p| rest[start..].starts_with(p));
        let start = if offset { start - 1 } else { start };
        text += &rest[..start];
        let here = &rest[start..];
        let (value, after) = if let Some(arg) = here.strip_prefix("shape_args[shape_first + ") {
            let (j, after) = number(arg);
            (args[(first + j) as usize], after.strip_prefix(']').unwrap())
        } else if let Some(k) = here.strip_prefix("(shape_pc + ") {
            let (k, after) = number(k);
            (at.wrapping_add(k), after.strip_prefix(')').unwrap())
        } else if let Some(k) = here.strip_prefix("(shape_pc - ") {
            let (k, after) = number(k);
            (at.wrapping_sub(k), after.strip_prefix(')').unwrap())
        } else {
            let after = here.strip_prefix("shape_pc").expect("a hole");
            (at, after)
        };
        let _ = write!(text, "{value}u");
        rest = after;
    }
    text + rest
}

/// Checks that `shaped` of `cases` gives each case back: its row's
/// shape, with its arguments put back, is its text without comments, and
/// a dword with no case has row 0.
fn round_trips(cases: &[(usize, String)]) {
    let shaped = shaped_of(cases);
    let (rows, args, functions) = (rows_of(&shaped), args_of(&shaped), functions_of(&shaped));
    let by_at: BTreeMap<usize, &String> = cases.iter().map(|(at, text)| (*at, text)).collect();
    assert_eq!(rows.len(), by_at.keys().last().map_or(0, |at| at + 1) + 1);
    assert_eq!(rows.last(), Some(&NO_SHAPE), "the row past the program");
    assert_eq!(shaped.entries, rows.len() + args.len());
    for (at, [shape, first]) in rows.iter().enumerate() {
        let Some(text) = by_at.get(&at) else {
            assert_eq!([*shape, *first], NO_SHAPE, "dword {at}");
            continue;
        };
        let skeleton = functions[*shape as usize - 1];
        let back = filled(skeleton, at as u32, *first, &args);
        // Compared as cut: a literal the same in all cases of a shape
        // keeps the first one's spelling, decimal or hexadecimal.
        let own = body(at, text);
        let (want, want_values) = cut(&own);
        let (got, got_values) = cut(&back);
        assert_eq!(got, want, "dword {at}");
        let values = |literals: Vec<(&str, u32)>| -> Vec<u32> {
            literals.into_iter().map(|(_, value)| value).collect()
        };
        assert_eq!(values(got_values), values(want_values), "dword {at}");
    }
}

#[test]
fn every_corpus_program_in_every_form_round_trips() {
    for program in crate::corpus::programs() {
        round_trips(&cases(Emitter::new(&program, LANES)));
        round_trips(&cases(Emitter::new(&program, 1)));
        round_trips(&cases(compute_emitter(&program)));
    }
    for program in [many_instances(1), many_instances(40)] {
        round_trips(&cases(Emitter::new(&program, LANES)));
    }
}

#[test]
fn cases_that_differ_in_registers_share_a_shape_with_an_argument_for_each() {
    let cases = [
        (
            0,
            "uint a = ld(5u + lane);\nst(7u, a);\ngo = 1u;\n".to_string(),
        ),
        (
            1,
            "uint a = ld(9u + lane);\nst(7u, a);\ngo = 2u;\n".to_string(),
        ),
    ];
    let shaped = shaped_of(&cases);
    assert_eq!(functions_of(&shaped).len(), 1);
    assert_eq!(rows_of(&shaped), [[1, 0], [1, 1], NO_SHAPE]);
    assert_eq!(args_of(&shaped), [5, 9]);
    let skeleton = functions_of(&shaped)[0];
    // The register differs: an argument. The store's place is the same:
    // a literal. `go` is the dword, and the next dword past it.
    assert!(skeleton.contains("ld(shape_args[shape_first + 0u] + lane)"));
    assert!(skeleton.contains("st(7u, a)"));
    assert!(skeleton.contains("uint go = shape_pc;"));
    assert!(skeleton.contains("go = (shape_pc + 1u);"));
    assert_eq!(
        shaped.dispatch,
        "case 1u:\nnext = shape_1(pc, row.y);\nbreak;\n"
    );
}

#[test]
fn a_branch_back_is_the_dword_less_its_distance() {
    let cases = [(4, "go = 1u;\n".to_string()), (6, "go = 3u;\n".to_string())];
    let shaped = shaped_of(&cases);
    assert!(functions_of(&shaped)[0].contains("go = (shape_pc - 3u);"));
    assert!(args_of(&shaped).is_empty());
    assert!(!shaped.tables.contains("shape_args"), "no empty array");
    // A shape with no argument reads from 0.
    assert_eq!(rows_of(&shaped)[4], [1, 0]);
    assert_eq!(rows_of(&shaped)[6], [1, 0]);
}

#[test]
fn a_label_an_array_size_and_a_literal_the_same_in_all_stay_in_the_shape() {
    let case = |label: u32, place: u32| {
        format!("uint loaded[4];\nswitch (x)\n{{\ncase {label}u:\nst({place}u, 1u);\nbreak;\n}}\n")
    };
    let cases = [(0, case(3, 10)), (1, case(3, 20)), (2, case(4, 12))];
    let shaped = shaped_of(&cases);
    let functions = functions_of(&shaped);
    // Another label is another shape.
    assert_eq!(rows_of(&shaped), [[1, 0], [1, 1], [2, 0], NO_SHAPE]);
    assert!(functions[0].contains("uint loaded[4];"));
    assert!(functions[0].contains("case 3u:"));
    assert!(functions[0].contains("st(shape_args[shape_first + 0u], 1u);"));
    // A shape of one case is its text: every literal the same.
    assert!(functions[1].contains("case 4u:\nst(12u, 1u);"));
    assert!(functions[1].contains("uint go = 2u;"));
    // A literal in a name, a float or a member is not a hole.
    let (key, literals) = cut("float2 t00 = 1.0f + lanes_at_5[x.y] + 0x10u;\n");
    assert_eq!(key, "float2 t00 = 1.0f + lanes_at_5[x.y] + $;\n");
    assert_eq!(literals, [("0x10u", 16)]);
}

#[test]
fn comments_are_not_in_the_key_but_label_the_rows() {
    let cases = [
        (0, "// first\nst(1u, 2u);\n".to_string()),
        (1, "// second\nst(1u, 9u);\n".to_string()),
    ];
    let shaped = shaped_of(&cases);
    assert_eq!(functions_of(&shaped).len(), 1);
    assert!(!shaped.functions.contains("//"));
    assert!(shaped.tables.contains("uint2(1u, 0u), // at 0: first\n"));
    assert!(shaped.tables.contains("uint2(1u, 1u), // at 1: second\n"));
}

#[test]
fn a_dword_with_no_case_reads_row_0_which_run_has_no_case_for() {
    // s_branch over dword 1; v_mov_b32 v9, 7; v_mov_b32 v1, 7; s_endpgm.
    let lowered = lower(&[0xbf82_0001, 0x7e12_0287, 0x7e02_0287, ENDPGM], 1);
    let program = &lowered.program;
    assert!(program.contains("static const uint SHAPE_ROWS = 5u;"));
    assert!(program.contains("[5] = {\nuint2(1u, 0u), // at 0: s_branch"));
    assert!(program.contains("\nuint2(0u, 0u),\nuint2(2u, 0u), // at 2: v_mov_b32"));
    assert!(
        program.contains("\nuint2(0u, 0u)\n};"),
        "the row past the end"
    );
    assert!(program.contains("uint2 next = uint2(pc, NO_CASE);"));
    assert!(program.contains("shape_rows[min(pc, SHAPE_ROWS - 1u)]"));
    assert!(!program.contains("case 0u:\nnext"), "no case for shape 0");
}

#[test]
fn shapes_are_numbered_by_their_first_dword() {
    let cases = [
        (0, "st(1u, 2u);\n".to_string()),
        (1, "ld(1u);\n".to_string()),
        (2, "st(1u, 3u);\n".to_string()),
    ];
    let shaped = shaped_of(&cases);
    assert!(functions_of(&shaped)[0].contains("st("));
    assert!(functions_of(&shaped)[1].contains("ld("));
    let again = shaped_of(&cases);
    assert_eq!(
        (again.tables, again.functions, again.dispatch),
        (shaped.tables, shaped.functions, shaped.dispatch)
    );
}

#[test]
fn a_program_of_many_float_instructions_is_a_few_shapes_and_small() {
    /// Float additions, and 267 integer ones: 467 in all.
    const COUNT: u32 = 200;
    /// Bytes of HLSL the lowered entry stays under: its prelude is most
    /// of it. One function per instruction was over 1.5 MB.
    const BUDGET: usize = 400_000;
    let lowered = lower_compute_shared(&many_instances(COUNT), 1);
    assert!(lowered.hlsl().len() < BUDGET, "{}", lowered.hlsl().len());
    // The stop numbers too: the extra integer additions break their tie
    // to the dword.
    assert!(lowered.program.contains("stop = shape_args["));
    let functions = lowered.program.matches("\nuint2 shape_").count();
    assert!(functions <= 4, "{functions}");
    let entries = shape_table_entries(&lowered.hlsl());
    assert!(entries > 2 * COUNT as usize, "{entries}");
    assert!(entries <= FXC_SHAPE_ENTRIES);
}

#[test]
fn the_entry_says_its_table_entries_on_its_first_line() {
    let lowered = lower_compute_shared(&many_instances(3), 1);
    let entries = shape_table_entries(&lowered.hlsl());
    assert_eq!(
        entries,
        shaped_of(&cases(compute_emitter(&many_instances(3)))).entries
    );
    assert_eq!(
        shape_table_entries(&lowered.compute_waves(LANES).unwrap()),
        entries
    );
    // Two instructions an addition: the rows alone are past FXC's tables.
    let past = lower_compute_shared(&many_instances(FXC_SHAPE_ENTRIES as u32 / 2), 1);
    assert!(shape_table_entries(&past.hlsl()) > FXC_SHAPE_ENTRIES);
    // An instruction's lane table counts too.
    let [mov, row_shr] = MOV_ROW_SHR;
    let dpp = [mov, row_shr, ENDPGM];
    let shaped = shaped_of(&cases(compute_emitter(&dpp))).entries;
    let lowered = lower_compute_shared(&dpp, 1);
    assert!(lowered
        .program
        .contains(&format!("static const uint lanes_at_0[{ROW_LANES}]")));
    assert_eq!(shape_table_entries(&lowered.hlsl()), shaped + ROW_LANES);
    assert_eq!(shape_table_entries("float4 main() : SV_Target"), 0);
    assert_eq!(shape_table_entries(""), 0);
}

#[test]
fn a_small_program_keeps_a_function_per_instruction_and_its_literals() {
    let program = many_instances(3);
    let own = lower_compute(&program, 1);
    let shared = lower_compute_shared(&program, 1);
    let functions = |lowered: &crate::Lowered| lowered.program.matches("\nuint2 shape_").count();
    let rows = rows_of(&shaped_of(&cases(compute_emitter(&program))));
    let instructions = rows.iter().filter(|[shape, _]| *shape != 0).count();
    assert_eq!(functions(&own), instructions);
    assert!(!own.program.contains("shape_args"));
    assert!(functions(&shared) < instructions);
    assert!(shared.program.contains("shape_args"));
}

/// Whether the cases of a lowered program's `text` share functions.
fn shares(text: &str) -> bool {
    text.contains("shape_args[")
}

/// The first count whose [`many_instances`] holds `least` bytes of cases of
/// `lanes` lanes: about 1.5 KB each.
fn count_of_bytes(lanes: usize, least: usize) -> u32 {
    let case_bytes = |count| -> usize {
        cases(Emitter::new(&many_instances(count), lanes))
            .iter()
            .map(|(_, text)| text.len())
            .sum()
    };
    let (mut under, mut past) = (1, 1 << 10);
    while past - under > 1 {
        let middle = (under + past) / 2;
        match case_bytes(middle) >= least {
            true => past = middle,
            false => under = middle,
        }
    }
    past
}

/// [`count_of_bytes`] from which whole waves share functions.
fn past_sharing() -> u32 {
    count_of_bytes(LANES, COMPUTE_SHARE_LEAST_BYTES)
}

#[test]
fn whole_waves_and_a_draws_lane_share_functions_each_from_a_bound_of_its_own() {
    let past = past_sharing();
    // A compute program's waves and a mesh pass's: the same cases here.
    for lowering in [lower_compute, lower] {
        assert!(shares(&lowering(&many_instances(past), 1).program));
        assert!(!shares(&lowering(&many_instances(past - 1), 1).program));
    }
    // A mesh pass's given eight regions share whatever their size.
    assert!(shares(&lower_mesh(&many_instances(2), 1).program));
    // So are waves of 32 lanes, which hold fewer lanes and are as whole.
    let narrow = lower_sized(&many_instances(past), Wave::Wave32, 1);
    assert!(shares(&narrow.program));
    // A draw entry's registers are indexed temporaries once it shares.
    let past = count_of_bytes(1, LANE_SHARE_LEAST_BYTES);
    assert!(shares(&lower_lane(&many_instances(past), 1).program));
    assert!(!shares(&lower_lane(&many_instances(past - 1), 1).program));
}

/// The bytes of the constant arrays `hlsl` declares, by their element
/// types, `uint` and its vectors.
fn constant_bytes(hlsl: &str) -> usize {
    hlsl.lines()
        .filter_map(|line| line.strip_prefix("static const "))
        .filter_map(|line| {
            let (declared, _) = line.split_once("] =")?;
            let (named, count) = declared.split_once('[')?;
            let (element, _) = named.split_once(' ')?;
            let wide = match element.strip_prefix("uint").expect(element) {
                "" => 1,
                lanes => lanes.parse::<usize>().unwrap(),
            };
            Some(wide * ARG_BYTES * count.parse::<usize>().unwrap())
        })
        .sum()
}

/// The bytes of those of `entry` that [`STATIC_ARRAY_BYTES`] bounds: the
/// shape tables and the instructions' own.
fn bounded_bytes(entry: &str) -> usize {
    let (_, rows) = entry.split_once("static const uint SHAPE_ROWS = ").unwrap();
    ARG_BYTES * (shape_table_entries(entry) + number(rows).0 as usize)
}

/// v_mov_b32_dpp v1, v0 row_shr:1 fi:1, which has a table of its own.
const MOV_ROW_SHR: [u32; 2] = [0x7e02_02fa, 0xff05_1100];

/// An instruction with a table of its own, [`many_instances`] of `count`,
/// then a branch over `gap` dwords no wave reaches, each a row of the
/// shape tables.
fn with_gap(count: u32, gap: u32) -> Vec<u32> {
    const S_BRANCH: u32 = 0xbf82_0000;
    let mut program = MOV_ROW_SHR.to_vec();
    let last = Some(S_BRANCH | gap);
    program.extend(crate::corpus::compute::many_instances(count, last));
    program.extend(vec![ENDPGM; gap as usize]);
    program
}

#[test]
fn whole_waves_with_no_table_buffers_share_only_while_their_arrays_fit() {
    let past = past_sharing();
    let waves = |gap| lower(&with_gap(past, gap), 1).mesh_waves().unwrap();
    assert!(shares(&waves(0)));
    // The gap that fills the bound, a row each, leaves less than a row.
    let fill = ((STATIC_ARRAY_BYTES - bounded_bytes(&waves(0))) / ROW_BYTES) as u32;
    let full = waves(fill);
    assert!(shares(&full));
    assert!((0..ROW_BYTES).contains(&(STATIC_ARRAY_BYTES - bounded_bytes(&full))));
    assert!(constant_bytes(&full) <= DRIVER_ARRAY_BYTES);
    let own = waves(fill + 1);
    assert!(!shares(&own));
    // So does a mesh pass's that shares however small.
    let pass = |gap| lower_mesh(&with_gap(past, gap), 1).mesh_waves().unwrap();
    assert!(shares(&pass(fill)) && !shares(&pass(fill + 1)));
    assert!(constant_bytes(&own) <= DRIVER_ARRAY_BYTES, "its rows alone");
    // A compute program's go to buffers instead.
    let compute = lower_compute(&with_gap(past, fill + 1), 1);
    assert!(!compute.shape_image().0.is_empty());
    assert!(shares(&compute.program));
    // From SHARE_LEAST_BYTES on, every entry shares as before.
    let large = (SHARE_LEAST_BYTES / COMPUTE_SHARE_LEAST_BYTES) as u32 * past;
    assert!(shares(&lower(&with_gap(large, fill), 1).program));
}

/// The bytes of constant arrays a driver takes in a compute pipeline
/// (§12.4 step 36).
const DRIVER_ARRAY_BYTES: usize = 1 << 16;

#[test]
fn the_arrays_the_bound_does_not_count_fit_beside_it() {
    for program in crate::corpus::programs() {
        let Ok(entry) = lower(&program, 1).mesh_waves() else {
            continue;
        };
        let rest = constant_bytes(&entry) - bounded_bytes(&entry);
        assert!(STATIC_ARRAY_BYTES + rest <= DRIVER_ARRAY_BYTES, "{rest}");
    }
}

/// [`shaped`] of `cases`, shared, its tables in buffers past `most` bytes.
fn shaped_within(cases: &[(usize, String)], most: usize) -> Shaped {
    shaped(
        cases.iter().map(|(at, text)| (*at, text.as_str())),
        true,
        Some(most),
    )
}

/// A program whose shape tables are past [`STATIC_SHAPE_BYTES`]: two
/// instructions an addition, a row each.
fn past_static_tables() -> Vec<u32> {
    many_instances((STATIC_SHAPE_BYTES / ROW_BYTES / 2) as u32)
}

/// `count` cases of one statement each at dwords 0 on, each a shape of
/// its own: rows only, `count + 1` of them, and no arguments.
fn own_cases(count: usize) -> Vec<(usize, &'static str)> {
    (0..count).map(|at| (at, "go = 1u;\n")).collect()
}

#[test]
fn buffered_tables_keep_the_functions_and_hold_the_static_values() {
    let cases = cases(compute_emitter(&many_instances(40)));
    let fixed = shaped_of(&cases);
    let buffered = shaped_within(&cases, 0);
    assert_eq!(buffered.functions, fixed.functions);
    assert_eq!(buffered.dispatch, fixed.dispatch);
    assert_eq!(buffered.entries, fixed.entries, "the first line's count");
    assert!(fixed.image.is_empty());
    assert_eq!(fixed.rows, 0);
    let (rows, args) = (rows_of(&fixed), args_of(&fixed));
    assert!(!args.is_empty(), "a shared program reads arguments");
    let image: Vec<u32> = rows.iter().flatten().chain(&args).copied().collect();
    assert_eq!(buffered.image, image);
    assert_eq!(buffered.rows, rows.len());
    let text = &buffered.tables;
    assert!(text.contains(&format!("static const uint SHAPE_ROWS = {}u;", rows.len())));
    assert!(text.contains("StructuredBuffer<uint2> shape_rows : register(t5);"));
    assert!(text.contains("StructuredBuffer<uint> shape_args : register(t6);"));
    assert!(!text.contains("static const uint2 shape_rows["));
    assert!(!text.contains("static const uint shape_args["));
    assert!(text.contains("// at 0: "), "the cases' comments are kept");
}

#[test]
fn tables_of_exactly_the_bound_stay_static_and_one_row_more_is_buffered() {
    let rows = STATIC_SHAPE_BYTES / ROW_BYTES;
    assert_eq!(table_bytes(rows, 0), STATIC_SHAPE_BYTES);
    assert_eq!(table_bytes(1, 1), ROW_BYTES + ARG_BYTES);
    let at_bound = shaped(own_cases(rows - 1), true, Some(STATIC_SHAPE_BYTES));
    assert!(at_bound.image.is_empty());
    assert!(at_bound.tables.contains("static const uint2 shape_rows["));
    let past = shaped(own_cases(rows), true, Some(STATIC_SHAPE_BYTES));
    assert_eq!(past.rows, rows + 1);
    // No arguments: no shape_args, and the image is the rows alone.
    assert_eq!(past.image.len(), 2 * past.rows);
    assert!(!past.tables.contains("StructuredBuffer<uint> shape_args"));
    assert!(past.tables.contains("StructuredBuffer<uint2> shape_rows"));
    // No bound: static however large.
    assert!(shaped(own_cases(rows), true, None).image.is_empty());
}

#[test]
fn every_buffered_row_reads_its_arguments_inside_the_image() {
    let cases = cases(compute_emitter(&many_instances(40)));
    let fixed = shaped_of(&cases);
    let functions = functions_of(&fixed);
    let buffered = shaped_within(&cases, 0);
    let args = buffered.image.len() - 2 * buffered.rows;
    let (rows, _) = buffered.image.split_at(2 * buffered.rows);
    for row in rows.chunks(2) {
        let [shape, first] = [row[0] as usize, row[1] as usize];
        if shape == 0 {
            continue;
        }
        // The arguments a shape reads: one past its last index.
        let reads = functions[shape - 1]
            .split("shape_args[shape_first + ")
            .skip(1)
            .map(|rest| number(rest).0 as usize + 1)
            .max()
            .unwrap_or(0);
        assert!(first + reads <= args, "{first} + {reads} of {args}");
    }
}

#[test]
fn only_a_compute_entry_reads_large_tables_from_buffers() {
    let program = past_static_tables();
    let fixed = shaped_of(&cases(compute_emitter(&program)));
    let bytes = table_bytes(rows_of(&fixed).len(), args_of(&fixed).len());
    assert!(bytes > STATIC_SHAPE_BYTES, "{bytes}");
    let compute = lower_compute_shared(&program, 1);
    let (image, rows) = compute.shape_image();
    assert_eq!(rows, rows_of(&fixed).len());
    assert_eq!(image.len(), fixed.entries + rows);
    let entry = compute.compute_waves(LANES).unwrap();
    assert!(entry.contains("StructuredBuffer<uint2> shape_rows : register(t5);"));
    // The first line counts the tables in either form.
    assert_eq!(shape_table_entries(&entry), fixed.entries);
    for other in [lower(&program, 1), lower_lane(&program, 1)] {
        assert!(other.shape_image().0.is_empty());
        assert!(other.program.contains("static const uint2 shape_rows["));
        assert!(!other.hlsl().contains("StructuredBuffer<uint2> shape_rows"));
    }
}

#[test]
fn fxc_is_given_an_entry_by_its_first_line_never_one_past_its_tables() {
    let first_line = |entries: usize| format!("{}{entries}u;\n", crate::SHAPE_ENTRIES_LINE);
    assert!(fxc_takes(&first_line(FXC_SHAPE_ENTRIES)));
    assert!(!fxc_takes(&first_line(FXC_SHAPE_ENTRIES + 1)));
    assert!(fxc_takes("float4 main() : SV_Target"), "other text");
    // An entry whose tables are in buffers still counts them.
    let buffered = lower_compute_shared(&past_static_tables(), 1);
    assert!(!buffered.shape_image().0.is_empty());
    assert!(!fxc_takes(&buffered.compute_waves(LANES).unwrap()));
}

#[test]
fn only_an_entry_with_its_tables_in_buffers_needs_dxc() {
    let buffered = lower_compute_shared(&past_static_tables(), 1);
    assert!(tables_in_buffers(&buffered.compute_waves(LANES).unwrap()));
    // Past FXC's tables but static: FXC is still given it without DXC.
    // The first count past FXC's tables, found by halving.
    let entries =
        |count| shape_table_entries(&lower_compute_shared(&many_instances(count), 1).hlsl());
    let (mut taken, mut past) = (1, FXC_SHAPE_ENTRIES as u32 / 2);
    while past - taken > 1 {
        let middle = (taken + past) / 2;
        if entries(middle) <= FXC_SHAPE_ENTRIES {
            taken = middle;
        } else {
            past = middle;
        }
    }
    let past = lower_compute_shared(&many_instances(past), 1);
    let past = past.compute_waves(LANES).unwrap();
    assert!(!fxc_takes(&past));
    assert!(!tables_in_buffers(&past));
    let program = past_static_tables();
    for other in [lower(&program, 1), lower_lane(&program, 1)] {
        assert!(!tables_in_buffers(&other.hlsl()));
    }
}
