use super::*;
use crate::emit::{reach, Emitter};
use crate::{lower, lower_compute, shape_table_entries, FXC_SHAPE_ENTRIES, LANES};
use anaconda_wave::image::FAR_DEPTH;
use std::collections::BTreeMap;

/// `s_endpgm`.
const ENDPGM: u32 = 0xbf81_0000;
/// The VOP2 opcode field's shift.
const VOP2_OP_SHIFT: u32 = 25;
/// `v_add_f32`'s VOP2 opcode.
const V_ADD_F32: u32 = 3;
/// `v_add_nc_u32`'s VOP2 opcode.
const V_ADD_NC_U32: u32 = 0x25;
/// The first VGPR as a VOP2 source 0.
const VGPR_SOURCE: u32 = 256;
/// The float inline constants 0.5, 1.0, 2.0 and 4.0 as a source 0.
const FLOAT_CONSTANTS: [u32; 4] = [240, 242, 244, 246];

/// `v_<op> v<dst>, <src0>, v<src1>` in the VOP2 encoding.
fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << VOP2_OP_SHIFT | dst << 17 | src1 << 9 | src0
}

/// A program of `count` float additions and as many integer additions,
/// each of a register pair of its own among the first 16 VGPRs, then
/// `s_endpgm`: many cases of one float shape and of one lane shape.
fn many_instances(count: u32) -> Vec<u32> {
    let mut program = Vec::new();
    for i in 0..count {
        let (dst, src) = (i % 16, (i + 5) % 16);
        let constant = FLOAT_CONSTANTS[(i % 4) as usize];
        program.push(vop2(V_ADD_F32, dst, constant, src));
        program.push(vop2(V_ADD_NC_U32, 16 + dst, VGPR_SOURCE + src, 16 + src));
    }
    program.push(ENDPGM);
    program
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
    shaped(cases.iter().map(|(at, text)| (*at, text.as_str())))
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
    /// Of each instruction, 600 in all.
    const COUNT: u32 = 300;
    /// Bytes of HLSL the lowered entry stays under: its prelude is most
    /// of it. One function per instruction was over 1.5 MB.
    const BUDGET: usize = 400_000;
    let lowered = lower_compute(&many_instances(COUNT), 1);
    assert!(lowered.hlsl.len() < BUDGET, "{}", lowered.hlsl.len());
    let functions = lowered.program.matches("\nuint2 shape_").count();
    assert!(functions <= 4, "{functions}");
    let entries = shape_table_entries(&lowered.hlsl);
    assert!(entries > 2 * COUNT as usize, "{entries}");
    assert!(entries <= FXC_SHAPE_ENTRIES);
}

#[test]
fn the_entry_says_its_table_entries_on_its_first_line() {
    let lowered = lower_compute(&many_instances(3), 1);
    let entries = shape_table_entries(&lowered.hlsl);
    assert_eq!(
        entries,
        shaped_of(&cases(compute_emitter(&many_instances(3)))).entries
    );
    assert_eq!(
        shape_table_entries(&lowered.compute_waves(LANES).unwrap()),
        entries
    );
    // Two instructions an addition: the rows alone are past FXC's tables.
    let past = lower_compute(&many_instances(FXC_SHAPE_ENTRIES as u32 / 2), 1);
    assert!(shape_table_entries(&past.hlsl) > FXC_SHAPE_ENTRIES);
    assert_eq!(shape_table_entries("float4 main() : SV_Target"), 0);
    assert_eq!(shape_table_entries(""), 0);
}
