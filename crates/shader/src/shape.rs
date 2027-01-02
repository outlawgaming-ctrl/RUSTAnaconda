//! One function per instruction shape (docs/shader-draw-form.md §12.4
//! step 31).
//!
//! The lowering gives each instruction its statements, a case. In a large
//! program most cases differ from some other only in their `u` literals:
//! the registers, the stop numbers, where the wave goes next. [`shaped`]
//! keys each case by its text with its comment lines dropped and each such
//! literal a hole, and writes one function per key, a shape. A hole whose
//! value is the same in every case of the shape stays that literal; one
//! that is the case's dword plus the same number in each is written from
//! `shape_pc`; any other is read from `shape_args`, from the case's first
//! argument on. `shape_rows` gives each dword its shape and first
//! argument, and `run` switches on the shape. The host compilers inline
//! each function at its call: one copy per shape, not per instruction.
//!
//! Each case runs the statements and values its own function ran before,
//! so the steps, the stops and their order do not change. A `case` label
//! stays a literal, as a label must be one; numbers with no `u`, such as
//! array sizes, are part of the key, not holes.
//!
//! The two tables are `static const` arrays, unless the caller gives a
//! bound ([`shaped`]'s `static_most`, a compute entry's
//! [`STATIC_SHAPE_BYTES`](crate::STATIC_SHAPE_BYTES)) and they are larger:
//! then the text declares them as `StructuredBuffer`s at
//! [`SHAPE_ROWS_REGISTER`] and [`SHAPE_ARGS_REGISTER`], and [`Shaped`]
//! carries their values, the image the host uploads (§12.4 step 36). The
//! reads are the same in both forms.

use crate::{SHAPE_ARGS_REGISTER, SHAPE_ROWS_REGISTER};
use std::collections::HashMap;
use std::fmt::Write;

/// Where a case's key holds a literal: a character no HLSL the lowering
/// writes holds outside a comment.
const HOLE: char = '$';
/// The row of a dword that starts no case: shape 0, which `run` has no
/// case for, so the wave stops with `NO_CASE`.
const NO_SHAPE: [u32; 2] = [0, 0];
/// The prefix of a hexadecimal literal.
const HEX: &str = "0x";
/// What a comment line starts with.
const COMMENT: &str = "//";
/// What a `case` label's literal follows.
const CASE_LABEL: &str = "case ";
/// A `shape_pc` offset at or above this is written as a subtraction.
const NEGATIVE: u32 = 1 << 31;
/// The bytes of a `shape_rows` element, a `uint2`.
const ROW_BYTES: usize = std::mem::size_of::<[u32; 2]>();
/// The bytes of a `shape_args` element, a `uint`, as the elements of the
/// instructions' own tables are.
pub(crate) const ARG_BYTES: usize = std::mem::size_of::<u32>();

/// A program's shapes as HLSL, for [`crate::assembled`].
pub(crate) struct Shaped {
    /// `SHAPE_ROWS` and the `shape_rows` and `shape_args` tables.
    pub(crate) tables: String,
    /// One function per shape, `shape_` and its number.
    pub(crate) functions: String,
    /// `run`'s cases: one per shape, by its number.
    pub(crate) dispatch: String,
    /// The tables' entries, rows and arguments: what an immediate
    /// constant buffer must hold (`crate::FXC_SHAPE_ENTRIES`), in either
    /// form.
    pub(crate) entries: usize,
    /// The tables' bytes ([`table_bytes`]), in either form.
    pub(crate) bytes: usize,
    /// When the tables are read from buffers, their values: each row's
    /// shape and first argument in turn, then the arguments, which start
    /// at dword `2 * rows`. Empty when the text holds them.
    pub(crate) image: Vec<u32>,
    /// The rows at the image's start; 0 when it is empty.
    pub(crate) rows: usize,
}

/// How a shape's hole is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hole {
    /// The same value in every case: the first case's literal.
    Same,
    /// The case's dword plus this, wrapping, in every case.
    FromPc(u32),
    /// Read from `shape_args`, this far past the case's first argument.
    Argument(u32),
}

/// The cases alike in all but their literals.
struct Shape<'a> {
    /// The text with comments dropped and each literal [`HOLE`].
    key: String,
    /// The first case's literals, as written.
    spelled: Vec<&'a str>,
    /// Each case's dword and literals' values, by ascending dword.
    cases: Vec<(usize, Vec<u32>)>,
}

/// Every case of `cases`, given by its dword and statements in ascending
/// order of dword, as one function per shape, the tables and `run`'s
/// cases. A case's function starts `go` at its dword and `stop` at
/// `RUNNING` and gives the two, as each case's own function did. Unless
/// `share`, each case is a shape of its own, its literals as written.
/// With `static_most`, tables of more bytes than it ([`table_bytes`]) are
/// read from buffers, whose values [`Shaped::image`] holds.
pub(crate) fn shaped<'a>(
    cases: impl IntoIterator<Item = (usize, &'a str)>,
    share: bool,
    static_most: Option<usize>,
) -> Shaped {
    let bodies: Vec<(usize, String)> = cases
        .into_iter()
        .map(|(at, text)| (at, body(at, text)))
        .collect();
    let mut shapes: Vec<Shape> = Vec::new();
    // Keyed by the dword too when not shared, so no two cases meet.
    let mut numbers: HashMap<(Option<usize>, String), usize> = HashMap::new();
    for (at, text) in &bodies {
        let (key, literals) = cut(text);
        let values = literals.iter().map(|(_, value)| *value).collect();
        let own = (!share).then_some(*at);
        let number = *numbers.entry((own, key)).or_insert_with_key(|(_, key)| {
            shapes.push(Shape {
                key: key.clone(),
                spelled: literals.iter().map(|(spelling, _)| *spelling).collect(),
                cases: Vec::new(),
            });
            shapes.len() - 1
        });
        shapes[number].cases.push((*at, values));
    }
    let holes: Vec<Vec<Hole>> = shapes.iter().map(holes).collect();
    let rows_len = bodies.last().map_or(0, |(at, _)| at + 1) + 1;
    let mut rows = vec![NO_SHAPE; rows_len];
    let mut args = Vec::new();
    for (number, (shape, holes)) in (1..).zip(shapes.iter().zip(&holes)) {
        // A shape with no argument reads none: its rows' first argument
        // is 0, not the table's length.
        let reads = holes.iter().any(|hole| matches!(hole, Hole::Argument(_)));
        for (at, values) in &shape.cases {
            rows[*at] = [number, if reads { args.len() as u32 } else { 0 }];
            let arguments = holes.iter().zip(values);
            args.extend(arguments.filter_map(|(hole, value)| match hole {
                Hole::Argument(_) => Some(*value),
                _ => None,
            }));
        }
    }
    let mut functions = String::new();
    let mut dispatch = String::new();
    for (number, (shape, holes)) in (1..).zip(shapes.iter().zip(&holes)) {
        let _ = write!(
            functions,
            "\nuint2 shape_{number}(uint shape_pc, uint shape_first)\n{{\n{}}}\n",
            skeleton(shape, holes)
        );
        let _ = writeln!(
            dispatch,
            "case {number}u:\nnext = shape_{number}(pc, row.y);\nbreak;"
        );
    }
    let bytes = table_bytes(rows.len(), args.len());
    // The one place the form is decided.
    let buffered = static_most.is_some_and(|most| bytes > most);
    let image = match buffered {
        true => rows.iter().flatten().chain(&args).copied().collect(),
        false => Vec::new(),
    };
    Shaped {
        tables: tables(&rows, &args, &bodies, buffered),
        functions,
        dispatch,
        entries: rows.len() + args.len(),
        bytes,
        image,
        rows: if buffered { rows.len() } else { 0 },
    }
}

/// The bytes of shape tables of `rows` rows and `args` arguments.
pub(crate) fn table_bytes(rows: usize, args: usize) -> usize {
    ROW_BYTES * rows + ARG_BYTES * args
}

/// The statements of the case at `at` whose own statements are `text`,
/// as its function's body.
fn body(at: usize, text: &str) -> String {
    format!("uint go = {at}u;\nuint stop = RUNNING;\n{text}return uint2(go, stop);\n")
}

/// `text` with its comment lines dropped and each `u` literal but a
/// `case` label's [`HOLE`], and those literals as written with their
/// values, in order.
fn cut(text: &str) -> (String, Vec<(&str, u32)>) {
    let mut key = String::with_capacity(text.len());
    let mut literals = Vec::new();
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    for line in text.lines() {
        if line.trim_start().starts_with(COMMENT) {
            continue;
        }
        let mut rest = line;
        while let Some(start) = rest.find(word) {
            key += &rest[..start];
            let len = rest[start..]
                .find(|c| !word(c))
                .unwrap_or(rest.len() - start);
            let token = &rest[start..start + len];
            match literal(token) {
                Some(value) if !key.ends_with(CASE_LABEL) => {
                    key.push(HOLE);
                    literals.push((token, value));
                }
                _ => key += token,
            }
            rest = &rest[start + len..];
        }
        key += rest;
        key.push('\n');
    }
    (key, literals)
}

/// The value of `token` when it is a `u` literal, decimal or
/// hexadecimal; none for a name, a member or a number of another type.
fn literal(token: &str) -> Option<u32> {
    let number = token.strip_suffix('u')?;
    if !number.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    match number.strip_prefix(HEX) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => number.parse().ok(),
    }
}

/// How each of `shape`'s holes is written: the same everywhere, then
/// the dword plus the same everywhere, else an argument.
fn holes(shape: &Shape) -> Vec<Hole> {
    let (first_at, first) = &shape.cases[0];
    let mut arguments = 0;
    (0..first.len())
        .map(|hole| {
            let value = first[hole];
            let offset = value.wrapping_sub(*first_at as u32);
            if shape.cases.iter().all(|(_, values)| values[hole] == value) {
                Hole::Same
            } else if shape
                .cases
                .iter()
                .all(|(at, values)| values[hole].wrapping_sub(*at as u32) == offset)
            {
                Hole::FromPc(offset)
            } else {
                arguments += 1;
                Hole::Argument(arguments - 1)
            }
        })
        .collect()
}

/// `shape`'s key with each hole written as `holes` says.
fn skeleton(shape: &Shape, holes: &[Hole]) -> String {
    let mut text = String::with_capacity(shape.key.len());
    let mut filled = holes.iter().zip(&shape.spelled);
    for piece in shape.key.split_inclusive(HOLE) {
        let Some(piece) = piece.strip_suffix(HOLE) else {
            text += piece;
            continue;
        };
        text += piece;
        let (hole, spelled) = filled.next().expect("a hole per literal");
        match hole {
            Hole::Same => text += spelled,
            Hole::FromPc(0) => text += "shape_pc",
            Hole::FromPc(offset) if *offset >= NEGATIVE => {
                let _ = write!(text, "(shape_pc - {}u)", offset.wrapping_neg());
            }
            Hole::FromPc(offset) => {
                let _ = write!(text, "(shape_pc + {offset}u)");
            }
            Hole::Argument(n) => {
                let _ = write!(text, "shape_args[shape_first + {n}u]");
            }
        }
    }
    text
}

/// `SHAPE_ROWS`, the `rows` table, one dword a line with the first
/// comment of the case there, if any, and the `args` table (none when
/// empty: an array has an element). The last row is [`NO_SHAPE`], which
/// `run` reads for a dword past the others. When `buffered`, the tables
/// are buffers, each case's comment a line after `shape_rows`.
fn tables(rows: &[[u32; 2]], args: &[u32], bodies: &[(usize, String)], buffered: bool) -> String {
    let mut comments = vec![None; rows.len()];
    for (at, text) in bodies {
        let first = text
            .lines()
            .map(str::trim_start)
            .find(|l| l.starts_with(COMMENT));
        comments[*at] = Some(first.map_or("", |c| c[COMMENT.len()..].trim()));
    }
    if buffered {
        return buffer_tables(rows.len(), !args.is_empty(), &comments);
    }
    let mut text = format!(
        "static const uint SHAPE_ROWS = {}u;\n// Each dword's shape, 0 for none, and first argument.\nstatic const uint2 shape_rows[{}] = {{\n",
        rows.len(),
        rows.len()
    );
    let last = rows.len() - 1;
    for (at, ([shape, first], comment)) in rows.iter().zip(&comments).enumerate() {
        let comma = if at == last { "" } else { "," };
        let _ = write!(text, "uint2({shape}u, {first}u){comma}");
        match comment {
            Some(comment) => {
                let _ = writeln!(text, " // at {at}: {comment}");
            }
            None => text.push('\n'),
        }
    }
    text += "};\n";
    if !args.is_empty() {
        let values: Vec<String> = args.iter().map(|v| format!("{v}u")).collect();
        let _ = writeln!(
            text,
            "static const uint shape_args[{}] = {{ {} }};",
            args.len(),
            values.join(", ")
        );
    }
    text
}

/// [`tables`]' text when the tables are buffers: `SHAPE_ROWS`,
/// `shape_rows`, each case's comment by its dword, and `shape_args` when
/// `args`.
fn buffer_tables(rows: usize, args: bool, comments: &[Option<&str>]) -> String {
    let mut text = format!(
        "static const uint SHAPE_ROWS = {rows}u;
// Each dword's shape, 0 for none, and first argument, from a buffer of
// SHAPE_ROWS rows. A root SRV has no size, so every read is in range by
// construction: the row is read at min(pc, SHAPE_ROWS - 1u), and a case's
// arguments were appended to shape_args for it.
StructuredBuffer<uint2> shape_rows : register(t{SHAPE_ROWS_REGISTER});
"
    );
    for (at, comment) in comments.iter().enumerate() {
        if let Some(comment) = comment {
            let _ = writeln!(text, "// at {at}: {comment}");
        }
    }
    if args {
        let _ = writeln!(
            text,
            "StructuredBuffer<uint> shape_args : register(t{SHAPE_ARGS_REGISTER});"
        );
    }
    text
}

#[cfg(test)]
mod tests;
