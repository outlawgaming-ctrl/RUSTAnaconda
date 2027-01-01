//! Whether a driver makes compute pipelines of DXC entries with large
//! constant arrays (docs/shader-draw-form.md §12.4 step 36). A driver
//! refused, as out of memory, pipelines whose `static const` arrays held
//! more than about 64 KiB, with video and system memory far from full;
//! the cause is not verified. Both tests run on the hardware adapter and
//! are ignored by default:
//!
//! `cargo test -p anaconda-d3d12 --test dxc_tables -- --ignored --nocapture`
//!
//! - [`the_work_folder_sample_gets_a_pipeline`] is the gate: an entry
//!   from the local work folder whose shape tables were edited by hand
//!   into buffers at t5 and t6. Made: the constant arrays were the cause.
//! - [`constant_arrays_of_each_size_get_a_pipeline_or_not`] is the
//!   probe: synthetic entries, one line each with its arrays and the
//!   result. Only the buffer case is asserted; the static cases are
//!   evidence, as another driver may differ.
//!
//! Neither prints or reads anything of a title's but the work folder's
//! file, which stays out of git.

#![cfg(windows)]

use anaconda_d3d12::gpu::draw::{compute_pipeline, compute_root_signature};
use anaconda_d3d12::gpu::dxc::{self, Dxc};
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::{require_dxc, require_gpu, switches_for_tests};
use anaconda_shader::{COMPUTE_REGIONS_FIRST, ENTRY, SHAPE_ROWS_REGISTER};
use std::fmt::Write;
use windows::Win32::Graphics::Direct3D12::ID3D12RootSignature;

/// The profile DXC compiles the large compute entries for.
const DXC_PROFILE: &str = "cs_6_0";
/// The gate's file in the local work folder (`ANACONDA_WORK`).
const GATE_FILE: &str = "tables-gate.hlsl";
/// A multiplier that gives each table element a distinct value, so no
/// compiler folds the table.
const SPREAD: u32 = 2_654_435_761;
/// The elements of the buffer case: as many bytes as the largest
/// `uint2` probe, which must be made from a buffer.
const BUFFER_ROWS: usize = 10_240;

/// The device and compute root signature of the hardware adapter, and
/// DXC; none (the test skips) when either is missing.
struct Rig {
    gpu: GpuContext,
    root: ID3D12RootSignature,
    dxc: &'static Dxc,
}

impl Rig {
    /// Whether the driver makes `hlsl`'s pipeline, with its DXIL size, as
    /// one line: "made" or the refusal.
    fn try_entry(&self, hlsl: &str) -> (bool, String) {
        let code = match self.dxc.compile(hlsl, ENTRY, DXC_PROFILE) {
            Ok(code) => code,
            Err(e) => return (false, format!("does not compile: {e}")),
        };
        match compute_pipeline(self.gpu.device(), &self.root, &code) {
            Ok(_) => (true, format!("made from {} bytes", code.len())),
            Err(e) => (false, format!("REFUSED from {} bytes: {e}", code.len())),
        }
    }
}

/// The rig, or returns from the test (skipped) when there is no
/// hardware adapter or no DXC.
macro_rules! rig {
    () => {{
        let dxc = require_dxc!(dxc::loaded());
        let gpu = require_gpu!(Adapter::enumerate(AdapterKind::Hardware, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
        let root = compute_root_signature(gpu.device(), COMPUTE_REGIONS_FIRST, false).unwrap();
        Rig { gpu, root, dxc }
    }};
}

#[test]
#[ignore = "hardware: the gate of §12.4 step 36, on a file of the local work folder"]
fn the_work_folder_sample_gets_a_pipeline() {
    let switches = switches_for_tests();
    let Some(work) = switches.text("ANACONDA_WORK").filter(|w| !w.is_empty()) else {
        eprintln!("ANACONDA_WORK not set: no gate file");
        return;
    };
    let path = std::path::Path::new(work).join(GATE_FILE);
    let Ok(hlsl) = std::fs::read_to_string(&path) else {
        eprintln!("{} absent: nothing to try", path.display());
        return;
    };
    let rig = rig!();
    let (made, line) = rig.try_entry(&hlsl);
    eprintln!("gate: {line}");
    assert!(made, "the gate failed: {line}");
}

#[test]
#[ignore = "hardware: the probe of §12.4 step 36"]
fn constant_arrays_of_each_size_get_a_pipeline_or_not() {
    let rig = rig!();
    let pair = |n| Table::Static("uint2", n);
    let single = |n| Table::Static("uint", n);
    let mut cases: Vec<Vec<Table>> = [4_096, 6_828, 8_192, 10_240]
        .into_iter()
        .map(|n| vec![pair(n)])
        .collect();
    cases.extend([16_000, 16_384, 16_385, 32_768].map(|n| vec![single(n)]));
    // A uint2 and a uint array together, in round sizes near the
    // largest pattern a driver made.
    cases.push(vec![pair(2_700), single(10_000)]);
    // Each under 64 KiB, together over it: per array or in total.
    cases.push(vec![pair(6_000), pair(6_000)]);
    for tables in &cases {
        let (_, line) = rig.try_entry(&probe(tables));
        eprintln!("{}: {line}", described(tables));
    }
    let buffer = [Table::Buffer(BUFFER_ROWS)];
    let (made, line) = rig.try_entry(&probe(&buffer));
    eprintln!("{}: {line}", described(&buffer));
    assert!(made, "a table in a buffer must be made: {line}");
}

/// One table of a probe entry.
#[derive(Clone, Copy)]
enum Table {
    /// A `static const` array of this element type and length.
    Static(&'static str, usize),
    /// A `StructuredBuffer<uint2>` at [`SHAPE_ROWS_REGISTER`], read as the
    /// shape rows are, of this many elements (the buffer is not bound).
    Buffer(usize),
}

/// The bytes of an element of `ty`.
fn element_bytes(ty: &str) -> usize {
    if ty == "uint2" {
        8
    } else {
        4
    }
}

/// The probe's line for `tables`: each table's type, length and bytes.
fn described(tables: &[Table]) -> String {
    let each: Vec<String> = tables
        .iter()
        .map(|table| match table {
            Table::Static(ty, n) => format!("static {ty}[{n}] {} B", n * element_bytes(ty)),
            Table::Buffer(n) => format!("buffer uint2[{n}] {} B", n * element_bytes("uint2")),
        })
        .collect();
    let total: usize = tables
        .iter()
        .map(|table| match table {
            Table::Static(ty, n) => n * element_bytes(ty),
            Table::Buffer(_) => 0,
        })
        .sum();
    format!("{} ({total} static B)", each.join(" + "))
}

/// A compute entry that reads each of `tables` at an index it loads at
/// run time and stores the sum, so no table is folded away.
fn probe(tables: &[Table]) -> String {
    let mut text = String::from("RWByteAddressBuffer waves : register(u0);\n");
    let mut reads = Vec::new();
    for (n, table) in tables.iter().enumerate() {
        match *table {
            Table::Static(ty, len) => {
                let _ = write!(text, "static const {ty} table{n}[{len}] = {{ ");
                for i in 0..len {
                    let value = (i as u32).wrapping_mul(SPREAD);
                    let comma = if i + 1 == len { "" } else { ", " };
                    match ty {
                        "uint2" => {
                            let _ = write!(text, "uint2({value}u, {}u){comma}", !value);
                        }
                        _ => {
                            let _ = write!(text, "{value}u{comma}");
                        }
                    }
                }
                text += " };\n";
                let read = format!("table{n}[index % {len}u]");
                reads.push(match ty {
                    "uint2" => format!("{read}.x + {read}.y"),
                    _ => read,
                });
            }
            Table::Buffer(len) => {
                let _ = writeln!(
                    text,
                    "StructuredBuffer<uint2> table{n} : register(t{SHAPE_ROWS_REGISTER});"
                );
                reads.push(format!("table{n}[index % {len}u].x"));
            }
        }
    }
    let _ = writeln!(
        text,
        "[numthreads(1, 1, 1)] void {ENTRY}()\n{{\nuint index = waves.Load(0);\nwaves.Store(4, {});\n}}",
        reads.join(" + ")
    );
    text
}
