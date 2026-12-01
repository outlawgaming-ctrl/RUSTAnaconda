//! Every value of the fields with their own syntax, decoded by us and by
//! llvm-mc: `s_waitcnt`, `s_sendmsg`, `s_waitcnt_depctr` and `hwreg`
//! immediates, `ds_swizzle_b32` offsets, DPP16 controls, buffer formats and
//! export targets, plus one opcode of each plain immediate style.

mod common;

use anaconda_rdna::layout::{buffer, dpp16, ds, exp, mtbuf, sop, sopk, sopp, vop, vop1, Bits};
use anaconda_rdna::{table, Encoding, Wave};

/// All values of a 16-bit immediate.
const IMM16_VALUES: u32 = 1 << sop::SIMM16.width;
/// All DPP16 control values.
const DPP_CTRL_VALUES: u32 = 1 << dpp16::CTRL.width;
/// All MTBUF format values.
const BUFFER_FORMAT_VALUES: u32 = 1 << mtbuf::FORMAT.width;
/// All export targets.
const EXPORT_TARGET_VALUES: u32 = 1 << exp::TARGET.width;

/// Second dwords naming small registers (v1, v2, ...), so every probe is
/// valid apart from the field under test.
const DS_REGISTERS: u32 = ds::VDST.put(ds::ADDR.put(0, 2), 1);
const MTBUF_REGISTERS: u32 = buffer::VDATA.put(0, 1);
const EXPORT_SOURCES: u32 = exp::vsrc(3).put(exp::vsrc(2).put(exp::vsrc(1).put(0, 1), 2), 3);
/// DPP16 dword with src0 v1, and full row and bank masks.
const DPP16_BASE: u32 = dpp16::SRC0.put(0, 1) | dpp16::BANK_MASK.mask() | dpp16::ROW_MASK.mask();

/// `word` with each `(field, value)` written in.
fn with(word: u32, fields: &[(Bits, u32)]) -> u32 {
    fields.iter().fold(word, |w, (f, v)| f.put(w, *v))
}

/// Every combination of the one-bit `flags`, each as the word bits it sets.
fn flag_sets(flags: &[Bits]) -> Vec<u32> {
    (0..1u32 << flags.len())
        .map(|set| {
            flags
                .iter()
                .enumerate()
                .filter(|(i, _)| set & (1 << i) != 0)
                .fold(0, |w, (_, f)| w | f.mask())
        })
        .collect()
}

fn opcode(encoding: Encoding, name: &str) -> u32 {
    table::opcodes(encoding)
        .iter()
        .find(|i| i.name == name)
        .map(|i| u32::from(i.op))
        .unwrap_or_else(|| panic!("{name} is not in the {encoding} table"))
}

fn sopp(name: &str, imm: u32) -> Vec<u32> {
    vec![with(
        sopp::PREFIX.put(0),
        &[
            (sopp::OPCODE, opcode(Encoding::Sopp, name)),
            (sop::SIMM16, imm),
        ],
    )]
}

fn sopk(name: &str, sdst: u32, imm: u32) -> Vec<u32> {
    vec![with(
        sopk::PREFIX.put(0),
        &[
            (sopk::OPCODE, opcode(Encoding::Sopk, name)),
            (sop::SDST, sdst),
            (sop::SIMM16, imm),
        ],
    )]
}

/// Checks every probe with [`common::cross_check`]; returns how many
/// llvm-mc and we both decoded.
fn check(what: &str, probes: Vec<Vec<u32>>) -> usize {
    let Some(llvm) = common::llvm_mc() else {
        return 0;
    };
    let outcomes = common::cross_check(llvm, &probes, Wave::Wave32);
    let matched = outcomes
        .iter()
        .filter(|o| **o == common::Outcome::Matched)
        .count();
    let mismatches: Vec<&String> = outcomes
        .iter()
        .filter_map(|o| match o {
            common::Outcome::Differs(m) => Some(m),
            _ => None,
        })
        .collect();
    const SHOWN: usize = 40;
    assert!(
        mismatches.is_empty(),
        "{what}: {} of {} values differ from llvm-mc; first {SHOWN}:\n{}",
        mismatches.len(),
        probes.len(),
        mismatches
            .iter()
            .take(SHOWN)
            .map(|m| m.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
    eprintln!("{what}: {matched} values decoded by both, none differ");
    matched
}

#[test]
fn waitcnt_values() {
    check(
        "s_waitcnt",
        (0..IMM16_VALUES).map(|v| sopp("s_waitcnt", v)).collect(),
    );
}

#[test]
fn sendmsg_values() {
    check(
        "s_sendmsg",
        (0..IMM16_VALUES).map(|v| sopp("s_sendmsg", v)).collect(),
    );
}

#[test]
fn depctr_values() {
    check(
        "s_waitcnt_depctr",
        (0..IMM16_VALUES)
            .map(|v| sopp("s_waitcnt_depctr", v))
            .collect(),
    );
}

#[test]
fn hwreg_values() {
    check(
        "s_getreg_b32",
        (0..IMM16_VALUES)
            .map(|v| sopk("s_getreg_b32", 0, v))
            .collect(),
    );
}

#[test]
fn plain_immediate_values() {
    // One opcode of each number style: Small, Hex, Branch and signed.
    for (name, encoding) in [
        ("s_nop", Encoding::Sopp),
        ("s_setprio", Encoding::Sopp),
        ("s_branch", Encoding::Sopp),
        ("s_movk_i32", Encoding::Sopk),
    ] {
        let probes = (0..IMM16_VALUES)
            .map(|v| match encoding {
                Encoding::Sopk => sopk(name, 0, v),
                _ => sopp(name, v),
            })
            .collect();
        check(name, probes);
    }
}

#[test]
fn swizzle_values() {
    let op = opcode(Encoding::Ds, "ds_swizzle_b32");
    let probes = (0..IMM16_VALUES)
        .map(|v| {
            let offset = [(ds::OFFSET0, v), (ds::OFFSET1, v >> ds::OFFSET0.width)];
            vec![
                with(ds::PREFIX.put(ds::OPCODE.put(0, op)), &offset),
                DS_REGISTERS,
            ]
        })
        .collect();
    check("ds_swizzle_b32", probes);
}

#[test]
fn dpp_control_values() {
    let op = opcode(Encoding::Vop1, "v_mov_b32_e32");
    let mut probes = Vec::new();
    for ctrl in 0..DPP_CTRL_VALUES {
        for flags in flag_sets(&[dpp16::BOUND_CTRL, dpp16::FI]) {
            let dpp = dpp16::CTRL.put(DPP16_BASE, ctrl) | flags;
            let src0 = u32::from(vop::SRC0_DPP16);
            let vop1 = with(
                vop1::PREFIX.put(0),
                &[(vop1::OPCODE, op), (vop::SRC0, src0)],
            );
            probes.push(vec![vop1, dpp]);
        }
    }
    check("DPP16 controls", probes);
}

#[test]
fn buffer_format_values() {
    let op = opcode(Encoding::Mtbuf, "tbuffer_load_format_x");
    let probes = (0..BUFFER_FORMAT_VALUES)
        .map(|f| {
            let fields = [(mtbuf::FORMAT, f), (mtbuf::OPCODE_LOW, op)];
            vec![with(mtbuf::PREFIX.put(0), &fields), MTBUF_REGISTERS]
        })
        .collect();
    check("MTBUF formats", probes);
}

#[test]
fn export_target_values() {
    let mut probes = Vec::new();
    for target in 0..EXPORT_TARGET_VALUES {
        for flags in flag_sets(&[exp::COMPR, exp::DONE, exp::VM]) {
            let w0 = exp::TARGET.put(exp::PREFIX.put(0), target) | exp::ENABLE.mask() | flags;
            probes.push(vec![w0, EXPORT_SOURCES]);
        }
    }
    check("export targets", probes);
}
