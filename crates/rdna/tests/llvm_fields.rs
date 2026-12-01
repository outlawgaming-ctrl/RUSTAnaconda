//! Every value of the fields with their own syntax, decoded by us and by
//! llvm-mc: `s_waitcnt`, `s_sendmsg`, `s_waitcnt_depctr` and `hwreg`
//! immediates, `ds_swizzle_b32` offsets, DPP16 controls, buffer formats and
//! export targets, plus one opcode of each plain immediate style.

mod common;

use anaconda_rdna::{decode_wave, table, Encoding, Wave};

/// All values of a 16-bit immediate.
const IMM16_VALUES: u32 = 1 << 16;
/// All DPP16 control values.
const DPP_CTRL_VALUES: u32 = 1 << 9;
/// All MTBUF format values.
const BUFFER_FORMAT_VALUES: u32 = 1 << 7;
/// All export targets.
const EXPORT_TARGET_VALUES: u32 = 1 << 6;

// Encoding prefixes (the fixed high bits of each encoding).
const SOPP_PREFIX: u32 = 0xbf80_0000;
const SOPK_PREFIX: u32 = 0xb000_0000;
const DS_PREFIX: u32 = 0xd800_0000;
const VOP1_PREFIX: u32 = 0x7e00_0000;
const MTBUF_PREFIX: u32 = 0xe800_0000;
const EXP_PREFIX: u32 = 0xf800_0000;
/// The src0 code asking for a DPP16 dword.
const SRC_DPP16: u32 = 250;
/// Second dwords naming small registers (v1, v2, ...), so every probe is
/// valid apart from the field under test.
const DS_REGISTERS: u32 = 0x0100_0002;
const MTBUF_REGISTERS: u32 = 0x0000_0100;
const EXPORT_SOURCES: u32 = 0x0302_0100;
/// DPP16 dword with src0 v1, and full row and bank masks.
const DPP16_BASE: u32 = 1 | 0xff00_0000;
/// Export enable mask: all four sources.
const EXPORT_ALL_SOURCES: u32 = 0xf;

fn opcode(encoding: Encoding, name: &str) -> u32 {
    table::opcodes(encoding)
        .iter()
        .find(|i| i.name == name)
        .map(|i| u32::from(i.op))
        .unwrap_or_else(|| panic!("{name} is not in the {encoding} table"))
}

fn sopp(name: &str, imm: u32) -> Vec<u32> {
    vec![SOPP_PREFIX | opcode(Encoding::Sopp, name) << 16 | imm]
}

fn sopk(name: &str, sdst: u32, imm: u32) -> Vec<u32> {
    vec![SOPK_PREFIX | opcode(Encoding::Sopk, name) << 23 | sdst << 16 | imm]
}

/// Checks each probe that llvm-mc decodes against our text and size;
/// returns how many llvm-mc decoded.
fn check(what: &str, probes: Vec<Vec<u32>>) -> usize {
    let Some(llvm) = common::llvm_mc() else {
        return 0;
    };
    let answers = common::disassemble(llvm, &probes, Wave::Wave32);
    let mut valid = 0;
    let mut mismatches = Vec::new();
    for (words, answer) in probes.iter().zip(answers) {
        let Some(answer) = answer else { continue };
        if common::llvm_flags_invalid(&answer.text) {
            continue;
        }
        valid += 1;
        let ours = decode_wave(&common::with_fillers(words), 0, Wave::Wave32)
            .map(|(inst, len)| (common::normalize(&inst.to_string()), len));
        let theirs = (common::normalize(&answer.text), answer.dwords);
        if ours.as_ref() != Ok(&theirs) {
            mismatches.push(format!("{words:08x?}: llvm {theirs:?} | ours {ours:?}"));
        }
    }
    const SHOWN: usize = 40;
    assert!(
        mismatches.is_empty(),
        "{what}: {} of {valid} values differ from llvm-mc; first {SHOWN}:\n{}",
        mismatches.len(),
        mismatches[..mismatches.len().min(SHOWN)].join("\n")
    );
    eprintln!("{what}: {valid} values llvm-mc decodes, all matched");
    valid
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
        .map(|v| vec![DS_PREFIX | op << 18 | v, DS_REGISTERS])
        .collect();
    check("ds_swizzle_b32", probes);
}

#[test]
fn dpp_control_values() {
    let op = opcode(Encoding::Vop1, "v_mov_b32_e32");
    let mut probes = Vec::new();
    for ctrl in 0..DPP_CTRL_VALUES {
        for flags in 0..4u32 {
            // bound_ctrl and fi, with full row and bank masks.
            let dpp = DPP16_BASE | ctrl << 8 | flags << 18;
            probes.push(vec![VOP1_PREFIX | op << 9 | SRC_DPP16, dpp]);
        }
    }
    check("DPP16 controls", probes);
}

#[test]
fn buffer_format_values() {
    let op = opcode(Encoding::Mtbuf, "tbuffer_load_format_x");
    let probes = (0..BUFFER_FORMAT_VALUES)
        .map(|f| vec![MTBUF_PREFIX | f << 19 | op << 16, MTBUF_REGISTERS])
        .collect();
    check("MTBUF formats", probes);
}

#[test]
fn export_target_values() {
    let mut probes = Vec::new();
    for target in 0..EXPORT_TARGET_VALUES {
        for flags in 0..8u32 {
            // compr, done and vm.
            probes.push(vec![
                EXP_PREFIX | EXPORT_ALL_SOURCES | target << 4 | flags << 10,
                EXPORT_SOURCES,
            ]);
        }
    }
    check("export targets", probes);
}
