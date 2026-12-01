//! Running LLVM llvm-mc from the cross-check tests.
//!
//! The tests skip, with a printed note, when llvm-mc is not on PATH, unless
//! `ANACONDA_REQUIRE_LLVM=1`, when they fail. Every binary they compare is
//! made here at test time; none is checked in.
//!
//! Disassembly is batched: llvm-mc reads its input as one byte stream and,
//! after an invalid encoding, warns with the input line and resynchronises
//! four bytes on. So each probe sits on its own line, followed by a line of
//! filler `s_nop 0` words and a numbered marker `s_movk_i32 s97, <index>`.
//! A probe is valid when llvm-mc does not warn on its line and prints one
//! instruction and then only fillers before the next marker. (The same
//! protocol as tools/rdna-tables/llvm_mc.py.)

#![allow(dead_code)]

use anaconda_rdna::{decode_wave, Wave};
use std::io::Write;
use std::process::{Command, Stdio};

const TRIPLE: &str = "-triple=amdgcn";
const CPU: &str = "-mcpu=gfx1030";
const FILLER: u32 = 0xbf80_0000;
const FILLER_TEXT: &str = "s_nop 0";
const FILLERS_PER_PROBE: usize = 3;
const MARKER_SDST: u32 = 97;
const MARKER_BASE: u32 = 0xb000_0000 | MARKER_SDST << 16;
const MARKER_PREFIX: &str = "s_movk_i32 s97, ";
/// The marker index is a 16-bit immediate.
const PROBES_PER_RUN: usize = 1 << 15;
/// Names tried for the llvm-mc binary, in order.
const LLVM_MC_NAMES: &[&str] = &["llvm-mc", "llvm-mc-18"];

/// The llvm-mc binary, or `None` after printing why the test is skipped.
/// Panics when it is missing and `ANACONDA_REQUIRE_LLVM=1`.
pub fn llvm_mc() -> Option<&'static str> {
    let switches = anaconda_switch::Switches::from_env().unwrap_or_else(|e| panic!("{e}"));
    for name in LLVM_MC_NAMES {
        let found = Command::new(name)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if found {
            return Some(name);
        }
    }
    if switches.flag("ANACONDA_REQUIRE_LLVM") {
        panic!("ANACONDA_REQUIRE_LLVM=1 but llvm-mc is not on PATH");
    }
    eprintln!("skipped: llvm-mc is not on PATH (set ANACONDA_REQUIRE_LLVM=1 to fail instead)");
    None
}

fn wave_attr(wave: Wave) -> &'static str {
    match wave {
        Wave::Wave32 => "-mattr=+wavefrontsize32",
        Wave::Wave64 => "-mattr=+wavefrontsize64",
    }
}

/// What one llvm-mc run printed, and whether it crashed.
struct RunOutput {
    stdout: String,
    stderr: String,
    crashed: bool,
}

/// What llvm-mc prints when it crashes (on every platform, before it dies).
const CRASH_BANNER: &str = "PLEASE submit a bug report";

fn run(llvm: &str, args: &[&str], input: &str) -> RunOutput {
    let mut child = Command::new(llvm)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot start {llvm}: {e}"));
    let mut stdin = child.stdin.take().expect("piped stdin");
    let input = input.to_owned();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let out = child.wait_with_output().expect("llvm-mc output");
    // A crash can close stdin before all input is written; the crash, not
    // the broken pipe, is what is reported.
    let written = writer.join().expect("writer thread");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    // Killed by a signal (no exit code), or llvm-mc's own crash banner.
    let crashed = out.status.code().is_none() || stderr.contains(CRASH_BANNER);
    if !crashed {
        written.expect("write to llvm-mc");
    }
    RunOutput {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr,
        crashed,
    }
}

fn hex_line(words: &[u32]) -> String {
    let bytes: Vec<String> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .map(|b| format!("0x{b:02x}"))
        .collect();
    bytes.join(",")
}

/// What llvm-mc made of one probe it decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Disassembly {
    pub text: String,
    pub dwords: usize,
}

/// llvm-mc's answer for one probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Decoded(Disassembly),
    Refused,
    /// llvm-mc crashed on this probe; it says nothing about the encoding.
    Crashed,
}

/// Disassembles each probe.
pub fn disassemble(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Vec<Answer> {
    probes
        .chunks(PROBES_PER_RUN)
        .flat_map(|chunk| disassemble_or_bisect(llvm, chunk, wave))
        .collect()
}

/// [`disassemble_chunk`], halving the chunk until the probe llvm-mc crashes
/// on is alone: a crash ends llvm-mc's output, so every probe after it
/// would otherwise read as refused.
fn disassemble_or_bisect(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Vec<Answer> {
    if let Some(answers) = disassemble_chunk(llvm, probes, wave) {
        return answers;
    }
    if probes.len() == 1 {
        return vec![Answer::Crashed];
    }
    let (left, right) = probes.split_at(probes.len() / 2);
    let mut answers = disassemble_or_bisect(llvm, left, wave);
    answers.extend(disassemble_or_bisect(llvm, right, wave));
    answers
}

/// The answers for one llvm-mc run, or `None` when llvm-mc crashed.
fn disassemble_chunk(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Option<Vec<Answer>> {
    let mut input = String::new();
    for (i, words) in probes.iter().enumerate() {
        let index = u32::try_from(i).expect("chunk index fits a marker");
        let mut tail = vec![FILLER; FILLERS_PER_PROBE];
        tail.push(MARKER_BASE | index);
        input.push_str(&hex_line(words));
        input.push('\n');
        input.push_str(&hex_line(&tail));
        input.push('\n');
    }
    let out = run(
        llvm,
        &[TRIPLE, CPU, wave_attr(wave), "--disassemble"],
        &input,
    );
    if out.crashed {
        return None;
    }
    let warned: std::collections::HashSet<usize> = out
        .stderr
        .lines()
        .filter(|l| l.contains("warning:"))
        .filter_map(|l| l.strip_prefix("<stdin>:")?.split(':').next()?.parse().ok())
        .collect();
    let mut blocks: Vec<Vec<String>> = vec![Vec::new(); probes.len()];
    let mut current = 0usize;
    for line in out.stdout.lines() {
        let text = line.trim();
        if text.is_empty() || text.starts_with('.') {
            continue;
        }
        if let Some(index) = text.strip_prefix(MARKER_PREFIX) {
            let index = parse_int(index).expect("marker index");
            current = index as usize + 1;
            continue;
        }
        if let Some(block) = blocks.get_mut(current) {
            block.push(text.to_string());
        }
    }
    let answers = probes
        .iter()
        .zip(blocks)
        .enumerate()
        .map(|(i, (words, block))| {
            let probe_line = 2 * i + 1;
            let Some(fillers_left) = block.len().checked_sub(1) else {
                return Answer::Refused;
            };
            if warned.contains(&probe_line)
                || fillers_left > FILLERS_PER_PROBE
                || block[1..].iter().any(|t| t != FILLER_TEXT)
            {
                return Answer::Refused;
            }
            Answer::Decoded(Disassembly {
                text: block[0].clone(),
                dwords: words.len() + FILLERS_PER_PROBE - fillers_left,
            })
        })
        .collect();
    Some(answers)
}

/// A probe followed by the fillers llvm-mc saw after it.
pub fn with_fillers(words: &[u32]) -> Vec<u32> {
    let mut stream = words.to_vec();
    stream.extend([FILLER; FILLERS_PER_PROBE]);
    stream
}

fn parse_int(text: &str) -> Option<u32> {
    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// One assembled line: the source and its words.
#[derive(Clone, Debug)]
pub struct Assembled {
    pub source: String,
    pub words: Vec<u32>,
}

/// Assembles `lines` one by one; panics on any line llvm-mc refuses, so the
/// corpus cannot shrink silently.
pub fn assemble(llvm: &str, lines: &[&str], wave: Wave) -> Vec<Assembled> {
    let input = lines.join("\n") + "\n";
    let out = run(
        llvm,
        &[TRIPLE, CPU, wave_attr(wave), "-show-encoding"],
        &input,
    );
    assert!(
        !out.crashed,
        "llvm-mc crashed on the corpus:\n{}",
        out.stderr
    );
    assert!(
        !out.stderr.contains("error"),
        "llvm-mc refused part of the corpus:\n{}",
        out.stderr
    );
    let encoded: Vec<Vec<u32>> = out
        .stdout
        .lines()
        .filter_map(|l| l.split("encoding: [").nth(1))
        .map(|bytes| {
            let bytes: Vec<u8> = bytes
                .trim_end_matches(']')
                .split(',')
                .map(|b| u8::from_str_radix(b.trim().trim_start_matches("0x"), 16).unwrap())
                .collect();
            bytes
                .chunks(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        })
        .collect();
    assert_eq!(
        encoded.len(),
        lines.len(),
        "llvm-mc encoded {} of {} corpus lines",
        encoded.len(),
        lines.len()
    );
    lines
        .iter()
        .zip(encoded)
        .map(|(source, words)| Assembled {
            source: source.to_string(),
            words,
        })
        .collect()
}

/// Text compared between llvm-mc and our disassembly: whitespace collapsed.
pub fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// llvm-mc marks operands it would not accept in assembly with a comment
/// (`/*Invalid immediate*/`, `/* Invalid dpp_ctrl value */`).
fn llvm_flags_invalid(text: &str) -> bool {
    text.contains("/*")
}

/// For each line, `None` when llvm-mc assembles it, else its error.
pub fn assembly_errors(llvm: &str, lines: &[String], wave: Wave) -> Vec<Option<String>> {
    if lines.is_empty() {
        return Vec::new();
    }
    let out = run(
        llvm,
        &[TRIPLE, CPU, wave_attr(wave)],
        &(lines.join("\n") + "\n"),
    );
    assert!(
        !out.crashed,
        "llvm-mc crashed assembling our text:\n{}",
        out.stderr
    );
    let mut errors = vec![None; lines.len()];
    for line in out.stderr.lines() {
        let Some(rest) = line.strip_prefix("<stdin>:") else {
            continue;
        };
        let mut parts = rest.splitn(3, ':');
        let number: Option<usize> = parts.next().and_then(|n| n.parse().ok());
        let message = parts.nth(1).unwrap_or("").trim();
        if let (Some(number), Some(text)) = (number, message.strip_prefix("error: ")) {
            if let Some(slot) = errors.get_mut(number - 1) {
                slot.get_or_insert_with(|| text.to_string());
            }
        }
    }
    errors
}

/// A rule llvm-mc's assembler applies and its disassembler does not: the
/// disassembler prints text that breaks it for a word it decodes cleanly
/// (`proof`). A word only we decode whose text breaks such a rule is not a
/// disagreement about the encoding. Each rule's proof is checked by
/// `llvm_fuzz::assembler_only_rules_hold`.
pub struct AssemblerOnlyRule {
    /// The assembler's error message.
    pub error: &'static str,
    /// Which of our texts the rule covers.
    pub applies: fn(&str) -> bool,
    /// A word llvm-mc disassembles, unflagged, to text the assembler refuses
    /// with `error`.
    pub proof: &'static [u32],
}

fn any_text(_: &str) -> bool {
    true
}

// Read-only source registers llvm-mc decodes in operands its assembler
// will not take them in (each with a proof below).

fn names_aperture(text: &str) -> bool {
    text.contains("src_shared_") || text.contains("src_private_")
}

fn names_pops_exiting_wave_id(text: &str) -> bool {
    text.contains("src_pops_exiting_wave_id")
}

fn names_condition_source(text: &str) -> bool {
    ["src_vccz", "src_execz", "src_scc"]
        .iter()
        .any(|name| text.contains(name))
}

fn names_null(text: &str) -> bool {
    text.split([' ', ',']).any(|token| token == "null")
}

/// The assembler's own rules that llvm-mc's disassembler does not check.
pub const ASSEMBLER_ONLY_RULES: &[AssemblerOnlyRule] = &[
    // v_cndmask_b32_e64 v128, s0, s4, s2
    AssemblerOnlyRule {
        error: "invalid operand (violates constant bus restrictions)",
        applies: any_text,
        proof: &[0xd501_0080, 0x0008_0800],
    },
    // flat_load_dword v1, v[0:1] offset:2048
    AssemblerOnlyRule {
        error: "expected a 11-bit unsigned offset",
        applies: any_text,
        proof: &[0xdc30_0800, 0x017d_0000],
    },
    // image_atomic_swap v1, v0, s[0:7] dim:SQ_RSRC_IMG_1D
    AssemblerOnlyRule {
        error: "invalid atomic image dmask",
        applies: any_text,
        proof: &[0xf03c_0000, 0x0000_0100],
    },
    // buffer_store_format_x v[173:174], off, s[8:11], 53 tfe
    AssemblerOnlyRule {
        error: "TFE modifier has no meaning for store instructions",
        applies: any_text,
        proof: &[0xe010_0000, 0xb5a2_ad2d],
    },
    // image_atomic_cmpswap v[0:1], v70, s[24:31] dmask:0x2 dim:SQ_RSRC_IMG_1D glc
    AssemblerOnlyRule {
        error: "image data size does not match dmask and tfe",
        applies: any_text,
        proof: &[0xf040_2200, 0x0006_0046],
    },
    // image_load v129, [v32, v1, v8, v1], s[0:7] dmask:0xa dim:SQ_RSRC_IMG_1D
    AssemblerOnlyRule {
        error: "image data size does not match dmask, d16 and tfe",
        applies: any_text,
        proof: &[0xf000_0a02, 0x2000_8120, 0x9001_0801],
    },
    // image_load_pck v1, [v0, v0, v170, v20], s[0:7] dim:SQ_RSRC_IMG_1D
    AssemblerOnlyRule {
        error: "image address size does not match dim and a16",
        applies: any_text,
        proof: &[0xf008_0002, 0x0000_0100, 0x3014_aa00],
    },
    // image_msaa_load v124, v201, s[12:19] dim:SQ_RSRC_IMG_1D slc d16
    AssemblerOnlyRule {
        error: "invalid dim; must be MSAA type",
        applies: any_text,
        proof: &[0xf200_0001, 0x8003_7cc9],
    },
    // image_gather4_c_lz v[246:247], v[0:1], ttmp[4:11], s[32:35] dim:SQ_RSRC_IMG_1D d16
    AssemblerOnlyRule {
        error: "invalid image_gather dmask: only one bit must be set",
        applies: any_text,
        proof: &[0xf13c_0000, 0x8d1c_f600],
    },
    // v_interp_mov_f32_e64 v0, invalid_param_32, attr0.z
    AssemblerOnlyRule {
        error: "invalid interpolation slot",
        applies: any_text,
        proof: &[0xd602_0000, 0x0000_4080],
    },
    // v_interp_mov_f32_e64 v0, p10, attr36.x
    AssemblerOnlyRule {
        error: "out of bounds interpolation attribute number",
        applies: any_text,
        proof: &[0xd602_2000, 0x0000_0024],
    },
    // v_min3_u32 v4, s24, src_lds_direct, 6
    AssemblerOnlyRule {
        error: "lds_direct may be used as src0 only",
        applies: any_text,
        proof: &[0xd553_0004, 0x0219_fc18],
    },
    // v_lshlrev_b32_e64 v8, src_lds_direct, s67
    AssemblerOnlyRule {
        error: "lds_direct cannot be used with this instruction",
        applies: any_text,
        proof: &[0xd51a_0008, 0x0000_86fe],
    },
    // v_med3_u16 v0, v0, 0x3c00, 0x3118: two inline constants that print
    // as hex for a 16-bit integer operand.
    AssemblerOnlyRule {
        error: "only one unique literal operand is allowed",
        applies: any_text,
        proof: &[0xd759_0000, 0x03e1_e500],
    },
    // v_mqsad_u32_u8 v[80:83], s[46:47], v58, src_shared_base
    AssemblerOnlyRule {
        error: "invalid operand for instruction",
        applies: names_aperture,
        proof: &[0xd575_0050, 0x03ae_742e],
    },
    // v_mqsad_u32_u8 v[128:131], v[1:2], 1, src_pops_exiting_wave_id
    AssemblerOnlyRule {
        error: "invalid operand for instruction",
        applies: names_pops_exiting_wave_id,
        proof: &[0xd575_0080, 0x03bd_0301],
    },
    // v_mqsad_u32_u8 v[128:131], v[1:2], 1, src_scc
    AssemblerOnlyRule {
        error: "invalid operand for instruction",
        applies: names_condition_source,
        proof: &[0xd575_0080, 0x03f5_0301],
    },
    // v_movrels_b32_e64 v1, null
    AssemblerOnlyRule {
        error: "invalid operand for instruction",
        applies: names_null,
        proof: &[0xd5c3_0001, 0x0000_007d],
    },
];

/// Whether an assembler-only rule explains `error` for our `text`.
fn assembler_only(error: &str, text: &str) -> bool {
    ASSEMBLER_ONLY_RULES
        .iter()
        .any(|r| r.error == error && (r.applies)(text))
}

/// How our decoding of a probe compares with llvm-mc's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Same text and size.
    Matched,
    /// Both refuse it (llvm-mc may decode it with an operand it flags as
    /// invalid).
    Refused,
    /// llvm-mc crashed on it, so it says nothing.
    LlvmCrashed,
    /// llvm-mc refuses the word, and we decode it to text llvm-mc assembles:
    /// bits in a field the instruction does not use, which llvm-mc checks
    /// and we ignore.
    StrayBits,
    /// llvm-mc refuses the word, and we decode it to text its assembler
    /// refuses only by one of [`ASSEMBLER_ONLY_RULES`].
    AssemblerOnly,
    /// A disagreement, described.
    Differs(String),
}

/// Decodes every probe with llvm-mc and with us, and compares.
///
/// llvm-mc's clean text must be ours exactly. Text it flags as invalid must
/// be ours exactly or refused by us. A word only we decode must print text
/// llvm-mc's assembler accepts, or refuses only by one of
/// [`ASSEMBLER_ONLY_RULES`]; anything else means we name an operand or form
/// llvm-mc does not have.
pub fn cross_check(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Vec<Outcome> {
    let answers = disassemble(llvm, probes, wave);
    let mut outcomes = Vec::with_capacity(probes.len());
    let mut ours_only = Vec::new();
    for (i, (words, answer)) in probes.iter().zip(answers).enumerate() {
        let hex: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
        let hex = hex.join(" ");
        // llvm-mc saw the probe followed by fillers; a literal comes from them.
        let ours = decode_wave(&with_fillers(words), 0, wave)
            .map(|(inst, len)| (normalize(&inst.to_string()), len));
        let outcome = match (answer, ours) {
            (Answer::Crashed, _) => Outcome::LlvmCrashed,
            (Answer::Refused, Ok((text, len))) if len == words.len() => {
                ours_only.push((i, hex, text));
                Outcome::StrayBits
            }
            (Answer::Refused, _) => Outcome::Refused,
            (Answer::Decoded(d), Err(_)) if llvm_flags_invalid(&d.text) => Outcome::Refused,
            (Answer::Decoded(d), Ok((text, len)))
                if normalize(&d.text) == text && len == d.dwords =>
            {
                Outcome::Matched
            }
            (Answer::Decoded(d), Ok((text, len))) => Outcome::Differs(format!(
                "[{hex}] llvm: {} ({} dw) | ours: {text} ({len} dw)",
                normalize(&d.text),
                d.dwords
            )),
            (Answer::Decoded(d), Err(e)) => {
                Outcome::Differs(format!("[{hex}] llvm: {} | ours: {e}", normalize(&d.text)))
            }
        };
        outcomes.push(outcome);
    }
    let texts: Vec<String> = ours_only.iter().map(|(_, _, t)| t.clone()).collect();
    for ((i, hex, text), error) in ours_only
        .into_iter()
        .zip(assembly_errors(llvm, &texts, wave))
    {
        if let Some(error) = error {
            if assembler_only(&error, &text) {
                outcomes[i] = Outcome::AssemblerOnly;
                continue;
            }
            outcomes[i] = Outcome::Differs(format!(
                "[{hex}] llvm: refused | ours: {text} (llvm-mc's assembler: {error})"
            ));
        }
    }
    outcomes
}
