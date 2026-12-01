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

use anaconda_rdna::Wave;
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

fn run(llvm: &str, args: &[&str], input: &str) -> (String, String) {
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
    writer
        .join()
        .expect("writer thread")
        .expect("write to llvm-mc");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn hex_line(words: &[u32]) -> String {
    let bytes: Vec<String> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .map(|b| format!("0x{b:02x}"))
        .collect();
    bytes.join(",")
}

/// What llvm-mc made of one probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Disassembly {
    pub text: String,
    pub dwords: usize,
}

/// Disassembles each probe. `None` where llvm-mc refuses it.
pub fn disassemble(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Vec<Option<Disassembly>> {
    probes
        .chunks(PROBES_PER_RUN)
        .flat_map(|chunk| disassemble_chunk(llvm, chunk, wave))
        .collect()
}

fn disassemble_chunk(llvm: &str, probes: &[Vec<u32>], wave: Wave) -> Vec<Option<Disassembly>> {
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
    let (stdout, stderr) = run(
        llvm,
        &[TRIPLE, CPU, wave_attr(wave), "--disassemble"],
        &input,
    );
    let warned: std::collections::HashSet<usize> = stderr
        .lines()
        .filter(|l| l.contains("warning:"))
        .filter_map(|l| l.strip_prefix("<stdin>:")?.split(':').next()?.parse().ok())
        .collect();
    let mut blocks: Vec<Vec<String>> = vec![Vec::new(); probes.len()];
    let mut current = 0usize;
    for line in stdout.lines() {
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
    probes
        .iter()
        .zip(blocks)
        .enumerate()
        .map(|(i, (words, block))| {
            let probe_line = 2 * i + 1;
            let fillers_left = block.len().checked_sub(1)?;
            if warned.contains(&probe_line)
                || fillers_left > FILLERS_PER_PROBE
                || block[1..].iter().any(|t| t != FILLER_TEXT)
            {
                return None;
            }
            Some(Disassembly {
                text: block[0].clone(),
                dwords: words.len() + FILLERS_PER_PROBE - fillers_left,
            })
        })
        .collect()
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
    let (stdout, stderr) = run(
        llvm,
        &[TRIPLE, CPU, wave_attr(wave), "-show-encoding"],
        &input,
    );
    assert!(
        !stderr.contains("error"),
        "llvm-mc refused part of the corpus:\n{stderr}"
    );
    let encoded: Vec<Vec<u32>> = stdout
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

/// llvm-mc marks operands it would not assemble with a comment; such probes
/// show llvm-mc's own limits, not the encoding, and are not compared.
pub fn llvm_flags_invalid(text: &str) -> bool {
    text.contains("/*")
}
