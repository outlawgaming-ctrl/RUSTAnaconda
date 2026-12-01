//! Random words of every encoding, decoded by us and by llvm-mc.
//!
//! For each opcode in our tables, and for opcode values outside them, the
//! other bits are filled from a fixed-seed generator and compared by
//! [`common::cross_check`]: llvm-mc's text must be ours, a word it flags as
//! invalid must be refused or printed the same, and a word only we decode
//! must print text llvm-mc assembles. An opcode llvm-mc accepts that our
//! tables lack shows up as a difference.

mod common;

use anaconda_rdna::{decode_wave, table, Encoding, Wave};
use std::collections::{BTreeMap, BTreeSet};

/// Probes per table opcode, and per encoding for opcodes outside the table.
const PROBES_PER_OPCODE: usize = 64;
const PROBES_OUTSIDE_TABLE: usize = 256;
const SEED: u64 = 0x5eed_0fa1_10ba_d000;

/// xorshift64*: small, deterministic, good enough to spread bits.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// Random bits, often sparse: llvm-mc refuses most words with stray bits
    /// in unused fields.
    fn bits(&mut self) -> u32 {
        match self.next() % 4 {
            0 => self.next(),
            1 => self.next() & self.next(),
            _ => self.next() & self.next() & self.next(),
        }
    }
}

fn put(word: u32, value: u32, shift: u32, width: u32) -> u32 {
    let mask = ((1u32 << width) - 1) << shift;
    (word & !mask) | ((value << shift) & mask)
}

/// Source codes that ask for an SDWA, DPP16 or DPP8 dword.
const EXTENSION_CODES: [u32; 4] = [249, 250, 233, 234];
const LITERAL_CODE: u32 = 255;

/// A random instruction of `encoding` with opcode `op`.
fn probe(encoding: Encoding, op: u32, rng: &mut Rng) -> Vec<u32> {
    let mut w: Vec<u32> = (0..6).map(|_| rng.bits()).collect();
    let src0_special = |rng: &mut Rng, word: u32| match rng.next() % 6 {
        0 => put(word, EXTENSION_CODES[(rng.next() % 4) as usize], 0, 9),
        1 => put(word, LITERAL_CODE, 0, 9),
        _ => word,
    };
    match encoding {
        Encoding::Sop2 => w[0] = put(put(w[0], 0b10, 30, 2), op, 23, 7),
        Encoding::Sopk => w[0] = put(put(w[0], 0b1011, 28, 4), op, 23, 5),
        Encoding::Sop1 => w[0] = put(put(w[0], 0x17d, 23, 9), op, 8, 8),
        Encoding::Sopc => w[0] = put(put(w[0], 0x17e, 23, 9), op, 16, 7),
        Encoding::Sopp => w[0] = put(put(w[0], 0x17f, 23, 9), op, 16, 7),
        Encoding::Smem => w[0] = put(put(w[0], 0b111101, 26, 6), op, 18, 8),
        Encoding::Vop2 => {
            w[0] = src0_special(rng, put(put(w[0], 0, 31, 1), op, 25, 6));
        }
        Encoding::Vop1 => w[0] = src0_special(rng, put(put(w[0], 0x3f, 25, 7), op, 9, 8)),
        Encoding::Vopc => w[0] = src0_special(rng, put(put(w[0], 0x3e, 25, 7), op, 17, 8)),
        Encoding::Vop3 => w[0] = put(put(w[0], 0b110101, 26, 6), op, 16, 10),
        Encoding::Vop3p => w[0] = put(put(w[0], 0xcc, 24, 8), op, 16, 7),
        Encoding::Vintrp => w[0] = put(put(w[0], 0b110010, 26, 6), op, 16, 2),
        Encoding::Ds => w[0] = put(put(w[0], 0b110110, 26, 6), op, 18, 8),
        Encoding::Mubuf => w[0] = put(put(w[0], 0b111000, 26, 6), op, 18, 8),
        Encoding::Mtbuf => {
            w[0] = put(put(w[0], 0b111010, 26, 6), op & 7, 16, 3);
            w[1] = put(w[1], op >> 3, 21, 1);
        }
        Encoding::Mimg => {
            w[0] = put(
                put(put(w[0], 0b111100, 26, 6), op & 0x7f, 18, 7),
                op >> 7,
                0,
                1,
            );
        }
        Encoding::Exp => w[0] = put(w[0], 0b111110, 26, 6),
        Encoding::Flat | Encoding::Scratch | Encoding::Global => {
            let seg = match encoding {
                Encoding::Flat => 0,
                Encoding::Scratch => 1,
                _ => 2,
            };
            w[0] = put(put(put(w[0], 0b110111, 26, 6), op, 18, 7), seg, 14, 2);
            if rng.next() % 2 == 0 {
                w[1] = put(w[1], 0x7d, 16, 7);
            }
        }
    }
    let len = match encoding {
        Encoding::Sop2 | Encoding::Sopk | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopp => 1,
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vintrp => 1,
        Encoding::Mimg => 2 + ((w[0] >> 1) & 3) as usize,
        _ => 2,
    };
    w.truncate(len);
    w
}

/// The opcode field's width, to pick values outside the table.
fn opcode_bits(encoding: Encoding) -> u32 {
    match encoding {
        Encoding::Sop2 | Encoding::Sopc | Encoding::Sopp | Encoding::Vop3p => 7,
        Encoding::Sopk => 5,
        Encoding::Vop2 => 6,
        Encoding::Vop3 => 10,
        Encoding::Vintrp => 2,
        Encoding::Mtbuf => 4,
        Encoding::Exp => 0,
        Encoding::Flat | Encoding::Scratch | Encoding::Global => 7,
        _ => 8,
    }
}

/// Opcode values that land in another encoding's prefix.
fn opcode_in_range(encoding: Encoding, op: u32) -> bool {
    match encoding {
        Encoding::Sop2 => op < 0x60,
        Encoding::Sopk => op < 0x1d,
        Encoding::Vop2 => op < 0x3e,
        _ => true,
    }
}

#[derive(Default)]
struct Tally {
    probes: usize,
    matched: usize,
    refused: usize,
    stray_bits: usize,
    assembler_only: usize,
    llvm_crashed: usize,
    opcodes_matched: BTreeSet<u16>,
    mismatches: Vec<String>,
}

fn run(wave: Wave) {
    let Some(llvm) = common::llvm_mc() else {
        return;
    };
    let mut rng = Rng(SEED);
    let mut probes = Vec::new();
    for encoding in Encoding::ALL {
        for info in table::opcodes(encoding) {
            for _ in 0..PROBES_PER_OPCODE {
                probes.push((encoding, probe(encoding, u32::from(info.op), &mut rng)));
            }
        }
        let bits = opcode_bits(encoding);
        if bits > 0 {
            for _ in 0..PROBES_OUTSIDE_TABLE {
                let op = rng.next() & ((1 << bits) - 1);
                if opcode_in_range(encoding, op) {
                    probes.push((encoding, probe(encoding, op, &mut rng)));
                }
            }
        }
    }
    let words: Vec<Vec<u32>> = probes.iter().map(|(_, w)| w.clone()).collect();
    let outcomes = common::cross_check(llvm, &words, wave);
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for ((encoding, words), outcome) in probes.iter().zip(outcomes) {
        let tally = tallies.entry(encoding.to_string()).or_default();
        tally.probes += 1;
        match outcome {
            common::Outcome::Matched => {
                tally.matched += 1;
                if let Ok((inst, _)) = decode_wave(&common::with_fillers(words), 0, wave) {
                    tally.opcodes_matched.insert(inst.info.op);
                }
            }
            common::Outcome::Refused => tally.refused += 1,
            common::Outcome::StrayBits => tally.stray_bits += 1,
            common::Outcome::AssemblerOnly => tally.assembler_only += 1,
            common::Outcome::LlvmCrashed => tally.llvm_crashed += 1,
            common::Outcome::Differs(m) => tally.mismatches.push(m),
        }
    }
    let mut report = format!("llvm-mc fuzz cross-check ({wave:?}):\n");
    let mut failures = Vec::new();
    for (name, t) in &tallies {
        let table_ops = Encoding::ALL
            .iter()
            .find(|e| e.to_string() == *name)
            .map_or(0, |e| table::opcodes(*e).len());
        report.push_str(&format!(
            "  {name:8} probes {:6} matched {:6} both refuse {:6} stray bits {:5} assembler-only {:5} llvm-mc crashed {:2} differ {:5}; opcodes matched {:4} of {:4} in table\n",
            t.probes,
            t.matched,
            t.refused,
            t.stray_bits,
            t.assembler_only,
            t.llvm_crashed,
            t.mismatches.len(),
            t.opcodes_matched.len(),
            table_ops,
        ));
        failures.extend(t.mismatches.iter().map(|m| format!("{name}: {m}")));
    }
    eprintln!("{report}");
    const SHOWN: usize = 60;
    assert!(
        failures.is_empty(),
        "{} probes differ from llvm-mc; first {SHOWN}:\n{}",
        failures.len(),
        failures
            .iter()
            .take(SHOWN)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn random_words_match_llvm_mc_wave32() {
    run(Wave::Wave32);
}

#[test]
fn random_words_match_llvm_mc_wave64() {
    run(Wave::Wave64);
}

/// Each assembler-only rule the comparison allows is one llvm-mc's own
/// disassembler breaks: it decodes the proof word, unflagged, to our text,
/// and its assembler refuses that text with the rule's error.
#[test]
fn assembler_only_rules_hold() {
    let Some(llvm) = common::llvm_mc() else {
        return;
    };
    let wave = Wave::Wave32;
    let proofs: Vec<Vec<u32>> = common::ASSEMBLER_ONLY_RULES
        .iter()
        .map(|r| r.proof.to_vec())
        .collect();
    let outcomes = common::cross_check(llvm, &proofs, wave);
    let mut texts = Vec::new();
    for (rule, outcome) in common::ASSEMBLER_ONLY_RULES.iter().zip(outcomes) {
        assert_eq!(
            outcome,
            common::Outcome::Matched,
            "{}: {:08x?}",
            rule.error,
            rule.proof
        );
        let (inst, _) = decode_wave(&common::with_fillers(rule.proof), 0, wave)
            .unwrap_or_else(|e| panic!("{}: {e}", rule.error));
        let text = common::normalize(&inst.to_string());
        assert!(
            (rule.applies)(&text),
            "{}: the rule does not cover {text}",
            rule.error
        );
        texts.push(text);
    }
    let errors = common::assembly_errors(llvm, &texts, wave);
    for ((rule, text), error) in common::ASSEMBLER_ONLY_RULES.iter().zip(&texts).zip(errors) {
        assert_eq!(error.as_deref(), Some(rule.error), "{text}");
    }
}

/// A probe llvm-mc crashes on is reported as such, and the probes after it
/// in the same batch are still compared.
#[test]
fn an_llvm_mc_crash_does_not_hide_later_probes() {
    let Some(llvm) = common::llvm_mc() else {
        return;
    };
    // VOPC SDWA words llvm-mc 18 crashes on.
    const CRASHERS: [[u32; 2]; 2] = [[0x7dfa_00f9, 0x00c7_4d2f], [0x7d80_02f9, 0xcf42_0198]];
    let s_nop = vec![0xbf80_0000];
    let v_mov = vec![0x7e00_0280];
    let mut probes = vec![s_nop.clone()];
    probes.extend(CRASHERS.iter().map(|w| w.to_vec()));
    probes.push(v_mov);
    probes.push(s_nop);
    let answers = common::disassemble(llvm, &probes, Wave::Wave32);
    for (i, answer) in answers.iter().enumerate() {
        let crasher = (1..=CRASHERS.len()).contains(&i);
        match answer {
            common::Answer::Decoded(_) => assert!(!crasher, "probe {i}: {answer:?}"),
            // A newer llvm-mc may refuse the crash words instead.
            common::Answer::Crashed | common::Answer::Refused => {
                assert!(crasher, "probe {i} was not compared: {answer:?}")
            }
        }
    }
}
