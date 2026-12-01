//! Random words of every encoding, decoded by us and by llvm-mc.
//!
//! For each opcode in our tables, and for opcode values outside them, the
//! other bits are filled from a fixed-seed generator. Every probe llvm-mc
//! accepts must decode to the same text and size here; an opcode llvm-mc
//! accepts that our tables lack shows up as a refused probe.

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
    valid: usize,
    matched: usize,
    llvm_invalid_operand: usize,
    /// Probes llvm-mc refuses that we decode (stray bits it checks and we
    /// ignore); reported, not failed.
    ours_only: usize,
    opcodes_seen: BTreeSet<u16>,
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
    let answers = common::disassemble(llvm, &words, wave);
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    for ((encoding, words), answer) in probes.iter().zip(answers) {
        let tally = tallies.entry(encoding.to_string()).or_default();
        tally.probes += 1;
        // llvm-mc saw the probe followed by fillers; a literal comes from them.
        let stream = common::with_fillers(words);
        let Some(answer) = answer else {
            if decode_wave(&stream, 0, wave).is_ok_and(|(_, len)| len == words.len()) {
                tally.ours_only += 1;
            }
            continue;
        };
        if common::llvm_flags_invalid(&answer.text) {
            tally.llvm_invalid_operand += 1;
            continue;
        }
        tally.valid += 1;
        let hex: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
        match decode_wave(&stream, 0, wave) {
            Err(e) => tally.mismatches.push(format!(
                "[{}] llvm: {} | ours: {e}",
                hex.join(" "),
                answer.text
            )),
            Ok((inst, len)) => {
                tally.opcodes_seen.insert(inst.info.op);
                let ours = common::normalize(&inst.to_string());
                let theirs = common::normalize(&answer.text);
                if ours == theirs && len == answer.dwords {
                    tally.matched += 1;
                    tally.opcodes_matched.insert(inst.info.op);
                } else {
                    tally.mismatches.push(format!(
                        "[{}] llvm: {theirs} ({} dw) | ours: {ours} ({len} dw)",
                        hex.join(" "),
                        answer.dwords
                    ));
                }
            }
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
            "  {name:8} probes {:6} llvm-valid {:6} matched {:6} (llvm-flagged {:5}, refused by llvm-mc only {:5}); opcodes matched {:4} of {:4} in table\n",
            t.probes,
            t.valid,
            t.matched,
            t.llvm_invalid_operand,
            t.ours_only,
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
