//! Random words of every encoding, decoded by us and by llvm-mc.
//!
//! For each opcode in our tables, and for opcode values outside them, the
//! other bits are filled from a fixed-seed generator and compared by
//! [`common::cross_check`]: llvm-mc's text must be ours, a word it flags as
//! invalid must be refused or printed the same, and a word only we decode
//! must print text llvm-mc assembles. An opcode llvm-mc accepts that our
//! tables lack shows up as a difference.

mod common;

use anaconda_rdna::layout::{
    self, class, ds, exp, flat, mimg, mtbuf, mubuf, smem, sop1, sop2, sopc, sopk, sopp, vintrp,
    vop, vop1, vop2, vop3, vop3p, vopc, Bits, Prefix,
};
use anaconda_rdna::{decode_wave, identify, table, Encoding, Wave};
use std::collections::{BTreeMap, BTreeSet};

/// Probes per table opcode, and per encoding for opcodes outside the table.
const PROBES_PER_OPCODE: usize = 64;
const PROBES_OUTSIDE_TABLE: usize = 256;
const SEED: u64 = 0x5eed_0fa1_10ba_d000;

/// xorshift64*: small, deterministic, good enough to spread bits.
struct Rng(u64);

impl Rng {
    /// xorshift64*'s published shifts and multiplier.
    const SHIFTS: [u32; 3] = [12, 25, 27];
    const MULTIPLIER: u64 = 0x2545_f491_4f6c_dd1d;

    fn next(&mut self) -> u32 {
        let [a, b, c] = Self::SHIFTS;
        self.0 ^= self.0 >> a;
        self.0 ^= self.0 << b;
        self.0 ^= self.0 >> c;
        (self.0.wrapping_mul(Self::MULTIPLIER) >> u32::BITS) as u32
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

/// Source codes that ask for an SDWA, DPP16 or DPP8 dword.
const EXTENSION_CODES: [u16; 4] = [
    vop::SRC0_SDWA,
    vop::SRC0_DPP16,
    vop::SRC0_DPP8,
    vop::SRC0_DPP8_FI,
];
/// One VOP1/VOP2/VOPC probe in this many gets an extension src0, and as
/// many again a literal.
const SPECIAL_SRC0_ODDS: u32 = 6;
/// The scalar code of `null`: GLOBAL and SCRATCH without a scalar address.
const SADDR_NONE: u32 = 0x7d;
/// One FLAT-family probe in this many has no scalar address.
const NO_SADDR_ODDS: u32 = 2;
/// Dwords of the 32-bit encodings.
const SHORT_DWORDS: usize = 1;

/// Writes the prefix, `op` and (for FLAT, SCRATCH and GLOBAL) the segment
/// of `encoding` into `w`, which holds at least two dwords.
fn place_opcode(encoding: Encoding, w: &mut [u32], op: u32) {
    let opcode = |word: u32, prefix: Prefix, field: Bits| field.put(prefix.put(word), op);
    w[0] = match encoding {
        Encoding::Sop2 => opcode(w[0], class::SCALAR_ALU, sop2::OPCODE),
        Encoding::Sopk => opcode(w[0], sopk::PREFIX, sopk::OPCODE),
        Encoding::Sop1 => opcode(w[0], sop1::PREFIX, sop1::OPCODE),
        Encoding::Sopc => opcode(w[0], sopc::PREFIX, sopc::OPCODE),
        Encoding::Sopp => opcode(w[0], sopp::PREFIX, sopp::OPCODE),
        Encoding::Smem => opcode(w[0], smem::PREFIX, smem::OPCODE),
        Encoding::Vop2 => opcode(w[0], class::VECTOR_ALU, vop2::OPCODE),
        Encoding::Vop1 => opcode(w[0], vop1::PREFIX, vop1::OPCODE),
        Encoding::Vopc => opcode(w[0], vopc::PREFIX, vopc::OPCODE),
        Encoding::Vop3 => opcode(w[0], vop3::PREFIX, vop3::OPCODE),
        Encoding::Vop3p => opcode(w[0], vop3p::PREFIX, vop3p::OPCODE),
        Encoding::Vintrp => opcode(w[0], vintrp::PREFIX, vintrp::OPCODE),
        Encoding::Ds => opcode(w[0], ds::PREFIX, ds::OPCODE),
        Encoding::Mubuf => opcode(w[0], mubuf::PREFIX, mubuf::OPCODE),
        Encoding::Mtbuf => {
            w[1] = mtbuf::OPCODE_HIGH.put(w[1], op >> mtbuf::OPCODE_LOW.width);
            opcode(w[0], mtbuf::PREFIX, mtbuf::OPCODE_LOW)
        }
        Encoding::Mimg => mimg::OPCODE_HIGH.put(
            opcode(w[0], mimg::PREFIX, mimg::OPCODE),
            op >> mimg::OPCODE.width,
        ),
        Encoding::Exp => exp::PREFIX.put(w[0]),
        Encoding::Flat | Encoding::Scratch | Encoding::Global => {
            let seg = match encoding {
                Encoding::Flat => flat::SEG_FLAT,
                Encoding::Scratch => flat::SEG_SCRATCH,
                _ => flat::SEG_GLOBAL,
            };
            flat::SEG.put(opcode(w[0], flat::PREFIX, flat::OPCODE), seg)
        }
    };
}

/// A random instruction of `encoding` with opcode `op`.
fn probe(encoding: Encoding, op: u32, rng: &mut Rng) -> Vec<u32> {
    /// Random dwords drawn per probe: the most an instruction here has.
    const DRAWN: usize = 6;
    let mut w: Vec<u32> = (0..DRAWN).map(|_| rng.bits()).collect();
    let src0_special = |rng: &mut Rng, word: u32| match rng.next() % SPECIAL_SRC0_ODDS {
        0 => {
            let code = EXTENSION_CODES[(rng.next() % EXTENSION_CODES.len() as u32) as usize];
            vop::SRC0.put(word, u32::from(code))
        }
        1 => vop::SRC0.put(word, u32::from(layout::LITERAL)),
        _ => word,
    };
    place_opcode(encoding, &mut w, op);
    match encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => w[0] = src0_special(rng, w[0]),
        Encoding::Flat | Encoding::Scratch | Encoding::Global
            if rng.next() % NO_SADDR_ODDS == 0 =>
        {
            w[1] = flat::SADDR.put(w[1], SADDR_NONE);
        }
        _ => {}
    }
    let len = match encoding {
        Encoding::Sop2 | Encoding::Sopk | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopp => {
            SHORT_DWORDS
        }
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vintrp => SHORT_DWORDS,
        Encoding::Mimg => layout::LONG_DWORDS + mimg::NSA.get(w[0]) as usize,
        _ => layout::LONG_DWORDS,
    };
    w.truncate(len);
    w
}

/// The opcode field's width, to pick values outside the table.
fn opcode_bits(encoding: Encoding) -> u32 {
    match encoding {
        Encoding::Sop2 => sop2::OPCODE.width,
        Encoding::Sopk => sopk::OPCODE.width,
        Encoding::Sop1 => sop1::OPCODE.width,
        Encoding::Sopc => sopc::OPCODE.width,
        Encoding::Sopp => sopp::OPCODE.width,
        Encoding::Smem => smem::OPCODE.width,
        Encoding::Vop2 => vop2::OPCODE.width,
        Encoding::Vop1 => vop1::OPCODE.width,
        Encoding::Vopc => vopc::OPCODE.width,
        Encoding::Vop3 => vop3::OPCODE.width,
        Encoding::Vop3p => vop3p::OPCODE.width,
        Encoding::Vintrp => vintrp::OPCODE.width,
        Encoding::Ds => ds::OPCODE.width,
        Encoding::Mubuf => mubuf::OPCODE.width,
        Encoding::Mtbuf => mtbuf::OPCODE_LOW.width + mtbuf::OPCODE_HIGH.width,
        Encoding::Mimg => mimg::OPCODE.width + mimg::OPCODE_HIGH.width,
        Encoding::Exp => 0,
        Encoding::Flat | Encoding::Scratch | Encoding::Global => flat::OPCODE.width,
    }
}

/// Whether `op` keeps a word in `encoding`: some opcode values land in
/// another encoding's prefix.
fn opcode_in_range(encoding: Encoding, op: u32) -> bool {
    let mut w = [0; layout::LONG_DWORDS];
    place_opcode(encoding, &mut w, op);
    identify(w[0]) == Some(encoding)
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
