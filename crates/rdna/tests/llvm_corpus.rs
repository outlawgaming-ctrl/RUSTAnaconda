//! The checked-in corpus (`tests/corpus/*.s`), assembled by llvm-mc and
//! decoded both by llvm-mc and by us.
//!
//! The corpus is assembly written for this project: every encoding, the
//! SDWA/DPP16/DPP8 extensions, literals, NSA images, VOP3 op_sel, neg, abs,
//! clamp and omod, `s_waitcnt` fields and branches. The binary is made at
//! test time; none is checked in.

mod common;

use anaconda_rdna::{decode_wave, identify, Encoding, Wave};
use std::collections::BTreeSet;

const WAVE32: &str = include_str!("corpus/wave32.s");
const WAVE64: &str = include_str!("corpus/wave64.s");
const COMMENT: &str = "//";

fn corpus_lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(COMMENT))
        .collect()
}

/// Assembles the corpus, then checks our decoding of each line against
/// llvm-mc's. Returns the encodings seen.
fn run(text: &str, wave: Wave) -> BTreeSet<Encoding> {
    let Some(llvm) = common::llvm_mc() else {
        return BTreeSet::new();
    };
    let lines = corpus_lines(text);
    let assembled = common::assemble(llvm, &lines, wave);
    let words: Vec<Vec<u32>> = assembled.iter().map(|a| a.words.clone()).collect();
    let answers = common::disassemble(llvm, &words, wave);
    let mut seen = BTreeSet::new();
    let mut mismatches = Vec::new();
    for (line, answer) in assembled.iter().zip(answers) {
        let common::Answer::Decoded(answer) = answer else {
            panic!("llvm-mc cannot disassemble {}: {answer:?}", line.source);
        };
        seen.extend(identify(line.words[0]));
        let theirs = common::normalize(&answer.text);
        match decode_wave(&line.words, 0, wave) {
            Ok((inst, len)) => {
                let ours = common::normalize(&inst.to_string());
                if ours != theirs || len != line.words.len() {
                    mismatches.push(format!(
                        "{}\n    llvm: {theirs} ({} dw)\n    ours: {ours} ({len} dw)",
                        line.source,
                        line.words.len()
                    ));
                }
            }
            Err(e) => mismatches.push(format!(
                "{}\n    llvm: {theirs}\n    ours: {e}",
                line.source
            )),
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} of {} corpus lines differ:\n{}",
        mismatches.len(),
        lines.len(),
        mismatches.join("\n")
    );
    eprintln!("{wave:?} corpus: {} lines match llvm-mc", lines.len());
    seen
}

#[test]
fn wave32_corpus_matches_llvm_mc() {
    let seen = run(WAVE32, Wave::Wave32);
    if seen.is_empty() {
        return;
    }
    let missing: Vec<_> = Encoding::ALL.iter().filter(|e| !seen.contains(e)).collect();
    assert!(missing.is_empty(), "the corpus misses {missing:?}");
}

#[test]
fn wave64_corpus_matches_llvm_mc() {
    run(WAVE64, Wave::Wave64);
}
