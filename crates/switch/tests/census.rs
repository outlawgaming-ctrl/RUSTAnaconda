//! The census: every `ANACONDA_*` name in the workspace's Rust code (the
//! crates and the tools) is a registered switch. Fails when code reads a switch nobody registered, or
//! keeps naming one that was deleted.

use anaconda_switch::{PREFIX, REGISTRY};
use std::fs;
use std::path::{Path, PathBuf};

/// Bare mentions of the prefix itself, as in docs ("`ANACONDA_*`").
const NOT_SWITCHES: &[&str] = &["ANACONDA_"];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                rust_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Every `ANACONDA_[A-Z0-9_]*` word in `text`.
fn switch_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(PREFIX) {
        let tail = &rest[i..];
        let end = tail
            .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(tail.len());
        names.push(tail[..end].to_string());
        rest = &tail[end..];
    }
    names
}

#[test]
fn every_switch_named_in_code_is_registered() {
    let this_crate = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates = this_crate.join("..");
    let mut files = Vec::new();
    rust_files(&crates, &mut files);
    let crate_files = files.len();
    rust_files(&crates.join("..").join("tools"), &mut files);
    assert!(
        files.len() > crate_files,
        "found no Rust sources under tools/ (the workspace's tool crates)"
    );
    // The registry's own crate names made-up switches in its tests.
    let this_crate = this_crate.canonicalize().unwrap();
    files.retain(|f| !f.canonicalize().unwrap().starts_with(&this_crate));
    assert!(
        !files.is_empty(),
        "found too few source files under {crates:?}"
    );
    let mut problems = Vec::new();
    for file in &files {
        let text = fs::read_to_string(file).unwrap();
        for name in switch_names(&text) {
            let known =
                REGISTRY.iter().any(|s| s.name == name) || NOT_SWITCHES.contains(&name.as_str());
            if !known {
                problems.push(format!("{}: {name}", file.display()));
            }
        }
    }
    assert!(
        problems.is_empty(),
        "unregistered switches:\n{}",
        problems.join("\n")
    );
}

#[test]
fn name_scanner_finds_whole_names() {
    assert_eq!(
        switch_names("a ANACONDA_GAME_DIR, \"ANACONDA_X1\")"),
        ["ANACONDA_GAME_DIR", "ANACONDA_X1"]
    );
}
