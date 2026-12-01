//! The `anaconda-scan` program: usage errors and a census of a test file.

use anaconda_loader::testpe::TestPe;
use std::process::Command;

/// The exit status for a usage or input error.
const USAGE_ERROR: i32 = 2;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_anaconda-scan"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn usage_errors_exit_with_2_and_print_usage() {
    for args in [
        &[][..],
        &["census"],
        &["plan", "x.exe"],
        &["census", "/no/such/file"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(USAGE_ERROR), "{args:?}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("usage:"), "{args:?}: {err}");
    }
}

#[test]
fn census_of_a_test_file_prints_its_groups() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("scan-cli-test.exe");
    std::fs::write(&path, TestPe::new().with_imports().build()).unwrap();
    let out = run(&["census", path.to_str().unwrap()]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for want in [
        "executable sections: .text",
        "TEB accesses: 0 sites",
        "DVRT: none",
    ] {
        assert!(text.contains(want), "{want:?} missing from:\n{text}");
    }
}

#[test]
fn a_file_that_is_not_an_executable_is_an_error() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("scan-cli-not-pe.exe");
    std::fs::write(&path, b"not a PE file").unwrap();
    let out = run(&["census", path.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(USAGE_ERROR));
    assert!(String::from_utf8_lossy(&out.stderr).contains("DOS header"));
}
