//! The `anaconda-scan` program: usage errors and a census of a test file.

use anaconda_loader::testpe::TestPe;
use anaconda_scan::plan::PatchPlan;
use std::path::PathBuf;
use std::process::Command;

/// The exit status for a usage or input error.
const USAGE_ERROR: i32 = 2;
/// The exit status for a plan with refused sites.
const REFUSED: i32 = 1;
/// `mov rax, gs:[0x58]`
const MOV_RAX_GS_58: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
/// `ret`
const RET: u8 = 0xc3;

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
        &["plan"],
        &["plan", "x.exe", "--tls-slot", "64"],
        &["plan", "x.exe", "--tls-slot"],
        &["plan", "x.exe", "--frobnicate"],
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

/// A test file in the test's own folder.
fn test_file(name: &str, bytes: &[u8]) -> PathBuf {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn plan_prints_the_patches_and_writes_the_json() {
    let code = [&MOV_RAX_GS_58[..], &[RET]].concat();
    let exe = test_file("scan-cli-plan.exe", &TestPe::new().with_code(&code).build());
    let out_file = exe.with_extension("json");
    let _ = std::fs::remove_file(&out_file);
    let out = run(&[
        "plan",
        exe.to_str().unwrap(),
        "--tls-slot",
        "2",
        "--out",
        out_file.to_str().unwrap(),
    ]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for want in [
        "patches: 1 (TLS slot rewrites 1",
        "slot 2 is gs:[0x1490]",
        "refusals: 0",
    ] {
        assert!(text.contains(want), "{want:?} missing from:\n{text}");
    }
    let plan = PatchPlan::from_json(&std::fs::read_to_string(&out_file).unwrap()).unwrap();
    assert_eq!(plan.tls_sites(), [TestPe::TEXT_RVA]);
}

#[test]
fn a_refused_plan_lists_every_refusal_and_exits_with_1() {
    // .text + 0x20 is function 2 of with_pdata; the ret ends descent there,
    // so the gs:[0x58] after it is found only by the sweep.
    let mut code = vec![0xcc; 0x20];
    code.push(RET);
    code.extend_from_slice(&MOV_RAX_GS_58);
    code.push(RET);
    let file = TestPe::new().with_pdata().with_code(&code).build();
    let exe = test_file("scan-cli-refused.exe", &file);
    let out = Command::new(env!("CARGO_BIN_EXE_anaconda-scan"))
        .args(["plan", exe.to_str().unwrap()])
        .env_remove("ANACONDA_WORK")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(REFUSED));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("rva 0x00001021 mov      9 bytes Tls: found only by the sweep"),
        "{text}"
    );
    assert!(text.contains("PLAN REFUSED"), "{text}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("1 site(s) the plan must patch were refused"),
        "{err}"
    );
    assert!(!err.contains("usage:"), "{err}");
}
