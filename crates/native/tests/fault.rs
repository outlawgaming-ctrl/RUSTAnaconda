//! The patch-site handler on Windows, with hand-assembled TestPe images: a
//! trap runs its routine exactly, a fault in the island stops the run
//! naming the site, and a fault on a thread the host did not create ends
//! the process naming it. Linux has no SEH dispatcher, so these run on the
//! Windows CI job only; the handler's decisions are unit tested in
//! `fault.rs` on every platform.

#![cfg(windows)]

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_loader::Executable;
use anaconda_measure::HatchTally;
use anaconda_native::{load, HostTable, Loaded, Outcome, Patching, Placement, StopReason};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{PatchKind, PatchPlan};
use anaconda_stub::{Policy, StubLog};
use common::{plan_for, RET};
use std::process::Command;
use std::sync::Arc;

/// `clzero`
const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
/// `mov eax, 1`: moved into the island with a `clzero` before it.
const MOV_EAX_1: [u8; 5] = [0xb8, 0x01, 0x00, 0x00, 0x00];
/// `xor eax, eax`: line 0, which is never mapped.
const XOR_EAX_EAX: [u8; 2] = [0x31, 0xc0];
/// `mov rax, qword ptr [rax]`
const LOAD_RAX: [u8; 3] = [0x48, 0x8b, 0x00];
/// `lea rax, [rip + rel32]`, before its displacement.
const LEA_RAX_RIP: [u8; 3] = [0x48, 0x8d, 0x05];
/// `mov qword ptr [rax + 8], rax`: makes the line non-zero.
const MOV_RAX_8_RAX: [u8; 4] = [0x48, 0x89, 0x40, 0x08];
/// A 64-byte line in .data that `clzero` zeroes.
const LINE_RVA: u32 = TestPe::DATA_RVA + 0x1c0;
const LINE: usize = 64;
/// The child test [`a_foreign_thread_fault_ends_the_process_naming_it`]
/// runs.
const CHILD: &str = "foreign_thread_child";
/// Set by the parent, so a plain `--ignored` run skips the child.
const CHILD_MARK: &str = "NATIVE_FAULT_TEST_CHILD";

/// Loads `code` with its plan on a host with no extensions, at a moved base.
fn loaded(code: &[u8]) -> (Loaded, PatchPlan) {
    let file = TestPe::new().with_code(code).build();
    let exe = Executable::parse(&file).unwrap();
    let host = HostIsa::default();
    let plan = plan_for(&exe, &host);
    let patching = Patching {
        plan: &plan,
        tls_slot: None,
        host: &host,
    };
    let loaded = load(
        &exe,
        &HostTable::new(),
        Placement::Moved,
        &patching,
        Arc::new(StubLog::new(Policy::Log)),
        Arc::new(HatchTally::new()),
    )
    .unwrap();
    (loaded, plan)
}

fn kinds(plan: &PatchPlan) -> Vec<(u32, PatchKind)> {
    plan.patches.iter().map(|p| (p.rva, p.kind)).collect()
}

fn text(offset: usize) -> u32 {
    TestPe::TEXT_RVA + offset as u32
}

#[test]
fn a_trap_clzero_zeroes_its_line_and_the_run_goes_on() {
    let mut code = LEA_RAX_RIP.to_vec();
    let next = text(code.len() + 4);
    code.extend_from_slice(&LINE_RVA.wrapping_sub(next).to_le_bytes());
    let site = code.len() + MOV_RAX_8_RAX.len();
    // A `ret` cannot move into the island, so `clzero` becomes a trap.
    for part in [&MOV_RAX_8_RAX[..], &CLZERO, &RET] {
        code.extend_from_slice(part);
    }
    let (loaded, plan) = loaded(&code);
    assert_eq!(kinds(&plan), [(text(site), PatchKind::Trap)]);
    assert_eq!(loaded.applied().trap_sites, [text(site)]);
    // SAFETY: the test image follows the Win64 ABI.
    let outcome = unsafe { loaded.run() }.unwrap();
    // The routine keeps rax: the line's address, truncated to the exit code.
    let at_line = loaded.base() + u64::from(LINE_RVA);
    assert_eq!(outcome, Outcome::Exited(at_line as u32));
    let at = (loaded.base() + u64::from(LINE_RVA)) as *const u8;
    // SAFETY: .data is mapped read-write while `loaded` lives.
    let line = unsafe { std::slice::from_raw_parts(at, LINE) };
    assert!(line.iter().all(|&b| b == 0), "{line:02x?}");
}

/// Runs `code`, which must fault in the routine of its one patch, of
/// `kind`, and checks the run stopped naming that patch.
fn stops_in_the_island(code: &[u8], kind: PatchKind) {
    let (loaded, plan) = loaded(code);
    let site = text(XOR_EAX_EAX.len());
    assert_eq!(kinds(&plan), [(site, kind)]);
    // SAFETY: the test image follows the Win64 ABI.
    let outcome = unsafe { loaded.run() }.unwrap();
    assert_eq!(
        outcome,
        Outcome::Stopped(StopReason::IslandFault { rva: site })
    );
}

#[test]
fn a_trap_clzero_on_an_unmapped_line_stops_naming_its_site() {
    stops_in_the_island(&[&XOR_EAX_EAX[..], &CLZERO, &RET].concat(), PatchKind::Trap);
    // Nothing was left behind: a second image loads and runs.
    let (again, _) = loaded(&[&XOR_EAX_EAX[..], &RET].concat());
    // SAFETY: as above.
    assert_eq!(unsafe { again.run() }.unwrap(), Outcome::Exited(0));
}

#[test]
fn an_island_clzero_on_an_unmapped_line_stops_naming_its_site() {
    stops_in_the_island(
        &[&XOR_EAX_EAX[..], &CLZERO, &MOV_EAX_1, &RET].concat(),
        PatchKind::Island { site_len: 3 },
    );
}

/// Run only by [`a_foreign_thread_fault_ends_the_process_naming_it`], in a
/// child process: it calls title code from a thread with no enter.
#[test]
#[ignore = "run as a child process by a_foreign_thread_fault_ends_the_process_naming_it"]
fn foreign_thread_child() {
    if std::env::var_os(CHILD_MARK).is_none() {
        return;
    }
    let (loaded, _) = loaded(&[&XOR_EAX_EAX[..], &LOAD_RAX, &RET].concat());
    // SAFETY: the code follows the Win64 ABI; it faults before returning.
    let f: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(loaded.entry()) };
    std::thread::spawn(move || f()).join().ok();
    unreachable!("the fault ends the process");
}

#[test]
fn a_foreign_thread_fault_ends_the_process_naming_it() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", CHILD, "--nocapture"])
        .env(CHILD_MARK, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    let rva = text(XOR_EAX_EAX.len());
    assert!(
        stderr.contains(&format!(
            "title code faulted at {rva:#x} on a thread the host did not create"
        )),
        "{stderr}"
    );
}
