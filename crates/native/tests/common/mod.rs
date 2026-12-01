//! Shared by the bridge tests: a tiny assembler for hand-written title code
//! and helpers to load and run a TestPe image. No game bytes: every
//! instruction is a named constant with its assembly beside it.

#![allow(dead_code)] // Each test file uses a different part.

use anaconda_loader::testpe::TestPe;
use anaconda_loader::Executable;
use anaconda_measure::HatchTally;
use anaconda_native::{load, HostTable, Loaded, Patching, Placement};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{self, PatchPlan};
use anaconda_scan::{scan, Caps};
use anaconda_stub::{Policy, StubLog};
use std::sync::{Arc, Mutex};

/// `sub rsp, 0x28`: shadow area plus a fifth-argument slot, realigning rsp.
pub const SUB_RSP_28: [u8; 4] = [0x48, 0x83, 0xec, 0x28];
/// `add rsp, 0x28`
pub const ADD_RSP_28: [u8; 4] = [0x48, 0x83, 0xc4, 0x28];
/// `ret`
pub const RET: [u8; 1] = [0xc3];
/// `add eax, 1`
pub const ADD_EAX_1: [u8; 3] = [0x83, 0xc0, 0x01];
/// `mov byte ptr [rip + disp32], imm8`, before its displacement.
const MOV_BYTE_RIP: [u8; 2] = [0xc6, 0x05];
/// The flag value [`Asm::set_flag`] stores.
pub const FLAG_SET: u8 = 1;
/// RVA of a free byte in .data that programs set to show they ran on.
pub const FLAG_RVA: u32 = TestPe::DATA_RVA + 0x20;
/// `call qword ptr [rip + disp32]`, before its displacement.
const CALL_RIP: [u8; 2] = [0xff, 0x15];
/// `call rel32`, before its displacement.
const CALL_REL: [u8; 1] = [0xe8];
const DISP32_SIZE: usize = 4;

/// Title code under construction, placed at the start of .text.
#[derive(Default)]
pub struct Asm {
    code: Vec<u8>,
}

impl Asm {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends raw instruction bytes.
    pub fn put(mut self, bytes: &[u8]) -> Self {
        self.code.extend_from_slice(bytes);
        self
    }

    /// The RVA of the next byte.
    pub fn here(&self) -> u32 {
        TestPe::TEXT_RVA + self.code.len() as u32
    }

    /// `call qword ptr [rip + X]` through the import slot at `slot_rva`.
    pub fn call_slot(self, slot_rva: u32) -> Self {
        let next = self.here() + (CALL_RIP.len() + DISP32_SIZE) as u32;
        let disp = slot_rva.wrapping_sub(next) as i32;
        self.put(&CALL_RIP).put(&disp.to_le_bytes())
    }

    /// `mov byte ptr [rip + X], 1`: sets the flag byte at [`FLAG_RVA`].
    pub fn set_flag(self) -> Self {
        let next = self.here() + (MOV_BYTE_RIP.len() + DISP32_SIZE + 1) as u32;
        let disp = FLAG_RVA.wrapping_sub(next) as i32;
        self.put(&MOV_BYTE_RIP)
            .put(&disp.to_le_bytes())
            .put(&[FLAG_SET])
    }

    /// `call rel32` to title code at `target_rva`.
    pub fn call(self, target_rva: u32) -> Self {
        let next = self.here() + (CALL_REL.len() + DISP32_SIZE) as u32;
        let disp = target_rva.wrapping_sub(next) as i32;
        self.put(&CALL_REL).put(&disp.to_le_bytes())
    }

    /// The code.
    pub fn bytes(&self) -> &[u8] {
        &self.code
    }
}

/// A stub log under `policy` whose lines are collected.
pub fn collecting_log(policy: Policy) -> (Arc<StubLog>, Arc<Mutex<Vec<String>>>) {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&lines);
    let log = StubLog::with_sink(
        policy,
        Box::new(move |l| sink.lock().unwrap().push(l.to_string())),
    );
    (Arc::new(log), lines)
}

/// What one test load shares with its stubs.
pub struct Run {
    pub loaded: Loaded,
    pub stubs: Arc<StubLog>,
    pub lines: Arc<Mutex<Vec<String>>>,
    pub hatches: Arc<HatchTally>,
}

/// Loads `file` with `table`, its stubs under `policy`.
pub fn load_file(file: &[u8], table: &HostTable, placement: Placement, policy: Policy) -> Run {
    let (stubs, lines) = collecting_log(policy);
    load_with_log(file, table, placement, stubs, lines)
}

/// Loads `file` with `table`, its stubs logging to `stubs`; `lines` is what
/// that log's sink collects, if anything.
pub fn load_with_log(
    file: &[u8],
    table: &HostTable,
    placement: Placement,
    stubs: Arc<StubLog>,
    lines: Arc<Mutex<Vec<String>>>,
) -> Run {
    let exe = Executable::parse(file).unwrap();
    let hatches = Arc::new(HatchTally::new());
    let plan = plan_for(&exe, &HostIsa::default());
    let host = HostIsa::default();
    let patching = Patching {
        plan: &plan,
        tls_slot: None,
        host: &host,
    };
    let loaded = load(
        &exe,
        table,
        placement,
        &patching,
        Arc::clone(&stubs),
        Arc::clone(&hatches),
    )
    .unwrap();
    Run {
        loaded,
        stubs,
        lines,
        hatches,
    }
}

impl Run {
    /// The flag byte at [`FLAG_RVA`]: whether title code ran past the point
    /// that sets it.
    pub fn flag(&self) -> u8 {
        // SAFETY: .data is mapped read-write for as long as `loaded` lives.
        unsafe { *((self.loaded.base() + u64::from(FLAG_RVA)) as *const u8) }
    }
}

/// The patch plan for `exe` on `host`.
pub fn plan_for(exe: &Executable, host: &HostIsa) -> PatchPlan {
    let scanned = scan(exe, &Caps::default()).unwrap();
    plan::build(exe, &scanned, host).unwrap()
}

/// A TestPe with imports whose entry point is `code`, entered at `entry_rva`.
pub fn image(code: &Asm, entry_rva: u32) -> Vec<u8> {
    TestPe::new()
        .with_imports()
        .with_code(code.bytes())
        .entry(entry_rva)
        .build()
}
