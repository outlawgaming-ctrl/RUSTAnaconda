//! The patch plan applied by `load` to hand-assembled TestPe images: TLS
//! sites rewritten to the same length, island routines and in-place
//! replacements run natively at a moved base, and plans that do not match
//! the image refused before anything runs.
//!
//! The TLS sites are not run here: on Linux gs has no TEB until the TLS
//! step brings the test FakeTeb.

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_loader::Executable;
use anaconda_measure::HatchTally;
use anaconda_native::load::Error;
use anaconda_native::{load, HostTable, Outcome, PatchError, Patching, Placement};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{PatchKind, PatchPlan, TlsSlot, TlsSlotRule};
use anaconda_stub::{Policy, StubLog};
use common::plan_for;
use iced_x86::{Decoder, DecoderOptions, Instruction, OpKind};
use std::sync::Arc;

/// `ret`
const RET: [u8; 1] = [0xc3];
/// gs:[0x58] sites in several encodings, each with its assembly.
const TLS_FORMS: [&[u8]; 7] = [
    // mov rax, gs:[0x58]
    &[0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00],
    // mov r9, gs:[0x58]
    &[0x65, 0x4c, 0x8b, 0x0c, 0x25, 0x58, 0x00, 0x00, 0x00],
    // mov ecx, gs:[0x58]
    &[0x65, 0x8b, 0x0c, 0x25, 0x58, 0x00, 0x00, 0x00],
    // mov rax, gs:[0x58] (moffs64)
    &[
        0x65, 0x48, 0xa1, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ],
    // add rdx, gs:[0x58]
    &[0x65, 0x48, 0x03, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00],
    // mov gs:[0x58], r15
    &[0x65, 0x4c, 0x89, 0x3c, 0x25, 0x58, 0x00, 0x00, 0x00],
    // cmp qword ptr gs:[0x58], 0
    &[0x65, 0x48, 0x83, 0x3c, 0x25, 0x58, 0x00, 0x00, 0x00, 0x00],
];
/// The run's TLS slot in these tests.
const SLOT: u32 = 5;

fn slot() -> TlsSlot {
    TlsSlotRule::TEB_INLINE.slot(SLOT).unwrap()
}

fn load_with(
    file: &[u8],
    plan: &PatchPlan,
    slot: Option<TlsSlot>,
    placement: Placement,
) -> Result<anaconda_native::Loaded, Error> {
    let exe = Executable::parse(file).unwrap();
    let host = HostIsa::default();
    let patching = Patching {
        plan,
        tls_slot: slot,
        host: &host,
    };
    load(
        &exe,
        &HostTable::new(),
        placement,
        &patching,
        Arc::new(StubLog::new(Policy::Log)),
        Arc::new(HatchTally::new()),
    )
}

/// The file and its plan on a host with no extensions.
fn planned(code: &[u8]) -> (Vec<u8>, PatchPlan) {
    let file = TestPe::new().with_code(code).build();
    let plan = plan_for(&Executable::parse(&file).unwrap(), &HostIsa::default());
    (file, plan)
}

fn decode(bytes: &[u8]) -> Instruction {
    Decoder::new(64, bytes, DecoderOptions::AMD).decode()
}

/// What an instruction does apart from its displacement.
fn shape(i: &Instruction) -> (iced_x86::Code, usize, Vec<OpKind>, Vec<iced_x86::Register>) {
    let ops = 0..i.op_count();
    (
        i.code(),
        i.len(),
        ops.clone().map(|n| i.op_kind(n)).collect(),
        ops.map(|n| i.op_register(n)).collect(),
    )
}

#[test]
fn gs_0x58_sites_are_rewritten_to_the_slot_at_the_same_length() {
    let code: Vec<u8> = TLS_FORMS.concat().into_iter().chain(RET).collect();
    let (file, plan) = planned(&code);
    let mut rvas = Vec::new();
    let mut at = TestPe::TEXT_RVA;
    for form in TLS_FORMS {
        rvas.push(at);
        at += form.len() as u32;
    }
    assert_eq!(plan.tls_sites(), rvas);
    let loaded = load_with(&file, &plan, Some(slot()), Placement::Moved).unwrap();
    assert_eq!(loaded.applied().tls_sites, rvas);
    let want_disp = u64::from(TlsSlotRule::TEB_INLINE.offset(slot()));
    for (form, rva) in TLS_FORMS.iter().zip(&rvas) {
        // SAFETY: .text is mapped read-execute while `loaded` lives.
        let now = unsafe {
            std::slice::from_raw_parts((loaded.base() + u64::from(*rva)) as *const u8, form.len())
        };
        let (before, after) = (decode(form), decode(now));
        assert_eq!(
            shape(&after),
            shape(&before),
            "{form:02x?} became {now:02x?}"
        );
        assert_eq!(after.memory_displacement64(), want_disp, "{now:02x?}");
        assert_eq!(after.segment_prefix(), iced_x86::Register::GS);
    }
}

#[test]
fn a_plan_with_tls_sites_needs_a_slot() {
    let (file, plan) = planned(&[TLS_FORMS[0], &RET].concat());
    let e = load_with(&file, &plan, None, Placement::Moved).unwrap_err();
    assert!(
        matches!(e, Error::Patch(PatchError::NoTlsSlot { sites: 1 })),
        "{e}"
    );
}

#[test]
fn a_mismatched_expect_is_refused_naming_the_site() {
    let (file, mut plan) = planned(&[TLS_FORMS[0], &RET].concat());
    // A REX.R the image does not hold: still a well-formed TLS patch
    // (mov r8, gs:[0x58]), so only the image check can refuse it.
    const REX_WR: u8 = 0x4c;
    plan.patches[0].expect[1] = REX_WR;
    plan.patches[0].replace[1] = REX_WR;
    let e = load_with(&file, &plan, Some(slot()), Placement::Moved).unwrap_err();
    let Error::Patch(PatchError::Expect {
        rva,
        expected,
        found,
    }) = &e
    else {
        panic!("{e}");
    };
    assert_eq!(rva, &TestPe::TEXT_RVA);
    assert_eq!((expected[1], found[1]), (REX_WR, 0x48));
    assert!(e.to_string().contains("expected 654c8b"), "{e}");
}

// Title code for the moved-base run, each line a named constant.
/// `mov rax, 0x0000_0000_ffff_ffff`
const MOV_RAX_DST: [u8; 10] = [0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0];
/// `movq xmm0, rax`
const MOVQ_XMM0_RAX: [u8; 5] = [0x66, 0x48, 0x0f, 0x6e, 0xc0];
/// `mov rax, 0xcd`
const MOV_RAX_SRC: [u8; 10] = [0x48, 0xb8, 0xcd, 0, 0, 0, 0, 0, 0, 0];
/// `movq xmm1, rax`
const MOVQ_XMM1_RAX: [u8; 5] = [0x66, 0x48, 0x0f, 0x6e, 0xc8];
/// `insertq xmm0, xmm1, 8, 4`: 0xcd into bits 4..12.
const INSERTQ: [u8; 6] = [0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x04];
/// What the low 32 bits of xmm0 hold after it.
const INSERTED: u32 = 0xffff_fcdf;
/// `lea rax, [rip + rel32]`, before its displacement.
const LEA_RAX_RIP: [u8; 3] = [0x48, 0x8d, 0x05];
/// `mov qword ptr [rax + 8], rax`: makes the line non-zero.
const MOV_RAX_8_RAX: [u8; 4] = [0x48, 0x89, 0x40, 0x08];
/// `mwaitx`
const MWAITX: [u8; 3] = [0x0f, 0x01, 0xfb];
/// `movq rcx, xmm0`: keeps the result while rax names the line.
const MOVQ_RCX_XMM0: [u8; 5] = [0x66, 0x48, 0x0f, 0x7e, 0xc1];
/// `clzero`
const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
/// `mov rax, rcx`: moved into the island with `clzero`.
const MOV_RAX_RCX: [u8; 3] = [0x48, 0x89, 0xc8];
/// A 64-byte line in .data that `clzero` zeroes.
const LINE_RVA: u32 = TestPe::DATA_RVA + 0x1c0;
const LINE: usize = 64;

fn moved_run_code() -> Vec<u8> {
    let mut code = [
        &MOV_RAX_DST[..],
        &MOVQ_XMM0_RAX,
        &MOV_RAX_SRC,
        &MOVQ_XMM1_RAX,
        &INSERTQ,
        &MOVQ_RCX_XMM0,
        &LEA_RAX_RIP,
    ]
    .concat();
    let next = TestPe::TEXT_RVA + code.len() as u32 + 4;
    code.extend_from_slice(&LINE_RVA.wrapping_sub(next).to_le_bytes());
    for part in [&MOV_RAX_8_RAX[..], &MWAITX, &CLZERO, &MOV_RAX_RCX, &RET] {
        code.extend_from_slice(part);
    }
    code
}

#[test]
fn a_moved_image_gets_its_relocations_and_runs_its_patches() {
    let (file, plan) = planned(&moved_run_code());
    let kinds: Vec<_> = plan.patches.iter().map(|p| p.kind).collect();
    assert_eq!(
        kinds,
        [
            PatchKind::Island { site_len: 6 },
            PatchKind::InPlace,
            PatchKind::Island { site_len: 3 },
        ]
    );
    // clzero took the mov after it into the island.
    assert_eq!(plan.patches[2].expect, [&CLZERO[..], &MOV_RAX_RCX].concat());
    let loaded = load_with(&file, &plan, None, Placement::Moved).unwrap();
    let base = loaded.base();
    assert_ne!(base, TestPe::IMAGE_BASE);
    // TestPe's first relocated pointer names .text.
    // SAFETY: .data is mapped read-write while `loaded` lives.
    let pointer = unsafe { *((base + u64::from(TestPe::DATA_RVA)) as *const u64) };
    assert_eq!(pointer, base + u64::from(TestPe::TEXT_RVA));
    // SAFETY: the test image follows the Win64 ABI.
    let outcome = unsafe { loaded.run() }.unwrap();
    assert_eq!(outcome, Outcome::Exited(INSERTED));
    // SAFETY: as above.
    let line =
        unsafe { std::slice::from_raw_parts((base + u64::from(LINE_RVA)) as *const u8, LINE) };
    assert!(line.iter().all(|&b| b == 0), "{line:02x?}");
    let banner = loaded.banner();
    assert!(
        banner.contains("(moved); 3 patches (TLS 0, in place 1, island 2, trap 0; sweep-only 0); arena 0x2000 bytes (trampolines 0x1000, island 0x1000)"),
        "{banner}"
    );
}
