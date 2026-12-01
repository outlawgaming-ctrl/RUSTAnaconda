//! Site tests: each kind of site the scan records, on hand-assembled code.

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_scan::census::{iat_by_dll, isa_by_feature, special_by_kind, unknown_teb_accesses};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::site::{Access, IatKind, Origin, Segment, SpecialKind, TebForm};
use anaconda_scan::teb::SELF_WINDOW;
use common::*;
use iced_x86::CpuidFeature;

#[test]
fn teb_accesses_by_offset_form_and_access() {
    let code = Asm::new()
        .raw(MOV_RAX_GS_58)
        .raw(MOV_RCX_GS_RAX_10)
        .raw(MOV_EAX_GS_1234)
        .raw(MOV_RAX_FS_0)
        .raw(MOV_GS_68_EAX)
        .raw(MOV_RCX_GS_INDEXED)
        .raw(GS_NOP)
        .raw(RET);
    let scan = scan_code(&code);
    let got: Vec<_> = scan
        .sites
        .teb
        .iter()
        .map(|s| (s.segment, s.form, s.offset, s.access, s.len))
        .collect();
    assert_eq!(
        got,
        [
            (Segment::Gs, TebForm::Absolute, 0x58, Access::Read, 9),
            (Segment::Gs, TebForm::BaseDisp, 0x10, Access::Read, 5),
            (Segment::Gs, TebForm::Absolute, 0x1234, Access::Read, 8),
            (Segment::Fs, TebForm::Absolute, 0, Access::Read, 9),
            (Segment::Gs, TebForm::Absolute, 0x68, Access::Write, 8),
            (Segment::Gs, TebForm::Indexed, 0x1480, Access::Read, 9),
        ]
    );
    assert_eq!(scan.sites.teb[0].rva, TestPe::TEXT_RVA);
    assert!(scan.sites.teb.iter().all(|s| s.origin == Origin::Descent));
    // gs:[0x1234] and fs:[0] are not listed offsets; gs:[rax+0x10] and
    // gs:[rax+rdx*8+0x1480] have offsets that depend on registers.
    assert_eq!(unknown_teb_accesses(&scan), 4);
}

#[test]
fn every_gs_form_but_a_listed_disp32_is_unknown() {
    let unknown = |code: Asm| {
        let scan = scan_code(&code.raw(RET));
        assert_eq!(scan.sites.teb.len(), 1);
        (scan.sites.teb[0].form, unknown_teb_accesses(&scan))
    };
    assert_eq!(
        unknown(Asm::new().raw(MOV_RAX_GS_58)),
        (TebForm::Absolute, 0)
    );
    assert_eq!(
        unknown(Asm::new().raw(MOV_RCX_GS_RAX_10)),
        (TebForm::BaseDisp, 1)
    );
    assert_eq!(
        unknown(Asm::new().raw(MOV_RCX_GS_INDEXED)),
        (TebForm::Indexed, 1)
    );
    assert_eq!(
        unknown(Asm::new().rel32(MOV_RAX_GS_RIP, TestPe::DATA_RVA)),
        (TebForm::RipRelative, 1)
    );
    assert_eq!(unknown(Asm::new().raw(LODS_GS)), (TebForm::String, 1));
    assert_eq!(
        unknown(Asm::new().raw(MOV_RAX_FS_RCX_8)),
        (TebForm::BaseDisp, 1)
    );
}

#[test]
fn a_teb_offset_above_4_gib_is_not_its_low_bits() {
    let scan = scan_code(&Asm::new().raw(MOV_RAX_GS_FAR_58).raw(RET));
    let s = &scan.sites.teb[0];
    assert_eq!((s.form, s.offset, s.len), (TebForm::FarAbsolute, 0x58, 11));
    assert_eq!(unknown_teb_accesses(&scan), 1);
    // The same moffs64 form below 4 GiB is field 0x58.
    let scan = scan_code(&Asm::new().raw(MOV_RAX_GS_MOFFS_58).raw(RET));
    let s = &scan.sites.teb[0];
    assert_eq!((s.form, s.offset), (TebForm::Absolute, 0x58));
    assert_eq!(unknown_teb_accesses(&scan), 0);
}

#[test]
fn a_teb_field_read_through_the_self_pointer_is_found() {
    let code = Asm::new()
        .raw(MOV_RAX_GS_30)
        .raw(NOP)
        .raw(MOV_RCX_RAX_58)
        .raw(RET);
    let scan = scan_code(&code);
    let via: Vec<_> = scan
        .sites
        .teb
        .iter()
        .filter(|s| s.form == TebForm::ViaSelf)
        .map(|s| (s.rva, s.offset, s.access))
        .collect();
    assert_eq!(via, [(text(10), 0x58, Access::Read)]);
    // The self load itself is a listed offset; the read through it is not.
    assert_eq!(unknown_teb_accesses(&scan), 1);
}

#[test]
fn an_indexed_read_through_the_self_pointer_is_found() {
    // As the base (an inline TlsSlots[rdx] read), and as the index.
    for read in [MOV_RCX_RAX_INDEXED, MOV_RCX_RDX_RAX_INDEXED] {
        let code = Asm::new().raw(MOV_RAX_GS_30).raw(read).raw(RET);
        let scan = scan_code(&code);
        let via: Vec<_> = scan
            .sites
            .teb
            .iter()
            .filter(|s| s.segment == Segment::Gs && s.rva != TestPe::TEXT_RVA)
            .map(|s| (s.rva, s.form, s.offset))
            .collect();
        assert_eq!(via, [(text(9), TebForm::ViaSelfIndexed, 0x1480)]);
        assert_eq!(unknown_teb_accesses(&scan), 1);
    }
}

#[test]
fn only_a_load_of_the_self_pointer_starts_tracking() {
    // cmp reads gs:[0x30] but rax keeps what it held.
    let code = Asm::new().raw(CMP_RAX_GS_30).raw(MOV_RCX_RAX_8).raw(RET);
    let scan = scan_code(&code);
    assert_eq!(scan.sites.teb.len(), 1);
    assert_eq!(scan.sites.teb[0].form, TebForm::Absolute);
}

#[test]
fn self_pointer_tracking_stops_when_the_register_is_written() {
    let code = Asm::new()
        .raw(MOV_RAX_GS_30)
        .raw(MOV_RAX_RBX)
        .raw(MOV_RCX_RAX_58)
        .raw(RET);
    let scan = scan_code(&code);
    assert!(scan.sites.teb.iter().all(|s| s.form != TebForm::ViaSelf));
}

#[test]
fn self_pointer_tracking_stops_after_its_window() {
    let window = usize::from(SELF_WINDOW);
    let with_nops = |n| {
        let code = Asm::new()
            .raw(MOV_RAX_GS_30)
            .repeat(NOP, n)
            .raw(MOV_RCX_RAX_58)
            .raw(RET);
        scan_code(&code)
            .sites
            .teb
            .iter()
            .filter(|s| s.form == TebForm::ViaSelf)
            .count()
    };
    assert_eq!(with_nops(window - 1), 1);
    assert_eq!(with_nops(window), 0);
}

/// `mov rax, gs:[0x30]`, then `branch` to the `ret` after `mov rcx,
/// [rax+0x58]`: how many TEB reads through the self pointer are found.
fn via_self_after(branch: &[u8]) -> usize {
    let start = Asm::new().raw(MOV_RAX_GS_30);
    let end = start.here() + branch.len() as u32 + 4 + MOV_RCX_RAX_58.len() as u32;
    let code = start.rel32(branch, end).raw(MOV_RCX_RAX_58).raw(RET);
    scan_code(&code)
        .sites
        .teb
        .iter()
        .filter(|s| s.form == TebForm::ViaSelf)
        .count()
}

/// `je rel32`
const JE_REL32: &[u8] = &[0x0f, 0x84];

#[test]
fn self_pointer_tracking_goes_past_a_conditional_branch() {
    assert_eq!(via_self_after(JE_REL32), 1);
}

#[test]
fn self_pointer_tracking_stops_at_a_call() {
    assert_eq!(via_self_after(CALL_REL), 0);
}

#[test]
fn isa_extensions_are_classed_and_checked_against_the_host() {
    let code = Asm::new()
        .raw(INSERTQ)
        .raw(EXTRQ)
        .raw(CLZERO)
        .raw(MONITORX)
        .raw(MWAITX)
        .raw(RDPID)
        .raw(CLWB)
        .raw(SHA1MSG1)
        .raw(VADDPS_ZMM)
        .raw(BLCFILL)
        .raw(VPCMOV)
        .raw(VFMADDPS)
        .raw(BEXTR)
        .raw(RET);
    let scan = scan_code(&code);
    let features: Vec<_> = isa_by_feature(&scan)
        .into_iter()
        .map(|(f, c)| (f, c.sites.descent))
        .collect();
    use CpuidFeature as F;
    let mut want = vec![
        (F::SSE4A, 2),
        (F::CLZERO, 1),
        (F::MONITORX, 2),
        (F::RDPID, 1),
        (F::CLWB, 1),
        (F::SHA, 1),
        (F::AVX512F, 1),
        (F::TBM, 1),
        (F::XOP, 1),
        (F::FMA4, 1),
    ];
    want.sort();
    assert_eq!(features, want);
    // BMI1's bextr is baseline: twelve sites, not thirteen.
    assert_eq!(scan.sites.isa.len(), 12);
    // A host with RDPID, CLWB and SHA (current Intel parts) runs only
    // those.
    let host = HostIsa::with(&[F::RDPID, F::CLWB, F::SHA]);
    let cannot: Vec<_> = scan
        .sites
        .isa
        .iter()
        .filter(|s| !host.runs(s.code))
        .map(|s| anaconda_scan::census::mnemonic(s.code))
        .collect();
    assert_eq!(
        cannot,
        [
            "insertq", "extrq", "clzero", "monitorx", "mwaitx", "vaddps", "blcfill", "vpcmov",
            "vfmaddps"
        ]
    );
}

#[test]
fn features_past_x86_64_v3_are_sites_checked_against_the_host() {
    let code = Asm::new().raw(ADCX).raw(AESENC).raw(PCLMULQDQ).raw(RET);
    let scan = scan_code(&code);
    let features: Vec<_> = isa_by_feature(&scan).into_keys().collect();
    use CpuidFeature as F;
    assert_eq!(features, [F::ADX, F::AES, F::PCLMULQDQ]);
    let v3 = HostIsa::default();
    assert!(scan.sites.isa.iter().all(|s| !v3.runs(s.code)));
    let zen2 = HostIsa::with(&[F::ADX, F::AES, F::PCLMULQDQ]);
    assert!(scan.sites.isa.iter().all(|s| zen2.runs(s.code)));
}

#[test]
fn special_instructions_are_found() {
    let code = Asm::new()
        .raw(SYSCALL)
        .raw(SYSENTER)
        .raw(CPUID)
        .raw(RDTSC)
        .raw(RDTSCP)
        .raw(XGETBV)
        .raw(CLI)
        .raw(IN_AL_DX)
        .raw(INT_2C)
        // int 0x29 ends the path: what follows is not reached.
        .raw(INT_29)
        .raw(SYSCALL);
    let scan = scan_code(&code);
    let kinds: Vec<_> = scan.sites.special.iter().map(|s| s.kind).collect();
    assert_eq!(
        kinds,
        [
            SpecialKind::Syscall,
            SpecialKind::Sysenter,
            SpecialKind::Cpuid,
            SpecialKind::Rdtsc,
            SpecialKind::Rdtscp,
            SpecialKind::Xgetbv,
            SpecialKind::Privileged,
            SpecialKind::Privileged,
            SpecialKind::Int(0x2c),
            SpecialKind::FastFail,
        ]
    );
    let privileged: Vec<_> = special_by_kind(&scan)
        .into_keys()
        .filter(|(k, _)| *k == SpecialKind::Privileged)
        .map(|(_, name)| name)
        .collect();
    assert_eq!(privileged, ["cli", "in"]);
}

#[test]
fn int3_in_code_is_a_site_and_padding_is_not() {
    // test eax, eax; je over; int3; over: ret; int3; int3
    let start = Asm::new().raw(TEST_EAX);
    let over = start.here() + 2 + 1;
    let code = start
        .rel8(JE_REL8, over)
        .raw(INT3)
        .raw(RET)
        .raw(INT3)
        .raw(INT3);
    let scan = scan_code(&code);
    let int3: Vec<_> = scan
        .sites
        .special
        .iter()
        .filter(|s| s.kind == SpecialKind::Int3)
        .map(|s| s.rva)
        .collect();
    assert_eq!(int3, [text(4)]);
}

#[test]
fn int3_after_a_call_or_next_to_another_is_padding() {
    // call f; int3 (a call that does not return, then padding)
    // f: nop; int3; int3 (a run of padding)
    let start = Asm::new();
    let f = start.here() + 5 + 1;
    let code = start
        .rel32(CALL_REL, f)
        .raw(INT3)
        .raw(NOP)
        .raw(INT3)
        .raw(INT3);
    let scan = scan_code(&code);
    assert!(scan
        .sites
        .special
        .iter()
        .all(|s| s.kind != SpecialKind::Int3));
}

#[test]
fn a_run_starting_on_the_last_int3_of_a_run_is_padding() {
    // ret; int3; int3 <- a relocated pointer; nop; ret
    let code = Asm::new().raw(RET).raw(INT3).raw(INT3).raw(NOP).raw(RET);
    let mut f = TestPe::new().with_code(code.bytes()).build();
    anaconda_loader::testpe::put64(
        &mut f,
        anaconda_loader::testpe::data_file(TestPe::DATA_RVA),
        TestPe::IMAGE_BASE + u64::from(text(2)),
    );
    let scan = scan_file(&f);
    assert_eq!(scan.walk.instructions.descent, 2, "ret, then the int3");
    assert!(scan.sites.special.is_empty());
}

/// Code reaching xmem.dll's two slots, Ordinals.dll's slot and the
/// delay-loaded Late.dll's slot in every way the scan knows, and one
/// `call [rip+X]` through a pointer that is not an import slot.
fn import_code() -> Asm {
    let alloc = TestPe::SLOTS_RVA;
    let free = TestPe::SLOTS_RVA + 8;
    // A thunk at .text + 0x80: jmp [rip+XMemFree]; and one at + 0x90 that
    // jumps through a pointer that is not an import slot.
    let thunk = text(0x80);
    let not_a_thunk = text(0x90);
    Asm::new()
        .rel32(CALL_REL, not_a_thunk)
        .rel32(CALL_RIP, alloc)
        .rel32(MOV_RAX_RIP, free)
        .rel32(CALL_RIP, TestPe::ORDINAL_SLOT_RVA)
        .rel32(CALL_RIP, TestPe::DELAY_SLOT_RVA)
        .rel32(CALL_RIP, TestPe::DATA_RVA)
        .rel32(CALL_REL, thunk)
        .rel32(JMP_REL, thunk)
        .pad_to(thunk)
        .rel32(JMP_RIP, free)
        .pad_to(not_a_thunk)
        .rel32(JMP_RIP, TestPe::DATA_RVA)
}

#[test]
fn import_sites_by_kind_and_dll() {
    let file = TestPe::new()
        .with_imports()
        .with_code(import_code().bytes())
        .build();
    let exe = anaconda_loader::Executable::parse(&file).unwrap();
    let scan = anaconda_scan::scan(&exe, &anaconda_scan::Caps::default()).unwrap();
    let sites: Vec<_> = scan
        .sites
        .iat
        .iter()
        .map(|s| (s.kind, s.slot_rva, s.len))
        .collect();
    let free = TestPe::SLOTS_RVA + 8;
    assert_eq!(
        sites,
        [
            (IatKind::Call, TestPe::SLOTS_RVA, 6),
            (IatKind::Load, free, 7),
            (IatKind::Call, TestPe::ORDINAL_SLOT_RVA, 6),
            (IatKind::Call, TestPe::DELAY_SLOT_RVA, 6),
            (IatKind::CallViaThunk, free, 5),
            (IatKind::JmpViaThunk, free, 5),
            (IatKind::Jmp, free, 6),
        ]
    );
    let by_dll = iat_by_dll(&exe, &scan);
    let dlls: Vec<_> = by_dll
        .iter()
        .map(|(d, c)| (d.as_str(), c.total()))
        .collect();
    assert_eq!(
        dlls,
        [("late.dll", 1), ("ordinals.dll", 1), ("xmem.dll", 5)]
    );
    assert_eq!(by_dll["xmem.dll"].functions["xmem.dll!XMemFree"], 4);
}
