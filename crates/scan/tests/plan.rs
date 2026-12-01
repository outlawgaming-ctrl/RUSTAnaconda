//! Patch plan tests on hand-assembled code: which sites become which
//! patches, and each refusal rule, every one shown both ways (refused, and
//! planned once the reason is gone).

mod common;

use anaconda_loader::testpe::{self, put16, put32, TestPe};
use anaconda_loader::Executable;
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{self, PatchKind, PatchPlan, PlanError, Reason, SiteClass, INT3};
use anaconda_scan::{scan, Caps};
use common::*;
use iced_x86::CpuidFeature;

/// `push rbx`
const PUSH_RBX: &[u8] = &[0x53];
/// `sub rsp, 0x28`
const SUB_RSP_28: &[u8] = &[0x48, 0x83, 0xec, 0x28];
/// `lea rax, gs:[0x58]`: names the field without reading it.
const LEA_RAX_GS_58: &[u8] = &[0x65, 0x48, 0x8d, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
/// `mov eax, 1`: five bytes that run the same anywhere.
const MOV_EAX_1: &[u8] = &[0xb8, 0x01, 0x00, 0x00, 0x00];
/// `insertq xmm0, xmm1, 0x10, 0x38`: 16 bits at bit 56 runs past bit 63.
const INSERTQ_UNDEFINED: &[u8] = &[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x38];
/// UNWIND_INFO version 2 and its epilog descriptor op (UWOP_EPILOG).
const UNWIND_V2: u8 = 2;
const UWOP_EPILOG: u16 = 6;
/// The first epilog descriptor's flag: an epilog ends the function.
const EPILOG_AT_END: u16 = 1;
/// Function 0's prolog codes in [`TestPe::with_pdata`]: `sub rsp, 0x28`
/// ending at 5 and `push rbx` ending at 1, as unwind code slots.
const PLAIN_PROLOG: [u16; 2] = [0x4205, 0x3001];
/// `add rsp, 0x28` and `pop rbx`: function 0's epilog before its `ret`.
const ADD_RSP_28: &[u8] = &[0x48, 0x83, 0xc4, 0x28];
const POP_RBX: &[u8] = &[0x5b];
/// `mov rax, imm64` with a zero immediate, which a relocation may cover.
const MOV_RAX_IMM64_0: &[u8] = &[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0];
/// Offset of that immediate in the instruction.
const IMM64_OFFSET: u32 = 2;
/// `mov eax, [rcx]`: may fault.
const MOV_EAX_RCX: &[u8] = &[0x8b, 0x01];
/// `div ecx`: faults on zero.
const DIV_ECX: &[u8] = &[0xf7, 0xf1];
/// `addsd xmm0, xmm1`: SSE, which can raise an unmasked exception.
const ADDSD: &[u8] = &[0xf2, 0x0f, 0x58, 0xc1];
/// `wrfsbase rax` and `wrgsbase rax`: write the segment bases the host
/// and the TLS rewrite rely on.
const WRFSBASE_RAX: &[u8] = &[0xf3, 0x48, 0x0f, 0xae, 0xd0];
const WRGSBASE_RAX: &[u8] = &[0xf3, 0x48, 0x0f, 0xae, 0xd8];
/// `add rax, 0x40`: general registers and an immediate.
const ADD_RAX_40: &[u8] = &[0x48, 0x83, 0xc0, 0x40];
/// `nop dword [rax]`: a memory operand that touches no memory.
const NOP_DWORD_RAX: &[u8] = &[0x0f, 0x1f, 0x00];
/// `jmp rcx` with REX.W: a tail call by the x64 unwind convention.
const REX_W_JMP_RCX: &[u8] = &[0x48, 0xff, 0xe1];
/// `pop rax; add [rax], al; add [rax], al`: how descent decodes the
/// displacement of a `gs:[0x58]` read and one zero byte after it.
const POP_RAX_ADD_ADD: &[u8] = &[0x58, 0x00, 0x00, 0x00, 0x00];
/// The relocation type that is padding (IMAGE_REL_BASED_ABSOLUTE).
const RELOC_PADDING: u16 = 0;

/// The plan of `file` for a host with `features`, or its refusal.
fn plan_with(file: &[u8], features: &[CpuidFeature]) -> Result<PatchPlan, PlanError> {
    let exe = Executable::parse(file).unwrap();
    let scanned = scan(&exe, &Caps::default()).unwrap();
    plan::build(&exe, &scanned, &HostIsa::with(features))
}

/// The plan of `file` for a host with no extensions.
fn plan_of(file: &[u8]) -> PatchPlan {
    plan_with(file, &[]).unwrap_or_else(|e| panic!("{e}"))
}

/// The refusals of `file`'s plan, as (rva, class, reason).
fn refusals(file: &[u8]) -> Vec<(u32, SiteClass, Reason)> {
    match plan_with(file, &[]) {
        Err(PlanError::Refused(p)) => p
            .refusals
            .iter()
            .map(|r| (r.rva, r.class, r.reason))
            .collect(),
        other => panic!("expected refusals, got {other:?}"),
    }
}

fn kinds(plan: &PatchPlan) -> Vec<(u32, PatchKind)> {
    plan.patches.iter().map(|p| (p.rva, p.kind)).collect()
}

fn with_pdata(code: &Asm) -> Vec<u8> {
    TestPe::new().with_pdata().with_code(code.bytes()).build()
}

#[test]
fn every_tls_form_is_planned_with_its_displacement() {
    let code = Asm::new()
        .raw(MOV_RAX_GS_58)
        .raw(MOV_RAX_GS_MOFFS_58)
        .raw(RET);
    let plan = plan_of(TestPe::new().with_code(code.bytes()).build().as_slice());
    assert_eq!(
        kinds(&plan),
        [
            (
                text(0),
                PatchKind::TlsSlot {
                    disp_offset: 5,
                    disp_size: 4
                }
            ),
            (
                text(9),
                PatchKind::TlsSlot {
                    disp_offset: 3,
                    disp_size: 8
                }
            ),
        ]
    );
    assert_eq!(plan.patches[0].expect, MOV_RAX_GS_58);
    assert_eq!(plan.tls_sites(), [text(0), text(9)]);
}

#[test]
fn teb_accesses_the_rewrite_cannot_know_are_refused() {
    let code = Asm::new()
        .raw(MOV_EAX_GS_1234)
        .raw(LEA_RAX_GS_58)
        .raw(MOV_RAX_GS_30)
        .raw(MOV_RCX_RAX_58)
        .raw(MOV_RCX_GS_RAX_10)
        .raw(MOV_RAX_FS_0)
        .raw(RET);
    let at = |n: usize| text(n as u32);
    let (a, b, c) = (
        MOV_EAX_GS_1234.len(),
        LEA_RAX_GS_58.len(),
        MOV_RAX_GS_30.len(),
    );
    let d = MOV_RCX_RAX_58.len();
    let e = MOV_RCX_GS_RAX_10.len();
    assert_eq!(
        refusals(&TestPe::new().with_code(code.bytes()).build()),
        [
            // gs:[0x1234]: not a listed field.
            (at(0), SiteClass::Teb, Reason::UnknownTebAccess),
            // lea of gs:[0x58]: no read or write to redirect.
            (at(a), SiteClass::Tls, Reason::TlsNotRewritable),
            // gs:[0x30] itself is the listed Self field: left native.
            // [rax+0x58] after it: the TLS pointer through Self.
            (at(a + b + c), SiteClass::Tls, Reason::TlsNotRewritable),
            // gs:[rax+0x10]: the offset depends on rax.
            (at(a + b + c + d), SiteClass::Teb, Reason::UnknownTebAccess),
            // fs: is foreign to x64 code.
            (
                at(a + b + c + d + e),
                SiteClass::Teb,
                Reason::UnknownTebAccess
            ),
        ]
    );
}

/// The sites of `plan`'s patches that rest on the sweep alone.
fn sweep_only(plan: &PatchPlan) -> Vec<u32> {
    plan.patches
        .iter()
        .filter(|p| p.sweep_only)
        .map(|p| p.rva)
        .collect()
}

#[test]
fn a_tls_site_only_the_sweep_found_is_planned_as_sweep_only() {
    // Function 2 (.text + 0x20) has no prolog of its own; descent from its
    // start stops at the ret, the sweep goes on.
    let swept = Asm::new()
        .pad_to(text(0x20))
        .raw(RET)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    let plan = plan_of(&with_pdata(&swept));
    assert_eq!(plan.tls_sites(), [text(0x21)]);
    assert_eq!(sweep_only(&plan), [text(0x21)]);
    assert_eq!(plan.counts().sweep_only, 1);
    let reached = Asm::new().pad_to(text(0x20)).raw(MOV_RAX_GS_58).raw(RET);
    let plan = plan_of(&with_pdata(&reached));
    assert_eq!(plan.tls_sites(), [text(0x20)]);
    assert!(sweep_only(&plan).is_empty());
}

#[test]
fn a_sweep_only_tls_site_in_a_prolog_is_refused_for_the_prolog() {
    // Function 0's prolog is 5 bytes; the ret ends descent at once.
    let inside = Asm::new().raw(RET).raw(MOV_RAX_GS_58).raw(RET);
    assert_eq!(
        refusals(&with_pdata(&inside)),
        [(
            text(1),
            SiteClass::Tls,
            Reason::InProlog { function: text(0) }
        )]
    );
    let after = Asm::new()
        .raw(RET)
        .repeat(NOP, 4)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    assert_eq!(sweep_only(&plan_of(&with_pdata(&after))), [text(5)]);
}

#[test]
fn a_sweep_only_tls_site_holding_a_relocation_is_refused_for_it() {
    // Past function 0's prolog and its ret, over .text + 8 .. 16.
    let code = Asm::new()
        .raw(PUSH_RBX)
        .raw(SUB_RSP_28)
        .raw(RET)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    let mut f = TestPe::new()
        .with_pdata()
        .reloc_type(RELOC_PADDING)
        .with_code(code.bytes())
        .build();
    let unrelocated = f.clone();
    put32(&mut f, testpe::RELOC_FILE, TestPe::TEXT_RVA);
    assert_eq!(refusals(&f), [(text(6), SiteClass::Tls, Reason::Relocated)]);
    assert_eq!(sweep_only(&plan_of(&unrelocated)), [text(6)]);
}

#[test]
fn a_sweep_only_tls_site_running_into_a_decoded_instruction_is_refused() {
    // Function 2 (.text + 0x20) jumps over the site's first 5 bytes, so
    // descent decodes its displacement `58 00 00 00` as `pop rax` and
    // `add [rax], al` twice; the sweep then decodes the site over them.
    const SITE: u32 = 0x22;
    let (head, displacement) = MOV_RAX_GS_58.split_at(5);
    assert!(POP_RAX_ADD_ADD.starts_with(displacement));
    let into_site = Asm::new()
        .pad_to(text(0x20))
        .raw(&[JMP_REL8, head.len() as u8])
        .raw(head)
        .raw(POP_RAX_ADD_ADD)
        .raw(RET);
    match plan_with(&with_pdata(&into_site), &[]) {
        Err(PlanError::Refused(p)) => {
            let refused: Vec<_> = p
                .refusals
                .iter()
                .map(|r| (r.rva, r.class, r.reason))
                .collect();
            assert_eq!(
                refused,
                [(text(SITE), SiteClass::Tls, Reason::OverlapsDecoded)]
            );
            assert!(sweep_only(&p).is_empty());
        }
        other => panic!("expected the overlapping site refused, got {other:?}"),
    }
    // Jumping past the whole site leaves its bytes to the sweep alone.
    let past_site = Asm::new()
        .pad_to(text(0x20))
        .raw(&[JMP_REL8, MOV_RAX_GS_58.len() as u8])
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    assert_eq!(sweep_only(&plan_of(&with_pdata(&past_site))), [text(SITE)]);
}

#[test]
fn a_site_behind_a_jump_table_only_the_whole_function_shows_is_planned() {
    // The mask bounds the index; no compare does, so only the
    // function-wide analysis resolves the table.
    let (code, cases) = flow_cases(masked_switch(), 4);
    let file = flow_file(&code, &cases);
    assert_eq!(plan_of(&file).tls_sites(), [cases[3]]);
}

#[test]
fn a_sweep_isa_site_is_refused_too() {
    let swept = Asm::new().pad_to(text(0x20)).raw(RET).raw(INSERTQ).raw(RET);
    assert_eq!(
        refusals(&with_pdata(&swept)),
        [(text(0x21), SiteClass::Isa, Reason::SweepOnly)]
    );
}

#[test]
fn a_site_in_a_prolog_is_refused() {
    // Function 0's prolog is 5 bytes: push rbx; sub rsp, 0x28.
    let inside = Asm::new().raw(PUSH_RBX).raw(MOV_RAX_GS_58).raw(RET);
    assert_eq!(
        refusals(&with_pdata(&inside)),
        [(
            text(1),
            SiteClass::Tls,
            Reason::InProlog { function: text(0) }
        )]
    );
    let after = Asm::new()
        .raw(PUSH_RBX)
        .raw(SUB_RSP_28)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    assert_eq!(plan_of(&with_pdata(&after)).tls_sites(), [text(5)]);
}

/// The file with function 0's unwind info made version 2 with `epilogs`
/// (unwind code slots) before its prolog codes.
fn with_epilogs(code: &Asm, epilogs: &[u16]) -> Vec<u8> {
    let mut f = with_pdata(code);
    let at = testpe::rdata_file(testpe::UNWIND_PLAIN);
    let slots: Vec<u16> = epilogs.iter().chain(&PLAIN_PROLOG).copied().collect();
    f[at] = UNWIND_V2;
    f[at + 2] = slots.len() as u8;
    for (i, slot) in slots.iter().enumerate() {
        put16(&mut f, at + 4 + 2 * i, *slot);
    }
    f
}

/// An epilog descriptor slot: `offset` byte and op info `info`.
fn epilog(offset: u16, info: u16) -> u16 {
    offset | UWOP_EPILOG << 8 | info << 12
}

#[test]
fn a_site_in_a_version_2_epilog_is_refused() {
    // Function 0 is .text + 0..0x10; the site is its bytes 7..0x10.
    let code = Asm::new()
        .raw(PUSH_RBX)
        .raw(SUB_RSP_28)
        .raw(NOP)
        .raw(NOP)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    let in_epilog = [(
        text(7),
        SiteClass::Tls,
        Reason::InEpilog { function: text(0) },
    )];
    // A 1-byte epilog at the function's end overlaps the site's last byte.
    assert_eq!(
        refusals(&with_epilogs(&code, &[epilog(1, EPILOG_AT_END)])),
        in_epilog
    );
    // A 2-byte epilog 9 bytes before the end overlaps its start.
    let listed = [epilog(2, 0), epilog(9, 0)];
    assert_eq!(refusals(&with_epilogs(&code, &listed)), in_epilog);
    // An epilog 0x0b bytes before the end ends at the site's start.
    let before = [epilog(2, 0), epilog(0x0b, 0)];
    assert_eq!(
        plan_of(&with_epilogs(&code, &before)).tls_sites(),
        [text(7)]
    );
}

#[test]
fn a_sweep_only_tls_site_in_a_version_2_epilog_is_refused_for_it() {
    // The ret ends descent at once; the site is function 0's bytes 5..0x0e,
    // past its 5-byte prolog.
    let code = Asm::new()
        .raw(RET)
        .repeat(NOP, 4)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    // A 2-byte epilog 0x0b bytes before the end overlaps the site's start.
    let over = [epilog(2, 0), epilog(0x0b, 0)];
    assert_eq!(
        refusals(&with_epilogs(&code, &over)),
        [(
            text(5),
            SiteClass::Tls,
            Reason::InEpilog { function: text(0) }
        )]
    );
    // One 0x0d bytes before the end ends at the site's start.
    let before = [epilog(2, 0), epilog(0x0d, 0)];
    assert_eq!(
        sweep_only(&plan_of(&with_epilogs(&code, &before))),
        [text(5)]
    );
}

#[test]
fn a_site_holding_a_relocation_is_refused() {
    let code = Asm::new().raw(MOV_RAX_GS_58).raw(RET);
    let mut f = TestPe::new().with_code(code.bytes()).build();
    // Move TestPe's relocation block (entries at +0 and +8) onto .text.
    put32(&mut f, testpe::RELOC_FILE, TestPe::TEXT_RVA);
    assert_eq!(refusals(&f), [(text(0), SiteClass::Tls, Reason::Relocated)]);
}

#[test]
fn isa_sites_get_an_island_a_trap_or_bytes_in_place() {
    let code = Asm::new()
        .raw(INSERTQ) // 6 bytes: its own room for the jump
        .raw(CLZERO)
        .raw(MOV_EAX_1) // moved into the island with it
        .raw(MWAITX)
        .raw(MONITORX)
        .raw(CLZERO)
        .raw(RET); // a ret cannot move: a trap
    let plan = plan_of(&TestPe::new().with_code(code.bytes()).build());
    let at = |n: usize| text(n as u32);
    let clzero_2 = 6 + 3 + 5 + 3 + 3;
    assert_eq!(
        kinds(&plan),
        [
            (at(0), PatchKind::Island { site_len: 6 }),
            (at(6), PatchKind::Island { site_len: 3 }),
            (at(14), PatchKind::InPlace),
            (at(17), PatchKind::InPlace),
            (at(clzero_2), PatchKind::Trap),
        ]
    );
    assert_eq!(plan.patches[1].expect, [CLZERO, MOV_EAX_1].concat());
    assert!(plan.patches[1].replace.ends_with(MOV_EAX_1));
    assert_eq!(plan.patches[2].replace, [0xf3, 0x90, 0x90]);
    assert_eq!(plan.patches[4].replace, [INT3, 0x01, 0xfc]);
    assert_eq!(plan.trap_sites(), [at(clzero_2)]);
    let c = plan.counts();
    assert_eq!(
        (c.island, c.in_place, c.trap, c.relocated_bytes),
        (2, 2, 1, 5)
    );
    assert_eq!(PatchPlan::from_json(&plan.to_json()).unwrap(), plan);
}

#[test]
fn the_island_stops_before_a_branch_target() {
    // je to `target`; clzero; nop; nop; nop; ret. clzero needs the two
    // nops after it: a target at the second one makes it a trap.
    let plan_for_target = |target_nop: u32| {
        let clzero_at = text(2);
        let target = clzero_at + 3 + target_nop;
        let code = Asm::new()
            .rel8(JE_REL8, target)
            .raw(CLZERO)
            .repeat(NOP, 3)
            .raw(RET);
        let plan = plan_of(&TestPe::new().with_code(code.bytes()).build());
        assert_eq!(plan.patches.len(), 1);
        plan.patches[0].kind
    };
    assert_eq!(plan_for_target(1), PatchKind::Trap);
    assert_eq!(plan_for_target(2), PatchKind::Island { site_len: 3 });
    // A target inside the site itself.
    let into_site = Asm::new()
        .rel8(JE_REL8, text(2) + 1)
        .raw(CLZERO)
        .repeat(NOP, 3)
        .raw(RET);
    let plan = plan_of(&TestPe::new().with_code(into_site.bytes()).build());
    assert_eq!(kinds(&plan), [(text(2), PatchKind::Trap)]);
    // A loop back to a nop already decoded: clzero; nop; L: nop; nop;
    // je L; ret.
    let looped = |back_to: u32| {
        let code = Asm::new().raw(CLZERO).repeat(NOP, 3);
        let code = code.rel8(JE_REL8, text(back_to)).raw(RET);
        plan_of(&TestPe::new().with_code(code.bytes()).build()).patches[0].kind
    };
    assert_eq!(looped(4), PatchKind::Trap);
    assert_eq!(looped(5), PatchKind::Island { site_len: 3 });
}

#[test]
fn the_island_takes_no_instruction_that_does_not_run_the_same_moved() {
    let island_or_trap_with = |after: &[&[u8]], features: &[CpuidFeature]| {
        let code = Asm::new().raw(CLZERO).raw(&after.concat()).raw(RET);
        let plan = plan_with(&TestPe::new().with_code(code.bytes()).build(), features)
            .unwrap_or_else(|e| panic!("{e}"));
        plan.patches[0].kind
    };
    let island_or_trap = |after: &[&[u8]]| island_or_trap_with(after, &[]);
    let island = PatchKind::Island { site_len: 3 };
    // A rip-relative load names an address from where it is.
    let rip = Asm::new().rel32(MOV_RAX_RIP, TestPe::DATA_RVA);
    assert_eq!(island_or_trap(&[rip.bytes()]), PatchKind::Trap);
    // A gs access belongs to the TLS rewrite.
    assert_eq!(island_or_trap(&[MOV_RAX_GS_58]), PatchKind::Trap);
    // An instruction the host lacks is a site of its own.
    assert_eq!(island_or_trap(&[INSERTQ]), PatchKind::Trap);
    // A branch, and a jump (a tail call, so not an unseen entry).
    assert_eq!(island_or_trap(&[CALL_RAX]), PatchKind::Trap);
    assert_eq!(island_or_trap(&[REX_W_JMP_RCX]), PatchKind::Trap);
    // Bytes that do not decode.
    assert_eq!(island_or_trap(&[INVALID, NOP, NOP]), PatchKind::Trap);
    // What may fault in the island, where no unwind data covers it: a
    // load, the stack (push), a division, an SSE operation, a privileged
    // instruction, and implicit state (xgetbv, which has no operand).
    for faulting in [
        &[MOV_EAX_RCX][..],
        &[PUSH_RBX, NOP],
        &[DIV_ECX],
        &[ADDSD],
        &[IN_AL_DX, NOP],
        &[XGETBV],
    ] {
        assert_eq!(island_or_trap(faulting), PatchKind::Trap, "{faulting:02x?}");
    }
    // A write of a segment base, even on a host that has the instruction.
    for base_write in [WRFSBASE_RAX, WRGSBASE_RAX] {
        assert_eq!(
            island_or_trap_with(&[base_write], &[CpuidFeature::FSGSBASE]),
            PatchKind::Trap
        );
    }
    // General registers and immediates, and a nop whose memory operand
    // touches nothing, are taken.
    assert_eq!(island_or_trap(&[MOV_EAX_1]), island);
    assert_eq!(island_or_trap(&[ADD_RAX_40]), island);
    assert_eq!(island_or_trap(&[NOP_DWORD_RAX]), island);
}

#[test]
fn the_island_moves_nothing_where_the_walk_may_not_see_every_entry() {
    let island = PatchKind::Island { site_len: 3 };
    // No exception table: the code is one gap. An indirect jump the walk
    // could not resolve may land on the mov the island would take; a
    // REX.W jump is a tail call to another function.
    let in_gap = |tail: &[u8]| {
        let code = Asm::new().raw(CLZERO).raw(MOV_EAX_1).raw(tail);
        plan_of(&TestPe::new().with_code(code.bytes()).build()).patches[0].kind
    };
    assert_eq!(in_gap(JMP_RCX), PatchKind::Trap);
    assert_eq!(in_gap(REX_W_JMP_RCX), island);
    assert_eq!(in_gap(RET), island);
    // Function 0 is plain, function 1 has a handler (whose continuations
    // the unwinder enters), function 2 is chained to function 0.
    let function_0 = |then: Asm| {
        let code = Asm::new()
            .raw(PUSH_RBX)
            .raw(SUB_RSP_28)
            .raw(CLZERO)
            .raw(MOV_EAX_1)
            .raw(RET)
            .raw(then.bytes());
        plan_of(&with_pdata(&code)).patches[0].kind
    };
    assert_eq!(function_0(Asm::new()), island);
    let in_part = Asm::new().pad_to(text(0x20)).raw(JMP_RCX);
    assert_eq!(function_0(in_part), PatchKind::Trap);
    let in_other = Asm::new().pad_to(text(0x10)).raw(JMP_RCX);
    assert_eq!(function_0(in_other), island);
    let with_handler = Asm::new()
        .pad_to(text(0x10))
        .raw(SUB_RSP_28)
        .raw(CLZERO)
        .raw(MOV_EAX_1)
        .raw(RET);
    assert_eq!(
        kinds(&plan_of(&with_pdata(&with_handler))),
        [(text(0x14), PatchKind::Trap)]
    );
    // A site in the chained part, with the jump in its primary.
    let in_primary = Asm::new()
        .raw(PUSH_RBX)
        .raw(SUB_RSP_28)
        .raw(JMP_RCX)
        .pad_to(text(0x20))
        .raw(CLZERO)
        .raw(MOV_EAX_1)
        .raw(RET);
    assert_eq!(
        kinds(&plan_of(&with_pdata(&in_primary))),
        [(text(0x20), PatchKind::Trap)]
    );
}

/// A test file with `code` whose relocation block sits on .text with one
/// DIR64 entry, at .text + 8.
fn relocated_at_text_8(code: &Asm) -> Vec<u8> {
    let mut f = TestPe::new()
        .reloc_type(RELOC_PADDING)
        .with_code(code.bytes())
        .build();
    put32(&mut f, testpe::RELOC_FILE, TestPe::TEXT_RVA);
    f
}

#[test]
fn the_island_takes_no_relocated_or_epilog_bytes() {
    let island = PatchKind::Island { site_len: 3 };
    // clzero at 3 needs the mov after it, whose immediate is at 8.
    let code = Asm::new()
        .repeat(NOP, 3)
        .raw(CLZERO)
        .raw(MOV_RAX_IMM64_0)
        .raw(RET);
    assert_eq!(text(3 + 3) + IMM64_OFFSET, text(8));
    let plain = TestPe::new()
        .reloc_type(RELOC_PADDING)
        .with_code(code.bytes())
        .build();
    assert_eq!(plan_of(&plain).patches[0].kind, island);
    assert_eq!(
        plan_of(&relocated_at_text_8(&code)).patches[0].kind,
        PatchKind::Trap
    );
    // clzero at 5 needs the add after it, at 8, where an epilog starts.
    let code = Asm::new()
        .raw(PUSH_RBX)
        .raw(SUB_RSP_28)
        .raw(CLZERO)
        .raw(ADD_RSP_28)
        .raw(POP_RBX)
        .raw(RET);
    assert_eq!(plan_of(&with_pdata(&code)).patches[0].kind, island);
    // A 6-byte epilog 8 bytes before function 0's end (0x10).
    let epilog_at_8 = [epilog(6, 0), epilog(8, 0)];
    assert_eq!(
        plan_of(&with_epilogs(&code, &epilog_at_8)).patches[0].kind,
        PatchKind::Trap
    );
}

#[test]
fn a_relocation_starting_before_a_site_is_found() {
    // The relocation changes .text + 8 .. 16.
    let at = |site: usize| {
        let code = Asm::new()
            .repeat(NOP, site)
            .raw(CLZERO)
            .raw(MOV_EAX_1)
            .raw(RET);
        relocated_at_text_8(&code)
    };
    assert_eq!(
        refusals(&at(12)),
        [(text(12), SiteClass::Isa, Reason::Relocated)]
    );
    assert_eq!(
        plan_of(&at(16)).patches[0].kind,
        PatchKind::Island { site_len: 3 }
    );
}

#[test]
fn instructions_without_an_exact_replacement_are_refused() {
    let code = Asm::new().raw(RDPID).raw(INSERTQ_UNDEFINED).raw(RET);
    assert_eq!(
        refusals(&TestPe::new().with_code(code.bytes()).build()),
        [
            (text(0), SiteClass::Isa, Reason::NoExactReplacement),
            (
                text(RDPID.len() as u32),
                SiteClass::Isa,
                Reason::UndefinedFields { len: 16, index: 56 }
            ),
        ]
    );
}

#[test]
fn a_host_that_has_the_feature_runs_the_site_natively() {
    let code = Asm::new().raw(INSERTQ).raw(RET);
    let f = TestPe::new().with_code(code.bytes()).build();
    let plan = plan_with(&f, &[CpuidFeature::SSE4A]).unwrap();
    assert!(plan.patches.is_empty());
    assert_eq!(plan.native_features, ["SSE4A"]);
    // So a host without it cannot use the plan.
    let exe = Executable::parse(&f).unwrap();
    let sha = plan::exe_sha256(&exe);
    assert!(plan
        .check_for(&sha, &HostIsa::default())
        .unwrap_err()
        .contains("SSE4A"));
}

#[test]
fn the_summary_lists_patches_sweep_only_patches_and_every_refusal() {
    // Past the ret, the gs:[0x58] and the insertq are found by the sweep
    // alone, within function 2 (.text + 0x20 .. 0x30).
    let code = Asm::new()
        .pad_to(text(0x20))
        .raw(RET)
        .raw(MOV_RAX_GS_58)
        .raw(INSERTQ)
        .raw(RET);
    let Err(PlanError::Refused(p)) = plan_with(&with_pdata(&code), &[]) else {
        panic!("the swept insertq must be refused");
    };
    let rule = p.tls_slot_rule;
    let text = plan::render(&p, Some(rule.slot(2).unwrap()));
    for want in [
        "patches: 1 (TLS slot rewrites 1, in place 0, island jumps 0, traps 0)",
        "slot 2 is gs:[0x1490]",
        "sweep-only patches (counted as hatches at apply): 1",
        "rva 0x00001021 mov      9 bytes tls",
        "refusals: 1",
        "sweep only               1",
        "rva 0x0000102a insertq  6 bytes Isa: found only by the sweep",
        "PLAN REFUSED",
    ] {
        assert!(text.contains(want), "{want:?} missing from:\n{text}");
    }
}

#[test]
fn the_island_stops_before_the_next_function() {
    // clzero at .text + 0xc needs 5 bytes; function 1 starts at 0x10.
    const PROLOG: usize = 5;
    const FUNCTION_1: usize = 0x10;
    let plan_at = |clzero: usize| {
        let code = Asm::new()
            .raw(PUSH_RBX)
            .raw(SUB_RSP_28)
            .repeat(NOP, clzero - PROLOG)
            .raw(CLZERO)
            .repeat(NOP, FUNCTION_1 - clzero - CLZERO.len())
            .repeat(NOP, 4)
            .raw(RET);
        plan_of(&with_pdata(&code)).patches[0].kind
    };
    assert_eq!(plan_at(0xb), PatchKind::Island { site_len: 3 });
    assert_eq!(plan_at(0xc), PatchKind::Trap);
}
