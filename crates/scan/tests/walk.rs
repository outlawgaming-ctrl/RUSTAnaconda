//! Walk tests: seeds, descent, the sweep, coverage, the guards and error
//! paths, the DVRT cross-check and the census text.

mod common;

use anaconda_loader::testpe::{self, put16, put32, put64, TestPe};
use anaconda_loader::{Executable, LoadError};
use anaconda_scan::census::render;
use anaconda_scan::dvrt::{DvrtCheck, DvrtMatch, FixupMatch};
use anaconda_scan::isa::HostIsa;
use anaconda_scan::site::{BranchKind, Origin, SpecialKind, TebForm};
use anaconda_scan::{scan, Caps};
use common::*;

/// Bytes of .text in the test file.
const TEXT_SIZE: u64 = TestPe::MAX_CODE as u64;
/// Offset of a section header's raw size and characteristics fields.
const SECTION_RAW_SIZE: usize = 16;
const SECTION_CHARACTERISTICS: usize = 36;
/// Bytes of a base relocation block header, and of one entry.
const RELOC_BLOCK_HEADER: usize = 8;
const RELOC_ENTRY: usize = 2;
/// IMAGE_REL_BASED_DIR64 in an entry's top four bits.
const DIR64_ENTRY: u16 = 10 << 12;

fn file_with(code: &Asm, patch: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut f = TestPe::new().with_code(code.bytes()).build();
    patch(&mut f);
    f
}

/// Points the test file's first relocated pointer (.data + 0) at `rva`.
fn relocated_pointer_to(f: &mut [u8], rva: u32) {
    put64(
        f,
        testpe::data_file(TestPe::DATA_RVA),
        TestPe::IMAGE_BASE + u64::from(rva),
    );
}

#[test]
fn descent_follows_branches_and_stops_at_ret() {
    // 0x00: call f; jmp g; <data: invalid>; f: ret; g: syscall; ret
    let start = Asm::new();
    let f = text(0x20);
    let g = text(0x30);
    let code = start
        .rel32(CALL_REL, f)
        .rel32(JMP_REL, g)
        .repeat(INVALID, 4)
        .pad_to(f)
        .raw(RET)
        .pad_to(g)
        .raw(SYSCALL)
        .raw(RET);
    let scan = scan_code(&code);
    assert_eq!(scan.walk.instructions.descent, 5);
    assert_eq!(scan.walk.instructions.sweep, 0);
    // The data after the jmp is never decoded.
    assert_eq!(scan.sites.failures.outside_functions.total(), 0);
    assert_eq!(scan.coverage.code_bytes, TEXT_SIZE);
    assert_eq!(scan.coverage.code_covered, 5 + 5 + 1 + 2 + 1);
    assert_eq!(scan.sites.special[0].rva, g);
}

#[test]
fn every_seed_kind_starts_descent() {
    // Four islands of code, each reachable only from one kind of seed:
    // the entry point, a TLS callback (.text + 0x10), a relocated pointer
    // (.text + 0x40), and a function start in the exception table.
    let code = Asm::new()
        .raw(RET)
        .pad_to(text(0x10))
        .raw(SYSCALL)
        .raw(RET)
        .pad_to(text(0x40))
        .raw(SYSENTER)
        .raw(RET);
    let mut f = TestPe::new().with_tls().with_code(code.bytes()).build();
    relocated_pointer_to(&mut f, text(0x40));
    let scan = scan_file(&f);
    let found: Vec<_> = scan
        .sites
        .special
        .iter()
        .map(|s| (s.kind, s.origin))
        .collect();
    assert_eq!(
        found,
        [
            (SpecialKind::Syscall, Origin::Descent),
            (SpecialKind::Sysenter, Origin::Descent)
        ]
    );
    assert_eq!(scan.seeds.tls_callbacks, 1);
    assert_eq!(scan.seeds.relocation_targets, 1);
    // .data + 8 points at .data: not code, not a seed, not outside.
    assert_eq!(scan.seeds.relocations_outside_image, 0);
}

#[test]
fn function_starts_are_seeds() {
    // with_pdata lists functions at .text + 0, 0x10 and 0x20.
    let code = Asm::new().raw(RET).pad_to(text(0x20)).raw(CPUID).raw(RET);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let scan = scan_file(&f);
    assert_eq!(scan.seeds.functions, 3);
    assert_eq!(scan.sites.special[0].kind, SpecialKind::Cpuid);
    assert_eq!(scan.sites.special[0].origin, Origin::Descent);
}

#[test]
fn relocated_pointers_outside_the_image_are_counted() {
    let mut f = TestPe::new().build();
    put64(&mut f, testpe::data_file(TestPe::DATA_RVA + 8), 0x10);
    let scan = scan_file(&f);
    assert_eq!(scan.seeds.relocations_outside_image, 1);
}

#[test]
fn the_sweep_finds_code_descent_cannot_reach() {
    // Function 0 (.text + 0..0x10): ret, then code only a jump table
    // would reach. Function 1 (+0x10..0x20): ret, then bytes that do not
    // decode, as an inline jump table would.
    let code = Asm::new()
        .raw(RET)
        .raw(SYSCALL)
        .raw(RET)
        .pad_to(text(0x10))
        .raw(RET)
        .repeat(INVALID, 3)
        .pad_to(text(0x20))
        .raw(RET);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let scan = scan_file(&f);
    let syscall = &scan.sites.special[0];
    assert_eq!(
        (syscall.kind, syscall.rva, syscall.origin),
        (SpecialKind::Syscall, text(1), Origin::Sweep)
    );
    let failures = &scan.sites.failures;
    assert_eq!(failures.in_functions.sweep, 3);
    assert_eq!(failures.in_functions.descent, 0);
    assert!(failures.listed.iter().all(|f| f.in_function));
    // The sweep covers every decodable byte of the three ranges: the
    // padding int3s too.
    assert_eq!(scan.coverage.function_bytes, 0x30);
    assert_eq!(scan.coverage.function_covered, 0x30 - 3);
    assert!(scan.walk.instructions.sweep > 0);
}

#[test]
fn branch_targets_the_sweep_finds_are_walked() {
    // Function 0: ret; call g (unreachable but in range). g, outside every
    // function range: syscall; ret.
    let g = text(0x40);
    let code = Asm::new()
        .raw(RET)
        .rel32(CALL_REL, g)
        .pad_to(g)
        .raw(SYSCALL)
        .raw(RET);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let scan = scan_file(&f);
    let s = &scan.sites.special[0];
    assert_eq!((s.rva, s.origin), (g, Origin::Sweep));
}

#[test]
fn a_branch_into_an_instruction_stops_and_is_counted() {
    // 0: mov eax, 0x00c39090; 5: jmp 2 (into the mov)
    let code = Asm::new()
        .raw(&[0xb8, 0x90, 0x90, 0xc3, 0x00])
        .rel8(JMP_REL8, text(2));
    let scan = scan_code(&code);
    assert_eq!(scan.walk.mid_instruction_stops.descent, 1);
    assert_eq!(scan.walk.instructions.descent, 2);
}

#[test]
fn an_instruction_over_another_start_is_counted() {
    // The entry at +2 decodes nop; ret. A relocated pointer to +0 then
    // decodes mov eax, 0x00c39090 over both, then the ret after it.
    let code = Asm::new().raw(&[0xb8, 0x90, 0x90, 0xc3, 0x00]).raw(RET);
    let f = file_with(&code, |f| {
        relocated_pointer_to(f, text(0));
        put32(f, testpe::OPT + 0x10, text(2));
    });
    let scan = scan_file(&f);
    assert_eq!(scan.walk.overlapping_instructions, 1);
    assert_eq!(scan.walk.instructions.descent, 4);
}

#[test]
fn branch_targets_outside_code_are_counted() {
    let code = Asm::new().rel32(JMP_REL, TestPe::DATA_RVA);
    let scan = scan_code(&code);
    assert_eq!(scan.walk.targets_outside_code.descent, 1);
}

#[test]
fn a_run_into_zero_fill_stops() {
    // .text keeps 0x100 bytes of file data in 0x200 of memory, all nops.
    let code = Asm::new().repeat(NOP, 0x100);
    let f = file_with(&code, |f| {
        put32(
            f,
            testpe::section_header(testpe::TEXT_SECTION) + SECTION_RAW_SIZE,
            0x100,
        )
    });
    let scan = scan_file(&f);
    assert_eq!(scan.walk.zero_fill_stops, 1);
    assert_eq!(scan.coverage.code_covered, 0x100);
}

#[test]
fn decode_failures_outside_functions_are_listed_once() {
    // The entry point and the relocated pointer to it both reach it.
    let code = Asm::new().raw(INVALID);
    let scan = scan_code(&code);
    let failures = &scan.sites.failures;
    assert_eq!(failures.outside_functions.descent, 1);
    assert_eq!(failures.listed.len(), 1);
    assert_eq!(failures.listed[0].rva, TestPe::TEXT_RVA);
    assert!(!failures.listed[0].in_function);
}

#[test]
fn listed_failures_are_capped_but_all_counted() {
    // Function 0's range: ret, then 15 bytes that do not decode.
    let code = Asm::new().raw(RET).repeat(INVALID, 15);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let exe = Executable::parse(&f).unwrap();
    let caps = Caps {
        failures_listed: 4,
        ..Caps::default()
    };
    let scan = scan(&exe, &caps).unwrap();
    assert_eq!(scan.sites.failures.in_functions.sweep, 15);
    assert_eq!(scan.sites.failures.listed.len(), 4);
}

#[test]
fn code_size_is_capped() {
    let f = TestPe::new().build();
    let exe = Executable::parse(&f).unwrap();
    let caps = |code_bytes| Caps {
        code_bytes,
        ..Caps::default()
    };
    assert!(scan(&exe, &caps(TEXT_SIZE)).is_ok());
    let e = scan(&exe, &caps(TEXT_SIZE - 1)).unwrap_err();
    assert!(
        matches!(e, LoadError::Unsupported { .. }) && e.to_string().contains("more than"),
        "{e}"
    );
}

#[test]
fn an_unreadable_relocated_pointer_is_an_error_naming_it() {
    // The second relocation names the last 4 bytes of .data: the 8-byte
    // read runs past the section.
    let mut f = TestPe::new().build();
    let second = testpe::RELOC_FILE + RELOC_BLOCK_HEADER + RELOC_ENTRY;
    put16(&mut f, second, DIR64_ENTRY | 0x1fc);
    let exe = Executable::parse(&f).unwrap();
    let e = scan(&exe, &Caps::default()).unwrap_err().to_string();
    assert!(
        e.contains("relocation 1 at 0x31fc") && e.contains("past the end of its section"),
        "{e}"
    );
}

#[test]
fn wx_sections_are_reported() {
    let f = TestPe::new().build();
    assert!(scan_file(&f).wx_sections.is_empty());
    let mut f = TestPe::new().build();
    put32(
        &mut f,
        testpe::section_header(testpe::TEXT_SECTION) + SECTION_CHARACTERISTICS,
        0xe000_0020,
    );
    assert_eq!(scan_file(&f).wx_sections, [".text"]);
}

/// Bytes of `jmp [rip+rel32]`.
const JMP_RIP_SIZE: u32 = 6;

/// Code for the DVRT test: jumps through import slots on the DVRT's first
/// two fix-ups (the second with a REX prefix, so the fix-up is one byte
/// into it), one that ends just where the third fix-up is (so it does not
/// match it), and one call the DVRT does not list.
fn dvrt_code() -> Asm {
    let [first, second, third] = TestPe::DVRT_IMPORT_SITES;
    let slot = TestPe::SLOTS_RVA;
    let before_third = text(third - JMP_RIP_SIZE);
    let unlisted = text(0x40);
    Asm::new()
        .pad_to(text(first))
        .rel32(JMP_RIP, slot)
        .pad_to(text(second - 1))
        .rel32(REX_JMP_RIP, slot)
        .pad_to(before_third)
        .rel32(JMP_RIP, slot)
        .pad_to(unlisted)
        .rel32(CALL_RIP, slot)
        .raw(RET)
        .pad_to(DVRT_ENTRY)
        .rel32(CALL_REL, text(first))
        .rel32(CALL_REL, text(second - 1))
        .rel32(CALL_REL, before_third)
        .rel32(CALL_REL, unlisted)
        .raw(RET)
}

/// The entry point of [`dvrt_code`], after the sites.
const DVRT_ENTRY: u32 = TestPe::TEXT_RVA + 0x60;

#[test]
fn dvrt_import_fixups_are_checked_against_the_walk() {
    let f = TestPe::new()
        .with_imports()
        .with_load_config()
        .with_code(dvrt_code().bytes())
        .entry(DVRT_ENTRY)
        .build();
    let scan = scan_file(&f);
    let [.., third] = TestPe::DVRT_IMPORT_SITES;
    assert_eq!(
        scan.dvrt,
        DvrtCheck::Compared(DvrtMatch {
            imports: FixupMatch {
                fixups: 3,
                matched: 2,
                missed: vec![text(third)],
                missed_count: 1,
                unlisted_sites: 2,
            },
            // Both matched fix-ups name slot 0, xmem.dll's first: the
            // site's slot.
            wrong_slot: Some(0),
            // The DVRT's import fix-ups are jumps, as both matched sites are.
            wrong_kind: 0,
            indirect: FixupMatch::default(),
            // The switchable branch fix-up lies in padding, not on a
            // resolved jump table.
            switches: FixupMatch {
                fixups: 1,
                missed: vec![text(DVRT_SWITCH_SITE)],
                missed_count: 1,
                ..FixupMatch::default()
            },
        })
    );
}

/// Offset in .text of the test DVRT's one switchable branch fix-up.
const DVRT_SWITCH_SITE: u32 = TestPe::DVRT_SWITCH_SITE.0;

#[test]
fn no_dvrt_is_reported_as_none() {
    let scan = scan_file(&TestPe::new().build());
    assert_eq!(scan.dvrt, DvrtCheck::NoTable);
}

#[test]
fn census_text_names_each_group() {
    let code = Asm::new()
        .raw(MOV_RAX_GS_58)
        .raw(INSERTQ)
        .raw(CPUID)
        .rel32(CALL_RIP, TestPe::SLOTS_RVA)
        .raw(RET);
    let f = TestPe::new().with_imports().with_code(code.bytes()).build();
    let exe = Executable::parse(&f).unwrap();
    let scan = scan(&exe, &Caps::default()).unwrap();
    let text = render(&exe, &scan, &HostIsa::default());
    for want in [
        "W+X sections: none",
        "gs:[0x58]",
        "ThreadLocalStoragePointer",
        "SSE4A",
        "host LACKS: insertq 1",
        "cpuid",
        "xmem.dll",
        "XMemAlloc 1",
        "DVRT: none",
        "coverage: executable sections",
        "lea targets in code 0 (descent 0, sweep 0)",
        "jump tables resolved 0",
        "not int3 or zero padding: 0",
    ] {
        assert!(text.contains(want), "{want:?} missing from:\n{text}");
    }
}

#[test]
fn a_function_whose_address_lea_takes_is_walked_by_descent() {
    // lea rcx, [rip+f]; ret; <int3 padding>; f: mov rax, gs:[0x58]; ret.
    // No relocation, no exception table entry: only the lea names f.
    let f = text(0x10);
    let code = Asm::new()
        .rel32(LEA_RCX_RIP, f)
        .raw(RET)
        .pad_to(f)
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    let scan = scan_code(&code);
    let teb: Vec<_> = scan
        .sites
        .teb
        .iter()
        .map(|s| (s.rva, s.form, s.offset, s.origin))
        .collect();
    assert_eq!(teb, [(f, TebForm::Absolute, 0x58, Origin::Descent)]);
    assert_eq!(scan.seeds.lea_targets.descent, 1);
    assert_eq!(scan.seeds.lea_targets.sweep, 0);
}

#[test]
fn a_lea_of_data_queues_nothing() {
    let code = Asm::new().rel32(LEA_RCX_RIP, TestPe::DATA_RVA).raw(RET);
    let scan = scan_code(&code);
    assert_eq!(scan.seeds.lea_targets.total(), 0);
    assert_eq!(scan.walk.instructions.total(), 2);
}

#[test]
fn undecoded_bytes_outside_functions_that_are_not_padding_are_reported() {
    // Function 0 (.text + 0..0x10) is swept. After the exception table's
    // ranges: ret, int3 padding, then nop; nop; ret nothing reaches, then
    // zeros to the end of .text.
    let code = Asm::new()
        .raw(RET)
        .repeat(INVALID, 2)
        .pad_to(text(0x40))
        .raw(NOP)
        .raw(NOP)
        .raw(RET)
        .raw(INT3)
        .raw(NOP);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let scan = scan_file(&f);
    // The invalid bytes are inside function 0's range: failures, not
    // unexplained bytes.
    assert_eq!(scan.sites.failures.in_functions.sweep, 2);
    // with_pdata's handler thunk (jmp [rip+X]) is reached by nothing
    // either: its non-zero bytes count too.
    let thunk = &f[testpe::text_file(TestPe::HANDLER_THUNK_RVA)..][..JMP_RIP_SIZE as usize];
    let thunk_bytes = thunk.iter().filter(|&&b| b != 0).count() as u64;
    assert_eq!(scan.coverage.unexplained_bytes, 4 + thunk_bytes);
    assert_eq!(
        scan.coverage.unexplained_runs,
        [text(0x40), text(0x44), TestPe::HANDLER_THUNK_RVA]
    );
}

/// A switch of three cases on ecx, in the MSVC idiom, at `start`: the
/// bound, `lea rdx, [__ImageBase]`, `movsxd rax, ecx`, the table load,
/// `add rcx, rdx` and `jmp rcx`; then a default `ret`. Returns the code
/// and the RVA of the `jmp`.
fn switch_at(start: u32, table: u32) -> (Asm, u32) {
    let default = start + 3 + 2 + 7 + 3 + 7 + 3 + 2;
    let code = Asm::new()
        .pad_to(start)
        .bound(2, default)
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table);
    let code = code.raw(ADD_RCX_RDX);
    let jmp = code.here();
    let code = code.raw(JMP_RCX);
    assert_eq!(code.here(), default);
    (code.raw(RET), jmp)
}

/// Three case blocks at .text + 0x80, 0x90 and 0xa0.
fn cases(code: Asm) -> Asm {
    code.pad_to(text(0x80))
        .raw(SYSCALL)
        .raw(RET)
        .pad_to(text(0x90))
        .raw(CPUID)
        .raw(RET)
        .pad_to(text(0xa0))
        .raw(RDTSC)
        .raw(RET)
}

const CASES: [u32; 3] = [0x1080, 0x1090, 0x10a0];

fn special_origins(scan: &anaconda_scan::Scan) -> Vec<(SpecialKind, Origin)> {
    scan.sites
        .special
        .iter()
        .map(|s| (s.kind, s.origin))
        .collect()
}

#[test]
fn a_jump_table_is_resolved_and_its_cases_walked_by_descent() {
    let table = text(0x40);
    let (code, jmp) = switch_at(text(0), table);
    let code = cases(code.pad_to(table).dwords(&CASES));
    let scan = scan_code(&code);
    assert_eq!(
        special_origins(&scan),
        [
            (SpecialKind::Rdtsc, Origin::Descent),
            (SpecialKind::Cpuid, Origin::Descent),
            (SpecialKind::Syscall, Origin::Descent),
        ]
    );
    assert_eq!(scan.walk.jump_tables.descent, 1);
    assert_eq!(scan.walk.jump_table_entries, 3);
    let branches: Vec<_> = scan
        .sites
        .branches
        .iter()
        .map(|b| (b.rva, b.kind))
        .collect();
    assert_eq!(branches, [(jmp, BranchKind::SwitchJmp)]);
    // The table itself is never decoded.
    assert_eq!(
        scan.coverage.code_covered,
        3 + 2 + 7 + 3 + 7 + 3 + 2 + 1 + 3 * 3
    );
}

#[test]
fn a_byte_table_of_indices_bounds_the_jump_table() {
    // Index 0..=3 picks a case through bytes [2, 0, 1, 0].
    let table = text(0x40);
    let bytes = text(0x50);
    let jmp_end = 3 + 2 + 7 + 3 + 8 + 7 + 3 + 2;
    let default = text(jmp_end);
    let code = Asm::new()
        .bound(3, default)
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOVZX_EAX_BYTE_TABLE, bytes)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .raw(RET)
        .pad_to(table)
        .dwords(&CASES)
        .pad_to(bytes)
        .raw(&[2, 0, 1, 0]);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.descent, 1);
    assert_eq!(scan.walk.jump_table_entries, 3);
    assert!(special_origins(&scan)
        .iter()
        .all(|&(_, origin)| origin == Origin::Descent));
    assert_eq!(scan.sites.special.len(), 3);
}

#[test]
fn a_jump_without_a_bound_is_not_resolved() {
    // The idiom without cmp/ja: nothing says how long the table is.
    let table = text(0x40);
    let code = Asm::new()
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .pad_to(table)
        .dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert!(scan.sites.special.is_empty());
    assert_eq!(scan.sites.branches[0].kind, BranchKind::Jmp);
}

/// `lea rdx, [__ImageBase]; movsxd rax, ecx; mov ecx, [rdx+rax*4+table];
/// add rcx, rdx; jmp rcx`: the dispatch after the bound.
fn dispatch(code: Asm, table: u32) -> Asm {
    code.rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
}

#[test]
fn a_bound_on_the_branch_to_the_dispatch_is_kept() {
    // cmp ecx, 2; jbe dispatch; ret; dispatch: ...: the bound holds where
    // jbe goes, not where it falls through.
    let table = text(0x40);
    let start = Asm::new().raw(CMP_ECX_IMM8).raw(&[2]);
    let at = start.here() + 2 + 1;
    let code = start.rel8(JBE_REL8, at).raw(RET);
    let code = dispatch(code, table).pad_to(table).dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.descent, 1);
    assert_eq!(scan.walk.jump_table_entries, 3);
}

#[test]
fn a_table_of_offsets_from_itself_is_resolved() {
    // lea rdx, [rip+table]; entries are offsets from the table (clang).
    let table = text(0x40);
    let code = Asm::new()
        .bound(2, text(0x40 - 1))
        .rel32(LEA_RDX_RIP, table)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, 0)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .pad_to(table - 1)
        .raw(RET);
    let offsets: Vec<u32> = CASES.iter().map(|&c| c.wrapping_sub(table)).collect();
    let scan = scan_code(&cases(code.dwords(&offsets)));
    assert_eq!(scan.walk.jump_tables.descent, 1);
    assert_eq!(scan.sites.special.len(), 3);
}

#[test]
fn an_anchor_loaded_again_before_the_add_breaks_the_idiom() {
    // The entry is loaded from the image base, then rdx is loaded with
    // another address before add rcx, rdx: the sum is not a case.
    let table = text(0x40);
    let code = Asm::new()
        .bound(2, text(0x40 - 1))
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .rel32(LEA_RDX_RIP, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .pad_to(table - 1)
        .raw(RET)
        .dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert!(scan.sites.special.is_empty());
}

/// A switch on `cmp ecx, 3` with two branches to the default on its
/// flags, `first` then `second`: `ja` allows four entries, `jae` or `je`
/// after it three. The fourth entry is not code. Returns how many tables
/// were resolved and how many refused.
fn bounded_by(first: u8, second: u8) -> (u64, u64) {
    let table = text(0x40);
    let start = Asm::new().raw(CMP_ECX_IMM8).raw(&[3]);
    let default = start.here() + 2 + 2 + 7 + 3 + 7 + 3 + 2;
    let code = start.rel8(first, default).rel8(second, default);
    let code = dispatch(code, table).raw(RET);
    assert_eq!(code.here(), default + 1);
    let code = code
        .pad_to(table)
        .dwords(&[CASES[0], CASES[1], CASES[2], TestPe::DATA_RVA]);
    let scan = scan_code(&cases(code));
    (scan.walk.jump_tables.total(), scan.walk.jump_tables_refused)
}

#[test]
fn a_second_branch_on_the_same_cmp_narrows_the_bound() {
    assert_eq!(bounded_by(JA_REL8, JAE_REL8), (1, 0));
    assert_eq!(bounded_by(JA_REL8, JE_REL8), (1, 0));
    // The tighter bound holds whichever branch comes first.
    assert_eq!(bounded_by(JAE_REL8, JA_REL8), (1, 0));
    // A branch that bounds nothing on the fall-through leaves four.
    assert_eq!(bounded_by(JA_REL8, JBE_REL8), (0, 1));
}

/// `cmp ecx, 0x10000`: a bound past the most entries a table may have.
const CMP_ECX_0X10000: &[u8] = &[0x81, 0xf9, 0x00, 0x00, 0x01, 0x00];

#[test]
fn a_ja_not_right_after_its_cmp_bounds_nothing() {
    // cmp ecx, 2; test eax, eax; ja default: the flags are test's.
    let table = text(0x40);
    let start = Asm::new().raw(CMP_ECX_IMM8).raw(&[2]).raw(TEST_EAX);
    let default = start.here() + 2 + 7 + 3 + 7 + 3 + 2;
    let code = start
        .rel8(JA_REL8, default)
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .raw(RET)
        .pad_to(table)
        .dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert!(scan.sites.special.is_empty());
}

#[test]
fn a_bound_past_the_most_entries_is_not_trusted() {
    let table = text(0x40);
    let start = Asm::new().raw(CMP_ECX_0X10000);
    let default = start.here() + 2 + 7 + 3 + 7 + 3 + 2;
    let code = start
        .rel8(JA_REL8, default)
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .raw(JMP_RCX)
        .raw(RET)
        .pad_to(table)
        .dwords(&CASES);
    let scan = scan_code(&cases(code));
    // Not a table at all: never read, so not refused either.
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert_eq!(scan.walk.jump_tables_refused, 0);
    assert_eq!(scan.sites.branches[0].kind, BranchKind::Jmp);
}

#[test]
fn a_jump_table_with_an_entry_outside_code_is_refused_whole() {
    let table = text(0x40);
    let (code, _) = switch_at(text(0), table);
    let code = cases(
        code.pad_to(table)
            .dwords(&[CASES[0], TestPe::DATA_RVA, CASES[2]]),
    );
    let scan = scan_code(&code);
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert_eq!(scan.walk.jump_tables_refused, 1);
    assert!(scan.sites.special.is_empty());
}

#[test]
fn a_call_clears_the_jump_table_idiom() {
    // A call between the load and the jump: rcx may be anything after it.
    let table = text(0x40);
    let callee = text(0x30);
    let code = Asm::new()
        .bound(2, text(0x2f))
        .rel32(LEA_RDX_RIP, 0)
        .raw(MOVSXD_RAX_ECX)
        .disp32(MOV_ECX_TABLE, table)
        .raw(ADD_RCX_RDX)
        .rel32(CALL_REL, callee)
        .raw(JMP_RCX)
        .pad_to(text(0x2f))
        .raw(RET)
        .raw(RET)
        .pad_to(table)
        .dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert_eq!(scan.sites.branches[0].kind, BranchKind::Jmp);
}

#[test]
fn a_bound_from_before_a_join_is_not_carried_into_it() {
    // cmp ecx, 1; ja join; nop; join: cmp ecx, 2; ja default; dispatch:
    // ecx <= 1 holds on the fall-through only, so the table has three
    // entries, not two.
    let table = text(0x40);
    let start = Asm::new().raw(CMP_ECX_IMM8).raw(&[1]);
    let join = start.here() + 2 + 1;
    let code = start.rel8(JA_REL8, join).raw(NOP);
    let default = join + 3 + 2 + 7 + 3 + 7 + 3 + 2;
    let code = dispatch(code.bound(2, default), table).raw(RET);
    let scan = scan_code(&cases(code.pad_to(table).dwords(&CASES)));
    assert_eq!(scan.walk.jump_tables.descent, 1);
    assert_eq!(scan.walk.jump_table_entries, 3);
    assert_eq!(special_origins(&scan).len(), 3);
    assert!(special_origins(&scan)
        .iter()
        .all(|&(_, origin)| origin == Origin::Descent));
}

#[test]
fn a_bound_on_one_of_two_ways_to_the_run_start_is_not_used() {
    // test edi, edi; jne dispatch; cmp ecx, 1; jbe dispatch; ret;
    // dispatch: ...: the jne reaches the dispatch with ecx unbounded, so
    // the table is not two entries long, though the jbe is queued last.
    let start = Asm::new().raw(TEST_EDI);
    let at = start.here() + 2 + 3 + 2 + 1;
    let code = start
        .rel8(JNE_REL8, at)
        .raw(CMP_ECX_IMM8)
        .raw(&[1])
        .rel8(JBE_REL8, at)
        .raw(RET);
    let table = text(0x40);
    let code = dispatch(code, table).raw(RET).pad_to(table).dwords(&CASES);
    let scan = scan_code(&cases(code));
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert!(special_origins(&scan)
        .iter()
        .all(|&(_, origin)| origin == Origin::Sweep));
    // cmp ecx, 1; jbe dispatch; ret; dispatch: ..., with a relocated
    // pointer to the dispatch: a seed, queued before the jbe.
    let start = Asm::new().raw(CMP_ECX_IMM8).raw(&[1]);
    let at = start.here() + 2 + 1;
    let code = start.rel8(JBE_REL8, at).raw(RET);
    let code = cases(dispatch(code, table).raw(RET).pad_to(table).dwords(&CASES));
    let scan = scan_file(&file_with(&code, |f| relocated_pointer_to(f, at)));
    assert_eq!(scan.walk.jump_tables.total(), 0);
}

/// How the one gs:[0x58] read was found, and the jump tables the walk
/// resolved and refused.
fn flow_outcome(file: &[u8]) -> (Origin, u64, u64) {
    let scan = scan_file(file);
    assert_eq!(scan.sites.teb.len(), 1);
    (
        scan.sites.teb[0].origin,
        scan.walk.jump_tables.total(),
        scan.walk.jump_tables_refused,
    )
}

/// Offset in .text of the dispatch block of [`anchor_in_prologue`].
const DISPATCH: u32 = 0x20;

/// `movsxd rax, [r12+rax*4]; add rax, r12; jmp rax`
const DISPATCH_R12: [&[u8]; 3] = [MOVSXD_RAX_R12_TABLE, ADD_RAX_R12, JMP_RAX];

/// `lea r12, [rip+table]; call f; jmp dispatch` then, at
/// .text + [`DISPATCH`], `mov eax, ecx`, what `bound` adds (given the
/// default's RVA), and [`DISPATCH_R12`]: the anchor in another block than
/// the dispatch, kept in a callee-saved register across a call.
fn anchor_in_prologue(bound: impl FnOnce(Asm, u32) -> Asm) -> Asm {
    anchor_in_prologue_with(bound, DISPATCH_R12)
}

/// [`anchor_in_prologue`] with another dispatch.
fn anchor_in_prologue_with(bound: impl FnOnce(Asm, u32) -> Asm, dispatch: [&[u8]; 3]) -> Asm {
    let default = text(0x50);
    let callee = text(0x60);
    let code = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .rel8(JMP_REL8, text(DISPATCH))
        .pad_to(text(DISPATCH))
        .raw(MOV_EAX_ECX);
    dispatch
        .iter()
        .fold(bound(code, default), |code, bytes| code.raw(bytes))
        .pad_to(default)
        .raw(RET)
        .pad_to(callee)
        .raw(RET)
}

/// `cmp eax, 2; ja default`
fn eax_at_most_2(code: Asm, default: u32) -> Asm {
    code.raw(CMP_EAX_IMM8).raw(&[2]).rel8(JA_REL8, default)
}

#[test]
fn an_anchor_loaded_in_another_block_is_followed_across_a_call() {
    let (code, cases) = flow_cases(anchor_in_prologue(eax_at_most_2), 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Descent, 1, 0)
    );
}

#[test]
fn a_bound_on_a_copy_made_before_the_cmp_holds_for_the_copy() {
    // movzx ebp, byte [rcx]; mov eax, ebp; cmp ebp, 1; ja join; nop;
    // join: cmp ebp, 2; ja default; lea rcx, [rip+table];
    // movsxd rax, [rcx+rax*4]; add rax, rcx; jmp rax. The bound is on ebp,
    // the index is its copy, and ebp <= 1 does not hold at the join: the
    // table has three entries, the last the gs read.
    let start = Asm::new()
        .raw(MOVZX_EBP_BYTE_RCX)
        .raw(MOV_EAX_EBP)
        .raw(CMP_EBP_IMM8)
        .raw(&[1]);
    let join = start.here() + 2 + 1;
    let code = start.rel8(JA_REL8, join).raw(NOP);
    let default = join + 3 + 2 + 7 + 4 + 3 + 2;
    let code = code
        .raw(CMP_EBP_IMM8)
        .raw(&[2])
        .rel8(JA_REL8, default)
        .rel32(LEA_RCX_RIP, flow_table())
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
        .raw(RET);
    let (code, cases) = flow_cases(code, 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Descent, 1, 0)
    );
}

#[test]
fn an_and_mask_bounds_the_index() {
    let (code, cases) = flow_cases(masked_switch(), 4);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Descent, 1, 0)
    );
}

#[test]
fn an_index_without_a_bound_stays_unresolved() {
    let (code, cases) = flow_cases(anchor_in_prologue(|code, _| code), 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_32_bit_compare_bounds_nothing_when_the_upper_half_is_unknown() {
    // mov rax, rcx; cmp eax, 2; ja default: rax may be above 2^32.
    let (code, cases) = flow_cases(
        anchor_in_prologue(|code, default| eax_at_most_2(code.raw(MOV_RAX_RCX), default)),
        3,
    );
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_write_to_part_of_a_register_bounds_nothing() {
    // mov rax, rcx; movzx ax, byte [rcx]: bits 16 and up are still rcx's.
    let (code, cases) = flow_cases(
        anchor_in_prologue(|code, _| code.raw(MOV_RAX_RCX).raw(MOVZX_AX_BYTE_RCX)),
        3,
    );
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
    // movzx eax, byte [rcx]; cmp ah, 2; ja default: ah is not al, so only
    // the byte's 256 values bound rax, and 256 entries run off .rdata.
    let (code, cases) = flow_cases(
        anchor_in_prologue(|code, default| {
            code.raw(MOVZX_EAX_BYTE_RCX)
                .raw(CMP_AH_IMM8)
                .raw(&[2])
                .rel8(JA_REL8, default)
        }),
        3,
    );
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 1)
    );
}

#[test]
fn a_call_forgets_an_anchor_in_a_volatile_register() {
    // lea rcx, [rip+table]; call f; and eax, 3; movsxd rax, [rcx+rax*4];
    // add rax, rcx; jmp rax: the callee may change rcx.
    let callee = text(0x60);
    let code = Asm::new()
        .rel32(LEA_RCX_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .raw(AND_EAX_IMM8)
        .raw(&[3])
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
        .pad_to(callee)
        .raw(RET);
    let (code, cases) = flow_cases(code, 4);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_zero_extended_entry_must_not_be_negative() {
    // mov ecx, [r12+rax*4]; add rcx, r12; jmp rcx: the table follows the
    // code, so its offsets are negative, and zero extended they leave the
    // image.
    let code = anchor_in_prologue_with(eax_at_most_2, [MOV_ECX_R12_TABLE, ADD_RCX_R12, JMP_RCX]);
    let (code, cases) = flow_cases(code, 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 1)
    );
}

#[test]
fn a_bound_on_one_way_into_the_dispatch_only_is_not_used() {
    // test edi, edi; je dispatch; cmp eax, 2; ja default; dispatch: ...
    let (code, cases) = flow_cases(
        anchor_in_prologue(|code, default| {
            let dispatch = code.here() + 2 + 2 + 3 + 2;
            eax_at_most_2(code.raw(TEST_EDI).rel8(JE_REL8, dispatch), default)
        }),
        3,
    );
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_way_into_the_dispatch_found_later_drops_the_bound() {
    // lea r12, [rip+table]; call f; mov eax, ecx; test edi, edi;
    // jne other; cmp eax, 2; ja default; dispatch: ...; other: jmp
    // dispatch. The bounded way in is solved first; the unbounded one,
    // through `other`, must undo it. (The call keeps the run's tracker
    // out of it.)
    let other = text(0x70);
    let default = text(0x50);
    let callee = text(0x60);
    let start = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .raw(MOV_EAX_ECX)
        .raw(TEST_EDI)
        .rel8(JNE_REL8, other);
    let dispatch = start.here() + 3 + 2;
    let code = eax_at_most_2(start, default)
        .raw(MOVSXD_RAX_R12_TABLE)
        .raw(ADD_RAX_R12)
        .raw(JMP_RAX)
        .pad_to(default)
        .raw(RET)
        .pad_to(callee)
        .raw(RET)
        .pad_to(other)
        .rel8(JMP_REL8, dispatch);
    let (code, cases) = flow_cases(code, 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_way_in_only_the_walk_knows_drops_what_the_analysis_knew() {
    // A table the run's tracker resolves but the analysis does not (its
    // `cmp ecx, 1` says nothing of rcx's upper half) leads to case b,
    // which jumps to the second dispatch with eax unbounded. Case a, also
    // reached directly, bounds eax first. The analysis cannot follow the
    // first table, so it must start case b knowing nothing.
    let first_table = flow_table() + 0x20;
    let case_a = text(0x30);
    let case_b = text(0x40);
    let second = text(0x50);
    let start = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .raw(TEST_ESI)
        .rel8(JE_REL8, case_a);
    let default = start.here() + 3 + 2 + 7 + 3 + 7 + 3 + 2;
    let code = dispatch(start.bound(1, default), first_table)
        .raw(RET)
        .pad_to(case_a)
        .raw(MOV_EAX_EDX)
        .raw(AND_EAX_IMM8)
        .raw(&[1])
        .rel8(JMP_REL8, second)
        .pad_to(case_b)
        .raw(MOV_EAX_EDX)
        .rel8(JMP_REL8, second)
        .pad_to(second)
        .raw(MOVSXD_RAX_R12_TABLE)
        .raw(ADD_RAX_R12)
        .raw(JMP_RAX);
    let (code, cases) = flow_cases(code, 2);
    let mut f = flow_file(&code, &cases);
    for (i, case) in [case_a, case_b].into_iter().enumerate() {
        put32(
            &mut f,
            testpe::rdata_file(first_table - TestPe::RDATA_RVA) + 4 * i,
            case,
        );
    }
    // Only the tracker's table.
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 1, 0));
}

/// `test esi, esi; jne other; mov eax, ecx; and eax, 3;
/// lea rcx, [rip+table]; movsxd rax, [rcx+rax*4]; add rax, rcx; jmp rax`
/// then, at .text + 0x40, `other: ` the jump `other` names: a function
/// with a switch and another indirect jump; and the file, its switch's
/// four cases the last a gs read.
fn switch_beside(other: &[u8]) -> Vec<u8> {
    let at = text(0x40);
    let code = Asm::new()
        .raw(TEST_ESI)
        .rel8(JNE_REL8, at)
        .raw(MOV_EAX_ECX)
        .raw(AND_EAX_IMM8)
        .raw(&[3])
        .rel32(LEA_RCX_RIP, flow_table())
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
        .pad_to(at)
        .raw(other);
    let (code, cases) = flow_cases(code, 4);
    flow_file(&code, &cases)
}

#[test]
fn an_unresolved_jump_in_the_function_leaves_its_tables_unresolved() {
    // A jump to an unknown place may land in the dispatch with any index.
    let f = switch_beside(JMP_RAX);
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
    assert_eq!(scan_file(&f).walk.switch_flow_unknown_jumps, 1);
    // A far jump is not a tail call, REX.W or not.
    let f = switch_beside(REX_W_JMP_FAR_RAX);
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
    // A tail call leaves the function.
    let f = switch_beside(REX_W_JMP_RAX);
    assert_eq!(flow_outcome(&f), (Origin::Descent, 1, 0));
    assert_eq!(scan_file(&f).walk.switch_flow_unknown_jumps, 0);
}

#[test]
fn a_jump_whose_table_the_walk_resolved_is_followed_not_feared() {
    // lea r12, [rip+table]; test esi, esi; jne second; then a switch on
    // ecx the run's tracker resolves (the analysis does not: `cmp ecx, 1`
    // says nothing of rcx's upper half), both cases a `ret`; second:
    // mov eax, edx; cmp eax, 2; ja default; the r12 dispatch.
    let walked = flow_table() + 0x20;
    let second = text(0x40);
    let default = text(0x60);
    let start = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .raw(TEST_ESI)
        .rel8(JNE_REL8, second);
    let code = dispatch(start.bound(1, default), walked)
        .pad_to(second)
        .raw(MOV_EAX_EDX);
    let code = eax_at_most_2(code, default)
        .raw(MOVSXD_RAX_R12_TABLE)
        .raw(ADD_RAX_R12)
        .raw(JMP_RAX)
        .pad_to(default)
        .raw(RET);
    let (code, cases) = flow_cases(code, 3);
    let mut f = flow_file(&code, &cases);
    for i in 0..2 {
        put32(
            &mut f,
            testpe::rdata_file(walked - TestPe::RDATA_RVA) + 4 * i,
            default,
        );
    }
    assert_eq!(flow_outcome(&f), (Origin::Descent, 2, 0));
}

#[test]
fn a_case_of_a_refused_table_may_reach_another_dispatch_unbounded() {
    // lea r12, [rip+table]; call f; test esi, esi; jne other;
    // mov eax, edx; and eax, 1; jmp dispatch; dispatch: the r12 table;
    // other: movzx eax, byte [rcx]; and a table of 256 entries at the end
    // of .rdata, refused, whose readable entries name x: mov eax, edx;
    // jmp dispatch. Through x, the dispatch's index is unbounded.
    let dispatch = text(0x30);
    let other = text(0x40);
    let x = text(0x60);
    let callee = text(0x70);
    let refused = testpe::rdata_rva(testpe::RDATA_SIZE - 8);
    let code = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .raw(TEST_ESI)
        .rel8(JNE_REL8, other)
        .raw(MOV_EAX_EDX)
        .raw(AND_EAX_IMM8)
        .raw(&[1])
        .rel8(JMP_REL8, dispatch)
        .pad_to(dispatch)
        .raw(MOVSXD_RAX_R12_TABLE)
        .raw(ADD_RAX_R12)
        .raw(JMP_RAX)
        .pad_to(other)
        .raw(MOVZX_EAX_BYTE_RCX)
        .rel32(LEA_RCX_RIP, refused)
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
        .pad_to(x)
        .raw(MOV_EAX_EDX)
        .rel8(JMP_REL8, dispatch)
        .pad_to(callee)
        .raw(RET);
    let (code, cases) = flow_cases(code, 3);
    let mut f = flow_file(&code, &cases);
    for i in 0..2 {
        put32(
            &mut f,
            testpe::rdata_file(testpe::RDATA_SIZE - 8) + 4 * i,
            x.wrapping_sub(refused),
        );
    }
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 1));
}

#[test]
fn a_table_a_later_round_no_longer_resolves_is_withdrawn() {
    // lea r12, [rip+second]; call f; mov eax, ecx; and eax, 1;
    // lea rcx, [rip+first]; the rcx dispatch: the first table, cases a
    // and b. a: mov eax, edx; and eax, 1; jmp dispatch; dispatch: the r12
    // dispatch, of the second table: found only once the first table is
    // walked, and resolved in the next round. Its case 0 calls the
    // dispatch, with eax unknown, found only once the second table is
    // walked: then the second table is not two entries long, and, its
    // jump unresolved, the first table's bound does not hold either.
    let dispatch = text(0x30);
    let case_a = text(0x40);
    let case_b = text(0x50);
    let callee = text(0x60);
    let first = flow_table() + 0x40;
    let code = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .raw(MOV_EAX_ECX)
        .raw(AND_EAX_IMM8)
        .raw(&[1])
        .rel32(LEA_RCX_RIP, first)
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX)
        .pad_to(dispatch)
        .raw(MOVSXD_RAX_R12_TABLE)
        .raw(ADD_RAX_R12)
        .raw(JMP_RAX)
        .pad_to(case_a)
        .raw(MOV_EAX_EDX)
        .raw(AND_EAX_IMM8)
        .raw(&[1])
        .rel8(JMP_REL8, dispatch)
        .pad_to(case_b)
        .raw(RET)
        .pad_to(callee)
        .raw(RET)
        .pad_to(text(FLOW_CASES))
        .rel32(CALL_REL, dispatch)
        .raw(RET);
    let cases: Vec<u32> = (0..3)
        .map(|i| text(FLOW_CASES + i * FLOW_CASE_SPACING))
        .collect();
    let code = code
        .pad_to(cases[1])
        .raw(RET)
        .pad_to(cases[2])
        .raw(MOV_RAX_GS_58)
        .raw(RET);
    let mut f = flow_file(&code, &cases);
    for (i, case) in [case_a, case_b].into_iter().enumerate() {
        put32(
            &mut f,
            testpe::rdata_file(first - TestPe::RDATA_RVA) + 4 * i,
            case.wrapping_sub(first),
        );
    }
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
    let walk = scan_file(&f).walk;
    assert_eq!(walk.jump_tables_withdrawn, 2);
    assert_eq!(walk.jump_table_entries, 0);
}

#[test]
fn a_block_entered_from_outside_the_function_knows_nothing() {
    // A relocated pointer names the cmp in the dispatch block: arriving
    // there, neither the anchor nor eax is known.
    let (code, cases) = flow_cases(anchor_in_prologue(eax_at_most_2), 3);
    let mut f = flow_file(&code, &cases);
    relocated_pointer_to(&mut f, text(DISPATCH) + MOV_EAX_ECX.len() as u32);
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
    // A block the function's own jump reaches is entered from outside too.
    relocated_pointer_to(&mut f, text(DISPATCH));
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
}

#[test]
fn a_jump_from_outside_the_function_is_a_way_in_too() {
    // Code past the function's end, which a relocated pointer names,
    // jumps to the dispatch block.
    let outside = text(FLOW_END + 2 * FLOW_CASE_SPACING);
    let (code, cases) = flow_cases(anchor_in_prologue(eax_at_most_2), 3);
    let code = code.pad_to(outside).rel32(JMP_REL, text(DISPATCH));
    let mut f = flow_file(&code, &cases);
    relocated_pointer_to(&mut f, outside);
    assert_eq!(flow_outcome(&f), (Origin::Sweep, 0, 0));
}

#[test]
fn a_call_into_the_function_is_a_way_in_too() {
    // As anchor_in_prologue, but the callee calls the dispatch block.
    let default = text(0x50);
    let callee = text(0x60);
    let code = Asm::new()
        .rel32(LEA_R12_RIP, flow_table())
        .rel32(CALL_REL, callee)
        .rel8(JMP_REL8, text(DISPATCH))
        .pad_to(text(DISPATCH))
        .raw(MOV_EAX_ECX);
    let code = DISPATCH_R12
        .iter()
        .fold(eax_at_most_2(code, default), |code, bytes| code.raw(bytes))
        .pad_to(default)
        .raw(RET)
        .pad_to(callee)
        .rel32(CALL_REL, text(DISPATCH))
        .raw(RET);
    let (code, cases) = flow_cases(code, 3);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 0)
    );
}

#[test]
fn a_table_with_an_entry_outside_the_function_is_refused_whole() {
    // The last entry is code past the function's end.
    let outside = text(FLOW_END + FLOW_CASE_SPACING);
    let (code, mut cases) = flow_cases(masked_switch(), 4);
    let code = code.pad_to(outside).raw(RET);
    cases[0] = outside;
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 1)
    );
}

#[test]
fn a_table_running_off_its_section_is_refused_whole() {
    // The anchor is .rdata's last 8 bytes: four entries run past them.
    let anchor = testpe::rdata_rva(testpe::RDATA_SIZE - 8);
    let code = Asm::new()
        .raw(MOV_EAX_ECX)
        .raw(AND_EAX_IMM8)
        .raw(&[3])
        .rel32(LEA_RCX_RIP, anchor)
        .raw(MOVSXD_RAX_RCX_TABLE)
        .raw(ADD_RAX_RCX)
        .raw(JMP_RAX);
    let (code, cases) = flow_cases(code, 4);
    assert_eq!(
        flow_outcome(&flow_file(&code, &cases)),
        (Origin::Sweep, 0, 1)
    );
}

#[test]
fn a_table_refused_in_every_round_is_counted_once() {
    // Function 0 holds a table running off .rdata, refused; function 1 a
    // switch the analysis resolves, so a second round analyses function 0
    // again.
    let second = text(0x40);
    let anchor = testpe::rdata_rva(testpe::RDATA_SIZE - 8);
    let switch = |code: Asm, table: u32| {
        code.raw(MOV_EAX_ECX)
            .raw(AND_EAX_IMM8)
            .raw(&[3])
            .rel32(LEA_RCX_RIP, table)
            .raw(MOVSXD_RAX_RCX_TABLE)
            .raw(ADD_RAX_RCX)
            .raw(JMP_RAX)
    };
    let code = switch(switch(Asm::new(), anchor).pad_to(second), flow_table());
    let (code, cases) = flow_cases(code, 4);
    let f = flow_file_of(&[second, text(FLOW_END)], &code, &cases);
    assert_eq!(flow_outcome(&f), (Origin::Descent, 1, 1));
}

#[test]
fn a_function_past_the_visit_cap_is_left_unresolved() {
    let (code, cases) = flow_cases(masked_switch(), 4);
    let exe_file = flow_file(&code, &cases);
    let exe = Executable::parse(&exe_file).unwrap();
    let caps = Caps {
        switch_flow_visits: 3,
        ..Caps::default()
    };
    let scan = scan(&exe, &caps).unwrap();
    assert_eq!(scan.walk.switch_flow_over_cap, 1);
    assert_eq!(scan.walk.jump_tables.total(), 0);
    assert_eq!(scan.sites.teb[0].origin, Origin::Sweep);
}

#[test]
fn dvrt_switch_fixups_are_checked_against_resolved_jump_tables() {
    // The idiom ends with its jmp rcx on the DVRT's switch fix-up. At
    // .text + 0, which the test file's relocated pointer names, an
    // indirect call the DVRT does not list.
    let (site, _) = TestPe::DVRT_SWITCH_SITE;
    let jmp_rva = text(site);
    let start = jmp_rva - (3 + 2 + 7 + 3 + 7 + 3);
    let table = text(0x60);
    let (code, jmp) = switch_at(start, table);
    assert_eq!(jmp, jmp_rva);
    let mut code = cases(code.pad_to(table).dwords(&CASES));
    code = Asm::new().raw(CALL_RAX).raw(RET).raw(&code.bytes()[3..]);
    let f = TestPe::new()
        .with_load_config()
        .with_code(code.bytes())
        .entry(start)
        .build();
    let scan = scan_file(&f);
    let DvrtCheck::Compared(m) = &scan.dvrt else {
        panic!("{:?}", scan.dvrt);
    };
    assert_eq!(
        m.switches,
        FixupMatch {
            fixups: 1,
            matched: 1,
            ..FixupMatch::default()
        }
    );
    // The default's `call rax`: an indirect call with no fix-up.
    assert_eq!(m.indirect.unlisted_sites, 1);
    // No import address table: the IAT index cannot be checked.
    assert_eq!(m.wrong_slot, None);
}

#[test]
fn a_dvrt_import_fixup_naming_another_slot_is_counted() {
    // The DVRT's import fix-ups name slot 0; the jumps go through slot 1.
    let [first, second, third] = TestPe::DVRT_IMPORT_SITES;
    let free = TestPe::SLOTS_RVA + 8;
    let code = Asm::new()
        .pad_to(text(first))
        .rel32(JMP_RIP, free)
        .pad_to(text(second))
        .rel32(JMP_RIP, free)
        .pad_to(text(third))
        .rel32(JMP_RIP, TestPe::SLOTS_RVA)
        .pad_to(DVRT_ENTRY)
        .rel32(CALL_REL, text(first))
        .rel32(CALL_REL, text(second))
        .rel32(CALL_REL, text(third))
        .raw(RET);
    let f = TestPe::new()
        .with_imports()
        .with_load_config()
        .with_code(code.bytes())
        .entry(DVRT_ENTRY)
        .build();
    let DvrtCheck::Compared(m) = scan_file(&f).dvrt else {
        panic!("no DVRT");
    };
    assert_eq!(m.imports.matched, 3);
    assert_eq!(m.wrong_slot, Some(2));
}

#[test]
fn a_dvrt_jump_fixup_on_a_call_is_counted() {
    // The DVRT's import fix-ups are jumps (call bit clear); the first
    // site is a call through the same slot.
    let [first, second, third] = TestPe::DVRT_IMPORT_SITES;
    let code = Asm::new()
        .pad_to(text(first))
        .rel32(CALL_RIP, TestPe::SLOTS_RVA)
        .pad_to(text(second))
        .rel32(JMP_RIP, TestPe::SLOTS_RVA)
        .pad_to(text(third))
        .rel32(JMP_RIP, TestPe::SLOTS_RVA)
        .pad_to(DVRT_ENTRY)
        .rel32(CALL_REL, text(first))
        .rel32(CALL_REL, text(second))
        .rel32(CALL_REL, text(third))
        .raw(RET);
    let f = TestPe::new()
        .with_imports()
        .with_load_config()
        .with_code(code.bytes())
        .entry(DVRT_ENTRY)
        .build();
    let DvrtCheck::Compared(m) = scan_file(&f).dvrt else {
        panic!("no DVRT");
    };
    assert_eq!(m.imports.matched, 3);
    assert_eq!(m.wrong_slot, Some(0));
    assert_eq!(m.wrong_kind, 1);
}

#[test]
fn site_records_are_capped() {
    // 0x100 hlt instructions, each a privileged site.
    let code = Asm::new().repeat(HLT, 0x100);
    let f = TestPe::new().with_code(code.bytes()).build();
    let exe = Executable::parse(&f).unwrap();
    let caps = |site_records| Caps {
        site_records,
        ..Caps::default()
    };
    assert_eq!(scan(&exe, &caps(0x100)).unwrap().sites.special.len(), 0x100);
    let e = scan(&exe, &caps(0xff)).unwrap_err();
    assert!(
        matches!(e, LoadError::Unsupported { .. }) && e.to_string().contains("site records"),
        "{e}"
    );
}

#[test]
fn bytes_that_fail_by_descent_and_by_the_sweep_count_once() {
    // A function range of 0x10 invalid bytes, its first also a descent
    // target from the entry point.
    let range = text(0x10);
    let code = Asm::new()
        .rel32(JMP_REL, range)
        .pad_to(range)
        .repeat(INVALID, 0x10);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let failures = scan_file(&f).sites.failures;
    assert_eq!(failures.in_functions.descent, 1);
    assert_eq!(failures.in_functions.sweep, 0x10 - 1);
}

#[test]
fn a_function_range_past_the_file_data_ends_the_sweep() {
    // .text keeps 0x100 bytes of file data; function 2's range is made to
    // end at 0x180, in the zero fill. Without the sweep's file-data guard
    // the sweep restarts at the same offset for ever.
    let code = Asm::new().repeat(NOP, 0x100);
    let mut f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    put32(
        &mut f,
        testpe::section_header(testpe::TEXT_SECTION) + SECTION_RAW_SIZE,
        0x100,
    );
    let third_end = testpe::rdata_file(testpe::PDATA) + 2 * PDATA_ENTRY + PDATA_END;
    put32(&mut f, third_end, text(0x180));
    let scan = scan_file(&f);
    // The entry point's descent and the sweep each stop at the zero fill.
    assert_eq!(scan.walk.zero_fill_stops, 2);
    assert_eq!(scan.coverage.code_covered, 0x100);
    assert_eq!(scan.coverage.function_bytes, 0x180);
    assert_eq!(scan.coverage.function_covered, 0x100);
}

/// Bytes of an exception table entry, and the offset of its end RVA.
const PDATA_ENTRY: usize = 12;
const PDATA_END: usize = 4;

#[test]
fn a_relocated_pointer_just_past_the_image_is_outside() {
    let mut f = TestPe::new().build();
    put64(
        &mut f,
        testpe::data_file(TestPe::DATA_RVA + 8),
        TestPe::IMAGE_BASE + u64::from(TestPe::SIZE_OF_IMAGE),
    );
    assert_eq!(scan_file(&f).seeds.relocations_outside_image, 1);
}

#[test]
fn a_failure_between_function_ranges_is_outside_them() {
    // Functions cover .text + 0..0x30; a jump reaches invalid bytes at
    // + 0x38, after the last range.
    let after = text(0x38);
    let code = Asm::new().rel32(JMP_REL, after).pad_to(after).raw(INVALID);
    let f = TestPe::new().with_pdata().with_code(code.bytes()).build();
    let failures = scan_file(&f).sites.failures;
    assert_eq!(failures.outside_functions.descent, 1);
    assert_eq!(failures.in_functions.total(), 0);
    assert!(!failures.listed[0].in_function);
}

#[test]
fn a_tls_callback_outside_code_is_counted_not_seeded() {
    let mut f = TestPe::new().with_tls().build();
    let callbacks = testpe::rdata_file(testpe::TLS_CALLBACKS);
    put64(
        &mut f,
        callbacks,
        TestPe::IMAGE_BASE + u64::from(TestPe::DATA_RVA),
    );
    let scan = scan_file(&f);
    assert_eq!(scan.seeds.callbacks_outside_code, 1);
    assert_eq!(scan.seeds.tls_callbacks, 0);
}

#[test]
fn the_target_of_xbegin_is_walked() {
    // xbegin abort; ret; abort: syscall; ret
    let abort = text(0x10);
    let code = Asm::new()
        .rel32(XBEGIN, abort)
        .raw(RET)
        .pad_to(abort)
        .raw(SYSCALL)
        .raw(RET);
    let scan = scan_code(&code);
    assert_eq!(
        special_origins(&scan),
        [(SpecialKind::Syscall, Origin::Descent)]
    );
}
