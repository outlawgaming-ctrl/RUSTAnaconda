//! Title threads with their TLS (§5 step 1, TLS and threads), on
//! hand-assembled TestPe images: the host writes the TLS index, rewritten
//! TLS reads find this thread's block (through `TlsSetValue` on Windows and
//! a fake TEB in gs on Linux), the TLS callbacks run before the entry point
//! and after it returns, and the title thread reserves the executable's
//! stack.

mod common;

use anaconda_loader::testpe::{
    data_file, put32, put64, rdata_file, TestPe, STACK_RESERVE_AT, TLS_CALLBACKS_POINTER,
    TLS_CALLBACK_IN_TEXT, TLS_INDEX, TLS_TEMPLATE,
};
use anaconda_measure::Hatch;
use anaconda_native::{HostTable, Outcome, Placement};
use anaconda_stub::Policy;
use common::{load_file, RET};

/// Where the entry point's code starts, past the callback at
/// [`TLS_CALLBACK_IN_TEXT`].
const ENTRY_IN_TEXT: u32 = 0x40;
/// .data offsets the callback writes: the last reason, and a call count.
const REASON: u32 = 0x200;
const CALLS: u32 = 0x208;
/// Offset in the block the callback marks, in its zero fill.
const MARK_AT: u8 = 0x10;
const MARK: u8 = 0x5a;
/// What the template's first dword holds.
const TEMPLATE_DWORD: u32 = 0x1234_5678;
/// What the index slot holds in the file, so only the host's write is 0.
const STALE_INDEX: u32 = 0xdead;
/// .data offset of a callback list a callback can write, in place of the
/// one in .rdata.
const WRITABLE_LIST: u32 = 0x140;
const ENTRY_SIZE: u32 = 8;
/// `xor eax, eax`
const XOR_EAX_EAX: [u8; 2] = [0x31, 0xc0];

/// `mov rax, qword ptr gs:[0x58]`: rewritten to the run's slot.
const MOV_RAX_GS_58: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0, 0, 0];
/// `mov rax, qword ptr [rax + rcx*8]`: this module's block.
const BLOCK_OF_RCX: [u8; 4] = [0x48, 0x8b, 0x04, 0xc8];
/// `mov rax, qword ptr [rax]`: index 0's block.
const BLOCK_0: [u8; 3] = [0x48, 0x8b, 0x00];
/// `mov eax, dword ptr [rax]`
const LOAD_EAX: [u8; 2] = [0x8b, 0x00];
/// `mov byte ptr [rax + MARK_AT], MARK`
const MARK_BLOCK: [u8; 4] = [0xc6, 0x40, MARK_AT, MARK];
/// `movzx eax, byte ptr [rax + MARK_AT]`
const LOAD_MARK: [u8; 4] = [0x0f, 0xb6, 0x40, MARK_AT];

/// Title code at an RVA, which rip-relative operands need.
struct Code {
    rva: u32,
    bytes: Vec<u8>,
}

impl Code {
    fn at(rva: u32) -> Code {
        Code {
            rva,
            bytes: Vec::new(),
        }
    }

    fn put(mut self, bytes: &[u8]) -> Code {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// `opcode` with a rip-relative operand naming `.data + offset`, then
    /// `imm` (after the displacement).
    fn rip(mut self, opcode: &[u8], offset: u32, imm: &[u8]) -> Code {
        let end = self.rva + (self.bytes.len() + opcode.len() + 4 + imm.len()) as u32;
        let disp = (TestPe::DATA_RVA + offset).wrapping_sub(end);
        self.bytes.extend_from_slice(opcode);
        self.bytes.extend_from_slice(&disp.to_le_bytes());
        self.bytes.extend_from_slice(imm);
        self
    }
}

/// .text with the entry code at [`ENTRY_IN_TEXT`] and the callback, if any,
/// at [`TLS_CALLBACK_IN_TEXT`].
fn text(entry: Code, callback: Option<Code>) -> Vec<u8> {
    let mut text = vec![0xcc; ENTRY_IN_TEXT as usize];
    match callback {
        Some(c) => text[TLS_CALLBACK_IN_TEXT as usize..][..c.bytes.len()].copy_from_slice(&c.bytes),
        // No TLS image: the entry jumps nowhere near this, but keep a ret
        // at the callback for a TLS image built without one.
        None => text[TLS_CALLBACK_IN_TEXT as usize] = RET[0],
    }
    text.extend_from_slice(&entry.bytes);
    text
}

fn entry_code() -> Code {
    Code::at(TestPe::TEXT_RVA + ENTRY_IN_TEXT)
}

/// A TLS image with `text`, its template's first dword and a stale index.
fn tls_image(text: &[u8]) -> Vec<u8> {
    let mut f = TestPe::new()
        .with_tls()
        .with_code(text)
        .entry(TestPe::TEXT_RVA + ENTRY_IN_TEXT)
        .build();
    put32(
        &mut f,
        data_file(TestPe::DATA_RVA + TLS_TEMPLATE),
        TEMPLATE_DWORD,
    );
    put32(&mut f, data_file(TestPe::DATA_RVA + TLS_INDEX), STALE_INDEX);
    f
}

/// The callback: records its reason and counts its calls, then marks this
/// thread's block.
fn marking_callback() -> Code {
    Code::at(TestPe::TEXT_RVA + TLS_CALLBACK_IN_TEXT)
        // mov dword ptr [rip + REASON], edx
        .rip(&[0x89, 0x15], REASON, &[])
        // inc byte ptr [rip + CALLS]
        .rip(&[0xfe, 0x05], CALLS, &[])
        .put(&MOV_RAX_GS_58)
        .put(&BLOCK_0)
        .put(&MARK_BLOCK)
        .put(&RET)
}

fn data_u32(run: &common::Run, offset: u32) -> u32 {
    let at = run.loaded.base() + u64::from(TestPe::DATA_RVA + offset);
    // SAFETY: .data is mapped read-write while `loaded` lives.
    unsafe { *(at as *const u32) }
}

#[test]
fn a_rewritten_tls_read_finds_this_threads_block_by_the_written_index() {
    let entry = entry_code()
        // mov ecx, dword ptr [rip + TLS_INDEX]
        .rip(&[0x8b, 0x0d], TLS_INDEX, &[])
        .put(&MOV_RAX_GS_58)
        .put(&BLOCK_OF_RCX)
        .put(&LOAD_EAX)
        .put(&RET);
    let file = tls_image(&text(entry, Some(Code::at(0).put(&RET))));
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    assert!(run.loaded.tls_slot().is_some());
    assert_eq!(run.loaded.applied().counts.tls, 1);
    assert_eq!(data_u32(&run, TLS_INDEX), 0);
    // SAFETY: the test image follows the Win64 ABI.
    let outcome = unsafe { run.loaded.run() }.unwrap();
    assert_eq!(outcome, Outcome::Exited(TEMPLATE_DWORD));
}

#[test]
fn callbacks_attach_before_the_entry_point_and_detach_after_it() {
    let entry = entry_code()
        .put(&MOV_RAX_GS_58)
        .put(&BLOCK_0)
        .put(&LOAD_MARK)
        // add eax, dword ptr [rip + REASON]: the attach reason, 1
        .rip(&[0x03, 0x05], REASON, &[])
        .put(&RET);
    let file = tls_image(&text(entry, Some(marking_callback())));
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    // SAFETY: the test image follows the Win64 ABI.
    let outcome = unsafe { run.loaded.run() }.unwrap();
    assert_eq!(outcome, Outcome::Exited(u32::from(MARK) + 1));
    // Detach ran last, once more.
    assert_eq!(data_u32(&run, REASON), 0);
    assert_eq!(data_u32(&run, CALLS) & 0xff, 2);
}

/// Runs code that touches `pages` 4 KiB pages of stack one at a time, in
/// an image reserving `reserve` bytes, and checks it returns.
fn touches_stack(reserve: u64, pages: u32) {
    #[rustfmt::skip]
    let lp = [
        0x48, 0x81, 0xec, 0x00, 0x10, 0x00, 0x00, // L: sub rsp, 0x1000
        0x80, 0x0c, 0x24, 0x00,                   // or byte ptr [rsp], 0
        0xff, 0xc9,                               // dec ecx
        0x75, 0xf1,                               // jnz L
    ];
    let probe = [
        &[0xb9][..], // mov ecx, pages
        &pages.to_le_bytes(),
        &lp,
        &[0x48, 0x81, 0xc4], // add rsp, pages * 0x1000
        &(pages * 0x1000).to_le_bytes(),
        &XOR_EAX_EAX,
        &RET,
    ]
    .concat();
    let mut file = TestPe::new().with_code(&probe).build();
    put64(&mut file, STACK_RESERVE_AT, reserve);
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    // SAFETY: the test image follows the Win64 ABI.
    assert_eq!(unsafe { run.loaded.run() }.unwrap(), Outcome::Exited(0));
}

#[test]
fn the_title_thread_reserves_the_executables_stack() {
    // 6 MiB, past std's 2 MiB default, under an 8 MiB reserve.
    touches_stack(0x80_0000, 0x600);
}

#[test]
fn a_small_reserve_still_gets_the_one_mib_floor() {
    // 768 KiB under a 64 KiB reserve.
    touches_stack(0x1_0000, 0xc0);
}

#[test]
fn a_tls_read_in_an_image_without_tls_reads_null() {
    // As on Windows, where `ThreadLocalStoragePointer` is null.
    let code = [&MOV_RAX_GS_58[..], &RET].concat();
    let file = TestPe::new().with_code(&code).build();
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    assert_eq!(run.loaded.applied().counts.tls, 1);
    // SAFETY: the test image follows the Win64 ABI.
    assert_eq!(unsafe { run.loaded.run() }.unwrap(), Outcome::Exited(0));
}

#[test]
fn a_callback_that_changes_its_list_counts_a_hatch() {
    // The list moves to .data, and the callback writes a second entry
    // there. Windows would call it; the host runs the parsed list.
    let callback = Code::at(TestPe::TEXT_RVA + TLS_CALLBACK_IN_TEXT)
        // mov qword ptr [rip + WRITABLE_LIST + 8], 1
        .rip(
            &[0x48, 0xc7, 0x05],
            WRITABLE_LIST + ENTRY_SIZE,
            &1u32.to_le_bytes(),
        )
        .put(&RET);
    let entry = entry_code().put(&XOR_EAX_EAX).put(&RET);
    let mut file = tls_image(&text(entry, Some(callback)));
    let list = TestPe::DATA_RVA + WRITABLE_LIST;
    put64(
        &mut file,
        rdata_file(TLS_CALLBACKS_POINTER),
        TestPe::IMAGE_BASE + u64::from(list),
    );
    put64(
        &mut file,
        data_file(list),
        TestPe::IMAGE_BASE + u64::from(TestPe::TEXT_RVA + TLS_CALLBACK_IN_TEXT),
    );
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    // SAFETY: the test image follows the Win64 ABI.
    assert_eq!(unsafe { run.loaded.run() }.unwrap(), Outcome::Exited(0));
    // Changed by the attach call; the detach call writes the same value.
    assert_eq!(run.hatches.get(Hatch::TlsCallbackListChanged), 1);
}

#[test]
fn callbacks_that_leave_their_list_alone_count_no_hatch() {
    let entry = entry_code().put(&XOR_EAX_EAX).put(&RET);
    let file = tls_image(&text(entry, Some(marking_callback())));
    let run = load_file(&file, &HostTable::new(), Placement::Moved, Policy::Trap);
    // SAFETY: the test image follows the Win64 ABI.
    assert_eq!(unsafe { run.loaded.run() }.unwrap(), Outcome::Exited(0));
    assert_eq!(run.hatches.get(Hatch::TlsCallbackListChanged), 0);
}
