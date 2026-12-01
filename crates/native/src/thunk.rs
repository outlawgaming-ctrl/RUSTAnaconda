//! Stub trampolines and the arena that holds them (pure).
//!
//! Each import the host does not implement gets its own trampoline:
//!
//! ```text
//! 49 BA <site:8>    mov r10, imm64   ; the Site this import's calls report
//! 49 BB <entry:8>   mov r11, imm64   ; anaconda_stub_entry
//! 41 FF E3          jmp r11
//! CC ...            int3 padding to 32 bytes
//! ```
//!
//! r10 and r11 are volatile and never carry arguments in the Win64 ABI, so
//! rcx, rdx, r8, r9 and xmm0-xmm3 reach the stub entry unchanged.
//!
//! The patch-site handler's trampoline is the same with `mov rdx` in place
//! of `mov r10`: the system calls it with one argument, and it adds the
//! handler's state as the second.

use crate::PAGE_SIZE;

/// Bytes one trampoline takes in the arena: 23 bytes of code, padded so
/// each trampoline starts 32-byte aligned.
pub const TRAMPOLINE_SIZE: usize = 32;

/// `mov r10, imm64` (REX.W+B, B8+r with r10 = 2).
const MOV_R10_IMM64: [u8; 2] = [0x49, 0xba];
/// `mov rdx, imm64` (REX.W, B8+r with rdx = 2).
const MOV_RDX_IMM64: [u8; 2] = [0x48, 0xba];
/// `mov r11, imm64` (REX.W+B, B8+r with r11 = 3).
const MOV_R11_IMM64: [u8; 2] = [0x49, 0xbb];
/// `jmp r11` (REX.B, FF /4 with r11).
const JMP_R11: [u8; 3] = [0x41, 0xff, 0xe3];
/// `int3`: padding that stops loudly if it is ever run.
const INT3: u8 = 0xcc;
const IMM64_SIZE: usize = 8;

/// Offset of the Site address inside a trampoline.
pub const SITE_OFFSET: usize = MOV_R10_IMM64.len();
/// Offset of the stub entry address inside a trampoline.
pub const TARGET_OFFSET: usize = SITE_OFFSET + IMM64_SIZE + MOV_R11_IMM64.len();
/// Bytes of code in a trampoline before the padding.
pub const CODE_SIZE: usize = TARGET_OFFSET + IMM64_SIZE + JMP_R11.len();
const _: () = assert!(CODE_SIZE <= TRAMPOLINE_SIZE);

/// The trampoline that jumps to `target` with `site` in r10.
pub fn encode_trampoline(site: u64, target: u64) -> [u8; TRAMPOLINE_SIZE] {
    encode(MOV_R10_IMM64, site, target)
}

/// The patch-site handler's trampoline: the system calls it with the
/// exception in rcx, and it jumps to `target` with `faults` in rdx, the
/// second Win64 argument. It takes the last slot of the arena.
pub fn encode_handler_trampoline(faults: u64, target: u64) -> [u8; TRAMPOLINE_SIZE] {
    encode(MOV_RDX_IMM64, faults, target)
}

/// `mov <reg>, data; mov r11, target; jmp r11`, padded with int3.
fn encode(mov_imm64: [u8; 2], data: u64, target: u64) -> [u8; TRAMPOLINE_SIZE] {
    let mut t = [INT3; TRAMPOLINE_SIZE];
    t[..SITE_OFFSET].copy_from_slice(&mov_imm64);
    t[SITE_OFFSET..SITE_OFFSET + IMM64_SIZE].copy_from_slice(&data.to_le_bytes());
    t[SITE_OFFSET + IMM64_SIZE..TARGET_OFFSET].copy_from_slice(&MOV_R11_IMM64);
    t[TARGET_OFFSET..TARGET_OFFSET + IMM64_SIZE].copy_from_slice(&target.to_le_bytes());
    t[TARGET_OFFSET + IMM64_SIZE..CODE_SIZE].copy_from_slice(&JMP_R11);
    t
}

/// Offset of trampoline `index` from the start of the arena.
pub fn trampoline_offset(index: usize) -> usize {
    index * TRAMPOLINE_SIZE
}

/// Bytes the arena takes for `trampolines` trampolines, in whole pages (it
/// gets its own page protection). The loader caps imports at 65536, so this
/// cannot overflow.
pub fn arena_size(trampolines: usize) -> usize {
    (trampolines * TRAMPOLINE_SIZE).next_multiple_of(PAGE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trampoline_bytes_put_site_and_target_at_known_offsets() {
        const SITE: u64 = 0x1122_3344_5566_7788;
        const TARGET: u64 = 0x99aa_bbcc_ddee_ff00;
        let t = encode_trampoline(SITE, TARGET);
        assert_eq!((SITE_OFFSET, TARGET_OFFSET, CODE_SIZE), (2, 12, 23));
        #[rustfmt::skip]
        let want: [u8; TRAMPOLINE_SIZE] = [
            0x49, 0xba, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // mov r10, SITE
            0x49, 0xbb, 0x00, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, // mov r11, TARGET
            0x41, 0xff, 0xe3,                                           // jmp r11
            0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,       // int3 padding
        ];
        assert_eq!(t, want);
    }

    #[test]
    fn the_handler_trampoline_puts_its_data_in_rdx() {
        let t = encode_handler_trampoline(0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00);
        assert_eq!(t[..SITE_OFFSET], [0x48, 0xba]);
        assert_eq!(
            t[SITE_OFFSET..],
            encode_trampoline(0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00)[SITE_OFFSET..]
        );
    }

    #[test]
    fn arena_is_whole_pages_of_trampolines() {
        assert_eq!(arena_size(0), 0);
        assert_eq!(arena_size(1), PAGE_SIZE);
        let per_page = PAGE_SIZE / TRAMPOLINE_SIZE;
        assert_eq!(arena_size(per_page), PAGE_SIZE);
        assert_eq!(arena_size(per_page + 1), 2 * PAGE_SIZE);
        assert_eq!(trampoline_offset(3), 3 * TRAMPOLINE_SIZE);
    }
}
