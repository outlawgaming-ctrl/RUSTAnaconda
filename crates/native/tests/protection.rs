//! Page protection of a loaded image, read back from the OS: `VirtualQuery`
//! on Windows, `/proc/self/maps` on Linux. Each section gets the protection
//! its flags ask for (text RX, rdata R, data RW), the headers are read-only,
//! and the trampoline arena right after the image is RX.
//!
//! This is the guard of the load's protect step: without it every page is
//! still read-write and these tests fail.

mod common;

use anaconda_loader::testpe::TestPe;
use anaconda_loader::Protection;
use anaconda_native::thunk::TRAMPOLINE_SIZE;
use anaconda_native::{HostTable, Placement, PAGE_SIZE};
use anaconda_stub::Policy;
use common::{image, load_file, Asm, RET};

/// Loads a TestPe with imports (so the arena holds trampolines) and returns
/// the access of: the headers, .text, .rdata, .data and the first
/// trampoline, with the trampoline's offset past the image.
fn loaded_access(access_at: impl Fn(u64) -> Protection) -> ([Protection; 5], u64) {
    let r = load_file(
        &image(&Asm::new().put(&RET), TestPe::TEXT_RVA),
        &HostTable::new(),
        Placement::Preferred,
        Policy::Log,
    );
    let base = r.loaded.base();
    // SAFETY: .data, which holds the slot, is mapped read-write.
    let trampoline = unsafe { *((base + u64::from(TestPe::SLOTS_RVA)) as *const u64) };
    let at = |rva: u32| access_at(base + u64::from(rva));
    (
        [
            at(0),
            at(TestPe::TEXT_RVA),
            at(TestPe::RDATA_RVA),
            at(TestPe::DATA_RVA),
            access_at(trampoline),
        ],
        trampoline - (base + u64::from(TestPe::SIZE_OF_IMAGE)),
    )
}

fn check(access_at: impl Fn(u64) -> Protection) {
    let (got, trampoline_past_image) = loaded_access(access_at);
    assert_eq!(
        got,
        [
            Protection::ReadOnly,
            Protection::ReadExecute,
            Protection::ReadOnly,
            Protection::ReadWrite,
            Protection::ReadExecute,
        ],
        "headers, .text, .rdata, .data, arena"
    );
    assert!(
        trampoline_past_image < (PAGE_SIZE - TRAMPOLINE_SIZE) as u64,
        "the arena starts right after the image"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn sections_get_their_protection_linux_maps() {
    check(|addr| {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let line = maps
            .lines()
            .find(|l| {
                let range = l.split_whitespace().next().unwrap();
                let (lo, hi) = range.split_once('-').unwrap();
                let lo = u64::from_str_radix(lo, 16).unwrap();
                let hi = u64::from_str_radix(hi, 16).unwrap();
                (lo..hi).contains(&addr)
            })
            .unwrap_or_else(|| panic!("{addr:#x} is not mapped"));
        match &line.split_whitespace().nth(1).unwrap()[..3] {
            "r--" => Protection::ReadOnly,
            "rw-" => Protection::ReadWrite,
            "r-x" => Protection::ReadExecute,
            other => panic!("{addr:#x} has protection {other}"),
        }
    });
}

#[cfg(windows)]
#[test]
fn sections_get_their_protection_virtual_query() {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READONLY, PAGE_READWRITE,
    };
    check(|addr| {
        // SAFETY: an all-zero MEMORY_BASIC_INFORMATION is valid; VirtualQuery
        // fills it for any address of this process.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        let got = unsafe { VirtualQuery(addr as *const _, &mut info, size) };
        assert_eq!(got, size, "VirtualQuery({addr:#x}) failed");
        match info.Protect {
            PAGE_READONLY => Protection::ReadOnly,
            PAGE_READWRITE => Protection::ReadWrite,
            PAGE_EXECUTE_READ => Protection::ReadExecute,
            other => panic!("{addr:#x} has protection {other:#x}"),
        }
    });
}
