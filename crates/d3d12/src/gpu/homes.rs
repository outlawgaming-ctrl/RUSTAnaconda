//! Upload homes: title GPU memory whose only home is card memory the CPU
//! writes through a mapped pointer, a GPU upload heap's or the vendor's
//! CPU-visible video memory's (docs/design.md §2.1, §2.5;
//! docs/shader-draw-form.md §12.4 steps 67.6, 67.14). Which requests get one
//! and what a free does is [`anaconda_memory::homes`]; the heap and its
//! buffer are [`TitleMemory::upload`]; [`super::title_memory::TitleHeaps`]
//! holds them as regions born open.
//!
//! The start-up probe here decides, once per run on the title's device,
//! whether homes are used at all: what the spec page leaves unsaid (a
//! buffer with unordered access on such a heap, the map's alignment, the
//! OS's view of the mapped range, a direct file read into it) is tried on
//! synthetic bytes before the title runs.

use super::blit::{buffer_desc, committed};
use super::context::GpuContext;
use super::tiles::{read_back, run_once};
use super::title_memory::{in_working_set, readable, TitleMemory};
use crate::card_memory::{landed, CardMemory, CardPath};
use crate::nvapi::{self, Vidmem};
use anaconda_measure::memory::{size_text, BYTES_PER_MIB};
use anaconda_memory::homes::HOME_ALIGNMENT;
use windows::core::HSTRING;
use windows::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, GENERIC_READ, HANDLE};
use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ,
    OPEN_EXISTING,
};
use windows::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

/// The probe's home: one block.
const PROBE_BYTES: u64 = HOME_ALIGNMENT;
/// Half of it: the CPU writes the first half, the GPU the second.
const HALF: usize = (PROBE_BYTES / 2) as usize;
/// The heap P6 makes to see the vendor's free CPU-visible bytes fall.
const LANDING_BYTES: u64 = 16 * BYTES_PER_MIB;
/// The bytes the probe reads from a file straight into the home: one
/// sector-aligned run, as an unbuffered read needs.
const FILE_BYTES: usize = 4096;

/// The byte the probe's pattern holds at `at` in round `round`.
fn pattern(round: u8, at: usize) -> u8 {
    (at.wrapping_mul(7) % 251) as u8 ^ round.wrapping_mul(0x5b)
}

/// The title's address of `home`, aligned.
fn home_at(home: &TitleMemory) -> u64 {
    home.home().expect("an upload home")
}

/// Where the home starts in its buffer: past the bytes before it where the
/// heap is mapped off the grain.
fn buffer_offset(home: &TitleMemory) -> u64 {
    home_at(home) - home.mapped().expect("an upload home")
}

/// The home's `len` bytes from `offset`, as the CPU sees them through the
/// pointer.
///
/// # Safety
///
/// `home` is an upload home of at least `offset + len` bytes the GPU is
/// done writing.
unsafe fn cpu_bytes(home: &TitleMemory, offset: usize, len: usize) -> Vec<u8> {
    let at = home_at(home) as usize + offset;
    // SAFETY: the caller's contract.
    unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec()
}

/// Whether the device's card memory the CPU writes, `card`, can be title
/// homes, step by step: P1 a home is made at a 64 KiB-aligned address in
/// the mapping, and the GPU reads it zeroed; P2 what the CPU writes is what
/// a GPU copy reads, and in a GPU upload heap what the GPU writes is what
/// the CPU reads; P3 the same again after those lists ran; P4 the OS says
/// every mapped page is committed and readable, as the host's guards ask;
/// P5 an unbuffered overlapped `ReadFile` into the pointer, as the title's
/// own file reads may be, gives the GPU the file's bytes; P6, in the
/// vendor's memory only, a heap takes the driver's free CPU-visible bytes,
/// so it is not system memory under the name (step 67.14). The path, or
/// why not, naming the step, when one fails. Run once before the title
/// starts.
pub fn probe(gpu: &GpuContext, card: &CardMemory) -> Result<CardPath, String> {
    let path = match card {
        CardMemory::None(why) => return Err(why.clone()),
        card => card
            .path()
            .expect("a card memory other than none has a path"),
    };
    let device = gpu.device();
    let home = TitleMemory::upload(device, path, PROBE_BYTES).map_err(|e| format!("P1: {e}"))?;
    // Only a GPU upload heap takes the GPU's write, through this buffer.
    let between = match path {
        CardPath::GpuUpload => Some(
            committed(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(HALF as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )
            .map_err(|e| format!("P2: {e}"))?,
        ),
        CardPath::VendorVidmem => None,
    };
    let checked = (|| {
        let offset = buffer_offset(&home);
        let zeroed = read_back(gpu, home.buffer(), offset, PROBE_BYTES as usize)?;
        if zeroed.iter().any(|&b| b != 0) {
            return Err("P1: a new home does not read zero on the GPU".to_string());
        }
        for (round, step) in [(1u8, "P2"), (2, "P3")] {
            let base = home_at(&home) as *mut u8;
            for at in 0..HALF {
                // SAFETY: the first half of the home, which no list uses now.
                unsafe { base.add(at).write_volatile(pattern(round, at)) };
            }
            let read = read_back(gpu, home.buffer(), offset, HALF)?;
            if read
                .iter()
                .enumerate()
                .any(|(at, &b)| b != pattern(round, at))
            {
                return Err(format!(
                    "{step}: the GPU reads other bytes than the CPU wrote"
                ));
            }
            let Some(between) = &between else {
                continue;
            };
            // SAFETY: both buffers live past the wait; on a failure they
            // are leaked below.
            run_once(gpu, |list| unsafe {
                list.CopyBufferRegion(between, 0, home.buffer(), offset, HALF as u64);
                list.CopyBufferRegion(home.buffer(), offset + HALF as u64, between, 0, HALF as u64);
            })?;
            // SAFETY: the home is 64 KiB; the list that wrote it has run.
            let written = unsafe { cpu_bytes(&home, HALF, HALF) };
            if written
                .iter()
                .enumerate()
                .any(|(at, &b)| b != pattern(round, at))
            {
                return Err(format!(
                    "{step}: the CPU reads other bytes than the GPU wrote"
                ));
            }
        }
        let mapped = home_at(&home);
        if !readable(mapped, PROBE_BYTES) {
            return Err(
                "P4: the OS does not say the mapped pages are committed and readable".into(),
            );
        }
        // Not answered there, each host check of a home takes the slower
        // region by region query.
        eprintln!(
            "[graphics] upload homes: P4: the working-set query {} the mapped pages",
            if in_working_set(mapped, PROBE_BYTES) {
                "answers for"
            } else {
                "does not answer for"
            }
        );
        file_read(gpu, &home).map_err(|e| format!("P5: {e}"))?;
        if path == CardPath::VendorVidmem {
            landing(gpu).map_err(|e| format!("P6: {e}"))?;
        }
        Ok(path)
    })();
    if checked.is_err() {
        // A list may still be queued over them: nothing is freed under it.
        std::mem::forget((home, between));
    }
    checked
}

/// P6: whether a heap in the vendor's memory takes its free CPU-visible
/// bytes, said in one line with the OS's local and non-local usage before
/// and after as evidence of where it went.
/// shortcut: checked once at start on one heap, not per heap (a small heap
/// may be carved from a block the driver took already, so a per-heap check
/// would lie); upgrade to a periodic check of free bytes against bytes made
/// if a run's RAM does not fall.
fn landing(gpu: &GpuContext) -> Result<(), String> {
    let nvapi = nvapi::loaded()?;
    let device = gpu.device();
    let usage = || gpu.adapter().video_memory();
    let (before, usage_before) = (nvapi.vidmem(device)?, usage());
    let heap = TitleMemory::upload(device, CardPath::VendorVidmem, LANDING_BYTES)?;
    let (after, usage_after) = (nvapi.vidmem(device)?, usage());
    drop(heap);
    let mib = |v: Vidmem| v.free / BYTES_PER_MIB;
    let grew = |before: u64, after: u64| match after.checked_sub(before) {
        Some(more) => format!("+{}", size_text(more)),
        None => format!("-{}", size_text(before - after)),
    };
    let usage_change = match (usage_before, usage_after) {
        (Some(b), Some(a)) => format!(
            "local usage {}, non-local usage {}",
            grew(b.local.usage, a.local.usage),
            grew(b.non_local.usage, a.non_local.usage)
        ),
        _ => "the OS's usage not read".to_string(),
    };
    eprintln!(
        "[graphics] upload homes: P6: a {} heap: CPU-visible video memory free {} -> {} MiB; {}",
        size_text(LANDING_BYTES),
        mib(before),
        mib(after),
        usage_change
    );
    if !landed(before.free, after.free, LANDING_BYTES) {
        return Err(format!(
            "a CPU-visible heap did not take CPU-visible video memory (free {} -> {} MiB): \
             the driver placed it in system memory",
            mib(before),
            mib(after)
        ));
    }
    Ok(())
}

/// P5: synthetic bytes written to a temporary file, read back unbuffered
/// and overlapped straight into `home`, and read by the GPU.
fn file_read(gpu: &GpuContext, home: &TitleMemory) -> Result<(), String> {
    let path = std::env::temp_dir().join(format!("anaconda-home-probe-{}", std::process::id()));
    let bytes: Vec<u8> = (0..FILE_BYTES).map(|at| pattern(3, at)).collect();
    std::fs::write(&path, &bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let read = read_unbuffered(&path, home);
    let _ = std::fs::remove_file(&path);
    read?;
    let seen = read_back(gpu, home.buffer(), buffer_offset(home), FILE_BYTES)?;
    if seen != bytes {
        return Err("the GPU reads other bytes than the file read into the home".into());
    }
    Ok(())
}

/// Reads the first [`FILE_BYTES`] of `path` into `home` with
/// `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, waiting for the read.
fn read_unbuffered(path: &std::path::Path, home: &TitleMemory) -> Result<(), String> {
    // SAFETY: a path of our own; the handle is closed below.
    let file: HANDLE = unsafe {
        CreateFileW(
            &HSTRING::from(path.as_os_str()),
            GENERIC_READ.0,
            FILE_SHARE_READ,
            None,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
            None,
        )
    }
    .map_err(|e| format!("cannot open {} unbuffered: {e}", path.display()))?;
    let at = home_at(home) as *mut u8;
    // SAFETY: the home's first FILE_BYTES, which no list uses now.
    let into = unsafe { std::slice::from_raw_parts_mut(at, FILE_BYTES) };
    let mut overlapped = OVERLAPPED::default();
    let mut got = 0u32;
    // SAFETY: the buffer and `overlapped` outlive the read, which is
    // waited for before either goes.
    let read = unsafe {
        match ReadFile(file, Some(into), None, Some(&mut overlapped)) {
            Err(e) if e.code() != ERROR_IO_PENDING.to_hresult() => Err(e),
            _ => GetOverlappedResult(file, &overlapped, &mut got, true),
        }
    };
    // SAFETY: the handle opened above.
    let _ = unsafe { CloseHandle(file) };
    read.map_err(|e| format!("an unbuffered read into the home failed: {e}"))?;
    if got as usize != FILE_BYTES {
        return Err(format!(
            "an unbuffered read gave {got} bytes, not {FILE_BYTES}"
        ));
    }
    Ok(())
}

/// The probe's finding as one `[graphics]` line.
pub fn probe_line(found: &Result<CardPath, String>) -> String {
    match found {
        Ok(CardPath::GpuUpload) => "upload homes: on: write-combined title memory the host \
                                   places is homed in GPU upload heaps"
            .to_string(),
        Ok(CardPath::VendorVidmem) => "upload homes: on: write-combined title memory the host \
                                      places is homed in NVIDIA CPU-visible video memory; \
                                      draws read a home, no dispatch writes one"
            .to_string(),
        Err(why) => format!("upload homes: off for the run: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probe_line_says_on_or_why_off() {
        let gpu_upload = probe_line(&Ok(CardPath::GpuUpload));
        assert!(
            gpu_upload.ends_with("homed in GPU upload heaps"),
            "{gpu_upload}"
        );
        let vendor = probe_line(&Ok(CardPath::VendorVidmem));
        assert!(
            vendor.ends_with(
                "homed in NVIDIA CPU-visible video memory; draws read a home, no dispatch \
                 writes one"
            ),
            "{vendor}"
        );
        assert_eq!(
            probe_line(&Err("P2: no".into())),
            "upload homes: off for the run: P2: no"
        );
    }

    #[test]
    fn the_rounds_write_other_patterns() {
        assert_ne!(pattern(1, 3), pattern(2, 3));
    }
}
