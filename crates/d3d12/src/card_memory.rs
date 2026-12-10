//! Which card memory the CPU writes a run uses (docs/shader-draw-form.md
//! §12.4 step 67.14): GPU upload heaps where the device makes them, else
//! the vendor's CPU-visible video memory through its driver library
//! ([`crate::nvapi`]), else none. Upload homes and pool chunk twins are
//! made in it. The choice, its log line and its hatch are pure, so they
//! are tested on every platform.

use crate::device_memory::UploadHeaps;
use crate::nvapi::Vidmem;
use anaconda_measure::memory::BYTES_PER_MIB;
use anaconda_measure::{Hatch, HatchTally};
use anaconda_memory::twins::fits;
use std::fmt;

/// How card memory the CPU writes is made on this device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardPath {
    /// `D3D12_HEAP_TYPE_GPU_UPLOAD` heaps: the GPU reads and writes them.
    GpuUpload,
    /// Upload-type heaps the vendor's driver places in CPU-visible video
    /// memory: the GPU reads them and never writes them.
    VendorVidmem,
}

/// What the run uses, for the log and the gates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardMemory {
    /// GPU upload heaps.
    GpuUpload,
    /// The vendor's CPU-visible video memory, as the driver reported it.
    VendorVidmem(Vidmem),
    /// None, and why.
    None(String),
}

/// What every reason for [`CardMemory::None`] past the switch starts with.
const NO_UPLOAD_HEAPS: &str = "the device makes no GPU upload heaps";

/// The choice: GPU upload heaps where `upload_heaps` says the device makes
/// them, else the vendor's memory when `vendor_on`
/// (`ANACONDA_NVAPI_CPU_VIDMEM`) and the driver has some free. `vendor` is
/// asked only then, as it loads a library.
pub fn choose(
    upload_heaps: UploadHeaps,
    vendor_on: bool,
    vendor: impl FnOnce() -> Result<Vidmem, String>,
) -> CardMemory {
    if upload_heaps == UploadHeaps::Supported {
        return CardMemory::GpuUpload;
    }
    if !vendor_on {
        return CardMemory::None(format!("{NO_UPLOAD_HEAPS}; ANACONDA_NVAPI_CPU_VIDMEM=0"));
    }
    let none = |why: &str| {
        CardMemory::None(format!(
            "{NO_UPLOAD_HEAPS}; NVIDIA CPU-visible video memory: {why}"
        ))
    };
    match vendor() {
        Err(why) => none(&why),
        Ok(v) if v.total == 0 => none("the driver reports none (resizable BAR off?)"),
        Ok(v) if v.free == 0 => none("the driver reports none free (resizable BAR off?)"),
        Ok(v) => CardMemory::VendorVidmem(v),
    }
}

impl CardMemory {
    /// How homes and pool twins are made, `None` when they cannot be.
    pub fn path(&self) -> Option<CardPath> {
        match self {
            CardMemory::GpuUpload => Some(CardPath::GpuUpload),
            CardMemory::VendorVidmem(_) => Some(CardPath::VendorVidmem),
            CardMemory::None(_) => None,
        }
    }

    /// Counts the run's [`Hatch::CardMemoryReadOnly`] in `hatches` where
    /// the memory takes no GPU write. Called once a run.
    pub fn count(&self, hatches: &HatchTally) {
        if let CardMemory::VendorVidmem(_) = self {
            hatches.add(Hatch::CardMemoryReadOnly);
        }
    }
}

impl fmt::Display for CardMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "card memory the CPU writes: ")?;
        match self {
            CardMemory::GpuUpload => write!(f, "GPU upload heaps"),
            CardMemory::VendorVidmem(v) => write!(
                f,
                "NVIDIA CPU-visible video memory ({} MiB free of {} MiB; draws read it, no \
                 dispatch writes it)",
                v.free / BYTES_PER_MIB,
                v.total / BYTES_PER_MIB
            ),
            CardMemory::None(why) => write!(f, "none: {why}"),
        }
    }
}

/// Whether a heap of `bytes` fits the vendor's `free` CPU-visible bytes,
/// the twins' reserve kept free as on the card's budget.
pub fn vidmem_fits(free: u64, bytes: u64) -> bool {
    fits(free, 0, bytes, 0)
}

/// Whether a probe heap of `bytes` landed in CPU-visible video memory:
/// the free bytes fell by at least half of it between `before` and
/// `after` (half, as the driver may count in blocks of its own).
pub fn landed(before: u64, after: u64, bytes: u64) -> bool {
    before.saturating_sub(after) >= bytes / 2
}

#[cfg(windows)]
impl CardPath {
    /// Whether a heap of `bytes` has room on this path on `device`: always
    /// for GPU upload heaps, whose room is the card's budget alone; for
    /// the vendor's memory, its free bytes as the driver says now. A
    /// query refused is no room.
    pub fn has_room(
        self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        bytes: u64,
    ) -> bool {
        match self {
            CardPath::GpuUpload => true,
            CardPath::VendorVidmem => crate::nvapi::loaded()
                .map_err(String::from)
                .and_then(|n| n.vidmem(device))
                .is_ok_and(|v| vidmem_fits(v.free, bytes)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_memory::twins::TWIN_RESERVE_BYTES;

    const MIB: u64 = BYTES_PER_MIB;

    fn vendor(v: Result<Vidmem, String>) -> CardMemory {
        choose(UploadHeaps::NotSupported, true, || v)
    }

    #[test]
    fn upload_heaps_or_the_switch_off_never_ask_the_vendor() {
        let asked = || -> Result<Vidmem, String> { panic!("the vendor was asked") };
        assert_eq!(
            choose(UploadHeaps::Supported, true, asked),
            CardMemory::GpuUpload
        );
        assert_eq!(
            choose(UploadHeaps::NotReported, false, asked),
            CardMemory::None(
                "the device makes no GPU upload heaps; ANACONDA_NVAPI_CPU_VIDMEM=0".into()
            )
        );
    }

    #[test]
    fn the_vendor_refused_or_with_none_free_is_none() {
        let why = |m: CardMemory| match m {
            CardMemory::None(why) => why,
            other => panic!("not none: {other:?}"),
        };
        assert_eq!(
            why(vendor(Err("no library".into()))),
            "the device makes no GPU upload heaps; NVIDIA CPU-visible video memory: no library"
        );
        assert!(why(vendor(Ok(Vidmem { total: 0, free: 0 })))
            .ends_with(": the driver reports none (resizable BAR off?)"));
        assert!(why(vendor(Ok(Vidmem {
            total: MIB,
            free: 0
        })))
        .ends_with(": the driver reports none free (resizable BAR off?)"));
        let v = Vidmem {
            total: 2 * MIB,
            free: 1,
        };
        assert_eq!(vendor(Ok(v)), CardMemory::VendorVidmem(v));
    }

    #[test]
    fn the_path_follows_the_choice() {
        assert_eq!(CardMemory::GpuUpload.path(), Some(CardPath::GpuUpload));
        let v = Vidmem { total: 1, free: 1 };
        assert_eq!(
            CardMemory::VendorVidmem(v).path(),
            Some(CardPath::VendorVidmem)
        );
        assert_eq!(CardMemory::None("no".into()).path(), None);
    }

    #[test]
    fn the_line_says_which_memory_or_why_none() {
        assert_eq!(
            CardMemory::GpuUpload.to_string(),
            "card memory the CPU writes: GPU upload heaps"
        );
        let v = Vidmem {
            total: 12288 * MIB,
            free: 11872 * MIB,
        };
        assert_eq!(
            CardMemory::VendorVidmem(v).to_string(),
            "card memory the CPU writes: NVIDIA CPU-visible video memory (11872 MiB free of \
             12288 MiB; draws read it, no dispatch writes it)"
        );
        assert_eq!(
            vendor(Err(
                "nvapi64.dll is not installed (no driver of that vendor)".into()
            ))
            .to_string(),
            "card memory the CPU writes: none: the device makes no GPU upload heaps; NVIDIA \
             CPU-visible video memory: nvapi64.dll is not installed (no driver of that vendor)"
        );
        assert_eq!(
            choose(UploadHeaps::NotSupported, false, || unreachable!()).to_string(),
            "card memory the CPU writes: none: the device makes no GPU upload heaps; \
             ANACONDA_NVAPI_CPU_VIDMEM=0"
        );
    }

    #[test]
    fn only_the_vendor_memory_counts_its_hatch_once() {
        let hatches = HatchTally::new();
        CardMemory::GpuUpload.count(&hatches);
        CardMemory::None("no".into()).count(&hatches);
        assert_eq!(hatches.get(Hatch::CardMemoryReadOnly), 0);
        CardMemory::VendorVidmem(Vidmem { total: 1, free: 1 }).count(&hatches);
        assert_eq!(hatches.get(Hatch::CardMemoryReadOnly), 1);
    }

    #[test]
    fn a_heap_fits_the_free_bytes_with_the_reserve_kept() {
        let free = TWIN_RESERVE_BYTES + 10 * MIB;
        assert!(vidmem_fits(free, 10 * MIB), "at the edge");
        assert!(!vidmem_fits(free, 10 * MIB + 1), "one byte over");
        assert!(!vidmem_fits(0, 1));
    }

    #[test]
    fn a_heap_landed_when_free_fell_by_half_of_it() {
        let bytes = 16 * MIB;
        assert!(landed(100 * MIB, 84 * MIB, bytes), "by all");
        assert!(landed(100 * MIB, 92 * MIB, bytes), "by half");
        assert!(!landed(100 * MIB, 93 * MIB, bytes), "by under half");
        assert!(!landed(100 * MIB, 100 * MIB, bytes), "by nothing");
        assert!(!landed(100 * MIB, 120 * MIB, bytes), "rose");
    }
}
