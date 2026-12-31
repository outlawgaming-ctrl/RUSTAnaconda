//! What a device says about its memory when it is made (docs/design.md §2.1,
//! §2.5; step 67.0): the D3D12 runtime version it runs on (step 67.0a),
//! whether GPU upload heaps can be made, so the CPU can write card memory
//! through resizable BAR, whether BAR looks on, and the
//! adapter's budget. Said once a device, in one line; pure, so the wording
//! is tested on every platform.

use anaconda_measure::memory::{size_text, VideoMemory};
use std::fmt;

/// Whether the device makes GPU upload heaps
/// (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadHeaps {
    /// It does: card memory can be the CPU's home through BAR.
    Supported,
    /// The runtime asked and the driver said no.
    NotSupported,
    /// The runtime gave no answer: most often the OS's D3D12 predates the
    /// question and the Agility SDK was not used, but a lost device answers
    /// no query either.
    NotReported,
}

/// What one device says about its memory, for the line at its making.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// The D3D12 runtime's SDK version the device runs on
    /// (`ID3D12DeviceConfiguration::GetDesc().SDKVersion`); `None` when the
    /// device has no such interface, an OS runtime older than it.
    pub runtime: Option<u32>,
    /// GPU upload heaps.
    pub upload_heaps: UploadHeaps,
    /// Whether the adapter is UMA (an integrated GPU, or WARP); `None`
    /// when the device did not say.
    pub integrated: Option<bool>,
    /// The adapter's dedicated memory, as DXGI describes it.
    pub dedicated: u64,
    /// The OS's budget and the process's usage; `None` when not read.
    pub video: Option<VideoMemory>,
}

impl DeviceMemory {
    /// Whether resizable BAR looks on. No API says so directly: a discrete
    /// card reports GPU upload heaps only when all of its memory is CPU
    /// visible, and an integrated GPU needs no BAR.
    fn bar(&self) -> &'static str {
        match (self.integrated, self.upload_heaps) {
            (Some(true), _) => {
                "not needed (a UMA adapter, integrated or software, all its memory is CPU-visible)"
            }
            (Some(false), UploadHeaps::Supported) => {
                "appears on (a discrete card has GPU upload heaps only with all its memory CPU-visible)"
            }
            _ => "unknown (no query says)",
        }
    }
}

impl fmt::Display for DeviceMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let heaps = match self.upload_heaps {
            UploadHeaps::Supported => "supported",
            UploadHeaps::NotSupported => {
                "not supported (resizable BAR off, a driver without it, or the OS's graphics \
                 stack does not offer them)"
            }
            UploadHeaps::NotReported => {
                "not reported (no answer to the query: an OS D3D12 runtime that predates it \
                 with the Agility SDK not used, or a lost device)"
            }
        };
        write!(f, "[graphics] device memory: ")?;
        match self.runtime {
            Some(version) => write!(f, "D3D12 version {version}; ")?,
            None => write!(
                f,
                "D3D12 version not said (an OS runtime that predates the question); "
            )?,
        }
        write!(
            f,
            "GPU upload heaps {heaps}; resizable BAR {}; dedicated {}; ",
            self.bar(),
            size_text(self.dedicated)
        )?;
        match &self.video {
            Some(video) => write!(f, "{video}"),
            None => write!(f, "budget not read"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_measure::memory::{Segment, BYTES_PER_MIB};

    fn memory(upload_heaps: UploadHeaps, integrated: Option<bool>) -> DeviceMemory {
        DeviceMemory {
            runtime: None,
            upload_heaps,
            integrated,
            dedicated: 4 * BYTES_PER_MIB,
            video: None,
        }
    }

    #[test]
    fn bar_appears_on_only_for_a_discrete_card_with_upload_heaps() {
        let on = memory(UploadHeaps::Supported, Some(false)).to_string();
        assert!(on.contains("GPU upload heaps supported; resizable BAR appears on"));
        for (heaps, integrated) in [
            (UploadHeaps::NotSupported, Some(false)),
            (UploadHeaps::NotReported, Some(false)),
            (UploadHeaps::Supported, None),
        ] {
            let line = memory(heaps, integrated).to_string();
            assert!(line.contains("resizable BAR unknown"), "{line}");
        }
        let integrated = memory(UploadHeaps::NotSupported, Some(true)).to_string();
        assert!(
            integrated.contains("resizable BAR not needed"),
            "{integrated}"
        );
    }

    #[test]
    fn the_line_says_why_heaps_are_missing_and_gives_the_budget() {
        let mut m = memory(UploadHeaps::NotReported, Some(false));
        assert_eq!(
            m.to_string(),
            "[graphics] device memory: D3D12 version not said (an OS runtime that predates the \
             question); GPU upload heaps not reported (no answer to the query: an OS D3D12 \
             runtime that predates it with the Agility SDK not used, or a lost device); \
             resizable BAR unknown (no query says); dedicated 4.0 MiB; budget not read"
        );
        m.upload_heaps = UploadHeaps::NotSupported;
        m.runtime = Some(620);
        m.video = Some(VideoMemory {
            local: Segment {
                budget: 2 * BYTES_PER_MIB,
                usage: BYTES_PER_MIB,
            },
            non_local: Segment::default(),
        });
        let line = m.to_string();
        assert!(
            line.starts_with(
                "[graphics] device memory: D3D12 version 620; GPU upload heaps not \
                 supported (resizable BAR off, a driver without it, or the OS's graphics stack \
                 does not offer them)"
            ),
            "{line}"
        );
        assert!(
            line.ends_with(
                "local budget 2.0 MiB, usage 1.0 MiB; non-local budget 0 KiB, usage 0 KiB"
            ),
            "{line}"
        );
    }
}
