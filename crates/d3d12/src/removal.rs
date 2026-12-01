//! A removed device, as recorded: why (the device's removed reason) and,
//! with the debug layer's DRED on, what the GPU was doing; and what a
//! present's result means. Pure data, tested headless.

use std::fmt;

/// `DXGI_ERROR_DEVICE_HUNG`: the GPU took too long on a command.
pub const DEVICE_HUNG: u32 = 0x887A_0006;
/// `DXGI_ERROR_DEVICE_REMOVED`: the GPU was unplugged or its driver
/// updated.
pub const DEVICE_REMOVED: u32 = 0x887A_0005;
/// `DXGI_ERROR_DEVICE_RESET`: a badly formed command reset the GPU.
pub const DEVICE_RESET: u32 = 0x887A_0007;
/// `DXGI_ERROR_DRIVER_INTERNAL_ERROR`: the driver failed.
pub const DRIVER_INTERNAL_ERROR: u32 = 0x887A_0020;
/// `DXGI_ERROR_INVALID_CALL`: the application made an invalid call.
pub const INVALID_CALL: u32 = 0x887A_0001;

/// `S_OK`.
const OK: u32 = 0;
/// `DXGI_STATUS_OCCLUDED`: the window cannot be seen (minimised, covered);
/// nothing was shown, and nothing is wrong.
pub const STATUS_OCCLUDED: u32 = 0x087A_0001;

/// What a present's result means for the presenter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    /// The frame reached the screen.
    Shown,
    /// Nothing was shown, and nothing is wrong (occluded).
    Hidden,
    /// The device is gone: record why and rebuild everything on it.
    DeviceLost,
    /// Any other error.
    Failed,
}

/// What `Present`'s result (an `HRESULT`'s bits) means.
pub fn present_outcome(code: u32) -> PresentOutcome {
    match code {
        OK => PresentOutcome::Shown,
        STATUS_OCCLUDED => PresentOutcome::Hidden,
        DEVICE_HUNG | DEVICE_REMOVED | DEVICE_RESET | DRIVER_INTERNAL_ERROR => {
            PresentOutcome::DeviceLost
        }
        _ => PresentOutcome::Failed,
    }
}

/// What a removed reason code means, for the log.
pub fn reason_name(code: u32) -> &'static str {
    match code {
        DEVICE_HUNG => "device hung (a command ran too long)",
        DEVICE_REMOVED => "device removed (unplugged or driver updated)",
        DEVICE_RESET => "device reset (a badly formed command)",
        DRIVER_INTERNAL_ERROR => "driver internal error",
        INVALID_CALL => "invalid call",
        _ => "unknown reason",
    }
}

/// A device removal, recorded once when it is first seen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Removal {
    /// The device's removed reason (an `HRESULT`'s bits).
    pub code: u32,
    /// Where it was seen (a present, a fence wait, the hang watch).
    pub seen_at: String,
    /// DRED's breadcrumbs and page fault, one line each; empty without the
    /// debug switch.
    pub dred: Vec<String>,
}

impl fmt::Display for Removal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GPU device removed at {}: {:#010x} {}",
            self.seen_at,
            self.code,
            reason_name(self.code)
        )?;
        for line in &self.dred {
            write!(f, "\n  {line}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_results_sort_into_outcomes() {
        assert_eq!(present_outcome(0), PresentOutcome::Shown);
        assert_eq!(present_outcome(STATUS_OCCLUDED), PresentOutcome::Hidden);
        for lost in [
            DEVICE_HUNG,
            DEVICE_REMOVED,
            DEVICE_RESET,
            DRIVER_INTERNAL_ERROR,
        ] {
            assert_eq!(
                present_outcome(lost),
                PresentOutcome::DeviceLost,
                "{lost:#x}"
            );
        }
        assert_eq!(present_outcome(INVALID_CALL), PresentOutcome::Failed);
        // Another success code is not a shown frame.
        assert_eq!(present_outcome(1), PresentOutcome::Failed);
    }

    #[test]
    fn known_reasons_are_named_and_unknown_ones_kept_as_codes() {
        assert_eq!(
            reason_name(DEVICE_HUNG),
            "device hung (a command ran too long)"
        );
        assert_eq!(reason_name(0x8000_4005), "unknown reason");
        let r = Removal {
            code: 0x8000_4005,
            seen_at: "present".into(),
            dred: vec!["breadcrumb: draw".into()],
        };
        assert_eq!(
            r.to_string(),
            "GPU device removed at present: 0x80004005 unknown reason\n  breadcrumb: draw"
        );
    }
}
