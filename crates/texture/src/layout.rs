//! The element order a description asks for.

use std::fmt;

/// Set in the layout field when the title names one of the console's own
/// modes; the mode's number is in the bits below it.
const CONSOLE_MODE: u32 = 0x100;
/// The console mode whose order is rows.
pub const ROWS_MODE: u8 = 0;
/// The console mode of 64 KiB tiles: `ADDR_SW_64KB_D` in the vendor's
/// address library.
pub const TILES_64K_MODE: u8 = 10;
/// The mode numbers runs have shown.
const SEEN_MODES: [u8; 5] = [ROWS_MODE, 2, 5, 9, TILES_64K_MODE];

/// The element order a description asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// The field is 0: normally the host's own answer to the title's
    /// `XGSuggestSwizzleMode`, sent back as the layout.
    Unspecified,
    /// One of the console's own modes, by its number. [`ROWS_MODE`] here
    /// is the title's own explicit choice of rows.
    Mode(u8),
}

/// A layout field holding a value no run has shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownLayout(pub u32);

impl fmt::Display for UnknownLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "texture layout {:#x} is not known", self.0)
    }
}

impl std::error::Error for UnknownLayout {}

impl Layout {
    /// Reads a description's layout field. Runs have shown 0, 0x100, 0x102,
    /// 0x105, 0x109 (run 98: ten texture computers, 2D, one mip) and 0x10a;
    /// the PC's own values (1 to 3) and anything else are refused until a
    /// run shows them.
    pub fn from_field(field: u32) -> Result<Self, UnknownLayout> {
        match field {
            0 => Ok(Self::Unspecified),
            _ => SEEN_MODES
                .into_iter()
                .find(|&mode| field == CONSOLE_MODE + u32::from(mode))
                .map(Self::Mode)
                .ok_or(UnknownLayout(field)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fields_runs_have_shown_are_read() {
        assert_eq!(Layout::from_field(0), Ok(Layout::Unspecified));
        assert_eq!(Layout::from_field(0x100), Ok(Layout::Mode(0)));
        assert_eq!(Layout::from_field(0x102), Ok(Layout::Mode(2)));
        assert_eq!(Layout::from_field(0x105), Ok(Layout::Mode(5)));
        assert_eq!(Layout::from_field(0x109), Ok(Layout::Mode(9)));
        assert_eq!(Layout::from_field(0x10a), Ok(Layout::Mode(10)));
    }

    #[test]
    fn any_other_field_is_refused_by_value() {
        for field in [1, 3, 0xff, 0x101, 0x11f, 0x120, 0x200, 0x1_0100, u32::MAX] {
            assert_eq!(Layout::from_field(field), Err(UnknownLayout(field)));
        }
        assert_eq!(
            UnknownLayout(0x120).to_string(),
            "texture layout 0x120 is not known"
        );
    }
}
