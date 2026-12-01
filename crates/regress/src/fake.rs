//! What the test double `anaconda-regress-fake` draws and how it fails,
//! shared by the fake program and the runner's tests so neither copies the
//! other's numbers.

/// Size of a fake frame.
pub const WIDTH: u32 = 64;
pub const HEIGHT: u32 = 36;
/// Exit status of `--crash`.
pub const CRASH_STATUS: u8 = 3;
