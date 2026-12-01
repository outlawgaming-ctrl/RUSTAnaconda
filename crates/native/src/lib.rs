//! `anaconda-native`: the title's image running in this process (step 1 of
//! `docs/design.md`).
//!
//! | Module | What it does |
//! |---|---|
//! | [`thunk`] | stub trampolines and their arena (pure) |
//! | [`table`] | the host table and declared stub failures (pure) |
//! | [`plan`] | what each import slot will hold (pure) |
//! | [`space`] | the title's address space: Windows and unix backends |
//! | [`run_end`] | how a run ends, and the event the host blocks on |

#![deny(missing_docs)]

#[cfg(not(target_arch = "x86_64"))]
compile_error!("anaconda-native runs x86-64 title code natively, so it needs an x86-64 host");

pub mod plan;
pub mod run_end;
pub mod space;
pub mod table;
pub mod thunk;

pub use run_end::{Outcome, Stop, StopReason};
pub use space::Placement;
pub use table::{Failure, HostTable};

/// The x86-64 base page size: the unit of page protection on Windows and
/// Linux.
pub const PAGE_SIZE: usize = 0x1000;
