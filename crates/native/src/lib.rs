//! `anaconda-native`: the title's image running in this process (step 1 of
//! `docs/design.md`).
//!
//! The console's code is x86-64 with the Win64 ABI, so step 1 translates no
//! instructions: [`load::load`] maps the image into this process, binds every
//! import slot (and every delay-import slot, eagerly) to a host function or a
//! loud stub trampoline, applies the title's patch plan ([`patch`]), and sets
//! each section's page protection. The host
//! calls title code only through [`entry::enter`], and a stub under
//! `ANACONDA_STUBS=trap` (or a host panic inside a stub) abandons back to the
//! innermost enter, ending the run with an [`run_end::Outcome`].
//!
//! | Module | What it does |
//! |---|---|
//! | [`thunk`] | stub trampolines and their arena (pure) |
//! | [`table`] | the host table and declared stub failures (pure) |
//! | [`plan`] | what each import slot will hold (pure) |
//! | [`patch`] | the patch plan applied to the mapped image, and its island |
//! | [`fault`] | the patch-site handler: trap sites, island faults, foreign threads |
//! | [`seh`] | title exceptions: the registered exception table, the enter's stop |
//! | [`tls`] | implicit TLS: the run's slot, each title thread's block, TLS callbacks |
//! | [`space`] | the title's address space: Windows and unix backends |
//! | [`entry`] | the assembly crossings: stub entry, enter, abandon |
//! | [`mod@load`] | map, bind, protect; run the entry point |
//! | [`run_end`] | how a run ends, and the event the host blocks on |
//!
//! Real runs need a Windows host. Linux x86-64 runs the bridge tests only:
//! it has no SEH dispatcher, so it does not claim to run a title.

#![deny(missing_docs)]

#[cfg(not(target_arch = "x86_64"))]
compile_error!("anaconda-native runs x86-64 title code natively, so it needs an x86-64 host");

pub mod context;
pub mod entry;
pub mod fault;
pub mod load;
pub mod patch;
pub mod plan;
pub mod run_end;
pub mod seh;
pub mod space;
pub mod table;
pub mod thunk;
pub mod tls;

pub use context::{with_current, with_run, RunContext};
pub use load::{load, Loaded};
pub use patch::{Applied, PatchError, Patching};
pub use run_end::{Outcome, Stop, StopReason};
pub use space::Placement;
pub use table::{Failure, HostTable};

/// The x86-64 base page size: the unit of page protection on Windows and
/// Linux, and of the patch island the plan sizes.
pub use anaconda_scan::plan::PAGE_SIZE;
