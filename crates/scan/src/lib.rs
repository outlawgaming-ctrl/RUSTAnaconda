//! `anaconda-scan`: the read-only code census (§5 step 1, PR 3 of the step 1
//! design).
//!
//! The host runs the title's own x86-64 code, so before it does, the scan
//! finds every place the code depends on something the host must check or
//! rewrite: TEB accesses through `gs:` (the TLS rewrite), instructions the
//! host CPU may lack ([`isa`]), system calls, fast fails, `int3`,
//! privileged instructions, and calls through import slots. It decodes
//! with recursive descent from the seeds ([`seeds`]), the addresses code
//! takes with `lea reg, [rip+X]` and the jump tables it resolves (along
//! one run, or across a whole function), then
//! sweeps every function range of the exception table ([`scan`]), and
//! keeps compact site
//! records ([`site`]), never decoded instructions. It also reports W+X
//! sections, decode failures, a DVRT cross-check ([`dvrt`]) and coverage.
//!
//! The patch plan ([`plan`], PR 4) is built from these records, with exact
//! replacements ([`routine`]) for instructions the host lacks, encoded by
//! [`encode`]. The scan changes nothing and runs nothing; [`census`]
//! prints what it found.
//!
//! The executable is the player's own file. Census output describes it and
//! stays in the local work folder (DATA-RULES.md).

#![deny(missing_docs)]

mod bits;
pub mod census;
mod code;
pub mod dvrt;
pub mod encode;
pub mod iat;
pub mod isa;
pub mod plan;
pub mod routine;
pub mod seeds;
pub mod site;
mod switch;
pub mod teb;
mod walk;

pub use walk::WalkStats;

use anaconda_loader::pe::scn;
use anaconda_loader::{Executable, LoadError};
use code::CodeMap;
use dvrt::DvrtCheck;
use iat::ImportSlots;
use seeds::SeedCounts;
use site::Sites;

/// Limits the scan keeps to. Passed in, so tests can lower them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caps {
    /// Most bytes of executable sections. The walk's three bitmaps cost
    /// three eighths of a byte per byte; large titles have about 100 MB of
    /// code.
    pub code_bytes: u64,
    /// Most site records of every kind together. Each costs at most 16
    /// bytes, and code made of one-byte sites (`hlt` ...) would otherwise
    /// cost several times its own size; large titles have a few hundred
    /// thousand. A scan that finds more refuses the image.
    pub site_records: usize,
    /// Most decode failures, missed DVRT fix-ups and undecoded runs listed
    /// by RVA (all are counted).
    pub failures_listed: usize,
    /// Most instruction visits the function-wide jump table analysis
    /// makes in one function. Each visit keeps about 700 bytes of state
    /// per instruction of the function until the function is done; real
    /// functions converge in a few visits per instruction.
    pub switch_flow_visits: usize,
}

impl Default for Caps {
    fn default() -> Self {
        Caps {
            code_bytes: 512 << 20,
            site_records: 1 << 22,
            failures_listed: 32,
            switch_flow_visits: 1 << 20,
        }
    }
}

/// How much of the code the walk decoded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    /// Bytes of executable sections.
    pub code_bytes: u64,
    /// Bytes of them inside a decoded instruction.
    pub code_covered: u64,
    /// Bytes inside the exception table's function ranges.
    pub function_bytes: u64,
    /// Bytes of them inside a decoded instruction.
    pub function_covered: u64,
    /// File-data bytes outside every function range that no instruction
    /// covers and that are neither `int3` nor zero: code nothing reached,
    /// or data in code. Not assumed to be padding.
    pub unexplained_bytes: u64,
    /// RVAs where runs of those bytes start, the first few.
    pub unexplained_runs: Vec<u32>,
}

/// Everything the scan found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scan {
    /// Where descent started.
    pub seeds: SeedCounts,
    /// The site records.
    pub sites: Sites,
    /// The walk's own counts.
    pub walk: WalkStats,
    /// How much it decoded.
    pub coverage: Coverage,
    /// Names of sections that are both writable and executable.
    pub wx_sections: Vec<String>,
    /// The DVRT cross-check.
    pub dvrt: DvrtCheck,
}

/// Scans the code of `exe` within `caps`.
pub fn scan(exe: &Executable, caps: &Caps) -> Result<Scan, LoadError> {
    let mut code = CodeMap::new(exe, caps.code_bytes)?;
    let slots = ImportSlots::new(exe);
    let (seeds, mut seed_counts) = seeds::collect(exe, &code)?;
    let mut walked = walk::walk(exe, &mut code, &slots, seeds, caps)?;
    seed_counts.lea_targets = walked.lea_targets;
    for site in &mut walked.sites.isa {
        site.target_free = code.target_free(site.rva, site::TARGET_WINDOW);
    }
    let (unexplained_bytes, unexplained_runs) =
        code.unexplained(&exe.functions, caps.failures_listed);
    let coverage = Coverage {
        code_bytes: code.total_bytes(),
        code_covered: code.covered_bytes(),
        function_bytes: exe
            .functions
            .iter()
            .map(|f| u64::from(f.end.saturating_sub(f.begin)))
            .sum(),
        function_covered: exe
            .functions
            .iter()
            .map(|f| code.covered_in(f.begin, f.end))
            .sum(),
        unexplained_bytes,
        unexplained_runs,
    };
    let dvrt = dvrt::cross_check(exe, &walked.sites, caps.failures_listed)?;
    Ok(Scan {
        seeds: seed_counts,
        sites: walked.sites,
        walk: walked.stats,
        coverage,
        wx_sections: wx_sections(exe),
        dvrt,
    })
}

/// Names of the sections of `exe` that may be both written and run.
pub fn wx_sections(exe: &Executable) -> Vec<String> {
    let wx = scn::MEM_WRITE | scn::MEM_EXECUTE;
    exe.sections
        .iter()
        .filter(|s| s.characteristics & wx == wx)
        .map(|s| s.name.clone())
        .collect()
}
