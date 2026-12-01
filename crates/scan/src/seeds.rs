//! Where recursive descent starts: the entry point, the TLS callbacks, the
//! exception table's function starts, and every relocated address that
//! points into an executable section (function pointers in tables). The
//! walk adds the addresses code takes with `lea reg, [rip+X]`: x64 code
//! makes those without a relocation, and a leaf function reached only
//! that way has no exception table entry either.

use crate::code::CodeMap;
use crate::site::ByOrigin;
use anaconda_loader::{Executable, LoadError};

/// How many seeds came from each source.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeedCounts {
    /// TLS callbacks in an executable section.
    pub tls_callbacks: usize,
    /// Function starts from the exception table.
    pub functions: usize,
    /// Relocated addresses that point into an executable section.
    pub relocation_targets: usize,
    /// Relocated addresses outside the image (absolute constants that
    /// happen to be relocated): not seeds, reported.
    pub relocations_outside_image: usize,
    /// TLS callbacks outside every executable section: not seeds, reported.
    pub callbacks_outside_code: usize,
    /// Targets of `lea reg, [rip+X]` in an executable section, queued by
    /// the walk where it found the `lea` (not yet decoded when queued).
    pub lea_targets: ByOrigin<u64>,
}

/// The seeds of `exe`, as RVAs inside `code`, in the order to push them
/// (the entry point last, so it is walked first), and their counts.
pub(crate) fn collect(
    exe: &Executable,
    code: &CodeMap,
) -> Result<(Vec<u32>, SeedCounts), LoadError> {
    let mut counts = SeedCounts::default();
    let mut seeds = Vec::new();
    for (i, &at) in exe.relocations.iter().enumerate() {
        let va = exe
            .u64_at_rva(at, "relocated address")
            .map_err(|e| match e {
                LoadError::Malformed { what, detail } => LoadError::Malformed {
                    what,
                    detail: format!("relocation {i} at {at:#x}: {detail}"),
                },
                other => other,
            })?;
        let rva = va
            .checked_sub(exe.image_base)
            .filter(|&r| r < u64::from(exe.size_of_image));
        match rva {
            None => counts.relocations_outside_image += 1,
            Some(rva) if code.locate(rva as u32).is_some() => {
                counts.relocation_targets += 1;
                seeds.push(rva as u32);
            }
            Some(_) => {}
        }
    }
    for f in &exe.functions {
        counts.functions += 1;
        seeds.push(f.begin);
    }
    for &callback in exe.tls.iter().flat_map(|t| &t.callbacks) {
        if code.locate(callback).is_some() {
            counts.tls_callbacks += 1;
            seeds.push(callback);
        } else {
            counts.callbacks_outside_code += 1;
        }
    }
    // The loader checked the entry point is in an executable section.
    seeds.push(exe.entry_rva);
    Ok((seeds, counts))
}
