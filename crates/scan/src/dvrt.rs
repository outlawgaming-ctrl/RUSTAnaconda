//! The DVRT cross-check: the linker's own lists of control transfers
//! against the sites the walk found. IMPORT_CONTROL_TRANSFER fix-ups
//! (type 3) are checked against `call/jmp [rip+slot]`, including that the
//! fix-up's IAT index names the site's slot; INDIR_CONTROL_TRANSFER
//! (type 4) against the other indirect calls and jumps; SWITCHABLE_BRANCH
//! (type 5) against the jump-table `jmp`s the walk resolved. Each measures
//! how complete the disassembly is, independently of the walk.

use crate::site::{BranchKind, IatKind, Sites};
use anaconda_loader::loadcfg::{import_transfers, indirect_transfers, switch_branches};
use anaconda_loader::pe::dir;
use anaconda_loader::{Executable, LoadError};

/// Bytes of one import address table slot.
const IAT_SLOT_SIZE: u64 = 8;

/// What the cross-check found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DvrtCheck {
    /// The executable has no DVRT: nothing to compare.
    NoTable,
    /// The DVRT's fix-ups compared with the walk's sites.
    Compared(DvrtMatch),
}

/// The comparison of the DVRT's fix-ups with the walk, by fix-up type.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DvrtMatch {
    /// IMPORT_CONTROL_TRANSFER fix-ups against `call/jmp [rip+slot]`.
    pub imports: FixupMatch,
    /// Matched import fix-ups whose IAT index names another slot than the
    /// site's; `None` when the image has no import address table
    /// directory to index.
    pub wrong_slot: Option<usize>,
    /// Matched import fix-ups whose call bit disagrees with the site: a
    /// call fix-up on a `jmp [rip+slot]`, or a jump fix-up on a call.
    pub wrong_kind: usize,
    /// INDIR_CONTROL_TRANSFER fix-ups against the indirect calls and jumps
    /// that are neither import sites nor resolved jump tables.
    pub indirect: FixupMatch,
    /// SWITCHABLE_BRANCH fix-ups against the resolved jump-table `jmp`s.
    pub switches: FixupMatch,
}

/// One fix-up type compared with the sites of its kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FixupMatch {
    /// Fix-ups of this type.
    pub fixups: usize,
    /// Fix-ups inside a site the walk found.
    pub matched: usize,
    /// RVAs of fix-ups the walk did not find, the first few.
    pub missed: Vec<u32>,
    /// Fix-ups the walk did not find, in all.
    pub missed_count: usize,
    /// Sites of this kind with no fix-up.
    pub unlisted_sites: usize,
}

/// Compares the fix-ups of `exe`'s DVRT with `sites`, listing at most
/// `listed` missed fix-ups of each type. A fix-up matches a site when it
/// lies inside the site's instruction (it may name the opcode or a
/// prefix).
pub fn cross_check(exe: &Executable, sites: &Sites, listed: usize) -> Result<DvrtCheck, LoadError> {
    let Some(dvrt) = exe.load_config.as_ref().and_then(|lc| lc.dvrt.as_ref()) else {
        return Ok(DvrtCheck::NoTable);
    };
    let import_fixups = import_transfers(exe, dvrt)?;
    let direct: Vec<_> = sites.iat.iter().filter(|s| s.kind.is_direct()).collect();
    let (imports, hits) = compare(
        import_fixups.iter().map(|f| f.rva),
        direct.iter().map(|s| (s.rva, s.len)),
        listed,
    );
    let wrong_slot = exe.directory(dir::IAT).map(|iat| {
        import_fixups
            .iter()
            .zip(&hits)
            .filter_map(|(f, hit)| Some((f, direct[(*hit)?])))
            .filter(|(f, site)| {
                u64::from(iat.rva) + u64::from(f.iat_index) * IAT_SLOT_SIZE
                    != u64::from(site.slot_rva)
            })
            .count()
    });
    let wrong_kind = import_fixups
        .iter()
        .zip(&hits)
        .filter_map(|(f, hit)| Some((f, direct[(*hit)?])))
        .filter(|(f, site)| f.call != (site.kind == IatKind::Call))
        .count();
    let branches = |kinds: &'static [BranchKind]| {
        sites
            .branches
            .iter()
            .filter(move |s| kinds.contains(&s.kind))
            .map(|s| (s.rva, s.len))
    };
    let (indirect, _) = compare(
        indirect_transfers(exe, dvrt)?.iter().map(|f| f.rva),
        branches(&[BranchKind::Call, BranchKind::Jmp]),
        listed,
    );
    let (switches, _) = compare(
        switch_branches(exe, dvrt)?.iter().map(|f| f.rva),
        branches(&[BranchKind::SwitchJmp]),
        listed,
    );
    Ok(DvrtCheck::Compared(DvrtMatch {
        imports,
        wrong_slot,
        wrong_kind,
        indirect,
        switches,
    }))
}

/// Matches each fix-up RVA with the site (RVA, length) holding it, listing
/// at most `listed` misses. Also gives, per fix-up, the index in `sites`
/// of the site it matched.
fn compare(
    fixups: impl Iterator<Item = u32>,
    sites: impl Iterator<Item = (u32, u8)>,
    listed: usize,
) -> (FixupMatch, Vec<Option<usize>>) {
    let mut spans: Vec<(u32, u32, usize)> = sites
        .enumerate()
        .map(|(i, (rva, len))| (rva, rva + u32::from(len), i))
        .collect();
    spans.sort_unstable();
    let mut hit = vec![false; spans.len()];
    let mut out = FixupMatch::default();
    let mut matched = Vec::new();
    for rva in fixups {
        out.fixups += 1;
        let after = spans.partition_point(|&(start, ..)| start <= rva);
        match after.checked_sub(1) {
            Some(i) if rva < spans[i].1 => {
                hit[i] = true;
                out.matched += 1;
                matched.push(Some(spans[i].2));
            }
            _ => {
                out.missed_count += 1;
                if out.missed.len() < listed {
                    out.missed.push(rva);
                }
                matched.push(None);
            }
        }
    }
    out.unlisted_sites = hit.iter().filter(|&&h| !h).count();
    (out, matched)
}
