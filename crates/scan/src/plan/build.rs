//! Building the plan from the scan's site records.

use super::{
    feature_name, hex, Patch, PatchKind, PatchPlan, PlanError, Reason, Refusal, SiteClass,
    TlsSlotRule, FORMAT, INT3,
};
use crate::census::mnemonic;
use crate::encode::JMP_REL32_SIZE;
use crate::isa::{extensions, HostIsa};
use crate::routine::{self, Refuse, Replacement};
use crate::site::{Access, IsaSite, Origin, Segment, TebForm, TebSite};
use crate::teb::{field_name, offset::TLS_POINTER};
use crate::Scan;
use anaconda_loader::loadcfg::{import_transfers, indirect_transfers, switch_branches};
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::{unwind, Executable, LoadError};
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, Register};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

/// Decode as the console's (AMD) CPU does, like the walk.
const DECODER_OPTIONS: u32 = DecoderOptions::AMD;
const BITNESS: u32 = 64;
/// The longest x86-64 instruction.
const MAX_INSTRUCTION: usize = 15;
/// Bytes a DIR64 base relocation changes.
const RELOCATION_SIZE: u64 = 8;
const WHAT: &str = "patch site";

/// SHA-256 of the file `exe` was parsed from, lower-case hex: the name of
/// its work folder and the key its plan is checked against.
pub fn exe_sha256(exe: &Executable) -> String {
    hex(&Sha256::digest(exe.file()))
}

/// The patch plan for `exe` from `scan`, for a host with `host`'s
/// features. Fails with every refusal when any site the run needs patched
/// cannot be ([`PlanError::Refused`]).
pub fn build(exe: &Executable, scan: &Scan, host: &HostIsa) -> Result<PatchPlan, PlanError> {
    let mut p = Planner::new(exe, host)?;
    for site in &scan.sites.teb {
        p.teb_site(site)?;
    }
    let mut native = BTreeSet::new();
    for site in &scan.sites.isa {
        if host.runs(site.code) {
            native.extend(extensions(site.code).map(feature_name));
        } else {
            p.isa_site(site)?;
        }
    }
    p.patches.sort_by_key(|patch| patch.rva);
    let plan = PatchPlan {
        format: FORMAT,
        exe_sha256: exe_sha256(exe),
        tls_slot_rule: TlsSlotRule::TEB_INLINE,
        native_features: native.into_iter().collect(),
        patches: p.patches,
        refusals: p.refusals,
    };
    if !plan.refusals.is_empty() {
        return Err(PlanError::Refused(Box::new(plan)));
    }
    // Sites are distinct instructions and relocated instructions are never
    // sites, so this holds; checked so a planner bug is loud.
    plan.validate().map_err(|detail| {
        PlanError::Image(LoadError::Malformed {
            what: "patch plan",
            detail,
        })
    })?;
    Ok(plan)
}

/// What the planner does with a TEB access.
enum TebPlan {
    /// Rewrite its displacement to the TLS slot.
    Rewrite,
    /// Leave it: a listed field the host's TEB holds as the title expects.
    Native,
    /// Refuse it.
    Refuse(SiteClass, Reason),
}

/// What the TLS rewrite does with `site`.
fn teb_plan(site: &TebSite) -> TebPlan {
    let listed = field_name(site.segment, site.offset).is_some();
    match site.form {
        TebForm::Absolute if site.segment == Segment::Gs && site.offset == TLS_POINTER => {
            if site.access == Access::None {
                TebPlan::Refuse(SiteClass::Tls, Reason::TlsNotRewritable)
            } else {
                TebPlan::Rewrite
            }
        }
        TebForm::ViaSelf if site.offset == TLS_POINTER => {
            TebPlan::Refuse(SiteClass::Tls, Reason::TlsNotRewritable)
        }
        TebForm::Absolute | TebForm::ViaSelf if listed => TebPlan::Native,
        _ => TebPlan::Refuse(SiteClass::Teb, Reason::UnknownTebAccess),
    }
}

/// Whether a site reached by `origin` at `rva..rva + len` is trusted to be
/// code: found by descent, or holding a DVRT fix-up (`fixups`, sorted).
pub(crate) fn trusted(origin: Origin, rva: u32, len: u8, fixups: &[u32]) -> bool {
    if origin == Origin::Descent {
        return true;
    }
    let first = fixups.partition_point(|&f| f < rva);
    fixups
        .get(first)
        .is_some_and(|&f| u64::from(f) < u64::from(rva) + u64::from(len))
}

struct Planner<'e, 'a> {
    exe: &'e Executable<'a>,
    host: &'e HostIsa,
    /// Base relocation RVAs, sorted.
    relocations: Vec<u32>,
    /// DVRT control-transfer fix-up RVAs, sorted.
    fixups: Vec<u32>,
    patches: Vec<Patch>,
    refusals: Vec<Refusal>,
}

impl<'e, 'a> Planner<'e, 'a> {
    fn new(exe: &'e Executable<'a>, host: &'e HostIsa) -> Result<Self, LoadError> {
        let mut relocations = exe.relocations.clone();
        relocations.sort_unstable();
        let mut fixups = Vec::new();
        if let Some(dvrt) = exe.load_config.as_ref().and_then(|lc| lc.dvrt.as_ref()) {
            fixups.extend(import_transfers(exe, dvrt)?.iter().map(|f| f.rva));
            fixups.extend(indirect_transfers(exe, dvrt)?.iter().map(|f| f.rva));
            fixups.extend(switch_branches(exe, dvrt)?.iter().map(|f| f.rva));
        }
        fixups.sort_unstable();
        Ok(Planner {
            exe,
            host,
            relocations,
            fixups,
            patches: Vec::new(),
            refusals: Vec::new(),
        })
    }

    fn refuse(&mut self, rva: u32, len: u8, code: Code, class: SiteClass, reason: Reason) {
        self.refusals.push(Refusal {
            rva,
            len,
            mnemonic: mnemonic(code),
            class,
            reason,
        });
    }

    /// The instruction at `rva`, decoded from the file.
    fn decode(&self, rva: u32) -> Result<Instruction, LoadError> {
        let section = self
            .exe
            .section_of(rva)
            .ok_or_else(|| malformed(format!("{rva:#x} is outside every section")))?;
        let data = self.exe.section_data(section);
        let at = (rva - section.virtual_address) as usize;
        let window = data
            .get(at..data.len().min(at + MAX_INSTRUCTION))
            .ok_or_else(|| malformed(format!("{rva:#x} is past its section's file data")))?;
        let mut d = Decoder::new(BITNESS, window, DECODER_OPTIONS);
        Ok(d.decode())
    }

    /// The `len` file bytes at `rva`.
    fn bytes(&self, rva: u32, len: usize) -> Result<Vec<u8>, LoadError> {
        Ok(self.exe.file_slice_at_rva(rva, len, WHAT)?.to_vec())
    }

    fn teb_site(&mut self, site: &TebSite) -> Result<(), LoadError> {
        let (class, reason) = match teb_plan(site) {
            TebPlan::Native => return Ok(()),
            TebPlan::Refuse(class, reason) => (class, reason),
            TebPlan::Rewrite => match self.problem(site.rva, site.len, site.origin, site.len)? {
                Some(reason) => (SiteClass::Tls, reason),
                None => return self.rewrite_tls(site),
            },
        };
        self.refuse(site.rva, site.len, site.code, class, reason);
        Ok(())
    }

    /// Plans the TLS rewrite of the `gs:[0x58]` instruction `site`.
    fn rewrite_tls(&mut self, site: &TebSite) -> Result<(), LoadError> {
        let rva = site.rva;
        let bytes = self.bytes(rva, usize::from(site.len))?;
        let mut d = Decoder::new(BITNESS, &bytes, DECODER_OPTIONS);
        let decoded = d.decode();
        if decoded.len() != bytes.len() || decoded.code() != site.code {
            return Err(malformed(format!(
                "the TLS site at {rva:#x} decodes differently from the scan"
            )));
        }
        let offsets = d.get_constant_offsets(&decoded);
        let (disp_offset, disp_size) = (offsets.displacement_offset(), offsets.displacement_size());
        let disp = bytes.get(disp_offset..disp_offset + disp_size);
        let names_tls = disp.is_some_and(|d| {
            let mut wide = [0u8; 8];
            wide[..d.len()].copy_from_slice(d);
            u64::from_le_bytes(wide) == u64::from(TLS_POINTER)
        });
        if decoded.segment_prefix() != Register::GS || !names_tls {
            return Err(malformed(format!(
                "the TLS site at {rva:#x} has no gs:[{TLS_POINTER:#x}] displacement to rewrite"
            )));
        }
        self.patches.push(Patch {
            rva,
            expect: bytes.clone(),
            replace: bytes,
            // Both lie inside an instruction of at most 15 bytes.
            kind: PatchKind::TlsSlot {
                disp_offset: disp_offset as u8,
                disp_size: disp_size as u8,
            },
        });
        Ok(())
    }

    fn isa_site(&mut self, site: &IsaSite) -> Result<(), LoadError> {
        let IsaSite {
            rva,
            code,
            len,
            origin,
            target_free,
        } = *site;
        let instr = self.decode(rva)?;
        if instr.len() != usize::from(len) || instr.code() != code {
            return Err(malformed(format!(
                "the site at {rva:#x} decodes differently from the scan"
            )));
        }
        let refuse = |p: &mut Self, reason| {
            p.refuse(rva, len, code, SiteClass::Isa, reason);
            Ok(())
        };
        let replacement = match routine::replacement(&instr) {
            Ok(r) => r,
            Err(Refuse::UndefinedFields { len, index }) => {
                return refuse(self, Reason::UndefinedFields { len, index })
            }
            Err(Refuse::Unsupported) => return refuse(self, Reason::NoExactReplacement),
        };
        if let Some(reason) = self.problem(rva, len, origin, len)? {
            return refuse(self, reason);
        }
        let expect = self.bytes(rva, usize::from(len))?;
        let patch = match replacement {
            Replacement::InPlace(replace) => Patch {
                rva,
                expect,
                replace,
                kind: PatchKind::InPlace,
            },
            Replacement::Routine(routine) => match self.island(rva, len, origin, target_free)? {
                Some(covered) => {
                    let mut replace = routine;
                    replace.extend_from_slice(&covered[usize::from(len)..]);
                    Patch {
                        rva,
                        expect: covered,
                        replace,
                        kind: PatchKind::Island { site_len: len },
                    }
                }
                None => {
                    let mut replace = expect.clone();
                    replace[0] = INT3;
                    Patch {
                        rva,
                        expect,
                        replace,
                        kind: PatchKind::Trap,
                    }
                }
            },
        };
        self.patches.push(patch);
        Ok(())
    }

    /// The bytes a `jmp rel32` at the `len`-byte site at `rva` covers:
    /// the site and as many whole instructions after it as the jump needs,
    /// each one that runs the same from the island. `None` when 5 bytes
    /// cannot be had that way within `target_free`, or the longer span
    /// would touch a prolog, an epilog or a relocation.
    fn island(
        &self,
        rva: u32,
        len: u8,
        origin: Origin,
        target_free: u8,
    ) -> Result<Option<Vec<u8>>, LoadError> {
        let mut total = usize::from(len);
        while total < JMP_REL32_SIZE {
            let at = rva + total as u32;
            let next = self.decode(at)?;
            if next.is_invalid() || !self.movable(&next) {
                return Ok(None);
            }
            total += next.len();
        }
        if total > usize::from(target_free) {
            return Ok(None);
        }
        let span = total as u8;
        if self.problem(rva, span, origin, len)?.is_some() {
            return Ok(None);
        }
        Ok(Some(self.bytes(rva, total)?))
    }

    /// Whether `instr` runs the same copied into the island: it only falls
    /// through, names no address relative to rip, uses no segment the
    /// TLS rewrite owns, and runs on this host.
    fn movable(&self, instr: &Instruction) -> bool {
        instr.flow_control() == FlowControl::Next
            && !instr.is_ip_rel_memory_operand()
            && !matches!(instr.segment_prefix(), Register::FS | Register::GS)
            && self.host.runs(instr.code())
    }

    /// Why a patch of `span` bytes at `rva`, over a site of `site_len`
    /// bytes reached by `origin`, would be wrong, if it would.
    fn problem(
        &self,
        rva: u32,
        span: u8,
        origin: Origin,
        site_len: u8,
    ) -> Result<Option<Reason>, LoadError> {
        if !trusted(origin, rva, site_len, &self.fixups) {
            return Ok(Some(Reason::SweepOnly));
        }
        let end = u64::from(rva) + u64::from(span);
        let first = self
            .relocations
            .partition_point(|&r| u64::from(r) + RELOCATION_SIZE <= u64::from(rva));
        if self
            .relocations
            .get(first)
            .is_some_and(|&r| u64::from(r) < end)
        {
            return Ok(Some(Reason::Relocated));
        }
        // A span never reaches into the next function: every function
        // start is a seed, so `target_free` stops before it.
        let Some(f) = self.function_at(rva) else {
            // A leaf function with no exception table entry has no prolog
            // or epilog for the unwinder to read.
            return Ok(None);
        };
        let info = unwind::parse(self.exe, f.unwind_info)?;
        let prolog_end = u64::from(f.begin) + u64::from(info.prolog_size);
        if u64::from(rva) < prolog_end {
            return Ok(Some(Reason::InProlog { function: f.begin }));
        }
        let epilog_size = u64::from(info.epilog_size.unwrap_or(0));
        let in_epilog = info.epilogs.iter().any(|&distance| {
            let start = u64::from(f.end).saturating_sub(u64::from(distance));
            u64::from(rva) < start + epilog_size && start < end
        });
        if in_epilog {
            return Ok(Some(Reason::InEpilog { function: f.begin }));
        }
        Ok(None)
    }

    /// The exception table entry holding `rva` (sorted, not overlapping).
    fn function_at(&self, rva: u32) -> Option<&'e RuntimeFunction> {
        let functions = &self.exe.functions;
        let after = functions.partition_point(|f| f.begin <= rva);
        let f = functions.get(after.checked_sub(1)?)?;
        (rva < f.end).then_some(f)
    }
}

fn malformed(detail: String) -> LoadError {
    LoadError::Malformed { what: WHAT, detail }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sweep_site_is_trusted_only_with_a_dvrt_fixup_inside_it() {
        let fixups = [0x1000, 0x2008];
        assert!(trusted(Origin::Descent, 0x3000, 9, &fixups));
        assert!(!trusted(Origin::Sweep, 0x3000, 9, &fixups));
        // A fix-up at the first byte, the last byte, and one past it.
        assert!(trusted(Origin::Sweep, 0x1000, 9, &fixups));
        assert!(trusted(Origin::Sweep, 0x2000, 9, &fixups));
        assert!(!trusted(Origin::Sweep, 0x1ff8, 8, &fixups));
        assert!(!trusted(Origin::Sweep, 0x2009, 9, &fixups));
        assert!(!trusted(Origin::Sweep, 0x2000, 8, &fixups));
    }
}
