//! Building the plan from the scan's site records.

use super::{
    feature_name, hex, tls_displacement, Patch, PatchKind, PatchPlan, PlanError, Reason, Refusal,
    SiteClass, TlsSlotRule, BITNESS, DECODER_OPTIONS, FORMAT, INT3,
};
use crate::census::mnemonic;
use crate::encode::JMP_REL32_SIZE;
use crate::isa::{extensions, HostIsa};
use crate::routine::{self, Refuse, Replacement};
use crate::site::{Access, BranchKind, IsaSite, Origin, Segment, TebForm, TebSite};
use crate::teb::{field_name, offset::TLS_POINTER};
use crate::Scan;
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::unwind::{self, Tail, UnwindInfo, MAX_CHAIN_DEPTH};
use anaconda_loader::{Executable, LoadError};
use iced_x86::{Code, Decoder, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpKind};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// The longest x86-64 instruction.
const MAX_INSTRUCTION: usize = 15;
/// Bytes a DIR64 base relocation changes.
const RELOCATION_SIZE: u64 = 8;
/// The opcode of an indirect `jmp` (`FF /4`); no prefix byte is `FF`.
const INDIRECT_JMP: u8 = 0xff;
/// A REX prefix with W set, and the bits that say so.
const REX_W: u8 = 0x48;
const REX_W_MASK: u8 = 0xf8;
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
    let mut p = Planner::new(exe, scan)?;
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

struct Planner<'e, 'a> {
    exe: &'e Executable<'a>,
    /// Base relocation RVAs, sorted.
    relocations: Vec<u32>,
    /// RVAs of the indirect jumps the walk could not resolve and that are
    /// not tail calls ([`is_tail_call`]), sorted: each may land anywhere,
    /// unseen.
    unresolved_jumps: Vec<u32>,
    /// The chained parts of each primary function, by its RVA.
    parts: BTreeMap<u32, Vec<Range<u32>>>,
    /// Memory use of the instructions an island would move.
    info: InstructionInfoFactory,
    patches: Vec<Patch>,
    refusals: Vec<Refusal>,
}

impl<'e, 'a> Planner<'e, 'a> {
    fn new(exe: &'e Executable<'a>, scan: &Scan) -> Result<Self, LoadError> {
        let mut relocations = exe.relocations.clone();
        relocations.sort_unstable();
        let mut unresolved_jumps = Vec::new();
        for b in scan
            .sites
            .branches
            .iter()
            .filter(|b| b.kind == BranchKind::Jmp)
        {
            let bytes = exe.file_slice_at_rva(b.rva, usize::from(b.len), WHAT)?;
            if !is_tail_call(bytes) {
                unresolved_jumps.push(b.rva);
            }
        }
        unresolved_jumps.sort_unstable();
        let mut parts: BTreeMap<u32, Vec<Range<u32>>> = BTreeMap::new();
        for f in &exe.functions {
            let (primary, _) = primary(exe, f)?;
            if primary.begin != f.begin {
                parts.entry(primary.begin).or_default().push(f.begin..f.end);
            }
        }
        Ok(Planner {
            exe,
            relocations,
            unresolved_jumps,
            parts,
            info: InstructionInfoFactory::new(),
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
            // A sweep-only TLS read whose bytes run into another decoded
            // instruction cannot both be code with it; rewriting it could
            // change that instruction's bytes.
            TebPlan::Rewrite if site.origin != Origin::Descent && site.overlaps_decoded => {
                (SiteClass::Tls, Reason::OverlapsDecoded)
            }
            // Otherwise a sweep-only TLS read is still rewritten, as a
            // counted hatch ([`Patch::sweep_only`]): left alone it reads
            // the wrong TLS block, and the rewrite keeps its length.
            TebPlan::Rewrite => match self.layout_problem(site.rva, site.len)? {
                Some(reason) => (SiteClass::Tls, reason),
                None => return self.rewrite_tls(site),
            },
        };
        self.refuse(site.rva, site.len, site.code, class, reason);
        Ok(())
    }

    /// The `len` file bytes at `rva` and the instruction they hold, which
    /// the scan recorded as `code`. That they decode otherwise is a scan
    /// bug, reported as such.
    fn site_bytes(
        &self,
        rva: u32,
        len: u8,
        code: Code,
    ) -> Result<(Vec<u8>, Instruction), LoadError> {
        let bytes = self.bytes(rva, usize::from(len))?;
        let decoded = Decoder::new(BITNESS, &bytes, DECODER_OPTIONS).decode();
        if decoded.len() != bytes.len() || decoded.code() != code {
            return Err(malformed(format!(
                "the site at {rva:#x} decodes differently from the scan"
            )));
        }
        Ok((bytes, decoded))
    }

    /// Plans the TLS rewrite of the `gs:[0x58]` instruction `site`.
    fn rewrite_tls(&mut self, site: &TebSite) -> Result<(), LoadError> {
        let rva = site.rva;
        let (bytes, _) = self.site_bytes(rva, site.len, site.code)?;
        let (disp_offset, disp_size) = tls_displacement(&bytes).ok_or_else(|| {
            malformed(format!(
                "the TLS site at {rva:#x} has no gs:[{TLS_POINTER:#x}] displacement to rewrite"
            ))
        })?;
        self.patches.push(Patch {
            rva,
            expect: bytes.clone(),
            replace: bytes,
            kind: PatchKind::TlsSlot {
                disp_offset,
                disp_size,
            },
            sweep_only: site.origin != Origin::Descent,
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
        let (expect, instr) = self.site_bytes(rva, len, code)?;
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
        if let Some(reason) = self.problem(rva, len, origin)? {
            return refuse(self, reason);
        }
        let patch = match replacement {
            Replacement::InPlace(replace) => Patch {
                rva,
                expect,
                replace,
                kind: PatchKind::InPlace,
                sweep_only: false,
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
                        sweep_only: false,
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
                        sweep_only: false,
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
    /// cannot be had that way within `target_free`, the longer span would
    /// touch a prolog, an epilog or a relocation, or the code around it
    /// may be entered where the walk cannot see ([`Self::sees_every_entry`]).
    fn island(
        &mut self,
        rva: u32,
        len: u8,
        origin: Origin,
        target_free: u8,
    ) -> Result<Option<Vec<u8>>, LoadError> {
        let mut total = usize::from(len);
        if total < JMP_REL32_SIZE && !self.sees_every_entry(rva)? {
            return Ok(None);
        }
        while total < JMP_REL32_SIZE {
            let at = rva + total as u32;
            let next = self.decode(at)?;
            if !self.movable(&next) {
                return Ok(None);
            }
            total += next.len();
        }
        if total > usize::from(target_free) {
            return Ok(None);
        }
        let span = total as u8;
        if self.problem(rva, span, origin)?.is_some() {
            return Ok(None);
        }
        Ok(Some(self.bytes(rva, total)?))
    }

    /// Whether `instr` runs the same copied into the island and cannot
    /// fault there, where no unwind data covers it: it only falls through,
    /// and is a `nop` or works on general registers and immediates alone,
    /// touching no memory (so names nothing relative to rip and no segment
    /// the TLS rewrite owns). An instruction with no operand works on
    /// implicit state (`cpuid`, `xgetbv`, `rdpmc`), some of which faults,
    /// and `div`, `idiv`, the privileged instructions and the segment base
    /// writes fault or belong to the host, so none moves. An instruction
    /// the host lacks is a site of its own, never moved: those with a
    /// replacement have no general register operand.
    fn movable(&mut self, instr: &Instruction) -> bool {
        if instr.flow_control() != FlowControl::Next {
            return false;
        }
        if instr.mnemonic() == Mnemonic::Nop {
            return true;
        }
        let operands = (0..instr.op_count()).all(|n| match instr.op_kind(n) {
            OpKind::Register => instr.op_register(n).is_gpr(),
            kind => is_immediate(kind),
        });
        operands
            && instr.op_count() > 0
            && !instr.is_privileged()
            && !matches!(
                instr.mnemonic(),
                Mnemonic::Div | Mnemonic::Idiv | Mnemonic::Wrfsbase | Mnemonic::Wrgsbase
            )
            && self.info.info(instr).used_memory().is_empty()
    }

    /// Whether every way into the code holding `rva` is one the walk saw,
    /// so the targets it marked are all there are and an island may move
    /// the instructions after a site. Not so when an indirect jump it
    /// could not resolve lies in that code (its targets are unknown), or
    /// when the function has an exception or termination handler: the
    /// `__except` and `catch` continuations in its handler data are
    /// entered by the unwinder, which the walk does not follow.
    ///
    /// The code is the function with its chained parts, or, for code with
    /// no exception table entry (a leaf), the gap between the entries
    /// around it.
    fn sees_every_entry(&self, rva: u32) -> Result<bool, LoadError> {
        let Some(f) = self.function_at(rva) else {
            let functions = &self.exe.functions;
            let after = functions.partition_point(|f| f.begin <= rva);
            let begin = after.checked_sub(1).map_or(0, |i| functions[i].end);
            let end = functions.get(after).map_or(u32::MAX, |f| f.begin);
            return Ok(!self.jumps_in(begin..end));
        };
        let (primary, info) = primary(self.exe, f)?;
        if matches!(info.tail, Tail::Handler { .. }) {
            return Ok(false);
        }
        let parts = self
            .parts
            .get(&primary.begin)
            .map_or(&[][..], Vec::as_slice);
        Ok(!std::iter::once(primary.begin..primary.end)
            .chain(parts.iter().cloned())
            .any(|range| self.jumps_in(range)))
    }

    /// Whether an unresolved indirect jump lies in `range`.
    fn jumps_in(&self, range: Range<u32>) -> bool {
        let first = self.unresolved_jumps.partition_point(|&j| j < range.start);
        self.unresolved_jumps
            .get(first)
            .is_some_and(|&j| j < range.end)
    }

    /// Why a patch of `span` bytes at `rva`, over a site reached by
    /// `origin`, would be wrong, if it would: [`Reason::SweepOnly`] unless
    /// descent reached it, else [`Self::layout_problem`].
    ///
    /// Only descent shows bytes are code. A DVRT fix-up does not confirm a
    /// sweep site: fix-ups mark only calls and jumps, so one inside a TEB
    /// or ISA site would show the sweep out of step, not in it.
    fn problem(&self, rva: u32, span: u8, origin: Origin) -> Result<Option<Reason>, LoadError> {
        if origin != Origin::Descent {
            return Ok(Some(Reason::SweepOnly));
        }
        self.layout_problem(rva, span)
    }

    /// Why a patch of `span` bytes at `rva` would be wrong wherever the
    /// site came from, if it would: it holds a base relocation, or touches
    /// a prolog or a version 2 epilog.
    fn layout_problem(&self, rva: u32, span: u8) -> Result<Option<Reason>, LoadError> {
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

/// Whether the indirect `jmp` in `bytes` is a tail call out of its
/// function: the x64 unwind convention marks one with REX.W, which the
/// unwinder reads as an epilog's end, and keeps it off jumps inside a
/// function (switch tables), so the target is another function's entry.
fn is_tail_call(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .position(|&b| b == INDIRECT_JMP)
        .and_then(|opcode| opcode.checked_sub(1))
        .is_some_and(|rex| bytes[rex] & REX_W_MASK == REX_W)
}

/// Whether an operand of `kind` is an immediate.
fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// The primary function `f` is a part of (`f` itself when its unwind info
/// is not chained), with the primary's unwind info.
fn primary(
    exe: &Executable,
    f: &RuntimeFunction,
) -> Result<(RuntimeFunction, UnwindInfo), LoadError> {
    let mut part = *f;
    for _ in 0..=MAX_CHAIN_DEPTH {
        let info = unwind::parse(exe, part.unwind_info)?;
        match info.tail {
            Tail::Chained(parent) => part = parent,
            _ => return Ok((part, info)),
        }
    }
    Err(malformed(format!(
        "function {:#x} chains more than {MAX_CHAIN_DEPTH} unwind infos",
        f.begin
    )))
}

fn malformed(detail: String) -> LoadError {
    LoadError::Malformed { what: WHAT, detail }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Caps;
    use anaconda_loader::testpe::TestPe;

    /// `mov rax, [0x58]`: the TLS pointer's offset, but not through gs.
    const MOV_RAX_ABS_58: [u8; 8] = [0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
    /// `mov rax, gs:[0x30]`: gs, but not the TLS pointer.
    const MOV_RAX_GS_30: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00];
    /// `mov rcx, gs:[rax+0x58]`: gs and 0x58, but not an absolute address.
    const MOV_RCX_GS_RAX_58: [u8; 8] = [0x65, 0x48, 0x8b, 0x88, 0x58, 0x00, 0x00, 0x00];
    /// `ret`
    const RET: u8 = 0xc3;

    /// Runs `check` on a planner for a test file whose .text holds `code`.
    fn with_planner(code: &[u8], check: impl FnOnce(&mut Planner) -> LoadError) -> String {
        let file = TestPe::new().with_code(&[code, &[RET]].concat()).build();
        let exe = Executable::parse(&file).unwrap();
        let scanned = crate::scan(&exe, &Caps::default()).unwrap();
        let mut p = Planner::new(&exe, &scanned).unwrap();
        check(&mut p).to_string()
    }

    /// A TLS rewrite site record for `code` at .text, as the scan would
    /// make it for `gs:[0x58]`.
    fn tls_site(code: &[u8]) -> TebSite {
        TebSite {
            rva: TestPe::TEXT_RVA,
            offset: TLS_POINTER,
            code: Code::Mov_r64_rm64,
            len: code.len() as u8,
            segment: Segment::Gs,
            form: TebForm::Absolute,
            access: Access::Read,
            origin: Origin::Descent,
            overlaps_decoded: false,
        }
    }

    #[test]
    fn a_tls_site_record_the_bytes_do_not_bear_out_is_an_error() {
        for code in [
            &MOV_RAX_ABS_58[..],
            &MOV_RAX_GS_30[..],
            &MOV_RCX_GS_RAX_58[..],
        ] {
            let e = with_planner(code, |p| p.rewrite_tls(&tls_site(code)).unwrap_err());
            assert!(e.contains("no gs:[0x58] displacement"), "{code:02x?}: {e}");
        }
        // A record whose length or instruction differs from the bytes.
        let code = &MOV_RAX_GS_30[..];
        let short = TebSite {
            len: 8,
            ..tls_site(code)
        };
        let e = with_planner(code, |p| p.rewrite_tls(&short).unwrap_err());
        assert!(e.contains("decodes differently from the scan"), "{e}");
    }

    #[test]
    fn an_isa_site_record_the_bytes_do_not_bear_out_is_an_error() {
        /// `clzero`
        const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];
        let site = |code| IsaSite {
            rva: TestPe::TEXT_RVA,
            code,
            len: CLZERO.len() as u8,
            origin: Origin::Descent,
            target_free: 0,
        };
        let e = with_planner(&CLZERO, |p| p.isa_site(&site(Code::Mwaitx)).unwrap_err());
        assert!(e.contains("decodes differently from the scan"), "{e}");
        // Shorter than the instruction, and longer (taking the ret).
        for len in [2, 4] {
            let e = with_planner(&CLZERO, |p| {
                p.isa_site(&IsaSite {
                    len,
                    ..site(Code::Clzeroq)
                })
                .unwrap_err()
            });
            assert!(
                e.contains("decodes differently from the scan"),
                "{len}: {e}"
            );
        }
    }
}
