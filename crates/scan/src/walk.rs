//! The walk: recursive descent from the seeds, then a linear sweep of every
//! function range in the exception table, then descent again from the
//! branch targets the sweep found. Descent follows direct branches, the
//! addresses `lea reg, [rip+X]` takes in code, and the jump tables
//! [`crate::switch`] resolves. Bitmaps per executable section say which
//! bytes start and which bytes are inside a decoded instruction, so no
//! byte is decoded twice as the start of an instruction, and which bytes
//! failed to decode, so each failure is counted once.

use crate::code::{CodeMap, INT3};
use crate::iat::{self, ImportSlots};
use crate::site::{
    ends_fallthrough, BranchKind, BranchSite, ByOrigin, Failure, IsaSite, Origin, Sites,
    SpecialKind, SpecialSite,
};
use crate::switch::{IndexBound, JumpTable, SwitchTracker};
use crate::teb::{SelfTracker, TebFinder};
use crate::{isa, Caps};
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::{Executable, LoadError};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpKind,
};

/// The console's CPU is AMD: decode as AMD parts do where vendors differ.
const DECODER_OPTIONS: u32 = DecoderOptions::AMD;
const BITNESS: u32 = 64;

/// Counts the walk keeps besides the sites.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Instructions decoded.
    pub instructions: ByOrigin<u64>,
    /// Bytes first covered by an instruction.
    pub covered: ByOrigin<u64>,
    /// Runs that reached a byte inside an instruction already decoded:
    /// a branch into the middle of one, or a sweep out of step.
    pub mid_instruction_stops: ByOrigin<u64>,
    /// Instructions that cover the start of another instruction.
    pub overlapping_instructions: u64,
    /// Direct branch targets outside every executable section.
    pub targets_outside_code: ByOrigin<u64>,
    /// Runs that reached memory past a section's file data (zeros in
    /// memory, never decoded).
    pub zero_fill_stops: u64,
    /// Jump tables resolved and walked.
    pub jump_tables: ByOrigin<u64>,
    /// Entries of them, each queued for descent.
    pub jump_table_entries: u64,
    /// Jump tables the idiom named but whose entries could not be read or
    /// pointed outside every executable section: none of them walked.
    pub jump_tables_refused: u64,
}

/// Why a run stopped, and the offset where it did.
enum Stop {
    /// At a byte already decoded.
    Known(usize),
    /// At bytes that do not decode.
    Failed(usize),
    /// At the end of the path, the sweep's range or the file data.
    Done(usize),
}

/// What the walk produced.
pub(crate) struct Walked {
    pub sites: Sites,
    pub stats: WalkStats,
    /// `lea` targets queued, by where the `lea` was found.
    pub lea_targets: ByOrigin<u64>,
}

/// Walks the code of `exe` from `seeds`, refusing an image with more than
/// [`Caps::site_records`] site records.
pub(crate) fn walk(
    exe: &Executable,
    code: &mut CodeMap,
    slots: &ImportSlots,
    seeds: Vec<u32>,
    caps: &Caps,
) -> Result<Walked, LoadError> {
    let mut w = Walker {
        exe,
        slots,
        functions: &exe.functions,
        caps,
        teb: TebFinder::new(),
        info: InstructionInfoFactory::new(),
        sites: Sites::default(),
        stats: WalkStats::default(),
        lea_targets: ByOrigin::default(),
        pending: seeds.into_iter().map(|rva| (rva, None)).collect(),
        records: 0,
        full: false,
    };
    w.drain(code, Origin::Descent);
    for f in &exe.functions {
        if w.full {
            break;
        }
        w.sweep(code, f);
    }
    w.drain(code, Origin::Sweep);
    if w.full {
        return Err(LoadError::Unsupported {
            what: "site records",
            detail: format!(
                "more than the scan's cap of {} sites (TEB, ISA, special, import and branch sites together)",
                caps.site_records
            ),
        });
    }
    Ok(Walked {
        sites: w.sites,
        stats: w.stats,
        lea_targets: w.lea_targets,
    })
}

struct Walker<'w, 'a> {
    exe: &'w Executable<'a>,
    slots: &'w ImportSlots<'w>,
    functions: &'w [RuntimeFunction],
    caps: &'w Caps,
    teb: TebFinder,
    /// Register use for the jump table tracker; reuses its buffers.
    info: InstructionInfoFactory,
    sites: Sites,
    stats: WalkStats,
    lea_targets: ByOrigin<u64>,
    /// Branch targets not walked yet, each with the bound a conditional
    /// branch to it puts on a switch index (see [`SwitchTracker::taken`]).
    pending: Vec<(u32, Option<IndexBound>)>,
    /// Site records kept, of every kind.
    records: usize,
    /// Whether a site past [`Caps::site_records`] was found: the walk
    /// stops and the image is refused.
    full: bool,
}

impl Walker<'_, '_> {
    /// Walks every pending target, and every target found on the way.
    fn drain(&mut self, code: &mut CodeMap, origin: Origin) {
        while let Some((rva, bound)) = self.pending.pop() {
            if self.full {
                return;
            }
            if let Some((section, off)) = code.locate(rva) {
                self.run(code, section, off, origin, None, bound);
            }
        }
    }

    /// Decodes `f`'s range from start to end, skipping bytes already
    /// decoded and stepping one byte past bytes that do not decode.
    fn sweep(&mut self, code: &mut CodeMap, f: &RuntimeFunction) {
        let Some((section, begin)) = code.locate(f.begin) else {
            return;
        };
        let end = begin + f.end.saturating_sub(f.begin) as usize;
        let mut off = begin;
        while off < end && !self.full {
            off = code.sections[section].covered.next_clear(off, end);
            if off >= end {
                break;
            }
            off = match self.run(code, section, off, Origin::Sweep, Some(end), None) {
                Stop::Failed(at) => at + 1,
                Stop::Known(at) | Stop::Done(at) => at,
            };
            if off >= code.sections[section].data.len() {
                break;
            }
        }
    }

    /// Decodes one straight-line run from `start` in `section`. Descent
    /// (`sweep_end` None) stops where control does not fall through; the
    /// sweep goes on to `sweep_end`. `bound` is what the branch here said
    /// about a switch index.
    fn run(
        &mut self,
        code: &mut CodeMap,
        section: usize,
        start: usize,
        origin: Origin,
        sweep_end: Option<usize>,
        bound: Option<IndexBound>,
    ) -> Stop {
        let (section_rva, data) = {
            let s = &code.sections[section];
            (s.rva, s.data)
        };
        let base = self.exe.image_base + u64::from(section_rva);
        let mut decoder = Decoder::with_ip(BITNESS, data, base, DECODER_OPTIONS);
        let mut instr = Instruction::default();
        let mut prev_flow = None;
        let mut track = SelfTracker::default();
        let mut switch = SwitchTracker::entered(bound);
        let mut off = start;
        code.sections[section].targets.set(start);
        if off < data.len() {
            decoder
                .set_position(off)
                .expect("offset is inside the section's data");
            decoder.set_ip(base + off as u64);
        }
        loop {
            if sweep_end.is_some_and(|end| off >= end) {
                return Stop::Done(off);
            }
            let s = &code.sections[section];
            if off >= data.len() {
                if off < s.size {
                    self.stats.zero_fill_stops += 1;
                }
                return Stop::Done(off);
            }
            if s.starts.get(off) {
                return Stop::Known(off);
            }
            if s.covered.get(off) {
                *self.stats.mid_instruction_stops.get_mut(origin) += 1;
                return Stop::Known(off);
            }
            // Inside the section, which is inside the image (under 2^30).
            let rva = section_rva + off as u32;
            decoder.decode_out(&mut instr);
            if instr.is_invalid() {
                self.fail(code, section, off, rva, origin);
                return Stop::Failed(off);
            }
            let len = instr.len();
            self.mark(code, section, off, len, origin);
            let int3_padding = instr.code() == Code::Int3
                && (prev_flow.is_some_and(ends_fallthrough)
                    || data.get(off + 1) == Some(&INT3)
                    || (off > 0 && data[off - 1] == INT3));
            let table = switch.step(self.exe, &mut self.info, &instr);
            self.inspect(
                &instr,
                rva,
                origin,
                int3_padding,
                table.is_some(),
                &mut track,
            );
            if self.full {
                return Stop::Done(off + len);
            }
            let flow = instr.flow_control();
            if matches!(
                flow,
                FlowControl::Call
                    | FlowControl::UnconditionalBranch
                    | FlowControl::ConditionalBranch
                    | FlowControl::XbeginXabortXend
            ) && instr.op0_kind() == OpKind::NearBranch64
            {
                self.push_target(code, instr.near_branch_target(), origin, switch.taken());
            }
            if instr.mnemonic() == Mnemonic::Lea
                && instr.is_ip_rel_memory_operand()
                && self.queue(code, instr.ip_rel_memory_address()) == Some(true)
            {
                *self.lea_targets.get_mut(origin) += 1;
            }
            if let Some(table) = table {
                self.walk_table(code, table, origin);
            }
            off += len;
            if sweep_end.is_none() && ends_path(&instr, flow, int3_padding) {
                return Stop::Done(off);
            }
            prev_flow = Some(flow);
        }
    }

    /// Marks `len` bytes at `off` as decoded, `off` as an instruction start.
    fn mark(&mut self, code: &mut CodeMap, section: usize, off: usize, len: usize, origin: Origin) {
        let s = &mut code.sections[section];
        s.starts.set(off);
        let mut overlaps = false;
        for i in off..off + len {
            if s.covered.set(i) {
                *self.stats.covered.get_mut(origin) += 1;
            }
            overlaps |= i > off && s.starts.get(i);
        }
        if overlaps {
            self.stats.overlapping_instructions += 1;
        }
        *self.stats.instructions.get_mut(origin) += 1;
    }

    /// Whether one more site record fits under [`Caps::site_records`];
    /// past it, marks the walk full.
    fn room(&mut self) -> bool {
        if self.records >= self.caps.site_records {
            self.full = true;
            return false;
        }
        self.records += 1;
        true
    }

    /// Records the sites `instr` is. `switch` says it dispatches a jump
    /// table the walk resolved.
    fn inspect(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        int3_padding: bool,
        switch: bool,
        track: &mut SelfTracker,
    ) {
        let len = instr.len() as u8;
        if let Some(site) = self.teb.inspect(instr, rva, origin, track) {
            if self.room() {
                self.sites.teb.push(site);
            }
        }
        let code = instr.code();
        if isa::extensions(code).next().is_some() && self.room() {
            self.sites.isa.push(IsaSite {
                rva,
                code,
                len,
                origin,
                // Known once the walk is done (crate::scan fills it in).
                target_free: 0,
            });
        }
        if let Some(kind) = SpecialKind::of(instr, int3_padding) {
            if self.room() {
                self.sites.special.push(SpecialSite {
                    rva,
                    code,
                    len,
                    kind,
                    origin,
                });
            }
        }
        let import = iat::site(self.exe, self.slots, instr, rva, origin);
        let branch = match instr.flow_control() {
            _ if import.is_some() => None,
            FlowControl::IndirectCall => Some(BranchKind::Call),
            FlowControl::IndirectBranch if switch => Some(BranchKind::SwitchJmp),
            FlowControl::IndirectBranch => Some(BranchKind::Jmp),
            _ => None,
        };
        if let Some(site) = import {
            if self.room() {
                self.sites.iat.push(site);
            }
        }
        if let Some(kind) = branch {
            if self.room() {
                self.sites.branches.push(BranchSite {
                    rva,
                    len,
                    kind,
                    origin,
                });
            }
        }
    }

    /// Queues the code at `va` for descent unless it is decoded. `None`
    /// when `va` is outside every executable section; else whether it was
    /// queued.
    fn queue(&mut self, code: &mut CodeMap, va: u64) -> Option<bool> {
        self.queue_bounded(code, va, None)
    }

    /// [`Self::queue`], with what the branch says about a switch index.
    fn queue_bounded(
        &mut self,
        code: &mut CodeMap,
        va: u64,
        bound: Option<IndexBound>,
    ) -> Option<bool> {
        let rva = self.code_rva(code, va)?;
        let (section, off) = code.locate(rva)?;
        // Marked even when decoded already: a patch must not cover it.
        code.sections[section].targets.set(off);
        if code.sections[section].starts.get(off) {
            return Some(false);
        }
        self.pending.push((rva, bound));
        Some(true)
    }

    /// The RVA of `va` if it is inside an executable section.
    fn code_rva(&self, code: &CodeMap, va: u64) -> Option<u32> {
        let rva = va
            .checked_sub(self.exe.image_base)
            .and_then(|rva| u32::try_from(rva).ok())?;
        code.locate(rva).map(|_| rva)
    }

    /// Queues a direct branch target for descent, unless it is decoded.
    fn push_target(
        &mut self,
        code: &mut CodeMap,
        va: u64,
        origin: Origin,
        bound: Option<IndexBound>,
    ) {
        if self.queue_bounded(code, va, bound).is_none() {
            *self.stats.targets_outside_code.get_mut(origin) += 1;
        }
    }

    /// Queues every entry of `table` for descent, or none of them if any
    /// cannot be read or lies outside every executable section: a table
    /// that does not check out was not one.
    fn walk_table(&mut self, code: &mut CodeMap, table: JumpTable, origin: Origin) {
        let targets = match table.targets(self.exe) {
            Ok(targets) if targets.iter().all(|&va| self.code_rva(code, va).is_some()) => targets,
            _ => {
                self.stats.jump_tables_refused += 1;
                return;
            }
        };
        *self.stats.jump_tables.get_mut(origin) += 1;
        self.stats.jump_table_entries += targets.len() as u64;
        for va in targets {
            self.queue(code, va);
        }
    }

    /// Counts bytes at `off` in `section` (`rva`) that do not decode,
    /// listing the first few.
    fn fail(&mut self, code: &mut CodeMap, section: usize, off: usize, rva: u32, origin: Origin) {
        if !code.sections[section].failed.set(off) {
            return;
        }
        let in_function = self.in_function(rva);
        let failures = &mut self.sites.failures;
        let count = if in_function {
            &mut failures.in_functions
        } else {
            &mut failures.outside_functions
        };
        *count.get_mut(origin) += 1;
        if failures.listed.len() < self.caps.failures_listed {
            failures.listed.push(Failure {
                rva,
                origin,
                in_function,
            });
        }
    }

    /// Whether `rva` is inside a function's range. The loader checked the
    /// table is sorted and its entries do not overlap.
    fn in_function(&self, rva: u32) -> bool {
        let after = self.functions.partition_point(|f| f.begin <= rva);
        after > 0 && rva < self.functions[after - 1].end
    }
}

/// Whether control does not fall through `instr` to the next instruction.
fn ends_path(instr: &Instruction, flow: FlowControl, int3_padding: bool) -> bool {
    match flow {
        FlowControl::Return
        | FlowControl::UnconditionalBranch
        | FlowControl::IndirectBranch
        | FlowControl::Exception => true,
        FlowControl::Interrupt => match instr.code() {
            Code::Int3 => int3_padding,
            Code::Int_imm8 => instr.immediate8() == crate::site::FAST_FAIL_VECTOR,
            _ => false,
        },
        _ => false,
    }
}
