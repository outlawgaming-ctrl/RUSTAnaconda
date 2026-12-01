//! The walk: recursive descent from the seeds, then a linear sweep of every
//! function range in the exception table, then descent again from the
//! branch targets the sweep found. Descent follows direct branches, the
//! addresses `lea reg, [rip+X]` takes in code, and the jump tables
//! [`crate::switch`] resolves: along each run as it is decoded, then, for
//! the jumps still unresolved, across the whole function. Bitmaps per
//! executable section say which bytes start and which bytes are inside a
//! decoded instruction, so no byte is decoded twice as the start of an
//! instruction, and which bytes failed to decode, so each failure is
//! counted once.

use crate::code::{CodeMap, INT3};
use crate::iat::{self, ImportSlots};
use crate::site::{
    ends_fallthrough, BranchKind, BranchSite, ByOrigin, Failure, IsaSite, Origin, Sites,
    SpecialKind, SpecialSite, TebSite,
};
use crate::switch::flow::{self, Analysis, Arrivals, Resolution};
use crate::switch::{IndexBound, JumpTable, SwitchTracker};
use crate::teb::{SelfTracker, TebFinder};
use crate::{isa, Caps};
use anaconda_loader::pdata::RuntimeFunction;
use anaconda_loader::{Executable, LoadError};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpKind,
};
use std::collections::{HashMap, HashSet};

/// The console's CPU is AMD: decode as AMD parts do where vendors differ.
pub(crate) const DECODER_OPTIONS: u32 = DecoderOptions::AMD;
pub(crate) const BITNESS: u32 = 64;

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
    /// pointed outside every executable section (or, for a table found
    /// across a function, outside that function): none of them walked.
    pub jump_tables_refused: u64,
    /// Tables the function-wide analysis resolved and walked, then no
    /// longer resolved the same way once the walk found more ways into
    /// their function: their `jmp`s count as unresolved again, their cases
    /// stay walked.
    pub jump_tables_withdrawn: u64,
    /// Functions the function-wide jump table analysis gave up on at
    /// [`Caps::switch_flow_visits`]: their jumps stay unresolved.
    pub switch_flow_over_cap: u64,
    /// Functions in which the function-wide jump table analysis resolved
    /// nothing because one of their own jumps goes where neither it nor
    /// the walk can tell (a table refused, an unbounded index), and may
    /// land anywhere in them.
    pub switch_flow_unknown_jumps: u64,
}

/// How control arrives at a queued target.
#[derive(Clone, Copy)]
enum Arrival {
    /// From a seed, a call or a `lea`: from anywhere.
    Outside,
    /// By a jump or jump table at this RVA.
    From(u32),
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
        pending: Vec::new(),
        entered_from_outside: HashSet::new(),
        tables: HashMap::new(),
        records: 0,
        full: false,
    };
    for rva in seeds {
        w.queue_rva(code, rva, None, Arrival::Outside);
    }
    w.drain(code, Origin::Descent);
    w.resolve_across_functions(code);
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
    /// Bytes inside a function, other than its start, that control may
    /// reach from outside the function's own branches and jump tables: a
    /// seed, a call, a `lea`, or a branch in another function. The
    /// function-wide jump table analysis knows nothing on arrival there.
    entered_from_outside: HashSet<u32>,
    /// The RVAs each resolved jump table's `jmp` (by RVA) goes to.
    tables: HashMap<u32, Vec<u32>>,
    /// Site records kept, of every kind.
    records: usize,
    /// Whether a site past [`Caps::site_records`] was found: the walk
    /// stops and the image is refused.
    full: bool,
}

impl<'w> Walker<'w, '_> {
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

    /// Resolves the jumps descent left unresolved with the function-wide
    /// analysis ([`flow`]) and walks the cases by descent, round after
    /// round, until a round changes nothing. Each round analyses afresh,
    /// with the ways in the rounds before found, and checks the tables the
    /// rounds before resolved too: a table no longer resolved the same way
    /// is withdrawn (its cases stay walked) and never resolved again, so
    /// the rounds end, and those left hold for every way in the walk knows
    /// at the end.
    fn resolve_across_functions(&mut self, code: &mut CodeMap) {
        let mut refused: HashSet<u32> = HashSet::new();
        let mut over_cap: HashSet<u32> = HashSet::new();
        let mut unknown_jumps: HashSet<u32> = HashSet::new();
        // The tables resolved here, by `jmp`, with their targets.
        let mut resolved: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut withdrawn: HashSet<u32> = HashSet::new();
        loop {
            let mut analysed: HashMap<u32, HashMap<u32, Resolution>> = HashMap::new();
            let mut changed = false;
            for i in 0..self.sites.branches.len() {
                let site = self.sites.branches[i];
                let open = site.kind == BranchKind::Jmp && !withdrawn.contains(&site.rva);
                let ours = resolved.contains_key(&site.rva);
                if site.origin != Origin::Descent || !(open || ours) {
                    continue;
                }
                let Some(f) = self.function_of(site.rva) else {
                    continue;
                };
                let tables =
                    analysed
                        .entry(f.begin)
                        .or_insert_with(|| match self.analyse(code, f) {
                            Analysis::Done(tables) => tables,
                            Analysis::UnknownJump(refused) => {
                                unknown_jumps.insert(f.begin);
                                refused
                            }
                            Analysis::OverCap => {
                                over_cap.insert(f.begin);
                                HashMap::new()
                            }
                        });
                let resolution = tables.remove(&site.rva);
                if let Some(before) = resolved.get(&site.rva) {
                    let same =
                        matches!(&resolution, Some(Resolution::Table(_, now)) if now == before);
                    if !same {
                        let entries = before.len();
                        resolved.remove(&site.rva);
                        withdrawn.insert(site.rva);
                        self.withdraw(i, entries);
                        changed = true;
                    }
                    continue;
                }
                match resolution {
                    Some(Resolution::Table(_, targets)) => {
                        self.sites.branches[i].kind = BranchKind::SwitchJmp;
                        *self.stats.jump_tables.get_mut(Origin::Descent) += 1;
                        self.walk_entries(code, site.rva, &targets);
                        resolved.insert(site.rva, targets);
                        changed = true;
                    }
                    Some(Resolution::Refused) if refused.insert(site.rva) => {
                        self.stats.jump_tables_refused += 1;
                    }
                    _ => {}
                }
            }
            if !changed || self.full {
                break;
            }
            self.drain(code, Origin::Descent);
        }
        self.stats.switch_flow_over_cap = over_cap.len() as u64;
        self.stats.switch_flow_unknown_jumps = unknown_jumps.len() as u64;
    }

    /// The function-wide analysis of `f`, with the ways in the walk knows.
    fn analyse(&self, code: &CodeMap, f: &RuntimeFunction) -> Analysis {
        let known = Arrivals {
            outside: &self.entered_from_outside,
            tables: &self.tables,
        };
        flow::analyse(self.exe, code, f, &known, self.caps.switch_flow_visits)
    }

    /// Takes back the table of `entries` entries that branch site `i`, a
    /// `jmp`, was resolved to. Its cases stay walked: the `jmp` reaches
    /// them, though maybe not only them.
    fn withdraw(&mut self, i: usize, entries: usize) {
        let site = &mut self.sites.branches[i];
        site.kind = BranchKind::Jmp;
        self.tables.remove(&site.rva);
        *self.stats.jump_tables.get_mut(Origin::Descent) -= 1;
        self.stats.jump_table_entries -= entries as u64;
        self.stats.jump_tables_withdrawn += 1;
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
            let overlaps_decoded = self.mark(code, section, off, len, origin);
            let int3_padding = instr.code() == Code::Int3
                && (prev_flow.is_some_and(ends_fallthrough)
                    || data.get(off + 1) == Some(&INT3)
                    || (off > 0 && data[off - 1] == INT3));
            // Another way in: what the run learned may not hold on it.
            if off != start && code.sections[section].targets.get(off) {
                switch = SwitchTracker::default();
            }
            let table = switch.step(self.exe, &mut self.info, &instr);
            self.teb_site(&instr, rva, origin, overlaps_decoded, &mut track);
            self.inspect(&instr, rva, origin, int3_padding, table.is_some());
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
                let arrival = if flow == FlowControl::Call {
                    Arrival::Outside
                } else {
                    Arrival::From(rva)
                };
                let target = instr.near_branch_target();
                self.push_target(code, target, origin, switch.taken(), arrival);
            }
            if instr.mnemonic() == Mnemonic::Lea
                && instr.is_ip_rel_memory_operand()
                && self.queue(code, instr.ip_rel_memory_address(), Arrival::Outside) == Some(true)
            {
                *self.lea_targets.get_mut(origin) += 1;
            }
            if let Some(table) = table {
                self.walk_table(code, table, origin, rva);
            }
            off += len;
            if sweep_end.is_none() && ends_path(&instr, flow, int3_padding) {
                return Stop::Done(off);
            }
            prev_flow = Some(flow);
        }
    }

    /// Marks `len` bytes at `off` as decoded, `off` as an instruction start.
    /// Returns whether a byte after `off` was already inside an instruction
    /// decoded before ([`TebSite::overlaps_decoded`]).
    fn mark(
        &mut self,
        code: &mut CodeMap,
        section: usize,
        off: usize,
        len: usize,
        origin: Origin,
    ) -> bool {
        let s = &mut code.sections[section];
        s.starts.set(off);
        let mut overlaps = false;
        let mut overlaps_decoded = false;
        for i in off..off + len {
            let newly = s.covered.set(i);
            if newly {
                *self.stats.covered.get_mut(origin) += 1;
            }
            overlaps |= i > off && s.starts.get(i);
            overlaps_decoded |= i > off && !newly;
        }
        if overlaps {
            self.stats.overlapping_instructions += 1;
        }
        *self.stats.instructions.get_mut(origin) += 1;
        overlaps_decoded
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

    /// Records the TEB access `instr` is, if it is one. `overlaps_decoded`
    /// is what [`Self::mark`] found for it.
    fn teb_site(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        overlaps_decoded: bool,
        track: &mut SelfTracker,
    ) {
        if let Some(site) = self.teb.inspect(instr, rva, origin, track) {
            if self.room() {
                self.sites.teb.push(TebSite {
                    overlaps_decoded,
                    ..site
                });
            }
        }
    }

    /// Records the other sites `instr` is. `switch` says it dispatches a
    /// jump table the walk resolved.
    fn inspect(
        &mut self,
        instr: &Instruction,
        rva: u32,
        origin: Origin,
        int3_padding: bool,
        switch: bool,
    ) {
        let len = instr.len() as u8;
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

    /// Queues the code at `va`, reached by `arrival`, for descent unless
    /// it is decoded. `None` when `va` is outside every executable section;
    /// else whether it was queued.
    fn queue(&mut self, code: &mut CodeMap, va: u64, arrival: Arrival) -> Option<bool> {
        self.queue_bounded(code, va, None, arrival)
    }

    /// [`Self::queue`], with what the branch says about a switch index.
    fn queue_bounded(
        &mut self,
        code: &mut CodeMap,
        va: u64,
        bound: Option<IndexBound>,
        arrival: Arrival,
    ) -> Option<bool> {
        let rva = self.code_rva(code, va)?;
        self.queue_rva(code, rva, bound, arrival)
    }

    /// [`Self::queue_bounded`] for code at `rva`.
    fn queue_rva(
        &mut self,
        code: &mut CodeMap,
        rva: u32,
        bound: Option<IndexBound>,
        arrival: Arrival,
    ) -> Option<bool> {
        let (section, off) = code.locate(rva)?;
        self.arrive(rva, arrival);
        // Marked even when decoded already: a patch must not cover it.
        // Marked before, the target has another way in, which may not
        // bound the index, so the run there must not start with this
        // bound: the pending stack walks the later of two ways in first.
        let joined = !code.sections[section].targets.set(off);
        let bound = bound.filter(|_| !joined);
        if code.sections[section].starts.get(off) {
            return Some(false);
        }
        self.pending.push((rva, bound));
        Some(true)
    }

    /// Notes control reaching `rva` by `arrival`: from outside the function
    /// holding `rva` unless by its own jumps, or at its start.
    fn arrive(&mut self, rva: u32, arrival: Arrival) {
        let Some(f) = self.function_of(rva) else {
            return;
        };
        let own = match arrival {
            Arrival::From(at) => self.function_of(at).is_some_and(|g| g.begin == f.begin),
            Arrival::Outside => false,
        };
        if rva != f.begin && !own {
            self.entered_from_outside.insert(rva);
        }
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
        arrival: Arrival,
    ) {
        if self.queue_bounded(code, va, bound, arrival).is_none() {
            *self.stats.targets_outside_code.get_mut(origin) += 1;
        }
    }

    /// Queues every entry of `table`, which the `jmp` at `jmp` dispatches,
    /// for descent, or none of them if any cannot be read or lies outside
    /// every executable section: a table that does not check out was not
    /// one.
    fn walk_table(&mut self, code: &mut CodeMap, table: JumpTable, origin: Origin, jmp: u32) {
        let targets = match table.targets(self.exe) {
            Ok(targets) if targets.iter().all(|&va| self.code_rva(code, va).is_some()) => targets,
            _ => {
                self.stats.jump_tables_refused += 1;
                return;
            }
        };
        *self.stats.jump_tables.get_mut(origin) += 1;
        self.walk_entries(code, jmp, &targets);
    }

    /// Queues the entries of a table the `jmp` at `jmp` dispatches, and
    /// keeps them for the function-wide analysis.
    fn walk_entries(&mut self, code: &mut CodeMap, jmp: u32, targets: &[u64]) {
        self.stats.jump_table_entries += targets.len() as u64;
        let mut rvas = Vec::with_capacity(targets.len());
        for &va in targets {
            self.queue(code, va, Arrival::From(jmp));
            rvas.extend(self.code_rva(code, va));
        }
        self.tables.insert(jmp, rvas);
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
        self.function_of(rva).is_some()
    }

    /// The function whose range holds `rva`.
    fn function_of(&self, rva: u32) -> Option<&'w RuntimeFunction> {
        let after = self.functions.partition_point(|f| f.begin <= rva);
        self.functions[..after].last().filter(|f| rva < f.end)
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
