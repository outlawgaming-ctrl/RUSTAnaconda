//! The census: the scan's site records grouped and counted, and the text
//! `anaconda-scan census` prints. The text describes the player's own
//! executable; it belongs in the local work folder, never in git.

use crate::dvrt::{DvrtCheck, FixupMatch};
use crate::iat::ImportSlots;
use crate::isa::{extensions, HostIsa};
use crate::site::{
    Access, BranchKind, ByOrigin, IatKind, Origin, Segment, SpecialKind, TebForm, FAST_FAIL_VECTOR,
};
use crate::teb::{field_name, offset::SELF};
use crate::Scan;
use anaconda_loader::loadcfg::dvrt_symbol_name;
use anaconda_loader::Executable;
use iced_x86::{Code, CpuidFeature};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Functions listed per DLL in the import call table, most called first.
const TOP_FUNCTIONS: usize = 5;
/// Mnemonics listed per ISA feature, most found first.
const TOP_MNEMONICS: usize = 8;
const PERCENT: f64 = 100.0;

/// A count per origin, added to.
fn bump(map: &mut ByOrigin<u64>, origin: Origin) {
    *map.get_mut(origin) += 1;
}

/// `code`'s mnemonic in lower case, as assemblers write it.
pub fn mnemonic(code: Code) -> String {
    format!("{:?}", code.mnemonic()).to_ascii_lowercase()
}

/// TEB accesses by segment, form and offset (the offset is 0 for forms
/// without one).
pub fn teb_by_offset(scan: &Scan) -> BTreeMap<(Segment, TebForm, u32), ByOrigin<u64>> {
    let mut out = BTreeMap::new();
    for s in &scan.sites.teb {
        let offset = match s.form {
            TebForm::Absolute | TebForm::ViaSelf | TebForm::ViaSelfIndexed => s.offset,
            _ => 0,
        };
        bump(
            out.entry((s.segment, s.form, offset)).or_default(),
            s.origin,
        );
    }
    out
}

/// TEB accesses by instruction shape: mnemonic, access and form.
pub fn teb_by_shape(scan: &Scan) -> BTreeMap<(String, Access, TebForm), u64> {
    let mut out = BTreeMap::new();
    for s in &scan.sites.teb {
        *out.entry((mnemonic(s.code), s.access, s.form)).or_default() += 1;
    }
    out
}

/// Whether a TEB access is known: `gs:[disp32]` at an offset the design
/// lists. Every other form (a register, an index, `rip`, a string, an
/// address above 4 GiB, or through the TEB's own address) has an offset
/// the TLS rewrite cannot know statically, and every `fs:` access is
/// foreign to x64 code.
pub fn is_known_teb_access(segment: Segment, form: TebForm, offset: u32) -> bool {
    form == TebForm::Absolute && field_name(segment, offset).is_some()
}

/// TEB accesses that are not known ([`is_known_teb_access`]): the loud
/// findings.
pub fn unknown_teb_accesses(scan: &Scan) -> u64 {
    scan.sites
        .teb
        .iter()
        .filter(|s| !is_known_teb_access(s.segment, s.form, s.offset))
        .count() as u64
}

/// Sites needing one cpuid feature outside the baseline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeatureCount {
    /// Sites by origin.
    pub sites: ByOrigin<u64>,
    /// Sites by mnemonic.
    pub mnemonics: BTreeMap<String, u64>,
}

/// ISA sites by each feature they need beyond the baseline. An
/// instruction needing two (AVX512VL and AVX512F) counts under both.
pub fn isa_by_feature(scan: &Scan) -> BTreeMap<CpuidFeature, FeatureCount> {
    let mut out: BTreeMap<CpuidFeature, FeatureCount> = BTreeMap::new();
    for s in &scan.sites.isa {
        for f in extensions(s.code) {
            let count = out.entry(f).or_default();
            bump(&mut count.sites, s.origin);
            *count.mnemonics.entry(mnemonic(s.code)).or_default() += 1;
        }
    }
    out
}

/// Special instructions by kind; privileged ones also by mnemonic.
pub fn special_by_kind(scan: &Scan) -> BTreeMap<(SpecialKind, String), ByOrigin<u64>> {
    let mut out = BTreeMap::new();
    for s in &scan.sites.special {
        let name = match s.kind {
            SpecialKind::Privileged => mnemonic(s.code),
            _ => String::new(),
        };
        bump(out.entry((s.kind, name)).or_default(), s.origin);
    }
    out
}

/// Import sites into one DLL.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DllCount {
    /// Sites by kind.
    pub kinds: BTreeMap<IatKind, u64>,
    /// Sites by `dll!function` key.
    pub functions: BTreeMap<String, u64>,
}

impl DllCount {
    /// Sites of every kind.
    pub fn total(&self) -> u64 {
        self.kinds.values().sum()
    }
}

/// Import sites by DLL, lower case.
pub fn iat_by_dll(exe: &Executable, scan: &Scan) -> BTreeMap<String, DllCount> {
    let slots = ImportSlots::new(exe);
    let mut out: BTreeMap<String, DllCount> = BTreeMap::new();
    for s in &scan.sites.iat {
        // Every site's slot came from this table.
        let Some(slot) = slots.get(s.slot_rva) else {
            continue;
        };
        let count = out.entry(slot.dll.to_ascii_lowercase()).or_default();
        *count.kinds.entry(s.kind).or_default() += 1;
        *count.functions.entry(slot.name.clone()).or_default() += 1;
    }
    out
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        return "n/a".into();
    }
    format!("{:.2}%", part as f64 * PERCENT / whole as f64)
}

fn origins(c: &ByOrigin<u64>) -> String {
    format!("{} (descent {}, sweep {})", c.total(), c.descent, c.sweep)
}

/// The census text for `scan` of `exe`, with ISA sites checked against
/// `host`.
pub fn render(exe: &Executable, scan: &Scan, host: &HostIsa) -> String {
    let mut out = String::new();
    write_walk(&mut out, exe, scan);
    write_teb(&mut out, scan);
    write_isa(&mut out, scan, host);
    write_special(&mut out, scan);
    write_iat(&mut out, exe, scan);
    write_dvrt(&mut out, exe, scan);
    out
}

// Writing to a String cannot fail, so the writers below ignore the result.

fn write_walk(out: &mut String, exe: &Executable, scan: &Scan) {
    let code: Vec<_> = exe
        .sections
        .iter()
        .filter(|s| s.is_executable())
        .map(|s| s.name.as_str())
        .collect();
    let c = &scan.coverage;
    let s = &scan.seeds;
    let w = &scan.walk;
    let _ = writeln!(
        out,
        "executable sections: {} ({:#x} bytes)",
        code.join(" "),
        c.code_bytes
    );
    let _ = writeln!(
        out,
        "W+X sections: {}",
        if scan.wx_sections.is_empty() {
            "none".to_string()
        } else {
            scan.wx_sections.join(" ")
        }
    );
    let _ = writeln!(
        out,
        "seeds: entry 1, TLS callbacks {} ({} outside code), functions {}, relocation targets in code {} (of {} relocations; {} outside the image), lea targets in code {}",
        s.tls_callbacks,
        s.callbacks_outside_code,
        s.functions,
        s.relocation_targets,
        exe.relocations.len(),
        s.relocations_outside_image,
        origins(&s.lea_targets)
    );
    let _ = writeln!(out, "instructions: {}", origins(&w.instructions));
    let _ = writeln!(
        out,
        "coverage: executable sections {} of {:#x} bytes ({} by descent); function ranges {} of {:#x} bytes",
        percent(c.code_covered, c.code_bytes),
        c.code_bytes,
        percent(w.covered.descent, c.code_bytes),
        percent(c.function_covered, c.function_bytes),
        c.function_bytes
    );
    let _ = writeln!(
        out,
        "walk stops: mid-instruction {}, branch targets outside code {}, overlapping instructions {}, zero-fill {}",
        origins(&w.mid_instruction_stops),
        origins(&w.targets_outside_code),
        w.overlapping_instructions,
        w.zero_fill_stops
    );
    let branches = |kind| {
        scan.sites
            .branches
            .iter()
            .filter(|b| b.kind == kind)
            .count()
    };
    let _ = writeln!(
        out,
        "indirect branches (not import sites): calls {}, jumps {}; jump tables resolved {} with {} entries, refused {}, withdrawn {}; switch jumps {}; functions over the jump table analysis cap {}, with a jump it cannot follow {}",
        branches(BranchKind::Call),
        branches(BranchKind::Jmp),
        origins(&w.jump_tables),
        w.jump_table_entries,
        w.jump_tables_refused,
        w.jump_tables_withdrawn,
        branches(BranchKind::SwitchJmp),
        w.switch_flow_over_cap,
        w.switch_flow_unknown_jumps
    );
    let _ = writeln!(
        out,
        "undecoded bytes outside function ranges that are not int3 or zero padding: {}",
        c.unexplained_bytes
    );
    for rva in &c.unexplained_runs {
        let _ = writeln!(out, "  run at rva {rva:#010x}");
    }
    let f = &scan.sites.failures;
    let _ = writeln!(
        out,
        "decode failures: in function ranges {}, outside {}",
        origins(&f.in_functions),
        origins(&f.outside_functions)
    );
    for failure in &f.listed {
        let _ = writeln!(
            out,
            "  rva {:#010x} {:?}{}",
            failure.rva,
            failure.origin,
            if failure.in_function {
                " in a function"
            } else {
                ""
            }
        );
    }
}

fn write_teb(out: &mut String, scan: &Scan) {
    let _ = writeln!(
        out,
        "TEB accesses: {} sites, {} unknown (not gs:[disp32] at a listed offset: other offsets and forms, fs:, or through the TEB's own address)",
        scan.sites.teb.len(),
        unknown_teb_accesses(scan)
    );
    for ((segment, form, offset), count) in teb_by_offset(scan) {
        let seg = match segment {
            Segment::Gs => "gs",
            Segment::Fs => "fs",
        };
        let place = match form {
            TebForm::Absolute => format!("{seg}:[{offset:#x}]"),
            TebForm::ViaSelf => format!("[gs:[{SELF:#x}]+{offset:#x}]"),
            TebForm::ViaSelfIndexed => format!("[gs:[{SELF:#x}]+idx+{offset:#x}]"),
            other => format!("{seg}: {other:?}"),
        };
        let name = if is_known_teb_access(segment, form, offset) {
            field_name(segment, offset).unwrap_or_default()
        } else {
            match form {
                TebForm::ViaSelf => field_name(segment, offset).unwrap_or("UNKNOWN"),
                _ => "UNKNOWN",
            }
        };
        let _ = writeln!(out, "  {place:<22} {name:<26} {}", origins(&count));
    }
    let _ = writeln!(out, "  forms:");
    for ((mnemonic, access, form), n) in teb_by_shape(scan) {
        let _ = writeln!(out, "    {mnemonic:<10} {access:?} {form:?}: {n}");
    }
}

fn write_isa(out: &mut String, scan: &Scan, host: &HostIsa) {
    let by_feature = isa_by_feature(scan);
    let _ = writeln!(
        out,
        "ISA extensions beyond the baseline: {} sites, {} the host cannot run",
        scan.sites.isa.len(),
        scan.sites.isa.iter().filter(|s| !host.runs(s.code)).count()
    );
    for (feature, count) in by_feature {
        let mut mnemonics: Vec<_> = count.mnemonics.into_iter().collect();
        mnemonics.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let listed: Vec<_> = mnemonics
            .iter()
            .take(TOP_MNEMONICS)
            .map(|(m, n)| format!("{m} {n}"))
            .collect();
        let _ = writeln!(
            out,
            "  {:<18} {:<34} host {}: {}",
            format!("{feature:?}"),
            origins(&count.sites),
            if host.has(feature) { "has" } else { "LACKS" },
            listed.join(", ")
        );
    }
}

fn write_special(out: &mut String, scan: &Scan) {
    let _ = writeln!(
        out,
        "special instructions: {} sites",
        scan.sites.special.len()
    );
    for ((kind, name), count) in special_by_kind(scan) {
        let label = match kind {
            SpecialKind::Int(n) => format!("int {n:#x}"),
            SpecialKind::FastFail => format!("int {FAST_FAIL_VECTOR:#x} (fast fail)"),
            SpecialKind::Int3 => "int3 outside padding".into(),
            SpecialKind::Privileged => format!("privileged {name}"),
            other => format!("{other:?}").to_ascii_lowercase(),
        };
        let _ = writeln!(out, "  {label:<28} {}", origins(&count));
    }
}

fn write_iat(out: &mut String, exe: &Executable, scan: &Scan) {
    let by_dll = iat_by_dll(exe, scan);
    let _ = writeln!(
        out,
        "import sites: {} in {} DLLs (call, jmp, load, call via thunk, jmp via thunk; top functions)",
        scan.sites.iat.len(),
        by_dll.len()
    );
    let mut dlls: Vec<_> = by_dll.into_iter().collect();
    dlls.sort_by(|a, b| b.1.total().cmp(&a.1.total()).then_with(|| a.0.cmp(&b.0)));
    for (dll, count) in dlls {
        let kind = |k| count.kinds.get(&k).copied().unwrap_or(0);
        let mut functions: Vec<_> = count.functions.iter().collect();
        functions.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top: Vec<_> = functions
            .iter()
            .take(TOP_FUNCTIONS)
            .map(|(name, n)| {
                let short = name.rsplit_once('!').map_or(name.as_str(), |(_, f)| f);
                format!("{short} {n}")
            })
            .collect();
        let _ = writeln!(
            out,
            "  {dll:<44} {:>6}: {} {} {} {} {}; {}",
            count.total(),
            kind(IatKind::Call),
            kind(IatKind::Jmp),
            kind(IatKind::Load),
            kind(IatKind::CallViaThunk),
            kind(IatKind::JmpViaThunk),
            top.join(", ")
        );
    }
}

fn write_dvrt(out: &mut String, exe: &Executable, scan: &Scan) {
    match &scan.dvrt {
        DvrtCheck::NoTable => {
            let _ = writeln!(out, "DVRT: none");
        }
        DvrtCheck::Compared(m) => {
            let symbols = exe
                .load_config
                .as_ref()
                .and_then(|lc| lc.dvrt.as_ref())
                .map(|d| {
                    d.symbols
                        .iter()
                        .map(|(&s, c)| {
                            format!("{} {}", dvrt_symbol_name(s).unwrap_or("unknown"), c.records)
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .unwrap_or_default();
            let _ = writeln!(out, "DVRT records: {symbols}");
            let slots = match m.wrong_slot {
                Some(n) => format!("{n} name another slot than their site's"),
                None => "not checked (no import address table directory)".into(),
            };
            write_fixups(
                out,
                "import fix-ups (type 3)",
                "a scanned call/jmp [rip+slot]",
                &m.imports,
            );
            let _ = writeln!(out, "  IAT index of matched import fix-ups: {slots}");
            let _ = writeln!(
                out,
                "  call bit of matched import fix-ups: {} disagree with their site",
                m.wrong_kind
            );
            write_fixups(
                out,
                "indirect fix-ups (type 4)",
                "a scanned indirect call/jmp",
                &m.indirect,
            );
            write_fixups(
                out,
                "switch-table fix-ups (type 5)",
                "a resolved jump-table jmp",
                &m.switches,
            );
        }
    }
}

fn write_fixups(out: &mut String, what: &str, site: &str, m: &FixupMatch) {
    let _ = writeln!(
        out,
        "DVRT {what}: {}, {} on {site}, {} not found by the walk, {} scanned sites with no fix-up",
        m.fixups, m.matched, m.missed_count, m.unlisted_sites
    );
    for rva in &m.missed {
        let _ = writeln!(out, "  missed rva {rva:#010x}");
    }
}
