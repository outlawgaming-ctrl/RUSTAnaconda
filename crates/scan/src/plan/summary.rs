//! The text `anaconda-scan plan` prints: patch counts by kind and
//! instruction, the island's size, the TLS rule, and every refusal. It
//! describes the player's own executable; keep it in the local work
//! folder, never in git.

use super::{PatchKind, PatchPlan, Reason, TlsSlot, BITNESS, DECODER_OPTIONS};
use iced_x86::Decoder;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// The x86-64 base page: the island is whole pages of the arena.
const PAGE_SIZE: usize = 0x1000;

/// The plan's text. With `slot`, the TLS sites' new displacement is shown.
pub fn render(plan: &PatchPlan, slot: Option<TlsSlot>) -> String {
    let mut out = String::new();
    let c = plan.counts();
    let rule = &plan.tls_slot_rule;
    // Writing to a String cannot fail.
    let _ = writeln!(out, "patch plan for {}", plan.exe_sha256);
    let _ = writeln!(
        out,
        "patches: {} (TLS slot rewrites {}, in place {}, island jumps {}, traps {})",
        plan.patches.len(),
        c.tls,
        c.in_place,
        c.island,
        c.trap
    );
    for ((kind, mnemonic), n) in by_instruction(plan) {
        let _ = writeln!(out, "  {kind:<8} {mnemonic:<10} {n}");
    }
    let _ = write!(
        out,
        "TLS rule: gs:[0x58] becomes gs:[{:#x} + {} * i], i below {}",
        rule.first_slot, rule.slot_size, rule.slots
    );
    match slot {
        Some(s) => {
            let _ = writeln!(out, "; slot {} is gs:[{:#x}]", s.index(), rule.offset(s));
        }
        None => {
            let _ = writeln!(out, "; the slot is chosen at start");
        }
    }
    let _ = writeln!(
        out,
        "island: {:#x} bytes ({} page(s)), {} bytes of moved instructions",
        c.island_bytes,
        c.island_bytes.div_ceil(PAGE_SIZE),
        c.relocated_bytes
    );
    let _ = writeln!(
        out,
        "traps needing the patch-site handler (PR 5 of the step 1 design): {}",
        c.trap
    );
    let _ = writeln!(
        out,
        "features left native (a host must have them): {}",
        if plan.native_features.is_empty() {
            "none".to_string()
        } else {
            plan.native_features.join(" ")
        }
    );
    write_refusals(&mut out, plan);
    out
}

/// Patches by kind and instruction mnemonic.
fn by_instruction(plan: &PatchPlan) -> BTreeMap<(&'static str, String), usize> {
    let mut out = BTreeMap::new();
    for p in &plan.patches {
        let kind = match p.kind {
            PatchKind::TlsSlot { .. } => "tls",
            PatchKind::InPlace => "in-place",
            PatchKind::Island { .. } => "island",
            PatchKind::Trap => "trap",
        };
        let instr = Decoder::new(BITNESS, &p.expect, DECODER_OPTIONS).decode();
        *out.entry((kind, crate::census::mnemonic(instr.code())))
            .or_default() += 1;
    }
    out
}

fn write_refusals(out: &mut String, plan: &PatchPlan) {
    let _ = writeln!(out, "refusals: {}", plan.refusals.len());
    if plan.refusals.is_empty() {
        return;
    }
    let mut by_reason: BTreeMap<String, usize> = BTreeMap::new();
    for r in &plan.refusals {
        *by_reason.entry(reason_kind(&r.reason).into()).or_default() += 1;
    }
    for (reason, n) in by_reason {
        let _ = writeln!(out, "  {reason:<24} {n}");
    }
    for r in &plan.refusals {
        let _ = writeln!(
            out,
            "  rva {:#010x} {:<8} {} bytes {:?}: {}",
            r.rva, r.mnemonic, r.len, r.class, r.reason
        );
    }
    let _ = writeln!(
        out,
        "PLAN REFUSED: every site above must be patched for the run to be right"
    );
}

/// A reason without its function RVA, to count by.
fn reason_kind(reason: &Reason) -> &'static str {
    match reason {
        Reason::SweepOnly => "sweep only",
        Reason::InProlog { .. } => "in a prolog",
        Reason::InEpilog { .. } => "in an epilog",
        Reason::Relocated => "holds a relocation",
        Reason::UndefinedFields { .. } => "undefined fields",
        Reason::NoExactReplacement => "no exact replacement",
        Reason::TlsNotRewritable => "TLS not rewritable",
        Reason::UnknownTebAccess => "unknown TEB access",
    }
}
