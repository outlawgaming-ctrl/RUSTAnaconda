//! Which pixel programs are run as their whole quad
//! (docs/shader-draw-form.md §11.7): [`needs_quad`], and behind it the lane
//! masks a program is known to keep free of helper lanes.

use crate::emit::{Emitter, Reached};
use crate::provenance::destinations;
use crate::sample::writes_exec;
use anaconda_rdna::table::Field;
use anaconda_rdna::{Instruction, Value, Wave};
use anaconda_wave::access::{Register, Source};
use anaconda_wave::image::{ImageAccess, ImageOp};
use anaconda_wave::launch::{refusal_with_helpers, stays_in_quad};
use anaconda_wave::scalar::{exec_op, mask_operation, ExecOp, Saved};
use anaconda_wave::{base_name, Wave64};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

/// What [`Lowered::needs_quad`](crate::Lowered::needs_quad) says of
/// `emitter`'s `cases`.
pub(crate) fn needs_quad(emitter: &Emitter, cases: &BTreeMap<usize, Reached>) -> bool {
    if !emitter.pixel_quads || emitter.layout.lanes() != 1 {
        return false;
    }
    let masks = launched_masks(cases);
    let untraced = |at: &usize, inst: &Instruction| {
        let traced = emitter.images.as_ref().and_then(|i| i.accesses.get(at));
        matches!(traced, Some(Ok(traced)) if traced.coordinates.is_none())
            && ImageAccess::of(inst, base_name(inst.info.name))
                .is_ok_and(|access| access.op == ImageOp::Sample)
    };
    cases.iter().any(|(at, Reached { case, .. })| {
        let Some(inst) = &case.inst else {
            return false;
        };
        // One that stops every wave stops the quad's too.
        let moves = stays_in_quad(inst) && Wave64::refusal(inst).is_none();
        let helped = masks
            .get(at)
            .is_some_and(|masks| !masks.contains(&Register::ExecLo));
        let for_helpers = helped && !case.always && refusal_with_helpers(inst).is_some();
        moves || for_helpers || untraced(at, inst)
    })
}

/// The scalar operations followed from lane masks to a lane mask, as
/// [`mask_operation`] names them.
const MASK_OPS: [(&str, ExecOp); 5] = [
    ("s_mov", |a, _| a),
    ("s_and", |a, b| a & b),
    ("s_andn2", |a, b| a & !b),
    ("s_or", |a, b| a | b),
    ("s_xor", |a, b| a ^ b),
];

/// At each of `cases`, the lane masks, each by its low register, that hold no
/// lane but the launched one whatever path was taken there: EXEC, or a copy
/// kept in an SGPR pair, or in one SGPR of a wave of 32 lanes. While EXEC is
/// one of them no helper lane is active.
fn launched_masks(cases: &BTreeMap<usize, Reached>) -> BTreeMap<usize, Vec<Register>> {
    let mut found = BTreeMap::from([(0, vec![Register::ExecLo])]);
    let mut work = BTreeSet::from([0]);
    while let Some(at) = work.pop_first() {
        let Some(reached) = cases.get(&at) else {
            continue;
        };
        let Some(inst) = &reached.case.inst else {
            continue;
        };
        let after = masks_after(&found[&at], inst);
        for &to in &reached.successors {
            match found.entry(to) {
                Entry::Vacant(new) => {
                    new.insert(after.clone());
                }
                Entry::Occupied(mut old) => {
                    let known = old.get().len();
                    old.get_mut().retain(|mask| after.contains(mask));
                    if old.get().len() == known {
                        continue;
                    }
                }
            }
            work.insert(to);
        }
    }
    found
}

/// The masks [`launched_masks`] knows after `inst`, given those before it.
fn masks_after(before: &[Register], inst: &Instruction) -> Vec<Register> {
    let whole = inst.wave == Wave::Wave64;
    let exec = before.contains(&Register::ExecLo);
    let source = |field| {
        let read = inst.operand(field).map(|op| Source::of(inst, op));
        matches!(read, Some(Ok((Source::Register(mask), _))) if before.contains(&mask))
    };
    let [first, second] = [Field::Ssrc0, Field::Ssrc1].map(source);
    // A lane outside a launched mask is 0 in it, and may be either elsewhere.
    let gives = |op: ExecOp, a: bool, b: bool| {
        let bits = |launched| if launched { 0..=0 } else { 0..=1 };
        bits(a).all(|a| bits(b).all(|b| op(a, b) & 1 == 0))
    };
    let (to_exec, to_destination) = match exec_op(inst) {
        Some((_, op, saved)) => {
            let after = gives(*op, first, exec);
            match saved {
                Saved::Before => (after, exec),
                Saved::After => (after, after),
            }
        }
        // A compare gives the lanes EXEC leaves out 0.
        None if base_name(inst.info.name).starts_with("v_cmpx") => (exec, false),
        None => {
            let name = mask_operation(inst);
            let op = MASK_OPS.iter().find(|(op, _)| Some(*op) == name);
            let given = op.is_some_and(|(_, op)| gives(*op, first, second));
            (if writes_exec(inst) { given } else { exec }, given)
        }
    };
    let mut after = before.to_vec();
    after.retain(|mask| *mask != Register::ExecLo);
    // A write to SGPRs not known here, misaligned or relative to M0, stops
    // every wave.
    for op in destinations(inst) {
        let Value::Sgpr { first, count, .. } = op.value else {
            continue;
        };
        let first = usize::from(first);
        let written = first..first + usize::from(count);
        after.retain(|mask| {
            !matches!(mask, Register::Sgpr(low)
                if written.contains(low) || whole && written.contains(&(low + 1)))
        });
        if to_destination {
            after.push(Register::Sgpr(first));
        }
    }
    if to_exec {
        after.push(Register::ExecLo);
    }
    after
}

#[cfg(test)]
mod tests;
