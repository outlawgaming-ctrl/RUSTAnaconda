//! A wave launched with only some of its lanes (docs/shader-draw-form.md).
//!
//! A draw gives each vertex or pixel a host invocation of its own, which
//! runs the program as a wave of that one lane. Such a wave is run exactly
//! like any other, with three things refused. What the lanes that were not
//! launched hold is not established, so they may not become active
//! ([`LANE_NOT_LAUNCHED`]) and no instruction may reach across to them
//! ([`CROSSES_UNLAUNCHED`]). And a draw needs a lane to hand on the same
//! whatever lanes share its wave, so an instruction that reads a lane mask
//! as a number is refused where it reads EXEC or VCC itself
//! ([`MASK_AS_NUMBER`]). That last rule is not complete: a mask copied to
//! an SGPR and counted there, or SCC after a mask operation, is not seen,
//! which is what [`packing_difference`] is run for.

use crate::access::{LaneSource, Register, Source};
use crate::scalar::{destination, EXEC_OPS, MULTIPLY_CONSTANT};
use crate::vector::{lanewise, split, Lanewise, MASK_SOURCE};
use crate::{base_name, Error, Refusal, Wave64, LANES, VGPRS};
use anaconda_rdna::{Encoding, Instruction, Modifiers};

/// What the interpreter gives a lane instruction run while a lane is
/// active that the wave was not launched with.
pub const LANE_NOT_LAUNCHED: Refusal =
    Refusal::Unestablished("a lane active that the wave was not launched with");

/// What it gives an instruction that moves a value between lanes, or reads
/// a lane's number, in a wave launched with only some of its lanes.
pub const CROSSES_UNLAUNCHED: Refusal = Refusal::Unestablished(
    "a move between lanes, or a lane's number, in a wave not launched whole",
);

/// What it gives, in such a wave, an instruction that reads EXEC or VCC
/// as a number: the count would be of the lanes that share the wave.
pub const MASK_AS_NUMBER: Refusal =
    Refusal::Unestablished("a lane mask read as a number in a wave not launched whole");

/// The scalar operations, less their `_b32` or `_b64`, that give each bit
/// of a lane mask from the same lane's bits (`s_wqm` from its quad's, and
/// the lanes it adds are refused when they run): what a program moves and
/// combines masks with.
const MASK_TO_MASK: [&str; 11] = [
    "s_mov", "s_not", "s_and", "s_or", "s_xor", "s_andn2", "s_orn2", "s_nand", "s_nor", "s_xnor",
    "s_wqm",
];

/// The instructions that move a value between lanes whatever their
/// modifiers. `v_readfirstlane_b32` is not one: while only launched lanes
/// are active it reads a launched lane.
const CROSS_LANE: [&str; 4] = [
    "v_readlane_b32",
    "v_writelane_b32",
    "v_permlane16_b32",
    "v_permlanex16_b32",
];

/// Whether `inst` reads or writes the registers of lanes: every encoding
/// but the scalar ones. Each encoding is named, so a new one is decided
/// here before it can run.
pub fn runs_lanes(inst: &Instruction) -> bool {
    match inst.encoding {
        Encoding::Sop1
        | Encoding::Sop2
        | Encoding::Sopc
        | Encoding::Sopk
        | Encoding::Sopp
        | Encoding::Smem => false,
        Encoding::Vop1
        | Encoding::Vop2
        | Encoding::Vopc
        | Encoding::Vop3
        | Encoding::Vop3p
        | Encoding::Vintrp
        | Encoding::Ds
        | Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Mimg
        | Encoding::Exp
        | Encoding::Flat
        | Encoding::Scratch
        | Encoding::Global => true,
    }
}

/// Whether `inst` moves a value between lanes or reads a lane's number:
/// DPP, the data share encoding, the lane reads, writes and permutes, and
/// the opcodes that count the lanes below one.
pub fn crosses(inst: &Instruction) -> bool {
    let name = base_name(inst.info.name);
    inst.encoding == Encoding::Ds
        || matches!(inst.modifiers, Modifiers::Dpp16(_) | Modifiers::Dpp8(_))
        || CROSS_LANE.contains(&name)
        || matches!(lanewise(name), Some((Lanewise::Numbered(_), _)))
}

/// Whether `inst` reads EXEC or VCC, or whether one is zero, as a number:
/// as a scalar source of anything but a mask-to-mask operation, or as the
/// value a vector instruction gives every lane. A carry-in or select mask
/// is read by lane, and is not one; a third value ([`Lanewise::third`])
/// is a value like the first two. `s_mulk_i32` reads its destination.
pub fn reads_mask_as_number(inst: &Instruction) -> bool {
    use Register::{ExecHi, ExecLo, VccHi, VccLo};
    let is_mask = |source| matches!(source, Source::Register(ExecLo | ExecHi | VccLo | VccHi));
    // Whether a mask is zero is a number whatever reads it.
    let is_test = |source| matches!(source, Source::Vccz | Source::Execz);
    let (_, sources) = split(inst);
    match inst.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
            let name = base_name(inst.info.name);
            let sized = name.strip_suffix("_b32").or(name.strip_suffix("_b64"));
            let mask_to_mask = sized.is_some_and(|op| MASK_TO_MASK.contains(&op))
                || EXEC_OPS.iter().any(|(op, _, _)| *op == name);
            let multiplied = destination(inst).ok().filter(|_| name == MULTIPLY_CONSTANT);
            let read = sources.iter().chain(multiplied);
            let read = read.filter_map(|op| Source::of(inst, op).ok());
            read.into_iter()
                .any(|(source, _)| is_test(source) || !mask_to_mask && is_mask(source))
        }
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 => {
            // A third value is a value too.
            let values = match lanewise(base_name(inst.info.name)) {
                Some((op, _)) if op.third().is_some() => sources.len(),
                _ => MASK_SOURCE,
            };
            let given = sources.iter().take(values);
            given.into_iter().any(|op| {
                matches!(LaneSource::of(inst, op), Ok(LaneSource::Scalar(s)) if is_mask(s) || is_test(s))
            })
        }
        _ => false,
    }
}

/// Why `inst` is not run in any wave launched with only some lanes,
/// whatever the wave holds.
pub fn refusal_unlaunched(inst: &Instruction) -> Option<Refusal> {
    if runs_lanes(inst) && crosses(inst) {
        Some(CROSSES_UNLAUNCHED)
    } else {
        reads_mask_as_number(inst).then_some(MASK_AS_NUMBER)
    }
}

impl Wave64 {
    /// The lanes the wave was launched with, as a lane mask.
    fn launched_mask(&self) -> u64 {
        assert!(
            (1..=LANES).contains(&self.launched),
            "a wave is launched with 1 to {LANES} lanes, not {}",
            self.launched
        );
        u64::MAX >> (LANES - self.launched)
    }

    /// Lane `lane` of this wave as a wave of its own, as launched: the
    /// lane is lane 0 and the only one launched, active if it was here,
    /// with its bit of VCC. The other scalar registers and the memory are
    /// the wave's (a lane mask held in SGPRs is not moved). Exports are
    /// not carried over.
    ///
    /// Panics on a lane past 63.
    pub fn alone(&self, lane: usize) -> Wave64 {
        let mut wave = Wave64::new();
        wave.sgprs = self.sgprs;
        (wave.m0, wave.scc) = (self.m0, self.scc);
        wave.vcc = self.vcc >> lane & 1;
        wave.prim_mask = self.prim_mask;
        wave.memory = self.memory.clone();
        wave.exec = self.exec >> lane & 1;
        wave.launched = 1;
        for reg in 0..VGPRS as u16 {
            let reg = reg as u8;
            wave.set_vgpr(reg, 0, self.vgpr(reg, lane));
        }
        for (&(attr, chan), lanes) in &self.attributes {
            wave.set_attribute(attr, chan, 0, lanes[lane]);
        }
        wave
    }

    /// Why `inst` is not run in a wave launched with only some lanes:
    /// first for what it is ([`refusal_unlaunched`]), then, a lane
    /// instruction, for a lane active that was not launched. Nothing is
    /// refused in a wave launched whole.
    pub(crate) fn launch_refusal(&self, inst: &Instruction) -> Option<Refusal> {
        if self.launched == LANES {
            return None;
        }
        refusal_unlaunched(inst)
            .or((runs_lanes(inst) && self.outside_launched()).then_some(LANE_NOT_LAUNCHED))
    }

    /// Whether a lane is active that the wave was not launched with.
    pub(crate) fn outside_launched(&self) -> bool {
        self.exec & !self.launched_mask() != 0
    }
}

/// The first active lane of `wave` whose exports differ between the wave
/// run whole and the lane run [`alone`](Wave64::alone), each for at most
/// `step_limit` instructions; `None` when every lane hands on the same
/// either way, which is what a draw relies on. A lane that stops alone
/// differs. The exports are compared as recorded, so a program whose
/// lanes take another path alone to hand on the same (a killed pixel's
/// early end) differs too.
///
/// Gives the error when the whole wave stops: then there is nothing to
/// compare.
pub fn packing_difference(
    program: &[u32],
    wave: &Wave64,
    step_limit: u64,
) -> Result<Option<usize>, Error> {
    let mut whole = wave.clone();
    whole.run(program, step_limit)?;
    let differs = |lane: &usize| {
        let mut alone = wave.alone(*lane);
        if alone.run(program, step_limit).is_err() || alone.exports.len() != whole.exports.len() {
            return true;
        }
        whole.exports.iter().any(|(target, together)| {
            let Some(apart) = alone.exports.get(target) else {
                return true;
            };
            let active = |lanes: u64, lane: usize| lanes >> lane & 1;
            apart.how != together.how
                || active(apart.lanes, 0) != active(together.lanes, *lane)
                || (0..apart.values.len()).any(|i| apart.values[i][0] != together.values[i][*lane])
        })
    };
    Ok((0..LANES)
        .filter(|lane| wave.exec >> lane & 1 == 1)
        .find(differs))
}
