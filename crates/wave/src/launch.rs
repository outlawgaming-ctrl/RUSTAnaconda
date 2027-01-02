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
//!
//! A pixel's wave (`Wave64::pixel_quads`) has helper lanes: the other
//! lanes of each quad that holds a launched lane
//! (docs/shader-draw-form.md §11.2). Scalar code sees them in EXEC as the
//! console's wave does, so `s_wqm` widens EXEC to the quad; a lane
//! instruction runs on the launched lanes only. What a helper's unknown
//! values could hand to a launched lane is refused by name
//! ([`HELPER_MASK`], [`HELPER_FIRST`], [`HELPER_STORE`]).
//!
//! A wave launched with whole quads ([`Wave64::quad`], §11.7) holds its
//! helper lanes as lanes of its own, so none of that is unknown in it, and
//! a move between lanes that keeps each quad to itself
//! ([`stays_in_quad`]) runs. An image write still stops while a helper is
//! active ([`HELPER_STORE`]).

use crate::access::{Register, Source};
use crate::lanes::{dpp16_source, swizzle_source, DPP8_LANES};
use crate::scalar::{destination, exec_op, ADD_CONSTANT, COMPARE_CONSTANT, MULTIPLY_CONSTANT};
use crate::vector::{dpp16_ctrl, lanewise, split, Lanewise, MASK_SOURCE};
use crate::{base_name, Error, Refusal, Wave64, HALF_LANES, LANES, QUAD_LANES, VGPRS};
use anaconda_rdna::{Encoding, Instruction, Modifiers, Swizzle, Value};

/// What the interpreter gives a lane instruction run while a lane is
/// active that the wave was not launched with.
pub const LANE_NOT_LAUNCHED: Refusal =
    Refusal::Unestablished("a lane active that the wave was not launched with");

/// What it gives an instruction that moves a value between lanes, or reads a
/// lane's number, in a wave launched with only some of its lanes: but for a
/// move inside each quad ([`stays_in_quad`]) where whole quads are launched.
pub const CROSSES_UNLAUNCHED: Refusal = Refusal::Unestablished(
    "a move between lanes, or a lane's number, in a wave not launched whole",
);

/// What it gives, in such a wave, an instruction that reads EXEC or VCC
/// as a number: the count would be of the lanes that share the wave.
pub const MASK_AS_NUMBER: Refusal =
    Refusal::Unestablished("a lane mask read as a number in a wave not launched whole");

/// What it gives a lane instruction that writes a lane mask (a compare,
/// `v_cmpx`, a carry-out, a VOP3 scalar destination) while a helper lane
/// is active: the helper's bit would be the console's result, which the
/// wave does not have.
pub const HELPER_MASK: Refusal = Refusal::Unestablished(
    "a lane mask written by lanes while a lane the wave does not hold is active",
);

/// What it gives `v_readfirstlane_b32` whose lowest active lane is a
/// helper: it would read a lane the wave does not hold.
pub const HELPER_FIRST: Refusal = Refusal::Unestablished(
    "a first-lane read whose lowest active lane is one the wave does not hold",
);

/// What it gives a lane memory write or atomic while a helper lane is
/// active: the helper's side effect would be missing. In a wave launched
/// with whole quads it is an image write's alone, while a lane is active
/// that was not at the launch: the wave holds that lane, but the draw has no
/// pixel for it, and no host writes for one.
pub const HELPER_STORE: Refusal =
    Refusal::Unestablished("a memory write by lanes while a lane the wave does not hold is active");

/// What it gives an image sample whose T# has several levels or whose S#
/// allows anisotropy where the footprint cannot be known (the quad's lanes
/// not all held, the coordinates not straight from an interpolation) or is
/// not finite, and one whose magnification filter is not its minification
/// one: the level or the taps would come from the quad's other lanes
/// (docs/shader-draw-form.md §1 rule 2).
pub const LOD_FROM_QUAD: Refusal =
    Refusal::Unestablished("an image sample's level of detail from the quad's other lanes");

/// What a pixel's wave of its whole quad stops with where the host's
/// screen derivatives do not give it the quad's other pixels
/// (docs/shader-draw-form.md §11.7): only a lowered program meets it.
pub const QUAD_NOT_READ: Refusal =
    Refusal::Unestablished("a pixel whose quad the host's screen derivatives do not give");

/// The lowest-lane bit of each quad of a lane mask.
const QUAD_FIRSTS: u64 = u64::MAX / ((1 << QUAD_LANES) - 1);

/// The instruction that reads the lowest active lane's value.
const READ_FIRST_LANE: &str = "v_readfirstlane_b32";

/// What, in a lane memory instruction's name, marks a write or an atomic.
const MEMORY_WRITES: [&str; 2] = ["_store", "_atomic"];

/// The scalar operations, less their `_b32` or `_b64`, that give each bit
/// of a lane mask from the same lane's bits (`s_wqm` from its quad's, and
/// the lanes it adds are refused when they run; `s_cselect` from one of two
/// masks, all lanes from the same one): what a program moves and combines
/// masks with. SCC, by which `s_cselect` picks, is one value a wave: where
/// it comes from a mask only the packing check sees it
/// (docs/shader-draw-form.md §1 rule 4).
const MASK_TO_MASK: [&str; 12] = [
    "s_mov",
    "s_not",
    "s_and",
    "s_or",
    "s_xor",
    "s_andn2",
    "s_orn2",
    "s_nand",
    "s_nor",
    "s_xnor",
    "s_wqm",
    "s_cselect",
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

/// Whether `inst` moves values between lanes, and in every quad the same way
/// and from its own lanes only: a `ds_swizzle_b32`, or a source 0 moved by
/// DPP, that is a permutation of each quad. Which quad of a wave a pixel
/// lies in is then not asked, as a DPP row or bank mask would.
pub fn stays_in_quad(inst: &Instruction) -> bool {
    /// Every row, and every bank, in a DPP16 mask.
    const ALL: u8 = 0xf;
    let name = base_name(inst.info.name);
    let source: &dyn Fn(usize) -> Option<usize> = match &inst.modifiers {
        Modifiers::Ds { .. } if name == "ds_swizzle_b32" => &|lane| {
            let offset = inst.modifiers.ds_offset().unwrap_or_default();
            Some(swizzle_source(Swizzle::from_offset(offset)?, lane))
        },
        Modifiers::Dpp16(dpp) if (dpp.row_mask, dpp.bank_mask) == (ALL, ALL) => {
            &|lane| dpp16_source(dpp16_ctrl(dpp).ok()?, lane)
        }
        Modifiers::Dpp8(dpp) => {
            &|lane| Some(lane - lane % DPP8_LANES + usize::from(dpp.lanes[lane % DPP8_LANES]))
        }
        _ => return false,
    };
    // A source past the quad would be past the last lane in the last quad.
    let same_in_each = (0..HALF_LANES).all(|lane| {
        let first = lane - lane % QUAD_LANES;
        source(lane % QUAD_LANES).is_some_and(|from| source(lane) == Some(first + from))
    });
    same_in_each && !matches!(lanewise(name), Some((Lanewise::Numbered(_), _)))
}

/// Whether `inst` reads EXEC or VCC, or whether one is zero, as a number:
/// as a scalar source of anything but a mask-to-mask operation, or as the
/// value a vector instruction gives every lane. A carry-in or select mask
/// is read by lane, and is not one; a third value ([`Lanewise::third`])
/// is a value like the first two. `s_mulk_i32`, `s_addk_i32` and the
/// compares with a constant read their destination.
pub fn reads_mask_as_number(inst: &Instruction) -> bool {
    use Register::{ExecHi, ExecLo, VccHi, VccLo};
    let is_mask = |source| matches!(source, Source::Register(ExecLo | ExecHi | VccLo | VccHi));
    // Whether a mask is zero is a number whatever reads it.
    let is_test = |source| matches!(source, Source::Vccz(_) | Source::Execz);
    let (_, sources) = split(inst);
    match inst.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
            let name = base_name(inst.info.name);
            let sized = name.strip_suffix("_b32").or(name.strip_suffix("_b64"));
            let mask_to_mask =
                sized.is_some_and(|op| MASK_TO_MASK.contains(&op)) || exec_op(inst).is_some();
            let by_constant = [MULTIPLY_CONSTANT, ADD_CONSTANT].contains(&name)
                || name.starts_with(COMPARE_CONSTANT);
            let constant_onto = destination(inst).ok().filter(|_| by_constant);
            let read = sources.iter().chain(constant_onto);
            let read = read.filter_map(|op| Source::of(inst, op).ok());
            read.into_iter()
                .any(|(source, _)| is_test(source) || !mask_to_mask && is_mask(source))
        }
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
            // A third value is a value too, and so is every source of a
            // packed opcode.
            let values = match lanewise(base_name(inst.info.name)) {
                Some((op, _)) if op.third().is_some() => sources.len(),
                _ if inst.encoding == Encoding::Vop3p => sources.len(),
                _ => MASK_SOURCE,
            };
            let given = sources.iter().take(values);
            given
                .into_iter()
                .any(|op| matches!(Source::of(inst, op), Ok((s, _)) if is_mask(s) || is_test(s)))
        }
        _ => false,
    }
}

/// `mask` with every quad that holds a set bit filled: all four bits of
/// each 4-lane group with any bit set.
pub fn quad_fill(mask: u64) -> u64 {
    let any = (mask | mask >> 1 | mask >> 2 | mask >> 3) & QUAD_FIRSTS;
    any * ((1 << QUAD_LANES) - 1)
}

/// The helper lanes of a pixel's wave launched with the lanes of
/// `launched`: the other lanes of each quad that holds a launched one.
/// None for a wave launched whole.
pub fn helper_lanes(launched: u64) -> u64 {
    quad_fill(launched) & !launched
}

/// Whether `inst` writes a lane mask from its lanes: a vector instruction
/// with a destination that is not a VGPR (a compare's, a carry-out's, a
/// VOP3 scalar destination), or a `v_cmpx`, which writes EXEC. A lane
/// read writes a value, not a mask.
fn writes_lane_mask(inst: &Instruction) -> bool {
    let name = base_name(inst.info.name);
    let vector = matches!(
        inst.encoding,
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p
    );
    let (destinations, _) = split(inst);
    let scalar_destination = destinations
        .iter()
        .any(|o| !matches!(o.value, Value::Vgpr { .. }));
    vector
        && !CROSS_LANE.contains(&name)
        && name != READ_FIRST_LANE
        && (name.starts_with("v_cmpx_") || scalar_destination)
}

/// Whether lane instruction `inst` names EXEC as a scalar destination.
fn writes_exec(inst: &Instruction) -> bool {
    let (destinations, _) = split(inst);
    runs_lanes(inst)
        && destinations.iter().any(|o| {
            Register::written(inst, o)
                .is_ok_and(|(r, _)| matches!(r, Register::ExecLo | Register::ExecHi))
        })
}

/// Whether `inst` writes memory from its lanes: a store or an atomic of a
/// buffer, image, flat, global or scratch access, or a DS write. (Every DS
/// instruction is refused first in such a wave, as [`crosses`].)
fn writes_memory(inst: &Instruction) -> bool {
    let name = base_name(inst.info.name);
    match inst.encoding {
        Encoding::Ds => name.starts_with("ds_write"),
        Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Mimg
        | Encoding::Flat
        | Encoding::Global
        | Encoding::Scratch => MEMORY_WRITES.iter().any(|write| name.contains(write)),
        _ => false,
    }
}

/// The refusal `inst` gets, for what it is, while a helper lane is
/// active: [`HELPER_FIRST`] for `v_readfirstlane_b32` (given only when its
/// lowest active lane is a helper), [`HELPER_MASK`] or [`HELPER_STORE`];
/// `None` for an instruction a helper changes nothing of. A lane
/// instruction that writes EXEC is [`HELPER_MASK`]: the helpers put back
/// after it (`Wave64::execute`) would overwrite its write.
pub fn refusal_with_helpers(inst: &Instruction) -> Option<Refusal> {
    if writes_exec(inst) {
        Some(HELPER_MASK)
    } else if base_name(inst.info.name) == READ_FIRST_LANE {
        Some(HELPER_FIRST)
    } else if writes_lane_mask(inst) {
        Some(HELPER_MASK)
    } else if writes_memory(inst) {
        Some(HELPER_STORE)
    } else {
        None
    }
}

/// Why `inst` is not run in any wave launched with `launched` lanes, fewer
/// than all, whatever the wave holds.
pub fn refusal_unlaunched(inst: &Instruction, launched: usize) -> Option<Refusal> {
    let whole_quads = launched % QUAD_LANES == 0;
    if runs_lanes(inst) && crosses(inst) && !(whole_quads && stays_in_quad(inst)) {
        Some(CROSSES_UNLAUNCHED)
    } else {
        reads_mask_as_number(inst).then_some(MASK_AS_NUMBER)
    }
}

impl Wave64 {
    /// The lanes the wave was launched with, as a lane mask.
    pub(crate) fn launched_mask(&self) -> u64 {
        assert!(
            (1..=LANES).contains(&self.launched),
            "a wave is launched with 1 to {LANES} lanes, not {}",
            self.launched
        );
        u64::MAX >> (LANES - self.launched)
    }

    /// The wave's helper lanes ([`helper_lanes`]): none but in a pixel's
    /// wave.
    fn helpers(&self) -> u64 {
        if self.pixel_quads {
            helper_lanes(self.launched_mask())
        } else {
            0
        }
    }

    /// EXEC as a lane instruction sees it: the launched lanes only.
    pub(crate) fn held_exec(&self) -> u64 {
        self.exec & self.launched_mask()
    }

    /// Lane `lane` of this wave as a wave of its own ([`Wave64::part`]).
    ///
    /// Panics on a lane past 63.
    pub fn alone(&self, lane: usize) -> Wave64 {
        self.part(lane, 1)
    }

    /// Quad `quad` of this wave, lanes `4 * quad` on, as a wave of its own
    /// ([`Wave64::part`]).
    ///
    /// Panics on a quad past 15.
    pub fn quad(&self, quad: usize) -> Wave64 {
        self.part(quad * QUAD_LANES, QUAD_LANES)
    }

    /// The `count` lanes of this wave from `first` on as a wave of their
    /// own, as launched: they are its lanes 0 on and the only ones
    /// launched, each active if it was here, with its bit of VCC, its
    /// barycentric derivatives and where its VGPR values come from, in a wave
    /// of the same size. The other scalar registers, the half-float rounding,
    /// the memory and whether it may be written are the wave's (a lane mask
    /// held in SGPRs is not moved), so a compute wave's lane writes alone as
    /// it did. Exports and the lane order count are not carried over.
    ///
    /// Panics on a lane past 63.
    fn part(&self, first: usize, count: usize) -> Wave64 {
        let mut wave = Wave64::new();
        wave.wave = self.wave;
        wave.sgprs = self.sgprs;
        (wave.m0, wave.scc) = (self.m0, self.scc);
        wave.half_toward_zero = self.half_toward_zero;
        wave.vgpr_count = self.vgpr_count;
        wave.launched = count;
        wave.vcc = self.vcc >> first & wave.launched_mask();
        wave.prim_mask = self.prim_mask;
        wave.memory = self.memory.clone();
        (wave.writable, wave.stores) = (self.writable, self.stores);
        wave.exec = self.exec >> first & wave.launched_mask();
        wave.pixel_quads = self.pixel_quads;
        wave.images = self.images.clone();
        wave.gather_assumed = self.gather_assumed;
        for (to, lane) in (first..first + count).enumerate() {
            for reg in 0..VGPRS as u16 {
                let reg = reg as u8;
                wave.set_vgpr(reg, to, self.vgpr(reg, lane));
            }
            for (&(attr, chan, param), lanes) in &self.attributes {
                wave.set_attribute_param(attr, chan, param, to, lanes[lane]);
            }
            // After the VGPRs, whose writes clear the marks.
            for (&reg, tags) in &self.tags {
                if let Some(tag) = tags[lane] {
                    wave.set_tag(reg, to, tag);
                }
            }
        }
        if let Some(derivatives) = &self.barycentric_derivatives {
            let mut lanes = [[0; crate::image::DERIVATIVES]; LANES];
            lanes[..count].copy_from_slice(&derivatives[first..first + count]);
            wave.barycentric_derivatives = Some(Box::new(lanes));
        }
        wave
    }

    /// Why `inst` is not run in a wave launched with only some lanes:
    /// first for what it is ([`refusal_unlaunched`]), then, a lane
    /// instruction, for a lane active that was not launched, then for
    /// what a helper lane active would change ([`refusal_with_helpers`]).
    /// Nothing is refused in a wave launched whole.
    pub(crate) fn launch_refusal(&self, inst: &Instruction) -> Option<Refusal> {
        if self.launched == self.wave.lanes() {
            return None;
        }
        refusal_unlaunched(inst, self.launched)
            .or((runs_lanes(inst) && self.outside_launched()).then_some(LANE_NOT_LAUNCHED))
            .or_else(|| self.helper_refusal(inst))
    }

    /// The refusal of `inst` for the helper lanes active, if any is.
    fn helper_refusal(&self, inst: &Instruction) -> Option<Refusal> {
        let helpers = self.exec & self.helpers();
        if helpers == 0 {
            return None;
        }
        let lowest = self.exec & self.exec.wrapping_neg();
        refusal_with_helpers(inst)
            .filter(|refusal| *refusal != HELPER_FIRST || lowest & helpers != 0)
    }

    /// Whether a lane is active that the wave was neither launched with
    /// nor has as a helper.
    pub(crate) fn outside_launched(&self) -> bool {
        self.exec & !(self.launched_mask() | self.helpers()) != 0
    }
}

/// The first active lane of `wave` whose exports differ between the wave
/// run whole and its `group` lanes run as a wave of their own, the lane
/// [`alone`](Wave64::alone) for 1 and its [`quad`](Wave64::quad) for 4, each
/// for at most `step_limit` instructions; the first active lane of all where
/// only the images or the memory the groups leave, run one after the other,
/// differ; `None`
/// when every lane hands on the same either way, which is what a draw relies
/// on. A lane whose group stops, alone or after the groups before it, differs. The exports are compared as
/// recorded, so a program whose lanes take another path alone to hand on the
/// same (a killed pixel's early end) differs too, and so may one whose lanes
/// reach one texel or dword by several instructions, for the order alone.
///
/// Gives the error when the whole wave stops: then there is nothing to
/// compare.
pub fn packing_difference(
    program: &[u32],
    wave: &Wave64,
    step_limit: u64,
    group: usize,
) -> Result<Option<usize>, Error> {
    let mut whole = wave.clone();
    whole.run(program, step_limit)?;
    let differs = |lane: &usize| {
        let at = lane % group;
        let mut alone = wave.part(lane - at, group);
        if alone.run(program, step_limit).is_err() || alone.exports.len() != whole.exports.len() {
            return true;
        }
        whole.exports.iter().any(|(target, together)| {
            let Some(apart) = alone.exports.get(target) else {
                return true;
            };
            let active = |lanes: u64, lane: usize| lanes >> lane & 1;
            apart.how != together.how
                || active(apart.lanes, at) != active(together.lanes, *lane)
                || (0..apart.values.len()).any(|i| apart.values[i][at] != together.values[i][*lane])
        })
    };
    let mut lanes = (0..LANES).filter(|lane| wave.exec >> lane & 1 == 1);
    if let Some(lane) = lanes.clone().find(differs) {
        return Ok(Some(lane));
    }
    let mut left = (wave.images.clone(), wave.memory.clone());
    for first in (0..LANES).step_by(group) {
        let mut part = wave.part(first, group);
        if part.exec != 0 {
            (part.images, part.memory) = left;
            let active = first + part.exec.trailing_zeros() as usize;
            // One that ran above may stop on what the ones before it wrote.
            if part.run(program, step_limit).is_err() {
                return Ok(Some(active));
            }
            left = (part.images, part.memory);
        }
    }
    Ok(lanes
        .next()
        .filter(|_| left != (whole.images, whole.memory)))
}
