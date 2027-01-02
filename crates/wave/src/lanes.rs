//! Cross-lane operations.
//!
//! Inside a half: DPP16 and DPP8 (rows of 16 and groups of 8),
//! `v_permlane16_b32` and `v_permlanex16_b32` (a half's two rows),
//! `ds_swizzle_b32` (quads and groups of 32), and `ds_permute_b32` and
//! `ds_bpermute_b32` (refused where a lane names the other half).
//!
//! Across the halves: `v_readlane_b32`, `v_writelane_b32` and
//! `v_readfirstlane_b32`, which ignore EXEC and address every lane of the
//! wave. A wave of 32 lanes has the low half alone.

use crate::access::{vgpr, DWORD_BITS};
use crate::vector::{dpp16_ctrl, plain, split};
use crate::{lane_set, Half, Refusal, Wave64, HALF_LANES, HALVES, LANES, QUAD_LANES};
use anaconda_rdna::{Dpp16, Dpp8, DppCtrl, Instruction, Modifiers, Operand, Swizzle, Wave};

/// Lanes in a DPP row, and in each `v_permlane16_b32` group.
pub const ROW_LANES: usize = 16;
/// Lanes in a DPP bank.
pub const BANK_LANES: usize = 4;
/// Lanes in half a row (`row_half_mirror`).
const HALF_ROW_LANES: usize = 8;
/// Lanes in a DPP8 group.
pub const DPP8_LANES: usize = 8;
/// Bits per lane select of `v_permlane16_b32`.
pub const PERMLANE_SELECT_BITS: usize = 4;
/// `v_permlane16_b32` op_sel bit 0: fetch inactive lanes.
pub const PERMLANE_FI: u8 = 1 << 0;
/// `v_permlane16_b32` op_sel bit 1: read zero from an inactive lane.
pub const PERMLANE_BOUND_CTRL: u8 = 1 << 1;
/// `v_permlane16_b32` op_sel bit 3, which the guides call reserved. It is
/// taken to do nothing beside [`PERMLANE_FI`]: LLVM 9 to 16 set it with every
/// fetch of inactive lanes, by mistake, in shaders this hardware runs right
/// (<https://reviews.llvm.org/D144519>). A lowered shader that holds one
/// counts as approximate. Alone it is refused, as is bit 2.
pub const PERMLANE_WITH_FI: u8 = 1 << 3;
/// Bytes per lane in a `ds_permute_b32`/`ds_bpermute_b32` address.
pub const PERMUTE_LANE_BYTES: u32 = 4;

/// What the interpreter gives a DPP8 read of an inactive lane without
/// `fi`: DPP8 has no `bound_ctrl`, and its result is not established.
pub const DPP8_INACTIVE_SOURCE: Refusal =
    Refusal::Unestablished("a DPP8 read of an inactive lane without fi");

/// What the interpreter gives a wave64 `ds_permute_b32`/`ds_bpermute_b32`
/// whose address names a lane in the other half (see `permute_lane`).
pub const PERMUTE_ACROSS_HALVES: Refusal =
    Refusal::Unestablished("a wave64 ds_permute_b32/ds_bpermute_b32 lane in the other half");

/// What the interpreter gives one in a wave of 32 lanes whose address
/// names, modulo 64, a lane past the wave (see `permute_lane`).
pub const PERMUTE_PAST_WAVE: Refusal =
    Refusal::Unestablished("a ds_permute_b32/ds_bpermute_b32 lane past a wave of 32 lanes");

/// The refusal a permute of a wave of size `wave` gives a lane outside the
/// 32 it reaches.
pub fn permute_refusal(wave: Wave) -> Refusal {
    match wave {
        Wave::Wave32 => PERMUTE_PAST_WAVE,
        Wave::Wave64 => PERMUTE_ACROSS_HALVES,
    }
}

/// The lane of its half that `lane` reads under DPP16 control `ctrl`, or
/// `None` when that falls outside its row.
pub fn dpp16_source(ctrl: DppCtrl, lane: usize) -> Option<usize> {
    let row = lane - lane % ROW_LANES;
    let i = lane % ROW_LANES;
    let within = match ctrl {
        DppCtrl::QuadPerm(lanes) => i - i % QUAD_LANES + usize::from(lanes[i % QUAD_LANES]),
        DppCtrl::RowShl(n) => Some(i + usize::from(n)).filter(|s| *s < ROW_LANES)?,
        DppCtrl::RowShr(n) => i.checked_sub(usize::from(n))?,
        DppCtrl::RowRor(n) => (i + ROW_LANES - usize::from(n)) % ROW_LANES,
        DppCtrl::RowMirror => ROW_LANES - 1 - i,
        DppCtrl::RowHalfMirror => {
            i - i % HALF_ROW_LANES + (HALF_ROW_LANES - 1 - i % HALF_ROW_LANES)
        }
        DppCtrl::RowShare(n) => usize::from(n),
        DppCtrl::RowXmask(n) => i ^ usize::from(n),
    };
    Some(row + within)
}

/// The lane of its half that `lane` reads under `pattern`.
pub fn swizzle_source(pattern: Swizzle, lane: usize) -> usize {
    match pattern {
        Swizzle::QuadPerm(lanes) => {
            lane - lane % QUAD_LANES + usize::from(lanes[lane % QUAD_LANES])
        }
        Swizzle::BitMasks { and, or, xor } => {
            ((lane & usize::from(and)) | usize::from(or)) ^ usize::from(xor)
        }
    }
}

/// The lane of its half that `lane` reads under `v_permlane16_b32`
/// (`across`: `v_permlanex16_b32`, which reads the half's other row).
/// `selects` holds a 4-bit select per lane of a row, lane 0 lowest.
fn permlane_source(lane: usize, selects: u64, across: bool) -> usize {
    let row = lane / ROW_LANES;
    let i = lane % ROW_LANES;
    let select = (selects >> (i * PERMLANE_SELECT_BITS)) as usize % ROW_LANES;
    let source_row = if across { row ^ 1 } else { row };
    source_row * ROW_LANES + select
}

impl Wave64 {
    /// DPP16 source 0 of `lane`; `None` where the row or bank mask, or an
    /// invalid source without `bound_ctrl`, disables the lane's write.
    ///
    /// A source is invalid outside the row, or when inactive without `fi`;
    /// with `bound_ctrl` an invalid source reads 0.
    pub(crate) fn dpp16(
        &self,
        dpp: &Dpp16,
        src0: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<Option<u32>, Refusal> {
        let ctrl = dpp16_ctrl(dpp)?;
        let row = half.wave_lane(lane) / ROW_LANES;
        let bank = lane % ROW_LANES / BANK_LANES;
        if dpp.row_mask >> row & 1 == 0 || dpp.bank_mask >> bank & 1 == 0 {
            return Ok(None);
        }
        let reg = vgpr(src0)?;
        let exec = half.bits(self.exec);
        let source = dpp16_source(ctrl, lane).filter(|s| dpp.fi || lane_set(exec, *s));
        Ok(match source {
            Some(source) => Some(self.vgpr_in(half, reg, source)),
            None if dpp.bound_ctrl => Some(0),
            None => None,
        })
    }

    /// DPP8 source 0 of `lane`. Reading an inactive lane without `fi` is
    /// refused: DPP8 has no `bound_ctrl`, and its result is not
    /// established.
    pub(crate) fn dpp8(
        &self,
        dpp: &Dpp8,
        src0: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<u32, Refusal> {
        let source = lane - lane % DPP8_LANES + usize::from(dpp.lanes[lane % DPP8_LANES]);
        if !dpp.fi && !lane_set(half.bits(self.exec), source) {
            return Err(DPP8_INACTIVE_SOURCE);
        }
        Ok(self.vgpr_in(half, vgpr(src0)?, source))
    }

    /// `v_readlane_b32`: one lane's VGPR value, whatever EXEC holds. The
    /// lane select is taken modulo the wave's lanes.
    pub(crate) fn read_lane(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        plain(inst, 0)?;
        let (dst, [src, select]) = one_destination(inst)?;
        let (half, lane) = Half::of(self.read(inst, select)? as usize % inst.wave.lanes());
        self.lane_to_scalar(inst, dst, src, half, lane)
    }

    /// `v_readfirstlane_b32`: the VGPR value of the lowest active lane, or
    /// of lane 0 when no lane is active.
    pub(crate) fn read_first_lane(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        plain(inst, 0)?;
        let (dst, [src]) = one_destination(inst)?;
        let first = if self.exec == 0 {
            0
        } else {
            self.exec.trailing_zeros() as usize
        };
        let (half, lane) = Half::of(first);
        self.lane_to_scalar(inst, dst, src, half, lane)
    }

    /// Writes VGPR `src` of one lane to scalar `dst`. The ISA defines the
    /// source of a lane read only as a VGPR: any other operand the encoding
    /// can name (`null`, `src_scc` ...) is refused.
    fn lane_to_scalar(
        &mut self,
        inst: &Instruction,
        dst: &Operand,
        src: &Operand,
        half: Half,
        lane: usize,
    ) -> Result<(), Refusal> {
        let value = self.vgpr_in(half, vgpr(src)?, lane);
        self.write(inst, dst, u64::from(value))
    }

    /// `v_writelane_b32`: a scalar into one lane, whatever EXEC holds. The
    /// lane select is taken modulo the wave's lanes.
    pub(crate) fn write_lane(&mut self, inst: &Instruction) -> Result<(), Refusal> {
        plain(inst, 0)?;
        let (dst, [value, select]) = one_destination(inst)?;
        let reg = vgpr(dst)?;
        let value = self.read(inst, value)? as u32;
        let (half, lane) = Half::of(self.read(inst, select)? as usize % inst.wave.lanes());
        self.set_vgpr_in(half, reg, lane, value);
        Ok(())
    }

    /// `v_permlane16_b32` and `v_permlanex16_b32` (`across`): each active
    /// lane reads the lane its select names, in its own row or the half's
    /// other row. op_sel bit 0 (`fi`) reads inactive lanes; otherwise an
    /// inactive source reads 0 with op_sel bit 1 (`bound_ctrl`) and leaves
    /// the destination as it was without. Bit 3 is [`PERMLANE_WITH_FI`].
    pub(crate) fn permute_rows(&mut self, inst: &Instruction, across: bool) -> Result<(), Refusal> {
        let Modifiers::Vop3 { op_sel, .. } = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        let with_fi = match op_sel & PERMLANE_FI {
            0 => 0,
            _ => PERMLANE_WITH_FI,
        };
        plain(inst, PERMLANE_FI | PERMLANE_BOUND_CTRL | with_fi)?;
        let (fi, bound_ctrl) = (op_sel & PERMLANE_FI != 0, op_sel & PERMLANE_BOUND_CTRL != 0);
        let (dst, [src, low, high]) = one_destination(inst)?;
        let (dst, src) = (vgpr(dst)?, vgpr(src)?);
        let selects = self.read(inst, low)? | self.read(inst, high)? << DWORD_BITS;
        self.gather(dst, |wave, half, lane, exec| {
            let source = permlane_source(lane, selects, across);
            Ok(if fi || lane_set(exec, source) {
                Some(wave.vgpr_in(half, src, source))
            } else if bound_ctrl {
                Some(0)
            } else {
                None
            })
        })
    }

    /// A DS instruction that moves data between lanes without LDS memory.
    pub(crate) fn data_share(&mut self, inst: &Instruction, name: &str) -> Result<(), Refusal> {
        let Modifiers::Ds { gds, .. } = inst.modifiers else {
            return Err(Refusal::Opcode);
        };
        if gds {
            return Err(Refusal::Modifier("gds"));
        }
        let offset = inst.modifiers.ds_offset().unwrap_or_default();
        match name {
            "ds_swizzle_b32" => self.swizzle(inst, offset),
            "ds_bpermute_b32" => self.backward_permute(inst, offset),
            "ds_permute_b32" => self.forward_permute(inst, offset),
            // The LDS's own instructions, refused in a wave with none.
            _ => self.lds_access(inst, name),
        }
    }

    /// `ds_swizzle_b32`: each active lane reads the lane of its half the
    /// pattern names; an inactive source reads 0.
    fn swizzle(&mut self, inst: &Instruction, offset: u16) -> Result<(), Refusal> {
        let pattern = swizzle_pattern(offset)?;
        let (dst, [src]) = one_destination(inst)?;
        let (dst, src) = (vgpr(dst)?, vgpr(src)?);
        self.gather(dst, |wave, half, lane, exec| {
            let source = swizzle_source(pattern, lane);
            Ok(Some(if lane_set(exec, source) {
                wave.vgpr_in(half, src, source)
            } else {
                0
            }))
        })
    }

    /// `ds_bpermute_b32`: each active lane reads the lane its address names
    /// (`(address + offset) / 4`, modulo 64); an inactive source reads 0.
    fn backward_permute(&mut self, inst: &Instruction, offset: u16) -> Result<(), Refusal> {
        let (dst, [address, data]) = one_destination(inst)?;
        let (dst, address, data) = (vgpr(dst)?, vgpr(address)?, vgpr(data)?);
        self.gather(dst, |wave, half, lane, exec| {
            let source = permute_lane(inst, wave.vgpr_in(half, address, lane), offset, half)?;
            Ok(Some(if lane_set(exec, source) {
                wave.vgpr_in(half, data, source)
            } else {
                0
            }))
        })
    }

    /// `ds_permute_b32`: each active lane sends its data to the lane its
    /// address names (`(address + offset) / 4`, modulo 64); of two senders
    /// the higher lane wins, and an active lane nobody sends to gets 0.
    fn forward_permute(&mut self, inst: &Instruction, offset: u16) -> Result<(), Refusal> {
        let (dst, [address, data]) = one_destination(inst)?;
        let (dst, address, data) = (vgpr(dst)?, vgpr(address)?, vgpr(data)?);
        let mut received = [[0u32; HALF_LANES]; HALVES];
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                let target = permute_lane(inst, self.vgpr_in(half, address, lane), offset, half)?;
                received[half.index()][target] = self.vgpr_in(half, data, lane);
            }
        }
        self.gather(dst, |_, half, lane, _| {
            Ok(Some(received[half.index()][lane]))
        })
    }

    /// Computes each active lane's new value of VGPR `dst` from the state
    /// before the instruction, half by half, then writes them. `value`
    /// gets the wave, the half, the lane and the half's EXEC bits; `None`
    /// leaves the lane's destination as it was.
    fn gather(
        &mut self,
        dst: u8,
        value: impl Fn(&Wave64, Half, usize, u32) -> Result<Option<u32>, Refusal>,
    ) -> Result<(), Refusal> {
        let mut results = [[None; HALF_LANES]; HALVES];
        for half in Half::BOTH {
            let exec = half.bits(self.exec);
            for lane in (0..HALF_LANES).filter(|l| lane_set(exec, *l)) {
                results[half.index()][lane] = value(self, half, lane, exec)?;
            }
        }
        for half in Half::BOTH {
            for (lane, result) in results[half.index()].iter().enumerate() {
                if let Some(result) = result {
                    self.set_vgpr_in(half, dst, lane, *result);
                }
            }
        }
        Ok(())
    }
}

/// The pattern of a `ds_swizzle_b32` offset; an offset with the quad bit
/// set above the low byte is refused, its result not being established.
pub fn swizzle_pattern(offset: u16) -> Result<Swizzle, Refusal> {
    Swizzle::from_offset(offset).ok_or(Refusal::Unestablished(
        "a ds_swizzle_b32 offset with the quad bit set above the low byte",
    ))
}

/// The lane of `half` the address of `inst`, a `ds_permute_b32` or
/// `ds_bpermute_b32`, names.
///
/// The ISA takes the lane modulo 64, but on this hardware a wave64 permute
/// is known to reach only its own half (compilers emulate a full-wave one).
/// The two readings agree when the lane is in the same half; a lane in the
/// other half is refused. So is one in a wave of 32 lanes, by its own name
/// ([`permute_refusal`]): modulo 64 it is no lane of the wave, modulo 32 it
/// is one.
fn permute_lane(
    inst: &Instruction,
    address: u32,
    offset: u16,
    half: Half,
) -> Result<usize, Refusal> {
    let lane = (address.wrapping_add(u32::from(offset)) / PERMUTE_LANE_BYTES) as usize % LANES;
    match Half::of(lane) {
        (named, lane) if named == half => Ok(lane),
        _ => Err(permute_refusal(inst.wave)),
    }
}

/// The one destination and `N` sources of an instruction that is not
/// lane-wise: one that moves values between lanes or through an index, an
/// exchange, or a 64-bit shift.
pub fn one_destination<const N: usize>(
    inst: &Instruction,
) -> Result<(&Operand, [&Operand; N]), Refusal> {
    match split(inst) {
        ([dst], sources) if sources.len() == N => Ok((dst, std::array::from_fn(|i| &sources[i]))),
        _ => Err(Refusal::Operand),
    }
}
