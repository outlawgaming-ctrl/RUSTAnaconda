//! `anaconda-wave`: the exact wave64 reference interpreter (design.md §3,
//! wave64; §5 step 5).
//!
//! It runs one console wave of 64 lanes as two wave32 halves, the way the
//! translator lowers it. Each half holds its 32 lanes' VGPRs and runs the
//! vector ALU on its 32 bits of EXEC. The scalar registers and the lane
//! masks (EXEC, VCC, compare results, carries) belong to the wave: a mask a
//! vector instruction writes is the two halves' bits joined, and a scalar
//! instruction sees all 64. Only `v_readlane_b32`, `v_writelane_b32` and
//! `v_readfirstlane_b32` move a VGPR value between the halves; every other
//! cross-lane operation (DPP16, DPP8, `v_permlane16_b32`,
//! `v_permlanex16_b32`, `ds_swizzle_b32`, `ds_permute_b32`,
//! `ds_bpermute_b32`) stays inside its half.
//!
//! A program compiled for waves of 32 lanes runs as one
//! ([`Wave64::wave`]): its lane masks are one dword, it has the low half
//! alone, and the upper half of EXEC stays 0. Each rule that differs reads
//! the size from the decoded instruction.
//!
//! Its results are the reference the generated shaders of step 5 are
//! checked against, so it is exact or it refuses: an opcode, modifier or
//! operand it does not run, and any case whose hardware result is not
//! established, stops the run with a [`Refusal`] naming the instruction.
//! Four classes of single-float result are the exception, and are named
//! so that a shader holding one is counted as approximate: results that
//! round, which assume the console rounds to nearest even, a float made a
//! byte of a dword, whose rounding and range are assumed, and the
//! reciprocal, roots, power of two, base-two logarithm, sine and cosine,
//! which run as a stand-in for the console's (correctly rounded, but for
//! `v_rsq_f32`, the reciprocal of the rounded root, and the last four,
//! within 0.51 units in the last place; [`float::Basis`]); and those with an
//! output modifier, which assume the mode lets it apply ([`float::Output`]).
//! So is a typed buffer load or an image read of 16 bits a result, whose
//! rounding or clamp is assumed ([`memory::Typed::narrowed`], [`image`]), and
//! arithmetic of half floats or doubles, as the mode at launch is
//! ([`vector::rests_on_half_mode`]).
//!
//! It runs the instructions around the wave operations: the scalar ALU and
//! compares on 32- and 64-bit values, program control, jumps and calls
//! between code runs ([`jump`], which reads a program's own address too),
//! the host-written vertex fetch in place of
//! a vertex program's call at dword 0 ([`fetch`]), a write of the
//! float mode that keeps single floats rounding to nearest even and not
//! their denormals in results, and with it the rounding of half floats and
//! doubles to nearest even or toward zero
//! ([`scalar::set_mode`]), and the 32-bit
//! integer vector ALU (the high dword of a product and a shift and add of
//! three sources among it), the shifts of low words, of both words and of
//! 64-bit values, the exchange of two registers,
//! the pack of two single floats into half floats
//! or of two half floats, the converts of one to and from a half float, a
//! pixel shader's read and interpolation of an attribute, of single or of
//! half floats ([`input`]), exports
//! ([`export`]), and a mesh group's barrier, allocation request and
//! meaning ([`mesh`]). Of single-float arithmetic ([`float`]) it runs sums,
//! products, the fused multiply-add, also of half floats and to one
//! ([`mix`]), minimum, maximum and median, the roundings to a whole number,
//! the fraction, the conversions to and from 32-bit integers and from a
//! byte, that to a byte of a dword, the face and coordinates of a cube map
//! direction, the 16 compares, the test of a float's class, the reciprocal,
//! the roots, the power of two, the base-two logarithm, the sine and the
//! cosine, with the abs, neg, clamp and output modifiers of VOP3, for the
//! values whose result does not depend on the console's float mode (but for
//! the output modifier, [`float::Output`]): a NaN, a denormal and a few more
//! cases are refused by value. Of half floats, one or two in a dword, it runs
//! the arithmetic and the compares a shader of the title holds ([`half`]), and
//! of doubles the sum and the conversion to a single float ([`double`]).
//! The other float opcodes (`v_fmac_legacy_f32`, the other half-float and
//! double ones), the other 16- and 64-bit vector
//! operations, memory other than a scalar buffer load, the lane loads
//! `buffer_load_dword` to `x4` and the typed `buffer_load_format_*` and
//! `tbuffer_load_format_*`, and the global loads `global_load_ushort` and `global_load_dword` to `x4`
//! ([`memory`]), the stores `buffer_store_dword` to `x4` in a wave given
//! writable memory or a vertex's or a pixel's that stores
//! ([`Wave64::stores`]) and the typed stores and the 32-bit buffer atomics in
//! the first and the last ([`store`]), the
//! `image_sample`, `image_sample_b`, `image_sample_l`, `image_sample_lz`,
//! `image_sample_c_lz`, `image_gather4_lz`, `image_gather4_lz_o`,
//! `image_load` and `image_load_mip` of an image the wave is given, its `image_store` and the
//! nine `image_atomic_*` of whole numbers ([`store::Atomic`]) in a wave given
//! writable memory and, but those that return, in a pixel's, an `image_get_resinfo` of a T#, and an `image_gather4_l`
//! or `_l_o` in a wave given its assumed result ([`image`]), and SDWA but on
//! the opcodes [`sdwa`] names are refused for now. A compute group's waves share an LDS and wait for each other at
//! `s_barrier` ([`group`]); its dword and 16-bit reads and writes and its
//! dword atomics run there ([`lds`]).
//!
//! Each instruction reads all its sources before it writes anything, as one
//! wave64 instruction does, so a half never sees the other half's results
//! of the same instruction.
//!
//! The rules it runs by are public ([`access`], [`scalar`], [`vector`],
//! [`float`], [`lanes`], [`input`], [`export`], [`memory`], [`launch`],
//! [`jump`], [`mesh`], [`store`], [`compute`], [`lds`]): what an operand names, the opcode tables and the lane a
//! cross-lane operation reads. `anaconda-shader` lowers by them, so the
//! shaders and their reference cannot come to differ on a rule.

#![deny(missing_docs)]

pub mod access;
pub mod compute;
pub mod double;
mod error;
pub mod export;
pub mod fetch;
pub mod float;
pub mod group;
pub mod half;
pub mod image;
pub mod input;
pub mod jump;
pub mod lanes;
pub mod launch;
pub mod lds;
pub mod memory;
pub mod mesh;
pub mod mix;
pub mod scalar;
pub mod sdwa;
pub mod store;
pub mod vector;

#[cfg(test)]
mod tests;

pub use error::{Error, Refusal};

use anaconda_rdna::{decode_wave, Encoding, Instruction, Wave, SGPR_LAST, VGPR_COUNT};
use std::collections::BTreeMap;

/// Lanes in a wave32 half.
pub const HALF_LANES: usize = 32;
/// Wave32 halves in the wave.
const HALVES: usize = 2;
/// Lanes in a wave of 64, the most a wave has.
pub const LANES: usize = HALVES * HALF_LANES;
/// SGPRs addressed by number: s0..s105.
pub const SGPRS: usize = SGPR_LAST as usize + 1;
/// VGPRs: v0..v255.
pub const VGPRS: usize = VGPR_COUNT as usize;
/// Lanes in a quad.
pub const QUAD_LANES: usize = 4;

/// Where the branch at dword `at` goes: `dwords` from `next`, the dword
/// after it, when that is inside a program of `len` dwords.
pub fn branch_target(at: usize, next: usize, dwords: i16, len: usize) -> Result<usize, Error> {
    let target = next as i64 + i64::from(dwords);
    usize::try_from(target)
        .ok()
        .filter(|t| *t < len)
        .ok_or(Error::BranchOutside { offset: at, target })
}

/// One wave of 64 lanes, as two wave32 halves, or of 32, as the low one.
///
/// A new wave has every register zero and no lane active: set EXEC and the
/// inputs, then [`run`](Wave64::run) a program.
#[derive(Clone)]
pub struct Wave64 {
    /// The wave size its programs are compiled for, by which they are
    /// decoded. A wave of 32 lanes holds them in lanes 0 to 31; its lanes
    /// past them are never active, and `launched` is at most 32.
    pub wave: Wave,
    /// s0..s105.
    pub sgprs: [u32; SGPRS],
    /// VCC; lane `n` is bit `n`.
    pub vcc: u64,
    /// EXEC; lane `n` is bit `n`.
    pub exec: u64,
    /// M0.
    pub m0: u32,
    /// The scalar condition code.
    pub scc: bool,
    /// Whether the float mode rounds half floats and doubles toward zero
    /// (MODE bits 3:2 both set) and not to nearest even, which a launch is
    /// taken to set: the one field of MODE that is kept
    /// ([`scalar::set_mode`]).
    pub half_toward_zero: bool,
    /// The primitive mask a pixel shader's wave is launched with (see
    /// [`input`]).
    pub prim_mask: u32,
    /// The VGPRs of lanes 0..32, then of lanes 32..64.
    halves: [HalfLanes; HALVES],
    /// The attributes set, by attribute, channel and parameter: each
    /// lane's value.
    attributes: BTreeMap<(u8, u8, input::Param), [u32; LANES]>,
    /// What the program exported, by target (see [`export`]).
    pub exports: BTreeMap<u8, export::Exported>,
    /// The memory the wave reads (see [`memory`]).
    pub memory: memory::Memory,
    /// The dwords after the program's end, once it has read its own address
    /// ([`jump::data`]).
    program_data: memory::Memory,
    /// Whether the wave may write its memory: a compute wave's may, and
    /// runs stores and atomics ([`store`]); every other wave's memory is
    /// read-only, but a pixel's writes its images ([`image`]) and a vertex's
    /// or a pixel's may store ([`Wave64::stores`]).
    pub writable: bool,
    /// Whether the wave runs buffer writes of a program whose memory is
    /// otherwise read-only ([`store`]): a vertex's may run the stores of whole
    /// dwords, and a pixel's all writes but an atomic that returns.
    pub stores: bool,
    /// Instructions whose result the lane order decided: two active
    /// lanes wrote one dword ([`store`]) or one texel ([`image`]). An
    /// approximation, counted.
    pub lane_order_chosen: u64,
    /// Dwords of scalar loads that lay wholly past their descriptor's
    /// bound and read 0 ([`memory`]): the zero is the RDNA3 and RDNA4
    /// guides' rule, so an approximation, counted.
    pub past_bound_zeroed: u64,
    /// How many VGPRs the program is given, from v0: an index in M0 may
    /// reach these ([`vector::PAST_THE_VGPRS`]). All of them unless its
    /// launch says.
    pub vgpr_count: usize,
    /// How many lanes the wave was launched with, from lane 0: all of its
    /// size's, or fewer for the wave of a draw's one vertex or pixel, or of a
    /// pixel's quad (see [`launch`]).
    pub launched: usize,
    /// Whether the wave is a pixel's: the lanes of its launched lanes' quads
    /// that are not launched are helper lanes (see [`launch`]).
    pub pixel_quads: bool,
    /// EXEC as the wave began its run: of a pixel's, the pixels covered. A
    /// write runs while no other lane is active
    /// ([`launch::HELPER_STORE`]).
    covered: u64,
    /// The image levels the wave's image accesses read and write, each
    /// found by its T# (see [`image`]).
    pub images: Vec<image::Image>,
    /// The value every texel an image gather reads is assumed to hold, if
    /// the wave is given one (see [`image`]): a compute wave is launched
    /// with [`image::FAR_DEPTH`] ([`compute::launch`]).
    pub gather_assumed: Option<u32>,
    /// M0 at the wave's allocation request, if it made one (see [`mesh`]).
    pub alloc: Option<u32>,
    /// The LDS of the wave's group while the wave runs in it (see
    /// [`group`]): the LDS instructions run on it ([`lds`]) and
    /// `s_barrier` waits for the group's other waves. `None` in every other
    /// wave, which refuses them.
    pub lds: Option<lds::Lds>,
    /// Each lane's barycentrics' screen derivatives, if the wave was
    /// given them (see [`Wave64::give_barycentric_derivatives`]).
    barycentric_derivatives: Option<Box<[[u32; image::DERIVATIVES]; LANES]>>,
    /// Where VGPR lanes' values come from, by VGPR: followed only once
    /// the wave is given its barycentrics' derivatives (see
    /// [`input::Tag`]).
    tags: BTreeMap<u8, [Option<input::Tag>; LANES]>,
}

/// The VGPRs of one half: `vgprs[reg][lane]`, `lane` counted within the
/// half.
#[derive(Clone)]
struct HalfLanes {
    vgprs: Vec<[u32; HALF_LANES]>,
}

/// One wave32 half of the wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Half {
    /// Lanes 0..32.
    Low,
    /// Lanes 32..64.
    High,
}

impl Half {
    const BOTH: [Half; HALVES] = [Half::Low, Half::High];

    /// The half wave lane `lane` is in, and its lane within that half.
    ///
    /// Panics when `lane` is not a lane of the wave.
    fn of(lane: usize) -> (Half, usize) {
        assert!(lane < LANES, "lane {lane} is not in a wave of {LANES}");
        let half = if lane < HALF_LANES {
            Half::Low
        } else {
            Half::High
        };
        (half, lane % HALF_LANES)
    }

    fn index(self) -> usize {
        self as usize
    }

    /// The wave lane of this half's lane `lane`.
    fn wave_lane(self, lane: usize) -> usize {
        self.index() * HALF_LANES + lane
    }

    /// This half's 32 bits of a wave lane mask.
    fn bits(self, mask: u64) -> u32 {
        (mask >> self.wave_lane(0)) as u32
    }

    /// A wave lane mask from each half's 32 bits.
    fn join(bits: [u32; HALVES]) -> u64 {
        u64::from(bits[Half::Low.index()]) | u64::from(bits[Half::High.index()]) << HALF_LANES
    }
}

/// Whether lane `lane` (counted within its half) is set in a half's mask.
fn lane_set(bits: u32, lane: usize) -> bool {
    bits >> lane & 1 == 1
}

/// What the program does after an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flow {
    /// The next instruction.
    Next,
    /// The instruction this many dwords after the next one.
    Branch(i16),
    /// The known code entry at this address (see [`jump`]).
    Jump(u64),
    /// The next instruction, whose address the program asked for.
    ReadPlace,
    /// `s_endpgm`.
    End,
    /// `s_barrier` in a wave of a group: the next instruction, once the
    /// group's other waves are there ([`group`]).
    Barrier,
}

/// Where a wave's run of a program is, between its turns in a group
/// ([`group`]): its place, the entries a jump can go to, and the
/// instructions run.
pub(crate) struct Resume {
    place: jump::Place,
    known: BTreeMap<u64, jump::Place>,
    steps: u64,
}

impl Resume {
    /// A run of `code` from the first dword of its main run.
    pub(crate) fn new(code: &jump::Code) -> Resume {
        Resume {
            place: jump::Place { run: 0, at: 0 },
            known: code.entries(),
            steps: 0,
        }
    }
}

/// What an instruction leaves a run to do next.
enum Stepped {
    /// Go on at this place.
    To(jump::Place),
    /// Go on at this place once the group's other waves are at a barrier
    /// or done.
    Barrier(jump::Place),
    /// The program ended.
    End,
}

impl Default for Wave64 {
    fn default() -> Self {
        Wave64::new()
    }
}

impl Wave64 {
    /// A wave of 64 lanes with every register zero and no lane active.
    pub fn new() -> Wave64 {
        let half = HalfLanes {
            vgprs: vec![[0; HALF_LANES]; VGPRS],
        };
        Wave64 {
            wave: Wave::Wave64,
            sgprs: [0; SGPRS],
            vcc: 0,
            exec: 0,
            m0: 0,
            scc: false,
            half_toward_zero: false,
            prim_mask: 0,
            vgpr_count: VGPRS,
            halves: [half.clone(), half],
            attributes: BTreeMap::new(),
            exports: BTreeMap::new(),
            memory: memory::Memory::default(),
            program_data: memory::Memory::default(),
            writable: false,
            stores: false,
            lane_order_chosen: 0,
            past_bound_zeroed: 0,
            launched: LANES,
            pixel_quads: false,
            covered: 0,
            images: Vec::new(),
            gather_assumed: None,
            alloc: None,
            lds: None,
            barycentric_derivatives: None,
            tags: BTreeMap::new(),
        }
    }

    /// A new wave, as [`Wave64::new`], of a pixel launched with lanes
    /// 0..`lanes`: the other lanes of their quads are helper lanes
    /// ([`launch`]).
    pub fn launched_pixel(lanes: usize) -> Wave64 {
        Wave64 {
            launched: lanes,
            pixel_quads: true,
            ..Wave64::new()
        }
    }

    /// VGPR `reg` of wave lane `lane` (0..64). Panics on a lane past 63.
    pub fn vgpr(&self, reg: u8, lane: usize) -> u32 {
        let (half, lane) = Half::of(lane);
        self.vgpr_in(half, reg, lane)
    }

    /// Sets VGPR `reg` of wave lane `lane` (0..64). Panics on a lane past
    /// 63.
    pub fn set_vgpr(&mut self, reg: u8, lane: usize, value: u32) {
        let (half, lane) = Half::of(lane);
        self.set_vgpr_in(half, reg, lane, value);
    }

    fn vgpr_in(&self, half: Half, reg: u8, lane: usize) -> u32 {
        self.halves[half.index()].vgprs[usize::from(reg)][lane]
    }

    fn set_vgpr_in(&mut self, half: Half, reg: u8, lane: usize, value: u32) {
        self.halves[half.index()].vgprs[usize::from(reg)][lane] = value;
        // Any write ends where the lane's value came from; an interpolation
        // marks its result again after it.
        if let Some(tags) = self.tags.get_mut(&reg) {
            tags[half.wave_lane(lane)] = None;
        }
    }

    /// Runs `program`, one code run with no callees, from its first dword
    /// until `s_endpgm`, and returns the number of instructions run (see
    /// [`run_code`](Wave64::run_code)).
    pub fn run(&mut self, program: &[u32], step_limit: u64) -> Result<u64, Error> {
        self.run_code(&jump::Code::main(program), step_limit)
    }

    /// Runs `code` from the first dword of its main run until `s_endpgm`,
    /// and returns the number of instructions run. A stop in a callee's
    /// run comes as [`Error::InRun`].
    ///
    /// A program still running after `step_limit` instructions stops with
    /// [`Error::StepLimit`], so a runaway loop cannot hang the caller. On
    /// any error the wave keeps the state the last completed instruction
    /// left.
    ///
    /// A wave holding its group's LDS alone runs `s_barrier` as the next
    /// instruction: no other wave of its group is left to wait for.
    pub fn run_code(&mut self, code: &jump::Code, step_limit: u64) -> Result<u64, Error> {
        let mut run = Resume::new(code);
        self.covered = self.exec;
        loop {
            if let Some(steps) = self.run_to_barrier(code, &mut run, step_limit)? {
                return Ok(steps);
            }
        }
    }

    /// Runs `code` on from where `run` is until `s_endpgm`, giving the
    /// instructions run in all, or until the wave has run an `s_barrier`
    /// of its group, giving `None`; `run` is then at the instruction after
    /// it. The step limit counts every instruction of the run, as
    /// [`run_code`](Wave64::run_code)'s does.
    pub(crate) fn run_to_barrier(
        &mut self,
        code: &jump::Code,
        run: &mut Resume,
        step_limit: u64,
    ) -> Result<Option<u64>, Error> {
        loop {
            let place = run.place;
            let in_run = |error| match place.run {
                0 => error,
                run => Error::InRun {
                    run,
                    error: Box::new(error),
                },
            };
            if run.steps == step_limit {
                return Err(in_run(Error::StepLimit {
                    offset: place.at,
                    limit: step_limit,
                }));
            }
            run.steps += 1;
            match self.step(code, &mut run.known, place).map_err(in_run)? {
                Stepped::To(next) => run.place = next,
                Stepped::Barrier(next) => {
                    run.place = next;
                    return Ok(None);
                }
                Stepped::End => return Ok(Some(run.steps)),
            }
        }
    }

    /// Runs the instruction at `place` of `code`, and gives the place of
    /// the next one, whether it waits at a barrier first, or the end after
    /// `s_endpgm`. `known` holds the entries a jump can go to, and gains
    /// the link of each call.
    fn step(
        &mut self,
        code: &jump::Code,
        known: &mut BTreeMap<u64, jump::Place>,
        place: jump::Place,
    ) -> Result<Stepped, Error> {
        let (program, at) = (code.run(place.run), place.at);
        let (inst, len) = decode_wave(program, at, self.wave).map_err(Error::Decode)?;
        let refused = |refusal| Error::refused(program, at, &inst, refusal);
        let next = at + len;
        let within = |at| jump::Place { run: place.run, at };
        // Code::new gave a fetch only to a main run whose first instruction
        // is the call; the fetch's link is no entry a jump can reach.
        if let (Some(fetching), jump::Place { run: 0, at: 0 }) = (code.fetching(), place) {
            let link = jump::link(place.run, next);
            self.fetch(&inst, fetching, link).map_err(refused)?;
            return Ok(Stepped::To(within(next)));
        }
        let flow = self.execute(&inst).map_err(refused)?;
        let to = match flow {
            Flow::End => return Ok(Stepped::End),
            Flow::Barrier => return Ok(Stepped::Barrier(within(next))),
            Flow::Next => within(next),
            Flow::ReadPlace if place.run != 0 => return Err(refused(jump::PLACE_IN_CALLEE)),
            Flow::ReadPlace => {
                self.read_place(&inst, program, next).map_err(refused)?;
                within(next)
            }
            Flow::Branch(dwords) => within(branch_target(at, next, dwords, program.len())?),
            Flow::Jump(target) => *known
                .get(&target)
                .ok_or_else(|| refused(jump::CODE_NOT_GIVEN))?,
        };
        // A call writes its link only once its target is found: a refused
        // instruction writes nothing.
        if let Some(dst) =
            jump::link_destination(&inst, base_name(inst.info.name)).map_err(refused)?
        {
            let link = jump::link(place.run, next);
            self.write(&inst, dst, link).map_err(refused)?;
            known.insert(link, within(next));
        }
        Ok(Stepped::To(to))
    }

    /// The refusal `inst` gets whatever the wave holds: for its opcode, a
    /// modifier, or what an operand names. `None` when the interpreter runs
    /// it, which leaves only the refusals that depend on the wave's values
    /// ([`lanes::DPP8_INACTIVE_SOURCE`], [`lanes::permute_refusal`]'s,
    /// [`vector::MASK_BIT_OF_DISABLED_LANE`], [`vector::PAST_THE_VGPRS`],
    /// those of float arithmetic ([`float::REFUSALS`]) and of doubles
    /// ([`double::REFUSALS`]), [`input::NOT_THE_PRIM_MASK`], [`export::REPEATED`],
    /// [`mesh::SECOND_ALLOC`],
    /// [`memory::DESCRIPTOR`], [`memory::LOAD_POINTER`], [`memory::NOT_GIVEN`],
    /// a write's [`store::ATOMIC_RETURN`], [`store::SHARED_BARRIER`],
    /// [`jump::CODE_NOT_GIVEN`], [`scalar::FIELD_WIDTH`], and an image
    /// access's [`image::SAMPLER_FORM`], [`image::NOT_GIVEN`],
    /// [`image::TEXTURE_FORM`], [`image::LEVELS`],
    /// [`launch::LOD_FROM_QUAD`], [`store::STORE_SELECT`] and
    /// [`float::NAN`] of a coordinate, a level or a bias), an assumed image
    /// gather's [`image::SAMPLER_FORM`] and [`image::GATHER_NOT_GIVEN`], and
    /// those of a wave not launched whole ([`launch`]), which come before any
    /// other. A call's [`jump::LINK_DESTINATION`] and
    /// [`jump::CALL_LITERAL`] are among those it gives.
    ///
    /// The first five, float arithmetic's, doubles' and the prim mask's need an
    /// active lane, [`export::REPEATED`] an earlier export,
    /// [`mesh::SECOND_ALLOC`] an earlier request and
    /// [`scalar::FIELD_WIDTH`] a width no register of a new wave holds (a
    /// constant one is refused whatever the wave holds), so running
    /// `inst` on a new wave finds exactly the others; a scalar or lane
    /// load, an image access and an image gather are asked for their own. [`jump::CODE_NOT_GIVEN`] depends on the
    /// program's entries, and a wave meets it only where a jump's target
    /// is looked up.
    pub fn refusal(inst: &Instruction) -> Option<Refusal> {
        Wave64::refusal_in(inst, false, false)
    }

    /// As [`refusal`](Wave64::refusal), in a wave given writable memory
    /// ([`Wave64::writable`], a compute wave's): a store or atomic is run,
    /// not refused [`store::READ_ONLY`], and `s_barrier` is refused
    /// [`store::SHARED_BARRIER`] whatever the wave holds.
    pub fn writable_refusal(inst: &Instruction) -> Option<Refusal> {
        Wave64::refusal_in(inst, true, false)
    }

    /// As [`writable_refusal`](Wave64::writable_refusal), in a wave of a
    /// compute group ([`group`]), which holds an LDS: the LDS
    /// instructions of [`lds`] run, refused whatever the wave holds only for
    /// [`lds::SAME_OFFSETS`] and `gds`, and `s_barrier` waits for the
    /// group.
    pub fn group_refusal(inst: &Instruction) -> Option<Refusal> {
        Wave64::refusal_in(inst, true, true)
    }

    /// As [`refusal`](Wave64::refusal), in a pixel's wave
    /// ([`Wave64::pixel_quads`]): an image store or atomic is run, not
    /// refused [`store::READ_ONLY`], but for an atomic that returns
    /// ([`store::PIXEL_RETURN`]).
    pub fn pixel_refusal(inst: &Instruction) -> Option<Refusal> {
        match image::ImageAccess::of(inst, base_name(inst.info.name)) {
            Ok(access) if access.op.writes() => access.returns.then_some(store::PIXEL_RETURN),
            _ => Wave64::refusal(inst),
        }
    }

    /// As [`refusal`](Wave64::refusal), or for a `pixel`'s wave
    /// [`pixel_refusal`](Wave64::pixel_refusal), in one that stores
    /// ([`Wave64::stores`]): a buffer write is run, not refused
    /// [`store::READ_ONLY`], but of a vertex's a buffer atomic or typed store
    /// is refused [`store::VERTEX_WRITE`], and of a pixel's an atomic that
    /// returns [`store::PIXEL_RETURN`].
    pub fn storing_refusal(inst: &Instruction, pixel: bool) -> Option<Refusal> {
        match store::LaneWrite::of(inst, base_name(inst.info.name)) {
            Ok(write) => write.drawn_refusal(pixel),
            Err(_) if pixel => Wave64::pixel_refusal(inst),
            Err(_) => Wave64::refusal(inst),
        }
    }

    /// The refusal `inst` gets in a new wave whose memory is `writable`
    /// or read-only, holding an empty LDS when `grouped`.
    fn refusal_in(inst: &Instruction, writable: bool, grouped: bool) -> Option<Refusal> {
        match inst.encoding {
            // A scalar load reads its descriptor or pointer whatever EXEC holds.
            Encoding::Smem => memory::ScalarLoad::of(inst, base_name(inst.info.name)).err(),
            // So does a lane load with a lane active. A write in a wave
            // whose memory is read-only is refused.
            Encoding::Mubuf | Encoding::Mtbuf => {
                let name = base_name(inst.info.name);
                match store::LaneWrite::of(inst, name) {
                    Ok(_) if writable => None,
                    Ok(_) => Some(store::READ_ONLY),
                    Err(Refusal::Opcode) => memory::LaneLoad::of(inst, name).err(),
                    Err(refusal) => Some(refusal),
                }
            }
            // So does an image access.
            Encoding::Mimg => {
                let name = base_name(inst.info.name);
                match image::ImageAccess::of(inst, name) {
                    Ok(access) if access.op.writes() && !writable => Some(store::READ_ONLY),
                    Ok(_) => None,
                    Err(_) if image::ImageSize::of(inst, name).is_ok() => None,
                    Err(_) => image::ImageGather::of(inst, name).err(),
                }
            }
            _ => {
                let mut wave = Wave64::new();
                wave.writable = writable;
                wave.lds = grouped.then(lds::Lds::default);
                wave.execute(inst).err()
            }
        }
    }

    /// Runs one instruction.
    fn execute(&mut self, inst: &Instruction) -> Result<Flow, Refusal> {
        if let Some(refusal) = self.launch_refusal(inst) {
            return Err(refusal);
        }
        // A lane instruction never runs a helper lane: EXEC is narrowed to
        // the launched lanes for it, and the helpers are put back. Nothing
        // it runs writes a lane mask while a helper is active
        // (`launch::HELPER_MASK`), so the put-back loses no write.
        let helpers = if launch::runs_lanes(inst) {
            self.exec & !self.held_exec()
        } else {
            0
        };
        self.exec &= !helpers;
        let flow = self.execute_held(inst);
        self.exec |= helpers;
        flow
    }

    /// Runs one instruction that the launch does not refuse, on the
    /// lanes it runs on.
    fn execute_held(&mut self, inst: &Instruction) -> Result<Flow, Refusal> {
        let name = base_name(inst.info.name);
        match inst.encoding {
            Encoding::Sopp => self.program_control(inst, name),
            Encoding::Sop1 | Encoding::Sopk if jump::is_jump(name) => self.jump(inst, name),
            Encoding::Sop1 if name == jump::READ_PLACE => {
                access::Register::written(inst, scalar::destination(inst)?).map(|_| Flow::ReadPlace)
            }
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
                self.scalar(inst, name).map(|()| Flow::Next)
            }
            _ if input::interpolates(inst, name) => {
                self.interpolate(inst, name).map(|()| Flow::Next)
            }
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
                self.vector(inst, name).map(|()| Flow::Next)
            }
            Encoding::Ds => self.data_share(inst, name).map(|()| Flow::Next),
            Encoding::Exp => self.export(inst).map(|()| Flow::Next),
            Encoding::Smem => self.scalar_memory(inst, name).map(|()| Flow::Next),
            Encoding::Mubuf | Encoding::Mtbuf => self.lane_memory(inst, name).map(|()| Flow::Next),
            Encoding::Global => self.global_memory(inst, name).map(|()| Flow::Next),
            Encoding::Mimg => self.image_access(inst, name).map(|()| Flow::Next),
            _ => Err(Refusal::Opcode),
        }
    }
}

/// The mnemonic without the `_e32`/`_e64` that llvm-mc adds to name the
/// encoding.
pub fn base_name(name: &str) -> &str {
    const ENCODING_SUFFIXES: [&str; 2] = ["_e32", "_e64"];
    ENCODING_SUFFIXES
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name)
}
