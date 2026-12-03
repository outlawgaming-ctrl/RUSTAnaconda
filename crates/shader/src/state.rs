//! A wave's state as the lowered shader holds it: one run of dwords per
//! wave in a buffer, the scalar registers first, then the status the shader
//! leaves, then each VGPR the program names, lane by lane.

use anaconda_wave::access::DWORD_BITS;
use anaconda_wave::{Error, Wave64, LANES, SGPRS};
use std::fmt;

/// Dwords in a 64-bit register.
const PAIR_DWORDS: usize = 2;

/// VCC's low dword, after the SGPRs; its high dword follows.
pub(crate) const VCC: usize = SGPRS;
/// EXEC's low dword; its high dword follows.
pub(crate) const EXEC: usize = VCC + PAIR_DWORDS;
/// M0.
pub(crate) const M0: usize = EXEC + PAIR_DWORDS;
/// SCC: 0 or 1.
pub(crate) const SCC: usize = M0 + 1;
/// How the wave's run ended (see [`Status`]).
pub(crate) const STATUS: usize = SCC + 1;
/// The dword offset the run ended at.
pub(crate) const AT: usize = STATUS + 1;
/// Instructions run.
pub(crate) const STEPS: usize = AT + 1;
/// The first VGPR's lane 0.
pub(crate) const VGPRS: usize = STEPS + 1;

/// The status dword's values other than the number of a stop reason, which
/// counts from 1.
pub(crate) struct Status;

impl Status {
    /// The program ran to `s_endpgm`.
    pub(crate) const ENDED: u32 = 0;
    /// What [`Layout::store`] writes: the shader has not run the wave.
    pub(crate) const NOT_RUN: u32 = u32::MAX;
    /// The step limit was reached.
    pub(crate) const STEP_LIMIT: u32 = u32::MAX - 1;
    /// Still running: the shader's loop variable, never stored.
    pub(crate) const RUNNING: u32 = u32::MAX - 2;
    /// The program counter named no instruction the shader has: what a
    /// turn's status starts as, before the counter's case replaces it.
    /// Every counter the shader sets has a case, so this is never stored
    /// either.
    pub(crate) const NO_CASE: u32 = u32::MAX - 3;
}

/// Why a wave's state holds no finished run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The program stopped as it does on the reference interpreter: at an
    /// instruction it refuses, a word that does not decode, a branch
    /// outside the program, or the step limit.
    Program(Error),
    /// The program reached an instruction the interpreter runs and the
    /// translator has no lowering for yet.
    NotLowered {
        /// Dword offset of the instruction.
        offset: usize,
        /// The instruction as llvm-mc prints it.
        instruction: String,
    },
    /// The shader has not run this wave: its status is as
    /// [`Layout::store`] left it.
    NotRun,
    /// A status the shader does not write: not this program's state.
    BadStatus(u32),
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stop::Program(e) => write!(f, "{e}"),
            Stop::NotLowered {
                offset,
                instruction,
            } => write!(f, "dword {offset}: {instruction}: not lowered yet"),
            Stop::NotRun => f.write_str("the shader has not run this wave"),
            Stop::BadStatus(status) => write!(f, "status {status:#x} is none the shader writes"),
        }
    }
}

impl std::error::Error for Stop {}

/// Where a lowered program keeps a wave's registers.
///
/// Only the VGPRs the program names have state, 64 dwords each, so a wave
/// costs what its program uses rather than all 256 registers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// The VGPRs with state, in state order.
    pub(crate) vgprs: Vec<u8>,
}

impl Layout {
    /// Dwords of one wave's state.
    pub fn wave_dwords(&self) -> usize {
        VGPRS + self.vgprs.len() * LANES
    }

    /// The VGPRs the program names, in the order their state is laid out.
    pub fn vgprs(&self) -> &[u8] {
        &self.vgprs
    }

    /// The first dword of VGPR `reg`'s lanes; it gets state if it had none.
    pub(crate) fn vgpr(&mut self, reg: u8) -> usize {
        let slot = self
            .vgprs
            .iter()
            .position(|r| *r == reg)
            .unwrap_or_else(|| {
                self.vgprs.push(reg);
                self.vgprs.len() - 1
            });
        VGPRS + slot * LANES
    }

    /// One wave's state from `wave`, marked as not run yet.
    pub fn store(&self, wave: &Wave64) -> Vec<u32> {
        let mut state = vec![0; self.wave_dwords()];
        state[..SGPRS].copy_from_slice(&wave.sgprs);
        store_pair(&mut state, VCC, wave.vcc);
        store_pair(&mut state, EXEC, wave.exec);
        state[M0] = wave.m0;
        state[SCC] = u32::from(wave.scc);
        state[STATUS] = Status::NOT_RUN;
        for (slot, reg) in self.vgprs.iter().enumerate() {
            for lane in 0..LANES {
                state[VGPRS + slot * LANES + lane] = wave.vgpr(*reg, lane);
            }
        }
        state
    }

    /// Sets `wave`'s scalar registers and the VGPRs the program names from
    /// one wave's `state`. Other VGPRs keep their values: the program
    /// cannot have changed them.
    ///
    /// Panics when `state` is not [`wave_dwords`](Layout::wave_dwords) long.
    pub fn load(&self, state: &[u32], wave: &mut Wave64) {
        self.check(state);
        wave.sgprs.copy_from_slice(&state[..SGPRS]);
        wave.vcc = pair(state, VCC);
        wave.exec = pair(state, EXEC);
        wave.m0 = state[M0];
        wave.scc = state[SCC] != 0;
        for (slot, reg) in self.vgprs.iter().enumerate() {
            for lane in 0..LANES {
                wave.set_vgpr(*reg, lane, state[VGPRS + slot * LANES + lane]);
            }
        }
    }

    /// Panics when `state` is not one wave's state in this layout: the
    /// caller cut the buffer by another program's size.
    pub(crate) fn check(&self, state: &[u32]) {
        assert_eq!(
            state.len(),
            self.wave_dwords(),
            "a wave's state in this layout is {} dwords",
            self.wave_dwords()
        );
    }
}

fn pair(state: &[u32], first: usize) -> u64 {
    u64::from(state[first]) | u64::from(state[first + 1]) << DWORD_BITS
}

fn store_pair(state: &mut [u32], first: usize, value: u64) {
    state[first] = value as u32;
    state[first + 1] = (value >> DWORD_BITS) as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wave_survives_store_and_load_with_only_named_vgprs_in_its_state() {
        let mut layout = Layout::default();
        assert_eq!(layout.vgpr(7), VGPRS);
        assert_eq!(layout.vgpr(2), VGPRS + LANES);
        assert_eq!(layout.vgpr(7), VGPRS, "v7 keeps its place");
        assert_eq!(layout.vgprs(), [7, 2]);
        assert_eq!(layout.wave_dwords(), VGPRS + 2 * LANES);

        let mut wave = Wave64::new();
        for (value, sgpr) in (1u32..).zip(wave.sgprs.iter_mut()) {
            *sgpr = value;
        }
        wave.vcc = 0x0123_4567_89ab_cdef;
        wave.exec = 0xfedc_ba98_7654_3210;
        wave.m0 = 0x5555_aaaa;
        wave.scc = true;
        for lane in 0..LANES {
            wave.set_vgpr(7, lane, 700 + lane as u32);
            wave.set_vgpr(2, lane, 200 + lane as u32);
            wave.set_vgpr(3, lane, 300 + lane as u32);
        }
        let state = layout.store(&wave);
        assert_eq!(state[STATUS], Status::NOT_RUN);
        assert_eq!(state[SCC], 1);
        assert_eq!(state[VGPRS + 5], 705);
        assert_eq!(state[VGPRS + LANES + 63], 263);

        let mut loaded = Wave64::new();
        loaded.set_vgpr(3, 9, 0x99);
        layout.load(&state, &mut loaded);
        assert_eq!(loaded.sgprs, wave.sgprs);
        assert_eq!(
            (loaded.vcc, loaded.exec, loaded.m0, loaded.scc),
            (wave.vcc, wave.exec, wave.m0, wave.scc)
        );
        for lane in 0..LANES {
            assert_eq!(loaded.vgpr(7, lane), wave.vgpr(7, lane));
            assert_eq!(loaded.vgpr(2, lane), wave.vgpr(2, lane));
        }
        assert_eq!(
            loaded.vgpr(3, 9),
            0x99,
            "a VGPR with no state is left alone"
        );
    }

    #[test]
    #[should_panic(expected = "a wave's state in this layout is")]
    fn a_state_of_another_size_is_refused() {
        Layout::default().load(&[0; 3], &mut Wave64::new());
    }
}
