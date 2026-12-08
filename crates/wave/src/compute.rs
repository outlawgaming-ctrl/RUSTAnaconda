//! A compute dispatch's wave as the host launches it (compute replay plan
//! C2, section 2.3).
//!
//! A wave holds 1 to [`GROUP_THREADS`] threads of its group: thread `t`
//! of wave `w` is lane `t - 64 * w`, and the lanes past the group's
//! threads are not in EXEC at launch, so they load, store and write
//! nothing. The wave is given writable memory ([`Wave64::writable`]), so
//! it runs stores and atomics ([`store`]). Launched alone ([`launch`]) it
//! refuses `s_barrier` and LDS; a group's waves run together share both
//! ([`crate::group`]).
//!
//! Where the wave finds its group's number and its threads' numbers is
//! not seen on the console yet: no compute program's code was read when
//! this was written (the plan's step C0 asks for it). [`launch`] follows
//! the usual RDNA compute launch for a group of one dimension, as public
//! descriptions of it give it: each lane's thread number in v0
//! ([`THREAD_VGPR`]), and the group's number in the SGPR after the user
//! SGPRs, which the program's record names and the caller passes. The
//! host pass counts each dispatch that relies on this as an assumed
//! launch.
//!
//! [`store`]: crate::store

use crate::{Wave64, LANES, SGPRS};

/// The most threads a wave of a group holds: its lanes.
pub const GROUP_THREADS: usize = LANES;
/// The VGPR that holds each lane's thread number in its group.
pub const THREAD_VGPR: u8 = 0;

/// EXEC at launch for a group of `threads` threads: its first `threads`
/// lanes, as the hardware leaves the lanes of a partial wave out.
///
/// The lanes past `threads` are still launched in the wave's sense
/// (`Wave64::launched` stays whole), holding `v0` = their lane number and
/// the head's other registers. A program that widens EXEC runs them on
/// that state, in the interpreter and the lowered HLSL alike, where the
/// hardware leaves it undefined (`Hatch::ComputeLaunchAssumed`).
// shortcut: a widened partial wave is run, not refused; mark the lanes
// unlaunched (`LANE_NOT_LAUNCHED`) if a compute program is seen to widen.
///
/// Panics when `threads` is 0 or more than [`GROUP_THREADS`].
pub fn launch_exec(threads: usize) -> u64 {
    assert!(
        (1..=GROUP_THREADS).contains(&threads),
        "{threads} threads a group, not 1 to {GROUP_THREADS}"
    );
    u64::MAX >> (LANES - threads)
}

/// The wave of group `group` of `threads` threads, as the host launches
/// it: `head`'s registers, the group's number in `s[group_sgpr]`, EXEC
/// [`launch_exec`]`(threads)`, [`THREAD_VGPR`] of lane `l` set to `l`
/// (every lane, as the lowered entry sets it), its memory writable, and
/// every texel an image gather reads assumed to be
/// [`image::FAR_DEPTH`](crate::image::FAR_DEPTH), as the lowered compute
/// entry has it (`Hatch::DepthPyramidAssumed`).
///
/// Panics when `group_sgpr` is not an SGPR, or `threads` is 0 or more
/// than [`GROUP_THREADS`].
pub fn launch(head: &Wave64, group_sgpr: usize, group: u32, threads: usize) -> Wave64 {
    launch_wave(head, group_sgpr, group, threads, 0)
}

/// As [`launch`], wave `wave` of a group of `threads` threads, of as
/// many waves as its threads fill ([`crate::group`]): EXEC
/// [`launch_exec`] of the threads left for it, and [`THREAD_VGPR`] of
/// lane `l` set to `64 * wave + l`. That the console numbers a group's
/// threads so is assumed, as the rest of the launch is
/// (`Hatch::ComputeLaunchAssumed`).
///
/// Panics when `group_sgpr` is not an SGPR, or `wave` is not a wave of
/// the group.
pub fn launch_wave(
    head: &Wave64,
    group_sgpr: usize,
    group: u32,
    threads: usize,
    wave: usize,
) -> Wave64 {
    assert!(group_sgpr < SGPRS, "s{group_sgpr} is not an SGPR");
    let left = threads.saturating_sub(wave * LANES).min(GROUP_THREADS);
    let mut launched = head.clone();
    launched.writable = true;
    launched.gather_assumed = Some(crate::image::FAR_DEPTH);
    launched.exec = launch_exec(left);
    launched.sgprs[group_sgpr] = group;
    for lane in 0..LANES {
        launched.set_vgpr(THREAD_VGPR, lane, (wave * LANES + lane) as u32);
    }
    launched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_groups_wave_is_launched_writable_with_its_numbers() {
        let mut head = Wave64::new();
        head.sgprs[3] = 0x33;
        head.sgprs[4] = 0x44;
        let wave = launch(&head, 4, 7, GROUP_THREADS);
        assert!(wave.writable);
        assert_eq!(wave.exec, u64::MAX, "every lane of a whole wave");
        assert_eq!(wave.sgprs[3], 0x33, "the head's registers kept");
        assert_eq!(wave.sgprs[4], 7, "the group's number");
        for lane in 0..LANES {
            assert_eq!(wave.vgpr(THREAD_VGPR, lane), lane as u32);
        }
    }

    #[test]
    #[should_panic(expected = "not an SGPR")]
    fn a_group_number_past_the_sgprs_panics() {
        launch(&Wave64::new(), SGPRS, 0, GROUP_THREADS);
    }

    #[test]
    fn a_partial_group_launches_its_first_lanes_only() {
        assert_eq!(launch_exec(1), 1);
        assert_eq!(launch_exec(17), (1 << 17) - 1);
        assert_eq!(launch_exec(LANES - 1), u64::MAX >> 1);
        assert_eq!(launch_exec(GROUP_THREADS), u64::MAX);
        let wave = launch(&Wave64::new(), 4, 0, 17);
        assert_eq!(wave.exec, (1 << 17) - 1);
    }

    /// Each lane loads the dword at `256 + 4 * v0` into v2, stores v0 at
    /// `4 * v0`, and adds 1 to the dword at 512, returning it to v3:
    /// v_lshlrev_b32 v1, 2, v0; buffer_load_dword v2, v1, s[0:3], 0 offen
    /// offset:256; buffer_store_dword v0, v1, s[0:3], 0 offen;
    /// v_mov_b32 v3, 1; buffer_atomic_add v3, off, s[0:3], 0 offset:512
    /// glc; s_endpgm.
    const LOAD_STORE_ADD: &[u32] = &[
        0x3402_0082,
        0xe030_1100,
        0x8000_0201,
        0xe070_1000,
        0x8000_0001,
        0x7e06_0281,
        0xe0c8_4200,
        0x8000_0300,
        0xbf81_0000,
    ];
    /// The dword [`LOAD_STORE_ADD`] loads lane 0's value from.
    const LOADED_AT: usize = 64;
    /// The dword [`LOAD_STORE_ADD`]'s lanes add to.
    const COUNT_AT: usize = 128;
    /// What v2 holds before the run, in every lane.
    const UNLOADED: u32 = 0xdead_0002;

    #[test]
    fn a_partial_groups_other_lanes_load_store_and_add_nothing() {
        use crate::memory::{Memory, DWORD_BYTES, RAW_BOUNDED};
        const THREADS: usize = 17;
        let before: Vec<u32> = (0..=COUNT_AT as u32).map(|n| 0x5eed_0000 + n).collect();
        let mut head = Wave64::new();
        let bytes = before.len() as u32 * DWORD_BYTES as u32;
        head.sgprs[..4].copy_from_slice(&[0, 0, bytes, RAW_BOUNDED]);
        head.memory = Memory {
            base: 0,
            dwords: before.clone(),
        };
        let mut wave = launch(&head, 4, 0, THREADS);
        for lane in 0..LANES {
            wave.set_vgpr(2, lane, UNLOADED);
        }
        let ended = wave.run(LOAD_STORE_ADD, 64);
        assert!(ended.is_ok(), "{ended:?}");
        let after = &wave.memory.dwords;
        for lane in 0..LANES {
            let (stored, loaded) = if lane < THREADS {
                (lane as u32, before[LOADED_AT + lane])
            } else {
                (before[lane], UNLOADED)
            };
            assert_eq!(after[lane], stored, "lane {lane}'s store");
            assert_eq!(wave.vgpr(2, lane), loaded, "lane {lane}'s load");
            let returned = if lane < THREADS {
                before[COUNT_AT] + lane as u32
            } else {
                // Not even the v_mov_b32 reaches it.
                0
            };
            assert_eq!(wave.vgpr(3, lane), returned, "lane {lane}'s return");
        }
        assert_eq!(after[COUNT_AT], before[COUNT_AT] + THREADS as u32);
        assert_eq!(after[LANES..COUNT_AT], before[LANES..COUNT_AT]);
    }

    #[test]
    fn a_partial_group_that_widens_exec_runs_its_other_lanes() {
        // s_mov_b64 exec, -1; v_mov_b32 v3, v0; s_endpgm.
        const WIDEN_THEN_MOVE: &[u32] = &[0xbefe_04c1, 0x7e06_0300, 0xbf81_0000];
        const THREADS: usize = 17;
        let mut wave = launch(&Wave64::new(), 4, 0, THREADS);
        let ended = wave.run(WIDEN_THEN_MOVE, 64);
        assert!(ended.is_ok(), "{ended:?}");
        for lane in 0..LANES {
            assert_eq!(wave.vgpr(3, lane), lane as u32, "lane {lane}");
        }
    }

    #[test]
    #[should_panic(expected = "not 1 to 64")]
    fn a_group_of_no_threads_panics() {
        launch_exec(0);
    }

    #[test]
    #[should_panic(expected = "not 1 to 64")]
    fn a_group_past_one_wave_panics() {
        launch_exec(GROUP_THREADS + 1);
    }
}
