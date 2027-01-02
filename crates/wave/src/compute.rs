//! A compute dispatch's wave as the host launches it (compute replay plan
//! C2, section 2.3).
//!
//! A wave holds 1 to [`GROUP_THREADS`] threads of its group, or to 32 in a
//! program compiled for waves of 32 lanes ([`GroupForm::wave`]): thread `t`
//! of wave `w` of `n` lanes is lane `t - n * w`, and the lanes past the
//! group's threads are not in EXEC at launch, so they load, store and write
//! nothing. The wave is given writable memory ([`Wave64::writable`]), so
//! it runs stores and atomics ([`store`]). Launched alone ([`launch`]) it
//! refuses `s_barrier` and LDS; a group's waves run together share both
//! ([`crate::group`]).
//!
//! What a wave finds in its registers follows the program's record
//! ([`GroupForm`]) as the public LLVM AMDGPU usage document gives the
//! initial state of a compute kernel: the group's numbers in x, y and z
//! that the record asks for, each in the SGPR after the one before, from
//! the SGPR after the user SGPRs, which the caller passes; and each lane's
//! thread number in x in v0 ([`THREAD_VGPR`]), then y's in v1 and z's in
//! v2 when it asks for them (docs/shader-draw-form.md §12.4 step 82).
//!
//! Which thread of a group is which (x, y, z) is not in that document:
//! the threads are taken to run along x first, then y, then z
//! ([`GroupForm::thread`]), as `SV_GroupIndex` counts them and as the
//! vendor's public talk on wave programming (GDC 2017) uses waves of 64
//! threads: a prefix sum over a wave is one along x, and a wave of a
//! group of 4 by 16 by 4 threads is one z. No console capture shows it,
//! so the host pass counts each dispatch as an assumed launch.
//!
//! [`store`]: crate::store

use crate::{Wave64, LANES, SGPRS, VGPRS};
use anaconda_rdna::Wave;

/// The most threads a wave of a group holds: the lanes of a wave of 64.
pub const GROUP_THREADS: usize = LANES;
/// The VGPR that holds each lane's thread number in x in its group; its
/// numbers in y and z are in the VGPRs after it.
pub const THREAD_VGPR: u8 = 0;

/// What a compute program's container says of its groups' launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupForm {
    /// The size of its waves.
    pub wave: Wave,
    /// The threads of a group in x, y and z.
    pub threads: [usize; 3],
    /// How many of its thread's numbers a lane is given, from x's: 1 to 3.
    pub thread_numbers: usize,
    /// Which of its group's numbers, in x, y and z, a wave is given.
    pub group_numbers: [bool; 3],
    /// The VGPRs its program is given ([`Wave64::vgpr_count`]).
    pub vgprs: usize,
}

impl From<usize> for GroupForm {
    /// Groups of `threads` threads in x, in waves of 64 lanes, given their
    /// numbers in x alone.
    fn from(threads: usize) -> GroupForm {
        GroupForm {
            wave: Wave::Wave64,
            threads: [threads, 1, 1],
            thread_numbers: 1,
            group_numbers: [true, false, false],
            vgprs: VGPRS,
        }
    }
}

impl From<Wave> for GroupForm {
    /// Groups of one whole wave of size `wave`, as [`GroupForm::from`] a
    /// number of threads.
    fn from(wave: Wave) -> GroupForm {
        GroupForm {
            wave,
            ..wave.lanes().into()
        }
    }
}

impl GroupForm {
    /// The threads of a group, in all.
    pub fn threads_in_all(&self) -> usize {
        self.threads.iter().product()
    }

    /// The waves a group's threads fill, the last one maybe in part.
    pub fn waves(&self) -> usize {
        self.threads_in_all().div_ceil(self.wave.lanes())
    }

    /// The numbers in x, y and z of thread `thread` of a group: x runs
    /// fastest, then y, then z. The lanes past a group's threads are given
    /// numbers too, wrapped, but for a group of one dimension in x, whose
    /// thread's number in x is `thread` itself.
    pub fn thread(&self, thread: usize) -> [usize; 3] {
        let [x, y, z] = self.threads;
        let in_x = if y * z == 1 { thread } else { thread % x };
        [in_x, thread / x % y, thread / (x * y) % z]
    }

    /// Whether the group's numbers the form gives fit in the SGPRs from
    /// `s[first]`, which is one itself also when it gives none: what a
    /// host's launch block takes.
    pub fn fits_sgprs(&self, first: usize) -> bool {
        let given = self.group_numbers.iter().filter(|given| **given).count();
        first + given.max(1) <= SGPRS
    }
}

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

/// The wave of group `group` of `threads` threads in x
/// ([`GroupForm::from`]), as the host launches it: `head`'s registers, the
/// group's number in `s[group_sgpr]`, EXEC [`launch_exec`]`(threads)`,
/// [`THREAD_VGPR`] of lane `l` set to `l` (every lane, as the lowered
/// entry sets it), its memory writable, and every texel an image gather
/// reads assumed to be [`image::FAR_DEPTH`](crate::image::FAR_DEPTH), as
/// the lowered compute entry has it (`Hatch::DepthPyramidAssumed`).
///
/// Panics when `group_sgpr` is not an SGPR, or `threads` is 0 or more
/// than [`GROUP_THREADS`].
pub fn launch(head: &Wave64, group_sgpr: usize, group: u32, threads: usize) -> Wave64 {
    launch_wave(head, group_sgpr, [group, 0, 0], threads.into(), 0)
}

/// As [`launch`], wave `wave` of a group of the form `form`, of as many
/// waves as its threads fill ([`crate::group`]): EXEC [`launch_exec`] of
/// the threads left for it, each of the group's numbers `group` the form
/// gives in the SGPR after the one before, from `s[group_sgpr]`, and of
/// lane `l` the numbers of thread `l` past those of the waves before it
/// ([`GroupForm::thread`]) the form gives in the VGPRs from [`THREAD_VGPR`].
/// The wave is of the form's size and launched whole. That the console
/// numbers a group's threads so is assumed, as the rest of the launch is
/// (`Hatch::ComputeLaunchAssumed`).
///
/// Panics when a group's number is given past the SGPRs, or `wave` is not
/// a wave of the group.
pub fn launch_wave(
    head: &Wave64,
    group_sgpr: usize,
    group: [u32; 3],
    form: GroupForm,
    wave: usize,
) -> Wave64 {
    let lanes = form.wave.lanes();
    let left = form
        .threads_in_all()
        .saturating_sub(wave * lanes)
        .min(lanes);
    let mut launched = head.clone();
    (launched.wave, launched.launched) = (form.wave, lanes);
    launched.vgpr_count = form.vgprs;
    launched.writable = true;
    launched.gather_assumed = Some(crate::image::FAR_DEPTH);
    launched.exec = launch_exec(left);
    let given = group.into_iter().zip(form.group_numbers);
    let given = given.filter(|(_, given)| *given);
    for (sgpr, (number, _)) in (group_sgpr..).zip(given) {
        assert!(sgpr < SGPRS, "s{sgpr} is not an SGPR");
        launched.sgprs[sgpr] = number;
    }
    for lane in 0..lanes {
        let numbers = form.thread(wave * lanes + lane);
        for (vgpr, number) in (THREAD_VGPR..).zip(&numbers[..form.thread_numbers]) {
            launched.set_vgpr(vgpr, lane, *number as u32);
        }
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
    #[should_panic(expected = "s106 is not an SGPR")]
    fn a_group_number_past_the_sgprs_panics() {
        launch(&Wave64::new(), SGPRS, 0, GROUP_THREADS);
    }

    #[test]
    #[should_panic(expected = "s106 is not an SGPR")]
    fn a_later_group_number_past_the_sgprs_panics() {
        let form = GroupForm {
            group_numbers: [true, true, false],
            ..GROUP_THREADS.into()
        };
        launch_wave(&Wave64::new(), SGPRS - 1, [0; 3], form, 0);
    }

    #[test]
    fn a_groups_numbers_fit_only_in_the_sgprs_there_are() {
        let fits = |group_numbers, first| {
            let form = GroupForm {
                group_numbers,
                ..GROUP_THREADS.into()
            };
            form.fits_sgprs(first)
        };
        for (numbers, last) in [
            ([false; 3], SGPRS - 1),
            ([true, false, false], SGPRS - 1),
            ([true, false, true], SGPRS - 2),
            ([true; 3], SGPRS - 3),
        ] {
            assert!(fits(numbers, last), "{numbers:?} from s{last}");
            assert!(!fits(numbers, last + 1), "{numbers:?} past s{last}");
        }
    }

    #[test]
    fn a_groups_threads_run_along_x_then_y_then_z_over_its_waves() {
        // Two waves and 32 threads of a third: 5 by 8 by 4 threads.
        const THREADS: [usize; 3] = [5, 8, 4];
        let form = GroupForm {
            wave: Wave::Wave64,
            threads: THREADS,
            thread_numbers: 3,
            group_numbers: [true; 3],
            vgprs: 12,
        };
        assert_eq!(form.threads_in_all(), 160);
        let mut head = Wave64::new();
        head.sgprs[..8].copy_from_slice(&[9; 8]);
        let waves = [0, 1, 2].map(|wave| launch_wave(&head, 4, [7, 8, 0], form, wave));
        let execs = waves.each_ref().map(|wave| wave.exec);
        assert_eq!(execs, [u64::MAX, u64::MAX, u64::MAX >> 32]);
        for wave in &waves {
            assert_eq!(wave.sgprs[3..8], [9, 7, 8, 0, 9], "x, y and z from s4");
            assert_eq!(wave.vgpr_count, 12);
        }
        let mut thread = 0;
        for z in 0..THREADS[2] {
            for y in 0..THREADS[1] {
                for x in 0..THREADS[0] {
                    let (wave, lane) = (&waves[thread / LANES], thread % LANES);
                    let numbers = [0, 1, 2].map(|v| wave.vgpr(v, lane) as usize);
                    assert_eq!(numbers, [x, y, z], "thread {thread}");
                    thread += 1;
                }
            }
        }
        // The lanes past the group's threads hold wrapped numbers.
        assert_eq!([0, 1, 2].map(|v| waves[2].vgpr(v, 32)), [0, 0, 0]);
        assert_eq!([0, 1, 2].map(|v| waves[2].vgpr(v, 63)), [1, 6, 0]);
    }

    #[test]
    fn a_groups_waves_of_32_lanes_hold_32_threads_each() {
        const NARROW: usize = 32;
        for (threads, waves) in [
            (1, 1),
            (31, 1),
            (32, 1),
            (33, 2),
            (72, 3),
            (256, 8),
            (1024, 32),
        ] {
            let form = GroupForm {
                wave: Wave::Wave32,
                ..threads.into()
            };
            assert_eq!(form.waves(), waves, "{threads} threads");
            for w in 0..waves {
                let wave = launch_wave(&Wave64::new(), 4, [7, 0, 0], form, w);
                assert_eq!((wave.wave, wave.launched), (Wave::Wave32, NARROW));
                assert_eq!(wave.sgprs[4], 7);
                let held = NARROW.min(threads - NARROW * w);
                assert_eq!(wave.exec, u64::MAX >> (LANES - held), "wave {w}");
                for lane in 0..NARROW {
                    assert_eq!(wave.vgpr(THREAD_VGPR, lane), (NARROW * w + lane) as u32);
                }
                assert_eq!(wave.vgpr(THREAD_VGPR, NARROW), 0, "no lane past the wave");
            }
        }
        assert_eq!(GroupForm::from(65).waves(), 2, "waves of 64 lanes");
    }

    #[test]
    fn a_wave_is_given_only_the_numbers_its_record_asks_for() {
        let mut head = Wave64::new();
        for vgpr in 0..3 {
            head.set_vgpr(vgpr, 9, 0xdead);
        }
        let given = |thread_numbers, group_numbers| {
            let form = GroupForm {
                wave: Wave::Wave64,
                threads: [8, 8, 1],
                thread_numbers,
                group_numbers,
                vgprs: VGPRS,
            };
            let wave = launch_wave(&head, 4, [1, 2, 3], form, 0);
            let thread = [0, 1, 2].map(|v| wave.vgpr(v, 9));
            (thread, wave.sgprs[4..8].to_vec())
        };
        let (x, y, z) = (true, true, true);
        // Lane 9 is thread (1, 1, 0). A number not asked for leaves its
        // register alone, and takes no SGPR.
        assert_eq!(
            given(1, [x, false, false]),
            ([1, 0xdead, 0xdead], vec![1, 0, 0, 0])
        );
        assert_eq!(given(2, [x, y, false]), ([1, 1, 0xdead], vec![1, 2, 0, 0]));
        assert_eq!(given(3, [x, false, z]), ([1, 1, 0], vec![1, 3, 0, 0]));
        assert_eq!(given(3, [x, y, z]), ([1, 1, 0], vec![1, 2, 3, 0]));
    }

    #[test]
    fn a_group_of_one_dimension_keeps_its_lane_numbers_past_its_threads() {
        // Given y's and z's numbers too, which are 0.
        let form = GroupForm {
            thread_numbers: 3,
            ..17.into()
        };
        let wave = launch_wave(&Wave64::new(), 4, [0; 3], form, 0);
        for lane in 0..LANES {
            let numbers = [0, 1, 2].map(|v| wave.vgpr(v, lane) as usize);
            assert_eq!(numbers, [lane, 0, 0]);
        }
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
