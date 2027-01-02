//! A compute group of one or more waves that share an LDS and wait for
//! each other at `s_barrier` (docs/shader-draw-form.md §12.4 step 35).
//!
//! The waves run in turn, from barrier to barrier: each wave still
//! running, in ascending order, runs until it ends, stops or has run an
//! `s_barrier`; once each has, the waves at a barrier go on, and so on
//! until none is left running. A wave that ended or stopped is not
//! waited for. This is one schedule the console may take, so a program
//! whose waves race between barriers gives one of its results; the
//! lowered compute entry runs the same schedule, so the two agree bit for
//! bit even then. The step limit counts each wave's own instructions.

use crate::compute::{launch_wave, GroupForm};
use crate::lds::Lds;
use crate::{jump, Error, Resume, Wave64};

/// A compute group: its waves, and its LDS between their turns.
#[derive(Clone)]
pub struct Group {
    /// The waves, in the order of the threads they hold
    /// ([`launch_wave`]).
    pub waves: Vec<Wave64>,
    /// The LDS the waves share.
    pub lds: Lds,
}

impl Group {
    /// Group `group`, its numbers in x, y and z, of the form `form`, as
    /// the host launches it: each of its waves as [`launch_wave`] launches
    /// it from `head`, given the group's numbers from `s[group_sgpr]`, and
    /// an LDS of `lds_dwords` dwords, none written.
    ///
    /// Panics when a group has no threads or a group's number is given
    /// past the SGPRs.
    pub fn launch(
        head: &Wave64,
        group_sgpr: usize,
        group: [u32; 3],
        form: GroupForm,
        lds_dwords: usize,
    ) -> Group {
        assert!(form.threads_in_all() > 0, "a group of no threads");
        Group {
            waves: (0..form.waves())
                .map(|wave| launch_wave(head, group_sgpr, group, form, wave))
                .collect(),
            lds: Lds::new(lds_dwords),
        }
    }

    /// Runs `program`, one code run with no callees, in every wave of the
    /// group from its first dword, and gives how each wave's run ended,
    /// as [`Wave64::run`] gives it: the instructions it ran, or why it
    /// stopped.
    ///
    /// The waves share the first wave's memory and images as they share the
    /// LDS: each turn sees every write made before it, and each wave holds
    /// both as the run left them.
    pub fn run(&mut self, program: &[u32], step_limit: u64) -> Vec<Result<u64, Error>> {
        let code = jump::Code::main(program);
        let mut runs: Vec<Resume> = self.waves.iter().map(|_| Resume::new(&code)).collect();
        let mut ended: Vec<Option<Result<u64, Error>>> = vec![None; self.waves.len()];
        let mut memory = std::mem::take(&mut self.waves[0].memory);
        let mut images = std::mem::take(&mut self.waves[0].images);
        loop {
            let mut waiting = false;
            for ((wave, run), ended) in self.waves.iter_mut().zip(&mut runs).zip(&mut ended) {
                if ended.is_some() {
                    continue;
                }
                wave.lds = Some(std::mem::take(&mut self.lds));
                std::mem::swap(&mut wave.memory, &mut memory);
                std::mem::swap(&mut wave.images, &mut images);
                let turn = wave.run_to_barrier(&code, run, step_limit);
                std::mem::swap(&mut wave.memory, &mut memory);
                std::mem::swap(&mut wave.images, &mut images);
                self.lds = wave.lds.take().expect("the group's LDS, kept by its wave");
                match turn {
                    Ok(None) => waiting = true,
                    Ok(Some(steps)) => *ended = Some(Ok(steps)),
                    Err(error) => *ended = Some(Err(error)),
                }
            }
            if !waiting {
                for wave in &mut self.waves {
                    wave.memory = memory.clone();
                    wave.images = images.clone();
                }
                return ended.into_iter().flatten().collect();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lds::UNWRITTEN;
    use crate::tests::{program, Line, ENDPGM, STEP_LIMIT};
    use crate::{Wave64, LANES};
    use anaconda_rdna::Wave;

    /// The SGPR the groups take their number in.
    const GROUP_SGPR: usize = 4;
    /// Dwords of the groups' LDS.
    const LDS_DWORDS: usize = 256;

    const BARRIER: Line = ("s_barrier", &[0xbf8a0000]);
    const ADDRESS: Line = ("v_lshlrev_b32_e32 v1, 2, v0", &[0x34020082]);
    const WRITE_THREAD: Line = ("ds_write_b32 v1, v0", &[0xd8340000, 0x00000001]);
    /// The address of thread `t ^ 64`'s dword: the other wave's lane.
    const PARTNER: Line = ("v_xor_b32_e32 v2, 0x100, v1", &[0x3a0402ff, 0x00000100]);
    const READ_PARTNER: Line = ("ds_read_b32 v3, v2", &[0xd8d80000, 0x03000002]);

    /// Each thread writes its number to its dword, waits, and reads its
    /// partner's in the other wave.
    fn exchange(barrier: bool) -> Vec<u32> {
        let mut lines = vec![ADDRESS, WRITE_THREAD];
        lines.extend(barrier.then_some(BARRIER));
        lines.extend([PARTNER, READ_PARTNER, ENDPGM]);
        program(&lines)
    }

    /// Every lane writes 0 to dword 0, waits, ors in bit `t >> 4`,
    /// waits, and reads dword 0 into v7.
    fn flags(second_barrier: bool) -> Vec<u32> {
        let mut lines: Vec<Line> = vec![
            ("v_mov_b32_e32 v4, 0", &[0x7e080280]),
            ("v_mov_b32_e32 v6, 1", &[0x7e0c0281]),
            ("ds_write_b32 v4, v4", &[0xd8340000, 0x00000404]),
            BARRIER,
            ("v_lshrrev_b32_e32 v9, 4, v0", &[0x2c120084]),
            ("v_lshlrev_b32_e32 v5, v9, v6", &[0x340a0d09]),
            ("ds_or_b32 v4, v5", &[0xd8280000, 0x00000504]),
        ];
        lines.extend(second_barrier.then_some(BARRIER));
        lines.extend([
            ("ds_read_b32 v7, v4", &[0xd8d80000, 0x07000004][..]),
            ENDPGM,
        ]);
        program(&lines)
    }

    /// Wave 0 waits at a barrier then writes v1; every other wave
    /// branches to `last` first: wave `w` reads `64 * w` into s0.
    fn first_wave_waits(last: Line) -> Vec<u32> {
        program(&[
            ("v_readfirstlane_b32 s0, v0", &[0x7e000500]),
            ("s_cmp_eq_u32 s0, 0", &[0xbf068000]),
            ("s_cbranch_scc0 2", &[0xbf840002]),
            BARRIER,
            ("v_mov_b32_e32 v1, 1", &[0x7e020281]),
            last,
            ENDPGM,
        ])
    }

    fn launched(threads: usize) -> Group {
        Group::launch(
            &Wave64::new(),
            GROUP_SGPR,
            [7, 0, 0],
            threads.into(),
            LDS_DWORDS,
        )
    }

    #[test]
    fn a_groups_waves_are_launched_with_their_threads() {
        let group = launched(130);
        assert_eq!(group.waves.len(), 3);
        let execs: Vec<u64> = group.waves.iter().map(|w| w.exec).collect();
        assert_eq!(execs, [u64::MAX, u64::MAX, 0b11]);
        for (w, wave) in group.waves.iter().enumerate() {
            assert_eq!(wave.sgprs[GROUP_SGPR], 7);
            assert!(wave.writable && wave.lds.is_none());
            for lane in 0..LANES {
                assert_eq!(wave.vgpr(0, lane), (64 * w + lane) as u32);
            }
        }
        assert_eq!(group.lds, Lds::new(LDS_DWORDS));
    }

    #[test]
    fn a_wave_reads_what_the_other_wrote_before_the_barrier() {
        let mut group = launched(128);
        let ended = group.run(&exchange(true), STEP_LIMIT);
        assert_eq!(ended, [Ok(6), Ok(6)]);
        for (w, wave) in group.waves.iter().enumerate() {
            for lane in 0..LANES {
                let thread = 64 * w + lane;
                assert_eq!(wave.vgpr(3, lane), (thread ^ 64) as u32, "thread {thread}");
            }
        }
        // Without the barrier wave 0 reads before wave 1 has written.
        let mut group = launched(128);
        let ended = group.run(&exchange(false), STEP_LIMIT);
        assert!(
            matches!(&ended[0], Err(Error::Refused { refusal, .. }) if refusal == &UNWRITTEN),
            "{ended:?}"
        );
        assert_eq!(ended[1], Ok(5), "wave 0 had written");
    }

    #[test]
    fn a_group_of_four_waves_of_32_lanes_shares_its_lds_across_a_barrier() {
        let form = GroupForm {
            wave: Wave::Wave32,
            ..128.into()
        };
        let launched = || Group::launch(&Wave64::new(), GROUP_SGPR, [7, 0, 0], form, LDS_DWORDS);
        let mut group = launched();
        // A thread's partner is two waves on or back.
        let ended = group.run(&exchange(true), STEP_LIMIT);
        assert_eq!(ended, vec![Ok(6); 4]);
        for (w, wave) in group.waves.iter().enumerate() {
            for lane in 0..32 {
                let thread = 32 * w + lane;
                assert_eq!(wave.vgpr(3, lane), (thread ^ 64) as u32, "thread {thread}");
            }
        }
        let ended = launched().run(&exchange(false), STEP_LIMIT);
        for (w, ended) in ended.iter().enumerate() {
            let unwritten =
                matches!(ended, Err(Error::Refused { refusal, .. }) if refusal == &UNWRITTEN);
            assert_eq!(unwritten, w < 2, "wave {w}: {ended:?}");
        }
    }

    /// What this proves (§12.4 step 133): the most waves a group has all
    /// wait for each other, and each reads what another wrote.
    #[test]
    fn a_group_of_1024_threads_shares_its_lds_across_a_barrier() {
        for (size, waves) in [(Wave::Wave64, 16), (Wave::Wave32, 32)] {
            let form = GroupForm {
                wave: size,
                ..1024.into()
            };
            let mut group = Group::launch(&Wave64::new(), GROUP_SGPR, [7, 0, 0], form, 1024);
            let ended = group.run(&exchange(true), STEP_LIMIT);
            assert_eq!(ended, vec![Ok(6); waves]);
            for (w, wave) in group.waves.iter().enumerate() {
                for lane in 0..size.lanes() {
                    let thread = size.lanes() * w + lane;
                    assert_eq!(wave.vgpr(3, lane), (thread ^ 64) as u32, "thread {thread}");
                }
            }
        }
    }

    #[test]
    fn every_thread_ors_a_flag_and_after_the_barrier_reads_the_union() {
        // 72 threads: a partial last wave of 8, which alone sets bit 4.
        let mut group = launched(72);
        assert_eq!(group.run(&flags(true), STEP_LIMIT), [Ok(10), Ok(10)]);
        for wave in &group.waves {
            for lane in 0..LANES {
                if wave.exec >> lane & 1 == 1 {
                    assert_eq!(wave.vgpr(7, lane), 0x1f, "lane {lane}");
                }
            }
            // Every lane wrote dword 0.
            assert_eq!(wave.lane_order_chosen, 1);
        }
        // Without the second barrier wave 0 reads before wave 1 ors.
        let mut group = launched(72);
        assert_eq!(group.run(&flags(false), STEP_LIMIT), [Ok(9), Ok(9)]);
        assert_eq!(group.waves[0].vgpr(7, 0), 0xf);
        assert_eq!(group.waves[1].vgpr(7, 0), 0x1f);
    }

    #[test]
    fn a_single_wave_group_runs_its_barriers_as_the_wave_alone_does() {
        let mut group = launched(64);
        assert_eq!(group.run(&flags(true), STEP_LIMIT), [Ok(10)]);
        assert_eq!(group.waves[0].vgpr(7, 63), 0xf);
        let mut alone = launched(64).waves.remove(0);
        alone.lds = Some(Lds::new(LDS_DWORDS));
        assert_eq!(alone.run(&flags(true), STEP_LIMIT), Ok(10));
        assert_eq!(alone.vgpr(7, 63), 0xf);
    }

    #[test]
    fn a_wave_that_ends_or_stops_is_not_waited_for() {
        let mut ending = launched(128);
        let ended = ending.run(&first_wave_waits(("s_nop 0", &[0xbf800000])), STEP_LIMIT);
        assert_eq!(ended, [Ok(7), Ok(5)]);
        assert_eq!(ending.waves[0].vgpr(1, 0), 1);
        assert_eq!(ending.waves[1].vgpr(1, 0), 0, "wave 1 branched past it");
        // v_frexp_mant_f16 is refused whatever the wave holds: wave 1 stops there
        // while wave 0 waits, which then runs on past the barrier to it.
        let mut stopping = launched(128);
        let refused: Line = ("v_frexp_mant_f16_e32 v0, v1", &[0x7e00b301]);
        let ended = stopping.run(&first_wave_waits(refused), STEP_LIMIT);
        for (w, ended) in ended.iter().enumerate() {
            assert!(
                matches!(ended, Err(Error::Refused { offset: 5, .. })),
                "wave {w}: {ended:?}"
            );
        }
        assert_eq!(stopping.waves[0].vgpr(1, 0), 1);
    }

    #[test]
    fn a_wave_loads_the_texel_the_other_stored_before_the_barrier() {
        use crate::image::{Image, Texture, FORMAT_8_8_8_8_UNORM, IMG_2D, SEL_X};
        const ONE: u32 = 1.0f32.to_bits();
        // Texel (w, 0) is wave w's; each then loads the other's.
        let program = program(&[
            ("v_lshrrev_b32_e32 v4, 6, v0", &[0x2c080086]),
            ("v_mov_b32_e32 v5, 0", &[0x7e0a0280]),
            ("v_mov_b32_e32 v3, 1.0", &[0x7e0602f2]),
            (
                "image_store v3, v[4:5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
                &[0xf0201108, 0x00020304],
            ),
            BARRIER,
            ("v_xor_b32_e32 v4, 1, v4", &[0x3a080881]),
            (
                "image_load v3, v[4:5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
                &[0xf0001108, 0x00020304],
            ),
            ENDPGM,
        ]);
        let t = Texture {
            base: 0x1000,
            format: FORMAT_8_8_8_8_UNORM,
            width: 2,
            height: 1,
            depth: 1,
            base_layer: 0,
            dst_sel: [0, 1, 2, 3].map(|c| SEL_X + c),
            base_level: 0,
            last_level: 0,
            sw_mode: 0,
            kind: IMG_2D,
        }
        .words();
        let mut head = Wave64::new();
        head.sgprs[8..16].copy_from_slice(&t);
        head.images = vec![Image {
            t,
            width: 2,
            height: 1,
            depth: 1,
            texels: vec![[0; 4]; 2].into(),
        }];
        // Or of waves 2w and 2w + 1, of 32 lanes.
        for wave in [Wave::Wave64, Wave::Wave32] {
            let form = GroupForm { wave, ..128.into() };
            let mut group = Group::launch(&head, GROUP_SGPR, [0; 3], form, LDS_DWORDS);
            assert_eq!(group.run(&program, STEP_LIMIT), vec![Ok(8); form.waves()]);
            for wave in &group.waves {
                assert_eq!(wave.vgpr(3, 0), ONE);
                let left = &wave.images[0].texels;
                assert_eq!(left[..], [[ONE, 0, 0, 0]; 2], "both stores are kept");
            }
        }
    }

    #[test]
    fn a_wave_loads_what_the_other_stored_before_the_barrier() {
        use crate::memory::{Memory, RAW_BOUNDED};
        const DWORDS: u32 = 128;
        let mut head = Wave64::new();
        head.sgprs[..4].copy_from_slice(&[0, 0, DWORDS * 4, RAW_BOUNDED]);
        head.memory = Memory {
            base: 0,
            dwords: vec![0; DWORDS as usize],
        };
        let program = program(&[
            ADDRESS,
            (
                "buffer_store_dword v0, v1, s[0:3], 0 offen",
                &[0xe0701000, 0x80000001],
            ),
            BARRIER,
            PARTNER,
            (
                "buffer_load_dword v3, v2, s[0:3], 0 offen",
                &[0xe0301000, 0x80000302],
            ),
            ENDPGM,
        ]);
        let mut group = Group::launch(&head, GROUP_SGPR, [0; 3], 128.into(), LDS_DWORDS);
        assert_eq!(group.run(&program, STEP_LIMIT), [Ok(6), Ok(6)]);
        for (w, wave) in group.waves.iter().enumerate() {
            assert_eq!(wave.memory.dwords, (0..DWORDS).collect::<Vec<_>>());
            for lane in 0..LANES {
                let thread = 64 * w + lane;
                assert_eq!(wave.vgpr(3, lane), (thread ^ 64) as u32, "thread {thread}");
            }
        }
    }

    #[test]
    fn the_step_limit_counts_each_waves_own_instructions() {
        let mut group = launched(128);
        let ended = group.run(&first_wave_waits(("s_nop 0", &[0xbf800000])), 6);
        assert!(
            matches!(
                &ended[0],
                Err(Error::StepLimit {
                    offset: 6,
                    limit: 6
                })
            ),
            "{ended:?}"
        );
        assert_eq!(ended[1], Ok(5));
    }
}
