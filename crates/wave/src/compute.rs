//! A compute dispatch's wave as the host launches it (compute replay plan
//! C2, section 2.3).
//!
//! A group is one wave of [`GROUP_THREADS`] threads: thread `t` of the
//! group is lane `t`. The wave is given writable memory
//! ([`Wave64::writable`]), so it runs stores and atomics ([`store`]) and
//! refuses `s_barrier` and LDS, which a group of one wave never needs.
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

/// Threads in a group: one wave's lanes.
// shortcut: groups of one wave of one dimension; a group of more threads,
// or of two or three dimensions, is refused by name where the dispatch is
// decoded (plan step C3) until a program that needs it is seen.
pub const GROUP_THREADS: usize = LANES;
/// The VGPR that holds each lane's thread number in its group.
pub const THREAD_VGPR: u8 = 0;
/// EXEC at launch: every lane.
pub const LAUNCH_EXEC: u64 = u64::MAX;

/// The wave of group `group`, as the host launches it: `head`'s
/// registers, the group's number in `s[group_sgpr]`, EXEC
/// [`LAUNCH_EXEC`], [`THREAD_VGPR`] of lane `l` set to `l`, and its memory
/// writable.
///
/// Panics when `group_sgpr` is not an SGPR.
pub fn launch(head: &Wave64, group_sgpr: usize, group: u32) -> Wave64 {
    assert!(group_sgpr < SGPRS, "s{group_sgpr} is not an SGPR");
    let mut launched = head.clone();
    launched.writable = true;
    launched.exec = LAUNCH_EXEC;
    launched.sgprs[group_sgpr] = group;
    for lane in 0..LANES {
        launched.set_vgpr(THREAD_VGPR, lane, lane as u32);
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
        let wave = launch(&head, 4, 7);
        assert!(wave.writable);
        assert_eq!(wave.exec, LAUNCH_EXEC);
        assert_eq!(wave.sgprs[3], 0x33, "the head's registers kept");
        assert_eq!(wave.sgprs[4], 7, "the group's number");
        for lane in 0..LANES {
            assert_eq!(wave.vgpr(THREAD_VGPR, lane), lane as u32);
        }
    }

    #[test]
    #[should_panic(expected = "not an SGPR")]
    fn a_group_number_past_the_sgprs_panics() {
        launch(&Wave64::new(), SGPRS, 0);
    }
}
