//! The seven LDS instructions in a wave holding an LDS, each with an
//! encoding a group-shared program was seen to use, and their refusals.

use super::*;
use crate::tests::{decoded, program, refusal, Line, ENDPGM, STEP_LIMIT};
use crate::Error;

/// Dwords of the LDS the tests give a wave.
const DWORDS: usize = 1024;
/// What v3 holds in lane `l`: `DATA + l`.
const DATA: u32 = 0x5000;

const WRITE_OFFSET: Line = ("ds_write_b32 v8, v3 offset:12", &[0xd834000c, 0x00000308]);
const READ_OFFSET: Line = ("ds_read_b32 v6, v8 offset:12", &[0xd8d8000c, 0x06000008]);
const WRITE2: Line = (
    "ds_write2_b32 v8, v1, v2 offset0:1 offset1:2",
    &[0xd8380201, 0x00020108],
);
/// Reads into the address register and the one after it.
const READ2_OVER_ADDRESS: Line = (
    "ds_read2_b32 v[0:1], v0 offset0:1 offset1:2",
    &[0xd8dc0201, 0x00000000],
);
const WRITE2ST64: Line = (
    "ds_write2st64_b32 v5, v11, v16 offset1:3",
    &[0xd83c0300, 0x00100b05],
);
const READ2ST64: Line = (
    "ds_read2st64_b32 v[20:21], v5 offset1:3",
    &[0xd8e00300, 0x14000005],
);
const OR: Line = ("ds_or_b32 v7, v8", &[0xd8280000, 0x00000807]);
const READ: Line = ("ds_read_b32 v7, v7", &[0xd8d80000, 0x07000007]);
const SAME_OFFSET_WRITE2: Line = (
    "ds_write2_b32 v8, v1, v2 offset0:1 offset1:1",
    &[0xd8380101, 0x00020108],
);
const GDS_WRITE: Line = ("ds_write_b32 v8, v3 gds", &[0xd8360000, 0x00000308]);

/// A wave of every lane active holding an LDS of [`DWORDS`], none
/// written: v3 of lane `l` holds `DATA + l`, v8 `address(l)`.
fn wave(address: impl Fn(usize) -> u32) -> Wave64 {
    let mut wave = Wave64::new();
    wave.exec = u64::MAX;
    wave.writable = true;
    wave.lds = Some(Lds::new(DWORDS));
    for lane in 0..LANES {
        wave.set_vgpr(3, lane, DATA + lane as u32);
        wave.set_vgpr(8, lane, address(lane));
    }
    wave
}

fn run(wave: &mut Wave64, lines: &[Line]) -> Result<u64, Error> {
    let mut lines = lines.to_vec();
    lines.push(ENDPGM);
    wave.run(&program(&lines), STEP_LIMIT)
}

fn lds(wave: &Wave64) -> &Lds {
    wave.lds.as_ref().unwrap()
}

#[test]
fn a_write_then_a_read_at_an_offset_moves_each_lanes_dword() {
    let mut wave = wave(|lane| 4 * lane as u32 + 64);
    assert_eq!(run(&mut wave, &[WRITE_OFFSET, READ_OFFSET]), Ok(3));
    for lane in 0..LANES {
        let at = (4 * lane + 64 + 12) / 4;
        assert_eq!(lds(&wave).dwords[at], DATA + lane as u32, "lane {lane}");
        assert!(lds(&wave).written[at]);
        assert_eq!(wave.vgpr(6, lane), DATA + lane as u32, "lane {lane}");
    }
    let written = lds(&wave).written.iter().filter(|w| **w).count();
    assert_eq!(written, LANES, "one dword a lane");
    assert_eq!(wave.lane_order_chosen, 0, "no two lanes met");
}

#[test]
fn a_two_address_read_reads_every_lane_before_it_writes_the_address_register() {
    let mut wave = wave(|lane| 16 * lane as u32);
    for lane in 0..LANES {
        wave.set_vgpr(1, lane, 0x100 + lane as u32);
        wave.set_vgpr(2, lane, 0x200 + lane as u32);
        // Lane l reads dwords 4l + 1 and 4l + 2: lane l + 1's address
        // would read others, were it written first.
        wave.set_vgpr(0, lane, 16 * lane as u32);
    }
    assert_eq!(run(&mut wave, &[WRITE2, READ2_OVER_ADDRESS]), Ok(3));
    for lane in 0..LANES {
        assert_eq!(lds(&wave).dwords[4 * lane + 1], 0x100 + lane as u32);
        assert_eq!(lds(&wave).dwords[4 * lane + 2], 0x200 + lane as u32);
        assert_eq!(wave.vgpr(0, lane), 0x100 + lane as u32, "v0 lane {lane}");
        assert_eq!(wave.vgpr(1, lane), 0x200 + lane as u32, "v1 lane {lane}");
    }
}

#[test]
fn an_st64_form_scales_its_offsets_by_64_dwords() {
    let mut wave = wave(|_| 0);
    for lane in 0..LANES {
        wave.set_vgpr(5, lane, 4 * lane as u32);
        wave.set_vgpr(11, lane, 0x1100 + lane as u32);
        wave.set_vgpr(16, lane, 0x1600 + lane as u32);
    }
    assert_eq!(run(&mut wave, &[WRITE2ST64, READ2ST64]), Ok(3));
    for lane in 0..LANES {
        // offset0 0, offset1 3: 3 * 64 dwords on.
        assert_eq!(lds(&wave).dwords[lane], 0x1100 + lane as u32);
        assert_eq!(lds(&wave).dwords[lane + 3 * 64], 0x1600 + lane as u32);
        assert_eq!(wave.vgpr(20, lane), 0x1100 + lane as u32);
        assert_eq!(wave.vgpr(21, lane), 0x1600 + lane as u32);
    }
}

#[test]
fn an_or_from_every_lane_leaves_the_union_and_a_read_returns_it() {
    let mut wave = wave(|lane| 1 << (lane % 32));
    for lane in 0..LANES {
        wave.set_vgpr(7, lane, 0);
    }
    let mut written = Lds::new(DWORDS);
    written.dwords[0] = 0x8000_0000;
    written.written[0] = true;
    wave.lds = Some(written);
    assert_eq!(run(&mut wave, &[OR, READ]), Ok(3));
    assert_eq!(lds(&wave).dwords[0], u32::MAX);
    for lane in 0..LANES {
        assert_eq!(wave.vgpr(7, lane), u32::MAX, "lane {lane}");
    }
    assert_eq!(wave.lane_order_chosen, 0, "an or's lanes commute");
}

#[test]
fn two_lanes_writing_one_dword_write_in_lane_order_and_are_counted() {
    let mut wave = wave(|_| 0);
    assert_eq!(run(&mut wave, &[WRITE_OFFSET]), Ok(2));
    assert_eq!(
        lds(&wave).dwords[3],
        DATA + LANES as u32 - 1,
        "the last lane"
    );
    assert_eq!(wave.lane_order_chosen, 1);
}

#[test]
fn each_place_refusal_stops_the_wave_and_changes_nothing() {
    let cases: [(u32, Line, Refusal); 4] = [
        (2, WRITE_OFFSET, UNALIGNED),
        (4 * DWORDS as u32 - 12, WRITE_OFFSET, PAST_SIZE),
        // The sum is past the size, not wrapped to dword 2.
        (u32::MAX - 3, WRITE_OFFSET, PAST_SIZE),
        (0, READ_OFFSET, UNWRITTEN),
    ];
    for (address, line, why) in cases {
        // The lowest lane is in place; lane 5 is the one refused.
        let mut wave = wave(|lane| if lane == 5 { address } else { 0 });
        let before = (wave.vgpr(6, 0), lds(&wave).clone());
        assert_eq!(refusal(run(&mut wave, &[line])), why, "{address:#x}");
        assert_eq!(
            (wave.vgpr(6, 0), lds(&wave).clone()),
            before,
            "{address:#x}"
        );
    }
    // Unaligned comes before past the size.
    let mut wave = wave(|_| 4 * DWORDS as u32 + 2);
    assert_eq!(refusal(run(&mut wave, &[WRITE_OFFSET])), UNALIGNED);
}

#[test]
fn an_inactive_lane_is_not_placed() {
    let mut wave = wave(|lane| if lane == 5 { 2 } else { 0 });
    wave.exec &= !(1 << 5);
    assert_eq!(run(&mut wave, &[WRITE_OFFSET]), Ok(2));
}

#[test]
fn a_write2_of_equal_offsets_and_gds_are_refused_whatever_the_wave_holds() {
    let same = decoded(SAME_OFFSET_WRITE2);
    assert_eq!(Wave64::group_refusal(&same), Some(SAME_OFFSETS));
    let gds = decoded(GDS_WRITE);
    assert_eq!(Wave64::group_refusal(&gds), Some(Refusal::Modifier("gds")));
    for line in [WRITE_OFFSET, READ_OFFSET, WRITE2, READ2ST64, WRITE2ST64, OR] {
        assert_eq!(Wave64::group_refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn outside_a_group_every_lds_access_stays_refused() {
    for line in [WRITE_OFFSET, READ_OFFSET, WRITE2, READ2ST64, WRITE2ST64, OR] {
        let inst = decoded(line);
        assert_eq!(Wave64::writable_refusal(&inst), Some(Refusal::Opcode));
        assert_eq!(Wave64::refusal(&inst), Some(Refusal::Opcode));
        let mut wave = wave(|_| 0);
        wave.lds = None;
        assert_eq!(refusal(run(&mut wave, &[line])), Refusal::Opcode);
    }
}
