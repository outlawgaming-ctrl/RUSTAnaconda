//! The LDS instructions in a wave holding an LDS, the reads, writes and
//! the or each with an encoding a group-shared program was seen to use,
//! and their refusals.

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
const ADD: Line = ("ds_add_u32 v8, v3 offset:12", &[0xd800000c, 0x00000308]);
const ADD_RTN: Line = (
    "ds_add_rtn_u32 v6, v8, v3 offset:12",
    &[0xd880000c, 0x06000308],
);
const ADD_RTN_OVER_ADDRESS: Line = ("ds_add_rtn_u32 v8, v8, v3", &[0xd8800000, 0x08000308]);
const GDS_ADD_RTN: Line = ("ds_add_rtn_u32 v6, v8, v3 gds", &[0xd8820000, 0x06000308]);
const WRXCHG_RTN: Line = ("ds_wrxchg_rtn_b32 v6, v8, v3", &[0xd8b40000, 0x06000308]);
const CMPST: Line = ("ds_cmpst_b32 v8, v3, v4", &[0xd8400000, 0x00040308]);
const CMPST_RTN: Line = ("ds_cmpst_rtn_b32 v6, v8, v3, v4", &[0xd8c00000, 0x06040308]);
/// Every other atomic at v8 with v3, without a return and with one to v6,
/// and what it runs.
const ATOMICS: [(Line, Line, Atomic); 9] = [
    (
        ("ds_add_u32 v8, v3", &[0xd8000000, 0x00000308]),
        ("ds_add_rtn_u32 v6, v8, v3", &[0xd8800000, 0x06000308]),
        Atomic::Add,
    ),
    (
        ("ds_sub_u32 v8, v3", &[0xd8040000, 0x00000308]),
        ("ds_sub_rtn_u32 v6, v8, v3", &[0xd8840000, 0x06000308]),
        Atomic::Sub,
    ),
    (
        ("ds_min_i32 v8, v3", &[0xd8140000, 0x00000308]),
        ("ds_min_rtn_i32 v6, v8, v3", &[0xd8940000, 0x06000308]),
        Atomic::Smin,
    ),
    (
        ("ds_min_u32 v8, v3", &[0xd81c0000, 0x00000308]),
        ("ds_min_rtn_u32 v6, v8, v3", &[0xd89c0000, 0x06000308]),
        Atomic::Umin,
    ),
    (
        ("ds_max_i32 v8, v3", &[0xd8180000, 0x00000308]),
        ("ds_max_rtn_i32 v6, v8, v3", &[0xd8980000, 0x06000308]),
        Atomic::Smax,
    ),
    (
        ("ds_max_u32 v8, v3", &[0xd8200000, 0x00000308]),
        ("ds_max_rtn_u32 v6, v8, v3", &[0xd8a00000, 0x06000308]),
        Atomic::Umax,
    ),
    (
        ("ds_and_b32 v8, v3", &[0xd8240000, 0x00000308]),
        ("ds_and_rtn_b32 v6, v8, v3", &[0xd8a40000, 0x06000308]),
        Atomic::And,
    ),
    (
        ("ds_or_b32 v8, v3", &[0xd8280000, 0x00000308]),
        ("ds_or_rtn_b32 v6, v8, v3", &[0xd8a80000, 0x06000308]),
        Atomic::Or,
    ),
    (
        ("ds_xor_b32 v8, v3", &[0xd82c0000, 0x00000308]),
        ("ds_xor_rtn_b32 v6, v8, v3", &[0xd8ac0000, 0x06000308]),
        Atomic::Xor,
    ),
];

const WRITE_WORD: Line = ("ds_write_b16 v8, v3 offset:6", &[0xd87c0006, 0x00000308]);
const WRITE_HIGH_WORD: Line = (
    "ds_write_b16_d16_hi v8, v3 offset:4",
    &[0xda840004, 0x00000308],
);
const READ_WORD: Line = ("ds_read_u16 v6, v8 offset:6", &[0xd8f00006, 0x06000008]);
const READ_INTO_HIGH_WORD: Line = (
    "ds_read_u16_d16_hi v6, v8 offset:6",
    &[0xda9c0006, 0x06000008],
);
const READ_WORD_OVER_ADDRESS: Line = ("ds_read_u16 v8, v8 offset:6", &[0xd8f00006, 0x08000008]);
const READ_WORDS: Line = ("ds_read_b32 v7, v8 offset:4", &[0xd8d80004, 0x07000008]);

/// An access of each form that runs in a group's wave.
const RUN: [Line; 15] = [
    WRITE_WORD,
    WRITE_HIGH_WORD,
    READ_WORD,
    READ_INTO_HIGH_WORD,
    WRITE_OFFSET,
    READ_OFFSET,
    WRITE2,
    READ2ST64,
    WRITE2ST64,
    OR,
    ADD,
    ADD_RTN,
    WRXCHG_RTN,
    CMPST,
    CMPST_RTN,
];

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
        assert_eq!(lds(&wave).written[at], BOTH_WORDS);
        assert_eq!(wave.vgpr(6, lane), DATA + lane as u32, "lane {lane}");
    }
    let written = lds(&wave).written.iter().filter(|w| **w != 0).count();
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
    written.written[0] = BOTH_WORDS;
    wave.lds = Some(written);
    assert_eq!(run(&mut wave, &[OR, READ]), Ok(3));
    assert_eq!(lds(&wave).dwords[0], u32::MAX);
    for lane in 0..LANES {
        assert_eq!(wave.vgpr(7, lane), u32::MAX, "lane {lane}");
    }
    assert_eq!(wave.lane_order_chosen, 0, "an or's lanes commute");
}

/// An LDS of [`DWORDS`] whose dword `i` a wave wrote `value(i)` to.
fn written(value: impl Fn(usize) -> u32) -> Option<Lds> {
    Some(Lds {
        dwords: (0..DWORDS).map(value).collect(),
        written: vec![BOTH_WORDS; DWORDS],
    })
}

#[test]
fn each_atomic_leaves_its_result_and_returns_the_dword_as_it_was() {
    // Each lane has a dword of its own; the values lie on both sides of
    // zero, where the signed and unsigned orders differ.
    let old = |lane: usize| [5, 0xffff_fff0, 0x8000_0000, 7][lane % 4];
    let data = |lane: usize| [0xffff_fffb, 3, 0x7fff_ffff, 7][lane / 4 % 4];
    for (plain, returning, atomic) in ATOMICS {
        for (line, returns) in [(plain, false), (returning, true)] {
            let mut wave = wave(|lane| 4 * lane as u32);
            wave.lds = written(old);
            for lane in 0..LANES {
                wave.set_vgpr(3, lane, data(lane));
                wave.set_vgpr(6, lane, 0x6666);
            }
            assert_eq!(run(&mut wave, &[line]), Ok(2), "{}", line.0);
            for lane in 0..LANES {
                let left = atomic.apply(old(lane), [data(lane), 0]);
                let case = format!("{} lane {lane}", line.0);
                assert_eq!(lds(&wave).dwords[lane], left, "{case}");
                let kept = if returns { old(lane) } else { 0x6666 };
                assert_eq!(wave.vgpr(6, lane), kept, "{case}");
            }
            assert_eq!(lds(&wave).dwords[LANES], old(LANES), "no other dword");
            assert_eq!(wave.lane_order_chosen, 0, "{}: no two met", line.0);
        }
    }
}

#[test]
fn a_returning_atomics_lanes_run_lowest_first_and_are_counted() {
    // Every lane at dword 3; lane 5 is inactive and adds nothing.
    let mut wave = wave(|_| 0);
    wave.exec &= !(1 << 5);
    wave.lds = written(|_| 100);
    for lane in 0..LANES {
        wave.set_vgpr(3, lane, 1 + lane as u32);
        wave.set_vgpr(6, lane, 0x6666);
    }
    assert_eq!(run(&mut wave, &[ADD_RTN]), Ok(2));
    let mut sum = 100;
    for lane in 0..LANES {
        if lane == 5 {
            assert_eq!(wave.vgpr(6, lane), 0x6666, "the inactive lane");
            continue;
        }
        assert_eq!(wave.vgpr(6, lane), sum, "lane {lane}");
        sum += 1 + lane as u32;
    }
    assert_eq!(lds(&wave).dwords[3], sum);
    assert_eq!(wave.lane_order_chosen, 1, "the order gave each its return");
    // Without a return the lanes commute, and nothing is counted.
    assert_eq!(run(&mut wave, &[ADD]), Ok(2));
    assert_eq!(wave.lane_order_chosen, 1);
}

#[test]
fn a_returning_atomic_may_return_over_its_own_address() {
    // Lane l adds at dword l and its return replaces its address.
    let mut wave = wave(|lane| 4 * lane as u32);
    wave.lds = written(|i| 0x1000 + 4 * i as u32);
    assert_eq!(run(&mut wave, &[ADD_RTN_OVER_ADDRESS]), Ok(2));
    for lane in 0..LANES {
        let old = 0x1000 + 4 * lane as u32;
        assert_eq!(wave.vgpr(8, lane), old, "lane {lane}");
        assert_eq!(lds(&wave).dwords[lane], old + DATA + lane as u32);
    }
}

#[test]
fn an_exchange_leaves_the_last_lanes_data_and_is_counted() {
    let mut wave = wave(|_| 0);
    wave.lds = written(|_| 9);
    assert_eq!(run(&mut wave, &[WRXCHG_RTN]), Ok(2));
    assert_eq!(wave.vgpr(6, 0), 9);
    for lane in 1..LANES {
        assert_eq!(wave.vgpr(6, lane), DATA + lane as u32 - 1, "lane {lane}");
    }
    assert_eq!(lds(&wave).dwords[0], DATA + LANES as u32 - 1);
    assert_eq!(wave.lane_order_chosen, 1);
}

#[test]
fn a_compare_store_compares_its_first_data_register_and_stores_its_second() {
    for (line, returns) in [(CMPST, false), (CMPST_RTN, true)] {
        // Two lanes a dword: v3, the compare value, holds the dword in the
        // even lane and what that lane stored in the odd one, but for
        // dword 1, which neither's equals.
        let mut wave = wave(|lane| 4 * (lane as u32 / 2));
        wave.lds = written(|i| 0x100 + i as u32);
        for lane in 0..LANES {
            let dword = lane as u32 / 2;
            let compare = match (dword, lane % 2) {
                (1, _) => 0xdead,
                (_, 0) => 0x100 + dword,
                _ => 0x200 + dword,
            };
            wave.set_vgpr(3, lane, compare);
            wave.set_vgpr(4, lane, 0x200 + 0x100 * (lane as u32 % 2) + dword);
        }
        assert_eq!(run(&mut wave, &[line]), Ok(2), "{}", line.0);
        for dword in 0..LANES / 2 {
            let number = dword as u32;
            let (first, second, left) = match dword {
                1 => (0x101, 0x101, 0x101),
                _ => (0x100 + number, 0x200 + number, 0x300 + number),
            };
            assert_eq!(lds(&wave).dwords[dword], left, "{} dword {dword}", line.0);
            if returns {
                assert_eq!(wave.vgpr(6, 2 * dword), first, "dword {dword}");
                assert_eq!(wave.vgpr(6, 2 * dword + 1), second, "dword {dword}");
            }
        }
        // With or without a return, the order decides what is stored.
        assert_eq!(wave.lane_order_chosen, 1, "{}", line.0);
    }
}

#[test]
fn an_atomic_on_a_dword_no_wave_wrote_changes_nothing() {
    for line in [ADD, ADD_RTN, CMPST_RTN] {
        let mut wave = wave(|lane| 4 * lane as u32);
        let mut lds_before = written(|_| 1).unwrap();
        lds_before.written[40] = 0;
        lds_before.written[43] = 0;
        wave.lds = Some(lds_before.clone());
        wave.set_vgpr(6, 0, 0x6666);
        assert_eq!(refusal(run(&mut wave, &[line])), UNWRITTEN, "{}", line.0);
        assert_eq!(lds(&wave), &lds_before, "{}", line.0);
        assert_eq!(wave.vgpr(6, 0), 0x6666, "{}", line.0);
    }
}

/// A wave whose lane `l` has dword `2l + 1` for its own, with the low word
/// of v3 and the high one different.
fn word_wave() -> Wave64 {
    let mut wave = wave(|lane| 8 * lane as u32);
    for lane in 0..LANES {
        wave.set_vgpr(3, lane, word_data(lane));
        wave.set_vgpr(6, lane, OLD);
    }
    wave
}

fn word_data(lane: usize) -> u32 {
    0xa000_5000 + 0x0001_0001 * lane as u32
}

/// What v6 of [`word_wave`] holds.
const OLD: u32 = 0x1234_9876;

#[test]
fn a_word_is_written_and_read_alone() {
    // The low word of v3 goes to the dword's high one, and its high word
    // to the low one.
    let (low, high) = (
        |lane| word_data(lane) & 0xffff,
        |lane| word_data(lane) >> 16,
    );
    for (read, register, want) in [
        (READ_WORD, 6, (|low, _| low) as fn(u32, u32) -> u32),
        (READ_INTO_HIGH_WORD, 6, |low, _| low << 16 | 0x9876),
        (READ_WORD_OVER_ADDRESS, 8, |low, _| low),
        (READ_WORDS, 7, |low, high| low << 16 | high),
    ] {
        let mut wave = word_wave();
        let ran = run(&mut wave, &[WRITE_WORD, WRITE_HIGH_WORD, read]);
        assert_eq!(ran, Ok(4), "{}", read.0);
        for lane in 0..LANES {
            let got = wave.vgpr(register, lane);
            assert_eq!(got, want(low(lane), high(lane)), "{} lane {lane}", read.0);
        }
        assert_eq!(wave.lane_order_chosen, 0, "no two lanes met");
    }
}

#[test]
fn a_read_of_a_word_no_wave_wrote_is_refused_though_the_other_was() {
    let after = |write, read| {
        let mut wave = word_wave();
        let ran = run(&mut wave, &[write, read]);
        ran.err().map(|e| refusal(Err(e)))
    };
    assert_eq!(after(WRITE_WORD, READ_WORD), None);
    assert_eq!(after(WRITE_HIGH_WORD, READ_WORD), Some(UNWRITTEN));
    for write in [WRITE_WORD, WRITE_HIGH_WORD] {
        assert_eq!(after(write, READ_WORDS), Some(UNWRITTEN), "{}", write.0);
    }
}

#[test]
fn lanes_meet_at_a_word_not_at_its_dword() {
    // A word each, two a dword.
    let mut apart = wave(|lane| 2 * lane as u32);
    assert_eq!(run(&mut apart, &[WRITE_WORD]), Ok(2));
    assert_eq!(apart.lane_order_chosen, 0);
    assert_eq!(lds(&apart).dwords[2], ((DATA + 2) << 16) | (DATA + 1));
    // All at one: the last lane's is left, and the order counted.
    let mut met = wave(|_| 0);
    assert_eq!(run(&mut met, &[WRITE_WORD]), Ok(2));
    assert_eq!(met.lane_order_chosen, 1);
    assert_eq!(lds(&met).dwords[1], (DATA + LANES as u32 - 1) << 16);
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
    let cases: [(u32, Line, Refusal); 8] = [
        // A word may lie at a multiple of 2, of which the last is its LDS's.
        (1, WRITE_WORD, UNALIGNED_WORD),
        (4 * DWORDS as u32 - 6, WRITE_WORD, PAST_SIZE),
        (u32::MAX - 1, WRITE_WORD, PAST_SIZE),
        (0, READ_INTO_HIGH_WORD, UNWRITTEN),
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
        // The lowering numbers them by this list.
        let inst = decoded(line);
        let access = Access::of(&inst, crate::base_name(inst.info.name)).unwrap();
        let listed = access.place_refusals();
        assert!(listed.contains(&why), "{}", line.0);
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
fn the_last_word_of_an_lds_is_written() {
    let mut wave = wave(|_| 4 * DWORDS as u32 - 8);
    assert_eq!(run(&mut wave, &[WRITE_WORD]), Ok(2));
    assert_eq!(lds(&wave).written[DWORDS - 1], 0b10);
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
    const GDS_WRITE_WORD: Line = ("ds_write_b16 v1, v0 gds", &[0xd87e0000, 0x00000001]);
    for line in [GDS_WRITE, GDS_WRITE_WORD, GDS_ADD_RTN] {
        let gds = Wave64::group_refusal(&decoded(line));
        assert_eq!(gds, Some(Refusal::Modifier("gds")), "{}", line.0);
    }
    for line in RUN {
        assert_eq!(Wave64::group_refusal(&decoded(line)), None, "{}", line.0);
    }
}

#[test]
fn the_other_narrow_accesses_stay_refused() {
    let others: [Line; 2] = [
        ("ds_read_i16 v6, v8", &[0xd8ec0000, 0x06000008]),
        ("ds_write_b8 v8, v3", &[0xd8780000, 0x00000308]),
    ];
    for line in others {
        let refused = Wave64::group_refusal(&decoded(line));
        assert_eq!(refused, Some(Refusal::Opcode), "{}", line.0);
    }
}

#[test]
fn outside_a_group_every_lds_access_stays_refused() {
    for line in RUN {
        let inst = decoded(line);
        assert_eq!(Wave64::writable_refusal(&inst), Some(Refusal::Opcode));
        assert_eq!(Wave64::refusal(&inst), Some(Refusal::Opcode));
        let mut wave = wave(|_| 0);
        wave.lds = None;
        assert_eq!(refusal(run(&mut wave, &[line])), Refusal::Opcode);
    }
}
