//! Programs here are hand-assembled from the encodings' field tables
//! (`anaconda_rdna::layout`); `each_word_is_the_instruction_meant` checks
//! the text every word decodes to.

use super::*;
use crate::emit::{reach, Emitter};
use crate::{survey, Count};
use anaconda_rdna::{decode_wave, Wave};

/// `s_endpgm`.
const ENDPGM: &[u32] = &[0xbf81_0000];
/// `s_nop 0`.
const NOP: &[u32] = &[0xbf80_0000];
/// `s_cbranch_scc1 1`: past the one-dword instruction after it.
const SKIP_ONE: &[u32] = &[0xbf85_0001];
/// `s_cbranch_scc1 2`: past the two dwords after it.
const SKIP_TWO: &[u32] = &[0xbf85_0002];
/// `s_mov_b64 s[20:21], s[2:3]`.
const COPY_PAIR: &[u32] = &[0xbe94_0402];
/// `s_mov_b32 s9, 0`.
const ZERO_S9: &[u32] = &[0xbe89_0380];
/// `s_mov_b32 s3, s9`.
const S9_TO_S3: &[u32] = &[0xbe83_0309];
/// `s_add_u32 s2, s2, 16`.
const ADD: &[u32] = &[0x8002_9002];
/// `s_addc_u32 s2, s2, 16`: it adds SCC.
const ADD_CARRY: &[u32] = &[0x8202_9002];
/// `s_cselect_b32 s2, s2, s3`.
const SELECT: &[u32] = &[0x8502_0302];
/// `s_cmov_b32 s2, s3`.
const CONDITIONAL_COPY: &[u32] = &[0xbe82_0503];
/// `s_cmp_eq_u32 s2, 0`.
const COMPARE: &[u32] = &[0xbf06_8002];
/// `s_cmpk_eq_u32 s2, 0x0`: it reads s2 and writes SCC only.
const COMPARE_CONSTANT_S2: &[u32] = &[0xb482_0000];
/// `s_addk_i32 s30, 0x4`: it reads s30 too.
const ADD_CONSTANT_LINK: &[u32] = &[0xb79e_0004];
/// `s_add_u32 s0, s0, 1`.
const COUNT_S0: &[u32] = &[0x8000_8100];
/// `s_cmp_lg_u32 s0, 8`.
const COMPARE_S0: &[u32] = &[0xbf07_8800];
/// `s_cbranch_scc1 65533`: back three dwords before the next (-3).
const BACK_THREE: &[u32] = &[0xbf85_fffd];
/// `s_cbranch_scc1 65531`: back five (-5).
const BACK_FIVE: &[u32] = &[0xbf85_fffb];
/// `s_movk_i32 s2, 0x10`.
const CONSTANT_S2: &[u32] = &[0xb002_0010];
/// `s_getpc_b64 s[2:3]`.
const GET_PC: &[u32] = &[0xbe82_1f00];
/// `s_movreld_b32 s2, s0`.
const INDEXED: &[u32] = &[0xbe82_3000];
/// `s_and_saveexec_b64 s[2:3], vcc`.
const SAVE_EXEC: &[u32] = &[0xbe82_246a];
/// `s_and_saveexec_b64 s[4:5], vcc`: it sets SCC from EXEC.
const SAVE_EXEC_4: &[u32] = &[0xbe84_246a];
/// `s_branch 1`.
const JUMP_ONE: &[u32] = &[0xbf82_0001];
/// `v_readfirstlane_b32 s2, v0`.
const FIRST_LANE: &[u32] = &[0x7e04_0500];
/// `v_readfirstlane_b32 s9, v0`.
const FIRST_LANE_S9: &[u32] = &[0x7e12_0500];
/// `v_mov_b32_e32 v1, s8`.
const VECTOR_COPY: &[u32] = &[0x7e02_0208];
/// `v_add_f32_e32 v1, s8, v1`: it rounds.
const FLOAT_ADD: &[u32] = &[0x0602_0208];
/// `s_load_dwordx2 s[2:3], s[2:3], null`: offset 0, no offset register.
const POINTER: &[u32] = &[0xf404_0081, 0xfa00_0000];
/// `s_load_dwordx2 s[2:3], s[2:3], s9`: an offset register.
const POINTER_OFFSET_S9: &[u32] = &[0xf404_0081, 0x1200_0000];
/// `s_load_dwordx8 s[8:15], s[20:21], null`.
const LOAD_8: &[u32] = &[0xf40c_020a, 0xfa00_0000];
/// `s_load_dwordx4 s[16:19], s[20:21], 0x20`.
const LOAD_4: &[u32] = &[0xf408_040a, 0xfa00_0020];
/// `s_load_dwordx16 s[8:23], s[2:3], null`.
const LOAD_16: &[u32] = &[0xf410_0201, 0xfa00_0000];
/// `s_load_dwordx4 s[4:7], s[2:3], 0x20`, its data register encoded as
/// s5, which no tuple of four starts on.
const LOAD_MISALIGNED: &[u32] = &[0xf408_0141, 0xfa00_0020];
/// `s_buffer_load_dword s24, s[16:19], null`.
const BUFFER_SCALAR: &[u32] = &[0xf420_0608, 0xfa00_0000];
/// `buffer_load_dword v1, v0, s[8:11], 0 offen`.
const BUFFER_VECTOR: &[u32] = &[0xe030_1000, 0x8002_0100];
/// `image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf` of a 2D
/// image.
const SAMPLE: &[u32] = &[0xf080_0f08, 0x0082_0004];
/// `buffer_store_dword v4, v1, s[8:11], 0 offen`.
const STORE: &[u32] = &[0xe070_1000, 0x8002_0401];
/// `s_mov_b64 s[8:9], s[12:13]`, and `s_mov_b32 s8, 0`.
const V_SHARP_MOVED: &[u32] = &[0xbe88_040c];
const ZERO_S8: &[u32] = &[0xbe88_0380];
/// `s_swappc_b64 s[30:31], s[2:3]`.
const CALL_LOADED: &[u32] = &[0xbe9e_2102];
/// `s_swappc_b64 s[30:31], s[8:9]`.
const CALL_LAUNCHED: &[u32] = &[0xbe9e_2108];
/// `s_call_b64 s[30:31], 1`.
const CALL_PLACE_1: &[u32] = &[0xbb1e_0001];
/// `s_call_b64 s[30:31], 2`.
const CALL_PLACE_2: &[u32] = &[0xbb1e_0002];
/// `s_setpc_b64 s[30:31]`.
const RETURN_30: &[u32] = &[0xbe80_201e];
/// `s_add_u32 s0, s30, 4`.
const ADD_LINK: &[u32] = &[0x8000_841e];
/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0xf0`.
const MODE_F0: &[u32] = &[0xba80_3801, 0x0000_00f0];
/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 1`.
const MODE_ROUND_1: &[u32] = &[0xba80_0801, 0x0000_0001];
/// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0`.
const MODE_WIDE: &[u32] = &[0xba80_4801, 0x0000_0000];
/// `s_setreg_imm32_b32 hwreg(HW_REG_TRAPSTS, 0, 8), 0`.
const TRAP_STATUS: &[u32] = &[0xba80_3803, 0x0000_0000];
/// `s_setreg_b32 hwreg(HW_REG_MODE, 0, 8), s0`.
const MODE_FROM_SGPR: &[u32] = &[0xb980_3801];
/// `s_round_mode 0x1`.
const ROUND_MODE: &[u32] = &[0xbfa4_0001];
/// `s_mov_b32 s2, vcc_lo`, `s_mov_b32 s2, m0` and `s_mov_b32 s2, exec_lo`.
const VCC_TO_S2: &[u32] = &[0xbe82_036a];
const M0_TO_S2: &[u32] = &[0xbe82_037c];
const EXEC_TO_S2: &[u32] = &[0xbe82_037e];
/// `s_bitset1_b32 s2, 4`.
const SET_BIT_S2: &[u32] = &[0xbe82_1d84];
/// `s_add_u32 s2, vcc_lo, s9` and `s_add_u32 s2, s9, vcc_lo`.
const VCC_AND_S9: &[u32] = &[0x8002_096a];
const S9_AND_VCC: &[u32] = &[0x8002_6a09];
/// `s_add_u32 s2, s2, s2`.
const DOUBLE: &[u32] = &[0x8002_0202];
/// `s_add_u32 s2, s2, s0`.
const ADD_S0: &[u32] = &[0x8002_0002];
/// `v_cmp_eq_u32_e64 s[2:3], v0, v1`.
const COMPARE_LANES: &[u32] = &[0xd4c2_0002, 0x0002_0300];

#[test]
fn each_word_is_the_instruction_meant() {
    for (words, text) in [
        (COPY_PAIR, "s_mov_b64 s[20:21], s[2:3]"),
        (ZERO_S9, "s_mov_b32 s9, 0"),
        (S9_TO_S3, "s_mov_b32 s3, s9"),
        (ADD, "s_add_u32 s2, s2, 16"),
        (ADD_CARRY, "s_addc_u32 s2, s2, 16"),
        (SELECT, "s_cselect_b32 s2, s2, s3"),
        (CONDITIONAL_COPY, "s_cmov_b32 s2, s3"),
        (COMPARE, "s_cmp_eq_u32 s2, 0"),
        (COMPARE_CONSTANT_S2, "s_cmpk_eq_u32 s2, 0x0"),
        (ADD_CONSTANT_LINK, "s_addk_i32 s30, 0x4"),
        (COUNT_S0, "s_add_u32 s0, s0, 1"),
        (COMPARE_S0, "s_cmp_lg_u32 s0, 8"),
        (BACK_THREE, "s_cbranch_scc1 65533"),
        (BACK_FIVE, "s_cbranch_scc1 65531"),
        (CONSTANT_S2, "s_movk_i32 s2, 0x10"),
        (GET_PC, "s_getpc_b64 s[2:3]"),
        (INDEXED, "s_movreld_b32 s2, s0"),
        (SAVE_EXEC, "s_and_saveexec_b64 s[2:3], vcc"),
        (SAVE_EXEC_4, "s_and_saveexec_b64 s[4:5], vcc"),
        (JUMP_ONE, "s_branch 1"),
        (FIRST_LANE, "v_readfirstlane_b32 s2, v0"),
        (FIRST_LANE_S9, "v_readfirstlane_b32 s9, v0"),
        (VECTOR_COPY, "v_mov_b32_e32 v1, s8"),
        (FLOAT_ADD, "v_add_f32_e32 v1, s8, v1"),
        (POINTER, "s_load_dwordx2 s[2:3], s[2:3], null"),
        (POINTER_OFFSET_S9, "s_load_dwordx2 s[2:3], s[2:3], s9"),
        (LOAD_8, "s_load_dwordx8 s[8:15], s[20:21], null"),
        (LOAD_4, "s_load_dwordx4 s[16:19], s[20:21], 0x20"),
        (LOAD_16, "s_load_dwordx16 s[8:23], s[2:3], null"),
        (LOAD_MISALIGNED, "s_load_dwordx4 s[4:7], s[2:3], 0x20"),
        (BUFFER_SCALAR, "s_buffer_load_dword s24, s[16:19], null"),
        (BUFFER_VECTOR, "buffer_load_dword v1, v0, s[8:11], 0 offen"),
        (
            SAMPLE,
            "image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D",
        ),
        (STORE, "buffer_store_dword v4, v1, s[8:11], 0 offen"),
        (V_SHARP_MOVED, "s_mov_b64 s[8:9], s[12:13]"),
        (ZERO_S8, "s_mov_b32 s8, 0"),
        (CALL_LOADED, "s_swappc_b64 s[30:31], s[2:3]"),
        (CALL_LAUNCHED, "s_swappc_b64 s[30:31], s[8:9]"),
        (CALL_PLACE_1, "s_call_b64 s[30:31], 1"),
        (CALL_PLACE_2, "s_call_b64 s[30:31], 2"),
        (RETURN_30, "s_setpc_b64 s[30:31]"),
        (ADD_LINK, "s_add_u32 s0, s30, 4"),
        (MODE_F0, "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 8), 0xf0"),
        (
            MODE_ROUND_1,
            "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 2), 1",
        ),
        (MODE_WIDE, "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 10), 0"),
        (
            TRAP_STATUS,
            "s_setreg_imm32_b32 hwreg(HW_REG_TRAPSTS, 0, 8), 0",
        ),
        (MODE_FROM_SGPR, "s_setreg_b32 hwreg(HW_REG_MODE, 0, 8), s0"),
        (ROUND_MODE, "s_round_mode 0x1"),
        (VCC_TO_S2, "s_mov_b32 s2, vcc_lo"),
        (M0_TO_S2, "s_mov_b32 s2, m0"),
        (EXEC_TO_S2, "s_mov_b32 s2, exec_lo"),
        (SET_BIT_S2, "s_bitset1_b32 s2, 4"),
        (VCC_AND_S9, "s_add_u32 s2, vcc_lo, s9"),
        (S9_AND_VCC, "s_add_u32 s2, s9, vcc_lo"),
        (DOUBLE, "s_add_u32 s2, s2, s2"),
        (ADD_S0, "s_add_u32 s2, s2, s0"),
        (COMPARE_LANES, "v_cmp_eq_u32_e64 s[2:3], v0, v1"),
        (&FMA_MIX_LOW, "v_fma_mixlo_f16 v1, v0, v2, v4"),
        (&FMA_MIX_HIGH, "v_fma_mixhi_f16 v1, v0, v2, v4"),
        (&PACK_WORDS, "v_pack_b32_f16 v1, v0, v2"),
        (&LARGER, "v_max_f32_e64 v1, v0, v2"),
        (&LARGER_TIMES_4, "v_max_f32_e64 v1, v0, v2 mul:4"),
    ] {
        let (inst, dwords) = decode_wave(words, 0, Wave::Wave64).unwrap();
        assert_eq!(inst.to_string(), text);
        assert_eq!(dwords, words.len(), "{text}");
    }
    // The register `MODE_REGISTER` names is the one the mode writes name.
    let (inst, _) = decode_wave(MODE_F0, 0, Wave::Wave64).unwrap();
    assert_eq!(hardware_register(&inst).unwrap().id, MODE_REGISTER);
}

/// What the pass finds in the program of `parts`.
fn traced(parts: &[&[u32]]) -> Provenance {
    survey(&parts.concat()).provenance
}

/// One of each kind, none behind a call.
fn once<const N: usize>(kinds: [&str; N]) -> Tally {
    kinds
        .into_iter()
        .map(|kind| (kind.to_string(), Count { all: 1, assumed: 0 }))
        .collect()
}

/// The class of the base of the program's last scalar load.
fn base(parts: &[&[u32]]) -> String {
    let sites = traced(parts).sites;
    let last = sites.keys().find(|kind| kind.starts_with("s_load_dwordx2"));
    last.expect("a site").split(' ').nth(1).unwrap().to_string()
}

/// Where the image access that ends the program of `parts` loads its T#.
fn image_site(parts: &[&[u32]]) -> Result<ImageSite, Leaf> {
    let program = [parts, &[SAMPLE, ENDPGM]].concat().concat();
    let cases = reach(&mut Emitter::surveying(&program, Wave::Wave64));
    let access = program.len() - ENDPGM.len() - SAMPLE.len();
    ImageSources::of(&cases).site(access, 8)
}

#[test]
fn a_t_sharp_not_followed_says_what_it_rests_on() {
    // Each but the first and the last loads its T# through s[2:3].
    let cases: [(&str, &[&[u32]], Leaf); 19] = [
        ("launch SGPRs", &[], Leaf::NotOneLoad),
        ("a lane's", &[FIRST_LANE, LOAD_16], Leaf::Vector),
        (
            "a compare of lanes",
            &[COMPARE_LANES, LOAD_16],
            Leaf::Vector,
        ),
        (
            "loaded at a lane's",
            &[FIRST_LANE, POINTER, LOAD_16],
            Leaf::Vector,
        ),
        (
            "at a lane's offset",
            &[FIRST_LANE_S9, POINTER_OFFSET_S9, LOAD_16],
            Leaf::Vector,
        ),
        (
            "a loop's count",
            &[ADD, LOAD_16, COMPARE, BACK_FIVE],
            Leaf::Paths,
        ),
        ("one path's", &[SKIP_ONE, ADD, LOAD_16], Leaf::Paths),
        (
            "a lane's on one path",
            &[SKIP_ONE, FIRST_LANE, LOAD_16],
            Leaf::Vector,
        ),
        ("VCC", &[VCC_TO_S2, LOAD_16], Leaf::Vcc),
        ("M0", &[M0_TO_S2, LOAD_16], Leaf::ExecOrM0),
        ("EXEC", &[EXEC_TO_S2, LOAD_16], Leaf::ExecOrM0),
        ("the EXEC saved", &[SAVE_EXEC, LOAD_16], Leaf::ExecOrM0),
        (
            "a select by the SCC EXEC set",
            &[SAVE_EXEC_4, SELECT, LOAD_16],
            Leaf::ExecOrM0,
        ),
        ("M0's index", &[INDEXED, LOAD_16], Leaf::ExecOrM0),
        ("the program's own place", &[GET_PC, LOAD_16], Leaf::Scalar),
        // The pass knows it the same for the whole draw; the host does not
        // run it.
        ("a bit set", &[SET_BIT_S2, LOAD_16], Leaf::Scalar),
        ("the launch's SCC", &[SELECT, LOAD_16], Leaf::Scalar),
        ("a call before", &[CALL_LAUNCHED, LOAD_16], Leaf::Call),
        (
            "one dword of its own",
            &[COPY_PAIR, LOAD_8, ZERO_S9],
            Leaf::NotOneLoad,
        ),
    ];
    for (name, parts, leaf) in cases {
        assert_eq!(image_site(parts), Err(leaf), "{name}");
    }
    let named: BTreeSet<Leaf> = cases.iter().map(|(.., leaf)| *leaf).collect();
    let all = Leaf::ALL.into_iter();
    assert!(all
        .filter(|leaf| *leaf != Leaf::TooLong)
        .eq(named.into_iter()));
    // Of two, the one that may be lane data, in either order.
    for both in [VCC_AND_S9, S9_AND_VCC] {
        let lane = image_site(&[FIRST_LANE_S9, both, LOAD_16]);
        assert_eq!(lane, Err(Leaf::Vector));
        assert_eq!(image_site(&[both, LOAD_16]), Err(Leaf::Vcc));
    }
}

/// Where the buffer store that ends the program of `parts` has the base of its
/// V#, in s[8:11], from.
fn buffer_site(parts: &[&[u32]]) -> Result<BufferSite, Leaf> {
    let program = [parts, &[STORE, ENDPGM]].concat().concat();
    let cases = reach(&mut Emitter::surveying(&program, Wave::Wave64));
    let access = program.len() - ENDPGM.len() - STORE.len();
    ImageSources::of(&cases).buffer(access, 8)
}

/// What this proves (§12.4 step 130): the base of a V# is followed whether it
/// is loaded, launched or made by the steps the host runs, each dword on its
/// own, and what it rests on otherwise is said.
#[test]
fn the_base_of_a_v_sharp_is_followed_dword_by_dword() {
    let launched = |low, high| [Word::Launch(low), Word::Launch(high)];
    let root = buffer_site(&[]).unwrap();
    assert_eq!((&root.steps[..], root.base), (&[][..], launched(8, 9)));
    // The V# at dword 0 of the table at s2, and one four dwords on.
    let loaded = |count, first| {
        let load = Load {
            base: LoadBase::Pointer([Word::Launch(2), Word::Launch(3)]),
            offset: 0,
            register: Word::Constant(0),
            count,
        };
        let base = [Word::Of(0, first), Word::Of(0, first + 1)];
        (vec![Step::Load(load)], base)
    };
    let site = |parts: &[&[u32]]| {
        let site = buffer_site(parts).unwrap();
        (site.steps.to_vec(), site.base)
    };
    assert_eq!(site(&[LOAD_16]), loaded(16, 0));
    assert_eq!(site(&[LOAD_16, V_SHARP_MOVED]), loaded(16, 4));
    // The low half of one thing and the high half of another.
    let (steps, [_, high]) = loaded(16, 0);
    assert_eq!(
        site(&[LOAD_16, ZERO_S8]),
        (steps, [Word::Constant(0), high])
    );
    for (name, parts, leaf) in [
        (
            "loaded at a lane's",
            &[FIRST_LANE, LOAD_16][..],
            Leaf::Vector,
        ),
        ("VCC", &[VCC_TO_S2, LOAD_16], Leaf::Vcc),
        ("EXEC", &[EXEC_TO_S2, LOAD_16], Leaf::ExecOrM0),
        ("one path's", &[SKIP_ONE, ADD, LOAD_16], Leaf::Paths),
        ("a call before", &[CALL_LAUNCHED], Leaf::Call),
        ("its own place", &[GET_PC, LOAD_16], Leaf::Scalar),
        ("one dword on one path", &[SKIP_ONE, ZERO_S8], Leaf::Paths),
    ] {
        assert_eq!(buffer_site(parts), Err(leaf), "{name}");
    }
}

#[test]
fn a_t_sharp_is_followed_through_32_steps_each_named_once() {
    // Each step takes the one before it twice: as a tree of values the
    // longest would be read 2^31 times.
    let doubled = |times: usize| {
        let parts = [vec![DOUBLE; times], vec![LOAD_16]].concat();
        image_site(&parts)
    };
    let site = doubled(STEPS_MOST - 1).unwrap();
    assert_eq!(site.steps.len(), STEPS_MOST - 1);
    let of = |step: u8| [Word::Of(step, 0), Word::Constant(0)];
    for (step, before) in site.steps.iter().skip(1).zip(0..) {
        let Step::Operation { name, sources, .. } = step else {
            panic!("{step:?}");
        };
        assert_eq!((*name, *sources), ("s_add_u32", [of(before); 2]));
    }
    assert_eq!(doubled(STEPS_MOST), Err(Leaf::TooLong));
    // A walk as deep as a program is long would be no better than a list
    // as long.
    assert_eq!(doubled(20_000), Err(Leaf::TooLong));
    // Nor is the limit lower for steps side by side: 15 sums of a term that
    // no other rests on.
    let summed = |doubles: usize| {
        let sums = [ADD_LINK, ADD_S0].repeat(15);
        let parts = [vec![DOUBLE; doubles], sums, vec![LOAD_16]].concat();
        image_site(&parts).map(|site| site.steps.len())
    };
    assert_eq!(summed(1), Ok(STEPS_MOST - 1));
    assert_eq!(summed(2), Err(Leaf::TooLong));
    // The refusal's text holds the number too.
    let refusal = Leaf::TooLong.refusal().to_string();
    assert!(refusal.contains(&format!(" {STEPS_MOST} ")), "{refusal}");
}

#[test]
fn a_straight_chain_names_its_load_its_base_and_its_reader() {
    let found = traced(&[LOAD_8, SAMPLE, ENDPGM]);
    assert_eq!(found.sites, once(["s_load_dwordx8 launch s20 -> image"]));
    assert_eq!(found.resources, once(["image loaded", "sampler launch"]));
    assert_eq!(
        found.most,
        Most {
            regions: 0,
            images: 1,
            samplers: 1
        }
    );
    assert_eq!(found.calls, Tally::new());
    assert_eq!(found.links, Tally::new());
}

#[test]
fn a_pointer_chain_is_a_site_whose_base_is_a_site() {
    let found = traced(&[POINTER, LOAD_16, SAMPLE, ENDPGM]);
    assert_eq!(
        found.sites,
        once([
            "s_load_dwordx16 loaded -> image+sampler",
            "s_load_dwordx2 launch s2 -> address",
        ])
    );
    // The image is dwords 0 to 7 of the second site, the sampler 8 to 11.
    assert_eq!(found.resources, once(["image loaded", "sampler loaded"]));
    // A copy carries the value: the base is still the first site's.
    let found = traced(&[COPY_PAIR, LOAD_8, LOAD_4, BUFFER_SCALAR, ENDPGM]);
    assert_eq!(
        found.sites,
        once([
            "s_buffer_load_dword loaded -> unused",
            "s_load_dwordx4 launch s2 -> buffer",
            "s_load_dwordx8 launch s2 -> unused",
        ])
    );
    assert_eq!(found.resources, once(["buffer loaded"]));
    assert_eq!(found.most.regions, 1);
}

#[test]
fn equal_values_merge_and_different_ones_are_unknown() {
    assert_eq!(base(&[SKIP_ONE, NOP, POINTER, ENDPGM]), "launch");
    // s3 is launch SGPR 3 on one path and 9 on the other.
    assert_eq!(base(&[SKIP_ONE, S9_TO_S3, POINTER, ENDPGM]), "unknown");
    // The same constant on both paths stays one.
    assert_eq!(
        base(&[
            ZERO_S9,
            SKIP_ONE,
            ZERO_S9,
            S9_TO_S3,
            CONSTANT_S2,
            POINTER,
            ENDPGM
        ]),
        "const"
    );
}

#[test]
fn an_overwritten_or_misaligned_dword_breaks_a_run() {
    let found = traced(&[LOAD_8, ZERO_S9, SAMPLE, ENDPGM]);
    assert_eq!(found.resources, once(["image mixed", "sampler launch"]));
    // No longer one site's run: not counted among the distinct images.
    assert_eq!(found.most.images, 0);
    // Which registers a misaligned tuple writes is not established.
    let found = traced(&[LOAD_MISALIGNED, SAMPLE, ENDPGM]);
    assert_eq!(found.resources, once(["image unknown", "sampler unknown"]));
}

#[test]
fn a_tuple_read_two_ways_names_both() {
    let found = traced(&[LOAD_8, VECTOR_COPY, SAMPLE, ENDPGM]);
    assert_eq!(
        found.sites,
        once(["s_load_dwordx8 launch s20 -> data+image"])
    );
    // A copy is no reader: the value moves on.
    let found = traced(&[LOAD_8, S9_TO_S3, ENDPGM]);
    assert_eq!(found.sites, once(["s_load_dwordx8 launch s20 -> unused"]));
    // Read by a scalar operation (Q11), and so a computed base after:
    // its low dword computed, its high one still the first site's.
    let found = traced(&[POINTER, ADD, POINTER, ENDPGM]);
    assert_eq!(
        found.sites,
        once([
            "s_load_dwordx2 launch s2 -> address+scalar",
            "s_load_dwordx2 uniform -> unused",
        ])
    );
}

#[test]
fn a_base_through_a_vgpr_is_unknown_and_one_computed_is_uniform() {
    assert_eq!(base(&[FIRST_LANE, POINTER, ENDPGM]), "unknown");
    assert_eq!(base(&[ADD, POINTER, ENDPGM]), "uniform");
    // Two different computations that meet are no one value.
    assert_eq!(
        base(&[SKIP_TWO, ADD, JUMP_ONE, ADD, POINTER, ENDPGM]),
        "unknown"
    );
    // One computation before a branch is the same on both paths.
    assert_eq!(base(&[ADD, SKIP_ONE, NOP, POINTER, ENDPGM]), "uniform");
    // What is not followed is unknown: the program counter, EXEC, an
    // indexed write.
    for unfollowed in [GET_PC, SAVE_EXEC, INDEXED] {
        assert_eq!(base(&[unfollowed, POINTER, ENDPGM]), "unknown");
    }
    assert_eq!(base(&[CONSTANT_S2, POINTER, ENDPGM]), "mixed");
    // A mixed base names each dword: here a constant, then launch s3.
    assert_eq!(
        traced(&[CONSTANT_S2, POINTER, ENDPGM]).sites,
        once(["s_load_dwordx2 mixed 0x10+s3 -> unused"])
    );
    // An indexed write may reach any SGPR, not only the one it names.
    assert_eq!(
        traced(&[INDEXED, LOAD_8, ENDPGM]).sites,
        once(["s_load_dwordx8 unknown -> unused"])
    );
}

#[test]
fn what_is_loaded_through_an_address_that_is_no_static_chain_is_not_loaded() {
    let found = traced(&[FIRST_LANE, POINTER, LOAD_16, SAMPLE, ENDPGM]);
    assert_eq!(
        found.sites,
        once([
            "s_load_dwordx16 unknown -> image+sampler",
            "s_load_dwordx2 unknown -> address",
        ])
    );
    assert_eq!(found.resources, once(["image unknown", "sampler unknown"]));
    assert_eq!(found.most, Most::default());
    // A computed base, or an offset register, gives values the same for
    // the whole draw but no chain.
    for first in [&[ADD, POINTER][..], &[POINTER_OFFSET_S9]] {
        let found = traced(&[first, &[LOAD_16, SAMPLE, ENDPGM]].concat());
        assert_eq!(found.resources, once(["image uniform", "sampler uniform"]));
        assert_eq!(found.most, Most::default());
    }
    // An offset register from a lane is no such value.
    let found = traced(&[FIRST_LANE_S9, POINTER_OFFSET_S9, LOAD_16, SAMPLE, ENDPGM]);
    assert_eq!(found.resources, once(["image unknown", "sampler unknown"]));
    // So is what is computed from them.
    assert_eq!(
        base(&[FIRST_LANE, POINTER, ADD, POINTER, ENDPGM]),
        "unknown"
    );
}

#[test]
fn a_loop_ends_and_what_it_changes_is_unknown_at_its_head() {
    // s0 counts to 8.
    let program = [COUNT_S0, COMPARE_S0, BACK_THREE, ENDPGM];
    let head = &states(&program)[&0];
    assert_eq!(head.sgprs[0], Origin::Unknown(Leaf::Paths));
    assert_eq!(head.sgprs[1], Origin::Launch(1));
    // A load whose base the loop changes is no one value.
    let found = traced(&[ADD, LOAD_16, COMPARE, BACK_FIVE, SAMPLE, ENDPGM]);
    assert_eq!(
        found.sites,
        once(["s_load_dwordx16 unknown -> image+sampler"])
    );
    assert_eq!(found.most, Most::default());
}

#[test]
fn a_constant_compare_reads_its_register_and_a_constant_add_reads_a_link() {
    let found = traced(&[POINTER, COMPARE_CONSTANT_S2, POINTER, ENDPGM]);
    assert_eq!(
        found.sites,
        once([
            "s_load_dwordx2 launch s2 -> address+scalar",
            "s_load_dwordx2 loaded -> unused",
        ])
    );
    assert_eq!(base(&[COMPARE_CONSTANT_S2, POINTER, ENDPGM]), "launch");
    let found = traced(&[CALL_PLACE_1, ENDPGM, ADD_CONSTANT_LINK, RETURN_30]);
    assert_eq!(found.links, once(["read by s_addk_i32"]));
}

#[test]
fn a_choice_by_scc_is_uniform_only_when_scc_is() {
    // At launch SCC is not known.
    assert_eq!(base(&[SELECT, POINTER, ENDPGM]), "unknown");
    assert_eq!(base(&[CONDITIONAL_COPY, POINTER, ENDPGM]), "unknown");
    assert_eq!(base(&[ADD_CARRY, POINTER, ENDPGM]), "unknown");
    // A compare of uniform values sets it.
    assert_eq!(base(&[COMPARE, SELECT, POINTER, ENDPGM]), "uniform");
    assert_eq!(base(&[COMPARE, ADD_CARRY, POINTER, ENDPGM]), "uniform");
    // A scalar operation the pass does not follow may set SCC.
    assert_eq!(
        base(&[COMPARE, SAVE_EXEC_4, SELECT, POINTER, ENDPGM]),
        "unknown"
    );
    assert_eq!(
        base(&[COMPARE, CONDITIONAL_COPY, POINTER, ENDPGM]),
        "uniform"
    );
    // So does a compare with a constant, of a uniform value only.
    assert_eq!(
        base(&[COMPARE_CONSTANT_S2, SELECT, POINTER, ENDPGM]),
        "uniform"
    );
    assert_eq!(
        base(&[
            COMPARE,
            FIRST_LANE,
            COMPARE_CONSTANT_S2,
            CONSTANT_S2,
            SELECT,
            POINTER,
            ENDPGM
        ]),
        "unknown"
    );
}

#[test]
fn the_scalar_operations_that_read_scc_are_the_tables() {
    let reads = |op: Pure| {
        [(1, 0), (0, 1), (u64::from(u32::MAX), 1)]
            .iter()
            .any(|&(a, b)| op(a, b, false) != op(a, b, true))
    };
    let found: Vec<&str> = PURE
        .iter()
        .filter(|(_, op)| reads(*op))
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(found, [&READS_SCC[..], &SELECTS].concat());
    assert!(!sets_scc(PURE[0].1), "s_mov_b32 leaves SCC alone");
    assert!(sets_scc(
        PURE.iter().find(|(n, _)| *n == "s_add_u32").unwrap().1
    ));
}

/// The state on entry to each case of the program of `parts`.
fn states(parts: &[&[u32]]) -> BTreeMap<usize, State> {
    let cases = reach(&mut Emitter::surveying(&parts.concat(), Wave::Wave64));
    flow(&cases, &BTreeMap::new())
}

#[test]
fn a_join_says_whether_it_changed_a_register_scc_or_the_mode() {
    let known = State {
        scc: Origin::Const(0),
        ..State::launch()
    };
    let changes: [fn(&mut State); 3] = [
        |state| state.sgprs[5] = Origin::Const(1),
        |state| state.scc = Origin::Const(1),
        |state| state.mode = Mode::Set(1),
    ];
    for change in changes {
        let (mut joined, mut other) = (known.clone(), known.clone());
        assert!(!joined.join(&other));
        change(&mut other);
        assert!(joined.join(&other));
        assert!(joined != known && joined != other);
        assert!(!joined.join(&other), "joined already");
    }
}

/// Each if-else leaves another register different on its two paths, so
/// every join changes the state of all that follows it.
#[test]
fn a_program_that_only_jumps_forward_takes_each_case_up_once() {
    const IF_ELSES: u32 = 20;
    // `s_movk_i32 s<n>, <value>`.
    let constant = |sgpr: u32, value: u32| [0xb000_0000 | sgpr << 16 | value];
    let mut program = Vec::new();
    for sgpr in 0..IF_ELSES {
        let [one, two] = [1, 2].map(|value| constant(sgpr, value));
        program.extend([SKIP_TWO, &one, JUMP_ONE, &two].concat());
    }
    program.extend(ENDPGM);
    let cases = reach(&mut Emitter::surveying(&program, Wave::Wave64));
    let (states, steps) = flow_steps(&cases, &BTreeMap::new());
    assert_eq!(steps, cases.len());
    let end = &states[&(program.len() - 1)];
    let (written, launched) = end.sgprs.split_at(IF_ELSES as usize);
    let paths = Origin::Unknown(Leaf::Paths);
    assert!(written.iter().all(|origin| *origin == paths));
    assert_eq!(launched[0], Origin::Launch(written.len()));
}

#[test]
fn two_calls_to_one_place_give_it_both_return_addresses() {
    // Dwords 0 and 1 call dword 3, which returns.
    let program = [CALL_PLACE_2, CALL_PLACE_1, ENDPGM, RETURN_30];
    let link = |dword| Origin::Link {
        calls: BTreeSet::from([0, 1]),
        dword,
    };
    assert_eq!(states(&program)[&3].sgprs[30..32], [link(0), link(1)]);
    let found = traced(&program);
    // The second call follows the first: an assumed return.
    assert_eq!(
        found.calls,
        [
            ("s_call_b64 place".to_string(), Count { all: 2, assumed: 1 }),
            ("s_setpc_b64 link".to_string(), Count { all: 1, assumed: 0 }),
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(found.links, Tally::new());
}

/// As where the two paths join: what a select gives must not fall back to
/// less when its sources come to say more, or the order the cases are taken
/// up in would decide the result.
#[test]
fn a_select_of_two_return_addresses_is_either() {
    // `s_call_b64 s[8:9], 1` and `s_call_b64 s[10:11], 1`, each over a
    // dword, then `s_cselect_b64 s[6:7], s[8:9], s[10:11]` and
    // `s_setpc_b64 s[6:7]`.
    let called = |call: u32| [call, ENDPGM[0]];
    let (one, two) = (called(0xbb08_0001), called(0xbb0a_0001));
    let program: [&[u32]; 3] = [&one, &two, &[0x8586_0a08, 0xbe80_2006]];
    let link = |dword| Origin::Link {
        calls: BTreeSet::from([0, 2]),
        dword,
    };
    let at_return = &states(&program)[&5];
    assert_eq!(at_return.sgprs[6..8], [link(0), link(1)]);
}

#[test]
fn a_return_address_read_by_an_add_is_counted() {
    let found = traced(&[CALL_PLACE_1, ENDPGM, ADD_LINK, RETURN_30]);
    assert_eq!(found.links, once(["read by s_add_u32"]));
}

#[test]
fn a_call_targets_class_is_named_and_nothing_is_known_behind_it() {
    let found = traced(&[POINTER, CALL_LOADED, POINTER, ENDPGM]);
    assert_eq!(found.calls, once(["s_swappc_b64 loaded"]));
    assert_eq!(
        found.sites,
        [
            (
                "s_load_dwordx2 launch s2 -> jump".to_string(),
                Count { all: 1, assumed: 0 }
            ),
            (
                "s_load_dwordx2 unknown -> unused".to_string(),
                Count { all: 1, assumed: 1 }
            ),
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(
        traced(&[CALL_LAUNCHED, ENDPGM]).calls,
        once(["s_swappc_b64 launch"])
    );
    // Behind the call the mode is not known either.
    let found = traced(&[MODE_F0, CALL_LAUNCHED, FLOAT_ADD, ENDPGM]);
    assert_eq!(
        found.modes,
        [("unknown".to_string(), Count { all: 1, assumed: 1 })]
            .into_iter()
            .collect()
    );
}

/// `v_fma_mix_f32 v1, v0, v2, 0 op_sel:[0,1,0] op_sel_hi:[0,1,0]`.
const FMA_MIX: [u32; 2] = [0xcc20_1001, 0x1202_0500];
/// `v_interp_p1ll_f16 v8, v0, attr0.x`.
const INTERPOLATE_HALF: [u32; 2] = [0xd742_0008, 0x0002_0000];
/// `v_cvt_f16_f32_e32 v1, v4`.
const TO_HALF: [u32; 1] = [0x7e02_1504];
/// `v_add_f16_e32 v1, v0, v2` and `v_pk_add_f16 v1, v0, v2`.
const HALF_SUM: [u32; 1] = [0x6402_0500];
const PACKED_HALF_SUM: [u32; 2] = [0xcc0f_4001, 0x1802_0500];
/// `v_fma_mixlo_f16 v1, v0, v2, v4`, `v_fma_mixhi_f16` of the same and
/// `v_pack_b32_f16 v1, v0, v2`.
const FMA_MIX_LOW: [u32; 2] = [0xcc21_0001, 0x0412_0500];
const FMA_MIX_HIGH: [u32; 2] = [0xcc22_0001, 0x0412_0500];
const PACK_WORDS: [u32; 2] = [0xd711_0001, 0x0002_0500];
/// `v_add_f64 v[4:5], v[0:1], v[2:3]`.
const DOUBLE_SUM: [u32; 2] = [0xd564_0004, 0x0002_0500];
/// `v_max_f32_e64 v1, v0, v2`, and with `mul:4`.
const LARGER: [u32; 2] = [0xd510_0001, 0x0002_0500];
const LARGER_TIMES_4: [u32; 2] = [0xd510_0001, 0x1002_0500];

#[test]
fn the_mode_is_followed_through_its_accepted_writes() {
    let mode = |parts: &[&[u32]]| {
        let program = [parts, &[FLOAT_ADD, ENDPGM]].concat().concat();
        let modes = survey(&program).provenance.modes;
        modes.into_keys().collect::<Vec<_>>().join(", ")
    };
    assert_eq!(mode(&[]), "launch");
    assert_eq!(mode(&[MODE_F0]), "0xf0");
    // Part of the byte: known only after the whole byte is.
    assert_eq!(mode(&[MODE_F0, MODE_ROUND_1]), "0xf1");
    assert_eq!(mode(&[MODE_ROUND_1]), "unknown");
    // Bits above 7, a register's value, an immediate whose place in MODE
    // is not established: unknown.
    for unknown in [MODE_WIDE, MODE_FROM_SGPR, ROUND_MODE] {
        assert_eq!(mode(&[MODE_F0, unknown]), "unknown");
    }
    // Another hardware register leaves it alone.
    assert_eq!(mode(&[TRAP_STATUS]), "launch");
    // Set on one path only.
    assert_eq!(mode(&[SKIP_TWO, MODE_F0]), "not static");
    // An exact float operation does not rest on the mode.
    assert_eq!(traced(&[VECTOR_COPY, ENDPGM]).modes, Tally::new());
    assert_eq!(traced(&[&LARGER, ENDPGM]).modes, Tally::new());
    // The mixed-precision fused multiply-adds round their results, as the
    // half-float interpolation, conversion and arithmetic and those of doubles
    // do theirs; the pack
    // rests on what the mode makes of a half denormal, and the output modifier
    // on whether it keeps single ones.
    for rounding in [
        &FMA_MIX[..],
        &FMA_MIX_LOW,
        &FMA_MIX_HIGH,
        &INTERPOLATE_HALF,
        &TO_HALF,
        &HALF_SUM,
        &PACKED_HALF_SUM,
        &DOUBLE_SUM,
        &PACK_WORDS,
        &LARGER_TIMES_4,
    ] {
        let modes = traced(&[rounding, ENDPGM]).modes;
        assert_eq!(modes.into_keys().collect::<Vec<_>>(), ["launch"]);
    }
}

#[test]
fn a_vector_buffer_resource_is_a_region() {
    let found = traced(&[BUFFER_VECTOR, LOAD_8, BUFFER_VECTOR, ENDPGM]);
    assert_eq!(found.resources, once(["buffer launch", "buffer loaded"]));
    assert_eq!(found.most.regions, 2);
}

#[test]
fn the_parts_are_in_the_survey_line() {
    let program = [
        MODE_F0,
        LOAD_8,
        SAMPLE,
        FLOAT_ADD,
        CALL_PLACE_1,
        ENDPGM,
        ADD_LINK,
        RETURN_30,
    ]
    .concat();
    let line = survey(&program).to_string();
    let parts =
        " | sites: s_load_dwordx8 launch s20 -> data+image x1 | resources: image loaded x1; \
                 sampler launch x1 | calls: s_call_b64 place x1; s_setpc_b64 link x1 | link: \
                 read by s_add_u32 x1 | mode: 0xf0 x1 | most: regions 0, images 1, samplers 1";
    assert!(line.ends_with(parts), "{line}");
    // A program with nothing to say adds nothing.
    assert_eq!(
        survey(&[ENDPGM].concat()).to_string(),
        "1 instructions reached"
    );
}

#[test]
fn the_extracts_and_the_constant_add_and_compares_write_scc() {
    for name in ["s_bfe_u32", "s_bfe_i32", "s_addk_i32", "s_cmpk_lg_i32"] {
        assert!(writes_scc(name), "{name}");
    }
    assert!(!writes_scc("s_mulk_i32"));
}
