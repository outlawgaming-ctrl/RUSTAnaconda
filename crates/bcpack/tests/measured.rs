//! The measured tables in `data/measured/` (clean BCPack tables plan, step
//! 3): every file loads with the crate's loaders, the pair ranks are
//! permutations, and the BC7 control codes follow the rank rule. No game
//! bytes, and nothing here reads the shipped reference tables.

use anaconda_bcpack::bc1::Window;
use anaconda_bcpack::bc7::{self, control_code, Control, PARTITION_BITS};
use anaconda_bcpack::bcn;

const WINDOW: &str = include_str!("../data/measured/bc1_window.json");
const BC3: &str = include_str!("../data/measured/bc3.json");
const BC4: &str = include_str!("../data/measured/bc4.json");
const BC5: &str = include_str!("../data/measured/bc5.json");
const BC7: &str = include_str!("../data/measured/bc7.json");

/// The modes of the 285 used lane-15 pairs, in rank order. These runs were
/// read from the lane widths on retail data (bcpack-rs
/// `docs/findings/bc345-bc7.md` at commit 8b86a5e).
const RUNS: [(u8, usize); 10] = [
    (7, 64),
    (6, 1),
    (5, 4),
    (4, 8),
    (3, 64),
    (2, 22),
    (1, 64),
    (0, 14),
    (2, 42),
    (0, 2),
];

/// The rank rule: sort the lane-15 pairs (E < 32, O < 16) by
/// ((E + 1)(O + 1), E) and take the first 285. Then give each mode's run
/// its controls in descending order: partitions for modes 1, 3 and 7,
/// rotations for mode 5, and (rotation, index selection) for mode 4.
/// Modes 0 and 2 are left to the fit (`None`).
fn rank_rule() -> Vec<((u16, u16), Option<Control>)> {
    let mut pairs: Vec<(u16, u16)> = (0..32).flat_map(|e| (0..16).map(move |o| (e, o))).collect();
    pairs.sort_by_key(|&(e, o)| ((e + 1) * (o + 1), e));
    let mut seen = [0u8; 8];
    let mut out = Vec::new();
    let mut ranked = pairs.into_iter();
    for (mode, n) in RUNS {
        for pair in ranked.by_ref().take(n) {
            let k = seen[mode as usize];
            seen[mode as usize] += 1;
            let c = |partition, rotation, index_selection| Control {
                mode,
                partition,
                rotation,
                index_selection,
            };
            let control = match mode {
                1 | 3 | 7 => Some(c((1u8 << PARTITION_BITS[mode as usize]) - 1 - k, 0, 0)),
                4 => Some(c(0, 3 - k / 2, 1 - k % 2)),
                5 => Some(c(0, 3 - k, 0)),
                6 => Some(c(0, 0, 0)),
                _ => None,
            };
            out.push((pair, control));
        }
    }
    // Every control of the format appears once: 16 + 64 + 64 + 64 + 8 + 4 + 1 + 64.
    assert_eq!(seen, [16, 64, 64, 64, 8, 4, 1, 64]);
    out
}

#[test]
fn bc7_controls_follow_the_rank_rule() {
    let t = bc7::Tables::from_json(BC7).unwrap();
    let rule = rank_rule();
    let mut expected = vec![None; 512];
    for &((e, o), c) in &rule {
        expected[control_code(e, o)] = c;
    }
    assert_eq!(t.control, expected);
    assert_eq!(t.control.iter().flatten().count(), 205);
    // The rule's controls are distinct and all real BC7 headers.
    let all = Control::all();
    let rule_controls: Vec<Control> = rule.iter().filter_map(|r| r.1).collect();
    for (k, c) in rule_controls.iter().enumerate() {
        assert!(all.contains(c), "{c:?}");
        assert!(!rule_controls[..k].contains(c), "{c:?} twice");
    }
}

#[test]
fn pair_ranks_are_permutations() {
    for (layout, text) in [(&bcn::BC3, BC3), (&bcn::BC4, BC4), (&bcn::BC5, BC5)] {
        let t = bcn::Tables::from_json(layout, text).unwrap();
        let mut seen = [false; 64];
        for (s, p) in t.pairs.pairs.iter().enumerate() {
            assert!(t.pairs.known[s]);
            seen[(p[0] * 8 + p[1]) as usize] = true;
        }
        assert!(seen.iter().all(|&b| b), "{:?}", layout.mode);
        // Nothing else is measured yet.
        assert!(t.quads.known.iter().all(|&k| !k));
        assert!(t.dictionary.iter().all(|(_, u)| u.any()));
    }
}

#[test]
fn window_seed_has_254_slots() {
    let w = Window::from_json(WINDOW).unwrap();
    let unfitted: Vec<usize> = (0..256).filter(|&s| !w.fitted[s]).collect();
    // Slot 0 is never read; slot 4 has no seed.
    assert_eq!(unfitted, [0, 4]);
}
