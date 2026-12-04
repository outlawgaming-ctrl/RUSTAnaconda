//! The measured tables in `data/measured/` (clean BCPack tables plan, step
//! 3): every file loads with the crate's loaders, the pair ranks are
//! permutations, and the BC7 control codes follow the rank rule. No game
//! bytes, and nothing here reads the shipped reference tables.

use anaconda_bcpack::bc1::Window;
use anaconda_bcpack::bc7::{self, Control};
use anaconda_bcpack::bcn;

const WINDOW: &str = include_str!("../data/measured/bc1_window.json");
const BC3: &str = include_str!("../data/measured/bc3.json");
const BC4: &str = include_str!("../data/measured/bc4.json");
const BC5: &str = include_str!("../data/measured/bc5.json");
const BC7: &str = include_str!("../data/measured/bc7.json");

#[test]
fn bc7_controls_follow_the_rank_rule() {
    let t = bc7::Tables::from_json(BC7).unwrap();
    let rule = bc7::ranked_codes();
    let mut expected = vec![None; 512];
    for &(code, _, c) in &rule {
        expected[code] = c;
    }
    assert_eq!(t.control, expected);
    assert_eq!(t.control.iter().flatten().count(), 205);
    // 285 distinct codes; every control of the format's modes once, the
    // open ones (modes 0 and 2) in number.
    let codes: std::collections::BTreeSet<usize> = rule.iter().map(|r| r.0).collect();
    assert_eq!(codes.len(), 285);
    let mut per_mode = [0usize; 8];
    for &(_, mode, c) in &rule {
        per_mode[mode as usize] += 1;
        if let Some(c) = c {
            assert_eq!(c.mode, mode);
        }
    }
    let all = Control::all();
    assert_eq!(per_mode, [16, 64, 64, 64, 8, 4, 1, 64]);
    let rule_controls: Vec<Control> = rule.iter().filter_map(|r| r.2).collect();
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
