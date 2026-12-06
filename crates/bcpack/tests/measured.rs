//! The measured tables in `data/measured/` (clean BCPack tables plan, step
//! 3): every file loads with the crate's loaders, the pair ranks are
//! permutations, and the BC7 control codes follow the rank rule. No game
//! bytes, and nothing here reads the shipped reference tables.

use anaconda_bcpack::bc1::Window;
use anaconda_bcpack::bc7::{self, Control};
use anaconda_bcpack::bcn;

const WINDOW_SEED: &str = include_str!("../data/measured/bc1_window_seed.json");
const BC3: &str = include_str!("../data/measured/bc3.json");
const BC4: &str = include_str!("../data/measured/bc4.json");
const BC5: &str = include_str!("../data/measured/bc5.json");
const BC7: &str = include_str!("../data/measured/bc7.json");

#[test]
fn bc7_controls_follow_the_rank_rule() {
    let t = bc7::Tables::from_json(BC7).unwrap();
    let rule = bc7::ranked_codes();
    let mut expected = vec![None; 512];
    for &(code, mode, c) in &rule {
        // The rule's controls as they are; modes 0 and 2 measured.
        expected[code] = c.or(t.control[code].filter(|m| m.mode == mode));
    }
    assert_eq!(t.control, expected);
    assert_eq!(t.control.iter().flatten().count(), 285);
    // Measured codes: each partition of modes 0 and 2 once, descending
    // inside each run of the rule, like the ruled modes.
    let mut last = [None::<u8>; 8];
    let mut used = [0u64; 8];
    let mut prev_mode = None;
    for &(code, mode, c) in &rule {
        if prev_mode != Some(mode) {
            last[mode as usize] = None;
            prev_mode = Some(mode);
        }
        if c.is_some() {
            continue;
        }
        let m = t.control[code].unwrap();
        assert_eq!((m.rotation, m.index_selection), (0, 0));
        assert!(
            last[mode as usize].map_or(true, |p| m.partition < p),
            "code {code}"
        );
        last[mode as usize] = Some(m.partition);
        used[mode as usize] |= 1 << m.partition;
    }
    assert_eq!((used[0], used[2]), ((1 << 16) - 1, u64::MAX));
    // The evidence rows name the same controls.
    let v: serde_json::Value = serde_json::from_str(BC7).unwrap();
    let evidence = v["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 80);
    for e in evidence {
        let f = |k: usize| e[k].as_u64().unwrap();
        let c = t.control[bc7::control_code(f(0) as u16, f(1) as u16)].unwrap();
        assert_eq!((c.mode as u64, c.partition as u64), (f(2), f(3)), "{e}");
    }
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
fn measured_window_keeps_the_trusted_seed() {
    let w = Window::from_json(anaconda_bcpack::bc1::MEASURED_WINDOW_JSON).unwrap();
    let seed = Window::from_json(WINDOW_SEED).unwrap();
    let rows: serde_json::Value =
        serde_json::from_str(anaconda_bcpack::bc1::MEASURED_WINDOW_JSON).unwrap();
    let unfitted: Vec<usize> = (0..256).filter(|&s| !w.fitted[s]).collect();
    assert_eq!(unfitted, [0]);
    let mut sources = std::collections::BTreeMap::new();
    for s in 1..256 {
        let source = rows["slots"][s]["source"].as_str().unwrap();
        *sources.entry(source).or_insert(0) += 1;
        if source.starts_with("seed") {
            assert_eq!(w.slots[s], seed.slots[s], "slot {s}");
        }
    }
    // The seed stays where it passes both checks; 76 slots are a guess.
    assert_eq!(sources["seed"], 179);
    assert_eq!(sources.values().sum::<i32>(), 255);
}

#[test]
fn window_seed_has_254_slots() {
    let w = Window::from_json(WINDOW_SEED).unwrap();
    let unfitted: Vec<usize> = (0..256).filter(|&s| !w.fitted[s]).collect();
    // Slot 0 is never read; slot 4 has no seed.
    assert_eq!(unfitted, [0, 4]);
}
