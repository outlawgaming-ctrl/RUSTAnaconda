//! The host under the regression runner: holds the runner's program contract
//! (switches in, frames and summary out, exit 0) to the real host, headless
//! and with the stand-in title only.

use anaconda_regress::{Runner, TestCase};
use std::fs;
use std::path::{Path, PathBuf};

/// A made-up executable hash: the per-game folder name.
const SHA: &str = "00000000000000000000000000000000000000000000000000000000000000bb";
/// Frames the stand-in runs before its first dropped draw, and a run long
/// enough to reach it.
const FRAMES_WITHOUT_HATCH: &str = "20";
const FRAMES_WITH_HATCH: &str = "40";

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("anaconda-host-regress-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn runner(root: &Path, frames: &str, bless: bool) -> Runner {
    Runner {
        program: env!("CARGO_BIN_EXE_anaconda-host").into(),
        program_args: vec!["--synthetic".into(), frames.into()],
        work: root.join("work"),
        bless,
    }
}

#[test]
fn the_host_follows_the_runner_contract() {
    let root = scratch();
    let dir = root.join("games").join(SHA).join("tests").join("standin");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("test.toml"),
        "frames = [5, 19]\n[tolerance]\nchannel = 0\nmax_bad_fraction = 0.0\n",
    )
    .unwrap();
    let t = TestCase::from_dir(&dir).unwrap();

    let o = runner(&root, FRAMES_WITHOUT_HATCH, true).run(&t);
    assert!(o.passed() && o.blessed.len() == 2, "{o:?}");
    let o = runner(&root, FRAMES_WITHOUT_HATCH, false).run(&t);
    assert!(o.passed() && o.blessed.is_empty(), "{o:?}");

    // The stand-in drops a draw on frame 29: the same frames, but a hatch.
    let o = runner(&root, FRAMES_WITH_HATCH, false).run(&t);
    assert!(o.error.is_none(), "{o:?}");
    assert!(o.frames.iter().all(|f| f.passes()), "{o:?}");
    assert_eq!(o.hatches.len(), 1, "{o:?}");
    assert!(o.hatches[0].starts_with("hatch.DrawDropped"), "{o:?}");
    fs::remove_dir_all(&root).unwrap();
}
