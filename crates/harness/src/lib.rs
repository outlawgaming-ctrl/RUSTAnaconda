//! `anaconda-harness`: tests against the player's game without storing it.
//!
//! A test that needs the game calls [`require_game!`]. It returns the folder
//! named by `ANACONDA_GAME_DIR`, or ends the test early with a "skipped" line
//! when it is unset. With `ANACONDA_REQUIRE_GAME=1` an unset folder fails the
//! test instead, so a run on a machine that has the game cannot pass by skipping.
//!
//! A test that needs a GPU calls [`require_gpu!`] with the expression that
//! makes its device (WARP, the software adapter, counts, so CI runners with
//! no graphics card run it too). An error skips the test with the reason,
//! or fails it with `ANACONDA_REQUIRE_GPU=1`. The harness itself never
//! touches a GPU: the caller says how to make one. A test that needs DXC
//! calls [`require_dxc!`] the same way, with `ANACONDA_REQUIRE_DXC`.
//!
//! What such a test checks is a property of the game's files or of our
//! output: a SHA-256, a count, a size. Expected values that would describe
//! the game (an executable's hash, a file count) live in the local work
//! folder or in `games/<sha256>/`, never as pictures (DATA-RULES.md).

use anaconda_switch::Switches;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Size of the read buffer when hashing large game files.
const HASH_CHUNK_BYTES: usize = 1 << 20;

/// What a test should do about the game folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameDir {
    /// The folder exists: run the test against it.
    Found(PathBuf),
    /// Not set and not required: skip, saying why.
    Skip(String),
    /// Required but missing, or set to something that is not a folder.
    Fail(String),
}

/// Decides [`GameDir`] from the run's switches.
pub fn game_dir(switches: &Switches) -> GameDir {
    let required = switches.flag("ANACONDA_REQUIRE_GAME");
    match switches.text("ANACONDA_GAME_DIR") {
        Some(dir) => {
            let path = PathBuf::from(dir);
            if path.is_dir() {
                GameDir::Found(path)
            } else {
                GameDir::Fail(format!("ANACONDA_GAME_DIR={dir:?} is not a folder"))
            }
        }
        None if required => {
            GameDir::Fail("ANACONDA_REQUIRE_GAME=1 but ANACONDA_GAME_DIR is not set".to_string())
        }
        None => GameDir::Skip("skipped: set ANACONDA_GAME_DIR to run this test".to_string()),
    }
}

/// Gives the game folder to a test, or skips or fails it (see the crate
/// docs). Use at the top of a `#[test]` function that returns `()`.
#[macro_export]
macro_rules! require_game {
    () => {{
        let switches = $crate::switches_for_tests();
        match $crate::game_dir(&switches) {
            $crate::GameDir::Found(dir) => dir,
            $crate::GameDir::Skip(why) => {
                eprintln!("{why}");
                return;
            }
            $crate::GameDir::Fail(why) => panic!("{why}"),
        }
    }};
}

/// What a test should do about the GPU (or other tool, such as DXC) it
/// tried to make.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gpu<T> {
    /// It was made: run the test with it.
    Made(T),
    /// None could be made and none is required: skip, saying why.
    Skip(String),
    /// None could be made but its require switch (`ANACONDA_REQUIRE_GPU`,
    /// `ANACONDA_REQUIRE_DXC`) asks for one.
    Fail(String),
}

/// Decides [`Gpu`] from the run's switches and the attempt to make one.
pub fn gpu_check<T>(switches: &Switches, made: Result<T, String>) -> Gpu<T> {
    need_check(switches, "ANACONDA_REQUIRE_GPU", "no GPU", made)
}

/// Decides what a test does about something it needs, `made` or not:
/// [`Gpu::Made`] when made, else [`Gpu::Skip`] saying `missing` and why,
/// or [`Gpu::Fail`] when the flag switch `require` is set.
pub fn need_check<T>(
    switches: &Switches,
    require: &str,
    missing: &str,
    made: Result<T, String>,
) -> Gpu<T> {
    match made {
        Ok(gpu) => Gpu::Made(gpu),
        Err(why) if switches.flag(require) => {
            Gpu::Fail(format!("{require}=1 but {missing}: {why}"))
        }
        Err(why) => Gpu::Skip(format!("skipped: {missing} ({why})")),
    }
}

/// Gives a test the GPU `$make` builds (an expression of type
/// `Result<T, String>`), or skips or fails it (see the crate docs). Use at
/// the top of a `#[test]` function that returns `()`.
#[macro_export]
macro_rules! require_gpu {
    ($make:expr) => {
        $crate::require!($crate::gpu_check(&$crate::switches_for_tests(), $make))
    };
}

/// Gives a test DXC as `$loaded` loads it (an expression of type
/// `Result<T, E>` with `E` displayable, as `gpu::dxc::loaded()`), or skips
/// the test with the reason, or fails it with `ANACONDA_REQUIRE_DXC=1`.
/// Use at the top of a `#[test]` function that returns `()`.
#[macro_export]
macro_rules! require_dxc {
    ($loaded:expr) => {
        $crate::require!($crate::need_check(
            &$crate::switches_for_tests(),
            "ANACONDA_REQUIRE_DXC",
            "DXC not available",
            $loaded.map_err(|e| e.to_string()),
        ))
    };
}

/// The value of a [`Gpu`] check, or returns from the test after saying
/// why it skips, or panics when it fails. Shared by [`require_gpu!`] and
/// [`require_dxc!`].
#[doc(hidden)]
#[macro_export]
macro_rules! require {
    ($check:expr) => {{
        match $check {
            $crate::Gpu::Made(made) => made,
            $crate::Gpu::Skip(why) => {
                eprintln!("{why}");
                return;
            }
            $crate::Gpu::Fail(why) => panic!("{why}"),
        }
    }};
}

/// The process's switches, for tests. Panics on a bad environment: a test
/// run with a misspelled switch must not pass by ignoring it.
pub fn switches_for_tests() -> Switches {
    Switches::from_env().unwrap_or_else(|e| panic!("{e}"))
}

/// SHA-256 of a file, as lowercase hex.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// Number of files and their total size under a folder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub files: u64,
    pub bytes: u64,
}

/// Counts every file under `dir`, following no symbolic links.
pub fn census(dir: &Path) -> io::Result<Census> {
    let mut total = Census::default();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(d) = pending.pop() {
        for entry in std::fs::read_dir(&d)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", d.display())))?
        {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                total.files += 1;
                total.bytes += entry.metadata()?.len();
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anaconda_switch::REGISTRY;

    fn switches(pairs: &[(&str, &str)]) -> Switches {
        Switches::from_vars(
            REGISTRY,
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())),
        )
        .unwrap()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("anaconda-harness-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn unset_skips_unless_required() {
        assert!(matches!(game_dir(&switches(&[])), GameDir::Skip(_)));
        assert!(matches!(
            game_dir(&switches(&[("ANACONDA_REQUIRE_GAME", "1")])),
            GameDir::Fail(_)
        ));
    }

    #[test]
    fn a_missing_gpu_skips_unless_required() {
        let none: Result<(), String> = Err("no adapter".into());
        assert_eq!(
            gpu_check(&switches(&[]), none.clone()),
            Gpu::Skip("skipped: no GPU (no adapter)".into())
        );
        let required = switches(&[("ANACONDA_REQUIRE_GPU", "1")]);
        assert!(matches!(gpu_check(&required, none), Gpu::Fail(m) if m.contains("no adapter")));
        assert_eq!(gpu_check(&required, Ok(7)), Gpu::Made(7));
    }

    #[test]
    fn a_missing_dxc_skips_unless_required() {
        let none: Result<(), String> = Err("no dxcompiler.dll".into());
        let check =
            |s: &Switches, made| need_check(s, "ANACONDA_REQUIRE_DXC", "DXC not available", made);
        assert_eq!(
            check(&switches(&[]), none.clone()),
            Gpu::Skip("skipped: DXC not available (no dxcompiler.dll)".into())
        );
        let required = switches(&[("ANACONDA_REQUIRE_DXC", "1")]);
        assert!(
            matches!(check(&required, none), Gpu::Fail(m) if m.contains("ANACONDA_REQUIRE_DXC=1"))
        );
        assert_eq!(check(&required, Ok(())), Gpu::Made(()));
    }

    #[test]
    fn the_gpu_macro_skips_by_returning() {
        // The macro reads this test process's switches. With
        // ANACONDA_REQUIRE_GPU=1 (as CI runs) it panics instead, as it
        // should: that branch is gpu_check's, tested above, so only the
        // skip is tested here.
        if switches_for_tests().flag("ANACONDA_REQUIRE_GPU") {
            return;
        }
        fn body(ran_on: &mut bool) {
            let _gpu: () = require_gpu!(Err::<(), String>("none here".into()));
            *ran_on = true;
        }
        let mut ran_on = false;
        body(&mut ran_on);
        assert!(!ran_on, "a missing GPU returns before the test's body");
    }

    #[test]
    fn a_missing_folder_fails_even_when_not_required() {
        let s = switches(&[("ANACONDA_GAME_DIR", "/no/such/folder/anaconda")]);
        assert!(matches!(game_dir(&s), GameDir::Fail(m) if m.contains("not a folder")));
    }

    #[test]
    fn an_existing_folder_is_found() {
        let d = temp_dir("found");
        let s = switches(&[("ANACONDA_GAME_DIR", d.to_str().unwrap())]);
        assert_eq!(game_dir(&s), GameDir::Found(d.clone()));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn sha256_of_known_input() {
        let d = temp_dir("sha");
        let f = d.join("abc.bin");
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(sha256_file(&d.join("missing")).is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn census_counts_nested_files() {
        let d = temp_dir("census");
        std::fs::create_dir_all(d.join("a/b")).unwrap();
        std::fs::write(d.join("x"), [0u8; 3]).unwrap();
        std::fs::write(d.join("a/b/y"), [0u8; 5]).unwrap();
        assert_eq!(census(&d).unwrap(), Census { files: 2, bytes: 8 });
        std::fs::remove_dir_all(d).unwrap();
    }
}
