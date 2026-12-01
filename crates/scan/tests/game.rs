//! Scans the player's own executables from `ANACONDA_GAME_DIR`. Ignored by
//! default (run with `--ignored`), and skipped when the folder is unset;
//! checks counts only and stores nothing about the game.

use anaconda_harness::require_game;
use anaconda_loader::Executable;
use anaconda_scan::dvrt::DvrtCheck;
use anaconda_scan::site::SpecialKind;
use anaconda_scan::{scan, Caps};

/// Least share of the exception table's function bytes the walk must
/// decode, in thousandths.
const MIN_FUNCTION_COVERAGE_PER_MILLE: u64 = 990;
const PER_MILLE: u64 = 1000;

#[test]
#[ignore = "reads the game: run with --ignored and ANACONDA_GAME_DIR set"]
fn every_executable_in_the_game_folder_scans() {
    let dir = require_game!();
    let exes: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")))
        .collect();
    assert!(!exes.is_empty(), "no .exe in {}", dir.display());
    for path in exes {
        let name = path.display();
        let file = std::fs::read(&path).unwrap();
        let exe = Executable::parse(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
        let s = scan(&exe, &Caps::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let c = &s.coverage;
        assert!(
            c.function_covered * PER_MILLE >= c.function_bytes * MIN_FUNCTION_COVERAGE_PER_MILLE,
            "{name}: function coverage {}/{}",
            c.function_covered,
            c.function_bytes
        );
        let syscalls = s
            .sites
            .special
            .iter()
            .filter(|x| matches!(x.kind, SpecialKind::Syscall | SpecialKind::Sysenter))
            .count();
        assert_eq!(syscalls, 0, "{name}: direct system calls");
        if let DvrtCheck::Compared(m) = &s.dvrt {
            assert_eq!(
                m.imports.missed_count, 0,
                "{name}: DVRT import sites the walk missed"
            );
        }
        eprintln!(
            "{name}: {} instructions, coverage {}/{} code and {}/{} function bytes, {} TEB, {} ISA, {} special, {} import sites",
            s.walk.instructions.total(),
            c.code_covered,
            c.code_bytes,
            c.function_covered,
            c.function_bytes,
            s.sites.teb.len(),
            s.sites.isa.len(),
            s.sites.special.len(),
            s.sites.iat.len()
        );
    }
}
