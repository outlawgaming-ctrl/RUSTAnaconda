//! Loads the player's own executables from `ANACONDA_GAME_DIR`. Skipped
//! when it is unset; checks counts only and stores nothing about the game.

use anaconda_harness::require_game;
use anaconda_loader::unwind::{census, MAX_CHAIN_DEPTH};
use anaconda_loader::Executable;

#[test]
fn every_executable_in_the_game_folder_loads() {
    let dir = require_game!();
    let exes: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")))
        .collect();
    assert!(!exes.is_empty(), "no .exe in {}", dir.display());
    for path in exes {
        let file = std::fs::read(&path).unwrap();
        let exe = Executable::parse(&file).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(!exe.imports.is_empty(), "{}: no imports", path.display());
        exe.map(exe.image_base).unwrap();
        if !exe.relocations.is_empty() {
            // Moving the image must work too: titles are placed by the host.
            const MOVED_BASE: u64 = 0x7ff6_0000_0000;
            exe.map(MOVED_BASE).unwrap();
        }
        // Every function's unwind info parses, chains included.
        let unwind = census(&exe, &exe.functions, MAX_CHAIN_DEPTH)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        eprintln!(
            "{}: {} sections, {} import DLLs, {} relocations, {} functions ({} with a handler)",
            path.display(),
            exe.sections.len(),
            exe.imports.len() + exe.delay_imports.len(),
            exe.relocations.len(),
            unwind.functions,
            unwind.with_handler()
        );
    }
}
