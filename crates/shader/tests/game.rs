//! Reads the shader containers the player's own executables embed, from
//! `ANACONDA_GAME_DIR`. Skipped when it is unset; checks counts only and
//! stores nothing about the game.

use anaconda_harness::require_game;
use anaconda_rdna::{Program, Wave};
use anaconda_shader::container::read;
use anaconda_shader::lower;

/// The step limit the shaders are lowered with: only the stops are read.
const STEP_LIMIT: u32 = 1 << 16;
/// Where a container keeps its part count, after its tag, digest, version
/// and size.
const PARTS_AT: usize = 28;
/// More parts than any container has: other bytes that spell the tag.
const MAX_PARTS: u32 = 64;

#[test]
fn every_shader_container_in_the_executables_reads_and_decodes() {
    let dir = require_game!();
    let mut containers = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            continue;
        }
        let file = std::fs::read(&path).unwrap();
        let tags = file.windows(4).enumerate().filter(|(_, w)| w == b"DXBC");
        for (at, _) in tags {
            let parts = file.get(at + PARTS_AT..at + PARTS_AT + 4);
            let parts = parts.map(|p| u32::from_le_bytes(p.try_into().unwrap()));
            if !parts.is_some_and(|parts| (1..MAX_PARTS).contains(&parts)) {
                continue;
            }
            let shader = read(&file[at..]).unwrap_or_else(|e| panic!("container at {at:#x}: {e}"));
            let decoded = Program::new(&shader.program, Wave::Wave64)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("container at {at:#x}: {e}"));
            let stops = lower(&shader.program, STEP_LIMIT).stops().len();
            eprintln!(
                "container at {at:#x}: hardware stage {}, {} dwords, {} instructions, {stops} the translator stops at",
                shader.hardware_stage,
                shader.program.len(),
                decoded.len()
            );
            containers += 1;
        }
    }
    eprintln!("{containers} shader containers read");
}
