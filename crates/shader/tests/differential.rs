//! The lowered shaders against the interpreter (design.md §5 step 5:
//! "tested with generated shaders for each cross-lane operation").
//!
//! [`corpus`] holds the programs, the waves they start from and the
//! comparison. Running a shader needs a GPU: on Windows the programs run
//! on WARP, the software adapter, so CI needs no hardware ([`warp`]). What
//! needs none is checked everywhere.

mod corpus;
#[cfg(windows)]
mod warp;

use anaconda_shader::{lower, Stop};
use anaconda_wave::scalar::{EXEC_OPS, PURE};
use anaconda_wave::vector::{Lanewise, COMPARES, LANEWISE};
use anaconda_wave::{Error, LANES};

/// Instructions in the interpreter's tests when this was written; the
/// corpus reads them from that file's source, and a change of its layout
/// must not quietly drop any.
const INTERPRETER_INSTRUCTIONS: usize = 243;
/// How the function of a shader's first instruction starts.
const INSTRUCTIONS: &str = "uint2 at_";

#[test]
fn the_corpus_is_the_interpreters_tests_and_every_program_lowers() {
    let programs = corpus::programs();
    let read = programs.len() - corpus::FLOWS.len();
    assert!(
        read >= INTERPRETER_INSTRUCTIONS,
        "{read} programs read from the interpreter's tests"
    );
    let mut named = String::new();
    for program in &programs {
        let lowered = lower(program, corpus::STEP_LIMIT);
        for stop in lowered.stops() {
            assert!(
                !matches!(stop, Stop::NotLowered { .. }),
                "{program:#x?}: the interpreter runs what the translator does not: {stop}"
            );
        }
        // Only the program's own instructions: the helpers before them
        // define every name.
        let (_, instructions) = lowered.hlsl.split_once(INSTRUCTIONS).unwrap_or_default();
        named += instructions;
    }
    // Every opcode of the interpreter's tables is run by some program, as
    // a call of the shader function of its name.
    let tables = PURE.iter().map(|(name, _)| *name);
    let tables = tables.chain(EXEC_OPS.iter().map(|(name, _, _)| *name));
    // `v_cndmask_b32` is a choice the shader writes out, not a function.
    let functions = LANEWISE
        .iter()
        .filter(|(_, op)| !matches!(op, Lanewise::Select));
    let tables = tables.chain(functions.map(|(name, _)| *name));
    for name in tables {
        assert!(named.contains(&format!(" {name}(")), "{name}: no program");
    }
    for (name, _) in COMPARES {
        assert!(
            named.contains(&format!("cmp_{name}(")),
            "{name}: no program"
        );
    }
}

#[test]
fn a_shader_names_each_stop_as_the_interpreter_does() {
    // However a wave stops on the interpreter, but for the step limit,
    // the shader has that stop to give.
    let worlds = corpus::worlds();
    for program in corpus::programs() {
        let lowered = lower(&program, corpus::STEP_LIMIT);
        for world in &worlds {
            let limit = u64::from(corpus::STEP_LIMIT);
            let stopped = match world.clone().run(&program, limit) {
                Err(Error::StepLimit { .. }) | Ok(_) => continue,
                Err(stopped) => Stop::Program(stopped),
            };
            assert!(
                lowered.stops().contains(&stopped),
                "{program:#x?}: {stopped} is not in {:?}",
                lowered.stops()
            );
        }
    }
}

#[test]
fn every_world_reads_its_memory_through_the_descriptor_it_builds() {
    for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
        let dwords = wave.memory.dwords.clone();
        wave.run(corpus::READ_MEMORY, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        let read = [wave.sgprs[4], wave.sgprs[5], wave.sgprs[0]];
        assert_eq!(read, [dwords[64], dwords[255], dwords[0]], "world {index}");
    }
}

#[test]
fn every_lane_of_a_world_runs_the_vertex_shape_and_exports_what_it_loaded() {
    let mut loaded = 0;
    for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
        let before = wave.clone();
        wave.run(corpus::VERTEX_SHAPE, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        for lane in (0..LANES).filter(|lane| before.exec >> lane & 1 == 1) {
            let first = (before.vgpr(0, lane) & 0x3f0) as usize / 4;
            let dwords = &before.memory.dwords;
            let read: Vec<u32> = (1..8).map(|reg| wave.vgpr(reg, lane)).collect();
            let want: Vec<u32> = [&dwords[first..first + 3], &dwords[first..first + 4]].concat();
            assert_eq!(read, want, "world {index} lane {lane}");
            loaded += 1;
        }
        assert_eq!(
            wave.exports.len(),
            2,
            "world {index}: position and parameter"
        );
    }
    assert!(loaded > 0, "no world has a lane active");
}

#[test]
fn the_worlds_differ_where_the_instructions_look() {
    let worlds = corpus::worlds();
    let execs: Vec<u64> = worlds.iter().map(|wave| wave.exec).collect();
    assert!(execs.contains(&0), "no lane");
    assert!(execs.contains(&u64::MAX), "every lane");
    assert!(
        execs.iter().any(|exec| *exec as u32 == 0 && *exec != 0),
        "only the high half"
    );
    assert!(
        execs
            .iter()
            .any(|exec| exec >> u32::BITS == 0 && *exec != 0),
        "only the low half"
    );
}
