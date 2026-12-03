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

use anaconda_shader::{lower, lower_lane, Lowered, Stop};
use anaconda_wave::launch::{packing_difference, CROSSES_UNLAUNCHED, LANE_NOT_LAUNCHED};
use anaconda_wave::scalar::{EXEC_OPS, PURE};
use anaconda_wave::vector::{Lanewise, COMPARES, LANEWISE};
use anaconda_wave::{Error, Refusal, LANES};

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
        let lane_form = lower_lane(program, corpus::STEP_LIMIT);
        for stop in lowered.stops().iter().chain(lane_form.stops()) {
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
    // the shader has that stop to give: a whole wave in the wave form, and
    // a lane alone in the form of one lane.
    type Form = fn(&[u32], u32) -> Lowered;
    let forms: [(Form, _); 2] = [
        (lower, corpus::worlds()),
        (lower_lane, corpus::lone_worlds()),
    ];
    for program in corpus::programs() {
        for (form, worlds) in &forms {
            let lowered = form(&program, corpus::STEP_LIMIT);
            let launched = lowered.layout.lanes();
            for world in worlds {
                let limit = u64::from(corpus::STEP_LIMIT);
                let stopped = match world.clone().run(&program, limit) {
                    Err(Error::StepLimit { .. }) | Ok(_) => continue,
                    Err(stopped) => Stop::Program(stopped),
                };
                assert!(
                    lowered.stops().contains(&stopped),
                    "{program:#x?}, {launched} lanes: {stopped} is not in {:?}",
                    lowered.stops()
                );
            }
        }
    }
}

/// How many lanes alone of the worlds end `program` with `refusal`, and
/// how many run it whole.
fn alone(program: &[u32], refusal: Refusal) -> (usize, usize) {
    let runs = corpus::lone_worlds().into_iter().map(|mut lane| {
        assert_eq!(lane.launched, 1);
        lane.run(program, u64::from(corpus::STEP_LIMIT))
    });
    let (mut refused, mut whole) = (0, 0);
    for ran in runs {
        match ran {
            Err(Error::Refused { refusal: why, .. }) if why == refusal => refused += 1,
            Ok(_) => whole += 1,
            Err(_) => {}
        }
    }
    (refused, whole)
}

#[test]
fn lanes_alone_run_the_shapes_and_stop_where_a_wave_of_one_lane_must() {
    let lanes = corpus::lone_worlds().len();
    assert_eq!(lanes, corpus::worlds().len() * corpus::ALONE.len());
    // The vertex shape runs in every lane; the pixel shape where the
    // world's M0 is its primitive mask and no NaN is packed.
    assert_eq!(alone(corpus::VERTEX_SHAPE, LANE_NOT_LAUNCHED), (0, lanes));
    let (_, pixels) = alone(corpus::PIXEL_SHAPE, LANE_NOT_LAUNCHED);
    assert!(pixels > lanes / 4, "{pixels} of {lanes}");
    // s_mov_b64 exec, -1 then a lane instruction: no lane alone runs it.
    let widened = [0xbefe_04c1, 0x7e02_0287, 0xbf81_0000];
    assert_eq!(alone(&widened, LANE_NOT_LAUNCHED), (lanes, 0));
    // ds_swizzle_b32 onto its own source: whatever the lane holds.
    let crossing = [0xd8d4_401f, 0x0000_0000, 0xbf81_0000];
    assert_eq!(alone(&crossing, CROSSES_UNLAUNCHED), (lanes, 0));
    for program in [&widened[..], &crossing] {
        assert!(corpus::programs().iter().any(|p| p == program));
    }
}

#[test]
fn a_lane_of_the_shapes_hands_on_the_same_alone_as_in_its_wave() {
    for (name, shape) in [
        ("vertex", corpus::VERTEX_SHAPE),
        ("pixel", corpus::PIXEL_SHAPE),
    ] {
        let mut compared = 0;
        for (index, world) in corpus::worlds().iter().enumerate() {
            match packing_difference(shape, world, u64::from(corpus::STEP_LIMIT)) {
                Ok(lane) => {
                    assert_eq!(lane, None, "{name} shape, world {index}");
                    compared += usize::from(world.exec != 0);
                }
                // A world whose M0 is not its mask, or that packs a NaN.
                Err(Error::Refused { .. }) => {}
                Err(other) => panic!("{name} shape, world {index}: {other}"),
            }
        }
        assert!(compared > 1, "{name} shape: {compared} worlds compared");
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
