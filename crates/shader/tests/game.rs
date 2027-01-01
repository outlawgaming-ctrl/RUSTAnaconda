//! Reads the shader containers the player's own executables embed, from
//! `ANACONDA_GAME_DIR`. Skipped when it is unset; checks counts only and
//! stores nothing about the game.

use anaconda_harness::require_game;
use anaconda_pipeline::dxbc::{DXBC_TAG, PART_COUNT_AT};
use anaconda_rdna::{Program, Wave};
use anaconda_shader::container::{evidence_line, read, VERTEX_STAGE};
use anaconda_shader::input::{signature, signature_differs};
use anaconda_shader::{lower_lane_with, lower_sized, survey_inputs, LaneLaunch, Stop};
use anaconda_wave::launch::{CROSSES_UNLAUNCHED, MASK_AS_NUMBER};
use anaconda_wave::Error;

/// The step limit the shaders are lowered with: only the stops are read.
const STEP_LIMIT: u32 = 1 << 16;
/// More parts than any container has: other bytes that spell the tag.
const MAX_PARTS: u32 = 64;

#[test]
fn every_shader_container_in_the_executables_reads_and_decodes() {
    let dir = require_game!();
    let mut containers = 0;
    // The launch maps read (§9.9 step 8): taken, or refused by reason.
    let mut maps = std::collections::BTreeMap::<String, usize>::new();
    // The vertex input census (vertex fetch 2a): each vertex shader's input
    // record and signature, taken or refused by name, and the records that
    // differ from their signature. A refusal says a rule of F1 is wrong.
    let mut inputs = std::collections::BTreeMap::<&str, usize>::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            continue;
        }
        let file = std::fs::read(&path).unwrap();
        let tags = file.windows(4).enumerate().filter(|(_, w)| w == &DXBC_TAG);
        for (at, _) in tags {
            let parts = file.get(at + PART_COUNT_AT..at + PART_COUNT_AT + 4);
            let parts = parts.map(|p| u32::from_le_bytes(p.try_into().unwrap()));
            if !parts.is_some_and(|parts| (1..MAX_PARTS).contains(&parts)) {
                continue;
            }
            let shader = read(&file[at..]).unwrap_or_else(|e| panic!("container at {at:#x}: {e}"));
            // A vertex record that calls a fetch holds no wave size.
            let wave = shader.evidence.marked_wave().unwrap_or(Wave::Wave64);
            let decoded = Program::new(&shader.program, wave)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("container at {at:#x}: {e}"));
            let stops = lower_sized(&shader.program, wave, STEP_LIMIT).stops().len();
            // The instructions a draw's form of one lane never runs.
            let launch = LaneLaunch {
                wave,
                ..LaneLaunch::default()
            };
            let lane = lower_lane_with(&shader.program, STEP_LIMIT, launch);
            let never = lane.stops().iter().filter_map(|stop| match stop {
                Stop::Program(Error::Refused {
                    instruction,
                    refusal,
                    ..
                }) if [CROSSES_UNLAUNCHED, MASK_AS_NUMBER].contains(refusal) => Some(instruction),
                _ => None,
            });
            let never: Vec<_> = never.collect();
            eprintln!(
                "container at {at:#x}: hardware stage {}, {} dwords, {} instructions, {stops} the translator stops at; one lane never runs {never:?}",
                shader.hardware_stage,
                shader.program.len(),
                decoded.len()
            );
            // The survey goes on past the stops: it reaches no less than
            // lowering does, and names no stop lowering does not have.
            let found = survey_inputs(&shader.program, wave, None);
            assert!(found.first_stops.len() <= stops, "container at {at:#x}");
            eprintln!("container at {at:#x}: survey: {found}");
            // Every record seen names its own slot, and a pixel record's
            // export table reads.
            let evidence = &shader.evidence;
            let stage = evidence.record_stage().map(usize::from);
            assert_eq!(stage, Ok(shader.hardware_stage), "container at {at:#x}");
            let patches = shader.export_patches();
            assert!(patches.is_ok(), "container at {at:#x}: {patches:?}");
            eprintln!("container at {at:#x}: {}", evidence_line(&shader));
            let map = match evidence.launch_sgprs() {
                Ok(_) => "taken".to_string(),
                Err(why) => why.to_string(),
            };
            *maps.entry(map).or_default() += 1;
            if shader.hardware_stage == VERTEX_STAGE {
                let record = evidence.input_record();
                let elements = match &evidence.isg1 {
                    Ok(Some(isg1)) => Some(signature(isg1)),
                    _ => None,
                };
                let outcomes = [
                    match &record {
                        Ok(Some(_)) => "record",
                        Ok(None) => "no fetch",
                        Err(why) => why.name(),
                    },
                    match &elements {
                        Some(Ok(_)) => "signature",
                        Some(Err(why)) => why.name(),
                        None => "no signature",
                    },
                ];
                for outcome in outcomes {
                    *inputs.entry(outcome).or_default() += 1;
                }
                if let (Ok(record), Some(Ok(elements))) = (&record, &elements) {
                    if signature_differs(record.as_ref(), elements) {
                        *inputs.entry("SignatureDiffers").or_default() += 1;
                    }
                }
            }
            containers += 1;
        }
    }
    eprintln!(
        "{containers} shader containers read; launch maps: {maps:?}; vertex inputs: {inputs:?}"
    );
}
