//! The buffer writes of pixels (docs/shader-draw-form.md §12.4 step 138):
//! one of the writing programs for each list of stores and atomics, in a wave
//! of one quad and in one of one lane, lowered to store.

use super::quad::{self, COVERED};
use super::*;
use anaconda_shader::lower_quad;
use anaconda_wave::launch::HELPER_STORE;
use anaconda_wave::store::LaneWrite;
use anaconda_wave::QUAD_LANES;
use std::collections::BTreeMap;

/// The bit of a buffer instruction's first word that asks an atomic for its
/// old value.
const GLC: u32 = 1 << 14;

/// The buffer writes of `program` in order, each's name and the dword it is at.
fn buffer_writes(program: &[u32]) -> Vec<(&'static str, usize)> {
    let (mut at, mut writes) = (0, Vec::new());
    while let Ok((inst, dwords)) = decode_wave(program, at, Wave::Wave64) {
        if LaneWrite::of(&inst, inst.info.name).is_ok() {
            writes.push((inst.info.name, at));
        }
        at += dwords;
    }
    writes
}

/// One of [`writing_programs`] for each list of buffer writes, by it, its
/// atomics returning nothing: those that write in a world of [`worlds`].
fn programs() -> BTreeMap<Vec<&'static str>, Vec<u32>> {
    let quads = worlds(Wave::Wave64, QUAD_LANES);
    let programs = writing_programs().into_iter().filter_map(|mut program| {
        let (names, places): (Vec<_>, Vec<_>) = buffer_writes(&program).into_iter().unzip();
        for (name, at) in names.iter().zip(places) {
            if name.contains("atomic") {
                program[at] &= !GLC;
            }
        }
        let wrote = quads.iter().any(|quad| {
            let mut after = quad.clone();
            let _ = interpreted(&mut after, &program, None);
            after.memory != quad.memory
        });
        wrote.then_some((names, program))
    });
    programs.collect()
}

/// The `held` lanes' waves of every third world of waves of `wave`, as each is
/// a run of its own, as a pixel's that stores: quads covered as [`COVERED`]
/// says, or a lane of its own.
fn worlds(wave: Wave, held: usize) -> Vec<Wave64> {
    let worlds = worlds_of(wave).into_iter().step_by(3);
    let worlds = worlds.flat_map(|world| {
        let mut alone = world.alone(ALONE[2]);
        alone.pixel_quads = true;
        let quads = quad::of(&world).into_iter().zip(COVERED);
        quads.chain([(alone, 1)])
    });
    let storing = worlds.map(|(mut world, exec)| {
        (world.stores, world.exec) = (true, exec);
        world
    });
    storing.filter(|world| world.launched == held).collect()
}

/// Each of [`programs`] for waves of `wave`, by its name, and whether it is
/// under [`WQM`], which makes each covered pixel's helpers active: one of each
/// way a write is lowered is so too, as what stops it there is the same.
fn cases(wave: Wave) -> Vec<(String, Vec<u32>, bool)> {
    let mut first = vec![
        "buffer_atomic_sub",
        "buffer_store_dword",
        "buffer_store_format_xy",
    ];
    let mut cases = Vec::new();
    for (names, program) in programs() {
        let name = names.join(", ");
        if let Some(at) = first.iter().position(|first| *first == names[0]) {
            first.remove(at);
            let program = [&[WQM], &program[..]].concat();
            cases.push((format!("{name}, helpers"), program_of(&program, wave), true));
        }
        cases.push((name, program_of(&program, wave), false));
    }
    assert!(first.is_empty(), "{first:?}");
    cases
}

/// Runs the cases of waves of `wave` that hold `held` lanes on their worlds, on
/// the interpreter and lowered to store, as [`check_written`] does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_pixel_stores(wave: Wave, held: usize, mut run: impl RunWriting) {
    let launch = LaneLaunch {
        wave,
        wide: true,
        stores: true,
        ..QUADS_LAUNCH
    };
    let lower = match held {
        QUAD_LANES => lower_quad,
        _ => lower_lane_with,
    };
    for (name, program, _) in cases(wave) {
        let lowered = lower(&program, STEP_LIMIT, launch);
        check_written(&lowered, &program, worlds(wave, held), &name, &mut run);
    }
}

#[test]
fn a_pixels_buffer_write_runs_or_stops_by_name() {
    // What the WARP check compares.
    for (wave, held) in [Wave::Wave64, Wave::Wave32]
        .into_iter()
        .flat_map(|wave| [1, QUAD_LANES].map(|held| (wave, held)))
    {
        let cases = cases(wave);
        for name in [
            "add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor", "swap", "cmpswap",
        ] {
            let name = format!("buffer_atomic_{name}");
            assert!(
                cases.iter().any(|(names, ..)| names.contains(&name)),
                "{name}"
            );
        }
        for (name, program, helpers) in cases {
            let mut wrote = false;
            for world in worlds(wave, held) {
                let mut after = world.clone();
                let ended = interpreted(&mut after, &program, None);
                let changed = after.memory != world.memory;
                wrote |= changed;
                // One quad is covered whole, and one not at all.
                let stops = helpers && ![0, 0b1111].contains(&world.exec);
                let Err(Error::Refused { refusal, .. }) = ended else {
                    assert!(!stops, "{name}");
                    continue;
                };
                assert_eq!(refusal == HELPER_STORE, stops, "{name}: {refusal}");
                assert!(!stops || !changed, "{name}");
            }
            // A lane's own quad always has helpers.
            assert_eq!(wrote, !helpers || held == QUAD_LANES, "{name}, {held}");
        }
    }
}
