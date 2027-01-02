//! The image writes of pixels (docs/shader-draw-form.md §12.4 step 124):
//! each store and atomic of the other image programs, in a wave of one quad
//! and in one of one lane.

use super::integer::{self, EDGES};
use super::*;
use crate::corpus::{program_of, QUADS_LAUNCH};
use anaconda_wave::image::FORMAT_32_UINT;
use anaconda_wave::launch::HELPER_STORE;
use anaconda_wave::store::PIXEL_RETURN;
use std::collections::BTreeMap;

/// `s_wqm_b64 exec, exec`: a helper active beside each covered pixel.
const WITH_HELPERS: u32 = 0xbefe_0a7e;
/// EXEC as each of [`quad::of`]'s quads is launched: all its pixels covered,
/// those of its left half, and none.
const COVERED: [u64; quad::QUADS.len()] = [0b1111, 0b0101, 0];

/// A program, its name, and a pixel's wave it runs in.
type Written = (Vec<u32>, String, Wave64);

/// `program` with no atomic of it returning: each MIMG word's GLC bit off.
fn returning_nothing(program: &[u32]) -> Vec<u32> {
    let silent = |&word: &u32| match word >> 26 {
        0b11_1100 => word & !(1 << 13),
        _ => word,
    };
    program.iter().map(silent).collect()
}

/// Each store and atomic on an image of 32-bit whole numbers, one that returns
/// also as one that does not, and each store to one of floats or through a null
/// view, inside the image and past its edges, alone and under [`WITH_HELPERS`], in waves of size
/// `size`: of each quad [`COVERED`] says, and of one lane.
fn runs(size: Wave) -> Vec<Written> {
    let mut whole = integer::runs();
    whole.retain(|(_, name, _)| {
        let writes = name.contains("store") || name.contains("atomic");
        let place = name.ends_with("inside") || name.ends_with(EDGES);
        writes && place && name.contains(&format!("format {FORMAT_32_UINT},"))
    });
    let silent = whole.iter().filter(|(_, name, _)| name.contains(" glc"));
    let silent = silent.map(|(program, name, world)| {
        let name = name.replace(" glc", "");
        (returning_nothing(program), name, world.clone())
    });
    let silent = silent.filter(|(_, name, _)| whole.iter().all(|(_, had, _)| had != name));
    let silent: Vec<Written> = silent.collect();
    let floats = super::runs().into_iter().chain(shaped_runs());
    let floats = floats.chain(null::runs()).filter(|(_, name, _)| {
        // One image's: through a null view an atomic has no form.
        name.starts_with("image_store") && !name.contains(", image_")
    });
    let mut runs = Vec::new();
    for (program, name, world) in whole.into_iter().chain(silent).chain(floats) {
        let world = waves_of(&world, size).swap_remove(0);
        let quads = quad::of(&world).into_iter().zip(COVERED);
        let quads = quads.map(|(mut quad, exec)| {
            quad.exec = exec;
            quad
        });
        let mut alone = world.alone(ALONE[0]);
        (alone.pixel_quads, alone.writable, alone.exec) = (true, false, 1);
        let waves: Vec<Wave64> = quads.chain([alone]).collect();
        for helpers in [false, true] {
            let before = [WITH_HELPERS];
            let program = [&before[..helpers.into()], &program].concat();
            runs.extend(waves.iter().map(|wave| {
                let (lanes, exec) = (wave.launched, wave.exec);
                let name = format!("{name}, {lanes} lanes, {exec:#b}, helpers {helpers}");
                (program_of(&program, size), name, wave.clone())
            }));
        }
    }
    runs
}

/// Checks each of [`runs`] through `run` in waves of size `wave`: each leaves
/// its wave and the image as the interpreter does.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_pixel_writes(wave: Wave, run: &mut Run) {
    let launch = LaneLaunch {
        wave,
        ..QUADS_LAUNCH
    };
    for (program, name, world) in runs(wave) {
        let lowered = match world.launched {
            QUAD_LANES => lower_quad(&program, STEP_LIMIT, launch),
            _ => lower_lane_with(&program, STEP_LIMIT, launch),
        };
        let left = compared(&lowered, &program, std::slice::from_ref(&world), run);
        let want = texels_left(&lowered, &program, &world);
        assert_eq!(left, want, "{name}: the images");
    }
}

#[test]
fn a_pixels_image_write_runs_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    for size in [Wave::Wave64, Wave::Wave32] {
        let mut written = 0;
        // Each access of whole numbers that runs, and how many waves it wrote in.
        let mut counted = BTreeMap::new();
        for (program, name, world) in runs(size) {
            let mut wave = world.clone();
            let ended = match interpreted(&mut wave, &program, None) {
                Ok(_) => Ok(()),
                Err(Error::Refused { refusal, .. }) => Err(refusal),
                Err(other) => panic!("{name}: {other:?}"),
            };
            let none = name.contains("no image") || name.contains("another image's T#");
            // One quad is covered whole, and one not at all.
            let helped = name.ends_with("true") && ![0, 0b1111].contains(&world.exec);
            // A lane alone stops for its helpers before it looks further, and a
            // program of two accesses at its store, which no branch passes.
            let first = world.launched == 1 || name.contains(", image_");
            let want = if name.contains(" glc") && !(helped && first) {
                Err(PIXEL_RETURN)
            } else if helped {
                Err(HELPER_STORE)
            } else if none && world.exec != 0 {
                Err(NOT_GIVEN)
            } else {
                Ok(())
            };
            assert_eq!(ended, want, "{name}, {size:?}");
            let changed = wave.images.iter().zip(&world.images);
            let changed = changed.filter(|(after, before)| after.texels != before.texels);
            let changed = changed.count();
            written += changed;
            let idle = want.is_err() || world.exec == 0;
            assert!(!name.contains(ROW) || idle || changed > 0, "{name}");
            if let (true, Some((access, _))) = (want.is_ok(), name.split_once(", format")) {
                *counted.entry(access.to_string()).or_insert(0) += changed;
            }
            // The program of two has stored when its atomic stops.
            let whole = want.is_err() && !name.contains(", image_");
            assert!(!whole || wave.images == world.images, "{name}");
        }
        assert!(written > 20, "{size:?}: {written} wrote");
        assert!(counted.values().all(|&wrote| wrote > 0), "{counted:?}");
        assert!(counted.len() > 15, "{counted:?}");
    }
}
