//! The image accesses through views of no resource (docs/shader-draw-form.md
//! §12.4 step 122), whose T#s the host makes ([`Shape::null`]). They run as
//! [`super::SHAPED`]'s do.

use super::address::{addressed, apart, of_levels, ADDRESSED, SIZES, THROUGH};
use super::integer::ACCESSED;
use super::*;
use anaconda_wave::image::TEXTURE_FORM;

/// The name of the worlds whose T# is the null view's but for its mark.
const UNMARKED: &str = "an image at address 0";

/// The runs [`check_nulls`] makes: every access of the other lists through the
/// null view of its shape, at texels and between them, and the size of a null
/// view and of an image at address 0.
pub(super) fn runs() -> Vec<(Vec<u32>, String, Wave64)> {
    let plane = ACCESSES.iter().map(|access| (Shape::Plane, access));
    let shaped = [&SHAPED[..], &ADDRESSED, &ACCESSED, &COMPARES];
    let shaped = shaped.into_iter().flatten();
    let all = plane.chain(shaped.map(|(shape, access)| (*shape, access)));
    let mut runs = Vec::new();
    for (shape, access) in all {
        let null = Image {
            t: shape.null(),
            width: 1,
            height: 1,
            depth: 1,
            texels: [[0; CHANNELS]].into(),
        };
        let mut run = |name: &str, world| {
            let name = format!("{}, {shape:?}, {name}", access.name);
            runs.push((access.program(), name, world));
        };
        if !access.samples() {
            let given = access.name.contains("image_load_mip ");
            let at = of_levels(Texture::of(null.t), given);
            run("edges", addressed(access, &null, THROUGH[0].1, at));
            continue;
        }
        // Not the anisotropic one, which needs a footprint.
        for (sampler, s) in &THROUGH[..3] {
            run(sampler, addressed(access, &null, *s, apart));
        }
    }
    let null = Shape::Plane.null();
    for (access, (name, t)) in SIZES.iter().flat_map(|size| {
        let worlds = [("a null view", null), (UNMARKED, Texture::of(null).words())];
        worlds.map(|t| (size, t))
    }) {
        let mut world = world(!0, |_| [!0; 2]);
        world.images.clear();
        world.memory.dwords[..8].copy_from_slice(&t);
        for lane in 0..LANES {
            world.set_vgpr(3, lane, [0, 1, u32::MAX][lane % 3]);
        }
        runs.push((access.program(), format!("{}, {name}", access.name), world));
    }
    runs
}

/// As [`check_images`], of null views ([`runs`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn check_nulls(wave: Wave, run: &mut Run) {
    check_runs(runs(), wave, run);
}

#[test]
fn an_access_through_a_null_view_gives_0_or_stops_by_name() {
    // What the WARP check compares, in waves of both sizes.
    for (program, name, world) in runs() {
        // Past the branch no lane counts.
        let counts = name.contains("atomic") && !name.starts_with("s_cbranch");
        let want = if name.contains("without unorm") {
            Some(FORM)
        } else if counts || name.contains("sample_c") {
            Some(TEXTURE_FORM)
        } else {
            None
        };
        for size in [Wave::Wave64, Wave::Wave32] {
            for mut wave in waves_of(&world, size) {
                let held = [0, 1, 2].map(|lane| wave.vgpr(4, lane));
                let stopped = match interpreted(&mut wave, &program, None) {
                    Err(Error::Refused { refusal, .. }) => Some(refusal),
                    ended => ended.map(|_| None).unwrap(),
                };
                assert_eq!(stopped, want, "{name}, {size:?}");
                let reads = ["load", "sample", "gather"]
                    .iter()
                    .any(|op| name.contains(op));
                let sizes = name.contains("resinfo") && !name.ends_with(UNMARKED);
                if stopped.is_none() && (reads || sizes) {
                    // v8 is a second access's. One 16-bit result leaves its
                    // register's high half (step 120).
                    let one = name.contains("dmask:0x1 d16") && !name.contains("gather");
                    let kept = held.map(|held| if one { held & !0xffff } else { 0 });
                    let read = [0, 1, 2].map(|lane| [4, 8].map(|reg| wave.vgpr(reg, lane)));
                    assert_eq!(read, kept.map(|half| [half, 0]), "{name}, {size:?}");
                }
            }
        }
    }
}
