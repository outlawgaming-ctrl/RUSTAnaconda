//! Pixels that store to images and count in them (docs/shader-draw-form.md
//! §12.4 step 124), drawn twice over by a triangle whose inside is known:
//! the images, the target and the stops are as the interpreter's waves of the
//! covered pixels leave them.

use super::super::image::bound;
use super::*;
use anaconda_wave::image::{Texture, FORMAT_32_UINT, SEL_0, SEL_1, SEL_X};
use anaconda_wave::launch::HELPER_STORE;
use std::collections::BTreeSet;

/// The images' number, and the dword of the memory each one's T# is at: as
/// the programs load them, clear of the one triangle's vertices.
const IMAGES: usize = 2;
const T_AT: [usize; IMAGES] = [0, 40];

/// The T#s loaded, attr0.x and attr0.y interpolated into v2 and v3 and made
/// whole numbers, the pixel's place, and v4 = 16 y + x.
#[rustfmt::skip]
const PLACE: &[u32] = &[
    0xbe81_0380, // s_mov_b32 s1, 0
    0xf40c_0100, 0xfa00_0020, // s_load_dwordx8 s[4:11], s[0:1], 0x20
    0xf40c_0300, 0xfa00_00c0, // s_load_dwordx8 s[12:19], s[0:1], 0xc0
    0xc808_0000, 0xc809_0001, // v_interp_p1_f32_e32 v2, v0, attr0.x; p2 on v1
    0xc80c_0100, 0xc80d_0101, // v_interp_p1_f32_e32 v3, v0, attr0.y; p2 on v1
    0x7e04_0f02, // v_cvt_u32_f32_e32 v2, v2
    0x7e06_0f03, // v_cvt_u32_f32_e32 v3, v3
    0xd746_0004, 0x0409_0903, // v_lshl_add_u32 v4, v3, 4, v2
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
];
/// The quad's helpers made active, the covered pixels kept in s[20:21].
#[rustfmt::skip]
const WITH_HELPERS: &[u32] = &[
    0xbe94_047e, // s_mov_b64 s[20:21], exec
    0xbefe_0a7e, // s_wqm_b64 exec, exec
];
/// v4 with the v4 of the pixel across the quad above it.
#[rustfmt::skip]
const ACROSS: &[u32] = &[
    0xd8d4_801b, 0x0500_0004, // ds_swizzle_b32 v5, v4 offset:swizzle(QUAD_PERM,3,2,1,0)
    0xd746_0004, 0x0411_1105, // v_lshl_add_u32 v4, v5, 8, v4
];
/// `s_and_b64 exec, exec, s[20:21]`: the covered pixels alone again.
const COVERED: &[u32] = &[0x87fe_147e];
/// v4 stored to the one image at the pixel's place, 1 added in the other.
#[rustfmt::skip]
const WRITES: &[u32] = &[
    0x7e0e_0281, // v_mov_b32_e32 v7, 1
    0xf020_1108, 0x0001_0402, // image_store v4, v[2:3], s[4:11] dmask:0x1 unorm
    0xf044_1108, 0x0003_0702, // image_atomic_add v7, v[2:3], s[12:19] dmask:0x1 unorm
];
/// v4 as a float the pixel's colour.
#[rustfmt::skip]
const COLOUR: &[u32] = &[
    0x7e0c_0d04, // v_cvt_f32_u32_e32 v6, v4
    0xf800_180f, 0x0606_0606, // exp mrt0 v6, v6, v6, v6 done vm
];
/// `v_cmpx_ne_u32_e32 v4, v4`: the export after it discards the pixel.
const KILLED: &[u32] = &[0x7daa_0904];
/// `v_frexp_mant_f16_e32 v8, v6`, which stops every wave.
const STOPPED: &[u32] = &[0x7e10_b306];

/// How a program's pixels end, the triangle and the title's tests apart.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Drawn,
    /// Discarded after its writes.
    Discarded,
    /// Stopped after its writes and its export.
    Stopped,
    /// Stopped before them where a helper of the quad is active.
    HelperActive,
}

/// The program that ends as `end`; `by_quad`, it reads the pixel across.
fn program(by_quad: bool, end: End) -> Vec<u32> {
    let (before, across) = match by_quad {
        true => (WITH_HELPERS, [PLACE, ACROSS].concat()),
        false => (&[][..], PLACE.to_vec()),
    };
    let covered = match by_quad && end != End::HelperActive {
        true => COVERED,
        false => &[],
    };
    let (killed, stopped) = match end {
        End::Discarded => (KILLED, &[][..]),
        End::Stopped => (&[][..], STOPPED),
        End::Drawn | End::HelperActive => (&[][..], &[][..]),
    };
    let parts = [before, &across, covered, WRITES, killed, COLOUR, stopped];
    [&parts.concat()[..], &[ENDPGM]].concat()
}

/// A triangle over the target's top left corner whose edges there are `side`
/// pixels long: its inside is the pixels whose centre's x and y add to less.
fn corner(side: f32) -> [(f32, f32); 3] {
    let along = side * 2.0 / SIZE as f32;
    [(-1.0, 1.0), (-1.0, 1.0 - along), (along - 1.0, 1.0)]
}

/// The image the programs store to, and the one they count in: numbers no
/// pixel leaves.
fn images() -> [Image; IMAGES] {
    [0x40_0000_0000, 0x41_0000_0000].map(|base| {
        let t = Texture {
            base,
            format: FORMAT_32_UINT,
            width: SIZE,
            height: SIZE,
            dst_sel: [SEL_X, SEL_0, SEL_0, SEL_1],
            ..sampled_t(0)
        };
        let texels = (0..SIZE * SIZE).map(|n| [0xa5a5_0000 + 3 * n, 0, 0, 0]);
        Image {
            t: t.words(),
            width: SIZE,
            height: SIZE,
            depth: 1,
            texels: texels.collect(),
        }
    })
}

/// What a draw leaves: the images' texels, the target's pixels, and the
/// stops with the pixels each stopped.
type Leaves = (
    Vec<Vec<[u32; CHANNELS]>>,
    Vec<[u32; CHANNELS]>,
    Vec<(DrawStop, u32)>,
);

/// The place each corner of [`corner`]`(side)` hands its pixels.
fn parameters(side: f32) -> [[u32; CHANNELS]; 3] {
    [[0.0; 2], [0.0, side], [side, 0.0]].map(|[x, y]| [x.to_bits(), y.to_bits(), 0, 0])
}

/// What the interpreter's waves of `size` leave of `program` run twice for
/// each pixel of [`corner`]`(side)`, in a wave of its quad or of its own.
/// `tested` pixels are rejected by the title's tests after they ran.
fn interpreted(
    (program, size): (&[u32], Wave),
    memory: &Memory,
    (by_quad, side, tested): (bool, f32, bool),
) -> Leaves {
    let mut images = images();
    let mut colours = vec![[CLEAR.to_bits(); CHANNELS]; (SIZE * SIZE) as usize];
    let mut stops: Vec<(DrawStop, u32)> = Vec::new();
    let (step, lanes): (u32, &[(u32, u32)]) = match by_quad {
        true => (2, &[(0, 0), (1, 0), (0, 1), (1, 1)]),
        false => (1, &[(0, 0)]),
    };
    let wide = SIZE / step;
    let places = (0..wide * wide).map(|n| (n % wide * step, n / wide * step));
    for (x, y) in places.clone().chain(places) {
        let pixels = lanes.iter().map(|(right, down)| [x + right, y + down]);
        let pixels: Vec<[u32; 2]> = pixels.collect();
        let centre = |at: u32| at as f32 + 0.5;
        let inside = |[x, y]: [u32; 2]| centre(x) + centre(y) < side;
        let covered = (0..).zip(&pixels).filter(|(_, at)| inside(**at));
        let exec = covered.fold(0u64, |exec, (lane, _)| exec | 1 << lane);
        if exec == 0 {
            continue;
        }
        let barycentrics = pixels
            .iter()
            .map(|[x, y]| [*y, *x].map(|at| (centre(at) / side).to_bits()));
        let barycentrics: Vec<_> = barycentrics.collect();
        let given = (parameters(side), &images[..]);
        let mut wave = quad::launched_with(size, memory, PRIM_MASK, &barycentrics, exec, given);
        let ran = wave.run(&program_of(program, size), u64::from(STEP_LIMIT));
        images.clone_from_slice(&wave.images);
        if let Err(why) = ran {
            let why = DrawStop::Program(Stop::Program(why));
            match stops.iter_mut().find(|(of, _)| *of == why) {
                Some((_, pixels)) => *pixels += exec.count_ones(),
                None => stops.push((why, exec.count_ones())),
            }
            continue;
        }
        for (lane, [x, y]) in pixels.iter().enumerate() {
            match meaning(&wave.exports[&0], lane, ColourFormat::Abgr32) {
                Ok(Output::Colour(_)) if tested => {}
                Ok(Output::Colour(colour)) => {
                    colours[(y * SIZE + x) as usize] = colour.map(Option::unwrap);
                }
                Ok(Output::Discard) => {}
                other => panic!("{other:?}"),
            }
        }
    }
    let texels = images.iter().map(|image| image.texels.to_vec()).collect();
    (texels, colours, stops)
}

/// What this proves, of waves of `size` and entries `wide` or not ([`given`]),
/// over [`corner`]`(side)`: each covered pixel writes its texels once a
/// triangle, whether it runs alone or each of its quad's pixels runs the
/// quad's wave; it does so though the depth test rejects it after
/// (`Hatch::PixelStoreDepthAssumed`), and though it is then discarded or
/// stops; and a quad with a helper active at the write writes nothing and
/// stops by name.
fn writes_as_interpreted((size, wide): (Wave, bool), side: f32, ends: &[End]) {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let launch = LaneLaunch {
        wave: size,
        wide,
        ..PIXEL_LAUNCH
    };
    let mut rejecting = OPAQUE;
    rejecting.depth_stencil.depth = true;
    rejecting.depth_stencil.depth_function = D3D12_COMPARISON_FUNC_NEVER.0 as u32;
    let cases = [false, true]
        .into_iter()
        .flat_map(|by_quad| ends.iter().map(move |end| (by_quad, *end)))
        // A pixel alone has no helper active here.
        .filter(|case| *case != (false, End::HelperActive));
    for (by_quad, end) in cases {
        let words = program(by_quad, end);
        let narrow = program_of(&words, size);
        let alone = lower_lane_with(&narrow, STEP_LIMIT, launch);
        assert_eq!(alone.needs_quad(), by_quad, "{end:?}");
        let ps = match by_quad {
            true => lower_quad(&narrow, STEP_LIMIT, launch),
            false => alone,
        };
        let uses = ps.images();
        assert_eq!(uses.len(), IMAGES, "{:?}", ps.stops());
        assert!(uses.iter().all(|image| image.stored));
        let SampledScene {
            vs,
            mut memory,
            indices: [indices],
            draw,
        } = sampled_scene(&gpu, &ps, [corner(side)]);
        put_parameters(&mut memory, &indices, parameters(side));
        for (at, image) in T_AT.into_iter().zip(images()) {
            memory.dwords[at..at + 8].copy_from_slice(&image.t);
        }
        let (head, regions) = (sampling_head(&memory), given(&memory, wide));
        let twice = [indices, indices].concat();
        let mut draw = draw;
        for (state, tested) in [(&OPAQUE, false), (&rejecting, true)] {
            let words_of = images().map(|image| image.t);
            let textures = images().map(|image| bound(&gpu, &image, false, true));
            let heap = table(&gpu, &[], &textures.each_ref().map(Some));
            let held = textures.to_vec();
            draw = draw.given(&gpu, &vs, (&head, &regions), &words_of, (heap, held));
            draw.memory = uploaded_each(&gpu, &regions);
            let drawn = draw.triangles(&gpu, &twice, state);
            let tally = HatchTally::new();
            assert_eq!(vs.draw_outcome(&drawn.vertex_stops, &tally), []);
            assert_eq!(GeometryStop::outcome(&drawn.geometry_stops, &tally), []);
            let texels = textures.iter().map(|texture| {
                let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                let texels = Readback::of_state(&gpu, texture, state).into_iter();
                texels.map(|[n]: [u32; 1]| [n, 0, 0, 0]).collect()
            });
            let stops = ps.draw_outcome(&drawn.pixel_stops, &tally);
            let left: Leaves = (texels.collect(), drawn.pixels, stops);
            let how = (by_quad, side, tested);
            let want = interpreted((&words, size), &memory, how);
            let name = format!("{end:?}, by quad {by_quad}, rejected {tested}");
            assert_eq!(left.2, want.2, "{name}: the stops");
            for (n, (left, want)) in left.0.iter().zip(&want.0).enumerate() {
                assert_eq!(left, want, "{name}: image {n}");
            }
            assert_eq!(left.1, want.1, "{name}: the target");
            check_case(&want, (by_quad, end, tested), side);
        }
    }
}

/// That the interpreter's own `leaves` are what the case is of, so that the
/// comparison shows it.
fn check_case(leaves: &Leaves, (by_quad, end, tested): (bool, End, bool), side: f32) {
    let (texels, colours, stops) = leaves;
    let before = images();
    let changed = |n: usize| {
        let texels = texels[n].iter().zip(before[n].texels.iter());
        texels.filter(|(left, before)| left != before).count() as u32
    };
    let inside = |x, y| (x + y + 1) as f32 <= side;
    let all = (0..SIZE).flat_map(|x| (0..SIZE).map(move |y| (x, y)));
    let covered = all.filter(|(x, y)| inside(*x, *y)).count() as u32;
    let none = [CLEAR.to_bits(); CHANNELS];
    let drawn = colours.iter().filter(|colour| **colour != none).count() as u32;
    let stopped: u32 = stops.iter().map(|(_, pixels)| pixels).sum();
    let whole = covered == SIZE * SIZE;
    let (writes, stop) = match end {
        End::Stopped => (covered, 2 * covered),
        End::HelperActive if !whole => {
            assert!(by_quad && changed(0) > 0 && stopped > 0);
            let DrawStop::Program(Stop::Program(Error::Refused { refusal, .. })) = &stops[0].0
            else {
                panic!("{stops:?}");
            };
            assert_eq!(*refusal, HELPER_STORE);
            (covered - stopped / 2, stopped)
        }
        _ => (covered, 0),
    };
    assert_eq!([changed(0), changed(1), stopped], [writes, writes, stop]);
    let draws = matches!(end, End::Drawn | End::HelperActive) && !tested;
    assert_eq!(drawn, if draws { writes } else { 0 });
}

/// Every pixel of the target, so every quad whole.
const WHOLE: f32 = 2.0 * SIZE as f32;
/// Half of it: each quad on the diagonal holds three covered pixels, and no
/// centre is on the edge.
const PART: f32 = SIZE as f32 + 0.25;

/// The programs that write for each covered pixel.
const WRITING: [End; 3] = [End::Drawn, End::Discarded, End::Stopped];
/// What the tests draw through: waves of each size, and narrow entries or wide
/// ones.
const NARROW: (Wave, bool) = (Wave::Wave64, false);
const WIDE: (Wave, bool) = (Wave::Wave32, true);

#[test]
fn pixels_write_images_as_the_interpreter_does() {
    writes_as_interpreted(NARROW, WHOLE, &WRITING);
}

#[test]
fn wide_pixels_of_waves_of_32_lanes_write_images_as_the_interpreter_does() {
    writes_as_interpreted(WIDE, WHOLE, &WRITING);
}

#[test]
fn pixels_of_quads_covered_in_part_write_images_as_the_interpreter_does() {
    writes_as_interpreted(NARROW, PART, &WRITING);
}

#[test]
fn wide_pixels_of_quads_covered_in_part_write_images_as_the_interpreter_does() {
    writes_as_interpreted(WIDE, PART, &WRITING);
}

#[test]
fn a_quad_with_every_pixel_covered_writes_images_with_its_helpers_active() {
    writes_as_interpreted(NARROW, WHOLE, &[End::HelperActive]);
}

#[test]
fn a_quad_that_writes_with_a_helper_active_writes_nothing_and_is_counted() {
    writes_as_interpreted(NARROW, PART, &[End::HelperActive]);
    writes_as_interpreted(WIDE, PART, &[End::HelperActive]);
}

/// A probe, to go once it has answered: which pixels of its quad each pixel
/// hears are covered, in a triangle that reaches past the viewport. A host
/// that clips it there draws two triangles that share a diagonal, and only
/// the quads on that diagonal are then covered in part.
#[test]
fn a_triangle_past_the_viewport_covers_the_quads_on_the_cut_in_part() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let launch = LaneLaunch {
        wave: Wave::Wave64,
        wide: false,
        ..PIXEL_LAUNCH
    };
    let words = program_of(&program(true, End::HelperActive), Wave::Wave64);
    let ps = lower_quad(&words, STEP_LIMIT, launch);
    let mut shown = String::new();
    let mut partial = Vec::new();
    for side in [WHOLE, 3.0 * SIZE as f32, PART] {
        let SampledScene {
            vs,
            mut memory,
            indices: [indices],
            mut draw,
        } = sampled_scene(&gpu, &ps, [corner(side)]);
        put_parameters(&mut memory, &indices, parameters(side));
        let after = "uint4 covers = quad_dwords(covered);\n";
        let (head, _) = draw.pixel.split_once(after).expect("the quad's coverage");
        let shows = "Pixel shown;
shown.target0 = float4(dot(uint4(covers != 0u), uint4(1u, 2u, 4u, 8u)), covered, read ? 1u : 0u, own_lane);
return shown;
}
";
        draw.ps = compile(&format!("{head}{after}{shows}"), PIXEL_PROFILE).unwrap();
        let textures = images().map(|image| bound(&gpu, &image, false, true));
        let heap = table(&gpu, &[], &textures.each_ref().map(Some));
        let regions = given(&memory, false);
        let (wave, words_of) = (sampling_head(&memory), images().map(|image| image.t));
        draw = draw.given(
            &gpu,
            &vs,
            (&wave, &regions),
            &words_of,
            (heap, textures.to_vec()),
        );
        draw.memory = uploaded_each(&gpu, &regions);
        let drawn = draw.triangles(&gpu, &indices, &OPAQUE);
        shown += &format!("side {side}: covered of the quad, own coverage, read, lane\n");
        let mut quads = BTreeSet::new();
        for (y, row) in drawn.pixels.chunks(SIZE as usize).enumerate() {
            for (x, pixel) in row.iter().enumerate() {
                let [covers, own, read, lane] = pixel.map(f32::from_bits);
                shown += &format!(" {covers:>2}/{own}/{read}/{lane}");
                if covers != 15.0 {
                    quads.insert((x / 2, y / 2));
                }
            }
            shown += "\n";
        }
        partial.push(quads);
    }
    let diagonal: BTreeSet<_> = (0..SIZE as usize / 2).map(|n| (n, n)).collect();
    assert_eq!(partial[0], diagonal, "\n{shown}");
}
