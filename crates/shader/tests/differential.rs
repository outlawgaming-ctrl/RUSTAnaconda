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

use anaconda_rdna::{decode_wave, Program, Wave};
use anaconda_shader::{
    lower, lower_compute_sized, lower_fetching, lower_lane, lower_lane_fetching, lower_lane_with,
    lower_quad, lower_sized, LaneLaunch, Lowered, Stop, COMPUTE_REGIONS_FIRST, FLOAT_ALIASES,
};
use anaconda_wave::access::EXEC_UPPER;
use anaconda_wave::compute::GROUP_THREADS;
use anaconda_wave::double;
use anaconda_wave::fetch::FETCH_RANGE;
use anaconda_wave::float;
use anaconda_wave::half;
use anaconda_wave::image::Image;
use anaconda_wave::launch::{packing_difference, CROSSES_UNLAUNCHED, LANE_NOT_LAUNCHED};
use anaconda_wave::memory::{Memory, DWORD_BYTES, NOT_GIVEN, SCALAR_PAST_BOUND};
use anaconda_wave::scalar::{
    extracted_signed, field_width, EXEC_OPS, FIELD_WIDTH, PURE, SIGNED_FIELD_END,
};
use anaconda_wave::vector::{Lanewise, COMPARES, LANEWISE, WIDE_COMPARES, WIDE_SHIFTS};
use anaconda_wave::{Error, Refusal, Wave64, LANES, QUAD_LANES};

/// Instructions in the interpreter's tests when this was written; the
/// corpus reads them from that file's source, and a change of its layout
/// must not quietly drop any.
const INTERPRETER_INSTRUCTIONS: usize = 684;
/// How the function of a shader's first instruction shape starts.
const INSTRUCTIONS: &str = "uint2 shape_";

#[test]
fn the_corpus_is_the_interpreters_tests_and_every_program_lowers() {
    let programs = corpus::programs();
    let read = programs.len() - corpus::FLOWS.len();
    assert!(
        read >= INTERPRETER_INSTRUCTIONS,
        "{read} programs read from the interpreter's tests"
    );
    let mut named = String::new();
    let mut helpers = String::new();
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
        let hlsl = lowered.hlsl();
        let (before, instructions) = hlsl.split_once(INSTRUCTIONS).unwrap_or_default();
        named += instructions;
        // The functions of doubles are in a program that holds one alone.
        let doubles = |text: &str| text.contains("double_admit(");
        if helpers.is_empty() || (doubles(before) && !doubles(&helpers)) {
            helpers += before;
        }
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
    let tables = tables.chain(WIDE_SHIFTS.iter().map(|(name, _)| *name));
    // A called name the helpers do not define is found only when the
    // shader is compiled, which no Linux test does: each is defined at the
    // start of a line, as a function is.
    let defines = |name: &str| {
        helpers.lines().any(|line| {
            !line.starts_with(char::is_whitespace) && line.contains(&format!(" {name}("))
        })
    };
    for name in tables {
        assert!(named.contains(&format!(" {name}(")), "{name}: no program");
        assert!(defines(name), "{name}: no helper defines it");
    }
    let wide = WIDE_COMPARES.iter().map(|(name, _)| *name);
    for name in COMPARES.iter().map(|(name, _)| *name).chain(wide) {
        assert!(
            named.contains(&format!("cmp_{name}(")),
            "{name}: no program"
        );
    }
    // An alias is run as the function it names (`FLOAT_ALIASES`).
    for (name, _) in float::OPS {
        let called = FLOAT_ALIASES
            .iter()
            .find(|(alias, _)| alias == name)
            .map_or(*name, |(_, called)| *called);
        assert!(named.contains(&format!(" {called}(")), "{name}: no program");
    }
    // Half floats run as these where no single-float opcode gives them.
    let doubles = double::OPS.iter().map(|(name, _)| name);
    for name in half::OPS.iter().map(|(name, _)| name).chain(doubles) {
        assert!(named.contains(&format!(" {name}(")), "{name}: no program");
        assert!(defines(name), "{name}: no helper defines it");
    }
    // A float compare is one function, called with its condition's number.
    for (relations, name) in float::COMPARES.iter().enumerate() {
        assert!(
            named.contains(&format!("float_compare({relations}u,")),
            "{name}: no program"
        );
    }
    assert!(named.contains("float_class("), "no program");
}

#[test]
fn every_fetch_lowers_in_place_of_the_call_and_the_corpus_reaches_each_outcome() {
    let at_call = |lowered: &Lowered| -> Vec<Refusal> {
        let stops = lowered.stops().iter().filter_map(|stop| match stop {
            Stop::Program(Error::Refused {
                offset: 0, refusal, ..
            }) => Some(*refusal),
            _ => None,
        });
        stops.collect()
    };
    for program in corpus::FETCH_PROGRAMS {
        for fetch in &corpus::fetches() {
            let whole = lower_fetching(program, corpus::STEP_LIMIT, fetch);
            let lane = lower_lane_fetching(program, corpus::STEP_LIMIT, fetch, false);
            // A wave launched with lane 0 alone also refuses a lane active
            // that was not launched.
            let lane_stops = [FETCH_RANGE, NOT_GIVEN, LANE_NOT_LAUNCHED];
            for (lowered, stops) in [(whole, &lane_stops[..2]), (lane, &lane_stops[..])] {
                assert_eq!(at_call(&lowered), stops, "{program:#x?}");
                assert!(lowered.hlsl().contains("// at 1:"), "{program:#x?}");
            }
        }
    }
    // The WARP check compares waves that fetch, that go past the buffer
    // and that read memory not given.
    let outcomes = corpus::fetch_outcomes();
    for outcome in [Ok(()), Err(FETCH_RANGE), Err(NOT_GIVEN)] {
        assert!(outcomes.contains(&outcome), "{outcome:?}");
    }
}

#[test]
fn the_helper_programs_reach_each_refusal_for_helpers_and_run_whole() {
    use anaconda_wave::launch::{HELPER_FIRST, HELPER_MASK, HELPER_STORE};
    // The WARP check compares pixel waves that run, and that stop for
    // each reason a helper lane gives and for the launch's others.
    for wave in [Wave::Wave64, Wave::Wave32] {
        let outcomes =
            corpus::outcomes(&corpus::helper_programs(wave), &corpus::pixel_worlds(wave));
        for outcome in [
            Ok(()),
            Err(HELPER_MASK),
            Err(HELPER_FIRST),
            Err(HELPER_STORE),
            Err(LANE_NOT_LAUNCHED),
            Err(CROSSES_UNLAUNCHED),
        ] {
            assert!(outcomes.contains(&outcome), "{wave:?}: {outcome:?}");
        }
    }
}

/// The programs of the interpreter's tests that move a value inside each
/// quad when this was written.
const QUAD_MOVES: usize = 11;

#[test]
fn a_quad_s_programs_lower_with_each_stop_the_interpreter_gives() {
    for wave in [Wave::Wave64, Wave::Wave32] {
        a_quad_s_programs_lower_in_waves_of(wave);
    }
}

fn a_quad_s_programs_lower_in_waves_of(wave: Wave) {
    use anaconda_wave::launch::MASK_AS_NUMBER;
    use corpus::quad;
    let (programs, worlds) = (quad::programs(wave), quad::worlds(wave));
    let launch = LaneLaunch {
        wave,
        ..corpus::QUADS_LAUNCH
    };
    let written = corpus::HELPER_PROGRAMS.len() + quad::QUAD_PROGRAMS.len();
    assert!(programs.len() >= QUAD_MOVES + written, "{}", programs.len());
    // What the WARP check compares: quads that run, covered whole and in
    // part, and that stop for what even a whole quad does not hold. None
    // stops for a helper lane, as it holds them all.
    let mut reached = Vec::new();
    for program in &programs {
        let lowered = lower_quad(program, corpus::STEP_LIMIT, launch);
        assert_eq!(lowered.layout.lanes(), QUAD_LANES);
        let ends = corpus::outcomes(std::slice::from_ref(program), &worlds);
        for (world, end) in worlds.iter().zip(ends) {
            reached.push((world.exec, end));
            let Err(refusal) = end else { continue };
            let named = lowered.stops().iter().any(
                |stop| matches!(stop, Stop::Program(Error::Refused { refusal: r, .. }) if *r == refusal),
            );
            assert!(named, "{wave:?}: {program:#x?}: {refusal:?}");
        }
    }
    let launched = [
        LANE_NOT_LAUNCHED,
        CROSSES_UNLAUNCHED,
        MASK_AS_NUMBER,
        anaconda_wave::store::READ_ONLY,
    ];
    for refusal in launched {
        assert!(
            reached.iter().any(|(_, end)| *end == Err(refusal)),
            "{wave:?}: {refusal:?}"
        );
    }
    // No quad of a world's low 32 lanes is covered as 0b1010.
    let apart = match wave {
        Wave::Wave64 => 0b1010,
        Wave::Wave32 => 0b1100,
    };
    for covered in [0b1111, 0b0011, apart, 0b1000] {
        assert!(
            reached.contains(&(covered, Ok(()))),
            "{wave:?}: {covered:#b}"
        );
    }
    let helpers = anaconda_wave::launch::HELPER_MASK;
    assert!(!reached.iter().any(|(_, end)| *end == Err(helpers)));
}

/// What the draw of [`corpus::quad::PIXEL`] (`warp::draw`) takes as given:
/// its exports show each rule of a quad's wave, in the interpreter.
#[test]
fn the_pixel_that_needs_its_quad_shows_the_quad_s_lanes_and_what_is_covered() {
    for wave in [Wave::Wave64, Wave::Wave32] {
        a_pixel_that_needs_its_quad_shows_it_in_waves_of(wave);
    }
}

fn a_pixel_that_needs_its_quad_shows_it_in_waves_of(size: Wave) {
    use anaconda_shader::container::PIXEL_LAUNCH;
    use corpus::image::{sampled_image, sampled_t, sampled_texels, LAST_LEVEL, TITLE_SAMPLER};
    use corpus::quad::{barycentrics, handed_on, launched, Drawn, PARAMETERS, PIXEL};
    let program = corpus::program_of(PIXEL, size);
    let launch = LaneLaunch {
        wave: size,
        ..PIXEL_LAUNCH
    };
    let lowered = lower_quad(&program, corpus::STEP_LIMIT, launch);
    assert_eq!(lowered.images().len(), 1, "{:?}", lowered.stops());
    let image_of = |last_level| {
        let t = sampled_t(last_level);
        sampled_image(&t, &sampled_texels(&t))
    };
    let image = image_of(LAST_LEVEL);
    let mut memory = corpus::memory();
    memory.dwords[..8].copy_from_slice(&image.t);
    memory.dwords[8..12].copy_from_slice(&TITLE_SAMPLER);
    // A target of 8 by 8 pixels, a quad every four lanes, I and J across it.
    let places: Vec<[u32; 2]> = (0..size.lanes())
        .map(|lane| {
            let (quad, at) = (lane / QUAD_LANES, lane % QUAD_LANES);
            let (x, y) = (quad % 4 * 2 + at % 2, quad / 4 * 2 + at / 2);
            [y, x].map(|place| ((place as f32 + 0.5) / 8.0).to_bits())
        })
        .collect();
    let float = f32::from_bits;
    for (quad, places) in places.chunks(QUAD_LANES).enumerate() {
        for covered in 1..1u64 << QUAD_LANES {
            let wave = launched(size, &memory, 1, places, covered, &image);
            let of = |lane: usize| covered >> lane & 1 == 1;
            let interpolated = |lane: usize| {
                let [i, j] = places[lane].map(float);
                [0, 1].map(|chan| {
                    let [first, second, third] = PARAMETERS.map(|at| float(at[chan]));
                    first + i * (second - first) + j * (third - first)
                })
            };
            let chosen = |lane| {
                let [u, v] = interpolated(lane);
                if u * v > v {
                    2.0 * v
                } else {
                    u
                }
            };
            for (lane, drawn) in handed_on(wave).into_iter().enumerate() {
                let at = format!("{size:?}: quad {quad}, covered {covered:#b}, lane {lane}");
                assert_eq!(drawn.is_some(), of(lane), "{at}");
                let Some(drawn) = drawn else { continue };
                assert_eq!(barycentrics(lane, &drawn)[..], *places, "{at}");
                let [[_, _, u, v], _, [_, _, select, change], _, marks]: Drawn = drawn;
                let [across, down] = interpolated(lane);
                assert_eq!([u, v].map(float), [across * down, 2.0 * down], "{at}");
                let other = chosen(lane ^ 1) - chosen(lane);
                assert_eq!([select, change].map(float), [chosen(lane), other], "{at}");
                let mark = |of: bool, on, off| if of { on } else { off };
                let want = [
                    mark(of(lane ^ 1), 1.0, 0.0),
                    mark(of(lane ^ 2), 1.0, 0.0),
                    mark(of(lane ^ 3), 1.0, 0.0),
                    mark(of(lane ^ 1), 1.0, 2.0),
                ];
                assert_eq!(marks.map(float), want, "{at}");
            }
        }
    }
    // A quad alone hands on what it does in its wave; a lane alone stops, the
    // first active one first. The mask has an empty quad, whole ones and
    // ones covered in part.
    let all = u64::MAX >> (LANES - size.lanes());
    let covered = 0xf731_8421_c35a_96f0 & all;
    let whole = launched(size, &memory, 1, &places, covered, &image);
    let steps = u64::from(corpus::STEP_LIMIT);
    let differs = |group| packing_difference(&program, &whole, steps, group);
    assert_eq!(differs(QUAD_LANES), Ok(None));
    assert_eq!(differs(1), Ok(Some(covered.trailing_zeros() as usize)));
    // The sample is of the levels and the taps the footprint asks for: other
    // texels than of the first level alone, or by one tap.
    let samples = |memory: &Memory, image: &Image| {
        let wave = launched(size, memory, 1, &places, all, image);
        let drawn = handed_on(wave)
            .into_iter()
            .map(|drawn| drawn.expect("active")[3]);
        drawn.collect::<Vec<_>>()
    };
    let sampled = samples(&memory, &image);
    let mut one_tap = memory.clone();
    one_tap.dwords[8] &= !(7 << 9); // `MAX_ANISO_RATIO`
    let one_level = image_of(0);
    let mut of_one_level = memory.clone();
    of_one_level.dwords[..8].copy_from_slice(&one_level.t);
    for other in [
        samples(&one_tap, &image),
        samples(&of_one_level, &one_level),
    ] {
        assert!(sampled.iter().zip(&other).all(|(a, b)| a != b));
    }
}

#[test]
fn the_many_case_programs_end_or_stop_at_their_refusal_with_tables_by_the_addition() {
    // What the WARP shape tests (docs/shader-draw-form.md §12.4 step 31)
    // take as given: each wave runs every addition, then ends or stops at
    // the refusal, and the shape tables grow with each addition.
    use anaconda_shader::{lower_compute_shared, shape_table_entries};
    use corpus::compute::{interpreted_within, many_instances, REFUSED_OPCODE};
    /// Float additions.
    const COUNT: u32 = 40;
    /// More steps than the programs take.
    const LIMIT: u32 = 1000;
    // An integer addition after each float one, a second after every third.
    let instructions = 2 * COUNT + COUNT.div_ceil(3);
    let (ended, _) = interpreted_within(&many_instances(COUNT, None), GROUP_THREADS, LIMIT);
    for (_, ran, end) in &ended {
        assert_eq!(*end, Ok(u64::from(instructions + 1)));
        assert_ne!(ran.vgpr(1, 0), 0, "a float sum");
    }
    let stopping = many_instances(COUNT, Some(REFUSED_OPCODE));
    let (stopped, _) = interpreted_within(&stopping, GROUP_THREADS, LIMIT);
    for (_, _, end) in &stopped {
        let at = instructions as usize;
        assert!(
            matches!(end, Err(Error::Refused { offset, .. }) if *offset == at),
            "{end:?}"
        );
    }
    let entries = |count| {
        let lowered = lower_compute_shared(&many_instances(count, Some(REFUSED_OPCODE)), LIMIT);
        shape_table_entries(&lowered.hlsl())
    };
    let grown: Vec<usize> = (1..=COUNT).map(entries).collect();
    assert!(grown.windows(2).all(|w| w[0] < w[1]), "{grown:?}");
}

#[test]
fn the_writing_programs_lower_as_compute_programs_and_reach_each_outcome() {
    use anaconda_wave::memory::{
        DESCRIPTOR, FORMAT, SOFFSET_RANGE, STORE_VALUE, STRADDLES, UNALIGNED,
    };
    use anaconda_wave::store::{ATOMIC_RETURN, SHARED_BARRIER, STORE_CHANNELS, STORE_SELECT};
    let programs = corpus::writing_programs();
    // The interpreter's lines of the eleven atomics and the four stores
    // among them, and the flows.
    assert!(programs.len() >= 15, "{} writing programs", programs.len());
    for program in &programs {
        let lowered = anaconda_shader::lower_compute(program, corpus::STEP_LIMIT);
        for stop in lowered.stops() {
            assert!(
                !matches!(stop, Stop::NotLowered { .. }),
                "{program:#x?}: the interpreter runs what the translator does not: {stop}"
            );
        }
        assert!(
            lowered.compute_waves(GROUP_THREADS).is_ok(),
            "{program:#x?}"
        );
    }
    // The WARP check compares waves that write, that are refused by the
    // descriptor, by memory not given, by a straddle, by an atomic's
    // return and by a barrier, by an SGPR offset the range check would
    // decide, and by each typed store refusal (compute replay plan S), and
    // runs where the lane order decides.
    let (outcomes, chosen) = corpus::writing_outcomes();
    for outcome in [
        Ok(()),
        Err(DESCRIPTOR),
        Err(NOT_GIVEN),
        Err(STRADDLES),
        Err(ATOMIC_RETURN),
        Err(SHARED_BARRIER),
        Err(SOFFSET_RANGE),
        Err(STORE_VALUE),
        Err(STORE_CHANNELS),
        Err(STORE_SELECT),
        Err(FORMAT),
        Err(UNALIGNED),
    ] {
        assert!(outcomes.contains(&outcome), "{outcome:?}");
    }
    assert!(chosen > 0, "no run where the lane order decides");
}

/// `hlsl` without its digits: what two wave sizes, whose states lie at
/// other places, may not differ in.
fn without_numbers(hlsl: &str) -> String {
    hlsl.chars().filter(|c| !c.is_ascii_digit()).collect()
}

/// What this proves (§12.4 step 88): every program lowers for waves of 32
/// lanes, and one with no instruction [`corpus::sized`] names is the same
/// program in both sizes, to the interpreter and to the lowering. So only
/// the others need a run of their own on WARP.
#[test]
fn a_program_runs_the_same_in_both_wave_sizes_but_for_the_instructions_named() {
    let instructions_of = |lowered: &Lowered| {
        let hlsl = lowered.hlsl();
        let (_, instructions) = hlsl.split_once(INSTRUCTIONS).unwrap_or_default();
        without_numbers(instructions)
    };
    let worlds = corpus::worlds_of(Wave::Wave32);
    let (mut same, mut sized) = (0, 0);
    let mut programs = corpus::programs();
    programs.extend(corpus::narrow_programs());
    for program in &programs {
        let narrow = lower_sized(program, Wave::Wave32, corpus::STEP_LIMIT);
        for stop in narrow.stops() {
            assert!(
                !matches!(stop, Stop::NotLowered { .. }),
                "{program:#x?}: the interpreter runs what the translator does not: {stop}"
            );
        }
        if corpus::sized(program) {
            sized += 1;
            continue;
        }
        same += 1;
        let wide = lower(program, corpus::STEP_LIMIT);
        assert_eq!(
            instructions_of(&wide),
            instructions_of(&narrow),
            "{program:#x?}"
        );
        let lane = |wave| {
            let launch = LaneLaunch {
                wave,
                ..LaneLaunch::default()
            };
            instructions_of(&lower_lane_with(program, corpus::STEP_LIMIT, launch))
        };
        assert_eq!(lane(Wave::Wave64), lane(Wave::Wave32), "{program:#x?}");
        for world in &worlds {
            let run = |wave: Wave| {
                let mut ran = world.clone();
                (ran.wave, ran.launched) = (wave, wave.lanes());
                let ended = ran.run(program, corpus::STEP_LIMIT.into());
                (ended, narrow.layout.store(&ran))
            };
            assert_eq!(run(Wave::Wave32), run(Wave::Wave64), "{program:#x?}");
        }
    }
    // Most of the corpus is the same, and a fair part is not.
    assert!(same > 500 && sized > 100, "{same} the same, {sized} sized");
}

/// What this proves (§12.4 step 88): the programs run in waves of 32 lanes
/// reach each instruction whose meaning follows the wave's size and each
/// refusal such a wave has of its own.
#[test]
fn the_narrow_programs_run_each_instruction_that_follows_the_size_and_meet_each_refusal() {
    use anaconda_wave::lanes::PERMUTE_PAST_WAVE;
    let worlds = corpus::worlds_of(Wave::Wave32);
    let mut whole = std::collections::BTreeSet::new();
    let mut refused = std::collections::BTreeMap::<String, Vec<String>>::new();
    for program in corpus::narrow_programs() {
        let named: Vec<String> = Program::new(&program, Wave::Wave32)
            .map_while(Result::ok)
            .map(|(_, inst)| inst.to_string())
            .collect();
        for world in &worlds {
            match world.clone().run(&program, u64::from(corpus::STEP_LIMIT)) {
                Ok(_) => whole.extend(named.iter().cloned()),
                Err(Error::Refused {
                    refusal,
                    instruction,
                    ..
                }) => refused
                    .entry(refusal.to_string())
                    .or_default()
                    .push(instruction),
                // A branch alone leaves its program.
                Err(_) => {}
            }
        }
    }
    let ran = |name: &str| whole.iter().any(|said| said.contains(name));
    for (name, _, _) in EXEC_OPS {
        let narrow = name.replace("_b64", "_b32");
        assert!(ran(&narrow), "{narrow} runs in no world");
        let met = &refused[&Refusal::Opcode.to_string()];
        assert!(
            met.iter().any(|said| said.contains(name)) || name.contains("wrexec"),
            "{name}"
        );
    }
    for name in [
        "v_cmp_lt_u32_e64 s5,", // an odd mask
        "v_cmp_lt_u32_e64 vcc_hi,",
        "v_cmpx_",
        "v_cndmask_b32_e64 v1, 1, 2, s5",
        "v_add_co_u32 v1, s5,",
        "v_add_co_ci_u32_e64 v3, s7,",
        "v_add_co_ci_u32_e32",
        "s_cbranch_vccz",
        "s_cbranch_vccnz",
        "src_vccz",
        "v_readlane_b32",
        "v_writelane_b32",
        "ds_permute_b32",
        "ds_bpermute_b32",
        "s_mov_b32 vcc_hi,",
    ] {
        assert!(ran(name), "{name} runs in no world");
    }
    for refusal in [EXEC_UPPER, PERMUTE_PAST_WAVE] {
        assert!(refused.contains_key(&refusal.to_string()), "{refusal}");
    }
}

/// What the WARP passes of waves of 32 lanes are compared with (§12.4 step
/// 88): each thread's number follows from its masks, a register beside each
/// and VCC's own half; and what waves of 64 lanes make of the program.
#[test]
fn a_pass_of_waves_of_32_lanes_keeps_what_lies_beside_its_masks() {
    use corpus::compute::{
        interpreted_grid, narrow, narrow_mask_value, narrow_passes, GROUPS, GROUP_EXCHANGE,
        NARROW_MASKS, NARROW_MASKS_ODD,
    };
    const A_GROUP: usize = 64;
    let run =
        |program: &[u32], form, groups| interpreted_grid(program, form, groups, corpus::STEP_LIMIT);
    for (program, form, groups) in narrow_passes() {
        let at = format!("{form:?} in {groups:?}");
        let regions = COMPUTE_REGIONS_FIRST;
        let lowered = lower_compute_sized(program, form.wave, regions, corpus::STEP_LIMIT);
        assert!(lowered.compute_waves(form).is_ok(), "{at}");
        let (waves, after) = run(program, form, groups);
        assert_eq!(waves.len(), groups[0] as usize * form.waves(), "{at}");
        assert!(waves.iter().all(|(_, _, ended)| ended.is_ok()), "{at}");
        let mut want = corpus::memory().dwords;
        for group in 0..groups[0] as usize {
            for thread in 0..form.threads_in_all() {
                if program == GROUP_EXCHANGE {
                    // The waves store in turn, their partners' numbers, so
                    // the last 64 threads' stay.
                    want[A_GROUP * group + thread % A_GROUP] = (thread ^ A_GROUP) as u32;
                } else {
                    want[A_GROUP * group + thread] = narrow_mask_value(thread as u32);
                }
            }
        }
        assert_eq!(after.dwords, want, "{at}");
    }
    // Run as waves of 64 lanes it stops at the odd mask; without that one
    // it ends, and what it kept beside the other two is lost unsaid.
    let (waves, _) = run(NARROW_MASKS, 32.into(), [GROUPS, 1, 1]);
    for (_, _, ended) in waves {
        assert!(
            matches!(&ended, Err(Error::Refused { refusal, .. })
                if *refusal == Refusal::Unestablished("a misaligned SGPR tuple")),
            "{ended:?}"
        );
    }
    let mut even = NARROW_MASKS.to_vec();
    even.drain(NARROW_MASKS_ODD);
    for (form, lost) in [(narrow(32), 0), (32.into(), 0x300)] {
        let (waves, after) = run(&even, form, [GROUPS, 1, 1]);
        assert!(waves.iter().all(|(_, _, ended)| ended.is_ok()));
        let stored = narrow_mask_value(0) - lost;
        assert_eq!(after.dwords[0], stored, "{form:?}");
    }
}

/// What this proves (§12.4 step 108): from where the lowering says a T# is
/// loaded, the host works out the address the wave loads it at, and finds
/// none where the wave stops on the way.
#[test]
fn a_t_sharp_is_found_where_the_wave_works_out_its_address() {
    use corpus::image::{followed, followed_program, followed_world, FOLLOWED, T_BYTES};
    let world = followed_world();
    for (name, words, which) in FOLLOWED {
        let limit = corpus::STEP_LIMIT;
        let program = followed_program(words);
        let lowered = lower_compute_sized(&program, Wave::Wave64, COMPUTE_REGIONS_FIRST, limit);
        let [image] = lowered.images() else {
            panic!("{name}: {:?}", lowered.stops());
        };
        let found = followed(&image.site, &world);
        let mut wave = world.clone();
        let ended = corpus::interpreted(&mut wave, &program, None);
        assert_eq!(ended.is_ok(), which.is_some(), "{name}: {ended:?}");
        let Some(which) = which else {
            assert!(found.is_err(), "{name}: {found:?}");
            continue;
        };
        let loaded = wave.sgprs[8..16].to_vec();
        assert_eq!(loaded, world.images[which].t, "{name}");
        let at = world.memory.base + u64::from(T_BYTES[which]);
        assert_eq!(found, Ok((at, loaded)), "{name}");
    }
}

#[test]
fn one_t_sharp_is_one_image_however_often_its_address_is_worked_out() {
    use corpus::image::{followed_program, FOLLOWED};
    let images = |parts: &[&[u32]]| {
        let mut program = Vec::new();
        for words in parts {
            // Over the end of the one before.
            program.pop();
            program.extend(followed_program(words));
        }
        let limit = corpus::STEP_LIMIT;
        let lowered = lower_compute_sized(&program, Wave::Wave64, COMPUTE_REGIONS_FIRST, limit);
        lowered.images().len()
    };
    for (name, words, _) in FOLLOWED {
        assert_eq!(images(&[words, words]), 1, "{name}");
    }
    // s_load_dwordx8 s[8:15], s[0:1], 0x2a0: what the wider load gives a part
    // of.
    let own = [0xf40c_0200, 0xfa00_02a0];
    let wider = FOLLOWED
        .iter()
        .find(|(name, ..)| *name == "part of a wider load");
    let (_, wider, _) = wider.unwrap();
    assert_eq!(images(&[wider, &own]), 1);
    let (_, block, _) = FOLLOWED[0];
    assert_eq!(images(&[block, &own]), 2);
}

#[test]
fn every_image_access_lowers_and_its_worlds_end_and_stop() {
    // What the WARP check compares: each access run to its end, and each
    // refusal a lane, a T# or an instruction can bring.
    for wave in [Wave::Wave64, Wave::Wave32] {
        for access in &corpus::image::ACCESSES {
            for stop in lower_compute_sized(
                &access.program(),
                wave,
                COMPUTE_REGIONS_FIRST,
                corpus::STEP_LIMIT,
            )
            .stops()
            {
                assert!(
                    !matches!(stop, Stop::NotLowered { .. }),
                    "{wave:?}, {}: {stop}",
                    access.name
                );
            }
        }
        let refused = corpus::image::refused(wave);
        for access in &corpus::image::ACCESSES {
            for (sampler, words) in access.samplers() {
                let refused: Vec<&str> = refused
                    .iter()
                    .filter(|[name, through, _]| (*name, through) == (access.name, sampler))
                    .map(|[.., world]| *world)
                    .collect();
                let all = corpus::image::worlds(*words).into_iter();
                let mut all: Vec<&str> = all.map(|(name, _)| name).collect();
                let at = format!("{wave:?}, {}, {sampler}", access.name);
                if access.name.contains("without unorm") {
                    assert_eq!(refused, all, "{at}");
                    continue;
                }
                // An S# not run stops every wave with a lane, as does an
                // anisotropic one in a sample with no quads.
                let gathers = access.name.contains("gather");
                let filters =
                    sampler.contains("one filter") || sampler.contains("a filter not run");
                if access.samples() && !filters && sampler.contains("not run")
                    || access.samples() && !gathers && filters
                    || access.derives() && sampler.contains("anisotropic")
                {
                    all.retain(|name| *name != "no lane");
                    assert_eq!(refused, all, "{at}");
                    continue;
                }
                let mut want = Vec::new();
                if access.samples() {
                    // The integer -1 is a NaN as a float, and only a wrapped
                    // coordinate has a largest one.
                    want.extend(["texels", "some lanes' texels", "a NaN coordinate"]);
                    let wraps = sampler.contains("wrapped") && !sampler.contains("down");
                    want.extend(wraps.then_some("one past the snap"));
                }
                want.extend(["no image", "another image's T#"]);
                assert_eq!(refused, want, "{at}");
            }
        }
    }
}

#[test]
fn every_depth_compare_lowers_and_its_worlds_end_or_stop_as_named() {
    use corpus::image::{compare_runs, waves_of, COMPARES, REFUSED};
    for wave in [Wave::Wave64, Wave::Wave32] {
        for (_, access) in &COMPARES {
            let limit = corpus::STEP_LIMIT;
            let program = access.program();
            let lowered = lower_compute_sized(&program, wave, COMPUTE_REGIONS_FIRST, limit);
            let whole = |stop: &Stop| !matches!(stop, Stop::NotLowered { .. });
            assert!(lowered.stops().iter().all(whole), "{}", access.name);
        }
        for (program, name, world) in compare_runs() {
            let ended = |mut wave| corpus::interpreted(&mut wave, &program, None).is_ok();
            let ended = waves_of(&world, wave).into_iter().all(ended);
            assert_eq!(ended, !name.ends_with(REFUSED), "{wave:?}, {name}");
        }
    }
}

/// What this proves (§12.4 step 88): the halves of a wave's lanes, run one
/// after the other as waves of 32 over the same images, leave in their
/// registers and in the images what the wave of 64 leaves.
#[test]
fn two_waves_of_32_lanes_access_images_as_one_of_64_does() {
    use corpus::image::{level_worlds, several_worlds, waves_of, worlds, ACCESSES, SEVERAL};
    let several = several_worlds().into_iter();
    let mut runs: Vec<_> = several
        .map(|(name, world)| (SEVERAL.to_vec(), name.to_string(), world))
        .collect();
    for access in &ACCESSES {
        for (sampler, words) in access.samplers() {
            let at = |name| format!("{}, {sampler}, {name}", access.name);
            let worlds = worlds(*words).into_iter();
            runs.extend(worlds.map(|(name, world)| (access.program(), at(name), world)));
        }
        let worlds = level_worlds(access).into_iter();
        runs.extend(worlds.map(|(sampler, name, world)| {
            let at = format!("{}, {sampler}, several levels, {name}", access.name);
            (access.program(), at, world)
        }));
    }
    let mut ended = 0;
    for (program, at, mut whole) in runs {
        let mut halves = waves_of(&whole, Wave::Wave32);
        let mut images = whole.images.clone();
        let mut ran = true;
        for half in &mut halves {
            half.images = images;
            ran &= corpus::interpreted(half, &program, None).is_ok();
            images = half.images.clone();
        }
        assert_eq!(
            corpus::interpreted(&mut whole, &program, None).is_ok(),
            ran,
            "{at}"
        );
        if !ran {
            continue;
        }
        ended += 1;
        for (lane, reg) in (0..LANES).flat_map(|lane| (0..=u8::MAX).map(move |reg| (lane, reg))) {
            let of = lane % Wave::Wave32.lanes();
            let got = halves[lane / Wave::Wave32.lanes()].vgpr(reg, of);
            assert_eq!(got, whole.vgpr(reg, lane), "{at}: v{reg} lane {lane}");
        }
        for (got, want) in images.iter().zip(&whole.images) {
            assert_eq!(got.texels, want.texels, "{at}");
        }
    }
    assert!(ended > 100, "{ended} worlds run to their end");
}

#[test]
fn the_program_of_several_images_stops_at_the_first_not_given() {
    use corpus::image::{several_worlds, waves_of, SEVERAL};
    // The loads and the wait are dwords 0 to 10; the sample is at 13 and the
    // stores at 17 and 19.
    let stops = [None, Some(11), Some(13), Some(17), Some(19)];
    for size in [Wave::Wave64, Wave::Wave32] {
        let limit = corpus::STEP_LIMIT;
        let lowered = lower_compute_sized(SEVERAL, size, COMPUTE_REGIONS_FIRST, limit);
        let stored: Vec<bool> = lowered.images().iter().map(|image| image.stored).collect();
        assert_eq!(stored, [false, false, true, true]);
        for ((name, world), stop) in several_worlds().into_iter().zip(stops) {
            for mut wave in waves_of(&world, size) {
                let ended = corpus::interpreted(&mut wave, SEVERAL, None);
                let stopped = match ended {
                    Ok(_) => None,
                    Err(Error::Refused {
                        offset, refusal, ..
                    }) => {
                        assert_eq!(refusal, anaconda_wave::image::NOT_GIVEN, "{name}");
                        Some(offset)
                    }
                    Err(other) => panic!("{name}: {other}"),
                };
                assert_eq!(stopped, stop, "{size:?}, {name}");
            }
        }
    }
}

#[test]
fn a_compute_pass_writes_each_groups_bytes_in_lane_order() {
    use corpus::compute::{interpreted, GROUPS, GROUP_STOPS, GROUP_WRITES};
    // What the WARP pass is compared with: every group ends, and its
    // 64 dwords hold each lane's number, the first four with the lanes
    // that meet there added in.
    let (waves, memory) = interpreted(GROUP_WRITES);
    for (_, ran, ended) in &waves {
        assert!(ended.is_ok(), "{ended:?}");
        assert_eq!(ran.lane_order_chosen, 1, "the atomic's lanes meet");
    }
    for group in 0..GROUPS as usize {
        let bytes = &memory.dwords[group * LANES..(group + 1) * LANES];
        for (i, &dword) in bytes.iter().enumerate() {
            let met: u32 = (0..LANES as u32).filter(|l| *l % 4 == i as u32).sum();
            let want = if i < 4 { i as u32 + met } else { i as u32 };
            assert_eq!(dword, want, "group {group}, dword {i}");
        }
    }
    let (stopped, _) = interpreted(GROUP_STOPS);
    for (_, _, ended) in stopped {
        assert!(
            matches!(ended, Err(Error::Refused { refusal, .. }) if refusal == Refusal::Opcode),
            "{ended:?}"
        );
    }
}

#[test]
fn a_group_pass_shares_its_lds_across_its_waves_from_barrier_to_barrier() {
    use anaconda_wave::lds::UNWRITTEN;
    use corpus::compute::{interpreted_groups, GROUPS, GROUP_EXCHANGE, GROUP_FLAGS};
    // What the WARP group passes are compared with (§12.4 step 35).
    let unwritten = |ended: &Result<u64, Error>| matches!(ended, Err(Error::Refused { refusal, .. }) if *refusal == UNWRITTEN);
    // Two waves: each thread reads its partner's number; wave 1 stores
    // last, so each group's dword `l` holds thread `l`'s number.
    let (waves, memory) = interpreted_groups(GROUP_EXCHANGE, 2 * LANES, corpus::STEP_LIMIT);
    assert_eq!(waves.len(), 2 * GROUPS as usize);
    for (n, (_, ran, ended)) in waves.iter().enumerate() {
        assert!(ended.is_ok(), "wave {n}: {ended:?}");
        for lane in 0..LANES {
            let thread = (n % 2) * LANES + lane;
            assert_eq!(ran.vgpr(3, lane), (thread ^ LANES) as u32, "wave {n}");
        }
    }
    for group in 0..GROUPS as usize {
        let dwords = &memory.dwords[group * LANES..(group + 1) * LANES];
        assert!(dwords.iter().enumerate().all(|(l, d)| *d == l as u32));
    }
    // One wave: every partner unwritten. A partial third wave: its own.
    let (alone, _) = interpreted_groups(GROUP_EXCHANGE, LANES, corpus::STEP_LIMIT);
    assert!(alone.iter().all(|(_, _, ended)| unwritten(ended)));
    let (three, _) = interpreted_groups(GROUP_EXCHANGE, 2 * LANES + 9, corpus::STEP_LIMIT);
    for (n, (_, _, ended)) in three.iter().enumerate() {
        assert_eq!(unwritten(ended), n % 3 == 2, "wave {n}: {ended:?}");
    }
    // The flag pattern: every thread reads the union of its group's bits.
    let (flags, _) = interpreted_groups(GROUP_FLAGS, LANES + 8, corpus::STEP_LIMIT);
    for (_, ran, ended) in &flags {
        assert!(ended.is_ok(), "{ended:?}");
        assert_eq!(ran.vgpr(7, 0), 0x1f);
    }
}

/// What the WARP passes of the grids are compared with (§12.4 step 82):
/// each thread of a dispatch stores its own numbers at its own dword.
#[test]
fn every_thread_of_a_dispatch_in_y_and_z_stores_its_numbers_at_its_place() {
    use corpus::compute::{grid_program, grid_stored, interpreted_grid, GRIDS};
    for (form, groups) in GRIDS {
        let program = grid_program(form, groups);
        let at = format!("{form:?} in {groups:?}");
        let regions = COMPUTE_REGIONS_FIRST;
        let lowered = lower_compute_sized(&program, form.wave, regions, corpus::STEP_LIMIT);
        assert!(lowered.shares_group() && lowered.compute_waves(form).is_ok());
        let (waves, after) = interpreted_grid(&program, form, groups, corpus::STEP_LIMIT);
        let a_group = form.waves();
        assert_eq!(
            waves.len(),
            groups.iter().product::<u32>() as usize * a_group
        );
        assert!(waves.iter().all(|(_, _, ended)| ended.is_ok()), "{at}");
        let stored = grid_stored(form, groups);
        assert_eq!(after.dwords[..stored.len()], stored, "{at}");
        let before = corpus::memory().dwords;
        assert_eq!(after.dwords[stored.len()..], before[stored.len()..], "{at}");
    }
}

#[test]
fn a_group_pass_stops_at_its_two_offset_and_waiting_refusals() {
    use anaconda_wave::lds::{PAST_SIZE, UNALIGNED, UNWRITTEN};
    use corpus::compute::{interpreted_groups, GROUP_PAIRS, GROUP_WAITS, GROUP_WAITS_STEP_LIMIT};
    // What the WARP group passes of the two-offset forms, the refusals
    // and a wave stopping while another waits are compared with (§12.4
    // step 35).
    let refused = |ended: &Result<u64, Error>, offset: usize, want: Refusal| matches!(ended, Err(Error::Refused { offset: at, refusal, .. }) if *at == offset && *refusal == want);
    let limited = |ended: &Result<u64, Error>| matches!(ended, Err(Error::StepLimit { .. }));
    for program in [GROUP_PAIRS, GROUP_WAITS] {
        let lowered = anaconda_shader::lower_compute(program, GROUP_WAITS_STEP_LIMIT);
        assert!(lowered.shares_group() && lowered.lds_assumed());
        assert!(lowered.compute_waves(2 * LANES + 9).is_ok());
    }
    let (alone, _) = interpreted_groups(GROUP_PAIRS, LANES, corpus::STEP_LIMIT);
    for (n, (_, _, ended)) in alone.iter().enumerate() {
        assert!(refused(ended, 6, UNWRITTEN), "wave {n}: {ended:?}");
    }
    for threads in [2 * LANES, 2 * LANES + 9] {
        let (waves, _) = interpreted_groups(GROUP_PAIRS, threads, corpus::STEP_LIMIT);
        for (n, (_, ran, ended)) in waves.iter().enumerate() {
            assert!(refused(ended, 9, PAST_SIZE), "wave {n}: {ended:?}");
            // Dword 1: lane 1 wrote 1 after lane 0 wrote 0. Dword 64:
            // wave 1's lane 0 wrote 64 after wave 0's lane 63 wrote 252.
            assert_eq!(ran.vgpr(3, 1), 1, "wave {n}");
            assert_eq!(ran.vgpr(4, 0), 64, "wave {n}");
        }
    }
    for threads in [LANES, 2 * LANES] {
        // Wave 0 of each group waits; wave 1 does not.
        let first = |n: usize| n % threads.div_ceil(LANES) == 0;
        let (waves, _) = interpreted_groups(GROUP_WAITS, threads, corpus::STEP_LIMIT);
        for (n, (_, _, ended)) in waves.iter().enumerate() {
            let want = if first(n) { UNALIGNED } else { UNWRITTEN };
            assert!(refused(ended, 6, want), "wave {n}: {ended:?}");
        }
        let (waves, _) = interpreted_groups(GROUP_WAITS, threads, GROUP_WAITS_STEP_LIMIT);
        for (n, (_, _, ended)) in waves.iter().enumerate() {
            let stopped = if first(n) {
                limited(ended)
            } else {
                refused(ended, 6, UNWRITTEN)
            };
            assert!(stopped, "wave {n}: {ended:?}");
        }
    }
}

#[test]
fn a_group_pass_runs_its_lds_atomics_lane_by_lane() {
    use anaconda_wave::lds::UNALIGNED;
    use corpus::compute::{interpreted_groups, GROUP_ATOMICS};
    // What the WARP group passes of the atomics are compared with (§12.4
    // step 103): in each wave the returns of the first, an add, are the
    // running sums of v3 in lane order at each of the 16 dwords; each wave
    // then stops at the last, and a whole one counts as its order's choice
    // the 12 that return and the compare-store that does not.
    let threads = 2 * LANES + 9;
    let (waves, _) = interpreted_groups(GROUP_ATOMICS, threads, corpus::STEP_LIMIT);
    for (n, (_, ran, ended)) in waves.iter().enumerate() {
        assert!(
            matches!(ended, Err(Error::Refused { refusal, .. }) if *refusal == UNALIGNED),
            "wave {n}: {ended:?}"
        );
        // The third wave's 9 lanes each have a dword of their own.
        let met = if n % 3 == 2 { 0 } else { 13 };
        assert_eq!(ran.lane_order_chosen, met, "wave {n}");
        for lane in (16..LANES).filter(|lane| ran.exec >> lane & 1 == 1) {
            let before = lane - 16;
            let sum = ran.vgpr(10, before).wrapping_add(ran.vgpr(3, before));
            assert_eq!(ran.vgpr(10, lane), sum, "wave {n}, lane {lane}");
        }
    }
    // Wave 0 starts from what its own lanes wrote.
    assert_eq!(waves[0].1.vgpr(10, 5), waves[0].1.vgpr(4, 5));
}

#[test]
fn a_group_pass_reads_the_words_its_threads_wrote() {
    use anaconda_wave::lds::{UNALIGNED_WORD, UNWRITTEN};
    use corpus::compute::{interpreted_groups, GROUP_HALF_WRITTEN, GROUP_WORDS};
    // What the WARP group passes of the 16-bit accesses are compared with
    // (§12.4 step 117).
    let (waves, _) = interpreted_groups(GROUP_WORDS, 2 * LANES + 9, corpus::STEP_LIMIT);
    for (n, (_, ran, ended)) in waves.iter().enumerate() {
        let want = if n % 3 == 2 {
            UNWRITTEN
        } else {
            UNALIGNED_WORD
        };
        assert!(
            matches!(ended, Err(Error::Refused { refusal, .. }) if *refusal == want),
            "wave {n}: {ended:?}"
        );
        assert_eq!(ran.lane_order_chosen, 1, "wave {n}");
        if n % 3 == 2 {
            continue;
        }
        for lane in 0..LANES {
            let [own, other] = [lane, lane ^ 1].map(|lane| ran.vgpr(3, lane));
            let at = format!("wave {n}, lane {lane}");
            assert_eq!(ran.vgpr(5, lane), other & 0xffff, "{at}");
            assert_eq!(ran.vgpr(6, lane), other & !0xffff | own & 0xffff, "{at}");
            let [low, high] = [lane & !1, lane | 1].map(|lane| ran.vgpr(3, lane) >> 16);
            assert_eq!(ran.vgpr(7, lane), high << 16 | low, "{at}");
        }
    }
    // A dword with one word written has one that is not.
    let (waves, _) = interpreted_groups(GROUP_HALF_WRITTEN, LANES, corpus::STEP_LIMIT);
    for (_, _, ended) in &waves {
        assert!(
            matches!(ended, Err(Error::Refused { refusal, .. }) if *refusal == UNWRITTEN),
            "{ended:?}"
        );
    }
}

#[test]
fn a_group_pass_stopped_at_its_step_limit_is_counted_as_its_stops_buffer_counts_it() {
    use anaconda_measure::HatchTally;
    use anaconda_shader::{draw_stop_names, lower_compute, lower_compute_shared};
    use corpus::compute::{
        counted_by_reason, interpreted_groups, stopped_by_reason, GROUP_WAITS,
        GROUP_WAITS_STEP_LIMIT,
    };
    // What the WARP group passes compare their stops buffers with (§12.4
    // step 35): the buffer's slots in `draw_stop_names`' order, the step
    // limit first and the program's reasons after the export with no
    // meaning, filled as `count_stop` fills them for each stopped wave.
    let first_reason = draw_stop_names(&[]).len();
    let (waves, _) = interpreted_groups(GROUP_WAITS, 2 * LANES, GROUP_WAITS_STEP_LIMIT);
    let ended: Vec<_> = waves.iter().map(|(_, _, ended)| ended).collect();
    assert!(ended
        .iter()
        .any(|ended| matches!(ended, Err(Error::StepLimit { .. }))));
    assert_eq!(draw_stop_names(&[])[0], "the step limit", "slot 0");
    for lowered in [
        lower_compute(GROUP_WAITS, GROUP_WAITS_STEP_LIMIT),
        lower_compute_shared(GROUP_WAITS, GROUP_WAITS_STEP_LIMIT),
    ] {
        let mut stops = vec![0; lowered.draw_stop_slots()];
        for stop in ended.iter().filter_map(|ended| ended.as_ref().err()) {
            let slot = match stop {
                Error::StepLimit { .. } => 0,
                stop => {
                    let reason = Stop::Program(stop.clone());
                    let at = lowered.stops().iter().position(|r| *r == reason);
                    first_reason + at.expect("a reason of the program")
                }
            };
            stops[slot] += 1;
        }
        let counted = counted_by_reason(lowered.draw_outcome(&stops, &HatchTally::new()));
        assert_eq!(counted, stopped_by_reason(ended.iter().copied()));
    }
}

#[test]
fn a_gather_pass_reads_the_far_depth_and_counts_every_thread_visible() {
    use anaconda_wave::image::FAR_DEPTH;
    use corpus::compute::{interpreted_threads, GROUP_GATHERS};
    // What the WARP pass is compared with: in a partial group, the
    // gathers' eight VGPRs of each active lane hold the far depth, the
    // lanes past the group's threads what they were launched with, and
    // VCC is the launch EXEC: every thread's box is visible.
    const THREADS: usize = 17;
    let (waves, _) = interpreted_threads(GROUP_GATHERS, THREADS);
    for (group, (launched, ran, ended)) in waves.iter().enumerate() {
        assert!(ended.is_ok(), "group {group}: {ended:?}");
        assert_eq!(ran.vcc, launched.exec, "group {group}: VCC");
        for reg in 4..12 {
            for lane in 0..LANES {
                let want = if lane < THREADS {
                    FAR_DEPTH
                } else {
                    launched.vgpr(reg, lane)
                };
                assert_eq!(
                    ran.vgpr(reg, lane),
                    want,
                    "group {group}, v{reg} lane {lane}"
                );
            }
        }
    }
}

#[test]
fn an_append_pass_counts_every_thread_and_lists_each_once() {
    use corpus::compute::{
        appended, interpreted, APPEND_COUNT_BYTE, APPEND_ENTRIES, GROUP_APPENDS,
    };
    // What the WARP pass is compared with, whatever order its groups run
    // in: the count APPEND_ENTRIES past where it started, and the list
    // each thread's number once.
    let (waves, memory) = interpreted(GROUP_APPENDS);
    for (_, ran, ended) in &waves {
        assert!(ended.is_ok(), "{ended:?}");
        assert_eq!(ran.lane_order_chosen, 1, "the lanes meet at the count");
    }
    let before = corpus::memory().dwords[(APPEND_COUNT_BYTE / 4) as usize];
    let (count, entries) = appended(&memory.dwords);
    assert_eq!(count, before.wrapping_add(APPEND_ENTRIES));
    assert_eq!(entries, (0..APPEND_ENTRIES).collect::<Vec<_>>());
}

#[test]
fn a_one_thread_group_writes_one_element_and_its_other_lanes_nothing() {
    use corpus::compute::{
        interpreted_threads, APPEND_COUNT_BYTE, APPEND_ENTRIES, GROUPS, GROUP_APPENDS, GROUP_WRITES,
    };
    // What the WARP pass of one-thread groups is compared with. A raw
    // store: each group's lane 0 stores its thread number 0 at the group's
    // first dword and adds 0 there, returning the dword before into v0;
    // no other dword changes, and no other lane's v0 takes a return.
    let before = corpus::memory().dwords;
    let (waves, memory) = interpreted_threads(GROUP_WRITES, 1);
    let firsts: Vec<usize> = (0..GROUPS as usize).map(|group| group * LANES).collect();
    for (at, (&was, &is)) in before.iter().zip(&memory.dwords).enumerate() {
        let want = if firsts.contains(&at) { 0 } else { was };
        assert_eq!(is, want, "dword {at}");
    }
    for (group, (launched, ran, ended)) in waves.iter().enumerate() {
        assert!(ended.is_ok(), "group {group}: {ended:?}");
        assert_eq!(launched.exec, 1, "group {group}: lane 0 alone");
        assert_eq!(ran.vgpr(0, 0), 0, "group {group}: lane 0's return");
        for lane in 1..LANES {
            assert_eq!(ran.vgpr(0, lane), lane as u32, "group {group}, lane {lane}");
        }
    }
    // A typed store: the count one higher a group, and one 16-bit list
    // entry a group, its first thread's number, where the count it took
    // names; every other entry and dword as it was.
    let (waves, memory) = interpreted_threads(GROUP_APPENDS, 1);
    assert!(waves.iter().all(|(_, _, ended)| ended.is_ok()));
    let count_at = (APPEND_COUNT_BYTE / DWORD_BYTES as u32) as usize;
    let mut want = before.clone();
    want[count_at] = before[count_at].wrapping_add(GROUPS);
    for group in 0..GROUPS {
        let entry = (before[count_at].wrapping_add(group) % APPEND_ENTRIES) as usize;
        let shift = 16 * (entry % 2);
        let dword = &mut want[entry / 2];
        *dword = *dword & !(0xffff << shift) | (group * LANES as u32) << shift;
    }
    assert_eq!(memory.dwords, want);
}

/// `program`'s instructions as the decoder reads them.
fn said(program: &[u32]) -> Vec<String> {
    let mut text = Vec::new();
    let mut at = 0;
    while at < program.len() {
        let (inst, dwords) = decode_wave(program, at, Wave::Wave64).unwrap();
        text.push(inst.to_string());
        at += dwords;
    }
    text
}

#[test]
fn the_three_region_writes_are_what_they_say_and_write_each_region() {
    use corpus::compute::{region_images, regions_interpreted, THREE_REGION_WRITES};
    // The hand encodings, as the decoder reads them.
    let said_here = [
        "s_mov_b32 s0, 0",
        "s_mov_b32 s1, 0x10000",
        "s_mov_b32 s2, -1",
        "s_mov_b32 s3, 0x11014fac",
        "buffer_store_dword v4, v1, s[0:3], 0 offen offset:260",
        "buffer_atomic_add v5, v1, s[0:3], 0 offen offset:264",
        "buffer_store_dword v6, v1, s[0:3], 0 offen offset:8",
        "buffer_store_dword v7, v1, s[0:3], 0 offen offset:516",
        "s_endpgm",
    ];
    assert_eq!(said(THREE_REGION_WRITES), said_here);
    let lowered = anaconda_shader::lower_compute(THREE_REGION_WRITES, corpus::STEP_LIMIT);
    for stop in lowered.stops() {
        assert!(!matches!(stop, Stop::NotLowered { .. }), "{stop}");
    }
    // What the WARP run is compared with: each write lands in the one
    // region that gives its address, and nothing else changes.
    let (ran, ended, after) = regions_interpreted(THREE_REGION_WRITES);
    assert!(ended.is_ok(), "{ended:?}");
    let mut want = region_images();
    want[1][1] = ran.vgpr(4, 0);
    want[1][2] += ran.vgpr(5, 0);
    want[0][2] = ran.vgpr(6, 0);
    want[2][1] = ran.vgpr(7, 0);
    assert_eq!(after, want, "each region");
}

#[test]
fn the_last_region_copy_is_what_it_says_and_reads_and_writes_the_eighth_region() {
    use anaconda_shader::COMPUTE_REGIONS;
    use corpus::compute::{region_images, regions_interpreted, LAST_REGION_COPY};
    let said_here = [
        "s_mov_b32 s0, 0",
        "s_mov_b32 s1, 0x10000",
        "s_mov_b32 s2, -1",
        "s_mov_b32 s3, 0x11014fac",
        "buffer_load_dword v8, v1, s[0:3], 0 offen offset:1796",
        "s_waitcnt vmcnt(0)",
        "buffer_store_dword v8, v1, s[0:3], 0 offen offset:12",
        "buffer_store_dword v7, v1, s[0:3], 0 offen offset:1800",
        "s_endpgm",
    ];
    assert_eq!(said(LAST_REGION_COPY), said_here);
    let lowered = anaconda_shader::lower_compute_wide(LAST_REGION_COPY, corpus::STEP_LIMIT);
    for stop in lowered.stops() {
        assert!(!matches!(stop, Stop::NotLowered { .. }), "{stop}");
    }
    let (ran, ended, after) = regions_interpreted(LAST_REGION_COPY);
    assert!(ended.is_ok(), "{ended:?}");
    let last = COMPUTE_REGIONS - 1;
    let mut want = region_images();
    assert_eq!(ran.vgpr(8, 0), want[last][1], "read from the last region");
    want[0][3] = want[last][1];
    want[last][2] = ran.vgpr(7, 0);
    assert_eq!(after, want, "each region");
}

#[test]
fn the_table_stores_are_what_they_say_and_store_each_threads_record() {
    use anaconda_wave::compute::launch;
    use anaconda_wave::memory::{Memory, RAW_BOUNDED};
    use corpus::compute::{
        TABLE_STORES, TABLE_STORES_CONSTANT_SGPR, TABLE_STORES_RECORD, TABLE_STORES_TABLE_SGPR,
        TABLE_STORES_USER_SGPRS,
    };
    let mut text = Vec::new();
    let mut at = 0;
    while at < TABLE_STORES.len() {
        let (inst, dwords) = decode_wave(TABLE_STORES, at, Wave::Wave64).unwrap();
        text.push(inst.to_string());
        at += dwords;
    }
    let said = [
        "s_mov_b32 s7, s5",
        "s_mov_b32 s5, 0",
        "s_load_dwordx4 s[8:11], s[4:5], null",
        "s_waitcnt lgkmcnt(0)",
        "s_lshl_b32 s12, s6, 6",
        "v_add_nc_u32_e32 v1, s12, v0",
        "v_mul_lo_u32 v1, v1, s7",
        "v_mov_b32_e32 v2, 0",
        "v_mov_b32_e32 v3, 1",
        "v_mov_b32_e32 v4, 1",
        "v_mov_b32_e32 v5, 0",
        "buffer_store_dwordx4 v[2:5], v1, s[8:11], 0 offen",
        "s_endpgm",
    ];
    assert_eq!(text, said);
    let lowered = anaconda_shader::lower_compute(TABLE_STORES, corpus::STEP_LIMIT);
    assert!(lowered
        .stops()
        .iter()
        .all(|s| !matches!(s, Stop::NotLowered { .. })));
    // What the WARP dispatch is compared with: a table at the memory's
    // base whose slot 0 holds a raw bounded buffer descriptor, as the
    // host's view record begins, of 32-byte elements after it; 16 groups,
    // each thread's first 16 bytes the record and the rest as they were.
    const GROUPS: u32 = 16;
    const STRIDE: u32 = 32;
    const BUFFER_AT: usize = 0x1000;
    let base = 0x1_0000_0000;
    let bytes = GROUPS * LANES as u32 * STRIDE;
    let buffer = base + BUFFER_AT as u64;
    let v_sharp = [buffer as u32, (buffer >> 32) as u32, bytes, RAW_BOUNDED];
    let mut dwords = vec![0x5eed_0000; (BUFFER_AT + bytes as usize) / 4];
    dwords[..4].copy_from_slice(&v_sharp);
    let mut head = Wave64::new();
    head.memory = Memory { base, dwords };
    head.sgprs[usize::from(TABLE_STORES_TABLE_SGPR)] = base as u32;
    head.sgprs[usize::from(TABLE_STORES_CONSTANT_SGPR)] = STRIDE;
    for group in 0..GROUPS {
        let mut wave = launch(&head, TABLE_STORES_USER_SGPRS.into(), group, GROUP_THREADS);
        let ended = wave.run(TABLE_STORES, u64::from(corpus::STEP_LIMIT));
        assert!(ended.is_ok(), "group {group}: {ended:?}");
        head.memory = wave.memory;
    }
    let after = &head.memory.dwords[BUFFER_AT / 4..];
    for (n, element) in after.chunks_exact(STRIDE as usize / 4).enumerate() {
        assert_eq!(element[..4], TABLE_STORES_RECORD, "element {n}");
        assert!(
            element[4..].iter().all(|&d| d == 0x5eed_0000),
            "element {n}"
        );
    }
}

/// What this proves (§12.4 step 46): the program the WARP resolver tests
/// widen with is what it says, stores through each slot it names, and
/// the slot survey finds every other slot read as no buffer, so a
/// dispatch that names a buffer in each of those slots wants the table's
/// region and one a buffer after the survey too.
#[test]
fn the_stores_through_slots_store_through_each_and_survey_the_rest() {
    use anaconda_pipeline::launch::{Source, SourceKind, StageMap};
    use anaconda_wave::compute::launch;
    use anaconda_wave::memory::{Memory, RAW_BOUNDED};
    use corpus::compute::{
        table_stores_through, TABLE_STORES_CONSTANT_SGPR, TABLE_STORES_RECORD,
        TABLE_STORES_TABLE_SGPR, TABLE_STORES_USER_SGPRS,
    };
    // A table slot's bytes, as a view record's.
    const SLOT_BYTES: u32 = 32;
    const SLOTS: u16 = 7;
    const READ: [u16; 3] = [4, 5, 6];
    let offsets = READ.map(|slot| u32::from(slot) * SLOT_BYTES);
    let program = table_stores_through(&offsets);
    let mut text = Vec::new();
    let mut at = 0;
    while at < program.len() {
        let (inst, dwords) = decode_wave(&program, at, Wave::Wave64).unwrap();
        text.push(inst.to_string());
        at += dwords;
    }
    let mut said = vec![
        "s_mov_b32 s7, s5".to_string(),
        "s_mov_b32 s5, 0".into(),
        "s_lshl_b32 s12, s6, 6".into(),
        "v_add_nc_u32_e32 v1, s12, v0".into(),
        "v_mul_lo_u32 v1, v1, s7".into(),
        "v_mov_b32_e32 v2, 0".into(),
        "v_mov_b32_e32 v3, 1".into(),
        "v_mov_b32_e32 v4, 1".into(),
        "v_mov_b32_e32 v5, 0".into(),
    ];
    for offset in offsets {
        said.extend([
            format!("s_load_dwordx4 s[8:11], s[4:5], {offset:#x}"),
            "s_waitcnt lgkmcnt(0)".into(),
            "buffer_store_dwordx4 v[2:5], v1, s[8:11], 0 offen".into(),
        ]);
    }
    said.push("s_endpgm".into());
    assert_eq!(text, said);
    let lowered = anaconda_shader::lower_compute(&program, corpus::STEP_LIMIT);
    assert!(lowered
        .stops()
        .iter()
        .all(|s| !matches!(s, Stop::NotLowered { .. })));
    let launch_map = StageMap {
        user_sgprs: TABLE_STORES_USER_SGPRS,
        sources: vec![
            Source {
                first: TABLE_STORES_TABLE_SGPR,
                kind: SourceKind::Table { parameter: 0 },
            },
            Source {
                first: TABLE_STORES_CONSTANT_SGPR,
                kind: SourceKind::Constants {
                    parameter: 1,
                    count: 1,
                },
            },
        ],
    };
    let slots: Vec<(u8, u16)> = (0..SLOTS).map(|slot| (0, slot)).collect();
    let unread: Vec<(u8, u16)> = (0..READ[0]).map(|slot| (0, slot)).collect();
    assert_eq!(
        anaconda_shader::container::non_buffer_slots(&program, Wave::Wave64, &launch_map, &slots),
        unread
    );
    // A table at the memory's base whose read slots each hold a raw
    // bounded descriptor of a buffer of its own; one group.
    const STRIDE: u32 = 32;
    const BUFFERS_AT: usize = 0x1000;
    const UNTOUCHED: u32 = 0x5eed_0000;
    let base = 0x1_0000_0000;
    let bytes = LANES as u32 * STRIDE;
    let mut dwords = vec![UNTOUCHED; BUFFERS_AT / 4 + READ.len() * bytes as usize / 4];
    for (n, offset) in offsets.iter().enumerate() {
        let buffer = base + (BUFFERS_AT + n * bytes as usize) as u64;
        let v_sharp = [buffer as u32, (buffer >> 32) as u32, bytes, RAW_BOUNDED];
        let at = *offset as usize / 4;
        dwords[at..at + 4].copy_from_slice(&v_sharp);
    }
    let mut head = Wave64::new();
    head.memory = Memory { base, dwords };
    head.sgprs[usize::from(TABLE_STORES_TABLE_SGPR)] = base as u32;
    head.sgprs[usize::from(TABLE_STORES_CONSTANT_SGPR)] = STRIDE;
    let mut wave = launch(&head, TABLE_STORES_USER_SGPRS.into(), 0, GROUP_THREADS);
    let ended = wave.run(&program, u64::from(corpus::STEP_LIMIT));
    assert!(ended.is_ok(), "{ended:?}");
    let after = &wave.memory.dwords[BUFFERS_AT / 4..];
    for (n, element) in after.chunks_exact(STRIDE as usize / 4).enumerate() {
        assert_eq!(element[..4], TABLE_STORES_RECORD, "element {n}");
        assert!(element[4..].iter().all(|&d| d == UNTOUCHED), "element {n}");
    }
}

#[test]
fn the_heap_loads_are_what_they_say_and_read_a_heap_record_at_a_run_time_index() {
    use anaconda_wave::compute::launch;
    use anaconda_wave::memory::{Memory, RAW_BOUNDED};
    use corpus::compute::{
        HEAP_LOADS, HEAP_LOADS_HEAP_SGPR, HEAP_LOADS_INDEX, HEAP_LOADS_INDEX_SGPR,
        HEAP_LOADS_TABLE_SGPR, HEAP_LOADS_USER_SGPRS,
    };
    let mut text = Vec::new();
    let mut at = 0;
    while at < HEAP_LOADS.len() {
        let (inst, dwords) = decode_wave(HEAP_LOADS, at, Wave::Wave64).unwrap();
        text.push(inst.to_string());
        at += dwords;
    }
    let said = [
        "s_mov_b32 s12, s5",
        "s_mov_b32 s13, 0",
        "s_mov_b32 s5, 0",
        "s_lshl_b32 s6, s6, 5",
        "s_load_dwordx4 s[16:19], s[12:13], s6",
        "s_load_dwordx4 s[8:11], s[4:5], null",
        "s_waitcnt lgkmcnt(0)",
        "s_buffer_load_dword s20, s[16:19], null",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32_e32 v1, s20",
        "buffer_store_dword v1, off, s[8:11], 0",
        "s_endpgm",
    ];
    assert_eq!(text, said);
    let lowered = anaconda_shader::lower_compute(HEAP_LOADS, corpus::STEP_LIMIT);
    assert!(lowered
        .stops()
        .iter()
        .all(|s| !matches!(s, Stop::NotLowered { .. })));
    // What the WARP dispatch is compared with: one run of memory holding
    // the table at its base, whose slot 0 names the output dword, the
    // heap after it, whose record HEAP_LOADS_INDEX names the source
    // dword, and both dwords.
    const HEAP_AT: usize = 0x400;
    const SOURCE_AT: usize = 0x1000;
    const OUTPUT_AT: usize = 0x1100;
    const SOURCE: u32 = 0xfeed_1234;
    const UNTOUCHED: u32 = 0x5eed_0000;
    let base = 0x1_0000_0000;
    let v_sharp = |at: usize| {
        let address = base + at as u64;
        [address as u32, (address >> 32) as u32, 4, RAW_BOUNDED]
    };
    let mut dwords = vec![UNTOUCHED; (OUTPUT_AT + 0x100) / 4];
    dwords[..4].copy_from_slice(&v_sharp(OUTPUT_AT));
    let record = (HEAP_AT + HEAP_LOADS_INDEX as usize * 32) / 4;
    dwords[record..record + 4].copy_from_slice(&v_sharp(SOURCE_AT));
    dwords[SOURCE_AT / 4] = SOURCE;
    let before = dwords.clone();
    let mut head = Wave64::new();
    head.memory = Memory { base, dwords };
    head.sgprs[usize::from(HEAP_LOADS_TABLE_SGPR)] = base as u32;
    head.sgprs[usize::from(HEAP_LOADS_HEAP_SGPR)] = (base + HEAP_AT as u64) as u32;
    head.sgprs[usize::from(HEAP_LOADS_INDEX_SGPR)] = HEAP_LOADS_INDEX;
    let mut wave = launch(&head, HEAP_LOADS_USER_SGPRS.into(), 0, GROUP_THREADS);
    let ended = wave.run(HEAP_LOADS, u64::from(corpus::STEP_LIMIT));
    assert!(ended.is_ok(), "{ended:?}");
    let mut expected = before;
    expected[OUTPUT_AT / 4] = SOURCE;
    assert!(wave.memory.dwords == expected, "only the output dword");
}

/// One instruction followed by `s_endpgm`.
fn alone_program(words: &[u32]) -> Vec<u32> {
    let program = [words, &[0xbf81_0000]].concat();
    assert!(corpus::programs().contains(&program), "{program:#x?}");
    program
}

/// `v_add_f32_e32 v1, v0, v2`, `v_mul_f32_e32 v1, v0, v2`, `v_fma_f32 v1,
/// v0, v2, v3`, `v_fmac_f32_e32 v1, v0, v2` and `v_min3_f32 v1, v0, v2,
/// v3`.
const ADD: &[u32] = &[0x0602_0500];
const MULTIPLY: &[u32] = &[0x1002_0500];
const FUSED: &[u32] = &[0xd54b_0001, 0x040e_0500];
const FUSED_ONTO: &[u32] = &[0x5602_0500];
const LEAST: &[u32] = &[0xd551_0001, 0x040e_0500];
/// `v_max_f32_e64 v1, v0, v2 mul:4`.
const LARGER_TIMES_4: &[u32] = &[0xd510_0001, 0x1002_0500];
/// `v_sqrt_f32_e32 v1, v0` and `v_rcp_f32_e32 v1, v0`.
const ROOT: &[u32] = &[0x7e02_6700];
const RECIPROCAL: &[u32] = &[0x7e02_5500];
/// `v_interp_p1_f32_e32 v2, v0, attr0.x`, `v_interp_p2_f32_e32 v2, v1,
/// attr0.x` and `v_interp_mov_f32_e32 v2, p10, attr0.x`.
const INTERPOLATE_P1: &[u32] = &[0xc808_0000];
const INTERPOLATE_P2: &[u32] = &[0xc809_0001];
const COPY_P10: &[u32] = &[0xc80a_0000];
/// `v_exp_f32_e32 v1, v0`, `v_log_f32_e32 v1, v0`, `v_sin_f32_e32 v1, v0`,
/// `v_cos_f32_e32 v1, v0` and `v_fma_mix_f32 v1, v0, v2, 0 op_sel:[0,1,0]
/// op_sel_hi:[0,1,0]`.
const POWER: &[u32] = &[0x7e02_4b00];
const LOGARITHM: &[u32] = &[0x7e02_4f00];
const SINE: &[u32] = &[0x7e02_6b00];
const COSINE: &[u32] = &[0x7e02_6d00];
const MIXED: &[u32] = &[0xcc20_1001, 0x1202_0500];
/// `v_cvt_f16_f32_e32 v1, v0`, `v_cvt_f32_f16_e32 v1, v0`,
/// `v_cvt_pkrtz_f16_f32_e32 v1, v0, v2`, `v_interp_p1ll_f16 v2, v0,
/// attr0.x` and `v_interp_p2_f16 v3, v1, attr0.x, v2`.
const TO_HALF: &[u32] = &[0x7e02_1500];
const OF_HALF: &[u32] = &[0x7e02_1700];
const PACK_HALVES: &[u32] = &[0x5e02_0500];
const INTERPOLATE_P1_HALF: &[u32] = &[0xd742_0002, 0x0002_0000];
const INTERPOLATE_P2_HALF: &[u32] = &[0xd75a_0003, 0x040a_0200];

#[test]
fn a_shader_that_rounds_or_stands_in_says_so() {
    for (words, approximate) in [
        (ADD, vec!["v_add_f32_e32"]),
        (FUSED, vec!["v_fma_f32"]),
        (ROOT, vec!["v_sqrt_f32_e32"]),
        // The power, the logarithm, the sine and the cosine stand in; a
        // mixed-precision sum rounds.
        (POWER, vec!["v_exp_f32_e32"]),
        (LOGARITHM, vec!["v_log_f32_e32"]),
        (SINE, vec!["v_sin_f32_e32"]),
        (COSINE, vec!["v_cos_f32_e32"]),
        (MIXED, vec!["v_fma_mix_f32"]),
        // A minimum and a maximum are exact whatever the float mode, but
        // whether the output modifier applies is the mode's.
        (LEAST, vec![]),
        (LARGER_TIMES_4, vec!["v_max_f32_e64"]),
        // An interpolation rounds once as a fused sum; a copy is exact.
        (INTERPOLATE_P1, vec!["v_interp_p1_f32_e32"]),
        (INTERPOLATE_P2, vec!["v_interp_p2_f32_e32"]),
        (COPY_P10, vec![]),
        // Half floats rest on the mode and on what becomes of a NaN.
        (TO_HALF, vec!["v_cvt_f16_f32_e32"]),
        (OF_HALF, vec!["v_cvt_f32_f16_e32"]),
        (PACK_HALVES, vec!["v_cvt_pkrtz_f16_f32_e32"]),
        (INTERPOLATE_P1_HALF, vec!["v_interp_p1ll_f16"]),
        (INTERPOLATE_P2_HALF, vec!["v_interp_p2_f16"]),
    ] {
        let program = alone_program(words);
        for form in [lower, lower_lane] {
            assert_eq!(
                form(&program, corpus::STEP_LIMIT).approximations(),
                approximate
            );
        }
    }
}

/// `v_cvt_f32_ubyte0_e32 v1, v0`.
const BYTE: &[u32] = &[0x7e02_2300];
/// `v_mul_hi_u32 v1, v0, v2`.
const PRODUCT_HIGH: &[u32] = &[0xd56a_0001, 0x0002_0500];
/// `v_lshl_add_u32 v1, v2, v0, v0`.
const SHIFT_ADD: &[u32] = &[0xd746_0001, 0x0402_0102];
/// `s_mulk_i32 s4, 0x8000`.
const TIMES_CONSTANT: &[u32] = &[0xb804_8000];
/// `s_bfe_u32 s4, s0, s1`.
const EXTRACT: &[u32] = &[0x9384_0100];
/// `s_addk_i32 s4, 0x8000`, `s_bfe_i32 s4, s0, s1` and
/// `s_waitcnt_vscnt null, 0x0`.
const ADD_CONSTANT: &[u32] = &[0xb784_8000];
const EXTRACT_SIGNED: &[u32] = &[0x9404_0100];
const WAIT_STORES: &[u32] = &[0xbbfd_0000];
/// `s_bfe_i32 s4, s0, 0x8001c`: 8 bits from bit 28.
const EXTRACT_PAST_BIT_31: [u32; 2] = [0x9404_ff00, 0x0008_001c];

#[test]
fn the_small_exact_operations_are_exact_and_only_a_wide_field_stops() {
    let limit = u64::from(corpus::STEP_LIMIT);
    let worlds = corpus::worlds();
    for (words, call) in [
        (BYTE, " v_cvt_f32_ubyte0(a, b, c, why)"),
        (PRODUCT_HIGH, " v_mul_hi_u32(a, b)"),
        (SHIFT_ADD, " v_lshl_add_u32(a, b, ld("),
        (TIMES_CONSTANT, ".x * 0xffff8000u"),
        (
            ADD_CONSTANT,
            " s_add_i32(single(4u), uint2(0xffff8000u, 0x0u), scc)",
        ),
        (WAIT_STORES, "go = 1u;"),
    ] {
        let program = alone_program(words);
        for form in [lower, lower_lane] {
            let lowered = form(&program, corpus::STEP_LIMIT);
            assert!(lowered.hlsl().contains(call), "{words:#x?}: {call}");
            assert_eq!(lowered.approximations(), [""; 0], "{words:#x?}");
        }
        // A wave launched whole has nothing to stop for.
        assert_eq!(
            lower(&program, corpus::STEP_LIMIT).stops(),
            [],
            "{words:#x?}"
        );
        for world in &worlds {
            assert_eq!(world.clone().run(&program, limit), Ok(2), "{words:#x?}");
        }
    }
    // A field's width is a wave's value: the one stop of the extract, which
    // some worlds reach and others do not.
    let program = alone_program(EXTRACT);
    let wide = |world: &Wave64| field_width(world.sgprs[1]) >= u32::BITS;
    assert!(worlds.iter().any(wide) && !worlds.iter().all(wide));
    for form in [lower, lower_lane] {
        let lowered = form(&program, corpus::STEP_LIMIT);
        assert!(lowered
            .hlsl()
            .contains(" s_bfe_u32(single(0u), field, scc)"));
        let refusals = lowered.stops().iter().map(|stop| match stop {
            Stop::Program(Error::Refused { refusal, .. }) => Some(*refusal),
            _ => None,
        });
        assert_eq!(refusals.collect::<Vec<_>>(), [Some(FIELD_WIDTH)]);
    }
    for world in &worlds {
        let ran = world.clone().run(&program, limit);
        assert_eq!(ran.is_err(), wide(world), "{ran:?}");
    }
    // The signed extract stops for that and for a field that runs past bit
    // 31. The worlds reach the first stop and fields that run; a field
    // past bit 31 is a constant in the interpreter's refusal tests.
    let program = alone_program(EXTRACT_SIGNED);
    let outcome = |world: &Wave64| extracted_signed(world.sgprs[0], world.sgprs[1]).err();
    for want in [None, Some(FIELD_WIDTH)] {
        assert!(worlds.iter().any(|w| outcome(w) == want), "{want:?}");
    }
    alone_program(&EXTRACT_PAST_BIT_31);
    for form in [lower, lower_lane] {
        let lowered = form(&program, corpus::STEP_LIMIT);
        assert!(lowered
            .hlsl()
            .contains(" s_bfe_i32(single(0u), field, scc)"));
        let refusals = lowered.stops().iter().map(|stop| match stop {
            Stop::Program(Error::Refused { refusal, .. }) => Some(*refusal),
            _ => None,
        });
        assert_eq!(
            refusals.collect::<Vec<_>>(),
            [Some(FIELD_WIDTH), Some(SIGNED_FIELD_END)]
        );
    }
    for world in &worlds {
        let ran = world.clone().run(&program, limit);
        assert_eq!(ran.is_err(), outcome(world).is_some(), "{ran:?}");
    }
}

#[test]
fn the_float_worlds_run_the_arithmetic_whole_and_every_edge_alone() {
    let limit = u64::from(corpus::STEP_LIMIT);
    let worlds = corpus::worlds();
    // Sums, products and fused sums of every triple, and of the two
    // worlds of normals with moderate exponents after it; those also run
    // the root and the reciprocal.
    let arithmetic = [ADD, MULTIPLY, FUSED, FUSED_ONTO, LEAST];
    for (world, more) in [
        (0, &[][..]),
        (1, &[ROOT, RECIPROCAL]),
        (2, &[ROOT, RECIPROCAL]),
    ] {
        let wave = &worlds[corpus::TRIPLES_WORLD + world];
        assert_eq!(wave.exec, u64::MAX);
        for words in arithmetic.iter().chain(more) {
            let ran = wave.clone().run(&alone_program(words), limit);
            assert_eq!(ran, Ok(2), "world {world}, {words:#x?}");
        }
    }
    // Each edge is the triple of some lane run alone, and each stops some
    // float opcode there.
    let lanes: Vec<[u32; 3]> = corpus::lone_worlds()
        .iter()
        .map(|lane| [0, 2, 3].map(|reg| lane.vgpr(reg, 0)))
        .collect();
    for edge in corpus::FLOAT_EDGES {
        assert!(lanes.contains(&edge), "{edge:#x?}: not a lane run alone");
    }
    for world in &worlds[corpus::FIRST_EDGE_WORLD..] {
        assert!(world.clone().run(&alone_program(ADD), limit).is_err());
    }
}

#[test]
fn a_shader_names_each_stop_as_the_interpreter_does() {
    // However a wave stops on the interpreter, but for the step limit,
    // the shader has that stop to give: a whole wave in the wave form, and
    // a lane alone in the form of one lane, a pixel's with its helpers
    // too; each in waves of both sizes.
    let limit = corpus::STEP_LIMIT;
    let lane = |wave, pixel_quads| LaneLaunch {
        wave,
        pixel_quads,
        ..LaneLaunch::default()
    };
    let programs = corpus::programs();
    names_each_stop(&programs, &corpus::worlds(), |p| lower(p, limit));
    names_each_stop(&programs, &corpus::lone_worlds(), |p| lower_lane(p, limit));
    // A vertex's lane that stores.
    let mut storing = corpus::lone_worlds();
    for world in &mut storing {
        world.stores = true;
    }
    names_each_stop(&programs, &storing, |p| {
        let launch = LaneLaunch {
            wide: true,
            stores: true,
            ..LaneLaunch::default()
        };
        lower_lane_with(p, limit, launch)
    });
    let narrow = corpus::narrow_programs();
    names_each_stop(&narrow, &corpus::worlds_of(Wave::Wave32), |p| {
        lower_sized(p, Wave::Wave32, limit)
    });
    names_each_stop(&narrow, &corpus::lone_worlds_of(Wave::Wave32), |p| {
        lower_lane_with(p, limit, lane(Wave::Wave32, false))
    });
    for wave in [Wave::Wave64, Wave::Wave32] {
        let (programs, worlds) = (corpus::helper_programs(wave), corpus::pixel_worlds(wave));
        names_each_stop(&programs, &worlds, |p| {
            lower_lane_with(p, limit, lane(wave, true))
        });
    }
}

/// Checks that each of `programs`, lowered by `form`, has the stop each of
/// `worlds` ends it with on the interpreter.
fn names_each_stop(programs: &[Vec<u32>], worlds: &[Wave64], form: impl Fn(&[u32]) -> Lowered) {
    for program in programs {
        let lowered = form(program);
        let launched = lowered.layout.lanes();
        for world in worlds {
            let limit = u64::from(corpus::STEP_LIMIT);
            let stopped = match world.clone().run(program, limit) {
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
    // world's M0 is its primitive mask.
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
            match packing_difference(shape, world, u64::from(corpus::STEP_LIMIT), 1) {
                Ok(lane) => {
                    assert_eq!(lane, None, "{name} shape, world {index}");
                    compared += usize::from(world.exec != 0);
                }
                // A world whose M0 is not its mask.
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
fn every_world_reads_a_programs_own_data_each_way() {
    let data = &corpus::OWN_DATA[corpus::OWN_DATA.len() - 4..];
    for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
        let before = wave.clone();
        wave.run(corpus::OWN_DATA, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        assert_eq!(wave.sgprs[4..7], [data[0], data[1], data[3]], "{index}");
        for lane in (0..LANES).filter(|lane| wave.exec >> lane & 1 == 1) {
            let v0 = before.vgpr(0, lane) as usize;
            let [global, buffer, typed] = [3, 1, 4].map(|reg| wave.vgpr(reg, lane));
            assert_eq!(global, data[v0 >> 2 & 1], "{index}, lane {lane}");
            assert_eq!(buffer, data[v0 & 1], "{index}, lane {lane}");
            assert_eq!(typed, buffer, "{index}, lane {lane}");
        }
    }
}

#[test]
fn every_writable_world_stores_what_it_reads_of_a_programs_own_data() {
    for (index, mut wave) in corpus::writable_worlds(Wave::Wave64)
        .into_iter()
        .enumerate()
    {
        wave.run(corpus::OWN_DATA_STORED, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        for lane in (0..LANES).filter(|lane| wave.exec >> lane & 1 == 1) {
            let want = [0x2222_2222, 0x3333_3333][lane % 2];
            assert_eq!(wave.memory.dwords[lane], want, "{index}, lane {lane}");
        }
    }
}

#[test]
fn every_world_reads_its_memory_through_the_pointer_it_builds() {
    for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
        let dwords = wave.memory.dwords.clone();
        wave.run(corpus::READ_POINTER, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        assert_eq!(wave.sgprs[4..20], dwords[0x3e..0x4e], "world {index}");
        assert_eq!(wave.sgprs[2..4], dwords[0xfe..], "world {index}");
    }
}

#[test]
fn every_world_reads_the_same_dwords_in_each_lane_by_a_plain_load() {
    for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
        let dwords = wave.memory.dwords.clone();
        let exec = wave.exec;
        wave.run(corpus::PLAIN_LOAD, u64::from(corpus::STEP_LIMIT))
            .unwrap_or_else(|e| panic!("world {index}: {e}"));
        for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
            let read: Vec<u32> = (4..8).map(|reg| wave.vgpr(reg, lane)).collect();
            assert_eq!(read, dwords[4..8], "world {index} lane {lane}");
        }
    }
}

#[test]
fn every_world_drops_the_stores_and_reads_0_through_a_descriptor_of_no_records() {
    // Its base lies outside the memory, so a formed address would stop the
    // wave as memory not given; WARP compares the lowered compute program
    // with this ([`warp`], docs/shader-draw-form.md §12.4 step 40). Nor does
    // a null view's give an address (step 122).
    for program in [corpus::NO_RECORDS, corpus::NULL_BUFFER] {
        assert!(corpus::writing_programs().contains(&program.to_vec()));
        for (index, mut wave) in corpus::writable_worlds(Wave::Wave64)
            .into_iter()
            .enumerate()
        {
            let dwords = wave.memory.dwords.clone();
            let exec = wave.exec;
            wave.run(program, u64::from(corpus::STEP_LIMIT))
                .unwrap_or_else(|e| panic!("world {index}: {e}"));
            assert_eq!(wave.memory.dwords, dwords, "world {index}");
            for lane in (0..LANES).filter(|lane| exec >> lane & 1 == 1) {
                let read: Vec<u32> = (4..14).map(|reg| wave.vgpr(reg, lane)).collect();
                assert_eq!(read, [0; 10], "world {index} lane {lane}");
            }
        }
    }
}

#[test]
fn every_world_reads_0_for_a_scalar_load_s_dwords_wholly_past_its_bound() {
    // The worlds' memory's dwords 2 and 3 are inside a bound of 16 bytes.
    let cases: [(&[u32], std::ops::Range<usize>, usize, u64); 4] = [
        (corpus::SCALAR_UNALIGNED_PAST, 8..12, 0, 4),
        (corpus::SCALAR_PARTLY_PAST, 8..12, 2, 2),
        (corpus::SCALAR_SGPR_PAST, 4..6, 0, 2),
        (corpus::SCALAR_ONE_PAST, 4..5, 0, 1),
    ];
    for (program, sgprs, inside, zeroed) in cases {
        // The lowered program says it may zero-fill, for its dispatches
        // to be counted (`Hatch::ScalarLoadPastBoundZero`); WARP compares
        // what it leaves ([`warp`]).
        assert!(lower(program, corpus::STEP_LIMIT).past_bound_zero());
        for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
            let dwords = wave.memory.dwords.clone();
            wave.run(program, u64::from(corpus::STEP_LIMIT))
                .unwrap_or_else(|e| panic!("world {index}: {e}"));
            let mut want = dwords[2..2 + inside].to_vec();
            want.resize(sgprs.len(), 0);
            assert_eq!(wave.sgprs[sgprs.clone()], want, "world {index}");
            assert_eq!(wave.past_bound_zeroed, zeroed, "world {index}");
        }
    }
}

#[test]
fn every_world_stops_a_scalar_load_at_its_first_dword_s_reason() {
    let cases = [
        (corpus::SCALAR_BELOW_THEN_PAST, NOT_GIVEN),
        (corpus::SCALAR_STRADDLE, SCALAR_PAST_BOUND),
        (corpus::SCALAR_PAST_4_GIB, SCALAR_PAST_BOUND),
    ];
    for (program, want) in cases {
        for (index, mut wave) in corpus::worlds().into_iter().enumerate() {
            match wave.run(program, u64::from(corpus::STEP_LIMIT)) {
                Err(Error::Refused { refusal, .. }) => assert_eq!(refusal, want, "world {index}"),
                other => panic!("world {index}: {other:?}"),
            }
        }
    }
}

/// The typed loads (MUBUF `buffer_load_format_*`, MTBUF
/// `tbuffer_load_format_*`) the interpreter runs.
const TYPED_LOAD: &str = "buffer_load_format_";

#[test]
fn every_typed_program_that_builds_its_descriptor_runs_whole_on_some_world() {
    // The interpreter's tests' typed programs that set up s[0:3] first:
    // with the worlds' memory as their elements, each must reach the end
    // somewhere, so that WARP compares the formats' values and not only
    // their refusals.
    let typed: Vec<Vec<u32>> = corpus::programs()
        .into_iter()
        .filter(|program| {
            let mut at = 0;
            let mut names = Vec::new();
            while let Ok((inst, len)) = anaconda_rdna::decode_wave(program, at, Wave::Wave64) {
                names.push(inst.info.name);
                at += len;
            }
            names.len() > 2 && names.iter().any(|name| name.contains(TYPED_LOAD))
        })
        .collect();
    assert!(typed.len() >= 7, "{} typed programs", typed.len());
    for program in &typed {
        let whole = corpus::worlds()
            .into_iter()
            .filter(|world| world.exec != 0)
            .filter_map(|mut world| {
                // For the program that stores what it then loads.
                world.writable = true;
                world.run(program, u64::from(corpus::STEP_LIMIT)).ok()
            })
            .count();
        assert!(whole > 0, "{program:#x?} runs whole on no world");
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

#[test]
fn the_vertex_shape_from_sgprs_takes_its_base_from_s8_and_s9() {
    use anaconda_rdna::decode;
    let program = corpus::VERTEX_FROM_SGPRS;
    let mut at = 0;
    let mut said = Vec::new();
    for _ in 0..6 {
        let (instruction, dwords) = decode(program, at).unwrap();
        said.push(instruction.to_string());
        at += dwords;
    }
    assert_eq!(
        said,
        [
            "s_mov_b32 s0, s8",
            "s_or_b32 s1, s9, 0x10000",
            "s_mov_b32 s2, -1",
            "s_mov_b32 s3, 0x11014fac",
            "v_lshlrev_b32_e32 v1, 4, v0",
            "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen",
        ]
    );
    // The rest is the vertex shape's, after its literal moves and mask.
    assert_eq!(program[at..], corpus::VERTEX_SHAPE[11..]);

    // Given the shape's base in s[8:9], vertex 3 exports what the shape's
    // vertex 0x30 does.
    const BASE: u64 = 0x1_ffff_ff00;
    let run = |program: &[u32], index: u32| {
        let mut wave = Wave64::new();
        wave.launched = 1;
        wave.exec = 1;
        wave.sgprs[8] = BASE as u32;
        wave.sgprs[9] = (BASE >> 32) as u32;
        wave.memory = anaconda_wave::memory::Memory {
            base: BASE,
            dwords: (0..64).collect(),
        };
        wave.set_vgpr(0, 0, index);
        wave.run(program, u64::from(corpus::STEP_LIMIT)).unwrap();
        wave.exports
    };
    let exported = run(program, 3);
    assert!(!exported.is_empty());
    assert_eq!(exported, run(corpus::VERTEX_SHAPE, 0x30));
}

/// The mesh-shaped program the WARP mesh tests run (docs/shader-draw-form.md
/// §12.4 step 3) is what its comments say, is lowered whole, runs to the end
/// on the interpreter as both waves of each group, and hands on the
/// triangles it was written for; asking for more than 128 vertices, its
/// first group is refused.
#[test]
fn the_mesh_program_is_lowered_and_hands_on_its_two_triangles() {
    use anaconda_rdna::decode;
    use anaconda_shader::{assembly, lower_mesh};
    use anaconda_wave::mesh::{assemble, Meshlet, COUNTS};
    use corpus::mesh::{
        interpreted, memory, mesh_group_of_table, mesh_group_past_sharing, request, MESH_BASE,
        MESH_GROUP, MESH_TABLE_SGPR, SHARING_STEP_LIMIT,
    };

    // A Windows checkout may end its lines with CR LF.
    let source = include_str!("corpus/mesh.rs").replace('\r', "");
    let mut at = 0;
    while at < MESH_GROUP.len() {
        let (instruction, dwords) = decode(MESH_GROUP, at).unwrap();
        let hex = format!("{:08x}", MESH_GROUP[at]);
        let written = format!("0x{}_{}, // {instruction}\n", &hex[..4], &hex[4..]);
        assert!(source.contains(&written), "{written}");
        at += dwords;
    }

    // As it is, and past the bound from which its cases share functions.
    let sharing = mesh_group_past_sharing();
    for (program, step_limit, shared) in [
        (MESH_GROUP, corpus::STEP_LIMIT, false),
        (&sharing, SHARING_STEP_LIMIT, true),
    ] {
        let lowered = lower(program, step_limit);
        for stop in lowered.stops() {
            let lowered = !matches!(stop, Stop::NotLowered { .. });
            assert!(lowered, "every instruction is lowered: {stop}");
        }
        // A draw's waves, given eight regions, share in either; the
        // two-region form past the bound.
        let of_draw = lower_mesh(program, step_limit);
        for (lowered, shared) in [(&lowered, shared), (&of_draw, true)] {
            let waves = lowered.mesh_waves().unwrap();
            assert_eq!(waves.contains("shape_args["), shared);
            assert!(anaconda_shader::fxc_takes(&waves), "compiled by FXC");
        }
        assert!(assembly(&lowered).is_ok());
    }

    let groups_of = |program, memory, step_limit| -> Vec<Result<Meshlet, Refusal>> {
        let waves = interpreted(program, &memory, step_limit);
        for (_, _, ended) in &waves {
            assert!(ended.is_ok(), "{ended:?}");
        }
        let ran: Vec<Wave64> = waves.into_iter().map(|(_, ran, _)| ran).collect();
        ran.chunks_exact(2)
            .map(|group| assemble(&[group[0].clone(), group[1].clone()]))
            .collect()
    };
    let groups = |memory| groups_of(MESH_GROUP, memory, corpus::STEP_LIMIT);
    let meshlets = groups(memory(None));
    let mut shared = groups_of(&sharing, memory(None), SHARING_STEP_LIMIT);
    for meshlet in shared.iter_mut().flatten() {
        for vertex in meshlet.vertices.iter_mut().flatten() {
            let params = &mut vertex.parameters;
            assert_eq!(params.remove(&1), params.get(&0).copied());
            assert_eq!(params.remove(&2), Some(vertex.position));
        }
    }
    assert_eq!(shared, meshlets, "nothing else of a meshlet changes");
    let drawn = |meshlet: &Meshlet| -> Vec<(usize, [u32; 3])> {
        let triangles = meshlet.triangles.iter().enumerate();
        triangles.filter_map(|(p, t)| Some((p, (*t)?))).collect()
    };
    let first = meshlets[0].as_ref().unwrap();
    assert_eq!(first.triangles.len(), 2);
    assert_eq!(drawn(first), [(0, [0, 1, 2])]);
    let second = meshlets[1].as_ref().unwrap();
    assert_eq!(second.triangles.len(), 65);
    assert_eq!(drawn(second), [(64, [64, 65, 0])]);
    for meshlet in [first, second] {
        let shaded = meshlet.vertices.iter().flatten().count();
        assert_eq!(shaded, 3, "each triangle's corners are shaded");
    }

    // Its memory's address loaded from a table, it hands on the same: the
    // table here in the memory itself, past the records.
    let of_table = mesh_group_of_table();
    assert!(!lower(&of_table, corpus::STEP_LIMIT)
        .stops()
        .iter()
        .any(|stop| matches!(stop, Stop::NotLowered { .. })));
    let mut held = memory(None);
    let table = MESH_BASE + held.dwords.len() as u64 * 4;
    held.dwords
        .extend([MESH_BASE as u32, (MESH_BASE >> 32) as u32]);
    let mut wave = corpus::mesh::head(&held);
    wave.sgprs[usize::from(MESH_TABLE_SGPR)] = table as u32;
    wave.sgprs[usize::from(MESH_TABLE_SGPR) + 1] = (table >> 32) as u32;
    wave.sgprs[..2].fill(0);
    let group: [Wave64; 2] = std::array::from_fn(|n| {
        let mut wave = anaconda_wave::mesh::launch(&wave, corpus::mesh::FIRST_GROUP, n);
        wave.run(&of_table, u64::from(corpus::STEP_LIMIT)).unwrap();
        wave
    });
    assert_eq!(assemble(&group), meshlets[0]);

    // More than 128 vertices: the first group is refused, the second not.
    let refused = groups(memory(Some(request((129, 1)))));
    assert_eq!(refused[0], Err(COUNTS));
    assert!(refused[1].is_ok());
}
