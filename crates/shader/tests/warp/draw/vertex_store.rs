//! Vertices that store to the memory they read (docs/shader-draw-form.md
//! §12.4 step 130), drawn as points by a wide entry: the memory, the target
//! and the stops are as the interpreter leaves them, its vertices run one
//! after the other.

use super::*;
use anaconda_shader::give_written;
use anaconda_wave::memory::NOT_GIVEN;

/// The dword of the memory the records start at, in the fourth of its eight
/// pieces, and their number: one for each vertex but the last, whose index
/// `v0 / 16` is past them.
const RECORDS_AT: usize = 80;
const RECORDS: usize = 6;
const VERTICES: [u32; 4] = [1, 2, 5, 7];
/// The pixel each vertex is drawn at.
const DRAWN_AT: [(u32, u32); 4] = [(1, 2), (5, 3), (6, 6), (2, 7)];
/// The address the records' descriptor gives, its high half apart.
const RECORDS_LOW: u32 = 0x40;
const RECORDS_HIGH: u32 = 2;
/// Where in [`storing`] the store is.
const STORE_AT: usize = 14;
/// What the buffer read in place of the written one holds.
const STALE: u32 = 0xdead_beef;

/// A vertex program that stores its index v0 in record `v0 / 16` of the
/// buffer at [`RECORDS_LOW`] and the high half `high`, loads it back, and
/// exports the vertex shape's vertex with what it loaded as its parameter's
/// second channel; synthetic encodings.
#[rustfmt::skip]
fn storing(high: u32) -> [u32; 32] {
    [
        0xbe80_03ff, 0xffff_ff00, // s_mov_b32 s0, 0xffffff00
        0xbe81_03ff, 0x0001_0001, // s_mov_b32 s1, 0x10001
        0xbe82_03c1, // s_mov_b32 s2, -1
        0xbe83_03ff, 0x1101_4fac, // s_mov_b32 s3, 0x11014fac
        0xbe84_03c0, // s_mov_b32 s4, 64
        0xbe85_03ff, 0x0004_0000 | high, // s_mov_b32 s5, 0x4000<high>
        0xbe86_0386, // s_mov_b32 s6, 6
        0xbe87_0303, // s_mov_b32 s7, s3
        0xbf80_0000, // s_nop 0
        0x2c10_0084, // v_lshrrev_b32_e32 v8, 4, v0
        0xe070_2000, 0x8001_0008, // buffer_store_dword v0, v8, s[4:7], 0 idxen
        0xe030_2000, 0x8001_0908, // buffer_load_dword v9, v8, s[4:7], 0 idxen
        0x3602_00ff, 0x0000_03f0, // v_and_b32_e32 v1, 0x3f0, v0
        0xe038_1000, 0x8000_0401, // buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen
        0xe03c_1000, 0x8000_0101, // buffer_load_dwordx3 v[1:3], v1, s[0:3], 0 offen
        0x7e00_02f2, // v_mov_b32_e32 v0, 1.0
        0xbf8c_3f70, // s_waitcnt vmcnt(0)
        0x7e0a_0d09, // v_cvt_f32_u32_e32 v5, v9
        0xf800_08cf, 0x0003_0201, // exp pos0 v1, v2, v3, v0 done
        0xf800_020f, 0x0706_0504, // exp param0 v4, v5, v6, v7
        0xbf81_0000, // s_endpgm
    ]
}

/// The memory the vertices read and store in, and their indices.
fn stored_scene() -> (Memory, Vec<u32>) {
    let mut memory = Memory {
        base: MEMORY_BASE,
        dwords: (0..192).map(|n| 0x5eed_0000 + n).collect(),
    };
    let indices = VERTICES.map(|k| k * INDEX_STEP);
    for (index, at) in indices.into_iter().zip(DRAWN_AT) {
        placed(&mut memory, index, centre(at));
    }
    (memory, indices.to_vec())
}

/// What the vertices `indices` leave in the memory and the target on the
/// interpreter, each after the one before it.
fn interpreted(memory: &Memory, indices: &[u32]) -> (Memory, Vec<[u32; CHANNELS]>) {
    let mut memory = memory.clone();
    let mut drawn = vec![[CLEAR.to_bits(); CHANNELS]; (SIZE * SIZE) as usize];
    for (index, at) in indices.iter().zip(DRAWN_AT) {
        let mut wave = launched(&memory);
        wave.stores = true;
        wave.set_vgpr(0, 0, *index);
        let program = storing(RECORDS_HIGH);
        wave.run(&program, u64::from(STEP_LIMIT)).unwrap();
        let parameter = &wave.exports[&EXP_PARAM_FIRST];
        let parameter = match meaning(parameter, 0, ColourFormat::Abgr32) {
            Ok(Output::Parameter(parameter)) => parameter.map(|c| c.unwrap_or(0)),
            other => panic!("vertex {index}: {other:?}"),
        };
        drawn[(at.1 * SIZE + at.0) as usize] = pixel(&memory, parameter);
        memory = wave.memory;
    }
    (memory, drawn)
}

/// What this proves: each vertex's dword is in its record and nowhere else,
/// one whose index is past the records stores nothing, and each loads back
/// what it stored, through the buffer that writes the region though the one
/// that reads it holds something else. A 32-bit address is stored through
/// while the region is one of those that answer it. Where the launch names no
/// region to write, or another than the records', or the address is answered
/// by none, every vertex with a record stops at its store, counted, nothing
/// is stored and only the one past the records is drawn.
#[test]
fn vertices_store_in_the_region_they_are_given_to_write_and_in_no_other() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let (memory, indices) = stored_scene();
    let (after, drawn) = interpreted(&memory, &indices);
    let records = RECORDS_AT..RECORDS_AT + RECORDS;
    let stored: Vec<_> = (0..memory.dwords.len())
        .filter(|&n| after.dwords[n] != memory.dwords[n])
        .collect();
    assert_eq!(stored, [1, 2, 5].map(|k| records.start + k));

    let (regions, left) = (given(&memory, true), given(&after, true));
    let holding = |memory: &Memory| {
        let low = memory.base as u32;
        (low..low + 4 * memory.dwords.len() as u32).contains(&RECORDS_LOW)
    };
    let held = regions
        .iter()
        .position(holding)
        .expect("the records' region");
    assert_eq!(held, 4);
    let bound = uploaded(gpu.device(), &memory_image(&memory));
    let ps = lower_lane(PIXEL_SHAPE, STEP_LIMIT);
    let launch = LaneLaunch {
        wide: true,
        stores: true,
        ..LaneLaunch::default()
    };
    let low = held + 1;
    // The pixel of the vertex past the records.
    let (x, y) = DRAWN_AT[VERTICES.len() - 1];
    let last = (y * SIZE + x) as usize;
    for (name, high, low, written, stores) in [
        ("its own", RECORDS_HIGH, 0, Some(held), true),
        ("32 bits", 0, low, Some(held), true),
        ("32 bits past the low regions", 0, held, Some(held), false),
        ("none", RECORDS_HIGH, 0, None, false),
        ("another", RECORDS_HIGH, 0, Some(held + 1), false),
    ] {
        let vs = lower_lane_with(&storing(high), STEP_LIMIT, launch);
        let head = launched(&memory);
        let mut block = block(&vs, (&head, &regions), low);
        give_written(&mut block, written);
        let mut draw = Draw::new(&gpu, &vs, &ps, &memory, bound.clone());
        draw = draw.over(&gpu, &vs, (&head, &regions), low);
        draw.launch = uploaded(gpu.device(), &block);
        // The launch's region, or for none a stand-in.
        let region = written.unwrap_or(held);
        let stale = vec![STALE; regions[region].dwords.len()];
        draw.memory[region] = uploaded(gpu.device(), &stale);
        draw.written = Some(Counter::filled(gpu.device(), &regions[region].dwords));
        let ran = draw.run(&gpu, D3D_PRIMITIVE_TOPOLOGY_POINTLIST, &indices, &OPAQUE);
        let dwords = draw.written.as_ref().map(Counter::read).unwrap();
        let tally = HatchTally::new();
        assert_eq!(ps.draw_outcome(&ran.pixel_stops, &tally), [], "{name}");
        let reached = vs.draw_outcome(&ran.vertex_stops, &tally);
        if stores {
            assert_eq!(reached, [], "{name}");
            assert_eq!(dwords, left[region].dwords, "{name}");
            assert_eq!(ran.pixels, drawn, "{name}");
            continue;
        }
        let [(
            DrawStop::Program(Stop::Program(Error::Refused {
                offset, refusal, ..
            })),
            reaching,
        )] = &reached[..]
        else {
            panic!("{name}: {reached:?}");
        };
        assert_eq!((*offset, *refusal), (STORE_AT, NOT_GIVEN), "{name}");
        // Each of the three vertices with a record, each time it ran.
        assert!(*reaching >= 3, "{name}: {reaching}");
        assert_eq!(dwords, regions[region].dwords, "{name}");
        let mut unstopped = vec![[CLEAR.to_bits(); CHANNELS]; drawn.len()];
        unstopped[last] = drawn[last];
        assert_eq!(ran.pixels, unstopped, "{name}");
    }
}
