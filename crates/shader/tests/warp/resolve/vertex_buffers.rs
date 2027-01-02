//! A draw whose vertices are fetched from two vertex buffers, made by the
//! resolver (docs/shader-draw-form.md §12.4 step 141).

use super::*;

/// [`FETCH_POSITION`] with all four channels fetched.
const FETCH_WHOLE: &[u32] = &[
    0xbe84_2104,
    0xf800_08cf,
    0x0706_0504,
    0xf800_020f,
    0x0706_0504,
    0xbf81_0000,
];

/// The fetch [`FETCH_WHOLE`] is lowered with, x and y from the first buffer
/// and z and w from the second, and what the resolver reads of it: their
/// slots are 2 and 0, so that a buffer is not its slot's number.
fn apart_fetch() -> (Fetch, [FetchFacts; 2]) {
    let pair = |buffer: u8| Input {
        first_vgpr: 4 + 2 * buffer,
        used: 0b11,
        format: Format::Float32 { components: 2 },
        offset: OFFSETS[usize::from(buffer)],
        buffer,
    };
    let facts = |n: usize| FetchFacts {
        slot: SLOTS[n],
        reads: OFFSETS[n] + 2 * FLOAT_BYTES,
        inputs: vec![FetchInput {
            semantic: format!("PAIR{n}"),
            offset: OFFSETS[n],
            components: 2,
            component_bytes: FLOAT_BYTES,
        }],
    };
    let fetch = Fetch {
        inputs: vec![pair(0), pair(1)],
        vertex_id: true,
        instance_id: false,
    };
    (fetch, [facts(0), facts(1)])
}

const SLOTS: [u32; 2] = [2, 0];
/// Where in a vertex of each buffer its pair lies, and the vertex's bytes.
const OFFSETS: [u32; 2] = [0, 4];
const STRIDES: [u32; 2] = [8, 16];

/// What this proves (§12.4 step 141): a draw whose vertices lie in two
/// vertex buffers, in commits neither its root view nor the other lies in,
/// reads each vertex's halves from both, from its first vertex on, with no
/// stop; a draw with no root view does too. With the second buffer in no
/// held commit, or running past its commit's end, the draw is refused
/// `Memory`, and with it not bound `VertexBuffer`.
#[test]
fn a_draw_fetches_from_two_vertex_buffers_in_commits_of_their_own() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    const IN_VIEW: usize = 0;
    const NO_ROOT_VIEW: usize = 1;
    // Declared first, so freed after the heaps.
    let apart: Vec<Allocation>;
    let (fetch, facts) = apart_fetch();
    let in_view = DrawPipeline {
        fetch: Box::leak(Box::new(facts)),
        ..pipeline_of(&lower_lane_fetching(FETCH_WHOLE, STEP_LIMIT, &fetch, false))
    };
    let launch = SgprLaunch {
        sources: Vec::new(),
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    };
    let described = Listed {
        pipelines: vec![
            in_view,
            DrawPipeline {
                launch: Ok(Box::leak(Box::new(launch))),
                ..in_view
            },
        ],
        asked: AtomicUsize::new(0),
    };
    let title = Title::of(&gpu, described, [IN_VIEW, NO_ROOT_VIEW].into(), |dwords| {
        dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
    });
    apart = places_apart(&title)
        .filter_map(|at| Allocation::at(at, UNTOUCHED))
        .take(2)
        .collect();
    assert_eq!(apart.len(), 2, "room for two allocations above 4 GiB");
    // Vertex 0 is not drawn. The others' w differ, so that one read from
    // another vertex's half moves its corner.
    const FIRST: u32 = 1;
    let vertex = |n: usize| {
        let w = (n + 1) as f32;
        let (x, y) = TRIANGLE[n];
        [x * w, y * w, DEPTH * w, w].map(f32::to_bits)
    };
    for (n, buffer) in apart.iter().enumerate() {
        for (at, v) in (FIRST..).zip((0..TRIANGLE.len()).map(vertex)) {
            let at = buffer.address() + u64::from(at * STRIDES[n] + OFFSETS[n]);
            write_dwords(at, &v[2 * n..2 * n + 2]);
        }
        buffer.commit(title.heaps());
    }
    let vertices = FIRST + TRIANGLE.len() as u32;
    let bound = [0, 1].map(|n| VertexBuffer {
        address: apart[n].address(),
        size: vertices * STRIDES[n],
        stride: STRIDES[n],
    });
    let draw = |description, second: Option<VertexBuffer>| {
        let root = (0, title.address);
        let mut list = bound_list(FLOAT4, RESOURCE, description, root, second, true);
        let first = bound_vertices(&mut list, SLOTS[0], bound[0]);
        list.push(first);
        list.push(Command::Draw {
            vertices: TRIANGLE.len() as u32,
            instances: 1,
            start_vertex: FIRST,
            start_instance: 0,
        });
        title.execute(&list)
    };
    let corner = TRIANGLE.map(|(x, y)| [x, y, DEPTH, 1.0]);
    let colour = pixel(&scene(), vertex(0));
    let clear = [CLEAR.to_bits(); CHANNELS];
    for description in [IN_VIEW, NO_ROOT_VIEW] {
        let executed = draw(description, Some(bound[1]));
        let counted = (
            executed.draws_made,
            executed.draws_fetch_assumed,
            executed.stops_reached,
        );
        assert_eq!(counted, (1, 1, 0), "{description}: {executed:?}");
        let pixels = target_pixels(&gpu, &title);
        let inside = triangle_drawn(&pixels, SIDE, &corner, colour, clear);
        assert!(inside > 0, "{description}");
    }
    let (elsewhere, past) = (
        VertexBuffer {
            address: UNHELD_AT,
            ..bound[1]
        },
        VertexBuffer {
            size: ALLOCATION_BYTES as u32 + STRIDES[1],
            ..bound[1]
        },
    );
    for (second, why) in [
        (Some(elsewhere), Unresolved::Memory),
        (Some(past), Unresolved::Memory),
        (None, Unresolved::VertexBuffer),
    ] {
        let executed = draw(IN_VIEW, second);
        assert_eq!(executed.draws_made, 0, "{why:?}: {executed:?}");
        assert_eq!(executed.draws_refused.of(why), 1, "{executed:?}");
    }
}
