//! Draws whose vertices store to title memory, made by the resolver
//! (docs/shader-draw-form.md §12.4 step 130): what they store is in the
//! title's bytes for the draws, dispatches and argument reads after them,
//! and a buffer the draw cannot be given stops only the vertices that store
//! to it.

use super::*;
use std::sync::atomic::AtomicBool;

/// A vertex program that reads its vertex as [`VERTEX_FROM_SGPRS`] does,
/// stores its x, y and depth at 16 times its number in the buffer whose
/// descriptor is in slot 0 of table 1, and exports it. The table's low half
/// is in s14. Synthetic encodings.
#[rustfmt::skip]
pub(super) const STORES_VERTEX: &[u32] = &[
    0xbe80_0308, // s_mov_b32 s0, s8
    0x8801_ff09, 0x0001_0000, // s_or_b32 s1, s9, 0x10000
    0xbe82_03c1, // s_mov_b32 s2, -1
    0xbe83_03ff, 0x1101_4fac, // s_mov_b32 s3, 0x11014fac
    0xbe8f_0380, // s_mov_b32 s15, 0
    0xf408_0107, 0xfa00_0000, // s_load_dwordx4 s[4:7], s[14:15], 0x0
    0x3402_0084, // v_lshlrev_b32_e32 v1, 4, v0
    0x3410_0084, // v_lshlrev_b32_e32 v8, 4, v0
    0xe038_1000, 0x8000_0401, // buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen
    0xe03c_1000, 0x8000_0101, // buffer_load_dwordx3 v[1:3], v1, s[0:3], 0 offen
    0x7e00_02f2, // v_mov_b32_e32 v0, 1.0
    0xbf8c_0000, // s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
    0xe07c_1000, 0x8001_0108, // buffer_store_dwordx3 v[1:3], v8, s[4:7], 0 offen
    0xf800_08cf, 0x0003_0201, // exp pos0 v1, v2, v3, v0 done
    0xf800_020f, 0x0706_0504, // exp param0 v4, v5, v6, v7
    0xbf81_0000, // s_endpgm
];
/// Where [`STORES_VERTEX`] has loaded the V# it stores through, and
/// `s_buffer_load_dwordx4 s[4:7], s[4:7], 0x0`, which takes that one for a
/// buffer that holds the V#.
const LOADED_AT: usize = 9;
const THROUGH_BUFFER: [u32; 2] = [0xf428_0102, 0xfa00_0000];
/// Table 1's low half, as those programs take it.
pub(super) const TABLE: Source = Source {
    first: 14,
    kind: SourceKind::Table { parameter: 1 },
};
pub(super) const STORED_STRIDE: u32 = 16;

/// The descriptions: [`STORES_VERTEX`] with [`COLOUR_PIXEL`], the rows of
/// both naming their tables' slots; it with the pixel shape, its rows naming
/// none; the draw that fetches its vertices; the first, its V# loaded
/// through the buffer its slot names; and the second with that vertex
/// program, given two vertex buffers, which it does not read, where its rows
/// name no slot.
const STORES_IN_COLOUR: usize = 0;
const STORES: usize = 1;
const FETCHES_STORED: usize = 2;
const STORES_THROUGH: usize = 3;
const STORES_BESIDE_VERTICES: usize = 4;

/// Where in the allocation the vertices store to the colour of the pixels
/// that read it lies, and a count.
const COLOUR_AT: usize = 0x800;
/// Where beside it the V# lies that [`STORES_THROUGH`] loads.
const CONSTANTS_AT: usize = 0x900;
/// The argument three vertices store in their buffer, as the second vertex's
/// x, y and depth: [`STORED_GROUPS`] groups.
pub(super) const STORED_GROUPS: u32 = 4;
const ARGUMENTS_AT: usize = SCENE_AT - VERTEX_BYTES as usize * 3;

/// The draw descriptions, [`counts`]' program, and whether the host served
/// the title's last views.
pub(super) struct Served(DrawsAndCounts<Counts>, Arc<AtomicBool>);

impl Descriptions for Served {
    fn make(
        &self,
        description: usize,
        make: &mut dyn FnMut(&DrawPipeline<'_>) -> Result<usize, String>,
    ) -> Result<usize, String> {
        self.0.make(description, make)
    }

    fn compute(&self, program: usize) -> Result<ComputeLowering, String> {
        self.0.compute(program)
    }

    fn unserved(&self, _descriptor: u64) -> bool {
        !self.1.load(Ordering::Relaxed)
    }
}

/// The launch of a draw whose rows name root view 0, table 1 and `sources`.
pub(super) fn launched(sources: &[Source]) -> Result<&'static SgprLaunch, LaunchRefusal> {
    let view = Source {
        first: PAIR_FIRST,
        kind: SourceKind::View { parameter: 0 },
    };
    let launch = SgprLaunch {
        sources: [&[view, TABLE], sources].concat(),
        prim_mask_sgpr: Some(USER_SGPRS as u8),
    };
    Ok(Box::leak(Box::new(launch)))
}

fn descriptions() -> Listed<'static> {
    let stores = LaneLaunch {
        stores: true,
        ..WIDE_LANE
    };
    let (head, tail) = STORES_VERTEX.split_at(LOADED_AT);
    let through = [head, &THROUGH_BUFFER, tail].concat();
    let [vs, through] =
        [STORES_VERTEX, &through].map(|program| lower_lane_with(program, STEP_LIMIT, stores));
    let colours = Source {
        first: COLOUR_TABLE_SGPR,
        kind: SourceKind::Table {
            parameter: COLOUR_TABLE,
        },
    };
    let wide = |pixel| lower_lane_with(pixel, STEP_LIMIT, WIDE_LANE);
    let in_colour = |vs| DrawPipeline {
        launch: launched(&[colours]),
        table_slots: [&[(1, 0)], &[(COLOUR_TABLE, 0)]],
        ..pipeline_with(vs, &wide(COLOUR_PIXEL))
    };
    let alone = |vs| DrawPipeline {
        launch: launched(&[]),
        ..pipeline_with(vs, &wide(PIXEL_SHAPE))
    };
    let fetches = described().pipelines[FETCHES];
    let second = FetchFacts {
        slot: 1,
        ..position_facts()
    };
    let beside_vertices = DrawPipeline {
        fetch: Box::leak(Box::new([position_facts(), second])),
        ..alone(&through)
    };
    Listed {
        pipelines: vec![
            in_colour(&vs),
            alone(&vs),
            fetches,
            in_colour(&through),
            beside_vertices,
        ],
        asked: AtomicUsize::new(0),
    }
}

/// A title with the scene and its argument as vertices, a 0 count, and two
/// commits above 4 GiB: the tables' and the one its draws store to.
pub(super) struct Stored {
    title: Option<Title>,
    pub(super) tables: Allocation,
    pub(super) target: Allocation,
    served: Arc<AtomicBool>,
}

impl Drop for Stored {
    fn drop(&mut self) {
        // The allocations are freed after the heaps.
        drop(self.title.take());
    }
}

impl Stored {
    fn new(gpu: &Arc<GpuContext>) -> Stored {
        Stored::of(gpu, descriptions())
    }

    /// One whose descriptions are `draws`.
    pub(super) fn of(gpu: &Arc<GpuContext>, draws: Listed<'static>) -> Stored {
        let served = Arc::new(AtomicBool::new(true));
        let listed = (0..draws.pipelines.len()).collect();
        let draws = Served(DrawsAndCounts(draws, counts()), served.clone());
        let title = Title::of(gpu, draws, listed, |dwords| {
            dwords[SCENE_AT / 4..].copy_from_slice(&scene().dwords);
            let second = (ARGUMENTS_AT + VERTEX_BYTES as usize) / 4;
            dwords[second..][..3].copy_from_slice(&[STORED_GROUPS, 1, 1]);
            dwords[COUNT_AT / 4] = 0;
        });
        let mut apart = places_apart(&title).filter_map(|at| Allocation::at(at, UNTOUCHED));
        let (tables, target) = (apart.next().unwrap(), apart.next().unwrap());
        drop(apart);
        tables.commit(title.heaps());
        target.commit(title.heaps());
        let stored = Stored {
            title: Some(title),
            tables,
            target,
            served,
        };
        stored.fill(stored.target.address());
        stored
    }

    pub(super) fn title(&self) -> &Title {
        self.title.as_ref().unwrap()
    }

    /// The table of the colour's descriptor, after the vertices' table.
    fn colours(&self) -> u64 {
        self.tables.address() + TABLE_READ_BYTES
    }

    /// Writes the target's commit as it is before a draw, the colour in it,
    /// and the tables, the first two slots of table 1 each naming the buffer
    /// at `buffer`, or for 0 one of no bytes.
    pub(super) fn fill(&self, buffer: u64) {
        self.target.fill(UNTOUCHED);
        let colour = IMAGE_COLOUR.map(f32::to_bits);
        let at = self.target.address() + COLOUR_AT as u64;
        // SAFETY: inside a live allocation the replayer has finished with.
        unsafe { std::ptr::copy_nonoverlapping(colour.as_ptr(), at as *mut u32, 4) };
        let record = match buffer {
            0 => [0; DESCRIPTOR_BYTES],
            _ => raw_record(buffer, 48),
        };
        write_table(self.tables.address(), &[record; 2]);
        write_table(self.colours(), &[raw_record(at, 16)]);
    }

    /// The target's dwords after [`Self::fill`] and a draw of the vertices
    /// of `vertices`, four dwords each, of which each stores three.
    pub(super) fn after(&self, vertices: &[u32]) -> Vec<u32> {
        let mut dwords = vec![UNTOUCHED; ALLOCATION_BYTES / 4];
        dwords[COLOUR_AT / 4..][..4].copy_from_slice(&IMAGE_COLOUR.map(f32::to_bits));
        for (to, from) in dwords.chunks_exact_mut(4).zip(vertices.chunks_exact(4)) {
            to[..3].copy_from_slice(&from[..3]);
        }
        dwords
    }

    pub(super) fn dwords(&self) -> Vec<u32> {
        dwords_at(self.target.address(), ALLOCATION_BYTES)
    }

    /// A draw of `description`'s three vertices, those at `vertices`.
    pub(super) fn draw(&self, description: usize, vertices: u64) -> Recording {
        self.list(description, vertices, &[DRAW])
    }

    /// `commands` after the state [`Self::draw`] sets.
    fn list(&self, description: usize, vertices: u64, commands: &[Command]) -> Recording {
        let mut list = list(description, 0, vertices, 0, true);
        for (index, handle) in [
            (1, self.tables.address()),
            (COLOUR_TABLE.into(), self.colours()),
        ] {
            list.push(Command::GraphicsRootTable { index, handle });
        }
        commands.iter().for_each(|&command| list.push(command));
        list
    }

    /// Adds to `list` an indirect dispatch of [`counts`]' program, which adds
    /// to the title's count, of the groups at `at`, an argument replay takes
    /// for the CPU's.
    pub(super) fn dispatch_indirect(&self, list: &mut Recording, at: u64) {
        let count = self.title().host as u64 + COUNT_AT as u64;
        let bound = count_list(Some(count), [1; 3]);
        let (_, bind) = bound.commands().split_last().unwrap();
        bind.iter().for_each(|&command| list.push(command));
        let index = list.commands().len();
        list.push(Command::DispatchIndirect {
            arguments: 0,
            offset: 0,
        });
        let argument = Argument {
            at,
            buffer: at,
            writer: Writer::Cpu,
        };
        list.set_arguments(vec![(index, argument)]);
    }
}

const DRAW: Command = Command::Draw {
    vertices: 3,
    instances: 1,
    start_vertex: 0,
    start_instance: 0,
};

/// The draws made, those of them counted as stores assumed, the stops their
/// shaders reached and the slots passed over.
pub(super) fn counted(executed: &Executed) -> (u64, u64, u64, u64) {
    (
        executed.draws_made,
        executed.draws_store_assumed,
        executed.stops_reached,
        executed.slots_in_no_commit,
    )
}

/// What this proves: each vertex's dwords land in the title's bytes and no
/// other changes, the pixels of the same draw reading their colour from the
/// commit stored to. A draw after it in the same host list fetches the
/// vertices it stored, a dispatch after both adds to the first's x, and each
/// storing draw is counted assumed, with no stop.
#[test]
fn a_draws_vertices_store_to_the_buffer_their_table_names_for_later_work_to_read() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    let clear = [CLEAR.to_bits(); CHANNELS];
    let corner: Vec<[f32; 4]> = (0..3).map(|n| fetched_vertex(n).0).collect();
    let drawn_in = |colour| {
        let pixels = target_pixels(&gpu, title);
        assert!(triangle_drawn(&pixels, SIDE, &corner, colour, clear) > 0);
    };

    let storing = stored.draw(STORES_IN_COLOUR, title.address);
    assert_eq!(counted(&title.execute(&storing)), (1, 1, 0, 0));
    let mut after = stored.after(&scene().dwords[..12]);
    assert!(stored.dwords() == after);
    drawn_in(IMAGE_COLOUR.map(f32::to_bits));

    stored.fill(stored.target.address());
    let fetched = VertexBuffer {
        address: stored.target.address(),
        size: 3 * STORED_STRIDE,
        stride: STORED_STRIDE,
    };
    let root = (0, title.address);
    let fetching = list_into(
        FLOAT4,
        RESOURCE,
        FETCHES_STORED,
        root,
        Some(fetched),
        3,
        true,
    );
    let count = count_list(Some(stored.target.address()), [1, 1, 1]);
    let sent = gpu.queue().timeline().sent();
    let executed = title.execute_all(&[&storing, &fetching, &count]);
    assert_eq!(counted(&executed), (2, 1, 0, 0), "{executed:?}");
    assert_eq!(executed.dispatches_made, 1);
    assert_eq!(
        gpu.queue().timeline().sent(),
        sent + 2,
        "the draws' list, then the dispatch's"
    );
    drawn_in(pixel(&scene(), fetched_vertex(0).1));
    after[0] += GROUP_LANES;
    assert!(stored.dwords() == after);

    // After the dispatch in one list, whose sum they store over, then again
    // from the vertices stored, each over the ones it read.
    after[0] -= GROUP_LANES;
    stored.fill(stored.target.address());
    let again = stored.draw(STORES, stored.target.address());
    let executed = title.execute_all(&[&count, &storing, &again]);
    assert_eq!(counted(&executed), (2, 2, 0, 0), "{executed:?}");
    assert_eq!(executed.dispatches_made, 1);
    assert!(stored.dwords() == after);
}

/// What this proves: the V# the vertices store through is found in a buffer
/// that only a slot of their table names, or that lies in the commit of the
/// draw's second vertex buffer alone (§12.4 step 141), in a commit that no
/// table and no root view lies in, as the waves load it from there.
#[test]
fn a_draws_vertices_store_through_a_v_sharp_that_a_slots_buffer_holds() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    let target = stored.target.address();
    let constants = target + CONSTANTS_AT as u64;
    let beside = VertexBuffer {
        address: constants,
        ..title.fetched()
    };
    for description in [STORES_THROUGH, STORES_BESIDE_VERTICES] {
        stored.fill(target);
        write_table(stored.tables.address(), &[raw_record(constants, 16)]);
        write_table(constants, &[raw_record(target, 48)]);
        let mut after = stored.after(&scene().dwords[..12]);
        let held = dwords_at(constants, DESCRIPTOR_BYTES);
        after[CONSTANTS_AT / 4..][..held.len()].copy_from_slice(&held);
        let mut list = stored.list(description, title.address, &[]);
        for (slot, buffer) in [(0, title.fetched()), (1, beside)] {
            let bound = bound_vertices(&mut list, slot, buffer);
            list.push(bound);
        }
        list.push(DRAW);
        let executed = title.execute(&list);
        assert_eq!(counted(&executed), (1, 1, 0, 0), "{executed:?}");
        assert!(stored.dwords() == after, "{description}");
    }
}

/// What this proves: an indirect dispatch whose counts a draw's vertices
/// stored earlier in the same execute runs the groups they stored, read once
/// the draw has run though replay takes the argument for the CPU's, and so
/// does the next, with no wait of its own. One whose counts lie in another
/// commit is read without a wait.
#[test]
fn an_indirect_dispatch_runs_the_groups_a_draws_vertices_stored() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    let arguments = title.host as u64 + ARGUMENTS_AT as u64;
    let storing = stored.draw(STORES, arguments);
    let second = stored.target.address() + u64::from(STORED_STRIDE);
    for (at, flushes) in [(second, 1), (arguments + u64::from(VERTEX_BYTES), 0)] {
        stored.fill(stored.target.address());
        // SAFETY: in live allocations the replayer has finished with.
        let count = unsafe {
            (at as *mut [u32; 3]).write([if flushes == 0 { STORED_GROUPS } else { 0 }, 1, 1]);
            let count = title.host.cast::<u32>().add(COUNT_AT / 4);
            count.write(0);
            count
        };
        let mut indirect = Recording::new();
        stored.dispatch_indirect(&mut indirect, at);
        let executed = title.execute_all(&[&storing, &indirect, &indirect]);
        assert_eq!(counted(&executed), (1, 1, 0, 0), "{executed:?}");
        assert_eq!(executed.dispatches_made, 2, "{executed:?}");
        assert_eq!(executed.indirect_flushes, flushes);
        // SAFETY: as above.
        assert_eq!(unsafe { count.read() }, 2 * STORED_GROUPS * GROUP_LANES);
        // SAFETY: as above.
        let vertices = unsafe { std::slice::from_raw_parts(arguments as *const u32, 12) };
        assert!(stored.dwords() == stored.after(vertices));
    }
}

/// What this proves: a draw whose vertices' buffer lies in no held commit,
/// or whose descriptor's last view the host did not serve, is made and not
/// counted assumed, its vertices stop at their store and nothing is stored.
/// One whose descriptor is zeros, a buffer of no bytes, stores nothing and
/// draws.
#[test]
fn a_draw_not_given_its_vertices_buffer_is_made_and_stores_nothing() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    assert_stores_only_when_given(&gpu, &Stored::new(&gpu), STORES);
}

/// That each draw of `description`, which stores to what table 1 names, is
/// made, and where the buffer is not given stops and stores nothing.
pub(super) fn assert_stores_only_when_given(gpu: &GpuContext, stored: &Stored, description: usize) {
    let title = stored.title();
    let storing = stored.draw(description, title.address);
    let clear = [CLEAR.to_bits(); CHANNELS];
    let untouched = stored.after(&[]);
    let target = stored.target.address();
    for (name, buffer, served, stops) in [
        ("unheld", UNHELD_AT, true, true),
        ("unserved", target, false, true),
        ("zeros", 0, true, false),
    ] {
        stored.fill(buffer);
        stored.served.store(served, Ordering::Relaxed);
        let executed = title.execute(&storing);
        let (made, assumed, reached, _) = counted(&executed);
        assert_eq!((made, assumed), (1, 0), "{name}: {executed:?}");
        assert_eq!(reached > 0, stops, "{name}: {executed:?}");
        assert!(stored.dwords() == untouched, "{name}");
        let pixels = target_pixels(gpu, title);
        let drawn = pixels.iter().any(|pixel| *pixel != clear);
        assert_eq!(drawn, !stops, "{name}");
    }
}

/// What this proves (docs/shader-draw-form.md §12.4 step 136): the samples a
/// query counts are not known, and counted so once, when the vertices of its
/// draw stop, and when its pixels do. Over the same draw with the buffers
/// held, or the vertices' of no bytes, it counts the pixels drawn. One with a
/// stopped draw and a refused one is counted not known once too.
#[test]
fn a_query_over_a_draw_that_stops_is_not_known() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    let held = stored.target.address();
    let asking = [
        Command::BeginQuery(query(0)),
        DRAW,
        Command::EndQuery(query(0)),
        resolve_queries(1),
    ];
    for (name, description, buffer, colours, stops) in [
        (
            "held",
            STORES_IN_COLOUR,
            held,
            held + COLOUR_AT as u64,
            false,
        ),
        ("zeros", STORES, 0, held, false),
        ("vertices", STORES, UNHELD_AT, held, true),
        ("pixels", STORES_IN_COLOUR, held, UNHELD_AT, true),
    ] {
        stored.fill(buffer);
        write_table(stored.colours(), &[raw_record(colours, 16)]);
        let executed = title.execute(&stored.list(description, title.address, &asking));
        assert_eq!(executed.draws_made, 1, "{name}: {executed:?}");
        assert_eq!(executed.stops_reached > 0, stops, "{name}: {executed:?}");
        assert_eq!(executed.query_results_unknown, u64::from(stops), "{name}");
        let drawn = pixels_drawn(&gpu, title);
        assert_eq!(drawn > 0, !stops, "{name}");
        let count = if stops {
            Err(Unknown::Stopped)
        } else {
            Ok(drawn)
        };
        assert_eq!(title.counts(), [[count]], "{name}");
    }

    stored.fill(UNHELD_AT);
    // No draw from an instance past the first is served.
    let refused = Command::Draw {
        vertices: 3,
        instances: 1,
        start_vertex: 0,
        start_instance: 1,
    };
    let [begin, draw, end, resolve] = asking;
    let asking = [begin, draw, refused, end, resolve];
    let executed = title.execute(&stored.list(STORES, title.address, &asking));
    assert!(executed.stops_reached > 0, "{executed:?}");
    assert_eq!(executed.draws_refused.of(Unresolved::State), 1);
    assert_eq!(executed.query_results_unknown, 1);
    assert_eq!(title.counts(), [[Err(Unknown::NotCounted)]]);
}

/// What this proves (docs/shader-draw-form.md §12.4 step 136): a query whose
/// draws go to two host lists is not known for a stop in the first, and one
/// beside it, whose draws stop nowhere, counts them. So they are when their
/// results are read before their execute is settled; when they are read after
/// the next one has settled it and made draws of its own; and when a later
/// execute is the first to resolve them. Each result not known is counted
/// once, when the execute that resolves it is settled: one that only
/// resolves is settled in itself, and reports its own.
#[test]
fn a_stop_in_one_host_list_of_a_query_is_known_before_and_after_its_settle() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    stored.fill(UNHELD_AT);
    // Another table of the vertices', whose buffer has no bytes: none stops.
    let whole = stored.colours() + TABLE_READ_BYTES;
    write_table(whole, &[[0; DESCRIPTOR_BYTES]]);
    let bind = |handle| Command::GraphicsRootTable { index: 1, handle };
    let [both, second] = [0, 1].map(query);
    let mut commands = vec![Command::BeginQuery(both), DRAW];
    commands.extend([bind(whole), Command::BeginQuery(second)]);
    // More draws than one host list holds.
    commands.extend([DRAW; HANG_PIECES_LOGGED]);
    commands.extend([Command::EndQuery(second), Command::EndQuery(both)]);
    let asking = stored.list(STORES, title.address, &commands);
    let stops_last = [bind(whole), DRAW, bind(stored.tables.address()), DRAW];
    let other = stored.list(STORES, title.address, &stops_last);
    let mut resolving = Recording::new();
    resolving.push(resolve_queries(2));

    let (heaps, queue) = (title.heaps(), gpu.queue());
    let sent = queue.timeline().sent();
    let executed = heaps.execute(&[&asking, &resolving]);
    assert!(queue.timeline().sent() > sent + 1, "the list was not split");
    assert_eq!(executed.draws_made, HANG_PIECES_LOGGED as u64 + 1);
    assert_eq!(executed.query_results_unknown, 0, "not known to have run");
    queue.wait_idle().unwrap();
    let early = title.counts();
    assert_eq!(heaps.settle().query_results, 1);
    let drawn = pixels_drawn(&gpu, title);
    assert!(drawn > 0);
    let counts = [Err(Unknown::Stopped), Ok(drawn * HANG_PIECES_LOGGED as u64)];
    assert_eq!(early, [counts], "before the settle");

    heaps.execute(&[&asking, &resolving]);
    let late = heaps.query_results();
    let executed = heaps.execute(&[&other]);
    assert_eq!(executed.query_results_unknown, 1, "the settled one's");
    queue.wait_idle().unwrap();
    let late: Vec<_> = late.into_iter().map(|read| read()).collect();
    assert_eq!(late, [counts], "after the settle");

    heaps.execute(&[&asking]);
    let executed = heaps.execute(&[&other, &resolving]);
    assert_eq!(executed.query_results_unknown, 0, "nothing was resolved");
    queue.wait_idle().unwrap();
    assert_eq!(title.counts(), [counts], "resolved by a later execute");
    assert_eq!(heaps.settle().query_results, 1);

    let executed = heaps.execute(&[&resolving]);
    assert_eq!(executed.query_results_unknown, 1, "settled in itself");
    assert_eq!(title.counts(), [counts], "resolved alone");
    assert_eq!(heaps.settle().query_results, 0, "reported already");
}

/// What this proves (docs/shader-draw-form.md §12.4 step 136): a wait for
/// the GPU inside an execute, here for an indirect count in the commit a draw
/// stored to, loses no stop of the draws before it. A query over a stopped
/// draw before the wait and a whole one after it is not known, and one beside
/// it, whose draws on both sides stop nowhere, counts them.
#[test]
fn a_stop_before_a_wait_inside_an_execute_leaves_its_query_not_known() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::new(&gpu);
    let title = stored.title();
    stored.fill(UNHELD_AT);
    let target = stored.target.address();
    // Another table of the vertices', whose buffer is held: none stops.
    let held = stored.colours() + TABLE_READ_BYTES;
    write_table(held, &[raw_record(target, 48)]);
    let groups = target + CONSTANTS_AT as u64;
    // SAFETY: in a live allocation no list has named yet.
    unsafe { (groups as *mut [u32; 3]).write([1; 3]) };
    let [both, second] = [0, 1].map(query);
    let before = [
        Command::BeginQuery(both),
        DRAW,
        Command::GraphicsRootTable {
            index: 1,
            handle: held,
        },
        Command::BeginQuery(second),
        DRAW,
    ];
    let mut asking = stored.list(STORES, title.address, &before);
    let bound = |command: &&Command| matches!(command, Command::Pipeline(_));
    let pipeline = *asking.commands().iter().find(bound).unwrap();
    stored.dispatch_indirect(&mut asking, groups);
    for command in [
        pipeline,
        DRAW,
        Command::EndQuery(second),
        Command::EndQuery(both),
        resolve_queries(2),
    ] {
        asking.push(command);
    }
    let executed = title.execute(&asking);
    assert_eq!(executed.draws_made, 3, "{executed:?}");
    assert_eq!(executed.indirect_flushes, 1, "{executed:?}");
    assert!(executed.stops_reached > 0, "{executed:?}");
    assert_eq!(executed.query_results_unknown, 1);
    let drawn = pixels_drawn(&gpu, title);
    assert!(drawn > 0);
    assert_eq!(title.counts(), [[Err(Unknown::Stopped), Ok(2 * drawn)]]);
}
