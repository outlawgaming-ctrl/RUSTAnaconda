//! Draws that load from memory nothing of theirs names, made by the resolver
//! (docs/shader-draw-form.md §12.4 step 134): a stage stops there, its draw
//! reports the address, and every later draw reads the held commit there.

use super::vertex_store::{STORED_STRIDE, STORES_VERTEX};
use super::*;
use crate::warp::DWORD;

/// [`WIDE_LANE`] of a program that learns from its stops.
const LEARNING_LANE: LaneLaunch = LaneLaunch {
    learns: true,
    ..WIDE_LANE
};
/// The descriptions past [`MESH`]: a draw with no mesh, a mesh draw of
/// [`MESH`]'s programs, two draws with no mesh whose vertices store, the
/// second's without learning, and one whose pixels store and alone learn.
const PLAIN: usize = MESH + 1;
const MESH_AGAIN: usize = MESH + 2;
const STORES: usize = MESH + 3;
const STORES_ALONE: usize = MESH + 4;
const PIXELS_STORE: usize = MESH + 5;
/// Where in the buffer of [`VERTEX_READS`] the V# lies that [`STORES`]' store
/// through, and in that of [`PIXEL_READS`] the V# of [`PIXELS_STORE`]'s.
const STORED_V_AT: u64 = 0x900;
/// Which of [`Unnamed::buffers`] each stage reads.
const MESH_READS: usize = 0;
const VERTEX_READS: usize = 1;
const PIXEL_READS: usize = 2;

/// [`VERTEX_FROM_SGPRS`], its vertices in the buffer whose V# is in the view
/// heap's record of [`VERTEX_READS`].
fn vertex_off_the_heap() -> Vec<u32> {
    let base = [
        WAIT_SCALAR,
        0x8801_ff01, // s_or_b32 s1, s1, 0x10000
        0x0001_0000,
    ];
    [
        &heap_load(VERTEX_READS as u32)[..],
        &base,
        &VERTEX_FROM_SGPRS[3..],
    ]
    .concat()
}

/// [`STORES_VERTEX`], its vertices as [`vertex_off_the_heap`]'s and its V# at
/// [`STORED_V_AT`] in their buffer.
#[rustfmt::skip]
fn stores_off_the_heap() -> Vec<u32> {
    let base = [
        WAIT_SCALAR,
        0xf408_0100, 0xfa00_0000 + STORED_V_AT as u32, // s_load_dwordx4 s[4:7], s[0:1], STORED_V_AT
        WAIT_SCALAR,
        0x8801_ff01, 0x0001_0000, // s_or_b32 s1, s1, 0x10000
    ];
    [
        // s_mov_b32 s13, 0: the host takes no SGPR the launch does not name.
        &[0xbe8d_0380][..],
        &heap_load(VERTEX_READS as u32),
        &base,
        &STORES_VERTEX[3..6],
        &STORES_VERTEX[9..],
    ]
    .concat()
}

/// [`COLOUR_PIXEL`], its colour in the buffer whose V# is in the record of
/// [`PIXEL_READS`].
fn colour_off_the_heap() -> Vec<u32> {
    [&heap_load(PIXEL_READS as u32)[..], &COLOUR_PIXEL[2..]].concat()
}

/// [`colour_off_the_heap`] that first adds 1 to the first dword of the buffer
/// whose V# is at [`STORED_V_AT`] in the colour's.
#[rustfmt::skip]
fn counts_off_the_heap() -> Vec<u32> {
    let count = [
        WAIT_SCALAR,
        0xf408_0100, 0xfa00_0000 + STORED_V_AT as u32, // s_load_dwordx4 s[4:7], s[0:1], STORED_V_AT
        WAIT_SCALAR,
        0x7e00_0281, // v_mov_b32_e32 v0, 1
        0xe0c8_0000, 0x8001_0000, // buffer_atomic_add v0, off, s[4:7], 0
    ];
    [
        // s_mov_b32 s13, 0: as in `stores_off_the_heap`.
        &[0xbe8d_0380][..],
        &heap_load(PIXEL_READS as u32),
        &count,
        &COLOUR_PIXEL[2..],
    ]
    .concat()
}

/// A title whose mesh, vertex and pixel programs each read a buffer through a
/// V# off the bound view heap, which no row names, so the host gives no
/// region for it; the heap and each buffer in a held commit of its own.
struct Unnamed {
    title: Title,
    heap: Allocation,
    buffers: [Allocation; 3],
}

impl Unnamed {
    /// One over the title heaps `memory`, whose pixels run `pixel`.
    fn of(gpu: &Arc<GpuContext>, memory: TitleHeaps, pixel: &[u32]) -> Unnamed {
        let mesh = [
            &heap_load(MESH_READS as u32)[..],
            &mesh_group_of_table()[2..],
        ]
        .concat();
        let mesh = lower_mesh_given(&mesh, VGPRS, true, STEP_LIMIT);
        let vertex = lower_lane_with(&vertex_off_the_heap(), STEP_LIMIT, LEARNING_LANE);
        let pixel = lower_lane_with(pixel, STEP_LIMIT, LEARNING_LANE);
        let sources = [
            (0, SourceKind::View { parameter: 0 }),
            (DRAW_HEAP_SGPR, SourceKind::ViewHeap),
            (
                DRAW_INDEX_SGPR,
                SourceKind::Constants {
                    parameter: DRAW_INDEX_PARAMETER,
                    count: 1,
                },
            ),
        ]
        .map(|(first, kind)| Source { first, kind });
        let launch: &SgprLaunch = Box::leak(Box::new(SgprLaunch {
            sources: sources.to_vec(),
            prim_mask_sgpr: Some(USER_SGPRS as u8),
        }));
        let meshes = mesh_pipeline_lowered(&mesh, &pixel, sources.to_vec(), [&[], &[]]);
        let plain = DrawPipeline {
            launch: Ok(launch),
            ..pipeline_with(&vertex, &pixel)
        };
        let [stores, alone] = [true, false].map(|learns| {
            let lane = LaneLaunch {
                stores: true,
                learns,
                ..WIDE_LANE
            };
            let stores = lower_lane_with(&stores_off_the_heap(), STEP_LIMIT, lane);
            DrawPipeline {
                launch: Ok(launch),
                ..pipeline_with(&stores, &pixel)
            }
        });
        // s_mov_b64 s[8:9], s[0:1]: the root view, where it takes its address.
        let given = [&[0xbe88_0400], VERTEX_FROM_SGPRS].concat();
        let given = lower_lane_with(&given, STEP_LIMIT, WIDE_LANE);
        let counting = LaneLaunch {
            wide: true,
            stores: true,
            learns: true,
            ..PIXEL_LAUNCH
        };
        let counting = lower_lane_with(&counts_off_the_heap(), STEP_LIMIT, counting);
        let counting = DrawPipeline {
            launch: Ok(launch),
            ..pipeline_with(&given, &counting)
        };
        let described = Listed {
            pipelines: vec![meshes, plain, meshes, stores, alone, counting],
            asked: AtomicUsize::new(0),
        };
        let described = DrawsAndCounts(described, counts());
        let listed = (MESH..=PIXELS_STORE).collect();
        let fill = |dwords: &mut [u32]| dwords.fill(UNTOUCHED);
        let title = Title::of_heaps(memory, gpu, described, listed, fill);
        let apart: Vec<_> = places_apart(&title)
            .filter_map(|at| Allocation::at(at, UNTOUCHED))
            .take(4)
            .collect();
        let Ok([heap, mesh, vertices, colour]) = <[Allocation; 4]>::try_from(apart) else {
            panic!("no room for four allocations above 4 GiB");
        };
        let made = Unnamed {
            title,
            heap,
            buffers: [mesh, vertices, colour],
        };
        for allocation in made.buffers.iter().chain([&made.heap]) {
            allocation.commit(made.title.heaps());
        }
        let [mesh, vertices, colour] = made.buffers.each_ref().map(Allocation::address);
        made.name(MESH_READS, write_mesh_scene(mesh));
        write_dwords(vertices, &scene().dwords);
        made.name(VERTEX_READS, raw_record(vertices, 4 * SCENE_DWORDS as u32));
        write_dwords(colour, &IMAGE_COLOUR.map(f32::to_bits));
        made.name(PIXEL_READS, raw_record(colour, 16));
        made
    }

    /// Has the stage that `reads` buffer load `record` off the heap.
    fn name(&self, reads: usize, record: [u8; DESCRIPTOR_BYTES]) {
        let index = HEAP_LOADS_INDEX + reads as u32;
        write_heap_record_at(self.heap.address(), index, record);
    }

    /// A list that clears the target and draws by `description` with the view
    /// heap bound.
    fn list(&self, description: usize) -> Recording {
        let host = self.title.host as u64;
        let mut list = match description {
            PLAIN | STORES | STORES_ALONE | PIXELS_STORE => {
                list_into(FLOAT4, RESOURCE, description, (0, host), None, 0, true)
            }
            _ => {
                let bound = Command::Pipeline(recorded::Pipeline {
                    description,
                    state_carried: true,
                    topology_type: TOPOLOGY_TRIANGLE,
                    plan_changed: None,
                    mesh: true,
                    depth_unnamed: false,
                    rectangle_cull_ignored: false,
                });
                mesh_list_of(host, &[], bound)
            }
        };
        let values = list.copy(&HEAP_LOADS_INDEX.to_le_bytes()).unwrap();
        let index = DRAW_INDEX_PARAMETER.into();
        list.push(Command::GraphicsRootConstants { index, values });
        list.push(Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap: Some(ViewHeap {
                start: self.heap.address(),
                bytes: ALLOCATION_BYTES as u64,
            }),
        });
        list.push(match description {
            PLAIN | STORES | STORES_ALONE | PIXELS_STORE => Command::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
            _ => Command::DispatchMesh {
                x: FIRST_GROUP + GROUPS,
                y: 1,
                z: 1,
            },
        });
        list
    }

    /// Whether the one draw of `description`, made, stopped, and the reports
    /// before it that taught a commit.
    fn draw(&self, description: usize) -> (bool, u64) {
        let executed = self.title.execute(&self.list(description));
        assert_eq!(executed.draws_made, 1, "{executed:?}");
        let learned = executed.regions_learned_from_stop;
        (executed.stops_reached != 0, learned)
    }

    /// Draws by `description` until no stage stops, one commit a stop.
    fn learn(&self, description: usize) {
        let stopped = (0..=3).take_while(|_| self.draw(description).0).count();
        assert!(stopped <= 3, "three commits at most");
    }

    /// The tables of learned commits draws were given, and the views in them.
    fn given(&self) -> (u64, u64) {
        let resolver = self.title.heaps().resolver().unwrap();
        let counts = resolver.draws_learned_counts().expect("it is idle");
        assert_eq!(counts.left_out, 0);
        (counts.tables.count, counts.views)
    }

    /// The colour of the mesh draws' triangles, which cover pixels and nothing
    /// else does.
    fn assert_drawn(&self, gpu: &GpuContext, colour: [f32; CHANNELS]) {
        assert_scene_drawn_in(gpu, &self.title, Some(colour.map(f32::to_bits)));
    }
}

/// Writes `dwords` at `address`, in a test's allocation the replayer has
/// finished with.
fn write_dwords(address: u64, dwords: &[u32]) {
    // SAFETY: the allocation holds them there.
    unsafe { std::ptr::copy_nonoverlapping(dwords.as_ptr(), address as *mut u32, dwords.len()) };
}

/// What this proves: a mesh, a vertex and a pixel stage that each load from a
/// commit nothing of the draw names stop there, and each stop teaches every
/// draw that commit. A mesh draw is whole at its third execute, its mesh
/// stage's commit learned at the first and its pixels' at the second; a draw
/// with no mesh then stops for its vertices alone, as its pixels read what
/// the mesh draw's taught; and a description never drawn before stops for
/// nothing. Each execute makes one table. With `give_no_learned_regions`
/// (`ANACONDA_LEARNED_REGIONS_NOT_GIVEN`) every draw stops and nothing is
/// counted, as where FXC compiled the entries, whose text has no table.
#[test]
fn what_stops_one_stage_of_a_draw_is_given_to_every_later_draw() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    for not_given in [false, true] {
        let memory = TitleHeaps::new(gpu.device().clone());
        let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
        if not_given {
            let resolver = draws.title.heaps().resolver().unwrap();
            resolver.give_no_learned_regions();
        }
        if not_given || dxc::loaded().is_err() {
            let stopped: Vec<_> = (0..4).map(|_| draws.draw(MESH)).collect();
            assert!(stopped.iter().all(|(stopped, _)| *stopped), "{stopped:?}");
            assert!(stopped.iter().all(|(_, learned)| *learned == 0));
            assert_eq!(draws.given(), (0, 0));
            continue;
        }
        assert_eq!(draws.draw(MESH), (true, 0), "the mesh stage's");
        assert_eq!(draws.draw(MESH), (true, 1), "the pixels'");
        assert_eq!(draws.draw(MESH), (false, 1));
        draws.assert_drawn(&gpu, IMAGE_COLOUR);
        assert_eq!(draws.draw(PLAIN), (true, 0), "the vertices'");
        assert_eq!(draws.draw(PLAIN), (false, 1));
        let corner = [0, 1, 2].map(|n| vertex(&scene(), n * VERTEX_BYTES).0);
        let colour = IMAGE_COLOUR.map(f32::to_bits);
        let clear = [CLEAR.to_bits(); CHANNELS];
        let pixels = target_pixels(&gpu, &draws.title);
        assert!(triangle_drawn(&pixels, SIDE, &corner, colour, clear) > 0);
        assert_eq!(draws.draw(MESH_AGAIN), (false, 0));
        draws.assert_drawn(&gpu, IMAGE_COLOUR);
        assert_eq!(draws.given(), (5, 1 + 2 + 2 + 3 + 3));
    }
}

/// What this proves: the draws of one execute share one table, and a dispatch
/// between two of them that writes a commit they read through it gets a host
/// list of its own each time, as the draw before left the commit's buffer in
/// a read state. The draw after it reads what it wrote. The next execute
/// makes its own table.
#[test]
fn a_dispatch_that_writes_what_draws_learned_splits_their_lists() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    let memory = TitleHeaps::new(gpu.device().clone());
    let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
    draws.learn(MESH);
    // Two dispatches' counts under 1.0, which a half float cut short shows.
    let red = draws.buffers[PIXEL_READS].address();
    write_dwords(red, &[1.0f32.to_bits() - 2 * GROUP_LANES]);
    let writes = count_list(Some(red), [1, 1, 1]);
    let draw = draws.list(MESH);
    let splits = || {
        let counters = draws.title.heaps().counters().unwrap();
        counters.list_splits.unwrap()
    };
    let (split, (tables, _)) = (splits(), draws.given());
    let lists = [&draw, &writes, &draw, &writes, &draw];
    let executed = draws.title.execute_all(&lists);
    let made = (executed.draws_made, executed.dispatches_made);
    assert_eq!(made, (3, 2), "{executed:?}");
    assert_eq!(executed.stops_reached, 0, "{executed:?}");
    assert_eq!(splits() - split, 2, "before each write");
    let [_, green, blue, alpha] = IMAGE_COLOUR;
    draws.assert_drawn(&gpu, [1.0, green, blue, alpha]);
    assert_eq!(draws.given().0, tables + 1);
    draws.draw(MESH);
    assert_eq!(draws.given().0, tables + 2);
}

/// What this proves, with the title's page pool kept in card memory by chunk
/// (`ANACONDA_POOL_VRAM`): draws read a learned view of a page from its
/// chunk's twin; once a dispatch of the same execute writes the page through
/// another view, for which the chunk leaves card memory, the draw after it
/// gets a table made again, and reads the bytes written.
#[test]
fn draws_read_no_twin_let_go_of_since_their_table_was_made() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps.
    let pool = PoolSection::of(&[2, 2]);
    let memory = TitleHeaps::new(gpu.device().clone())
        .with_pool_vram(true, None, true, Some(gpu.adapter().clone()))
        .without_pool_trim_thread();
    let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
    pool.tell(draws.title.heaps());
    let [read, written] = [0, 1].map(|n| pool.views[n].1 as u64);
    let [_, rest @ ..] = IMAGE_COLOUR.map(f32::to_bits);
    write_dwords(read, &[1.0f32.to_bits() - GROUP_LANES]);
    write_dwords(read + 4, &rest);
    draws.name(PIXEL_READS, raw_record(read, 16));
    let twins = || {
        let seen = draws.title.heaps().counters().unwrap().pool.unwrap();
        (seen.twin_chunks, seen.written_chunks)
    };
    draws.learn(MESH);
    assert_eq!(twins(), (1, 0), "read from the chunk's twin");
    let tables = draws.given().0;
    let (draw, writes) = (draws.list(MESH), count_list(Some(written), [1, 1, 1]));
    let executed = draws.title.execute_all(&[&draw, &writes, &draw, &draw]);
    let made = (executed.draws_made, executed.dispatches_made);
    assert_eq!(made, (3, 1), "{executed:?}");
    assert_eq!(executed.stops_reached, 0, "{executed:?}");
    assert_eq!(twins(), (0, 1), "the write keeps the chunk in system RAM");
    assert_eq!(draws.given().0, tables + 2, "made again once");
    let [_, green, blue, alpha] = IMAGE_COLOUR;
    draws.assert_drawn(&gpu, [1.0, green, blue, alpha]);
}

/// What this proves: a commit past one view of the table is read through
/// several. The mesh draw's scene lies over the place where the first view
/// ends, and its colour at the commit's last bytes.
#[test]
fn draws_read_a_learned_commit_over_two_views() {
    const VIEW_BYTES: u64 = 256 << 20;
    const BYTES: u64 = VIEW_BYTES + ALLOCATION_BYTES as u64;
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps; apart from every other
    // allocation of the test.
    let large = (1..ADJACENT_TRIES as u64).find_map(|n| {
        let at = (ABOVE_4_GIB + (n << 32)) as *const _;
        let kind = MEM_RESERVE | MEM_COMMIT;
        // SAFETY: a fresh allocation at a free address, released by
        // `Allocation`'s drop.
        let host = unsafe { VirtualAlloc(Some(at), BYTES as usize, kind, PAGE_READWRITE) };
        (!host.is_null()).then(|| Allocation(host))
    });
    let allocation = large.expect("room above 4 GiB");
    let large = allocation.address();
    let memory = TitleHeaps::new(gpu.device().clone());
    let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
    draws.title.heaps().commit(large, BYTES).unwrap();
    // Half of the records before the second view.
    let scene = mesh::memory(None).dwords.len() as u64 * 4;
    let scene = write_mesh_scene(large + VIEW_BYTES - (scene / 2).next_multiple_of(64));
    draws.name(MESH_READS, scene);
    let colour = large + BYTES - 16;
    write_dwords(colour, &IMAGE_COLOUR.map(f32::to_bits));
    draws.name(PIXEL_READS, raw_record(colour, 16));
    assert_eq!(draws.draw(MESH), (true, 0));
    assert_eq!(
        draws.draw(MESH),
        (false, 1),
        "the mesh stage's and the pixels'"
    );
    draws.assert_drawn(&gpu, IMAGE_COLOUR);
    assert_eq!(draws.given(), (1, 2));
}

/// What this proves: the pixels of a draw load a T# from a learned commit,
/// and the draw is given the texture it names: the host reads the T# where
/// the wave does. Before the commit is learned the image is not given and the
/// pixels stop.
#[test]
fn a_draw_is_given_the_texture_whose_t_sharp_is_in_a_learned_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    // Made first, so freed after the heaps. Each block of BC1 is yellow.
    const BC1: u32 = 71;
    let yellow = [0xe0, 0xff, 0xe0, 0xff, 0, 0, 0, 0];
    let mut texels = HostPages::new(1).unwrap();
    let blocks = texels.bytes().chunks_exact_mut(yellow.len());
    blocks.for_each(|block| block.copy_from_slice(&yellow));
    let pixel = [
        // s_mov_b32 s13, 0: the host takes no SGPR the launch does not name.
        &[0xbe8d_0380][..],
        &heap_load(PIXEL_READS as u32),
        &[WAIT_SCALAR, 0xf40c_0a00, 0xfa00_0000], // s_load_dwordx8 s[40:47], s[0:1], 0x0
        &[0xf40c_0c00, 0xfa00_0020],              // s_load_dwordx8 s[48:55], s[0:1], 0x20
        &image_pixel(0)[4..],
    ]
    .concat();
    let memory = TitleHeaps::new(gpu.device().clone());
    let draws = Unnamed::of(&gpu, memory, &pixel);
    let streamed = Streamed::of(BC1, 8, 1, &texels);
    let t_sharps = [streamed.t_sharp(0); 2].concat();
    write_dwords(draws.buffers[PIXEL_READS].address(), &t_sharps);
    streamed.view(&draws.title);
    assert_eq!(draws.draw(MESH), (true, 0), "the mesh stage's");
    assert_eq!(draws.draw(MESH), (true, 1), "the pixels'");
    assert_eq!(draws.draw(MESH), (false, 1));
    // The second and third channels of one, and the third and fourth.
    draws.assert_drawn(&gpu, [1.0, 0.0, 0.0, 1.0]);
}

/// What this proves: the V# a draw's vertices store through is found in a
/// commit draws learned, as the vertices load it from there. Before it is
/// learned they stop and store nothing, and ones that do not learn, which
/// stop before the store, are given no region for it.
#[test]
fn a_draws_vertices_store_through_a_v_sharp_in_a_learned_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    let memory = TitleHeaps::new(gpu.device().clone());
    let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
    let target = draws.buffers[MESH_READS].address();
    let record = raw_record(target, 3 * STORED_STRIDE);
    let v_sharp = draws.buffers[VERTEX_READS].address() + STORED_V_AT;
    write_table(v_sharp, &[record]);
    let stored = || dwords_at(target, 3 * STORED_STRIDE as usize);
    let before = stored();
    assert_eq!(draws.draw(STORES), (true, 0), "the vertices'");
    assert!(stored() == before);
    assert_eq!(draws.draw(STORES), (true, 1), "the pixels'");
    let mut after = before;
    for (to, from) in after
        .chunks_exact_mut(4)
        .zip(scene().dwords.chunks_exact(4))
    {
        to[..3].copy_from_slice(&from[..3]);
    }
    assert!(stored() == after);
    for (description, stored_to) in [(STORES, 1), (STORES_ALONE, 0)] {
        let executed = draws.title.execute(&draws.list(description));
        assert_eq!(executed.draws_store_assumed, stored_to);
        assert_eq!(executed.stops_reached == 0, description == STORES);
    }
}

/// What this proves: the V# a draw's pixels store through is found in a commit
/// its pixels learned, where its vertices do not learn. Before it is learned
/// they stop and store nothing.
#[test]
fn a_draws_pixels_store_through_a_v_sharp_in_a_learned_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    let memory = TitleHeaps::new(gpu.device().clone());
    let draws = Unnamed::of(&gpu, memory, &colour_off_the_heap());
    write_dwords(draws.title.host as u64, &scene().dwords);
    let target = draws.buffers[MESH_READS].address();
    write_dwords(target, &[0]);
    let v_sharp = draws.buffers[PIXEL_READS].address() + STORED_V_AT;
    write_table(v_sharp, &[raw_record(target, 16)]);
    let counted = || dwords_at(target, DWORD)[0];
    assert_eq!(draws.draw(PIXELS_STORE), (true, 0));
    assert_eq!(counted(), 0);
    assert_eq!(draws.draw(PIXELS_STORE), (false, 1));
    let drawn = pixels_drawn(&gpu, &draws.title);
    assert!(drawn > 0);
    assert_eq!(u64::from(counted()), drawn);
}

/// Loads two dwords in every lane through a V# at the address
/// [`DATA_INDEX_AT`] past its table, as [`CHAIN`] finds its first link: of
/// `stride` and `size`, its last word `word3`. `numbered` gives a lane its
/// number in v2, and `load` reads that many Mi bytes or records on. Synthetic
/// encodings.
#[rustfmt::skip]
fn lanes_load_apart([stride, size, word3]: [u32; 3], numbered: u32, load: u32) -> [u32; 16] {
    [
        0xbe85_0380, // s_mov_b32 s5, 0
        0xf404_0302, 0xfa00_0080, // s_load_dwordx2 s[12:13], s[4:5], 0x80
        0xbe8e_03ff, size, // s_mov_b32 s14, size
        0xbe8f_03ff, word3, // s_mov_b32 s15, word3
        WAIT_SCALAR,
        0x880d_ff0d, stride << 16, // s_or_b32 s13, s13, stride << 16
        numbered,
        0x3404_0494, // v_lshlrev_b32_e32 v2, 20, v2
        load, 0x8003_0102, // v[1:2], v2, s[12:15], 0
        WAIT_SCALAR,
        0xbf81_0000, // s_endpgm
    ]
}

/// What this proves: a wave reports the first address in its buffer's bound
/// that its load was not given, a held commit's last dword, which is learned:
/// not that of the dword after, past the bound or in it, nor of another lane,
/// all in no held commit, also where that lane, past the bound, comes first
/// and stops or reads 0. So does a load in the descriptor's format, whose
/// helpers look at the memory by themselves. Of a dispatch, which runs whole
/// waves through the same text as a mesh stage does.
#[test]
fn a_wave_reports_the_first_address_its_load_was_not_given() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    require_dxc!(dxc::loaded());
    let gpu = Arc::new(gpu);
    let raw = |bytes| [0, bytes, RAW_BOUNDED];
    let record = [DWORD as u32, 1, RAW_DWORDS];
    let from_first = 0x7e04_0300; // v_mov_b32_e32 v2, v0
    let from_last = 0x4c04_00bf; // v_sub_nc_u32_e32 v2, 63, v0
    let by_bytes = 0xe034_1000; // buffer_load_dwordx2 offen
    let by_records = 0xe034_2000; // buffer_load_dwordx2 idxen
    let typed = 0xe004_1000; // buffer_load_format_xy offen

    // BUF_FMT_32_32_UINT in place of the format a raw V# names.
    let of_two = |bytes| [0, bytes, RAW_BOUNDED & !(0x7f << 12) | 62 << 12];
    for (v_sharp, numbered, load) in [
        (raw(DWORD as u32), from_first, by_bytes),
        (raw(1 << 26), from_first, by_bytes),
        (raw(DWORD as u32), from_last, by_bytes),
        (record, from_last, by_records),
        (of_two(1 << 26), from_first, typed),
        (of_two(2 * DWORD as u32), from_last, typed),
    ] {
        // Made first, so freed after the heaps.
        let target = Allocation::of(STORE_PATTERN);
        let heaps = [Allocation::of(0), Allocation::of(0)];
        let walked = [Allocation::of(OTHER_SOURCE), Allocation::of(OTHER_SOURCE)];
        let learned = allocation_above_4_gib(HEAP_SOURCE);
        let memory = TitleHeaps::new(gpu.device().clone());
        let program = lanes_load_apart(v_sharp, numbered, load);
        let (title, span) = chain_title_of(&program, memory, &gpu, &heaps, &walked);
        for allocation in [&target, &learned] {
            allocation.commit(title.heaps());
        }
        let last = learned.address() + (ALLOCATION_BYTES - DWORD) as u64;
        let list = || chain_list(&title, span, 0, last, target.address());
        // The report of each is read after it has run.
        for taught in [0, 1, 0] {
            let executed = title.execute(&list());
            assert!(executed.stops_reached >= 1, "{executed:?}");
            assert_eq!(
                executed.regions_learned_from_stop, taught,
                "{program:x?}: {executed:?}"
            );
        }
    }
}
