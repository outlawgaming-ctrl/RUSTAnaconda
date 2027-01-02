//! Draws whose pixels store to title memory, made by the resolver
//! (docs/shader-draw-form.md §12.4 step 138): what they store is in the
//! title's bytes for the work after them, a mesh draw's too, and a buffer the
//! draw cannot be given stops only the pixels that store to it.

use super::vertex_store::{
    assert_stores_only_when_given, counted, launched, Stored, STORED_GROUPS, STORES_VERTEX, TABLE,
};
use super::*;

/// A pixel program that adds 1 to dword [`COUNTED`] of the buffer whose
/// descriptor is in slot 1 of table 1, stores [`STORED_GROUPS`] in dword
/// [`GROUPS_STORED`] and draws [`IMAGE_COLOUR`]: dwords that no vertex of
/// [`STORES_VERTEX`] stores. The table's low half is in s14. Synthetic
/// encodings.
#[rustfmt::skip]
const STORES_PIXEL: &[u32] = &[
    0xbe8f_0380, // s_mov_b32 s15, 0
    0xf408_0107, 0xfa00_0000 + DESCRIPTOR_BYTES as u32, // s_load_dwordx4 s[4:7], s[14:15]
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x7e02_0281, // v_mov_b32_e32 v1, 1
    0x7e04_0280 + STORED_GROUPS, // v_mov_b32_e32 v2, STORED_GROUPS
    0xe0c8_000c, 0x8001_0100, // buffer_atomic_add v1, off, s[4:7], 0 offset:12
    0xe070_001c, 0x8001_0200, // buffer_store_dword v2, off, s[4:7], 0 offset:28
    0x7e10_02ff, 0x4400_4200, // v_mov_b32_e32 v8, 0x44004200
    0x7e12_02ff, 0x4000_4400, // v_mov_b32_e32 v9, 0x40004400
    0xf800_1c0f, 0x0000_0908, // exp mrt0 v8, v8, v9, v9 done compr vm
    0xbf81_0000, // s_endpgm
];
const COUNTED: usize = 3;
const GROUPS_STORED: usize = 7;

/// The descriptions past [`MESH`], which is [`STORES_PIXEL`] after
/// [`MESH_GROUP`]: the same with no mesh, and after vertices that store too.
const PIXELS_STORE: usize = MESH + 1;
const BOTH_STORE: usize = MESH + 2;

fn descriptions() -> Listed<'static> {
    let storing = |launch| LaneLaunch {
        wide: true,
        stores: true,
        ..launch
    };
    let ps = lower_lane_with(STORES_PIXEL, STEP_LIMIT, storing(PIXEL_LAUNCH));
    let stores = lower_lane_with(STORES_VERTEX, STEP_LIMIT, storing(WIDE_LANE));
    let reads = lower_lane_with(VERTEX_FROM_SGPRS, STEP_LIMIT, WIDE_LANE);
    let of_mesh = Source {
        first: 0,
        kind: SourceKind::View { parameter: 0 },
    };
    let slots: &[(u8, u16)] = &[(1, 1)];
    let plain = |vs, of_vertices| DrawPipeline {
        launch: launched(&[]),
        table_slots: [of_vertices, slots],
        ..pipeline_with(vs, &ps)
    };
    Listed {
        pipelines: vec![
            mesh_pipeline_of(MESH_GROUP, &ps, vec![of_mesh, TABLE], [&[], slots]),
            plain(&reads, &[]),
            plain(&stores, &[(1, 0)]),
        ],
        asked: AtomicUsize::new(0),
    }
}

/// What this proves: each pixel's count and store land in the title's bytes
/// once and no other byte changes, of a draw and of a mesh draw, each counted
/// assumed with no stop; a dispatch after it in the same execute adds to the
/// count, and an indirect one runs the groups it stored, read once the draw
/// has run.
#[test]
fn a_draws_pixels_store_to_the_buffer_their_table_names_for_later_work_to_read() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::of(&gpu, descriptions());
    let title = stored.title();
    let target = stored.target.address();
    let dword = |n: usize| target + n as u64 * 4;
    // Where no vertex lies, for the mesh draw's waves to read.
    let meshes_at = title.host as u64 + IMAGE_SCENE_AT as u64;
    let meshes = mesh::memory(None).dwords;
    // SAFETY: inside the title's allocation, which no list has named yet.
    unsafe {
        let to = meshes_at as *mut u32;
        std::ptr::copy_nonoverlapping(meshes.as_ptr(), to, meshes.len());
    }
    let groups = Command::DispatchMesh {
        x: FIRST_GROUP + GROUPS,
        y: 1,
        z: 1,
    };
    let tables = [(1, stored.tables.address())];
    let count = count_list(Some(dword(COUNTED)), [1; 3]);
    let mut indirect = Recording::new();
    stored.dispatch_indirect(&mut indirect, dword(GROUPS_STORED));
    for (name, storing) in [
        ("draw", stored.draw(PIXELS_STORE, title.address)),
        ("mesh", mesh_list_of(meshes_at, &tables, groups)),
    ] {
        stored.fill(target);
        // SAFETY: in live allocations the replayer has finished with.
        let counted_groups = unsafe {
            (dword(GROUPS_STORED) as *mut [u32; 3]).write([0, 1, 1]);
            let counted = title.host.cast::<u32>().add(COUNT_AT / 4);
            counted.write(0);
            counted
        };
        let mut after = stored.after(&[]);
        let executed = title.execute_all(&[&storing, &count, &indirect]);
        assert_eq!(counted(&executed), (1, 1, 0, 0), "{name}: {executed:?}");
        assert_eq!(executed.dispatches_made, 2, "{name}: {executed:?}");
        assert_eq!(executed.indirect_flushes, 1, "{name}");
        let drawn = pixels_drawn(&gpu, title) as u32;
        assert!(drawn > 0, "{name}");
        after[COUNTED] += drawn + GROUP_LANES;
        after[GROUPS_STORED..][..3].copy_from_slice(&[STORED_GROUPS, 1, 1]);
        assert!(stored.dwords() == after, "{name}");
        // SAFETY: as above.
        let ran = unsafe { counted_groups.read() };
        assert_eq!(ran, STORED_GROUPS * GROUP_LANES, "{name}");
    }
    assert_scene_drawn_in(&gpu, title, Some(IMAGE_COLOUR.map(f32::to_bits)));
}

/// What this proves: of a draw whose vertices and pixels store to one buffer
/// both land, and where the pixels' is in another commit, as a draw is given
/// one to write, the vertices' land and the pixels stop.
#[test]
fn a_draw_whose_vertices_and_pixels_store_writes_the_vertices_commit() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::of(&gpu, descriptions());
    let title = stored.title();
    let target = stored.target.address();
    let storing = stored.draw(BOTH_STORE, title.address);
    let vertices = stored.after(&scene().dwords[..12]);

    stored.fill(target);
    assert_eq!(counted(&title.execute(&storing)), (1, 1, 0, 0));
    let mut after = vertices.clone();
    after[COUNTED] += pixels_drawn(&gpu, title) as u32;
    after[GROUPS_STORED] = STORED_GROUPS;
    assert!(stored.dwords() == after);

    stored.fill(target);
    let elsewhere = stored.tables.address() + 2 * TABLE_READ_BYTES;
    write_table(
        stored.tables.address(),
        &[target, elsewhere].map(|at| raw_record(at, 48)),
    );
    let before = dwords_at(elsewhere, 48);
    let executed = title.execute(&storing);
    assert_eq!((executed.draws_made, executed.draws_store_assumed), (1, 1));
    assert!(executed.stops_reached > 0, "{executed:?}");
    assert_eq!(pixels_drawn(&gpu, title), 0);
    assert!(stored.dwords() == vertices);
    assert_eq!(dwords_at(elsewhere, 48), before);
}

/// What this proves: as of a draw's vertices (step 130), of its pixels.
#[test]
fn a_draw_not_given_its_pixels_buffer_is_made_and_stores_nothing() {
    let _turn = turn();
    let gpu =
        require_gpu!(Adapter::enumerate(AdapterKind::Warp, false)
            .and_then(|adapter| GpuContext::new(&adapter)));
    let gpu = Arc::new(gpu);
    let stored = Stored::of(&gpu, descriptions());
    assert_stores_only_when_given(&gpu, &stored, PIXELS_STORE);
}
