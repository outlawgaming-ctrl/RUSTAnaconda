//! Tile mappings onto host memory opened in place, on WARP (docs/design.md
//! §2.1, §2.5; stage 67.3): the gate of stage 67.3. First the start-up
//! probe; then, with the flags it found, a two-page pool of page-file
//! memory opened in place as the queue's page pool will be, a reserved
//! buffer whose tiles map onto its pages out of order, CPU writes the GPU
//! reads through the tiles, a null unmap that reads 0, an unmap that keeps
//! its place among submitted lists, and GPU writes the CPU reads.
//!
//! Where the device has no tiled resources at tier 2, or refuses such a
//! mapping, each test says why and passes: the host then keeps the step
//! 60b path.
//!
//! The tests take turns at WARP, as `warp.rs` explains.

#![cfg(windows)]

use anaconda_d3d12::gpu::blit::{buffer_desc, committed, uploaded};
use anaconda_d3d12::gpu::event::Event;
use anaconda_d3d12::gpu::tiles::{
    pattern_byte, probe, read_back, reserved_buffer, update_tiles, HostPages, TileRun, TILE_BYTES,
};
use anaconda_d3d12::gpu::title_memory::TitleMemory;
use anaconda_d3d12::{Adapter, AdapterKind, GpuContext};
use anaconda_harness::require_gpu;
use std::sync::{Mutex, MutexGuard, PoisonError};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12Resource,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATE_COPY_DEST,
};

/// One tile, as a length.
const TILE: usize = TILE_BYTES as usize;
/// Pages in the test pool, and tiles in its reserved buffer.
const POOL_TILES: u32 = 2;
/// The synthetic bytes of pool pages 0 and 1, and the CPU's later write.
const SEEDS: [u8; 3] = [0x11, 0x62, 0xa4];

/// Held by each test while it uses WARP. A static, since libtest gives its
/// tests nothing else to share.
static WARP_TURN: Mutex<()> = Mutex::new(());

/// A turn at WARP and a context on it. Bind the turn first, so that it ends
/// last, after everything made on the device is released.
fn warp() -> Result<(MutexGuard<'static, ()>, GpuContext), String> {
    // A test that panicked in its turn poisons the lock; WARP is unharmed.
    let turn = WARP_TURN.lock().unwrap_or_else(PoisonError::into_inner);
    Ok((
        turn,
        GpuContext::new(&Adapter::enumerate(AdapterKind::Warp, false)?)?,
    ))
}

/// One page of pattern `seed`.
fn page(seed: u8) -> Vec<u8> {
    (0..TILE).map(|i| pattern_byte(seed, i)).collect()
}

/// The flags the probe found, or `None` after saying why there are none.
fn probed(gpu: &GpuContext) -> Option<D3D12_RESOURCE_FLAGS> {
    match probe(gpu) {
        Ok(flags) => Some(flags),
        Err(why) => {
            eprintln!("tile mappings onto opened host memory: not used: {why}");
            None
        }
    }
}

/// A pool of [`POOL_TILES`] pages, page `n` holding pattern `SEEDS[n]`,
/// opened in place, and a reserved buffer of as many tiles, none mapped.
/// Fields drop in order: the buffer and heap before the memory under them.
struct Pool {
    reserved: ID3D12Resource,
    memory: TitleMemory,
    host: HostPages,
}

impl Pool {
    fn new(gpu: &GpuContext, flags: D3D12_RESOURCE_FLAGS) -> Pool {
        let mut host = HostPages::new(POOL_TILES).unwrap();
        for (n, chunk) in host.bytes().chunks_mut(TILE).enumerate() {
            chunk.copy_from_slice(&page(SEEDS[n]));
        }
        // SAFETY: the view is a whole allocation, committed whole, and
        // outlives the heap (field order).
        let memory = unsafe { TitleMemory::open(gpu.device(), host.at()) }.unwrap();
        let reserved =
            reserved_buffer(gpu.device(), u64::from(POOL_TILES) * TILE_BYTES, flags).unwrap();
        Pool {
            reserved,
            memory,
            host,
        }
    }

    /// Maps `runs` of the buffer's tiles onto the pool or to null.
    ///
    /// Only between waited-for lists: nothing that uses the buffer may be
    /// left in the queue's channel.
    fn update(&self, gpu: &GpuContext, runs: &[TileRun]) {
        let heap = runs
            .iter()
            .any(|run| run.heap_tile.is_some())
            .then(|| self.memory.heap());
        // SAFETY: the callers wait for every list before the next update;
        // the heap holds both pages.
        unsafe { update_tiles(gpu.queue().raw(), &self.reserved, heap, runs) }.unwrap();
    }

    /// Tile `tile` of the buffer as the GPU reads it.
    fn gpu_tile(&self, gpu: &GpuContext, tile: u64) -> Vec<u8> {
        read_back(gpu, &self.reserved, tile * TILE_BYTES, TILE).unwrap()
    }
}

/// Tile `tile` onto pool page `heap_tile`.
fn onto(tile: u32, heap_tile: u32) -> TileRun {
    TileRun {
        tile,
        count: 1,
        heap_tile: Some(heap_tile),
    }
}

/// Tile `tile` to null.
fn null(tile: u32) -> TileRun {
    TileRun {
        tile,
        count: 1,
        heap_tile: None,
    }
}

/// An open list on a new allocator, which must live until the list has
/// run.
fn open_list(gpu: &GpuContext) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let device = gpu.device();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }
            .unwrap();
    (allocator, list)
}

/// A one-tile readback buffer.
fn readback(gpu: &GpuContext) -> ID3D12Resource {
    committed(
        gpu.device(),
        D3D12_HEAP_TYPE_READBACK,
        &buffer_desc(TILE_BYTES),
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
    )
    .unwrap()
}

/// The bytes of a one-tile readback buffer the GPU is done with.
fn mapped(readback: &ID3D12Resource) -> Vec<u8> {
    let mut at = std::ptr::null_mut();
    let all = D3D12_RANGE {
        Begin: 0,
        End: TILE,
    };
    // SAFETY: one tile, mapped until Unmap; the GPU is done with it.
    unsafe {
        readback.Map(0, Some(&all), Some(&mut at)).unwrap();
        let read = std::slice::from_raw_parts(at.cast::<u8>(), TILE).to_vec();
        readback.Unmap(0, None);
        read
    }
}

/// A list that copies tile 0 of `from` into `to`, closed.
fn copy_list(
    gpu: &GpuContext,
    to: &ID3D12Resource,
    from: &ID3D12Resource,
) -> (ID3D12CommandAllocator, ID3D12CommandList) {
    let (allocator, list) = open_list(gpu);
    // SAFETY: both buffers live until the list has run.
    unsafe {
        list.CopyBufferRegion(to, 0, from, 0, TILE_BYTES);
        list.Close().unwrap();
    }
    (allocator, list.cast().unwrap())
}

#[test]
fn the_probe_maps_a_tile_onto_host_memory_opened_in_place_and_unmaps_it() {
    let (_turn, gpu) = require_gpu!(warp());
    if let Some(flags) = probed(&gpu) {
        eprintln!(
            "tile mappings onto opened host memory: supported, reserved buffer flags {:#x}",
            flags.0
        );
    }
}

/// What this proves: tiles reach pool pages in any order, and a CPU write
/// to the pool is what the GPU reads next through the tile, with no copy
/// and no call between.
#[test]
fn tiles_read_the_pool_pages_they_map_onto_and_the_cpus_writes_to_them() {
    let (_turn, gpu) = require_gpu!(warp());
    let Some(flags) = probed(&gpu) else { return };
    let mut pool = Pool::new(&gpu, flags);
    pool.update(&gpu, &[onto(0, 1), onto(1, 0)]);
    assert!(
        pool.gpu_tile(&gpu, 0) == page(SEEDS[1]),
        "tile 0 is not page 1"
    );
    assert!(
        pool.gpu_tile(&gpu, 1) == page(SEEDS[0]),
        "tile 1 is not page 0"
    );

    pool.host.bytes()[TILE..].copy_from_slice(&page(SEEDS[2]));
    assert!(
        pool.gpu_tile(&gpu, 0) == page(SEEDS[2]),
        "the GPU did not read the CPU's write to page 1"
    );
}

/// What this proves: a null unmap of one tile reads 0 there and leaves the
/// other tile and the pool page under it alone.
#[test]
fn a_null_unmap_reads_zero_and_leaves_the_rest() {
    let (_turn, gpu) = require_gpu!(warp());
    let Some(flags) = probed(&gpu) else { return };
    let mut pool = Pool::new(&gpu, flags);
    pool.update(&gpu, &[onto(0, 0), onto(1, 1)]);
    pool.update(&gpu, &[null(0)]);
    assert!(
        pool.gpu_tile(&gpu, 0).iter().all(|&b| b == 0),
        "an unmapped tile does not read 0"
    );
    assert!(pool.gpu_tile(&gpu, 1) == page(SEEDS[1]), "tile 1 moved");
    assert!(
        pool.host.bytes()[..TILE] == page(SEEDS[0]),
        "page 0 changed"
    );
}

/// What this proves: an unmap made between two submitted lists takes
/// effect between them, in queue order, with no wait for the first.
#[test]
fn an_unmap_between_two_lists_keeps_its_place_in_the_queue() {
    let (_turn, gpu) = require_gpu!(warp());
    let Some(flags) = probed(&gpu) else { return };
    let pool = Pool::new(&gpu, flags);
    pool.update(&gpu, &[onto(0, 0)]);
    let (before, after) = (readback(&gpu), readback(&gpu));
    let (_first_allocator, first) = copy_list(&gpu, &before, &pool.reserved);
    let (_second_allocator, second) = copy_list(&gpu, &after, &pool.reserved);
    // Returns once the first list is on the queue, so the unmap follows it
    // there; the GPU need not have run it.
    gpu.queue().submit_before_present(vec![first]).unwrap();
    // SAFETY: the only list that used the buffer is on the queue, not in
    // the channel.
    unsafe { update_tiles(gpu.queue().raw(), &pool.reserved, None, &[null(0)]) }.unwrap();
    let ran = gpu.queue().submit(vec![second]).unwrap().value;
    gpu.queue()
        .timeline()
        .wait(ran, &mut Event::new().unwrap())
        .unwrap();
    assert!(
        mapped(&before) == page(SEEDS[0]),
        "the first list did not read the page"
    );
    assert!(
        mapped(&after).iter().all(|&b| b == 0),
        "the second list did not read the null tile"
    );
}

/// What this proves: a GPU write through a tile lands in the pool page
/// under it, where the CPU reads it once the GPU is done.
#[test]
fn a_gpu_write_through_a_tile_is_read_by_the_cpu_in_the_pool() {
    let (_turn, gpu) = require_gpu!(warp());
    let Some(flags) = probed(&gpu) else { return };
    let mut pool = Pool::new(&gpu, flags);
    pool.update(&gpu, &[onto(1, 0)]);
    let written: Vec<u32> = page(SEEDS[2])
        .chunks(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let source = uploaded(gpu.device(), &written).unwrap();
    let (allocator, list) = open_list(&gpu);
    // SAFETY: both buffers live until the list has run.
    unsafe {
        list.CopyBufferRegion(&pool.reserved, TILE_BYTES, &source, 0, TILE_BYTES);
        list.Close().unwrap();
    }
    let ran = gpu
        .queue()
        .submit(vec![list.cast().unwrap()])
        .unwrap()
        .value;
    gpu.queue()
        .timeline()
        .wait(ran, &mut Event::new().unwrap())
        .unwrap();
    drop(allocator);
    assert!(
        pool.host.bytes()[..TILE] == page(SEEDS[2]),
        "the CPU did not read the GPU's write in page 0"
    );
}

/// What this proves: a run onto no heap and an empty run are refused
/// before anything reaches the queue.
#[test]
fn update_tiles_refuses_a_run_onto_no_heap_and_an_empty_run() {
    let (_turn, gpu) = require_gpu!(warp());
    let Some(flags) = probed(&gpu) else { return };
    let pool = Pool::new(&gpu, flags);
    let queue = gpu.queue().raw();
    let empty = TileRun {
        count: 0,
        ..onto(0, 0)
    };
    // SAFETY: both are refused before any call; no list uses the buffer.
    unsafe {
        assert!(update_tiles(queue, &pool.reserved, None, &[onto(0, 0)]).is_err());
        assert!(update_tiles(queue, &pool.reserved, Some(pool.memory.heap()), &[empty]).is_err());
    }
}
