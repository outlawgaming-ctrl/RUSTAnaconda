//! Tile mappings of the queue's page pool, as pure logic (docs/design.md
//! §2.1, §2.5; docs/shader-draw-form.md §12.4 step 67.3).
//!
//! The queue's page mappings (queue slot 31) map pool pages at title GPU
//! addresses. With the title GPU range a reserved buffer and the pool a
//! heap whose tile `n` is pool page `n`, a call's page operations become
//! tile runs of one `UpdateTileMappings` call: a map is a run onto the
//! heap, an unmap a run of null tiles. A pool page and a tile are both
//! 64 KiB, so no page is split.
//!
//! Runs are kept in the order the title gave them: the call applies its
//! ranges first to last, a later one overwriting an earlier one where they
//! overlap, as the console's mapping does. Only neighbours that follow on
//! are joined, so the order of overlapping runs never changes.

use std::fmt;

/// One tile of a reserved resource, and one page of the queue's pool:
/// 64 KiB (`D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES`).
pub const TILE_BYTES: u64 = 1 << 16;

/// A run of a reserved resource's tiles: `count` tiles from `tile`, mapped
/// onto the heap's tiles from `heap_tile`, or to null tiles when `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRun {
    /// The resource's first tile.
    pub tile: u32,
    /// Tiles in the run.
    pub count: u32,
    /// The heap's first tile, or `None` for null tiles.
    pub heap_tile: Option<u32>,
}

/// One page operation of the queue's page mappings, after its batch was
/// checked: map `pages` pool pages from `pool_page` at title GPU address
/// `at`, or unmap `pages` pages there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageOp {
    /// Pool pages `pool_page..` at `at`.
    Map { at: u64, pool_page: u64, pages: u64 },
    /// Null tiles from `at`.
    Unmap { at: u64, pages: u64 },
}

/// Why page operations or tile runs cannot go to one `UpdateTileMappings`
/// call. Each names what it refused, so a log line can say it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRefusal {
    /// No runs at all: the call would change nothing and is not made.
    NoRuns,
    /// A run of no tiles.
    EmptyRun(TileRun),
    /// A run whose tiles end past the resource, or past `u32`.
    PastResource(TileRun),
    /// A run onto the heap when no heap is given.
    NoHeap(TileRun),
    /// A run whose heap tiles end past the heap, or past `u32`.
    PastHeap(TileRun),
    /// An operation of no pages.
    NoPages(PageOp),
    /// An operation whose address is not on a tile.
    Unaligned(PageOp),
    /// An operation not wholly inside the reserved range.
    OutsideReserve(PageOp),
    /// An operation whose tiles or pool pages do not fit a `u32`.
    TooFar(PageOp),
}

impl fmt::Display for TileRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TileRefusal::NoRuns => write!(f, "no tile runs"),
            TileRefusal::EmptyRun(run) => write!(f, "an empty tile run: {run:?}"),
            TileRefusal::PastResource(run) => {
                write!(f, "a tile run past the reserved resource: {run:?}")
            }
            TileRefusal::NoHeap(run) => write!(f, "a tile run onto no heap: {run:?}"),
            TileRefusal::PastHeap(run) => write!(f, "a tile run past the heap: {run:?}"),
            TileRefusal::NoPages(op) => write!(f, "a page operation of no pages: {op:?}"),
            TileRefusal::Unaligned(op) => write!(f, "a page operation off a tile: {op:?}"),
            TileRefusal::OutsideReserve(op) => {
                write!(f, "a page operation outside the reserved range: {op:?}")
            }
            TileRefusal::TooFar(op) => {
                write!(f, "a page operation past the tiles a call names: {op:?}")
            }
        }
    }
}

/// `first + count` when it fits within `limit` (and so a `u32`).
fn ends_within(first: u32, count: u32, limit: u64) -> bool {
    first
        .checked_add(count)
        .is_some_and(|end| u64::from(end) <= limit)
}

/// Whether `runs` may go to one `UpdateTileMappings` call on a resource of
/// `resource_tiles` tiles and a heap of `heap_tiles` tiles (`None`: no
/// heap): at least one run, each of at least one tile, inside the resource,
/// and a run onto the heap only with a heap and inside it. The call itself
/// checks nothing and returns nothing, so this is the only check.
pub fn check(
    runs: &[TileRun],
    resource_tiles: u64,
    heap_tiles: Option<u64>,
) -> Result<(), TileRefusal> {
    if runs.is_empty() {
        return Err(TileRefusal::NoRuns);
    }
    for &run in runs {
        if run.count == 0 {
            return Err(TileRefusal::EmptyRun(run));
        }
        if !ends_within(run.tile, run.count, resource_tiles) {
            return Err(TileRefusal::PastResource(run));
        }
        if let Some(heap_tile) = run.heap_tile {
            let Some(heap_tiles) = heap_tiles else {
                return Err(TileRefusal::NoHeap(run));
            };
            if !ends_within(heap_tile, run.count, heap_tiles) {
                return Err(TileRefusal::PastHeap(run));
            }
        }
    }
    Ok(())
}

/// The tile run of one page operation on a reserved buffer over the
/// `reserve_pages` pages from `reserve`, whose heap tile `n` is pool page
/// `n`; or why it has none.
fn tile_run(reserve: u64, reserve_pages: u64, op: PageOp) -> Result<TileRun, TileRefusal> {
    let (at, pages, pool_page) = match op {
        PageOp::Map {
            at,
            pool_page,
            pages,
        } => (at, pages, Some(pool_page)),
        PageOp::Unmap { at, pages } => (at, pages, None),
    };
    if pages == 0 {
        return Err(TileRefusal::NoPages(op));
    }
    if at % TILE_BYTES != 0 {
        return Err(TileRefusal::Unaligned(op));
    }
    let tile = at
        .checked_sub(reserve)
        .map(|offset| offset / TILE_BYTES)
        .filter(|&tile| tile.checked_add(pages).is_some_and(|e| e <= reserve_pages))
        .ok_or(TileRefusal::OutsideReserve(op))?;
    let too_far = TileRefusal::TooFar(op);
    let narrow = |n: u64| u32::try_from(n).map_err(|_| too_far);
    Ok(TileRun {
        tile: narrow(tile)?,
        count: narrow(pages)?,
        heap_tile: pool_page.map(narrow).transpose()?,
    })
}

/// Whether `next` follows on from `run`: the next tiles, and for runs onto
/// the heap the next heap tiles too, so the two are one run.
fn follows_on(run: &TileRun, next: &TileRun) -> bool {
    let tiles = u64::from(run.tile) + u64::from(run.count) == u64::from(next.tile);
    let heap = match (run.heap_tile, next.heap_tile) {
        (Some(heap), Some(next_heap)) => {
            u64::from(heap) + u64::from(run.count) == u64::from(next_heap)
        }
        (None, None) => true,
        _ => false,
    };
    tiles && heap
}

/// The tile runs of `ops`, in order, on a reserved buffer over the
/// `reserve_pages` pages from title GPU address `reserve`, whose heap tile
/// `n` is pool page `n`: each map a run onto the heap, each unmap a run of
/// null tiles, a run joined to the one before when it follows on (a map in
/// tiles and pool pages, an unmap in tiles). A map that follows on in tiles
/// but not in pool pages is simply a new run: tiles map one page at a time,
/// so nothing is split. Refused whole by the first operation that has no
/// run, before anything is mapped.
pub fn tile_runs(
    reserve: u64,
    reserve_pages: u64,
    ops: impl IntoIterator<Item = PageOp>,
) -> Result<Vec<TileRun>, TileRefusal> {
    let mut runs: Vec<TileRun> = Vec::new();
    for op in ops {
        let next = tile_run(reserve, reserve_pages, op)?;
        match runs.last_mut() {
            // A sum of two runs inside the reserve, whose pages fit a u32.
            Some(run) if follows_on(run, &next) => match run.count.checked_add(next.count) {
                Some(count) => run.count = count,
                None => runs.push(next),
            },
            _ => runs.push(next),
        }
    }
    Ok(runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic reserve: its base and pages.
    const RESERVE: u64 = 0x40_0000_0000;
    const RESERVE_PAGES: u64 = 16;

    fn at(page: u64) -> u64 {
        RESERVE + page * TILE_BYTES
    }

    fn map(page: u64, pool_page: u64, pages: u64) -> PageOp {
        PageOp::Map {
            at: at(page),
            pool_page,
            pages,
        }
    }

    fn unmap(page: u64, pages: u64) -> PageOp {
        PageOp::Unmap {
            at: at(page),
            pages,
        }
    }

    fn onto(tile: u32, count: u32, heap_tile: u32) -> TileRun {
        TileRun {
            tile,
            count,
            heap_tile: Some(heap_tile),
        }
    }

    fn null(tile: u32, count: u32) -> TileRun {
        TileRun {
            tile,
            count,
            heap_tile: None,
        }
    }

    fn runs(ops: &[PageOp]) -> Result<Vec<TileRun>, TileRefusal> {
        tile_runs(RESERVE, RESERVE_PAGES, ops.iter().copied())
    }

    #[test]
    fn a_map_is_a_run_onto_the_pool_and_an_unmap_a_null_run() {
        assert_eq!(runs(&[map(3, 7, 2)]), Ok(vec![onto(3, 2, 7)]));
        assert_eq!(runs(&[unmap(5, 4)]), Ok(vec![null(5, 4)]));
        assert_eq!(runs(&[]), Ok(vec![]));
    }

    #[test]
    fn neighbours_that_follow_on_coalesce() {
        // One page a record, as the title writes them: one run.
        let pages: Vec<_> = (0..4).map(|n| map(2 + n, 9 + n, 1)).collect();
        assert_eq!(runs(&pages), Ok(vec![onto(2, 4, 9)]));
        assert_eq!(
            runs(&[unmap(0, 1), unmap(1, 2)]),
            Ok(vec![null(0, 3)]),
            "unmaps that follow on"
        );
    }

    #[test]
    fn a_pool_gap_a_tile_gap_or_a_change_of_kind_starts_a_new_run() {
        assert_eq!(
            runs(&[map(0, 4, 1), map(1, 2, 1)]),
            Ok(vec![onto(0, 1, 4), onto(1, 1, 2)]),
            "a pool gap: a new run, not a split"
        );
        assert_eq!(
            runs(&[map(0, 4, 1), map(2, 5, 1)]),
            Ok(vec![onto(0, 1, 4), onto(2, 1, 5)]),
            "a tile gap"
        );
        assert_eq!(
            runs(&[map(0, 4, 1), unmap(1, 1), map(2, 6, 1)]),
            Ok(vec![onto(0, 1, 4), null(1, 1), onto(2, 1, 6)]),
            "map, unmap, map"
        );
    }

    #[test]
    fn map_unmap_map_of_one_address_keeps_its_order() {
        // The call applies its runs first to last, so the last map wins.
        assert_eq!(
            runs(&[map(4, 1, 1), unmap(4, 1), map(4, 8, 1)]),
            Ok(vec![onto(4, 1, 1), null(4, 1), onto(4, 1, 8)])
        );
    }

    #[test]
    fn an_operation_without_a_run_refuses_them_all() {
        let none = map(0, 0, 0);
        assert_eq!(runs(&[none]), Err(TileRefusal::NoPages(none)));
        let off = PageOp::Unmap {
            at: at(1) + 4,
            pages: 1,
        };
        assert_eq!(runs(&[off]), Err(TileRefusal::Unaligned(off)));
        let below = PageOp::Unmap {
            at: RESERVE - TILE_BYTES,
            pages: 1,
        };
        assert_eq!(runs(&[below]), Err(TileRefusal::OutsideReserve(below)));
        let last = map(RESERVE_PAGES - 1, 0, 1);
        assert_eq!(runs(&[last]), Ok(vec![onto(15, 1, 0)]), "the last page");
        let past = map(RESERVE_PAGES - 1, 0, 2);
        assert_eq!(
            runs(&[map(0, 0, 1), past]),
            Err(TileRefusal::OutsideReserve(past)),
            "one past the end, after a good one"
        );
        let wraps = unmap(1, u64::MAX);
        assert_eq!(runs(&[wraps]), Err(TileRefusal::OutsideReserve(wraps)));
        let far = map(0, 1 << 32, 1);
        assert_eq!(runs(&[far]), Err(TileRefusal::TooFar(far)));
    }

    #[test]
    fn a_huge_reserve_still_gives_tiles_that_fit_a_u32() {
        let pages = u64::from(u32::MAX) + 2;
        let op = PageOp::Unmap {
            at: RESERVE + u64::from(u32::MAX) * TILE_BYTES,
            pages: 1,
        };
        assert_eq!(tile_runs(RESERVE, pages, [op]), Ok(vec![null(u32::MAX, 1)]));
        let past = PageOp::Unmap {
            at: RESERVE + (u64::from(u32::MAX) + 1) * TILE_BYTES,
            pages: 1,
        };
        assert_eq!(
            tile_runs(RESERVE, pages, [past]),
            Err(TileRefusal::TooFar(past))
        );
    }

    #[test]
    fn check_takes_runs_inside_the_resource_and_the_heap() {
        assert_eq!(check(&[onto(0, 2, 6), null(2, 2)], 4, Some(8)), Ok(()));
        assert_eq!(check(&[null(0, 4)], 4, None), Ok(()), "null needs no heap");
    }

    #[test]
    fn check_refuses_each_bad_run_by_name() {
        assert_eq!(check(&[], 4, Some(8)), Err(TileRefusal::NoRuns));
        let empty = null(0, 0);
        assert_eq!(check(&[empty], 4, None), Err(TileRefusal::EmptyRun(empty)));
        let past = null(3, 2);
        assert_eq!(
            check(&[past], 4, None),
            Err(TileRefusal::PastResource(past))
        );
        let wraps = null(u32::MAX, 1);
        assert_eq!(
            check(&[wraps], u64::MAX, None),
            Err(TileRefusal::PastResource(wraps))
        );
        let no_heap = onto(0, 1, 0);
        assert_eq!(
            check(&[no_heap], 4, None),
            Err(TileRefusal::NoHeap(no_heap))
        );
        let past_heap = onto(0, 2, 7);
        assert_eq!(
            check(&[past_heap], 4, Some(8)),
            Err(TileRefusal::PastHeap(past_heap))
        );
        assert_eq!(
            check(&[onto(0, 2, 6)], 4, Some(8)),
            Ok(()),
            "the heap's end"
        );
    }
}
