//! List slots 28, 29 and 30, the title's occlusion queries, as pure logic
//! (docs/shader-draw-form.md §12.4 step 126).
//!
//! The title counts the samples its draws pass between `BeginQuery` (slot
//! 28) and `EndQuery` (slot 29), and has the counts written to a buffer it
//! reads on the CPU frames later with `ResolveQueryData` (slot 30). Its
//! draws between the two may go to several host lists, and a D3D12 query
//! must end in the list it began in, so the host counts a query in parts,
//! one for each host list its draws went to ([`Queries`]), and their sum
//! is the title's result, unless a draw of it reached a shader stop and so
//! drew less than the title's (step 136, [`count`]).

use super::copy::Buffer;
use std::collections::BTreeMap;

/// `D3D12_QUERY_HEAP_TYPE_OCCLUSION`.
pub const HEAP_TYPE_OCCLUSION: u32 = 0;

/// `D3D12_QUERY_TYPE_OCCLUSION`: the number of samples that passed.
pub const TYPE_OCCLUSION: u32 = 0;

/// The bytes of one resolved count, a u64.
pub const RESULT_BYTES: u64 = 8;

/// What is written for a result the host does not know: the value the
/// title keeps itself for a query with no result, for which its visibility
/// callbacks are skipped (run 76's reading of its code). Not 0, a count of
/// no sample, which is taken to hide what the title asked about.
pub const UNKNOWN_SAMPLES: u64 = u32::MAX as u64;

/// One query of a title's heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Query {
    /// The query heap object.
    pub heap: u64,
    pub index: u32,
}

/// A resolve: the results of `count` queries from `first` on, written one
/// after the other from `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolve {
    pub first: Query,
    pub count: u32,
    /// The destination's resource object.
    pub buffer: u64,
    /// The address the first result goes to.
    pub at: u64,
}

impl Resolve {
    /// The bytes it writes.
    pub fn bytes(&self) -> u64 {
        u64::from(self.count) * RESULT_BYTES
    }

    /// What it writes when its queries counted `counts`, in order: one not
    /// known, or not there, is [`UNKNOWN_SAMPLES`].
    pub fn results(&self, counts: &[Count]) -> Vec<u8> {
        (0..self.count as usize)
            .flat_map(|n| {
                let counted = counts.get(n).and_then(|count| count.ok());
                counted.unwrap_or(UNKNOWN_SAMPLES).to_le_bytes()
            })
            .collect()
    }
}

/// A heap of occlusion queries the title asked to count samples in.
#[derive(Clone, Copy, Debug)]
pub struct Heap {
    id: u64,
    queries: u32,
}

impl Heap {
    /// The query heap object `id`, made with `desc` (its type, its number
    /// of queries and a node mask), for a call on a query of type `kind`;
    /// `None` unless both are of the one kind the host counts.
    pub fn of(id: u64, [heap_type, queries, _]: [u32; 3], kind: u32) -> Option<Heap> {
        (heap_type == HEAP_TYPE_OCCLUSION && kind == TYPE_OCCLUSION).then_some(Heap { id, queries })
    }

    /// Its query `index`, when it has one.
    pub fn query(self, index: u32) -> Option<Query> {
        (index < self.queries).then_some(Query {
            heap: self.id,
            index,
        })
    }

    /// The resolve of `count` queries from `start` on to `offset` in the
    /// resource object `buffer`, which is `to`: when the heap has them all,
    /// `to` is a buffer that holds their results, and the offset is one
    /// D3D12 takes.
    pub fn resolve(
        self,
        [start, count]: [u32; 2],
        (buffer, to): (u64, Buffer),
        offset: u64,
    ) -> Option<Resolve> {
        let inside = start
            .checked_add(count)
            .is_some_and(|end| end <= self.queries);
        (inside && offset % RESULT_BYTES == 0).then_some(())?;
        let resolve = Resolve {
            first: Query {
                heap: self.id,
                index: start,
            },
            count,
            buffer,
            at: 0,
        };
        let at = to.at(offset, resolve.bytes())?;
        Some(Resolve { at, ..resolve })
    }
}

/// Why the samples a query counted are not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unknown {
    /// Not each of its draws was counted, or the counts were not read.
    NotCounted,
    /// A draw it counted reached a shader stop, so it may have drawn less
    /// than the title's (docs/shader-draw-form.md §12.4 step 136).
    Stopped,
}

/// The samples a query counted, or why they are not known.
pub type Count = Result<u64, Unknown>;

/// What a query of `parts` counted, `None` when they are not all its draws:
/// the sum of the `samples` of each, unless a draw that one of them counts
/// `stopped`.
pub fn count<P>(
    parts: Option<&[P]>,
    stopped: impl Fn(&P) -> bool,
    samples: impl Fn(&P) -> u64,
) -> Count {
    let parts = parts.ok_or(Unknown::NotCounted)?;
    if parts.iter().any(stopped) {
        return Err(Unknown::Stopped);
    }
    Ok(parts.iter().map(samples).sum())
}

/// Reads what the queries of one resolve counted, in order: called once
/// the GPU has run the work they counted.
pub type ReadSamples = Box<dyn FnOnce() -> Vec<Count> + Send>;

/// The title's queries as a host counts them, across its lists and
/// executes. `P` is a part: one host query, begun and ended in one host
/// list.
#[derive(Debug)]
pub struct Queries<P> {
    /// The queries the title has begun and not ended.
    open: Vec<Open<P>>,
    /// The parts of each query the title has ended, until it begins it
    /// again; `None` when they are not all its draws.
    ended: BTreeMap<Query, Option<Vec<P>>>,
}

#[derive(Debug)]
struct Open<P> {
    query: Query,
    parts: Vec<P>,
    /// The last part counts in the open host list.
    running: bool,
    /// The host had no part to give for draws it made.
    lost: bool,
}

impl<P> Default for Queries<P> {
    fn default() -> Queries<P> {
        Queries {
            open: Vec::new(),
            ended: BTreeMap::new(),
        }
    }
}

impl<P: Clone> Queries<P> {
    /// The title begins `query`, which is not open: what it counted before
    /// is gone.
    pub fn begin(&mut self, query: Query) {
        self.ended.remove(&query);
        self.open.push(Open {
            query,
            parts: Vec::new(),
            running: false,
            lost: false,
        });
    }

    /// A draw is about to be made in the open host list: each open query
    /// with no part running there is given one by `start`, which begins it,
    /// and `counts` is told each part that counts the draw.
    pub fn drawing(&mut self, mut start: impl FnMut() -> Option<P>, mut counts: impl FnMut(&P)) {
        for open in self.open.iter_mut().filter(|o| !o.lost) {
            if !open.running {
                let part = start();
                open.running = part.is_some();
                open.lost = part.is_none();
                open.parts.extend(part);
            }
            if open.running {
                open.parts.last().into_iter().for_each(&mut counts);
            }
        }
    }

    /// The host list is about to be closed: `stop` ends each running part.
    pub fn closing(&mut self, mut stop: impl FnMut(&P)) {
        for open in &mut self.open {
            if std::mem::take(&mut open.running) {
                open.parts.last().into_iter().for_each(&mut stop);
            }
        }
    }

    /// The title ends `query`; `whole` when every draw since its begin was
    /// made. `stop` ends its part, if one runs.
    pub fn end(&mut self, query: Query, whole: bool, stop: impl FnMut(&P)) {
        let open = self.open.iter().position(|o| o.query == query);
        let parts = open.map(|n| self.open.remove(n)).and_then(|open| {
            if open.running {
                open.parts.last().into_iter().for_each(stop);
            }
            (whole && !open.lost).then_some(open.parts)
        });
        self.ended.insert(query, parts);
    }

    /// The parts of each query `resolve` names, in order, as the title has
    /// ended them so far; `None` for one whose count is not known.
    pub fn parts(&self, resolve: &Resolve) -> Vec<Option<Vec<P>>> {
        let Query { heap, index } = resolve.first;
        (index..index + resolve.count)
            .map(|index| self.ended.get(&Query { heap, index }).cloned().flatten())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::view::in_resource;

    const HEAP: u64 = 0x5000;
    /// The description of the title's heaps (run 334).
    const DESC: [u32; 3] = [HEAP_TYPE_OCCLUSION, 2460, 1];
    const BUFFER: u64 = 0x6000;
    const AT: u64 = 0x10000;

    fn heap() -> Heap {
        Heap::of(HEAP, DESC, TYPE_OCCLUSION).unwrap()
    }

    fn query(index: u32) -> Query {
        Query { heap: HEAP, index }
    }

    /// A resource description of `dimension` (1 a buffer), `width` wide.
    fn desc(dimension: u32, width: u64) -> Vec<u8> {
        let mut bytes = vec![0; 56];
        bytes[in_resource::DIMENSION..][..4].copy_from_slice(&dimension.to_le_bytes());
        bytes[in_resource::WIDTH..][..8].copy_from_slice(&width.to_le_bytes());
        bytes
    }

    fn resolve(range: [u32; 2], desc: &[u8], offset: u64) -> Option<Resolve> {
        heap().resolve(range, (BUFFER, Buffer { address: AT, desc }), offset)
    }

    #[test]
    fn only_a_sample_count_in_an_occlusion_heap_is_taken() {
        let [_, queries, mask] = DESC;
        // The pipeline statistics heap the title makes too, and the
        // occlusion heap's other type, a yes or no.
        assert!(Heap::of(HEAP, [2, queries, mask], TYPE_OCCLUSION).is_none());
        assert!(Heap::of(HEAP, DESC, 1).is_none());
        assert_eq!(heap().query(2459), Some(query(2459)));
        assert_eq!(heap().query(2460), None);
    }

    #[test]
    fn a_resolve_stays_in_its_heap_and_its_buffer() {
        // The title's own: 2460 results fill the 19,680 bytes.
        let whole = desc(1, 2460 * RESULT_BYTES);
        let all = Resolve {
            first: query(0),
            count: 2460,
            buffer: BUFFER,
            at: AT,
        };
        assert_eq!(resolve([0, 2460], &whole, 0), Some(all));
        let one = Resolve {
            first: query(2459),
            count: 1,
            at: AT + 8,
            ..all
        };
        assert_eq!(resolve([2459, 1], &whole, 8), Some(one));
        assert_eq!(resolve([2459, 2], &whole, 0), None, "past the heap");
        // In a buffer wide enough for that many results.
        let wide = desc(1, 1 << 40);
        assert_eq!(resolve([2, u32::MAX], &wide, 0), None, "wraps");
        assert_eq!(resolve([0, 2460], &whole, 8), None, "past the buffer");
        assert_eq!(resolve([0, 1], &whole, 4), None, "not aligned");
        assert_eq!(resolve([0, 1], &desc(3, 64), 0), None, "a texture");
    }

    #[test]
    fn a_result_not_known_is_written_as_the_titles_own_not_known() {
        let resolve = resolve([0, 3], &desc(1, 64), 0).unwrap();
        // Counted, not known, and not read at all.
        let bytes = resolve.results(&[Ok(0x1_0000_0002), Err(Unknown::Stopped)]);
        let want = [0x1_0000_0002, 0xffff_ffff, 0xffff_ffff].map(u64::to_le_bytes);
        assert_eq!(bytes, want.as_flattened());
        assert_eq!(bytes.len() as u64, resolve.bytes());
    }

    #[test]
    fn a_count_is_not_known_when_a_draw_of_any_part_stopped() {
        // Each part is the samples it counted and whether a draw of it stopped.
        let count = |parts: Option<&[(u64, bool)]>| count(parts, |p| p.1, |p| p.0);
        assert_eq!(count(Some(&[(5, false), (6, false)])), Ok(11));
        let stopped = Err(Unknown::Stopped);
        assert_eq!(count(Some(&[(5, true), (6, false)])), stopped);
        assert_eq!(count(Some(&[(5, false), (0, true)])), stopped);
        assert_eq!(count(Some(&[])), Ok(0), "no draw at all");
        assert_eq!(count(None), Err(Unknown::NotCounted));
    }

    /// The host's parts, numbered in the order they begin, which of them
    /// were ended, and the parts each draw was counted in.
    #[derive(Default)]
    struct Parts {
        queries: Queries<u32>,
        begun: u32,
        ended: Vec<u32>,
        draws: Vec<Vec<u32>>,
    }

    impl Parts {
        fn draw(&mut self) {
            let begun = &mut self.begun;
            let mut counted = Vec::new();
            let start = || {
                *begun += 1;
                Some(*begun)
            };
            self.queries.drawing(start, |&part| counted.push(part));
            self.draws.push(counted);
        }

        fn close(&mut self) {
            let ended = &mut self.ended;
            self.queries.closing(|&part| ended.push(part));
        }

        fn end(&mut self, index: u32, whole: bool) {
            let ended = &mut self.ended;
            self.queries
                .end(query(index), whole, |&part| ended.push(part));
        }

        fn of(&self, first: u32, count: u32) -> Vec<Option<Vec<u32>>> {
            let resolve = resolve([first, count], &desc(1, 64), 0).unwrap();
            self.queries.parts(&resolve)
        }
    }

    #[test]
    fn a_query_over_a_closed_host_list_is_the_sum_of_its_parts() {
        let mut host = Parts::default();
        host.queries.begin(query(0));
        host.draw();
        host.draw();
        assert_eq!(host.begun, 1, "one part for a list's draws");
        host.close();
        assert_eq!(host.ended, [1], "a part ends in the list it began in");
        // A list with none of its draws gives it no part.
        host.close();
        host.draw();
        host.end(0, true);
        assert_eq!(host.ended, [1, 2]);
        host.draw();
        host.close();
        assert_eq!((host.begun, host.ended.len()), (2, 2), "after its end");
        assert_eq!(host.of(0, 1), [Some(vec![1, 2])]);
        // A list's first draw and its later ones, and none after the end.
        assert_eq!(host.draws, [vec![1], vec![1], vec![2], vec![]]);
    }

    #[test]
    fn queries_that_overlap_count_apart() {
        let mut host = Parts::default();
        host.queries.begin(query(0));
        host.draw();
        host.queries.begin(query(1));
        host.draw();
        host.end(1, true);
        host.draw();
        host.end(0, true);
        assert_eq!(host.ended, [2, 1]);
        assert_eq!(host.of(0, 2), [Some(vec![1]), Some(vec![2])]);
        assert_eq!(host.draws, [vec![1], vec![1, 2], vec![1]]);
    }

    #[test]
    fn a_count_that_is_not_all_the_querys_draws_is_not_known() {
        let mut host = Parts::default();
        // Not whole, never begun, never ended, and a draw with no part after
        // one in another list.
        host.queries.begin(query(0));
        host.draw();
        host.end(0, false);
        host.end(1, true);
        host.queries.begin(query(2));
        host.queries.begin(query(3));
        host.draw();
        host.close();
        host.queries
            .drawing(|| None, |_| panic!("no part counts it"));
        host.draw();
        host.end(3, true);
        assert_eq!(host.of(0, 4), [None, None, None, None]);
        assert_eq!(host.ended, [1, 2, 3]);
        // No draw at all is known: nothing passed.
        host.queries.begin(query(1));
        host.end(1, true);
        assert_eq!(host.of(1, 1), [Some(vec![])]);
        // The title's next begin forgets what the query counted.
        host.queries.begin(query(1));
        assert_eq!(host.of(1, 1), [None]);
    }
}
