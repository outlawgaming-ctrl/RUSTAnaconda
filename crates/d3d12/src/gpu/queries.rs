//! The host queries that count the title's occlusion queries
//! (docs/shader-draw-form.md §12.4 step 126): one query heap, and the
//! read-back buffer each of its queries is resolved into where it ends.

use super::blit::{buffer_desc, committed};
use anaconda_memory::list::query::{HEAP_TYPE_OCCLUSION, RESULT_BYTES, TYPE_OCCLUSION};
use std::sync::{Arc, Mutex, Once, PoisonError};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12QueryHeap, ID3D12Resource,
    D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_OCCLUSION, D3D12_RANGE, D3D12_RESOURCE_STATE_COPY_DEST,
};

// The title's numbers are read as D3D12's.
const _: () = {
    assert!(HEAP_TYPE_OCCLUSION == D3D12_QUERY_HEAP_TYPE_OCCLUSION.0 as u32);
    assert!(TYPE_OCCLUSION == D3D12_QUERY_TYPE_OCCLUSION.0 as u32);
};

/// The host's queries. The title's four heaps hold 9,840 queries between
/// them (run 334), each of which keeps a query for each host list its
/// draws went to until the title begins it again.
const QUERIES: u32 = 16 * 1024;

/// The query heap, its results and which queries are free.
pub(super) struct Counts {
    heap: ID3D12QueryHeap,
    /// The result of query `n`, at `n` times [`RESULT_BYTES`]. Always a
    /// copy destination, as a read-back buffer must be.
    results: ID3D12Resource,
    free: Mutex<Vec<u32>>,
}

/// One host query, free again once nothing names it: a later use in the
/// same list comes after this one's end, so it takes nothing from it.
pub(super) struct Part {
    counts: Arc<Counts>,
    index: u32,
}

impl Drop for Part {
    fn drop(&mut self) {
        // A push leaves the list whole, whatever a panic left.
        let free = self.counts.free.lock();
        free.unwrap_or_else(PoisonError::into_inner)
            .push(self.index);
    }
}

impl Counts {
    pub(super) fn new(device: &ID3D12Device) -> Result<Arc<Counts>, String> {
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
            Count: QUERIES,
            NodeMask: 0,
        };
        let mut heap = None;
        // SAFETY: the description and the out pointer outlive the call.
        unsafe { device.CreateQueryHeap(&desc, &mut heap) }
            .map_err(|e| format!("cannot create the query heap: {e}"))?;
        let heap = heap.ok_or("the query heap came back empty")?;
        let results = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(u64::from(QUERIES) * RESULT_BYTES),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        Ok(Arc::new(Counts {
            heap,
            results,
            free: Mutex::new((0..QUERIES).collect()),
        }))
    }

    /// Begins a free query in the open `list`; `None`, logged once, when
    /// none is free.
    pub(super) fn begin(self: &Arc<Self>, list: &ID3D12GraphicsCommandList) -> Option<Arc<Part>> {
        let free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(index) = { free }.pop() else {
            static SAID: Once = Once::new();
            SAID.call_once(|| {
                eprintln!("[graphics] replay: no host query left of {QUERIES}: counts not known");
            });
            return None;
        };
        // SAFETY: the list is open, and the replayer keeps the heap until
        // the GPU is done with it.
        unsafe { list.BeginQuery(&self.heap, D3D12_QUERY_TYPE_OCCLUSION, index) };
        Some(Arc::new(Part {
            counts: self.clone(),
            index,
        }))
    }

    /// The samples each of `queries` counted, the sum of its parts, once
    /// the GPU has run the lists they ended in.
    pub(super) fn read(&self, queries: &[Option<Vec<Arc<Part>>>]) -> Vec<Option<u64>> {
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the buffer is live; no range says all of it may be read.
        if let Err(e) = unsafe { self.results.Map(0, None, Some(&mut mapped)) } {
            eprintln!("[graphics] replay: query results not read: {e}");
            return vec![None; queries.len()];
        }
        let count = |part: &Arc<Part>| {
            // SAFETY: the buffer holds a u64 for each query of the heap,
            // mapped until the unmap below, and the GPU writes this one no
            // more while its part is held.
            unsafe {
                mapped
                    .cast::<u64>()
                    .add(part.index as usize)
                    .read_volatile()
            }
        };
        let sum = |parts: &Vec<Arc<Part>>| parts.iter().map(count).sum();
        let samples = queries.iter().map(|q| q.as_ref().map(sum)).collect();
        // SAFETY: mapped above; the empty range says nothing was written.
        unsafe { self.results.Unmap(0, Some(&D3D12_RANGE::default())) };
        samples
    }
}

impl Part {
    /// Ends it in the open `list` it began in, and has its result written
    /// there.
    pub(super) fn end(&self, list: &ID3D12GraphicsCommandList) {
        let Counts { heap, results, .. } = &*self.counts;
        let at = u64::from(self.index) * RESULT_BYTES;
        // SAFETY: the list is open and the query was begun in it; the
        // replayer keeps the heap and the buffer until the GPU is done.
        unsafe {
            list.EndQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, self.index);
            list.ResolveQueryData(heap, D3D12_QUERY_TYPE_OCCLUSION, self.index, 1, results, at);
        }
    }
}
