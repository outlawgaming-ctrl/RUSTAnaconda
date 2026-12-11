//! The copier of pool chunk twins in plain VRAM (docs/shader-draw-form.md
//! §12.4 step 67.15; design §2.1, §2.2, §2.5): where the device has no
//! card memory the CPU writes, a chunk twin is an ordinary default-heap
//! buffer, and its pages reach it by GPU copies from a staging upload
//! buffer of fixed size, used as a ring ([`UploadRing`]).
//!
//! For each run of pages the CPU copies the bytes from the chunk's
//! read-only host view into a piece of the ring, then records a
//! `CopyBufferRegion` from that piece into the twin. The CPU reads only
//! the pages a feed or a job took, which were just written and so are
//! resident; no heap is ever opened over pool memory, so the driver pins
//! none of its pages and the trim of step 67.12 works unchanged (an opened
//! heap keeps all of its memory resident).
//!
//! Every call runs on the direct queue's submitter thread, in queue work
//! ([`Queue::in_order`]), so the copies are on the queue before any list
//! sent later that binds a twin, with no wait. The copier signals a fence
//! of its own after each list: queue work cannot learn the value the
//! queue's timeline signals after it, and the ring and the lists are
//! reused only once the GPU has passed the value of the list that last
//! read them. Any value it waits on, it has itself already put on the
//! queue, so every wait ends.
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::{buffer_desc, committed};
use super::context::GpuContext;
use super::event::Event;
use super::pool::PoolTwin;
use super::timeline::Timeline;
use super::twins::CopyList;
use crate::fence_event::FENCE_REMOVED;
use crate::fence_ring::FenceRing;
use crate::upload_ring::{Full, UploadRing};
use anaconda_memory::pool::PoolCounts;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12Resource, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE,
    D3D12_RESOURCE_STATE_GENERIC_READ,
};

/// The staging ring's bytes.
// shortcut: a guess; a run's staging waits on the sections line say
// whether the first frames' feeds need more.
pub(crate) const POOL_STAGING_BYTES: u64 = 32 << 20;

/// Copy lists in flight, each reused once the GPU has run it.
// shortcut: a guess, as for the ring.
const POOL_COPY_SLOTS: usize = 3;

/// The staging ring, the copy lists and the fence that says when the GPU
/// is done with each. Used on the submitter thread only, behind a lock no
/// other thread waits on.
pub(crate) struct PoolCopier {
    staging: ID3D12Resource,
    /// The staging buffer, mapped for its life; written, never read.
    mapped: *mut u8,
    ring: UploadRing,
    slots: FenceRing,
    lists: Vec<CopyList>,
    /// Per slot, the twins its list copies into: each holds its buffer
    /// and its host view alive until the GPU has run the list.
    held: Vec<Vec<Arc<PoolTwin>>>,
    /// Whether the slot [`FenceRing::next`] names is open and recording.
    open: bool,
    /// The copier's own fence and the last value it signalled.
    fence: Timeline,
    next: u64,
    event: Event,
    counts: Arc<PoolCounts>,
    /// The queue's timeline, failed when a copy cannot be made, so the
    /// replay ends rather than draws reading a stale twin.
    queue_timeline: Arc<Timeline>,
}

// SAFETY: `mapped` points into the staging buffer the copier owns; only
// the thread holding the copier's lock writes through it.
unsafe impl Send for PoolCopier {}

impl PoolCopier {
    /// A copier on `gpu` with a staging ring of `bytes`, counting its
    /// waits into `counts`.
    pub(crate) fn new(
        gpu: &GpuContext,
        bytes: u64,
        counts: Arc<PoolCounts>,
    ) -> Result<PoolCopier, String> {
        let device = gpu.device();
        let ring = UploadRing::new(bytes)?;
        let staging = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            &buffer_desc(bytes),
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
        )
        .map_err(|why| format!("the staging ring of {bytes:#x} bytes: {why}"))?;
        // The CPU reads nothing back from it.
        let none_read = D3D12_RANGE { Begin: 0, End: 0 };
        let mut mapped = std::ptr::null_mut();
        // SAFETY: an upload buffer maps for its life; out pointer to a local.
        unsafe { staging.Map(0, Some(&none_read), Some(&mut mapped)) }
            .map_err(|e| format!("cannot map the staging ring: {e}"))?;
        let lists = (0..POOL_COPY_SLOTS)
            .map(|_| CopyList::new(device, "the pool's copy"))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PoolCopier {
            staging,
            mapped: mapped.cast(),
            ring,
            slots: FenceRing::new(POOL_COPY_SLOTS)?,
            lists,
            held: vec![Vec::new(); POOL_COPY_SLOTS],
            open: false,
            fence: Timeline::new(device, gpu.shared_health(), "pool copy")?,
            next: 0,
            event: Event::new()?,
            counts,
            queue_timeline: gpu.queue().shared_timeline(),
        })
    }

    /// Records copies of the byte ranges `runs` of `twin`'s chunk, read
    /// from its host view now, into the twin, in pieces of at most the
    /// ring; the bytes. The copies run once [`Self::flush`] puts the list
    /// on the queue.
    pub(crate) fn put(
        &mut self,
        queue: &ID3D12CommandQueue,
        twin: &Arc<PoolTwin>,
        runs: impl Iterator<Item = Range<u64>>,
    ) -> Result<u64, String> {
        let mut bytes = 0;
        for run in runs {
            let mut start = run.start;
            while start < run.end {
                let len = (run.end - start).min(self.ring.capacity());
                let piece = self.piece(queue, len)?;
                let slot = self.open_slot()?;
                // SAFETY: the piece lies inside the staging buffer and no
                // list the GPU has not run reads it; the source lies inside
                // the chunk's host view, which `twin` keeps mapped.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (twin.host_at() + start) as *const u8,
                        self.mapped.add(piece as usize),
                        len as usize,
                    );
                    // The twin stays in `held` until the GPU ran the list.
                    self.lists[slot].copy(twin.buffer(), start, &self.staging, piece, len);
                }
                if !self.held[slot].last().is_some_and(|t| Arc::ptr_eq(t, twin)) {
                    self.held[slot].push(twin.clone());
                }
                bytes += len;
                start += len;
            }
        }
        Ok(bytes)
    }

    /// Puts the open list, if any, on `queue` and signals the copier's
    /// fence after it.
    pub(crate) fn flush(&mut self, queue: &ID3D12CommandQueue) -> Result<(), String> {
        if !self.open {
            return Ok(());
        }
        self.open = false;
        let (slot, _) = self.slots.next();
        let value = self.next + 1;
        // SAFETY: on the submitter thread, in queue work; the list holds
        // only copies between buffers `held` keeps alive.
        unsafe {
            self.lists[slot].execute(queue)?;
            self.fence.sending(value);
            queue
                .Signal(self.fence.fence(), value)
                .map_err(|e| format!("cannot signal the pool's copy fence: {e}"))?;
        }
        self.next = value;
        if let Err(e) = self.fence.signalled(value, 1) {
            eprintln!("d3d12: hang watch: {e}");
        }
        self.ring.close(value);
        self.slots.submitted(value);
        Ok(())
    }

    /// Ends the replay for `why`: a twin bound without its copy would be
    /// stale.
    pub(crate) fn fail(&self, why: String) {
        self.queue_timeline
            .fail(format!("the pool's copy job: {why}"));
    }

    /// The offset of a piece of `len` bytes of the ring, waiting for the
    /// GPU to pass older pieces when it is full (counted), and putting the
    /// open list on the queue when its own pieces fill it.
    fn piece(&mut self, queue: &ID3D12CommandQueue, len: u64) -> Result<u64, String> {
        loop {
            self.ring.retire(self.fence.completed());
            match self.ring.alloc(len) {
                Ok(at) => return Ok(at),
                // Signalled already: the copier only closes what it put on
                // the queue.
                Err(Full::WaitFor(value)) => {
                    let started = Instant::now();
                    self.fence.wait(value, &mut self.event)?;
                    self.counts.staging_waited(started.elapsed());
                }
                Err(Full::TooLarge) if self.open => self.flush(queue)?,
                Err(Full::TooLarge) => {
                    return Err(format!(
                        "a piece of {len:#x} bytes does not fit the staging ring of {:#x}",
                        self.ring.capacity()
                    ))
                }
            }
        }
    }

    /// The slot to record into, opened first when none is: once the GPU
    /// ran its last list, its twins are let go of.
    fn open_slot(&mut self) -> Result<usize, String> {
        let (slot, value) = self.slots.next();
        if !self.open {
            self.fence.wait(value, &mut self.event)?;
            self.held[slot].clear();
            // SAFETY: the GPU passed the value of the slot's last list.
            unsafe { self.lists[slot].open()? };
            self.open = true;
        }
        Ok(slot)
    }
}

impl Drop for PoolCopier {
    fn drop(&mut self) {
        // The GPU may still read the staging buffer and the twins held.
        if self.fence.completed() != FENCE_REMOVED {
            if let Err(why) = self.fence.wait(self.next, &mut self.event) {
                eprintln!("[graphics] pool in VRAM: the copier's last copies: {why}");
            }
        }
    }
}
