//! The copier of pool chunk twins in plain VRAM (docs/shader-draw-form.md
//! §12.4 step 67.15; design §2.1, §2.2, §2.5): where the device has no
//! card memory the CPU writes, a chunk twin is an ordinary default-heap
//! buffer, and its pages reach it by GPU copies from a staging upload
//! buffer of fixed size, used as a ring ([`UploadBuffer`]).
//!
//! For each run of pages the CPU copies the bytes from the chunk's
//! read-only host view into a piece of the ring, then records a
//! `CopyBufferRegion` from that piece into the twin. The CPU reads only
//! the pages a feed or a job took, which were just written and so are
//! resident; no heap is ever opened over pool memory, so the driver pins
//! none of its pages and the trim of step 67.12 works unchanged (that an
//! opened heap keeps all of its memory resident is not measured; see the
//! step's paragraph in the doc).
//!
//! Every call runs on the direct queue's submitter thread, in queue work
//! ([`Queue::in_order`]), so the copies are on the queue before any list
//! sent later that binds a twin, with no wait. The copier signals a fence
//! of its own after each list: queue work cannot learn the value the
//! queue's timeline signals after it, and the ring and the lists are
//! reused only once the GPU has passed the value of the list that last
//! read them. Any value it waits on, it has itself already put on the
//! queue, so every wait ends (the argument is in the queue module's doc).
//!
//! The staging ring sits in no budget: neither `ANACONDA_VRAM_MIB` nor
//! the adapter's budget counts it (32 MiB by default, an upload heap).
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::UploadBuffer;
use super::context::GpuContext;
use super::event::Event;
use super::pool::PoolTwin;
use super::timeline::Timeline;
use super::twins::CopyList;
use crate::fence_event::FENCE_REMOVED;
use crate::upload_ring::Full;
use anaconda_memory::pool::PoolCounts;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device};

/// A copy list, the copier's fence value after its last run, and the twins
/// it copies into: each holds its buffer and its host view alive until
/// the GPU has run the list.
struct Slot {
    list: CopyList,
    value: u64,
    held: Vec<Arc<PoolTwin>>,
}

/// The staging ring, the copy lists and the fence that says when the GPU
/// is done with each. Used on the submitter thread only, behind a lock no
/// other thread waits on.
///
/// A list is reused once the GPU has run it, and a new one made when none
/// has: a feed never waits on a list. The lists in flight stay few, as
/// each holds at least one page of the ring until the GPU has run it, and
/// the ring's waits (counted) bound them.
pub(crate) struct PoolCopier {
    staging: UploadBuffer,
    slots: Vec<Slot>,
    /// The slot open and recording, if any.
    open: Option<usize>,
    device: ID3D12Device,
    /// The copier's own fence and the last value it signalled.
    fence: Timeline,
    next: u64,
    event: Event,
    counts: Arc<PoolCounts>,
    /// The queue's timeline, failed when a copy cannot be made, so the
    /// replay ends rather than draws reading a stale twin.
    queue_timeline: Arc<Timeline>,
}

impl PoolCopier {
    /// A copier on `gpu` with a staging ring of `bytes`, counting its
    /// waits into `counts`.
    pub(crate) fn new(
        gpu: &GpuContext,
        bytes: u64,
        counts: Arc<PoolCounts>,
    ) -> Result<PoolCopier, String> {
        let device = gpu.device();
        let staging = UploadBuffer::new(device, bytes)
            .map_err(|why| format!("the staging ring of {bytes:#x} bytes: {why}"))?;
        Ok(PoolCopier {
            staging,
            slots: Vec::new(),
            open: None,
            device: device.clone(),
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
                let len = (run.end - start).min(self.staging.ring.capacity());
                let piece = self.piece(queue, len)?;
                let slot = self.open_slot()?;
                let slot = &mut self.slots[slot];
                // SAFETY: the ring handed out the piece and no list the GPU
                // has not run reads it; the source lies inside the chunk's
                // host view, which `twin` keeps mapped. The twin stays in
                // `held` until the GPU ran the list.
                unsafe {
                    self.staging.write_at(
                        piece,
                        (twin.host_at() + start) as *const u8,
                        len as usize,
                    );
                    slot.list
                        .copy(twin.buffer(), start, &self.staging.resource, piece, len);
                }
                if !slot.held.last().is_some_and(|t| Arc::ptr_eq(t, twin)) {
                    slot.held.push(twin.clone());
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
        let Some(slot) = self.open.take() else {
            return Ok(());
        };
        let value = self.next + 1;
        self.slots[slot].value = value;
        // SAFETY: on the submitter thread, in queue work; the list holds
        // only copies between buffers `held` keeps alive.
        unsafe {
            self.slots[slot].list.execute(queue)?;
            self.fence.sending(value);
            queue
                .Signal(self.fence.fence(), value)
                .map_err(|e| format!("cannot signal the pool's copy fence: {e}"))?;
        }
        self.next = value;
        if let Err(e) = self.fence.signalled(value, 1) {
            eprintln!("d3d12: hang watch: {e}");
        }
        self.staging.ring.close(value);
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
            self.staging.ring.retire(self.fence.completed());
            match self.staging.ring.alloc(len) {
                Ok(at) => return Ok(at),
                // Signalled already: the copier only closes what it put on
                // the queue.
                Err(Full::WaitFor(value)) => {
                    let started = Instant::now();
                    self.fence.wait(value, &mut self.event)?;
                    self.counts.staging_waited(started.elapsed());
                }
                Err(Full::TooLarge) if self.open.is_some() => self.flush(queue)?,
                Err(Full::TooLarge) => {
                    return Err(format!(
                        "a piece of {len:#x} bytes does not fit the staging ring of {:#x}",
                        self.staging.ring.capacity()
                    ))
                }
            }
        }
    }

    /// The slot to record into, opened first when none is: a list the GPU
    /// has run, its twins let go of, or a new one. Never waits.
    fn open_slot(&mut self) -> Result<usize, String> {
        if let Some(slot) = self.open {
            return Ok(slot);
        }
        let completed = self.fence.completed();
        let slot = match self.slots.iter().position(|s| s.value <= completed) {
            Some(slot) => {
                self.slots[slot].held.clear();
                // SAFETY: the GPU passed the value of the slot's last list.
                unsafe { self.slots[slot].list.open()? };
                slot
            }
            None => {
                let list = CopyList::new(&self.device, "the pool's copy")?;
                // SAFETY: a new list, never run.
                unsafe { list.open()? };
                self.slots.push(Slot {
                    list,
                    value: 0,
                    held: Vec::new(),
                });
                self.slots.len() - 1
            }
        };
        self.open = Some(slot);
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
