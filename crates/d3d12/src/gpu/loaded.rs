//! Host textures of the title's streamed textures (docs/shader-draw-form.md
//! §12.4 step 89). The title reads their bytes from its files into their own
//! memory, in the console's order, and only then makes a view at their
//! address; nothing on the host writes them. So the level a program reads is
//! loaded when it is first named: its bytes read by the CPU, put in rows
//! ([`Order`]) in a staging ring, and copied into a texture of that one
//! level.
//!
//! The copy is queue work of its own ([`Queue::in_order`]), sent while the
//! execute that names the texture is still being recorded, so it runs
//! before that execute's list, and no list holds a barrier for it.
//!
//! Nothing watches the title's bytes after a load. The title makes its view
//! again after each streaming change, so a load is kept until then, and a
//! loaded texture is never written again: a list may still read it. What is
//! assumed, that the order is the one the vendor's library gives and that
//! bytes do not change between two views, is counted for each draw and
//! dispatch that reads one (`Hatch::TextureLoadAssumed`).
//!
//! The staging ring and the textures sit in no budget (`ANACONDA_VRAM_MIB`
//! or the adapter's).
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::{committed, copy_rows, texture_desc, UploadBuffer};
use super::context::GpuContext;
use super::draw::host_format;
use super::event::Event;
use super::title_memory::{readable, SharedHeld};
use super::twins::CopyList;
use crate::upload_ring::TextureLayout;
use anaconda_memory::list::replay::passed_log_mark;
use anaconda_texture::format::{texel, BLOCK_TEXELS};
use anaconda_texture::{Description, Order};
use anaconda_watch::read_memory;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Resource, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_SUBRESOURCE_FOOTPRINT,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Bytes of the staging ring, and so of the largest level loaded: a 4096 by
/// 4096 one of 16-byte blocks takes half of it.
// Proposed, not measured: read the waits in the totals line of the first
// run that loads (rule 19).
pub(super) const STAGING_BYTES: u64 = 32 << 20;
/// Bytes of loaded levels kept before those read longest ago are let go.
// Proposed, not measured, as above.
pub(super) const HELD_BYTES_MOST: u64 = 2 << 30;

/// A mip level of the texture described so.
pub(super) type Level = (Description, u32);

/// A level's host texture.
struct Loaded {
    texture: ID3D12Resource,
    /// The device memory it takes.
    bytes: u64,
    /// The queue's fence value after the copy into it.
    copied: u64,
    /// The execute that last read it.
    read: u64,
}

/// What was loaded from one title address since the title's newest view
/// there.
#[derive(Default)]
struct At {
    /// The views it had made there.
    views: u64,
    levels: Vec<(Level, Loaded)>,
}

/// What the loads of a run did, for its totals line.
#[derive(Default)]
struct Totals {
    loads: u64,
    /// The device memory of all textures loaded.
    bytes: u64,
    /// The CPU's time over them, its waits for the staging ring included.
    time: Duration,
    waits: u64,
    /// Textures let go for a newer view, and for [`HELD_BYTES_MOST`].
    replaced: u64,
    evicted: u64,
    /// `loads` when the line was last printed.
    logged: u64,
}

/// The loaded levels, the staging ring and the copy lists. Used by the one
/// thread that records an execute, under a lock.
pub(super) struct LoadedTextures {
    gpu: Arc<GpuContext>,
    /// Counts the CPU's reads of the title's memory in an upload home.
    title: Arc<SharedHeld>,
    /// The staging ring's bytes, and the ring, made at the first load.
    staging_bytes: u64,
    staging: Option<UploadBuffer>,
    /// Each copy list and the fence value after its last run.
    lists: Vec<(Arc<CopyList>, u64)>,
    /// What is loaded, by title address.
    at: HashMap<u64, At>,
    /// The bytes of what `at` holds, and the most kept.
    held: u64,
    held_most: u64,
    /// Textures no longer named, which a list not yet run may read.
    retired: Vec<Loaded>,
    /// The executes run.
    executes: u64,
    event: Event,
    totals: Totals,
}

impl LoadedTextures {
    /// None yet, for a staging ring of `staging_bytes` and keeping at most
    /// `held_most` bytes past an execute that reads more.
    pub(super) fn new(
        gpu: Arc<GpuContext>,
        title: Arc<SharedHeld>,
        staging_bytes: u64,
        held_most: u64,
    ) -> Result<LoadedTextures, String> {
        Ok(LoadedTextures {
            gpu,
            title,
            staging_bytes,
            staging: None,
            lists: Vec::new(),
            at: HashMap::new(),
            held: 0,
            held_most,
            retired: Vec::new(),
            executes: 0,
            event: Event::new()?,
            totals: Totals::default(),
        })
    }

    /// The host texture of `level` of the texture at the title's `address`,
    /// which the title has made `views` views of so far: the one loaded
    /// since the last of them, or one loaded now.
    pub(super) fn level(
        &mut self,
        address: u64,
        level: Level,
        views: u64,
    ) -> Result<ID3D12Resource, String> {
        let at = self.at.entry(address).or_default();
        if at.views != views {
            // No T# names their bytes any more, whatever level it is of.
            let old: Vec<Loaded> = at.levels.drain(..).map(|(_, old)| old).collect();
            at.views = views;
            self.totals.replaced += old.len() as u64;
            self.let_go(old);
        } else if let Some((_, loaded)) = at.levels.iter_mut().find(|(of, _)| *of == level) {
            loaded.read = self.executes;
            return Ok(loaded.texture.clone());
        }
        let started = Instant::now();
        let loaded = self.load(address, level)?;
        let texture = loaded.texture.clone();
        self.totals.loads += 1;
        self.totals.bytes += loaded.bytes;
        self.totals.time += started.elapsed();
        self.held += loaded.bytes;
        self.at
            .entry(address)
            .or_default()
            .levels
            .push((level, loaded));
        Ok(texture)
    }

    /// `level` of the texture at `address` loaded into a new texture, its
    /// copy sent to the queue.
    fn load(&mut self, address: u64, (desc, level): Level) -> Result<Loaded, String> {
        let order = Order::of(&desc, level).map_err(|why| why.to_string())?;
        let [width, height] = [desc.width, u64::from(desc.height)]
            .map(|side| u32::try_from((side >> level).max(1)).unwrap_or(u32::MAX));
        let whole = |side: u32| u64::from(side) % BLOCK_TEXELS == 0;
        if texel(desc.format).is_some_and(|texel| texel.block) && !(whole(width) && whole(height)) {
            return Err(format!(
                "its level {level} of {width}x{height} texels is not whole blocks"
            ));
        }
        let (at, bytes) = (address + order.start(), order.bytes());
        // Asked before anything is made, as each draw tries again; the pages
        // may still go before they are read.
        let unreadable =
            || format!("not all {bytes:#x} bytes of its level {level} at {at:#x} are readable");
        if !readable(at, bytes) {
            return Err(unreadable());
        }
        let rows = TextureLayout::of_rows(order.row_bytes().into(), order.row_count().into());
        let offset = self.staged(rows.bytes)?;
        let format = DXGI_FORMAT(host_format(desc.format) as i32);
        let filled = self.texture([width, height], format).and_then(|texture| {
            self.title.read_title(at, bytes);
            let mut tiled = vec![0; bytes as usize];
            if !read_memory(at, &mut tiled) {
                return Err(unreadable());
            }
            let staging = self.staging.as_mut().expect("made by `staged`");
            // SAFETY: the ring handed out the piece, and a piece comes back
            // only once the GPU has run the copy that reads it.
            let piece = unsafe { staging.piece(offset, rows.bytes as usize) };
            (order.to_rows(&tiled, piece, rows.row_pitch as usize))
                .map_err(|why| why.to_string())?;
            let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: width,
                    Height: height,
                    Depth: 1,
                    RowPitch: rows.row_pitch as u32,
                },
            };
            let copied = self.copy(&texture, placed)?;
            Ok((texture, copied))
        });
        // With no copy to wait for the piece is free again: 0 has passed.
        let copied = filled.as_ref().map_or(0, |&(_, copied)| copied);
        let staging = self.staging.as_mut().expect("made by `staged`");
        staging.ring.close(copied);
        let (texture, copied) = filled?;
        let taken = rows.row_bytes * u64::from(order.row_count());
        Ok(Loaded {
            texture,
            bytes: taken.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT.into()),
            copied,
            read: self.executes,
        })
    }

    /// A new texture of one level of `width` by `height` texels in `format`,
    /// to be copied into.
    fn texture(
        &self,
        [width, height]: [u32; 2],
        format: DXGI_FORMAT,
    ) -> Result<ID3D12Resource, String> {
        committed(
            self.gpu.device(),
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(width, height, format, D3D12_RESOURCE_FLAG_NONE),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )
    }

    /// The offset of `bytes` free bytes of the staging ring, once the GPU
    /// has read older ones where it is full. Their copies are on the queue,
    /// so a wait for them ends.
    fn staged(&mut self, bytes: u64) -> Result<u64, String> {
        let staging = match &mut self.staging {
            Some(staging) => staging,
            none => none.insert(
                UploadBuffer::new(self.gpu.device(), self.staging_bytes)
                    .map_err(|why| format!("the loads' staging ring: {why}"))?,
            ),
        };
        let (timeline, waits) = (self.gpu.queue().timeline(), &mut self.totals.waits);
        let space = staging.space(timeline, &mut self.event, bytes, |_| *waits += 1)?;
        space.ok_or_else(|| {
            format!(
                "its {bytes:#x} bytes of rows are more than the {:#x} of the staging ring",
                self.staging_bytes
            )
        })
    }

    /// Sends the copy of `rows` of the staging ring into `texture` to the
    /// queue: the fence value after it.
    fn copy(
        &mut self,
        texture: &ID3D12Resource,
        rows: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Result<u64, String> {
        let queue = self.gpu.queue();
        let done = queue.timeline().completed();
        let free = self.lists.iter().position(|&(_, value)| value <= done);
        let free = match free {
            Some(free) => free,
            None => {
                let list = CopyList::new(self.gpu.device(), "the texture loads'")?;
                self.lists.push((Arc::new(list), 0));
                self.lists.len() - 1
            }
        };
        let (list, value) = &mut self.lists[free];
        let staging = self.staging.as_ref().expect("the rows lie in it");
        // SAFETY: the GPU has run what the list last recorded; the texture
        // and the ring live until it has run this (`let_go`, `drop`).
        unsafe {
            list.open()?;
            copy_rows(
                list.recording(),
                (&staging.resource, rows),
                texture,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
        }
        let (list, timeline) = (list.clone(), queue.shared_timeline());
        let sent = queue.in_order(Box::new(move |queue| {
            // SAFETY: in queue work, on the submitter thread.
            if let Err(why) = unsafe { list.execute(queue) } {
                timeline.fail(format!("a texture's load: {why}"));
            }
        }))?;
        *value = sent.value;
        Ok(sent.value)
    }

    /// The textures no longer named that a list may still read.
    #[cfg(test)]
    pub(super) fn retired(&self) -> usize {
        self.retired.len()
    }

    /// Keeps `old`, no longer held, until no list reads them.
    fn let_go(&mut self, old: Vec<Loaded>) {
        self.held -= old.iter().map(|old| old.bytes).sum::<u64>();
        self.retired.extend(old);
    }

    /// The lists of the last execute have run: frees the textures it was
    /// the last to read, and lets go of those read longest ago while more
    /// than the most are held. One the last execute read is kept: the next
    /// would load it again.
    pub(super) fn ran(&mut self) {
        // An execute that sent no list was not waited for, so its copies
        // may still be on the queue.
        let done = self.gpu.queue().timeline().completed();
        self.retired.retain(|old| old.copied > done);
        if self.held > self.held_most {
            let mut idle: Vec<(u64, u64, Level)> = Vec::new();
            for (&address, at) in &self.at {
                let old = at.levels.iter().filter(|(_, l)| l.read < self.executes);
                idle.extend(old.map(|&(level, ref loaded)| (loaded.read, address, level)));
            }
            idle.sort_unstable_by_key(|&(read, ..)| read);
            for (_, address, level) in idle {
                if self.held <= self.held_most {
                    break;
                }
                let at = self.at.get_mut(&address).expect("listed above");
                let old = at.levels.iter().position(|&(of, _)| of == level);
                let (_, old) = at.levels.swap_remove(old.expect("listed above"));
                self.totals.evicted += 1;
                self.let_go(vec![old]);
            }
        }
        self.executes += 1;
        let totals = &mut self.totals;
        if passed_log_mark(totals.logged, totals.loads) {
            totals.logged = totals.loads;
            eprintln!(
                "[graphics] textures loaded so far: {}, {} MiB in {} ms; {} waits for the staging ring; {} replaced after a newer view, {} let go for room; {} MiB held",
                totals.loads,
                totals.bytes >> 20,
                totals.time.as_millis(),
                totals.waits,
                totals.replaced,
                totals.evicted,
                self.held >> 20
            );
        }
    }
}

impl Drop for LoadedTextures {
    fn drop(&mut self) {
        // The GPU may still run a copy no list followed, which holds no
        // reference to what it reads and writes.
        let Some(last) = self.lists.iter().map(|&(_, value)| value).max() else {
            return;
        };
        if let Err(why) = self.gpu.queue().timeline().wait(last, &mut self.event) {
            eprintln!("[graphics] texture loads: on release: {why}");
            std::mem::forget(std::mem::take(&mut self.at));
            std::mem::forget(std::mem::take(&mut self.retired));
            std::mem::forget(std::mem::take(&mut self.lists));
            std::mem::forget(self.staging.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::blit::buffer_desc;
    use crate::gpu::replay::record_copies;
    use crate::gpu::tiles::{read_back, run_once, HostPages};
    use crate::gpu::timeline::tests::{warp, Gate};
    use anaconda_harness::require_gpu;
    use std::sync::mpsc;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON,
    };

    const RGBA8: u32 = 28;
    const TEXEL_BYTES: u32 = 4;
    /// `D3D12_RESOURCE_DIMENSION_TEXTURE2D`.
    const TEXTURE_2D: u32 = 3;
    /// A width whose rows are no multiple of a copy's row pitch.
    const WIDTH: u32 = 300;

    /// A texture of rows, the host's own order (layout 0), of one level.
    fn rows_of(format: u32, width: u32, height: u32) -> Description {
        Description {
            dimension: TEXTURE_2D,
            alignment: 0,
            width: width.into(),
            height,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            layout: 0,
        }
    }

    /// Loads on `gpu` with a staging ring of `staging` bytes, keeping
    /// `most` bytes of textures.
    fn loads(gpu: &Arc<GpuContext>, staging: u64, most: u64) -> LoadedTextures {
        LoadedTextures::new(gpu.clone(), Arc::default(), staging, most).unwrap()
    }

    /// The bytes of `bytes`, each row's and column's own, from `seed`.
    fn fill(bytes: &mut [u8], seed: u8) {
        for (n, byte) in bytes.iter_mut().enumerate() {
            *byte = (n as u8).wrapping_mul(7) ^ (n >> 8) as u8 ^ seed;
        }
    }

    /// The texels of `texture`, one of RGBA8 `width` by `height`, its rows
    /// with no space between.
    fn texels(gpu: &GpuContext, texture: &ID3D12Resource, width: u32, height: u32) -> Vec<u8> {
        let row = (width * TEXEL_BYTES) as usize;
        let pitch = TextureLayout::of_rows(row as u64, 1).row_pitch as usize;
        let bytes = pitch * height as usize;
        let heap = D3D12_HEAP_TYPE_DEFAULT;
        let desc = buffer_desc(bytes as u64);
        let state = D3D12_RESOURCE_STATE_COMMON;
        let buffer = committed(gpu.device(), heap, &desc, state, None).unwrap();
        let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(RGBA8 as i32),
                Width: width,
                Height: height,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let state = D3D12_RESOURCE_STATES(
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
        );
        // SAFETY: both resources outlive the call, which waits for the list.
        run_once(gpu, |list| unsafe {
            record_copies(list, texture, 0, state, &buffer, &[(placed, None)]);
        })
        .unwrap();
        let read = read_back(gpu, &buffer, 0, bytes).unwrap();
        read.chunks(pitch).flat_map(|r| r[..row].to_vec()).collect()
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 89): a level's
    /// texels are the title's bytes row by row; it is loaded once for each
    /// view the title makes, so bytes the title writes show only after its
    /// next view, in a new texture; that view lets go of every level loaded
    /// before it; and an old texture lives until the lists that may read it
    /// have run.
    #[test]
    fn a_level_is_loaded_once_for_each_view_the_title_makes() {
        const HEIGHT: u32 = 5;
        let gpu = Arc::new(require_gpu!(warp()));
        let mut loads = loads(&gpu, 1 << 20, u64::MAX);
        let mut memory = HostPages::new(1).unwrap();
        let at = memory.at() as u64;
        let desc = Description {
            mips: 2,
            ..rows_of(RGBA8, WIDTH, HEIGHT)
        };
        let bytes = (WIDTH * HEIGHT * TEXEL_BYTES) as usize;
        let level_0 = |texture: &ID3D12Resource| texels(&gpu, texture, WIDTH, HEIGHT);
        fill(memory.bytes(), 1);
        let before = memory.bytes()[..bytes].to_vec();
        let first = loads.level(at, (desc, 0), 1).unwrap();
        fill(memory.bytes(), 2);
        let again = loads.level(at, (desc, 0), 1).unwrap();
        assert_eq!(again, first, "no view since");
        assert!(level_0(&first) == before);

        // Level 1 alone, its rows after level 0's.
        let [width, height] = [WIDTH / 2, HEIGHT / 2];
        let second = loads.level(at, (desc, 1), 2).unwrap();
        let rows = &memory.bytes()[bytes..][..(width * height * TEXEL_BYTES) as usize];
        assert!(texels(&gpu, &second, width, height) == rows);
        assert_eq!((loads.at[&at].levels.len(), loads.retired.len()), (1, 1));
        let placed = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        assert_eq!(loads.held, placed, "what one small texture takes");
        let third = loads.level(at, (desc, 0), 2).unwrap();
        assert!(level_0(&third) == memory.bytes()[..bytes]);
        assert!(level_0(&first) == before, "never written again");
        assert_eq!((loads.at[&at].levels.len(), loads.retired.len()), (2, 1));
        loads.ran();
        assert_eq!(loads.retired.len(), 0);
    }

    /// What `work` gives, which must not end before the GPU passes `gate`.
    fn past<T: Send>(gate: &Gate, work: impl FnOnce() -> T + Send) -> T {
        let (done, waited) = mpsc::channel();
        std::thread::scope(|scope| {
            let work = scope.spawn(move || {
                let made = work();
                done.send(()).unwrap();
                made
            });
            let early = waited.recv_timeout(Duration::from_millis(200));
            assert!(early.is_err(), "it did not wait for the GPU");
            gate.open();
            work.join().unwrap()
        })
    }

    /// What this proves: a full staging ring is not written again, no copy
    /// list recorded again and no texture freed before the GPU has run the
    /// copies that use them, though no list was sent to wait for; the
    /// release of it all waits for them too.
    #[test]
    fn nothing_a_copy_uses_is_reused_or_freed_before_it_has_run() {
        const SIDE: u32 = 64;
        const BYTES: usize = (SIDE * SIDE * TEXEL_BYTES) as usize;
        let gpu = Arc::new(require_gpu!(warp()));
        // Room for two.
        let mut loads = loads(&gpu, 2 * BYTES as u64, u64::MAX);
        let mut memory = HostPages::new(1).unwrap();
        fill(memory.bytes(), 1);
        let at = memory.at() as u64;
        let level = |loads: &mut LoadedTextures, n: usize, views: u64| {
            let desc = rows_of(RGBA8, SIDE, SIDE);
            loads.level(at + (n * BYTES) as u64, (desc, 0), views)
        };
        let gate = Gate::close(&gpu);
        let a = level(&mut loads, 0, 1).unwrap();
        // The same bytes again: the texture before is let go.
        let b = level(&mut loads, 0, 2).unwrap();
        assert_eq!(loads.lists.len(), 2, "neither has run");
        loads.ran();
        assert_eq!(loads.retired.len(), 1, "its copy has not run");
        let c = past(&gate, || level(&mut loads, 1, 1).unwrap());
        assert_eq!((loads.totals.waits, loads.lists.len()), (1, 2));
        for (n, texture) in [(0, &a), (0, &b), (1, &c)] {
            let want = &memory.bytes()[n * BYTES..][..BYTES];
            assert!(texels(&gpu, texture, SIDE, SIDE) == want, "from {n}");
        }
        loads.ran();
        assert_eq!(loads.retired.len(), 0);

        let gate = Gate::close(&gpu);
        level(&mut loads, 2, 1).unwrap();
        past(&gate, move || drop(loads));
    }

    /// What this proves: what cannot be loaded is refused by name and takes
    /// nothing of the staging ring, so a later load of the ring's whole size
    /// still fits, wherever the one before it ended.
    #[test]
    fn a_level_that_cannot_be_loaded_is_refused_by_name() {
        const SIDE: u32 = 128;
        const BC1: u32 = 71;
        const R8: u32 = 61;
        /// Wider than D3D12 makes a texture; its row fills the ring.
        const TOO_WIDE: u32 = 1 << 16;
        let gpu = Arc::new(require_gpu!(warp()));
        let ring = u64::from(SIDE * SIDE * TEXEL_BYTES);
        let mut loads = loads(&gpu, ring, u64::MAX);
        let mut memory = HostPages::new(2).unwrap();
        fill(memory.bytes(), 1);
        let at = memory.at() as u64;
        // Windows maps nothing in the first 64 KiB.
        let said = loads.level(0x100, (rows_of(RGBA8, SIDE, SIDE), 0), 1);
        assert!(said.unwrap_err().contains("readable"));
        assert!(loads.staging.is_none(), "asked before anything is made");
        let refused = [
            (at, rows_of(RGBA8, SIDE, SIDE + 1), "staging ring"),
            (at, rows_of(BC1, SIDE, SIDE - 2), "whole blocks"),
            (at, rows_of(BC1, SIDE - 2, SIDE), "whole blocks"),
            (at, rows_of(0, SIDE, SIDE), "format 0"),
            (at, rows_of(R8, TOO_WIDE, 1), "cannot create"),
        ];
        for (at, desc, why) in refused {
            for _ in 0..4 {
                let said = loads.level(at, (desc, 0), 1).err();
                let said = said.unwrap_or_else(|| panic!("loaded: {desc:?}"));
                assert!(said.contains(why), "{said}");
            }
        }
        for side in [SIDE / 2, SIDE] {
            let texture = loads.level(at, (rows_of(RGBA8, side, side), 0), 1).unwrap();
            let want = &memory.bytes()[..(side * side * TEXEL_BYTES) as usize];
            assert!(texels(&gpu, &texture, side, side) == want, "{side}");
        }
        assert_eq!(loads.totals.loads, 2);
    }

    /// What this proves: past the most bytes kept, the levels read longest
    /// ago go first, and none the last execute read.
    #[test]
    fn the_levels_read_longest_ago_are_let_go_past_the_most_kept() {
        const SIDE: u32 = 16;
        let gpu = Arc::new(require_gpu!(warp()));
        let taken = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        let mut loads = loads(&gpu, 1 << 20, 2 * taken);
        let memory = HostPages::new(1).unwrap();
        let at = memory.at() as u64;
        // Apart by more than one's rows.
        let apart = 0x1000;
        let mut execute = |read: &[u64]| {
            for &n in read {
                let level = (rows_of(RGBA8, SIDE, SIDE), 0);
                loads.level(at + n * apart, level, 1).unwrap();
            }
            loads.ran();
            let held = loads.at.iter().filter(|(_, at)| !at.levels.is_empty());
            let mut held: Vec<_> = held.map(|(address, _)| (address - at) / apart).collect();
            held.sort_unstable();
            assert_eq!(loads.held, held.len() as u64 * taken);
            held
        };
        assert_eq!(execute(&[0, 1]), [0, 1]);
        assert_eq!(execute(&[0]), [0, 1]);
        assert_eq!(execute(&[2]), [0, 2], "1 was read longest ago");
        let all = execute(&[0, 1, 2, 3]);
        assert_eq!(all, [0, 1, 2, 3], "the last execute read them all");
        assert_eq!(execute(&[]).len(), 2);
    }
}
