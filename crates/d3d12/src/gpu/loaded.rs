//! Host textures of the textures whose bytes the title puts at an address
//! itself, read from its files or written by its own code
//! (docs/shader-draw-form.md §12.4 steps 89 and 139). Only then does it make a
//! view there. What the host draws, stores or copies into a texture there does
//! not reach them (step 139); a buffer store does, and no load waits for it.
//! So the run of mip levels and of slices a T# names is loaded when it is
//! first named: each level's bytes read by the CPU and put in rows ([`Order`])
//! in one piece of a staging ring, and copied into a texture of those alone.
//!
//! The copy is queue work of its own ([`Queue::in_order`]), sent before the
//! first list that names the texture is, so it runs before that list and
//! those after it, and no list holds a barrier for it. The lists of the same
//! execute already sent (an execute may be split) do not name the texture, as
//! a load always fills a new one.
//!
//! Nothing watches the title's bytes after a load. The title makes its view
//! again after each streaming change, so a load is kept until then, and a
//! loaded texture is never written again: a list may still read it. What is
//! assumed, that tiled bytes lie in the order the vendor's library gives and
//! rows where the host's own answers put them, and that bytes do not change
//! between two views, is counted for each draw and dispatch that reads one
//! (`Hatch::TextureLoadAssumed`).
//!
//! The staging ring and the textures sit in no budget (`ANACONDA_VRAM_MIB`
//! or the adapter's).
//!
//! [`Queue::in_order`]: super::queue::Queue::in_order

use super::blit::{committed, copy_level, texture_desc, transition, UploadBuffer};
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
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_SUBRESOURCE_FOOTPRINT,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Bytes of the staging ring, and so the most one run of levels and slices
/// takes: the full chain of one slice of 4096 by 4096 texels in 16-byte
/// blocks is the largest expected, of 21.3 MiB. A larger run is refused by
/// name, as that of a cube of 2048 by 2048 such texels is, of 32.02 MiB.
// Proposed, not measured: read the waits in the totals line of the first
// run that loads (rule 19).
pub(super) const STAGING_BYTES: u64 = 32 << 20;
/// Bytes of loaded textures kept before those read longest ago are let go.
// Proposed, not measured, as above.
pub(super) const HELD_BYTES_MOST: u64 = 2 << 30;

/// Runs of mip levels and of slices of the texture described so, each level
/// of each slice: of each run the first, and how many, at least one.
// shortcut: a run inside one loaded is loaded again into a texture of its
// own; give a view of the larger one once a run shows the title's T#s
// overlap so.
pub(super) type Levels = (Description, [u32; 2], [u32; 2]);

/// A level of one slice in a [`Plan`]: its number and its slice's, where its
/// elements lie in title memory, and where its rows do in the staged piece.
type PlannedLevel = ([u32; 2], Order, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// How a run of levels is loaded.
struct Plan {
    /// In D3D12's order: a slice's levels together, slice after slice.
    levels: Vec<PlannedLevel>,
    /// The bytes of the staged piece that holds all their rows.
    staged: u64,
    /// The host texture, and the device memory it takes.
    texture: D3D12_RESOURCE_DESC,
    taken: u64,
}

impl Plan {
    /// That of `count` levels from `first` on of each of `slices` slices from
    /// `slice` on, or why they cannot be loaded.
    fn of((desc, [first, count], [slice, slices]): Levels) -> Result<Plan, String> {
        let numbers = (slice..slice + slices)
            .flat_map(|slice| (first..first + count).map(move |level| [level, slice]));
        let orders = (numbers.clone())
            .map(|[level, slice]| Order::of(&desc, level, slice).map_err(|why| why.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        // The texels of an element's side.
        let element = match texel(desc.format) {
            Some(texel) if texel.block => BLOCK_TEXELS as u32,
            _ => 1,
        };
        let sides = |level: u32| {
            [desc.width, desc.height.into()]
                .map(|side: u64| u32::try_from((side >> level).max(1)).unwrap_or(u32::MAX))
        };
        // D3D12 asks it of a texture's first level alone.
        let [width, height] = sides(first);
        if width % element != 0 || height % element != 0 {
            return Err(format!(
                "its level {first} of {width}x{height} texels is not whole blocks"
            ));
        }
        let sizes: Vec<(u64, u64)> = (orders.iter())
            .map(|order| (order.row_bytes().into(), order.row_count().into()))
            .collect();
        let taken: u64 = sizes.iter().map(|(row, rows)| row * rows).sum();
        let (rows, staged) = TextureLayout::of_images(&sizes);
        let format = DXGI_FORMAT(host_format(desc.format) as i32);
        let placed = |level, (start, rows): (u64, TextureLayout)| {
            // A level smaller than a block is copied as a whole one.
            let [width, height] = sides(level).map(|side| side.next_multiple_of(element));
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: start,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: width,
                    Height: height,
                    Depth: 1,
                    RowPitch: rows.row_pitch as u32,
                },
            }
        };
        Ok(Plan {
            levels: (numbers.zip(orders))
                .zip(rows)
                .map(|((number, order), rows)| (number, order, placed(number[0], rows)))
                .collect(),
            staged,
            texture: D3D12_RESOURCE_DESC {
                DepthOrArraySize: slices as u16,
                MipLevels: count as u16,
                ..texture_desc(width, height, format, D3D12_RESOURCE_FLAG_NONE)
            },
            taken: taken.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT.into()),
        })
    }
}

/// The host texture of [`Levels`].
struct Loaded {
    texture: ID3D12Resource,
    /// The device memory it takes.
    bytes: u64,
    /// The queue's fence value after the copies into it.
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
    runs: Vec<(Levels, Loaded)>,
}

/// What the loads of a run did, for its totals line.
#[derive(Default)]
struct Totals {
    loads: u64,
    /// The mip levels of all textures loaded, of each slice.
    levels: u64,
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

/// The loaded textures, the staging ring and the copy lists. Used by the one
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

    /// The host texture of `levels` of the texture at the title's `address`,
    /// which the title has made `views` views of so far: the one loaded
    /// since the last of them, or one loaded now.
    pub(super) fn levels(
        &mut self,
        address: u64,
        levels: Levels,
        views: u64,
    ) -> Result<ID3D12Resource, String> {
        let at = self.at.entry(address).or_default();
        if at.views != views {
            // Their bytes may have changed since, whatever this view is of. An
            // older T# still in use loads its run again.
            let old: Vec<Loaded> = at.runs.drain(..).map(|(_, old)| old).collect();
            at.views = views;
            self.totals.replaced += old.len() as u64;
            self.let_go(old);
        } else if let Some((_, loaded)) = at.runs.iter_mut().find(|(of, _)| *of == levels) {
            loaded.read = self.executes;
            return Ok(loaded.texture.clone());
        }
        let started = Instant::now();
        let loaded = self.load(address, levels)?;
        let texture = loaded.texture.clone();
        self.totals.loads += 1;
        self.totals.levels += levels.1[1] as u64 * levels.2[1] as u64;
        self.totals.bytes += loaded.bytes;
        self.totals.time += started.elapsed();
        self.held += loaded.bytes;
        self.at
            .entry(address)
            .or_default()
            .runs
            .push((levels, loaded));
        Ok(texture)
    }

    /// `levels` of the texture at `address` loaded into a new texture, their
    /// copies sent to the queue as one.
    fn load(&mut self, address: u64, levels: Levels) -> Result<Loaded, String> {
        let plan = Plan::of(levels)?;
        // Before the pages are asked about, which takes long for a large one.
        if plan.staged > self.staging_bytes {
            return Err(self.past_the_ring(plan.staged));
        }
        let bytes_of = |order: &Order| (address + order.start(), order.bytes());
        let unreadable = |&([level, slice], ref order, _): &PlannedLevel| {
            let (at, bytes) = bytes_of(order);
            format!(
                "not all {bytes:#x} bytes of its level {level} of slice {slice} at {at:#x} are readable"
            )
        };
        // Asked before anything is made, as each draw tries again; the pages
        // may still go before they are read.
        for level in &plan.levels {
            let (at, bytes) = bytes_of(&level.1);
            if !readable(at, bytes) {
                return Err(unreadable(level));
            }
        }
        let (texture, copied) = self.staged(plan.staged, |loads, offset| {
            let texture = committed(
                loads.gpu.device(),
                D3D12_HEAP_TYPE_DEFAULT,
                &plan.texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
            )?;
            let staging = loads.staging.as_mut().expect("made by `staged`");
            // SAFETY: the ring handed out the piece, and a piece comes back
            // only once the GPU has run the copies that read it.
            let piece = unsafe { staging.piece(offset, plan.staged as usize) };
            for level in &plan.levels {
                let (_, order, rows) = level;
                let (at, bytes) = bytes_of(order);
                loads.title.read_title(at, bytes);
                let mut tiled = vec![0; bytes as usize];
                if !read_memory(at, &mut tiled) {
                    return Err(unreadable(level));
                }
                let (start, pitch) = (rows.Offset as usize, rows.Footprint.RowPitch as usize);
                (order.to_rows(&tiled, &mut piece[start..], pitch))
                    .map_err(|why| why.to_string())?;
            }
            let copied = loads.copy(&texture, offset, &plan.levels)?;
            Ok((texture, copied))
        })?;
        Ok(Loaded {
            texture,
            bytes: plan.taken,
            copied,
            read: self.executes,
        })
    }

    /// What `fill` makes, given the offset of `bytes` free bytes of the
    /// staging ring, and the fence value after the copies that read them.
    /// Where the ring is full it waits for the GPU to have read older ones:
    /// their copies are on the queue, so the wait ends.
    fn staged<T>(
        &mut self,
        bytes: u64,
        fill: impl FnOnce(&mut Self, u64) -> Result<(T, u64), String>,
    ) -> Result<(T, u64), String> {
        let staging = match &mut self.staging {
            Some(staging) => staging,
            none => none.insert(
                UploadBuffer::new(self.gpu.device(), self.staging_bytes)
                    .map_err(|why| format!("the loads' staging ring: {why}"))?,
            ),
        };
        let (timeline, waits) = (self.gpu.queue().timeline(), &mut self.totals.waits);
        let space = staging.space(timeline, &mut self.event, bytes, |_| *waits += 1)?;
        let offset = space.ok_or_else(|| self.past_the_ring(bytes))?;
        let filled = fill(self, offset);
        // With no copy to wait for the piece is free again: 0 has passed.
        let copied = filled.as_ref().map_or(0, |&(_, copied)| copied);
        let staging = self.staging.as_mut().expect("made above");
        staging.ring.close(copied);
        filled
    }

    /// Why `bytes` of rows are not staged.
    fn past_the_ring(&self, bytes: u64) -> String {
        let ring = self.staging_bytes;
        format!("its {bytes:#x} bytes of rows are more than the {ring:#x} of the staging ring")
    }

    /// Sends the copies of `levels`, whose piece of the staging ring starts
    /// at `offset`, into `texture` to the queue in one list: the fence value
    /// after it.
    fn copy(
        &mut self,
        texture: &ID3D12Resource,
        offset: u64,
        levels: &[PlannedLevel],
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
            for (subresource, &(.., rows)) in (0..).zip(levels) {
                let rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset + rows.Offset,
                    ..rows
                };
                copy_level(
                    list.recording(),
                    (&staging.resource, rows),
                    (texture, subresource),
                );
            }
            list.recording().ResourceBarrier(&[transition(
                texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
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
            let mut idle: Vec<(u64, u64, Levels)> = Vec::new();
            for (&address, at) in &self.at {
                let old = at.runs.iter().filter(|(_, l)| l.read < self.executes);
                idle.extend(old.map(|&(levels, ref loaded)| (loaded.read, address, levels)));
            }
            idle.sort_unstable_by_key(|&(read, ..)| read);
            for (_, address, levels) in idle {
                if self.held <= self.held_most {
                    break;
                }
                let at = self.at.get_mut(&address).expect("listed above");
                let old = at.runs.iter().position(|&(of, _)| of == levels);
                let (_, old) = at.runs.swap_remove(old.expect("listed above"));
                self.totals.evicted += 1;
                self.let_go(vec![old]);
            }
        }
        self.executes += 1;
        let totals = &mut self.totals;
        if passed_log_mark(totals.logged, totals.loads) {
            totals.logged = totals.loads;
            eprintln!(
                "[graphics] textures loaded so far: {} of {} levels, {} MiB in {} ms; {} waits for the staging ring; {} replaced after a newer view, {} let go for room; {} MiB held",
                totals.loads,
                totals.levels,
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
    use crate::upload_ring::PLACEMENT_ALIGN;
    use anaconda_harness::require_gpu;
    use std::sync::mpsc;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON,
    };
    use windows::Win32::System::Memory::{VirtualProtect, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS};

    const RGBA8: u32 = 28;
    const BC1: u32 = 71;
    const BC7: u32 = 98;
    const TEXEL_BYTES: u32 = 4;
    /// `D3D12_RESOURCE_DIMENSION_TEXTURE2D`.
    const TEXTURE_2D: u32 = 3;
    /// A width whose rows are no multiple of a copy's row pitch.
    const WIDTH: u32 = 300;

    /// The slices of [`Levels`] of a texture that is no array.
    const ONE_SLICE: [u32; 2] = [0, 1];

    /// The console's mode of 64 KiB tiles, as a description names it.
    const TILED: u32 = 0x10a;
    const TILE_BYTES: u64 = 1 << 16;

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

    /// The description `desc` of every level its sides have, and how many.
    fn full_chain(desc: Description) -> (Description, u32) {
        let desc = Description { mips: 0, ..desc };
        (desc, desc.mip_count())
    }

    /// Loads on `gpu` with a staging ring of `staging` bytes, keeping
    /// `most` bytes of textures.
    fn loads(gpu: &Arc<GpuContext>, staging: u64, most: u64) -> LoadedTextures {
        LoadedTextures::new(gpu.clone(), Arc::default(), staging, most).unwrap()
    }

    /// The bytes of `bytes`, each row's and column's own, from `seed`.
    fn fill(bytes: &mut [u8], seed: u8) {
        for (n, byte) in bytes.iter_mut().enumerate() {
            *byte = (n as u8).wrapping_mul(7) ^ (n >> 8) as u8 ^ (n >> 16) as u8 ^ seed;
        }
    }

    /// Where D3D12 puts the rows of mip level `level` of a texture `desc` for
    /// a copy, in a buffer of them alone, with one row's bytes and all of
    /// theirs.
    fn rows_of_level(
        gpu: &GpuContext,
        desc: &D3D12_RESOURCE_DESC,
        level: u32,
    ) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u64, u64) {
        let (mut placed, mut row, mut bytes) = Default::default();
        // SAFETY: a live device, and out pointers to one local each.
        unsafe {
            gpu.device().GetCopyableFootprints(
                desc,
                level,
                1,
                0,
                Some(&mut placed),
                None,
                Some(&mut row),
                Some(&mut bytes),
            );
        }
        (placed, row, bytes)
    }

    /// The elements of mip level `level` of `texture`, its rows with no space
    /// between.
    fn texels(gpu: &GpuContext, texture: &ID3D12Resource, level: u32) -> Vec<u8> {
        // SAFETY: a live texture.
        let (placed, row, bytes) = rows_of_level(gpu, &unsafe { texture.GetDesc() }, level);
        let heap = D3D12_HEAP_TYPE_DEFAULT;
        let state = D3D12_RESOURCE_STATE_COMMON;
        let buffer = committed(gpu.device(), heap, &buffer_desc(bytes), state, None).unwrap();
        let state = D3D12_RESOURCE_STATES(
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
        );
        // SAFETY: both resources outlive the call, which waits for the list.
        run_once(gpu, |list| unsafe {
            record_copies(list, texture, level, state, &buffer, &[(placed, None)]);
        })
        .unwrap();
        let read = read_back(gpu, &buffer, 0, bytes as usize).unwrap();
        read.chunks(placed.Footprint.RowPitch as usize)
            .flat_map(|r| r[..row as usize].to_vec())
            .collect()
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 89): the texels of a
    /// run of levels are the title's bytes row by row; it is loaded once for
    /// each view the title makes, so bytes the title writes show only after
    /// its next view, in a new texture; that view lets go of every run loaded
    /// before it; a run of another first level or of fewer is another
    /// texture; and an old texture lives until the lists that may read it
    /// have run.
    #[test]
    fn a_run_of_levels_is_loaded_once_for_each_view_the_title_makes() {
        const HEIGHT: u32 = 5;
        let gpu = Arc::new(require_gpu!(warp()));
        let mut loads = loads(&gpu, 1 << 20, u64::MAX);
        let mut memory = HostPages::new(1).unwrap();
        let at = memory.at() as u64;
        let desc = Description {
            mips: 2,
            ..rows_of(RGBA8, WIDTH, HEIGHT)
        };
        // Level 1's rows are after level 0's.
        let bytes = (WIDTH * HEIGHT * TEXEL_BYTES) as usize;
        let bytes_1 = ((WIDTH / 2) * (HEIGHT / 2) * TEXEL_BYTES) as usize;
        let both = |texture: &ID3D12Resource| {
            [texels(&gpu, texture, 0), texels(&gpu, texture, 1)].concat()
        };
        fill(memory.bytes(), 1);
        let before = memory.bytes()[..bytes + bytes_1].to_vec();
        let first = loads.levels(at, (desc, [0, 2], ONE_SLICE), 1).unwrap();
        fill(memory.bytes(), 2);
        let again = loads.levels(at, (desc, [0, 2], ONE_SLICE), 1).unwrap();
        assert_eq!(again, first, "no view since");
        assert!(both(&first) == before);

        let second = loads.levels(at, (desc, [1, 1], ONE_SLICE), 2).unwrap();
        assert!(texels(&gpu, &second, 0) == memory.bytes()[bytes..][..bytes_1]);
        assert_eq!((loads.at[&at].runs.len(), loads.retired.len()), (1, 1));
        let placed = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        assert_eq!(loads.held, placed, "what one small texture takes");
        let third = loads.levels(at, (desc, [0, 2], ONE_SLICE), 2).unwrap();
        assert!(both(&third) == memory.bytes()[..bytes + bytes_1]);
        assert!(both(&first) == before, "never written again");
        let alone = loads.levels(at, (desc, [0, 1], ONE_SLICE), 2).unwrap();
        assert_ne!(alone, third, "of one level alone");
        assert_eq!((loads.at[&at].runs.len(), loads.retired.len()), (3, 1));
        assert_eq!((loads.totals.loads, loads.totals.levels), (4, 6));
        loads.ran();
        assert_eq!(loads.retired.len(), 0);
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 90 and 139): each
    /// level of a loaded chain holds the title's texels of that level, from
    /// level 0 and from a later one on, in rows and in the console's tiles,
    /// whose small levels share the mip tail; of a block format also those
    /// smaller than a block, which D3D12 asks of no level but the first to be
    /// of whole ones; and of an array each slice from the first loaded on
    /// holds its own.
    #[test]
    fn each_level_of_a_loaded_chain_holds_its_own_texels() {
        let gpu = Arc::new(require_gpu!(warp()));
        let mut loads = loads(&gpu, 1 << 20, u64::MAX);
        let mut memory = HostPages::new(6).unwrap();
        fill(memory.bytes(), 1);
        let at = memory.at() as u64;
        let tiled = Description {
            layout: TILED,
            ..rows_of(BC7, 256, 128)
        };
        let tiled_rgba8 = Description {
            format: RGBA8,
            ..tiled
        };
        let array = |desc| Description {
            depth_or_array: 3,
            ..desc
        };
        let mut counted = 0;
        for (desc, firsts, [slice, slices]) in [
            (rows_of(RGBA8, WIDTH, 5), [0, 2], ONE_SLICE),
            (rows_of(BC1, 24, 8), [0, 1], ONE_SLICE),
            // Level 0 has a tile of its own, the rest the tail.
            (tiled, [0, 4], ONE_SLICE),
            // Levels 0 and 1 have tiles of their own.
            (tiled_rgba8, [0, 1], ONE_SLICE),
            (array(rows_of(RGBA8, WIDTH, 5)), [0, 2], [0, 3]),
            (array(tiled), [0, 4], [1, 2]),
        ] {
            let (desc, levels) = full_chain(desc);
            for first in firsts {
                let count = levels - first;
                let run = (desc, [first, count], [slice, slices]);
                let texture = loads.levels(at, run, 1).unwrap();
                counted += u64::from(count * slices);
                assert_eq!(loads.totals.levels, counted, "each slice's");
                // SAFETY: a live texture.
                let made = unsafe { texture.GetDesc() };
                let of_first = (desc.width >> first, count, slices);
                let levels_made = (made.MipLevels.into(), made.DepthOrArraySize.into());
                assert_eq!((made.Width, levels_made.0, levels_made.1), of_first);
                for (layer, level) in
                    (0..slices).flat_map(|n| (first..levels).map(move |level| (n, level)))
                {
                    let order = Order::of(&desc, level, slice + layer).unwrap();
                    let row = order.row_bytes() as usize;
                    let mut want = vec![0; row * order.row_count() as usize];
                    let title = &memory.bytes()[order.start() as usize..];
                    order.to_rows(title, &mut want, row).unwrap();
                    let got = texels(&gpu, &texture, level - first + layer * count);
                    assert!(
                        got == want,
                        "level {level} from {first} of slice {layer} from {slice} of {desc:?}"
                    );
                }
            }
        }
    }

    /// What this proves: a plan puts each level's rows where a copy needs
    /// them, those of a level smaller than a block as a whole one; takes the
    /// device memory of every level; and the largest chain expected fits the
    /// staging ring.
    #[test]
    fn a_plan_places_each_level_as_d3d12_does() {
        let gpu = require_gpu!(warp());
        let plan_of = |desc| {
            let (desc, levels) = full_chain(desc);
            Plan::of((desc, [0, levels], ONE_SLICE)).unwrap()
        };
        for desc in [rows_of(RGBA8, WIDTH, 5), rows_of(BC7, 256, 128)] {
            let plan = plan_of(desc);
            for ([level, _], _, rows) in &plan.levels {
                let (placed, ..) = rows_of_level(&gpu, &plan.texture, *level);
                assert_eq!(rows.Footprint, placed.Footprint, "level {level}");
                assert_eq!(rows.Offset % PLACEMENT_ALIGN, 0, "level {level}");
            }
        }
        // Level 0 takes 128 KiB, the rest some 43 KiB.
        assert_eq!(plan_of(rows_of(RGBA8, 256, 128)).taken, 3 << 16);
        let largest = plan_of(rows_of(BC7, 4096, 4096)).staged;
        assert!(largest <= STAGING_BYTES, "{largest:#x}");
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
            loads.levels(at + (n * BYTES) as u64, (desc, [0, 1], ONE_SLICE), views)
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
            assert!(texels(&gpu, texture, 0) == want, "from {n}");
        }
        loads.ran();
        assert_eq!(loads.retired.len(), 0);

        let gate = Gate::close(&gpu);
        level(&mut loads, 2, 1).unwrap();
        past(&gate, move || drop(loads));
    }

    /// What this proves: what cannot be loaded is refused by name and takes
    /// nothing of the staging ring, so a later load of the ring's whole size
    /// still fits, wherever the one before it ended. A run is refused for any
    /// of its levels, before anything is made for one the title's memory does
    /// not hold whole, and for the rows of them all.
    #[test]
    fn a_run_that_cannot_be_loaded_is_refused_by_name() {
        const SIDE: u32 = 128;
        let gpu = Arc::new(require_gpu!(warp()));
        let ring = u64::from(SIDE * SIDE * TEXEL_BYTES);
        let mut roomy = loads(&gpu, 2 * ring, u64::MAX);
        let mut loads = loads(&gpu, ring, u64::MAX);
        let mut memory = HostPages::new(3).unwrap();
        fill(memory.bytes(), 1);
        let at = memory.at() as u64;
        // A chain whose level 0 fills a tile to its end, the rest past it.
        let level_1 = at + 2 * TILE_BYTES;
        let (chain, levels) = full_chain(rows_of(RGBA8, SIDE, SIDE));
        let protect = |to| {
            let mut old = PAGE_PROTECTION_FLAGS::default();
            // SAFETY: the last tile of a live view, which no reference is
            // held to until it is as it was.
            unsafe { VirtualProtect(level_1 as *const _, 1, to, &mut old) }.unwrap();
            old
        };
        let whole = (chain, [0, levels], ONE_SLICE);
        let old = protect(PAGE_NOACCESS);
        let said = roomy.levels(level_1 - ring, whole, 1).unwrap_err();
        let too_large = loads.levels(level_1 - ring, whole, 1).unwrap_err();
        protect(old);
        assert!(said.contains("its level 1 of slice 0 at"), "{said}");
        assert!(said.contains("readable"), "{said}");
        // Its pages are not asked about, or they would be named.
        assert!(too_large.contains("staging ring"), "{too_large}");
        for loads in [&roomy, &loads] {
            assert!(loads.staging.is_none(), "asked before anything is made");
        }
        let blocks = full_chain(rows_of(BC1, SIDE, SIDE)).0;
        let alone = |desc| (desc, [0, 1], ONE_SLICE);
        let too_many = Description {
            mips: levels as u16 + 1,
            ..rows_of(RGBA8, SIDE / 2, SIDE / 2)
        };
        let refused = [
            (alone(rows_of(RGBA8, SIDE, SIDE + 1)), "staging ring"),
            (whole, "staging ring"),
            (alone(rows_of(BC1, SIDE, SIDE - 2)), "whole blocks"),
            (alone(rows_of(BC1, SIDE - 2, SIDE)), "whole blocks"),
            (
                (blocks, [6, 1], ONE_SLICE),
                "its level 6 of 2x2 texels is not whole blocks",
            ),
            (
                (chain, [7, 2], ONE_SLICE),
                "level 8 of a texture of 8 levels",
            ),
            ((chain, [0, 1], [0, 2]), "slice 1 of a texture of 1 slices"),
            (alone(rows_of(0, SIDE, SIDE)), "format 0"),
            ((too_many, [0, levels + 1], ONE_SLICE), "too many levels"),
        ];
        for (run, why) in refused {
            for _ in 0..4 {
                let said = loads.levels(at, run, 1).err();
                let said = said.unwrap_or_else(|| panic!("loaded: {run:?}"));
                assert!(said.contains(why), "{said}");
            }
        }
        // And one that fails with its piece of the ring taken.
        for _ in 0..4 {
            let failed = loads.staged::<()>(ring, |_, _| Err("no texture".to_string()));
            assert_eq!(failed, Err("no texture".to_string()));
        }
        for side in [SIDE / 2, SIDE] {
            let run = alone(rows_of(RGBA8, side, side));
            let texture = loads.levels(at, run, 1).unwrap();
            let want = &memory.bytes()[..(side * side * TEXEL_BYTES) as usize];
            assert!(texels(&gpu, &texture, 0) == want, "{side}");
        }
        assert_eq!(loads.totals.loads, 2);
    }

    /// What this proves: past the most bytes kept, the runs read longest ago
    /// go first, and none the last execute read.
    #[test]
    fn the_runs_read_longest_ago_are_let_go_past_the_most_kept() {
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
                let run = (rows_of(RGBA8, SIDE, SIDE), [0, 1], ONE_SLICE);
                loads.levels(at + n * apart, run, 1).unwrap();
            }
            loads.ran();
            let held = loads.at.iter().filter(|(_, at)| !at.runs.is_empty());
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
