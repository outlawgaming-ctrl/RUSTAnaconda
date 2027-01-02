//! The first real resolver (docs/shader-draw-form.md §9.6; §9.9 step 11,
//! first-draw PR K), behind `ANACONDA_DRAW_RESOLVE`: the D3D12 side of
//! what [`anaconda_memory::list::resolve`] decides headless.
//!
//! - Only the descriptions `ANACONDA_DRAW_RESOLVE` lists are resolved;
//!   every other draw is refused ([`Unresolved::Pipeline`]).
//! - The pipeline is the description's host pipeline, made at its first
//!   draw ([`DrawPipelines::described`]). A draw whose bound views are
//!   not the formats, count or samples the pipeline was made for is
//!   refused ([`Unresolved::TargetFormat`]).
//! - Each traced target resource gets one host texture, made at first use
//!   from its copied description, and one descriptor for each view of it.
//!   Each of its subresources starts in the state the title's barriers left
//!   it in (a barrier before then is only noted, [`replay::Held::NotYet`]),
//!   or else in the one the texture's first use needs: Direct3D makes them
//!   all in one state, so the moves of the others are owed
//!   ([`Resolve::owed`], §12.4 step 125). Later barriers transition each
//!   one. Its earlier contents are not carried
//!   (`Hatch::PlaceholderTexture`).
//! - The launch SGPRs are filled from the root arguments the
//!   description's user-SGPR tables name (§9.9 step 8,
//!   [`anaconda_memory::list::resolve::launch_sgprs`]): root views,
//!   root constants, the low half of each bound table's handle and of the
//!   bound view heap's start. The primitive mask's
//!   SGPR and the row kind not known (6, as 0) are assumed
//!   (`Hatch::ShaderApproximate`), logged once per description.
//! - The memory is the title region the first root view's address lies
//!   in, or with no root view the region of the first vertex buffer the
//!   draw fetches from, opened as `TitleHeaps::use_at` opens it; an address in
//!   none refuses the draw ([`Unresolved::Memory`]). A wave reads a
//!   32-bit address (high half 0) as the first at or after the region's
//!   base with that low half (`anaconda_wave::memory::widened`), so a
//!   region over 4 GiB refuses the draw. With neither the
//!   launch block is bound as memory under a region of 0 dwords, so every
//!   read stops its lane.
//! - A draw is given a second region at `memory1` (t3): the title region
//!   of the bound descriptor table of the least root parameter its launch
//!   map names ([`table_address`]), when that is not the first region; a
//!   wave reads
//!   it where the first gives nothing. When that region is not open or is
//!   over 4 GiB, it is logged once a description and the draw has no
//!   second region (a read there stops its lane). A table whose handle's
//!   low half widens into the first region refuses the draw
//!   ([`Unresolved::Memory`], [`table_shadowed`], logged once a
//!   description): the wave would read the first region's dword instead.
//! - A draw with a wide entry (`DrawFacts::wide_slots`: every mesh draw,
//!   a draw with a vertex or pixel stage that names the table of a root
//!   parameter other than 0 or the view heap, one that stores, and one that
//!   fetches from several vertex buffers)
//!   is given one list of regions after those two, up to `COMPUTE_REGIONS`
//!   in all, read only but for the one it stores to, which its wide
//!   entries read and its others the first two of
//!   ([`DrawResolver::given_regions`], docs/shader-draw-form.md §12.4 steps
//!   86, 93 and 104): the view heap's when its launch names the heap
//!   and those of every table it names ([`table_regions`]), both
//!   refused `Memory` as a dispatch's, then those of the buffers the named
//!   slots hold, read from title memory now ([`table_buffers`],
//!   [`named_buffer_regions`]), the slots of the vertex or mesh stage before
//!   those the pixel stage alone names: a buffer based below 4 GiB in a
//!   held commit is refused as a dispatch's, any other is given the held
//!   commits its span runs through, and one not given to its end is counted
//!   and not refused, unless it is based below 4 GiB and a region given for
//!   another address would answer it. After the buffers based below 4 GiB,
//!   which may take several regions each, and before every other come those
//!   of the vertex buffers, where the draw fetches from several (step 141),
//!   each whole or the draw refused `Memory`, and then the
//!   commit a vertex or pixel entry stores to (`DrawFacts::written`, steps
//!   130 and 138), found by its V# as an image by its T# ([`written_base`]): its entry reads and
//!   writes it through a buffer of its own ([`WrittenRegion`]), and the draw
//!   counts `Hatch::DrawStoreAssumed`. Not given, as when the regions are
//!   at their most before it, logged once a description with why, it stops
//!   only the lanes that reach the store. Past its regions, an entry of it
//!   that learns (`DrawFacts::learns`, step 134) reads the held commits that
//!   earlier draws' stops named, through a table of raw views the draws of an
//!   execute share ([`DrawResolver::draws_table`]).
//! - A draw whose pipeline's fetch plan is not its description's entries'
//!   is dropped ([`Unresolved::LayoutChanged`], design vertex-fetch.md
//!   F3), logged once a description with both input layouts. A draw whose
//!   vertex entry fetches has each buffer its plan reads written into the
//!   launch block, a header each (F7); it is dropped when one is
//!   not bound or cannot be read ([`Unresolved::VertexBuffer`], logged
//!   once a description with why), or when a root view chose the region
//!   and a lone buffer is not all inside it ([`Unresolved::FetchRegion`],
//!   logged once a description with both addresses). A made one counts
//!   `Hatch::VertexFetchAssumed` (F8); at a description's first, vertex 0
//!   of each buffer is logged decoded by the plan, read from title memory
//!   without the title's ordering (F4,
//!   [`anaconda_memory::list::resolve::vertex_line`]), and what is
//!   assumed ([`anaconda_memory::list::resolve::fetch_assumed_line`]).
//! - For each image a draw's or dispatch's program names
//!   (`DrawFacts::images`, `ComputeFacts::images`,
//!   docs/shader-draw-form.md §11.10) the T# is read where its wave loads
//!   it, at an address the host works out as the wave does
//!   ([`image_address`]). It names the target or written texture at its
//!   base address (`Target::address`) when it is the T# the host wrote for
//!   that one ([`sampled`]), or else the resource of the newest texture view
//!   the title made there ([`Resolve::texture_viewed`]), whose texture a
//!   store makes; for a read that view comes first where it is of the address
//!   itself and newer ([`DrawResolver::image_named`]). The title's barriers must
//!   have left each mip level and slice the T# names in the state the
//!   program uses it in, and the T# must be of the shape (1D, 2D, 3D or a 2D
//!   array) the program declares it as. Its view goes in the
//!   program's table ([`DrawResolver::image_table`]) and the T#'s words in
//!   the launch block, so the program uses it only while it still loads
//!   them. A view the title made at an address, with no resource object, is
//!   of a texture whose bytes it put there itself: the levels and slices the
//!   T# names are loaded from title memory into a host texture
//!   ([`LoadedTextures`], §12.4 steps 89 and 139), which counts the draw or
//!   dispatch `Hatch::TextureLoadAssumed`.
//!   The T# of a view of no resource ([`null_shape`], §12.4 step 122) names
//!   no texture: it is given as a null view, and is no placeholder.
//!   Any of that failing leaves the image not given, logged once a
//!   description or program with why, and stops only the lanes that reach
//!   it. A draw or dispatch that reads any image it is given by a sample
//!   that picks its levels (`image_sample`, `_b` or `_l`) counts
//!   `Hatch::SampleFootprintAssumed`. Reading a mip level, or an array's
//!   slice of one, that no made draw or dispatch wrote and that was copied
//!   from no such one, or none since the title put the texture in unordered
//!   access or a copy onto it was refused, reads none of the title's texels
//!   (`Hatch::PlaceholderTexture`). A read where both the host and the title
//!   may have put texels ([`GivenImage::doubted`]) counts that too, and is
//!   logged once an address and side.
//! - Each draw's launch block and `stops` buffers are pieces of two rings
//!   mapped for the CPU: the launch ring in an upload heap (a dispatch's
//!   launch blocks are one piece of a ring of their own), the stop ring
//!   in a custom write-back heap the GPU writes as a UAV, zeroed on the CPU
//!   before the list and read after its fence (`Hatch::ShaderStopped`).
//! - A mesh draw (docs/shader-draw-form.md §12.4 step 4) is resolved as
//!   a draw is, but fetches nothing, and gets one launch block for each
//!   of its passes (`mesh_passes`, `wide_draw_launch`) and the one
//!   `waves` buffer, on a default heap in the unordered access state,
//!   grown to the largest pass yet; a buffer outgrown is held until the
//!   execute ran. Its pipeline must be a mesh one
//!   ([`Unresolved::MeshDispatch`]).
//! - A dispatch (compute replay plan C4) gets its compute program's host
//!   pipeline ([`DrawPipelines::compute`]), its launch SGPRs from its
//!   root tables and constants
//!   ([`anaconda_memory::list::resolve::dispatch_sgprs`]), the title
//!   region of the first table its launch map names as its first memory
//!   region, written in place ([`Unresolved::Memory`] when there is none
//!   or it is over 4 GiB), then, when its launch names the view heap and
//!   the heap does not start in that region, the region at the heap's
//!   start (docs/shader-draw-form.md §12.4 step 43;
//!   `Memory` when it cannot be opened or its low half would read the
//!   first region at addresses not its own), the regions of the other
//!   tables its launch names (step 80, refused alike; both are
//!   [`table_regions`]),
//!   then those of the named buffers these do not hold, one for each
//!   commit such a buffer runs through (step 127),
//!   up to `COMPUTE_REGIONS_FIRST` in all, the regions of the program's
//!   entry ([`dispatch_regions`]; a named buffer in no held commit, based
//!   at or above 4 GiB, is passed over with none, [`without_unheld`],
//!   step 48). A dispatch refused past them after the
//!   slot survey starts the program's wide entry
//!   ([`DrawPipelines::widen`], §12.4 step 46), lowered and compiled on a
//!   compile worker, and is refused `PipelineCompiling` until it is made,
//!   `Memory` if it is not; once made, a dispatch is given up to
//!   `COMPUTE_REGIONS` and runs on the wide entry when it is given more
//!   than three or has learned commits to read (step 123: a table of raw
//!   views in the image heap, [`learned_table`]), else on the default one
//!   (`Memory` past them), then one
//!   launch block for each of its passes
//!   ([`compute_passes`], [`compute_pass_launches`]), the shared `waves`
//!   buffer and a piece of the stop ring, read as a draw's is.

use super::blit::{buffer_desc, committed, committed_on, shader_visible_heap};
use super::context::GpuContext;
use super::draw::{host_format, ComputeFacts, DrawPipelines};
use super::loaded::{LoadedTextures, HELD_BYTES_MOST, STAGING_BYTES};
use super::replay::{
    self, Arguments, ComputeArguments, DrawsLearned, HeapRecordCounts, MeshArguments, MeshPass,
    Owed, Pipeline, Resolve, WrittenRegion,
};
use super::title_memory::{self, writable_first, Opened, SharedHeld, Use};
use crate::compile_queue::Tier;
use crate::refused_opens::{RefusedOpens, SKIPPED_TRIES};
use crate::said::{
    no_region_line, ArgumentsRefusal, MemoryFrom, RegionRefusal, Said, SaidOnce, Span, Subject,
    TableRefusal, Unheld,
};
use crate::upload_ring::UploadRing;
use anaconda_memory::list::barrier::{
    PartCounts, Parts, STATE_COPY_DEST, STATE_COPY_SOURCE, STATE_DEPTH_READ, STATE_DEPTH_WRITE,
    STATE_NON_PIXEL_SHADER_RESOURCE, STATE_PIXEL_SHADER_RESOURCE, STATE_RENDER_TARGET,
    STATE_UNORDERED_ACCESS,
};
use anaconda_memory::list::copy::TextureCopy;
use anaconda_memory::list::evidence::{
    heap_record_said, heap_records, record_bytes, BufferSummary, HeapIndex, HEAP_RECORDS_READ,
    HEAP_RECORD_DWORDS,
};
use anaconda_memory::list::learned::{
    draws_views, held_commits, learned_regions, learned_table, miss_line, DrawsViews, Given,
    HeldCommit, LearnedCommits, LearnedCounts, Learner, DRAWS_LEARNED_MOST, LEARNED_COMMITS_MOST,
};
use anaconda_memory::list::replay::{
    groups_in_all, passed_log_mark, Barrier, Bindings, ComputeDispatch, Draw, MadeDispatch,
    MeshDraw, Unresolved,
};
use anaconda_memory::list::resolve::{
    compute_passes, compute_waves_bytes, covering, dispatch_buffers, dispatch_regions,
    dispatch_sgprs, dispatch_table_address, draw_work, entry_regions, fetch_assumed_line,
    fetch_buffers, fetch_view, heap_indexes, heap_record_line, heap_record_regions, image_address,
    last_piece_lines, launch_sgprs, made_line, memory_address, mesh_fault_guard, mesh_passes,
    mesh_work, named_buffer_regions, named_slots_line, named_tables, named_view_heap, placeholder,
    probe_line, region_refusal, regions_line, regions_wanted, regions_wanted_line,
    resource_description, stops_reached, straddling_line, table_address, table_buffers,
    table_regions, table_shadowed, target_refusal, vertex_line, wanted_addresses, wants_wider,
    waves_bytes, with_non_buffer_slots, without_unheld, written_base, DescriptorRefusal, DrawFacts,
    FetchFacts, GivenRegion, HeapBuffer, NamedTable, OpenedFor, PieceWork, ProbedImage,
    RegionsRefusal, SlotBuffer, SpanRefusal, StageSlots, StopsRead, WalkEnd, WalkedRegions,
    WantedFor, COMPUTE_GROUPS_PER_PASS, MESH_GROUPS_PER_PASS,
};
use anaconda_memory::list::shader_view::{
    image_base, null_shape, sampled, stored, HostView, Shape, Texels, Viewed, R8G8B8A8_UNORM,
};
use anaconda_memory::list::table::{tables_said, DESCRIPTOR_DWORDS};
use anaconda_memory::list::target::{
    Target, TargetKind, TargetView, DSV_TEXTURE2D, DSV_TEXTURE2DARRAY, RTV_TEXTURE2D,
};
use anaconda_memory::list::view::{descriptor_bytes, BufferView, DESCRIPTOR_BYTES};
use anaconda_memory::list::ViewHeap;
use anaconda_memory::list::{IndexBuffer, PlanChanged, VertexBuffer};
use anaconda_memory::sections::{run_sections, Access};
use anaconda_memory::{if_free, Descriptions, StageTime};
use anaconda_pipeline::launch::{Launch, SourceKind};
use anaconda_shader::{
    compute_pass_launches, draw_launch, give_images, give_written, images_read, learned_list,
    wide_draw_launch, BufferSite, ImageSite, ImageUse, Region, COMPUTE_LEARNED, COMPUTE_REGIONS,
    COMPUTE_REGIONS_FIRST, DRAWS_LEARNED, IMAGES_READ, IMAGES_STORED, MISS_DWORDS,
};
use anaconda_texture::Description;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC,
};

// The recorded view dimensions are D3D12's numbers.
const _: () = {
    assert!(RTV_TEXTURE2D == D3D12_RTV_DIMENSION_TEXTURE2D.0 as u32);
    assert!(DSV_TEXTURE2D == D3D12_DSV_DIMENSION_TEXTURE2D.0 as u32);
    assert!(DSV_TEXTURE2DARRAY == D3D12_DSV_DIMENSION_TEXTURE2DARRAY.0 as u32);
};

/// Bytes of the launch ring: the launch blocks of one execute's draws.
// Proposed, not measured: a block is 40 bytes an image and 548 more, or
// 616 for a draw with a wide entry and each pass of a mesh draw, with 16 a
// vertex buffer after its first, rounded up to 512, so this holds 2048 draws
// of 37 images an execute, or 1638 with a wide entry. The list of draws' learned commits takes 12 KB at most,
// once an execute and again after a twin was let go of. Measure it in the
// next scene run (rule 19).
const LAUNCH_RING_BYTES: u64 = 4 << 20;
/// Bytes of the dispatches' own launch ring: the launch blocks of one
/// execute's compute passes, which take no room of its draws
/// (docs/shader-draw-form.md §12.4 step 82).
// Proposed, not measured: a pass's block is 560 bytes, or 640 on a wide
// entry, so this holds 33 dispatches of 320 by 180 groups an execute. A
// wide entry's learned commits after the first add 12 bytes each to every
// pass, 3,696 in all at most, so two dispatches of the most passes still fit.
// A dispatch's images add 40 bytes each, once for all its passes.
// Measure it in the first run that makes such dispatches (rule 19).
const COMPUTE_LAUNCH_RING_BYTES: u64 = 8 << 20;
/// Bytes of the stop ring: the `stops` buffers of one execute's draws and
/// dispatches.
// Proposed, not measured: a piece is 512 bytes or a few of them, near 3.5
// in run 334's programs, so this holds some 4,600 draws and dispatches an
// execute. Measure it with LAUNCH_RING_BYTES.
const STOP_RING_BYTES: u64 = 8 << 20;
/// Bytes of a dword.
const DWORD_BYTES: u64 = 4;
/// Dwords of a T#.
const T_DWORDS: usize = 8;
/// The views the image heap holds for one execute's images and dispatches'
/// learned commits.
// Proposed, not measured: 32 a draw for 2048 draws. A draw past them is
// refused and logged; grow it if a run logs it full.
const IMAGE_VIEWS: usize = 1 << 16;
/// The views a table of images spans at most, whatever it holds.
const TABLE_VIEWS: usize = IMAGES_READ + IMAGES_STORED;
/// The views the heap holds after those for the tables of the commits draws
/// learned, so that they refuse no draw its images: of one table an execute,
/// and of those made again once a twin was let go of.
// Proposed, not measured: past them a table has fewer commits, and the log
// counts those left out.
const DRAWS_TABLE_VIEWS: usize = 4 * DRAWS_LEARNED;
/// The views the heap holds past both: as many as the widest table a root
/// signature declares spans, that of draws' learned commits, so one bound at
/// the last view taken stays in the heap.
const VIEWS_PAST: usize = DRAWS_LEARNED;
const _: () = assert!(TABLE_VIEWS <= VIEWS_PAST && COMPUTE_LEARNED <= VIEWS_PAST);
// As many as are kept a program, so no commit kept is without a view, and as
// many as are kept for draws, of which one may take several.
const _: () = assert!(COMPUTE_LEARNED == LEARNED_COMMITS_MOST);
const _: () = assert!(DRAWS_LEARNED == DRAWS_LEARNED_MOST);

/// What one title resource's host texture is made from: the resource
/// object, its copied description's fields, and the kind of target view it
/// is bound by, or may be ([`Viewed::kind`]), which says what the texture
/// allows. A new description at a reused address is a new texture.
type TextureKey = (u64, Description, TargetKind);

/// A mip level of a texture, and the slice of it: an array's, and 0 of every
/// other texture, a 3D one too, whose level is one whole.
type Subresource = (TextureKey, u32, u32);

/// D3D12's number of a subresource, of the depth plane where its texture has
/// two; `None` of a texture with counts none of D3D12's has.
fn subresource((key, mip, slice): Subresource) -> Option<u32> {
    PartCounts::of(&key.1).map(|counts| counts.number([mip, slice, 0]))
}

/// An image a program is given: what a T# it loads names.
#[derive(Debug)]
struct GivenImage {
    /// The T#.
    words: [u32; T_DWORDS],
    /// What its texture is made from; `None` of a view of no resource
    /// ([`null_shape`]), which reads 0 because the title made it so: no
    /// placeholder, no level of any texture.
    key: Option<TextureKey>,
    /// The mip levels and slices of it the program is given.
    view: HostView,
    /// Whether a sample of the program reads it that picks its levels.
    sampled: bool,
    /// Whether an access of the program may read any of those levels; the
    /// others use the first.
    any_level: bool,
    /// Its texture, or `None` for a view of no resource, and for a resource
    /// nothing on the host wrote: a null view stands in, whose every channel
    /// reads 0, also one the T# fixes at 1.
    texture: Option<ID3D12Resource>,
    /// For a view the title made at an address, the views it has made there:
    /// its texture is loaded from title memory ([`LoadedTextures`]), and
    /// holds `view`'s mip levels and slices alone.
    views: Option<u64>,
    /// What the host wrote or was to write at its address, where the title
    /// may have put texels too: the bytes loaded from there may lack the
    /// host's, or the host's texture the title's, so a read of it counts as a
    /// placeholder's.
    doubted: Option<Standing>,
}

impl GivenImage {
    /// Its first `levels` mip levels, each of every slice; none of a view of
    /// no resource.
    fn levels(&self, levels: u32) -> impl Iterator<Item = Subresource> + '_ {
        let (mip, first) = (self.view.mip, self.view.first_slice);
        let slices = match self.view.shape {
            Shape::Layers => self.view.slices,
            _ => 1,
        };
        self.key.into_iter().flat_map(move |key| {
            (mip..mip + levels)
                .flat_map(move |mip| (first..first + slices).map(move |slice| (key, mip, slice)))
        })
    }

    /// Each of its mip levels the program may read.
    fn levels_read(&self) -> impl Iterator<Item = Subresource> + '_ {
        self.levels(if self.any_level { self.view.levels } else { 1 })
    }
}

/// Whether one of `images` was loaded from title memory
/// (`Hatch::TextureLoadAssumed`).
fn any_loaded<'a>(images: impl IntoIterator<Item = &'a GivenImage>) -> bool {
    images.into_iter().any(|image| image.views.is_some())
}

/// Whether a sample that picks its levels reads one of `images`
/// (`Hatch::SampleFootprintAssumed`).
fn any_sampled<'a>(images: impl IntoIterator<Item = &'a GivenImage>) -> bool {
    images.into_iter().any(|image| image.sampled)
}

/// Those of `images`, one for each of `uses`, whose texels the program
/// reads: an atomic reads the texel it writes.
fn texels_read<'a>(
    uses: &'a [ImageUse],
    images: &'a [Option<GivenImage>],
) -> impl Iterator<Item = &'a GivenImage> {
    let named = uses.iter().zip(images);
    let read = named.filter(|(used, _)| !used.stored || used.texels == Texels::Counted);
    read.filter_map(|(_, given)| given.as_ref())
}

/// The T# words of `images`, as [`give_images`] takes them.
fn image_words(images: &[Option<GivenImage>]) -> Vec<Option<[u32; T_DWORDS]>> {
    let words = |image: &Option<GivenImage>| image.as_ref().map(|image| image.words);
    images.iter().map(words).collect()
}

/// A view of one target's texture: its descriptor's one-slot heap, kept
/// alive, and the descriptor.
type View = (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE);

/// What the shader inputs are resolved for.
#[derive(Clone, Copy)]
enum Work<'a> {
    Draw(&'a Draw),
    Mesh(&'a MeshDraw),
}

impl Work<'_> {
    /// What it binds.
    fn bindings(&self) -> &Bindings {
        match self {
            Work::Draw(draw) => draw,
            Work::Mesh(mesh) => mesh,
        }
    }
}

/// What a mesh draw's passes need past a draw's arguments
/// ([`MeshArguments`]): the `waves` buffer and each pass.
type Passes = (ID3D12Resource, Vec<MeshPass>);

/// A region of title memory a draw's waves read
/// ([`DrawResolver::read_region`]): the GPU address of its first dword and
/// its header. One of 0 dwords is none, and its address is not used.
type ReadRegion = (u64, Region);

/// Its title address and bytes.
fn read_span(&(_, region): &ReadRegion) -> (u64, u64) {
    (region.base, u64::from(region.dwords) * DWORD_BYTES)
}

/// The memory a draw's wide entries are given
/// ([`DrawResolver::given_regions`]).
struct WideGiven {
    /// The regions, and where the walk over each of `buffers` ended.
    walked: WalkedRegions<ReadRegion>,
    /// How many of the first regions answer a 32-bit address.
    low: usize,
    /// The buffers the tables' named slots hold.
    buffers: Vec<SlotBuffer>,
    /// The region the draw's vertices or pixels store to, and its place
    /// among the regions.
    written: Option<(usize, WrittenRegion)>,
}

/// What a draw stores by.
#[derive(Clone, Copy)]
struct Stores<'a> {
    /// The launch's SGPRs.
    sgprs: &'a [(u8, u32)],
    /// Where the V# of the buffer lies.
    site: &'a BufferSite,
    /// The entry that stores: 0 the vertices', 1 the pixels'.
    stage: usize,
    /// Whether that entry learns (`DrawFacts::learns`).
    learns: bool,
}

/// The held commits draws' stops named, as the draws of an execute read them
/// ([`DrawResolver::draws_table`]).
#[derive(Clone)]
struct DrawsTable {
    /// What each binds.
    bound: DrawsLearned,
    /// The header of each view, in order.
    headers: Arc<[Region]>,
    /// The same, base and bytes, which the address a stop reports is judged
    /// against.
    spans: Arc<[(u64, u64)]>,
    /// The twins let go of ([`title_memory::Held::twins_let_go`]) when it was
    /// made.
    twins_let_go: usize,
}

/// The first real resolver: it shares the heaps' regions and draw
/// pipelines, and owns the targets and the two rings.
pub struct DrawResolver {
    device: ID3D12Device,
    descriptions: Arc<dyn Descriptions>,
    /// The description numbers whose draws get a pipeline.
    listed: BTreeSet<usize>,
    draws: Arc<Mutex<DrawPipelines>>,
    held: Arc<SharedHeld>,
    /// The tables of the images' views ([`IMAGE_VIEWS`]).
    images: ID3D12DescriptorHeap,
    /// The bytes between two of its views.
    image_step: usize,
    inner: Mutex<Inner>,
    /// What the title made texture views over
    /// ([`Resolve::texture_viewed`]) and what stands at each address: what a
    /// T# names. A lock of its own, held only to note or look up one, as the
    /// title's threads note while an execute holds `inner`, which is never
    /// taken with this held.
    viewed: Mutex<ViewedTextures>,
    /// The textures loaded from title memory (§12.4 step 89). A lock of its
    /// own, as a load takes a while: never taken with `inner` held, whose
    /// lock the title's releases take.
    loaded: Mutex<LoadedTextures>,
}

/// What the resolver makes and keeps.
struct Inner {
    /// The host texture of each traced target resource, and of each one a
    /// T# named, or `None` when making it failed (logged once). A committed
    /// resource's go when the title releases it for good
    /// ([`Resolve::released`]); those over title memory stay
    /// (`Hatch::ResourceKeptPastRelease`).
    textures: HashMap<TextureKey, Option<ID3D12Resource>>,
    /// What is kept of each title resource a barrier named or a texture was
    /// made for.
    kept: HashMap<u64, Kept>,
    /// The moves of each texture's subresources that are not in the state it
    /// was made in, by their numbers, not yet recorded ([`Resolve::owed`]).
    owed: Vec<Owed<TextureKey>>,
    /// The texture of the first render target of the last draw whose
    /// arguments were filled: the frame's shown target, for now
    /// (first-draw PR L).
    // shortcut: the last draw's target stands in for the frame the title
    // presents (`Hatch::PresentFallback`); take it from the present-like
    // call (queue slot 32) once that is read.
    shown: Option<TextureKey>,
    /// The times of [`DrawResolver::given_regions`], for the run's measure
    /// line.
    draw_regions: StageTime,
    /// The times a draw's or dispatch's T# was found and read
    /// ([`DrawResolver::t_sharp`]), or refused, its texture not counted
    /// (docs/shader-draw-form.md §12.4 step 108).
    t_sharps: StageTime,
    /// Each view of a texture, or `None` when it could not be made.
    views: HashMap<(TextureKey, TargetView), Option<View>>,
    launch: Ring,
    compute_launch: Ring,
    stops: Ring,
    /// The draws since the last [`Resolve::ran`], each by its stop ring
    /// piece and what its slots count.
    pending: Vec<Pending>,
    /// Where each of `pending` is in it, by its stop ring piece.
    pending_at: HashMap<u64, usize>,
    /// Each buffer of a compute program's first made dispatch since the
    /// last [`Resolve::ran`], read back there and logged once (compute
    /// replay plan D): the line's head and the buffer's address.
    readbacks: Vec<(String, u64)>,
    /// Each distinct buffer of a dumped compute program's first made
    /// dispatch, summarized whole there (docs/shader-draw-form.md §12.4
    /// step 49): the line's head, and the buffer's address, bytes and
    /// record bytes ([`record_bytes`]).
    summaries: Vec<(String, u64, u64, usize)>,
    /// The view heap records that the first made draw of a description, or
    /// dispatch of a dumped compute program, may index by its root
    /// constants, read there: which, its heap and its constants
    /// ([`DrawResolver::log_heap_records`]).
    heap_reads: Vec<(Subject, ViewHeap, BTreeMap<u32, Vec<u32>>)>,
    /// The executes run, the fence the rings close and retire with.
    executes: u64,
    /// Every line logged, so each is logged once.
    logged: HashSet<String>,
    /// What the lines keyed on what they are about were said of, so a
    /// line said before is not formatted again.
    said: SaidOnce,
    /// The mesh passes' `waves` buffer and its bytes, grown to the largest
    /// pass yet.
    waves: Option<(ID3D12Resource, u64)>,
    /// The `waves` buffers outgrown since the last [`Resolve::ran`]: a
    /// list not yet run may read them.
    retired: Vec<ID3D12Resource>,
    /// Whether a placeholder target is filled with
    /// [`replay::PLACEHOLDER_FILL`] before its first draw
    /// (`ANACONDA_PLACEHOLDER_FILL`).
    fill: bool,
    /// Whether a compute dispatch whose named slot holds a buffer in no
    /// held commit is refused as `Memory`, not passed over
    /// (`ANACONDA_UNHELD_SLOT_REFUSED`, docs/shader-draw-form.md §12.4
    /// step 48).
    refuse_unheld: bool,
    /// Whether a mesh draw whose targets are the signature every device
    /// loss followed is made, not refused as `MeshFaultGuard`
    /// (`ANACONDA_MESH_FAULT_GUARD=0`, docs/shader-draw-form.md §12.4
    /// step 64).
    unguarded: bool,
    /// Whether a compute dispatch is given no region for its heap records'
    /// buffers (`ANACONDA_HEAP_RECORDS_NOT_GIVEN`, docs/shader-draw-form.md
    /// §12.4 step 52).
    no_heap_records: bool,
    /// The first [`HEAP_READS_TIMED`] made dispatches that read heap
    /// records: how many, the records read, and the time taken to read
    /// them and to walk their buffers' spans.
    heap_reads_timed: (u64, u64, Duration, Duration),
    /// The held commits a heap record's walk could not open, skipped for
    /// a while (docs/shader-draw-form.md §12.4 step 52).
    heap_opens_refused: RefusedOpens,
    /// The held commits the walk over a wide draw's named buffers could
    /// not open to read, skipped for a while (docs/shader-draw-form.md
    /// §12.4 steps 86 and 93): apart from `heap_opens_refused`, as a commit
    /// without unordered access fails only a dispatch.
    read_opens_refused: RefusedOpens,
    /// The held commits each compute program's stops named, and those draws'
    /// did (docs/shader-draw-form.md §12.4 steps 56 and 134).
    learned: LearnedCommits,
    /// Whether a compute dispatch or a draw is given none of them
    /// (`ANACONDA_LEARNED_REGIONS_NOT_GIVEN`); reports are still read.
    no_learned: bool,
    /// The run's learned regions of dispatches so far, for the totals line.
    learned_counts: LearnedCounts,
    /// `learned_counts`' total when its line was last printed.
    learned_logged: u64,
    /// The run's learned commits of draws so far, for a line of their own.
    draws_learned: LearnedCounts,
    /// `draws_learned`' total when that line was last printed.
    draws_learned_logged: u64,
    /// What draws that learn read since the last [`Resolve::ran`]; `None`
    /// before the first.
    draws_table: Option<DrawsTable>,
    /// The base and bytes of each commit kept for draws that is still held,
    /// once a draw that stores asked for them since then.
    draws_spans: Option<Arc<[(u64, u64)]>>,
    /// Reports that taught a program or the draws a commit since the last
    /// [`Resolve::learned_from_stop`] (`Hatch::RegionLearnedFromStop`).
    learned_unreported: u64,
    /// The textures filled in this execute.
    filled: HashSet<TextureKey>,
    /// The mip levels and slices of the textures a made draw drew to or a
    /// made draw or dispatch stored to, and those such a one was copied
    /// onto.
    written: HashSet<Subresource>,
    /// The views of the image heap given out since the last
    /// [`Resolve::ran`], from its first.
    image_views: usize,
    /// Those of [`DRAWS_TABLE_VIEWS`].
    draws_views: usize,
    /// Made draws still to probe (`ANACONDA_DRAW_PROBE`), and how many
    /// were.
    probes_left: u64,
    probed: u64,
    /// The descriptions probed so far: each is probed once, so the probes
    /// reach past the first frame's draws (run 167 spent all eight on
    /// descriptions 3 and 47486 before any scene draw).
    probed_descriptions: HashSet<usize>,
    /// While draws are still probed: what the last filled draw samples, and
    /// its texture, for its probe.
    last_image: Option<(TextureKey, ProbedImage)>,
}

/// What is kept of a title resource's host textures and their states.
struct Kept {
    counts: PartCounts,
    /// The legacy state of each subresource, by its number: the one the
    /// title's barriers left it in, or its texture started in; `None` of one
    /// neither says, before a texture is made.
    // shortcut: the layout the title makes a resource in is not known here,
    // so one no barrier named starts in the state its texture's first use
    // needs. A read of it in another is refused, as is a copy, but a draw to
    // one of a texture first made for a store or a copy is not; carry the
    // layout beside a record's counts once a run shows such a draw.
    states: Vec<Option<u32>>,
    /// The textures made for the resource, or tried.
    made: Vec<TextureKey>,
}

impl Kept {
    /// Nothing known of a resource of `counts`.
    fn new(counts: PartCounts) -> Kept {
        Kept {
            counts,
            states: Parts::all(counts).numbers().map(|_| None).collect(),
            made: Vec::new(),
        }
    }

    /// Notes that each of `parts`, of its counts, is in `state`.
    fn note(&mut self, parts: Parts, state: u32) {
        for number in parts.numbers() {
            self.states[number as usize] = Some(state);
        }
    }

    /// The state subresource `number` of the resource's texture is in, or is
    /// to be made in, unless it has more than one (see
    /// `DrawResolver::resource`).
    fn state(&self, number: u32) -> Option<u32> {
        let state = self.states.get(number as usize).copied().flatten();
        state.filter(|_| self.made.len() < 2)
    }
}

/// A persistent mapped buffer handed out in pieces.
struct Ring {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    ring: UploadRing,
    /// The buffer's GPU virtual address.
    address: u64,
}

// SAFETY: `mapped` is the CPU mapping of `buffer`, which the ring owns and
// keeps mapped while it lives; it is only touched under the resolver's
// lock.
unsafe impl Send for Ring {}

impl Ring {
    /// A ring of `bytes` on a heap of `props`, in `state`, mapped for its
    /// life.
    fn new(
        device: &ID3D12Device,
        props: &D3D12_HEAP_PROPERTIES,
        mut desc: D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        what: &str,
    ) -> Result<Ring, String> {
        let ring = UploadRing::new(desc.Width)?;
        desc.Width = ring.capacity();
        let buffer = committed_on(device, props, &desc, state, None)
            .map_err(|e| format!("the {what} ring: {e}"))?;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: a buffer on a CPU-visible heap maps for its life; the out
        // pointer is to a local.
        unsafe { buffer.Map(0, None, Some(&mut mapped)) }
            .map_err(|e| format!("cannot map the {what} ring: {e}"))?;
        // SAFETY: a live buffer.
        let address = unsafe { buffer.GetGPUVirtualAddress() };
        Ok(Ring {
            buffer,
            mapped: mapped.cast(),
            ring,
            address,
        })
    }

    /// The offset of a new piece holding `dwords`, written there, or
    /// `None` when the ring is full.
    fn write(&mut self, dwords: &[u32]) -> Option<u64> {
        let bytes = dwords.len() as u64 * DWORD_BYTES;
        let at = self.ring.alloc(bytes).ok()?;
        // SAFETY: the ring handed out `bytes` from `at`, inside the mapped
        // buffer, and no list in flight reads them (`ran` frees a piece only once
        // its list is settled, and the next execute settles the last first).
        unsafe {
            std::ptr::copy_nonoverlapping(
                dwords.as_ptr(),
                self.mapped.add(at as usize).cast::<u32>(),
                dwords.len(),
            );
        }
        Some(at)
    }

    /// The `dwords` dwords at `at`, as the GPU left them.
    fn read(&self, at: u64, dwords: usize) -> Vec<u32> {
        // SAFETY: a piece the ring handed out, inside the mapped buffer,
        // and the list that wrote it has run.
        unsafe { std::slice::from_raw_parts(self.mapped.add(at as usize).cast(), dwords).to_vec() }
    }

    /// Frees every piece: the GPU has run the list that read them.
    fn free(&mut self, execute: u64) {
        self.ring.close(execute);
        self.ring.retire(execute);
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: mapped in `new`.
        unsafe { self.buffer.Unmap(0, None) };
    }
}

impl DrawResolver {
    /// A resolver on `gpu` making the pipelines of the `listed`
    /// descriptions from `descriptions` into `draws`, reading the regions
    /// `held` maps.
    pub(crate) fn new(
        gpu: Arc<GpuContext>,
        descriptions: Arc<dyn Descriptions>,
        listed: BTreeSet<usize>,
        draws: Arc<Mutex<DrawPipelines>>,
        held: Arc<SharedHeld>,
    ) -> Result<DrawResolver, String> {
        let device = gpu.device().clone();
        let upload = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let launch_ring = |bytes, what| {
            let state = D3D12_RESOURCE_STATE_GENERIC_READ;
            Ring::new(&device, &upload, buffer_desc(bytes), state, what)
        };
        let launch = launch_ring(LAUNCH_RING_BYTES, "launch")?;
        let compute_launch = launch_ring(COMPUTE_LAUNCH_RING_BYTES, "compute launch")?;
        // The CPU zeroes and reads it, the GPU writes it as a UAV: no copy
        // and no barrier.
        let write_back = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut stops = buffer_desc(STOP_RING_BYTES);
        stops.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let stops = Ring::new(
            &device,
            &write_back,
            stops,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "stop",
        )?;
        // A table spans its root signature's ranges, inside the heap also
        // where it is the last and shorter.
        let images = shader_visible_heap(
            &device,
            (IMAGE_VIEWS + DRAWS_TABLE_VIEWS + VIEWS_PAST) as u32,
        )?;
        // SAFETY: a live device.
        let image_step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        let loaded = LoadedTextures::new(gpu, held.clone(), STAGING_BYTES, HELD_BYTES_MOST)?;
        Ok(DrawResolver {
            device,
            descriptions,
            listed,
            draws,
            held,
            images,
            image_step,
            inner: Mutex::new(Inner {
                textures: HashMap::new(),
                kept: HashMap::new(),
                owed: Vec::new(),
                shown: None,
                draw_regions: StageTime::default(),
                t_sharps: StageTime::default(),
                views: HashMap::new(),
                launch,
                compute_launch,
                stops,
                pending: Vec::new(),
                pending_at: HashMap::new(),
                readbacks: Vec::new(),
                summaries: Vec::new(),
                heap_reads: Vec::new(),
                executes: 0,
                logged: HashSet::new(),
                said: SaidOnce::default(),
                fill: false,
                refuse_unheld: false,
                unguarded: false,
                no_heap_records: false,
                heap_reads_timed: (0, 0, Duration::ZERO, Duration::ZERO),
                heap_opens_refused: RefusedOpens::default(),
                read_opens_refused: RefusedOpens::default(),
                learned: LearnedCommits::new(),
                no_learned: false,
                learned_counts: LearnedCounts::default(),
                learned_logged: 0,
                draws_learned: LearnedCounts::default(),
                draws_learned_logged: 0,
                draws_table: None,
                draws_spans: None,
                learned_unreported: 0,
                filled: HashSet::new(),
                written: HashSet::new(),
                image_views: 0,
                draws_views: 0,
                probes_left: 0,
                probed: 0,
                probed_descriptions: HashSet::new(),
                last_image: None,
                waves: None,
                retired: Vec::new(),
            }),
            viewed: Mutex::default(),
            loaded: Mutex::new(loaded),
        })
    }

    /// Fills each placeholder render target with [`replay::PLACEHOLDER_FILL`]
    /// before the first draw made on it in each execute
    /// (`ANACONDA_PLACEHOLDER_FILL`), so
    /// a capture shows which pixels the draws wrote. Only a placeholder
    /// draw's target is filled, so what it changes is already counted
    /// `Hatch::PlaceholderTexture`.
    pub fn fill_placeholders(&self) {
        self.inner.lock().unwrap().fill = true;
    }

    /// Refuses a compute dispatch as `Memory` when a slot its program names
    /// holds a buffer in no held commit, as before docs/shader-draw-form.md
    /// §12.4 step 48 (`ANACONDA_UNHELD_SLOT_REFUSED`), to compare against.
    pub fn refuse_unheld_slots(&self) {
        self.inner.lock().unwrap().refuse_unheld = true;
    }

    /// Makes a mesh draw whose targets are the signature every device loss
    /// followed, as before docs/shader-draw-form.md §12.4 step 64
    /// (`ANACONDA_MESH_FAULT_GUARD=0`), to compare against and to read the
    /// device's fault lines: expect the device to be lost.
    pub fn unguard_mesh_faults(&self) {
        self.inner.lock().unwrap().unguarded = true;
    }

    /// Keeps the compile queue's two mesh tiers of
    /// docs/shader-draw-form.md §12.4 step 51 above urgent
    /// (`ANACONDA_MESH_TIERS`); without this call both are stored as urgent.
    pub fn mesh_tiers(&self) {
        self.draws.lock().unwrap().mesh_tiers();
    }

    /// Leaves a wide compute entry's job in its program's tier, as before
    /// docs/shader-draw-form.md §12.4 step 56
    /// (`ANACONDA_WIDE_ENTRY_NOT_FIRST`), to compare against.
    pub fn wide_entry_not_first(&self) {
        self.draws.lock().unwrap().wide_entry_not_first();
    }

    /// Gives a compute dispatch no region for the buffer a view heap
    /// record at a root constant's index names, as before
    /// docs/shader-draw-form.md §12.4 step 52
    /// (`ANACONDA_HEAP_RECORDS_NOT_GIVEN`), to compare against.
    pub fn give_no_heap_record_regions(&self) {
        self.inner.lock().unwrap().no_heap_records = true;
    }

    /// Gives a compute dispatch or a draw no commit learned from an earlier
    /// stop, as a region or in its table, as before docs/shader-draw-form.md
    /// §12.4 step 56 (`ANACONDA_LEARNED_REGIONS_NOT_GIVEN`), to compare
    /// against; the entries still report the address and the lines still say
    /// it.
    pub fn give_no_learned_regions(&self) {
        self.inner.lock().unwrap().no_learned = true;
    }

    /// Probes the first made draw of each of the first `count` descriptions (`ANACONDA_DRAW_PROBE`):
    /// [`Resolve::probe`].
    pub fn probe_draws(&self, count: u64) {
        self.inner.lock().unwrap().probes_left = count;
    }

    /// The host texture made for the title's target resource `resource`,
    /// of any description or view kind, if one was made.
    pub fn host_target(&self, resource: u64) -> Option<ID3D12Resource> {
        let inner = self.inner.lock().unwrap();
        let mut made = inner.textures.iter().filter(|((r, ..), _)| *r == resource);
        made.find_map(|(_, texture)| texture.clone())
    }

    /// The texture of the frame's shown target and the legacy state its
    /// first subresource is in, if a draw has named one: see
    /// [`Inner::shown`].
    pub fn shown(&self) -> Option<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let inner = self.inner.lock().unwrap();
        let key = inner.shown?;
        inner.texture_in(key, 0)
    }

    /// The times draws were given their lists of regions, or refused by
    /// them, without waiting: `None` while the resolver is at work.
    pub fn draw_regions(&self) -> Option<StageTime> {
        if_free(&self.inner, |inner| inner.draw_regions)
    }

    /// The times a T# was found and read, or refused, without waiting, as
    /// [`DrawResolver::draw_regions`].
    pub fn t_sharps(&self) -> Option<StageTime> {
        if_free(&self.inner, |inner| inner.t_sharps)
    }

    /// What compute programs learned from their stops and dispatches were
    /// given for it, without waiting, as [`DrawResolver::draw_regions`].
    pub fn learned_counts(&self) -> Option<LearnedCounts> {
        if_free(&self.inner, |inner| inner.learned_counts)
    }

    /// The same of draws and the tables they share.
    pub fn draws_learned_counts(&self) -> Option<LearnedCounts> {
        if_free(&self.inner, |inner| inner.draws_learned)
    }

    /// The descriptor of `target`'s view, made with its texture at first
    /// use.
    fn view(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let mut inner = self.inner.lock().unwrap();
        let key = texture_key(target);
        let by = "bound or cleared";
        self.viewed.lock().unwrap().stands(target.address, key, by);
        if let Some(view) = inner.views.get(&(key, target.view)) {
            return view.as_ref().map(|(_, handle)| *handle);
        }
        let unordered = target.allows_unordered_access();
        let used = target_state(target.view.kind);
        let parts = target.parts(None).into_iter().flat_map(Parts::numbers);
        let parts: Vec<_> = parts.collect();
        let texture = inner.texture_for(&self.device, key, unordered, (used, &parts));
        let view = texture.and_then(|texture| {
            let made = view(&self.device, &texture, &target.view);
            inner.logged_ok(made)
        });
        inner.views.insert((key, target.view), view.clone());
        view.map(|(_, handle)| handle)
    }

    /// The `N` dwords at title address `at` and the committed region
    /// `(base, len)` that holds them, or why they are not read: `at` off a
    /// dword, no region holds them all, or not every page is readable. Read without the
    /// title's ordering, so a value may be torn or stale.
    fn title_dwords<const N: usize>(&self, at: u64) -> Result<((u64, u64), [u32; N]), String> {
        let (region, dwords) = self.title_words(at, N)?;
        let dwords = dwords.try_into().expect("N dwords read");
        Ok((region, dwords))
    }

    /// [`DrawResolver::title_dwords`] of `count` dwords.
    fn title_words(&self, at: u64, count: usize) -> Result<((u64, u64), Vec<u32>), String> {
        let region = self.title_readable(at, count)?;
        // SAFETY: `title_readable` checked every page of the dwords.
        let dwords = (0..count)
            .map(|n| unsafe { (at as *const u32).add(n).read_volatile() })
            .collect();
        Ok((region, dwords))
    }

    /// The held region of title memory whose `count` dwords at `at` are
    /// all readable pages, or why not. Inside a title allocation the title
    /// keeps while it binds tables in it, they may then be read.
    fn title_readable(&self, at: u64, count: usize) -> Result<(u64, u64), String> {
        let bytes = count as u64 * DWORD_BYTES;
        if at % DWORD_BYTES != 0 {
            // A `u32` read off its alignment is undefined behaviour.
            return Err(format!("{at:#x} is not dword-aligned"));
        }
        let (region, home) = {
            let held = self.held.lock().unwrap();
            (held.region_of(at), held.home_counts_at(at))
        };
        let region = region.filter(|&(base, len)| at + bytes <= base + len);
        match region {
            None => Err(format!("no committed region holds all {bytes} bytes")),
            // A home is committed for its life: no query needed.
            Some(_) if home.is_none() && !title_memory::readable(at, bytes) => {
                Err(format!("not all {bytes} bytes are readable pages"))
            }
            Some(region) => {
                // The caller reads them now: uncached in an upload home.
                if let Some(home) = home {
                    home.read(bytes);
                }
                Ok(region)
            }
        }
    }

    /// What a program of `what` is given for each image of `uses`, in order:
    /// what the T# holds that its waves load there, by their launch `sgprs`
    /// and memory `regions`, with how many of the first of them answer a
    /// 32-bit address. It reads one in the legacy state `read`. One
    /// not given, logged the first time, stops only the lanes that reach it.
    fn images(
        &self,
        what: Subject,
        uses: &[ImageUse],
        sgprs: &[(u8, u32)],
        (regions, low): ([&[Region]; 2], usize),
        read: u32,
    ) -> Vec<Option<GivenImage>> {
        let given = |image: &ImageUse| {
            let started = Instant::now();
            let t_sharp = self.t_sharp(&image.site, sgprs, regions, low);
            let took = started.elapsed();
            self.inner.lock().unwrap().t_sharps.add(took);
            let (at, words) = t_sharp?;
            let used = if image.stored {
                STATE_UNORDERED_ACCESS
            } else {
                read
            };
            let levels = [image.sampled, image.levels];
            let used = (used, levels, image.shape, image.texels);
            let named = self.image_named(&mut self.inner.lock().unwrap(), at, words, used);
            self.with_levels_loaded(at, named?)
        };
        let said = |image: &ImageUse, why: String| {
            let key = Said::ImageNotGiven(what, image.clone());
            if self.inner.lock().unwrap().said.first_time(key) {
                eprintln!("[graphics] resolve: {what}: {image:?} not given: {why}");
            }
        };
        let images: Vec<_> = uses
            .iter()
            .map(|image| given(image).map_err(|why| said(image, why)).ok())
            .collect();
        for image in texels_read(uses, &images) {
            if let Some(line) = self.inner.lock().unwrap().doubt_line(image) {
                eprintln!("[graphics] resolve: {line}");
            }
        }
        images
    }

    /// The title address of the T# at `site` and its words, read there, for a
    /// wave launched with `sgprs` and given `regions`, its own and then its
    /// learned commits, as [`DrawResolver::images`] says, or why there are
    /// none.
    // shortcut: a load two T#s of a draw share is read for each; keep a
    // draw's dwords once the `T#s` time on the measure line asks for it.
    fn t_sharp(
        &self,
        site: &ImageSite,
        sgprs: &[(u8, u32)],
        regions: [&[Region]; 2],
        low: usize,
    ) -> Result<(u64, [u32; T_DWORDS]), String> {
        let spans = regions
            .into_iter()
            .flatten()
            .map(|region| (region.base, u64::from(region.dwords) * DWORD_BYTES));
        let read = |at, count| self.title_words(at, count).map(|(_, dwords)| dwords);
        let at = image_address(sgprs, site, spans, low, read)?;
        let (_, words) = self
            .title_dwords(at)
            .map_err(|why| format!("the T# at {at:#x}: {why}"))?;
        Ok((at, words))
    }

    /// The image the T# `words`, read at `at`, names, or why a shader that uses
    /// it in the legacy state `used`, as an image of `shape` and of `texels`,
    /// cannot; `by_sample` and `any_level` are its `sampled` and `any_level`.
    /// The texture last bound, cleared, stored to, copied onto or put in
    /// unordered access at the T#'s address comes first; where there is none
    /// or the T# is not one of it, what the newest texture view the title
    /// made there is of. That view comes first for a read where it is of the
    /// address itself and newer; a store names a resource, never such a view.
    /// A store makes its texture. One of a view at an address is not
    /// loaded yet ([`DrawResolver::with_levels_loaded`]). A view of no
    /// resource is given whatever lies at address 0, and no sample of it
    /// assumes a footprint, as each texel it may read is 0.
    // shortcut: a view counts from the call that made it, not from its
    // place in the title's lists, so an older resource's T# still to be
    // replayed finds the newer one; note views in list order once a run
    // refuses such a T#.
    fn image_named(
        &self,
        inner: &mut Inner,
        at: u64,
        words: [u32; T_DWORDS],
        (used, [by_sample, any_level], shape, texels): (u32, [bool; 2], Shape, Texels),
    ) -> Result<GivenImage, String> {
        let named = image_base(words);
        let refused = |why: &dyn Display| format!("the T# at {at:#x} for {named:#x}: {why}");
        // The program declares a texture of its own shape, and a view of
        // another is none of it.
        let of_shape = |of: Shape| match of == shape {
            true => Ok(()),
            false => Err(refused(&format_args!(
                "the T# is of shape {of:?}, and the shader's image of shape {shape:?}"
            ))),
        };
        if let Some(of) = null_shape(words) {
            of_shape(of)?;
            return Ok(GivenImage {
                words,
                key: None,
                view: null_view(shape),
                sampled: false,
                any_level,
                texture: None,
                views: None,
                doubted: None,
            });
        }
        let stores = used == STATE_UNORDERED_ACCESS;
        let view = if stores { stored } else { sampled };
        let view_of = |key: Option<TextureKey>| {
            key.map(|key| view(words, named, &key.1, texels).map(|view| (key, view)))
        };
        let (standing, newest) = {
            let viewed = self.viewed.lock().unwrap();
            let standing = viewed.by_address.get(&named).copied();
            (standing, viewed.newest.get(&named).copied())
        };
        let mut keys = [
            standing.map(|standing| standing.key),
            newest.as_ref().map(viewed_key),
        ];
        let viewed_since = standing.is_some_and(|standing| standing.viewed_since);
        if !stores && viewed_since && newest.is_some_and(|viewed| viewed.at_address()) {
            keys.reverse();
        }
        let (key, view) = match view_of(keys[0]) {
            Some(Ok(first)) => first,
            refusal => match view_of(keys[1]).or(refusal) {
                Some(found) => found.map_err(|why| refused(&why))?,
                None => return Err(refused(&"the title made no view there")),
            },
        };
        of_shape(view.shape)?;
        let loaded = newest.is_some_and(|viewed| viewed.at_address() && viewed_key(&viewed) == key);
        let image = GivenImage {
            words,
            key: Some(key),
            view,
            sampled: by_sample,
            any_level,
            texture: None,
            views: None,
            doubted: standing.filter(|_| loaded || viewed_since),
        };
        if loaded {
            if stores {
                return Err(refused(
                    &"the title views memory there, no resource to store to",
                ));
            }
            let views = self.viewed.lock().unwrap().at_address.get(&named).copied();
            return Ok(GivenImage { views, ..image });
        }
        if stores {
            let viewed = self.viewed.lock().unwrap().resources.get(&key.0).copied();
            let unordered = viewed.is_some_and(|viewed| viewed.allows_unordered_access());
            // The levels stored to are not named: only where a target starts
            // turns on them, and a move owed is recorded before the store.
            inner.texture_for(&self.device, key, unordered, (used, &[]));
        }
        let texture = match inner.textures.get(&key) {
            None if !stores => None,
            None | Some(None) => return Err(refused(&"no host texture could be made")),
            Some(texture) => {
                let mut levels = image.levels(view.levels);
                let wrong = levels.find_map(|level| {
                    let state = inner.state_of(level);
                    let right = state.is_some_and(|state| state & used == used);
                    (!right).then_some((level, state))
                });
                if let Some(((_, mip, slice), state)) = wrong {
                    let state = state.map_or("not known".into(), |state| format!("{state:#x}"));
                    return Err(refused(&format_args!(
                        "its texture is in state {state} at mip level {mip} of slice {slice}, and the shader needs {used:#x}"
                    )));
                }
                texture.clone()
            }
        };
        Ok(GivenImage { texture, ..image })
    }

    /// `image`, of the T# read at `at`, with its texture loaded from title
    /// memory where the title views it at an address, or why it cannot be.
    fn with_levels_loaded(&self, at: u64, image: GivenImage) -> Result<GivenImage, String> {
        let (Some(views), Some((_, desc, _))) = (image.views, image.key) else {
            return Ok(image);
        };
        let address = image_base(image.words);
        let view = &image.view;
        let slices = [view.first_slice, view.slices];
        let levels = (desc, [view.mip, view.levels], slices);
        let texture = self.loaded.lock().unwrap().levels(address, levels, views);
        let texture =
            texture.map_err(|why| format!("the T# at {at:#x} for {address:#x}: {why}"))?;
        Ok(GivenImage {
            texture: Some(texture),
            ..image
        })
    }

    /// The table of `images`, one for each of `uses` in order, in the image
    /// heap until the next [`Resolve::ran`]: the GPU handle to bind it by,
    /// or `None` for a program that names none. One not given gets a null
    /// view of the shape its use has, which no lane reads.
    // shortcut: every draw makes its views anew; keep each in a heap of its
    // own and copy it here once a run shows the calls cost a frame.
    fn image_table(
        &self,
        inner: &mut Inner,
        what: Subject,
        uses: &[ImageUse],
        images: &[Option<GivenImage>],
    ) -> Result<Option<u64>, Unresolved> {
        if uses.is_empty() {
            return Ok(None);
        }
        let views = match uses.iter().any(|image| image.stored) {
            true => TABLE_VIEWS,
            false => uses.len(),
        };
        let first = inner.views_taken(what, views)?;
        for (n, stored, texture, view) in table_views(uses, images) {
            let handle = self.view_at(first + n);
            // SAFETY: the texture, the description and the heap slot outlive
            // the call; `sampled` and `stored` took only a format the
            // texture's family views, a shape it has, and levels and slices
            // inside it, and one stored to is in unordered access, which it
            // then allows.
            unsafe {
                if stored {
                    let desc = stored_desc(&view);
                    (self.device).CreateUnorderedAccessView(texture, None, Some(&desc), handle);
                } else {
                    let desc = read_desc(&view);
                    (self.device).CreateShaderResourceView(texture, Some(&desc), handle);
                }
            }
        }
        Ok(Some(self.table_at(first)))
    }

    /// Where view `n` of the image heap is written.
    fn view_at(&self, n: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live heap.
        let start = unsafe { self.images.GetCPUDescriptorHandleForHeapStart() };
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + n * self.image_step,
        }
    }

    /// The GPU handle of a table from view `first` of the image heap on.
    fn table_at(&self, first: usize) -> u64 {
        // SAFETY: a live heap.
        let start = unsafe { self.images.GetGPUDescriptorHandleForHeapStart() };
        start.ptr + (first * self.image_step) as u64
    }

    /// The table learned commits are read through, from view `first` of the
    /// image heap on: a raw view of the base and bytes of each of `views`,
    /// which lie in its commit, in order, by its GPU handle. With none it
    /// still gives a handle, as the root signature declares the table.
    // shortcut: every dispatch makes its views anew; keep a program's for
    // the execute once a run's `tables` time asks for it.
    fn commit_table(&self, first: usize, views: &[(&Opened, (u64, u64))]) -> u64 {
        for (n, &(commit, span)) in views.iter().enumerate() {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: commit.offset(span.0) / DWORD_BYTES,
                        NumElements: commit_region(span).dwords,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let handle = self.view_at(first + n);
            // SAFETY: the buffer, the description and the heap slot outlive
            // the call; the commit lies inside the buffer from `at`, which
            // is a multiple of the 64 KiB a buffer or a pool page is placed
            // at, so of a raw view's 16 bytes, and so does a view's start in
            // it.
            unsafe { (self.device).CreateShaderResourceView(&commit.buffer, Some(&desc), handle) };
        }
        self.table_at(first)
    }

    /// The learned `commits` `what`'s dispatch, given the regions `given`,
    /// reads through its table ([`learned_table`]), each opened for reading
    /// as a draw's regions are. One that shares a pool page with a region
    /// given, or that does not open, is left out and said once: a wave that
    /// loads from it stops. The execute holds the replay lock, which the
    /// free of any held commit takes, so none of them changes from its
    /// lookup to the GPU's read but as a region given may.
    fn learned_opened(
        &self,
        what: Subject,
        commits: Vec<HeldCommit>,
        given: &[GivenRegion<WritableRegion>],
    ) -> Vec<Opened> {
        let regions: Vec<_> = {
            let held = self.held.lock().unwrap();
            let at = |g: &GivenRegion<WritableRegion>| held.commit_of(g.region.base);
            given.iter().filter_map(at).collect()
        };
        let table = learned_table(commits, &regions);
        for commit in table.aliased {
            let mut inner = self.inner.lock().unwrap();
            let said = inner.said.first(Said::LearnedCommit(commit.base), |key| {
                format!(
                    "{what}: {key}+{:#x} not given: a region its dispatch may write lies over the same pool pages {:?}",
                    commit.len, commit.pages
                )
            });
            if let Some(line) = said {
                eprintln!("[graphics] resolve: {line}");
            }
        }
        let commits = table.commits.iter();
        commits.filter_map(|c| self.learned_commit(c)).collect()
    }

    /// A learned commit opened for reading; `None`, said once, for one that
    /// does not open.
    fn learned_commit(&self, commit: &HeldCommit) -> Option<Opened> {
        let open = || self.read_opened(commit.base);
        self.walked_region(
            commit.base,
            |i| &mut i.read_opens_refused,
            Said::LearnedCommit,
            open,
        )
        .ok()
    }

    /// The held commits that stops of draws named, for the entries of `what`
    /// that learn (docs/shader-draw-form.md §12.4 step 134): one table for
    /// the draws of an execute, whatever regions each is given, as draws
    /// write no region but the one they store to, whose reads
    /// beside the store `Hatch::DrawStoreAssumed` counts. Made again once a
    /// twin was let go of: work recorded since writes the title's memory under
    /// it, where later draws must read. Takes the held lock, then `inner`,
    /// never both.
    fn draws_table(&self, what: Subject) -> Result<DrawsTable, Unresolved> {
        // Before any commit opens, so a twin let go of meanwhile has the next
        // draw make it again.
        let twins_let_go = self.held.lock().unwrap().twins_let_go();
        let learned = {
            let inner = self.inner.lock().unwrap();
            let made = inner.draws_table.as_ref();
            if let Some(table) = made.filter(|table| table.twins_let_go == twins_let_go) {
                return Ok(table.clone());
            }
            inner.learned_by(Learner::Draws)
        };
        let started = Instant::now();
        let (commits, forgotten) = {
            let held = self.held.lock().unwrap();
            held_commits(&learned, |at| held.commit_of(at))
        };
        let opened: Vec<_> = (commits.iter())
            .filter_map(|commit| self.learned_commit(commit))
            .collect();
        let spans: Vec<_> = opened.iter().map(Opened::span).collect();
        let mut inner = self.inner.lock().unwrap();
        for base in forgotten {
            inner.learned.forget(Learner::Draws, base);
        }
        // With no room left a table leaves commits out and refuses no draw:
        // most draws reach none of them.
        let room = DRAWS_TABLE_VIEWS - inner.draws_views;
        let DrawsViews { views, left_out } = draws_views(&spans, DRAWS_LEARNED.min(room));
        let of: Vec<_> = views.iter().map(|&(n, span)| (&opened[n], span)).collect();
        let table = self.commit_table(IMAGE_VIEWS + inner.draws_views, &of);
        inner.draws_views += of.len();
        let spans: Arc<[_]> = views.iter().map(|&(_, span)| span).collect();
        let headers: Arc<[_]> = spans.iter().map(|&span| commit_region(span)).collect();
        let at = inner
            .launch
            .write(&learned_list(&headers, DRAWS_LEARNED))
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::LaunchRing))?;
        let list = inner.launch.address + at;
        let commit_at = |(commit, _): &(&Opened, _)| commit.gpu_address(commit.base);
        let mut read: Vec<_> = of.iter().map(commit_at).collect();
        // Once a commit of several views.
        read.dedup();
        let counts = &mut inner.draws_learned;
        counts.left_out += (commits.len() - opened.len() + left_out) as u64;
        if !views.is_empty() {
            counts.table(views.len(), started.elapsed(), Duration::ZERO);
        }
        let read = read.into();
        let made = DrawsTable {
            bound: DrawsLearned { table, list, read },
            headers,
            spans,
            twins_let_go,
        };
        inner.draws_table = Some(made.clone());
        Ok(made)
    }

    /// Logs, once per description, each table `draw` binds: the committed
    /// region that holds its handle, and the first [`TABLE_LOGGED_DWORDS`]
    /// there (design scalar-loads.md R3 c: who writes the heap, in which
    /// format, and whether it can be read in place). Read without the
    /// title's ordering, so a value may be torn or stale: evidence only,
    /// never a draw's input.
    fn log_tables(&self, draw: &Bindings) {
        if draw.tables.is_empty()
            || !self
                .inner
                .lock()
                .unwrap()
                .logged
                .insert(format!("tables {}", draw.description))
        {
            return;
        }
        for (&parameter, &handle) in &draw.tables {
            let line = match self.title_dwords::<TABLE_LOGGED_DWORDS>(handle) {
                Err(why) => why,
                Ok(((base, len), dwords)) => {
                    format!("in the region {base:#x}+{len:#x}, dwords {dwords:08x?}")
                }
            };
            eprintln!(
                "[graphics] resolve: description {}: root table {parameter} at {handle:#x}: {line} (read unordered, evidence only)",
                draw.description
            );
        }
    }
}

impl DrawResolver {
    /// Logs, once a description, why its draw made with a pipeline of
    /// `facts` is dropped for its fetch ([`fetch_buffers`]): both input
    /// layouts when its pipeline's plan is not its entries', else the
    /// vertex-0 lines, which say why a buffer was not read.
    fn log_fetch_refused(&self, facts: &DrawFacts, draw: &Draw) {
        let description = draw.description;
        // Keyed on the description alone, so a second pipeline layout of
        // it logs nothing more.
        let first = match draw.plan_changed {
            Some(_) => format!("layout changed {description}"),
            None => format!("fetch refused {description}"),
        };
        if !self.inner.lock().unwrap().logged.insert(first) {
            return;
        }
        let lines = match draw.plan_changed {
            Some(PlanChanged { entries, pipeline }) => vec![format!(
                "description {description}: layout changed: entries planned with input layout {}, the pipeline's {}",
                layout_number(entries),
                layout_number(pipeline)
            )],
            None => self.vertices_said(facts, draw),
        };
        let mut inner = self.inner.lock().unwrap();
        for line in lines {
            inner.log_once(line);
        }
    }

    /// Logs, once a description, that a draw of `description` was refused
    /// `Memory` because its memory `address`, taken from where `from`
    /// finds, lies in no held commit, with what title memory holds there;
    /// built, `from` included, only the first time.
    fn no_region_once(&self, description: usize, from: impl FnOnce() -> MemoryFrom, address: u64) {
        if !self
            .inner
            .lock()
            .unwrap()
            .said
            .first_time(Said::NoRegion(description))
        {
            return;
        }
        let unheld = if address == 0 {
            Unheld::Null
        } else if title_memory::readable(address, 1) {
            Unheld::NoGraphicsCommit
        } else {
            Unheld::NotCommitted
        };
        let line = no_region_line(description, from(), address, unheld);
        eprintln!("[graphics] resolve: {line}");
    }

    /// Logs a dispatch or mesh draw of `subject` refused `Memory` for
    /// `why`, the first time it is refused for that reason.
    fn memory_refused_once(&self, subject: Subject, why: RegionRefusal) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(line) = inner.said.memory_refused(subject, why) {
            eprintln!("[graphics] resolve: {line}");
        }
    }

    /// Logs, the first time a dumped compute program's dispatch is taken,
    /// made or refused, what its tables want (docs/shader-draw-form.md
    /// §12.4 step 41): each named slot's dwords and the held commit of its
    /// buffer, the regions its tables, view heap and named buffers want
    /// folded with no cap, and each table's and the heap's commit, opening
    /// nothing. Evidence only: whether more regions are needed.
    fn tables_wanted_once(
        &self,
        program: usize,
        facts: &ComputeFacts,
        dispatch: &ComputeDispatch<'_>,
    ) {
        if !self
            .inner
            .lock()
            .unwrap()
            .said
            .first_time(Said::TablesWanted(program))
        {
            return;
        }
        let non_buffer = facts.surveyed.get().map_or(&[][..], Vec::as_slice);
        let wanted = wanted_addresses(&facts.launch, &facts.table_slots, non_buffer, dispatch);
        // The lookups take the held lock only; the lines go out after it.
        let lines = {
            let held = self.held.lock().unwrap();
            let region_of = |at| held.region_of(at);
            let slots = named_slots_line(&facts.table_slots, non_buffer, dispatch, region_of);
            let regions = regions_wanted_line(&regions_wanted(&wanted, region_of));
            let arenas: Vec<_> = wanted
                .iter()
                .filter(|(what, ..)| !matches!(what, WantedFor::Slot(..)))
                .map(|&(what, at, _)| format!("{what} at {at:#x} {}", arena_said(&held, at)))
                .collect();
            let straddling = straddling_line(&wanted, region_of);
            [
                Some(slots),
                Some(regions),
                Some(format!("commits of its tables [{}]", arenas.join("; "))),
                straddling,
            ]
        };
        for line in lines.into_iter().flatten() {
            eprintln!("[graphics] resolve: compute program {program}: {line} (evidence)");
        }
    }

    /// Logs, after the first made draw of a description or dispatch of a
    /// dumped compute program, `what`, whose launch names the view `heap`,
    /// the heap records its root `constants` may
    /// index ([`heap_records`]): each one's raw dwords and whether the host
    /// wrote it (docs/shader-draw-form.md §12.4 steps 49 and 104). Read
    /// unordered with the
    /// title, evidence only. Takes the held lock, so not under `inner`.
    fn log_heap_records(&self, what: Subject, heap: ViewHeap, constants: &BTreeMap<u32, Vec<u32>>) {
        let records = heap.bytes / DESCRIPTOR_BYTES as u64;
        let (indexes, more) = heap_records(constants, records);
        let said: Vec<_> = indexes
            .iter()
            .map(|index| {
                let at = heap.start + u64::from(index.record) * DESCRIPTOR_BYTES as u64;
                match self.title_dwords::<HEAP_RECORD_DWORDS>(at) {
                    Ok((_, dwords)) => heap_record_said(index, &dwords),
                    Err(why) => format!("record {} not read: {why}", index.record),
                }
            })
            .collect();
        eprintln!(
            "[graphics] resolve: {what}: first made: view heap {} records by root constant: [{}], {more} more not read (evidence)",
            heap_span(heap),
            said.join("; ")
        );
    }

    /// The buffers the view `heap`'s records at `indexes` name, each read
    /// once (docs/shader-draw-form.md §12.4 step 52), and each record not
    /// taken, said only when a line is due. Only a host's record exactly
    /// is taken: a V# the title wrote there is not, as no record says
    /// whether a view creation the host did not serve last named it. Read
    /// unordered with the title: a torn record is not exact, or names a
    /// buffer the wave does not use. Takes the held lock, so not under
    /// `inner`.
    fn heap_buffers(
        &self,
        heap: ViewHeap,
        indexes: &[HeapIndex],
    ) -> (Vec<HeapBuffer>, Vec<NotTaken>) {
        let mut buffers = Vec::new();
        let mut not_taken = Vec::new();
        for &index in indexes {
            let at = heap.start + u64::from(index.record) * DESCRIPTOR_BYTES as u64;
            let dwords = match self.title_dwords::<HEAP_RECORD_DWORDS>(at) {
                Ok((_, dwords)) => dwords,
                Err(why) => {
                    not_taken.push(NotTaken::NotRead(index.record, why));
                    continue;
                }
            };
            match BufferView::from_descriptor(&descriptor_bytes(dwords)) {
                Some(view) => buffers.push(HeapBuffer { index, view }),
                None => not_taken.push(NotTaken::NoHostRecord(index, dwords)),
            }
        }
        (buffers, not_taken)
    }

    /// [`DrawResolver::writable_region`] for a heap record's walk
    /// (docs/shader-draw-form.md §12.4 step 52), and for the region a draw
    /// stores to (step 130).
    fn heap_record_region(&self, at: u64) -> Result<WritableRegion, RegionRefusal> {
        let open = || self.writable_region(at);
        self.walked_region(
            at,
            |i| &mut i.heap_opens_refused,
            Said::HeapRecordCommit,
            open,
        )
    }

    /// The region `open` gives at `at`, for a walk over a buffer's span: a
    /// held commit that could not be given is skipped for a while
    /// (`refused`), as each try checks every page of its allocation, and
    /// why is said once a commit, keyed by `key`. Takes the held lock,
    /// then `inner`, never both.
    fn walked_region<R>(
        &self,
        at: u64,
        refused: fn(&mut Inner) -> &mut RefusedOpens,
        key: fn(u64) -> Said,
        open: impl FnOnce() -> Result<R, RegionRefusal>,
    ) -> Result<R, RegionRefusal> {
        let (commit, committed) = {
            let held = self.held.lock().unwrap();
            let commit = held.region_of(at).ok_or(RegionRefusal::NotHeld(at))?;
            (commit, held.last_committed(commit.0))
        };
        if !refused(&mut self.inner.lock().unwrap()).try_now(commit, committed) {
            return Err(RegionRefusal::NotOpened(format!(
                "the commit {:#x}+{:#x} did not open before and is skipped for a while",
                commit.0, commit.1
            )));
        }
        open().inspect_err(|why| {
            let mut inner = self.inner.lock().unwrap();
            refused(&mut inner).failed(commit, committed);
            let said = inner.said.first(key(commit.0), |key| {
                format!(
                    "{key}+{:#x} not given: {why}; skipped for its next {SKIPPED_TRIES} tries",
                    commit.1
                )
            });
            if let Some(line) = said {
                eprintln!("[graphics] resolve: {line}");
            }
        })
    }

    /// Adds one made dispatch's heap record work, `records` read in
    /// `read` and their spans walked in `walked`, to the first
    /// [`HEAP_READS_TIMED`]'s in `timed`, and says their total once they
    /// are all in.
    fn time_heap_reads(
        timed: &mut (u64, u64, Duration, Duration),
        records: usize,
        read: Duration,
        walked: Duration,
    ) {
        let (dispatches, records_read, read_total, walk_total) = timed;
        if *dispatches == HEAP_READS_TIMED {
            return;
        }
        *dispatches += 1;
        *records_read += records as u64;
        *read_total += read;
        *walk_total += walked;
        if *dispatches == HEAP_READS_TIMED {
            eprintln!(
                "[graphics] resolve: heap records: {HEAP_READS_TIMED} made dispatches read {records_read} records in {} us and walked their spans in {} us",
                read_total.as_micros(),
                walk_total.as_micros()
            );
        }
    }

    /// Logs the summary of the buffer of `bytes` at `address`, up to
    /// [`SUMMARY_BYTES_MAX`] from its start, read as records of `record`
    /// bytes ([`BufferSummary`]), with how long the read took: one dword at
    /// a time, so no copy of the buffer is held. Takes the held lock, so
    /// not under `inner`.
    fn log_summary(&self, head: &str, address: u64, bytes: u64, record: usize) {
        let read = bytes.min(SUMMARY_BYTES_MAX);
        let whole = if read < bytes {
            format!("its first {read:#x} of {bytes:#x} bytes")
        } else {
            format!("its {bytes:#x} bytes")
        };
        let count = (read / DWORD_BYTES) as usize;
        let started = Instant::now();
        let line = match self.title_readable(address, count) {
            Ok(_) => {
                // SAFETY: `title_readable` checked every page of the dwords.
                let dwords =
                    (0..count).map(|n| unsafe { (address as *const u32).add(n).read_volatile() });
                let summary = BufferSummary::of(dwords, record);
                format!(
                    "{head}: {whole}: {summary} (read in {} us)",
                    started.elapsed().as_micros()
                )
            }
            Err(why) => format!("{head}: {whole} not read: {why}"),
        };
        eprintln!("[graphics] resolve: {line}");
    }

    /// The region of title memory at `address` opened for a dispatch or a
    /// draw to write, or why not: no region holds it, it cannot be opened, it
    /// is placed without unordered access, or it is over 4 GiB.
    fn writable_region(&self, address: u64) -> Result<WritableRegion, RegionRefusal> {
        let opened = self
            .held
            .opened_at(&self.device, address, Use::Write)
            .map_err(RegionRefusal::NotOpened)?
            .ok_or(RegionRefusal::NotHeld(address))?;
        // What writes binds the whole buffer from its byte 0: a region that
        // starts inside a buffer is refused, never written at a wrong place.
        if opened.at != 0 {
            return Err(RegionRefusal::NotOpened(format!(
                "the region at {:#x} starts at byte {:#x} of its buffer, \
                 and one is written from byte 0 only",
                opened.base, opened.at
            )));
        }
        let Opened {
            buffer, base, len, ..
        } = opened;
        run_sections().access(address, 0, Access::GpuWrite);
        let span = Span { base, bytes: len };
        // The held lock is let go before the caller logs through `inner`.
        let held = self.held.lock().unwrap();
        if let Some(why) = held.writes_refused(base) {
            return Err(RegionRefusal::Unordered(span, Arc::clone(why)));
        }
        let dwords = region_dwords(len).ok_or(RegionRefusal::Over4GiB(span))?;
        Ok(WritableRegion {
            buffer,
            base,
            len,
            dwords,
        })
    }

    /// The region of title memory at `address` opened for a draw's waves
    /// to read, or why not: no region holds it, it cannot be opened, or it
    /// is over 4 GiB.
    fn read_region(&self, address: u64) -> Result<ReadRegion, RegionRefusal> {
        let opened = self.read_opened(address)?;
        let at = opened.gpu_address(opened.base);
        Ok((at, commit_region(opened.span())))
    }

    /// As [`DrawResolver::read_region`], with its buffer.
    fn read_opened(&self, address: u64) -> Result<Opened, RegionRefusal> {
        let opened = self
            .held
            .opened_at(&self.device, address, Use::Read)
            .map_err(RegionRefusal::NotOpened)?
            .ok_or(RegionRefusal::NotHeld(address))?;
        let (base, bytes) = (opened.base, opened.len);
        region_dwords(bytes).ok_or(RegionRefusal::Over4GiB(Span { base, bytes }))?;
        run_sections().access(address, 0, Access::GpuRead);
        Ok(opened)
    }

    /// The second region a draw of `description` is given (`memory1`):
    /// the GPU address of its dwords and its header, opened at the table
    /// handle `address` ([`table_address`]). `None` with no table, when
    /// the handle lies in the `first` region already, or when its region
    /// cannot be given (not open, or over 4 GiB), which is logged once a
    /// description: a
    /// draw that never reads it still draws, and one that does stops its
    /// lane at the read, counted as any stop is.
    fn second_region(
        &self,
        description: usize,
        address: Option<u64>,
        first: Region,
    ) -> Option<ReadRegion> {
        let address = address?;
        let (base, len) = read_span(&(0, first));
        if address.wrapping_sub(base) < len {
            return None;
        }
        // Said once a description, so another handle logs nothing more.
        self.read_region(address)
            .inspect_err(|why| {
                let key = Said::SecondRegion(description);
                if self.inner.lock().unwrap().said.first_time(key) {
                    eprintln!(
                        "[graphics] resolve: description {description}: second memory region at the table {address:#x} not given: {why}"
                    );
                }
            })
            .ok()
    }

    /// The memory the wide entries of `draw` are given to read
    /// (docs/shader-draw-form.md §12.4 steps 86 and 93), at most
    /// [`COMPUTE_REGIONS`] regions: its root view's (or fetched
    /// vertex buffer's) and its first
    /// table's, each of 0 dwords when it has none, then the view heap's when
    /// its `launch` names the heap and neither holds its start (step 104),
    /// then those of every
    /// table the launch names ([`table_regions`]), then those of the
    /// buffers the named `slots` hold ([`named_buffer_regions`]), the first
    /// stage's before the pixel's own: past the most regions a pixel, or
    /// its quad, stops and not a whole group. The heap's comes before any
    /// buffer's, as its SGPR holds a low half, which a large buffer commit
    /// could serve. Those of `fetched`, the vertex buffers by slot of a draw
    /// that fetches from several, and then the region the draw stores to,
    /// which `written` finds, come after those of the
    /// buffers based below 4 GiB and before every other buffer's. Refused as
    /// [`Unresolved::Memory`], said once a description and reason.
    /// Takes the held lock, then `inner`, never both.
    fn given_regions(
        &self,
        draw: &Bindings,
        launch: &Launch,
        slots: &StageSlots,
        fetched: &[(u32, VertexBuffer)],
        written: Option<Stores<'_>>,
        [root, table]: [ReadRegion; 2],
    ) -> Result<WideGiven, Unresolved> {
        let refused = |why| {
            self.memory_refused_once(Subject::Description(draw.description), why);
            Unresolved::Memory
        };
        let first = [(root, OpenedFor::RootView), (table, OpenedFor::Table)];
        let first = first.map(|(region, opened_for)| GivenRegion { region, opened_for });
        let tables = named_tables(&launch.sources, &slots.concat(), &draw.tables);
        let given = table_regions(
            first.to_vec(),
            &tables,
            named_view_heap(&launch.sources, draw.view_heap),
            COMPUTE_REGIONS,
            |at| self.read_region(at),
            read_span,
        )
        .map_err(|refusal| refused(regions_refusal(refusal, read_span)))?;
        // Read at replay, unordered with the title, as the GPU reads them.
        let read = |at, descriptors| {
            let words = self.title_words(at, descriptors * DESCRIPTOR_DWORDS);
            words.map(|(_, words)| words)
        };
        let buffers = table_buffers(slots, &tables, read).map_err(|(table, why)| {
            let why = TableRefusal::NotOpened(Box::new(RegionRefusal::NotOpened(why)));
            refused(table_refusal(table, why))
        })?;
        // Before the walk opens its region to read, as a region written has
        // no card copy to read instead ([`Use::Write`]). One given already,
        // and the index buffer's, keep theirs for this draw, so its other
        // stages read there what it held before: one of the two
        // `Hatch::DrawStoreAssumed` counts.
        let written = written.and_then(|stores| {
            let region = self.written_region(stores, &given, fetched, &buffers);
            let region = region
                .inspect_err(|why| self.written_not_given(draw.description, stores.stage, why));
            Some((stores.stage, region.ok()?))
        });
        let (low, walked) = named_buffer_regions(
            given,
            (
                fetched,
                written.as_ref().map(|(_, region)| region.base),
                &buffers,
            ),
            COMPUTE_REGIONS,
            |at| self.held.lock().unwrap().region_of(at).is_some(),
            |at| {
                let open = || self.read_region(at);
                self.walked_region(at, |i| &mut i.read_opens_refused, Said::SlotCommit, open)
            },
            read_span,
        )
        .map_err(|refusal| refused(regions_refusal(refusal, read_span)))?;
        let written = written.and_then(|(stage, region)| {
            let mut given = walked.given.iter();
            let place = given.position(|g| read_span(&g.region) == (region.base, region.len));
            if place.is_none() {
                let why = format!("the draw is given {COMPUTE_REGIONS} regions before it");
                self.written_not_given(draw.description, stage, &why);
            }
            place.map(|n| (n, region))
        });
        Ok(WideGiven {
            walked,
            low,
            buffers,
            written,
        })
    }

    /// The region of title memory a draw stores to
    /// (docs/shader-draw-form.md §12.4 steps 130 and 138): the held commit in
    /// which the buffer starts whose V# `site` finds, for waves launched with
    /// `sgprs` and given the regions `given`, then those of `fetched` and
    /// `buffers` and, where their entry `learns`, the commits draws learned,
    /// opened to write.
    /// Or why there is none, among them a V# in a descriptor whose last view
    /// the host did not serve, which names another buffer than the title's.
    /// Lanes that reach the store then stop, counted.
    fn written_region(
        &self,
        Stores {
            sgprs,
            site,
            learns,
            ..
        }: Stores<'_>,
        given: &[GivenRegion<ReadRegion>],
        fetched: &[(u32, VertexBuffer)],
        buffers: &[SlotBuffer],
    ) -> Result<WrittenRegion, String> {
        let named: Vec<_> = {
            let held = self.held.lock().unwrap();
            let fetched = fetched.iter().map(|(_, buffer)| buffer.address);
            let at = fetched.chain(buffers.iter().map(|buffer| buffer.view.address));
            at.filter_map(|at| held.region_of(at)).collect()
        };
        let learned = learns.then(|| self.draws_spans());
        let named = named
            .into_iter()
            .chain(learned.iter().flat_map(|l| l.iter().copied()));
        // A buffer's commit answers no 32-bit address here, which at worst
        // finds no region.
        let spans = given.iter().map(|g| read_span(&g.region)).chain(named);
        let read = |at, count| self.title_words(at, count).map(|(_, dwords)| dwords);
        let (base, from) = written_base(sgprs, site, spans, given.len(), read)?;
        let mut from = from.into_iter();
        if let Some(at) = from.find(|&at| self.descriptions.unserved(at)) {
            return Err(format!(
                "the host did not serve the last view made at {at:#x}"
            ));
        }
        let region = self.heap_record_region(base);
        let region = region.map_err(|why| why.to_string())?;
        let (base, len) = written_span(&region);
        let buffer = self.held.lock().unwrap().writer(&self.device, base)?;
        Ok(WrittenRegion { buffer, base, len })
    }

    /// [`Inner::draws_spans`], found once an execute. Takes `inner`, then the
    /// held lock, never both.
    fn draws_spans(&self) -> Arc<[(u64, u64)]> {
        let learned = {
            let inner = self.inner.lock().unwrap();
            if let Some(spans) = &inner.draws_spans {
                return spans.clone();
            }
            inner.learned_by(Learner::Draws)
        };
        let spans: Arc<[_]> = {
            let held = self.held.lock().unwrap();
            let held = learned.iter().filter_map(|&at| held.region_of(at));
            held.collect()
        };
        self.inner.lock().unwrap().draws_spans = Some(spans.clone());
        spans
    }

    /// Says `why` the lanes of entry `stage` of a draw of `description` are
    /// given no region to store to, the first time.
    fn written_not_given(&self, description: usize, stage: usize, why: &str) {
        let key = Said::WrittenNotGiven(description);
        if self.inner.lock().unwrap().said.first_time(key) {
            let lanes = ["vertices", "pixels"][stage];
            eprintln!(
                "[graphics] resolve: description {description}: what its {lanes} store to is not given: {why}"
            );
        }
    }

    /// The vertex-0 lines of `draw`, made with a pipeline of `facts`, one
    /// ([`DrawResolver::vertex_said`]) for each buffer its description's plan
    /// reads. Read without the title's ordering: evidence only, never a
    /// draw's input.
    fn vertices_said(&self, facts: &DrawFacts, draw: &Draw) -> Vec<String> {
        let said = facts.fetch.iter().map(|fetch| {
            let line = self.vertex_said(fetch, draw);
            format!("{line} (read unordered, evidence only)")
        });
        said.collect()
    }

    /// Vertex 0 of `draw` in the buffer `fetch` reads, decoded by it, or why
    /// it was not read.
    fn vertex_said(&self, fetch: &FetchFacts, draw: &Draw) -> String {
        let buffer = match fetch_view(fetch, draw) {
            Ok((buffer, _)) => buffer,
            Err(why) => {
                // Which check refused: an unbound slot or the view's own.
                let why = why.map_or("not bound".to_string(), |why| format!("{why:?}"));
                return format!(
                    "description {}: vertex 0: not read: {why} at slot {}, bound slots {:?}",
                    draw.description,
                    fetch.slot,
                    draw.vertex_buffers.keys().collect::<Vec<_>>()
                );
            }
        };
        let reads = u64::from(fetch.reads);
        let end = buffer.address.checked_add(reads);
        let (region, home) = {
            let held = self.held.lock().unwrap();
            (
                held.region_of(buffer.address),
                held.home_counts_at(buffer.address),
            )
        };
        // Read only bytes the view holds: vertex_line says a smaller view.
        let in_view = fetch.reads <= buffer.size;
        let held =
            region.filter(|&(base, len)| in_view && end.is_some_and(|end| end <= base + len));
        let readable = held.is_some() && title_memory::readable(buffer.address, reads);
        let vertex: Option<Vec<u8>> = readable.then(|| {
            (0..reads as usize)
                // SAFETY: inside a title allocation the title keeps while it
                // binds vertex buffers in it, every page checked readable.
                .map(|n| unsafe { (buffer.address as *const u8).add(n).read_volatile() })
                .collect()
        });
        if let (true, Some(home)) = (readable, home) {
            home.read(reads);
        }
        vertex_line(draw.description, fetch, &buffer, vertex.as_deref())
    }
}

/// A region of title memory a dispatch or a draw may write
/// ([`DrawResolver::writable_region`]).
#[derive(Clone)]
struct WritableRegion {
    /// The buffer placed over it.
    buffer: ID3D12Resource,
    /// Its title address and bytes.
    base: u64,
    len: u64,
    /// The dwords a wave may read in it ([`region_dwords`]).
    dwords: u32,
}

/// Its title address and bytes.
fn written_span(region: &WritableRegion) -> (u64, u64) {
    (region.base, region.len)
}

/// The header of the commit at `base`, `len` bytes and not over 4 GiB
/// ([`DrawResolver::read_opened`]).
fn commit_region((base, len): (u64, u64)) -> Region {
    let dwords = region_dwords(len).unwrap_or(0);
    Region { base, dwords }
}

/// What the held commit at `at` is, as a table's or the view heap's
/// evidence says it (docs/shader-draw-form.md §12.4 step 41): none held, or
/// its base and bytes, whether every page of it is committed and readable
/// (a heap opens over such a commit only), and whether it is open and
/// takes unordered access. Opens nothing.
fn arena_said(held: &title_memory::Held, at: u64) -> String {
    let Some((base, len)) = held.region_of(at) else {
        return "in no held commit".to_string();
    };
    let committed = if title_memory::readable(base, len) {
        "committed whole"
    } else {
        "not all committed"
    };
    let open = match held.open_unordered(base) {
        None => "not open",
        Some(true) => "open with unordered access",
        Some(false) => "open without unordered access",
    };
    format!("in commit {base:#x}+{len:#x}, {committed}, {open}")
}

/// The refusal a resolve line names for `refusal`, a [`table_regions`] or
/// [`dispatch_regions`] one, of a dispatch or a draw.
fn regions_refusal<R>(
    refusal: RegionsRefusal<R, RegionRefusal>,
    span: impl Fn(&R) -> (u64, u64),
) -> RegionRefusal {
    let span = |region: &R| {
        let (base, bytes) = span(region);
        Span { base, bytes }
    };
    let named = |b: SlotBuffer| {
        let span = Span {
            base: b.view.address,
            bytes: b.view.bytes(),
        };
        (span, b.parameter, b.slot)
    };
    match refusal {
        RegionsRefusal::Open(why) => why,
        RegionsRefusal::HeapNotOpened { heap, why } => RegionRefusal::Heap {
            heap: heap_span(heap),
            why: Box::new(why),
        },
        RegionsRefusal::PastMost { buffer, regions } => {
            let (buffer, parameter, slot) = named(buffer);
            RegionRefusal::PastMost {
                buffer,
                parameter,
                slot,
                regions: regions.iter().map(span).collect(),
            }
        }
        RegionsRefusal::Straddles { buffer, at, why } => {
            let (buffer, parameter, slot) = named(buffer);
            RegionRefusal::Straddles {
                buffer,
                parameter,
                slot,
                at,
                why: Box::new(why),
            }
        }
        RegionsRefusal::Shadowed { heap, region } => RegionRefusal::Shadowed {
            heap: heap_span(heap),
            region: span(&region),
        },
        RegionsRefusal::HeapCarries { heap } => RegionRefusal::HeapCarries(heap_span(heap)),
        RegionsRefusal::TableNotOpened { table, why } => {
            table_refusal(table, TableRefusal::NotOpened(Box::new(why)))
        }
        RegionsRefusal::TablePastMost { table, regions } => table_refusal(
            table,
            TableRefusal::PastMost(regions.iter().map(span).collect()),
        ),
        RegionsRefusal::TableShadowed { table, region } => {
            table_refusal(table, TableRefusal::Shadowed(span(&region)))
        }
        RegionsRefusal::TableCarries { table } => table_refusal(table, TableRefusal::Carries),
        RegionsRefusal::BufferShadowed { buffer, region } => {
            let (buffer, parameter, slot) = named(buffer);
            RegionRefusal::BufferShadowed {
                buffer,
                parameter,
                slot,
                region: span(&region),
            }
        }
        RegionsRefusal::VertexBuffer { slot, buffer, why } => RegionRefusal::VertexBuffer {
            buffer: Span {
                base: buffer.address,
                bytes: buffer.size.into(),
            },
            slot,
            why: match why {
                SpanRefusal::PastMost(regions) => {
                    TableRefusal::PastMost(regions.iter().map(span).collect())
                }
                SpanRefusal::NotOpened(_, why) => TableRefusal::NotOpened(Box::new(why)),
                SpanRefusal::Shadowed(region) => TableRefusal::Shadowed(span(&region)),
            },
        },
    }
}

/// The refusal a resolve line names for `table`, given no region for `why`.
fn table_refusal(table: NamedTable, why: TableRefusal) -> RegionRefusal {
    RegionRefusal::Table {
        table: Span {
            base: table.address,
            bytes: table.bytes,
        },
        parameter: table.parameter,
        why,
    }
}

/// Each of `passed_over` ([`without_unheld`]) as its slot, its span,
/// whether the title wrote its V# or the host recorded it, and whether
/// the title can read its pages: evidence of what those slots hold, not
/// used to decide (docs/shader-draw-form.md §12.4 step 48).
fn unheld_said(passed_over: &[SlotBuffer]) -> String {
    let said: Vec<_> = passed_over
        .iter()
        .map(|b| {
            let (at, bytes) = (b.view.address, b.view.bytes());
            let readable = if title_memory::readable(at, bytes) {
                "pages readable"
            } else {
                "pages not readable"
            };
            let source = if b.title_written {
                "title-written"
            } else {
                "host record"
            };
            format!(
                "table {} slot {} {at:#x}+{bytes:#x} ({source}, {readable})",
                b.parameter, b.slot
            )
        })
        .collect();
    said.join("; ")
}

/// The view heap's span, as a refusal names it.
fn heap_span(heap: ViewHeap) -> Span {
    Span {
        base: heap.start,
        bytes: heap.bytes,
    }
}

/// The dword each stage's `stops` buffer starts at in their piece, and the
/// piece's dwords: each stage's `slots` in order, followed by
/// [`MISS_DWORDS`] where the stage `reports` the address of a load it was not
/// given.
fn piece_parts(slots: [usize; 3], reports: [bool; 3]) -> ([usize; 3], usize) {
    let mut end = 0;
    let starts = std::array::from_fn(|stage| {
        let start = end;
        end += slots[stage] + if reports[stage] { MISS_DWORDS } else { 0 };
        start
    });
    (starts, end)
}

/// The address of each stage's `stops` buffer in the piece at `stops`, where
/// those of `slots` start at the dwords `starts` ([`piece_parts`]). A stage
/// with no slots (no pixel entry, §12.4 step 27, or no geometry entry) gets
/// the base: one past the slots before it may lie past the piece, and a root
/// UAV must lie inside its buffer. Nothing reads it then.
fn stage_stops(stops: u64, slots: [usize; 3], starts: [usize; 3]) -> [u64; 3] {
    std::array::from_fn(|stage| match slots[stage] {
        0 => stops,
        _ => stops + starts[stage] as u64 * DWORD_BYTES,
    })
}

/// The dwords of a region of `len` bytes as a dispatch is given them, or
/// `None` over 4 GiB: a 32-bit address names one byte only in a region of no
/// more (`anaconda_wave::memory::widened`).
pub(super) fn region_dwords(len: u64) -> Option<u32> {
    (len <= 1 << u32::BITS).then_some((len / DWORD_BYTES) as u32)
}

/// An input layout's number as the layout-changed line says it.
fn layout_number(layout: Option<usize>) -> String {
    layout.map_or("none".to_string(), |n| n.to_string())
}

/// The dwords [`DrawResolver::log_tables`] logs at each table: four
/// descriptors of the first shader-visible heap (32 bytes each), as far
/// as the first shaders load from a table (0x40, run 122).
const TABLE_LOGGED_DWORDS: usize = 32;
/// Dwords read back from each buffer of a compute program's first made
/// dispatch: one of the smallest program's 32-byte elements.
const READBACK_DWORDS: usize = 8;
/// The most bytes of such a buffer summarized ([`BufferSummary`]), from
/// its start: once a program, but a view may span a whole heap.
const SUMMARY_BYTES_MAX: u64 = 64 << 20;
/// The made dispatches whose heap record reads and walks are timed, said
/// once (docs/shader-draw-form.md §12.4 step 52): what they cost.
const HEAP_READS_TIMED: u64 = 1024;

/// A heap record at a root constant's index not taken as a buffer
/// (docs/shader-draw-form.md §12.4 step 52), kept unformatted: said only
/// at a program's first made dispatch that found one.
enum NotTaken {
    /// The record at this index was not read, and why.
    NotRead(u32, String),
    /// The record's dwords are no host record.
    NoHostRecord(HeapIndex, [u32; HEAP_RECORD_DWORDS]),
}

impl NotTaken {
    /// What the record holds or why it was not read.
    fn said(&self) -> String {
        match self {
            NotTaken::NotRead(record, why) => format!("record {record} not read: {why}"),
            NotTaken::NoHostRecord(index, dwords) => heap_record_said(index, dwords),
        }
    }
}

impl Inner {
    /// `key`'s host texture, or `None` when making it failed; made at first
    /// use, for one in the legacy state `used` of its subresources numbered
    /// `parts`, which only a target's need name, with unordered access where
    /// `unordered` says the title allows it.
    fn texture_for(
        &mut self,
        device: &ID3D12Device,
        key: TextureKey,
        unordered: bool,
        (used, parts): (u32, &[u32]),
    ) -> Option<ID3D12Resource> {
        if let Some(texture) = self.textures.get(&key) {
            return texture.clone();
        }
        let (resource, desc, kind) = key;
        let bound = target_state(kind);
        let counts = PartCounts::of(&desc).ok_or_else(|| {
            format!("target resource {resource:#x}: D3D12 has no texture of {desc:x?}")
        });
        let counts = self.logged_ok(counts)?;
        // The barriers noted before the resource's first texture say its
        // states; a later texture of it starts in the state it is used in,
        // as does one of other counts than theirs.
        let kept = self.kept.remove(&resource);
        let mut kept = match kept.unwrap_or_else(|| Kept::new(counts)) {
            noted if noted.made.is_empty() && noted.counts == counts => noted,
            Kept { made, .. } => Kept {
                made,
                ..Kept::new(counts)
            },
        };
        // A target left in unordered access starts in the state it is used in
        // too, as no draw uses one there. And a texture the host makes without
        // unordered access cannot start in it: it starts in the state it is
        // used in, or as a target.
        let state = |number: u32, unordered: bool| {
            let drawn = used == bound && parts.contains(&number);
            let noted = kept.states[number as usize].map(|s| held_state(kind, s));
            let noted = noted.filter(|&s| s != STATE_UNORDERED_ACCESS || !drawn);
            let mut wanted = noted.into_iter().chain([used]);
            wanted
                .find(|&s| unordered || s != STATE_UNORDERED_ACCESS)
                .unwrap_or(bound)
        };
        // All of it starts in the state of the part the use needs first, and
        // the moves of those noted in another are owed.
        let first = parts.first().copied().unwrap_or(0);
        let made = texture(device, key, unordered, |unordered| state(first, unordered));
        let (texture, start) = self.logged_ok(made).unzip();
        let start = start.unwrap_or(bound);
        let unordered = texture.as_ref().is_some_and(allows_unordered_access);
        let numbers = Parts::all(counts).numbers();
        let states: Vec<_> = numbers.map(|number| state(number, unordered)).collect();
        let owed = (0..).zip(states.iter().map(|&state| [start, state]));
        let owed: Vec<_> = owed.filter(|(_, [start, state])| start != state).collect();
        if texture.is_some() && !owed.is_empty() {
            self.owed.push((key, owed));
        }
        kept.states = states.into_iter().map(Some).collect();
        kept.made.push(key);
        self.kept.insert(resource, kept);
        self.textures.insert(key, texture.clone());
        texture
    }

    /// Whether the program may read a mip level or slice of one of `images`
    /// that nothing made has written, nor was loaded from title memory, or one
    /// that is doubted. A view of no resource has none.
    fn any_unwritten<'a>(&self, images: impl IntoIterator<Item = &'a GivenImage>) -> bool {
        let unwritten = |image: &GivenImage| {
            let mut levels = image.levels_read();
            image.views.is_none() && levels.any(|level| !self.written.contains(&level))
        };
        let mut images = images.into_iter();
        images.any(|image| image.doubted.is_some() || unwritten(image))
    }

    /// The line on `image` where it is doubted, the first time one at its
    /// address is given the bytes loaded from there, and the first time one is
    /// given a host texture.
    fn doubt_line(&mut self, image: &GivenImage) -> Option<String> {
        let Standing {
            key: (resource, ..),
            by,
            viewed_since,
        } = image.doubted?;
        let (address, loaded) = (image_base(image.words), image.views.is_some());
        self.said.first(Said::ImageDoubted { address, loaded }, |_| {
            let order = if viewed_since { "before" } else { "after" };
            let given = match loaded {
                true => "title memory's bytes",
                false => "a host texture",
            };
            format!(
                "the texture at {address:#x}: resource {resource:#x} was {by} there {order} the title's last view by address; given {given}"
            )
        })
    }

    /// Notes the mip levels a made draw with `targets` drew to. Not called
    /// for one with an image not given, whose lanes may stop before they
    /// draw: a read after it counts as a placeholder's.
    // shortcut: a draw with no pixel shader still marks the colour targets
    // it binds as written, though it writes none; depth-only passes bind
    // none, so fix this when one with targets is seen.
    fn drew(&mut self, targets: &[Target]) {
        // A colour target is of one slice.
        let drawn = targets
            .iter()
            .map(|t| (texture_key(t), t.view.mip, t.view.first_slice));
        self.written.extend(drawn);
    }

    /// Notes what a made draw or dispatch stored to `images`, those of its
    /// stores it was given, here and in `viewed`, and gives their textures.
    /// As [`Inner::drew`], without `all` the images it names its lanes may
    /// stop before they store, so none of it counts as written.
    fn stored<'a>(
        &mut self,
        viewed: &mut ViewedTextures,
        images: impl IntoIterator<Item = &'a GivenImage>,
        all: bool,
    ) -> Vec<ID3D12Resource> {
        let mut textures = Vec::new();
        for image in images {
            if all {
                self.written.extend(image.levels(1));
            }
            if let Some(key) = image.key {
                viewed.stands(image_base(image.words), key, "stored to");
            }
            textures.extend(image.texture.clone());
        }
        textures
    }

    /// Drops every texture and view made for the title's
    /// `resource`, which it released for good. Every texture of a resource
    /// has its state noted first, so a resource with none has nothing to
    /// drop and no map is walked for it.
    fn released(&mut self, resource: u64) {
        if self.kept.remove(&resource).is_none() {
            return;
        }
        let of = |key: &TextureKey| key.0 == resource;
        self.owed.retain(|(key, _)| !of(key));
        self.textures.retain(|key, _| !of(key));
        self.views.retain(|(key, _), _| !of(key));
        self.filled.retain(|key| !of(key));
        self.written.retain(|(key, ..)| !of(key));
        if self.shown.is_some_and(|key| of(&key)) {
            self.shown = None;
        }
    }

    /// The legacy state `level` of a texture is in, when it is known
    /// ([`Kept::state`]).
    fn state_of(&self, level: Subresource) -> Option<u32> {
        let (key, ..) = level;
        self.kept.get(&key.0)?.state(subresource(level)?)
    }

    /// Whether each of `parts` of `key`'s texture is in a legacy state
    /// `taken` takes.
    fn all_in(&self, key: TextureKey, parts: Parts, taken: impl Fn(u32) -> bool) -> bool {
        let state = |number| self.kept.get(&key.0)?.state(number);
        parts
            .numbers()
            .all(|number| state(number).is_some_and(&taken))
    }

    /// `key`'s texture and the legacy state its subresource `number` is in,
    /// when both are known.
    fn texture_in(
        &self,
        key: TextureKey,
        number: u32,
    ) -> Option<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let texture = self.textures.get(&key)?.clone()?;
        let state = self.kept.get(&key.0)?.state(number)?;
        Some((texture, D3D12_RESOURCE_STATES(state as i32)))
    }

    /// [`Unresolved::Arguments`] for `what`, refused by the check `why`,
    /// its line said once for each subject and cause.
    fn arguments_refused(&mut self, what: Subject, why: ArgumentsRefusal) -> Unresolved {
        if let Some(line) = self.said.first(Said::Arguments(what, why), Said::to_string) {
            eprintln!("[graphics] resolve: {line}");
        }
        Unresolved::Arguments
    }

    /// The first of `views` views of the image heap, `what`'s until the
    /// next [`Resolve::ran`], or refused: one taken before is never
    /// written over, as the execute's lists may still read it.
    fn views_taken(&mut self, what: Subject, views: usize) -> Result<usize, Unresolved> {
        let first = self.image_views;
        if first + views > IMAGE_VIEWS {
            return Err(self.arguments_refused(what, ArgumentsRefusal::ImageHeap));
        }
        self.image_views += views;
        Ok(first)
    }

    /// The bases of the commits kept for `learner`, none while
    /// [`Inner::no_learned`].
    fn learned_by(&self, learner: Learner) -> Vec<u64> {
        match self.no_learned {
            true => Vec::new(),
            false => self.learned.of(learner).to_vec(),
        }
    }

    /// `made`'s value, or `None` with its error logged the first time.
    fn logged_ok<T>(&mut self, made: Result<T, String>) -> Option<T> {
        made.map_err(|e| self.log_once(e)).ok()
    }

    /// Logs `line` unless it was logged before.
    fn log_once(&mut self, line: String) {
        if !self.logged.contains(&line) {
            eprintln!("[graphics] resolve: {line}");
            self.logged.insert(line);
        }
    }

    /// Keeps `pending`, a made draw's or dispatch's, for the next
    /// [`Resolve::ran`], found by its stop ring piece.
    fn push_pending(&mut self, pending: Pending) {
        self.pending_at.insert(pending.at, self.pending.len());
        self.pending.push(pending);
    }
}

/// The stages of a draw's `stops` buffers, in their order in its piece.
const DRAW_STAGES: [&str; 3] = ["vertex", "pixel", "geometry"];
/// The stage of a dispatch's one `stops` buffer, then two of no slots.
const COMPUTE_STAGES: [&str; 3] = ["compute", "", ""];

/// A made draw or dispatch whose `stops` buffers are read after its
/// execute.
struct Pending {
    /// Its piece of the stop ring.
    at: u64,
    /// What its lines name it: its pipeline description, or its compute
    /// program.
    what: Subject,
    /// The stage of each of its `stops` buffers, in their order.
    stages: [&'static str; 3],
    /// The slots of each `stops` buffer, in that order in the piece: a
    /// draw's vertex, pixel and geometry ones, a dispatch's one.
    stop_slots: [usize; 3],
    /// What the first two buffers' slots count.
    stop_names: Arc<[Vec<String>; 2]>,
    /// A dispatch's, and that of a draw with an entry that learns: what its
    /// piece says of loads not given.
    report: Option<StopReport>,
    /// What it runs, for the lines that name a failed list's last pieces
    /// ([`Resolve::pending_lines`], §12.4 step 61).
    work: PieceWork,
    /// A draw's or mesh draw's render targets; `None` for a dispatch.
    targets: Option<usize>,
    /// Whether it is the first made draw of its description (§12.4 step
    /// 63).
    first_made: bool,
}

/// What a failed list's piece line names `piece` by: its description or
/// program, a draw's targets, and whether it is its description's first
/// made draw (docs/shader-draw-form.md §12.4 step 63).
fn piece_name(piece: &Pending) -> String {
    let first = if piece.first_made {
        ", first made draw"
    } else {
        ""
    };
    match piece.targets {
        Some(targets) => format!("{}, {targets} targets{first}", piece.what),
        None => piece.what.to_string(),
    }
}

/// What a made dispatch's or draw's stop piece says of loads it was not
/// given (docs/shader-draw-form.md §12.4 steps 56 and 134).
struct StopReport {
    /// Whom it teaches.
    learner: Learner,
    /// The slots of each of the first two `stops` buffers that count a load
    /// not given; `None` for a draw's entry that does not learn.
    not_given: [Option<Arc<[usize]>>; 2],
    /// What it was given, when its entries learn, so that each such buffer
    /// holds [`MISS_DWORDS`] after its slots: the flag, then the address's
    /// low and high halves; else `None`.
    given: Option<Given>,
}

/// A reported address: whom it teaches, whose stop it was, the address, and
/// what that dispatch or draw was given.
type Reported = (Learner, Subject, u64, Given);

/// The address a report's [`MISS_DWORDS`] hold, if a wave wrote one.
fn reported_address(miss: &[u32]) -> Option<u64> {
    match *miss {
        [flag, low, high] if flag != 0 => Some(u64::from(low) | (u64::from(high) << u32::BITS)),
        _ => None,
    }
}

impl Pending {
    /// Whether each stage's buffer ends with an address it reports.
    fn reports(&self) -> [bool; 3] {
        match &self.report {
            Some(report) if report.given.is_some() => {
                let [first, second] = report.not_given.each_ref().map(Option::is_some);
                [first, second, false]
            }
            _ => [false; 3],
        }
    }

    /// The count of every slot, each stage's after the one before's, and the
    /// address each stage's waves reported, from the `piece` read back.
    fn split(&self, piece: &[u32]) -> (Vec<u32>, [Option<u64>; 3]) {
        let reports = self.reports();
        let (starts, _) = piece_parts(self.stop_slots, reports);
        let mut counts = Vec::with_capacity(piece.len());
        let reported = std::array::from_fn(|stage| {
            let (slots, rest) = piece[starts[stage]..].split_at(self.stop_slots[stage]);
            counts.extend_from_slice(slots);
            let miss = reports[stage].then(|| &rest[..MISS_DWORDS])?;
            reported_address(miss)
        });
        (counts, reported)
    }

    /// As [`Pending::split`], from its piece of `stops`.
    fn read_back(&self, stops: &Ring) -> (Vec<u32>, [Option<u64>; 3]) {
        let (_, dwords) = piece_parts(self.stop_slots, self.reports());
        self.split(&stops.read(self.at, dwords))
    }

    /// The address each stage `reported` whose lanes stopped for a load not
    /// given, by `counts`, the count of every slot. Of no other: a wave that
    /// stopped for another reason may have missed a load the compiler asked
    /// for anyway.
    fn missed(&self, counts: &[u32], reported: [Option<u64>; 3]) -> Vec<Option<u64>> {
        let (mut missed, mut from) = (Vec::new(), 0);
        let not_given = self.report.iter().flat_map(|report| &report.not_given);
        for ((not_given, slots), address) in not_given.zip(self.stop_slots).zip(reported) {
            let stopped = |&slot: &usize| counts.get(from + slot).is_some_and(|&n| n != 0);
            if not_given.iter().flat_map(|n| n.iter()).any(stopped) {
                missed.push(address);
            }
            from += slots;
        }
        missed
    }

    /// One line for each stop reason `counts`, the count of every slot, says
    /// lanes reached, by stage, so a run ranks what waves hit first, with
    /// that reason's lane count; none when no stop was reached.
    fn reached(&self, counts: &[u32]) -> Vec<(String, u32)> {
        let mut lines = Vec::new();
        let mut from = 0;
        for (stage, (name, slots)) in self.stages.into_iter().zip(self.stop_slots).enumerate() {
            for (slot, &count) in counts[from..from + slots]
                .iter()
                .enumerate()
                .filter(|(_, &count)| count != 0)
            {
                let reason = self
                    .stop_names
                    .get(stage)
                    .and_then(|names| names.get(slot))
                    .map_or_else(|| format!("slot {slot}"), String::clone);
                lines.push((format!("{}: {name} stopped at {reason}", self.what), count));
            }
            from += slots;
        }
        lines
    }
}

/// The key of `target`'s host texture.
fn texture_key(target: &Target) -> TextureKey {
    (
        target.view.resource,
        resource_description(&target.resource),
        target.view.kind,
    )
}

/// The resources the title made texture views over and has not released,
/// and the addresses it made views at with no resource object, kept for the
/// run; and what a T# names at each address.
#[derive(Debug, Default)]
struct ViewedTextures {
    /// Each, by its title object.
    resources: HashMap<u64, Viewed>,
    /// The one viewed last at each title address, of a resource or not.
    newest: HashMap<u64, Viewed>,
    /// How many views with no resource object the title made at each
    /// address. It makes one again once it read other bytes there, so a
    /// texture loaded before the last of them is out of date.
    at_address: HashMap<u64, u64>,
    /// The texture over title memory last bound as a target, cleared, put in
    /// unordered access, stored to or copied onto, by a refused copy too, at
    /// each address (`Target::address`): what a T# names there, as the title
    /// may lay several resources over one address in turn.
    by_address: HashMap<u64, Standing>,
}

/// What the host last wrote, or was to write, at an address.
#[derive(Clone, Copy, Debug)]
struct Standing {
    /// Its texture.
    key: TextureKey,
    /// What was done to it, as the log says it.
    by: &'static str,
    /// Whether the title viewed the address itself since (method 70), so that
    /// its own bytes may stand there.
    viewed_since: bool,
}

impl ViewedTextures {
    /// Notes that the texture of `key` is what stands at `address` from here
    /// on, `by` what was done to it. One over no title memory is at none (0),
    /// so no T# means it.
    fn stands(&mut self, address: u64, key: TextureKey, by: &'static str) {
        if address != 0 {
            let standing = Standing {
                key,
                by,
                viewed_since: false,
            };
            self.by_address.insert(address, standing);
        }
    }
}

/// The key of the host texture of the resource the title made a texture
/// view over: that of it as a target, so one bound later finds the same.
fn viewed_key(viewed: &Viewed) -> TextureKey {
    (
        viewed.resource,
        resource_description(&viewed.desc),
        viewed.kind(),
    )
}

/// The legacy state a draw uses a target of `kind` in.
fn target_state(kind: TargetKind) -> u32 {
    match kind {
        TargetKind::RenderTarget => STATE_RENDER_TARGET,
        TargetKind::Depth => STATE_DEPTH_WRITE,
    }
}

/// The state a texture of `kind` holds for a barrier to `state`: a depth
/// read only in a depth texture (`barrier::STATE_TEXTURE_READ` has one for
/// both).
fn held_state(kind: TargetKind, state: u32) -> u32 {
    match kind {
        TargetKind::Depth => state,
        TargetKind::RenderTarget => state & !STATE_DEPTH_READ,
    }
}

/// Whether `texture` may be put in unordered access.
fn allows_unordered_access(texture: &ID3D12Resource) -> bool {
    // SAFETY: a live resource.
    let flags = unsafe { texture.GetDesc() }.Flags;
    flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
}

/// The host texture of `key`'s resource: its copied description with the
/// layout left to the host, one sample quality, and the use its target kind
/// needs; and unordered access where the title allows it (`unordered`),
/// when the host can make the texture so. With the legacy state it is made
/// in, which `state` gives for one with unordered access or without. Logged.
fn texture(
    device: &ID3D12Device,
    (resource, d, kind): TextureKey,
    unordered: bool,
    state: impl Fn(bool) -> u32,
) -> Result<(ID3D12Resource, u32), String> {
    // D3D12 has no depth texture with unordered access, so a barrier of one
    // into it stays refused (`Resolve::resource`).
    let (flags, unordered) = match kind {
        TargetKind::RenderTarget => (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, unordered),
        TargetKind::Depth => (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, false),
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
        Alignment: 0,
        Width: d.width,
        Height: d.height,
        DepthOrArraySize: d.depth_or_array,
        MipLevels: d.mips,
        Format: DXGI_FORMAT(host_format(d.format) as i32),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: d.samples,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    };
    let line = format!(
        "target resource {resource:#x}: {}x{}, {} slices, {} mips, format {:#x}, for {kind:?} views",
        d.width, d.height, d.depth_or_array, d.mips, d.format
    );
    if d.is_3d() && kind == TargetKind::Depth {
        return Err(format!(
            "{line}: no host texture: D3D12 has no 3D depth one"
        ));
    }
    let make = |flags| {
        let desc = D3D12_RESOURCE_DESC {
            Flags: flags,
            ..desc
        };
        let state = state(flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
        let made_in = D3D12_RESOURCE_STATES(state as i32);
        committed(device, D3D12_HEAP_TYPE_DEFAULT, &desc, made_in, None)
            .map(|made| (made, state))
            .map_err(|e| format!("{line}, state {state:#x}: no host texture: {e}"))
    };
    // A format the host has no unordered access in still draws.
    let ((made, state), refused) = if unordered {
        writable_first(
            [flags | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, flags],
            make,
        )?
    } else {
        (make(flags)?, None)
    };
    let access = match refused {
        Some(why) => format!(", not for unordered access: {why}"),
        None if unordered => ", for unordered access too".to_string(),
        None => String::new(),
    };
    eprintln!("[graphics] resolve: texture made for {line}, state {state:#x}{access}");
    Ok((made, state))
}

/// A descriptor of `view` over `texture`, in a heap of its own.
fn view(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    view: &TargetView,
) -> Result<View, String> {
    let kind = match view.kind {
        TargetKind::RenderTarget => D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        TargetKind::Depth => D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: kind,
        NumDescriptors: 1,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    // SAFETY: `desc` outlives the call.
    let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }
        .map_err(|e| format!("target resource {:#x}: no view heap: {e}", view.resource))?;
    // SAFETY: a live heap.
    let handle = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let format = DXGI_FORMAT(host_format(view.format) as i32);
    // SAFETY: the texture, the descriptions and the handle outlive the
    // calls; the decode took only the forms whose view lies inside the
    // resource (`TargetView::fits`).
    unsafe {
        match view.kind {
            TargetKind::RenderTarget => {
                let desc = D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_RTV_DIMENSION(view.dimension as i32),
                    Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_RTV {
                            MipSlice: view.mip,
                            PlaneSlice: 0,
                        },
                    },
                };
                device.CreateRenderTargetView(texture, Some(&desc), handle);
            }
            TargetKind::Depth => {
                let anonymous = if view.dimension == DSV_TEXTURE2DARRAY {
                    D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                        Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                            MipSlice: view.mip,
                            FirstArraySlice: view.first_slice,
                            ArraySize: view.slices,
                        },
                    }
                } else {
                    D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_DSV { MipSlice: view.mip },
                    }
                };
                let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_DSV_DIMENSION(view.dimension as i32),
                    // The title's flags are the PC's (asserted beside the
                    // barrier layouts in `replay`).
                    Flags: D3D12_DSV_FLAGS(view.read_only as i32),
                    Anonymous: anonymous,
                };
                device.CreateDepthStencilView(texture, Some(&desc), handle);
            }
        }
    }
    Ok((heap, handle))
}

/// The texture of a view of an image, and what the view is of, as
/// `list::shader_view`'s `sampled` gives it; of no texture, the
/// [`null_view`] of the program's `shape`, where the image is null or not
/// given.
fn host_view(image: Option<&GivenImage>, shape: Shape) -> (Option<&ID3D12Resource>, HostView) {
    match image.and_then(|image| Some((image.texture.as_ref()?, image))) {
        Some((texture, image)) => {
            let mut view = image.view;
            if image.views.is_some() {
                (view.mip, view.first_slice) = (0, 0);
            }
            (Some(texture), view)
        }
        None => (None, null_view(shape)),
    }
}

/// What a null view of `shape` is of: one level and slice in a format every
/// device views.
fn null_view(shape: Shape) -> HostView {
    HostView {
        format: R8G8B8A8_UNORM,
        mip: 0,
        levels: 1,
        shape,
        first_slice: 0,
        slices: 1,
    }
}

/// The views of the table of `images`, one for each of `uses` in order, those
/// read first: each one's place in the table, whether the program stores
/// through it, its texture (`None` for a null view) and what it is of. The
/// shape is the one the program declares, of a null view too. Every writable
/// view of a bound table must be one, null or not (D3D12's resource binding
/// tier 2), so a table that has any has them all.
fn table_views<'a>(
    uses: &'a [ImageUse],
    images: &'a [Option<GivenImage>],
) -> impl Iterator<Item = (usize, bool, Option<&'a ID3D12Resource>, HostView)> + 'a {
    let reads = images_read(uses);
    let stores = uses.len() - reads;
    let past = if stores == 0 { 0 } else { IMAGES_STORED };
    let given = uses.iter().zip(images).enumerate();
    let given = given.map(move |(n, (used, image))| {
        let (texture, view) = host_view(image.as_ref(), used.shape);
        let n = if used.stored {
            IMAGES_READ + n - reads
        } else {
            n
        };
        (n, used.stored, texture, view)
    });
    // The program declares nothing at these, so they may be of any shape.
    let unused = (stores..past).map(|n| {
        let (texture, view) = host_view(None, Shape::Plane);
        (IMAGES_READ + n, true, texture, view)
    });
    given.chain(unused)
}

/// The shader resource view that reads `view`, of plane 0 with the identity
/// mapping.
fn read_desc(view: &HostView) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let (mip, levels) = (view.mip, view.levels);
    let (dimension, part) = match view.shape {
        Shape::Line => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: levels,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        Shape::Plane => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: levels,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        Shape::Volume => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: mip,
                    MipLevels: levels,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
        Shape::Layers => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: mip,
                    MipLevels: levels,
                    FirstArraySlice: view.first_slice,
                    ArraySize: view.slices,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(host_format(view.format) as i32),
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: part,
    }
}

/// As [`read_desc`], the unordered access view that stores to `view`'s first
/// mip level.
fn stored_desc(view: &HostView) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mip = view.mip;
    let (dimension, part) = match view.shape {
        Shape::Line => (
            D3D12_UAV_DIMENSION_TEXTURE1D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_UAV { MipSlice: mip },
            },
        ),
        Shape::Plane => (
            D3D12_UAV_DIMENSION_TEXTURE2D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: mip,
                    PlaneSlice: 0,
                },
            },
        ),
        Shape::Volume => (
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: view.slices,
                },
            },
        ),
        Shape::Layers => (
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: view.first_slice,
                    ArraySize: view.slices,
                    PlaneSlice: 0,
                },
            },
        ),
    };
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(host_format(view.format) as i32),
        ViewDimension: dimension,
        Anonymous: part,
    }
}

impl Resolve for DrawResolver {
    fn texture_viewed(&self, viewed: &Viewed) {
        let mut noted = self.viewed.lock().unwrap();
        if viewed.at_address() {
            *noted.at_address.entry(viewed.address).or_default() += 1;
            if let Some(standing) = noted.by_address.get_mut(&viewed.address) {
                standing.viewed_since = true;
            }
            noted.newest.insert(viewed.address, *viewed);
        } else if noted.newest.get(&viewed.address) != Some(viewed) {
            noted.newest.insert(viewed.address, *viewed);
            noted.resources.insert(viewed.resource, *viewed);
        }
    }

    fn released(&self, resource: u64, address: u64) {
        let mut viewed = self.viewed.lock().unwrap();
        viewed.resources.remove(&resource);
        // What is noted there of a newer resource stays.
        let newest = viewed.newest.get(&address);
        if newest.is_some_and(|v| v.resource == resource) {
            viewed.newest.remove(&address);
        }
        let standing = viewed.by_address.get(&address);
        if standing.is_some_and(|standing| standing.key.0 == resource) {
            viewed.by_address.remove(&address);
        }
        drop(viewed);
        self.inner.lock().unwrap().released(resource);
    }

    fn read_title(&self, address: u64, bytes: u64) {
        self.held.read_title(address, bytes);
    }

    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        if !self.listed.contains(&description) {
            return Err(Unresolved::Pipeline);
        }
        let mut draws = self.draws.lock().unwrap();
        draws.described(description, &*self.descriptions)
    }

    fn urgent_compute(&self, program: usize, tier: Tier) {
        let mut draws = self.draws.lock().unwrap();
        draws.urgent_compute(program, tier, &*self.descriptions);
    }

    fn urgent_pipeline(&self, description: usize, tier: Tier) {
        // As `pipeline`: an unproven description gets no pipeline.
        if self.listed.contains(&description) {
            let mut draws = self.draws.lock().unwrap();
            draws.urgent_described(description, tier, &*self.descriptions);
        }
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (target.view.kind == TargetKind::RenderTarget)
            .then(|| self.view(target))
            .flatten()
    }

    fn depth_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (target.view.kind == TargetKind::Depth)
            .then(|| self.view(target))
            .flatten()
    }

    /// The title's dispatches may write the texture now and not all of
    /// theirs are made, so what a draw left in it is not what a read after
    /// them wants: that read counts as a placeholder's until a made draw,
    /// dispatch or copy writes it again.
    // shortcut: a record of one mip level unmarks them all, which counts a
    // read of another too many and none too few, as does a barrier after a
    // store that no store follows; take the record's range, and the refused
    // dispatches' images, when the count is to be exact.
    fn opened_unordered(&self, resource: u64) {
        let mut inner = self.inner.lock().unwrap();
        inner.written.retain(|(key, ..)| key.0 != resource);
        // Of the textures at its address, which have equal T#s, the one the
        // title means from here on.
        let mut viewed = self.viewed.lock().unwrap();
        if let Some(of) = viewed.resources.get(&resource).copied() {
            viewed.stands(of.address, viewed_key(&of), "put in unordered access");
        }
    }

    fn refused_copy(&self, dst: &Viewed) {
        self.opened_unordered(dst.resource);
        // Also of a resource the title made no view of.
        let (key, by) = (viewed_key(dst), "refused a copy");
        self.viewed.lock().unwrap().stands(dst.address, key, by);
    }

    fn resource(&self, barrier: &Barrier) -> Option<replay::Held> {
        let (after, counts) = (barrier.kind.after(), barrier.parts.counts());
        let inner = &mut *self.inner.lock().unwrap();
        let kept = inner.kept.entry(barrier.resource);
        let kept = kept.or_insert_with(|| Kept::new(counts));
        // shortcut: a resource with textures of two descriptions or kinds
        // has its states for both, so its barriers are refused; key the
        // states by texture, and retire a reused address's old texture,
        // once a run shows one.
        let key = match kept.made[..] {
            [] => {
                // Those of other counts are of an older resource there.
                if kept.counts != counts {
                    *kept = Kept::new(counts);
                }
                kept.note(barrier.parts, after);
                return Some(replay::Held::NotYet);
            }
            [key] => key,
            _ => return None,
        };
        let texture = inner.textures.get(&key)?.clone()?;
        // What is refused stays out of step: a subresource of another
        // resource made at a released one's address, and one of a depth
        // texture, or of a format the host has no unordered access in, into
        // it.
        if kept.counts != counts
            || after == STATE_UNORDERED_ACCESS && !allows_unordered_access(&texture)
        {
            return None;
        }
        kept.note(barrier.parts, held_state(key.2, after));
        Some(replay::Held::Made(texture))
    }

    /// The source's texture is one that was made, as the host loads no copy's
    /// source from title memory; the destination's may be made here. Each level
    /// written is then as written as the one it was copied from, none where the
    /// title viewed the source's address itself since the host last wrote
    /// there, and the destination is what the title means at its address.
    fn copied(&self, copy: &TextureCopy) -> Result<[ID3D12Resource; 2], Unresolved> {
        let (dst, src) = (viewed_key(&copy.dst), viewed_key(&copy.src));
        let mut inner = self.inner.lock().unwrap();
        let from = inner.textures.get(&src).ok_or_else(|| {
            let viewed = self.viewed.lock().unwrap();
            match viewed.at_address.contains_key(&copy.src.address) {
                true => Unresolved::CopySourceAtAddress,
                false => Unresolved::CopySource,
            }
        })?;
        let from = from.clone().ok_or(Unresolved::Resource)?;
        let parts = copy.parts().map(|(_, parts)| parts);
        let [Some(onto), Some(of)] = parts else {
            return Err(Unresolved::Resource);
        };
        if !inner.all_in(src, of, |state| state & STATE_COPY_SOURCE != 0) {
            return Err(Unresolved::Barrier);
        }
        let unordered = copy.dst.allows_unordered_access();
        let to = inner
            .texture_for(&self.device, dst, unordered, (STATE_COPY_DEST, &[]))
            .ok_or(Unresolved::Resource)?;
        if !inner.all_in(dst, onto, |state| state == STATE_COPY_DEST) {
            return Err(Unresolved::Barrier);
        }
        let mut viewed = self.viewed.lock().unwrap();
        let of_source = viewed.by_address.get(&copy.src.address);
        let doubted = of_source.is_some_and(|standing| standing.viewed_since);
        for ((to, to_slice), (from, from_slice)) in copy.levels() {
            let to = (dst, to, to_slice);
            if !doubted && inner.written.contains(&(src, from, from_slice)) {
                inner.written.insert(to);
            } else {
                inner.written.remove(&to);
            }
        }
        viewed.stands(copy.dst.address, dst, "copied onto");
        Ok([to, from])
    }

    fn index_buffer(&self, buffer: &IndexBuffer) -> Option<u64> {
        // Read in place, as the draw's memory is: the title's indices where
        // it keeps them (run 159: every indexed draw was refused for want
        // of this).
        let opened = self.held.opened_at(&self.device, buffer.address, Use::Read);
        let opened = match opened {
            Ok(opened) => opened?,
            Err(e) => {
                self.inner.lock().unwrap().log_once(e);
                return None;
            }
        };
        let end = buffer.address.checked_add(u64::from(buffer.size))?;
        (end <= opened.base + opened.len).then_some(())?;
        run_sections().access(buffer.address, u64::from(buffer.size), Access::GpuRead);
        Some(opened.gpu_address(buffer.address))
    }

    fn states(&self, resource: u64, parts: Parts) -> Vec<Option<u32>> {
        let inner = self.inner.lock().unwrap();
        let kept = inner.kept.get(&resource);
        let state = |number| kept.and_then(|kept| kept.state(number));
        parts.numbers().map(state).collect()
    }

    fn owed(&self) -> Vec<Owed> {
        let inner = &mut *self.inner.lock().unwrap();
        let textures = &inner.textures;
        let owed = inner.owed.drain(..).filter_map(|(key, moves)| {
            let texture = textures.get(&key)?.clone()?;
            Some((texture, moves))
        });
        owed.collect()
    }

    fn arguments(&self, draw: &Draw) -> Result<Arguments, Unresolved> {
        self.argued(Work::Draw(draw))
            .map(|(arguments, _)| arguments)
    }

    fn mesh_arguments(&self, mesh: &MeshDraw) -> Result<MeshArguments, Unresolved> {
        let (draw, passes) = self.argued(Work::Mesh(mesh))?;
        // `argued` gives a mesh draw its passes.
        let (waves, passes) = passes.ok_or(Unresolved::MeshDispatch)?;
        Ok(MeshArguments {
            draw,
            waves,
            passes,
        })
    }

    fn compute(&self, dispatch: &ComputeDispatch<'_>) -> Result<ComputeArguments, Unresolved> {
        let program = dispatch.program;
        // With the program's wide entry once made, under one lock: its
        // dispatches may be given up to COMPUTE_REGIONS regions (§12.4
        // step 46).
        let (pipeline, facts, wide) = {
            let mut draws = self.draws.lock().unwrap();
            let (pipeline, facts) = draws.compute(program, &*self.descriptions)?;
            let wide = draws.wide_if_made(program, &facts);
            (pipeline, facts, wide)
        };
        let launch = &facts.launch;
        // `descriptions` is outside code: a group SGPR past the file would
        // panic in the launch block, and the entry gives its waves none of
        // the group's numbers when one is.
        let group_sgpr = u8::try_from(launch.user_sgprs)
            .ok()
            .filter(|&sgpr| facts.group.fits_sgprs(sgpr.into()))
            .ok_or_else(|| {
                if self.inner.lock().unwrap().said.first_time(Said::GroupSgpr(program)) {
                    eprintln!(
                        "[graphics] resolve: compute program {program}: the group's numbers from s{} are past the SGPRs",
                        launch.user_sgprs
                    );
                }
                Unresolved::LaunchSgprs
            })?;
        let (sgprs, _) = dispatch_sgprs(launch, dispatch).inspect_err(|why| {
            // Keyed on the program, so another dispatch's keys log no more.
            let mut inner = self.inner.lock().unwrap();
            if *why == Unresolved::ViewHeapUnbound {
                if inner.said.first_time(Said::ViewHeapUnbound(program)) {
                    eprintln!(
                        "[graphics] resolve: compute program {program}: launch {launch:?} names the view heap and no CBV/SRV/UAV heap is bound (slot 32)"
                    );
                }
            } else if inner.said.first_time(Said::LaunchSgprs(program)) {
                eprintln!(
                    "[graphics] resolve: compute program {program}: launch {launch:?} not filled from constants {:?} and tables {:?}",
                    dispatch.constants.keys().collect::<Vec<_>>(),
                    dispatch.tables.keys().collect::<Vec<_>>()
                );
            }
        })?;
        let named_heap = named_view_heap(&launch.sources, dispatch.view_heap);
        let tables = named_tables(&launch.sources, &facts.table_slots, &dispatch.tables);
        // At most LEARNED_COMMITS_MOST bases, copied under the lock the
        // flags take; then the commits there now, under one held lock.
        let (refuse_unheld, no_heap_records, learned) = {
            let inner = self.inner.lock().unwrap();
            let learned = inner.learned_by(Learner::Program(program));
            (inner.refuse_unheld, inner.no_heap_records, learned)
        };
        let (learned, forgotten) = {
            let held = self.held.lock().unwrap();
            held_commits(&learned, |at| held.commit_of(at))
        };
        // A program learns only once its wide entry is made, so here the
        // entry that will read them is known.
        let reads_learned =
            |wide: &Option<Pipeline>| wide.as_ref().is_some_and(|w| w.reads_learned);
        let in_table = reads_learned(&wide);
        // The heap records at the root constants' indexes, read once a
        // dispatch, before any attempt (docs/shader-draw-form.md §12.4
        // step 52).
        let started = Instant::now();
        let (indexes, past_cap) = match named_heap.filter(|_| !no_heap_records) {
            Some(_) => heap_indexes(launch, dispatch),
            None => (Vec::new(), 0),
        };
        let (heap_buffers, not_taken) = match named_heap {
            Some(heap) if !indexes.is_empty() => self.heap_buffers(heap, &indexes),
            _ => (Vec::new(), Vec::new()),
        };
        let heap_read = started.elapsed();
        // Every attempt's walk, timed with the reads.
        let heap_walked = std::cell::Cell::new(Duration::ZERO);
        let most = match wide {
            Some(_) => COMPUTE_REGIONS,
            None => COMPUTE_REGIONS_FIRST,
        };
        // Buffers, then regions for them; a step refused is why the
        // dispatch is refused. One of regions or a table says whether a wider
        // entry would lift it.
        enum Refused {
            Descriptor(DescriptorRefusal),
            Table(RegionRefusal, bool),
            Regions(RegionRefusal, bool),
        }
        let attempt = |most: usize, non_buffer: &[(u8, u16)]| {
            let buffers = dispatch_buffers(&facts.table_slots, non_buffer, dispatch)
                .map_err(Refused::Descriptor)?;
            // One held lock for every lookup, let go before any region is
            // opened (docs/shader-draw-form.md §12.4 step 48).
            let (buffers, passed_over) = if refuse_unheld {
                (buffers, Vec::new())
            } else {
                let held = self.held.lock().unwrap();
                without_unheld(buffers, |at| held.region_of(at).is_some())
            };
            let address = dispatch_table_address(launch, dispatch)
                .ok_or(Refused::Table(RegionRefusal::NoTable, false))?;
            let first = self
                .writable_region(address)
                .map_err(|why| Refused::Table(why, false))?;
            // The view heap's region next, when the launch names the heap
            // and the table's region does not hold it; `dispatch_sgprs`
            // refused a launch naming an unbound heap. Then each other
            // table's, before any buffer's could serve its low half. Not
            // liftable: the slot survey cannot help.
            let given = table_regions(
                vec![GivenRegion {
                    region: first,
                    opened_for: OpenedFor::Table,
                }],
                &tables,
                named_heap,
                most,
                |at| self.writable_region(at),
                written_span,
            )
            .map_err(|refusal| {
                let wider = wants_wider(&refusal, most, COMPUTE_REGIONS);
                Refused::Table(regions_refusal(refusal, written_span), wider)
            })?;
            // Each named buffer is given the regions of the commits it runs
            // through that none given holds, up to those the launch block
            // holds.
            let given = dispatch_regions(
                given,
                &buffers,
                most,
                |at| self.writable_region(at),
                written_span,
            )
            .map_err(|refusal| {
                let wider = wants_wider(&refusal, most, COMPUTE_REGIONS);
                Refused::Regions(regions_refusal(refusal, written_span), wider)
            })?;
            // Then those of the commits the program's stops named that
            // its table cannot hold, then the held
            // commits each heap record's buffer runs through, never
            // refused; each lookup takes the held lock alone, as each open
            // does (docs/shader-draw-form.md §12.4 steps 56, 123 and 52).
            // All are timed as the walk.
            let walking = Instant::now();
            let learned_given = |given| {
                learned_regions(
                    given,
                    &learned,
                    in_table,
                    most,
                    |at| self.held.lock().unwrap().commit_of(at),
                    |at| self.heap_record_region(at),
                    written_span,
                )
            };
            let mut taught = learned_given(given);
            let mut walk = heap_record_regions(
                std::mem::take(&mut taught.given),
                &heap_buffers,
                most,
                |at| self.held.lock().unwrap().region_of(at).is_some(),
                |at| self.heap_record_region(at),
                written_span,
            );
            // Once more, for those that share a pool page with a region the
            // walk gave, which the table cannot hold either.
            let after_walk = learned_given(std::mem::take(&mut walk.given));
            walk.given = after_walk.given;
            taught.regions += after_walk.regions;
            taught.wants_more |= after_walk.wants_more;
            heap_walked.set(heap_walked.get() + walking.elapsed());
            Ok((buffers, address, walk, passed_over, taught))
        };
        // The slots read as no buffer lift a slot read that holds no buffer
        // view, or a region opened for a buffer view in one; not a table
        // not read nor the tables' own regions.
        let liftable = |refused: &Refused| match refused {
            Refused::Descriptor(refusal) => refusal.raw.is_some(),
            Refused::Table(..) => false,
            Refused::Regions(..) => true,
        };
        let made_with = |most: usize| {
            with_non_buffer_slots(
                facts.surveyed.get().map(Vec::as_slice),
                || {
                    // Once a program (`surveyed`), so each survey's cost is a
                    // line of the run.
                    let started = Instant::now();
                    let slots = facts.non_buffer_slots();
                    eprintln!(
                        "[graphics] resolve: compute program {program}: surveyed in {:?} for slots read as no buffer: {slots:?}",
                        started.elapsed()
                    );
                    slots
                },
                liftable,
                |non_buffer| attempt(most, non_buffer),
            )
        };
        let mut made = made_with(most);
        if facts.dumped {
            self.tables_wanted_once(program, &facts, dispatch);
        }
        // Past the default entry's regions after the survey: its wide
        // entry is made (aside, on a compile worker) and used once made.
        let mut wide = wide;
        if let Err(Refused::Regions(why, true) | Refused::Table(why, true)) = made {
            self.memory_refused_once(Subject::Program(program), why);
            let widened = self.draws.lock().unwrap().widen(program, &facts);
            match widened {
                Ok(pipeline) => {
                    wide = Some(pipeline);
                    made = made_with(COMPUTE_REGIONS);
                }
                // Not made: refused as before, its PastMost line said.
                Err(Unresolved::PipelineNotMade) => return Err(Unresolved::Memory),
                Err(why) => return Err(why),
            }
        }
        // A heap record's buffer past the default entry's regions starts
        // the wide entry; until it is made the dispatch runs with what
        // fits, never refused for it (docs/shader-draw-form.md §12.4 step
        // 52): a second attempt that fails (title memory changed between
        // them) keeps the first.
        let wants_more =
            matches!(&made, Ok((_, _, walk, _, taught)) if walk.wants_more || taught.wants_more);
        if wants_more && wide.is_none() {
            let widened = self.draws.lock().unwrap().widen(program, &facts);
            if let Ok(pipeline) = widened {
                wide = Some(pipeline);
                let again = made_with(COMPUTE_REGIONS);
                if again.is_ok() {
                    made = again;
                }
            }
        }
        let (buffers, address, walk, passed_over, taught) =
            made.map_err(|refused| match refused {
                Refused::Descriptor(refusal) => {
                    // Keyed on the program, so another slot or value logs no more.
                    let mut inner = self.inner.lock().unwrap();
                    let said = inner.said.first(Said::Descriptor(program), |_| {
                        format!("compute program {program}: {refusal}")
                    });
                    if let Some(line) = said {
                        eprintln!("[graphics] resolve: {line}");
                    }
                    Unresolved::ComputeDescriptor
                }
                Refused::Table(why, _) | Refused::Regions(why, _) => {
                    self.memory_refused_once(Subject::Program(program), why);
                    Unresolved::Memory
                }
            })?;
        // A record given part of its span or none of it, over held memory,
        // is the hatch; one in no held commit, not taken, or past the
        // cap is a plain count (docs/shader-draw-form.md §12.4 step 52).
        let unheld = walk.ended(|end| end == WalkEnd::Unheld);
        let heap_records = HeapRecordCounts {
            regions: walk.regions as u64,
            partly: walk.ended(WalkEnd::partly) as u64,
            not_given: (not_taken.len() + unheld + past_cap) as u64,
        };
        let WalkedRegions { given, ends, .. } = walk;
        let (base, len) = (given[0].region.base, given[0].region.len);
        // Once, after the last region is given: a commit in both would be
        // bound for writing and for reading in one dispatch.
        let in_table = reads_learned(&wide);
        let tabling = Instant::now();
        let table = if in_table && !learned.is_empty() {
            self.learned_opened(Subject::Program(program), learned, &given)
        } else {
            Vec::new()
        };
        let mut tabled = tabling.elapsed();
        // A dispatch that fits in three regions and reads no learned commit
        // runs on the default entry, also once the wide one is made.
        let count = entry_regions(
            given.len(),
            !table.is_empty(),
            wide.is_some(),
            COMPUTE_REGIONS_FIRST,
            COMPUTE_REGIONS,
        );
        let pipeline = match wide {
            Some(wide) if count == COMPUTE_REGIONS => wide,
            _ => pipeline,
        };
        debug_assert!(given.len() <= count, "regions past the entry's");
        let regions: Vec<Region> = (0..count)
            .map(|n| {
                given.get(n).map_or(Region::NONE, |g| Region {
                    base: g.region.base,
                    dwords: g.region.dwords,
                })
            })
            .collect();
        let groups = groups_in_all(dispatch.groups).ok_or(Unresolved::ComputeGroups)?;
        let what = Subject::Program(program);
        // The headers the waves search are made from what a stop's report
        // is judged against, so neither holds a commit the other does not.
        let told = Given {
            regions: given.iter().map(|g| written_span(&g.region)).collect(),
            table: in_table.then(|| table.iter().map(Opened::span).collect()),
        };
        let read: Vec<_> = (told.table.iter().flat_map(|table| table.iter()))
            .map(|&span| commit_region(span))
            .collect();
        // The waves load a T#'s address through the table too, where no
        // region gives it; only a region answers a 32-bit address.
        let images = self.images(
            what,
            &facts.images,
            &sgprs,
            ([&regions[..], &read[..]], regions.len()),
            STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        let mut inner = self.inner.lock().unwrap();
        // Made before any ring space is taken: it is what can fail. A
        // dispatch of 0 groups runs no pass but still gets a buffer, as a
        // buffer of 0 bytes cannot be made.
        let pass = groups.clamp(1, COMPUTE_GROUPS_PER_PASS);
        // Each group's waves have a state each (§12.4 step 35).
        let waves = u64::from(pass)
            .checked_mul(facts.waves_a_group as u64)
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::WaveCount))?;
        let bytes = compute_waves_bytes(waves, facts.wave_dwords)
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::WavesBytes))?;
        let waves = self.waves(&mut inner, what, bytes)?;
        let image_table = self.image_table(&mut inner, what, &facts.images, &images)?;
        let wide = count == COMPUTE_REGIONS;
        let tabling = Instant::now();
        let learned = match wide {
            true => {
                let views: Vec<_> = table.iter().map(|commit| (commit, commit.span())).collect();
                let first = inner.views_taken(what, views.len())?;
                Some(self.commit_table(first, &views))
            }
            false => None,
        };
        tabled += tabling.elapsed();
        // One piece for all its passes, so a dispatch refused for room
        // takes none.
        let firsts = compute_passes(groups).map(|(first, _)| first);
        let (mut blocks, block_dwords) =
            compute_pass_launches(&sgprs, &regions, firsts, group_sgpr, dispatch.groups, &read);
        let passes = blocks.len() / block_dwords;
        give_images(&mut blocks, passes, &image_words(&images), &[]);
        let at = inner
            .compute_launch
            .write(&blocks)
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::LaunchRing))?;
        let launches = (inner.compute_launch.address + at..)
            .step_by(block_dwords * std::mem::size_of::<u32>());
        let passes: Vec<_> = compute_passes(groups)
            .zip(launches)
            .map(|((_, groups), launch)| MeshPass { launch, groups })
            .collect();
        let slots = facts.stop_names[0].len();
        // A wide entry reports a missed address after its slots (§12.4
        // step 56).
        let miss = if wide { MISS_DWORDS } else { 0 };
        let stops_at = inner
            .stops
            .write(&vec![0; slots + miss])
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::StopsRing))?;
        inner.learned_counts.given += taught.regions as u64;
        if !table.is_empty() {
            let walked = heap_walked.get();
            inner.learned_counts.table(table.len(), tabled, walked);
        }
        for base in forgotten {
            inner.learned.forget(Learner::Program(program), base);
        }
        if inner.said.first_time(Said::Made(program)) {
            let more: Vec<_> = given
                .iter()
                .enumerate()
                .skip(1)
                .map(|(n, g)| {
                    let (base, len) = written_span(&g.region);
                    format!("region {n} {base:#x}+{len:#x} {}", g.opened_for)
                })
                .collect();
            // A heap the table's region holds: said so, as region 0's.
            let heap_in_first = named_heap
                .filter(|_| !given.iter().any(|g| g.opened_for == OpenedFor::ViewHeap))
                .map(|heap| format!(", view heap {} in region 0", heap_span(heap)))
                .unwrap_or_default();
            let more = if more.is_empty() {
                "no region 1".to_string()
            } else {
                more.join(", ")
            };
            let said: Vec<_> = buffers
                .iter()
                .map(|b| {
                    let access = match (b.title_written, b.view.writable) {
                        (true, _) => "title-written",
                        (false, true) => "writable",
                        (false, false) => "read only",
                    };
                    format!(
                        "table {} slot {} {:#x}+{:#x} {access}",
                        b.parameter,
                        b.slot,
                        b.view.address,
                        b.view.bytes()
                    )
                })
                .collect();
            eprintln!(
                "[graphics] resolve: {what}: first made dispatch: groups {:?} in {} passes, region 0 {base:#x}+{len:#x} from the table at {address:#x}{heap_in_first}, {more}, buffers [{}]{}",
                dispatch.groups,
                passes.len(),
                said.join(", "),
                tables_said(dispatch.tables_read, &facts.table_slots)
            );
            let heads: Vec<_> = buffers
                .iter()
                .map(|b| {
                    format!(
                        "{what}: after its first made dispatch, root table {} slot {} buffer at {:#x}",
                        b.parameter, b.slot, b.view.address
                    )
                })
                .collect();
            inner.readbacks.extend(
                heads
                    .iter()
                    .zip(&buffers)
                    .map(|(head, b)| (head.clone(), b.view.address)),
            );
            // Whole buffers only under the dump switch: a summary reads up
            // to `SUMMARY_BYTES_MAX` a buffer, each address once.
            if facts.dumped {
                let mut summarized = HashSet::new();
                inner.summaries.extend(
                    heads
                        .into_iter()
                        .zip(&buffers)
                        .filter(|(_, b)| summarized.insert(b.view.address))
                        .map(|(head, b)| {
                            (head, b.view.address, b.view.bytes(), record_bytes(&b.view))
                        }),
                );
                if let Some(heap) = named_heap {
                    inner
                        .heap_reads
                        .push((what, heap, dispatch.constants.clone()));
                }
            }
        }
        inner.push_pending(Pending {
            at: stops_at,
            what,
            work: PieceWork::Dispatch {
                groups,
                passes: passes.len(),
            },
            stages: COMPUTE_STAGES,
            stop_slots: [slots, 0, 0],
            stop_names: facts.stop_names.clone(),
            report: Some(StopReport {
                learner: Learner::Program(program),
                not_given: [Some(facts.not_given_stops.clone()), None],
                given: wide.then_some(told),
            }),
            targets: None,
            first_made: false,
        });
        let stops = inner.stops.address + stops_at;
        let placeholder = inner.any_unwritten(texels_read(&facts.images, &images));
        let all = images.iter().all(Option::is_some);
        let (read, stored) = images.split_at(images_read(&facts.images));
        let loaded = any_loaded(read.iter().flatten());
        let footprint_assumed = any_sampled(read.iter().flatten());
        let stored = inner.stored(
            &mut self.viewed.lock().unwrap(),
            stored.iter().flatten(),
            all,
        );
        // Once a program, at its first made dispatch that found a heap
        // record's buffer: the regions opened for each.
        let say_heap =
            !heap_buffers.is_empty() && inner.said.first_time(Said::HeapRecords(program));
        let heap_opened: Vec<_> = given
            .iter()
            .filter(|_| say_heap)
            .filter_map(|g| match g.opened_for {
                OpenedFor::HeapRecord(index) => Some((index, (g.region.base, g.region.len))),
                _ => None,
            })
            .collect();
        let mut opened = given.into_iter().map(|g| {
            // SAFETY: live buffers: these clones hold them, and no free
            // closes their heaps while the execute holds the replay lock.
            let at = unsafe { g.region.buffer.GetGPUVirtualAddress() };
            (g.region.buffer, at)
        });
        // `dispatch_regions` gives the table's region first, always.
        let (region, memory) = opened.next().ok_or(Unresolved::Memory)?;
        // Past the last refusal here, and said with the lock let go: the
        // line walks the title's pages (docs/shader-draw-form.md §12.4
        // step 48).
        let say_unheld =
            !passed_over.is_empty() && inner.said.first_time(Said::UnheldSlots(program));
        if !indexes.is_empty() {
            Self::time_heap_reads(
                &mut inner.heap_reads_timed,
                indexes.len(),
                heap_read,
                heap_walked.get(),
            );
        }
        drop(inner);
        if say_unheld {
            eprintln!(
                "[graphics] resolve: {what}: named slots in no held commit passed over, given no region: {}",
                unheld_said(&passed_over)
            );
        }
        if say_heap {
            // At most COVERING_COMMITS_MOST lookups a record, once a
            // program, under one held lock; said after it.
            let lines: Vec<_> = {
                let held = self.held.lock().unwrap();
                heap_buffers
                    .iter()
                    .zip(&ends)
                    .map(|(b, &ended)| {
                        let spans: Vec<_> = heap_opened
                            .iter()
                            .filter(|(index, _)| *index == b.index)
                            .map(|&(_, span)| span)
                            .collect();
                        let covers =
                            covering(b.view.address, b.view.bytes(), |at| held.region_of(at));
                        heap_record_line(b, &spans, ended, covers)
                    })
                    .collect()
            };
            let not_taken: Vec<_> = not_taken.iter().map(NotTaken::said).collect();
            eprintln!(
                "[graphics] resolve: {what}: {}; records not taken [{}]; {past_cap} more indexes past the {HEAP_RECORDS_READ} read",
                lines.join("; "),
                not_taken.join("; ")
            );
        }
        Ok(ComputeArguments {
            pipeline,
            region,
            memory,
            more: opened.collect(),
            regions: count,
            waves,
            stops,
            passes,
            images: image_table,
            learned,
            learned_read: table.iter().map(|c| c.gpu_address(c.base)).collect(),
            stored,
            slots_passed_over: passed_over.len() as u64,
            heap_records,
            assumes: MadeDispatch {
                placeholder,
                loaded,
                footprint_assumed,
                ..facts.assumes
            },
        })
    }

    fn image_heap(&self) -> Option<ID3D12DescriptorHeap> {
        Some(self.images.clone())
    }

    fn probe(&self, draw: &Bindings) -> Option<replay::Probe> {
        let n = {
            let mut inner = self.inner.lock().unwrap();
            if inner.probes_left == 0 {
                return None;
            }
            if !inner.probed_descriptions.insert(draw.description) {
                inner.last_image = None;
                return None;
            }
            inner.probes_left -= 1;
            inner.probed += 1;
            inner.probed
        };
        // The pipeline was asked for before the draw was made. Taken with
        // the inner lock released, as `arguments` takes them.
        let Some(blend) = self
            .draws
            .lock()
            .unwrap()
            .facts(draw.description)
            .map(|f| f.blend)
        else {
            eprintln!(
                "[graphics] resolve: description {}: probe {n}: no draw facts",
                draw.description
            );
            return None;
        };
        let mut inner = self.inner.lock().unwrap();
        let mut textures = Vec::new();
        for target in &draw.targets {
            // A target of one slice, so its level's number is the
            // subresource's.
            let (resource, mip) = (target.view.resource, target.view.mip);
            let what = format!("target {resource:#x} mip level {mip}");
            match inner.texture_in(texture_key(target), mip) {
                Some((texture, state)) => textures.push((what, texture, mip, state)),
                None => eprintln!(
                    "[graphics] resolve: description {}: probe {n}: {what}: no texture in a known state",
                    draw.description
                ),
            }
        }
        let image = inner.last_image.take().map(|(key, image)| {
            if image.resource == 0 {
                // Loaded: its texels are the title's own bytes.
                return image;
            }
            let what = format!("sampled {:#x} {}", image.base, image.level());
            let number = subresource((key, image.mip, image.slice));
            let found = number.and_then(|number| Some((number, inner.texture_in(key, number)?)));
            match found {
                Some((number, (texture, state))) => textures.push((what, texture, number, state)),
                None => eprintln!(
                    "[graphics] resolve: description {}: probe {n}: {what}: no texture in a known state",
                    draw.description
                ),
            }
            image
        });
        let line = probe_line(n, draw, &blend, image);
        Some(replay::Probe { n, line, textures })
    }

    fn stopped(&self, stops: u64) -> bool {
        let inner = self.inner.lock().unwrap();
        let piece = stops
            .checked_sub(inner.stops.address)
            .and_then(|at| inner.pending_at.get(&at))
            .map(|&n| &inner.pending[n]);
        // A piece not pending is not known to have run: taken as stopped.
        piece.map_or(true, |p| {
            let (counts, _) = p.read_back(&inner.stops);
            stops_reached(&counts) != 0
        })
    }

    fn learned_from_stop(&self) -> u64 {
        std::mem::take(&mut self.inner.lock().unwrap().learned_unreported)
    }

    fn pending_lines(&self, last: usize, ran: usize) -> Vec<String> {
        let inner = self.inner.lock().unwrap();
        let pieces: Vec<_> = inner
            .pending
            .iter()
            .map(|p| (piece_name(p), p.work))
            .collect();
        last_piece_lines(&pieces, last, ran)
    }

    fn pending_count(&self) -> usize {
        self.inner.lock().unwrap().pending.len()
    }

    fn ran(&self) -> StopsRead {
        let mut inner = self.inner.lock().unwrap();
        let pending = std::mem::take(&mut inner.pending);
        inner.pending_at.clear();
        let mut read = StopsRead::default();
        // The addresses wide dispatches and draws that learn reported, looked
        // up with `inner` let go (§12.4 steps 56 and 134).
        let mut misses = Vec::new();
        for draw in &pending {
            let (counts, reported) = draw.read_back(&inner.stops);
            read += StopsRead::of(&counts, draw.stop_slots);
            for address in draw.missed(&counts, reported) {
                match draw.report.as_ref().map(|r| (r.learner, &r.given)) {
                    Some((learner, Some(given))) => misses.extend(
                        address.map(|address| (learner, draw.what, address, given.clone())),
                    ),
                    _ => inner.learned_counts.default_stopped += 1,
                }
            }
            let lines = draw.reached(&counts);
            // Made only the first time: most draws and dispatches stop
            // nowhere, at every execute.
            if lines.is_empty() {
                if let Some(line) = inner
                    .said
                    .first(Said::Unreached(draw.what), Said::to_string)
                {
                    eprintln!("[graphics] resolve: {line} (0 lanes, first draw)");
                }
            }
            for (line, lanes) in lines {
                // Logged once a reason; the first draw's count says how
                // many lanes ran (millions: the pixel entry ran screen-wide).
                if inner.logged.insert(line.clone()) {
                    eprintln!("[graphics] resolve: {line} ({lanes} lanes, first draw)");
                }
            }
        }
        inner.executes += 1;
        // A placeholder target is filled again in the next execute, so a
        // capture of any frame shows what that frame's draws wrote.
        inner.filled.clear();
        let execute = inner.executes;
        (inner.image_views, inner.draws_views) = (0, 0);
        (inner.draws_table, inner.draws_spans) = (None, None);
        inner.launch.free(execute);
        inner.compute_launch.free(execute);
        inner.stops.free(execute);
        inner.retired.clear();
        // Read with `inner` let go: `title_dwords` takes the held lock.
        let readbacks = std::mem::take(&mut inner.readbacks);
        let summaries = std::mem::take(&mut inner.summaries);
        let heap_reads = std::mem::take(&mut inner.heap_reads);
        drop(inner);
        self.loaded.lock().unwrap().ran();
        self.learn(misses);
        // Checked at every execute: `given` and `default_stopped` grow
        // with no report to learn from.
        let mut inner = self.inner.lock().unwrap();
        let counts = inner.learned_counts;
        if passed_log_mark(inner.learned_logged, counts.total()) {
            inner.learned_logged = counts.total();
            eprintln!("[graphics] replay: {counts}");
        }
        let counts = inner.draws_learned;
        if passed_log_mark(inner.draws_learned_logged, counts.total()) {
            inner.draws_learned_logged = counts.total();
            eprintln!("[graphics] replay: {}", counts.draws_line());
        }
        drop(inner);
        // Once an execute, so at most one graphics create here (§12.4 step
        // 59).
        self.draws
            .lock()
            .unwrap()
            .finish_wanted(&*self.descriptions);
        for (head, address) in readbacks {
            let line = match self.title_dwords::<READBACK_DWORDS>(address) {
                Ok((_, dwords)) => format!("{head} reads {dwords:?}"),
                Err(why) => format!("{head} not read: {why}"),
            };
            eprintln!("[graphics] resolve: {line}");
        }
        for (head, address, bytes, record) in summaries {
            self.log_summary(&head, address, bytes, record);
        }
        for (what, heap, constants) in heap_reads {
            self.log_heap_records(what, heap, &constants);
        }
        read
    }
}

impl DrawResolver {
    /// Learns the held commit at each address `misses` reported, by its
    /// learner and what its dispatch or draw was given
    /// (docs/shader-draw-form.md §12.4 steps 56 and 134): one held lookup
    /// each, with `inner` let go; a line once a program or description and
    /// outcome. Takes the held lock, then `inner`, never both.
    fn learn(&self, misses: Vec<Reported>) {
        if misses.is_empty() {
            return;
        }
        let commits: Vec<_> = {
            let held = self.held.lock().unwrap();
            misses
                .iter()
                .map(|(_, _, at, _)| held.region_of(*at))
                .collect()
        };
        let mut inner = self.inner.lock().unwrap();
        for ((learner, what, address, given), commit) in misses.into_iter().zip(commits) {
            let miss = inner.learned.missed(learner, address, &given, |_| commit);
            match learner {
                Learner::Program(_) => inner.learned_counts.add(miss),
                Learner::Draws => inner.draws_learned.add(miss),
            }
            // Counted only when later dispatches or draws are given it.
            inner.learned_unreported += u64::from(miss.taught() && !inner.no_learned);
            if inner
                .said
                .first_time(Said::Miss(what, std::mem::discriminant(&miss)))
            {
                let kept = inner.learned.of(learner).len();
                eprintln!(
                    "[graphics] resolve: {what}: {}",
                    miss_line(address, miss, kept, given.most_kept(learner))
                );
            }
        }
    }

    /// [`Unresolved::MeshFaultGuard`] for a mesh `draw` whose targets are
    /// the signature every device loss followed, unless the guard is off;
    /// a line once a description (docs/shader-draw-form.md §12.4 step 64).
    /// Checked before any ring space or `waves` buffer is taken, and after
    /// the pipeline is made, so its compile lines stay in the log.
    fn fault_guarded(&self, draw: &Bindings) -> Result<(), Unresolved> {
        let Some(why) = mesh_fault_guard(draw) else {
            return Ok(());
        };
        let mut inner = self.inner.lock().unwrap();
        if inner.unguarded {
            return Ok(());
        }
        inner.log_once(format!(
            "description {}: mesh draw refused by the fault guard (ANACONDA_MESH_FAULT_GUARD=0 makes it)",
            draw.description
        ));
        Err(why)
    }

    /// [`Resolve::arguments`] and [`Resolve::mesh_arguments`]: a mesh
    /// draw's passes come with its arguments, whose launch block is the
    /// first pass's.
    fn argued(&self, work: Work<'_>) -> Result<(Arguments, Option<Passes>), Unresolved> {
        let draw = work.bindings();
        // The pipeline was asked for first, which kept its facts.
        let facts = self
            .draws
            .lock()
            .unwrap()
            .facts(draw.description)
            .cloned()
            .ok_or(Unresolved::Pipeline)?;
        if let Some(why) = target_refusal(&facts, draw) {
            return Err(why);
        }
        if matches!(work, Work::Mesh(_)) {
            self.fault_guarded(draw)?;
        }
        // A mesh draw is made only under a mesh pipeline, which fetches
        // nothing.
        let wave_dwords = match work {
            Work::Draw(_) => None,
            Work::Mesh(_) => Some(facts.wave_dwords.ok_or(Unresolved::MeshDispatch)?),
        };
        let fetched = match work {
            Work::Draw(drawn) => fetch_buffers(&facts, drawn).inspect_err(|_| {
                self.log_fetch_refused(&facts, drawn);
            })?,
            Work::Mesh(_) => Vec::new(),
        };
        let launch = match &facts.launch {
            Ok(launch) => launch,
            Err(why) => {
                let line = format!("description {}: launch not taken: {why}", draw.description);
                self.inner.lock().unwrap().log_once(line);
                return Err(Unresolved::LaunchSgprs);
            }
        };
        let (sgprs, view) = launch_sgprs(launch, draw).inspect_err(|_| {
            let line = format!(
                "description {}: launch {launch} not filled from root views {:?}, constants {:?} and tables {:?}, {} view heap bound",
                draw.description,
                draw.views.keys().collect::<Vec<_>>(),
                draw.constants.keys().collect::<Vec<_>>(),
                draw.tables.keys().collect::<Vec<_>>(),
                if draw.view_heap.is_some() { "a" } else { "no" }
            );
            self.inner.lock().unwrap().log_once(line);
        })?;
        let address = memory_address(view, fetched.first().map(|(buffer, _)| buffer));
        let assumed = launch
            .sources
            .iter()
            .any(|s| matches!(s.kind, SourceKind::Unknown { .. }));
        if assumed || address.is_none() {
            let line = format!(
                "description {}: launch {launch} drawn with unknown kinds as 0{}",
                draw.description,
                if address.is_none() {
                    " and no root view or buffer, so memory reads nothing"
                } else {
                    ""
                }
            );
            self.inner.lock().unwrap().log_once(line);
        }
        self.log_tables(draw);
        // With no root view the block itself is bound as memory (a root
        // SRV cannot be null) under a region of 0 dwords, so no read
        // reaches it.
        let (memory, region) = match address {
            None => (None, Region { base: 0, dwords: 0 }),
            Some(address) => {
                let opened = self.held.opened_at(&self.device, address, Use::Read);
                let opened = match opened {
                    Ok(Some(opened)) => opened,
                    Ok(None) => {
                        let from = || {
                            draw.views
                                .iter()
                                .find(|(_, v)| Some(v.address) == view)
                                .map_or(MemoryFrom::FetchedVertexBuffer, |(&index, _)| {
                                    MemoryFrom::RootView(index)
                                })
                        };
                        self.no_region_once(draw.description, from, address);
                        return Err(Unresolved::Memory);
                    }
                    Err(e) => {
                        self.inner.lock().unwrap().log_once(e);
                        return Err(Unresolved::Memory);
                    }
                };
                let (base, len) = (opened.base, opened.len);
                // Several are given regions of their own, with the rest of a
                // wide draw's.
                if let [(buffer, _)] = &fetched[..] {
                    if let Some(why) = region_refusal(view, buffer, base, len) {
                        let line = format!(
                            "description {}: fetch region: the buffer at {:#x} size {} is not all inside the region {base:#x}+{len:#x} the root view at {:#x} chose",
                            draw.description,
                            buffer.address,
                            buffer.size,
                            view.unwrap_or_default()
                        );
                        // Keyed on the description, so another address logs
                        // nothing more.
                        let key = format!("fetch region {}", draw.description);
                        if self.inner.lock().unwrap().logged.insert(key) {
                            eprintln!("[graphics] resolve: {line}");
                        }
                        return Err(why);
                    }
                }
                let Some(dwords) = region_dwords(len) else {
                    let line = format!(
                        "description {}: memory: the region {base:#x}+{len:#x} is over 4 GiB",
                        draw.description
                    );
                    self.inner.lock().unwrap().log_once(line);
                    return Err(Unresolved::Memory);
                };
                run_sections().access(address, 0, Access::GpuRead);
                (Some(opened.gpu_address(base)), Region { base, dwords })
            }
        };
        let table = table_address(launch, draw);
        let first_len = u64::from(region.dwords) * DWORD_BYTES;
        if let Some(handle) = table.filter(|&h| table_shadowed(h, region.base, first_len)) {
            // Keyed on the description, so another handle logs nothing more.
            let key = Said::TableShadowed(draw.description);
            if self.inner.lock().unwrap().said.first_time(key) {
                eprintln!(
                    "[graphics] resolve: description {}: memory: the low half of the table {handle:#x} names a dword of the first region {:#x}+{first_len:#x}, which a wave reads before the table's",
                    draw.description, region.base
                );
            }
            return Err(Unresolved::Memory);
        }
        let (memory1, region1) = self
            .second_region(draw.description, table, region)
            .map_or((None, Region::NONE), |(memory1, region1)| {
                (Some(memory1), region1)
            });
        let first_two = [
            (memory.unwrap_or_default(), region),
            (memory1.unwrap_or_default(), region1),
        ];
        // Before any ring space or `waves` buffer is taken, as it can
        // refuse the draw.
        let given = facts
            .wide_slots
            .as_deref()
            .map(|slots| {
                let started = Instant::now();
                // shortcut: a draw is given one region to write, its
                // vertices' when its pixels store too, whose stores elsewhere
                // stop; give two when a run shows such a draw.
                let stores = (0..2).find_map(|stage| {
                    Some(Stores {
                        sgprs: &sgprs,
                        site: facts.written[stage].as_ref()?,
                        stage,
                        learns: facts.learns[stage].is_some(),
                    })
                });
                let slots_fetched = facts.fetch.iter().map(|fetch| fetch.slot);
                let several: Vec<_> = match &fetched[..] {
                    [] | [_] => Vec::new(),
                    several => slots_fetched
                        .zip(several.iter().map(|&(buffer, _)| buffer))
                        .collect(),
                };
                let given = self.given_regions(draw, launch, slots, &several, stores, first_two);
                let took = started.elapsed();
                self.inner.lock().unwrap().draw_regions.add(took);
                given
            })
            .transpose()?;
        let made = format!("made {}", draw.description);
        let first = !self.inner.lock().unwrap().logged.contains(&made);
        let fetch_lines = match work {
            Work::Draw(drawn) if first => {
                let assumed = facts.fetch.iter().zip(&fetched);
                let assumed = assumed.map(|(fetch, (buffer, _))| {
                    fetch_assumed_line(draw.description, fetch, buffer)
                });
                let mut lines = self.vertices_said(&facts, drawn);
                lines.extend(assumed);
                lines
            }
            _ => Vec::new(),
        };
        let buffers: Vec<_> = fetched.iter().map(|&(_, buffer)| buffer).collect();
        let regions = [region, region1];
        // What its wide entries read, or with none every entry; the other
        // entry of a draw with one reads the first two, which are `regions`.
        let (read, low) = match &given {
            Some(WideGiven { walked, low, .. }) => {
                (walked.given.iter().map(|g| g.region.1).collect(), *low)
            }
            None => (regions.to_vec(), regions.len()),
        };
        let subject = Subject::Description(draw.description);
        // After its regions: opening the one it stores to may let go
        // of a twin this would read.
        let learns = facts.learns.each_ref().map(Option::is_some);
        let learned = match learns {
            [false, false] => None,
            _ => Some(self.draws_table(subject)?),
        };
        let images = {
            let of = |stage: usize, state| {
                let learned = learned.as_ref().filter(|_| learns[stage]);
                let headers = learned.map_or(&[][..], |learned| &learned.headers);
                let (uses, given) = (&facts.images[stage], [&read[..], headers]);
                self.images(subject, uses, &sgprs, (given, low), state)
            };
            [
                of(0, STATE_NON_PIXEL_SHADER_RESOURCE),
                of(1, STATE_PIXEL_SHADER_RESOURCE),
            ]
        };
        let [vertex_words, pixel_words] = [0, 1].map(|stage: usize| image_words(&images[stage]));
        // One block for a draw; one for each pass of a mesh draw.
        let mask = launch.prim_mask_sgpr;
        let written = given.as_ref().and_then(|given| given.written.as_ref());
        let wide = |first| {
            let mut block = wide_draw_launch(&sgprs, mask, &read, low, &buffers, first);
            if let Some(&(n, _)) = written {
                give_written(&mut block, n);
            }
            block
        };
        let mut blocks: Vec<(Vec<u32>, u32)> = match work {
            Work::Draw(_) if given.is_some() => vec![(wide(0), 0)],
            Work::Draw(_) => vec![(draw_launch(&sgprs, mask, regions, buffers.first()), 0)],
            Work::Mesh(mesh) => mesh_passes(mesh.groups)
                .map(|(first, groups)| (wide(first), groups))
                .collect(),
        };
        for (block, _) in &mut blocks {
            give_images(block, 1, &vertex_words, &pixel_words);
        }
        let (starts, stop_dwords) = piece_parts(facts.stop_slots, [learns[0], learns[1], false]);
        let mut inner = self.inner.lock().unwrap();
        // Made before any ring space is taken: it is what can fail.
        let waves = match (work, wave_dwords) {
            (Work::Mesh(mesh), Some(wave_dwords)) => {
                // A draw of 0 groups runs no pass; it still gets a buffer,
                // as a buffer of 0 bytes cannot be made.
                let pass = mesh.groups.clamp(1, MESH_GROUPS_PER_PASS);
                let bytes = waves_bytes(pass, wave_dwords).ok_or_else(|| {
                    inner.arguments_refused(subject, ArgumentsRefusal::WavesBytes)
                })?;
                Some(self.waves(&mut inner, subject, bytes)?)
            }
            _ => None,
        };
        let mut tables = [None; 2];
        for (stage, table) in tables.iter_mut().enumerate() {
            let (uses, images) = (&facts.images[stage], &images[stage]);
            *table = self.image_table(&mut inner, subject, uses, images)?;
        }
        let mut launches = Vec::with_capacity(blocks.len());
        for (block, groups) in &blocks {
            let at = inner
                .launch
                .write(block)
                .ok_or_else(|| inner.arguments_refused(subject, ArgumentsRefusal::LaunchRing))?;
            launches.push(MeshPass {
                launch: inner.launch.address + at,
                groups: *groups,
            });
        }
        let stops_at = inner
            .stops
            .write(&vec![0; stop_dwords])
            .ok_or_else(|| inner.arguments_refused(subject, ArgumentsRefusal::StopsRing))?;
        let first_made = inner.logged.insert(made);
        if first_made {
            let what = match work {
                Work::Draw(drawn) => draw_work(drawn),
                Work::Mesh(mesh) => mesh_work(mesh),
            };
            eprintln!("[graphics] resolve: {}", made_line(draw, &what));
            for line in fetch_lines {
                eprintln!("[graphics] resolve: {line}");
            }
            if let Some(WideGiven {
                walked,
                low,
                buffers,
                written,
            }) = &given
            {
                let line = regions_line(*low, buffers, walked, read_span);
                eprintln!("[graphics] resolve: {subject}: {line}");
                if let Some((n, _)) = written {
                    eprintln!("[graphics] resolve: {subject}: it stores to region {n}");
                }
            }
            // One line a description: what its root constants index shows
            // whether they are indexes and the heap is the base (§12.4
            // step 104).
            if let Some(heap) = named_view_heap(&launch.sources, draw.view_heap) {
                let read = (subject, heap, draw.constants.clone());
                inner.heap_reads.push(read);
            }
        }
        inner.push_pending(Pending {
            at: stops_at,
            what: Subject::Description(draw.description),
            work: match work {
                Work::Draw(drawn) => PieceWork::Draw {
                    vertices: drawn.vertices,
                    instances: drawn.instances,
                },
                Work::Mesh(mesh) => PieceWork::Mesh {
                    groups: mesh.groups,
                    passes: launches.len(),
                },
            },
            stages: DRAW_STAGES,
            stop_slots: facts.stop_slots,
            stop_names: facts.stop_names.clone(),
            report: learned.as_ref().map(|learned| StopReport {
                learner: Learner::Draws,
                not_given: facts.learns.clone(),
                given: Some(Given {
                    regions: read.iter().map(|&region| read_span(&(0, region))).collect(),
                    table: Some(learned.spans.clone()),
                }),
            }),
            targets: Some(draw.targets.len()),
            first_made,
        });
        // A mip level nothing made has written holds none of the title's
        // texels.
        let named = facts.images.iter().zip(&images);
        let unwritten = named.flat_map(|(uses, images)| texels_read(uses, images));
        let unwritten = inner.any_unwritten(unwritten);
        // The pixel entry alone stores to images.
        let (pixel_read, stored) = images[1].split_at(images_read(&facts.images[1]));
        if inner.probes_left != 0 {
            // shortcut: of several images the pixel entry reads, the first
            // given one of a resource is probed.
            let image = pixel_read.iter().flatten().find_map(|image| {
                let key = image.key?;
                let loaded = image.views.is_some();
                let (mip, slice) = (image.view.mip, image.view.first_slice);
                let probed = ProbedImage {
                    base: image_base(image.words),
                    resource: key.0,
                    mip,
                    slice,
                    written: loaded || inner.written.contains(&(key, mip, slice)),
                };
                Some((key, probed))
            });
            inner.last_image = image;
        }
        let first = draw.targets.first().map(texture_key);
        // A draw with no colour target (a pipeline with no pixel shader,
        // §12.4 step 27) shows nothing: the last target shown stays.
        if first.is_some() {
            inner.shown = first;
        }
        let all = images.iter().flatten().all(Option::is_some);
        if all {
            inner.drew(&draw.targets);
        }
        let stored = inner.stored(
            &mut self.viewed.lock().unwrap(),
            stored.iter().flatten(),
            all,
        );
        let placeholder = placeholder(&facts, draw);
        // The target replay fills is this draw's first, not the one shown.
        let fill = inner.fill && placeholder && first.is_some_and(|key| inner.filled.insert(key));
        let [vertex_stops, pixel_stops, geometry_stops] =
            stage_stops(inner.stops.address + stops_at, facts.stop_slots, starts);
        // A mesh draw of 0 groups has no pass, so no block: the ring's base
        // stands in, as nothing reads it.
        let launch = launches
            .first()
            .map_or(inner.launch.address, |pass| pass.launch);
        let memory = memory.unwrap_or(launch);
        let bound = |n: usize| match &given {
            Some(given) => given.walked.given.get(n).map(|g| g.region),
            None => first_two.get(n).copied(),
        };
        let arguments = Arguments {
            // The header of a region not given says 0 dwords, so the
            // first's buffer stands in (a root SRV cannot be null).
            memory: std::array::from_fn(|n| match bound(n) {
                Some((at, region)) if region.dwords != 0 => at,
                _ => memory,
            }),
            launch,
            vertex_stops,
            pixel_stops,
            geometry_stops,
            approximate: true,
            fetch_assumed: !fetched.is_empty(),
            interpolation_assumed: facts.interpolates,
            placeholder: placeholder || unwritten,
            loaded: any_loaded(images.iter().flatten().flatten()),
            footprint_assumed: any_sampled(images.iter().flatten().flatten()),
            fill,
            store_depth_assumed: facts.store_depth_assumed,
            images: tables,
            stored,
            slots_passed_over: given.as_ref().map_or(0, |given| {
                given.walked.ended(|end| end != WalkEnd::Whole) as u64
            }),
            written: given.and_then(|given| Some(given.written?.1)),
            learned: learned.map(|learned| learned.bound),
        };
        Ok((arguments, waves.map(|waves| (waves, launches))))
    }

    /// The `waves` buffer, made or grown now to hold `bytes`, a pass of a
    /// mesh draw or a dispatch, `what`, in the unordered access state;
    /// [`Unresolved::Arguments`] when it cannot be made, the device's
    /// error logged once and `what`'s refusal once for each subject.
    fn waves(
        &self,
        inner: &mut Inner,
        what: Subject,
        bytes: u64,
    ) -> Result<ID3D12Resource, Unresolved> {
        if let Some((buffer, held)) = &inner.waves {
            if *held >= bytes {
                return Ok(buffer.clone());
            }
        }
        let mut desc = buffer_desc(bytes);
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let made = committed(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
        )
        .map_err(|e| format!("the waves buffer of {bytes} bytes: {e}"));
        let buffer = inner
            .logged_ok(made)
            .ok_or_else(|| inner.arguments_refused(what, ArgumentsRefusal::WavesBuffer))?;
        if let Some((old, _)) = inner.waves.replace((buffer.clone(), bytes)) {
            inner.retired.push(old);
        }
        Ok(buffer)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::blit::{blob_bytes, transition};
    use crate::gpu::draw::{
        compile, compute_pipeline, compute_root_signature, debug_errors_from, COMPUTE_IMAGE_ROOT,
        COMPUTE_WAVES_ROOT,
    };
    use crate::gpu::replay::Replayer;
    use crate::gpu::tiles::{read_back, run_once, HostPages, TILE_BYTES};
    use crate::gpu::timeline::tests::warp;
    use crate::gpu::title_memory::TitleHeaps;
    use crate::{Adapter, AdapterKind};
    use anaconda_harness::require_gpu;
    use anaconda_memory::list::barrier::{
        HostBarrier, TextureBarrier, ALL_SUBRESOURCES, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
        LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED,
        LAYOUT_UNORDERED_ACCESS, STATE_ALL_SHADER_RESOURCE, STATE_TEXTURE_READ,
    };
    use anaconda_memory::list::copy::Copied;
    use anaconda_memory::list::shader_view::fixture::{
        at_address, shaped_desc, shaped_unordered_desc, shaped_view_desc, texture_view_desc,
        texture_view_desc_at, unordered_texture_desc, DIMENSION, MIP_LEVELS, MOST_DETAILED_MIP,
    };
    use anaconda_memory::list::shader_view::TextureView;
    use anaconda_memory::list::target::{fixture, CLEAR_DEPTH, CLEAR_STENCIL, READ_ONLY_DEPTH};
    use anaconda_memory::list::{Command, Recording};
    use anaconda_memory::GpuMemory;
    use anaconda_shader::{
        IMAGE_REGISTER, INTEGER_IMAGE_REGISTER, PROFILE, WRITABLE_IMAGE_REGISTER,
        WRITABLE_INTEGER_IMAGE_REGISTER,
    };
    use std::cell::RefCell;
    use windows::core::Interface;
    use windows::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };

    pub(in crate::gpu) struct NoDescriptions;

    impl Descriptions for NoDescriptions {
        fn make(
            &self,
            description: usize,
            _make: &mut dyn FnMut(&anaconda_memory::DrawPipeline<'_>) -> Result<usize, String>,
        ) -> Result<usize, String> {
            Err(format!("no description {description}"))
        }
    }

    /// The title address of the target of resource `n`.
    fn address_of(n: u64) -> u64 {
        n << 16
    }

    /// The target the view description `view` makes of resource `n`, a
    /// texture of two mip levels in `format` that allows unordered access.
    fn target(n: u64, kind: TargetKind, format: u32, view: &[u8]) -> Target {
        let desc = fixture::with_flags(fixture::texture_desc(format, 1, 2), 4);
        let view = TargetView::checked(kind, n, view, &desc).unwrap();
        Target {
            handle: 0x40,
            view,
            resource: desc.try_into().unwrap(),
            address: address_of(n),
        }
    }

    fn resolver(gpu: &Arc<GpuContext>) -> DrawResolver {
        let draws = Arc::new(Mutex::new(DrawPipelines::new(gpu.device().clone())));
        let none = Arc::new(NoDescriptions);
        DrawResolver::new(gpu.clone(), none, BTreeSet::new(), draws, Arc::default()).unwrap()
    }

    /// A barrier of `parts` of `resource` to `after`.
    fn move_to(resource: u64, parts: Parts, after: u32) -> Barrier {
        let before = STATE_RENDER_TARGET;
        Barrier {
            resource,
            parts,
            kind: HostBarrier::Transition { before, after },
        }
    }

    /// Every subresource of `resource` as `resolver` holds it, or else of
    /// [`viewed`]'s and [`target`]'s two mip levels.
    fn whole(resolver: &DrawResolver, resource: u64) -> Parts {
        let inner = resolver.inner.lock().unwrap();
        let held = inner.kept.get(&resource).map(|kept| kept.counts);
        Parts::all(held.unwrap_or_else(|| counts_of(&viewed(1, RGBA8, 0))))
    }

    /// The counts of `viewed`'s texture.
    fn counts_of(viewed: &Viewed) -> PartCounts {
        PartCounts::of(&viewed_key(viewed).1).unwrap()
    }

    /// What `resolver` holds for a barrier of all of `resource` to `after`.
    fn barrier(resolver: &DrawResolver, resource: u64, after: u32) -> Option<replay::Held> {
        resolver.resource(&move_to(resource, whole(resolver, resource), after))
    }

    /// The states `resolver` holds what `barrier` names in.
    fn states_of(resolver: &DrawResolver, barrier: &Barrier) -> Vec<Option<u32>> {
        resolver.states(barrier.resource, barrier.parts)
    }

    /// The state `resolver` holds all of `resource` in.
    fn held_in(resolver: &DrawResolver, resource: u64) -> Option<u32> {
        let asked = move_to(resource, whole(resolver, resource), 0);
        let states = states_of(resolver, &asked);
        assert!(
            states.iter().all(|state| *state == states[0]),
            "{states:x?}"
        );
        states[0]
    }

    fn made(held: Option<replay::Held>) -> bool {
        matches!(held, Some(replay::Held::Made(_)))
    }

    /// What `resolver` gives a shader that uses an image in the state `used`
    /// for the T# of a view in `format` of level `mip` of `viewed`.
    fn given(
        resolver: &DrawResolver,
        viewed: &Viewed,
        (format, mip): (u32, u32),
        used: u32,
    ) -> Result<GivenImage, String> {
        let view = unordered_texture_desc(format, mip);
        let (resource, desc) = (viewed.resource, &viewed.desc);
        let view = TextureView::unordered(resource, viewed.address, &view, desc).unwrap();
        let mut inner = resolver.inner.lock().unwrap();
        let used = (used, [false; 2], Shape::Plane, Texels::Either);
        resolver.image_named(&mut inner, 0, view.texture.words(), used)
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 83): a T# of one
    /// mip level gets a view of that level, and the level counts as
    /// written only when a draw drew to it, and not once the title put the
    /// resource in unordered access.
    #[test]
    fn a_sampled_mip_level_is_drawn_to_by_its_own_draws_until_unordered_access() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let target = target(
            1,
            TargetKind::RenderTarget,
            RGBA8,
            &fixture::render_target_desc(RGBA8, 1),
        );
        assert!(resolver.render_target(&target).is_some());
        let viewed = Viewed {
            resource: 1,
            address: address_of(1),
            desc: target.resource,
        };
        let level = |mip| {
            given(
                &resolver,
                &viewed,
                (RGBA8, mip),
                STATE_PIXEL_SHADER_RESOURCE,
            )
        };
        let written = |mip| {
            let level = level(mip).unwrap();
            !resolver.inner.lock().unwrap().any_unwritten([&level])
        };
        // In the render target state no pixel shader reads it.
        assert!(level(1).is_err());
        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        resolver.inner.lock().unwrap().drew(&[target]);
        let named = [0, 1].map(|mip| level(mip).unwrap());
        let named = named.map(|image| (image.key.unwrap(), image.view.mip));
        assert_eq!(named, [0, 1].map(|mip| (viewed_key(&viewed), mip)));
        assert_eq!([0, 1].map(written), [false, true]);
        resolver.opened_unordered(2);
        assert!(written(1), "another resource");
        resolver.opened_unordered(1);
        assert!(!written(1));
    }

    /// An image a program declares as one of `shape`.
    fn image_use(shape: Shape, stored: bool, any_level: bool) -> ImageUse {
        ImageUse {
            site: ImageSite::through(0, true, 0),
            shape,
            stored,
            texels: Texels::Either,
            sampled: any_level,
            levels: any_level,
        }
    }

    /// The first `N` dwords of the buffer `seen` after the compute program of
    /// the declarations and the body `hlsl`, given `images` for `uses`; the
    /// barriers `first` are recorded before it.
    fn ran<const N: usize>(
        gpu: &GpuContext,
        resolver: &DrawResolver,
        (uses, images): (&[ImageUse], &[Option<GivenImage>]),
        first: &[D3D12_RESOURCE_BARRIER],
        [declared, body]: [&str; 2],
    ) -> [u32; N] {
        let bytes = 4 * N;
        let inner = &mut resolver.inner.lock().unwrap();
        let table = resolver.image_table(inner, Subject::Program(0), uses, images);
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: table.unwrap().unwrap(),
        };
        let hlsl = format!(
            "{declared} RWByteAddressBuffer seen : register(u0); \
             [numthreads(1, 1, 1)] void main() {{ {body} }}"
        );
        let device = gpu.device();
        let code = compile(&hlsl, "main", PROFILE).unwrap();
        let stores = uses.iter().any(|image| image.stored);
        let root = compute_root_signature(device, COMPUTE_REGIONS_FIRST, stores).unwrap();
        let pipeline = compute_pipeline(device, &root, blob_bytes(&code)).unwrap();
        let mut desc = buffer_desc(bytes as u64);
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let (heap, state) = (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let buffer = committed(device, heap, &desc, state, None).unwrap();
        // SAFETY: all it names outlives the call, which waits for the list.
        run_once(gpu, |list| unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(first);
            }
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.SetDescriptorHeaps(&[Some(resolver.images.clone())]);
            let at = buffer.GetGPUVirtualAddress();
            list.SetComputeRootUnorderedAccessView(COMPUTE_WAVES_ROOT, at);
            list.SetComputeRootDescriptorTable(COMPUTE_IMAGE_ROOT, table);
            list.Dispatch(1, 1, 1);
        })
        .unwrap();
        let read = read_back(gpu, &buffer, 0, bytes).unwrap();
        std::array::from_fn(|n| u32::from_le_bytes(read[n * 4..][..4].try_into().unwrap()))
    }

    /// The texels across and down of the first level of the view a compute
    /// program reads `image` by, and the levels of that view.
    fn seen(gpu: &GpuContext, resolver: &DrawResolver, image: GivenImage) -> [u32; 3] {
        let uses = [image_use(Shape::Plane, false, image.any_level)];
        let declared = format!("Texture2D<float4> read : register(t{IMAGE_REGISTER});");
        let body = "uint3 size; read.GetDimensions(0, size.x, size.y, size.z); \
                    seen.Store3(0, size);";
        ran(
            gpu,
            resolver,
            (&uses, &[Some(image)]),
            &[],
            [&declared, body],
        )
    }

    /// What this proves (docs/shader-draw-form.md §11.10): a program reads a
    /// T# of several mip levels by a view of them all, of the title's
    /// texture from its base level on, of a loaded one from that texture's
    /// first; and a level nothing wrote counts as a placeholder's where the
    /// program may read it: the base level, and for an access of them all
    /// every one, which is a sample's assumed footprint only for a sample.
    #[test]
    fn a_t_sharp_of_several_levels_is_given_a_view_of_them_all() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let memory = HostPages::new(1).unwrap();
        let address = memory.at() as u64;
        let desc = fixture::with_flags(fixture::texture_desc(RGBA8, 1, 4), UNORDERED);
        let given = |resource, (first, count), of_levels: [bool; 2]| {
            resolver.texture_viewed(&Viewed {
                resource,
                address,
                desc: desc.clone().try_into().unwrap(),
            });
            let view = fixture::with(texture_view_desc(RGBA8), MOST_DETAILED_MIP, first);
            let view = fixture::with(view, MIP_LEVELS, count);
            let view = TextureView::checked(1, address, &view, &desc).unwrap();
            let texels = Texels::Floats;
            let used = (STATE_PIXEL_SHADER_RESOURCE, of_levels, Shape::Plane, texels);
            let words = view.texture.words();
            let named = resolver.image_named(&mut resolver.inner.lock().unwrap(), 0, words, used);
            resolver.with_levels_loaded(0, named.unwrap()).unwrap()
        };
        let loaded = given(0, (1, 3), [true; 2]);
        // SAFETY: the texture is live.
        let texture = unsafe { loaded.texture.as_ref().unwrap().GetDesc() };
        let of_level_1 = (u64::from(fixture::SIDE / 2), 3);
        assert_eq!((texture.Width, texture.MipLevels), of_level_1);
        let want = [fixture::SIDE / 2, fixture::SIDE / 2, 3];
        assert_eq!(seen(&gpu, &resolver, loaded), want);

        let view = fixture::render_target_desc(RGBA8, 1);
        let view = TargetView::checked(TargetKind::RenderTarget, 1, &view, &desc).unwrap();
        let target = Target {
            handle: 0x40,
            view,
            resource: desc.clone().try_into().unwrap(),
            address,
        };
        assert!(resolver.render_target(&target).is_some());
        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        resolver.inner.lock().unwrap().drew(&[target]);
        assert_eq!(seen(&gpu, &resolver, given(1, (1, 3), [true; 2])), want);
        // By a sample that picks its levels, by a load of one, by an access
        // of the base level.
        let [sample, load, base] = [[true, true], [false, true], [false, false]];
        for (levels, of_levels, unwritten) in [
            ((1, 1), sample, false),
            ((1, 3), base, false),
            ((1, 3), sample, true),
            ((1, 3), load, true),
            ((0, 2), base, true),
        ] {
            let image = given(1, levels, of_levels);
            let said = resolver.inner.lock().unwrap().any_unwritten([&image]);
            assert_eq!(said, unwritten, "{levels:?}, of its levels: {of_levels:?}");
            assert_eq!(any_sampled([&image]), of_levels == sample);
        }
    }

    /// The shapes a T# may have.
    const SHAPES: [Shape; 4] = [Shape::Line, Shape::Plane, Shape::Volume, Shape::Layers];

    /// The resource `n` at the title address of resource `n`, a texture in
    /// `format` of three mip levels that allows unordered access, for views
    /// of `shape`: of 6 slices, or as deep, and a 1D one of one.
    fn shaped(n: u64, shape: Shape, format: u32) -> Viewed {
        let slices = if shape == Shape::Line { 1 } else { 6 };
        let desc = shaped_desc(format, shape, slices, 3);
        Viewed {
            resource: n,
            address: address_of(n),
            desc: fixture::with_flags(desc, UNORDERED).try_into().unwrap(),
        }
    }

    /// What `resolver` gives a program for the T# of `view` of `viewed`,
    /// used in the state `used` as an image of `shape`.
    fn given_as(
        resolver: &DrawResolver,
        view: &TextureView,
        (used, shape): (u32, Shape),
    ) -> Result<GivenImage, String> {
        given_of(resolver, view, (used, shape, Texels::Either))
    }

    /// As [`given_as`], of an image of `texels`.
    fn given_of(
        resolver: &DrawResolver,
        view: &TextureView,
        (used, shape, texels): (u32, Shape, Texels),
    ) -> Result<GivenImage, String> {
        let words = view.texture.words();
        let mut inner = resolver.inner.lock().unwrap();
        resolver.image_named(&mut inner, 0, words, (used, [false; 2], shape, texels))
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 102): a program
    /// stores to the mip level and the slices of a texture of each shape a
    /// T# names, and a later one reads them there, each by a view of that
    /// shape; and a slice of an array no made dispatch stored to counts as a
    /// placeholder's, as a level does.
    #[test]
    fn an_image_of_each_shape_is_stored_to_and_read_by_views_of_it() {
        const R32_FLOAT: u32 = 41;
        // Of level 1; each texel is the last of its row, and but for a 1D
        // image not of the last row.
        let half = fixture::SIDE / 2;
        for (n, shape, stored, read, texels, size) in [
            (1, Shape::Line, [0, 1], [0, 1], ["31", "31"], [half, 0, 0]),
            (
                2,
                Shape::Plane,
                [0, 1],
                [0, 1],
                ["uint2(31, 30)", "uint2(31, 30)"],
                [half, half, 0],
            ),
            (
                3,
                Shape::Volume,
                [0, 3],
                [0, 1],
                ["uint3(31, 30, 2)", "uint3(31, 30, 2)"],
                [half, half, 3],
            ),
            // The one texel is of slice 4 of the texture.
            (
                4,
                Shape::Layers,
                [2, 3],
                [3, 2],
                ["uint3(31, 30, 2)", "uint3(31, 30, 1)"],
                [half, half, 2],
            ),
        ] {
            let gpu = Arc::new(require_gpu!(warp()));
            let resolver = resolver(&gpu);
            let viewed = shaped(n, shape, R32_FLOAT);
            resolver.texture_viewed(&viewed);
            let (address, desc) = (viewed.address, &viewed.desc);
            let to_store = shaped_unordered_desc(R32_FLOAT, shape, 1, stored);
            let to_store = TextureView::unordered(n, address, &to_store, desc).unwrap();
            let to_read = |slices| {
                let view = shaped_view_desc(R32_FLOAT, shape, [1, 2], slices);
                let view = TextureView::checked(n, address, &view, desc).unwrap();
                given_as(&resolver, &view, (STATE_PIXEL_SHADER_RESOURCE, shape)).unwrap()
            };
            let image = given_as(&resolver, &to_store, (STATE_UNORDERED_ACCESS, shape)).unwrap();
            let unwritten =
                |image: &GivenImage| resolver.inner.lock().unwrap().any_unwritten([image]);

            let (kind, size_of) = match shape {
                Shape::Line => ("1D", "size.x"),
                Shape::Plane => ("2D", "size.x, size.y"),
                Shape::Volume => ("3D", "size.x, size.y, size.z"),
                Shape::Layers => ("2DArray", "size.x, size.y, size.z"),
            };
            let texture = image.texture.clone().unwrap();
            let levels: Vec<_> = image.levels(1).collect();
            let declared =
                format!("RWTexture{kind}<float> image : register(u{WRITABLE_IMAGE_REGISTER});");
            let body = format!("image[{}] = 7.5; seen.Store(0, 1);", texels[0]);
            let uses = [image_use(shape, true, false)];
            let images = [Some(image)];
            let hlsl = [declared.as_str(), &body];
            let [done] = ran(&gpu, &resolver, (&uses, &images), &[], hlsl);
            assert_eq!(done, 1, "{shape:?}");

            assert!(made(barrier(&resolver, n, STATE_TEXTURE_READ)));
            let image = to_read(read);
            assert!(unwritten(&image), "{shape:?}");
            resolver.inner.lock().unwrap().written.extend(levels);
            assert!(!unwritten(&image), "{shape:?}");
            if shape == Shape::Layers {
                assert!(unwritten(&to_read([4, 2])), "slice 5 is not stored to");
            }
            let to_read_state = transition(
                &texture,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            let declared = format!("Texture{kind}<float> image : register(t{IMAGE_REGISTER});");
            let body = format!(
                "uint4 size = 0; image.GetDimensions(0, {size_of}, size.w); \
                 seen.Store4(0, size); seen.Store(16, asuint(image[{}]));",
                texels[1]
            );
            let uses = [image_use(shape, false, false)];
            let images = [Some(image)];
            let hlsl = [declared.as_str(), &body];
            let seen: [u32; 5] = ran(&gpu, &resolver, (&uses, &images), &[to_read_state], hlsl);
            let [across, down, slices] = size;
            let want = [across, down, slices, 2, 7.5f32.to_bits()];
            assert_eq!(seen, want, "{shape:?}");
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 114): a program that
    /// stores to, counts in and loads from an image of whole numbers finds the
    /// view of it at the registers it declares for those; and an image declared
    /// one of floats alone is not given such a one.
    #[test]
    fn an_image_of_whole_numbers_is_written_and_read_through_the_same_views() {
        const R32_UINT: u32 = 42;
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let viewed = shaped(1, Shape::Plane, R32_UINT);
        resolver.texture_viewed(&viewed);
        let view = unordered_texture_desc(R32_UINT, 1);
        let view = TextureView::unordered(1, viewed.address, &view, &viewed.desc).unwrap();
        for state in [STATE_UNORDERED_ACCESS, STATE_PIXEL_SHADER_RESOURCE] {
            let refused = given_of(&resolver, &view, (state, Shape::Plane, Texels::Floats));
            let refused = refused.unwrap_err();
            let why = "no served view format matches the T# and the resource";
            assert!(refused.ends_with(why), "{refused}");
        }
        assert!(resolver.host_target(1).is_none());

        let used = (STATE_UNORDERED_ACCESS, Shape::Plane, Texels::Counted);
        let image = given_of(&resolver, &view, used).unwrap();
        let texture = image.texture.clone().unwrap();
        let declared =
            format!("RWTexture2D<uint> numbers : register(u{WRITABLE_INTEGER_IMAGE_REGISTER});");
        let body = "numbers[uint2(31, 30)] = 0x80000005; uint old; \
                    InterlockedAdd(numbers[uint2(31, 30)], 2, old); seen.Store(0, old);";
        let uses = [image_use(Shape::Plane, true, false)];
        let hlsl = [declared.as_str(), body];
        let old: [u32; 1] = ran(&gpu, &resolver, (&uses, &[Some(image)]), &[], hlsl);
        assert_eq!(old, [0x8000_0005]);

        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        let as_read = (STATE_PIXEL_SHADER_RESOURCE, Shape::Plane);
        let image = given_as(&resolver, &view, as_read).unwrap();
        let to_read = transition(
            &texture,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        let declared = format!("Texture2D<uint4> numbers : register(t{INTEGER_IMAGE_REGISTER});");
        let body = "seen.Store4(0, numbers[uint2(31, 30)]);";
        let uses = [image_use(Shape::Plane, false, false)];
        let hlsl = [declared.as_str(), body];
        let seen: [u32; 4] = ran(&gpu, &resolver, (&uses, &[Some(image)]), &[to_read], hlsl);
        assert_eq!(seen, [0x8000_0007, 0, 0, 1]);
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 102): a T# is given
    /// to a program only as an image of its own shape, and one stored to as
    /// another makes no texture.
    #[test]
    fn a_t_sharp_of_another_shape_than_the_program_s_image_is_not_given() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        for (n, of) in (1..).zip(SHAPES) {
            let viewed = shaped(n, of, RGBA8);
            resolver.texture_viewed(&viewed);
            let view = shaped_unordered_desc(RGBA8, of, 1, [0, 3]);
            let view = TextureView::unordered(n, viewed.address, &view, &viewed.desc).unwrap();
            for shape in SHAPES {
                let as_read = given_as(&resolver, &view, (STATE_PIXEL_SHADER_RESOURCE, shape));
                if shape == of {
                    let view = as_read.unwrap().view;
                    assert_eq!((view.shape, view.mip), (of, 1));
                    continue;
                }
                let as_stored = given_as(&resolver, &view, (STATE_UNORDERED_ACCESS, shape));
                let want =
                    format!("the T# is of shape {of:?}, and the shader's image of shape {shape:?}");
                for refused in [as_read, as_stored] {
                    let refused = refused.unwrap_err();
                    assert!(refused.ends_with(&want), "{refused}");
                }
                assert!(resolver.host_target(n).is_none(), "{want}");
            }
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 131): the T# of
    /// a cube's view gives a program the view of the array of its faces, where
    /// it declares an array it reads, and nowhere else.
    #[test]
    fn a_cube_s_t_sharp_gives_the_array_of_its_faces() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let viewed = shaped(1, Shape::Layers, RGBA8);
        resolver.texture_viewed(&viewed);
        // A cube's view has its clamp where an array's has its first slice, and
        // names no slices.
        let [cube, array] = [(9, [0, 0]), (5, [0, 6])].map(|(dimension, slices)| {
            let view = shaped_view_desc(RGBA8, Shape::Layers, [0, 3], slices);
            let view = fixture::with(view, DIMENSION, dimension);
            TextureView::checked(1, viewed.address, &view, &viewed.desc).unwrap()
        });
        for shape in SHAPES {
            let read = |view| given_as(&resolver, view, (STATE_PIXEL_SHADER_RESOURCE, shape));
            let (of_cube, of_array) = (read(&cube), read(&array));
            assert_eq!(of_cube.is_ok(), shape == Shape::Layers);
            assert_eq!(of_cube.map(|of| of.view), of_array.map(|of| of.view));
            let stored = given_as(&resolver, &cube, (STATE_UNORDERED_ACCESS, shape));
            assert!(stored.is_err(), "{shape:?}");
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 102): an image not
    /// given gets a null view of the shape the program declares it as, in
    /// the place the program reads it or stores to it by, and a table that
    /// has a writable view has all of them; and a program that uses null
    /// views of every shape reads zeros. So does one given the views of no
    /// resource the title made (§12.4, 122).
    #[test]
    fn an_image_not_given_gets_a_null_view_of_the_shape_declared() {
        let uses: Vec<_> = [false, true]
            .into_iter()
            .flat_map(|stored| SHAPES.map(|shape| image_use(shape, stored, false)))
            .collect();
        let images: Vec<Option<GivenImage>> = uses.iter().map(|_| None).collect();
        let views: Vec<_> = table_views(&uses, &images).collect();
        assert!(views.iter().all(|(_, _, texture, _)| texture.is_none()));
        let of = |stores| {
            views
                .iter()
                .filter(move |(_, stored, ..)| *stored == stores)
        };
        let read: Vec<_> = of(false)
            .map(|(n, _, _, view)| (*n, read_desc(view).ViewDimension))
            .collect();
        let want = [
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        ];
        assert_eq!(read, Vec::from_iter((0..).zip(want)));
        let stored: Vec<_> = of(true)
            .map(|(n, _, _, view)| (*n, stored_desc(view).ViewDimension))
            .collect();
        let want = [
            D3D12_UAV_DIMENSION_TEXTURE1D,
            D3D12_UAV_DIMENSION_TEXTURE2D,
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        ];
        assert_eq!(stored[..4], Vec::from_iter((IMAGES_READ..).zip(want)));
        let places = Vec::from_iter(stored.iter().map(|(n, _)| *n));
        assert_eq!(places, Vec::from_iter(IMAGES_READ..TABLE_VIEWS));

        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let mut declared = String::new();
        let mut body = "float4 sum = 0;".to_string();
        for (n, kind, at) in [
            (0, "1D", "0"),
            (1, "2D", "uint2(0, 0)"),
            (2, "3D", "uint3(0, 0, 0)"),
            (3, "2DArray", "uint3(0, 0, 0)"),
        ] {
            let (read, write) = (IMAGE_REGISTER + n, WRITABLE_IMAGE_REGISTER + n);
            declared += &format!(
                "Texture{kind}<float4> read{n} : register(t{read}); \
                 RWTexture{kind}<float4> write{n} : register(u{write});"
            );
            body += &format!("write{n}[{at}] = 1; sum += read{n}[{at}];");
        }
        body += "seen.Store(0, 1); seen.Store4(4, asuint(sum));";
        let hlsl = [declared.as_str(), &body];
        let null = |used: &ImageUse| {
            let state = match used.stored {
                true => STATE_UNORDERED_ACCESS,
                false => STATE_PIXEL_SHADER_RESOURCE,
            };
            let used = (state, used.shape, used.texels);
            sampled_as(&resolver, used.1.null(), used).unwrap()
        };
        let made_null: Vec<_> = uses.iter().map(|used| Some(null(used))).collect();
        assert!(table_views(&uses, &made_null).eq(table_views(&uses, &images)));
        for images in [images, made_null] {
            let seen: [u32; 5] = ran(&gpu, &resolver, (&uses, &images), &[], hlsl);
            assert_eq!(seen, [1, 0, 0, 0, 0]);
        }
    }

    /// What `resolver` gives a program for the T# `words`, used in the state
    /// `used` by a sample that picks among every level, as an image of `shape`
    /// and of `texels`.
    fn sampled_as(
        resolver: &DrawResolver,
        words: [u32; T_DWORDS],
        (used, shape, texels): (u32, Shape, Texels),
    ) -> Result<GivenImage, String> {
        let used = (used, [true; 2], shape, texels);
        let mut inner = resolver.inner.lock().unwrap();
        resolver.image_named(&mut inner, 0, words, used)
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 122): a view of no
    /// resource is given to a program that declares an image of its shape, in
    /// each state and of each kind of texels, and to no other; it has no
    /// texture, and nothing says of it that it is a placeholder, loaded, or
    /// sampled by an assumed footprint. A T# of zeros, and a null one without
    /// its mark, are T#s of no view, as before.
    #[test]
    fn a_view_of_no_resource_is_given_as_an_image_of_its_shape_and_no_placeholder() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        for of in SHAPES {
            for (used, shape) in [STATE_UNORDERED_ACCESS, STATE_PIXEL_SHADER_RESOURCE]
                .into_iter()
                .flat_map(|used| SHAPES.map(|shape| (used, shape)))
            {
                for texels in [Texels::Floats, Texels::Either, Texels::Counted] {
                    let image = sampled_as(&resolver, of.null(), (used, shape, texels));
                    if shape != of {
                        let want = format!(
                            "the T# is of shape {of:?}, and the shader's image of shape {shape:?}"
                        );
                        let refused = image.unwrap_err();
                        assert!(refused.ends_with(&want), "{refused}");
                        continue;
                    }
                    let image = resolver.with_levels_loaded(0, image.unwrap()).unwrap();
                    assert_eq!(image.words, of.null());
                    assert!(image.texture.is_none());
                    assert!(!resolver.inner.lock().unwrap().any_unwritten([&image]));
                    assert!(!any_loaded([&image]) && !any_sampled([&image]));
                    assert_eq!(image.levels(1).count(), 0);
                    assert_eq!(host_view(Some(&image), shape), (None, null_view(of)));
                }
            }
        }
        let mut unmarked = Shape::Plane.null();
        unmarked[7] = 0;
        for words in [[0; T_DWORDS], unmarked] {
            let used = (STATE_PIXEL_SHADER_RESOURCE, Shape::Plane, Texels::Floats);
            let refused = sampled_as(&resolver, words, used).unwrap_err();
            assert!(
                refused.ends_with("the title made no view there"),
                "{refused}"
            );
        }
    }

    /// What this proves: D3D12 numbers a texture's levels slice by slice.
    #[test]
    fn a_level_of_a_slice_is_numbered_after_the_slices_before_it() {
        let array = viewed_key(&shaped(1, Shape::Layers, RGBA8));
        assert_eq!(
            [0, 2].map(|slice| subresource((array, 1, slice))),
            [1, 7].map(Some)
        );
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 102): a 3D texture
    /// the title may bind as a depth target, which D3D12 has none of, is
    /// refused by name.
    #[test]
    fn a_3d_depth_texture_is_refused() {
        let gpu = Arc::new(require_gpu!(warp()));
        let desc = shaped_desc(R32_TYPELESS, Shape::Volume, 4, 1);
        let depth = Viewed {
            desc: fixture::with_flags(desc, DEPTH).try_into().unwrap(),
            ..shaped(1, Shape::Volume, RGBA8)
        };
        let made = texture(gpu.device(), viewed_key(&depth), true, |_| {
            STATE_DEPTH_WRITE
        });
        let refused = made.unwrap_err();
        assert!(refused.ends_with("D3D12 has no 3D depth one"), "{refused}");
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 83): of two
    /// targets the title lays over one address in turn, a T# there names
    /// the one bound last, made first or not.
    #[test]
    fn a_sampled_t_sharp_names_the_target_last_bound_at_its_address() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let view = fixture::render_target_desc(RGBA8, 0);
        let [first, second] = [1, 2].map(|n| Target {
            address: address_of(1),
            ..target(n, TargetKind::RenderTarget, RGBA8, &view)
        });
        let viewed = viewed(1, RGBA8, UNORDERED);
        for target in [&first, &second, &first] {
            assert!(resolver.render_target(target).is_some());
            let resource = target.view.resource;
            assert!(made(barrier(&resolver, resource, STATE_TEXTURE_READ)));
            let given = given(&resolver, &viewed, (RGBA8, 0), STATE_PIXEL_SHADER_RESOURCE);
            assert_eq!(given.unwrap().key.unwrap().0, resource);
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 89): the T# of a
    /// view the title made at an address gives a shader a texture of the one
    /// level it names, loaded from there, counted as loaded and never as a
    /// placeholder's. Each further view, an equal one too, loads it again;
    /// no store goes through it. Of it and a view of a resource there the
    /// newer is meant, the release of an older resource leaves it, and a
    /// target bound there comes first. The texture an execute no longer
    /// needs goes after it.
    #[test]
    fn a_view_at_an_address_gives_a_shader_the_level_loaded_from_there() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let memory = HostPages::new(1).unwrap();
        let address = memory.at() as u64;
        let desc = fixture::with_flags(fixture::texture_desc(RGBA8, 1, 2), UNORDERED);
        // By a resource object, or by the address alone (0).
        let view = |resource| {
            resolver.texture_viewed(&Viewed {
                resource,
                address,
                desc: desc.clone().try_into().unwrap(),
            })
        };
        let given = |mip, used| {
            let view = texture_view_desc_at(RGBA8, address);
            let view = fixture::with(view, MOST_DETAILED_MIP, mip);
            let view = fixture::with(view, MIP_LEVELS, 1);
            let words = TextureView::at_address(&desc, &view)
                .unwrap()
                .texture
                .words();
            let used = (used, [false; 2], Shape::Plane, Texels::Either);
            let named = resolver.image_named(&mut resolver.inner.lock().unwrap(), 0, words, used);
            resolver.with_levels_loaded(0, named?)
        };
        let read = |mip| given(mip, STATE_PIXEL_SHADER_RESOURCE);
        assert!(read(1).is_err(), "no view yet");
        view(2);
        assert!(!any_loaded([&read(1).unwrap()]));
        view(0);
        let first = read(1).unwrap();
        assert!(any_loaded([&first]));
        assert!(!resolver.inner.lock().unwrap().any_unwritten([&first]));
        // SAFETY: the texture is live.
        let level = unsafe { first.texture.as_ref().unwrap().GetDesc() };
        let of_level_1 = (u64::from(fixture::SIDE / 2), 1);
        assert_eq!((level.Width, level.MipLevels), of_level_1);
        let (_, seen) = host_view(Some(&first), Shape::Plane);
        assert_eq!((seen.mip, seen.levels), (0, 1));
        assert_eq!(read(1).unwrap().texture, first.texture);
        view(0);
        assert_ne!(read(1).unwrap().texture, first.texture);
        let retired = || resolver.loaded.lock().unwrap().retired();
        assert_eq!(retired(), 1);
        let timeline = gpu.queue().timeline();
        let last = gpu.queue().in_order(Box::new(|_| {})).unwrap().value;
        timeline
            .wait(last, &mut crate::gpu::event::Event::new().unwrap())
            .unwrap();
        resolver.ran();
        assert_eq!(retired(), 0);

        let stored = given(0, STATE_UNORDERED_ACCESS).err().unwrap();
        assert!(stored.contains("no resource to store to"), "{stored}");

        view(2);
        assert!(!any_loaded([&read(1).unwrap()]));
        view(0);
        resolver.released(2, address);
        assert!(any_loaded([&read(1).unwrap()]));

        let view = fixture::render_target_desc(RGBA8, 0);
        let target = Target {
            address,
            ..target(1, TargetKind::RenderTarget, RGBA8, &view)
        };
        assert!(resolver.render_target(&target).is_some());
        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        let drawn = read(0).unwrap();
        assert_eq!((drawn.key.unwrap().0, any_loaded([&drawn])), (1, false));
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 139): the T# of an
    /// array viewed at an address gives a shader a texture of the slices and
    /// levels it names alone, loaded from there and viewed from its own first
    /// slice on, and so does that of its cubes; and that of a resource object
    /// the title had laid there before, of the same description, is the same
    /// T# and is given the same, for an array of one slice too.
    #[test]
    fn a_view_of_slices_at_an_address_gives_a_shader_those_loaded_from_there() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let memory = HostPages::new(5).unwrap();
        let address = memory.at() as u64;
        const CUBE_ARRAY: u32 = 10;
        let slices = |first, count| shaped_view_desc(RGBA8, Shape::Layers, [1, 1], [first, count]);
        let cubes = fixture::with(slices(6, 1), DIMENSION, CUBE_ARRAY);
        for (of_slices, view, [first, count]) in [
            (12, slices(3, 2), [3, 2]),
            (12, cubes, [6, 6]),
            (1, slices(0, 1), [0, 1]),
        ] {
            let desc = fixture::texture_desc(RGBA8, of_slices, 2);
            for resource in [2, 0] {
                resolver.texture_viewed(&Viewed {
                    resource,
                    address,
                    desc: desc.clone().try_into().unwrap(),
                });
            }
            let over = TextureView::checked(2, address, &view, &desc).unwrap();
            let there = TextureView::at_address(&desc, &at_address(view, address)).unwrap();
            assert_eq!(over.texture.words(), there.texture.words());
            let used = (STATE_PIXEL_SHADER_RESOURCE, Shape::Layers);
            let given = given_as(&resolver, &over, used).unwrap();
            assert_eq!((given.view.first_slice, given.view.slices), (first, count));
            let given = resolver.with_levels_loaded(0, given).unwrap();
            assert!(any_loaded([&given]));
            let (texture, seen) = host_view(Some(&given), Shape::Layers);
            let own = (seen.mip, seen.first_slice, seen.slices);
            assert_eq!(own, (0, 0, count));
            // SAFETY: the texture is live.
            let made = unsafe { texture.unwrap().GetDesc() };
            let of_level_1 = (u64::from(fixture::SIDE / 2), 1);
            assert_eq!((made.Width, made.MipLevels), of_level_1);
            assert_eq!(u32::from(made.DepthOrArraySize), count);
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 128 and 139): the
    /// T# of a texture of one slice or of an array names what came last at
    /// its address. That is the title's bytes, loaded, after each view of the
    /// address itself; and the destination after a replayed copy that was
    /// refused, whose reads count as a placeholder's though no view names it,
    /// or after a made one. A store there still names the resource the view
    /// came after, as do the reads after it, and so does a read by a T# of a
    /// target of another format, or one after a newer view of a resource
    /// nothing used. Each read counts as a placeholder's too where the bytes
    /// loaded may lack what the host wrote there, before the view or since,
    /// or the texture what the title put there, and the log says so once for
    /// each.
    #[test]
    fn a_t_sharp_names_what_came_last_at_its_address() {
        const R16G16_FLOAT: u32 = 34;
        let gpu = Arc::new(require_gpu!(warp()));
        for shape in [Shape::Plane, Shape::Layers] {
            let resolver = Arc::new(resolver(&gpu));
            let replayer = replay::Replayer::new(gpu.clone(), Box::new(resolver.clone()), false);
            let mut replayer = replayer.unwrap();
            let memory = HostPages::new(1).unwrap();
            let address = memory.at() as u64;
            // The T# is of the first level of the first slices.
            let (slices, of_slices) = match shape {
                Shape::Plane => (1, 1),
                _ => (2, 3),
            };
            let over = |resource| Viewed {
                address,
                ..textured(resource, RGBA8, [of_slices, 2], UNORDERED)
            };
            let desc = over(0).desc;
            let view = shaped_view_desc(RGBA8, shape, [0, 1], [0, slices]);
            let there = TextureView::at_address(&desc, &at_address(view, address)).unwrap();
            let doubts = RefCell::new(Vec::new());
            // The resource the T# names, and whether it is loaded and counts
            // as a placeholder's.
            let read = || {
                let given = given_as(&resolver, &there, (STATE_PIXEL_SHADER_RESOURCE, shape))?;
                let given = resolver.with_levels_loaded(0, given)?;
                let mut inner = resolver.inner.lock().unwrap();
                let unwritten = inner.any_unwritten([&given]);
                doubts.borrow_mut().extend(inner.doubt_line(&given));
                let resource = given.key.unwrap().0;
                Ok::<_, String>((resource, any_loaded([&given]), unwritten))
            };
            let see_memory = |doubted| {
                resolver.texture_viewed(&over(0));
                assert_eq!(read(), Ok((0, true, doubted)));
            };
            let moved = |state| {
                let parts = Parts::all(counts_of(&over(2)));
                resolver.resource(&move_to(2, parts, state));
            };
            see_memory(false);

            let mut r = Recording::new();
            let textures = TextureCopy::recorded(&over(2), &copied_of(1, RGBA8)).unwrap();
            let textures = r.copy(&textures).unwrap();
            let copied = Copied::One { dst: 0, src: 0 };
            r.push(Command::CopyTexture { copied, textures });
            let refused = replayer.execute(&[&r]).copies_refused;
            assert_eq!(refused.of(Unresolved::CopySource), 1);
            assert_eq!(read(), Ok((2, false, true)));
            see_memory(true);

            let view = fixture::render_target_desc(RGBA8, 0);
            let source = target(1, TargetKind::RenderTarget, RGBA8, &view);
            assert!(resolver.render_target(&source).is_some());
            resolver.inner.lock().unwrap().drew(&[source]);
            assert!(made(barrier(&resolver, 1, STATE_COPY_SOURCE)));
            moved(STATE_COPY_DEST);
            for slice in 0..slices {
                let copy = TextureCopy {
                    dst: over(2),
                    src: copied_of(1, RGBA8),
                    copied: Copied::One {
                        dst: slice * 2,
                        src: 0,
                    },
                };
                assert!(resolver.copied(&copy).is_ok());
            }
            moved(STATE_TEXTURE_READ);
            assert_eq!(read(), Ok((2, false, false)));
            see_memory(true);
            resolver.texture_viewed(&over(3));
            assert_eq!(read(), Ok((2, false, true)), "nothing used 3");
            moved(STATE_UNORDERED_ACCESS);
            let to = given_as(&resolver, &there, (STATE_UNORDERED_ACCESS, shape)).unwrap();
            assert_eq!(to.key.unwrap().0, 2);
            let mut inner = resolver.inner.lock().unwrap();
            inner.stored(&mut resolver.viewed.lock().unwrap(), [&to], true);
            drop(inner);
            moved(STATE_TEXTURE_READ);
            assert_eq!(read(), Ok((2, false, false)));
            see_memory(true);

            let other = Viewed {
                address,
                ..viewed(4, R16G16_FLOAT, 0)
            };
            let view = fixture::render_target_desc(R16G16_FLOAT, 0);
            let bound = bound(&other, TargetKind::RenderTarget, &view);
            assert!(resolver.render_target(&bound).is_some());
            resolver.inner.lock().unwrap().drew(&[bound]);
            assert!(made(barrier(&resolver, 4, STATE_TEXTURE_READ)));
            let read_other = || {
                let used = STATE_PIXEL_SHADER_RESOURCE;
                let given = given(&resolver, &other, (R16G16_FLOAT, 0), used)?;
                let unwritten = resolver.inner.lock().unwrap().any_unwritten([&given]);
                Ok::<_, String>((given.key.unwrap().0, unwritten))
            };
            assert_eq!(read_other(), Ok((4, false)));
            resolver.inner.lock().unwrap().said = SaidOnce::default();
            assert_eq!(read(), Ok((0, true, true)), "drawn over since the view");
            see_memory(true);
            assert_eq!(read_other(), Ok((4, true)));

            // Said once for the bytes loaded and once for a host texture.
            let (memory, texture) = ("title memory's bytes", "a host texture");
            let want = [
                ("0x2", "refused a copy", "before", memory),
                ("0x2", "copied onto", "before", texture),
                ("0x4", "bound or cleared", "after", memory),
            ];
            let want = want.map(|(resource, by, order, given)| {
                format!("the texture at {address:#x}: resource {resource} was {by} there {order} the title's last view by address; given {given}")
            });
            assert_eq!(doubts.into_inner(), want);
        }
    }

    /// `DXGI_FORMAT_R32_TYPELESS`.
    const R32_TYPELESS: u32 = 39;
    /// `DXGI_FORMAT_R8G8B8A8_UNORM` and its sRGB form.
    const RGBA8: u32 = 28;
    const RGBA8_SRGB: u32 = 29;
    /// The resource flags that allow a depth target and unordered access.
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;

    /// The resource `n` at the title address of resource 1, a texture of
    /// two mip levels in `format` with the resource flags `flags`, as the
    /// title's texture view of it is noted.
    pub(in crate::gpu) fn viewed(n: u64, format: u32, flags: u32) -> Viewed {
        let desc = fixture::with_flags(fixture::texture_desc(format, 1, 2), flags);
        Viewed {
            resource: n,
            address: address_of(1),
            desc: desc.try_into().unwrap(),
        }
    }

    /// Holds `resolver` as an execute's draw does.
    pub(in crate::gpu) fn executing(resolver: &DrawResolver) -> impl Sized + '_ {
        resolver.inner.lock().unwrap()
    }

    /// Whether `resolver` has `viewed`'s resource noted at its address.
    pub(in crate::gpu) fn is_noted(resolver: &DrawResolver, viewed: &Viewed) -> bool {
        resolver.viewed.lock().unwrap().newest.get(&viewed.address) == Some(viewed)
    }

    /// The target `viewed`'s resource is bound as through the view `view`.
    fn bound(viewed: &Viewed, kind: TargetKind, view: &[u8]) -> Target {
        Target {
            handle: 0x40,
            view: TargetView::checked(kind, viewed.resource, view, &viewed.desc).unwrap(),
            resource: viewed.desc,
            address: viewed.address,
        }
    }

    /// The resource and texture of what [`given`] gives for level 0.
    fn named(
        resolver: &DrawResolver,
        viewed: &Viewed,
        format: u32,
        used: u32,
    ) -> Result<(u64, Option<ID3D12Resource>), String> {
        given(resolver, viewed, (format, 0), used)
            .map(|image| (image.key.unwrap().0, image.texture))
    }

    /// What this proves: a table past the image heap's end is refused, one
    /// that fills it is not, and the heap is free again once the work of an
    /// execute has run; a program that names no image takes none of it.
    #[test]
    fn a_full_image_heap_refuses_tables_until_the_execute_has_run() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let image = |stored| image_use(Shape::Plane, stored, false);
        let table = |uses: &[ImageUse]| {
            let images: Vec<_> = uses.iter().map(|_| None).collect();
            let inner = &mut resolver.inner.lock().unwrap();
            resolver.image_table(inner, Subject::Program(0), uses, &images)
        };
        let first = table(&[image(false)]).unwrap();
        assert!(first.is_some());
        resolver.inner.lock().unwrap().image_views = IMAGE_VIEWS - TABLE_VIEWS;
        assert!(table(&[image(false), image(true)]).is_ok());
        assert!(matches!(table(&[image(false)]), Err(Unresolved::Arguments)));
        assert!(matches!(table(&[]), Ok(None)));
        // Learned commits take their views from the same room (step 123):
        // full, a table of one is refused, and an empty one, which the root
        // signature declares all the same, starts at the heap's extra room.
        let commit = Opened {
            buffer: committed(
                gpu.device(),
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(0x100),
                D3D12_RESOURCE_STATE_COMMON,
                None,
            )
            .unwrap(),
            at: 0,
            base: 0x7d_0000_0000,
            len: 0x100,
        };
        let commits = |views: &[(&Opened, (u64, u64))]| {
            let inner = &mut resolver.inner.lock().unwrap();
            let first = inner.views_taken(Subject::Program(0), views.len())?;
            Ok::<_, Unresolved>(resolver.commit_table(first, views))
        };
        let commit = &[(&commit, commit.span())];
        assert!(matches!(commits(commit), Err(Unresolved::Arguments)));
        assert_eq!(commits(&[]), Ok(resolver.table_at(IMAGE_VIEWS)));
        resolver.ran();
        assert_eq!(commits(commit), Ok(resolver.table_at(0)));
        assert_eq!(resolver.inner.lock().unwrap().image_views, 1);
        resolver.ran();
        assert_eq!(table(&[image(false)]).unwrap(), first);
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 134): with no
    /// view left for it a draw that learns gets a table of no commit, each one
    /// left out counted, and is not refused; the next execute's gets the one
    /// held and takes no view of the images, and is given the same again,
    /// while the base of one no longer held is forgotten; and a twin let go of
    /// has the next draw make it again.
    #[test]
    fn draws_share_one_table_with_views_of_its_own() {
        let gpu = Arc::new(require_gpu!(warp()));
        let pages = HostPages::new(1).unwrap();
        let heaps = TitleHeaps::new(gpu.device().clone())
            .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), BTreeSet::new())
            .unwrap();
        let held = (pages.at() as u64, TILE_BYTES);
        heaps.commit(held.0, held.1).unwrap();
        let resolver = heaps.resolver().unwrap();
        // Two dwords of it, and one in a commit the title freed since.
        let freed = (0x7d_0000_0000, TILE_BYTES);
        for (at, commit) in [(held.0 + 8, held), (freed.0, freed)] {
            let given = Given::default();
            let mut inner = resolver.inner.lock().unwrap();
            let learned = &mut inner.learned;
            let miss = learned.missed(Learner::Draws, at, &given, |_| Some(commit));
            assert!(miss.taught());
        }
        let table = || resolver.draws_table(Subject::Description(0)).unwrap();
        let counts = || {
            let counts = resolver.draws_learned_counts().unwrap();
            (counts.tables.count, counts.views, counts.left_out)
        };
        let end = IMAGE_VIEWS + DRAWS_TABLE_VIEWS;
        resolver.inner.lock().unwrap().draws_views = DRAWS_TABLE_VIEWS;
        let empty = table();
        assert_eq!(empty.bound.table, resolver.table_at(end));
        assert!(empty.spans.is_empty() && empty.bound.read.is_empty());
        assert_eq!(counts(), (0, 0, 1));
        let learned = |resolver: &DrawResolver| {
            let inner = resolver.inner.lock().unwrap();
            inner.learned.of(Learner::Draws).to_vec()
        };
        assert_eq!(learned(resolver), [held.0], "the freed one is forgotten");
        assert_eq!(resolver.draws_spans()[..], [held]);
        resolver.ran();
        // Whose last view an image takes.
        resolver.inner.lock().unwrap().image_views = IMAGE_VIEWS - 1;
        let first = table();
        assert_eq!(first.bound.table, resolver.table_at(IMAGE_VIEWS));
        let image = [image_use(Shape::Plane, false, false)];
        let images = {
            let inner = &mut resolver.inner.lock().unwrap();
            resolver.image_table(inner, Subject::Program(0), &image, &[None])
        };
        assert!(images.is_ok());
        assert_eq!(first.spans[..], [held]);
        assert_eq!(first.headers[..], [commit_region(held)]);
        assert_eq!(first.bound.read.len(), 1);
        assert_eq!(counts(), (1, 1, 1));
        assert_eq!(table().bound, first.bound, "the same one");
        assert_eq!(counts(), (1, 1, 1));
        let mut inner = resolver.inner.lock().unwrap();
        inner.draws_table.as_mut().unwrap().twins_let_go += 1;
        drop(inner);
        let second = table().bound;
        assert_ne!(second.list, first.bound.list);
        assert_eq!(second.table, resolver.table_at(IMAGE_VIEWS + 1));
        assert_eq!(counts(), (2, 2, 1));
        resolver.give_no_learned_regions();
        resolver.ran();
        assert!(table().spans.is_empty());
        assert_eq!(counts(), (2, 2, 1));
    }

    /// What this proves (docs/shader-draw-form.md §12.4 steps 52 and 134): a
    /// learned commit that did not open, as half of its allocation was only
    /// reserved, is left out of the draws' table, and is in the first one made
    /// after the title committed the rest, not skipped for the tries left; nor
    /// is the commit of another reserve made where that one was, later.
    #[test]
    fn a_learned_commit_is_tried_again_once_more_of_it_is_committed() {
        let gpu = Arc::new(require_gpu!(warp()));
        let heaps = TitleHeaps::new(gpu.device().clone())
            .with_draw_resolve(gpu.clone(), Arc::new(NoDescriptions), BTreeSet::new())
            .unwrap();
        let half = TILE_BYTES as usize;
        let reserve = |at: Option<*const std::ffi::c_void>| {
            // SAFETY: a reserve of this test's own, freed below.
            unsafe { VirtualAlloc(at, 2 * half, MEM_RESERVE, PAGE_READWRITE) }
        };
        let room = reserve(None);
        let held = (room as u64, 2 * TILE_BYTES);
        let commit = |bytes| {
            // SAFETY: pages of that reserve.
            let at = unsafe { VirtualAlloc(Some(room), bytes, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(at, room);
            heaps.commit(held.0, bytes as u64).unwrap();
        };
        commit(half);
        let resolver = heaps.resolver().unwrap();
        {
            let learned = &mut resolver.inner.lock().unwrap().learned;
            let given = Given::default();
            let miss = learned.missed(Learner::Draws, held.0, &given, |_| Some(held));
            assert!(miss.taught());
        }
        let spans = || {
            resolver.ran();
            resolver.draws_table(Subject::Description(0)).unwrap().spans
        };
        // SAFETY: that reserve, over which a release leaves no heap open.
        let free = || unsafe { VirtualFree(room, 0, MEM_RELEASE) }.is_ok();
        let another = || {
            assert!(heaps.release(held.0, 0, &mut &free));
            assert_eq!(reserve(Some(room)), room);
        };
        assert!(spans().is_empty());
        commit(2 * half);
        assert_eq!(spans()[..], [held]);
        another();
        commit(half);
        assert!(spans().is_empty());
        another();
        commit(2 * half);
        assert_eq!(spans()[..], [held]);
        drop(heaps);
        assert!(free());
    }

    /// What this proves: a T# of a resource never bound as a target finds
    /// it by the view the title made; neither the note nor a read makes its
    /// texture, whose every texel would be unwritten; a store does, in the
    /// state noted before, so a shader that reads it is refused until a
    /// barrier; and a target of it bound later has the same texture.
    #[test]
    fn a_t_sharp_of_a_resource_only_viewed_finds_its_texture() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let written = viewed(1, RGBA8, UNORDERED);
        let named = |used| named(&resolver, &written, RGBA8, used);
        let refused = named(STATE_UNORDERED_ACCESS).unwrap_err();
        assert!(
            refused.contains("the title made no view there"),
            "{refused}"
        );
        assert!(!made(barrier(&resolver, 1, STATE_UNORDERED_ACCESS)));
        resolver.texture_viewed(&written);
        assert_eq!(named(STATE_PIXEL_SHADER_RESOURCE), Ok((1, None)));
        assert!(resolver.host_target(1).is_none(), "noted and read");

        let (resource, texture) = named(STATE_UNORDERED_ACCESS).unwrap();
        let texture = texture.expect("made for the store");
        assert_eq!(
            (resource, held_in(&resolver, 1)),
            (1, Some(STATE_UNORDERED_ACCESS))
        );
        assert_eq!(resolver.host_target(1).as_ref(), Some(&texture));
        assert!(allows_unordered_access(&texture));
        let refused = named(STATE_PIXEL_SHADER_RESOURCE).unwrap_err();
        assert!(refused.contains("the shader needs 0x80"), "{refused}");
        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        assert!(named(STATE_PIXEL_SHADER_RESOURCE).is_ok());

        let view = fixture::render_target_desc(RGBA8, 0);
        let target = bound(&written, TargetKind::RenderTarget, &view);
        assert!(resolver.render_target(&target).is_some());
        assert_eq!(resolver.inner.lock().unwrap().kept[&1].made.len(), 1);
        assert_eq!(resolver.host_target(1), Some(texture));
    }

    /// What this proves: a resource only viewed is made for a store in the
    /// state noted for it, or in unordered access with none noted; one that
    /// cannot be in unordered access is made as a target, refused but not
    /// lost to a later draw; and a texture the title may bind as a depth
    /// target is a depth one.
    #[test]
    fn a_texture_only_viewed_starts_in_a_state_it_can_be_in() {
        let gpu = Arc::new(require_gpu!(warp()));
        let write = STATE_UNORDERED_ACCESS;
        // The flags and the state a barrier noted; the state the texture is
        // then made in.
        for (flags, noted, state) in [
            (UNORDERED, None, write),
            (UNORDERED, Some(write), write),
            (0, Some(write), STATE_RENDER_TARGET),
            (UNORDERED, Some(STATE_RENDER_TARGET), STATE_RENDER_TARGET),
        ] {
            let resolver = resolver(&gpu);
            let viewed = viewed(1, RGBA8, flags);
            resolver.texture_viewed(&viewed);
            if let Some(noted) = noted {
                assert!(!made(barrier(&resolver, 1, noted)));
            }
            let case = format!("{flags:#x} {noted:#x?}");
            let named = named(&resolver, &viewed, RGBA8, write);
            assert_eq!(named.is_ok(), state == write, "{case}");
            assert_eq!(held_in(&resolver, 1), Some(state), "{case}");
            assert!(resolver.host_target(1).is_some(), "{case}");
        }

        // A format no store runs to, whatever the title's flag: nothing is
        // made for it.
        let resolver = resolver(&gpu);
        let srgb = viewed(1, RGBA8_SRGB, UNORDERED);
        resolver.texture_viewed(&srgb);
        let refused = named(&resolver, &srgb, RGBA8_SRGB, write).unwrap_err();
        assert!(refused.contains("no store runs through"), "{refused}");
        assert!(resolver.host_target(1).is_none());

        // Stored to as R32_FLOAT, refused, and bound as D32_FLOAT.
        const R32_FLOAT: u32 = 41;
        let depth = viewed(2, R32_TYPELESS, DEPTH | UNORDERED);
        resolver.texture_viewed(&depth);
        assert!(named(&resolver, &depth, R32_FLOAT, write).is_err());
        let texture = resolver.host_target(2);
        assert!(texture.is_some());
        let view = fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let target = bound(&depth, TargetKind::Depth, &view);
        assert!(resolver.depth_target(&target).is_some());
        assert_eq!(resolver.inner.lock().unwrap().kept[&2].made.len(), 1);
        assert_eq!(resolver.host_target(2), texture);
    }

    /// What this proves: the target last bound at an address answers a T#
    /// of it there before a newer view's resource does; a T# not of that
    /// target names the viewed resource, and one of neither is refused; and
    /// of two resources viewed at one address the newest view's is named.
    #[test]
    fn a_target_at_the_address_comes_first_then_the_newest_view() {
        const R16G16_FLOAT: u32 = 34;
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let read = STATE_PIXEL_SHADER_RESOURCE;
        let [target, same] = [1, 2].map(|n| viewed(n, RGBA8, 0));
        let other = viewed(3, R16G16_FLOAT, 0);
        let view = fixture::render_target_desc(RGBA8, 0);
        let bound = bound(&target, TargetKind::RenderTarget, &view);
        assert!(!made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        assert!(resolver.render_target(&bound).is_some());
        let found = |viewed: &Viewed, format| {
            named(&resolver, viewed, format, read).map(|(resource, _)| resource)
        };
        let mismatch = "no served view format matches";
        assert!(found(&other, R16G16_FLOAT).unwrap_err().contains(mismatch));
        resolver.texture_viewed(&same);
        assert_eq!(found(&same, RGBA8), Ok(1), "the target");
        assert!(found(&other, R16G16_FLOAT).unwrap_err().contains(mismatch));
        resolver.texture_viewed(&other);
        assert_eq!(found(&other, R16G16_FLOAT), Ok(3), "not of the target");
        assert_eq!(found(&same, RGBA8), Ok(1), "still the target");

        resolver.released(1, address_of(1));
        for newest in [&same, &target, &same] {
            resolver.texture_viewed(newest);
            assert_eq!(found(&same, RGBA8), Ok(newest.resource), "the newest");
        }
    }

    /// What this proves: of a target and a texture of an equal T# that the
    /// title lays over each other, the T# names the one it last drew to or
    /// put in unordered access, whichever it viewed last: a store goes to
    /// the texture, and a read after a store that was not made finds it
    /// without one, not the target.
    #[test]
    fn of_two_resources_of_one_t_sharp_the_one_used_last_is_named() {
        let gpu = Arc::new(require_gpu!(warp()));
        let [target, other] = [1, 2].map(|n| viewed(n, RGBA8, UNORDERED));
        let view = fixture::render_target_desc(RGBA8, 0);
        let bound = bound(&target, TargetKind::RenderTarget, &view);
        for order in [[&target, &other], [&other, &target]] {
            let resolver = resolver(&gpu);
            for viewed in order {
                resolver.texture_viewed(viewed);
            }
            let found = |used| {
                let named = named(&resolver, &other, RGBA8, used);
                named.map(|(resource, texture)| (resource, texture.is_some()))
            };
            let (read, write) = (STATE_PIXEL_SHADER_RESOURCE, STATE_UNORDERED_ACCESS);
            assert!(resolver.render_target(&bound).is_some());
            assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
            assert_eq!(found(read), Ok((1, true)));
            resolver.opened_unordered(2);
            assert!(!made(barrier(&resolver, 2, write)));
            assert_eq!(found(read), Ok((2, false)));
            assert_eq!(found(write), Ok((2, true)));
            assert!(resolver.render_target(&bound).is_some());
            assert_eq!(found(read), Ok((1, true)));
        }
    }

    /// What this proves: a resource the title releases takes its note and
    /// the texture made from it along, and a note of a newer resource at
    /// its address stays.
    #[test]
    fn a_released_resource_takes_its_view_s_note_and_texture_along() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let write = STATE_UNORDERED_ACCESS;
        let [first, second] = [1, 2].map(|n| viewed(n, RGBA8, UNORDERED));
        resolver.texture_viewed(&first);
        assert!(named(&resolver, &first, RGBA8, write).is_ok());
        assert!(resolver.host_target(1).is_some());
        resolver.released(1, address_of(1));
        assert!(resolver.host_target(1).is_none());
        assert!(named(&resolver, &first, RGBA8, write).is_err());
        let notes = resolver.viewed.lock().unwrap();
        assert!(notes.newest.is_empty() && notes.resources.is_empty());
        drop(notes);

        resolver.texture_viewed(&first);
        resolver.texture_viewed(&second);
        resolver.opened_unordered(1);
        resolver.released(1, address_of(1));
        let names_second = || {
            let named = named(&resolver, &second, RGBA8, write);
            assert_eq!(named.map(|(resource, _)| resource), Ok(2));
        };
        names_second();
        // Also where that is the one used last, though not viewed last.
        resolver.opened_unordered(2);
        resolver.texture_viewed(&first);
        resolver.released(1, address_of(1));
        names_second();
    }

    /// Resource `n` as a copy names it: as [`target`] has it.
    fn copied_of(n: u64, format: u32) -> Viewed {
        let view = fixture::render_target_desc(format, 0);
        Viewed {
            resource: n,
            address: address_of(n),
            desc: target(n, TargetKind::RenderTarget, format, &view).resource,
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 128): a copy is
    /// given the source's texture and the destination's, made if it has
    /// none, only with each in its copy state; each level copied is then as
    /// written as the source's; and the destination is what its address
    /// means.
    #[test]
    fn a_copy_goes_between_two_textures_in_their_copy_states() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let drawn = |n| {
            let view = fixture::render_target_desc(RGBA8, 1);
            target(n, TargetKind::RenderTarget, RGBA8, &view)
        };
        let copy = |dst, src| TextureCopy {
            dst: copied_of(dst, RGBA8),
            src: copied_of(src, RGBA8),
            copied: Copied::Whole,
        };
        let refused = |copy: TextureCopy| resolver.copied(&copy).err();
        assert_eq!(refused(copy(2, 1)), Some(Unresolved::CopySource));
        // Its memory is viewed by its address alone.
        let memory_of_1 = Viewed {
            resource: 0,
            ..copied_of(1, RGBA8)
        };
        resolver.texture_viewed(&memory_of_1);
        let at_address = Some(Unresolved::CopySourceAtAddress);
        assert_eq!(refused(copy(2, 1)), at_address);
        assert!(resolver.render_target(&drawn(1)).is_some());
        resolver.inner.lock().unwrap().drew(&[drawn(1)]);
        // A render target is no source.
        assert_eq!(refused(copy(2, 1)), Some(Unresolved::Barrier));
        assert!(resolver.host_target(2).is_none(), "not made for it");
        assert!(made(barrier(&resolver, 1, STATE_COPY_SOURCE)));
        // Noted for a texture still to be made, as the log of a refused copy
        // says it.
        assert_eq!(held_in(&resolver, 2), None);
        assert!(!made(barrier(&resolver, 2, STATE_COPY_DEST)));
        assert_eq!(held_in(&resolver, 2), Some(STATE_COPY_DEST));
        // Another resource at the destination's address, bound there last.
        let other = viewed_key(&copied_of(3, RGBA8));
        let at = address_of(2);
        resolver.viewed.lock().unwrap().stands(at, other, "bound");

        let [to, from] = resolver.copied(&copy(2, 1)).unwrap();
        assert!(allows_unordered_access(&to), "as the title's does");
        assert_eq!(Some(to), resolver.host_target(2));
        assert_eq!(Some(from), resolver.host_target(1));
        assert_eq!(held_in(&resolver, 2), Some(STATE_COPY_DEST));
        let of_two = viewed_key(&copied_of(2, RGBA8));
        let written = |mip| {
            let inner = resolver.inner.lock().unwrap();
            inner.written.contains(&(of_two, mip, 0))
        };
        assert_eq!([0, 1].map(written), [false, true]);
        // The title's own bytes may stand at the source once it viewed them
        // there, until the source is bound again.
        for memory_viewed in [true, false] {
            match memory_viewed {
                true => resolver.texture_viewed(&memory_of_1),
                false => assert!(resolver.render_target(&drawn(1)).is_some()),
            }
            assert_eq!(refused(copy(2, 1)), None);
            assert_eq!([0, 1].map(written), [false, !memory_viewed]);
        }
        let standing = resolver.viewed.lock().unwrap().by_address[&at];
        assert_eq!(standing.key, of_two);

        // One level alone, from a source read in any way, that nothing made
        // wrote: it takes the place of what was drawn.
        assert!(resolver.render_target(&drawn(4)).is_some());
        assert!(made(barrier(&resolver, 4, STATE_TEXTURE_READ)));
        let one = |level| TextureCopy {
            copied: Copied::One {
                dst: level,
                src: level,
            },
            ..copy(2, 4)
        };
        assert!(resolver.copied(&one(0)).is_ok());
        assert!(written(1), "not the level copied");
        assert!(resolver.copied(&one(1)).is_ok());
        assert!(!written(1));
        // Each level copied is asked for its state, and no other.
        let to = |n, level, state| {
            let parts = [level, 0, 0, 0, 0, 0];
            assert!(made(resolver.resource(&part_to(
                &copied_of(n, RGBA8),
                parts,
                state
            ))));
        };
        for (n, state) in [(4, STATE_TEXTURE_READ), (2, STATE_COPY_DEST)] {
            to(n, 0, STATE_RENDER_TARGET);
            assert_eq!(refused(one(0)), Some(Unresolved::Barrier), "of {n}");
            assert_eq!(refused(one(1)), None, "of {n}");
            assert_eq!(refused(copy(2, 4)), Some(Unresolved::Barrier), "of {n}");
            to(n, 0, state);
        }

        // A destination the shaders read is none.
        assert!(made(barrier(&resolver, 2, STATE_TEXTURE_READ)));
        assert_eq!(refused(copy(2, 1)), Some(Unresolved::Barrier));

        // One over no title memory is at no address, so no T# means it.
        let mut committed = copy(5, 1);
        committed.dst.address = 0;
        assert!(resolver.copied(&committed).is_ok());
        let viewed = resolver.viewed.lock().unwrap();
        assert!(!viewed.by_address.contains_key(&0));
        drop(viewed);
        let mut inner = resolver.inner.lock().unwrap();
        // A source whose texture could not be made.
        inner
            .textures
            .insert(viewed_key(&copied_of(6, RGBA8)), None);
        drop(inner);
        assert_eq!(refused(copy(2, 6)), Some(Unresolved::Resource));
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 128): a
    /// replayed copy of a whole texture puts every level of it in the
    /// destination, one of a subresource puts that level in another
    /// texture's, and a refused one leaves the destination not written. On
    /// WARP with the debug layer off, so it does not prove the states valid
    /// to D3D12.
    #[test]
    fn a_replayed_copy_puts_the_sources_texels_in_the_destination() {
        use anaconda_memory::list::{Command, Recording};
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = Arc::new(resolver(&gpu));
        let mut replayer =
            replay::Replayer::new(gpu.clone(), Box::new(resolver.clone()), false).unwrap();
        // The third is as large as the second level of the others.
        let [first, second] = [1, 2].map(|n| copied_of(n, RGBA8));
        let half = fixture::SIDE / 2;
        // Its width and height are at 0x10 and 0x18 of its description.
        let level = fixture::with(fixture::texture_desc(RGBA8, 1, 1), 0x10, half);
        let third = Viewed {
            resource: 3,
            address: address_of(3),
            desc: fixture::with(level, 0x18, half).try_into().unwrap(),
        };
        let level_of = |mip| {
            let view = fixture::render_target_desc(RGBA8, mip);
            target(1, TargetKind::RenderTarget, RGBA8, &view)
        };
        let clear = |r: &mut Recording, mip, color: [f32; 4]| {
            let target: Target = level_of(mip);
            let color: Vec<_> = color.iter().flat_map(|c| c.to_le_bytes()).collect();
            let entry = fixture::entry_at(&target.view, &target.resource, target.address);
            let command = Command::ClearRenderTarget {
                handle: target.handle,
                color: r.copy(&color).unwrap(),
                rects: r.copy(&[]).unwrap(),
                view: r.copy(&entry).unwrap(),
            };
            r.push(command);
        };
        let part = |r: &mut Recording, of: &Viewed, range, layout| {
            let record = TextureBarrier {
                resource: of.resource,
                sync: [0; 2],
                access: [0; 2],
                layout,
                range,
                counts: Some(counts_of(of)),
            };
            let record = r.copy(&record.to_record()).unwrap();
            r.push(Command::Barrier(record));
        };
        let moved = |r: &mut Recording, of: &Viewed, layout| part(r, of, ALL_SUBRESOURCES, layout);
        let copy = |r: &mut Recording, copied, dst: &Viewed, src: &Viewed| {
            let textures = TextureCopy::recorded(dst, src).unwrap();
            let textures = r.copy(&textures).unwrap();
            r.push(Command::CopyTexture { copied, textures });
        };
        let mut r = Recording::new();
        clear(&mut r, 0, [1.0, 0.0, 0.0, 1.0]);
        clear(&mut r, 1, [0.0, 1.0, 0.0, 1.0]);
        moved(&mut r, &first, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
        moved(&mut r, &second, [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST]);
        copy(&mut r, Copied::Whole, &second, &first);
        moved(&mut r, &second, [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE]);
        moved(&mut r, &third, [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST]);
        let one = Copied::One { dst: 0, src: 1 };
        copy(&mut r, one, &third, &second);
        let executed = replayer.execute(&[&r]);
        assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
        assert_eq!(executed.copies_refused.total(), 0, "{executed:?}");
        assert_eq!((executed.clears_made, executed.copies_made), (2, 2));
        for (n, state, side, texel) in [
            (
                2,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                fixture::SIDE,
                [255, 0, 0, 255],
            ),
            (3, D3D12_RESOURCE_STATE_COPY_DEST, half, [0, 255, 0, 255]),
        ] {
            let texture = resolver.host_target(n).unwrap();
            let frame = replayer.read_back(&texture, state).unwrap();
            assert_eq!((frame.width, frame.height), (side, side));
            let all = texel.repeat((side * side) as usize);
            assert!(frame.rgba == all, "texture {n}: {:?}", &frame.rgba[..8]);
        }

        let key = (viewed_key(&third), 0, 0);
        resolver.inner.lock().unwrap().written.insert(key);
        let mut r = Recording::new();
        copy(&mut r, Copied::Part, &third, &second);
        let executed = replayer.execute(&[&r]);
        assert_eq!(executed.copies_refused.of(Unresolved::CopyForm), 1);
        assert!(!resolver.inner.lock().unwrap().written.contains(&key));

        // Each level or slice in a state of its own (step 125): a new first
        // level goes through both slices of one texture to the second's,
        // and only the copy of every level is refused.
        let slices = textured(4, RGBA8, [2, 1], 0);
        let one = |level| [level, 0, 0, 0, 0, 0];
        let mut r = Recording::new();
        part(
            &mut r,
            &first,
            one(0),
            [LAYOUT_COPY_SOURCE, LAYOUT_RENDER_TARGET],
        );
        clear(&mut r, 0, [0.0, 0.0, 1.0, 1.0]);
        moved(&mut r, &second, [LAYOUT_COPY_SOURCE, LAYOUT_COPY_DEST]);
        copy(&mut r, Copied::Whole, &second, &first);
        part(
            &mut r,
            &first,
            one(0),
            [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE],
        );
        part(
            &mut r,
            &first,
            one(1),
            [LAYOUT_COPY_SOURCE, LAYOUT_RENDER_TARGET],
        );
        moved(&mut r, &slices, [LAYOUT_UNDEFINED, LAYOUT_COPY_DEST]);
        copy(&mut r, Copied::One { dst: 0, src: 0 }, &slices, &first);
        part(
            &mut r,
            &slices,
            one(0),
            [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE],
        );
        copy(&mut r, Copied::One { dst: 1, src: 0 }, &slices, &slices);
        part(
            &mut r,
            &slices,
            one(1),
            [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE],
        );
        copy(&mut r, Copied::One { dst: 0, src: 1 }, &second, &slices);
        let executed = replayer.execute(&[&r]);
        assert_eq!(executed.barriers_refused.total(), 0, "{executed:?}");
        assert_eq!(executed.copies_refused.of(Unresolved::Barrier), 1);
        assert_eq!(
            (executed.copies_refused.total(), executed.copies_made),
            (1, 3)
        );
        let texture = resolver.host_target(2).unwrap();
        let state = D3D12_RESOURCE_STATE_COPY_DEST;
        let frame = replayer.read_back(&texture, state).unwrap();
        assert_eq!(frame.rgba[..4], [0, 0, 255, 255]);
    }

    /// What this proves (docs/shader-draw-form.md §12.4, 83): a colour
    /// texture never holds the depth read state; a depth texture does, and
    /// is refused unordered access whatever its flag, its state kept; a
    /// read-only depth view is made; and the mip level a texture's first draw
    /// is to does not start in an unordered access state noted before it, as
    /// its others do.
    #[test]
    fn each_kind_of_texture_holds_only_the_states_it_can_be_in() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let (color, depth) = (fixture::COLOR_FORMAT, fixture::DEPTH_FORMAT);
        let color_view = fixture::render_target_desc(color, 0);
        let colored = |n| target(n, TargetKind::RenderTarget, color, &color_view);
        assert!(resolver.render_target(&colored(1)).is_some());
        assert!(made(barrier(&resolver, 1, STATE_TEXTURE_READ)));
        let held = held_in(&resolver, 1);
        assert_eq!(held, Some(STATE_TEXTURE_READ & !STATE_DEPTH_READ));
        assert!(made(barrier(&resolver, 1, STATE_UNORDERED_ACCESS)));
        assert_eq!(held_in(&resolver, 1), Some(STATE_UNORDERED_ACCESS));

        let view = fixture::depth_desc(depth, DSV_TEXTURE2D, 0, 0, 0);
        // The description's flags follow its format and dimension.
        let view = fixture::with(view, 8, READ_ONLY_DEPTH);
        let read_only = target(2, TargetKind::Depth, depth, &view);
        assert!(resolver.depth_target(&read_only).is_some());
        assert!(made(barrier(&resolver, 2, STATE_TEXTURE_READ)));
        assert!(barrier(&resolver, 2, STATE_UNORDERED_ACCESS).is_none());
        assert_eq!(held_in(&resolver, 2), Some(STATE_TEXTURE_READ));

        let noted = barrier(&resolver, 3, STATE_UNORDERED_ACCESS);
        assert!(matches!(noted, Some(replay::Held::NotYet)));
        assert!(resolver.render_target(&colored(3)).is_some());
        let states = states_of(&resolver, &move_to(3, whole(&resolver, 3), 0));
        let drawn = [STATE_RENDER_TARGET, STATE_UNORDERED_ACCESS];
        assert_eq!(states, drawn.map(Some));
        // A noted read one is, less what the kind cannot be in.
        assert!(!made(barrier(&resolver, 4, STATE_TEXTURE_READ)));
        assert!(resolver.render_target(&colored(4)).is_some());
        assert_eq!(held_in(&resolver, 4), held);
        // A later texture of the resource starts in the state it is used in.
        let view = fixture::render_target_desc(RGBA8, 0);
        let later = target(4, TargetKind::RenderTarget, RGBA8, &view);
        assert!(resolver.render_target(&later).is_some());
        let kept = &resolver.inner.lock().unwrap().kept[&4];
        assert_eq!(kept.states, [Some(STATE_RENDER_TARGET); 2]);
    }

    /// What this proves: of a resource with two host textures no state is
    /// told, and no record on it is taken, as the states kept are those of
    /// the one made last.
    #[test]
    fn a_resource_of_two_textures_has_no_state_and_takes_no_record() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        for (format, one) in [(fixture::COLOR_FORMAT, true), (RGBA8, false)] {
            let view = fixture::render_target_desc(format, 0);
            let target = target(1, TargetKind::RenderTarget, format, &view);
            assert!(resolver.render_target(&target).is_some());
            let to_read = move_to(1, whole(&resolver, 1), STATE_TEXTURE_READ);
            let told = states_of(&resolver, &to_read);
            assert_eq!(told, [one.then_some(STATE_RENDER_TARGET); 2]);
            let taken = resolver.resource(&to_read);
            assert_eq!(taken.is_some(), one);
        }
    }

    /// The resource `n`, a texture of `slices` and `mips` in `format` with the
    /// resource flags `flags`.
    fn textured(n: u64, format: u32, [slices, mips]: [u16; 2], flags: u32) -> Viewed {
        let desc = fixture::with_flags(fixture::texture_desc(format, slices, mips), flags);
        Viewed {
            resource: n,
            address: address_of(n),
            desc: desc.try_into().unwrap(),
        }
    }

    /// A move of `parts` of `viewed`'s resource to `after`, `parts` in a
    /// barrier record's form.
    fn part_to(viewed: &Viewed, parts: [u32; 6], after: u32) -> Barrier {
        let parts = Parts::of_range(counts_of(viewed), parts).unwrap();
        move_to(viewed.resource, parts, after)
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): a texture
    /// whose subresources the title left in several states starts in the one
    /// its use needs, and the others' moves are owed, once; those of a
    /// texture released before are not.
    #[test]
    fn parts_noted_apart_are_owed_when_the_texture_is_made() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let (read, write) = (STATE_TEXTURE_READ, STATE_DEPTH_WRITE);
        let array = textured(1, R32_TYPELESS, [3, 1], DEPTH);
        let slice =
            |first| fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, first, 1);
        let drawn = bound(&array, TargetKind::Depth, &slice(1));
        let of_all = move_to(1, Parts::all(counts_of(&array)), 0);
        let make = || {
            let noted = [([0, 1, 0, 3, 0, 1], read), ([1, 0, 0, 0, 0, 0], write)];
            for (parts, state) in noted {
                assert!(!made(resolver.resource(&part_to(&array, parts, state))));
            }
            assert!(resolver.depth_target(&drawn).is_some());
            let held = [read, write, read].map(Some);
            assert_eq!(states_of(&resolver, &of_all), held);
        };
        let owed = vec![(0, [write, read]), (2, [write, read])];
        make();
        let texture = resolver.host_target(1).unwrap();
        assert_eq!(resolver.owed(), [(texture, owed.clone())]);
        assert!(resolver.owed().is_empty(), "once");
        resolver.released(1, array.address);
        make();
        resolver.released(1, array.address);
        assert!(resolver.owed().is_empty(), "released");
        make();
        resolver.released(1, array.address);
        make();
        let texture = resolver.host_target(1).unwrap();
        assert_eq!(resolver.owed(), [(texture, owed)], "of the one made last");
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): a T# is
    /// given when the mip levels it names are in the state the program uses
    /// them in, whatever the texture's others are in, and refused, the level
    /// named, when one of its own is not; and a 3D texture's levels are each
    /// one part, however deep.
    #[test]
    fn an_image_is_given_while_another_mip_is_a_target() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let chain = textured(1, RGBA8, [1, 3], UNORDERED);
        let view = fixture::render_target_desc(RGBA8, 0);
        assert!(resolver
            .render_target(&bound(&chain, TargetKind::RenderTarget, &view))
            .is_some());
        let volume = Viewed {
            desc: fixture::with_flags(shaped_desc(RGBA8, Shape::Volume, 4, 3), UNORDERED)
                .try_into()
                .unwrap(),
            ..textured(2, RGBA8, [1, 1], 0)
        };
        resolver.texture_viewed(&volume);
        let to_store = shaped_unordered_desc(RGBA8, Shape::Volume, 1, [0, 2]);
        let to_store = TextureView::unordered(2, volume.address, &to_store, &volume.desc).unwrap();
        given_as(
            &resolver,
            &to_store,
            (STATE_UNORDERED_ACCESS, Shape::Volume),
        )
        .unwrap();

        for (viewed, shape, drawn) in [
            (&chain, Shape::Plane, STATE_RENDER_TARGET),
            (&volume, Shape::Volume, STATE_UNORDERED_ACCESS),
        ] {
            let read = |levels| {
                let view = shaped_view_desc(RGBA8, shape, levels, [0, 1]);
                let view =
                    TextureView::checked(viewed.resource, viewed.address, &view, &viewed.desc);
                let used = (STATE_PIXEL_SHADER_RESOURCE, shape);
                given_as(&resolver, &view.unwrap(), used).map(|image| image.texture.is_some())
            };
            let moved = part_to(viewed, [1, 1, 0, 1, 0, 1], STATE_TEXTURE_READ);
            assert!(made(resolver.resource(&moved)));
            assert_eq!(read([1, 1]), Ok(true), "{shape:?}");
            for (levels, mip) in [([0, 1], 0), ([0, 3], 0), ([1, 2], 2)] {
                let refused = read(levels).unwrap_err();
                let why = format!("in state {drawn:#x} at mip level {mip} of slice 0");
                assert!(refused.contains(&why), "{shape:?} {levels:?}: {refused}");
            }
            assert!(made(barrier(
                &resolver,
                viewed.resource,
                STATE_TEXTURE_READ
            )));
            assert_eq!(read([0, 3]), Ok(true), "{shape:?}");
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): a view is
    /// given only when each slice it names is in the state the shader needs. A
    /// cube's names every face, so one face of one level still drawn to has it
    /// refused, and a view without that face is given.
    #[test]
    fn a_cube_is_given_only_when_each_face_is_read() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        const R32_FLOAT: u32 = 41;
        let faces = textured(1, R32_TYPELESS, [6, 2], DEPTH);
        let view = fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 0, 6);
        assert!(resolver
            .depth_target(&bound(&faces, TargetKind::Depth, &view))
            .is_some());
        let (all, face) = ([0xffff_ffff, 0, 0, 0, 0, 0], [1, 1, 4, 1, 0, 1]);
        for (parts, after) in [(all, STATE_TEXTURE_READ), (face, STATE_DEPTH_WRITE)] {
            assert!(made(resolver.resource(&part_to(&faces, parts, after))));
        }
        let read = |(dimension, levels, slices)| {
            let view = shaped_view_desc(R32_FLOAT, Shape::Layers, levels, slices);
            let view = fixture::with(view, DIMENSION, dimension);
            let view = TextureView::checked(1, faces.address, &view, &faces.desc).unwrap();
            let used = (STATE_PIXEL_SHADER_RESOURCE, Shape::Layers);
            given_as(&resolver, &view, used).map(|image| image.texture.is_some())
        };
        // The dimensions of a cube's view and of an array's.
        let (cube, array) = (9, 5);
        let holds = [
            (cube, [0, 2], [0, 0]),
            (cube, [1, 1], [0, 0]),
            (array, [1, 1], [3, 2]),
        ];
        for view in holds {
            let refused = read(view).unwrap_err();
            let why = "at mip level 1 of slice 4";
            assert!(refused.contains(why), "{view:?}: {refused}");
        }
        for view in [
            (cube, [0, 1], [0, 0]),
            (array, [1, 1], [0, 4]),
            (array, [0, 2], [5, 1]),
        ] {
            assert_eq!(read(view), Ok(true), "{view:?}");
        }
        assert!(made(resolver.resource(&part_to(
            &faces,
            face,
            STATE_TEXTURE_READ
        ))));
        for view in holds {
            assert_eq!(read(view), Ok(true), "{view:?}");
        }
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): a barrier
    /// recorded for a texture of other counts than the host's, one the title
    /// laid at the same address, is refused and moves nothing; and what one
    /// noted before any texture was made goes with its counts.
    #[test]
    fn a_record_for_other_counts_than_the_textures_is_refused() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = resolver(&gpu);
        let [held, other] = [[3, 2], [2, 3]].map(|counts| textured(1, R32_TYPELESS, counts, DEPTH));
        let all = [0xffff_ffff, 0, 0, 0, 0, 0];
        let (read, write) = (STATE_TEXTURE_READ, STATE_DEPTH_WRITE);
        let states = || states_of(&resolver, &part_to(&held, all, 0));
        let view = fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 0, 3);
        let target = bound(&held, TargetKind::Depth, &view);
        assert!(!made(resolver.resource(&part_to(&other, all, read))));
        assert!(resolver.depth_target(&target).is_some());
        assert_eq!(states(), [Some(write); 6]);
        assert!(resolver.resource(&part_to(&other, all, read)).is_none());
        assert_eq!(states(), [Some(write); 6]);

        resolver.released(1, held.address);
        assert!(!made(resolver.resource(&part_to(&other, all, read))));
        let second = [1, 1, 0, 1, 0, 1];
        assert!(!made(resolver.resource(&part_to(&held, second, read))));
        assert!(resolver.depth_target(&target).is_some());
        let mut noted = [Some(write); 6];
        noted[1] = Some(read);
        assert_eq!(states(), noted);
    }

    /// Records into `r` the move of `parts` of `viewed`'s resource between the
    /// layouts `layout`, `parts` in a barrier record's form.
    fn push_record(r: &mut Recording, viewed: &Viewed, parts: [u32; 6], layout: [u32; 2]) {
        let record = TextureBarrier {
            resource: viewed.resource,
            sync: [0; 2],
            access: [0; 2],
            layout,
            range: parts,
            counts: Some(counts_of(viewed)),
        };
        let record = r.copy(&record.to_record()).unwrap();
        r.push(Command::Barrier(record));
    }

    /// Records into `r` a clear of `target`, of its `planes`
    /// ([`CLEAR_DEPTH`], [`CLEAR_STENCIL`]) when it is a depth one.
    fn push_clear(r: &mut Recording, target: &Target, planes: u8) {
        let entry = fixture::entry_at(&target.view, &target.resource, target.address);
        let view = r.copy(&entry).unwrap();
        let handle = target.handle;
        let clear = match target.view.kind {
            TargetKind::RenderTarget => Command::ClearRenderTarget {
                handle,
                color: r.copy(&[0; 16]).unwrap(),
                rects: r.copy(&[]).unwrap(),
                view,
            },
            TargetKind::Depth => Command::ClearDepthStencil {
                handle,
                flags: planes,
                depth: 0,
                stencil: 0,
                view,
            },
        };
        r.push(clear);
    }

    /// Replays on `gpu` records on mips of a colour chain, slices of a depth
    /// array and planes of a depth-stencil texture around clears of them; the
    /// errors the debug layer reported, if the device has it.
    fn records_on_parts(gpu: GpuContext) -> Option<Vec<String>> {
        const R32G8X24_TYPELESS: u32 = 19;
        const D32_FLOAT_S8X24_UINT: u32 = 20;
        let gpu = Arc::new(gpu);
        let resolver = Arc::new(resolver(&gpu));
        let mut replayer = Replayer::new(gpu.clone(), Box::new(resolver.clone()), false).unwrap();
        let all = [0xffff_ffff, 0, 0, 0, 0, 0];
        let (read, target) = (LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET);
        let (unordered, depth) = (LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE);
        let mut r = Recording::new();

        // The texture is made with a move owed to each of its other mips, and
        // mip 1 is in unordered access when the whole is moved there.
        let chain = textured(1, RGBA8, [1, 3], UNORDERED);
        let of_chain = [0, 1].map(|mip| {
            let view = fixture::render_target_desc(RGBA8, mip);
            bound(&chain, TargetKind::RenderTarget, &view)
        });
        push_record(&mut r, &chain, all, [target, read]);
        let mip = [1, 1, 0, 1, 0, 1];
        push_record(&mut r, &chain, mip, [read, target]);
        push_clear(&mut r, &of_chain[1], 0);
        push_record(&mut r, &chain, mip, [target, unordered]);
        push_record(&mut r, &chain, [0, 1, 0, 1, 0, 1], [read, target]);
        push_clear(&mut r, &of_chain[0], 0);
        push_record(&mut r, &chain, all, [LAYOUT_UNDEFINED, unordered]);
        push_record(&mut r, &chain, all, [unordered, read]);

        let array = textured(2, R32_TYPELESS, [3, 1], DEPTH);
        for slice in 0..3 {
            let view = fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, slice, 1);
            push_clear(
                &mut r,
                &bound(&array, TargetKind::Depth, &view),
                CLEAR_DEPTH,
            );
            push_record(&mut r, &array, [slice, 0, 0, 0, 0, 0], [depth, read]);
        }
        push_record(&mut r, &array, all, [read, depth]);

        let planes = textured(3, R32G8X24_TYPELESS, [1, 1], DEPTH);
        let view = fixture::depth_desc(D32_FLOAT_S8X24_UINT, DSV_TEXTURE2D, 0, 0, 0);
        let both = bound(&planes, TargetKind::Depth, &view);
        // The description's flags follow its format and dimension.
        let view = fixture::with(view, 8, READ_ONLY_DEPTH);
        let stencil = bound(&planes, TargetKind::Depth, &view);
        let of_depth = [0, 1, 0, 1, 0, 1];
        push_clear(&mut r, &both, CLEAR_DEPTH | CLEAR_STENCIL);
        push_record(&mut r, &planes, of_depth, [depth, read]);
        push_clear(&mut r, &stencil, CLEAR_STENCIL);
        push_record(&mut r, &planes, of_depth, [read, depth]);
        push_clear(&mut r, &both, CLEAR_DEPTH | CLEAR_STENCIL);

        // A copy makes its texture with a move owed to the other mip, recorded
        // before it: nothing comes after it that would record one.
        let (source, onto) = (textured(5, RGBA8, [1, 2], 0), textured(6, RGBA8, [1, 2], 0));
        let first = [0, 0, 0, 0, 0, 0];
        let view = fixture::render_target_desc(RGBA8, 0);
        let drawn = bound(&source, TargetKind::RenderTarget, &view);
        push_clear(&mut r, &drawn, 0);
        push_record(&mut r, &source, first, [target, LAYOUT_COPY_SOURCE]);
        push_record(&mut r, &onto, all, [target, read]);
        push_record(&mut r, &onto, first, [read, LAYOUT_COPY_DEST]);
        let textures = TextureCopy::recorded(&onto, &source).unwrap();
        let textures = r.copy(&textures).unwrap();
        let copied = Copied::One { dst: 0, src: 0 };
        r.push(Command::CopyTexture { copied, textures });

        let messages = gpu.device().cast::<ID3D12InfoQueue>().ok();
        // SAFETY: the queue is live.
        let first = (messages.as_ref()).map(|queue| unsafe { queue.GetNumStoredMessages() });
        let executed = replayer.execute(&[&r]);
        assert_eq!(
            (executed.barriers_made, executed.clears_made),
            (15, 9),
            "{executed:?}"
        );
        assert_eq!(executed.copies_made, 1, "{executed:?}");
        assert!(resolver.owed().is_empty());

        // A texture made for work that was then refused, read back with what
        // it is owed recorded first, each mip in a state of its own.
        let apart = textured(4, RGBA8, [1, 2], 0);
        assert!(!made(barrier(&resolver, 4, STATE_TEXTURE_READ)));
        let view = fixture::render_target_desc(RGBA8, 0);
        let wanted = part_to(&apart, [0, 1, 0, 1, 0, 1], STATE_RENDER_TARGET);
        assert!(!made(resolver.resource(&wanted)));
        assert!(resolver
            .render_target(&bound(&apart, TargetKind::RenderTarget, &view))
            .is_some());
        let texture = resolver.host_target(4).unwrap();
        let state = states_of(&resolver, &wanted)[0].unwrap();
        let state = D3D12_RESOURCE_STATES(state as i32);
        replayer.read_back(&texture, state).unwrap();
        assert!(resolver.owed().is_empty());

        Some(debug_errors_from(&messages?, first?))
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): each record
    /// on part of a texture is applied and the clears around them made, and
    /// what a texture is owed is recorded with them. On WARP, with the debug
    /// layer off, so it does not prove any state right to Direct3D.
    #[test]
    fn records_on_parts_are_applied_around_clears() {
        records_on_parts(require_gpu!(warp()));
    }

    /// The same with the debug layer on, which reports an error for each
    /// subresource moved from, or used in, a state it is not in.
    #[test]
    #[ignore = "debug layer: needs the Graphics Tools; run with --include-ignored"]
    fn records_on_parts_give_no_message_of_the_debug_layer() {
        let adapter = Adapter::enumerate(AdapterKind::Warp, true);
        let gpu = adapter.and_then(|adapter| GpuContext::new(&adapter));
        assert_eq!(records_on_parts(require_gpu!(gpu)), Some(Vec::new()));
    }

    /// What this proves (docs/shader-draw-form.md §12.4 step 125): a slice no
    /// record had named starts in the state of its texture's first use, so
    /// one whose first record was refused is moved from there by the next,
    /// though that only takes it back to the layout the title had it in.
    #[test]
    fn a_slice_no_record_had_named_is_moved_from_where_its_texture_started() {
        let gpu = Arc::new(require_gpu!(warp()));
        let resolver = Arc::new(resolver(&gpu));
        let mut replayer = Replayer::new(gpu.clone(), Box::new(resolver.clone()), false).unwrap();
        let (read, depth) = (LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE);
        let array = textured(1, R32_TYPELESS, [2, 1], DEPTH | UNORDERED);
        let slice = |n| [n, 0, 0, 0, 0, 0];
        let view = fixture::depth_desc(fixture::DEPTH_FORMAT, DSV_TEXTURE2DARRAY, 0, 0, 1);
        let mut r = Recording::new();
        push_record(&mut r, &array, slice(0), [read, depth]);
        push_clear(
            &mut r,
            &bound(&array, TargetKind::Depth, &view),
            CLEAR_DEPTH,
        );
        push_record(&mut r, &array, slice(0), [depth, read]);
        // Direct3D has no unordered access to a depth texture.
        push_record(&mut r, &array, slice(1), [read, LAYOUT_UNORDERED_ACCESS]);
        push_record(&mut r, &array, slice(1), [LAYOUT_UNORDERED_ACCESS, read]);
        let executed = replayer.execute(&[&r]);
        assert_eq!((executed.barriers_made, executed.clears_made), (3, 1));
        assert_eq!(executed.barriers_refused.of(Unresolved::Resource), 1);
        assert_eq!(executed.barriers_refused.total(), 1, "{executed:?}");
        assert_eq!(held_in(&resolver, 1), Some(STATE_ALL_SHADER_RESOURCE));
    }

    #[test]
    fn a_stage_with_no_stop_slots_points_inside_the_piece() {
        let s = 0x1000;
        let at = |slots, reports| stage_stops(s, slots, piece_parts(slots, reports).0);
        let none = [false; 3];
        assert_eq!(at([3, 2, 1], none), [s, s + 12, s + 20]);
        // No pixel entry: its slots and the geometry's would start one
        // past the vertex slots, past a piece of 3.
        assert_eq!(at([3, 0, 0], none), [s, s, s]);
        assert_eq!(at([3, 0, 1], none), [s, s, s + 12]);
        assert_eq!(at([3, 2, 0], none), [s, s + 12, s]);
        // The three dwords of an address after the slots of each stage that
        // reports one.
        assert_eq!(piece_parts([3, 2, 1], none), ([0, 3, 5], 6));
        let vertex = [true, false, false];
        assert_eq!(piece_parts([3, 2, 1], vertex), ([0, 6, 8], 9));
        assert_eq!(at([3, 2, 1], vertex), [s, s + 24, s + 32]);
        assert_eq!(at([3, 0, 0], vertex), [s, s, s]);
        let both = [true, true, false];
        assert_eq!(piece_parts([3, 2, 1], both), ([0, 6, 11], 12));
    }

    #[test]
    fn a_stage_reports_its_address_only_where_a_load_not_given_stopped_it() {
        let learns = |slots: &[usize]| Some(Arc::from(slots));
        let pending = |not_given, given| Pending {
            at: 0,
            what: Subject::Description(7),
            work: PieceWork::Draw {
                vertices: 3,
                instances: 1,
            },
            stages: DRAW_STAGES,
            stop_slots: [3, 2, 1],
            stop_names: Arc::default(),
            report: Some(StopReport {
                learner: Learner::Draws,
                not_given,
                given,
            }),
            targets: Some(1),
            first_made: false,
        };
        let given = Some(Given::default());
        // Vertex slots, its address, pixel slots, its address, geometry slot.
        let both = pending([learns(&[2]), learns(&[0, 1])], given.clone());
        let piece = [0, 0, 5, 1, 0x40, 0x2, 0, 7, 1, 0x80, 0x3, 9];
        let (counts, reported) = both.split(&piece);
        assert_eq!(counts, [0, 0, 5, 0, 7, 9]);
        assert_eq!(reported, [Some(0x2_0000_0040), Some(0x3_0000_0080), None]);
        assert_eq!(
            both.missed(&counts, reported),
            [Some(0x2_0000_0040), Some(0x3_0000_0080)]
        );
        // The vertex entry stopped for another reason, and the pixel's only
        // stopped in the slot of the same number of the stage before it.
        let counts = [0, 5, 0, 0, 0, 9];
        assert!(both.missed(&counts, reported).is_empty());
        let counts = [1, 1, 0, 0, 0, 0];
        assert!(both.missed(&counts, reported).is_empty());
        // Only the pixel entry learns: the vertex buffer has no address.
        let pixel = pending([None, learns(&[1])], given);
        let (counts, reported) = pixel.split(&[0, 0, 5, 0, 7, 1, 0x80, 0x3, 9]);
        assert_eq!(counts, [0, 0, 5, 0, 7, 9]);
        assert_eq!(reported, [None, Some(0x3_0000_0080), None]);
        assert_eq!(pixel.missed(&counts, reported), [Some(0x3_0000_0080)]);
        // A dispatch's default entry has no address, and is counted.
        let default = pending([learns(&[2]), None], None);
        let (counts, reported) = default.split(&[0, 0, 5, 0, 7, 9]);
        assert_eq!(default.missed(&counts, reported), [None]);
    }

    #[test]
    fn a_report_is_read_only_when_its_flag_is_set() {
        assert_eq!(reported_address(&[1, 0x40, 0x2]), Some(0x2_0000_0040));
        assert_eq!(reported_address(&[0, 0x40, 0x2]), None, "no wave wrote it");
        assert_eq!(reported_address(&[1, 0x40]), None, "not a whole report");
        assert_eq!(MISS_DWORDS, 3);
    }

    #[test]
    fn each_reached_slot_is_named_by_its_stage_and_reason() {
        let pending = Pending {
            at: 0,
            what: Subject::Description(7),
            work: PieceWork::Draw {
                vertices: 3,
                instances: 1,
            },
            stages: DRAW_STAGES,
            stop_slots: [3, 2, 1],
            stop_names: Arc::new([
                vec!["a".to_string(), "b".to_string(), "c".to_string()],
                vec!["d".to_string()],
            ]),
            report: None,
            targets: Some(3),
            first_made: true,
        };
        assert_eq!(
            pending.reached(&[0, 5, 1, 0, 2, 9]),
            [
                ("description 7: vertex stopped at b".to_string(), 5),
                ("description 7: vertex stopped at c".to_string(), 1),
                ("description 7: pixel stopped at slot 1".to_string(), 2),
                ("description 7: geometry stopped at slot 0".to_string(), 9),
            ]
        );
        assert_eq!(pending.reached(&[0; 6]), []);
        let dispatch = Pending {
            at: 0,
            what: Subject::Program(3),
            work: PieceWork::Dispatch {
                groups: 2,
                passes: 1,
            },
            stages: COMPUTE_STAGES,
            stop_slots: [3, 0, 0],
            stop_names: Arc::new([vec!["a".to_string(), "b".to_string()], Vec::new()]),
            report: None,
            targets: None,
            first_made: false,
        };
        assert_eq!(
            dispatch.reached(&[0, 4, 2]),
            [
                ("compute program 3: compute stopped at b".to_string(), 4),
                (
                    "compute program 3: compute stopped at slot 2".to_string(),
                    2
                ),
            ]
        );
        // A failed list's piece names a draw's targets and first make.
        assert_eq!(
            piece_name(&pending),
            "description 7, 3 targets, first made draw"
        );
        let again = Pending {
            first_made: false,
            ..pending
        };
        assert_eq!(piece_name(&again), "description 7, 3 targets");
        assert_eq!(piece_name(&dispatch), "compute program 3");
    }
}
