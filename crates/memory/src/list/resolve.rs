//! What the first real resolver decides without a GPU
//! (docs/shader-draw-form.md §9.6; §9.9 step 11, first-draw PR K): whether
//! a draw's bound targets are the ones its pipeline was made for, whether
//! its targets' earlier contents count, which values its launch SGPRs
//! take (§9.9 step 8), and how many stop reasons a draw's `stops` buffers
//! say were reached.
//!
//! For a description whose vertex entry fetches (design vertex-fetch.md
//! F7): the bound vertex buffers its plan reads, written into the launch
//! block's buffer headers ([`fetch_buffers`], which also drops a draw whose
//! pipeline's fetch plan is not its entries', F3), the title address
//! whose region the draw reads as memory ([`memory_address`]), whether
//! a lone buffer lies in that region ([`region_refusal`]; several are given
//! regions of their own, [`named_buffer_regions`]), and, for the log,
//! vertex 0 of each decoded by the plan ([`vertex_line`]) and what a made
//! draw assumes ([`fetch_assumed_line`], F8).

use super::evidence::{heap_records, HeapIndex};
use super::replay::{Bindings, ComputeDispatch, Draw, MeshDraw, Unresolved};
use super::shader_view::R8G8B8A8_UNORM;
use super::table::{ReadDescriptor, TableDescriptor, TableRead, DESCRIPTOR_DWORDS};
use super::target::Target;
use super::view::{descriptor_bytes, BufferView, DESCRIPTOR_BYTES, RESOURCE_DESC_BYTES};
use super::{RootView, VertexBuffer, ViewHeap};
use crate::DrawPipeline;
use anaconda_pipeline::launch::{Launch, LaunchRefusal, Source, SourceKind, StageMap};
use anaconda_pipeline::{may_reject, overwrites_all, Blend};
use anaconda_texture::{Description, DESCRIPTION_BYTES};
use anaconda_wave::export::half_to_single;
use anaconda_wave::fetch::{Buffer, BufferRefusal, FLOAT_BYTES, HALF_BYTES};
use anaconda_wave::image::{BufferSite, ImageSite, ImageUse, Load, LoadBase, Step, Word};
use anaconda_wave::memory::{
    pointer_base, scalar_descriptor, scalar_offset, widened, Buffer as ScalarBuffer, BASE_HIGH,
};
use anaconda_wave::mesh::GROUP_WAVES;
use anaconda_wave::scalar::{extracted, EXTRACT_FIELD, FIELD_WIDTH, PURE};
use anaconda_wave::Refusal;
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// DXGI_FORMAT_UNKNOWN: no depth target.
const NO_DEPTH: u32 = 0;

/// What a description's host pipeline says of the draws made with it,
/// kept when the pipeline is first asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawFacts {
    /// Each render target's DXGI format, in order.
    pub targets: Vec<u32>,
    /// The depth target's DXGI format, 0 for none.
    pub depth: u32,
    /// Samples a pixel.
    pub samples: u32,
    /// Whether the carried state writes every value of each target it
    /// covers without reading the old one
    /// ([`anaconda_pipeline::overwrites_all`]).
    pub overwrites_all: bool,
    /// How the launch SGPRs are filled, or why not; shared, as every draw
    /// of the description reads it.
    pub launch: Result<Arc<Launch>, LaunchRefusal>,
    /// The stop slots of the vertex, pixel and geometry `stops` buffers
    /// (`crate::DrawPipeline::stop_slots`).
    pub stop_slots: [usize; 3],
    /// What each slot of the vertex and pixel `stops` buffers counts;
    /// shared, as every draw of the description reads it.
    pub stop_names: Arc<[Vec<String>; 2]>,
    /// Which of those count a load not given, for an entry that learns
    /// (`crate::DrawPipeline::learns`).
    pub learns: [Option<Arc<[usize]>>; 2],
    /// What the vertex entry's fetch plan reads of each vertex buffer slot
    /// (`crate::DrawPipeline::fetch`); shared, as every draw of the
    /// description reads it.
    pub fetch: Arc<[FetchFacts]>,
    /// Whether the pixel entry interpolates, runs its pixel's whole quad or
    /// is marked for waves of 32 lanes (`Hatch::InterpolationAssumed`).
    pub interpolates: bool,
    /// The images the vertex entry reads, or a mesh pipeline's waves, then
    /// those the pixel entry reads or stores to (`crate::DrawPipeline::images`); shared, as every
    /// draw of the description reads it.
    pub images: Arc<[Vec<ImageUse>; 2]>,
    /// Whether the pixel entry stores under a depth or stencil test that may
    /// reject its pixel (`Hatch::PixelStoreDepthAssumed`).
    pub store_depth_assumed: bool,
    /// The blend state the host pipeline was made with, for the draw
    /// probe's line ([`probe_line`]).
    pub blend: Blend,
    /// The dwords of one wave's state in the `waves` buffer of a mesh
    /// pipeline (`crate::MeshPipeline`); `None` for every other.
    pub wave_dwords: Option<usize>,
    /// For a draw given a list of regions (`crate::DrawPipeline::wide`),
    /// the table slots it is given them for; `None` for every other draw,
    /// which reads two regions. Shared, as every draw of the description
    /// reads it.
    pub wide_slots: Option<Arc<StageSlots>>,
    /// Where the V# of the buffer the vertex entry, then the pixel entry,
    /// stores to has its base from (`crate::DrawPipeline::written`).
    pub written: [Option<BufferSite>; 2],
}

/// The table slots the wide entries of a draw name, root parameter and
/// slot, each once and sorted: the vertex or mesh stage's, then those the
/// pixel stage alone names (docs/shader-draw-form.md §12.4 step 93).
pub type StageSlots = [Vec<(u8, u16)>; 2];

/// What a vertex entry's fetch plan reads of each vertex in one vertex
/// buffer (`anaconda_shader::input::Fetch`, design vertex-fetch.md F4, F7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchFacts {
    /// The vertex buffer slot.
    pub slot: u32,
    /// The bytes of a vertex its inputs read: the largest offset plus its
    /// format's bytes.
    pub reads: u32,
    /// Each input on it, in the plan's order.
    pub inputs: Vec<FetchInput>,
}

/// One input of a fetch plan, as the vertex-0 line decodes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchInput {
    /// The semantic name and index, as the title's signature gives them.
    pub semantic: String,
    /// The byte offset in a vertex.
    pub offset: u32,
    /// The components of the element's format.
    pub components: u32,
    /// The bytes of one component: [`FLOAT_BYTES`] for a float,
    /// [`HALF_BYTES`] for a half float,
    /// [`UNORM8_BYTES`](anaconda_wave::fetch::UNORM8_BYTES) for a
    /// normalised byte.
    pub component_bytes: u32,
}

impl DrawFacts {
    /// The facts of `pipeline`.
    pub fn of(pipeline: &DrawPipeline<'_>) -> DrawFacts {
        let [first, pixel] = pipeline.table_slots;
        let own = pixel.iter().filter(|slot| !first.contains(slot)).copied();
        let images = pipeline.images[1].iter().any(|image| image.stored);
        let stores = images || pipeline.written[1].is_some();
        DrawFacts {
            targets: pipeline.targets.to_vec(),
            depth: pipeline.depth,
            samples: pipeline.samples,
            overwrites_all: overwrites_all(pipeline.state, pipeline.targets.len(), pipeline.depth),
            launch: pipeline.launch.map(|l| Arc::new(l.clone())),
            stop_slots: pipeline.stop_slots,
            stop_names: Arc::new(pipeline.stop_names.map(<[String]>::to_vec)),
            learns: pipeline.learns.map(|slots| slots.map(Arc::from)),
            fetch: pipeline.fetch.into(),
            interpolates: pipeline.interpolates,
            images: Arc::new(pipeline.images.map(<[ImageUse]>::to_vec)),
            store_depth_assumed: stores && may_reject(&pipeline.state.depth_stencil),
            blend: pipeline.state.blend,
            wave_dwords: pipeline.mesh.map(|mesh| mesh.wave_dwords),
            wide_slots: pipeline
                .wide()
                .then(|| Arc::new([first.to_vec(), own.collect()])),
            written: pipeline.written.map(Option::<&_>::cloned),
        }
    }
}

/// A vertex buffer view a draw fetches from, and the buffer its launch
/// block's header gives the fetch.
pub type Fetched = (VertexBuffer, Buffer);

/// The vertex buffer `draw`, made with a pipeline of `facts`, binds at each
/// slot its description's fetch plan reads (design vertex-fetch.md F7), in
/// the plan's order; none when the plan fetches nothing. Refused as
/// [`Unresolved::LayoutChanged`] when its pipeline's plan is not its
/// entries' ([`Draw::plan_changed`], F3), whether or not they fetch; as
/// [`Unresolved::VertexBuffer`] when one of those slots is not bound, or its
/// view is one the fetch cannot read ([`Buffer::checked`]: a stride of 0, an
/// address or stride not a multiple of 4, or the inputs reading past the
/// stride).
pub fn fetch_buffers(facts: &DrawFacts, draw: &Draw) -> Result<Vec<Fetched>, Unresolved> {
    if draw.plan_changed.is_some() {
        return Err(Unresolved::LayoutChanged);
    }
    let fetched = facts.fetch.iter().map(|fetch| fetch_view(fetch, draw));
    let fetched: Result<_, _> = fetched.collect();
    fetched.map_err(|_| Unresolved::VertexBuffer)
}

/// The view `draw` binds at the slot `fetch` reads and its buffer, or why
/// the fetch cannot read it: `None` when the slot is not bound, else the
/// [`Buffer::checked`] refusal, so the vertex-0 line names the check.
pub fn fetch_view(fetch: &FetchFacts, draw: &Draw) -> Result<Fetched, Option<BufferRefusal>> {
    let view = draw.vertex_buffers.get(&fetch.slot).ok_or(None)?;
    let buffer =
        Buffer::checked(view.address, view.size, view.stride, fetch.reads).map_err(Some)?;
    Ok((*view, buffer.from_vertex(draw.first_vertex)))
}

/// The title address whose region a draw reads as memory (design
/// vertex-fetch.md F7): its first root view's, as [`launch_sgprs`] gives
/// it in `view`, or with no root view that of the first `fetched` vertex
/// buffer, so the region opened there holds the buffer's allocation.
pub fn memory_address(view: Option<u64>, fetched: Option<&VertexBuffer>) -> Option<u64> {
    view.or(fetched.map(|buffer| buffer.address))
}

/// The title address whose region a draw's entries are given as their
/// second memory region (`memory1`): the handle of the descriptor table
/// of the least root parameter its launch map names and the draw binds,
/// else `None`. The least, not the first by SGPR: an entry that reads two
/// regions names root parameter 0's table alone, and the other stage may
/// name a later one in an SGPR before it (docs/shader-draw-form.md §12.4
/// step 93). A table's SGPR holds only the low half of the
/// handle, and the descriptors read through it point back at the first
/// region, so a wave reading both needs the table's region too. Those of
/// the later tables follow in a draw given a list ([`table_regions`]).
pub fn table_address(launch: &Launch, draw: &Bindings) -> Option<u64> {
    let bound = launch.sources.iter().filter_map(|source| {
        let SourceKind::Table { parameter } = source.kind else {
            return None;
        };
        let parameter = u32::from(parameter);
        Some((parameter, *draw.tables.get(&parameter)?))
    });
    bound.min().map(|(_, handle)| handle)
}

/// The title address whose region a dispatch's waves are given as their
/// first memory region (compute replay plan C4): the handle of the first
/// descriptor table its launch map names, in launch order, when that table
/// is bound, else `None`. No root view is bound for a dispatch, so its
/// tables are where its descriptors, and so its buffers' addresses, are
/// read from; the others' regions follow ([`table_regions`]).
pub fn dispatch_table_address(map: &StageMap, dispatch: &ComputeDispatch<'_>) -> Option<u64> {
    map.sources.iter().find_map(|source| match source.kind {
        SourceKind::Table { parameter } => dispatch.tables.get(&u32::from(parameter)).copied(),
        _ => None,
    })
}

/// A table slot a dispatch's launch rows name that gives no buffer
/// ([`Unresolved::ComputeDescriptor`], [`dispatch_buffers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorRefusal {
    /// The table's root parameter.
    pub parameter: u8,
    /// The slot, in descriptors.
    pub slot: u16,
    /// The slot's dwords as the queue read them at the execute, `None`
    /// when the table's bytes were not read.
    pub raw: Option<[u32; DESCRIPTOR_DWORDS]>,
}

impl std::fmt::Display for DescriptorRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (parameter, slot) = (self.parameter, self.slot);
        write!(
            f,
            "root table {parameter} slot {slot} holds no view the host made: "
        )?;
        match self.raw {
            Some(raw) => write!(f, "{raw:08x?}"),
            None => f.write_str("its table was not read at the execute"),
        }
    }
}

/// A buffer a dispatch reads or writes through a table slot its launch
/// rows name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotBuffer {
    /// The table's root parameter.
    pub parameter: u8,
    /// The slot, in descriptors.
    pub slot: u16,
    /// The view the host recorded in the slot's descriptor, or the bytes
    /// a V# the title wrote itself bounds ([`BufferView::bounded`]).
    pub view: BufferView,
    /// Whether the slot holds a V# the title wrote itself, not a host's
    /// record (docs/shader-draw-form.md §12.4 step 41).
    pub title_written: bool,
}

/// The table read `dispatch` holds for root parameter `parameter` at the
/// handle it binds there, if the queue read one.
fn table_read<'a>(dispatch: &ComputeDispatch<'a>, parameter: u8) -> Option<&'a TableRead> {
    let handle = dispatch.tables.get(&u32::from(parameter));
    dispatch
        .tables_read
        .iter()
        .find(|read| read.index == u32::from(parameter) && Some(&read.handle) == handle)
}

/// The descriptor the queue read at `slot` of `read`, `None` when the
/// table or that slot was not read.
fn read_slot(read: Option<&TableRead>, slot: u16) -> Option<&ReadDescriptor> {
    read?.descriptors.as_ref()?.get(usize::from(slot))
}

/// The buffers in the table `slots` a compute program's rows name
/// (`anaconda_pipeline::launch::table_slots`), from what the queue read of
/// `dispatch`'s tables at the execute, every named slot alike
/// (docs/shader-draw-form.md §12.4 step 41); or the first named slot whose
/// bytes an unserved view creation left, or whose table, or whose slot of
/// it, was not read. An image's T# is no buffer and is passed over (step
/// 83). A host's record names its view. A V# the title wrote itself, with a bound, is
/// the buffer of the bytes it bounds, as the console's wave reads it,
/// unless a view creation of any kind the host did not serve last named
/// the slot: the title's GPU then uses a view there that the bytes do not
/// name. A slot whose first dwords are a buffer descriptor of
/// `num_records` 0 (eight zero dwords among them, a free-list link among
/// them) is a buffer of no bytes
/// ([`super::table::ReadDescriptor::names_no_bytes`], step 40): every
/// access through it is out of range, whatever its base, so it is passed
/// over, as no region is needed for it, unless such a creation named it
/// ([`TableRead::unserved_slots`]). Slots the rows do not name are never
/// looked at: a table lies in a ring, and its neighbours' descriptors
/// follow it. A slot of `non_buffer`, which the program never reads a
/// buffer descriptor from
/// (`anaconda_shader::container::non_buffer_slots`), is passed over
/// once its table was read, whatever it holds or whether that slot was
/// read (one past [`super::table::SLOTS_READ_MOST`] or past a readable
/// prefix is not): an image's T# there is the
/// image instruction's to take or refuse by its own name, not this
/// check's, and a buffer view there is memory the program reads no
/// buffer from, so no region is opened for it.
pub fn dispatch_buffers(
    slots: &[(u8, u16)],
    non_buffer: &[(u8, u16)],
    dispatch: &ComputeDispatch<'_>,
) -> Result<Vec<SlotBuffer>, DescriptorRefusal> {
    let mut buffers = Vec::new();
    for &(parameter, slot) in slots {
        let read = table_read(dispatch, parameter);
        // Passed over once its table was read, read that far or not.
        let table_read = read.is_some_and(|read| read.descriptors.is_some());
        if table_read && non_buffer.contains(&(parameter, slot)) {
            continue;
        }
        let descriptor = read_slot(read, slot);
        let refusal = DescriptorRefusal {
            parameter,
            slot,
            raw: descriptor.map(|descriptor| descriptor.raw),
        };
        let descriptor = descriptor.ok_or(refusal)?;
        // A buffer of no bytes needs no region; unless an unserved view
        // creation last named the slot, so the title's GPU reads a buffer
        // there that these dwords do not name.
        let unserved = read.is_some_and(|read| read.slot_unserved(slot));
        if descriptor.names_no_bytes() && !unserved {
            continue;
        }
        // An image's T# (or a swizzled buffer's) is passed over with no
        // region, as the free-list link the title left there was before
        // its view was served (§12.4 step 83): an image instruction takes
        // it or stops by its own name, and a buffer access through it
        // fails the wave's check of the descriptor and stops, counted.
        // shortcut: the survey returns no slots both when it finds none
        // and when it cannot tell, so a program that reads a buffer there
        // stops and is not refused; make the survey say "cannot tell" and
        // refuse by it.
        if descriptor.decoded == TableDescriptor::NotBuffer && !unserved {
            continue;
        }
        let (view, title_written) = slot_view(descriptor, unserved).ok_or(refusal)?;
        buffers.push(SlotBuffer {
            parameter,
            slot,
            view,
            title_written,
        });
    }
    Ok(buffers)
}

/// The buffers in the `slots` a wide draw's stages name of the `tables`
/// its launch does, each stage's in order, as its entries find them
/// (docs/shader-draw-form.md §12.4 steps 86 and 93): those they are given
/// regions for. `read` gives the dwords of so many descriptors from a title
/// address. Each run of adjacent named slots is one read, and nothing
/// between two runs is read; a run that cannot be read whole, as one whose
/// table runs on into the next commit, is read slot by slot, and a slot's
/// failure is given back with its table.
/// No slot is refused for what it holds, as it is a guess of what the
/// waves read: one holding no buffer (an image's T#, a buffer of no bytes)
/// is passed over, and a wave that reads through it stops, counted.
// shortcut: whether a view creation the host did not serve last named a
// slot is not asked here, unlike a dispatch's slots, so a wave is given the
// buffer the bytes name; ask `Descriptions::unserved`, as is done for the
// buffer a vertex stores to, once a run shows a draw that reads through one.
pub fn table_buffers<E>(
    slots: &StageSlots,
    tables: &[NamedTable],
    read: impl Fn(u64, usize) -> Result<Vec<u32>, E>,
) -> Result<Vec<SlotBuffer>, (NamedTable, E)> {
    let adjacent = |a: &(u8, u16), b: &(u8, u16)| a.0 == b.0 && a.1.checked_add(1) == Some(b.1);
    let mut buffers = Vec::new();
    for run in slots.iter().flat_map(|stage| stage.chunk_by(adjacent)) {
        let (parameter, first) = run[0];
        let Some(table) = tables.iter().find(|table| table.parameter == parameter) else {
            continue;
        };
        let at = |slot: u16| table.address + u64::from(slot) * DESCRIPTOR_BYTES as u64;
        let dwords = read(at(first), run.len()).or_else(|_| {
            let slots = run.iter().map(|&(_, slot)| read(at(slot), 1));
            let slots: Result<Vec<_>, E> = slots.collect();
            slots.map(|slots| slots.concat())
        });
        let dwords = dwords.map_err(|why| (*table, why))?;
        for (&(_, slot), raw) in run.iter().zip(dwords.chunks_exact(DESCRIPTOR_DWORDS)) {
            let raw = raw.try_into().expect("a descriptor's dwords");
            if let Some((view, title_written)) = slot_view(&ReadDescriptor::of(raw, None), false) {
                buffers.push(SlotBuffer {
                    parameter,
                    slot,
                    view,
                    title_written,
                });
            }
        }
    }
    Ok(buffers)
}

/// The buffer `descriptor` names and whether the title wrote its V# itself:
/// the view the host's record in it says, else the bytes a title's V#
/// bounds, unless a view creation the host did not serve last named the
/// slot (`unserved`). `None` when it names neither.
fn slot_view(descriptor: &ReadDescriptor, unserved: bool) -> Option<(BufferView, bool)> {
    let recorded = descriptor.recorded().map(|view| (view, false));
    recorded.or_else(|| {
        let view = title_written_view(descriptor).filter(|_| !unserved)?;
        Some((view, true))
    })
}

/// The view of the bytes a V# the title wrote itself in `descriptor`
/// bounds, as a scalar load decodes it (`TableDescriptor::Buffer`), or
/// `None` when it is no buffer or bounds no bytes: a handle number decodes
/// as a base and 0 bytes, which is no V#.
fn title_written_view(descriptor: &ReadDescriptor) -> Option<BufferView> {
    let TableDescriptor::Buffer { base, bytes, .. } = descriptor.decoded else {
        return None;
    };
    BufferView::bounded(base, u32::try_from(bytes).ok()?)
}

/// What `attempt` makes of a dispatch given the slots it passes over as
/// no buffer's ([`dispatch_buffers`]' `non_buffer`): `known` when the
/// program's non-buffer slots were already surveyed, otherwise none. Only
/// when that is refused for a reason `liftable` says those slots can lift
/// is the program surveyed (`survey`, as
/// `anaconda_shader::container::non_buffer_slots`, kept by the caller so
/// it runs once a program) and, if it names any slot, `attempt` made again
/// with them. The survey costs about a lowering of the whole program, so
/// it is not made for the many programs no dispatch needs it for
/// (docs/shader-draw-form.md §12.4 step 26).
pub fn with_non_buffer_slots<'a, T, E>(
    known: Option<&'a [(u8, u16)]>,
    survey: impl FnOnce() -> &'a [(u8, u16)],
    liftable: impl Fn(&E) -> bool,
    mut attempt: impl FnMut(&[(u8, u16)]) -> Result<T, E>,
) -> Result<T, E> {
    if let Some(non_buffer) = known {
        return attempt(non_buffer);
    }
    match attempt(&[]) {
        Err(refusal) if liftable(&refusal) => {
            let non_buffer = survey();
            if non_buffer.is_empty() {
                Err(refusal)
            } else {
                attempt(non_buffer)
            }
        }
        made => made,
    }
}

/// What a region a dispatch's waves or a wide draw's entries are given was
/// opened for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenedFor {
    /// A draw's root view, or with none the first vertex buffer it fetches
    /// from ([`memory_address`]): its first region, always, of no bytes when
    /// it has neither.
    RootView,
    /// The first table the launch names: a dispatch's first region, always,
    /// and a draw's second ([`table_address`]), of no bytes when it has none
    /// of its own.
    Table,
    /// The table of this root parameter, where no region before held its
    /// named slots ([`table_regions`]).
    LaterTable(u8),
    /// The bound view heap ([`table_regions`]).
    ViewHeap,
    /// The vertex buffer bound at this slot, one of several the draw fetches
    /// from ([`named_buffer_regions`]).
    VertexBuffer(u32),
    /// The buffer a draw's vertices or pixels store to ([`written_base`]).
    Written,
    /// This named buffer.
    Buffer(SlotBuffer),
    /// The buffer of the view heap record a root constant indexes
    /// ([`heap_record_regions`]).
    HeapRecord(HeapIndex),
    /// A held commit an earlier dispatch's stop on the program's wide
    /// entry named, which that entry's table of learned commits cannot
    /// give ([`learned_regions`](super::learned::learned_regions),
    /// docs/shader-draw-form.md §12.4 steps 56 and 123).
    Learned,
}

impl std::fmt::Display for OpenedFor {
    /// As the line on a first made dispatch or wide draw says it, after
    /// the region.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenedFor::RootView => write!(f, "from the root view or vertex buffer"),
            OpenedFor::Table => write!(f, "from the first table"),
            OpenedFor::LaterTable(parameter) => write!(f, "for root table {parameter}"),
            OpenedFor::ViewHeap => write!(f, "from the view heap"),
            OpenedFor::VertexBuffer(slot) => write!(f, "for the vertex buffer at slot {slot}"),
            OpenedFor::Written => write!(f, "for what it stores"),
            OpenedFor::Buffer(from) => {
                let (parameter, slot) = (from.parameter, from.slot);
                write!(f, "from root table {parameter} slot {slot}")
            }
            OpenedFor::HeapRecord(index) => write!(
                f,
                "from the heap record {} (root constant {}[{}])",
                index.record, index.parameter, index.word
            ),
            OpenedFor::Learned => write!(f, "learned from a stop"),
        }
    }
}

/// What [`give_commit`] did for one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommitGiven {
    /// A region already given holds it; that region ends here.
    Held(u64),
    /// The held commit there was opened and given; it ends here.
    Opened(u64),
    /// No held commit holds it.
    Unheld,
    /// A held commit holds it, but `most` regions are given.
    Full,
    /// A held commit holds it, but it could not be opened there.
    NotOpened,
}

/// Gives the region at `at` to a dispatch or wide draw that has `given`,
/// at most `most` in all, unless one of `given` holds it: in a held commit
/// (`held`), the region `open` gives there, opened for `opened_for`. A
/// heap record's walk and a wide draw's buffer's take this step at each
/// byte not given, a learned commit once at its base
/// (docs/shader-draw-form.md §12.4 steps 52, 86 and 56). At most one
/// `held` lookup and one `open`.
pub(crate) fn give_commit<R, E>(
    given: &mut Vec<GivenRegion<R>>,
    at: u64,
    most: usize,
    held: &impl Fn(u64) -> bool,
    open: &mut impl FnMut(u64) -> Result<R, E>,
    span: &impl Fn(&R) -> (u64, u64),
    opened_for: OpenedFor,
) -> CommitGiven {
    let holder = given
        .iter()
        .map(|g| span(&g.region))
        .find(|&region| region_holds(region, at, 1));
    if let Some((base, len)) = holder {
        return CommitGiven::Held(base + len);
    }
    if !held(at) {
        return CommitGiven::Unheld;
    }
    if given.len() >= most {
        return CommitGiven::Full;
    }
    let opened = open(at).ok().filter(|r| region_holds(span(r), at, 1));
    let Some(region) = opened else {
        return CommitGiven::NotOpened;
    };
    let (base, len) = span(&region);
    given.push(GivenRegion { region, opened_for });
    CommitGiven::Opened(base + len)
}

/// A memory region a dispatch's waves or a wide draw's entries are given
/// ([`dispatch_regions`], [`named_buffer_regions`]), of the opener's type,
/// and what it was opened for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GivenRegion<R> {
    /// The region.
    pub region: R,
    /// What it was opened for.
    pub opened_for: OpenedFor,
}

/// Why [`table_regions`] or [`dispatch_regions`] gives a dispatch or a
/// wide draw no regions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionsRefusal<R, E> {
    /// No region could be opened at a buffer's first byte, for the opener's
    /// reason.
    Open(E),
    /// No region could be opened at the view heap's start, for the opener's
    /// reason.
    HeapNotOpened {
        /// The heap.
        heap: ViewHeap,
        /// The opener's reason.
        why: E,
    },
    /// The buffer does not lie whole in the `regions` given, which are
    /// already the most a dispatch is given.
    PastMost {
        /// The buffer.
        buffer: SlotBuffer,
        /// The regions given, in order.
        regions: Vec<R>,
    },
    /// The buffer runs on past the regions that hold its first bytes, and
    /// none could be opened where they end.
    Straddles {
        /// The buffer.
        buffer: SlotBuffer,
        /// Its first byte in no region.
        at: u64,
        /// The opener's reason.
        why: E,
    },
    /// A buffer whose base has a high half of 0, read by its low half,
    /// would be served bytes of `region`, a region given before the one
    /// that holds it: the wave widens a 32-bit address against each
    /// region in order, and a store takes the first that gives it.
    BufferShadowed {
        /// The buffer.
        buffer: SlotBuffer,
        /// The earlier region.
        region: R,
    },
    /// One of several vertex buffers a draw fetches from is not given whole.
    VertexBuffer {
        /// The slot it is bound at.
        slot: u32,
        /// The buffer.
        buffer: VertexBuffer,
        /// Why not.
        why: SpanRefusal<R, E>,
    },
    /// The view heap, read by its low half as its launch row holds it,
    /// would be served bytes of `region` at an address that is not theirs:
    /// one a wave is given before the heap's own, or a later table's, for
    /// the heap's bytes past its own.
    Shadowed {
        /// The heap.
        heap: ViewHeap,
        /// The region that would serve it.
        region: R,
    },
    /// The view heap starts at or above 4 GiB and its low half plus its
    /// bytes cross 4 GiB: the wave's 64-bit sum carries into a high half
    /// that is not the heap's, and is read as a true address.
    HeapCarries {
        /// The heap.
        heap: ViewHeap,
    },
    /// No region could be opened for the table, for the opener's reason.
    TableNotOpened {
        /// The table.
        table: NamedTable,
        /// The opener's reason.
        why: E,
    },
    /// The table does not lie whole in the `regions` given, which are
    /// already the most a dispatch is given.
    TablePastMost {
        /// The table.
        table: NamedTable,
        /// The regions given, in order.
        regions: Vec<R>,
    },
    /// The table, read by its low half as its launch row holds it, would be
    /// served bytes of `region`, given before the one that holds it, at an
    /// address that is not theirs.
    TableShadowed {
        /// The table.
        table: NamedTable,
        /// The earlier region.
        region: R,
    },
    /// The table starts at or above 4 GiB and its low half plus its named
    /// slots' bytes cross 4 GiB, as [`RegionsRefusal::HeapCarries`].
    TableCarries {
        /// The table.
        table: NamedTable,
    },
}

/// The region a dispatch or a wide draw whose launch names the view `heap`
/// is given for it after those `before`: the first table's, which a
/// draw has after its root view's (docs/shader-draw-form.md §12.4 steps 43
/// and 104). `None` when the heap starts in one of them, else the region
/// `open` gives at its start. `span` gives a region's first byte and
/// bytes. A heap's span may run on past that region: a title's heap can
/// hold its table rings in the commits after its own, which are then
/// regions of their own or not given, and a record read there outside
/// every region stops the wave, counted. Refused, before anything is
/// opened, as [`RegionsRefusal::HeapCarries`] when the wave's sum of the
/// heap's low half and an offset would carry into a high half that is
/// not the heap's. Only the regions of `before` can serve an address in the
/// heap's, taken by its low half, before the heap's own does: refused as
/// [`RegionsRefusal::Shadowed`] when one would serve any of the heap's at
/// another true address ([`low_span_misreads`]), though another of them
/// holds the heap's start; where one truly lies
/// inside the heap's span it serves those addresses their own bytes. The
/// heap's bytes past that region are [`table_regions`]' to check.
/// Then refused as [`RegionsRefusal::HeapNotOpened`] when none is opened.
fn heap_region<R: Clone, E>(
    before: &[GivenRegion<R>],
    heap: ViewHeap,
    open: impl FnOnce(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> Result<Option<R>, RegionsRefusal<R, E>> {
    if low_sum_carries(heap.start, heap.bytes) {
        return Err(RegionsRefusal::HeapCarries { heap });
    }
    let misreads = |given: &&GivenRegion<R>| {
        let (base, len) = span(&given.region);
        low_span_misreads(heap.start, heap.bytes, base, len)
    };
    if let Some(given) = before.iter().find(misreads) {
        let region = given.region.clone();
        return Err(RegionsRefusal::Shadowed { heap, region });
    }
    let holds_start = |g: &GivenRegion<R>| region_holds(span(&g.region), heap.start, 1);
    if before.iter().any(holds_start) {
        return Ok(None);
    }
    let opened = open(heap.start).map(Some);
    opened.map_err(|why| RegionsRefusal::HeapNotOpened { heap, why })
}

/// A bound descriptor table launch rows name, as far as they name its slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NamedTable {
    /// Its root parameter.
    pub parameter: u8,
    /// The handle bound there: its first descriptor's title address.
    pub address: u64,
    /// The bytes to the end of its last named slot, one descriptor at
    /// least.
    pub bytes: u64,
}

/// The tables the launch rows `sources` name that `tables` binds, by root
/// parameter, in launch order, each as far as `slots` (root parameter and
/// slot) name of it, and each once: the two stages of a draw may name one
/// in an SGPR each.
pub fn named_tables(
    sources: &[Source],
    slots: &[(u8, u16)],
    tables: &BTreeMap<u32, u64>,
) -> Vec<NamedTable> {
    let named = sources.iter().enumerate().filter_map(|(n, source)| {
        let SourceKind::Table { parameter } = source.kind else {
            return None;
        };
        if sources[..n].iter().any(|before| before.kind == source.kind) {
            return None;
        }
        let named = slots
            .iter()
            .filter(|&&(p, _)| p == parameter)
            .map(|&(_, slot)| u64::from(slot) + 1)
            .max();
        Some(NamedTable {
            parameter,
            address: *tables.get(&u32::from(parameter))?,
            bytes: named.unwrap_or(1) * DESCRIPTOR_BYTES as u64,
        })
    });
    named.collect()
}

/// Why [`give_span`] did not give a whole span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanRefusal<R, E> {
    /// It does not lie whole in these regions, already the most.
    PastMost(Vec<R>),
    /// No region could be opened at this byte of it, for the opener's
    /// reason.
    NotOpened(u64, E),
    /// This region, given before the one that holds some of it, would serve
    /// that part at another address.
    Shadowed(R),
}

/// Gives a dispatch or a wide draw that has `given`, at most `most` in all,
/// every one of `bytes`: one a given region holds moves on to that region's
/// end, and at any other the region `open` gives there is added, opened for
/// `opened_for`. Waves that take their address by its `low` half widen it
/// against each region in order, so a region before the one that holds them
/// must not answer it.
fn give_span<R: Clone, E>(
    given: &mut Vec<GivenRegion<R>>,
    bytes: Range<u64>,
    low: bool,
    most: usize,
    open: &mut impl FnMut(u64) -> Result<R, E>,
    span: &impl Fn(&R) -> (u64, u64),
    opened_for: OpenedFor,
) -> Result<(), SpanRefusal<R, E>> {
    let mut at = bytes.start;
    while at < bytes.end {
        let holds = |g: &GivenRegion<R>| region_holds(span(&g.region), at, 1);
        let Some(held) = given.iter().position(holds) else {
            if given.len() >= most {
                let regions = given.iter().map(|g| g.region.clone());
                return Err(SpanRefusal::PastMost(regions.collect()));
            }
            let region = open(at).map_err(|why| SpanRefusal::NotOpened(at, why))?;
            given.push(GivenRegion { region, opened_for });
            continue;
        };
        let (base, len) = span(&given[held].region);
        let held_end = bytes.end.min(base + len);
        let misreads = |g: &&GivenRegion<R>| {
            let (base, len) = span(&g.region);
            low && low_span_misreads(at, held_end - at, base, len)
        };
        if let Some(earlier) = given[..held].iter().find(misreads) {
            return Err(SpanRefusal::Shadowed(earlier.region.clone()));
        }
        at = held_end;
    }
    Ok(())
}

/// The regions waves are given for the `tables` their launch names
/// ([`named_tables`]), at most `most` in all: `given`, the first table's,
/// which a draw has after its root view's; the view `heap`'s, when the
/// launch names it ([`named_view_heap`]) and none of `given` holds its
/// start; then the region `open` gives at each byte of a
/// table's named slots that no region given so far holds; `span` gives a
/// region's first byte and bytes. A table one holds adds none. Waves take
/// a table and the heap by their low halves, widened against each region in
/// order, so these
/// come before any buffer's: a title's buffer commit can span over half of
/// the 4 GiB window, and would serve a table after it its own bytes.
/// Refused as [`RegionsRefusal::HeapCarries`], [`RegionsRefusal::Shadowed`]
/// or [`RegionsRefusal::HeapNotOpened`] when the heap can be given none, as
/// [`RegionsRefusal::TableCarries`] as a heap is, as
/// [`RegionsRefusal::TableShadowed`] when a region before the one that
/// holds a table's slot would serve it at another address, as
/// [`RegionsRefusal::Shadowed`] when a region opened here would so serve
/// bytes of the heap that no region before holds, and when a region is
/// past `most` or cannot be opened: the launch names the table, so its
/// waves are taken to read it.
pub fn table_regions<R: Clone, E>(
    mut given: Vec<GivenRegion<R>>,
    tables: &[NamedTable],
    heap: Option<ViewHeap>,
    most: usize,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> Result<Vec<GivenRegion<R>>, RegionsRefusal<R, E>> {
    let misreads_heap = |given: &[GivenRegion<R>], region: &R, heap: ViewHeap| {
        let mut at = heap.start;
        let end = at.saturating_add(heap.bytes);
        while at < end {
            let mut spans = given.iter().map(|g| span(&g.region));
            if let Some((base, len)) = spans.find(|&held| region_holds(held, at, 1)) {
                at = base + len;
                continue;
            }
            let bases = given.iter().map(|g| span(&g.region).0);
            let next = bases.filter(|&base| base > at).fold(end, u64::min);
            let (base, len) = span(region);
            if low_span_misreads(at, next - at, base, len) {
                return true;
            }
            at = next;
        }
        false
    };
    if let Some(heap) = heap {
        let region = heap_region(&given, heap, &mut open, &span)?;
        given.extend(region.map(|region| GivenRegion {
            region,
            opened_for: OpenedFor::ViewHeap,
        }));
    }
    for &table in tables {
        if low_sum_carries(table.address, table.bytes) {
            return Err(RegionsRefusal::TableCarries { table });
        }
        let bytes = table.address..table.address.saturating_add(table.bytes);
        let opened_for = OpenedFor::LaterTable(table.parameter);
        let before = given.len();
        let walked = give_span(&mut given, bytes, true, most, &mut open, &span, opened_for);
        // First, as the heap would be misread however the walk ended.
        if let Some(heap) = heap {
            let serves = |&n: &usize| misreads_heap(&given[..n], &given[n].region, heap);
            if let Some(n) = (before..given.len()).find(serves) {
                let region = given.swap_remove(n).region;
                return Err(RegionsRefusal::Shadowed { heap, region });
            }
        }
        walked.map_err(|refusal| match refusal {
            SpanRefusal::PastMost(regions) => RegionsRefusal::TablePastMost { table, regions },
            SpanRefusal::NotOpened(_, why) => RegionsRefusal::TableNotOpened { table, why },
            SpanRefusal::Shadowed(region) => RegionsRefusal::TableShadowed { table, region },
        })?;
    }
    Ok(given)
}

/// The view heap a dispatch or a draw is given a region for: the `bound`
/// one, when the launch rows `sources` name it (a kind 5 row).
pub fn named_view_heap(sources: &[Source], bound: Option<ViewHeap>) -> Option<ViewHeap> {
    let names = sources.iter().any(|s| s.kind == SourceKind::ViewHeap);
    bound.filter(|_| names)
}

/// Whether a dispatch refused `refusal` by [`table_regions`] or
/// [`dispatch_regions`] given at most `most` regions would be given more
/// by an entry of `widest`: only a table or a buffer past the most
/// ([`RegionsRefusal::TablePastMost`], [`RegionsRefusal::PastMost`]) while
/// `most` is below `widest`. Every other refusal is the same whatever the
/// count. A compute program's entry has three regions until such a
/// dispatch asks for its wide one (docs/shader-draw-form.md §12.4 step 46).
pub fn wants_wider<R, E>(refusal: &RegionsRefusal<R, E>, most: usize, widest: usize) -> bool {
    let past = matches!(
        refusal,
        RegionsRefusal::PastMost { .. } | RegionsRefusal::TablePastMost { .. }
    );
    past && most < widest
}

/// The regions of the entry a dispatch `given` regions runs on: `widest`,
/// the wide entry's, only when it is made (`wide_made`) and the dispatch
/// was given more than `first`, the default entry's, or has a `table` of
/// learned commits, which only the wide one reads; `first` otherwise,
/// so a dispatch that fits in the default entry keeps it once the wide
/// one is made (docs/shader-draw-form.md §12.4 steps 46 and 123).
pub fn entry_regions(
    given: usize,
    table: bool,
    wide_made: bool,
    first: usize,
    widest: usize,
) -> usize {
    if wide_made && (given > first || table) {
        widest
    } else {
        first
    }
}

/// The memory regions a dispatch's waves are given (compute replay plan
/// D), at most `most`: `given`, the regions of the tables the launch names
/// and the view heap's when it has one ([`table_regions`]), then,
/// for each of `buffers` in order, the region `open` gives at each byte
/// of it that no region given so far holds: a real one runs on through
/// adjacent commits, and no region spans two (docs/shader-draw-form.md
/// §12.4 step 127). `span` gives a region's first byte and bytes. Each
/// dword of a buffer is then read and written in the first region that
/// holds it, as the lowering's `mem_place` (anaconda-shader's prelude)
/// finds it. Refused when a region cannot be opened at a byte of it, when
/// one more would be past `most`, or when a buffer based below 4 GiB, read
/// by its low half, would be served bytes at addresses not its own by a
/// region given before the one that holds them.
pub fn dispatch_regions<R: Clone, E>(
    mut given: Vec<GivenRegion<R>>,
    buffers: &[SlotBuffer],
    most: usize,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> Result<Vec<GivenRegion<R>>, RegionsRefusal<R, E>> {
    for &buffer in buffers {
        let start = buffer.view.address;
        let bytes = start..start.saturating_add(buffer.view.bytes());
        // A V# base's high half is the wave's: only one of 0 is widened.
        let low = start >> u32::BITS == 0;
        let opened_for = OpenedFor::Buffer(buffer);
        let walked = give_span(&mut given, bytes, low, most, &mut open, &span, opened_for);
        walked.map_err(|refusal| match refusal {
            SpanRefusal::PastMost(regions) => RegionsRefusal::PastMost { buffer, regions },
            SpanRefusal::NotOpened(at, why) if at == start => RegionsRefusal::Open(why),
            SpanRefusal::NotOpened(at, why) => RegionsRefusal::Straddles { buffer, at, why },
            SpanRefusal::Shadowed(region) => RegionsRefusal::BufferShadowed { buffer, region },
        })?;
    }
    Ok(given)
}

/// Whether the region spanning `(base, len)` holds all `bytes` bytes from
/// `at`.
pub(crate) fn region_holds((base, len): (u64, u64), at: u64, bytes: u64) -> bool {
    at >= base && at.checked_add(bytes).is_some_and(|end| end <= base + len)
}

/// The buffer a view heap record at a root constant's index names, the
/// record read as a host's view record (docs/shader-draw-form.md §12.4
/// step 52).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapBuffer {
    /// The record's index and the constant that gave it.
    pub index: HeapIndex,
    /// The view the record names.
    pub view: BufferView,
}

/// The view heap records a dispatch's root constants may index
/// ([`heap_records`]): only when its launch `map` names the view heap
/// ([`named_view_heap`]), and only the constants its launch rows give the
/// program (the first `count` of each [`SourceKind::Constants`] row's
/// parameter), each below the heap's record count, once each, at most
/// [`super::evidence::HEAP_RECORDS_READ`]; with how many more fit and
/// were not taken. Which constants the program uses as indexes is not
/// known: a wrong guess costs one record read and, when that record is a
/// host's, a region.
pub fn heap_indexes(map: &StageMap, dispatch: &ComputeDispatch<'_>) -> (Vec<HeapIndex>, usize) {
    let Some(heap) = named_view_heap(&map.sources, dispatch.view_heap) else {
        return (Vec::new(), 0);
    };
    let mut given: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for source in &map.sources {
        if let SourceKind::Constants { parameter, count } = source.kind {
            let parameter = u32::from(parameter);
            let values = dispatch
                .constants
                .get(&parameter)
                .map_or(&[][..], |v| &v[..v.len().min(usize::from(count))]);
            let kept = given.entry(parameter).or_default();
            if values.len() > kept.len() {
                *kept = values.to_vec();
            }
        }
    }
    heap_records(&given, heap.bytes / DESCRIPTOR_BYTES as u64)
}

/// Where the walk over one buffer's span ended ([`heap_record_regions`],
/// [`named_buffer_regions`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkEnd {
    /// At the span's end: all of it is given.
    Whole,
    /// Before it began: a base with a high half of 0 that an earlier
    /// region would serve at another address, so no region is given.
    Shadowed,
    /// Before it began: no given region and no held commit holds the
    /// base. A constant that is no index may name such a record, so this
    /// is no hatch there: a wave that loads there stops, counted as any
    /// stop.
    Unheld,
    /// At this byte, in no held commit.
    Gap(u64),
    /// At this byte, whose held commit was not opened or did not hold it.
    NotOpened(u64),
    /// At this byte, in a held commit, with the entry's regions full.
    Full(u64),
}

impl WalkEnd {
    /// Whether a record whose walk ended here was given part of its span,
    /// or none of it though it is a host record over held memory
    /// (`Hatch::HeapRecordPartlyGiven`).
    pub fn partly(self) -> bool {
        !matches!(self, WalkEnd::Whole | WalkEnd::Unheld)
    }
}

impl std::fmt::Display for WalkEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WalkEnd::Whole => write!(f, "given to its end"),
            WalkEnd::Shadowed => write!(f, "none given: an earlier region reads its low-half base"),
            WalkEnd::Unheld => write!(f, "none given: its base is in no held commit"),
            WalkEnd::Gap(at) => write!(f, "walk ended at {at:#x}, in no held commit"),
            WalkEnd::NotOpened(at) => write!(f, "walk ended at {at:#x}, its commit not opened"),
            WalkEnd::Full(at) => write!(f, "walk ended at {at:#x}, the entry's regions full"),
        }
    }
}

/// What [`heap_record_regions`] gave a dispatch for its heap records'
/// buffers, or [`named_buffer_regions`] a wide draw for its slots'.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkedRegions<R> {
    /// Every region given, those before first, in order.
    pub given: Vec<GivenRegion<R>>,
    /// The regions opened by the walks.
    pub regions: usize,
    /// Where each buffer's walk ended, in order.
    pub ends: Vec<WalkEnd>,
    /// Whether a walk ended at `most` regions with a held commit still
    /// wanted: a wider entry would give more.
    pub wants_more: bool,
}

impl<R> WalkedRegions<R> {
    /// The buffers whose walk ended so.
    pub fn ended(&self, end: impl Fn(WalkEnd) -> bool) -> usize {
        self.ends.iter().filter(|&&e| end(e)).count()
    }
}

/// The regions a dispatch is given for the buffers of its heap records
/// `buffers` (docs/shader-draw-form.md §12.4 step 52), after `given`, its
/// tables', view heap's and named buffers' ([`dispatch_regions`]), at
/// most `most` in all. Each buffer's span is walked from its base: a byte
/// a given region holds moves on to that region's end; else, in a held
/// commit (`held`), the region `open` gives there is added, opened for
/// the record. Each walk's end is kept ([`WalkEnd`]): at `most` with a
/// held commit still wanted, `wants_more` is set. A base with a high half
/// of 0 that an earlier region would serve at another address (the wave
/// widens a low half against each region in order) gets no region.
/// Nothing is refused: a byte not given stops the wave that reads it,
/// counted, as before. At most one `held` lookup and one `open` per
/// region given, and one `held` lookup per buffer more.
pub fn heap_record_regions<R: Clone, E>(
    given: Vec<GivenRegion<R>>,
    buffers: &[HeapBuffer],
    most: usize,
    held: impl Fn(u64) -> bool,
    open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> WalkedRegions<R> {
    let buffers = buffers
        .iter()
        .map(|b| (b.view, OpenedFor::HeapRecord(b.index)));
    walked_regions(given, buffers, most, held, open, span)
}

/// The regions a wide draw's entries are given for the buffers its tables'
/// slots name (docs/shader-draw-form.md §12.4 steps 86 and 93), after
/// `given`, its root view's, its tables' and the view heap's
/// ([`table_regions`]), at most
/// `most` in all, the earlier of `buffers` first;
/// and how many of them answer a 32-bit address. First the buffers based
/// below 4 GiB in a held commit, which the waves read by a low half: each
/// whole in the regions, or refused, as a dispatch's ([`dispatch_regions`]).
/// The regions so far are those that answer a 32-bit address. A buffer
/// based below 4 GiB in no held commit, as leftover bytes in a slot may
/// read, is refused only when one of them would answer it with bytes at
/// addresses not its own ([`RegionsRefusal::BufferShadowed`]). Then those of
/// `fetched`, the vertex buffers by slot of a draw that fetches from several
/// (step 141), each whole or refused ([`RegionsRefusal::VertexBuffer`]), as
/// every vertex reads them; one based below 4 GiB after the named ones
/// there. Then the
/// region at `written`, where the buffer the draw stores to starts
/// ([`written_base`]): that one is known to be reached, and the regions may
/// run out, as they may have before it. Then every buffer's span
/// is walked as a heap record's is ([`heap_record_regions`]): real ones
/// run on through adjacent commits. Nothing else is refused: which slots a
/// wave reads through is not known, and a byte not given stops the wave
/// that reads it, counted. The ends are of `buffers`, in order.
pub fn named_buffer_regions<R: Clone, E>(
    given: Vec<GivenRegion<R>>,
    (fetched, written, buffers): (&[(u32, VertexBuffer)], Option<u64>, &[SlotBuffer]),
    most: usize,
    held: impl Fn(u64) -> bool,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> Result<(usize, WalkedRegions<R>), RegionsRefusal<R, E>> {
    let below = |address: u64| address >> u32::BITS == 0;
    let (low, unheld): (Vec<_>, Vec<_>) = buffers
        .iter()
        .filter(|b| below(b.view.address))
        .copied()
        .partition(|b| held(b.view.address));
    let mut given = dispatch_regions(given, &low, most, &mut open, &span)?;
    let mut give_fetched = |given: &mut _, low| {
        let of_half = fetched.iter().filter(|(_, b)| below(b.address) == low);
        of_half.copied().try_for_each(|(slot, buffer)| {
            let bytes = buffer.address..buffer.address.saturating_add(buffer.size.into());
            let opened_for = OpenedFor::VertexBuffer(slot);
            give_span(given, bytes, low, most, &mut open, &span, opened_for)
                .map_err(|why| RegionsRefusal::VertexBuffer { slot, buffer, why })
        })
    };
    give_fetched(&mut given, true)?;
    let answering = given.len();
    for buffer in unheld {
        let misreads = |g: &&GivenRegion<R>| {
            let (base, len) = span(&g.region);
            low_span_misreads(buffer.view.address, buffer.view.bytes(), base, len)
        };
        if let Some(region) = given.iter().find(misreads).map(|g| g.region.clone()) {
            return Err(RegionsRefusal::BufferShadowed { buffer, region });
        }
    }
    give_fetched(&mut given, false)?;
    // One byte, as only its base is known: the commit that holds it.
    // shortcut: a buffer that runs on into the next commit is not written
    // there, and a lane that stores there stops; walk its bytes once a run
    // shows such a stop.
    let written = written.and_then(|at| BufferView::bounded(at, 1));
    let first = written.map(|view| (view, OpenedFor::Written));
    let named = buffers.iter().map(|b| (b.view, OpenedFor::Buffer(*b)));
    let walk = first.into_iter().chain(named);
    let mut walked = walked_regions(given, walk, most, held, open, span);
    walked.ends.drain(..usize::from(first.is_some()));
    // Given whole above, each commit's piece tested apart. The walk tests
    // the whole span against the regions before its first byte's, and a
    // later piece may have been given before those.
    for (end, buffer) in walked.ends.iter_mut().zip(buffers) {
        if low.contains(buffer) {
            *end = WalkEnd::Whole;
        }
    }
    Ok((answering, walked))
}

/// The line on what a description's first made wide draw gave its waves to
/// read ([`named_buffer_regions`], docs/shader-draw-form.md §12.4 steps 86
/// and 93): each region of `walked`, what for, how many of them (`low`)
/// answer a 32-bit address, and each of `buffers` not given to its end, and
/// why.
pub fn regions_line<R>(
    low: usize,
    buffers: &[SlotBuffer],
    walked: &WalkedRegions<R>,
    span: impl Fn(&R) -> (u64, u64),
) -> String {
    let regions: Vec<_> = walked
        .given
        .iter()
        .enumerate()
        .map(|(n, g)| {
            let (base, len) = span(&g.region);
            format!("region {n} {base:#x}+{len:#x} {}", g.opened_for)
        })
        .collect();
    let partly: Vec<_> = buffers
        .iter()
        .zip(&walked.ends)
        .filter(|(_, &end)| end != WalkEnd::Whole)
        .map(|(b, end)| {
            let (at, bytes) = (b.view.address, b.view.bytes());
            format!(
                "table {} slot {} {at:#x}+{bytes:#x}: {end}",
                b.parameter, b.slot
            )
        })
        .collect();
    format!(
        "waves given {}; the first {low} answer a 32-bit address; {} named buffers, not given whole: [{}]",
        regions.join(", "),
        buffers.len(),
        partly.join("; ")
    )
}

/// The walk of [`heap_record_regions`] over the span of each of `buffers`
/// with what its regions are opened for.
fn walked_regions<R: Clone, E>(
    mut given: Vec<GivenRegion<R>>,
    buffers: impl Iterator<Item = (BufferView, OpenedFor)>,
    most: usize,
    held: impl Fn(u64) -> bool,
    mut open: impl FnMut(u64) -> Result<R, E>,
    span: impl Fn(&R) -> (u64, u64),
) -> WalkedRegions<R> {
    use CommitGiven::*;
    let (mut regions, mut wants_more) = (0, false);
    let mut ends = Vec::new();
    for (view, opened_for) in buffers {
        let (at, bytes) = (view.address, view.bytes());
        if at >> u32::BITS == 0 {
            let holder = given
                .iter()
                .position(|g| region_holds(span(&g.region), at, 1));
            let misread = given[..holder.unwrap_or(given.len())].iter().any(|g| {
                let (base, len) = span(&g.region);
                low_span_misreads(at, bytes, base, len)
            });
            if misread {
                ends.push(WalkEnd::Shadowed);
                continue;
            }
        }
        let end = at.saturating_add(bytes);
        let mut cursor = at;
        let ended = loop {
            if cursor >= end {
                break WalkEnd::Whole;
            }
            match give_commit(
                &mut given, cursor, most, &held, &mut open, &span, opened_for,
            ) {
                Held(next) => cursor = next,
                Opened(next) => {
                    regions += 1;
                    cursor = next;
                }
                Unheld if cursor == at => break WalkEnd::Unheld,
                Unheld => break WalkEnd::Gap(cursor),
                Full => {
                    wants_more = true;
                    break WalkEnd::Full(cursor);
                }
                NotOpened => break WalkEnd::NotOpened(cursor),
            }
        };
        ends.push(ended);
    }
    WalkedRegions {
        given,
        regions,
        ends,
        wants_more,
    }
}

/// The line on one heap record's buffer at a program's first dispatch
/// that found one (docs/shader-draw-form.md §12.4 step 52): the record,
/// the span it names, the regions `opened` for it, where its walk
/// `ended`, and how the held commits cover its span ([`covering`]):
/// whether the commits after its base's are large allocations or many
/// small pages.
pub fn heap_record_line(
    buffer: &HeapBuffer,
    opened: &[(u64, u64)],
    ended: WalkEnd,
    covers: Covering,
) -> String {
    let HeapIndex {
        parameter,
        word,
        record,
    } = buffer.index;
    let (at, bytes) = (buffer.view.address, buffer.view.bytes());
    let opened: Vec<_> = opened
        .iter()
        .map(|(base, len)| format!("{base:#x}+{len:#x}"))
        .collect();
    let how = match (covers.gap, covers.capped) {
        (Some(gap), _) => format!("first byte in none at {gap:#x}"),
        (None, true) => "walk capped".to_string(),
        (None, false) => "contiguous to its end".to_string(),
    };
    format!(
        "heap record {record} (root constant {parameter}[{word}]) names {at:#x}+{bytes:#x}: regions opened for it [{}], {ended}; its span runs through {} held commits, shortest {:#x}, longest {:#x}, {how}",
        opened.join(", "),
        covers.commits,
        covers.shortest,
        covers.longest
    )
}

/// `buffers` split, each half in order, into those a dispatch is given
/// regions for and those passed over with none (docs/shader-draw-form.md
/// §12.4 step 48): a buffer whose first byte `held` puts in no held commit
/// and whose base has a high half other than 0. With no region for it, a
/// wave that reads or writes through the slot stops, counted, and the
/// dispatch's writes go stale, as with a `NotBuffer` slot past the first
/// eight (step 41); one that never does gives what the console gives. A
/// base with a high half of 0 is kept, and refused when no region opens at
/// it: the wave widens such an address against each given region and could
/// be served another region's bytes. Nothing is guessed from the
/// descriptor's shape or whether the title can read the bytes.
pub fn without_unheld(
    buffers: Vec<SlotBuffer>,
    held: impl Fn(u64) -> bool,
) -> (Vec<SlotBuffer>, Vec<SlotBuffer>) {
    buffers
        .into_iter()
        .partition(|b| b.view.address >> u32::BITS == 0 || held(b.view.address))
}

/// What a dispatch wants a region of title memory for, in the evidence a
/// dumped program's dispatch logs (docs/shader-draw-form.md §12.4 step
/// 41): a table its launch names, the view heap, or a named slot's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WantedFor {
    /// The table of this root parameter.
    Table(u8),
    /// The bound view heap.
    ViewHeap,
    /// The buffer in this slot of the table of this root parameter.
    Slot(u8, u16),
}

impl std::fmt::Display for WantedFor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WantedFor::Table(parameter) => write!(f, "table {parameter}"),
            WantedFor::ViewHeap => write!(f, "view heap"),
            WantedFor::Slot(parameter, slot) => write!(f, "table {parameter} slot {slot}"),
        }
    }
}

/// The title spans `dispatch` wants regions for, each with what for, its
/// first byte and its bytes, in order: each table `map` names that the
/// dispatch binds, in launch order, as far as `slots` name of it (one
/// descriptor at least); the view heap when `map` names it and one is
/// bound, all its bytes; then the buffer of each of
/// `slots` (root parameter and slot) not in `non_buffer` that a host
/// record or a decode with a bound names. No region is opened for them:
/// evidence for how many a dispatch wants.
pub fn wanted_addresses(
    map: &StageMap,
    slots: &[(u8, u16)],
    non_buffer: &[(u8, u16)],
    dispatch: &ComputeDispatch<'_>,
) -> Vec<(WantedFor, u64, u64)> {
    let tables = named_tables(&map.sources, slots, &dispatch.tables);
    let mut wanted: Vec<_> = tables
        .iter()
        .map(|t| (WantedFor::Table(t.parameter), t.address, t.bytes))
        .collect();
    let heap = named_view_heap(&map.sources, dispatch.view_heap);
    wanted.extend(heap.map(|heap| (WantedFor::ViewHeap, heap.start, heap.bytes)));
    let buffers = slots
        .iter()
        .filter(|named| !non_buffer.contains(named))
        .filter_map(|&(parameter, slot)| {
            let descriptor = read_slot(table_read(dispatch, parameter), slot)?;
            let (view, _) = slot_view(descriptor, false)?;
            Some((WantedFor::Slot(parameter, slot), view.address, view.bytes()))
        });
    wanted.extend(buffers);
    wanted
}

/// One held commit (base and bytes) that spans a dispatch wants start in,
/// with each of their first bytes and what for; `commit` is `None` for
/// those no held commit holds ([`regions_wanted`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionWanted {
    /// The commit, `None` for spans starting in none.
    pub commit: Option<(u64, u64)>,
    /// What starts in it, in the order wanted.
    pub wanted: Vec<(WantedFor, u64)>,
    /// What among `wanted` ends in another commit, or in none: one region
    /// does not hold it.
    pub straddling: Vec<WantedFor>,
}

/// The distinct commits the spans of `wanted` start in, each once, by
/// `region_of` (a held-commit lookup that opens nothing), in the order
/// first wanted; the spans in none last, together. A span whose last
/// byte `region_of` puts elsewhere is straddling. Folded with no cap,
/// where [`dispatch_regions`] stops at the first buffer past its most:
/// how many regions a dispatch wants (docs/shader-draw-form.md §12.4
/// step 41).
pub fn regions_wanted(
    wanted: &[(WantedFor, u64, u64)],
    region_of: impl Fn(u64) -> Option<(u64, u64)>,
) -> Vec<RegionWanted> {
    let mut regions: Vec<RegionWanted> = Vec::new();
    for &(what, at, bytes) in wanted {
        let commit = region_of(at);
        let last = at.saturating_add(bytes.max(1) - 1);
        let straddles = region_of(last) != commit;
        let region = match regions.iter_mut().position(|r| r.commit == commit) {
            Some(n) => &mut regions[n],
            None => {
                regions.push(RegionWanted {
                    commit,
                    wanted: Vec::new(),
                    straddling: Vec::new(),
                });
                regions.last_mut().expect("just pushed")
            }
        };
        region.wanted.push((what, at));
        if straddles {
            region.straddling.push(what);
        }
    }
    // The spans in no held commit go last.
    regions.sort_by_key(|r| r.commit.is_none());
    regions
}

/// The line on `regions` ([`regions_wanted`]): how many commits, each with
/// what starts in it, a straddling one marked, then what starts in none.
pub fn regions_wanted_line(regions: &[RegionWanted]) -> String {
    let said = |region: &RegionWanted| {
        let each: Vec<_> = region
            .wanted
            .iter()
            .map(|(what, at)| {
                let straddles = if region.straddling.contains(what) {
                    " straddles"
                } else {
                    ""
                };
                format!("{what} at {at:#x}{straddles}")
            })
            .collect();
        each.join(", ")
    };
    let held: Vec<_> = regions
        .iter()
        .filter_map(|r| {
            let (base, len) = r.commit?;
            Some(format!("{base:#x}+{len:#x} [{}]", said(r)))
        })
        .collect();
    let mut line = format!("regions wanted {}: {}", held.len(), held.join("; "));
    if let Some(none) = regions.iter().find(|r| r.commit.is_none()) {
        line.push_str(&format!("; in no held commit [{}]", said(none)));
    }
    line
}

/// The most held commits [`covering`] walks through for one span.
pub const COVERING_COMMITS_MOST: usize = 1024;

/// How the held commits cover a span a dispatch wants, from its first
/// byte on ([`covering`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Covering {
    /// The held commits walked through, each starting where the one
    /// before ends.
    pub commits: usize,
    /// The bytes of the shortest of them.
    pub shortest: u64,
    /// The bytes of the longest of them.
    pub longest: u64,
    /// The first byte of the span in no held commit, if the walk reached
    /// one.
    pub gap: Option<u64>,
    /// Whether the walk stopped at [`COVERING_COMMITS_MOST`] before the
    /// span's end or a gap.
    pub capped: bool,
}

/// The held commits the `bytes` bytes at `at` run through, by `region_of`
/// (a held-commit lookup that opens nothing, giving a commit's base and
/// bytes), walked from each commit's end to the next, at most
/// [`COVERING_COMMITS_MOST`]. Commits do not overlap, so each one walked
/// starts where the one before ends: the walk is contiguous until a gap.
/// Evidence of whether a span past its first commit could be one region
/// (docs/shader-draw-form.md §12.4 step 48).
pub fn covering(at: u64, bytes: u64, region_of: impl Fn(u64) -> Option<(u64, u64)>) -> Covering {
    let end = at.saturating_add(bytes);
    let mut said = Covering {
        commits: 0,
        shortest: u64::MAX,
        longest: 0,
        gap: None,
        capped: false,
    };
    let mut cursor = at;
    while cursor < end {
        if said.commits == COVERING_COMMITS_MOST {
            said.capped = true;
            break;
        }
        let Some((base, len)) = region_of(cursor) else {
            said.gap = Some(cursor);
            break;
        };
        said.commits += 1;
        said.shortest = said.shortest.min(len);
        said.longest = said.longest.max(len);
        cursor = base.saturating_add(len);
    }
    said.shortest = said.shortest.min(said.longest);
    said
}

/// The line on each span of `wanted` that starts in a held commit and
/// runs past it ([`covering`]): how many commits it runs through, their
/// shortest and longest, and whether they are contiguous to its end or
/// where the first gap is; `None` when no span straddles. Spans starting
/// in no held commit are not walked: [`regions_wanted_line`] names them.
pub fn straddling_line(
    wanted: &[(WantedFor, u64, u64)],
    region_of: impl Fn(u64) -> Option<(u64, u64)>,
) -> Option<String> {
    let said: Vec<_> = wanted
        .iter()
        .filter(|&&(_, at, bytes)| {
            let first = region_of(at);
            first.is_some() && region_of(at.saturating_add(bytes.max(1) - 1)) != first
        })
        .map(|&(what, at, bytes)| {
            let c = covering(at, bytes, &region_of);
            let how = match (c.gap, c.capped) {
                (Some(gap), _) => format!("none at {gap:#x}"),
                (None, true) => "walk stopped there".to_string(),
                (None, false) => "contiguous".to_string(),
            };
            format!(
                "{what} {at:#x}+{bytes:#x}: commits {} of {:#x} to {:#x} bytes, {how}",
                c.commits, c.shortest, c.longest
            )
        })
        .collect();
    (!said.is_empty()).then(|| format!("straddling spans [{}]", said.join("; ")))
}

/// The line on each of `slots` (root parameter and slot) not in
/// `non_buffer` that `dispatch`'s tables hold: its decode and raw dwords
/// as read at the execute, and the held commit `region_of` finds its
/// buffer in, or why there is none: the first line of a dumped program's
/// evidence (docs/shader-draw-form.md §12.4 step 41).
pub fn named_slots_line(
    slots: &[(u8, u16)],
    non_buffer: &[(u8, u16)],
    dispatch: &ComputeDispatch<'_>,
    region_of: impl Fn(u64) -> Option<(u64, u64)>,
) -> String {
    let said: Vec<_> = slots
        .iter()
        .filter(|named| !non_buffer.contains(named))
        .map(|&(parameter, slot)| {
            let head = format!("table {parameter} slot {slot}");
            let Some(descriptor) = read_slot(table_read(dispatch, parameter), slot) else {
                return format!("{head} not read");
            };
            let commit = match descriptor.decoded {
                TableDescriptor::Buffer { base, bytes, .. } if bytes != 0 => region_of(base)
                    .map_or("in no held commit".to_string(), |(at, len)| {
                        format!("in commit {at:#x}+{len:#x}")
                    }),
                _ => "no bytes".to_string(),
            };
            format!("{head} {descriptor} {commit}")
        })
        .collect();
    format!("named slots [{}]", said.join("; "))
}

/// Whether a wave reading the table at `handle` by its low half, which is
/// all its SGPR holds ([`launch_sgprs`]), is served a dword of the first
/// region, `len` bytes from `base`, other than the table's: the low half
/// widened against `base` (`anaconda_wave::memory::widened`) lies in the
/// region and the handle does not. A wave is given the first region
/// before the second, so such a read would take the wrong dword silently.
// shortcut: only the handle's own address is checked, not the table's
// later descriptors; check the table's whole span when its size is known.
pub fn table_shadowed(handle: u64, base: u64, len: u64) -> bool {
    let inside = handle.wrapping_sub(base) < len;
    !inside && low_span_lands(handle, 1, base, len)
}

/// The bytes one 32-bit low half spans: 4 GiB.
const LOW_HALF_SPAN: u64 = 1 << u32::BITS;

/// Whether the wave's 64-bit sum of the low half of `at` and an offset
/// into its `bytes` bytes carries into a high half that is not theirs.
/// Below 4 GiB the carried sum is the true address.
fn low_sum_carries(at: u64, bytes: u64) -> bool {
    at >> u32::BITS != 0 && u64::from(at as u32) + bytes > LOW_HALF_SPAN
}

/// Whether any of `bytes` bytes from `at`, taken by the low half of each
/// address and widened against the region of `len` bytes at `base`
/// (`anaconda_wave::memory::widened`), lands in that region. Exact when
/// both lengths are at most 4 GiB; either one over 4 GiB lands, and a
/// region of no bytes, which a wide draw with no root view may have first,
/// takes none.
fn low_span_lands(at: u64, bytes: u64, base: u64, len: u64) -> bool {
    let offset = u64::from((at as u32).wrapping_sub(base as u32));
    bytes != 0 && len != 0 && (offset < len || offset + bytes > LOW_HALF_SPAN)
}

/// Whether any of `bytes` bytes from `at`, taken by its low half and
/// widened against the region of `len` bytes at `base`, lands in that
/// region at an address other than its own. A low half widens to the
/// region's `base + offset`, where `offset` is the low halves' difference
/// mod 4 GiB, so the addresses it lands on are those of the region moved
/// by a whole number of 4 GiB; moved by none they are the byte's own.
fn low_span_misreads(at: u64, bytes: u64, base: u64, len: u64) -> bool {
    if bytes == 0 || len == 0 {
        return false;
    }
    let span = i128::from(LOW_HALF_SPAN);
    let (start, end) = (i128::from(at), i128::from(at) + i128::from(bytes));
    let (base, len) = (i128::from(base), i128::from(len));
    // Each copy of the region a whole number of 4 GiB away that could meet
    // the bytes: from the one ending past `start` to the one starting
    // before `end`.
    let first = (start - base - len).div_euclid(span);
    let last = (end - base).div_euclid(span);
    (first..=last).any(|copy| {
        let from = base + copy * span;
        copy != 0 && from < end && from + len > start
    })
}

/// [`Unresolved::FetchRegion`] when a root view at `view` chose the
/// draw's first memory region, opened as `len` bytes from `base`, and the
/// bytes of `buffer`, `[address, address + size)`, are not all inside it
/// (design vertex-fetch.md F7). With no root view the region was opened
/// at the buffer itself, so nothing is refused here; a read past that
/// region stops its lane.
// shortcut: the buffer must lie in the first region, though a draw now has
// two (the second a table's, [`table_address`]); the shader resources
// plan's region slots (its PR 9) remove this refusal.
pub fn region_refusal(
    view: Option<u64>,
    buffer: &VertexBuffer,
    base: u64,
    len: u64,
) -> Option<Unresolved> {
    view?;
    let end = buffer.address.checked_add(u64::from(buffer.size));
    let region_end = base.checked_add(len);
    let inside = buffer.address >= base
        && matches!((end, region_end), (Some(end), Some(region_end)) if end <= region_end);
    (!inside).then_some(Unresolved::FetchRegion)
}

/// The line logged once per description at its first made draw whose
/// vertex entry fetches (design vertex-fetch.md F8,
/// `Hatch::VertexFetchAssumed`): the plan `fetch` reads of each vertex,
/// the `buffer` it reads, and that the fetch is the host's, assumed.
pub fn fetch_assumed_line(description: usize, fetch: &FetchFacts, buffer: &VertexBuffer) -> String {
    let inputs: Vec<String> = fetch
        .inputs
        .iter()
        .map(|input| {
            format!(
                "{} at {} ({} x {} bytes)",
                input.semantic.escape_debug(),
                input.offset,
                input.components,
                input.component_bytes
            )
        })
        .collect();
    format!(
        "description {description}: fetch [{}] from slot {} at {:#x} size {} stride {} drawn assumed: host-written fetch",
        inputs.join("; "),
        fetch.slot,
        buffer.address,
        buffer.size,
        buffer.stride
    )
}

/// The log line of description `description`'s vertex 0 in `buffer`,
/// decoded by the inputs of `fetch` from its first `fetch.reads` bytes,
/// `vertex`, or saying they were not read (design vertex-fetch.md F4):
/// not in the view when the view is smaller than those bytes, whatever
/// `vertex` holds. Evidence for the join and the formats, never proof.
pub fn vertex_line(
    description: usize,
    fetch: &FetchFacts,
    buffer: &VertexBuffer,
    vertex: Option<&[u8]>,
) -> String {
    let decoded = match vertex {
        _ if fetch.reads > buffer.size => "not in the view".to_string(),
        None => "not in a committed region".to_string(),
        Some(vertex) => {
            let inputs: Vec<String> = fetch
                .inputs
                .iter()
                .map(|input| input_said(input, vertex))
                .collect();
            inputs.join("; ")
        }
    };
    format!(
        "description {description}: vertex 0: {decoded}; slot {} at {:#x} size {} stride {} reads {}",
        fetch.slot, buffer.address, buffer.size, buffer.stride, fetch.reads
    )
}

/// `input` as the vertex-0 line says it, from `vertex`: its float
/// components, or its bytes; the semantic escaped, as it is title bytes.
fn input_said(input: &FetchInput, vertex: &[u8]) -> String {
    let at = input.offset as usize;
    let width = input.component_bytes as usize;
    let len = input.components as usize * width;
    let Some(bytes) = vertex.get(at..at + len) else {
        return format!("{} not in the bytes read", input.semantic.escape_debug());
    };
    let float = |c: &[u8]| match *c {
        [a, b] => f32::from_bits(half_to_single(u16::from_le_bytes([a, b]))),
        _ => f32::from_le_bytes(c.try_into().expect("a float's bytes")),
    };
    let (kind, values): (&str, Vec<String>) = match input.component_bytes {
        FLOAT_BYTES | HALF_BYTES => {
            let floats = bytes.chunks_exact(width);
            ("", floats.map(|c| format!("{:?}", float(c))).collect())
        }
        _ => (" bytes", bytes.iter().map(u8::to_string).collect()),
    };
    format!(
        "{}{kind} ({})",
        input.semantic.escape_debug(),
        values.join(", ")
    )
}

/// A launch fill: each `(sgpr, value)` and the first root view's address.
pub type Filled = (Vec<(u8, u32)>, Option<u64>);

/// The values `draw`'s launch SGPRs take by `launch`, as `(sgpr, value)`,
/// and the address of its first root view, whose title region the draw
/// reads as memory, or `None` when it names no root view. Refused as [`Unresolved::RootConstants`] when the
/// map names root constants the draw has none of, or fewer than it
/// names, at that parameter; as [`Unresolved::RootTable`] when it names a
/// descriptor table the draw has none bound at; as
/// [`Unresolved::LaunchSgprs`] when a root view it names is not bound; as
/// [`Unresolved::ViewHeapUnbound`] when it names the view heap's base (a
/// kind 5 row) and the list bound no view heap. The row kind not known (6)
/// leaves its SGPR 0, assumed: it is most likely the sampler heap's base
/// (docs/shader-draw-form.md §12.4 step 104), and no sampler the title
/// makes is written to that heap here; refusing it would refuse most
/// shaders (static 104). A table's SGPR
/// holds the low half of its handle: shaders read it as the low half of a
/// 64-bit base whose high half is 0 (run 108), which a wave reads in its
/// memory's 4 GiB window (`anaconda_wave::memory::Memory::dword`). The view
/// heap's holds the low half of its start alike.
// shortcut: kind 6 is 0 until the title's samplers are written to the
// sampler heap and its start is recorded (§12.4 step 104).
pub fn launch_sgprs(launch: &Launch, draw: &Bindings) -> Result<Filled, Unresolved> {
    let arguments = RootArguments {
        views: &draw.views,
        constants: &draw.constants,
        tables: &draw.tables,
        view_heap: draw.view_heap.map(|heap| heap.start),
    };
    filled(&launch.sources, arguments)
}

/// The values a compute `dispatch`'s launch SGPRs take by its program's
/// `map`, as [`launch_sgprs`] fills a draw's (compute replay plan C3),
/// refused for the same reasons. A dispatch binds no root view (the
/// compute root view setters are not served), so a map that names one is
/// refused as [`Unresolved::LaunchSgprs`].
///
/// The map is read from s4 (`anaconda_pipeline::launch::compute_stage`):
/// the title's compute programs' code reads its rows from s4, the group's
/// number from the SGPR after the user SGPRs and the thread's in its group
/// from v0. A kind 5 row takes the low half of the bound view heap's start
/// (docs/shader-draw-form.md §12.4 step 21), as a table's SGPR takes its
/// handle's.
pub fn dispatch_sgprs(
    map: &StageMap,
    dispatch: &ComputeDispatch<'_>,
) -> Result<Filled, Unresolved> {
    let arguments = RootArguments {
        views: &BTreeMap::new(),
        constants: &dispatch.constants,
        tables: &dispatch.tables,
        view_heap: dispatch.view_heap.map(|heap| heap.start),
    };
    filled(&map.sources, arguments)
}

/// The root arguments a draw or dispatch binds, by root parameter index.
#[derive(Clone, Copy)]
struct RootArguments<'a> {
    views: &'a BTreeMap<u32, RootView>,
    constants: &'a BTreeMap<u32, Vec<u32>>,
    tables: &'a BTreeMap<u32, u64>,
    /// The bound view heap's start.
    view_heap: Option<u64>,
}

/// The values the launch SGPR runs `sources` take from `arguments`, as
/// [`launch_sgprs`] says.
fn filled(sources: &[Source], arguments: RootArguments<'_>) -> Result<Filled, Unresolved> {
    let mut sgprs = Vec::new();
    let mut memory = None;
    for source in sources {
        match source.kind {
            SourceKind::View { parameter } => {
                let view = arguments
                    .views
                    .get(&u32::from(parameter))
                    .ok_or(Unresolved::LaunchSgprs)?;
                sgprs.push((source.first, view.address as u32));
                sgprs.push((source.first + 1, (view.address >> u32::BITS) as u32));
                memory.get_or_insert(view.address);
            }
            SourceKind::Constants { parameter, count } => {
                let values = arguments
                    .constants
                    .get(&u32::from(parameter))
                    .and_then(|values| values.get(..usize::from(count)))
                    .ok_or(Unresolved::RootConstants)?;
                sgprs.extend((source.first..).zip(values.iter().copied()));
            }
            SourceKind::Table { parameter } => {
                let handle = arguments
                    .tables
                    .get(&u32::from(parameter))
                    .ok_or(Unresolved::RootTable)?;
                // The low half only: shaders pair it with a high half of 0.
                sgprs.push((source.first, *handle as u32));
            }
            SourceKind::ViewHeap => {
                let start = arguments.view_heap.ok_or(Unresolved::ViewHeapUnbound)?;
                // The low half only, as a table's. Both are checked for
                // aliasing into a region given before their own
                // ([`heap_region`], [`table_regions`]).
                sgprs.push((source.first, start as u32));
            }
            SourceKind::Unknown { .. } => {}
        }
    }
    Ok((sgprs, memory))
}

/// The title address of the T# a program loads at `site`, or why there is
/// none: the address is worked out as the wave works it out, by the
/// interpreter's own functions, from the launch SGPRs `sgprs` (the last value
/// of an SGPR wins, as the launch block takes them) and the title's memory,
/// whose dwords `read` gives: so many, at an address. Each of the site's
/// steps runs once, in order, so each scalar load among them is one read.
///
/// An SGPR not in `sgprs` is refused and not read as the 0 the launch block
/// holds for it: the console's launch gives it something, and so may the
/// host's further on, as it does a dispatch's group number. So is a load the
/// wave would stop at, or whose dwords are not together in title memory.
///
/// Memory is as the wave has it ([`given_at`]): `regions`, base and bytes,
/// in the order the wave reads them, of which only the first `low` answer a
/// 32-bit address, all of them but for a wide draw ([`named_buffer_regions`]).
pub fn image_address(
    sgprs: &[(u8, u32)],
    site: &ImageSite,
    regions: impl Iterator<Item = (u64, u64)> + Clone,
    low: usize,
    read: impl Fn(u64, usize) -> Result<Vec<u32>, String>,
) -> Result<u64, String> {
    let steps = Steps::run(sgprs, &site.steps, regions.clone(), low, read)?;
    match steps.placed(&site.load, regions, low)? {
        (at, given) if given == usize::from(site.load.count) => Ok(at),
        _ => Err("its load runs past its buffer's bound".to_string()),
    }
}

/// The title address of the buffer a draw stores to, whose V# has
/// its base from `site` (docs/shader-draw-form.md §12.4 step 130), and where
/// every loaded dword lies that its low half rests on: among them each
/// descriptor it may come from, both of a select's, and each of a buffer one
/// was read through. Or why there is none: worked out as [`image_address`]
/// does, or it may come from a descriptor the host made read only, through
/// which a dispatch's stores are refused too
/// ([`Unresolved::ComputeStoreReadOnly`]).
pub fn written_base(
    sgprs: &[(u8, u32)],
    site: &BufferSite,
    regions: impl Iterator<Item = (u64, u64)> + Clone,
    low: usize,
    read: impl Fn(u64, usize) -> Result<Vec<u32>, String>,
) -> Result<(u64, Vec<u64>), String> {
    let steps = Steps::run(sgprs, &site.steps, regions.clone(), low, &read)?;
    let [first, high] = site.base;
    let base =
        u64::from(steps.held(first)?) | u64::from(steps.held(high)? & BASE_HIGH) << u32::BITS;
    // Each word it rests on, and whether as a part of it or only of the
    // address one was loaded from, whose buffer is rightly read only.
    let mut words = vec![(first, true)];
    let mut from = Vec::new();
    let mut n = 0;
    while let Some(&(word, part)) = words.get(n) {
        n += 1;
        let Word::Of(step, dword) = word else {
            continue;
        };
        let (more, part) = match &site.steps[usize::from(step)] {
            Step::Operation { sources, .. } => (sources.concat(), part),
            Step::Load(load) => {
                let (at, given) = steps.placed(load, regions.clone(), low)?;
                if usize::from(dword) < given {
                    let at = at + u64::from(dword) * DWORD_BYTES;
                    // Fewer dwords than a descriptor's hold no view the host
                    // made.
                    let held = read(at, DESCRIPTOR_DWORDS).ok();
                    let held = held.and_then(|dwords| dwords.try_into().ok());
                    let view =
                        held.and_then(|held| BufferView::from_descriptor(&descriptor_bytes(held)));
                    if part && view.is_some_and(|view| !view.writable) {
                        return Err(format!("the view at {at:#x} is read only"));
                    }
                    from.push(at);
                }
                let address = match load.base {
                    LoadBase::Pointer(words) => words.to_vec(),
                    LoadBase::Descriptor(words) => words.to_vec(),
                };
                (address, false)
            }
        };
        for word in more {
            if !words.contains(&(word, part)) {
                words.push((word, part));
            }
        }
    }
    Ok((base, from))
}

/// What the steps of a T#'s address are worked out from ([`image_address`]),
/// or a V#'s base ([`written_base`]).
struct Steps<'a> {
    /// The launch SGPRs.
    sgprs: &'a [(u8, u32)],
    /// What each step so far gave: its dwords, and the SCC it left.
    made: Vec<(Vec<u32>, bool)>,
}

impl<'a> Steps<'a> {
    /// What each of `steps` gives, run in order, as [`image_address`] says.
    fn run(
        sgprs: &'a [(u8, u32)],
        steps: &[Step],
        regions: impl Iterator<Item = (u64, u64)> + Clone,
        low: usize,
        read: impl Fn(u64, usize) -> Result<Vec<u32>, String>,
    ) -> Result<Self, String> {
        let mut ran = Steps {
            sgprs,
            made: Vec::with_capacity(steps.len()),
        };
        for (n, step) in steps.iter().enumerate() {
            let gives = match step {
                Step::Load(load) => {
                    let placed = ran.placed(load, regions.clone(), low);
                    placed.and_then(|(at, given)| {
                        let mut dwords = match given {
                            0 => Vec::new(),
                            given => read(at, given).map_err(|why| format!("{at:#x}: {why}"))?,
                        };
                        dwords.resize(load.count.into(), 0);
                        Ok((dwords, false))
                    })
                }
                Step::Operation { name, sources, scc } => ran.operated(name, sources, *scc),
            };
            let gives = gives.map_err(|why| format!("step {n} of its address: {why}"))?;
            ran.made.push(gives);
        }
        Ok(ran)
    }

    /// What `word` holds.
    fn held(&self, word: Word) -> Result<u32, String> {
        Ok(match word {
            Word::Launch(n) => {
                let mut last = self.sgprs.iter().rev();
                let (_, value) = last
                    .find(|(sgpr, _)| *sgpr == n)
                    .ok_or_else(|| format!("the launch gives no s{n}"))?;
                *value
            }
            Word::Constant(value) => value,
            Word::Of(step, dword) => self.made[usize::from(step)].0[usize::from(dword)],
            Word::Scc(step) => self.made[usize::from(step)].1.into(),
        })
    }

    /// The source `low` and `high` are, as two dwords.
    fn wide(&self, [low, high]: [Word; 2]) -> Result<u64, String> {
        Ok(u64::from(self.held(low)?) | u64::from(self.held(high)?) << u32::BITS)
    }

    /// Where `load` reads its dwords in title memory, and how many of them:
    /// the others lie past its buffer's bound and read 0
    /// (`Wave64::scalar_memory`). Else why the wave stops there, or that they
    /// are not one run.
    fn placed(
        &self,
        load: &Load,
        regions: impl Iterator<Item = (u64, u64)> + Clone,
        low: usize,
    ) -> Result<(u64, usize), String> {
        let named = |why: Refusal| why.to_string();
        let buffer = match load.base {
            LoadBase::Pointer([low, high]) => {
                let (low, high) = (self.held(low)?, self.held(high)?);
                let base = pointer_base(low, high);
                let base = base.map_err(|_| format!("{high:#x}:{low:#x} is no load's address"))?;
                ScalarBuffer { base, bound: None }
            }
            LoadBase::Descriptor(words) => {
                let [low, high, records, format] = words.map(|word| self.held(word));
                let words = [low?, high?, records?, format?];
                scalar_descriptor(words).map_err(|why| format!("{words:x?}: {why}"))?
            }
        };
        let offset = scalar_offset(load.offset, self.held(load.register)?);
        let mut first = 0;
        for n in 0..u64::from(load.count) {
            let past = n * DWORD_BYTES;
            let Some(address) = buffer.scalar_dword_at(offset + past).map_err(named)? else {
                return Ok((first, n as usize));
            };
            let at = given_at(address, regions.clone(), low)
                .ok_or_else(|| format!("{address:#x} is in no memory region it has"))?;
            if n == 0 {
                first = at;
            } else if at != first + past {
                return Err(format!("{at:#x} is not {past:#x} bytes past {first:#x}"));
            }
        }
        Ok((first, load.count.into()))
    }

    /// The dwords and the SCC the scalar operation `name` gives from `sources`
    /// and `scc`, by the interpreter's own table, or why it gives none.
    fn operated(
        &self,
        name: &str,
        sources: &[[Word; 2]; 2],
        scc: Word,
    ) -> Result<(Vec<u32>, bool), String> {
        let (a, b) = (self.wide(sources[0])?, self.wide(sources[1])?);
        let (result, scc) = if name == EXTRACT_FIELD {
            let field = extracted(a as u32, b as u32).ok_or_else(|| FIELD_WIDTH.to_string())?;
            (field.into(), Some(field != 0))
        } else {
            let (_, run) = PURE.iter().find(|(pure, _)| *pure == name).ok_or(name)?;
            run(a, b, self.held(scc)? != 0)
        };
        let dwords = vec![result as u32, (result >> u32::BITS) as u32];
        Ok((dwords, scc == Some(true)))
    }
}

/// The title address at which a wave given `regions` finds the dword it
/// reads at `address`: in the first that holds it, as
/// `anaconda_wave::memory::Memory::dword` finds it in one, an address whose
/// high half is 0 lying in the 4 GiB window of a region and answered by the
/// first `low` of them alone. `None` when none does or it is off a dword.
fn given_at(address: u64, regions: impl Iterator<Item = (u64, u64)>, low: usize) -> Option<u64> {
    let answering = match address >> u32::BITS {
        0 => low,
        _ => usize::MAX,
    };
    regions.take(answering).find_map(|(base, len)| {
        let at = widened(address, base);
        let inside = at % DWORD_BYTES == 0
            && at >= base
            && at.checked_add(DWORD_BYTES)? <= base.checked_add(len)?;
        inside.then_some(at)
    })
}

/// One line that says what a draw binding `draw` is drawn on and over,
/// for the log of a description's first made draw (design
/// pixel-inputs-and-calls.md, PR A): each target's resource, format and
/// size, the depth target, what is drawn (`work`: [`draw_work`] or
/// [`mesh_work`]), and the first viewport and scissor.
pub fn made_line(draw: &Bindings, work: &str) -> String {
    let targets: Vec<String> = draw.targets.iter().map(target_said).collect();
    format!(
        "description {}: first made draw: targets [{}], depth {}, {work}, viewport {:?}, scissor {:?}",
        draw.description,
        targets.join(", "),
        draw.depth.as_ref().map_or("none".to_string(), target_said),
        draw.viewports.first(),
        draw.scissors.first(),
    )
}

/// `target` as a draw's lines say it: its resource, format and size, and the
/// mip and slices its view is of.
pub(super) fn target_said(target: &Target) -> String {
    let (d, view) = (resource_description(&target.resource), &target.view);
    format!(
        "{:#x} format {} {}x{} mip {} slices {}+{}",
        view.resource, view.format, d.width, d.height, view.mip, view.first_slice, view.slices
    )
}

/// What `draw` draws, as [`made_line`] says it: the topology, vertex and
/// instance counts, and whether indexed.
pub fn draw_work(draw: &Draw) -> String {
    format!(
        "{:?}, vertices {}, instances {}, indexed {}",
        draw.topology,
        draw.vertices,
        draw.instances,
        if draw.indexed.is_some() { "yes" } else { "no" },
    )
}

/// What `mesh` draws, as [`made_line`] says it: its groups and the passes
/// the host runs them in ([`mesh_passes`]).
pub fn mesh_work(mesh: &MeshDraw) -> String {
    format!(
        "mesh groups {} in {} passes",
        mesh.groups,
        mesh_passes(mesh.groups).count()
    )
}

/// The most groups of a mesh draw one host pass runs
/// (docs/shader-draw-form.md §12.4 step 4): its compute entry's waves
/// and its draw's instances. The `waves` buffer holds one pass's waves.
// Proposed, not measured: the largest logged mesh shader's wave state is
// about 50 KB, so a pass's waves take up to about 6.4 MB of VRAM, and the
// logged dispatches of 40, 92 and 130 groups run in one to three passes.
// Measure in the first run that makes mesh draws (rule 19).
pub const MESH_GROUPS_PER_PASS: u32 = 64;

/// The host passes of a mesh draw of `groups` groups, in order: each its
/// first group and how many groups it runs, at most
/// [`MESH_GROUPS_PER_PASS`]; none for 0 groups.
pub fn mesh_passes(groups: u32) -> impl Iterator<Item = (u32, u32)> {
    passes(groups, MESH_GROUPS_PER_PASS)
}

/// The most groups of a compute dispatch one host pass runs (compute
/// replay plan C4): as many as a mesh pass has waves. A group has one to
/// 32 waves (docs/shader-draw-form.md §12.4 steps 35, 88 and 133), so the
/// shared `waves` buffer may hold 32 times a mesh pass's.
// Proposed, not measured, as MESH_GROUPS_PER_PASS. Measure in the first run
// that makes dispatches (rule 19).
pub const COMPUTE_GROUPS_PER_PASS: u32 = MESH_GROUPS_PER_PASS * GROUP_WAVES as u32;

/// The most host passes one compute dispatch runs in, and the dispatches
/// and draws of one host list together ([`list_takes_passes`]), a draw
/// counted as [`draw_passes`] says: a list the GPU works on past the
/// driver's time limit can lose the device, and with it every replay after
/// (docs/shader-draw-form.md §12.4 steps 82, 86 and 111). It bounds passes,
/// not waves: a pass of groups of 32 waves has 32 times those of one of
/// groups of one.
// Proposed, not measured: what one execute's launch ring held before step
// 82. The largest dispatch run 334 logged, 320 by 360 groups, takes 900.
// Measure a pass's GPU time in the first run that makes such dispatches
// (rule 19).
pub const COMPUTE_PASSES_MAX: u32 = 1024;
/// The most groups in all of a dispatch that is made.
pub const COMPUTE_GROUPS_MAX: u32 = COMPUTE_PASSES_MAX * COMPUTE_GROUPS_PER_PASS;

/// Whether a host list that holds `held` passes takes a dispatch or draw
/// that counts `more`, or must be submitted before it. An empty one takes
/// any: none counts more than it holds.
pub fn list_takes_passes(held: usize, more: usize) -> bool {
    held + more <= COMPUTE_PASSES_MAX as usize
}

/// The least a draw counts of a host list's [`COMPUTE_PASSES_MAX`]: how many
/// pixels it covers is not known before it runs, so a list holds no more
/// draws than the log names of one that failed ([`HANG_PIECES_LOGGED`],
/// docs/shader-draw-form.md §12.4 step 111).
// Proposed, not measured: no run has timed a whole pixel program over a
// title's target. The first run that draws a scene does (rule 19).
pub const DRAW_PASSES: usize = COMPUTE_PASSES_MAX as usize / HANG_PIECES_LOGGED;

/// What a mesh draw of `passes` compute passes counts of them: at least
/// what a plain draw, which runs none, does.
pub fn draw_passes(passes: usize) -> usize {
    passes.max(DRAW_PASSES)
}

/// The host passes of a compute dispatch of `groups` groups in all, the
/// ones of x, y and z counted x fastest, then y, then z, as
/// [`mesh_passes`] gives a mesh draw's, at most
/// [`COMPUTE_GROUPS_PER_PASS`] each. Groups of one dispatch run in no
/// order on the console, so the passes need nothing between them but the
/// `waves` buffer's reuse.
pub fn compute_passes(groups: u32) -> impl Iterator<Item = (u32, u32)> {
    passes(groups, COMPUTE_GROUPS_PER_PASS)
}

/// `groups` split in order into passes of at most `most` (not 0): each
/// its first group and how many it runs; none for 0 groups.
fn passes(groups: u32, most: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..groups)
        .step_by(most as usize)
        .map(move |first| (first, (groups - first).min(most)))
}

/// The bytes of the `waves` buffer a pass of `groups` mesh groups whose
/// waves hold `wave_dwords` dwords each needs: two waves a group
/// (`anaconda_wave::mesh::GROUP_WAVES`), or `None` past `u64`.
pub fn waves_bytes(groups: u32, wave_dwords: usize) -> Option<u64> {
    let waves = u64::from(groups).checked_mul(GROUP_WAVES as u64)?;
    compute_waves_bytes(waves, wave_dwords)
}

/// The bytes of the `waves` buffer `waves` waves of `wave_dwords` dwords
/// each need, or `None` past `u64`: a compute pass's, one to 32 a group.
pub fn compute_waves_bytes(waves: u64, wave_dwords: usize) -> Option<u64> {
    let dwords = waves.checked_mul(u64::try_from(wave_dwords).ok()?)?;
    dwords.checked_mul(DWORD_BYTES)
}

/// Bytes of a dword.
const DWORD_BYTES: u64 = 4;

/// [`Unresolved::TargetFormat`] when `draw`'s targets are not the ones a
/// pipeline of `facts` draws to: another count, a view format or depth
/// format that differs (a depth target on one side only included), or a
/// target resource of another sample count. D3D12 checks none of this.
pub fn target_refusal(facts: &DrawFacts, draw: &Bindings) -> Option<Unresolved> {
    let formats = draw.targets.iter().map(|t| t.view.format);
    let depth = draw.depth.as_ref().map_or(NO_DEPTH, |t| t.view.format);
    // The host pipeline draws with at least one sample.
    let samples = facts.samples.max(1);
    let bound = draw.targets.iter().chain(&draw.depth);
    let same = formats.eq(facts.targets.iter().copied())
        && depth == facts.depth
        && bound.map(resource_samples).all(|n| n == samples);
    (!same).then_some(Unresolved::TargetFormat)
}

/// `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB`.
const R8G8B8A8_UNORM_SRGB: u32 = 29;
/// `DXGI_FORMAT_R16G16_FLOAT`.
const R16G16_FLOAT: u32 = 34;
/// `DXGI_FORMAT_D32_FLOAT_S8X24_UINT`.
const D32_FLOAT_S8X24_UINT: u32 = 20;

/// The colour target formats, in slot order, of the one target signature
/// every device loss followed (docs/shader-draw-form.md §12.4 step 64).
pub const FAULT_GUARD_TARGETS: [u32; 3] = [R8G8B8A8_UNORM_SRGB, R8G8B8A8_UNORM, R16G16_FLOAT];
/// The depth format of that signature.
pub const FAULT_GUARD_DEPTH: u32 = D32_FLOAT_S8X24_UINT;

/// [`Unresolved::MeshFaultGuard`] when `draw`'s bound targets are exactly
/// [`FAULT_GUARD_TARGETS`] with a depth target of [`FAULT_GUARD_DEPTH`]:
/// every device loss followed the first submission of a mesh pipeline
/// with these targets, and no mesh draw that finished had them
/// (docs/shader-draw-form.md §12.4 step 64). The formats are pipeline
/// state, so every draw of that pipeline carries them; the signature
/// marks the pipeline, not the defect, which is not found yet.
pub fn mesh_fault_guard(draw: &Bindings) -> Option<Unresolved> {
    let formats = draw.targets.iter().map(|t| t.view.format);
    let depth = draw.depth.as_ref().map(|t| t.view.format);
    let signature = formats.eq(FAULT_GUARD_TARGETS) && depth == Some(FAULT_GUARD_DEPTH);
    signature.then_some(Unresolved::MeshFaultGuard)
}

/// The samples of `target`'s resource, as its copied description says.
fn resource_samples(target: &Target) -> u32 {
    resource_description(&target.resource).samples
}

/// The fields of the copied resource description `desc`, its padding left
/// out.
pub fn resource_description(desc: &[u8; RESOURCE_DESC_BYTES]) -> Description {
    let bytes = desc[..DESCRIPTION_BYTES]
        .try_into()
        .expect("a resource description holds a texture description");
    Description::from_bytes(bytes)
}

/// Whether `draw` is shown to cover every pixel of its targets.
pub fn coverage_proven(draw: &Bindings) -> bool {
    let _ = draw;
    // shortcut: coverage is not proven; prove it by running the vertex
    // entry over the root view bytes (first-draw PR K item 5) when a run
    // logs them.
    false
}

/// Whether `draw`, made with a pipeline of `facts`, counts
/// `Hatch::PlaceholderTexture`: its targets' earlier contents count, as
/// it may not overwrite them all, and the host does not carry them.
pub fn placeholder(facts: &DrawFacts, draw: &Bindings) -> bool {
    !(facts.overwrites_all && coverage_proven(draw))
}

/// The stop reasons a draw's `stops` buffers, read back as `counts`,
/// say were reached: one for each slot with lanes counted. The same rule
/// as `anaconda_shader::Lowered::draw_outcome` and `GeometryStop::outcome`,
/// which count one `Hatch::ShaderStopped` for each reason reached.
pub fn stops_reached(counts: &[u32]) -> u64 {
    counts.iter().filter(|&&count| count != 0).count() as u64
}

/// The slot of a vertex, pixel, mesh or compute `stops` buffer that counts
/// lanes stopped at the step limit (`anaconda_shader`'s
/// `draw_stop_names` and `mesh_stop_names` name it first; a test in the
/// api's queue holds the two together).
pub const STEP_LIMIT_SLOT: usize = 0;

/// The `stops` buffers of a piece that run a program, so that their
/// [`STEP_LIMIT_SLOT`] counts the step limit: a draw's vertex (or mesh)
/// and pixel ones, a dispatch's one. The third, a draw's geometry one,
/// counts its own reasons from slot 0 (`anaconda_shader::GeometryStop`).
pub const STEP_LIMITED_STAGES: usize = 2;

/// The stages of a draw or dispatch whose `stops` buffers, read back as
/// `counts` of `stop_slots` dwords each in order, counted lanes at the
/// step limit (`Hatch::GpuStepLimitHit`, docs/shader-draw-form.md §12.4
/// step 61): one for each such stage. A stage with no slots counts none.
pub fn step_limits_hit(counts: &[u32], stop_slots: [usize; 3]) -> u64 {
    let firsts = stop_slots.iter().scan(0, |at, &slots| {
        let first = *at;
        *at += slots;
        Some((first, slots))
    });
    firsts
        .take(STEP_LIMITED_STAGES)
        .filter(|&(first, slots)| {
            slots > STEP_LIMIT_SLOT && counts.get(first + STEP_LIMIT_SLOT).is_some_and(|&c| c != 0)
        })
        .count() as u64
}

/// What the `stops` buffers of the pieces of settled lists say, for the
/// next execute to count: the stop reasons reached (`Hatch::ShaderStopped`),
/// the stages that hit the step limit (`Hatch::GpuStepLimitHit`) and the
/// query results they leave not known (`Hatch::QueryResultUnknown`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StopsRead {
    /// Stop reasons reached, one for each reason of each piece
    /// ([`stops_reached`]).
    pub reached: u64,
    /// Stages that stopped lanes at the step limit ([`step_limits_hit`]).
    pub step_limits_hit: u64,
    /// Results of the title's occlusion queries not known because a draw
    /// that the query counts reached a stop (docs/shader-draw-form.md §12.4
    /// step 136).
    pub query_results: u64,
}

impl StopsRead {
    /// What a piece's `stops` buffers, read back as `counts` of
    /// `stop_slots` dwords each, say.
    pub fn of(counts: &[u32], stop_slots: [usize; 3]) -> StopsRead {
        StopsRead {
            reached: stops_reached(counts),
            step_limits_hit: step_limits_hit(counts, stop_slots),
            query_results: 0,
        }
    }
}

/// What a made piece of a host list runs: what a line naming the pieces of
/// a list that failed says of each (docs/shader-draw-form.md §12.4 step
/// 61).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceWork {
    /// A draw of `vertices` vertices (or indices) and `instances`
    /// instances.
    Draw { vertices: u32, instances: u32 },
    /// A mesh draw of `groups` groups, run in `passes` host passes.
    Mesh { groups: u32, passes: usize },
    /// A compute dispatch of `groups` groups in all, run in `passes` host
    /// passes.
    Dispatch { groups: u32, passes: usize },
}

impl fmt::Display for PieceWork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            PieceWork::Draw {
                vertices,
                instances,
            } => write!(f, "draw of {vertices} vertices, {instances} instances"),
            PieceWork::Mesh { groups, passes } => {
                write!(f, "mesh groups {groups} in {passes} passes")
            }
            PieceWork::Dispatch { groups, passes } => {
                write!(f, "groups {groups} in {passes} passes")
            }
        }
    }
}

/// The pieces of a failed host list named in the log, its last ones: the
/// work most likely in flight when the device was lost; and as many of a
/// list the GPU took long to run. No list holds more draws
/// ([`DRAW_PASSES`]).
pub const HANG_PIECES_LOGGED: usize = 16;

/// One line for each of at most `last` of a list's made `pieces`, in
/// list order, each what it is named by (a description or compute
/// program) and what it runs: "piece K of M, MARK: WHAT: WORK", K counted
/// from 1. The first `ran` pieces were shown to have run (a wait for them
/// returned) and are marked "ran"; the others "not shown to have run".
/// Every piece not shown to have run is named first, as the budget allows
/// from the first of them: the GPU stopped in one of them
/// (docs/shader-draw-form.md §12.4 step 63). Pieces that ran fill the
/// rest of the budget, the last of them.
pub fn last_piece_lines<W: fmt::Display>(
    pieces: &[(W, PieceWork)],
    last: usize,
    ran: usize,
) -> Vec<String> {
    let of = pieces.len();
    let ran = ran.min(of);
    let first = of.saturating_sub(last).min(ran);
    let end = (first + last).min(of);
    (first..end)
        .map(|k| {
            let (what, work) = &pieces[k];
            let mark = if k < ran {
                "ran"
            } else {
                "not shown to have run"
            };
            format!("piece {} of {of}, {mark}: {what}: {work}", k + 1)
        })
        .collect()
}

impl std::ops::AddAssign for StopsRead {
    fn add_assign(&mut self, other: StopsRead) {
        self.reached += other.reached;
        self.step_limits_hit += other.step_limits_hit;
        self.query_results += other.query_results;
    }
}

/// The texels `ANACONDA_DRAW_PROBE` reads of a texture `width` by
/// `height`: its centre, then the four points at a quarter and three
/// quarters of each side, row by row.
pub fn probe_points(width: u64, height: u32) -> [(u32, u32); PROBE_POINTS] {
    // A texture is at most 16384 wide, so a point fits a u32.
    let x = |quarters: u64| (width * quarters / 4) as u32;
    let y = |quarters: u32| (u64::from(height) * u64::from(quarters) / 4) as u32;
    [
        (x(2), y(2)),
        (x(1), y(1)),
        (x(3), y(1)),
        (x(1), y(3)),
        (x(3), y(3)),
    ]
}

/// The points [`probe_points`] gives.
pub const PROBE_POINTS: usize = 5;

/// The sampled image of a probed draw: the base address its T# names,
/// the title resource whose host texture the resolver bound for it (0 for
/// a texture loaded from title memory, §12.4 step 89), the first mip level
/// and array slice its T# names, which are the ones probed, and whether they
/// hold what they do in the title: a made draw had drawn to them, or they
/// were loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbedImage {
    pub base: u64,
    pub resource: u64,
    pub mip: u32,
    pub slice: u32,
    pub written: bool,
}

impl ProbedImage {
    /// The mip level probed, and the slice past an array's first.
    pub fn level(&self) -> String {
        match self.slice {
            0 => format!("mip level {}", self.mip),
            slice => format!("mip level {} of slice {slice}", self.mip),
        }
    }
}

/// The line `ANACONDA_DRAW_PROBE` logs for the `n`th probed draw: `draw`'s
/// targets with format and size, the blend state of each target as the
/// host pipeline sets it (`blend`, from its description's facts), the
/// blend factor the draw sets, and its sampled image, if any.
pub fn probe_line(n: u64, draw: &Bindings, blend: &Blend, image: Option<ProbedImage>) -> String {
    let targets: Vec<String> = draw
        .targets
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let d = resource_description(&t.resource);
            // Without independent blend D3D12 blends every target as the first.
            let b = blend.targets[if blend.independent { i } else { 0 }];
            format!(
                "{:#x} format {} {}x{} blend {} src {} dest {} op {} src_alpha {} dest_alpha {} op_alpha {} write mask {:#x}",
                t.view.resource,
                t.view.format,
                d.width,
                d.height,
                b.blend,
                b.source,
                b.destination,
                b.operation,
                b.source_alpha,
                b.destination_alpha,
                b.operation_alpha,
                b.write_mask
            )
        })
        .collect();
    let image = image.map_or("none".to_string(), |i| {
        let of = match i.resource {
            0 => "loaded from title memory".to_string(),
            resource => format!("host texture of resource {resource:#x}"),
        };
        format!(
            "T# base {:#x}, {of}, {}, written {}",
            i.base,
            i.level(),
            i.written
        )
    });
    format!(
        "description {}: probe {n}: targets [{}], alpha to coverage {}, blend factor {:?}, image {image}",
        draw.description,
        targets.join("; "),
        blend.alpha_to_coverage,
        draw.blend_factor,
    )
}

/// The line `ANACONDA_DRAW_PROBE` logs for one texture of the `n`th
/// probed draw, `what` naming it: each point and its texel's raw bytes.
pub fn texels_line(
    n: u64,
    description: usize,
    what: &str,
    texels: &[((u32, u32), &[u8])],
) -> String {
    let said: Vec<String> = texels
        .iter()
        .map(|((x, y), bytes)| format!("({x}, {y}) {bytes:02x?}"))
        .collect();
    format!(
        "description {description}: probe {n}: {what} after the draw: {}",
        said.join(", ")
    )
}

/// Of a `width` x `height` image whose rows lie `row_pitch` bytes apart,
/// the texels whose `texel_bytes` differ from the first texel's: how many,
/// and the box (left, top, right, bottom, inclusive) holding them. Run 172
/// probed five fixed points of draws that may not cover any of them.
pub fn differing_texels(
    bytes: &[u8],
    width: u32,
    height: u32,
    row_pitch: usize,
    texel_bytes: usize,
) -> (u64, Option<[u32; 4]>) {
    let Some(first) = bytes.get(..texel_bytes) else {
        return (0, None);
    };
    let mut count = 0;
    let mut bounds: Option<[u32; 4]> = None;
    for y in 0..height {
        let row = y as usize * row_pitch;
        let Some(row) = bytes.get(row..row + width as usize * texel_bytes) else {
            break;
        };
        for (x, texel) in (0..width).zip(row.chunks_exact(texel_bytes)) {
            if texel == first {
                continue;
            }
            count += 1;
            bounds = Some(match bounds {
                None => [x, y, x, y],
                Some([l, t, r, b]) => [l.min(x), t.min(y), r.max(x), b.max(y)],
            });
        }
    }
    (count, bounds)
}

#[cfg(test)]
mod tests {
    use super::super::learned::{learned_regions, HeldCommit};
    use super::super::target::fixture::{texture_desc, COLOR_FORMAT, DEPTH_FORMAT};
    use super::super::target::{TargetKind, TargetView, DSV_TEXTURE2D, RTV_TEXTURE2D};
    use super::super::view::in_resource;
    use super::super::Topology;
    use super::super::{PlanChanged, RootView};
    use super::*;
    use crate::ShaderText;
    use anaconda_pipeline::launch::Source;
    use anaconda_pipeline::root_signature::Descriptor;
    use anaconda_pipeline::OPAQUE;
    use anaconda_wave::fetch::UNORM8_BYTES;
    use std::cell::Cell;
    use std::iter;

    /// A target of `kind` and `format` over a resource of `samples`.
    fn target(kind: TargetKind, format: u32, samples: u32) -> Target {
        let dimension = match kind {
            TargetKind::RenderTarget => RTV_TEXTURE2D,
            TargetKind::Depth => DSV_TEXTURE2D,
        };
        let view = TargetView {
            kind,
            resource: 0x5000,
            format,
            dimension,
            mip: 0,
            first_slice: 0,
            slices: 1,
            read_only: 0,
        };
        let mut resource = texture_desc(format, 1, 1);
        let at = in_resource::SAMPLE_COUNT;
        resource[at..at + 4].copy_from_slice(&samples.to_le_bytes());
        Target {
            handle: 0x100,
            view,
            resource: resource.try_into().unwrap(),
            address: 0,
        }
    }

    fn draw(targets: Vec<Target>, depth: Option<Target>) -> Draw {
        Draw {
            bindings: Bindings {
                description: 3,
                root_signature: 1,
                views: Default::default(),
                constants: Default::default(),
                tables: Default::default(),
                viewports: Vec::new(),
                scissors: Vec::new(),
                blend_factor: [0.0; 4],
                stencil_ref: 0,
                depth_bounds: None,
                targets,
                depth,
                view_heap: None,
            },
            plan_changed: None,
            vertex_buffers: Default::default(),
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            topology: Topology::TriangleList,
            indexed: None,
        }
    }

    #[test]
    fn differing_texels_are_counted_with_their_box() {
        // 4x3 texels of 2 bytes, rows 10 bytes apart (2 bytes of padding).
        let mut image = vec![7u8; 30];
        image[8..10].copy_from_slice(&[0, 0]); // padding is not read
        image[10 + 2..10 + 4].copy_from_slice(&[1, 7]); // (1, 1)
        image[20 + 6..20 + 8].copy_from_slice(&[7, 9]); // (3, 2)
        assert_eq!(
            differing_texels(&image, 4, 3, 10, 2),
            (2, Some([1, 1, 3, 2]))
        );
        assert_eq!(differing_texels(&[7; 30], 4, 3, 10, 2), (0, None));
        // A short buffer reads what it holds.
        assert_eq!(
            differing_texels(&image[..20], 4, 3, 10, 2),
            (1, Some([1, 1, 1, 1]))
        );
    }

    #[test]
    fn a_made_draw_is_said_with_its_targets_and_extent() {
        let mut d = draw(
            vec![target(TargetKind::RenderTarget, COLOR_FORMAT, 1)],
            None,
        );
        d.instances = 0;
        d.bindings.viewports.push([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        assert_eq!(
            made_line(&d, &draw_work(&d)),
            format!(
                "description 3: first made draw: targets [0x5000 format {COLOR_FORMAT} 64x64 mip 0 slices 0+1], depth none, TriangleList, vertices 3, instances 0, indexed no, viewport Some([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]), scissor None"
            )
        );
        let mesh = MeshDraw {
            bindings: d.bindings.clone(),
            groups: 130,
        };
        assert_eq!(
            made_line(&mesh, &mesh_work(&mesh)),
            format!(
                "description 3: first made draw: targets [0x5000 format {COLOR_FORMAT} 64x64 mip 0 slices 0+1], depth none, mesh groups 130 in 3 passes, viewport Some([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]), scissor None"
            )
        );
    }

    #[test]
    fn a_mesh_draw_runs_in_passes_of_at_most_the_pass_groups() {
        let passes = |groups| mesh_passes(groups).collect::<Vec<_>>();
        assert_eq!(passes(0), [], "no pass for no group");
        assert_eq!(passes(1), [(0, 1)]);
        assert_eq!(passes(MESH_GROUPS_PER_PASS), [(0, MESH_GROUPS_PER_PASS)]);
        let past = MESH_GROUPS_PER_PASS + 1;
        assert_eq!(passes(past), [(0, MESH_GROUPS_PER_PASS), (past - 1, 1)]);
        // The most a dispatch is recorded with: every group run once.
        let most = super::super::DISPATCH_GROUPS_MAX;
        let all: Vec<_> = mesh_passes(most).collect();
        assert_eq!(all.iter().map(|&(_, n)| n).sum::<u32>(), most);
        assert!(all.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0));
        // Two waves a group, four bytes a dword.
        assert_eq!(waves_bytes(3, 10), Some(3 * 2 * 10 * 4));
        assert_eq!(waves_bytes(u32::MAX, usize::MAX), None);
    }

    #[test]
    fn a_dispatch_runs_in_passes_of_at_most_the_compute_pass_groups() {
        let passes = |groups| compute_passes(groups).collect::<Vec<_>>();
        let most = COMPUTE_GROUPS_PER_PASS;
        assert_eq!(passes(0), [], "no pass for no group");
        assert_eq!(passes(1), [(0, 1)]);
        assert_eq!(passes(most), [(0, most)]);
        assert_eq!(passes(most + 1), [(0, most), (most, 1)]);
        assert_eq!(
            passes(2 * most + 3),
            [(0, most), (most, most), (2 * most, 3)]
        );
        let all: Vec<_> = compute_passes(super::super::DISPATCH_GROUPS_MAX).collect();
        let total = all.iter().map(|&(_, n)| n).sum::<u32>();
        assert_eq!(total, super::super::DISPATCH_GROUPS_MAX);
        assert!(all.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0));
        // As many waves a pass as a mesh pass's: one a group.
        assert_eq!(
            compute_waves_bytes(u64::from(most), 10),
            waves_bytes(MESH_GROUPS_PER_PASS, 10)
        );
        assert_eq!(compute_waves_bytes(3, 10), Some(3 * 10 * 4));
        assert_eq!(compute_waves_bytes(u64::MAX, 2), None);
    }

    #[test]
    fn a_host_list_takes_dispatches_and_mesh_draws_up_to_the_most_passes() {
        let most = COMPUTE_PASSES_MAX as usize;
        assert_eq!(compute_passes(COMPUTE_GROUPS_MAX).count(), most);
        assert!(list_takes_passes(0, most), "the largest dispatch alone");
        let mesh = mesh_passes(super::super::DISPATCH_GROUPS_MAX).count();
        assert!(list_takes_passes(0, mesh), "the largest mesh draw alone");
        assert!(list_takes_passes(most - 450, 450));
        assert!(!list_takes_passes(most - 449, 450));
    }

    #[test]
    fn a_host_list_takes_as_many_draws_as_a_failed_ones_lines_name() {
        let held = (1..HANG_PIECES_LOGGED).fold(0, |held, draws| {
            assert!(list_takes_passes(held, DRAW_PASSES), "{draws} draws");
            held + DRAW_PASSES
        });
        assert!(list_takes_passes(held, DRAW_PASSES), "the last one named");
        assert!(!list_takes_passes(held + DRAW_PASSES, DRAW_PASSES));
    }

    #[test]
    fn a_mesh_draw_counts_its_passes_and_no_less_than_a_plain_draw() {
        assert_eq!(draw_passes(0), DRAW_PASSES, "one of no group");
        assert_eq!(draw_passes(1), DRAW_PASSES);
        assert_eq!(draw_passes(DRAW_PASSES), DRAW_PASSES);
        assert_eq!(draw_passes(DRAW_PASSES + 1), DRAW_PASSES + 1);
        let largest = mesh_passes(super::super::DISPATCH_GROUPS_MAX).count();
        assert!(list_takes_passes(0, draw_passes(largest)), "alone");
    }

    #[test]
    fn a_dispatch_is_given_the_region_of_the_first_bound_table_its_map_names() {
        let table = |first, parameter| Source {
            first,
            kind: SourceKind::Table { parameter },
        };
        let constants = Source {
            first: 2,
            kind: SourceKind::Constants {
                parameter: 0,
                count: 1,
            },
        };
        let map = StageMap {
            user_sgprs: 8,
            sources: vec![constants, table(4, 3), table(6, 1)],
        };
        let dispatch = ComputeDispatch {
            program: 0,
            root_signature: Some(1),
            tables: BTreeMap::from([(1, 0x2_0000_0100), (3, 0x3_0000_0200)]),
            constants: BTreeMap::new(),
            groups: [1, 1, 1],
            tables_read: &[],
            view_heap: None,
        };
        assert_eq!(
            dispatch_table_address(&map, &dispatch),
            Some(0x3_0000_0200),
            "the first table in launch order"
        );
        let unbound = ComputeDispatch {
            tables: BTreeMap::from([(1, 0x2_0000_0100)]),
            ..dispatch.clone()
        };
        assert_eq!(dispatch_table_address(&map, &unbound), Some(0x2_0000_0100));
        let none = ComputeDispatch {
            tables: BTreeMap::new(),
            ..dispatch
        };
        assert_eq!(dispatch_table_address(&map, &none), None);
    }

    /// Dwords of title memory from `base`, and the times they were read.
    struct Title {
        base: u64,
        dwords: Vec<u32>,
        reads: Cell<usize>,
    }

    impl Title {
        fn of(base: u64, dwords: Vec<u32>) -> Title {
            let reads = Cell::new(0);
            Title {
                base,
                dwords,
                reads,
            }
        }

        /// The title address of the T# at `site` for a wave launched with
        /// `sgprs` and given `regions`, of which the first `low` answer a
        /// 32-bit address.
        fn t_sharp<const N: usize>(
            &self,
            sgprs: &[(u8, u32)],
            site: &ImageSite,
            regions: [(u64, u64); N],
            low: usize,
        ) -> Result<u64, String> {
            let read = |at: u64, count: usize| {
                self.reads.set(self.reads.get() + 1);
                let from = at.checked_sub(self.base).ok_or("below")? as usize / 4;
                let read = self.dwords.get(from..from + count).ok_or("past")?;
                Ok(read.to_vec())
            };
            image_address(sgprs, site, regions.into_iter(), low, read)
        }
    }

    /// A T# through launch SGPR 4, `offset` bytes on, its high half the next
    /// SGPR when `paired`.
    fn through_s4(paired: bool, offset: u32) -> ImageSite {
        ImageSite::through(4, paired, offset)
    }

    const BASE: u64 = 0x2_0000_1000;
    const LEN: u64 = 0x1000;
    /// Why a T# has no address: what its text holds.
    const IN_NO_REGION: &str = "is in no memory region it has";

    /// Whether `found` is refused with a text that holds `why`.
    fn refused<T: std::fmt::Debug>(found: Result<T, String>, why: &str) {
        let said = found.expect_err(why);
        assert!(said.contains(why), "{said}");
    }

    #[test]
    fn an_image_is_read_where_the_wave_loads_it() {
        let title = Title::of(BASE, Vec::new());
        let sgprs = [(4, 0x1000), (5, 7), (4, 0x1100)];
        let at = |sgprs: &[(u8, u32)], site, regions| title.t_sharp(sgprs, &site, [regions], 1);
        let whole = (BASE, LEN);
        // The last value wins, in the region's window, the high SGPR
        // ignored unless paired.
        let (near, paired) = (through_s4(false, 0x20), through_s4(true, 0x20));
        assert_eq!(at(&sgprs, near.clone(), whole), Ok(0x2_0000_1120));
        refused(at(&sgprs, paired.clone(), whole), IN_NO_REGION);
        let full = [(4, 0x1100), (5, 2)];
        assert_eq!(at(&full, paired.clone(), whole), Ok(0x2_0000_1120));
        // The T#'s last byte at the region's last, and one past it.
        let last = 0xfe0 - 0x100;
        let site = through_s4(false, last);
        assert_eq!(at(&sgprs, site, whole), Ok(BASE + LEN - 32));
        refused(at(&sgprs, through_s4(false, last + 4), whole), IN_NO_REGION);
        // An address off a dword, which the wave's load refuses.
        let off = [(4, 0x1102)];
        refused(
            at(&off, near.clone(), whole),
            "0x0:0x1102 is no load's address",
        );
        // Below the region, and an offset past 32 bits of the base.
        refused(at(&[(4, 0xf00)], near.clone(), whole), IN_NO_REGION);
        refused(at(&[(4, !3)], near.clone(), whole), IN_NO_REGION);
        // Of several regions, the first that holds it, and no window.
        const OTHER: (u64, u64) = (0x3_0000_1000, LEN);
        let of = |regions: [(u64, u64); 2]| title.t_sharp(&sgprs, &near, regions, 2);
        assert_eq!(of([whole, OTHER]), Ok(0x2_0000_1120));
        assert_eq!(of([(0, 0), OTHER]), Ok(0x3_0000_1120));
        assert_eq!(of([(BASE, 0x100), OTHER]), Ok(0x3_0000_1120));
        // Of a T# half in one region and half in the next, whose dwords the
        // wave would take from both.
        refused(of([(BASE, 0x130), OTHER]), "bytes past");
        // A mesh draw's later region answers an address with both halves
        // alone.
        let low = [(0, 0), whole];
        refused(title.t_sharp(&sgprs, &near, low, 1), IN_NO_REGION);
        let both = title.t_sharp(&full, &paired, low, 1);
        assert_eq!(both, Ok(0x2_0000_1120));
        // A region across two windows.
        refused(at(&sgprs, near, (0xffff_f000, 0x2000)), IN_NO_REGION);
        assert_eq!(title.reads.get(), 0);
    }

    #[test]
    fn an_image_through_an_sgpr_the_launch_does_not_give_is_refused() {
        let title = Title::of(0, vec![0; 16]);
        let at = |sgprs: &[(u8, u32)], site| title.t_sharp(sgprs, &site, [(0, 64)], 1);
        refused(
            at(&[(5, 0)], through_s4(false, 0)),
            "the launch gives no s4",
        );
        refused(at(&[(4, 0)], through_s4(true, 0)), "the launch gives no s5");
        // Given as 0 it is one.
        assert_eq!(at(&[(4, 0), (5, 0)], through_s4(true, 0)), Ok(0));
        // In a step, and as its T#'s offset register.
        let mut site = through_s4(false, 0);
        site.load.register = Word::Launch(7);
        refused(at(&[(4, 0)], site.clone()), "the launch gives no s7");
        site.load.register = Word::Of(0, 0);
        site.steps = Arc::new([operation("s_mov_b32", [Word::Launch(7), NONE])]);
        let why = "step 0 of its address: the launch gives no s7";
        refused(at(&[(4, 0)], site), why);
    }

    const NONE: Word = Word::Constant(0);

    /// The operation `name` of two dwords.
    fn operation(name: &'static str, [a, b]: [Word; 2]) -> Step {
        Step::Operation {
            name,
            sources: [[a, NONE], [b, NONE]],
            scc: NONE,
        }
    }

    /// The T# at s4's address, a V# there first: 0x20 bytes on in the buffer
    /// it describes, `register` bytes more.
    fn through_a_descriptor(register: Word) -> ImageSite {
        let ImageSite { mut load, .. } = through_s4(false, 0);
        let descriptor = Step::Load(Load { count: 4, ..load });
        load.base = LoadBase::Descriptor([0, 1, 2, 3].map(|n| Word::Of(0, n)));
        (load.offset, load.register) = (0x20, register);
        let steps = Arc::new([descriptor]);
        ImageSite { steps, load }
    }

    #[test]
    fn a_descriptors_bound_and_base_are_the_waves() {
        // A V# of 0x50 bytes from 0x100 bytes into the region.
        let described = |high: u32| vec![0x1100, high, 0x50, 0];
        let sgprs = [(4, 0x1000), (6, 0x13)];
        let at = |high, register| {
            let title = Title::of(BASE, described(high));
            title.t_sharp(&sgprs, &through_a_descriptor(register), [(BASE, LEN)], 1)
        };
        assert_eq!(at(2, NONE), Ok(0x2_0000_1120));
        assert_eq!(at(0, NONE), Ok(0x2_0000_1120));
        // The register's two low bits are dropped: the T# ends at the bound.
        assert_eq!(at(2, Word::Launch(6)), Ok(0x2_0000_1130));
        // One dword further the wave reads its last as 0.
        let past = at(2, Word::Constant(0x14));
        refused(past, "its load runs past its buffer's bound");
        // A V# that swizzles, and one of bytes off a dword.
        refused(at(2 | 1 << 31, NONE), "descriptor");
        let title = Title::of(BASE, vec![0x1102, 2, 0x50, 0]);
        let site = through_a_descriptor(NONE);
        let off = title.t_sharp(&sgprs, &site, [(BASE, LEN)], 1);
        refused(off, IN_NO_REGION);
    }

    #[test]
    fn a_step_past_its_buffers_bound_gives_0_and_reads_no_title_memory() {
        // A V# of 8 bytes at the region's start: its own first two dwords.
        let mut site = through_a_descriptor(NONE);
        let Step::Load(own) = site.steps[0] else {
            unreachable!("a load");
        };
        let partly = Load {
            base: site.load.base,
            offset: 4,
            register: NONE,
            count: 2,
        };
        let wholly = Load {
            offset: 8,
            ..partly
        };
        site.steps = [own, partly, wholly].map(Step::Load).into();
        site.load.base = LoadBase::Pointer([Word::Of(0, 0), Word::Of(1, 0)]);
        for (step, reads) in [(1, 2), (2, 2)] {
            // 0x40, and what the step gives past the bound.
            site.load.offset = 0x40;
            site.load.register = Word::Of(step, 1);
            let title = Title::of(BASE, vec![0x1000, 2, 8, 0, 0x100]);
            let at = title.t_sharp(&[(4, 0x1000)], &site, [(BASE, LEN)], 1);
            assert_eq!(at, Ok(BASE + 0x40), "step {step}");
            assert_eq!(title.reads.get(), reads, "step {step}");
        }
    }

    #[test]
    fn each_load_of_an_address_is_read_once_however_often_it_is_used() {
        // A pointer to itself and an offset of 0, by 31 loads each of which
        // takes the three dwords of the one before it: as a tree of values
        // the longest would read 3^31 times.
        let title = Title::of(BASE, vec![0x1000, 2, 0, 0]);
        let first = Load {
            base: LoadBase::Pointer([Word::Launch(4), Word::Launch(5)]),
            offset: 0,
            register: NONE,
            count: 4,
        };
        let after = |step: u8| Load {
            base: LoadBase::Pointer([Word::Of(step, 0), Word::Of(step, 1)]),
            register: Word::Of(step, 2),
            ..first
        };
        let steps = iter::once(first).chain((0..30).map(after));
        let site = ImageSite {
            steps: steps.map(Step::Load).collect(),
            load: Load {
                count: 8,
                ..after(30)
            },
        };
        let sgprs = [(4, 0x1000), (5, 2)];
        assert_eq!(title.t_sharp(&sgprs, &site, [(BASE, LEN)], 1), Ok(BASE));
        assert_eq!(title.reads.get(), 31);
    }

    #[test]
    fn the_index_a_draw_finds_in_memory_is_the_one_there_at_the_draw() {
        // The T#s from the region's start, the index at s6's address.
        let load = Load {
            base: LoadBase::Pointer([Word::Launch(6), NONE]),
            offset: 0,
            register: NONE,
            count: 1,
        };
        let mut site = through_s4(false, 0);
        site.steps = Arc::new([
            Step::Load(load),
            operation("s_lshl_b32", [Word::Of(0, 0), Word::Constant(5)]),
        ]);
        site.load.register = Word::Of(1, 0);
        let sgprs = [(4, 0x1000), (6, 0x1000)];
        for index in [2, 3] {
            let title = Title::of(BASE, vec![index]);
            let at = title.t_sharp(&sgprs, &site, [(BASE, LEN)], 1);
            assert_eq!(at, Ok(BASE + 32 * u64::from(index)));
        }
        // Not read where the title's memory cannot be, which names the step.
        let none = Title::of(BASE, Vec::new());
        let at = none.t_sharp(&sgprs, &site, [(BASE, LEN)], 1);
        refused(at, "step 0 of its address: 0x200001000: past");
    }

    #[test]
    fn what_a_vertex_stores_to_starts_where_its_descriptor_says() {
        // The descriptor in the second slot of the table at s4, whose V#
        // has a stride beside its base's high half.
        let mut dwords = vec![0; 8];
        dwords.extend([0x3456_7000, 0x0004_0013, 0x40, 0]);
        dwords.extend([0; 4]);
        let title = Title::of(BASE, dwords);
        let load = Load {
            base: LoadBase::Pointer([Word::Launch(4), NONE]),
            offset: 0x20,
            register: NONE,
            count: 4,
        };
        let sgprs = [(4, 0x1000), (8, 0x9000), (9, 0x0008_0007)];
        let base_in = |title: &Title, steps: &[Step], base| {
            let read = |at: u64, count: usize| {
                let from = (at - BASE) as usize / 4;
                let dwords = title.dwords.get(from..from + count);
                dwords.map(<[u32]>::to_vec).ok_or("past it".to_string())
            };
            let steps = steps.into();
            let site = BufferSite { steps, base };
            written_base(&sgprs, &site, iter::once((BASE, LEN)), 1, read)
        };
        let base = |steps: &[Step], base| base_in(&title, steps, base);
        let of = |step, dword| [Word::Of(step, dword), Word::Of(step, dword + 1)];
        let loaded = Ok((0x13_3456_7000, vec![BASE + 0x20]));
        assert_eq!(base(&[Step::Load(load)], of(0, 0)), loaded);
        // Of a load that starts a descriptor before it.
        let both = Load {
            offset: 0,
            count: 16,
            ..load
        };
        assert_eq!(base(&[Step::Load(both)], of(0, 8)), loaded);
        // Of one of two descriptors, and by an operation on one: every
        // descriptor that may have given it is named.
        let none = Load { offset: 0, ..load };
        let picked = Step::Operation {
            name: "s_cselect_b32",
            sources: [[Word::Of(0, 0), NONE], [Word::Of(1, 0), NONE]],
            scc: Word::Constant(1),
        };
        let more = operation("s_add_u32", [Word::Of(2, 0), Word::Constant(0x10)]);
        let steps = [Step::Load(load), Step::Load(none), picked, more];
        let either = Ok((0x13_3456_7010, vec![BASE + 0x20, BASE]));
        assert_eq!(base(&steps, [Word::Of(3, 0), Word::Of(0, 1)]), either);
        // Read only, it may not be written through, by an operation either.
        let shared = BufferView {
            address: 0x13_3456_7000,
            elements: 0x10,
            stride: 4,
            format_code: 0,
            writable: false,
        };
        let shared = shared.descriptor();
        let shared = shared.chunks_exact(4);
        let shared = shared.map(|d| u32::from_le_bytes(d.try_into().unwrap()));
        let shared = Title::of(BASE, [0; 8].into_iter().chain(shared).collect());
        refused(
            base_in(&shared, &steps, [Word::Of(3, 0), Word::Of(0, 1)]),
            "the view at 0x200001020 is read only",
        );
        // Loaded through the descriptor beside it, as from a constant
        // buffer: that one is named too, by each dword, and may be read only.
        let inner = Load {
            base: LoadBase::Descriptor([0, 1, 2, 3].map(|n| Word::Of(0, n))),
            offset: 0,
            ..load
        };
        let constants = BufferView {
            address: BASE,
            elements: 0x10,
            stride: 16,
            format_code: 0,
            writable: false,
        };
        let constants = constants.descriptor();
        let constants = constants.chunks_exact(4);
        let constants = constants.map(|d| u32::from_le_bytes(d.try_into().unwrap()));
        let first = [0x3456_7000, 0x0004_0013, 0x40, 0, 0, 0, 0, 0];
        let through = Title::of(BASE, first.into_iter().chain(constants).collect());
        let steps = [Step::Load(load), Step::Load(inner)];
        let named = [0, 0x20, 0x24, 0x28, 0x2c].map(|at| BASE + at).to_vec();
        let named = Ok((0x13_3456_7000, named));
        assert_eq!(base_in(&through, &steps, of(1, 0)), named);
        // A view the host made names its buffer when it may be written.
        for writable in [true, false] {
            let view = BufferView {
                address: 0x13_3456_7000,
                elements: 0x10,
                stride: 4,
                format_code: 0,
                writable,
            };
            let record = view.descriptor();
            let record = record
                .chunks_exact(4)
                .map(|d| u32::from_le_bytes(d.try_into().unwrap()));
            let title = Title::of(BASE, [0; 8].into_iter().chain(record).collect());
            let held = base_in(&title, &[Step::Load(load)], of(0, 0));
            let why = "the view at 0x200001020 is read only".to_string();
            assert_eq!(held, if writable { loaded.clone() } else { Err(why) });
        }
        // One the program made of its launch's SGPRs lies in no descriptor.
        let launched = [Word::Launch(8), Word::Launch(9)];
        assert_eq!(base(&[], launched), Ok((0x7_0000_9000, vec![])));
        let add = operation("s_add_u32", [Word::Launch(8), Word::Constant(0x40)]);
        let made = [Word::Of(0, 0), Word::Launch(9)];
        assert_eq!(base(&[add], made), Ok((0x7_0000_9040, vec![])));
        // Nor one a load past its buffer's bound gives, which is 0.
        let bounded = [Word::Launch(4), Word::Constant(2), Word::Constant(8), NONE];
        let past = Load {
            base: LoadBase::Descriptor(bounded),
            ..load
        };
        assert_eq!(base(&[Step::Load(past)], of(0, 0)), Ok((0, vec![])));
        // What the launch does not give names none.
        refused(
            base(&[], [Word::Launch(8), Word::Launch(3)]),
            "the launch gives no s3",
        );
    }

    fn facts(targets: Vec<u32>, depth: u32) -> DrawFacts {
        DrawFacts {
            targets,
            depth,
            samples: 1,
            overwrites_all: true,
            launch: Err(LaunchRefusal::NotRead),
            stop_slots: [2, 2, 0],
            stop_names: Default::default(),
            learns: [None, None],
            fetch: Arc::default(),
            interpolates: false,
            images: Default::default(),
            store_depth_assumed: false,
            blend: OPAQUE.blend,
            wave_dwords: None,
            wide_slots: None,
            written: [None, None],
        }
    }

    const COLOR: TargetKind = TargetKind::RenderTarget;
    const DEPTH: TargetKind = TargetKind::Depth;
    /// DXGI_FORMAT_R8G8B8A8_UNORM, another colour format.
    const OTHER_COLOR: u32 = 28;
    /// DXGI_FORMAT_D16_UNORM, another depth format.
    const OTHER_DEPTH: u32 = 55;

    #[test]
    fn a_draw_whose_targets_are_its_pipelines_passes_and_each_difference_is_refused() {
        let both = facts(vec![COLOR_FORMAT], DEPTH_FORMAT);
        let colour = || vec![target(COLOR, COLOR_FORMAT, 1)];
        let depth = || Some(target(DEPTH, DEPTH_FORMAT, 1));
        assert_eq!(target_refusal(&both, &draw(colour(), depth())), None);
        let refused = [
            (
                "another target format",
                draw(vec![target(COLOR, OTHER_COLOR, 1)], depth()),
            ),
            (
                "another depth format",
                draw(colour(), Some(target(DEPTH, OTHER_DEPTH, 1))),
            ),
            (
                "one target more",
                draw([colour(), colour()].concat(), depth()),
            ),
            ("no target", draw(Vec::new(), depth())),
            ("no depth bound", draw(colour(), None)),
            (
                "a target of 4 samples",
                draw(vec![target(COLOR, COLOR_FORMAT, 4)], depth()),
            ),
            (
                "a depth of 4 samples",
                draw(colour(), Some(target(DEPTH, DEPTH_FORMAT, 4))),
            ),
        ];
        for (what, d) in refused {
            assert_eq!(
                target_refusal(&both, &d),
                Some(Unresolved::TargetFormat),
                "{what}"
            );
        }
        // A depth bound where the pipeline has none.
        let colour_only = facts(vec![COLOR_FORMAT], NO_DEPTH);
        assert_eq!(target_refusal(&colour_only, &draw(colour(), None)), None);
        assert_eq!(
            target_refusal(&colour_only, &draw(colour(), depth())),
            Some(Unresolved::TargetFormat)
        );
        // A pipeline of 4 samples takes resources of 4.
        let multi = DrawFacts {
            samples: 4,
            ..colour_only.clone()
        };
        assert_eq!(
            target_refusal(&multi, &draw(vec![target(COLOR, COLOR_FORMAT, 4)], None)),
            None
        );
        assert_eq!(
            target_refusal(&multi, &draw(colour(), None)),
            Some(Unresolved::TargetFormat)
        );
    }

    #[test]
    fn only_the_exact_fault_signature_is_guarded() {
        let colour = |formats: &[u32]| -> Vec<Target> {
            formats.iter().map(|&f| target(COLOR, f, 1)).collect()
        };
        let depth = |format| Some(target(DEPTH, format, 1));
        let [first, second, third] = FAULT_GUARD_TARGETS;
        let guarded = draw(colour(&FAULT_GUARD_TARGETS), depth(FAULT_GUARD_DEPTH));
        assert_eq!(
            mesh_fault_guard(&guarded.bindings),
            Some(Unresolved::MeshFaultGuard)
        );
        let kept = [
            (
                "six targets holding all three",
                draw(
                    colour(&[first, second, third, OTHER_COLOR, third, COLOR_FORMAT]),
                    depth(FAULT_GUARD_DEPTH),
                ),
            ),
            (
                "the three in another order",
                draw(colour(&[second, first, third]), depth(FAULT_GUARD_DEPTH)),
            ),
            (
                "the three with no depth",
                draw(colour(&FAULT_GUARD_TARGETS), None),
            ),
            (
                "the three with another depth",
                draw(colour(&FAULT_GUARD_TARGETS), depth(OTHER_DEPTH)),
            ),
            (
                "two of the three",
                draw(colour(&[first, second]), depth(FAULT_GUARD_DEPTH)),
            ),
            (
                "four targets starting with the three",
                draw(
                    colour(&[first, second, third, COLOR_FORMAT]),
                    depth(FAULT_GUARD_DEPTH),
                ),
            ),
            (
                "one other target with the depth",
                draw(colour(&[COLOR_FORMAT]), depth(FAULT_GUARD_DEPTH)),
            ),
            ("no targets", draw(Vec::new(), None)),
            ("depth only", draw(Vec::new(), depth(FAULT_GUARD_DEPTH))),
        ];
        for (what, d) in kept {
            assert_eq!(mesh_fault_guard(&d.bindings), None, "{what}");
        }
    }

    #[test]
    fn every_draw_counts_a_placeholder_while_coverage_is_unproven() {
        let d = draw(Vec::new(), None);
        assert!(!coverage_proven(&d));
        let overwrites = facts(Vec::new(), NO_DEPTH);
        assert!(placeholder(&overwrites, &d));
        let reads = DrawFacts {
            overwrites_all: false,
            ..overwrites
        };
        assert!(placeholder(&reads, &d));
    }

    #[test]
    fn each_slot_with_lanes_is_one_reason_reached() {
        assert_eq!(stops_reached(&[]), 0);
        assert_eq!(stops_reached(&[0, 0, 0]), 0);
        assert_eq!(stops_reached(&[0, 7, 0, 1, 0]), 2);
    }

    #[test]
    fn a_failed_lists_last_pieces_are_named_with_what_they_run() {
        let pieces = [
            (
                "description 3",
                PieceWork::Draw {
                    vertices: 6,
                    instances: 2,
                },
            ),
            (
                "description 4",
                PieceWork::Mesh {
                    groups: 130,
                    passes: 3,
                },
            ),
            (
                "compute program 5",
                PieceWork::Dispatch {
                    groups: 9,
                    passes: 1,
                },
            ),
        ];
        let none_ran = "not shown to have run";
        assert_eq!(
            last_piece_lines(&pieces, 2, 0),
            [
                format!("piece 1 of 3, {none_ran}: description 3: draw of 6 vertices, 2 instances"),
                format!("piece 2 of 3, {none_ran}: description 4: mesh groups 130 in 3 passes"),
            ],
            "more pieces not shown to have run than the budget: the first of them"
        );
        assert_eq!(
            last_piece_lines(&pieces, 2, 3),
            [
                "piece 2 of 3, ran: description 4: mesh groups 130 in 3 passes",
                "piece 3 of 3, ran: compute program 5: groups 9 in 1 passes",
            ],
            "all ran: the last of them"
        );
        assert_eq!(
            last_piece_lines(&pieces, 2, 2),
            [
                "piece 2 of 3, ran: description 4: mesh groups 130 in 3 passes".to_string(),
                format!("piece 3 of 3, {none_ran}: compute program 5: groups 9 in 1 passes"),
            ],
            "a split in the middle: every piece not run, then the last that ran"
        );
        assert_eq!(
            last_piece_lines(&pieces, 2, 1)[0],
            format!("piece 2 of 3, {none_ran}: description 4: mesh groups 130 in 3 passes"),
        );
        let all = last_piece_lines(&pieces, HANG_PIECES_LOGGED, 1);
        assert_eq!(all.len(), 3);
        assert_eq!(
            all[0],
            "piece 1 of 3, ran: description 3: draw of 6 vertices, 2 instances"
        );
        assert_eq!(last_piece_lines(&pieces, HANG_PIECES_LOGGED, 9).len(), 3);
        assert!(last_piece_lines(&pieces, 0, 1).is_empty());
        assert!(last_piece_lines::<&str>(&[], HANG_PIECES_LOGGED, 0).is_empty());
    }

    #[test]
    fn each_stage_with_lanes_at_the_step_limit_is_one_hit() {
        assert_eq!(step_limits_hit(&[], [0, 0, 0]), 0, "no slots");
        // A dispatch: one stage.
        assert_eq!(step_limits_hit(&[3, 0, 0], [3, 0, 0]), 1);
        assert_eq!(step_limits_hit(&[0, 5, 1], [3, 0, 0]), 0, "not slot 0");
        // A draw: vertex, pixel and geometry; the geometry stage's first
        // slot is a reason of its own.
        let draw = [3, 2, 4];
        assert_eq!(step_limits_hit(&[1, 0, 0, 0, 9, 0, 0, 0, 0], draw), 1);
        assert_eq!(step_limits_hit(&[1, 0, 0, 0, 9, 0, 0], [3, 2, 0]), 1);
        assert_eq!(step_limits_hit(&[1, 0, 0, 2, 0, 0, 0, 0, 0], draw), 2);
        assert_eq!(
            step_limits_hit(&[0, 0, 0, 0, 0, 7, 0, 0, 0], draw),
            0,
            "geometry"
        );
        // A pixel stage with no slots points at the geometry's.
        assert_eq!(step_limits_hit(&[0, 0, 0, 7, 0, 0, 0], [3, 0, 4]), 0);
        // Counts cut short count what they hold.
        assert_eq!(step_limits_hit(&[1], draw), 1);
        let read = StopsRead::of(&[1, 0, 0, 2, 0, 1, 0, 0, 0], draw);
        assert_eq!(
            read,
            StopsRead {
                reached: 3,
                step_limits_hit: 2,
                query_results: 0,
            }
        );
        let read = StopsRead {
            query_results: 5,
            ..read
        };
        let mut total = StopsRead::default();
        total += read;
        total += read;
        assert_eq!((total.reached, total.step_limits_hit), (6, 4));
        assert_eq!(total.query_results, 10);
    }

    #[test]
    fn a_pipelines_facts_are_what_it_was_made_with() {
        let names = vec!["the step limit".to_string()];
        let image = ImageUse {
            site: through_s4(false, 0x20),
            shape: super::super::shader_view::Shape::Plane,
            stored: false,
            texels: super::super::shader_view::Texels::Either,
            sampled: false,
            levels: false,
        };
        let fetch = three_inputs();
        let launch = Launch {
            sources: vec![view_at(8, 0)],
            prim_mask_sgpr: Some(10),
        };
        let (vertex, pixel) = (
            Arc::new(ShaderText::new("v")),
            Arc::new(ShaderText::new("p")),
        );
        let pipeline = DrawPipeline {
            vertex: &vertex,
            geometry: None,
            pixel: Some(&pixel),
            targets: &[COLOR_FORMAT, OTHER_COLOR],
            depth: NO_DEPTH,
            topology: 3,
            samples: 1,
            state: &OPAQUE,
            launch: Ok(&launch),
            stop_slots: [3, 4, 0],
            stop_names: [&names, &[]],
            learns: [Some(&[2]), None],
            fetch: std::slice::from_ref(&fetch),
            interpolates: true,
            images: [&[], std::slice::from_ref(&image)],
            table_slots: [&[(1, 2)], &[]],
            written: [None; 2],
            mesh: Some(crate::MeshPipeline {
                waves: &vertex,
                wave_dwords: 7,
            }),
        };
        assert_eq!(
            DrawFacts::of(&pipeline),
            DrawFacts {
                targets: vec![COLOR_FORMAT, OTHER_COLOR],
                depth: NO_DEPTH,
                samples: 1,
                overwrites_all: true,
                launch: Ok(Arc::new(launch.clone())),
                stop_slots: [3, 4, 0],
                stop_names: Arc::new([names.clone(), Vec::new()]),
                learns: [Some(Arc::from([2])), None],
                fetch: [fetch.clone()].into(),
                interpolates: true,
                images: Arc::new([Vec::new(), vec![image.clone()]]),
                store_depth_assumed: false,
                blend: OPAQUE.blend,
                wave_dwords: Some(7),
                wide_slots: Some(Arc::new([vec![(1, 2)], Vec::new()])),
                written: [None, None],
            }
        );
        // A plain draw is given a list when a stage names slots, which are
        // taken once: the first stage's, then those the pixel's alone names.
        let plain = DrawPipeline {
            mesh: None,
            learns: [None, None],
            ..pipeline
        };
        let of = |table_slots, mesh| {
            let facts = DrawFacts::of(&DrawPipeline {
                table_slots,
                mesh,
                ..plain
            });
            facts.wide_slots.map(|slots| slots.to_vec())
        };
        let vertex: &[(u8, u16)] = &[(0, 1), (1, 0), (2, 5)];
        let pixel: &[(u8, u16)] = &[(0, 0), (0, 1), (1, 7), (2, 5)];
        let both = Some(vec![vertex.to_vec(), vec![(0, 0), (1, 7)]]);
        assert_eq!(of([vertex, pixel], None), both);
        assert_eq!(
            of([&[], pixel], None),
            Some(vec![Vec::new(), pixel.to_vec()])
        );
        assert_eq!(of([&[], &[]], None), None, "a narrow draw");
        // A mesh draw's waves read a list whatever they name.
        assert_eq!(of([&[], &[]], pipeline.mesh), Some(vec![Vec::new(); 2]));
        // So does an entry that learns from its stops, and each of a draw whose
        // vertices or pixels store.
        let learning = DrawFacts::of(&DrawPipeline {
            table_slots: [&[], &[]],
            learns: [None, Some(&[2])],
            ..plain
        });
        assert_eq!(learning.wide_slots, Some(Arc::default()));
        let written = BufferSite {
            steps: Arc::new([]),
            base: [Word::Launch(8), Word::Launch(9)],
        };
        for stores in [[Some(&written), None], [None, Some(&written)]] {
            let storing = DrawFacts::of(&DrawPipeline {
                table_slots: [&[], &[]],
                written: stores,
                ..plain
            });
            assert_eq!(storing.wide_slots, Some(Arc::default()));
            assert_eq!(storing.written, stores.map(Option::<&_>::cloned));
        }
        // And one whose vertices are fetched from several buffers.
        let fetching = DrawFacts::of(&DrawPipeline {
            table_slots: [&[], &[]],
            fetch: &[fetch.clone(), fetch.clone()],
            ..plain
        });
        assert_eq!(fetching.wide_slots, Some(Arc::default()));
        let mut state = OPAQUE;
        state.blend.targets[1].write_mask = 0;
        let partial = DrawPipeline {
            state: &state,
            ..pipeline
        };
        assert!(!DrawFacts::of(&partial).overwrites_all);
        // Only a store of the pixel entry, under a test that may reject it.
        let mut tested = OPAQUE;
        tested.depth_stencil.depth = true;
        let writes = ImageUse {
            stored: true,
            ..image.clone()
        };
        let writes = std::slice::from_ref(&writes);
        let assumed = |state, images, written| {
            let pipeline = DrawPipeline {
                state,
                images,
                written,
                ..pipeline
            };
            DrawFacts::of(&pipeline).store_depth_assumed
        };
        let (reads, buffer) = (pipeline.images[1], Some(&written));
        assert!(assumed(&tested, [&[], writes], [None; 2]));
        assert!(assumed(&tested, [&[], reads], [None, buffer]));
        assert!(!assumed(&OPAQUE, [&[], writes], [None, buffer]));
        assert!(!assumed(&tested, [writes, reads], [buffer, None]));
    }

    /// A root view source of `parameter` from `s[first]`.
    fn view_at(first: u8, parameter: u8) -> Source {
        Source {
            first,
            kind: SourceKind::View { parameter },
        }
    }

    #[test]
    fn a_root_view_fills_its_pair_and_names_the_memory() {
        let launch = Launch {
            sources: vec![view_at(8, 0), view_at(11, 2)],
            prim_mask_sgpr: Some(13),
        };
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        for (parameter, address) in [(0, 0x12_3456_7890), (2, 0x9_0000_0040)] {
            d.bindings
                .views
                .insert(parameter, RootView { address, kind: srv });
        }
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((
                vec![(8, 0x3456_7890), (9, 0x12), (11, 0x40), (12, 0x9)],
                Some(0x12_3456_7890)
            ))
        );
        // A view the map names is not bound.
        d.bindings.views.remove(&2);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::LaunchSgprs));
    }

    #[test]
    fn a_map_with_no_view_reads_no_memory_and_unknown_kinds_are_0() {
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        d.bindings.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: srv,
            },
        );
        let none = Launch {
            sources: Vec::new(),
            prim_mask_sgpr: Some(9),
        };
        assert_eq!(launch_sgprs(&none, &d), Ok((Vec::new(), None)));
        let unknown = Launch {
            sources: vec![
                view_at(8, 0),
                Source {
                    first: 10,
                    kind: SourceKind::Unknown { kind: 6 },
                },
            ],
            prim_mask_sgpr: Some(11),
        };
        // Kind 6's SGPR is not written, so the block holds 0 there.
        assert_eq!(
            launch_sgprs(&unknown, &d),
            Ok((vec![(8, 0x1000), (9, 0)], Some(0x1000)))
        );
    }

    #[test]
    fn a_table_source_needs_its_table_bound_and_writes_its_low_half() {
        let table = Source {
            first: 10,
            kind: SourceKind::Table { parameter: 1 },
        };
        let launch = Launch {
            sources: vec![view_at(8, 0), table],
            prim_mask_sgpr: Some(11),
        };
        let mut d = draw(Vec::new(), None);
        d.bindings.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: Some(Descriptor::Srv),
            },
        );
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootTable));
        // A table at another parameter is not this one.
        d.bindings.tables.insert(2, 0x1_2e7f_0000);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootTable));
        d.bindings.tables.insert(1, 0x1_2e7f_0020);
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((vec![(8, 0x1000), (9, 0), (10, 0x2e7f_0020)], Some(0x1000)))
        );
    }

    #[test]
    fn a_draws_second_region_is_at_the_bound_table_of_the_least_parameter() {
        let table = |first, parameter| Source {
            first,
            kind: SourceKind::Table { parameter },
        };
        let launch = Launch {
            sources: vec![view_at(8, 0), table(10, 3), table(11, 1)],
            prim_mask_sgpr: Some(12),
        };
        let mut d = draw(Vec::new(), None);
        assert_eq!(table_address(&launch, &d), None, "no table bound");
        d.bindings.tables.insert(1, 0x1_2f54_e1a0);
        assert_eq!(table_address(&launch, &d), Some(0x1_2f54_e1a0));
        // One of a greater parameter in an SGPR before it changes nothing:
        // a stage that names table 0 alone reads two regions.
        d.bindings.tables.insert(3, 0x1_2e7f_0000);
        assert_eq!(table_address(&launch, &d), Some(0x1_2f54_e1a0));
        d.bindings.tables.remove(&1);
        assert_eq!(table_address(&launch, &d), Some(0x1_2e7f_0000));
        let no_table = Launch {
            sources: vec![view_at(8, 0)],
            prim_mask_sgpr: Some(10),
        };
        assert_eq!(table_address(&no_table, &d), None, "the map names none");
    }

    #[test]
    fn a_table_whose_low_half_lands_in_the_first_region_is_shadowed() {
        let (base, len) = (0x1_0000_0000, 0x2000_0000);
        // Another allocation whose low half widens into the first region.
        assert!(table_shadowed(0x2_1000_0100, base, len));
        assert!(
            !table_shadowed(0x1_1000_0100, base, len),
            "inside the first region: the read is the table's own"
        );
        assert!(
            !table_shadowed(0x2_3000_0000, base, len),
            "the low half widens past the region's end"
        );
        assert!(
            !table_shadowed(0x2_1000_0100, base, 0),
            "an empty first region gives nothing"
        );
    }

    #[test]
    fn root_constants_fill_their_run_from_the_values_bound() {
        let constants = Source {
            first: 10,
            kind: SourceKind::Constants {
                parameter: 1,
                count: 2,
            },
        };
        let launch = Launch {
            sources: vec![view_at(8, 0), constants],
            prim_mask_sgpr: Some(12),
        };
        let mut d = draw(Vec::new(), None);
        let srv = Some(Descriptor::Srv);
        d.bindings.views.insert(
            0,
            RootView {
                address: 0x1000,
                kind: srv,
            },
        );
        // None bound at the parameter.
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootConstants));
        // Fewer than the run names.
        d.bindings.constants.insert(1, vec![5]);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::RootConstants));
        // More than it names: the first ones.
        d.bindings.constants.insert(1, vec![5, 6, 7]);
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((vec![(8, 0x1000), (9, 0), (10, 5), (11, 6)], Some(0x1000)))
        );
    }

    #[test]
    fn a_dispatch_fills_its_tables_and_constants_and_binds_no_view() {
        let constants = Source {
            first: 9,
            kind: SourceKind::Constants {
                parameter: 1,
                count: 2,
            },
        };
        let table = Source {
            first: 8,
            kind: SourceKind::Table { parameter: 0 },
        };
        let map = |sources| StageMap {
            user_sgprs: 12,
            sources,
        };
        let dispatch = ComputeDispatch {
            program: 0,
            root_signature: Some(1),
            tables: BTreeMap::from([(0, 0x2_0000_0040)]),
            constants: BTreeMap::from([(1, vec![5, 6, 7])]),
            groups: [1, 1, 1],
            tables_read: &[],
            view_heap: None,
        };
        assert_eq!(
            dispatch_sgprs(&map(vec![table, constants]), &dispatch),
            Ok((vec![(8, 0x40), (9, 5), (10, 6)], None)),
            "a table's low half; the first constants"
        );
        let viewed = map(vec![table, view_at(10, 2)]);
        assert_eq!(
            dispatch_sgprs(&viewed, &dispatch),
            Err(Unresolved::LaunchSgprs)
        );
    }

    #[test]
    fn a_view_heap_row_takes_the_bound_heaps_low_half_or_is_refused() {
        let heap_row = Source {
            first: 7,
            kind: SourceKind::ViewHeap,
        };
        let map = StageMap {
            user_sgprs: 8,
            sources: vec![heap_row],
        };
        let unbound = ComputeDispatch {
            program: 0,
            root_signature: Some(1),
            tables: BTreeMap::new(),
            constants: BTreeMap::new(),
            groups: [1, 1, 1],
            tables_read: &[],
            view_heap: None,
        };
        assert_eq!(
            dispatch_sgprs(&map, &unbound),
            Err(Unresolved::ViewHeapUnbound),
            "no heap bound"
        );
        let heap = ViewHeap {
            start: 0x3_1234_5600,
            bytes: 0x100,
        };
        let bound = ComputeDispatch {
            view_heap: Some(heap),
            ..unbound
        };
        assert_eq!(
            dispatch_sgprs(&map, &bound),
            Ok((vec![(7, 0x1234_5600)], None)),
            "the heap start's low half"
        );
        // A draw's row is filled alike.
        let launch = Launch {
            sources: vec![heap_row],
            prim_mask_sgpr: Some(8),
        };
        let mut d = draw(Vec::new(), None);
        assert_eq!(launch_sgprs(&launch, &d), Err(Unresolved::ViewHeapUnbound));
        d.bindings.view_heap = Some(heap);
        assert_eq!(
            launch_sgprs(&launch, &d),
            Ok((vec![(7, 0x1234_5600)], None))
        );
    }

    /// A plan of three inputs on slot 0: three floats at 0, four bytes at
    /// 12 and two floats at 16, 24 bytes a vertex.
    fn three_inputs() -> FetchFacts {
        let input = |semantic: &str, offset, components, component_bytes| FetchInput {
            semantic: semantic.to_string(),
            offset,
            components,
            component_bytes,
        };
        FetchFacts {
            slot: 0,
            reads: 24,
            inputs: vec![
                input("POSITION0", 0, 3, FLOAT_BYTES),
                input("COLOR0", 12, 4, UNORM8_BYTES),
                input("TEXCOORD0", 16, 2, FLOAT_BYTES),
            ],
        }
    }

    /// A buffer of 4080 bytes, 24 a vertex, at a dword-aligned address.
    const BUFFER: VertexBuffer = VertexBuffer {
        address: 0x1_2f2f_0000,
        size: 4080,
        stride: 24,
    };

    #[test]
    fn a_fetching_description_takes_the_buffer_at_its_plans_slot() {
        let mut d = draw(Vec::new(), None);
        let mut f = facts(Vec::new(), NO_DEPTH);
        // No plan, no buffer, whatever is bound.
        assert_eq!(fetch_buffers(&f, &d), Ok(Vec::new()));
        f.fetch = [three_inputs()].into();
        // The slot is not bound; another slot is not it.
        assert_eq!(fetch_buffers(&f, &d), Err(Unresolved::VertexBuffer));
        d.vertex_buffers.insert(1, BUFFER);
        assert_eq!(fetch_buffers(&f, &d), Err(Unresolved::VertexBuffer));
        let plan = three_inputs();
        assert_eq!(fetch_view(&plan, &d), Err(None), "not bound");
        d.vertex_buffers.insert(0, BUFFER);
        let buffer = Buffer::checked(BUFFER.address, BUFFER.size, BUFFER.stride, 24).unwrap();
        assert_eq!(fetch_buffers(&f, &d), Ok(vec![(BUFFER, buffer)]));
        assert_eq!(buffer.vertices(), 170, "4080 bytes of 24");
        // A draw from vertex 2 fetches from two strides on.
        let from_two = Draw {
            first_vertex: 2,
            ..d.clone()
        };
        assert_eq!(
            fetch_buffers(&f, &from_two),
            Ok(vec![(BUFFER, buffer.from_vertex(2))])
        );
        // Each view the fetch cannot read.
        for (what, refusal, view) in [
            (
                "a stride of 0",
                BufferRefusal::NoStride,
                VertexBuffer {
                    stride: 0,
                    ..BUFFER
                },
            ),
            (
                "an unaligned address",
                BufferRefusal::Address,
                VertexBuffer {
                    address: BUFFER.address + 2,
                    ..BUFFER
                },
            ),
            (
                "an unaligned stride",
                BufferRefusal::Stride,
                VertexBuffer {
                    stride: 26,
                    ..BUFFER
                },
            ),
            (
                "reads past the stride",
                BufferRefusal::PastStride,
                VertexBuffer {
                    stride: 20,
                    ..BUFFER
                },
            ),
        ] {
            d.vertex_buffers.insert(0, view);
            assert_eq!(
                fetch_buffers(&f, &d),
                Err(Unresolved::VertexBuffer),
                "{what}"
            );
            assert_eq!(fetch_view(&plan, &d), Err(Some(refusal)), "{what}");
        }
    }

    #[test]
    fn a_plan_of_two_slots_takes_each_ones_buffer_in_its_order() {
        let mut d = draw(Vec::new(), None);
        d.first_vertex = 3;
        let second = VertexBuffer {
            address: BUFFER.address + 0x1_0000,
            size: 64,
            stride: 8,
        };
        d.vertex_buffers.extend([(2, second), (0, BUFFER)]);
        let mut f = facts(Vec::new(), NO_DEPTH);
        let on = |slot, reads| FetchFacts {
            slot,
            reads,
            inputs: Vec::new(),
        };
        f.fetch = [on(2, 8), on(0, 24)].into();
        let read = |view: VertexBuffer, reads| {
            let buffer = Buffer::checked(view.address, view.size, view.stride, reads);
            (view, buffer.unwrap().from_vertex(3))
        };
        let both = vec![read(second, 8), read(BUFFER, 24)];
        assert_eq!(fetch_buffers(&f, &d), Ok(both));
        // Either one it cannot read drops the draw.
        f.fetch = [on(2, 12), on(0, 24)].into();
        assert_eq!(fetch_buffers(&f, &d), Err(Unresolved::VertexBuffer));
        f.fetch = [on(2, 8), on(1, 24)].into();
        assert_eq!(fetch_buffers(&f, &d), Err(Unresolved::VertexBuffer));
    }

    #[test]
    fn a_second_plan_of_one_code_pair_drops_as_layout_changed() {
        let first = draw(Vec::new(), None);
        let second = Draw {
            plan_changed: Some(PlanChanged {
                entries: Some(0),
                pipeline: Some(1),
            }),
            ..first.clone()
        };
        let mut f = facts(Vec::new(), NO_DEPTH);
        // Entries that fetch nothing: the first plan's draws are made.
        assert_eq!(fetch_buffers(&f, &first), Ok(Vec::new()));
        assert_eq!(fetch_buffers(&f, &second), Err(Unresolved::LayoutChanged));
        // Entries that fetch: the first plan's draw takes its buffer, and
        // the second plan's is still named for its plan, bound or not.
        f.fetch = [three_inputs()].into();
        let mut bound = first.clone();
        bound.vertex_buffers.insert(0, BUFFER);
        assert!(matches!(
            fetch_buffers(&f, &bound).as_deref(),
            Ok([(BUFFER, _)])
        ));
        assert_eq!(fetch_buffers(&f, &second), Err(Unresolved::LayoutChanged));
        let second_bound = Draw {
            plan_changed: second.plan_changed,
            ..bound
        };
        assert_eq!(
            fetch_buffers(&f, &second_bound),
            Err(Unresolved::LayoutChanged)
        );
    }

    #[test]
    fn the_memory_is_the_root_views_and_else_the_fetched_buffers() {
        assert_eq!(memory_address(Some(0x1000), Some(&BUFFER)), Some(0x1000));
        assert_eq!(memory_address(None, Some(&BUFFER)), Some(BUFFER.address));
        assert_eq!(memory_address(Some(0x1000), None), Some(0x1000));
        assert_eq!(memory_address(None, None), None);
    }

    #[test]
    fn a_buffer_outside_the_region_a_root_view_chose_is_fetch_region() {
        let (base, len) = (BUFFER.address, u64::from(BUFFER.size));
        let view = Some(base + 0x40);
        let refused = Some(Unresolved::FetchRegion);
        // All inside, to the region's last byte.
        assert_eq!(region_refusal(view, &BUFFER, base, len), None);
        // One byte past the end, and one byte before the base.
        assert_eq!(region_refusal(view, &BUFFER, base, len - 1), refused);
        assert_eq!(region_refusal(view, &BUFFER, base + 1, len), refused);
        // Wholly elsewhere.
        assert_eq!(region_refusal(view, &BUFFER, 0x1000, 0x1000), refused);
        // A view whose end does not fit in 64 bits is not inside.
        let wraps = VertexBuffer {
            address: u64::MAX - 3,
            ..BUFFER
        };
        assert_eq!(region_refusal(view, &wraps, base, u64::MAX - base), refused);
        // With no root view the region was opened at the buffer.
        assert_eq!(region_refusal(None, &BUFFER, 0x1000, 0x1000), None);
    }

    #[test]
    fn a_made_fetching_draw_says_its_plan_and_buffer_as_assumed() {
        assert_eq!(
            fetch_assumed_line(47, &three_inputs(), &BUFFER),
            "description 47: fetch [POSITION0 at 0 (3 x 4 bytes); COLOR0 at 12 (4 x 1 bytes); TEXCOORD0 at 16 (2 x 4 bytes)] from slot 0 at 0x12f2f0000 size 4080 stride 24 drawn assumed: host-written fetch"
        );
    }

    #[test]
    fn vertex_0_is_said_by_the_plan() {
        let vertex: Vec<u8> = [
            1.0f32.to_le_bytes(),
            (-0.5f32).to_le_bytes(),
            0.25f32.to_le_bytes(),
            [255, 128, 0, 7],
            0.0f32.to_le_bytes(),
            1.0f32.to_le_bytes(),
        ]
        .concat();
        let fetch = three_inputs();
        assert_eq!(
            vertex_line(47, &fetch, &BUFFER, Some(&vertex)),
            "description 47: vertex 0: POSITION0 (1.0, -0.5, 0.25); COLOR0 bytes (255, 128, 0, 7); TEXCOORD0 (0.0, 1.0); slot 0 at 0x12f2f0000 size 4080 stride 24 reads 24"
        );
        assert_eq!(
            vertex_line(47, &fetch, &BUFFER, None),
            "description 47: vertex 0: not in a committed region; slot 0 at 0x12f2f0000 size 4080 stride 24 reads 24"
        );
        // A view smaller than the bytes read: no title bytes past it.
        let small = VertexBuffer { size: 20, ..BUFFER };
        assert_eq!(
            vertex_line(47, &fetch, &small, Some(&vertex)),
            "description 47: vertex 0: not in the view; slot 0 at 0x12f2f0000 size 20 stride 24 reads 24"
        );
        // Bytes short of an input say so.
        assert!(vertex_line(47, &fetch, &BUFFER, Some(&vertex[..20]))
            .contains("TEXCOORD0 not in the bytes read"));
        // Two bytes a component are a half float: 0x3f80 is 1.875.
        let mut halves = fetch;
        (
            halves.inputs[2].components,
            halves.inputs[2].component_bytes,
        ) = (4, HALF_BYTES);
        assert!(vertex_line(47, &halves, &BUFFER, Some(&vertex))
            .contains("TEXCOORD0 (0.0, 0.0, 0.0, 1.875)"));
    }

    #[test]
    fn probe_points_are_the_centre_then_the_quarters() {
        assert_eq!(
            probe_points(3840, 2160),
            [
                (1920, 1080),
                (960, 540),
                (2880, 540),
                (960, 1620),
                (2880, 1620)
            ]
        );
        // A one-texel texture: every point is its one texel.
        assert_eq!(probe_points(1, 1), [(0, 0); PROBE_POINTS]);
        let widest = probe_points(16384, 16384);
        assert!(widest.iter().all(|&(x, y)| x < 16384 && y < 16384));
    }

    #[test]
    fn probe_line_says_each_target_blend_and_image() {
        let mut blend = OPAQUE.blend;
        blend.independent = false;
        blend.targets[0].blend = true;
        blend.targets[0].write_mask = 0xf;
        let mut draw = draw(vec![target(COLOR, COLOR_FORMAT, 1); 2], None);
        draw.bindings.description = 9;
        draw.bindings.blend_factor = [0.5; 4];
        let image = ProbedImage {
            base: 0xabc000,
            resource: 0x5000,
            mip: 3,
            slice: 0,
            written: false,
        };
        let line = probe_line(2, &draw, &blend, Some(image));
        assert!(
            line.starts_with("description 9: probe 2: targets [0x5000 format"),
            "{line}"
        );
        // Without independent blend both targets say the first's state.
        assert_eq!(line.matches("blend true").count(), 2, "{line}");
        assert_eq!(line.matches("write mask 0xf").count(), 2, "{line}");
        assert!(line.contains("blend factor [0.5, 0.5, 0.5, 0.5]"), "{line}");
        assert!(
            line.ends_with(
                "image T# base 0xabc000, host texture of resource 0x5000, mip level 3, written false"
            ),
            "{line}"
        );
        let loaded = ProbedImage {
            resource: 0,
            ..image
        };
        let line = probe_line(2, &draw, &blend, Some(loaded));
        let said = "image T# base 0xabc000, loaded from title memory, mip level 3, written false";
        assert!(line.ends_with(said), "{line}");
        let line = probe_line(2, &draw, &blend, Some(ProbedImage { slice: 5, ..image }));
        let said = "mip level 3 of slice 5, written false";
        assert!(line.ends_with(said), "{line}");
        blend.independent = true;
        let line = probe_line(2, &draw, &blend, None);
        assert_eq!(line.matches("blend true").count(), 1, "{line}");
        assert!(line.ends_with("image none"), "{line}");
    }

    #[test]
    fn texels_line_says_each_point_and_its_bytes() {
        let black = [0, 0, 0, 0xff];
        assert_eq!(
            texels_line(1, 4, "target 0x10", &[((2, 3), &black[..]), ((0, 1), &[0x7f][..])]),
            "description 4: probe 1: target 0x10 after the draw: (2, 3) [00, 00, 00, ff], (0, 1) [7f]"
        );
    }

    use super::super::shader_view::Shape;
    use super::super::table::{WriteTargets, TABLE_READ_BYTES};
    use super::super::view::fixture::{shader_resource_desc, unordered_desc};
    use super::super::view::NullView;

    /// Where the made-up table is, and the buffer its records name.
    const TABLE_AT: u64 = 0x2_0000_0100;
    const BUFFER_AT: u64 = 0x3_0000_0000;

    /// A dispatch binding the table at [`TABLE_AT`] at root parameter 0,
    /// whose eight descriptors the queue read as `descriptors`.
    fn read_dispatch(descriptors: &[[u8; 32]]) -> ComputeDispatch<'static> {
        let mut bytes: Vec<u8> = descriptors.concat();
        bytes.resize(TABLE_READ_BYTES as usize, 0);
        let read = TableRead::of(0, TABLE_AT, Some(&bytes), &WriteTargets::new(), false);
        ComputeDispatch {
            program: 0,
            root_signature: Some(1),
            tables: BTreeMap::from([(0, TABLE_AT)]),
            constants: BTreeMap::new(),
            groups: [1, 1, 1],
            // Test memory only.
            tables_read: Box::leak(Box::new([read])),
            view_heap: None,
        }
    }

    /// A writable record of `elements` 32-byte elements at `at`.
    fn record(at: u64, elements: u32) -> [u8; 32] {
        let desc = unordered_desc(0, 0, elements, 32, 0);
        BufferView::unordered(at, u64::from(elements) * 32, &desc)
            .unwrap()
            .descriptor()
    }

    #[test]
    fn a_dispatch_takes_its_buffers_only_from_the_slots_its_rows_name() {
        let target = record(BUFFER_AT, 0x400);
        let neighbour = record(BUFFER_AT + 0x10_0000, 4);
        let dispatch = read_dispatch(&[target, neighbour]);
        let buffers = dispatch_buffers(&[(0, 0)], &[], &dispatch).unwrap();
        assert_eq!(buffers.len(), 1);
        assert_eq!((buffers[0].parameter, buffers[0].slot), (0, 0));
        assert_eq!(
            (buffers[0].view.address, buffers[0].view.writable),
            (BUFFER_AT, true)
        );
        // Both, when both are named; none when none is.
        assert_eq!(
            dispatch_buffers(&[(0, 0), (0, 1)], &[], &dispatch)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(dispatch_buffers(&[], &[], &dispatch).unwrap(), []);
    }

    /// A dispatch binding the table at [`TABLE_AT`], read as `slots`
    /// descriptors, each zeros but those of `records` (slot and bytes).
    fn read_slots(slots: usize, records: &[(usize, [u8; 32])]) -> ComputeDispatch<'static> {
        let mut descriptors = vec![[0u8; 32]; slots];
        for &(slot, record) in records {
            descriptors[slot] = record;
        }
        let bytes: Vec<u8> = descriptors.concat();
        let mut dispatch = read_dispatch(&[]);
        let read = TableRead::of(0, TABLE_AT, Some(&bytes), &WriteTargets::new(), false);
        dispatch.tables_read = Box::leak(Box::new([read]));
        dispatch
    }

    #[test]
    fn every_named_slot_gives_its_buffer_past_the_first_eight_too() {
        let named = [8, 21, 185].map(|slot| (slot, record(BUFFER_AT + slot as u64 * 0x1000, 4)));
        let dispatch = read_slots(197, &named);
        let slots = named.map(|(slot, _)| (0, slot as u16));
        let buffers = dispatch_buffers(&slots, &[], &dispatch).unwrap();
        let found: Vec<_> = buffers.iter().map(|b| (b.slot, b.view.address)).collect();
        assert_eq!(
            found,
            [8u16, 21, 185].map(|slot| (slot, BUFFER_AT + u64::from(slot) * 0x1000))
        );
        assert!(buffers.iter().all(|b| !b.title_written));
        // A named slot past the bytes read is refused by its slot.
        let prefix = read_slots(100, &named[..2]);
        let refusal = dispatch_buffers(&slots, &[], &prefix).unwrap_err();
        assert_eq!((refusal.slot, refusal.raw), (185, None));
        // One the program reads no buffer from is passed over there, its
        // table read; with its table not read at all it is still refused.
        let passed = dispatch_buffers(&slots, &[(0, 185)], &prefix).unwrap();
        assert_eq!(passed.iter().map(|b| b.slot).collect::<Vec<_>>(), [8, 21]);
        let unread = dispatch_buffers(&[(1, 185)], &[(1, 185)], &prefix).unwrap_err();
        assert_eq!((unread.parameter, unread.raw), (1, None));
    }

    /// A V# the title wrote itself: `bytes` at `base`, raw dwords.
    fn title_v_sharp(base: u64, bytes: u32) -> [u8; 32] {
        let words = [
            base as u32,
            (base >> 32) as u32,
            bytes,
            anaconda_wave::memory::RAW_BOUNDED,
        ];
        let mut descriptor = [0u8; 32];
        for (n, word) in words.iter().enumerate() {
            descriptor[4 * n..4 * n + 4].copy_from_slice(&word.to_le_bytes());
        }
        descriptor
    }

    #[test]
    fn a_title_written_v_sharp_with_a_bound_is_the_buffer_of_its_bytes() {
        let title = title_v_sharp(BUFFER_AT + 0x40, 0x2c);
        let dispatch = read_slots(10, &[(8, title)]);
        let buffers = dispatch_buffers(&[(0, 8)], &[], &dispatch).unwrap();
        let [buffer] = buffers.as_slice() else {
            panic!("{buffers:?}");
        };
        assert!(buffer.title_written);
        assert_eq!(
            (buffer.view.address, buffer.view.bytes()),
            (BUFFER_AT + 0x40, 0x2c)
        );
        // A bound of 0, as a handle number decodes: a buffer of no bytes
        // (step 40), passed over with no region.
        let handle = read_slots(10, &[(8, title_v_sharp(0x98, 0))]);
        assert_eq!(dispatch_buffers(&[(0, 8)], &[], &handle).unwrap(), []);
        // An image's descriptor, under the first eight slots or past them:
        // passed over with no region.
        let mut image = [0u8; 32];
        image[12..16].copy_from_slice(&(2u32 << 30).to_le_bytes());
        for slot in [7, 8] {
            let dispatch = read_slots(10, &[(slot, image)]);
            let named = [(0, slot as u16)];
            assert_eq!(dispatch_buffers(&named, &[], &dispatch).unwrap(), []);
        }
        // Named last by a creation the host did not serve: refused.
        let mut targets = WriteTargets::new();
        targets.view_created(TABLE_AT + 8 * 32, false);
        let mut bytes = vec![0u8; 10 * 32];
        bytes[8 * 32..9 * 32].copy_from_slice(&title);
        let read = TableRead::of(0, TABLE_AT, Some(&bytes), &targets, false);
        let mut unserved = read_dispatch(&[]);
        unserved.tables_read = Box::leak(Box::new([read]));
        let refusal = dispatch_buffers(&[(0, 8)], &[], &unserved).unwrap_err();
        assert_eq!(refusal.slot, 8);
    }

    #[test]
    fn a_named_slot_with_no_host_record_is_refused_with_its_dwords() {
        let target = record(BUFFER_AT, 0x400);
        // A free-list link whose dwords read as a V# of records is the
        // title-written buffer of those bytes, as the console's wave reads
        // it (step 41); the host record beside it is still taken.
        let mut link = [0u8; 32];
        link[0] = 0x63;
        link[8] = 0x10;
        let dispatch = read_dispatch(&[link, target]);
        let buffers = dispatch_buffers(&[(0, 0), (0, 1)], &[], &dispatch).unwrap();
        assert!(buffers[0].title_written && !buffers[1].title_written);
        assert_eq!(
            (buffers[0].view.address, buffers[0].view.bytes()),
            (0x63, 0x10)
        );
        // Dwords that are no buffer descriptor, swizzled or typed as an
        // image's: no buffer, so passed over; refused by name when a
        // creation the host did not serve left them.
        for (dword, bit) in [(1, 31), (3, 30)] {
            let mut not_buffer = [0u8; 32];
            not_buffer[dword * 4..][..4].copy_from_slice(&(1u32 << bit).to_le_bytes());
            let slots = [not_buffer, target];
            let buffers = dispatch_buffers(&[(0, 0)], &[], &read_dispatch(&slots));
            assert_eq!(buffers.unwrap(), [], "{dword}");
            let unserved = unserved_dispatch(&slots, 0);
            assert!(dispatch_buffers(&[(0, 0)], &[], &unserved).is_err());
        }
        let mut image = link;
        image[12..16].copy_from_slice(&(1u32 << 30).to_le_bytes());
        let unserved = unserved_dispatch(&[image, target], 0);
        let refusal = dispatch_buffers(&[(0, 0), (0, 1)], &[], &unserved).unwrap_err();
        assert_eq!((refusal.parameter, refusal.slot), (0, 0));
        assert_eq!(
            refusal.to_string(),
            "root table 0 slot 0 holds no view the host made: [00000063, 00000000, 00000010, \
             40000000, 00000000, 00000000, 00000000, 00000000]"
        );
        // A table not read, or read at another handle, or another parameter.
        let mut unread = read_dispatch(&[target]);
        unread.tables_read = &[];
        let refusal = dispatch_buffers(&[(0, 0)], &[], &unread).unwrap_err();
        assert_eq!(refusal.raw, None);
        assert!(refusal
            .to_string()
            .ends_with("its table was not read at the execute"));
        let mut moved = read_dispatch(&[target]);
        moved.tables.insert(0, TABLE_AT + 0x100);
        assert!(dispatch_buffers(&[(0, 0)], &[], &moved).is_err());
        assert!(dispatch_buffers(&[(1, 0)], &[], &read_dispatch(&[target])).is_err());
    }

    #[test]
    fn a_named_slot_of_zeros_is_a_buffer_of_no_bytes_unless_an_unserved_creation_named_it() {
        let target = record(BUFFER_AT, 0x400);
        // Zeros read through give 0 and drop every store: no buffer, no
        // region, nothing refused; the host record beside them still taken.
        let zeros = read_dispatch(&[[0; 32], target]);
        let buffers = dispatch_buffers(&[(0, 0), (0, 1)], &[], &zeros).unwrap();
        assert_eq!(buffers.len(), 1);
        assert_eq!((buffers[0].slot, buffers[0].view.address), (1, BUFFER_AT));
        assert_eq!(dispatch_buffers(&[(0, 0)], &[], &zeros).unwrap(), []);
        // Zeros an unserved unordered-access view creation left: the
        // title's GPU writes a buffer there the zeros do not name.
        let mut targets = WriteTargets::new();
        targets.view_created(TABLE_AT, false);
        let mut bytes = vec![0u8; TABLE_READ_BYTES as usize];
        bytes[32..64].copy_from_slice(&target);
        let read = TableRead::of(0, TABLE_AT, Some(&bytes), &targets, false);
        let mut unserved = read_dispatch(&[]);
        unserved.tables_read = Box::leak(Box::new([read]));
        let refusal = dispatch_buffers(&[(0, 0)], &[], &unserved).unwrap_err();
        assert_eq!((refusal.slot, refusal.raw), (0, Some([0; 8])));
        assert_eq!(
            dispatch_buffers(&[(0, 1)], &[], &unserved).unwrap().len(),
            1
        );
        // So are zeros an unserved buffer or shader-resource view creation
        // left: the title's GPU reads a buffer there. Served since, the
        // zeros the title then leaves are a null buffer again.
        let mut targets = WriteTargets::new();
        targets.read_view_created(TABLE_AT, false);
        let unserved_read = |targets: &WriteTargets| {
            let mut dispatch = read_dispatch(&[]);
            let read = TableRead::of(0, TABLE_AT, Some(&bytes), targets, false);
            dispatch.tables_read = Box::leak(Box::new([read]));
            dispatch
        };
        let refusal = dispatch_buffers(&[(0, 0)], &[], &unserved_read(&targets)).unwrap_err();
        assert_eq!((refusal.slot, refusal.raw), (0, Some([0; 8])));
        targets.read_view_created(TABLE_AT, true);
        assert_eq!(
            dispatch_buffers(&[(0, 0)], &[], &unserved_read(&targets)).unwrap(),
            []
        );
    }

    #[test]
    fn a_named_slot_of_no_records_is_a_buffer_of_no_bytes_whatever_its_base() {
        // As a link with a base and no records leaves it: read as a V#,
        // base 0x124, stride 0, num_records 0, OOB_SELECT 0, so every load
        // through it reads 0 and every store is dropped. So with a stride,
        // OOB_SELECT 3 or 2, or nonzero dwords past the V#'s four.
        let target = record(BUFFER_AT, 0x400);
        let no_records = |words: [u32; 4], tail: u32| {
            let mut slot = [0u8; 32];
            for (at, word) in words.into_iter().enumerate() {
                slot[at * 4..][..4].copy_from_slice(&word.to_le_bytes());
            }
            slot[28..].copy_from_slice(&tail.to_le_bytes());
            slot
        };
        let oob_select = |mode: u32| mode << anaconda_wave::memory::OOB_SELECT_SHIFT;
        let stride = 0x10 << anaconda_wave::memory::STRIDE_SHIFT;
        for (words, tail) in [
            ([0x124, 0, 0, 0], 0),
            ([0x124, 0, 0, 0], 0x63),
            ([0x124, stride, 0, 0], 0),
            ([0x124, 0, 0, oob_select(3)], 0),
            ([0x124, stride, 0, oob_select(2)], 0),
        ] {
            let dispatch = read_dispatch(&[no_records(words, tail), target]);
            let buffers = dispatch_buffers(&[(0, 0), (0, 1)], &[], &dispatch).unwrap();
            assert_eq!(buffers.len(), 1, "{words:x?}");
            assert_eq!((buffers[0].slot, buffers[0].view.address), (1, BUFFER_AT));
        }
        // So is a slot of a view of no resource the host made, a buffer's or
        // a texture's (step 122).
        for null in [NullView::Buffer, NullView::Image(Shape::Volume)] {
            let dispatch = read_dispatch(&[null.descriptor(), target]);
            let buffers = dispatch_buffers(&[(0, 0), (0, 1)], &[], &dispatch).unwrap();
            assert_eq!(buffers.len(), 1, "{null:?}");
            assert_eq!((buffers[0].slot, buffers[0].view.address), (1, BUFFER_AT));
            let unserved = unserved_dispatch(&[null.descriptor()], 0);
            assert!(dispatch_buffers(&[(0, 0)], &[], &unserved).is_err());
        }
        // With a record it is a title-written buffer of that record
        // (step 41), which needs its region.
        let one = read_dispatch(&[no_records([0x124, 0, 1, 0], 0)]);
        let buffers = dispatch_buffers(&[(0, 0)], &[], &one).unwrap();
        assert!(buffers[0].title_written);
        assert_eq!(
            (buffers[0].view.address, buffers[0].view.bytes()),
            (0x124, 1)
        );
        // Left by a view creation the host did not serve: refused, as
        // zeros are, for the title's GPU reads a buffer there.
        let mut bytes = vec![0u8; TABLE_READ_BYTES as usize];
        bytes[..32].copy_from_slice(&no_records([0x124, 0, 0, 0], 0));
        for unordered in [true, false] {
            let mut targets = WriteTargets::new();
            if unordered {
                targets.view_created(TABLE_AT, false);
            } else {
                targets.read_view_created(TABLE_AT, false);
            }
            let mut unserved = read_dispatch(&[]);
            let read = TableRead::of(0, TABLE_AT, Some(&bytes), &targets, false);
            unserved.tables_read = Box::leak(Box::new([read]));
            let refusal = dispatch_buffers(&[(0, 0)], &[], &unserved).unwrap_err();
            assert_eq!(refusal.raw.unwrap()[0], 0x124, "{unordered}");
        }
    }

    /// A dispatch of a table holding `records`, `slot` of it last named by a
    /// view creation the host did not serve.
    fn unserved_dispatch(records: &[[u8; 32]], slot: u64) -> ComputeDispatch<'static> {
        let mut targets = WriteTargets::new();
        targets.view_created(TABLE_AT + slot * 32, false);
        let mut bytes = records.concat();
        bytes.resize(TABLE_READ_BYTES as usize, 0);
        let read = TableRead::of(0, TABLE_AT, Some(&bytes), &targets, false);
        let mut dispatch = read_dispatch(&[]);
        dispatch.tables_read = Box::leak(Box::new([read]));
        dispatch
    }

    /// An image's descriptor (a T#) of a one-texel texture: what a slot an
    /// image instruction reads holds.
    fn image_descriptor() -> [u8; 32] {
        use super::super::shader_view::fixture::texture_view_desc;
        use super::super::shader_view::{TextureView, R8G8B8A8_UNORM};
        use super::super::target::fixture::texture_desc;
        const RESOURCE: u64 = 0x7000_2000;
        const IMAGE_AT: u64 = 0x4_0000_0000;
        let view = texture_view_desc(R8G8B8A8_UNORM);
        let desc = texture_desc(R8G8B8A8_UNORM, 1, 1);
        TextureView::checked(RESOURCE, IMAGE_AT, &view, &desc)
            .unwrap()
            .descriptor()
    }

    #[test]
    fn a_named_slot_holding_an_image_is_passed_over_unless_its_creation_was_not_served() {
        let image = image_descriptor();
        let target = record(BUFFER_AT, 0x400);
        let named = [(0, 0), (0, 1)];
        // Passed over, surveyed or not, the buffer beside it still taken.
        let served = read_dispatch(&[target, image]);
        for non_buffer in [&[][..], &[(0, 1)]] {
            let buffers = dispatch_buffers(&named, non_buffer, &served).unwrap();
            assert_eq!(buffers.len(), 1);
            assert_eq!((buffers[0].slot, buffers[0].view.address), (0, BUFFER_AT));
        }
        // Left by a creation not served, the slot's bytes are not what the
        // title's GPU uses: passed only when read as no buffer.
        let dispatch = unserved_dispatch(&[target, image], 1);
        let buffers = dispatch_buffers(&named, &[(0, 1)], &dispatch).unwrap();
        assert_eq!(buffers.len(), 1);
        let refusal = dispatch_buffers(&named, &[], &dispatch).unwrap_err();
        assert_eq!((refusal.parameter, refusal.slot), (0, 1));
        // The other slot is still checked.
        assert_eq!(
            dispatch_buffers(&named, &[(0, 0)], &dispatch)
                .unwrap_err()
                .slot,
            1
        );
        // A buffer view in a slot read as no buffer is passed over too: no
        // region is opened for memory the program reads no buffer from.
        let two = read_dispatch(&[target, target]);
        assert_eq!(dispatch_buffers(&named, &named, &two).unwrap(), []);
        let buffers = dispatch_buffers(&named, &[(0, 1)], &two).unwrap();
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].slot, 0);
        // A table not read is refused whatever the slot holds.
        let mut unread = read_dispatch(&[target, image]);
        unread.tables_read = &[];
        assert!(dispatch_buffers(&[(0, 1)], &[(0, 1)], &unread).is_err());
    }

    #[test]
    fn the_non_buffer_slots_are_surveyed_only_when_a_dispatch_is_refused_without_them() {
        use std::cell::Cell;
        let image = image_descriptor();
        let target = record(BUFFER_AT, 0x400);
        let named = [(0, 0), (0, 1)];
        let surveys = Cell::new(0);
        let lazily = |dispatch: &ComputeDispatch<'_>, survey: &'static [(u8, u16)]| {
            with_non_buffer_slots(
                None,
                || {
                    surveys.set(surveys.get() + 1);
                    survey
                },
                |refusal: &DescriptorRefusal| refusal.raw.is_some(),
                |non_buffer| dispatch_buffers(&named, non_buffer, dispatch),
            )
        };
        // Every named slot a buffer's: no survey.
        let buffers = lazily(&read_dispatch(&[target, target]), &[(0, 1)]).unwrap();
        assert_eq!((buffers.len(), surveys.get()), (2, 0));
        // Nor for an image's.
        assert!(lazily(&read_dispatch(&[target, image]), &[]).is_ok());
        assert_eq!(surveys.get(), 0);
        // A creation not served in a slot read as no buffer: surveyed, then
        // passed over.
        let images = unserved_dispatch(&[target, image], 1);
        let buffers = lazily(&images, &[(0, 1)]).unwrap();
        assert_eq!((buffers.len(), buffers[0].slot, surveys.get()), (1, 0, 1));
        // Surveyed to name no slot: refused as without it.
        let refusal = lazily(&images, &[]).unwrap_err();
        assert_eq!((refusal.slot, surveys.get()), (1, 2));
        // A refusal the slots cannot lift (a table not read): no survey.
        let mut unread = read_dispatch(&[target, image]);
        unread.tables_read = &[];
        assert!(lazily(&unread, &[(0, 1)]).is_err());
        assert_eq!(surveys.get(), 2);
        // Once known, the slots are passed at once and no survey is made.
        let known = with_non_buffer_slots(
            Some(&[(0, 1)]),
            || unreachable!("surveyed again"),
            |_: &DescriptorRefusal| true,
            |non_buffer| dispatch_buffers(&named, non_buffer, &images),
        );
        assert_eq!(known.unwrap().len(), 1);
    }

    /// Made-up regions as `(base, bytes)`, far apart: the table's, then
    /// three more.
    const REGIONS: [(u64, u64); 4] = [
        (0x1_0000_0000, 0x1000),
        (0x2_0000_0000, 0x1000),
        (0x3_0000_0000, 0x1000),
        (0x4_0000_0000, 0x1000),
    ];
    /// The most regions the tests give a dispatch.
    const MOST: usize = 3;

    /// The buffer at `slot` of table 0: four 32-byte elements at `at`.
    fn slot_buffer(slot: u16, at: u64) -> SlotBuffer {
        SlotBuffer {
            parameter: 0,
            slot,
            view: BufferView::from_descriptor(&record(at, 4)).unwrap(),
            title_written: false,
        }
    }

    /// The made-up region that holds `address`, or why none is opened.
    fn open(address: u64) -> Result<(u64, u64), String> {
        REGIONS
            .into_iter()
            .find(|&(base, bytes)| (base..base + bytes).contains(&address))
            .ok_or_else(|| format!("no region holds {address:#x}"))
    }

    /// The first region alone, the table's, as [`dispatch_regions`]
    /// takes it.
    fn table_given(region: (u64, u64)) -> Vec<GivenRegion<(u64, u64)>> {
        vec![GivenRegion {
            region,
            opened_for: OpenedFor::Table,
        }]
    }

    fn regions(buffers: &[SlotBuffer]) -> RegionsResult {
        dispatch_regions(table_given(REGIONS[0]), buffers, MOST, open, span)
    }
    type RegionsResult = Result<Vec<GivenRegion<(u64, u64)>>, RegionsRefusal<(u64, u64), String>>;

    #[test]
    fn a_dispatch_is_given_a_region_for_each_buffer_the_others_do_not_hold() {
        let in_table = slot_buffer(0, REGIONS[0].0 + 0x100);
        let second = slot_buffer(1, REGIONS[1].0);
        let third = slot_buffer(2, REGIONS[2].0 + 0x200);
        let again = slot_buffer(3, REGIONS[1].0 + 0x400);
        let given = regions(&[in_table, second, third, again]).unwrap();
        let said: Vec<_> = given.iter().map(|g| (g.region, g.opened_for)).collect();
        assert_eq!(
            said,
            [
                (REGIONS[0], OpenedFor::Table),
                (REGIONS[1], OpenedFor::Buffer(second)),
                (REGIONS[2], OpenedFor::Buffer(third)),
            ],
            "a buffer in a region given opens none"
        );
        assert_eq!(regions(&[]).unwrap().len(), 1, "the table's alone");
    }

    #[test]
    fn a_shader_view_of_a_buffer_gives_its_slot_a_region_and_no_write() {
        // An 8-bit typed view and a structured one, as their creation by
        // device method 18 leaves them (§12.4 step 118).
        let view = |at, format, stride| {
            let desc = shader_resource_desc(format, 0, 0x10, stride, 0);
            BufferView::shader_resource(at, 0x1000, &desc).unwrap()
        };
        let views = [view(REGIONS[1].0, 62, 0), view(REGIONS[2].0, 0, 16)];
        let records = views.map(|view| view.descriptor());
        let slots = [(0, 0), (0, 1)];
        let wanted = [0, 1].map(|n| SlotBuffer {
            parameter: 0,
            slot: n,
            view: views[usize::from(n)],
            title_written: false,
        });
        let dispatch = read_dispatch(&records);
        let buffers = dispatch_buffers(&slots, &[], &dispatch).unwrap();
        assert_eq!(buffers, wanted);
        assert!(buffers.iter().all(|buffer| !buffer.view.writable));
        let given = regions(&buffers).unwrap();
        let given: Vec<_> = given.iter().map(|g| (g.region, g.opened_for)).collect();
        let [typed, structured] = wanted.map(OpenedFor::Buffer);
        assert_eq!(
            given,
            [
                (REGIONS[0], OpenedFor::Table),
                (REGIONS[1], typed),
                (REGIONS[2], structured)
            ]
        );
        // None is a view the title's GPU may write through.
        assert_eq!(dispatch.tables_read[0].writable_views().count(), 0);
        // The slots a wide draw's stages name give the same buffers.
        let read = |_, _| {
            let dwords = records.concat();
            let dwords = dwords
                .chunks(4)
                .map(|d| u32::from_le_bytes(d.try_into().unwrap()));
            Ok::<_, String>(dwords.collect())
        };
        let tables = [table_at(0, TABLE_AT)];
        let drawn = table_buffers(&[slots.to_vec(), Vec::new()], &tables, read).unwrap();
        assert_eq!(drawn, wanted);
    }

    #[test]
    fn a_buffer_past_the_most_regions_is_refused_by_its_slot() {
        let buffers: Vec<_> = (1..=3)
            .map(|n| slot_buffer(n, REGIONS[n as usize].0))
            .collect();
        match regions(&buffers) {
            Err(RegionsRefusal::PastMost { buffer, regions }) => {
                assert_eq!(buffer, buffers[2], "the fourth region's buffer");
                assert_eq!(regions, REGIONS[..MOST]);
            }
            other => panic!("{other:?}"),
        }
        // One fewer region allowed refuses the third.
        let fewer = dispatch_regions(table_given(REGIONS[0]), &buffers, MOST - 1, open, span);
        assert!(matches!(fewer, Err(RegionsRefusal::PastMost { buffer, .. }) if buffer.slot == 2));
    }

    /// The regions a compute program's waves are given
    /// (`anaconda_shader::COMPUTE_REGIONS`, which the d3d12 resolver passes
    /// as `most`; this crate does not depend on that one).
    const COMPUTE_MOST: usize = 8;

    /// Made-up region `n` as `(base, bytes)`, in its own 4 GiB span.
    fn far_region(n: u64) -> (u64, u64) {
        ((n + 1) << u32::BITS, 0x1000)
    }

    #[test]
    fn only_a_table_or_buffer_past_fewer_than_the_widest_regions_wants_a_wider_entry() {
        let buffer = slot_buffer(3, 0x40);
        let past = RegionsRefusal::<u8, ()>::PastMost {
            buffer,
            regions: vec![0, 1, 2],
        };
        assert!(wants_wider(&past, 3, COMPUTE_MOST));
        assert!(
            !wants_wider(&past, COMPUTE_MOST, COMPUTE_MOST),
            "the widest"
        );
        for other in [
            RegionsRefusal::Open(()),
            RegionsRefusal::Straddles {
                buffer,
                at: 0x80,
                why: (),
            },
            RegionsRefusal::BufferShadowed { buffer, region: 0 },
            RegionsRefusal::TableShadowed {
                table: table_at(1, 0x40),
                region: 0,
            },
        ] {
            assert!(!wants_wider(&other, 3, COMPUTE_MOST));
        }
        let past = RegionsRefusal::<u8, ()>::TablePastMost {
            table: table_at(2, 0x40),
            regions: vec![0, 1, 2],
        };
        assert!(wants_wider(&past, 3, COMPUTE_MOST), "a table past the most");
        assert!(!wants_wider(&past, COMPUTE_MOST, COMPUTE_MOST));
    }

    #[test]
    fn only_a_dispatch_past_the_first_regions_or_with_a_table_runs_on_a_made_wide_entry() {
        const FIRST: usize = 3;
        let entry = |given, table, made| entry_regions(given, table, made, FIRST, COMPUTE_MOST);
        for given in 1..=COMPUTE_MOST {
            let wide = if given > FIRST { COMPUTE_MOST } else { FIRST };
            assert_eq!(entry(given, false, true), wide);
            // Learned commits take no region: a dispatch of three reads
            // them in the wide entry alone.
            assert_eq!(entry(given, true, true), COMPUTE_MOST);
            // Not made: only a dispatch given at most the first is made.
            assert_eq!(entry(given, false, false), FIRST);
            assert_eq!(entry(given, true, false), FIRST);
        }
    }

    #[test]
    fn a_dispatch_is_given_up_to_eight_regions_and_a_ninth_is_refused() {
        let open = |address: u64| Ok::<_, String>(far_region((address >> u32::BITS) - 1));
        let buffers: Vec<_> = (1..COMPUTE_MOST as u16)
            .map(|n| slot_buffer(n, far_region(u64::from(n)).0 + 0x100))
            .collect();
        // The table's region and one a buffer, each count from four to eight.
        for count in 4..=COMPUTE_MOST {
            let given = dispatch_regions(
                table_given(far_region(0)),
                &buffers[..count - 1],
                COMPUTE_MOST,
                open,
                span,
            )
            .unwrap();
            let regions: Vec<_> = given.iter().map(|g| g.region).collect();
            let want: Vec<_> = (0..count as u64).map(far_region).collect();
            assert_eq!(regions, want, "{count} regions, in order");
            assert_eq!(
                given[count - 1].opened_for,
                OpenedFor::Buffer(buffers[count - 2])
            );
        }
        // A ninth region is past the most: refused naming its buffer.
        let ninth = slot_buffer(COMPUTE_MOST as u16, far_region(COMPUTE_MOST as u64).0);
        let all: Vec<_> = buffers.iter().copied().chain([ninth]).collect();
        match dispatch_regions(table_given(far_region(0)), &all, COMPUTE_MOST, open, span) {
            Err(RegionsRefusal::PastMost { buffer, regions }) => {
                assert_eq!(buffer, ninth);
                let want: Vec<_> = (0..COMPUTE_MOST as u64).map(far_region).collect();
                assert_eq!(regions, want);
            }
            other => panic!("{other:?}"),
        }
        // A ninth buffer that an earlier region holds opens none.
        let held = slot_buffer(COMPUTE_MOST as u16, far_region(7).0 + 0x200);
        let all: Vec<_> = buffers.iter().copied().chain([held]).collect();
        let given = dispatch_regions(table_given(far_region(0)), &all, COMPUTE_MOST, open, span);
        assert_eq!(given.map(|g| g.len()), Ok(COMPUTE_MOST));
    }

    #[test]
    fn the_regions_wanted_count_each_commit_once_and_name_every_buffer() {
        let region_of = |at| open(at).ok();
        let at = |n: usize, offset: u64| REGIONS[n].0 + offset;
        let wanted = [
            (WantedFor::Table(0), at(0, 0x100), 0x20),
            (WantedFor::Table(1), at(1, 0), 0x20),
            (WantedFor::ViewHeap, 0x9_0000_0000, TABLE_READ_BYTES),
            (WantedFor::Slot(1, 8), at(1, 0x200), 4),
            (WantedFor::Slot(0, 9), at(2, 0), 4),
            (WantedFor::Slot(0, 24), at(3, 0), 4),
            // Runs past its commit's end.
            (WantedFor::Slot(0, 25), at(3, 0x40), REGIONS[3].1),
        ];
        let regions = regions_wanted(&wanted, region_of);
        let commits: Vec<_> = regions.iter().map(|r| r.commit).collect();
        // Four commits, each once, past the three dispatch_regions gives.
        assert_eq!(
            commits,
            [
                Some(REGIONS[0]),
                Some(REGIONS[1]),
                Some(REGIONS[2]),
                Some(REGIONS[3]),
                None
            ]
        );
        let first = |n: usize| (wanted[n].0, wanted[n].1);
        assert_eq!(
            regions[1].wanted,
            [first(1), first(3)],
            "a buffer in table 1's commit"
        );
        assert_eq!(regions[3].wanted, [first(5), first(6)]);
        assert_eq!(regions[3].straddling, [WantedFor::Slot(0, 25)]);
        assert!(regions[..3].iter().all(|r| r.straddling.is_empty()));
        assert_eq!(regions[4].wanted, [first(2)], "the heap in none");
        // dispatch_regions stops at the first buffer past its most.
        let buffers: Vec<_> = (1..=3u16)
            .map(|n| slot_buffer(n, REGIONS[usize::from(n)].0))
            .collect();
        let refused = dispatch_regions(table_given(REGIONS[0]), &buffers, MOST, open, span);
        assert!(matches!(refused, Err(RegionsRefusal::PastMost { .. })));
        let line = regions_wanted_line(&regions);
        assert!(
            line.starts_with("regions wanted 4: 0x100000000+0x1000 [table 0 at 0x100000100]; "),
            "{line}"
        );
        assert!(
            line.contains("table 0 slot 25 at 0x400000040 straddles]"),
            "{line}"
        );
        assert!(
            line.ends_with("; in no held commit [view heap at 0x900000000]"),
            "{line}"
        );
        assert_eq!(
            regions_wanted_line(&regions_wanted(&[], region_of)),
            "regions wanted 0: "
        );
    }

    #[test]
    fn a_dispatch_wants_its_named_tables_its_heap_and_each_named_buffer() {
        let table = |first, parameter| Source {
            first,
            kind: SourceKind::Table { parameter },
        };
        let map = StageMap {
            user_sgprs: 8,
            sources: vec![
                table(4, 0),
                table(5, 1),
                Source {
                    first: 6,
                    kind: SourceKind::ViewHeap,
                },
            ],
        };
        let title = title_v_sharp(BUFFER_AT + 0x1000, 0x40);
        let mut dispatch = read_slots(
            10,
            &[(1, record(BUFFER_AT, 4)), (2, [0x63; 32]), (9, title)],
        );
        dispatch.view_heap = Some(ViewHeap {
            start: 0x7000_0000,
            bytes: 0x20_0000,
        });
        let slots = [(0, 0), (0, 1), (0, 2), (0, 9), (1, 0)];
        let wanted = wanted_addresses(&map, &slots, &[(0, 9)], &dispatch);
        // Table 1 is not bound; slot 0 holds zeros, slot 2 no buffer, and
        // slot 9 is read as no buffer.
        // Table 0 spans the ten slots named, the heap all its bytes.
        assert_eq!(
            wanted,
            [
                (WantedFor::Table(0), TABLE_AT, 10 * 32),
                (WantedFor::ViewHeap, 0x7000_0000, 0x20_0000),
                (WantedFor::Slot(0, 1), BUFFER_AT, 4 * 32),
            ]
        );
        let with_title = wanted_addresses(&map, &slots, &[], &dispatch);
        assert_eq!(
            with_title.last(),
            Some(&(WantedFor::Slot(0, 9), BUFFER_AT + 0x1000, 0x40))
        );
        // The slots' line: each read with its commit, or why none.
        let in_commit = |at| (at == BUFFER_AT + 0x1000).then_some((BUFFER_AT, 0x10_0000));
        let line = named_slots_line(&[(0, 9), (0, 0), (0, 20)], &[], &dispatch, in_commit);
        let slot_9 =
            "named slots [table 0 slot 9 0x300001000+0x40 writes unchecked raw [1000 3 40 ";
        assert!(line.starts_with(slot_9), "{line}");
        let slot_0 = "0 0 0 0] in commit 0x300000000+0x100000; \
                      table 0 slot 0 0x0+0x0 writes unchecked raw [0 0 0 0 0 0 0 0] no bytes; ";
        assert!(line.contains(slot_0), "{line}");
        assert!(line.ends_with("; table 0 slot 20 not read]"), "{line}");
        // A slot read as no buffer is left out.
        let line = named_slots_line(&[(0, 9), (0, 20)], &[(0, 9)], &dispatch, in_commit);
        assert_eq!(line, "named slots [table 0 slot 20 not read]");
    }

    #[test]
    fn a_region_not_opened_or_not_holding_its_buffer_is_refused() {
        let nowhere = slot_buffer(1, 0x9_0000_0000);
        assert_eq!(
            regions(&[nowhere]),
            Err(RegionsRefusal::Open(
                "no region holds 0x900000000".to_string()
            ))
        );
        // The buffer starts in the second region and runs on into a gap:
        // refused, naming the first byte in none.
        let straddling = slot_buffer(2, REGIONS[1].0 + REGIONS[1].1 - 0x20);
        assert_eq!(
            regions(&[straddling]),
            Err(RegionsRefusal::Straddles {
                buffer: straddling,
                at: 0x2_0000_1000,
                why: "no region holds 0x200001000".to_string(),
            })
        );
    }

    #[test]
    fn a_dispatchs_buffer_through_adjacent_commits_is_given_each() {
        // What each region given is, and how many were opened.
        let given = |given, buffers: &[SlotBuffer], most| {
            let mut opened = 0;
            let open = |at| {
                opened += 1;
                open_in(&RUN, at)
            };
            let given = dispatch_regions(given, buffers, most, open, span)?;
            let said: Vec<_> = given.iter().map(|g| (g.region, g.opened_for)).collect();
            Ok::<_, RegionsRefusal<(u64, u64), String>>((said, opened))
        };
        let table = (REGIONS[0], OpenedFor::Table);
        // From inside the first commit to inside the third, for its slot.
        let buffer = title_buffer(0, 86, RUN[0].0 + 0x800, 0x3000);
        let [first, second, third] = RUN.map(|region| (region, OpenedFor::Buffer(buffer)));
        assert_eq!(
            given(table_given(REGIONS[0]), &[buffer], COMPUTE_MOST),
            Ok((vec![table, first, second, third], 3))
        );
        // One that ends where the first does takes no second.
        let whole = title_buffer(0, 86, RUN[0].0 + 0x800, 0x800);
        let (said, _) = given(table_given(REGIONS[0]), &[whole], COMPUTE_MOST).unwrap();
        assert_eq!(said.len(), 2);
        // A commit given before, as a table's or another buffer's, is not
        // opened again, wherever in the run it is.
        for (n, &region) in RUN.iter().enumerate() {
            let (said, opened) = given(table_given(region), &[buffer], COMPUTE_MOST).unwrap();
            let rest = (0..).zip([first, second, third]).filter(|&(m, _)| m != n);
            let want: Vec<_> = std::iter::once((region, OpenedFor::Table))
                .chain(rest.map(|(_, given)| given))
                .collect();
            assert_eq!((said, opened), (want, 2), "commit {n} given before");
        }
        // A later commit past the most asks for a wider entry, naming the
        // buffer and every region given.
        let past = given(table_given(REGIONS[0]), &[buffer], MOST).unwrap_err();
        assert!(wants_wider(&past, MOST, COMPUTE_MOST));
        assert_eq!(
            past,
            RegionsRefusal::PastMost {
                buffer,
                regions: vec![REGIONS[0], RUN[0], RUN[1]],
            }
        );
    }

    #[test]
    fn a_dispatchs_buffer_below_4_gib_through_adjacent_commits_is_read_at_its_own_addresses() {
        let low = [(0x4000_0000, 0x1_0000), (0x4001_0000, 0x1_0000)];
        let buffer = title_buffer(0, 1, low[0].0 + 0x8000, 0x1_0000);
        let given = |first: &[(u64, u64)]| {
            let first = first.iter().flat_map(|&region| table_given(region));
            let given = dispatch_regions(
                first.collect(),
                &[buffer],
                COMPUTE_MOST,
                |at| open_in(&low, at),
                span,
            );
            given.map(|given| given.iter().map(|g| g.region).collect::<Vec<_>>())
        };
        let clear = (0x1_1000_0000, 0x1000);
        assert_eq!(given(&[clear]), Ok(vec![clear, low[0], low[1]]));
        // Its second commit given first answers its low halves with its own
        // bytes: no misread.
        assert_eq!(given(&[low[1]]), Ok(vec![low[1], low[0]]));
        // A region that answers only its second commit's low halves, with
        // other bytes, and one after both of its commits, which never does.
        let other = (0x1_4001_0000, 0x1000);
        let region = other;
        assert_eq!(
            given(&[other]),
            Err(RegionsRefusal::BufferShadowed { buffer, region })
        );
        assert_eq!(
            given(&[low[0], low[1], other]),
            Ok(vec![low[0], low[1], other])
        );
        // Between its commits: refused for the second's.
        assert!(given(&[low[0], other]).is_err());
        // One that answers only the bytes of the second past the buffer's
        // end.
        let past = (0x1_4001_8000, 0x1000);
        assert_eq!(given(&[past]), Ok(vec![past, low[0], low[1]]));
    }

    #[test]
    fn a_dispatchs_buffer_of_no_bytes_is_given_no_region() {
        let mut empty = slot_buffer(1, 0x9_0000_0000);
        empty.view.elements = 0;
        assert_eq!(regions(&[empty]), Ok(table_given(REGIONS[0])));
    }

    type HeapResult = Result<Option<(u64, u64)>, RegionsRefusal<(u64, u64), String>>;

    /// A region as `(base, bytes)` is its own span.
    fn span(&region: &(u64, u64)) -> (u64, u64) {
        region
    }

    /// [`heap_region`] for `heap` after `before`, its region opened as
    /// `opened`, and the addresses it was opened at.
    fn heap_after(
        before: &[(u64, u64)],
        heap: ViewHeap,
        opened: (u64, u64),
    ) -> (HeapResult, Vec<u64>) {
        let mut at = Vec::new();
        let open = |address| {
            at.push(address);
            Ok(opened)
        };
        let before: Vec<_> = before.iter().flat_map(|&r| table_given(r)).collect();
        (heap_region(&before, heap, open, span), at)
    }

    /// [`heap_after`] the first region alone, as a dispatch's.
    fn heap_given(first: (u64, u64), heap: ViewHeap, opened: (u64, u64)) -> (HeapResult, Vec<u64>) {
        heap_after(&[first], heap, opened)
    }

    #[test]
    fn a_heap_that_starts_in_the_first_region_opens_nothing() {
        let first = (0x1_1000_0000, 0x1000_0000);
        let heap = ViewHeap {
            start: 0x1_1800_0000,
            bytes: 0x10_0000,
        };
        assert_eq!(heap_given(first, heap, first), (Ok(None), Vec::new()));
        // A heap that ends exactly at the region's end is held.
        let at_end = ViewHeap {
            start: first.0 + first.1 - 0x100,
            bytes: 0x100,
        };
        assert_eq!(heap_given(first, at_end, first).0, Ok(None));
        // One that runs on past its end: the rest lies in the commits
        // after it, given or not.
        let past_end = ViewHeap {
            bytes: 0x1000,
            ..at_end
        };
        assert_eq!(heap_given(first, past_end, first), (Ok(None), Vec::new()));
    }

    #[test]
    fn a_heap_in_its_own_commit_is_given_that_region_whatever_its_span() {
        let first = (0x1_1000_0000, 0x1000_0000);
        let heap = ViewHeap {
            start: 0x2_4000_0000,
            bytes: 0x10_0000,
        };
        let own = (heap.start, 0x100_0000);
        assert_eq!(
            heap_given(first, heap, own),
            (Ok(Some(own)), vec![heap.start])
        );
        // A commit shorter than the heap's span: given, as a title's heap
        // may hold its table rings in the commits after its own.
        let short = (heap.start, heap.bytes - 1);
        assert_eq!(heap_given(first, heap, short).0, Ok(Some(short)));
        let why = "not held".to_string();
        let refused = heap_region(&table_given(first), heap, |_| Err(why.clone()), span);
        assert_eq!(refused, Err(RegionsRefusal::HeapNotOpened { heap, why }));
    }

    #[test]
    fn a_heap_whose_low_half_lands_in_the_first_region_is_shadowed() {
        let heap = ViewHeap {
            start: 0x2_1000_0000,
            bytes: 0x1000,
        };
        let own = (heap.start, 0x10_0000);
        // Its low half 0x10000000 widens into the first region.
        let long = (0x1_0000_0000, 0x2000_0000);
        assert_eq!(
            heap_given(long, heap, own),
            (
                Err(RegionsRefusal::Shadowed { heap, region: long }),
                Vec::new()
            ),
            "refused before anything is opened"
        );
        // A first region that ends where the heap's low half starts.
        let short = (0x1_0000_0000, 0x1000_0000);
        assert_eq!(heap_given(short, heap, own).0, Ok(Some(own)));
        // A heap of no descriptors has no bytes to land; its launch row
        // still holds its low half, and a load off it is the title's bug.
        let empty = ViewHeap { bytes: 0, ..heap };
        assert_eq!(heap_given(long, empty, own).0, Ok(Some(own)));
    }

    #[test]
    fn a_heap_that_ends_at_the_first_regions_base_is_not_shadowed() {
        // The first region 4 GiB above the heap's: a low half past the
        // heap's end would widen into it at another address.
        let first = (0x2_4100_0000, 0x200_0000);
        let heap = ViewHeap {
            start: 0x1_4000_0000,
            bytes: 0x100_0000,
        };
        let own = (heap.start, 0x200_0000);
        assert_eq!(heap_given(first, heap, own).0, Ok(Some(own)));
        // One byte more lands on the first region's base.
        let longer = ViewHeap {
            bytes: heap.bytes + 1,
            ..heap
        };
        assert_eq!(
            heap_given(first, longer, own).0,
            Err(RegionsRefusal::Shadowed {
                heap: longer,
                region: first
            })
        );
    }

    #[test]
    fn a_heap_above_4_gib_whose_low_half_crosses_4_gib_carries() {
        let first = (0x3_2000_0000, 0x1000);
        let heap = ViewHeap {
            start: 0x1_fff0_0000,
            bytes: 0x20_0000,
        };
        let own = (heap.start, 0x100_0000);
        assert_eq!(
            heap_given(first, heap, own),
            (Err(RegionsRefusal::HeapCarries { heap }), Vec::new())
        );
        // Up to the line exactly is not.
        let to_line = ViewHeap {
            bytes: 0x10_0000,
            ..heap
        };
        assert_eq!(heap_given(first, to_line, own).0, Ok(Some(own)));
        // Nor is a first region that holds it whole a way past.
        let holding = (0x1_ff00_0000, 0x200_0000);
        assert_eq!(
            heap_given(holding, heap, own).0,
            Err(RegionsRefusal::HeapCarries { heap })
        );
        // Over 4 GiB of descriptors carries too.
        let large = ViewHeap {
            start: 0x1_0000_0000,
            bytes: 0x2_0000_0000,
        };
        assert_eq!(
            heap_given(first, large, own).0,
            Err(RegionsRefusal::HeapCarries { heap: large })
        );
    }

    #[test]
    fn a_heap_below_4_gib_that_crosses_it_is_given_its_region() {
        // The carried sum is the heap's true address there.
        let first = (0x1000, 0x1000);
        let heap = ViewHeap {
            start: 0xffff_f000,
            bytes: 0x2000,
        };
        let own = (0xffff_0000, 0x2_0000);
        assert_eq!(heap_given(first, heap, own).0, Ok(Some(own)));
        let holding = (0xffff_0000, 0x2_0000);
        assert_eq!(heap_given(holding, heap, own), (Ok(None), Vec::new()));
        // Over 4 GiB of descriptors below 4 GiB lands in any first region.
        let large = ViewHeap {
            start: 0x8000_0000,
            bytes: 0x1_0000_0000,
        };
        assert_eq!(
            heap_given(first, large, own).0,
            Err(RegionsRefusal::Shadowed {
                heap: large,
                region: first
            })
        );
    }

    #[test]
    fn a_heap_whose_span_holds_the_first_region_is_not_shadowed() {
        // A title's heap holding its table rings in the commits after its
        // own: the first region (a table's commit) lies inside the heap's
        // span, so a low half widened into it reads its own bytes.
        let heap = ViewHeap {
            start: 0x1_2c6f_0000,
            bytes: 0x260_0000,
        };
        let first = (0x1_2d1f_0000, 0x1b0_0000);
        let own = (heap.start, 0xa0_0000);
        assert_eq!(
            heap_given(first, heap, own),
            (Ok(Some(own)), vec![heap.start])
        );
        // The same region 4 GiB higher reads other bytes: shadowed.
        let above = (first.0 + LOW_HALF_SPAN, first.1);
        assert_eq!(
            heap_given(above, heap, own).0,
            Err(RegionsRefusal::Shadowed {
                heap,
                region: above
            })
        );
    }

    #[test]
    fn a_draws_heap_is_checked_against_its_root_views_region_and_its_tables() {
        let heap = ViewHeap {
            start: 0x2_1000_0000,
            bytes: 0x20_0000,
        };
        let own = (heap.start, 0x10_0000);
        let apart = (0x1_7000_0000, 0x1000);
        // 4 GiB below the heap, and the commit that truly holds its start.
        let alias = (0x1_1000_0000, 0x1000);
        let holding = (heap.start - 0x1000, 0x10_0000);
        let shadowed = |region| {
            let refused = Err(RegionsRefusal::Shadowed { heap, region });
            (refused, Vec::new())
        };
        let given = |before: [(u64, u64); 2]| heap_after(&before, heap, own);
        assert_eq!(given([apart, alias]), shadowed(alias));
        assert_eq!(given([apart, holding]), (Ok(None), Vec::new()));
        // The table's region holds the heap's start, and the root view's,
        // tried before it, would serve bytes of it all the same.
        assert_eq!(given([alias, holding]), shadowed(alias));
        // A draw with neither: two regions of no bytes.
        let none = (0, 0);
        assert_eq!(given([none, none]), (Ok(Some(own)), vec![heap.start]));
        let carrying = ViewHeap {
            bytes: LOW_HALF_SPAN,
            ..heap
        };
        assert_eq!(
            heap_after(&[apart, holding], carrying, own).0,
            Err(RegionsRefusal::HeapCarries { heap: carrying })
        );
    }

    #[test]
    fn a_low_span_misreads_only_where_it_widens_to_another_address() {
        let gib4 = LOW_HALF_SPAN;
        // Truly inside the region: its own bytes.
        assert!(!low_span_misreads(0x1_1000, 0x100, 0x1_0000, 0x10_0000));
        // The region 4 GiB lower or higher: another address.
        assert!(low_span_misreads(
            gib4 + 0x1_1000,
            0x100,
            0x1_0000,
            0x10_0000
        ));
        assert!(low_span_misreads(
            0x1_1000,
            0x100,
            gib4 + 0x1_0000,
            0x10_0000
        ));
        // Ending at the copy's base, or starting at its end: misses it.
        assert!(!low_span_misreads(gib4, 0x1_0000, 0x1_0000, 0x10_0000));
        assert!(!low_span_misreads(
            gib4 + 0x11_0000,
            0x10,
            0x1_0000,
            0x10_0000
        ));
        assert!(low_span_misreads(gib4, 0x1_0001, 0x1_0000, 0x10_0000));
        // A span that holds the region and runs on into the next window.
        assert!(!low_span_misreads(0x8000, 0x20_0000, 0x1_0000, 0x10_0000));
        assert!(low_span_misreads(
            0x8000,
            gib4 + 0x2_0000,
            0x1_0000,
            0x10_0000
        ));
        // No bytes, or no region, misread nothing.
        assert!(!low_span_misreads(gib4 + 0x1_1000, 0, 0x1_0000, 0x10_0000));
        assert!(!low_span_misreads(gib4 + 0x1_1000, 0x100, 0x1_0000, 0));
    }

    /// The table of root parameter `parameter` at `address`, two slots
    /// named.
    fn table_at(parameter: u8, address: u64) -> NamedTable {
        NamedTable {
            parameter,
            address,
            bytes: 2 * DESCRIPTOR_BYTES as u64,
        }
    }

    /// Made-up commits, no two of them alike in their low halves.
    const APART: [(u64, u64); 4] = [
        (0x1_0000_0000, 0x1000),
        (0x2_1000_0000, 0x1000),
        (0x3_2000_0000, 0x1000),
        (0x4_3000_0000, 0x1000),
    ];

    /// The one of `commits` that holds `address`, or why none is opened.
    fn open_in(commits: &[(u64, u64)], address: u64) -> Result<(u64, u64), String> {
        let held = commits.iter().find(|&&c| region_holds(c, address, 1));
        held.copied().ok_or(format!("{address:#x} not held"))
    }

    /// [`table_regions`] for `tables` after `given`, with no heap, regions
    /// opened in [`APART`].
    fn tables_given(
        given: Vec<GivenRegion<(u64, u64)>>,
        tables: &[NamedTable],
        most: usize,
    ) -> RegionsResult {
        table_regions(given, tables, None, most, |at| open_in(&APART, at), span)
    }

    #[test]
    fn the_named_tables_are_the_bound_ones_in_launch_order_as_far_as_named() {
        let row = |parameter| Source {
            first: parameter,
            kind: SourceKind::Table { parameter },
        };
        let slots = [(0, 3), (2, 0), (2, 6), (0, 1)];
        let bound = BTreeMap::from([(0, 0x1000), (1, 0x2000), (2, 0x3000)]);
        let named = |parameter, address, slots| NamedTable {
            parameter,
            address,
            bytes: slots * DESCRIPTOR_BYTES as u64,
        };
        assert_eq!(
            named_tables(&[row(2), row(9), row(0), row(1)], &slots, &bound),
            [
                named(2, 0x3000, 7),
                named(0, 0x1000, 4),
                named(1, 0x2000, 1)
            ],
            "9 is not bound, 1 has no slot named"
        );
        // The stages of a draw may hold one table in an SGPR each.
        let again = Source { first: 9, ..row(0) };
        assert_eq!(
            named_tables(&[row(0), again], &slots, &bound),
            [named(0, 0x1000, 4)],
            "once"
        );
    }

    #[test]
    fn each_table_no_region_holds_is_given_one_after_the_first_tables_and_the_heaps() {
        let mut first = table_given(APART[0]);
        first.push(GivenRegion {
            region: APART[3],
            opened_for: OpenedFor::ViewHeap,
        });
        let tables = [
            table_at(0, APART[0].0),
            table_at(1, APART[2].0 + 0x100),
            table_at(2, APART[1].0),
            table_at(3, APART[2].0 + 0x800),
        ];
        let given = tables_given(first.clone(), &tables, COMPUTE_MOST).unwrap();
        let later: Vec<_> = given[2..]
            .iter()
            .map(|g| (g.region, g.opened_for))
            .collect();
        assert_eq!(given[..2], first, "those given stay first");
        assert_eq!(
            later,
            [
                (APART[2], OpenedFor::LaterTable(1)),
                (APART[1], OpenedFor::LaterTable(2)),
            ],
            "in launch order, each commit once"
        );
    }

    #[test]
    fn a_dispatch_whose_tables_are_held_keeps_its_regions() {
        // In the first table's region, and in the heap's, all three given.
        let mut first = table_given(APART[0]);
        first.push(GivenRegion {
            region: APART[1],
            opened_for: OpenedFor::ViewHeap,
        });
        let tables = [
            table_at(0, APART[0].0),
            table_at(1, APART[0].0 + 0x200),
            table_at(2, APART[1].0 + 0x40),
        ];
        assert_eq!(tables_given(first.clone(), &tables, 2), Ok(first.clone()));
        assert_eq!(tables_given(first.clone(), &tables[..1], 2), Ok(first));
        // One that a buffer's region held gets the same two regions, the
        // table's before the buffer's.
        let table = table_at(1, APART[1].0);
        let (big, beside) = (
            slot_buffer(0, APART[2].0),
            slot_buffer(1, APART[1].0 + 0x400),
        );
        let given = tables_given(table_given(APART[0]), &[table], MOST).unwrap();
        let given =
            dispatch_regions(given, &[big, beside], MOST, |at| open_in(&APART, at), span).unwrap();
        let regions: Vec<_> = given.iter().map(|g| g.region).collect();
        assert_eq!(regions, APART[..MOST]);
    }

    #[test]
    fn a_table_past_the_most_regions_is_refused_by_its_parameter() {
        let tables: Vec<_> = (0..=3)
            .map(|n| table_at(n, APART[usize::from(n)].0))
            .collect();
        let refused = tables_given(table_given(APART[0]), &tables, MOST);
        assert_eq!(
            refused,
            Err(RegionsRefusal::TablePastMost {
                table: tables[3],
                regions: APART[..MOST].to_vec(),
            })
        );
        let wide = tables_given(table_given(APART[0]), &tables, COMPUTE_MOST);
        assert_eq!(wide.map(|g| g.len()), Ok(4));
        let nowhere = table_at(1, 0x9_0000_0000);
        assert_eq!(
            tables_given(table_given(APART[0]), &[nowhere], MOST),
            Err(RegionsRefusal::TableNotOpened {
                table: nowhere,
                why: "0x900000000 not held".to_string(),
            })
        );
    }

    #[test]
    fn a_table_whose_low_half_lands_in_an_earlier_region_is_shadowed() {
        let first = (0x1_4000_0000, 0x1000);
        let commit = (0x2_4000_0000, 0x10_0000);
        let given = |address| {
            let open = |_| Ok::<_, String>(commit);
            let table = table_at(1, address);
            let given = table_regions(table_given(first), &[table], None, MOST, open, span);
            (table, given)
        };
        // Its low half 0x40000080 widens into the first region.
        let (table, refused) = given(commit.0 + 0x80);
        let shadowed = Err(RegionsRefusal::TableShadowed {
            table,
            region: first,
        });
        assert_eq!(refused, shadowed);
        // Past the first region's window: its own.
        let (_, clear) = given(commit.0 + first.1);
        assert_eq!(clear.map(|g| g.len()), Ok(2));
        // One the first region holds is its own, whatever follows it.
        let mut both = table_given(commit);
        both.push(table_given(first)[0].clone());
        let held = table_at(1, commit.0 + 0x80);
        let kept = table_regions(both.clone(), &[held], None, 2, open, span);
        assert_eq!(kept, Ok(both));
        // Its second named slot is the first region's first bytes by their
        // low half, though its handle is not.
        let commit = (0x2_3fff_0000, 0x10_0000);
        let table = table_at(1, 0x2_4000_0000 - DESCRIPTOR_BYTES as u64);
        let open = |_| Ok::<_, String>(commit);
        let refused = table_regions(table_given(first), &[table], None, MOST, open, span);
        assert!(matches!(refused, Err(RegionsRefusal::TableShadowed { .. })));
        let one = NamedTable {
            bytes: DESCRIPTOR_BYTES as u64,
            ..table
        };
        let given = table_regions(table_given(first), &[one], None, MOST, open, span);
        assert_eq!(given.map(|g| g.len()), Ok(2), "the second slot not named");
    }

    #[test]
    fn a_tables_region_comes_before_a_buffer_commit_that_would_serve_it() {
        // A buffer commit whose low window holds the table's low half.
        let buffer_commit = (0xd_0000_0000, 0x8000_0000);
        let table_commit = (0xe_4000_0000, 0x10_0000);
        let first = table_given((0xe_9000_0000, 0x1000));
        let open = |at| open_in(&[buffer_commit, table_commit], at);
        let table = table_at(1, table_commit.0 + 0x80);
        let buffer = slot_buffer(3, buffer_commit.0 + 0x1000);
        let given = table_regions(first.clone(), &[table], None, MOST, open, span).unwrap();
        let given = dispatch_regions(given, &[buffer], MOST, open, span).unwrap();
        let opened_for: Vec<_> = given.iter().map(|g| g.opened_for).collect();
        assert_eq!(
            opened_for,
            [
                OpenedFor::Table,
                OpenedFor::LaterTable(1),
                OpenedFor::Buffer(buffer)
            ]
        );
        // With the buffer's first, the table would read the buffer's bytes.
        let given = dispatch_regions(first, &[buffer], MOST, open, span).unwrap();
        assert_eq!(
            table_regions(given, &[table], None, MOST, open, span),
            Err(RegionsRefusal::TableShadowed {
                table,
                region: buffer_commit
            })
        );
    }

    #[test]
    fn a_table_through_two_adjacent_commits_is_given_both() {
        let open = |at| open_in(&COMMITS, at);
        // One slot in the first commit, one in the next.
        let table = table_at(1, COMMITS[1].0 - DESCRIPTOR_BYTES as u64);
        let given = table_regions(table_given(REGIONS[0]), &[table], None, MOST, open, span);
        let regions: Vec<_> = given.unwrap().iter().map(|g| g.region).collect();
        assert_eq!(regions, [REGIONS[0], COMMITS[0], COMMITS[1]]);
        // Into the gap after them: refused, naming the byte.
        let table = table_at(1, COMMITS[1].0 + COMMITS[1].1 - DESCRIPTOR_BYTES as u64);
        let given = table_regions(table_given(REGIONS[0]), &[table], None, MOST, open, span);
        let why = format!("{:#x} not held", COMMITS[1].0 + COMMITS[1].1);
        assert_eq!(given, Err(RegionsRefusal::TableNotOpened { table, why }));
        // So for the first table, whose region holds its first slot only.
        let first = table_at(0, COMMITS[1].0 - DESCRIPTOR_BYTES as u64);
        let given = table_regions(table_given(COMMITS[0]), &[first], None, MOST, open, span);
        let given = given.unwrap();
        assert_eq!(given[1].region, COMMITS[1]);
        assert_eq!(given[1].opened_for, OpenedFor::LaterTable(0));
    }

    #[test]
    fn a_table_above_4_gib_whose_low_half_crosses_4_gib_carries() {
        let commit = (0x2_fff0_0000, 0x20_0000);
        let first = table_given((0x5_2000_0000, 0x1000));
        // Its second slot's sum is 0x1_0000_0000, a true address in this
        // later buffer's commit.
        let beside = (0x1_0000_0000, 0x1000);
        let open = |at| open_in(&[commit, beside], at);
        let given = |given, table| table_regions(given, &[table], None, MOST, open, span);
        let over = table_at(1, 0x3_0000_0000 - DESCRIPTOR_BYTES as u64);
        let refused = Err(RegionsRefusal::TableCarries { table: over });
        assert_eq!(given(first.clone(), over), refused);
        // So in a region given already, as the first table's is.
        assert_eq!(given(table_given(commit), over), refused);
        // Up to the line exactly does not carry.
        let to_line = table_at(1, 0x3_0000_0000 - 2 * DESCRIPTOR_BYTES as u64);
        assert_eq!(given(first.clone(), to_line).map(|g| g.len()), Ok(2));
        // Below 4 GiB the sum is the slot's true address.
        let low = (0xfff0_0000, 0x20_0000);
        let open = |at| open_in(&[low], at);
        let table = table_at(1, LOW_HALF_SPAN - DESCRIPTOR_BYTES as u64);
        let given = table_regions(first, &[table], None, MOST, open, span);
        assert_eq!(given.map(|g| g.len()), Ok(2));
    }

    #[test]
    fn a_tables_region_that_would_serve_the_heaps_later_bytes_is_refused() {
        // A heap of twice its own commit's bytes, its second half in no
        // region given.
        let heap = ViewHeap {
            start: 0x2_4000_0000,
            bytes: 0x20_0000,
        };
        let mut first = table_given((0x1_0000_0000, 0x1000));
        first.push(GivenRegion {
            region: (heap.start, 0x10_0000),
            opened_for: OpenedFor::ViewHeap,
        });
        let given = |heap, commit: (u64, u64)| {
            let open = |_| Ok::<_, String>(commit);
            let table = table_at(1, commit.0 + commit.1 - 0x40);
            table_regions(first.clone(), &[table], Some(heap), MOST, open, span)
        };
        // A commit 4 GiB above the heap's second half.
        let above = (0x3_4010_0000, 0x10_0000);
        assert_eq!(
            given(heap, above),
            Err(RegionsRefusal::Shadowed {
                heap,
                region: above
            })
        );
        // So of a table that runs on into the next, be that past the most, which
        // a wider entry would not lift, or given.
        let through = |commits: [(u64, u64); 2], most| {
            let table = table_at(1, commits[1].0 - DESCRIPTOR_BYTES as u64);
            let open = |at| open_in(&commits, at);
            let given = table_regions(first.clone(), &[table], Some(heap), most, open, span);
            given.map(|g| g.len())
        };
        let next = (above.0 + above.1, 0x10_0000);
        let region = above;
        for most in [MOST, COMPUTE_MOST] {
            let refused = Err(RegionsRefusal::Shadowed { heap, region });
            assert_eq!(through([above, next], most), refused);
        }
        // The commit that holds that half truly, and one 4 GiB above the
        // heap's own region, which serves those bytes first, are given.
        let own = (heap.start + 0x10_0000, 0x10_0000);
        assert_eq!(given(heap, own).map(|g| g.len()), Ok(MOST));
        // So is the second of a table's two that would serve that half, which
        // the first holds truly.
        let long = (own.0, LOW_HALF_SPAN - 0x20_0000);
        let after = (long.0 + long.1, 0x30_0000);
        assert_eq!(through([long, after], COMPUTE_MOST), Ok(4));
        let short = ViewHeap {
            bytes: 0x10_0000,
            ..heap
        };
        assert_eq!(given(short, above).map(|g| g.len()), Ok(MOST));
        let over_own = (0x3_3ff0_0000, 0x10_0000 + 0x1000);
        let table = table_at(1, over_own.0);
        let open = |_| Ok::<_, String>(over_own);
        let given = table_regions(first.clone(), &[table], Some(heap), MOST, open, span);
        assert_eq!(given.map(|g| g.len()), Ok(MOST));
        // A first region that truly lies in the heap's second half serves
        // its bytes before the table's would; those beside it are in none.
        let past_own = |held: (u64, u64), commit: (u64, u64)| {
            let mut given = first.clone();
            given[0].region = held;
            let table = table_at(1, commit.0 + commit.1 - 0x40);
            let open = |_| Ok::<_, String>(commit);
            let given = table_regions(given, &[table], Some(heap), MOST, open, span);
            given.map(|g| g.len())
        };
        let shadowed = |region| Err(RegionsRefusal::Shadowed { heap, region });
        let longer = (above.0, 0x20_0000);
        assert_eq!(past_own(own, longer), Ok(MOST), "all of the half");
        let middle = (own.0 + 0x4_0000, 0xb_0000);
        let after_it = (above.0 + 0xf_0000, 0x1_0000);
        assert_eq!(past_own(middle, after_it), shadowed(after_it));
        let end = (own.0 + 0x8_0000, 0x10_0000);
        let over_end = (above.0 + 0x8_0000, 0x20_0000);
        assert_eq!(past_own(end, over_end), Ok(MOST), "its end");
        let between = (above.0, 0x8_0000);
        assert_eq!(past_own(end, between), shadowed(between));
    }

    #[test]
    fn only_a_heap_the_launch_names_is_given_a_region() {
        let heap = ViewHeap {
            start: 0x2_0000_0000,
            bytes: 0x100,
        };
        let table = Source {
            first: 4,
            kind: SourceKind::Table { parameter: 0 },
        };
        let mut map = StageMap {
            user_sgprs: 8,
            sources: vec![table],
        };
        let named = |map: &StageMap, bound| named_view_heap(&map.sources, bound);
        assert_eq!(named(&map, Some(heap)), None, "bound, not named");
        map.sources.push(Source {
            first: 5,
            kind: SourceKind::ViewHeap,
        });
        assert_eq!(named(&map, Some(heap)), Some(heap));
        assert_eq!(named(&map, None), None, "named, not bound");
    }

    #[test]
    fn a_buffer_below_4_gib_whose_low_half_lands_in_an_earlier_region_is_refused() {
        // The heap's region, at 0x2_0000_0000, widens low halves from
        // 0x0 to 0x1000 into itself; the table's, none of them.
        let mut given = table_given((0x1_8000_0000, 0x1000));
        let heap_commit = (0x2_0000_0000, 0x1000);
        given.push(GivenRegion {
            region: heap_commit,
            opened_for: OpenedFor::ViewHeap,
        });
        let buffer_commit = (0x800, 0x1000);
        let open = |_| Ok::<_, String>(buffer_commit);
        let low = slot_buffer(1, 0x900);
        assert_eq!(
            dispatch_regions(given.clone(), &[low], MOST, open, span),
            Err(RegionsRefusal::BufferShadowed {
                buffer: low,
                region: heap_commit
            })
        );
        // Past the earlier region's window, it is given its own region.
        let clear = slot_buffer(1, 0x1000);
        let regions = dispatch_regions(given.clone(), &[clear], MOST, open, span);
        assert_eq!(regions.map(|r| r.len()), Ok(MOST));
        let inside = slot_buffer(1, 0x2_0000_0100);
        assert_eq!(
            dispatch_regions(given.clone(), &[inside], MOST, open, span).map(|r| r.len()),
            Ok(2),
            "a high half is its own"
        );
        // A buffer below 4 GiB the first region holds has none before it.
        let low_first = vec![GivenRegion {
            region: buffer_commit,
            opened_for: OpenedFor::Table,
        }];
        let mut with_heap = low_first.clone();
        with_heap.push(given[1].clone());
        assert_eq!(
            dispatch_regions(with_heap, &[low], MOST, open, span).map(|r| r.len()),
            Ok(2)
        );
    }

    #[test]
    fn a_later_region_whose_low_window_holds_the_heap_does_not_refuse_it() {
        let first = (0x6100_0000, 0x100_0000);
        let heap = ViewHeap {
            start: 0x6000_0000,
            bytes: 0x10_0000,
        };
        let own = (heap.start, heap.bytes);
        let (heap_region, _) = heap_given(first, heap, own);
        assert_eq!(heap_region, Ok(Some(own)));
        // A buffer commit whose low window holds the heap's low half: the
        // heap's own region comes first, so it serves the heap.
        let buffer_commit = (0xd_0000_0000, 0x8000_0000);
        let buffer = slot_buffer(3, buffer_commit.0 + 0x1000);
        let mut given = table_given(first);
        given.push(GivenRegion {
            region: own,
            opened_for: OpenedFor::ViewHeap,
        });
        let regions = dispatch_regions(given, &[buffer], MOST, |_| Ok(buffer_commit), span);
        let said: Result<Vec<_>, RegionsRefusal<_, String>> =
            regions.map(|r| r.into_iter().map(|g| g.opened_for).collect());
        assert_eq!(
            said,
            Ok(vec![
                OpenedFor::Table,
                OpenedFor::ViewHeap,
                OpenedFor::Buffer(buffer)
            ])
        );
    }

    #[test]
    fn after_the_table_and_the_heap_one_buffer_region_fits() {
        let mut given = table_given(REGIONS[0]);
        given.push(GivenRegion {
            region: REGIONS[1],
            opened_for: OpenedFor::ViewHeap,
        });
        let one = slot_buffer(1, REGIONS[2].0);
        let two = slot_buffer(2, REGIONS[3].0);
        let fits = dispatch_regions(given.clone(), &[one], MOST, open, span);
        assert_eq!(fits.map(|r| r.len()), Ok(MOST));
        match dispatch_regions(given, &[one, two], MOST, open, span) {
            Err(RegionsRefusal::PastMost { buffer, regions }) => {
                assert_eq!(buffer, two);
                assert_eq!(regions, REGIONS[..MOST]);
            }
            other => panic!("{other:?}"),
        }
    }
    #[test]
    fn a_buffer_in_no_held_commit_is_passed_over_unless_its_high_half_is_0() {
        let held = |at| open(at).is_ok();
        let kept = slot_buffer(1, REGIONS[1].0);
        let unheld = slot_buffer(2, 0x9_0000_0123);
        let low = slot_buffer(3, 0x123);
        let after = slot_buffer(4, REGIONS[2].0);
        let (given, passed_over) = without_unheld(vec![kept, unheld, low, after], held);
        assert_eq!(given, [kept, low, after], "order kept");
        assert_eq!(passed_over, [unheld]);
    }

    #[test]
    fn regions_fit_once_a_buffer_in_no_held_commit_is_passed_over() {
        let unheld = slot_buffer(1, 0x9_0000_0123);
        let buffers = vec![
            slot_buffer(2, REGIONS[1].0),
            unheld,
            slot_buffer(3, REGIONS[2].0),
        ];
        assert!(matches!(regions(&buffers), Err(RegionsRefusal::Open(_))));
        let (given, passed_over) = without_unheld(buffers, |at| open(at).is_ok());
        assert_eq!(passed_over, [unheld]);
        let regions = regions(&given).unwrap();
        assert_eq!(
            regions.iter().map(|g| g.region).collect::<Vec<_>>(),
            REGIONS[..MOST]
        );
    }
    /// Made-up commits, `(base, bytes)`: two adjacent, then a gap, then one.
    const COMMITS: [(u64, u64); 3] = [
        (0x9_0000_0000, 0x1_0000),
        (0x9_0001_0000, 0x2_0000),
        (0x9_0004_0000, 0x1_0000),
    ];

    fn commit_of(at: u64) -> Option<(u64, u64)> {
        COMMITS
            .into_iter()
            .find(|&(base, len)| (base..base + len).contains(&at))
    }

    #[test]
    fn a_span_is_walked_through_contiguous_commits_to_its_end_or_a_gap() {
        let (base, _) = COMMITS[0];
        let two = covering(base + 0x100, 0x2_0000, commit_of);
        assert_eq!(
            two,
            Covering {
                commits: 2,
                shortest: 0x1_0000,
                longest: 0x2_0000,
                gap: None,
                capped: false
            }
        );
        let past = covering(base, 0x4_8000, commit_of);
        assert_eq!((past.commits, past.gap), (2, Some(0x9_0003_0000)));
        // One-byte commits without end: the walk stops at the cap.
        let endless = covering(0, u64::MAX, |at| Some((at, 1)));
        assert_eq!(
            (endless.commits, endless.capped),
            (COVERING_COMMITS_MOST, true)
        );
        assert_eq!(endless.gap, None);
    }

    #[test]
    fn the_straddling_line_names_only_spans_past_their_first_commit() {
        let (base, _) = COMMITS[0];
        let inside = (WantedFor::Slot(0, 1), base, 0x100);
        let none = (WantedFor::Slot(0, 2), 0x8_0000_0000, 0x2_0000);
        assert_eq!(straddling_line(&[inside, none], commit_of), None);
        let two = (WantedFor::Slot(0, 3), base, 0x3_0000);
        let gap = (WantedFor::Slot(0, 4), base + 0x1_0000, 0x3_0000);
        let line = straddling_line(&[inside, two, gap], commit_of).unwrap();
        assert_eq!(
            line,
            "straddling spans [table 0 slot 3 0x900000000+0x30000: commits 2 of 0x10000 to \
             0x20000 bytes, contiguous; table 0 slot 4 0x900010000+0x30000: commits 1 of \
             0x20000 to 0x20000 bytes, none at 0x900030000]"
        );
    }

    /// Made-up contiguous held commits, as `(base, bytes)`, for the heap
    /// record walks (docs/shader-draw-form.md §12.4 step 52); a gap after
    /// the last.
    const RUN: [(u64, u64); 3] = [
        (0x5_0000_0000, 0x1000),
        (0x5_0000_1000, 0x2000),
        (0x5_0000_3000, 0x1000),
    ];

    /// The commit of [`RUN`] or [`REGIONS`] holding `address`.
    fn commit_at(address: u64) -> Option<(u64, u64)> {
        RUN.into_iter()
            .chain(REGIONS)
            .find(|&(base, bytes)| (base..base + bytes).contains(&address))
    }

    /// The buffer of `bytes` at `at` that heap record 7, root constant
    /// 1[0], names.
    fn heap_buffer(at: u64, bytes: u32) -> HeapBuffer {
        HeapBuffer {
            index: HeapIndex {
                parameter: 1,
                word: 0,
                record: 7,
            },
            view: BufferView::bounded(at, bytes).unwrap(),
        }
    }

    /// [`heap_record_regions`] after `given`, over [`commit_at`], at most
    /// `most`, and the addresses opened at.
    fn walked(
        given: Vec<GivenRegion<(u64, u64)>>,
        buffers: &[HeapBuffer],
        most: usize,
    ) -> (WalkedRegions<(u64, u64)>, Vec<u64>) {
        let mut opened = Vec::new();
        let open = |at| {
            opened.push(at);
            commit_at(at).ok_or("not held")
        };
        let walk = heap_record_regions(
            given,
            buffers,
            most,
            |at| commit_at(at).is_some(),
            open,
            span,
        );
        (walk, opened)
    }

    /// The spans of the regions of `walk` opened for a heap record.
    fn opened_for_records(walk: &WalkedRegions<(u64, u64)>) -> Vec<(u64, u64)> {
        walk.given
            .iter()
            .filter(|g| matches!(g.opened_for, OpenedFor::HeapRecord(_)))
            .map(|g| g.region)
            .collect()
    }

    #[test]
    fn a_heap_record_inside_a_given_region_opens_nothing() {
        let buffer = heap_buffer(REGIONS[0].0 + 0x100, 0x100);
        let (walk, opened) = walked(table_given(REGIONS[0]), &[buffer], MOST);
        assert!(opened.is_empty());
        assert_eq!((walk.regions, walk.given.len()), (0, 1));
        assert_eq!(walk.ends, [WalkEnd::Whole]);
        assert!(!walk.wants_more);
    }

    #[test]
    fn a_heap_record_in_its_own_commit_is_given_it_after_the_others() {
        let buffer = heap_buffer(REGIONS[1].0 + 0x10, 0x100);
        let (walk, _) = walked(table_given(REGIONS[0]), &[buffer], MOST);
        assert_eq!(walk.regions, 1);
        assert_eq!(
            walk.given.last(),
            Some(&GivenRegion {
                region: REGIONS[1],
                opened_for: OpenedFor::HeapRecord(buffer.index),
            })
        );
        assert_eq!(walk.ends, [WalkEnd::Whole]);
    }

    #[test]
    fn a_heap_record_through_contiguous_commits_is_given_each_in_order() {
        let buffer = heap_buffer(RUN[0].0 + 0x800, 0x3000);
        let (walk, opened) = walked(table_given(REGIONS[0]), &[buffer], COMPUTE_MOST);
        assert_eq!(opened_for_records(&walk), RUN);
        assert_eq!(opened, [RUN[0].0 + 0x800, RUN[1].0, RUN[2].0]);
        assert_eq!((walk.regions, &walk.ends[..]), (3, &[WalkEnd::Whole][..]));
    }

    #[test]
    fn a_heap_record_meeting_a_gap_is_given_the_commits_before_it_partly() {
        let buffer = heap_buffer(RUN[1].0, 0x4000);
        let (walk, _) = walked(table_given(REGIONS[0]), &[buffer], COMPUTE_MOST);
        assert_eq!(opened_for_records(&walk), RUN[1..]);
        assert_eq!(walk.ends, [WalkEnd::Gap(RUN[2].0 + RUN[2].1)]);
        assert!(!walk.wants_more, "a gap, not the most");
    }

    #[test]
    fn a_walk_full_at_the_most_wants_more_only_for_a_held_commit() {
        let buffer = heap_buffer(RUN[0].0, 0x3000);
        let (walk, _) = walked(table_given(REGIONS[0]), &[buffer], 2);
        assert_eq!(opened_for_records(&walk), RUN[..1]);
        assert_eq!(walk.ends, [WalkEnd::Full(RUN[1].0)]);
        assert!(walk.wants_more, "the next commit is held");
        // Full at a gap: a wider entry would give nothing more.
        let buffer = heap_buffer(RUN[2].0, 0x2000);
        let (walk, _) = walked(table_given(REGIONS[0]), &[buffer], 2);
        assert_eq!(walk.regions, 1);
        assert_eq!(walk.ends, [WalkEnd::Gap(RUN[2].0 + RUN[2].1)]);
        assert!(!walk.wants_more);
    }

    #[test]
    fn learned_commits_leave_their_regions_to_the_walk() {
        // Four commits four stops named, which took the last regions.
        let own = |(base, len)| HeldCommit {
            base,
            len,
            pages: 0..0,
        };
        let learned: Vec<_> = (0..4)
            .map(|n| own((0x7_0000_0000 + n * 0x1000, 0x1000)))
            .collect();
        let held = |at| {
            let named = learned.iter().find(|c| region_holds(c.span(), at, 1));
            named.cloned().or_else(|| commit_at(at).map(own))
        };
        let open = |at| held(at).map(|c| c.span()).ok_or("not held");
        let given = table_given(REGIONS[0]);
        let most = given.len() + RUN.len();
        let taught = learned_regions(given, &learned, true, most, held, open, span);
        let (walk, _) = walked(taught.given, &[heap_buffer(RUN[0].0, 0x4000)], most);
        assert_eq!(opened_for_records(&walk), RUN);
        assert_eq!(walk.ends, [WalkEnd::Whole]);
    }

    #[test]
    fn a_region_not_opened_ends_the_walk_and_refuses_nothing() {
        let buffer = heap_buffer(RUN[0].0, 0x3000);
        let refuse = |_| Err::<(u64, u64), _>("not opened");
        let walk = heap_record_regions(
            table_given(REGIONS[0]),
            &[buffer],
            MOST,
            |_| true,
            refuse,
            span,
        );
        assert_eq!((walk.given.len(), walk.regions), (1, 0));
        assert_eq!(walk.ends, [WalkEnd::NotOpened(RUN[0].0)]);
        // An opener giving a region that does not hold the byte also ends
        // it: the walk could not move on.
        let elsewhere = |_| Ok::<_, String>(REGIONS[2]);
        let walk = heap_record_regions(
            table_given(REGIONS[0]),
            &[buffer],
            MOST,
            |_| true,
            elsewhere,
            span,
        );
        assert_eq!(walk.regions, 0);
        assert_eq!(walk.ends, [WalkEnd::NotOpened(RUN[0].0)]);
    }

    #[test]
    fn two_records_over_one_commit_are_given_it_once() {
        let first = heap_buffer(RUN[1].0, 0x100);
        let second = HeapBuffer {
            index: HeapIndex {
                record: 9,
                ..first.index
            },
            view: BufferView::bounded(RUN[1].0 + 0x800, 0x100).unwrap(),
        };
        let (walk, opened) = walked(table_given(REGIONS[0]), &[first, second], MOST);
        assert_eq!((walk.regions, opened.len()), (1, 1));
        assert_eq!(walk.ends, [WalkEnd::Whole, WalkEnd::Whole]);
    }

    #[test]
    fn a_heap_record_based_in_no_held_commit_is_unheld_not_partly_given() {
        let buffer = heap_buffer(RUN[2].0 + RUN[2].1, 0x100);
        let (walk, opened) = walked(table_given(REGIONS[0]), &[buffer], MOST);
        assert!(opened.is_empty(), "no open tried");
        assert_eq!(walk.ends, [WalkEnd::Unheld]);
        assert!(!WalkEnd::Unheld.partly() && !WalkEnd::Whole.partly());
        let ends = [
            WalkEnd::Shadowed,
            WalkEnd::Gap(1),
            WalkEnd::NotOpened(1),
            WalkEnd::Full(1),
        ];
        assert!(ends.iter().all(|e| e.partly()));
    }

    #[test]
    fn a_heap_record_below_4_gib_an_earlier_region_would_misread_gets_none() {
        // The table's region, at 0x2_0000_0000, serves low halves from 0x0
        // to 0x1000 at its own addresses.
        let given = table_given((0x2_0000_0000, 0x1000));
        let open = |_| Ok::<_, String>((0x0, 0x2000));
        let low = heap_buffer(0x900, 0x80);
        let walk = heap_record_regions(given.clone(), &[low], MOST, |_| true, open, span);
        assert_eq!((walk.regions, walk.given.len()), (0, 1));
        assert_eq!(walk.ends, [WalkEnd::Shadowed]);
        let clear = heap_buffer(0x1000, 0x80);
        let walk = heap_record_regions(given, &[clear], MOST, |_| true, open, span);
        assert_eq!((walk.regions, &walk.ends[..]), (1, &[WalkEnd::Whole][..]));
    }

    #[test]
    fn only_a_region_before_the_one_holding_a_low_base_can_shadow_it() {
        let low = heap_buffer(0x900, 0x80);
        // Held by region 0 at its own address; region 1 would misread it,
        // but the wave widens against region 0 first.
        let mut given = table_given((0x0, 0x1000));
        given.push(GivenRegion {
            region: (0x2_0000_0000, 0x1000),
            opened_for: OpenedFor::ViewHeap,
        });
        let walk = heap_record_regions(given.clone(), &[low], MOST, |_| true, no_open, span);
        assert_eq!(walk.ends, [WalkEnd::Whole]);
        // Held by region 1 and misread by region 0, which comes first.
        given.swap(0, 1);
        let walk = heap_record_regions(given, &[low], MOST, |_| true, no_open, span);
        assert_eq!(walk.ends, [WalkEnd::Shadowed]);
    }

    /// An opener the walk must not call.
    fn no_open(at: u64) -> Result<(u64, u64), String> {
        panic!("no region opened at {at:#x}")
    }

    /// A launch naming the view heap at s5 and root constants 1's first
    /// two at s6, and a dispatch binding a heap of 64 records and
    /// `constants`.
    fn heap_dispatch(constants: BTreeMap<u32, Vec<u32>>) -> (StageMap, ComputeDispatch<'static>) {
        let map = StageMap {
            user_sgprs: 8,
            sources: vec![
                Source {
                    first: 5,
                    kind: SourceKind::ViewHeap,
                },
                Source {
                    first: 6,
                    kind: SourceKind::Constants {
                        parameter: 1,
                        count: 2,
                    },
                },
            ],
        };
        let dispatch = ComputeDispatch {
            program: 0,
            root_signature: Some(1),
            tables: BTreeMap::new(),
            constants,
            groups: [1, 1, 1],
            tables_read: &[],
            view_heap: Some(ViewHeap {
                start: 0x6_0000_0000,
                bytes: 64 * DESCRIPTOR_BYTES as u64,
            }),
        };
        (map, dispatch)
    }

    #[test]
    fn heap_indexes_are_the_launch_named_constants_below_the_record_count() {
        // 70 is past the heap, 9 past the row's count, parameter 2 not
        // named.
        let constants = BTreeMap::from([(1, vec![3, 70, 9]), (2, vec![5])]);
        let (map, dispatch) = heap_dispatch(constants);
        let (indexes, more) = heap_indexes(&map, &dispatch);
        let records: Vec<_> = indexes.iter().map(|i| i.record).collect();
        assert_eq!((records, more), (vec![3], 0));
        // A launch not naming the heap reads none.
        let mut unnamed = map.clone();
        unnamed.sources.remove(0);
        assert_eq!(heap_indexes(&unnamed, &dispatch), (Vec::new(), 0));
        // Once each, at most HEAP_RECORDS_READ.
        let mut wide = map;
        wide.sources[1].kind = SourceKind::Constants {
            parameter: 1,
            count: 40,
        };
        let values: Vec<u32> = (0..20).chain([4, 4]).collect();
        let (_, dispatch) = heap_dispatch(BTreeMap::from([(1, values)]));
        let (indexes, more) = heap_indexes(&wide, &dispatch);
        let read = super::super::evidence::HEAP_RECORDS_READ;
        assert_eq!((indexes.len(), more), (read, 20 - read));
    }

    #[test]
    fn a_heap_record_line_says_its_span_its_regions_and_its_commits() {
        let buffer = heap_buffer(RUN[0].0 + 0x800, 0x4000);
        let covers = covering(buffer.view.address, buffer.view.bytes(), commit_at);
        assert_eq!(
            heap_record_line(&buffer, &RUN[..2], WalkEnd::Full(RUN[2].0), covers),
            "heap record 7 (root constant 1[0]) names 0x500000800+0x4000: regions opened for it \
             [0x500000000+0x1000, 0x500001000+0x2000], walk ended at 0x500003000, the entry's \
             regions full; its span runs through 3 held commits, \
             shortest 0x1000, longest 0x2000, first byte in none at 0x500004000"
        );
    }

    #[test]
    fn a_wide_draws_buffers_are_those_its_tables_named_slots_hold() {
        let title = title_v_sharp(BUFFER_AT + 0x40, 0x2c);
        let descriptors = [
            record(BUFFER_AT, 0x400),
            title,
            image_descriptor(),
            [0; DESCRIPTOR_BYTES],
            title_v_sharp(BUFFER_AT, 0),
        ];
        let asked = std::cell::RefCell::new(Vec::new());
        // A commit ends after descriptor `held`: no one read runs past it.
        let held = std::cell::Cell::new(descriptors.len());
        let slot_at = |slot: usize| TABLE_AT + (slot * DESCRIPTOR_BYTES) as u64;
        let read = |at: u64, count: usize| {
            asked.borrow_mut().push((at, count));
            let slot = (at - TABLE_AT) as usize / DESCRIPTOR_BYTES;
            let run = slot..slot + count;
            let bytes = descriptors.get(run.clone());
            let bytes = bytes.filter(|_| !(run.start < held.get() && held.get() < run.end));
            let bytes = bytes.ok_or(format!("{at:#x} not readable"))?.concat();
            let dwords = bytes
                .chunks(4)
                .map(|d| u32::from_le_bytes(d.try_into().unwrap()));
            Ok::<_, String>(dwords.collect())
        };
        // Slot 5 of table 1 is where slot 1 of table 0 is.
        let other = slot_at(1) - 5 * DESCRIPTOR_BYTES as u64;
        let tables = [table_at(0, TABLE_AT), table_at(1, other)];
        let said = |slots: &StageSlots| -> Result<Vec<_>, _> {
            asked.borrow_mut().clear();
            let named = table_buffers(slots, &tables, read)?;
            let said = named.iter().map(|b| {
                (
                    b.parameter,
                    b.slot,
                    b.view.address,
                    b.view.bytes(),
                    b.title_written,
                )
            });
            Ok::<_, (NamedTable, String)>(said.collect())
        };

        // An image, two buffers of no bytes and a slot of another table,
        // whose slots before it are named by no row and not read. A run is
        // one read and ends with its table, though the next table's first
        // named slot has the next number.
        let slots = [
            vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 5)],
            Vec::new(),
        ];
        let named = [
            (0, 0, BUFFER_AT, 0x400 * 32, false),
            (0, 1, BUFFER_AT + 0x40, 0x2c, true),
            (1, 5, BUFFER_AT + 0x40, 0x2c, true),
        ];
        assert_eq!(said(&slots).unwrap(), named);
        assert_eq!(*asked.borrow(), [(slot_at(0), 5), (slot_at(1), 1)]);
        // A run through two commits is read slot by slot.
        held.set(2);
        assert_eq!(said(&slots).unwrap(), named);
        assert_eq!(asked.borrow().len(), 7);
        held.set(descriptors.len());
        // Nothing between two named slots is read, and the first stage's
        // buffers come first though the pixel's own are in an earlier slot.
        let stages = [vec![(0, 1), (0, 4)], vec![(0, 0)]];
        assert_eq!(said(&stages).unwrap(), [named[1], named[0]]);
        let singles = [1, 4, 0].map(|slot| (slot_at(slot), 1));
        assert_eq!(*asked.borrow(), singles);
        // A named slot that cannot be read is said, not passed over.
        let (table, why) = said(&[vec![(0, 4), (0, 5)], Vec::new()]).unwrap_err();
        assert_eq!(table, tables[0]);
        assert_eq!(why, format!("{:#x} not readable", slot_at(5)));
    }

    /// A wide draw's first two regions: its root view's and its first
    /// table's.
    fn first_two(root: (u64, u64), table: (u64, u64)) -> Vec<GivenRegion<(u64, u64)>> {
        let given = [(root, OpenedFor::RootView), (table, OpenedFor::Table)];
        given
            .map(|(region, opened_for)| GivenRegion { region, opened_for })
            .to_vec()
    }

    /// The title's V# of `bytes` at `at`, in `slot` of table `parameter`.
    fn title_buffer(parameter: u8, slot: u16, at: u64, bytes: u32) -> SlotBuffer {
        SlotBuffer {
            parameter,
            slot,
            view: BufferView::bounded(at, bytes).unwrap(),
            title_written: true,
        }
    }

    /// What [`named_buffer_regions`] gives here.
    type WideResult =
        Result<(usize, WalkedRegions<(u64, u64)>), RegionsRefusal<(u64, u64), String>>;

    /// [`wide_fetched`] for a draw that fetches from no more than one buffer
    /// and stores nothing.
    fn wide_given(
        given: Vec<GivenRegion<(u64, u64)>>,
        buffers: &[SlotBuffer],
        commits: &[(u64, u64)],
    ) -> WideResult {
        wide_fetched(given, (&[], None, buffers), commits)
    }

    /// [`wide_given`] for a draw whose vertices store from `written` on.
    fn wide_stored(
        given: Vec<GivenRegion<(u64, u64)>>,
        written: Option<u64>,
        buffers: &[SlotBuffer],
        commits: &[(u64, u64)],
    ) -> WideResult {
        wide_fetched(given, (&[], written, buffers), commits)
    }

    /// [`named_buffer_regions`] over `commits` for `of`, as it takes them, at
    /// most [`COMPUTE_MOST`].
    fn wide_fetched(
        given: Vec<GivenRegion<(u64, u64)>>,
        of: (&[(u32, VertexBuffer)], Option<u64>, &[SlotBuffer]),
        commits: &[(u64, u64)],
    ) -> WideResult {
        named_buffer_regions(
            given,
            of,
            COMPUTE_MOST,
            |at| open_in(commits, at).is_ok(),
            |at| open_in(commits, at),
            span,
        )
    }

    #[test]
    fn a_wide_draws_tables_then_its_buffers_are_given_and_only_the_first_answer_low_addresses() {
        // As real draws are laid out: a commit of per-draw constants, a
        // ring of tables, a third table of its own, and buffers in four
        // commits, one over half of the 4 GiB a low half names: it holds
        // the address whose low half is 0.
        let commits = [
            (0x11_2000_0000, 0x40_0000),
            (0x11_5000_0000, 0x100_0000),
            (0x12_6000_0000, 0x10_0000),
            (0x13_8000_0000, 0x8a00_0000),
            (0x15_2100_0000, 0x200_0000),
            (0x15_5200_0000, 0x10_0000),
        ];
        let table = |parameter, at| NamedTable {
            parameter,
            address: at,
            bytes: 8 * DESCRIPTOR_BYTES as u64,
        };
        let tables = [
            table(0, commits[1].0 + 0x100),
            table(1, commits[1].0 + 0x4000),
            table(2, commits[2].0 + 0x40),
        ];
        let open = |at| open_in(&commits, at);
        let first = first_two(commits[0], commits[1]);
        let given = table_regions(first, &tables, None, COMPUTE_MOST, open, span).unwrap();
        let buffers = [
            title_buffer(0, 0, commits[3].0 + 0x7000_0000, 0x1000_0000),
            title_buffer(0, 1, commits[4].0, 0x1000),
            title_buffer(1, 0, commits[0].0 + 0x80, 0x40),
            title_buffer(2, 1, commits[5].0 + 0x10, 0x200),
        ];
        let (low, walk) = wide_given(given, &buffers, &commits).unwrap();
        let regions: Vec<_> = walk
            .given
            .iter()
            .map(|g| (g.region, g.opened_for))
            .collect();
        assert_eq!(
            regions,
            [
                (commits[0], OpenedFor::RootView),
                (commits[1], OpenedFor::Table),
                (commits[2], OpenedFor::LaterTable(2)),
                (commits[3], OpenedFor::Buffer(buffers[0])),
                (commits[4], OpenedFor::Buffer(buffers[1])),
                (commits[5], OpenedFor::Buffer(buffers[3])),
            ]
        );
        assert_eq!(low, 3, "the root view's and the tables'");
        assert_eq!(walk.ends, [WalkEnd::Whole; 4]);
        // Were the large commit to answer a low half of 0, it would serve
        // its own bytes there.
        assert!(low_span_lands(0, 1, commits[3].0, commits[3].1));
    }

    /// The commits of a title whose view heap runs on through its table
    /// rings: of per-draw constants, the heap's own, table 0's, a ring's,
    /// then a large one of buffers, which covers the low halves of all
    /// before it.
    const HEAPED: [(u64, u64); 5] = [
        (0x11_1000_0000, 0x10_0000),
        (0x12_4000_0000, 0xa0_0000),
        (0x12_40a0_0000, 0x10_0000),
        (0x12_40b0_0000, 0x1b0_0000),
        (0x13_0000_0000, 0x8000_0000),
    ];

    /// The view heap of [`HEAPED`].
    const LONG_HEAP: ViewHeap = ViewHeap {
        start: HEAPED[1].0,
        bytes: 0x260_0000,
    };

    /// The regions a wide draw whose launch names [`LONG_HEAP`] has before
    /// its buffers' ([`table_regions`]): its root view's and table 0's, the
    /// heap's, then those of `tables`, opened in `commits`.
    fn heaped(tables: &[NamedTable], commits: &[(u64, u64)]) -> RegionsResult {
        let given = first_two(commits[0], commits[2]);
        let open = |at| open_in(commits, at);
        table_regions(given, tables, Some(LONG_HEAP), COMPUTE_MOST, open, span)
    }

    #[test]
    fn a_wide_draws_heap_is_given_third_and_answers_low_addresses() {
        let first = table_at(0, HEAPED[2].0 + 0x40);
        let tables = [first, table_at(1, HEAPED[3].0 + 0x1000)];
        let given = heaped(&tables, &HEAPED).unwrap();
        let buffer = title_buffer(1, 0, HEAPED[4].0 + 0x100, 0x1000);
        let (low, walk) = wide_given(given, &[buffer], &HEAPED).unwrap();
        let regions: Vec<_> = walk
            .given
            .iter()
            .map(|g| (g.region, g.opened_for))
            .collect();
        assert_eq!(
            regions,
            [
                (HEAPED[0], OpenedFor::RootView),
                (HEAPED[2], OpenedFor::Table),
                (HEAPED[1], OpenedFor::ViewHeap),
                (HEAPED[3], OpenedFor::LaterTable(1)),
                (HEAPED[4], OpenedFor::Buffer(buffer)),
            ]
        );
        assert_eq!(low, 4, "all but the buffer's");
        // A table 4 GiB above the heap's own commit, whose region a wave
        // tries first.
        let mut commits = HEAPED;
        commits[3] = (HEAPED[1].0 + LOW_HALF_SPAN, 0x10_0000);
        let table = table_at(1, commits[3].0 + 0x1000);
        assert_eq!(
            heaped(&[first, table], &commits),
            Err(RegionsRefusal::TableShadowed {
                table,
                region: HEAPED[1],
            })
        );
        // One 4 GiB above bytes of the heap past its commit and table 0's.
        commits[3].0 = HEAPED[3].0 + LOW_HALF_SPAN;
        let table = table_at(1, commits[3].0 + 0x1000);
        assert_eq!(
            heaped(&[first, table], &commits),
            Err(RegionsRefusal::Shadowed {
                heap: LONG_HEAP,
                region: commits[3],
            })
        );
    }

    #[test]
    fn a_wide_draws_heap_either_region_before_it_would_misread_is_refused() {
        // The root view's region, then table 0's, 4 GiB above heap bytes.
        for before in [0, 2] {
            let mut commits = HEAPED;
            commits[before].0 = LONG_HEAP.start + LOW_HALF_SPAN;
            let region = commits[before];
            let heap = LONG_HEAP;
            let refused = Err(RegionsRefusal::Shadowed { heap, region });
            assert_eq!(heaped(&[], &commits), refused);
        }
    }

    #[test]
    fn a_wide_draws_heap_takes_one_of_the_eight_regions_before_its_buffers() {
        let given = heaped(&[table_at(1, HEAPED[3].0)], &HEAPED).unwrap();
        assert_eq!(given.len(), 4);
        // Four regions are left for five buffers, each in its own commit.
        let commits: Vec<_> = (0x20..0x25).map(far_region).collect();
        let buffers: Vec<_> = (0..)
            .zip(&commits)
            .map(|(slot, commit)| title_buffer(0, slot, commit.0, 0x10))
            .collect();
        let (low, walk) = wide_given(given, &buffers, &commits).unwrap();
        assert_eq!((low, walk.given.len()), (4, COMPUTE_MOST));
        assert_eq!(walk.given[2].opened_for, OpenedFor::ViewHeap);
        let mut ends = [WalkEnd::Whole; 5];
        ends[4] = WalkEnd::Full(commits[4].0);
        assert_eq!(walk.ends, ends, "the last buffer yields");
    }

    #[test]
    fn the_region_a_draws_vertices_store_to_comes_before_its_named_buffers() {
        // Four regions are left for the buffers' five commits and that one.
        let given = || heaped(&[table_at(1, HEAPED[3].0)], &HEAPED).unwrap();
        let commits: Vec<_> = (0x20..0x26).map(far_region).collect();
        let buffers: Vec<_> = (0..5)
            .zip(&commits)
            .map(|(slot, commit)| title_buffer(0, slot, commit.0, 0x10))
            .collect();
        let stored = |at| wide_stored(given(), Some(at), &buffers, &commits).unwrap();
        let (low, walk) = stored(commits[5].0 + 0x40);
        assert_eq!((low, walk.given.len()), (4, COMPUTE_MOST));
        let first = &walk.given[4];
        assert_eq!(
            (first.region, first.opened_for),
            (commits[5], OpenedFor::Written)
        );
        // An end for each named buffer and none for it.
        let mut ends = [WalkEnd::Whole; 5];
        (ends[3], ends[4]) = (WalkEnd::Full(commits[3].0), WalkEnd::Full(commits[4].0));
        assert_eq!(walk.ends, ends);
        // In a commit given already, or in none, it takes no region.
        let plain = wide_given(given(), &buffers, &commits).unwrap();
        for at in [HEAPED[3].0 + 0x80, 0, 0x77_0000_0000] {
            assert_eq!(stored(at), plain, "{at:#x}");
        }
    }

    #[test]
    fn an_image_is_read_in_the_heaps_region_through_its_sgpr() {
        let regions = [HEAPED[0], HEAPED[2], HEAPED[1], HEAPED[4]];
        let sgprs = [(8, HEAPED[2].0 as u32), (9, LONG_HEAP.start as u32)];
        let site = ImageSite::through(9, false, 0x20);
        let title = Title::of(0, Vec::new());
        let at = Ok(LONG_HEAP.start + 0x20);
        assert_eq!(title.t_sharp(&sgprs, &site, regions, 3), at);
        // Were the heap's not among those that answer a 32-bit address.
        refused(title.t_sharp(&sgprs, &site, regions, 2), IN_NO_REGION);
    }

    #[test]
    fn the_first_stages_buffer_gets_the_last_region_over_the_pixels_own() {
        // Seven regions given, so one is left, and the slot only the pixel
        // names is in the table before the other stage's.
        let commits: Vec<_> = (2..9).map(far_region).collect();
        let mut given = first_two(REGIONS[0], REGIONS[1]);
        given.extend(commits[..5].iter().map(|&region| GivenRegion {
            region,
            opened_for: OpenedFor::LaterTable(2),
        }));
        let tables = [table_at(0, TABLE_AT), table_at(1, TABLE_AT + 0x1000)];
        let read = |at: u64, _| {
            let commit = commits[if at == TABLE_AT { 5 } else { 6 }];
            let bytes = title_v_sharp(commit.0, 0x10);
            let dwords = bytes
                .chunks(4)
                .map(|d| u32::from_le_bytes(d.try_into().unwrap()));
            Ok::<_, String>(dwords.collect())
        };
        let buffers = table_buffers(&[vec![(1, 0)], vec![(0, 0)]], &tables, read).unwrap();
        let (_, walk) = wide_given(given, &buffers, &commits).unwrap();
        assert_eq!(walk.given.len(), COMPUTE_MOST);
        assert_eq!(walk.given[7].region, commits[6]);
        assert_eq!(walk.ends, [WalkEnd::Whole, WalkEnd::Full(commits[5].0)]);
    }

    #[test]
    fn a_wide_draws_line_names_its_regions_and_each_buffer_not_given_whole() {
        let whole = title_buffer(0, 3, RUN[0].0, 0x10);
        let gap = title_buffer(1, 0, RUN[2].0, 0x2000);
        let given = first_two(REGIONS[0], REGIONS[1]);
        let buffers = [whole, gap];
        let (low, walk) = wide_given(given, &buffers, &RUN).unwrap();
        assert_eq!(
            regions_line(low, &buffers, &walk, span),
            "waves given region 0 0x100000000+0x1000 from the root view or vertex buffer, \
             region 1 0x200000000+0x1000 from the first table, \
             region 2 0x500000000+0x1000 from root table 0 slot 3, \
             region 3 0x500003000+0x1000 from root table 1 slot 0; \
             the first 2 answer a 32-bit address; 2 named buffers, not given whole: \
             [table 1 slot 0 0x500003000+0x2000: walk ended at 0x500004000, in no held commit]"
        );
        let index = heap_buffer(0, 1).index;
        let said = [
            (OpenedFor::LaterTable(2), "for root table 2"),
            (OpenedFor::ViewHeap, "from the view heap"),
            (
                OpenedFor::HeapRecord(index),
                "from the heap record 7 (root constant 1[0])",
            ),
            (OpenedFor::Learned, "learned from a stop"),
            (
                OpenedFor::VertexBuffer(1),
                "for the vertex buffer at slot 1",
            ),
        ];
        for (opened_for, line) in said {
            assert_eq!(opened_for.to_string(), line);
        }
    }

    /// A vertex buffer of `size` bytes at `address`.
    fn vertices_at(address: u64, size: u32) -> VertexBuffer {
        VertexBuffer {
            address,
            size,
            stride: 16,
        }
    }

    #[test]
    fn several_vertex_buffers_are_given_whole_after_low_buffers_and_before_all_others() {
        let low = (0x4000_0000, 0x1_0000);
        let commits = [RUN[0], RUN[1], low, REGIONS[2], REGIONS[3]];
        let stored = REGIONS[2].0 + 0x10;
        let named = title_buffer(0, 0, REGIONS[3].0, 0x10);
        let below = title_buffer(0, 1, low.0, 0x10);
        // The first lies in the root view's region, the second runs through
        // two commits.
        let fetched = [
            (0, vertices_at(REGIONS[0].0 + 0x100, 0x100)),
            (2, vertices_at(RUN[0].0 + 0x800, 0x1000)),
        ];
        let given = first_two(REGIONS[0], REGIONS[1]);
        let of = (&fetched[..], Some(stored), &[named, below][..]);
        let (answering, walk) = wide_fetched(given, of, &commits).unwrap();
        let regions: Vec<_> = walk.given[2..]
            .iter()
            .map(|g| (g.region, g.opened_for))
            .collect();
        assert_eq!(
            regions,
            [
                (low, OpenedFor::Buffer(below)),
                (RUN[0], OpenedFor::VertexBuffer(2)),
                (RUN[1], OpenedFor::VertexBuffer(2)),
                (REGIONS[2], OpenedFor::Written),
                (REGIONS[3], OpenedFor::Buffer(named)),
            ]
        );
        assert_eq!(answering, 3, "no vertex buffer's");
        assert_eq!(walk.ends, [WalkEnd::Whole; 2]);
    }

    #[test]
    fn several_vertex_buffers_not_given_whole_refuse_the_draw() {
        let given = || first_two(REGIONS[0], REGIONS[1]);
        let refused = |given, buffer, commits: &[(u64, u64)]| {
            let refused = wide_fetched(given, (&[(1, buffer)], None, &[]), commits);
            match refused.expect_err("not given whole") {
                RegionsRefusal::VertexBuffer {
                    slot: 1,
                    buffer: said,
                    why,
                } if said == buffer => why,
                other => panic!("{other:?}"),
            }
        };
        // Past its last commit's end, and from its first byte on.
        let over = vertices_at(RUN[2].0 + 0x800, 0x1000);
        let end = RUN[2].0 + RUN[2].1;
        let not_held = |at: u64| SpanRefusal::NotOpened(at, format!("{at:#x} not held"));
        assert_eq!(refused(given(), over, &RUN), not_held(end));
        let elsewhere = vertices_at(0x7_0000_0000, 0x10);
        assert_eq!(
            refused(given(), elsewhere, &RUN),
            not_held(elsewhere.address)
        );
        // With the entry's regions full before its end.
        let mut full = given();
        full.resize(COMPUTE_MOST - 1, full[1].clone());
        let through = vertices_at(RUN[0].0, 0x2000);
        let most = refused(full, through, &RUN);
        assert!(matches!(most, SpanRefusal::PastMost(regions) if regions.len() == COMPUTE_MOST));
        // One below 4 GiB, which the table's region would answer.
        let low = (0x4000_0000, 0x1_0000);
        let answers = first_two(REGIONS[0], (0x1_4000_0000, 0x1000));
        assert_eq!(
            refused(answers, vertices_at(low.0, 0x10), &[low]),
            SpanRefusal::Shadowed((0x1_4000_0000, 0x1000))
        );
        // And where none does, its region answers; one above 4 GiB does not,
        // whose low half a slot's buffer in no commit has.
        let shares = [(1, vertices_at(0x13_4000_0000, 0x10))];
        let commits = [(0x13_4000_0000, 0x1000)];
        let slot = [title_buffer(0, 0, low.0, 0x10)];
        let (answering, walk) = wide_fetched(given(), (&shares, None, &slot), &commits).unwrap();
        assert_eq!((answering, walk.given.len()), (2, 3));
        let fetched = [(1, vertices_at(low.0, 0x10))];
        let (answering, walk) = wide_fetched(given(), (&fetched, None, &[]), &[low]).unwrap();
        assert_eq!((answering, walk.given.len()), (3, 3));
    }

    #[test]
    fn a_wide_draws_buffer_through_adjacent_commits_is_given_each() {
        let buffer = title_buffer(0, 0, RUN[0].0 + 0x800, 0x3000);
        let given = first_two(REGIONS[0], REGIONS[1]);
        let (low, walk) = wide_given(given, &[buffer], &RUN).unwrap();
        let regions: Vec<_> = walk.given[2..].iter().map(|g| g.region).collect();
        assert_eq!((low, &regions[..]), (2, &RUN[..]));
        assert_eq!(walk.ends, [WalkEnd::Whole]);
    }

    #[test]
    fn a_wide_draws_buffer_not_given_whole_is_not_refused() {
        let gap = title_buffer(0, 0, RUN[2].0, 0x2000);
        let unheld = title_buffer(0, 1, 0x7_0000_0000, 0x10);
        let given = first_two(REGIONS[0], REGIONS[1]);
        let (_, walk) = wide_given(given, &[gap, unheld], &RUN).unwrap();
        let after = RUN[2].0 + RUN[2].1;
        assert_eq!(walk.ends, [WalkEnd::Gap(after), WalkEnd::Unheld]);
        assert_eq!(walk.regions, 1);
        // Past the eighth region.
        let commits: Vec<_> = (2..10).map(far_region).collect();
        let buffers: Vec<_> = (0..)
            .zip(&commits)
            .map(|(slot, c)| title_buffer(0, slot, c.0, 0x10))
            .collect();
        let given = first_two(REGIONS[0], REGIONS[1]);
        let (_, walk) = wide_given(given, &buffers, &commits).unwrap();
        assert_eq!(walk.given.len(), COMPUTE_MOST);
        let full = |end| matches!(end, WalkEnd::Full(_));
        assert_eq!(walk.ended(full), 2);
        assert_eq!(walk.ended(|end| end == WalkEnd::Whole), 6);
    }

    #[test]
    fn a_wide_draws_buffer_below_4_gib_comes_first_or_is_refused() {
        let commits = [(0x4000_0000, 0x10_0000), (0x3_0000_0000, 0x1000)];
        let whole = title_buffer(0, 0, commits[1].0, 0x10);
        let low = title_buffer(0, 1, commits[0].0 + 0x100, 0x10);
        let given = first_two((0x1_1000_0000, 0x1000), (0x1_2000_0000, 0x1000));
        let (answering, walk) = wide_given(given, &[whole, low], &commits).unwrap();
        let regions: Vec<_> = walk.given[2..].iter().map(|g| g.region).collect();
        assert_eq!((answering, &regions[..]), (3, &commits[..]));
        assert_eq!(walk.ends, [WalkEnd::Whole; 2], "in the slots' order");
        // A region that answers its low half at another address refuses it.
        let given = first_two((0x1_4000_0000, 0x1000), (0x1_2000_0000, 0x1000));
        let refused = wide_given(given, &[whole, low], &commits);
        assert!(
            matches!(refused, Err(RegionsRefusal::BufferShadowed { buffer, .. }) if buffer == low)
        );
        // So does one that runs on into a gap, and not one whose next
        // commit is held: each answers a 32-bit address, before the rest.
        let straddling = title_buffer(0, 1, commits[0].0, 0x20_0000);
        let given = first_two((0x1_1000_0000, 0x1000), (0x1_2000_0000, 0x1000));
        let refused = wide_given(given, &[straddling], &commits);
        assert!(matches!(refused, Err(RegionsRefusal::Straddles { .. })));
        let next = (commits[0].0 + commits[0].1, 0x10_0000);
        let given = first_two((0x1_1000_0000, 0x1000), (0x1_2000_0000, 0x1000));
        let commits = [commits[0], next, commits[1]];
        let (answering, walk) = wide_given(given, &[whole, straddling], &commits).unwrap();
        let regions: Vec<_> = walk.given[2..].iter().map(|g| g.region).collect();
        assert_eq!((answering, &regions[..]), (4, &commits[..]));
    }

    #[test]
    fn a_wide_draws_low_buffer_whose_second_commit_was_given_first_ends_whole() {
        let low = [(0x4000_0000, 0x1_0000), (0x4001_0000, 0x1_0000)];
        let buffer = title_buffer(0, 0, low[0].0 + 0x8000, 0x1_0000);
        // Answers the second commit's low halves, after that commit.
        let other = (0x1_4001_0000, 0x1000);
        let (answering, walk) = wide_given(first_two(low[1], other), &[buffer], &low).unwrap();
        let regions: Vec<_> = walk.given.iter().map(|g| g.region).collect();
        assert_eq!((answering, &regions[..]), (3, &[low[1], other, low[0]][..]));
        assert_eq!(walk.ends, [WalkEnd::Whole]);
    }

    #[test]
    fn a_mesh_draws_low_buffer_in_no_held_commit_is_passed_over_unless_a_region_answers_it() {
        let commits = [(0x4000_0000, 0x10_0000)];
        let first = || first_two((0x1_1000_0000, 0x1000), (0x1_2000_0000, 0x1000));
        let low = title_buffer(0, 0, commits[0].0, 0x10);
        let unheld = title_buffer(0, 1, 0x7000_0000, 0x10);
        let (answering, walk) = wide_given(first(), &[unheld, low], &commits).unwrap();
        assert_eq!((answering, walk.given.len()), (3, 3));
        assert_eq!(walk.ends, [WalkEnd::Unheld, WalkEnd::Whole]);
        // Its bytes past the first lie at the table's low half.
        let over = title_buffer(0, 1, 0x1fff_fff0, 0x20);
        let refused = wide_given(first(), &[over], &commits);
        assert_eq!(
            refused,
            Err(RegionsRefusal::BufferShadowed {
                buffer: over,
                region: (0x1_2000_0000, 0x1000)
            })
        );
        // Its last bytes in a low buffer's region are read at their own
        // addresses.
        let before = title_buffer(0, 1, commits[0].0 - 0x10, 0x20);
        let (_, walk) = wide_given(first(), &[before, low], &commits).unwrap();
        assert_eq!(walk.ends, [WalkEnd::Unheld, WalkEnd::Whole]);
    }

    #[test]
    fn a_first_region_of_no_bytes_takes_nothing_from_a_later_one() {
        // A mesh draw with no root view and no table of its own.
        const NONE: (u64, u64) = (0, 0);
        let commits = [(0x1_2000_0000, 0x1000), (0xffff_0000, 0x2_0000)];
        let table = NamedTable {
            parameter: 1,
            address: commits[0].0,
            bytes: DESCRIPTOR_BYTES as u64,
        };
        let open = |at| open_in(&commits, at);
        let given = first_two(NONE, NONE);
        let given = table_regions(given, &[table], None, COMPUTE_MOST, open, span).unwrap();
        // A buffer over the first 4 GiB boundary: a region of bytes from
        // address 0 would serve the low halves past it.
        let buffer = title_buffer(1, 0, 0xffff_ffe0, 0x40);
        let (answering, walk) = wide_given(given, &[buffer], &commits).unwrap();
        let regions: Vec<_> = walk.given.iter().map(|g| g.region).collect();
        assert_eq!(regions, [NONE, NONE, commits[0], commits[1]]);
        assert_eq!(answering, 4);
    }
}
