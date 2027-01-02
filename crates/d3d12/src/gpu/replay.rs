//! The host replayer of the title's recorded lists
//! (docs/shader-draw-form.md §9.6, §9.9 step 10): each execute records the
//! draws and clears that resolve into one host command list, or several
//! where a wait or the bound on one cuts it, and submits each; the next
//! execute, a heap's close or the frame's read-back first waits until the
//! GPU has run the last ([`Replayer::settle`], §12.4 step 23).
//!
//! The topology is a triangle list, the only one the decode hands on: a
//! draw under the console's rectangle list comes as a triangle list under
//! a rectangle pipeline, whose geometry entry makes each fourth corner
//! (design/rect-list.md §5). What a recording cannot name yet (the host
//! pipeline, the host views behind the title's handles, the host buffer
//! behind an index buffer's address, the shader inputs) comes from a
//! [`Resolve`]. A run uses [`Unproven`], which resolves nothing, so a run
//! makes no draw, no clear and no barrier and submits nothing, unless
//! `ANACONDA_DRAW_RESOLVE` lists descriptions for the first real resolver
//! ([`DrawResolver`](super::resolve::DrawResolver), first-draw PR K).
//!
//! A mesh dispatch (docs/shader-draw-form.md §12.4 step 4) runs in
//! passes of at most `MESH_GROUPS_PER_PASS` groups: the waves' compute
//! pipeline writes the pass's wave states into the resolver's `waves`
//! buffer, which is then read as a resource by the assembly entry's draw
//! of `GROUP_VERTICES` vertices for each group, and turned back into an
//! unordered access buffer for the next pass. Each made one counts
//! `Hatch::MeshLaunchAssumed`.
//!
//! A dispatch (compute replay plan C4) runs in passes of at most
//! `COMPUTE_GROUPS_PER_PASS` groups of one to 32 waves: the program's
//! compute pipeline writes the title region its root table lies in, in
//! place, through a UAV, between a transition from the common state to
//! unordered access and back, and runs its waves in the resolver's
//! `waves` buffer, with a UAV barrier after each pass. Each made one
//! counts `Hatch::ComputeLaunchAssumed`.
//!
//! An occlusion query of the title (list slots 28 to 30,
//! docs/shader-draw-form.md §12.4 step 126) is counted by a host query in
//! each host list its draws go to, begun before the first of them there
//! and ended with the title's query or the list, whichever is first. A
//! resolve records nothing: it keeps which host queries hold its results,
//! and the title's queue writes their sums once the GPU has run
//! ([`Replayer::query_results`]). One with a draw that reached a shader stop
//! has no sum: the draw may have drawn less than the title's (step 136).
//!
//! A recorded barrier (list slot 146) is applied in command order as a
//! legacy barrier on the host resource the resolver names: a transition
//! between the states its layouts map to, or an unordered access barrier.
//!
//! A copy between two textures of the title (list slots 85 and 86,
//! docs/shader-draw-form.md §12.4 step 128) is made in command order
//! between the textures the resolver names, in the states the title's
//! barriers left them in. What became of each two textures is logged once
//! with what both are ([`FirstCopies`]); `Hatch::CopySkipped` counts the
//! refused ones.
//!
//! An indirect argument (compute replay plan C6) is read on the CPU, in
//! place in title memory, when replay reaches its dispatch. One a made
//! dispatch may have written is read once the host's work so far has run:
//! the open list is submitted and the execute blocks on its fence's event
//! (`Recorder::flush`, never a spin), only when a dispatch was made since
//! the last wait, or one a draw made since then may have stored to
//! ([`Arguments::written`]). Each such wait counts `Hatch::IndirectFlush`, and
//! reads the stops of the dispatches it waited for, as the execute's end
//! does: a buffer a stopped dispatch wrote is not read fresh. Each
//! reason an argument is refused for is logged once a run, with its
//! address, and so is the first count of 0 of each kind of dispatch.

use super::blit::{
    aliasing, buffer_desc, committed, subresource_location, transition, transition_of,
};
use super::commands::Commands;
use super::context::GpuContext;
use super::draw::{
    ShapeTableBuffer, COMPUTE_IMAGE_ROOT, COMPUTE_LAUNCH_ROOT, COMPUTE_LEARNED_ROOT,
    COMPUTE_STOPS_ROOT, COMPUTE_WAVES_ROOT, COMPUTE_WRITABLE_MEMORY_ROOTS, DRAW_LEARNED_ROOTS,
    DRAW_MEMORY_ROOTS, GEOMETRY_STOPS_ROOT, IMAGE_ROOT, LAUNCH_ROOT, MESH_LEARNED_ROOTS,
    MESH_MEMORY_ROOTS, MESH_STOPS_ROOT, PIXEL_STOPS_ROOT, VERTEX_IMAGE_ROOT, VERTEX_STOPS_ROOT,
    WAVES_ROOT, WRITTEN_ROOT,
};
use super::event::Event;
use super::queries::{Counts, Part};
use super::title_memory;
use crate::compile_queue::Tier;
use crate::fence_event::FENCE_REMOVED;
use crate::urgent::UrgentMarks;
use crate::watch;
use anaconda_memory::list::barrier::{
    self as barrier, HostBarrier, Parts, ACCESS_AT, FLAGS_AT, GROUP_BYTES, GROUP_COUNT_AT,
    GROUP_RECORDS_AT, LAYOUT_AT, RESOURCE_AT, SUBRESOURCES_AT, SYNC_AT, TEXTURE_BARRIER_BYTES,
    TEXTURE_GROUP,
};
use anaconda_memory::list::copy::{Copied, FirstCopies, TextureCopy};
use anaconda_memory::list::indirect::{
    FirstStalings, FirstUnknownWriters, StaledBy, Staler, WrittenCounts,
};
use anaconda_memory::list::query::{Queries, Query, ReadSamples, Resolve as QueryResolve, Unknown};
use anaconda_memory::list::replay::{
    indirect_empty_said, mesh_stale_said, passed_log_mark, refuse_all, replay, sample_masks_said,
    ArgumentRead, Barrier, Bindings, Clear, ComputeDispatch, DepthStencilClear, Dispatch, Draw,
    DrawRefused, Executed, FirstDispatches, FirstDraws, FirstMeshIndirects, Frame, Host,
    IndirectKind, Made, MadeDispatch, MeshDraw, MeshIndirectRefused, MeshRead, Stale, Tally,
    Unresolved, COMPUTE_STALE_BY, MARKED_COPIES, MARKED_DISPATCHES, MARKED_MESH, MARKED_REFUSED,
    MARKED_SLOTS, MESH_STALE_BY, STATE_REFUSED, VIEWPORT_BOUNDS_MAX, VIEWPORT_BOUNDS_MIN,
};
use anaconda_memory::list::resolve::{
    differing_texels, draw_passes, list_takes_passes, probe_points, texels_line, StopsRead,
    DRAW_PASSES, HANG_PIECES_LOGGED, PROBE_POINTS,
};
use anaconda_memory::list::shader_view::Viewed;
use anaconda_memory::list::target::{self, Target};
use anaconda_memory::list::{
    IndexBuffer, IndexFormat, Recording, Refusal, Topology, MESH_ARGUMENT_BYTES,
    RENDER_TARGETS_MAX, VIEWPORTS_MAX,
};
use anaconda_memory::{GpuWaits, Released, WaitCaller};
use anaconda_shader::{COMPUTE_REGIONS, GROUP_VERTICES, GROUP_WAVES};
use std::collections::{BTreeSet, HashSet};
use std::mem::{offset_of, size_of, ManuallyDrop};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList1,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_BARRIER_TYPE_BUFFER, D3D12_BARRIER_TYPE_TEXTURE, D3D12_BOX, D3D12_BUFFER_BARRIER,
    D3D12_CLEAR_FLAGS, D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DSV_FLAG_READ_ONLY_DEPTH, D3D12_DSV_FLAG_READ_ONLY_STENCIL,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_TYPE_READBACK, D3D12_INDEX_BUFFER_VIEW,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT, D3D12_TEXTURE_BARRIER,
    D3D12_TEXTURE_BARRIER_FLAG_DISCARD, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_VIEWPORT,
    D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE, D3D12_VIEWPORT_BOUNDS_MAX,
    D3D12_VIEWPORT_BOUNDS_MIN,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
};

// The headless decode checks the title's payloads against D3D12's limits
// by these names; they must be D3D12's numbers.
const _: () = {
    assert!(RENDER_TARGETS_MAX == D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT);
    assert!(VIEWPORTS_MAX == D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE);
    assert!(VIEWPORT_BOUNDS_MIN == D3D12_VIEWPORT_BOUNDS_MIN);
    assert!(VIEWPORT_BOUNDS_MAX as u32 == D3D12_VIEWPORT_BOUNDS_MAX);
    assert!(IndexFormat::R16_VALUE == DXGI_FORMAT_R16_UINT.0 as u32);
    assert!(IndexFormat::R32_VALUE == DXGI_FORMAT_R32_UINT.0 as u32);
    // List slot 146's group and texture barrier record, in the PC layout.
    assert!(size_of::<D3D12_BARRIER_GROUP>() == GROUP_BYTES);
    assert!(offset_of!(D3D12_BARRIER_GROUP, Type) == barrier::GROUP_KIND_AT);
    assert!(offset_of!(D3D12_BARRIER_GROUP, NumBarriers) == GROUP_COUNT_AT);
    assert!(offset_of!(D3D12_BARRIER_GROUP, Anonymous) == GROUP_RECORDS_AT);
    assert!(D3D12_BARRIER_TYPE_TEXTURE.0 as u32 == TEXTURE_GROUP);
    assert!(D3D12_BARRIER_TYPE_BUFFER.0 as u32 == barrier::BUFFER_GROUP);
    assert!(size_of::<D3D12_BUFFER_BARRIER>() == barrier::BUFFER_BARRIER_BYTES);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, pResource) == barrier::BUFFER_RESOURCE_AT);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, AccessBefore) == ACCESS_AT);
    assert!(offset_of!(D3D12_BUFFER_BARRIER, AccessAfter) == ACCESS_AT + 4);
    assert!(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32 == barrier::ACCESS_UNORDERED_ACCESS);
    // List slot 26's record, in the PC layout.
    assert!(size_of::<D3D12_RESOURCE_BARRIER>() == barrier::RESOURCE_BARRIER_BYTES);
    assert!(offset_of!(D3D12_RESOURCE_BARRIER, Type) == barrier::RESOURCE_BARRIER_KIND_AT);
    assert!(D3D12_RESOURCE_BARRIER_TYPE_UAV.0 as u32 == barrier::RESOURCE_BARRIER_UAV);
    assert!(barrier::EVERY_SUBRESOURCE == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
    assert!(size_of::<D3D12_TEXTURE_BARRIER>() == TEXTURE_BARRIER_BYTES);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, SyncBefore) == SYNC_AT);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, AccessBefore) == ACCESS_AT);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, LayoutBefore) == LAYOUT_AT);
    // Each after-field is read one u32 past its before-field.
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, SyncAfter) == SYNC_AT + 4);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, AccessAfter) == ACCESS_AT + 4);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, LayoutAfter) == LAYOUT_AT + 4);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, pResource) == RESOURCE_AT);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, Subresources) == SUBRESOURCES_AT);
    assert!(offset_of!(D3D12_TEXTURE_BARRIER, Flags) == FLAGS_AT);
    // The layouts the decode maps, and the legacy states it maps them to.
    assert!(barrier::LAYOUT_RENDER_TARGET == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32);
    assert!(barrier::LAYOUT_UNORDERED_ACCESS == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32);
    assert!(
        barrier::LAYOUT_DEPTH_STENCIL_WRITE == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32
    );
    assert!(barrier::LAYOUT_SHADER_RESOURCE == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32);
    assert!(barrier::STATE_RENDER_TARGET == D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
    assert!(barrier::STATE_UNORDERED_ACCESS == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
    assert!(barrier::STATE_DEPTH_WRITE == D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
    assert!(
        barrier::STATE_ALL_SHADER_RESOURCE == D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32
    );
    assert!(
        barrier::STATE_PIXEL_SHADER_RESOURCE == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32
    );
    assert!(barrier::LAYOUT_UNDEFINED == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32);
    assert!(barrier::FLAG_DISCARD == D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32);
    assert!(barrier::LAYOUT_DEPTH_STENCIL_READ == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 as u32);
    assert!(barrier::LAYOUT_COPY_SOURCE == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32);
    assert!(barrier::LAYOUT_COPY_DEST == D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32);
    assert!(barrier::STATE_DEPTH_READ == D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32);
    assert!(barrier::STATE_COPY_SOURCE == D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
    assert!(barrier::STATE_COPY_DEST == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
    assert!(
        barrier::LAYOUT_DIRECT_QUEUE_GENERIC_READ
            == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32
    );
    // A depth view's flags, which the resolver passes on as they are.
    assert!(target::READ_ONLY_DEPTH == D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 as u32);
    assert!(target::READ_ONLY_STENCIL == D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 as u32);
    // A depth clear's flags, which say the planes it is of.
    assert!(target::CLEAR_DEPTH as u32 == D3D12_CLEAR_FLAG_DEPTH.0 as u32);
    assert!(target::CLEAR_STENCIL as u32 == D3D12_CLEAR_FLAG_STENCIL.0 as u32);
};

/// The host lists a replayer keeps.
// shortcut: one, as each execute settles the last before it records, so
// none is in flight at the next begin and the submit thread never merges
// two executes' lists, which a split relies on; more need a fence value per
// resolver ring piece and staleness from an unsettled execute (§9.6).
const REPLAY_SLOTS: usize = 1;

/// What the host must name for a recorded draw or clear. Every default is
/// `None`: unproven, so the draw or clear is refused.
///
/// D3D12 checks none of what an implementor promises:
/// - the pipeline's topology type is the triangle the recorded topology
///   needs, and its formats are the views';
/// - [`Pipeline::root`] has the layout of
///   [`draw::root_signature`](super::draw::root_signature), the wide one
///   when [`Pipeline::wide`], since the
///   replayer binds by [`LAUNCH_ROOT`] to [`GEOMETRY_STOPS_ROOT`] and
///   [`DRAW_MEMORY_ROOTS`], and each
///   of [`Arguments`]' addresses is a buffer of the kind that parameter
///   takes;
/// - each subresource of a resource [`Resolve::resource`] names
///   ([`Held::Made`]) is in the state [`Resolve::states`] says, or, where
///   that says none, at the first recorded barrier on it that the replayer
///   applies in the state that barrier's before-layout maps to; of one it
///   answers [`Held::NotYet`] for, each is in the state the last such
///   barrier left, from when a view first names it, once what is
///   [`Resolve::owed`] is recorded; each view's subresources are, at a draw
///   or clear made before any barrier on them was applied, in the render
///   target or depth write state, unless a store or a copy had the texture
///   made first (step 125's limit); and each index buffer's is in a state the
///   input assembler reads. The replayer refuses every draw and clear whose
///   target has a subresource out of step ([`Stale`]), which no resolver can
///   see;
/// - the views, their resources, the resources barriers name and the
///   buffers behind the addresses stay (index buffers included) alive until
///   the execute's list is settled ([`Replayer::settle`]: at the next
///   execute, a heap's close, the frame's read-back or the replayer's
///   drop), and after an execute that failed on
///   the host (the GPU may still run its list) until the heaps that own
///   the replayer drop.
///
/// A list call that was not recorded marks the recording, and the decode
/// refuses every draw, clear, dispatch and texture copy after the mark
/// ([`Unresolved::Marked`], §9.9 step 11): the stencil reference, the root
/// arguments are not served, and a served call whose
/// check fails leaves the state before it bound, so a made draw would use
/// stale state and a made clear would hit a target in an unknown state.
/// That gate is built; [`DrawResolver`](super::resolve::DrawResolver) is the first
/// implementor a run uses, behind `ANACONDA_DRAW_RESOLVE`, and it still waits
/// on the rest of step 11.
pub trait Resolve: Send + Sync {
    /// The host pipeline of the description numbered `description`, or
    /// why there is none: [`Unresolved::Pipeline`] when it is not proven,
    /// [`Unresolved::PipelineNotMade`] when making it failed
    /// ([`DrawPipelines::described`](super::draw::DrawPipelines::described)).
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        let _ = description;
        Err(Unresolved::Pipeline)
    }

    /// The host render target view for `target`: the view its title
    /// descriptor held when the list was recorded, over a resource of the
    /// description it carries.
    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let _ = target;
        None
    }

    /// The host depth view for `target`, as for [`Resolve::render_target`].
    fn depth_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let _ = target;
        None
    }

    /// The host GPU virtual address of the index buffer the title placed
    /// at `buffer.address`, holding its `buffer.size` bytes.
    fn index_buffer(&self, buffer: &IndexBuffer) -> Option<u64> {
        let _ = buffer;
        None
    }

    /// The shader inputs of `draw`, or why there are none:
    /// [`Unresolved::Arguments`] when they are not built.
    fn arguments(&self, draw: &Draw) -> Result<Arguments, Unresolved> {
        let _ = draw;
        Err(Unresolved::Arguments)
    }

    /// The shader inputs of `mesh`, its passes' launch blocks and the
    /// `waves` buffer they run in, or why there are none:
    /// [`Unresolved::MeshDispatch`] when the resolver makes no mesh draws.
    fn mesh_arguments(&self, mesh: &MeshDraw) -> Result<MeshArguments, Unresolved> {
        let _ = mesh;
        Err(Unresolved::MeshDispatch)
    }

    /// The host pipeline and shader inputs of `dispatch` (compute replay
    /// plan C4): its passes' launch blocks, the `waves` buffer they run
    /// in, its `stops` and the title region it writes; or why there are
    /// none: [`Unresolved::Compute`] when the resolver makes no dispatches.
    fn compute(&self, dispatch: &ComputeDispatch<'_>) -> Result<ComputeArguments, Unresolved> {
        let _ = dispatch;
        Err(Unresolved::Compute)
    }

    /// Starts compute program `program`'s pipeline if it is new and
    /// raises its entry to `tier`: a mesh draw waits on it
    /// (docs/shader-draw-form.md §12.4 steps 39 and 51). A hint: what it
    /// comes to is not a dispatch's. By default nothing.
    fn urgent_compute(&self, program: usize, tier: Tier) {
        let _ = (program, tier);
    }

    /// Starts the pipeline of the description numbered `description` if
    /// it is new and raises its entries to `tier`, as
    /// [`Resolve::urgent_compute`]: a draw or mesh draw of it waits on
    /// them. By default nothing.
    fn urgent_pipeline(&self, description: usize, tier: Tier) {
        let _ = (description, tier);
    }

    /// The shader-visible heap that the tables of [`Arguments::images`],
    /// [`ComputeArguments::images`] and [`ComputeArguments::learned`] lie
    /// in, set on each list when it begins: a resolver that gives a table
    /// gives its heap.
    fn image_heap(&self) -> Option<ID3D12DescriptorHeap> {
        None
    }

    /// Called once the host list of an execute has run, or when nothing
    /// was submitted: what the stops of the draws and dispatches made
    /// since the last call say, the stop reasons reached (one for each
    /// reason of each piece) and the stages at the step limit. The space
    /// taken for those draws' arguments is free again after it.
    fn ran(&self) -> StopsRead {
        StopsRead::default()
    }

    /// Made dispatches, and stages of made draws, whose stop taught a held
    /// commit since the last call (`Hatch::RegionLearnedFromStop`,
    /// docs/shader-draw-form.md §12.4 steps 56 and 134), counted by
    /// [`Resolve::ran`]. By default none.
    fn learned_from_stop(&self) -> u64 {
        0
    }

    /// Notes that the title made a texture view over `viewed`, so a T# may
    /// name it. Called on the title's threads, also while an execute runs:
    /// it waits for none and makes nothing on the host. By default nothing
    /// is noted.
    fn texture_viewed(&self, viewed: &Viewed) {
        let _ = viewed;
    }

    /// Lets go of what is kept for the title's `resource`, its memory at
    /// `address`, which it released for good: called with no host list in
    /// flight, so nothing submitted can still use it
    /// (docs/shader-draw-form.md §12.4 step 66). By default nothing is kept.
    fn released(&self, resource: u64, address: u64) {
        let _ = (resource, address);
    }

    /// Counts the host's CPU read of the `bytes` of title memory at
    /// `address`, when they lie in an upload home. By default none does.
    fn read_title(&self, address: u64, bytes: u64) {
        let _ = (address, bytes);
    }

    /// At most `last` of the draws and dispatches made since the last
    /// [`Resolve::ran`], in list order, a line each naming it and what it
    /// runs: said when the device is lost on the list that holds them
    /// (docs/shader-draw-form.md §12.4 step 61) and when the GPU took long
    /// to run it (step 111). The first `ran` of them were waited for; the
    /// others are named first (`last_piece_lines`, §12.4 step 63). By
    /// default none.
    fn pending_lines(&self, last: usize, ran: usize) -> Vec<String> {
        let _ = (last, ran);
        Vec::new()
    }

    /// How many draws and dispatches were made since the last
    /// [`Resolve::ran`]: noted after a wait inside an execute, so a failed
    /// list's lines say which of them ran (§12.4 step 63). By default
    /// none.
    fn pending_count(&self) -> usize {
        0
    }

    /// Whether a wave of the made dispatch, or of any stage of the made
    /// draw ([`Arguments::vertex_stops`]), whose `stops` buffers start at
    /// that GPU address stopped, once the list that ran it has run and
    /// before [`Resolve::ran`] frees them (compute replay plan §3.3). Of a
    /// draw it may be asked from another thread
    /// ([`Replayer::query_results`]). A resolver that does not know says so:
    /// by default everything stopped, so nothing a dispatch wrote is read as
    /// fresh and no count of a draw's samples is taken as the title's.
    fn stopped(&self, stops: u64) -> bool {
        let _ = stops;
        true
    }

    /// What the host holds for the title resource object `barrier`
    /// names: its host resource, or [`Held::NotYet`] when the resolver has
    /// made none and will make it in the states its barriers leave.
    fn resource(&self, barrier: &Barrier) -> Option<Held> {
        let _ = barrier;
        None
    }

    /// Sees that the title put the texture of its resource object
    /// `resource`, or a part of it, in unordered access, before
    /// [`Resolve::resource`] and when that is not asked. What it holds may
    /// not be what the title has there.
    fn opened_unordered(&self, resource: u64) {
        let _ = resource;
    }

    /// Sees that a copy onto `dst` was refused: what the title means to read
    /// there is not there, as after a write of its dispatches, and its memory
    /// has older bytes.
    fn refused_copy(&self, dst: &Viewed) {
        let _ = dst;
    }

    /// The legacy state each of `parts` of the host texture of the title
    /// resource object `resource` is in, or is to be made in, in the order
    /// of their numbers, where the resolver knows it: what a barrier moves
    /// it from.
    fn states(&self, _resource: u64, parts: Parts) -> Vec<Option<u32>> {
        parts.numbers().map(|_| None).collect()
    }

    /// The moves textures made since the last call still need, as all of a
    /// texture is made in one state: recorded before anything else of the
    /// next piece (docs/shader-draw-form.md §12.4 step 125). By default none.
    fn owed(&self) -> Vec<Owed> {
        Vec::new()
    }

    /// The host textures of `copy`'s destination and source, in the states
    /// a copy is made in, as replay records it next: what is known of the
    /// texels copied goes with them. A resolver that makes none has none of
    /// the source.
    fn copied(&self, copy: &TextureCopy) -> Result<[ID3D12Resource; 2], Unresolved> {
        let _ = copy;
        Err(Unresolved::CopySource)
    }

    /// What `ANACONDA_DRAW_PROBE` says of `draw`, just made: its line and
    /// the textures whose texels are read right after it; `None` when the
    /// draw is not probed. Evidence only: nothing it returns is drawn with.
    fn probe(&self, draw: &Bindings) -> Option<Probe> {
        let _ = draw;
        None
    }
}

/// A resolver shared, so its owner can keep a handle to it.
impl<R: Resolve + ?Sized> Resolve for Arc<R> {
    fn pipeline(&self, description: usize) -> Result<Pipeline, Unresolved> {
        (**self).pipeline(description)
    }

    fn render_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (**self).render_target(target)
    }

    fn depth_target(&self, target: &Target) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (**self).depth_target(target)
    }

    fn index_buffer(&self, buffer: &IndexBuffer) -> Option<u64> {
        (**self).index_buffer(buffer)
    }

    fn arguments(&self, draw: &Draw) -> Result<Arguments, Unresolved> {
        (**self).arguments(draw)
    }

    fn mesh_arguments(&self, mesh: &MeshDraw) -> Result<MeshArguments, Unresolved> {
        (**self).mesh_arguments(mesh)
    }

    fn compute(&self, dispatch: &ComputeDispatch<'_>) -> Result<ComputeArguments, Unresolved> {
        (**self).compute(dispatch)
    }

    fn urgent_compute(&self, program: usize, tier: Tier) {
        (**self).urgent_compute(program, tier)
    }

    fn urgent_pipeline(&self, description: usize, tier: Tier) {
        (**self).urgent_pipeline(description, tier)
    }

    fn image_heap(&self) -> Option<ID3D12DescriptorHeap> {
        (**self).image_heap()
    }

    fn ran(&self) -> StopsRead {
        (**self).ran()
    }

    fn learned_from_stop(&self) -> u64 {
        (**self).learned_from_stop()
    }

    fn texture_viewed(&self, viewed: &Viewed) {
        (**self).texture_viewed(viewed)
    }

    fn released(&self, resource: u64, address: u64) {
        (**self).released(resource, address)
    }

    fn read_title(&self, address: u64, bytes: u64) {
        (**self).read_title(address, bytes)
    }

    fn pending_lines(&self, last: usize, ran: usize) -> Vec<String> {
        (**self).pending_lines(last, ran)
    }

    fn pending_count(&self) -> usize {
        (**self).pending_count()
    }

    fn stopped(&self, stops: u64) -> bool {
        (**self).stopped(stops)
    }

    fn resource(&self, barrier: &Barrier) -> Option<Held> {
        (**self).resource(barrier)
    }

    fn opened_unordered(&self, resource: u64) {
        (**self).opened_unordered(resource)
    }

    fn refused_copy(&self, dst: &Viewed) {
        (**self).refused_copy(dst)
    }

    fn states(&self, resource: u64, parts: Parts) -> Vec<Option<u32>> {
        (**self).states(resource, parts)
    }

    fn owed(&self) -> Vec<Owed> {
        (**self).owed()
    }

    fn copied(&self, copy: &TextureCopy) -> Result<[ID3D12Resource; 2], Unresolved> {
        (**self).copied(copy)
    }

    fn probe(&self, draw: &Bindings) -> Option<Probe> {
        (**self).probe(draw)
    }
}

/// A texture and the barriers it needs, as [`barrier::transitions`] gives
/// them.
pub type Owed<T = ID3D12Resource> = (T, Vec<(u32, [u32; 2])>);

/// A probed draw ([`Resolve::probe`]).
pub struct Probe {
    /// Its number among the probed draws, from 1.
    pub n: u64,
    /// The line said of it before it runs.
    pub line: String,
    /// Each texture whose texels are read right after it: what the texel
    /// line calls it, the texture, the subresource read and the legacy state
    /// it is in, which it is left in.
    pub textures: Vec<(String, ID3D12Resource, u32, D3D12_RESOURCE_STATES)>,
}

/// One texture's probe texels, copied in the host list after its draw
/// and read once the list has run.
struct Probed {
    n: u64,
    description: usize,
    what: String,
    /// The subresource read, whole.
    buffer: ID3D12Resource,
    image: ProbedImage,
}

/// The shape of a probed texture's read-back image.
#[derive(Clone, Copy)]
struct ProbedImage {
    points: [(u32, u32); PROBE_POINTS],
    width: u32,
    height: u32,
    row_pitch: usize,
    /// Bytes of one texel.
    texel_bytes: usize,
    /// Bytes of the whole image.
    total: usize,
}

/// What the host holds for the resource a recorded barrier names.
pub enum Held {
    /// The host resource, each subresource in the state [`Resolve::states`]
    /// says.
    Made(ID3D12Resource),
    /// None yet: the resolver noted the states the barrier leaves, and the
    /// moves to them are [`Resolve::owed`] once a view has the resource made.
    NotYet,
}

/// A host pipeline and the root signature it was made over.
pub struct Pipeline {
    /// The pipeline state a draw sets.
    pub state: ID3D12PipelineState,
    /// The root signature `state` was made over, set with it.
    pub root: ID3D12RootSignature,
    /// Whether that is a draw's wide one
    /// ([`draw::root_signature`](super::draw::root_signature)), which a
    /// draw binds every region of [`Arguments::memory`] for and not the
    /// first two alone; false for a compute program's pipeline.
    pub wide: bool,
    /// Whether the draw waited for it to compile (§9.6), or is the first
    /// that finds it made on a compile worker.
    pub waited: bool,
    /// A mesh pipeline's compute pipeline of its waves; `None` for every
    /// other pipeline.
    pub waves: Option<WavesPipeline>,
    /// A compute program's shape tables, when its entry reads them from
    /// buffers (§12.4 step 36), bound with it; `None` for every other
    /// pipeline.
    pub tables: Option<ShapeTableBuffer>,
    /// Whether its entry reads a program's learned commits through a table
    /// ([`ComputeArguments::learned`]): a compute program's wide one
    /// that DXC compiled, as FXC's text has none (§12.4 step 123).
    pub reads_learned: bool,
}

/// A mesh pipeline's compute pipeline of its waves
/// (`anaconda_shader::Lowered::mesh_waves`) and the compute root signature
/// it was made over ([`draw::mesh_root_signature`](super::draw::mesh_root_signature)).
#[derive(Clone)]
pub struct WavesPipeline {
    /// The compute pipeline state a mesh pass sets before its dispatch.
    pub state: ID3D12PipelineState,
    /// The root signature `state` was made over.
    pub root: ID3D12RootSignature,
}

/// The shader inputs of a mesh draw ([`Resolve::mesh_arguments`]).
pub struct MeshArguments {
    /// What both stages of every pass read, as a draw's: `launch` is the
    /// first pass's block.
    pub draw: Arguments,
    /// The buffer the waves of each pass are written to, at
    /// [`COMPUTE_WAVES_ROOT`], and read from, at [`WAVES_ROOT`]: in the
    /// unordered access state between passes, held by the resolver until
    /// [`Resolve::ran`], and as large as the largest pass needs.
    pub waves: ID3D12Resource,
    /// Each pass in order
    /// (`anaconda_memory::list::resolve::mesh_passes`): its launch block
    /// (`anaconda_shader::wide_draw_launch`) and its groups.
    pub passes: Vec<MeshPass>,
}

/// One host pass of a mesh draw, or of a compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshPass {
    /// The GPU address of its launch block, whose tail names its first
    /// group.
    pub launch: u64,
    /// Its groups: for a mesh draw two waves each dispatched and one
    /// instance each drawn, for a dispatch one wave each.
    pub groups: u32,
}

/// The host pipeline and shader inputs of a dispatch
/// ([`Resolve::compute`]), bound over
/// [`draw::compute_root_signature`](super::draw::compute_root_signature)
/// of its entry's regions.
pub struct ComputeArguments {
    /// The compute program's pipeline state and that root signature, kept
    /// until the GPU has run the list.
    pub pipeline: Pipeline,
    /// The buffer placed over the title region the waves read and write,
    /// in the common state outside the dispatch.
    pub region: ID3D12Resource,
    /// The region's GPU address, bound as a UAV at the first of
    /// [`COMPUTE_WRITABLE_MEMORY_ROOTS`] and again for each region after
    /// it not given, at that region's root there.
    pub memory: u64,
    /// The regions after the first, holding the view heap, the other
    /// tables and the buffers the program's table slots name that the ones
    /// before do not (compute replay plan D;
    /// `anaconda_memory::list::resolve::dispatch_regions`), fewer than
    /// `regions`: each the buffer placed over it, in the common state
    /// outside the dispatch, and its GPU address, bound in order at the
    /// roots after the first in [`COMPUTE_WRITABLE_MEMORY_ROOTS`].
    pub more: Vec<(ID3D12Resource, u64)>,
    /// The regions the pipeline's entry is given
    /// (`anaconda_shader::Lowered::memory_regions`): three, or eight for a
    /// wide entry (docs/shader-draw-form.md §12.4 step 46). That many of
    /// [`COMPUTE_WRITABLE_MEMORY_ROOTS`] are bound, as many as its root
    /// signature has.
    pub regions: usize,
    /// The buffer the waves of each pass run in, at [`COMPUTE_WAVES_ROOT`]:
    /// in the unordered access state, held by the resolver until
    /// [`Resolve::ran`], as large as the largest pass needs.
    pub waves: ID3D12Resource,
    /// The entry's `stops` counters, at [`COMPUTE_STOPS_ROOT`].
    pub stops: u64,
    /// Each pass in order
    /// (`anaconda_memory::list::resolve::compute_passes`): its launch block
    /// (`anaconda_shader::compute_pass_launches`) and its groups.
    pub passes: Vec<MeshPass>,
    /// The table of the program's images in [`Resolve::image_heap`], by its
    /// GPU handle, bound at [`COMPUTE_IMAGE_ROOT`]; `None` for a program
    /// that names none.
    pub images: Option<u64>,
    /// The table of the program's learned commits a wide entry reads, there
    /// too, bound at [`COMPUTE_LEARNED_ROOT`]; `None` for a default entry
    /// (docs/shader-draw-form.md §12.4 step 123).
    pub learned: Option<u64>,
    /// The GPU address of each of those commits, in the common state until
    /// the dispatch reads it: none lies in a region the dispatch is given.
    pub learned_read: Vec<u64>,
    /// The textures of those it stores to, in the unordered access state.
    pub stored: Vec<ID3D12Resource>,
    /// The named table slots passed over with no region, their buffer in
    /// no held commit (`anaconda_memory::list::resolve::without_unheld`,
    /// `Hatch::SlotInNoCommitPassedOver`).
    pub slots_passed_over: u64,
    /// What the dispatch's heap records were given
    /// (docs/shader-draw-form.md §12.4 step 52).
    pub heap_records: HeapRecordCounts,
    /// What the program's entry assumes and was given, for the made
    /// dispatch.
    pub assumes: MadeDispatch,
}

/// What a made dispatch's view heap records at its root constants' indexes
/// were given (docs/shader-draw-form.md §12.4 step 52,
/// `anaconda_memory::list::resolve::heap_record_regions`), or, summed, an
/// execute's or a run's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapRecordCounts {
    /// Regions given for the records' buffers.
    pub regions: u64,
    /// Records over held memory whose buffer was given part of its span,
    /// or none of it for a low-half base an earlier region would misread
    /// (`Hatch::HeapRecordPartlyGiven`).
    pub partly: u64,
    /// Records not taken as a buffer: no host record there (a null view, which
    /// needs no region, too), not read, past the records read, or a base in
    /// no held commit.
    pub not_given: u64,
}

impl HeapRecordCounts {
    /// Adds `other`'s counts.
    fn add(&mut self, other: HeapRecordCounts) {
        self.regions += other.regions;
        self.partly += other.partly;
        self.not_given += other.not_given;
    }

    /// Every count, summed: whether the totals line is due.
    fn total(&self) -> u64 {
        self.regions + self.partly + self.not_given
    }
}

/// The GPU addresses of the buffers behind the parameters of
/// [`draw::root_signature`](super::draw::root_signature).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arguments {
    /// The regions of title memory the draw reads, the dwords of each raw,
    /// read at [`DRAW_MEMORY_ROOTS`], and by a mesh draw's waves at
    /// [`MESH_MEMORY_ROOTS`] (docs/shader-draw-form.md §12.4 steps 86 and
    /// 93): each an address in the buffer placed over that
    /// region's allocation (`TitleHeaps::use_at`). The second is a
    /// descriptor table's. One not given, as each after it of a pipeline
    /// that is not wide, is the first again (a root SRV
    /// cannot be null), and the launch block gives it 0 dwords, so no read
    /// reaches it.
    pub memory: [u64; COMPUTE_REGIONS],
    /// The launch block (`anaconda_shader::Layout::launch`), read at
    /// [`LAUNCH_ROOT`]: its tail says which console addresses `memory`
    /// holds and how many dwords.
    pub launch: u64,
    /// The vertex entry's stop counters, written at [`VERTEX_STOPS_ROOT`].
    /// The draw is asked for by them ([`Resolve::stopped`]).
    pub vertex_stops: u64,
    /// The pixel entry's stop counters, written at [`PIXEL_STOPS_ROOT`].
    pub pixel_stops: u64,
    /// A geometry entry's stop counters, one per
    /// `anaconda_shader::GeometryStop` (read back with
    /// `GeometryStop::outcome`), written at [`GEOMETRY_STOPS_ROOT`]; unread
    /// by a pipeline with no geometry entry.
    pub geometry_stops: u64,
    /// Whether the launch SGPRs come from an assumed map
    /// (`Hatch::ShaderApproximate`).
    pub approximate: bool,
    /// Whether the vertex entry fetches its inputs, as the host writes
    /// the fetch (`Hatch::VertexFetchAssumed`).
    pub fetch_assumed: bool,
    /// Whether the pixel entry interpolates, runs its pixel's whole quad or
    /// is marked for waves of 32 lanes: what its wave is launched with is
    /// assumed (`Hatch::InterpolationAssumed`).
    pub interpolation_assumed: bool,
    /// Whether the draw's targets' earlier contents count and are not
    /// carried (`Hatch::PlaceholderTexture`).
    pub placeholder: bool,
    /// Whether the draw reads a texture loaded from title memory
    /// (`Hatch::TextureLoadAssumed`).
    pub loaded: bool,
    /// Whether the draw reads an image it was given by a sample that picks
    /// its levels (`Hatch::SampleFootprintAssumed`).
    pub footprint_assumed: bool,
    /// Whether the pixel entry stores in a draw whose depth or
    /// stencil test may reject a pixel (`Hatch::PixelStoreDepthAssumed`).
    pub store_depth_assumed: bool,
    /// Whether the first render target is cleared to
    /// [`PLACEHOLDER_FILL`] before the draw: only for a placeholder draw,
    /// behind `ANACONDA_PLACEHOLDER_FILL`.
    pub fill: bool,
    /// The tables of the images the vertex entry, or a mesh draw's waves,
    /// and the pixel entry name, in [`Resolve::image_heap`] by their GPU
    /// handles: bound at [`VERTEX_IMAGE_ROOT`], or the waves' at
    /// [`COMPUTE_IMAGE_ROOT`], and at [`IMAGE_ROOT`]. `None` for an entry
    /// that names none.
    pub images: [Option<u64>; 2],
    /// The textures of the images the pixel entry stores to, each in the
    /// unordered access state: each gets a barrier after the draw.
    pub stored: Vec<ID3D12Resource>,
    /// The region of title memory the vertex or pixel entry stores to, one
    /// of `memory`'s, written at [`WRITTEN_ROOT`] (docs/shader-draw-form.md
    /// §12.4 steps 130 and 138); `None` for a draw with no such entry, or one
    /// that could not be given it, whose launch block then names none.
    pub written: Option<WrittenRegion>,
    /// The commits draws' stops named, which its entries that learn read;
    /// `None` for a draw with no such entry.
    pub learned: Option<DrawsLearned>,
    /// The named table slots of a draw given a list of regions whose buffer
    /// it does not hold to its end (`Hatch::SlotInNoCommitPassedOver`).
    pub slots_passed_over: u64,
}

/// What a draw binds of the commits draws' stops named
/// ([`Arguments::learned`], docs/shader-draw-form.md §12.4 step 134): many
/// draws of an execute share one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawsLearned {
    /// The table of their views in [`Resolve::image_heap`], by its GPU handle,
    /// bound at the first of [`DRAW_LEARNED_ROOTS`], and for a mesh draw's
    /// waves of [`MESH_LEARNED_ROOTS`].
    pub table: u64,
    /// The GPU address of the list the waves search
    /// (`anaconda_shader::learned_list`), bound at the second: no other
    /// table's is at it.
    pub list: u64,
    /// The GPU address of each of those commits, in the common state until a
    /// draw reads it.
    pub read: Arc<[u64]>,
}

/// A region of title memory a draw stores to
/// ([`Arguments::written`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrittenRegion {
    /// A buffer over all of it, in the common state before the draw and
    /// after it, and not the one any other use of the region reads or writes
    /// (`TitleMemory::writer`).
    pub buffer: ID3D12Resource,
    /// Its title address and bytes.
    pub base: u64,
    pub len: u64,
}

impl WrittenRegion {
    /// Whether the region holds any of the `bytes` at title address `at`.
    // shortcut: by title address alone, so counts stored through one view of
    // a pool page and read through another are not waited for, as with a
    // dispatch's; compare the commits' pool pages (`HeldCommit::pages`) once
    // a run shows such an argument.
    fn meets(&self, at: u64, bytes: u64) -> bool {
        at < self.base.saturating_add(self.len) && self.base < at.saturating_add(bytes)
    }
}

/// Lines [`log_some`] prints in a run, at most.
const LOGGED_MOST: u32 = 64;

/// Logs `line`, for the first [`LOGGED_MOST`] calls of a run only: what
/// the replay recorded into its host lists, for a run's notes.
fn log_some(line: String) {
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < LOGGED_MOST {
        eprintln!("[graphics] replay: {line}");
    }
}

/// The indirect mesh reads of an x not 0 logged in a run of each kind,
/// those after GPU work and those of counts the CPU left
/// ([`Host::mesh_read`]).
const MESH_READS_LOGGED: u32 = 32;

/// Logs, once a run for each description and reason, why the host
/// refused a draw of `description` that decoded whole: which step of the
/// resolver each description reaches.
fn log_refused(description: usize, why: Unresolved) {
    static LOGGED: Mutex<BTreeSet<(usize, u32)>> = Mutex::new(BTreeSet::new());
    if LOGGED.lock().unwrap().insert((description, why as u32)) {
        eprintln!("[graphics] replay: description {description}: a draw refused: {why:?}");
    }
}

/// Logs why the host refused a draw or mesh dispatch of `description`
/// ([`log_refused`]) and, the first time it did because the pipeline
/// still compiles, has `resolve` raise the pipeline's entries in the
/// compile queue to `tier` (docs/shader-draw-form.md §12.4 steps 51 and
/// 70).
fn note_refused(
    urgent: &mut UrgentMarks,
    resolve: &dyn Resolve,
    description: usize,
    why: Unresolved,
    tier: Tier,
) {
    log_refused(description, why);
    if urgent.refused_compiling(description, why) {
        resolve.urgent_pipeline(description, tier);
    }
}

/// Adds `new` to the run's `refused` `what` (draws, dispatches, barrier
/// records or the pipeline view of count-refused indirect mesh dispatches)
/// and, each time the total passes a power of two or a late step
/// ([`passed_log_mark`]), logs them ([`log_refused_totals`]): a run that
/// refuses millions logs a few dozen lines, not thousands (run 226), and
/// its last line is at most a step behind.
fn log_totals(
    what: &str,
    refused: &mut Tally,
    new: &Tally,
    marked: Option<&[AtomicU64; MARKED_SLOTS]>,
    also: &str,
) {
    let before = refused.total();
    refused.merge(new);
    if passed_log_mark(before, refused.total()) {
        log_refused_totals(what, refused, marked, also);
    }
}

/// Logs the run's `refused` `what` by reason, most first, with the
/// [`Unresolved::State`] ones of draws split by kind and the
/// [`Unresolved::Marked`] ones counted at each list slot that marked before
/// them, so those counts may add up to more than the refusals (§12.4 step
/// 129): which gap drops the most work (run 140: 75,778 dropped, each
/// reason logged once). The line ends with `also`.
fn log_refused_totals(
    what: &str,
    refused: &Tally,
    marked: Option<&[AtomicU64; MARKED_SLOTS]>,
    also: &str,
) {
    let mut reasons: Vec<_> = refused.reasons().collect();
    reasons.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let reasons: Vec<_> = reasons
        .iter()
        .map(|(why, n)| format!("{why:?} {n}"))
        .collect();
    let state: Vec<_> = Refusal::NAMES
        .iter()
        .zip(&STATE_REFUSED)
        .map(|(name, n)| (name, n.load(Ordering::Relaxed)))
        .filter(|&(_, n)| n != 0 && what == "draws")
        .map(|(name, n)| format!("{name} {n}"))
        .chain(sample_masks_said().filter(|_| what == "draws"))
        .collect();
    let marked: Vec<_> = marked
        .into_iter()
        .flat_map(|counts| counts.iter().enumerate())
        .map(|(slot, n)| (slot, n.load(Ordering::Relaxed)))
        .filter(|&(_, n)| n != 0)
        .map(|(slot, n)| format!("{slot} {n}"))
        .collect();
    let mesh_stale = match what {
        "draws" => format!(
            "; MeshIndirectStale by first staler: {}",
            mesh_stale_said(&MESH_STALE_BY)
        ),
        "dispatches" => format!(
            "; ComputeIndirectStale by first staler: {}",
            mesh_stale_said(&COMPUTE_STALE_BY)
        ),
        _ => String::new(),
    };
    eprintln!(
        "[graphics] replay: {what} refused so far {}: {}; State by kind: {}; Marked by list slot: {}{mesh_stale}{also}",
        refused.total(),
        reasons.join(", "),
        state.join(", "),
        marked.join(", ")
    );
}

/// The colour `ANACONDA_PLACEHOLDER_FILL` fills a placeholder target with:
/// opaque magenta, which no untouched texture holds, so a capture shows
/// which pixels the draws wrote.
pub const PLACEHOLDER_FILL: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// Resolves nothing: what a run uses until each answer is proven.
pub struct Unproven;

impl Resolve for Unproven {}

/// Replays recorded lists on a GPU's queue. The fields drop in order, the
/// GPU last, after everything made on it; after a host failure the drop
/// first waits for the queue to go idle.
pub struct Replayer {
    commands: Commands,
    event: Event,
    /// Shared with what reads the last execute's query results.
    resolve: Arc<dyn Resolve>,
    /// What a refused barrier left out of step, across executes.
    stale: Stale,
    /// Why the host can replay no more, once a D3D12 call failed: a list
    /// may be left open or the device removed, so nothing is tried again.
    /// With it, the pipelines of the list that failed: the queue may have
    /// taken that list before the failure, so they are kept until the
    /// drop, which waits for the queue to go idle first.
    failed: Option<(String, Vec<Pipeline>)>,
    /// The host queries, and which of them count each query of the title.
    counts: Arc<Counts>,
    queries: Queries<Arc<Part>>,
    /// The host queries each resolve of the last execute reads, until
    /// [`Replayer::query_results`] takes them.
    resolves: Vec<Resolved>,
    gpu: Arc<GpuContext>,
    /// The lines [`Replayer::log_new`] printed, each printed once.
    logged: HashSet<String>,
    /// Draws refused so far in the run, by reason, for [`log_totals`].
    refused: Tally,
    /// Barrier records refused so far in the run, by reason.
    barriers_refused: Tally,
    /// Texture copies refused so far in the run, by reason.
    copies_refused: Tally,
    /// The texture copies logged so far in the run.
    copies_logged: FirstCopies,
    /// Dispatches refused so far in the run, by reason.
    dispatches_refused: Tally,
    /// Indirect mesh dispatches refused for their count so far in the run,
    /// by the pipeline reason they would meet next
    /// (`Executed::mesh_indirect_pipelines`): a second view of draws
    /// [`Self::refused`] counts, not more.
    mesh_indirect_pipelines: Tally,
    /// Direct mesh dispatches refused so far in the run, by reason: a view
    /// of draws [`Self::refused`] counts, apart from other draws.
    mesh_direct_refused: Tally,
    /// Indirect mesh dispatches refused so far in the run, by reason, as
    /// [`Self::mesh_direct_refused`].
    mesh_indirect_refused: Tally,
    /// Indirect dispatches whose count read 0 so far in the run, and the
    /// mesh ones among them.
    indirect_empty: (u64, u64),
    /// Indirect mesh reads of an x not 0 logged so far in the run: of
    /// counts the CPU left, and after GPU work.
    mesh_reads_logged: [u32; 2],
    /// How many refused dispatches of each compute program were logged for
    /// each reason.
    dispatches_logged: FirstDispatches,
    /// The draws refused before the host that were logged.
    draws_logged: FirstDraws,
    /// The descriptions whose refused indirect mesh dispatch was logged.
    mesh_indirects_logged: FirstMeshIndirects,
    /// Indirect arguments refused so far in the run, by reason: each
    /// reason is logged the first time.
    indirect_refused: Tally,
    /// The kinds of indirect dispatch whose first count of 0 was logged.
    empty_logged: BTreeSet<IndirectKind>,
    /// Host lists split so far in the run ([`Recorder::split`]).
    list_splits: u64,
    /// What made dispatches' heap records were given so far in the run
    /// (docs/shader-draw-form.md §12.4 step 52).
    heap_records: HeapRecordCounts,
    /// How many times each buffer was logged as left stale.
    stalings_logged: FirstStalings,
    /// The first stalers each mesh arguments buffer was logged refused
    /// stale by.
    mesh_stalers_logged: FirstStalings,
    /// The first stalers each compute arguments buffer was logged refused
    /// stale by.
    compute_stalers_logged: FirstStalings,
    /// The writers of unknown writes logged as staling every open buffer.
    unknown_writers_logged: FirstUnknownWriters,
    /// The compute programs of dispatches refused for stale indirect
    /// arguments: replay never asks for their pipelines (§12.4 step 39).
    indirect_stale_programs: HashSet<usize>,
    /// The mesh pipeline descriptions of draws refused for stale
    /// arguments: replay never asks for their pipelines either.
    mesh_stale_descriptions: HashSet<usize>,
    /// The programs and descriptions a mesh draw waits on, marked urgent.
    urgent: UrgentMarks,
    /// The waits for each execute's host lists to run, so far in the run.
    gpu_waits: GpuWaits,
    /// The last execute's host list, while the GPU may still run it.
    pending: Option<Pending>,
    /// The fence value of the twins' copy job sent before this execute's
    /// lists (docs/shader-draw-form.md §12.4 step 67.5): the execute's
    /// settle waits for it too, so no heap closes or frees under a copy.
    copied_in: Option<u64>,
    /// What the stops of lists settled since the last execute returned
    /// say, which the next one reports.
    stops_unreported: StopsRead,
    /// As `stops_unreported`, the dispatches whose stop taught their
    /// program a held commit (§12.4 step 56).
    learned_unreported: u64,
}

/// The host queries behind each query of one resolve, `None` for a query
/// whose count is not known.
type Resolved = Arc<Vec<Option<Vec<Arc<Part>>>>>;

/// An execute's host list the GPU may still be running, and what waits
/// for it to have run ([`Replayer::settle`]).
struct Pending {
    /// The fence value of the list the execute submitted at its end;
    /// `None` when it submitted none there, so nothing of it is in flight.
    value: Option<u64>,
    /// The pipelines its lists name: a list holds no reference to them.
    kept: Vec<Pipeline>,
    /// The textures probed after their draws, read once it has run.
    probes: Vec<Probed>,
    /// The `stops` buffer of each dispatch made since its last wait.
    unwaited: Vec<u64>,
    /// The host queries it began.
    parts: Vec<Arc<Part>>,
    /// The host queries each of its resolves reads.
    resolves: Vec<Resolved>,
    /// What the execute made, for the slow wait's line.
    executed: Executed,
    /// Lists the execute split.
    splits: u64,
    /// Its made pieces a wait inside it showed to have run
    /// ([`Resolve::pending_count`]).
    ran: usize,
}

impl Replayer {
    /// A replayer on `gpu`'s queue that asks `resolve` what a recording
    /// does not name, taking work whose writes are not known under the old
    /// rule when `unknown_stales` (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`).
    pub fn new(
        gpu: Arc<GpuContext>,
        resolve: Box<dyn Resolve>,
        unknown_stales: bool,
    ) -> Result<Replayer, String> {
        Ok(Replayer {
            commands: Commands::new(gpu.device(), REPLAY_SLOTS)?,
            event: Event::new()?,
            resolve: resolve.into(),
            stale: Stale::with_unknown_stales(unknown_stales),
            failed: None,
            counts: Counts::new(gpu.device())?,
            queries: Queries::default(),
            resolves: Vec::new(),
            gpu,
            logged: HashSet::new(),
            refused: Tally::default(),
            barriers_refused: Tally::default(),
            copies_refused: Tally::default(),
            copies_logged: FirstCopies::default(),
            dispatches_refused: Tally::default(),
            mesh_indirect_pipelines: Tally::default(),
            mesh_direct_refused: Tally::default(),
            mesh_indirect_refused: Tally::default(),
            indirect_empty: (0, 0),
            mesh_reads_logged: [0; 2],
            dispatches_logged: FirstDispatches::default(),
            draws_logged: FirstDraws::default(),
            mesh_indirects_logged: FirstMeshIndirects::default(),
            indirect_refused: Tally::default(),
            empty_logged: BTreeSet::new(),
            list_splits: 0,
            heap_records: HeapRecordCounts::default(),
            stalings_logged: FirstStalings::default(),
            mesh_stalers_logged: FirstStalings::default(),
            compute_stalers_logged: FirstStalings::default(),
            unknown_writers_logged: FirstUnknownWriters::default(),
            indirect_stale_programs: HashSet::new(),
            mesh_stale_descriptions: HashSet::new(),
            urgent: UrgentMarks::default(),
            gpu_waits: GpuWaits::default(),
            pending: None,
            copied_in: None,
            stops_unreported: StopsRead::default(),
            learned_unreported: 0,
        })
    }

    /// The context the lists are replayed on.
    pub fn gpu(&self) -> &Arc<GpuContext> {
        &self.gpu
    }

    /// Whether the replay has ended for a failure: nothing more is sent.
    pub fn has_failed(&self) -> bool {
        self.failed.is_some()
    }

    /// Queue work sent before the next execute's lists signals `value`:
    /// that execute's settle waits for it, also when it submits no list.
    pub fn copies_sent(&mut self, value: u64) {
        self.copied_in = self.copied_in.max(Some(value));
    }

    /// The waits for each execute's host lists to run, so far in the run.
    pub fn gpu_waits(&self) -> GpuWaits {
        self.gpu_waits
    }

    /// Host lists split so far in the run, so a dispatch could write a
    /// region its list's draws, or a dispatch's table of learned commits,
    /// read, or a dispatch or draw had room in a list.
    pub fn list_splits(&self) -> u64 {
        self.list_splits
    }

    /// The compute programs of dispatches refused for stale indirect
    /// arguments so far in the run.
    pub fn indirect_stale_programs(&self) -> &HashSet<usize> {
        &self.indirect_stale_programs
    }

    /// The mesh pipeline descriptions of draws refused for stale arguments
    /// so far in the run.
    pub fn mesh_stale_descriptions(&self) -> &HashSet<usize> {
        &self.mesh_stale_descriptions
    }

    /// How many compute programs and mesh pipeline descriptions were
    /// marked urgent so far in the run.
    pub fn urgent_marks(&self) -> usize {
        self.urgent.len()
    }

    /// The indirect argument buffers replay follows and the refusals that
    /// staled them, so far in the run ([`Stale::written_counts`]).
    pub fn written_counts(&self) -> WrittenCounts {
        self.stale.written_counts()
    }

    /// Lets go of what replay keeps for each resource in `released`, the
    /// committed resources the title released for good, and gives back
    /// what keeps their records and memory, to drop once every held write
    /// before them is made. Called with the last execute settled, so the
    /// GPU has run every list that could name them. After a failure only
    /// the replay's own state goes: what the GPU holds is left, as its
    /// state is unknown.
    pub fn released(&mut self, released: Vec<Released>) -> Vec<Box<dyn Send>> {
        released
            .into_iter()
            .map(|r| {
                self.stale.released(r.resource, r.address);
                if self.failed.is_none() {
                    self.resolve.released(r.resource, r.address);
                }
                r.keep
            })
            .collect()
    }

    /// Replays `lists` in order into one host list, or several where a
    /// wait or the bound on one cuts it (docs/shader-draw-form.md §12.4
    /// steps 82 and 111), once the last execute's lists have run
    /// ([`Replayer::settle`]), and returns once they are submitted: the GPU
    /// may still be running the last, until the next settle. Nothing is
    /// submitted when nothing was made: no draw, clear, barrier or copy. The stop
    /// reasons reported are those of the lists settled since the last
    /// execute returned (this one's, when it submitted nothing at its end).
    /// After a host failure, logged once, every draw, clear, barrier and
    /// copy that reaches the host is refused for [`Unresolved::Host`].
    pub fn execute(&mut self, lists: &[&Recording]) -> Executed {
        // The resolver's rings, the staleness and the stops the replay
        // reads are then as they were when an execute blocked to its end.
        self.settle(WaitCaller::Execute);
        if self.failed.is_some() {
            return refuse_all(lists);
        }
        let mut recorder = Recorder {
            commands: &mut self.commands,
            event: &mut self.event,
            gpu: &self.gpu,
            resolve: &*self.resolve,
            list: None,
            depth_bounds: NO_DEPTH_BOUNDS,
            read: Vec::new(),
            learned_read: None,
            kept: Vec::new(),
            failed: None,
            probes: Vec::new(),
            copies_logged: &mut self.copies_logged,
            dispatches_logged: &mut self.dispatches_logged,
            draws_logged: &mut self.draws_logged,
            mesh_indirects_logged: &mut self.mesh_indirects_logged,
            mesh_reads_logged: &mut self.mesh_reads_logged,
            indirect_refused: &mut self.indirect_refused,
            empty_logged: &mut self.empty_logged,
            stalings_logged: &mut self.stalings_logged,
            mesh_stalers_logged: &mut self.mesh_stalers_logged,
            compute_stalers_logged: &mut self.compute_stalers_logged,
            unknown_writers_logged: &mut self.unknown_writers_logged,
            indirect_stale_programs: &mut self.indirect_stale_programs,
            mesh_stale_descriptions: &mut self.mesh_stale_descriptions,
            urgent: &mut self.urgent,
            gpu_waits: &mut self.gpu_waits,
            submitted: None,
            unwaited: Vec::new(),
            stored_to: Vec::new(),
            ran: 0,
            splits: 0,
            passes_held: 0,
            slots_passed_over: 0,
            heap_records: HeapRecordCounts::default(),
            counts: &self.counts,
            queries: &mut self.queries,
            parts: Vec::new(),
            resolves: Vec::new(),
        };
        let executed = replay(lists, &mut recorder, &mut self.stale);
        // `kept` lives past the wait: in `pending` until the settle, or in
        // `failed` when the submit is not shown to have happened.
        let Recorder {
            list,
            kept,
            failed,
            probes,
            unwaited,
            ran,
            splits,
            slots_passed_over,
            heap_records,
            parts,
            resolves,
            ..
        } = recorder;
        // A failure the recorder saw is logged with its pieces already.
        let seen_inside = failed.is_some();
        self.list_splits += splits;
        self.log_new(&executed);
        self.indirect_empty.0 += executed.indirect_empty;
        self.indirect_empty.1 += executed.mesh_indirect_empty;
        let (empty, mesh_empty) = self.indirect_empty;
        log_totals(
            "draws",
            &mut self.refused,
            &executed.draws_refused,
            Some(&MARKED_REFUSED),
            &indirect_empty_said(empty, mesh_empty),
        );
        log_totals(
            "dispatches",
            &mut self.dispatches_refused,
            &executed.dispatches_refused,
            Some(&MARKED_DISPATCHES),
            "",
        );
        log_totals(
            "barrier records",
            &mut self.barriers_refused,
            &executed.barriers_refused,
            None,
            "",
        );
        log_totals(
            "texture copies",
            &mut self.copies_refused,
            &executed.copies_refused,
            Some(&MARKED_COPIES),
            "",
        );
        log_totals(
            "count-refused indirect mesh dispatches by pipeline",
            &mut self.mesh_indirect_pipelines,
            &executed.mesh_indirect_pipelines,
            None,
            "",
        );
        log_totals(
            "direct mesh dispatches",
            &mut self.mesh_direct_refused,
            &executed.mesh_direct_refused,
            Some(&MARKED_MESH[0]),
            "",
        );
        log_totals(
            "indirect mesh dispatches",
            &mut self.mesh_indirect_refused,
            &executed.mesh_indirect_refused,
            Some(&MARKED_MESH[1]),
            "",
        );
        let result = match (failed, list) {
            // The begin failed, so no list is open and nothing was made.
            (Some(e), _) => Err(e),
            // No list open: nothing was made, or a flush submitted it all
            // and waited for it.
            (None, None) => Ok(None),
            (None, Some(_)) => self.submit_list().map(Some),
        };
        match result {
            Ok(value) => {
                self.resolves.clone_from(&resolves);
                // Summed as `Executed` counts them: not on a host failure.
                let before = self.heap_records.total();
                self.heap_records.add(heap_records);
                if passed_log_mark(before, self.heap_records.total()) {
                    let so_far = self.heap_records;
                    eprintln!(
                        "[graphics] replay: heap records so far: regions given {}, partly given {}, not taken {}",
                        so_far.regions, so_far.partly, so_far.not_given
                    );
                }
                // A list submitted signals after the copy job sent before
                // it; with none, the job's own value is waited for.
                let value = value.max(self.copied_in.take());
                self.pending = Some(Pending {
                    value,
                    kept,
                    probes,
                    unwaited,
                    parts,
                    resolves,
                    executed,
                    splits,
                    ran,
                });
                if value.is_none() {
                    // Nothing in flight: settled now, as before.
                    self.settle(WaitCaller::Execute);
                }
                let stops = std::mem::take(&mut self.stops_unreported);
                Executed {
                    stops_reached: stops.reached,
                    step_limits_hit: stops.step_limits_hit,
                    query_results_unknown: executed.query_results_unknown + stops.query_results,
                    regions_learned_from_stop: std::mem::take(&mut self.learned_unreported),
                    slots_in_no_commit: slots_passed_over,
                    heap_records_partly: heap_records.partly,
                    heap_record_regions: heap_records.regions,
                    heap_records_not_given: heap_records.not_given,
                    ..executed
                }
            }
            Err(e) => {
                eprintln!("[graphics] replay: {e}; nothing more is replayed in this run");
                // The twins' copy job sent before this execute may still
                // run: waited for here, as no later settle will, so no
                // heap closes and no page is freed under it.
                if let Some(value) = self.copied_in.take() {
                    if let Err(e) = self.wait_timed(value) {
                        eprintln!("[graphics] replay: the VRAM twins' copy job: {e}");
                    }
                }
                self.log_failed_list(&executed, probes.len(), splits, None);
                log_pieces_at_end(seen_inside, &*self.resolve, ran);
                // The GPU may still write them, as `read_back` leaks its buffer.
                std::mem::forget(probes);
                self.failed = Some((e, kept));
                executed.host_failed()
            }
        }
    }

    /// Waits for the last execute's host list to run, if the GPU may
    /// still be running it, then does what waits for that. It logs its
    /// probed texels, and reads which of its dispatches stopped (a buffer a
    /// stopped dispatch wrote is stale for the next execute's reads) and
    /// which of its host queries counted a draw that did. Then it lets the
    /// resolver free its rings ([`Resolve::ran`]) and drops its pipelines.
    /// The stop reasons, and how many query results they leave not known,
    /// are kept for the next execute to report. Every user of the replayer's
    /// state calls it first: the next execute, the frame's read-back, a
    /// heap's close ([`super::title_memory`]) and the drop. A failed wait
    /// ends the replay as a failed submit does. The wait is counted as
    /// `caller`'s.
    pub fn settle(&mut self, caller: WaitCaller) {
        let Some(Pending {
            value,
            kept,
            probes,
            unwaited,
            parts,
            resolves,
            executed,
            splits,
            ran,
        }) = self.pending.take()
        else {
            return;
        };
        if let Some(value) = value {
            let started = Instant::now();
            match self.wait_timed(value) {
                Ok(waited) => self.count_wait(caller, waited, &executed, probes.len(), splits, ran),
                Err(e) => {
                    eprintln!("[graphics] replay: {e}; nothing more is replayed in this run");
                    let waited = Some(started.elapsed());
                    self.log_failed_list(&executed, probes.len(), splits, waited);
                    log_pieces(&*self.resolve, FAILED, ran);
                    // The GPU may still write them, as `read_back` leaks its buffer.
                    std::mem::forget(probes);
                    self.failed = Some((e, kept));
                    return;
                }
            }
        }
        probes.iter().for_each(log_texels);
        // Read before `ran` frees them.
        let stopped: Vec<bool> = unwaited.iter().map(|&s| self.resolve.stopped(s)).collect();
        for (buffer, (program, by)) in self.stale.stops_read(&stopped) {
            log_staling(&mut self.stalings_logged, buffer, program, by);
        }
        let stopped = |part: &Arc<Part>| part.stopped(&*self.resolve);
        // Every part: a later execute may resolve its query.
        for part in &parts {
            stopped(part);
        }
        let results = resolves.iter().flat_map(|resolved| resolved.iter());
        let unknown = results.filter(|parts| parts.iter().flatten().any(stopped));
        self.stops_unreported.query_results += unknown.count() as u64;
        self.stops_unreported += self.resolve.ran();
        self.learned_unreported += self.resolve.learned_from_stop();
    }

    /// What reads the results of each resolve of the last execute, in
    /// order, once the work submitted so far has run: none is known if the
    /// GPU did not get there. Each is given once. They take the resolver's
    /// locks, never this replayer's, which a settle holds while it waits for
    /// one of them to read a draw's stops.
    pub fn query_results(&mut self) -> Vec<ReadSamples> {
        let submitted = self.gpu.queue().timeline().sent();
        let read = |resolved: Resolved| -> ReadSamples {
            let (gpu, counts) = (self.gpu.clone(), self.counts.clone());
            let resolve = self.resolve.clone();
            Box::new(move || {
                let reached = gpu.queue().timeline().completed();
                if reached < submitted || reached == FENCE_REMOVED {
                    return vec![Err(Unknown::NotCounted); resolved.len()];
                }
                counts.read(&resolved, &*resolve)
            })
        };
        std::mem::take(&mut self.resolves)
            .into_iter()
            .map(read)
            .collect()
    }

    /// What the stops of the lists settled since the last execute
    /// returned say, which the next execute would report otherwise.
    pub fn take_stops(&mut self) -> StopsRead {
        std::mem::take(&mut self.stops_unreported)
    }

    /// Logs, once each in the run, every reason `executed` refused a draw,
    /// clear, barrier record or texture copy for, and every resource a
    /// refused barrier left out of step, with the layout its host texture
    /// was left in.
    fn log_new(&mut self, executed: &Executed) {
        let refused = [
            ("draw", &executed.draws_refused),
            ("clear", &executed.clears_refused),
            ("barrier record", &executed.barriers_refused),
            ("texture copy", &executed.copies_refused),
        ];
        let reasons = refused.into_iter().flat_map(|(what, tally)| {
            tally
                .reasons()
                .map(move |(why, _)| format!("a {what} refused: {why:?}"))
        });
        let left = self.stale.left_lines();
        let lost = self.stale.lost().then(|| {
            "a barrier call was not recorded: every resource is out of step for the rest of the run"
                .to_string()
        });
        for line in reasons.chain(left).chain(lost).collect::<Vec<_>>() {
            if self.logged.insert(line.clone()) {
                eprintln!("[graphics] replay: {line}");
            }
        }
    }

    /// The pixels of `texture`, which is in the legacy `state` and is left
    /// in it: copied to a read-back buffer after the work submitted so far,
    /// and read once the GPU has run the copy. Only a 2D 8-bit RGBA texture
    /// of one sample is read, its first subresource. A host failure here
    /// ends the replay as one in [`Replayer::execute`] does.
    pub fn read_back(
        &mut self,
        texture: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<Frame, String> {
        self.settle(WaitCaller::ReadBack);
        if let Some((e, _)) = &self.failed {
            return Err(format!("nothing is replayed after {e}"));
        }
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        if !RGBA8_FORMATS.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
            return Err(format!(
                "format {} with {} samples is not one 8-bit RGBA sample",
                desc.Format.0, desc.SampleDesc.Count
            ));
        }
        let device = self.gpu.device();
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: the description and out pointers outlive the call.
        unsafe {
            device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut total),
            )
        };
        // shortcut: a read-back buffer for each frame read; keep one when
        // frames are read every frame, not only the captured ones.
        let buffer = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(total),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        let copied = self.copy(texture, state, &buffer, footprint);
        if let Err(e) = copied {
            eprintln!("[graphics] replay: {e}; nothing more is replayed in this run");
            self.failed = Some((e.clone(), Vec::new()));
            // The copy was not shown to have run: the GPU may still write
            // the buffer, which the list holds no reference to. Leaked
            // rather than released in flight, as `drop` leaks `kept`.
            std::mem::forget(buffer);
            return Err(e);
        }
        let mut mapped = std::ptr::null_mut();
        let all = D3D12_RANGE {
            Begin: 0,
            End: total as usize,
        };
        // SAFETY: a read-back buffer the GPU is done with (the copy was
        // waited on); the range is the whole buffer.
        unsafe { buffer.Map(0, Some(&all), Some(&mut mapped)) }
            .map_err(|e| format!("cannot map the read-back buffer: {e}"))?;
        // SAFETY: the mapping holds `total` bytes until the unmap below.
        let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize) };
        let frame = Frame::from_rows(
            desc.Width as u32,
            desc.Height,
            footprint.Footprint.RowPitch as usize,
            &bytes[footprint.Offset as usize..],
        );
        // SAFETY: mapped above.
        unsafe { buffer.Unmap(0, None) };
        frame.ok_or_else(|| "the read-back rows do not fit their buffer".into())
    }

    /// Records, submits and waits for the copy of `texture`, in `state`,
    /// into `buffer` at `footprint`.
    fn copy(
        &mut self,
        texture: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
        buffer: &ID3D12Resource,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> Result<(), String> {
        let list = self.commands.begin(self.gpu.queue().timeline())?.clone();
        record_owed(&list, &*self.resolve);
        // SAFETY: the list is open; the texture and buffer outlive the
        // wait in `submit`, and the texture is in `state`.
        unsafe { record_copies(&list, texture, 0, state, buffer, &[(footprint, None)]) };
        let value = self.submit_list()?;
        self.gpu.queue().timeline().wait(value, &mut self.event)
    }

    /// Blocks until the GPU reaches `value`, timed: how long it took.
    fn wait_timed(&mut self, value: u64) -> Result<Duration, String> {
        let start = Instant::now();
        self.gpu.queue().timeline().wait(value, &mut self.event)?;
        Ok(start.elapsed())
    }

    /// Counts `caller`'s wait of `waited` for the host list of `executed`,
    /// which copied `probes` textures and was split `splits` times, its
    /// first `ran` pieces shown to have run before it, and logs it when
    /// [`GpuWaits::add`] says to.
    fn count_wait(
        &mut self,
        caller: WaitCaller,
        waited: Duration,
        executed: &Executed,
        probes: usize,
        splits: u64,
        ran: usize,
    ) {
        if self.gpu_waits.add(caller, waited) {
            let line = executed.slow_wait_line(waited, probes, splits);
            log_slow_wait(&*self.resolve, waited, &line, BEFORE_WAIT, ran);
        }
    }

    /// Logs what the execute of `executed`, whose host list failed, held,
    /// which copied `probes` textures and was split `splits` times, with
    /// how long its wait ran before it failed when one did
    /// (docs/shader-draw-form.md §12.4 step 61). Its pieces are logged by
    /// [`log_pieces`].
    fn log_failed_list(
        &self,
        executed: &Executed,
        probes: usize,
        splits: u64,
        waited: Option<Duration>,
    ) {
        let waited = waited.map_or(String::new(), |w| {
            format!(", after a wait of {} ms", w.as_millis())
        });
        eprintln!(
            "[graphics] replay: the list that failed {}{waited}",
            executed.held_line(probes, splits)
        );
    }

    /// Closes the list begun and submits it: the fence value it signals.
    fn submit_list(&mut self) -> Result<u64, String> {
        let list = self
            .commands
            .close()?
            .cast()
            .map_err(|e| format!("a graphics command list is no command list: {e}"))?;
        let queue = self.gpu.queue();
        let value = queue.submit(vec![list])?.value;
        self.commands.submitted(value);
        Ok(value)
    }
}

impl Drop for Replayer {
    fn drop(&mut self) {
        // The GPU may still run the last list, which holds no reference
        // to its pipelines, allocator or the resolver's resources: wait
        // for it before the fields release them. After a failure, the
        // queue is waited idle below.
        self.settle(WaitCaller::Drop);
        let Some((_, kept)) = self.failed.take() else {
            return;
        };
        if let Err(e) = self.gpu.queue().wait_idle() {
            // Not shown idle (a dead submit thread, a removed device):
            // the pipelines are leaked rather than released in flight.
            eprintln!("[graphics] replay: on release: {e}");
            std::mem::forget((kept, self.counts.clone()));
        }
    }
}

/// What [`log_pieces`] starts the lines of a list the device was lost on
/// with.
const FAILED: &str = "the list that failed";
/// What it starts those of a list that was waited for long with: which of
/// its pieces a wait before had shown to have run.
const BEFORE_WAIT: &str = "before that wait";
/// The same of a wait in a split, made for a piece already resolved: the
/// one numbered last, which a full list of draws leaves no line for.
const BEFORE_SPLIT_WAIT: &str = "before that wait (piece N of N is the next list's)";

/// Names the made draws and dispatches of a list, the first `ran` of which
/// a wait showed to have run, each line started with `start`: for one that
/// failed, the work the GPU was likely running when the device was lost
/// (docs/shader-draw-form.md §12.4 steps 61 and 63). Called before
/// [`Resolve::ran`] frees them.
fn log_pieces(resolve: &dyn Resolve, start: &str, ran: usize) {
    for line in resolve.pending_lines(HANG_PIECES_LOGGED, ran) {
        eprintln!("[graphics] replay: {start}: {line}");
    }
}

/// Logs the slow wait `line` tells of, of `waited`, and from
/// [`watch::SLOW`] up what its list ran ([`log_pieces`]), as one that takes
/// much longer can lose the device (docs/shader-draw-form.md §12.4 step
/// 111).
fn log_slow_wait(resolve: &dyn Resolve, waited: Duration, line: &str, start: &str, ran: usize) {
    eprintln!("[graphics] replay: {line}");
    if waited >= watch::SLOW {
        log_pieces(resolve, start, ran);
    }
}

/// Keeps the host failure `e`, seen inside an execute, in `failed` and
/// logs it with the pieces of the list it was seen on: only the first, so
/// a failure is logged once (docs/shader-draw-form.md §12.4 step 63).
fn note_failure(failed: &mut Option<String>, e: String, resolve: &dyn Resolve, ran: usize) {
    if failed.is_none() {
        eprintln!("[graphics] replay: {e}, seen inside an execute");
        log_pieces(resolve, FAILED, ran);
        *failed = Some(e);
    }
}

/// Logs the pieces of a list that failed at the execute's end, unless
/// [`note_failure`] logged them where the failure was seen.
fn log_pieces_at_end(seen_inside: bool, resolve: &dyn Resolve, ran: usize) {
    if !seen_inside {
        log_pieces(resolve, FAILED, ran);
    }
}

/// Records into the open `list` the moves `resolve` still owes
/// ([`Resolve::owed`]).
fn record_owed(list: &ID3D12GraphicsCommandList, resolve: &dyn Resolve) {
    for (texture, barriers) in resolve.owed() {
        record_barriers(list, &texture, &barriers);
    }
}

/// Records into the open `list` the `barriers` of `resource`, as
/// [`barrier::transitions`] gives them.
fn record_barriers(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    barriers: &[(u32, [u32; 2])],
) {
    let barriers: Vec<_> = barriers
        .iter()
        .map(|&(part, [before, after])| match before == after {
            true => unordered(resource),
            false => transition_of(resource, part, state(before), state(after)),
        })
        .collect();
    // SAFETY: the list is open; the resource is the resolver's, live until
    // the execute is settled, and each subresource named is in its before
    // state (see `Resolve`). The barriers borrow it, and it outlives the
    // call.
    unsafe { list.ResourceBarrier(&barriers) };
}

/// Records into the open `list` a copy of each of `regions` of
/// `texture`'s `subresource` (a box of it, `None` for all of it) into
/// `buffer` at its footprint. The subresource is in the legacy `state` and
/// is left in it.
///
/// # Safety
///
/// `list` is open, `texture`'s `subresource` is in `state` where the copies
/// run, and both resources outlive the list's run.
pub(super) unsafe fn record_copies(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    subresource: u32,
    state: D3D12_RESOURCE_STATES,
    buffer: &ID3D12Resource,
    regions: &[(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Option<D3D12_BOX>)],
) {
    // SAFETY: the texture outlives the location.
    let from = unsafe { subresource_location(texture, subresource) };
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: as the caller promises.
    unsafe {
        if state != source {
            list.ResourceBarrier(&[transition_of(texture, subresource, state, source)]);
        }
        for (footprint, region) in regions {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: borrowed, as `from` borrows the texture.
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: *footprint,
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, region.as_ref().map(std::ptr::from_ref));
        }
        if state != source {
            list.ResourceBarrier(&[transition_of(texture, subresource, source, state)]);
        }
    }
}

/// Logs a probed texture's texels, read from its buffer once the list
/// that copied them has run. A buffer that does not map is logged.
fn log_texels(probed: &Probed) {
    let ProbedImage {
        points,
        width,
        height,
        row_pitch,
        texel_bytes,
        total,
    } = probed.image;
    let all = D3D12_RANGE {
        Begin: 0,
        End: total,
    };
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a read-back buffer of `total` bytes the GPU is done with
    // (its list was waited on).
    if let Err(e) = unsafe { probed.buffer.Map(0, Some(&all), Some(&mut mapped)) } {
        eprintln!(
            "[graphics] replay: description {}: probe {}: {}: not mapped: {e}",
            probed.description, probed.n, probed.what
        );
        return;
    }
    // SAFETY: the mapping holds `total` bytes until the unmap below.
    let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), total) };
    let texels: Vec<((u32, u32), &[u8])> = points
        .iter()
        .map(|&(x, y)| {
            let at = y as usize * row_pitch + x as usize * texel_bytes;
            (x, y, bytes.get(at..at + texel_bytes).unwrap_or(&[]))
        })
        .map(|(x, y, texel)| ((x, y), texel))
        .collect();
    let (differing, bounds) = differing_texels(bytes, width, height, row_pitch, texel_bytes);
    let line = format!(
        "{}; {differing} texels differ from (0, 0), in {bounds:?}",
        texels_line(probed.n, probed.description, &probed.what, &texels)
    );
    // SAFETY: mapped above.
    unsafe { probed.buffer.Unmap(0, None) };
    eprintln!("[graphics] replay: {line}");
}

/// The 8-bit RGBA formats a frame is read back from: typeless, unsigned
/// normalised and its sRGB form, whose bytes are the same.
const RGBA8_FORMATS: [DXGI_FORMAT; 3] = [
    DXGI_FORMAT_R8G8B8A8_TYPELESS,
    DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
];

/// The three u32 group counts at title address `at`, read on the CPU in
/// place; `None` when `at` is not dword-aligned or a page is not readable.
fn title_counts(at: u64) -> Option<[u32; 3]> {
    const DWORD_BYTES: u64 = 4;
    let readable = at % DWORD_BYTES == 0 && title_memory::readable(at, MESH_ARGUMENT_BYTES);
    // SAFETY: every page of the bytes checked committed and readable, and
    // `at` aligned for a `u32`; the title may write them meanwhile, so the
    // read is volatile.
    readable.then(|| std::array::from_fn(|n| unsafe { (at as *const u32).add(n).read_volatile() }))
}

/// Whether any of the addresses `read` lies in the `bytes` from `start`.
fn reads_in(read: &[u64], start: u64, bytes: u64) -> bool {
    read.iter()
        .any(|&address| address.wrapping_sub(start) < bytes)
}

/// The depth bounds of a new D3D12 list.
const NO_DEPTH_BOUNDS: [f32; 2] = [0.0, 1.0];

/// One execute's host list as it is recorded.
struct Recorder<'a> {
    commands: &'a mut Commands,
    /// The replayer's event, which a flush blocks on.
    event: &'a mut Event,
    gpu: &'a GpuContext,
    resolve: &'a dyn Resolve,
    /// The host list, begun at the first draw, clear, barrier or copy that
    /// resolves; a list of barriers alone is submitted too.
    list: Option<ID3D12GraphicsCommandList>,
    /// The depth bounds last set on the list, least first: a new list's
    /// 0 to 1 until a draw sets others.
    depth_bounds: [f32; 2],
    /// The title-memory addresses the open list's draws read through
    /// (their memory regions and index buffers), and its dispatches by
    /// their tables of learned commits: each moves the buffer it lies in
    /// out of the common state ([`Recorder::split_before_writing`]).
    read: Vec<u64>,
    /// The list ([`DrawsLearned::list`]) of the last table of learned commits
    /// a draw of the open list read, so those are in `read` once a list.
    learned_read: Option<u64>,
    /// The pipelines the list names: a list holds no reference to them, so
    /// they are kept until the GPU has run it.
    kept: Vec<Pipeline>,
    /// Why the list could not be begun; it is not tried again.
    failed: Option<String>,
    /// The textures probed after their draws ([`Resolve::probe`]), read
    /// once the list has run.
    probes: Vec<Probed>,
    /// The texture copies logged, across the replayer's executes.
    copies_logged: &'a mut FirstCopies,
    /// How many refused dispatches of each compute program were logged for
    /// each reason, across the replayer's executes.
    dispatches_logged: &'a mut FirstDispatches,
    /// The draws refused before the host that were logged, across the
    /// replayer's executes.
    draws_logged: &'a mut FirstDraws,
    /// The descriptions whose refused indirect mesh dispatch was logged,
    /// across the replayer's executes.
    mesh_indirects_logged: &'a mut FirstMeshIndirects,
    /// How many indirect mesh reads of an x not 0 were logged of each kind,
    /// across the replayer's executes.
    mesh_reads_logged: &'a mut [u32; 2],
    /// Indirect arguments refused across the replayer's executes, by
    /// reason.
    indirect_refused: &'a mut Tally,
    /// The kinds of indirect dispatch whose first count of 0 was logged,
    /// across the replayer's executes.
    empty_logged: &'a mut BTreeSet<IndirectKind>,
    /// How many times each buffer was logged as left stale, across the
    /// replayer's executes.
    stalings_logged: &'a mut FirstStalings,
    /// The first stalers each mesh arguments buffer was logged refused
    /// stale by, across the replayer's executes.
    mesh_stalers_logged: &'a mut FirstStalings,
    /// The first stalers each compute arguments buffer was logged refused
    /// stale by, across the replayer's executes.
    compute_stalers_logged: &'a mut FirstStalings,
    /// The writers of unknown writes logged as staling every open buffer,
    /// across the replayer's executes.
    unknown_writers_logged: &'a mut FirstUnknownWriters,
    /// The compute programs of dispatches refused for stale indirect
    /// arguments, across the replayer's executes.
    indirect_stale_programs: &'a mut HashSet<usize>,
    /// The mesh pipeline descriptions of draws refused for stale
    /// arguments, across the replayer's executes.
    mesh_stale_descriptions: &'a mut HashSet<usize>,
    /// The programs and descriptions marked urgent, across the replayer's
    /// executes.
    urgent: &'a mut UrgentMarks,
    /// The waits for the GPU, across the replayer's executes.
    gpu_waits: &'a mut GpuWaits,
    /// The fence value of the last list this execute submitted before its
    /// end ([`Recorder::submit_open`]).
    submitted: Option<u64>,
    /// The `stops` buffer of each dispatch made since the last wait, in
    /// order: a fresh indirect argument is read only after a flush, which
    /// reads whether each stopped.
    unwaited: Vec<u64>,
    /// The regions of title memory a draw made since the last flush may have
    /// stored to, each once.
    stored_to: Vec<WrittenRegion>,
    /// Made pieces a wait in this execute showed to have run
    /// ([`Resolve::pending_count`] after it).
    ran: usize,
    /// Lists this execute split ([`Recorder::split`]).
    splits: u64,
    /// Passes the dispatches and draws in the open list count
    /// ([`Recorder::split_before_passes`]).
    passes_held: usize,
    /// Named slots this execute's made dispatches passed over in no held
    /// commit, and those of its made mesh draws and other draws given a
    /// list of regions whose buffer the draw is not given to its end
    /// (docs/shader-draw-form.md §12.4 steps 48, 86 and 93).
    slots_passed_over: u64,
    /// What this execute's made dispatches' heap records were given
    /// (docs/shader-draw-form.md §12.4 step 52).
    heap_records: HeapRecordCounts,
    /// The host queries, and which of them count each query of the title,
    /// across the replayer's executes.
    counts: &'a Arc<Counts>,
    queries: &'a mut Queries<Arc<Part>>,
    /// The host queries this execute began.
    parts: Vec<Arc<Part>>,
    /// The host queries each resolve of this execute reads.
    resolves: Vec<Resolved>,
}

/// What [`Recorder::set_draw_state`] sets of one draw or mesh pass.
struct Set<'a> {
    pipeline: &'a Pipeline,
    arguments: &'a Arguments,
    targets: &'a [D3D12_CPU_DESCRIPTOR_HANDLE],
    depth: Option<&'a D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// What [`WAVES_ROOT`] reads: a mesh pass's `waves` buffer.
    waves: u64,
}

impl Recorder<'_> {
    /// The host list, begun now if this is its first use, with every move
    /// owed recorded: what made a texture for a piece asks for the list after.
    fn list(&mut self) -> Result<ID3D12GraphicsCommandList, Unresolved> {
        if self.failed.is_some() {
            return Err(Unresolved::Host);
        }
        if self.list.is_none() {
            match self.commands.begin(self.gpu.queue().timeline()) {
                Ok(list) => {
                    if let Some(heap) = self.resolve.image_heap() {
                        // SAFETY: the list is open; the heap is the
                        // resolver's, live for its life.
                        unsafe { list.SetDescriptorHeaps(&[Some(heap)]) };
                    }
                    self.list = Some(list.clone());
                }
                Err(e) => return Err(self.fail(e)),
            }
        }
        let list = self.list.clone().ok_or(Unresolved::Host)?;
        record_owed(&list, self.resolve);
        Ok(list)
    }

    /// Closes and submits the open list when one of its draws, or one of
    /// its dispatches by its table of learned commits, read `region`, so a
    /// dispatch writing it is recorded in a new list.
    ///
    /// Why: such a read promotes the buffer from the common state to
    /// whichever read states its stages' accesses need, which the recorder
    /// does not know, while the dispatch's transition must name the state
    /// the buffer is in. Every buffer decays to the common state once the
    /// `ExecuteCommandLists` that holds it is done, and the next list is
    /// begun only after the GPU has run this one, so the transition is
    /// exact. The cost is one more submission and wait in the execute,
    /// only when a dispatch writes a region its list already read.
    fn split_before_writing(&mut self, region: &ID3D12Resource) -> Result<(), Unresolved> {
        // SAFETY: a live buffer, held by the resolver until the list ran.
        let (start, bytes) = unsafe { (region.GetGPUVirtualAddress(), region.GetDesc().Width) };
        if self.list.is_none() || !reads_in(&self.read, start, bytes) {
            return Ok(());
        }
        self.split()
    }

    /// Closes and submits the open list when a dispatch or draw that counts
    /// `passes` more would take it past the passes one list holds, as a
    /// list the GPU works on for too long can lose the device
    /// ([`list_takes_passes`],
    /// `anaconda_memory::list::resolve::COMPUTE_PASSES_MAX`). Called once
    /// nothing but the host can refuse the piece, and before anything of it
    /// is noted or recorded for a list. What it was given of the resolver's
    /// rings stays its own past the wait, as [`Resolve::ran`] frees them.
    fn split_before_passes(&mut self, passes: usize) -> Result<(), Unresolved> {
        if list_takes_passes(self.passes_held, passes) {
            return Ok(());
        }
        self.split()
    }

    /// Closes and submits the open list for the dispatch or draw last
    /// resolved and begins the next one, which waits until the GPU has run
    /// it ([`REPLAY_SLOTS`] is 1): every piece made before that one ran.
    fn split(&mut self) -> Result<(), Unresolved> {
        self.splits += 1;
        let made = self.resolve.pending_count().saturating_sub(1);
        self.submit_open()?;
        let started = Instant::now();
        self.list()?;
        self.count_inside(started, BEFORE_SPLIT_WAIT);
        self.ran = made;
        Ok(())
    }

    /// Counts the wait inside the execute begun at `started`, and logs it
    /// when [`GpuWaits::add`] says to, its pieces' lines started with
    /// `start`. Called before [`Recorder::ran`] takes in what it showed.
    fn count_inside(&mut self, started: Instant, start: &str) {
        let waited = started.elapsed();
        if self.gpu_waits.add(WaitCaller::Inside, waited) {
            let line = format!("a GPU wait of {} ms inside an execute", waited.as_millis());
            log_slow_wait(self.resolve, waited, &line, start, self.ran);
        }
    }

    /// Submits everything recorded so far and blocks until the GPU has run
    /// it (compute replay plan C6): the open list, if any, is closed and
    /// submitted first, and the wait is on the fence's event, never a
    /// spin (coding rule 22). A failure ends the replay as one at the
    /// execute's own submit does.
    fn flush(&mut self) -> Result<(), Unresolved> {
        if self.list.is_some() {
            self.submit_open()?;
        }
        if let Some(value) = self.submitted {
            let started = Instant::now();
            if let Err(e) = self.gpu.queue().timeline().wait(value, self.event) {
                return Err(self.fail(e));
            }
            self.count_inside(started, BEFORE_WAIT);
            self.ran = self.resolve.pending_count();
        }
        self.stored_to.clear();
        Ok(())
    }

    /// Ends the replay at the host failure `e`, seen inside the execute:
    /// logged where it is seen, once, with the pieces of the list it was
    /// seen on (docs/shader-draw-form.md §12.4 step 63). The execute's end
    /// then says only what the whole execute held.
    fn fail(&mut self, e: String) -> Unresolved {
        note_failure(&mut self.failed, e, self.resolve, self.ran);
        Unresolved::Host
    }

    /// Whether a wave of each dispatch made since the last wait stopped, in
    /// order, once the GPU has run them (compute replay plan §3.3).
    fn stopped(&mut self) -> Vec<bool> {
        let unwaited = std::mem::take(&mut self.unwaited);
        unwaited
            .into_iter()
            .map(|s| self.resolve.stopped(s))
            .collect()
    }

    /// Closes and submits the open list, so the next work begins a new
    /// one, and notes its fence value.
    fn submit_open(&mut self) -> Result<(), Unresolved> {
        if let Some(list) = &self.list {
            self.queries.closing(|part| part.end(list));
        }
        let submitted = self
            .commands
            .close()
            .and_then(|list| {
                list.cast()
                    .map_err(|e| format!("a graphics command list is no command list: {e}"))
            })
            .and_then(|list| self.gpu.queue().submit(vec![list]));
        // The pipelines stay in `kept` until the execute's last wait, which
        // comes after this list's.
        self.list = None;
        self.passes_held = 0;
        self.read.clear();
        self.learned_read = None;
        self.depth_bounds = NO_DEPTH_BOUNDS;
        match submitted {
            Ok(submitted) => {
                self.commands.submitted(submitted.value);
                self.submitted = Some(submitted.value);
                Ok(())
            }
            Err(e) => Err(self.fail(e)),
        }
    }

    /// Counts the draw about to be recorded into the open `list`, whose
    /// `stops` buffers start at `stops`, in every query the title has open.
    fn count_samples(&mut self, list: &ID3D12GraphicsCommandList, stops: u64) {
        let (counts, parts) = (self.counts, &mut self.parts);
        let begin = || {
            let part = counts.begin(list)?;
            parts.push(part.clone());
            Some(part)
        };
        self.queries.drawing(begin, |part| part.counts_draw(stops));
    }

    /// Logs `draw`'s probe line, if the resolver probes it, and records
    /// into `list`, after the draw, the copies of each probed texture's
    /// texels. A texture that cannot be probed is logged and skipped.
    fn probe(&mut self, list: &ID3D12GraphicsCommandList, draw: &Bindings) {
        let Some(probe) = self.resolve.probe(draw) else {
            return;
        };
        eprintln!("[graphics] replay: {}", probe.line);
        for (what, texture, subresource, state) in probe.textures {
            match self.probe_texture(list, &texture, subresource, state) {
                Ok((buffer, image)) => self.probes.push(Probed {
                    n: probe.n,
                    description: draw.description,
                    what,
                    buffer,
                    image,
                }),
                Err(e) => eprintln!(
                    "[graphics] replay: description {}: probe {}: {what} not read: {e}",
                    draw.description, probe.n
                ),
            }
        }
    }

    /// Records into `list` the copy of `subresource` of `texture`, in `state`
    /// and left in it, into a new read-back buffer.
    fn probe_texture(
        &self,
        list: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource,
        subresource: u32,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<(ID3D12Resource, ProbedImage), String> {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 {
            return Err(format!(
                "dimension {} with {} samples is not a 2D texture of one sample",
                desc.Dimension.0, desc.SampleDesc.Count
            ));
        }
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut row_bytes = 0u64;
        let mut total = 0u64;
        let device = self.gpu.device();
        // SAFETY: the description and out pointers outlive the call.
        unsafe {
            device.GetCopyableFootprints(
                &desc,
                subresource,
                1,
                0,
                Some(&mut footprint),
                None,
                Some(&mut row_bytes),
                Some(&mut total),
            )
        };
        // A failed footprint leaves the total at u64::MAX.
        let width = footprint.Footprint.Width;
        let texel_bytes = if width == 0 {
            0
        } else {
            row_bytes / u64::from(width)
        };
        if total == u64::MAX || texel_bytes == 0 || texel_bytes * u64::from(width) != row_bytes {
            return Err(format!(
                "format {} has no whole-texel footprint ({row_bytes} bytes a row of {width})",
                desc.Format.0
            ));
        }
        let buffer = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(total),
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
        )?;
        // SAFETY: the list is open; the texture is the resolver's, live
        // until the execute is settled and in `state` after the draw (see
        // `Resolve::probe`); the buffer is kept in `probes` past the wait.
        unsafe {
            record_copies(
                list,
                texture,
                subresource,
                state,
                &buffer,
                &[(footprint, None)],
            )
        };
        let height = footprint.Footprint.Height;
        let image = ProbedImage {
            points: probe_points(u64::from(width), height),
            width,
            height,
            row_pitch: footprint.Footprint.RowPitch as usize,
            texel_bytes: texel_bytes as usize,
            total: total as usize,
        };
        Ok((buffer, image))
    }
}

/// The legacy state numbered `state`.
fn state(state: u32) -> D3D12_RESOURCE_STATES {
    D3D12_RESOURCE_STATES(state as i32)
}

/// The states a barrier of `kind` moves a host subresource between, which
/// was in `held_in` and is noted in `noted` now, where the resolver knows: a
/// title's own state may be one the texture cannot take (run 203:
/// unordered access, which closes the list with an error), or hold a read
/// it cannot be in (`DrawResolver`'s `held_state`). `None` for contents
/// dropped from a state not known.
fn moved(kind: HostBarrier, held_in: Option<u32>, noted: Option<u32>) -> Option<[u32; 2]> {
    let after = noted.unwrap_or(kind.after());
    let before = match kind {
        HostBarrier::Transition { before, .. } => held_in.unwrap_or(before),
        HostBarrier::Unordered => held_in.unwrap_or(after),
        HostBarrier::Discard { .. } => held_in?,
    };
    Some([before, after])
}

/// An unordered access barrier on all of `resource`.
fn unordered(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer, as `transition` takes it: not
                // released when the barrier drops.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// Records into `list` that what runs after a draw sees what its pixels
/// stored to the `stored` textures.
fn stores_seen(list: &ID3D12GraphicsCommandList, stored: &[ID3D12Resource]) {
    if stored.is_empty() {
        return;
    }
    let barriers: Vec<_> = stored.iter().map(unordered).collect();
    // SAFETY: the list is open, and the resolver holds the textures until
    // the execute is settled.
    unsafe { list.ResourceBarrier(&barriers) };
}

/// Records into `list` what opens `written` to the draw recorded next: it
/// waits for all that used the memory before, through whichever resource.
// shortcut: every draw that stores waits for the one before it, as their
// stores may meet; let runs of them that store to one place go together
// when a run shows the waits cost.
fn open_to_stores(list: &ID3D12GraphicsCommandList, written: &WrittenRegion) {
    let (from, to) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let barriers = [aliasing(None, None), transition(&written.buffer, from, to)];
    // SAFETY: the list is open, and the title's heaps hold the buffer until
    // the execute is settled.
    unsafe { list.ResourceBarrier(&barriers) };
}

/// Records into `list` that what runs after a draw sees what it stored to
/// `written`, through whichever resource.
fn close_to_stores(list: &ID3D12GraphicsCommandList, written: &WrittenRegion) {
    let (from, to) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let barriers = [
        unordered(&written.buffer),
        transition(&written.buffer, from, to),
        aliasing(None, None),
    ];
    // SAFETY: as in `open_to_stores`.
    unsafe { list.ResourceBarrier(&barriers) };
}

/// The DXGI format of an index format.
fn index_format(format: IndexFormat) -> DXGI_FORMAT {
    match format {
        IndexFormat::R16 => DXGI_FORMAT_R16_UINT,
        IndexFormat::R32 => DXGI_FORMAT_R32_UINT,
    }
}

/// Logs `buffer` left stale by compute `program` (`None`: none, or a list
/// call replay never saw), refused or stopped as `by` (a stop kept as
/// unknown says so), the first time that writer stales it, for its first
/// writers ([`FirstStalings`]): what still stales an indirect argument's
/// buffer (docs/shader-draw-form.md §12.4 steps 18 and 33).
fn log_staling(logged: &mut FirstStalings, buffer: u64, program: Option<usize>, by: StaledBy) {
    if logged.take(buffer, (program, by)) {
        let program = program.map_or("none".to_string(), |p| p.to_string());
        // Under the default rule a stop of unknown writes only marks the
        // buffer: its arguments are read past it, counted.
        let did = match by {
            StaledBy::Stopped {
                writes_unknown: true,
            } => "written unknown",
            _ => "staled",
        };
        eprintln!("[graphics] replay: buffer at {buffer:#x} {did} by program {program} ({by})");
    }
}

impl Host for Recorder<'_> {
    /// A plain draw; one refused while its pipeline compiles raises that
    /// pipeline's entries before compute, once a description
    /// (docs/shader-draw-form.md §12.4 step 70).
    fn draw(&mut self, draw: &Draw) -> Result<Made, Unresolved> {
        let made = self.draw_on_host(draw);
        if let Err(why) = made {
            let (urgent, resolve) = (&mut *self.urgent, self.resolve);
            note_refused(urgent, resolve, draw.description, why, Tier::DrawRefused);
        }
        made
    }

    /// A mesh dispatch, direct or indirect; one refused while its
    /// pipeline compiles raises that pipeline's entries to
    /// [`Tier::MeshRefused`], once a description
    /// (docs/shader-draw-form.md §12.4 step 51).
    fn mesh(&mut self, mesh: &MeshDraw) -> Result<Made, Unresolved> {
        let made = self.mesh_on_host(mesh);
        if let Err(why) = made {
            let (urgent, resolve) = (&mut *self.urgent, self.resolve);
            note_refused(urgent, resolve, mesh.description, why, Tier::MeshRefused);
        }
        made
    }

    fn clear(&mut self, clear: &Clear) -> Result<(), Unresolved> {
        self.clear_on_host(clear)
    }

    fn barrier(&mut self, barrier: &Barrier) -> Result<(), Unresolved> {
        self.barrier_on_host(barrier)
    }

    fn opened_unordered(&mut self, resource: u64) {
        self.resolve.opened_unordered(resource);
    }

    fn copy_texture(&mut self, copy: &TextureCopy) -> Result<(), Unresolved> {
        let [dst, src] = self.resolve.copied(copy)?;
        let list = self.list()?;
        // SAFETY: the list is open; both are the resolver's, live until the
        // execute is settled, two textures of one size in the states a copy
        // takes (see `Resolve::copied`).
        unsafe {
            match copy.copied {
                Copied::Whole => list.CopyResource(&dst, &src),
                Copied::One { dst: to, src: from } => {
                    let to = subresource_location(&dst, to);
                    let from = subresource_location(&src, from);
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None)
                }
                Copied::Part => return Err(Unresolved::CopyForm),
            }
        }
        self.log_copy(copy, Ok(()));
        Ok(())
    }

    fn refused_copy(&mut self, copy: &TextureCopy, why: Unresolved) {
        self.resolve.refused_copy(&copy.dst);
        self.log_copy(copy, Err(why));
    }

    fn begin_query(&mut self, query: Query) {
        self.queries.begin(query);
    }

    fn end_query(&mut self, query: Query, whole: bool) {
        // A part runs only in the open list.
        let list = &self.list;
        self.queries.end(query, whole, |part| {
            list.iter().for_each(|list| part.end(list))
        });
    }

    fn resolve_queries(&mut self, resolve: &QueryResolve) -> u64 {
        let resolved = self.queries.parts(resolve);
        let unknown = resolved.iter().filter(|q| q.is_none()).count() as u64;
        self.resolves.push(Arc::new(resolved));
        unknown
    }

    fn clear_depth_stencil(&mut self, clear: &DepthStencilClear) -> Result<(), Unresolved> {
        let view = self
            .resolve
            .depth_target(&clear.target)
            .ok_or(Unresolved::Targets)?;
        let list = self.list()?;
        // SAFETY: the list is open; the view is the resolver's, live and in
        // the depth write state, as for a draw's depth target.
        unsafe {
            list.ClearDepthStencilView(
                view,
                D3D12_CLEAR_FLAGS(clear.flags.into()),
                clear.depth,
                clear.stencil,
                None,
            )
        };
        Ok(())
    }

    fn dispatch(&mut self, dispatch: &ComputeDispatch<'_>) -> Result<MadeDispatch, Unresolved> {
        let (stops, made) = self.dispatch_on_host(dispatch)?;
        self.unwaited.push(stops);
        Ok(made)
    }

    /// Reads the counts in place, after a flush when `after_work` and a
    /// dispatch was made since the last wait (compute replay plan C6), or
    /// when a draw made since then may have stored to them: replay follows
    /// the writes of dispatches alone, so `after_work` says nothing of it.
    fn read_argument(&mut self, at: u64, after_work: bool) -> Result<ArgumentRead, Unresolved> {
        let stored = |region: &WrittenRegion| region.meets(at, MESH_ARGUMENT_BYTES);
        let waited = (after_work && !self.unwaited.is_empty()) || self.stored_to.iter().any(stored);
        let mut stopped = Vec::new();
        if waited {
            self.flush()?;
            stopped = self.stopped();
        }
        let counts = title_counts(at);
        if counts.is_some() {
            self.resolve.read_title(at, MESH_ARGUMENT_BYTES);
        }
        Ok(ArgumentRead {
            counts,
            waited,
            stopped,
        })
    }

    /// Logs each reason an indirect argument is refused for, the first
    /// time in the run, with where it lies.
    fn refused_indirect(&mut self, at: Option<u64>, why: Unresolved) {
        if self.indirect_refused.of(why) == 0 {
            let at = at.map_or("not found".to_string(), |at| format!("at {at:#x}"));
            eprintln!("[graphics] replay: an indirect argument {at} refused: {why:?}");
        }
        self.indirect_refused.add(why);
    }

    /// Logs the first indirect dispatch of each kind whose count read 0:
    /// evidence that a title's zeros are real, not a misread argument.
    fn empty_indirect(&mut self, at: u64, kind: IndirectKind) {
        if self.empty_logged.insert(kind) {
            eprintln!("[graphics] replay: an indirect {kind:?} dispatch at {at:#x} read a count of 0: nothing runs");
        }
    }

    /// Logs the run's first [`MESH_READS_LOGGED`] indirect mesh reads of
    /// an x not 0 of each kind, with what became of each
    /// (docs/shader-draw-form.md §12.4 steps 49 and 123): run 334 spent
    /// one count for both in a frame, on counts the CPU wrote.
    fn mesh_read(&mut self, read: &MeshRead) {
        let logged = &mut self.mesh_reads_logged[usize::from(read.after_work)];
        if *logged < MESH_READS_LOGGED {
            *logged += 1;
            eprintln!("[graphics] replay: {logged} of {MESH_READS_LOGGED}: {read}");
        }
    }

    /// Logs each compute program's first refused dispatches of each reason:
    /// which programs run, with what groups and root arguments
    /// (docs/shader-draw-form.md §12.4 steps 7 and 129); and keeps the
    /// program of one refused for stale indirect arguments, whose pipeline
    /// replay never asks for (step 39).
    fn refused_dispatch(&mut self, dispatch: &Dispatch) {
        if let (Unresolved::ComputeIndirectStale, Some(program)) =
            (dispatch.why, dispatch.program())
        {
            self.indirect_stale_programs.insert(program);
        }
        if self.dispatches_logged.take(dispatch) {
            eprintln!(
                "[graphics] replay: a dispatch refused as {:?}: {dispatch}",
                dispatch.why
            );
        }
    }

    /// Logs a draw refused before [`Host::draw`] or [`Host::mesh`] was
    /// asked, whose lines name the ones they refuse
    /// (docs/shader-draw-form.md §12.4 step 129).
    fn refused_draw(&mut self, draw: &DrawRefused) {
        if self.draws_logged.take(draw) {
            eprintln!("[graphics] replay: {draw}");
        }
    }

    /// Logs each description's first refused indirect mesh dispatch, with
    /// the compute dispatches and buffer barriers its list holds before it:
    /// which pass may write its count (docs/shader-draw-form.md §12.4 steps
    /// 7 and 129).
    fn refused_mesh_indirect(&mut self, mesh: &MeshIndirectRefused) {
        if self.mesh_indirects_logged.take(mesh.description, 1) {
            eprintln!("[graphics] replay: {mesh}");
        }
    }

    /// Logs each buffer's first distinct writers that leave it stale
    /// ([`log_staling`]). None is marked urgent here: a writer stales only
    /// the bytes its views span, so most writers of a watched buffer stale
    /// bytes no argument reads; [`Host::indirect_stale`] marks the
    /// argument's own first staler (§12.4 step 47).
    fn staled(&mut self, buffer: u64, program: Option<usize>, by: StaledBy) {
        log_staling(self.stalings_logged, buffer, program, by);
    }

    /// Logs each arguments buffer's first distinct first stalers
    /// ([`FirstStalings`]), by kind: what to serve first so its dispatches
    /// are made, refusals of unknown writes among them
    /// (docs/shader-draw-form.md §12.4 steps 34 and 47). A staler not kept
    /// is counted `not kept` in the totals line, not logged. A mesh draw's
    /// pipeline and a refused first staler are marked urgent, a mesh
    /// draw's staler above urgent, and the buffer watched
    /// ([`UrgentMarks::argument_stale`], steps 39 and 51).
    fn indirect_stale(
        &mut self,
        kind: IndirectKind,
        buffer: u64,
        staler: Option<Staler>,
        description: Option<usize>,
    ) {
        if let Some(description) = description {
            self.mesh_stale_descriptions.insert(description);
        }
        let marked = self
            .urgent
            .argument_stale(kind, buffer, staler, description);
        if let Some((program, tier)) = marked.program {
            self.resolve.urgent_compute(program, tier);
        }
        if let Some(description) = marked.description {
            self.resolve.urgent_pipeline(description, Tier::Urgent);
        }
        let Some((program, by)) = staler else {
            return;
        };
        let logged = match kind {
            IndirectKind::Mesh => &mut *self.mesh_stalers_logged,
            IndirectKind::Compute => &mut *self.compute_stalers_logged,
        };
        if logged.take(buffer, (program, by)) {
            let program = program.map_or("none".to_string(), |p| p.to_string());
            eprintln!("[graphics] replay: {kind:?} arguments at {buffer:#x} refused stale, first staled by program {program} ({by})");
        }
    }

    /// Logs each writer of unknown writes once for each reason, as running
    /// over every open buffer ([`FirstUnknownWriters`]): one line,
    /// not one per buffer (docs/shader-draw-form.md §12.4 step 20); marks
    /// it urgent once a mesh draw waits on any buffer
    /// ([`UrgentMarks::staled_every_open`], step 39).
    fn staled_every_open(&mut self, program: Option<usize>, why: Unresolved) {
        if let Some(program) = self.urgent.staled_every_open(program) {
            self.resolve.urgent_compute(program, Tier::Urgent);
        }
        if self.unknown_writers_logged.take(program, why) {
            let program = program.map_or("none".to_string(), |p| p.to_string());
            eprintln!("[graphics] replay: program {program} ({why:?}) ran with writes unknown over every open buffer");
        }
    }
}

impl Recorder<'_> {
    /// [`Host::draw`], without the log.
    fn draw_on_host(&mut self, draw: &Draw) -> Result<Made, Unresolved> {
        // Everything resolves before the list is touched, so a refused
        // draw leaves no state behind.
        // The decode hands a rectangle draw on as a triangle list, once it has
        // checked the pipeline is a rectangle one. A rectangle list here
        // skipped that check, and this recorder cannot see the pipeline's
        // type, so it is refused rather than drawn as half of each rectangle.
        let topology = match draw.topology {
            Topology::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            Topology::TriangleStrip => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            Topology::RectangleList => return Err(Unresolved::RectangleTopologyType),
        };
        let pipeline = self.resolve.pipeline(draw.description)?;
        let (targets, depth) = self.targets(draw)?;
        let indices = match draw.indexed {
            Some(indexed) => {
                let location = self
                    .resolve
                    .index_buffer(&indexed.buffer)
                    .ok_or(Unresolved::IndexBuffer)?;
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: location,
                    SizeInBytes: indexed.buffer.size,
                    Format: index_format(indexed.buffer.format),
                };
                Some((view, indexed.start_index))
            }
            None => None,
        };
        // Last of what can be refused: the arguments take ring space and
        // name the frame's shown target, so only a draw about to be made
        // asks for them.
        let arguments = self.resolve.arguments(draw)?;
        self.split_before_passes(DRAW_PASSES)?;
        let list = self.list()?;
        if let Some((view, _)) = &indices {
            self.read.push(view.BufferLocation);
        }
        // No entry of a draw that is not a mesh draw reads `waves`, and a
        // root SRV cannot be null.
        let set = Set {
            pipeline: &pipeline,
            arguments: &arguments,
            targets: &targets,
            depth: depth.as_ref(),
            waves: arguments.memory[0],
        };
        self.set_draw_state(&list, draw, &set);
        if let Some(written) = &arguments.written {
            open_to_stores(&list, written);
        }
        self.count_samples(&list, arguments.vertex_stops);
        // SAFETY: the list is open and its state is set; the decode capped
        // every count and checked that an index buffer holds the indices.
        unsafe {
            list.IASetPrimitiveTopology(topology);
            match indices {
                // The base vertex is 0: the decode refuses any other.
                Some((view, start_index)) => {
                    list.IASetIndexBuffer(Some(&view));
                    list.DrawIndexedInstanced(draw.vertices, draw.instances, start_index, 0, 0);
                }
                None => list.DrawInstanced(draw.vertices, draw.instances, 0, 0),
            }
        }
        stores_seen(&list, &arguments.stored);
        if let Some(written) = &arguments.written {
            close_to_stores(&list, written);
        }
        let store_assumed = self.stored(arguments.written);
        self.probe(&list, draw);
        self.passes_held += DRAW_PASSES;
        self.slots_passed_over += arguments.slots_passed_over;
        let waited = pipeline.waited;
        self.kept.push(pipeline);
        Ok(Made {
            waited,
            approximate: arguments.approximate,
            fetch_assumed: arguments.fetch_assumed,
            interpolation_assumed: arguments.interpolation_assumed,
            placeholder: arguments.placeholder,
            loaded: arguments.loaded,
            footprint_assumed: arguments.footprint_assumed,
            store_depth_assumed: arguments.store_depth_assumed,
            store_assumed,
            mesh_launch_assumed: false,
            mesh_indirect_assumed: false,
        })
    }

    /// Notes the region a draw just recorded may have stored to, and gives
    /// whether it had one.
    fn stored(&mut self, written: Option<WrittenRegion>) -> bool {
        let stores = written.is_some();
        let new = written.filter(|region| !self.stored_to.contains(region));
        self.stored_to.extend(new);
        stores
    }

    /// [`Host::mesh`], without the log: each pass dispatches the waves'
    /// compute pipeline, two waves a group, then draws the assembly entry
    /// over them, [`GROUP_VERTICES`] vertices for each group.
    ///
    /// The `waves` buffer is not cleared first: a pass dispatches exactly
    /// the waves its groups own and the assembly entry reads no other, so
    /// every state it reads was written by that pass.
    fn mesh_on_host(&mut self, mesh: &MeshDraw) -> Result<Made, Unresolved> {
        let pipeline = self.resolve.pipeline(mesh.description)?;
        // A pipeline the api described as a mesh one is made with its
        // waves' compute pipeline, or not made.
        let compute = pipeline.waves.clone().ok_or(Unresolved::PipelineNotMade)?;
        let (targets, depth) = self.targets(mesh)?;
        let arguments = self.resolve.mesh_arguments(mesh)?;
        let passes = draw_passes(arguments.passes.len());
        self.split_before_passes(passes)?;
        let list = self.list()?;
        self.count_samples(&list, arguments.draw.vertex_stops);
        let waves = &arguments.waves;
        // SAFETY: a live buffer, held by the resolver until the list ran.
        let at = unsafe { waves.GetGPUVirtualAddress() };
        for (n, pass) in arguments.passes.iter().enumerate() {
            // SAFETY: the list is open. The compute pipeline and its root
            // signature are kept with `pipeline` until the GPU has run the
            // list; the addresses and the heap are the resolver's, live
            // until the execute is settled. The waves buffer is in the unordered
            // access state between passes, and `MESH_GROUPS_PER_PASS`
            // keeps the dispatch far under D3D12's group count limit.
            unsafe {
                list.SetComputeRootSignature(&compute.root);
                list.SetPipelineState(&compute.state);
                list.SetComputeRootUnorderedAccessView(COMPUTE_WAVES_ROOT, at);
                list.SetComputeRootShaderResourceView(COMPUTE_LAUNCH_ROOT, pass.launch);
                for (root, at) in MESH_MEMORY_ROOTS.into_iter().zip(arguments.draw.memory) {
                    list.SetComputeRootShaderResourceView(root, at);
                }
                if let Some(ptr) = arguments.draw.images[0] {
                    let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                    list.SetComputeRootDescriptorTable(COMPUTE_IMAGE_ROOT, table);
                }
                if let Some(learned) = &arguments.draw.learned {
                    let [table, searched] = MESH_LEARNED_ROOTS;
                    let ptr = learned.table;
                    let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                    list.SetComputeRootDescriptorTable(table, handle);
                    list.SetComputeRootShaderResourceView(searched, learned.list);
                    // The assembly entry's, which counts in its slots: the
                    // waves write only the three dwords after them, the
                    // address by the one that took the flag, so neither needs
                    // a barrier.
                    let stops = arguments.draw.vertex_stops;
                    list.SetComputeRootUnorderedAccessView(MESH_STOPS_ROOT, stops);
                }
                list.Dispatch(pass.groups * GROUP_WAVES as u32, 1, 1);
                list.ResourceBarrier(&[transition(
                    waves,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
            let pass_arguments = Arguments {
                launch: pass.launch,
                // A placeholder target is filled once, before the first pass.
                fill: arguments.draw.fill && n == 0,
                // The vertex stage is the assembly entry, which reads no
                // image: the waves' table is bound above.
                images: [None, arguments.draw.images[1]],
                ..arguments.draw.clone()
            };
            let set = Set {
                pipeline: &pipeline,
                arguments: &pass_arguments,
                targets: &targets,
                depth: depth.as_ref(),
                waves: at,
            };
            self.set_draw_state(&list, mesh, &set);
            // Each pass, as the next one's waves may read what it stored.
            if let Some(written) = &pass_arguments.written {
                open_to_stores(&list, written);
            }
            // SAFETY: the list is open and its state is set; the waves
            // buffer goes back to unordered access for the next pass.
            unsafe {
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(GROUP_VERTICES as u32, pass.groups, 0, 0);
                list.ResourceBarrier(&[transition(
                    waves,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            if let Some(written) = &pass_arguments.written {
                close_to_stores(&list, written);
            }
        }
        stores_seen(&list, &arguments.draw.stored);
        self.probe(&list, mesh);
        self.passes_held += passes;
        self.slots_passed_over += arguments.draw.slots_passed_over;
        let waited = pipeline.waited;
        self.kept.push(pipeline);
        Ok(Made {
            waited,
            approximate: arguments.draw.approximate,
            fetch_assumed: false,
            interpolation_assumed: arguments.draw.interpolation_assumed,
            placeholder: arguments.draw.placeholder,
            loaded: arguments.draw.loaded,
            footprint_assumed: arguments.draw.footprint_assumed,
            store_depth_assumed: arguments.draw.store_depth_assumed,
            // Its pixels': no vertex entry of a mesh pipeline stores.
            store_assumed: self.stored(arguments.draw.written),
            mesh_launch_assumed: true,
            mesh_indirect_assumed: false,
        })
    }

    /// [`Host::dispatch`] (compute replay plan C4), returning the GPU
    /// address of its `stops` buffer: each pass dispatches
    /// the program's compute entry, one thread a group, over the title
    /// region as a UAV, with a UAV barrier on `waves` after it, since the
    /// next pass or mesh draw rewrites it. Around the passes each region
    /// goes from the common state to unordered access and back, after a
    /// UAV barrier on it, so the reads after the dispatch see its writes;
    /// it is in the common state first, as
    /// [`Recorder::split_before_writing`] makes sure. Each texture the
    /// program stores to gets a UAV barrier of its own after the passes.
    ///
    /// The `waves` buffer is not cleared: each wave's thread fills its
    /// whole state from the launch block before it runs.
    fn dispatch_on_host(
        &mut self,
        dispatch: &ComputeDispatch<'_>,
    ) -> Result<(u64, MadeDispatch), Unresolved> {
        let arguments = self.resolve.compute(dispatch)?;
        self.split_before_writing(&arguments.region)?;
        for (more, _) in &arguments.more {
            self.split_before_writing(more)?;
        }
        self.split_before_passes(arguments.passes.len())?;
        let list = self.list()?;
        // Before a later dispatch writes one of them the list is split, as
        // for a draw's regions: this one's reads leave it in a read state.
        self.read.extend(&arguments.learned_read);
        let ComputeArguments {
            pipeline,
            region,
            memory,
            more,
            regions,
            waves,
            stops,
            passes,
            images,
            learned,
            learned_read: _,
            stored,
            slots_passed_over,
            heap_records,
            assumes,
        } = arguments;
        // The resolver gives at most the entry's regions; any past them
        // would go unbound.
        debug_assert!(more.len() < regions && regions <= COMPUTE_REGIONS);
        // A region not given is bound to the first again: the launch block
        // gives it 0 dwords, so no read reaches it.
        let bound: [u64; COMPUTE_REGIONS] = std::array::from_fn(|n| match n {
            0 => memory,
            n => more.get(n - 1).map_or(memory, |&(_, at)| at),
        });
        let written: Vec<&ID3D12Resource> = std::iter::once(&region)
            .chain(more.iter().map(|(r, _)| r))
            .collect();
        // The title maps one page at many addresses, each a resource of its
        // own here: what was read and is read next through another than the one
        // written is ordered with the writes too.
        let to_unordered: Vec<_> = std::iter::once(aliasing(None, None))
            .chain(written.iter().map(|r| {
                transition(
                    r,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            }))
            .collect();
        let back: Vec<_> = written
            .iter()
            .flat_map(|r| {
                [
                    unordered(r),
                    transition(
                        r,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]
            })
            .chain(stored.iter().map(unordered))
            .chain([aliasing(None, None)])
            .collect();
        // SAFETY: a live buffer, held by the resolver until the list ran.
        let at = unsafe { waves.GetGPUVirtualAddress() };
        // SAFETY: the list is open. The pipeline, its root signature and
        // its shape tables are kept with `kept` until the GPU has run the
        // list; the region,
        // `waves` and the rings are the resolver's, live until the execute
        // is settled. A pass's groups are at most `COMPUTE_GROUPS_PER_PASS`,
        // far under D3D12's limit.
        unsafe {
            list.SetComputeRootSignature(&pipeline.root);
            list.SetPipelineState(&pipeline.state);
            list.ResourceBarrier(&to_unordered);
            list.SetComputeRootUnorderedAccessView(COMPUTE_WAVES_ROOT, at);
            // A region not given has 0 dwords in the launch block: no read
            // reaches the first bound again.
            for (root, at) in COMPUTE_WRITABLE_MEMORY_ROOTS
                .into_iter()
                .zip(bound)
                .take(regions)
            {
                list.SetComputeRootUnorderedAccessView(root, at);
            }
            list.SetComputeRootUnorderedAccessView(COMPUTE_STOPS_ROOT, stops);
            if let Some(ptr) = images {
                let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                list.SetComputeRootDescriptorTable(COMPUTE_IMAGE_ROOT, table);
            }
            if let Some(ptr) = learned {
                let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                list.SetComputeRootDescriptorTable(COMPUTE_LEARNED_ROOT, table);
            }
            if let Some(tables) = &pipeline.tables {
                tables.bind(&list);
            }
            for pass in &passes {
                list.SetComputeRootShaderResourceView(COMPUTE_LAUNCH_ROOT, pass.launch);
                list.Dispatch(pass.groups, 1, 1);
                list.ResourceBarrier(&[unordered(&waves)]);
            }
            list.ResourceBarrier(&back);
        }
        self.kept.push(pipeline);
        self.passes_held += passes.len();
        // Counted only once the dispatch is made.
        self.slots_passed_over += slots_passed_over;
        self.heap_records.add(heap_records);
        Ok((stops, assumes))
    }

    /// The host views of `draw`'s render targets and depth target, or
    /// [`Unresolved::Targets`] when the resolver has one of them not.
    #[allow(clippy::type_complexity)]
    fn targets(
        &self,
        draw: &Bindings,
    ) -> Result<
        (
            Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
            Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
        ),
        Unresolved,
    > {
        let targets = draw
            .targets
            .iter()
            .map(|target| self.resolve.render_target(target))
            .collect::<Option<Vec<_>>>()
            .ok_or(Unresolved::Targets)?;
        let depth = match &draw.depth {
            Some(target) => Some(
                self.resolve
                    .depth_target(target)
                    .ok_or(Unresolved::Targets)?,
            ),
            None => None,
        };
        Ok((targets, depth))
    }

    /// Sets on `list` all the graphics state a draw of `draw` reads but
    /// its topology: `set`'s pipeline, root arguments and views, and
    /// `draw`'s viewports, scissors, blend factor, stencil reference and
    /// depth bounds; and fills a placeholder target when `set` says to.
    fn set_draw_state(&mut self, list: &ID3D12GraphicsCommandList, draw: &Bindings, set: &Set) {
        let viewports: Vec<D3D12_VIEWPORT> = draw
            .viewports
            .iter()
            .map(|&[left, top, width, height, near, far]| D3D12_VIEWPORT {
                TopLeftX: left,
                TopLeftY: top,
                Width: width,
                Height: height,
                MinDepth: near,
                MaxDepth: far,
            })
            .collect();
        let scissors: Vec<RECT> = draw
            .scissors
            .iter()
            .map(|&[left, top, right, bottom]| RECT {
                left,
                top,
                right,
                bottom,
            })
            .collect();
        let bounds = draw.depth_bounds.unwrap_or(NO_DEPTH_BOUNDS);
        if bounds != self.depth_bounds {
            let bounded = list.cast::<ID3D12GraphicsCommandList1>();
            // SAFETY: the list is open; the decode took bounds in [0, 1],
            // the least first. A list without the call draws only with
            // pipelines that do not test them: those that do are not made.
            if let Ok(bounded) = bounded {
                unsafe { bounded.OMSetDepthBounds(bounds[0], bounds[1]) };
                self.depth_bounds = bounds;
            }
        }
        let (pipeline, arguments, targets) = (set.pipeline, set.arguments, set.targets);
        // A root signature that is not wide has the first two regions alone.
        // A mesh pipeline's always is wide: these are its waves' regions too.
        let regions = if pipeline.wide { COMPUTE_REGIONS } else { 2 };
        let memory = &arguments.memory[..regions];
        // Before a dispatch writes one of them the list is split.
        self.read.extend(memory);
        if let Some(learned) = &arguments.learned {
            if self.learned_read.replace(learned.list) != Some(learned.list) {
                self.read.extend(&learned.read[..]);
            }
        }
        // SAFETY: the list is open. The pipeline and root signature are
        // kept until the GPU has run the list; the views and addresses are
        // the resolver's, live until the execute is settled (see `Resolve`).
        // The decode capped every count and checked every viewport and
        // rectangle. The draw sets all the state it uses, so none is left
        // from an earlier draw.
        unsafe {
            list.SetGraphicsRootSignature(&pipeline.root);
            list.SetPipelineState(&pipeline.state);
            for (root, &at) in DRAW_MEMORY_ROOTS.into_iter().zip(memory) {
                list.SetGraphicsRootShaderResourceView(root, at);
            }
            if pipeline.wide {
                let written = arguments.written.as_ref();
                let at = written.map_or(arguments.vertex_stops, |region| {
                    region.buffer.GetGPUVirtualAddress()
                });
                list.SetGraphicsRootUnorderedAccessView(WRITTEN_ROOT, at);
            }
            list.SetGraphicsRootShaderResourceView(LAUNCH_ROOT, arguments.launch);
            list.SetGraphicsRootShaderResourceView(WAVES_ROOT, set.waves);
            list.SetGraphicsRootUnorderedAccessView(VERTEX_STOPS_ROOT, arguments.vertex_stops);
            list.SetGraphicsRootUnorderedAccessView(PIXEL_STOPS_ROOT, arguments.pixel_stops);
            list.SetGraphicsRootUnorderedAccessView(GEOMETRY_STOPS_ROOT, arguments.geometry_stops);
            if let Some(learned) = &arguments.learned {
                let [table, searched] = DRAW_LEARNED_ROOTS;
                let ptr = learned.table;
                let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                list.SetGraphicsRootDescriptorTable(table, handle);
                list.SetGraphicsRootShaderResourceView(searched, learned.list);
            }
            for (root, table) in [VERTEX_IMAGE_ROOT, IMAGE_ROOT]
                .into_iter()
                .zip(arguments.images)
            {
                if let Some(ptr) = table {
                    let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr };
                    list.SetGraphicsRootDescriptorTable(root, table);
                }
            }
            list.OMSetRenderTargets(
                targets.len() as u32,
                (!targets.is_empty()).then_some(targets.as_ptr()),
                false,
                set.depth.map(std::ptr::from_ref),
            );
            list.RSSetViewports(&viewports);
            list.RSSetScissorRects(&scissors);
            list.OMSetBlendFactor(Some(&draw.blend_factor));
            list.OMSetStencilRef(draw.stencil_ref);
            if let Some(&view) = targets.first().filter(|_| arguments.fill) {
                list.ClearRenderTargetView(view, &PLACEHOLDER_FILL, None);
                if let Some(first) = draw.targets.first() {
                    log_some(format!(
                        "placeholder fill of target resource {:#x} before a draw of description {}",
                        first.view.resource, draw.description
                    ));
                }
            }
        }
    }

    /// [`Host::clear`].
    fn clear_on_host(&mut self, clear: &Clear) -> Result<(), Unresolved> {
        let view = self
            .resolve
            .render_target(&clear.target)
            .ok_or(Unresolved::Targets)?;
        let list = self.list()?;
        // SAFETY: the list is open; the view is the resolver's, live and in
        // the render target state (see `Resolve`).
        unsafe { list.ClearRenderTargetView(view, &clear.color, None) };
        log_some(format!(
            "clear of target resource {:#x} to {:?}",
            clear.target.view.resource, clear.color
        ));
        Ok(())
    }

    /// Logs what became of `copy`, when [`FirstCopies`] says to.
    fn log_copy(&mut self, copy: &TextureCopy, made: Result<(), Unresolved>) {
        let states = |resource, parts| self.resolve.states(resource, parts);
        if let Some(line) = self.copies_logged.line(copy, made, states) {
            eprintln!("[graphics] replay: {line}");
        }
    }

    /// [`Host::barrier`].
    fn barrier_on_host(&mut self, barrier: &Barrier) -> Result<(), Unresolved> {
        // Asked before `resource`, which notes the state the barrier leaves.
        // Each part of a made texture always has a noted state (the
        // resolver's `texture_for` notes them with the texture, under one
        // lock), so a `Discard` cannot be refused after `resource` noted the
        // new one.
        let states = || self.resolve.states(barrier.resource, barrier.parts);
        let held_in = states();
        let resource = match self.resolve.resource(barrier).ok_or(Unresolved::Resource)? {
            Held::Made(resource) => resource,
            Held::NotYet => return Ok(()),
        };
        let moves: Option<Vec<_>> = (held_in.into_iter().zip(states()))
            .map(|(held_in, noted)| moved(barrier.kind, held_in, noted))
            .collect();
        let moves = moves.ok_or(Unresolved::Resource)?;
        let barriers = barrier::transitions(barrier.parts, &moves);
        if !barriers.is_empty() {
            record_barriers(&self.list()?, &resource, &barriers);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::{
        barrier, log_pieces_at_end, log_slow_wait, moved, note_failure, note_refused, reads_in,
        Copied, HostBarrier, ID3D12Resource, Owed, Resolve, TextureCopy, Unresolved, Viewed,
        BEFORE_WAIT,
    };
    use crate::compile_queue::Tier;
    use crate::urgent::UrgentMarks;
    use crate::watch;
    use anaconda_memory::list::barrier::{PartCounts, Parts};
    use anaconda_memory::list::resolve::resource_description;
    use anaconda_memory::list::target::fixture::{texture_desc, COLOR_FORMAT};
    use anaconda_memory::list::view::RESOURCE_DESC_BYTES;

    /// A resolver that keeps the last program and description marked
    /// urgent, each plus one so 0 is none, the last tier each got, the last
    /// resource put in unordered access, those the last copy and the last
    /// refused one were onto and the last viewed, and counts the
    /// times it is asked for the moves owed; each subresource is in the
    /// state its barrier's resource is numbered as.
    #[derive(Default)]
    struct Marks {
        program: AtomicUsize,
        description: AtomicUsize,
        tiers: std::sync::Mutex<[Option<Tier>; 2]>,
        opened: AtomicUsize,
        viewed: AtomicUsize,
        owed: AtomicUsize,
        copied: AtomicUsize,
        refused_copy: AtomicUsize,
    }

    impl Resolve for Marks {
        fn states(&self, resource: u64, parts: Parts) -> Vec<Option<u32>> {
            parts.numbers().map(|_| Some(resource as u32)).collect()
        }

        fn owed(&self) -> Vec<Owed> {
            self.owed.fetch_add(1, Ordering::Relaxed);
            Vec::new()
        }

        fn copied(&self, copy: &TextureCopy) -> Result<[ID3D12Resource; 2], Unresolved> {
            self.copied
                .store(copy.dst.resource as usize, Ordering::Relaxed);
            Err(Unresolved::Resource)
        }

        fn urgent_compute(&self, program: usize, tier: Tier) {
            self.program.store(program + 1, Ordering::Relaxed);
            self.tiers.lock().unwrap()[0] = Some(tier);
        }

        fn urgent_pipeline(&self, description: usize, tier: Tier) {
            self.description.store(description + 1, Ordering::Relaxed);
            self.tiers.lock().unwrap()[1] = Some(tier);
        }

        fn opened_unordered(&self, resource: u64) {
            self.opened.store(resource as usize, Ordering::Relaxed);
        }

        fn refused_copy(&self, dst: &Viewed) {
            let dst = dst.resource as usize;
            self.refused_copy.store(dst, Ordering::Relaxed);
        }

        fn texture_viewed(&self, viewed: &Viewed) {
            self.viewed
                .store(viewed.resource as usize, Ordering::Relaxed);
        }
    }

    #[test]
    fn a_barrier_moves_a_texture_from_and_to_the_states_the_resolver_knows() {
        let (before, after) = (barrier::STATE_RENDER_TARGET, barrier::STATE_TEXTURE_READ);
        let held = after & !barrier::STATE_DEPTH_READ;
        let uav = barrier::STATE_UNORDERED_ACCESS;
        let transition = HostBarrier::Transition { before, after };
        assert_eq!(moved(transition, None, None), Some([before, after]));
        assert_eq!(moved(transition, Some(uav), Some(held)), Some([uav, held]));
        let discard = HostBarrier::Discard { after };
        assert_eq!(moved(discard, None, Some(held)), None);
        assert_eq!(moved(discard, Some(uav), Some(held)), Some([uav, held]));
        // A write's barrier on a texture still in another state moves it.
        let write = HostBarrier::Unordered;
        assert_eq!(moved(write, None, None), Some([uav, uav]));
        assert_eq!(moved(write, Some(before), Some(uav)), Some([before, uav]));
    }

    #[test]
    fn what_a_resolver_does_not_know_to_have_run_whole_is_taken_as_stopped() {
        assert!(Arc::new(Marks::default()).stopped(0));
    }

    /// The product hands the replayer its resolver as an `Arc` behind a
    /// box (§12.4 step 39): an urgent mark, a resource put in unordered
    /// access, one viewed, a texture copy, a refused one, and what is asked
    /// of the states and of the moves owed (step 125) must reach the
    /// resolver, not the trait's default that does nothing.
    #[test]
    fn a_shared_resolver_is_handed_its_urgent_marks() {
        let marks = Arc::new(Marks::default());
        let resolve: Box<dyn Resolve> = Box::new(marks.clone());
        resolve.urgent_compute(4, Tier::Urgent);
        resolve.urgent_pipeline(6, Tier::MeshRefused);
        assert_eq!(marks.program.load(Ordering::Relaxed), 5);
        assert_eq!(marks.description.load(Ordering::Relaxed), 7);
        assert_eq!(
            *marks.tiers.lock().unwrap(),
            [Some(Tier::Urgent), Some(Tier::MeshRefused)],
            "each tier reaches the resolver"
        );
        resolve.opened_unordered(9);
        assert_eq!(marks.opened.load(Ordering::Relaxed), 9);
        let viewed = |resource| Viewed {
            resource,
            address: 0,
            desc: [0; RESOURCE_DESC_BYTES],
        };
        resolve.texture_viewed(&viewed(11));
        assert_eq!(marks.viewed.load(Ordering::Relaxed), 11);
        let desc = texture_desc(COLOR_FORMAT, 1, 1).try_into().unwrap();
        let counts = PartCounts::of(&resource_description(&desc)).unwrap();
        assert_eq!(resolve.states(13, Parts::all(counts)), [Some(13)]);
        assert!(resolve.owed().is_empty());
        assert_eq!(marks.owed.load(Ordering::Relaxed), 1);
        let copy = TextureCopy {
            dst: viewed(12),
            src: viewed(13),
            copied: Copied::Whole,
        };
        assert_eq!(resolve.copied(&copy).err(), Some(Unresolved::Resource));
        assert_eq!(marks.copied.load(Ordering::Relaxed), 12);
        resolve.refused_copy(&viewed(14));
        assert_eq!(marks.refused_copy.load(Ordering::Relaxed), 14);
    }

    /// A draw's or mesh dispatch's refusal while its pipeline compiles
    /// reaches the resolver with the tier given, once a description
    /// (§12.4 steps 51 and 70); another refusal never does.
    #[test]
    fn a_refusal_while_compiling_raises_the_entries_once_to_its_tier() {
        let marks = Marks::default();
        let mut urgent = UrgentMarks::default();
        let compiling = Unresolved::PipelineCompiling;
        let mut raised = |description, why, tier| {
            note_refused(&mut urgent, &marks, description, why, tier);
            let raised = marks.description.swap(0, Ordering::Relaxed);
            let tier = marks.tiers.lock().unwrap()[1].take();
            raised.checked_sub(1).zip(tier)
        };
        let (draw, mesh) = (Tier::DrawRefused, Tier::MeshRefused);
        assert_eq!(raised(6, Unresolved::Targets, draw), None, "not compiling");
        assert_eq!(raised(6, compiling, draw), Some((6, draw)));
        assert_eq!(raised(6, compiling, draw), None, "once");
        assert_eq!(raised(0, compiling, mesh), Some((0, mesh)));
    }

    /// A resolver that counts the times its pending pieces are asked for.
    #[derive(Default)]
    struct Pieces {
        asked: AtomicUsize,
    }

    impl Resolve for Pieces {
        fn pending_lines(&self, _last: usize, _ran: usize) -> Vec<String> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            Vec::new()
        }
    }

    /// A failed wait inside an execute logs the pieces where it is seen,
    /// once, and the execute's end does not repeat them (§12.4 step 63).
    #[test]
    fn a_failure_seen_inside_logs_its_pieces_once() {
        let pieces = Pieces::default();
        let mut failed = None;
        note_failure(&mut failed, "first".into(), &pieces, 0);
        note_failure(&mut failed, "second".into(), &pieces, 0);
        assert_eq!(failed.as_deref(), Some("first"), "the first is kept");
        log_pieces_at_end(failed.is_some(), &pieces, 0);
        assert_eq!(pieces.asked.load(Ordering::Relaxed), 1);
    }

    /// A failure at the execute's own submit was not seen inside, so the
    /// end logs its pieces.
    #[test]
    fn a_failure_at_the_end_logs_its_pieces() {
        let pieces = Pieces::default();
        log_pieces_at_end(false, &pieces, 0);
        assert_eq!(pieces.asked.load(Ordering::Relaxed), 1);
    }

    /// A logged slow wait names its list's pieces from the length the hang
    /// watch calls slow (§12.4 step 111).
    #[test]
    fn a_wait_the_hang_watch_calls_slow_names_its_pieces() {
        let pieces = Pieces::default();
        let asked = |waited| {
            log_slow_wait(&pieces, waited, "a wait", BEFORE_WAIT, 0);
            pieces.asked.load(Ordering::Relaxed)
        };
        assert_eq!(asked(watch::SLOW - std::time::Duration::from_micros(1)), 0);
        assert_eq!(asked(watch::SLOW), 1);
    }

    #[test]
    fn a_read_counts_only_inside_the_buffer() {
        let (start, bytes) = (0x1000, 0x100);
        assert!(reads_in(&[0x10, start], start, bytes), "its first byte");
        assert!(
            reads_in(&[start + bytes - 1], start, bytes),
            "its last byte"
        );
        assert!(!reads_in(&[start + bytes], start, bytes), "just past it");
        assert!(!reads_in(&[start - 1], start, bytes), "just before it");
        assert!(!reads_in(&[], start, bytes), "nothing read");
    }
}
