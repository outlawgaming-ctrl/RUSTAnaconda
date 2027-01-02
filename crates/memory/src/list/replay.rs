//! Replay of recorded lists, as pure logic (docs/shader-draw-form.md §9.6,
//! §9.9 step 10).
//!
//! [`replay`] walks each list's commands with the one state fold
//! ([`Bound`]) and hands every draw and clear that decodes whole to a
//! [`Host`]. Whatever the recording does not prove is refused with one
//! [`Unresolved`] reason and counted in [`Executed`]; nothing is guessed,
//! cut short or made with a default. The payload bytes are the title's, so
//! every value that goes to the host unchanged is checked here first.
//!
//! The decode proves only what was recorded. A list call that was not
//! recorded (an unserved slot, or a served slot whose check failed, which
//! leaves the state before it bound) marks the recording
//! ([`Recording::mark`]), and every draw, clear, dispatch and texture copy
//! after the mark is refused first, as [`Unresolved::Marked`] (§9.9 step
//! 11): it
//! may hold stale state or hit a target in an unknown resource state. The
//! mark lasts to the list's reset, since the dropped call may have set
//! state any later draw depends on.
//!
//! A direct dispatch (slot 14) of a compute program that has an entry
//! is handed to the host as a [`ComputeDispatch`] (compute replay plan
//! C3): the program, the compute root tables and constants bound and the
//! groups. An indirect one (slot 61) is too, with the groups the host
//! reads in command order, as an indirect mesh dispatch's are (compute
//! replay plan C7), and counted
//! [`Executed::dispatches_indirect_assumed`]. It is refused by name under
//! no compute program
//! ([`Unresolved::ComputeNotBound`]), one that has no entry
//! ([`Unresolved::ComputeUndescribed`]) or whose groups are too large
//! ([`Unresolved::ComputeGroupShared`]; one of a program the owner named
//! a partial writer whose writes are not known stales nothing, counted in
//! [`Executed::group_shared_skipped`], docs/shader-draw-form.md §12.4 step
//! 28), an indirect argument not found or
//! read ([`Unresolved::ComputeIndirect`]), in a buffer replay cannot read
//! fresh ([`Unresolved::ComputeIndirectGpuWritten`], or
//! [`Unresolved::ComputeIndirectStale`] after a refused writer) or past
//! [`super::DISPATCH_GROUPS_MAX`] ([`Unresolved::ComputeIndirectRange`]),
//! and with more groups in all than the host runs for one
//! ([`Unresolved::ComputeGroups`]); the host refuses it for its launch
//! SGPRs ([`super::resolve::dispatch_sgprs`]), and a host that makes no
//! compute work as [`Unresolved::Compute`]. Each refused
//! dispatch is shown to the host, with the compute program and root
//! arguments bound for it ([`Dispatch`], [`Host::refused_dispatch`]), as
//! evidence of the title's compute work; one refused after marks counts
//! in [`MARKED_DISPATCHES`] at each one's slot (docs/shader-draw-form.md
//! §12.4 steps 7 and 129). An indirect mesh dispatch
//! whose count was not found or read, or lies in a buffer the GPU may
//! write that replay cannot read fresh, is shown to the host with the
//! compute dispatches and buffer barriers
//! its list holds before it, since the list's start or its last mesh
//! dispatch ([`MeshIndirectRefused`], [`Host::refused_mesh_indirect`]),
//! the evidence of which pass writes its count. A mesh
//! dispatch (slot 129) of `(n, 1, 1)` groups under a mesh pipeline with a
//! description is handed to the host as a [`MeshDraw`]: what a draw
//! binds ([`Bindings`], decoded as a draw's is) and its groups
//! (docs/shader-draw-form.md §12.4 step 4). It is counted with the draws,
//! and refused by name under no mesh pipeline ([`Unresolved::MeshNotBound`]),
//! under one with no pixel shader and no depth format
//! ([`Unresolved::MeshNoPixel`]) or whose
//! stream was refused ([`Unresolved::MeshUndescribed`]), as its bind
//! carries ([`super::MeshGap`], step 25), and with groups in y or z
//! ([`Unresolved::MeshGroups`]). An indirect mesh
//! dispatch (slot 61) is made as a direct one, from the group counts the
//! host reads in command order where the queue found them
//! ([`Recording::argument`], [`Host::read_argument`], compute replay plan
//! C6), and counted [`Executed::draws_mesh_indirect_assumed`]. Whether
//! the bytes may be read is [`super::indirect::Written`]'s rule, which
//! replay keeps from the buffer barrier records and the dispatches it
//! makes or refuses ([`Stale`]): a buffer the CPU writes is read at once
//! (but once the work has run that a made draw's vertices may have stored
//! it in, which the host alone knows, step 130), a fresh one once the host's
//! work so far has run ([`Executed::indirect_flushes`]). A count of 0 is nothing to draw
//! ([`Executed::indirect_empty`]), shown to the host
//! ([`Host::empty_indirect`]); one from a buffer the CPU writes counts as
//! assumed ([`Executed::mesh_indirect_empty_assumed`]), since nothing
//! proves the title's GPU did not write it. The count is refused first:
//! not found or not read ([`Unresolved::MeshIndirect`]), in a buffer whose writes
//! replay does not order ([`Unresolved::MeshIndirectGpuWritten`]) or that
//! a refused dispatch left stale ([`Unresolved::MeshIndirectStale`]), past
//! [`super::DISPATCH_GROUPS_MAX`] ([`Unresolved::MeshIndirectRange`]),
//! then a direct dispatch's reasons; one refused for its count is counted
//! again by the pipeline reason it would meet next
//! ([`Executed::mesh_indirect_pipelines`]), so a run shows what a count
//! that reads would still refuse, but for a pipeline the host does not make
//! ([`Unresolved::PipelineNotMade`]). A draw call under a mesh pipeline is
//! refused ([`Unresolved::MeshPipeline`]). A draw under
//! the console's rectangle list is handed to the host as a triangle list,
//! three vertices a rectangle, for a rectangle pipeline's geometry entry to
//! complete (design/rect-list.md §5); it is refused under a pipeline that
//! is not a rectangle pipeline ([`Unresolved::RectangleTopologyType`]) and
//! for a vertex count that is not whole rectangles
//! ([`Unresolved::RectangleVertices`]). So is a triangle list under a
//! rectangle pipeline ([`Unresolved::TrianglesUnderRectangles`]) or a
//! pipeline of another topology type ([`Unresolved::TopologyType`]), and a
//! draw with a graphics root view
//! bound that is not a CBV or SRV of the bound root signature
//! ([`Unresolved::RootView`]), with a target whose descriptor held no view
//! the host made when the list was recorded ([`Unresolved::TargetView`]).
//! Graphics root constants bound pass to the host in [`Draw::constants`]
//! (§9.9 step 8), checked last as a payload, and the root descriptor tables
//! bound in [`Draw::tables`]. An indexed draw
//! (slot 13) decodes as a draw does, then needs an index buffer bound
//! (slot 47, [`Unresolved::IndexBuffer`]) that holds its indices
//! ([`Unresolved::IndexRange`]). An indirect draw (slot 61) is refused by
//! name whatever is bound ([`Unresolved::DrawIndirect`]), and leaves the
//! work after it alone, as any refused draw does.
//!
//! A value write (slot 71) is the queue's to make at the execute, not
//! replay's: replay skips it.
//!
//! A barrier (slot 146) is handed to the host in command order, record by
//! record, between the draws and clears around it, and after a mark too: it
//! reads no bound state, and skipping it would leave the host resource's
//! state out of step with the title's for later lists. Each mip, slice and
//! plane of a texture has a state of its own (§12.4 step 125), and what is
//! said here of a subresource is so of each one a record's range names
//! ([`Parts::of_range`]). A record whose layouts have no host state is
//! refused ([`Unresolved::Layout`]), and one whose range is not inside its
//! texture ([`Unresolved::Range`]), which may have meant any subresource of
//! it. One to undefined is taken and asks the host nothing, and its
//! subresources stay as they were, in step or out (§12.4 step 83). A
//! refused record leaves its subresources out of step, which [`Stale`] keeps
//! across lists and executes, until a later record on them has the host
//! move them from wherever it holds them. One back to where the title had
//! them before is no exception: the host's may have been elsewhere, if no
//! record named them before. One to a layout with no host state is refused
//! there as [`Unresolved::Barrier`], the host unasked. Every draw and clear
//! that decodes whole with a target on an out-of-step subresource is refused
//! ([`Unresolved::Barrier`]). The state of a texture a draw's or dispatch's
//! shaders read or store to is the host's to check. A
//! barrier call that was not recorded ([`Command::LostBarrier`]) puts
//! every resource out of step for good.
//!
//! A copy into a texture (slots 85 and 86, docs/shader-draw-form.md §12.4
//! step 128) is handed to the host in command order as a [`TextureCopy`].
//! It is refused by name after a mark, as the lost call may have written
//! what it copies, of a form that is not served ([`Unresolved::CopyForm`]),
//! and with a subresource it copies from or onto out of step; then the
//! host's reasons. A refused
//! one leaves the work after it alone, for it sets no state: the host is
//! shown it ([`Host::refused_copy`]), so that what reads its destination
//! can be counted.
//!
//! The vertex buffer views bound pass to the host in
//! [`Draw::vertex_buffers`] (design vertex-fetch.md F7), for an indexed draw
//! too, as the title gave them: the resolver checks them against the
//! description's fetch (`list::resolve::fetch_buffer`). A view whose bytes
//! are not in the arena refuses the draw ([`Unresolved::Payload`]).

use super::barrier::TEXTURE_BARRIER_BYTES;
use super::barrier::{
    host_barrier, layout_state, BufferEntry, HostBarrier, PartCounts, Parts, TextureBarrier,
    BUFFER_ENTRY_BYTES, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, TEXTURE_BARRIERS_MAX,
};
use super::copy::TextureCopy;
use super::indirect::{
    Argument, Freshness, StaledBy, Staler, ViewWrite, Writer, Writes, Written, WrittenCounts,
};
use super::query::{Query, Resolve};
use super::resolve::COMPUTE_GROUPS_MAX;
use super::table::{TableRead, VIEW_HEAP_INDEX};
use super::target::{bound_targets, depth_target, render_targets, Target, TargetKind};
use super::{
    draw_refusal, indexed_draw_refusal, u32_at, Bound, Command, ComputeForm, IndexBuffer, MeshGap,
    Pipeline, PlanChanged, ProgramWrites, Recording, Refusal, RootView, Span, Topology,
    VertexBuffer, BLEND_FACTOR_BYTES, CLEAR_COLOR_BYTES, CPU_HANDLE_BYTES, RECT_BYTES,
    RENDER_TARGETS_MAX, ROOT_CONSTANTS_MAX, ROOT_CONSTANT_BYTES, SAMPLE_MASK_ALL, VIEWPORTS_MAX,
    VIEWPORT_BYTES, WORD_BYTES,
};
use anaconda_pipeline::launch::WRITE_SLOT_TABLES;
use anaconda_pipeline::{TOPOLOGY_RECTANGLE, TOPOLOGY_TRIANGLE};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

/// The lowest viewport origin D3D12 takes (`D3D12_VIEWPORT_BOUNDS_MIN`).
pub const VIEWPORT_BOUNDS_MIN: i32 = -32768;

/// The highest viewport edge D3D12 takes (`D3D12_VIEWPORT_BOUNDS_MAX`).
pub const VIEWPORT_BOUNDS_MAX: i32 = 32767;

/// Why a recorded draw, clear, dispatch, barrier or texture copy was not
/// made. One reason each: the first the decode finds, in this order, then
/// the first the host gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unresolved {
    /// A list call before it was not recorded (the draw dump names its
    /// slot): an unserved slot, or a served slot whose check failed.
    Marked,
    /// An indirect draw (slot 61 with a draw argument): replay reads no
    /// draw's numbers from an argument buffer, so it refuses each one
    /// before it looks at the state bound (docs/shader-draw-form.md §12.4
    /// step 81).
    DrawIndirect,
    /// [`draw_refusal`] gave a reason (the draw dump names which).
    State,
    /// No viewports, scissor rectangles or blend factor were set in this
    /// list.
    Unset,
    /// A payload span outside the arena, ragged, empty or over a named
    /// cap, or a viewport or rectangle D3D12 does not take.
    Payload,
    /// A clear with rectangles: no call site passed that form.
    Rectangles,
    /// No primitive topology is set: slot 20 was not called in this list,
    /// or its last call passed a value that is not served.
    Topology,
    /// The console's rectangle list under a pipeline whose topology type
    /// is not the rectangle list: the host pipeline has no geometry entry
    /// to make each fourth corner, and as triangles it would cover half of
    /// each rectangle.
    RectangleTopologyType,
    /// The console's rectangle list with a vertex count that is not a
    /// multiple of three, whole rectangles: no logged draw has one, and
    /// what the console does with the remainder is not established.
    RectangleVertices,
    /// A triangle list under a rectangle-list pipeline, whose geometry
    /// entry would draw each triangle as a rectangle.
    TrianglesUnderRectangles,
    /// The bound pipeline's topology type is not the triangle a triangle
    /// list draws under; D3D12 does not check this.
    TopologyType,
    /// No host pipeline for the description number.
    Pipeline,
    /// The host pipeline of the description number could not be made
    /// (logged once): an entry that cannot be lowered or that the host
    /// compiler refuses, a pipeline D3D12 refuses, or a number with no
    /// description.
    PipelineNotMade,
    /// The host pipeline's entries are still compiling on workers, or its
    /// state is being made there; a draw after both are done is made.
    PipelineCompiling,
    /// A handle names no host view, or a single range of more than one
    /// target, whose later handles only the api side can step to.
    Targets,
    /// The shader inputs are not built: the memory (step 7), the launch
    /// block (step 8) and the stop counters (step 12).
    Arguments,
    /// A graphics root view is bound (slot 44) that is not a CBV or SRV
    /// of the bound root signature: a UAV, which nothing writes back yet,
    /// or a view whose kind the signature did not give.
    RootView,
    /// A render target, depth target or cleared target whose descriptor
    /// held no view the host made (device methods 20 and 21) when the
    /// list method was recorded: a view of a form not served, or a slot
    /// the title wrote itself.
    TargetView,
    /// The launch map names root constants the draw has none of at that
    /// root parameter, or more than the last slot 40 call there set
    /// (`list::resolve::launch_sgprs`, §9.9 step 8).
    RootConstants,
    /// The launch map names a descriptor table the draw has none bound at
    /// (slot 36), at that root parameter (`list::resolve::launch_sgprs`).
    RootTable,
    /// An indexed draw with no index buffer bound (slot 47 was not
    /// called in this list, or its last call passed a null view), or one
    /// the host names no buffer for.
    IndexBuffer,
    /// An indexed draw whose start index and indices reach past the bound
    /// index buffer's size.
    IndexRange,
    /// A dispatch that decodes whole, which the host makes none of: a host
    /// that makes no compute work (every host but the first real
    /// resolver's, compute replay plan C4).
    Compute,
    /// A dispatch while no compute pipeline with a read program is bound:
    /// none in this list, a graphics or mesh one, or one whose code was not
    /// read ([`Command::NoPipeline`]).
    ComputeNotBound,
    /// A dispatch of a compute program that has no compute entry
    /// ([`super::ComputeForm::Undescribed`], why logged once a program).
    ComputeUndescribed,
    /// A dispatch of a compute program whose groups have more threads than
    /// a compute entry runs together ([`super::ComputeForm::GroupShared`]).
    ComputeGroupShared,
    /// An indirect dispatch (slot 61 with a dispatch argument) whose group
    /// counts were not read: the queue found the argument's bytes outside
    /// its buffer, or no execute looked, or the host could not read them
    /// (compute replay plan C7).
    ComputeIndirect,
    /// An indirect dispatch whose argument buffer the title's GPU may
    /// write, by work replay does not order with it: a list copy or a
    /// query resolve marked it, or no buffer barrier record replay followed
    /// opened it
    /// ([`super::indirect::Freshness::Unordered`]).
    ComputeIndirectGpuWritten,
    /// An indirect dispatch whose argument buffer was open for unordered
    /// access while replay refused a dispatch: what that dispatch would
    /// have written never landed, so the count is stale
    /// ([`super::indirect::Freshness::Stale`]).
    ComputeIndirectStale,
    /// An indirect dispatch whose count read past
    /// [`super::DISPATCH_GROUPS_MAX`] in x, y or z: D3D12 takes no such
    /// dispatch, so the bytes are most likely not a count.
    ComputeIndirectRange,
    /// A dispatch of more groups in all, x times y times z, than the host
    /// runs for one ([`groups_in_all`], docs/shader-draw-form.md §12.4 step
    /// 82).
    ComputeGroups,
    /// A dispatch whose program has a store through a slot that holds a view
    /// the host made read only ([`read_only_store`], logged once a program
    /// with the slot). By the program's code: Direct3D takes any descriptor
    /// in a slot whose store no wave reaches.
    ComputeStoreReadOnly,
    /// A dispatch whose program's launch rows name a table slot that holds
    /// no view the host made when the queue read it at the execute: a view
    /// of a form not served, a free-list link, or a table not read
    /// (`list::resolve::dispatch_buffers`, logged once a program with the
    /// slot's dwords; compute replay plan D).
    ComputeDescriptor,
    /// A barrier record whose layouts have no host state
    /// ([`host_barrier`]).
    Layout,
    /// A barrier record whose resource the host names no resource for, or a
    /// texture copy one of whose textures it did not make.
    Resource,
    /// A barrier record whose subresource range is not inside its texture,
    /// or is of no slice or plane ([`Parts::of_range`]): what it meant to
    /// move is not known.
    Range,
    /// A draw or clear while a subresource of its target is out of step
    /// ([`Stale`]): it may be in an unknown state. Or a barrier record on
    /// out-of-step subresources whose layout after has no host state. Or a
    /// texture copy with a subresource it copies from or onto out of step,
    /// or in a state D3D12 copies none from or to.
    Barrier,
    /// The pipeline's render target formats, their count or its sample
    /// count differ from the bound views' or their resources', or its
    /// depth format from the bound depth view's (none on one side and one
    /// on the other included). D3D12 does not check this.
    TargetFormat,
    /// The entries' launch SGPRs are not filled: the description's
    /// user-SGPR tables are refused (`anaconda_pipeline::launch`, logged
    /// once a description), name a root view that is not bound, name no
    /// root view, or name an SGPR not filled yet
    /// (`list::resolve::launch_sgprs`).
    LaunchSgprs,
    /// The launch of a compute program or of a description names the view
    /// heap's base (a kind 5 row) and the list binds no CBV/SRV/UAV heap
    /// (slot 32): its SGPR has no value (`list::resolve::dispatch_sgprs`
    /// and `launch_sgprs`, docs/shader-draw-form.md §12.4 steps 21 and
    /// 104).
    ViewHeapUnbound,
    /// The root view's address is in no tracked region of title memory,
    /// or its region could not be opened (logged), or holds 2^32 dwords or
    /// more; or the low half of the draw's table handle, which is all its
    /// SGPR holds, names a dword of that region other than the table's
    /// (`list::resolve::table_shadowed`, logged once a description).
    Memory,
    /// The description's vertex entry fetches from a slot the draw binds
    /// no vertex buffer at, or from a buffer the fetch cannot read
    /// (`anaconda_wave::fetch::Buffer::checked`; `list::resolve::fetch_buffer`,
    /// design vertex-fetch.md F7).
    VertexBuffer,
    /// The bound pipeline's input layout gives its vertex shader another
    /// fetch plan than its description's entries were made with
    /// ([`Draw::plan_changed`], design vertex-fetch.md F3).
    LayoutChanged,
    /// A root view chose the draw's memory region and the bytes of the
    /// vertex buffer its entry fetches from are not all inside it: one
    /// region a draw is all that is bound (`list::resolve::region_refusal`,
    /// design vertex-fetch.md F7).
    FetchRegion,
    /// A direct mesh dispatch under a described mesh pipeline that the
    /// host does not make (docs/shader-draw-form.md §12.4): its pipeline's
    /// facts carry no mesh, it has no passes, or the resolver makes no
    /// mesh draws.
    MeshDispatch,
    /// An indirect mesh dispatch (slot 61 with a mesh argument) whose group
    /// counts were not read: the queue found the argument's bytes outside
    /// its buffer, or no execute looked, or the host could not read them
    /// (§12.4 step 6, compute replay plan C6).
    MeshIndirect,
    /// An indirect mesh dispatch whose argument buffer the title's GPU may
    /// write, by work replay does not order with it: a list copy from a
    /// GPU-written buffer landed in it (on the CPU, before replay), a query
    /// resolve names it (written on the CPU, after replay), or no buffer
    /// barrier record replay followed opened it
    /// ([`super::indirect::Freshness::Unordered`]).
    MeshIndirectGpuWritten,
    /// An indirect mesh dispatch whose argument buffer was open for
    /// unordered access while replay refused a dispatch: what that dispatch
    /// would have written never landed, so the count is stale
    /// ([`super::indirect::Freshness::Stale`]).
    MeshIndirectStale,
    /// An indirect mesh dispatch whose count read past
    /// [`super::DISPATCH_GROUPS_MAX`] in x, y or z: slot 129 serves no
    /// such count, so the bytes are most likely not one.
    MeshIndirectRange,
    /// A mesh dispatch under a mesh pipeline whose stream has no pixel
    /// shader and no depth format ([`MeshGap::NoPixelShader`]): it draws
    /// nothing, so no draw entries are made (docs/shader-draw-form.md
    /// §12.4 steps 25 and 27).
    MeshNoPixel,
    /// A mesh dispatch under a mesh pipeline whose stream was refused
    /// when it was made ([`MeshGap::EntriesRefused`], logged then).
    MeshUndescribed,
    /// A draw (slot 12 or 13) while a mesh pipeline is bound: how the
    /// console draws a pipeline whose vertex stage is its primitive shader
    /// for a draw call is not established (docs/shader-draw-form.md §12).
    MeshPipeline,
    /// A mesh dispatch (slot 129) while no mesh pipeline is bound: a
    /// graphics pipeline or none, which have no waves to run.
    MeshNotBound,
    /// A mesh dispatch of groups in y or z: the mesh shaders read their
    /// group from one launch VGPR as a flat number (docs/shader-draw-form.md
    /// §12.1), and every logged dispatch is `(n, 1, 1)`.
    MeshGroups,
    /// A mesh draw whose bound targets are the one signature every device
    /// loss followed ([`super::resolve::mesh_fault_guard`]), refused while
    /// the guard is on (docs/shader-draw-form.md §12.4 step 64).
    MeshFaultGuard,
    /// A texture copy (slot 85 or 86) of a form replay does not make
    /// ([`super::copy::CopyRefusal`], docs/shader-draw-form.md §12.4 step
    /// 128).
    CopyForm,
    /// A texture copy from a resource the host has no texture of: nothing it
    /// made wrote it, so the host holds none of its texels; the title's
    /// memory may (§12.4 step 128).
    CopySource,
    /// As [`Unresolved::CopySource`], of a source whose address the title
    /// viewed with no resource object (device method 70): its texels are
    /// likely the bytes there, which no copy is made from.
    CopySourceAtAddress,
    /// This GPU replays nothing, or a host graphics call failed (logged).
    Host,
}

impl Unresolved {
    /// How many reasons there are: [`Unresolved::Host`] is the last.
    pub const COUNT: usize = Unresolved::Host as usize + 1;

    /// Every reason, in order.
    pub const ALL: [Unresolved; Unresolved::COUNT] = [
        Unresolved::Marked,
        Unresolved::DrawIndirect,
        Unresolved::State,
        Unresolved::Unset,
        Unresolved::Payload,
        Unresolved::Rectangles,
        Unresolved::Topology,
        Unresolved::RectangleTopologyType,
        Unresolved::RectangleVertices,
        Unresolved::TrianglesUnderRectangles,
        Unresolved::TopologyType,
        Unresolved::Pipeline,
        Unresolved::PipelineNotMade,
        Unresolved::PipelineCompiling,
        Unresolved::Targets,
        Unresolved::Arguments,
        Unresolved::RootView,
        Unresolved::TargetView,
        Unresolved::RootConstants,
        Unresolved::RootTable,
        Unresolved::IndexBuffer,
        Unresolved::IndexRange,
        Unresolved::Compute,
        Unresolved::ComputeNotBound,
        Unresolved::ComputeUndescribed,
        Unresolved::ComputeGroupShared,
        Unresolved::ComputeIndirect,
        Unresolved::ComputeIndirectGpuWritten,
        Unresolved::ComputeIndirectStale,
        Unresolved::ComputeIndirectRange,
        Unresolved::ComputeGroups,
        Unresolved::ComputeStoreReadOnly,
        Unresolved::ComputeDescriptor,
        Unresolved::Layout,
        Unresolved::Resource,
        Unresolved::Range,
        Unresolved::Barrier,
        Unresolved::TargetFormat,
        Unresolved::LaunchSgprs,
        Unresolved::ViewHeapUnbound,
        Unresolved::Memory,
        Unresolved::VertexBuffer,
        Unresolved::LayoutChanged,
        Unresolved::FetchRegion,
        Unresolved::MeshDispatch,
        Unresolved::MeshIndirect,
        Unresolved::MeshIndirectGpuWritten,
        Unresolved::MeshIndirectStale,
        Unresolved::MeshIndirectRange,
        Unresolved::MeshNoPixel,
        Unresolved::MeshUndescribed,
        Unresolved::MeshPipeline,
        Unresolved::MeshNotBound,
        Unresolved::MeshGroups,
        Unresolved::MeshFaultGuard,
        Unresolved::CopyForm,
        Unresolved::CopySource,
        Unresolved::CopySourceAtAddress,
        Unresolved::Host,
    ];
}

/// Draws refused as [`Unresolved::State`] in this process, by
/// [`Refusal::kind`]: evidence for which state gap drops the most draws.
pub static STATE_REFUSED: [AtomicU64; Refusal::KINDS] =
    [const { AtomicU64::new(0) }; Refusal::KINDS];

/// List slots [`MARKED_REFUSED`] counts apart; a mark at a higher slot
/// counts in the last entry.
pub const MARKED_SLOTS: usize = 256;

/// Draws refused as [`Unresolved::Marked`] in this process, by list slot:
/// one is counted at each slot that marked its list before it, as it stays
/// refused until every one of them is served (docs/shader-draw-form.md
/// §12.4 step 129).
pub static MARKED_REFUSED: [AtomicU64; MARKED_SLOTS] = [const { AtomicU64::new(0) }; MARKED_SLOTS];

/// Dispatches refused as [`Unresolved::Marked`] in this process, by list
/// slot, as [`MARKED_REFUSED`] counts draws: which unrecorded list method
/// drops the most compute work.
pub static MARKED_DISPATCHES: [AtomicU64; MARKED_SLOTS] =
    [const { AtomicU64::new(0) }; MARKED_SLOTS];

/// Texture copies refused as [`Unresolved::Marked`] in this process, by list
/// slot, as [`MARKED_REFUSED`] counts draws (§12.4 step 128).
pub static MARKED_COPIES: [AtomicU64; MARKED_SLOTS] = [const { AtomicU64::new(0) }; MARKED_SLOTS];

/// Mesh dispatches refused as [`Unresolved::Marked`] in this process, by
/// list slot, as [`MARKED_REFUSED`] counts every draw: direct ones first,
/// then indirect ones (docs/shader-draw-form.md §12.4 step 58).
pub static MARKED_MESH: [[AtomicU64; MARKED_SLOTS]; 2] =
    [const { [const { AtomicU64::new(0) }; MARKED_SLOTS] }; 2];

/// Mesh draws refused as [`Unresolved::MeshIndirectStale`] in this
/// process, by the kind of the work that first left their argument's
/// buffer stale since it was last opened ([`StaledBy::kind`]; the last
/// entry: none kept, [`MESH_STALE_NOT_KEPT`]): what to serve first so
/// mesh draws are made (docs/shader-draw-form.md §12.4 step 34).
pub static MESH_STALE_BY: [AtomicU64; StaledBy::KINDS + 1] =
    [const { AtomicU64::new(0) }; StaledBy::KINDS + 1];

/// Compute dispatches refused as [`Unresolved::ComputeIndirectStale`] in
/// this process, by the kind of their argument's first staler, in
/// [`MESH_STALE_BY`]'s form: what to serve first so a chain of indirect
/// dispatches runs (docs/shader-draw-form.md §12.4 step 47).
pub static COMPUTE_STALE_BY: [AtomicU64; StaledBy::KINDS + 1] =
    [const { AtomicU64::new(0) }; StaledBy::KINDS + 1];

/// The entry of [`MESH_STALE_BY`] and [`COMPUTE_STALE_BY`] for a stale
/// buffer whose first staler was not kept: never, as every staling keeps
/// one, so a count here is a bug the line shows.
pub const MESH_STALE_NOT_KEPT: usize = StaledBy::KINDS;

/// Counts one indirect dispatch of `kind` refused for its argument's
/// buffer, first left stale by `staler`, in [`MESH_STALE_BY`] or
/// [`COMPUTE_STALE_BY`].
fn count_stale(kind: IndirectKind, staler: Option<Staler>) {
    let counts = match kind {
        IndirectKind::Mesh => &MESH_STALE_BY,
        IndirectKind::Compute => &COMPUTE_STALE_BY,
    };
    let by = staler.map_or(MESH_STALE_NOT_KEPT, |(_, by)| by.kind());
    counts[by].fetch_add(1, Ordering::Relaxed);
}

/// `counts`, [`MESH_STALE_BY`]'s form, by first staler, most first, each
/// as its log text and count: a refusal's reason, `stopped`, `stopped,
/// writes unknown`, `before its first record`, `not kept`.
pub fn mesh_stale_said(counts: &[AtomicU64; StaledBy::KINDS + 1]) -> String {
    let named = StaledBy::all().map(|by| (by.to_string(), by.kind()));
    let named = named.chain([("not kept".to_string(), MESH_STALE_NOT_KEPT)]);
    let mut said: Vec<_> = named
        .map(|(name, kind)| (name, counts[kind].load(Ordering::Relaxed)))
        .filter(|&(_, n)| n != 0)
        .collect();
    said.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let said: Vec<_> = said.iter().map(|(name, n)| format!("{name} {n}")).collect();
    said.join(", ")
}

/// Counts one refusal after marks at the list `slots` in `counts`, once at
/// each: a slot past the last entry counts in the last.
fn count_marked(counts: &[AtomicU64; MARKED_SLOTS], slots: impl Iterator<Item = usize>) {
    for slot in slots {
        counts[slot.min(MARKED_SLOTS - 1)].fetch_add(1, Ordering::Relaxed);
    }
}

/// How many distinct sample masks [`SAMPLE_MASKS_SET`] keeps.
pub const SAMPLE_MASKS_KEPT: usize = 4;

/// The first [`SAMPLE_MASKS_KEPT`] distinct sample masks that are not all
/// ones replayed lists set in this process: what the console's mask was
/// set to while draws under it were refused ([`Refusal::SampleMask`]), for
/// the replayer to log. Kept once per replayed mask command, not per
/// refused draw, so no draw takes its lock.
pub static SAMPLE_MASKS_SET: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The distinct sample masks [`SAMPLE_MASKS_SET`] kept, for the
/// replayer's line of draws refused by kind, or `None` while it holds none.
pub fn sample_masks_said() -> Option<String> {
    let kept = SAMPLE_MASKS_SET
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    masks_said(&kept)
}

/// `masks` in hex, after what they are, or `None` for none.
fn masks_said(masks: &[u64]) -> Option<String> {
    let masks: Vec<_> = masks.iter().map(|m| format!("{m:#x}")).collect();
    (!masks.is_empty()).then(|| format!("sample masks set {}", masks.join(" ")))
}

/// Keeps `mask`, a replayed sample mask that is not all ones, in
/// [`SAMPLE_MASKS_SET`] while it has room and does not hold it.
fn keep_sample_mask(mask: u64) {
    let mut kept = SAMPLE_MASKS_SET
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if kept.len() < SAMPLE_MASKS_KEPT && !kept.contains(&mask) {
        kept.push(mask);
    }
}

/// [`Unresolved::State`], counting `why` in [`STATE_REFUSED`].
fn state_refused(why: Refusal) -> Unresolved {
    STATE_REFUSED[why.kind()].fetch_add(1, Ordering::Relaxed);
    Unresolved::State
}

/// How many draws or clears were refused, by reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally([u64; Unresolved::COUNT]);

// Written out: arrays past 32 derive no Default.
impl Default for Tally {
    fn default() -> Tally {
        Tally([0; Unresolved::COUNT])
    }
}

impl Tally {
    /// Counts one refused for `why`.
    pub fn add(&mut self, why: Unresolved) {
        self.0[why as usize] += 1;
    }

    /// Counts `count` refused for `why`.
    fn add_count(&mut self, why: Unresolved, count: u64) {
        self.0[why as usize] += count;
    }

    /// Adds every count of `other`.
    pub fn merge(&mut self, other: &Tally) {
        for (mine, theirs) in self.0.iter_mut().zip(other.0) {
            *mine += theirs;
        }
    }

    /// How many were refused for `why`.
    pub fn of(&self, why: Unresolved) -> u64 {
        self.0[why as usize]
    }

    /// How many were refused in all.
    pub fn total(&self) -> u64 {
        self.0.iter().sum()
    }

    /// Each reason with a count, and its count.
    pub fn reasons(&self) -> impl Iterator<Item = (Unresolved, u64)> + '_ {
        Unresolved::ALL
            .into_iter()
            .map(|why| (why, self.of(why)))
            .filter(|&(_, n)| n != 0)
    }
}

/// The step a running total is logged at once it has reached it
/// ([`passed_log_mark`]): late in a run of millions (run 226) a line
/// still comes every 262,144 more, not only at the next power of two.
pub const LATE_LOG_STEP: u64 = 1 << 18;

/// Whether a running count that went from `before` to `after` reached a
/// power of two it had not, or a multiple of [`LATE_LOG_STEP`]: a log of
/// running totals printed then grows with the log of the count early on,
/// and keeps a line for the late part of the run, which the host ends
/// without dropping anything that could log a last one.
pub fn passed_log_mark(before: u64, after: u64) -> bool {
    after > before
        && (before == 0
            || after.ilog2() > before.ilog2()
            || after / LATE_LOG_STEP > before / LATE_LOG_STEP)
}

/// The run's indirect dispatches whose count read 0, by kind, as the
/// draws' totals line ends with them (docs/shader-draw-form.md §12.4 step
/// 49): `empty` is all of them, `mesh` the mesh ones among them.
pub fn indirect_empty_said(empty: u64, mesh: u64) -> String {
    format!(
        "; indirect empty: mesh {mesh}, compute {}",
        empty.saturating_sub(mesh)
    )
}

/// What one execute did with its lists' draws, clears, dispatches, barriers
/// and texture copies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Executed {
    /// Draws the host made.
    pub draws_made: u64,
    /// Made draws that waited for their pipeline's compile (§9.6).
    pub draws_waited: u64,
    /// Draws not made, by reason.
    pub draws_refused: Tally,
    /// Clears the host made.
    pub clears_made: u64,
    /// Clears not made, by reason.
    pub clears_refused: Tally,
    /// Dispatches the host made.
    pub dispatches_made: u64,
    /// Dispatches not made, by reason.
    pub dispatches_refused: Tally,
    /// Barrier records (slot 146) applied. One to undefined is, though the
    /// host is asked nothing for it.
    pub barriers_made: u64,
    /// Barrier records not applied, by reason.
    pub barriers_refused: Tally,
    /// Barrier records of [`Self::barriers_made`] applied from the states
    /// the host holds their out-of-step subresources in, not the title's
    /// before (`Hatch::BarrierFromHostState`, docs/shader-draw-form.md
    /// §12.4 step 57).
    pub barriers_from_host_state: u64,
    /// Texture copies (slots 85 and 86) the host made.
    pub copies_made: u64,
    /// Texture copies not made, by reason (`Hatch::CopySkipped`,
    /// docs/shader-draw-form.md §12.4 step 128).
    pub copies_refused: Tally,
    /// Made draws whose launch SGPRs are filled in part by assumption: the
    /// primitive mask's SGPR (`Hatch::ShaderApproximate`, §9.9 step 8).
    pub draws_approximate: u64,
    /// Made draws whose vertex entry fetches its inputs, as the host
    /// writes the fetch (`Hatch::VertexFetchAssumed`, design
    /// vertex-fetch.md F8).
    pub draws_fetch_assumed: u64,
    /// Made draws whose pixel entry interpolates, runs its pixel's whole
    /// quad or is marked for waves of 32 lanes
    /// (`Hatch::InterpolationAssumed`, docs/shader-draw-form.md §11.6,
    /// §11.7).
    pub draws_interpolation_assumed: u64,
    /// Made draws of a rectangle pipeline whose stream asks for culling
    /// the host leaves out (`Hatch::RectangleCullAssumed`,
    /// [`super::Pipeline::rectangle_cull_ignored`]).
    pub draws_rectangle_cull_assumed: u64,
    /// Made draws whose targets' earlier contents the host does not carry
    /// and the draw may not overwrite (`Hatch::PlaceholderTexture`,
    /// first-draw PR K item 5).
    pub draws_placeholder: u64,
    /// Made draws that read a texture loaded from title memory
    /// (`Hatch::TextureLoadAssumed`, docs/shader-draw-form.md §12.4 step
    /// 89).
    pub draws_loaded: u64,
    /// Made draws that read an image they were given by a sample that picks
    /// its levels (`Hatch::SampleFootprintAssumed`, docs/shader-draw-form.md
    /// §11.10).
    pub draws_footprint_assumed: u64,
    /// Made draws whose pixel entry stores to an image under a depth or
    /// stencil test that may reject its pixel
    /// (`Hatch::PixelStoreDepthAssumed`, docs/shader-draw-form.md §12.4
    /// step 124).
    pub draws_store_depth_assumed: u64,
    /// Made draws whose vertex entry was given a region of title memory to
    /// write (`Hatch::VertexStoreAssumed`, docs/shader-draw-form.md §12.4
    /// step 130).
    pub draws_vertex_store_assumed: u64,
    /// Made mesh draws, whose waves are launched by assumed launch facts
    /// (`Hatch::MeshLaunchAssumed`, docs/shader-draw-form.md §12.4 step 4).
    pub draws_mesh_launch_assumed: u64,
    /// Made indirect mesh draws, whose group counts were read from title
    /// memory in command order (`Hatch::MeshIndirectAssumed`,
    /// docs/shader-draw-form.md §12.4 step 6, compute replay plan C6).
    pub draws_mesh_indirect_assumed: u64,
    /// Made indirect dispatches, whose group counts were read from title
    /// memory in command order (`Hatch::ComputeIndirectAssumed`, compute
    /// replay plan C7).
    pub dispatches_indirect_assumed: u64,
    /// Made dispatches of a program whose entry gathers from an assumed
    /// depth pyramid (`MadeDispatch::depth_assumed`,
    /// `Hatch::DepthPyramidAssumed`, docs/shader-draw-form.md §12.4 step
    /// 24).
    pub dispatches_depth_assumed: u64,
    /// Made dispatches of a program whose entry reads 0 for a scalar
    /// dword wholly past its descriptor's bound
    /// (`MadeDispatch::past_bound_zero`,
    /// `Hatch::ScalarLoadPastBoundZero`, docs/shader-draw-form.md §12.4
    /// step 32).
    pub dispatches_past_bound_zero: u64,
    /// Made dispatches of a program that holds an instruction whose result is
    /// not established (`MadeDispatch::approximate`,
    /// `Hatch::ShaderApproximate`, docs/shader-draw-form.md §12.4 step 131).
    pub dispatches_approximate: u64,
    /// Made dispatches of a program whose entry runs LDS instructions on
    /// an LDS of the assumed size (`MadeDispatch::lds_assumed`,
    /// `Hatch::LdsSizeAssumed`, docs/shader-draw-form.md §12.4 step 35).
    pub dispatches_lds_assumed: u64,
    /// Made dispatches that read an image nothing on the host had written, or
    /// one that may lack texels (`MadeDispatch::placeholder`,
    /// `Hatch::PlaceholderTexture`, docs/shader-draw-form.md §12.4 steps 87
    /// and 139).
    pub dispatches_placeholder: u64,
    /// Made dispatches that read a texture loaded from title memory
    /// (`MadeDispatch::loaded`, `Hatch::TextureLoadAssumed`,
    /// docs/shader-draw-form.md §12.4 step 89).
    pub dispatches_loaded: u64,
    /// Made dispatches that read an image by a sample that picks its levels
    /// (`MadeDispatch::footprint_assumed`, `Hatch::SampleFootprintAssumed`,
    /// docs/shader-draw-form.md §12.4 step 98).
    pub dispatches_footprint_assumed: u64,
    /// Indirect draws and dispatches whose count read 0 in x, y or z, from
    /// a buffer the CPU writes or one read fresh: D3D12 runs nothing for
    /// them, so they are neither made nor refused.
    pub indirect_empty: u64,
    /// The indirect mesh dispatches of [`Self::indirect_empty`] whose count
    /// lies in a buffer nothing marked GPU-written: that it is the CPU's
    /// 0 is assumed (`Hatch::MeshIndirectAssumed`). Kept after a host
    /// failure: the host made nothing for them.
    pub mesh_indirect_empty_assumed: u64,
    /// The indirect compute dispatches of [`Self::indirect_empty`] whose
    /// count lies in a buffer nothing marked GPU-written
    /// (`Hatch::ComputeIndirectAssumed`), as
    /// [`Self::mesh_indirect_empty_assumed`].
    pub dispatches_indirect_empty_assumed: u64,
    /// Indirect arguments read from a buffer a refused dispatch of a
    /// group-shared program named while it was open
    /// (`Hatch::ComputePartialWriter`, docs/shader-draw-form.md §12.4 step
    /// 18). Kept after a host failure: the read happened.
    pub partial_writer_reads: u64,
    /// Indirect arguments read as the CPU's because no writable view read
    /// so far reaches them, from a buffer that work whose writes are not
    /// known left stale since it was last opened
    /// (`Hatch::IndirectUnseenPastUnknown`, docs/shader-draw-form.md §12.4
    /// step 19). Kept after a host failure: the read happened.
    pub unseen_past_unknown_reads: u64,
    /// Indirect arguments a writable view reaches, none of whose bytes is
    /// stale, read from a buffer that work whose writes are not known
    /// marked since it was last opened: that work is taken to write only
    /// through the views its tables showed (`Hatch::IndirectSeenPastUnknown`,
    /// docs/shader-draw-form.md §12.4 step 47). Kept after a host failure:
    /// the read happened.
    pub seen_past_unknown_reads: u64,
    /// Dispatches refused only for their group-shared form, of a program
    /// the owner named a partial writer, whose writes are not known: taken
    /// to have written nothing ([`Writes::Skipped`],
    /// `Hatch::GroupSharedPassSkipped`, docs/shader-draw-form.md §12.4 step
    /// 28). Kept after a host failure: the skip happened.
    pub group_shared_skipped: u64,
    /// Times the host submitted its work so far and waited for it to run,
    /// so an indirect argument that work may have written could be read on
    /// the CPU
    /// (`Hatch::IndirectFlush`, compute replay plan C6). Counted after a
    /// host failure too: the wait happened.
    pub indirect_flushes: u64,
    /// Stop reasons the made draws reached, one for each reason of each
    /// draw (`Hatch::ShaderStopped`).
    pub stops_reached: u64,
    /// Stages of made draws and dispatches that stopped lanes at the GPU
    /// step limit (`Hatch::GpuStepLimitHit`, docs/shader-draw-form.md §12.4
    /// step 61), reported with the next execute as `stops_reached` is.
    pub step_limits_hit: u64,
    /// Named table slots the made dispatches passed over with no region,
    /// their buffer in no held commit, and those of the made draws given a
    /// list of regions whose buffer it does not hold to its end
    /// (`Hatch::SlotInNoCommitPassedOver`, docs/shader-draw-form.md §12.4
    /// steps 48, 86 and 93).
    pub slots_in_no_commit: u64,
    /// View heap records of made dispatches, over held memory, whose
    /// buffer was given regions for part of its span or none of it
    /// (`Hatch::HeapRecordPartlyGiven`, docs/shader-draw-form.md §12.4
    /// step 52).
    pub heap_records_partly: u64,
    /// Regions made dispatches were given for the buffers their heap
    /// records name (§12.4 step 52).
    pub heap_record_regions: u64,
    /// Heap records at a made dispatch's root constants not taken as a
    /// buffer: no host record there, not read, past the records read, or
    /// a base in no held commit (§12.4 step 52).
    pub heap_records_not_given: u64,
    /// Made dispatches on a wide compute entry, and stages of made draws,
    /// whose stop reported an address whose held commit was learned for
    /// their program or for every draw (`Hatch::RegionLearnedFromStop`,
    /// docs/shader-draw-form.md §12.4 steps 56 and 134), reported with the
    /// next execute as `stops_reached` is.
    pub regions_learned_from_stop: u64,
    /// Title regions that draws, or dispatches' tables of learned commits,
    /// read, kept in system RAM since the last execute, with
    /// `ANACONDA_VRAM_TWINS` on, for the card's budget or a refused buffer
    /// (`Hatch::TwinSpilled`, docs/shader-draw-form.md §12.4 step 67.5).
    /// Kept after a host failure: decided at a use, not by the work.
    pub twins_spilled: u64,
    /// As [`Self::twins_spilled`], for regions the OS does not
    /// write-watch (`Hatch::TwinNotWatched`).
    pub twins_not_watched: u64,
    /// As [`Self::twins_spilled`], for regions a dispatch was given or a
    /// value write named (`Hatch::TwinGpuWritten`).
    pub twins_gpu_written: u64,
    /// As [`Self::twins_spilled`], for twins whose copy-in failed
    /// (`Hatch::TwinCopyFailed`).
    pub twins_copy_failed: u64,
    /// As [`Self::twins_spilled`], for twins and regions left in RAM once
    /// more file reads were in flight than the host tracks
    /// (`Hatch::TwinUnseenReads`, step 67.5b).
    pub twins_unseen_reads: u64,
    /// The times the ended file reads' spans outgrew their list since the
    /// last execute, so every twin was copied whole once
    /// (`Hatch::TwinReadsCollapsed`, step 67.5b).
    pub twins_reads_collapsed: u64,
    /// The returned file reads whose `OVERLAPPED` could not be read since
    /// the last execute, taken as ended
    /// (`Hatch::TwinOverlappedUnreadable`, step 67.5b).
    pub twins_overlapped_unreadable: u64,
    /// Pool chunks kept in system RAM since the last execute, by
    /// [`crate::pool::PoolKept::ALL`], with `ANACONDA_POOL_VRAM` on
    /// (docs/shader-draw-form.md §12.4 step 67.11).
    pub pool_kept: [u64; crate::pool::PoolKept::ALL.len()],
    /// The pool's trims refused since the last execute, by chunk and
    /// sample (`Hatch::PoolTrimRefused`), and whether trimming stopped
    /// for locked pages (`Hatch::PoolTrimUnlocked`, step 67.12).
    pub pool_trim_refused: u64,
    pub pool_trim_unlocked: u64,
    /// The indirect mesh dispatches refused for their count (in
    /// [`Self::draws_refused`] as `MeshIndirect*`), by the pipeline reason
    /// that would refuse them next ([`mesh_pipeline`]): a second view of
    /// dispatches already counted once, not more refusals. One under a
    /// described mesh pipeline adds nothing, also when the host would
    /// refuse that as [`Unresolved::PipelineNotMade`] (its entries are
    /// lowered at its first draw, §12.4 step 75). It says whether a count
    /// that reads would draw (docs/shader-draw-form.md §12.4 step 25). Kept
    /// after a host failure: it describes the recorded state.
    pub mesh_indirect_pipelines: Tally,
    /// The indirect mesh dispatches of [`Self::indirect_empty`], assumed
    /// or not: the rest are compute ones (docs/shader-draw-form.md §12.4
    /// step 49). Kept after a host failure: the host made nothing for them.
    pub mesh_indirect_empty: u64,
    /// Direct mesh dispatches not made, by reason: the ones
    /// [`Self::draws_refused`] counts among every kind of draw
    /// (docs/shader-draw-form.md §12.4 step 49).
    pub mesh_direct_refused: Tally,
    /// Indirect mesh dispatches not made, by reason, as
    /// [`Self::mesh_direct_refused`].
    pub mesh_indirect_refused: Tally,
    /// The results of the queries the title resolved (slot 30).
    pub query_results: u64,
    /// The query results the host does not know and writes as
    /// [`super::query::UNKNOWN_SAMPLES`] (`Hatch::QueryResultUnknown`,
    /// docs/shader-draw-form.md §12.4 step 126): those of
    /// [`Self::query_results`] not known before the GPU runs, and those a
    /// draw's stop leaves not known (step 136), reported with the next
    /// execute as `stops_reached` is.
    pub query_results_unknown: u64,
}

impl Executed {
    /// The line said of a wait of `waited` for the GPU to run this
    /// execute's host list ([`crate::SLOW_GPU_WAIT`] or more): what the
    /// list held ([`Self::held_line`]), with the textures `probes` copied
    /// for probing and the times it was `splits` (docs/shader-draw-form.md
    /// §12.4).
    pub fn slow_wait_line(
        &self,
        waited: std::time::Duration,
        probes: usize,
        splits: u64,
    ) -> String {
        format!(
            "a GPU wait of {} ms: its execute {}",
            waited.as_millis(),
            self.held_line(probes, splits)
        )
    }

    /// What this execute's host list held, with the textures `probes`
    /// copied for probing and the times it was `splits`: said of a slow
    /// wait for it, and of a list the device was lost on
    /// (docs/shader-draw-form.md §12.4 step 61).
    pub fn held_line(&self, probes: usize, splits: u64) -> String {
        format!(
            "made {} draws, {} dispatches and {} mesh draws, probed {probes} textures and split \
             its list {splits} times",
            self.draws_made, self.dispatches_made, self.draws_mesh_launch_assumed,
        )
    }

    /// Counts one draw call under `pipeline` the host `made`, or why not.
    fn count_call(&mut self, pipeline: Option<super::Pipeline>, made: Result<Made, Unresolved>) {
        let assumed = made.is_ok() && pipeline.is_some_and(|p| p.rectangle_cull_ignored);
        self.draws_rectangle_cull_assumed += u64::from(assumed);
        self.count_draw(made);
    }

    /// Counts one draw the host `made`, or why not.
    fn count_draw(&mut self, made: Result<Made, Unresolved>) {
        match made {
            Ok(made) => {
                self.draws_made += 1;
                self.draws_waited += u64::from(made.waited);
                self.draws_approximate += u64::from(made.approximate);
                self.draws_fetch_assumed += u64::from(made.fetch_assumed);
                self.draws_interpolation_assumed += u64::from(made.interpolation_assumed);
                self.draws_placeholder += u64::from(made.placeholder);
                self.draws_loaded += u64::from(made.loaded);
                self.draws_footprint_assumed += u64::from(made.footprint_assumed);
                self.draws_store_depth_assumed += u64::from(made.store_depth_assumed);
                self.draws_vertex_store_assumed += u64::from(made.vertex_store_assumed);
                self.draws_mesh_launch_assumed += u64::from(made.mesh_launch_assumed);
                self.draws_mesh_indirect_assumed += u64::from(made.mesh_indirect_assumed);
            }
            Err(why) => self.draws_refused.add(why),
        }
    }

    /// Counts one mesh dispatch, `indirect` or not, the host `made`, or
    /// why not: with the draws, and its refusal with its own kind's.
    fn count_mesh(&mut self, indirect: bool, made: Result<Made, Unresolved>) {
        if let Err(why) = made {
            self.mesh_refused(indirect).add(why);
        }
        self.count_draw(made);
    }

    /// The refusals of mesh dispatches, `indirect` or direct.
    fn mesh_refused(&mut self, indirect: bool) -> &mut Tally {
        if indirect {
            &mut self.mesh_indirect_refused
        } else {
            &mut self.mesh_direct_refused
        }
    }

    /// Draws so far that may leave out some of the title's: each refused,
    /// each indirect count of 0 assumed to be the CPU's, which draws
    /// nothing and is not refused, and each indirect argument read past
    /// work that may have written it. Compute's reads are in it too: they
    /// only leave more query results not known (docs/shader-draw-form.md
    /// §12.4 step 126).
    fn draws_in_doubt(&self) -> u64 {
        self.draws_refused.total()
            + self.mesh_indirect_empty_assumed
            + self.partial_writer_reads
            + self.unseen_past_unknown_reads
            + self.seen_past_unknown_reads
    }

    /// These counts after the host failed to submit its work or to see it
    /// finish: what it recorded is not shown to have been made (the GPU
    /// may have run some of it), so every made draw, clear, dispatch, barrier
    /// and texture copy is counted refused for [`Unresolved::Host`], and none
    /// waited, approximated,
    /// drew a placeholder or a loaded texture, sampled by an assumed
    /// footprint, launched a mesh wave, read an indirect count, assumed a
    /// depth pyramid or reached a stop. No query result of it is known.
    pub fn host_failed(mut self) -> Executed {
        self.query_results_unknown = self.query_results;
        self.draws_refused
            .add_count(Unresolved::Host, self.draws_made);
        self.clears_refused
            .add_count(Unresolved::Host, self.clears_made);
        self.barriers_refused
            .add_count(Unresolved::Host, self.barriers_made);
        self.copies_refused
            .add_count(Unresolved::Host, self.copies_made);
        self.dispatches_refused
            .add_count(Unresolved::Host, self.dispatches_made);
        // Every made mesh draw launched assumed waves; the indirect ones
        // read their counts too. Saturating, as a host need not set both.
        self.mesh_indirect_refused
            .add_count(Unresolved::Host, self.draws_mesh_indirect_assumed);
        self.mesh_direct_refused.add_count(
            Unresolved::Host,
            self.draws_mesh_launch_assumed
                .saturating_sub(self.draws_mesh_indirect_assumed),
        );
        self.draws_made = 0;
        self.dispatches_made = 0;
        self.draws_waited = 0;
        self.clears_made = 0;
        self.barriers_made = 0;
        self.copies_made = 0;
        self.barriers_from_host_state = 0;
        self.draws_approximate = 0;
        self.draws_fetch_assumed = 0;
        self.draws_interpolation_assumed = 0;
        self.draws_rectangle_cull_assumed = 0;
        self.draws_placeholder = 0;
        self.draws_loaded = 0;
        self.draws_footprint_assumed = 0;
        self.draws_store_depth_assumed = 0;
        self.draws_vertex_store_assumed = 0;
        self.draws_mesh_launch_assumed = 0;
        self.draws_mesh_indirect_assumed = 0;
        self.dispatches_indirect_assumed = 0;
        self.dispatches_depth_assumed = 0;
        self.dispatches_past_bound_zero = 0;
        self.dispatches_approximate = 0;
        self.dispatches_lds_assumed = 0;
        self.dispatches_placeholder = 0;
        self.dispatches_loaded = 0;
        self.dispatches_footprint_assumed = 0;
        self.stops_reached = 0;
        self.step_limits_hit = 0;
        self.slots_in_no_commit = 0;
        self.heap_records_partly = 0;
        self.heap_record_regions = 0;
        self.heap_records_not_given = 0;
        self.regions_learned_from_stop = 0;
        self
    }
}

/// What a recorded draw or mesh draw binds, decoded: its pipeline, root
/// arguments, viewports, blend and stencil state and targets. A
/// [`Draw`] and a [`MeshDraw`] each hold one, and deref to it, so the
/// resolver's checks of what both bind are shared.
#[derive(Clone, Debug, PartialEq)]
pub struct Bindings {
    /// The bound pipeline's description number.
    pub description: usize,
    /// The bound graphics root signature's id.
    pub root_signature: u64,
    /// The graphics root views bound, by root parameter index, each a CBV
    /// or SRV ([`RootView::readable`]).
    pub views: BTreeMap<u32, RootView>,
    /// The graphics root constants bound, by root parameter index: the
    /// last slot 40 call's values at each.
    pub constants: BTreeMap<u32, Vec<u32>>,
    /// The graphics root descriptor tables bound, by root parameter index:
    /// each GPU descriptor handle as the title passed it (slot 36).
    pub tables: BTreeMap<u32, u64>,
    /// Each viewport: left, top, width, height, least and most depth.
    pub viewports: Vec<[f32; 6]>,
    /// Each scissor rectangle: left, top, right, bottom.
    pub scissors: Vec<[i32; 4]>,
    /// The blend factor.
    pub blend_factor: [f32; 4],
    /// The stencil reference.
    pub stencil_ref: u32,
    /// The depth bounds, least first: `None` for a new list's 0 to 1.
    pub depth_bounds: Option<[f32; 2]>,
    /// Each render target: its handle, as the title gave it, its view and
    /// its resource's description, as they were when the list was
    /// recorded.
    pub targets: Vec<Target>,
    /// The depth target, `None` for none.
    pub depth: Option<Target>,
    /// The CBV/SRV/UAV heap the list bound (slot 32), as
    /// [`ComputeDispatch::view_heap`] (docs/shader-draw-form.md §12.4 step
    /// 104).
    pub view_heap: Option<super::ViewHeap>,
}

impl Bindings {
    /// The subresources of the render and depth targets.
    fn target_parts(&self) -> Vec<TargetParts> {
        let targets = self.targets.iter().chain(&self.depth);
        targets.map(|t| target_parts(t, None)).collect()
    }
}

/// A recorded draw with all its state decoded, for a [`Host`] to make.
#[derive(Clone, Debug, PartialEq)]
pub struct Draw {
    /// What it binds.
    pub bindings: Bindings,
    /// Set when the bound pipeline's fetch plan is not its description's
    /// entries' ([`super::Pipeline::plan_changed`]).
    pub plan_changed: Option<PlanChanged>,
    /// The vertex buffer views bound, by input slot, as the title gave
    /// them (slot 48).
    pub vertex_buffers: BTreeMap<u32, VertexBuffer>,
    /// The vertices to draw, from vertex 0, or for an indexed draw the
    /// indices, from its start index.
    pub vertices: u32,
    /// The instances.
    pub instances: u32,
    /// The vertex the fetch's vertex 0 is: the start vertex, or an indexed
    /// draw's base vertex. The host draws from 0, so v0 and `SV_VertexID`
    /// leave it out, as the console's do (§4).
    pub first_vertex: u32,
    /// The primitive topology the host draws with. The decode hands a draw
    /// under the console's rectangle list on as a
    /// [`Topology::TriangleList`] under a rectangle pipeline, so a host is
    /// never handed a [`Topology::RectangleList`].
    pub topology: Topology,
    /// For an indexed draw, its index buffer and start index; `None` for a
    /// draw of vertices. The decode checked that the buffer holds the
    /// indices.
    pub indexed: Option<Indexed>,
}

impl std::ops::Deref for Draw {
    type Target = Bindings;

    fn deref(&self) -> &Bindings {
        &self.bindings
    }
}

/// A recorded mesh dispatch (slot 129) with all its state decoded, for a
/// [`Host`] to make (docs/shader-draw-form.md §12.4 step 4): what it binds
/// under a mesh pipeline of the triangle topology type, and how many
/// groups it runs. It has no vertices, indices or topology of its own:
/// each group's waves give its triangles.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshDraw {
    /// What it binds.
    pub bindings: Bindings,
    /// The thread groups, 1 to [`super::DISPATCH_GROUPS_MAX`]: the
    /// dispatch's x, its y and z being 1.
    pub groups: u32,
}

impl std::ops::Deref for MeshDraw {
    type Target = Bindings;

    fn deref(&self) -> &Bindings {
        &self.bindings
    }
}

/// A recorded direct dispatch (slot 14) with all its state decoded, for a
/// [`Host`] to make (compute replay plan C3): the compute program bound,
/// the compute root arguments bound for it and its groups. The host fills
/// the program's launch SGPRs from the arguments
/// ([`super::resolve::dispatch_sgprs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeDispatch<'a> {
    /// The compute program's number; it has an entry
    /// ([`super::ComputeForm::Waves`]).
    pub program: usize,
    /// The bound compute root signature's id, `None` when none is bound in
    /// the list.
    pub root_signature: Option<u64>,
    /// The compute root descriptor tables bound, by root parameter index:
    /// each GPU descriptor handle as the title passed it (slot 35).
    pub tables: BTreeMap<u32, u64>,
    /// The compute root constants bound, by root parameter index: the last
    /// slot 39 call's values at each.
    pub constants: BTreeMap<u32, Vec<u32>>,
    /// Slot 14's x, y and z, as the title gave them.
    pub groups: [u32; 3],
    /// What the queue read of the bound tables at the execute
    /// (`Recording::dispatch_tables`), empty when it read none: where the
    /// host finds the buffers the program's table slots name
    /// ([`super::resolve::dispatch_buffers`]). Borrowed from the
    /// recording: most dispatches handed over are refused.
    pub tables_read: &'a [TableRead],
    /// The CBV/SRV/UAV heap the list bound (slot 32), `None` when it bound
    /// none: its start's low half is what a kind 5 launch row takes
    /// (docs/shader-draw-form.md §12.4 step 21), its span the region a
    /// dispatch is given for it (step 43).
    pub view_heap: Option<super::ViewHeap>,
}

/// The index buffer of an indexed [`Draw`] and where its indices start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexed {
    /// The index buffer bound before the draw.
    pub buffer: IndexBuffer,
    /// The first index read, in indices.
    pub start_index: u32,
}

/// A recorded clear of a whole render target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clear {
    /// The target: its handle, as the title gave it, its view and its
    /// resource's description, as they were when the clear was recorded.
    pub target: Target,
    /// The colour: red, green, blue, alpha.
    pub color: [f32; 4],
}

/// A recorded clear of a whole depth target's depth, stencil or both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilClear {
    /// The target, as for [`Clear::target`].
    pub target: Target,
    /// The D3D12 clear flags: 1 depth, 2 stencil.
    pub flags: u8,
    /// The depth value, for a clear of the depth.
    pub depth: f32,
    /// The stencil value, for a clear of the stencil.
    pub stencil: u8,
}

/// Which host subresources replay no longer knows to be in the state the
/// title's barriers assume, because a barrier on them was not applied.
/// One is kept per replayer, across its executes: a resource's state
/// outlasts the list that set it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stale {
    /// Each out-of-step subresource, with the layout it was left in and why.
    left: BTreeMap<Part, Left>,
    /// Each subresource the title took to undefined and not back, with the
    /// layout it had before, which `left` holds once the next record is
    /// refused.
    undefined: BTreeMap<Part, u32>,
    /// A barrier on resources replay cannot name was not applied, so no
    /// resource is known to be in step for the rest of the run.
    lost: bool,
    /// Which buffers the title's GPU has open for unordered access, and
    /// which a refused dispatch left stale: whether an indirect argument's
    /// bytes may be read (compute replay plan §3.3).
    buffers: Written,
}

/// A subresource: the title's resource object, then its number
/// ([`PartCounts::number`]).
type Part = (u64, u32);

/// Drops what `kept` holds of every subresource of `resource`.
fn forget<T>(kept: &mut BTreeMap<Part, T>, resource: u64) {
    let of_it = kept.range((resource, 0)..=(resource, u32::MAX));
    let parts: Vec<Part> = of_it.map(|(&part, _)| part).collect();
    parts.iter().for_each(|part| {
        kept.remove(part);
    });
}

/// Where a refused barrier record left an out-of-step subresource, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Left {
    /// The layout the title had it in before its first refused record, or
    /// before the one to undefined ahead of that. Only the log tells it: the
    /// host's is there too where a record moved it there, and may be
    /// elsewhere where none did. After a record whose range says nothing it
    /// is not known, which [`LAYOUT_UNDEFINED`] stands for.
    layout: u32,
    /// Why that record was refused.
    why: Unresolved,
    /// That record's after-layout.
    after: u32,
    /// Its range, as the title wrote it, and its texture's counts.
    range: [u32; 6],
    counts: PartCounts,
}

impl Stale {
    /// Every resource in step, no buffer followed yet, and work whose
    /// writes are not known taken under the old rule when `unknown_stales`
    /// (`ANACONDA_UNKNOWN_STALES_ARGUMENTS`, [`Written::with_unknown_stales`]).
    pub fn with_unknown_stales(unknown_stales: bool) -> Stale {
        Stale {
            buffers: Written::with_unknown_stales(unknown_stales),
            ..Stale::default()
        }
    }

    /// Whether every host resource is in the state the title's barriers
    /// assume.
    pub fn in_step(&self) -> bool {
        !self.lost && self.left.is_empty()
    }

    /// Forgets the title's `resource`, a buffer or texture at `address`
    /// it released for good (docs/shader-draw-form.md §12.4 step 66): a
    /// resource made later with the same object or address starts in step
    /// and never named.
    pub fn released(&mut self, resource: u64, address: u64) {
        forget(&mut self.left, resource);
        forget(&mut self.undefined, resource);
        self.buffers.released(address);
    }

    /// The host's `parts` of `resource` are where the title's are.
    fn back_in_step(&mut self, resource: u64, parts: Parts) {
        for number in parts.numbers() {
            self.left.remove(&(resource, number));
            self.undefined.remove(&(resource, number));
        }
    }

    /// Notes that those of `parts` of `resource` that were in step were left
    /// as `left` says, or in the layout held before undefined. One out of
    /// step already is still where it was first left.
    fn leave(&mut self, resource: u64, parts: Parts, left: Left) {
        for number in parts.numbers() {
            let part = (resource, number);
            self.left.entry(part).or_insert_with(|| Left {
                layout: self.undefined.remove(&part).unwrap_or(left.layout),
                ..left
            });
        }
    }

    /// Whether a barrier call that was not recorded put every resource out
    /// of step for the rest of the run.
    pub fn lost(&self) -> bool {
        self.lost
    }

    /// Whether one of these subresources of a target is out of step, or not
    /// known.
    fn holds(&self, (resource, parts): TargetParts) -> bool {
        let mut numbers = parts.into_iter().flat_map(Parts::numbers);
        self.lost || parts.is_none() || numbers.any(|n| self.left.contains_key(&(resource, n)))
    }

    /// Each out-of-step subresource, by the title's resource object, with
    /// the layout it was left in.
    pub fn left(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.left.iter().map(|(part, left)| (part.0, left.layout))
    }

    /// A line for each run of subresources left alike: their layout, why and
    /// to which layout the record that left the first was refused, and its
    /// range (docs/shader-draw-form.md §12.4 steps 58 and 125).
    pub fn left_lines(&self) -> impl Iterator<Item = String> + '_ {
        let mut last = None;
        // Asked at each execute, and a texture may have hundreds alike, each
        // left by a record of its own.
        let differ = self.left.iter().filter(move |((resource, _), left)| {
            let this = Some((*resource, left.layout, left.why, left.after));
            std::mem::replace(&mut last, this) != this
        });
        differ.map(|((resource, _), left)| {
            format!(
                "resource {resource:#x} out of step, its host texture left in layout {:#x}: a record to layout {:#x} refused {:?}, range {:x?} of {}",
                left.layout, left.after, left.why, left.range, left.counts
            )
        })
    }

    /// The host has read the stops of the dispatches it made since it last
    /// read them, at an execute's end: `stopped` says, in order, whether a
    /// wave of each stopped ([`Written::stops_read`]). Returns each buffer
    /// a stopped one left stale, with its program and how it stopped.
    pub fn stops_read(&mut self, stopped: &[bool]) -> Vec<(u64, Staler)> {
        self.buffers.stops_read(stopped)
    }

    /// What its buffers' freshness follows so far, for the run's measure
    /// line ([`Written::counts`]).
    pub fn written_counts(&self) -> WrittenCounts {
        self.buffers.counts()
    }
}

/// A recorded barrier record, decoded for a [`Host`] to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// The title's resource object, as the record names it.
    pub resource: u64,
    /// The subresources of it the record names.
    pub parts: Parts,
    /// What the host makes of it.
    pub kind: HostBarrier,
}

/// A draw the host made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    /// Whether it waited for its pipeline's compile.
    pub waited: bool,
    /// Whether its launch SGPRs come from an assumed map.
    pub approximate: bool,
    /// Whether its vertex entry fetches its inputs.
    pub fetch_assumed: bool,
    /// Whether its pixel entry interpolates, runs its pixel's whole quad or
    /// is marked for waves of 32 lanes.
    pub interpolation_assumed: bool,
    /// Whether its targets' earlier contents count and the host does not
    /// carry them.
    pub placeholder: bool,
    /// Whether it read a texture loaded from title memory
    /// (`Hatch::TextureLoadAssumed`).
    pub loaded: bool,
    /// Whether it reads an image it was given by a sample that picks its
    /// levels (`Hatch::SampleFootprintAssumed`).
    pub footprint_assumed: bool,
    /// Whether its pixel entry stores to an image under a depth or stencil
    /// test that may reject its pixel (`Hatch::PixelStoreDepthAssumed`).
    pub store_depth_assumed: bool,
    /// Whether its vertex entry was given a region of title memory to write
    /// (`Hatch::VertexStoreAssumed`).
    pub vertex_store_assumed: bool,
    /// Whether it is a mesh draw, whose waves are launched by assumed
    /// launch facts (`Hatch::MeshLaunchAssumed`).
    pub mesh_launch_assumed: bool,
    /// Whether it is an indirect mesh draw, whose group counts were read
    /// from title memory at the execute (`Hatch::MeshIndirectAssumed`).
    pub mesh_indirect_assumed: bool,
}

/// A dispatch the host made, by what its program's entry assumes and what
/// it was given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MadeDispatch {
    /// Whether the entry gathers from an assumed image, the depth pyramid
    /// (`Hatch::DepthPyramidAssumed`, docs/shader-draw-form.md §12.4 step
    /// 24).
    pub depth_assumed: bool,
    /// Whether it loads scalars through a descriptor, reading 0 for a
    /// dword wholly past the bound (`Hatch::ScalarLoadPastBoundZero`, step
    /// 32).
    pub past_bound_zero: bool,
    /// Whether it holds an instruction whose result is not established
    /// (`Hatch::ShaderApproximate`, step 131).
    pub approximate: bool,
    /// Whether it runs LDS instructions on an LDS of the assumed size
    /// (`Hatch::LdsSizeAssumed`, step 35).
    pub lds_assumed: bool,
    /// Whether it read an image nothing on the host had written, or one that
    /// may lack texels (`Hatch::PlaceholderTexture`, steps 87 and 139).
    pub placeholder: bool,
    /// Whether it read a texture loaded from title memory
    /// (`Hatch::TextureLoadAssumed`, step 89).
    pub loaded: bool,
    /// Whether a sample that picks its levels reads an image it was given
    /// (`Hatch::SampleFootprintAssumed`, step 98).
    pub footprint_assumed: bool,
}

/// Where a dispatch's group counts come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Groups {
    /// Slot 14's x, y and z.
    Direct([u32; 3]),
    /// Slot 61's: at `offset` in the `arguments` buffer resource, which
    /// the title's GPU may write before the list runs.
    Indirect { arguments: u64, offset: u64 },
}

/// A compute dispatch replay or the host refused, with the
/// state its list bound for it: evidence of the title's compute work for a
/// [`Host`] to log (docs/shader-draw-form.md §12.4 step 7). Nothing in it
/// is checked; it borrows the fold, so a host that logs nothing pays
/// nothing.
#[derive(Clone, Copy, Debug)]
pub struct Dispatch<'a> {
    /// Its group counts.
    pub groups: Groups,
    /// What its list bound before it: the compute program, root signature,
    /// tables and constants.
    pub bound: &'a Bound,
    /// Why it was refused: [`Unresolved::Marked`] after an unserved call in
    /// its list, a reason the decode gives, or the host's.
    pub why: Unresolved,
    recording: &'a Recording,
    /// Its command index in the recording.
    index: usize,
}

impl Dispatch<'_> {
    /// The bound compute program's number, `None` when the last slot 25
    /// call bound no compute pipeline with one.
    pub fn program(&self) -> Option<usize> {
        self.bound.compute_program()
    }

    /// The compute root constants bound, by root parameter index: the last
    /// slot 39 call's dwords at each, `None` for a span the recording does
    /// not hold.
    pub fn constants(&self) -> impl Iterator<Item = (u32, Option<Vec<u32>>)> + '_ {
        constants_of(self.recording, &self.bound.compute_constants)
    }
}

/// The root `constants` bound, by root parameter index: each span's dwords
/// in `recording`, `None` for a span it does not hold.
fn constants_of<'a>(
    recording: &'a Recording,
    constants: &'a BTreeMap<u32, Span>,
) -> impl Iterator<Item = (u32, Option<Vec<u32>>)> + 'a {
    constants.iter().map(|(&index, &span)| {
        let bytes = recording.bytes(span);
        let dwords = bytes.map(|b| b.chunks_exact(WORD_BYTES).map(|w| u32_at(w, 0)).collect());
        (index, dwords)
    })
}

/// Root constants as logged: `{index: [dwords], ...}`.
fn constants_said(constants: impl Iterator<Item = (u32, Option<Vec<u32>>)>) -> String {
    let said: Vec<_> = constants
        .map(|(i, dwords)| match dwords {
            Some(dwords) => {
                let dwords: Vec<_> = dwords.iter().map(|d| format!("{d:#x}")).collect();
                format!("{i}: [{}]", dwords.join(", "))
            }
            None => format!("{i}: unread"),
        })
        .collect();
    format!("{{{}}}", said.join(", "))
}

/// Root tables as logged: `{index: handle, ...}`.
fn tables_said(tables: &BTreeMap<u32, u64>) -> String {
    let said: Vec<_> = tables.iter().map(|(i, h)| format!("{i}: {h:#x}")).collect();
    format!("{{{}}}", said.join(", "))
}

/// What the queue read of the tables of the command at `index`, as logged
/// after a dispatch's or mesh dispatch's line, or nothing.
fn tables_read_said(recording: &Recording, index: usize) -> String {
    recording
        .dispatch_tables(index)
        .map_or(String::new(), |reads| super::table::tables_said(reads, &[]))
}

/// `value` as hex, or `none`.
fn hex_or_none(value: Option<impl fmt::LowerHex>) -> String {
    value.map_or("none".to_string(), |v| format!("{v:#x}"))
}

impl fmt::Display for Dispatch<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let program = self.program().map_or("none".to_string(), |p| p.to_string());
        let signature = hex_or_none(self.bound.compute_root_signature);
        write!(f, "program {program}, root signature {signature}, ")?;
        match self.groups {
            Groups::Direct(groups) => write!(f, "groups {groups:?}")?,
            Groups::Indirect { arguments, offset } => {
                write!(f, "indirect from {arguments:#x} at {offset:#x}")?
            }
        }
        write!(
            f,
            ", tables {}, constants {}{}",
            tables_said(&self.bound.compute_tables),
            constants_said(self.constants()),
            tables_read_said(self.recording, self.index)
        )?;
        let store = (self.why == Unresolved::ComputeStoreReadOnly)
            .then(|| read_only_store((self.recording, self.index), self.bound));
        match store.flatten() {
            Some((VIEW_HEAP_INDEX, slot)) => {
                write!(f, ", a store through the view heap's read-only slot {slot}")
            }
            Some((table, slot)) => {
                write!(
                    f,
                    ", a store through root table {table}'s read-only slot {slot}"
                )
            }
            None => Ok(()),
        }
    }
}

/// Dispatches logged of each compute program, and of none bound, for each
/// reason: enough to see a pass's group counts and root arguments change
/// between frames.
pub const DISPATCHES_LOGGED_EACH: u32 = 8;

/// How many dispatches of each compute program were logged: by a host for
/// each reason they were refused for, as a program that waits for its
/// pipeline is often refused for another reason after it
/// (docs/shader-draw-form.md §12.4 step 129), and by the queue, before any
/// is refused, for none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstDispatches(BTreeMap<(Option<usize>, Option<Unresolved>), u32>);

impl FirstDispatches {
    /// None logged yet.
    pub const fn new() -> FirstDispatches {
        FirstDispatches(BTreeMap::new())
    }

    /// Whether `dispatch` is one of its program's first refused for its
    /// reason; counted when it is.
    pub fn take(&mut self, dispatch: &Dispatch) -> bool {
        self.take_of(dispatch.program(), Some(dispatch.why))
    }

    /// Whether a dispatch of `program`, not yet refused or made, is one of
    /// its first; counted when it is.
    pub fn take_program(&mut self, program: Option<usize>) -> bool {
        self.take_of(program, None)
    }

    fn take_of(&mut self, program: Option<usize>, why: Option<Unresolved>) -> bool {
        let logged = self.0.entry((program, why)).or_default();
        let first = *logged < DISPATCHES_LOGGED_EACH;
        *logged += u32::from(first);
        first
    }
}

/// A draw or mesh dispatch refused before the host was asked: after a mark,
/// for its count, or by its decode (docs/shader-draw-form.md §12.4 step
/// 129). It is for a [`Host`] to log, and borrows the fold as [`Dispatch`]
/// does.
#[derive(Clone, Copy, Debug)]
pub struct DrawRefused<'a> {
    /// What its list bound before it.
    pub bound: &'a Bound,
    /// Why it was refused.
    pub why: Unresolved,
    recording: &'a Recording,
    /// Its command index in the recording.
    index: usize,
}

impl DrawRefused<'_> {
    /// The description of the graphics or mesh pipeline bound, `None` when
    /// none with one is.
    fn description(&self) -> Option<usize> {
        self.bound.pipeline.map(|p| p.description)
    }

    /// The render targets bound, then the depth target when one is, each
    /// `None` when it has no view.
    fn targets(&self) -> (Vec<Option<Target>>, Option<Option<Target>>) {
        let bound = &self.bound.render_targets;
        let render = render_targets(self.recording, bound).unwrap_or_default();
        (
            render.into_iter().map(|(_, target)| target).collect(),
            bound.depth.map(|_| depth_target(self.recording, bound)),
        )
    }

    /// Which gap of the bound state `draw` was refused for, as its decode
    /// found it, when it was refused for its state.
    fn gap(&self, draw: Command) -> Option<Refusal> {
        if self.why != Unresolved::State {
            return None;
        }
        match draw {
            Command::DrawIndexed {
                base_vertex,
                start_instance,
                ..
            } => indexed_draw_refusal(self.bound, base_vertex, start_instance),
            Command::Draw { start_instance, .. } => draw_refusal(self.bound, start_instance),
            _ => draw_refusal(self.bound, 0),
        }
    }
}

impl fmt::Display for DrawRefused<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.description() {
            Some(description) => write!(f, "description {description}")?,
            None => write!(f, "no description")?,
        }
        let said = |target: &Option<Target>| {
            let said = target.as_ref().map(super::resolve::target_said);
            said.unwrap_or_else(|| "no view".to_string())
        };
        let draw = self.recording.commands()[self.index];
        write!(f, ": a draw refused before the host: {:?}", self.why)?;
        if let Some(gap) = self.gap(draw) {
            write!(f, " ({gap})")?;
        }
        let (render, depth) = self.targets();
        let render: Vec<_> = render.iter().map(said).collect();
        write!(
            f,
            ", targets [{}], depth {}, ",
            render.join(", "),
            depth.as_ref().map_or("none".to_string(), said),
        )?;
        match draw {
            Command::DispatchMeshIndirect { buffer, offset, .. } => {
                write!(f, "mesh groups at {:#x}", buffer.wrapping_add(offset))?
            }
            draw => write!(f, "{draw:?}")?,
        }
        let marks: Vec<_> = self.recording.marks_before(self.index).collect();
        if !marks.is_empty() {
            write!(f, ", after unrecorded calls at list slots {marks:?}")?;
        }
        Ok(())
    }
}

/// Sets of targets a host logs refused draws of one description and reason
/// under: a scene's pass draws one description into one set or two, but
/// each shadow pipeline into every local shadow map, 208 in run 334.
pub const DRAW_TARGETS_LOGGED_EACH: usize = 4;

/// Refused draws a host logs in a run: run 334 had 475 descriptions that
/// draw, so two reasons each with every set of targets fit.
pub const DRAWS_LOGGED: usize = 4096;

/// [`DrawRefused::targets`] by resource, mip and first slice, as the handle
/// of a target with no view is another in each frame.
type TargetSet = (Vec<Option<[u64; 3]>>, Option<Option<[u64; 3]>>);

/// The refused draws a host logged, so that it logs the first of each
/// description, reason and set of targets, for the first
/// [`DRAW_TARGETS_LOGGED_EACH`] sets, up to [`DRAWS_LOGGED`] in all.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstDraws {
    logged: usize,
    sets: BTreeMap<(Option<usize>, Unresolved), Vec<TargetSet>>,
}

impl FirstDraws {
    /// Whether `draw` is to be logged; kept when it is.
    pub fn take(&mut self, draw: &DrawRefused) -> bool {
        if self.logged >= DRAWS_LOGGED {
            return false;
        }
        let sets = self.sets.entry((draw.description(), draw.why)).or_default();
        if sets.len() >= DRAW_TARGETS_LOGGED_EACH {
            return false;
        }
        let (render, depth) = draw.targets();
        let part = |target: Option<Target>| {
            let view = target?.view;
            Some([view.resource, view.mip.into(), view.first_slice.into()])
        };
        let set = (render.into_iter().map(part).collect(), depth.map(part));
        let first = !sets.contains(&set);
        if first {
            sets.push(set);
            self.logged += 1;
        }
        first
    }
}

/// What a list holds before an indirect mesh dispatch, since its start or
/// its last mesh dispatch ([`MeshIndirectRefused::before`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Before {
    /// A compute dispatch, which replay refused, with the compute program
    /// and root tables bound for it.
    Dispatch {
        program: Option<usize>,
        groups: Groups,
        tables: BTreeMap<u32, u64>,
    },
    /// A buffer barrier call of `records` records: each one's buffer and
    /// access, `None` when the recording kept no entries for it.
    BufferBarrier {
        records: u32,
        entries: Option<Vec<BufferEntry>>,
    },
}

impl fmt::Display for Before {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Before::Dispatch {
                program,
                groups,
                tables,
            } => {
                let program = program.map_or("none".to_string(), |p| p.to_string());
                write!(f, "dispatch of program {program}, ")?;
                match groups {
                    Groups::Direct(groups) => write!(f, "groups {groups:?}")?,
                    Groups::Indirect { arguments, offset } => {
                        write!(f, "indirect from {arguments:#x} at {offset:#x}")?
                    }
                }
                write!(f, ", tables {}", tables_said(tables))
            }
            Before::BufferBarrier { records, entries } => match entries {
                None => write!(f, "buffer barrier of {records} records, unread"),
                Some(entries) => {
                    let entries: Vec<_> = entries
                        .iter()
                        .map(|e| {
                            let [before, after] = e.access;
                            format!("{:#x} access {before:#x} to {after:#x}", e.address)
                        })
                        .collect();
                    write!(f, "buffer barrier [{}]", entries.join(", "))
                }
            },
        }
    }
}

/// Whether an indirect mesh dispatch not after a mark, refused as `why`,
/// is shown to the host ([`Host::refused_mesh_indirect`]): its count not
/// found or read, or in a buffer the GPU may write that replay cannot read
/// fresh.
pub fn shown_refusal(why: Unresolved) -> bool {
    matches!(
        why,
        Unresolved::MeshIndirect
            | Unresolved::MeshIndirectGpuWritten
            | Unresolved::MeshIndirectStale
    )
}

/// Whether an indirect mesh dispatch not after a mark, whose argument the
/// queue found as `argument`, may be shown to the host: when it was not
/// found, or lies in a buffer marked GPU-written. The queue picks the
/// dispatches whose tables it reads by this, before replay knows whether
/// a marked buffer is fresh.
pub fn may_be_shown(argument: Option<Argument>) -> bool {
    argument.map_or(true, |a| a.writer != Writer::Cpu)
}

/// The most [`Before`] entries [`MeshIndirectRefused`]'s line shows, the
/// last ones: a list's culling passes sit just before its mesh dispatch.
pub const BEFORE_SHOWN: usize = 32;

/// An indirect mesh dispatch replay refused as [`Unresolved::MeshIndirect`]
/// or [`Unresolved::MeshIndirectGpuWritten`], for a [`Host`] to log with
/// what its list holds before it (docs/shader-draw-form.md §12.4 step 7).
/// It borrows the recording: a host that logs nothing pays nothing.
#[derive(Clone, Copy, Debug)]
pub struct MeshIndirectRefused<'a> {
    /// The arguments buffer's title address.
    pub buffer: u64,
    /// The argument's offset in it.
    pub offset: u64,
    /// The mesh pipeline's description, `None` when none with one is bound.
    pub description: Option<usize>,
    /// Why it was refused.
    pub why: Unresolved,
    recording: &'a Recording,
    /// The first command of the stretch [`Self::before`] reads: after the
    /// list's last mesh dispatch, or 0.
    since: usize,
    /// The dispatch's own command index.
    at: usize,
}

impl MeshIndirectRefused<'_> {
    /// The compute dispatches and buffer barrier calls between the list's
    /// start or last mesh dispatch and this one, in order, each dispatch
    /// with the state bound for it.
    pub fn before(&self) -> Vec<Before> {
        let commands = self.recording.commands();
        let mut bound = Bound::fold(&commands[..self.since]);
        let mut before = Vec::new();
        for &command in &commands[self.since..self.at] {
            let groups = match command {
                Command::Dispatch { x, y, z } => Some(Groups::Direct([x, y, z])),
                Command::DispatchIndirect { arguments, offset } => {
                    Some(Groups::Indirect { arguments, offset })
                }
                _ => None,
            };
            if let Some(groups) = groups {
                before.push(Before::Dispatch {
                    program: bound.compute_program(),
                    groups,
                    tables: bound.compute_tables.clone(),
                });
            }
            if let Command::BufferBarrier { records, entries } = command {
                before.push(Before::BufferBarrier {
                    records,
                    entries: buffer_entries(self.recording, records, entries),
                });
            }
            bound.apply(command);
        }
        before
    }

    /// What its list bound for it, as logged: the mesh pipeline's
    /// description number (its mesh program's), the graphics root
    /// signature, tables and constants, and what the queue read of those
    /// tables at the execute (compute replay plan E).
    fn bound_said(&self) -> String {
        let commands = self.recording.commands();
        let bound = Bound::fold(&commands[..self.at.min(commands.len())]);
        let pipeline = match bound.pipeline {
            Some(p) if p.mesh => format!("mesh pipeline description {}", p.description),
            _ if bound.mesh => format!(
                "a mesh pipeline not described: {}",
                match bound.mesh_gap {
                    Some(MeshGap::NoPixelShader) => "no pixel shader",
                    Some(MeshGap::EntriesRefused) | None => "entries refused",
                }
            ),
            Some(p) => format!("pipeline description {}, not a mesh one", p.description),
            None => "no pipeline".to_string(),
        };
        format!(
            "{pipeline}, root signature {}, tables {}, constants {}{}",
            hex_or_none(bound.graphics_root_signature),
            tables_said(&bound.graphics_tables),
            constants_said(constants_of(self.recording, &bound.graphics_constants)),
            tables_read_said(self.recording, self.at)
        )
    }
}

impl fmt::Display for MeshIndirectRefused<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let before = self.before();
        let dispatches = before
            .iter()
            .filter(|b| matches!(b, Before::Dispatch { .. }))
            .count();
        let since = match self.since {
            0 => "the list's start",
            _ => "its last mesh dispatch",
        };
        write!(
            f,
            "indirect mesh argument at {:#x} refused as {:?}; {}; since {since}, {dispatches} dispatches and {} buffer barriers",
            self.buffer.wrapping_add(self.offset),
            self.why,
            self.bound_said(),
            before.len() - dispatches
        )?;
        let hidden = before.len().saturating_sub(BEFORE_SHOWN);
        if hidden > 0 {
            write!(f, ", the first {hidden} not shown")?;
        }
        let shown: Vec<_> = before[hidden..].iter().map(Before::to_string).collect();
        write!(f, ": [{}]", shown.join("; "))
    }
}

/// Refused indirect mesh dispatches a host logs in a run, each of another
/// description: most of a scene's, at about 2 KB a line.
pub const MESH_INDIRECTS_LOGGED: usize = 256;

/// How many indirect mesh dispatches of each description, `None` for a
/// mesh pipeline with none, were taken: the refused one a host logs, or
/// those whose tables the queue read. Up to [`MESH_INDIRECTS_LOGGED`]
/// descriptions. Run 334 logged the first 4 of each arguments buffer, 12
/// lines of 5 descriptions in all (docs/shader-draw-form.md §12.4 step 129).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FirstMeshIndirects(BTreeMap<Option<usize>, usize>);

impl FirstMeshIndirects {
    /// None logged yet.
    pub const fn new() -> FirstMeshIndirects {
        FirstMeshIndirects(BTreeMap::new())
    }

    /// Whether an indirect mesh dispatch of `description` is one of its
    /// first `each`; counted when it is.
    pub fn take(&mut self, description: Option<usize>, each: usize) -> bool {
        if self.0.len() >= MESH_INDIRECTS_LOGGED && !self.0.contains_key(&description) {
            return false;
        }
        let taken = self.0.entry(description).or_default();
        let first = *taken < each;
        *taken += usize::from(first);
        first
    }
}

/// What makes decoded draws, clears, barriers and texture copies on a GPU, or
/// says why not.
pub trait Host {
    /// Makes `draw`.
    fn draw(&mut self, draw: &Draw) -> Result<Made, Unresolved>;
    /// Makes `mesh`: runs its groups' waves, then draws what they give.
    fn mesh(&mut self, mesh: &MeshDraw) -> Result<Made, Unresolved>;
    /// Makes `clear`.
    fn clear(&mut self, clear: &Clear) -> Result<(), Unresolved>;
    /// Applies `barrier`.
    fn barrier(&mut self, barrier: &Barrier) -> Result<(), Unresolved>;
    /// Sees that the title put its texture `resource`, or a part of it, in
    /// unordered access, before the record's [`Host::barrier`] and when it
    /// gets none: its dispatches may write the texture from here on.
    fn opened_unordered(&mut self, _resource: u64) {}
    /// Makes `clear`.
    fn clear_depth_stencil(&mut self, clear: &DepthStencilClear) -> Result<(), Unresolved>;
    /// Makes `copy`, which has no [`TextureCopy::refusal`].
    fn copy_texture(&mut self, _copy: &TextureCopy) -> Result<(), Unresolved> {
        Err(Unresolved::Host)
    }
    /// Sees `copy`, which replay or the host refused as `why`: its
    /// destination does not hold what the title copied there.
    fn refused_copy(&mut self, _copy: &TextureCopy, _why: Unresolved) {}
    /// Makes `dispatch`. No host makes one yet (compute replay plan C4):
    /// by default it is refused as [`Unresolved::Compute`].
    fn dispatch(&mut self, _dispatch: &ComputeDispatch<'_>) -> Result<MadeDispatch, Unresolved> {
        Err(Unresolved::Compute)
    }
    /// Sees `dispatch`, which replay or the host refused: a host may log
    /// it.
    fn refused_dispatch(&mut self, _dispatch: &Dispatch) {}
    /// Sees `draw`, a draw or mesh dispatch replay refused before it asked
    /// the host to make it: a host may log which one it was.
    fn refused_draw(&mut self, _draw: &DrawRefused) {}
    /// Sees `mesh`, an indirect mesh dispatch replay refuses for its count,
    /// [`Self::refused_draw`] too: a host may log it with what came before
    /// it.
    fn refused_mesh_indirect(&mut self, _mesh: &MeshIndirectRefused) {}
    /// Sees the buffer at title address `buffer` left stale, stale before
    /// or not, by a dispatch of compute `program` (`None`: none bound, or
    /// a list call replay never saw), refused or stopped as `by`: a host may
    /// log every writer that stales a buffer (docs/shader-draw-form.md
    /// §12.4 steps 18 and 33). A refusal whose writes are not known is
    /// shown to [`Host::staled_every_open`] instead.
    fn staled(&mut self, _buffer: u64, _program: Option<usize>, _by: StaledBy) {}
    /// Sees a dispatch of compute `program` (`None`: none bound, or a list
    /// call replay never saw) refused as `why` with writes that are not
    /// known ([`Writes::Unknown`]): it left every open buffer stale. A
    /// host may log each such writer once (docs/shader-draw-form.md §12.4
    /// step 20).
    fn staled_every_open(&mut self, _program: Option<usize>, _why: Unresolved) {}
    /// Reads the three u32 group counts at title address `at`, on the
    /// CPU: when `after_work`, only once the work it made so far has run
    /// (compute replay plan C6), and whatever `after_work` says, once a draw
    /// has run whose vertices may have stored there, as replay does not
    /// follow those ([`Made::vertex_store_assumed`]). By default it reads nothing and refuses
    /// as [`Unresolved::Host`].
    fn read_argument(&mut self, _at: u64, _after_work: bool) -> Result<ArgumentRead, Unresolved> {
        Err(Unresolved::Host)
    }
    /// Sees an indirect dispatch replay refuses as `why` for its argument,
    /// which lies at `at` when the queue found it: a host may log it.
    fn refused_indirect(&mut self, _at: Option<u64>, _why: Unresolved) {}
    /// Sees an indirect dispatch of `kind` refused stale
    /// ([`Unresolved::MeshIndirectStale`],
    /// [`Unresolved::ComputeIndirectStale`]), whose arguments `buffer` was
    /// first left stale by `staler` since it was last opened (`None`: not
    /// kept); a mesh one drawn with the mesh pipeline of `description`
    /// (`None`: no described mesh pipeline bound, or a compute dispatch):
    /// a host may log each first staler once (docs/shader-draw-form.md
    /// §12.4 steps 34 and 47), and start what the dispatch waits on (step
    /// 39).
    fn indirect_stale(
        &mut self,
        _kind: IndirectKind,
        _buffer: u64,
        _staler: Option<Staler>,
        _description: Option<usize>,
    ) {
    }
    /// Sees an indirect dispatch of `kind` whose count at `at` read 0, so
    /// nothing runs: a host may log it.
    fn empty_indirect(&mut self, _at: u64, _kind: IndirectKind) {}
    /// Sees `read`, an indirect mesh dispatch whose count read an x not 0,
    /// and what became of it: a host may log the first ones
    /// (docs/shader-draw-form.md §12.4 step 49).
    fn mesh_read(&mut self, _read: &MeshRead) {}
    /// Counts in `query`, which is not open, the samples the draws from
    /// here on pass.
    fn begin_query(&mut self, _query: Query) {}
    /// Ends `query`, `whole` when every draw since its begin was made and
    /// none may have read an old count; otherwise its result is not known.
    /// One not open has none.
    fn end_query(&mut self, _query: Query, _whole: bool) {}
    /// Keeps which host queries hold the results `resolve` names, as they
    /// are at this command, to be read once the work has run
    /// ([`GpuMemory::query_results`](crate::GpuMemory::query_results)), and
    /// says how many are not known already. By default none is known.
    fn resolve_queries(&mut self, resolve: &Resolve) -> u64 {
        resolve.count.into()
    }
}

/// An indirect mesh dispatch whose count read an x not 0, and what became
/// of it (docs/shader-draw-form.md §12.4 step 49): the evidence of whether
/// any mesh dispatch reads a count it could draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshRead {
    /// The title address of its counts.
    pub at: u64,
    /// The counts x, y and z, as read.
    pub counts: [u32; 3],
    /// Whether they were read once the host's work before had run, as it
    /// wrote their buffer, and not where the CPU left them (step 123).
    pub after_work: bool,
    /// The description of the mesh pipeline bound, `None` when none is.
    pub description: Option<usize>,
    /// Drawn (`true`), nothing to draw for a count of 0 in y or z
    /// (`false`), or why it was refused.
    pub outcome: Result<bool, Unresolved>,
}

impl fmt::Display for MeshRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [x, y, z] = self.counts;
        write!(
            f,
            "indirect mesh read at {:#x}{}: counts [{x}, {y}, {z}], ",
            self.at,
            if self.after_work {
                " after GPU work"
            } else {
                ""
            }
        )?;
        match self.description {
            Some(description) => write!(f, "description {description}, ")?,
            None => write!(f, "no mesh pipeline, ")?,
        }
        match self.outcome {
            Ok(true) => write!(f, "made"),
            Ok(false) => write!(f, "nothing to draw"),
            Err(why) => write!(f, "refused: {why:?}"),
        }
    }
}

/// Which kind of indirect dispatch an argument is read for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndirectKind {
    /// An indirect mesh dispatch: a draw.
    Mesh,
    /// An indirect compute dispatch.
    Compute,
}

/// What a [`Host`] read of an indirect argument.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArgumentRead {
    /// The counts x, y, z, `None` when the bytes could not be read.
    pub counts: Option<[u32; 3]>,
    /// Whether the host submitted its work so far and waited for it to run
    /// first.
    pub waited: bool,
    /// When it waited: for each dispatch it made since its last wait, in
    /// order, whether a wave of it stopped (compute replay plan §3.3).
    pub stopped: Vec<bool>,
}

/// The host of a GPU that replays nothing: every call is refused for
/// [`Unresolved::Host`].
pub struct Refuses;

impl Host for Refuses {
    fn draw(&mut self, _draw: &Draw) -> Result<Made, Unresolved> {
        Err(Unresolved::Host)
    }

    fn mesh(&mut self, _mesh: &MeshDraw) -> Result<Made, Unresolved> {
        Err(Unresolved::Host)
    }

    fn clear(&mut self, _clear: &Clear) -> Result<(), Unresolved> {
        Err(Unresolved::Host)
    }

    fn barrier(&mut self, _barrier: &Barrier) -> Result<(), Unresolved> {
        Err(Unresolved::Host)
    }

    fn clear_depth_stencil(&mut self, _clear: &DepthStencilClear) -> Result<(), Unresolved> {
        Err(Unresolved::Host)
    }
}

/// What a GPU that replays nothing makes of `lists`: every draw, clear,
/// barrier and texture copy that decodes whole is refused for
/// [`Unresolved::Host`].
pub fn refuse_all(lists: &[&Recording]) -> Executed {
    replay(lists, &mut Refuses, &mut Stale::default())
}

/// What the present-like call reads back (§9.6, §9.9 step 12): the shown
/// target's pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    /// Red, green, blue and alpha bytes, row after row from the top, with
    /// no padding: `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// Bytes of an 8-bit RGBA pixel.
const RGBA_BYTES: usize = 4;

impl Frame {
    /// A `width` x `height` frame from read-back `bytes` whose rows start
    /// `pitch` bytes apart, or `None` when the rows do not fit in `bytes`
    /// or a row's pixels in `pitch`.
    pub fn from_rows(width: u32, height: u32, pitch: usize, bytes: &[u8]) -> Option<Frame> {
        let row = (width as usize).checked_mul(RGBA_BYTES)?;
        if row > pitch {
            return None;
        }
        let mut rgba = Vec::with_capacity(row.checked_mul(height as usize)?);
        for y in 0..height as usize {
            rgba.extend_from_slice(bytes.get(y.checked_mul(pitch)?..)?.get(..row)?);
        }
        Some(Frame {
            width,
            height,
            rgba,
        })
    }
}

/// Replays `lists` in order on `host` and counts what became of each draw,
/// clear, barrier and texture copy. Each list starts with nothing bound: a
/// D3D12 list inherits no state from another. `stale` carries which resources
/// are out of step from the executes before, and is updated for the next.
pub fn replay(lists: &[&Recording], host: &mut dyn Host, stale: &mut Stale) -> Executed {
    let mut executed = Executed::default();
    for recording in lists {
        let mut bound = Bound::default();
        // The first command after the list's last mesh dispatch.
        let mut since_mesh = 0;
        // The work of the call that marked the list has been counted.
        let mut unrecorded = false;
        // The open queries, with the draws in doubt when each began.
        let mut queries: BTreeMap<Query, u64> = BTreeMap::new();
        for (index, &command) in recording.commands().iter().enumerate() {
            let marked = recording.marked_before(index).is_some();
            let marks = || recording.marks_before(index);
            let refused = |why| DrawRefused {
                bound: &bound,
                why,
                recording,
                index,
            };
            if marked && !unrecorded {
                unrecorded_work(&mut stale.buffers, host);
                unrecorded = true;
            }
            match command {
                Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect { .. }
                | Command::DispatchMesh { .. }
                | Command::DispatchMeshIndirect { .. }
                    if marked =>
                {
                    count_marked(&MARKED_REFUSED, marks());
                    executed.draws_refused.add(Unresolved::Marked);
                    host.refused_draw(&refused(Unresolved::Marked));
                    let indirect = matches!(command, Command::DispatchMeshIndirect { .. });
                    if indirect || matches!(command, Command::DispatchMesh { .. }) {
                        count_marked(&MARKED_MESH[usize::from(indirect)], marks());
                        executed.mesh_refused(indirect).add(Unresolved::Marked)
                    }
                }
                // It stales nothing, as a refused direct draw does not:
                // what its vertices would have stored is not known here.
                Command::DrawIndirect { .. } => {
                    executed.draws_refused.add(Unresolved::DrawIndirect);
                    host.refused_draw(&refused(Unresolved::DrawIndirect))
                }
                // A mesh dispatch draws: it is counted with the draws.
                Command::DispatchMesh { x, y, z } => {
                    let made = mesh_made((recording, index), &bound, [x, y, z], stale, host);
                    executed.count_mesh(false, made);
                }
                // Made as a direct one, from the counts read in order.
                Command::DispatchMeshIndirect { buffer, offset, .. } => {
                    let description = mesh_pipeline(&bound).ok().map(|p| p.description);
                    let mut seen = None;
                    let counts = indirect_counts(
                        (recording, index),
                        &MESH_INDIRECT_NAMES,
                        (description, &mut seen),
                        &mut stale.buffers,
                        host,
                        &mut executed,
                    );
                    let outcome = counts.and_then(|counts| match counts {
                        None => Ok(false),
                        Some(groups) => {
                            let made = mesh_made((recording, index), &bound, groups, stale, host);
                            let made = made.map(|made| Made {
                                mesh_indirect_assumed: true,
                                ..made
                            });
                            executed.count_mesh(true, made);
                            made.map(|_| true)
                        }
                    });
                    let drawing = seen.filter(|&(_, counts, _)| counts[0] != 0);
                    if let Some((at, counts, after_work)) = drawing {
                        host.mesh_read(&MeshRead {
                            at,
                            counts,
                            after_work,
                            description,
                            outcome,
                        });
                    }
                    if let Err(why) = counts {
                        executed.draws_refused.add(why);
                        executed.mesh_indirect_refused.add(why);
                        // A host that failed to read refused it, not its count.
                        if why != Unresolved::Host {
                            if let Err(next) = mesh_pipeline(&bound) {
                                executed.mesh_indirect_pipelines.add(next);
                            }
                        }
                        host.refused_draw(&refused(why));
                        if shown_refusal(why) {
                            host.refused_mesh_indirect(&MeshIndirectRefused {
                                buffer,
                                offset,
                                description,
                                why,
                                recording,
                                since: since_mesh,
                                at: index,
                            })
                        }
                    }
                }
                Command::Draw { .. } | Command::DrawIndexed { .. } if bound.mesh => {
                    executed.draws_refused.add(Unresolved::MeshPipeline);
                    host.refused_draw(&refused(Unresolved::MeshPipeline))
                }
                Command::ClearRenderTarget { .. } | Command::ClearDepthStencil { .. } if marked => {
                    executed.clears_refused.add(Unresolved::Marked)
                }
                Command::Dispatch { x, y, z } if marked => {
                    count_marked(&MARKED_DISPATCHES, marks());
                    let groups = Groups::Direct([x, y, z]);
                    let why = Unresolved::Marked;
                    let done = (&mut stale.buffers, &mut executed);
                    refuse_dispatch((recording, index), &bound, groups, why, host, done)
                }
                Command::DispatchIndirect { arguments, offset } if marked => {
                    count_marked(&MARKED_DISPATCHES, marks());
                    let groups = Groups::Indirect { arguments, offset };
                    let why = Unresolved::Marked;
                    let done = (&mut stale.buffers, &mut executed);
                    refuse_dispatch((recording, index), &bound, groups, why, host, done)
                }
                Command::Draw {
                    vertices,
                    instances,
                    start_vertex,
                    start_instance,
                } => {
                    let numbers = [vertices, instances, start_vertex, start_instance];
                    let made = decode_draw(recording, &bound, numbers)
                        .and_then(|d| draw_in_step(stale, d))
                        .inspect_err(|&why| host.refused_draw(&refused(why)))
                        .and_then(|d| host.draw(&d));
                    executed.count_call(bound.pipeline, made);
                }
                Command::DrawIndexed {
                    indices,
                    instances,
                    start_index,
                    base_vertex,
                    start_instance,
                } => {
                    let numbers = [indices, instances, start_index, start_instance];
                    let made = decode_indexed(recording, &bound, numbers, base_vertex)
                        .and_then(|d| draw_in_step(stale, d))
                        .inspect_err(|&why| host.refused_draw(&refused(why)))
                        .and_then(|d| host.draw(&d));
                    executed.count_call(bound.pipeline, made);
                }
                Command::ClearRenderTarget {
                    handle,
                    color,
                    rects,
                    view,
                } => match decode_clear(recording, handle, [color, rects, view])
                    .and_then(|c| in_step(stale, [target_parts(&c.target, None)], c))
                    .and_then(|c| host.clear(&c))
                {
                    Ok(()) => executed.clears_made += 1,
                    Err(why) => executed.clears_refused.add(why),
                },
                Command::ClearDepthStencil {
                    handle,
                    flags,
                    depth,
                    stencil,
                    view,
                } => match Target::bound(handle, recording.bytes(view), TargetKind::Depth)
                    .ok_or(Unresolved::TargetView)
                    .and_then(|target| {
                        let clear = DepthStencilClear {
                            target,
                            flags,
                            depth: f32::from_bits(depth),
                            stencil,
                        };
                        in_step(stale, [target_parts(&target, Some(flags))], clear)
                    })
                    .and_then(|c| host.clear_depth_stencil(&c))
                {
                    Ok(()) => executed.clears_made += 1,
                    Err(why) => executed.clears_refused.add(why),
                },
                Command::Dispatch { x, y, z } => {
                    let groups = Groups::Direct([x, y, z]);
                    let done = (&mut stale.buffers, &mut executed);
                    dispatch((recording, index), &bound, groups, host, done)
                }
                Command::DispatchIndirect { arguments, offset } => {
                    let groups = Groups::Indirect { arguments, offset };
                    let done = (&mut stale.buffers, &mut executed);
                    dispatch((recording, index), &bound, groups, host, done)
                }
                Command::Barrier(span) => {
                    apply_barriers(recording, span, host, stale, &mut executed)
                }
                Command::CopyTexture { copied, textures } => {
                    if marked {
                        count_marked(&MARKED_COPIES, marks());
                    }
                    let bytes = recording.bytes(textures);
                    let copy = bytes.and_then(|bytes| TextureCopy::of(bytes, copied));
                    let made = copy.ok_or(Unresolved::Payload).and_then(|copy| {
                        let made = copy_made(&copy, marked, stale, host);
                        made.inspect_err(|&why| host.refused_copy(&copy, why))
                    });
                    match made {
                        Ok(()) => executed.copies_made += 1,
                        Err(why) => executed.copies_refused.add(why),
                    }
                }
                Command::BufferBarrier { records, entries } => {
                    match buffer_entries(recording, records, entries) {
                        Some(entries) => entries.into_iter().for_each(|e| stale.buffers.barrier(e)),
                        None => stale.buffers.lose(),
                    }
                    // A buffer opened after the mark may be written by
                    // another call the list did not record.
                    if marked {
                        unrecorded_work(&mut stale.buffers, host);
                    }
                }
                Command::LostBarrier => {
                    stale.lost = true;
                    stale.buffers.lose();
                }
                Command::SampleMask(mask) if mask != SAMPLE_MASK_ALL => keep_sample_mask(mask),
                Command::BeginQuery(query) => {
                    let in_doubt = executed.draws_in_doubt();
                    if queries.insert(query, in_doubt).is_some() {
                        host.end_query(query, false);
                    }
                    host.begin_query(query);
                }
                // The call a mark stands for may have been a draw.
                Command::EndQuery(query) => {
                    let in_doubt = Some(executed.draws_in_doubt());
                    let whole = queries.remove(&query) == in_doubt && !marked;
                    host.end_query(query, whole);
                }
                Command::ResolveQueries(resolve) => {
                    executed.query_results += u64::from(resolve.count);
                    executed.query_results_unknown += host.resolve_queries(&resolve);
                }
                _ => {}
            }
            if matches!(
                command,
                Command::DispatchMesh { .. } | Command::DispatchMeshIndirect { .. }
            ) {
                since_mesh = index + 1;
            }
            bound.apply(command);
        }
        // D3D12 ends a query in its list: the next list's draws are not
        // in it.
        for query in queries.into_keys() {
            host.end_query(query, false);
        }
        // A mark after the last command.
        let end = recording.commands().len();
        if !unrecorded && recording.marked_before(end).is_some() {
            unrecorded_work(&mut stale.buffers, host);
        }
    }
    executed
}

/// Counts in `written` the work of a list call that was not recorded, at
/// its mark: it may have been a dispatch, and replay made none of it, so
/// every buffer open there is stale (compute replay plan §3.3); each one
/// it leaves stale is shown to `host`.
// shortcut: a call left unmarked by ANACONDA_LIST_UNMARKED is recorded
// nowhere, so the buffers open across it stay fresh (each such call is
// counted `Hatch::ListCallUnmarked`); the gap goes with the switch, which
// step 3 of its plan deletes.
fn unrecorded_work(written: &mut Written, host: &mut dyn Host) {
    let writes = Writes::Unknown(Vec::new());
    stale_refused(written, &writes, (None, Unresolved::Marked), host);
}

/// Counts in `written` the refusal as `why` of work of compute `program`
/// that may have written `writes`, and shows `host` what it left stale:
/// each buffer it names, or, when its writes are not known and a buffer
/// is open, the writer once, for it stales every open buffer (§12.4 step
/// 20).
fn stale_refused(
    written: &mut Written,
    writes: &Writes,
    (program, why): (Option<usize>, Unresolved),
    host: &mut dyn Host,
) {
    let staled = written.refused(writes, (program, StaledBy::Refused(why)));
    if matches!(writes, Writes::Unknown(_)) {
        if written.any_open() {
            host.staled_every_open(program, why);
        }
        return;
    }
    for buffer in staled {
        host.staled(buffer, program, StaledBy::Refused(why));
    }
}

/// Hands `host` the dispatch of `groups` at command `index` of `recording`
/// when it decodes whole ([`decode_dispatch`]), an indirect one with the
/// counts read in command order ([`indirect_counts`], compute replay plan
/// C7), and counts what became of it in `executed` and in `written`: made,
/// nothing to run (a count of 0), or refused and shown to `host`
/// ([`refuse_dispatch`]).
fn dispatch(
    (recording, index): (&Recording, usize),
    bound: &Bound,
    groups: Groups,
    host: &mut dyn Host,
    (written, executed): (&mut Written, &mut Executed),
) {
    let made = compute_program(bound).and_then(|program| {
        let counts = match groups {
            Groups::Direct(groups) => Some(groups),
            Groups::Indirect { .. } => {
                let names = &COMPUTE_INDIRECT_NAMES;
                let seen = (None, &mut None);
                indirect_counts((recording, index), names, seen, written, host, executed)?
            }
        };
        let made = counts.map(|counts| {
            decode_dispatch((recording, index), bound, program, counts)
                .and_then(|d| host.dispatch(&d))
        });
        made.transpose()
    });
    match made {
        Ok(None) => {}
        Ok(Some(made)) => {
            executed.dispatches_made += 1;
            let indirect = matches!(groups, Groups::Indirect { .. });
            executed.dispatches_indirect_assumed += u64::from(indirect);
            executed.dispatches_depth_assumed += u64::from(made.depth_assumed);
            executed.dispatches_past_bound_zero += u64::from(made.past_bound_zero);
            executed.dispatches_approximate += u64::from(made.approximate);
            executed.dispatches_lds_assumed += u64::from(made.lds_assumed);
            executed.dispatches_placeholder += u64::from(made.placeholder);
            executed.dispatches_loaded += u64::from(made.loaded);
            executed.dispatches_footprint_assumed += u64::from(made.footprint_assumed);
            // A stopped wave writes part of what its program may: the
            // refused dispatch's rule (§12.4 step 29).
            let writes = writes_named((recording, index), bound, false);
            written.made(bound.compute.map(|compute| compute.program), &writes);
        }
        Err(why) => {
            let done = (written, executed);
            refuse_dispatch((recording, index), bound, groups, why, host, done)
        }
    }
}

/// The number of the compute program `bound` holds (compute replay plan
/// C3), or why a dispatch under it cannot be decoded: none bound
/// ([`Unresolved::ComputeNotBound`]), one that has no entry
/// ([`Unresolved::ComputeUndescribed`]), one whose groups are too large
/// ([`Unresolved::ComputeGroupShared`]).
fn compute_program(bound: &Bound) -> Result<usize, Unresolved> {
    let compute = bound.compute.ok_or(Unresolved::ComputeNotBound)?;
    match compute.form {
        ComputeForm::Waves => Ok(compute.program),
        ComputeForm::Undescribed => Err(Unresolved::ComputeUndescribed),
        ComputeForm::GroupShared => Err(Unresolved::ComputeGroupShared),
    }
}

/// The groups of a dispatch of `groups` in x, y and z in all, or none past
/// [`COMPUTE_GROUPS_MAX`].
pub fn groups_in_all([x, y, z]: [u32; 3]) -> Option<u32> {
    let groups = x.checked_mul(y)?.checked_mul(z)?;
    (groups <= COMPUTE_GROUPS_MAX).then_some(groups)
}

/// The dispatch of `groups` of compute `program` with the state `bound`
/// holds in `recording` (compute replay plan C3), or the first reason it
/// cannot be decoded: too many groups in all ([`Unresolved::ComputeGroups`]),
/// then a root constants span the recording does not hold whole
/// ([`Unresolved::Payload`]), then a store through a read-only view
/// ([`Unresolved::ComputeStoreReadOnly`]). The groups are handed on as given:
/// slot 14 recorded only counts D3D12 takes, and an indirect count past them
/// is refused when read.
fn decode_dispatch<'a>(
    (recording, index): (&'a Recording, usize),
    bound: &Bound,
    program: usize,
    groups: [u32; 3],
) -> Result<ComputeDispatch<'a>, Unresolved> {
    groups_in_all(groups).ok_or(Unresolved::ComputeGroups)?;
    let constants = root_constants(recording, &bound.compute_constants)?;
    if read_only_store((recording, index), bound).is_some() {
        return Err(Unresolved::ComputeStoreReadOnly);
    }
    Ok(ComputeDispatch {
        program,
        root_signature: bound.compute_root_signature,
        tables: bound.compute_tables.clone(),
        constants,
        groups,
        tables_read: recording.dispatch_tables(index).unwrap_or_default(),
        view_heap: bound.view_heap,
    })
}

/// The first slot, after its table's [`TableRead::index`], that holds a view
/// the host made read only ([`TableRead::read_only_in`]) and that the program
/// `bound` holds is known to store through, of the tables read for the
/// dispatch at command `index` of `recording`. Direct3D has no such store,
/// and no program run 334 logged has one. One whose stores its tables do not
/// name gives none: it is taken to write every open buffer.
fn read_only_store((recording, index): (&Recording, usize), bound: &Bound) -> Option<(u32, u16)> {
    let named = |writes| matches!(writes, ProgramWrites::Named | ProgramWrites::Partly);
    let compute = bound.compute.filter(|compute| named(compute.writes))?;
    let slots = recording.program_slots(compute.program)?;
    recording.dispatch_tables(index)?.iter().find_map(|table| {
        let stored = compute.write_slots_of(Some(slots), table.index);
        Some((table.index, table.read_only_in(stored)?))
    })
}

/// Shows `host` the dispatch of `groups` at command `index` of
/// `recording`, with the state `bound` holds there, then counts it refused
/// as `why` in `executed`, and in `written` (each open buffer it may have
/// written is left stale, [`refused_writes`], and shown to `host`). A
/// marked dispatch is
/// shown too: the work after an unserved call is what the evidence needs.
fn refuse_dispatch(
    (recording, index): (&Recording, usize),
    bound: &Bound,
    groups: Groups,
    why: Unresolved,
    host: &mut dyn Host,
    (written, executed): (&mut Written, &mut Executed),
) {
    host.refused_dispatch(&Dispatch {
        groups,
        bound,
        why,
        recording,
        index,
    });
    executed.dispatches_refused.add(why);
    let program = bound.compute.map(|compute| compute.program);
    let writes = refused_writes((recording, index), bound, why);
    executed.group_shared_skipped += u64::from(writes == Writes::Skipped);
    stale_refused(written, &writes, (program, why), host);
}

/// What the dispatch at command `index` of `recording`, refused as `why`
/// under the state `bound` holds, may have written
/// (docs/shader-draw-form.md §12.4 step 18): unknown after a mark, when a
/// slot it names holds no host record ([`Unresolved::ComputeDescriptor`]),
/// when it stores through a view its tables do not name as written
/// ([`Unresolved::ComputeStoreReadOnly`]),
/// under no program or one whose writes are not named by its tables
/// ([`ProgramWrites::Unknown`]), under one whose launch names the view
/// heap when none is bound, or when a table bound for it (the view heap's
/// first records among them, §12.4 step 21) was not read or its writes
/// there are not known ([`TableRead::writes_through`]): a slot its
/// program stores through holds no host record (§12.4 step 33); else the
/// buffers its tables' writable views in those slots overlap, in part for
/// a program the owner named
/// a partial writer ([`ProgramWrites::Partly`]). A dispatch refused only
/// for its group-shared form, of a program the owner named a partial
/// writer, whose writes would be unknown is skipped instead
/// ([`Writes::Skipped`], §12.4 step 28).
fn refused_writes(
    (recording, index): (&Recording, usize),
    bound: &Bound,
    why: Unresolved,
) -> Writes {
    let accepted = bound.compute.is_some_and(|compute| {
        matches!(
            compute.writes,
            ProgramWrites::Partly | ProgramWrites::PartlyUnknown
        )
    });
    let unknown = matches!(
        why,
        Unresolved::Marked | Unresolved::ComputeDescriptor | Unresolved::ComputeStoreReadOnly
    );
    match writes_named((recording, index), bound, unknown) {
        Writes::Unknown(_) if accepted && why == Unresolved::ComputeGroupShared => Writes::Skipped,
        writes => writes,
    }
}

/// [`refused_writes`] before the owner's skip, and what a made dispatch
/// may write: unknown when `unknown` (a refusal after a mark or for a slot
/// with no host record), or what the dispatch's tables name.
fn writes_named((recording, index): (&Recording, usize), bound: &Bound, unknown: bool) -> Writes {
    let tables = recording.dispatch_tables(index);
    // Unknown, it is taken to write through every view its tables showed.
    let seen = || {
        let tables = tables.unwrap_or_default();
        Writes::Unknown(tables.iter().flat_map(TableRead::writes_seen).collect())
    };
    let Some(compute) = bound.compute.filter(|_| !unknown) else {
        return seen();
    };
    // Its heap SGPR holds nothing a host read names.
    if compute.view_heap && bound.view_heap.is_none() {
        return seen();
    }
    let heap_read = super::table::view_heap_read(bound).is_some();
    let wanted = bound.compute_tables.len() + usize::from(heap_read);
    let slots = recording.program_slots(compute.program);
    let named = tables.and_then(|tables| {
        // A table it stores through that is not bound puts no host read in
        // its SGPR, so what that store writes is not known.
        let stored_unbound = (0..WRITE_SLOT_TABLES as u32).any(|index| {
            !compute.write_slots_of(slots, index).is_empty()
                && tables.iter().all(|table| table.index != index)
        });
        let read_whole = tables.len() == wanted && !stored_unbound;
        let writes = tables
            .iter()
            .map(|table| table.writes_through(compute.write_slots_of(slots, table.index)));
        let writes: Option<Vec<Vec<ViewWrite>>> = writes.collect();
        writes.filter(|_| read_whole).map(|writes| writes.concat())
    });
    match (compute.writes, named) {
        (ProgramWrites::Unknown | ProgramWrites::PartlyUnknown, _) | (_, None) => seen(),
        (ProgramWrites::Named, Some(views)) => Writes::Named(views),
        (ProgramWrites::Partly, Some(views)) => {
            let mut buffers: Vec<u64> = views.iter().map(|view| view.buffer).collect();
            buffers.sort_unstable();
            buffers.dedup();
            Writes::Partly(buffers)
        }
    }
}

/// The mesh draw of `groups` the host made for command `index` of
/// `recording` with the state `bound` holds there, or why not:
/// [`decode_mesh`]'s reasons and a target out of step, each shown to
/// `host`, then the host's.
fn mesh_made(
    (recording, index): (&Recording, usize),
    bound: &Bound,
    groups: [u32; 3],
    stale: &Stale,
    host: &mut dyn Host,
) -> Result<Made, Unresolved> {
    decode_mesh(recording, bound, groups)
        .and_then(|m| in_step(stale, m.target_parts(), m))
        .inspect_err(|&why| {
            host.refused_draw(&DrawRefused {
                bound,
                why,
                recording,
                index,
            })
        })
        .and_then(|m| host.mesh(&m))
}

/// The names one kind of indirect dispatch is refused by for its
/// argument ([`indirect_counts`]).
struct IndirectNames {
    /// The kind of dispatch.
    kind: IndirectKind,
    /// Not found, or not read.
    not_read: Unresolved,
    /// In a buffer whose writes replay does not order.
    unordered: Unresolved,
    /// In a buffer a refused dispatch left stale.
    stale: Unresolved,
    /// A count past [`super::DISPATCH_GROUPS_MAX`].
    range: Unresolved,
}

/// An indirect mesh dispatch's names.
const MESH_INDIRECT_NAMES: IndirectNames = IndirectNames {
    kind: IndirectKind::Mesh,
    not_read: Unresolved::MeshIndirect,
    unordered: Unresolved::MeshIndirectGpuWritten,
    stale: Unresolved::MeshIndirectStale,
    range: Unresolved::MeshIndirectRange,
};

/// An indirect compute dispatch's names: stale and unordered bytes are
/// told apart, as a mesh dispatch's are, so a run's counts say which
/// rule refused it.
const COMPUTE_INDIRECT_NAMES: IndirectNames = IndirectNames {
    kind: IndirectKind::Compute,
    not_read: Unresolved::ComputeIndirect,
    unordered: Unresolved::ComputeIndirectGpuWritten,
    stale: Unresolved::ComputeIndirectStale,
    range: Unresolved::ComputeIndirectRange,
};

/// Group counts as [`indirect_counts`] read them: where, the counts, and
/// whether after GPU work.
type CountsSeen = (u64, [u32; 3], bool);

/// The group counts of the indirect dispatch at command `index` of
/// `recording`, read by `host` in command order (compute replay plan C6):
/// `None` when a count is 0, so nothing runs, counted in `executed` and
/// shown to `host`. Or why not, by `names`, in
/// this order: the queue found no argument, its buffer's writes are not
/// ordered with replay or a refused dispatch left them stale (`written`),
/// the host's failure, a wave of a dispatch made while the buffer was open
/// stopped (read with the wait, kept in `written`), the bytes not read, a
/// count past
/// [`super::DISPATCH_GROUPS_MAX`]. A fresh argument is read once the
/// host's work so far has run; each wait that took is counted in
/// `executed`. Each refusal but the host's is shown to `host`, with where
/// the argument lies; a stale one with its first staler, and a mesh one
/// with the description of the mesh pipeline it draws with, `mesh`. Groups in y or z are left to the
/// direct dispatch's rule. The counts read are kept in `seen`, whatever
/// became of them.
fn indirect_counts(
    (recording, index): (&Recording, usize),
    names: &IndirectNames,
    (mesh, seen): (Option<usize>, &mut Option<CountsSeen>),
    written: &mut Written,
    host: &mut dyn Host,
    executed: &mut Executed,
) -> Result<Option<[u32; 3]>, Unresolved> {
    let argument = recording.argument(index);
    let counts = argument.ok_or(names.not_read).and_then(|argument| {
        // A stale argument is counted by its first staler, and shown.
        let stale = |written: &Written, host: &mut dyn Host| {
            let staler = written.first_staler(&argument);
            count_stale(names.kind, staler);
            host.indirect_stale(names.kind, argument.buffer, staler, mesh);
            names.stale
        };
        let freshness = written.freshness(&argument);
        let after_work = match freshness {
            Freshness::Cpu => false,
            Freshness::Fresh | Freshness::Partial => true,
            Freshness::Stale => return Err(stale(written, host)),
            Freshness::Unordered => return Err(names.unordered),
        };
        let read = host.read_argument(argument.at, after_work)?;
        executed.indirect_flushes += u64::from(read.waited);
        if read.waited {
            for (buffer, (program, by)) in written.stops_read(&read.stopped) {
                host.staled(buffer, program, by);
            }
            if written.freshness(&argument) == Freshness::Stale {
                return Err(stale(written, host));
            }
        }
        let counts = read.counts.ok_or(names.not_read)?;
        *seen = Some((argument.at, counts, after_work || read.waited));
        // The read goes ahead, past a writer replay did not make.
        executed.partial_writer_reads += u64::from(freshness == Freshness::Partial);
        executed.unseen_past_unknown_reads += u64::from(written.unseen_past_unknown(&argument));
        executed.seen_past_unknown_reads += u64::from(written.seen_past_unknown(&argument));
        if counts.contains(&0) {
            empty(names.kind, argument.at, after_work, host, executed);
            Ok(None)
        } else if counts.iter().any(|&n| n > super::DISPATCH_GROUPS_MAX) {
            Err(names.range)
        } else {
            Ok(Some(counts))
        }
    });
    match counts {
        Err(Unresolved::Host) | Ok(_) => {}
        Err(why) => host.refused_indirect(argument.map(|a| a.at), why),
    }
    counts
}

/// Counts in `executed` one indirect dispatch of `kind` whose count at
/// `at` read 0, and shows it to `host`. A 0 read `after_work` is the
/// title's GPU's, as replayed; one in a buffer nothing marked GPU-written
/// rests on the assumption that the CPU wrote it, and counts with that
/// kind's assumed hatch, whether the host waited for a draw that stored near
/// it or not.
fn empty(
    kind: IndirectKind,
    at: u64,
    after_work: bool,
    host: &mut dyn Host,
    executed: &mut Executed,
) {
    executed.indirect_empty += 1;
    executed.mesh_indirect_empty += u64::from(kind == IndirectKind::Mesh);
    if !after_work {
        match kind {
            IndirectKind::Mesh => executed.mesh_indirect_empty_assumed += 1,
            IndirectKind::Compute => executed.dispatches_indirect_empty_assumed += 1,
        }
    }
    host.empty_indirect(at, kind);
}

/// The `records` buffer barrier entries `span` holds in `recording`'s
/// arena, `None` when it holds another number of them.
fn buffer_entries(recording: &Recording, records: u32, span: Span) -> Option<Vec<BufferEntry>> {
    let bytes = recording.bytes(span)?;
    (bytes.len() == records as usize * BUFFER_ENTRY_BYTES).then_some(())?;
    bytes
        .chunks_exact(BUFFER_ENTRY_BYTES)
        .map(BufferEntry::of_bytes)
        .collect()
}

/// A target's resource object and subresources ([`Target::parts`]), or a
/// texture copy's source's or destination's.
pub(super) type TargetParts = (u64, Option<Parts>);

/// Those of `target`, in the planes `cleared` names when it is cleared.
fn target_parts(target: &Target, cleared: Option<u8>) -> TargetParts {
    (target.view.resource, target.parts(cleared))
}

/// `decoded`, unless a subresource of one of its `targets` is out of step.
fn in_step<T>(
    stale: &Stale,
    targets: impl IntoIterator<Item = TargetParts>,
    decoded: T,
) -> Result<T, Unresolved> {
    if targets.into_iter().any(|target| stale.holds(target)) {
        return Err(Unresolved::Barrier);
    }
    Ok(decoded)
}

/// `draw`, unless a render or depth target of it is out of step.
fn draw_in_step(stale: &Stale, draw: Draw) -> Result<Draw, Unresolved> {
    in_step(stale, draw.target_parts(), draw)
}

/// Has `host` make `copy`, a command that is `marked` or not.
fn copy_made(
    copy: &TextureCopy,
    marked: bool,
    stale: &Stale,
    host: &mut dyn Host,
) -> Result<(), Unresolved> {
    if marked {
        return Err(Unresolved::Marked);
    }
    if copy.refusal().is_some() {
        return Err(Unresolved::CopyForm);
    }
    in_step(stale, copy.parts(), ())?;
    host.copy_texture(copy)
}

/// Hands each barrier record in `span` to `host`, in order, counts what
/// became of it in `executed`, and notes in `stale` what a refused record
/// leaves out of step.
fn apply_barriers(
    recording: &Recording,
    span: Span,
    host: &mut dyn Host,
    stale: &mut Stale,
    executed: &mut Executed,
) {
    let Ok(records) = elements(recording, span, TEXTURE_BARRIER_BYTES, TEXTURE_BARRIERS_MAX) else {
        // The handler copies whole records only, so this is a span it did
        // not make; it holds at least one record the host never sees, on
        // resources it cannot name.
        let records = (span.len / TEXTURE_BARRIER_BYTES).max(1) as u64;
        executed
            .barriers_refused
            .add_count(Unresolved::Payload, records);
        stale.lost = true;
        return;
    };
    for record in records {
        match apply_barrier(record, host, stale) {
            Ok(applied) => {
                executed.barriers_made += 1;
                if applied == Applied::FromHostState {
                    executed.barriers_from_host_state += 1;
                }
            }
            Err(why) => executed.barriers_refused.add(why),
        }
    }
}

/// How a barrier record reached the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Applied {
    /// As the title recorded it.
    AsRecorded,
    /// From the states the host holds its subresources in, as one was out
    /// of step (`Hatch::BarrierFromHostState`).
    FromHostState,
}

/// Applies one record on `host`, from the host's own states where one of its
/// subresources is out of step, and keeps `stale` up to date.
fn apply_barrier(
    record: &[u8],
    host: &mut dyn Host,
    stale: &mut Stale,
) -> Result<Applied, Unresolved> {
    let taken = TextureBarrier::of_record(record);
    // One without counts is none the handler made.
    let Some((barrier, counts)) = taken.and_then(|taken| Some((taken, taken.counts?))) else {
        stale.lost = true;
        return Err(Unresolved::Payload);
    };
    let (resource, [before, after]) = (barrier.resource, barrier.layout);
    if after == LAYOUT_UNORDERED_ACCESS {
        host.opened_unordered(resource);
    }
    if stale.lost {
        return Err(Unresolved::Barrier);
    }
    let left = |layout, why| Left {
        layout,
        why,
        after,
        range: barrier.range,
        counts,
    };
    let Some(parts) = Parts::of_range(counts, barrier.range) else {
        // It may have moved any of the texture's, from `before` or not.
        if before != after {
            let left = left(LAYOUT_UNDEFINED, Unresolved::Range);
            stale.leave(resource, Parts::all(counts), left);
        }
        return Err(Unresolved::Range);
    };
    // To undefined: the title keeps neither the contents nor a state, and
    // its next record is from undefined, which moves the host's from
    // wherever they are. So the host is asked nothing, and what is out of
    // step stays so (docs/shader-draw-form.md §12.4 step 83).
    if after == LAYOUT_UNDEFINED {
        for number in parts.numbers() {
            let held = stale.undefined.entry((resource, number));
            held.or_insert(before);
        }
        return Ok(Applied::AsRecorded);
    }
    // A record from undefined keeps no contents, so it can move the host's
    // from wherever they were left (`HostBarrier::Discard`).
    let discard = before == LAYOUT_UNDEFINED;
    let left_out = |number| stale.left.contains_key(&(resource, number));
    // A record says where its subresources are after it: the host moves each
    // there from the state it holds, which the title's before may not be. So
    // it is asked also when they come back to the layout they were left in:
    // one no record had named is where its texture's first use had it start.
    let from_host_state = !discard && parts.numbers().any(left_out);
    let kind = if from_host_state {
        let state = layout_state(after).ok_or(Unresolved::Barrier);
        state.map(|after| HostBarrier::Discard { after })
    } else {
        host_barrier(&barrier).ok_or(Unresolved::Layout)
    };
    let applied = kind.and_then(|kind| {
        host.barrier(&Barrier {
            resource,
            parts,
            kind,
        })
    });
    match applied {
        Ok(()) => stale.back_in_step(resource, parts),
        // After a host failure nothing more reaches the GPU: nothing is out
        // of step on it.
        // The first refused record's before is the layout they are left in,
        // or that of the one to undefined before it: a later one from
        // undefined does not move it.
        Err(why) if why != Unresolved::Host && before != after => {
            stale.leave(resource, parts, left(before, why))
        }
        Err(_) => {}
    }
    applied.map(|()| match from_host_state {
        true => Applied::FromHostState,
        false => Applied::AsRecorded,
    })
}

/// The draw of `numbers` (vertices, instances, start vertex, start
/// instance) with the state `bound` holds in `recording`, or the first
/// reason it cannot be decoded: the state's ([`draw_refusal`]), what it
/// binds ([`decode_bindings`]), then its topology and vertex buffers.
fn decode_draw(
    recording: &Recording,
    bound: &Bound,
    [vertices, instances, start_vertex, start_instance]: [u32; 4],
) -> Result<Draw, Unresolved> {
    if let Some(why) = draw_refusal(bound, start_instance) {
        return Err(state_refused(why));
    }
    // `draw_refusal` refused a draw with no pipeline.
    let pipeline = bound.pipeline.ok_or(Unresolved::State)?;
    let (bindings, topology) = decode_bindings(recording, bound, pipeline.description, || {
        let topology = bound.topology.ok_or(Unresolved::Topology)?;
        match topology_refusal(topology, pipeline.topology_type, vertices) {
            Some(why) => Err(why),
            None => Ok(topology),
        }
    })?;
    let vertex_buffers = bound
        .vertex_buffers
        .iter()
        .map(|(&slot, &span)| {
            let view = recording.bytes(span).and_then(VertexBuffer::of_view);
            Ok((slot, view.ok_or(Unresolved::Payload)?))
        })
        .collect::<Result<_, Unresolved>>()?;
    Ok(Draw {
        bindings,
        plan_changed: pipeline.plan_changed,
        vertex_buffers,
        vertices,
        instances,
        first_vertex: start_vertex,
        // The rectangle pipeline's geometry entry takes the rectangle's
        // three corners as a triangle.
        topology: match topology {
            Topology::RectangleList => Topology::TriangleList,
            other => other,
        },
        indexed: None,
    })
}

/// The described mesh pipeline `bound` holds for a mesh dispatch, or why
/// there is none: no mesh pipeline bound ([`Unresolved::MeshNotBound`]),
/// one with no pixel shader and no depth format
/// ([`Unresolved::MeshNoPixel`]) or one whose stream was refused when it
/// was made ([`Unresolved::MeshUndescribed`]).
fn mesh_pipeline(bound: &Bound) -> Result<Pipeline, Unresolved> {
    if !bound.mesh {
        return Err(Unresolved::MeshNotBound);
    }
    bound.pipeline.ok_or(match bound.mesh_gap {
        Some(MeshGap::NoPixelShader) => Unresolved::MeshNoPixel,
        Some(MeshGap::EntriesRefused) | None => Unresolved::MeshUndescribed,
    })
}

/// The mesh draw of a mesh dispatch of `[x, y, z]` groups with the state
/// `bound` holds in `recording` (docs/shader-draw-form.md §12.4 step 4;
/// an indirect dispatch's groups are first checked by [`indirect_groups`],
/// step 6),
/// or the first reason it cannot be decoded: its pipeline's
/// ([`mesh_pipeline`]), groups in y or z
/// ([`Unresolved::MeshGroups`]), the state's ([`draw_refusal`], whose
/// start instance rule does not apply), what it binds
/// ([`decode_bindings`]), with, where a draw's topology is checked, a
/// pipeline whose topology type is not the triangle the waves' primitives
/// are ([`Unresolved::TopologyType`]).
fn decode_mesh(
    recording: &Recording,
    bound: &Bound,
    [x, y, z]: [u32; 3],
) -> Result<MeshDraw, Unresolved> {
    let pipeline = mesh_pipeline(bound)?;
    if (y, z) != (1, 1) {
        return Err(Unresolved::MeshGroups);
    }
    // A mesh dispatch has no start instance: 0 refuses nothing.
    if let Some(why) = draw_refusal(bound, 0) {
        return Err(state_refused(why));
    }
    let (bindings, ()) =
        decode_bindings(recording, bound, pipeline.description, || {
            match pipeline.topology_type {
                TOPOLOGY_TRIANGLE => Ok(()),
                _ => Err(Unresolved::TopologyType),
            }
        })?;
    Ok(MeshDraw {
        bindings,
        groups: x,
    })
}

/// What `bound` binds in `recording` for a draw or mesh draw of the
/// pipeline described as `description`, which [`draw_refusal`] took, and
/// what `topology` gives, or the first reason it cannot be decoded: no
/// viewports, scissors or blend factor, then their payloads, the targets'
/// handles, then `topology`'s reason, a root view that is not readable, a
/// target with no view, then the root constants' payloads.
fn decode_bindings<T>(
    recording: &Recording,
    bound: &Bound,
    description: usize,
    topology: impl FnOnce() -> Result<T, Unresolved>,
) -> Result<(Bindings, T), Unresolved> {
    // `draw_refusal` refused a draw with no graphics root signature.
    let root_signature = bound.graphics_root_signature.ok_or(Unresolved::State)?;
    let (Some(viewports), Some(scissors), Some(blend_factor)) =
        (bound.viewports, bound.scissors, bound.blend_factor)
    else {
        return Err(Unresolved::Unset);
    };
    let viewports: Vec<[f32; 6]> = elements(recording, viewports, VIEWPORT_BYTES, VIEWPORTS_MAX)?
        .map(|v| words(v).map(f32::from_bits))
        .collect();
    let scissors: Vec<[i32; 4]> = elements(recording, scissors, RECT_BYTES, VIEWPORTS_MAX)?
        .map(|r| words(r).map(|w| w as i32))
        .collect();
    if !viewports.iter().all(viewport_valid) || !scissors.iter().all(scissor_valid) {
        return Err(Unresolved::Payload);
    }
    let blend_factor = color(recording, blend_factor, BLEND_FACTOR_BYTES)?;
    let targets = &bound.render_targets;
    if targets.count > RENDER_TARGETS_MAX {
        return Err(Unresolved::Payload);
    }
    let handles = match targets.handles {
        Some(span) => recording.bytes(span).ok_or(Unresolved::Payload)?,
        // No handles: right for a count of 0 only, by the length below.
        None => &[],
    };
    if targets.single_range && targets.count > 1 {
        // The heap's increment is the api side's, so the handles after
        // the first are not copied and cannot be stepped to here.
        return Err(Unresolved::Targets);
    }
    if handles.len() != targets.count as usize * CPU_HANDLE_BYTES {
        return Err(Unresolved::Payload);
    }
    let topology = topology()?;
    if !bound.graphics_views.values().all(RootView::readable) {
        return Err(Unresolved::RootView);
    }
    // The handles were checked above; a target with no view stops here.
    let (render, depth) = bound_targets(recording, targets).ok_or(Unresolved::TargetView)?;
    let constants = root_constants(recording, &bound.graphics_constants)?;
    let bindings = Bindings {
        description,
        root_signature,
        views: bound.graphics_views.clone(),
        constants,
        tables: bound.graphics_tables.clone(),
        viewports,
        scissors,
        blend_factor,
        stencil_ref: bound.stencil_ref,
        depth_bounds: bound.depth_bounds.map(|b| b.map(f32::from_bits)),
        targets: render,
        depth,
        view_heap: bound.view_heap,
    };
    Ok((bindings, topology))
}

/// The root constants `spans` hold in `recording`, by root parameter
/// index, or [`Unresolved::Payload`] for a span that is not whole
/// constants, from one to [`ROOT_CONSTANTS_MAX`].
fn root_constants(
    recording: &Recording,
    spans: &BTreeMap<u32, Span>,
) -> Result<BTreeMap<u32, Vec<u32>>, Unresolved> {
    spans
        .iter()
        .map(|(&index, &span)| {
            let values = elements(recording, span, ROOT_CONSTANT_BYTES, ROOT_CONSTANTS_MAX)?;
            Ok((index, values.map(|c| u32_at(c, 0)).collect()))
        })
        .collect()
}

/// Why a draw of `vertices` under `topology` cannot be drawn by a pipeline
/// of `topology_type`, or `None`: a triangle list or strip draws under a
/// triangle pipeline, and the console's rectangle list, whole rectangles of three
/// vertices, under a rectangle pipeline.
pub(super) fn topology_refusal(
    topology: Topology,
    topology_type: u32,
    vertices: u32,
) -> Option<Unresolved> {
    /// The vertices of one rectangle: three of its corners.
    const RECTANGLE_VERTICES: u32 = 3;
    match topology {
        Topology::RectangleList if topology_type != TOPOLOGY_RECTANGLE => {
            Some(Unresolved::RectangleTopologyType)
        }
        Topology::RectangleList if vertices % RECTANGLE_VERTICES != 0 => {
            Some(Unresolved::RectangleVertices)
        }
        Topology::TriangleList | Topology::TriangleStrip if topology_type == TOPOLOGY_RECTANGLE => {
            Some(Unresolved::TrianglesUnderRectangles)
        }
        Topology::TriangleList | Topology::TriangleStrip if topology_type != TOPOLOGY_TRIANGLE => {
            Some(Unresolved::TopologyType)
        }
        Topology::RectangleList | Topology::TriangleList | Topology::TriangleStrip => None,
    }
}

/// The indexed draw of `numbers` (indices, instances, start index, start
/// instance) from `base_vertex` with the state `bound` holds in
/// `recording`, or the first reason it cannot be decoded: the draw's
/// reasons, as for a draw, then its index buffer's, so the dump and the
/// counts name every other gap first.
fn decode_indexed(
    recording: &Recording,
    bound: &Bound,
    [indices, instances, start_index, start_instance]: [u32; 4],
    base_vertex: i32,
) -> Result<Draw, Unresolved> {
    if let Some(why) = indexed_draw_refusal(bound, base_vertex, start_instance) {
        return Err(state_refused(why));
    }
    // Refused above when negative.
    let base_vertex = base_vertex as u32;
    let draw = decode_draw(
        recording,
        bound,
        [indices, instances, base_vertex, start_instance],
    )?;
    let buffer = bound.index_buffer.ok_or(Unresolved::IndexBuffer)?;
    if !buffer.holds(start_index, indices) {
        return Err(Unresolved::IndexRange);
    }
    Ok(Draw {
        indexed: Some(Indexed {
            buffer,
            start_index,
        }),
        ..draw
    })
}

/// The clear of the whole target at `handle`, from its colour, rectangle
/// and view spans, or why it cannot be decoded.
fn decode_clear(
    recording: &Recording,
    handle: u64,
    [colour, rects, view]: [Span; 3],
) -> Result<Clear, Unresolved> {
    if rects.len != 0 {
        return Err(Unresolved::Rectangles);
    }
    let color = color(recording, colour, CLEAR_COLOR_BYTES)?;
    let entry = recording.bytes(view);
    let target =
        Target::bound(handle, entry, TargetKind::RenderTarget).ok_or(Unresolved::TargetView)?;
    Ok(Clear { target, color })
}

/// The elements of `size` bytes in `span`: at least one, at most `max`,
/// and no bytes left over.
fn elements(
    recording: &Recording,
    span: Span,
    size: usize,
    max: u32,
) -> Result<std::slice::ChunksExact<'_, u8>, Unresolved> {
    let bytes = recording.bytes(span).ok_or(Unresolved::Payload)?;
    if bytes.is_empty() || bytes.len() % size != 0 || bytes.len() / size > max as usize {
        return Err(Unresolved::Payload);
    }
    Ok(bytes.chunks_exact(size))
}

/// The four f32 in `span`, which must hold exactly `size` bytes.
fn color(recording: &Recording, span: Span, size: usize) -> Result<[f32; 4], Unresolved> {
    match recording.bytes(span) {
        Some(bytes) if bytes.len() == size => Ok(words(bytes).map(f32::from_bits)),
        _ => Err(Unresolved::Payload),
    }
}

/// The first `N` little-endian dwords of `bytes`, which callers size to
/// hold them.
fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32_at(bytes, i * WORD_BYTES))
}

/// Whether D3D12 takes this viewport: no negative size, depths in 0 to 1
/// and in order, and every edge inside the viewport bounds. Each
/// comparison is false for a NaN and the bounds are finite, so a value
/// that is not finite fails. Whether D3D12 takes a least depth above the
/// most was not checked, so that is refused too.
fn viewport_valid(&[left, top, width, height, near, far]: &[f32; 6]) -> bool {
    let (min, max) = (VIEWPORT_BOUNDS_MIN as f32, VIEWPORT_BOUNDS_MAX as f32);
    let depth = 0.0..=1.0;
    (width >= 0.0 && height >= 0.0)
        && (depth.contains(&near) && depth.contains(&far))
        && near <= far
        && (left >= min && top >= min)
        && (left + width <= max && top + height <= max)
}

/// Whether the rectangle (left, top, right, bottom) is not inside out.
fn scissor_valid(&[left, top, right, bottom]: &[i32; 4]) -> bool {
    right >= left && bottom >= top
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_slow_wait_says_what_its_execute_held() {
        let executed = super::Executed {
            draws_made: 7,
            dispatches_made: 3,
            draws_mesh_launch_assumed: 2,
            ..Default::default()
        };
        assert_eq!(
            executed.slow_wait_line(std::time::Duration::from_micros(110_900), 1, 4),
            "a GPU wait of 110 ms: its execute made 7 draws, 3 dispatches and 2 mesh draws, \
             probed 1 textures and split its list 4 times"
        );
        assert_eq!(
            executed.held_line(0, 2),
            "made 7 draws, 3 dispatches and 2 mesh draws, probed 0 textures and split its list 2 \
             times"
        );
    }

    use super::super::barrier::{tests::record, ALL_SUBRESOURCES};
    use super::super::copy::Copied;
    use super::super::fixtures::{compute, indexed, le, mesh_pipeline};
    use super::super::resolve::dispatch_sgprs;
    use super::super::shader_view::Viewed;
    use super::super::table::named_view;
    use super::super::target::fixture::{
        depth_desc, entry, render_target_desc, texture_desc, COLOR_FORMAT, DEPTH_FORMAT,
    };
    use super::super::target::{TargetView, DSV_TEXTURE2D, DSV_TEXTURE2DARRAY, ENTRY_BYTES};
    use super::super::{
        MeshGap, Pipeline, RenderTargets, DISPATCH_GROUPS_MAX, VERTEX_BUFFER_VIEW_BYTES,
    };
    use super::*;
    use anaconda_pipeline::launch::{
        SlotMask, Source, SourceKind, StageMap, WriteSlots, WRITE_SLOTS_HEAP,
    };
    use anaconda_pipeline::root_signature::Descriptor;
    use anaconda_pipeline::TOPOLOGY_LINE;

    #[test]
    fn a_frame_packs_read_back_rows_and_refuses_short_ones() {
        // Two rows of one pixel, 8 bytes apart, the padding 0xee.
        let bytes = [1, 2, 3, 4, 0xee, 0xee, 0xee, 0xee, 5, 6, 7, 8];
        let frame = Frame::from_rows(1, 2, 8, &bytes).unwrap();
        assert_eq!(frame.rgba, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!((frame.width, frame.height), (1, 2));
        // The last row runs past the bytes.
        assert_eq!(Frame::from_rows(1, 2, 8, &bytes[..11]), None);
        // A row wider than its pitch.
        assert_eq!(Frame::from_rows(3, 1, 8, &bytes), None);
        assert_eq!(Frame::from_rows(0, 0, 0, &[]).unwrap().rgba, []);
    }

    /// [`super::replay`] from every resource in step, as one execute of a
    /// fresh replayer.
    fn replay(lists: &[&Recording], host: &mut dyn Host) -> Executed {
        super::replay(lists, host, &mut Stale::default())
    }

    /// Work whose writes are not known stales every argument in an open
    /// buffer (`ANACONDA_UNKNOWN_STALES_ARGUMENTS=1`): the old rule, which
    /// the tests written for it keep checking.
    const OLD_RULE: bool = true;

    /// [`replay`] under the old rule ([`OLD_RULE`]).
    fn replay_old(lists: &[&Recording], host: &mut dyn Host) -> Executed {
        super::replay(lists, host, &mut Stale::with_unknown_stales(OLD_RULE))
    }

    const DESCRIPTION: usize = 3;
    const TARGET: u64 = 0x100;
    const DEPTH: u64 = 0x200;
    /// The made-up resource objects the targets' views name.
    const COLOR_RESOURCE: u64 = 0x7000;
    const DEPTH_RESOURCE: u64 = 0x7100;
    const VIEWPORT: [f32; 6] = [0.5, 1.5, 64.0, 32.0, 0.0, 1.0];
    const SCISSOR: [i32; 4] = [-2, 0, 64, 32];
    const FACTOR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    const COLOUR: [f32; 4] = [0.0, 0.125, 0.5, 1.0];
    const DRAW: Command = Command::Draw {
        vertices: 3,
        instances: 1,
        start_vertex: 0,
        start_instance: 0,
    };

    fn viewports(r: &mut Recording, values: &[[f32; 6]]) -> Command {
        Command::Viewports(
            r.copy(&le(values.as_flattened(), f32::to_le_bytes))
                .unwrap(),
        )
    }

    fn scissors(r: &mut Recording, values: &[[i32; 4]]) -> Command {
        Command::Scissors(
            r.copy(&le(values.as_flattened(), i32::to_le_bytes))
                .unwrap(),
        )
    }

    /// The render target view every handle of these tests holds.
    fn color_view() -> TargetView {
        let (view, desc) = (render_target_desc(COLOR_FORMAT, 0), color_desc());
        TargetView::checked(TargetKind::RenderTarget, COLOR_RESOURCE, &view, &desc).unwrap()
    }

    fn color_desc() -> Vec<u8> {
        texture_desc(COLOR_FORMAT, 1, 1)
    }

    /// The depth view the depth handle of these tests holds.
    fn depth_view() -> TargetView {
        let view = depth_desc(DEPTH_FORMAT, DSV_TEXTURE2D, 0, 0, 0);
        let desc = texture_desc(DEPTH_FORMAT, 1, 1);
        TargetView::checked(TargetKind::Depth, DEPTH_RESOURCE, &view, &desc).unwrap()
    }

    /// The target a draw or clear carries for `handle` holding `view`.
    fn held(handle: u64, view: TargetView) -> Target {
        let desc = texture_desc(view.format, 1, 1);
        Target {
            handle,
            view,
            resource: desc.try_into().unwrap(),
            address: 0,
        }
    }

    /// The entries slot 50 copies for `count` render targets.
    fn color_entries(r: &mut Recording, count: usize) -> Span {
        let one = entry(&color_view(), &color_desc());
        r.copy(&one.repeat(count)).unwrap()
    }

    fn targets(r: &mut Recording, handles: &[u64]) -> RenderTargets {
        RenderTargets {
            count: handles.len() as u32,
            handles: Some(r.copy(&le(handles, u64::to_le_bytes)).unwrap()),
            single_range: false,
            depth: None,
            views: Some(color_entries(r, handles.len())),
            depth_view: None,
        }
    }

    /// The depth target at [`DEPTH`] with its view, and no render target.
    fn depth_only(r: &mut Recording) -> RenderTargets {
        let one = entry(&depth_view(), &texture_desc(DEPTH_FORMAT, 1, 1));
        RenderTargets {
            depth: Some(DEPTH),
            depth_view: Some(r.copy(&one).unwrap()),
            ..RenderTargets::default()
        }
    }

    fn pipeline(description: usize) -> Command {
        typed_pipeline(description, TOPOLOGY_TRIANGLE)
    }

    fn typed_pipeline(description: usize, topology_type: u32) -> Command {
        Command::Pipeline(Pipeline {
            description,
            state_carried: true,
            topology_type,
            plan_changed: None,
            mesh: false,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        })
    }

    /// A list that binds everything a draw needs, with no draw yet.
    fn bound() -> Recording {
        let mut r = Recording::new();
        r.push(Command::Topology(Topology::TriangleList));
        let command = viewports(&mut r, &[VIEWPORT]);
        r.push(command);
        let command = scissors(&mut r, &[SCISSOR]);
        r.push(command);
        let factor = r.copy(&le(&FACTOR, f32::to_le_bytes)).unwrap();
        r.push(Command::BlendFactor(factor));
        r.push(pipeline(DESCRIPTION));
        r.push(Command::GraphicsRootSignature(4));
        let one = targets(&mut r, &[TARGET]);
        r.push(Command::RenderTargets(one));
        r
    }

    /// [`bound`], then `more`, then one draw.
    fn drawn(more: impl FnOnce(&mut Recording) -> Vec<Command>) -> Recording {
        let mut r = bound();
        for command in more(&mut r) {
            r.push(command);
        }
        r.push(DRAW);
        r
    }

    fn clear(r: &mut Recording, rects: &[u8]) -> Command {
        Command::ClearRenderTarget {
            handle: TARGET,
            color: r.copy(&le(&COLOUR, f32::to_le_bytes)).unwrap(),
            rects: r.copy(rects).unwrap(),
            view: color_entries(r, 1),
        }
    }

    /// A host that logs what it is asked and answers from a script, then
    /// makes everything.
    #[derive(Default)]
    struct Fake {
        draws: Vec<Draw>,
        meshes: Vec<MeshDraw>,
        clears: Vec<Clear>,
        stencil_clears: Vec<DepthStencilClear>,
        barriers: Vec<Barrier>,
        /// Each texture it was told the title may write.
        opened: Vec<u64>,
        /// Each refused dispatch it was shown, as a host logs it.
        dispatches: Vec<String>,
        /// Each refused indirect mesh dispatch it was shown: its reason and
        /// what came before it.
        mesh_indirects: Vec<(Unresolved, Vec<Before>)>,
        /// Every call, in order: "draw", "mesh", "clear", "barrier" or
        /// "copy".
        calls: Vec<&'static str>,
        draw_answers: Vec<Result<Made, Unresolved>>,
        clear_answers: Vec<Result<(), Unresolved>>,
        barrier_answers: Vec<Result<(), Unresolved>>,
        /// Each dispatch that decoded whole.
        computes: Vec<ComputeDispatch<'static>>,
        /// The launch map it fills a dispatch's SGPRs by, making it when
        /// they fill; with none it makes no dispatch, as no host yet does.
        dispatch_map: Option<StageMap>,
        /// What the entry of each dispatch it makes assumes.
        made_dispatch: MadeDispatch,
        /// The counts its title memory holds, by address.
        held: BTreeMap<u64, [u32; 3]>,
        /// Each argument read: its address, and whether after the work.
        reads: Vec<(u64, bool)>,
        /// Whether each dispatch it made since its last wait stopped, in
        /// order: what its next wait reads.
        unwaited: Vec<bool>,
        /// Whether each dispatch it makes stops, in order; past its end,
        /// none does.
        stop_answers: Vec<bool>,
        /// Whether it waits before each argument it reads, as after a draw
        /// whose vertices may have stored there.
        stored: bool,
        /// Dispatches it made.
        made_dispatches: usize,
        /// Each indirect dispatch shown refused for its argument.
        indirect_refusals: Vec<(Option<u64>, Unresolved)>,
        /// Each indirect dispatch shown with a count of 0.
        empties: Vec<(u64, IndirectKind)>,
        /// Each indirect mesh dispatch shown with an x not 0.
        mesh_reads: Vec<MeshRead>,
        /// The descriptions of `mesh_logged`, as the d3d12 replayer keeps
        /// them.
        mesh_slots: FirstMeshIndirects,
        /// The command index of each refused indirect mesh dispatch it
        /// would log.
        mesh_logged: Vec<usize>,
        /// Each draw it was shown refused before it was asked, as a host
        /// logs it.
        refused_draws: Vec<String>,
        /// Each buffer it was shown left stale, with the program and
        /// reason that left it so.
        staled: Vec<(u64, Option<usize>, StaledBy)>,
        /// Each writer of unknown writes shown as staling every open
        /// buffer.
        every_open: Vec<(Option<usize>, Unresolved)>,
        /// Each mesh arguments buffer shown refused stale, with its first
        /// staler.
        mesh_stale: Vec<(u64, Option<Staler>)>,
        /// Each compute arguments buffer shown refused stale, with its
        /// first staler.
        compute_stale: Vec<(u64, Option<Staler>)>,
        /// The mesh pipeline description each of `mesh_stale` was shown.
        mesh_stale_descriptions: Vec<Option<usize>>,
        /// What it refuses a dispatch for with no `dispatch_map`:
        /// [`Unresolved::Compute`] when `None`.
        dispatch_refused: Option<Unresolved>,
        /// Each query begun (`None`) or ended, whole or not, in order.
        queries: Vec<(Query, Option<bool>)>,
        /// How many results of each resolve it knows.
        known_results: u64,
        /// Each texture copy it was asked for.
        copies: Vec<TextureCopy>,
        /// What it refuses each texture copy for, if anything.
        copy_refused: Option<Unresolved>,
        /// Each refused texture copy it was shown.
        refused_copies: Vec<(TextureCopy, Unresolved)>,
    }

    impl Host for Fake {
        fn begin_query(&mut self, query: Query) {
            self.queries.push((query, None));
        }

        fn end_query(&mut self, query: Query, whole: bool) {
            self.queries.push((query, Some(whole)));
        }

        fn resolve_queries(&mut self, resolve: &Resolve) -> u64 {
            u64::from(resolve.count) - self.known_results
        }

        fn copy_texture(&mut self, copy: &TextureCopy) -> Result<(), Unresolved> {
            self.calls.push("copy");
            self.copies.push(*copy);
            self.copy_refused.map_or(Ok(()), Err)
        }

        fn refused_copy(&mut self, copy: &TextureCopy, why: Unresolved) {
            self.refused_copies.push((*copy, why));
        }

        fn draw(&mut self, draw: &Draw) -> Result<Made, Unresolved> {
            self.calls.push("draw");
            self.draws.push(draw.clone());
            let next = self.draws.len() - 1;
            let made = Ok(Made::default());
            self.draw_answers.get(next).copied().unwrap_or(made)
        }

        fn mesh(&mut self, mesh: &MeshDraw) -> Result<Made, Unresolved> {
            self.calls.push("mesh");
            self.meshes.push(mesh.clone());
            Ok(Made {
                mesh_launch_assumed: true,
                ..Made::default()
            })
        }

        fn clear(&mut self, clear: &Clear) -> Result<(), Unresolved> {
            self.calls.push("clear");
            self.clears.push(*clear);
            let next = self.clears.len() - 1;
            self.clear_answers.get(next).copied().unwrap_or(Ok(()))
        }

        fn dispatch(&mut self, dispatch: &ComputeDispatch<'_>) -> Result<MadeDispatch, Unresolved> {
            // Kept past the recording it borrows from: test memory only.
            let tables_read = Box::leak(dispatch.tables_read.to_vec().into_boxed_slice());
            self.computes.push(ComputeDispatch {
                tables_read,
                ..dispatch.clone()
            });
            let made = match &self.dispatch_map {
                Some(map) => dispatch_sgprs(map, dispatch).map(|_| self.made_dispatch),
                None => Err(self.dispatch_refused.unwrap_or(Unresolved::Compute)),
            };
            if made.is_ok() {
                let stops = self.stop_answers.get(self.made_dispatches);
                self.unwaited.push(stops.copied().unwrap_or(false));
                self.made_dispatches += 1;
            }
            made
        }

        fn read_argument(&mut self, at: u64, after_work: bool) -> Result<ArgumentRead, Unresolved> {
            self.reads.push((at, after_work));
            let waited = self.stored || after_work && !self.unwaited.is_empty();
            let stopped = if waited {
                std::mem::take(&mut self.unwaited)
            } else {
                Vec::new()
            };
            Ok(ArgumentRead {
                counts: self.held.get(&at).copied(),
                waited,
                stopped,
            })
        }

        fn refused_indirect(&mut self, at: Option<u64>, why: Unresolved) {
            self.indirect_refusals.push((at, why));
        }

        fn indirect_stale(
            &mut self,
            kind: IndirectKind,
            buffer: u64,
            staler: Option<Staler>,
            description: Option<usize>,
        ) {
            match kind {
                IndirectKind::Mesh => {
                    self.mesh_stale.push((buffer, staler));
                    self.mesh_stale_descriptions.push(description);
                }
                IndirectKind::Compute => self.compute_stale.push((buffer, staler)),
            }
        }

        fn empty_indirect(&mut self, at: u64, kind: IndirectKind) {
            self.empties.push((at, kind));
        }

        fn mesh_read(&mut self, read: &MeshRead) {
            self.mesh_reads.push(*read);
        }

        fn clear_depth_stencil(&mut self, clear: &DepthStencilClear) -> Result<(), Unresolved> {
            self.calls.push("stencil clear");
            self.stencil_clears.push(*clear);
            Ok(())
        }

        fn barrier(&mut self, barrier: &Barrier) -> Result<(), Unresolved> {
            self.calls.push("barrier");
            self.barriers.push(*barrier);
            let next = self.barriers.len() - 1;
            self.barrier_answers.get(next).copied().unwrap_or(Ok(()))
        }

        fn opened_unordered(&mut self, resource: u64) {
            self.opened.push(resource);
        }

        fn refused_dispatch(&mut self, dispatch: &Dispatch) {
            self.dispatches.push(dispatch.to_string());
        }

        fn refused_mesh_indirect(&mut self, mesh: &MeshIndirectRefused) {
            self.mesh_indirects.push((mesh.why, mesh.before()));
            if self.mesh_slots.take(mesh.description, 1) {
                self.mesh_logged.push(mesh.at);
            }
        }

        fn refused_draw(&mut self, draw: &DrawRefused) {
            self.refused_draws.push(draw.to_string());
        }

        fn staled(&mut self, buffer: u64, program: Option<usize>, by: StaledBy) {
            self.staled.push((buffer, program, by));
        }

        fn staled_every_open(&mut self, program: Option<usize>, why: Unresolved) {
            self.every_open.push((program, why));
        }
    }

    /// The one reason the single draw of `r` was refused for, and that the
    /// host was never asked.
    fn refusal(r: &Recording) -> Unresolved {
        let mut host = Fake::default();
        let executed = replay(&[r], &mut host);
        assert!(host.draws.is_empty(), "a refused draw reached the host");
        assert_eq!(executed.draws_made, 0);
        assert_eq!(executed.draws_refused.total(), 1, "{executed:?}");
        *Unresolved::ALL
            .iter()
            .find(|&&why| executed.draws_refused.of(why) == 1)
            .unwrap()
    }

    const fn query(index: u32) -> Query {
        Query {
            heap: 0x9000,
            index,
        }
    }

    const QUERIES: [Query; 2] = [query(0), query(1)];

    /// Whether each query of a list of `commands`, of which command `mark`
    /// is a call not recorded, is ended whole, in order, when the host
    /// answers its draws with `answers`.
    fn ended(
        commands: &[Command],
        mark: Option<usize>,
        answers: Vec<Result<Made, Unresolved>>,
    ) -> Vec<(Query, bool)> {
        let mut r = bound();
        for (n, &command) in commands.iter().enumerate() {
            if mark == Some(n) {
                r.mark(UNSERVED);
            } else {
                r.push(command);
            }
        }
        // A second list, whose draws are in none of them.
        let other = drawn(|_| Vec::new());
        let mut host = Fake {
            draw_answers: answers,
            ..Fake::default()
        };
        replay(&[&r, &other], &mut host);
        let ends = host.queries.iter();
        ends.filter_map(|&(q, whole)| Some((q, whole?))).collect()
    }

    #[test]
    fn a_query_is_whole_when_each_of_its_draws_was_made() {
        let [q, p] = QUERIES;
        let (begin, end) = (Command::BeginQuery(q), Command::EndQuery(q));
        let one = [begin, DRAW, end];
        assert_eq!(ended(&one, None, vec![]), [(q, true)]);
        assert_eq!(ended(&[begin, end], None, vec![]), [(q, true)]);
        let refused = Err(Unresolved::Pipeline);
        assert_eq!(ended(&one, None, vec![refused]), [(q, false)]);
        // A draw refused before the begin or after the end is not its.
        let around = [DRAW, begin, DRAW, end, DRAW];
        let made = Ok(Made::default());
        assert_eq!(
            ended(&around, None, vec![refused, made, refused]),
            [(q, true)]
        );
        // Overlapping: only the one open at the refused draw.
        let both = [
            begin,
            DRAW,
            Command::BeginQuery(p),
            DRAW,
            Command::EndQuery(p),
            end,
        ];
        assert_eq!(
            ended(&both, None, vec![refused]),
            [(p, true), (q, false)],
            "{both:?}"
        );
    }

    #[test]
    fn a_query_over_a_count_that_may_be_old_is_not_whole() {
        let [q, _] = QUERIES;
        // Whether a query over one mesh dispatch that reads `counts`, in a
        // buffer `writer` marked, is ended whole after the list `before`.
        let whole = |before: &Recording, writer, counts| {
            let mut asked = mesh_bound();
            asked.push(Command::BeginQuery(q));
            push_indirect(&mut asked, Some(writer));
            asked.push(Command::EndQuery(q));
            let mut host = Fake {
                dispatch_map: Some(stage_map(&[])),
                ..holding(counts)
            };
            let executed = replay(&[before, &asked], &mut host);
            assert_eq!(executed.draws_refused.total(), 0);
            host.queries[1].1.unwrap()
        };
        let (none, some) = ([0, 1, 1], [6, 1, 1]);
        // The 0 a made dispatch wrote is the title's.
        let written = written_then_read();
        assert!(whole(&written, Writer::Barrier, none));
        // One in a buffer no barrier marked is only assumed the CPU's.
        assert!(!whole(&written, Writer::Cpu, none));
        assert!(whole(&written, Writer::Cpu, some), "its groups are drawn");
        // Work whose writes are not known ran while the buffer was open.
        let past = marked_while_open(MESH_BUFFER);
        assert!(!whole(&past, Writer::Barrier, none));
        assert!(!whole(&past, Writer::Unseen, some), "its view not seen");
        // A refused dispatch wrote part of the buffer.
        let partial = writer(ComputeForm::GroupShared, ProgramWrites::Partly);
        let (mut partly, dispatch) = mesh_written_through(partial);
        let read = super::super::table::TableRead::naming(0, 0xabc0, Some(vec![MESH_BUFFER]));
        partly.set_dispatch_tables(vec![(dispatch, vec![read])]);
        assert!(!whole(&partly, Writer::Barrier, none));
    }

    #[test]
    fn a_query_is_not_whole_past_a_mark_or_without_both_its_ends() {
        let [q, _] = QUERIES;
        let (begin, end) = (Command::BeginQuery(q), Command::EndQuery(q));
        // The call not recorded may have been a draw in it.
        assert_eq!(ended(&[begin, DRAW, end], Some(1), vec![]), [(q, false)]);
        assert_eq!(ended(&[begin, end, DRAW], Some(2), vec![]), [(q, true)]);
        assert_eq!(ended(&[DRAW, end], None, vec![]), [(q, false)]);
        // Begun again, and never ended: each ended before the next begin
        // or the next list.
        assert_eq!(ended(&[begin, DRAW, begin, end], None, vec![]), {
            [(q, false), (q, true)]
        });
        let mut r = bound();
        r.push(begin);
        let mut host = Fake::default();
        replay(&[&r, &drawn(|_| vec![begin, end])], &mut host);
        let want = [None, Some(false), None, Some(true)].map(|end| (q, end));
        assert_eq!(host.queries, want);
    }

    #[test]
    fn resolved_results_are_counted_and_none_is_known_after_a_host_failure() {
        let mut r = Recording::new();
        // Also after a mark: a resolve reads no bound state.
        r.mark(UNSERVED);
        let resolve = |count| {
            Command::ResolveQueries(Resolve {
                first: QUERIES[0],
                count,
                buffer: 0x1000,
                at: 0x2000,
            })
        };
        r.push(resolve(3));
        r.push(resolve(2));
        let counts = |e: Executed| (e.query_results, e.query_results_unknown);
        let mut host = Fake {
            known_results: 1,
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(counts(executed), (5, 3));
        assert_eq!(counts(executed.host_failed()), (5, 5));
        assert_eq!(counts(refuse_all(&[&r])), (5, 5));
    }

    /// A list slot no handler serves.
    const UNSERVED: usize = 36;

    /// The resource the barrier tests name: the render target's, so a
    /// refused record holds back the draws and clears on it.
    const RESOURCE: u64 = COLOR_RESOURCE;

    /// A barrier command of one record per layout pair, on [`RESOURCE`].
    fn barrier(r: &mut Recording, layouts: &[[u32; 2]]) -> Command {
        let bytes: Vec<u8> = layouts
            .iter()
            .flat_map(|&layout| record(RESOURCE, layout))
            .collect();
        Command::Barrier(r.copy(&bytes).unwrap())
    }

    /// A host barrier on the one subresource of [`RESOURCE`].
    fn on_all(kind: HostBarrier) -> Barrier {
        Barrier {
            resource: RESOURCE,
            parts: Parts::all(PartCounts::new([1; 3]).unwrap()),
            kind,
        }
    }

    fn transition(before: u32, after: u32) -> Barrier {
        on_all(HostBarrier::Transition { before, after })
    }

    /// The mips, slices and planes of [`RESOURCE`] as a texture of two mips.
    const TWO_MIPS: [u32; 3] = [2, 1, 1];

    /// The bytes of a record of `range` of `resource`, a texture of `counts`
    /// mips, slices and planes.
    fn record_of(resource: u64, counts: [u32; 3], range: [u32; 6], layout: [u32; 2]) -> Vec<u8> {
        let whole = TextureBarrier::of_record(&record(resource, layout)).unwrap();
        let counts = PartCounts::new(counts);
        let of = TextureBarrier {
            range,
            counts,
            ..whole
        };
        of.to_record().to_vec()
    }

    /// The bytes of a record of one of the two mips of [`RESOURCE`].
    fn mip(mip: u32, layout: [u32; 2]) -> Vec<u8> {
        record_of(RESOURCE, TWO_MIPS, [mip, 1, 0, 1, 0, 1], layout)
    }

    /// The bytes of a record of both mips of [`RESOURCE`].
    fn both(layout: [u32; 2]) -> Vec<u8> {
        record_of(RESOURCE, TWO_MIPS, ALL_SUBRESOURCES, layout)
    }

    /// What `kind` is of on the host, for a record of `first` and `count`
    /// mips of the two of [`RESOURCE`].
    fn on_mips(first: u32, count: u32, kind: HostBarrier) -> Barrier {
        let counts = PartCounts::new(TWO_MIPS).unwrap();
        Barrier {
            resource: RESOURCE,
            parts: Parts::of(counts, [first, 0, 0], [count, 1, 1]).unwrap(),
            kind,
        }
    }

    /// A list that draws to one of the `mips` mips of [`RESOURCE`], then
    /// clears it.
    fn work_on(mip: u32, mips: u16) -> Recording {
        let (view, desc) = (
            render_target_desc(COLOR_FORMAT, mip),
            texture_desc(COLOR_FORMAT, 1, mips),
        );
        let view = TargetView::checked(TargetKind::RenderTarget, RESOURCE, &view, &desc).unwrap();
        let mut r = bound();
        let entry = r.copy(&entry(&view, &desc)).unwrap();
        let bind = RenderTargets {
            views: Some(entry),
            ..targets(&mut r, &[TARGET])
        };
        r.push(Command::RenderTargets(bind));
        r.push(DRAW);
        let Command::ClearRenderTarget {
            handle,
            color,
            rects,
            ..
        } = clear(&mut r, &[])
        else {
            unreachable!("`clear` makes one");
        };
        r.push(Command::ClearRenderTarget {
            handle,
            color,
            rects,
            view: entry,
        });
        r
    }

    /// Whether the draw and the clear of [`work_on`] each of the two mips
    /// are made while `stale` stands.
    fn work_made(stale: &mut Stale) -> [bool; 2] {
        [0, 1].map(|mip| {
            let done = super::replay(&[&work_on(mip, 2)], &mut Fake::default(), stale);
            let made = done.draws_made;
            assert_eq!(done.clears_made, made);
            assert_eq!(done.draws_refused.of(Unresolved::Barrier), 1 - made);
            assert_eq!(done.clears_refused.of(Unresolved::Barrier), 1 - made);
            made == 1
        })
    }

    /// Each out-of-step subresource of [`RESOURCE`] by its number, with the
    /// layout it was left in.
    fn left_parts(stale: &Stale) -> Vec<(u32, u32)> {
        let left = stale.left.iter();
        left.map(|(&(resource, number), left)| {
            assert_eq!(resource, RESOURCE);
            (number, left.layout)
        })
        .collect()
    }

    #[test]
    fn a_barrier_from_undefined_brings_a_stale_resource_back() {
        const UNDEFINED: u32 = u32::MAX;
        let mut stale = Stale::default();
        // 0x1f has no host state: the resource is left out of step.
        let mut r = bound();
        let unknown = barrier(&mut r, &[[2, 0x1f]]);
        r.push(unknown);
        let mut host = Fake::default();
        super::replay(&[&r], &mut host, &mut stale);
        assert!(!stale.in_step());
        // Run 153's form, undefined to render target: applied from wherever
        // the host holds it, and the draw after it is made.
        let mut r = bound();
        let discard = barrier(&mut r, &[[UNDEFINED, 2]]);
        r.push(discard);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(stale.in_step());
        assert_eq!(executed.draws_made, 1);
        assert_eq!(host.barriers, [on_all(HostBarrier::Discard { after: 0x4 })]);
    }

    #[test]
    fn a_record_to_undefined_asks_the_host_nothing_and_leaves_its_resource_as_it_was() {
        const UNDEFINED: u32 = u32::MAX;
        // In step, the whole resource and a part of it: still in step, and
        // the next record, from undefined, is applied.
        let discard = HostBarrier::Discard { after: 0x4 };
        for (records, applied) in [
            (
                [[2, UNDEFINED], [UNDEFINED, 2]].map(both),
                on_mips(0, 2, discard),
            ),
            (
                [[2, UNDEFINED], [UNDEFINED, 2]].map(|layout| mip(1, layout)),
                on_mips(1, 1, discard),
            ),
        ] {
            let mut host = Fake::default();
            let mut stale = Stale::default();
            let executed = replay_records(&records, &mut host, &mut stale);
            assert_eq!(executed.barriers_refused.total(), 0);
            assert_eq!(executed.barriers_made, 2);
            assert_eq!(host.barriers, [applied]);
            assert!(stale.in_step());
            assert_eq!(work_made(&mut stale), [true; 2]);
        }
        // Out of step: it stays so, with the layout first left, and the
        // work on it stays refused.
        let mut stale = out_of_step_by_unordered_access();
        let mut r = bound();
        let gone = barrier(&mut r, &[[3, UNDEFINED]]);
        r.push(gone);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(host.calls.is_empty(), "{:?}", host.calls);
        assert_eq!(executed.barriers_refused.total(), 0);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
    }

    /// Replays one barrier command for each of `records`.
    fn replay_records(records: &[Vec<u8>], host: &mut Fake, stale: &mut Stale) -> Executed {
        let mut r = bound();
        for bytes in records {
            let barrier = r.copy(bytes).unwrap();
            r.push(Command::Barrier(barrier));
        }
        super::replay(&[&r], host, stale)
    }

    #[test]
    fn a_refused_record_from_undefined_leaves_the_layout_held_before_undefined() {
        const UNDEFINED: u32 = u32::MAX;
        let mut host = Fake::default();
        let mut stale = Stale::default();
        let whole = |layout| record(RESOURCE, layout);
        // Layout 5, then undefined, then a refused record: the host never
        // left 5.
        let records = [whole([5, UNDEFINED]), whole([UNDEFINED, 0x1f])];
        replay_records(&records, &mut host, &mut stale);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 5)]);
        // Back to 5, the host moves it from wherever it holds it.
        replay_records(&[whole([0x1f, 5])], &mut host, &mut stale);
        assert!(stale.in_step());
        assert_eq!(
            host.barriers,
            [on_all(HostBarrier::Discard { after: 0x20 })]
        );
        // An applied record, or a release, ends it: the layout left is then
        // the refused record's own.
        for released in [false, true] {
            replay_records(&[whole([5, UNDEFINED])], &mut host, &mut stale);
            if released {
                stale.released(RESOURCE, 0);
            } else {
                replay_records(&[whole([UNDEFINED, 2])], &mut host, &mut stale);
            }
            replay_records(&[whole([2, 0x1f])], &mut host, &mut stale);
            assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
            stale.released(RESOURCE, 0);
        }
    }

    #[test]
    fn the_host_is_told_of_every_record_into_unordered_access() {
        let whole = |layout| record(RESOURCE, layout);
        let told = |records: &[Vec<u8>], host: Fake, mut stale: Stale| {
            let mut host = host;
            replay_records(records, &mut host, &mut stale);
            host.opened
        };
        let in_step = Stale::default;
        // Applied, a write's barrier, a part, and refused by the host.
        for record in [whole([2, 3]), whole([3, 3]), mip(1, [6, 3])] {
            assert_eq!(told(&[record], Fake::default(), in_step()), [RESOURCE]);
        }
        let refuses = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..Fake::default()
        };
        assert_eq!(told(&[whole([2, 3])], refuses, in_step()), [RESOURCE]);
        // Out of step, and with every resource lost.
        let out = out_of_step_by_unordered_access();
        assert_eq!(told(&[mip(1, [6, 3])], Fake::default(), out), [RESOURCE]);
        let lost = Stale {
            lost: true,
            ..Stale::default()
        };
        assert_eq!(told(&[whole([2, 3])], Fake::default(), lost), [RESOURCE]);
        // Out of it, and to any other layout, it is not.
        let others = [whole([3, 6]), whole([6, 2]), mip(1, [2, u32::MAX])];
        assert_eq!(told(&others, Fake::default(), in_step()), []);
    }

    #[test]
    fn a_released_resource_is_back_in_step() {
        let mut stale = Stale::default();
        let mut r = bound();
        let unknown = barrier(&mut r, &[[2, 0x1f]]);
        r.push(unknown);
        super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert!(!stale.in_step());
        // Another resource's release leaves it out of step.
        stale.released(RESOURCE + 0x40, 0x9000);
        assert!(!stale.in_step());
        stale.released(RESOURCE, 0x9000);
        assert!(stale.in_step());
    }

    #[test]
    fn barriers_reach_the_host_in_command_order() {
        let mut r = bound();
        let before = barrier(&mut r, &[[6, 2]]);
        r.push(before);
        r.push(DRAW);
        let after = barrier(&mut r, &[[2, 6], [3, 3]]);
        r.push(after);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.calls, ["barrier", "draw", "barrier", "barrier"]);
        assert_eq!(
            host.barriers,
            [
                transition(0xc0, 0x4),
                transition(0x4, 0xc0),
                on_all(HostBarrier::Unordered),
            ],
            "two records, in record order"
        );
        assert_eq!((executed.barriers_made, executed.draws_made), (3, 1));
        assert_eq!(executed.barriers_refused, Tally::default());
    }

    #[test]
    fn a_refused_barrier_refuses_the_work_after_it_until_back_in_step() {
        let mut r = bound();
        let whole = clear(&mut r, &[]);
        r.push(whole);
        r.push(DRAW);
        // An unmapped layout: the second record; the first is applied and
        // the host resource is left in render target.
        let unmapped = barrier(&mut r, &[[6, 2], [2, 0x1f]]);
        r.push(unmapped);
        r.push(DRAW);
        r.push(indexed(0, 0));
        r.push(whole);
        // A draw that does not decode keeps its own reason.
        r.push(Command::NoPipeline);
        r.push(DRAW);
        // The refusal outlasts the list.
        let other = drawn(|_| Vec::new());
        let mut host = Fake::default();
        let mut stale = Stale::default();
        let executed = super::replay(&[&r, &other], &mut host, &mut stale);
        assert_eq!(executed.barriers_made, 1);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!(executed.barriers_refused.total(), 1);
        assert_eq!(executed.draws_made, 1, "the one before");
        assert_eq!(executed.clears_made, 1);
        // The indexed draw has no index buffer: refused for it, decoded
        // before the barrier is checked.
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 2);
        assert_eq!(executed.draws_refused.of(Unresolved::IndexBuffer), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::State), 1);
        assert_eq!(executed.clears_refused.of(Unresolved::Barrier), 1);
        assert_eq!(host.calls, ["clear", "draw", "barrier"]);
        assert!(!stale.in_step());

        // The next execute: a record on the stale resource that does not
        // bring it back, to a layout with no host state, is refused
        // without reaching the host, and so is the work after it.
        let mut r = bound();
        let onward = barrier(&mut r, &[[6, 0x1f]]);
        r.push(onward);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(host.calls.is_empty(), "{:?}", host.calls);
        assert_eq!(executed.barriers_refused.of(Unresolved::Barrier), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert!(!stale.in_step());

        // One that moves the title's resource back to where it was left is
        // applied from the host's state, and the work after it is made.
        let mut r = bound();
        r.push(DRAW);
        let back = barrier(&mut r, &[[6, 2]]);
        r.push(back);
        r.push(DRAW);
        let again = barrier(&mut r, &[[2, 6]]);
        r.push(again);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(stale.in_step());
        assert_eq!(executed.barriers_refused.total(), 0);
        assert_eq!(executed.barriers_from_host_state, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert_eq!(executed.draws_made, 1);
        let from_held = on_all(HostBarrier::Discard { after: 0x4 });
        assert_eq!(host.barriers, [from_held, transition(0x4, 0xc0)]);
        assert_eq!(host.calls, ["barrier", "draw", "barrier"]);

        // A barrier the host refuses leaves its resource out of step too.
        let mut r = bound();
        let applied = barrier(&mut r, &[[6, 2]]);
        r.push(applied);
        r.push(DRAW);
        let mut host = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.barriers_refused.of(Unresolved::Resource), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert!(host.draws.is_empty());
    }

    /// A [`Stale`] that holds [`RESOURCE`] out of step: its record into
    /// unordered access was refused by the host, which left it in render
    /// target.
    fn out_of_step_by_unordered_access() -> Stale {
        let mut stale = Stale::default();
        let mut r = bound();
        let into = barrier(&mut r, &[[2, 3]]);
        r.push(into);
        let mut host = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..Fake::default()
        };
        super::replay(&[&r], &mut host, &mut stale);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
        stale
    }

    #[test]
    fn an_out_of_step_line_names_the_first_refused_record() {
        let mut stale = out_of_step_by_unordered_access();
        // A later refused record keeps the first one's reason and layout.
        let mut r = bound();
        let unmapped = barrier(&mut r, &[[u32::MAX, 0x1f]]);
        r.push(unmapped);
        super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert_eq!(
            stale.left_lines().collect::<Vec<_>>(),
            [format!(
                "resource {RESOURCE:#x} out of step, its host texture left in layout 0x2: a record to layout 0x3 refused Resource, range [ffffffff, 0, 0, 0, 0, 0] of 1 mips, 1 slices, 1 planes"
            )]
        );
    }

    #[test]
    fn a_whole_record_on_an_out_of_step_resource_is_applied_from_the_host_state() {
        let mut stale = out_of_step_by_unordered_access();
        // The title moves it on from unordered access to shader resource,
        // then back to render target, and draws.
        let mut r = bound();
        let onward = barrier(&mut r, &[[3, 6], [6, 2]]);
        r.push(onward);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(stale.in_step());
        assert_eq!(
            host.barriers,
            [
                on_all(HostBarrier::Discard { after: 0xc0 }),
                transition(0xc0, 0x4),
            ],
            "the first from the host's state, the next as recorded"
        );
        assert_eq!(executed.barriers_made, 2);
        assert_eq!(executed.barriers_from_host_state, 1);
        assert_eq!(executed.draws_made, 1);
        // A host failure takes the count back with the barrier.
        assert_eq!(executed.host_failed().barriers_from_host_state, 0);
    }

    #[test]
    fn a_record_from_the_host_state_the_host_refuses_leaves_its_resource_out_of_step() {
        let mut stale = out_of_step_by_unordered_access();
        let mut r = bound();
        let onward = barrier(&mut r, &[[3, 6]]);
        r.push(onward);
        r.push(DRAW);
        let mut host = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..Fake::default()
        };
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert_eq!(host.barriers.len(), 1, "asked once");
        assert_eq!(executed.barriers_refused.of(Unresolved::Resource), 1);
        assert_eq!(executed.barriers_from_host_state, 0);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
    }

    #[test]
    fn a_refused_record_from_undefined_keeps_the_layout_first_left() {
        let mut stale = out_of_step_by_unordered_access();
        // From undefined to a layout with no host state: refused, and the
        // host still holds the resource in render target.
        let mut r = bound();
        let discard = barrier(&mut r, &[[u32::MAX, 0x1f]]);
        r.push(discard);
        let executed = super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
    }

    #[test]
    fn an_unmapped_record_on_an_out_of_step_resource_is_refused_unasked() {
        let mut stale = out_of_step_by_unordered_access();
        let mut host = Fake::default();
        let unmapped = record(RESOURCE, [3, 0x1f]);
        let executed = replay_records(&[unmapped], &mut host, &mut stale);
        assert!(host.barriers.is_empty(), "{:?}", host.barriers);
        assert_eq!(executed.barriers_refused.of(Unresolved::Barrier), 1);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(RESOURCE, 2)]);
    }

    #[test]
    fn every_reason_is_listed_once_in_order() {
        for (i, why) in Unresolved::ALL.into_iter().enumerate() {
            assert_eq!(why as usize, i, "{why:?}");
        }
        let mut tally = Tally::default();
        tally.add(Unresolved::Barrier);
        tally.add(Unresolved::Barrier);
        tally.add(Unresolved::Marked);
        let reasons: Vec<_> = tally.reasons().collect();
        assert_eq!(reasons, [(Unresolved::Marked, 1), (Unresolved::Barrier, 2)]);
        let mut sum = tally;
        sum.merge(&tally);
        assert_eq!(sum.of(Unresolved::Barrier), 4);
        assert_eq!(sum.total(), 6);
    }

    #[test]
    fn a_draw_under_a_sample_mask_not_all_ones_is_refused_until_all_ones() {
        /// A synthetic mask, far from any small value another test uses.
        const MASK: u64 = 0x5a5a_0000_0000_00f0;
        let mut r = bound();
        r.push(Command::SampleMask(MASK));
        r.push(DRAW);
        let whole = clear(&mut r, &[]);
        r.push(whole);
        r.push(Command::SampleMask(crate::list::SAMPLE_MASK_ALL));
        r.push(DRAW);
        let kind = Refusal::SampleMask(MASK).kind();
        let before = STATE_REFUSED[kind].load(Ordering::Relaxed);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::State), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 0);
        assert_eq!((executed.draws_made, executed.clears_made), (1, 1));
        assert!(STATE_REFUSED[kind].load(Ordering::Relaxed) > before);
        assert_eq!(Refusal::NAMES[kind], "sample mask");
        let kept = SAMPLE_MASKS_SET.lock().unwrap().clone();
        assert!(kept.contains(&MASK) || kept.len() == SAMPLE_MASKS_KEPT);
        assert!(sample_masks_said().is_some());
        assert_eq!(masks_said(&[]), None);
        assert_eq!(
            masks_said(&[0xf0, 0]).as_deref(),
            Some("sample masks set 0xf0 0x0")
        );
        // A new list starts all ones.
        let next = drawn(|_| Vec::new());
        assert_eq!(replay(&[&next], &mut Fake::default()).draws_made, 1);
    }

    #[test]
    fn a_state_refusal_is_counted_by_its_kind() {
        let kind = Refusal::StartInstance(2).kind();
        assert_eq!(Refusal::NAMES[kind], "start instance");
        let before = STATE_REFUSED[kind].load(Ordering::Relaxed);
        assert_eq!(state_refused(Refusal::StartInstance(2)), Unresolved::State);
        assert!(STATE_REFUSED[kind].load(Ordering::Relaxed) > before);
    }

    /// A host that refuses its first barrier as `why`.
    fn refusing(why: Unresolved) -> Fake {
        Fake {
            barrier_answers: vec![Err(why)],
            ..Fake::default()
        }
    }

    #[test]
    fn a_record_on_one_mip_moves_that_mip_alone() {
        let moved = HostBarrier::Transition {
            before: 0xc0,
            after: 0x4,
        };
        // By its place, and by its subresource's number.
        let by_number = record_of(RESOURCE, TWO_MIPS, [1, 0, 0, 0, 0, 0], [6, 2]);
        for record in [mip(1, [6, 2]), by_number] {
            let (mut host, mut stale) = Default::default();
            let executed = replay_records(&[record], &mut host, &mut stale);
            assert_eq!(executed.barriers_made, 1);
            assert_eq!(executed.barriers_from_host_state, 0);
            assert_eq!(host.barriers, [on_mips(1, 1, moved)]);
            assert!(stale.in_step());
            assert_eq!(work_made(&mut stale), [true; 2]);
        }
    }

    #[test]
    fn a_refused_part_holds_back_only_work_on_it() {
        let (mut host, mut stale) = Default::default();
        let executed = replay_records(&[mip(0, [2, 0x1f])], &mut host, &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!(left_parts(&stale), [(0, 2)]);
        assert_eq!(work_made(&mut stale), [false, true]);
    }

    #[test]
    fn one_part_out_of_step_is_mended_by_its_own_next_record() {
        let mut stale = Stale::default();
        let mut host = refusing(Unresolved::Resource);
        replay_records(&[both([2, 3])], &mut host, &mut stale);
        assert_eq!(left_parts(&stale), [(0, 2), (1, 2)]);
        let mut host = Fake::default();
        let executed = replay_records(&[mip(1, [3, 6])], &mut host, &mut stale);
        let from_held = HostBarrier::Discard { after: 0xc0 };
        assert_eq!(host.barriers, [on_mips(1, 1, from_held)]);
        assert_eq!(executed.barriers_from_host_state, 1);
        assert_eq!(left_parts(&stale), [(0, 2)]);
        assert_eq!(work_made(&mut stale), [false, true]);
        // The other comes back to where the title had it: the host is asked
        // as well, as no record said that its own was there.
        let mut host = Fake::default();
        let executed = replay_records(&[mip(0, [3, 2])], &mut host, &mut stale);
        let from_held = HostBarrier::Discard { after: 0x4 };
        assert_eq!(host.barriers, [on_mips(0, 1, from_held)]);
        assert!(stale.in_step());
        assert_eq!(executed.barriers_from_host_state, 1);
    }

    #[test]
    fn a_resource_first_in_a_layout_with_no_host_state_is_moved_from_its_second_round_on() {
        let (mut host, mut stale) = Default::default();
        let whole = |layout| record(RESOURCE, layout);
        let round = [whole([0x1f, 2]), whole([2, 0x1f])];
        let executed = replay_records(&round, &mut host, &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!(executed.barriers_refused.of(Unresolved::Barrier), 1);
        // Back in 0x1f it is still out of step, so the host is asked.
        let executed = replay_records(&round[..1], &mut host, &mut stale);
        assert_eq!(executed.barriers_from_host_state, 1);
        assert_eq!(host.barriers, [on_all(HostBarrier::Discard { after: 0x4 })]);
        assert!(stale.in_step());
    }

    #[test]
    fn a_whole_record_after_parts_brings_them_all_back() {
        let (mut host, mut stale) = Default::default();
        let refused = [mip(0, [2, 0x1f]), mip(1, [6, 0x1f])];
        replay_records(&refused, &mut host, &mut stale);
        assert_eq!(left_parts(&stale), [(0, 2), (1, 6)]);
        assert!(host.barriers.is_empty());
        // One of them was left in layout 6 and the other was not: the host
        // is asked for both.
        let executed = replay_records(&[both([0x1f, 6])], &mut host, &mut stale);
        let from_held = HostBarrier::Discard { after: 0xc0 };
        assert_eq!(host.barriers, [on_mips(0, 2, from_held)]);
        assert_eq!(executed.barriers_from_host_state, 1);
        assert!(stale.in_step());
    }

    #[test]
    fn a_record_over_parts_in_and_out_of_step_asks_the_host_for_all_of_them() {
        let from_held = HostBarrier::Discard { after: 0xc0 };
        for answer in [None, Some(Unresolved::Resource), Some(Unresolved::Host)] {
            let (mut host, mut stale) = Default::default();
            replay_records(&[mip(0, [2, 0x1f])], &mut host, &mut stale);
            host.barrier_answers.extend(answer.map(Err));
            replay_records(&[both([4, 6])], &mut host, &mut stale);
            assert_eq!(host.barriers, [on_mips(0, 2, from_held)]);
            // Refused, the one that was in step is out too, where the title
            // had it; after a host failure nothing is noted.
            let left: &[_] = match answer {
                None => &[],
                Some(Unresolved::Resource) => &[(0, 2), (1, 4)],
                _ => &[(0, 2)],
            };
            assert_eq!(left_parts(&stale), left, "{answer:?}");
        }
        // A record that moves nothing leaves what was in step there.
        let (mut host, mut stale) = (refusing(Unresolved::Resource), Stale::default());
        let records = [mip(0, [2, 0x1f]), both([6, 6])];
        replay_records(&records, &mut host, &mut stale);
        assert_eq!(left_parts(&stale), [(0, 2)]);
    }

    #[test]
    fn to_undefined_is_kept_for_each_part() {
        const UNDEFINED: u32 = u32::MAX;
        let mut stale = Stale::default();
        let mut host = refusing(Unresolved::Resource);
        let records = [
            mip(0, [5, UNDEFINED]),
            mip(1, [6, UNDEFINED]),
            both([UNDEFINED, 3]),
        ];
        replay_records(&records, &mut host, &mut stale);
        assert_eq!(left_parts(&stale), [(0, 5), (1, 6)]);
    }

    #[test]
    fn a_range_past_the_texture_is_refused_and_no_part_comes_back_unasked() {
        let (mut host, mut stale) = Default::default();
        let past = |layout| record_of(RESOURCE, TWO_MIPS, [1, 2, 0, 1, 0, 1], layout);
        // One that moves nothing leaves nothing out of step.
        let executed = replay_records(&[past([6, 6])], &mut host, &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Range), 1);
        assert!(stale.in_step());
        let executed = replay_records(&[past([6, 2])], &mut host, &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Range), 1);
        assert!(host.barriers.is_empty());
        assert_eq!(work_made(&mut stale), [false; 2]);
        // Back to where the refused record said they were: where the host's
        // are is not known, so it is asked.
        replay_records(&[both([2, 6])], &mut host, &mut stale);
        let from_held = HostBarrier::Discard { after: 0xc0 };
        assert_eq!(host.barriers, [on_mips(0, 2, from_held)]);
        assert!(stale.in_step());
    }

    #[test]
    fn a_record_without_the_textures_counts_is_lost_as_one_not_recorded() {
        let (mut host, mut stale) = Default::default();
        let bare = record_of(RESOURCE, [0; 3], ALL_SUBRESOURCES, [6, 2]);
        let executed = replay_records(&[bare], &mut host, &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Payload), 1);
        assert!(stale.lost() && host.barriers.is_empty());
    }

    #[test]
    fn a_depth_clear_asks_only_the_planes_it_clears() {
        // D32_FLOAT_S8X24_UINT; its stencil is plane 1.
        const DEPTH_STENCIL: u32 = 0x14;
        let desc = texture_desc(DEPTH_STENCIL, 1, 1);
        let view = depth_desc(DEPTH_STENCIL, DSV_TEXTURE2D, 0, 0, 0);
        let view = TargetView::checked(TargetKind::Depth, DEPTH_RESOURCE, &view, &desc).unwrap();
        let made = |plane, flags| {
            let range = [0, 1, 0, 1, plane, 1];
            let refused = record_of(DEPTH_RESOURCE, [1, 1, 2], range, [4, 0x1f]);
            let mut r = bound();
            let refused = r.copy(&refused).unwrap();
            r.push(Command::Barrier(refused));
            let view = r.copy(&entry(&view, &desc)).unwrap();
            r.push(Command::ClearDepthStencil {
                handle: DEPTH,
                flags,
                depth: 0,
                stencil: 0,
                view,
            });
            r.push(Command::RenderTargets(RenderTargets {
                depth: Some(DEPTH),
                depth_view: Some(view),
                ..RenderTargets::default()
            }));
            r.push(DRAW);
            let executed = replay(&[&r], &mut Fake::default());
            assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
            executed.clears_made == 1
        };
        let (depth, stencil) = (1, 2);
        assert_eq!([0, 1].map(|plane| made(plane, depth)), [false, true]);
        assert_eq!([0, 1].map(|plane| made(plane, stencil)), [true, false]);
        assert_eq!([0, 1].map(|plane| made(plane, depth | stencil)), [false; 2]);
    }

    #[test]
    fn work_on_a_target_with_more_mips_than_any_texture_is_refused() {
        // A record's count of mips is one byte.
        for (mips, made) in [(0xff, 1), (0x100, 0)] {
            let done = replay(&[&work_on(0, mips)], &mut Fake::default());
            assert_eq!([done.draws_made, done.clears_made], [made; 2], "{mips}");
            assert_eq!(done.draws_refused.of(Unresolved::Barrier), 1 - made);
            assert_eq!(done.clears_refused.of(Unresolved::Barrier), 1 - made);
        }
    }

    #[test]
    fn a_released_resource_forgets_every_part() {
        const UNDEFINED: u32 = u32::MAX;
        let (mut host, mut stale) = Default::default();
        let other = record_of(RESOURCE + 1, TWO_MIPS, ALL_SUBRESOURCES, [2, 0x1f]);
        let records = [both([2, 0x1f]), other, mip(1, [0x1f, UNDEFINED])];
        replay_records(&records, &mut host, &mut stale);
        stale.released(RESOURCE, 0);
        assert!(stale.undefined.is_empty());
        let left: Vec<_> = stale.left.keys().copied().collect();
        assert_eq!(left, [(RESOURCE + 1, 0), (RESOURCE + 1, 1)]);
    }

    #[test]
    fn an_out_of_step_line_ends_with_the_range_words() {
        let (mut host, mut stale) = Default::default();
        let chain = |range, layout| record_of(RESOURCE, [12, 1, 1], range, layout);
        let records = [
            chain([2, 3, 0, 1, 0, 1], [2, 0x1f]),
            chain([7, 0, 0, 0, 0, 0], [6, 0x1f]),
        ];
        replay_records(&records, &mut host, &mut stale);
        assert_eq!(left_parts(&stale).len(), 4);
        let line = |left: &str, range: &str| {
            format!("resource {RESOURCE:#x} out of step, its host texture left in layout {left}: a record to layout 0x1f refused Layout, range {range} of 12 mips, 1 slices, 1 planes")
        };
        assert_eq!(
            stale.left_lines().collect::<Vec<_>>(),
            [
                line("0x2", "[2, 3, 0, 1, 0, 1]"),
                line("0x6", "[7, 0, 0, 0, 0, 0]")
            ],
            "one for all a record left"
        );
    }

    #[test]
    fn parts_left_alike_by_records_of_their_own_share_one_line() {
        // 1,024 slices, a record each. One left for another reason, by a
        // record to another layout or in another layout has its own line.
        let (mut host, mut stale) = (refusing(Unresolved::Resource), Stale::default());
        let of = |range, layout| record_of(RESOURCE, [1, 1028, 1], range, layout);
        let slice = |n, layout| of([n, 0, 0, 0, 0, 0], layout);
        let mut records = vec![slice(0, [0x1f, 3]), slice(2, [0x1f, 3])];
        records.extend((3..1027).map(|n| slice(n, [0x1f, 1])));
        records.extend([slice(1027, [6, 1]), of([0, 1, 0, 2, 0, 1], [0x1f, 3])]);
        replay_records(&records, &mut host, &mut stale);
        assert_eq!(left_parts(&stale).len(), 1028);
        // So has another texture's, left as the last of these was.
        let other = record_of(RESOURCE + 1, [1; 3], ALL_SUBRESOURCES, [6, 1]);
        replay_records(&[other], &mut host, &mut stale);
        let lines: Vec<_> = stale.left_lines().collect();
        let first = [
            "[0, 0,",
            "[0, 1, 0, 2,",
            "[2, 0,",
            "[3, 0,",
            "[403, 0,",
            "[ffffffff,",
        ];
        assert_eq!(lines.len(), first.len(), "{lines:#?}");
        for (line, first) in lines.iter().zip(first) {
            assert!(line.contains(first), "{line}");
        }
    }

    #[test]
    fn a_resource_out_of_step_holds_back_only_the_work_that_targets_it() {
        // An unmapped layout on a resource no target lies on: the draw and
        // clear on the render target are made; one with that resource as
        // its depth target is refused.
        let mut r = bound();
        let other = r.copy(&record(DEPTH_RESOURCE, [6, 0x1f])).unwrap();
        r.push(Command::Barrier(other));
        r.push(DRAW);
        let whole = clear(&mut r, &[]);
        r.push(whole);
        let depth = depth_only(&mut r);
        r.push(Command::RenderTargets(depth));
        r.push(DRAW);
        let mut stale = Stale::default();
        let executed = super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!((executed.draws_made, executed.clears_made), (1, 1));
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert_eq!(stale.left().collect::<Vec<_>>(), [(DEPTH_RESOURCE, 6)]);
    }

    #[test]
    fn a_refused_barrier_that_changes_no_layout_or_fails_the_host_leaves_nothing_stale() {
        let mut r = bound();
        let unchanged = barrier(&mut r, &[[2, 2]]);
        r.push(unchanged);
        r.push(DRAW);
        let mut stale = Stale::default();
        let executed = super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert_eq!(executed.barriers_refused.of(Unresolved::Layout), 1);
        assert_eq!(executed.draws_made, 1);
        assert!(stale.in_step());
        // After a host failure the host refuses the draws itself.
        let executed = super::replay(&[&r], &mut Refuses, &mut stale);
        assert!(stale.in_step());
        assert_eq!(executed.draws_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn a_barrier_not_recorded_puts_every_resource_out_of_step_for_good() {
        let mut r = bound();
        r.push(DRAW);
        r.mark(UNSERVED);
        r.push(Command::LostBarrier);
        let mut stale = Stale::default();
        let executed = super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert_eq!(executed.draws_made, 1, "the draw before it");
        assert!(!stale.in_step());
        let mut r = bound();
        let any = barrier(&mut r, &[[6, 2]]);
        r.push(any);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert!(host.calls.is_empty());
        assert_eq!(executed.barriers_refused.of(Unresolved::Barrier), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        // So does a span that is not whole records.
        let mut stale = Stale::default();
        let mut r = Recording::new();
        let ragged = r.copy(&[0; TEXTURE_BARRIER_BYTES + 1]).unwrap();
        r.push(Command::Barrier(ragged));
        super::replay(&[&r], &mut Fake::default(), &mut stale);
        assert!(!stale.in_step());
    }

    #[test]
    fn a_barrier_after_a_mark_is_still_applied() {
        let mut r = bound();
        r.mark(UNSERVED);
        let after = barrier(&mut r, &[[2, 6]]);
        r.push(after);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.barriers, [transition(0x4, 0xc0)]);
        assert_eq!(executed.barriers_made, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 1);
    }

    /// A copy of all of [`RESOURCE`] onto [`DEPTH_RESOURCE`], which are
    /// textures of one form here.
    fn texture_copy() -> TextureCopy {
        let of = |resource| Viewed {
            resource,
            address: resource << 8,
            desc: texture_desc(COLOR_FORMAT, 1, 1).try_into().unwrap(),
        };
        TextureCopy {
            dst: of(DEPTH_RESOURCE),
            src: of(RESOURCE),
            copied: Copied::Whole,
        }
    }

    fn push_copy(r: &mut Recording, copy: &TextureCopy) {
        let textures = TextureCopy::recorded(&copy.dst, &copy.src).unwrap();
        let textures = r.copy(&textures).unwrap();
        r.push(Command::CopyTexture {
            copied: copy.copied,
            textures,
        });
    }

    #[test]
    fn a_texture_copy_is_handed_to_the_host_in_command_order() {
        let copy = texture_copy();
        let mut r = bound();
        r.push(DRAW);
        push_copy(&mut r, &copy);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.calls, ["draw", "copy", "draw"]);
        assert_eq!(host.copies, [copy]);
        assert_eq!((executed.copies_made, executed.draws_made), (1, 2));
        assert_eq!(executed.copies_refused.total(), 0);
        assert!(host.refused_copies.is_empty());
        assert_eq!(r.texture_copies(), 1);
        // A host that failed to submit made none of them.
        let failed = executed.host_failed();
        assert_eq!(failed.copies_made, 0);
        assert_eq!(failed.copies_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn a_refused_texture_copy_is_shown_and_leaves_the_work_after_it_alone() {
        // Why the copy of a list is refused, which is marked before it or
        // not, with the resource `left` out of step and the host refusing
        // for `host`; and whether the host was asked.
        let refused = |copy: TextureCopy, mark, left: Option<u64>, host| {
            let mut r = bound();
            if mark {
                r.mark(UNSERVED);
            }
            push_copy(&mut r, &copy);
            r.push(DRAW);
            let mut stale = Stale::default();
            if let Some(left) = left {
                let mut r = Recording::new();
                let other = r.copy(&record(left, [6, 0x1f])).unwrap();
                r.push(Command::Barrier(other));
                super::replay(&[&r], &mut Fake::default(), &mut stale);
            }
            let mut host = Fake {
                copy_refused: host,
                ..Fake::default()
            };
            let executed = super::replay(&[&r], &mut host, &mut stale);
            let [(shown, why)] = host.refused_copies[..] else {
                panic!("{:?}", host.refused_copies);
            };
            assert_eq!(shown, copy);
            assert_eq!(
                (executed.copies_made, executed.copies_refused.total()),
                (0, 1)
            );
            assert_eq!(executed.copies_refused.of(why), 1);
            let later = !mark && left != Some(RESOURCE);
            assert_eq!(executed.draws_made, u64::from(later));
            (why, host.copies.len())
        };
        let copy = texture_copy();
        let part = TextureCopy {
            copied: Copied::Part,
            ..copy
        };
        let (src, dst) = (Some(copy.src.resource), Some(copy.dst.resource));
        let host = Some(Unresolved::CopySource);
        assert_eq!(
            refused(copy, false, None, host),
            (Unresolved::CopySource, 1)
        );
        assert_eq!(refused(copy, false, src, host), (Unresolved::Barrier, 0));
        assert_eq!(refused(copy, false, dst, host), (Unresolved::Barrier, 0));
        assert_eq!(refused(part, false, src, host), (Unresolved::CopyForm, 0));
        assert_eq!(refused(part, true, src, host), (Unresolved::Marked, 0));
    }

    #[test]
    fn a_texture_copy_asks_that_the_subresources_it_copies_alone_are_in_step() {
        let desc = texture_desc(COLOR_FORMAT, 1, 2).try_into().unwrap();
        let copy = texture_copy();
        let [first, second] = [copy.dst, copy.src].map(|of| Viewed { desc, ..of });
        let copy = |[dst, src]: [Viewed; 2], copied| TextureCopy { dst, src, copied };
        let ways = [[first, second], [second, first]];
        let one = |mip| Copied::One { dst: mip, src: mip };
        let mut r = Recording::new();
        // The second mip of RESOURCE, out of step.
        let left = r.copy(&mip(1, [6, 0x1f])).unwrap();
        r.push(Command::Barrier(left));
        for way in ways {
            for copied in [one(0), one(1), Copied::Whole] {
                push_copy(&mut r, &copy(way, copied));
            }
        }
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.copies, ways.map(|way| copy(way, one(0))));
        assert_eq!(executed.copies_refused.of(Unresolved::Barrier), 4);
    }

    #[test]
    fn a_texture_copy_whose_resources_are_not_whole_is_refused_as_its_payload() {
        let mut r = Recording::new();
        let textures = r.copy(&[0; 8]).unwrap();
        r.push(Command::CopyTexture {
            copied: Copied::Whole,
            textures,
        });
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.copies_refused.of(Unresolved::Payload), 1);
        assert!(host.copies.is_empty() && host.refused_copies.is_empty());
    }

    #[test]
    fn a_bad_barrier_span_or_record_is_refused_as_its_payload() {
        let mut r = Recording::new();
        let ragged = r.copy(&[0; TEXTURE_BARRIER_BYTES + 1]).unwrap();
        r.push(Command::Barrier(ragged));
        let too_many = vec![[6, 2]; TEXTURE_BARRIERS_MAX as usize + 1];
        let over = barrier(&mut r, &too_many);
        r.push(over);
        let mut flagged = record(RESOURCE, [6, 2]);
        flagged[super::super::barrier::FLAGS_AT] = 2;
        let flagged = r.copy(&flagged).unwrap();
        r.push(Command::Barrier(flagged));
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert!(host.barriers.is_empty());
        let records = 1 + TEXTURE_BARRIERS_MAX as u64 + 1 + 1;
        assert_eq!(executed.barriers_refused.of(Unresolved::Payload), records);
        // The cap itself is taken.
        let mut r = Recording::new();
        let most = barrier(&mut r, &vec![[6, 2]; TEXTURE_BARRIERS_MAX as usize]);
        r.push(most);
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.barriers_made, TEXTURE_BARRIERS_MAX as u64);
    }

    #[test]
    fn a_call_not_recorded_refuses_the_work_after_it_first() {
        // Marked before anything else the decode checks: a start vertex
        // (State) and a root view are refused for the mark.
        let mut r = Recording::new();
        r.mark(UNSERVED);
        r.push(Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        });
        r.push(Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 1,
        });
        assert_eq!(refusal(&r), Unresolved::Marked, "Marked beats State");
        // A whole draw with the mark anywhere before it.
        let mut r = bound();
        r.mark(UNSERVED);
        r.push(pipeline(DESCRIPTION));
        r.push(DRAW);
        assert_eq!(refusal(&r), Unresolved::Marked);
        // The mark lasts to the list's end: a later rebind does not lift it.
        let mut later = drawn(|r| {
            r.mark(UNSERVED);
            Vec::new()
        });
        let after = bound();
        for &command in after.commands().iter().take(1) {
            later.push(command);
        }
        later.push(DRAW);
        let whole = clear(&mut later, &[]);
        later.push(whole);
        later.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        later.push(INDIRECT);
        let mut host = Fake::default();
        let counted = || MARKED_REFUSED[UNSERVED].load(Ordering::Relaxed);
        let dispatches = || MARKED_DISPATCHES[UNSERVED].load(Ordering::Relaxed);
        let before = (counted(), dispatches());
        let executed = replay(&[&later], &mut host);
        // Other tests may count too, so only the rise is asserted.
        assert!(counted() >= before.0 + 2, "counted by the mark's slot");
        assert!(dispatches() >= before.1 + 2, "dispatches counted apart");
        assert_eq!(host.dispatches.len(), 2, "a marked dispatch is shown too");
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 2);
        assert_eq!(executed.clears_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.dispatches_refused.of(Unresolved::Marked), 2);
        assert_eq!(executed.draws_refused.total(), 2);
        assert_eq!(executed.dispatches_refused.total(), 2);
        assert!(host.draws.is_empty() && host.clears.is_empty());
    }

    #[test]
    fn a_value_write_is_neither_made_nor_refused() {
        let write = Command::WriteValue {
            address: 0x1000,
            value: 1,
        };
        let plain = drawn(|_| Vec::new());
        let written = drawn(|_| vec![write]);
        let [mut a, mut b] = [Fake::default(), Fake::default()];
        assert_eq!(replay(&[&written], &mut b), replay(&[&plain], &mut a));
        assert_eq!(b.draws.len(), 1);
    }

    #[test]
    fn a_call_not_recorded_after_the_work_leaves_it_alone() {
        let mut r = drawn(|_| Vec::new());
        let whole = clear(&mut r, &[]);
        r.push(whole);
        r.mark(UNSERVED);
        r.mark(UNSERVED + 1);
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!((executed.draws_made, executed.clears_made), (1, 1));
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 1);
        assert_eq!(host.draws.len(), 1);
        // The first mark is kept, and only for the commands after it.
        assert_eq!(r.marked_before(r.commands().len()), Some(UNSERVED));
        assert_eq!(r.marked_before(r.commands().len() - 2), None);
        // Another list is not marked, and the reset lifts the mark.
        let other = drawn(|_| Vec::new());
        assert_eq!(replay(&[&r, &other], &mut Fake::default()).draws_made, 2);
        r.clear();
        assert_eq!(r.marked_before(usize::MAX), None);
    }

    #[test]
    fn a_whole_draw_reaches_the_host_with_exact_values() {
        let odd = [f32::MIN_POSITIVE, -0.0, 3.0e-5, 1.0e3, 0.25, 0.75];
        let rect = [i32::MIN, -1, i32::MAX, 7];
        let r = drawn(|r| {
            vec![
                viewports(r, &[VIEWPORT, odd]),
                scissors(r, &[SCISSOR, rect]),
            ]
        });
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(
            host.draws,
            [Draw {
                bindings: Bindings {
                    description: DESCRIPTION,
                    root_signature: 4,
                    views: BTreeMap::new(),
                    constants: BTreeMap::new(),
                    tables: BTreeMap::new(),
                    viewports: vec![VIEWPORT, odd],
                    scissors: vec![SCISSOR, rect],
                    blend_factor: FACTOR,
                    stencil_ref: 0,
                    depth_bounds: None,
                    targets: vec![held(TARGET, color_view())],
                    depth: None,
                    view_heap: None,
                },
                plan_changed: None,
                vertex_buffers: BTreeMap::new(),
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                topology: Topology::TriangleList,
                indexed: None,
            }]
        );
        let bits = |v: &[f32; 6]| v.map(f32::to_bits);
        assert_eq!(bits(&host.draws[0].viewports[1]), bits(&odd), "bit exact");
        assert_eq!(
            executed,
            Executed {
                draws_made: 1,
                ..Executed::default()
            }
        );
    }

    #[test]
    fn each_pure_reason_is_named_and_the_first_wins() {
        // State: a start vertex, whatever else is wrong after it.
        let mut r = Recording::new();
        r.push(pipeline(DESCRIPTION));
        r.push(Command::GraphicsRootSignature(4));
        r.push(Command::RenderTargets(RenderTargets {
            depth: Some(DEPTH),
            ..RenderTargets::default()
        }));
        r.push(Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 1,
        });
        assert_eq!(refusal(&r), Unresolved::State, "State beats Unset");

        // Unset: nothing set, and a target span that names no bytes.
        let mut r = Recording::new();
        r.push(pipeline(DESCRIPTION));
        r.push(Command::GraphicsRootSignature(4));
        r.push(Command::RenderTargets(RenderTargets {
            count: 1,
            handles: Some(Span { start: 64, len: 8 }),
            single_range: false,
            depth: None,
            views: None,
            depth_view: None,
        }));
        r.push(DRAW);
        assert_eq!(refusal(&r), Unresolved::Unset, "Unset beats Payload");
        // The topology is command 0; the three payloads follow it.
        for unset in 1..4 {
            let mut r = Recording::new();
            for (i, &command) in bound().commands().iter().enumerate() {
                if i != unset {
                    r.push(command);
                }
            }
            // The spans name the other recording's bytes: never read.
            r.push(DRAW);
            assert_eq!(refusal(&r), Unresolved::Unset, "command {unset} left out");
        }

        // Payload: a ragged viewport span, and a single range of two.
        let r = drawn(|r| {
            let ragged = Span {
                start: 0,
                len: VIEWPORT_BYTES - 1,
            };
            let mut two = targets(r, &[TARGET]);
            (two.count, two.single_range) = (2, true);
            vec![Command::Viewports(ragged), Command::RenderTargets(two)]
        });
        assert_eq!(refusal(&r), Unresolved::Payload, "Payload beats Targets");
    }

    #[test]
    fn a_draw_with_no_topology_or_a_rectangle_list_is_refused_by_name() {
        // No topology set in the list, with everything else bound.
        let mut whole = bound();
        whole.commands.remove(0);
        whole.push(DRAW);
        assert_eq!(refusal(&whole), Unresolved::Topology);

        let rectangles = drawn(|_| vec![Command::Topology(Topology::RectangleList)]);
        assert_eq!(refusal(&rectangles), Unresolved::RectangleTopologyType);

        // The last topology set is the draw's, and a list inherits none.
        let back = drawn(|_| {
            vec![
                Command::Topology(Topology::RectangleList),
                Command::Topology(Topology::TriangleList),
            ]
        });
        let mut host = Fake::default();
        assert_eq!(replay(&[&back], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].topology, Topology::TriangleList);

        // A triangle strip draws under a triangle pipeline as itself, and
        // is refused under a rectangle one.
        let strip = drawn(|_| vec![Command::Topology(Topology::TriangleStrip)]);
        let mut host = Fake::default();
        assert_eq!(replay(&[&strip], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].topology, Topology::TriangleStrip);
        assert_eq!(
            topology_refusal(Topology::TriangleStrip, TOPOLOGY_RECTANGLE, 4),
            Some(Unresolved::TrianglesUnderRectangles)
        );

        // A bad payload and a single range of two are found first.
        let ragged = drawn(|_| {
            vec![
                Command::Topology(Topology::RectangleList),
                Command::BlendFactor(Span { start: 0, len: 4 }),
            ]
        });
        assert_eq!(refusal(&ragged), Unresolved::Payload);
        let range = drawn(|r| {
            let mut two = targets(r, &[TARGET]);
            (two.count, two.single_range) = (2, true);
            vec![
                Command::Topology(Topology::RectangleList),
                Command::RenderTargets(two),
            ]
        });
        assert_eq!(refusal(&range), Unresolved::Targets);
        // So is a handle span outside the arena, with no topology set.
        let far = drawn(|r| {
            let mut one = targets(r, &[TARGET]);
            one.handles = Some(Span {
                start: 1 << 20,
                len: 8,
            });
            vec![Command::NoTopology, Command::RenderTargets(one)]
        });
        assert_eq!(refusal(&far), Unresolved::Payload);
        let unset = drawn(|_| vec![Command::NoTopology]);
        assert_eq!(refusal(&unset), Unresolved::Topology);
    }

    #[test]
    fn a_triangle_list_under_a_pipeline_of_another_type_is_refused() {
        let line = drawn(|_| vec![typed_pipeline(DESCRIPTION, TOPOLOGY_LINE)]);
        assert_eq!(refusal(&line), Unresolved::TopologyType);
        // The last pipeline bound is the draw's.
        let back = drawn(|_| {
            vec![
                typed_pipeline(DESCRIPTION, TOPOLOGY_LINE),
                pipeline(DESCRIPTION),
            ]
        });
        assert_eq!(replay(&[&back], &mut Fake::default()).draws_made, 1);
    }

    #[test]
    fn a_rectangle_list_draws_as_triangles_under_a_rectangle_pipeline_only() {
        let rectangle_pipeline = typed_pipeline(DESCRIPTION, TOPOLOGY_RECTANGLE);
        let rectangles = Command::Topology(Topology::RectangleList);
        // Under a rectangle pipeline: handed on as a triangle list, the
        // vertex count the console's.
        let r = drawn(|_| vec![rectangle_pipeline, rectangles]);
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].topology, Topology::TriangleList);
        assert_eq!(host.draws[0].vertices, 3);
        // Under a triangle pipeline, and a triangle list under a
        // rectangle pipeline: each refused by name.
        let under_triangles = drawn(|_| vec![rectangles]);
        assert_eq!(refusal(&under_triangles), Unresolved::RectangleTopologyType);
        let triangles = drawn(|_| vec![rectangle_pipeline]);
        assert_eq!(refusal(&triangles), Unresolved::TrianglesUnderRectangles);
        // A count that is not whole rectangles, drawn or indexed.
        for vertices in [1, 2, 4, 5] {
            let mut r = bound();
            r.push(rectangle_pipeline);
            r.push(rectangles);
            r.push(Command::Draw {
                vertices,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            });
            assert_eq!(refusal(&r), Unresolved::RectangleVertices, "{vertices}");
        }
        for vertices in [0, 6] {
            let mut r = bound();
            r.push(rectangle_pipeline);
            r.push(rectangles);
            r.push(Command::Draw {
                vertices,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            });
            assert_eq!(replay(&[&r], &mut Fake::default()).draws_made, 1);
        }
        // Indexed: the index count is the count checked.
        let buffer = Command::IndexBuffer(Some(index_buffer(28)));
        let four = Command::DrawIndexed {
            indices: 4,
            instances: 1,
            start_index: 8,
            base_vertex: 0,
            start_instance: 0,
        };
        let r = drawn_indexed(vec![rectangle_pipeline, rectangles, buffer], four);
        assert_eq!(refusal(&r), Unresolved::RectangleVertices);
        let r = drawn_indexed(vec![rectangle_pipeline, rectangles, buffer], indexed(0, 0));
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].topology, Topology::TriangleList);
        assert_eq!(host.draws[0].vertices, 6);
        assert!(host.draws[0].indexed.is_some());
    }

    #[test]
    fn a_made_draw_whose_rectangle_culling_is_left_out_is_counted() {
        let rectangle = |rectangle_cull_ignored| {
            let Command::Pipeline(pipeline) = typed_pipeline(DESCRIPTION, TOPOLOGY_RECTANGLE)
            else {
                unreachable!("a pipeline bind")
            };
            Command::Pipeline(Pipeline {
                rectangle_cull_ignored,
                ..pipeline
            })
        };
        let rectangles = Command::Topology(Topology::RectangleList);
        let counted = |ignored| {
            let r = drawn(|_| vec![rectangle(ignored), rectangles]);
            let executed = replay(&[&r], &mut Fake::default());
            (executed.draws_made, executed.draws_rectangle_cull_assumed)
        };
        assert_eq!(counted(true), (1, 1));
        assert_eq!(counted(false), (1, 0));
        // Indexed, the same.
        let buffer = Command::IndexBuffer(Some(index_buffer(28)));
        let r = drawn_indexed(vec![rectangle(true), rectangles, buffer], indexed(0, 0));
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.draws_rectangle_cull_assumed, 1);
        // A refused draw assumes nothing.
        let r = drawn(|_| vec![rectangle(true), rectangles]);
        let mut host = Fake {
            draw_answers: vec![Err(Unresolved::Host)],
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(
            (executed.draws_made, executed.draws_rectangle_cull_assumed),
            (0, 0)
        );
    }

    #[test]
    fn the_topology_refusals_come_in_their_order() {
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        let line = typed_pipeline(DESCRIPTION, TOPOLOGY_LINE);
        // No topology set, a line pipeline and a root view: Topology.
        let mut unset = bound();
        unset.commands.remove(0);
        unset.push(line);
        unset.push(view);
        unset.push(DRAW);
        assert_eq!(refusal(&unset), Unresolved::Topology);
        // A rectangle list is named over the pipeline's type.
        let rectangles = drawn(|_| vec![line, view, Command::Topology(Topology::RectangleList)]);
        assert_eq!(refusal(&rectangles), Unresolved::RectangleTopologyType);
        // The pipeline's type is named over a root view.
        assert_eq!(
            refusal(&drawn(|_| vec![line, view])),
            Unresolved::TopologyType
        );
    }

    #[test]
    fn a_draw_with_a_root_view_bound_is_refused_by_name() {
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        assert_eq!(refusal(&drawn(|_| vec![view])), Unresolved::RootView);
        // The topology is checked first: a rectangle list is named over it.
        let rectangles = drawn(|_| vec![view, Command::Topology(Topology::RectangleList)]);
        assert_eq!(refusal(&rectangles), Unresolved::RectangleTopologyType);
        // A table bound over it, or a new root signature, unbinds it.
        let table = Command::GraphicsRootTable {
            index: 0,
            handle: 0x40,
        };
        for unbind in [table, Command::GraphicsRootSignature(5)] {
            let r = drawn(|_| vec![view, unbind]);
            assert_eq!(replay(&[&r], &mut Fake::default()).draws_made, 1);
        }
    }

    #[test]
    fn a_cbv_or_srv_root_view_decodes_and_any_other_kind_is_refused() {
        let view = |index, kind| Command::GraphicsRootView {
            index,
            address: 0x1000 * u64::from(index + 1),
            kind,
        };
        let (srv, cbv, uav) = (
            Some(Descriptor::Srv),
            Some(Descriptor::Cbv),
            Some(Descriptor::Uav),
        );
        let mut host = Fake::default();
        let r = drawn(|_| vec![view(0, srv), view(1, cbv)]);
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        let held = |index: u32, kind| RootView {
            address: 0x1000 * u64::from(index + 1),
            kind,
        };
        assert_eq!(
            host.draws[0].views,
            BTreeMap::from([(0, held(0, srv)), (1, held(1, cbv))])
        );
        assert_eq!(host.draws[0].root_signature, 4);
        // A UAV, a view of unknown kind, or either beside a readable one.
        for kinds in [vec![uav], vec![None], vec![srv, uav], vec![cbv, None]] {
            let views = kinds.iter().zip(0u32..).map(|(&k, i)| view(i, k)).collect();
            assert_eq!(
                refusal(&drawn(|_| views)),
                Unresolved::RootView,
                "{kinds:?}"
            );
        }
        // Readable views keep the decode's order: a rectangle list is still
        // named, and root constants beside them pass to the host.
        let rectangles = drawn(|_| vec![view(0, srv), Command::Topology(Topology::RectangleList)]);
        assert_eq!(refusal(&rectangles), Unresolved::RectangleTopologyType);
        let constants = drawn(|r| {
            let values = r.copy(&[0; 8]).unwrap();
            vec![
                view(0, srv),
                Command::GraphicsRootConstants { index: 1, values },
            ]
        });
        let mut host = Fake::default();
        assert_eq!(replay(&[&constants], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].constants, BTreeMap::from([(1, vec![0, 0])]));
        // A new root signature drops the view, so its draw carries none.
        let mut host = Fake::default();
        let r = drawn(|_| vec![view(0, uav), Command::GraphicsRootSignature(5)]);
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert!(host.draws[0].views.is_empty());
        assert_eq!(host.draws[0].root_signature, 5);
    }

    /// [`bound`], then `more`, then one indexed draw.
    fn drawn_indexed(more: Vec<Command>, draw: Command) -> Recording {
        let mut r = bound();
        for command in more {
            r.push(command);
        }
        r.push(draw);
        r
    }

    /// An R16 index buffer of `size` bytes.
    fn index_buffer(size: u32) -> IndexBuffer {
        IndexBuffer {
            address: 0x8000,
            size,
            format: super::super::IndexFormat::R16,
        }
    }

    #[test]
    fn a_draw_and_an_indexed_draw_carry_their_vertex_buffers() {
        let view = |address: u64, size: u32, stride: u32| {
            [
                address.to_le_bytes().as_slice(),
                &size.to_le_bytes(),
                &stride.to_le_bytes(),
            ]
            .concat()
        };
        let first = VertexBuffer {
            address: 0x1_2f2f_0000,
            size: 4080,
            stride: 24,
        };
        let second = VertexBuffer {
            address: 0x9000,
            size: 64,
            stride: 16,
        };
        let bind = |r: &mut Recording| {
            let bytes = [view(0x1_2f2f_0000, 4080, 24), view(0x9000, 64, 16)].concat();
            Command::VertexBuffers {
                start: 2,
                count: 2,
                views: Some(r.copy(&bytes).unwrap()),
            }
        };
        let expected = BTreeMap::from([(2, first), (3, second)]);
        let mut host = Fake::default();
        assert_eq!(
            replay(&[&drawn(|r| vec![bind(r)])], &mut host).draws_made,
            1
        );
        assert_eq!(host.draws[0].vertex_buffers, expected);
        let mut r = bound();
        let bound_views = bind(&mut r);
        r.push(bound_views);
        r.push(Command::IndexBuffer(Some(index_buffer(28))));
        r.push(indexed(0, 0));
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].vertex_buffers, expected);
        // A view whose bytes are not in the arena.
        let far = Command::VertexBuffers {
            start: 0,
            count: 1,
            views: Some(Span {
                start: 1 << 16,
                len: VERTEX_BUFFER_VIEW_BYTES,
            }),
        };
        assert_eq!(refusal(&drawn(|_| vec![far])), Unresolved::Payload);
    }

    #[test]
    fn each_kind_of_draw_carries_the_view_heap_bound_before_it() {
        let heaps = |view_heap| Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap,
        };
        let mesh = Command::DispatchMesh { x: 1, y: 1, z: 1 };
        let mut r = bound();
        r.push(heaps(Some(HEAP)));
        r.push(DRAW);
        r.push(Command::IndexBuffer(Some(index_buffer(28))));
        r.push(indexed(0, 0));
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        r.push(mesh);
        // A call that binds no such heap leaves none bound.
        r.push(heaps(None));
        r.push(mesh);
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 4);
        let draws: Vec<_> = host.draws.iter().map(|draw| draw.view_heap).collect();
        assert_eq!(draws, [Some(HEAP); 2]);
        assert!(host.draws[1].indexed.is_some());
        let meshes: Vec<_> = host.meshes.iter().map(|mesh| mesh.view_heap).collect();
        assert_eq!(meshes, [Some(HEAP), None]);
    }

    #[test]
    fn a_draw_from_a_start_vertex_with_instances_reaches_the_host() {
        let mut r = bound();
        r.push(Command::Draw {
            vertices: 3,
            instances: 2,
            start_vertex: 6,
            start_instance: 0,
        });
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        let draw = &host.draws[0];
        assert_eq!(
            (draw.vertices, draw.instances, draw.first_vertex),
            (3, 2, 6)
        );
    }

    #[test]
    fn an_indexed_draw_with_its_buffer_bound_reaches_the_host() {
        // The fixture draws 6 indices from index 8: 28 bytes of R16.
        let buffer = index_buffer(28);
        let r = drawn_indexed(vec![Command::IndexBuffer(Some(buffer))], indexed(0, 0));
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        let draw = &host.draws[0];
        assert_eq!(
            draw.indexed,
            Some(Indexed {
                buffer,
                start_index: 8
            })
        );
        assert_eq!((draw.vertices, draw.instances), (6, 1), "the indices");
        assert_eq!(draw.first_vertex, 0);
        // A base vertex is the fetch's first vertex; a negative one is refused.
        let based =
            |base| drawn_indexed(vec![Command::IndexBuffer(Some(buffer))], indexed(base, 0));
        let mut host = Fake::default();
        assert_eq!(replay(&[&based(5)], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].first_vertex, 5);
        assert_eq!(refusal(&based(-3)), Unresolved::State);
        // One byte short, and the last bind wins.
        let short = drawn_indexed(
            vec![Command::IndexBuffer(Some(index_buffer(27)))],
            indexed(0, 0),
        );
        assert_eq!(refusal(&short), Unresolved::IndexRange);
        let rebound = drawn_indexed(
            vec![
                Command::IndexBuffer(Some(index_buffer(27))),
                Command::IndexBuffer(Some(buffer)),
            ],
            indexed(0, 0),
        );
        assert_eq!(replay(&[&rebound], &mut Fake::default()).draws_made, 1);
        // A null view unbinds it, and a list inherits none.
        let unbound = drawn_indexed(
            vec![
                Command::IndexBuffer(Some(buffer)),
                Command::IndexBuffer(None),
            ],
            indexed(0, 0),
        );
        assert_eq!(refusal(&unbound), Unresolved::IndexBuffer);
        let first = drawn_indexed(vec![Command::IndexBuffer(Some(buffer))], indexed(0, 0));
        let second = drawn_indexed(Vec::new(), indexed(0, 0));
        let executed = replay(&[&first, &second], &mut Fake::default());
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::IndexBuffer), 1);
        // A draw of vertices needs none.
        let plain = drawn(|_| vec![Command::IndexBuffer(None)]);
        let mut host = Fake::default();
        assert_eq!(replay(&[&plain], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].indexed, None);
    }

    #[test]
    fn an_indexed_draw_is_refused_for_its_index_buffer_last() {
        let whole = drawn_indexed(Vec::new(), indexed(0, 0));
        assert_eq!(refusal(&whole), Unresolved::IndexBuffer);
        // The range is checked after the rest decodes.
        let short = Command::IndexBuffer(Some(index_buffer(2)));
        assert_eq!(
            refusal(&drawn_indexed(
                vec![short, Command::NoTopology],
                indexed(0, 0)
            )),
            Unresolved::Topology
        );
        // Every other reason is named over it, in the draw's order.
        assert_eq!(
            refusal(&drawn_indexed(Vec::new(), indexed(-1, 0))),
            Unresolved::State,
            "a base vertex"
        );
        assert_eq!(
            refusal(&drawn_indexed(Vec::new(), indexed(0, 1))),
            Unresolved::State,
            "a start instance"
        );
        let mut marked = bound();
        marked.mark(UNSERVED);
        marked.push(indexed(-1, 0));
        assert_eq!(refusal(&marked), Unresolved::Marked);
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        assert_eq!(
            refusal(&drawn_indexed(vec![view], indexed(0, 0))),
            Unresolved::RootView
        );
        assert_eq!(
            refusal(&drawn_indexed(vec![Command::NoTopology], indexed(0, 0))),
            Unresolved::Topology
        );
        let mut unset = bound();
        unset.commands.remove(1);
        unset.push(indexed(0, 0));
        assert_eq!(refusal(&unset), Unresolved::Unset);
    }

    #[test]
    fn a_draw_carries_its_root_constants_to_the_host() {
        let set = |r: &mut Recording, values: &[u32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Command::GraphicsRootConstants {
                index: 1,
                values: r.copy(&bytes).unwrap(),
            }
        };
        let constants = |r: &mut Recording| set(r, &[5, 0]);
        let mut host = Fake::default();
        let r = drawn(|r| vec![constants(r)]);
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].constants, BTreeMap::from([(1, vec![5, 0])]));
        // A span that is not whole constants is a payload refusal.
        let ragged = drawn(|r| {
            vec![Command::GraphicsRootConstants {
                index: 1,
                values: r.copy(&[1, 2, 3]).unwrap(),
            }]
        });
        assert_eq!(refusal(&ragged), Unresolved::Payload);
        // A root view is named over it.
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        assert_eq!(
            refusal(&drawn(|r| vec![constants(r), view])),
            Unresolved::RootView
        );
        // An indexed draw's index buffer is still named.
        let mut r = bound();
        let command = constants(&mut r);
        r.push(command);
        r.push(indexed(0, 0));
        assert_eq!(refusal(&r), Unresolved::IndexBuffer);
        // A table bound over it, or a new root signature, unbinds it.
        let table = Command::GraphicsRootTable {
            index: 1,
            handle: 0x40,
        };
        for unbind in [table, Command::GraphicsRootSignature(5)] {
            let r = drawn(|r| vec![constants(r), unbind]);
            let mut host = Fake::default();
            assert_eq!(replay(&[&r], &mut host).draws_made, 1);
            assert!(host.draws[0].constants.is_empty());
        }
    }

    #[test]
    fn a_dispatch_is_refused_and_counted_apart_from_draws() {
        let mut r = drawn(|_| {
            vec![
                Command::ComputeRootSignature(6),
                Command::ComputeRootTable {
                    index: 0,
                    handle: 0x40,
                },
                Command::Dispatch { x: 4, y: 4, z: 1 },
            ]
        });
        r.push(compute(2));
        let values = r.copy(&le(&[7u32, 0x10], u32::to_le_bytes)).unwrap();
        r.push(Command::ComputeRootConstants { index: 1, values });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        r.push(INDIRECT);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        // No program, then one the host does not make, then indirect.
        let reasons = [
            Unresolved::ComputeNotBound,
            Unresolved::Compute,
            Unresolved::ComputeIndirect,
        ];
        for why in reasons {
            assert_eq!(executed.dispatches_refused.of(why), 1, "{why:?}");
        }
        // Each is shown to the host with what was bound for it.
        let shown = [
            "program none, root signature 0x6, groups [4, 4, 1], tables {0: 0x40}, constants {}",
            "program 2, root signature 0x6, groups [1, 1, 1], tables {0: 0x40}, \
             constants {1: [0x7, 0x10]}",
            "program 2, root signature 0x6, indirect from 0x1000 at 0x20, tables {0: 0x40}, \
             constants {1: [0x7, 0x10]}",
        ];
        assert_eq!(host.dispatches, shown);
        assert_eq!(executed.draws_refused.of(Unresolved::State), 0);
        assert_eq!(executed.dispatches_refused.total(), 3);
        assert_eq!(executed.draws_made, 1, "the draw between them is made");
        assert_eq!(executed.draws_refused, Tally::default());
        assert_eq!(executed.clears_refused, Tally::default());
        let refused = refuse_all(&[&r]);
        assert_eq!(refused.dispatches_refused, executed.dispatches_refused);
        assert_eq!(refused.host_failed().dispatches_refused.total(), 3);
    }

    /// A bind of compute program `program` of `form`.
    fn compute_of(program: usize, form: ComputeForm) -> Command {
        Command::ComputePipeline(super::super::ComputePipeline {
            program,
            form,
            writes: ProgramWrites::Unknown,
            view_heap: false,
        })
    }

    /// A launch map of the runs `sources`, each `(first SGPR, kind)`.
    fn stage_map(sources: &[(u8, SourceKind)]) -> StageMap {
        let sources = sources.iter().map(|&(first, kind)| Source { first, kind });
        StageMap {
            user_sgprs: 16,
            sources: sources.collect(),
        }
    }

    #[test]
    fn a_dispatch_hands_the_host_its_program_root_arguments_and_groups() {
        let mut r = Recording::new();
        r.push(Command::ComputeRootSignature(6));
        r.push(compute(5));
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0x1_0000_0040,
        });
        let values = r.copy(&le(&[7u32, 0x10], u32::to_le_bytes)).unwrap();
        r.push(Command::ComputeRootConstants { index: 1, values });
        r.push(Command::Dispatch { x: 3, y: 1, z: 1 });
        let decoded = ComputeDispatch {
            program: 5,
            root_signature: Some(6),
            tables: BTreeMap::from([(0, 0x1_0000_0040)]),
            constants: BTreeMap::from([(1, vec![7, 0x10])]),
            groups: [3, 1, 1],
            tables_read: &[],
            view_heap: None,
        };
        // A host that makes none refuses it as `Compute`, and is shown it.
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.computes, std::slice::from_ref(&decoded));
        assert_eq!(executed.dispatches_made, 0);
        assert_eq!(executed.dispatches_refused.of(Unresolved::Compute), 1);
        assert_eq!(host.dispatches.len(), 1);
        // One that makes it counts it made and shows nothing.
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.computes, [decoded]);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(executed.dispatches_refused, Tally::default());
        assert!(host.dispatches.is_empty());
        let failed = executed.host_failed();
        assert_eq!(failed.dispatches_made, 0);
        assert_eq!(failed.dispatches_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn a_dispatch_hands_the_host_the_tables_read_for_it_and_no_other() {
        use super::super::table::{TableRead, WriteTargets};
        let mut r = Recording::new();
        r.push(compute(5));
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0x40,
        });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        r.push(Command::Dispatch { x: 2, y: 1, z: 1 });
        let read = |handle| TableRead::of(0, handle, Some(&[0; 256]), &WriteTargets::new(), false);
        // Command 1 is not a dispatch: its read is no dispatch's.
        r.set_dispatch_tables(vec![(1, vec![read(0x80)]), (2, vec![read(0x40)])]);
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        let tables_read: Vec<_> = host.computes.iter().map(|c| c.tables_read).collect();
        assert_eq!(tables_read, [&[read(0x40)][..], &[]]);
    }

    #[test]
    fn a_dispatch_is_refused_for_the_first_reason_in_order() {
        // Why a list of what `build` gives, then `dispatch`, is refused by a
        // host that fills the launch SGPRs by `map`, and whether the host
        // was handed it.
        let refused =
            |build: &dyn Fn(&mut Recording) -> Vec<Command>, dispatch: Command, map: StageMap| {
                let mut r = Recording::new();
                for command in build(&mut r) {
                    r.push(command);
                }
                r.push(dispatch);
                let mut host = Fake {
                    dispatch_map: Some(map),
                    ..Fake::default()
                };
                let executed = replay(&[&r], &mut host);
                assert_eq!(executed.dispatches_made, 0);
                assert_eq!(executed.dispatches_refused.total(), 1, "{executed:?}");
                assert_eq!(host.dispatches.len(), 1, "a refused dispatch is shown");
                let why = Unresolved::ALL
                    .into_iter()
                    .find(|&why| executed.dispatches_refused.of(why) == 1)
                    .unwrap();
                (why, host.computes.len())
            };
        let direct = Command::Dispatch { x: 1, y: 1, z: 1 };
        let none = || stage_map(&[]);
        // No compute program: none bound, or unbound by another bind.
        for unbind in [
            None,
            Some(Command::NoPipeline),
            Some(Command::MeshPipeline(MeshGap::EntriesRefused)),
            Some(pipeline(DESCRIPTION)),
        ] {
            let build = |_: &mut Recording| match unbind {
                None => vec![],
                Some(unbind) => vec![compute(1), unbind],
            };
            let why = refused(&build, INDIRECT, none());
            assert_eq!(why, (Unresolved::ComputeNotBound, 0), "{unbind:?}");
        }
        // The program's form comes before the dispatch's own kind.
        let bind = |form| move |_: &mut Recording| vec![compute_of(2, form)];
        assert_eq!(
            refused(&bind(ComputeForm::Undescribed), INDIRECT, none()),
            (Unresolved::ComputeUndescribed, 0)
        );
        assert_eq!(
            refused(&bind(ComputeForm::GroupShared), INDIRECT, none()),
            (Unresolved::ComputeGroupShared, 0)
        );
        assert_eq!(
            refused(&bind(ComputeForm::Waves), INDIRECT, none()),
            (Unresolved::ComputeIndirect, 0)
        );
        // Constants the recording does not hold.
        let outside = |_: &mut Recording| {
            let values = Span { start: 0, len: 8 };
            vec![
                compute(2),
                Command::ComputeRootConstants { index: 1, values },
            ]
        };
        // More groups in all than are made, and than 32 bits count, before
        // the constants.
        let max = DISPATCH_GROUPS_MAX;
        for [x, y, z] in [[COMPUTE_GROUPS_MAX / 4 + 1, 2, 2], [1 << 15, 1 << 15, 4]] {
            let why = refused(&outside, Command::Dispatch { x, y, z }, none());
            assert_eq!(why, (Unresolved::ComputeGroups, 0), "{x} {y} {z}");
        }
        for [x, y, z] in [[COMPUTE_GROUPS_MAX / 4, 2, 2], [max, 1, 1]] {
            let why = refused(&outside, Command::Dispatch { x, y, z }, none());
            assert_eq!(why, (Unresolved::Payload, 0), "{x} {y} {z}");
        }
        assert_eq!(refused(&outside, direct, none()), (Unresolved::Payload, 0));
        // Then the host's: each launch SGPR run in SGPR order, filled from
        // the root argument its map names.
        let table = (8, SourceKind::Table { parameter: 0 });
        let constants = (
            9,
            SourceKind::Constants {
                parameter: 1,
                count: 2,
            },
        );
        let view = (11, SourceKind::View { parameter: 2 });
        let map = || stage_map(&[table, constants, view]);
        let bound = |r: &mut Recording, table: bool, constants: bool| {
            let mut commands = vec![compute(2)];
            if table {
                let handle = 0x40;
                commands.push(Command::ComputeRootTable { index: 0, handle });
            }
            if constants {
                let values = r.copy(&le(&[7u32, 0x10], u32::to_le_bytes)).unwrap();
                commands.push(Command::ComputeRootConstants { index: 1, values });
            }
            commands
        };
        let host_refused = [
            (false, false, Unresolved::RootTable),
            (true, false, Unresolved::RootConstants),
            // No root view is ever bound for a dispatch.
            (true, true, Unresolved::LaunchSgprs),
        ];
        for (table, constants, why) in host_refused {
            let build = |r: &mut Recording| bound(r, table, constants);
            assert_eq!(refused(&build, direct, map()), (why, 1));
        }
        // With no host making any, every whole dispatch is `Compute`.
        let mut r = Recording::new();
        for command in bound(&mut r, true, true) {
            r.push(command);
        }
        r.push(direct);
        let executed = refuse_all(&[&r]);
        assert_eq!(executed.dispatches_refused.of(Unresolved::Compute), 1);
    }

    #[test]
    fn a_running_count_passes_each_power_of_two_once() {
        assert!(!passed_log_mark(0, 0), "nothing counted");
        assert!(passed_log_mark(0, 1));
        assert!(passed_log_mark(1, 2));
        assert!(!passed_log_mark(4, 7), "within one power");
        assert!(passed_log_mark(7, 8), "reaching one");
        assert!(!passed_log_mark(8, 8), "staying at one");
        assert!(passed_log_mark(3, 1 << 20), "a jump over many");
        assert!(passed_log_mark(u64::MAX >> 1, u64::MAX));
        let logged = (0..=4096_u64)
            .zip(1..=4097)
            .filter(|&(before, after)| passed_log_mark(before, after))
            .count();
        assert_eq!(logged, 13, "1, 2, 4 ... 4096");
    }

    #[test]
    fn a_running_count_past_the_late_step_passes_each_multiple_of_it() {
        let step = LATE_LOG_STEP;
        assert!(!passed_log_mark(step, 2 * step - 1), "within one step");
        assert!(passed_log_mark(2 * step - 1, 2 * step), "a power");
        assert!(passed_log_mark(3 * step - 1, 3 * step), "not a power");
        assert!(!passed_log_mark(3 * step, 3 * step + 1));
        assert!(passed_log_mark(step + 1, 5 * step), "a jump over many");
        let logged = (step..=10 * step)
            .step_by(1000)
            .zip((step + 1000..).step_by(1000))
            .filter(|&(before, after)| passed_log_mark(before, after))
            .count();
        assert_eq!(logged, 9, "2 ... 10 times the step, none twice");
    }

    #[test]
    fn the_compute_reasons_follow_compute_in_their_refusal_order() {
        let at = |why| Unresolved::ALL.iter().position(|&w| w == why).unwrap();
        let order = [
            Unresolved::Compute,
            Unresolved::ComputeNotBound,
            Unresolved::ComputeUndescribed,
            Unresolved::ComputeGroupShared,
            Unresolved::ComputeIndirect,
            Unresolved::ComputeIndirectGpuWritten,
            Unresolved::ComputeIndirectStale,
            Unresolved::ComputeIndirectRange,
            Unresolved::ComputeGroups,
            Unresolved::ComputeStoreReadOnly,
            Unresolved::ComputeDescriptor,
        ];
        let places: Vec<_> = order.into_iter().map(at).collect();
        let first = places[0];
        assert_eq!(places, (first..first + order.len()).collect::<Vec<_>>());
    }

    #[test]
    fn a_draw_after_a_compute_bind_is_refused_for_no_pipeline() {
        let r = drawn(|_| vec![compute(1)]);
        assert_eq!(refusal(&r), Unresolved::State);
    }

    #[test]
    fn constants_outside_the_arena_are_shown_unread() {
        let mut r = Recording::new();
        let values = Span { start: 0, len: 8 };
        r.push(Command::ComputeRootConstants { index: 3, values });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        assert_eq!(
            host.dispatches,
            ["program none, root signature none, groups [1, 1, 1], tables {}, constants {3: unread}"]
        );
    }

    #[test]
    fn a_dispatch_shows_the_tables_the_execute_read_for_it() {
        let mut r = Recording::new();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        r.push(Command::Dispatch { x: 2, y: 1, z: 1 });
        let unread = super::super::table::TableRead {
            index: 1,
            handle: 0xabc0,
            descriptors: None,
            unknown_slots: SlotMask::ALL,
            slot_writes: Vec::new(),
            unserved_slots: Vec::new(),
        };
        r.set_dispatch_tables(vec![(1, vec![unread])]);
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        let base = "program none, root signature none, groups";
        assert_eq!(
            host.dispatches,
            [
                format!("{base} [1, 1, 1], tables {{}}, constants {{}}"),
                format!(
                    "{base} [2, 1, 1], tables {{}}, constants {{}}, \
                     tables read at the execute {{1 at 0xabc0: unread}}"
                ),
            ]
        );
    }

    #[test]
    fn each_program_logs_its_first_dispatches_of_each_reason_only() {
        let mut first = FirstDispatches::default();
        let mut r = Recording::new();
        r.push(compute(4));
        let bound = Bound::fold(r.commands());
        let none = Bound::default();
        let dispatch = |bound| Dispatch {
            groups: Groups::Direct([1, 1, 1]),
            bound,
            why: Unresolved::Compute,
            recording: &r,
            index: 0,
        };
        for _ in 0..DISPATCHES_LOGGED_EACH {
            assert!(first.take(&dispatch(&bound)));
        }
        assert!(!first.take(&dispatch(&bound)), "past the cap");
        assert!(!first.take(&dispatch(&bound)), "and stays past it");
        assert!(first.take(&dispatch(&none)), "another program has its own");
        // As many of the next reason, however late.
        let later = Dispatch {
            why: Unresolved::Memory,
            ..dispatch(&bound)
        };
        for _ in 0..DISPATCHES_LOGGED_EACH {
            assert!(first.take(&later));
        }
        assert!(!first.take(&later), "past its cap too");
        assert!(!first.take(&dispatch(&bound)), "no more of the first");
    }

    #[test]
    fn mesh_work_is_refused_by_name_and_counted_with_the_draws() {
        let mesh_indirect = Command::DispatchMeshIndirect {
            arguments: 0x1000,
            offset: 0x40,
            buffer: 0xd659c4000,
        };
        let mesh = Command::DispatchMesh { x: 40, y: 1, z: 1 };
        let mut r = drawn(|_| {
            vec![
                Command::MeshPipeline(MeshGap::EntriesRefused),
                mesh,
                mesh_indirect,
                DRAW,
            ]
        });
        // A graphics bind after the mesh one: its draw is made again.
        r.push(pipeline(DESCRIPTION));
        r.push(DRAW);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshUndescribed), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirect), 1);
        assert_eq!(
            executed
                .mesh_indirect_pipelines
                .of(Unresolved::MeshUndescribed),
            1,
            "the count refusal hides the pipeline's"
        );
        assert_eq!(
            executed.draws_refused.of(Unresolved::MeshPipeline),
            2,
            "the draws while the mesh pipeline is bound"
        );
        assert_eq!(executed.draws_made, 1, "the draw after the graphics bind");
        assert_eq!(executed.dispatches_refused.total(), 0);
        assert_eq!(r.work(), 5);
        // After a mark, mesh dispatches are refused for the mark, as draws.
        let mut marked = Recording::new();
        marked.mark(129);
        marked.push(mesh);
        let executed = replay(&[&marked], &mut Fake::default());
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.mesh_direct_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.mesh_indirect_refused.total(), 0);
    }

    /// An indirect draw on an argument buffer at offset 0x30.
    fn draw_indirect(indexed: bool) -> Command {
        Command::DrawIndirect {
            arguments: 0x1000,
            offset: 0x30,
            indexed,
        }
    }

    #[test]
    fn an_indirect_draw_is_refused_by_name_whatever_is_bound() {
        let why = Unresolved::DrawIndirect;
        for command in [false, true].map(draw_indirect) {
            // Nothing bound, a draw's whole state, a mesh pipeline.
            for mut r in [Recording::new(), bound(), mesh_bound()] {
                r.push(command);
                assert_eq!(refusal(&r), why, "{command:?}");
                assert_eq!(r.work(), 1, "a reset before an execute drops it");
                let refused = refuse_all(&[&r]);
                assert_eq!(refused.draws_refused.of(why), 1);
                assert_eq!(refused.draws_refused.total(), 1);
            }
        }
    }

    #[test]
    fn an_indirect_draw_after_a_mark_is_counted_by_the_marks_slot() {
        /// A slot no other test marks at.
        const SLOT: usize = 202;
        let mut r = bound();
        r.mark(SLOT);
        r.push(draw_indirect(true));
        let counted = || MARKED_REFUSED[SLOT].load(Ordering::Relaxed);
        let before = counted();
        assert_eq!(refusal(&r), Unresolved::Marked);
        assert_eq!(counted(), before + 1);
    }

    #[test]
    fn work_after_several_marks_is_counted_at_each_ones_slot_once() {
        // Slots no other test marks at.
        let [first, second, after] = [203, 204, 205];
        let mut r = bound();
        r.mark(first);
        r.push(DRAW);
        r.mark(second);
        r.mark(first);
        r.push(DRAW);
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_copy(&mut r, &texture_copy());
        let counted = || {
            let all = [&MARKED_REFUSED, &MARKED_MESH[0], &MARKED_DISPATCHES];
            let at = [first, second, after];
            (all.into_iter().chain([&MARKED_COPIES]))
                .map(|counts| at.map(|s: usize| counts[s].load(Ordering::Relaxed)))
                .collect::<Vec<_>>()
        };
        assert_eq!(counted(), [[0; 3]; 4]);
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 3);
        assert_eq!(counted(), [[3, 2, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]]);
        // An indirect dispatch is counted as a direct one, and a mark after
        // the work is not counted.
        r.push(Command::DispatchIndirect {
            arguments: 0,
            offset: 0,
        });
        r.mark(after);
        replay(&[&r], &mut Fake::default());
        assert_eq!(counted(), [[6, 4, 0], [2, 2, 0], [3, 3, 0], [2, 2, 0]]);
    }

    #[test]
    fn a_draw_refused_before_the_host_is_shown_with_its_targets() {
        let shown = |r: &Recording, mut host: Fake| {
            replay(&[r], &mut host);
            host.refused_draws
        };
        let colour =
            format!("targets [0x7000 format {COLOR_FORMAT} 64x64 mip 0 slices 0+1], depth none");
        let said = |rest: &str| format!("description 3: a draw refused before the host: {rest}");
        const DRAWN: &str =
            "Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 }";
        // Made, and refused by the host, which names it itself.
        let whole = drawn(|_| Vec::new());
        assert!(shown(&whole, Fake::default()).is_empty());
        let refuses = Fake {
            draw_answers: vec![Err(Unresolved::PipelineCompiling)],
            ..Fake::default()
        };
        assert!(shown(&whole, refuses).is_empty());
        // After marks, each named, and not for the gap it has as well.
        let mut marked = bound();
        marked.push(Command::SampleMask(0xffff));
        marked.mark(UNSERVED);
        marked.mark(UNSERVED + 1);
        marked.push(DRAW);
        marked.mark(UNSERVED + 2);
        assert_eq!(
            shown(&marked, Fake::default()),
            [said(&format!(
                "Marked, {colour}, {DRAWN}, after unrecorded calls at list slots [36, 37]"
            ))]
        );
        // A target out of step, a target and a depth target with no view.
        let mut r = bound();
        let part = r.copy(&record(COLOR_RESOURCE, [4, 0x1f])).unwrap();
        r.push(Command::Barrier(part));
        r.push(DRAW);
        let indexed = Command::DrawIndexed {
            indices: 6,
            instances: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 1,
        };
        r.push(indexed);
        let no_view = RenderTargets {
            views: None,
            depth: Some(DEPTH),
            ..targets(&mut r, &[TARGET])
        };
        r.push(Command::RenderTargets(no_view));
        r.push(DRAW);
        r.push(draw_indirect(false));
        assert_eq!(
            shown(&r, Fake::default()),
            [
                said(&format!("Barrier, {colour}, {DRAWN}")),
                said(&format!(
                    "State (start instance 1, not 0), {colour}, {indexed:?}"
                )),
                said(&format!(
                    "TargetView, targets [no view], depth no view, {DRAWN}"
                )),
                said(&format!(
                    "DrawIndirect, targets [no view], depth no view, {:?}",
                    draw_indirect(false)
                )),
            ]
        );
        // For its state, each with the gap its own decode found.
        let based = Command::DrawIndexed {
            indices: 6,
            instances: 1,
            start_index: 0,
            base_vertex: -3,
            start_instance: 0,
        };
        let instanced = Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 2,
        };
        let mut r = bound();
        r.push(based);
        r.push(instanced);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        r.push(Command::SampleMask(0xffff));
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        assert_eq!(
            shown(&r, Fake::default()),
            [
                said(&format!(
                    "State (base vertex -3, below 0), {colour}, {based:?}"
                )),
                said(&format!(
                    "State (start instance 2, not 0), {colour}, {instanced:?}"
                )),
                said(&format!(
                    "State (sample mask 0xffff, not all ones), {colour}, \
                     DispatchMesh {{ x: 2, y: 1, z: 1 }}"
                )),
            ]
        );
        // A mesh draw by its decode, for its count, and a draw under its
        // pipeline; one of no count draws nothing and is not refused.
        let mut r = mesh_bound();
        r.push(Command::DispatchMesh { x: 2, y: 2, z: 1 });
        r.push(DRAW);
        push_indirect(&mut r, None);
        assert_eq!(
            shown(&r, Fake::default()),
            [
                said(&format!(
                    "MeshGroups, {colour}, DispatchMesh {{ x: 2, y: 2, z: 1 }}"
                )),
                said(&format!("MeshPipeline, {colour}, {DRAWN}")),
                said(&format!(
                    "MeshIndirect, {colour}, mesh groups at 0xd659c4040"
                )),
            ]
        );
        let mut r = mesh_bound();
        push_indirect(&mut r, Some(Writer::Cpu));
        assert!(shown(&r, holding([0, 1, 1])).is_empty());
        // With no pipeline described.
        let mut r = Recording::new();
        r.push(DRAW);
        assert_eq!(
            shown(&r, Fake::default()),
            [format!(
                "no description: a draw refused before the host: State (no pipeline \
                 is bound), targets [], depth none, {DRAWN}"
            )]
        );
    }

    #[test]
    fn a_refused_draw_is_logged_once_for_each_reason_and_few_sets_of_targets() {
        let mut first = FirstDraws::default();
        // `colour` is the first target's resource and mip, none when it has
        // no view, and `depth` the slice of the depth target bound, none when
        // that has no view.
        type Part = Option<(u64, u32)>;
        let mut take = |description, why, colour: Part, depth: Option<Option<u32>>| {
            let mut r = Recording::new();
            r.push(pipeline(description));
            let views = colour.map(|(resource, mip)| {
                let view = TargetView {
                    resource,
                    mip,
                    ..color_view()
                };
                let desc = texture_desc(COLOR_FORMAT, 1, 2);
                r.copy(&entry(&view, &desc)).unwrap()
            });
            let depth_view = depth.flatten().map(|first_slice| {
                let view = TargetView {
                    dimension: DSV_TEXTURE2DARRAY,
                    first_slice,
                    ..depth_view()
                };
                let desc = texture_desc(DEPTH_FORMAT, 2, 1);
                r.copy(&entry(&view, &desc)).unwrap()
            });
            let bound = RenderTargets {
                views,
                depth: depth.map(|_| DEPTH),
                depth_view,
                ..targets(&mut r, &[TARGET])
            };
            r.push(Command::RenderTargets(bound));
            r.push(DRAW);
            first.take(&DrawRefused {
                bound: &Bound::fold(r.commands()),
                why,
                recording: &r,
                index: r.commands().len() - 1,
            })
        };
        let marked = Unresolved::Marked;
        assert!(take(3, marked, Some((0x1000, 0)), None));
        assert!(!take(3, marked, Some((0x1000, 0)), None), "the same again");
        assert!(
            take(3, Unresolved::Barrier, Some((0x1000, 0)), None),
            "reason"
        );
        assert!(take(4, marked, Some((0x1000, 0)), None), "description");
        assert!(
            take(3, marked, Some((0x1000, 0)), Some(Some(0))),
            "a depth target"
        );
        assert!(
            take(3, marked, Some((0x1000, 0)), Some(None)),
            "with no view"
        );
        assert!(take(3, marked, None, None), "a target with no view");
        assert!(!take(3, marked, None, None), "past the sets");
        assert!(!take(3, marked, Some((0x2000, 0)), None), "past the sets");
        assert!(
            take(4, marked, Some((0x2000, 0)), None),
            "another's are its own"
        );
        assert!(take(4, marked, None, None));
        assert!(!take(4, marked, None, None), "the same again");
        assert!(take(5, marked, Some((0x1000, 0)), Some(Some(0))));
        assert!(take(5, marked, Some((0x1000, 1)), Some(Some(0))), "a mip");
        assert!(take(5, marked, Some((0x1000, 1)), Some(Some(1))), "a slice");
    }

    #[test]
    fn a_run_logs_refused_draws_up_to_its_cap() {
        let r = Recording::new();
        let mut first = FirstDraws::default();
        let taken = (0..=DRAWS_LOGGED).filter(|&description| {
            first.take(&DrawRefused {
                bound: &Bound::fold(&[pipeline(description)]),
                why: Unresolved::Marked,
                recording: &r,
                index: 0,
            })
        });
        assert_eq!(taken.count(), DRAWS_LOGGED);
    }

    /// What a replay left: its counts but for the draws' refusals, the
    /// host's calls, the buffers it was shown left stale and the writers
    /// shown as staling every open one, and what is out of step or stale.
    type Left = (
        Executed,
        Vec<&'static str>,
        Vec<(u64, Option<usize>, StaledBy)>,
        Vec<(Option<usize>, Unresolved)>,
        Stale,
    );

    /// The draws' refusals and what was left of a list that puts its depth
    /// target out of step, opens an argument's buffer, holds what `between`
    /// pushes, and then draws, clears, dispatches and reads the argument.
    fn left_after(between: impl FnOnce(&mut Recording)) -> (Tally, Left) {
        let mut r = bound();
        let refused = r.copy(&record(DEPTH_RESOURCE, [4, 0x1f])).unwrap();
        r.push(Command::Barrier(refused));
        push_buffer_barrier(&mut r, &[access(COMPUTE_BUFFER, 0, 0x10)]);
        between(&mut r);
        r.push(DRAW);
        let whole = clear(&mut r, &[]);
        r.push(whole);
        r.push(compute(2));
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_compute_indirect(&mut r, Writer::Barrier);
        let mut host = making([3, 1, 1]);
        // The old rule, under which an unknown writer refuses the read.
        let mut stale = Stale::with_unknown_stales(OLD_RULE);
        let mut executed = super::replay(&[&r], &mut host, &mut stale);
        let refused = std::mem::take(&mut executed.draws_refused);
        let left = (executed, host.calls, host.staled, host.every_open, stale);
        (refused, left)
    }

    #[test]
    fn a_refused_indirect_draw_leaves_what_a_refused_direct_draw_leaves() {
        // A start instance is refused for its state.
        let direct = Command::Draw {
            vertices: 3,
            instances: 1,
            start_vertex: 0,
            start_instance: 1,
        };
        let (refused, direct) = left_after(|r| r.push(direct));
        assert_eq!((refused.total(), refused.of(Unresolved::State)), (1, 1));
        let executed = &direct.0;
        assert_eq!((executed.draws_made, executed.clears_made), (1, 1));
        assert_eq!(executed.dispatches_made, 2, "the count is read fresh");
        assert!(!direct.4.in_step(), "the depth target, as before the draw");
        for command in [false, true].map(draw_indirect) {
            let (refused, indirect) = left_after(|r| r.push(command));
            let named = refused.of(Unresolved::DrawIndirect);
            assert_eq!((refused.total(), named), (1, 1), "{command:?}");
            assert_eq!(indirect, direct, "{command:?}");
        }
        // The mark it left before: nothing after it is made, and every
        // open buffer is stale.
        let (refused, marked) = left_after(|r| r.mark(UNSERVED));
        assert_eq!(refused.of(Unresolved::Marked), 1);
        let executed = &marked.0;
        assert_eq!((executed.draws_made, executed.clears_made), (0, 0));
        assert_eq!(executed.dispatches_refused.of(Unresolved::Marked), 2);
        assert_eq!(marked.3[0], (None, Unresolved::Marked));
    }

    #[test]
    fn the_totals_line_says_indirect_empties_by_kind() {
        assert_eq!(
            indirect_empty_said(5, 2),
            "; indirect empty: mesh 2, compute 3"
        );
        assert_eq!(
            indirect_empty_said(0, 0),
            "; indirect empty: mesh 0, compute 0"
        );
    }

    #[test]
    fn mesh_refusals_are_counted_apart_from_other_draws_and_by_kind() {
        let mut r = mesh_bound();
        // Groups in y: refused by the direct dispatch's rule.
        r.push(Command::DispatchMesh { x: 1, y: 2, z: 1 });
        r.push(DRAW);
        push_indirect(&mut r, None);
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.draws_refused.total(), 3, "{executed:?}");
        assert_eq!(executed.draws_refused.of(Unresolved::MeshPipeline), 1);
        let direct = executed.mesh_direct_refused;
        assert_eq!((direct.total(), direct.of(Unresolved::MeshGroups)), (1, 1));
        let indirect = executed.mesh_indirect_refused;
        assert_eq!(
            (indirect.total(), indirect.of(Unresolved::MeshIndirect)),
            (1, 1)
        );
        // A marked indirect one is the indirect kind's.
        let mut marked = Recording::new();
        marked.mark(129);
        marked.push(MESH_INDIRECT);
        let executed = replay(&[&marked], &mut Fake::default());
        assert_eq!(executed.mesh_indirect_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.mesh_direct_refused.total(), 0);
    }

    #[test]
    fn a_mesh_dispatch_under_a_sample_mask_not_all_ones_is_refused_until_all_ones() {
        let mut r = mesh_bound();
        r.push(Command::SampleMask(0xf0));
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        r.push(Command::SampleMask(crate::list::SAMPLE_MASK_ALL));
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        let executed = replay(&[&r], &mut holding([3, 1, 1]));
        assert_eq!(executed.mesh_direct_refused.of(Unresolved::State), 1);
        assert_eq!(executed.draws_made, 1, "{executed:?}");
    }

    #[test]
    fn a_marked_mesh_dispatch_is_counted_by_the_marks_slot_and_its_kind() {
        /// A slot no other test marks at.
        const SLOT: usize = 201;
        let mut r = mesh_bound();
        r.mark(SLOT);
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        r.push(MESH_INDIRECT);
        let counted = |indirect: usize| MARKED_MESH[indirect][SLOT].load(Ordering::Relaxed);
        let before = [counted(0), counted(1)];
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.mesh_direct_refused.of(Unresolved::Marked), 2);
        assert_eq!(executed.mesh_indirect_refused.of(Unresolved::Marked), 1);
        assert_eq!([counted(0), counted(1)], [before[0] + 2, before[1] + 1]);
    }

    #[test]
    fn made_mesh_draws_a_host_failure_refuses_are_counted_by_kind() {
        let mut r = mesh_bound();
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        push_indirect(&mut r, Some(Writer::Cpu));
        let executed = replay(&[&r], &mut holding([3, 1, 1]));
        assert_eq!(executed.draws_made, 2, "{executed:?}");
        assert_eq!(executed.mesh_direct_refused.total(), 0);
        let failed = executed.host_failed();
        assert_eq!(failed.mesh_direct_refused.of(Unresolved::Host), 1);
        assert_eq!(failed.mesh_indirect_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn only_mesh_counts_with_an_x_are_shown_read_with_their_outcome() {
        let shown = |counts: [u32; 3], writer: Option<Writer>| {
            let mut r = mesh_bound();
            push_indirect(&mut r, writer);
            let mut host = holding(counts);
            replay(&[&r], &mut host);
            host.mesh_reads
        };
        let read = |counts, outcome| MeshRead {
            at: MESH_AT,
            counts,
            after_work: false,
            description: Some(DESCRIPTION),
            outcome,
        };
        let cpu = Some(Writer::Cpu);
        assert!(shown([0, 1, 1], cpu).is_empty(), "a cleared count");
        assert!(shown([0, 0, 0], cpu).is_empty());
        assert!(shown([4, 1, 1], None).is_empty(), "not read");
        assert_eq!(shown([4, 1, 1], cpu), [read([4, 1, 1], Ok(true))]);
        assert_eq!(shown([4, 0, 1], cpu), [read([4, 0, 1], Ok(false))]);
        let past = [DISPATCH_GROUPS_MAX + 1, 1, 1];
        let refused = Err(Unresolved::MeshIndirectRange);
        assert_eq!(shown(past, cpu), [read(past, refused)]);
        let groups = Err(Unresolved::MeshGroups);
        assert_eq!(shown([4, 2, 1], cpu), [read([4, 2, 1], groups)]);
    }

    #[test]
    fn a_mesh_read_says_where_what_under_which_description_and_what_became_of_it() {
        let read = MeshRead {
            at: 0x1040,
            counts: [4, 1, 1],
            after_work: false,
            description: Some(7),
            outcome: Ok(true),
        };
        assert_eq!(
            read.to_string(),
            "indirect mesh read at 0x1040: counts [4, 1, 1], description 7, made"
        );
        let after_work = MeshRead {
            after_work: true,
            ..read
        };
        assert_eq!(
            after_work.to_string(),
            "indirect mesh read at 0x1040 after GPU work: counts [4, 1, 1], description 7, made"
        );
        let none = MeshRead {
            description: None,
            outcome: Ok(false),
            ..read
        };
        assert!(none
            .to_string()
            .ends_with("no mesh pipeline, nothing to draw"));
        let refused = MeshRead {
            outcome: Err(Unresolved::Barrier),
            ..read
        };
        assert!(
            refused.to_string().ends_with("refused: Barrier"),
            "{refused}"
        );
    }

    #[test]
    fn a_mesh_dispatch_under_a_described_mesh_pipeline_reaches_the_host() {
        let mesh = Command::DispatchMesh { x: 130, y: 1, z: 1 };
        // No topology: a mesh draw has none of its own.
        let mut r = bound();
        r.commands.remove(0);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        r.push(mesh);
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(
            executed,
            Executed {
                draws_made: 1,
                draws_mesh_launch_assumed: 1,
                ..Executed::default()
            }
        );
        assert_eq!(host.calls, ["mesh"]);
        let made = &host.meshes[0];
        assert_eq!(made.groups, 130);
        assert_eq!(made.description, DESCRIPTION);
        assert_eq!(made.root_signature, 4);
        assert_eq!(made.viewports, [VIEWPORT]);
        assert_eq!(made.scissors, [SCISSOR]);
        assert_eq!(made.blend_factor, FACTOR);
        assert_eq!(made.targets, [held(TARGET, color_view())]);
        // A host failure counts it refused for Host, as a draw.
        assert_eq!(executed.host_failed().draws_refused.of(Unresolved::Host), 1);
        assert_eq!(executed.host_failed().draws_mesh_launch_assumed, 0);
    }

    #[test]
    fn a_mesh_dispatch_is_refused_by_name_in_its_order() {
        let mesh = |x, y, z| Command::DispatchMesh { x, y, z };
        let described = mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE);
        let refused = |more: Vec<Command>| {
            let mut r = bound();
            for command in more {
                r.push(command);
            }
            let mut host = Fake::default();
            let executed = replay(&[&r], &mut host);
            assert!(
                host.meshes.is_empty(),
                "a refused mesh draw reached the host"
            );
            assert_eq!(executed.draws_refused.total(), 1, "{executed:?}");
            Unresolved::ALL
                .into_iter()
                .find(|&why| executed.draws_refused.of(why) == 1)
                .unwrap()
        };
        // Under a graphics pipeline, or none at all.
        assert_eq!(refused(vec![mesh(4, 1, 1)]), Unresolved::MeshNotBound);
        assert_eq!(
            refused(vec![Command::NoPipeline, mesh(4, 1, 1)]),
            Unresolved::MeshNotBound
        );
        // A mesh pipeline with no description, over its groups, by why.
        assert_eq!(
            refused(vec![
                Command::MeshPipeline(MeshGap::EntriesRefused),
                mesh(4, 2, 1)
            ]),
            Unresolved::MeshUndescribed
        );
        assert_eq!(
            refused(vec![
                Command::MeshPipeline(MeshGap::NoPixelShader),
                mesh(4, 2, 1)
            ]),
            Unresolved::MeshNoPixel
        );
        // Groups in y or z, over the state.
        for (y, z) in [(2, 1), (1, 2)] {
            let uncarried = Command::Pipeline(Pipeline {
                description: DESCRIPTION,
                state_carried: false,
                topology_type: TOPOLOGY_TRIANGLE,
                plan_changed: None,
                mesh: true,
                depth_unnamed: false,
                rectangle_cull_ignored: false,
            });
            assert_eq!(
                refused(vec![uncarried, mesh(4, y, z)]),
                Unresolved::MeshGroups
            );
        }
        // The bound state's reasons, as a draw's.
        let uncarried = Command::Pipeline(Pipeline {
            description: DESCRIPTION,
            state_carried: false,
            topology_type: TOPOLOGY_TRIANGLE,
            plan_changed: None,
            mesh: true,
            depth_unnamed: false,
            rectangle_cull_ignored: false,
        });
        assert_eq!(refused(vec![uncarried, mesh(4, 1, 1)]), Unresolved::State);
        // A pipeline whose topology type is not the triangle, over a root
        // view the root signature did not type.
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        let lines = mesh_pipeline(DESCRIPTION, TOPOLOGY_LINE);
        assert_eq!(
            refused(vec![lines, view, mesh(4, 1, 1)]),
            Unresolved::TopologyType
        );
        assert_eq!(
            refused(vec![described, view, mesh(4, 1, 1)]),
            Unresolved::RootView
        );
        // A draw call under a described mesh pipeline is still refused.
        let r = drawn(|_| vec![described]);
        assert_eq!(refusal(&r), Unresolved::MeshPipeline);
    }

    #[test]
    fn a_mesh_draw_on_an_out_of_step_target_is_refused() {
        let mut r = bound();
        let command = barrier(&mut r, &[[6, 2]]);
        r.push(command);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        r.push(Command::DispatchMesh { x: 1, y: 1, z: 1 });
        let mut host = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert!(host.meshes.is_empty());
    }

    /// An indirect mesh dispatch on an argument buffer at offset 0x40.
    const MESH_INDIRECT: Command = Command::DispatchMeshIndirect {
        arguments: 0x1000,
        offset: 0x40,
        buffer: 0xd659c4000,
    };

    /// [`MESH_INDIRECT`]'s argument buffer and where its counts lie.
    const MESH_BUFFER: u64 = 0xd659c4000;
    const MESH_AT: u64 = MESH_BUFFER + 0x40;

    /// Pushes [`MESH_INDIRECT`] on `r` with its argument at [`MESH_AT`]
    /// in a buffer `writer` marked, `None` when the queue found none.
    fn push_indirect(r: &mut Recording, writer: Option<Writer>) {
        let index = r.commands().len();
        r.push(MESH_INDIRECT);
        let found = writer.map(|writer| {
            let argument = Argument {
                at: MESH_AT,
                buffer: MESH_BUFFER,
                writer,
            };
            (index, argument)
        });
        r.set_arguments(found.into_iter().collect());
    }

    /// A host whose title memory holds `counts` at [`MESH_AT`].
    fn holding(counts: [u32; 3]) -> Fake {
        Fake {
            held: BTreeMap::from([(MESH_AT, counts)]),
            ..Fake::default()
        }
    }

    /// What became of a mesh indirect dispatch on a CPU-written argument
    /// holding `counts`: made, nothing to draw, or the reason refused.
    fn read_as(counts: [u32; 3]) -> Result<Option<u32>, Unresolved> {
        let mut r = mesh_bound();
        push_indirect(&mut r, Some(Writer::Cpu));
        let mut host = holding(counts);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(MESH_AT, false)], "read at once");
        match (executed.draws_made, executed.indirect_empty) {
            (1, 0) => Ok(Some(host.meshes[0].groups)),
            (0, 1) => Ok(None),
            _ => Err(Unresolved::ALL
                .into_iter()
                .find(|&why| executed.draws_refused.of(why) == 1)
                .unwrap()),
        }
    }

    #[test]
    fn indirect_counts_of_0_draw_nothing_and_past_the_cap_are_refused() {
        let max = DISPATCH_GROUPS_MAX;
        for empty in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, max + 1, 1]] {
            assert_eq!(read_as(empty), Ok(None), "{empty:?}, empty before range");
        }
        for past in [[max + 1, 1, 1], [1, 1, max + 1], [u32::MAX, 1, 1]] {
            assert_eq!(read_as(past), Err(Unresolved::MeshIndirectRange));
        }
        assert_eq!(read_as([max, 1, 1]), Ok(Some(max)));
        // y and z are left to the direct dispatch's rule.
        assert_eq!(read_as([3, 2, 1]), Err(Unresolved::MeshGroups));
    }

    /// A list that opens [`MESH_BUFFER`] for unordered access, dispatches
    /// once, closes it, and reads its count for a mesh dispatch.
    fn written_then_read() -> Recording {
        written_then_read_under(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE))
    }

    /// [`written_then_read`] with `bind` in place of its mesh pipeline.
    fn written_then_read_under(bind: Command) -> Recording {
        let mut r = mesh_bound();
        r.push(compute(4));
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        r.push(bind);
        push_indirect(&mut r, Some(Writer::Barrier));
        r
    }

    #[test]
    fn a_count_refused_indirect_mesh_dispatch_is_counted_again_by_its_pipeline() {
        let binds = [
            (mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE), None),
            (pipeline(DESCRIPTION), Some(Unresolved::MeshNotBound)),
            (
                Command::MeshPipeline(MeshGap::NoPixelShader),
                Some(Unresolved::MeshNoPixel),
            ),
            (
                Command::MeshPipeline(MeshGap::EntriesRefused),
                Some(Unresolved::MeshUndescribed),
            ),
        ];
        for (bind, next) in binds {
            let under = |writer| {
                let mut r = mesh_bound();
                r.push(bind);
                push_indirect(&mut r, writer);
                r
            };
            // The host makes no dispatch, so the writer leaves it stale.
            let stale = written_then_read_under(bind);
            let past = [DISPATCH_GROUPS_MAX + 1, 1, 1];
            for (r, counts, why) in [
                (under(None), [6, 1, 1], Unresolved::MeshIndirect),
                (
                    under(Some(Writer::Copy)),
                    [6, 1, 1],
                    Unresolved::MeshIndirectGpuWritten,
                ),
                (stale, [6, 1, 1], Unresolved::MeshIndirectStale),
                (
                    under(Some(Writer::Cpu)),
                    past,
                    Unresolved::MeshIndirectRange,
                ),
            ] {
                let executed = replay_old(&[&r], &mut holding(counts));
                assert_eq!(executed.draws_refused.total(), 1, "{bind:?}");
                assert_eq!(executed.draws_refused.of(why), 1, "{bind:?}");
                let pipelines = executed.mesh_indirect_pipelines;
                assert_eq!(pipelines.total(), u64::from(next.is_some()), "{bind:?}");
                if let Some(next) = next {
                    assert_eq!(pipelines.of(next), 1, "{bind:?}");
                }
                assert_eq!(
                    executed.host_failed().mesh_indirect_pipelines,
                    pipelines,
                    "kept after a host failure"
                );
            }
        }
        // One refused for a mark is not refused for its count.
        let mut marked = bound();
        marked.push(Command::MeshPipeline(MeshGap::NoPixelShader));
        marked.mark(129);
        push_indirect(&mut marked, Some(Writer::Copy));
        let executed = replay_old(&[&marked], &mut Fake::default());
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.mesh_indirect_pipelines.total(), 0);
        // One whose read the host failed is not refused for its count.
        let mut unread = mesh_bound();
        unread.push(Command::MeshPipeline(MeshGap::NoPixelShader));
        push_indirect(&mut unread, Some(Writer::Cpu));
        let executed = refuse_all(&[&unread]);
        assert_eq!(executed.draws_refused.of(Unresolved::Host), 1);
        assert_eq!(executed.mesh_indirect_pipelines.total(), 0);
    }

    #[test]
    fn the_mesh_indirect_line_names_the_mesh_gap() {
        for (gap, said) in [
            (MeshGap::NoPixelShader, "no pixel shader"),
            (MeshGap::EntriesRefused, "entries refused"),
        ] {
            let mut r = Recording::new();
            r.push(Command::MeshPipeline(gap));
            let line = MeshIndirectRefused {
                buffer: 0x1000,
                offset: 0,
                description: None,
                why: Unresolved::MeshIndirectStale,
                recording: &r,
                since: 0,
                at: 1,
            }
            .to_string();
            let named =
                format!("refused as MeshIndirectStale; a mesh pipeline not described: {said}, ");
            assert!(line.contains(&named), "{line}");
        }
    }

    #[test]
    fn a_fresh_count_is_read_after_the_work_and_waits_only_for_a_made_dispatch() {
        let r = written_then_read();
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            ..holding([6, 1, 1])
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(MESH_AT, true)]);
        assert_eq!(executed.indirect_flushes, 1);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(host.meshes[0].groups, 6);
        // Shown as read after GPU work, so apart from the CPU's counts.
        assert!(host.mesh_reads[0].after_work);
        // A second read with no dispatch made since does not wait again.
        let mut twice = written_then_read();
        push_indirect(&mut twice, None);
        let index = twice.commands().len() - 1;
        let mut found = vec![(index - 1, r.argument(index - 1).unwrap())];
        found.push((index, r.argument(index - 1).unwrap()));
        twice.set_arguments(found);
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            ..holding([6, 1, 1])
        };
        let executed = replay(&[&twice], &mut host);
        assert_eq!(host.reads, [(MESH_AT, true), (MESH_AT, true)]);
        assert_eq!(executed.indirect_flushes, 1, "one wait serves both");
        assert_eq!(executed.draws_made, 2);
        // The CPU's argument is read at once, after a made dispatch too.
        let mut cpu = written_then_read();
        let index = cpu.commands().len() - 1;
        let argument = Argument {
            writer: Writer::Cpu,
            ..cpu.argument(index).unwrap()
        };
        cpu.set_arguments(vec![(index, argument)]);
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            ..holding([6, 1, 1])
        };
        let executed = replay(&[&cpu], &mut host);
        assert_eq!(host.reads, [(MESH_AT, false)]);
        assert!(!host.mesh_reads[0].after_work);
        assert_eq!(executed.indirect_flushes, 0);
        // But once the work has run when a draw's vertices may have stored
        // it, which the host alone knows (§12.4 step 130): it is shown so,
        // and a 0 there is still taken to be the CPU's, as the draw may have
        // stored beside it alone.
        for (counts, shown, empty) in [([6, 1, 1], &[true][..], 0), ([0, 1, 1], &[], 1)] {
            let mut host = Fake {
                dispatch_map: Some(stage_map(&[])),
                stored: true,
                ..holding(counts)
            };
            let executed = replay(&[&cpu], &mut host);
            assert_eq!(host.reads, [(MESH_AT, false)]);
            let reads = host.mesh_reads.iter().map(|read| read.after_work);
            assert!(reads.eq(shown.iter().copied()), "{counts:?}");
            assert_eq!(executed.indirect_flushes, 1);
            assert_eq!(executed.mesh_indirect_empty_assumed, empty);
        }
    }

    #[test]
    fn a_count_whose_writer_stopped_is_read_then_refused_as_stale() {
        let r = written_then_read();
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            stop_answers: vec![true],
            ..holding([6, 1, 1])
        };
        let mut stale = Stale::with_unknown_stales(OLD_RULE);
        let executed = super::replay(&[&r], &mut host, &mut stale);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(host.reads, [(MESH_AT, true)], "the wait reads the stops");
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        assert_eq!(executed.draws_made, 0);
        // Shown with the stop that first left it stale: its program's
        // writes are not known.
        let stopped = StaledBy::Stopped {
            writes_unknown: true,
        };
        assert_eq!(host.mesh_stale, [(MESH_BUFFER, Some((Some(4), stopped)))]);
        // Stale for a later execute too.
        let mut later = mesh_bound();
        push_indirect(&mut later, Some(Writer::Barrier));
        let executed = super::replay(&[&later], &mut holding([6, 1, 1]), &mut stale);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        // Stops read at an execute's end reach the next execute's reads.
        let mut r = mesh_bound();
        r.push(compute(4));
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        let mut stale = Stale::with_unknown_stales(OLD_RULE);
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            ..Fake::default()
        };
        super::replay(&[&r], &mut host, &mut stale);
        stale.stops_read(&[true]);
        let executed = super::replay(&[&later], &mut holding([6, 1, 1]), &mut stale);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
    }

    #[test]
    fn a_mesh_dispatch_refused_stale_shows_the_host_its_pipelines_description() {
        let binds = [
            (
                mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE),
                Some(DESCRIPTION),
            ),
            (pipeline(DESCRIPTION), None),
            (Command::MeshPipeline(MeshGap::EntriesRefused), None),
        ];
        for (bind, description) in binds {
            let r = written_then_read_under(bind);
            // This host makes no dispatch: the writer is refused.
            let mut host = holding([6, 1, 1]);
            let executed = replay_old(&[&r], &mut host);
            assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
            assert_eq!(host.mesh_stale_descriptions, [description]);
        }
    }

    #[test]
    fn the_mesh_stale_tally_names_each_first_staler_most_first() {
        let counts = [const { AtomicU64::new(0) }; StaledBy::KINDS + 1];
        assert_eq!(mesh_stale_said(&counts), "", "none yet");
        let unknown_stop = StaledBy::Stopped {
            writes_unknown: true,
        };
        for (by, n) in [
            (StaledBy::Refused(Unresolved::Marked).kind(), 3),
            (unknown_stop.kind(), 5),
            (StaledBy::BeforeFirstRecord.kind(), 1),
            (MESH_STALE_NOT_KEPT, 2),
        ] {
            counts[by].store(n, Ordering::Relaxed);
        }
        assert_eq!(
            mesh_stale_said(&counts),
            "stopped, writes unknown 5, Marked 3, not kept 2, before its first record 1"
        );
    }

    #[test]
    fn a_count_whose_writer_was_refused_is_stale_and_never_read() {
        let r = written_then_read();
        // This host makes no dispatch: the writer is refused.
        let mut host = holding([6, 1, 1]);
        let by = StaledBy::Refused(Unresolved::Compute);
        let counted = || MESH_STALE_BY[by.kind()].load(Ordering::Relaxed);
        let before = counted();
        let executed = replay_old(&[&r], &mut host);
        assert_eq!(executed.dispatches_refused.of(Unresolved::Compute), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        assert!(host.reads.is_empty(), "stale bytes are not read");
        // Counted, and shown, under the refusal that first left it stale,
        // whose writes are not known. Other tests count in parallel.
        assert!(counted() > before);
        assert_eq!(host.mesh_stale, [(MESH_BUFFER, Some((Some(4), by)))]);
        assert_eq!(
            host.indirect_refusals,
            [(Some(MESH_AT), Unresolved::MeshIndirectStale)]
        );
        assert_eq!(host.mesh_indirects.len(), 1, "shown with its passes");
        // Stale across executes, until opened again.
        let mut stale = Stale::with_unknown_stales(OLD_RULE);
        super::replay(&[&r], &mut holding([6, 1, 1]), &mut stale);
        let mut later = mesh_bound();
        push_indirect(&mut later, Some(Writer::Barrier));
        let executed = super::replay(&[&later], &mut holding([6, 1, 1]), &mut stale);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        let mut reopened = mesh_bound();
        push_buffer_barrier(&mut reopened, &[access(MESH_BUFFER, 0x200, 0x10)]);
        push_indirect(&mut reopened, Some(Writer::Barrier));
        let mut host = holding([6, 1, 1]);
        let executed = super::replay(&[&reopened], &mut host, &mut stale);
        assert_eq!(
            executed.draws_made, 1,
            "opened again, nothing refused since"
        );
        assert_eq!(executed.indirect_flushes, 0, "no dispatch made: no wait");
    }

    #[test]
    fn a_count_replay_cannot_order_is_refused_as_gpu_written() {
        for (writer, barrier) in [(Writer::Barrier, false), (Writer::Copy, true)] {
            let mut r = mesh_bound();
            if barrier {
                push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
            }
            push_indirect(&mut r, Some(writer));
            let mut host = holding([6, 1, 1]);
            let executed = replay(&[&r], &mut host);
            let why = Unresolved::MeshIndirectGpuWritten;
            assert_eq!(executed.draws_refused.of(why), 1, "{writer:?}");
            assert!(host.reads.is_empty());
        }
        // A barrier call whose records were not kept loses every buffer.
        let mut r = mesh_bound();
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        r.push(Command::BufferBarrier {
            records: 2,
            entries: Span::default(),
        });
        push_indirect(&mut r, Some(Writer::Barrier));
        let mut stale = Stale::default();
        let executed = super::replay(&[&r], &mut holding([6, 1, 1]), &mut stale);
        assert_eq!(
            executed
                .draws_refused
                .of(Unresolved::MeshIndirectGpuWritten),
            1
        );
        assert!(stale.in_step(), "only the buffers are lost, not textures");
    }

    #[test]
    fn a_description_logs_its_first_refused_mesh_indirect_after_made_ones() {
        // One read fresh and made, then two refused, then one of another
        // description.
        let mut r = mesh_bound();
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        let made = r.commands().len();
        r.push(MESH_INDIRECT);
        r.push(MESH_INDIRECT);
        r.push(MESH_INDIRECT);
        r.push(mesh_pipeline(DESCRIPTION + 1, TOPOLOGY_TRIANGLE));
        r.push(MESH_INDIRECT);
        let fresh = Argument {
            at: MESH_AT,
            buffer: MESH_BUFFER,
            writer: Writer::Barrier,
        };
        r.set_arguments(vec![(made, fresh)]);
        let mut queue = FirstMeshIndirects::new();
        let wanted =
            super::super::table::wanted_tables(&r, &mut FirstDispatches::new(), &mut queue);
        let read: Vec<usize> = wanted.meshes.into_iter().map(|(index, _)| index).collect();
        let mut host = holding([6, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirect), 3);
        let other = made + 4;
        let logged = [made + 1, other];
        assert_eq!(host.mesh_logged, logged, "the made one takes no slot");
        // The queue cannot tell which are refused: it reads the next ones too.
        assert_eq!(read, [made, made + 1, made + 2, other]);
    }

    #[test]
    fn work_a_list_did_not_record_leaves_its_open_buffers_stale() {
        let read_later = |first: &Recording| {
            let mut stale = Stale::with_unknown_stales(OLD_RULE);
            super::replay(&[first], &mut holding([6, 1, 1]), &mut stale);
            let mut later = mesh_bound();
            push_indirect(&mut later, Some(Writer::Barrier));
            let executed = super::replay(&[&later], &mut holding([6, 1, 1]), &mut stale);
            let stale = executed.draws_refused.of(Unresolved::MeshIndirectStale);
            (executed.draws_made, stale)
        };
        // Open, closed with nothing between: fresh.
        let mut r = Recording::new();
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        assert_eq!(read_later(&r), (1, 0));
        // An unrecorded call between them may have written it.
        let mut r = Recording::new();
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        r.mark(UNSERVED);
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        assert_eq!(read_later(&r), (0, 1), "marked between");
        // A mark after the list's last command.
        let mut r = Recording::new();
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        r.mark(UNSERVED);
        assert_eq!(read_later(&r), (0, 1), "marked at the end");
        // Opened after the mark: a later unrecorded call may write it.
        let mut r = Recording::new();
        r.mark(UNSERVED);
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        assert_eq!(read_later(&r), (0, 1), "opened after the mark");
    }

    /// A list that opens `buffer`, holds a call it did not record, and
    /// closes it again.
    fn marked_while_open(buffer: u64) -> Recording {
        let mut r = Recording::new();
        push_buffer_barrier(&mut r, &[access(buffer, 0, 0x10)]);
        r.mark(UNSERVED);
        push_buffer_barrier(&mut r, &[access(buffer, 0x10, 0x200)]);
        r
    }

    /// The executes of [`marked_while_open`] for each argument's buffer,
    /// then of a list reading a mesh argument and a compute one, under the
    /// old rule when `old_rule`.
    fn read_past_a_mark(old_rule: bool) -> Executed {
        let mut stale = Stale::with_unknown_stales(old_rule);
        for buffer in [MESH_BUFFER, COMPUTE_BUFFER] {
            super::replay(&[&marked_while_open(buffer)], &mut Refuses, &mut stale);
        }
        let mut later = mesh_bound();
        push_indirect(&mut later, Some(Writer::Barrier));
        later.push(compute(2));
        push_compute_indirect(&mut later, Writer::Barrier);
        let mut host = making([3, 1, 1]);
        host.held.insert(MESH_AT, [6, 1, 1]);
        super::replay(&[&later], &mut host, &mut stale)
    }

    #[test]
    fn a_seen_argument_past_a_marked_call_is_read_and_counted() {
        let executed = read_past_a_mark(false);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(executed.seen_past_unknown_reads, 2, "both kinds");
        assert_eq!(executed.unseen_past_unknown_reads, 0);
        assert_eq!(executed.host_failed().seen_past_unknown_reads, 2);
    }

    #[test]
    fn the_old_rule_switch_refuses_it_stale() {
        let executed = read_past_a_mark(OLD_RULE);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(executed.seen_past_unknown_reads, 0);
    }

    #[test]
    fn an_undescribed_writer_whose_table_shows_the_argument_s_view_stales_it() {
        // Its program's writes are not known, but its table was read.
        let unknown = writer(ComputeForm::Undescribed, ProgramWrites::Unknown);
        let read = |at, bytes| {
            let view = ViewWrite {
                buffer: COMPUTE_BUFFER,
                at,
                bytes,
            };
            super::super::table::TableRead::naming_views(0, 0xabc0, Some(vec![view]))
        };
        let over = read(COMPUTE_AT, 4);
        let r = written_through_read(unknown, vec![over], 1);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert!(host.reads.is_empty());
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        // Its view elsewhere in the buffer: read, and counted.
        let beside = read(COMPUTE_AT + 0x40, 4);
        let r = written_through_read(unknown, vec![beside], 1);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.seen_past_unknown_reads, 1);
    }

    /// A recording bound for a mesh draw under a described mesh pipeline.
    fn mesh_bound() -> Recording {
        // No topology: a mesh draw has none of its own.
        let mut r = bound();
        r.commands.remove(0);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        r
    }

    /// The [`BufferEntry`] of a barrier on the buffer at `address` from
    /// unordered access to none.
    fn opened(address: u64) -> BufferEntry {
        access(address, 0x10, 0x8)
    }

    /// The [`BufferEntry`] of a barrier on the buffer at `address` from
    /// access `before` to `after`.
    fn access(address: u64, before: u32, after: u32) -> BufferEntry {
        BufferEntry {
            address,
            access: [before, after],
        }
    }

    /// Pushes a buffer barrier call of `entries` on `r`, kept as the api
    /// side keeps them.
    fn push_buffer_barrier(r: &mut Recording, entries: &[BufferEntry]) {
        let bytes: Vec<u8> = entries.iter().flat_map(|e| e.to_bytes()).collect();
        let entries_span = r.copy(&bytes).unwrap();
        r.push(Command::BufferBarrier {
            records: entries.len() as u32,
            entries: entries_span,
        });
    }

    #[test]
    fn a_refused_indirect_mesh_dispatch_shows_the_dispatches_and_barriers_since_the_last_mesh() {
        let mut r = mesh_bound();
        // Before the earlier mesh dispatch: not shown.
        r.push(compute(1));
        r.push(Command::Dispatch { x: 9, y: 1, z: 1 });
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        // Since it: two dispatches with a barrier between, the second
        // under a table bound after the first.
        r.push(compute(7));
        r.push(Command::Dispatch { x: 4, y: 1, z: 1 });
        push_buffer_barrier(&mut r, &[opened(0xd659c4000), opened(0xd65a0e8a0)]);
        r.push(Command::ComputeRootTable {
            index: 1,
            handle: 0xabc0,
        });
        r.push(Command::DispatchIndirect {
            arguments: 0x2000,
            offset: 0x20,
        });
        r.push(Command::BufferBarrier {
            records: 3,
            entries: Span::default(),
        });
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        push_indirect(&mut r, Some(Writer::Copy));
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(
            executed
                .draws_refused
                .of(Unresolved::MeshIndirectGpuWritten),
            1,
            "still refused"
        );
        let tables = BTreeMap::from([(1, 0xabc0)]);
        assert_eq!(
            host.mesh_indirects,
            [(
                Unresolved::MeshIndirectGpuWritten,
                vec![
                    Before::Dispatch {
                        program: Some(7),
                        groups: Groups::Direct([4, 1, 1]),
                        tables: BTreeMap::new(),
                    },
                    Before::BufferBarrier {
                        records: 2,
                        entries: Some(vec![opened(0xd659c4000), opened(0xd65a0e8a0)]),
                    },
                    Before::Dispatch {
                        program: Some(7),
                        groups: Groups::Indirect {
                            arguments: 0x2000,
                            offset: 0x20,
                        },
                        tables,
                    },
                    Before::BufferBarrier {
                        records: 3,
                        entries: None,
                    },
                ]
            )]
        );
    }

    #[test]
    fn only_an_unread_gpu_written_or_stale_count_is_shown_and_from_the_list_start() {
        let shown = |writer: Option<Writer>, counts| {
            let mut r = mesh_bound();
            r.push(compute(3));
            r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
            r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
            push_indirect(&mut r, writer);
            let mut host = holding(counts);
            replay(&[&r], &mut host);
            host.mesh_indirects
        };
        let dispatch = Before::Dispatch {
            program: Some(3),
            groups: Groups::Direct([1, 1, 1]),
            tables: BTreeMap::new(),
        };
        let good = [2, 1, 1];
        assert_eq!(
            shown(None, good),
            [(Unresolved::MeshIndirect, vec![dispatch.clone()])]
        );
        assert_eq!(
            shown(Some(Writer::Copy), good),
            [(Unresolved::MeshIndirectGpuWritten, vec![dispatch])]
        );
        assert!(shown(Some(Writer::Cpu), [0, 1, 1]).is_empty());
        let past = DISPATCH_GROUPS_MAX + 1;
        assert!(shown(Some(Writer::Cpu), [past, 1, 1]).is_empty());
        assert!(shown(Some(Writer::Cpu), good).is_empty());
        assert!(shown_refusal(Unresolved::MeshIndirectStale));
        assert!(!shown_refusal(Unresolved::Host));
        assert!(may_be_shown(None));
        let found = |writer| {
            Some(Argument {
                at: MESH_AT,
                buffer: MESH_BUFFER,
                writer,
            })
        };
        assert!(may_be_shown(found(Writer::Barrier)));
        assert!(may_be_shown(found(Writer::Copy)));
        assert!(!may_be_shown(found(Writer::Cpu)));
    }

    #[test]
    fn a_marked_indirect_mesh_dispatch_is_not_shown() {
        let mut r = mesh_bound();
        r.mark(41);
        push_indirect(&mut r, Some(Writer::Copy));
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::Marked), 1);
        assert!(host.mesh_indirects.is_empty());
        assert!(host.reads.is_empty() && host.indirect_refusals.is_empty());
    }

    #[test]
    fn the_mesh_indirect_line_names_the_argument_and_shows_the_last_entries() {
        let mut r = Recording::new();
        r.push(Command::GraphicsRootSignature(0xf00));
        r.push(Command::GraphicsRootTable {
            index: 1,
            handle: 0xabc0,
        });
        let values = r.copy(&0x15u32.to_le_bytes()).unwrap();
        r.push(Command::GraphicsRootConstants { index: 0, values });
        r.push(compute(5));
        for _ in 0..BEFORE_SHOWN + 2 {
            r.push(Command::Dispatch { x: 2, y: 1, z: 1 });
        }
        push_buffer_barrier(&mut r, &[opened(0xd659c4000)]);
        // A compute bind unbinds the graphics pipeline: the mesh one comes
        // after the passes, as the title binds it.
        r.push(mesh_pipeline(330, TOPOLOGY_TRIANGLE));
        let at = r.commands().len();
        let unread = super::super::table::TableRead {
            index: 1,
            handle: 0xabc0,
            descriptors: None,
            unknown_slots: SlotMask::ALL,
            slot_writes: Vec::new(),
            unserved_slots: Vec::new(),
        };
        r.set_dispatch_tables(vec![(at, vec![unread])]);
        let mesh = MeshIndirectRefused {
            buffer: 0xd659c4000,
            offset: 0x20,
            description: Some(330),
            why: Unresolved::MeshIndirectGpuWritten,
            recording: &r,
            since: 0,
            at,
        };
        let line = mesh.to_string();
        assert!(
            line.starts_with(
                "indirect mesh argument at 0xd659c4020 refused as MeshIndirectGpuWritten; \
                 mesh pipeline description 330, root signature 0xf00, tables {1: 0xabc0}, \
                 constants {0: [0x15]}, tables read at the execute {1 at 0xabc0: unread}; \
                 since the list's start, 34 dispatches and 1 buffer barriers, \
                 the first 3 not shown: [dispatch of program 5, groups [2, 1, 1], tables {}; "
            ),
            "{line}"
        );
        assert!(
            line.ends_with("buffer barrier [0xd659c4000 access 0x10 to 0x8]]"),
            "{line}"
        );
        assert_eq!(
            line.matches("dispatch of program").count(),
            BEFORE_SHOWN - 1
        );
    }

    #[test]
    fn each_description_logs_one_mesh_indirect_under_the_runs_cap() {
        let mut first = FirstMeshIndirects::default();
        assert!(first.take(None, 1), "a pipeline with no description");
        for description in 1..MESH_INDIRECTS_LOGGED {
            assert!(first.take(Some(description), 1));
            assert!(!first.take(Some(description), 1), "once each");
        }
        assert!(!first.take(Some(MESH_INDIRECTS_LOGGED), 1), "past the cap");
        assert!(first.take(Some(1), 2), "the cap is of descriptions");
    }

    #[test]
    fn an_indirect_mesh_dispatch_is_made_as_the_direct_one() {
        let mut direct = mesh_bound();
        direct.push(Command::DispatchMesh { x: 7, y: 1, z: 1 });
        let mut direct_host = Fake::default();
        let direct_made = replay(&[&direct], &mut direct_host);
        assert_eq!(direct_made.draws_mesh_indirect_assumed, 0);

        let mut indirect = mesh_bound();
        push_indirect(&mut indirect, Some(Writer::Cpu));
        let mut host = holding([7, 1, 1]);
        let executed = replay(&[&indirect], &mut host);
        assert_eq!(host.meshes, direct_host.meshes);
        assert_eq!(host.meshes.len(), 1);
        assert_eq!(
            executed,
            Executed {
                draws_mesh_indirect_assumed: 1,
                ..direct_made
            }
        );
        assert_eq!(executed.draws_made, 1);
        let failed = executed.host_failed();
        assert_eq!(failed.draws_mesh_indirect_assumed, 0);
        assert_eq!(failed.draws_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn an_indirect_mesh_dispatch_is_refused_by_name_in_its_order() {
        let refused = |r: Recording| {
            let mut host = holding([3, 1, 1]);
            let executed = replay(&[&r], &mut host);
            assert!(
                host.meshes.is_empty(),
                "a refused mesh draw reached the host"
            );
            assert_eq!(executed.draws_refused.total(), 1, "{executed:?}");
            assert_eq!(executed.draws_mesh_indirect_assumed, 0);
            Unresolved::ALL
                .into_iter()
                .find(|&why| executed.draws_refused.of(why) == 1)
                .unwrap()
        };
        let described = |writer| {
            let mut r = mesh_bound();
            push_indirect(&mut r, writer);
            r
        };
        assert_eq!(refused(described(None)), Unresolved::MeshIndirect);
        assert_eq!(
            refused(described(Some(Writer::Copy))),
            Unresolved::MeshIndirectGpuWritten
        );
        // Found, but the host cannot read the bytes.
        let mut unreadable = mesh_bound();
        unreadable.push(MESH_INDIRECT);
        let index = unreadable.commands().len() - 1;
        let elsewhere = Argument {
            at: MESH_AT + 0x100,
            buffer: MESH_BUFFER,
            writer: Writer::Cpu,
        };
        unreadable.set_arguments(vec![(index, elsewhere)]);
        assert_eq!(refused(unreadable), Unresolved::MeshIndirect);
        // A host that reads nothing.
        let mut r = mesh_bound();
        push_indirect(&mut r, Some(Writer::Cpu));
        assert_eq!(
            super::replay(&[&r], &mut Refuses, &mut Stale::default())
                .draws_refused
                .of(Unresolved::Host),
            1
        );
        // A good count under a graphics pipeline, and under a mesh one
        // with no description.
        let mut graphics = bound();
        push_indirect(&mut graphics, Some(Writer::Cpu));
        assert_eq!(refused(graphics), Unresolved::MeshNotBound);
        for (gap, why) in [
            (MeshGap::EntriesRefused, Unresolved::MeshUndescribed),
            (MeshGap::NoPixelShader, Unresolved::MeshNoPixel),
        ] {
            let mut undescribed = bound();
            undescribed.push(Command::MeshPipeline(gap));
            push_indirect(&mut undescribed, Some(Writer::Cpu));
            assert_eq!(refused(undescribed), why);
        }
        // After a mark.
        let mut marked = mesh_bound();
        marked.mark(129);
        push_indirect(&mut marked, Some(Writer::Cpu));
        assert_eq!(refused(marked), Unresolved::Marked);
        // On an out-of-step target.
        let mut r = mesh_bound();
        let command = barrier(&mut r, &[[6, 2]]);
        r.push(command);
        push_indirect(&mut r, Some(Writer::Cpu));
        let mut host = Fake {
            barrier_answers: vec![Err(Unresolved::Resource)],
            ..holding([1, 1, 1])
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::Barrier), 1);
        assert!(host.meshes.is_empty());
    }

    #[test]
    fn each_indirect_mesh_dispatch_gets_its_own_read() {
        let mut r = mesh_bound();
        // A direct one first, so command index and position differ.
        r.push(Command::DispatchMesh { x: 2, y: 1, z: 1 });
        let first = r.commands().len();
        r.push(MESH_INDIRECT);
        r.push(Command::DispatchMesh { x: 3, y: 1, z: 1 });
        let second = r.commands().len();
        r.push(MESH_INDIRECT);
        let found = |at| Argument {
            at,
            buffer: MESH_BUFFER,
            writer: Writer::Cpu,
        };
        r.set_arguments(vec![(first, found(MESH_AT)), (second, found(MESH_AT + 12))]);
        let mut host = Fake {
            held: BTreeMap::from([(MESH_AT, [5, 1, 1]), (MESH_AT + 12, [9, 1, 1])]),
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        let groups: Vec<u32> = host.meshes.iter().map(|m| m.groups).collect();
        assert_eq!(groups, [2, 5, 3, 9]);
        assert_eq!(executed.draws_mesh_indirect_assumed, 2);
    }

    /// An indirect dispatch on an argument buffer at offset 0x20.
    const INDIRECT: Command = Command::DispatchIndirect {
        arguments: 0x1000,
        offset: 0x20,
    };

    /// [`INDIRECT`]'s argument buffer and where its counts lie.
    const COMPUTE_BUFFER: u64 = 0xdbb0_1000;
    const COMPUTE_AT: u64 = COMPUTE_BUFFER + 0x20;

    /// Pushes [`INDIRECT`] on `r`, its argument at [`COMPUTE_AT`] in a
    /// buffer `writer` marked, keeping the arguments found before it.
    fn push_compute_indirect(r: &mut Recording, writer: Writer) {
        let index = r.commands().len();
        r.push(INDIRECT);
        let mut found: Vec<_> = (0..index)
            .filter_map(|i| Some((i, r.argument(i)?)))
            .collect();
        let argument = Argument {
            at: COMPUTE_AT,
            buffer: COMPUTE_BUFFER,
            writer,
        };
        found.push((index, argument));
        r.set_arguments(found);
    }

    /// A host that makes every dispatch, its memory holding `counts` at
    /// [`COMPUTE_AT`].
    fn making(counts: [u32; 3]) -> Fake {
        Fake {
            dispatch_map: Some(stage_map(&[])),
            held: BTreeMap::from([(COMPUTE_AT, counts)]),
            ..Fake::default()
        }
    }

    #[test]
    fn an_indirect_dispatch_is_made_from_the_counts_read_in_order() {
        let mut r = Recording::new();
        r.push(compute(2));
        r.push(Command::ComputeRootSignature(6));
        push_compute_indirect(&mut r, Writer::Cpu);
        let mut host = making([5, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, false)], "the CPU's: no wait");
        assert_eq!(host.computes.len(), 1);
        assert_eq!(host.computes[0].groups, [5, 1, 1]);
        assert_eq!(host.computes[0].program, 2);
        assert_eq!(
            executed,
            Executed {
                dispatches_made: 1,
                dispatches_indirect_assumed: 1,
                ..Executed::default()
            }
        );
        let failed = executed.host_failed();
        assert_eq!(failed.dispatches_indirect_assumed, 0);
        assert_eq!(failed.dispatches_refused.of(Unresolved::Host), 1);
        // A direct one counts no indirect read.
        let mut direct = Recording::new();
        direct.push(compute(2));
        direct.push(Command::Dispatch { x: 5, y: 1, z: 1 });
        let executed = replay(&[&direct], &mut making([5, 1, 1]));
        assert_eq!(executed.dispatches_indirect_assumed, 0);
    }

    #[test]
    fn a_host_failure_never_counts_fewer_launches_than_indirect_reads() {
        // A host that marks an indirect mesh read but not its launch.
        let executed = Executed {
            draws_mesh_indirect_assumed: 2,
            ..Executed::default()
        };
        let failed = executed.host_failed();
        assert_eq!(failed.mesh_indirect_refused.of(Unresolved::Host), 2);
        assert_eq!(failed.mesh_direct_refused.of(Unresolved::Host), 0);
    }

    #[test]
    fn a_made_dispatch_counts_what_its_entry_assumes() {
        let mut r = Recording::new();
        r.push(compute(2));
        r.push(Command::Dispatch { x: 5, y: 1, z: 1 });
        let counted = |executed: Executed| {
            [
                executed.dispatches_depth_assumed,
                executed.dispatches_past_bound_zero,
                executed.dispatches_lds_assumed,
                executed.dispatches_placeholder,
                executed.dispatches_loaded,
                executed.dispatches_footprint_assumed,
                executed.dispatches_approximate,
            ]
        };
        for n in 0..7 {
            let made_dispatch = MadeDispatch {
                depth_assumed: n == 0,
                past_bound_zero: n == 1,
                lds_assumed: n == 2,
                placeholder: n == 3,
                loaded: n == 4,
                footprint_assumed: n == 5,
                approximate: n == 6,
            };
            let mut host = Fake {
                made_dispatch,
                ..making([5, 1, 1])
            };
            let executed = replay(&[&r, &r], &mut host);
            assert_eq!(executed.dispatches_made, 2);
            let mut once_each = [0; 7];
            once_each[n] = 2;
            assert_eq!(counted(executed), once_each, "{made_dispatch:?}");
            assert_eq!(counted(executed.host_failed()), [0; 7]);
            // A host that makes none refuses it: nothing ran.
            let mut host = Fake {
                made_dispatch,
                ..Fake::default()
            };
            let refused = replay(&[&r], &mut host);
            assert_eq!(refused.dispatches_refused.of(Unresolved::Compute), 1);
            assert_eq!(counted(refused), [0; 7]);
        }
    }

    #[test]
    fn a_count_of_0_the_cpu_is_assumed_to_write_counts_its_kind_s_hatch() {
        // The CPU's 0, for each kind: shown, and counted assumed.
        let mut mesh = mesh_bound();
        push_indirect(&mut mesh, Some(Writer::Cpu));
        let mut host = holding([0, 1, 1]);
        let executed = replay(&[&mesh], &mut host);
        assert_eq!(host.empties, [(MESH_AT, IndirectKind::Mesh)]);
        assert_eq!(
            (
                executed.indirect_empty,
                executed.mesh_indirect_empty_assumed
            ),
            (1, 1)
        );
        assert_eq!(executed.dispatches_indirect_empty_assumed, 0);
        assert_eq!(executed.host_failed().mesh_indirect_empty_assumed, 1);
        assert_eq!(executed.host_failed().mesh_indirect_empty, 1);
        let mut compute_list = Recording::new();
        compute_list.push(compute(2));
        push_compute_indirect(&mut compute_list, Writer::Cpu);
        let mut host = making([1, 1, 0]);
        let executed = replay(&[&compute_list], &mut host);
        assert_eq!(host.empties, [(COMPUTE_AT, IndirectKind::Compute)]);
        assert_eq!(executed.dispatches_indirect_empty_assumed, 1);
        assert_eq!(executed.mesh_indirect_empty_assumed, 0);
        assert_eq!(
            (executed.indirect_empty, executed.mesh_indirect_empty),
            (1, 0),
            "a compute 0 is not a mesh one"
        );
        // A fresh 0 is the replayed GPU's: shown, not assumed.
        let r = written_then_dispatched(compute(1));
        let mut host = making([0, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.empties, [(COMPUTE_AT, IndirectKind::Compute)]);
        assert_eq!(executed.indirect_empty, 1);
        assert_eq!(executed.dispatches_indirect_empty_assumed, 0);
    }

    /// `r` with its last command's argument marked by `writer` in place
    /// of what the queue found.
    fn last_argument_as(mut r: Recording, writer: Writer) -> Recording {
        let index = r.commands().len() - 1;
        let mut found: Vec<_> = (0..index)
            .filter_map(|i| Some((i, r.argument(i)?)))
            .collect();
        let argument = r.argument(index).unwrap();
        found.push((index, Argument { writer, ..argument }));
        r.set_arguments(found);
        r
    }

    #[test]
    fn an_unseen_argument_past_a_refused_writer_is_read_as_the_cpu_s_and_counted() {
        // The writer is refused, so its buffer is stale, but no writable
        // view read reaches the argument: read at once, made, counted.
        let refused_writer = compute_of(1, ComputeForm::Undescribed);
        let unseen = last_argument_as(written_then_dispatched(refused_writer), Writer::Unseen);
        let mut host = making([3, 1, 1]);
        let executed = replay_old(&[&unseen], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, false)], "the CPU's: no wait");
        assert_eq!(
            executed
                .dispatches_refused
                .of(Unresolved::ComputeIndirectStale),
            0
        );
        assert_eq!(host.computes[0].groups, [3, 1, 1]);
        assert_eq!(executed.dispatches_indirect_assumed, 1);
        // Its writer's writes are not known: the risk is counted, and
        // stays counted past a host failure.
        assert_eq!(executed.unseen_past_unknown_reads, 1);
        assert_eq!(executed.host_failed().unseen_past_unknown_reads, 1);
        let mut host = making([0, 1, 1]);
        let executed = replay_old(&[&unseen], &mut host);
        assert_eq!(executed.dispatches_indirect_empty_assumed, 1);
        assert_eq!(executed.unseen_past_unknown_reads, 1);
        // A writer whose tables name its writes stales the buffer too, but
        // nothing unknown reached the bytes: not counted.
        let named = named_writer(ComputeForm::Undescribed);
        let named = written_through_tables(named, Some(vec![COMPUTE_BUFFER]));
        let named = last_argument_as(named, Writer::Unseen);
        let executed = replay_old(&[&named], &mut making([3, 1, 1]));
        assert_eq!(executed.dispatches_indirect_assumed, 1);
        assert_eq!(executed.unseen_past_unknown_reads, 0);
        // A mesh argument the same: its writer is refused (no dispatch map).
        let unseen = last_argument_as(written_then_read(), Writer::Unseen);
        let mut host = holding([6, 1, 1]);
        let executed = replay_old(&[&unseen], &mut host);
        assert_eq!(executed.dispatches_refused.of(Unresolved::Compute), 1);
        assert_eq!(host.reads, [(MESH_AT, false)], "the CPU's: no wait");
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 0);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.draws_mesh_indirect_assumed, 1);
        assert_eq!(executed.unseen_past_unknown_reads, 1);
        let mut host = holding([0, 1, 1]);
        let executed = replay_old(&[&unseen], &mut host);
        assert_eq!(executed.mesh_indirect_empty_assumed, 1);
        assert_eq!(executed.unseen_past_unknown_reads, 1);
        // Seen by a writable view, the same mesh argument stays stale.
        let seen = written_then_read();
        let executed = replay_old(&[&seen], &mut holding([6, 1, 1]));
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        assert_eq!(executed.unseen_past_unknown_reads, 0);
    }

    /// A list whose first dispatch, of `writer`'s program, writes
    /// [`COMPUTE_BUFFER`] between barriers that open and close it, and
    /// whose second, of program 2, reads its counts there.
    fn written_then_dispatched(writer: Command) -> Recording {
        let mut r = Recording::new();
        r.push(writer);
        push_buffer_barrier(&mut r, &[access(COMPUTE_BUFFER, 0, 0x10)]);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_buffer_barrier(&mut r, &[access(COMPUTE_BUFFER, 0x10, 0x200)]);
        r.push(compute(2));
        push_compute_indirect(&mut r, Writer::Barrier);
        r
    }

    #[test]
    fn an_indirect_dispatch_after_its_writer_waits_and_a_stale_one_is_refused() {
        let made = written_then_dispatched(compute(1));
        let mut host = making([3, 1, 1]);
        let executed = replay_old(&[&made], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.indirect_flushes, 1);
        assert_eq!(executed.dispatches_made, 2);
        assert_eq!(host.computes[1].groups, [3, 1, 1]);

        let refused = written_then_dispatched(compute_of(1, ComputeForm::Undescribed));
        let mut host = making([3, 1, 1]);
        let executed = replay_old(&[&refused], &mut host);
        assert_eq!(
            executed
                .dispatches_refused
                .of(Unresolved::ComputeUndescribed),
            1
        );
        let why = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(why), 1);
        assert!(host.reads.is_empty(), "stale bytes are not read");
        assert_eq!(host.indirect_refusals, [(Some(COMPUTE_AT), why)]);
        assert_eq!(executed.indirect_flushes, 0);

        // Marked by a copy: never ordered, and named apart from stale.
        let mut copied = Recording::new();
        copied.push(compute(2));
        push_compute_indirect(&mut copied, Writer::Copy);
        let executed = replay_old(&[&copied], &mut making([3, 1, 1]));
        let unordered = Unresolved::ComputeIndirectGpuWritten;
        assert_eq!(executed.dispatches_refused.of(unordered), 1);
        assert_eq!(executed.dispatches_refused.of(why), 0);
    }

    /// Another buffer open beside [`COMPUTE_BUFFER`] in
    /// [`written_through_tables`].
    const OTHER_BUFFER: u64 = 0xdbb0_8000;

    /// A stop of a made dispatch kept with what its writes name.
    const STOPPED_NAMED: StaledBy = StaledBy::Stopped {
        writes_unknown: false,
    };
    /// A stop of a made dispatch kept as unknown.
    const STOPPED_UNKNOWN: StaledBy = StaledBy::Stopped {
        writes_unknown: true,
    };

    /// A list whose first dispatch, under `writer` (program 1), is made
    /// or refused while [`COMPUTE_BUFFER`] and [`OTHER_BUFFER`] are open,
    /// with its one root table read as holding writable views of `writes`
    /// (`None`: not read), and whose second, of program 2, reads its counts
    /// in [`COMPUTE_BUFFER`] once both are closed.
    fn written_through_tables(writer: Command, writes: Option<Vec<u64>>) -> Recording {
        written_through(writer, writes, 1)
    }

    /// [`written_through_tables`] with `tables` root tables bound for the
    /// writer, only the first read.
    fn written_through(writer: Command, writes: Option<Vec<u64>>, tables: u32) -> Recording {
        let read = super::super::table::TableRead::naming(0, 0xabc0, writes);
        written_through_read(writer, vec![read], tables)
    }

    /// [`written_through`] with its first tables read as `reads`.
    fn written_through_read(
        writer: Command,
        reads: Vec<super::super::table::TableRead>,
        tables: u32,
    ) -> Recording {
        written_through_slots(writer, crate::list::ALL_WRITE_SLOTS, reads, tables)
    }

    /// [`written_through_read`] with `write_slots` kept for the writer's
    /// program, 1.
    fn written_through_slots(
        writer: Command,
        write_slots: WriteSlots,
        reads: Vec<super::super::table::TableRead>,
        tables: u32,
    ) -> Recording {
        let mut r = Recording::new();
        r.push(writer);
        let slots = crate::list::ProgramSlots {
            write_slots,
            ..Default::default()
        };
        r.set_program_slots(1, slots);
        for index in 0..tables {
            r.push(Command::ComputeRootTable {
                index,
                handle: 0xabc0,
            });
        }
        let open = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| access(b, 0, 0x10));
        push_buffer_barrier(&mut r, &open);
        let dispatch = r.commands().len();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let closed = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| access(b, 0x10, 0x200));
        push_buffer_barrier(&mut r, &closed);
        r.push(compute(2));
        push_compute_indirect(&mut r, Writer::Barrier);
        r.set_dispatch_tables(vec![(dispatch, reads)]);
        r
    }

    /// A bind of program 1 in `form`, whose writes are `writes`.
    fn writer(form: ComputeForm, writes: ProgramWrites) -> Command {
        Command::ComputePipeline(super::super::ComputePipeline {
            program: 1,
            form,
            writes,
            view_heap: false,
        })
    }

    /// A bind of program 1 in `form`, whose writes its tables name.
    fn named_writer(form: ComputeForm) -> Command {
        writer(form, ProgramWrites::Named)
    }

    #[test]
    fn a_refused_dispatch_stales_only_the_open_buffers_its_tables_name() {
        let undescribed = named_writer(ComputeForm::Undescribed);
        let why = StaledBy::Refused(Unresolved::ComputeUndescribed);
        // It names the other buffer: the argument's is read fresh.
        let r = written_through_tables(undescribed, Some(vec![OTHER_BUFFER]));
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(host.staled, [(OTHER_BUFFER, Some(1), why)]);
        // It names the argument's buffer: stale, never read.
        let r = written_through_tables(undescribed, Some(vec![COMPUTE_BUFFER]));
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert!(host.reads.is_empty());
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(host.staled, [(COMPUTE_BUFFER, Some(1), why)]);
        // It names none: both stay fresh.
        let r = written_through_tables(undescribed, Some(Vec::new()));
        let mut host = making([3, 1, 1]);
        replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert!(host.staled.is_empty());
    }

    /// A list whose dispatch at its returned index, of program 1 under
    /// `writer` with one root table, runs while [`MESH_BUFFER`] is open,
    /// and whose indirect mesh dispatch then reads [`MESH_AT`].
    fn mesh_written_through(writer: Command) -> (Recording, usize) {
        let mut r = mesh_bound();
        r.push(writer);
        let slots = crate::list::ProgramSlots {
            write_slots: crate::list::ALL_WRITE_SLOTS,
            ..Default::default()
        };
        r.set_program_slots(1, slots);
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0xabc0,
        });
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        let dispatch = r.commands().len();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        push_indirect(&mut r, Some(Writer::Barrier));
        (r, dispatch)
    }

    /// A view of `bytes` at `at` in `buffer`.
    fn view_in(buffer: u64, at: u64, bytes: u64) -> ViewWrite {
        ViewWrite { buffer, at, bytes }
    }

    /// A view just past an argument's twelve bytes at `at`, and one over
    /// its last byte, both in `buffer`.
    fn beside_and_over(buffer: u64, at: u64) -> [ViewWrite; 2] {
        [
            view_in(buffer, at + super::super::MESH_ARGUMENT_BYTES, 0x10),
            view_in(buffer, at + super::super::MESH_ARGUMENT_BYTES - 1, 0x10),
        ]
    }

    #[test]
    fn a_refused_writer_naming_other_bytes_of_the_ring_leaves_the_argument_fresh() {
        let undescribed = named_writer(ComputeForm::Undescribed);
        let why = StaledBy::Refused(Unresolved::ComputeUndescribed);
        let [beside, _] = beside_and_over(COMPUTE_BUFFER, COMPUTE_AT);
        let read = super::super::table::TableRead::naming_views(0, 0xabc0, Some(vec![beside]));
        let r = written_through_read(undescribed, vec![read], 1);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(host.staled, [(COMPUTE_BUFFER, Some(1), why)], "still shown");
        // A mesh argument, by the same rule.
        let [beside, _] = beside_and_over(MESH_BUFFER, MESH_AT);
        let (mut r, dispatch) = mesh_written_through(undescribed);
        let read = super::super::table::TableRead::naming_views(0, 0xabc0, Some(vec![beside]));
        r.set_dispatch_tables(vec![(dispatch, vec![read])]);
        let mut host = holding([6, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 0);
    }

    #[test]
    fn a_refused_writer_naming_the_argument_s_bytes_refuses_it_stale() {
        let undescribed = named_writer(ComputeForm::Undescribed);
        let why = StaledBy::Refused(Unresolved::ComputeUndescribed);
        let [_, over] = beside_and_over(COMPUTE_BUFFER, COMPUTE_AT);
        let read = super::super::table::TableRead::naming_views(0, 0xabc0, Some(vec![over]));
        let r = written_through_read(undescribed, vec![read], 1);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert!(host.reads.is_empty());
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        // Counted, and shown, with the writer that reached its bytes.
        // Other tests count in parallel.
        assert!(COMPUTE_STALE_BY[why.kind()].load(Ordering::Relaxed) > 0);
        assert_eq!(host.compute_stale, [(COMPUTE_BUFFER, Some((Some(1), why)))]);
        assert!(host.mesh_stale.is_empty());
        // A mesh argument, shown with the writer that reached its bytes.
        let [_, over] = beside_and_over(MESH_BUFFER, MESH_AT);
        let (mut r, dispatch) = mesh_written_through(undescribed);
        let read = super::super::table::TableRead::naming_views(0, 0xabc0, Some(vec![over]));
        r.set_dispatch_tables(vec![(dispatch, vec![read])]);
        let mut host = holding([6, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 1);
        assert_eq!(host.mesh_stale, [(MESH_BUFFER, Some((Some(1), why)))]);
    }

    #[test]
    fn a_made_dispatch_whose_wave_stopped_stales_only_the_open_buffers_its_tables_name() {
        let stopping = || Fake {
            stop_answers: vec![true],
            ..making([3, 1, 1])
        };
        let made = named_writer(ComputeForm::Waves);
        // It names the other buffer: the argument's is read fresh.
        let r = written_through_tables(made, Some(vec![OTHER_BUFFER]));
        let mut host = stopping();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.dispatches_made, 2);
        assert_eq!(host.staled, [(OTHER_BUFFER, Some(1), STOPPED_NAMED)]);
        assert_eq!(executed.unseen_past_unknown_reads, 0);
        // It names the argument's buffer: read, then refused as stale.
        let r = written_through_tables(made, Some(vec![COMPUTE_BUFFER]));
        let mut host = stopping();
        let executed = replay(&[&r], &mut host);
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(host.staled, [(COMPUTE_BUFFER, Some(1), STOPPED_NAMED)]);
        // It names none: both stay fresh.
        let r = written_through_tables(made, Some(Vec::new()));
        let mut host = stopping();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.dispatches_made, 2);
        assert!(host.staled.is_empty());
        // Its writes not known (its program's, or its table not read):
        // every open buffer, refused under the old rule.
        let unknown = [
            (compute_of(1, ComputeForm::Waves), Some(vec![OTHER_BUFFER])),
            (made, None),
        ];
        for (writer, writes) in unknown {
            let r = written_through_tables(writer, writes);
            let mut host = stopping();
            let executed = replay_old(&[&r], &mut host);
            assert_eq!(executed.dispatches_refused.of(stale), 1, "{writer:?}");
            let both = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| (b, Some(1), STOPPED_UNKNOWN));
            assert_eq!(host.staled, both, "{writer:?}");
        }
    }

    #[test]
    fn a_stopped_dispatch_tests_and_names_only_the_slots_its_program_stores_through() {
        const STORE_SLOT: u16 = 4;
        const TITLE_SLOT: u16 = 1;
        let stopping = || Fake {
            stop_answers: vec![true],
            ..making([3, 1, 1])
        };
        let writer = named_writer(ComputeForm::Waves);
        let slots = write_slots([(0, 1 << STORE_SLOT)]);
        // A title-written descriptor in `title_slot`, a writable record
        // over the other buffer in the store slot and one over the
        // argument's buffer in slot 0.
        let read = |title_slot: u16| super::super::table::TableRead {
            index: 0,
            handle: 0xabc0,
            descriptors: Some(Vec::new()),
            unknown_slots: SlotMask(1 << title_slot),
            slot_writes: vec![
                (0, named_view(COMPUTE_BUFFER)),
                (STORE_SLOT, named_view(OTHER_BUFFER)),
            ],
            unserved_slots: Vec::new(),
        };
        // Outside the store slot: only what the store slot names is stale,
        // and the argument is read.
        let r = written_through_slots(writer, slots, vec![read(TITLE_SLOT)], 1);
        let mut host = stopping();
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.dispatches_made, 2);
        assert_eq!(host.staled, [(OTHER_BUFFER, Some(1), STOPPED_NAMED)]);
        // In the store slot: not known, so every open buffer.
        let r = written_through_slots(writer, slots, vec![read(STORE_SLOT)], 1);
        let mut host = stopping();
        let executed = replay(&[&r], &mut host);
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        let both = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| (b, Some(1), STOPPED_UNKNOWN));
        assert_eq!(host.staled, both);
    }

    #[test]
    fn a_dispatch_that_stores_through_a_read_only_view_is_refused() {
        use super::super::table::{TableRead, WriteTargets, DESCRIPTORS_READ};
        use super::super::view::{fixture::shader_resource_desc, BufferView, DESCRIPTOR_BYTES};
        const STORE_SLOT: u16 = 4;
        let why = Unresolved::ComputeStoreReadOnly;
        let desc = shader_resource_desc(62, 0, 0x10, 0, 0);
        let view = BufferView::shader_resource(OTHER_BUFFER, 0x10, &desc).unwrap();
        // Table `index` with `view` in `slot`, zeros elsewhere.
        let read_of = |index, view: BufferView, slot: u16| {
            let mut bytes = [0; DESCRIPTORS_READ * DESCRIPTOR_BYTES];
            let at = usize::from(slot) * DESCRIPTOR_BYTES;
            bytes[at..at + DESCRIPTOR_BYTES].copy_from_slice(&view.descriptor());
            TableRead::of(index, 0xabc0, Some(&bytes), &WriteTargets::new(), false)
        };
        let read = |slot| read_of(0, view, slot);
        let slots = write_slots([(0, 1 << STORE_SLOT)]);
        let writer = |writes| writer(ComputeForm::Waves, writes);
        let refused_over = |writes, read| {
            let r = written_through_slots(writer(writes), slots, vec![read], 1);
            let executed = replay(&[&r], &mut making([3, 1, 1]));
            executed.dispatches_refused.of(why)
        };
        let refused = |writes, slot| refused_over(writes, read(slot));
        for named in [ProgramWrites::Named, ProgramWrites::Partly] {
            assert_eq!(refused(named, STORE_SLOT), 1, "{named:?}");
            assert_eq!(refused(named, STORE_SLOT + 1), 0, "{named:?}: read there");
            let writable = BufferView {
                writable: true,
                ..view
            };
            let over = refused_over(named, read_of(0, writable, STORE_SLOT));
            assert_eq!(over, 0, "{named:?}: a view it may write");
        }
        // Its stores are not known to go through the slot.
        assert_eq!(refused(ProgramWrites::Unknown, STORE_SLOT), 0);
        // A program the recording keeps no slots of names every slot, which
        // says nothing of its stores.
        let mut r = Recording::new();
        r.push(writer(ProgramWrites::Named));
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0xabc0,
        });
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        r.set_dispatch_tables(vec![(2, vec![read(STORE_SLOT)])]);
        let executed = replay(&[&r], &mut making([3, 1, 1]));
        assert_eq!(executed.dispatches_made, 1);
        // Each table, and the view heap's records, by its own store slots.
        for (index, kept, named) in [
            (1, 1, "root table 1's"),
            (VIEW_HEAP_INDEX, WRITE_SLOTS_HEAP, "the view heap's"),
        ] {
            let slots = write_slots([(kept, 1 << STORE_SLOT)]);
            let shown = |held| {
                // The view in the store slot of the table `held`, and past it
                // in the other.
                let slot_in = |table| STORE_SLOT + u16::from(table != held);
                let reads = [0, index].map(|table| read_of(table, view, slot_in(table)));
                let writer = writer(ProgramWrites::Named);
                let r = written_through_slots(writer, slots, reads.to_vec(), 2);
                let mut host = making([3, 1, 1]);
                replay(&[&r], &mut host);
                (host.every_open, host.dispatches)
            };
            let (every_open, dispatches) = shown(index);
            // What the store would have written is not known.
            assert_eq!(every_open, [(Some(1), why)]);
            let end = format!(", a store through {named} read-only slot {STORE_SLOT}");
            assert!(dispatches[0].ends_with(&end), "{dispatches:?}");
            let (every_open, dispatches) = shown(0);
            assert!(every_open.is_empty() && dispatches.is_empty());
        }
    }

    /// What this proves: a store slot holding a view of no resource names no
    /// write, so the dispatch is made and not refused as a store through a
    /// read-only view, and one that is refused or stops leaves no buffer
    /// stale; the same bytes left by a creation the host did not serve leave
    /// every open one stale.
    #[test]
    fn a_dispatch_that_stores_through_a_null_view_writes_nothing() {
        use super::super::shader_view::Shape;
        use super::super::table::{TableRead, WriteTargets, DESCRIPTORS_READ};
        use super::super::view::{NullView, DESCRIPTOR_BYTES};
        const STORE_SLOT: u16 = 4;
        let at = usize::from(STORE_SLOT) * DESCRIPTOR_BYTES;
        let slots = write_slots([(0, 1 << STORE_SLOT)]);
        let mut unserved = WriteTargets::new();
        unserved.view_created(0xabc0 + at as u64, false);
        for null in [NullView::Buffer, NullView::Image(Shape::Plane)] {
            let replayed = |targets, form, stops| {
                let mut bytes = [0; DESCRIPTORS_READ * DESCRIPTOR_BYTES];
                bytes[at..at + DESCRIPTOR_BYTES].copy_from_slice(&null.descriptor());
                let read = TableRead::of(0, 0xabc0, Some(&bytes), targets, false);
                let r = written_through_slots(named_writer(form), slots, vec![read], 1);
                let mut host = Fake {
                    stop_answers: vec![stops],
                    ..making([3, 1, 1])
                };
                let made = replay(&[&r], &mut host).dispatches_made;
                (made, host.staled.len() + host.every_open.len())
            };
            let served = &WriteTargets::new();
            // The storing dispatch, and the indirect one after it.
            assert_eq!(replayed(served, ComputeForm::Waves, false), (2, 0));
            assert_eq!(replayed(served, ComputeForm::Waves, true), (2, 0));
            assert_eq!(replayed(served, ComputeForm::Undescribed, false), (1, 0));
            let (_, staled) = replayed(&unserved, ComputeForm::Waves, true);
            assert_eq!(staled, 2, "{null:?}: both open buffers");
        }
    }

    /// Write slots of `masks` (a table's index and its mask), none
    /// elsewhere.
    fn write_slots(masks: impl IntoIterator<Item = (usize, u64)>) -> WriteSlots {
        let mut write_slots = WriteSlots::default();
        for (index, mask) in masks {
            write_slots[index] = SlotMask(mask);
        }
        write_slots
    }

    #[test]
    fn a_stopped_dispatch_tests_and_names_each_table_by_its_own_write_slots() {
        const SLOT: u16 = 1;
        let stopping = || Fake {
            stop_answers: vec![true],
            ..making([3, 1, 1])
        };
        // It stores through slot 1 of table 1 only.
        let writer = named_writer(ComputeForm::Waves);
        let slots = write_slots([(1, 1 << SLOT)]);
        // Table `index`'s read: slot 1 holds a title-written descriptor
        // when `title`, else a writable record over `buffer`.
        let read = |index: u32, title: bool, buffer| super::super::table::TableRead {
            index,
            handle: 0xabc0 + u64::from(index) * 0x100,
            descriptors: Some(Vec::new()),
            unknown_slots: if title {
                SlotMask(1 << SLOT)
            } else {
                SlotMask::NONE
            },
            slot_writes: if title {
                Vec::new()
            } else {
                vec![(SLOT, named_view(buffer))]
            },
            unserved_slots: Vec::new(),
        };
        // A title-written descriptor in table 0's slot 1, or a writable
        // record over the argument's buffer there: neither is table 1's,
        // so only what table 1's slot 1 names is stale, and the argument
        // is read. One mask over both tables found table 0's slot unknown.
        for title in [true, false] {
            let reads = vec![read(0, title, COMPUTE_BUFFER), read(1, false, OTHER_BUFFER)];
            let r = written_through_slots(writer, slots, reads, 2);
            let mut host = stopping();
            let executed = replay_old(&[&r], &mut host);
            assert_eq!(host.reads, [(COMPUTE_AT, true)], "{title}");
            assert_eq!(executed.dispatches_made, 2, "{title}");
            assert_eq!(host.staled, [(OTHER_BUFFER, Some(1), STOPPED_NAMED)]);
        }
        // The title-written descriptor in table 1's slot 1: not known, so
        // every open buffer.
        let reads = vec![read(0, false, COMPUTE_BUFFER), read(1, true, OTHER_BUFFER)];
        let r = written_through_slots(writer, slots, reads, 2);
        let mut host = stopping();
        let executed = replay_old(&[&r], &mut host);
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        let both = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| (b, Some(1), STOPPED_UNKNOWN));
        assert_eq!(host.staled, both);
        // Table 1 not bound, table 0 read whole: its store goes through
        // nothing a host read names, so not known, every open buffer.
        let r = written_through_slots(writer, slots, vec![read(0, false, OTHER_BUFFER)], 1);
        let mut host = stopping();
        let executed = replay_old(&[&r], &mut host);
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(host.staled, both);
    }

    #[test]
    fn a_refused_dispatch_whose_writes_are_unknown_stales_every_open_buffer() {
        let unknown_writer = [(Some(1), Unresolved::ComputeUndescribed)];
        let cases = [
            // Its table was not read.
            (named_writer(ComputeForm::Undescribed), None),
            // Its rows may reach a descriptor past the ones read.
            (
                compute_of(1, ComputeForm::Undescribed),
                Some(vec![OTHER_BUFFER]),
            ),
        ];
        for (writer, writes) in cases {
            let r = written_through_tables(writer, writes);
            let mut host = making([3, 1, 1]);
            let executed = replay_old(&[&r], &mut host);
            assert!(host.reads.is_empty(), "{writer:?}");
            let stale = Unresolved::ComputeIndirectStale;
            assert_eq!(executed.dispatches_refused.of(stale), 1);
            // Shown once as a writer, not once per buffer.
            assert!(host.staled.is_empty(), "{writer:?}");
            assert_eq!(host.every_open, unknown_writer);
        }
        // A second table bound for it, not read.
        let r = written_through(
            named_writer(ComputeForm::Undescribed),
            Some(vec![OTHER_BUFFER]),
            2,
        );
        let mut host = making([3, 1, 1]);
        replay_old(&[&r], &mut host);
        assert!(host.reads.is_empty(), "two tables bound, one read");
        assert!(host.staled.is_empty());
        assert_eq!(host.every_open, unknown_writer);
    }

    /// The view heap's start in the tests that bind one.
    const HEAP_START: u64 = 0x7000_0000;

    /// The view heap at [`HEAP_START`], as slot 32 binds it.
    const HEAP: super::super::ViewHeap = super::super::ViewHeap {
        start: HEAP_START,
        bytes: 0x1000,
    };

    /// What a dispatch of a program whose launch names the view heap, with
    /// `heap_slots` its heap write slots, `slot` holding a title-written V#
    /// or nothing, may write, its heap's first eight records read as `slot`
    /// says, all others zeros.
    fn heap_writes(heap_slots: u64, title_slot: Option<usize>) -> Writes {
        use super::super::table::{TableRead, WriteTargets, TABLE_READ_BYTES};
        let mut r = Recording::new();
        r.push(Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap: Some(HEAP),
        });
        r.push(Command::ComputePipeline(super::super::ComputePipeline {
            program: 1,
            form: ComputeForm::Waves,
            writes: ProgramWrites::Named,
            view_heap: true,
        }));
        let mut write_slots = WriteSlots::default();
        write_slots[WRITE_SLOTS_HEAP] = SlotMask(heap_slots);
        let slots = crate::list::ProgramSlots {
            write_slots,
            ..Default::default()
        };
        r.set_program_slots(1, slots);
        let dispatch = r.commands().len();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let mut records = vec![0u8; TABLE_READ_BYTES as usize];
        if let Some(slot) = title_slot {
            // A V# the title wrote: base 0x1000, 0x40 bytes, raw dwords.
            let words = [0x1000, 0, 0x40, anaconda_wave::memory::RAW_BOUNDED];
            let at = slot * super::super::view::DESCRIPTOR_BYTES;
            for (n, word) in words.iter().enumerate() {
                records[at + 4 * n..at + 4 * n + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let targets = WriteTargets::new();
        let heap = TableRead::of(VIEW_HEAP_INDEX, HEAP_START, Some(&records), &targets, false);
        r.set_dispatch_tables(vec![(dispatch, vec![heap])]);
        let mut bound = Bound::default();
        r.commands()[..dispatch]
            .iter()
            .for_each(|&c| bound.apply(c));
        writes_named((&r, dispatch), &bound, false)
    }

    #[test]
    fn a_store_through_a_heap_record_past_those_read_is_not_known() {
        // Through heap record 1 of the eight read: named, as nothing.
        assert_eq!(heap_writes(1 << 1, None), Writes::Named(Vec::new()));
        // Through heap record 9, past the eight read: not known, though a
        // store mask reaches 64 slots.
        assert_eq!(heap_writes(1 << 9, None), Writes::Unknown(Vec::new()));
        assert_eq!(
            heap_writes(1 << 1 | 1 << 9, None),
            Writes::Unknown(Vec::new())
        );
    }

    #[test]
    fn a_made_dispatch_storing_through_a_title_written_v_sharp_writes_what_is_not_known() {
        // A title-written V# in its write slot: what it writes is not known.
        assert_eq!(heap_writes(1 << 3, Some(3)), Writes::Unknown(Vec::new()));
        // In another slot: what its own write slot names.
        assert_eq!(heap_writes(1 << 1, Some(3)), Writes::Named(Vec::new()));
    }

    /// [`written_through_tables`] for a writer whose launch names the view
    /// heap, with the heap bound when `heap_bound`, its table read as
    /// naming no buffer, and the heap's first records read as `heap`
    /// (none kept when `None`).
    fn written_through_heap(heap_bound: bool, heap: Option<Option<Vec<u64>>>) -> Recording {
        let read = super::super::table::TableRead::naming;
        let mut r = Recording::new();
        r.push(Command::DescriptorHeaps {
            ids: [Some(1), None],
            view_heap: heap_bound.then_some(HEAP),
        });
        r.push(Command::ComputePipeline(super::super::ComputePipeline {
            program: 1,
            form: ComputeForm::Undescribed,
            writes: ProgramWrites::Named,
            view_heap: true,
        }));
        r.set_program_slots(1, crate::list::ALL_PROGRAM_SLOTS);
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0xabc0,
        });
        let open = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| access(b, 0, 0x10));
        push_buffer_barrier(&mut r, &open);
        let dispatch = r.commands().len();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let closed = [COMPUTE_BUFFER, OTHER_BUFFER].map(|b| access(b, 0x10, 0x200));
        push_buffer_barrier(&mut r, &closed);
        r.push(compute(2));
        push_compute_indirect(&mut r, Writer::Barrier);
        let mut reads = vec![read(0, 0xabc0, Some(Vec::new()))];
        reads.extend(heap.map(|writes| read(VIEW_HEAP_INDEX, HEAP_START, writes)));
        r.set_dispatch_tables(vec![(dispatch, reads)]);
        r
    }

    #[test]
    fn a_refused_view_heap_writer_stales_only_what_its_heap_records_name() {
        let why = StaledBy::Refused(Unresolved::ComputeUndescribed);
        let r = written_through_heap(true, Some(Some(vec![OTHER_BUFFER])));
        let mut host = making([3, 1, 1]);
        let executed = replay_old(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(host.staled, [(OTHER_BUFFER, Some(1), why)]);
        // Unknown, so every open buffer is staled: a heap record not known, the heap's
        // records not read, or no heap bound for its SGPR.
        let unknown = [
            (true, Some(None)),
            (true, None),
            (false, Some(Some(vec![OTHER_BUFFER]))),
            (false, None),
        ];
        for (heap_bound, heap) in unknown {
            let r = written_through_heap(heap_bound, heap.clone());
            let mut host = making([3, 1, 1]);
            replay_old(&[&r], &mut host);
            assert!(host.reads.is_empty(), "{heap_bound} {heap:?}");
            assert!(host.staled.is_empty(), "{heap_bound} {heap:?}");
            assert_eq!(host.every_open, [(Some(1), Unresolved::ComputeUndescribed)]);
        }
    }

    #[test]
    fn a_refused_dispatch_whose_slot_holds_no_record_stales_every_open_buffer() {
        // Its tables name the other buffer, but the host refuses it for a
        // slot it names that holds no record: what it writes is unknown.
        let r = written_through_tables(named_writer(ComputeForm::Waves), Some(vec![OTHER_BUFFER]));
        let mut host = Fake {
            dispatch_refused: Some(Unresolved::ComputeDescriptor),
            ..making([3, 1, 1])
        };
        host.dispatch_map = None;
        let executed = replay_old(&[&r], &mut host);
        assert!(host.reads.is_empty(), "its argument's buffer is stale");
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert!(host.staled.is_empty());
        assert_eq!(host.every_open, [(Some(1), Unresolved::ComputeDescriptor)]);
    }

    #[test]
    fn a_group_shared_writer_stales_what_it_names_unless_the_owner_named_it_partial() {
        let shared = named_writer(ComputeForm::GroupShared);
        let r = written_through_tables(shared, Some(vec![COMPUTE_BUFFER]));
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert!(host.reads.is_empty(), "stale, as any named writer's");
        let stale = Unresolved::ComputeIndirectStale;
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(executed.partial_writer_reads, 0);
        // Named a partial writer: read as fresh, each read counted.
        let partial = writer(ComputeForm::GroupShared, ProgramWrites::Partly);
        let r = written_through_tables(partial, Some(vec![COMPUTE_BUFFER]));
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)], "read as fresh");
        assert_eq!(executed.dispatches_made, 1);
        assert_eq!(executed.partial_writer_reads, 1);
        assert!(host.staled.is_empty(), "a partial writer stales nothing");
        assert_eq!(executed.host_failed().partial_writer_reads, 1);
        // Naming the other buffer: no partial read.
        let r = written_through_tables(partial, Some(vec![OTHER_BUFFER]));
        let executed = replay(&[&r], &mut making([3, 1, 1]));
        assert_eq!(executed.partial_writer_reads, 0);
        // Its tables not read: skipped, so read as fresh, and counted once.
        let r = written_through_tables(partial, None);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)], "read as fresh");
        assert_eq!(executed.group_shared_skipped, 1);
        assert_eq!(executed.partial_writer_reads, 0);
        assert!(host.staled.is_empty() && host.every_open.is_empty());
    }

    #[test]
    fn an_accepted_group_shared_pass_of_unknown_writes_is_skipped_and_counted() {
        let accepted = writer(ComputeForm::GroupShared, ProgramWrites::PartlyUnknown);
        let r = written_through_tables(accepted, Some(vec![COMPUTE_BUFFER]));
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)], "read as fresh");
        assert_eq!(executed.dispatches_made, 1);
        assert!(host.staled.is_empty(), "no buffer stale");
        assert!(host.every_open.is_empty(), "not shown staling every open");
        let form = Unresolved::ComputeGroupShared;
        assert_eq!(executed.dispatches_refused.of(form), 1, "still refused");
        assert_eq!(host.dispatches.len(), 1, "still shown to the host");
        assert_eq!(executed.group_shared_skipped, 1);
        assert_eq!(executed.partial_writer_reads, 0, "not counted twice");
        assert_eq!(executed.host_failed().group_shared_skipped, 1);
        // Its launch names the view heap and none is bound: still skipped.
        let heap = Command::ComputePipeline(super::super::ComputePipeline {
            program: 1,
            form: ComputeForm::GroupShared,
            writes: ProgramWrites::PartlyUnknown,
            view_heap: true,
        });
        let r = written_through_tables(heap, None);
        let mut host = making([3, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(host.reads, [(COMPUTE_AT, true)]);
        assert_eq!(executed.group_shared_skipped, 1);
    }

    #[test]
    fn a_skip_needs_the_form_refusal_and_the_owners_word() {
        let stale = Unresolved::ComputeIndirectStale;
        // Not named by the owner: stales every open buffer.
        let unknown = writer(ComputeForm::GroupShared, ProgramWrites::Unknown);
        let r = written_through_tables(unknown, None);
        let mut host = making([3, 1, 1]);
        let executed = replay_old(&[&r], &mut host);
        assert!(host.reads.is_empty());
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(executed.group_shared_skipped, 0);
        assert_eq!(host.every_open.len(), 1);
        // Named, but it has an entry and the host refused it.
        let made = writer(ComputeForm::Waves, ProgramWrites::PartlyUnknown);
        let r = written_through_tables(made, None);
        let mut host = Fake {
            held: BTreeMap::from([(COMPUTE_AT, [3, 1, 1])]),
            dispatch_refused: Some(Unresolved::PipelineCompiling),
            ..Fake::default()
        };
        let executed = replay_old(&[&r], &mut host);
        assert!(host.reads.is_empty(), "stale");
        assert_eq!(executed.dispatches_refused.of(stale), 1);
        assert_eq!(executed.group_shared_skipped, 0);
        // Named, after a mark: refused as marked, not skipped.
        let mut r = Recording::new();
        r.push(writer(
            ComputeForm::GroupShared,
            ProgramWrites::PartlyUnknown,
        ));
        r.mark(0x1a);
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let executed = replay_old(&[&r], &mut making([3, 1, 1]));
        assert_eq!(executed.dispatches_refused.of(Unresolved::Marked), 1);
        assert_eq!(executed.group_shared_skipped, 0);
    }

    #[test]
    fn work_a_list_did_not_record_is_shown_once_as_staling_every_open_buffer() {
        let mut r = Recording::new();
        push_buffer_barrier(&mut r, &[access(COMPUTE_BUFFER, 0, 0x10)]);
        r.mark(0x1a);
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        assert!(host.staled.is_empty());
        assert_eq!(host.every_open, [(None, Unresolved::Marked)]);
    }

    #[test]
    fn work_a_list_did_not_record_shows_no_writer_while_no_buffer_is_open() {
        let mut r = Recording::new();
        r.mark(0x1a);
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        assert!(host.staled.is_empty());
        assert!(host.every_open.is_empty(), "it stales nothing");
    }

    #[test]
    fn each_writer_of_a_stale_buffer_is_shown_and_a_stopped_one_too() {
        // Two refused writers name the argument's buffer: both are shown.
        let mut r = Recording::new();
        r.push(named_writer(ComputeForm::Undescribed));
        r.set_program_slots(1, crate::list::ALL_PROGRAM_SLOTS);
        r.push(Command::ComputeRootTable {
            index: 0,
            handle: 0xabc0,
        });
        push_buffer_barrier(&mut r, &[access(COMPUTE_BUFFER, 0, 0x10)]);
        let first = r.commands().len();
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        r.push(writer(ComputeForm::Undescribed, ProgramWrites::Unknown));
        r.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        let table = super::super::table::TableRead::naming(0, 0xabc0, Some(vec![COMPUTE_BUFFER]));
        r.set_dispatch_tables(vec![(first, vec![table])]);
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        // The named writer is shown by buffer, the unknown one once.
        let why = Unresolved::ComputeUndescribed;
        assert_eq!(
            host.staled,
            [(COMPUTE_BUFFER, Some(1), StaledBy::Refused(why))]
        );
        assert_eq!(host.every_open, [(Some(1), why)]);
        // A made dispatch whose wave stopped, its stops read before a count.
        let r = written_then_read();
        let mut host = Fake {
            dispatch_map: Some(stage_map(&[])),
            stop_answers: vec![true],
            ..holding([6, 1, 1])
        };
        replay(&[&r], &mut host);
        assert_eq!(host.staled, [(MESH_BUFFER, Some(4), STOPPED_UNKNOWN)]);
    }

    #[test]
    fn stale_and_unordered_arguments_have_their_own_names_for_both_kinds() {
        for names in [&COMPUTE_INDIRECT_NAMES, &MESH_INDIRECT_NAMES] {
            assert_ne!(names.stale, names.unordered);
            assert_ne!(names.stale, names.not_read);
        }
    }

    #[test]
    fn an_indirect_dispatch_s_counts_are_checked_after_its_program() {
        let of = |counts: [u32; 3], program: Command| {
            let mut r = Recording::new();
            r.push(program);
            push_compute_indirect(&mut r, Writer::Cpu);
            let mut host = making(counts);
            let executed = replay(&[&r], &mut host);
            (executed, host.reads.len())
        };
        let waves = || compute(2);
        let (empty, reads) = of([0, 1, 1], waves());
        assert_eq!((empty.indirect_empty, reads), (1, 1));
        assert_eq!(empty.dispatches_made + empty.dispatches_refused.total(), 0);
        let past = DISPATCH_GROUPS_MAX + 1;
        let (range, _) = of([past, 1, 1], waves());
        let why = Unresolved::ComputeIndirectRange;
        assert_eq!(range.dispatches_refused.of(why), 1);
        let (groups, _) = of([DISPATCH_GROUPS_MAX; 3], waves());
        assert_eq!(groups.dispatches_refused.of(Unresolved::ComputeGroups), 1);
        let (groups, _) = of([2, 2, 3], waves());
        assert_eq!(groups.dispatches_made, 1);
        // The program's form first: no read for an undescribed program.
        let (undescribed, reads) = of([2, 1, 1], compute_of(2, ComputeForm::Undescribed));
        let why = Unresolved::ComputeUndescribed;
        assert_eq!((undescribed.dispatches_refused.of(why), reads), (1, 0));
        // An empty dispatch writes nothing, so it leaves no buffer stale.
        let mut r = Recording::new();
        r.push(compute(2));
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0, 0x10)]);
        push_compute_indirect(&mut r, Writer::Cpu);
        push_buffer_barrier(&mut r, &[access(MESH_BUFFER, 0x10, 0x200)]);
        r.push(mesh_pipeline(DESCRIPTION, TOPOLOGY_TRIANGLE));
        push_indirect_keeping(&mut r, Writer::Barrier);
        let mut host = making([0, 1, 1]);
        host.held.insert(MESH_AT, [4, 1, 1]);
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.indirect_empty, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::MeshIndirectStale), 0);
    }

    /// As [`push_indirect`], keeping the arguments found before it.
    fn push_indirect_keeping(r: &mut Recording, writer: Writer) {
        let index = r.commands().len();
        let mut found: Vec<_> = (0..index)
            .filter_map(|i| Some((i, r.argument(i)?)))
            .collect();
        push_indirect(r, Some(writer));
        found.extend(r.argument(index).map(|a| (index, a)));
        r.set_arguments(found);
    }

    #[test]
    fn a_bad_payload_is_refused_whole() {
        let far = Span {
            start: 1 << 16,
            len: VIEWPORT_BYTES,
        };
        let cases: [fn(&mut Recording) -> Command; 12] = [
            |_| Command::Viewports(Span { start: 1, len: 0 }),
            |r| Command::Scissors(r.copy(&[0; RECT_BYTES + 1]).unwrap()),
            |r| Command::BlendFactor(r.copy(&[0; BLEND_FACTOR_BYTES - 4]).unwrap()),
            |r| Command::BlendFactor(r.copy(&[0; BLEND_FACTOR_BYTES + 4]).unwrap()),
            |r| viewports(r, &[VIEWPORT; VIEWPORTS_MAX as usize + 1]),
            |r| scissors(r, &[SCISSOR; VIEWPORTS_MAX as usize + 1]),
            |r| Command::RenderTargets(targets(r, &[TARGET; RENDER_TARGETS_MAX as usize + 1])),
            // Nine in one range: the cap comes before the range.
            |r| {
                let mut nine = targets(r, &[TARGET]);
                (nine.count, nine.single_range) = (RENDER_TARGETS_MAX + 1, true);
                Command::RenderTargets(nine)
            },
            // A count with no handles, and counts that are not the handles'.
            |_| {
                Command::RenderTargets(RenderTargets {
                    count: 1,
                    ..RenderTargets::default()
                })
            },
            |r| {
                let mut short = targets(r, &[TARGET]);
                short.count = 2;
                Command::RenderTargets(short)
            },
            |r| {
                let mut long = targets(r, &[TARGET, TARGET]);
                (long.count, long.depth) = (0, Some(DEPTH));
                Command::RenderTargets(long)
            },
            |r| {
                let mut odd = targets(r, &[TARGET]);
                odd.handles = Some(r.copy(&[0; CPU_HANDLE_BYTES + 1]).unwrap());
                Command::RenderTargets(odd)
            },
        ];
        for (n, case) in cases.into_iter().enumerate() {
            let r = drawn(|r| vec![case(r)]);
            assert_eq!(refusal(&r), Unresolved::Payload, "case {n}");
        }
        for command in [
            Command::Viewports(far),
            Command::Scissors(far),
            Command::BlendFactor(far),
        ] {
            let r = drawn(|_| vec![command]);
            assert_eq!(refusal(&r), Unresolved::Payload, "{command:?}");
        }
        let r = drawn(|_| {
            vec![Command::RenderTargets(RenderTargets {
                count: 1,
                handles: Some(far),
                single_range: false,
                depth: None,
                views: None,
                depth_view: None,
            })]
        });
        assert_eq!(
            refusal(&r),
            Unresolved::Payload,
            "handles outside the arena"
        );
    }

    #[test]
    fn the_caps_themselves_are_taken() {
        let r = drawn(|r| {
            vec![
                viewports(r, &[VIEWPORT; VIEWPORTS_MAX as usize]),
                scissors(r, &[SCISSOR; VIEWPORTS_MAX as usize]),
                Command::RenderTargets(targets(r, &[TARGET; RENDER_TARGETS_MAX as usize])),
            ]
        });
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        let draw = &host.draws[0];
        assert_eq!(draw.viewports.len(), VIEWPORTS_MAX as usize);
        assert_eq!(draw.scissors.len(), VIEWPORTS_MAX as usize);
        assert_eq!(draw.targets.len(), RENDER_TARGETS_MAX as usize);
    }

    #[test]
    fn a_viewport_d3d12_does_not_take_is_refused() {
        let (min, max) = (VIEWPORT_BOUNDS_MIN as f32, VIEWPORT_BOUNDS_MAX as f32);
        let with = |at: usize, value: f32| {
            let mut v = VIEWPORT;
            v[at] = value;
            v
        };
        let mut refused = vec![
            // A negative width or height.
            with(2, -1.0),
            with(3, -1.0),
            // A depth outside 0 to 1.
            with(4, -0.5),
            with(5, 1.5),
            // A least depth above the most.
            [0.0, 0.0, 8.0, 8.0, 0.75, 0.25],
            // An origin below the bounds, with the far edge inside them.
            [min - 1.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            [0.0, min - 1.0, 8.0, 8.0, 0.0, 1.0],
            // A far edge past the bounds.
            [max - 4.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            [0.0, max - 4.0, 8.0, 8.0, 0.0, 1.0],
        ];
        for at in 0..6 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                refused.push(with(at, value));
            }
        }
        for viewport in refused {
            // A good viewport before it does not excuse it.
            let r = drawn(|r| vec![viewports(r, &[VIEWPORT, viewport])]);
            assert_eq!(refusal(&r), Unresolved::Payload, "{viewport:?}");
        }
        let taken = [
            [min, min, 0.0, 0.0, 0.0, 0.0],
            [max - 8.0, max - 8.0, 8.0, 8.0, 1.0, 1.0],
            with(4, 1.0),
        ];
        for viewport in taken {
            let r = drawn(|r| vec![viewports(r, &[viewport])]);
            assert_eq!(replay(&[&r], &mut Fake::default()).draws_made, 1);
        }
    }

    #[test]
    fn an_inside_out_scissor_is_refused() {
        for rect in [[4, 0, 3, 8], [0, 4, 8, 3]] {
            let r = drawn(|r| vec![scissors(r, &[SCISSOR, rect])]);
            assert_eq!(refusal(&r), Unresolved::Payload, "{rect:?}");
        }
        // An empty rectangle draws nothing, and is one D3D12 takes.
        let r = drawn(|r| vec![scissors(r, &[[4, 4, 4, 4]])]);
        assert_eq!(replay(&[&r], &mut Fake::default()).draws_made, 1);
    }

    #[test]
    fn a_single_range_is_one_handle_or_refused() {
        let range = |count: u32| {
            drawn(|r| {
                let mut range = targets(r, &[TARGET]);
                (range.count, range.single_range) = (count, true);
                vec![Command::RenderTargets(range)]
            })
        };
        assert_eq!(refusal(&range(2)), Unresolved::Targets);
        let mut host = Fake::default();
        assert_eq!(replay(&[&range(1)], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].targets, [held(TARGET, color_view())]);
    }

    #[test]
    fn a_depth_only_draw_has_no_targets() {
        let r = drawn(|r| vec![Command::RenderTargets(depth_only(r))]);
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert!(host.draws[0].targets.is_empty());
        assert_eq!(host.draws[0].depth, Some(held(DEPTH, depth_view())));
    }

    #[test]
    fn a_target_with_no_view_refuses_the_draw_after_a_root_view() {
        // A render target whose descriptor held nothing the host wrote.
        let unviewed = |r: &mut Recording| {
            let mut one = targets(r, &[TARGET]);
            one.views = Some(r.copy(&[0; ENTRY_BYTES]).unwrap());
            Command::RenderTargets(one)
        };
        assert_eq!(
            refusal(&drawn(|r| vec![unviewed(r)])),
            Unresolved::TargetView
        );
        // No entries at all, a depth view in a render target's place, and
        // a depth handle with no view.
        let missing = drawn(|r| {
            let mut one = targets(r, &[TARGET]);
            one.views = None;
            vec![Command::RenderTargets(one)]
        });
        assert_eq!(refusal(&missing), Unresolved::TargetView);
        let swapped = drawn(|r| {
            let mut one = targets(r, &[TARGET]);
            let depth = entry(&depth_view(), &texture_desc(DEPTH_FORMAT, 1, 1));
            one.views = Some(r.copy(&depth).unwrap());
            vec![Command::RenderTargets(one)]
        });
        assert_eq!(refusal(&swapped), Unresolved::TargetView);
        let bare_depth = drawn(|r| {
            let mut depth = depth_only(r);
            depth.depth_view = None;
            vec![Command::RenderTargets(depth)]
        });
        assert_eq!(refusal(&bare_depth), Unresolved::TargetView);
        // A root view is named over it, and it over a root constants
        // payload.
        let view = Command::GraphicsRootView {
            index: 0,
            address: 0x1000,
            kind: None,
        };
        assert_eq!(
            refusal(&drawn(|r| vec![unviewed(r), view])),
            Unresolved::RootView
        );
        let constants = drawn(|r| {
            let values = r.copy(&[0; 8]).unwrap();
            vec![
                unviewed(r),
                Command::GraphicsRootConstants { index: 1, values },
            ]
        });
        assert_eq!(refusal(&constants), Unresolved::TargetView);
    }

    #[test]
    fn a_clear_of_a_target_with_no_view_is_refused() {
        let mut r = Recording::new();
        let unviewed = r.copy(&[0; ENTRY_BYTES]).unwrap();
        let Command::ClearRenderTarget { color, rects, .. } = clear(&mut r, &[]) else {
            unreachable!()
        };
        r.push(Command::ClearRenderTarget {
            handle: TARGET,
            color,
            rects,
            view: unviewed,
        });
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.clears_refused.of(Unresolved::TargetView), 1);
        assert!(host.clears.is_empty());
    }

    #[test]
    fn a_draw_carries_the_stencil_reference_bound_before_it() {
        let r = drawn(|_| vec![Command::StencilRef(0xff)]);
        let mut host = Fake::default();
        assert_eq!(replay(&[&r], &mut host).draws_made, 1);
        assert_eq!(host.draws[0].stencil_ref, 0xff);
        let r = drawn(|_| Vec::new());
        let mut host = Fake::default();
        replay(&[&r], &mut host);
        assert_eq!(host.draws[0].stencil_ref, 0, "a new list's");
    }

    #[test]
    fn a_stencil_clear_of_a_depth_target_reaches_the_host() {
        let mut r = Recording::new();
        let depth = entry(&depth_view(), &texture_desc(DEPTH_FORMAT, 1, 1));
        let view = r.copy(&depth).unwrap();
        r.push(Command::ClearDepthStencil {
            handle: DEPTH,
            flags: 2,
            depth: 0,
            stencil: 7,
            view,
        });
        // A render target view is no depth target.
        let colour = color_entries(&mut r, 1);
        r.push(Command::ClearDepthStencil {
            handle: TARGET,
            flags: 2,
            depth: 0,
            stencil: 7,
            view: colour,
        });
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(executed.clears_made, 1);
        assert_eq!(executed.clears_refused.of(Unresolved::TargetView), 1);
        let [made] = host.stencil_clears[..] else {
            panic!("{:?}", host.stencil_clears);
        };
        assert_eq!((made.target.handle, made.stencil), (DEPTH, 7));
        assert_eq!(made.target.view.resource, DEPTH_RESOURCE);
        // After a mark it is refused as marked.
        r.mark(1);
        r.push(Command::ClearDepthStencil {
            handle: DEPTH,
            flags: 2,
            depth: 0,
            stencil: 7,
            view,
        });
        let executed = replay(&[&r], &mut Fake::default());
        assert_eq!(executed.clears_refused.of(Unresolved::Marked), 1);
        assert_eq!(refuse_all(&[&r]).clears_refused.of(Unresolved::Host), 1);
    }

    #[test]
    fn state_does_not_cross_lists() {
        let first = drawn(|_| Vec::new());
        let mut second = Recording::new();
        second.push(DRAW);
        let mut host = Fake::default();
        let executed = replay(&[&first, &second], &mut host);
        assert_eq!(executed.draws_made, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::State), 1);
        assert_eq!(host.draws.len(), 1);
    }

    #[test]
    fn an_undescribed_pipeline_refuses_the_draws_after_it() {
        let r = drawn(|_| vec![Command::NoPipeline]);
        assert_eq!(refusal(&r), Unresolved::State);
    }

    #[test]
    fn a_whole_target_clear_reaches_the_host_before_any_bind() {
        let mut r = Recording::new();
        let whole = clear(&mut r, &[]);
        r.push(whole);
        let rects = clear(&mut r, &[0; RECT_BYTES]);
        r.push(rects);
        let view = color_entries(&mut r, 1);
        r.push(Command::ClearRenderTarget {
            handle: TARGET,
            color: Span { start: 0, len: 12 },
            rects: Span::default(),
            view,
        });
        r.push(Command::ClearRenderTarget {
            handle: TARGET,
            color: Span {
                start: 1 << 16,
                len: CLEAR_COLOR_BYTES,
            },
            rects: Span::default(),
            view,
        });
        let mut host = Fake::default();
        let executed = replay(&[&r], &mut host);
        assert_eq!(
            host.clears,
            [Clear {
                target: held(TARGET, color_view()),
                color: COLOUR
            }]
        );
        assert_eq!(executed.clears_made, 1);
        assert_eq!(executed.clears_refused.of(Unresolved::Rectangles), 1);
        assert_eq!(executed.clears_refused.of(Unresolved::Payload), 2);
        assert_eq!(executed.clears_refused.total(), 3);
        assert_eq!(executed.draws_refused, Tally::default());
    }

    #[test]
    fn a_host_answer_is_counted_under_its_reason() {
        let mut r = drawn(|_| Vec::new());
        r.push(DRAW);
        r.push(DRAW);
        r.push(DRAW);
        let whole = clear(&mut r, &[]);
        r.push(whole);
        r.push(whole);
        let mut host = Fake {
            draw_answers: vec![
                Ok(Made {
                    waited: true,
                    approximate: true,
                    fetch_assumed: true,
                    interpolation_assumed: true,
                    placeholder: false,
                    loaded: true,
                    footprint_assumed: false,
                    store_depth_assumed: true,
                    vertex_store_assumed: false,
                    mesh_launch_assumed: false,
                    mesh_indirect_assumed: false,
                }),
                Err(Unresolved::Topology),
                Ok(Made {
                    waited: false,
                    approximate: true,
                    fetch_assumed: false,
                    interpolation_assumed: false,
                    placeholder: true,
                    loaded: false,
                    footprint_assumed: true,
                    store_depth_assumed: false,
                    vertex_store_assumed: true,
                    mesh_launch_assumed: false,
                    mesh_indirect_assumed: false,
                }),
                Err(Unresolved::Arguments),
            ],
            clear_answers: vec![Err(Unresolved::Targets), Ok(())],
            ..Fake::default()
        };
        let executed = replay(&[&r], &mut host);
        assert_eq!((executed.draws_made, executed.draws_waited), (2, 1));
        assert_eq!(
            (executed.draws_approximate, executed.draws_placeholder),
            (2, 1)
        );
        assert_eq!(
            (executed.draws_loaded, executed.draws_footprint_assumed),
            (1, 1)
        );
        assert_eq!(executed.draws_store_depth_assumed, 1);
        assert_eq!(executed.draws_vertex_store_assumed, 1);
        assert_eq!(executed.draws_fetch_assumed, 1);
        assert_eq!(executed.draws_interpolation_assumed, 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Topology), 1);
        assert_eq!(executed.draws_refused.of(Unresolved::Arguments), 1);
        assert_eq!(executed.draws_refused.total(), 2);
        assert_eq!(executed.clears_made, 1);
        assert_eq!(executed.clears_refused.of(Unresolved::Targets), 1);
        assert_eq!(executed.clears_refused.total(), 1);
        assert_eq!((host.draws.len(), host.clears.len()), (4, 2));
    }

    #[test]
    fn a_gpu_that_replays_nothing_refuses_all_of_several_lists() {
        let mut first = drawn(|_| Vec::new());
        let whole = clear(&mut first, &[]);
        first.push(whole);
        let second = drawn(|_| Vec::new());
        let applied = barrier(&mut first, &[[6, 2], [2, 6]]);
        first.push(applied);
        push_copy(&mut first, &texture_copy());
        let executed = refuse_all(&[&first, &second]);
        assert_eq!(executed.draws_refused.of(Unresolved::Host), 2);
        assert_eq!(executed.clears_refused.of(Unresolved::Host), 1);
        assert_eq!(executed.barriers_refused.of(Unresolved::Host), 2);
        assert_eq!(executed.copies_refused.of(Unresolved::Host), 1);
        assert_eq!(
            (
                executed.draws_made,
                executed.draws_waited,
                executed.clears_made,
                executed.copies_made
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(refuse_all(&[]), Executed::default());
    }

    #[test]
    fn a_gpu_memory_refuses_every_list_and_shows_no_frame_by_default() {
        #[derive(Debug)]
        struct Plain;
        impl crate::GpuMemory for Plain {
            fn commit(&self, _address: u64, _len: u64) -> Result<(), String> {
                Ok(())
            }
        }
        let mut r = drawn(|_| Vec::new());
        r.push(DRAW);
        let whole = clear(&mut r, &[]);
        r.push(whole);
        let executed = crate::GpuMemory::execute(&Plain, &[&r]);
        assert_eq!(executed.draws_refused.of(Unresolved::Host), 2);
        assert_eq!(executed.clears_refused.of(Unresolved::Host), 1);
        assert_eq!(
            (executed.draws_made, executed.clears_made),
            (0, 0),
            "{executed:?}"
        );
        assert!(crate::GpuMemory::frame(&Plain).is_none());
        assert!(!crate::GpuMemory::replays_lists(&Plain));
    }

    #[test]
    fn a_failed_host_made_nothing_it_can_show() {
        let mut executed = Executed {
            draws_made: 3,
            draws_waited: 2,
            clears_made: 1,
            barriers_made: 4,
            draws_approximate: 3,
            draws_fetch_assumed: 1,
            draws_interpolation_assumed: 1,
            draws_rectangle_cull_assumed: 1,
            draws_placeholder: 2,
            draws_loaded: 2,
            draws_footprint_assumed: 2,
            draws_store_depth_assumed: 2,
            draws_vertex_store_assumed: 2,
            stops_reached: 4,
            step_limits_hit: 2,
            slots_in_no_commit: 2,
            heap_records_partly: 1,
            heap_record_regions: 3,
            heap_records_not_given: 2,
            regions_learned_from_stop: 1,
            ..Executed::default()
        };
        executed.draws_refused.add(Unresolved::State);
        executed.clears_refused.add(Unresolved::Rectangles);
        let failed = executed.host_failed();
        assert_eq!(
            (failed.draws_made, failed.draws_waited, failed.clears_made),
            (0, 0, 0)
        );
        assert_eq!(
            [
                failed.draws_approximate,
                failed.draws_fetch_assumed,
                failed.draws_interpolation_assumed,
                failed.draws_rectangle_cull_assumed,
                failed.draws_placeholder,
                failed.draws_loaded,
                failed.draws_footprint_assumed,
                failed.draws_store_depth_assumed,
                failed.draws_vertex_store_assumed,
                failed.stops_reached,
                failed.step_limits_hit,
                failed.slots_in_no_commit,
                failed.heap_records_partly,
                failed.heap_record_regions,
                failed.heap_records_not_given,
                failed.regions_learned_from_stop
            ],
            [0; 16],
            "nothing counted for work not shown to have run"
        );
        assert_eq!(failed.draws_refused.of(Unresolved::Host), 3);
        assert_eq!(failed.draws_refused.of(Unresolved::State), 1);
        assert_eq!(failed.clears_refused.of(Unresolved::Host), 1);
        assert_eq!(failed.clears_refused.of(Unresolved::Rectangles), 1);
        assert_eq!(failed.draws_refused.total(), 4);
        assert_eq!(failed.barriers_made, 0);
        assert_eq!(failed.barriers_refused.of(Unresolved::Host), 4);
    }
}
