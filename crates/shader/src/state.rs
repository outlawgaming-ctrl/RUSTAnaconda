//! A wave's state as the lowered shader holds it: one run of dwords per
//! wave in a buffer, the scalar registers first, then the status the shader
//! leaves, then each VGPR, attribute and export target the program names.

use anaconda_rdna::Export;
use anaconda_wave::access::DWORD_BITS;
use anaconda_wave::export::{Exported, Kind, SOURCES};
use anaconda_wave::fetch::Buffer;
use anaconda_wave::image::Texture;
use anaconda_wave::input::Param;
use anaconda_wave::memory::Memory;
use anaconda_wave::sdwa::Field;
use anaconda_wave::{Error, Wave64, LANES, SGPRS};
use std::fmt;
use std::iter;

/// Dwords in a 64-bit register.
const PAIR_DWORDS: usize = 2;

/// VCC's low dword, after the SGPRs; its high dword follows.
pub(crate) const VCC: usize = SGPRS;
/// EXEC's low dword; its high dword follows.
pub(crate) const EXEC: usize = VCC + PAIR_DWORDS;
/// M0.
pub(crate) const M0: usize = EXEC + PAIR_DWORDS;
/// SCC: 0 or 1.
pub(crate) const SCC: usize = M0 + 1;
/// How the wave's run ended (see [`Status`]).
pub(crate) const STATUS: usize = SCC + 1;
/// The dword offset the run ended at.
pub(crate) const AT: usize = STATUS + 1;
/// Instructions run.
pub(crate) const STEPS: usize = AT + 1;
/// The primitive mask the wave was launched with.
pub(crate) const PRIM_MASK: usize = STEPS + 1;
/// A bit for each kind of export target whose `done` export was made (see
/// [`done_bit`]).
pub(crate) const EXPORTS_DONE: usize = PRIM_MASK + 1;
/// Whether the wave made its allocation request: 0 or 1.
pub(crate) const ALLOC_SENT: usize = EXPORTS_DONE + 1;
/// M0 at the allocation request (`Wave64::alloc`); 0 with none.
pub(crate) const ALLOC: usize = ALLOC_SENT + 1;
/// Whether half floats and doubles round toward zero
/// (`Wave64::half_toward_zero`): 0 or 1.
pub(crate) const HALF_TOWARD_ZERO: usize = ALLOC + 1;
/// The first slot's first dword. Every offset after the scalar head,
/// the launch block's tail too, follows from it.
pub(crate) const SLOTS: usize = HALF_TOWARD_ZERO + 1;

/// The bit of [`EXPORTS_DONE`] for `kind`.
pub(crate) fn done_bit(kind: Kind) -> u32 {
    1 << kind as u32
}

/// An export slot's dwords: its flags (see [`ExportFlags`]), the lanes
/// active (two dwords), then each source's dword by lane the state holds.
pub(crate) struct ExportSlot;

impl ExportSlot {
    /// The lanes active, low dword; the high dword follows.
    pub(crate) const LANES_AT: usize = 1;
    /// Source 0's lane 0; each source takes a dword for each lane held.
    pub(crate) const VALUES_AT: usize = 3;

    /// Dwords of the slot in a state that holds `lanes` lanes.
    const fn dwords(lanes: usize) -> usize {
        Self::VALUES_AT + SOURCES * lanes
    }
}

/// The bits of an export slot's flags dword.
pub(crate) struct ExportFlags;

impl ExportFlags {
    /// The target was exported.
    pub(crate) const WRITTEN: u32 = 1;
    /// The instruction's four enable bits start here.
    pub(crate) const ENABLE_SHIFT: u32 = 1;
    pub(crate) const COMPR: u32 = 1 << 5;
    pub(crate) const DONE: u32 = 1 << 6;
    pub(crate) const VM: u32 = 1 << 7;

    /// The flags of an export with fields `how`.
    pub(crate) fn of(how: &Export) -> u32 {
        let bits = [
            (how.compr, Self::COMPR),
            (how.done, Self::DONE),
            (how.vm, Self::VM),
        ];
        let set = bits
            .iter()
            .filter(|(on, _)| *on)
            .fold(0, |all, (_, bit)| all | bit);
        Self::WRITTEN | u32::from(how.enable) << Self::ENABLE_SHIFT | set
    }

    /// The fields of export target `target` with flags `flags`; `None`
    /// when it was not exported.
    fn how(target: u8, flags: u32) -> Option<Export> {
        const ENABLE: u32 = 0xf;
        (flags & Self::WRITTEN != 0).then_some(Export {
            target,
            enable: (flags >> Self::ENABLE_SHIFT & ENABLE) as u8,
            compr: flags & Self::COMPR != 0,
            done: flags & Self::DONE != 0,
            vm: flags & Self::VM != 0,
        })
    }
}

/// What a program names that has state of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// A VGPR: a dword for each lane held.
    Vgpr(u8),
    /// A channel of an attribute a pixel shader reads, by its number, its
    /// channel and which of its per-primitive values (P0, P10 or P20): a
    /// dword for each lane held.
    Attribute(u8, u8, Param),
    /// The half float in one word of a channel of an attribute, by the same
    /// and the word, for a program that interpolates the attribute as half
    /// floats: a dword for each lane held, its high word 0.
    HalfAttribute(u8, u8, Param, Field),
    /// An export target, by number (see [`ExportSlot`]).
    Export(u8),
    /// A screen derivative of the barycentrics a pixel is launched with,
    /// by its place in `anaconda_wave::image::DERIVATIVES` order (dI/dx,
    /// dJ/dx, dI/dy, dJ/dy): a dword for each lane held. Only a program
    /// whose image sample takes its footprint from them has these.
    Derivative(u8),
}

impl Slot {
    /// Dwords of the slot's state where `lanes` lanes are held.
    fn dwords(self, lanes: usize) -> usize {
        match self {
            Slot::Vgpr(_) | Slot::Attribute(..) | Slot::HalfAttribute(..) | Slot::Derivative(_) => {
                lanes
            }
            Slot::Export(_) => ExportSlot::dwords(lanes),
        }
    }
}

/// The status dword's values other than the number of a stop reason, which
/// counts from 1.
pub(crate) struct Status;

impl Status {
    /// The program ran to `s_endpgm`.
    pub(crate) const ENDED: u32 = 0;
    /// What [`Layout::store`] writes: the shader has not run the wave.
    pub(crate) const NOT_RUN: u32 = u32::MAX;
    /// The step limit was reached.
    pub(crate) const STEP_LIMIT: u32 = u32::MAX - 1;
    /// Still running: the shader's loop variable, and a compute group's
    /// wave between its turns (§12.4 step 35); never left once the entry
    /// ends.
    pub(crate) const RUNNING: u32 = u32::MAX - 2;
    /// The program counter named no instruction the shader has: what a
    /// turn's status starts as, before the counter's case replaces it.
    /// Every counter the shader sets has a case, so this is never stored
    /// either.
    pub(crate) const NO_CASE: u32 = u32::MAX - 3;
    /// A wave of a compute group ran `s_barrier` and waits for its
    /// group's other waves (§12.4 step 35): the compute group entry runs
    /// it on, so this is never left once that entry ends. `Lowered::hlsl`,
    /// which runs a wave alone, leaves it there: `Lowered::outcome` reads
    /// it as the barrier refused.
    pub(crate) const AT_BARRIER: u32 = u32::MAX - 4;
}

/// The launch block's tail (docs/shader-draw-form.md §9.6), after its
/// scalar head of [`SLOTS`] dwords: first the header of the first memory
/// region a shader reads as `memory` (t0), [`REGION_DWORDS`] long: its
/// base address as a pair, then its dwords' count.
pub(crate) const LAUNCH_REGION: usize = SLOTS;
/// Dwords of the region header.
pub(crate) const REGION_DWORDS: usize = 3;
/// Then the header of the vertex buffer a draw fetches from,
/// [`BUFFER_DWORDS`] long: its address as a pair, its stride in bytes
/// ([`BUFFER_STRIDE`]), then its vertices' count
/// ([`BUFFER_VERTICES`]). All zero for a draw with no fetch; the
/// lowered fetch reads it (`emit.rs`, vertex fetch 6b). Those of a draw that
/// fetches from more end its block ([`launch_buffer`]).
pub(crate) const LAUNCH_BUFFER: usize = LAUNCH_REGION + REGION_DWORDS;
/// The stride in a buffer header.
pub(crate) const BUFFER_STRIDE: usize = PAIR_DWORDS;
/// The vertices' count in a buffer header.
pub(crate) const BUFFER_VERTICES: usize = BUFFER_STRIDE + 1;
/// Dwords of a buffer header.
const BUFFER_DWORDS: usize = BUFFER_VERTICES + 1;
/// Then where the block's two lists of images start, 0 for none: that of
/// the vertex entry, the mesh pass's compute entry or the compute entry,
/// then that of the pixel entry of the same draw ([`give_images`]).
pub(crate) const LAUNCH_IMAGES: usize = LAUNCH_BUFFER + BUFFER_DWORDS;
/// How many lists.
const IMAGE_LISTS: usize = 2;
/// Dwords of a T#.
pub(crate) const T_DWORDS: usize = 8;
/// Dwords an image takes in its list: the T# words the host checked it
/// against, then its width and height, all zero for one not given. An
/// access runs only for exactly those words (`emit.rs`).
pub(crate) const IMAGE_DWORDS: usize = T_DWORDS + 2;
/// Then the header of the second memory region a shader reads as
/// `memory1` (t3), shaped as the first's ([`LAUNCH_REGION`]): the title
/// region of the draw's first descriptor table, when that is not the
/// first region, or the second of a list of regions
/// ([`Layout::wide_launch`]), which starts with the same two. All zero
/// with none.
pub(crate) const LAUNCH_REGION1: usize = LAUNCH_IMAGES + IMAGE_LISTS;
/// The SRV register (`t3`) of `memory1`, the second region's dwords.
pub const MEMORY1_REGISTER: u8 = 3;
/// Then the number of the first group a mesh or compute pass runs: a
/// mesh pass's compute entry's thread `x` runs wave `x % 2` of group
/// `first + x / 2` ([`Lowered::mesh_waves`](crate::Lowered::mesh_waves),
/// docs/shader-draw-form.md §12.3), a compute pass's runs group
/// `first + x` ([`Lowered::compute_waves`](crate::Lowered::compute_waves)).
/// 0 for every other draw or dispatch. After the second region's header,
/// so the offsets before it did not move.
pub(crate) const LAUNCH_FIRST_GROUP: usize = LAUNCH_REGION1 + REGION_DWORDS;
/// Then the SGPR a compute pass's waves are given their group's numbers
/// from (`anaconda_wave::compute::launch_wave`); 0 for every other draw or
/// dispatch, which reads no such number.
pub(crate) const LAUNCH_GROUP_SGPR: usize = LAUNCH_FIRST_GROUP + 1;
/// Then the header of the third memory region, shaped as the first's
/// ([`LAUNCH_REGION`]): a compute program's `memory2`
/// ([`WRITABLE_MEMORY2_REGISTER`](crate::WRITABLE_MEMORY2_REGISTER)),
/// which holds the buffers its table slots name that neither of the
/// first two holds, or that of a mesh shader's waves or a wide vertex or
/// pixel entry. All zero for a plain draw with no wide entry, which is
/// given two regions, and for a dispatch or another draw given fewer than
/// three. After the
/// group's SGPR, so the offsets before it did not move. The block of a
/// wide compute entry or a wide draw ([`COMPUTE_REGIONS`]) goes on with
/// the header of each region after the third, in order
/// ([`launch_region`]). A compute pass's block ends with its dispatch's
/// groups in x and in y, after its entry's last region, and a wide one's
/// then with its learned commits ([`LAUNCH_LEARNED`]); a wide draw's with
/// how many of its regions answer a 32-bit address (§12.4 step 86), which
/// of them an entry that stores may write ([`give_written`]), and the
/// headers of the vertex buffers after its first ([`launch_buffer`]).
pub(crate) const LAUNCH_REGION2: usize = LAUNCH_GROUP_SGPR + 1;
/// Where the rest of the tail starts: a compute entry's holds its
/// dispatch's groups, then a wide one's its learned commits, and a wide
/// draw's its low regions' count, the region it may write and its later
/// vertex buffers, after its last region's header. The lists of images come
/// after all else ([`give_images`]).
pub(crate) const LAUNCH_END: usize = LAUNCH_REGION2 + REGION_DWORDS;

/// The memory regions a compute program's waves are given at most:
/// `memory` to `memory7`, by its wide entry
/// ([`lower_compute_wide`](crate::lower_compute_wide)), made only for a
/// program whose dispatch wants more than [`COMPUTE_REGIONS_FIRST`]; and
/// those every mesh shader's waves are given
/// ([`lower_mesh`](crate::lower_mesh)) and a vertex or pixel entry whose
/// launch names the table of a root parameter other than 0 or the view
/// heap, or which stores, or a vertex's that fetches from several buffers
/// ([`LaneLaunch::wide`](crate::LaneLaunch::wide)). A draw's other entries
/// read the first two.
pub const COMPUTE_REGIONS: usize = 8;
/// The memory regions a compute program's entry is given until a
/// dispatch of it wants more ([`Layout::compute_launch`]): `memory`,
/// `memory1` and `memory2`.
pub const COMPUTE_REGIONS_FIRST: usize = 3;

/// The held commits of its program a wide compute entry reads at most
/// through its table after its regions: those its earlier stops named
/// (docs/shader-draw-form.md §12.4 step 123).
pub const COMPUTE_LEARNED: usize = 256;
/// The held commits a draw's entry that learns
/// ([`LaneLaunch::learns`](crate::LaneLaunch::learns)) reads at most so:
/// those any draw's stops named (step 134).
pub const DRAWS_LEARNED: usize = 1024;
// The search for one halves its step down to 1, which reaches each of a power
// of two and no more.
const _: () = assert!(COMPUTE_LEARNED.is_power_of_two() && DRAWS_LEARNED.is_power_of_two());
/// Where a wide compute entry's launch block holds its [`learned_list`],
/// after its dispatch's groups in x and in y.
pub(crate) const LAUNCH_LEARNED: usize = launch_region(COMPUTE_REGIONS) + 2;

/// Where region `n`'s header ([`REGION_DWORDS`] long) starts in the
/// launch block: [`LAUNCH_REGION`], [`LAUNCH_REGION1`], then the third and
/// each after it in order from [`LAUNCH_REGION2`]. For `n` the count of an
/// entry's regions, where a compute entry's dispatch's groups in x and in y
/// are, or how many regions of a wide draw answer a 32-bit address.
pub(crate) const fn launch_region(n: usize) -> usize {
    match n {
        0 => LAUNCH_REGION,
        1 => LAUNCH_REGION1,
        n => LAUNCH_REGION2 + (n - 2) * REGION_DWORDS,
    }
}

/// Where a wide draw's launch block says which of its regions an entry that
/// stores may write, one more than its place, or 0 for none
/// ([`give_written`]): after its low regions' count.
pub(crate) const LAUNCH_WRITTEN: usize = launch_region(COMPUTE_REGIONS) + 1;

/// Where the header of vertex buffer `n` of a draw starts in its launch
/// block: [`LAUNCH_BUFFER`], then, for a wide draw, each after it in order
/// from [`LAUNCH_WRITTEN`] on (docs/shader-draw-form.md §12.4 step 141).
pub(crate) const fn launch_buffer(n: usize) -> usize {
    match n {
        0 => LAUNCH_BUFFER,
        n => LAUNCH_WRITTEN + 1 + (n - 1) * BUFFER_DWORDS,
    }
}

/// The header a launch block holds for `buffer`.
fn buffer_header(buffer: &Buffer) -> [u32; BUFFER_DWORDS] {
    let address = buffer.address();
    [
        address as u32,
        (address >> DWORD_BITS) as u32,
        buffer.stride(),
        buffer.vertices(),
    ]
}

/// The memory region a draw or dispatch reads as `memory` (t0): what the
/// launch block's tail says of it. The binding itself holds the region's
/// dwords raw ([`memory_image`]), as title memory in place does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The console address of the region's first dword.
    pub base: u64,
    /// The dwords a shader may read there.
    pub dwords: u32,
}

impl Region {
    /// The region of `memory`, as the interpreter reads it.
    ///
    /// Panics when the memory has 2^32 dwords or more.
    pub fn of(memory: &Memory) -> Region {
        let dwords = u32::try_from(memory.dwords.len()).expect("fewer than 2^32 dwords");
        Region {
            base: memory.base,
            dwords,
        }
    }

    /// No region: no read reaches the buffer bound for it.
    pub const NONE: Region = Region { base: 0, dwords: 0 };

    /// The header the launch block's tail holds for the region.
    fn header(self) -> [u32; REGION_DWORDS] {
        [
            self.base as u32,
            (self.base >> DWORD_BITS) as u32,
            self.dwords,
        ]
    }
}

/// The primitive mask a replayed draw's waves are launched with. Its
/// format is never decoded (docs/shader-draw-form.md §4, "Primitive
/// mask"): any value works while the launch SGPR, M0 and `PRIM_MASK` hold
/// the same one. Not 0, so a block that misses it reads as wrong.
pub const DRAW_PRIM_MASK: u32 = 0x0000_a5a5;

/// The launch block of a replayed draw (§9.9 step 8) whose entries take
/// each `(sgpr, value)` of `sgprs` and the primitive mask in
/// `s[prim_mask_sgpr]` (none for a draw with no pixel stage), read
/// `regions` as `memory` and `memory1` ([`Layout::launch`]) and fetch their
/// vertices from `buffer` (all zero with none). Every other SGPR is 0. The
/// scalar head does not depend on the program's layout, as
/// [`Layout::launch`] keeps only the head.
///
/// Panics when an SGPR is past the file, which
/// [`anaconda_pipeline::launch::combined`] refuses.
pub fn draw_launch(
    sgprs: &[(u8, u32)],
    prim_mask_sgpr: Option<u8>,
    regions: [Region; 2],
    buffer: Option<&Buffer>,
) -> Vec<u32> {
    Layout::default().launch(&launched(sgprs, prim_mask_sgpr), regions, buffer)
}

/// Gives `blocks`, `count` launch blocks of one length, the images their
/// entries' accesses name, listed once after the last of them: `first`
/// those of the vertex entry, the mesh pass's compute entry or the compute
/// entry, `pixel` those of the pixel entry, each in the order of its
/// program's images ([`Lowered::images`](crate::Lowered::images)) by the T#
/// words of the image bound, or `None` for one not given. An entry whose
/// program names an image must be given them all: its accesses read their
/// places in the list.
pub fn give_images(
    blocks: &mut Vec<u32>,
    count: usize,
    first: &[Option<[u32; 8]>],
    pixel: &[Option<[u32; 8]>],
) {
    let heads = blocks.len();
    for (list, images) in [first, pixel].into_iter().enumerate() {
        if images.is_empty() {
            continue;
        }
        // From each block's own start, where its entry finds it bound.
        let at = blocks.len();
        for block in (0..count).map(|n| n * (heads / count)) {
            blocks[block + LAUNCH_IMAGES + list] = (at - block) as u32;
        }
        for image in images {
            let words = image.unwrap_or_default();
            // An access reads the depth of its T#'s own fields.
            let [width, height, _] = image.map_or([0; 3], |t| Texture::of(t).level_size());
            blocks.extend(words);
            blocks.extend([width, height]);
        }
    }
}

/// Tells an entry that stores
/// ([`LaneLaunch::stores`](crate::LaneLaunch::stores)) the place among the
/// regions of `block`, [`wide_draw_launch`]'s, of the one it may write. A
/// block says there is none until then.
pub fn give_written(block: &mut [u32], region: usize) {
    block[LAUNCH_WRITTEN] = region as u32 + 1;
}

/// The list of `learned` commits an entry searches, sorted by base: how many,
/// then each one's header, as a region's, and for none the header of no
/// region. A wide compute entry's ends its launch block; a draw's is a buffer
/// of its own, which every draw reads.
///
/// Panics when they are more than an entry of `most` reads
/// ([`COMPUTE_LEARNED`], [`DRAWS_LEARNED`]).
pub fn learned_list(learned: &[Region], most: usize) -> Vec<u32> {
    assert!(
        learned.len() <= most,
        "{} learned commits: the entry reads {most}",
        learned.len()
    );
    // The search reads the first header before its test of the count.
    let none = learned.is_empty().then_some(&Region::NONE);
    let headers = learned
        .iter()
        .chain(none)
        .flat_map(|commit| commit.header());
    iter::once(learned.len() as u32).chain(headers).collect()
}

/// The launch block of one pass of a replayed mesh draw
/// (docs/shader-draw-form.md §12.4 step 4) whose first group is
/// `first_group`, which has no vertex `buffers`, or of a plain draw with a
/// wide entry (step 93), whose first group is 0: [`draw_launch`]'s, as
/// [`Layout::wide_launch`] makes it. The compute entry's waves and the
/// assembly and pixel entries of the pass's draw all read it.
///
/// Panics as [`draw_launch`] and [`Layout::wide_launch`] do.
pub fn wide_draw_launch(
    sgprs: &[(u8, u32)],
    prim_mask_sgpr: Option<u8>,
    regions: &[Region],
    low: usize,
    buffers: &[Buffer],
    first_group: u32,
) -> Vec<u32> {
    let wave = launched(sgprs, prim_mask_sgpr);
    Layout::default().wide_launch(&wave, regions, low, buffers, first_group)
}

/// The dwords each launch block of [`compute_pass_launches`] starts at a
/// multiple of: the 16 bytes D3D12 aligns a raw buffer's view to.
const LAUNCH_ALIGN_DWORDS: usize = 4;

/// The launch blocks of the passes of a replayed compute dispatch (compute
/// replay plan C4) whose first groups are `first_groups`, one after the
/// other, and the dwords from one to the next: written as one piece, so a
/// dispatch there is no room for takes none (docs/shader-draw-form.md §12.4
/// step 82). Each has each `(sgpr, value)` of `sgprs`, every other register
/// 0, the `regions` (as many as its entry's), the SGPR `group_sgpr` its
/// groups' numbers start at, the dispatch's `groups` and a wide entry's
/// `learned` commits, as [`Layout::compute_launch`] makes it.
///
/// Panics when an SGPR is past the file, or as that does.
pub fn compute_pass_launches(
    sgprs: &[(u8, u32)],
    regions: &[Region],
    first_groups: impl Iterator<Item = u32>,
    group_sgpr: u8,
    groups: [u32; 3],
    learned: &[Region],
) -> (Vec<u32>, usize) {
    let mut wave = Wave64::new();
    for &(sgpr, value) in sgprs {
        wave.sgprs[usize::from(sgpr)] = value;
    }
    let layout = Layout::default();
    let mut block = layout.compute_launch(&wave, regions, 0, group_sgpr, groups, learned);
    block.resize(block.len().next_multiple_of(LAUNCH_ALIGN_DWORDS), 0);
    let mut blocks = Vec::new();
    for first_group in first_groups {
        block[LAUNCH_FIRST_GROUP] = first_group;
        blocks.extend_from_slice(&block);
    }
    (blocks, block.len())
}

/// The wave a replayed draw's launch block is made of: each `(sgpr,
/// value)` of `sgprs`, the primitive mask in `s[prim_mask_sgpr]` if any,
/// M0 and `PRIM_MASK`, every other register 0. M0 and `PRIM_MASK` are set
/// even with no mask SGPR: only a pixel entry reads them, and the block's
/// layout stays one.
fn launched(sgprs: &[(u8, u32)], prim_mask_sgpr: Option<u8>) -> Wave64 {
    let mut wave = Wave64::new();
    for &(sgpr, value) in sgprs {
        wave.sgprs[usize::from(sgpr)] = value;
    }
    if let Some(sgpr) = prim_mask_sgpr {
        wave.sgprs[usize::from(sgpr)] = DRAW_PRIM_MASK;
    }
    wave.m0 = DRAW_PRIM_MASK;
    wave.prim_mask = DRAW_PRIM_MASK;
    wave
}

// The launch map's SGPR file is the wave's.
const _: () = assert!(anaconda_pipeline::launch::SGPR_FILE as usize == SGPRS);

/// What a lowered shader binds as `memory` for waves given `memory`: the
/// dwords, raw, with no header (the header is in the launch block's tail,
/// [`Layout::launch`]). One zero dword for an empty memory, so there is
/// always a buffer to bind; the header's count of 0 lets no read reach it.
pub fn memory_image(memory: &Memory) -> Vec<u32> {
    if memory.dwords.is_empty() {
        return vec![0];
    }
    memory.dwords.clone()
}

/// Why a wave's state holds no finished run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The program stopped as it does on the reference interpreter: at an
    /// instruction it refuses, a word that does not decode, a branch
    /// outside the program, or the step limit.
    Program(Error),
    /// The program reached an instruction the interpreter runs and the
    /// translator has no lowering for yet.
    NotLowered {
        /// Dword offset of the instruction.
        offset: usize,
        /// The instruction as llvm-mc prints it.
        instruction: String,
    },
    /// The shader has not run this wave: its status is as
    /// [`Layout::store`] left it.
    NotRun,
    /// A status the shader does not write: not this program's state.
    BadStatus(u32),
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stop::Program(e) => write!(f, "{e}"),
            Stop::NotLowered {
                offset,
                instruction,
            } => write!(f, "dword {offset}: {instruction}: not lowered yet"),
            Stop::NotRun => f.write_str("the shader has not run this wave"),
            Stop::BadStatus(status) => write!(f, "status {status:#x} is none the shader writes"),
        }
    }
}

impl std::error::Error for Stop {}

/// Where a lowered program keeps a wave's registers.
///
/// Only the VGPRs, attributes and export targets the program names have
/// state, so a wave costs what its program uses rather than all 256
/// registers. They are laid out in the order the program first names them,
/// so one keeps its place when a later one is added.
///
/// The state holds the lanes the wave is launched with, from lane 0: all
/// of its size's, or fewer in the draw form (`lower_lanes`). The other
/// lanes of such a wave are never active, so they have nothing to hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// What has state, in state order.
    slots: Vec<Slot>,
    /// Lanes held.
    lanes: usize,
}

impl Default for Layout {
    /// The layout of a wave launched whole.
    fn default() -> Self {
        Layout::holding(LANES)
    }
}

impl Layout {
    /// A layout with no slot yet, for waves launched with `lanes` lanes.
    ///
    /// Panics unless that is 1 to 64 lanes.
    pub(crate) fn holding(lanes: usize) -> Layout {
        assert!(
            (1..=LANES).contains(&lanes),
            "a wave is launched with 1 to {LANES} lanes, not {lanes}"
        );
        Layout {
            slots: Vec::new(),
            lanes,
        }
    }

    /// Lanes of a wave the state holds: the lanes it is launched with.
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Dwords of one wave's state.
    pub fn wave_dwords(&self) -> usize {
        let slots = self.slots.iter().map(|slot| slot.dwords(self.lanes));
        SLOTS + slots.sum::<usize>()
    }

    /// What the program names, in the order its state is laid out.
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    /// The first dword of `slot`'s state; it gets state if it had none.
    pub(crate) fn slot(&mut self, slot: Slot) -> usize {
        if !self.slots.contains(&slot) {
            self.slots.push(slot);
        }
        self.placed()
            .find(|(s, _)| *s == slot)
            .map(|(_, at)| at)
            .expect("placed")
    }

    /// Each slot with its first dword.
    pub(crate) fn placed(&self) -> impl Iterator<Item = (Slot, usize)> + '_ {
        self.slots.iter().scan(SLOTS, |at, slot| {
            let first = *at;
            *at += slot.dwords(self.lanes);
            Some((*slot, first))
        })
    }

    /// The first dword of `slot`'s state, if it has any.
    pub(crate) fn first(&self, slot: Slot) -> Option<usize> {
        self.placed().find(|(s, _)| *s == slot).map(|(_, at)| at)
    }

    /// The first dword of VGPR `reg`'s lanes; it gets state if it had none.
    pub(crate) fn vgpr(&mut self, reg: u8) -> usize {
        self.slot(Slot::Vgpr(reg))
    }

    /// Each slot with a dword for each lane held, with the state dword of
    /// its lane `lane`.
    fn by_lane(&self) -> impl Iterator<Item = (Slot, usize, usize)> + '_ {
        let slots = self
            .placed()
            .filter(|(slot, _)| !matches!(slot, Slot::Export(_)));
        slots.flat_map(|(slot, first)| (0..self.lanes).map(move |lane| (slot, lane, first + lane)))
    }

    /// The state dword of source `source`, lane `lane`, of the export slot
    /// at `first`.
    pub(crate) fn export_value(&self, first: usize, source: usize, lane: usize) -> usize {
        first + ExportSlot::VALUES_AT + source * self.lanes + lane
    }

    /// Each export target with its first dword.
    fn exports(&self) -> impl Iterator<Item = (u8, usize)> + '_ {
        self.placed().filter_map(|(slot, first)| match slot {
            Slot::Export(target) => Some((target, first)),
            _ => None,
        })
    }

    /// One wave's state from `wave`, marked as not run yet. Of a lane the
    /// state does not hold, nothing is stored.
    pub fn store(&self, wave: &Wave64) -> Vec<u32> {
        let mut state = vec![0; self.wave_dwords()];
        state[..SGPRS].copy_from_slice(&wave.sgprs);
        store_pair(&mut state, VCC, wave.vcc);
        store_pair(&mut state, EXEC, wave.exec);
        state[M0] = wave.m0;
        state[SCC] = u32::from(wave.scc);
        state[STATUS] = Status::NOT_RUN;
        state[PRIM_MASK] = wave.prim_mask;
        state[ALLOC_SENT] = u32::from(wave.alloc.is_some());
        state[ALLOC] = wave.alloc.unwrap_or(0);
        state[HALF_TOWARD_ZERO] = u32::from(wave.half_toward_zero);
        for (slot, lane, at) in self.by_lane() {
            state[at] = match slot {
                Slot::Vgpr(reg) => wave.vgpr(reg, lane),
                Slot::Attribute(attr, chan, param) => wave.attribute_param(attr, chan, param, lane),
                Slot::HalfAttribute(attr, chan, param, word) => {
                    word.read(wave.attribute_param(attr, chan, param, lane), false)
                }
                Slot::Derivative(k) => wave
                    .barycentric_derivatives()
                    .map_or(0, |lanes| lanes[lane][usize::from(k)]),
                Slot::Export(_) => unreachable!("an export has no lanes of its own"),
            };
        }
        for (target, first) in self.exports() {
            let Some(exported) = wave.exports.get(&target) else {
                continue;
            };
            state[first] = ExportFlags::of(&exported.how);
            store_pair(&mut state, first + ExportSlot::LANES_AT, exported.lanes);
            for (source, values) in exported.values.iter().enumerate() {
                for (lane, value) in values.iter().take(self.lanes).enumerate() {
                    state[self.export_value(first, source, lane)] = *value;
                }
            }
        }
        for exported in wave.exports.values().filter(|e| e.how.done) {
            if let Some(kind) = Kind::of(exported.how.target) {
                state[EXPORTS_DONE] |= done_bit(kind);
            }
        }
        state
    }

    /// The launch block (`launch`, t1) of a draw or dispatch that launches
    /// `wave`, binds `regions` as `memory` and `memory1` and fetches its
    /// vertices from `buffer`: the scalar head of the state
    /// [`store`](Layout::store) makes of `wave`, then the tail: the first
    /// region's header ([`LAUNCH_REGION`]), then the buffer header
    /// ([`LAUNCH_BUFFER`]), all zero with no buffer, then no list of images
    /// ([`LAUNCH_IMAGES`], which [`give_images`] gives), then the second
    /// region's header ([`LAUNCH_REGION1`]), [`Region::NONE`] for none,
    /// then the first mesh group ([`LAUNCH_FIRST_GROUP`]), 0: a mesh pass's
    /// block is [`wide_launch`](Layout::wide_launch)'s. This is the only
    /// filler of the block. The compute entry reads only
    /// the tail: its waves' registers come from `waves`.
    pub fn launch(
        &self,
        wave: &Wave64,
        [region, region1]: [Region; 2],
        buffer: Option<&Buffer>,
    ) -> Vec<u32> {
        let mut block = self.store(wave);
        block.truncate(LAUNCH_REGION);
        block.extend(region.header());
        block.extend(buffer.map_or([0; BUFFER_DWORDS], buffer_header));
        block.extend([0; IMAGE_LISTS]);
        block.extend(region1.header());
        // No pass's first group, nor a compute group's SGPR.
        block.extend([0, 0]);
        // A third region is a compute pass's or a wide draw's only.
        block.extend(Region::NONE.header());
        debug_assert_eq!(block.len(), LAUNCH_END);
        block
    }

    /// The launch block of a mesh pass whose first group is `first_group`
    /// (docs/shader-draw-form.md §12.3), which has no vertex `buffers`, or of
    /// a plain draw with a wide entry (§12.4 step 93), whose first group is
    /// 0: [`launch`](Layout::launch)'s with `first_group` at
    /// [`LAUNCH_FIRST_GROUP`]. A mesh pass's
    /// head is what every wave of the pass is launched with before its place
    /// in its group is set.
    /// The wide entries are given `regions`, at most [`COMPUTE_REGIONS`],
    /// the draw's others the first two: the headers go on from
    /// [`LAUNCH_REGION2`] ([`launch_region`]), [`Region::NONE`] for each
    /// not given, then `low`, how many of the first of them answer a
    /// 32-bit address (docs/shader-draw-form.md §12.4 step 86), then that
    /// none may be written ([`give_written`]), then the header of each of
    /// `buffers` after the first ([`launch_buffer`]).
    ///
    /// Panics when `regions` are more, or `low` is more than they are.
    pub fn wide_launch(
        &self,
        wave: &Wave64,
        regions: &[Region],
        low: usize,
        buffers: &[Buffer],
        first_group: u32,
    ) -> Vec<u32> {
        assert!(
            low <= regions.len() && regions.len() <= COMPUTE_REGIONS,
            "{low} low regions of {}: a wide entry has {COMPUTE_REGIONS}",
            regions.len()
        );
        let region = |n| regions.get(n).copied().unwrap_or(Region::NONE);
        let mut block = self.launch(wave, [region(0), region(1)], buffers.first());
        block[LAUNCH_FIRST_GROUP] = first_group;
        block.truncate(LAUNCH_REGION2);
        block.extend((2..COMPUTE_REGIONS).flat_map(|n| region(n).header()));
        block.extend([low as u32, 0]);
        block.extend(buffers.iter().skip(1).flat_map(buffer_header));
        block
    }

    /// The launch block of a compute pass of a dispatch of `groups` groups
    /// in x, y and z, whose first group is `first_group`, counted along x,
    /// then y, then z, and whose waves take their group's numbers from
    /// `s[group_sgpr]` ([`Lowered::compute_waves`](crate::Lowered::compute_waves)):
    /// [`launch`](Layout::launch)'s for the first two of `regions`, with
    /// no vertex buffer, `first_group` at
    /// [`LAUNCH_FIRST_GROUP`], `group_sgpr` at [`LAUNCH_GROUP_SGPR`] and
    /// the third region's header and each after it from
    /// [`LAUNCH_REGION2`] ([`launch_region`]), then the groups in x and in
    /// y, which give a group's numbers from its place, then for a wide
    /// entry the `learned` commits: how many, and each one's header
    /// ([`LAUNCH_LEARNED`]), sorted by base. `regions` are as
    /// many as the entry's ([`COMPUTE_REGIONS_FIRST`], or
    /// [`COMPUTE_REGIONS`] for a wide one), [`Region::NONE`] for each not
    /// given. Its head is what every wave of the pass is launched with
    /// before its numbers are set (`anaconda_wave::compute::launch_wave`).
    ///
    /// Panics when `group_sgpr` is not an SGPR, as that launch does,
    /// `regions` are neither count, or there are more `learned` than the
    /// entry reads: none for a default one, [`COMPUTE_LEARNED`] for a wide.
    pub fn compute_launch(
        &self,
        wave: &Wave64,
        regions: &[Region],
        first_group: u32,
        group_sgpr: u8,
        groups: [u32; 3],
        learned: &[Region],
    ) -> Vec<u32> {
        assert!(
            usize::from(group_sgpr) < SGPRS,
            "s{group_sgpr} is not an SGPR"
        );
        assert!(
            [COMPUTE_REGIONS_FIRST, COMPUTE_REGIONS].contains(&regions.len()),
            "{} regions: an entry has {COMPUTE_REGIONS_FIRST} or {COMPUTE_REGIONS}",
            regions.len()
        );
        let wide = regions.len() == COMPUTE_REGIONS;
        let learned = learned_list(learned, if wide { COMPUTE_LEARNED } else { 0 });
        let mut block = self.launch(wave, [regions[0], regions[1]], None);
        block[LAUNCH_FIRST_GROUP] = first_group;
        block[LAUNCH_GROUP_SGPR] = group_sgpr.into();
        block.truncate(LAUNCH_REGION2);
        for region in &regions[2..] {
            block.extend(region.header());
        }
        debug_assert_eq!(block.len(), launch_region(regions.len()));
        block.extend(&groups[..2]);
        if wide {
            block.extend(learned);
        }
        block
    }

    /// Sets `wave`'s scalar registers, its half-float rounding, its
    /// allocation request, the VGPRs the program names in the lanes held
    /// and its exports to the targets the program names from one wave's
    /// `state`; an export's dwords in a lane not held are 0.
    /// Other VGPRs and exports keep their values, and so does what the wave
    /// was given (its primitive mask and attributes): the program cannot
    /// have changed them.
    ///
    /// Panics when `state` is not [`wave_dwords`](Layout::wave_dwords) long.
    pub fn load(&self, state: &[u32], wave: &mut Wave64) {
        self.check(state);
        wave.sgprs.copy_from_slice(&state[..SGPRS]);
        wave.vcc = pair(state, VCC);
        wave.exec = pair(state, EXEC);
        wave.m0 = state[M0];
        wave.scc = state[SCC] != 0;
        wave.alloc = (state[ALLOC_SENT] != 0).then_some(state[ALLOC]);
        wave.half_toward_zero = state[HALF_TOWARD_ZERO] != 0;
        for (slot, lane, at) in self.by_lane() {
            if let Slot::Vgpr(reg) = slot {
                wave.set_vgpr(reg, lane, state[at]);
            }
        }
        for (target, first) in self.exports() {
            let Some(how) = ExportFlags::how(target, state[first]) else {
                wave.exports.remove(&target);
                continue;
            };
            let held = |source, lane| state[self.export_value(first, source, lane)];
            let values = std::array::from_fn(|source| {
                std::array::from_fn(|lane| {
                    if lane < self.lanes {
                        held(source, lane)
                    } else {
                        0
                    }
                })
            });
            let lanes = pair(state, first + ExportSlot::LANES_AT);
            let exported = Exported { how, lanes, values };
            wave.exports.insert(target, exported);
        }
    }

    /// Panics when `state` is not one wave's state in this layout: the
    /// caller cut the buffer by another program's size.
    pub(crate) fn check(&self, state: &[u32]) {
        assert_eq!(
            state.len(),
            self.wave_dwords(),
            "a wave's state in this layout is {} dwords",
            self.wave_dwords()
        );
    }
}

fn pair(state: &[u32], first: usize) -> u64 {
    u64::from(state[first]) | u64::from(state[first + 1]) << DWORD_BITS
}

fn store_pair(state: &mut [u32], first: usize, value: u64) {
    state[first] = value as u32;
    state[first + 1] = (value >> DWORD_BITS) as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wave_survives_store_and_load_with_only_named_vgprs_in_its_state() {
        let mut layout = Layout::default();
        assert_eq!(layout.vgpr(7), SLOTS);
        assert_eq!(layout.slot(Slot::Attribute(3, 1, Param::P0)), SLOTS + LANES);
        assert_eq!(layout.vgpr(2), SLOTS + 2 * LANES);
        assert_eq!(layout.vgpr(7), SLOTS, "v7 keeps its place");
        assert_eq!(
            layout.slot(Slot::Attribute(3, 1, Param::P0)),
            SLOTS + LANES,
            "and so does attr3.y"
        );
        assert_eq!(
            layout.slots(),
            [
                Slot::Vgpr(7),
                Slot::Attribute(3, 1, Param::P0),
                Slot::Vgpr(2)
            ]
        );
        assert_eq!(layout.wave_dwords(), SLOTS + 3 * LANES);

        let mut wave = Wave64::new();
        for (value, sgpr) in (1u32..).zip(wave.sgprs.iter_mut()) {
            *sgpr = value;
        }
        wave.vcc = 0x0123_4567_89ab_cdef;
        wave.exec = 0xfedc_ba98_7654_3210;
        wave.m0 = 0x5555_aaaa;
        wave.scc = true;
        wave.prim_mask = 0x0c03_8421;
        wave.alloc = Some(0x0004_0003);
        wave.half_toward_zero = true;
        for lane in 0..LANES {
            wave.set_attribute(3, 1, lane, 3100 + lane as u32);
            wave.set_attribute(3, 2, lane, 3200 + lane as u32);
            wave.set_vgpr(7, lane, 700 + lane as u32);
            wave.set_vgpr(2, lane, 200 + lane as u32);
            wave.set_vgpr(3, lane, 300 + lane as u32);
        }
        let state = layout.store(&wave);
        assert_eq!(state[STATUS], Status::NOT_RUN);
        assert_eq!(state[SCC], 1);
        assert_eq!(state[PRIM_MASK], 0x0c03_8421);
        assert_eq!(state[ALLOC_SENT..SLOTS], [1, 0x0004_0003, 1]);
        assert_eq!(state[SLOTS + 5], 705);
        assert_eq!(state[SLOTS + LANES + 9], 3109, "attr3.y, not attr3.z");
        assert_eq!(state[SLOTS + 2 * LANES + 63], 263);

        let mut loaded = Wave64::new();
        loaded.set_vgpr(3, 9, 0x99);
        layout.load(&state, &mut loaded);
        assert_eq!(loaded.sgprs, wave.sgprs);
        assert_eq!(
            (loaded.vcc, loaded.exec, loaded.m0, loaded.scc, loaded.alloc),
            (wave.vcc, wave.exec, wave.m0, wave.scc, wave.alloc)
        );
        assert!(loaded.half_toward_zero);
        // No request, and a request of M0 = 0, are told apart.
        for alloc in [None, Some(0)] {
            wave.alloc = alloc;
            layout.load(&layout.store(&wave), &mut loaded);
            assert_eq!(loaded.alloc, alloc);
        }
        for lane in 0..LANES {
            assert_eq!(loaded.vgpr(7, lane), wave.vgpr(7, lane));
            assert_eq!(loaded.vgpr(2, lane), wave.vgpr(2, lane));
        }
        assert_eq!(
            loaded.vgpr(3, 9),
            0x99,
            "a VGPR with no state is left alone"
        );
    }

    #[test]
    fn an_export_survives_store_and_load_and_slots_after_it_keep_their_place() {
        let mut layout = Layout::default();
        assert_eq!(layout.vgpr(1), SLOTS);
        let pos0 = layout.slot(Slot::Export(12));
        assert_eq!(pos0, SLOTS + LANES);
        assert_eq!(layout.vgpr(2), pos0 + ExportSlot::dwords(LANES));
        assert_eq!(
            layout.slot(Slot::Export(32)),
            pos0 + ExportSlot::dwords(LANES) + LANES
        );
        assert_eq!(layout.slot(Slot::Export(12)), pos0, "pos0 keeps its place");
        assert_eq!(
            layout.wave_dwords(),
            SLOTS + 2 * LANES + 2 * ExportSlot::dwords(LANES)
        );

        let how = Export {
            target: 12,
            enable: 0b1011,
            compr: true,
            done: true,
            vm: false,
        };
        let mut wave = Wave64::new();
        let values =
            std::array::from_fn(|source| std::array::from_fn(|lane| (source * 100 + lane) as u32));
        let exported = Exported {
            how,
            lanes: 0x8000_0000_0000_0003,
            values,
        };
        wave.exports.insert(12, exported.clone());
        let state = layout.store(&wave);
        assert_eq!(state[pos0], ExportFlags::of(&how));
        assert_eq!(state[pos0 + ExportSlot::VALUES_AT + 2 * LANES + 7], 207);
        assert_eq!(state[EXPORTS_DONE], done_bit(Kind::Position));
        let param0 = pos0 + ExportSlot::dwords(LANES) + LANES;
        assert_eq!(state[param0], 0, "param0 was not exported");

        let mut loaded = Wave64::new();
        layout.load(&state, &mut loaded);
        assert_eq!(loaded.exports.len(), 1);
        assert_eq!(loaded.exports[&12], exported);
        assert_eq!(ExportFlags::how(12, 0), None);
    }

    #[test]
    fn a_layout_of_one_lane_holds_lane_0_and_leaves_the_others_alone() {
        let mut layout = Layout::holding(1);
        assert_eq!(layout.lanes(), 1);
        assert_eq!(layout.vgpr(7), SLOTS);
        let pos0 = layout.slot(Slot::Export(12));
        assert_eq!(pos0, SLOTS + 1);
        assert_eq!(
            layout.slot(Slot::Attribute(3, 1, Param::P0)),
            pos0 + ExportSlot::dwords(1)
        );
        assert_eq!(ExportSlot::dwords(1), ExportSlot::VALUES_AT + SOURCES);
        assert_eq!(layout.wave_dwords(), SLOTS + 2 + ExportSlot::dwords(1));

        let how = Export {
            target: 12,
            enable: 0xf,
            compr: false,
            done: true,
            vm: false,
        };
        let mut wave = Wave64::new();
        wave.exec = 1;
        wave.set_vgpr(7, 0, 70);
        wave.set_vgpr(7, 1, 71);
        wave.set_attribute(3, 1, 0, 31);
        let mut values = [[0; LANES]; SOURCES];
        for (source, lanes) in values.iter_mut().enumerate() {
            lanes[0] = 100 + source as u32;
        }
        let exported = Exported {
            how,
            lanes: 1,
            values,
        };
        wave.exports.insert(12, exported.clone());
        let state = layout.store(&wave);
        assert_eq!(state[SLOTS], 70);
        assert_eq!(state[layout.export_value(pos0, 3, 0)], 103);
        assert_eq!(state[pos0 + ExportSlot::dwords(1)], 31);

        let mut loaded = Wave64::new();
        loaded.set_vgpr(7, 1, 0x99);
        layout.load(&state, &mut loaded);
        assert_eq!(loaded.vgpr(7, 0), 70);
        assert_eq!(loaded.vgpr(7, 1), 0x99, "a lane not held is left alone");
        assert_eq!(loaded.exports[&12], exported);
    }

    #[test]
    fn a_barycentric_derivative_is_stored_by_lane_and_never_loaded() {
        let mut layout = Layout::holding(1);
        let at = layout.slot(Slot::Derivative(3));
        let mut wave = Wave64::new();
        assert_eq!(layout.store(&wave)[at], 0, "none given");
        let mut lanes = [[0; 4]; LANES];
        lanes[0][3] = 0x3e00_0000;
        lanes[1][3] = 0x99;
        wave.give_barycentric_derivatives(0, lanes);
        let mut state = layout.store(&wave);
        assert_eq!(state[at], 0x3e00_0000);
        // The program cannot change what the wave was given.
        state[at] = 7;
        layout.load(&state, &mut wave);
        assert_eq!(wave.barycentric_derivatives().unwrap()[0][3], 0x3e00_0000);
    }

    #[test]
    fn a_launch_block_is_the_scalar_head_then_the_headers_and_memory_is_raw() {
        let mut layout = Layout::holding(1);
        layout.vgpr(4);
        let mut wave = Wave64::new();
        for (value, sgpr) in (10u32..).zip(wave.sgprs.iter_mut()) {
            *sgpr = value;
        }
        wave.m0 = 0x0bad_cafe;
        wave.memory = Memory {
            base: 0x0000_0012_3456_7800,
            dwords: vec![7, 8, 9],
        };
        let region = Region::of(&wave.memory);
        assert_eq!(
            region,
            Region {
                base: 0x12_3456_7800,
                dwords: 3
            }
        );
        let block = layout.launch(&wave, [region, Region::NONE], None);
        assert_eq!(block.len(), LAUNCH_END);
        assert_eq!(block[..SLOTS], layout.store(&wave)[..SLOTS], "the head");
        assert_eq!(
            block[LAUNCH_REGION..LAUNCH_BUFFER],
            [0x3456_7800, 0x12, 3],
            "the region header"
        );
        assert_eq!(
            block[LAUNCH_BUFFER..LAUNCH_IMAGES],
            [0; BUFFER_DWORDS],
            "no buffer"
        );
        assert_eq!(
            block[LAUNCH_IMAGES..LAUNCH_REGION1],
            [0; IMAGE_LISTS],
            "no image"
        );
        assert_eq!(
            block[LAUNCH_REGION1..LAUNCH_FIRST_GROUP],
            [0; REGION_DWORDS],
            "no second region"
        );
        // A fetching draw's buffer: its address, stride and whole vertices.
        let buffer = Buffer::checked(0x12_3456_7900, 100, 24, 24).unwrap();
        let block = layout.launch(&wave, [region, Region::NONE], Some(&buffer));
        assert_eq!(block.len(), LAUNCH_END);
        assert_eq!(
            block[LAUNCH_BUFFER..LAUNCH_IMAGES],
            [0x3456_7900, 0x12, 24, 4]
        );
        assert_eq!(block[LAUNCH_BUFFER + BUFFER_STRIDE], 24);
        assert_eq!(block[LAUNCH_BUFFER + BUFFER_VERTICES], 4);
        // A second region's header, shaped as the first.
        let second = Region {
            base: 0x1_2f2f_0000,
            dwords: 0x80,
        };
        let block = layout.launch(&wave, [region, second], None);
        assert_eq!(block.len(), LAUNCH_END);
        assert_eq!(
            block[LAUNCH_REGION..LAUNCH_BUFFER],
            [0x3456_7800, 0x12, 3],
            "the first region is still at its place"
        );
        assert_eq!(
            block[LAUNCH_REGION1..LAUNCH_FIRST_GROUP],
            [0x2f2f_0000, 1, 0x80]
        );
        assert_eq!(block[LAUNCH_FIRST_GROUP], 0, "not a mesh pass");
        assert_eq!(block[LAUNCH_GROUP_SGPR], 0, "not a compute pass");
        assert_eq!(
            block[LAUNCH_REGION2..LAUNCH_END],
            [0; REGION_DWORDS],
            "a draw has no third region"
        );
        // A compute pass's third region's header, after the group's SGPR,
        // then its dispatch's groups in x and in y, past a draw's block.
        let third = Region {
            base: 0x3_4040_0000,
            dwords: 0x20,
        };
        let groups = [5, 6, 7];
        let compute = layout.compute_launch(&wave, &[region, second, third], 9, 12, groups, &[]);
        assert_eq!(compute.len(), LAUNCH_END + 2);
        assert_eq!(compute[..LAUNCH_FIRST_GROUP], block[..LAUNCH_FIRST_GROUP]);
        assert_eq!(
            compute[LAUNCH_FIRST_GROUP..],
            [9, 12, 0x4040_0000, 3, 0x20, 5, 6]
        );
        // A wide entry's block goes on with each later region's header in
        // order, here a fourth given, the fifth to seventh not, and an
        // eighth, then the groups too, and ends with its learned commits:
        // here none.
        let third = Region {
            base: 0x3_4040_0000,
            dwords: 0x20,
        };
        let fourth = Region {
            base: 0x4_5050_0000,
            dwords: 0x30,
        };
        let eighth = Region {
            base: 0x8_9090_0000,
            dwords: 0x70,
        };
        let mut regions = [Region::NONE; COMPUTE_REGIONS];
        regions[..4].copy_from_slice(&[region, second, third, fourth]);
        regions[7] = eighth;
        let compute = layout.compute_launch(&wave, &regions, 9, 12, groups, &[]);
        assert_eq!(compute.len(), LAUNCH_END + 6 * REGION_DWORDS + 2 + 1);
        assert_eq!(compute.len(), LAUNCH_LEARNED + 1 + REGION_DWORDS);
        assert_eq!(compute[..LAUNCH_FIRST_GROUP], block[..LAUNCH_FIRST_GROUP]);
        assert_eq!(
            compute[LAUNCH_FIRST_GROUP..],
            [
                9,
                12,
                0x4040_0000,
                3,
                0x20,
                0x5050_0000,
                4,
                0x30,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0x9090_0000,
                8,
                0x70,
                5,
                6,
                0,
                0,
                0,
                0
            ]
        );
        for (n, region) in regions.iter().enumerate() {
            let at = launch_region(n);
            assert_eq!(
                compute[at..at + REGION_DWORDS],
                region.header(),
                "region {n}'s header"
            );
        }
        // A mesh pass's block: the draw's with its first group, then each
        // later region's header, none for those not given, then how many
        // answer a 32-bit address. A narrow entry of it reads the first two.
        let given = [region, second, third, fourth];
        let mesh = layout.wide_launch(&wave, &given, 3, &[], 7);
        assert_eq!(mesh.len(), LAUNCH_WRITTEN + 1);
        assert_eq!(mesh[..LAUNCH_FIRST_GROUP], block[..LAUNCH_FIRST_GROUP]);
        assert_eq!(mesh[LAUNCH_FIRST_GROUP..LAUNCH_REGION2], [7, 0]);
        for n in 0..COMPUTE_REGIONS {
            let header = given.get(n).copied().unwrap_or(Region::NONE).header();
            assert_eq!(mesh[launch_region(n)..][..REGION_DWORDS], header, "{n}");
        }
        assert_eq!(mesh[launch_region(COMPUTE_REGIONS)..], [3, 0]);
        // The binding holds the dwords alone, at index 0.
        assert_eq!(memory_image(&wave.memory), [7, 8, 9]);
        let empty = Memory {
            base: 0x40,
            dwords: Vec::new(),
        };
        assert_eq!(memory_image(&empty), [0], "a buffer to bind");
        assert_eq!(Region::of(&empty).dwords, 0, "that no read reaches");
    }

    #[test]
    fn a_draws_launch_block_holds_the_sgprs_given_and_the_mask() {
        let sgprs = [(8, 0x3456_7890), (9, 0x12)];
        let region = Region {
            base: 0x12_3456_0000,
            dwords: 0x40,
        };
        let block = draw_launch(&sgprs, Some(10), [region, Region::NONE], None);
        assert_eq!(block.len(), LAUNCH_END);
        assert_eq!(block[8..11], [0x3456_7890, 0x12, DRAW_PRIM_MASK]);
        assert_eq!(block[M0], DRAW_PRIM_MASK);
        assert_eq!(block[PRIM_MASK], DRAW_PRIM_MASK);
        assert_eq!(block[STATUS], Status::NOT_RUN);
        let mut others = block[..8].iter().chain(&block[11..SGPRS]);
        assert!(
            others.all(|&sgpr| sgpr == 0),
            "only those given and the mask"
        );
        assert_eq!(
            block[LAUNCH_REGION..LAUNCH_BUFFER],
            [0x3456_0000, 0x12, 0x40],
            "the region header"
        );
        assert_eq!(
            block[LAUNCH_BUFFER..LAUNCH_IMAGES],
            [0; BUFFER_DWORDS],
            "no buffer"
        );
        assert_eq!(
            block[LAUNCH_IMAGES..LAUNCH_REGION1],
            [0; IMAGE_LISTS],
            "no image"
        );
        assert_eq!(
            block[LAUNCH_REGION1..LAUNCH_FIRST_GROUP],
            [0; REGION_DWORDS],
            "no second region"
        );
        let buffer = Buffer::checked(0x12_3456_7900, 100, 24, 24).unwrap();
        let regions = [region, Region::NONE];
        let block = draw_launch(&sgprs, Some(10), regions, Some(&buffer));
        assert_eq!(
            block[LAUNCH_BUFFER..LAUNCH_IMAGES],
            [0x3456_7900, 0x12, 24, 4]
        );
        // With no pixel stage no SGPR holds a mask: only those given.
        let block = draw_launch(&sgprs, None, [region, Region::NONE], None);
        assert_eq!(block[8..10], [0x3456_7890, 0x12]);
        let mut others = block[..8].iter().chain(&block[10..SGPRS]);
        assert!(others.all(|&sgpr| sgpr == 0), "only those given");
    }

    #[test]
    #[should_panic(expected = "3 low regions of 2")]
    fn a_mesh_pass_says_no_more_low_regions_than_it_is_given() {
        wide_draw_launch(&[], None, &[Region::NONE; 2], 3, &[], 0);
    }

    #[test]
    #[should_panic(expected = "0 low regions of 9")]
    fn a_mesh_pass_is_given_no_more_regions_than_its_waves_have() {
        wide_draw_launch(&[], None, &[Region::NONE; COMPUTE_REGIONS + 1], 0, &[], 0);
    }

    #[test]
    fn a_mesh_pass_block_is_the_draws_with_its_first_group() {
        let sgprs = [(8, 0x3456_7890), (9, 0x12)];
        let region = Region {
            base: 0x12_3456_0000,
            dwords: 0x40,
        };
        let regions = [region, Region::NONE];
        let draw = draw_launch(&sgprs, Some(10), regions, None);
        let pass = wide_draw_launch(&sgprs, Some(10), &regions, 2, &[], 64);
        assert_eq!(pass[..LAUNCH_FIRST_GROUP], draw[..LAUNCH_FIRST_GROUP]);
        assert_eq!(pass[LAUNCH_FIRST_GROUP], 64);
        // The images follow all eight regions, the count of low ones and
        // that none may be written.
        let pass = wide_draw_launch(&sgprs, Some(10), &[region; 8], 5, &[], 64);
        let mut given = pass.clone();
        give_images(&mut given, 1, &[None], &[]);
        assert_eq!(pass[launch_region(COMPUTE_REGIONS)..], [5, 0]);
        assert_eq!(given[LAUNCH_IMAGES] as usize, pass.len());
        given[LAUNCH_IMAGES] = 0;
        assert_eq!(given[..pass.len()], pass);
    }

    #[test]
    fn a_wide_plain_draws_block_holds_its_vertex_buffers_and_every_region() {
        let sgprs = [(8, 0x3456_7890), (9, 0x12)];
        let region = |n: u32| Region {
            base: 0x12_0000_0000 + u64::from(n) * 0x1000,
            dwords: 0x40 + n,
        };
        let regions: [Region; COMPUTE_REGIONS] = std::array::from_fn(|n| region(n as u32));
        let buffer = Buffer::checked(0x12_3456_7900, 100, 24, 24).unwrap();
        let narrow = draw_launch(&sgprs, Some(10), [regions[0], regions[1]], Some(&buffer));
        let wide = wide_draw_launch(&sgprs, Some(10), &regions, 6, &[buffer], 0);
        // A narrow entry beside a wide one reads what it always read.
        assert_eq!(wide[..LAUNCH_REGION2], narrow[..LAUNCH_REGION2]);
        assert_eq!(
            wide[LAUNCH_BUFFER..LAUNCH_IMAGES],
            [0x3456_7900, 0x12, 24, 4]
        );
        for (n, region) in regions.iter().enumerate() {
            let at = launch_region(n);
            assert_eq!(wide[at..at + REGION_DWORDS], region.header(), "{n}");
        }
        assert_eq!(wide[launch_region(COMPUTE_REGIONS)..], [6, 0]);
        // A second and a third buffer end the block, each where its part of
        // the lowered fetch reads it, and change nothing before.
        let later = [(0x13_0000_0040, 8), (0x14_0000_0080, 12)]
            .map(|(address, stride)| Buffer::checked(address, 100, stride, stride).unwrap());
        let buffers = [buffer, later[0], later[1]];
        let several = wide_draw_launch(&sgprs, Some(10), &regions, 6, &buffers, 0);
        assert_eq!(several[..wide.len()], wide);
        assert_eq!(several[launch_buffer(1)..][..4], [0x40, 0x13, 8, 12]);
        assert_eq!(several[launch_buffer(2)..], [0x80, 0x14, 12, 8]);
        // Each entry's images after the count, the vertex's first.
        let mut given = wide.clone();
        give_images(&mut given, 1, &[None], &[None]);
        let at = [LAUNCH_IMAGES, LAUNCH_IMAGES + 1].map(|at| given[at] as usize);
        assert_eq!(at, [wide.len(), wide.len() + IMAGE_DWORDS]);
    }

    #[test]
    fn a_storing_draws_block_says_which_region_it_writes() {
        let wide = wide_draw_launch(&[], None, &[Region::NONE; 3], 2, &[], 0);
        assert_eq!(wide[LAUNCH_WRITTEN], 0, "none until it is given");
        for region in [0, COMPUTE_REGIONS - 1] {
            let mut given = wide.clone();
            give_written(&mut given, region);
            assert_eq!(given[LAUNCH_WRITTEN], region as u32 + 1);
            given[LAUNCH_WRITTEN] = 0;
            assert_eq!(given, wide);
        }
    }

    #[test]
    fn a_block_keeps_each_entrys_list_of_images_after_all_else() {
        let t = |base, width, height| {
            Texture {
                base,
                format: anaconda_wave::image::FORMAT_8_8_8_8_UNORM,
                width,
                height,
                depth: 1,
                base_layer: 0,
                dst_sel: [4, 5, 6, 7],
                base_level: 0,
                last_level: 0,
                sw_mode: 0,
                kind: anaconda_wave::image::IMG_2D,
            }
            .words()
        };
        let (a, b) = (t(0x12_3456_7a00, 12, 5), t(0x100, 640, 480));
        let header = |t: [u32; 8], width, height| [&t[..], &[width, height]].concat();
        let none = vec![0; IMAGE_DWORDS];
        for regions in [COMPUTE_REGIONS_FIRST, COMPUTE_REGIONS] {
            let regions = vec![Region::NONE; regions];
            let (plain, apart) =
                compute_pass_launches(&[], &regions, [0, 64].into_iter(), 9, [99, 1, 1], &[]);
            let given = |first: &[_], pixel: &[_]| {
                let mut blocks = plain.clone();
                give_images(&mut blocks, 2, first, pixel);
                let places = LAUNCH_IMAGES..LAUNCH_IMAGES + IMAGE_LISTS;
                let lists = [0, apart].map(|block| {
                    let head = &mut blocks[block..];
                    let lists = [head[places.start], head[places.start + 1]];
                    head[places.clone()].fill(0);
                    // As each block says it, from the first one's start.
                    lists.map(|list| if list == 0 { 0 } else { list + block as u32 })
                });
                assert_eq!(lists[0], lists[1], "both blocks name one list");
                assert_eq!(blocks[..plain.len()], plain, "all else is as it was");
                (lists[0], blocks[plain.len()..].to_vec())
            };
            let end = plain.len() as u32;
            assert_eq!(given(&[], &[]), ([0, 0], vec![]));
            let (lists, images) = given(&[Some(a), None], &[Some(b)]);
            assert_eq!(lists, [end, end + 2 * IMAGE_DWORDS as u32]);
            let want = [header(a, 12, 5), none.clone(), header(b, 640, 480)].concat();
            assert_eq!(images, want);
            assert_eq!(given(&[], &[Some(b)]), ([0, end], header(b, 640, 480)));
        }
    }

    #[test]
    fn a_dispatchs_pass_blocks_follow_each_other_each_with_its_first_group() {
        let sgprs = [(8, 0x3456_7890), (2, 7)];
        let region = Region {
            base: 0x12_3456_0000,
            dwords: 0x40,
        };
        let regions = [region, Region::NONE, Region::NONE];
        let groups = [100, 2, 1];
        let firsts = [0, 128, 5];
        let (blocks, apart) =
            compute_pass_launches(&sgprs, &regions, firsts.into_iter(), 9, groups, &[]);
        assert_eq!(blocks.len(), 3 * apart);
        assert_eq!(apart % LAUNCH_ALIGN_DWORDS, 0, "each bound on its own");
        let mut head = Wave64::new();
        head.sgprs[8] = 0x3456_7890;
        head.sgprs[2] = 7;
        for (block, first) in blocks.chunks(apart).zip(firsts) {
            // No primitive mask or M0: a compute wave is given none.
            let alone = Layout::default().compute_launch(&head, &regions, first, 9, groups, &[]);
            assert_eq!(block[..alone.len()], alone);
            assert!(block[alone.len()..].iter().all(|&dword| dword == 0));
        }
        let (none, _) = compute_pass_launches(&sgprs, &regions, [].into_iter(), 9, groups, &[]);
        assert!(none.is_empty(), "a dispatch of no groups has no pass");
    }

    #[test]
    fn each_wide_pass_block_ends_with_its_learned_commits_and_a_default_one_has_none() {
        let commit = |n: u64| Region {
            base: 0xb_0000_0000 + n * 0x2_0000,
            dwords: 0x8000,
        };
        let learned: Vec<_> = (0..COMPUTE_LEARNED as u64).map(commit).collect();
        let blocks = |regions: usize, learned: &[Region]| {
            let (regions, firsts) = (vec![Region::NONE; regions], [0, 128]);
            compute_pass_launches(&[], &regions, firsts.into_iter(), 9, [5, 6, 7], learned)
        };
        let (bare, _) = blocks(COMPUTE_REGIONS, &[]);
        for given in [0, 1, COMPUTE_LEARNED] {
            let (blocks, apart) = blocks(COMPUTE_REGIONS, &learned[..given]);
            for (block, first) in blocks.chunks(apart).zip([0, 128]) {
                assert_eq!(block[LAUNCH_FIRST_GROUP], first);
                // All before the count is as with none: what every entry
                // reads stays where it was.
                let after = LAUNCH_FIRST_GROUP + 1..LAUNCH_LEARNED;
                assert_eq!(block[after.clone()], bare[after]);
                assert_eq!(block[LAUNCH_LEARNED - 2..LAUNCH_LEARNED], [5, 6]);
                assert_eq!(block[LAUNCH_LEARNED], given as u32);
                let headers = block[LAUNCH_LEARNED + 1..].chunks(REGION_DWORDS);
                for (n, header) in headers.take(given).enumerate() {
                    assert_eq!(header, [n as u32 * 0x2_0000, 0xb, 0x8000]);
                }
            }
        }
        let (default, apart) = blocks(COMPUTE_REGIONS_FIRST, &[]);
        assert_eq!(default.len(), 2 * apart);
        assert_eq!(
            apart,
            (launch_region(COMPUTE_REGIONS_FIRST) + 2).next_multiple_of(LAUNCH_ALIGN_DWORDS),
            "no count"
        );
    }

    #[test]
    fn a_learned_list_is_its_count_then_its_headers_and_never_shorter_than_one() {
        let commit = |n: u64| Region {
            base: 0xb_0000_0000 + n * 0x2_0000,
            dwords: 0x8000,
        };
        let commits: Vec<_> = (0..DRAWS_LEARNED as u64).map(commit).collect();
        // The search reads a first header also of none.
        assert_eq!(learned_list(&[], DRAWS_LEARNED), [0, 0, 0, 0]);
        assert_eq!(
            learned_list(&commits[1..2], DRAWS_LEARNED),
            [1, 0x2_0000, 0xb, 0x8000]
        );
        let full = learned_list(&commits, DRAWS_LEARNED);
        assert_eq!(full.len(), 1 + DRAWS_LEARNED * REGION_DWORDS);
        assert_eq!(full[0], DRAWS_LEARNED as u32);
        let over = std::panic::catch_unwind(|| learned_list(&commits, DRAWS_LEARNED - 1));
        assert!(over.is_err(), "more than the entry reads");
    }

    #[test]
    #[should_panic(expected = "1 learned commits: the entry reads 0")]
    fn a_default_compute_block_takes_no_learned_commit() {
        let regions = [Region::NONE; COMPUTE_REGIONS_FIRST];
        compute_pass_launches(&[], &regions, [0].into_iter(), 9, [1; 3], &[Region::NONE]);
    }

    #[test]
    #[should_panic(expected = "4 regions: an entry has 3 or 8")]
    fn a_compute_block_holds_an_entrys_count_of_regions() {
        compute_pass_launches(&[], &[Region::NONE; 4], [0].into_iter(), 9, [1; 3], &[]);
    }

    #[test]
    #[should_panic(expected = "a wave is launched with 1 to 64 lanes")]
    fn a_layout_holds_at_least_one_lane() {
        Layout::holding(0);
    }

    #[test]
    #[should_panic(expected = "a wave's state in this layout is")]
    fn a_state_of_another_size_is_refused() {
        Layout::default().load(&[0; 3], &mut Wave64::new());
    }
}
