//! The console's shader container (design.md §3 shaders, §5 step 5): from
//! the bytes the title hands pipeline creation to the program's dwords.
//!
//! The title's shaders are DXBC containers, the PC's format, whose `DXIL`
//! part holds no bitcode. After that part's program header comes a table of
//! the console compiler's own blocks (`XDAT`): each row is a type, an offset
//! from the part's first byte and a size. One block (`XBCH`) is the console
//! shader, zlib-packed. Unpacked it is an `FSSM` record: a header, then a
//! payload whose offsets count from the payload's first byte. The payload
//! has a slot per hardware stage, unset but for the stage the shader runs
//! as, and that slot names a record that starts with where the code is and
//! how long.
//!
//! The code opens with six dwords that are not the program: two VOP3
//! `v_nop`s whose third source names a literal, so each is three dwords
//! long and carries 64 bits the compiler chose (the program's identity).
//! The program starts after them, which is where [`read`] starts it:
//! branches are relative, so nothing in it counts from the code's start.
//!
//! Every layout here was read off the shaders one real title embeds (a
//! vertex and nine pixel shaders), on the player's machine; none comes from
//! another project. Each layer's tag, the two console versions and the
//! shapes [`read`] relies on are checked, and one those shaders did not show
//! is an error that names it ([`ContainerError`]), never a guess. Blocks
//! and parts it does not need are stepped over by the sizes their tables
//! give.
//!
//! What else the container says of the shader is kept as [`Evidence`]:
//! raw bytes, for the run log, until a game run shows their shape
//! (shader-resources.md PR 3, Q7). Only the fields every shader seen agreed
//! on with its own register use are read as values; the rest stay raw.
//! A vertex record's input entries (+0x78, their count at +0x118) and the
//! mask of the VGPRs its fetch hands back (+0x220) are read by
//! [`Evidence::input_record`] ([`crate::input`], vertex fetch 2a); the
//! fields' meaning is inferred. A vertex [`DrawEntry`] keeps them with the
//! signature ([`Evidence::vertex_inputs`]) for the draw line's join (vertex
//! fetch 2b). Given the pipeline's input layout, [`draw_entries`] lowers a
//! vertex shader with its fetch plan in place of the call at dword 0
//! (vertex fetch 6b); the api passes the first layout of a code pair
//! (vertex fetch 7a).

use crate::input::{self, Fetch, InputRecord, InputRefusal, SignatureElement};
use crate::{
    BufferSite, ColourTarget, DrawError, ImageUse, LaneLaunch, Launch, Linkage, Lowered,
    PixelLaunch, Setup, Stop, PARAMETERS_OUT,
};
use anaconda_pipeline::dxbc::{self, PartError, DXBC_TAG};
use anaconda_pipeline::launch::{self as sgprs, LaunchRefusal, SourceKind, StageMap};
use anaconda_pipeline::InputElement;
use anaconda_rdna::layout::{vop3, vop3_sources, LITERAL};
use anaconda_rdna::Wave;
use anaconda_wave::compute::GroupForm;
use anaconda_wave::export::ColourFormat;
use anaconda_wave::launch::QUAD_NOT_READ;
use anaconda_wave::store::READ_ONLY;
use anaconda_wave::{Error, VGPRS};
use std::collections::BTreeMap;
use std::fmt::{self, Write};
use std::ops::Range;

/// Where a part, a block table row and both console headers keep their
/// second dword: a part's size, a row's offset, the header's version.
const SECOND_DWORD: u64 = 4;
/// The tag of the part that holds the program, and of the program header
/// inside it.
const DXIL_TAG: u32 = u32::from_le_bytes(*b"DXIL");
/// Where the `DXIL` part's program header keeps its tag.
const PROGRAM_TAG_AT: u64 = 8;
/// The bytes of the program header; the console's block table follows.
const PROGRAM_HEADER: u64 = 24;

/// The block table's tag.
const XDAT_TAG: u32 = u32::from_le_bytes(*b"XDAT");
/// The bytes of the table's tag, row count and row bytes, before its rows.
const XDAT_HEADER: u64 = 12;
/// The bytes of a row: type, offset and size.
const XDAT_ROW: u64 = 12;
/// Where the table keeps the bytes of its rows, and a row its block's size.
const THIRD_DWORD: u64 = 8;
/// The row type of the packed console shader.
const XDAT_PACKED_SHADER: u32 = 0x0d;
/// The row type of a 16-byte block that held the same bytes in every
/// shader seen; what it means is not known.
const XDAT_SAME_IN_ALL: u32 = 0x12;
/// The tags of the standard parts kept as evidence: the pipeline state
/// validation part and the input and output signatures.
const PSV0_TAG: u32 = u32::from_le_bytes(*b"PSV0");
const ISG1_TAG: u32 = u32::from_le_bytes(*b"ISG1");
const OSG1_TAG: u32 = u32::from_le_bytes(*b"OSG1");

/// The packed shader block's tag.
const XBCH_TAG: u32 = u32::from_le_bytes(*b"XBCH");
/// The one block version seen.
const XBCH_VERSION: u32 = 3;
/// The bytes of the block's tag, version, packed size and unpacked size,
/// before the zlib stream.
const XBCH_HEADER: u64 = 24;
/// Where the block keeps its packed size.
const XBCH_PACKED_AT: u64 = 8;
/// Where it keeps its unpacked size.
const XBCH_UNPACKED_AT: u64 = 16;
/// The most bytes a deflate stream gives for each of its own, rounded up.
const MAX_INFLATE_RATIO: u64 = 1032;

/// The unpacked shader's tag.
const FSSM_TAG: u32 = u32::from_le_bytes(*b"FSSM");
/// The one record version seen.
const FSSM_VERSION: u32 = 0x101;
/// The bytes of the record's tag, version and payload size, before the
/// payload.
const FSSM_HEADER: u64 = 16;
/// Where the record keeps its payload size.
const FSSM_SIZE_AT: u64 = 8;
/// Where the payload keeps its first hardware stage slot.
const STAGE_SLOTS_AT: u64 = 8;
/// The slots.
pub const STAGE_SLOTS: usize = 12;
/// The bytes of a slot, and of each field of the record it names: the
/// code's offset, then its size.
const QWORD: u64 = 8;
/// What a slot with no stage holds.
const NO_STAGE: u64 = 0xdead_beef_dead_beef;

/// Bytes in a dword.
const DWORD: usize = 4;
/// Dwords of one identity instruction: a VOP3 instruction and its literal.
const IDENTITY_GROUP: usize = 3;
/// The dwords ahead of the program: two identity instructions.
pub const IDENTITY_DWORDS: usize = 2 * IDENTITY_GROUP;
/// `v_nop`'s opcode in VOP3.
const VOP3_NOP: u32 = 0x180;

/// The bytes of a stage record's first two fields, the code's offset and
/// size; the record's own fields follow, up to the code.
const RECORD_HEAD: u64 = 2 * QWORD;
/// Where a stage record keeps its hardware stage, in the low byte. Every
/// record seen held its slot there.
const RECORD_STAGE_AT: u64 = 0x40;
/// Where a stage record keeps its user SGPR count, in the low byte of the
/// high half: the vertex shader seen reads s[8:9] as its highest user SGPRs,
/// and the pixel shaders read the SGPR right after the count as the
/// primitive mask. A third of the vertex records seen also set the top byte
/// (0x04, with the low byte 4 and the next dword 4); what it means is not
/// known, so it is left out of the count and kept in the raw record.
const USER_SGPRS_AT: u64 = 0x14;
/// The low half of that dword, in a record of a program compiled for waves
/// of 32 lanes; 0 is one compiled for waves of 64. No document names the
/// field: it is a correlation, counted with each made dispatch
/// (`Hatch::ComputeLaunchAssumed`) and each made draw of a pixel so marked
/// (`Hatch::InterpolationAssumed`). In run 334, 1,531 of 2,682 compute
/// records and 904 of 8,522 pixel records have it and the rest of both 0;
/// 551 of 551 compute programs seen to stop at a 32-bit EXEC operation,
/// which is an instruction of a wave of 32 lanes alone, have it
/// (docs/shader-draw-form.md §12.4 step 88).
const WAVE_32_MARK: u32 = 0x20;
/// The low half of that dword in a vertex record that calls a fetch: 337 of
/// run 334's 1,163, which like all its 6,685 primitive records have 0
/// otherwise. It is not a wave size.
const FETCH_MARK: u32 = 4;
/// Where a stage record keeps its VGPR count, in the low half: one above
/// the highest VGPR each shader seen used.
pub(crate) const VGPRS_AT: u64 = 0x50;
/// Where a compute record keeps the hardware's `COMPUTE_PGM_RSRC2` word,
/// which says what the hardware puts in a wave's registers; a vertex record
/// keeps its inputs there. Read as the public LLVM AMDGPU usage document
/// gives the word, which the 2,682 compute records of run 334 agree with:
/// its user SGPR count is the record's own ([`USER_SGPRS_AT`]) in each, and
/// its group memory the record's at +0x4c in units of 512 bytes, rounded up.
pub(super) const LAUNCH_WORD_AT: u64 = 0x78;
/// The word's user SGPR count, 5 bits.
const LAUNCH_USER_SGPRS_SHIFT: u32 = 1;
const LAUNCH_USER_SGPRS: u32 = 0x1f;
/// The word's first bit of three that ask for the group's numbers in x, y
/// and z.
const LAUNCH_GROUP_NUMBERS_SHIFT: u32 = 7;
/// The bits that ask for more SGPRs after those: scratch memory's offset
/// (bit 0) and the group's size (bit 10). No record seen has either, and no
/// wave is given them.
const LAUNCH_NOT_GIVEN: u32 = 1 << 10 | 1;
/// The word's 2 bits of how many of its thread's numbers a lane is given,
/// less one; 3 is undefined.
const LAUNCH_THREAD_NUMBERS_SHIFT: u32 = 11;
const LAUNCH_THREAD_NUMBERS: u32 = 3;
/// The low byte and low half of a dword, and the shift to its high half.
const LOW_BYTE: u32 = 0xff;
const LOW_HALF: u32 = 0xffff;
const HIGH_HALF_SHIFT: u32 = 16;

/// The tables a stage record points at, after the code: the user SGPR
/// table, then a second table whose rows each point at a user SGPR row
/// the shader reads (static 104; most shaders of every stage have one).
const USER_SGPR_TABLE: Table = Table {
    offset_at: 0x28,
    count_at: 0x38,
    name: "user SGPR table",
    offset_name: "user SGPR table offset",
    count_name: "user SGPR table count",
};
const SECOND_TABLE: Table = Table {
    offset_at: 0x30,
    count_at: 0x3c,
    name: "second table",
    offset_name: "second table offset",
    count_name: "second table count",
};
/// Dwords in a row of either table.
pub const TABLE_ROW_DWORDS: usize = 5;
// The launch map reads the user-SGPR table's rows by this length.
const _: () = assert!(TABLE_ROW_DWORDS == sgprs::ROW_DWORDS);

/// The hardware stage slot of every vertex shader seen.
pub const VERTEX_STAGE: usize = 4;
/// The hardware stage slot of every pixel shader seen.
const PIXEL_STAGE: usize = 5;
/// The hardware stage slot of every primitive (mesh) shader the run logs
/// show (docs/shader-draw-form.md §12.1): the stage [`mesh_entry`] makes
/// entries for.
pub const PRIMITIVE_STAGE: usize = 8;
/// Where a pixel shader's record keeps how many dwords the runtime patches
/// for each bound render target.
const EXPORT_PATCH_DWORDS_AT: u64 = 0x19c;
/// Where a pixel shader's record keeps its export table: a slot for each
/// render target, each the patch's offset then a snippet for each export
/// format. Everything from here on is code, so the log stops before it.
const EXPORT_TABLE_AT: u64 = 0x1a0;
/// The table's slots, and the bytes of each.
const EXPORT_TARGETS: u64 = 8;
const EXPORT_SLOT_BYTES: u64 = 0x194;
/// The snippets of a slot, one for each `SPI_SHADER_EX_FORMAT` (Mesa
/// gfx10.json), and the bytes of each.
const EXPORT_FORMATS: u64 = 10;
const EXPORT_SNIPPET_BYTES: u64 = 0x28;
/// A slot's patch offset when its render target is not written.
const NO_PATCH: u32 = u32::MAX;

/// A step limit no wave reaches before the GPU's own timeout: every
/// kind's with the step limit switched off ([`StepLimits::from_switch`]).
const NO_STEP_LIMIT: u32 = u32::MAX;
/// The step limit [`report`] lowers with: it reads only what stops a
/// wave, so no wave runs to it.
const REPORT_STEP_LIMIT: u32 = NO_STEP_LIMIT;

/// The steps a pixel lane runs before it stops at the step limit
/// (docs/shader-draw-form.md §12.4 step 61). A step is one instruction of
/// one pixel, or of the four of its quad (§11.7), whose loops run to the
/// longest lane's count. The longest honest pixel program is taken as a
/// 128-turn march of a 100-instruction body plus its setup. It matters
/// most of the four, as it runs once per covered pixel, and in the quad
/// form also in the helper pixels the host adds. Proposed, not measured: a
/// limit that cuts an honest program shows as `Hatch::GpuStepLimitHit`
/// rising with the switch at its default and falling with a larger value.
pub const PIXEL_STEP_LIMIT: u32 = 16_384;
/// The steps a vertex lane runs before it stops at the step limit: the
/// pixel's, as it is of the same one-lane form and vertex programs are
/// shorter. Proposed, not measured, as [`PIXEL_STEP_LIMIT`].
pub const VERTEX_STEP_LIMIT: u32 = PIXEL_STEP_LIMIT;
/// The steps a mesh wave runs before it stops at the step limit. A wave
/// step is one instruction of up to 64 lanes, and a wave's loop runs to
/// its longest lane's count; cull and cluster loops run longer than pixel
/// loops. Proposed, not measured, as [`PIXEL_STEP_LIMIT`].
pub const MESH_STEP_LIMIT: u32 = 65_536;
/// The steps a compute wave runs before it stops at the step limit, in
/// both of a program's compute entries: as a mesh wave's. Proposed, not
/// measured, as [`PIXEL_STEP_LIMIT`].
pub const COMPUTE_STEP_LIMIT: u32 = MESH_STEP_LIMIT;

/// The step limit of each kind of GPU entry (docs/shader-draw-form.md
/// §12.4 step 61): the steps a wave (compute, mesh) or a lane (vertex,
/// pixel) runs before it stops with `STEP_LIMITED`, so a runaway loop
/// ends instead of hanging the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepLimits {
    /// A compute program's waves, in its first and its wide entry.
    pub compute: u32,
    /// A mesh shader's waves.
    pub mesh: u32,
    /// A vertex lane.
    pub vertex: u32,
    /// A pixel's lane, or its quad's wave.
    pub pixel: u32,
}

/// The value of the step-limit switch that keeps [`StepLimits::BUILT_IN`].
pub const STEP_LIMITS_BUILT_IN: u64 = 1;
/// The value of the step-limit switch that removes the limit.
pub const STEP_LIMITS_OFF: u64 = 0;

impl StepLimits {
    /// Each kind's own limit.
    pub const BUILT_IN: StepLimits = StepLimits {
        compute: COMPUTE_STEP_LIMIT,
        mesh: MESH_STEP_LIMIT,
        vertex: VERTEX_STEP_LIMIT,
        pixel: PIXEL_STEP_LIMIT,
    };

    /// The same limit `steps` for every kind.
    pub const fn all(steps: u32) -> StepLimits {
        StepLimits {
            compute: steps,
            mesh: steps,
            vertex: steps,
            pixel: steps,
        }
    }

    /// The limits the step-limit switch's value `n` gives:
    /// [`STEP_LIMITS_BUILT_IN`] (its default) keeps [`Self::BUILT_IN`];
    /// [`STEP_LIMITS_OFF`] no limit, as before step 61; any other `n`
    /// that many steps for every kind, a value past `u32::MAX` read as no
    /// limit.
    pub fn from_switch(n: u64) -> StepLimits {
        match n {
            STEP_LIMITS_BUILT_IN => Self::BUILT_IN,
            STEP_LIMITS_OFF => Self::all(NO_STEP_LIMIT),
            n => Self::all(u32::try_from(n).unwrap_or(NO_STEP_LIMIT)),
        }
    }
}

/// A console shader out of its container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsoleShader {
    /// The hardware stage slot that holds the shader. Slot 4 held every
    /// vertex shader seen and slot 5 every pixel shader.
    pub hardware_stage: usize,
    /// The dwords ahead of the program, which tell one program from
    /// another.
    pub identity: [u32; IDENTITY_DWORDS],
    /// The program from its first instruction, with whatever padding the
    /// compiler put after its end.
    pub program: Vec<u32>,
    /// What else the container says of the shader.
    pub evidence: Evidence,
}

/// A fetching vertex shader's input record and its signature's elements.
pub type VertexInputs = (InputRecord, Vec<SignatureElement>);

/// A block or part kept as evidence: its bytes, none, or why it is not
/// read. Never a reason the shader is not read.
pub type Kept = Result<Option<Vec<u8>>, ContainerError>;

/// What a container says of its shader besides the code, kept raw until a
/// game run shows its shape (shader-resources.md PR 3). Bytes, not code:
/// [`evidence_line`] logs none of the code a pixel record holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evidence {
    /// The stage record, from its code offset up to the code.
    pub record: Vec<u8>,
    /// The user SGPR table's rows, or why they are not read.
    pub user_sgpr_table: Result<Vec<[u32; TABLE_ROW_DWORDS]>, ContainerError>,
    /// The second table's rows, or why they are not read.
    pub second_table: Result<Vec<[u32; TABLE_ROW_DWORDS]>, ContainerError>,
    /// The block of row type 0x12, when the block table has one, or why it
    /// is not read.
    pub same_in_all: Kept,
    /// The pipeline state validation part's data (`PSV0`), when there is
    /// one, or why it is not read.
    pub psv0: Kept,
    /// The input signature part's data (`ISG1`), when there is one, or why
    /// it is not read.
    pub isg1: Kept,
    /// The output signature part's data (`OSG1`), when there is one, or why
    /// it is not read.
    pub osg1: Kept,
}

impl Evidence {
    /// The hardware stage the record names.
    pub fn record_stage(&self) -> Result<u8, ContainerError> {
        let dword = u32_at(&self.record, RECORD_STAGE_AT, "record's hardware stage")?;
        Ok((dword & LOW_BYTE) as u8)
    }

    /// The user SGPRs the shader is launched with.
    pub fn user_sgprs(&self) -> Result<u16, ContainerError> {
        let dword = u32_at(&self.record, USER_SGPRS_AT, "user SGPR count")?;
        Ok(((dword >> HIGH_HALF_SHIFT) & LOW_BYTE) as u16)
    }

    /// The size of the waves a compute or pixel program was compiled for,
    /// by the mark in its record ([`WAVE_32_MARK`]), or why it is not
    /// known. A vertex record that calls a fetch holds [`FETCH_MARK`]
    /// there, which is not a size.
    pub fn marked_wave(&self) -> Result<Wave, String> {
        match self.wave_mark()? {
            0 => Ok(Wave::Wave64),
            WAVE_32_MARK => Ok(Wave::Wave32),
            mark => Err(format!("marked {mark:#x}, no known wave size")),
        }
    }

    /// Why a vertex or primitive program has no entry, when its record is
    /// marked as of anything but waves of 64 lanes: its entries run no
    /// other.
    fn marked_otherwise(&self) -> Result<(), String> {
        match self.wave_mark()? {
            0 | FETCH_MARK => Ok(()),
            mark => Err(format!(
                "marked {mark:#x}, where a vertex or primitive entry runs waves of 64 lanes alone"
            )),
        }
    }

    /// The low half of the record's dword that holds [`WAVE_32_MARK`].
    fn wave_mark(&self) -> Result<u32, String> {
        let dword = u32_at(&self.record, USER_SGPRS_AT, "wave size mark");
        Ok(dword.map_err(|e| e.to_string())? & LOW_HALF)
    }

    /// Which root arguments fill the shader's launch SGPRs
    /// ([`anaconda_pipeline::launch::stage`]), or why they are not taken.
    pub fn launch_sgprs(&self) -> Result<StageMap, LaunchRefusal> {
        match (self.user_sgprs(), &self.user_sgpr_table) {
            (Ok(user_sgprs), Ok(rows)) => sgprs::stage(user_sgprs, rows),
            _ => Err(LaunchRefusal::NotRead),
        }
    }

    /// The launch of a vertex's or pixel's lane ([`Evidence::launch_sgprs`])
    /// and the table slots its entry is lowered wide for
    /// ([`DrawEntry::table_slots`]): none, so a narrow entry, unless the
    /// launch names the view heap or the table of a root parameter other
    /// than 0, as table 0's region is the second every entry reads. When it
    /// does and its slots are refused, so is the launch, as no region would
    /// be given for what the entry reads there; and when it names no slot,
    /// which would say the entry is narrow
    /// ([`LaunchRefusal::HeapWithoutTable`]).
    fn lane_launch(&self) -> (Result<StageMap, LaunchRefusal>, Vec<(u8, u16)>) {
        let launch = self.launch_sgprs();
        let past_two = |source: &sgprs::Source| {
            matches!(
                source.kind,
                SourceKind::ViewHeap | SourceKind::Table { parameter: 1.. }
            )
        };
        match &launch {
            Ok(map) if map.sources.iter().any(past_two) => match self.table_slots() {
                Ok(slots) if slots.is_empty() => (Err(LaunchRefusal::HeapWithoutTable), slots),
                Ok(slots) => (launch, slots),
                Err(why) => (Err(why), Vec::new()),
            },
            _ => (launch, Vec::new()),
        }
    }

    /// Whether the launch rows name the view heap: the entry of a wide
    /// draw that does reads records by indices its data holds, so its loads
    /// reach commits no walk of its root arguments names, and it learns them
    /// from its stops ([`LaneLaunch::learns`], §12.4 step 134).
    fn names_view_heap(&self) -> bool {
        let named = |map: StageMap| map.sources.iter().any(|s| s.kind == SourceKind::ViewHeap);
        self.launch_sgprs().is_ok_and(named)
    }

    /// [`Evidence::lane_launch`] of a vertex's lane, or a pixel's, whose
    /// entry is wide whatever its rows name.
    fn wide_lane_launch(&self) -> (Result<StageMap, LaunchRefusal>, Vec<(u8, u16)>) {
        match self.table_slots() {
            Ok(slots) => (self.launch_sgprs(), slots),
            Err(why) => (Err(why), Vec::new()),
        }
    }

    /// [`Evidence::launch_sgprs`] for a compute program, whose rows start
    /// at s4 ([`anaconda_pipeline::launch::compute_stage`]).
    pub fn compute_launch_sgprs(&self) -> Result<StageMap, LaunchRefusal> {
        match (self.user_sgprs(), &self.user_sgpr_table) {
            (Ok(user_sgprs), Ok(rows)) => sgprs::compute_stage(user_sgprs, rows),
            _ => Err(LaunchRefusal::NotRead),
        }
    }

    /// The launch of a compute program's groups of `threads` threads in x,
    /// y and z, as the record's launch word ([`LAUNCH_WORD_AT`]) asks for
    /// it and of waves of the size it is marked with
    /// ([`Evidence::marked_wave`]), or why it is not followed.
    fn group_form(&self, threads: [u32; 3]) -> Result<GroupForm, String> {
        let word = u32_at(&self.record, LAUNCH_WORD_AT, "compute launch word")
            .map_err(|e| format!("launch word not read: {e}"))?;
        let user = word >> LAUNCH_USER_SGPRS_SHIFT & LAUNCH_USER_SGPRS;
        let counted = self.user_sgprs().map_err(|e| e.to_string())?;
        if user != u32::from(counted) {
            return Err(format!(
                "launch word {word:#x} of {user} user SGPRs, where the record has {counted}"
            ));
        }
        if word & LAUNCH_NOT_GIVEN != 0 {
            return Err(format!(
                "launch word {word:#x} asks for scratch or the group's size in an SGPR"
            ));
        }
        let more_numbers = word >> LAUNCH_THREAD_NUMBERS_SHIFT & LAUNCH_THREAD_NUMBERS;
        if more_numbers == LAUNCH_THREAD_NUMBERS {
            return Err(format!("launch word {word:#x} of no known thread numbers"));
        }
        Ok(GroupForm {
            wave: self.marked_wave()?,
            threads: threads.map(|n| n as usize),
            thread_numbers: 1 + more_numbers as usize,
            group_numbers: [0, 1, 2]
                .map(|axis| word >> (LAUNCH_GROUP_NUMBERS_SHIFT + axis) & 1 != 0),
            vgprs: self.vgprs_given(),
        })
    }

    /// The descriptor table slots the user-SGPR table names
    /// ([`anaconda_pipeline::launch::table_slots`]): root parameter and
    /// slot, once each.
    pub fn table_slots(&self) -> Result<Vec<(u8, u16)>, LaunchRefusal> {
        match &self.user_sgpr_table {
            Ok(rows) => sgprs::table_slots(rows),
            Err(_) => Err(LaunchRefusal::NotRead),
        }
    }

    /// The VGPRs the shader uses.
    pub fn vgprs(&self) -> Result<u16, ContainerError> {
        let dword = u32_at(&self.record, VGPRS_AT, "VGPR count")?;
        Ok((dword & LOW_HALF) as u16)
    }

    /// How far an index in M0 may reach (docs/shader-draw-form.md §12.4 step
    /// 116): [`Evidence::vgprs`], of those a wave has, and none where that is
    /// not read.
    fn vgprs_given(&self) -> usize {
        self.vgprs().map_or(0, |n| usize::from(n).min(VGPRS))
    }

    /// A vertex shader's input record ([`input::input_record`]): none for a
    /// shader with no fetch, or why it is not taken.
    pub fn input_record(&self) -> Result<Option<InputRecord>, InputRefusal> {
        // A record too short for its VGPR count is too short for its inputs.
        let short = InputRefusal::Short {
            len: self.record.len(),
        };
        input::input_record(&self.record, self.vgprs().map_err(|_| short)?)
    }

    /// A vertex shader's input record with its signature's elements, what
    /// [`input::plan`] joins: none for a shader with no fetch. With no
    /// signature part there are no elements, so the plan refuses every
    /// entry as `Unfed`; a part not read is refused as `SignatureUnread`.
    pub fn vertex_inputs(&self) -> Result<Option<VertexInputs>, InputRefusal> {
        let Some(record) = self.input_record()? else {
            return Ok(None);
        };
        let signature = match &self.isg1 {
            Ok(Some(isg1)) => input::signature(isg1)?,
            Ok(None) => Vec::new(),
            Err(why) => return Err(InputRefusal::SignatureUnread(why.clone())),
        };
        Ok(Some((record, signature)))
    }
}

/// Where a pixel shader's code is patched for render target `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportPatch {
    /// The render target.
    pub target: u8,
    /// The patch's first dword, counted from the code's start, identity
    /// included.
    pub at: u32,
    /// The export format whose snippet the shipped code holds there, if
    /// any.
    pub shipped: Option<u8>,
}

impl ConsoleShader {
    /// Where the runtime patches a pixel shader's code for each render
    /// target it writes, and which format's export the code ships with: the
    /// bound target's format chooses the code. Shaders of other stages have
    /// none.
    pub fn export_patches(&self) -> Result<Vec<ExportPatch>, ContainerError> {
        if self.hardware_stage != PIXEL_STAGE {
            return Ok(Vec::new());
        }
        let record = &self.evidence.record;
        let len = export_patch_dwords(record)?;
        let mut patches = Vec::new();
        for target in 0..EXPORT_TARGETS {
            let slot = export_slot(target);
            let at = u32_at(record, slot, "export patch offset")?;
            if at == NO_PATCH {
                continue;
            }
            let shipped: Vec<u8> = self.program[self.patch_window(at, len)?]
                .iter()
                .flat_map(|dword| dword.to_le_bytes())
                .collect();
            let mut found = None;
            for format in 0..EXPORT_FORMATS {
                if export_snippet(record, slot, format, len)? == shipped {
                    found.get_or_insert(format as u8);
                }
            }
            patches.push(ExportPatch {
                target: target as u8,
                at,
                shipped: found,
            });
        }
        Ok(patches)
    }

    /// The program the console runs when render target `n` is bound with
    /// export format `formats[n]`: each bound target's export patched in
    /// with its format's snippet, as the runtime does. The shipped code
    /// holds one format's export whatever the target is, so a draw lowers
    /// this, never [`ConsoleShader::program`]. Shaders of other stages are
    /// not patched.
    pub fn patched_program(&self, formats: &[ColourFormat]) -> Result<Vec<u32>, ContainerError> {
        let mut program = self.program.clone();
        if self.hardware_stage != PIXEL_STAGE {
            return Ok(program);
        }
        let record = &self.evidence.record;
        let len = export_patch_dwords(record)?;
        if formats.len() > EXPORT_TARGETS as usize {
            return Err(ContainerError::Unexpected {
                what: "bound render target count",
                found: formats.len() as u64,
            });
        }
        for (target, format) in (0u8..).zip(formats) {
            let slot = export_slot(target.into());
            let at = u32_at(record, slot, "export patch offset")?;
            // A bound target the shader does not write: nothing to patch
            // (run 204: 5,704 pipelines bind one); see `unwritten`.
            if at == NO_PATCH {
                continue;
            }
            let window = &mut program[self.patch_window(at, len)?];
            let field = format.field();
            let snippet = export_snippet(record, slot, field.into(), len)?;
            if snippet.iter().all(|&byte| byte == 0) {
                return Err(ContainerError::NoExportSnippet {
                    target,
                    format: field,
                });
            }
            for (dword, bytes) in window.iter_mut().zip(snippet.chunks_exact(DWORD)) {
                *dword = padded_dword(bytes);
            }
        }
        Ok(program)
    }

    /// Of the first `bound` render targets, those the pixel shader's export
    /// table has no patch for: it writes none of them, so the host must
    /// not either. Shaders of other stages write no target.
    pub fn unwritten(&self, bound: usize) -> Result<Vec<u8>, ContainerError> {
        if self.hardware_stage != PIXEL_STAGE {
            return Ok(Vec::new());
        }
        let mut unwritten = Vec::new();
        for target in (0u8..).take(bound.min(EXPORT_TARGETS as usize)) {
            let at = u32_at(
                &self.evidence.record,
                export_slot(target.into()),
                "export patch offset",
            )?;
            if at == NO_PATCH {
                unwritten.push(target);
            }
        }
        Ok(unwritten)
    }

    /// The dwords of [`ConsoleShader::program`] a patch of `len` dwords at
    /// `at`, counted from the code's start, covers. The table counts the
    /// identity, which is never patched, so a patch over it is refused, as
    /// is one past the program.
    fn patch_window(&self, at: u32, len: u32) -> Result<Range<usize>, ContainerError> {
        let start =
            (at as usize)
                .checked_sub(IDENTITY_DWORDS)
                .ok_or(ContainerError::Unexpected {
                    what: "export patch offset",
                    found: at.into(),
                })?;
        let window = start..start + len as usize;
        if window.end > self.program.len() {
            return Err(ContainerError::Truncated {
                what: "export patch",
                offset: at.into(),
                len: len.into(),
            });
        }
        Ok(window)
    }
}

/// How many dwords a pixel `record` says each target's patch is.
fn export_patch_dwords(record: &[u8]) -> Result<u32, ContainerError> {
    let len = u32_at(record, EXPORT_PATCH_DWORDS_AT, "export patch length")?;
    // With no dwords, every snippet would match the shipped code.
    if len == 0 || u64::from(len) * DWORD as u64 > EXPORT_SNIPPET_BYTES {
        return Err(ContainerError::Unexpected {
            what: "export patch length",
            found: len.into(),
        });
    }
    Ok(len)
}

/// Where a pixel record's export table keeps render target `target`'s slot.
fn export_slot(target: u64) -> u64 {
    EXPORT_TABLE_AT + target * EXPORT_SLOT_BYTES
}

/// The first `len` dwords of the snippet for export format `format` in the
/// export table `slot` of `record`.
fn export_snippet(
    record: &[u8],
    slot: u64,
    format: u64,
    len: u32,
) -> Result<&[u8], ContainerError> {
    let at = slot + SECOND_DWORD + format * EXPORT_SNIPPET_BYTES;
    slice(record, at, u64::from(len) * DWORD as u64, "export snippet")
}

/// Where a stage record keeps a table's offset in the payload and its row
/// count, and the names its errors give.
struct Table {
    offset_at: u64,
    count_at: u64,
    name: &'static str,
    offset_name: &'static str,
    count_name: &'static str,
}

/// Why a container gives no shader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    /// `what` needs `len` bytes at `offset` of the layer it is in, which
    /// ends before that.
    Truncated {
        /// What was being read.
        what: &'static str,
        /// Its offset in its layer.
        offset: u64,
        /// Its length in bytes.
        len: u64,
    },
    /// `what` holds `found`, which no shader seen had there.
    Unexpected {
        /// What was read.
        what: &'static str,
        /// What it held.
        found: u64,
    },
    /// The container has no `what`.
    Missing(&'static str),
    /// The packed shader is no zlib stream of the size it declares.
    Inflate {
        /// The unpacked size it declares.
        declared: u64,
    },
    /// The hardware stage slots in use, when that is not exactly one.
    Stages(Vec<usize>),
    /// Render target `target` is bound with `SPI_SHADER_EX_FORMAT`
    /// `format`, and the export table has no snippet for that format.
    NoExportSnippet {
        /// The render target.
        target: u8,
        /// The export format's field value.
        format: u32,
    },
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContainerError::Truncated { what, offset, len } => write!(
                f,
                "{what}: needs {len:#x} bytes at offset {offset:#x}, past the end"
            ),
            ContainerError::Unexpected { what, found } => {
                write!(f, "{what} is {found:#x}, which no shader seen had")
            }
            ContainerError::Missing(what) => write!(f, "the container has no {what}"),
            ContainerError::Inflate { declared } => write!(
                f,
                "the packed shader is no zlib stream of the {declared:#x} bytes it declares"
            ),
            ContainerError::Stages(slots) => write!(
                f,
                "hardware stage slots {slots:?} are in use; exactly one is expected"
            ),
            ContainerError::NoExportSnippet { target, format } => write!(
                f,
                "target {target} has no export snippet for format {format}"
            ),
        }
    }
}

impl std::error::Error for ContainerError {}

/// Reads the console shader out of `container`, the bytes a pipeline's
/// stage names.
pub fn read(container: &[u8]) -> Result<ConsoleShader, ContainerError> {
    let dxil =
        part(container, DXIL_TAG, "DXIL part")?.ok_or(ContainerError::Missing("DXIL part"))?;
    let rows = block_rows(dxil)?;
    let packed = block(dxil, rows, XDAT_PACKED_SHADER, "packed shader block")?
        .ok_or(ContainerError::Missing("packed shader block"))?;
    let shader = unpack(packed)?;
    let StageBytes {
        slot: hardware_stage,
        record,
        code,
        payload,
    } = stage_code(&shader)?;
    let (identity, program) = program(code)?;
    let kept = |part: Result<Option<&[u8]>, _>| part.map(|part| part.map(<[u8]>::to_vec));
    let evidence = Evidence {
        record: record.to_vec(),
        user_sgpr_table: table(payload, record, &USER_SGPR_TABLE),
        second_table: table(payload, record, &SECOND_TABLE),
        same_in_all: kept(block(dxil, rows, XDAT_SAME_IN_ALL, "block 0x12")),
        psv0: kept(part(container, PSV0_TAG, "PSV0 part")),
        isg1: kept(part(container, ISG1_TAG, "ISG1 part")),
        osg1: kept(part(container, OSG1_TAG, "OSG1 part")),
    };
    Ok(ConsoleShader {
        hardware_stage,
        identity,
        program,
        evidence,
    })
}

/// The rows of the table `which` of the stage `record` points at in
/// `payload`.
fn table(
    payload: &[u8],
    record: &[u8],
    which: &Table,
) -> Result<Vec<[u32; TABLE_ROW_DWORDS]>, ContainerError> {
    let count = u32_at(record, which.count_at, which.count_name)?;
    // A table with no rows has no offset: the records seen hold a slot's
    // unset value there.
    if count == 0 {
        return Ok(Vec::new());
    }
    let offset = u64_at(record, which.offset_at, which.offset_name)?;
    let row_bytes = (TABLE_ROW_DWORDS * DWORD) as u64;
    let rows = slice(payload, offset, u64::from(count) * row_bytes, which.name)?;
    Ok(rows
        .chunks_exact(row_bytes as usize)
        .map(|row| std::array::from_fn(|n| padded_dword(&row[n * DWORD..][..DWORD])))
        .collect())
}

/// One line on how the translator takes `container`: where its program
/// is, or why it gives no program. For the run log, as each pipeline is
/// made. With it, when the program is read, the lines for the log's one
/// mention of each distinct shader: its container's [`evidence_line`].
/// When `surveyed` the program is also lowered as a wave and walked again:
/// the line ends with what stops the wave, by name ([`crate::stop_name`]) and
/// count, and what the program holds behind those stops
/// ([`crate::survey`]), in counts,
/// goes before the evidence. Only when asked for: the title waits in its
/// create call meanwhile, and nothing but the log reads either
/// (docs/shader-draw-form.md §12.4 step 72).
pub fn report(container: &[u8], surveyed: bool) -> (String, Vec<String>) {
    let shader = match read(container) {
        Ok(shader) => shader,
        Err(error) => return (format!("not read: {error}"), Vec::new()),
    };
    let place = format!(
        "hardware stage {}, {} dwords",
        shader.hardware_stage,
        shader.program.len(),
    );
    let evidence = evidence_line(&shader);
    if !surveyed {
        return (place, vec![evidence]);
    }
    // What is no known size is surveyed as waves of 64 lanes: a vertex
    // record that calls a fetch holds 4 there, and no entry is made of a
    // compute or pixel program so marked.
    let wave = shader.evidence.marked_wave().unwrap_or(Wave::Wave64);
    let lowered = crate::lower_sized(&shader.program, wave, REPORT_STEP_LIMIT);
    let line = format!(
        "{place}, {} instructions lowered, {}",
        lowered.cost.instructions,
        stops_said(lowered.stops())
    );
    // A record not taken is said on the evidence and draw lines. Only a
    // vertex shader has a fetch to scan behind.
    let vertex = shader.hardware_stage == VERTEX_STAGE;
    let record = shader.evidence.input_record().ok().flatten();
    let record = record.filter(|_| vertex);
    let found = crate::survey_inputs(&shader.program, wave, record.as_ref());
    (line, vec![format!("survey: {place}, {found}"), evidence])
}

/// One line on what `shader`'s container says of it besides the code
/// ([`Evidence`]), as hex dwords: the stage record's nonzero dwords after
/// the code's offset and size, the decoded fields, the tables' rows, each
/// render target's export patch and the block and parts kept, whole. None
/// of the code a pixel record holds, and not the name after the code, is in
/// it; the `PSV0` part's string table, with its semantic and entry names,
/// is.
pub fn evidence_line(shader: &ConsoleShader) -> String {
    let evidence = &shader.evidence;
    let shown = |field: Result<u16, ContainerError>| match field {
        Ok(value) => value.to_string(),
        Err(error) => format!("not read ({error})"),
    };
    let record = &evidence.record;
    let mut line = format!(
        "evidence: record {:#x} bytes, hardware stage {}, user SGPRs {}, VGPRs {}, nonzero dwords:",
        record.len(),
        shown(evidence.record_stage().map(u16::from)),
        shown(evidence.user_sgprs()),
        shown(evidence.vgprs()),
    );
    let end = if shader.hardware_stage == PIXEL_STAGE {
        record.len().min(EXPORT_TABLE_AT as usize)
    } else {
        record.len()
    };
    let fields = record.get(RECORD_HEAD as usize..end).unwrap_or_default();
    for (n, dword) in fields.chunks(DWORD).enumerate() {
        let value = padded_dword(dword);
        if value != 0 {
            let at = RECORD_HEAD as usize + n * DWORD;
            let _ = write!(line, " +{at:#x}={value:08x}");
        }
    }
    for (name, rows) in [
        ("user SGPR table", &evidence.user_sgpr_table),
        ("second table", &evidence.second_table),
    ] {
        let _ = match rows {
            Ok(rows) => write!(line, "; {name} {rows:08x?}"),
            Err(error) => write!(line, "; {name} not read ({error})"),
        };
    }
    match shader.export_patches() {
        Ok(patches) => {
            for patch in patches {
                let shipped = patch.shipped.map_or("none".to_string(), |f| f.to_string());
                let _ = write!(
                    line,
                    "; target {} patched at dword {}, ships format {shipped}",
                    patch.target, patch.at
                );
            }
        }
        Err(error) => {
            let _ = write!(line, "; export patches not read ({error})");
        }
    }
    for (name, bytes) in [
        ("block 0x12", &evidence.same_in_all),
        ("PSV0", &evidence.psv0),
        ("ISG1", &evidence.isg1),
        ("OSG1", &evidence.osg1),
    ] {
        let _ = match bytes {
            Ok(Some(bytes)) => write!(
                line,
                "; {name} {:#x} bytes {}",
                bytes.len(),
                hex_dwords(bytes)
            ),
            Ok(None) => write!(line, "; no {name}"),
            Err(error) => write!(line, "; {name} not read ({error})"),
        };
    }
    line
}

/// `bytes` as little-endian dwords in hex, the last padded with zeros.
fn hex_dwords(bytes: &[u8]) -> String {
    let dwords: Vec<u32> = bytes.chunks(DWORD).map(padded_dword).collect();
    format!("{dwords:08x?}")
}

/// Up to four bytes as a little-endian dword, padded with zeros.
fn padded_dword(bytes: &[u8]) -> u32 {
    let mut dword = [0; DWORD];
    dword[..bytes.len()].copy_from_slice(bytes);
    u32::from_le_bytes(dword)
}

/// The launch map the title's first shaders show (docs/shader-draw-form.md
/// §4): the vertex index in v0.
pub(crate) const VERTEX_INDEX: u8 = 0;

/// A draw entry (docs/shader-draw-form.md §8 step 6) as [`draw_entries`]
/// makes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawEntry {
    /// The entry's HLSL ([`Lowered::vertex`] or [`Lowered::pixel`]).
    pub hlsl: String,
    /// The program's stop table ([`Lowered::stops`]): what each of the
    /// entry's `stops` buffer slots after the first two counts, in order.
    pub stops: Vec<Stop>,
    /// The parameters the entry hands on ([`Lowered::handed_on`]): what a
    /// geometry entry after a vertex entry takes ([`rectangle`](crate::rectangle));
    /// none for a pixel entry.
    pub handed_on: Vec<u8>,
    /// Which root arguments fill the stage's launch SGPRs, by its
    /// container's user-SGPR table ([`Evidence::launch_sgprs`]), or why
    /// they are not taken.
    pub user_sgprs: Result<StageMap, LaunchRefusal>,
    /// The descriptor table slots the stage's rows name, root parameter
    /// and slot, once each ([`Evidence::table_slots`]): a wide entry is
    /// given the regions of the tables and of the buffers in them
    /// (docs/shader-draw-form.md §12.4 steps 86 and 93). A mesh shader's
    /// entry is always wide; a vertex or pixel entry is
    /// ([`LaneLaunch::wide`](crate::LaneLaunch::wide)) when its rows name
    /// the table of a root parameter other than 0 or the view heap (step
    /// 104), and holds none here when they do not; or whatever they name, when
    /// it stores ([`DrawEntry::written`]) or fetches from several vertex
    /// buffers ([`Fetch::slots`]).
    pub table_slots: Vec<(u8, u16)>,
    /// What a pixel entry takes from a setup geometry entry
    /// ([`Lowered::setup`]): `None` when it reads no I, J, P10 or P20, so
    /// needs none, and for a vertex entry.
    pub setup: Option<Setup>,
    /// The size of the wave the entry's program runs as a lane of: what a
    /// pixel's record marks ([`Evidence::marked_wave`]), and 64 lanes for
    /// every other, which is not made of a record marked otherwise.
    pub wave: Wave,
    /// A vertex entry's fetch plan, which its lowering runs in place of
    /// the call at dword 0 (design vertex-fetch.md F6), or why the entry
    /// is lowered without it, stopping there with `NO_CALLEE`; none when
    /// [`draw_entries`] was given no layout, for a shader with no fetch,
    /// when its inputs are refused ([`Evidence::vertex_inputs`]) and for a
    /// pixel entry.
    pub fetch: Option<Result<Fetch, InputRefusal>>,
    /// The images the entry names ([`Lowered::images`]); a mesh shader's
    /// compute entry reads them, not its assembly entry.
    pub images: Vec<ImageUse>,
    /// The buffer a vertex or pixel entry stores to ([`Lowered::written`],
    /// docs/shader-draw-form.md §12.4 steps 130 and 138): the entry is then
    /// wide, and its launch block names the region that holds the buffer after
    /// its regions ([`crate::give_written`]). Or why an entry whose program has a buffer
    /// write its stage runs stops there; `None` for one with none, whose
    /// others are named by the entry's stops alone.
    pub written: Option<Result<BufferSite, String>>,
    /// For an entry that learns from its stops ([`Lowered::learns`]), the
    /// slots of its `stops` buffer that count a load from memory not given
    /// ([`not_given_stop_slots`](crate::not_given_stop_slots)), else `None`.
    /// It reads the commits draws' stops named through a table and its list
    /// ([`crate::learned_list`]), and that buffer has
    /// [`MISS_DWORDS`](crate::MISS_DWORDS) after its slots. A mesh shader's
    /// compute entry does both, and binds that buffer too
    /// ([`Lowered::mesh_waves`]).
    pub learns: Option<Vec<usize>>,
    /// The bound render targets a pixel entry does not draw to
    /// ([`ConsoleShader::unwritten`]): the host pipeline must mask their
    /// writes. None for a vertex entry.
    pub unwritten: Vec<u8>,
    /// A mesh shader's compute entry, which runs its waves before `hlsl`,
    /// its assembly entry ([`crate::assembly`]), draws them
    /// ([`mesh_entry`]); none for a vertex or pixel entry.
    pub mesh: Option<MeshEntry>,
}

/// The compute pass of a mesh shader's draw entry
/// (docs/shader-draw-form.md §12.3). The host fills each wave's status in
/// the `waves` buffer with a value that is not `ENDED` (0) before the
/// pass, or runs exactly two waves for each group it draws: a zeroed
/// state reads as a wave that ended with nothing exported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshEntry {
    /// The compute entry ([`Lowered::mesh_waves`]): HLSL for
    /// [`PROFILE`](crate::PROFILE), thread `x` running wave `x` of the
    /// pass.
    pub waves_hlsl: String,
    /// Dwords of one wave's state in its `waves` buffer
    /// ([`Layout::wave_dwords`](crate::Layout::wave_dwords)): a pass of
    /// `groups` groups needs `2 * groups` of them.
    pub wave_dwords: usize,
}

impl DrawEntry {
    /// Whether what this pixel entry launches its wave with is assumed, as
    /// `Hatch::InterpolationAssumed` counts: it interpolates (takes in I, J or
    /// an attribute's differences), runs its pixel's whole quad, or has its
    /// record's mark of waves of 32 lanes, whose meaning is assumed.
    pub fn launch_assumed(&self) -> bool {
        // The quad form's last stop (`crate::lower_quad`).
        let quad = matches!(
            self.stops.last(),
            Some(Stop::Program(Error::Refused { refusal, .. })) if *refusal == QUAD_NOT_READ
        );
        self.setup.is_some() || quad || self.wave == Wave::Wave32
    }

    /// The stop slots of the entry's `stops` buffer, as
    /// [`Lowered::draw_stop_slots`] gives them, or for a mesh shader's
    /// entry as [`mesh_stop_names`](crate::mesh_stop_names) names them: its
    /// dwords, but for those [`DrawEntry::learns`] adds.
    pub fn stop_slots(&self) -> usize {
        match self.mesh {
            Some(_) => crate::mesh::stop_slots(self.stops.len()),
            None => crate::draw::stop_slots(self.stops.len()),
        }
    }

    /// What each of those slots counts, in slot order
    /// ([`draw_stop_names`](crate::draw_stop_names), or
    /// [`mesh_stop_names`](crate::mesh_stop_names) for a mesh shader's
    /// entry): written from `stops` at each call and not kept, as an entry
    /// lives for the run and only the log reads them
    /// (docs/shader-draw-form.md §12.4 step 67.13b).
    pub fn stop_names(&self) -> Vec<String> {
        match self.mesh {
            Some(_) => crate::mesh_stop_names(&self.stops),
            None => crate::draw_stop_names(&self.stops),
        }
    }
}

/// A pipeline's input layout as it is copied at creation (design
/// vertex-fetch.md F3): its elements, or why they were not read.
pub type InputLayout = Result<Vec<InputElement>, String>;

/// The draw entries (docs/shader-draw-form.md §8 step 6) of a graphics
/// pipeline's vertex and pixel `containers`, whose colour slot `n` draws to
/// render target `n` of export format `targets[n]`: each entry, or why it
/// is not made. The pixel entry is lowered from the code patched for those
/// formats ([`ConsoleShader::patched_program`]). Given the pipeline's
/// input `layout`, a vertex shader with an input record is lowered with
/// its fetch (`vertex_lowering`); with none, as before (vertex fetch
/// 6b; the api passes one from vertex fetch 7a). Each half stops at its
/// kind's limit of `limits`.
// shortcut: the launch map, a one-to-one attribute linkage and slot `n` to
// target `n` are assumed, not read from the console's pipeline state; read
// them when a real shader needs them (§8 step 7).
pub fn draw_entries(
    vertex: &[u8],
    pixel: &[u8],
    targets: &[ColourFormat],
    layout: Option<&InputLayout>,
    limits: StepLimits,
) -> (Result<DrawEntry, String>, Result<DrawEntry, String>) {
    let (vertex, handed_on) = vertex_entry(vertex, layout, limits);
    (vertex, pixel_entry(pixel, targets, 0, handed_on, limits))
}

/// What a pipeline whose vertex stage is `code` reads from its vertex
/// buffers ([`Evidence::vertex_inputs`]): none for a `mesh` shader, which
/// reads its vertices itself, and for code that is not read, whose entry
/// says why.
pub fn vertex_inputs(code: &[u8], mesh: bool) -> Result<Option<VertexInputs>, InputRefusal> {
    if mesh {
        return Ok(None);
    }
    read(code).map_or(Ok(None), |shader| shader.evidence.vertex_inputs())
}

/// The vertex half of [`draw_entries`]: the entry of the vertex
/// `container` lowered with the pipeline's input `layout`, or why it is
/// not made; and what its lowering hands on to the pixel
/// ([`Lowered::handed_on`]), none when the container is not read or is
/// marked for waves of another size than 64 lanes, which no vertex entry
/// runs. The two depend on nothing else, so the api lowers each vertex
/// shader once for every pixel shader it is paired with. A lane stops at
/// [`StepLimits::vertex`] steps of `limits`.
pub fn vertex_entry(
    container: &[u8],
    layout: Option<&InputLayout>,
    limits: StepLimits,
) -> (Result<DrawEntry, String>, Option<Vec<u8>>) {
    let vertex = read(container)
        .map_err(|error| format!("not read: {error}"))
        .and_then(|shader| {
            let evidence = &shader.evidence;
            let marked = evidence.marked_otherwise();
            marked.map_err(|error| format!("not made: {error}"))?;
            let inputs = evidence.vertex_inputs();
            let lane = evidence.lane_launch();
            let launch = LaneLaunch {
                wide: !lane.1.is_empty(),
                learns: evidence.names_view_heap(),
                vgprs: evidence.vgprs_given(),
                ..LaneLaunch::default()
            };
            let lower =
                |launch| vertex_lowering(&shader.program, &inputs, layout, limits.vertex, launch);
            let (lowered, fetch) = lower(launch);
            let lane = match &fetch {
                Some(Ok(fetch)) if fetch.slots.len() > 1 => evidence.wide_lane_launch(),
                _ => lane,
            };
            if !stops_to_write(&lowered) {
                return Ok(((lane, fetch, None), lowered));
            }
            let (storing, storing_fetch) = lower(storing(launch));
            let written = match (storing.written().cloned(), &storing_fetch) {
                (None, Some(Err(why))) => {
                    Some(Err(format!("its fetch is refused: {}", why.name())))
                }
                (written, _) => written,
            };
            Ok(match written {
                Some(Ok(_)) => (
                    (evidence.wide_lane_launch(), storing_fetch, written),
                    storing,
                ),
                _ => ((lane, fetch, written), lowered),
            })
        });
    // The pixel takes in what the vertex hands on (`Linkage::handed_on`).
    let handed_on = vertex.as_ref().ok().map(|(_, lowered)| lowered.handed_on());
    let vertex = vertex.and_then(|((lane, fetch, written), lowered)| {
        let launch = Launch {
            vertex_index: Some(VERTEX_INDEX),
        };
        let made = entry(lowered.vertex(&launch), &lowered, lane);
        made.map(|made| DrawEntry {
            fetch,
            written,
            ..made
        })
    });
    (vertex, handed_on)
}

/// Whether a buffer write stops `lowered`, whose waves only read.
fn stops_to_write(lowered: &Lowered) -> bool {
    lowered.stops().iter().any(|stop| {
        let Stop::Program(Error::Refused { refusal, .. }) = stop else {
            return false;
        };
        *refusal == READ_ONLY
    })
}

/// `launch` of a wave that may store. A program lowered so is given more
/// regions, so that form is taken only for one that writes, and only when the
/// host can say which region it writes ([`Lowered::written`]).
fn storing(launch: LaneLaunch) -> LaneLaunch {
    LaneLaunch {
        wide: true,
        stores: true,
        ..launch
    }
}

/// The most dwords of state ([`Layout::wave_dwords`](crate::Layout::wave_dwords))
/// a pixel entry holds for its quad's lanes. Each is one of the 4,096
/// temporary registers Direct3D gives a stage, which the code's own share:
/// FXC took 4,050 with two small programs and refused 4,096 (X4505). Half
/// leaves room for any program's own, and is more than one that names every
/// VGPR, all a stage's inputs and every colour target has, unless it reads
/// nearly all of those inputs as half floats in both words.
const QUAD_STATE_MOST: usize = 2048;

/// How a pixel entry launches its wave, its I and J in v0 and v1 as its
/// [`PixelLaunch`] gives them: with its lane's quad, as helper lanes
/// (docs/shader-draw-form.md §11.2) or held (§11.7). A vertex's has none.
/// The wave is of the size its record marks ([`Evidence::marked_wave`]), and
/// wide by its rows ([`DrawEntry::table_slots`]) or for what it stores
/// ([`DrawEntry::written`]).
pub const PIXEL_LAUNCH: LaneLaunch = LaneLaunch {
    wave: Wave::Wave64,
    pixel_quads: true,
    barycentrics: Some(0),
    wide: false,
    learns: false,
    stores: false,
    vgprs: VGPRS,
};

/// The pixel half of [`draw_entries`]: the entry of the pixel `container`
/// patched for `targets`, those whose bit is set in `integer` integer
/// targets, taking in what the vertex hands on ([`vertex_entry`]), or why
/// it is not made. A lane stops at [`StepLimits::pixel`] steps of
/// `limits`. A program that needs its neighbours ([`Lowered::needs_quad`])
/// is lowered for its quad's four lanes ([`crate::lower_quad`]), unless
/// their state is past [`QUAD_STATE_MOST`]: then it stops where it needs
/// them.
pub fn pixel_entry(
    container: &[u8],
    targets: &[ColourFormat],
    integer: u8,
    handed_on: Option<Vec<u8>>,
    limits: StepLimits,
) -> Result<DrawEntry, String> {
    // The container is read; its export patch is what a refusal here names.
    let pixel = read(container)
        .map_err(|error| format!("not read: {error}"))
        .and_then(|shader| {
            let program = shader
                .patched_program(targets)
                .map_err(|error| format!("not patched: {error}"))?;
            let unwritten = shader
                .unwritten(targets.len())
                .map_err(|error| format!("not patched: {error}"))?;
            let wave = shader.evidence.marked_wave();
            let launched = shader.evidence.lane_launch();
            let launch = LaneLaunch {
                wave: wave.map_err(|error| format!("not made: {error}"))?,
                wide: !launched.1.is_empty(),
                learns: shader.evidence.names_view_heap(),
                vgprs: shader.evidence.vgprs_given(),
                ..PIXEL_LAUNCH
            };
            let lower = |launch| {
                let lane = crate::lower_lane_with(&program, limits.pixel, launch);
                let quad = lane
                    .needs_quad()
                    .then(|| crate::lower_quad(&program, limits.pixel, launch))
                    .filter(|quad| quad.layout.wave_dwords() <= QUAD_STATE_MOST);
                quad.unwrap_or(lane)
            };
            let lowered = lower(launch);
            let stored = stops_to_write(&lowered).then(|| lower(storing(launch)));
            let written = stored.as_ref().and_then(|stored| stored.written().cloned());
            let (launched, lowered) = match (stored, &written) {
                (Some(stored), Some(Ok(_))) => (shader.evidence.wide_lane_launch(), stored),
                _ => (launched, lowered),
            };
            Ok(((launched, written), lowered, unwritten, launch.wave))
        });
    pixel.and_then(|((lane, written), lowered, unwritten, wave)| {
        let linkage = Linkage {
            parameters: (0..PARAMETERS_OUT as u8).collect(),
            handed_on,
        };
        let targets: Vec<_> = (0u8..)
            .zip(targets)
            .filter(|(n, _)| !unwritten.contains(n))
            .map(|(n, &format)| ColourTarget {
                slot: n,
                target: n,
                format,
                integer: integer >> n & 1 != 0,
            })
            .collect();
        // The pipeline's setup geometry entry gives I and J to v0 and v1
        // (PERSP_CENTER, assumed: `Hatch::InterpolationAssumed`).
        let launch = PixelLaunch {
            barycentrics: PIXEL_LAUNCH.barycentrics,
        };
        let setup = lowered
            .setup(&linkage, &launch)
            .map_err(|e| format!("not made: {e}"))?;
        let made = entry(lowered.pixel(&linkage, &targets, &launch), &lowered, lane);
        made.map(|made| DrawEntry {
            setup,
            wave,
            written,
            unwritten,
            ..made
        })
    })
}

/// The entry of a mesh pipeline's primitive `container`, in place of
/// [`vertex_entry`]'s (docs/shader-draw-form.md §12.3), or why it is not
/// made; and what its lowering hands on to the pixel
/// ([`Lowered::handed_on`]), none when the container is not read, is not
/// of [`PRIMITIVE_STAGE`] or is marked for waves of another size than 64
/// lanes. The program is lowered for a mesh shader's
/// waves ([`crate::lower_mesh`]); the entry's `hlsl` is its assembly entry
/// ([`crate::assembly`]), its `mesh` the compute entry of its waves, and
/// [`stop_names`](DrawEntry::stop_names) those of a mesh shader. A mesh
/// shader has no fetch. A wave stops at [`StepLimits::mesh`] steps of
/// `limits`. When the table slots its rows name are refused though its
/// launch is not (a slot past 64 Ki descriptors), its
/// [`user_sgprs`](DrawEntry::user_sgprs) are that refusal, as no region
/// would be given for what it reads there.
pub fn mesh_entry(
    container: &[u8],
    limits: StepLimits,
) -> (Result<DrawEntry, String>, Option<Vec<u8>>) {
    let mesh = read(container)
        .map_err(|error| format!("not read: {error}"))
        .and_then(|shader| match shader.hardware_stage {
            PRIMITIVE_STAGE => {
                let marked = shader.evidence.marked_otherwise();
                marked.map_err(|error| format!("not made: {error}"))?;
                let vgprs = shader.evidence.vgprs_given();
                let learns = shader.evidence.names_view_heap();
                Ok((
                    (
                        shader.evidence.launch_sgprs(),
                        shader.evidence.table_slots(),
                    ),
                    crate::lower_mesh_given(&shader.program, vgprs, learns, limits.mesh),
                ))
            }
            stage => Err(format!(
                "not made: hardware stage {stage}, not the primitive stage {PRIMITIVE_STAGE}"
            )),
        });
    let handed_on = mesh.as_ref().ok().map(|(_, lowered)| lowered.handed_on());
    let mesh = mesh.and_then(|((user_sgprs, table_slots), lowered)| {
        let waves_hlsl = lowered.mesh_waves().map_err(|e| format!("not made: {e}"))?;
        let launch = match table_slots {
            Ok(slots) => (user_sgprs, slots),
            Err(why) => (user_sgprs.and(Err(why)), Vec::new()),
        };
        let made = entry(crate::assembly(&lowered), &lowered, launch)?;
        Ok(DrawEntry {
            mesh: Some(MeshEntry {
                waves_hlsl,
                wave_dwords: lowered.layout.wave_dwords(),
            }),
            ..made
        })
    });
    (mesh, handed_on)
}

/// Where the `PSV0` part's data keeps the bytes of its runtime info, which
/// follows: its first dword, in the part's public layout.
const PSV0_INFO_SIZE_BYTES: usize = 4;
/// Where that runtime info keeps the threads a group in x, y and z, in the
/// public layout's second revision: after the 24 bytes of the first
/// revision's fields and the 12 of the second's.
const PSV0_THREADS_AT: usize = 36;
/// Bytes of the runtime info's second revision, the first that holds the
/// threads.
const PSV0_INFO_WITH_THREADS: usize = PSV0_THREADS_AT + 3 * DWORD;

/// The threads a group in x, y and z of a compute shader whose container
/// holds `psv0`, the `PSV0` part's data, or why they are not read.
///
/// The public layout of that part, read as compute replay plan section 1.3
/// reads it: one mesh container seen holds `0x80, 1, 1` there, two waves
/// a group as the mesh shaders run. No compute container was seen yet when
/// this was written; a part too short for the threads, or a group with no
/// thread, is refused, never guessed.
pub fn group_threads(psv0: &[u8]) -> Result<[u32; 3], String> {
    let size = psv0
        .get(..PSV0_INFO_SIZE_BYTES)
        .map(padded_dword)
        .ok_or("no PSV0 runtime info size")? as usize;
    if size < PSV0_INFO_WITH_THREADS {
        return Err(format!(
            "a PSV0 runtime info of {size} bytes, too short for the threads a group"
        ));
    }
    let at = PSV0_INFO_SIZE_BYTES + PSV0_THREADS_AT;
    let threads = psv0
        .get(at..at + 3 * DWORD)
        .ok_or("a PSV0 part shorter than its runtime info")?;
    let threads: [u32; 3] = std::array::from_fn(|n| padded_dword(&threads[n * DWORD..][..DWORD]));
    if threads.contains(&0) {
        return Err(format!("{threads:?} threads a group"));
    }
    Ok(threads)
}

/// The compute entry of a compute program (compute replay plan C3), as
/// [`compute_entry`] makes it: what a host pass of its groups needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeEntry {
    /// The compute entry ([`Lowered::compute_waves`]): HLSL for
    /// [`PROFILE`](crate::PROFILE), thread `x` running group `first + x`.
    pub hlsl: String,
    /// The program's stop table ([`Lowered::stops`]).
    pub stops: Vec<Stop>,
    /// What each slot of the entry's `stops` buffer counts
    /// ([`draw_stop_names`](crate::draw_stop_names)).
    pub stop_names: Vec<String>,
    /// Which root arguments fill the launch SGPRs, by the container's
    /// user-SGPR table. The group's numbers go in the SGPRs after the user
    /// SGPRs (`anaconda_wave::compute::launch_wave`), from
    /// `launch.user_sgprs`.
    pub launch: StageMap,
    /// The descriptor table slots the rows name, root parameter and slot,
    /// once each ([`Evidence::table_slots`]): the only slots a dispatch
    /// reads its buffers from.
    pub table_slots: Vec<(u8, u16)>,
    /// The program's dwords, from which [`non_buffer_slots`] tells the
    /// slots of `table_slots` it never reads a buffer descriptor from.
    /// That survey is not made here, at the pipeline's creation, but at
    /// replay, once a program's dispatch is refused for a reason the slots
    /// can lift (`anaconda_memory::list::resolve::with_non_buffer_slots`).
    pub program: Vec<u32>,
    /// Dwords of one wave's state in the `waves` buffer
    /// ([`Layout::wave_dwords`](crate::Layout::wave_dwords)).
    pub wave_dwords: usize,
    /// The waves of a group: its `waves` buffer holds as many states a
    /// group (§12.4 step 35).
    pub waves_a_group: usize,
    /// The images the program reads, then those it stores to
    /// ([`Lowered::images`]).
    pub images: Vec<ImageUse>,
    /// Whether the program gathers from an assumed depth pyramid
    /// ([`Lowered::depth_assumed`]): each made dispatch of it counts
    /// `Hatch::DepthPyramidAssumed`.
    pub depth_assumed: bool,
    /// Whether the program loads scalars through a descriptor, whose
    /// dwords wholly past the bound read 0 ([`Lowered::past_bound_zero`]):
    /// each made dispatch of it counts `Hatch::ScalarLoadPastBoundZero`.
    pub past_bound_zero: bool,
    /// Whether the program holds an instruction whose result is not
    /// established ([`Lowered::approximations`]): each made dispatch of it
    /// counts `Hatch::ShaderApproximate`.
    pub approximate: bool,
    /// Whether the program's LDS is of the assumed size
    /// ([`Lowered::lds_assumed`]): each made dispatch of it counts
    /// `Hatch::LdsSizeAssumed`.
    pub lds_assumed: bool,
    /// The values of the shape tables the entry reads from buffers, rows
    /// then arguments
    /// ([`Lowered::shape_image`]): empty when its text holds them.
    pub shape_image: Vec<u32>,
    /// The rows at the start of `shape_image`; 0 when it is empty.
    pub shape_rows: usize,
    /// The form of a group, its threads and the numbers it is launched
    /// with: what `hlsl` was made for, and what [`compute_entry_wide`]
    /// makes the program's wide entry for.
    pub group: GroupForm,
    /// The step limit `hlsl` was lowered with ([`StepLimits::compute`]),
    /// which [`compute_entry_wide`] lowers the wide entry with, so both
    /// entries of a program stop at the same step.
    pub step_limit: u32,
}

/// Why a compute program has no [`ComputeEntry`]: the two ways replay
/// names (`Unresolved::ComputeUndescribed` and `ComputeGroupShared` in
/// `anaconda-memory`), each with the reason for the log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputeNotMade {
    /// Its container, threads a group, launch word or launch SGPR rows are
    /// not read as the plan reads them, or its lowering has no compute
    /// entry.
    Undescribed(String),
    /// Its groups are of more threads than a compute entry runs together:
    /// those of [`COMPUTE_GROUP_WAVES`](crate::COMPUTE_GROUP_WAVES) waves
    /// of 64 lanes, whatever size its own waves are.
    GroupShared(String),
}

impl fmt::Display for ComputeNotMade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComputeNotMade::Undescribed(why) => write!(f, "undescribed: {why}"),
            ComputeNotMade::GroupShared(why) => write!(f, "group shared: {why}"),
        }
    }
}

/// The compute entry of a compute pipeline's `container` (compute replay
/// plan C3), or why it is not made, refused in this order: the container
/// not read, its threads a group not read ([`group_threads`]), more than
/// [`COMPUTE_GROUP_WAVES`](crate::COMPUTE_GROUP_WAVES) waves of 64 lanes
/// hold (group shared), the record's launch word not read or asking for
/// what no wave is given ([`LAUNCH_WORD_AT`]), no known wave size
/// ([`Evidence::marked_wave`]), the launch SGPR rows not read, then the
/// lowering's own refusal of the entry. The program is lowered given
/// writable memory ([`crate::lower_compute_sized`]), as a compute group's
/// waves of the size it is marked with, which share an LDS and wait at
/// barriers (docs/shader-draw-form.md §12.4 step 35), each stopping at
/// [`StepLimits::compute`] steps of `limits`.
///
/// The hardware stage is not checked: the pipeline is made by the compute
/// description form. The launch SGPR rows are read from s4
/// ([`Evidence::compute_launch_sgprs`]), as the title's compute programs'
/// code shows: the rows end at the user SGPR count, the group's numbers are
/// in the SGPRs after them and the thread's numbers in its group from v0.
pub fn compute_entry(container: &[u8], limits: StepLimits) -> Result<ComputeEntry, ComputeNotMade> {
    let ComputeRead {
        program,
        group,
        launch,
        table_slots,
    } = ComputeRead::of(container)?;
    let regions = crate::COMPUTE_REGIONS_FIRST;
    let lowered = crate::lower_compute_sized(&program, group, regions, limits.compute);
    let hlsl = lowered
        // No more threads than COMPUTE_GROUP_WAVES waves', as read, so it
        // fits.
        .compute_waves(group)
        .map_err(|e| ComputeNotMade::Undescribed(format!("not made: {e}")))?;
    Ok(ComputeEntry {
        hlsl,
        stops: lowered.stops().to_vec(),
        stop_names: crate::draw_stop_names(lowered.stops()),
        launch,
        table_slots,
        wave_dwords: lowered.layout.wave_dwords(),
        waves_a_group: group.waves(),
        images: lowered.images().to_vec(),
        depth_assumed: lowered.depth_assumed(),
        past_bound_zero: lowered.past_bound_zero(),
        approximate: !lowered.approximations().is_empty(),
        lds_assumed: lowered.lds_assumed(),
        shape_image: lowered.shape_image().0.to_vec(),
        shape_rows: lowered.shape_image().1,
        program,
        group,
        step_limit: limits.compute,
    })
}

/// Why [`compute_entry`] would refuse `container` before it lowers it, in
/// the same order, or none when there is an entry to lower: what a
/// pipeline's creation tells of its program without the lowering
/// (docs/shader-draw-form.md §12.4 step 76).
pub fn compute_refusal(container: &[u8]) -> Option<ComputeNotMade> {
    ComputeRead::of(container).err()
}

/// What [`compute_entry`] reads of a container before it lowers its
/// program.
struct ComputeRead {
    program: Vec<u32>,
    group: GroupForm,
    launch: StageMap,
    table_slots: Vec<(u8, u16)>,
}

impl ComputeRead {
    /// Read from `container`, or why there is no entry to lower.
    fn of(container: &[u8]) -> Result<ComputeRead, ComputeNotMade> {
        use crate::COMPUTE_GROUP_WAVES;
        use anaconda_wave::compute::GROUP_THREADS;
        let undescribed = ComputeNotMade::Undescribed;
        let shader = read(container).map_err(|e| undescribed(format!("not read: {e}")))?;
        let threads = evidence_threads(&shader.evidence).map_err(undescribed)?;
        // Checked: three u32 counts from the title can overflow a u64 product.
        let total = threads
            .iter()
            .try_fold(1u64, |total, &n| total.checked_mul(u64::from(n)));
        let most = COMPUTE_GROUP_WAVES * GROUP_THREADS;
        if total.map_or(true, |total| total > most as u64) {
            return Err(ComputeNotMade::GroupShared(format!(
                "{threads:?} threads a group, more than {most}"
            )));
        }
        let group = shader.evidence.group_form(threads).map_err(undescribed)?;
        let launch = shader
            .evidence
            .compute_launch_sgprs()
            .map_err(|e| undescribed(format!("launch SGPRs: {e}")))?;
        // The rows were just read whole, so a refusal here is a table slot's.
        let table_slots = shader
            .evidence
            .table_slots()
            .map_err(|e| undescribed(format!("table slots: {e}")))?;
        Ok(ComputeRead {
            program: shader.program,
            group,
            launch,
            table_slots,
        })
    }
}

/// The wide compute entry of `program`, a [`ComputeEntry::program`], for
/// groups of the form `group` ([`ComputeEntry::group`]) stopping at
/// `step_limit` ([`ComputeEntry::step_limit`]): as
/// [`compute_entry`]'s, given [`COMPUTE_REGIONS`](crate::COMPUTE_REGIONS)
/// regions ([`crate::lower_compute_sized`], docs/shader-draw-form.md
/// §12.4 step 46), or why the lowering made none. As costly as lowering
/// the program: for a compile worker, made only for a program whose
/// dispatch wants more regions than its entry has, never by
/// [`compute_entry`].
pub fn compute_entry_wide(
    program: &[u32],
    group: GroupForm,
    step_limit: u32,
) -> Result<String, String> {
    crate::lower_compute_sized(program, group, crate::COMPUTE_REGIONS, step_limit)
        .compute_waves(group)
        .map_err(|e| format!("not made: {e}"))
}

/// The slots of `table_slots` (root parameter and slot) that `program`,
/// run as waves of size `wave` and launched as `launch` says, never reads
/// a buffer descriptor from, by the provenance pass
/// (`provenance::table_slots_read_as_buffers`): none when the pass cannot
/// tell where a buffer descriptor comes from. A slot read only by an image
/// instruction is among them; that instruction stops the wave by its own
/// name when the lowering does not run it: a dispatch passes over such a
/// slot whatever it holds (an image's T#, a buffer view it opens no region
/// for), where it refuses any other slot holding no buffer view
/// (`anaconda_memory::list::resolve::dispatch_buffers`).
///
/// It surveys the whole program, as costly as its lowering, so it is
/// asked only when a dispatch is refused without it (docs/shader-draw-form.md
/// §12.4 step 26), with a [`ComputeEntry`]'s `program`, `group.wave`,
/// `launch` and `table_slots`.
pub fn non_buffer_slots(
    program: &[u32],
    wave: Wave,
    launch: &StageMap,
    table_slots: &[(u8, u16)],
) -> Vec<(u8, u16)> {
    use std::collections::{BTreeMap, BTreeSet};
    let parameters: BTreeMap<usize, u8> = launch
        .sources
        .iter()
        .filter_map(|source| match source.kind {
            SourceKind::Table { parameter } => Some((usize::from(source.first), parameter)),
            _ => None,
        })
        .collect();
    let tables = parameters.keys().copied().collect();
    let mut emitter = crate::emit::Emitter::surveying(program, wave);
    let cases = crate::emit::reach(&mut emitter);
    let Some(read) = crate::provenance::table_slots_read_as_buffers(&cases, &tables) else {
        return Vec::new();
    };
    // A slot past 64 Ki descriptors is no slot the rows name.
    let buffer_slots: BTreeSet<(u8, u16)> = read
        .into_iter()
        .filter_map(|(sgpr, slot)| Some((*parameters.get(&sgpr)?, u16::try_from(slot).ok()?)))
        .collect();
    table_slots
        .iter()
        .filter(|slot| !buffer_slots.contains(slot))
        .copied()
        .collect()
}

/// The threads a group `evidence`'s `PSV0` part holds ([`group_threads`]),
/// or why they are not read.
fn evidence_threads(evidence: &Evidence) -> Result<[u32; 3], String> {
    match &evidence.psv0 {
        Ok(Some(psv0)) => group_threads(psv0),
        Ok(None) => Err("no PSV0 part".to_string()),
        Err(e) => Err(format!("PSV0 not read: {e}")),
    }
}

/// The most launch runs [`compute_launch_line`] names; the rest are
/// counted.
const LAUNCH_RUNS_SAID: usize = 8;

/// One short line on what a compute program's `container` says of its
/// launch, whether its entry is made or not (compute replay plan E, D):
/// its threads a group, its user SGPRs, its user-SGPR rows counted by
/// kind, and the launch SGPRs they fill (the first [`LAUNCH_RUNS_SAID`]
/// runs) with the group's first SGPR, or why they are not taken, then which
/// of its group's and its thread's numbers a wave is given
/// ([`GroupForm`]) and whether its waves are of 32 lanes, or why its
/// launch is not followed, and the `PSV0` runtime info past the threads,
/// if any ([`psv0_past_threads`]).
/// The raw rows are [`compute_rows_line`]'s.
pub fn compute_launch_line(container: &[u8]) -> String {
    let shader = match read(container) {
        Ok(shader) => shader,
        Err(e) => return format!("launch not read: {e}"),
    };
    let evidence = &shader.evidence;
    let (threads, numbers) = match evidence_threads(evidence) {
        Ok(threads) => {
            let numbers = match evidence.group_form(threads) {
                Ok(form) => {
                    let group = ["x", "y", "z"].iter().zip(form.group_numbers);
                    let group: String = group.filter(|(_, n)| *n).map(|(axis, _)| *axis).collect();
                    let thread = &"xyz"[..form.thread_numbers];
                    let waves = wave_said(form.wave);
                    format!(", group numbers {group:?}, thread numbers {thread:?}{waves}")
                }
                Err(why) => format!(", launch not followed: {why}"),
            };
            (format!("{threads:?}"), numbers)
        }
        Err(why) => (format!("not read ({why})"), String::new()),
    };
    let user_sgprs = match evidence.user_sgprs() {
        Ok(n) => n.to_string(),
        Err(e) => format!("not read ({e})"),
    };
    let rows = match &evidence.user_sgpr_table {
        Ok(rows) => {
            let mut kinds = std::collections::BTreeMap::<u32, usize>::new();
            for row in rows {
                *kinds.entry(row[0]).or_default() += 1;
            }
            let kinds: Vec<_> = kinds
                .iter()
                .map(|(k, n)| format!("kind {k} x{n}"))
                .collect();
            format!("{} ({})", rows.len(), kinds.join(", "))
        }
        Err(e) => format!("not read ({e})"),
    };
    let launch = match evidence.compute_launch_sgprs() {
        Ok(map) => {
            let mut runs: Vec<_> = map
                .sources
                .iter()
                .take(LAUNCH_RUNS_SAID)
                .map(ToString::to_string)
                .collect();
            if map.sources.len() > LAUNCH_RUNS_SAID {
                runs.push(format!("and {} more", map.sources.len() - LAUNCH_RUNS_SAID));
            }
            runs.push(format!("group s{}", map.user_sgprs));
            format!("launch {}", runs.join(", "))
        }
        Err(why) => format!("launch not taken: {why}"),
    };
    let past = psv0_past_threads(evidence).map_or(String::new(), |dwords| {
        format!(", PSV0 info past the threads {dwords}")
    });
    format!(
        "threads a group {threads}, user SGPRs {user_sgprs}, rows {rows}, {launch}{numbers}{past}"
    )
}

/// The dwords of the `PSV0` part's runtime info after the threads a
/// group, in hex, when it holds any: where a compute program's LDS size
/// may be given, logged until one is found (docs/shader-draw-form.md
/// §12.4 step 35, the evidence step L0). The whole part and the stage
/// record are [`evidence_line`]'s.
fn psv0_past_threads(evidence: &Evidence) -> Option<String> {
    let Ok(Some(psv0)) = &evidence.psv0 else {
        return None;
    };
    let size = psv0.get(..PSV0_INFO_SIZE_BYTES).map(padded_dword)? as usize;
    let info = psv0.get(PSV0_INFO_SIZE_BYTES..PSV0_INFO_SIZE_BYTES + size)?;
    let past = info
        .get(PSV0_INFO_WITH_THREADS..)
        .filter(|past| !past.is_empty())?;
    Some(hex_dwords(past))
}

/// What the compute program `container`'s code says of a refused
/// dispatch's writes ([`compute_writes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeWrites {
    /// The slots a dispatch writes through, one mask a table
    /// ([`sgprs::WriteSlots`]: by root parameter, then the view heap's),
    /// when it holds writes only through descriptors in the first bytes
    /// read of its root tables and of the view heap: its launch rows are
    /// read and taken, each a table's, root constants' or the view heap's
    /// base (a root view's writes are in no table; a row kind whose
    /// contents are not known may reach anything), and every write its
    /// survey reaches goes through a V# loaded whole off a table's or the
    /// heap's SGPR at a fixed offset within those bytes that starts a slot
    /// (`provenance::writes_within_tables`). Two rows of one parameter
    /// share its mask. The slots the rows name bound nothing: a program
    /// loads at its own offsets from the table's address. What it may
    /// write is then named by the writable views the queue reads in those
    /// slots of each table (docs/shader-draw-form.md §12.4 steps 18, 33
    /// and 34) and of the heap's first records (step 21). Why not
    /// otherwise: a V# loaded off the heap at an offset the program
    /// computes is not followed, so such a program's writes stay not
    /// known.
    pub slots: Result<sgprs::WriteSlots, WritesUnknown>,
    /// How many slots of each table its launch rows name
    /// ([`sgprs::slots_named`]): how much of each the queue reads
    /// (docs/shader-draw-form.md §12.4 step 41). All 0 when its rows are
    /// not read.
    pub slots_named: sgprs::SlotsNamed,
    /// Whether its launch names the view heap's base
    /// (`SourceKind::ViewHeap`, §12.4 step 21). A dispatch of a program
    /// whose rows cannot be read is refused before its launch is filled.
    pub view_heap: bool,
}

impl fmt::Display for ComputeWrites {
    /// `write slots {table 1: 0x3, heap: 0x1}`, each table a store goes
    /// through, or `write slots not known: ` and why.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let slots = match &self.slots {
            Ok(slots) => slots,
            Err(why) => return write!(f, "write slots not known: {why}"),
        };
        let said: Vec<_> = slots
            .iter()
            .enumerate()
            .filter(|&(_, &mask)| !mask.is_empty())
            .map(|(index, mask)| match index {
                sgprs::WRITE_SLOTS_HEAP => format!("heap: {mask:#x}"),
                _ => format!("table {index}: {mask:#x}"),
            })
            .collect();
        write!(f, "write slots {{{}}}", said.join(", "))
    }
}

/// Why a compute program's write slots are not known ([`ComputeWrites`]):
/// its launch's reasons, then its code's
/// (`provenance::writes_within_tables`). Each says, in a run's log, which
/// gate keeps the program's writes unknown (docs/shader-draw-form.md
/// §12.4 step 34).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritesUnknown {
    /// Its container or its launch rows were not read or not taken, or it
    /// is marked with no known wave size.
    NotRead,
    /// A row is a root view's: its writes are in no table.
    RootView,
    /// A row of this kind, whose contents are not known.
    RowKind(u8),
    /// A store goes through the table of this root parameter, past
    /// [`sgprs::WRITE_SLOT_TABLES`].
    ParameterPast(u8),
    /// An instruction it reaches was not decoded.
    NotDecoded,
    /// A jump or call to a register, or a path behind a call with no
    /// callee linked.
    NotFollowed,
    /// A flat, global or scalar write.
    MemoryWrite,
    /// A buffer store through a descriptor not loaded whole off a table or
    /// the heap at a fixed offset.
    NotOffATable,
    /// A buffer store through a descriptor at this byte offset in its
    /// table, which starts no slot.
    NoSlot(u64),
    /// A buffer store through a descriptor at this byte offset in its
    /// table, past the slots a write mask has a bit for
    /// (`anaconda_pipeline::launch::SlotMask`, docs/shader-draw-form.md
    /// §12.4 step 41), or past the bytes given: how many descriptors a
    /// read would need.
    PastRead(u64),
}

impl fmt::Display for WritesUnknown {
    /// Without a comma, so a run's log counts them by one grep.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRead => write!(f, "launch rows not read"),
            Self::RootView => write!(f, "a root view row"),
            Self::RowKind(kind) => write!(f, "a row of kind {kind} not known"),
            Self::ParameterPast(parameter) => {
                write!(f, "a store through the table of parameter {parameter}")
            }
            Self::NotDecoded => write!(f, "an instruction not decoded"),
            Self::NotFollowed => write!(f, "a jump or call not followed"),
            Self::MemoryWrite => write!(f, "a flat or global or scalar write"),
            Self::NotOffATable => {
                write!(
                    f,
                    "a store through a descriptor not loaded whole off a table"
                )
            }
            Self::NoSlot(offset) => write!(f, "a store at offset {offset:#x} that starts no slot"),
            Self::PastRead(offset) => {
                write!(f, "a store at offset {offset:#x} past the bytes read")
            }
        }
    }
}

/// What the compute program `container`'s code says of its writes, when
/// the queue reads `read_bytes` of each root table and of the view heap
/// ([`ComputeWrites`]). Neither is so when the container or its rows
/// cannot be read.
pub fn compute_writes(container: &[u8], read_bytes: u64) -> ComputeWrites {
    let not_read = ComputeWrites {
        slots: Err(WritesUnknown::NotRead),
        slots_named: sgprs::NO_SLOTS_NAMED,
        view_heap: false,
    };
    let Ok(shader) = read(container) else {
        return not_read;
    };
    let evidence = &shader.evidence;
    let (Ok(map), Ok(wave)) = (evidence.compute_launch_sgprs(), evidence.marked_wave()) else {
        return not_read;
    };
    let view_heap = map.sources.iter().any(|s| s.kind == SourceKind::ViewHeap);
    let slots = write_slots(&shader.program, wave, &map, read_bytes);
    // The rows were read with the map, so this only walks them.
    let table_slots = shader.evidence.table_slots().unwrap_or_default();
    ComputeWrites {
        slots,
        slots_named: sgprs::slots_named(&table_slots),
        view_heap,
    }
}

/// [`ComputeWrites::slots`] of `program`, run as waves of size `wave` and
/// launched as `map` says, when the queue reads `read_bytes` of each table: each table SGPR's mask
/// (`provenance::writes_within_tables`) put at its row's root parameter,
/// or the heap's index.
fn write_slots(
    program: &[u32],
    wave: Wave,
    map: &StageMap,
    read_bytes: u64,
) -> Result<sgprs::WriteSlots, WritesUnknown> {
    // Each table SGPR's root parameter, `None` for the view heap's.
    let mut parameters = std::collections::BTreeMap::new();
    for source in &map.sources {
        let parameter = match source.kind {
            SourceKind::Table { parameter } => Some(parameter),
            SourceKind::ViewHeap => None,
            SourceKind::Constants { .. } => continue,
            SourceKind::View { .. } => return Err(WritesUnknown::RootView),
            SourceKind::Unknown { kind } => return Err(WritesUnknown::RowKind(kind)),
        };
        parameters.insert(usize::from(source.first), parameter);
    }
    let tables = parameters.keys().copied().collect();
    let mut emitter = crate::emit::Emitter::surveying(program, wave);
    let cases = crate::emit::reach(&mut emitter);
    let masks = crate::provenance::writes_within_tables(&cases, &tables, read_bytes)?;
    let mut slots = sgprs::WriteSlots::default();
    for (sgpr, mask) in masks.into_iter().filter(|&(_, mask)| !mask.is_empty()) {
        let index = match parameters.get(&sgpr).copied() {
            Some(None) => sgprs::WRITE_SLOTS_HEAP,
            Some(Some(parameter)) if usize::from(parameter) < sgprs::WRITE_SLOT_TABLES => {
                usize::from(parameter)
            }
            Some(Some(parameter)) => return Err(WritesUnknown::ParameterPast(parameter)),
            // The pass gives a mask only for an SGPR it was given.
            None => return Err(WritesUnknown::NotOffATable),
        };
        slots[index] = slots[index].union(mask);
    }
    Ok(slots)
}

/// A compute program's `container`'s user-SGPR table rows, raw, for a
/// program `ANACONDA_DUMP_COMPUTE` names.
pub fn compute_rows_line(container: &[u8]) -> String {
    match read(container).map(|shader| shader.evidence.user_sgpr_table) {
        Ok(Ok(rows)) => format!("user SGPR table {rows:08x?}"),
        Ok(Err(e)) => format!("user SGPR table not read: {e}"),
        Err(e) => format!("user SGPR table not read: {e}"),
    }
}

/// One line on [`compute_entry`]'s `entry`: made and what in its program
/// stops a wave, or why it is not made.
pub fn compute_line(entry: &Result<ComputeEntry, ComputeNotMade>) -> String {
    match entry {
        Ok(entry) => format!(
            "compute entry made ({}{})",
            stops_said(&entry.stops),
            if entry.depth_assumed {
                ", gathers assumed far depth"
            } else {
                ""
            }
        ),
        Err(why) => format!("compute entry {why}"),
    }
}

/// A vertex `program` lowered for a draw, with its fetch plan (design
/// vertex-fetch.md F5, F6) when `layout` is given and `inputs` holds a
/// record: [`input::plan`] joins them, the scan behind the call passes
/// over what the lowering reaches, and the lowering runs the fetch in
/// place of the call ([`crate::lower_lane_fetching`]). A refused plan or
/// scan is lowered as with no layout, stopping at dword 0 with
/// `NO_CALLEE`, beside the refusal. No layout, no record or `inputs`
/// refused (the api's draw line says why): no fetch is tried.
/// Either way a lane stops at `step_limit` steps and is launched as `lane`
/// says.
pub(crate) fn vertex_lowering(
    program: &[u32],
    inputs: &Result<Option<VertexInputs>, InputRefusal>,
    layout: Option<&InputLayout>,
    step_limit: u32,
    lane: LaneLaunch,
) -> (Lowered, Option<Result<Fetch, InputRefusal>>) {
    let unfetched = || crate::lower_lane_with(program, step_limit, lane);
    let Some(layout) = layout else {
        return (unfetched(), None);
    };
    let Ok(Some((record, signature))) = inputs else {
        return (unfetched(), None);
    };
    let elements = layout.as_deref().ok();
    let fetched = input::plan(record, signature, elements).and_then(|plan| {
        let executable = plan.executable(record);
        let lowered =
            crate::lower_lane_behind_call(program, step_limit, &executable, record, lane)?;
        Ok((lowered, plan))
    });
    match fetched {
        Ok((lowered, plan)) => (lowered, Some(Ok(plan))),
        Err(why) => (unfetched(), Some(Err(why))),
    }
}

/// `stops` by name ([`crate::stop_name`]) and count, or that the program runs
/// whole. A name refused for how its instruction is written has the first
/// such instruction, with its words (docs/shader-draw-form.md §12.4 step
/// 129).
fn stops_said(stops: &[Stop]) -> String {
    let counts = crate::stops_by_name(stops);
    if counts.is_empty() {
        return "runs whole".to_string();
    }
    let mut written = BTreeMap::new();
    for stop in stops {
        if let Stop::Program(Error::Refused {
            instruction,
            refusal,
            ..
        }) = stop
        {
            if refusal.of_the_form() {
                written.entry(crate::stop_name(stop)).or_insert(instruction);
            }
        }
    }
    let mut line = "stops at:".to_string();
    for (name, count) in counts {
        let _ = write!(line, " {name} x{count}");
        if let Some(first) = written.get(&name) {
            let _ = write!(line, " [{first}]");
        }
    }
    line
}

/// The entry of `lowered` whose HLSL is `hlsl`, launched from
/// `user_sgprs` and naming `table_slots`, or why it is not made.
fn entry(
    hlsl: Result<String, DrawError>,
    lowered: &Lowered,
    (user_sgprs, table_slots): (Result<StageMap, LaunchRefusal>, Vec<(u8, u16)>),
) -> Result<DrawEntry, String> {
    let hlsl = hlsl.map_err(|e| format!("not made: {e}"))?;
    Ok(DrawEntry {
        hlsl,
        stops: lowered.stops().to_vec(),
        handed_on: lowered.handed_on(),
        user_sgprs,
        table_slots,
        setup: None,
        wave: Wave::Wave64,
        fetch: None,
        images: lowered.images().to_vec(),
        written: None,
        learns: lowered
            .learns()
            .then(|| crate::not_given_stop_slots(lowered.stops())),
        unwritten: Vec::new(),
        mesh: None,
    })
}

/// One line on [`draw_entries`]' `vertex` and `pixel`: whether each entry
/// is made and what in its program stops a wave, or why it is not made.
/// The pixel's stops are those of the code patched for the bound targets,
/// which [`report`] does not lower.
pub fn draw_line(
    vertex: Result<&DrawEntry, &String>,
    pixel: Result<&DrawEntry, &String>,
) -> String {
    let said = |entry: Result<&DrawEntry, &String>| match entry {
        Ok(entry) => format!(
            "made ({}{}{}{})",
            stops_said(&entry.stops),
            fetch_said(&entry.fetch),
            written_said(&entry.written),
            wave_said(entry.wave)
        ),
        Err(why) => why.clone(),
    };
    format!(
        "draw entries: vertex {}, pixel {}",
        said(vertex),
        said(pixel)
    )
}

/// What a log line adds for a program run in waves of `wave`: nothing for
/// waves of 64 lanes.
fn wave_said(wave: Wave) -> &'static str {
    match wave {
        Wave::Wave32 => ", waves of 32 lanes",
        Wave::Wave64 => "",
    }
}

/// A vertex entry's `fetch` as [`draw_line`] says it: nothing when no
/// fetch was tried.
fn fetch_said(fetch: &Option<Result<Fetch, InputRefusal>>) -> String {
    match fetch {
        None => String::new(),
        Some(Ok(_)) => "; fetches".to_string(),
        Some(Err(why)) => format!("; fetch refused: {}", why.name()),
    }
}

/// What a vertex or pixel entry stores to, as [`draw_line`] says it: nothing
/// when its program has no buffer write its stage runs.
fn written_said(written: &Option<Result<BufferSite, String>>) -> String {
    match written {
        None => String::new(),
        Some(Ok(_)) => "; stores".to_string(),
        Some(Err(why)) => format!("; store not followed: {why}"),
    }
}

/// `len` bytes at `offset` of `bytes`. Every read goes through here, so a
/// short or hostile container is an error, never a panic.
fn slice<'a>(
    bytes: &'a [u8],
    offset: u64,
    len: u64,
    what: &'static str,
) -> Result<&'a [u8], ContainerError> {
    let range = usize::try_from(offset)
        .ok()
        .zip(usize::try_from(len).ok())
        .and_then(|(start, len)| Some(start..start.checked_add(len)?));
    range
        .and_then(|range| bytes.get(range))
        .ok_or(ContainerError::Truncated { what, offset, len })
}

pub(crate) fn u32_at(bytes: &[u8], offset: u64, what: &'static str) -> Result<u32, ContainerError> {
    let field = slice(bytes, offset, 4, what)?;
    Ok(u32::from_le_bytes(field.try_into().expect("four bytes")))
}

fn u64_at(bytes: &[u8], offset: u64, what: &'static str) -> Result<u64, ContainerError> {
    let field = slice(bytes, offset, 8, what)?;
    Ok(u64::from_le_bytes(field.try_into().expect("eight bytes")))
}

/// An error unless `found` is `expected`.
fn expect(what: &'static str, found: u64, expected: u64) -> Result<(), ContainerError> {
    if found == expected {
        Ok(())
    } else {
        Err(ContainerError::Unexpected { what, found })
    }
}

/// The data of the DXBC container's first part tagged `tag`, called
/// `what`, if it has one.
fn part<'a>(
    container: &'a [u8],
    tag: u32,
    what: &'static str,
) -> Result<Option<&'a [u8]>, ContainerError> {
    let found = u32_at(container, 0, "container tag")?;
    expect(
        "container tag",
        found.into(),
        u32::from_le_bytes(DXBC_TAG).into(),
    )?;
    match dxbc::part(container, tag.to_le_bytes(), what) {
        Ok(data) => Ok(Some(data)),
        Err(PartError::Missing) => Ok(None),
        Err(PartError::Truncated { what, at, len }) => Err(ContainerError::Truncated {
            what,
            offset: at as u64,
            len: len as u64,
        }),
    }
}

/// The rows of a `DXIL` part's block table, its header checked.
fn block_rows(dxil: &[u8]) -> Result<u64, ContainerError> {
    let tag = u32_at(dxil, PROGRAM_TAG_AT, "program tag")?;
    expect("program tag", tag.into(), DXIL_TAG.into())?;
    // A PC shader has its bitcode here and is refused by this tag.
    let table = slice(dxil, PROGRAM_HEADER, XDAT_HEADER, "block table")?;
    expect(
        "block table tag",
        u32_at(table, 0, "block table tag")?.into(),
        XDAT_TAG.into(),
    )?;
    let rows = u64::from(u32_at(table, SECOND_DWORD, "block count")?);
    let row_bytes = u32_at(table, THIRD_DWORD, "block table size")?;
    expect("block table size", row_bytes.into(), rows * XDAT_ROW)?;
    Ok(rows)
}

/// The block of type `kind`, called `what`, of a `DXIL` part whose block
/// table has `rows`, if it has one; a second of that type is an error.
fn block<'a>(
    dxil: &'a [u8],
    rows: u64,
    kind: u32,
    what: &'static str,
) -> Result<Option<&'a [u8]>, ContainerError> {
    let mut found = None;
    for row in 0..rows {
        let at = PROGRAM_HEADER + XDAT_HEADER + row * XDAT_ROW;
        if u32_at(dxil, at, "block type")? != kind {
            continue;
        }
        let offset = u32_at(dxil, at + SECOND_DWORD, "block offset")?;
        let size = u32_at(dxil, at + THIRD_DWORD, "block size")?;
        let block = slice(dxil, offset.into(), size.into(), what)?;
        if found.replace(block).is_some() {
            return Err(ContainerError::Unexpected {
                what: "a second row of a block's type",
                found: row,
            });
        }
    }
    Ok(found)
}

/// The shader a packed shader block inflates to.
fn unpack(block: &[u8]) -> Result<Vec<u8>, ContainerError> {
    let tag = u32_at(block, 0, "packed shader tag")?;
    expect("packed shader tag", tag.into(), XBCH_TAG.into())?;
    let version = u32_at(block, SECOND_DWORD, "packed shader version")?;
    expect("packed shader version", version.into(), XBCH_VERSION.into())?;
    let packed = u64_at(block, XBCH_PACKED_AT, "packed size")?;
    let unpacked = u64_at(block, XBCH_UNPACKED_AT, "unpacked size")?;
    let stream = slice(block, XBCH_HEADER, packed, "packed shader")?;
    // No stream inflates to more than this, so a declared size past it is
    // wrong, and as the limit it would let a hostile stream fill memory.
    let limit = usize::try_from(unpacked)
        .ok()
        .filter(|_| unpacked <= packed.saturating_mul(MAX_INFLATE_RATIO))
        .ok_or(ContainerError::Unexpected {
            what: "unpacked size",
            found: unpacked,
        })?;
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, limit)
        .ok()
        .filter(|shader| shader.len() == limit)
        .ok_or(ContainerError::Inflate { declared: unpacked })
}

/// What an unpacked shader's payload holds for the stage it runs as.
struct StageBytes<'a> {
    /// The hardware stage slot in use.
    slot: usize,
    /// The stage record, up to its code.
    record: &'a [u8],
    code: &'a [u8],
    /// The payload the record's offsets count in.
    payload: &'a [u8],
}

/// The bytes of the hardware stage an unpacked shader uses.
fn stage_code(shader: &[u8]) -> Result<StageBytes<'_>, ContainerError> {
    let tag = u32_at(shader, 0, "shader tag")?;
    expect("shader tag", tag.into(), FSSM_TAG.into())?;
    let version = u32_at(shader, SECOND_DWORD, "shader version")?;
    expect("shader version", version.into(), FSSM_VERSION.into())?;
    let size = u64_at(shader, FSSM_SIZE_AT, "payload size")?;
    let payload = slice(shader, FSSM_HEADER, size, "payload")?;
    expect(
        "payload size",
        size,
        shader.len() as u64 - FSSM_HEADER, // the slice above fits
    )?;

    let mut used = Vec::new();
    for slot in 0..STAGE_SLOTS {
        let at = STAGE_SLOTS_AT + slot as u64 * QWORD;
        let record = u64_at(payload, at, "hardware stage slot")?;
        if record != NO_STAGE {
            used.push((slot, record));
        }
    }
    let &[(slot, record)] = used.as_slice() else {
        return Err(ContainerError::Stages(
            used.into_iter().map(|(slot, _)| slot).collect(),
        ));
    };
    let offset = u64_at(payload, record, "code offset")?;
    let len = u64_at(
        payload,
        record.saturating_add(QWORD), // saturated, it is past any payload
        "code size",
    )?;
    let code = slice(payload, offset, len, "code")?;
    // The record runs up to its code, which follows it in every shader seen.
    let record_len = offset
        .checked_sub(record)
        .filter(|&len| len >= RECORD_HEAD)
        .ok_or(ContainerError::Unexpected {
            what: "code offset, not after the stage record's head",
            found: offset,
        })?;
    let record = slice(payload, record, record_len, "stage record")?;
    Ok(StageBytes {
        slot,
        record,
        code,
        payload,
    })
}

/// A stage's code as its identity and its program.
fn program(code: &[u8]) -> Result<([u32; IDENTITY_DWORDS], Vec<u32>), ContainerError> {
    expect(
        "code size (in whole dwords, the rest)",
        (code.len() % DWORD) as u64,
        0,
    )?;
    let mut dwords = code
        .chunks_exact(DWORD)
        .map(|dword| u32::from_le_bytes(dword.try_into().expect("four bytes")));
    let mut identity = [0; IDENTITY_DWORDS];
    for dword in &mut identity {
        *dword = dwords.next().ok_or(ContainerError::Truncated {
            what: "identity",
            offset: 0,
            len: (IDENTITY_DWORDS * DWORD) as u64,
        })?;
    }
    for group in identity.chunks_exact(IDENTITY_GROUP) {
        let nop = vop3::PREFIX.matches(group[0]) && vop3::OPCODE.get(group[0]) == VOP3_NOP;
        if !nop {
            return Err(ContainerError::Unexpected {
                what: "an identity instruction",
                found: group[0].into(),
            });
        }
        // Only the third source names a literal: one in the first two
        // would make the instruction longer than its three dwords.
        let sources = vop3_sources::SRC.map(|source| source.get(group[1]) == u32::from(LITERAL));
        if sources != [false, false, true] {
            return Err(ContainerError::Unexpected {
                what: "an identity instruction's sources",
                found: group[1].into(),
            });
        }
    }
    Ok((identity, dwords.collect()))
}

#[cfg(any(test, feature = "testcontainer"))]
pub mod testcontainer;
#[cfg(test)]
mod tests;
