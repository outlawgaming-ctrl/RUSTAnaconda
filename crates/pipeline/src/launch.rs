//! Which root argument feeds which launch SGPR of a draw's console shaders
//! (docs/shader-draw-form.md §9.6, "Launch block"; §9.9 step 8, launch
//! sources as data), read from each stage's user-SGPR table.
//!
//! A row is five dwords `[kind, d1, d2, d3, d4]`. For root constants,
//! root views and descriptor tables, `d4` holds the root parameter in bits
//! 8 to 15 and the first SGPR in bits 0 to 7 (static 104: read for the
//! structure in every title shader, inferred for the meaning from the
//! draw dumps). A static sampler takes no SGPR. Kind 5, of one SGPR, is
//! the view heap's base in every stage ([`SourceKind::ViewHeap`],
//! docs/shader-draw-form.md §12.4 steps 21 and 104). Kind 6, of one SGPR
//! too, is not filled yet and kept as [`SourceKind::Unknown`]. Every other
//! form is refused by name. The primitive mask is assumed to
//! be the SGPR after the pixel stage's user SGPRs; a draw with no pixel
//! stage has none (§12.4 step 27).

use std::fmt;

/// Dwords in a row of the user-SGPR table.
pub const ROW_DWORDS: usize = 5;

/// The scalar registers a wave has: s0 to s105.
pub const SGPR_FILE: u16 = 106;

/// The lowest SGPR a row names. Observed in every title shader (static
/// 104), not read from a source: rows below it are refused.
pub const FIRST_USER_SGPR: u16 = 8;

/// The lowest SGPR a compute program's row names. Every compute table of
/// a title run starts at s4 where a graphics stage's starts at s8, and the
/// programs read do not read s0 to s3 before writing them; not read from
/// a source: rows below it are refused.
pub const FIRST_COMPUTE_SGPR: u16 = 4;

/// The most root constants one root parameter holds (D3D12's 64 dwords).
pub const ROOT_CONSTANTS_MAX: u32 = 64;

/// Row kinds, dword 0.
const KIND_CONSTANTS: u32 = 0;
const KIND_VIEW: u32 = 1;
const KIND_TABLE: u32 = 3;
const KIND_STATIC_SAMPLER: u32 = 4;
/// The kind of the view heap's base, in one SGPR.
const KIND_VIEW_HEAP: u32 = 5;
/// The kind of one SGPR whose contents are not known: by its rows the
/// sampler heap's base, which nothing fills yet (docs/shader-draw-form.md
/// §12.4 step 104).
const KIND_UNKNOWN: u32 = 6;

/// Where a row keeps each field.
const KIND_AT: usize = 0;
const SLOT_AT: usize = 1;
const COUNT_AT: usize = 2;
const REGISTER_AT: usize = 3;
const PLACE_AT: usize = 4;

/// `d4`: the first SGPR in bits 0 to 7, the root parameter in bits 8 to
/// 15; nothing above.
const FIRST_BITS: u32 = 0xff;
const PARAMETER_SHIFT: u32 = 8;
const PARAMETER_BITS: u32 = 0xff;
const PLACE_BITS: u32 = 0xffff;

/// SGPRs of a root view: one 64-bit address.
const VIEW_SGPRS: u32 = 2;
/// SGPRs of a descriptor table, of the view heap's base and of the unknown
/// kind.
const ONE_SGPR: u32 = 1;
/// A table slot's dword offset (`d1`) is a multiple of this: descriptors
/// of 32 bytes. [`table_slots`] numbers a table's slots by it, and so
/// does the shader's provenance pass, which must name the same slots.
pub const SLOT_DWORDS: u32 = 8;

/// The root parameters a compute program's write slots are kept for, by
/// index, 0 up to this (docs/shader-draw-form.md §12.4 step 34): its
/// write slots are one mask a table, these first, then the view heap's
/// ([`WRITE_SLOTS_HEAP`]). A program that stores through a table of a
/// later parameter has writes that are not known.
pub const WRITE_SLOT_TABLES: usize = 7;

/// The index of the view heap's mask among a program's write slots.
pub const WRITE_SLOTS_HEAP: usize = WRITE_SLOT_TABLES;

/// A compute program's write slots: for each table of a root parameter
/// below [`WRITE_SLOT_TABLES`], by its index, and for the view heap's
/// first records at [`WRITE_SLOTS_HEAP`], a mask with a bit for each
/// slot a buffer store's descriptor is loaded from.
pub type WriteSlots = [SlotMask; WRITE_SLOT_TABLES + 1];

/// The slots of one table, a bit for each of the first
/// [`SlotMask::SLOTS`] (docs/shader-draw-form.md §12.4 step 41): a slot at
/// or past them has no bit, so a mask cannot name it, and what goes through
/// it is not known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SlotMask(pub u64);

impl SlotMask {
    /// The slots a mask has a bit for: 64 cover every store slot seen
    /// past the first eight read before (slot 33).
    pub const SLOTS: u16 = u64::BITS as u16;

    /// The bytes of a table the mask's slots cover, a descriptor of
    /// [`SLOT_DWORDS`] dwords each.
    pub const BYTES: u64 = Self::SLOTS as u64 * SLOT_DWORDS as u64 * 4;

    /// No slot.
    pub const NONE: SlotMask = SlotMask(0);

    /// Every slot a mask has a bit for.
    pub const ALL: SlotMask = SlotMask(u64::MAX);

    /// The mask of `slot` alone, or `None` at or past [`Self::SLOTS`].
    pub fn bit(slot: u16) -> Option<SlotMask> {
        1u64.checked_shl(u32::from(slot)).map(SlotMask)
    }

    /// Whether it holds `slot`: never one at or past [`Self::SLOTS`].
    pub fn contains(self, slot: u16) -> bool {
        Self::bit(slot).is_some_and(|bit| self.0 & bit.0 != 0)
    }

    /// The slots of both.
    pub fn union(self, other: SlotMask) -> SlotMask {
        SlotMask(self.0 | other.0)
    }

    /// Whether it shares a slot with `other`.
    pub fn meets(self, other: SlotMask) -> bool {
        self.0 & other.0 != 0
    }

    /// Whether it holds no slot.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::LowerHex for SlotMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.0, f)
    }
}

/// The root parameters a table can be bound at: a root signature holds
/// at most 64 dwords, and a table takes one.
pub const ROOT_PARAMETERS: usize = 64;

/// How many slots of each table the launch rows name, by root parameter,
/// every one a root signature can bind a table at, not only those below
/// [`WRITE_SLOT_TABLES`]: for each, the highest slot named plus one, 0
/// when none is named (docs/shader-draw-form.md §12.4 step 41). The view
/// heap has none: no table row names it.
pub type SlotsNamed = [u16; ROOT_PARAMETERS];

/// [`SlotsNamed`] with no slot named.
pub const NO_SLOTS_NAMED: SlotsNamed = [0; ROOT_PARAMETERS];

/// [`SlotsNamed`] of the slots `table_slots` gives: those of a parameter
/// at or past [`ROOT_PARAMETERS`], which no root signature binds, are not
/// kept. A slot of `u16::MAX` counts as `u16::MAX` slots.
pub fn slots_named(table_slots: &[(u8, u16)]) -> SlotsNamed {
    let mut named = NO_SLOTS_NAMED;
    for &(parameter, slot) in table_slots {
        if let Some(count) = named.get_mut(usize::from(parameter)) {
            *count = (*count).max(slot.saturating_add(1));
        }
    }
    named
}

/// What fills a run of launch SGPRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceKind {
    /// The first `count` root constants of the parameter, one an SGPR.
    Constants { parameter: u8, count: u8 },
    /// The parameter's root view address, low dword first.
    View { parameter: u8 },
    /// The parameter's descriptor table, in one SGPR.
    Table { parameter: u8 },
    /// The bound shader-visible view heap's base, in one SGPR: a kind 5
    /// row. Inferred, not read from a source: from the code of compute
    /// programs, which load buffer descriptors at offsets from it as from
    /// a table, and for a vertex, mesh or pixel stage from which programs
    /// have the row (docs/shader-draw-form.md §12.4 steps 21 and 104).
    ViewHeap,
    /// A row kind whose contents are not known (6), in one SGPR.
    Unknown { kind: u8 },
}

impl SourceKind {
    /// The SGPRs this kind fills.
    pub fn sgprs(self) -> u8 {
        match self {
            SourceKind::Constants { count, .. } => count,
            SourceKind::View { .. } => VIEW_SGPRS as u8,
            SourceKind::Table { .. } | SourceKind::ViewHeap | SourceKind::Unknown { .. } => {
                ONE_SGPR as u8
            }
        }
    }
}

/// A run of launch SGPRs and what fills it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Source {
    /// The first SGPR of the run.
    pub first: u8,
    /// What fills it.
    pub kind: SourceKind,
}

impl Source {
    /// The SGPR after the run.
    fn end(self) -> u16 {
        u16::from(self.first) + u16::from(self.kind.sgprs())
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let last = self.end() - 1;
        if last == u16::from(self.first) {
            write!(f, "s{}", self.first)?;
        } else {
            write!(f, "s[{}:{last}]", self.first)?;
        }
        match self.kind {
            SourceKind::Constants { parameter, .. } => {
                write!(f, " from root constants {parameter}")
            }
            SourceKind::View { parameter } => write!(f, " from root view {parameter}"),
            SourceKind::Table { parameter } => write!(f, " from root table {parameter}"),
            SourceKind::ViewHeap => write!(f, " from the view heap"),
            SourceKind::Unknown { kind } => write!(f, " from row kind {kind}"),
        }
    }
}

/// One stage's launch SGPRs, as its user-SGPR table names them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StageMap {
    /// The user SGPRs the stage is launched with.
    pub user_sgprs: u16,
    /// The runs it fills, by first SGPR, none sharing an SGPR.
    pub sources: Vec<Source>,
}

/// How a draw's launch SGPRs are filled: one block feeds both entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    /// The runs of both stages, by first SGPR, none sharing an SGPR.
    pub sources: Vec<Source>,
    /// The SGPR the pixel stage reads its primitive mask from: the first
    /// after its user SGPRs (assumed). `None` for a draw with no pixel
    /// stage: the other stage's system SGPRs past its user SGPRs are not
    /// known, so no mask is written anywhere.
    pub prim_mask_sgpr: Option<u8>,
}

impl fmt::Display for Launch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.sources.is_empty() {
            f.write_str("no SGPRs")?;
        }
        for (n, source) in self.sources.iter().enumerate() {
            if n > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{source}")?;
        }
        match self.prim_mask_sgpr {
            Some(sgpr) => write!(f, ", primitive mask s{sgpr}"),
            None => f.write_str(", no primitive mask"),
        }
    }
}

/// Why a stage's or a draw's launch SGPRs are not filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaunchRefusal {
    /// The user-SGPR count or table was not read from the container.
    NotRead,
    /// Dword 0 of a row is no kind known.
    Kind(u32),
    /// A dword of a row is not what its kind has there.
    Reserved { dword: u8, value: u32 },
    /// A row's SGPR count is not one its kind has.
    Count(u32),
    /// A row's SGPRs run below `lowest` or past the stage's user SGPRs or
    /// the SGPR file.
    Range {
        first: u32,
        user_sgprs: u16,
        lowest: u16,
    },
    /// Two rows of a stage fill one SGPR differently.
    Overlap(u8),
    /// The vertex and pixel stages fill one SGPR differently.
    StagesDiffer,
    /// The primitive mask SGPR (the pixel's user-SGPR count) is past the
    /// SGPR file or inside a run.
    PrimMask(u16),
    /// A vertex or pixel stage's rows name the view heap's base and no
    /// table slot. Its entry would read two memory regions, and the heap's
    /// is given past them (docs/shader-draw-form.md §12.4 step 104).
    HeapWithoutTable,
}

impl fmt::Display for LaunchRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LaunchRefusal::NotRead => f.write_str("the user-SGPR table was not read"),
            LaunchRefusal::Kind(kind) => write!(f, "row kind {kind:#x}, which is not known"),
            LaunchRefusal::Reserved { dword, value } => {
                write!(f, "row dword {dword} is {value:#x}, not what its kind has")
            }
            LaunchRefusal::Count(n) => write!(f, "{n} SGPRs in a row, not what its kind has"),
            LaunchRefusal::Range {
                first,
                user_sgprs,
                lowest,
            } => write!(
                f,
                "SGPRs from s{first}, outside s{lowest} to the {user_sgprs} user SGPRs or the SGPR file"
            ),
            LaunchRefusal::Overlap(sgpr) => write!(f, "two rows fill s{sgpr}"),
            LaunchRefusal::StagesDiffer => f.write_str("the vertex and pixel stages fill an SGPR differently"),
            LaunchRefusal::PrimMask(sgpr) => {
                write!(f, "a primitive mask in s{sgpr}, past the file or in a run")
            }
            LaunchRefusal::HeapWithoutTable => {
                f.write_str("rows that name the view heap and no table slot")
            }
        }
    }
}

/// The SGPRs a stage launched with `user_sgprs` user SGPRs, whose table
/// holds `rows`, takes from its root arguments, or why they are not
/// taken. A table with no row names no SGPR.
pub fn stage(user_sgprs: u16, rows: &[[u32; ROW_DWORDS]]) -> Result<StageMap, LaunchRefusal> {
    stage_from(FIRST_USER_SGPR, user_sgprs, rows)
}

/// [`stage`] for a compute program, whose rows start at
/// [`FIRST_COMPUTE_SGPR`].
pub fn compute_stage(
    user_sgprs: u16,
    rows: &[[u32; ROW_DWORDS]],
) -> Result<StageMap, LaunchRefusal> {
    stage_from(FIRST_COMPUTE_SGPR, user_sgprs, rows)
}

/// [`stage`] with rows refused below `lowest`.
fn stage_from(
    lowest: u16,
    user_sgprs: u16,
    rows: &[[u32; ROW_DWORDS]],
) -> Result<StageMap, LaunchRefusal> {
    let mut sources = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(source) = source(row)? {
            let end = u32::from(source.first) + u32::from(source.kind.sgprs());
            let file = u32::from(user_sgprs.min(SGPR_FILE));
            if u16::from(source.first) < lowest || end > file {
                return Err(LaunchRefusal::Range {
                    first: u32::from(source.first),
                    user_sgprs,
                    lowest,
                });
            }
            sources.push(source);
        }
    }
    let sources = merged(sources).map_err(LaunchRefusal::Overlap)?;
    Ok(StageMap {
        user_sgprs,
        sources,
    })
}

/// Each descriptor table slot the rows name: its root parameter and its
/// slot (a table row's `d1` in descriptors), by parameter then slot, once
/// each; or why a row is refused. The launch map keeps one source a
/// table, so it drops these.
pub fn table_slots(rows: &[[u32; ROW_DWORDS]]) -> Result<Vec<(u8, u16)>, LaunchRefusal> {
    let mut slots = Vec::new();
    for row in rows {
        if let Some(Source {
            kind: SourceKind::Table { parameter },
            ..
        }) = source(row)?
        {
            // A slot past 64 Ki descriptors is refused, not truncated.
            let slot =
                u16::try_from(row[SLOT_AT] / SLOT_DWORDS).map_err(|_| LaunchRefusal::Reserved {
                    dword: SLOT_AT as u8,
                    value: row[SLOT_AT],
                })?;
            slots.push((parameter, slot));
        }
    }
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

/// The SGPRs `row` names, none for a static sampler, or why it is
/// refused.
fn source(row: &[u32; ROW_DWORDS]) -> Result<Option<Source>, LaunchRefusal> {
    let reserved = |dword: usize, wanted: bool| {
        if wanted {
            Ok(())
        } else {
            Err(LaunchRefusal::Reserved {
                dword: dword as u8,
                value: row[dword],
            })
        }
    };
    let count = |wanted: bool| {
        if wanted {
            Ok(())
        } else {
            Err(LaunchRefusal::Count(row[COUNT_AT]))
        }
    };
    let place = row[PLACE_AT];
    // Below the SGPR file only once the range is checked; a byte here.
    let first = (place & FIRST_BITS) as u8;
    let parameter = ((place >> PARAMETER_SHIFT) & PARAMETER_BITS) as u8;
    let kind = match row[KIND_AT] {
        KIND_STATIC_SAMPLER => {
            reserved(SLOT_AT, row[SLOT_AT] == 0)?;
            count(row[COUNT_AT] == 0)?;
            reserved(PLACE_AT, place & FIRST_BITS == 0)?;
            return Ok(None);
        }
        KIND_CONSTANTS => {
            reserved(SLOT_AT, row[SLOT_AT] == 0)?;
            count((1..=ROOT_CONSTANTS_MAX).contains(&row[COUNT_AT]))?;
            reserved(PLACE_AT, place <= PLACE_BITS)?;
            SourceKind::Constants {
                parameter,
                count: row[COUNT_AT] as u8,
            }
        }
        KIND_VIEW => {
            reserved(SLOT_AT, row[SLOT_AT] == 0)?;
            count(row[COUNT_AT] == VIEW_SGPRS)?;
            reserved(PLACE_AT, place <= PLACE_BITS)?;
            SourceKind::View { parameter }
        }
        KIND_TABLE => {
            reserved(SLOT_AT, row[SLOT_AT] % SLOT_DWORDS == 0)?;
            count(row[COUNT_AT] == ONE_SGPR)?;
            reserved(PLACE_AT, place <= PLACE_BITS)?;
            SourceKind::Table { parameter }
        }
        kind @ (KIND_VIEW_HEAP | KIND_UNKNOWN) => {
            reserved(SLOT_AT, row[SLOT_AT] == 0)?;
            count(row[COUNT_AT] == ONE_SGPR)?;
            reserved(REGISTER_AT, row[REGISTER_AT] == 0)?;
            reserved(PLACE_AT, place <= FIRST_BITS)?;
            match kind {
                KIND_VIEW_HEAP => SourceKind::ViewHeap,
                _ => SourceKind::Unknown { kind: kind as u8 },
            }
        }
        kind => return Err(LaunchRefusal::Kind(kind)),
    };
    Ok(Some(Source { first, kind }))
}

/// `sources` by first SGPR with equal ones once (a table's slots name one
/// source each), or the first SGPR two different sources share.
fn merged(mut sources: Vec<Source>) -> Result<Vec<Source>, u8> {
    sources.sort_unstable();
    sources.dedup();
    match sources
        .windows(2)
        .find(|pair| pair[0].end() > u16::from(pair[1].first))
    {
        Some(pair) => Err(pair[1].first),
        None => Ok(sources),
    }
}

/// How a draw of the `vertex` and `pixel` stages is launched: one launch
/// block feeds both entries, so the two maps must agree on every SGPR
/// both fill. With no pixel stage the draw is launched from the vertex
/// map alone, with no primitive mask.
pub fn combined(
    vertex: &Result<StageMap, LaunchRefusal>,
    pixel: Option<&Result<StageMap, LaunchRefusal>>,
) -> Result<Launch, LaunchRefusal> {
    let vertex = vertex.as_ref().map_err(|&e| e)?;
    let Some(pixel) = pixel else {
        // One stage's map is already merged: no two of its runs overlap.
        return Ok(Launch {
            sources: vertex.sources.clone(),
            prim_mask_sgpr: None,
        });
    };
    let pixel = pixel.as_ref().map_err(|&e| e)?;
    let both = vertex
        .sources
        .iter()
        .chain(&pixel.sources)
        .copied()
        .collect();
    let sources = merged(both).map_err(|_| LaunchRefusal::StagesDiffer)?;
    let prim_mask = pixel.user_sgprs;
    let inside = |s: &Source| (u16::from(s.first)..s.end()).contains(&prim_mask);
    if prim_mask >= SGPR_FILE || sources.iter().any(inside) {
        return Err(LaunchRefusal::PrimMask(prim_mask));
    }
    Ok(Launch {
        sources,
        prim_mask_sgpr: Some(prim_mask as u8),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of `kind` with `count` SGPRs for root parameter `parameter`
    /// from `s[first]`; slot and register 0.
    fn row(kind: u32, count: u32, parameter: u32, first: u32) -> [u32; ROW_DWORDS] {
        [kind, 0, count, 0, parameter << PARAMETER_SHIFT | first]
    }
    fn view(parameter: u32, first: u32) -> [u32; ROW_DWORDS] {
        row(KIND_VIEW, VIEW_SGPRS, parameter, first)
    }
    fn table(parameter: u32, first: u32, slot: u32) -> [u32; ROW_DWORDS] {
        let mut r = row(KIND_TABLE, ONE_SGPR, parameter, first);
        r[SLOT_AT] = slot;
        r
    }
    fn constants(parameter: u32, first: u32, count: u32) -> [u32; ROW_DWORDS] {
        row(KIND_CONSTANTS, count, parameter, first)
    }
    fn unknown(kind: u32, first: u32) -> [u32; ROW_DWORDS] {
        row(kind, ONE_SGPR, 0, first)
    }
    /// A static sampler, the `n`th of the shader's list.
    fn sampler(n: u32) -> [u32; ROW_DWORDS] {
        [KIND_STATIC_SAMPLER, 0, 0, 0, n << PARAMETER_SHIFT]
    }
    fn at(first: u8, kind: SourceKind) -> Source {
        Source { first, kind }
    }

    const USER_SGPRS: u16 = 14;

    #[test]
    fn each_row_kind_names_its_parameter_and_sgprs() {
        let rows = [
            table(0, 8, 0),
            table(0, 8, SLOT_DWORDS),
            sampler(0),
            constants(1, 9, 2),
            view(2, 11),
            unknown(KIND_UNKNOWN, 13),
        ];
        let map = stage(USER_SGPRS, &rows).unwrap();
        assert_eq!(map.user_sgprs, USER_SGPRS);
        assert_eq!(
            map.sources,
            [
                at(8, SourceKind::Table { parameter: 0 }),
                at(
                    9,
                    SourceKind::Constants {
                        parameter: 1,
                        count: 2
                    }
                ),
                at(11, SourceKind::View { parameter: 2 }),
                at(13, SourceKind::Unknown { kind: 6 }),
            ]
        );
        // A view may start at an odd SGPR and end at the last user SGPR.
        assert!(stage(USER_SGPRS, &[view(3, 12)]).is_ok());
        // No row, or static samplers alone: no SGPR.
        assert_eq!(stage(9, &[]).unwrap().sources, []);
        assert_eq!(stage(9, &[sampler(0), sampler(1)]).unwrap().sources, []);
    }

    #[test]
    fn every_other_row_form_is_refused_by_name() {
        let with = |mut r: [u32; ROW_DWORDS], at: usize, value: u32| {
            r[at] = value;
            r
        };
        let reserved = |dword: u8, value| LaunchRefusal::Reserved { dword, value };
        let cases = [
            (with(view(0, 8), KIND_AT, 2), LaunchRefusal::Kind(2)),
            (with(view(0, 8), KIND_AT, 7), LaunchRefusal::Kind(7)),
            (with(view(0, 8), SLOT_AT, 8), reserved(1, 8)),
            (with(view(0, 8), COUNT_AT, 1), LaunchRefusal::Count(1)),
            (with(view(0, 8), PLACE_AT, 0x1_0008), reserved(4, 0x1_0008)),
            (constants(0, 8, 0), LaunchRefusal::Count(0)),
            (
                constants(0, 8, ROOT_CONSTANTS_MAX + 1),
                LaunchRefusal::Count(65),
            ),
            (table(0, 8, 4), reserved(1, 4)),
            (with(table(0, 8, 0), COUNT_AT, 2), LaunchRefusal::Count(2)),
            (with(sampler(0), SLOT_AT, 8), reserved(1, 8)),
            (with(sampler(0), COUNT_AT, 1), LaunchRefusal::Count(1)),
            (with(sampler(0), PLACE_AT, 0x108), reserved(4, 0x108)),
            (with(unknown(6, 8), REGISTER_AT, 1), reserved(3, 1)),
            (with(unknown(6, 8), PLACE_AT, 0x108), reserved(4, 0x108)),
            (with(unknown(5, 8), COUNT_AT, 2), LaunchRefusal::Count(2)),
            (
                view(0, 7),
                LaunchRefusal::Range {
                    first: 7,
                    user_sgprs: USER_SGPRS,
                    lowest: FIRST_USER_SGPR,
                },
            ),
            (
                view(0, 13),
                LaunchRefusal::Range {
                    first: 13,
                    user_sgprs: USER_SGPRS,
                    lowest: FIRST_USER_SGPR,
                },
            ),
            (
                constants(0, 10, 5),
                LaunchRefusal::Range {
                    first: 10,
                    user_sgprs: USER_SGPRS,
                    lowest: FIRST_USER_SGPR,
                },
            ),
        ];
        for (r, why) in cases {
            assert_eq!(stage(USER_SGPRS, &[r]), Err(why), "{r:?}");
            assert!(!why.to_string().is_empty());
        }
        // A user-SGPR count past the file does not stretch it.
        let past = SGPR_FILE + 4;
        assert_eq!(
            stage(past, &[view(0, 105)]),
            Err(LaunchRefusal::Range {
                first: 105,
                user_sgprs: past,
                lowest: FIRST_USER_SGPR,
            })
        );
        // Two rows that fill one SGPR differently.
        let overlaps = [
            ([view(0, 8), table(1, 9, 0)], 9),
            ([constants(0, 8, 2), view(1, 9)], 9),
            ([table(0, 8, 0), table(1, 8, 0)], 8),
        ];
        for (rows, sgpr) in overlaps {
            assert_eq!(
                stage(USER_SGPRS, &rows),
                Err(LaunchRefusal::Overlap(sgpr)),
                "{rows:?}"
            );
        }
    }

    #[test]
    fn a_draw_merges_both_stages_and_takes_the_mask_after_the_pixels() {
        let vertex = stage(12, &[table(0, 8, 0), constants(1, 9, 2), unknown(6, 11)]);
        let pixel = stage(12, &[table(0, 8, 0), sampler(0), unknown(6, 11)]);
        let launch = combined(&vertex, Some(&pixel)).unwrap();
        assert_eq!(
            launch,
            Launch {
                sources: vec![
                    at(8, SourceKind::Table { parameter: 0 }),
                    at(
                        9,
                        SourceKind::Constants {
                            parameter: 1,
                            count: 2
                        }
                    ),
                    at(11, SourceKind::Unknown { kind: 6 }),
                ],
                prim_mask_sgpr: Some(12)
            }
        );
        assert_eq!(
            launch.to_string(),
            "s8 from root table 0, s[9:10] from root constants 1, s11 from row kind 6, primitive mask s12"
        );
        // The one form the title's first shaders show says what it said.
        let pair = stage(10, &[view(0, 8)]);
        assert_eq!(
            combined(&pair, Some(&pair)).unwrap().to_string(),
            "s[8:9] from root view 0, primitive mask s10"
        );
        let none = stage(9, &[]);
        assert_eq!(
            combined(&none, Some(&none)).unwrap().to_string(),
            "no SGPRs, primitive mask s9"
        );
        // A refused stage refuses the draw with its own reason.
        let refused = Err(LaunchRefusal::NotRead);
        assert_eq!(
            combined(&refused, Some(&pixel)),
            Err(LaunchRefusal::NotRead)
        );
        assert_eq!(
            combined(&vertex, Some(&refused)),
            Err(LaunchRefusal::NotRead)
        );
        // The stages fill one SGPR differently.
        let other = stage(12, &[view(0, 8), unknown(6, 11)]);
        assert_eq!(
            combined(&vertex, Some(&other)),
            Err(LaunchRefusal::StagesDiffer)
        );
    }

    #[test]
    fn a_mask_past_the_file_or_in_a_run_is_refused() {
        // The vertex stage's run covers the pixel's mask SGPR.
        let vertex = stage(12, &[table(0, 8, 0), constants(1, 9, 2)]);
        let pixel = stage(9, &[table(0, 8, 0)]);
        assert_eq!(
            combined(&vertex, Some(&pixel)),
            Err(LaunchRefusal::PrimMask(9))
        );
        let file = stage(SGPR_FILE, &[]);
        assert_eq!(
            combined(&file, Some(&file)),
            Err(LaunchRefusal::PrimMask(SGPR_FILE))
        );
    }

    #[test]
    fn a_vertex_stage_alone_launches_with_no_primitive_mask() {
        let vertex = stage(12, &[table(0, 8, 0), constants(1, 9, 2), unknown(6, 11)]);
        let launch = combined(&vertex, None).unwrap();
        assert_eq!(launch.sources, vertex.as_ref().unwrap().sources);
        assert_eq!(launch.prim_mask_sgpr, None);
        assert_eq!(
            launch.to_string(),
            "s8 from root table 0, s[9:10] from root constants 1, s11 from row kind 6, no primitive mask"
        );
        // A refused vertex map refuses the draw with its own reason.
        assert_eq!(
            combined(&Err(LaunchRefusal::NotRead), None),
            Err(LaunchRefusal::NotRead)
        );
        // No mask to place: no user-SGPR count refuses it, the file's
        // included.
        for user_sgprs in [8, 12, SGPR_FILE] {
            assert!(
                combined(&stage(user_sgprs, &[]), None).is_ok(),
                "{user_sgprs}"
            );
        }
    }

    #[test]
    fn a_compute_stage_takes_rows_from_s4() {
        let rows = [table(0, 4, 0), constants(1, 5, 1)];
        let map = compute_stage(6, &rows).unwrap();
        assert_eq!(
            map.sources,
            [
                at(4, SourceKind::Table { parameter: 0 }),
                at(
                    5,
                    SourceKind::Constants {
                        parameter: 1,
                        count: 1
                    }
                ),
            ]
        );
        // Below s4 for compute; the same s4 row is still refused for a draw.
        assert_eq!(
            compute_stage(6, &[table(0, 3, 0)]),
            Err(LaunchRefusal::Range {
                first: 3,
                user_sgprs: 6,
                lowest: FIRST_COMPUTE_SGPR,
            })
        );
        let draw = stage(6, &rows);
        assert_eq!(
            draw,
            Err(LaunchRefusal::Range {
                first: 4,
                user_sgprs: 6,
                lowest: FIRST_USER_SGPR,
            })
        );
        assert!(draw.unwrap_err().to_string().contains("outside s8"));
        // Past the user SGPRs: the group's number is the SGPR after them.
        assert!(compute_stage(5, &rows).is_err());
    }

    #[test]
    fn a_compute_table_of_samplers_slots_constants_and_a_pointer_row() {
        let mut rows: Vec<_> = (0..16).map(sampler).collect();
        rows.extend((0..5).map(|n| table(0, 4, n * SLOT_DWORDS)));
        rows.push(constants(1, 5, 2));
        rows.push(unknown(5, 7));
        let map = compute_stage(8, &rows).unwrap();
        assert_eq!(
            map.sources,
            [
                at(4, SourceKind::Table { parameter: 0 }),
                at(
                    5,
                    SourceKind::Constants {
                        parameter: 1,
                        count: 2
                    }
                ),
                at(7, SourceKind::ViewHeap),
            ]
        );
        assert_eq!(map.sources[2].to_string(), "s7 from the view heap");
        // With a kind 6 row last, kind 5 is the SGPR before it.
        let mut with_six = rows.clone();
        with_six.pop();
        with_six.push(unknown(5, 7));
        with_six.push(unknown(6, 8));
        let map = compute_stage(9, &with_six).unwrap();
        assert_eq!(map.sources.len(), 4);
        assert_eq!(map.sources[2], at(7, SourceKind::ViewHeap));
        assert_eq!(map.sources[3], at(8, SourceKind::Unknown { kind: 6 }));
        assert_eq!(
            table_slots(&rows).unwrap(),
            [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]
        );
    }

    #[test]
    fn a_draws_row_of_kind_5_is_the_view_heap_and_of_kind_6_not_known() {
        let heap = at(9, SourceKind::ViewHeap);
        let sampled = at(10, SourceKind::Unknown { kind: 6 });
        let vertex = stage(10, &[table(0, 8, 0), unknown(5, 9)]);
        assert_eq!(vertex.as_ref().unwrap().sources[1], heap);
        // Both stages name the heap in one SGPR: one source.
        let pixel = stage(11, &[table(0, 8, 0), unknown(5, 9), unknown(6, 10)]);
        let launch = combined(&vertex, Some(&pixel)).unwrap();
        let first = at(8, SourceKind::Table { parameter: 0 });
        assert_eq!(launch.sources, [first, heap, sampled]);
        assert_eq!(
            launch.to_string(),
            "s8 from root table 0, s9 from the view heap, s10 from row kind 6, primitive mask s11"
        );
        // A stage that holds something else there is not launched with it.
        let other = stage(11, &[table(0, 8, 0), unknown(6, 9)]);
        assert_eq!(
            combined(&vertex, Some(&other)),
            Err(LaunchRefusal::StagesDiffer)
        );
    }

    #[test]
    fn table_slots_are_once_each_and_refuse_a_split_slot() {
        let rows = [
            table(1, 9, SLOT_DWORDS),
            table(0, 8, 2 * SLOT_DWORDS),
            table(0, 8, 2 * SLOT_DWORDS),
            constants(2, 10, 1),
            sampler(0),
        ];
        assert_eq!(table_slots(&rows).unwrap(), [(0, 2), (1, 1)]);
        assert_eq!(table_slots(&[]).unwrap(), []);
        assert_eq!(
            table_slots(&[table(0, 8, 4)]),
            Err(LaunchRefusal::Reserved { dword: 1, value: 4 })
        );
    }

    #[test]
    fn slots_named_are_the_highest_slot_of_each_parameter_plus_one() {
        // Rows like 0..25 of table 0 and 0..9 of table 1, as a program
        // loading at slots 24 and 25 and through table 1 slot 8 names.
        let mut slots: Vec<(u8, u16)> = (0..26).map(|slot| (0, slot)).collect();
        slots.extend((0..10).map(|slot| (1, slot)));
        let named = slots_named(&slots);
        assert_eq!(named[0], 26);
        assert_eq!(named[1], 10);
        assert!(named[2..].iter().all(|&count| count == 0), "none named");
        // Out of order, and a slot alone well past the others.
        assert_eq!(slots_named(&[(2, 185), (2, 86)])[2], 186);
        // A parameter past the write-slot tables is kept; one past any
        // root signature's is not.
        let past = WRITE_SLOT_TABLES as u8;
        assert_eq!(slots_named(&[(past, 3)])[usize::from(past)], 4);
        assert_eq!(slots_named(&[(ROOT_PARAMETERS as u8, 3)]), NO_SLOTS_NAMED);
        // The highest slot there is.
        assert_eq!(slots_named(&[(0, u16::MAX)])[0], u16::MAX);
        assert_eq!(slots_named(&[]), NO_SLOTS_NAMED);
    }

    #[test]
    fn a_slot_mask_has_a_bit_for_each_of_its_slots_only() {
        assert_eq!(SlotMask::bit(0), Some(SlotMask(1)));
        assert_eq!(SlotMask::bit(33), Some(SlotMask(1 << 33)));
        assert_eq!(SlotMask::bit(SlotMask::SLOTS - 1), Some(SlotMask(1 << 63)));
        assert_eq!(SlotMask::bit(SlotMask::SLOTS), None, "past its bits");
        assert_eq!(SlotMask::bit(u16::MAX), None);
        let mask = SlotMask(1 << 33).union(SlotMask(1 << 2));
        assert!(mask.contains(33) && mask.contains(2) && !mask.contains(3));
        assert!(!SlotMask::ALL.contains(SlotMask::SLOTS), "no bit to hold");
        assert!(mask.meets(SlotMask(1 << 2)) && !mask.meets(SlotMask(1 << 3)));
        assert!(SlotMask::NONE.is_empty() && !mask.is_empty());
        assert_eq!(SlotMask::BYTES, 64 * 32);
        assert_eq!(format!("{mask:#x}"), "0x200000004");
    }
}
