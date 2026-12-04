//! Which root argument feeds which launch SGPR of a draw's console shaders
//! (docs/shader-draw-form.md §9.6, "Launch block"; §9.9 step 11,
//! first-draw PR K item 2), read from each stage's user-SGPR table.
//!
//! Only one row form is taken: `[1, 0, 2, 0, k]`, two SGPRs from `s[k]`,
//! which the title's first shaders read as a raw 64-bit buffer address.
//! Which root parameter feeds that pair is not read from anything: root
//! parameter 0 is assumed, so a draw filled from it counts
//! `Hatch::ShaderApproximate`. Every other form is refused by name.

use std::fmt;

/// Dwords in a row of the user-SGPR table.
pub const ROW_DWORDS: usize = 5;

/// The scalar registers a wave has: s0 to s105.
pub const SGPR_FILE: u16 = 106;

/// Dword 0 of the one row form taken.
const ROW_KIND: u32 = 1;
/// Dword 2 of the one row form taken: a pair, one 64-bit address.
const PAIR: u32 = 2;
/// The dwords of a row that are 0 in the form taken.
const RESERVED_DWORDS: [usize; 2] = [1, 3];
/// Where a row keeps its kind, its SGPR count and its first SGPR.
const KIND_AT: usize = 0;
const COUNT_AT: usize = 2;
const FIRST_AT: usize = 4;

/// The root parameter assumed to feed the pair: the only choice with one
/// root view, still an assumed map (first-draw PR K item 2).
const ASSUMED_ROOT_PARAMETER: u32 = 0;

/// Where one stage's address pair comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SgprSource {
    /// The root parameter whose root view's 64-bit address is the pair.
    pub root_parameter: u32,
    /// The pair's low SGPR: the address goes into `s[first:first+1]`.
    pub first: u8,
    /// The user SGPRs the stage is launched with.
    pub user_sgprs: u16,
}

/// How a draw's launch SGPRs are filled: one block feeds both entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    /// The address pair.
    pub source: SgprSource,
    /// The SGPR the pixel stage reads its primitive mask from: the first
    /// after its user SGPRs (assumed, as the pair's source is).
    pub prim_mask_sgpr: u8,
}

/// Why a stage's or a draw's launch SGPRs are not filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaunchRefusal {
    /// The user-SGPR count or table was not read from the container.
    NotRead,
    /// The table has no row.
    NoRows,
    /// The table has this many rows; one is taken.
    Rows(u32),
    /// Dword 0 of the row is not 1.
    Kind(u32),
    /// Dword 1 or 3 of the row is not 0.
    Reserved { dword: u8, value: u32 },
    /// The row's SGPR count is not 2.
    Count(u32),
    /// The pair starts at an odd SGPR.
    Unaligned(u8),
    /// The pair runs past the stage's user SGPRs or the SGPR file.
    Range { first: u32, user_sgprs: u16 },
    /// The vertex and pixel stages name different pairs.
    StagesDiffer,
    /// The primitive mask SGPR (the pixel's user-SGPR count) is past the
    /// SGPR file or inside the pair.
    PrimMask(u16),
}

impl fmt::Display for LaunchRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LaunchRefusal::NotRead => f.write_str("the user-SGPR table was not read"),
            LaunchRefusal::NoRows => f.write_str("the user-SGPR table has no row"),
            LaunchRefusal::Rows(n) => write!(f, "the user-SGPR table has {n} rows, not 1"),
            LaunchRefusal::Kind(kind) => write!(f, "row kind {kind:#x}, not {ROW_KIND}"),
            LaunchRefusal::Reserved { dword, value } => {
                write!(f, "row dword {dword} is {value:#x}, not 0")
            }
            LaunchRefusal::Count(n) => write!(f, "{n} SGPRs in the row, not {PAIR}"),
            LaunchRefusal::Unaligned(first) => write!(f, "a pair from odd SGPR s{first}"),
            LaunchRefusal::Range { first, user_sgprs } => write!(
                f,
                "a pair from s{first} past {user_sgprs} user SGPRs or the SGPR file"
            ),
            LaunchRefusal::StagesDiffer => f.write_str("the vertex and pixel pairs differ"),
            LaunchRefusal::PrimMask(sgpr) => {
                write!(
                    f,
                    "a primitive mask in s{sgpr}, past the file or in the pair"
                )
            }
        }
    }
}

/// Where a stage launched with `user_sgprs` user SGPRs, whose table holds
/// `rows`, takes its address pair from, or why it is not taken.
pub fn stage(user_sgprs: u16, rows: &[[u32; ROW_DWORDS]]) -> Result<SgprSource, LaunchRefusal> {
    let row = match rows {
        [] => return Err(LaunchRefusal::NoRows),
        [row] => row,
        _ => return Err(LaunchRefusal::Rows(rows.len() as u32)),
    };
    if row[KIND_AT] != ROW_KIND {
        return Err(LaunchRefusal::Kind(row[KIND_AT]));
    }
    if let Some(&dword) = RESERVED_DWORDS.iter().find(|&&at| row[at] != 0) {
        return Err(LaunchRefusal::Reserved {
            dword: dword as u8,
            value: row[dword],
        });
    }
    if row[COUNT_AT] != PAIR {
        return Err(LaunchRefusal::Count(row[COUNT_AT]));
    }
    let first = row[FIRST_AT];
    let end = u64::from(first) + u64::from(PAIR);
    if end > u64::from(user_sgprs.min(SGPR_FILE)) {
        return Err(LaunchRefusal::Range { first, user_sgprs });
    }
    // Below the SGPR file, so it fits a byte.
    let first = first as u8;
    if first % 2 != 0 {
        return Err(LaunchRefusal::Unaligned(first));
    }
    Ok(SgprSource {
        root_parameter: ASSUMED_ROOT_PARAMETER,
        first,
        user_sgprs,
    })
}

/// How a draw of the `vertex` and `pixel` stages is launched: both must
/// name the same pair, as one launch block feeds both entries.
pub fn combined(
    vertex: &Result<SgprSource, LaunchRefusal>,
    pixel: &Result<SgprSource, LaunchRefusal>,
) -> Result<Launch, LaunchRefusal> {
    let (vertex, pixel) = ((*vertex)?, (*pixel)?);
    if (vertex.root_parameter, vertex.first) != (pixel.root_parameter, pixel.first) {
        return Err(LaunchRefusal::StagesDiffer);
    }
    let prim_mask = pixel.user_sgprs;
    let pair = u16::from(pixel.first)..u16::from(pixel.first) + PAIR as u16;
    if prim_mask >= SGPR_FILE || pair.contains(&prim_mask) {
        return Err(LaunchRefusal::PrimMask(prim_mask));
    }
    Ok(Launch {
        source: pixel,
        prim_mask_sgpr: prim_mask as u8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one row form taken: a pair from `s[first]`.
    fn row(first: u32) -> [u32; ROW_DWORDS] {
        [ROW_KIND, 0, PAIR, 0, first]
    }

    const USER_SGPRS: u16 = 12;

    #[test]
    fn the_taken_row_names_root_parameter_zero_and_its_pair() {
        assert_eq!(
            stage(USER_SGPRS, &[row(6)]),
            Ok(SgprSource {
                root_parameter: 0,
                first: 6,
                user_sgprs: USER_SGPRS
            })
        );
        // The pair may end at the last user SGPR.
        assert!(stage(USER_SGPRS, &[row(10)]).is_ok());
    }

    #[test]
    fn every_other_row_form_is_refused_by_name() {
        let with = |at: usize, value: u32| {
            let mut r = row(6);
            r[at] = value;
            r
        };
        let cases = [
            (vec![], LaunchRefusal::NoRows),
            (vec![row(6), row(6)], LaunchRefusal::Rows(2)),
            (vec![with(KIND_AT, 3)], LaunchRefusal::Kind(3)),
            (
                vec![with(1, 7)],
                LaunchRefusal::Reserved { dword: 1, value: 7 },
            ),
            (
                vec![with(3, 9)],
                LaunchRefusal::Reserved { dword: 3, value: 9 },
            ),
            (vec![with(COUNT_AT, 1)], LaunchRefusal::Count(1)),
            (vec![row(5)], LaunchRefusal::Unaligned(5)),
            (
                vec![row(12)],
                LaunchRefusal::Range {
                    first: 12,
                    user_sgprs: USER_SGPRS,
                },
            ),
            (
                vec![row(u32::MAX)],
                LaunchRefusal::Range {
                    first: u32::MAX,
                    user_sgprs: USER_SGPRS,
                },
            ),
        ];
        for (rows, why) in cases {
            assert_eq!(stage(USER_SGPRS, &rows), Err(why), "{rows:?}");
            assert!(!why.to_string().is_empty());
        }
        // A user-SGPR count past the file does not stretch it.
        let past = SGPR_FILE + 4;
        assert_eq!(
            stage(past, &[row(u32::from(SGPR_FILE))]),
            Err(LaunchRefusal::Range {
                first: u32::from(SGPR_FILE),
                user_sgprs: past
            })
        );
    }

    #[test]
    fn a_draw_takes_the_pair_both_stages_name_and_the_mask_after_the_pixels() {
        let vertex = stage(USER_SGPRS, &[row(8)]);
        let pixel = stage(10, &[row(8)]);
        assert_eq!(
            combined(&vertex, &pixel),
            Ok(Launch {
                source: pixel.unwrap(),
                prim_mask_sgpr: 10
            })
        );
        // A refused stage refuses the draw with its own reason.
        let refused = Err(LaunchRefusal::NoRows);
        assert_eq!(combined(&refused, &pixel), Err(LaunchRefusal::NoRows));
        assert_eq!(combined(&vertex, &refused), Err(LaunchRefusal::NoRows));
        assert_eq!(
            combined(&vertex, &stage(10, &[row(6)])),
            Err(LaunchRefusal::StagesDiffer)
        );
    }

    #[test]
    fn a_mask_past_the_file_or_in_the_pair_is_refused() {
        let source = |first: u8, user_sgprs: u16| {
            Ok(SgprSource {
                root_parameter: 0,
                first,
                user_sgprs,
            })
        };
        assert_eq!(
            combined(&source(8, 9), &source(8, 9)),
            Err(LaunchRefusal::PrimMask(9))
        );
        assert_eq!(
            combined(&source(8, SGPR_FILE), &source(8, SGPR_FILE)),
            Err(LaunchRefusal::PrimMask(SGPR_FILE))
        );
        assert_eq!(
            combined(&source(8, 8), &source(8, 8)),
            Err(LaunchRefusal::PrimMask(8))
        );
    }
}
