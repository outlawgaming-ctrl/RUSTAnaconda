//! The fourth corner of a console rectangle-list primitive
//! (design/rect-list.md §3, docs/shader-draw-form.md §3, rectangle lists).
//!
//! A rectangle-list primitive is three corners of a rectangle, and the
//! console makes the fourth itself: the corner opposite the right-angle
//! corner, the pivot. [`fourth`] is the reference for the geometry entry
//! ([`rectangle`](crate::rectangle)), which makes the same choices with the
//! same integer comparisons. Corners are the vertex entry's positions as
//! raw dwords, x, y, z and w.
//!
//! The pivot rule is inferred from corner orders that draw whole
//! rectangles, not stated by any source; docs/shader-draw-form.md §3
//! (rectangle lists) cites them (Mesa, MIT, behaviour only).

use anaconda_measure::{Hatch, HatchTally};
use anaconda_wave::float::is_nan;
pub(crate) use anaconda_wave::float::INFINITY;

/// The bits of a float but its sign.
pub(crate) const MAGNITUDE: u32 = 0x7fff_ffff;

/// A corner's position: x, y, z and w as raw dwords.
pub type Corner = [u32; 4];

/// Why a geometry entry drops a primitive: a rectangle-list primitive
/// whose corners do not make a rectangle the host can draw exactly, or a
/// primitive whose attribute differences are not established
/// (docs/shader-draw-form.md §11.5). A geometry entry counts each in its
/// `stops` buffer, in the slot [`GeometryStop::slot`] gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryStop {
    /// The corners' z or w differ, or w is not above zero.
    NotFlat,
    /// No corner is an axis-aligned right angle.
    NotAligned,
    /// A difference read or made a NaN (`anaconda_wave::float::NAN`).
    SetupNan,
    /// A difference read a denormal or made a value at or below the
    /// smallest normal (`anaconda_wave::float::DENORMAL`).
    SetupDenormal,
}

impl GeometryStop {
    /// Every reason, in slot order.
    pub const ALL: [GeometryStop; 4] = [
        GeometryStop::NotFlat,
        GeometryStop::NotAligned,
        GeometryStop::SetupNan,
        GeometryStop::SetupDenormal,
    ];

    /// The dword of the geometry entry's `stops` buffer that counts it.
    pub fn slot(self) -> usize {
        self as usize
    }

    /// Each reason with primitives stopped in `counts`, a geometry entry's
    /// `stops` buffer read back, with their number. Each such reason is
    /// counted once in `tally` as `Hatch::ShaderStopped`, as a vertex or
    /// pixel entry's reasons are
    /// ([`Lowered::draw_outcome`](crate::Lowered::draw_outcome)).
    ///
    /// Panics when `counts` is not one dword per reason long.
    pub fn outcome(counts: &[u32], tally: &HatchTally) -> Vec<(GeometryStop, u32)> {
        assert_eq!(counts.len(), Self::ALL.len(), "a geometry stops buffer");
        let reached: Vec<(GeometryStop, u32)> = Self::ALL
            .into_iter()
            .map(|stop| (stop, counts[stop.slot()]))
            .filter(|(_, count)| *count != 0)
            .collect();
        for _ in &reached {
            tally.add(Hatch::ShaderStopped);
        }
        reached
    }
}

/// A rectangle found from three corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// The index of the right-angle corner.
    pub pivot: usize,
    /// The corner opposite it, each component a copy of a corner's.
    pub fourth: Corner,
}

impl Rect {
    /// The second triangle the host draws: the fourth corner, then the
    /// pivot's previous and next corners in console order. It shares the
    /// diagonal with the first triangle, the corners as given, and winds
    /// the same way.
    pub fn second(&self, corners: &[Corner; 3]) -> [Corner; 3] {
        let previous = corners[(self.pivot + 2) % 3];
        let next = corners[(self.pivot + 1) % 3];
        [self.fourth, previous, next]
    }
}

/// Float equality of two dwords that are not NaN: +0 equals -0.
fn same(a: u32, b: u32) -> bool {
    a == b || (a | b) & MAGNITUDE == 0
}

/// Whether a dword that is not NaN is a float above zero.
fn above_zero(bits: u32) -> bool {
    (bits as i32) > 0
}

/// The fourth corner of the rectangle three corners make, chosen by
/// selection so that it is exact. `Ok(None)` is a primitive the console
/// covers no pixel of, or one the vertex entry already stopped (a NaN
/// corner): it is dropped and counted nowhere.
pub fn fourth(corners: [Corner; 3]) -> Result<Option<Rect>, GeometryStop> {
    const X: usize = 0;
    const Y: usize = 1;
    const Z: usize = 2;
    const W: usize = 3;
    if corners.iter().flatten().any(|bits| is_nan(*bits)) {
        return Ok(None);
    }
    let [a, b, c] = corners;
    let level = |i: usize| same(a[i], b[i]) && same(a[i], c[i]);
    if !level(Z) || !level(W) || !corners.iter().all(|corner| above_zero(corner[W])) {
        return Err(GeometryStop::NotFlat);
    }
    let pairs = [(0, 1), (0, 2), (1, 2)];
    let equal = pairs
        .iter()
        .any(|(i, j)| same(corners[*i][X], corners[*j][X]) && same(corners[*i][Y], corners[*j][Y]));
    if equal || level(X) || level(Y) {
        return Ok(None);
    }
    for pivot in 0..3 {
        let p = corners[pivot];
        let next = corners[(pivot + 1) % 3];
        let previous = corners[(pivot + 2) % 3];
        let x_next = same(p[X], next[X]);
        let x_previous = same(p[X], previous[X]);
        let y_next = same(p[Y], next[Y]);
        let y_previous = same(p[Y], previous[Y]);
        if (x_next && y_previous) || (x_previous && y_next) {
            let x = if x_next { previous[X] } else { next[X] };
            let y = if y_next { previous[Y] } else { next[Y] };
            let fourth = [x, y, p[Z], p[W]];
            return Ok(Some(Rect { pivot, fourth }));
        }
    }
    Err(GeometryStop::NotAligned)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: u32 = 0x3f80_0000;
    const MINUS_ONE: u32 = 0xbf80_0000;
    const TWO: u32 = 0x4000_0000;
    const PLUS_ZERO: u32 = 0;
    const MINUS_ZERO: u32 = 0x8000_0000;
    const QUIET_NAN: u32 = 0x7fc0_0000;

    fn at(x: f32, y: f32) -> Corner {
        [x.to_bits(), y.to_bits(), 0.5f32.to_bits(), ONE]
    }

    /// Twice the signed area of a triangle's x and y, as floats.
    fn area(t: [Corner; 3]) -> f64 {
        let p = t.map(|c| {
            (
                f64::from(f32::from_bits(c[0])),
                f64::from(f32::from_bits(c[1])),
            )
        });
        (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0)
    }

    fn found(corners: [Corner; 3]) -> Rect {
        match fourth(corners) {
            Ok(Some(rect)) => rect,
            other => panic!("{corners:x?}: {other:?}"),
        }
    }

    #[test]
    fn each_reason_a_geometry_entry_reached_is_counted_once() {
        let tally = HatchTally::new();
        assert_eq!(GeometryStop::outcome(&[0, 0, 0, 0], &tally), []);
        assert_eq!(tally.get(Hatch::ShaderStopped), 0);
        let reached = GeometryStop::outcome(&[0, 4, 0, 0], &tally);
        assert_eq!(reached, [(GeometryStop::NotAligned, 4)]);
        assert_eq!(tally.get(Hatch::ShaderStopped), 1);
        let reached = GeometryStop::outcome(&[2, 1, 0, 3], &tally);
        assert_eq!(
            reached,
            [
                (GeometryStop::NotFlat, 2),
                (GeometryStop::NotAligned, 1),
                (GeometryStop::SetupDenormal, 3)
            ]
        );
        assert_eq!(tally.get(Hatch::ShaderStopped), 4);
    }

    #[test]
    fn the_fourth_corner_is_opposite_the_right_angle_wherever_it_is() {
        // The pivot at v0, as Mesa's blits send their corners.
        let rect = found([at(-1.0, -1.0), at(-1.0, 1.0), at(1.0, -1.0)]);
        assert_eq!((rect.pivot, rect.fourth), (0, at(1.0, 1.0)));
        // At v1, as a full-screen draw in clip space and one in pixels.
        let rect = found([at(-1.0, 1.0), at(-1.0, -1.0), at(1.0, -1.0)]);
        assert_eq!((rect.pivot, rect.fourth), (1, at(1.0, 1.0)));
        let rect = found([at(0.0, 0.0), at(0.0, 16.0), at(32.0, 16.0)]);
        assert_eq!((rect.pivot, rect.fourth), (1, at(32.0, 0.0)));
        // At v2.
        let rect = found([at(3.0, 2.0), at(5.0, 7.0), at(3.0, 7.0)]);
        assert_eq!((rect.pivot, rect.fourth), (2, at(5.0, 2.0)));
    }

    #[test]
    fn the_fourth_corner_is_selected_never_computed() {
        // 1e8 + 1 - 1 rounds to 1e8 - 0 in float; the corner is copied.
        let big = 1.0e8f32;
        let rect = found([at(big, 1.0), at(1.0, 1.0), at(1.0, big)]);
        assert_eq!(rect.fourth, at(big, big));
        // -0 and +0 are one position; the fourth corner takes the bits of
        // the corner it is copied from, and the pivot's z and w.
        let corners = [
            [MINUS_ZERO, ONE, MINUS_ZERO, ONE],
            [PLUS_ZERO, TWO, PLUS_ZERO, ONE],
            [ONE, ONE, PLUS_ZERO, ONE],
        ];
        let rect = found(corners);
        assert_eq!(rect.pivot, 0);
        assert_eq!(rect.fourth, [ONE, TWO, MINUS_ZERO, ONE]);
        let corners = [
            [PLUS_ZERO, MINUS_ONE, PLUS_ZERO, ONE],
            [ONE, MINUS_ONE, PLUS_ZERO, ONE],
            [ONE, MINUS_ZERO, PLUS_ZERO, ONE],
        ];
        let rect = found(corners);
        assert_eq!(rect.pivot, 1);
        assert_eq!(rect.fourth, [PLUS_ZERO, MINUS_ZERO, PLUS_ZERO, ONE]);
    }

    #[test]
    fn corners_that_are_not_flat_or_not_a_right_angle_stop() {
        let square = [at(-1.0, -1.0), at(-1.0, 1.0), at(1.0, -1.0)];
        for (corner, component, bits) in [(1, 3, TWO), (2, 3, TWO), (2, 2, ONE), (1, 2, ONE)] {
            let mut corners = square;
            corners[corner][component] = bits;
            assert_eq!(fourth(corners), Err(GeometryStop::NotFlat), "{corners:x?}");
        }
        for w in [PLUS_ZERO, MINUS_ZERO, MINUS_ONE] {
            let corners = square.map(|mut c| {
                c[3] = w;
                c
            });
            assert_eq!(fourth(corners), Err(GeometryStop::NotFlat), "{w:x}");
        }
        // A triangle turned, and one with no right angle on the axes.
        let turned = [at(0.0, -1.0), at(-1.0, 0.0), at(1.0, 0.0)];
        assert_eq!(fourth(turned), Err(GeometryStop::NotAligned));
        let slanted = [at(0.0, 0.0), at(0.0, 1.0), at(2.0, 3.0)];
        assert_eq!(fourth(slanted), Err(GeometryStop::NotAligned));
        assert_eq!(GeometryStop::ALL.map(GeometryStop::slot), [0, 1, 2, 3]);
    }

    #[test]
    fn a_stopped_corner_or_no_area_is_dropped_uncounted() {
        let square = [at(-1.0, -1.0), at(-1.0, 1.0), at(1.0, -1.0)];
        for component in 0..4 {
            let mut corners = square;
            corners[2][component] = QUIET_NAN;
            assert_eq!(fourth(corners), Ok(None));
        }
        // A NaN with the sign bit, and one with z and w differing too.
        let mut corners = square;
        corners[0][0] = 0xff80_0001;
        assert_eq!(fourth(corners), Ok(None));
        corners[1][3] = TWO;
        assert_eq!(fourth(corners), Ok(None));
        // Infinities are not NaN.
        let mut corners = square;
        corners[0][0] = INFINITY;
        corners[1][0] = INFINITY;
        assert!(matches!(fourth(corners), Ok(Some(_))));

        for corners in [
            [at(1.0, 2.0), at(1.0, 2.0), at(3.0, 4.0)],
            [at(1.0, 2.0), at(3.0, 4.0), at(3.0, 4.0)],
            [at(3.0, 4.0), at(1.0, 2.0), at(3.0, 4.0)],
            [at(1.0, 2.0), at(1.0, 5.0), at(1.0, 9.0)],
            [at(1.0, 2.0), at(5.0, 2.0), at(9.0, 2.0)],
            [at(-0.0, 2.0), at(0.0, 5.0), at(0.0, 9.0)],
        ] {
            assert_eq!(fourth(corners), Ok(None), "{corners:x?}");
        }
    }

    #[test]
    fn the_second_triangle_shares_the_diagonal_and_winds_the_same_way() {
        for corners in [
            [at(-1.0, -1.0), at(-1.0, 1.0), at(1.0, -1.0)],
            [at(-1.0, 1.0), at(-1.0, -1.0), at(1.0, -1.0)],
            [at(0.0, 0.0), at(0.0, 16.0), at(32.0, 16.0)],
            [at(3.0, 2.0), at(5.0, 7.0), at(3.0, 7.0)],
            [at(3.0, 7.0), at(5.0, 7.0), at(3.0, 2.0)],
        ] {
            let rect = found(corners);
            let second = rect.second(&corners);
            assert_eq!(area(second).signum(), area(corners).signum());
            assert_ne!(area(corners), 0.0);
            // The two corners shared are the pivot's neighbours: the
            // diagonal, not an outer edge.
            let pivot = corners[rect.pivot];
            let shared: Vec<&Corner> = second.iter().filter(|c| corners.contains(c)).collect();
            assert_eq!(shared.len(), 2);
            assert!(!shared.contains(&&pivot));
            assert!(!corners.contains(&second[0]));
        }
    }
}
