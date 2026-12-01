//! Where the GPU draws a frame in its target: the same letterbox rectangle
//! the CPU path uses ([`anaconda_window::blit::fit`]), as a viewport and
//! scissor. The target is cleared black first, so what lies outside is the
//! bars. Pure logic, tested headless.

use anaconda_window::blit::fit;

/// The rectangle a frame is drawn in, in target pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Placement {
    /// Where a `frame_w` x `frame_h` frame goes in a `target_w` x
    /// `target_h` target; none when nothing of it would show.
    pub fn of(frame_w: u32, frame_h: u32, target_w: u32, target_h: u32) -> Option<Placement> {
        let (x, y, width, height) = fit(frame_w, frame_h, target_w, target_h)?;
        Some(Placement {
            x,
            y,
            width,
            height,
        })
    }

    /// The viewport: left, top, width, height. Whole pixels, so at the
    /// frame's own size each pixel centre samples a texel centre and the
    /// copy is exact.
    pub fn viewport(&self) -> [f32; 4] {
        [
            self.x as f32,
            self.y as f32,
            self.width as f32,
            self.height as f32,
        ]
    }

    /// The scissor: left, top, right, bottom (exclusive), as `RECT` wants.
    pub fn scissor(&self) -> [i32; 4] {
        let to_i32 = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
        [
            to_i32(self.x),
            to_i32(self.y),
            to_i32(self.x.saturating_add(self.width)),
            to_i32(self.y.saturating_add(self.height)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_above_and_below_a_wide_frame() {
        let p = Placement::of(1280, 720, 2560, 1600).unwrap();
        assert_eq!(
            p,
            Placement {
                x: 0,
                y: 80,
                width: 2560,
                height: 1440
            }
        );
        assert_eq!(p.viewport(), [0.0, 80.0, 2560.0, 1440.0]);
        assert_eq!(p.scissor(), [0, 80, 2560, 1520]);
    }

    #[test]
    fn bars_at_the_sides_of_an_ultrawide_target() {
        let p = Placement::of(1280, 720, 3440, 1440).unwrap();
        assert_eq!(p.scissor(), [440, 0, 3000, 1440]);
    }

    #[test]
    fn own_size_fills_the_target() {
        let p = Placement::of(4, 2, 4, 2).unwrap();
        assert_eq!(p.viewport(), [0.0, 0.0, 4.0, 2.0]);
    }

    #[test]
    fn nothing_shows_in_a_tiny_or_empty_target() {
        assert_eq!(Placement::of(1280, 720, 1, 1), None);
        assert_eq!(Placement::of(1280, 720, 0, 0), None);
        assert_eq!(Placement::of(0, 720, 100, 100), None);
    }
}
