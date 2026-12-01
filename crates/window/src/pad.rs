//! Controller state the host reports to the title: one XInput-shaped reading,
//! radial stick dead zones, and the stop screen's close buttons.
//!
//! Pure logic only, unit tested headless; [`crate::Link::pad`] feeds it
//! XInput readings.

// Button bits are XInput's layout, which is also the console's.

/// The Back button.
pub const BUTTON_BACK: u16 = 0x0020;
/// The B button.
pub const BUTTON_B: u16 = 0x2000;
/// The guide button: XInput can report it, but it belongs to the system, so
/// it is never passed to the title.
pub const BUTTON_GUIDE: u16 = 0x0400;

/// One controller reading, in XInput's units: triggers 0..=255, stick axes
/// -32768..=32767 with up positive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pad {
    pub buttons: u16,
    pub lt: u8,
    pub rt: u8,
    pub lx: i16,
    pub ly: i16,
    pub rx: i16,
    pub ry: i16,
}

/// XInput's recommended left stick dead zone.
pub const LEFT_DEAD_ZONE: i16 = 7849;
/// XInput's recommended right stick dead zone.
pub const RIGHT_DEAD_ZONE: i16 = 8689;
/// XInput's recommended trigger threshold.
pub const TRIGGER_THRESHOLD: u8 = 30;

/// A stick pushed fully to one side.
const AXIS_FULL: f32 = i16::MAX as f32;

/// Radial dead zone: inside `dz` the stick is centred; outside, the
/// distance is rescaled so it still runs from 0 to full.
pub fn dead_zone(x: i16, y: i16, dz: i16) -> (i16, i16) {
    let (fx, fy) = (x as f32, y as f32);
    let m = (fx * fx + fy * fy).sqrt();
    if m <= dz as f32 {
        return (0, 0);
    }
    let scaled = ((m - dz as f32) / (AXIS_FULL - dz as f32)).min(1.0) * AXIS_FULL;
    let k = scaled / m;
    let c = |v: f32| (v * k).round().clamp(i16::MIN as f32, AXIS_FULL) as i16;
    (c(fx), c(fy))
}

/// A raw XInput reading with the standard dead zones and trigger threshold.
pub fn filtered(p: Pad) -> Pad {
    let (lx, ly) = dead_zone(p.lx, p.ly, LEFT_DEAD_ZONE);
    let (rx, ry) = dead_zone(p.rx, p.ry, RIGHT_DEAD_ZONE);
    let t = |v: u8| if v < TRIGGER_THRESHOLD { 0 } else { v };
    Pad {
        lt: t(p.lt),
        rt: t(p.rt),
        lx,
        ly,
        rx,
        ry,
        ..p
    }
}

/// Whether `buttons` close the stop screen: B or Back pressed, once
/// `armed`. A button already held when the screen came up arms nothing, so
/// a press meant for the title does not close it at once; `armed` turns on
/// the first time neither is held.
pub fn closes_stop_screen(armed: &mut bool, buttons: u16) -> bool {
    let held = buttons & (BUTTON_B | BUTTON_BACK) != 0;
    let closes = *armed && held;
    *armed |= !held;
    closes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The A button, as any button that is not a close button.
    const BUTTON_A: u16 = 0x1000;

    #[test]
    fn dead_zones() {
        assert_eq!(dead_zone(7000, 3000, LEFT_DEAD_ZONE), (0, 0));
        assert_eq!(dead_zone(32767, 0, LEFT_DEAD_ZONE), (32767, 0));
        assert_eq!(dead_zone(-32768, 0, LEFT_DEAD_ZONE), (-32767, 0));
        // Exactly on the edge is still centred.
        assert_eq!(dead_zone(LEFT_DEAD_ZONE, 0, LEFT_DEAD_ZONE), (0, 0));
        // Just outside the edge starts near zero, direction kept.
        let (x, y) = dead_zone(0, -(LEFT_DEAD_ZONE + 100), LEFT_DEAD_ZONE);
        assert_eq!(x, 0);
        assert!((-200..0).contains(&y), "{y}");
        // Halfway along the live range is half deflection.
        let mid = LEFT_DEAD_ZONE as i32 + (32767 - LEFT_DEAD_ZONE as i32) / 2;
        let (x, _) = dead_zone(mid as i16, 0, LEFT_DEAD_ZONE);
        assert!((x - 16384).abs() < 3, "{x}");
        // Corners of a square-ish stick clamp, never wrap.
        let (x, y) = dead_zone(32767, 32767, RIGHT_DEAD_ZONE);
        assert!(x > 20000 && y > 20000 && x == y);
        let (x, y) = dead_zone(-32768, -32768, RIGHT_DEAD_ZONE);
        assert!(x < -20000 && y < -20000 && x == y);
        let f = filtered(Pad {
            buttons: 0x1000,
            lt: 29,
            rt: 30,
            lx: 100,
            ..Pad::default()
        });
        assert_eq!((f.buttons, f.lt, f.rt, f.lx), (0x1000, 0, 30, 0));
    }

    #[test]
    fn stop_screen_closes_on_a_fresh_press_only() {
        let mut armed = false;
        // Held when the screen came up: not a close, and not armed yet.
        assert!(!closes_stop_screen(&mut armed, BUTTON_B));
        assert!(!closes_stop_screen(&mut armed, BUTTON_BACK | BUTTON_A));
        assert!(!armed);
        // Let go, then pressed again: closes.
        assert!(!closes_stop_screen(&mut armed, BUTTON_A));
        assert!(armed);
        assert!(closes_stop_screen(&mut armed, BUTTON_BACK));
        assert!(closes_stop_screen(&mut armed, BUTTON_B));
        // Other buttons and the guide button never close it.
        assert!(!closes_stop_screen(&mut armed, BUTTON_A | BUTTON_GUIDE));
    }
}
