//! Controller state the host reports to the title: one XInput-shaped reading,
//! radial stick dead zones, and merging two sources into one.
//!
//! Pure logic only, unit tested headless; the window's XInput reader feeds it.

/// Button bits of the gamepad state, with their short names. Bit for bit
/// XInput's layout, which is also the console's.
pub const BUTTONS: [(&str, u16); 14] = [
    ("up", 0x0001),
    ("down", 0x0002),
    ("left", 0x0004),
    ("right", 0x0008),
    ("start", 0x0010),
    ("back", 0x0020),
    ("lthumb", 0x0040),
    ("rthumb", 0x0080),
    ("lb", 0x0100),
    ("rb", 0x0200),
    ("a", 0x1000),
    ("b", 0x2000),
    ("x", 0x4000),
    ("y", 0x8000),
];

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

/// Two sources together: buttons from either, the further-pressed trigger,
/// and each stick from whichever source pushes it further.
pub fn merge(a: Pad, b: Pad) -> Pad {
    let far = |a: (i16, i16), b: (i16, i16)| {
        let m = |s: (i16, i16)| (s.0 as i64).pow(2) + (s.1 as i64).pow(2);
        if m(b) > m(a) {
            b
        } else {
            a
        }
    };
    let (lx, ly) = far((a.lx, a.ly), (b.lx, b.ly));
    let (rx, ry) = far((a.rx, a.ry), (b.rx, b.ry));
    Pad {
        buttons: a.buttons | b.buttons,
        lt: a.lt.max(b.lt),
        rt: a.rt.max(b.rt),
        lx,
        ly,
        rx,
        ry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_buttons_match_the_table() {
        let bit = |name: &str| BUTTONS.iter().find(|b| b.0 == name).unwrap().1;
        assert_eq!((bit("back"), bit("b")), (BUTTON_BACK, BUTTON_B));
        // Every bit once, and the guide button is not a title button.
        let all = BUTTONS.iter().fold(0u16, |acc, b| {
            assert_eq!(acc & b.1, 0, "{} shares a bit", b.0);
            acc | b.1
        });
        assert_eq!(all & BUTTON_GUIDE, 0);
    }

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
    fn merging() {
        let pad = Pad {
            buttons: 0x1000,
            lt: 100,
            lx: 20000,
            ry: -5000,
            ..Pad::default()
        };
        let other = Pad {
            buttons: 0x0010,
            lt: 255,
            ly: 32767,
            ..Pad::default()
        };
        let m = merge(pad, other);
        assert_eq!(m.buttons, 0x1010);
        assert_eq!((m.lt, m.rt), (255, 0));
        assert_eq!((m.lx, m.ly), (0, 32767)); // the other pushes further
        assert_eq!((m.rx, m.ry), (0, -5000)); // pad's stick kept
        assert_eq!(merge(pad, Pad::default()), pad);
        assert_eq!(merge(Pad::default(), pad), pad);
    }
}
