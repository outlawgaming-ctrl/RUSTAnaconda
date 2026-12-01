//! The stop screen: lines of text, green on dark, in an 8x8 pixel font,
//! drawn on the CPU into 0RGB pixels. Shown in place of frames when a run
//! stops, so the player sees why.

use font8x8::legacy::BASIC_LEGACY;

/// Background and text colours, 0RGB.
pub const BG: u32 = 0x0010_1410;
pub const FG: u32 = 0x0040_FF60;

/// Glyph cell: 8 pixels wide, 8 high, plus 2 pixels between lines.
const GLYPH: u32 = 8;
const LINE: u32 = 10;
/// From this window width on, glyphs are drawn at twice the size.
const WIDE_WINDOW: u32 = 1600;

/// The last `rows` screen lines of `text`, each line wrapped at `cols`
/// characters.
pub fn tail(text: &str, rows: usize, cols: usize) -> Vec<String> {
    let cols = cols.max(1);
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let chars: Vec<char> = line.chars().collect();
        if chars.is_empty() {
            out.push(String::new());
        }
        out.extend(chars.chunks(cols).map(|c| c.iter().collect()));
    }
    let skip = out.len().saturating_sub(rows);
    out.split_off(skip)
}

/// Draws `lines` (wrapped to fit, the newest at the bottom kept) into `out`,
/// a `w` x `h` window of 0RGB pixels, at twice the size when it is wide.
/// Draws nothing when `out` is smaller than the window.
pub fn text(lines: &[String], out: &mut [u32], w: u32, h: u32) {
    if out.len() < w as usize * h as usize {
        return;
    }
    out.fill(BG);
    let px = if w >= WIDE_WINDOW { 2 } else { 1 };
    let (cw, ch) = (GLYPH * px, LINE * px);
    let (cols, rows) = ((w.saturating_sub(2 * cw) / cw) as usize, (h / ch) as usize);
    if cols == 0 {
        return;
    }
    for (r, line) in tail(&lines.join("\n"), rows, cols).iter().enumerate() {
        for (c, chr) in line.chars().enumerate() {
            let glyph = BASIC_LEGACY
                .get(chr as usize)
                .unwrap_or(&BASIC_LEGACY[b'?' as usize]);
            let (x0, y0) = (cw + c as u32 * cw, r as u32 * ch + px);
            for (gy, bits) in glyph.iter().enumerate() {
                for gx in (0..GLYPH).filter(|gx| bits >> gx & 1 != 0) {
                    let x = (x0 + gx * px) as usize;
                    for dy in 0..px {
                        let y = (y0 + gy as u32 * px + dy) as usize;
                        out[y * w as usize + x..][..px as usize].fill(FG);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_wraps_and_keeps_the_newest() {
        let log = "one\n\nabcdefg\nlast";
        assert_eq!(tail(log, 10, 3), ["one", "", "abc", "def", "g", "las", "t"]);
        assert_eq!(tail(log, 3, 3), ["g", "las", "t"]);
        assert_eq!(tail(log, 2, 100), ["abcdefg", "last"]);
        assert!(tail("", 5, 5).is_empty());
        assert!(tail(log, 0, 0).is_empty());
        // Characters, not bytes: never split inside one.
        assert_eq!(tail("\u{e9}\u{e9}\u{e9}", 5, 2), ["\u{e9}\u{e9}", "\u{e9}"]);
    }

    #[test]
    fn text_stays_inside_the_buffer() {
        for (w, h) in [(40, 25), (41, 9), (1600, 23), (17, 3), (2, 2), (0, 0)] {
            let mut out = vec![7; (w * h) as usize];
            text(&["A\u{e9}xyz, far too long to fit".into()], &mut out, w, h);
            assert!(out.iter().all(|&p| p == BG || p == FG), "{w}x{h}");
        }
        let mut out = vec![0; 40 * 25];
        text(&["A".into()], &mut out, 40, 25);
        assert!(out.contains(&FG));
        // A buffer smaller than the window is left alone.
        let mut short = vec![7; 10];
        text(&["A".into()], &mut short, 40, 25);
        assert_eq!(short, [7; 10]);
    }
}
