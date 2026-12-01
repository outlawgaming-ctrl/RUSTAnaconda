//! The CPU path: a frame scaled to fit the window, keeping its shape, black
//! bars around it, into 0RGB pixels. Used by the fallback presenter (no GPU
//! presenter attached, or headless), and unit tested headless.

use std::sync::Arc;

/// Pixels shared with whoever made them, so a frame reaches the window
/// without being copied.
pub type Pixels = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// Bytes per RGBA8 pixel.
pub const RGBA_BYTES: usize = 4;

/// One frame to show: rows top to bottom, 8-bit RGBA.
#[derive(Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba8: Pixels,
}

impl Image {
    /// The frame's pixel bytes, none when the buffer is shorter than its
    /// size says or the size is empty: such a frame is never drawn.
    pub fn bytes(&self) -> Option<&[u8]> {
        let n = self.width as usize * self.height as usize * RGBA_BYTES;
        let src: &[u8] = (*self.rgba8).as_ref();
        (n != 0 && src.len() >= n).then(|| &src[..n])
    }
}

/// Bilinear weights are in 256ths: a weight of `WEIGHT_ONE` is all of the
/// second tap.
const WEIGHT_BITS: u32 = 8;
const WEIGHT_ONE: u32 = 1 << WEIGHT_BITS;
/// Rounds the product of two weights, each in 256ths, back to a byte.
const MIX_ROUND: u32 = 1 << (2 * WEIGHT_BITS - 1);

/// Most threads one blit spreads its rows over: a 4K window is 8 million
/// pixels a frame, past which more threads stop paying for their start.
const MAX_BLIT_THREADS: usize = 8;

/// Scales `img` to fit `w` x `h` keeping its shape, black bars around it,
/// into 0RGB pixels. Bilinear: a 720p frame stretched to a large window with
/// nearest-neighbour scaling showed every frame pixel as a hard block.
pub fn blit(img: &Image, out: &mut [u32], w: u32, h: u32) {
    blit_with(img, out, w, h, true)
}

/// One 0RGB pixel from the first three bytes of an RGBA one.
fn orgb(p: &[u8]) -> u32 {
    u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])
}

/// [`blit`]; with `copy`, a frame shown at its own size (bars or not) is
/// copied straight, the same pixels the bilinear path gives without its
/// arithmetic.
fn blit_with(img: &Image, out: &mut [u32], w: u32, h: u32, copy: bool) {
    out.fill(0);
    let Some(src) = img.bytes() else {
        return;
    };
    if out.len() < w as usize * h as usize {
        return;
    }
    let Some((ox, oy, fw, fh)) = fit(img.width, img.height, w, h) else {
        return;
    };
    let same = copy && (fw, fh) == (img.width, img.height);
    let xs = taps(img.width, fw);
    let ys = taps(img.height, fh);
    let rows = &mut out[(oy * w) as usize..][..(fh * w) as usize];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_BLIT_THREADS));
    let per = (fh as usize).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (i, chunk) in rows.chunks_mut(per * w as usize).enumerate() {
            let (xs, ys) = (&xs, &ys[i * per..]);
            scope.spawn(move || {
                for (row, &(y0, y1, wy)) in chunk.chunks_mut(w as usize).zip(ys) {
                    let row = &mut row[ox as usize..][..fw as usize];
                    let (r0, r1) = (y0 * img.width as usize, y1 * img.width as usize);
                    if same {
                        // At its own size every tap is source pixel y0, x.
                        let line = src[r0 * RGBA_BYTES..][..fw as usize * RGBA_BYTES]
                            .chunks_exact(RGBA_BYTES);
                        for (px, p) in row.iter_mut().zip(line) {
                            *px = orgb(p);
                        }
                        continue;
                    }
                    for (px, &(x0, x1, wx)) in row.iter_mut().zip(xs) {
                        let at = |r: usize, x: usize| &src[(r + x) * RGBA_BYTES..][..3];
                        let (a, b, c, d) = (at(r0, x0), at(r0, x1), at(r1, x0), at(r1, x1));
                        let mut v = 0;
                        for k in 0..3 {
                            let top = a[k] as u32 * (WEIGHT_ONE - wx) + b[k] as u32 * wx;
                            let bottom = c[k] as u32 * (WEIGHT_ONE - wx) + d[k] as u32 * wx;
                            let mix = (top * (WEIGHT_ONE - wy) + bottom * wy + MIX_ROUND)
                                >> (2 * WEIGHT_BITS);
                            v |= mix << (16 - 8 * k);
                        }
                        *px = v;
                    }
                }
            });
        }
    });
}

/// Where an `iw` x `ih` frame goes in a `w` x `h` window: the largest
/// rectangle with its shape that fits, centred (x, y, width, height); none
/// when nothing of it would show. A GPU presenter places frames with it too,
/// so both paths letterbox alike.
pub fn fit(iw: u32, ih: u32, w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
    if iw == 0 || ih == 0 {
        return None;
    }
    let (fw, fh) = if w as u64 * ih as u64 > h as u64 * iw as u64 {
        ((h as u64 * iw as u64 / ih as u64) as u32, h)
    } else {
        (w, (w as u64 * ih as u64 / iw as u64) as u32)
    };
    (fw != 0 && fh != 0).then_some(((w - fw) / 2, (h - fh) / 2, fw, fh))
}

/// For each of `dst` output pixels across `src` source ones: the two
/// source pixels around its centre and the second's weight in 256ths.
fn taps(src: u32, dst: u32) -> Vec<(usize, usize, u32)> {
    const HALF: i64 = (WEIGHT_ONE / 2) as i64;
    (0..dst)
        .map(|i| {
            // Centre of output pixel i in source pixels, in 256ths, less half
            // a pixel so whole positions land on source pixel centres.
            let c = ((2 * i as u64 + 1) * src as u64 * HALF as u64 / dst as u64) as i64 - HALF;
            let c = c.clamp(0, (src as i64 - 1) * WEIGHT_ONE as i64);
            let x0 = (c >> WEIGHT_BITS) as usize;
            (
                x0,
                (x0 + 1).min(src as usize - 1),
                (c & (WEIGHT_ONE as i64 - 1)) as u32,
            )
        })
        .collect()
}

/// 0RGB pixels as an RGBA8 image, for a presenter that takes frames only.
pub fn orgb_to_image(px: &[u32], width: u32, height: u32) -> Image {
    const OPAQUE: u8 = u8::MAX;
    let rgba: Vec<u8> = px
        .iter()
        .flat_map(|&p| [(p >> 16) as u8, (p >> 8) as u8, p as u8, OPAQUE])
        .collect();
    Image {
        width,
        height,
        rgba8: Arc::new(rgba),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_and_scale() {
        // 2x1 frame, red then blue, into a 4x4 window: a black row on
        // top, the 4x2 picture, a black row below. Bilinear: the outer
        // pixels are the frame's, the inner two a quarter and three
        // quarters of the way from red to blue.
        let img = Image {
            width: 2,
            height: 1,
            rgba8: Arc::new(vec![255, 0, 0, 255, 0, 0, 255, 255]),
        };
        assert_eq!(fit(2, 1, 4, 4), Some((0, 1, 4, 2)));
        assert_eq!(fit(1280, 720, 2560, 1600), Some((0, 80, 2560, 1440)));
        assert_eq!(fit(1280, 720, 3440, 1440), Some((440, 0, 2560, 1440)));
        assert_eq!(fit(1280, 720, 1, 1), None);
        assert_eq!(fit(0, 720, 100, 100), None);
        assert_eq!(fit(1280, 720, 0, 0), None);
        let mut out = vec![7; 16];
        blit(&img, &mut out, 4, 4);
        let (r, b) = (0xFF0000, 0x0000FF);
        let (rb, br) = (0xBF0040, 0x4000BF);
        assert_eq!(out, [0, 0, 0, 0, r, rb, br, b, r, rb, br, b, 0, 0, 0, 0]);
        // At its own size the frame is copied exactly.
        let mut out = vec![7; 2];
        blit(&img, &mut out, 2, 1);
        assert_eq!(out, [r, b]);
        // A 720p frame into a 1440p window stays well inside a frame's time
        // (checked here in release builds only).
        let big = Image {
            width: 1280,
            height: 720,
            rgba8: Arc::new(vec![128; 1280 * 720 * 4]),
        };
        let mut out = vec![0; 2560 * 1440];
        let t = std::time::Instant::now();
        for _ in 0..10 {
            blit(&big, &mut out, 2560, 1440);
        }
        let per = t.elapsed() / 10;
        eprintln!("blit 720p to 1440p: {per:?}");
        if !cfg!(debug_assertions) {
            assert!(per < std::time::Duration::from_millis(8), "{per:?}");
        }
        // Wide window, side bars: 1x1 frame into 3x1.
        let one = Image {
            width: 1,
            height: 1,
            rgba8: Arc::new(vec![0, 255, 0, 255]),
        };
        let mut out = vec![7; 3];
        blit(&one, &mut out, 3, 1);
        assert_eq!(out, [0, 0x00FF00, 0]);
        // A short buffer draws nothing rather than panicking.
        let bad = Image {
            width: 4,
            height: 4,
            rgba8: Arc::new(vec![0; 4]),
        };
        blit(&bad, &mut out, 3, 1);
        assert_eq!(out, [0, 0, 0]);
        // So does an output smaller than the window it claims.
        let mut short = vec![7; 2];
        blit(&one, &mut short, 3, 1);
        assert_eq!(short, [0, 0]);
    }

    #[test]
    fn copy_at_own_size_matches_the_bilinear_blit() {
        // Every byte value in every channel, at a size that splits rows
        // over the threads unevenly; then with bars above and below and at
        // the sides, still at the frame's own size.
        let (fw, fh) = (37, 23);
        let img = Image {
            width: fw,
            height: fh,
            rgba8: Arc::new(
                (0..fw * fh * 4)
                    .map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                    .collect::<Vec<_>>(),
            ),
        };
        for (w, h) in [(fw, fh), (fw, fh + 9), (fw + 6, fh)] {
            let (mut fast, mut slow) = (vec![7; (w * h) as usize], vec![9; (w * h) as usize]);
            blit_with(&img, &mut fast, w, h, true);
            blit_with(&img, &mut slow, w, h, false);
            assert_eq!(fast, slow, "{w}x{h}");
            assert!(fast.iter().any(|&p| p != 0), "{w}x{h}");
        }
    }

    #[test]
    fn orgb_round_trips_through_an_image() {
        let img = orgb_to_image(&[0x0012_3456, 0x00FF_0001], 2, 1);
        assert_eq!(
            img.bytes().unwrap(),
            [0x12, 0x34, 0x56, 255, 0xFF, 0, 1, 255]
        );
        let mut out = vec![0; 2];
        blit(&img, &mut out, 2, 1);
        assert_eq!(out, [0x0012_3456, 0x00FF_0001]);
    }
}
